# SPDX-License-Identifier: Apache-2.0
"""Dispatch guards for the PPU kpool indexer (no device required)."""

from __future__ import annotations

import re
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest


@pytest.fixture
def torch():
    return pytest.importorskip("torch")


@pytest.fixture
def kpool(torch):
    pytest.importorskip("vllm")
    from vllm_sail.attention.ops import mla_sparse_kpool

    return mla_sparse_kpool


def test_ppu_module_contains_no_cuda_fp8_calls():
    source = (
        Path(__file__).parents[2] / "vllm_sail/attention/ops/mla_sparse_kpool.py"
    ).read_text(encoding="utf-8")

    assert "int8_mqa_logits" in source
    assert "int8_paged_mqa_logits" in source
    # Match call sites only: the docstrings name the CUDA entry points on
    # purpose to document the ported semantics.
    assert not re.search(r"\bfp8_fp4_", source)
    assert not re.search(r"\bindexer_k_quant_and_cache\(", source)
    assert not re.search(r"\bkpool_compress_and_write_cache\(", source)
    assert not re.search(r"\bexpand_pools_and_append_tail\(", source)
    assert not re.search(r"\bfwht128_quant_fp8\(", source)
    # The model_executor module registers the same CustomOp name as the live
    # variant; importing it raises ``Duplicate op name``. Only imports matter:
    # the docstring names the module to explain why it must stay unimported.
    assert not re.search(
        r"^\s*(?:from|import)\s+vllm\.model_executor\.layers\."
        r"sparse_attn_indexer_kpool",
        source,
        re.MULTILINE,
    )


@pytest.mark.requires_runtime
def test_registered_op_annotations_survive_breakable_cudagraph_wrapper(kpool):
    """Schema inference must not depend on the op module's globals.

    ``ppu_sparse_attn_indexer_kpool`` is wrapped by
    ``@eager_break_during_capture``, whose wrapper lives in
    ``vllm.compilation.breakable_cudagraph``. torch's ``infer_schema`` follows
    ``__wrapped__`` for the signature but evaluates string annotations in the
    *wrapper's* globals, so ``from __future__ import annotations`` makes
    ``LayerNameType`` unresolvable there (EngineCore startup NameError).
    """
    import functools

    from torch._library.infer_schema import infer_schema

    def foreign_wrapper(fn):
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            return fn(*args, **kwargs)

        return wrapper

    wrapped = foreign_wrapper(kpool.ppu_sparse_attn_indexer_kpool)
    schema = infer_schema(wrapped, mutates_args=("kv_cache",))
    assert "k_cache_prefix" in schema


def test_decode_defaults_to_paged_backend(monkeypatch):
    from vllm_sail import envs as ppu_envs

    monkeypatch.delenv("VLLM_SAIL_KPOOL_DECODE_LOGITS", raising=False)
    monkeypatch.delenv("VLLM_PPU_KPOOL_DECODE_LOGITS", raising=False)
    assert ppu_envs.VLLM_SAIL_KPOOL_DECODE_LOGITS == "paged"

    monkeypatch.setenv("VLLM_SAIL_KPOOL_DECODE_LOGITS", "non_paged")
    assert ppu_envs.VLLM_SAIL_KPOOL_DECODE_LOGITS == "non_paged"

    monkeypatch.setenv("VLLM_SAIL_KPOOL_DECODE_LOGITS", "bogus")
    with pytest.raises(ValueError, match="Expected one of"):
        _ = ppu_envs.VLLM_SAIL_KPOOL_DECODE_LOGITS


@pytest.mark.requires_runtime
def test_decode_logits_layout_uniform_and_padded_rows(kpool, torch):
    decode_lens = torch.tensor([2, 1])
    next_n = 2
    # Request 0: two queries of 8/8 pools; request 1: 3 pools, second row padded.
    seq_lens = torch.tensor([[8, 8], [3, 0]])
    cu, ks, ke = kpool._decode_logits_layout(seq_lens, decode_lens, 2, next_n)
    # cu is the cumulative *context* (pool) length, never the new-token count.
    assert cu.tolist() == [0, 8, 11]
    assert ks.tolist() == [0, 0, 8, 8]
    assert ke.tolist() == [8, 8, 11, 8]  # padded row: ks == ke


@pytest.mark.requires_runtime
def test_decode_logits_layout_broadcasts_1d_seq_lens(kpool, torch):
    decode_lens = torch.tensor([1, 1])
    seq_lens = torch.tensor([5, 2])
    cu, ks, ke = kpool._decode_logits_layout(seq_lens, decode_lens, 2, 1)
    assert cu.tolist() == [0, 5, 7]
    assert ks.tolist() == [0, 5]
    assert ke.tolist() == [5, 7]


@pytest.mark.requires_runtime
def test_decode_non_paged_glue(monkeypatch, kpool, torch):
    calls = {}

    def fake_gather(kv_cache, k_quant, k_scale, block_table, cu):
        calls["cu"] = cu.tolist()
        calls["block_table_shape"] = tuple(block_table.shape)

    def fake_logits(q, kv, weights, ks, ke, clean_logits):
        calls["q_shape"] = tuple(q.shape)
        calls["logits_rows"] = tuple(ks.shape)
        calls["ks"] = ks.tolist()
        calls["ke"] = ke.tolist()
        calls["clean_logits"] = clean_logits
        return torch.zeros((ks.shape[0], q.shape[0]), dtype=torch.float32)

    class _Workspace:
        def get_simultaneous(self, values_spec, scales_spec):
            v_shape, v_dtype = values_spec
            s_shape, s_dtype = scales_spec
            calls["values_shape"] = v_shape
            return torch.zeros(v_shape, dtype=v_dtype), torch.zeros(
                s_shape, dtype=s_dtype
            )

    monkeypatch.setattr(
        kpool, "ops", SimpleNamespace(cp_gather_indexer_k_quant_cache=fake_gather)
    )
    monkeypatch.setattr(kpool, "int8_mqa_logits", fake_logits)
    monkeypatch.setattr(kpool, "current_workspace_manager", lambda: _Workspace())

    batch_size, next_n, head_dim = 2, 1, 128
    padded_q = torch.zeros((batch_size, next_n, 32, head_dim), dtype=torch.int8)
    padded_w = torch.zeros((batch_size, 32), dtype=torch.float32)
    logits, ks, ke = kpool._decode_logits_non_paged(
        torch.zeros((2, 8, head_dim + 4), dtype=torch.uint8),
        padded_q,
        padded_w,
        torch.tensor([5, 3]),
        torch.tensor([5, 3]),
        torch.zeros((batch_size, 4), dtype=torch.int32),
        batch_size,
        next_n,
        batch_size * next_n,
        20,  # token-granular batch max (metadata int, no host sync)
        4,  # kpool: workspace = 2 * ceil(20 / 4) = 10 pools
        head_dim,
    )

    assert calls["cu"] == [0, 5, 8]
    assert calls["values_shape"] == (10, head_dim)
    assert calls["q_shape"] == (2, 32, head_dim)
    assert calls["ks"] == [0, 5]
    assert calls["ke"] == [5, 8]
    assert calls["clean_logits"] is False
    assert logits.shape == (2, 2)
    assert ks.tolist() == [0, 5] and ke.tolist() == [5, 8]


@pytest.mark.requires_runtime
def test_rejects_non_int8_q(monkeypatch, kpool, torch):
    monkeypatch.setattr(
        kpool,
        "get_forward_context",
        lambda: SimpleNamespace(attn_metadata=None),
    )
    with pytest.raises(RuntimeError, match="INT8 q_quant"):
        kpool.ppu_sparse_attn_indexer_kpool(
            SimpleNamespace(shape=(1,)),
            "layer",
            object(),
            torch.zeros(1, dtype=torch.bfloat16),  # not int8
            None,
            None,
            None,
            128,
            "ue8m0",
            2048,
            128,
            8192,
            1024,
            None,
            False,
        )


@pytest.mark.requires_runtime
def test_rejects_q_scale(monkeypatch, kpool, torch):
    monkeypatch.setattr(
        kpool,
        "get_forward_context",
        lambda: SimpleNamespace(attn_metadata=None),
    )
    with pytest.raises(RuntimeError, match="q_scale must be None"):
        kpool.ppu_sparse_attn_indexer_kpool(
            SimpleNamespace(shape=(1,)),
            "layer",
            object(),
            torch.zeros(1, dtype=torch.int8),
            torch.ones(1),
            None,
            None,
            128,
            "ue8m0",
            2048,
            128,
            8192,
            1024,
            None,
            False,
        )


@pytest.mark.requires_runtime
def test_rejects_fp4_cache(monkeypatch, kpool, torch):
    monkeypatch.setattr(
        kpool,
        "get_forward_context",
        lambda: SimpleNamespace(attn_metadata=None),
    )
    with pytest.raises(NotImplementedError, match="MXFP4"):
        kpool.ppu_sparse_attn_indexer_kpool(
            SimpleNamespace(shape=(1,)),
            "layer",
            object(),
            torch.zeros(1, dtype=torch.int8),
            None,
            None,
            None,
            128,
            "ue8m0",
            2048,
            128,
            8192,
            1024,
            None,
            False,
            use_fp4_cache=True,
        )


@pytest.mark.requires_runtime
def test_fake_impl_returns_input_buffer(kpool, torch):
    buffer = torch.zeros((4, 2176), dtype=torch.int32)

    out = kpool.ppu_sparse_attn_indexer_kpool_fake(
        torch.zeros((1, 4), dtype=torch.bfloat16),
        "layer",
        torch.zeros((2, 8, 132), dtype=torch.uint8),
        torch.zeros((1, 128), dtype=torch.int8),
        None,
        torch.zeros((1, 128), dtype=torch.bfloat16),
        torch.zeros((1, 32)),
        128,
        "ue8m0",
        2048,
        128,
        8192,
        1024,
        buffer,
        False,
    )

    assert out is buffer


def _run_short_decode(torch, shared, lengths, kv_cache):
    from tests.support.source import function

    source = "vllm_sail/attention/ops/mla_sparse_kpool.py"
    decode = SimpleNamespace(
        per_req_decode_lens=torch.tensor(lengths),
        decode_is_uniform=max(lengths) == 1,
        write_max_decode_len=max(lengths),
    )
    slots = torch.tensor([3, 4, 5])
    meta = SimpleNamespace(
        slot_mapping=slots,
        num_decode_tokens=3,
        num_decodes=3,
        num_prefills=0,
        max_seq_len=3,
        decode=decode,
    )
    tail = SimpleNamespace(slot_mapping=slots + 10)
    calls = []
    ns = dict(
        torch=torch,
        DeepseekV32IndexerMetadata=SimpleNamespace,
        _shared=lambda: shared,
        _resolve_layer_name=lambda name: name,
        get_forward_context=lambda: SimpleNamespace(
            attn_metadata={"k": meta, "tail": tail}
        ),
        _decode_update_torch=lambda *args: calls.append(args),
    )
    function("vllm_sail/attention/ops/mla_sparse.py", "kv_cache_as_quant_view", ns)
    function(source, "_kpool_decode_update", ns)
    run = function(source, "ppu_sparse_attn_indexer_kpool", ns)
    k = torch.tensor([[0, 1], [2, 3], [4, 5]])
    result = run(
        hidden_states=k,
        k_cache_prefix="k",
        kv_cache=kv_cache,
        q_quant=k.to(torch.int8),
        q_scale=None,
        k=k,
        weights=k,
        quant_block_size=2,
        scale_fmt=None,
        topk_tokens=3,
        head_dim=2,
        max_pool_len=2,
        total_seq_lens=3,
        topk_indices_buffer=torch.empty((3, 3), dtype=torch.int32),
        skip_k_cache_insert=False,
        gate_score=k + 10,
        compress_ape=k,
        index_kpool=2,
        positions=torch.tensor([0, 1, 2]),
        tail_kv_cache=k,
        tail_prefix="tail",
    )
    (args,) = calls
    return result, args, k


def test_ragged_decode_reuses_one_gather_grid_and_local_cache_view():
    """Check SAIL dispatch on bare CPU. The pin test below checks the actual gather."""
    import numpy as np

    class Tokens(np.ndarray):
        def to(self, dtype):
            return self.astype(dtype)

    cpu = SimpleNamespace(
        tensor=lambda values: np.asarray(values).view(Tokens),
        empty=np.empty,
        int8=np.int8,
        int32=np.int32,
    )
    cache = Mock()
    grid = object()

    def gather(tokens, pad_value, indices):
        assert indices is grid
        return tokens.tolist(), pad_value, tokens.dtype

    shared = SimpleNamespace(
        _build_decode_gather_indices=Mock(return_value=grid),
        _gather_decode_tokens_by_request=gather,
        _fill_short_decode_causal_indices=lambda *args: True,
    )
    _, args, _ = _run_short_decode(cpu, shared, [2, 0, 1], cache)
    cache.unsqueeze.assert_called_once_with(-2)
    build = shared._build_decode_gather_indices
    build.assert_called_once()
    lengths, width = build.call_args.args
    assert lengths.tolist() == [2, 0, 1]
    assert width == 2
    _, _, tail, keys, gates, _, slots, positions, _, _ = args
    assert keys[:2] == ([[0, 1], [2, 3], [4, 5]], 0)
    assert gates[:2] == ([[10, 11], [12, 13], [14, 15]], 0)
    assert slots[:2] == ([3, 4, 5], -1)
    assert tail[:2] == ([13, 14, 15], -1)
    assert positions == ([0, 1, 2], -1, np.int32)


@pytest.mark.upstream_source
@pytest.mark.parametrize("lengths", [[1, 1, 1], [2, 0, 1]])
def test_decode_uses_pinned_glm5next_helpers(torch, upstream_source_root, lengths):
    """Exercise graph warmup and ragged MTP verification through the short path."""
    from tests.support.source import function

    common = upstream_source_root / "vllm/models/glm5next/common/sparse_indexer.py"
    helpers = {"torch": torch}
    for name in (
        "_build_decode_gather_indices",
        "_gather_decode_tokens_by_request",
        "_fill_causal_indices",
        "_fill_short_decode_causal_indices",
    ):
        function(common, name, helpers)
    shared = SimpleNamespace(**helpers)
    cache = torch.empty(1, 8, 6, dtype=torch.uint8)
    result, args, k = _run_short_decode(torch, shared, lengths, cache)
    assert result.tolist() == [[0, -1, -1], [0, 1, -1], [0, 1, 2]]
    expected = [[0], [1], [2]] if max(lengths) == 1 else [[0, 1], [-1, -1], [2, -1]]
    rows = torch.tensor(expected)
    valid = rows >= 0
    for index, shift in ((2, 13), (6, 3), (7, 0)):
        assert torch.equal(args[index], torch.where(valid, rows + shift, -1))
    for index, shift in ((3, 0), (4, 10)):
        assert torch.equal(
            args[index], torch.where(valid[..., None], k[rows] + shift, 0)
        )
