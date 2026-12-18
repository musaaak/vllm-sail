# SPDX-License-Identifier: Apache-2.0
"""Kimi K3.1 DSA front-end patch: routing, layout and registration.

The patch module imports its vLLM target at import time, so the CPU tests load
it against a fake ``vllm.models.kimi_k3.nvidia.dsa`` module. That fake module's
``__dict__`` is also what ``bind_body`` hands the copied body as globals, so
``torch`` and the upstream helpers are injected there per test.
"""

from __future__ import annotations

import ast
import importlib.util
import sys
import types
from pathlib import Path
from types import SimpleNamespace as NS
from typing import Any, cast

import pytest

# The patch module imports torch at module scope, so every test needs it.
torch = pytest.importorskip("torch")

MODULE = (
    Path(__file__).parents[2] / "vllm_sail/patch/performance/kimi_k3_dsa_front_end.py"
)
UPSTREAM = "vllm/models/kimi_k3/nvidia/dsa.py"
UPSTREAM_MODULE = "vllm.models.kimi_k3.nvidia.dsa"
TARGET = "KimiK3DSAAttention._fused_attention"
FULL_TARGET = f"{UPSTREAM_MODULE}.{TARGET}"

# Kimi-K3.1-Pro TP8 shapes, shrunk: 96/8 = 12 heads -> 3, 192 -> 6, 128 -> 4.
T, HEADS, QK, V = 5, 3, 6, 4
Q_LORA, KV_LORA, ROPE = 4, 3, 2
INDEX_HEADS, INDEX_DIM = 4, 2
# Packed GEMM widths: [q_a | kv_a | k_pe | wk | weights] and [q_b | wq_index].
GEMM1_N = Q_LORA + KV_LORA + ROPE + INDEX_DIM + INDEX_HEADS
GEMM2_N = HEADS * QK + INDEX_HEADS * INDEX_DIM
K = 7


def _fake_tree_factory(monkeypatch):
    """Return a registrar that fakes ``name`` and every parent package."""
    created: dict[str, types.ModuleType] = {}

    def register(name: str) -> types.ModuleType:
        parts = name.split(".")
        for depth in range(1, len(parts) + 1):
            dotted = ".".join(parts[:depth])
            if dotted not in created:
                created[dotted] = types.ModuleType(dotted)
                monkeypatch.setitem(sys.modules, dotted, created[dotted])
                if depth > 1:
                    parent = created[".".join(parts[: depth - 1])]
                    setattr(parent, parts[depth - 1], created[dotted])
        return created[name]

    return register


@pytest.fixture
def dsa_patch(monkeypatch, patch_utils_module):
    """Load the patch module against a fake upstream DSA module."""
    register = _fake_tree_factory(monkeypatch)
    platforms = register("vllm.platforms")
    platforms.current_platform = NS(is_ppu=lambda: True)
    upstream = register(UPSTREAM_MODULE)

    calls = []

    def original(self, hidden_states):
        calls.append((self, hidden_states))
        return "upstream"

    upstream.KimiK3DSAAttention = type(
        "KimiK3DSAAttention",
        (),
        {"_fused_attention": original},
    )
    monkeypatch.setitem(sys.modules, "vllm_sail.patch.utils", patch_utils_module)

    spec = importlib.util.spec_from_file_location("_test_kimi_k3_dsa_front_end", MODULE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return NS(
        module=module,
        upstream=upstream,
        platforms=platforms,
        original=original,
        calls=calls,
        utils=patch_utils_module,
    )


def _run(
    dsa_patch,
    monkeypatch,
    *,
    prefill: bool,
    use_fp4_cache: bool = False,
):
    """Run the patched front end against fake upstream globals."""
    upstream = dsa_patch.upstream
    seen: dict[str, list] = {
        "linear": [],
        "prologue": [],
        "score": [],
        "ready": [],
        "op": [],
    }

    class _Metadata:
        slot_mapping = "index-slot-mapping"

    upstream.torch = torch
    upstream.cast = cast
    upstream.Any = Any
    upstream.KimiK3DSAIndexerKNorm = type("KimiK3DSAIndexerKNorm", (), {})
    upstream.v32_indexer = NS(DeepseekV32IndexerMetadata=_Metadata)
    upstream._encode_layer_name = lambda name: name

    def low_latency_linear(x, weight):
        seen["linear"].append((x, weight))
        # Deterministic, so the packed column positions are checkable.
        return torch.arange(x.shape[0] * weight.shape[0], dtype=torch.float32).reshape(
            x.shape[0], weight.shape[0]
        )

    upstream.low_latency_linear = low_latency_linear

    def make_prologue(kind):
        def prologue(q_c, kv_c, k_pe, index_k, *rest):
            seen["prologue"].append((kind, rest))
            return q_c, kv_c

        return prologue

    upstream.dsa_fused_prologue = make_prologue("dsa")
    upstream.mxfp4_fused_prologue = make_prologue("mxfp4")

    def attention_op(q, kv_c_normed, k_pe, output, layer_name):
        seen["op"].append((q, kv_c_normed, k_pe, output, layer_name))
        output.fill_(1.0)

    monkeypatch.setattr(
        torch.ops,
        "vllm",
        NS(unified_mla_attention_with_output=attention_op),
        raising=False,
    )

    indexer = NS(
        index_head_dim=INDEX_DIM,
        index_num_heads=INDEX_HEADS,
        use_fp4_cache=use_fp4_cache,
        topk_indices_buffer="topk-buffer",
        k_cache=NS(prefix="indexer", kv_cache="index-kv-cache"),
        k_index_norm=NS(weight=torch.ones(2), bias=torch.zeros(2), eps=1e-6),
        score=lambda hidden, index_q, weights, extra: seen["score"].append(index_q),
    )

    attn = NS(
        layer_name="layer.0",
        kv_cache=NS(numel=lambda: 1 if prefill else 0),
        impl=NS(record_logical_topk_ready=lambda: seen["ready"].append(True)),
    )
    if prefill:
        forward_context = NS(
            attn_metadata={
                attn.layer_name: NS(num_prefills=1),
                "indexer": _Metadata(),
            },
            slot_mapping={attn.layer_name: "slot-mapping"},
        )
    else:
        # Profile / dummy run: no metadata, both caches left alone.
        forward_context = NS(attn_metadata=None, slot_mapping=None)
    upstream.get_forward_context = lambda: forward_context

    layer = NS(
        q_lora_rank=Q_LORA,
        kv_lora_rank=KV_LORA,
        qk_rope_head_dim=ROPE,
        num_local_heads=HEADS,
        qk_head_dim=QK,
        v_head_dim=V,
        _packed=[torch.zeros(GEMM1_N, K), torch.zeros(GEMM2_N, K)],
        dsa_indexer=indexer,
        mla_attn=NS(mla_attn=attn),
        q_a_layernorm=NS(weight=torch.ones(2)),
        kv_a_layernorm=NS(weight=torch.ones(2)),
    )
    hidden = torch.zeros(T, K)
    result = upstream.KimiK3DSAAttention._fused_attention(layer, hidden)
    return torch, result, seen


def test_install_replaces_target_and_records_the_original(dsa_patch):
    module, upstream, utils = dsa_patch.module, dsa_patch.upstream, dsa_patch.utils
    installed = upstream.KimiK3DSAAttention._fused_attention
    assert installed is module._fused_attention
    marker = getattr(installed, "__vllm_sail_patch__", None)
    assert marker is not None and marker[FULL_TARGET] is dsa_patch.original
    assert module._upstream_fused_attention is dsa_patch.original

    (record,) = [r for r in utils.PATCH_REGISTRY if r.target == FULL_TARGET]
    assert record.kind == "class" and not record.was_missing
    assert "q.contiguous()" in record.reason and "has_prefills" in record.remove_when


def test_reapplication_is_rejected(dsa_patch):
    with pytest.raises(RuntimeError, match="already patched"):
        dsa_patch.utils.patch(
            UPSTREAM_MODULE, TARGET, reason="test", remove_when="test"
        )(lambda self, hidden_states: None)


def test_delegates_to_upstream_off_ppu(dsa_patch):
    dsa_patch.platforms.current_platform.is_ppu = lambda: False
    layer, hidden = object(), object()
    result = dsa_patch.upstream.KimiK3DSAAttention._fused_attention(layer, hidden)
    assert result == "upstream"
    assert dsa_patch.calls == [(layer, hidden)]


@pytest.mark.parametrize("prefill", [False, True])
def test_attention_op_receives_the_strided_column_slice(
    dsa_patch, monkeypatch, prefill
):
    """The packed GEMM's column slice reaches the attention op uncopied."""
    torch, result, seen = _run(dsa_patch, monkeypatch, prefill=prefill)
    assert not dsa_patch.calls

    ((q, kv_c_normed, k_pe, output, layer_name),) = seen["op"]
    assert q.shape == (T, HEADS, QK)
    assert not q.is_contiguous()
    assert q.stride() == (GEMM2_N, QK, 1)
    # Same values as the leading columns of the packed GEMM output.
    expected = (
        torch.arange(T * GEMM2_N, dtype=torch.float32)
        .reshape(T, GEMM2_N)[:, : HEADS * QK]
        .view(T, HEADS, QK)
    )
    torch.testing.assert_close(q, expected)

    assert result.shape == (T, HEADS * V) and result.dtype == torch.float32
    assert layer_name == "layer.0"
    assert kv_c_normed.shape == (T, KV_LORA) and k_pe.shape == (T, 1, ROPE)
    assert seen["ready"] == [True]
    assert len(seen["score"]) == 1


@pytest.mark.parametrize("use_fp4_cache,kind", [(False, "dsa"), (True, "mxfp4")])
def test_cache_dtype_selects_the_prologue(dsa_patch, monkeypatch, use_fp4_cache, kind):
    _, _, seen = _run(
        dsa_patch, monkeypatch, prefill=False, use_fp4_cache=use_fp4_cache
    )
    assert [recorded for recorded, _ in seen["prologue"]] == [kind]


def test_both_gemms_run_on_the_packed_weights(dsa_patch, monkeypatch):
    _, _, seen = _run(dsa_patch, monkeypatch, prefill=True)
    (hidden, input_weight), (q_c, query_weight) = seen["linear"]
    assert hidden.shape == (T, K)
    assert input_weight.shape == (GEMM1_N, K)
    assert q_c.shape == (T, Q_LORA)
    assert query_weight.shape == (GEMM2_N, K)


def test_platform_is_only_touched_inside_the_bodies():
    """Patch modules must not resolve the platform at import time."""
    tree = ast.parse(MODULE.read_text())
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            continue
        for call in ast.walk(node):
            if isinstance(call, ast.Attribute) and call.attr == "is_ppu":
                raise AssertionError(
                    f"module-scope platform access at line {call.lineno}"
                )


def test_body_never_copies_the_query():
    """The whole point of the patch: nothing forces q contiguous."""
    tree = ast.parse(MODULE.read_text())
    body = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "_fused_attention_ppu"
    )
    calls = [ast.unparse(node) for node in ast.walk(body) if isinstance(node, ast.Call)]
    assert not [call for call in calls if "contiguous" in call]
    names = {node.id for node in ast.walk(body) if isinstance(node, ast.Name)}
    assert "has_prefills" not in names


@pytest.mark.upstream_source
def test_upstream_still_copies_the_query_on_prefill(upstream_source_root):
    """The patch is dead code once upstream stops forcing q contiguous."""
    source = (upstream_source_root / UPSTREAM).read_text()
    assert "if has_prefills:" in source
    assert "q = q.contiguous()" in source
