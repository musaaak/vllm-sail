# SPDX-License-Identifier: Apache-2.0
"""DCP top-k merge: PPU portable-path routing, delegation and drift."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from tests.support.modules import load_patch
from tests.support.source import ROOT, definition

PATCH = "vllm_sail/patch/enhancement/attention/sparse_attn_indexer.py"
UPSTREAM = "vllm/model_executor/layers/sparse_attn_indexer.py"
TARGET = "vllm.model_executor.layers.sparse_attn_indexer._merge_dcp_topk_global"


@pytest.fixture
def merge(modules, monkeypatch):
    state = SimpleNamespace(ppu=True, calls=[], gathered=object())

    def upstream_merge(*args, **kwargs):
        state.calls.append(("upstream", args, kwargs))

    def pack(logits, indices, rank, world, interleave, row_starts=None):
        state.calls.append(
            ("pack", (logits, indices, rank, world, interleave, row_starts))
        )
        return "packed"

    def select(gathered, out):
        state.calls.append(("select", (gathered, out)))

    class Group:
        def all_gather(self, tensor, dim):
            state.calls.append(("all_gather", (tensor, dim)))
            return state.gathered

    class SparseAttnIndexer:
        def __init__(self, *args, **kwargs):
            pass

        def forward_native(self, *args, **kwargs):
            pass

    modules(
        "torch",
        float32="fp32",
        bfloat16="bf16",
        uint8="u8",
        dtype=object,
        Tensor=object,
    )
    modules("vllm.config", get_current_vllm_config=lambda: None)
    modules("vllm.distributed", get_dcp_group=lambda: Group())
    modules(
        "vllm.logger",
        init_logger=lambda name: SimpleNamespace(
            info=lambda *a, **k: None, warning_once=lambda *a, **k: None
        ),
    )
    modules("vllm.model_executor.custom_op", CustomOp=object)
    modules(
        "vllm.model_executor.layers.sparse_attn_indexer",
        SparseAttnIndexer=SparseAttnIndexer,
        mqa_logits_mx_inputs=lambda *a, **k: None,
        fp8_fp4_mqa_logits=lambda *a, **k: None,
        fp8_fp4_paged_mqa_logits=lambda *a, **k: None,
        _merge_dcp_topk_global=upstream_merge,
    )
    modules(
        "vllm.platforms",
        current_platform=SimpleNamespace(
            is_ppu=lambda: state.ppu,
            is_rocm=lambda: False,
            is_cuda=lambda: True,
            fp8_dtype=lambda: "fp8",
        ),
    )
    modules("vllm.utils.deep_gemm", has_deep_gemm=lambda: True)
    modules("vllm.utils.torch_utils", _encode_layer_name=lambda x: x)
    modules("vllm_sail.ops")
    modules("vllm_sail.utils.deep_gemm", is_deep_gemm_supported=lambda: True)
    modules(
        "vllm_sail.patch.enhancement.dsa_indexer_gate",
        int8_indexer_active=lambda *a, **k: False,
    )
    modules(
        "vllm.model_executor.kernels.attention.dsa.dcp_indexer_rocm",
        pack_dcp_candidates=pack,
        select_dcp_candidates=select,
    )
    mod = load_patch(PATCH)
    return SimpleNamespace(state=state, merge=mod.merge_dcp_topk_global)


def call(merge, **overrides):
    args = dict(
        logits="logits",
        topk_indices=SimpleNamespace(shape=(4, 2048)),
        topk_tokens=2048,
        dcp_rank=1,
        dcp_world_size=4,
        cp_interleave=1,
        row_starts="starts",
        logits_dtype="bf16",
        num_positions=4096,
        direct_max_rows=8,
    )
    args.update(overrides)
    merge(**args)
    return args


def test_non_ppu_delegates_verbatim(merge):
    merge.state.ppu = False
    args = call(merge.merge)
    assert merge.state.calls == [
        (
            "upstream",
            (
                args["logits"],
                args["topk_indices"],
                args["topk_tokens"],
                args["dcp_rank"],
                args["dcp_world_size"],
                args["cp_interleave"],
            ),
            {
                "row_starts": args["row_starts"],
                "logits_dtype": args["logits_dtype"],
                "num_positions": args["num_positions"],
                "direct_max_rows": args["direct_max_rows"],
            },
        )
    ]


def test_ppu_single_rank_is_noop(merge):
    call(merge.merge, dcp_world_size=1)
    assert merge.state.calls == []


def test_ppu_uses_portable_pack_gather_select(merge):
    args = call(merge.merge)
    assert merge.state.calls == [
        (
            "pack",
            (
                args["logits"],
                args["topk_indices"],
                args["dcp_rank"],
                args["dcp_world_size"],
                args["cp_interleave"],
                args["row_starts"],
            ),
        ),
        ("all_gather", ("packed", 1)),
        ("select", (merge.state.gathered, args["topk_indices"])),
    ]


@pytest.mark.upstream_source
def test_wrapper_signature_matches_upstream(upstream_source_root):
    upstream = definition(upstream_source_root / UPSTREAM, "_merge_dcp_topk_global")
    wrapper = definition(ROOT / PATCH, "merge_dcp_topk_global")
    assert [a.arg for a in wrapper.args.args] == [a.arg for a in upstream.args.args]
    assert len(wrapper.args.defaults) == len(upstream.args.defaults)
