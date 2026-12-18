# SPDX-License-Identifier: Apache-2.0
"""Qwen4Exp PCP policy stays fail-closed without torch, vLLM or a device.

Covers :mod:`vllm_sail.models.qwen4_exp.pcp_policy`: the first-milestone
enablement gate (ported from upstream PR #70326, narrowed to native BF16),
the dummy-run token budget, the global-metadata key rule and the FA3 verdict
composition.
"""

from __future__ import annotations

import pytest

from vllm_sail.models.qwen4_exp.pcp_policy import (
    PCP_GLOBAL_METADATA_SUFFIX,
    PCP_REPLICATED_BACKENDS,
    QWEN4_EXP_PCP_ARCHITECTURES,
    fa3_pcp_reason,
    global_metadata_key,
    num_tokens_for_dummy_run,
    qwen4_exp_pcp_unsupported_reason,
)

# The supported first milestone: PCP4+EP, eager, native BF16, text-only.
_SUPPORTED = dict(
    architecture="Qwen4ExpForCausalLM",
    pcp_size=4,
    tp_size=1,
    dp_size=1,
    dcp_size=1,
    cudagraph_mode="NONE",
    dtype="bfloat16",
    kv_cache_dtype="auto",
    indexer_kv_dtype="auto",
    quantization=None,
    speculative=False,
    enable_lora=False,
    multimodal=False,
    hisparse=False,
    dbo=False,
)


def test_supported_milestone_passes():
    assert qwen4_exp_pcp_unsupported_reason(**_SUPPORTED) is None


@pytest.mark.parametrize("architecture", QWEN4_EXP_PCP_ARCHITECTURES)
def test_both_architectures_pass(architecture):
    assert (
        qwen4_exp_pcp_unsupported_reason(**{**_SUPPORTED, "architecture": architecture})
        is None
    )


@pytest.mark.parametrize("kv_cache_dtype", ["auto", "bfloat16"])
def test_bf16_main_cache_spellings_pass(kv_cache_dtype):
    assert (
        qwen4_exp_pcp_unsupported_reason(
            **{**_SUPPORTED, "kv_cache_dtype": kv_cache_dtype}
        )
        is None
    )


def test_offline_fp8_quantization_passes():
    assert (
        qwen4_exp_pcp_unsupported_reason(**{**_SUPPORTED, "quantization": "fp8"})
        is None
    )


@pytest.mark.parametrize(
    "override,fragment",
    [
        ({"architecture": "DeepseekV4ForCausalLM"}, "Qwen4Exp"),
        ({"tp_size": 4}, "TP=1, DP=1 and DCP=1"),
        ({"dp_size": 2}, "TP=1, DP=1 and DCP=1"),
        ({"dcp_size": 2}, "TP=1, DP=1 and DCP=1"),
        ({"cudagraph_mode": "PIECEWISE"}, "cudagraph_mode=NONE"),
        ({"cudagraph_mode": "FULL_DECODE_ONLY"}, "cudagraph_mode=NONE"),
        ({"dtype": "float16"}, "BF16 weights"),
        ({"kv_cache_dtype": "fp8"}, "BF16 main KV cache"),
        ({"kv_cache_dtype": "fp8_e4m3"}, "BF16 main KV cache"),
        ({"indexer_kv_dtype": "fp8"}, "BF16 indexer cache"),
        ({"indexer_kv_dtype": "nvfp4"}, "BF16 indexer cache"),
        ({"quantization": "modelopt_fp4"}, "quantization scheme"),
        ({"quantization": "mxfp4"}, "quantization scheme"),
        ({"speculative": True}, "speculative"),
        ({"enable_lora": True}, "LoRA"),
        ({"multimodal": True}, "text-only"),
        ({"hisparse": True}, "HiSparse"),
        ({"dbo": True}, "dual batch overlap"),
    ],
)
def test_unsupported_combinations_fail_closed(override, fragment):
    reason = qwen4_exp_pcp_unsupported_reason(**{**_SUPPORTED, **override})
    assert reason is not None
    assert fragment in reason


@pytest.mark.parametrize("pcp_size", [0, 1])
def test_gate_is_inert_without_pcp(pcp_size):
    # Even an otherwise unsupported config passes: without PCP the ordinary
    # TP/FP8 paths own the decision, not this gate.
    assert (
        qwen4_exp_pcp_unsupported_reason(
            **{
                **_SUPPORTED,
                "pcp_size": pcp_size,
                "tp_size": 4,
                "kv_cache_dtype": "fp8",
                "quantization": "fp8",
            }
        )
        is None
    )


def test_reason_names_the_offending_value():
    reason = qwen4_exp_pcp_unsupported_reason(**{**_SUPPORTED, "tp_size": 2})
    assert "TP=2" in reason


# ---------------------------------------------------------------------------
# num_tokens_for_dummy_run
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "budget,pcp,max_num_reqs,expected",
    [
        # ceil(8192/4) + 2*8 = 2064, well under the global budget.
        (8192, 4, 8, 2064),
        # Rounding up: ceil(8191/4) = 2048.
        (8191, 4, 8, 2064),
        # The per-request slack can exceed the budget on tiny runs; the
        # global budget stays the cap.
        (16, 4, 8, 16),
        # pcp=1 keeps the full budget (no PCP partitioning).
        (8192, 1, 8, 8192),
        (8192, 0, 8, 8192),
        # Larger world sizes shrink the local share further.
        (655360, 8, 256, 82432),
    ],
)
def test_dummy_run_budget(budget, pcp, max_num_reqs, expected):
    assert num_tokens_for_dummy_run(budget, pcp, max_num_reqs) == expected


def test_dummy_run_budget_matches_upstream_formula():
    import math

    for budget in (1, 7, 4096, 327680, 655360):
        for pcp in (2, 4, 8, 16):
            for reqs in (1, 8, 256):
                expected = min(budget, math.ceil(budget / pcp) + 2 * reqs)
                assert num_tokens_for_dummy_run(budget, pcp, reqs) == expected


# ---------------------------------------------------------------------------
# metadata key rule
# ---------------------------------------------------------------------------
def test_global_metadata_key():
    assert PCP_GLOBAL_METADATA_SUFFIX == ".pcp_global"
    assert (
        global_metadata_key("model.layers.3.self_attn")
        == "model.layers.3.self_attn.pcp_global"
    )


def test_replicated_backends_are_the_recurrent_pair():
    # GDN and PLE short-conv metadata replaces the local entry; every other
    # backend's global metadata lands under the suffix.
    assert PCP_REPLICATED_BACKENDS == {"GDN_ATTN", "PLE_SHORT_CONV_ATTN"}


# ---------------------------------------------------------------------------
# fa3_pcp_reason
# ---------------------------------------------------------------------------
def test_fa3_accepts_the_qwen4_exp_shape_under_pcp():
    # Qwen3.8-Flash-Next QSA: head dim 256, 32 query heads over 2 KV heads.
    assert fa3_pcp_reason(256, 32, 2, "auto") is None
    assert fa3_pcp_reason(256, 32, 2, "bfloat16") is None


@pytest.mark.parametrize(
    "args,fragment",
    [
        ((128, 32, 2, "auto"), "head dim"),
        ((256, 64, 1, "auto"), "query heads"),
        ((256, 32, 2, "fp8"), "BF16 main KV cache"),
    ],
)
def test_fa3_rejects_what_it_rejects_without_pcp(args, fragment):
    reason = fa3_pcp_reason(*args)
    assert reason is not None
    assert fragment in reason
