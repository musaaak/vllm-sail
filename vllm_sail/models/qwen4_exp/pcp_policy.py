# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Qwen4Exp prefill context parallel (PCP) policy, torch-free.

Ports the enablement scope of upstream vLLM PR #70326 to SAIL's first
milestone: text-only Qwen3.8-Flash-Next, TP=DP=DCP=1, PCP>=2 with expert
parallelism, eager (``cudagraph_mode=NONE``), BF16 compute and caches.
Offline FP8 checkpoint quantization is allowed (compute stays BF16); PLE
cpu/disk offload is orthogonal to PCP. Everything else is fail-closed: the
gate returns a human-readable reason instead of letting an untested
combination run.

The decision is pure so ``tests/ut`` covers it on a bare interpreter; callers
in ``vllm_sail.patch`` extract the plain values from ``VllmConfig`` and raise.
"""

from __future__ import annotations

from vllm_sail.models.qwen4_exp.qsa_fa3 import (
    qsa_fa3_kv_dtype_reason,
    qsa_fa3_shape_reason,
)

#: Architectures whose PCP runs through the Qwen4Exp manager subclass.
QWEN4_EXP_PCP_ARCHITECTURES = (
    "Qwen4ExpForCausalLM",
    "Qwen4ExpForConditionalGeneration",
)

#: Global-batch metadata is stored under this suffix; the local-batch entry
#: keeps the plain layer name. Recurrent layers are the exception: their
#: metadata is built from the global batch and *replaces* the local entry,
#: because GDN/PLE run once per global request, not per PCP segment.
PCP_GLOBAL_METADATA_SUFFIX = ".pcp_global"

#: Backends whose metadata replaces the local entry under PCP (and which are
#: exempt from the per-backend ``supports_pcp`` check when DCP=1).
PCP_REPLICATED_BACKENDS = frozenset({"GDN_ATTN", "PLE_SHORT_CONV_ATTN"})

#: The first milestone gathers and writes K/V in native BF16; FP8/FP4 main
#: caches take quantized writer paths that PCP does not adapt yet.
PCP_KV_CACHE_DTYPES = ("auto", "bfloat16")

#: Likewise the indexer cache stays BF16 ("auto" resolves to "bf16").
PCP_INDEXER_KV_DTYPES = ("auto", "bf16")

#: Offline weight quantization whose compute path stays BF16: PCP shards Q
#: rows and restores BF16 hidden states, orthogonal to the FP8 GEMMs. Other
#: schemes (MXFP4, ...) take writer paths PCP does not adapt yet.
PCP_QUANTIZATIONS = (None, "fp8")


def global_metadata_key(layer_name: str) -> str:
    """The metadata key holding a layer's global-batch metadata under PCP."""
    return layer_name + PCP_GLOBAL_METADATA_SUFFIX


def num_tokens_for_dummy_run(
    global_token_budget: int, pcp_world_size: int, max_num_reqs: int
) -> int:
    """Bound local dummy rows without multiplying the global token budget.

    Each rank runs roughly ``budget / pcp`` rows, but DualChunkSwap rounding
    can add two local rows per global request. Profiling with the full global
    budget on every rank would over-allocate activation memory by ``pcp``x.
    """
    if pcp_world_size <= 1:
        return global_token_budget
    local_budget = (global_token_budget + pcp_world_size - 1) // pcp_world_size
    return min(global_token_budget, local_budget + 2 * max_num_reqs)


def qwen4_exp_pcp_unsupported_reason(
    *,
    architecture: str,
    pcp_size: int,
    tp_size: int,
    dp_size: int,
    dcp_size: int,
    cudagraph_mode: str,
    dtype: str,
    kv_cache_dtype: str,
    indexer_kv_dtype: str,
    quantization: str | None,
    speculative: bool,
    enable_lora: bool,
    multimodal: bool,
    hisparse: bool,
    dbo: bool,
) -> str | None:
    """Why this config cannot run Qwen4Exp PCP, or ``None`` if it can.

    All fields are required: a fail-closed gate must not silently pass because
    a caller forgot to report a feature. ``cudagraph_mode`` is the enum *name*
    (e.g. ``"NONE"``), ``dtype`` the resolved model dtype name (``"bfloat16"``).
    """
    if pcp_size <= 1:
        return None
    if architecture not in QWEN4_EXP_PCP_ARCHITECTURES:
        return (
            "Qwen4Exp PCP policy only covers "
            f"{QWEN4_EXP_PCP_ARCHITECTURES}, got {architecture!r}"
        )
    if tp_size != 1 or dp_size != 1 or dcp_size != 1:
        return (
            "Qwen4Exp PCP requires TP=1, DP=1 and DCP=1, got "
            f"TP={tp_size}, DP={dp_size}, DCP={dcp_size}"
        )
    if cudagraph_mode != "NONE":
        return (
            "Qwen4Exp PCP currently requires cudagraph_mode=NONE, got "
            f"{cudagraph_mode!r}"
        )
    if dtype != "bfloat16":
        return f"Qwen4Exp PCP requires native BF16 weights, got dtype={dtype!r}"
    if kv_cache_dtype not in PCP_KV_CACHE_DTYPES:
        return (
            "Qwen4Exp PCP requires a BF16 main KV cache, got "
            f"kv_cache_dtype={kv_cache_dtype!r}"
        )
    if indexer_kv_dtype not in PCP_INDEXER_KV_DTYPES:
        return (
            "Qwen4Exp PCP requires a BF16 indexer cache, got "
            f"indexer_kv_dtype={indexer_kv_dtype!r}"
        )
    if quantization not in PCP_QUANTIZATIONS:
        return (
            "Qwen4Exp PCP does not support this quantization scheme, got "
            f"quantization={quantization!r}"
        )
    if speculative:
        return "Qwen4Exp PCP does not support speculative decoding"
    if enable_lora:
        return "Qwen4Exp PCP does not support LoRA"
    if multimodal:
        return "Qwen4Exp PCP is text-only; use --language-model-only"
    if hisparse:
        return "Qwen4Exp PCP does not support HiSparse"
    if dbo:
        return "Qwen4Exp PCP does not support dual batch overlap"
    return None


def fa3_pcp_reason(
    head_size: int, num_heads: int, num_kv_heads: int, kv_cache_dtype: str
) -> str | None:
    """Why the FA3 CUDA QSA kernel cannot run under PCP, or ``None``.

    PCP adds no FA3 constraint beyond the ordinary shape/dtype verdict: the
    owner writes the gathered global K/V into every rank's cache *before*
    calling ``impl.forward`` on the same stream, and FA3 reads local Q rows
    with local block tables (global logical positions) against that cache.
    """
    return qsa_fa3_shape_reason(head_size, num_heads, num_kv_heads) or (
        qsa_fa3_kv_dtype_reason(kv_cache_dtype)
    )


__all__ = [
    "PCP_GLOBAL_METADATA_SUFFIX",
    "PCP_INDEXER_KV_DTYPES",
    "PCP_KV_CACHE_DTYPES",
    "PCP_QUANTIZATIONS",
    "PCP_REPLICATED_BACKENDS",
    "QWEN4_EXP_PCP_ARCHITECTURES",
    "fa3_pcp_reason",
    "global_metadata_key",
    "num_tokens_for_dummy_run",
    "qwen4_exp_pcp_unsupported_reason",
]
