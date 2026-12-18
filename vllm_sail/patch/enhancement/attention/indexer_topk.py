# SPDX-License-Identifier: Apache-2.0
"""Route upstream DeepSelect capability checks and calls to the SAIL wheel."""

from __future__ import annotations

import importlib.util
import sys

import torch
from vllm.model_executor.kernels.attention.dsa import sparse_mqa_logits as _sparse
from vllm.model_executor.layers import indexer_topk as _topk
from vllm.platforms import current_platform

from vllm_sail.patch.utils import patch
from vllm_sail.utils import deep_select as _sail

_AFFECTED = ">=0.33.0,<0.34.0"
_MODULE = "vllm.model_executor.layers.indexer_topk"
_SPARSE_MODULE = "vllm.model_executor.kernels.attention.dsa.sparse_mqa_logits"
_REASON = "PPU SM89 uses the SAIL BF16 DeepSelect wheel instead of vllm._deepselect_C."
_REMOVE_WHEN = (
    "vLLM exposes a platform-selectable DeepSelect provider and capability hook."
)

_original_has = _sparse.has_deep_select
_original_stride = _topk.get_deep_select_stride_requirement
_original_supported = _topk.is_deep_select_supported
_original_topk = _topk.deep_select_topk
_original_resolve = _topk.SparseIndexerTopk.resolve_backend
# PPU MODIFICATION: begin
# Captured defensively: upstream variants without the cooperative hook (and
# CPU test doubles) must not make this whole patch module unimportable. When
# the attribute is absent there is no upstream constraint list to extend, so
# the patched method contributes only the PPU-specific entry (fail closed).
_original_cooperative_constraints = getattr(
    _topk.SparseIndexerTopk, "_cooperative_constraints", None
)
# PPU MODIFICATION: end


@patch(
    _SPARSE_MODULE,
    "has_deep_select",
    reason=_REASON,
    affected_versions=_AFFECTED,
    remove_when=_REMOVE_WHEN,
)
def has_deep_select() -> bool:
    if current_platform.is_ppu():
        return _sail.is_deep_select_available()
    return _original_has()


@patch(
    _MODULE,
    "get_deep_select_stride_requirement",
    reason=_REASON,
    affected_versions=_AFFECTED,
    remove_when=_REMOVE_WHEN,
)
def get_deep_select_stride_requirement() -> tuple[int, int]:
    if current_platform.is_ppu():
        if not _sail.is_deep_select_available():
            raise RuntimeError("SAIL DeepSelect wheel is unavailable or disabled")
        return _sail._wheel().get_stride_requirement()
    return _original_stride()


@patch(
    _MODULE,
    "is_deep_select_supported",
    reason=_REASON,
    affected_versions=_AFFECTED,
    remove_when=_REMOVE_WHEN,
)
def is_deep_select_supported(input: torch.Tensor, topk: int) -> bool:
    if current_platform.is_ppu():
        return _sail.can_use_deep_select(input, topk)
    return _original_supported(input, topk)


@patch(
    _MODULE,
    "deep_select_topk",
    reason=_REASON,
    affected_versions=_AFFECTED,
    remove_when=_REMOVE_WHEN,
)
def deep_select_topk(
    input: torch.Tensor,
    topk: int,
    end: torch.Tensor | None = None,
    output_idx: torch.Tensor | None = None,
    indices_dtype: torch.dtype = torch.int32,
) -> torch.Tensor:
    if not current_platform.is_ppu():
        return _original_topk(input, topk, end, output_idx, indices_dtype)
    if output_idx is not None:
        if (
            output_idx.ndim != 2
            or output_idx.shape[0] < input.shape[0]
            or output_idx.shape[1] < topk
        ):
            raise ValueError("DeepSelect output is smaller than [rows, topk]")
        output = output_idx[: input.shape[0], :topk]
    else:
        output = None
    indices = _sail.deep_select_topk(input, topk, end, output, indices_dtype)
    return output_idx if output_idx is not None else indices


@patch(
    _MODULE,
    "SparseIndexerTopk.resolve_backend",
    reason=_REASON,
    affected_versions=_AFFECTED,
    remove_when=_REMOVE_WHEN,
)
def resolve_backend(self, logits, topk_tokens, num_rows):
    if current_platform.is_ppu() and self._backend in ("auto", "deep_select"):
        # Resolve at call time, including for objects cached before patch install.
        # CUDA's cached SM100/_HAS_DEEP_SELECT_C flags do not describe SAIL.
        if _sail.can_use_deep_select(logits, topk_tokens):
            return "deep_select"
        if self._backend == "deep_select":
            raise RuntimeError(
                "SAIL DeepSelect requires an enabled wheel, PPU SM89+, BF16 "
                "logits and a supported shape; FP32 scores are never rounded"
            )
    return _original_resolve(self, logits, topk_tokens, num_rows)


def _rebind_consumers():
    # These consumers import functions by value. Later imports naturally bind
    # the patched provider; preloaded consumers need the same replacements.
    for names, original, replacement in (
        (
            (
                "vllm.model_executor.kernels.attention.dsa.candidate_blocks",
                "vllm.model_executor.layers.sparse_mqa_indexer",
                "vllm.v1.attention.backends.mla.sparse_indexer",
            ),
            _original_has,
            has_deep_select,
        ),
        (
            (
                "vllm.model_executor.kernels.attention.dsa.candidate_blocks",
                _SPARSE_MODULE,
            ),
            _original_stride,
            get_deep_select_stride_requirement,
        ),
        (
            (
                "vllm.model_executor.kernels.attention.dsa.candidate_blocks",
                "vllm.models.step5.nvidia.ops.sparse_indexer",
            ),
            _original_supported,
            is_deep_select_supported,
        ),
        (
            (
                "vllm.model_executor.kernels.attention.dsa.candidate_blocks",
                _SPARSE_MODULE,
            ),
            _original_topk,
            deep_select_topk,
        ),
    ):
        for name in names:
            consumer = sys.modules.get(name)
            if (
                consumer is not None
                and getattr(consumer, replacement.__name__, None) is original
            ):
                patch(
                    name,
                    replacement.__name__,
                    reason=_REASON,
                    affected_versions=_AFFECTED,
                    remove_when=_REMOVE_WHEN,
                )(replacement)


@patch(
    _MODULE,
    "SparseIndexerTopk._cooperative_constraints",
    reason=(
        "cooperative_topk has no PPU implementation, but upstream treats PPU 1.7 "
        "(capability 9.0) as SM90+ and auto-selects it; the persistent kernel is "
        "the implemented PPU path."
    ),
    affected_versions=_AFFECTED,
    remove_when=_REMOVE_WHEN,
    # Upstream variants without the cooperative hook must not make this patch
    # fail to install (matches the None-tolerant capture above); on the pinned
    # 0.33 line the attribute exists and the wrap is verbatim.
    allow_missing=True,
)
def _cooperative_constraints(self, logits, topk_tokens, num_rows):
    # PPU MODIFICATION: begin (None-guarded original, see capture above)
    failures = (
        _original_cooperative_constraints(self, logits, topk_tokens, num_rows)
        if _original_cooperative_constraints is not None
        else []
    )
    # PPU MODIFICATION: end
    if current_platform.is_ppu() and current_platform.is_device_capability((9, 0)):
        # PPU 1.7 reports capability (9, 0), so upstream's SM90+ probe enables a
        # kernel the SAIL wheel does not implement. Mark it unmet so the auto
        # chain falls through to persistent_topk, which PPU does implement.
        failures = list(failures) + [
            "cooperative_topk has no PPU implementation; use persistent_topk"
        ]
    return failures


_rebind_consumers()


# QSA dispatches directly, bypassing SparseIndexerTopk's capability checks.
# The experimental Qwen package is absent in some 0.33 builds.
_QSA = "vllm.models.qwen4_exp.nvidia.ops.qsa_indexer"
try:
    _has_qsa = importlib.util.find_spec(_QSA) is not None
except ModuleNotFoundError:
    _has_qsa = False

if (
    _has_qsa
    and current_platform.is_ppu()
    and current_platform.is_device_capability((9, 0))
):

    @patch(
        _QSA,
        "_topk",
        reason="QSA selects cooperative_topk on PPU 1.7, which only provides persistent_topk.",
        affected_versions=_AFFECTED,
        remove_when="QSA checks for a registered cooperative_topk implementation.",
    )
    def _qsa_topk(
        logits: torch.Tensor,
        visible_blocks: torch.Tensor,
        token_topk: int,
        compress_ratio: int,
        block_indices: torch.Tensor,
        topk_workspace: torch.Tensor,
    ) -> None:
        torch.ops._C.persistent_topk(
            logits,
            visible_blocks,
            block_indices,
            topk_workspace,
            token_topk // compress_ratio,
            logits.shape[1],
        )

    _HC = "vllm.models.qwen4_exp.nvidia.ops.cute_dsl.hc_down_silu"
    _HC_REASON = (
        "PPU lacks the NVIDIA CuTe DSL HC kernel. Use the unfused projection and SiLU."
    )
    _HC_REMOVE = "The HC fused kernel dispatch checks for native PPU support."

    @patch(
        _HC,
        "request_hc_down_silu_warmup",
        reason=_HC_REASON,
        affected_versions=_AFFECTED,
        remove_when=_HC_REMOVE,
    )
    def _skip_hc_warmup(m_values, rank, hc, k):
        return None

    @patch(
        _HC,
        "hc_down_silu",
        reason=_HC_REASON,
        affected_versions=_AFFECTED,
        remove_when=_HC_REMOVE,
    )
    def _hc_down_silu(x, weight, rank, hc):
        from vllm.models.qwen4_exp.nvidia.hyperconnection import hc_silu

        projected = torch.nn.functional.linear(x, weight)
        return hc_silu(projected[:, :rank], hc), projected[:, rank : rank + hc]

    @patch(
        "vllm.models.qwen4_exp.nvidia.low_latency_gemm",
        "enable_qwen4_exp_low_latency_gemm",
        reason="SM90 skinny GEMM plans require NVIDIA CuTe DSL kernels on small batches.",
        affected_versions=_AFFECTED,
        remove_when="Skinny GEMM dispatch accounts for PPU support.",
    )
    def _keep_native_linear(module, dtype):
        return None
