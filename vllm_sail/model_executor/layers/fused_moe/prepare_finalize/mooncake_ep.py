# SPDX-License-Identifier: Apache-2.0
"""Prepare/Finalize using MooncakeEP PPU low-latency dispatch/combine.

Skeleton follows ``deepep_ll.py``; the Mooncake PPU LL transport differs in:
- ``dispatch``/``combine`` take an all-ones ``active_ranks`` mask and require
  ``timeout_us=-1``;
- ``async_finish`` and ``return_recv_hook`` are mutually exclusive;
- dispatch payloads are bf16 or fp8 (1x128 groups) only — mxfp4/int8 activation
  quantization happens locally in ``_do_quant`` after a bf16 dispatch;
- ``use_fp8=None`` defaults to True on PPU, so bf16 must pass False explicitly.
"""

from collections.abc import Callable

import torch
import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.config import FusedMoEQuantConfig
from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import (
    TopKWeightAndReduceDelegate,
)
from vllm.model_executor.layers.fused_moe.utils import (
    moe_kernel_quantize_input,
    normalize_batched_scales_shape,
)
from vllm.platforms import current_platform
from vllm.v1.worker.ubatching import (
    dbo_current_ubatch_id,
    dbo_enabled,
    dbo_maybe_run_recv_hook,
)

from vllm_sail import envs as ppu_envs
from vllm_sail.distributed.device_communicators.mooncake_ep import (
    MOONCAKE_EP_HIDDEN_ALIGN,
    MOONCAKE_EP_MAX_HIDDEN,
    MOONCAKE_EP_MIN_HIDDEN,
)

logger = init_logger(__name__)

MOONCAKE_EP_QUANT_BLOCK_SIZE = 128


class MooncakeEPPrepareAndFinalize(mk.FusedMoEPrepareAndFinalizeModular):
    """Prepare/Finalize using MooncakeEP low-latency kernels."""

    @staticmethod
    def maybe_roundup_layer_hidden_size(hidden_size: int) -> int:
        align = MOONCAKE_EP_HIDDEN_ALIGN
        rounded = ((hidden_size + align - 1) // align) * align
        rounded = max(rounded, MOONCAKE_EP_MIN_HIDDEN)
        if rounded > MOONCAKE_EP_MAX_HIDDEN:
            raise ValueError(
                f"Hidden Size {hidden_size} is greater than the "
                f"maximum supported hidden size {MOONCAKE_EP_MAX_HIDDEN}"
            )
        return rounded

    def __init__(
        self,
        buffer,
        active_ranks: torch.Tensor,
        max_tokens_per_rank: int,
        num_dispatchers: int,
        use_fp8_dispatch: bool = False,
        global_to_physical: torch.Tensor | None = None,
        physical_to_global: torch.Tensor | None = None,
        local_expert_global_ids: torch.Tensor | None = None,
    ):
        super().__init__()

        self.buffer = buffer
        self.active_ranks = active_ranks
        self.max_tokens_per_rank = max_tokens_per_rank
        self.use_fp8_dispatch = use_fp8_dispatch
        # dispatch returns a handle that combine requires; one slot per
        # DBO ubatch, mirroring deepep_ll.
        self.handles: list[tuple | None] = [None, None]
        self.num_dispatchers_ = num_dispatchers

        topk_indices_dtype = self.topk_indices_dtype()

        def _maybe_cast(tensor: torch.Tensor | None) -> torch.Tensor | None:
            if tensor is None or topk_indices_dtype is None:
                return tensor
            return tensor.to(dtype=topk_indices_dtype)

        self.global_to_physical = _maybe_cast(global_to_physical)
        self.physical_to_global = _maybe_cast(physical_to_global)
        self.local_expert_global_ids = _maybe_cast(local_expert_global_ids)

    def num_dispatchers(self) -> int:
        return self.num_dispatchers_

    def output_is_reduced(self) -> bool:
        return True

    @property
    def activation_format(self) -> mk.FusedMoEActivationFormat:
        return mk.FusedMoEActivationFormat.BatchedExperts

    def max_num_tokens_per_rank(self) -> int | None:
        return self.max_tokens_per_rank

    def topk_indices_dtype(self) -> torch.dtype | None:
        return torch.int64

    def _map_global_to_physical_ids(self, topk_ids: torch.Tensor) -> torch.Tensor:
        if self.global_to_physical is None:
            return topk_ids
        return self.global_to_physical[topk_ids]

    def _do_quant(
        self,
        x: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        a1_dtype: torch.dtype,
        quant_config: FusedMoEQuantConfig,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if self.use_fp8_dispatch:
            block_k = (
                quant_config.block_shape[1]
                if quant_config.block_shape is not None
                else None
            )
            if block_k == MOONCAKE_EP_QUANT_BLOCK_SIZE:
                # The kernels quantized in 1x128 groups for us.
                x, x_scales = x
                return x, x_scales
            raise NotImplementedError(
                "MooncakeEP fp8 dispatch only supports 1x128 activation groups"
            )

        assert isinstance(x, torch.Tensor)
        q_dtype = quant_config.quant_dtype
        num_experts, max_tokens, hidden_dim = x.size()

        x = x.view((-1, hidden_dim))
        x, x_scales = moe_kernel_quantize_input(
            x,
            quant_config.a1_scale,
            q_dtype,
            quant_config.per_act_token_quant,
            quant_config.block_shape,
        )
        # For mxfp4 on PPU, x is now (E*T, H//2) uint8 and x_scales is
        # (E*T, H//32) uint8 — reshape using the quantised dimensions.
        if q_dtype == "mxfp4" and current_platform.is_ppu():
            x = x.view((num_experts, max_tokens, x.size(-1)))
        else:
            x = x.view((num_experts, -1, hidden_dim))

        if q_dtype is not None:
            assert x_scales is not None
            x_scales = normalize_batched_scales_shape(x_scales, num_experts)

        return x, x_scales

    def supports_async(self) -> bool:
        return True

    def prepare_async(
        self,
        a1: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        num_experts: int,
        expert_map: torch.Tensor | None,
        apply_router_weight_on_input: bool,
        quant_config: FusedMoEQuantConfig,
        defer_input_quant: bool = False,
    ) -> tuple[Callable, mk.ReceiverType]:
        if defer_input_quant:
            raise NotImplementedError(
                f"{self.__class__.__name__} does not support defer_input_quant=True. "
                "Please select an MoE kernel that accepts quantized inputs."
            )

        hidden_size = a1.size(1)
        assert hidden_size % MOONCAKE_EP_HIDDEN_ALIGN == 0, (
            f"MooncakeEP hidden size {hidden_size} must be a multiple of "
            f"{MOONCAKE_EP_HIDDEN_ALIGN}"
        )
        assert a1.dtype == torch.bfloat16 and a1.is_contiguous(), (
            "MooncakeEP dispatch requires contiguous bf16 activations"
        )
        if self.use_fp8_dispatch:
            assert hidden_size % 512 == 0, (
                "MooncakeEP fp8 dispatch requires hidden % 512 == 0"
            )

        a2a_idx = dbo_current_ubatch_id()

        has_per_token_scales = (
            quant_config.a1_scale.numel() != 1
            if quant_config.a1_scale is not None
            else (
                quant_config.a2_scale.numel() != 1
                if quant_config.a2_scale is not None
                else False
            )
        )
        assert not has_per_token_scales, (
            "low_latency kernels doesn't support dispatching per-token scales"
        )

        if apply_router_weight_on_input:
            topk = topk_ids.size(1)
            assert topk == 1, (
                "apply_router_weight_on_input is only implemented for topk=1"
            )
            a1 = a1 * topk_weights.to(a1.dtype)

        dispatch_topk_ids = self._map_global_to_physical_ids(topk_ids)
        # Event mode is the overlap-free debugging baseline; hook mode defers
        # the receive for compute/comm overlap. The two are mutually exclusive
        # in the Mooncake PPU LL transport.
        use_recv_hook = ppu_envs.VLLM_SAIL_MOONCAKE_EP_RECV_HOOK
        (
            expert_x,
            expert_num_tokens,
            handle,
            event,
            hook,
        ) = self.buffer.dispatch(
            a1,
            dispatch_topk_ids,
            self.active_ranks,
            self.max_tokens_per_rank,
            num_experts,
            -1,
            # None would resolve to fp8 on PPU; bf16 must be explicit.
            use_fp8=self.use_fp8_dispatch,
            async_finish=not use_recv_hook,
            return_recv_hook=use_recv_hook,
        )
        self.handles[a2a_idx] = handle

        return (
            hook if use_recv_hook else event.current_stream_wait,
            lambda: self._receiver(
                expert_x,
                expert_num_tokens,
                a1.dtype,
                quant_config,
            ),
        )

    def _receiver(
        self,
        expert_x: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        expert_num_tokens: torch.Tensor,
        a1_dtype: torch.dtype,
        quant_config: FusedMoEQuantConfig,
    ) -> mk.PrepareResultType:
        expert_x, expert_x_scale = self._do_quant(expert_x, a1_dtype, quant_config)

        expert_tokens_meta = mk.ExpertTokensMetadata(
            expert_num_tokens=expert_num_tokens, expert_num_tokens_cpu=None
        )

        return expert_x, expert_x_scale, expert_tokens_meta, None, None

    def prepare(
        self,
        a1: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        num_experts: int,
        expert_map: torch.Tensor | None,
        apply_router_weight_on_input: bool,
        quant_config: FusedMoEQuantConfig,
        defer_input_quant: bool = False,
    ) -> mk.PrepareResultType:
        if defer_input_quant:
            raise NotImplementedError(
                f"{self.__class__.__name__} does not support defer_input_quant=True. "
                "Please select an MoE kernel that accepts quantized inputs."
            )
        hook, receiver = self.prepare_async(
            a1,
            topk_weights,
            topk_ids,
            num_experts,
            expert_map,
            apply_router_weight_on_input,
            quant_config,
        )
        hook()
        return receiver()

    def _finalize(
        self,
        output: torch.Tensor,
        fused_expert_output: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        apply_router_weight_on_input: bool,
        weight_and_reduce_impl: mk.TopKWeightAndReduce,
        do_async: bool,
    ) -> tuple[Callable, Callable]:
        assert isinstance(weight_and_reduce_impl, TopKWeightAndReduceDelegate), (
            "Weight application and reduction happens in the combine kernel."
        )

        a2a_idx = dbo_current_ubatch_id()
        async_path = dbo_enabled() or do_async
        do_recv_hook = async_path and ppu_envs.VLLM_SAIL_MOONCAKE_EP_RECV_HOOK
        handle = self.handles[a2a_idx]
        assert handle is not None

        combine_topk_weights = topk_weights
        if apply_router_weight_on_input:
            combine_topk_weights = torch.ones_like(topk_weights)

        combine_topk_ids = self._map_global_to_physical_ids(topk_ids)
        dbo_maybe_run_recv_hook()
        # async_finish and return_recv_hook are mutually exclusive; the
        # synchronous path stays fully synchronous (finalize() discards the
        # returned handles, so an async event would never be waited on).
        _, event, recv_hook = self.buffer.combine(
            fused_expert_output,
            combine_topk_ids,
            combine_topk_weights,
            self.active_ranks,
            -1,
            handle,
            zero_copy=False,
            async_finish=async_path and not do_recv_hook,
            return_recv_hook=do_recv_hook,
            out=output,
        )
        if not do_recv_hook and async_path:
            recv_hook = event.current_stream_wait

        return recv_hook, lambda: None

    def finalize_async(
        self,
        output: torch.Tensor,
        fused_expert_output: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        apply_router_weight_on_input: bool,
        weight_and_reduce_impl: mk.TopKWeightAndReduce,
    ) -> tuple[Callable, Callable]:
        return self._finalize(
            output,
            fused_expert_output,
            topk_weights,
            topk_ids,
            apply_router_weight_on_input,
            weight_and_reduce_impl,
            do_async=True,
        )

    def finalize(
        self,
        output: torch.Tensor,
        fused_expert_output: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        apply_router_weight_on_input: bool,
        weight_and_reduce_impl: mk.TopKWeightAndReduce,
    ) -> None:
        self._finalize(
            output,
            fused_expert_output,
            topk_weights,
            topk_ids,
            apply_router_weight_on_input,
            weight_and_reduce_impl,
            do_async=False,
        )
