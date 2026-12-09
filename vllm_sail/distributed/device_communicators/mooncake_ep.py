# SPDX-License-Identifier: Apache-2.0
"""All2All manager for MooncakeEP on PPU (sailSHMEM low-latency kernels).

The Mooncake ``Buffer`` (``mooncake.mooncake_ep_buffer``, ``PPU_EP_BACKEND=
ppu-ll``) exposes the DeepEP low-latency dispatch/combine semantics on top of
sailSHMEM. Unlike DeepEP, the buffer is sized with a single
``num_ep_buffer_bytes`` hint and bootstraps its transport lazily on the first
dispatch, so constructing the handle here never runs collective communication.
"""

from __future__ import annotations

from typing import Any

import torch
from vllm.distributed.device_communicators.base_device_communicator import (
    All2AllManagerBase,
    Cache,
)
from vllm.logger import init_logger

from vllm_sail import envs as ppu_envs

logger = init_logger(__name__)

# Kernel constraints of the vendored DeepEP LL transport (mooncake-ep/ppu-ll).
MOONCAKE_EP_MIN_HIDDEN = 512
MOONCAKE_EP_MAX_HIDDEN = 32768
MOONCAKE_EP_HIDDEN_ALIGN = 128


class MooncakeEPAll2AllManager(All2AllManagerBase):
    """MooncakeEP low-latency all2all (dispatch/combine live in prepare/finalize)."""

    def __init__(self, cpu_group, tcp_store_group=None):
        super().__init__(cpu_group, tcp_store_group)
        self.support_fault_tolerance = False
        self.handle_cache = Cache()
        self._active_ranks: torch.Tensor | None = None

    @property
    def active_ranks(self) -> torch.Tensor:
        # The PPU LL transport requires every rank to stay active. Build the
        # all-ones mask once and never mutate it: Buffer caches validation by
        # tensor identity + _version, so a stable tensor skips the .item() sync.
        if self._active_ranks is None:
            self._active_ranks = torch.ones(
                self.world_size, dtype=torch.int32, device="cuda"
            )
        return self._active_ranks

    @property
    def max_num_ep_ranks(self) -> int:
        return self.world_size

    def _make_all2all_kwargs(
        self,
        max_num_tokens_per_dp_rank: int,
        token_hidden_size: int,
        num_ep_ranks: int,
        num_global_experts: int,
        num_local_experts: int,
    ) -> dict[str, Any]:
        from mooncake.mooncake_ep_buffer import Buffer

        if num_global_experts % num_ep_ranks:
            raise ValueError(
                f"MooncakeEP needs the {num_global_experts} experts to split "
                f"evenly over {num_ep_ranks} expert-parallel ranks"
            )
        if not (
            MOONCAKE_EP_MIN_HIDDEN <= token_hidden_size <= MOONCAKE_EP_MAX_HIDDEN
            and token_hidden_size % MOONCAKE_EP_HIDDEN_ALIGN == 0
        ):
            raise ValueError(
                f"MooncakeEP hidden size {token_hidden_size} must be a "
                f"multiple of {MOONCAKE_EP_HIDDEN_ALIGN} in "
                f"[{MOONCAKE_EP_MIN_HIDDEN}, {MOONCAKE_EP_MAX_HIDDEN}]"
            )
        num_ep_buffer_bytes = Buffer.get_ep_buffer_size_hint(
            num_max_dispatch_tokens_per_rank=max_num_tokens_per_dp_rank,
            hidden=token_hidden_size,
            num_ranks=num_ep_ranks,
            num_experts=num_global_experts,
        )
        override_mb = ppu_envs.VLLM_SAIL_MOONCAKE_EP_BUFFER_MB
        if override_mb:
            num_ep_buffer_bytes = override_mb * 1024 * 1024
        return dict(group=self.cpu_group, num_ep_buffer_bytes=num_ep_buffer_bytes)

    def get_handle(self, kwargs):
        from mooncake.mooncake_ep_buffer import Buffer

        self._restore_ppu_ll_jit()
        buffer_kwargs = self._make_all2all_kwargs(**kwargs)
        logger.debug("MooncakeEP all2all args %s", buffer_kwargs)
        return self.handle_cache.get_or_create(buffer_kwargs, Buffer)

    @staticmethod
    def _restore_ppu_ll_jit() -> None:
        # deep_ep and mooncake_ppu_ll vendor the same deep_ep::jit with
        # GNU-unique symbols, so the last init_jit call owns the process-wide
        # include-path/compiler state. Importing deep_ep (sail's deepep_ll
        # prepare-finalize does at module scope) re-points that state at
        # deep_ep's CUDA-flavor headers; restore mooncake's HGCC JIT before
        # the Buffer compiles its kernels.
        from mooncake import ep

        init_jit = getattr(getattr(ep, "backend_module", None), "init_jit", None)
        if init_jit is not None:
            init_jit()

    # The LL transport is RDMA/IBGDA based; no SMs are used for communication.
    def max_sms_used(self) -> int | None:
        return 0

    def destroy(self):
        with self.handle_cache._lock:
            for _, handle in self.handle_cache._cache.items():
                handle.destroy()
            self.handle_cache._cache.clear()
