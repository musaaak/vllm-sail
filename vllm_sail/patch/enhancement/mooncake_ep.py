# SPDX-License-Identifier: Apache-2.0
"""Wire the ``mooncake_ep`` all2all backend into vLLM on PPU.

The pinned vLLM does not know ``mooncake_ep`` yet. This module adds it without
copying upstream bodies:

1. widen the ``All2AllBackend`` Literal (and the compiled pydantic schema) so
   ``--all2all-backend mooncake_ep`` passes config/CLI validation;
2. add ``use_mooncake_ep_kernels`` switches mirroring ``use_deepep_ll_kernels``;
3. delegate-extend ``use_batched_dp_moe`` / ``activation_format`` so the batched
   DP MoE model-runner path and the MoE oracles treat mooncake_ep like the
   DeepEP LL batched layout;
4. wrap ``CudaCommunicator.__init__`` to route the ``mooncake_ep`` selection to
   :class:`MooncakeEPAll2AllManager` through the existing LL branch.

Leaf-style: no vLLM imports at module scope; installation is explicit.
"""

from __future__ import annotations

import importlib.util
import os
from typing import Literal, get_args

_MODULE_PARALLEL = "vllm.config.parallel"
_MODULE_FUSED_MOE = "vllm.model_executor.layers.fused_moe.config"
_MODULE_CUDA_COMM = "vllm.distributed.device_communicators.cuda_communicator"

REASON = (
    "The pinned vLLM has no mooncake_ep all2all backend; PPU needs it to drive "
    "the MooncakeEP sailSHMEM low-latency transport for Kimi K3.1 MoE."
)
REMOVE_WHEN = (
    "upstream vLLM ships a mooncake_ep backend whose manager/prepare-finalize "
    "accept the Mooncake PPU LL Buffer API (active_ranks, timeout_us=-1)."
)

METADATA = (
    (f"{_MODULE_PARALLEL}.All2AllBackend", REASON, REMOVE_WHEN),
    (
        f"{_MODULE_FUSED_MOE}.MoEParallelConfig.use_mooncake_ep_kernels",
        REASON,
        REMOVE_WHEN,
    ),
    (
        f"{_MODULE_FUSED_MOE}.FusedMoEConfig.use_mooncake_ep_kernels",
        REASON,
        REMOVE_WHEN,
    ),
    (f"{_MODULE_PARALLEL}.ParallelConfig.use_batched_dp_moe", REASON, REMOVE_WHEN),
    (f"{_MODULE_FUSED_MOE}.FusedMoEConfig.activation_format", REASON, REMOVE_WHEN),
    (f"{_MODULE_CUDA_COMM}.CudaCommunicator.__init__", REASON, REMOVE_WHEN),
)

_installed = False


def preload_runtime() -> None:
    """Load mooncake_ppu_ll before anything imports deep_ep.

    Both extensions vendor deep_ep::jit with GNU-unique symbols: the first
    one loaded owns the process-wide JIT compiler binding. If deep_ep wins,
    mooncake dispatch compiles through deep_ep's NVCC JIT (sm_89 + CUDA
    headers), which cannot build the PPU sailSHMEM kernels. No-op off PPU or
    when the mooncake runtime is not installed/configured.
    """
    if os.environ.get("PPU_EP_BACKEND", "ppu-ll") != "ppu-ll":
        return
    if not os.environ.get("SAILSHMEM_DIR"):
        return
    if importlib.util.find_spec("mooncake_ppu_ll") is None:
        return
    import logging

    try:
        import mooncake_ppu_ll  # noqa: F401
    except Exception as exc:
        logging.getLogger(__name__).warning(
            "mooncake_ppu_ll preload failed (%s); mooncake_ep dispatch may "
            "bind to deep_ep's JIT instead",
            exc,
        )


def _widen_all2all_literal(logger) -> None:
    """Best-effort Literal widening, mirroring kernel_moe_backend_literal."""
    import dataclasses
    import sys

    from vllm.config import parallel as parallel_module

    existing = get_args(parallel_module.All2AllBackend)
    if "mooncake_ep" in existing:
        return

    from pydantic.dataclasses import rebuild_dataclass

    extended = Literal.__getitem__(tuple(existing) + ("mooncake_ep",))
    parallel_module.All2AllBackend = extended
    cls = parallel_module.ParallelConfig
    cls.__annotations__["all2all_backend"] = extended
    for field in dataclasses.fields(cls):
        if field.name == "all2all_backend":
            field.type = extended
    cls.__pydantic_fields__["all2all_backend"].annotation = extended
    rebuild_dataclass(cls, force=True)

    # EngineArgs holds its own reference to the old Literal object.
    arg_utils = sys.modules.get("vllm.engine.arg_utils")
    if arg_utils is not None and hasattr(arg_utils, "All2AllBackend"):
        arg_utils.All2AllBackend = extended
        engine_args = getattr(arg_utils, "EngineArgs", None)
        if engine_args is not None and "all2all_backend" in getattr(
            engine_args, "__annotations__", {}
        ):
            engine_args.__annotations__["all2all_backend"] = extended


def install() -> None:
    global _installed
    if _installed:
        return

    from vllm.logger import init_logger

    from vllm_sail.patch.utils import patch

    logger = init_logger(__name__)

    try:
        _widen_all2all_literal(logger)
    except Exception as exc:  # noqa: BLE001 - deliberate best-effort catch
        logger.warning(
            "Could not widen All2AllBackend with mooncake_ep (%s); "
            "--all2all-backend mooncake_ep will fail config validation.",
            exc,
        )

    from vllm.model_executor.layers.fused_moe import config as moe_config_module

    def _use_mooncake_ep_kernels(self) -> bool:
        return self.use_all2all_kernels and self.all2all_backend == "mooncake_ep"

    # MoEParallelConfig was renamed to FusedMoEParallelConfig upstream, which
    # also ships the switch natively; only patch a class that lacks it.
    parallel_cls = getattr(moe_config_module, "MoEParallelConfig", None) or getattr(
        moe_config_module, "FusedMoEParallelConfig", None
    )
    if parallel_cls is not None and not hasattr(
        parallel_cls, "use_mooncake_ep_kernels"
    ):
        patch(
            _MODULE_FUSED_MOE,
            f"{parallel_cls.__name__}.use_mooncake_ep_kernels",
            reason=REASON,
            remove_when=REMOVE_WHEN,
            allow_missing=True,
        )(property(_use_mooncake_ep_kernels))

    def _fused_moe_use_mooncake_ep_kernels(self) -> bool:
        return self.moe_parallel_config.use_mooncake_ep_kernels

    if not hasattr(moe_config_module.FusedMoEConfig, "use_mooncake_ep_kernels"):
        patch(
            _MODULE_FUSED_MOE,
            "FusedMoEConfig.use_mooncake_ep_kernels",
            reason=REASON,
            remove_when=REMOVE_WHEN,
            allow_missing=True,
        )(property(_fused_moe_use_mooncake_ep_kernels))

    from vllm.config import parallel as parallel_module

    _orig_use_batched_dp_moe = parallel_module.ParallelConfig.use_batched_dp_moe.fget

    @patch(
        _MODULE_PARALLEL,
        "ParallelConfig.use_batched_dp_moe",
        reason=REASON,
        remove_when=REMOVE_WHEN,
    )
    def use_batched_dp_moe(self) -> bool:
        return _orig_use_batched_dp_moe(self) or (
            self.all2all_backend == "mooncake_ep"
            and self.enable_expert_parallel
            and self.data_parallel_size > 1
        )

    _orig_activation_format = moe_config_module.FusedMoEConfig.activation_format.fget

    @patch(
        _MODULE_FUSED_MOE,
        "FusedMoEConfig.activation_format",
        reason=REASON,
        remove_when=REMOVE_WHEN,
    )
    def activation_format(self):
        from vllm.model_executor.layers.fused_moe.modular_kernel import (
            FusedMoEActivationFormat,
        )

        if self.moe_parallel_config.use_mooncake_ep_kernels:
            return FusedMoEActivationFormat.BatchedExperts
        return _orig_activation_format(self)

    from vllm.distributed.device_communicators import cuda_communicator as cuda_comm

    _orig_comm_init = cuda_comm.CudaCommunicator.__init__

    @patch(
        _MODULE_CUDA_COMM,
        "CudaCommunicator.__init__",
        reason=REASON,
        remove_when=REMOVE_WHEN,
    )
    def __init__(self, *args, **kwargs):
        from vllm.config import get_current_vllm_config
        from vllm.platforms import current_platform

        cfg = get_current_vllm_config()
        if not (
            current_platform.is_ppu()
            and cfg.parallel_config.all2all_backend == "mooncake_ep"
        ):
            return _orig_comm_init(self, *args, **kwargs)

        # Route through the existing LL branch: the branch does
        # `from .all2all import DeepEPLLAll2AllManager` at call time, so a
        # temporary module-attribute swap plus backend alias selects our
        # manager without copying the upstream if/elif chain. Construction is
        # single-threaded per worker; finally restores both names.
        from vllm.distributed.device_communicators import all2all as a2a

        from vllm_sail.distributed.device_communicators.mooncake_ep import (
            MooncakeEPAll2AllManager,
        )

        pc = cfg.parallel_config
        saved_cls = a2a.DeepEPLLAll2AllManager
        saved_backend = pc.all2all_backend
        pc.all2all_backend = "deepep_low_latency"
        a2a.DeepEPLLAll2AllManager = MooncakeEPAll2AllManager
        try:
            _orig_comm_init(self, *args, **kwargs)
        finally:
            a2a.DeepEPLLAll2AllManager = saved_cls
            pc.all2all_backend = saved_backend
            self.all2all_backend = saved_backend

    _installed = True
