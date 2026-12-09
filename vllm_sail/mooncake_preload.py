# SPDX-License-Identifier: Apache-2.0
"""Load mooncake_ppu_ll before anything imports deep_ep.

Both extensions vendor deep_ep::jit with GNU-unique symbols: the first one
loaded owns the process-wide JIT compiler binding. If deep_ep wins, mooncake
dispatch compiles through deep_ep's NVCC JIT (sm_89 + CUDA headers), which
cannot build the PPU sailSHMEM kernels.

This must run at ``vllm_sail`` package import (the platform-plugin hook):
upstream's ``fused_moe/all2all_utils`` calls ``has_deep_ep()`` at module scope,
which really imports deep_ep before the general-plugin enhancement patches
load. No-op off PPU or when the mooncake runtime is not installed/configured.
"""

from __future__ import annotations

import importlib.util
import os


def preload_runtime() -> None:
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
