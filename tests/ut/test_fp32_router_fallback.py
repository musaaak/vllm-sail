# SPDX-License-Identifier: Apache-2.0
"""PPU router dispatch preserves FP32 arithmetic and upstream off-device."""

from types import SimpleNamespace as NS

from tests.support.source import function


def test_fp32_router_dispatch():
    platform = NS(is_ppu=lambda: True)
    original = object()
    weight = object()
    x = NS(float=lambda: "fp32")
    dispatch = function(
        "vllm_sail/patch/enhancement/cute_dsl_router.py",
        "fp32_router_gemm",
        {
            "current_platform": platform,
            "torch": NS(nn=NS(functional=NS(linear=lambda x, w: (x, w)))),
            "_original_fp32_router_gemm": lambda x, w: (original, x, w),
        },
    )
    assert dispatch(x, weight) == ("fp32", weight)
    platform.is_ppu = lambda: False
    assert dispatch(x, weight) == (original, x, weight)
