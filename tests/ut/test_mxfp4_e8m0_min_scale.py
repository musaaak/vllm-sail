# SPDX-License-Identifier: Apache-2.0
"""Bare-CPU regression for the V900 MXFP4 E8M0 minimum-scale decode (issue #630).

Executes the real ``vllm_sail/utils/deep_gemm.py._mxfp4_e8m0_scales_to_fp32``
body against an exact-bit tensor double so the always-on CPU CI gate pins the
FP32 bit patterns without requiring torch, triton, or a device.
"""

from __future__ import annotations

import math
import struct
from types import SimpleNamespace

from tests.support.source import function


class _E8M0Tensor:
    """Exact-bit stand-in for a 1-D uint8/int32 tensor (bare CPU, no torch)."""

    def __init__(self, data: list[int], dtype: str) -> None:
        self.data = list(data)
        self.dtype = dtype

    def to(self, dtype: str) -> _E8M0Tensor:
        assert dtype == "int32", f"unexpected cast target {dtype!r}"
        return _E8M0Tensor(self.data, "int32")

    def __lshift__(self, shift: int) -> _E8M0Tensor:
        # E8M0 bytes stay positive as int32 (255 << 23 < 2 ** 31).
        return _E8M0Tensor([value << shift for value in self.data], self.dtype)

    def __eq__(self, other: object) -> _E8M0Tensor:  # pragma: no cover - trivial
        return _E8M0Tensor([value == other for value in self.data], "bool")

    __hash__ = None  # type: ignore[assignment]

    def view(self, dtype: str) -> list[float]:
        assert dtype == "float32", f"unexpected view target {dtype!r}"
        return [
            struct.unpack("<f", struct.pack("<I", value & 0xFFFFFFFF))[0]
            for value in self.data
        ]


def _fake_e8m0_torch() -> SimpleNamespace:
    def where(cond: _E8M0Tensor, on_true: _E8M0Tensor, on_false: _E8M0Tensor):
        return _E8M0Tensor(
            [
                t if c else f
                for c, t, f in zip(cond.data, on_true.data, on_false.data, strict=True)
            ],
            "int32",
        )

    def full_like(tensor: _E8M0Tensor, value: int) -> _E8M0Tensor:
        return _E8M0Tensor([value] * len(tensor.data), tensor.dtype)

    return SimpleNamespace(
        int32="int32", float32="float32", where=where, full_like=full_like
    )


def test_v900_decoder_keeps_minimum_e8m0_scale_bits() -> None:
    """Issue #630: byte 0 must decode to the FP32 bits of 2**-127, not +0.0.

    Runs the real ``vllm_sail/utils/deep_gemm.py._mxfp4_e8m0_scales_to_fp32``
    body against an exact-bit tensor double and pins every FP32 bit pattern,
    including the untouched ordinary exponents.
    """
    decoder = function(
        "vllm_sail/utils/deep_gemm.py",
        "_mxfp4_e8m0_scales_to_fp32",
        {"torch": _fake_e8m0_torch()},
    )
    out = decoder(_E8M0Tensor([0, 1, 127, 254, 255], "uint8"))

    def bits(value: float) -> int:
        return struct.unpack("<I", struct.pack("<f", value))[0]

    # Byte 0 is the minimum scale 2**-127: subnormal bits 0x00400000.
    assert bits(out[0]) == 0x00400000
    assert out[0] == 2.0**-127
    # Ordinary bytes keep the plain exponent-field mapping verbatim.
    assert bits(out[1]) == 0x00800000
    assert bits(out[2]) == bits(1.0)
    assert out[2] == 1.0
    assert bits(out[3]) == 0x7F000000
    assert out[3] == 2.0**127
    # Byte 255 still yields all-ones exponent bits (no behavior change).
    assert bits(out[4]) == 0x7F800000
    assert math.isinf(out[4]) and out[4] > 0

    # The block the issue describes: an E2M1 value of 6 under byte 0 keeps
    # its contribution instead of collapsing to +0.0.
    assert 6.0 * out[0] == 6.0 * 2.0**-127
