# SPDX-License-Identifier: Apache-2.0
"""Check that device probes stay outside the BF16 dense graph."""

import pytest

pytestmark = pytest.mark.ppu


@pytest.mark.parametrize("with_bias", [False, True])
def test_dense_fullgraph(with_bias):
    import torch

    from vllm_sail.patch.enhancement.dense import ppu_unquantized_gemm
    from vllm_sail.utils.deep_gemm import is_ppu_17

    if not is_ppu_17():
        pytest.skip("Requires a PPU 1.7 worker")

    def linear(x, weight, bias):
        return ppu_unquantized_gemm(None, x, weight, bias)

    options = {"device": "cuda", "dtype": torch.bfloat16}
    x = torch.randn(16, 128, **options)
    weight = torch.randn(256, 128, **options)
    bias = torch.randn(256, **options) if with_bias else None
    compiled = torch.compile(linear, backend="eager", fullgraph=True)
    actual = compiled(x, weight, bias)
    torch.testing.assert_close(actual, linear(x, weight, bias))
