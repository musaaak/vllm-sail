# SPDX-License-Identifier: Apache-2.0
"""Check local BF16 expert shapes without importing device code."""

from types import SimpleNamespace as NS

import pytest

from tests.support.source import function


@pytest.mark.parametrize(
    "v900,hidden,shard,weight,expected",
    [
        (True, 2560, 80, None, False),
        (True, 2560, 128, None, True),
        (True, 2576, 128, None, False),
        (False, 2560, 80, None, True),
        (True, 2560, 80, "quantized", True),
    ],
)
def test_local_gemm_alignment(v900, hidden, shard, weight, expected):
    base = NS(is_supported_config=lambda *_: (True, None))
    check = function(
        "vllm_sail/model_executor/layers/fused_moe/experts/deep_gemm_moe.py",
        "PPUDeepGemmExperts.is_supported_config",
        {
            "mk": NS(FusedMoEExperts=base),
            "torch": NS(bfloat16="bf16"),
            "is_ppu_17": lambda: v900,
        },
    )
    config = NS(
        in_dtype="bf16", hidden_dim=hidden, intermediate_size_per_partition=shard
    )
    assert check(None, config, weight, None, None)[0] is expected
    base.is_supported_config = lambda *_: (False, "unsupported format")
    assert check(None, config, weight, None, None) == (False, "unsupported format")
