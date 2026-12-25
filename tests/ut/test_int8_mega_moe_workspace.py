# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU coverage for aligned allocation, unequal DP workloads and EP participation."""

from types import SimpleNamespace as NS

import numpy as np
import pytest

from tests.support.source import ROOT, function
from vllm_sail.utils.mega_moe_workspace import (
    chunk_rows,
    fit_rows,
    plan_int8_workspace,
    shared_budget,
)

IMPL = ROOT / "vllm_sail/model_executor/layers/fused_moe/experts/deep_gemm_mega_moe.py"
CLASS = "PPUDeepGemmMegaMoEExperts"


def test_query_uses_native_layout_and_rounds_up_before_sizing():
    calls = []

    def query(*args, quantization):
        calls.append(args[2])
        assert args[:2] == (5, 95)
        assert args[3:] == (6, 3072, 768, "int8xint8", "swiglu", 0)
        assert args[2] % 16 == 0 and quantization is None
        return 256 + args[2] * 127, None

    api = NS(
        _C=NS(
            get_token_alignment_for_mega_moe=lambda: 16,
            get_symm_buffer_size_for_mega_moe=query,
        )
    )
    args = (api, NS(size=lambda: 5), 1001, 95, 6, 3072, 768, "swiglu")
    assert plan_int8_workspace(*args, 256 + 127 * 500) == (496, 16)
    assert len(calls) <= 7
    assert plan_int8_workspace(*args, 256 + 127 * 1008) == (1001, 16)
    assert plan_int8_workspace(*args, 256 + 127 * 1001) == (992, 16)
    with pytest.raises(RuntimeError, match="cannot fit"):
        plan_int8_workspace(*args, 100)
    with pytest.raises(RuntimeError, match="layout APIs"):
        plan_int8_workspace(NS(), *args[1:], 100)


def test_invalid_layout_fails_closed():
    with pytest.raises(RuntimeError, match="Invalid"):
        fit_rows(33, 8, 65536, lambda _: 0)
    with pytest.raises(ValueError):
        fit_rows(33, 0, 65536, lambda _: 1)
    with pytest.raises(ValueError):
        chunk_rows(5, 0, 8)


def test_memory_ceiling_uses_weakest_rank_on_cpu():
    calls = []

    def reduce(t, op, group):
        calls.append((op, group, t.item()))
        t[0] = min(t[0], 9000)

    torch = NS(
        cuda=NS(
            is_current_stream_capturing=lambda: False,
            mem_get_info=lambda: (26000, 50000),
        ),
        distributed=NS(ReduceOp=NS(MIN="min"), all_reduce=reduce),
        int64=np.int64,
        tensor=lambda values, dtype, device: np.array(values, dtype=dtype)
        if device == "cpu"
        else None,
    )
    ep = NS(world_size=3, cpu_group="cpu-ep")
    assert shared_budget(torch, ep, 18000) == 9000
    assert calls == [("min", "cpu-ep", 13000)]
    assert shared_budget(torch, ep, 8000) == 8000
    torch.cuda.is_current_stream_capturing = lambda: True
    with pytest.raises(RuntimeError, match="Warm up"):
        shared_budget(torch, ep, 18000)


@pytest.mark.parametrize("alignment", [1, 8, 16, 64])
def test_chunk_balancing_covers_rows_without_extra_collectives(alignment):
    for capacity in (alignment, 7 * alignment, 29 * alignment):
        for span in range(1, 6 * capacity + 1):
            step = chunk_rows(span, capacity, alignment)
            assert 0 < step <= capacity and step % alignment == 0
            assert (span + step - 1) // step == (span + capacity - 1) // capacity


def test_one_symmetric_allocation_and_capture_guard():
    group = object()
    calls = []
    buf = NS(buffer=NS(nbytes=4768))

    def resolve(*args):
        calls.append("size")
        return 48, 8

    def alloc(*args, **kwargs):
        assert args[:3] == (group, 120, 48)
        calls.append("alloc")
        return buf

    ns = dict(
        get_ep_group=lambda: NS(device_group=group),
        torch=NS(cuda=NS(current_device=lambda: 0)),
        mega_moe_api=lambda mode: NS(get_symm_buffer_for_mega_moe=alloc),
        MEGA_MOE_FP8_CHANNELWISE="fp8",
        logger=NS(info_once=lambda *args: None),
        resolve_int8_workspace=resolve,
    )
    get = function(IMPL, CLASS + ".get_symm_buffer", ns)
    layer = NS(
        _kernel_kwargs={"activation": "swiglu"},
        _workspace_ready=False,
        _workspace_tokens=234,
        _workspace_mib=9,
        max_num_tokens=234,
        num_experts=120,
        _workspace_eager=False,
        top_k=6,
        hidden_size=3072,
        intermediate_size=768,
        weight_format="int8",
        mma_type="int8xint8",
        _symm_buffers={},
    )
    with pytest.raises(RuntimeError, match="requires eager"):
        get(layer)
    assert calls == ["size"]
    layer._workspace_eager = True
    assert get(layer) is get(layer) is buf
    assert calls == ["size", "size", "alloc"]
    assert layer._workspace_tokens == 48 and layer._workspace_alignment == 8


@pytest.mark.parametrize("counts", [(131, 41, 0), (0, 9, 2), (23, 0, 11), (65, 65, 65)])
@pytest.mark.parametrize("metadata", [True, False])
def test_real_forward_preserves_ep_rounds_and_values(counts, metadata):
    class Tensor(np.ndarray):
        def contiguous(self):
            return self

        def add_(self, other):
            self += other

    def fake_empty(x, dtype):
        return np.empty_like(x)

    dp = NS(num_tokens_across_dp_cpu=np.array(counts))
    routes = []

    def route(**kwargs):
        routes.append(len(kwargs["topk_ids"]))
        return kwargs["topk_ids"]

    forward = function(
        IMPL,
        CLASS + ".forward",
        dict(
            envs=NS(VLLM_MOE_SKIP_PADDING=False),
            torch=NS(empty_like=fake_empty, bfloat16=None),
            mega_moe_api=lambda _: None,
            get_forward_context=lambda: NS(dp_metadata=dp),
            is_forward_context_available=lambda: metadata,
            get_ep_group=lambda: NS(world_size=len(counts)),
            eplb_map_to_physical_and_record=route,
            chunk_rows=chunk_rows,
        ),
    )
    rounds = []
    state = NS(
        logical_to_physical_map=1,
        expert_load_view=None,
        logical_replica_count=None,
        should_record_tensor=None,
        num_unpadded_tokens_tensors=None,
    )
    for count in counts:
        slices = []

        def kernel(api, buf, x, ids, weights, output, l1, l2, *, slices=slices):
            assert len(x) == len(ids) == len(weights) <= 48
            slices.append(len(x))
            output[:] = x * 2

        layer = NS(
            max_num_tokens=237,
            _workspace_tokens=48,
            _workspace_mib=5,
            _workspace_alignment=8,
            _synchronize_first_launch=lambda: None,
            _transformed=True,
            capture_fn=None,
            eplb_state=state,
            mma_type="int8xint8",
            l1_weights=None,
            l2_weights=None,
            get_symm_buffer=lambda: None,
            _run_experts=kernel,
        )
        x = np.arange(count * 3).reshape(count, 3).view(Tensor)
        out = forward(layer, x, x, x, shared_experts=lambda rows: rows + 1)
        np.testing.assert_array_equal(out, 3 * x + 1)
        assert sum(slices) == count
        rounds.append(len(slices))
    assert routes == list(counts)
    assert rounds == [((max(counts) if metadata else 237) + 47) // 48] * len(counts)
