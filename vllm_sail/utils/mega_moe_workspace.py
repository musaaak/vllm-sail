# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Capacity planning for a single reusable INT8 MegaMoE symmetric allocation."""

from collections.abc import Callable
from functools import cache


def fit_rows(
    max_tokens: int,
    alignment: int,
    budget_bytes: int,
    size_for_rows: Callable[[int], int],
) -> int:
    """Find the largest aligned allocation that fits, without trial allocations."""
    if min(max_tokens, alignment, budget_bytes) <= 0:
        raise ValueError("MegaMoE capacity, alignment and budget must be positive")
    lo, hi = 0, (max_tokens + alignment - 1) // alignment
    while lo < hi:
        mid = (lo + hi + 1) // 2
        size = size_for_rows(mid * alignment)
        if size <= 0:
            raise RuntimeError("Invalid MegaMoE workspace size")
        if size <= budget_bytes:
            lo = mid
        else:
            hi = mid - 1
    if not lo:
        raise RuntimeError(
            f"MegaMoE budget {budget_bytes} bytes cannot fit {alignment} aligned rows"
        )
    return min(max_tokens, lo * alignment)


def chunk_rows(span: int, capacity: int, alignment: int) -> int:
    """Use the minimum round count and avoid a small tail on all EP ranks."""
    if span < 0 or min(capacity, alignment) <= 0:
        raise ValueError("Invalid MegaMoE span, capacity or alignment")
    if span <= capacity:
        return capacity
    rounds = (span + capacity - 1) // capacity
    unit = alignment * rounds
    return min(capacity, ((span + unit - 1) // unit) * alignment)


def plan_int8_workspace(
    api, group, max_tokens, num_experts, top_k, hidden, intermediate, activation, budget
):
    """Query the same DeepGEMM layout and alignment as SymmBuffer.__init__."""
    native = getattr(api, "_C", None)
    query = getattr(native, "get_symm_buffer_size_for_mega_moe", None)
    align = getattr(native, "get_token_alignment_for_mega_moe", None)
    if not callable(query) or not callable(align):
        raise RuntimeError(
            "Automatic INT8 workspace sizing requires DeepGEMM MegaMoE layout APIs"
        )
    alignment = int(align())

    def size(rows):
        nbytes, _ = query(
            group.size(),
            num_experts,
            rows,
            top_k,
            hidden,
            intermediate,
            "int8xint8",
            activation,
            0,
            quantization=None,
        )
        return int(nbytes)

    return fit_rows(max_tokens, alignment, budget, size), alignment


def shared_budget(torch, ep, limit_bytes: int) -> int:
    """One CPU collective before the first allocation, never in a captured graph."""
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("Warm up INT8 MegaMoE before graph capture")
    free, _ = torch.cuda.mem_get_info()
    # Leave space for transient activations. The deployment ceiling must
    # already exclude other persistent allocations, including the KV cache.
    local = min(limit_bytes, free // 2)
    if ep.world_size == 1:
        return local
    budget = torch.tensor([local], dtype=torch.int64, device="cpu")
    dist = torch.distributed
    dist.all_reduce(budget, op=dist.ReduceOp.MIN, group=ep.cpu_group)
    return int(budget.item())


@cache
def resolve_int8_workspace(
    group, max_tokens, num_experts, top_k, hidden, intermediate, activation, limit_mib
):
    """All layers of the same geometry reuse the decision and symmetric buffer."""
    import torch
    from vllm.distributed import get_ep_group

    from vllm_sail.utils.deep_gemm_mega import mega_moe_api

    ep = get_ep_group()
    if ep.device_group is not group:
        raise RuntimeError("MegaMoE workspace group changed during setup")
    budget = shared_budget(torch, ep, limit_mib << 20)
    return plan_int8_workspace(
        mega_moe_api("int8xint8"),
        group,
        max_tokens,
        num_experts,
        top_k,
        hidden,
        intermediate,
        activation,
        budget,
    )
