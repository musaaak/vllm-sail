# SPDX-License-Identifier: Apache-2.0
"""Pure row-split policy for QSA attention token sharding (no torch, no device).

Phase 2 of QSA ShardQ: within a KV-head group (the TP ranks that replicate the
same KV head), attention is KV-bandwidth bound, so splitting the query tokens
zigzag across the group halves each rank's KV walk while an all-to-all keeps
every rank's query heads whole. The split mirrors the indexer policy
(:mod:`vllm_sail.models.qwen4_exp.qsa_indexer_shardq`): ``2 * world`` chunks
over the packed token rows, rank ``r`` owning chunks ``r`` and
``2 * world - 1 - r`` so the cheap early rows pair with the expensive late ones.

The gate fails closed on every uncertainty: a disabled knob, no KV replication
(group of one), active context or pipeline parallelism, a capturing CUDA graph,
or too few rows to amortise the two exchanges.
"""

from __future__ import annotations

from vllm_sail.models.qwen4_exp.qsa_indexer_shardq import (
    chunk_bounds,
    shardq_windows,
)


def attn_shardq_reason(
    *,
    enabled: bool,
    rows: int,
    world: int,
    replicas: int,
    min_tokens: int,
    pcp_world: int,
    dcp_world: int,
    pp_world: int,
    capturing: bool,
) -> str | None:
    """Why this step must not shard attention tokens, or ``None`` if it may.

    Args:
        enabled: the opt-in knob's resolved value.
        rows: packed query rows this step (decode + prefill).
        world: tensor-parallel world size.
        replicas: TP ranks sharing one KV head (``world // total_kv_heads``).
        min_tokens: row threshold below which the exchanges cost more than
            they save.
        pcp_world / dcp_world: prefill / decode context-parallel world sizes.
        pp_world: pipeline-parallel world size; subgroup creation is only
            collective-safe when every rank runs this same step.
        capturing: whether the current CUDA stream is capturing a graph.
    """
    if not enabled:
        return "VLLM_SAIL_QSA_ATTN_SHARDQ is off"
    if replicas < 2:
        return "no KV-head replication to shard tokens within"
    if world % replicas:
        return f"TP world {world} not divisible by KV-head replicas {replicas}"
    if pcp_world != 1 or dcp_world != 1:
        return "prefill/decode context parallelism is active"
    if pp_world != 1:
        return "pipeline parallelism is active"
    if capturing:
        return "CUDA graph capture is in progress"
    if rows < min_tokens:
        return f"query rows {rows} < min tokens {min_tokens}"
    if rows < 2 * replicas:
        return f"query rows {rows} < 2 * replicas {2 * replicas}"
    return None


def exchange_counts(rows: int, world: int) -> list[int]:
    """Rows each rank owns after the zigzag split; the all-to-all split sizes.

    Rank ``r`` receives ``counts[r]`` rows from every peer (each peer sends its
    shard of rank ``r``'s windows), and sends ``counts[g]`` rows to rank ``g``.
    """
    counts = []
    for rank in range(world):
        (a_start, a_end), (b_start, b_end) = shardq_windows(rows, world, rank)
        counts.append((a_end - a_start) + (b_end - b_start))
    return counts


def peer_windows(rows: int, world: int) -> tuple[tuple[int, int], ...]:
    """Each peer's owned windows, in peer order.

    Builds the forward all-to-all send permutation (for every destination,
    the rows it owns), and scatters the return exchange (block ``s`` holds
    peer ``s``'s rows with this rank's heads).
    """
    windows: list[tuple[int, int]] = []
    for peer in range(world):
        windows.extend(shardq_windows(rows, world, peer))
    return tuple(windows)


__all__ = [
    "attn_shardq_reason",
    "chunk_bounds",
    "exchange_counts",
    "peer_windows",
    "shardq_windows",
]
