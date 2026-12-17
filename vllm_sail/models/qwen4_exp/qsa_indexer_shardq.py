# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Qwen4Exp QSA indexer prefill row-sharding policy; torch-free like qsa_fa3.

The indexer Q/K projection is TP-replicated, the compressed key cache is
identical on every rank, and each query row's top-k is independent of every
other row. A prefill step's scoring rows can therefore be split across the TP
group, scored locally, and the selected block indices all-gathered back, with
no change to the attention that consumes them.

Rows are split flat over the packed prefill segment (decode rows never reach
the prefill scorer) into ``2 * world`` chunks with boundaries
``floor(i * rows / (2 * world))``; rank ``r`` owns chunk ``r`` and chunk
``2 * world - 1 - r``. The early/late pairing mirrors upstream's ShardQ zigzag
(``vllm/v1/attention/ops/shardq.py``): causal scoring cost grows with a row's
position inside its request, so an early chunk plus a late chunk balances the
per-rank work without reading any device tensor on the host.

The decision here is pure so ``tests/ut`` covers it on a bare interpreter; the
collective wrapper lives in
:mod:`vllm_sail.models.qwen4_exp.qsa_indexer_shardq_forward`.
"""

from __future__ import annotations


def shardq_reason(
    *,
    enabled: bool,
    rows: int,
    world: int,
    min_tokens: int,
    pcp_world: int,
    dcp_world: int,
) -> str | None:
    """Why this prefill selection must stay unsharded, or ``None`` to shard.

    Fail-closed: every uncertainty keeps the upstream row-parallel path.
    ``rows`` is the packed prefill row count of this step, identical on every
    rank because the indexer inputs are replicated.
    """
    if not enabled:
        return "VLLM_SAIL_QSA_INDEXER_SHARDQ is off"
    if world <= 1:
        return "tensor-parallel world size is 1"
    if pcp_world != 1 or dcp_world != 1:
        return "prefill/decode context parallelism is active"
    if rows < min_tokens:
        return f"prefill rows {rows} < min tokens {min_tokens}"
    if rows < 2 * world:
        return f"prefill rows {rows} < 2 * world {2 * world}"
    return None


def chunk_bounds(rows: int, world: int, chunk: int) -> tuple[int, int]:
    """Half-open row window of zigzag chunk ``chunk`` of ``2 * world``."""
    num_chunks = 2 * world
    return (chunk * rows // num_chunks, (chunk + 1) * rows // num_chunks)


def shardq_windows(rows: int, world: int, rank: int) -> tuple[tuple[int, int], ...]:
    """This rank's two zigzag row windows, ascending and non-overlapping."""
    return (
        chunk_bounds(rows, world, rank),
        chunk_bounds(rows, world, 2 * world - 1 - rank),
    )


def chunk_capacity(rows: int, world: int) -> int:
    """Upper bound on any zigzag chunk's row count (the all-gather pad)."""
    return (rows + 2 * world - 1) // (2 * world)
