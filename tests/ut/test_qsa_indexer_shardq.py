# SPDX-License-Identifier: Apache-2.0
"""QSA indexer ShardQ row-split policy stays usable without torch or a device.

Covers the pure half of the indexer row sharding
(:mod:`vllm_sail.models.qwen4_exp.qsa_indexer_shardq`): the zigzag windows must
tile the packed prefill segment exactly once across the TP group (a missed row
would attend with stale ``-1`` indices; a double-owned row would race the
all-gather unpack), and the gate must fail closed on every uncertainty.
"""

from __future__ import annotations

import pytest

from vllm_sail.models.qwen4_exp.qsa_indexer_shardq import (
    chunk_bounds,
    chunk_capacity,
    shardq_reason,
    shardq_windows,
)


@pytest.mark.parametrize("world", [2, 4, 8])
@pytest.mark.parametrize("rows", [4096, 8192, 128 * 1024, 10000, 16385])
def test_windows_tile_segment_exactly_once(rows: int, world: int) -> None:
    owner = [-1] * rows
    for rank in range(world):
        for start, end in shardq_windows(rows, world, rank):
            assert 0 <= start <= end <= rows
            for row in range(start, end):
                assert owner[row] == -1, f"row {row} owned twice"
                owner[row] = rank
    assert all(o >= 0 for o in owner), "unowned rows"


@pytest.mark.parametrize("world", [2, 4, 8])
def test_rank_owns_early_and_late_zigzag_chunks(world: int) -> None:
    rows = 10000
    for rank in range(world):
        assert shardq_windows(rows, world, rank) == (
            chunk_bounds(rows, world, rank),
            chunk_bounds(rows, world, 2 * world - 1 - rank),
        )
    # Rank 0 takes the cheapest and the most expensive chunk; the pairing
    # balances causal scoring cost across ranks.
    first, last = shardq_windows(rows, world, 0)
    assert first[0] == 0
    assert last[1] == rows


def test_windows_are_ascending_and_disjoint_per_rank() -> None:
    rows, world = 16385, 4
    for rank in range(world):
        (a_start, a_end), (b_start, b_end) = shardq_windows(rows, world, rank)
        assert a_end <= b_start


@pytest.mark.parametrize("world", [2, 4, 8])
@pytest.mark.parametrize("rows", [4096, 10000, 16385, 128 * 1024])
def test_chunk_capacity_bounds_every_chunk(rows: int, world: int) -> None:
    cap = chunk_capacity(rows, world)
    for chunk in range(2 * world):
        start, end = chunk_bounds(rows, world, chunk)
        assert end - start <= cap


def test_empty_windows_below_two_chunks_per_rank() -> None:
    # The gate rejects rows < 2 * world, but the split itself must still be
    # well-defined (empty windows) rather than negative.
    for rank in range(4):
        for start, end in shardq_windows(3, 4, rank):
            assert 0 <= start <= end <= 3


def _reason(**overrides) -> str | None:
    kwargs = dict(
        enabled=True,
        rows=8192,
        world=8,
        min_tokens=4096,
        pcp_world=1,
        dcp_world=1,
    )
    kwargs.update(overrides)
    return shardq_reason(**kwargs)


def test_eligible_step_shards() -> None:
    assert _reason() is None
    assert _reason(rows=4096) is None


def test_gate_fails_closed() -> None:
    assert _reason(enabled=False) is not None
    assert _reason(world=1) is not None
    assert _reason(pcp_world=2) is not None
    assert _reason(dcp_world=4) is not None
    assert _reason(rows=4095) is not None
    assert _reason(rows=8, world=8) is not None
    assert _reason(min_tokens=16384) is not None
