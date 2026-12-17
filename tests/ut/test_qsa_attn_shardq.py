# SPDX-License-Identifier: Apache-2.0
"""QSA attention ShardQ exchange policy stays usable without torch or a device.

Covers the pure half of the attention token sharding
(:mod:`vllm_sail.models.qwen4_exp.qsa_attn_shardq`): the all-to-all split sizes
must partition the packed rows exactly (a lost row would leave stale output; a
double-counted row would corrupt the scatter), the send permutation must visit
every row once, and the gate must fail closed on every uncertainty.
"""

from __future__ import annotations

import pytest

from vllm_sail.models.qwen4_exp.qsa_attn_shardq import (
    attn_shardq_reason,
    exchange_counts,
    peer_windows,
)
from vllm_sail.models.qwen4_exp.qsa_indexer_shardq import shardq_windows


@pytest.mark.parametrize("world", [2, 4, 8])
@pytest.mark.parametrize("rows", [4096, 8192, 10000, 16385, 128 * 1024])
def test_exchange_counts_partition_rows(rows: int, world: int) -> None:
    counts = exchange_counts(rows, world)
    assert len(counts) == world
    assert sum(counts) == rows
    assert max(counts) - min(counts) <= 1
    for rank in range(world):
        (a_start, a_end), (b_start, b_end) = shardq_windows(rows, world, rank)
        assert counts[rank] == (a_end - a_start) + (b_end - b_start)


@pytest.mark.parametrize("world", [2, 4])
@pytest.mark.parametrize("rows", [4096, 16385])
def test_peer_windows_tile_rows_in_peer_order(rows: int, world: int) -> None:
    windows = peer_windows(rows, world)
    assert len(windows) == 2 * world
    seen = [-1] * rows
    offset = 0
    for peer in range(world):
        for start, end in windows[2 * peer : 2 * peer + 2]:
            assert (start, end) in shardq_windows(rows, world, peer)
            for row in range(start, end):
                assert seen[row] == -1
                seen[row] = peer
            offset += end - start
    assert offset == rows
    assert all(owner >= 0 for owner in seen)


def _reason(**overrides) -> str | None:
    kwargs = dict(
        enabled=True,
        rows=8192,
        world=4,
        replicas=2,
        min_tokens=4096,
        pcp_world=1,
        dcp_world=1,
        pp_world=1,
        capturing=False,
    )
    kwargs.update(overrides)
    return attn_shardq_reason(**kwargs)


def test_eligible_step_shards() -> None:
    assert _reason() is None
    assert _reason(rows=4096) is None
    assert _reason(world=8, replicas=4) is None


def test_gate_fails_closed() -> None:
    assert _reason(enabled=False) is not None
    assert _reason(replicas=1) is not None
    assert _reason(world=4, replicas=3) is not None
    assert _reason(pcp_world=2) is not None
    assert _reason(dcp_world=4) is not None
    assert _reason(pp_world=2) is not None
    assert _reason(capturing=True) is not None
    assert _reason(rows=4095) is not None
    assert _reason(rows=3, replicas=2) is not None
    assert _reason(min_tokens=16384) is not None
