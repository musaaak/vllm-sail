# SPDX-License-Identifier: Apache-2.0
"""Device half of QSA attention token sharding: two all-to-alls around FA3.

Within a KV-head group every rank holds the same KV cache but different query
heads. This wrapper gives each rank a zigzag slice of the query rows instead:

1. Forward exchange: query and the pre-sigmoid output gate travel together as
   one ``[T, 2H, D]`` tensor (the gate is per-head, per-dim, so it needs the
   same permutation). Each rank sends peer ``g`` the rows peer ``g`` owns and
   receives every peer's heads for its own rows: ``[T_rank, G*H, D]``.
2. One FA3 QSA call over the local rows with all ``G*H`` heads. FA3 treats
   every row as its own one-token batch (``cu_seqlens_q`` arange + per-row
   ``seqused_k``), so rows are independent and the KV walk per rank halves.
3. Return exchange: the gated output splits back into per-peer head chunks;
   each rank scatters the received blocks into the caller's full ``[T, H, D]``
   output at their original rows.

Split sizes and row windows are host-side integers derived from ``T`` (no
device sync), and every rank in the group computes the same gate decision from
replicated inputs, so the two collectives cannot deadlock.

Unlike the indexer's integer selection, the attention output is bf16 and FA3
picks its split-KV count per call shape: sharded and unsharded runs can differ
in the last rounding bits. Greedy tokens are expected to agree; logprobs are
compared with a tolerance, not bit-for-bit.
"""

from __future__ import annotations

import torch
import torch.distributed as dist

from vllm_sail.models.qwen4_exp.qsa_attn_shardq import (
    exchange_counts,
    peer_windows,
    shardq_windows,
)


def _window_ids(
    windows: tuple[tuple[int, int], ...], device: torch.device
) -> torch.Tensor:
    return torch.cat(
        [torch.arange(start, end, device=device) for start, end in windows]
    )


def shardq_fa3_sparse_attention(
    inner,
    query: torch.Tensor,
    kv_cache: torch.Tensor,
    *,
    block_indices: torch.Tensor,
    positions: torch.Tensor,
    compress_ratio: int,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    output: torch.Tensor,
    output_gate: torch.Tensor,
    head_size: int,
    scale: float,
    workspace,
    replicas: int,
    rank: int,
    group,
) -> None:
    """Run one FA3 QSA step with the query rows sharded over the KV-head group.

    Args:
        inner: the unsharded :func:`qsa_fa3_sparse_attention`.
        replicas: group size ``G`` (TP ranks sharing one KV head).
        rank: this rank's index within the group.
        group: the group's NCCL device subgroup.
        Remaining args: exactly ``inner``'s contract; ``output`` is the
            caller's full ``[T, H, D]`` tensor, written in place.
    """
    num_tokens, heads, dim = query.shape
    device = query.device
    counts = exchange_counts(num_tokens, replicas)
    num_local = counts[rank]

    # Forward exchange: [T, 2H, D] -> [G, T_rank, 2H, D], query and gate
    # interleaved per source so one collective moves both. Every peer sends
    # this rank its num_local rows, so the receive splits are equal even when
    # T % replicas leaves the send counts one apart.
    qg = torch.cat([query, output_gate.view(query.shape)], dim=1)
    send = qg.index_select(0, _window_ids(peer_windows(num_tokens, replicas), device))
    recv = qg.new_empty((replicas, num_local, 2 * heads, dim))
    # NCCL reads the uint8 splits as bytes while a dtype view keeps dim 0 in
    # rows, so both buffers go flat: splits are row counts times row bytes.
    row_bytes = 2 * heads * dim * qg.element_size()
    dist.all_to_all_single(
        recv.view(torch.uint8).reshape(-1),
        send.view(torch.uint8).reshape(-1),
        output_split_sizes=[num_local * row_bytes] * replicas,
        input_split_sizes=[c * row_bytes for c in counts],
        group=group,
    )
    qg_local = recv.view(replicas, num_local, 2, heads, dim)
    q_local = (
        qg_local[:, :, 0].permute(1, 0, 2, 3).reshape(num_local, replicas * heads, dim)
    )
    gate_local = (
        qg_local[:, :, 1].permute(1, 0, 2, 3).reshape(num_local, replicas * heads, dim)
    )

    local_ids = _window_ids(shardq_windows(num_tokens, replicas, rank), device)
    out_local = query.new_empty((num_local, replicas * heads, head_size))
    inner(
        q_local,
        kv_cache,
        block_indices=block_indices.index_select(0, local_ids),
        positions=positions.index_select(0, local_ids),
        compress_ratio=compress_ratio,
        block_table=block_table,
        token_to_req=token_to_req.index_select(0, local_ids),
        output=out_local,
        output_gate=gate_local,
        head_size=head_size,
        scale=scale,
        workspace=workspace,
    )

    # Return exchange: one head chunk per destination, scattered back to the
    # rows each source owns.
    send_out = torch.stack(out_local.chunk(replicas, dim=1))
    recv_out = output.new_empty((num_tokens, heads, head_size))
    out_row_bytes = heads * head_size * output.element_size()
    dist.all_to_all_single(
        recv_out.view(torch.uint8).reshape(-1),
        send_out.view(torch.uint8).reshape(-1),
        output_split_sizes=[c * out_row_bytes for c in counts],
        input_split_sizes=None,
        group=group,
    )
    offset = 0
    for start, end in peer_windows(num_tokens, replicas):
        output.index_copy_(
            0,
            torch.arange(start, end, device=device),
            recv_out[offset : offset + (end - start)],
        )
        offset += end - start
