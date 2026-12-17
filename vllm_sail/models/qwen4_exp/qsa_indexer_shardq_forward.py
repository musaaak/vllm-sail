# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Device wrapper that shards one QSA prefill selection over the TP group.

``QSAIndexer.forward`` hands the prefill scorer the packed prefill segment:
``q``/``visible_blocks``/``block_indices`` are segment-relative rows, while
``query_start_loc`` keeps the batch-absolute request offsets (the kernels
rebase on ``query_start_loc[0]``). A contiguous row window ``[start, end)``
therefore runs through the *same* scorer by passing the sliced row tensors
and a clone of ``query_start_loc`` whose first element is shifted by
``+start``: every request boundary rebases to ``offset - start``, clamped by
the kernels to the window. This holds for upstream's Triton chunked scorer
and for SAIL's MXFP4 scorer, which rebases with the same first element.

Each rank scores its two zigzag windows into a padded local pack, one
``all_gather_into_tensor`` exchanges the packs, and every rank copies all
windows back into the full ``block_indices``. Per-row scoring and top-k are
independent of the row window, so the assembled selection is identical to
the unsharded one.
"""

from __future__ import annotations

from collections.abc import Callable

import torch
import torch.distributed as dist

from vllm_sail.models.qwen4_exp.qsa_indexer_shardq import (
    chunk_bounds,
    chunk_capacity,
    shardq_windows,
)


def shardq_select_paged_prefill(
    inner: Callable,
    q: torch.Tensor,
    k_cache: torch.Tensor,
    page_table: torch.Tensor,
    query_start_loc: torch.Tensor,
    visible_blocks: torch.Tensor,
    token_topk: int,
    compress_ratio: int,
    max_query_len: int,
    block_indices: torch.Tensor,
    max_seq_len: int,
    topk_backend: str,
    *,
    world: int,
    rank: int,
    group,
) -> None:
    rows = q.shape[0]
    width = block_indices.shape[1]
    cap = chunk_capacity(rows, world)

    local = block_indices.new_empty(2 * cap * width)
    for slot, (start, end) in enumerate(shardq_windows(rows, world, rank)):
        if end == start:
            continue
        window_qsl = query_start_loc.clone()
        window_qsl[0] += start
        window_out = local[slot * cap * width : (slot * cap + end - start) * width]
        inner(
            q[start:end],
            k_cache,
            page_table,
            window_qsl,
            visible_blocks[start:end],
            token_topk,
            compress_ratio,
            max_query_len,
            window_out.view(end - start, width),
            max_seq_len,
            topk_backend,
        )

    gathered = block_indices.new_empty(world * 2 * cap * width)
    dist.all_gather_into_tensor(gathered, local, group=group)
    gathered = gathered.view(world, 2, cap, width)
    for owner in range(world):
        for slot, chunk in enumerate((owner, 2 * world - 1 - owner)):
            start, end = chunk_bounds(rows, world, chunk)
            if end > start:
                block_indices[start:end].copy_(gathered[owner, slot, : end - start])
