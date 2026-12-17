# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Shard Qwen4Exp QSA indexer prefill scoring over the TP group (opt-in).

Upstream's QSA indexer scores every prefill row on every TP rank: the indexer
Q/K projection is replicated and each rank runs the full selection even though
attention only needs the shared result once. ``VLLM_SAIL_QSA_INDEXER_SHARDQ=1``
splits the packed prefill rows into zigzag windows (one early, one late per
rank, balancing causal scoring cost), scores each rank's windows locally, and
all-gathers the selected block indices back. Decode rows, cache updates and
the attention itself are untouched, and per-row top-k is independent of the
row window, so the assembled selection matches the unsharded one.

This wraps the selection entry that ``QSAIndexer.forward`` lazily imports,
*after* ``qwen4_exp_qsa_fp4`` has installed its MXFP4 dispatch, so the sharded
windows reach whichever scorer that dispatch picks (DeepGEMM MXFP4 on
ZW-M890P, upstream Triton otherwise). The window rebase contract is documented
in :mod:`vllm_sail.models.qwen4_exp.qsa_indexer_shardq_forward`.
"""

from __future__ import annotations

import functools

import torch
from vllm.distributed.parallel_state import (
    get_dcp_group,
    get_pcp_group,
    get_tp_group,
)
from vllm.logger import init_logger
from vllm.models.qwen4_exp.nvidia.ops import qsa_indexer as _qsa_indexer_ops

from vllm_sail import envs
from vllm_sail.models.qwen4_exp.qsa_indexer_shardq import shardq_reason
from vllm_sail.models.qwen4_exp.qsa_indexer_shardq_forward import (
    shardq_select_paged_prefill,
)
from vllm_sail.patch.utils import patch

# Named under ``vllm`` so the activation line is visible in a real server
# (same pattern as qwen4_exp_qsa).
logger = init_logger("vllm.ppu.qsa_indexer_shardq")

_MODULE = "vllm.models.qwen4_exp.nvidia.ops.qsa_indexer"

# Imported at module scope on purpose: models/__init__ installs the MXFP4
# dispatch first, and this patch wraps whatever that dispatch installed.
_inner = _qsa_indexer_ops.qsa_select_paged_prefill


@patch(
    _MODULE,
    "qsa_select_paged_prefill",
    reason=(
        "QSA's replicated indexer scores every prefill row on every TP rank. "
        "Upstream has no row-sharded selection (ShardQ covers sparse MLA "
        "only), so this opt-in wrapper zigzag-splits the prefill rows across "
        "the TP group and all-gathers the selected block indices, cutting "
        "per-rank indexer scoring ~world-fold on long prefill."
    ),
    remove_when=(
        "upstream's QSA indexer grows a token-sharded prefill selection "
        "(e.g. a QSA ShardQ mode) that a config flag can enable."
    ),
    allow_wrapping=True,
)
@functools.wraps(_inner)
def qsa_select_paged_prefill(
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
    topk_backend: str = "auto",
) -> None:
    if envs.VLLM_SAIL_QSA_INDEXER_SHARDQ:
        tp = get_tp_group()
        reason = shardq_reason(
            enabled=True,
            rows=q.shape[0],
            world=tp.world_size,
            min_tokens=envs.VLLM_SAIL_QSA_INDEXER_SHARDQ_MIN_TOKENS,
            pcp_world=get_pcp_group().world_size,
            dcp_world=get_dcp_group().world_size,
        )
        if reason is None:
            logger.info_once(
                "Sharding QSA indexer prefill selection over TP%d "
                "(>= %d prefill rows).",
                tp.world_size,
                envs.VLLM_SAIL_QSA_INDEXER_SHARDQ_MIN_TOKENS,
            )
            shardq_select_paged_prefill(
                _inner,
                q,
                k_cache,
                page_table,
                query_start_loc,
                visible_blocks,
                token_topk,
                compress_ratio,
                max_query_len,
                block_indices,
                max_seq_len,
                topk_backend,
                world=tp.world_size,
                rank=tp.rank_in_group,
                group=tp.device_group,
            )
            return
    _inner(
        q,
        k_cache,
        page_table,
        query_start_loc,
        visible_blocks,
        token_topk,
        compress_ratio,
        max_query_len,
        block_indices,
        max_seq_len,
        topk_backend,
    )