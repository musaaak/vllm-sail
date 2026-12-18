# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Shard Qwen4Exp QSA work over TP: indexer scoring rows and attention tokens.

Two opt-in wrappers, one per QSA stage:

* ``VLLM_SAIL_QSA_INDEXER_SHARDQ=1`` splits the packed prefill rows into zigzag
  windows (one early, one late per rank, balancing causal scoring cost), scores
  each rank's windows locally, and all-gathers the selected block indices back.
  Upstream's indexer Q/K projection is replicated, so every rank otherwise runs
  the full selection. Decode rows, cache updates and the attention itself are
  untouched, and per-row top-k is independent of the row window, so the
  assembled selection matches the unsharded one bit-for-bit.

* ``VLLM_SAIL_QSA_ATTN_SHARDQ=1`` shards the FA3 attention's query rows within
  each KV-head group (the TP ranks replicating one KV head): two all-to-alls
  exchange Q+gate and the gated output, and each rank walks half the KV. See
  :mod:`vllm_sail.models.qwen4_exp.qsa_attn_shardq_forward` for the exchange
  layout and the bf16 rounding caveat.

The indexer wrapper wraps the selection entry that ``QSAIndexer.forward``
lazily imports, *after* ``qwen4_exp_qsa_fp4`` has installed its MXFP4 dispatch,
so the sharded windows reach whichever scorer that dispatch picks (DeepGEMM
MXFP4 on ZW-M890P, upstream Triton otherwise). The window rebase contract is
documented in :mod:`vllm_sail.models.qwen4_exp.qsa_indexer_shardq_forward`.
The attention wrapper replaces the FA3 entry in ``qwen4_exp_qsa``'s namespace,
so it only ever sees steps that dispatch already routed to PPU FA3; Triton
steps keep the unsharded path.
"""

from __future__ import annotations

import functools
import importlib

import torch
import torch.distributed as dist
from vllm.config import get_current_vllm_config_or_none
from vllm.distributed.parallel_state import (
    get_dcp_group,
    get_pcp_group,
    get_pp_group,
    get_tp_group,
)
from vllm.logger import init_logger
from vllm.models.qwen4_exp.nvidia.ops import qsa_indexer as _qsa_indexer_ops

from vllm_sail import envs
from vllm_sail.models.qwen4_exp.qsa_attn_shardq import attn_shardq_reason
from vllm_sail.models.qwen4_exp.qsa_attn_shardq_forward import (
    shardq_fa3_sparse_attention,
)
from vllm_sail.models.qwen4_exp.qsa_fa3 import qsa_fa3_shape_reason
from vllm_sail.models.qwen4_exp.qsa_indexer_shardq import shardq_reason
from vllm_sail.models.qwen4_exp.qsa_indexer_shardq_forward import (
    shardq_select_paged_prefill,
)
from vllm_sail.patch.utils import patch

# Named under ``vllm`` so the activation line is visible in a real server
# (same pattern as qwen4_exp_qsa).
logger = init_logger("vllm.ppu.qsa_indexer_shardq")
attn_logger = init_logger("vllm.ppu.qsa_attn_shardq")

_MODULE = "vllm.models.qwen4_exp.nvidia.ops.qsa_indexer"
_FA3_MODULE = "vllm_sail.patch.enhancement.models.qwen4_exp_qsa"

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


# Imported at module scope on purpose: models/__init__ installs the FA3
# dispatch first, and this patch replaces the entry that dispatch calls.
_fa3_dispatch = importlib.import_module(_FA3_MODULE)
_fa3_inner = _fa3_dispatch.qsa_fa3_sparse_attention

_KV_REPLICAS_CACHE: dict[int, int] = {}
_KV_GROUPS: dict[tuple[int, int], object] = {}
_ATTN_GATE_LOGGED: set[str] = set()


def _attn_gate_log(reason: str) -> None:
    if reason not in _ATTN_GATE_LOGGED:
        _ATTN_GATE_LOGGED.add(reason)
        attn_logger.info("QSA attention ShardQ stays off: %s.", reason)


def record_kv_head_replicas(tp_world: int) -> None:
    """Record the KV-head replication factor while the config context is live.

    ``Qwen4ExpQSAImpl.__init__`` runs under ``set_current_vllm_config`` during
    load, but the first attention forwards (kernel warmup, then serving) run
    outside it, so the wrapper cannot derive the factor when it needs it.
    The impl's own ``num_kv_heads`` is per-rank and cannot tell replication
    from sharding, so the total comes from the model config.
    """
    vllm_config = get_current_vllm_config_or_none()
    if vllm_config is None:
        return
    total = getattr(
        vllm_config.model_config.hf_text_config, "num_key_value_heads", 0
    )
    if total > 0 and tp_world % total == 0:
        _KV_REPLICAS_CACHE[tp_world] = tp_world // total


def _kv_head_replicas(tp_world: int) -> int:
    """TP ranks sharing one KV head; 1 (no sharding) when it cannot be told.

    Normally recorded at impl init (see :func:`record_kv_head_replicas`). The
    retry here covers a lookup before any impl was built; a None config
    context must not be cached, since warmup and serving forwards run outside
    it.
    """
    cached = _KV_REPLICAS_CACHE.get(tp_world)
    if cached is not None:
        return cached
    record_kv_head_replicas(tp_world)
    return _KV_REPLICAS_CACHE.get(tp_world, 1)


def _kv_head_group(tp, replicas: int):
    """This rank's KV-head subgroup, created collectively by the whole TP group.

    Every rank builds every subgroup in the same order (``new_group`` is a
    world-wide collective) and keeps its own. Called only past the gate, whose
    inputs are replicated, so all ranks arrive here on the same step.
    """
    key = (id(tp), replicas)
    group = _KV_GROUPS.get(key)
    if group is None:
        for start in range(0, tp.world_size, replicas):
            created = dist.new_group(ranks=tp.ranks[start : start + replicas])
            if start <= tp.rank_in_group < start + replicas:
                group = created
        _KV_GROUPS[key] = group
    return group


@patch(
    _FA3_MODULE,
    "qsa_fa3_sparse_attention",
    reason=(
        "QSA attention under TP replicates each KV head across "
        "world/num_kv_heads ranks, and every rank walks the full selected KV "
        "for all tokens. Upstream ShardQ covers sparse MLA only, so this "
        "opt-in wrapper zigzag-splits the query rows within each KV-head "
        "group and exchanges Q+gate and the output with two all-to-alls, "
        "halving the per-rank KV walk on long prefill."
    ),
    remove_when=(
        "upstream's QSA attention grows a token-sharded (ShardQ) mode that a "
        "config flag can enable."
    ),
)
@functools.wraps(_fa3_inner)
def qsa_fa3_sparse_attention(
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
) -> None:
    if envs.VLLM_SAIL_QSA_ATTN_SHARDQ:
        tp = get_tp_group()
        replicas = _kv_head_replicas(tp.world_size)
        reason = attn_shardq_reason(
            enabled=True,
            rows=query.shape[0],
            world=tp.world_size,
            replicas=replicas,
            min_tokens=envs.VLLM_SAIL_QSA_ATTN_SHARDQ_MIN_TOKENS,
            pcp_world=get_pcp_group().world_size,
            dcp_world=get_dcp_group().world_size,
            pp_world=get_pp_group().world_size,
            capturing=torch.cuda.is_current_stream_capturing(),
        )
        if reason is None:
            reason = qsa_fa3_shape_reason(
                head_size, replicas * query.shape[1], kv_cache.shape[1]
            )
        if reason is None:
            attn_logger.info_once(
                "Sharding QSA attention tokens over KV-head groups of %d "
                "(TP%d, >= %d query rows).",
                replicas,
                tp.world_size,
                envs.VLLM_SAIL_QSA_ATTN_SHARDQ_MIN_TOKENS,
            )
            shardq_fa3_sparse_attention(
                _fa3_inner,
                query,
                kv_cache,
                block_indices=block_indices,
                positions=positions,
                compress_ratio=compress_ratio,
                block_table=block_table,
                token_to_req=token_to_req,
                output=output,
                output_gate=output_gate,
                head_size=head_size,
                scale=scale,
                workspace=workspace,
                replicas=replicas,
                rank=tp.rank_in_group % replicas,
                group=_kv_head_group(tp, replicas),
            )
            return
        _attn_gate_log(reason)
    _fa3_inner(
        query,
        kv_cache,
        block_indices=block_indices,
        positions=positions,
        compress_ratio=compress_ratio,
        block_table=block_table,
        token_to_req=token_to_req,
        output=output,
        output_gate=output_gate,
        head_size=head_size,
        scale=scale,
        workspace=workspace,
    )