# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: F821
# Copied bodies resolve globals in their upstream module through bind_body.
"""PPU patches for ``vllm.v1.attention.ops.dcp_shardq.context``.

Upstream's gathered-context push kernel (``dcp_shardq/gather.py``) is CuTeDSL
with inline SM100 PTX and imports cutlass/quack at module scope, so PPU can
neither import nor run it. The context module itself is platform-neutral and
imports the kernel lazily at exactly two points, patched here:

* ``DcpShardQContext.push`` routes the push to the SAIL Triton port
  (``vllm_sail.attention.ops.dcp_shardq_push``) on PPU; other platforms
  delegate verbatim.
* ``make_dcp_shardq_planner`` is a copied body whose only change binds the
  SAIL kernel for the warmup registration; the ``_token_bytes`` eligibility
  gate and the planner partial stay verbatim.

The workspace allocation, barriers, views and plan construction in
``context.py`` need no PPU change: they run on symmetric memory, whose PPU
availability is gated by ``VLLM_SAIL_DCP_SHARDQ`` (see ``sparse_mla_shardq``).
"""

from __future__ import annotations

import torch
from vllm.platforms import current_platform
from vllm.v1.attention.ops.dcp_shardq import context as _dcp_shardq_context

from vllm_sail.patch.bodies import bind_body
from vllm_sail.patch.utils import patch

_MODULE = "vllm.v1.attention.ops.dcp_shardq.context"

_upstream_push = _dcp_shardq_context.DcpShardQContext.push
_upstream_make_dcp_shardq_planner = _dcp_shardq_context.make_dcp_shardq_planner


@patch(
    _MODULE,
    "DcpShardQContext.push",
    reason=(
        "Upstream's push lazily imports dcp_shardq.gather, whose CuTeDSL "
        "kernel uses inline SM100 PTX and whose module imports cutlass/quack "
        "at scope; PPU can neither import nor run it. Route the push to the "
        "SAIL Triton port with the same cache-layout contract and argument "
        "marshalling. Non-PPU platforms delegate verbatim."
    ),
    remove_when=(
        "upstream's DcpContextPushKernel grows a portable (non-SM100) path "
        "that PPU can run, or a platform hook for the push kernel."
    ),
)
def push(
    self,
    mla_cache: torch.Tensor,
    mla_block_table: torch.Tensor,
    index_cache: torch.Tensor,
    index_block_table: torch.Tensor,
    dst_addrs: torch.Tensor,
) -> None:
    if not current_platform.is_ppu():
        return _upstream_push(
            self, mla_cache, mla_block_table, index_cache, index_block_table, dst_addrs
        )
    # PPU MODIFICATION: begin
    # Same marshalling as the upstream push body, with the SAIL Triton kernel
    # in place of the SM100-only DCP_CONTEXT_PUSH_KERNEL.
    if self.max_local_pages:
        from vllm_sail.attention.ops.dcp_shardq_push import (
            DCP_SHARDQ_PUSH_KERNEL as DCP_CONTEXT_PUSH_KERNEL,
        )

        first = self.num_decodes
        DCP_CONTEXT_PUSH_KERNEL(
            mla_cache=mla_cache,
            mla_block_table=mla_block_table[first:],
            index_cache=index_cache,
            index_block_table=index_block_table[first:],
            seq_lens=self.seq_lens,
            query_start_loc=self.query_start_loc,
            dst_block_table=self.block_table[first:],
            max_local_pages=self.max_local_pages,
            dst_addrs=dst_addrs,
            dst_index_offset=self._index_offset,
            rank=self.rank,
        )
    # PPU MODIFICATION: end


def _make_dcp_shardq_planner_body(
    spec: KVCacheSpec, mla_layer: "MLAAttention", device: torch.device
) -> DcpShardQPlanner | None:
    """The step planner of a sparse MLA metadata builder under DCP, or None
    when DCP ShardQ cannot gather the layer's caches."""
    mla_bytes, index_bytes = _token_bytes(spec, mla_layer)
    if not mla_bytes:
        logger.warning_once(
            "DCP ShardQ needs a one-byte MLA cache in blocks of whole 64-token "
            "pages and an fp8 or MXFP4 indexer cache; DCP prefill steps keep "
            "the DCP path."
        )
        return None
    # PPU MODIFICATION: begin
    # The upstream gather module imports cutlass/quack at module scope and
    # its push kernel is SM100-only; bind the SAIL Triton port instead.
    from vllm_sail.attention.ops.dcp_shardq_push import (
        DCP_SHARDQ_PUSH_KERNEL as DCP_CONTEXT_PUSH_KERNEL,
    )
    # PPU MODIFICATION: end

    vllm_config = mla_layer._vllm_config
    world = get_dcp_group().world_size
    DCP_CONTEXT_PUSH_KERNEL.register_warmup(
        world=world, mla_token_bytes=mla_bytes, index_token_bytes=index_bytes
    )
    return partial(
        build_dcp_shardq_context,
        mla_token_bytes=mla_bytes,
        index_token_bytes=index_bytes,
        max_pages=workspace_pages(vllm_config),
        max_indexer_keys=get_max_prefill_buffer_size(vllm_config),
        max_logits_bytes=envs.VLLM_SPARSE_INDEXER_MAX_LOGITS_MB * 1024 * 1024,
        world=world,
        rank=get_dcp_group().rank_in_group,
        device=device,
    )


_make_dcp_shardq_planner_ppu = bind_body(
    _make_dcp_shardq_planner_body, _dcp_shardq_context
)


@patch(
    _MODULE,
    "make_dcp_shardq_planner",
    reason=(
        "The planner factory lazily imports the SM100-only CuTeDSL push "
        "kernel to register its JIT warmup; on PPU that import fails. The "
        "copied body binds the SAIL Triton port for the warmup registration "
        "and keeps the eligibility gate and planner partial verbatim. "
        "Non-PPU platforms delegate verbatim."
    ),
    remove_when=(
        "upstream's DcpContextPushKernel grows a portable (non-SM100) path "
        "that PPU can run, or a platform hook for the push kernel."
    ),
)
def make_dcp_shardq_planner(spec, mla_layer, device):
    if not current_platform.is_ppu():
        return _upstream_make_dcp_shardq_planner(spec, mla_layer, device)
    return _make_dcp_shardq_planner_ppu(spec, mla_layer, device)