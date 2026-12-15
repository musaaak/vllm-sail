# SPDX-License-Identifier: Apache-2.0
"""Triton port of upstream's CuTeDSL DCP ShardQ context push kernel.

Upstream ``vllm.v1.attention.ops.dcp_shardq.gather.DcpContextPushKernel`` is
SM100-only (CuTeDSL with inline SM100 PTX). This module reproduces its byte
movement semantics on PPU with Triton, following the peer-pointer store idiom
of ``vllm.v1.attention.ops.shardq._shard_q_kernel``.

Under DCP (interleave 1) rank ``r`` of ``W`` stores global token ``t`` iff
``t % W == r``, at local position ``t // W`` of its MLA and indexer caches.
The kernel copies the rank's tokens byte for byte to their global positions
in every rank's symmetric-memory workspace, which holds each request's tokens
in order in dense 64-token pages of the same formats. Program (x, y) moves
eight local tokens of request y. MLA entries stop at the prior context (each
rank writes the new tokens' MLA entries itself); indexer entries push values
and their trailing 4-byte scales as two sections.
"""

from __future__ import annotations

import torch
from vllm.triton_utils import tl, triton
from vllm.v1.attention.ops.dcp_shardq import PAGE_TOKENS

_TOKENS_PER_CTA = 8
_CTAS_PER_PAGE = PAGE_TOKENS // _TOKENS_PER_CTA
_COPY_BLOCK = 128


@triton.jit
def _copy_section(
    src_ptr,
    dst_addrs,
    dst_base,
    dst_page,
    dst_token,
    num_tokens,
    first_token,
    section: tl.constexpr,
    token_bytes: tl.constexpr,
    page_bytes: tl.constexpr,
    WORLD: tl.constexpr,
):
    """Copy ``num_tokens`` rows of ``token_bytes`` from one local page section
    into the same section of every peer's workspace page."""
    offs_t = first_token + tl.arange(0, 8)
    tmask = tl.arange(0, 8) < num_tokens
    for c0 in tl.static_range(0, token_bytes, 128):
        cols = c0 + tl.arange(0, 128)
        mask = tmask[:, None] & (cols < token_bytes)[None, :]
        src_off = section + offs_t[:, None] * token_bytes + cols[None, :]
        vals = tl.load(src_ptr + src_off, mask=mask, other=0)
        dst_off = (
            dst_base
            + dst_page[:, None] * page_bytes
            + section
            + dst_token[:, None] * token_bytes
            + cols[None, :]
        )
        for peer in tl.static_range(WORLD):
            dst = tl.load(dst_addrs + peer).to(tl.pointer_type(tl.uint8))
            tl.store(dst + dst_off, vals, mask=mask)


@triton.jit
def _dcp_context_push_kernel(
    mla_cache,
    mla_block_stride,
    mla_pages_per_block,
    mla_block_table,
    mla_bt_stride,
    index_cache,
    index_block_stride,
    index_block_table,
    index_bt_stride,
    seq_lens,
    query_start_loc,
    dst_block_table,
    dst_bt_stride,
    dst_addrs,
    dst_index_offset,
    rank,
    WORLD: tl.constexpr,
    MLA_BYTES: tl.constexpr,
    INDEX_BYTES: tl.constexpr,
):
    pid = tl.program_id(0)
    req = tl.program_id(1)
    page = pid // 8
    local0 = (pid % 8) * 8

    seq_len = tl.load(seq_lens + req).to(tl.int64)
    query_len = (
        tl.load(query_start_loc + req + 1) - tl.load(query_start_loc + req)
    ).to(tl.int64)
    context_len = seq_len - query_len
    # The request's local tokens: t < n with t % WORLD == rank.
    local_seq_len = tl.maximum(seq_len - rank + WORLD - 1, 0) // WORLD
    local_context_len = tl.maximum(context_len - rank + WORLD - 1, 0) // WORLD
    first_local = page * 64 + local0
    num_index = tl.minimum(tl.maximum(local_seq_len - first_local, 0), 8)
    num_mla = tl.minimum(tl.maximum(local_context_len - first_local, 0), 8)
    if num_index > 0:
        # Local page j holds global tokens [W*64*j, W*64*(j+1)).
        dst_page0 = tl.load(dst_block_table + req * dst_bt_stride).to(tl.int64)
        offs_t = tl.arange(0, 8)
        token = (local0 + offs_t) * WORLD + rank
        dst_page = dst_page0 + WORLD * page + token // 64
        dst_token = token % 64

        # MLA blocks may span several pages.
        mla_block = tl.load(
            mla_block_table + req * mla_bt_stride + page // mla_pages_per_block
        ).to(tl.int64)
        mla_src = (
            mla_cache
            + mla_block * mla_block_stride
            + (page % mla_pages_per_block) * (64 * MLA_BYTES)
        )
        _copy_section(
            mla_src,
            dst_addrs,
            0,
            dst_page,
            dst_token,
            num_mla,
            local0,
            0,
            MLA_BYTES,
            64 * MLA_BYTES,
            WORLD,
        )

        index_block = tl.load(index_block_table + req * index_bt_stride + page).to(
            tl.int64
        )
        index_src = index_cache + index_block * index_block_stride
        # An indexer page holds its tokens' values, then their scales.
        _copy_section(
            index_src,
            dst_addrs,
            dst_index_offset,
            dst_page,
            dst_token,
            num_index,
            local0,
            0,
            INDEX_BYTES - 4,
            64 * INDEX_BYTES,
            WORLD,
        )
        _copy_section(
            index_src,
            dst_addrs,
            dst_index_offset,
            dst_page,
            dst_token,
            num_index,
            local0,
            64 * (INDEX_BYTES - 4),
            4,
            64 * INDEX_BYTES,
            WORLD,
        )


class DcpShardQPushTriton:
    """Drop-in replacement for upstream's ``DCP_CONTEXT_PUSH_KERNEL`` call
    contract (same keyword arguments and cache-layout assertions)."""

    def __init__(self) -> None:
        self._warmed: set[tuple[int, int, int]] = set()

    def __call__(
        self,
        *,
        mla_cache: torch.Tensor,
        mla_block_table: torch.Tensor,
        index_cache: torch.Tensor,
        index_block_table: torch.Tensor,
        seq_lens: torch.Tensor,
        query_start_loc: torch.Tensor,
        dst_block_table: torch.Tensor,
        max_local_pages: int,
        dst_addrs: torch.Tensor,
        dst_index_offset: int,
        rank: int,
    ) -> None:
        assert mla_cache.shape[1] % PAGE_TOKENS == 0 and index_cache.shape[1] == (
            PAGE_TOKENS
        )
        for cache in (mla_cache, index_cache):
            assert cache.element_size() == 1 and cache.stride(1) == cache.shape[2]
        mla_bytes = mla_cache.shape[-1]
        index_bytes = index_cache.shape[-1]
        assert mla_bytes % 16 == 0 and (index_bytes - 4) % 16 == 0
        grid = (max_local_pages * _CTAS_PER_PAGE, seq_lens.shape[0])
        _dcp_context_push_kernel[grid](
            mla_cache,
            mla_cache.stride(0),
            mla_cache.shape[1] // PAGE_TOKENS,
            mla_block_table,
            mla_block_table.stride(0),
            index_cache,
            index_cache.stride(0),
            index_block_table,
            index_block_table.stride(0),
            seq_lens,
            query_start_loc,
            dst_block_table,
            dst_block_table.stride(0),
            dst_addrs,
            dst_index_offset,
            rank,
            WORLD=dst_addrs.shape[0],
            MLA_BYTES=mla_bytes,
            INDEX_BYTES=index_bytes,
        )

    def register_warmup(
        self, *, world: int, mla_token_bytes: int, index_token_bytes: int
    ) -> None:
        """JIT-compile the (world, mla_bytes, index_bytes) specialization with
        a dummy single-request launch into a local scratch workspace."""
        key = (world, mla_token_bytes, index_token_bytes)
        if key in self._warmed:
            return
        self._warmed.add(key)
        device = torch.accelerator.current_device_index()
        tokens = _TOKENS_PER_CTA * world
        pages = (tokens + PAGE_TOKENS - 1) // PAGE_TOKENS
        mla_page = PAGE_TOKENS * mla_token_bytes
        index_page = PAGE_TOKENS * index_token_bytes
        workspace = torch.zeros(
            pages * (mla_page + index_page), dtype=torch.uint8, device=device
        )
        mla_cache = torch.zeros(
            (1, PAGE_TOKENS, mla_token_bytes), dtype=torch.uint8, device=device
        )
        index_cache = torch.zeros(
            (1, PAGE_TOKENS, index_token_bytes), dtype=torch.uint8, device=device
        )

        def zeros_i32(*shape):
            return torch.zeros(shape, dtype=torch.int32, device=device)

        self(
            mla_cache=mla_cache,
            mla_block_table=zeros_i32(1, 1),
            index_cache=index_cache,
            index_block_table=zeros_i32(1, 1),
            seq_lens=torch.full((1,), tokens, dtype=torch.int32, device=device),
            query_start_loc=zeros_i32(2),
            dst_block_table=zeros_i32(1, pages),
            max_local_pages=1,
            dst_addrs=torch.full(
                (world,), workspace.data_ptr(), dtype=torch.int64, device=device
            ),
            dst_index_offset=pages * mla_page,
            rank=0,
        )


DCP_SHARDQ_PUSH_KERNEL = DcpShardQPushTriton()
