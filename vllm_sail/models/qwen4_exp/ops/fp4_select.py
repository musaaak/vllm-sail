# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DeepGEMM MXFP4 scoring for the Qwen4Exp QSA indexer.

Replaces upstream's Triton MQA kernels with DeepGEMM's FP4 average-MQA logits:
the paged kernel for uniform decode and the non-paged kernel for prefill, which
is the only route to a compressed-key scoring pass because the paged entry caps
``next_n`` at six query rows per request.

Both paths hand DeepSelect the same request-relative compressed column
indices upstream produces, so selection and index expansion are unchanged. The
public signatures mirror ``vllm.models.qwen4_exp.nvidia.ops.qsa_indexer`` so
the indexer's dispatch needs no PPU-specific arguments.
"""

from __future__ import annotations

import torch

from vllm_sail.models.qwen4_exp.ops.mxfp4 import (
    MXFP4_LOGICAL_HEAD_DIM,
    MXFP4_PACKED_HEAD_DIM,
    MXFP4_PAGE_ROWS_GRANULARITY,
    MXFP4_ROW_BYTES,
    check_qsa_fp4_cache_layout,
    gather_qsa_fp4_keys,
    qsa_quant_q_mxfp4,
)
from vllm_sail.utils.deep_gemm import (
    FP4_AVG_NUM_HEADS_SUPPORTED,
    fp4_avg_metadata_extra,
    fp4_mqa_avg_logits,
    fp4_paged_mqa_avg_logits,
    get_num_sms,
    get_paged_mqa_logits_metadata,
)

# Upstream rounds its prefill logits width to this granularity; DeepGEMM pads
# the allocation's row stride to 1024 bytes, which is DeepSelect's requirement.
_LOGITS_WIDTH_GRANULARITY = 64
# The paged kernel hard-caps the query rows it packs into one request tile.
_MAX_PAGED_NEXT_N = 6


def _round_up(value: int, multiple: int) -> int:
    return -(-value // multiple) * multiple


def _topk(
    logits: torch.Tensor,
    visible_blocks: torch.Tensor,
    block_indices: torch.Tensor,
    block_topk: int,
) -> None:
    import deep_select

    # DeepSelect scans only [0, end) per row, matching DeepGEMM's undefined
    # out-of-window logits. Keep persistent_topk's contract: negative lengths
    # (padded decode slots) clamp to zero and short rows pad with -1.
    deep_select.topk(
        logits,
        block_topk,
        end=visible_blocks.clamp(min=0),
        indices_type=torch.int32,
        return_value=False,
        output_idx=block_indices,
        idx_oob_fill_value=-1,
    )


def qsa_select_paged_decode(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    page_table: torch.Tensor,
    visible_blocks: torch.Tensor,
    token_topk: int,
    compress_ratio: int,
    decode_query_len: int,
    block_indices: torch.Tensor,
    topk_backend: str = "auto",
) -> None:
    """Score compressed decode blocks with the paged FP4 average kernel.

    ``visible_blocks`` is each row's committed-group count, which is exactly the
    paged kernel's per-row context length, so decode needs no gather: the kernel
    walks the page table itself and writes request-relative columns.

    ``k_cache`` is passed through exactly as ``bind_kv_cache`` produced it -- a
    strided slice of the combined hybrid KV block, whose ``stride(0)`` spans the
    other caches sharing that block -- and ``page_table`` stays in framework block
    ids. One framework block is one FP4 page, so ``stride(0)`` is already the page
    pitch DeepGEMM wants and the cache is scored in place. Re-paging it onto
    smaller contiguous pages instead would copy the whole cache on every call:
    71 MB per indexer call at production ``num_blocks``, twelve times per
    iteration, which is what dominated the fp4 arm's decode regression.

    ``topk_backend`` is accepted for upstream parity; this PPU MXFP4 scorer
    always selects BF16 logits through ``DeepSelect``.
    """
    del topk_backend
    assert token_topk % compress_ratio == 0
    assert block_indices.shape == (q.shape[0], token_topk // compress_ratio)
    assert decode_query_len > 0 and q.shape[0] % decode_query_len == 0
    if decode_query_len > _MAX_PAGED_NEXT_N:
        raise NotImplementedError(
            "DeepGEMM's paged FP4 average kernel packs at most "
            f"{_MAX_PAGED_NEXT_N} decode query rows per request, got "
            f"{decode_query_len}; lower --num-speculative-tokens"
        )
    num_requests = q.shape[0] // decode_query_len
    num_heads = q.shape[1]
    metadata_extra = fp4_avg_metadata_extra(decode_query_len, num_heads)

    page_rows = check_qsa_fp4_cache_layout(k_cache)
    columns = page_table.shape[1] * page_rows
    # The kernel and its schedule never see a zero-length row; top-k still uses
    # the raw counts, so an empty row selects nothing.
    context_lens = visible_blocks.view(num_requests, decode_query_len).clamp(min=1)

    q_values, q_sf = qsa_quant_q_mxfp4(q)
    logits = fp4_paged_mqa_avg_logits(
        (
            q_values.view(
                num_requests, decode_query_len, num_heads, MXFP4_PACKED_HEAD_DIM
            ),
            q_sf.view(num_requests, decode_query_len, num_heads),
        ),
        k_cache,
        context_lens,
        page_table,
        get_paged_mqa_logits_metadata(
            context_lens,
            # Not ``page_rows``: ``get_paged_mqa_logits_tile`` never reads this
            # argument, so it only has to clear DeepGEMM's page size gate -- which
            # the granularity does without depending on how far they lift it.
            MXFP4_PAGE_ROWS_GRANULARITY,
            get_num_sms(),
            metadata_extra,
        ),
        columns,
    )
    _topk(logits, visible_blocks, block_indices, token_topk // compress_ratio)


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
    """Score compressed prefill blocks with the non-paged FP4 average kernel.

    Each request's visible compressed rows are gathered into one packed key
    space and ``cu_seqlen_ks`` rebases every row onto its own request, so a
    single launch covers the whole batch. ``max_seqlen_k`` is upstream's
    ``logits_width``: a host-side bound on any row's span, which keeps the
    transient logits proportional to the longest context rather than to the
    packed space.

    Every derived size comes from ``max_seq_len`` and tensor shapes, so the
    per-request offsets are built on device and nothing here synchronizes.
    ``max_query_len`` is unused — this launch is not chunked over query rows.
    ``topk_backend`` is accepted for upstream parity; this PPU MXFP4 scorer
    always selects BF16 logits through ``DeepSelect``.
    """
    del max_query_len, topk_backend
    assert token_topk % compress_ratio == 0
    assert block_indices.shape == (q.shape[0], token_topk // compress_ratio)
    assert query_start_loc.shape == (page_table.shape[0] + 1,)
    assert visible_blocks.shape == (q.shape[0],)

    rows = q.shape[0]
    num_requests = page_table.shape[0]
    device = q.device

    logits_width = _round_up(
        -(-max_seq_len // compress_ratio), _LOGITS_WIDTH_GRANULARITY
    )
    logits_width = min(
        max(_LOGITS_WIDTH_GRANULARITY, logits_width),
        page_table.shape[1] * k_cache.shape[1],
    )
    packed_key_capacity = num_requests * logits_width

    # ``query_start_loc`` is a rebased slice and may share a larger backing
    # tensor, so re-zero it before searching.
    starts = query_start_loc - query_start_loc[0]
    row_positions = torch.arange(rows, dtype=starts.dtype, device=device)
    req_per_row = torch.searchsorted(starts[1:].contiguous(), row_positions, right=True)
    # A request only needs as many gathered rows as its widest query sees, which
    # is the segmented max of ``visible_blocks`` rather than its full context.
    keys_per_req = torch.zeros(num_requests, dtype=torch.int64, device=device)
    keys_per_req.scatter_reduce_(
        0, req_per_row, visible_blocks.to(torch.int64), reduce="amax"
    )
    keys_per_req.clamp_(max=logits_width)
    cu_seqlens = torch.zeros(num_requests + 1, dtype=torch.int64, device=device)
    torch.cumsum(keys_per_req, 0, dtype=torch.int64, out=cu_seqlens[1:])

    # The gather reads the prepare kernel's page-planar layout at its own
    # page-relative offsets, so prefill takes the bound cache and framework
    # block table as they are; re-paging onto 64-row FP4 pages would copy the
    # whole cache, and only the paged kernel needs it.
    k_values, k_sf = gather_qsa_fp4_keys(
        k_cache, page_table, cu_seqlens, packed_key_capacity
    )

    row_starts = cu_seqlens.index_select(0, req_per_row).to(torch.int32)
    row_ends = row_starts + visible_blocks.to(torch.int32)

    q_values, q_sf = qsa_quant_q_mxfp4(q)
    logits = fp4_mqa_avg_logits(
        (q_values, q_sf),
        (k_values, k_sf),
        row_starts,
        row_ends,
        logits_width,
    )
    _topk(logits, visible_blocks, block_indices, token_topk // compress_ratio)


def warmup_qsa_mqa_paged_decode(
    k_cache: torch.Tensor,
    page_table: torch.Tensor,
    *,
    num_heads: int,
    head_dim: int,
    max_decode_query_len: int,
    max_num_reqs: int,
    max_num_batched_tokens: int,
) -> tuple[tuple[int, int], ...]:
    """JIT-compile every FP4 kernel reachable from the QSA indexer.

    DeepGEMM's schedule and logits kernels specialize on ``next_n`` and on the
    cache's page row count, and neither may JIT during CUDA-graph capture, so
    every capturable decode profile launches once against the bound cache's own
    first block. The prefill and quantization kernels are not captured but
    compile here too, since a first-call JIT inside a serving step is a visible
    stall.
    """
    del page_table, max_num_reqs, max_num_batched_tokens
    require_fp4_mqa_avg_logits()
    if (
        num_heads not in FP4_AVG_NUM_HEADS_SUPPORTED
        or head_dim != MXFP4_LOGICAL_HEAD_DIM
    ):
        raise NotImplementedError(
            "DeepGEMM's FP4 average MQA logits kernels score "
            f"{FP4_AVG_NUM_HEADS_SUPPORTED} heads of {MXFP4_LOGICAL_HEAD_DIM} logical "
            f"dims only, got {num_heads} heads of {head_dim}"
        )

    device = k_cache.device
    num_sms = get_num_sms()
    # Warm the bound cache's own geometry, not a re-paged stand-in: the page row
    # count reaches the generated source as a template parameter, so a dummy that
    # differs from it compiles a kernel the first decode step would then have to
    # JIT inside capture. One block suffices -- the table only indexes block 0.
    page_rows = check_qsa_fp4_cache_layout(k_cache)
    page = k_cache[:1]
    block_table = torch.zeros((1, 1), dtype=torch.int32, device=device)
    q_values = torch.zeros(
        (_MAX_PAGED_NEXT_N, num_heads, MXFP4_PACKED_HEAD_DIM),
        dtype=torch.int8,
        device=device,
    )
    q_sf = torch.zeros((_MAX_PAGED_NEXT_N, num_heads), dtype=torch.int32, device=device)

    profiles: list[tuple[int, int]] = []
    for next_n in range(1, min(max_decode_query_len, _MAX_PAGED_NEXT_N) + 1):
        context_lens = torch.ones((1, next_n), dtype=torch.int32, device=device)
        fp4_paged_mqa_avg_logits(
            (
                q_values[:next_n].view(1, next_n, num_heads, MXFP4_PACKED_HEAD_DIM),
                q_sf[:next_n].view(1, next_n, num_heads),
            ),
            page,
            context_lens,
            block_table,
            get_paged_mqa_logits_metadata(
                context_lens,
                MXFP4_PAGE_ROWS_GRANULARITY,
                num_sms,
                fp4_avg_metadata_extra(next_n, num_heads),
            ),
            page_rows,
        )
        profiles.append((next_n, 1))

    bf16_q = torch.zeros(
        (1, num_heads, MXFP4_LOGICAL_HEAD_DIM),
        dtype=torch.bfloat16,
        device=device,
    )
    packed_q, packed_q_sf = qsa_quant_q_mxfp4(bf16_q)
    # The non-paged kernel is not page-geometric; one KV compute tile of rows is
    # simply the smallest dummy that exercises it.
    k_values = torch.zeros(
        (MXFP4_PAGE_ROWS_GRANULARITY, MXFP4_PACKED_HEAD_DIM),
        dtype=torch.int8,
        device=device,
    )
    k_sf = torch.zeros(MXFP4_PAGE_ROWS_GRANULARITY, dtype=torch.int32, device=device)
    row_starts = torch.zeros(1, dtype=torch.int32, device=device)
    fp4_mqa_avg_logits(
        (packed_q, packed_q_sf),
        (k_values, k_sf),
        row_starts,
        row_starts + 1,
        MXFP4_PAGE_ROWS_GRANULARITY,
    )
    return tuple(profiles)


_FP4_UNAVAILABLE_MSG = (
    "The Qwen4Exp QSA indexer stores its compressed key cache as MXFP4, which "
    "only DeepGEMM's FP4 average MQA logits kernels can score. This build of "
    "deep_gemm does not export fp8_fp4_mqa_avg_logits / "
    "fp8_fp4_paged_mqa_avg_logits; install a DeepGEMM with the FP4 paged "
    "average entry point."
)


def require_fp4_mqa_avg_logits() -> None:
    """Fail at model load when DeepGEMM cannot score the MXFP4 cache."""
    from vllm_sail.utils.deep_gemm import (
        has_fp4_mqa_avg_logits,
        has_fp4_paged_mqa_avg_logits,
    )

    if not (has_fp4_mqa_avg_logits() and has_fp4_paged_mqa_avg_logits()):
        raise RuntimeError(_FP4_UNAVAILABLE_MSG)


def qsa_fp4_row_bytes() -> int:
    """Allocation width of one MXFP4 compressed cache row."""
    return MXFP4_ROW_BYTES


__all__ = [
    "qsa_fp4_row_bytes",
    "qsa_select_paged_decode",
    "qsa_select_paged_prefill",
    "require_fp4_mqa_avg_logits",
    "warmup_qsa_mqa_paged_decode",
]
