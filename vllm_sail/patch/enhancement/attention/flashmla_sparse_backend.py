# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: F821
# Copied bodies resolve globals in their upstream module through bind_body.
"""PPU patches for ``vllm.v1.attention.backends.mla.flashmla_sparse``.

PPU-gated sparse FlashMLA adaptations:

* ``FlashMLASparseBackend.supports_compute_capability`` accepts capability
  majors 8, 9 and 10 on PPU (upstream: 9 and 10).
* ``FlashMLASparseBackend.supports_combination`` accepts GLM5Next's NoPE-512
  head on PPU capability major 8 (upstream: only SM90, major 9).
* ``FlashMLASparseMetadataBuilder.__init__`` uses the full SM count for
  ``max_num_sm_parts`` on PPU ("PPU uses full SM count"). That value only feeds
  the ``tile_scheduler_metadata_buffer`` allocation, so the upstream ``__init__``
  runs first and the buffer is re-allocated with the PPU size afterwards.
* ``FlashMLASparseImpl._fp8_flash_mla_kernel`` passes the native query head
  count to the PPU kernel instead of allocating and computing zero-padded
  64/128-head queries. Metadata construction retains its upstream DCP checks;
  the PPU scheduler initializes from the actual query shape at the kernel call.
* ``FlashMLASparseImpl._should_use_bf16_small_head_kernel`` returns False on
  PPU. Upstream's small-head BF16 prefill fast path slices queries to the
  native head count (8/16/32) once the batch exceeds a token-per-SM cutoff,
  but the PPU flash_mla sparse prefill kernel only supports h_q == 64 or 128
  and raises "Unsupported h_q" otherwise -- in warmup autotune dummy runs and
  in runtime prefill alike. Forcing the upstream default pad-to-64 path keeps
  both correct; only the unusable performance shortcut is dropped. On PPU
  capability major 8 the upstream heuristic already returns False, so those
  generations are constructively unchanged; non-PPU delegates verbatim.
* ``FlashMLASparseImpl._forward_fp8_kv_mixed_batch`` handles DCP ShardQ
  gathered steps (``kv_gathered`` metadata): the copied body skips the
  DCP-local top-k filter (the metadata already carries the gathered workspace
  block table) and returns no LSE, since the gathered output is final and
  MLAAttention skips the cross-rank combine on such steps. Non-gathered steps
  and non-PPU platforms delegate verbatim.
"""

from __future__ import annotations

import torch
from vllm.platforms import current_platform
from vllm.platforms.interface import DeviceCapability
from vllm.utils.platform_utils import num_compute_units
from vllm.v1.attention.backends.mla import flashmla_sparse as _flashmla_sparse_backend

from vllm_sail.patch.bodies import bind_body
from vllm_sail.patch.utils import patch

_MODULE = "vllm.v1.attention.backends.mla.flashmla_sparse"

_upstream_supports_compute_capability = (
    _flashmla_sparse_backend.FlashMLASparseBackend.supports_compute_capability
)
_upstream_supports_combination = (
    _flashmla_sparse_backend.FlashMLASparseBackend.supports_combination
)
_upstream_builder_init = _flashmla_sparse_backend.FlashMLASparseMetadataBuilder.__init__
_upstream_fp8_flash_mla_kernel = (
    _flashmla_sparse_backend.FlashMLASparseImpl._fp8_flash_mla_kernel
)
# PPU MODIFICATION: begin
# Captured defensively: upstream variants (and CPU test doubles) without the
# small-head fast-path heuristic must not make this patch module unimportable.
_upstream_should_use_bf16_small_head_kernel = getattr(
    _flashmla_sparse_backend.FlashMLASparseImpl,
    "_should_use_bf16_small_head_kernel",
    None,
)
# PPU MODIFICATION: end


@patch(
    _MODULE,
    "FlashMLASparseBackend.supports_compute_capability",
    reason=(
        "PPU runs sparse FlashMLA on capability major 8. Upstream accepts only "
        "majors 9 and 10, so without this PPU could never select the sparse "
        "FlashMLA backend."
    ),
    remove_when="upstream accepts PPU's capability for sparse FlashMLA natively.",
)
def supports_compute_capability(cls, capability: DeviceCapability) -> bool:
    if current_platform.is_ppu():
        return capability.major in [8, 9, 10]
    return _upstream_supports_compute_capability(capability)


@patch(
    _MODULE,
    "FlashMLASparseBackend.supports_combination",
    reason=(
        "GLM5Next serves its rope-free (NoPE) head_size 512 through the direct "
        "bf16 cache, which upstream allows only on SM90 (capability major 9). "
        "PPU reports major 8, so without this the sparse FlashMLA backend is "
        "rejected for GLM-5.3-Flash before the bf16 NoPE-512 cache can be used. "
        "The kv-cache dtype and qk_rope_head_dim == 0 checks stay in force."
    ),
    remove_when=(
        "upstream's head_size == 512 NoPE gate accepts PPU capability major 8, "
        "or the backend exposes a per-platform capability hook for it."
    ),
)
def supports_combination(
    cls,
    head_size: int,
    dtype: torch.dtype,
    kv_cache_dtype,
    block_size: int | None,
    use_mla: bool,
    has_sink: bool,
    use_sparse: bool,
    use_mm_prefix: bool,
    device_capability: DeviceCapability,
) -> str | None:
    if not current_platform.is_ppu() or head_size != 512:
        return _upstream_supports_combination(
            head_size,
            dtype,
            kv_cache_dtype,
            block_size,
            use_mla,
            has_sink,
            use_sparse,
            use_mm_prefix,
            device_capability,
        )
    # PPU reports capability major 8. Other majors keep the upstream gate.
    if device_capability.major != 8:
        return _upstream_supports_combination(
            head_size,
            dtype,
            kv_cache_dtype,
            block_size,
            use_mla,
            has_sink,
            use_sparse,
            use_mm_prefix,
            device_capability,
        )
    # The direct bf16 NoPE-512 cache is only correct without a quantized
    # envelope; plain fp8 caches need the 576/656B DS-MLA layout.
    if kv_cache_dtype not in (None, "auto", "bfloat16", "float16"):
        return (
            "FLASHMLA_SPARSE supports head_size 512 only with a bf16 kv-cache "
            f"on PPU (NoPE), got kv_cache_dtype={kv_cache_dtype}"
        )
    # Direct bf16 NoPE-512 is only correct for rope-free models.
    from vllm.config import get_current_vllm_config

    vllm_config = get_current_vllm_config()
    if vllm_config.model_config is not None:
        hf_text_config = vllm_config.model_config.hf_text_config
        if getattr(hf_text_config, "qk_rope_head_dim", 64) != 0:
            return (
                "FLASHMLA_SPARSE supports head_size 512 only for "
                "rope-free (NoPE) models"
            )
    return None


@patch(
    _MODULE,
    "FlashMLASparseMetadataBuilder.__init__",
    reason=(
        "PPU uses the full SM count for max_num_sm_parts (the fork: 'PPU uses "
        "full SM count') instead of the SM90/SM100 formulas. The value only "
        "sizes tile_scheduler_metadata_buffer, so this delegates to upstream and "
        "re-allocates that buffer on PPU."
    ),
    remove_when=(
        "upstream grows a PPU branch in the max_num_sm_parts formula, or the "
        "PPU scheduler stops needing the full SM count."
    ),
)
def builder_init(
    self,
    kv_cache_spec,
    layer_names,
    vllm_config,
    device: torch.device,
) -> None:
    _upstream_builder_init(self, kv_cache_spec, layer_names, vllm_config, device)
    if current_platform.is_ppu():
        sm_count = num_compute_units(device.index)
        self.tile_scheduler_metadata_buffer = torch.empty(
            # TileSchedulerMetaDataSize = 8
            # see: FlashMLA/csrc/params.h
            (sm_count, 8),
            dtype=torch.int32,
            device=device,
        )


@patch(
    _MODULE,
    "FlashMLASparseImpl._fp8_flash_mla_kernel",
    reason=(
        "PPU sparse FP8 FlashMLA accepts native query head counts, including "
        "h_q < 64. Upstream pads queries to 64/128 heads for GPU kernels, "
        "adding an allocation, a copy and redundant attention work on PPU. "
        "Bypass that padding at the kernel boundary so the upstream metadata "
        "builder and its DCP validation remain unchanged."
    ),
    remove_when=(
        "upstream FlashMLASparseImpl._fp8_flash_mla_kernel skips query head "
        "padding on PPU or exposes a platform hook at the kernel boundary."
    ),
)
def fp8_flash_mla_kernel(
    self,
    q: torch.Tensor,
    kv_c_and_k_pe_cache: torch.Tensor,
    topk_indices: torch.Tensor,
    kernel_metadata: _flashmla_sparse_backend.FlashMLASparseMetadata.FP8KernelMetadata,
    topk_length: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if not current_platform.is_ppu():
        return _upstream_fp8_flash_mla_kernel(
            self,
            q,
            kv_c_and_k_pe_cache,
            topk_indices,
            kernel_metadata,
            topk_length=topk_length,
        )

    # PPU MODIFICATION: begin
    # Preserve the upstream sparse FP8 call contract, but pass q directly.
    # Its runtime head count also includes any heads gathered by DCP. PPU's
    # FlashMLASchedMeta initializes lazily from that shape; no padding or
    # output/LSE head slicing is needed. Resolve the provider on the upstream
    # module so the FlashMLA op patch and loaded-alias rebinding stay effective.
    return _flashmla_sparse_backend.flash_mla_with_kvcache(
        q=q,
        k_cache=kv_c_and_k_pe_cache.view(torch.uint8).unsqueeze(-2),
        block_table=kernel_metadata.dummy_block_table,
        head_dim_v=512,
        cache_seqlens=kernel_metadata.cache_lens,
        # Length-dependent schedules cannot reuse the shared metadata.
        tile_scheduler_metadata=(
            kernel_metadata.scheduler_metadata
            if topk_length is None
            else _flashmla_sparse_backend.get_mla_metadata()[0]
        ),
        is_fp8_kvcache=True,
        indices=topk_indices,
        softmax_scale=self.softmax_scale,
        topk_length=topk_length,
    )
    # PPU MODIFICATION: end


@patch(
    _MODULE,
    "FlashMLASparseImpl._should_use_bf16_small_head_kernel",
    reason=(
        "Upstream's small-head BF16 prefill fast path slices queries to the "
        "native head count (8/16/32) when the batch exceeds a token-per-SM "
        "cutoff. The PPU flash_mla sparse prefill kernel only supports "
        "h_q == 64 or 128 and raises 'Unsupported h_q' for native small head "
        "counts, in warmup autotune dummy runs and runtime prefill alike. "
        "Returning False on PPU forces the upstream default pad-to-64 path "
        "(correctness unchanged; only the unusable performance shortcut is "
        "dropped). The padded workspace is already allocated by __init__ "
        "(prefill_padding=64), so no sizing change is needed. Non-PPU "
        "platforms delegate verbatim."
    ),
    # No allow_missing: a rename of this upstream hook must fail the patch
    # install loudly (vllm_sail/patch/README.md); the None-tolerant capture
    # above only guards the import side on variants outside the pin.
    remove_when=(
        "the PPU flash_mla build supports native small head counts in the "
        "sparse prefill kernel, or upstream gates the fast path on the "
        "kernel's supported head counts."
    ),
)
def should_use_bf16_small_head_kernel(
    self, num_tokens: int, actual_num_heads: int
) -> bool:
    if not current_platform.is_ppu():
        if _upstream_should_use_bf16_small_head_kernel is None:
            # Variant without the fast path: nothing calls this method there,
            # so the conservative default keeps behavior unchanged.
            return False
        return _upstream_should_use_bf16_small_head_kernel(
            self, num_tokens, actual_num_heads
        )

    # PPU MODIFICATION: begin
    # The PPU flash_mla sparse prefill kernel only accepts h_q 64/128. Force
    # the upstream default padding path on every PPU generation: on capability
    # major 8 the upstream heuristic already returns False (family-90 check),
    # so this is constructively identical there; on V900 (family 90) it keeps
    # warmup autotune dummy runs and runtime large-prefill batches on the
    # padded path instead of the unsupported native-head slice.
    return False
    # PPU MODIFICATION: end


_upstream_forward_fp8_kv_mixed_batch = (
    _flashmla_sparse_backend.FlashMLASparseImpl._forward_fp8_kv_mixed_batch
)


def _forward_fp8_kv_mixed_batch_gathered_body(
    self,
    q: torch.Tensor,
    kv_c_and_k_pe_cache: torch.Tensor,
    topk_indices: torch.Tensor,
    attn_metadata: FlashMLASparseMetadata,
    kernel_metadata: "FlashMLASparseMetadata.FP8KernelMetadata | None" = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Mixed batch FP8 forward path that treats all tokens as one batch.

    This is equivalent to main branch's approach and avoids the BF16
    prefill kernel which has head padding overhead when num_heads is small.
    Used when use_mixed_batch is True.

    The lse is only returned when DCP needs it, otherwise None.
    """
    fp8_metadata = kernel_metadata or attn_metadata.fp8_extra_metadata
    assert isinstance(fp8_metadata, FlashMLASparseMetadata.FP8KernelMetadata)

    block_table = attn_metadata.block_table
    # req_id_per_token covers the whole batch; slice it to the MQA tokens
    # (q may exclude prefill tokens routed to dense MHA).
    req_id_per_token = attn_metadata.req_id_per_token[: topk_indices.shape[0]]
    kv_pages, block_stride_rows = _fp8_kv_pages(
        kv_c_and_k_pe_cache, attn_metadata.block_size
    )
    topk_length: torch.Tensor | None = None
    # PPU MODIFICATION: begin
    # A kv_gathered step attends the full gathered context: its metadata
    # already carries the workspace block table (block_size 64), so the
    # DCP-local filter must not run; fall through to the plain conversion.
    if self.dcp_world_size > 1 and not attn_metadata.kv_gathered:
    # PPU MODIFICATION: end
        # The indexer emits global token ids; keep this rank's shard and
        # convert to local slots. Without compaction the fp8 kernel masks
        # the scattered -1s natively. req_id is sliced to topk_indices rows
        # (the converter grids from req_id).
        use_topk_length = (
            self.fp8_supports_topk_length
            and topk_indices.shape[0] >= MIN_TOKENS_FOR_DCP_TOPK_LENGTH
        )
        converted = triton_filter_and_convert_dcp_index(
            req_id_per_token,
            block_table,
            topk_indices,
            dcp_size=self.dcp_world_size,
            dcp_rank=self.dcp_rank,
            cp_kv_cache_interleave_size=attn_metadata.cp_kv_cache_interleave_size,
            BLOCK_SIZE=attn_metadata.block_size,
            BLOCK_STRIDE_ROWS=block_stride_rows,
            NUM_TOPK_TOKENS=topk_indices.shape[1],
            compact_valid_to_front=use_topk_length,
            return_valid_counts=use_topk_length,
        )
        if use_topk_length:
            topk_indices, valid_counts = converted
            # The mixed batch packs every token into batch 0, so one length
            # covers all rows. It stays on device: no host sync.
            topk_length = valid_counts.max().to(torch.int32).view(1)
        else:
            topk_indices = converted
    else:
        # Convert per-request indices to global slots (decode) or workspace
        # offsets (prefill).
        decode_only = (
            attn_metadata.num_decode_tokens
            == attn_metadata.num_actual_tokens
            == topk_indices.shape[0]
        )
        if decode_only:
            topk_indices = self._convert_logical_to_physical_topk(
                topk_indices,
                attn_metadata,
                block_stride_rows=block_stride_rows,
                return_valid_counts=False,
            )
        else:
            topk_indices = triton_convert_req_index_to_global_index(
                req_id_per_token,
                block_table,
                topk_indices,
                BLOCK_SIZE=attn_metadata.block_size,
                BLOCK_STRIDE_ROWS=block_stride_rows,
                NUM_TOPK_TOKENS=topk_indices.shape[1],
            )

    num_tokens = q.shape[0]
    chunk_tokens = fp8_mixed_batch_chunk_tokens(q.shape[1])
    if num_tokens <= chunk_tokens:
        _attn_out, _lse = self._fp8_flash_mla_kernel(
            q=q.unsqueeze(0),  # add batch_dim: (T, H, D) -> (1, T, H, D)
            kv_c_and_k_pe_cache=kv_pages,
            topk_indices=topk_indices.unsqueeze(0),  # (T, topk) -> (1, T, topk)
            kernel_metadata=fp8_metadata,
            topk_length=topk_length,
        )
        # Output is (1, T, H, D_v), squeeze back to (T, H, D_v)
        out = _attn_out.squeeze(0)
        if _lse is not None:
            _lse = _lse.squeeze(0)
    else:
        # The kernel's head-padded Q, output and split-KV accumulators grow
        # with the token count (~400 KB per token at 64 padded heads), so
        # long prefill steps run in chunks. Tokens attend independently
        # (sparse indices), so chunking does not change the result.
        out = q.new_empty((num_tokens, q.shape[1], 512))
        _lse = q.new_empty((q.shape[1], num_tokens), dtype=torch.float32)
        chunk_metas = fp8_metadata.chunk_scheduler_metadata
        for start in range(0, num_tokens, chunk_tokens):
            end = min(num_tokens, start + chunk_tokens)
            # A scheduler metadata is reusable only for one query shape.
            if (sched := chunk_metas.get(end - start)) is None:
                sched = chunk_metas[end - start] = get_mla_metadata()[0]
            chunk_out, chunk_lse = self._fp8_flash_mla_kernel(
                q=q[start:end].unsqueeze(0),
                kv_c_and_k_pe_cache=kv_pages,
                topk_indices=topk_indices[start:end].unsqueeze(0),
                kernel_metadata=replace(fp8_metadata, scheduler_metadata=sched),
                topk_length=topk_length,
            )
            out[start:end] = chunk_out[0]
            _lse[:, start:end] = chunk_lse[0]
            del chunk_out, chunk_lse

    # PPU MODIFICATION: begin
    # The gathered step sees the full context, so its output is final:
    # MLAAttention skips the cross-rank combine on such steps, and the
    # empty-row neutralization semantics do not apply.
    if attn_metadata.kv_gathered:
        return out, None
    # PPU MODIFICATION: end

    if not self.need_to_return_lse_for_decode:
        return out, None

    # Kernel LSE is (H, T); the DCP merge consumes (T, H).
    lse = _lse.transpose(0, 1)
    # Rows where this rank owns none of the selected tokens have undefined
    # out/lse; (0, -inf) drops this rank from their cross-rank LSE merge.
    neutralize_dcp_empty_rows_(out, lse, topk_indices)
    # The head-padding slice above can leave `out` non-contiguous, and the
    # DCP combines (reduce_scatter, direct A2A) need packed heads.
    return out.contiguous(), lse


_gathered_mixed_batch_body = bind_body(
    _forward_fp8_kv_mixed_batch_gathered_body, _flashmla_sparse_backend
)


@patch(
    _MODULE,
    "FlashMLASparseImpl._forward_fp8_kv_mixed_batch",
    reason=(
        "A DCP ShardQ gathered step attends the full gathered context through "
        "the workspace block table (kv_gathered metadata). Upstream's mixed "
        "batch path would filter top-k indices down to the DCP-local shard "
        "and return LSE for a cross-rank merge that never happens on such a "
        "step. The copied body skips the DCP filter (the metadata already "
        "carries the gathered block table) and returns no LSE. Non-gathered "
        "steps and non-PPU platforms delegate verbatim."
    ),
    remove_when=(
        "upstream FlashMLASparseImpl handles kv_gathered metadata natively "
        "(e.g. vllm-project/vllm#71091 lands) or exposes a platform hook."
    ),
)
def forward_fp8_kv_mixed_batch(
    self,
    q: torch.Tensor,
    kv_c_and_k_pe_cache: torch.Tensor,
    topk_indices: torch.Tensor,
    attn_metadata,
    kernel_metadata=None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    if not current_platform.is_ppu() or not getattr(
        attn_metadata, "kv_gathered", False
    ):
        return _upstream_forward_fp8_kv_mixed_batch(
            self,
            q,
            kv_c_and_k_pe_cache,
            topk_indices,
            attn_metadata,
            kernel_metadata,
        )
    return _gathered_mixed_batch_body(
        self,
        q,
        kv_c_and_k_pe_cache,
        topk_indices,
        attn_metadata,
        kernel_metadata,
    )
