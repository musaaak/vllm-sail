# SPDX-License-Identifier: Apache-2.0
"""Preserve V4.1 cache sharing, projection precision and initialized PPU padding."""

from copy import copy
from types import SimpleNamespace

import torch
from vllm.forward_context import get_forward_context
from vllm.logger import init_logger
from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
    dequant_mxfp8_to_bf16,
)
from vllm.models.deepseek_v4.nvidia.ops.o_proj import deep_gemm_fp8_o_proj
from vllm.models.deepseek_v41.nvidia import flashmla as mla
from vllm.models.deepseek_v41.nvidia.flashmla import (
    DeepseekV4FlashMLAAttention as UpstreamFlashMLAAttention,
)
from vllm.models.deepseek_v41.sparse_mla import DeepseekV4FlashMLABackend
from vllm.platforms import current_platform

from vllm_sail import envs as sail_envs
from vllm_sail.models.deepseek_v4.flashmla import (
    DeepseekV4FlashMLAAttention as PPUV4FlashMLAAttention,
)
from vllm_sail.models.deepseek_v41.config import int8_w8a8_enabled

logger = init_logger(f"vllm.ppu.{__name__}")


def _query_only_swa(swa):
    # KV was inserted for the whole step. Preserve the backend's metadata
    # (including pcp_partitioned) without clearing the original slot mapping.
    query_swa = copy(swa)
    query_swa.slot_mapping = swa.slot_mapping[:0]
    return query_swa


class PPUDeepseekV41FlashMLABackend(DeepseekV4FlashMLABackend):
    @classmethod
    def supports_compute_capability(cls, capability):
        if current_platform.is_ppu():
            return True
        return super().supports_compute_capability(capability)


class DeepseekV41FlashMLAAttention(UpstreamFlashMLAAttention):
    """Upstream V4.1 attention with PPU heads, projection and output padding."""

    backend_cls = PPUDeepseekV41FlashMLABackend

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        # DeepseekV41ForCausalLM publishes the PPU W8A8 decision before building
        # layers; snapshot it like the PPU V4 recipe instead of re-deriving it.
        self._ppu_int8 = int8_w8a8_enabled()
        self._projection_chunk = 0
        chunk = sail_envs.VLLM_SAIL_V41_PROJECTION_CHUNK_SIZE
        if chunk < 0:
            raise ValueError("Negative V4.1 projection chunk size")
        if (
            chunk
            and self._ppu_int8
            and current_platform.is_ppu()
            and not self.kv_mxfp8
            and not self.use_pcp
            and self.n_local_heads == self.n_heads
        ):
            config = args[0] if args else kwargs["vllm_config"]
            if config.lora_config is None:
                self._projection_chunk = chunk

    @classmethod
    def get_padded_num_q_heads(cls, num_heads: int) -> int:
        if current_platform.is_ppu():
            return PPUV4FlashMLAAttention.get_padded_num_q_heads(num_heads)
        return super().get_padded_num_q_heads(num_heads)

    def forward_mqa(self, q, kv, positions, output) -> None:
        super().forward_mqa(q, kv, positions, output)
        if not current_platform.is_ppu():
            return

        metadata = get_forward_context().attn_metadata
        if isinstance(metadata, dict):
            swa = metadata.get(self.swa_cache_layer.prefix)
            if swa is not None:
                # DP synchronization can pad a rank beyond its actual queries,
                # including mixed prefill/decode and idle ranks. Upstream only
                # clears this tail for PCP. Neither attention kernel writes it,
                # but the output projection and MegaGate consume all rows.
                num_tokens = swa.num_decode_tokens + swa.num_prefill_tokens
                output[num_tokens:].zero_()

    def _o_proj(self, o, positions):
        if not current_platform.is_ppu():
            return super()._o_proj(o, positions)
        if self._ppu_int8 and self.wo_a.weight.dtype == torch.int8:
            from vllm_sail.models.deepseek_v4.ops.o_proj import deep_gemm_int8_o_proj

            return deep_gemm_int8_o_proj(
                o[:, : self.n_local_heads],
                positions,
                self.rotary_emb.cos_sin_cache,
                self.wo_a,
                self._wo_b_proj,
                n_groups=self.n_local_groups,
                heads_per_group=self.n_local_heads // self.n_local_groups,
                nope_dim=self.nope_head_dim,
                rope_dim=self.rope_head_dim,
                o_lora_rank=self.o_lora_rank,
                einsum_recipe=(1, 1, 128),
            )
        if self._o_proj_block_size != 32 and self.wo_a.weight.element_size() != 2:
            return PPUV4FlashMLAAttention._o_proj(self, o, positions)

        # Upstream ModelOpt expands the checkpoint's 32x32 scales to 1x32.
        # Its BMM selector falls back to EmulationMxfp8LinearKernel on PPU.
        # Usually that already dequantized at load time. Also honor upstream's
        # opt-out by dequantizing here, without mutating the module in forward.
        weight = self.wo_a.weight
        if weight.element_size() == 1:
            weight = dequant_mxfp8_to_bf16(weight, self.wo_a.weight_scale)
        # The upstream helper uses BF16 inverse RoPE + grouped BMM when the
        # weight is BF16, preserving V4.1's output layout without CUDA DeepGEMM.
        return deep_gemm_fp8_o_proj(
            o,
            positions,
            self.rotary_emb.cos_sin_cache,
            SimpleNamespace(weight=weight),
            getattr(self, "_wo_b_proj", self.wo_b),
            n_groups=self.n_local_groups,
            heads_per_group=self.n_local_heads // self.n_local_groups,
            nope_dim=self.nope_head_dim,
            rope_dim=self.rope_head_dim,
            o_lora_rank=self.o_lora_rank,
            einsum_recipe=(1, 1, self._o_proj_block_size or 128),
            tma_aligned_scales=False,
        )

    def forward(self, positions, hidden_states, llama_4_scaling=None):
        limit = self._projection_chunk
        if (
            not limit
            or hidden_states.shape[0] <= limit
            or self.wo_a.weight.dtype != torch.int8
            or self._can_fuse_query_quant
            or torch.compiler.is_compiling()
            or torch.cuda.is_current_stream_capturing()
        ):
            return super().forward(positions, hidden_states, llama_4_scaling)
        metadata = get_forward_context().attn_metadata
        if metadata is not None and (
            not isinstance(metadata, dict)
            or self.swa_cache_layer.kv_cache.dtype != torch.uint8
            or getattr(
                metadata.get(self.swa_cache_layer.prefix), "pcp_partitioned", False
            )
        ):
            return super().forward(positions, hidden_states, llama_4_scaling)
        logger.info_once("V4.1 tiled FlashMLA projections: %d rows", limit)
        return self._stream_attention(positions, hidden_states, metadata, limit)

    def _stream_attention(self, positions, hidden, metadata, limit):
        """Publish all KV and compute the full sparse index before streaming Q.

        Do not partition requests or the logical attention context. Only the
        two wide, row-independent projections have a shorter lifetime.
        """
        qr_kv, score, weights = self._run_parallel_input_projections(hidden)
        qr, scale, kv = self._split_qkv_and_norm(qr_kv)
        del qr_kv
        assert isinstance(qr, torch.Tensor) and scale is None
        swa = None if metadata is None else metadata[self.swa_cache_layer.prefix]
        if swa is not None:
            # Same KV-only writer as DeepseekV4Attention.forward_kv. A zero
            # length slot list below then selects the query-only fused path.
            torch.ops._C.fused_deepseek_v4_kv_rope_insert(
                kv,
                self.swa_cache_layer.kv_cache,
                swa.slot_mapping,
                positions,
                self.rotary_emb.cos_sin_cache,
                swa.block_size,
                None,
                False,
            )
        latent = None
        if self.compressor is not None:
            latent = self.compressor(score, positions)
            self.compressor.insert_cache(latent, positions, self.rotary_emb)
        del score
        if self.indexer is not None:
            iq, sf, iw = self.indexer(
                qr,
                latent,
                weights,
                positions,
                self.indexer_rotary_emb,
                scale,
                cache_latent=latent,
                cache_positions=positions,
            )
            if iq is not None:
                self.indexer.indexer_op(
                    hidden, (iq, sf) if sf is not None else iq, None, iw
                )
            del iq, sf, iw
        del latent, weights

        result = torch.empty_like(hidden)
        if swa is None:
            # Exercise the same Q/O shapes and reserve the full MLA workspace
            # through vLLM's normal profile implementation.
            for i in range(0, hidden.shape[0], limit):
                rows = slice(i, i + limit)
                q = self._tile_query(qr, kv, positions, rows, None)
                out = torch.empty_like(q)
                self.forward_mqa(q, kv[rows], positions[rows], out)
                result[rows].copy_(self._o_proj(out, positions[rows]))
                del q, out
            return result

        flash = (
            metadata.get(self.compressed_cache_prefix)
            if self.compressed_cache_prefix is not None
            else None
        )
        packed = None if self.compress_ratio == 0 else self._compressed_kv_cache()
        query_meta = {self.swa_cache_layer.prefix: _query_only_swa(swa)}
        d = swa.num_decode_tokens
        if d:
            rows = slice(0, d)
            q = self._tile_query(qr, kv, positions, rows, query_meta)
            out = torch.empty_like(q)
            self._forward_decode(q, packed, swa, flash, self.compress_ratio == 0, out)
            result[rows].copy_(self._o_proj(out, positions[rows]))
            del q, out
        if swa.num_prefill_tokens:
            for begin, end, cache, indices, lengths in self._prefill_groups(
                swa, flash, packed
            ):
                for i in range(begin, end, limit):
                    stop = min(i + limit, end)
                    rows = slice(i, stop)
                    local = slice(i - begin, stop - begin)
                    q = self._tile_query(qr, kv, positions, rows, query_meta)
                    out = torch.empty_like(q)
                    heads = self._prefill_num_heads
                    mla.flash_mla_sparse_fwd(
                        q=q[:, :heads],
                        kv=cache,
                        indices=indices[local].unsqueeze(1),
                        sm_scale=self.scale,
                        attn_sink=self.attn_sink[:heads],
                        topk_length=lengths[local],
                        out=out[:, :heads],
                    )
                    result[rows].copy_(self._o_proj(out, positions[rows]))
                    del q, out
        # Match the PPU output padding contract, including a possible bias.
        for i in range(d + swa.num_prefill_tokens, hidden.shape[0], limit):
            rows = slice(i, i + limit)
            out = self._alloc_attn_out(hidden[rows].shape[0], hidden).zero_()
            result[rows].copy_(self._o_proj(out, positions[rows]))
            del out
        return result

    def _tile_query(self, qr, kv, positions, rows, query_meta):
        q = self._wq_b_proj(qr[rows]).view(-1, self.n_local_heads, self.head_dim)
        return self._fused_qnorm_rope_kv_insert(
            q, kv[rows], positions[rows], query_meta
        )

    def _prefill_groups(self, swa, flash, packed):
        """Gather once per vLLM cache group, independent of projection tiles."""
        seq, gather = swa.prefill_seq_lens, swa.prefill_gather_lens
        n = swa.num_decodes
        starts = swa.query_start_loc_cpu
        assert starts is not None and seq is not None and gather is not None
        ratio = self.compress_ratio
        k = self.topk_indices_buffer.shape[-1] if ratio else 0
        width = mla.round_up(k + self.window_size, 128)
        plan = swa.get_prefill_chunk_plan(
            compress_ratio=ratio,
            prefill_chunk_size=self.PREFILL_CHUNK_SIZE,
            has_compressed=ratio != 0,
        )
        assert plan
        for a, b, offset, stride in plan:
            cache, ids, lens = mla.current_workspace_manager().get_simultaneous(
                ((b - a, stride, self.head_dim), torch.bfloat16),
                ((self.max_num_batched_tokens, width), torch.int32),
                ((self.max_num_batched_tokens,), torch.int32),
            )
            if ratio:
                mla.dequantize_and_gather_k_cache(
                    cache,
                    packed,
                    seq_lens=seq[a:b] // ratio,
                    gather_lens=None,
                    block_table=flash.block_table[n + a : n + b],
                    block_size=flash.block_size // ratio,
                    offset=0,
                )
            mla.dequantize_and_gather_k_cache(
                cache,
                self.swa_cache_layer.kv_cache,
                seq_lens=seq[a:b],
                gather_lens=gather[a:b],
                block_table=swa.block_table[n + a : n + b],
                block_size=swa.block_size,
                offset=offset,
            )
            begin = swa.num_decode_tokens + int(starts[n + a] - starts[n])
            end = swa.num_decode_tokens + int(starts[n + b] - starts[n])
            indices, lengths = mla.combine_topk_swa_indices(
                self.topk_indices_buffer[begin:end],
                swa.query_start_loc[n + a : n + b + 1],
                seq[a:b],
                gather[a:b],
                self.window_size,
                ratio,
                k,
                stride,
                offset,
                out=(ids[: end - begin], lens[: end - begin]),
            )
            yield begin, end, cache.view(-1, 1, self.head_dim), indices, lengths
