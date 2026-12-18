# SPDX-License-Identifier: Apache-2.0
"""Preserve V4.1 cache sharing, projection precision and initialized PPU padding."""

from dataclasses import replace
from types import SimpleNamespace

import torch
from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
    dequant_mxfp8_to_bf16,
)
from vllm.models.deepseek_v4.nvidia.ops.o_proj import deep_gemm_fp8_o_proj
from vllm.models.deepseek_v41.nvidia.flashmla import (
    DeepseekV4FlashMLAAttention as UpstreamFlashMLAAttention,
)
from vllm.models.deepseek_v41.sparse_mla import DeepseekV4FlashMLABackend
from vllm.platforms import current_platform

from vllm_sail.models.deepseek_v4.flashmla import (
    DeepseekV4FlashMLAAttention as PPUV4FlashMLAAttention,
)
from vllm_sail.models.deepseek_v41.config import int8_w8a8_enabled


def _kernel_page_spec(spec, backend):
    if spec is None or spec.block_size != 128 or not current_platform.is_ppu():
        return spec
    # Size this layer's pages before grouping. The worker cannot split
    # interleaved 128-token pages into the two 64-token kernel views.
    if backend.get_supported_kernel_block_sizes(spec) == [64]:
        return replace(spec, block_size=64, page_size_padded=None)
    return spec


class PPUDeepseekV41FlashMLABackend(DeepseekV4FlashMLABackend):
    @classmethod
    def supports_compute_capability(cls, capability):
        if current_platform.is_ppu():
            return True
        return super().supports_compute_capability(capability)


class DeepseekV41FlashMLAAttention(UpstreamFlashMLAAttention):
    """Upstream V4.1 attention with PPU heads, projection and output padding."""

    backend_cls = PPUDeepseekV41FlashMLABackend

    def get_kv_cache_spec(self, vllm_config):
        return _kernel_page_spec(
            super().get_kv_cache_spec(vllm_config), self.backend_cls
        )

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        # DeepseekV41ForCausalLM publishes the PPU W8A8 decision before building
        # layers; snapshot it like the PPU V4 recipe instead of re-deriving it.
        self._ppu_int8 = int8_w8a8_enabled()

    @classmethod
    def get_padded_num_q_heads(cls, num_heads: int) -> int:
        if current_platform.is_ppu():
            # The PPU 1.7 sparse decoder rejects eight local heads. Use
            # upstream padding so Q, the attention sink and output agree.
            if current_platform.is_device_capability_family(90):
                return super().get_padded_num_q_heads(num_heads)
            return PPUV4FlashMLAAttention.get_padded_num_q_heads(num_heads)
        return super().get_padded_num_q_heads(num_heads)

    def _get_prefill_num_heads(self) -> int:
        # Slicing away padded heads makes the prefill output non-contiguous.
        if current_platform.is_ppu():
            return self.padded_heads
        return super()._get_prefill_num_heads()

    def forward_mqa(self, q, kv, positions, output) -> None:
        super().forward_mqa(q, kv, positions, output)
        if not current_platform.is_ppu():
            return

        from vllm.forward_context import get_forward_context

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
        # Projection weights cover only the local heads, excluding decode padding.
        o = o[:, : self.n_local_heads]
        if self._ppu_int8 and self.wo_a.weight.dtype == torch.int8:
            from vllm_sail.models.deepseek_v4.ops.o_proj import deep_gemm_int8_o_proj

            return deep_gemm_int8_o_proj(
                o,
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
