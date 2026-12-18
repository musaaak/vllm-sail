# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: F821
# Copied bodies resolve globals in their upstream module through bind_body.
"""PPU patch: the Kimi K3.1 DSA front end without the prefill query copy.

``KimiK3DSAAttention._fused_attention`` packs ``[q_b_proj | wq_index]`` into one
weight, so the second ``low_latency_linear`` produces ``[T, 2304 + 4096]`` and
``q`` is its first 2304 columns: ``stride == (6400, 192, 1)`` after the
``view(-1, 12, 192)``. Under ``has_prefills`` upstream then calls
``q.contiguous()``, which on Kimi-K3.1-Pro / TP8 / 8192-token prefill launches
``elementwise_kernel<128, 4>`` over ``36864 x 512 = 18,874,368`` elements
(= ``8192 x 12 x 192``) and moves 75 MB in 152 us, roughly 0.5 TB/s. The
comment says "some MHA prefill backends need it contiguous".

None of them do on PPU:

* **Decode already runs strided.** The call is gated on ``has_prefills``, so
  every decode step has been handing the same ``stride (6400, 192, 1)`` query
  down this chain all along.
* **The absorb bmm does not copy it back.** ``_prepare_mqa_query`` feeds
  ``mqa_q_nope`` (``[12, T, 128]``, ``lda = 6400 < m = 8192``) to
  ``torch.bmm``; ``repro_bmm_strided_q.py`` confirms cuBLAS consumes it
  directly on ZW-M890P, with no ``elementwise_kernel`` /
  ``direct_copy_kernel_cuda`` / ``CatArrayBatchedCopy`` and no allocation
  delta, so removing the outer copy does not just move it inside the bmm.
* **``concat_mla_q`` takes arbitrary strides.** ``ConcatMLAQKernel`` receives
  all four strides as launch parameters; the RoPE half uses ``ld32_cs``, which
  only needs 4-byte alignment. With ``mla_mqa_query_concat`` installed the
  tuple branch is not reached at all and the RoPE part is copied by
  ``Tensor.copy_``.
* **FlashMLA is not given the strided tensor.** ``flash_mla_sparse_quantized_fwd``
  supports strided bf16 Q in prefill (``allow_strided_q``), but this path hands
  it a contiguous workspace either way.

So the copy is pure overhead on PPU. Non-PPU platforms delegate to upstream.
"""

from __future__ import annotations

import torch
from vllm.models.kimi_k3.nvidia import dsa as _dsa
from vllm.platforms import current_platform

from vllm_sail.patch.bodies import bind_body
from vllm_sail.patch.utils import patch

_MODULE = "vllm.models.kimi_k3.nvidia.dsa"

# Captured before patching so non-PPU platforms delegate to upstream.
_upstream_fused_attention = _dsa.KimiK3DSAAttention._fused_attention


def _fused_attention_ppu(self, hidden_states: torch.Tensor) -> torch.Tensor:
    """Upstream ``_fused_attention`` without the prefill ``q.contiguous()``.

    Verbatim except for the marked block: ``has_prefills`` existed only to gate
    that copy, so it is gone. Globals resolve in the upstream module through
    ``bind_body``.
    """
    assert self.q_lora_rank is not None and self._packed is not None
    indexer = self.dsa_indexer
    attn = cast(Any, self.mla_attn.mla_attn)
    input_weight, query_weight = self._packed
    q_c, kv_c, k_pe, index_k, index_weights = low_latency_linear(
        hidden_states, input_weight
    ).split(
        [
            self.q_lora_rank,
            self.kv_lora_rank,
            self.qk_rope_head_dim,
            indexer.index_head_dim,
            indexer.index_num_heads,
        ],
        dim=-1,
    )

    # Profile / dummy runs have no metadata and leave both caches alone.
    caches: tuple = (None, None, None, None)
    forward_context = get_forward_context()
    attn_metadata = forward_context.attn_metadata
    if isinstance(attn_metadata, dict) and attn.kv_cache.numel() > 0:
        assert isinstance(forward_context.slot_mapping, dict)
        index_metadata = attn_metadata[indexer.k_cache.prefix]
        assert isinstance(index_metadata, v32_indexer.DeepseekV32IndexerMetadata)
        caches = (
            attn.kv_cache,
            forward_context.slot_mapping[attn.layer_name],
            indexer.k_cache.kv_cache,
            index_metadata.slot_mapping,
        )
    assert indexer.topk_indices_buffer is not None
    k_norm = cast(KimiK3DSAIndexerKNorm, indexer.k_index_norm)
    # One eps for the three norms (equal, checked in pack_projections).
    prologue = dsa_fused_prologue
    if indexer.use_fp4_cache:
        prologue = mxfp4_fused_prologue
    q_c, kv_c_normed = prologue(
        q_c,
        kv_c,
        k_pe,
        index_k,
        self.q_a_layernorm.weight,
        self.kv_a_layernorm.weight,
        k_norm.weight,
        k_norm.bias,
        k_norm.eps,
        indexer.topk_indices_buffer,
        *caches,
    )

    q, index_q = low_latency_linear(q_c, query_weight).split(
        [
            self.num_local_heads * self.qk_head_dim,
            indexer.index_num_heads * indexer.index_head_dim,
        ],
        dim=-1,
    )
    # PPU MODIFICATION: begin
    # q stays the (6400, 192, 1) column slice of the packed GEMM output. The
    # decode path already passes this layout, the absorb bmm consumes it
    # without copying, and concat_mla_q / Tensor.copy_ take arbitrary
    # strides, so the contiguous() copy is pure overhead here.
    q = q.view(-1, self.num_local_heads, self.qk_head_dim)
    index_q = index_q.view(-1, indexer.index_num_heads, indexer.index_head_dim)
    indexer.score(hidden_states, index_q, index_weights, None)
    # PPU MODIFICATION: end
    attn.impl.record_logical_topk_ready()

    output = torch.empty(
        (hidden_states.shape[0], self.num_local_heads * self.v_head_dim),
        dtype=hidden_states.dtype,
        device=hidden_states.device,
    )
    torch.ops.vllm.unified_mla_attention_with_output(
        q,
        kv_c_normed,
        k_pe.unsqueeze(1),
        output,
        _encode_layer_name(attn.layer_name),
    )
    return output


_fused_attention_ppu = bind_body(_fused_attention_ppu, _dsa)


@patch(
    _MODULE,
    "KimiK3DSAAttention._fused_attention",
    reason=(
        "KimiK3DSAAttention._fused_attention packs [q_b_proj | wq_index] into "
        "one weight, so q is a (6400, 192, 1) column slice of the GEMM output, "
        "and the has_prefills-gated q.contiguous() copies 18,874,368 bf16 "
        "elements per layer (75 MB, 152 us at ~0.5 TB/s) on Kimi-K3.1-Pro TP8 "
        "8192-token prefill. Decode already passes the same strided query, "
        "repro_bmm_strided_q.py confirms torch.bmm consumes lda=6400 < m=8192 "
        "without an implicit copy on PPU, and concat_mla_q takes arbitrary "
        "strides, so the copy buys nothing. Non-PPU platforms delegate."
    ),
    remove_when=(
        "upstream KimiK3DSAAttention._fused_attention stops forcing q "
        "contiguous under has_prefills, or every MHA prefill backend PPU can "
        "select is documented to require a contiguous query."
    ),
)
def _fused_attention(self, hidden_states: torch.Tensor) -> torch.Tensor:
    """Kimi K3.1 DSA front end, without the prefill query copy on PPU."""
    if not current_platform.is_ppu():
        return _upstream_fused_attention(self, hidden_states)
    return _fused_attention_ppu(self, hidden_states)
