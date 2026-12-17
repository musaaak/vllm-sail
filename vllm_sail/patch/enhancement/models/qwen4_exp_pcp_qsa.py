# ruff: noqa: F821
# Copied bodies resolve globals in their upstream module through bind_body.
# SPDX-License-Identifier: Apache-2.0
"""Qwen4Exp QSA owner/indexer PCP patches (upstream PR #70326).

QSA keeps local Q rows while every rank writes the full global K/V into its
own cache: the owner starts a side-stream all_gather of cat(K, V), restores
global token order with ``pcp_hidden_restore_idx`` and writes at the global
slot mapping (``.pcp_global`` metadata). The indexer selects on the local
batch but updates its raw/compressed key caches from the gathered global
rows at global positions.

Installs after ``qwen4_exp_pcp`` (model/state flow) and before the FA3 and
fp4 QSA patches, whose module-level captures must see the PCP-aware bodies.
The owner disables the fused main prepare under PCP (it writes local slots
only); the indexer-only fused prepare runs over local Q / global K through
the ``qwen4_exp_pcp_qsa_prepare`` kernel patch.
"""

from __future__ import annotations

from vllm.compilation.breakable_cudagraph import eager_break_during_capture
from vllm.distributed import get_pcp_group

# Upstream has an import cycle: ``qsa`` does ``from . import model`` while
# ``model`` does ``from .qsa import Qwen4ExpQSAAttention``; establish the
# order vLLM itself uses (same guard as the FA3 QSA patch).
from vllm.models.qwen4_exp.common import qsa_indexer as _common_qsa_indexer
from vllm.models.qwen4_exp.nvidia import model  # noqa: F401
from vllm.models.qwen4_exp.nvidia import qsa as _qsa
from vllm.models.qwen4_exp.nvidia import qsa_indexer as _qsa_indexer

from vllm_sail.models.qwen4_exp.pcp_policy import PCP_GLOBAL_METADATA_SUFFIX
from vllm_sail.models.qwen4_exp.qsa_pcp import start_pcp_kv_gather
from vllm_sail.patch.bodies import bind_body
from vllm_sail.patch.utils import patch, patch_value

_REASON = (
    "Qwen4Exp PCP attends with local Q rows over globally-written KV: the "
    "QSA owner must gather K/V and write at global slots, and the indexer "
    "must update its caches from global rows while selecting locally."
)
_REMOVE_WHEN = (
    "upstream PR #70326 (Qwen4Exp prefill context parallelism) lands in "
    "the verified vLLM pin."
)

_QSA = "vllm.models.qwen4_exp.nvidia.qsa"
_INDEXER = "vllm.models.qwen4_exp.nvidia.qsa_indexer"
_COMMON_INDEXER = "vllm.models.qwen4_exp.common.qsa_indexer"

QSAIndexerMetadataBuilder = _common_qsa_indexer.QSAIndexerMetadataBuilder

patch_value(
    "vllm.models.qwen4_exp.common.qsa",
    "PCP_GLOBAL_METADATA_SUFFIX",
    PCP_GLOBAL_METADATA_SUFFIX,
    reason=_REASON,
    remove_when=_REMOVE_WHEN,
    allow_missing=True,
)
patch_value(
    _QSA,
    "PCP_GLOBAL_METADATA_SUFFIX",
    PCP_GLOBAL_METADATA_SUFFIX,
    reason=_REASON,
    remove_when=_REMOVE_WHEN,
    allow_missing=True,
)
patch_value(
    _INDEXER,
    "PCP_GLOBAL_METADATA_SUFFIX",
    PCP_GLOBAL_METADATA_SUFFIX,
    reason=_REASON,
    remove_when=_REMOVE_WHEN,
    allow_missing=True,
)
patch_value(
    _INDEXER,
    "get_pcp_group",
    get_pcp_group,
    reason=_REASON,
    remove_when=_REMOVE_WHEN,
    allow_missing=True,
)


@patch(
    _QSA,
    "Qwen4ExpQSABackend.supports_pcp",
    reason=_REASON,
    remove_when=_REMOVE_WHEN,
    allow_missing=True,
)
@classmethod
def qsa_backend_supports_pcp(cls) -> bool:
    return True


@patch(
    _COMMON_INDEXER,
    "QSAIndexerBackend.supports_pcp",
    reason=_REASON,
    remove_when=_REMOVE_WHEN,
    allow_missing=True,
)
@classmethod
def indexer_backend_supports_pcp(cls) -> bool:
    # The base classmethod resolves get_impl_cls(), which this dummy backend
    # leaves unimplemented; answer directly.
    return True


_upstream_nvidia_builder_init = _qsa.Qwen4ExpQSANvidiaMetadataBuilder.__init__


@patch(
    _QSA,
    "Qwen4ExpQSANvidiaMetadataBuilder.__init__",
    reason=_REASON,
    remove_when=_REMOVE_WHEN,
)
def nvidia_builder_init(self, kv_cache_spec, layer_names, vllm_config, device):
    _upstream_nvidia_builder_init(
        self, kv_cache_spec, layer_names, vllm_config, device
    )
    # PPU MODIFICATION: begin — FlashInfer prefill plans describe the local
    # batch only; PCP attends over globally-written KV with the Triton
    # kernel (PR #70326).
    if vllm_config.parallel_config.prefill_context_parallel_size > 1:
        self.use_flashinfer = False
    # PPU MODIFICATION: end


@patch(
    _QSA,
    "Qwen4ExpQSAAttention._start_pcp_kv_gather",
    reason=_REASON,
    remove_when=_REMOVE_WHEN,
    allow_missing=True,
)
def _start_pcp_kv_gather(self, key, value):
    return start_pcp_kv_gather(key, value)


def indexer_builder_init(
    self,
    kv_cache_spec: AttentionSpec,
    layer_names: list[str],
    vllm_config: VllmConfig,
    device: torch.device,
) -> None:
    # PPU MODIFICATION: begin — explicit super for bind_body.
    super(QSAIndexerMetadataBuilder, self).__init__(
        kv_cache_spec, layer_names, vllm_config, device
    )
    # PPU MODIFICATION: end
    self._init_reorder_batch_threshold(1, supports_spec_as_decode=True)
    assert self.reorder_batch_threshold is not None
    # The raw-key ring is the only QSA cache with an uncompressed spec.
    self.is_circular_buffer = not isinstance(kv_cache_spec, MLAAttentionSpec)
    if isinstance(kv_cache_spec, MLAAttentionSpec):
        compress_ratio = kv_cache_spec.tokens_per_state
        assert isinstance(compress_ratio, int), (
            "QSA compression requires an integer tokens_per_state"
        )
        self.compress_ratio = compress_ratio
    else:
        self.compress_ratio = 1
    self.storage_block_size = kv_cache_spec.num_states
    max_tokens = vllm_config.scheduler_config.max_num_batched_tokens
    self.token_to_req_buffer = torch.empty(
        max_tokens, dtype=torch.int32, device=device
    )
    self.slot_mapping_buffer = torch.empty(
        max_tokens, dtype=torch.int64, device=device
    )
    self.logical_positions_buffer = torch.empty(
        max_tokens, dtype=torch.int64, device=device
    )
    self.visible_blocks_buffer = torch.empty(
        max_tokens, dtype=torch.int32, device=device
    )
    max_requests = vllm_config.scheduler_config.max_num_seqs
    # PPU MODIFICATION: begin — the global builder sees up to pcp_world times
    # the local request count; double the capacity before buffer sizing
    # (PR #70326).
    if vllm_config.parallel_config.prefill_context_parallel_size > 1:
        max_requests *= 2
    # PPU MODIFICATION: end
    self.request_capacity = max_requests
    if not self.is_circular_buffer and self.compress_ratio != 1:
        max_k_work = (
            max_tokens + (self.compress_ratio - 1) * max_requests
        ) // self.compress_ratio
        self.k_work_metadata_buffer = torch.empty(
            max_k_work, 2, dtype=torch.int32, device=device
        )
    else:
        self.k_work_metadata_buffer = torch.empty(
            0, 2, dtype=torch.int32, device=device
        )


indexer_builder_init = patch(
    _COMMON_INDEXER,
    "QSAIndexerMetadataBuilder.__init__",
    reason=_REASON,
    remove_when=_REMOVE_WHEN,
)(bind_body(indexer_builder_init, _common_qsa_indexer))


def apply_qsa_rope(
    rotary_emb: nn.Module,
    positions: torch.Tensor,
    tensor: torch.Tensor,
) -> torch.Tensor:
    """Apply the main attention's exact 1D/MRoPE composition to QSA heads."""
    num_tokens, _, head_dim = tensor.shape
    # PPU MODIFICATION: begin — a PCP rank can hold zero local rows.
    if num_tokens == 0:
        return tensor
    # PPU MODIFICATION: end
    rotary_dim = rotary_emb.rotary_dim
    cache = rotary_emb._match_cos_sin_cache_dtype(tensor)  # noqa: SLF001
    cos_sin = cache[positions]
    cos, sin = cos_sin.chunk(2, dim=-1)
    if positions.ndim == 2:
        shape = tensor.shape
        tensor, _ = triton_mrope(
            tensor.reshape(num_tokens, -1),
            tensor.new_empty((num_tokens, head_dim)),
            cos,
            sin,
            rotary_emb.mrope_section,
            head_dim,
            rotary_dim,
            rotary_emb.mrope_interleaved,
            rotary_emb.is_neox_style,
        )
        return tensor.reshape(shape)

    rotated = rotary_emb.apply_rotary_emb.forward_cuda(
        tensor[..., :rotary_dim],
        cos,
        sin,
    )
    return torch.cat((rotated, tensor[..., rotary_dim:]), dim=-1)


apply_qsa_rope = patch(
    _INDEXER,
    "apply_qsa_rope",
    reason=_REASON,
    remove_when=_REMOVE_WHEN,
)(bind_body(apply_qsa_rope, _qsa_indexer))


def indexer_forward(
    self,
    projected_qk: torch.Tensor,
    positions: torch.Tensor,
    out: torch.Tensor | None = None,
    *,
    attn: "Qwen4ExpQSAAttention",
    qkv: torch.Tensor | None = None,
    slot_mapping: torch.Tensor | None = None,
    main_kv_cache: torch.Tensor | None = None,
    # PPU MODIFICATION: begin — PCP gather/restore inputs (PR #70326).
    pcp_hidden_restore_idx: torch.Tensor | None = None,
    pcp_global_positions: torch.Tensor | None = None,
    # PPU MODIFICATION: end
) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
    """Update indexer caches and select compressed blocks from pre-projected Q/K.

    Returns the selection `[num_tokens, block_topk]`: each row's top-k
    compressed block IDs (request-relative, valid entries first, -1
    padded). Attention covers those blocks' tokens plus the open group's
    causal tail, which follows from the row's query position.

    With `attn.use_fused_qsa_prepare`, the same launch also writes
    `attn`'s K/V into `main_kv_cache` at `slot_mapping` and prepares
    its Q and gate from `qkv`, returned as the second element (None
    otherwise). `qkv`, `slot_mapping` and `main_kv_cache` are only
    read in that mode.
    """
    metadata = self._metadata()
    if metadata is None:
        # Preserve step-0 indices when later MTP steps reuse the buffer.
        if self.skip_topk and out is not None:
            return out, None
        result = torch.full(
            (projected_qk.shape[0], self.block_topk),
            -1,
            dtype=torch.int32,
            device=projected_qk.device,
        )
        if out is not None:
            out.copy_(result)
            return out, None
        return result, None

    from .ops.qsa import qsa_compress_groups_with_ratio, qsa_store_cache_rows
    from .ops.qsa_indexer import (
        qsa_select_paged_decode,
        qsa_select_paged_prefill,
    )

    # PPU MODIFICATION: begin — selection stays on the local batch; cache
    # updates use the global-batch metadata under PCP (PR #70326).
    selection_raw_metadata, selection_compressed_metadata = metadata
    raw_metadata = selection_raw_metadata
    compressed_metadata = selection_compressed_metadata
    use_pcp = pcp_hidden_restore_idx is not None
    if use_pcp:
        forward_metadata = get_forward_context().attn_metadata
        assert isinstance(forward_metadata, dict)
        raw_metadata = cast(
            QSAIndexerMetadata,
            forward_metadata[
                self.raw_key_cache.prefix + PCP_GLOBAL_METADATA_SUFFIX
            ],
        )
        compressed_metadata = cast(
            QSAIndexerMetadata,
            forward_metadata[
                self.compressed_key_cache.prefix + PCP_GLOBAL_METADATA_SUFFIX
            ],
        )
    num_tokens = selection_raw_metadata.num_actual_tokens
    global_num_tokens = raw_metadata.num_actual_tokens
    projected_q, local_raw_keys = projected_qk.split(
        (
            self.index_n_heads * self.index_head_dim,
            self.index_kv_heads * self.index_head_dim,
        ),
        dim=-1,
    )
    projected_q = projected_q[:num_tokens]
    local_positions = positions[..., :num_tokens]
    # The owner keeps use_fused_qsa_prepare False under PCP (the main
    # prepare has no global-slot writer); the indexer-only fused prepare
    # runs over local Q / global K through the key_positions kernel patch.
    use_fused_indexer = attn.use_fused_qsa_prepare or (
        use_pcp and self.use_fused_pre_indexer
    )
    q = None
    if not use_fused_indexer:
        q = projected_q.reshape(-1, self.index_n_heads, self.index_head_dim)
        q = self.q_layernorm(q.reshape(-1, self.index_head_dim)).reshape_as(q)
        q = apply_qsa_rope(self.rotary_emb, local_positions, q)
        q = q.to(self.indexer_dtype)
    if use_pcp:
        if pcp_global_positions is None:
            raise ValueError("QSA PCP requires global positions")
        gathered_raw_keys = get_pcp_group().all_gather(
            local_raw_keys.contiguous(), dim=0
        )
        assert pcp_hidden_restore_idx is not None
        raw_keys = gathered_raw_keys[pcp_hidden_restore_idx]
        global_positions = pcp_global_positions[..., :global_num_tokens]
    else:
        raw_keys = local_raw_keys[:global_num_tokens]
        global_positions = local_positions
    # PPU MODIFICATION: end
    raw_key_state_cache = self.raw_key_cache
    compressed_key_cache = self.compressed_key_cache.kv_cache

    main_outputs: tuple[torch.Tensor, torch.Tensor] | None = None
    # PPU MODIFICATION: begin — use_fused_indexer alias; the main prepare is
    # optional so PCP can run the indexer-only fused launch (PR #70326).
    if use_fused_indexer:
        main_kwargs = {}
        if attn.use_fused_qsa_prepare:
            if qkv is None or slot_mapping is None or main_kv_cache is None:
                raise ValueError(
                    "fused QSA prepare requires qkv, slot_mapping and main_kv_cache"
                )
            main_kv_cache = main_kv_cache.transpose(1, 2)
            if attn.kv_cache_dtype in ("fp8", "fp8_e4m3"):
                main_kv_cache = main_kv_cache.view(torch.float8_e4m3fn)
            main_kwargs = dict(
                main_qkv=qkv[:num_tokens],
                main_q_norm_weight=attn.q_norm.weight,
                main_k_norm_weight=attn.k_norm.weight,
                main_eps=attn.q_norm.variance_epsilon,
                main_kv_cache=main_kv_cache,
                main_slot_mapping=slot_mapping[:num_tokens],
                main_k_scale=attn._k_scale_float,
                main_v_scale=attn._v_scale_float,
                main_nvfp4=attn.kv_cache_dtype == "nvfp4",
            )
        # PPU MODIFICATION: end
        q = projected_q.new_empty(
            num_tokens,
            self.index_n_heads,
            self.index_head_dim,
            dtype=self.indexer_dtype,
        )
        main_outputs = qsa_prepare(
            projected_q,
            raw_keys,
            # PPU MODIFICATION: begin — local query positions (PR #70326).
            local_positions,
            # PPU MODIFICATION: end
            self.rotary_emb.cos_sin_cache,
            self.q_layernorm.weight,
            self.k_layernorm.weight,
            self.q_layernorm.variance_epsilon,
            q,
            raw_key_state_cache.kv_cache,
            raw_metadata.slot_mapping,
            raw_metadata.block_table,
            raw_metadata.query_start_loc,
            raw_metadata.logical_positions,
            compressed_key_cache,
            compressed_metadata.slot_mapping,
            compressed_metadata.k_work_metadata,
            compress_ratio=self.compress_ratio,
            mrope_section=getattr(self.rotary_emb, "mrope_section", None),
            rope_pos_offset=(
                raw_key_state_cache.rope_position_offset
                if raw_key_state_cache.rope_position_cache is not None
                else None
            ),
            # PPU MODIFICATION: begin — global K positions under PCP; main
            # kwargs only when the owner's fused prepare is on (PR #70326).
            key_positions=global_positions if use_pcp else None,
            **main_kwargs,
            # PPU MODIFICATION: end
        )
    else:
        # Unfused reference path
        # PPU MODIFICATION: begin — q was prepared above (PR #70326).
        assert q is not None
        # PPU MODIFICATION: end
        raw_key_cache = raw_key_state_cache.key_cache
        rope_position_cache = raw_key_state_cache.rope_position_cache
        if rope_position_cache is None:
            position_rows = raw_metadata.logical_positions.view(-1, 1, 1).expand(
                -1, 1, 3
            )
        else:
            # PPU MODIFICATION: begin — global positions (PR #70326).
            position_rows = canonical_qsa_rope_positions(global_positions).to(
                device=raw_key_cache.device
            )
            # PPU MODIFICATION: end
        pooled, first_positions = qsa_compress_groups_with_ratio(
            raw_keys.reshape(-1, 1, self.index_head_dim),
            position_rows,
            raw_key_cache,
            raw_metadata.block_table,
            raw_metadata.token_to_req,
            raw_metadata.query_start_loc,
            raw_metadata.logical_positions,
            compressed_metadata.slot_mapping,
            self.compress_ratio,
            rope_position_cache,
        )
        compressed_keys = self.k_layernorm(
            pooled.reshape(-1, self.index_head_dim)
        ).reshape(-1, 1, self.index_head_dim)
        if getattr(self.rotary_emb, "mrope_section", None):
            first_positions = first_positions.transpose(0, 1)
        else:
            first_positions = first_positions[:, 0]
        compressed_keys = apply_qsa_rope(
            self.rotary_emb,
            first_positions,
            compressed_keys,
        )
        qsa_store_cache_rows(
            compressed_key_cache,
            compressed_metadata.slot_mapping,
            compressed_keys,
        )
        qsa_store_cache_rows(
            raw_key_cache,
            raw_metadata.slot_mapping,
            raw_keys,
        )
        if rope_position_cache is not None:
            qsa_store_cache_rows(
                rope_position_cache,
                raw_metadata.slot_mapping,
                position_rows,
            )

    if self.skip_topk:
        if out is None:
            raise RuntimeError("QSA top-k reuse requires an output buffer")
        return out, main_outputs

    if out is None:
        out = torch.empty(
            num_tokens, self.block_topk, dtype=torch.int32, device=q.device
        )
    elif out.shape != (num_tokens, self.block_topk):
        raise ValueError("QSA selection output has an invalid shape")

    # PPU MODIFICATION: begin — selection reads the local metadata
    # (PR #70326).
    num_decode_tokens = selection_compressed_metadata.num_decode_tokens
    decode_query_len = selection_compressed_metadata.decode_query_len
    visible_blocks = selection_compressed_metadata.visible_blocks[:num_tokens]
    block_indices = out
    # Decode requests occupy the leading rows and share one query length.
    if num_decode_tokens:
        num_decodes = selection_compressed_metadata.num_decodes
        if num_decodes * decode_query_len != num_decode_tokens:
            raise ValueError("QSA decode rows must form a uniform request batch")
        decode_slice = slice(0, num_decode_tokens)
        qsa_select_paged_decode(
            q[decode_slice],
            compressed_key_cache,
            selection_compressed_metadata.block_table[:num_decodes],
            visible_blocks[decode_slice],
            self.token_topk,
            self.compress_ratio,
            decode_query_len,
            block_indices[decode_slice],
            self.topk_backend,
        )

    # Prefill requests follow the leading decode rows in the reordered batch.
    if num_decode_tokens < num_tokens:
        num_decodes = selection_compressed_metadata.num_decodes
        prefill_slice = slice(num_decode_tokens, num_tokens)
        qsa_select_paged_prefill(
            q[prefill_slice],
            compressed_key_cache,
            selection_compressed_metadata.block_table[num_decodes:],
            selection_compressed_metadata.query_start_loc[num_decodes:],
            visible_blocks[prefill_slice],
            self.token_topk,
            self.compress_ratio,
            selection_compressed_metadata.max_query_len,
            block_indices[prefill_slice],
            selection_compressed_metadata.max_seq_len,
            self.topk_backend,
        )
    # PPU MODIFICATION: end
    return out, main_outputs


indexer_forward = patch(
    _INDEXER,
    "QSAIndexer.forward",
    reason=_REASON,
    remove_when=_REMOVE_WHEN,
)(bind_body(indexer_forward, _qsa_indexer))


def owner_init(
    self,
    *,
    vllm_config: VllmConfig,
    config: Qwen4ExpTextConfig,
    layer_id: int,
    topk_indices_buffer: torch.Tensor,
    quant_config: QuantizationConfig | None = None,
    reduce_results: bool = True,
    prefix: str = "",
) -> None:
    nn.Module.__init__(self)
    cache_config = vllm_config.cache_config
    model_config = vllm_config.model_config
    if cache_config is None:
        raise ValueError("Qwen4Exp QSA requires a paged KV cache")
    if model_config.dtype != torch.bfloat16:
        raise NotImplementedError("Qwen4Exp QSA currently requires BF16")
    if cache_config.cache_dtype == "nvfp4":
        architecture = model_config.architecture
        speculative_config = vllm_config.speculative_config
        if (
            architecture == "Qwen4ExpMTP"
            and speculative_config is not None
            and speculative_config.target_model_config is not None
        ):
            architecture = speculative_config.target_model_config.architecture
        if architecture != "Qwen4MoeForConditionalGeneration":
            raise NotImplementedError(
                "QSA QAT NVFP4 KV cache requires Qwen4MoeForConditionalGeneration"
            )
    if cache_config.cache_dtype not in (
        "auto",
        "bfloat16",
        "fp8",
        "fp8_e4m3",
        "nvfp4",
    ):
        raise NotImplementedError(
            "Qwen4Exp QSA requires a BF16, FP8-e4m3 or NVFP4 main KV cache"
        )
    if getattr(quant_config, "kv_cache_scheme", None) is not None:
        raise NotImplementedError("Qwen4Exp QSA does not support KV quantization")
    parallel_config = vllm_config.parallel_config
    # PPU MODIFICATION: begin — PCP is supported; DCP stays rejected
    # (PR #70326).
    if parallel_config.decode_context_parallel_size > 1:
        raise NotImplementedError(
            "Qwen4Exp QSA does not support decode context parallelism"
        )
    # PPU MODIFICATION: end
    if not getattr(config, "is_causal", True):
        raise NotImplementedError("Qwen4Exp QSA requires causal decoder attention")

    self.config = config
    self.hidden_size = int(config.hidden_size)
    # PPU MODIFICATION: begin — PCP flag (PR #70326).
    self.use_pcp = parallel_config.prefill_context_parallel_size > 1
    # PPU MODIFICATION: end
    tp_size = get_tensor_model_parallel_world_size()
    self.total_num_heads = int(config.num_attention_heads)
    if self.total_num_heads % tp_size:
        raise ValueError("QSA attention heads must be divisible by TP size")
    self.num_heads = self.total_num_heads // tp_size
    # Decode/verify batches have at most 1 + num_spec query tokens per
    # request; use_prefill_config (max_query_len > this) steers the
    # config table. Shorter batches take the decode profile — harmless,
    # the difference is tile-shape tuning, not correctness.
    self._max_decode_query_len = 1 + vllm_config.num_speculative_tokens
    self.total_num_kv_heads = int(config.num_key_value_heads)
    if self.total_num_kv_heads >= tp_size:
        if self.total_num_kv_heads % tp_size:
            raise ValueError("QSA KV heads must be divisible by TP size")
    elif tp_size % self.total_num_kv_heads:
        raise ValueError("TP size must be divisible by replicated QSA KV heads")
    self.num_kv_heads = max(1, self.total_num_kv_heads // tp_size)
    self.head_dim = int(config.head_dim or self.hidden_size // self.total_num_heads)
    self.q_size = self.num_heads * self.head_dim
    self.kv_size = self.num_kv_heads * self.head_dim
    self.scaling = self.head_dim**-0.5
    # Qwen4Exp full-attention checkpoints always pack a sigmoid output
    # gate next to Q, even when an inherited config default says otherwise.
    self.attn_output_gate = True

    self.qkv_proj = QKVParallelLinear(
        self.hidden_size,
        self.head_dim,
        self.total_num_heads * (1 + self.attn_output_gate),
        self.total_num_kv_heads,
        bias=False,
        quant_config=model.without_modelopt_fp4(quant_config),
        prefix=f"{prefix}.qkv_proj",
    )
    self.o_proj = RowParallelLinear(
        self.total_num_heads * self.head_dim,
        self.hidden_size,
        bias=False,
        reduce_results=reduce_results,
        quant_config=quant_config,
        prefix=f"{prefix}.o_proj",
    )
    self.rotary_emb = get_rope(
        head_size=self.head_dim,
        max_position=config.max_position_embeddings,
        rope_parameters=config.rope_parameters,
        mrope_positions_factor=mrope_positions_factor(vllm_config),
    )
    self.q_norm = GemmaRMSNorm(self.head_dim, eps=config.rms_norm_eps)
    self.k_norm = GemmaRMSNorm(self.head_dim, eps=config.rms_norm_eps)

    mrope_section = getattr(self.rotary_emb, "mrope_section", None)
    supports_mrope = bool(
        type(self.rotary_emb) is MRotaryEmbedding
        and mrope_section
        and len(mrope_section) == 3
        and sum(mrope_section) == self.rotary_emb.rotary_dim // 2
        and getattr(self.rotary_emb, "mrope_interleaved", False)
    )
    supports_dtype = getattr(self.rotary_emb, "dtype", None) in (
        torch.float16,
        torch.bfloat16,
    )
    self.use_fused_qk_norm_rope_gate = (
        self.attn_output_gate
        and getattr(self.rotary_emb, "is_neox_style", False)
        and current_platform.is_cuda()
        and supports_dtype
        and (not mrope_section or supports_mrope)
    )

    self.layer_name = f"{prefix}.attn"
    self.attn_type = AttentionType.DECODER
    self.kv_cache_dtype = qsa_kv_cache_dtype(cache_config, prefix)
    self.kv_cache_torch_dtype = kv_cache_dtype_str_to_dtype(
        self.kv_cache_dtype, model_config
    )
    # uint8 storage must hold e4m3 or nvfp4 bytes (not, e.g., fp8_e5m2).
    if self.kv_cache_torch_dtype not in (torch.bfloat16, torch.uint8) or (
        self.kv_cache_torch_dtype == torch.uint8
        and self.kv_cache_dtype not in ("fp8", "fp8_e4m3", "nvfp4")
    ):
        raise NotImplementedError(
            "Qwen4Exp QSA requires BF16, FP8-e4m3, or NVFP4 (uint8) cache storage"
        )
    self.kv_sharing_target_layer_name = None
    self.kv_cache = torch.tensor([])
    set_default_quant_scales(self, register_buffer=True)

    index_group = build_qsa_hisparse_index_group(
        vllm_config,
        config.indexer_budget // config.indexer_compress_ratio,
        config.indexer_compress_ratio,
        row_width=self.num_kv_heads * 2 * self.head_dim,
        kv_cache_dtype=self.kv_cache_dtype,
        device=topk_indices_buffer.device,
    )
    self.index_group = index_group
    # PPU MODIFICATION: begin — HiSparse index groups stay fail-closed under
    # PCP (PR #70326).
    if self.use_pcp and self.index_group is not None:
        raise NotImplementedError("Qwen4Exp QSA PCP does not support HiSparse")
    # PPU MODIFICATION: end
    self.hisparse_cache = index_group.cache(0) if index_group else None
    self.attn_backend = (
        Qwen4ExpQSAHiSparseBackend if index_group else Qwen4ExpQSABackend
    )
    self.impl: Qwen4ExpQSAImpl = Qwen4ExpQSAImpl(  # type: ignore[assignment]
        self.num_heads,
        self.head_dim,
        self.scaling,
        self.num_kv_heads,
        self.kv_cache_dtype,
        index_group=index_group,
    )
    self.indexer = QSAIndexer(
        vllm_config=vllm_config,
        config=config,
        layer_id=layer_id,
        rotary_emb=self.rotary_emb,
        quant_config=quant_config,
        prefix=f"{prefix}.indexer",
    )
    self.block_topk = self.indexer.token_topk // self.indexer.compress_ratio
    # An FP8 cache takes FP8 Q with unit scale; BF16 and NVFP4 keep BF16 Q.
    self.q_dtype = (
        torch.float8_e4m3fn
        if self.kv_cache_dtype in ("fp8", "fp8_e4m3")
        else torch.bfloat16
    )
    self.flashinfer_qsa_supported = (
        # PPU MODIFICATION: begin — no FlashInfer under PCP (PR #70326).
        not self.use_pcp
        # PPU MODIFICATION: end
        and index_group is None
        and not self.impl.is_nvfp4
        and is_flashinfer_qsa_supported(
            self.kv_cache_torch_dtype,
            self.indexer.compress_ratio,
            self.block_topk,
            self.head_dim,
            self.num_heads,
            self.num_kv_heads,
        )
    )
    # One launch does the indexer prepare, the main QK-norm/RoPE/gate and
    # the main K/V cache write (see QSAIndexer.forward); otherwise all of
    # them take the separate kernels. The fused writer receives an fp8
    # pointer, which Triton cannot lower below sm_89.
    self.use_fused_qsa_prepare = (
        # PPU MODIFICATION: begin — the fused main prepare writes local
        # slots only; PCP writes main K/V at global slots through the
        # owner's gather path (PR #70326).
        not self.use_pcp
        # PPU MODIFICATION: end
        and self.use_fused_qk_norm_rope_gate
        and self.indexer.use_fused_pre_indexer
        and (
            self.kv_cache_torch_dtype != torch.uint8
            or current_platform.has_device_capability(89)
        )
    )
    # Without a quant config here (BF16, or ModelOpt FP4, which keeps
    # attention in BF16) the fused layer is unquantized. Otherwise the
    # indexer shares the q/k/v GEMM only if it uses the same quant method.
    fused_quant_config = model.without_modelopt_fp4(quant_config)
    projection_method = type(self.qkv_proj.quant_method)
    self.fuse_indexer_projection = vllm_config.lora_config is None and (
        fused_quant_config is None
        or projection_method is type(self.indexer.index_qk_proj.quant_method)
    )
    if self.fuse_indexer_projection:
        self.index_qk_size = self.indexer.index_qk_proj.output_size
        self.qkv_proj = Qwen4ExpQSAQKVIndexerLinear(
            self.qkv_proj,
            self.index_qk_size,
            fused_quant_config,
        )
        del self.indexer.index_qk_proj

    # Shared across QSA layers (and with the MTP draft): each row's
    # selected compressed block IDs.
    self.topk_indices_buffer = topk_indices_buffer
    # MTP draft layers only: the query position each top-k row was selected
    # at, so skip_topk steps reuse step 0's open-group tail with its blocks.
    # None elsewhere: attention reads the batch's logical positions.
    self.topk_positions_buffer: torch.Tensor | None = None

    static_context = vllm_config.compilation_config.static_forward_context
    if self.layer_name in static_context:
        raise ValueError(f"Duplicate layer name: {self.layer_name}")
    static_context[self.layer_name] = self


owner_init = patch(
    _QSA,
    "Qwen4ExpQSAAttention.__init__",
    reason=_REASON,
    remove_when=_REMOVE_WHEN,
)(bind_body(owner_init, _qsa))


def run_qsa(
    self,
    projected_qk: torch.Tensor,
    positions: torch.Tensor,
    query: torch.Tensor | None,
    key: torch.Tensor | None,
    value: torch.Tensor | None,
    output: torch.Tensor,
    output_gate: torch.Tensor | None,
    qkv: torch.Tensor,
    # PPU MODIFICATION: begin — PCP gather/restore inputs (PR #70326).
    pcp_hidden_restore_idx: torch.Tensor | None,
    pcp_global_positions: torch.Tensor | None,
    pcp_kv_gather: tuple[torch.cuda.Stream, torch.Tensor, int, int] | None,
    # PPU MODIFICATION: end
) -> None:
    # query/key/value/output_gate are None when the fused prepare runs
    # inside the indexer launch.
    metadata = get_forward_context().attn_metadata
    if isinstance(metadata, list):
        metadata = metadata[0]
    if not isinstance(metadata, dict):
        # Profiling/dummy run: the indexer allocates its selection scratch
        # on demand, so touch its peak here for the memory profiler (as
        # sparse_attn_indexer does): the prefill logits budget or the
        # worst-case decode logits [decode tokens, compressed columns],
        # plus the top-k workspace.
        logits_bytes = envs.VLLM_SPARSE_INDEXER_MAX_LOGITS_MB * 1024 * 1024
        cfg = get_current_vllm_config_or_none()
        if cfg is not None:
            spec = cfg.speculative_config
            num_spec = spec.num_speculative_tokens if spec is not None else 0
            decode_tokens = min(
                cfg.scheduler_config.max_num_seqs * (num_spec + 1),
                cfg.scheduler_config.max_num_batched_tokens,
            )
            block_size = cfg.cache_config.block_size
            columns = cdiv(cfg.model_config.max_model_len, block_size) * cdiv(
                block_size, self.indexer.compress_ratio
            )
            logits_bytes = max(logits_bytes, decode_tokens * columns * 4)
            if self.flashinfer_qsa_supported:
                logits_bytes += get_workspace_size(
                    cfg.scheduler_config.max_num_batched_tokens,
                    cfg.scheduler_config.max_num_seqs,
                    self.num_heads,
                    self.num_kv_heads,
                    self.head_dim,
                    block_size,
                    cdiv(cfg.model_config.max_model_len, block_size) * block_size,
                    self.indexer.compress_ratio,
                    self.block_topk,
                    self.kv_cache_torch_dtype,
                    output.device,
                )
        _ = torch.empty(
            logits_bytes + _TOPK_WORKSPACE_BYTES,
            dtype=torch.uint8,
            device=output.device,
        )
        output.zero_()
        return
    main_metadata = cast(
        Qwen4ExpQSANvidiaMetadata | Qwen4ExpQSAHiSparseMetadata,
        metadata[self.layer_name],
    )
    # PPU MODIFICATION: begin — KV writes use the global metadata under PCP
    # (PR #70326).
    pcp_active = pcp_hidden_restore_idx is not None
    global_main_metadata = (
        cast(
            Qwen4ExpQSANvidiaMetadata,
            metadata[self.layer_name + PCP_GLOBAL_METADATA_SUFFIX],
        )
        if pcp_active
        else main_metadata
    )
    # PPU MODIFICATION: end
    if self.kv_cache.numel() == 0:
        raise RuntimeError("QSA main K/V cache is not bound")

    num_tokens = main_metadata.num_actual_tokens
    indexer_metadata = cast(
        QSAIndexerMetadata,
        metadata[self.indexer.raw_key_cache.prefix],
    )
    main_kv_cache = self.kv_cache
    slot_mapping = main_metadata.slot_mapping
    if self.index_group is not None:
        self.index_group.prepare_for_batch(0, main_metadata)
        device_view, slot_mapping, _ = self.index_group.cache(0).write_target(
            num_tokens, slot_mapping.shape[0]
        )
        main_kv_cache = self.impl.kv_view(device_view)
    selected, main_outputs = self.indexer(
        projected_qk,
        positions,
        self.topk_indices_buffer[:num_tokens],
        attn=self,
        qkv=qkv,
        slot_mapping=slot_mapping,
        main_kv_cache=main_kv_cache,
        # PPU MODIFICATION: begin — PCP gather/restore inputs (PR #70326).
        pcp_hidden_restore_idx=pcp_hidden_restore_idx,
        pcp_global_positions=pcp_global_positions,
        # PPU MODIFICATION: end
    )
    if selected.shape != (num_tokens, self.indexer.block_topk):
        raise RuntimeError("QSA indexer returned an invalid selection shape")
    positions_buffer = self.topk_positions_buffer
    if positions_buffer is None:
        selected_positions = indexer_metadata.logical_positions[:num_tokens]
    else:
        if not self.indexer.skip_topk:
            positions_buffer[:num_tokens].copy_(
                indexer_metadata.logical_positions[:num_tokens]
            )
        selected_positions = positions_buffer[:num_tokens]
    if main_outputs is None:
        assert key is not None and value is not None
        # PPU MODIFICATION: begin — wait for the side-stream gather, restore
        # global token order and write at the global slot mapping
        # (PR #70326).
        if pcp_active:
            assert pcp_hidden_restore_idx is not None
            if pcp_kv_gather is None:
                raise RuntimeError("QSA PCP K/V gather was not started")
            stream, gathered_kv, key_width, value_width = pcp_kv_gather
            current_stream = torch.cuda.current_stream()
            current_stream.wait_stream(stream)
            gathered_kv.record_stream(current_stream)
            global_kv = gathered_kv[pcp_hidden_restore_idx]
            key, value = global_kv.split((key_width, value_width), dim=-1)
            key = key.reshape(-1, self.num_kv_heads, self.head_dim).contiguous()
            value = value.reshape(-1, self.num_kv_heads, self.head_dim).contiguous()
            slot_mapping = global_main_metadata.slot_mapping
        num_rows = global_main_metadata.num_actual_tokens
        # PPU MODIFICATION: end
        self.impl.do_kv_cache_update(
            self, key[:num_rows], value[:num_rows], main_kv_cache, slot_mapping
        )
        assert query is not None
        if query.dtype != self.q_dtype:
            # Unit scale, as in qsa_prepare.
            query = query[:num_tokens].to(self.q_dtype)
    else:
        query, output_gate = main_outputs
    if self.index_group is not None:
        self.index_group.cache(0).finish_kv_update()
    assert query is not None and output_gate is not None
    self.impl.forward(
        self,
        query,
        self.kv_cache,
        main_metadata,
        output,
        token_to_req=indexer_metadata.token_to_req,
        use_prefill_config=main_metadata.max_query_len > self._max_decode_query_len,
        output_gate=output_gate,
        block_indices=selected,
        positions=selected_positions,
    )
    # PPU MODIFICATION: begin — padding rows hold garbage from new_empty;
    # o_proj reads the full tensor (PR #70326).
    if pcp_active and num_tokens < output.shape[0]:
        output[num_tokens:].zero_()
    # PPU MODIFICATION: end


run_qsa = patch(
    _QSA,
    "Qwen4ExpQSAAttention._run_qsa",
    reason=_REASON,
    remove_when=_REMOVE_WHEN,
)(eager_break_during_capture(bind_body(run_qsa, _qsa)))


def owner_forward(
    self,
    positions: torch.Tensor,
    hidden_states: torch.Tensor,
    # PPU MODIFICATION: begin — PCP restore inputs (PR #70326).
    *,
    pcp_hidden_restore_idx: torch.Tensor | None = None,
    pcp_global_positions: torch.Tensor | None = None,
    # PPU MODIFICATION: end
) -> torch.Tensor:
    qkv, _ = self.qkv_proj(hidden_states)
    if self.fuse_indexer_projection:
        qkv, projected_qk = qkv.split(
            [2 * self.q_size + 2 * self.kv_size, self.index_qk_size], dim=-1
        )
    else:
        projected_qk, _ = self.indexer.index_qk_proj(hidden_states)
    num_tokens = hidden_states.shape[0]
    if not self.use_fused_qsa_prepare:
        q, k, v, gate = self._project_qkv_gate(qkv, positions)
        assert gate is not None
        query = q.view(num_tokens, self.num_heads, self.head_dim)
        key = k.view(num_tokens, self.num_kv_heads, self.head_dim)
        value = v.view(num_tokens, self.num_kv_heads, self.head_dim)
    else:
        # Norm/RoPE/gate and the K/V cache write happen inside _run_qsa.
        query = key = value = gate = None
    # PPU MODIFICATION: begin — start the side-stream K/V gather before the
    # indexer runs; on failure wait for it before propagating (PR #70326).
    pcp_kv_gather = None
    if pcp_hidden_restore_idx is not None:
        assert key is not None and value is not None
        pcp_kv_gather = self._start_pcp_kv_gather(key, value)
    attn_output = qkv.new_empty(num_tokens, self.num_heads, self.head_dim)
    try:
        self._run_qsa(
            projected_qk,
            positions,
            query,
            key,
            value,
            attn_output,
            gate,
            qkv,
            pcp_hidden_restore_idx,
            pcp_global_positions,
            pcp_kv_gather,
        )
    except BaseException:
        if pcp_kv_gather is not None:
            torch.cuda.current_stream().wait_stream(pcp_kv_gather[0])
        raise
    # PPU MODIFICATION: end
    flat_output = attn_output.view(num_tokens, -1)
    output, _ = self.o_proj(flat_output)
    return output


owner_forward = patch(
    _QSA,
    "Qwen4ExpQSAAttention.forward",
    reason=_REASON,
    remove_when=_REMOVE_WHEN,
)(bind_body(owner_forward, _qsa))
