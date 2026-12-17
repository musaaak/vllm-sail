# ruff: noqa: F821
# Copied bodies resolve globals in their upstream module through bind_body.
# SPDX-License-Identifier: Apache-2.0
"""Qwen4Exp model/state PCP patches (upstream PR #70326).

Whole-model prefill context parallelism: QSA keeps local Q rows while the
KV cache is written at global slots, GDN runs on the gathered global batch
with PCP-sharded weights and a PCP all-reduce, and PLE n-gram context is
prepared from the global batch. The model state builds local metadata with
builder 0 (GDN/PLE groups filtered out) and global metadata with builder 1,
replacing the recurrent entries and suffixing the rest with
``PCP_GLOBAL_METADATA_SUFFIX``.

Installs after ``qwen4_exp_pcp_worker`` (manager + dual builders) and before
the QSA patches. The QSA owner accepts the ``pcp_*`` forward kwargs starting
with ``qwen4_exp_pcp_qsa``; until then the decoder only passes them under
PCP, which the manager gate keeps fail-closed.
"""

from __future__ import annotations

from importlib import import_module

import torch
from vllm.config import CUDAGraphMode
from vllm.distributed import get_pcp_group
from vllm.utils.torch_utils import async_tensor_h2d
from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata
from vllm.v1.attention.backends.short_conv_attn import PleShortConvAttentionMetadata
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.worker.gpu.input_batch import InputBatch
from vllm.v1.worker.gpu.model_states.interface import ModelSpecificAttnMetadata
from vllm.v1.worker.utils import AttentionGroup

from vllm_sail.models.qwen4_exp.pcp_forward import pcp_restore_global
from vllm_sail.models.qwen4_exp.pcp_policy import PCP_GLOBAL_METADATA_SUFFIX
from vllm_sail.patch.bodies import bind_body
from vllm_sail.patch.utils import patch, patch_value

_REASON = (
    "Qwen4Exp PCP runs GDN/PLE on the global batch while QSA attends with "
    "local Q rows over globally-written KV; the model, decoder layer and "
    "model state need the gather/reduce flow and dual-batch metadata."
)
_REMOVE_WHEN = (
    "upstream PR #70326 (Qwen4Exp prefill context parallelism) lands in "
    "the verified vLLM pin."
)

_model_state = import_module("vllm.models.qwen4_exp.nvidia.model_state")
Qwen4ExpModelState = _model_state.Qwen4ExpModelState
_upstream_state_init = Qwen4ExpModelState.__init__


@patch(
    "vllm.models.qwen4_exp.nvidia.model_state",
    "Qwen4ExpModelState.__init__",
    reason=_REASON,
    remove_when=_REMOVE_WHEN,
)
def __init__(self, vllm_config, model, encoder_cache, device):
    _upstream_state_init(self, vllm_config, model, encoder_cache, device)
    # PPU MODIFICATION: begin — cache the global mamba block-table pointers
    # so preprocess_state only re-uploads them when they change.
    self._pcp_mamba_block_table_ptrs: tuple[int, ...] | None = None
    # PPU MODIFICATION: end


@patch(
    "vllm.models.qwen4_exp.nvidia.model_state",
    "Qwen4ExpModelState._pcp_global_positions",
    reason=_REASON,
    remove_when=_REMOVE_WHEN,
    allow_missing=True,
)
@staticmethod
def _pcp_global_positions(
    local_positions: torch.Tensor,
    global_positions: torch.Tensor,
) -> torch.Tensor:
    if local_positions.ndim == 1:
        return global_positions
    return global_positions.unsqueeze(0).expand(local_positions.shape[0], -1)


def prepare_inputs(
    self,
    input_batch: InputBatch,
    req_states: RequestState,
) -> dict[str, Any]:
    # PPU MODIFICATION: begin — explicit super for bind_body.
    model_inputs = super(Qwen4ExpModelState, self).prepare_inputs(
        input_batch, req_states
    )
    # PPU MODIFICATION: end
    # PPU MODIFICATION: begin — PCP global-batch views (PR #70326).
    pcp = input_batch.pcp
    if pcp is not None:
        global_batch = pcp.global_batch
        local_positions = model_inputs.get("positions", input_batch.positions)
        model_inputs.update(
            pcp_hidden_restore_idx=pcp.hidden_restore_idx,
            pcp_local_gather_idx=pcp.local_gather_idx,
            pcp_global_positions=self._pcp_global_positions(
                local_positions, global_batch.positions
            ),
            pcp_global_input_ids=global_batch.input_ids,
        )
    # PPU MODIFICATION: end
    if not self.uses_ngram_embedding:
        return model_inputs
    # PPU MODIFICATION: begin — PLE n-gram context comes from the global
    # batch under PCP (PR #70326).
    if pcp is not None:
        global_batch = pcp.global_batch
        ngram_context = self._prepare_ngram_context(global_batch, req_states)
        model_inputs.update(
            query_start_loc=global_batch.query_start_loc,
            ngram_context=ngram_context,
        )
        if self.host_staged_modules:
            stage_host_rows(
                self.host_staged_modules,
                global_batch.input_ids,
                global_batch.query_start_loc,
                ngram_context,
            )
        return model_inputs
    # PPU MODIFICATION: end

    num_reqs_padded = input_batch.num_reqs_after_padding
    query_start_loc = self.ple_query_start_loc
    query_start_loc[: num_reqs_padded + 1].copy_(input_batch.query_start_loc)
    # Represent unused capacity as trailing zero-length requests.
    query_start_loc[num_reqs_padded + 1 :].copy_(input_batch.query_start_loc[-1])
    ngram_context = self._prepare_ngram_context(input_batch, req_states)
    if self.host_staged_modules:
        stage_host_rows(
            self.host_staged_modules,
            input_batch.input_ids,
            query_start_loc,
            ngram_context,
        )
    model_inputs.update(
        query_start_loc=query_start_loc,
        ngram_context=ngram_context,
    )
    return model_inputs


patch(
    "vllm.models.qwen4_exp.nvidia.model_state",
    "Qwen4ExpModelState.prepare_inputs",
    reason=_REASON,
    remove_when=_REMOVE_WHEN,
)(bind_body(prepare_inputs, _model_state))


@patch(
    "vllm.models.qwen4_exp.nvidia.model_state",
    "Qwen4ExpModelState.preprocess_state",
    reason=_REASON,
    remove_when=_REMOVE_WHEN,
    allow_missing=True,
)
def preprocess_state(
    self,
    input_batch: InputBatch,
    block_tables: tuple[torch.Tensor, ...],
    kv_cache_config: KVCacheConfig,
    num_computed_tokens: torch.Tensor,
) -> None:
    pcp = input_batch.pcp
    if pcp is not None:
        assert pcp.global_block_tables is not None
        ctx = getattr(self, "_mamba_ctx", None)
        if ctx is not None:
            tables = [pcp.global_block_tables[gid] for gid in ctx.mamba_group_ids]
            ptrs = tuple(table.data_ptr() for table in tables)
            if ptrs != self._pcp_mamba_block_table_ptrs:
                assert all(
                    table.stride(0) == ctx.block_table_stride_req for table in tables
                )
                # State copies retain the persistent per-request tables.
                # GDN indices need the PCP batch's global token order.
                async_tensor_h2d(list(ptrs), out=ctx.aligned_index_block_table_ptrs)
                self._pcp_mamba_block_table_ptrs = ptrs
        input_batch = pcp.global_batch
        block_tables = pcp.global_block_tables
    super(Qwen4ExpModelState, self).preprocess_state(
        input_batch, block_tables, kv_cache_config, num_computed_tokens
    )


@patch(
    "vllm.models.qwen4_exp.nvidia.model_state",
    "Qwen4ExpModelState.prepare_attn",
    reason=_REASON,
    remove_when=_REMOVE_WHEN,
    allow_missing=True,
)
def prepare_attn(
    self,
    input_batch: InputBatch,
    cudagraph_mode: CUDAGraphMode,
    block_tables: tuple[torch.Tensor, ...],
    slot_mappings: torch.Tensor,
    attn_groups: list[list[AttentionGroup]],
    kv_cache_config: KVCacheConfig,
    for_capture: bool = False,
    ubatch_idx: int = 0,
    model_specific_attn_metadata: ModelSpecificAttnMetadata | None = None,
    metadata_builder_idx: int | None = None,
) -> dict[str, Any]:
    pcp = input_batch.pcp
    local_attn_groups = attn_groups
    if pcp is not None:
        # Recurrent layers run once per global request, not per PCP segment.
        local_attn_groups = [
            [
                group
                for group in groups
                if group.backend.get_name() not in {"GDN_ATTN", "PLE_SHORT_CONV_ATTN"}
            ]
            for groups in attn_groups
        ]
    metadata = super(Qwen4ExpModelState, self).prepare_attn(
        input_batch,
        cudagraph_mode,
        block_tables,
        slot_mappings,
        local_attn_groups,
        kv_cache_config,
        for_capture,
        ubatch_idx,
        model_specific_attn_metadata,
        metadata_builder_idx=metadata_builder_idx,
    )
    if pcp is None:
        return metadata
    assert cudagraph_mode == CUDAGraphMode.NONE
    assert pcp.global_block_tables is not None
    assert pcp.global_slot_mappings is not None
    global_metadata = super(Qwen4ExpModelState, self).prepare_attn(
        pcp.global_batch,
        cudagraph_mode,
        pcp.global_block_tables,
        pcp.global_slot_mappings,
        attn_groups,
        kv_cache_config,
        for_capture,
        0,
        model_specific_attn_metadata,
        metadata_builder_idx=1,
    )
    for layer_name, layer_metadata in global_metadata.items():
        if isinstance(
            layer_metadata,
            (GDNAttentionMetadata, PleShortConvAttentionMetadata),
        ):
            metadata[layer_name] = layer_metadata
        else:
            metadata[layer_name + PCP_GLOBAL_METADATA_SUFFIX] = layer_metadata
    return metadata


_model = import_module("vllm.models.qwen4_exp.nvidia.model")

# The borrowed decoder/model bodies resolve these through the upstream
# module namespace, mirroring the PR's added imports.
patch_value(
    "vllm.models.qwen4_exp.nvidia.model",
    "get_pcp_group",
    get_pcp_group,
    reason=_REASON,
    remove_when=_REMOVE_WHEN,
    allow_missing=True,
)
patch_value(
    "vllm.models.qwen4_exp.nvidia.model",
    "_pcp_restore_global",
    pcp_restore_global,
    reason=_REASON,
    remove_when=_REMOVE_WHEN,
    allow_missing=True,
)


def decoder_layer_init(
    self,
    vllm_config: VllmConfig,
    layer_type: str,
    prefix: str = "",
    topk_indices_buffer: torch.Tensor | None = None,
) -> None:
    # PPU MODIFICATION: begin — explicit super for bind_body.
    super(Qwen4ExpDecoderLayer, self).__init__()
    # PPU MODIFICATION: end
    config: Qwen4ExpTextConfig = vllm_config.model_config.hf_text_config
    quant_config = vllm_config.quant_config

    self.config = config
    self.layer_type = layer_type
    # MoE SP also enables HC SP, while HC SP can be enabled independently.
    self.use_hc_sequence_parallel = is_hc_sequence_parallel_enabled(vllm_config)
    self.layer_idx = extract_layer_index(prefix)
    self.use_sequence_parallel = (
        vllm_config.parallel_config.use_sequence_parallel_moe
    )
    # PPU MODIFICATION: begin — PCP sharding policy (PR #70326).
    self.use_pcp = vllm_config.parallel_config.prefill_context_parallel_size > 1
    if self.use_pcp and (
        vllm_config.parallel_config.tensor_parallel_size != 1
        or vllm_config.parallel_config.data_parallel_size != 1
        or vllm_config.parallel_config.decode_context_parallel_size != 1
    ):
        raise ValueError("Qwen4Exp PCP requires TP=1, DP=1 and DCP=1")
    # PPU MODIFICATION: end
    self.ple: Qwen4ExpPLELayer | None = None
    ple_layer_ids = config.ple_layer_ids
    if (self.layer_idx + 1) in ple_layer_ids:
        ple_layer_ids_sorted = sorted(set(ple_layer_ids))
        ple_dense_layer_id_map = {
            abs_id: idx for idx, abs_id in enumerate(ple_layer_ids_sorted)
        }
        ple_dense_layer_id = ple_dense_layer_id_map[self.layer_idx + 1]
        self.ple = Qwen4ExpPLELayer(
            config,
            vllm_config=vllm_config,
            layer_idx=self.layer_idx,
            ple_dense_layer_id=ple_dense_layer_id,
            prefix=f"{prefix}.ple",
            use_sequence_parallel=self.use_hc_sequence_parallel,
        )

    if layer_type == "linear_attention":
        # PPU MODIFICATION: begin — GDN shards over the PCP group and sums
        # partial outputs through the decoder's PCP all-reduce (PR #70326).
        pcp_size = vllm_config.parallel_config.prefill_context_parallel_size
        pcp_group = get_pcp_group() if pcp_size > 1 else None
        self.linear_attn = QwenGatedDeltaNetAttention(
            config,
            vllm_config=vllm_config,
            prefix=f"{prefix}.linear_attn",
            gqa_interleaved_layout=False,
            reduce_results=pcp_group is None and not self.use_hc_sequence_parallel,
            overlap_ba_proj=True,
            tp_rank=pcp_group.rank_in_group if pcp_group is not None else None,
            tp_size=pcp_size if pcp_group is not None else None,
        )
        # PPU MODIFICATION: end
    elif layer_type == "indexed_attention":
        use_qsa = getattr(config, "indexer_n_heads", None) is not None
        if not use_qsa:
            self.self_attn = Qwen3NextAttention(
                config,
                model_config=vllm_config.model_config,
                cache_config=vllm_config.cache_config,
                quant_config=quant_config,
                prefix=f"{prefix}.self_attn",
                reduce_results=not self.use_hc_sequence_parallel,
            )
        else:
            if topk_indices_buffer is None:
                raise ValueError("QSA layers require a shared top-k buffer")
            self.self_attn = Qwen4ExpQSAAttention(
                vllm_config=vllm_config,
                config=config,
                layer_id=self.layer_idx,
                topk_indices_buffer=topk_indices_buffer,
                quant_config=quant_config,
                prefix=f"{prefix}.self_attn",
                reduce_results=not self.use_hc_sequence_parallel,
            )
    else:
        raise ValueError(f"Invalid layer_type {layer_type}")

    self.mlp: Qwen4ExpSparseMoeBlock | Qwen4ExpMegaMoeBlock
    if vllm_config.kernel_config.moe_backend in NATIVE_MEGA_MOE_BACKENDS:
        self.mlp = Qwen4ExpMegaMoeBlock(vllm_config, prefix=f"{prefix}.mlp")
    else:
        self.mlp = Qwen4ExpSparseMoeBlock(
            vllm_config=vllm_config,
            prefix=f"{prefix}.mlp",
            reduce_results=not self.use_hc_sequence_parallel,
        )

    hc_config = HyperConnectionConfig(
        hc_count=config.hc_count,
        hidden_size=config.hidden_size,
        params_dtype=torch.bfloat16,
        hc_lowrank=config.hc_lowrank,
        rms_norm_eps=config.rms_norm_eps,
        hc_per_branch_norm=True,
    )
    self.attn_hyper_connection = GatedResidual(
        hc_config,
        prefix=maybe_prefix(prefix, "attn_hyper_connection"),
    )
    self.mlp_hyper_connection = GatedResidual(
        hc_config,
        prefix=maybe_prefix(prefix, "mlp_hyper_connection"),
    )


patch(
    "vllm.models.qwen4_exp.nvidia.model",
    "Qwen4ExpDecoderLayer.__init__",
    reason=_REASON,
    remove_when=_REMOVE_WHEN,
)(bind_body(decoder_layer_init, _model))


def decoder_layer_forward(
    self,
    hidden_states: torch.Tensor,
    prev_block_output: BlockOutput | None,
    prev_injection: torch.Tensor | None,
    positions: torch.Tensor,
    *,
    input_ids: torch.Tensor | None,
    query_start_loc: torch.Tensor | None,
    ngram_context: torch.Tensor | None,
    # PPU MODIFICATION: begin
    pcp_hidden_restore_idx: torch.Tensor | None = None,
    pcp_local_gather_idx: torch.Tensor | None = None,
    pcp_global_positions: torch.Tensor | None = None,
    # PPU MODIFICATION: end
) -> tuple[torch.Tensor, BlockOutput, torch.Tensor]:
    # PPU MODIFICATION: begin — PCP token mappings (PR #70326).
    use_pcp = pcp_hidden_restore_idx is not None
    if use_pcp and pcp_local_gather_idx is None:
        raise RuntimeError("Qwen4Exp PCP requires a local token mapping")
    # PPU MODIFICATION: end
    if prev_block_output is None:
        assert prev_injection is None
    attn_hc = self.attn_hyper_connection
    if self.ple is not None:
        # PLE adds directly to the multi-stream state, so pending HC state
        # must be materialized before the addition.
        if prev_block_output is not None:
            hidden_states = attn_hc.combine(
                hidden_states, prev_block_output, prev_injection
            )
            prev_block_output = prev_injection = None

        if input_ids is None or query_start_loc is None or ngram_context is None:
            raise RuntimeError("PLE inputs were not prepared")
        # PPU MODIFICATION: begin — PLE embeds the global batch, then keeps
        # this rank's rows (PR #70326).
        ple_hidden_states = hidden_states
        if use_pcp:
            assert pcp_hidden_restore_idx is not None
            ple_hidden_states = _pcp_restore_global(
                hidden_states, pcp_hidden_restore_idx
            )
        hidden_states = self.ple(
            ple_hidden_states,
            input_ids,
            query_start_loc,
            ngram_context,
        )
        if use_pcp:
            assert pcp_local_gather_idx is not None
            hidden_states = hidden_states[pcp_local_gather_idx]
        # PPU MODIFICATION: end

    # Fuse a pending combine with this HC module's mix when possible.
    if prev_block_output is not None:
        hidden_states, block_input, injection = attn_hc.combine_and_mix(
            hidden_states, prev_block_output, prev_injection
        )
    else:
        hidden_states, block_input, injection = attn_hc.mix(hidden_states)

    if self.use_hc_sequence_parallel:
        # Positions retain the full token axis for both text and MRoPE inputs.
        block_input = sp_all_gather(block_input)[: positions.shape[-1]]
    if self.layer_type == "linear_attention":
        # PPU MODIFICATION: begin — GDN rolls the global sequence on
        # PCP-sharded heads; reduce partials and keep local rows
        # (PR #70326).
        if use_pcp:
            assert pcp_hidden_restore_idx is not None
            block_input = _pcp_restore_global(block_input, pcp_hidden_restore_idx)
        attn_out = self.linear_attn(hidden_states=block_input)
        if self.use_pcp:
            attn_out = get_pcp_group().all_reduce(attn_out)
        if use_pcp:
            assert pcp_local_gather_idx is not None
            attn_out = attn_out[pcp_local_gather_idx]
        # PPU MODIFICATION: end
    elif self.layer_type == "indexed_attention":
        # PPU MODIFICATION: begin — QSA writes the gathered global K/V at
        # global slots and attends with local Q rows (PR #70326). The
        # kwargs are only passed under PCP: the QSA owner accepts them
        # starting with the qwen4_exp_pcp_qsa patch.
        qsa_pcp_kwargs = (
            {
                "pcp_hidden_restore_idx": pcp_hidden_restore_idx,
                "pcp_global_positions": pcp_global_positions,
            }
            if use_pcp
            else {}
        )
        attn_out = self.self_attn(
            hidden_states=block_input,
            positions=positions,
            **qsa_pcp_kwargs,
        )
        # PPU MODIFICATION: end
    else:
        raise ValueError("Invalid layer_type")

    mlp_hc = self.mlp_hyper_connection
    if self.use_hc_sequence_parallel:
        attn_out = sp_reduce_scatter(attn_out)
    hidden_states, block_input, injection = mlp_hc.combine_and_mix(
        hidden_states, attn_out, injection
    )
    if self.use_sequence_parallel:
        # MoE consumes local tokens and returns complete local outputs.
        mlp_out = self.mlp(block_input, already_sequence_parallel=True)
    else:
        if self.use_hc_sequence_parallel:
            block_input = sp_all_gather(block_input)[: positions.shape[-1]]
        mlp_out = self.mlp(block_input)
        if self.use_hc_sequence_parallel:
            assert isinstance(self.mlp, Qwen4ExpSparseMoeBlock)
            reduce_output = self.mlp.experts.moe_config.skip_final_all_reduce
            # Only sum partial outputs. Reduced outputs already include all ranks.
            mlp_out = (
                sp_reduce_scatter(mlp_out) if reduce_output else sp_shard(mlp_out)
            )
    return hidden_states, mlp_out, injection


patch(
    "vllm.models.qwen4_exp.nvidia.model",
    "Qwen4ExpDecoderLayer.forward",
    reason=_REASON,
    remove_when=_REMOVE_WHEN,
)(bind_body(decoder_layer_forward, _model))


def model_forward(
    self,
    input_ids: torch.Tensor | None,
    positions: torch.Tensor,
    intermediate_tensors: IntermediateTensors | None = None,
    inputs_embeds: torch.Tensor | None = None,
    query_start_loc: torch.Tensor | None = None,
    ngram_context: torch.Tensor | None = None,
    deepstack_input_embeds: IntermediateTensors | None = None,
    # PPU MODIFICATION: begin
    pcp_hidden_restore_idx: torch.Tensor | None = None,
    pcp_local_gather_idx: torch.Tensor | None = None,
    pcp_global_positions: torch.Tensor | None = None,
    pcp_global_input_ids: torch.Tensor | None = None,
    # PPU MODIFICATION: end
) -> torch.Tensor | IntermediateTensors:
    if get_pp_group().is_first_rank:
        if inputs_embeds is not None:
            hidden_states = inputs_embeds
        else:
            if input_ids is None:
                raise ValueError("input_ids or inputs_embeds is required")
            hidden_states = self.embed_input_ids(input_ids)
        if self.use_hc_sequence_parallel:
            if (
                self.use_sequence_parallel
                and envs.VLLM_MOE_SKIP_PADDING
                and is_forward_context_available()
            ):
                forward_context = get_forward_context()
                forward_context.is_padding = sp_padding_mask(
                    forward_context.is_padding, hidden_states
                )
            hidden_states = sp_shard(hidden_states)
        # Expand only the local token rows when SP is enabled. cat hits a
        # vectorized copy path; repeat lowers to a slow broadcast copy.
        hidden_states = torch.cat([hidden_states] * self.config.hc_count, dim=-1)
    else:
        if intermediate_tensors is None:
            raise ValueError("pipeline stage requires intermediate tensors")
        hidden_states = intermediate_tensors["hidden_states"]

    full_num_tokens = positions.shape[-1]
    block_output = None
    injection = None
    last_layer = None
    # PPU MODIFICATION: begin — PLE prefetch and embedding use the global
    # token ids under PCP (PR #70326).
    ple_input_ids = (
        pcp_global_input_ids if pcp_global_input_ids is not None else input_ids
    )
    # PPU MODIFICATION: end
    if self.start_layer < self.end_layer:
        self._start_layer_ple_prefetch(
            self.layers[self.start_layer],
            # PPU MODIFICATION: begin
            ple_input_ids,
            # PPU MODIFICATION: end
            query_start_loc,
            ngram_context,
        )
    for layer_idx, layer in islice(
        enumerate(self.layers), self.start_layer, self.end_layer
    ):
        last_layer = layer
        if layer_idx + 1 < self.end_layer:
            self._start_layer_ple_prefetch(
                self.layers[layer_idx + 1],
                # PPU MODIFICATION: begin
                ple_input_ids,
                # PPU MODIFICATION: end
                query_start_loc,
                ngram_context,
            )
        hidden_states, block_output, injection = layer(
            hidden_states=hidden_states,
            prev_block_output=block_output,
            prev_injection=injection,
            positions=positions,
            # PPU MODIFICATION: begin
            input_ids=ple_input_ids,
            # PPU MODIFICATION: end
            query_start_loc=query_start_loc,
            ngram_context=ngram_context,
            # PPU MODIFICATION: begin
            pcp_hidden_restore_idx=pcp_hidden_restore_idx,
            pcp_local_gather_idx=pcp_local_gather_idx,
            pcp_global_positions=pcp_global_positions,
            # PPU MODIFICATION: end
        )
        if deepstack_input_embeds is not None and layer_idx < len(
            deepstack_input_embeds
        ):
            deepstack_embed = deepstack_input_embeds[
                f"deepstack_input_embeds_{layer_idx}"
            ]
            if self.use_hc_sequence_parallel:
                deepstack_embed = sp_shard(deepstack_embed)
            deepstack_embed = (
                deepstack_embed.unsqueeze(-2)
                .expand(
                    *deepstack_embed.shape[:-1],
                    self.config.hc_count,
                    self.config.hidden_size,
                )
                .flatten(-2)
            )
            # Deepstack is an external addition to the materialized
            # multi-stream state and therefore terminates delayed combine.
            hidden_states = layer.mlp_hyper_connection.combine(
                hidden_states, block_output, injection
            )
            block_output = None
            injection = None
            hidden_states = hidden_states + deepstack_embed

    if not get_pp_group().is_last_rank:
        # PP transports one tensor, not the delayed HC tuple. Materialize
        # with the HC module that produced the pending injection.
        if last_layer is not None and block_output is not None:
            hidden_states = last_layer.mlp_hyper_connection.combine(
                hidden_states, block_output, injection
            )
        return IntermediateTensors({"hidden_states": hidden_states})

    # The final mixer consumes the last pending combine and returns both
    # the sampled single stream and the materialized multi-stream state.
    final_mixer = self.hyper_connection_mixer
    assert final_mixer is not None
    multi_hidden, sample_hidden_states, _ = final_mixer.combine_and_mix(
        hidden_states, block_output, injection
    )
    if self.use_hc_sequence_parallel:
        if self._mtp_hidden_buffer is not None:
            # Gather LM-head and MTP states together when both are needed.
            hidden_size = self.config.hidden_size
            packed_hidden_states = torch.cat(
                [sample_hidden_states, multi_hidden], dim=-1
            )
            packed_hidden_states = sp_all_gather(packed_hidden_states)[
                :full_num_tokens
            ]
            sample_hidden_states, multi_hidden = packed_hidden_states.split(
                [hidden_size, self.config.hc_count * hidden_size], dim=-1
            )
            sample_hidden_states = sample_hidden_states.contiguous()
        else:
            sample_hidden_states = sp_all_gather(sample_hidden_states)[
                :full_num_tokens
            ]
    if self._mtp_hidden_buffer is not None:
        # Capture the pre-final-mixer multi-stream hidden state
        # [T, hc_count*H] for the MTP drafter (zero extra compute:
        # this tensor is needed by the final mixer regardless).
        num_tokens = multi_hidden.shape[0]
        self._mtp_hidden_buffer[:num_tokens].copy_(multi_hidden)
    return sample_hidden_states


patch(
    "vllm.models.qwen4_exp.nvidia.model",
    "Qwen4ExpModel.forward",
    reason=_REASON,
    remove_when=_REMOVE_WHEN,
)(bind_body(model_forward, _model))


def get_gdn_mamba_state_shape_from_config(
    cls, vllm_config: VllmConfig
) -> MambaStateShapes:
    parallel_config = vllm_config.parallel_config
    hf_config = vllm_config.model_config.hf_text_config
    # PPU MODIFICATION: begin — GDN heads shard over max(TP, PCP)
    # (PR #70326).
    tp_size = max(
        parallel_config.tensor_parallel_size,
        parallel_config.prefill_context_parallel_size,
    )
    # PPU MODIFICATION: end
    num_spec = (
        vllm_config.speculative_config.num_speculative_tokens
        if vllm_config.speculative_config
        else 0
    )
    cache_config = vllm_config.cache_config
    return MambaStateShapeCalculator.gated_delta_net_state_shape(
        tp_size,
        hf_config.linear_num_key_heads,
        hf_config.linear_num_value_heads,
        hf_config.linear_key_head_dim,
        hf_config.linear_value_head_dim,
        hf_config.linear_conv_kernel_dim,
        num_spec,
        cache_config.replayssm_buffer_len if cache_config.use_replayssm else None,
    )


patch(
    "vllm.models.qwen4_exp.nvidia.model",
    "Qwen4ExpForCausalLM.get_gdn_mamba_state_shape_from_config",
    reason=_REASON,
    remove_when=_REMOVE_WHEN,
)(classmethod(bind_body(get_gdn_mamba_state_shape_from_config, _model)))


def conditional_generation_forward(
    self,
    input_ids: torch.Tensor | None,
    positions: torch.Tensor,
    intermediate_tensors: IntermediateTensors | None = None,
    inputs_embeds: torch.Tensor | None = None,
    **kwargs: object,
) -> torch.Tensor | IntermediateTensors:
    if intermediate_tensors is not None:
        inputs_embeds = None
    if inputs_embeds is not None and get_pp_group().is_first_rank:
        deepstack_input_embeds = self._get_deepstack_input_embeds(
            inputs_embeds.size(0)
        )
    else:
        deepstack_input_embeds = None

    hidden_states = self.language_model.model(
        input_ids=input_ids,
        positions=positions,
        intermediate_tensors=intermediate_tensors,
        inputs_embeds=inputs_embeds,
        query_start_loc=kwargs.get("query_start_loc"),
        ngram_context=kwargs.get("ngram_context"),
        deepstack_input_embeds=deepstack_input_embeds,
        # PPU MODIFICATION: begin — forward the PCP views (PR #70326).
        pcp_hidden_restore_idx=kwargs.get("pcp_hidden_restore_idx"),
        pcp_local_gather_idx=kwargs.get("pcp_local_gather_idx"),
        pcp_global_positions=kwargs.get("pcp_global_positions"),
        pcp_global_input_ids=kwargs.get("pcp_global_input_ids"),
        # PPU MODIFICATION: end
    )
    if inputs_embeds is not None and get_pp_group().is_first_rank:
        self._clear_deepstack_input_embeds(inputs_embeds.size(0))
    return hidden_states


patch(
    "vllm.models.qwen4_exp.nvidia.model",
    "Qwen4ExpForConditionalGeneration.forward",
    reason=_REASON,
    remove_when=_REMOVE_WHEN,
)(bind_body(conditional_generation_forward, _model))