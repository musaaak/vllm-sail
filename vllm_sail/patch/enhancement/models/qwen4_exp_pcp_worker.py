# ruff: noqa: F821
# Copied bodies resolve globals in their upstream module through bind_body.
# SPDX-License-Identifier: Apache-2.0
"""Qwen4Exp PCP worker infrastructure: manager selection and dual builders.

Ports the worker-side hunks of upstream PR #70326: the Qwen4Exp PCP manager
subclass is selected through ``GPUModelRunner.pcp_manager_cls``, dummy runs
profile the rank-local token share, replicated GDN/PLE backends are exempt
from the per-backend PCP check, and attention metadata can be built from a
second (global-batch) builder via ``metadata_builder_idx``.
"""

from __future__ import annotations

import sys
from importlib import import_module

from vllm_sail.models.qwen4_exp.pcp_manager import Qwen4ExpPCPManager
from vllm_sail.models.qwen4_exp.pcp_policy import QWEN4_EXP_PCP_ARCHITECTURES
from vllm_sail.patch.bodies import bind_body
from vllm_sail.patch.utils import patch

_REASON = (
    "Qwen4Exp PCP partitions prefill rows across ranks while GDN/PLE run "
    "on the global batch; the worker needs the Qwen4Exp manager, a "
    "rank-local dummy-run budget and a second metadata builder."
)
_REMOVE_WHEN = (
    "upstream PR #70326 (Qwen4Exp prefill context parallelism) lands in "
    "the verified vLLM pin."
)

_model_runner = import_module("vllm.v1.worker.gpu.model_runner")
_upstream_pcp_manager_cls = _model_runner.GPUModelRunner.pcp_manager_cls
_upstream_dummy_run = _model_runner.GPUModelRunner._dummy_run


@patch(
    "vllm.v1.worker.gpu.model_runner",
    "GPUModelRunner.pcp_manager_cls",
    reason=_REASON,
    remove_when=_REMOVE_WHEN,
)
@property
def pcp_manager_cls(self):
    if self.vllm_config.model_config.architecture in QWEN4_EXP_PCP_ARCHITECTURES:
        return Qwen4ExpPCPManager
    return _upstream_pcp_manager_cls.fget(self)


@patch(
    "vllm.v1.worker.gpu.model_runner",
    "GPUModelRunner._dummy_run",
    reason=_REASON,
    remove_when=_REMOVE_WHEN,
)
def _dummy_run(self, num_tokens, *args, uniform_decode=False, **kwargs):
    if isinstance(self.pcp_manager, Qwen4ExpPCPManager) and not uniform_decode:
        num_tokens = self.pcp_manager.get_num_tokens_for_dummy_run(
            num_tokens, self.max_num_reqs
        )
    return _upstream_dummy_run(
        self, num_tokens, *args, uniform_decode=uniform_decode, **kwargs
    )


_worker_utils = import_module("vllm.v1.worker.utils")
_upstream_create_metadata_builders = (
    _worker_utils.AttentionGroup.create_metadata_builders
)


@patch(
    "vllm.v1.worker.utils",
    "AttentionGroup.create_metadata_builders",
    reason=_REASON,
    remove_when=_REMOVE_WHEN,
)
def create_metadata_builders(
    self,
    vllm_config,
    device,
    kernel_block_size=None,
    num_metadata_builders=1,
    kv_cache_group=None,
):
    # Builder 0 serves the rank-local batch, builder 1 the global batch that
    # QSA cache writes and GDN/PLE metadata are built from.
    if (
        vllm_config.parallel_config.prefill_context_parallel_size > 1
        and vllm_config.model_config.architecture in QWEN4_EXP_PCP_ARCHITECTURES
    ):
        num_metadata_builders = max(num_metadata_builders, 2)
    return _upstream_create_metadata_builders(
        self,
        vllm_config,
        device,
        kernel_block_size=kernel_block_size,
        num_metadata_builders=num_metadata_builders,
        kv_cache_group=kv_cache_group,
    )


_cp_utils = import_module("vllm.v1.worker.cp_utils")
_upstream_check_attention_cp_compatibility = _cp_utils.check_attention_cp_compatibility


def check_attention_cp_compatibility(
    vllm_config: VllmConfig,
    target_layer_names: set[str] | None = None,
) -> None:
    pcp_size = vllm_config.parallel_config.prefill_context_parallel_size
    dcp_size = vllm_config.parallel_config.decode_context_parallel_size
    interleave_size = vllm_config.parallel_config.cp_kv_cache_interleave_size
    if pcp_size * dcp_size > 1:
        compilation_config = getattr(vllm_config, "compilation_config", None)
        cudagraph_mode = getattr(
            compilation_config, "cudagraph_mode", CUDAGraphMode.NONE
        )
        layer_type = cast(type[Any], AttentionLayerBase)
        layers = get_layers_from_vllm_config(vllm_config, layer_type)
        for layer_name, layer in layers.items():
            check_pcp = target_layer_names is None or layer_name in target_layer_names
            get_attn_backend = getattr(layer, "get_attn_backend", None)
            if pcp_size > 1 and check_pcp and get_attn_backend is not None:
                backend = get_attn_backend()
                # PPU MODIFICATION: begin
                qwen4_exp_replicated_backend = (
                    dcp_size == 1
                    and vllm_config.model_config.architecture
                    in (
                        "Qwen4ExpForCausalLM",
                        "Qwen4ExpForConditionalGeneration",
                    )
                    and backend.get_name() in {"GDN_ATTN", "PLE_SHORT_CONV_ATTN"}
                )
                assert backend.supports_pcp() or qwen4_exp_replicated_backend, (
                    "PCP requires attention backend support, "
                    f"but {backend.get_name()} does not support PCP."
                )
                # PPU MODIFICATION: end
                if (
                    dcp_size == 1
                    and cudagraph_mode not in (None, CUDAGraphMode.NONE)
                    and backend.is_mla()
                    and backend.is_sparse()
                    and not getattr(layer, "supports_sparse_pcp_cudagraph", False)
                ):
                    raise NotImplementedError(
                        "Sparse MLA PCP does not yet support CUDA graphs for "
                        f"{type(layer).__name__} ({layer_name}). "
                        "Set -cc.cudagraph_mode=NONE."
                    )
            layer_impl = getattr(layer, "impl", None)
            if layer_impl is None:
                continue
            if not check_pcp and layer_impl.dcp_world_size == 1:
                continue
            if vllm_config.speculative_config is not None and interleave_size > 1:
                assert layer_impl.supports_mtp_with_cp_non_trivial_interleave_size, (
                    "MTP with cp_kv_cache_interleave_size > 1 is not "
                    f"supported in {layer_impl.__class__.__name__}."
                )
            if dcp_size > 1:
                assert layer_impl.need_to_return_lse_for_decode, (
                    "Decode Context Parallelism (DCP) requires attention "
                    "implementations to return the softmax LSE during decode, "
                    f"but {layer_impl.__class__.__name__} does not. "
                    "Try a different backend by setting "
                    "--attention-backend or disable DCP."
                )


check_attention_cp_compatibility = patch(
    "vllm.v1.worker.cp_utils",
    "check_attention_cp_compatibility",
    reason=_REASON,
    remove_when=_REMOVE_WHEN,
)(bind_body(check_attention_cp_compatibility, _cp_utils))

# model_runner from-imports this name (gpu/model_runner.py:104) and is
# its sole caller; hand it the patched body too, mirroring the build_attn_metadata
# consumer rebind below, or the GDN/PLE exemption never reaches the call site.
if (
    getattr(_model_runner, "check_attention_cp_compatibility", None)
    is _upstream_check_attention_cp_compatibility
):
    patch(
        "vllm.v1.worker.gpu.model_runner",
        "check_attention_cp_compatibility",
        reason=_REASON,
        remove_when=_REMOVE_WHEN,
    )(check_attention_cp_compatibility)

_attn_utils = import_module("vllm.v1.worker.gpu.attn_utils")
_upstream_build_attn_metadata = _attn_utils.build_attn_metadata


def build_attn_metadata(
    attn_groups: list[list[AttentionGroup]],
    num_reqs: int,
    num_tokens: int,
    query_start_loc_gpu: torch.Tensor,
    query_start_loc_cpu: torch.Tensor,
    max_query_len: int,
    seq_lens: torch.Tensor,
    max_seq_len: int,
    block_tables: Sequence[torch.Tensor],
    slot_mappings: torch.Tensor,
    kv_cache_config: KVCacheConfig,
    seq_lens_cpu_upper_bound: torch.Tensor | None = None,
    dcp_local_seq_lens: torch.Tensor | None = None,
    dcp_local_seq_lens_cpu_upper_bound: torch.Tensor | None = None,
    positions: torch.Tensor | None = None,
    is_prefilling: torch.Tensor | None = None,
    mm_req_doc_ranges: dict[int, list[tuple[int, int]]] | None = None,
    model_specific_attn_metadata: ModelSpecificAttnMetadata | None = None,
    for_cudagraph_capture: bool = False,
    causal: bool | torch.Tensor | Mapping[int, bool] = True,
    rswa_prefix_lens: torch.Tensor | None = None,
    ubatch_idx: int = 0,
    fast_prefill: FastPrefillBatchMetadata | None = None,
    req_idx: np.ndarray | None = None,
    # PPU MODIFICATION: begin
    metadata_builder_idx: int | None = None,
    # PPU MODIFICATION: end
) -> dict[str, Any]:
    seq_lens = seq_lens[:num_reqs]
    if rswa_prefix_lens is not None and rswa_prefix_lens.shape[0] < num_reqs:
        # FULL graphs include inactive padded requests. Their prompt lengths
        # must be zero, just like the padded sequence lengths and slot mapping.
        rswa_prefix_lens = torch.nn.functional.pad(
            rswa_prefix_lens, (0, num_reqs - rswa_prefix_lens.shape[0])
        )
    if dcp_local_seq_lens is not None:
        dcp_local_seq_lens = dcp_local_seq_lens[:num_reqs]
    if dcp_local_seq_lens_cpu_upper_bound is not None:
        dcp_local_seq_lens_cpu_upper_bound = dcp_local_seq_lens_cpu_upper_bound[
            :num_reqs
        ]
    if seq_lens_cpu_upper_bound is not None:
        seq_lens_cpu_upper_bound = seq_lens_cpu_upper_bound[:num_reqs]

    attn_metadata: dict[str, Any] = {}
    token_to_req_indices: torch.Tensor | None = None
    # Mamba groups with the same spec and builder differ only in their state
    # indices (when no detached prefill checkpoints are attached), so later
    # groups re-gather those from the first group's metadata. Also at capture,
    # so FULL graphs share the batch-level buffers.
    cached_metadata: dict[tuple[KVCacheSpec, type], Any] = {}
    num_kv_cache_groups = len(kv_cache_config.kv_cache_groups)
    for i in range(num_kv_cache_groups):
        groups = groups_with_metadata_builders(attn_groups[i])
        if not groups:
            continue
        block_table = block_tables[i]
        slot_mapping = slot_mappings[i]
        # Per-group causal for hybrid drafters (mixed SWA/full attention).
        group_causal = (
            causal if isinstance(causal, (bool, torch.Tensor)) else causal.get(i, True)
        )

        common_attn_metadata_extra_kwargs = (
            model_specific_attn_metadata.get_extra_common_attn_kwargs(i, num_reqs)
            if model_specific_attn_metadata is not None
            else {}
        )
        # Model-specific metadata (e.g. Mamba hybrid) may supply its own
        # padding-aware is_prefilling, which takes precedence over the default.
        group_is_prefilling = common_attn_metadata_extra_kwargs.pop(
            "is_prefilling", is_prefilling
        )
        if fast_prefill is not None:
            common_attn_metadata_extra_kwargs.update(
                logits_indices_padded=fast_prefill.logits_indices_padded,
                num_logits_indices=fast_prefill.num_logits_indices,
                max_logits_per_req=fast_prefill.max_logits_per_req,
            )
        common_attn_metadata = CommonAttentionMetadata(
            query_start_loc=query_start_loc_gpu,
            query_start_loc_cpu=query_start_loc_cpu,
            seq_lens=seq_lens,
            seq_lens_cpu_upper_bound=seq_lens_cpu_upper_bound,
            max_seq_len=max_seq_len,
            num_reqs=num_reqs,
            num_actual_tokens=num_tokens,
            max_query_len=max_query_len,
            block_table_tensor=block_table,
            slot_mapping=slot_mapping,
            causal=group_causal,
            dcp_local_seq_lens=dcp_local_seq_lens,
            dcp_local_seq_lens_cpu_upper_bound=dcp_local_seq_lens_cpu_upper_bound,
            positions=positions,
            is_prefilling=group_is_prefilling,
            mm_req_doc_ranges=mm_req_doc_ranges,
            rswa_prefix_lens=rswa_prefix_lens,
            req_idx=req_idx,
            _token_to_req_indices_cache=token_to_req_indices,
            **common_attn_metadata_extra_kwargs,
        )

        for attn_group in groups:
            # PPU MODIFICATION: begin
            builder_idx = (
                ubatch_idx if metadata_builder_idx is None else metadata_builder_idx
            )
            attn_metadata_builder = attn_group.get_metadata_builder(builder_idx)
            # PPU MODIFICATION: end
            reuse_key = None
            if (
                attn_metadata_builder.supports_update_block_table
                and isinstance(attn_group.kv_cache_spec, MambaSpec)
                and common_attn_metadata.mamba_prefill_checkpoints is None
            ):
                reuse_key = (attn_group.kv_cache_spec, type(attn_metadata_builder))
            if reuse_key in cached_metadata:
                metadata = attn_metadata_builder.update_block_table(
                    cached_metadata[reuse_key], block_table, slot_mapping
                )
            elif for_cudagraph_capture:
                metadata = attn_group.build_metadata_for_cudagraph_capture(
                    # PPU MODIFICATION: begin
                    common_attn_metadata,
                    builder_idx,
                    # PPU MODIFICATION: end
                )
            else:
                attn_metadata_extra_kwargs = (
                    model_specific_attn_metadata.get_extra_attn_kwargs(
                        attn_metadata_builder,
                        num_reqs,
                    )
                    if model_specific_attn_metadata is not None
                    else {}
                )
                metadata = attn_group.build_metadata(
                    # PPU MODIFICATION: begin
                    common_attn_metadata,
                    builder_idx,
                    # PPU MODIFICATION: end
                    **attn_metadata_extra_kwargs,
                )
            if reuse_key is not None and reuse_key not in cached_metadata:
                cached_metadata[reuse_key] = metadata
            for layer_name in attn_group.layer_names:
                attn_metadata[layer_name] = metadata
        token_to_req_indices = common_attn_metadata._token_to_req_indices_cache
    return attn_metadata


build_attn_metadata = patch(
    "vllm.v1.worker.gpu.attn_utils",
    "build_attn_metadata",
    reason=_REASON,
    remove_when=_REMOVE_WHEN,
)(bind_body(build_attn_metadata, _attn_utils))

# Consumers that imported build_attn_metadata by name keep the original
# reference; hand them the patched body too (the added kwarg is optional).
for _consumer in (
    "vllm.v1.worker.gpu.model_states.default",
    "vllm.v1.worker.gpu.model_states.encoder_decoder",
    "vllm.v1.worker.gpu.model_states.mamba_hybrid",
    "vllm.v1.worker.gpu.spec_decode.dflash.cudagraph",
    "vllm.v1.worker.gpu.spec_decode.speculator",
):
    _module = sys.modules.get(_consumer)
    if (
        _module is not None
        and getattr(_module, "build_attn_metadata", None)
        is _upstream_build_attn_metadata
    ):
        patch(
            _consumer, "build_attn_metadata", reason=_REASON, remove_when=_REMOVE_WHEN
        )(build_attn_metadata)

_mamba_hybrid = import_module("vllm.v1.worker.gpu.model_states.mamba_hybrid")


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
    # PPU MODIFICATION: begin
    metadata_builder_idx: int | None = None,
    # PPU MODIFICATION: end
) -> dict[str, Any]:
    assert ubatch_idx == 0, "DBO is not supported"
    assert model_specific_attn_metadata is None
    if cudagraph_mode == CUDAGraphMode.FULL:
        num_reqs = input_batch.num_reqs_after_padding
        num_tokens = input_batch.num_tokens_after_padding
    else:
        num_reqs = input_batch.num_reqs
        num_tokens = input_batch.num_tokens
    query_start_loc_cpu = torch.from_numpy(input_batch.query_start_loc_np)
    # Prefer the promised bound: a capture dummy's measured max is its even
    # split, not the length the graph must replay.
    max_query_len = input_batch.max_query_len
    if max_query_len is None:
        max_query_len = input_batch.num_scheduled_tokens.max().item()
    seq_lens_cpu_upper_bound = input_batch.seq_lens_cpu_upper_bound
    if for_capture:
        # Capture with worst-case max_seq_len so the graph is valid at any replay.
        max_seq_len = self.max_model_len
    else:
        max_seq_len = seq_lens_cpu_upper_bound[:num_reqs].max().item()

    is_prefilling_np = input_batch.is_prefilling_np
    if input_batch.prefill_runs_as_decode_np is not None:
        # A prompt tail the scheduler padded with placeholder drafts must run
        # as a spec-decode row: the prefill kernels can't roll them back.
        is_prefilling_np = is_prefilling_np & ~input_batch.prefill_runs_as_decode_np
    is_prefilling = torch.zeros(num_reqs, dtype=torch.bool, device="cpu")
    is_prefilling[: input_batch.num_reqs] = torch.from_numpy(is_prefilling_np)
    # During CUDAGraph capture, num_decode_draft_tokens_cpu and num_accepted_tokens
    # are created by attn_metadata_builder.build_for_cudagraph_capture, so we only
    # compute them during actual (non-capture) forward execution.
    num_accepted_tokens = None
    num_decode_draft_tokens_cpu = None
    if not for_capture and self.num_speculative_tokens > 0:
        accepted_batch = self._mamba_num_accepted_tokens_batch
        if accepted_batch is None:
            num_accepted_tokens = self.num_accepted_tokens_gpu.new_ones(num_reqs)
        else:
            num_accepted_tokens = accepted_batch[:num_reqs]
            num_accepted_tokens[input_batch.num_reqs :].fill_(1)
        num_accepted_tokens[: input_batch.num_reqs] = self.num_accepted_tokens_gpu[
            input_batch.idx_mapping
        ]

        # GDN uses >= 0 to select spec-decode rows, so non-decode rows
        # need the -1 sentinel. Decode rows without drafts stay spec rows:
        # only that path applies the previous step's accepted offset.
        num_decode_draft_tokens_np = np.full(num_reqs, -1, dtype=np.int32)
        num_draft_tokens_per_req = input_batch.num_draft_tokens_per_req
        if num_draft_tokens_per_req is None:
            num_draft_tokens_per_req = np.zeros(input_batch.num_reqs, np.int32)
        # Test request state, not num_scheduled_tokens == draft_count+1:
        # adaptive rewrites num_scheduled_tokens to an even split, so that
        # equality rarely holds and would demote every verify row to decode.
        is_decode = (
            ~is_prefilling_np
            & (input_batch.num_scheduled_tokens > 0)
            & (input_batch.num_scheduled_tokens <= self.num_speculative_tokens + 1)
        )
        num_decode_draft_tokens_np[: input_batch.num_reqs] = np.where(
            is_decode, num_draft_tokens_per_req, -1
        )
        num_decode_draft_tokens_cpu = torch.from_numpy(num_decode_draft_tokens_np)

    if self.prefix_caching:
        ctx = self._mamba_ctx
        assert ctx is not None
        aligned_index_builders = []
        for group_idx, group_id in enumerate(ctx.mamba_group_ids):
            for group in attn_groups[group_id]:
                # PPU MODIFICATION: begin
                builder_idx = (
                    ubatch_idx if metadata_builder_idx is None else metadata_builder_idx
                )
                builder = group.get_metadata_builder(builder_idx)
                # PPU MODIFICATION: end
                if hasattr(builder, "mamba_aligned_state_indices"):
                    aligned_index_builders.append((group_idx, builder))
        if aligned_index_builders:
            all_group_indices = ctx.compute_aligned_state_indices(
                input_batch.seq_lens, num_reqs
            )
            assert ctx.aligned_state_indices is not None
            for group_idx, builder in aligned_index_builders:
                aligned = all_group_indices[group_idx]
                builder.mamba_aligned_state_indices = aligned
                if isinstance(builder, Mamba2AttentionMetadataBuilder):
                    graph_size = builder.decode_cudagraph_max_bs
                    accepted = self._mamba_num_accepted_tokens_batch
                    builder.bind_mrv2_graph_inputs(
                        ctx.aligned_state_indices[group_idx, :graph_size],
                        None if accepted is None else accepted[:graph_size],
                    )

    mamba_attn_metadata = MambaHybridAttnMetadata(
        is_prefilling=is_prefilling,
        num_accepted_tokens=num_accepted_tokens,
        num_decode_draft_tokens_cpu=num_decode_draft_tokens_cpu,
        mamba_prefill_checkpoints=input_batch.mamba_prefill_checkpoints,
    )
    attn_metadata = build_attn_metadata(
        attn_groups=attn_groups,
        num_reqs=num_reqs,
        num_tokens=num_tokens,
        query_start_loc_gpu=input_batch.query_start_loc,
        query_start_loc_cpu=query_start_loc_cpu,
        max_query_len=max_query_len,
        seq_lens=input_batch.seq_lens,
        max_seq_len=max_seq_len,
        block_tables=block_tables,
        slot_mappings=slot_mappings,
        kv_cache_config=kv_cache_config,
        seq_lens_cpu_upper_bound=seq_lens_cpu_upper_bound,
        dcp_local_seq_lens=input_batch.dcp_local_seq_lens,
        positions=input_batch.positions,
        model_specific_attn_metadata=mamba_attn_metadata,
        for_cudagraph_capture=for_capture,
        rswa_prefix_lens=input_batch.prompt_lens,
        # PPU MODIFICATION: begin
        metadata_builder_idx=metadata_builder_idx,
        # PPU MODIFICATION: end
    )
    if self._use_replayssm_trackers:
        self._replayssm_query_start_loc = None
        mamba_metadata = next(
            (
                metadata
                for metadata in attn_metadata.values()
                if isinstance(metadata, Mamba2AttentionMetadata)
            ),
            None,
        )
        # Autotune dummy runs and draft capture can omit Mamba metadata.
        if mamba_metadata is not None:
            self._replayssm_query_start_loc = input_batch.query_start_loc
            replayssm_prefilling = (
                torch.arange(num_reqs, device="cpu") >= mamba_metadata.num_decodes
            )
            async_tensor_h2d(
                replayssm_prefilling, out=self._is_prefilling_gpu[:num_reqs]
            )
    if self.recoverssm is not None:
        self.recoverssm.record_step(attn_metadata, attn_groups, for_capture=for_capture)
    return attn_metadata


prepare_attn = patch(
    "vllm.v1.worker.gpu.model_states.mamba_hybrid",
    "MambaHybridModelState.prepare_attn",
    reason=_REASON,
    remove_when=_REMOVE_WHEN,
)(bind_body(prepare_attn, _mamba_hybrid))
