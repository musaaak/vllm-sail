# ruff: noqa: F821
# Copied bodies resolve globals in their upstream module through bind_body.
# SPDX-License-Identifier: Apache-2.0
"""GDN/linear PCP sharding overrides (upstream PR #70326).

Qwen4Exp PCP shards the GDN weights and recurrent heads over the PCP group
instead of TP: the decoder layer constructs ``QwenGatedDeltaNetAttention``
with ``tp_rank=pcp_rank, tp_size=pcp_world``. These patches thread the
override through the GDN base constructor, the conv/qkvz/ba/out projections
and the merged/row parallel linear constructors. The pin's ``LinearBase``
and ``ColumnParallelLinear`` already accept ``tp_rank``/``tp_size``, and
``StackedColumnParallelLinear`` passes ``**kwargs`` through, so only the
merged and row constructors need the override.

Must install between ``gdn`` and ``gdn_decode``: ``gdn_decode`` captures
``QwenGatedDeltaNetAttention.__init__`` at module level and forwards
``*args/**kwargs``, so it has to capture the PCP-aware constructor.
"""

from __future__ import annotations

from importlib import import_module

import torch

from vllm_sail.patch.bodies import bind_body
from vllm_sail.patch.utils import patch

_REASON = (
    "Qwen4Exp PCP shards GDN weights and recurrent heads over the PCP group "
    "(tp_rank=pcp_rank, tp_size=pcp_world); the GDN and linear constructors "
    "must accept the override instead of the TP group."
)
_REMOVE_WHEN = (
    "upstream PR #70326 (Qwen4Exp prefill context parallelism) lands in "
    "the verified vLLM pin."
)

_gdn_base = import_module("vllm.model_executor.layers.mamba.gdn.base")
_upstream_gdn_base_init = _gdn_base.GatedDeltaNetAttention.__init__


@patch(
    "vllm.model_executor.layers.mamba.gdn.base",
    "GatedDeltaNetAttention.__init__",
    reason=_REASON,
    remove_when=_REMOVE_WHEN,
)
def __init__(self, config, vllm_config, prefix="", *, tp_rank=None, tp_size=None):
    _upstream_gdn_base_init(self, config, vllm_config, prefix)
    # PPU MODIFICATION: begin — PCP group override (PR #70326). The base
    # constructor only stores these attributes, so overriding after the
    # delegated call is equivalent to resolving them inside it.
    if tp_size is not None:
        self.tp_size = tp_size
    if tp_rank is not None:
        self.tp_rank = tp_rank
    # PPU MODIFICATION: end


_linear = import_module("vllm.model_executor.layers.linear")


def merged_column_parallel_linear_init(
    self,
    input_size: int,
    output_sizes: list[int],
    bias: bool = True,
    gather_output: bool = False,
    skip_bias_add: bool = False,
    params_dtype: torch.dtype | None = None,
    quant_config: QuantizationConfig | None = None,
    prefix: str = "",
    *,
    return_bias: bool = True,
    disable_tp: bool = False,
    padding_size: int = 0,
    # PPU MODIFICATION: begin
    tp_rank: int | None = None,
    tp_size: int | None = None,
    # PPU MODIFICATION: end
):
    self.padding_size = padding_size
    # PPU MODIFICATION: begin — PCP shard-count override (PR #70326).
    # tp_rank is resolved by ColumnParallelLinear through super() below.
    self.tp_size = (
        1
        if disable_tp
        else (
            tp_size
            if tp_size is not None
            else get_tensor_model_parallel_world_size()
        )
    )
    # PPU MODIFICATION: end
    self.output_sizes = output_sizes
    if padding_size:
        self.output_sizes = output_sizes + [padding_size * self.tp_size]
    self.shard_ids = tuple(range(len(output_sizes)))

    assert all(output_size % self.tp_size == 0 for output_size in self.output_sizes)
    # PPU MODIFICATION: begin — explicit super for bind_body; forward the
    # PCP override to ColumnParallelLinear (PR #70326).
    super(MergedColumnParallelLinear, self).__init__(
        input_size=input_size,
        output_size=sum(self.output_sizes),
        bias=bias,
        gather_output=gather_output,
        skip_bias_add=skip_bias_add,
        params_dtype=params_dtype,
        quant_config=quant_config,
        prefix=prefix,
        return_bias=return_bias,
        disable_tp=disable_tp,
        tp_rank=tp_rank,
        tp_size=self.tp_size,
    )
    # PPU MODIFICATION: end
    if padding_size:
        for param in (self.weight, self.bias):
            if param is None:
                continue
            self._zero_output_padding(param)
            set_weight_attrs(
                param, {"weight_loader_numel": param[:-padding_size].numel()}
            )
            # The loader zeroes the padding too, but a load plan skips loader
            # fills: direct reload zero-fills it at begin instead.
            param.fill_on_reload = True


patch(
    "vllm.model_executor.layers.linear",
    "MergedColumnParallelLinear.__init__",
    reason=_REASON,
    remove_when=_REMOVE_WHEN,
)(bind_body(merged_column_parallel_linear_init, _linear))


def row_parallel_linear_init(
    self,
    input_size: int,
    output_size: int,
    bias: bool = True,
    input_is_parallel: bool = True,
    skip_bias_add: bool = False,
    params_dtype: torch.dtype | None = None,
    reduce_results: bool = True,
    quant_config: QuantizationConfig | None = None,
    prefix: str = "",
    *,
    return_bias: bool = True,
    disable_tp: bool = False,
    # PPU MODIFICATION: begin
    tp_rank: int | None = None,
    tp_size: int | None = None,
    # PPU MODIFICATION: end
):
    # Divide the weight matrix along the first dimension.
    # PPU MODIFICATION: begin — PCP group override (PR #70326).
    if disable_tp:
        self.tp_rank, self.tp_size = 0, 1
    else:
        self.tp_rank = (
            tp_rank if tp_rank is not None else get_tensor_model_parallel_rank()
        )
        self.tp_size = (
            tp_size
            if tp_size is not None
            else get_tensor_model_parallel_world_size()
        )
    # PPU MODIFICATION: end
    self.input_size_per_partition = divide(input_size, self.tp_size)
    self.output_size_per_partition = output_size
    self.output_partition_sizes = [output_size]

    # PPU MODIFICATION: begin — explicit super for bind_body; forward the
    # PCP override to LinearBase (PR #70326).
    super(RowParallelLinear, self).__init__(
        input_size,
        output_size,
        bias,
        skip_bias_add,
        params_dtype,
        quant_config,
        prefix,
        return_bias=return_bias,
        disable_tp=disable_tp,
        tp_rank=self.tp_rank,
        tp_size=self.tp_size,
    )
    # PPU MODIFICATION: end

    self.input_is_parallel = input_is_parallel
    self.reduce_results = reduce_results

    from vllm.model_executor.layers.quantization.online.fp8 import OnlineLinearBase

    quant_method = self.quant_method
    if (
        isinstance(quant_method, OnlineLinearBase)
        and quant_method.requantization_source is not None
    ):
        quant_method = quant_method.requantization_source
    weight_loader = (
        self.weight_loader_v2
        if quant_method.__class__.__name__ in WEIGHT_LOADER_V2_SUPPORTED
        else self.weight_loader
    )

    self.quant_method.create_weights(
        layer=self,
        input_size_per_partition=self.input_size_per_partition,
        output_partition_sizes=self.output_partition_sizes,
        input_size=self.input_size,
        output_size=self.output_size,
        params_dtype=self.params_dtype,
        weight_loader=weight_loader,
    )
    if not reduce_results and (bias and not skip_bias_add):
        raise ValueError(
            "When not reduce the results, adding bias to the "
            "results can lead to incorrect results"
        )

    if bias:
        self.bias = Parameter(
            torch.empty(self.output_size, dtype=params_dtype),
            requires_grad=False,
        )
        set_weight_attrs(
            self.bias,
            {
                "output_dim": 0,
                "weight_loader": self.weight_loader,
            },
        )
    else:
        self.register_parameter("bias", None)
    self.update_param_tp_status()


patch(
    "vllm.model_executor.layers.linear",
    "RowParallelLinear.__init__",
    reason=_REASON,
    remove_when=_REMOVE_WHEN,
)(bind_body(row_parallel_linear_init, _linear))

_gdn = import_module("vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn")


def qwen_gdn_init(
    self,
    config: Qwen3NextConfig,
    vllm_config: VllmConfig,
    prefix: str = "",
    gqa_interleaved_layout=False,
    reduce_results: bool = True,
    overlap_ba_proj: bool = False,
    fused_gdn_gated_rms_norm: (
        Callable[..., torch.Tensor | QuantizedActivation] | None
    ) = None,
    norm_eps: float | None = None,
    a_log_dtype: torch.dtype = torch.float32,
    # PPU MODIFICATION: begin
    *,
    tp_rank: int | None = None,
    tp_size: int | None = None,
    # PPU MODIFICATION: end
) -> None:
    # PPU MODIFICATION: begin — explicit super for bind_body; PCP override
    # passthrough (PR #70326).
    super(QwenGatedDeltaNetAttention, self).__init__(
        config, vllm_config, prefix, tp_rank=tp_rank, tp_size=tp_size
    )
    # PPU MODIFICATION: end

    self.beta_scale = (
        2.0 if getattr(config, "linear_allow_neg_eigval", False) else 1.0
    )
    if self.beta_scale != 1.0 and current_platform.is_cpu():
        raise NotImplementedError("Scaled GDN beta requires the Triton kernels.")
    if norm_eps is not None:
        self.layer_norm_epsilon = norm_eps

    self.num_k_heads = config.linear_num_key_heads
    self.num_v_heads = config.linear_num_value_heads
    self.head_k_dim = config.linear_key_head_dim
    self.head_v_dim = config.linear_value_head_dim
    self.conv_kernel_size = config.linear_conv_kernel_dim
    self.key_dim = self.head_k_dim * self.num_k_heads
    self.value_dim = self.head_v_dim * self.num_v_heads
    self.gqa_interleaved_layout = gqa_interleaved_layout
    self.gdn_xpu_backend: str | None = None
    self.qkvz_layout = "interleaved" if gqa_interleaved_layout else "flat"
    if current_platform.is_xpu():
        requested, gdn_xpu_backend = _resolve_gdn_prefill_backend(vllm_config)
        _log_gdn_backend_decision(vllm_config, requested, gdn_xpu_backend)
        self.gdn_xpu_backend = gdn_xpu_backend
        self._forward_method = self.forward_xpu
    elif current_platform.is_cpu():
        from vllm.model_executor.layers.mamba.ops.cpu.gdn_attention import (
            register_cpu_gdn_attention_ops,
        )

        register_cpu_gdn_attention_ops()
        self._forward_method = self.forward_cpu
    elif current_platform.is_rocm():
        self._forward_method = self.forward_hip
    else:
        self._forward_method = self.forward_cuda

    # QKV
    self.conv_dim = self.key_dim * 2 + self.value_dim
    self.conv1d = self.create_conv_proj(prefix)

    # projection of the input hidden states
    # Qwen3-Next and Qwen3.5 has a different qkv_proj layout,
    # we need to create qkvz_proj adaptively here.
    # When create_in_proj_qkvz is False (e.g. LoRA enabled in Qwen3.5),
    # in_proj_qkv and in_proj_z are created separately instead.
    self.in_proj_qkvz = self.create_qkvz_proj(
        hidden_size=self.hidden_size,
        key_dim=self.key_dim,
        value_dim=self.value_dim,
        quant_config=self.quant_config,
        prefix=f"{prefix}.in_proj_qkvz",
    )

    # ba_proj doesn't support blockwise fp8 quantization.
    # Qwen3-Next and Qwen3.5 have different in_proj_ba checkpoint
    # layouts, so we use a factory method to create the projection.
    self.in_proj_ba = self.create_ba_proj(
        hidden_size=self.hidden_size,
        num_v_heads=self.num_v_heads,
        quant_config=self.quant_config,
        prefix=f"{prefix}.in_proj_ba",
    )
    self.disable_tp_for_ba_proj = self.maybe_disable_tp(self.quant_config)
    # Opt-in, for callers outside torch.compile (compiled callers would need a
    # custom op or Dynamo stream tracing; not validated). Plain cuBLAS ba GEMM only:
    # FlashInfer GEMMs share a process-wide workspace. Off with ubatching and LoRA.
    self._ba_stream = None
    ba_method = getattr(self.in_proj_ba, "quant_method", None)
    if (
        overlap_ba_proj
        and current_platform.is_cuda()
        and isinstance(ba_method, UnquantizedLinearMethod)
        and ba_method._gemm_impl is cuda_unquantized_gemm
        and not vllm_config.parallel_config.use_ubatching
        and vllm_config.lora_config is None
    ):
        self._ba_stream = aux_stream()
        self._ba_events = (torch.cuda.Event(), torch.cuda.Event())

    # selective projection used to make dt, B and C input dependent

    # time step projection (discretization)
    # instantiate once and copy inv_dt in init_weights of PretrainedModel
    self.dt_bias = nn.Parameter(
        torch.ones(self.num_v_heads // self.tp_size),
    )
    self.A_log = nn.Parameter(
        torch.empty(
            divide(self.num_v_heads, self.tp_size),
            dtype=a_log_dtype,
        )
    )

    # PPU MODIFICATION: begin — under PCP the per-head parameters shard over
    # the PCP group, so use the mamba v2 head loader (PR #70326).
    head_weight_loader = (
        sharded_weight_loader(0)
        if tp_rank is None
        else mamba_v2_sharded_weight_loader(
            [(self.num_v_heads, 0, False)], self.tp_size, self.tp_rank
        )
    )
    set_weight_attrs(self.A_log, {"weight_loader": head_weight_loader})
    set_weight_attrs(self.dt_bias, {"weight_loader": head_weight_loader})
    # PPU MODIFICATION: end

    output_gate_type = getattr(config, "output_gate_type", "silu")
    if output_gate_type == "swish":
        output_gate_type = "silu"
    assert output_gate_type in ["silu", "swish", "sigmoid"], (
        f"unsupported {output_gate_type=}"
    )

    self.norm = RMSNormGated(
        self.head_v_dim,
        eps=self.layer_norm_epsilon,
        group_size=None,
        norm_before_gate=True,
        activation=output_gate_type,
        device=current_platform.current_device(),
    )

    self.out_proj = RowParallelLinear(
        self.value_dim,
        self.hidden_size,
        bias=False,
        input_is_parallel=True,
        reduce_results=reduce_results,
        quant_config=self.quant_config,
        prefix=f"{prefix}.out_proj",
        # PPU MODIFICATION: begin
        tp_rank=self.tp_rank,
        tp_size=self.tp_size,
        # PPU MODIFICATION: end
    )

    self.chunk_gated_delta_rule = ChunkGatedDeltaRule()
    self.gdn_prefill_backend = self.chunk_gated_delta_rule.gdn_prefill_backend
    self._prefill_kernels_warmed_up = False
    self.use_aiter_fused_gdn_decode = False
    if GDN_AITER_FUSED_DECODE_AVAILABLE:
        reason = self._aiter_fused_gdn_decode_unsupported_reason(vllm_config)
        if reason is None:
            self.use_aiter_fused_gdn_decode = True
        else:
            logger.info_once(
                "Not using the AITER fused GDN decode kernel: %s", reason
            )
    if self.use_aiter_fused_gdn_decode and self.conv1d.bias is None:
        # The fused kernel requires a conv bias.
        self.register_buffer(
            "_aiter_fused_conv_bias",
            self.conv1d.weight.new_zeros(self.conv1d.weight.shape[0]),
            persistent=False,
        )
    self.vllm_config = vllm_config
    # The FlashInfer, Triton/FLA and SYCL prefills emit mid-prefill states,
    # so a prefix-cache checkpoint needs no split prefill. SYCL writes them
    # straight into the cache, without the exporter. AITER FlyDSL's fused
    # prefill emits them too with an fp32 state; otherwise AITER FlyDSL
    # runs the Triton/FLA prefill for steps that carry a checkpoint.
    self._checkpoint_alignment: int | None = None
    if vllm_config.cache_config.enable_prefix_caching:
        if self.gdn_prefill_backend == "flashinfer":
            self._checkpoint_alignment = FLASHINFER_GDN_CHECKPOINT_ALIGNMENT
            # FlashInfer emits states at one stride for the whole batch,
            # the gcd of the offsets; keeping every offset on the
            # prefix-cache grid bounds the states emitted.
            self.requires_grid_checkpoint_alignment = True
        elif (
            self.gdn_prefill_backend in ("triton", "aiter_flydsl")
            and current_platform.is_cuda_alike()
        ):
            self._checkpoint_alignment = FLA_CHUNK_SIZE
        elif (
            current_platform.is_cpu()
            and not self.num_spec
            and not self.cache_config.use_replayssm
        ):
            # The native kernel saves states on its chunk boundaries.
            self._checkpoint_alignment = FLA_CHUNK_SIZE
        elif self.gdn_prefill_backend == "sycl":
            from vllm._xpu_ops import SYCL_GDN_CHECKPOINT_ALIGNMENT

            self._checkpoint_alignment = SYCL_GDN_CHECKPOINT_ALIGNMENT
    if (
        self._checkpoint_alignment is not None
        and self.gdn_prefill_backend != "sycl"
        and not current_platform.is_cpu()
    ):
        self._max_num_batched_tokens = (
            vllm_config.scheduler_config.max_num_batched_tokens
        )
        self._checkpoint_exporter = MambaPrefillCheckpointExporter(
            state_len=self.conv_kernel_size - 1
        )
    self.enable_packed_recurrent_decode = (
        envs.VLLM_ENABLE_FLA_PACKED_RECURRENT_DECODE and self.beta_scale == 1.0
    )
    # Off by default; the Qwen3.5 NVIDIA variant passes a fused gated RMS
    # norm that reads z strided from the packed qkvz projection and
    # returns the out_proj input: `out`, or a pre-quantized activation.
    self._fused_gdn_gated_rms_norm = fused_gdn_gated_rms_norm
    self.gdn_decode_kernel = envs.VLLM_GDN_DECODE_KERNEL.strip().lower()
    if self.gdn_decode_kernel == "cuda" and current_platform.is_cuda_alike():
        reason = self._fused_gdn_decode_unsupported_reason(vllm_config)
        if reason is not None:
            if "VLLM_GDN_DECODE_KERNEL" in os.environ:
                raise ValueError(
                    f"VLLM_GDN_DECODE_KERNEL=cuda is not supported: {reason}"
                )
            if self.speculative_config is not None:
                logger.info_once(
                    "Falling back to the Triton GDN spec decode path: %s",
                    reason,
                )
            self.gdn_decode_kernel = "triton"
    elif current_platform.is_cpu():
        self.gdn_decode_kernel = "CPU"
    elif current_platform.is_xpu():
        self.gdn_decode_kernel = "XPU"

    self.enable_fused_gdn_spec_decode = (
        self.gdn_decode_kernel == "cuda" and self.speculative_config is not None
    )
    if self.speculative_config is not None:
        logger.info_once("GDN spec decode kernel: %s", self.gdn_decode_kernel)
    # Cached-decode kernel (reuses the engine-level mamba_* flags). When
    # enabled, the GDN page adds the d/k/g rings and the int32 ring trackers
    # (ring_start, num_committed), and the non-spec decode branch decodes
    # through fused_recurrent_gated_delta_rule_replayssm.
    self.use_replayssm = self.cache_config.use_replayssm
    if self.use_replayssm and (
        reason := self._replayssm_unsupported_reason(vllm_config, self.beta_scale)
    ):
        raise ValueError(f"GDN ReplaySSM {reason}")
    self.replayssm_buffer_len = (
        self.cache_config.replayssm_buffer_len if self.use_replayssm else None
    )
    # Triton plans each decode step in one layer per cache group.
    self._plans_replayssm_decode = True

    compilation_config = get_current_vllm_config().compilation_config
    if prefix in compilation_config.static_forward_context:
        raise ValueError(f"Duplicate layer name: {prefix}")
    compilation_config.static_forward_context[prefix] = self


patch(
    "vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn",
    "QwenGatedDeltaNetAttention.__init__",
    reason=_REASON,
    remove_when=_REMOVE_WHEN,
)(bind_body(qwen_gdn_init, _gdn))


def create_conv_proj(self, prefix: str) -> ColumnParallelLinear:
    conv = ColumnParallelLinear(
        input_size=self.conv_kernel_size,
        output_size=self.conv_dim,
        bias=False,
        prefix=f"{prefix}.conv1d",
        # PPU MODIFICATION: begin
        tp_rank=self.tp_rank,
        tp_size=self.tp_size,
        # PPU MODIFICATION: end
    )
    conv.weight.data = conv.weight.data.unsqueeze(1)
    query_key_settings = (self.key_dim, 0, False)
    value_settings = (self.value_dim, 0, False)

    conv.weight.weight_loader = mamba_v2_sharded_weight_loader(
        [
            query_key_settings,
            query_key_settings,
            value_settings,
        ],
        self.tp_size,
        self.tp_rank,
    )

    return conv


patch(
    "vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn",
    "QwenGatedDeltaNetAttention.create_conv_proj",
    reason=_REASON,
    remove_when=_REMOVE_WHEN,
)(bind_body(create_conv_proj, _gdn))


def create_qkvz_proj(
    self,
    hidden_size: int,
    key_dim: int,
    value_dim: int,
    quant_config: QuantizationConfig | None,
    prefix: str,
) -> MergedColumnParallelLinear:
    # When gqa_interleaved_layout=True (Qwen3-Next), qkvz weights are
    # stored as a single fused tensor with interleaved GQA layout, so we
    # use one output shard to preserve the interleaving across TP ranks.
    # When gqa_interleaved_layout=False (Qwen3.5), the checkpoint has
    # separate q, k, v, z weights, so we use 4 independent output sizes.
    output_sizes = (
        [sum((key_dim, key_dim, value_dim, value_dim))]
        if self.gqa_interleaved_layout
        else [key_dim, key_dim, value_dim, value_dim]
    )
    return MergedColumnParallelLinear(
        input_size=hidden_size,
        output_sizes=output_sizes,
        bias=False,
        quant_config=quant_config,
        prefix=prefix,
        # PPU MODIFICATION: begin
        tp_rank=self.tp_rank,
        tp_size=self.tp_size,
        # PPU MODIFICATION: end
    )


patch(
    "vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn",
    "QwenGatedDeltaNetAttention.create_qkvz_proj",
    reason=_REASON,
    remove_when=_REMOVE_WHEN,
)(bind_body(create_qkvz_proj, _gdn))


def create_ba_proj(
    self,
    hidden_size: int,
    num_v_heads: int,
    quant_config: QuantizationConfig | None,
    prefix: str,
) -> nn.Module:
    # When gqa_interleaved_layout=True (Qwen3-Next), in_proj_ba is stored
    # as a single fused weight [b_g0, a_g0, b_g1, a_g1, ...] interleaved
    # by key-head group; a single output shard preserves this across TP.
    # When gqa_interleaved_layout=False (Qwen3.5), in_proj_b and in_proj_a
    # are separate checkpoint weights, so we use 2 independent output sizes.
    output_sizes = (
        [num_v_heads * 2] if self.gqa_interleaved_layout else [num_v_heads] * 2
    )
    return MergedColumnParallelLinear(
        input_size=hidden_size,
        output_sizes=output_sizes,
        bias=False,
        quant_config=quant_config,
        prefix=prefix,
        disable_tp=self.maybe_disable_tp(quant_config),
        # PPU MODIFICATION: begin
        tp_rank=self.tp_rank,
        tp_size=self.tp_size,
        # PPU MODIFICATION: end
    )


patch(
    "vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn",
    "QwenGatedDeltaNetAttention.create_ba_proj",
    reason=_REASON,
    remove_when=_REMOVE_WHEN,
)(bind_body(create_ba_proj, _gdn))