# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Qwen4Exp PCP batch manager: global-batch tables on top of the pin's manager.

The pin's ``PCPManager`` already partitions the scheduled batch into rank-local
DualChunkSwap segments. Qwen4Exp additionally needs the *global* batch's block
tables and slot mappings on every rank: QSA writes the gathered global K/V at
global slots, and GDN/PLE metadata is built from the global batch. Upstream
PR #70326 grows these into the base manager behind a ``use_global_batch_tables``
flag; here they live in a subclass selected through
``GPUModelRunner.pcp_manager_cls``, so the base stays untouched.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

import torch
from vllm.config import VllmConfig
from vllm.config.engram import model_has_engram_layers
from vllm.v1.worker.gpu.block_table import BlockTables
from vllm.v1.worker.gpu.input_batch import InputBatch
from vllm.v1.worker.gpu.pcp_manager import PCPBatchMetadata, PCPManager

from vllm_sail.models.qwen4_exp.pcp_policy import (
    QWEN4_EXP_PCP_ARCHITECTURES,
    num_tokens_for_dummy_run,
    qwen4_exp_pcp_unsupported_reason,
)

if TYPE_CHECKING:
    from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor


def qwen4_exp_pcp_gate_reason(
    vllm_config: VllmConfig, supports_mm_inputs: bool
) -> str | None:
    """Extract the plain policy inputs from a ``VllmConfig`` and run the gate."""
    model_config = vllm_config.model_config
    parallel_config = vllm_config.parallel_config
    engram_config = vllm_config.engram_config
    multimodal_config = model_config.multimodal_config
    return qwen4_exp_pcp_unsupported_reason(
        architecture=model_config.architecture,
        pcp_size=parallel_config.prefill_context_parallel_size,
        tp_size=parallel_config.tensor_parallel_size,
        dp_size=parallel_config.data_parallel_size,
        dcp_size=parallel_config.decode_context_parallel_size,
        cudagraph_mode=vllm_config.compilation_config.cudagraph_mode.name,
        dtype=str(model_config.dtype).removeprefix("torch."),
        kv_cache_dtype=vllm_config.cache_config.cache_dtype,
        indexer_kv_dtype=vllm_config.attention_config.resolve_indexer_kv_dtype("bf16"),
        quantization=model_config.quantization,
        speculative=vllm_config.speculative_config is not None,
        enable_lora=vllm_config.lora_config is not None,
        multimodal=supports_mm_inputs
        and not getattr(multimodal_config, "language_model_only", False),
        hisparse=vllm_config.attention_config.hisparse_config is not None,
        dbo=parallel_config.use_ubatching,
        ple_cpu_offload=engram_config is not None
        and model_has_engram_layers(model_config)
        and (engram_config.cpu_offload or engram_config.disk_offload),
    )


@dataclass(frozen=True, slots=True)
class Qwen4ExpPCPBatchMetadata(PCPBatchMetadata):
    """PCPBatchMetadata plus the global-batch views Qwen4Exp layers consume.

    ``hidden_restore_idx`` maps rank-major gathered rows back to global token
    order; ``local_gather_idx`` selects this rank's rows out of a global-row
    tensor. Keyword-only so the base's defaulted DCP field keeps its position.
    """

    global_batch: InputBatch = field(kw_only=True)
    hidden_restore_idx: torch.Tensor = field(kw_only=True)
    local_gather_idx: torch.Tensor = field(kw_only=True)
    global_block_tables: tuple[torch.Tensor, ...] | None = field(
        default=None, kw_only=True
    )
    global_slot_mappings: torch.Tensor | None = field(default=None, kw_only=True)


class Qwen4ExpPCPManager(PCPManager):
    """PCPManager with persistent global-batch block tables and slot mappings."""

    @staticmethod
    def validate_config(
        vllm_config: VllmConfig,
        supports_mm_inputs: bool,
    ) -> None:
        if vllm_config.model_config.architecture in QWEN4_EXP_PCP_ARCHITECTURES:
            reason = qwen4_exp_pcp_gate_reason(vllm_config, supports_mm_inputs)
            if reason is not None:
                raise NotImplementedError(reason)
            return
        PCPManager.validate_config(vllm_config, supports_mm_inputs)

    def set_block_tables(self, block_tables: BlockTables | None) -> None:
        super().set_block_tables(block_tables)
        self._global_block_tables: tuple[torch.Tensor, ...] | None = None
        self._global_block_table_ptrs: torch.Tensor | None = None
        if block_tables is not None and self._max_num_local_reqs is not None:
            self._global_block_tables = tuple(
                table.new_zeros((self._max_num_local_reqs, table.shape[1]))
                for table in block_tables.input_block_tables
            )
            self._global_block_table_ptrs = torch.tensor(
                [table.data_ptr() for table in self._global_block_tables],
                dtype=torch.uint64,
                device=self.device,
            )

    def get_num_tokens_for_dummy_run(
        self, global_token_budget: int, max_num_reqs: int
    ) -> int:
        return num_tokens_for_dummy_run(
            global_token_budget, self.pcp_world_size, max_num_reqs
        )

    def partition_batch(
        self, input_batch: InputBatch, batch_desc: BatchExecutionDescriptor
    ) -> InputBatch:
        local_batch = super().partition_batch(input_batch, batch_desc)
        base = local_batch.pcp
        assert base is not None
        assert self._global_batch is not None
        assert self._hidden_restore_idx is not None
        assert self._local_gather_idx is not None
        local_batch = replace(
            local_batch,
            pcp=Qwen4ExpPCPBatchMetadata(
                global_num_tokens=base.global_num_tokens,
                global_query_lens_np=base.global_query_lens_np,
                global_seq_lens_cpu_upper_bound_np=(
                    base.global_seq_lens_cpu_upper_bound_np
                ),
                dcp_local_seq_lens_cpu_upper_bound=(
                    base.dcp_local_seq_lens_cpu_upper_bound
                ),
                global_batch=self._global_batch,
                hidden_restore_idx=self._hidden_restore_idx,
                local_gather_idx=self._local_gather_idx,
            ),
        )
        self._local_batch = local_batch
        return local_batch

    def prepare_attn(
        self, input_batch: InputBatch
    ) -> tuple[tuple[torch.Tensor, ...], torch.Tensor]:
        block_tables, slot_mappings = super().prepare_attn(input_batch)
        assert self._block_tables is not None
        assert self._global_block_tables is not None
        assert self._global_block_table_ptrs is not None
        assert isinstance(input_batch.pcp, Qwen4ExpPCPBatchMetadata)
        global_batch = input_batch.pcp.global_batch
        global_block_tables = self._block_tables.gather_block_tables(
            global_batch.idx_mapping,
            global_batch.num_reqs_after_padding,
            out=self._global_block_tables,
            out_ptrs=self._global_block_table_ptrs,
        )
        assert self._global_batch_slot_mappings is not None
        input_batch.pcp = replace(
            input_batch.pcp,
            global_block_tables=global_block_tables,
            global_slot_mappings=self._global_batch_slot_mappings[
                :, : global_batch.num_tokens_after_padding
            ],
        )
        return block_tables, slot_mappings


__all__ = [
    "Qwen4ExpPCPBatchMetadata",
    "Qwen4ExpPCPManager",
    "qwen4_exp_pcp_gate_reason",
]
