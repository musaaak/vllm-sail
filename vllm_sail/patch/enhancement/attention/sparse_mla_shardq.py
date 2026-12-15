# SPDX-License-Identifier: Apache-2.0
"""PPU gate for DCP ShardQ on the sparse FlashMLA path.

Upstream gates the DCP branch of ``SparseMLACommonImpl.use_shardq`` on
``is_device_capability_family(100)`` and on the impl's ``supports_dcp_shardq``
ClassVar (only the FlashInfer sparse impl sets it). PPU reports capability
(8, 9), so the DCP ShardQ path can never activate there even though the
gathered-context wiring, the Triton Q/output exchange and the SAIL push kernel
are all in place.

This delegation wrapper re-evaluates the upstream ``use_shardq`` predicate
after the base ``__init__`` returns, substituting ``is_ppu()`` for the SM100
family check and declaring ``supports_dcp_shardq`` on the instance (a bool
ClassVar cannot carry the patch marker, so it is shadowed per instance).
Every other upstream condition is replicated verbatim; the subclass narrowing
in ``FlashMLASparseImpl.__init__`` (quantized DS-MLA cache, small head count)
still ANDs onto the result afterwards.

The path is opt-in via ``VLLM_SAIL_DCP_SHARDQ`` (default off): the symmetric
memory rendezvous and Triton peer-pointer stores it relies on are not yet
device-verified on PPU, so the gate fails closed until they are.
"""

from __future__ import annotations

from vllm.model_executor.layers.attention import (
    sparse_mla_attention as _sparse_mla_attention,
)
from vllm.platforms import current_platform

from vllm_sail import envs
from vllm_sail.patch.utils import patch

_MODULE = "vllm.model_executor.layers.attention.sparse_mla_attention"

_upstream_common_impl_init = _sparse_mla_attention.SparseMLACommonImpl.__init__


@patch(
    _MODULE,
    "SparseMLACommonImpl.__init__",
    reason=(
        "Upstream gates DCP ShardQ on is_device_capability_family(100) and on "
        "the supports_dcp_shardq ClassVar, which only the FlashInfer sparse "
        "impl sets. PPU reports capability (8, 9) and serves Kimi K3.1 through "
        "the sparse FlashMLA impl, so without this gate the DCP ShardQ path "
        "can never activate on PPU. Opt-in via VLLM_SAIL_DCP_SHARDQ until the "
        "symmetric-memory and Triton peer-pointer paths are device-verified."
    ),
    remove_when=(
        "upstream's use_shardq gate accepts PPU capability (a platform hook "
        "or a PPU capability family) and the sparse FlashMLA impl declares "
        "supports_dcp_shardq natively."
    ),
)
def common_impl_init(self, *args, **kwargs) -> None:
    _upstream_common_impl_init(self, *args, **kwargs)
    if not current_platform.is_ppu() or not envs.VLLM_SAIL_DCP_SHARDQ:
        return

    from vllm.v1.attention.backends.mla.flashmla_sparse import FlashMLASparseImpl

    if not isinstance(self, FlashMLASparseImpl):
        return

    from vllm.config import CUDAGraphMode, get_current_vllm_config
    from vllm.v1.attention.ops.cp_common import symm_mem_available

    vllm_config = get_current_vllm_config()
    parallel_config = vllm_config.parallel_config
    dcp_size = parallel_config.decode_context_parallel_size
    if dcp_size <= 1:
        return

    # PPU MODIFICATION: begin
    # Replicates the upstream use_shardq predicate (sparse_mla_attention.py,
    # SparseMLACommonImpl.__init__) with is_ppu() in place of
    # is_device_capability_family(100); all other conditions stay verbatim.
    # A disaggregated decode instance receives its prefills' KV, so it would
    # hold the gathered-context workspace for nothing.
    kv_transfer_config = vllm_config.kv_transfer_config
    decode_instance = (
        kv_transfer_config is not None and kv_transfer_config.kv_role == "kv_consumer"
    )
    cudagraph_mode = vllm_config.compilation_config.cudagraph_mode or CUDAGraphMode.NONE
    # bool ClassVars cannot carry the patch marker; shadow per instance.
    self.supports_dcp_shardq = True
    self.use_shardq = (
        self.supports_shardq
        and vllm_config.attention_config.sparse_mla_shard_q
        and parallel_config.tensor_parallel_size > 1
        and (
            dcp_size == 1
            or (
                self.supports_dcp_shardq
                and not decode_instance
                and dcp_size == parallel_config.tensor_parallel_size
                # The gathered context is laid out for interleave 1, in
                # one workspace that micro-batches would share, and its
                # exchanges need symmetric memory.
                and parallel_config.cp_kv_cache_interleave_size == 1
                and not parallel_config.use_ubatching
                and current_platform.is_ppu()
                and symm_mem_available
            )
        )
        and parallel_config.prefill_context_parallel_size == 1
        and cudagraph_mode.mixed_mode() != CUDAGraphMode.FULL
    )
    # PPU MODIFICATION: end