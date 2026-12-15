# SPDX-License-Identifier: Apache-2.0
"""DCP ShardQ gate: PPU opt-in predicate replica, delegation and drift."""

from __future__ import annotations

import ast
from types import SimpleNamespace

import pytest

from tests.support.modules import load_patch
from tests.support.source import ROOT, definition
from vllm_sail.patch.utils import PATCH_MARKER

PATCH = "vllm_sail/patch/enhancement/attention/sparse_mla_shardq.py"
UPSTREAM = "vllm/model_executor/layers/attention/sparse_mla_attention.py"
TARGET = (
    "vllm.model_executor.layers.attention.sparse_mla_attention."
    "SparseMLACommonImpl.__init__"
)


def make_config(
    *,
    tp=4,
    dcp=4,
    interleave=1,
    ubatching=False,
    pcp=1,
    shard_q=True,
    mixed="NONE",
    kv_role=None,
):
    return SimpleNamespace(
        parallel_config=SimpleNamespace(
            tensor_parallel_size=tp,
            decode_context_parallel_size=dcp,
            cp_kv_cache_interleave_size=interleave,
            use_ubatching=ubatching,
            prefill_context_parallel_size=pcp,
        ),
        attention_config=SimpleNamespace(sparse_mla_shard_q=shard_q),
        compilation_config=SimpleNamespace(
            cudagraph_mode=SimpleNamespace(mixed_mode=lambda: mixed)
        ),
        kv_transfer_config=(
            None if kv_role is None else SimpleNamespace(kv_role=kv_role)
        ),
    )


@pytest.fixture
def gate(modules, monkeypatch):
    state = SimpleNamespace(ppu=True, config=make_config(), supports_shardq=True)

    class SparseMLACommonImpl:
        supports_dcp_shardq = False

        def __init__(self, *args, **kwargs):
            self.supports_shardq = state.supports_shardq
            # Upstream rejects the DCP branch on capability (8, 9).
            self.use_shardq = False

    class FlashMLASparseImpl(SparseMLACommonImpl):
        pass

    modules(
        "vllm.model_executor.layers.attention.sparse_mla_attention",
        SparseMLACommonImpl=SparseMLACommonImpl,
    )
    modules(
        "vllm.platforms",
        current_platform=SimpleNamespace(is_ppu=lambda: state.ppu),
    )
    modules(
        "vllm.v1.attention.backends.mla.flashmla_sparse",
        FlashMLASparseImpl=FlashMLASparseImpl,
    )
    modules(
        "vllm.config",
        CUDAGraphMode=SimpleNamespace(NONE="NONE", FULL="FULL"),
        get_current_vllm_config=lambda: state.config,
    )
    modules("vllm.v1.attention.ops.cp_common", symm_mem_available=True)
    monkeypatch.setenv("VLLM_SAIL_DCP_SHARDQ", "1")
    load_patch(PATCH)
    return SimpleNamespace(
        state=state,
        impl=FlashMLASparseImpl,
        base=SparseMLACommonImpl,
        modules=modules,
    )


def test_ppu_all_conditions_enable_shardq(gate):
    instance = gate.impl()
    assert instance.use_shardq is True
    assert instance.supports_dcp_shardq is True
    # The ClassVar itself stays untouched; only the instance shadows it.
    assert gate.base.supports_dcp_shardq is False


@pytest.mark.parametrize(
    "config_kwargs",
    [
        dict(dcp=1),  # no DCP: the wrapper leaves the upstream decision alone
        dict(dcp=2),  # dcp != tp
        dict(tp=1, dcp=1),  # tp not > 1
        dict(interleave=2),
        dict(ubatching=True),
        dict(pcp=2),
        dict(shard_q=False),
        dict(mixed="FULL"),
        dict(kv_role="kv_consumer"),
    ],
)
def test_each_upstream_condition_still_gates(gate, config_kwargs):
    gate.state.config = make_config(**config_kwargs)
    assert gate.impl().use_shardq is False


def test_env_default_off_fails_closed(gate, monkeypatch):
    monkeypatch.setenv("VLLM_SAIL_DCP_SHARDQ", "0")
    instance = gate.impl()
    assert instance.use_shardq is False
    assert "supports_dcp_shardq" not in vars(instance)


def test_non_ppu_delegates_verbatim(gate):
    gate.state.ppu = False
    instance = gate.impl()
    assert instance.use_shardq is False
    assert "supports_dcp_shardq" not in vars(instance)


def test_non_flashmla_impl_is_untouched(gate):
    instance = gate.base()
    assert instance.use_shardq is False
    assert "supports_dcp_shardq" not in vars(instance)


def test_symmetric_memory_unavailable_fails_closed(gate):
    gate.modules("vllm.v1.attention.ops.cp_common", symm_mem_available=False)
    assert gate.impl().use_shardq is False


def test_impl_without_shardq_support_stays_off(gate):
    gate.state.supports_shardq = False
    assert gate.impl().use_shardq is False


def test_patch_marker_and_metadata(gate):
    markers = getattr(gate.base.__init__, PATCH_MARKER, None)
    assert isinstance(markers, dict) and TARGET in markers


@pytest.mark.upstream_source
def test_predicate_replica_matches_pin(upstream_source_root):
    """The replicated use_shardq predicate may differ from the pin only in
    the platform probe: is_ppu() for is_device_capability_family(100)."""

    def predicate(node):
        return next(
            n.value
            for n in ast.walk(node)
            if isinstance(n, ast.Assign)
            and ast.unparse(n.targets[0]) == "self.use_shardq"
        )

    upstream = predicate(
        definition(upstream_source_root / UPSTREAM, "SparseMLACommonImpl.__init__")
    )
    copied = predicate(definition(ROOT / PATCH, "common_impl_init"))

    class Substitute(ast.NodeTransformer):
        def visit_Call(self, node):
            if ast.unparse(node) == "current_platform.is_device_capability_family(100)":
                return ast.parse("current_platform.is_ppu()", mode="eval").body
            return node

    assert ast.dump(Substitute().visit(upstream)) == ast.dump(copied)
