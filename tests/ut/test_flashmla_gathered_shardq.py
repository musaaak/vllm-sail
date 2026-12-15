# SPDX-License-Identifier: Apache-2.0
"""DCP ShardQ gathered steps through the sparse FlashMLA mixed-batch path.

The copied body runs against recording doubles: a kv_gathered step must skip
the DCP-local top-k filter, convert against the gathered workspace table and
return no LSE; non-gathered steps must keep the upstream behavior verbatim.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass, field, replace
from types import SimpleNamespace

import pytest

from tests.support.source import ROOT, definition, function

PATCH = "vllm_sail/patch/enhancement/attention/flashmla_sparse_backend.py"
UPSTREAM = "vllm/v1/attention/backends/mla/flashmla_sparse.py"


class FakeTensor:
    def __init__(self, shape, label="t"):
        self.shape = tuple(shape)
        self.label = label
        self.writes = []

    def unsqueeze(self, dim):
        assert dim == 0
        return FakeTensor((1, *self.shape), self.label + ".u")

    def squeeze(self, dim):
        assert dim == 0 and self.shape[0] == 1
        return FakeTensor(self.shape[1:], self.label + ".s")

    def __getitem__(self, key):
        if isinstance(key, slice):
            return FakeTensor(
                (key.stop - key.start, *self.shape[1:]),
                f"{self.label}[{key.start}:{key.stop}]",
            )
        if isinstance(key, int):
            return FakeTensor(self.shape[1:], f"{self.label}[{key}]")
        raise AssertionError(f"unexpected index {key!r}")

    def __setitem__(self, key, value):
        self.writes.append((key, value))

    def new_empty(self, shape, dtype=None):
        return FakeTensor(shape, self.label + ".new")

    def transpose(self, dim0, dim1):
        assert (dim0, dim1) == (0, 1)
        return FakeTensor(self.shape[::-1], self.label + ".T")

    def contiguous(self):
        return FakeTensor(self.shape, self.label + ".c")


@dataclass
class FP8KernelMetadata:
    scheduler_metadata: object = None
    chunk_scheduler_metadata: dict = field(default_factory=dict)


class FlashMLASparseMetadata:
    FP8KernelMetadata = FP8KernelMetadata


def forbidden(name):
    def raise_(*args, **kwargs):
        raise AssertionError(f"{name} must not run on a kv_gathered step")

    return raise_


@pytest.fixture
def body_namespace():
    calls = SimpleNamespace(
        convert=[], filter=[], kernel=[], neutralize=[], metadata=[]
    )
    gathered_table = object()

    def convert(req_id, block_table, topk_indices, **kwargs):
        calls.convert.append((req_id, block_table, topk_indices, kwargs))
        return FakeTensor(topk_indices.shape, "conv")

    def filter_(req_id, block_table, topk_indices, **kwargs):
        calls.filter.append((req_id, block_table, topk_indices, kwargs))
        return FakeTensor(topk_indices.shape, "filtered")

    def kernel(*, q, kv_c_and_k_pe_cache, topk_indices, kernel_metadata, topk_length):
        calls.kernel.append(
            SimpleNamespace(
                q=q,
                cache=kv_c_and_k_pe_cache,
                topk=topk_indices,
                meta=kernel_metadata,
                topk_length=topk_length,
            )
        )
        tokens = q.shape[1]
        heads = q.shape[2]
        return (
            FakeTensor((1, tokens, heads, 512), "out"),
            FakeTensor((1, heads, tokens), "lse"),
        )

    def get_mla_metadata():
        calls.metadata.append(True)
        return (f"sched{len(calls.metadata)}", None)

    namespace = {
        "torch": SimpleNamespace(int32="int32", float32="float32"),
        "FlashMLASparseMetadata": FlashMLASparseMetadata,
        "_fp8_kv_pages": lambda cache, block_size: ("pages", 7),
        "MIN_TOKENS_FOR_DCP_TOPK_LENGTH": 4096,
        "triton_filter_and_convert_dcp_index": filter_,
        "triton_convert_req_index_to_global_index": convert,
        "fp8_mixed_batch_chunk_tokens": lambda heads: 1024,
        "get_mla_metadata": get_mla_metadata,
        "replace": replace,
        "neutralize_dcp_empty_rows_": lambda *a: calls.neutralize.append(a),
    }
    self_double = SimpleNamespace(
        dcp_world_size=4,
        dcp_rank=1,
        fp8_supports_topk_length=False,
        need_to_return_lse_for_decode=True,
        _fp8_flash_mla_kernel=kernel,
        _convert_logical_to_physical_topk=forbidden("decode-only conversion"),
    )
    metadata = SimpleNamespace(
        block_table=gathered_table,
        block_size=64,
        req_id_per_token=list(range(10)),
        num_decode_tokens=0,
        num_actual_tokens=8,
        fp8_extra_metadata=FP8KernelMetadata(scheduler_metadata="sched"),
        kv_gathered=True,
        cp_kv_cache_interleave_size=1,
    )
    return SimpleNamespace(
        namespace=namespace,
        calls=calls,
        self=self_double,
        metadata=metadata,
        gathered_table=gathered_table,
    )


def run_body(env, **metadata_overrides):
    body = function(PATCH, "_forward_fp8_kv_mixed_batch_gathered_body", env.namespace)
    metadata = SimpleNamespace(**{**vars(env.metadata), **metadata_overrides})
    q = FakeTensor((8, 64, 576), "q")
    topk = FakeTensor((8, 2048), "topk")
    out, lse = body(env.self, q, "cache", topk, metadata)
    return out, lse, q, topk


def test_gathered_step_converts_against_the_workspace_table(body_namespace):
    env = body_namespace
    out, lse, q, topk = run_body(env)
    assert lse is None
    assert out.label == "out.s"
    assert not env.calls.filter and not env.calls.neutralize
    (req_id, table, indices, kwargs) = env.calls.convert[0]
    assert table is env.gathered_table
    assert req_id == list(range(8))  # sliced to the MQA rows
    assert indices is topk
    assert kwargs == dict(BLOCK_SIZE=64, BLOCK_STRIDE_ROWS=7, NUM_TOPK_TOKENS=2048)
    (call,) = env.calls.kernel
    assert call.q.label == "q.u" and call.topk.label == "conv.u"
    assert call.topk_length is None
    assert call.meta is env.metadata.fp8_extra_metadata


def test_gathered_step_returns_no_lse_even_when_decode_needs_it(body_namespace):
    env = body_namespace
    env.self.need_to_return_lse_for_decode = True
    _, lse, _, _ = run_body(env)
    assert lse is None and not env.calls.neutralize


def test_non_gathered_dcp_step_keeps_the_upstream_filter_and_lse(body_namespace):
    env = body_namespace
    out, lse, _, topk = run_body(env, kv_gathered=False, block_size=128)
    assert not env.calls.convert
    (req_id, table, indices, kwargs) = env.calls.filter[0]
    assert table is env.gathered_table and indices is topk
    assert kwargs == dict(
        dcp_size=4,
        dcp_rank=1,
        cp_kv_cache_interleave_size=1,
        BLOCK_SIZE=128,
        BLOCK_STRIDE_ROWS=7,
        NUM_TOPK_TOKENS=2048,
        compact_valid_to_front=False,
        return_valid_counts=False,
    )
    assert out.label == "out.s.c" and lse.label == "lse.s.T"
    (neutralized,) = env.calls.neutralize
    assert neutralized[0].label == "out.s"
    assert neutralized[1] is lse
    assert neutralized[2].label == "filtered"


def test_non_gathered_step_without_lse_demand_returns_none(body_namespace):
    env = body_namespace
    env.self.need_to_return_lse_for_decode = False
    out, lse, _, _ = run_body(env, kv_gathered=False)
    assert lse is None and out.label == "out.s"
    assert not env.calls.neutralize


def test_gathered_chunk_loop_reuses_and_extends_scheduler_metadata(body_namespace):
    env = body_namespace
    env.namespace["fp8_mixed_batch_chunk_tokens"] = lambda heads: 3
    env.metadata.fp8_extra_metadata.chunk_scheduler_metadata[3] = "sched3"
    out, lse, _, _ = run_body(env)
    assert lse is None
    assert [call.q.shape[1] for call in env.calls.kernel] == [3, 3, 2]
    assert [call.meta.scheduler_metadata for call in env.calls.kernel] == [
        "sched3",
        "sched3",
        "sched1",
    ]
    assert len(env.calls.metadata) == 1  # only the unseen chunk size 2
    assert env.metadata.fp8_extra_metadata.chunk_scheduler_metadata[2] == "sched1"
    assert len(out.writes) == 3
    assert not env.calls.filter


@pytest.mark.parametrize(
    "ppu,gathered,has_attr",
    [(False, True, True), (True, False, True), (True, False, False)],
)
def test_wrapper_delegates_outside_ppu_gathered_steps(ppu, gathered, has_attr):
    calls = []
    namespace = {
        "current_platform": SimpleNamespace(is_ppu=lambda: ppu),
        "_upstream_forward_fp8_kv_mixed_batch": lambda *a: calls.append(("up", a))
        or "upstream",
        "_gathered_mixed_batch_body": lambda *a: calls.append(("body", a)) or "body",
    }
    wrapper = function(PATCH, "forward_fp8_kv_mixed_batch", namespace)
    metadata = SimpleNamespace(kv_gathered=gathered) if has_attr else SimpleNamespace()
    args = ("self", "q", "cache", "topk", metadata, None)
    assert wrapper(*args) == "upstream"
    assert calls == [("up", args)]


def test_wrapper_routes_ppu_gathered_steps_to_the_copied_body():
    calls = []
    namespace = {
        "current_platform": SimpleNamespace(is_ppu=lambda: True),
        "_upstream_forward_fp8_kv_mixed_batch": lambda *a: calls.append("up"),
        "_gathered_mixed_batch_body": lambda *a: calls.append(("body", a)) or "body",
    }
    wrapper = function(PATCH, "forward_fp8_kv_mixed_batch", namespace)
    metadata = SimpleNamespace(kv_gathered=True)
    args = ("self", "q", "cache", "topk", metadata, "kernel_meta")
    assert wrapper(*args) == "body"
    assert calls == [("body", args)]


@pytest.mark.upstream_source
def test_copied_body_matches_pin_except_the_two_gathered_modifications(
    upstream_source_root,
):
    copied = definition(ROOT / PATCH, "_forward_fp8_kv_mixed_batch_gathered_body")
    original = definition(
        upstream_source_root / UPSTREAM,
        "FlashMLASparseImpl._forward_fp8_kv_mixed_batch",
    )
    copied.name = original.name
    copied.decorator_list = original.decorator_list = []
    # The copy is dedented to module level; compare cleaned docstrings.
    for node in (copied, original):
        node.body[0].value.value = ast.get_docstring(node, clean=True)

    class Revert(ast.NodeTransformer):
        def visit_If(self, node):
            self.generic_visit(node)
            test = ast.unparse(node.test)
            if test == "self.dcp_world_size > 1 and (not attn_metadata.kv_gathered)":
                node.test = ast.parse("self.dcp_world_size > 1", mode="eval").body
                return node
            if test == "attn_metadata.kv_gathered":
                return None  # the inserted early return
            return node

    assert ast.dump(Revert().visit(copied)) == ast.dump(original)
