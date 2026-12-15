# SPDX-License-Identifier: Apache-2.0
"""Kimi K3.1 DCP ShardQ wiring: the pin must already carry the indexer-side
gather plumbing (the PPU indexer runs the upstream op body), and the SAIL
insert kernel must keep the slot=-1 / sectioned-scale contract the push
kernel relies on. If a pin check fails, the missing segment needs a surgical
SAIL patch before DCP ShardQ can serve K3.1.
"""

from __future__ import annotations

import ast

import pytest

from tests.support.source import ROOT, definition

INDEXER_OP = "vllm/model_executor/layers/sparse_attn_indexer.py"
KIMI_DSA = "vllm/models/kimi_k3/nvidia/dsa.py"
MLA_INDEXER = "vllm/v1/attention/backends/mla/indexer.py"
KIMI_INSERT = "vllm_sail/patch/enhancement/models/kimi_k3_dsa_indexer.py"
PUSH_KERNEL = "vllm_sail/attention/ops/dcp_shardq_push.py"


def attribute_names(node):
    return {n.attr for n in ast.walk(node) if isinstance(n, ast.Attribute)}


@pytest.mark.upstream_source
def test_pin_indexer_op_consumes_the_gathered_context(upstream_source_root):
    op = definition(upstream_source_root / INDEXER_OP, "sparse_attn_indexer")
    attrs = attribute_names(op)
    missing = {
        "gather",
        "indexer_chunks",
        "gather_indices",
        "shardq_gather_indices",
    } - attrs
    assert not missing, (
        f"pin's sparse_attn_indexer op lacks DCP ShardQ wiring {missing}; "
        "add a surgical SAIL patch for the missing segment"
    )
    names = {n.id for n in ast.walk(op) if isinstance(n, ast.Name)}
    assert "dcp_shardq_context" in names
    definition(upstream_source_root / INDEXER_OP, "dcp_shardq_context")


@pytest.mark.upstream_source
def test_pin_kimi_dsa_wires_the_shardq_indexer_cache(upstream_source_root):
    tree = ast.parse((upstream_source_root / KIMI_DSA).read_text())
    functions = {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
    assert "_shardq_indexer_rows" in functions, (
        "pin's Kimi K3 DSA lacks _shardq_indexer_rows; the fused insert would "
        "norm/quant rows the rank does not own"
    )
    attrs = attribute_names(tree)
    missing = {"use_shardq", "shardq_layer_name", "shardq_index_entry_bytes"} - attrs
    assert not missing, f"pin's Kimi K3 DSA lacks ShardQ cache wiring {missing}"


@pytest.mark.upstream_source
def test_pin_indexer_metadata_carries_gather_indices(upstream_source_root):
    prefill = definition(
        upstream_source_root / MLA_INDEXER, "DeepseekV32IndexerPrefillMetadata"
    )
    fields = {
        n.target.id
        for n in ast.walk(prefill)
        if isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name)
    }
    assert "shardq_gather_indices" in fields
    builder = definition(
        upstream_source_root / MLA_INDEXER, "DeepseekV32IndexerMetadataBuilder.build"
    )
    names = {n.id for n in ast.walk(builder) if isinstance(n, ast.Name)}
    assert "shardq_gather_indices" in names and "upload_shardq_indices" in names


def test_sail_insert_skips_slotless_rows_and_writes_sectioned_scales():
    """Under DCP the insert sees slot=-1 for tokens owned by another rank;
    the 4B scales live in their own section after the block's value rows —
    the same layout the push kernel copies section by section."""
    insert = definition(ROOT / KIMI_INSERT, "_index_k_insert")
    guards = [
        n
        for n in ast.walk(insert)
        if isinstance(n, ast.If) and ast.unparse(n.test) == "slot >= 0"
    ]
    assert guards, "insert must skip slot=-1 rows (DCP tokens of other ranks)"
    slot_loads = [
        n
        for n in ast.walk(insert)
        if isinstance(n, ast.Call)
        and ast.unparse(n.func) == "tl.load"
        and any(ast.unparse(k.value) == "-1" for k in n.keywords if k.arg == "other")
    ]
    assert slot_loads, "out-of-range slot loads must default to -1"
    scale_offsets = [
        ast.unparse(n.value)
        for n in ast.walk(insert)
        if isinstance(n, ast.Assign)
        and any(ast.unparse(t) == "scale_byte" for t in n.targets)
    ]
    assert scale_offsets == [
        "block_start + cache_block_size * HEAD_DIM + block_off * 4"
    ]


def test_push_kernel_scale_section_matches_the_insert_layout():
    """The push kernel's trailing-scale section offset must be the same
    sectioned layout the insert writes: one page of values, then 4B scales."""
    kernel = definition(ROOT / PUSH_KERNEL, "_dcp_context_push_kernel")
    section_args = [
        ast.unparse(arg)
        for node in ast.walk(kernel)
        if isinstance(node, ast.Call) and ast.unparse(node.func) == "_copy_section"
        for arg in node.args[7:8]
    ]
    assert "64 * (INDEX_BYTES - 4)" in section_args
