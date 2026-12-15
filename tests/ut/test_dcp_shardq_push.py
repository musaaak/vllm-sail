# SPDX-License-Identifier: Apache-2.0
"""DCP ShardQ push: host marshalling, warmup, routing and byte-movement oracle.

The Triton kernel runs here under a numpy interpreter of the ``tl`` subset it
uses, against an independent per-token oracle of the interleave-1 push spec.
No torch, vLLM or device is imported.
"""

from __future__ import annotations

import ast
import functools
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from tests.support.modules import load_patch
from tests.support.source import ROOT, definition

KERNEL = "vllm_sail/attention/ops/dcp_shardq_push.py"
PATCH = "vllm_sail/patch/enhancement/attention/dcp_shardq.py"
UPSTREAM_CONTEXT = "vllm/v1/attention/ops/dcp_shardq/context.py"
CONTEXT = "vllm.v1.attention.ops.dcp_shardq.context"


def cdiv(a, b):
    return (a + b - 1) // b


# ---------------------------------------------------------------------------
# Fake tensors / recording triton for the host wrapper
# ---------------------------------------------------------------------------


class FakeTensor:
    def __init__(self, shape, ptr=0):
        self.shape = tuple(shape)
        self._ptr = ptr

    def stride(self, i):
        stride = 1
        for dim in self.shape[i + 1 :]:
            stride *= dim
        return stride

    def element_size(self):
        return 1

    def data_ptr(self):
        return self._ptr


class Recorder:
    def __init__(self):
        self.launches = []

    def __getitem__(self, grid):
        def run(*args, **kwargs):
            self.launches.append((grid, args, kwargs))

        return run


@pytest.fixture
def recorded(modules):
    rec = Recorder()
    modules(
        "vllm.triton_utils",
        tl=SimpleNamespace(constexpr="constexpr"),
        triton=SimpleNamespace(jit=lambda fn: rec),
    )
    ptrs = iter(range(0x10000, 0x100000, 0x1000))

    def zeros(shape, dtype=None, device=None):
        return FakeTensor((shape,) if isinstance(shape, int) else shape, next(ptrs))

    def full(shape, fill, dtype=None, device=None):
        return FakeTensor(shape, fill if isinstance(fill, int) else next(ptrs))

    modules(
        "torch",
        zeros=zeros,
        full=full,
        int32="int32",
        int64="int64",
        uint8="uint8",
        accelerator=SimpleNamespace(current_device_index=lambda: 0),
    )
    modules("vllm.v1.attention.ops.dcp_shardq", PAGE_TOKENS=64)
    mod = load_patch(KERNEL)
    return SimpleNamespace(mod=mod, rec=rec)


def push_kwargs(**overrides):
    kwargs = dict(
        mla_cache=FakeTensor((4, 128, 656)),
        mla_block_table=FakeTensor((3, 2)),
        index_cache=FakeTensor((6, 64, 132)),
        index_block_table=FakeTensor((3, 3)),
        seq_lens=FakeTensor((3,)),
        query_start_loc=FakeTensor((4,)),
        dst_block_table=FakeTensor((3, 10)),
        max_local_pages=3,
        dst_addrs=FakeTensor((4,)),
        dst_index_offset=8448,
        rank=2,
    )
    kwargs.update(overrides)
    return kwargs


def test_host_wrapper_marshals_the_upstream_contract(recorded):
    kwargs = push_kwargs()
    recorded.mod.DCP_SHARDQ_PUSH_KERNEL(**kwargs)
    (grid, args, constexprs) = recorded.rec.launches[0]
    assert grid == (3 * 8, 3)
    assert args[0] is kwargs["mla_cache"]
    assert args[1] == 128 * 656  # mla block stride
    assert args[2] == 2  # mla pages per block
    assert args[3] is kwargs["mla_block_table"]
    assert args[4] == 2  # mla block-table stride
    assert args[5] is kwargs["index_cache"]
    assert args[6] == 64 * 132
    assert args[7] is kwargs["index_block_table"]
    assert args[9] is kwargs["seq_lens"]
    assert args[10] is kwargs["query_start_loc"]
    assert args[11] is kwargs["dst_block_table"]
    assert args[13] is kwargs["dst_addrs"]
    assert args[14] == 8448 and args[15] == 2
    assert constexprs == dict(WORLD=4, MLA_BYTES=656, INDEX_BYTES=132)


@pytest.mark.parametrize(
    "overrides",
    [
        dict(mla_cache=FakeTensor((4, 100, 132))),  # block not whole pages
        dict(index_cache=FakeTensor((6, 128, 68))),  # indexer block != one page
        dict(mla_cache=FakeTensor((4, 128, 650))),  # entry not 16B aligned
        dict(index_cache=FakeTensor((6, 64, 64))),  # values not 16B aligned
        dict(mla_cache=FakeTensor((4, 128, 132))),  # indexer entry is no MLA entry
    ],
)
def test_host_wrapper_keeps_the_layout_assertions(recorded, overrides):
    with pytest.raises(AssertionError):
        recorded.mod.DCP_SHARDQ_PUSH_KERNEL(**push_kwargs(**overrides))
    assert not recorded.rec.launches


def test_warmup_specializes_once_per_key_and_sizes_multi_page_workspaces(recorded):
    kernel = recorded.mod.DCP_SHARDQ_PUSH_KERNEL
    kernel.register_warmup(world=4, mla_token_bytes=656, index_token_bytes=132)
    kernel.register_warmup(world=4, mla_token_bytes=656, index_token_bytes=132)
    assert len(recorded.rec.launches) == 1
    grid, args, constexprs = recorded.rec.launches[0]
    assert grid == (8, 1)
    assert constexprs == dict(WORLD=4, MLA_BYTES=656, INDEX_BYTES=132)
    assert args[14] == 64 * 656  # one page: the whole MLA region precedes index
    assert args[15] == 0

    # 8 tokens per CTA * world 16 spans two 64-token pages.
    kernel.register_warmup(world=16, mla_token_bytes=656, index_token_bytes=132)
    assert len(recorded.rec.launches) == 2
    grid, args, constexprs = recorded.rec.launches[1]
    assert grid == (8, 1)
    assert constexprs["WORLD"] == 16
    assert args[14] == 2 * 64 * 656
    assert args[13].shape == (16,)


# ---------------------------------------------------------------------------
# numpy interpreter of the tl subset the push kernel uses
# ---------------------------------------------------------------------------

_PID = [0, 0]


class PointerType:
    def __init__(self, mem):
        self.mem = mem


class Val(np.ndarray):
    def to(self, dtype):
        if isinstance(dtype, PointerType):
            arr, offset = dtype.mem.resolve(int(self))
            return Ptr(arr, offset)
        return self.astype(dtype).view(Val)


class Ptr:
    def __init__(self, arr, base=0):
        self.arr, self.base = arr.reshape(-1), base

    def __add__(self, offs):
        return View(self, offs)


class View:
    def __init__(self, ptr, offs):
        self.ptr, self.offs = ptr, offs

    def __add__(self, more):
        return View(self.ptr, self.offs + more)


class Mem:
    def __init__(self):
        self.buffers = {}
        self.next_addr = 0x100000

    def alloc(self, arr):
        addr = self.next_addr
        self.next_addr += arr.nbytes + 64
        # Kernel pointer arithmetic is flat; keep a contiguous flat view so
        # stores land in the caller's (possibly 2-D) array.
        self.buffers[addr] = arr.reshape(-1)
        return addr

    def resolve(self, addr):
        for base, arr in self.buffers.items():
            if base <= addr < base + arr.nbytes:
                return arr, addr - base
        raise AssertionError(f"unmapped peer address {addr:#x}")


class EmulatedKernel:
    def __init__(self, fn):
        self.fn = fn

    def __call__(self, *args, **kwargs):
        return self.fn(*args, **kwargs)

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            for x in range(grid[0]):
                for y in range(grid[1]):
                    _PID[:] = (x, y)
                    self.fn(*args, **kwargs)

        return launch


@pytest.fixture
def emulated(modules):
    mem = Mem()

    def load(view, mask=None, other=0):
        arr, base = view.ptr.arr, view.ptr.base
        idx = base + view.offs
        if mask is None:
            return np.asarray(arr[idx]).view(Val)
        idx = np.broadcast_to(idx, mask.shape)
        safe = np.where(mask, idx, 0)
        return np.where(mask, arr[safe], other).view(Val)

    def store(view, vals, mask=None):
        arr, base = view.ptr.arr, view.ptr.base
        idx = base + view.offs
        if mask is None:
            arr[idx] = vals
            return
        idx = np.broadcast_to(idx, mask.shape)
        arr[idx[mask]] = np.broadcast_to(vals, mask.shape)[mask]

    tl = SimpleNamespace(
        program_id=lambda axis: _PID[axis],
        arange=lambda a, b: np.arange(a, b, dtype=np.int64).view(Val),
        load=load,
        store=store,
        maximum=np.maximum,
        minimum=np.minimum,
        static_range=range,
        int64=np.int64,
        uint8=np.uint8,
        pointer_type=lambda dtype: PointerType(mem),
        constexpr="constexpr",
    )
    modules("vllm.triton_utils", tl=tl, triton=SimpleNamespace(jit=EmulatedKernel))
    modules("torch")
    modules("vllm.v1.attention.ops.dcp_shardq", PAGE_TOKENS=64)
    mod = load_patch(KERNEL)
    return SimpleNamespace(mod=mod, mem=mem)


def _run_push_case(
    em, *, world, mla_bytes, index_bytes, block_tokens, seq_lens, query_lens
):
    """Run the kernel for every rank and compare every peer workspace against
    an independent per-token oracle of the interleave-1 push spec."""
    mem = em.mem
    num_reqs = len(seq_lens)
    pages_per_block = block_tokens // 64
    max_local_pages = max(cdiv(cdiv(s, world), 64) for s in seq_lens)

    mla_arrs, index_arrs, mla_bts, index_bts = [], [], [], []
    for rank in range(world):
        mla_blocks = [cdiv(cdiv(s, world), block_tokens) for s in seq_lens]
        index_blocks = [cdiv(cdiv(s, world), 64) for s in seq_lens]
        mla_arr = (
            (
                np.arange(sum(mla_blocks) * block_tokens * mla_bytes) * 37
                + rank * 101
                + 11
            )
            % 256
        ).astype(np.uint8)
        index_arr = (
            (np.arange(sum(index_blocks) * 64 * index_bytes) * 53 + rank * 71 + 23)
            % 256
        ).astype(np.uint8)
        mem.alloc(mla_arr)
        mem.alloc(index_arr)
        mla_arrs.append(mla_arr)
        index_arrs.append(index_arr)
        mla_bt = np.zeros((num_reqs, max(mla_blocks)), np.int32)
        index_bt = np.zeros((num_reqs, max(index_blocks)), np.int32)
        mla_base = index_base = 0
        for req in range(num_reqs):
            mla_bt[req, : mla_blocks[req]] = np.arange(
                mla_base, mla_base + mla_blocks[req]
            )
            index_bt[req, : index_blocks[req]] = np.arange(
                index_base, index_base + index_blocks[req]
            )
            mla_base += mla_blocks[req]
            index_base += index_blocks[req]
        mem.alloc(mla_bt)
        mem.alloc(index_bt)
        mla_bts.append(mla_bt)
        index_bts.append(index_bt)

    seq_arr = np.array(seq_lens, np.int32)
    qsl_arr = np.zeros(num_reqs + 1, np.int32)
    qsl_arr[1:] = np.cumsum(query_lens)
    mem.alloc(seq_arr)
    mem.alloc(qsl_arr)

    workspace_pages = [cdiv(s, 64) for s in seq_lens]
    total_pages = sum(workspace_pages)
    index_offset = total_pages * 64 * mla_bytes
    ws_bytes = total_pages * 64 * (mla_bytes + index_bytes)
    workspaces, ws_addrs = [], []
    for _ in range(world):
        ws = np.full(ws_bytes, 0xEE, np.uint8)
        ws_addrs.append(mem.alloc(ws))
        workspaces.append(ws)
    dst_bt = np.zeros((num_reqs, max(workspace_pages)), np.int32)
    base = 0
    for req, pages in enumerate(workspace_pages):
        dst_bt[req, 0] = base
        base += pages
    mem.alloc(dst_bt)
    addrs = np.array(ws_addrs, np.int64)
    mem.alloc(addrs)

    kernel = em.mod._dcp_context_push_kernel
    grid = (max_local_pages * 8, num_reqs)
    for rank in range(world):
        kernel[grid](
            Ptr(mla_arrs[rank]),
            block_tokens * mla_bytes,
            pages_per_block,
            Ptr(mla_bts[rank]),
            mla_bts[rank].shape[1],
            Ptr(index_arrs[rank]),
            64 * index_bytes,
            Ptr(index_bts[rank]),
            index_bts[rank].shape[1],
            Ptr(seq_arr),
            Ptr(qsl_arr),
            Ptr(dst_bt),
            dst_bt.shape[1],
            Ptr(addrs),
            index_offset,
            rank,
            WORLD=world,
            MLA_BYTES=mla_bytes,
            INDEX_BYTES=index_bytes,
        )

    # Oracle: iterate global tokens; the owner rank and local position follow
    # from interleave 1 alone, independent of the kernel's CTA/page arithmetic.
    expected = np.full(ws_bytes, 0xEE, np.uint8)
    for req, (seq_len, query_len) in enumerate(zip(seq_lens, query_lens, strict=False)):
        context_len = seq_len - query_len
        for token in range(seq_len):
            rank, local = token % world, token // world
            page = int(dst_bt[req, 0]) + token // 64
            slot = token % 64
            ib = int(index_bts[rank][req, local // 64])
            src = index_arrs[rank]
            soff = ib * 64 * index_bytes + (local % 64) * (index_bytes - 4)
            doff = index_offset + page * 64 * index_bytes + slot * (index_bytes - 4)
            expected[doff : doff + index_bytes - 4] = src[soff : soff + index_bytes - 4]
            soff = ib * 64 * index_bytes + 64 * (index_bytes - 4) + (local % 64) * 4
            doff = (
                index_offset
                + page * 64 * index_bytes
                + 64 * (index_bytes - 4)
                + slot * 4
            )
            expected[doff : doff + 4] = src[soff : soff + 4]
            if token < context_len:
                mb = int(mla_bts[rank][req, local // block_tokens])
                src = mla_arrs[rank]
                soff = (
                    mb * block_tokens * mla_bytes + (local % block_tokens) * mla_bytes
                )
                doff = page * 64 * mla_bytes + slot * mla_bytes
                expected[doff : doff + mla_bytes] = src[soff : soff + mla_bytes]
    for ws in workspaces:
        np.testing.assert_array_equal(ws, expected)


def test_push_matches_the_interleave1_oracle(emulated):
    # Multi-page MLA blocks, a decode-only request (no MLA push), a partial
    # trailing CTA and sequence lengths not divisible by the world size.
    _run_push_case(
        emulated,
        world=4,
        mla_bytes=656,
        index_bytes=132,
        block_tokens=128,
        seq_lens=[600, 130, 65],
        query_lens=[40, 130, 1],
    )


def test_push_matches_the_oracle_single_page_blocks(emulated):
    _run_push_case(
        emulated,
        world=2,
        mla_bytes=576,
        index_bytes=68,
        block_tokens=64,
        seq_lens=[70, 9],
        query_lens=[70, 5],
    )


# ---------------------------------------------------------------------------
# Context patches: push routing and planner warmup binding
# ---------------------------------------------------------------------------


@pytest.fixture
def context_patch(modules):
    state = SimpleNamespace(ppu=True)
    calls = SimpleNamespace(push=[], planner=[], kernel=[], warmup=[], warnings=[])

    class DcpShardQContext:
        def push(self, *args):
            calls.push.append(args)

    def make_planner(spec, mla_layer, device):
        calls.planner.append((spec, mla_layer, device))
        return "upstream-plan"

    class Kernel:
        def __call__(self, **kwargs):
            calls.kernel.append(kwargs)

        def register_warmup(self, **kwargs):
            calls.warmup.append(kwargs)

    context = modules(
        CONTEXT,
        DcpShardQContext=DcpShardQContext,
        make_dcp_shardq_planner=make_planner,
    )
    modules(
        "vllm.platforms",
        current_platform=SimpleNamespace(is_ppu=lambda: state.ppu),
    )
    modules("torch")
    modules("vllm_sail.attention.ops.dcp_shardq_push", DCP_SHARDQ_PUSH_KERNEL=Kernel())
    load_patch(PATCH)
    return SimpleNamespace(state=state, calls=calls, context=context, modules=modules)


def make_context_instance(**overrides):
    attrs = dict(
        max_local_pages=2,
        num_decodes=1,
        seq_lens="seq_lens",
        query_start_loc="query_start_loc",
        block_table=[10, 11, 12],
        _index_offset=999,
        rank=2,
    )
    attrs.update(overrides)
    return SimpleNamespace(**attrs)


def test_push_routes_to_the_sail_kernel_with_upstream_marshalling(context_patch):
    ctx = make_context_instance()
    args = ("mla_cache", [20, 21, 22], "index_cache", [30, 31, 32], "dst_addrs")
    context_patch.context.DcpShardQContext.push(ctx, *args)
    assert not context_patch.calls.push
    (kwargs,) = context_patch.calls.kernel
    assert kwargs == dict(
        mla_cache="mla_cache",
        mla_block_table=[21, 22],
        index_cache="index_cache",
        index_block_table=[31, 32],
        seq_lens="seq_lens",
        query_start_loc="query_start_loc",
        dst_block_table=[11, 12],
        max_local_pages=2,
        dst_addrs="dst_addrs",
        dst_index_offset=999,
        rank=2,
    )


def test_push_without_local_pages_is_a_noop(context_patch):
    ctx = make_context_instance(max_local_pages=0)
    context_patch.context.DcpShardQContext.push(
        ctx, "mla_cache", [20], "index_cache", [30], "dst_addrs"
    )
    assert not context_patch.calls.kernel and not context_patch.calls.push


def test_push_delegates_verbatim_off_ppu(context_patch):
    context_patch.state.ppu = False
    ctx = make_context_instance()
    args = ("mla_cache", [20, 21, 22], "index_cache", [30, 31, 32], "dst_addrs")
    context_patch.context.DcpShardQContext.push(ctx, *args)
    assert context_patch.calls.push == [args]
    assert not context_patch.calls.kernel


def planner_globals(context_patch, token_bytes):
    def build_stub(**kwargs):
        return kwargs

    context_patch.modules(
        CONTEXT,
        _token_bytes=lambda spec, layer: token_bytes,
        logger=SimpleNamespace(
            warning_once=lambda msg: context_patch.calls.warnings.append(msg)
        ),
        get_dcp_group=lambda: SimpleNamespace(world_size=4, rank_in_group=1),
        partial=functools.partial,
        build_dcp_shardq_context=build_stub,
        workspace_pages=lambda cfg: 7,
        get_max_prefill_buffer_size=lambda cfg: 2048,
        envs=SimpleNamespace(VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=32),
    )
    return build_stub


def test_planner_binds_the_sail_warmup_and_never_imports_gather(context_patch):
    build_stub = planner_globals(context_patch, (656, 132))
    layer = SimpleNamespace(_vllm_config=object())
    device = object()
    plan = context_patch.context.make_dcp_shardq_planner("spec", layer, device)
    assert plan.func is build_stub
    assert plan.args == ()
    assert plan.keywords == dict(
        mla_token_bytes=656,
        index_token_bytes=132,
        max_pages=7,
        max_indexer_keys=2048,
        max_logits_bytes=32 * 1024 * 1024,
        world=4,
        rank=1,
        device=device,
    )
    assert context_patch.calls.warmup == [
        dict(world=4, mla_token_bytes=656, index_token_bytes=132)
    ]
    assert "vllm.v1.attention.ops.dcp_shardq.gather" not in sys.modules


def test_planner_ineligible_cache_warns_and_returns_none(context_patch):
    planner_globals(context_patch, (0, 0))
    plan = context_patch.context.make_dcp_shardq_planner(
        "spec", SimpleNamespace(_vllm_config=None), object()
    )
    assert plan is None
    assert len(context_patch.calls.warnings) == 1
    assert not context_patch.calls.warmup


def test_planner_delegates_verbatim_off_ppu(context_patch):
    context_patch.state.ppu = False
    planner_globals(context_patch, (656, 132))
    assert (
        context_patch.context.make_dcp_shardq_planner("spec", "layer", "device")
        == "upstream-plan"
    )
    assert not context_patch.calls.warmup


# ---------------------------------------------------------------------------
# Pin drift guards (require VLLM_SOURCE_ROOT)
# ---------------------------------------------------------------------------


def _swap_import(node, replacement):
    class Swap(ast.NodeTransformer):
        def visit_ImportFrom(self, inner):
            return replacement

    return Swap().visit(node)


@pytest.mark.upstream_source
def test_planner_body_matches_pin_except_the_kernel_import(upstream_source_root):
    copied = definition(ROOT / PATCH, "_make_dcp_shardq_planner_body")
    original = definition(
        upstream_source_root / UPSTREAM_CONTEXT, "make_dcp_shardq_planner"
    )
    copied.name = original.name
    upstream_import = next(
        n for n in ast.walk(original) if isinstance(n, ast.ImportFrom)
    )
    copied = _swap_import(copied, upstream_import)
    assert ast.dump(copied) == ast.dump(original)


@pytest.mark.upstream_source
def test_push_marshalling_matches_pin_except_the_kernel_import(upstream_source_root):
    wrapper = definition(ROOT / PATCH, "push")
    copied = next(
        n
        for n in wrapper.body
        if isinstance(n, ast.If) and ast.unparse(n.test) == "self.max_local_pages"
    )
    original = definition(
        upstream_source_root / UPSTREAM_CONTEXT, "DcpShardQContext.push"
    )
    expected = next(
        n
        for n in original.body
        if isinstance(n, ast.If) and ast.unparse(n.test) == "self.max_local_pages"
    )
    upstream_import = next(
        n for n in ast.walk(expected) if isinstance(n, ast.ImportFrom)
    )
    assert ast.dump(_swap_import(copied, upstream_import)) == ast.dump(expected)


@pytest.mark.upstream_source
def test_token_bytes_eligibility_gate(upstream_source_root):
    """Double-run the pin's eligibility gate: INT8 132B and fp8 68B entries
    pass (bytes % 16 == 4), a 64B indexer entry and non-page blocks do not."""
    node = definition(upstream_source_root / UPSTREAM_CONTEXT, "_token_bytes")
    node.decorator_list = []
    module = ast.Module(
        body=[
            ast.ImportFrom(
                module="__future__", names=[ast.alias(name="annotations")], level=0
            ),
            node,
        ],
        type_ignores=[],
    )

    class MLAAttentionSpec:
        pass

    namespace = {
        "MLAAttentionSpec": MLAAttentionSpec,
        "get_dtype_size": lambda dtype: dtype.itemsize,
        "PAGE_TOKENS": 64,
        "INDEX_SCALE_BYTES": 4,
    }
    exec(compile(ast.fix_missing_locations(module), "<pin>", "exec"), namespace)
    token_bytes = namespace["_token_bytes"]

    def spec(block_size=128, itemsize=1, state_bytes=656):
        instance = MLAAttentionSpec()
        instance.block_size = block_size
        instance.dtype = SimpleNamespace(itemsize=itemsize)
        instance.state_content_size_bytes = state_bytes
        return instance

    layer = SimpleNamespace(shardq_index_entry_bytes=68)
    assert token_bytes(spec(), layer) == (656, 68)
    layer.shardq_index_entry_bytes = 132
    assert token_bytes(spec(), layer) == (656, 132)
    layer.shardq_index_entry_bytes = 64
    assert token_bytes(spec(), layer) == (0, 0)
    layer.shardq_index_entry_bytes = 68
    assert token_bytes(spec(block_size=96), layer) == (0, 0)
    assert token_bytes(spec(itemsize=2), layer) == (0, 0)
    assert token_bytes(object(), layer) == (0, 0)
