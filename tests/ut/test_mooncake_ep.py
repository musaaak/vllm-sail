# SPDX-License-Identifier: Apache-2.0
"""MooncakeEP wiring, factory branch, and PPU LL transport contract (bare CPU).

Executes extracted bodies against boundary doubles only: no torch, no vLLM
import, no collectives. Device behavior is covered by the 8-card library test.
"""

from __future__ import annotations

import dataclasses
import sys
from types import SimpleNamespace as NS
from typing import Literal, get_args

import pytest

from tests.support.modules import load_patch
from tests.support.source import function

FACTORY = "vllm_sail/patch/enhancement/deepep.py"
WIRING = "vllm_sail/patch/enhancement/mooncake_ep.py"
MANAGER = "vllm_sail/distributed/device_communicators/mooncake_ep.py"
PREPARE = "vllm_sail/model_executor/layers/fused_moe/prepare_finalize/mooncake_ep.py"
PF_MODULE = "vllm_sail.model_executor.layers.fused_moe.prepare_finalize.mooncake_ep"

HIDDEN_CONSTANTS = {
    "MOONCAKE_EP_MIN_HIDDEN": 512,
    "MOONCAKE_EP_MAX_HIDDEN": 32768,
    "MOONCAKE_EP_HIDDEN_ALIGN": 128,
}


def test_wiring_metadata_shape():
    wiring = load_patch(WIRING)
    assert len(wiring.METADATA) == 6
    for entry in wiring.METADATA:
        assert isinstance(entry, tuple) and len(entry) == 3
        assert all(isinstance(part, str) and part for part in entry)
    targets = {entry[0] for entry in wiring.METADATA}
    assert targets == {
        "vllm.config.parallel.All2AllBackend",
        "vllm.model_executor.layers.fused_moe.config.MoEParallelConfig.use_mooncake_ep_kernels",
        "vllm.model_executor.layers.fused_moe.config.FusedMoEConfig.use_mooncake_ep_kernels",
        "vllm.config.parallel.ParallelConfig.use_batched_dp_moe",
        "vllm.model_executor.layers.fused_moe.config.FusedMoEConfig.activation_format",
        "vllm.distributed.device_communicators.cuda_communicator.CudaCommunicator.__init__",
    }


def test_env_defaults_and_aliases(monkeypatch):
    from vllm_sail import envs

    for name in (
        "VLLM_SAIL_MOONCAKE_EP_RECV_HOOK",
        "VLLM_PPU_MOONCAKE_EP_RECV_HOOK",
        "VLLM_SAIL_MOONCAKE_EP_BUFFER_MB",
        "VLLM_PPU_MOONCAKE_EP_BUFFER_MB",
    ):
        monkeypatch.delenv(name, raising=False)
    assert envs.VLLM_SAIL_MOONCAKE_EP_RECV_HOOK is False
    assert envs.VLLM_SAIL_MOONCAKE_EP_BUFFER_MB == 0
    monkeypatch.setenv("VLLM_PPU_MOONCAKE_EP_RECV_HOOK", "1")
    assert envs.VLLM_SAIL_MOONCAKE_EP_RECV_HOOK is True
    monkeypatch.setenv("VLLM_SAIL_MOONCAKE_EP_RECV_HOOK", "0")
    assert envs.VLLM_SAIL_MOONCAKE_EP_RECV_HOOK is False
    monkeypatch.setenv("VLLM_SAIL_MOONCAKE_EP_BUFFER_MB", "256")
    assert envs.VLLM_SAIL_MOONCAKE_EP_BUFFER_MB == 256
    monkeypatch.setenv("VLLM_SAIL_MOONCAKE_EP_BUFFER_MB", "0")
    with pytest.raises(ValueError, match="positive"):
        _ = envs.VLLM_SAIL_MOONCAKE_EP_BUFFER_MB


def _mooncake_moe():
    return NS(
        moe_parallel_config=NS(use_passthrough_all2all=False, use_all2all_kernels=True),
        use_deepep_ht_kernels=False,
        use_deepep_ll_kernels=False,
        use_deepep_v2_kernels=False,
        use_moonep_kernels=False,
        use_mori_epv2_kernels=False,
        use_mori_epv1_kernels=False,
        use_fi_nvl_two_sided_kernels=False,
        use_fi_nvl_one_sided_kernels=False,
        use_alltoall_batched_kernels=False,
        use_ag_rs_all2all_kernels=False,
        use_mooncake_ep_kernels=True,
        max_num_tokens=128,
        hidden_dim=3584,
        num_experts=896,
        num_local_experts=112,
        experts_per_token=16,
    )


def _load_factory(monkeypatch, pf_cls):
    monkeypatch.setitem(sys.modules, PF_MODULE, NS(MooncakeEPPrepareAndFinalize=pf_cls))
    return function(
        FACTORY,
        "_maybe_make_prepare_finalize_body",
        {"current_platform": NS(is_ppu=lambda: True, is_xpu=lambda: False)},
    )


def test_factory_mooncake_branch_uses_ll_handle_and_bf16(monkeypatch):
    calls, constructed = [], []
    handle = object()
    mask = object()

    class PF:
        def __init__(self, buffer, **kwargs):
            constructed.append((buffer, kwargs))

    manager = NS(
        world_size=8,
        active_ranks=mask,
        get_handle=lambda args: calls.append(args) or handle,
    )
    factory = _load_factory(monkeypatch, PF)
    result = factory(_mooncake_moe(), None, all2all_manager=manager)
    assert isinstance(result, PF)
    assert calls == [
        dict(
            max_num_tokens_per_dp_rank=128,
            token_hidden_size=3584,
            num_ep_ranks=8,
            num_global_experts=896,
            num_local_experts=112,
        )
    ]
    assert constructed == [
        (
            handle,
            dict(
                active_ranks=mask,
                max_tokens_per_rank=128,
                num_dispatchers=8,
                use_fp8_dispatch=False,
            ),
        )
    ]


def test_factory_mooncake_branch_rejects_eplb(monkeypatch):
    calls = []
    manager = NS(world_size=8, get_handle=lambda args: calls.append(args))
    factory = _load_factory(monkeypatch, object)
    with pytest.raises(NotImplementedError, match="EPLB"):
        factory(
            _mooncake_moe(),
            None,
            routing_tables=(object(), object(), object()),
            all2all_manager=manager,
        )
    assert calls == []


@pytest.mark.parametrize(
    "hidden,expected", [(3584, 3584), (3000, 3072), (100, 512), (32768, 32768)]
)
def test_roundup_aligns_and_clamps(hidden, expected):
    roundup = function(
        PREPARE,
        "MooncakeEPPrepareAndFinalize.maybe_roundup_layer_hidden_size",
        dict(HIDDEN_CONSTANTS),
    )
    assert roundup(hidden) == expected


def test_roundup_rejects_oversized_hidden():
    roundup = function(
        PREPARE,
        "MooncakeEPPrepareAndFinalize.maybe_roundup_layer_hidden_size",
        dict(HIDDEN_CONSTANTS),
    )
    with pytest.raises(ValueError, match="maximum supported"):
        roundup(40000)


@pytest.mark.parametrize("ppu", [False, True])
@pytest.mark.parametrize("mooncake", [False, True])
def test_roundup_wrapper_dispatch(monkeypatch, ppu, mooncake):
    sentinel = object()
    upstream_calls = []

    class PF:
        @staticmethod
        def maybe_roundup_layer_hidden_size(hidden):
            return sentinel

    monkeypatch.setitem(sys.modules, PF_MODULE, NS(MooncakeEPPrepareAndFinalize=PF))
    wrapper = function(
        FACTORY,
        "maybe_roundup_layer_hidden_size",
        {
            "current_platform": NS(is_ppu=lambda: ppu),
            "_upstream_roundup": lambda *args: (
                upstream_calls.append(args) or "upstream"
            ),
        },
    )
    config = NS(use_deepep_ll_kernels=False, use_mooncake_ep_kernels=mooncake)
    result = wrapper(3584, "bf16", config)
    if ppu and mooncake:
        assert result is sentinel
        assert upstream_calls == []
    else:
        assert result == "upstream"
        assert upstream_calls == [(3584, "bf16", config)]


@pytest.mark.parametrize("override_mb", [0, 256])
def test_manager_handle_kwargs(monkeypatch, override_mb):
    hint_calls = []
    group = object()

    def hint(**kwargs):
        hint_calls.append(kwargs)
        return 3405789312

    monkeypatch.setitem(
        sys.modules,
        "mooncake.mooncake_ep_buffer",
        NS(Buffer=NS(get_ep_buffer_size_hint=staticmethod(hint))),
    )
    make = function(
        MANAGER,
        "MooncakeEPAll2AllManager._make_all2all_kwargs",
        {
            "ppu_envs": NS(VLLM_SAIL_MOONCAKE_EP_BUFFER_MB=override_mb),
            **HIDDEN_CONSTANTS,
        },
    )
    result = make(
        NS(cpu_group=group),
        max_num_tokens_per_dp_rank=128,
        token_hidden_size=3584,
        num_ep_ranks=8,
        num_global_experts=896,
        num_local_experts=112,
    )
    assert hint_calls == [
        dict(
            num_max_dispatch_tokens_per_rank=128,
            hidden=3584,
            num_ranks=8,
            num_experts=896,
        )
    ]
    if override_mb:
        assert result == dict(group=group, num_ep_buffer_bytes=256 * 1024 * 1024)
    else:
        assert result == dict(group=group, num_ep_buffer_bytes=3405789312)


@pytest.mark.parametrize(
    "experts,hidden", [(897, 3584), (896, 3000), (896, 256), (896, 40000)]
)
def test_manager_rejects_invalid_geometry(monkeypatch, experts, hidden):
    monkeypatch.setitem(
        sys.modules,
        "mooncake.mooncake_ep_buffer",
        NS(Buffer=NS(get_ep_buffer_size_hint=staticmethod(lambda **kw: 1))),
    )
    make = function(
        MANAGER,
        "MooncakeEPAll2AllManager._make_all2all_kwargs",
        {
            "ppu_envs": NS(VLLM_SAIL_MOONCAKE_EP_BUFFER_MB=0),
            **HIDDEN_CONSTANTS,
        },
    )
    with pytest.raises(ValueError):
        make(
            NS(cpu_group=object()),
            max_num_tokens_per_dp_rank=128,
            token_hidden_size=hidden,
            num_ep_ranks=8,
            num_global_experts=experts,
            num_local_experts=experts // 8,
        )


def test_active_ranks_mask_built_once():
    ones_calls = []
    int32 = object()

    def ones(size, dtype=None, device=None):
        ones_calls.append((size, dtype, device))
        return object()

    active_ranks = function(
        MANAGER,
        "MooncakeEPAll2AllManager.active_ranks",
        {"torch": NS(ones=ones, int32=int32)},
    )
    manager = NS(world_size=8, _active_ranks=None)
    first = active_ranks(manager)
    second = active_ranks(manager)
    assert first is second
    assert ones_calls == [(8, int32, "cuda")]


class _FakeBuffer:
    def __init__(self):
        self.dispatch_calls = []
        self.combine_calls = []
        self.handle = object()
        self.wait = lambda: None
        self.hook = lambda: None

    def dispatch(self, *args, **kwargs):
        self.dispatch_calls.append((args, kwargs))
        return (
            object(),
            object(),
            self.handle,
            NS(current_stream_wait=self.wait),
            self.hook,
        )

    def combine(self, *args, **kwargs):
        self.combine_calls.append((args, kwargs))
        return None, NS(current_stream_wait=self.wait), self.hook


def _prepare_self(buffer):
    return NS(
        buffer=buffer,
        active_ranks=object(),
        max_tokens_per_rank=128,
        use_fp8_dispatch=False,
        handles=[None, None],
        _map_global_to_physical_ids=lambda ids: ids,
        _receiver=lambda *args: "received",
    )


def _prepare_namespace(hook):
    bf16 = object()
    return {
        "torch": NS(bfloat16=bf16),
        "ppu_envs": NS(VLLM_SAIL_MOONCAKE_EP_RECV_HOOK=hook),
        "dbo_current_ubatch_id": lambda: 0,
        "MOONCAKE_EP_HIDDEN_ALIGN": 128,
    }, bf16


@pytest.mark.parametrize("hook", [False, True])
def test_prepare_async_ll_contract(hook):
    buffer = _FakeBuffer()
    namespace, bf16 = _prepare_namespace(hook)
    prepare_async = function(
        PREPARE, "MooncakeEPPrepareAndFinalize.prepare_async", namespace
    )
    pf = _prepare_self(buffer)
    a1 = NS(size=lambda dim: 3584, dtype=bf16, is_contiguous=lambda: True)
    topk_ids = NS(size=lambda dim: (128, 16))
    quant_config = NS(a1_scale=None, a2_scale=None)
    wait, receiver = prepare_async(
        pf, a1, object(), topk_ids, 896, None, False, quant_config
    )
    ((args, kwargs),) = buffer.dispatch_calls
    assert args == (a1, topk_ids, pf.active_ranks, 128, 896, -1)
    assert kwargs == dict(
        use_fp8=False,
        async_finish=not hook,
        return_recv_hook=hook,
    )
    assert pf.handles[0] is buffer.handle
    assert wait is (buffer.hook if hook else buffer.wait)
    assert receiver() == "received"


@pytest.mark.parametrize("dtype,hidden", [("fp16", 3584), ("bf16", 3000)])
def test_prepare_async_rejects_non_bf16_or_misaligned(dtype, hidden):
    buffer = _FakeBuffer()
    namespace, bf16 = _prepare_namespace(False)
    prepare_async = function(
        PREPARE, "MooncakeEPPrepareAndFinalize.prepare_async", namespace
    )
    pf = _prepare_self(buffer)
    a1 = NS(
        size=lambda dim: hidden,
        dtype=bf16 if dtype == "bf16" else object(),
        is_contiguous=lambda: True,
    )
    with pytest.raises(AssertionError):
        prepare_async(
            pf,
            a1,
            object(),
            object(),
            896,
            None,
            False,
            NS(a1_scale=None, a2_scale=None),
        )
    assert buffer.dispatch_calls == []


@pytest.mark.parametrize(
    "do_async,hook,async_finish,return_recv_hook",
    [
        (False, False, False, False),
        (False, True, False, False),
        (True, False, True, False),
        (True, True, False, True),
    ],
)
def test_finalize_async_mutual_exclusion(
    do_async, hook, async_finish, return_recv_hook
):
    buffer = _FakeBuffer()
    handle = object()
    mask = object()
    output = object()
    fused = object()
    weights = object()
    topk_ids = object()

    class Delegate:
        pass

    finalize = function(
        PREPARE,
        "MooncakeEPPrepareAndFinalize._finalize",
        {
            "torch": NS(ones_like=lambda t: "ones"),
            "ppu_envs": NS(VLLM_SAIL_MOONCAKE_EP_RECV_HOOK=hook),
            "dbo_current_ubatch_id": lambda: 0,
            "dbo_enabled": lambda: False,
            "dbo_maybe_run_recv_hook": lambda: None,
            "TopKWeightAndReduceDelegate": Delegate,
        },
    )
    pf = NS(
        buffer=buffer,
        active_ranks=mask,
        handles=[handle, None],
        _map_global_to_physical_ids=lambda ids: ids,
    )
    recv_hook, _ = finalize(
        pf, output, fused, weights, topk_ids, False, Delegate(), do_async
    )
    ((args, kwargs),) = buffer.combine_calls
    assert args == (fused, topk_ids, weights, mask, -1, handle)
    assert kwargs == dict(
        zero_copy=False,
        async_finish=async_finish,
        return_recv_hook=return_recv_hook,
        out=output,
    )
    if do_async and not hook:
        assert recv_hook is buffer.wait
    else:
        assert recv_hook is buffer.hook


def test_finalize_router_weight_on_input_uses_ones():
    buffer = _FakeBuffer()

    class Delegate:
        pass

    finalize = function(
        PREPARE,
        "MooncakeEPPrepareAndFinalize._finalize",
        {
            "torch": NS(ones_like=lambda t: "ones"),
            "ppu_envs": NS(VLLM_SAIL_MOONCAKE_EP_RECV_HOOK=False),
            "dbo_current_ubatch_id": lambda: 0,
            "dbo_enabled": lambda: False,
            "dbo_maybe_run_recv_hook": lambda: None,
            "TopKWeightAndReduceDelegate": Delegate,
        },
    )
    pf = NS(
        buffer=buffer,
        active_ranks=object(),
        handles=[object(), None],
        _map_global_to_physical_ids=lambda ids: ids,
    )
    finalize(pf, object(), object(), object(), object(), True, Delegate(), False)
    ((_, kwargs),) = buffer.combine_calls
    assert kwargs["out"] is not None
    ((args, _),) = buffer.combine_calls
    assert args[2] == "ones"


@pytest.mark.parametrize("block_shape", [[128, 128], [128, 64], None])
def test_do_quant_fp8_passthrough_only_for_1x128(block_shape):
    do_quant = function(
        PREPARE,
        "MooncakeEPPrepareAndFinalize._do_quant",
        {"MOONCAKE_EP_QUANT_BLOCK_SIZE": 128},
    )
    data, scales = object(), object()
    pf = NS(use_fp8_dispatch=True)
    if block_shape == [128, 128]:
        assert do_quant(pf, (data, scales), None, NS(block_shape=block_shape)) == (
            data,
            scales,
        )
    else:
        with pytest.raises(NotImplementedError, match="1x128"):
            do_quant(pf, (data, scales), None, NS(block_shape=block_shape))


def test_install_wires_backend_switches_and_manager(modules):
    wiring = load_patch(WIRING)

    @dataclasses.dataclass
    class ParallelConfig:
        all2all_backend: str = "naive"
        enable_expert_parallel: bool = False
        data_parallel_size: int = 1

        @property
        def use_batched_dp_moe(self):
            return False

    class FusedMoEConfig:
        @property
        def activation_format(self):
            return "orig-format"

    class MoEParallelConfig:
        pass

    batched_experts = object()
    modules(
        "vllm.logger",
        init_logger=lambda name: NS(warning=lambda *a, **k: None),
    )
    parallel = modules(
        "vllm.config.parallel",
        All2AllBackend=Literal["naive", "deepep_low_latency"],
        ParallelConfig=ParallelConfig,
    )
    modules(
        "vllm.model_executor.layers.fused_moe.config",
        MoEParallelConfig=MoEParallelConfig,
        FusedMoEConfig=FusedMoEConfig,
    )
    modules(
        "vllm.model_executor.layers.fused_moe.modular_kernel",
        FusedMoEActivationFormat=NS(BatchedExperts=batched_experts),
    )

    class OrigLLManager:
        pass

    class MoonManager:
        pass

    seen = []
    pc = ParallelConfig(
        all2all_backend="mooncake_ep", enable_expert_parallel=True, data_parallel_size=8
    )
    cfg = NS(parallel_config=pc)
    a2a = modules(
        "vllm.distributed.device_communicators.all2all",
        DeepEPLLAll2AllManager=OrigLLManager,
    )

    class CudaCommunicator:
        def __init__(self):
            seen.append((pc.all2all_backend, a2a.DeepEPLLAll2AllManager))

    modules(
        "vllm.distributed.device_communicators.cuda_communicator",
        CudaCommunicator=CudaCommunicator,
    )
    modules("vllm.config", get_current_vllm_config=lambda: cfg)
    modules("vllm.platforms", current_platform=NS(is_ppu=lambda: True))
    modules(
        "vllm_sail.distributed.device_communicators.mooncake_ep",
        MooncakeEPAll2AllManager=MoonManager,
    )

    wiring.install()

    assert "mooncake_ep" in get_args(parallel.All2AllBackend)

    mpc = MoEParallelConfig()
    mpc.use_all2all_kernels = True
    mpc.all2all_backend = "mooncake_ep"
    assert mpc.use_mooncake_ep_kernels is True
    mpc.all2all_backend = "naive"
    assert mpc.use_mooncake_ep_kernels is False

    fmc = FusedMoEConfig()
    fmc.moe_parallel_config = NS(use_mooncake_ep_kernels=True)
    assert fmc.activation_format is batched_experts
    fmc.moe_parallel_config = NS(use_mooncake_ep_kernels=False)
    assert fmc.activation_format == "orig-format"

    assert pc.use_batched_dp_moe is True
    assert ParallelConfig(all2all_backend="mooncake_ep").use_batched_dp_moe is False
    assert (
        ParallelConfig(
            all2all_backend="deepep_low_latency",
            enable_expert_parallel=True,
            data_parallel_size=8,
        ).use_batched_dp_moe
        is False
    )

    comm = CudaCommunicator()
    assert seen == [("deepep_low_latency", MoonManager)]
    assert pc.all2all_backend == "mooncake_ep"
    assert a2a.DeepEPLLAll2AllManager is OrigLLManager
    assert comm.all2all_backend == "mooncake_ep"

    pc.all2all_backend = "naive"
    CudaCommunicator()
    assert seen[-1] == ("naive", OrigLLManager)


def test_install_keeps_native_switches_on_renamed_config(modules):
    """Upstream renamed MoEParallelConfig and ships the switches natively."""
    wiring = load_patch(WIRING)

    @dataclasses.dataclass
    class ParallelConfig:
        all2all_backend: str = "naive"
        enable_expert_parallel: bool = False
        data_parallel_size: int = 1

        @property
        def use_batched_dp_moe(self):
            return self.all2all_backend == "mooncake_ep"

    class FusedMoEParallelConfig:
        @property
        def use_mooncake_ep_kernels(self):
            return "native-parallel"

    class FusedMoEConfig:
        @property
        def use_mooncake_ep_kernels(self):
            return "native-fused"

        @property
        def activation_format(self):
            return "orig-format"

    native_parallel_prop = FusedMoEParallelConfig.use_mooncake_ep_kernels
    native_fused_prop = FusedMoEConfig.use_mooncake_ep_kernels

    modules(
        "vllm.logger",
        init_logger=lambda name: NS(warning=lambda *a, **k: None),
    )
    modules(
        "vllm.config.parallel",
        All2AllBackend=Literal["naive", "deepep_low_latency", "mooncake_ep"],
        ParallelConfig=ParallelConfig,
    )
    modules(
        "vllm.model_executor.layers.fused_moe.config",
        FusedMoEParallelConfig=FusedMoEParallelConfig,
        FusedMoEConfig=FusedMoEConfig,
    )
    modules(
        "vllm.model_executor.layers.fused_moe.modular_kernel",
        FusedMoEActivationFormat=NS(BatchedExperts=object()),
    )

    class OrigLLManager:
        pass

    class MoonManager:
        pass

    seen = []
    pc = ParallelConfig(
        all2all_backend="mooncake_ep", enable_expert_parallel=True, data_parallel_size=8
    )
    cfg = NS(parallel_config=pc)
    a2a = modules(
        "vllm.distributed.device_communicators.all2all",
        DeepEPLLAll2AllManager=OrigLLManager,
    )

    class CudaCommunicator:
        def __init__(self):
            seen.append((pc.all2all_backend, a2a.DeepEPLLAll2AllManager))

    modules(
        "vllm.distributed.device_communicators.cuda_communicator",
        CudaCommunicator=CudaCommunicator,
    )
    modules("vllm.config", get_current_vllm_config=lambda: cfg)
    modules("vllm.platforms", current_platform=NS(is_ppu=lambda: True))
    modules(
        "vllm_sail.distributed.device_communicators.mooncake_ep",
        MooncakeEPAll2AllManager=MoonManager,
    )

    wiring.install()

    assert FusedMoEParallelConfig.use_mooncake_ep_kernels is native_parallel_prop
    assert FusedMoEConfig.use_mooncake_ep_kernels is native_fused_prop

    comm = CudaCommunicator()
    assert seen == [("deepep_low_latency", MoonManager)]
    assert pc.all2all_backend == "mooncake_ep"
    assert a2a.DeepEPLLAll2AllManager is OrigLLManager
    assert comm.all2all_backend == "mooncake_ep"


def test_preload_runtime_gates(monkeypatch):
    preload = load_patch("vllm_sail/mooncake_preload.py")
    probed = []
    monkeypatch.setattr(
        preload.importlib.util, "find_spec", lambda name: probed.append(name)
    )
    monkeypatch.delenv("SAILSHMEM_DIR", raising=False)
    monkeypatch.setenv("PPU_EP_BACKEND", "ppu-ll")
    preload.preload_runtime()
    assert probed == []

    monkeypatch.setenv("SAILSHMEM_DIR", "/nonexistent")
    monkeypatch.setenv("PPU_EP_BACKEND", "native")
    preload.preload_runtime()
    assert probed == []

    monkeypatch.setenv("PPU_EP_BACKEND", "ppu-ll")
    monkeypatch.setattr(preload.importlib.util, "find_spec", lambda name: None)
    preload.preload_runtime()  # runtime absent: no import attempted, no raise

    monkeypatch.setattr(preload.importlib.util, "find_spec", lambda name: object())
    monkeypatch.setitem(sys.modules, "mooncake_ppu_ll", NS())
    preload.preload_runtime()
    assert sys.modules["mooncake_ppu_ll"] is not None


def test_preload_runs_at_package_import():
    # Upstream's module-scope has_deep_ep() import beats the enhancement
    # patches, so the preload must fire from vllm_sail/__init__ itself.
    from tests.support.source import PACKAGE_ROOT

    src = (PACKAGE_ROOT / "vllm_sail" / "__init__.py").read_text()
    assert "from vllm_sail.mooncake_preload import preload_runtime" in src
    assert "_mooncake_preload()" in src


def test_manager_restores_ppu_ll_jit(monkeypatch):
    calls = []
    ep = NS(backend_module=NS(init_jit=lambda: calls.append("init_jit")))
    monkeypatch.setitem(sys.modules, "mooncake", NS(ep=ep))
    restore = function(MANAGER, "MooncakeEPAll2AllManager._restore_ppu_ll_jit", {})
    restore()
    assert calls == ["init_jit"]

    # Non-ppu-ll backend module without init_jit: no-op, no raise.
    monkeypatch.setitem(sys.modules, "mooncake", NS(ep=NS(backend_module=NS())))
    restore()
    assert calls == ["init_jit"]
