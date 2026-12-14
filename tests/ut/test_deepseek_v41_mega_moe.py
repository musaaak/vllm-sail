# SPDX-License-Identifier: Apache-2.0
"""V4.1 integration contracts; CPU tests never import torch or vLLM."""

import ast
import importlib
import inspect
import sys
from types import SimpleNamespace

import pytest

from tests.support.modules import load_patch
from tests.support.source import ROOT, definition, function
from vllm_sail.utils.deep_gemm_mega import mega_moe_kernel_kwargs

_MEGAMOE_IMPL_MODULE = (
    "vllm_sail.model_executor.layers.fused_moe.experts.deep_gemm_mega_moe"
)
_MEGAMOE_IMPL = ROOT / (_MEGAMOE_IMPL_MODULE.replace(".", "/") + ".py")
_MEGAMOE_PATCH = ROOT / "vllm_sail/patch/enhancement/mega_moe.py"
_MEGAMOE_API = ROOT / "vllm_sail/utils/deep_gemm_mega.py"
_MEGAMOE_MODEL = "vllm.models.deepseek_v4.nvidia.model"
_MEGAMOE_PROVIDER = "vllm.model_executor.layers.fused_moe.deep_gemm_mega_moe"
_MEGAMOE_EXPERTS = _MEGAMOE_PROVIDER.replace(".", "/") + ".py"
_MEGAMOE_GATE_PROVIDER = "vllm.utils.deep_gemm"
_KIMI_MODEL = "vllm.models.kimi_k3.nvidia.model"
_MINIMAX_MODEL = "vllm.models.minimax_m3.nvidia.model"
_MEGAMOE_CLASS = "PPUDeepGemmMegaMoEExperts"
_MEGAMOE_COMMON_APIS = (
    "get_symm_buffer_for_mega_moe",
    "mega_moe_pre_dispatch",
)
_MEGAMOE_MODE_APIS = {
    "fp8xfp8": ("fp8_fp8_mega_moe", "transform_weights_for_fp8_mega_moe"),
    "fp4xfp4": ("fp4_fp4_mega_moe",),
    "fp8xfp4": ("fp8_fp4_mega_moe", "transform_weights_for_w4a8_mega_moe"),
    "bf16xfp4": ("bf16_fp4_mega_moe", "transform_weights_for_w4a16_mega_moe"),
    "int8xint8": ("int8_int8_mega_moe", "transform_weights_for_mega_moe"),
}


@pytest.fixture
def megamoe_patch(modules, monkeypatch):
    class NativeExperts:
        pass

    class PPUExperts(NativeExperts):
        pass

    class MoE:
        def forward(self):
            return "native forward"

        def _init_mega_moe_experts(self):
            self.experts = model.DeepGemmMegaMoEExperts()

    def native_gate(*args, **kwargs):
        return "native gate"

    platform = SimpleNamespace(ppu=True)
    platform.is_ppu = lambda: platform.ppu
    modules("vllm.platforms", current_platform=platform)
    provider = modules(_MEGAMOE_PROVIDER, DeepGemmMegaMoEExperts=NativeExperts)
    gate_provider = modules(_MEGAMOE_GATE_PROVIDER, bf16_mega_gate=native_gate)
    model = modules(
        _MEGAMOE_MODEL,
        DeepseekV4MoE=MoE,
        DeepGemmMegaMoEExperts=NativeExperts,
        bf16_mega_gate=native_gate,
    )
    modules(_MEGAMOE_IMPL_MODULE, PPUDeepGemmMegaMoEExperts=PPUExperts)
    patch_module = load_patch(_MEGAMOE_PATCH)
    monkeypatch.setattr(patch_module, "_install_step5", lambda: None)
    return SimpleNamespace(
        platform=platform,
        model=model,
        native=NativeExperts,
        ppu=PPUExperts,
        provider=provider,
        gate_provider=gate_provider,
        native_gate=native_gate,
        original_init=MoE._init_mega_moe_experts,
        original_forward=MoE.forward,
        patch=patch_module,
    )


def test_megamoe_redirects_provider_and_preloaded_models(megamoe_patch, modules):
    harness = megamoe_patch
    kimi = modules(_KIMI_MODEL, DeepGemmMegaMoEExperts=harness.native)
    minimax = modules(_MINIMAX_MODEL, DeepGemmMegaMoEExperts=harness.native)
    harness.patch.install()
    harness.patch.install()

    for owner in (harness.provider, harness.model, kimi, minimax):
        assert owner.DeepGemmMegaMoEExperts is harness.ppu
    assert harness.model.DeepseekV4MoE._init_mega_moe_experts is harness.original_init
    assert harness.model.DeepseekV4MoE.forward is harness.original_forward
    moe = harness.model.DeepseekV4MoE()
    moe._init_mega_moe_experts()
    assert type(moe.experts) is harness.ppu
    assert moe.forward() == "native forward"


def test_megamoe_redirects_late_imports_and_preserves_other_bindings(
    megamoe_patch, modules
):
    harness = megamoe_patch
    other_experts = object()
    kimi = modules(_KIMI_MODEL, DeepGemmMegaMoEExperts=other_experts)
    harness.patch.install()

    minimax = modules(_MINIMAX_MODEL)
    exec(f"from {_MEGAMOE_PROVIDER} import DeepGemmMegaMoEExperts", vars(minimax))
    assert minimax.DeepGemmMegaMoEExperts is harness.ppu
    assert kimi.DeepGemmMegaMoEExperts is other_experts


def test_megamoe_leaves_native_gate_unmodified(megamoe_patch):
    harness = megamoe_patch
    harness.patch.install()

    assert harness.gate_provider.bf16_mega_gate is harness.native_gate
    assert harness.model.bf16_mega_gate is harness.native_gate


def test_megamoe_leaves_non_ppu_unmodified(megamoe_patch, monkeypatch):
    harness = megamoe_patch
    harness.platform.ppu = False
    monkeypatch.setitem(sys.modules, _MEGAMOE_IMPL_MODULE, None)
    harness.patch.install()

    assert harness.provider.DeepGemmMegaMoEExperts is harness.native
    assert harness.model.DeepGemmMegaMoEExperts is harness.native
    assert harness.gate_provider.bf16_mega_gate is harness.native_gate
    assert harness.model.bf16_mega_gate is harness.native_gate


def test_step5_megamoe_preserves_native_formats_and_excluded_bf16_layers(modules):
    from contextlib import nullcontext

    class Mxfp4Config:
        packed_modules_mapping = {}
        ignored_layers = ["layer.7.experts.routed_experts"]

    modules("torch", float32="float32")
    modules("vllm.config", set_current_vllm_config=lambda config: nullcontext())
    modules(
        "vllm.model_executor.layers.fused_moe",
        FusedMoEFactory=lambda **kwargs: kwargs,
    )
    modules(
        "vllm.model_executor.layers.quantization.mxfp4",
        Mxfp4Config=Mxfp4Config,
    )
    modules(
        "vllm.model_executor.layers.quantization.utils.quant_utils",
        is_layer_skipped=lambda prefix, ignored_layers, fused_mapping: (
            prefix in ignored_layers
        ),
    )
    provider = modules(
        "vllm.models.step5.nvidia.mega_moe",
        Step5MegaMoEExperts=lambda config, **kwargs: "native experts",
        Step5MegaMoE=lambda config, **kwargs: "native layer",
    )
    runner = object()
    modules(
        "vllm_sail.models.step5.mega_moe",
        PPUStep5BF16MoERunner=runner,
        PPUStep5MegaMoEExperts=lambda config, **kwargs: "mxfp4 experts",
    )
    load_patch(_MEGAMOE_PATCH)._install_step5()
    config = SimpleNamespace(
        kernel_config=SimpleNamespace(moe_backend="deep_gemm_mega_moe")
    )
    assert (
        provider.Step5MegaMoEExperts(config, quant_config=object()) == "native experts"
    )
    quant = Mxfp4Config()
    assert provider.Step5MegaMoEExperts(config, quant_config=quant) == "mxfp4 experts"
    assert (
        provider.Step5MegaMoE(config, prefix="layer.6.experts", quant_config=quant)
        == "native layer"
    )
    tail = provider.Step5MegaMoE(
        config,
        prefix="layer.7.experts",
        quant_config=quant,
        activation_clamp=7.0,
        sequence_parallel=True,
    )
    assert tail["prefix"] == "layer.7.experts"
    assert tail["quant_config"] is None
    assert tail["runner_cls"] is runner
    assert tail["runner_args"] == {"sequence_parallel": True}
    assert config.kernel_config.moe_backend == "deep_gemm_mega_moe"


def test_megamoe_inherits_native_expert_mapping_and_eplb_interfaces():
    local = definition(_MEGAMOE_IMPL, _MEGAMOE_CLASS)
    assert [ast.unparse(base) for base in local.bases] == ["DeepGemmMegaMoEExperts"]
    local_methods = {
        node.name for node in local.body if isinstance(node, ast.FunctionDef)
    }
    assert not local_methods.intersection(
        {
            "_map_global_expert_id",
            "set_eplb_state",
            "get_expert_weights",
            "update_expert_map",
            "has_fused_shared_experts",
            "layer_id",
        }
    )


@pytest.mark.upstream_source
def test_megamoe_targets_and_inherited_interfaces_exist_in_main(upstream_source_root):
    upstream_model = upstream_source_root / "vllm/models/deepseek_v4/nvidia/model.py"
    for name in (
        "_map_global_expert_id",
        "set_eplb_state",
        "get_expert_weights",
        "update_expert_map",
        "has_fused_shared_experts",
        "layer_id",
    ):
        definition(
            upstream_source_root / _MEGAMOE_EXPERTS, f"DeepGemmMegaMoEExperts.{name}"
        )
    definition(upstream_model, "DeepseekV4MoE._init_mega_moe_experts")


@pytest.mark.parametrize("epsilon", [0.0, 1e-6])
def test_megamoe_rejects_fused_post_expert_norm(epsilon):
    init = function(_MEGAMOE_IMPL, f"{_MEGAMOE_CLASS}.__init__", {})
    assert inspect.signature(init).parameters["post_expert_norm_eps"].default is None
    with pytest.raises(NotImplementedError, match="fused post-expert norm"):
        init(
            SimpleNamespace(),
            SimpleNamespace(),
            num_experts=1,
            num_local_experts=1,
            experts_start_idx=0,
            top_k=1,
            hidden_size=128,
            intermediate_size=128,
            activation="silu",
            weight_format=0,
            post_expert_norm_eps=epsilon,
        )


@pytest.mark.upstream_source
@pytest.mark.parametrize("method", ["__init__", "forward", "weight_loader"])
def test_megamoe_signatures_accept_upstream_keywords(upstream_source_root, method):
    upstream = function(
        upstream_source_root / _MEGAMOE_EXPERTS,
        f"DeepGemmMegaMoEExperts.{method}",
        {},
    )
    local = function(_MEGAMOE_IMPL, f"{_MEGAMOE_CLASS}.{method}", {})
    offered = inspect.signature(upstream)
    accepted = inspect.signature(local)
    keyword_kinds = (
        inspect.Parameter.POSITIONAL_OR_KEYWORD,
        inspect.Parameter.KEYWORD_ONLY,
    )
    for include_defaults in (False, True):
        kwargs = {
            name: object()
            for name, param in offered.parameters.items()
            if param.kind in keyword_kinds
            and (include_defaults or param.default is inspect.Parameter.empty)
        }
        accepted.bind(**kwargs)
    for kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD):
        if any(param.kind == kind for param in offered.parameters.values()):
            assert any(param.kind == kind for param in accepted.parameters.values())


@pytest.fixture
def megamoe_loader():
    loader = function(_MEGAMOE_IMPL, f"{_MEGAMOE_CLASS}.weight_loader", {})

    def prepare(local_ids):
        mapped, indexed, loaded = [], [], []
        slots = {slot: object() for slot in local_ids}

        class Data:
            def __getitem__(self, slot):
                indexed.append(slot)
                return slots[slot]

        def map_expert(expert_id):
            mapped.append(expert_id)
            return local_ids

        expert = SimpleNamespace(
            _map_global_expert_id=map_expert,
            _load_weight=lambda *args: loaded.append(args),
        )
        return SimpleNamespace(
            loader=loader,
            expert=expert,
            param=SimpleNamespace(data=Data()),
            mapped=mapped,
            indexed=indexed,
            loaded=loaded,
            slots=slots,
        )

    return prepare


@pytest.mark.parametrize("shard_id", ["w1", "w3", "w2"])
@pytest.mark.parametrize("is_scale", [False, True])
@pytest.mark.parametrize("local_ids", [(0, 4), ()], ids=["replicas", "nonlocal"])
@pytest.mark.parametrize("return_success", [False, None, True])
def test_megamoe_weight_loader_routes_replicas_and_skips_nonlocal(
    megamoe_loader, shard_id, is_scale, local_ids, return_success
):
    harness = megamoe_loader(local_ids)
    bank = "w2" if shard_id == "w2" else "w13"
    weight_name = f"model.layers.3.ffn.experts.{bank}_weight"
    if is_scale:
        weight_name += "_scale"
    source = object()
    result = harness.loader(
        harness.expert,
        param=harness.param,
        loaded_weight=source,
        weight_name=weight_name,
        shard_id=shard_id,
        expert_id=2,
        return_success=return_success,
    )
    assert result is (bool(local_ids) if return_success else None)
    assert harness.mapped == [2]
    assert harness.indexed == list(local_ids)
    assert harness.loaded == [
        (harness.slots[slot], source, shard_id, is_scale) for slot in local_ids
    ]


@pytest.mark.parametrize(
    "shard_id,wrong_bank", [("w1", "w2"), ("w3", "w2"), ("w2", "w13")]
)
@pytest.mark.parametrize("return_success", [False, True])
def test_megamoe_weight_loader_skips_mismatched_parameter_bank(
    megamoe_loader, shard_id, wrong_bank, return_success
):
    harness = megamoe_loader((0, 4))
    result = harness.loader(
        harness.expert,
        harness.param,
        object(),
        f"{wrong_bank}_weight",
        shard_id,
        2,
        return_success=return_success,
    )
    assert result is (False if return_success else None)
    assert harness.indexed == harness.loaded == []


def test_megamoe_weight_loader_defaults_to_none_and_rejects_unknown_shards(
    megamoe_loader,
):
    harness = megamoe_loader((0,))
    result = harness.loader(
        harness.expert, harness.param, object(), "w2_weight", "w2", 2
    )
    assert result is None
    assert harness.indexed == [0]
    harness.indexed.clear()
    harness.loaded.clear()
    with pytest.raises(ValueError, match="Unsupported expert shard id"):
        harness.loader(harness.expert, harness.param, object(), "w13_weight", "w9", 2)
    assert harness.indexed == harness.loaded == []


@pytest.mark.upstream_source
@pytest.mark.parametrize(
    "start,end,logical_id,local_ids",
    [(6, 12, 2, (0, 4)), (6, 12, 0, (2,)), (8, 10, 2, ())],
    ids=["redundant-replicas", "offset-slot", "nonlocal"],
)
def test_megamoe_weight_loader_uses_upstream_logical_to_physical_map(
    megamoe_loader, upstream_source_root, start, end, logical_id, local_ids
):
    harness = megamoe_loader(local_ids)
    mapping = function(
        upstream_source_root / _MEGAMOE_EXPERTS,
        "DeepGemmMegaMoEExperts._map_global_expert_id",
        {},
    )
    harness.expert.__dict__.update(
        experts_start_idx=start, experts_end_idx=end, num_logical_experts=4
    )
    harness.expert._map_global_expert_id = lambda expert_id: mapping(
        harness.expert, expert_id
    )
    source = object()
    result = harness.loader(
        harness.expert,
        harness.param,
        source,
        "w13_weight",
        "w1",
        logical_id,
        return_success=True,
    )
    assert result is bool(local_ids)
    assert harness.indexed == list(local_ids)
    assert harness.loaded == [
        (harness.slots[slot], source, "w1", False) for slot in local_ids
    ]


@pytest.fixture
def megamoe_api_module(monkeypatch):
    calls = []
    original_import = importlib.import_module

    def import_module(name, *args, **kwargs):
        if name == "deep_gemm.mega":
            calls.append(name)
            raise ImportError("DeepGEMM is not installed")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(importlib, "import_module", import_module)
    for name in ("deep_gemm", "torch", "vllm"):
        monkeypatch.setitem(sys.modules, name, None)
    module = load_patch(_MEGAMOE_API)
    assert calls == []
    return module, calls


def test_megamoe_api_import_is_lazy_and_reports_missing_package(megamoe_api_module):
    module, calls = megamoe_api_module
    with pytest.raises(
        RuntimeError, match=r"DeepGEMM-for-sail.*deep_gemm\.mega"
    ) as error:
        module.mega_moe_api("fp8xfp4")
    assert isinstance(error.value.__cause__, ImportError)
    assert calls == ["deep_gemm.mega"]


@pytest.mark.parametrize(
    "mode,missing",
    [
        (mode, api)
        for mode, mode_apis in _MEGAMOE_MODE_APIS.items()
        for api in (*_MEGAMOE_COMMON_APIS, *mode_apis)
    ],
)
@pytest.mark.parametrize("noncallable", [False, True], ids=["absent", "noncallable"])
def test_megamoe_api_reports_missing_required_functions_and_allows_retry(
    megamoe_api_module, monkeypatch, mode, missing, noncallable
):
    module, calls = megamoe_api_module
    required = (*_MEGAMOE_COMMON_APIS, *_MEGAMOE_MODE_APIS[mode])
    api = SimpleNamespace(**{name: lambda: None for name in required})
    if noncallable:
        setattr(api, missing, object())
    else:
        delattr(api, missing)

    def import_module(name):
        calls.append(name)
        return api

    monkeypatch.setattr(
        module, "importlib", SimpleNamespace(import_module=import_module)
    )
    with pytest.raises(RuntimeError, match=missing):
        module.mega_moe_api(mode)
    setattr(api, missing, lambda: None)
    view = module.mega_moe_api(mode)
    assert module.mega_moe_api(mode) is view
    if mode == "int8xint8":
        # INT8 wraps the module to pin the pre-dispatch group size.
        assert view.int8_int8_mega_moe is api.int8_int8_mega_moe
    else:
        assert view is api
    assert calls == ["deep_gemm.mega", "deep_gemm.mega"]


@pytest.mark.parametrize("mode", _MEGAMOE_MODE_APIS)
def test_megamoe_api_reports_all_missing_functions(
    megamoe_api_module, monkeypatch, mode
):
    module, _ = megamoe_api_module
    monkeypatch.setattr(
        module, "importlib", SimpleNamespace(import_module=lambda _: SimpleNamespace())
    )
    with pytest.raises(RuntimeError) as error:
        module.mega_moe_api(mode)
    for name in (*_MEGAMOE_COMMON_APIS, *_MEGAMOE_MODE_APIS[mode]):
        assert name in str(error.value)


@pytest.mark.parametrize(
    "mode,hidden,intermediate,supported",
    [
        ("fp4xfp4", 2048, 64, True),
        ("fp4xfp4", 2560, 128, True),
        ("fp4xfp4", 512, 128, False),
        ("fp4xfp4", 2048, 0, False),
        ("fp4xfp4", 2048, 96, False),
        ("fp4xfp4", 2304, 128, False),
        ("fp8xfp4", 2304, 128, True),
        ("fp8xfp4", 2048, 64, False),
        ("fp8xfp4", 2176, 128, False),
        ("bf16xfp4", 2304, 128, True),
        ("bf16xfp4", 2048, 0, False),
        ("bf16xfp4", 0, 128, False),
        ("int8xint8", 2048, 256, True),
        ("int8xint8", 5120, 2304, True),
        ("int8xint8", 1024, 256, False),
        ("int8xint8", 2048, 128, False),
        ("fp4xfp4", 1, None, True),
        ("fp8xfp4", 1, None, True),
        ("bf16xfp4", 1, None, True),
        ("int8xint8", 1, None, True),
    ],
)
def test_megamoe_geometry_matches_wheel_contract(
    modules, monkeypatch, mode, hidden, intermediate, supported
):
    modules(
        "vllm.platforms",
        current_platform=SimpleNamespace(
            is_ppu=lambda: True,
            has_device_capability=lambda capability, device_id: capability == 89,
            get_device_capability=lambda device_id: SimpleNamespace(major=8, minor=0),
        ),
    )
    modules("vllm_sail.utils.deep_gemm", is_deep_gemm_supported=lambda: True)
    module = load_patch(_MEGAMOE_API)
    calls = []
    monkeypatch.setattr(module, "mega_moe_api", calls.append)
    device = SimpleNamespace(index=0)
    if supported:
        module.check_mega_moe_supported(device, hidden, intermediate, mode)
        assert calls == [mode]
    else:
        with pytest.raises(ValueError):
            module.check_mega_moe_supported(device, hidden, intermediate, mode)
        assert not calls


@pytest.mark.parametrize("missing", ["ppu", "m890", "deep_gemm", "api"])
def test_megamoe_unknown_geometry_still_checks_hardware_and_api(modules, missing):
    modules(
        "vllm.platforms",
        current_platform=SimpleNamespace(
            is_ppu=lambda: missing != "ppu",
            has_device_capability=lambda *args, **kwargs: missing != "m890",
            get_device_capability=lambda device_id: SimpleNamespace(major=8, minor=9),
        ),
    )
    modules(
        "vllm_sail.utils.deep_gemm",
        is_deep_gemm_supported=lambda: missing != "deep_gemm",
    )
    modules("deep_gemm.mega")
    module = load_patch(_MEGAMOE_API)
    error = RuntimeError if missing == "api" else NotImplementedError
    match = "API is missing" if missing == "api" else "requires Zhenwu-M890"
    with pytest.raises(error, match=match):
        module.check_mega_moe_supported(SimpleNamespace(index=0), 1, None, "fp8xfp4")


@pytest.fixture
def megamoe_platform_gate(modules):
    calls = []
    modules("vllm_sail.ops")
    modules(
        "vllm_sail.models.deepseek_v41.config",
        normalize_expert_dtype=lambda config: None,
        uses_int8_w8a8=lambda config: False,
    )
    envs = modules("vllm_sail.envs", VLLM_SAIL_MEGA_MOE_MMA_TYPE="fp8xfp4")
    api = load_patch(_MEGAMOE_API)
    modules(
        "vllm_sail.utils.deep_gemm_mega",
        check_mega_moe_supported=lambda *args: calls.append(args),
        resolve_expert_dtype=api.resolve_expert_dtype,
        mma_type_for_expert_dtype=api.mma_type_for_expert_dtype,
    )
    modules(
        "torch",
        device=lambda kind, index: (kind, index),
        cuda=SimpleNamespace(current_device=lambda: 0),
    )
    gate = function(
        "vllm_sail/platform.py",
        "PPUPlatform.apply_config_platform_defaults",
        {"logger": SimpleNamespace(info_once=lambda *args: None)},
    )
    config = SimpleNamespace(
        kernel_config=SimpleNamespace(moe_backend="deep_gemm_mega_moe"),
        model_config=SimpleNamespace(),
        quant_config=None,
        parallel_config=SimpleNamespace(enable_eplb=True),
        compilation_config=SimpleNamespace(custom_ops=[]),
        attention_config=SimpleNamespace(),
        speculative_config=None,
    )
    return gate, config, envs, calls


@pytest.mark.parametrize("model_type", ["deepseek_v41", "kimi_k31", "other_moe"])
@pytest.mark.parametrize("mode", ["fp4xfp4", "fp8xfp4", "bf16xfp4"])
@pytest.mark.parametrize("intermediate", [None, 128])
def test_megamoe_platform_gate_accepts_models_and_eplb(
    megamoe_platform_gate, model_type, mode, intermediate
):
    gate, config, envs, calls = megamoe_platform_gate
    text_config = SimpleNamespace(model_type=model_type, hidden_size=2048)
    if intermediate is not None:
        text_config.moe_intermediate_size = intermediate
    config.model_config.hf_text_config = text_config
    envs.VLLM_SAIL_MEGA_MOE_MMA_TYPE = mode
    gate(None, config)
    assert calls == [(("cuda", 0), 2048, intermediate, mode)]


def test_megamoe_platform_gate_rejects_declared_non_fp4_experts(megamoe_platform_gate):
    gate, config, _, calls = megamoe_platform_gate
    config.model_config.hf_text_config = SimpleNamespace(
        model_type="other_moe", hidden_size=2048, expert_dtype="fp8"
    )
    with pytest.raises(ValueError, match="requires MXFP4 experts"):
        gate(None, config)
    assert calls == []


def test_platform_gate_selects_int8_only_for_the_deepseek_w8a8_contract(
    megamoe_platform_gate,
):
    gate, config, _, calls = megamoe_platform_gate
    hf = SimpleNamespace(
        model_type="deepseek_v41",
        hidden_size=2048,
        moe_intermediate_size=256,
        expert_dtype="int8",
        quantization_config={
            "expert_dtype": "int8",
            "format": "int-quantized",
            "config_groups": {
                "experts": {
                    "targets": ["Linear"],
                    "weights": {
                        "type": "int",
                        "num_bits": 8,
                        "strategy": "channel",
                        "symmetric": True,
                        "dynamic": False,
                    },
                    "input_activations": {
                        "type": "int",
                        "num_bits": 8,
                        "strategy": "token",
                        "symmetric": True,
                        "dynamic": True,
                    },
                },
            },
        },
    )
    config.model_config.hf_config = config.model_config.hf_text_config = hf
    config.quant_config = SimpleNamespace(get_name=lambda: "compressed-tensors")
    with pytest.raises(ValueError, match="INT8 MegaMoE does not yet support EPLB"):
        gate(None, config)
    config.parallel_config.enable_eplb = False
    gate(None, config)
    assert calls == [(("cuda", 0), 2048, 256, "int8xint8")]


@pytest.mark.parametrize("expert_dtype", [None, "fp8", "fp4"])
def test_platform_gate_defers_compressed_tensors_format_to_experts(
    megamoe_platform_gate, expert_dtype
):
    gate, config, _, calls = megamoe_platform_gate
    hf = SimpleNamespace(hidden_size=2048, moe_intermediate_size=128)
    if expert_dtype is not None:
        hf.expert_dtype = expert_dtype
    config.model_config.hf_text_config = hf
    config.quant_config = SimpleNamespace(get_name=lambda: "compressed-tensors")
    gate(None, config)
    if expert_dtype == "fp4":
        assert calls == [(("cuda", 0), 2048, 128, "fp8xfp4")]
    else:
        assert calls == [(("cuda", 0), 2048, 128, None)]


@pytest.mark.parametrize("alpha,beta", [(1.7, 0.0), (1.0, 0.5), (0.0, 1.0)])
def test_fp8_megamoe_rejects_unrepresentable_swiglu(alpha, beta):
    spec = SimpleNamespace(name="swiglu", alpha=alpha, beta=beta, clamp=None)
    with pytest.raises(ValueError, match="SwiGLU parameters"):
        mega_moe_kernel_kwargs("fp8xfp8", spec, fast_math=True)


def test_fp8_megamoe_buffer_matches_kernel_activation():
    allocations = []

    def allocate(*args, **kwargs):
        allocations.append(kwargs)
        return object()

    group = SimpleNamespace(device_group=object())
    get_buffer = function(
        _MEGAMOE_IMPL,
        f"{_MEGAMOE_CLASS}.get_symm_buffer",
        {
            "torch": SimpleNamespace(cuda=SimpleNamespace(current_device=lambda: 0)),
            "get_ep_group": lambda: group,
            "mega_moe_api": lambda mode: SimpleNamespace(
                get_symm_buffer_for_mega_moe=allocate
            ),
            "MEGA_MOE_FP8_CHANNELWISE": "fp8_channelwise",
        },
    )
    buffers = {}

    def buffer_for(alpha, beta):
        spec = SimpleNamespace(name="swiglu", alpha=alpha, beta=beta, clamp=None)
        return get_buffer(
            SimpleNamespace(
                activation=spec,
                _kernel_kwargs=mega_moe_kernel_kwargs("fp8xfp8", spec, True),
                _symm_buffers=buffers,
                mma_type="fp8xfp8",
                weight_format="fp8_channelwise",
                num_experts=8,
                max_num_tokens=32,
                top_k=2,
                hidden_size=512,
                intermediate_size=128,
            )
        )

    plain = buffer_for(1.0, 0.0)
    oai = buffer_for(1.7, 1.0)
    assert plain is not oai
    assert buffer_for(1.0, 0.0) is plain
    assert buffer_for(1.0, 1.0) is oai
    assert allocations == [
        {"mma_type": "fp8xfp8", "activation": name, "quantization": "channelwise"}
        for name in ("swiglu", "swiglu_oai")
    ]


def test_megamoe_platform_gate_pins_int8_mode_for_int8_experts(megamoe_platform_gate):
    gate, config, envs, calls = megamoe_platform_gate
    # The configured MXFP4 mode must not leak into an INT8 checkpoint.
    envs.VLLM_SAIL_MEGA_MOE_MMA_TYPE = "fp8xfp4"
    config.parallel_config.enable_eplb = False
    config.model_config.hf_text_config = SimpleNamespace(
        model_type="deepseek_v41", hidden_size=5120, expert_dtype="int8"
    )
    gate(None, config)
    assert calls == [(("cuda", 0), 5120, None, "int8xint8")]


def test_megamoe_platform_gate_rejects_int8_with_eplb(megamoe_platform_gate):
    gate, config, _, calls = megamoe_platform_gate
    config.model_config.hf_text_config = SimpleNamespace(
        model_type="deepseek_v41", hidden_size=5120, expert_dtype="int8"
    )
    with pytest.raises(ValueError, match="INT8 MegaMoE does not yet support EPLB"):
        gate(None, config)
    assert calls == []


def test_megamoe_mma_type_resolution(modules, monkeypatch):
    modules(
        "vllm_sail.models.deepseek_v41.config",
        uses_int8_w8a8=lambda config: getattr(config, "w8a8", False),
    )
    envs = modules("vllm_sail.envs", VLLM_SAIL_MEGA_MOE_MMA_TYPE="fp8xfp4")
    module = load_patch(_MEGAMOE_API)
    w8a8 = SimpleNamespace(w8a8=True)
    fp4 = SimpleNamespace(
        w8a8=False,
        model_config=SimpleNamespace(
            hf_text_config=SimpleNamespace(expert_dtype="fp4")
        ),
    )
    assert module.resolve_expert_dtype(w8a8) == "int8"
    assert module.resolve_expert_dtype(fp4) == "fp4"
    assert module.resolve_expert_dtype(SimpleNamespace()) == "fp4"
    assert module.mma_type_for_expert_dtype("int8") == "int8xint8"
    assert module.mma_type_for_expert_dtype("fp4") == "fp8xfp4"
    envs.VLLM_SAIL_MEGA_MOE_MMA_TYPE = "int8xint8"
    with pytest.raises(ValueError, match="requires INT8 experts"):
        module.mma_type_for_expert_dtype("fp4")


@pytest.mark.parametrize("w8a8", [False, True])
@pytest.mark.parametrize("weight_format", ["mxfp4", "int8_channelwise"])
@pytest.mark.parametrize("enable_eplb", [False, True])
def test_int8_constructor_normalizes_weight_and_kernel_formats(
    modules, w8a8, weight_format, enable_eplb
):
    modules(
        "vllm_sail.models.deepseek_v41.config",
        uses_int8_w8a8=lambda config: config.w8a8,
    )
    modules("vllm_sail.envs", VLLM_SAIL_MEGA_MOE_MMA_TYPE="fp8xfp4")
    api = load_patch(_MEGAMOE_API)
    config = SimpleNamespace(
        w8a8=w8a8,
        model_config=SimpleNamespace(
            hf_config=SimpleNamespace(expert_dtype="fp4" if w8a8 else "int8")
        ),
        parallel_config=SimpleNamespace(enable_eplb=enable_eplb),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=8),
        compilation_config=SimpleNamespace(static_forward_context={}),
    )
    init = function(
        _MEGAMOE_IMPL,
        f"{_MEGAMOE_CLASS}.__init__",
        {
            "torch": SimpleNamespace(
                nn=SimpleNamespace(Module=SimpleNamespace(__init__=lambda _: None))
            ),
            "MEGA_MOE_MXFP4": "mxfp4",
            "MEGA_MOE_INT8_CHANNELWISE": "int8_channelwise",
            "MEGA_MOE_FP8_CHANNELWISE": "fp8_channelwise",
            "MEGA_MOE_FORMATS": api.MEGA_MOE_FORMATS,
            "resolve_expert_dtype": api.resolve_expert_dtype,
            "mma_type_for_expert_dtype": api.mma_type_for_expert_dtype,
            "mega_moe_kernel_kwargs": api.mega_moe_kernel_kwargs,
            "EplbLayerState": SimpleNamespace,
        },
    )
    registered = []
    expert = SimpleNamespace(
        _register_weight=lambda *args: registered.append(args),
        parameters=lambda: (),
        _check_runtime_supported=lambda: None,
    )
    kwargs = dict(
        num_experts=2,
        num_local_experts=1,
        experts_start_idx=0,
        top_k=1,
        hidden_size=2048,
        intermediate_size=256,
        activation=SimpleNamespace(name="swiglu", alpha=1, beta=0, clamp=None),
        weight_format=weight_format,
        prefix="layer.experts",
    )
    if enable_eplb:
        with pytest.raises(ValueError, match="INT8 MegaMoE does not yet support EPLB"):
            init(expert, config, **kwargs)
        assert registered == []
        return
    init(expert, config, **kwargs)
    assert expert.weight_format == "int8_channelwise"
    assert expert.mma_type == "int8xint8"
    assert expert.mma_format.is_int8
    assert expert.mma_format.kernel == "int8_int8_mega_moe"
    assert registered == [
        ("w13", (1, 512, 2048), None),
        ("w2", (1, 2048, 256), None),
    ]
    assert config.compilation_config.static_forward_context["layer.experts"] is expert


def test_megamoe_api_int8_pins_pre_dispatch_group_size(modules, monkeypatch):
    module = load_patch(_MEGAMOE_API)
    # Removed description fields do not affect actual scale allocation or INT8 pre-dispatch.
    assert "scale_dtype" not in module.MegaMoEFormat._fields
    assert "dispatch_group_size" not in module.MegaMoEFormat._fields
    seen = []

    def dispatch(*args, **kwargs):
        seen.append(kwargs)

    required = (
        *_MEGAMOE_COMMON_APIS,
        *_MEGAMOE_MODE_APIS["int8xint8"],
    )
    api = SimpleNamespace(**{name: lambda: None for name in required})
    api.mega_moe_pre_dispatch = dispatch
    monkeypatch.setattr(
        module, "importlib", SimpleNamespace(import_module=lambda _: api)
    )
    view = module.mega_moe_api("int8xint8")
    assert view.int8_int8_mega_moe is api.int8_int8_mega_moe
    view.mega_moe_pre_dispatch()
    view.mega_moe_pre_dispatch(group_size=7)
    assert seen == [{"group_size": 0}, {"group_size": 7}]
    # MXFP4 modes keep the raw module so the shared forward stays untouched.
    mxfp4 = SimpleNamespace(
        **{
            name: lambda: None
            for name in (*_MEGAMOE_COMMON_APIS, *_MEGAMOE_MODE_APIS["fp8xfp4"])
        }
    )
    monkeypatch.setattr(
        module, "importlib", SimpleNamespace(import_module=lambda _: mxfp4)
    )
    assert module.mega_moe_api("fp8xfp4") is mxfp4


@pytest.mark.parametrize("tokens", [0, 3])
@pytest.mark.parametrize("with_shared", [False, True])
@pytest.mark.parametrize(
    "mode,activation",
    [
        ("fp4xfp4", "swiglu"),
        ("fp8xfp4", "swiglu"),
        ("fp8xfp8", "swiglu"),
        ("fp8xfp8", "swiglu_oai"),
        ("fp8xfp8", "situ"),
        ("fp4xfp4", "situ"),
        ("fp8xfp4", "situ"),
        ("bf16xfp4", "situ"),
        ("int8xint8", "swiglu"),
    ],
)
def test_expert_forward_uses_sail_dispatch_and_main_shared_contract(
    tokens, with_shared, mode, activation
):
    calls = []

    class Tensor:
        shape = (tokens, 5120)

        def to(self, dtype):
            calls.append(("dtype", dtype))
            return self

        def contiguous(self):
            return self

        def __iadd__(self, other):
            assert other == "shared-output"
            calls.append("add-shared")
            return self

    hidden, ids, weights, output = Tensor(), Tensor(), Tensor(), Tensor()
    buffer = SimpleNamespace(
        x=object(), x_sf=object(), topk_idx=object(), topk_weights=object()
    )
    l1, l2 = object(), object()
    kernel_name = _MEGAMOE_MODE_APIS[mode][0]
    expected_kwargs = {"fast_math": False, "activation": activation}
    spec = SimpleNamespace(name="swiglu", alpha=1.0, beta=0.0, clamp=7.0)
    if activation == "situ":
        spec = SimpleNamespace(name="situ", alpha=4.0, beta=25.0, clamp=None)
        expected_kwargs.update(situ_beta=4.0, situ_linear_beta=25.0)
    else:
        expected_kwargs["activation_clamp"] = 7.0
        if activation == "swiglu_oai":
            spec.alpha, spec.beta = 1.7, 1.0
            expected_kwargs["activation_alpha"] = 1.7
    if mode == "fp4xfp4":
        expected_kwargs["recipe"] = (1, 1, 32)

    def dispatch(
        x,
        routed_ids,
        routed_weights,
        buf_x,
        buf_x_sf,
        buf_topk_idx,
        buf_topk_weights,
        num_tokens,
        group_size=32,
        mma_type="fp4xfp4",
    ):
        assert (x, routed_ids, routed_weights) == (hidden, ids, weights)
        assert buf_x is buffer.x
        assert buf_x_sf is buffer.x_sf
        assert buf_topk_idx is buffer.topk_idx
        assert buf_topk_weights is buffer.topk_weights
        assert num_tokens == tokens
        assert group_size == (0 if mode in ("fp8xfp8", "int8xint8") else 32)
        assert mma_type == mode
        calls.append("dispatch")

    def kernel(y, first, second, symm, **kwargs):
        assert (y, first, second, symm) == (output, l1, l2, buffer)
        assert kwargs == expected_kwargs
        calls.append("kernel")

    def shared(x):
        assert x is hidden
        calls.append("shared")
        return "shared-output"

    api = SimpleNamespace(mega_moe_pre_dispatch=dispatch, **{kernel_name: kernel})

    def get_api(mma_type):
        assert mma_type == mode
        return api

    def kernel_weights(name):
        assert name in ("w13", "w2")
        return l1 if name == "w13" else l2

    class Expert(SimpleNamespace):
        @property
        def l1_weights(self):
            return self._kernel_weights("w13")

        @property
        def l2_weights(self):
            return self._kernel_weights("w2")

    ns = {
        "torch": SimpleNamespace(
            int32="i32",
            float32="fp32",
            bfloat16="bf16",
            empty_like=lambda x, dtype: output,
        ),
        "envs": SimpleNamespace(VLLM_MOE_SKIP_PADDING=False),
        "MEGA_MOE_FP8_CHANNELWISE": "fp8_channelwise",
        "MEGA_MOE_INT8_CHANNELWISE": "int8_channelwise",
        "mega_moe_api": get_api,
    }
    forward = function(_MEGAMOE_IMPL, f"{_MEGAMOE_CLASS}.forward", ns)
    expert = Expert(
        max_num_tokens=4,
        _synchronize_first_launch=lambda: calls.append("sync"),
        capture_fn=lambda value: calls.append(("capture", value)),
        eplb_state=SimpleNamespace(logical_to_physical_map=None),
        get_symm_buffer=lambda: buffer,
        mma_type=mode,
        weight_format={
            "fp8xfp8": "fp8_channelwise",
            "int8xint8": "int8_channelwise",
        }.get(mode, "mxfp4"),
        mma_format=SimpleNamespace(
            kernel=kernel_name,
            transform=None if mode == "fp4xfp4" else "transform",
        ),
        _kernel_kwargs=mega_moe_kernel_kwargs(mode, spec, fast_math=False),
        _kernel_weights=kernel_weights,
    )
    assert (
        forward(expert, hidden, weights, ids, shared if with_shared else None) is output
    )
    assert calls == [
        "sync",
        ("capture", ids),
        ("dtype", "i32"),
        ("dtype", "fp32"),
        "dispatch",
        "kernel",
    ] + (["shared", "add-shared"] if with_shared else [])
    expert.max_num_tokens = -1
    with pytest.raises(ValueError, match="exceeds capacity"):
        forward(expert, hidden, weights, ids)


@pytest.mark.parametrize(
    ("meta", "pre_processed", "expected_calls", "expected_transformed"),
    [
        (False, False, ["transform"], False),
        (False, True, [], True),
        (True, False, [], False),
    ],
)
@pytest.mark.parametrize("mode", ["fp8xfp4", "fp8xfp8", "int8xint8"])
def test_expert_processes_weights_after_loading(
    meta, pre_processed, expected_calls, expected_transformed, mode
):
    local = definition(_MEGAMOE_IMPL, _MEGAMOE_CLASS)
    assert (
        sum(
            isinstance(node, ast.FunctionDef)
            and node.name == "process_weights_after_loading"
            for node in local.body
        )
        == 1
    )
    calls = []
    api = object()

    def get_api(mma_type):
        assert mma_type == mode
        return api

    def transform_weights(actual_api):
        assert actual_api is api
        calls.append("transform")

    process = function(
        _MEGAMOE_IMPL,
        f"{_MEGAMOE_CLASS}.process_weights_after_loading",
        {
            "mega_moe_api": get_api,
            "is_weights_pre_processed": lambda: pre_processed,
        },
    )
    expert = SimpleNamespace(
        w13_weight=SimpleNamespace(is_meta=meta),
        mma_type=mode,
        mma_format=SimpleNamespace(transform="transform"),
        _transform_weights=transform_weights,
        _transformed=False,
    )

    process(expert)

    assert calls == expected_calls
    assert expert._transformed is expected_transformed


def test_expert_rejects_reload_after_in_place_transform():
    load_weight = function(_MEGAMOE_IMPL, f"{_MEGAMOE_CLASS}._load_weight", {})
    expert = SimpleNamespace(_transformed=True)
    with pytest.raises(RuntimeError, match="cannot be reloaded"):
        load_weight(expert, None, None, "w2", False)
