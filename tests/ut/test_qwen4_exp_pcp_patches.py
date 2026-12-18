# SPDX-License-Identifier: Apache-2.0
"""Qwen4Exp PCP patch install order, source contracts and runtime chain.

Three tiers, following the suite's established split:

* **Bare CPU.** The ``models/`` and ``attention/`` package import order must
  keep the PCP patches ahead of the FA3/fp4 module-level captures: the fp4
  patch captures ``qsa_prepare`` at import, and the FA3/fp4 patches capture the
  indexer/owner bodies, so the PCP-aware replacements must already be installed
  when those captures run. ``gdn_pcp`` must likewise sit between ``gdn`` and
  ``gdn_decode`` (which captures the constructor at module level).
* **Upstream source** (``VLLM_SOURCE_ROOT``). The borrowed PCP bodies must keep
  accepting the pin's keywords, so a pin upgrade that changes a signature
  exposes drift rather than silently dropping an argument.
* **Runtime** (torch + vLLM). The fp4 ``qsa_prepare`` ``allow_wrapping`` chain
  resolves through the PCP-aware wrapper to the pin original, and re-applying a
  PCP patch still trips the double-patch guard.
"""

from __future__ import annotations

import ast
import pathlib

import pytest

from tests.support.source import assert_accepts_upstream_keywords
from tests.ut.test_model_patches import installed_model_patches  # noqa: F401

_ENHANCEMENT = pathlib.Path(__file__).parents[2] / "vllm_sail" / "patch" / "enhancement"


def _imported_names(init_path: pathlib.Path, module: str) -> list[str]:
    tree = ast.parse(init_path.read_text())
    return [
        alias.name
        for node in tree.body
        if isinstance(node, ast.ImportFrom) and node.module == module
        for alias in node.names
    ]


# ---------------------------------------------------------------------------
# Install order (bare CPU)
# ---------------------------------------------------------------------------
def test_models_order_keeps_pcp_ahead_of_the_fa3_fp4_captures() -> None:
    order = _imported_names(
        _ENHANCEMENT / "models" / "__init__.py",
        "vllm_sail.patch.enhancement.models",
    )
    index = {name: order.index(name) for name in order}
    # The PCP flow installs worker -> model/state -> owner/indexer -> fused
    # prepare, each before the next consumes its bodies.
    assert (
        index["qwen4_exp_pcp_worker"]
        < index["qwen4_exp_pcp"]
        < index["qwen4_exp_pcp_qsa"]
        < index["qwen4_exp_pcp_qsa_prepare"]
    )
    # The fp4 patch captures qsa_prepare at module scope, so the PCP-aware
    # wrapper must already be installed on both module paths.
    assert index["qwen4_exp_pcp_qsa_prepare"] < index["qwen4_exp_qsa_fp4"]
    # The FA3 and fp4 patches capture the indexer/owner bodies; the PCP-aware
    # replacements must precede them.
    assert index["qwen4_exp_pcp_qsa"] < index["qwen4_exp_qsa"]
    assert index["qwen4_exp_pcp_qsa"] < index["qwen4_exp_qsa_fp4"]


def test_attention_order_keeps_gdn_pcp_between_gdn_and_gdn_decode() -> None:
    order = _imported_names(
        _ENHANCEMENT / "attention" / "__init__.py",
        "vllm_sail.patch.enhancement.attention",
    )
    index = {name: order.index(name) for name in order}
    assert index["gdn"] < index["gdn_pcp"] < index["gdn_decode"]


# ---------------------------------------------------------------------------
# Source contracts (VLLM_SOURCE_ROOT)
# ---------------------------------------------------------------------------
@pytest.mark.upstream_source
@pytest.mark.parametrize(
    "local,local_name,upstream,upstream_name",
    [
        (
            "models/qwen4_exp_pcp_qsa_prepare",
            "qsa_prepare",
            "models/qwen4_exp/nvidia/ops/qsa_prepare",
            "qsa_prepare",
        ),
        (
            "models/qwen4_exp_pcp_qsa",
            "run_qsa",
            "models/qwen4_exp/nvidia/qsa",
            "Qwen4ExpQSAAttention._run_qsa",
        ),
        (
            "models/qwen4_exp_pcp_qsa",
            "owner_init",
            "models/qwen4_exp/nvidia/qsa",
            "Qwen4ExpQSAAttention.__init__",
        ),
        (
            "models/qwen4_exp_pcp_qsa",
            "owner_forward",
            "models/qwen4_exp/nvidia/qsa",
            "Qwen4ExpQSAAttention.forward",
        ),
        (
            "models/qwen4_exp_pcp_qsa",
            "indexer_forward",
            "models/qwen4_exp/nvidia/qsa_indexer",
            "QSAIndexer.forward",
        ),
    ],
)
def test_pcp_bodies_accept_upstream_keywords(
    upstream_source_root, local, local_name, upstream, upstream_name
) -> None:
    assert_accepts_upstream_keywords(
        local, local_name, upstream_source_root, upstream, upstream_name
    )


# ---------------------------------------------------------------------------
# Runtime chain (torch + vLLM)
# ---------------------------------------------------------------------------
@pytest.mark.requires_runtime
def test_fp4_qsa_prepare_chains_through_the_pcp_wrapper(
    installed_model_patches,  # noqa: F811
) -> None:
    """fp4 wraps the PCP-aware wrapper, which wraps the pin original.

    The fp4 patch installs with ``allow_wrapping`` over the PCP wrapper installed
    by ``qwen4_exp_pcp_qsa_prepare``; ``original_of`` must walk that chain back to
    the unpatched pin function, and the fp4 replacement's ``__wrapped__`` must be
    the PCP wrapper (the fixture's module-path contract depends on it).
    """
    import importlib

    from vllm_sail.patch.utils import PATCH_MARKER, original_of

    target = "vllm.models.qwen4_exp.nvidia.ops.qsa_prepare.qsa_prepare"
    ops = importlib.import_module("vllm.models.qwen4_exp.nvidia.ops.qsa_prepare")
    installed = ops.qsa_prepare
    pcp_wrapper = original_of(installed, target)
    pin_original = original_of(pcp_wrapper, target)
    assert installed.__wrapped__ is pcp_wrapper
    assert getattr(pin_original, PATCH_MARKER, {}).get(target) is None


@pytest.mark.requires_runtime
def test_pcp_qsa_prepare_reapplication_raises(installed_model_patches) -> None:  # noqa: F811
    from vllm_sail.patch.utils import patch

    with pytest.raises(RuntimeError, match="already patched"):

        @patch(
            "vllm.models.qwen4_exp.nvidia.ops.qsa_prepare",
            "qsa_prepare",
            reason="test",
            remove_when="never; test-only",
        )
        def qsa_prepare(*args, **kwargs):
            raise AssertionError("must not install")


@pytest.mark.requires_runtime
def test_model_runner_check_attention_cp_compatibility_is_rebound(
    installed_model_patches,  # noqa: F811
) -> None:
    """model_runner from-imports the cp_utils check at module scope and is its
    sole caller; the PCP worker patch must rebind that captured name, or the
    GDN/PLE exemption never reaches the call site."""
    import importlib

    from vllm_sail.patch.utils import PATCH_MARKER

    mr = importlib.import_module("vllm.v1.worker.gpu.model_runner")
    cp_utils = importlib.import_module("vllm.v1.worker.cp_utils")
    target = "vllm.v1.worker.gpu.model_runner.check_attention_cp_compatibility"
    fn = mr.check_attention_cp_compatibility
    assert getattr(fn, PATCH_MARKER, {}).get(target) is not None
    assert fn is cp_utils.check_attention_cp_compatibility


@pytest.mark.requires_runtime
def test_pcp_active_falls_back_to_the_pcp_group_without_ambient_config(
    installed_model_patches,  # noqa: F811
) -> None:
    """warmup_kernels and the eager forward run outside set_current_vllm_config,
    so _pcp_active must fall back to the persistent PCP group rather than the
    absent ambient config; otherwise the fp4 wrappers misroute PCP calls to the
    MXFP4 bodies, which reject key_positions."""
    import importlib
    import types
    from unittest import mock

    from vllm.distributed import parallel_state

    ops = importlib.import_module("vllm.models.qwen4_exp.nvidia.ops.qsa_prepare")
    fp4_globals = ops.qsa_prepare.__globals__
    pcp_active = fp4_globals["_pcp_active"]
    no_ambient = {"get_current_vllm_config_or_none": lambda: None}

    group = types.SimpleNamespace(world_size=8)
    with (
        mock.patch.object(parallel_state, "_PCP", group),
        mock.patch.dict(fp4_globals, no_ambient),
    ):
        assert pcp_active() is True
        group.world_size = 1
        assert pcp_active() is False
    with (
        mock.patch.object(parallel_state, "_PCP", None),
        mock.patch.dict(fp4_globals, no_ambient),
    ):
        assert pcp_active() is False
    # An ambient config, when present, takes precedence over the group.
    cfg = types.SimpleNamespace(
        parallel_config=types.SimpleNamespace(prefill_context_parallel_size=8)
    )
    with (
        mock.patch.object(parallel_state, "_PCP", None),
        mock.patch.dict(fp4_globals, {"get_current_vllm_config_or_none": lambda: cfg}),
    ):
        assert pcp_active() is True


@pytest.mark.requires_runtime
def test_fp4_qsa_prepare_strips_none_key_positions_when_pcp_off(
    installed_model_patches,  # noqa: F811
) -> None:
    """The PCP-aware indexer passes key_positions=None when PCP is off, but the
    MXFP4 prepare body predates that parameter. The fp4 wrapper must drop the
    None sentinel before delegating (or the non-PCP TP path raises TypeError),
    while a real PCP tensor is preserved so a misroute still fails closed."""
    import importlib
    from unittest import mock

    ops = importlib.import_module("vllm.models.qwen4_exp.nvidia.ops.qsa_prepare")
    wrapper = ops.qsa_prepare
    fp4_globals = wrapper.__globals__
    seen: dict = {}

    def fake_fp4(*args, **kwargs):
        seen.update(kwargs)
        return "fp4"

    routed = {
        "is_ppu_15": lambda: True,
        "_pcp_active": lambda: False,
        "_fp4_qsa_prepare": fake_fp4,
    }
    with mock.patch.dict(fp4_globals, routed):
        seen.clear()
        assert wrapper(key_positions=None) == "fp4"
        assert "key_positions" not in seen
        seen.clear()
        sentinel = object()
        assert wrapper(key_positions=sentinel) == "fp4"
        assert seen["key_positions"] is sentinel
