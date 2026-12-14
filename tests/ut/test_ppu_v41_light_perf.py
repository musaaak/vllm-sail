# SPDX-License-Identifier: Apache-2.0
"""Check the real Nightly policy without importing the accelerator runtime."""

import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SLUG = "deepseek-v4.1-flash"
SCENARIOS = ("prefill_only", "decode_only", "mixed", "cached", "chunked", "verify")


@pytest.fixture(scope="module")
def presets():
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(ROOT / "scripts/ci"))
        import ppu_e2e_select as selector
        import ppu_recipe

        entries = list(selector._recipe_entries(SLUG, "light_perf"))
        cases = {}
        for entry, resolved in entries:
            name = entry["preset"]
            assert entry["ppu_count"] == 8
            assert resolved["precision"] == "mxfp4"
            assert resolved["hardware"] == "zhenwu_m890"
            options = {
                k: v for k, v, _ in ppu_recipe._parse_flag_entries(resolved["argv"][3:])
            }
            assert options["--load-format"] == "dummy"
            assert options["--routing"] == "zipf"
            assert options["--seed"] == options["--kv-len-jitter"] == "0"
            assert (options["--iters"], options["--samples"]) == ("20", "5")
            assert "--exclude-sampler" in options
            if name.endswith("_verify"):
                spec = json.loads(options["--speculative-config"])
                assert spec["method"] == "dspark"
                assert spec["num_speculative_tokens"] == 5
                assert "--exclude-drafter" in options
            if name == "TP_prefill_only":
                assert options["--gpu-memory-utilization"] == "0.80"
            cases[name] = {
                key: case.split("=", 1)[1]
                for key, case in ppu_recipe.light_perf_cases(resolved).items()
            }
        jobs = selector.build_recipe_matrix(SLUG, "light_perf", capture_baseline=True)
        captures = [
            (e["preset"], e["capture_cases"].split(",")) for e in jobs["include"]
        ]
        for _, names in captures:
            if any("ctx128k" in case for case in names):
                assert len(names) == 1
        for name, expected in cases.items():
            assert [
                case for p, names in captures if p == name for case in names
            ] == list(expected)
        return cases


def test_tp_prefill_reference(presets):
    assert presets["TP_prefill_only"] == {
        f"prefill_{k}k": str(k * 1024) for k in (4, 16, 64, 100)
    }
    path = (
        ROOT
        / "tests/e2e/perf/baselines/890p"
        / f"{SLUG}-tp-prefill-only-light-perf.json"
    )
    assert (
        json.loads(path.read_text())["metrics"].keys()
        == presets["TP_prefill_only"].keys()
    )


def test_tp_contexts(presets):
    assert list(presets) == [f"TP_{scenario}" for scenario in SCENARIOS]
    _check_shapes(presets, "TP", 1, [1, 8, 32], 2048, 1024)


def _check_shapes(presets, topology, dp, batches, prompt, suffix):
    # The 32K coverage is mandatory. Long contexts can be pruned individually
    # after a documented device-capacity failure.
    for kind in ("decode", "mixed", "cached", "chunked", "verify"):
        scenario = "decode_only" if kind == "decode" else kind
        cases = presets[f"{topology}_{scenario}"]
        expected = {}
        for ctx in (32, 128):
            history = ctx * 1024
            for size in [1] if kind in ("cached", "chunked") else batches:
                n = f"{size}*" if size > 1 else ""
                key = f"{kind}_bs{size * dp}_ctx{ctx}k"
                expected[key] = {
                    "decode": f"{n}1@{history + 1}",
                    "mixed": f"{prompt},{n}1@{history + 1}",
                    "cached": f"{suffix}@{history + suffix}",
                    "chunked": f"{suffix}@{history + suffix}c",
                    "verify": f"{n}6@{history + 6}:5",
                }[kind]
            if ctx == 32:
                assert expected.items() <= cases.items()
        assert cases.items() <= expected.items()
