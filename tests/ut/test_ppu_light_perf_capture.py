# SPDX-License-Identifier: Apache-2.0
import argparse
import json
import os
import subprocess
import sys
from copy import deepcopy
from dataclasses import asdict, dataclass
from pathlib import Path
from types import SimpleNamespace

import pytest

CI_DIR = Path(__file__).resolve().parents[2] / "scripts/ci"
MEDIAN = 123.123456789


@pytest.fixture
def runner(monkeypatch):
    monkeypatch.syspath_prepend(str(CI_DIR))
    monkeypatch.syspath_prepend(str(CI_DIR.parents[1] / "tests/e2e/perf"))
    import ppu_recipe_light_perf

    return ppu_recipe_light_perf


@dataclass
class CachedRequest:
    query_len: int = 512
    kv_len: int = 33280
    num_draft_tokens: int = 0
    chunked: bool = False
    prefix_hit = True
    prefix_len = 32768


def _result(name="short"):
    rank = {
        "timing_scope": "target_only",
        "num_tokens": 640,
        "finite": True,
        "routing": "zipf",
        "latency_us": {
            "timer": "graph_events_rank_max",
            "median": MEDIAN,
            "count": 100,
            "samples_us": [MEDIAN] * 100,
        },
    }
    return {
        "case": name,
        "requests": [asdict(CachedRequest())],
        "median_us": MEDIAN,
        "ranks": [deepcopy(rank) for _ in range(8)],
    }


@pytest.mark.parametrize("mode", ["ci", "local", "unstable"])
def test_scenario_capture(tmp_path, runner, monkeypatch, mode):
    import ppu_recipe

    ci_capture = mode != "local"

    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    for file in (
        "tokenizer.json",
        "tokenizer_config.json",
        "model.safetensors.index.json",
    ):
        runner.write_json(checkpoint / file, {})
    runner.write_json(
        checkpoint / "config.json",
        {
            "model_type": "deepseek_v41",
            "text_config": {
                "quantization_config": {"quant_method": "mxfp4"},
                "sliding_window": 128,
            },
        },
    )
    output = tmp_path / "results"
    args = SimpleNamespace(
        recipe=tmp_path / "recipe.yaml",
        policy=tmp_path / "policy.yaml",
        preset="DEP_cached",
        results_dir=output,
        image_stack=tmp_path / "image-stack.json",
        capture_baseline=True,
        capture_cases="short" if ci_capture else None,
        local_checkpoint=None,
        assets_map=None,
    )
    runner.write_json(
        args.policy, {"tiers": {"light_perf": {"presets": ["DEP_cached"]}}}
    )
    runner.write_json(
        args.image_stack, {"sdk_sha256": "e" * 64, "torch_sha256": "f" * 64}
    )
    runner.write_json(tmp_path / "provenance.json", {"commits": {}})
    model = "deepseek-ai/DeepSeek-V4.1-Flash"

    def resolve(recipe, *, policy_path, tier, preset, model_dir=None):
        assert preset == args.preset and tier == "light_perf"
        return {
            "preset": preset,
            "config_digest": "a" * 64,
            "ppu_count": 8,
            "hardware": "zhenwu_m890",
            "precision": "mxfp4",
            "variant": "default",
            "server_env": {},
            "model_id": model,
            "hf_model_id": model,
            "argv": [
                "vllm",
                "bench",
                "forward",
                "--model",
                str(model_dir or model),
                "--case",
                "short=512@33280",
                "--case",
                "other=512@33280",
                "--output-json",
                "forward.json",
            ],
        }

    parser = argparse.ArgumentParser()
    parser.add_argument("--model")
    parser.add_argument("--case", action="append")
    parser.add_argument("--output-json")
    parser.set_defaults(routing="zipf", iters=20, samples=5, max_num_batched_tokens=640)
    monkeypatch.setattr(ppu_recipe, "resolve_recipe", resolve)
    monkeypatch.setattr(ppu_recipe, "_build_vllm_forward_parser", lambda **_: parser)
    for module, stub in {
        "torch": SimpleNamespace(
            cuda=SimpleNamespace(
                device_count=lambda: 8, get_device_name=lambda _: "ZW-M890P"
            )
        ),
        "vllm.platforms": SimpleNamespace(
            current_platform=SimpleNamespace(is_ppu=lambda: True)
        ),
        "huggingface_hub": SimpleNamespace(
            snapshot_download=lambda *a, **kw: checkpoint
        ),
        "vllm.benchmarks.forward.shapes": SimpleNamespace(
            parse_case=lambda raw: SimpleNamespace(
                name=raw.partition("=")[0], requests=[CachedRequest()]
            )
        ),
    }.items():
        monkeypatch.setitem(sys.modules, module, stub)

    names = ["short"] if ci_capture else ["short", "other"]

    def launch(argv, env, log, *, cwd):
        assert str(checkpoint) in argv and cwd == output
        assert Path(log.name).name == "forward.log"
        assert argv.count("--case") == len(names)
        rows = [_result(name) for name in names]
        if mode == "unstable":
            for rank in rows[0]["ranks"]:
                rank["latency_us"]["samples_us"][0] = MEDIAN * 6
        runner.write_json(cwd / "forward.json", rows)

    monkeypatch.setattr(runner, "run_benchmark", launch)
    assert runner.run(args) == (1 if mode == "unstable" else 0)
    measurement = json.loads((output / "measurement.json").read_text())
    config = measurement["config"]
    assert config["benchmark_args"][args.preset].count("--case") == len(names)
    assert (config["recipe_config_digest"] != "a" * 64) == ci_capture
    assert model in config["benchmark_args"][args.preset]
    summary = json.loads((output / "summary.json").read_text())
    baseline = output / "policy-dep-cached-light-perf.json"
    if ci_capture:
        assert not baseline.exists()
        if mode == "unstable":
            assert measurement["metrics"]["short"]["cv"] > runner.MAX_CV
            assert summary == {
                "status": "fail",
                "failure_reason": "light_perf_measurement_unstable",
                "cases": [],
            }
            report, _, _ = _publish_capture(tmp_path, outcome="failure")
            assert report == summary
            return
        assert summary["status"] == "captured"
        assert summary["cases"] == [{"case": "short", "median_us": MEDIAN}]
        args.capture_baseline = False
        with pytest.raises(ValueError, match="requires --capture-baseline"):
            runner.run(args)
    else:
        assert summary["status"] == "pass"
        assert json.loads(baseline.read_text())["metrics"] == {
            name: {"median_us": MEDIAN} for name in names
        }


@pytest.mark.parametrize(
    "invalid", ["scope", "replay", "samples", "shape", "rank", "skew"]
)
def test_invalid_scenario_measurements(tmp_path, runner, invalid):
    row = _result()
    rank = row["ranks"][-1]
    if invalid == "scope":
        rank["timing_scope"] = "target_and_sampler"
    elif invalid == "replay":
        rank["num_tokens"] = 512
    elif invalid == "samples":
        rank["latency_us"]["samples_us"].pop()
    elif invalid == "shape":
        row["requests"][0]["chunked"] = True
    elif invalid == "skew":
        rank["latency_us"]["samples_us"][0] += 1
    else:
        row["ranks"].pop()
    path = tmp_path / "forward.json"
    runner.write_json(path, [row])
    with pytest.raises(ValueError):
        runner.read_measurements(
            path, {"short": _result()["requests"]}, 8, expected_tokens={"short": 640}
        )


@pytest.mark.parametrize("bad_cv", [-1, float("nan"), float("inf"), True])
def test_invalid_capture_metric_is_not_instability(runner, bad_cv):
    metrics = {
        "noisy": {"median_us": MEDIAN, "cv": 0.36},
        "invalid": {"median_us": MEDIAN, "cv": bad_cv},
    }
    with pytest.raises(ValueError):
        runner.capture_summary(metrics, "noisy,invalid")


def test_prefix_replay_only_for_cache_hits(runner):
    other = SimpleNamespace(prefix_hit=False, query_len=512)
    case = SimpleNamespace(requests=[other, CachedRequest(), CachedRequest()])
    assert runner.scheduled_tokens(case, 128) == 512 + 2 * 640
    with pytest.raises(ValueError, match="SWA window"):
        runner.scheduled_tokens(case, None)


def _publish_capture(
    tmp_path, *, outcome="success", retention="success", capture="true", cases="short"
):
    public = tmp_path / "public"
    public.mkdir()
    (tmp_path / "recipe-phase.txt").write_text("light_perf_measurement\n")
    step = tmp_path / "step.md"
    output = tmp_path / "output"
    subprocess.run(
        [sys.executable, "-IB", str(CI_DIR / "ppu_recipe_light_perf.py"), "publish"],
        env={
            **os.environ,
            "PRIVATE_DIR": str(tmp_path),
            "PUBLIC_DIR": str(public),
            "RECIPE_OUTCOME": outcome,
            "RETENTION_OUTCOME": retention,
            "PPU_LIGHT_PERF_CAPTURE_BASELINE": capture,
            "PPU_LIGHT_PERF_CAPTURE_CASES": cases,
            "PPU_LIGHT_PERF_PRESET_CASES": "",
            "GITHUB_STEP_SUMMARY": str(step),
            "GITHUB_OUTPUT": str(output),
        },
        check=True,
    )
    report = (public / "summary.json").read_text()
    assert "private-checkpoint" not in report + step.read_text()
    return json.loads(report), output.read_text(), step.read_text()


@pytest.mark.parametrize(
    "invalid", [None, "mode", "retention", "median", "unstable", "cases"]
)
def test_publish_capture(tmp_path, runner, invalid):
    results = tmp_path / "results"
    results.mkdir()
    metrics = {"short": {"median_us": MEDIAN, "cv": 0.35}}
    summary = runner.capture_summary(metrics, "short")
    if invalid == "median":
        summary["cases"][0]["median_us"] += 1
    if invalid == "unstable":
        metrics["short"]["cv"] = 0.35001
    runner.write_json(results / "summary.json", summary)
    runner.write_json(
        results / "measurement.json",
        {"metrics": metrics, "config": "private-checkpoint"},
    )
    report, output, step = _publish_capture(
        tmp_path,
        retention="failure" if invalid == "retention" else "success",
        capture="false" if invalid == "mode" else "true",
        cases="short,short" if invalid == "cases" else "short",
    )
    if invalid:
        assert output == "status=fail\n"
        assert report["cases"] == []
    else:
        assert output == "status=captured\n"
        assert report == summary
        assert str(MEDIAN) in step


@pytest.mark.parametrize("failure", ["oom", "timeout", "unstable"])
def test_publish_failed_capture(tmp_path, runner, failure):
    results = tmp_path / "results"
    results.mkdir()
    reason = f"light_perf_measurement_{failure}"
    summary = {"status": "fail", "failure_reason": reason, "cases": []}
    runner.write_json(
        results / "summary.json", {**summary, "detail": "private-checkpoint"}
    )
    # A failed launch can leave no measurement file.
    if failure == "unstable":
        runner.write_json(
            results / "measurement.json",
            {"metrics": {"short": {"median_us": MEDIAN, "cv": 0.36}}},
        )
    report, output, step = _publish_capture(tmp_path, outcome="failure")
    assert report == summary
    assert output == "status=fail\n"
    assert f"Result: **fail** ({reason})" in step


@pytest.mark.parametrize(
    "override",
    [
        {"status": "pass"},
        {"cases": [{"case": "short", "median_us": MEDIAN}]},
        {"failure_reason": "light_perf_regression"},
        {"failure_reason": "private-checkpoint"},
    ],
)
def test_reject_invalid_capture_failure(tmp_path, runner, override):
    results = tmp_path / "results"
    results.mkdir()
    runner.write_json(
        results / "summary.json",
        {
            "status": "fail",
            "failure_reason": "light_perf_measurement_oom",
            "cases": [],
            **override,
        },
    )
    report, _, _ = _publish_capture(tmp_path, outcome="failure")
    assert report == {
        "status": "fail",
        "failure_reason": "light_perf_measurement_failed",
        "cases": [],
    }
