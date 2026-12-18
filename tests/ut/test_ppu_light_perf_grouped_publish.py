# SPDX-License-Identifier: Apache-2.0
"""Validate grouped public evidence across the isolated runner boundary."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

CI = Path(__file__).resolve().parents[2] / "scripts/ci"


@pytest.mark.parametrize(
    "mode, expected_status",
    [
        ("capture", "captured"),
        ("regression", "pass"),
        ("slow", "fail"),
        ("oom", "fail"),
        ("timeout", "fail"),
        ("failed", "fail"),
        ("missing", "fail"),
        ("wrong_median", "fail"),
        ("extra_preset", "fail"),
        ("unstable", "fail"),
        ("no_retention", "fail"),
        ("failed_worker", "fail"),
    ],
)
def test_grouped_publisher(tmp_path, monkeypatch, mode, expected_status):
    monkeypatch.syspath_prepend(str(CI))
    import ppu_notify_nightly as notify
    import ppu_recipe_light_perf as perf

    capture = mode not in {"regression", "slow", "wrong_median"}
    expected = {"TP_decode_only": ["bs8", "bs1"], "TP_cached": ["cached"]}
    results = tmp_path / "results"
    results.mkdir()
    public = tmp_path / "ppu-recipe-light_perf-model-tp-1-1"
    public.mkdir()
    gh_summary = tmp_path / "step.md"
    measurements = {}
    reports = {}
    for preset, names in expected.items():
        metrics = {name: {"median_us": 100, "cv": 0.35} for name in names}
        current = {"metrics": metrics, "provenance": {"private": "private-content"}}
        measurements[preset] = current
        if capture:
            reports[preset] = perf.capture_summary(metrics, ",".join(names))
        else:
            baseline = {name: {"median_us": 100} for name in names}
            if mode == "slow" and preset == "TP_cached":
                baseline["cached"]["median_us"] = 90
            reports[preset] = perf.assess(
                current, {"schema_version": 1, "metrics": baseline}
            )
    if mode == "slow":
        reports["TP_decode_only"] = perf._failure("light_perf_config_mismatch")
    launch_failure = mode in {"oom", "timeout", "failed"}
    if launch_failure:
        measurements["TP_decode_only"]["metrics"]["bs8"]["cv"] = 0.36
        reports["TP_decode_only"] = perf._failure("light_perf_measurement_unstable")
        del measurements["TP_cached"]
        reports["TP_cached"] = perf._failure(f"light_perf_measurement_{mode}")
    report = {**reports["TP_cached"], "presets": reports}
    del report["cases"]
    if mode == "missing":
        del measurements["TP_cached"]
    if mode == "wrong_median":
        measurements["TP_cached"]["metrics"]["cached"]["median_us"] = 105
    if mode == "extra_preset":
        reports["private-content"] = reports["TP_cached"]
    if mode == "unstable":
        measurements["TP_cached"]["metrics"]["cached"]["cv"] = 0.35001
    perf.write_json(results / "summary.json", report)
    perf.write_json(results / "measurement.json", {"presets": measurements})
    subprocess.run(
        [sys.executable, "-IB", str(CI / "ppu_recipe_light_perf.py"), "publish"],
        env={
            **os.environ,
            "PPU_LIGHT_PERF_CAPTURE_BASELINE": str(capture).lower(),
            "PPU_LIGHT_PERF_PRESET_CASES": json.dumps(expected),
            "PRIVATE_DIR": str(tmp_path),
            "PUBLIC_DIR": str(public),
            "RECIPE_OUTCOME": "failure"
            if launch_failure or mode in {"failed_worker", "slow"}
            else "success",
            "RETENTION_OUTCOME": "failure" if mode == "no_retention" else "success",
            "GITHUB_STEP_SUMMARY": str(gh_summary),
            "GITHUB_OUTPUT": str(tmp_path / "output"),
        },
        check=True,
    )
    output = (public / "summary.json").read_text()
    assert "private-content" not in output + gh_summary.read_text()
    assert json.loads(output)["status"] == expected_status
    assert (tmp_path / "output").read_text() == f"status={expected_status}\n"
    if launch_failure or mode in {"capture", "regression", "slow"}:
        assert (
            f"Result: **{expected_status}** ({report['failure_reason']})"
            in gh_summary.read_text()
        )
        assert json.loads(output) == report
        assert all(name in gh_summary.read_text() for name in expected)
    if mode == "slow":
        assert notify.light_perf_evidence(tmp_path, "model-tp", 1, 1)[:2] == (
            "fail",
            "lightweight performance regression",
        )
    if mode == "regression":
        assert notify.light_perf_evidence(tmp_path, "model-tp", 1, 1)[0] == "pass"
        reports["TP_cached"]["cases"] = []
        perf.write_json(public / "summary.json", report)
        with pytest.raises(ValueError, match="Missing"):
            notify.light_perf_evidence(tmp_path, "model-tp", 1, 1)
