# SPDX-License-Identifier: Apache-2.0
"""Isolated PR × upstream checks never publish formal CI or promote a pin."""

import json
import os
import subprocess
from pathlib import Path

import pytest
import yaml

from scripts.ci.ppu_ci_command import Rejected
from scripts.ci.ppu_pr_canary import SMOKE_JOB, WORKFLOW, CanaryController
from tests.ut.test_ppu_ci_command import (
    BOT,
    COMMENTS,
    INPUTS,
    OLD,
    PR,
    ROOT,
    SHA,
    USER,
    make_controller,
    nightly_setup,
    permission,
    reactions,
    reply,
    states,
)

REPO = Path(__file__).resolve().parents[2]
CONFIG = yaml.safe_load((REPO / ".github/workflows" / WORKFLOW).read_text())
JOBS = CONFIG["jobs"]
REQUEST = f"/ci canary --upstream-sha {OLD}"
TARGET = {**PR, "base": {**PR["base"], "ref": "main"}}
DISPATCH = f"/actions/workflows/{WORKFLOW}/dispatches"


@pytest.mark.parametrize("mode", ["full", "cpu"])
def test_dispatch_and_validate(mode):
    body = REQUEST + (" --cpu-only" if mode == "cpu" else "")
    controller, gh, _ = nightly_setup(body)
    gh.add("GET", ROOT + "/pulls/7", TARGET).add("POST", ROOT + DISPATCH, None)
    controller.command()
    assert reactions(gh) == ["eyes", "rocket"]
    assert not states(gh)
    inputs = {**INPUTS, "mode": mode, "upstream_sha": OLD}
    assert gh.writes(DISPATCH)[0][2] == {"ref": "main", "inputs": inputs}
    assert set(inputs) == set(CONFIG[True]["workflow_dispatch"]["inputs"])
    executor, _ = setup_executor(mode)
    executor.validate()


@pytest.mark.parametrize(
    "body, access, pr",
    [
        (REQUEST, "read", TARGET),
        (REQUEST, "write", PR),
        (REQUEST, "admin", {**TARGET, "state": "closed"}),
        (REQUEST[:-1], "write", TARGET),
        (REQUEST + " --cpu-only\n/ci run", "write", TARGET),
        ("/ci canary --upstream-sha main", "write", TARGET),
    ],
)
def test_reject_invalid_command(body, access, pr):
    controller, gh, _ = nightly_setup(body, access)
    gh.add("GET", ROOT + "/pulls/7", pr)
    controller.command()
    assert reactions(gh) == ["eyes", "-1"]
    assert not gh.writes(DISPATCH) and not states(gh)


def setup_executor(mode="full", smoke="success", jobs=None):
    needs = {
        "build": {"result": "success"},
        "cpu": {"result": "success", "outputs": {"contracts": "pass", "drift": "pass"}},
        "smoke": {"result": smoke},
    }
    base, gh, _ = make_controller(
        {"inputs": {**INPUTS, "mode": mode, "upstream_sha": OLD}},
        {"DEFAULT_BRANCH": "main", "NEEDS": json.dumps(needs)},
    )
    permission(gh, value="write")
    gh.add("GET", ROOT + "/pulls/7", TARGET)
    gh.add(
        "GET",
        ROOT + "/issues/comments/42",
        {
            "user": USER,
            "issue_url": f"https://api.github.com{ROOT}/issues/7",
            "body": REQUEST + (" --cpu-only" if mode == "cpu" else ""),
        },
    )
    gh.page(COMMENTS, []).add("POST", ROOT + COMMENTS, None)
    if jobs is not None:
        gh.page("/actions/runs/900/jobs", jobs, "jobs", filter="latest")
    return CanaryController(gh, base.event, base.env), gh


@pytest.mark.parametrize(
    "change",
    [
        {"mode": "cpu"},
        {"mode": "arbitrary"},
        {"upstream_sha": SHA},
        {"head_sha": OLD},
        {"upstream_sha": "main"},
        {"force": "true"},
    ],
)
def test_executor_rejects_input_substitution(change):
    control, _ = setup_executor()
    control.event["inputs"].update(change)
    with pytest.raises(Rejected):
        control.validate()


def test_executor_rejects_comment_from_another_pr():
    control, gh = setup_executor()
    gh.add(
        "GET",
        ROOT + "/issues/comments/42",
        {
            "user": USER,
            "body": REQUEST,
            "issue_url": f"https://api.github.com{ROOT}/issues/8",
        },
    )
    with pytest.raises(Rejected, match="request comment"):
        control.validate()


def test_executor_rechecks_permissions():
    control, gh = setup_executor()
    permission(gh, value="read")
    with pytest.raises(Rejected, match="write permission"):
        control.validate()


def test_successful_report_for_exact_pair():
    control, gh = setup_executor(
        jobs=[{"name": "smoke / " + SMOKE_JOB, "conclusion": "success"}]
    )
    control.report()
    assert all(s in reply(gh) for s in ("Passed", SHA, OLD, "PPU smoke `success`"))
    assert not states(gh)


@pytest.mark.parametrize("jobs", [[], [{"name": SMOKE_JOB, "conclusion": "skipped"}]])
def test_green_wrapper_without_real_smoke_fails(jobs):
    control, gh = setup_executor(jobs=jobs)
    with pytest.raises(Rejected, match="Incomplete"):
        control.report()
    assert "unverified" in reply(gh)


def test_cpu_only_and_stale_retry():
    control, gh = setup_executor("cpu", "skipped")
    control.report()
    assert "Passed" in reply(gh) and "not requested" in reply(gh)
    gh.page(COMMENTS, [{"id": 45, "user": BOT, "body": reply(gh)}])
    gh.add("PATCH", ROOT + "/issues/comments/45", None)
    gh.add("GET", ROOT + "/pulls/7", {**TARGET, "head": {"sha": OLD}})
    with pytest.raises(Rejected, match="Outdated"):
        control.report()
    assert "Outdated" in gh.writes("/issues/comments/45")[0][2]["body"]


def test_report_whitelists_untrusted_outputs():
    control, gh = setup_executor("cpu", "skipped")
    needs = json.loads(control.env["NEEDS"])
    needs["cpu"]["outputs"]["drift"] = "@someone"
    control.env["NEEDS"] = json.dumps(needs)
    with pytest.raises(Rejected, match="Incomplete"):
        control.report()
    assert "@someone" not in reply(gh) and "not_run" in reply(gh)


def test_isolation_and_smoke_policy():
    assert set(CONFIG[True]) == {"workflow_dispatch"}
    assert CONFIG["permissions"] == {} and CONFIG["cache-mode"] == "none"
    assert set(JOBS) == {"validate", "build", "cpu", "smoke", "report"}
    assert "default_branch" in JOBS["validate"]["if"]
    assert JOBS["build"]["needs"] == "validate" and JOBS["cpu"]["needs"] == "build"
    for name in ("build", "cpu", "smoke"):
        assert set(JOBS[name]["permissions"].values()) == {"read"}
        assert "secrets" not in JOBS[name]
    for name in ("build", "smoke"):
        inputs = JOBS[name]["with"]
        assert inputs["pr_head_sha"] == "${{ inputs.head_sha }}"
        assert inputs["vllm_ref"] == "${{ inputs.upstream_sha }}"
    smoke = JOBS["smoke"]
    assert smoke["if"] == "inputs.mode == 'full' && needs.cpu.result == 'success'"
    assert smoke["with"]["pr_mode"] is True
    assert smoke["with"]["build_run_id"] == "${{ github.run_id }}"
    (model,) = json.loads(smoke["with"]["recipe_matrix"])["include"]
    policy = yaml.safe_load((REPO / model["policy_path"]).read_text())
    assert SMOKE_JOB == "Fast sanity " + model["key"]
    assert model["ppu_count"] == 1 and model["model_id"] == policy["model_id"]
    assert model["recipe_path"] == policy["recipe"]
    assert "needs.validate.result == 'success'" in JOBS["report"]["if"]
    assert JOBS["report"]["steps"][0]["with"]["ref"] == "${{ github.sha }}"


@pytest.mark.parametrize(
    "drift, rc, expected",
    [("pass", 0, 0), ("fail", 0, 1), ("not_run", 0, 1), ("pass", 1, 1)],
)
def test_cpu_step_requires_both_checks_and_exit_code(tmp_path, drift, rc, expected):
    pin = tmp_path / "trusted/.github/vllm-main-verified.commit"
    pin.parent.mkdir(parents=True)
    pin.write_text(SHA)
    # Run the real workflow shell and result parser without the SDK or network.
    stubs = r"""
    git() {
      case "$*" in
        *trusted*rev-parse*) echo "$GITHUB_SHA";;
        *candidate*rev-parse*) echo "$HEAD_SHA";;
        *rev-parse*) echo "$TARGET_SHA";;
      esac
    }
    python3() {
      case "$1 $2" in
        "-I -") command python3 "$@";;
        *" verify") [[ "$*" == *"--sail-commit $HEAD_SHA --vllm-commit $TARGET_SHA"* ]];;
        *" cpu-check")
          [[ "$*" == *"--sail-root $PWD/candidate --target-sha $TARGET_SHA"* ]] || exit 2
          [[ "$*" == *"--verified-pin-file $PWD/trusted/.github/vllm-main-verified.commit"* ]] || exit 2
          [[ "$*" == *"--acceptance-file $PWD/candidate/scripts/ci/patch_drift_acceptance.json"* ]] || exit 2
          echo "$DATA" > "${!#}"
          return "$RC";;
        *" install-cpu-deps"|"-m pip") return 0;;
        *) exit 2;;
      esac
    }
    """
    data = {
        "status": "pass",
        "patch_checks": {
            "patch_contracts": {"status": "pass"},
            "patch_drift": {"status": drift},
        },
    }
    env = dict(
        os.environ,
        HEAD_SHA=SHA,
        TARGET_SHA=OLD,
        GITHUB_SHA="c" * 40,
        GITHUB_STEP_SUMMARY=str(tmp_path / "summary"),
        GITHUB_OUTPUT=str(tmp_path / "outputs"),
        PPU_SDK=str(tmp_path / "no-sdk"),
        ACTIONS_CACHE_MODE="none",
        SAIL_PIP_INDEX_URL="unused",
        DATA=json.dumps(data),
        RC=str(rc),
    )
    step = JOBS["cpu"]["steps"][-1]
    result = subprocess.run(["bash", "-c", stubs + step["run"]], cwd=tmp_path, env=env)
    assert result.returncode == expected
    assert (tmp_path / "outputs").read_text().splitlines() == [
        "contracts=pass",
        f"drift={drift}",
    ]
