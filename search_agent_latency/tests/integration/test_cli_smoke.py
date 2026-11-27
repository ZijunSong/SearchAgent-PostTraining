"""CLI 集成冒烟：全子命令可解析、resolve 产物合法、缺产物时诚实 FAIL/NOT_RUN。"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def _run(*args, expect_rc: int | None = 0):
    env = {"PATH": "/usr/bin:/bin:/usr/local/bin",
           "SAL_ROOT": str(ROOT),
           "PYTHONPATH": str(ROOT / "src"),
           "HOME": "/root"}
    p = subprocess.run([sys.executable, "-m", "search_agent_latency.cli", *args],
                       capture_output=True, text=True, env=env, cwd=str(ROOT))
    if expect_rc is not None:
        assert p.returncode == expect_rc, f"{args} -> rc={p.returncode}\n{p.stdout}\n{p.stderr}"
    return p


def test_cli_help():
    p = _run("--help")
    for group in ("assets", "data", "cluster", "train", "checkpoint", "smoke",
                  "readiness", "audit", "eval", "report"):
        assert group in p.stdout


def test_train_resolve_all_experiments(tmp_path):
    for exp in "ABCD":
        out = tmp_path / f"resolved_{exp}.yaml"
        _run("train", "resolve", "--experiment", exp, "--seed", "1", "--out", str(out))
        text = out.read_text()
        assert "adv_estimator" in text and "grpo" in text
        assert "verl_commit" in text


def test_checkpoint_export_missing_is_error():
    p = _run("checkpoint", "export", "--experiment", "A", "--stage", "sft", "--step", "128",
             expect_rc=None)
    assert p.returncode != 0            # 无 checkpoint 不得假装成功


def test_data_audit_missing_is_honest(tmp_path):
    p = _run("data", "audit", "--experiment", "A", "--strict", expect_rc=None)
    # 无产物：要么非零退出，要么输出 FAIL/NOT_RUN
    assert p.returncode != 0 or any(s in p.stdout for s in ("FAIL", "NOT_RUN", "missing"))


def test_readiness_writes_reports(tmp_path):
    p = _run("readiness", "--all", "--output", str(tmp_path / "readiness.json"))
    report = json.loads((tmp_path / "readiness.json").read_text())
    assert "levels" in report and "STATIC_READY" in report["levels"]
    # 无 GPU/无集群时不得出现 TRAIN_READY=PASS
    if report["levels"].get("CLUSTER_READY", {}).get("status") != "PASS":
        assert report["levels"]["TRAIN_READY"]["status"] != "PASS"
    assert (ROOT / "reports" / "resource_preflight.json").exists()
    assert (ROOT / "reports" / "model_compatibility_pending.json").exists()


def test_audit_experiment_matrix_runs():
    p = _run("audit", "experiment-matrix", "--experiments", "A", "B", "C", "D", "--strict",
             expect_rc=None)
    assert p.returncode == 0 or "FAIL" in p.stdout or "NOT_RUN" in p.stdout


def test_train_sft_without_verl_fails_clearly(tmp_path):
    out = tmp_path / "resolved.yaml"
    _run("train", "resolve", "--experiment", "A", "--seed", "1", "--out", str(out))
    p = _run("train", "sft", "--experiment", "A", "--seed", "1",
             "--resolved-config", str(out), expect_rc=None)
    # 无 4 节点 / 无 verl：明确失败，不静默成功
    assert p.returncode != 0
