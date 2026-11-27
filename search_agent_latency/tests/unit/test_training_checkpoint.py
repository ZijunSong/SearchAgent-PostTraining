"""checkpoint 导出/校验/恢复测试（01 §9）。"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from search_agent_latency.training.checkpoint import (
    CheckpointError, ResumeMeta, check_resume_meta, inheritance_weights_only,
    select_retained_checkpoints, verify_export, write_resume_meta)


def test_select_retained_last_two_and_best(tmp_path):
    root = tmp_path / "checkpoints"
    for i, metric in ((32, 0.3), (64, 0.9), (96, 0.5), (128, 0.7)):
        d = root / f"step_{i:06d}"
        d.mkdir(parents=True)
        (d / "metrics.json").write_text(json.dumps({"selection_metric": metric}))
    report = select_retained_checkpoints(root)
    assert [Path(p).name for p in report["retained_last"]] == ["step_000096", "step_000128"]
    assert Path(report["best"]).name == "step_000064"          # 指标最高者，不是最后一名
    assert report["best_metric"] == 0.9 and report["best_status"] == "selected"


def test_select_retained_no_metrics_is_honest(tmp_path):
    root = tmp_path / "checkpoints"
    (root / "step_000032").mkdir(parents=True)
    report = select_retained_checkpoints(root)
    assert report["best"] is None and report["best_status"] == "not_available"
    assert report["retained_last"] == [str(root / "step_000032")]


def _fake_export(tmp_path):
    out = tmp_path / "export"
    out.mkdir()
    (out / "config.json").write_text("{}")
    (out / "tokenizer_config.json").write_text("{}")
    (out / "chat_template.jinja").write_text("x")
    (out / "preprocessor_config.json").write_text("{}")
    shards = ["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"]
    for s in shards:
        (out / s).write_bytes(b"REAL_WEIGHTS")
    (out / "model.safetensors.index.json").write_text(json.dumps({
        "weight_map": {"a": shards[0], "b": shards[1]}}))
    return out


def test_verify_export_pass(tmp_path):
    out = _fake_export(tmp_path)
    report = verify_export(out)
    assert report["status"] == "PASS"
    assert report["shards"] == 2


def test_verify_export_missing_shard(tmp_path):
    out = _fake_export(tmp_path)
    (out / "model-00002-of-00002.safetensors").unlink()
    report = verify_export(out)
    assert report["status"] == "FAIL"
    assert any("missing_shard" in p for p in report["problems"])


def test_verify_export_lfs_pointer(tmp_path):
    out = _fake_export(tmp_path)
    (out / "model-00001-of-00002.safetensors").write_bytes(b"version https://git-lfs\noid sha256:xx")
    report = verify_export(out)
    assert report["status"] == "FAIL"
    assert any("lfs_pointer" in p for p in report["problems"])


def test_resume_meta_roundtrip_and_mismatch(tmp_path):
    ckpt = tmp_path / "step_000032"
    ckpt.mkdir()
    meta = ResumeMeta(experiment="A", seed=1, stage="sft",
                      lock_hashes={"assets.json": "abc"}, query_schedule_cursor=128,
                      optimizer_step=32, checkpoint_dir=str(ckpt), rng_state_saved=True)
    write_resume_meta(meta, ckpt)
    got = check_resume_meta(ckpt, experiment="A", seed=1, stage="sft",
                            lock_hashes={"assets.json": "abc"})
    assert got.query_schedule_cursor == 128 and got.optimizer_step == 32
    with pytest.raises(CheckpointError, match="experiment"):
        check_resume_meta(ckpt, experiment="B", seed=1, stage="sft")
    with pytest.raises(CheckpointError, match="seed"):
        check_resume_meta(ckpt, experiment="A", seed=2, stage="sft")
    with pytest.raises(CheckpointError, match="lock hash"):
        check_resume_meta(ckpt, experiment="A", seed=1, stage="sft",
                          lock_hashes={"assets.json": "zzz"})
    with pytest.raises(CheckpointError, match="resume_meta.json missing"):
        check_resume_meta(tmp_path / "nope", experiment="A", seed=1, stage="sft")


def test_cross_stage_inherits_weights_only(tmp_path):
    out = _fake_export(tmp_path)
    info = inheritance_weights_only(out, "rl")
    assert info["optimizer"] == "fresh"
    assert info["weights_from"] == str(out)
    with pytest.raises(CheckpointError):
        inheritance_weights_only(tmp_path / "missing", "rl")


# ---- 2026-11-02 回归（orqyl 复盘）：verl 命名 global_step_* + merger CLI 契约 ----

def test_list_checkpoints_global_step_numeric_order(tmp_path):
    from search_agent_latency.training.checkpoint import list_checkpoints

    root = tmp_path / "ck"
    for name in ("global_step_9", "global_step_10", "global_step_100"):
        (root / name).mkdir(parents=True)
    # 字符串序会是 10/100/9；必须按数字序
    assert [p.name for p in list_checkpoints(root)] == [
        "global_step_9", "global_step_10", "global_step_100"]


def test_export_checkpoint_verl_layout_and_merger_cli(tmp_path, monkeypatch):
    import search_agent_latency.training.checkpoint as ck

    root = tmp_path / "proj"
    step = root / "artifacts" / "runs" / "A" / "sft" / "checkpoints" / "global_step_128"
    step.mkdir(parents=True)
    (step / "fsdp_config.json").write_text("{}")   # engine 布局：分片直接在 global_step_N/
    monkeypatch.setattr(ck, "project_root", lambda: root)
    monkeypatch.setattr(ck, "find_verl_merger_cli", lambda: ["python", "-m", "verl.model_merger"])

    calls: dict = {}

    def fake_run(cmd, capture_output=True, text=True):
        calls["cmd"] = list(cmd)

        class P:
            returncode = 0
            stderr = ""

        return P()

    monkeypatch.setattr(ck.subprocess, "run", fake_run)
    out = ck.export_checkpoint("A", "sft", "latest")
    cmd = calls["cmd"]
    # 锁定 commit 的 merger：`merge --backend fsdp --local_dir <ckpt> --target_dir <out>`
    assert cmd[:3] == ["python", "-m", "verl.model_merger"]
    assert cmd[3:6] == ["merge", "--backend", "fsdp"]
    assert cmd[cmd.index("--local_dir") + 1] == str(step)
    assert cmd[cmd.index("--target_dir") + 1] == str(out)
    assert (out / "export_meta.json").exists()


def test_export_checkpoint_legacy_actor_subdir_layout(tmp_path, monkeypatch):
    import search_agent_latency.training.checkpoint as ck

    root = tmp_path / "proj"
    step = root / "artifacts" / "runs" / "A" / "rl" / "checkpoints" / "global_step_200"
    actor = step / "actor"
    actor.mkdir(parents=True)
    (actor / "fsdp_config.json").write_text("{}")
    monkeypatch.setattr(ck, "project_root", lambda: root)
    monkeypatch.setattr(ck, "find_verl_merger_cli", lambda: ["python", "-m", "verl.model_merger"])
    calls: dict = {}

    def fake_run(cmd, capture_output=True, text=True):
        calls["cmd"] = list(cmd)

        class P:
            returncode = 0
            stderr = ""

        return P()

    monkeypatch.setattr(ck.subprocess, "run", fake_run)
    ck.export_checkpoint("A", "rl", 200)
    assert calls["cmd"][calls["cmd"].index("--local_dir") + 1] == str(actor)
