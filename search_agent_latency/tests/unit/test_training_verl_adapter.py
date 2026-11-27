"""verl_adapter 映射与断言测试（01 §6/§7.3）。"""
from __future__ import annotations

import pytest

from search_agent_latency.config import resolve_experiment
from search_agent_latency.training.verl_adapter import (
    REQUIRED_RL_FIELDS, REQUIRED_SFT_FIELDS, VERL_COMMIT,
    assert_resolved, export_resolved_yaml, resolve_verl_config)


def _dget(d, dotted):
    cur = d
    for p in dotted.split("."):
        cur = cur[p]
    return cur


def test_resolve_all_experiments():
    for name in "ABCD":
        cfg = resolve_experiment(name)
        resolved = resolve_verl_config(cfg)
        assert _dget(resolved.rl, "actor_rollout_ref.rollout.n") == 4
        assert _dget(resolved.sft, "engine.strategy") == "fsdp2"
        assert resolved.coverage_report["unconsumed"] == [], \
            f"{name} unconsumed: {resolved.coverage_report['unconsumed']}"


def test_required_fields_present():
    cfg = resolve_experiment("A")
    resolved = resolve_verl_config(cfg)
    assert_resolved(resolved)
    for k, v in REQUIRED_RL_FIELDS.items():
        cur = resolved.rl
        for p in k.split("."):
            cur = cur[p]
        assert cur == v, k


def test_assert_resolved_catches_drift():
    cfg = resolve_experiment("A")
    resolved = resolve_verl_config(cfg)
    resolved.rl["actor_rollout_ref"]["rollout"]["n"] = 8   # 篡改
    with pytest.raises(AssertionError):
        assert_resolved(resolved)


def test_unconsumed_field_fails(monkeypatch):
    cfg = resolve_experiment("A")
    cfg.data["retrieval"]["mystery_key"] = 1
    with pytest.raises(AssertionError, match="unconsumed"):
        resolve_verl_config(cfg)


def test_export_yaml(tmp_path):
    cfg = resolve_experiment("B")
    resolved = resolve_verl_config(cfg)
    path = export_resolved_yaml(resolved, tmp_path / "resolved.yaml")
    text = path.read_text()
    assert VERL_COMMIT in text
    assert "adv_estimator" in text


def test_experiment_diffs_only_allowed():
    """A/B/C/D 的 resolved rl 差异只允许来自允许清单（05 §2.1）。"""
    from search_agent_latency.config import ALLOWED_EXPERIMENT_DIFFS, config_diff

    base = resolve_experiment("A").data
    for name in "BCD":
        diffs = config_diff(base, resolve_experiment(name).data)
        for key in diffs:
            assert any(key.startswith(p) or key == p for p in ALLOWED_EXPERIMENT_DIFFS), \
                f"forbidden diff {key} in {name}"
