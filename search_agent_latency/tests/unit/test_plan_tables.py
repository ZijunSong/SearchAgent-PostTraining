"""方案表 1-12 记录面回归测试（增量记录能力，不改实验语义）。"""
from __future__ import annotations

import csv
import json

import pytest


def _ep(query_id, *, dataset="hotpotqa", qtype="bridge", answer="Paris", gold_answer="Paris",
        citations=None, grounded=True, t_e2e=10.0, ttft=1.0):
    citations = citations if citations is not None else [
        {"doc_id": "d_a", "sentence_ids": [0]}]
    return {
        "query_id": query_id, "dataset": dataset, "question_type": qtype, "subset": "",
        "profile": "latency_single", "status": "ok",
        "final_answer": {"answer": answer, "citations": citations},
        "gold": {"answer": gold_answer,
                 "support_pairs": [["d_a", 0]] if dataset == "hotpotqa" else None,
                 "paragraphs": ["d_a"] if dataset == "musique" else None},
        "grounded_success": grounded, "citation_valid": True,
        "t_e2e_s": t_e2e, "t_first_final_content_s": t_e2e * 0.6,
        "llm_requests": 5, "tool_batches": 3, "atomic_calls": 6,
        "raw_tokens": 800, "action_param_tokens": 500, "final_answer_tokens": 300,
        "input_tokens_total": 9000, "actual_uncached_input_tokens": 7000,
        "llm_ttft_s": ttft, "llm_ttft_samples": [ttft], "llm_tpot_s": 0.02,
        "tool_critical_path_s": 4.0, "compression_wall_ms": 12.0,
        "input_protocol_s": 0.05, "model_queue_s": None,
        "atomic_calls_for_errors": 6, "tool_error_count": 1,
        "protocol_fail": False, "invalid_citation": False,
        "budget_forced_final": False, "termination_reason": "natural_final",
        "prefill_tokens": 8000, "decode_tokens": 800,
    }


def test_aggregate_quality_hotpot_and_musique():
    from search_agent_latency.evaluation.metrics import aggregate_quality

    eps = [
        _ep("hotpot:1"),
        _ep("hotpot:2", answer="wrong", grounded=False, citations=[]),
        _ep("musique:1", dataset="musique", qtype="comparison"),
    ]
    agg = aggregate_quality(eps)
    assert agg["hotpotqa"]["n"] == 2
    assert agg["hotpotqa"]["em_pct"] == 50.0
    assert agg["musique"]["n"] == 1 and agg["musique"]["em_pct"] == 100.0


def test_plan_tables_fill_from_episodes(tmp_path):
    from search_agent_latency.evaluation.plan_tables import build_plan_tables

    results = {
        "A-RL": {
            "status": "OK",
            "episodes": [_ep(f"hotpot:{i}", t_e2e=8 + i) for i in range(10)],
            "quality": {},
            "summary": {},
        },
        "_mechanism": {"A_batch_runtime": {"grounded_pct": 80.0, "e2e_p50_s": 7.0,
                                           "e2e_p95_s": 12.0, "tool_rounds": 3,
                                           "output_tokens": 700,
                                           "uncached_input_tokens": 6000}},
    }
    rep = build_plan_tables(tmp_path, results=results)
    assert (tmp_path / "plan_tables" / "table01_main_quality.csv").exists()
    # 表1 A-RL 行有真实 EM（10 条全对）
    rows = list(csv.DictReader(open(tmp_path / "plan_tables" / "table01_main_quality.csv")))
    arow = next(r for r in rows if r["model"] == "A-RL")
    assert float(arow["hotpot_em_pct"]) == 100.0
    # 表4 记录行
    rows4 = list(csv.DictReader(open(tmp_path / "plan_tables" / "table04_behavior_tokens.csv")))
    a4 = next(r for r in rows4 if r["model"] == "A-RL")
    assert float(a4["llm_requests_mean"]) == 5.0
    assert float(a4["atomic_calls_mean"]) == 6.0
    # 表5 拆解行（model_queue 不可观测；ttft 有值）
    rows5 = list(csv.DictReader(open(tmp_path / "plan_tables" / "table05_latency_breakdown.csv")))
    a5 = next(r for r in rows5 if r["model"] == "A-RL")
    assert a5["model_queue_mean_s"] == "不可观测"
    assert float(a5["tool_critical_path_mean_s"]) == 4.0
    # 表7 机制行有值
    rows7 = list(csv.DictReader(open(tmp_path / "plan_tables" / "table07_mechanism_ablation.csv")))
    m = next(r for r in rows7 if r["config"] == "A_batch_runtime")
    assert float(m["grounded_pct"]) == 80.0
    # 表8 失败率（工具错误率 = 1 error / 10 eps×6 calls）
    rows8 = list(csv.DictReader(open(tmp_path / "plan_tables" / "table08_failure_rates.csv")))
    a8 = next(r for r in rows8 if r["model"] == "A-RL")
    assert float(a8["tool_error_rate_pct"]) > 0


def test_plan_tables_not_run_defaults(tmp_path):
    from search_agent_latency.evaluation.plan_tables import build_plan_tables

    rep = build_plan_tables(tmp_path, results={})
    rows = list(csv.DictReader(open(tmp_path / "plan_tables" / "table01_main_quality.csv")))
    assert rows[0]["hotpot_em_pct"] == ""   # 空=待填/NOT_RUN，不是零
    rows9 = list(csv.DictReader(open(tmp_path / "plan_tables" / "table09_training_cost.csv")))
    assert rows9[0]["sft_actual_updates"] == "NOT_RUN"
    rows11 = list(csv.DictReader(open(tmp_path / "plan_tables" / "table11_mtp_compat.csv")))
    assert len(rows11) == 8


def test_budget_log_merges_sft_and_rl(tmp_path, monkeypatch):
    import search_agent_latency.training.budget_log as bl

    monkeypatch.setattr(bl, "project_root", lambda: tmp_path)
    bl.write_training_budget("A", sft_actual_updates=128, wall_s=3600.0, gpu_count=32)
    bl.write_training_budget("A", rl_actual_iterations=200, rl_actual_exposures=51200,
                             wall_s=7200.0, gpu_count=32)
    rec = json.loads((tmp_path / "artifacts" / "runs" / "A" / "training_budget.json").read_text())
    assert rec["sft_actual_updates"] == 128
    assert rec["rl_actual_iterations"] == 200
    assert rec["rl_actual_exposures"] == 51200
    # 3600*32 + 7200*32 = 32 GPU × 3h = 96 GPU-h
    assert rec["training_gpu_hours"] == pytest.approx((3600 * 32 + 7200 * 32) / 3600.0)
