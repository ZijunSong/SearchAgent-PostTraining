"""evaluation/audit.py 单测（05 §2）：允许差异 vs 违规差异、lineage 泄漏、
数据集同 query 集/schedule/预算，以及缺产物 FAIL/NOT_RUN 不放行。
"""
from __future__ import annotations

import json

import pytest

from search_agent_latency.evaluation import audit as A


def base_cfg(**overrides) -> dict:
    """合成实验配置：满足 05 §2.2 必须全同字段。"""
    cfg = {
        "experiment": "A",
        "assets": {"model_repo": "Qwen/Qwen3.8-27B", "model_dtype": "bfloat16",
                   "thinking": False},
        "agent": {"max_calls_per_turn": 1, "executor": "serial",
                  "observation_mode": "standard"},
        "sft": {"data_view": "A"},
        "rl": {"data_view": "A"},
        "runtime": {"observation_mode": "standard", "executor": "serial",
                    "max_calls_per_turn": 1},
        "training": {
            "sft": {"unique_queries": 8192, "epochs": 2, "lr": 5.0e-6,
                    "global_batch_size": 128, "loss": "sequence_mean_assistant_token_mean"},
            "rl": {"iterations": 200, "prompt_batch_size": 64, "samples_per_prompt": 4,
                   "kl_coef": 0.01},
        },
        "retrieval": {"top_k": 5},
        "protocol": {"read_window_max_tokens": 1024},
        "budget": {"max_atomic_calls": 12, "max_assistant_turns": 13},
    }
    for dotted, value in overrides.items():
        node = cfg
        parts = dotted.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = value
    return cfg


# ---------------------------------------------------------------------------
# audit_experiment_matrix
# ---------------------------------------------------------------------------

def test_matrix_passes_on_real_repo_configs():
    """真实 configs/A-D 只含 05 §2.1 允许差异 -> PASS。"""
    report = A.audit_experiment_matrix(["A", "B", "C", "D"], strict=True)
    assert report["status"] == "PASS", report.get("violations") or report.get("errors")
    assert report["violation_count"] == 0


def test_matrix_allows_documented_diffs():
    configs = {
        "A": base_cfg(),
        "B": base_cfg(**{"experiment": "B",
                         "agent.max_calls_per_turn": 2,
                         "agent.executor": "parallel",
                         "sft.data_view": "B", "rl.data_view": "B",
                         "runtime.executor": "parallel",
                         "runtime.max_calls_per_turn": 2}),
    }
    report = A.audit_experiment_matrix(["A", "B"], configs=configs)
    assert report["status"] == "PASS"
    pair = report["pairs"][0]
    assert "agent.max_calls_per_turn" in pair["allowed_diffs"]
    assert pair["violating_diffs"] == {}


def test_matrix_fails_on_forbidden_diffs():
    configs = {
        "A": base_cfg(),
        "B": base_cfg(**{"experiment": "B",
                         "training.sft.lr": 1.0e-5,           # 优化器必须全同
                         "budget.max_atomic_calls": 24,        # 预算必须全同
                         "retrieval.top_k": 10}),              # 检索口径必须全同
    }
    report = A.audit_experiment_matrix(["A", "B"], configs=configs)
    assert report["status"] == "FAIL"
    keys = {v["key"] for v in report["violations"]}
    assert {"training.sft.lr", "budget.max_atomic_calls", "retrieval.top_k"} <= keys


def test_matrix_missing_config_not_passed():
    report = A.audit_experiment_matrix(["A", "B", "NOPE"], strict=False,
                                       configs={"A": base_cfg(), "B": base_cfg()})
    assert report["status"] in ("NOT_RUN", "FAIL")
    assert report["status"] != "PASS"
    assert "NOPE" in report["errors"]
    strict = A.audit_experiment_matrix(["A", "B", "NOPE"], strict=True,
                                       configs={"A": base_cfg(), "B": base_cfg()})
    assert strict["status"] == "FAIL"


# ---------------------------------------------------------------------------
# audit_lineage
# ---------------------------------------------------------------------------

def splits_doc(dev_ids, eval_ids) -> dict:
    return {"splits": {
        "dev_quality": {"query_ids": dev_ids},
        "dev_latency": {"query_ids": []},
        "hotpot_eval": {"query_ids": eval_ids},
        "musique_eval": {"query_ids": []},
    }}


def test_lineage_passes_when_disjoint():
    report = A.audit_lineage(
        ["A", "B"], strict=True,
        splits=splits_doc(["dev1", "dev2"], ["ev1"]),
        training_lineage={
            "A": {"query_ids": ["t1", "t2"], "lineage_query_ids": ["t1"]},
            "B": {"query_ids": ["t1", "t2"], "lineage_query_ids": []},
        })
    assert report["status"] == "PASS"
    assert report["n_eval_query_ids"] == 3
    assert report["leaks"] == []


def test_lineage_fails_on_eval_query_leakage():
    report = A.audit_lineage(
        ["A"], strict=False,
        splits=splits_doc(["dev1"], ["ev1"]),
        training_lineage={"A": {"query_ids": ["t1", "ev1"], "lineage_query_ids": []}})
    assert report["status"] == "FAIL"
    assert report["leaks"][0]["experiment"] == "A"
    assert "ev1" in report["leaks"][0]["overlap"]


def test_lineage_missing_artifacts_not_passed(tmp_path):
    report = A.audit_lineage(["A"], strict=False, root=tmp_path)
    assert report["status"] == "NOT_RUN"
    assert report["missing_artifacts"]
    strict = A.audit_lineage(["A"], strict=True, root=tmp_path)
    assert strict["status"] == "FAIL"


def test_lineage_reads_sample_order_from_disk(tmp_path):
    (tmp_path / "manifests").mkdir()
    (tmp_path / "manifests" / "splits.json").write_text(
        json.dumps(splits_doc(["dev1"], ["ev1"])), encoding="utf-8")
    d = tmp_path / "artifacts" / "data" / "A"
    d.mkdir(parents=True)
    (d / "sample_order.json").write_text(json.dumps({
        "artifacts": {"sft_train.parquet": {"query_id_order": ["t1", "t2"]}},
    }), encoding="utf-8")
    report = A.audit_lineage(["A"], strict=True, root=tmp_path)
    assert report["status"] == "PASS"
    assert report["per_experiment"]["A"]["n_train_query_ids"] == 2


# ---------------------------------------------------------------------------
# audit_datasets
# ---------------------------------------------------------------------------

def test_datasets_pass_when_identical():
    ids = [f"t{i}" for i in range(4)]
    datasets = {
        "A": {"sft_query_ids": ids, "schedule_sha256": "s" * 8},
        "B": {"sft_query_ids": list(ids), "schedule_sha256": "s" * 8},
    }
    report = A.audit_datasets(["A", "B"], strict=True, datasets=datasets,
                              configs={"A": base_cfg(), "B": base_cfg()},
                              expected_sft_count=4)
    assert report["status"] == "PASS", report["problems"] or report["training_budget_problems"]
    assert report["expected_sft_count"] == 4


def test_datasets_fail_on_count_ids_schedule_and_budget():
    ids = [f"t{i}" for i in range(4)]
    datasets = {
        "A": {"sft_query_ids": ids, "schedule_sha256": "s" * 8},
        "B": {"sft_query_ids": ids[:-1] + ["tX"], "schedule_sha256": "z" * 8},
    }
    report = A.audit_datasets(
        ["A", "B"], strict=False, datasets=datasets,
        configs={"A": base_cfg(), "B": base_cfg(**{"training.rl.iterations": 100})},
        expected_sft_count=4)
    assert report["status"] == "FAIL"
    problems = {p["problem"] for p in report["problems"]}
    assert "sft_query_ids_not_identical" in problems
    assert "rl_schedule_not_identical" in problems
    assert any(p["key"] == "training.rl.iterations"
               for p in report["training_budget_problems"])

    short = {"A": {"sft_query_ids": ["t0"], "schedule_sha256": "s" * 8},
             "B": {"sft_query_ids": ["t0"], "schedule_sha256": "s" * 8}}
    rep2 = A.audit_datasets(["A", "B"], datasets=short,
                            configs={"A": base_cfg(), "B": base_cfg()},
                            expected_sft_count=8192)
    assert rep2["status"] == "FAIL"
    assert any(p["problem"] == "sft_count_mismatch" for p in rep2["problems"])


def test_datasets_default_expected_count_is_8192():
    import inspect

    sig = inspect.signature(A.audit_datasets)
    assert sig.parameters["expected_sft_count"].default == 8192


def test_datasets_missing_artifacts_not_passed(tmp_path):
    report = A.audit_datasets(["A"], strict=False, root=tmp_path,
                              configs={"A": base_cfg()})
    assert report["status"] == "NOT_RUN"
    assert report["missing_artifacts"]
    strict = A.audit_datasets(["A"], strict=True, root=tmp_path,
                              configs={"A": base_cfg()})
    assert strict["status"] == "FAIL"


# ---------------------------------------------------------------------------
# 03 §2/§7 终止类别区分：提前结束 / 缺证据结束 / 预算强制结束
# ---------------------------------------------------------------------------

def _traj_for_termination(final_answer="Alice", *, budget_forced=False, show_gold=True):
    """合成轨迹：可选显示 gold 支持句、可选预算强制结束。"""
    import json as _json

    sents = ["Alice built the old mill", "It opened in 1901"]
    read_content = _json.dumps({
        "doc_id": "d1", "title": "t", "window_start": {"sid": 0, "offset": 0},
        "next_cursor": None,
        "sentences": ([{"sid": i, "text": t, "start_offset": 0, "end_offset": len(t),
                        "is_complete": True} for i, t in enumerate(sents)]
                      if show_gold else
                      [{"sid": 9, "text": "other", "start_offset": 0, "end_offset": 5,
                        "is_complete": True}]),
    }, ensure_ascii=False, separators=(",", ":"))
    msgs = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"type": "function", "id": "c0",
             "function": {"name": "read", "arguments": {"doc_id": "d1"}}}]},
        {"role": "tool", "content": read_content, "tool_call_id": "c0"},
    ]
    final = {"role": "assistant", "content": _json.dumps(
        {"answer": final_answer,
         "citations": [{"doc_id": "d1", "sentence_ids": [0, 1]}]}), "tool_calls": []}
    if not budget_forced:
        msgs.append(final)
    return {
        "query_id": "qT", "messages": msgs, "final_answer": final_answer,
        "citations": [{"doc_id": "d1", "sentence_ids": [0, 1]}],
        "stats": {"atomic_calls": 1, "assistant_turns": 2 if not budget_forced else 1,
                  "generated_tokens": 30, "max_tokens_per_turn": 512,
                  "budget_forced_final": budget_forced,
                  "termination_reason": "budget_forced_final" if budget_forced else "natural_final"},
    }


_TERM_GOLD = {"answer": "Alice", "answer_aliases": [],
              "gold_support": [{"doc_id": "d1", "sid": 0}, {"doc_id": "d1", "sid": 1}]}


def test_classify_early_final_with_full_gold_visibility():
    info = A.classify_final_category(_traj_for_termination(), _TERM_GOLD)
    assert info["category"] == A.TERMINATION_CATEGORY_EARLY
    assert info["natural_final"] and not info["budget_forced"] and not info["premature"]
    assert info["coverage"] == 1
    # 覆盖完整后只有最终回答这一决策轮（口径：含作答轮，见 early_stop.post_coverage_extra_rounds）
    assert info["post_coverage_extra_rounds"] == 1


def test_classify_missing_evidence_final_when_gold_not_visible():
    info = A.classify_final_category(_traj_for_termination(show_gold=False), _TERM_GOLD)
    assert info["category"] == A.TERMINATION_CATEGORY_MISSING_EVIDENCE
    assert info["premature"] and info["natural_final"]
    assert info["coverage"] == 0


def test_classify_budget_forced_final():
    info = A.classify_final_category(_traj_for_termination(budget_forced=True), _TERM_GOLD)
    assert info["category"] == A.TERMINATION_CATEGORY_BUDGET
    assert info["budget_forced"] and not info["natural_final"]


def test_classify_empty_trajectory_is_other():
    info = A.classify_final_category({"query_id": "q", "messages": []}, _TERM_GOLD)
    assert info["category"] == A.TERMINATION_CATEGORY_OTHER


def test_summarize_termination_categories_rates():
    rows = [
        dict(_traj_for_termination(), query_id="q1"),
        dict(_traj_for_termination(show_gold=False), query_id="q2"),
        dict(_traj_for_termination(budget_forced=True), query_id="q3"),
    ]
    out = A.summarize_termination_categories(rows, {"q1": _TERM_GOLD, "q2": _TERM_GOLD,
                                                    "q3": _TERM_GOLD})
    assert out["n_trajectories"] == 3
    assert out["category_counts"][A.TERMINATION_CATEGORY_EARLY] == 1
    assert out["category_counts"][A.TERMINATION_CATEGORY_MISSING_EVIDENCE] == 1
    assert out["category_counts"][A.TERMINATION_CATEGORY_BUDGET] == 1
    assert abs(out["natural_final_rate"] - 2 / 3) < 1e-9
    assert abs(out["budget_forced_final_rate"] - 1 / 3) < 1e-9
    assert abs(out["premature_final_rate"] - 1 / 3) < 1e-9
    # 缺 labels 的轨迹如实跳过
    out2 = A.summarize_termination_categories(rows, {"q1": _TERM_GOLD})
    assert out2["n_skipped_missing_labels"] == 2


def test_compare_termination_categories_paired():
    b_rows = [dict(_traj_for_termination(), query_id="q1")]
    c_rows = [dict(_traj_for_termination(show_gold=False), query_id="q1")]
    out = A.compare_termination_categories(b_rows, c_rows, {"q1": _TERM_GOLD})
    assert out["n_paired"] == 1
    assert out["category_transitions"] == {
        f"{A.TERMINATION_CATEGORY_EARLY}->{A.TERMINATION_CATEGORY_MISSING_EVIDENCE}": 1}
    assert "post_coverage_extra_rounds 仅离线统计" in out["post_coverage_note"]
