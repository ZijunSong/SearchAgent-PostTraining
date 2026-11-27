"""evaluation/statistics.py 单测（05 §9/§11）：配对 bootstrap 固定 seed 可复现、
比值/百分点差、Bonferroni 单侧下界、严格无损门槛与非劣界分级、相邻增量、
build_reports 空数据 NOT_RUN 与真实记录绘图。
"""
from __future__ import annotations

import json

import pytest

from search_agent_latency.evaluation import statistics as S


def paired_values(n: int = 20, a_val: float = 0.5, b_val: float = 0.55):
    a = {f"q{i}": a_val for i in range(n)}
    b = {f"q{i}": b_val for i in range(n)}
    return a, b


# ---------------------------------------------------------------------------
# paired bootstrap
# ---------------------------------------------------------------------------

def test_bootstrap_fixed_seed_reproducible():
    # 每题不同的差值 -> 重采样分布随 seed 变化
    a = {f"q{i}": 0.3 + 0.01 * i for i in range(20)}
    b = {f"q{i}": 0.35 + 0.02 * i for i in range(20)}
    r1 = S.paired_bootstrap(a, b, statistic="mean_diff_pp", seed=20261027, resamples=200)
    r2 = S.paired_bootstrap(a, b, statistic="mean_diff_pp", seed=20261027, resamples=200)
    assert r1.samples == r2.samples
    assert (r1.ci_low, r1.ci_high) == (r2.ci_low, r2.ci_high)
    r3 = S.paired_bootstrap(a, b, statistic="mean_diff_pp", seed=1, resamples=200)
    assert r3.samples != r1.samples


def test_bootstrap_mean_diff_pp_point():
    a, b = paired_values(n=30, a_val=0.5, b_val=0.55)
    r = S.paired_bootstrap(a, b, statistic="mean_diff_pp", resamples=500)
    assert r.point == pytest.approx(5.0)
    assert r.ci_low <= r.point <= r.ci_high
    assert r.n_queries == 30
    assert r.seed == S.DEFAULT_BOOTSTRAP_SEED
    assert len(r.samples) == 500


def test_bootstrap_mean_ratio_point_and_paired_keys():
    a = {"q1": 1.0, "q2": 2.0, "q3": 4.0, "qX": 99.0}   # qX 单侧出现 -> dropped
    b = {"q1": 0.5, "q2": 1.0, "q3": 2.0, "qY": 7.0}
    r = S.paired_bootstrap(a, b, statistic="mean_ratio", resamples=300)
    assert r.point == pytest.approx((0.5 + 1.0 + 2.0) / 3 / ((1.0 + 2.0 + 4.0) / 3))
    assert r.n_queries == 3
    assert set(r.dropped_ids) == {"qX", "qY"}


def test_bootstrap_rejects_unknown_statistic():
    with pytest.raises(ValueError, match="statistic"):
        S.paired_bootstrap([1.0], [1.0], statistic="p_value")


# ---------------------------------------------------------------------------
# Bonferroni 与门槛分级
# ---------------------------------------------------------------------------

def test_bonferroni_lower_bound_quantile():
    samples = [float(i) for i in range(1000)]
    lcb = S.bonferroni_lower_bound(samples, n_tests=6, alpha=0.05)
    # 单侧 1-0.05/6 -> 取 0.05/6 分位数：999*0.0083333 = 8.325
    assert lcb == pytest.approx(8.325, abs=1e-6)
    assert S.N_TESTS == 6
    assert abs((1 - S.FAMILY_ALPHA / 6) - 0.9916666666666666) < 1e-9


def test_classify_quality_gate_branches():
    assert S.classify_quality_gate(0.1, 0.3) == "pass_strict_no_loss"
    assert S.classify_quality_gate(-0.5, 0.2) == "pass_noninferior_within_margin"
    assert S.classify_quality_gate(-2.0, -0.5) == "degraded"
    assert S.classify_quality_gate(-2.0, 0.5) == "inconclusive"
    assert S.PREREGISTERED_NONINFERIORITY_MARGIN_PP == -1.0


def test_quality_comparison_reports_ci_and_bonferroni():
    a, b = paired_values(n=40, a_val=0.5, b_val=0.55)
    rep = S.quality_comparison(a, b, metric="answer_em", resamples=300)
    assert rep["point_pp"] == pytest.approx(5.0)
    assert rep["statistic"] == "mean_diff_pp"
    assert len(rep["ci"]) == 2
    bon = rep["bonferroni"]
    assert bon["n_tests"] == 6
    assert bon["one_sided_level"] == pytest.approx(1 - 0.05 / 6)
    assert bon["lower_bound_pp"] <= rep["point_pp"]
    assert rep["gate"] == "pass_strict_no_loss"
    assert rep["margin_pp"] == -1.0

    # 真实退化：CI 上界 < 0 -> degraded
    worse = {k: v - 0.2 for k, v in b.items()}
    rep2 = S.quality_comparison(a, worse, metric="grounded_success", resamples=300)
    assert rep2["gate"] == "degraded"


def test_latency_comparison_ratio_and_adjacent_increments():
    a, b = paired_values(n=30, a_val=10.0, b_val=8.0)
    rep = S.latency_comparison(a, b, metric="t_e2e_s", resamples=300)
    assert rep["point_ratio"] == pytest.approx(0.8)
    assert rep["ci"][0] <= rep["point_ratio"] <= rep["ci"][1]
    assert rep["statistic"] == "mean_ratio"

    inc = S.adjacent_increments({"A": 1.0, "B": 2.0, "C": 4.0, "D": 5.0})
    assert inc == {"B-A": 1.0, "C-B": 2.0, "D-C": 1.0}
    inc2 = S.adjacent_increments({"B-A": 0.5, "C-B": -0.2})
    assert inc2["B-A"] == 0.5 and inc2["C-B"] == -0.2 and inc2["D-C"] is None


# ---------------------------------------------------------------------------
# build_reports
# ---------------------------------------------------------------------------

REQUIRED_REPORT_FILES = (
    "main_quality.csv", "main_latency.csv", "training_budget.csv",
    "data_preparation_cost.csv", "mechanism_ablation.csv", "failures.jsonl",
    "summary.md", "reproducibility_manifest.json",
)


def test_build_reports_not_run_without_data(tmp_path):
    out = tmp_path / "reports"
    result = S.build_reports(out, results={})
    assert result["status"] == "NOT_RUN"
    for name in REQUIRED_REPORT_FILES:
        assert (out / name).exists(), name
    # 无数据留空/NOT_RUN，不填模拟值
    quality = (out / "main_quality.csv").read_text()
    assert "NOT_RUN" in quality
    assert "point_pp" in quality.splitlines()[0]
    summary_md = (out / "summary.md").read_text()
    assert "NOT_RUN" in summary_md
    assert "pooled-corpus" in summary_md  # 05 §11 Web 边界声明
    manifest = json.loads((out / "reproducibility_manifest.json").read_text())
    assert manifest["preregistered"]["noninferiority_margin_pp"] == -1.0
    assert manifest["preregistered"]["bootstrap_seed"] == 20261027
    assert manifest["preregistered"]["n_tests"] == 6
    assert manifest["reports_status"] == "NOT_RUN"
    # 图：matplotlib 不可用或无数据 -> NOT_RUN 说明文件，不得伪造图
    assert (out / "quality_latency_frontier_NOT_RUN.txt").exists()
    assert not (out / "quality_latency_frontier.pdf").exists()
    note = (out / "quality_latency_frontier_NOT_RUN.txt").read_text()
    assert "NOT_RUN" in note and "no fabricated figure" in note


def test_build_reports_with_real_records_fills_tables_and_plot(tmp_path):
    results = {}
    for exp, em, t_e2e in (("A", 0.50, 12.0), ("B", 0.52, 9.0),
                           ("C", 0.51, 8.5), ("D", 0.515, 8.0)):
        results[exp] = {
            "status": "OK",
            "summary": {"profile": "latency_single",
                        "timing": {"t_e2e_s": {"n": 10, "mean": t_e2e, "p50": t_e2e,
                                               "p90": t_e2e, "p95": t_e2e}}},
            "quality": {"answer_em": {"point_pp": em * 100, "stage": "rl",
                                      "ci_low_pp": em * 100 - 1, "ci_high_pp": em * 100 + 1,
                                      "lower_bound_pp": em * 100 - 2,
                                      "gate": "pass_strict_no_loss",
                                      "gate_bonferroni": "pass_strict_no_loss",
                                      "n_queries": 1024}},
            "episodes": [{"query_id": "q1", "status": "ok"}],
        }
    out = tmp_path / "reports"
    result = S.build_reports(out, results=results)
    assert result["status"] == "OK"
    quality = (out / "main_quality.csv").read_text().splitlines()
    assert quality[0].startswith("experiment,stage,metric")
    assert any(line.startswith("B,rl,answer_em") for line in quality)
    latency = (out / "main_latency.csv").read_text()
    assert "t_e2e_s" in latency and "9.0" in latency
    manifest = json.loads((out / "reproducibility_manifest.json").read_text())
    assert manifest["reports_status"] == "OK"
    pdf = out / "quality_latency_frontier.pdf"
    if pdf.exists():  # matplotlib 可用时必须是真实 PDF
        assert pdf.read_bytes()[:4] == b"%PDF"
    else:
        assert (out / "quality_latency_frontier_NOT_RUN.txt").exists()


def test_build_reports_reads_results_dir(tmp_path):
    rdir = tmp_path / "eval"
    (rdir / "A").mkdir(parents=True)
    (rdir / "A" / "summary.json").write_text(json.dumps({
        "status": "OK", "profile": "latency_load8",
        "timing": {"t_e2e_s": {"n": 2, "mean": 3.0, "p50": 3.0, "p90": 3.0, "p95": 3.0}},
    }), encoding="utf-8")
    (rdir / "A" / "episodes.jsonl").write_text(
        json.dumps({"query_id": "q1", "status": "ok"}) + "\n", encoding="utf-8")
    out = tmp_path / "reports"
    S.build_reports(out, results_dir=rdir)
    latency = (out / "main_latency.csv").read_text()
    assert "A,latency_load8,t_e2e_s" in latency
    assert "B,,,,,,,,NOT_RUN" in latency
