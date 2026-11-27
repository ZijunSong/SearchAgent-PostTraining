"""§17 acceptance: budget ledger accounting (A3 = sum of components, infra
spend not erased, scheduled vs nonzero steps) + config dry-run plan."""

import pytest

from training.budgets import BudgetLedger, protocol_p_table


class TestLedger:
    def test_episode_accounting_attempts_vs_valid(self):
        led = BudgetLedger("/tmp/x/b.jsonl", arm="joint", seed=42, budget_protocol="per_model")
        led.add_episodes(n_valid=60, n_attempts=64, n_infra_retries=4)
        c = led.counters
        assert c.rollout_episodes_cumulative == 60
        assert c.rollout_attempts_cumulative == 64
        assert c.infra_retries_cumulative == 4

    def test_infra_spend_not_erased(self):
        """§12.3: tokens/GPU-time spent before a timeout stays in the account."""
        led = BudgetLedger("/tmp/x/b.jsonl", arm="joint", seed=42, budget_protocol="per_model")
        led.add_invalid_batch(n=1, wasted_s2_tokens=1500, wasted_gpu_hours=0.5)
        c = led.counters
        assert c.s2_generated_tokens_cumulative == 1500
        assert c.gpu_hours_rollout_cumulative == 0.5
        assert c.invalid_batches_cumulative == 1

    def test_scheduled_vs_nonzero_steps(self):
        """§15: no-valid-gradient roles don't step but record the opportunity."""
        led = BudgetLedger("/tmp/x/b.jsonl", arm="s2_only", seed=42, budget_protocol="per_model")
        led.record_step_opportunity("s1", stepped=False)  # frozen side opportunity
        led.record_step_opportunity("s2", stepped=True)
        led.record_step_opportunity("s2", stepped=False)  # zero valid events
        c = led.counters
        assert c.scheduled_opportunities_s1 == 1 and c.optimizer_steps_s1 == 0
        assert c.scheduled_opportunities_s2 == 2 and c.optimizer_steps_s2 == 1
        with pytest.raises(ValueError):
            led.record_step_opportunity("s3", stepped=True)

    def test_component_budget_sum_for_a3(self):
        led = BudgetLedger("/tmp/x/b.jsonl", arm="independent_combine", seed=42,
                           budget_protocol="gpu_hours")
        led.add_component_budget("s1_only", {"gpu_hours": 3.0, "episodes": 100})
        led.add_component_budget("s2_only", {"gpu_hours": 5.0, "episodes": 100})
        row = led.snapshot_row(0, ["s1-0", "s2-0"])
        total = sum(v["gpu_hours"] for v in row["component_budget"].values())
        assert total == 8.0  # A3 = A1 + A2 actual spend (§12.3)

    def test_ledger_rows_append_and_load(self, tmp_path):
        p = tmp_path / "budget.jsonl"
        led = BudgetLedger(p, arm="joint", seed=42, budget_protocol="per_model")
        led.add_episodes(10, 10)
        led.append(1, ["s1-1", "s2-1"])
        rows = BudgetLedger.load(p)
        assert len(rows) == 1
        assert rows[0]["counters"]["rollout_episodes_cumulative"] == 10
        assert rows[0]["pair_version"] == ["s1-1", "s2-1"]

    def test_protocol_p_alignment(self):
        p = protocol_p_table(16384)
        assert p["s1_only"]["collected"] == 16384
        assert p["independent_combine"]["collected"] == 32768
        assert p["joint"]["s1_updated"] == p["joint"]["s2_updated"] == 16384


class TestDryRunPlan:
    def test_plan_reports_five_arm_semantics(self):
        from common.config import load_config
        from scripts.train import plan_runs
        from pathlib import Path

        base = Path(__file__).resolve().parent.parent / "configs" / "base.yaml"
        for arm, train_s1, train_s2 in [
            ("frozen", False, False), ("s1_only", True, False),
            ("s2_only", False, True), ("joint", True, True),
            ("independent_combine", False, False),
        ]:
            cfg = load_config(base, arm=arm)
            plan = plan_runs(cfg)
            assert plan["train_s1"] is train_s1 and plan["train_s2"] is train_s2
            if arm == "independent_combine":
                assert plan["composition"]["s1_from"] == "s1_only"
            if arm == "frozen":
                assert "trains nothing" in plan["note"]

    def test_question_stream_records_repetition(self):
        from scripts.train import _next_questions

        ordered = [{"task_id": f"t{i}"} for i in range(3)]
        b = _next_questions(ordered, 0, 8)  # k > n wraps with repetition
        ids = [t["task_id"] for t in b["tasks"]]
        assert len(ids) == 8 and len(set(ids)) == 3  # repetition recorded by design


class TestRewardNoForbiddenShaping:
    def test_no_gold_doc_or_agreement_terms(self):
        """§8.3: reward has exactly three terms; no KEEP-gold / S1-S2-agreement /
        big-model-call bonuses exist in the module surface."""
        import env.reward as R

        public = [n for n in dir(R) if not n.startswith("_")]
        assert not any("gold" in n.lower() or "agreement" in n.lower()
                       for n in public)
        r = R.compute_reward(task_f1=1.0, n_searches=0, n_s2_generated_tokens=0)
        assert set(r) == {"reward", "task_f1", "search_cost", "generation_cost",
                          "n_searches", "n_s2_generated_tokens"}


class TestMetricsAndBootstrap:
    def test_macro_average_equal_weight(self):
        from evaluation.metrics import aggregate, macro_average
        from evaluation.metrics import QuestionResult

        def q(tid, em):
            return QuestionResult(task_id=tid, dataset="d", em=em, f1=em,
                                  n_searches=1, n_s1_decisions=2,
                                  n_s2_generated_tokens=10, n_s2_input_tokens=20,
                                  walltime_s=1.0, status="ok", eval_seed=0,
                                  arm="joint")
        b1 = aggregate([q("a", 1.0), q("b", 0.0)], "bench1", "joint", "deterministic")
        b2 = aggregate([q("a", 0.5)] * 10, "bench2", "joint", "deterministic")
        m = macro_average([b1, b2])
        # equal weight: (0.5 + 0.5) / 2 — bench2's 10 rows don't dominate
        assert m["em_macro"] == pytest.approx(0.5)

    def test_paired_diff_requires_identical_questions(self):
        from evaluation.paired_bootstrap import paired_differences

        with pytest.raises(ValueError, match="identical question sets"):
            paired_differences({"q1": 1.0}, {"q2": 1.0})

    def test_paired_bootstrap_ci(self):
        from evaluation.paired_bootstrap import paired_bootstrap

        scores_a = {f"q{i}": 0.8 for i in range(50)}
        scores_b = {f"q{i}": 0.4 for i in range(50)}
        r = paired_bootstrap(scores_a, scores_b, n_resamples=2000, seed=0)
        assert r.mean_diff == pytest.approx(0.4)
        assert r.ci_low > 0.3 and r.ci_high <= 0.5

    def test_seed_level_clusters_rollouts(self):
        from evaluation.paired_bootstrap import seed_level_comparison

        # 3 training seeds; per-question diffs pooled across seeds (rollouts of
        # one question are clustered, not tripled — §16.4)
        per_a = {42: {f"q{i}": 0.9 for i in range(20)}, 43: {f"q{i}": 0.8 for i in range(20)},
                 44: {f"q{i}": 0.7 for i in range(20)}}
        per_b = {s: {f"q{i}": 0.5 for i in range(20)} for s in (42, 43, 44)}
        out = seed_level_comparison(per_a, per_b)
        assert out["n_seeds"] == 3
        assert len(out["question_bootstrap_ci"]) == 2
        assert out["question_bootstrap_ci"][0] > 0.1  # 20 questions, all positive

    def test_interaction_descriptor(self):
        from evaluation.metrics import interaction_descriptor

        # A3 - A1 - A2 + A0
        assert interaction_descriptor(1.0, 2.0, 4.0, 0.5) == pytest.approx(1.5)
