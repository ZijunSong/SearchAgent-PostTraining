"""§17 acceptance: action/controller semantics + token masks + full-loop run."""

import asyncio

import pytest

from env.controller import (
    EpisodeBudget,
    controller_keep,
    next_stop_decision,
)
from env.reward import alias_max_score, episode_reward
from policies.stub_engine import StubS2Engine, StubTokenizer
from rollout.dual_search_loop import DeterministicTruncator, DualSearchLoop, LoopConfig
from rollout.group_collector import GroupCollector
from rollout.records import validate_group
from scripts.runtime import STUB_LABEL_SPACES


def make_loop(seed=42, max_search_calls=6):
    from policies.s2_adapter import S2ProtocolAdapter

    cfg = LoopConfig(
        max_search_calls=max_search_calls, retrieval_top_k=5, max_keep_docs=3,
        max_s1_input_tokens=2048, max_query_generated_tokens=1024,
        reserve_final_generated_tokens=1024, max_s2_generated_tokens_total=8192,
    )
    tok = StubTokenizer()
    adapter = S2ProtocolAdapter(engine=StubS2Engine(), tokenizer=tok, max_context_tokens=16384)
    from policies.s1_worker import S1PolicyWorker

    s1 = S1PolicyWorker(model_path="stub", label_spaces=STUB_LABEL_SPACES,
                        version="s1-0", seed=seed, training_enabled=False)
    corpus = [{"doc_id": f"d{i}", "title": f"Doc {i}",
               "text": f"content {i} with the answer keyword{i}"} for i in range(1, 9)]
    from env.retrieval_client import OfflineCorpusRetriever

    retr = OfflineCorpusRetriever(corpus, "wiki_stub", "rev0")
    return DualSearchLoop(
        cfg=cfg, s2_adapter=adapter, s1_sampler=s1, retriever=retr,
        s1_tokenizer=tok, s1_label_spaces=STUB_LABEL_SPACES,
        truncator=DeterministicTruncator(4096), seed=seed,
    )


TASK = {
    "task_id": "hotpotqa/train/x1",
    "dataset": "hotpotqa",
    "public_view": {"task_id": "hotpotqa/train/x1", "question": "who did the thing?",
                    "corpus_id": "wiki_stub"},
    "answers": ["answer1"],
}


class TestControllerKeep:
    def test_keep_first_three_in_retriever_order(self):
        docs = [{"doc_id": f"d{i}"} for i in range(5)]
        r = controller_keep(docs, ["DROP", "KEEP", "DROP", "KEEP", "KEEP"], max_keep=3)
        assert r.kept == [1, 3, 4]
        assert not r.fallback_keep

    def test_keep_truncated_at_max(self):
        docs = [{"doc_id": f"d{i}"} for i in range(5)]
        r = controller_keep(docs, ["KEEP"] * 5, max_keep=3)
        assert r.kept == [0, 1, 2]  # retriever order, never S1-probability order

    def test_all_drop_fallback_rank1(self):
        docs = [{"doc_id": f"d{i}"} for i in range(5)]
        r = controller_keep(docs, ["DROP"] * 5, max_keep=3)
        assert r.kept == [0] and r.fallback_keep
        assert r.raw_actions == ["DROP"] * 5  # raw actions preserved for audit

    def test_no_docs_no_fallback(self):
        r = controller_keep([], [], max_keep=3)
        assert r.kept == [] and not r.fallback_keep


class TestStopDecision:
    def test_last_round_forced_no_sampling(self):
        b = EpisodeBudget(6, 8192, 1024, 1024, searches_used=5)
        d = next_stop_decision(turn=5, budget=b, sampled_stop_action=None)
        assert d.forced and d.forced_reason == "last_round"
        assert not d.policy_gradient_eligible

    def test_sampled_stop_honored(self):
        b = EpisodeBudget(6, 8192, 1024, 1024)
        d = next_stop_decision(turn=2, budget=b, sampled_stop_action="STOP")
        assert d.action == "STOP" and d.policy_gradient_eligible

    def test_budget_exhaustion_forced(self):
        b = EpisodeBudget(6, 8192, 1024, 1024, generated_so_far=8192 - 1024)
        d = next_stop_decision(turn=2, budget=b, sampled_stop_action=None)
        assert d.forced and d.forced_reason == "generation_budget"

    def test_missing_sampled_action_raises(self):
        b = EpisodeBudget(6, 8192, 1024, 1024)
        with pytest.raises(ValueError):
            next_stop_decision(turn=2, budget=b, sampled_stop_action=None)

    def test_reserve_protects_final_budget(self):
        b = EpisodeBudget(6, 8192, 1024, 1024, generated_so_far=7300)
        # remaining = 892 < reserve -> query budget 0 -> must stop
        assert b.query_call_budget() == 0
        assert b.must_stop_for_budget()
        assert b.final_call_budget() >= 1024


class TestReward:
    def test_reward_formula(self):
        from env.reward import compute_reward

        r = compute_reward(task_f1=1.0, n_searches=6, n_s2_generated_tokens=8192)
        assert r["reward"] == pytest.approx(1.0 - 0.05 - 0.02)
        r2 = compute_reward(task_f1=0.5, n_searches=3, n_s2_generated_tokens=4096)
        assert r2["reward"] == pytest.approx(0.5 - 0.025 - 0.01)

    def test_invalid_output_scores_zero_but_stays(self):
        r = episode_reward(final_answer=None, answers=["x"], model_invalid=True,
                           n_searches=6, n_s2_generated_tokens=500)
        assert r["task_f1"] == 0.0 and r["task_em"] == 0.0
        assert r["n_searches"] == 6  # costs still recorded

    def test_alias_max(self):
        f1, em = alias_max_score("the big cat", ["a cat", "big cat"])
        assert em == 1.0 and f1 == 1.0


class TestBinaryEmReward:
    """protocol v1.2 (2026-11-07 A2 retrain): R = 1.0*EM + 0.1*format_ok,
    strictly three levels 1.1 / 0.1 / 0.0, no cost terms."""

    def test_three_levels_exact(self):
        from env.reward import episode_reward as er

        # format ok + correct -> 1.1
        r = er(final_answer="paris", answers=["paris"], model_invalid=False,
               n_searches=3, n_s2_generated_tokens=500, task_metric="binary_em")
        assert r["reward"] == pytest.approx(1.1)
        assert r["format_ok"] == 1.0 and r["task_em"] == 1.0
        # format ok + wrong -> 0.1 (partial F1 grazing must NOT leak in)
        r = er(final_answer="london bridge", answers=["paris"], model_invalid=False,
               n_searches=3, n_s2_generated_tokens=500, task_metric="binary_em")
        assert r["reward"] == pytest.approx(0.1)
        # format failure -> 0.0 (invalid output)
        r = er(final_answer=None, answers=["paris"], model_invalid=True,
               n_searches=3, n_s2_generated_tokens=500, task_metric="binary_em")
        assert r["reward"] == pytest.approx(0.0)
        assert r["task_f1"] == 0.0 and r["task_em"] == 0.0

    def test_partial_f1_scores_as_wrong(self):
        """EM is binary: 0 < F1 < 1 answers score exactly 0.1, never between."""
        from env.reward import episode_reward as er

        r = er(final_answer="the capital of france is paris", answers=["paris"],
               model_invalid=False, n_searches=1, n_s2_generated_tokens=100,
               task_metric="binary_em")
        assert r["reward"] == pytest.approx(0.1)

    def test_no_cost_terms(self):
        """binary_em has no search/generation cost: reward identical regardless
        of consumption (recorded in breakdown as 0.0)."""
        from env.reward import episode_reward as er

        r1 = er(final_answer="paris", answers=["paris"], model_invalid=False,
                n_searches=0, n_s2_generated_tokens=0, task_metric="binary_em")
        r2 = er(final_answer="paris", answers=["paris"], model_invalid=False,
                n_searches=6, n_s2_generated_tokens=8192, task_metric="binary_em")
        assert r1["reward"] == r2["reward"] == pytest.approx(1.1)
        assert r1["search_cost"] == 0.0 and r1["generation_cost"] == 0.0

    def test_default_metric_unchanged(self):
        """v1.1 default: episode_reward without task_metric keeps the F1 formula."""
        r = episode_reward(final_answer="big cat", answers=["big cat"],
                           model_invalid=False, n_searches=6, n_s2_generated_tokens=8192)
        assert r["reward"] == pytest.approx(1.0 - 0.05 - 0.02)
        assert r["task_metric"] == "alias_max_token_f1"


class TestFullLoop:
    def test_episode_runs_and_records_events(self):
        loop = make_loop()
        rec = asyncio.run(loop.run_episode(
            TASK, ("s1-0", "s2-0"), "g1", "g1::e0", rollout_index=0))
        assert rec.status in ("ok", "s1_stop", "forced_stop")
        assert rec.n_searches >= 1  # first turn always searches
        assert rec.n_s1_decisions >= 1
        assert rec.s2_events and rec.s2_events[0].call_type == "query"
        assert rec.s2_events[-1].call_type == "final"
        # every event carries the actual input tokens (call-level replay)
        for e in rec.s1_events:
            assert e.input_ids and e.attention_mask
            assert e.schema_hash
        for e in rec.s2_events:
            assert e.prompt_ids and e.response_ids
            assert len(e.old_logprobs) == len(e.response_ids)
            assert len(e.response_train_mask) == len(e.response_ids)

    def test_forced_stop_has_no_stop_event(self):
        """Last round forces STOP without sampling a stop action — no S1
        sufficiency event may exist for the last round (no fake logprob)."""
        loop = make_loop(max_search_calls=2)
        # deterministic CONTINUE sampler so the episode reaches the last round
        # (the stub S1 would otherwise sometimes STOP at turn 0 by chance)
        real_s1 = loop.s1

        class AlwaysContinue:
            def prefill_sample(self, batch):
                outs = real_s1.prefill_sample(batch)
                for o, b in zip(outs, batch):
                    if b.label_space == "sufficiency":
                        o.sampled_option = 0  # CONTINUE
                        o.option_name = "CONTINUE"
                return outs

        loop.s1 = AlwaysContinue()
        rec = asyncio.run(loop.run_episode(
            TASK, ("s1-0", "s2-0"), "g1", "g1::e0", rollout_index=0))
        assert rec.status == "forced_stop"
        stop_events = [e for e in rec.s1_events if e.decision_type == "sufficiency"
                       and e.turn == 1]  # turn index of the last round (0-based)
        assert not stop_events, "forced stop must not produce a stop-action event"
        # doc judgments on the last round still recorded
        assert any(e.decision_type == "relevance" and e.turn == 1
                   for e in rec.s1_events)

    def test_group_collects_and_validates(self):
        loop = make_loop()
        coll = GroupCollector(loop=loop, task_answers={"hotpotqa/train/x1": ["answer1"]},
                              group_size=4)
        recs = asyncio.run(coll.collect_group(TASK, ("s1-0", "s2-0"), "g1"))
        assert len(recs) == 4
        validate_group(recs, ("s1-0", "s2-0"), TASK["task_id"])
        stats = coll.score_group(recs)
        assert all(r.reward is not None for r in recs)
        assert stats["mean"] == pytest.approx(sum(stats["rewards"]) / 4)

    def test_controller_audit_trail(self):
        loop = make_loop(max_search_calls=1)
        rec = asyncio.run(loop.run_episode(
            TASK, ("s1-0", "s2-0"), "g1", "g1::e0", rollout_index=0))
        cr = rec.controller_results
        assert cr and all("kept" in c for c in cr if "kept" in c)
        # final answer recorded
        assert rec.s2_events[-1].call_type == "final"
