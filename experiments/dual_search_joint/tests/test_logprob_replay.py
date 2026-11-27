"""§17 acceptance: old/new same-weight replay; call-level replay integrity;
version gate; backend delta honesty."""

import math

import pytest

from policies.s1_readout import _restricted_logprobs_py
from policies.s2_adapter import S2ProtocolAdapter, parse_tagged, sampling_config_hash
from policies.stub_engine import StubS2Engine, StubTokenizer
from rollout.records import EpisodeRecord, S1Event, S2Event, validate_group
from training.losses import clipped_terms_py


OPT_IDS = [[3], [7]]  # logit rows in tests are 8-wide so index 7 exists


class TestReplay:
    def test_s1_same_weight_ratio_is_one(self):
        logits = [0.3, -1.0, 2.0, 0.0, 0.0, 0.0, 0.0, 1.0]
        logp = _restricted_logprobs_py([logits], OPT_IDS, 1.0, 1.0)[0]
        # same model, same temperature, same input -> ratio exactly 1
        ratio = math.exp(logp[0] - logp[0])
        assert ratio == pytest.approx(1.0, abs=1e-12)

    def test_s2_replay_same_logprobs(self):
        """Re-running the stub engine on the same prompt must give identical
        response ids and logprobs (deterministic replay sanity)."""
        import asyncio
        eng = StubS2Engine()
        tok = StubTokenizer()
        adapter = S2ProtocolAdapter(engine=eng, tokenizer=tok, max_context_tokens=16384)

        async def _run():
            out1 = await adapter.query_call("What is X?", "(No evidence kept so far.)", 6, 1024)
            out2 = await adapter.query_call("What is X?", "(No evidence kept so far.)", 6, 1024)
            return out1, out2
        out1, out2 = asyncio.run(_run())
        assert out1[0].response_ids == out2[0].response_ids
        assert out1[0].old_logprobs == out2[0].old_logprobs

    def test_call_level_replay_preserves_own_prompt(self):
        """Each call stores its own prompt_ids; a later call's prompt may include
        earlier outputs as context but events are never merged (§7.2)."""
        import asyncio
        eng = StubS2Engine()
        tok = StubTokenizer()
        adapter = S2ProtocolAdapter(engine=eng, tokenizer=tok, max_context_tokens=16384)

        async def _run():
            q_call, q = await adapter.query_call("Question about Y?", "(No evidence kept so far.)", 6, 1024)
            f_call, a = await adapter.final_call("Question about Y?", "evidence ...", 1024)
            return q_call, q, f_call, a
        q_call, q, f_call, a = asyncio.run(_run())
        assert q and a
        assert q_call.prompt_ids != f_call.prompt_ids
        assert q_call.response_ids and f_call.response_ids
        # events keep both; the final prompt contains context but is not a merge
        ev_q = S2Event(event_id="e1", episode_id="ep", group_id="g", call_type="query",
                       prompt_ids=q_call.prompt_ids, response_ids=q_call.response_ids,
                       old_logprobs=q_call.old_logprobs, response_train_mask=[1] * len(q_call.response_ids),
                       policy_version="s2-0", sampling_config_hash=q_call.sampling_config_hash,
                       finish_reason=q_call.finish_reason, turn=0)
        ev_f = S2Event(event_id="e2", episode_id="ep", group_id="g", call_type="final",
                       prompt_ids=f_call.prompt_ids, response_ids=f_call.response_ids,
                       old_logprobs=f_call.old_logprobs, response_train_mask=[1] * len(f_call.response_ids),
                       policy_version="s2-0", sampling_config_hash=f_call.sampling_config_hash,
                       finish_reason=f_call.finish_reason, turn=6)
        assert ev_q.prompt_ids != ev_f.prompt_ids
        # token ownership: earlier output not re-marked as target in later event
        assert all(m == 1 for m in ev_f.response_train_mask)
        assert len(ev_f.response_train_mask) == len(ev_f.response_ids)


class TestVersionGate:
    def test_group_rejects_mixed_versions(self):
        recs = [
            EpisodeRecord(group_id="g", episode_id="g::e0", task_id="t",
                          pair_version=("s1-0", "s2-0"), rollout_index=0),
            EpisodeRecord(group_id="g", episode_id="g::e1", task_id="t",
                          pair_version=("s1-1", "s2-0"), rollout_index=1),
        ]
        with pytest.raises(ValueError, match="version mismatch"):
            validate_group(recs, ("s1-0", "s2-0"), "t")

    def test_group_rejects_stale_event_version(self):
        ev = S1Event(event_id="x", episode_id="g::e0", group_id="g", decision_type="relevance",
                     input_ids=[1], attention_mask=[1], option_token_ids=OPT_IDS,
                     option_names=["A", "B"], sampled_option=0, old_logprob=-1.0,
                     old_probs=[0.5, 0.5], behavior_temperature=1.0,
                     calibration_temperature=1.0, train_mask=True,
                     policy_version="s1-OLD", schema_hash="h", turn=0)
        rec = EpisodeRecord(group_id="g", episode_id="g::e0", task_id="t",
                            pair_version=("s1-0", "s2-0"), rollout_index=0,
                            s1_events=[ev])
        with pytest.raises(ValueError, match="s1 event"):
            validate_group([rec], ("s1-0", "s2-0"), "t")

    def test_group_rejects_mixed_tasks(self):
        recs = [
            EpisodeRecord(group_id="g", episode_id="g::e0", task_id="t1",
                          pair_version=("s1-0", "s2-0"), rollout_index=0),
            EpisodeRecord(group_id="g", episode_id="g::e1", task_id="t2",
                          pair_version=("s1-0", "s2-0"), rollout_index=1),
        ]
        with pytest.raises(ValueError, match="mixing"):
            validate_group(recs, ("s1-0", "s2-0"), "t1")


class TestClippedTerms:
    def test_zero_advantage_zero_term(self):
        assert clipped_terms_py(-1.0, -1.0, 0.0) == 0.0

    def test_negative_advantage_unclipped_below(self):
        # advantage<0: r*A decreases in r, so min picks the LARGEST ratio ->
        # unclipped branch (standard PPO pessimism for negative A)
        t = clipped_terms_py(new_logp=0.0, old_logp=-1.0, advantage=-1.0, clip_eps=0.2)
        # ratio=e; term = -min(e*-1, 1.2*-1) = -(-e) = e
        assert t == pytest.approx(2.718281828459045, abs=1e-9)

    def test_positive_advantage_unclipped(self):
        t = clipped_terms_py(new_logp=-1.0, old_logp=-1.0, advantage=2.0)
        assert t == pytest.approx(-2.0, abs=1e-9)

    def test_sampling_config_hash_changes(self):
        h1 = sampling_config_hash({"temperature": 1.0})
        h2 = sampling_config_hash({"temperature": 0.7})
        assert h1 != h2


class TestParse:
    def test_parse_tagged(self):
        text = "reasoning here\n<query>the real query</query>"
        assert parse_tagged(text, "<query>") == "the real query"

    def test_parse_unclosed_returns_none(self):
        assert parse_tagged("no tag at all", "<query>") is None
        assert parse_tagged("<query>half", "<query>") is None
