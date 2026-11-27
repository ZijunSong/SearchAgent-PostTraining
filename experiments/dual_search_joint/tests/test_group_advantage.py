"""§17 acceptance: advantage scope (per original question), zero-variance
groups, torch/py parity, call-row advantage copying."""

import pytest

from training.advantage import (
    attach_group_advantages,
    group_advantages_py,
    verify_torch_matches_py,
)


class Rec:
    def __init__(self, reward):
        self.reward = reward
        self.advantage = None


class TestGroupAdvantage:
    def test_population_std_formula(self):
        rewards = [[1.0, 2.0, 3.0, 4.0]]
        a = group_advantages_py(rewards)[0]
        mean = 2.5
        # population std of 1..4 = sqrt(1.25)
        std = 1.118033988749895
        expected = [(v - mean) / (std + 1e-6) for v in rewards[0]]
        assert a == pytest.approx(expected, abs=1e-9)

    def test_zero_variance_group_gives_zero_not_nan(self):
        a = group_advantages_py([[0.5, 0.5, 0.5, 0.5]])
        assert a[0] == [0.0, 0.0, 0.0, 0.0]

    def test_groups_normalized_independently(self):
        """Two questions with different scales must not normalize each other.
        (The +1e-6 eps is absolute per the spec formula, so scaled-up rows
        differ by O(eps/std) ~ 2e-6 — that residual is expected, not a leak.)"""
        a = group_advantages_py([
            [0.0, 1.0],           # question 1
            [100.0, 200.0],       # question 2 — same structure, different scale
        ])
        assert a[0] == pytest.approx(a[1], abs=1e-5), "scope leak across questions"

    @pytest.mark.parametrize("rewards", [
        [[1.0, 2.0, 3.0], [4.0, 4.0, 4.0], [-1.0, 0.0, 5.0]],
        [[0.0, 0.0], [10.0, -10.0]],
    ])
    def test_torch_matches_py(self, rewards):
        torch = pytest.importorskip("torch")
        assert verify_torch_matches_py(rewards)

    def test_attach_sets_episode_advantages(self):
        groups = {
            "g1": [Rec(1.0), Rec(3.0)],
            "g2": [Rec(2.0), Rec(2.0), Rec(2.0)],
        }
        rep = attach_group_advantages(groups)
        assert rep.n_groups == 2
        assert rep.zero_variance_groups == 1
        assert rep.n_episodes == 5
        a1 = [r.advantage for r in groups["g1"]]
        assert a1[0] < 0 < a1[1]
        assert all(r.advantage == 0.0 for r in groups["g2"])

    def test_attach_rejects_unscored(self):
        r = Rec(None)
        with pytest.raises(ValueError, match="unscored"):
            attach_group_advantages({"g": [r]})

    def test_advantage_not_recomputed_per_call(self):
        """Call rows copy the episode advantage (spec §10.3); different call
        counts must not change the value."""
        from training.losses import build_s2_call_rows
        from rollout.records import S2Event

        class Ep:
            def __init__(self, n_calls, adv):
                self.episode_id = "ep"
                self.group_id = "g"
                self.advantage = adv
                self.s2_events = [S2Event(
                    event_id=f"e{i}", episode_id="ep", group_id="g",
                    call_type="query", prompt_ids=[1], response_ids=[2],
                    old_logprobs=[-0.1], response_train_mask=[1],
                    policy_version="s2", sampling_config_hash="x",
                    finish_reason="stop", turn=i) for i in range(n_calls)]

        rows_short = build_s2_call_rows([Ep(1, 0.25)])
        rows_long = build_s2_call_rows([Ep(5, 0.25)])
        assert all(r["advantage"] == 0.25 for r in rows_short + rows_long)
        assert len(rows_long) == 5

    def test_zero_reward_groups_counted_not_filtered(self):
        """All-zero-advantage groups are recorded in the fraction (§17)."""
        groups = {"g1": [Rec(1.0), Rec(1.0)], "g2": [Rec(0.0), Rec(2.0)]}
        rep = attach_group_advantages(groups)
        assert rep.zero_variance_groups == 1
        assert rep.n_groups == 2
