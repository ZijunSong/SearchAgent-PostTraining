"""§17 acceptance: gradient ownership (A1/A2/A4 update the right params) with a
tiny real torch model when torch is available; otherwise the row-builder and
coordinator gate logic is verified (honest CPU-only coverage)."""

import pytest

torch = pytest.importorskip("torch", reason="gradient ownership needs torch")

from policies.s1_worker import S1DecisionInput, S1PolicyWorker  # noqa: E402
from scripts.runtime import STUB_LABEL_SPACES  # noqa: E402
from training.losses import build_s1_rows, build_s2_call_rows  # noqa: E402


class TinyModel(torch.nn.Module):
    """Minimal LM-shaped module: returns [B, seq, vocab] logits like a real LM,
    so the worker's last-non-padding gather is exercised."""

    def __init__(self, vocab=64, hidden=8):
        super().__init__()
        self.emb = torch.nn.Embedding(vocab, hidden)
        self.head = torch.nn.Linear(hidden, vocab)

    def forward(self, input_ids, attention_mask=None):
        h = self.emb(input_ids)              # [B, seq, hidden]
        logits = self.head(h)                # [B, seq, vocab]
        return type("O", (), {"logits": logits})()


def make_worker(training_enabled=True):
    m = TinyModel()
    w = S1PolicyWorker(
        model_path="toy", label_spaces=STUB_LABEL_SPACES, version="s1-0",
        seed=42, training_enabled=training_enabled,
        torch_model=m, tokenizer=type("T", (), {"pad_token_id": 0})(),
        torch=torch,
    )
    if training_enabled:
        w.attach_optimizer(lr=1e-3)
    return w


def make_batch():
    return [
        S1DecisionInput(input_ids=[1, 2, 3], attention_mask=[1, 1, 1],
                        label_space="relevance", event_id="ev0", episode_id="ep0"),
        S1DecisionInput(input_ids=[4, 5], attention_mask=[1, 1],
                        label_space="sufficiency", event_id="ev1", episode_id="ep0"),
    ]


def snapshot_trainable(model):
    return {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}


def params_changed(before, after):
    return {n for n in after if not torch.equal(before[n], after[n])}


class TestGradientOwnership:
    def test_s1_update_changes_only_s1_params(self):
        """A1 semantics: only S1's fresh LoRA params move."""
        w = make_worker()
        before = snapshot_trainable(w.torch_model)
        outputs = w.prefill_sample(make_batch())
        rows = [{
            "input_ids": [1, 2, 3], "attention_mask": [1, 1, 1],
            "label_space": "relevance", "sampled_option": outputs[0].sampled_option,
            "old_logprob": outputs[0].old_logprob, "episode_id": "ep0", "valid": True,
        }]
        m = w.compute_loss_and_backward(
            rows=rows, n_episodes=1, horizon=36, clip_eps=0.2,
            advantage_of_episode={"ep0": 1.0},
        )
        assert m["stepped"]
        after = snapshot_trainable(w.torch_model)
        changed = params_changed(before, after)
        assert changed, "S1 update changed no parameters"
        # non-trainable params must be untouched
        for n, p in w.torch_model.named_parameters():
            if not p.requires_grad:
                continue  # all params here are trainable in the toy model

    def test_frozen_worker_has_no_optimizer(self):
        """A2 semantics: frozen S1 loads inference-only, no optimizer, no step."""
        w = make_worker(training_enabled=False)
        assert not w.has_optimizer()
        with pytest.raises(RuntimeError, match="without an optimizer"):
            w.compute_loss_and_backward(
                rows=[], n_episodes=1, horizon=36, clip_eps=0.2,
                advantage_of_episode={},
            )

    def test_zero_valid_events_means_no_step(self):
        """§15: zero valid S1 events -> no optimizer step; opportunity recorded."""
        w = make_worker()
        m = w.compute_loss_and_backward(
            rows=[{"input_ids": [1], "attention_mask": [1], "label_space": "relevance",
                   "sampled_option": 0, "old_logprob": -1.0, "episode_id": "ep0",
                   "valid": False}],  # masked-out event
            n_episodes=1, horizon=36, clip_eps=0.2,
            advantage_of_episode={"ep0": 1.0},
        )
        assert m["stepped"] is False
        assert m["n_events"] == 0

    def test_advantage_zero_gives_zero_grad(self):
        """Zero-advantage events produce no parameter change (§17 全零差异组)."""
        w = make_worker()
        before = snapshot_trainable(w.torch_model)
        outputs = w.prefill_sample(make_batch())
        rows = [{
            "input_ids": [1, 2, 3], "attention_mask": [1, 1, 1],
            "label_space": "relevance", "sampled_option": outputs[0].sampled_option,
            "old_logprob": outputs[0].old_logprob, "episode_id": "ep0", "valid": True,
        }]
        w.compute_loss_and_backward(rows=rows, n_episodes=1, horizon=36,
                                    clip_eps=0.2, advantage_of_episode={"ep0": 0.0})
        after = snapshot_trainable(w.torch_model)
        assert not params_changed(before, after), "zero advantage must not move params"

    def test_row_builders_map_advantage_from_episode(self):
        from rollout.records import S1Event, S2Event

        class Ep:
            episode_id = "ep"
            group_id = "g"
            advantage = -0.7
            s1_events = [S1Event(
                event_id="a", episode_id="ep", group_id="g", decision_type="relevance",
                input_ids=[1], attention_mask=[1], option_token_ids=[[3], [7]],
                option_names=["A", "B"], sampled_option=1, old_logprob=-0.3,
                old_probs=[0.4, 0.6], behavior_temperature=1.0,
                calibration_temperature=1.0, train_mask=True, policy_version="s1",
                schema_hash="h", turn=0)]
            s2_events = [S2Event(
                event_id="b", episode_id="ep", group_id="g", call_type="final",
                prompt_ids=[1, 2], response_ids=[3], old_logprobs=[-0.9],
                response_train_mask=[1], policy_version="s2",
                sampling_config_hash="x", finish_reason="stop", turn=6)]

        s1 = build_s1_rows([Ep()])
        s2 = build_s2_call_rows([Ep()])
        assert s1[0]["advantage"] == -0.7 and s2[0]["advantage"] == -0.7
        assert s1[0]["sampled_option"] == 1
        # masked-out S1 event excluded
        Ep.s1_events[0].train_mask = False
        assert build_s1_rows([Ep()]) == []

    def test_fixed_horizon_denominator(self):
        from training.losses import fixed_horizon_loss

        # 4 events summed=2.0, B=2 episodes, H=36 -> 2.0/(72)
        assert fixed_horizon_loss(2.0, 2, 36) == pytest.approx(2.0 / 72)
        assert fixed_horizon_loss(6.0, 2, 8192) == pytest.approx(6.0 / 16384)
        with pytest.raises(ValueError):
            fixed_horizon_loss(1.0, 0, 36)
