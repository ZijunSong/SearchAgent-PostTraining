"""S2 replay updater memory-contract tests (r19-A2 OOM fix, 2026-11-20).

Verifies that the chunked (logits_to_keep + immediate backward) replay path is
mathematically equivalent to the old whole-row forward/backward: same loss
value, same per-token replay logprobs, same optimizer trajectory — and that the
memory contract (chunked forward, no full-vocab log_softmax) is actually
exercised.
"""

import pytest

torch = pytest.importorskip("torch", reason="S2 replay chunking needs torch")

import torch.nn.functional as F  # noqa: E402

from policies.s2_replay_updater import S2ReplayUpdater  # noqa: E402


class TinyLM(torch.nn.Module):
    """LM-shaped module honoring logits_to_keep like transformers ≥5.17:
    only the last K positions get logits rows."""

    def __init__(self, vocab=64, hidden=8):
        super().__init__()
        self.emb = torch.nn.Embedding(vocab, hidden)
        self.head = torch.nn.Linear(hidden, vocab)
        self.calls = []  # (n_input_positions, logits_to_keep)

    def forward(self, input_ids, attention_mask=None, logits_to_keep=0):
        h = self.emb(input_ids)
        seq = h.shape[1]
        K = seq if logits_to_keep in (0, None) else logits_to_keep
        self.calls.append((seq, K))
        logits = self.head(h[:, seq - K:, :])
        return type("O", (), {"logits": logits})()


def make_rows(n_prompt=5, resp=10, n_rows=2, vocab=64):
    import random

    rng = random.Random(7)
    rows = []
    for i in range(n_rows):
        prompt_ids = [rng.randrange(1, vocab) for _ in range(n_prompt)]
        response_ids = [rng.randrange(1, vocab) for _ in range(resp)]
        rows.append({
            "episode_id": f"ep{i}", "group_id": "g", "event_id": f"e{i}",
            "prompt_ids": prompt_ids, "response_ids": response_ids,
            "response_mask": [1] * resp,
            "old_log_probs": [rng.uniform(-2, -0.1) for _ in range(resp)],
            "valid": True,
        })
    return rows


def make_updater(chunk=None, ckpt=True, lr=1e-3):
    m = TinyLM()
    if ckpt:
        def _gce(gradient_checkpointing_kwargs=None):
            m.ckpt_on = gradient_checkpointing_kwargs or {}
        m.gradient_checkpointing_enable = _gce
    kw = {} if chunk is None else {"response_chunk_tokens": chunk}
    up = S2ReplayUpdater(model=m, tokenizer=None, lr=lr, **kw)
    return up, m


class TestChunkedReplay:
    def test_chunk_matches_whole_row_math(self):
        """Chunked backward with fixed per-chunk denom == whole-row backward:
        identical loss value and identical gradient for every trainable param."""
        torch.manual_seed(0)
        rows = make_rows(resp=12)

        # reference: whole-row forward, one backward (the OLD r18 path)
        up_ref, m_ref = make_updater(chunk=10_000, ckpt=False)
        adv = {"ep0": 0.5, "ep1": -0.8}
        m1 = up_ref(rows, n_episodes=2, horizon=36, clip_eps=0.2,
                    advantage_of_episode=adv)
        grads_ref = {n: p.grad.clone() for n, p in m_ref.named_parameters()
                     if p.grad is not None}

        # candidate: chunk of 4 (forces 3 chunks per row)
        torch.manual_seed(0)
        up_c, m_c = make_updater(chunk=4, ckpt=False)
        m2 = up_c(rows, n_episodes=2, horizon=36, clip_eps=0.2,
                  advantage_of_episode=adv)
        grads_c = {n: p.grad.clone() for n, p in m_c.named_parameters()
                   if p.grad is not None}

        assert m1["stepped"] and m2["stepped"]
        assert m1["loss"] == pytest.approx(m2["loss"], rel=1e-6)
        assert m1["n_events"] == m2["n_events"]
        assert m1["clip_fraction"] == pytest.approx(m2["clip_fraction"], abs=1e-9)
        assert m1["backend_logprob_delta_mean"] == pytest.approx(
            m2["backend_logprob_delta_mean"], rel=1e-5)
        for n in grads_ref:
            assert torch.allclose(grads_ref[n], grads_c[n], rtol=1e-5, atol=1e-7), \
                f"gradient mismatch at {n} between whole-row and chunked path"

    def test_logits_to_keep_only_materializes_response_rows(self):
        """Each chunk forward must request exactly K logits rows (no [T, vocab])."""
        up, m = make_updater(chunk=4, ckpt=False)
        rows = make_rows(n_prompt=5, resp=9)
        up(rows, n_episodes=2, horizon=36, clip_eps=0.2,
           advantage_of_episode={"ep0": 1.0, "ep1": -1.0})
        # row 1: resp 9 -> chunks of 4,4,1; row 2: same
        ks = [k for (_seq, k) in m.calls]
        assert ks == [4, 4, 1, 4, 4, 1]
        for (seq, k) in m.calls:
            assert k < seq, "logits_to_keep must slice, not return full seq"

    def test_gradient_checkpointing_enabled_and_train_mode(self):
        up, m = make_updater(chunk=4, ckpt=True)
        assert getattr(m, "ckpt_on", None) == {"use_reentrant": False}
        assert m.training is True  # checkpointing is a no-op under eval mode

    def test_multibackward_chunks_do_not_error(self):
        """Immediate per-chunk backward must not trip 'backward through the
        graph a second time' — the graph must never span two chunks."""
        up, _m = make_updater(chunk=3, ckpt=False)
        rows = make_rows(resp=10)
        out = up(rows, n_episodes=2, horizon=36, clip_eps=0.2,
                 advantage_of_episode={"ep0": 0.3, "ep1": 0.7})
        assert out["stepped"]
        assert out["grad_norm"] is not None and out["grad_norm"] > 0

    def test_optimizer_moves_params_over_two_steps(self):
        """The S2 LoRA must actually learn: two identical positive-advantage
        minibatches on the same rows must change weights (anti-r10-r17 no-op)."""
        torch.manual_seed(1)
        up, m = make_updater(chunk=4, ckpt=False)
        rows = make_rows(resp=8)
        adv = {"ep0": 1.0, "ep1": 1.0}
        before = {n: p.detach().clone() for n, p in m.named_parameters()}
        up(rows, n_episodes=2, horizon=36, clip_eps=0.2, advantage_of_episode=adv)
        after1 = {n: p.detach().clone() for n, p in m.named_parameters()}
        assert any(not torch.equal(before[n], after1[n]) for n in before)
        up(rows, n_episodes=2, horizon=36, clip_eps=0.2, advantage_of_episode=adv)
        after2 = {n: p.detach().clone() for n, p in m.named_parameters()}
        assert any(not torch.equal(after1[n], after2[n]) for n in after1)

    def test_zero_masked_rows_no_step(self):
        up, _m = make_updater(chunk=4, ckpt=False)
        rows = make_rows(resp=6)
        for r in rows:
            r["response_mask"] = [0] * len(r["response_ids"])
        out = up(rows, n_episodes=2, horizon=36, clip_eps=0.2,
                 advantage_of_episode={"ep0": 1.0, "ep1": 1.0})
        assert out["stepped"] is False
        assert out["n_events"] == 0

    def test_contract_drift_fails_loud(self):
        up, _m = make_updater(chunk=4, ckpt=False)
        rows = make_rows(resp=6)
        bad = dict(rows[0])
        bad.pop("old_log_probs")
        with pytest.raises(KeyError, match="contract drift"):
            up([bad], n_episodes=1, horizon=36, clip_eps=0.2,
               advantage_of_episode={"ep0": 1.0})
