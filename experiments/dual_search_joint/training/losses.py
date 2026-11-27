"""Fixed-horizon event-level clipped losses (spec §8.5).

L_k = (1 / (B * H_k)) * sum over episodes/events of
      -min(r*A, clip(r, 1-eps, 1+eps)*A)

- B = number of COMPLETE episodes in the optimizer minibatch (not microbatch
  rows); H1 = 36 (6 rounds x 5 doc judgments + up to 6 stop judgments, fixed
  pre-registered upper bound even though at most 5 stops can occur); H2 = 8192.
- `old` = this round's behavior snapshot; `reference` = fixed initial model.
  They are different concepts and never interchangeable.
- Events without a valid target contribute 0 via the mask; missing actions/
  tokens are equivalent to zero padding.
- This is a fixed-scale, event-level clipped surrogate borrowing GRPO's group
  advantage — NOT identical to any framework's default GRPO length
  normalization. The fixed denominator is pre-registered (spec §8.5/§11).
- No cross-embedding backprop: S1 gradient from its option logprobs, S2 from
  its generated token logprobs; advantage/reward carry no gradient (§8.6).
"""

from __future__ import annotations

import math

S1_FIXED_HORIZON = 36
S2_FIXED_HORIZON = 8192


def clipped_terms_py(new_logp: float, old_logp: float, advantage: float,
                     mask: float = 1.0, clip_eps: float = 0.2) -> float:
    """Single-event clipped surrogate term (pure-python reference)."""
    ratio = math.exp(new_logp - old_logp)
    a = advantage
    unclipped = ratio * a
    clipped = min(max(ratio, 1 - clip_eps), 1 + clip_eps) * a
    return -min(unclipped, clipped) * mask


def clipped_terms(new_logp, old_logp, advantage, mask, clip_eps: float = 0.2):
    """Torch path: inputs broadcast to a common shape; old_logp/advantage carry
    no gradient (detached)."""
    import torch

    ratio = torch.exp(new_logp - old_logp.detach())
    a = advantage.detach()
    unclipped = ratio * a
    clipped = ratio.clamp(1 - clip_eps, 1 + clip_eps) * a
    return -torch.minimum(unclipped, clipped) * mask


def fixed_horizon_loss(terms_sum: float, n_episodes: int, horizon: int) -> float:
    """Fixed-denominator normalization (spec §8.5)."""
    if n_episodes <= 0 or horizon <= 0:
        raise ValueError("n_episodes and horizon must be positive")
    return terms_sum / (n_episodes * horizon)


def fixed_horizon_loss_torch(terms, n_episodes: int, horizon: int):
    import torch

    if n_episodes <= 0 or horizon <= 0:
        raise ValueError("n_episodes and horizon must be positive")
    return terms.sum() / (n_episodes * horizon)


def loss_metrics(terms, mask, clip_eps: float = 0.2) -> dict:
    """Clip fraction + raw sums for logging (§15). terms/mask torch tensors."""
    import torch

    with torch.no_grad():
        ratio_clipped = None
        m = mask.detach()
        total = float(m.sum().item())
        return {
            "n_valid_events": int(total),
            "terms_sum": float(terms.detach().sum().item()) if terms.numel() else 0.0,
        }


def build_s2_call_rows(episodes: list, minibatch_episode_ids: set[str] | None = None) -> list[dict]:
    """Flatten S2 events into call rows (spec §10.3).

    One row per S2Event (NOT per question). advantages are COPIED from the
    episode — never recomputed at call level. response_mask is exactly the
    tokens this call generated.
    """
    rows = []
    for ep in episodes:
        if minibatch_episode_ids is not None and ep.episode_id not in minibatch_episode_ids:
            continue
        for ev in ep.s2_events:
            if not ev.response_train_mask or not any(ev.response_train_mask):
                continue
            rows.append({
                "episode_id": ep.episode_id,
                "group_id": ep.group_id,
                "event_id": ev.event_id,
                "call_type": ev.call_type,
                "prompt_ids": list(ev.prompt_ids),
                "response_ids": list(ev.response_ids),
                "response_mask": list(ev.response_train_mask),
                "old_log_probs": list(ev.old_logprobs),
                "behavior_log_probs": list(ev.behavior_logprobs or ev.old_logprobs),
                "advantage": float(ep.advantage),
                "loss_denominator_placeholder": None,  # set at minibatch level
                "sampling_config": ev.sampling_config_hash,
                "policy_version": ev.policy_version,
                "finish_reason": ev.finish_reason,
            })
    return rows


def build_s1_rows(episodes: list, minibatch_episode_ids: set[str] | None = None) -> list[dict]:
    """Flatten S1 events into update rows (same structure as rollout events)."""
    rows = []
    for ep in episodes:
        if minibatch_episode_ids is not None and ep.episode_id not in minibatch_episode_ids:
            continue
        for ev in ep.s1_events:
            if not ev.train_mask:
                continue
            rows.append({
                "episode_id": ep.episode_id,
                "group_id": ep.group_id,
                "event_id": ev.event_id,
                # S1PolicyWorker.compute_loss_and_backward reads row["label_space"]
                # to index self.label_spaces — the S1Event field is named
                # decision_type (r12-A1 KeyError 实锤; r10/r11 died earlier so
                # this was never reached).
                "label_space": ev.decision_type,
                "input_ids": list(ev.input_ids),
                "attention_mask": list(ev.attention_mask),
                "sampled_option": int(ev.sampled_option),
                "old_logprob": float(ev.old_logprob),
                "advantage": float(ep.advantage),
                "valid": bool(ev.train_mask),
            })
    return rows
