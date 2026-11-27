"""Group advantage over ORIGINAL questions (spec §8.4).

A_{q,g} = (R_{q,g} - mean_q) / (std_q + 1e-6), population std (unbiased=False),
detached, distributed to every S1 action and S2 token of the episode.

- Exactly ONE advantage computation per original question, after the whole
  group is collected. Call rows / mid-search states are never regrouping keys.
- Fully-equal rewards inside a group => advantage 0 for all members; the group
  is recorded, never filtered out (spec §17 'all-zero group').
- Same group must share one (s1_version, s2_version); validated upstream.
"""

from __future__ import annotations

from dataclasses import dataclass

EPS = 1e-6


@dataclass
class AdvantageReport:
    n_groups: int = 0
    zero_variance_groups: int = 0
    n_episodes: int = 0


def group_advantages_torch(rewards, eps: float = EPS):
    """rewards: [Q, G] torch tensor. Population std; zero-variance rows -> 0."""
    import torch

    r = rewards.float()
    std = r.std(dim=-1, keepdim=True, unbiased=False)
    centered = r - r.mean(dim=-1, keepdim=True)
    a = torch.where(std > 0, centered / (std + eps), torch.zeros_like(r))
    return a.detach()


def group_advantages_py(rewards: list[list[float]], eps: float = EPS) -> list[list[float]]:
    """Pure-python reference implementation (used for tests and CPU verification
    against the torch path)."""
    out = []
    for row in rewards:
        n = len(row)
        mean = sum(row) / n
        var = sum((v - mean) ** 2 for v in row) / n  # population variance
        std = var ** 0.5
        if std > 0:
            out.append([(v - mean) / (std + eps) for v in row])
        else:
            out.append([0.0] * n)
    return out


def verify_torch_matches_py(rewards: list[list[float]], atol: float = 1e-6) -> bool:
    import torch

    t = group_advantages_torch(torch.tensor(rewards)).tolist()
    p = group_advantages_py(rewards)
    for rt, rp in zip(t, p):
        for a, b in zip(rt, rp):
            if abs(a - b) > atol:
                return False
    return True


def attach_group_advantages(
    groups: dict[str, list],
    eps: float = EPS,
) -> AdvantageReport:
    """groups: {group_id: [EpisodeRecord, ...]} — each group = one question.

    Writes `advantage` onto each episode in place. Returns the report with
    zero-variance group fraction for §15 logging.
    """
    rep = AdvantageReport()
    for gid, records in groups.items():
        rep.n_groups += 1
        rewards = [r.reward for r in records]
        if any(r is None for r in rewards):
            raise ValueError(f"group {gid} has unscored episodes; score groups first")
        mean = sum(rewards) / len(rewards)
        var = sum((v - mean) ** 2 for v in rewards) / len(rewards)
        std = var ** 0.5
        if std == 0.0:
            rep.zero_variance_groups += 1
            for r in records:
                r.advantage = 0.0
        else:
            for r, v in zip(records, rewards):
                r.advantage = (v - mean) / (std + eps)
        rep.n_episodes += len(records)
    return rep
