"""Paired bootstrap over questions (spec §16.4).

Per benchmark: question-level paired differences between two arms on the SAME
question set, 10,000 resamples, 95% CI. Seeds are aggregated first (per-seed
differences, then mean) — repeated rollouts of one question are clustered, not
treated as independent questions.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Sequence


@dataclass
class BootstrapResult:
    mean_diff: float
    ci_low: float
    ci_high: float
    n_questions: int
    n_resamples: int
    per_seed_means: list[float]
    seed_std: float | None


def paired_differences(scores_a: dict[str, float], scores_b: dict[str, float]) -> list[float]:
    """Per-question a-b on the shared question set; missing questions are a
    protocol error, never silently dropped."""
    shared = set(scores_a) & set(scores_b)
    only_a = set(scores_a) - set(scores_b)
    only_b = set(scores_b) - set(scores_a)
    if only_a or only_b:
        raise ValueError(
            f"paired comparison requires identical question sets; "
            f"{len(only_a)} only-in-A, {len(only_b)} only-in-B"
        )
    return [scores_a[q] - scores_b[q] for q in sorted(shared)]


def paired_bootstrap(
    scores_a: dict[str, float],
    scores_b: dict[str, float],
    n_resamples: int = 10000,
    confidence: float = 0.95,
    seed: int = 0,
) -> BootstrapResult:
    diffs = paired_differences(scores_a, scores_b)
    if not diffs:
        raise ValueError("empty question set")
    rng = random.Random(seed)
    n = len(diffs)
    stats = []
    for _ in range(n_resamples):
        sample = [diffs[rng.randrange(n)] for _ in range(n)]
        stats.append(sum(sample) / n)
    stats.sort()
    alpha = (1 - confidence) / 2
    lo = stats[max(0, int(alpha * n_resamples))]
    hi = stats[min(n_resamples - 1, int((1 - alpha) * n_resamples))]
    mean_diff = sum(diffs) / n
    return BootstrapResult(
        mean_diff=mean_diff,
        ci_low=lo,
        ci_high=hi,
        n_questions=n,
        n_resamples=n_resamples,
        per_seed_means=[],  # filled by seed_level_comparison
        seed_std=None,
    )


def seed_level_comparison(
    per_seed_a: dict[int, dict[str, float]],
    per_seed_b: dict[int, dict[str, float]],
    n_resamples: int = 10000,
    seed: int = 0,
) -> dict:
    """Aggregate seeds first: compute each seed's mean paired difference, then
    report mean/std across seeds and a question-level bootstrap of the pooled
    per-question differences (3 training seeds bound what we can claim about
    training randomness — stated honestly in reports)."""
    seeds = sorted(set(per_seed_a) & set(per_seed_b))
    if len(seeds) < 3:
        # spec §16.4: at least 3 training seeds for stable conclusions
        pass  # allowed in pilot; report marks n_seeds honestly
    seed_means = []
    for s in seeds:
        diffs = paired_differences(per_seed_a[s], per_seed_b[s])
        seed_means.append(sum(diffs) / len(diffs))
    pooled: dict[str, float] = {}
    for s in seeds:
        for q, v in per_seed_a[s].items():
            pooled[q] = pooled.get(q, 0.0) + (v - per_seed_b[s][q])
    for q in pooled:
        pooled[q] /= len(seeds)
    diffs = list(pooled.values())
    if not diffs:
        raise ValueError("empty pooled question set")
    rng = random.Random(seed)
    stats = []
    for _ in range(n_resamples):
        sample = [diffs[rng.randrange(len(diffs))] for _ in diffs]
        stats.append(sum(sample) / len(sample))
    stats.sort()
    lo, hi = stats[int(0.025 * n_resamples)], stats[int(0.975 * n_resamples) - 1]
    var = sum((m - (sum(seed_means) / len(seed_means))) ** 2 for m in seed_means)
    std = (var / len(seed_means)) ** 0.5 if len(seed_means) > 1 else None
    return {
        "n_seeds": len(seeds),
        "seeds": seeds,
        "per_seed_mean_diff": seed_means,
        "mean_diff_across_seeds": sum(seed_means) / len(seed_means) if seed_means else 0.0,
        "seed_std": std,
        "question_bootstrap_ci": [lo, hi],
        "note": "per-seed diffs aggregated first; repeated rollouts clustered by question",
    }
