"""Evaluation metrics (spec §16).

Main eval protocol: frozen retriever/top-k/search cap/truncation/budgets/
prompts for all arms; S1 = argmax over legal options; S2 = unified greedy with
the same thinking switch and stop conditions. Per benchmark reporting with
equal-weight macro — never mix different-size question sets into one pooled
score.

Supplementary stochastic eval: training temperature for both policies, 3 fixed
evaluation seeds; per-question success counted per run; never call the
best-of-3 "pass@1". Repeated rollouts of the same question are clustered by
question (spec §16.4).
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass, field
from typing import Any

from env.reward import alias_max_score


@dataclass
class QuestionResult:
    task_id: str
    dataset: str
    em: float
    f1: float
    n_searches: int
    n_s1_decisions: int
    n_s2_generated_tokens: int
    n_s2_input_tokens: int
    walltime_s: float
    status: str
    eval_seed: int
    arm: str
    pair_version: list[str] = field(default_factory=list)
    parse_failure: bool = False


@dataclass
class BenchmarkAggregate:
    benchmark: str
    arm: str
    n_questions: int
    em_mean: float
    f1_mean: float
    search_per_q: float
    s1_decisions_per_q: float
    s2_gen_tokens_per_q: float
    s2_input_tokens_per_q: float
    walltime_median: float
    walltime_p95: float
    parse_failure_rate: float
    eval_mode: str  # "deterministic" | "stochastic"


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    k = (len(s) - 1) * p / 100.0
    f = int(k)
    c = min(f + 1, len(s) - 1)
    if f == c:
        return s[f]
    return s[f] + (s[c] - s[f]) * (k - f)


def aggregate(results: list[QuestionResult], benchmark: str, arm: str,
              eval_mode: str) -> BenchmarkAggregate:
    if not results:
        raise ValueError("no results to aggregate")
    n = len(results)
    return BenchmarkAggregate(
        benchmark=benchmark,
        arm=arm,
        n_questions=n,
        em_mean=sum(r.em for r in results) / n,
        f1_mean=sum(r.f1 for r in results) / n,
        search_per_q=sum(r.n_searches for r in results) / n,
        s1_decisions_per_q=sum(r.n_s1_decisions for r in results) / n,
        s2_gen_tokens_per_q=sum(r.n_s2_generated_tokens for r in results) / n,
        s2_input_tokens_per_q=sum(r.n_s2_input_tokens for r in results) / n,
        walltime_median=statistics.median(r.walltime_s for r in results),
        walltime_p95=percentile([r.walltime_s for r in results], 95),
        parse_failure_rate=sum(1 for r in results if r.parse_failure) / n,
        eval_mode=eval_mode,
    )


def macro_average(per_benchmark: list[BenchmarkAggregate]) -> dict:
    """Equal-weight macro over benchmarks (spec §16.2)."""
    if not per_benchmark:
        raise ValueError("no benchmark aggregates")
    n = len(per_benchmark)
    return {
        "n_benchmarks": n,
        "em_macro": sum(b.em_mean for b in per_benchmark) / n,
        "f1_macro": sum(b.f1_mean for b in per_benchmark) / n,
        "search_per_q_macro": sum(b.search_per_q for b in per_benchmark) / n,
        "per_benchmark": [b.__dict__ for b in per_benchmark],
    }


def arm_difference(res_a: dict[str, float], res_b: dict[str, float]) -> dict:
    """Descriptive arm deltas on the same benchmark, e.g. A4 - A3 (spec §16.3).
    Keyed comparison; caller ensures identical question sets."""
    return {k: res_a.get(k, 0.0) - res_b.get(k, 0.0) for k in
            ("em_mean", "f1_mean", "search_per_q", "s2_gen_tokens_per_q")}


def interaction_descriptor(a1: float, a2: float, a3: float, a0: float) -> float:
    """A3 - A1 - A2 + A0 interaction descriptor (spec §16.3: descriptive ONLY —
    bounded nonlinear metrics; cannot be read as a causal synergy term)."""
    return a3 - a1 - a2 + a0


def score_question(final_answer: str | None, answers: list[str],
                   parse_failure: bool) -> tuple[float, float]:
    if parse_failure or final_answer is None:
        return 0.0, 0.0
    return alias_max_score(final_answer, answers)
