"""Reward (spec §8.3).

Two task-metric protocols (protocol_revision selects; entry overrides
reward.task_metric explicitly so resolved.yaml records the change):

- v1.1 "alias_max_token_f1" (original §8.3):
    R(tau) = F1(answer) - 0.05 * N_search/6 - 0.02 * N_s2_generated/8192
- v1.2 "binary_em" (2026-11-07, A2 retrain: A2 r9 showed flat reward/no gain —
  F1 lets "write more, graze tokens" farm partial credit while format failures
  get no gradient signal at all):
    R(tau) = 1.0 * correct(EM) + 0.1 * format_ok
    strictly three levels: 1.1 (format ok + answer correct) /
                           0.1 (format ok + answer wrong) /
                           0.0 (format failure: invalid output or no answer)
  No search/generation cost terms under binary_em — binary EM already removes
  the verbosity incentive, and +1.1/+0.1 must stay exact.

Both: invalid model output keeps the trajectory in the group (it is a legal
group member, not infrastructure failure).
No gold-doc shaping, no S1/S2 agreement bonus, no wall-clock term.
"""

from __future__ import annotations

import re
import string
from typing import Sequence

SEARCH_COST_WEIGHT = 0.05
GENERATION_COST_WEIGHT = 0.02
MAX_SEARCH_CALLS_DENOM = 6
MAX_GENERATED_TOKENS_DENOM = 8192

# binary_em protocol (v1.2)
BINARY_EM_CORRECT_REWARD = 1.0
BINARY_EM_FORMAT_BONUS = 0.1
VALID_TASK_METRICS = ("alias_max_token_f1", "binary_em")

_PUNCT_TABLE = str.maketrans("", "", string.punctuation)


def _normalize_answer(text: str) -> str:
    text = text.lower()
    text = "".join(ch for ch in text if ch not in _PUNCT_TABLE)
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def _token_f1(pred_tokens: Sequence[str], gold_tokens: Sequence[str]) -> float:
    if not pred_tokens or not gold_tokens:
        return 0.0
    from collections import Counter

    common = Counter(pred_tokens) & Counter(gold_tokens)
    n_same = sum(common.values())
    if n_same == 0:
        return 0.0
    precision = n_same / len(pred_tokens)
    recall = n_same / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


def token_f1(prediction: str, gold: str) -> float:
    pred = _normalize_answer(prediction).split()
    gold_t = _normalize_answer(gold).split()
    return _token_f1(pred, gold_t)


def exact_match(prediction: str, gold: str) -> float:
    return 1.0 if _normalize_answer(prediction) == _normalize_answer(gold) else 0.0


def alias_max_score(prediction: str, answers: Sequence[str]) -> tuple[float, float]:
    """(f1, em) = max over legal answer aliases."""
    if not answers:
        return 0.0, 0.0
    f1 = max(token_f1(prediction, a) for a in answers)
    em = max(exact_match(prediction, a) for a in answers)
    return float(f1), float(em)


def compute_reward(
    task_f1: float,
    n_searches: int,
    n_s2_generated_tokens: int,
    search_cost_weight: float = SEARCH_COST_WEIGHT,
    generation_cost_weight: float = GENERATION_COST_WEIGHT,
    max_search_calls: int = MAX_SEARCH_CALLS_DENOM,
    max_generated_tokens: int = MAX_GENERATED_TOKENS_DENOM,
) -> dict:
    f1 = float(task_f1)
    search_term = search_cost_weight * (n_searches / max_search_calls)
    gen_term = generation_cost_weight * (n_s2_generated_tokens / max_generated_tokens)
    reward = f1 - search_term - gen_term
    return {
        "reward": reward,
        "task_f1": f1,
        "search_cost": search_term,
        "generation_cost": gen_term,
        "n_searches": int(n_searches),
        "n_s2_generated_tokens": int(n_s2_generated_tokens),
    }


def episode_reward(
    final_answer: str | None,
    answers: Sequence[str],
    model_invalid: bool,
    n_searches: int,
    n_s2_generated_tokens: int,
    search_cost_weight: float = SEARCH_COST_WEIGHT,
    generation_cost_weight: float = GENERATION_COST_WEIGHT,
    max_search_calls: int = MAX_SEARCH_CALLS_DENOM,
    max_generated_tokens: int = MAX_GENERATED_TOKENS_DENOM,
    task_metric: str = "alias_max_token_f1",
) -> dict:
    """Score one episode. Model-invalid output => task score 0, costs still count
    (the trajectory is a legal group member). task_metric selects the protocol:
    "alias_max_token_f1" (v1.1) or "binary_em" (v1.2 three-level 0/0.1/1.1)."""
    if model_invalid or final_answer is None:
        f1, em = 0.0, 0.0
    else:
        f1, em = alias_max_score(final_answer, answers)
    if task_metric == "binary_em":
        out = compute_binary_em_reward(
            task_em=em, format_ok=not (model_invalid or final_answer is None),
        )
    else:
        out = compute_reward(
            task_f1=f1,
            n_searches=n_searches,
            n_s2_generated_tokens=n_s2_generated_tokens,
            search_cost_weight=search_cost_weight,
            generation_cost_weight=generation_cost_weight,
            max_search_calls=max_search_calls,
            max_generated_tokens=max_generated_tokens,
        )
    out["task_em"] = em
    out["task_metric"] = task_metric
    return out


def compute_binary_em_reward(
    task_em: float,
    format_ok: bool,
    correct_reward: float = BINARY_EM_CORRECT_REWARD,
    format_bonus: float = BINARY_EM_FORMAT_BONUS,
) -> dict:
    """v1.2: R = 1.0*EM + 0.1*format_ok, strictly three levels
    1.1 / 0.1 / 0.0. No cost terms (see module docstring)."""
    em = 1.0 if float(task_em) >= 1.0 else 0.0
    fmt = 1.0 if format_ok else 0.0
    reward = correct_reward * em + format_bonus * fmt
    return {
        "reward": reward,
        "task_f1": em,          # breakdown field kept for coordinator logging
        "format_ok": fmt,
        "search_cost": 0.0,
        "generation_cost": 0.0,
        "n_searches": 0,
        "n_s2_generated_tokens": 0,
    }
