"""Evaluation runner (spec §16.1).

All arms share the frozen environment. Two modes:

- deterministic (primary): S1 argmax over legal options, S2 greedy; one run per
  question; A0 may reuse a previous deterministic result only under the same
  infrastructure rules.
- stochastic (supplementary): both policies at training temperature, 3 fixed
  evaluation seeds; success counted per run; never best-of-3 as pass@1.

Rotation of arm execution order and retrieval timing capture protect against
cold-start bias (spec §16.2). The evaluator uses the SAME DualSearchLoop with
eval-mode samplers — evaluation never trains and never updates parameters.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import asdict
from typing import Any

from common.io_utils import write_jsonl

from .metrics import QuestionResult, aggregate


class EvalSampler:
    """Eval-mode wrappers around the same worker/adapter used in training."""

    def __init__(self, s1_worker, s2_adapter, s1_mode: str = "argmax",
                 s2_mode: str = "greedy"):
        if s1_mode not in ("argmax",):
            raise ValueError("primary protocol fixes s1_mode=argmax (spec §16.1)")
        if s2_mode not in ("greedy",):
            raise ValueError("primary protocol fixes s2_mode=greedy (spec §16.1)")
        self.s1 = s1_worker
        self.s2 = s2_adapter
        self.s1_mode = s1_mode
        self.s2_mode = s2_mode

    def sample_s1(self, batch):
        """Argmax over the restricted distribution at eval time."""
        outs = self.s1.prefill_sample(batch)
        for o, b in zip(outs, batch):
            ls = self.s1.label_spaces[b.label_space]
            # re-derive argmax from stored old_probs (same forward, no resample)
            best = max(range(len(o.old_probs)), key=lambda i: o.old_probs[i])
            o.sampled_option = best
            o.option_name = ls.options[best]
            o.old_logprob = o.old_probs[best] and _log(o.old_probs[best])
        return outs


def _log(p: float) -> float:
    import math

    return math.log(p) if p > 0 else -1e30


async def run_eval(
    loop,
    tasks: list[dict],
    task_answers: dict[str, list[str]],
    pair_version: tuple[str, str],
    arm: str,
    eval_seed: int,
    mode: str = "deterministic",
    max_concurrency: int = 8,
) -> list[QuestionResult]:
    """Run one eval pass. Uses the same loop/controller; scoring only."""
    from env.reward import alias_max_score

    sem = asyncio.Semaphore(max_concurrency)
    results: list[QuestionResult] = []

    async def one(task: dict) -> None:
        async with sem:
            t0 = time.time()
            group_id = f"eval::{arm}::{eval_seed}::{task['task_id']}"
            episode_id = f"{group_id}::e0"
            try:
                rec = await loop.run_episode(
                    task, pair_version, group_id, episode_id, rollout_index=0
                )
            except Exception as e:  # infra failure at eval: record and continue;
                # the caller decides retry policy (honest failure recording)
                import traceback as _tb
                print(f"[eval-infra] {task['task_id']}: {type(e).__name__}: {e}", flush=True)
                _tb.print_exc()  # r5/r6 教训：吞栈=盲跑（TypeError 根因查了三轮）
                results.append(QuestionResult(
                    task_id=task["task_id"], dataset=task.get("dataset", ""),
                    em=0.0, f1=0.0, n_searches=0, n_s1_decisions=0,
                    n_s2_generated_tokens=0, n_s2_input_tokens=0,
                    walltime_s=time.time() - t0, status=f"infra_error:{type(e).__name__}",
                    eval_seed=eval_seed, arm=arm, pair_version=list(pair_version),
                    parse_failure=False,
                ))
                return
            answers = task_answers.get(task["task_id"], [])
            parse_failure = rec.status.startswith("model_invalid")
            final = _final_answer(rec)
            f1, em = (0.0, 0.0) if parse_failure else alias_max_score(final or "", answers)
            results.append(QuestionResult(
                task_id=task["task_id"],
                dataset=task.get("dataset", ""),
                em=em,
                f1=f1,
                n_searches=rec.n_searches,
                n_s1_decisions=rec.n_s1_decisions,
                n_s2_generated_tokens=rec.n_s2_generated_tokens,
                n_s2_input_tokens=rec.s2_input_tokens,
                walltime_s=rec.walltime_s,
                status=rec.status,
                eval_seed=eval_seed,
                arm=arm,
                pair_version=list(pair_version),
                parse_failure=parse_failure,
            ))

    await asyncio.gather(*(one(t) for t in tasks))
    return results


def _final_answer(rec) -> str | None:
    finals = [e for e in rec.s2_events if e.call_type == "final"]
    return finals[-1].parsed_text if finals else None


def write_eval_results(path: str, results: list[QuestionResult]) -> None:
    write_jsonl(path, [asdict(r) for r in results])
