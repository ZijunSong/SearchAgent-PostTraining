"""Budget ledger (spec §12, §15).

No single number equalizes episodes / per-model training opportunities /
generated tokens / processed tokens / GPU-hours. The ledger records the actual
consumption so the three budget views (P/E/C) can be built honestly:

- P (per_model): each trained model gets N complete-task updates; A3 = 2N
  collected episodes (N from each component run).
- E (episodes): fixed total collected episodes N; A3 built from N/2+N/2
  checkpoints (half training opportunity per model).
- C (gpu_hours): curves of EM/F1 vs cumulative consumption.

Ledger rows distinguish: effective training episodes, all rollout attempts
(incl. infra retries), and pre-timeout token/GPU spend that must NOT be erased
from the account just because the group never reached the optimizer (spec §12.3).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

from common.io_utils import append_jsonl, ensure_dir, read_jsonl


@dataclass
class LedgerCounters:
    rollout_episodes_cumulative: int = 0
    rollout_attempts_cumulative: int = 0
    s1_decisions_cumulative: int = 0
    s1_input_processed_tokens_cumulative: int = 0
    s2_input_processed_tokens_cumulative: int = 0
    s2_generated_tokens_cumulative: int = 0
    s1_backward_processed_tokens_cumulative: int = 0
    s2_backward_processed_tokens_cumulative: int = 0
    infra_retries_cumulative: int = 0
    invalid_batches_cumulative: int = 0
    optimizer_steps_s1: int = 0
    optimizer_steps_s2: int = 0
    scheduled_opportunities_s1: int = 0
    scheduled_opportunities_s2: int = 0
    gpu_hours_rollout_cumulative: float = 0.0
    gpu_hours_training_cumulative: float = 0.0
    gpu_hours_s1_inference_cumulative: float = 0.0
    gpu_hours_s2_inference_cumulative: float = 0.0
    cpu_retrieval_hours_cumulative: float = 0.0
    walltime_start: float = field(default_factory=time.time)

    def to_dict(self) -> dict:
        return dict(self.__dict__)


class BudgetLedger:
    """Append-only JSONL ledger + in-memory counters."""

    def __init__(self, path: str | Any, arm: str, seed: int, budget_protocol: str):
        from pathlib import Path

        self.path = Path(path)
        ensure_dir(self.path.parent)
        self.arm = arm
        self.seed = seed
        self.budget_protocol = budget_protocol
        self.counters = LedgerCounters()
        # A3: budget = sum of two component budgets (spec §12.3)
        self.component_budget: dict[str, dict] | None = None

    def add_episodes(self, n_valid: int, n_attempts: int = None, n_infra_retries: int = 0) -> None:
        self.counters.rollout_episodes_cumulative += n_valid
        if n_attempts is not None:
            self.counters.rollout_attempts_cumulative += n_attempts
        else:
            self.counters.rollout_attempts_cumulative += n_valid + n_infra_retries
        self.counters.infra_retries_cumulative += n_infra_retries

    def add_s1_rollout(self, n_decisions: int, n_input_tokens: int, gpu_hours: float = 0.0) -> None:
        self.counters.s1_decisions_cumulative += n_decisions
        self.counters.s1_input_processed_tokens_cumulative += n_input_tokens
        self.counters.gpu_hours_s1_inference_cumulative += gpu_hours

    def add_s2_rollout(self, n_input_tokens: int, n_generated_tokens: int, gpu_hours: float = 0.0) -> None:
        self.counters.s2_input_processed_tokens_cumulative += n_input_tokens
        self.counters.s2_generated_tokens_cumulative += n_generated_tokens
        self.counters.gpu_hours_s2_inference_cumulative += gpu_hours

    def add_s1_backward(self, n_tokens: int, gpu_hours: float = 0.0) -> None:
        self.counters.s1_backward_processed_tokens_cumulative += n_tokens
        self.counters.gpu_hours_training_cumulative += gpu_hours

    def add_s2_backward(self, n_tokens: int, gpu_hours: float = 0.0) -> None:
        self.counters.s2_backward_processed_tokens_cumulative += n_tokens
        self.counters.gpu_hours_training_cumulative += gpu_hours

    def add_invalid_batch(self, n: int = 1, wasted_s2_tokens: int = 0, wasted_gpu_hours: float = 0.0) -> None:
        """Invalid batch / infra abort: the spend stays in the account (§12.3)."""
        self.counters.invalid_batches_cumulative += n
        self.counters.s2_generated_tokens_cumulative += wasted_s2_tokens
        self.counters.gpu_hours_rollout_cumulative += wasted_gpu_hours

    def record_step_opportunity(self, role: str, stepped: bool) -> None:
        """§15: a role with no valid gradient does NOT step and its scheduler
        does not advance, but the scheduled opportunity is recorded."""
        if role == "s1":
            self.counters.scheduled_opportunities_s1 += 1
            self.counters.optimizer_steps_s1 += 1 if stepped else 0
        elif role == "s2":
            self.counters.scheduled_opportunities_s2 += 1
            self.counters.optimizer_steps_s2 += 1 if stepped else 0
        else:
            raise ValueError(f"unknown role {role!r}")

    def add_component_budget(self, component: str, budget: dict) -> None:
        """A3 provenance: record the component runs contributing budget (§12.3)."""
        if self.component_budget is None:
            self.component_budget = {}
        self.component_budget[component] = budget

    def snapshot_row(self, outer_iteration: int, pair_version: list[str]) -> dict:
        c = self.counters.to_dict()
        c.pop("walltime_start")
        return {
            "ts": time.time(),
            "arm": self.arm,
            "seed": self.seed,
            "budget_protocol": self.budget_protocol,
            "outer_iteration": outer_iteration,
            "pair_version": pair_version,
            "counters": c,
            "component_budget": self.component_budget,
        }

    def append(self, outer_iteration: int, pair_version: list[str]) -> None:
        append_jsonl(self.path, self.snapshot_row(outer_iteration, pair_version))

    def totals(self) -> dict:
        return self.counters.to_dict()

    def total_gpu_hours(self) -> float:
        c = self.counters
        return (c.gpu_hours_rollout_cumulative + c.gpu_hours_training_cumulative)

    @classmethod
    def load(cls, path: str | Any) -> list[dict]:
        return read_jsonl(path)


def protocol_p_table(N: int) -> dict:
    """Protocol P alignment table (spec §12.1) for a per-model episode count N."""
    return {
        "frozen":              {"collected": 0,  "s1_updated": 0, "s2_updated": 0},
        "s1_only":             {"collected": N,  "s1_updated": N, "s2_updated": 0},
        "s2_only":             {"collected": N,  "s1_updated": 0, "s2_updated": N},
        "independent_combine": {"collected": 2 * N, "s1_updated": N, "s2_updated": N},
        "joint":               {"collected": N,  "s1_updated": N, "s2_updated": N},
    }


def protocol_e_split(N: int) -> dict:
    """Protocol E: A3 = A1(N/2) + A2(N/2) checkpoints; A4 uses N (spec §12.2)."""
    return {
        "frozen": 0,
        "s1_only": N // 2,
        "s2_only": N // 2,
        "independent_combine": N,
        "joint": N,
    }
