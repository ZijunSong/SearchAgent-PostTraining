"""Structured per-iteration logging (spec §15).

Each outer iteration appends one JSON line with train/budget blocks; nulls are
placeholders until a real run fills them. Never fabricate values.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Mapping

from .io_utils import append_jsonl, ensure_dir

TRAIN_FIELDS = [
    "reward_mean",
    "answer_f1_mean",
    "answer_em_mean",
    "zero_variance_group_fraction",
    "s1_keep_rate",
    "s1_stop_round_mean",
    "all_drop_fallback_rate",
    "forced_stop_rate",
    "model_parse_failure_rate",
    "s1_clip_fraction",
    "s2_clip_fraction",
    "s1_entropy",
    "s1_grad_norm",
    "s2_grad_norm",
    "s1_adapter_delta_norm",
    "s2_adapter_delta_norm",
    "backend_logprob_delta_p99",
]

BUDGET_FIELDS = [
    "rollout_episodes_cumulative",
    "s1_decisions_cumulative",
    "s1_input_processed_tokens_cumulative",
    "s2_input_processed_tokens_cumulative",
    "s2_generated_tokens_cumulative",
    "s1_backward_processed_tokens_cumulative",
    "s2_backward_processed_tokens_cumulative",
    "gpu_hours_rollout_cumulative",
    "gpu_hours_training_cumulative",
]


def blank_iteration_record(arm: str, seed: int, outer_iteration: int, pair_version: list[str]) -> dict:
    return {
        "ts": time.time(),
        "arm": arm,
        "seed": seed,
        "outer_iteration": outer_iteration,
        "pair_version": list(pair_version),
        "train": {k: None for k in TRAIN_FIELDS},
        "budget": {k: None for k in BUDGET_FIELDS},
    }


def validate_record(rec: Mapping[str, Any]) -> list[str]:
    """Return a list of missing-field warnings; never silently drop fields."""
    warns = []
    for blk, fields in (("train", TRAIN_FIELDS), ("budget", BUDGET_FIELDS)):
        have = rec.get(blk, {})
        missing = [k for k in fields if k not in have]
        if missing:
            warns.append(f"{blk} missing {missing}")
    return warns


class IterationLogger:
    def __init__(self, log_path: str | Path):
        self.path = Path(log_path)
        ensure_dir(self.path.parent)

    def log(self, rec: Mapping[str, Any]) -> None:
        warns = validate_record(rec)
        row = dict(rec)
        if warns:
            row["_warnings"] = warns
        append_jsonl(self.path, row)


def log_event(path: str | Path, event: Mapping[str, Any]) -> None:
    append_jsonl(path, {"ts": time.time(), **event})
