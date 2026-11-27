"""Event records (spec §7).

Three identity layers:
- group_id:  the G complete trajectories of ONE original question in one outer
  iteration (grouping by original question only — never by mid-search
  sub-state).
- episode_id: one complete search trajectory.
- event_id:   one S1 decision or one S2 generation call.

Call-level replay: every S2 call stores ITS OWN prompt_ids/response_ids (spec
§7.2); outputs of earlier calls appearing in later prompts are context only and
are never re-trained (token ownership table, spec §7.3).

Long token arrays go to sidecar files (npy) with the index written to JSONL.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from common.io_utils import save_token_array

PairVersion = tuple[str, str]  # (s1_version, s2_version)


def group_id_for(arm: str, seed: int, outer_iteration: int, task_id: str) -> str:
    return f"g::{arm}::{seed}::{outer_iteration}::{task_id}"


def episode_id_for(group_id: str, rollout_index: int) -> str:
    return f"{group_id}::e{rollout_index}"


@dataclass
class S1Event:
    """One S1 decision. input_ids/attention_mask are the ACTUAL cropped tokens
    (never re-derived at training time, spec §7.2)."""

    event_id: str
    episode_id: str
    group_id: str
    decision_type: str  # relevance | sufficiency
    input_ids: list[int]
    attention_mask: list[int]
    option_token_ids: list[list[int]]
    option_names: list[str]
    sampled_option: int
    old_logprob: float
    old_probs: list[float]
    behavior_temperature: float
    calibration_temperature: float
    train_mask: bool          # False for forced/fallback actions w/o sampling
    policy_version: str
    schema_hash: str
    turn: int
    doc_rank: int | None = None
    fallback_keep: bool = False
    t_sample: float = 1.0

    def to_index_row(self, sidecar_dir: Path) -> dict:
        """Index row with token arrays moved to sidecar files."""
        d = asdict(self)
        d["pair_version_note"] = "s1"
        for k in ("input_ids", "attention_mask"):
            meta = save_token_array(
                sidecar_dir / f"{self.event_id.replace('::', '__')}_{k}", d.pop(k)
            )
            d[k + "_ref"] = meta
        return d

    @classmethod
    def from_index_row(cls, row: dict, sidecar_dir: Path) -> "S1Event":
        from common.io_utils import load_token_array

        d = dict(row)
        for k in ("input_ids", "attention_mask"):
            d[k] = load_token_array(d.pop(k + "_ref"))
        d.pop("pair_version_note", None)
        return cls(**d)


@dataclass
class S2Event:
    """One S2 generation call (query or final). Own prompt + own response; the
    response_mask marks exactly the tokens this call generated (spec §7.3)."""

    event_id: str
    episode_id: str
    group_id: str
    call_type: str  # query | final
    prompt_ids: list[int]
    response_ids: list[int]
    old_logprobs: list[float]
    response_train_mask: list[int]
    policy_version: str
    sampling_config_hash: str
    finish_reason: str
    turn: int
    behavior_logprobs: list[float] | None = None  # audit truth (spec §10.3)
    parsed_text: str | None = None
    valid: bool = True

    def to_index_row(self, sidecar_dir: Path) -> dict:
        d = asdict(self)
        d["pair_version_note"] = "s2"
        for k in ("prompt_ids", "response_ids", "old_logprobs", "response_train_mask"):
            arr = d.pop(k)
            if k == "old_logprobs" or k == "response_train_mask" or k.endswith("logprobs"):
                # float/int arrays still saved via save_token_array (int64 cast
                # would destroy floats) — store as JSON sidecar instead
                meta_path = sidecar_dir / f"{self.event_id.replace('::', '__')}_{k}.json"
                meta_path.write_text(json.dumps(arr))
                d[k + "_ref"] = {"path": str(meta_path), "length": len(arr),
                                 "encoding": "json.float" if k.endswith("logprobs") else "json.int"}
            else:
                meta = save_token_array(sidecar_dir / f"{self.event_id.replace('::', '__')}_{k}", arr)
                d[k + "_ref"] = meta
        return d

    @classmethod
    def from_index_row(cls, row: dict, sidecar_dir: Path) -> "S2Event":
        d = dict(row)
        for k in ("prompt_ids", "response_ids", "old_logprobs", "response_train_mask"):
            ref = d.pop(k + "_ref")
            enc = ref["encoding"]
            if enc.startswith("json."):
                d[k] = json.loads(Path(ref["path"]).read_text())
            else:
                from common.io_utils import load_token_array

                d[k] = load_token_array(ref)
        d.pop("pair_version_note", None)
        return cls(**d)


@dataclass
class EpisodeRecord:
    """One complete trajectory + its audit payload (spec §7.1 EpisodeRecord)."""

    group_id: str
    episode_id: str
    task_id: str
    pair_version: tuple[str, str]
    rollout_index: int
    s1_events: list[S1Event] = field(default_factory=list)
    s2_events: list[S2Event] = field(default_factory=list)
    reward: float | None = None
    reward_breakdown: dict = field(default_factory=dict)
    advantage: float | None = None
    status: str = "pending"
    # audit payload (actual retrieval results, controller actions, answer, state hash)
    retrievals: list[dict] = field(default_factory=list)
    controller_results: list[dict] = field(default_factory=list)
    final_answer: str | None = None
    n_searches: int = 0
    n_s2_generated_tokens: int = 0
    n_s1_decisions: int = 0
    s1_input_tokens: int = 0
    s2_input_tokens: int = 0
    state_hash: str = ""
    walltime_s: float = 0.0
    # r22 Stage 0: per-episode wall-clock attribution of the three blocking
    # components (additive telemetry; default 0.0 keeps old records valid)
    s2_call_s: float = 0.0
    retrieval_s: float = 0.0
    s1_forward_s: float = 0.0
    failure_kind: str | None = None  # infra | model | None

    def index_row(self, sidecar_dir: Path) -> dict:
        d = asdict(self)
        s1_rows = [e.to_index_row(sidecar_dir) for e in self.s1_events]
        s2_rows = [e.to_index_row(sidecar_dir) for e in self.s2_events]
        d["s1_events"] = s1_rows
        d["s2_events"] = s2_rows
        d["pair_version"] = list(self.pair_version)
        return d

    @classmethod
    def from_index_row(cls, row: dict, sidecar_dir: Path) -> "EpisodeRecord":
        d = dict(row)
        d["s1_events"] = [S1Event.from_index_row(r, sidecar_dir) for r in d.get("s1_events", [])]
        d["s2_events"] = [S2Event.from_index_row(r, sidecar_dir) for r in d.get("s2_events", [])]
        d["pair_version"] = tuple(d["pair_version"])
        return cls(**d)


def validate_group(records: list[EpisodeRecord], expected_pair: PairVersion,
                   expected_task: str) -> None:
    """Group integrity gate (spec §9.1 step 3, §17 'version gate').

    All episodes must share the group_id/task and the EXACT behavior pair
    version; a single stale policy_version anywhere rejects the whole group —
    this is a hard error, not a filter.
    """
    if not records:
        raise ValueError("empty group")
    gids = {r.group_id for r in records}
    tasks = {r.task_id for r in records}
    if len(gids) != 1 or len(tasks) != 1:
        raise ValueError(f"group mixing: group_ids={gids} tasks={tasks}")
    g = records[0].group_id
    if records[0].task_id != expected_task:
        raise ValueError(f"group task {records[0].task_id!r} != expected {expected_task!r}")
    for r in records:
        if r.pair_version != tuple(expected_pair):
            raise ValueError(
                f"policy version mismatch in group {g}: episode {r.episode_id} has "
                f"{r.pair_version}, expected {tuple(expected_pair)} — rejecting group"
            )
        for e in r.s1_events:
            if e.policy_version != expected_pair[0]:
                raise ValueError(f"s1 event {e.event_id} version {e.policy_version} != {expected_pair[0]}")
        for e in r.s2_events:
            if e.policy_version != expected_pair[1]:
                raise ValueError(f"s2 event {e.event_id} version {e.policy_version} != {expected_pair[1]}")
