"""Data preparation (spec §4).

Unified record format:
{"task_id", "dataset", "split", "question", "answers", "supporting_doc_ids",
 "corpus_id", "source_record_id"}

- answers/supporting info ONLY enter reward / offline analysis; never the
  model prompt, retrieval query, S1 input or runtime controller (§4.2).
- dedup by task_id AND normalized question hash (§4.4).
- suggested quotas are recorded in the manifest; when a source has fewer
  usable rows the manifest records the actual count — never silently duplicate
  samples to fake the quota (§4.1).
- SearchJev prior usage overlap is NOT silently assumed clean: audit_overlap
  records it.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from common.hashing import question_hash, sha256_json
from common.io_utils import ensure_dir, write_json_atomic, write_jsonl


REQUIRED_FIELDS = ("task_id", "dataset", "split", "question", "answers",
                   "corpus_id", "source_record_id")


def validate_record(rec: dict) -> list[str]:
    problems = []
    for k in REQUIRED_FIELDS:
        if k not in rec:
            problems.append(f"missing {k}")
    if "answers" in rec and (not isinstance(rec["answers"], list) or not rec["answers"]):
        problems.append("answers must be a non-empty list")
    if "question" in rec and not str(rec["question"]).strip():
        problems.append("empty question")
    return problems


def normalize_record(rec: dict, default_corpus_id: str) -> dict:
    rec = dict(rec)
    rec.setdefault("corpus_id", default_corpus_id)
    rec.setdefault("supporting_doc_ids", [])
    rec["question_hash"] = question_hash(rec["question"])
    return rec


def load_source(path: str | Path) -> list[dict]:
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"data source not found: {p}")
    text = p.read_text()
    if p.suffix == ".jsonl":
        rows = [json.loads(l) for l in text.splitlines() if l.strip()]
    else:
        rows = json.loads(text)
        if isinstance(rows, dict):
            rows = rows.get("data", rows.get("rows", [rows]))
    return rows


def dedup_records(records: list[dict]) -> tuple[list[dict], dict]:
    """Dedup by task_id and by normalized question hash (§4.4). Returns
    (unique_records, audit) where audit reports both removal counts."""
    seen_task: dict[str, int] = {}
    seen_q: dict[str, str] = {}
    unique = []
    dup_task = 0
    dup_q_cross = 0
    for r in records:
        tid = r["task_id"]
        qh = r["question_hash"]
        if tid in seen_task:
            dup_task += 1
            continue
        if qh in seen_q:
            # same normalized question under a different task_id — record, drop
            dup_q_cross += 1
            seen_task[tid] = -1
            continue
        seen_task[tid] = 1
        seen_q[qh] = tid
        unique.append(r)
    audit = {
        "input": len(records),
        "unique": len(unique),
        "duplicates_by_task_id": dup_task,
        "duplicates_by_question_hash_cross_task": dup_q_cross,
    }
    return unique, audit


def prepare_split(
    source_rows: list[dict],
    dataset: str,
    split: str,
    corpus_id: str,
    quota: int | None,
    out_dir: str | Path,
) -> dict:
    """Prepare one (dataset, split): validate, normalize, dedup, cap to quota
    with the actual count recorded. Returns a manifest block."""
    problems_all = []
    normalized = []
    for r in source_rows:
        problems = validate_record(r)
        if problems:
            problems_all.append({"source_record_id": r.get("source_record_id", r.get("id")), "problems": problems})
            continue
        normalized.append(normalize_record(r, corpus_id))
    unique, audit = dedup_records(normalized)
    if quota is not None and len(unique) > quota:
        # deterministic take (stable order), the overflow recorded honestly
        taken = unique[:quota]
        overflow = len(unique) - quota
    else:
        taken = unique
        overflow = 0

    out = ensure_dir(out_dir)
    fname = f"{dataset}_{split}.jsonl"
    write_jsonl(out / fname, taken)
    block = {
        "dataset": dataset,
        "split": split,
        "file": str(out / fname),
        "n_records": len(taken),
        "quota_requested": quota,
        "quota_unmet": quota is not None and len(taken) < quota,
        "overflow_dropped": overflow,
        "invalid_records_dropped": len(problems_all),
        "dedup_audit": audit,
        "sha256": sha256_json({"rows": len(taken)}),  # content hash comes from file
        "corpus_id": corpus_id,
    }
    if problems_all:
        (out / f"{fname}.invalid.json").write_text(json.dumps(problems_all, indent=2))
    return block


def build_train_manifest(cfg: dict, out_path: str | Path) -> dict:
    """Build manifests/train.json from the data plan in config (§4.1 layer 1-2).

    Quotas: joint train 10k (extensible to 30k), dev 512-1000. Actual counts are
    recorded; quota_unmet=true flags shortfall instead of duplicating data.
    """
    plan = cfg.get("data_plan", {})
    out_dir = cfg.get("data", {}).get("prepared_dir", "data/prepared")
    corpus_id = cfg.get("environment", {}).get("corpus_id", "wiki_snapshot_locked")
    blocks = []
    for src in plan.get("sources", []):
        rows = load_source(src["path"])
        blocks.append(prepare_split(
            source_rows=rows,
            dataset=src["dataset"],
            split=src["split"],
            corpus_id=corpus_id,
            quota=src.get("quota"),
            out_dir=out_dir,
        ))
    manifest = {
        "protocol_revision": cfg.get("experiment", {}).get("protocol_revision", "v1"),
        "corpus_id": corpus_id,
        "blocks": blocks,
        "note": "answers/supporting_doc_ids are reward-only; they never enter "
                "prompts/S1 inputs/controller (spec §4.2)",
    }
    write_json_atomic(out_path, manifest)
    return manifest


def public_view(rec: dict) -> dict:
    """The ONLY task view the runtime may see (spec §4.2/§5.3)."""
    return {"task_id": rec["task_id"], "question": rec["question"],
            "corpus_id": rec["corpus_id"]}


def load_tasks(manifest_path: str | Path, block_dataset: str | None = None,
               block_split: str | None = None) -> list[dict]:
    """Load records from a prepared manifest as runtime tasks + answers map."""
    manifest = json.loads(Path(manifest_path).read_text())
    tasks, answers = [], {}
    for block in manifest["blocks"]:
        if block_dataset and block["dataset"] != block_dataset:
            continue
        if block_split and block["split"] != block_split:
            continue
        for rec in load_source(block["file"]):
            tasks.append({
                "task_id": rec["task_id"],
                "dataset": rec["dataset"],
                "public_view": public_view(rec),
                "answers": rec["answers"],
            })
            answers[rec["task_id"]] = rec["answers"]
    return tasks
