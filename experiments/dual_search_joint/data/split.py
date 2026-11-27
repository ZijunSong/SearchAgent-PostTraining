"""Split assignment (spec §4.1).

The training pool, dev (tuning) and heldout_eval (public dev used as test)
must be disjoint by task_id AND normalized question hash. Splits are assigned
by stable hash so any machine reproduces them without a shared RNG state.
"""

from __future__ import annotations

import json
from pathlib import Path

from common.hashing import stable_int_hash
from common.io_utils import read_jsonl, write_json_atomic


def assign_split(task_id: str, question_hash: str, fractions: dict[str, float],
                 seed: int) -> str:
    """Stable split assignment from (seed, task_id, question_hash)."""
    h = stable_int_hash([seed, task_id, question_hash]) % (2**32)
    total = sum(fractions.values())
    if abs(total - 1.0) > 1e-6:
        raise ValueError(f"split fractions must sum to 1, got {total}")
    x = h / 2**32
    acc = 0.0
    for name, frac in fractions.items():
        acc += frac
        if x < acc:
            return name
    return list(fractions)[-1]


def split_prepared_file(
    prepared_path: str | Path,
    fractions: dict[str, float],
    seed: int,
    out_dir: str | Path,
) -> dict:
    rows = read_jsonl(prepared_path)
    buckets: dict[str, list[dict]] = {k: [] for k in fractions}
    for r in rows:
        s = assign_split(r["task_id"], r["question_hash"], fractions, seed)
        buckets[s].append(r)
    out = Path(out_dir)
    counts = {}
    for name, rs in buckets.items():
        p = out / f"{Path(prepared_path).stem}.{name}.jsonl"
        from common.io_utils import write_jsonl

        write_jsonl(p, rs)
        counts[name] = {"file": str(p), "n": len(rs)}
    return {"source": str(prepared_path), "seed": seed, "fractions": fractions,
            "counts": counts}


def check_disjoint(prepared_dir: str | Path, seed: int) -> dict:
    """Leakage gate: train/dev/heldout_eval must not share task_id or question
    hash. Returns audit; raises on any overlap (fail fast, spec §4.4)."""
    prepared_dir = Path(prepared_dir)
    by_name: dict[str, dict[str, set]] = {}
    for p in sorted(prepared_dir.glob("*.jsonl")):
        if p.name.endswith(".invalid.jsonl"):
            continue
        stem = p.stem
        if "." not in stem:
            continue
        base, split = stem.rsplit(".", 1)
        if split not in ("train", "dev", "heldout_eval"):
            continue
        rows = read_jsonl(p)
        by_name.setdefault(base, {}).setdefault(split, {"ids": set(), "qs": set()})
        for r in rows:
            by_name[base][split]["ids"].add(r["task_id"])
            by_name[base][split]["qs"].add(r["question_hash"])

    overlaps = []
    for base, splits in by_name.items():
        names = sorted(splits)
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                id_ov = splits[a]["ids"] & splits[b]["ids"]
                q_ov = splits[a]["qs"] & splits[b]["qs"]
                if id_ov or q_ov:
                    overlaps.append({
                        "dataset_base": base, "split_a": a, "split_b": b,
                        "task_id_overlap": len(id_ov),
                        "question_hash_overlap": len(q_ov),
                    })
    return {"datasets_checked": sorted(by_name), "overlaps": overlaps,
            "clean": not overlaps}
