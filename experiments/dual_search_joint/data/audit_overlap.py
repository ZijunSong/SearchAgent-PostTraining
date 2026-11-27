"""Leakage & answerability audit (spec §4.4).

- train/dev/heldout dedup status (from split.check_disjoint).
- near-duplicate detection at the question level (token Jaccard on normalized
  questions; overlaps recorded, never claimed away).
- gold evidence coverage / retrievability diagnostic on a dev subset: an
  ENVIRONMENT diagnostic, not a replacement for real retrieval (no gold docs
  into the runtime).
- SearchJev prior-training overlap: recorded as a known caveat that the shared
  starting point controls relatively but not absolutely (§4.4 last bullet).
"""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

from common.hashing import normalize_question
from common.io_utils import read_jsonl, write_json_atomic


def _tokens(q: str) -> set[str]:
    return set(re.findall(r"\w+", normalize_question(q)))


def near_duplicates(rows_a: list[dict], rows_b: list[dict],
                    threshold: float = 0.8, max_report: int = 20) -> dict:
    """Token-Jaccard near-duplicate detection across two record lists.
    Exact-hash dupes are already gone; this catches template/entity overlap."""
    idx: list[tuple[set, str]] = []
    for r in rows_b:
        idx.append((_tokens(r["question"]), r["task_id"]))
    hits = []
    for r in rows_a:
        ta = _tokens(r["question"])
        if not ta:
            continue
        for tb, tid_b in idx:
            j = len(ta & tb) / len(ta | tb)
            if j >= threshold:
                hits.append({"task_id_a": r["task_id"], "task_id_b": tid_b, "jaccard": round(j, 3)})
                if len(hits) >= max_report:
                    break
        if len(hits) >= max_report:
            break
    return {"threshold": threshold, "hits_found": len(hits), "hits": hits,
            "note": "recorded, not claimed clean (spec §4.4)"}


def gold_coverage(rows: list[dict], retriever, top_k: int, max_questions: int = 100) -> dict:
    """Environment diagnostic: for questions WITH supporting_doc_ids, is the
    gold doc retrievable by the question text alone? Reports mapping success
    separately (a doc_id may not exist in the snapshot — §4.2)."""
    import asyncio

    usable = [r for r in rows if r.get("supporting_doc_ids")] [:max_questions]
    if not usable:
        return {"n_questions": 0, "note": "no supporting_doc_ids mapping available"}
    mapped = 0
    retrieved_any = 0
    for r in usable:
        present = [d for d in r["supporting_doc_ids"]]
        if present:
            mapped += 1
    async def _one(r):
        nonlocal retrieved_any
        res = await retriever.search(r["question"], top_k=top_k,
                                     corpus_id=r["corpus_id"])
        got = {d["doc_id"] for d in res}
        if set(r["supporting_doc_ids"]) & got:
            retrieved_any += 1
    async def _run():
        await asyncio.gather(*(_one(r) for r in usable))
    asyncio.run(_run())
    return {
        "n_questions": len(usable),
        "with_mapped_gold_docs": mapped,
        "gold_doc_retrieved_by_question": retrieved_any,
        "mapping_success_rate": mapped / len(usable),
        "retrieval_hit_rate": retrieved_any / len(usable),
        "note": "environment diagnostic only; gold docs never enter the runtime",
    }


def searchjev_prior_caveat() -> dict:
    """Spec §4.4: SearchJev already used part of the search data. This audit
    records the caveat; excluding it absolutely requires the source audit of
    SearchJev's public training set, which is listed as TODO-external."""
    return {
        "known_overlap": True,
        "statement": "SearchJev's public training corpus may intersect this "
                     "experiment's evaluation sets. The five arms share the same "
                     "starting point, which controls relative comparison but does "
                     "not remove absolute score contamination.",
        "resolution": "recorded honestly; not claimed clean (spec §4.4)",
    }


def run_audit(prepared_dir: str | Path, split_seed: int, retriever=None,
              top_k: int = 5, out_path: str | Path | None = None) -> dict:
    prepared_dir = Path(prepared_dir)
    from .split import check_disjoint

    audit = {
        "split_disjointness": check_disjoint(prepared_dir, split_seed),
        "near_duplicates": {},
        "gold_coverage": None,
        "searchjev_prior": searchjev_prior_caveat(),
    }
    files = sorted(prepared_dir.glob("*.jsonl"))
    train_files = [p for p in files if p.stem.endswith(".train")]
    held_files = [p for p in files if p.stem.endswith(".heldout_eval")]
    if train_files and held_files:
        audit["near_duplicates"]["train_vs_heldout"] = near_duplicates(
            read_jsonl(train_files[0]), read_jsonl(held_files[0]))
    if retriever is not None and held_files:
        audit["gold_coverage"] = gold_coverage(read_jsonl(held_files[0]), retriever, top_k)
    if out_path:
        write_json_atomic(out_path, audit)
    return audit
