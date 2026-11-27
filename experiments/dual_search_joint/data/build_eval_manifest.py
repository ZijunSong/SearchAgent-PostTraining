"""Build the heldout_eval manifest from SAL private_labels (spec §4.1/§4.2).

Source rows come from the search_agent_latency corpus pipeline (already deduped
and split there; this script re-verifies). Eval selections:
- hotpotqa / validation  (official HotpotQA distractor validation, 7405 rows)
- musique / dev          (official MuSiQue answerable dev, 2417 rows)
Deterministic sample of `quota` rows per dataset (seed=shuffle_seed) sorted by
query_id for a stable, auditable order.

§4.2: answers/supporting doc ids ONLY enter reward; the manifest is the single
boundary — runtime code reads public fields from the task records and the
answer fields are consumed by the scorer with the question's answers.

Overlap honesty (§4.4): the corpus was built from the same underlying datasets
(HotpotQA train+distractor pool, MuSiQue). Eval questions themselves were
excluded from training pools upstream, but corpus documents may include text
from passages of eval questions (benchmark-derived corpus). That is recorded
here rather than claimed away.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from common.hashing import question_hash, sha256_file  # noqa: E402
from common.io_utils import write_json_atomic  # noqa: E402

SAL_DEFAULT_LABELS = ("/mnt/songzijun/SearchAgent-PostTraining/search_agent_latency/"
                      "artifacts/data/corpus/private_labels/labels.jsonl")
SAL_DEFAULT_CORPUS_MANIFEST = ("/mnt/songzijun/SearchAgent-PostTraining/search_agent_latency/"
                               "artifacts/data/corpus/corpus_manifest.json")

REQUIRED = ("query_id", "dataset", "split", "question", "answer", "answer_aliases")


def convert_row(row: dict, corpus_id: str) -> dict:
    answers = [row["answer"]] + [a for a in row.get("answer_aliases", []) if a]
    supporting = sorted({g["doc_id"] for g in row.get("gold_support", []) if g.get("doc_id")})
    return {
        "task_id": f"{row['dataset']}/{row['split']}/{row['query_id']}",
        "dataset": row["dataset"],
        "split": row["split"],
        "question": row["question"].strip(),
        "answers": answers,
        "supporting_doc_ids": supporting,
        "corpus_id": corpus_id,
        "source_record_id": row["query_id"],
        "question_hash": question_hash(row["question"].strip()),
        "support_level": row.get("support_level", ""),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default=SAL_DEFAULT_LABELS)
    ap.add_argument("--corpus-manifest", default=SAL_DEFAULT_CORPUS_MANIFEST)
    ap.add_argument("--out", default="manifests/heldout_eval.json")
    ap.add_argument("--quota-hotpot", type=int, default=1000)
    ap.add_argument("--quota-musique", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=1729)
    args = ap.parse_args()

    corpus_id = "hotpot_musique_pooled_v1"
    cmf = json.loads(Path(args.corpus_manifest).read_text())
    if cmf.get("corpus_name") != corpus_id:
        raise SystemExit(f"corpus manifest mismatch: {cmf.get('corpus_name')} != {corpus_id}")

    by_split: dict[tuple[str, str], list[dict]] = {}
    n_bad = 0
    with open(args.labels) as f:
        for line in f:
            row = json.loads(line)
            if (row["dataset"], row["split"]) not in (("hotpotqa", "validation"), ("musique", "dev")):
                continue
            if any(k not in row for k in REQUIRED) or not str(row["question"]).strip():
                n_bad += 1
                continue
            key = (row["dataset"], row["split"])
            by_split.setdefault(key, []).append(row)

    rng = random.Random(args.seed)
    out_path = Path(args.out)
    shard_dir = out_path.parent / "heldout_eval_shards"
    shard_dir.mkdir(parents=True, exist_ok=True)
    blocks = []
    audit = {"skipped_bad_rows": n_bad, "datasets": {}}
    for (dataset, split), quota in ((("hotpotqa", "validation"), args.quota_hotpot),
                                    (("musique", "dev"), args.quota_musique)):
        rows = by_split.get((dataset, split), [])
        if not rows:
            raise SystemExit(f"no rows for {dataset}/{split} in {args.labels}")
        # dedup by question hash within the eval selection (§4.4)
        seen: set[str] = set()
        uniq = []
        for r in rows:
            qh = question_hash(r["question"].strip())
            if qh in seen:
                continue
            seen.add(qh)
            uniq.append(r)
        picked = sorted(rng.sample(uniq, min(quota, len(uniq))),
                        key=lambda r: r["query_id"])
        recs = [convert_row(r, corpus_id) for r in picked]
        # write the shard JSONL (load_tasks-compatible: blocks[].file)
        shard = shard_dir / f"{dataset}_{split}.jsonl"
        with open(shard, "w") as f:
            for rec in recs:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        blocks.append({
            "dataset": dataset,
            "split": split,
            "file": str(shard),
            "n_records": len(recs),
            "quota_requested": quota,
            "quota_unmet": len(recs) < quota,
            "sha256": sha256_file(shard),
        })
        audit["datasets"][f"{dataset}/{split}"] = {
            "source_rows": len(rows), "unique_after_hash_dedup": len(uniq),
            "sampled": len(recs),
        }

    out = {
        "manifest_type": "heldout_eval",
        "protocol_revision": "v1",
        "corpus_id": corpus_id,
        "corpus_manifest_sha256": cmf.get("docs", {}).get("sha256"),
        "labels_source": str(args.labels),
        "labels_sha256": sha256_file(args.labels),
        "sample_seed": args.seed,
        "selection_rule": "random.Random(seed).sample over question-hash-deduped rows, sorted by query_id",
        "overlap_note": (
            "benchmark-derived corpus: corpus documents were built from the same underlying "
            "datasets (hotpotqa train+distractor pool, musique dev); eval questions were "
            "excluded from upstream TRAINING pools, but corpus text may overlap eval evidence "
            "passages. Recorded per spec §4.4; not claimed leak-free."
        ),
        "blocks": blocks,
        "audit": audit,
    }
    write_json_atomic(args.out, out)
    n_total = sum(b["n_records"] for b in blocks)
    print(f"wrote {args.out}: {n_total} tasks "
          f"({', '.join(b['dataset'] + ':' + str(b['n_records']) for b in blocks)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
