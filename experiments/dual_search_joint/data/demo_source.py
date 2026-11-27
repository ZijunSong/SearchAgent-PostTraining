"""Demo data generator: a tiny synthetic corpus + QA set for stub-mode
plumbing runs (train smoke / eval smoke). Explicitly labeled demo_*; never
eligible for formal results and never silently substituted for real data —
the manifest records the source kind."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from common.io_utils import write_json_atomic, write_jsonl  # noqa: E402


def build_demo(out_dir: str | Path, n_questions: int = 32, n_docs: int = 64,
               seed: int = 0) -> dict:
    import random

    rng = random.Random(seed)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    docs = []
    for i in range(n_docs):
        entity = f"entity_{i}"
        docs.append({
            "doc_id": f"demo::doc{i:04d}",
            "title": f"Article about {entity}",
            "text": f"{entity} is a demo entity used by the stub search environment. "
                    f"Its key attribute is attr_{i % 8}. "
                    + " ".join(f"filler{i}word{j}" for j in range(20)),
        })
    write_jsonl(out / "demo_corpus.jsonl", docs)

    tasks = []
    for q in range(n_questions):
        a, b = rng.randrange(n_docs), rng.randrange(n_docs)
        answer = f"attr_{a % 8}"
        tasks.append({
            "task_id": f"demo/train/q{q:04d}",
            "dataset": "demo",
            "split": "train",
            "question": f"What is the key attribute of entity_{a} as related to entity_{b}?",
            "answers": [answer],
            "supporting_doc_ids": [f"demo::doc{a:04d}"],
            "corpus_id": "demo_stub",
            "source_record_id": f"demo-q{q:04d}",
        })
    write_jsonl(out / "demo_train.jsonl", tasks)

    heldout = []
    for q in range(n_questions // 4):
        a = rng.randrange(n_docs)
        heldout.append({
            "task_id": f"demo/heldout/q{q:04d}",
            "dataset": "demo",
            "split": "heldout_eval",
            "question": f"What is the key attribute of entity_{a}?",
            "answers": [f"attr_{a % 8}"],
            "supporting_doc_ids": [f"demo::doc{a:04d}"],
            "corpus_id": "demo_stub",
            "source_record_id": f"demo-h{q:04d}",
        })
    write_jsonl(out / "demo_heldout.jsonl", heldout)

    manifest = {
        "kind": "demo_stub",
        "note": "synthetic plumbing data; NOT eligible for formal results",
        "corpus": {"file": str(out / "demo_corpus.jsonl"), "n_docs": n_docs,
                   "corpus_id": "demo_stub", "corpus_revision": "demo-rev0"},
        "train": {"file": str(out / "demo_train.jsonl"), "n": len(tasks)},
        "heldout": {"file": str(out / "demo_heldout.jsonl"), "n": len(heldout)},
    }
    write_json_atomic(out / "demo_manifest.json", manifest)
    return manifest


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/demo")
    ap.add_argument("--n-questions", type=int, default=32)
    args = ap.parse_args()
    m = build_demo(args.out, n_questions=args.n_questions)
    print(json.dumps(m, indent=2))
