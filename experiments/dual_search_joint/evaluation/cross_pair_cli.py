"""cross_pair CLI (spec §19 step 9): the five diagnostic cells of §16.5."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from common.io_utils import write_json_atomic  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(prog="evaluation.cross_pair")
    ap.add_argument("--run-root", default="runs")
    ap.add_argument("--seeds", default="42,43,44")
    ap.add_argument("--out", default="reports/cross_pair.json")
    args = ap.parse_args()

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    from evaluation.cross_pair import build_cross_pair_plan, compatibility_table

    plan = build_cross_pair_plan(args.run_root, seeds)
    # cells requiring checkpoints that don't exist yet are reported honestly
    out = {
        "plan": plan,
        "results": [],
        "note": "cells execute on the machine holding the checkpoints; missing "
                "checkpoints are reported, never skipped silently (§16.5)",
    }
    write_json_atomic(args.out, out)
    print(f"cross_pair plan -> {args.out} ({len(plan)} cells)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
