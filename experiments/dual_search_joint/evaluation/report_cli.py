"""report CLI (spec §19 step 8-9): aggregate per-seed results, paired bootstrap,
budget views and cross-pair diagnostics into reports/."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from common.io_utils import write_json_atomic  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(prog="evaluation.report")
    ap.add_argument("--run-root", default="runs")
    ap.add_argument("--seeds", default="42,43,44")
    ap.add_argument("--paired-bootstrap", type=int, default=10000)
    ap.add_argument("--budget-view", default=None,
                    help="comma list: episodes,generated_tokens,processed_tokens,gpu_hours")
    ap.add_argument("--cross-pair", action="store_true")
    ap.add_argument("--out", default="reports/final_report.json")
    args = ap.parse_args()

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    from evaluation.report import build_report

    report = build_report(args.run_root, seeds, n_resamples=args.paired_bootstrap,
                          out_path=args.out)

    if args.budget_view:
        from common.io_utils import read_jsonl

        views = {}
        for view in args.budget_view.split(","):
            ledger_paths = {}
            from pathlib import Path as _P

            for led in sorted(_P(args.run_root).glob("*/seed*/budget.jsonl")):
                arm = led.parts[-3]
                ledger_paths[arm] = str(led)
            if ledger_paths:
                from evaluation.report import budget_view

                views[view] = budget_view(ledger_paths, view)
        report["budget_views"] = views

    if args.cross_pair:
        from evaluation.cross_pair import build_cross_pair_plan

        report["cross_pair_plan"] = build_cross_pair_plan(args.run_root, seeds)

    write_json_atomic(args.out, report)
    status = {s: report["per_seed"].get(s, {}).get("status", "ok") for s in seeds}
    print(f"report -> {args.out}; per-seed status: {status}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
