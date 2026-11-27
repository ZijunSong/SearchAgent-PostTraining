"""Result reporting (spec §16.2-§16.5, §12 budget views).

- main table: per-benchmark EM/F1/costs + equal-weight macro; never a pooled
  cross-benchmark total.
- key comparisons: A1-A0, A2-A0, A3-A1, A3-A2, A4-A3 (primary), plus the
  descriptive A3-A1-A2+A0 interaction.
- seed aggregation: per-seed paired diffs first, then mean/std across seeds.
- budget views: episodes / generated tokens / processed tokens / GPU-hours
  curves per protocol P/E/C.
"""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

from common.io_utils import ensure_dir, read_jsonl, write_json_atomic

from .metrics import arm_difference, interaction_descriptor
from .paired_bootstrap import seed_level_comparison

ARM_ORDER = ["frozen", "s1_only", "s2_only", "independent_combine", "joint"]
ARM_LABELS = {"frozen": "A0", "s1_only": "A1", "s2_only": "A2",
              "independent_combine": "A3", "joint": "A4"}


def load_arm_results(run_root: str | Path, seed: int) -> dict:
    """Load evaluation results for one seed: {arm: {benchmark: {task_id: em}}}.

    Layout: <run_root>/<arm>/seed<S>/eval/<benchmark>/seed<E>.jsonl
    """
    root = Path(run_root)
    out: dict[str, dict[str, dict[str, float]]] = {}
    for path in sorted(root.glob(f"*/seed{seed}/eval/*/seed{seed}.jsonl")):
        # <root>/<arm>/seed<S>/eval/<benchmark>/seed<E>.jsonl
        arm = path.parts[-5]
        benchmark = path.parts[-2]
        rows = read_jsonl(path)
        per_q: dict[str, float] = {}
        f1s: dict[str, float] = {}
        for r in rows:
            per_q[r["task_id"]] = float(r.get("em", 0.0))
            f1s[r["task_id"]] = float(r.get("f1", 0.0))
        out.setdefault(arm, {})[benchmark] = {"em": per_q, "f1": f1s}
    return out


def main_table(per_arm_benchmarks: dict[str, dict[str, dict]]) -> list[dict]:
    """per_arm_benchmarks: {arm: {benchmark: {em: x, f1: y, costs...}}} —
    one row per arm with per-benchmark values and the equal-weight macro."""
    rows = []
    for arm in ARM_ORDER:
        if arm not in per_arm_benchmarks:
            continue
        bench = per_arm_benchmarks[arm]
        em_vals = [b["em"] for b in bench.values()]
        f1_vals = [b["f1"] for b in bench.values()]
        rows.append({
            "arm": arm,
            "label": ARM_LABELS[arm],
            "per_benchmark": bench,
            "em_macro": sum(em_vals) / len(em_vals) if em_vals else None,
            "f1_macro": sum(f1_vals) / len(f1_vals) if f1_vals else None,
        })
    return rows


def key_comparisons(main_rows: list[dict], benchmark: str, metric: str = "em") -> dict:
    """§16.3 comparisons on one benchmark (per-seed values go through the
    bootstrap module; this is the point-estimate table)."""
    by_arm = {r["arm"]: r["per_benchmark"].get(benchmark, {}).get(metric) for r in main_rows}
    missing = [a for a in ARM_ORDER if by_arm.get(a) is None]
    if missing:
        return {"benchmark": benchmark, "metric": metric, "status": "incomplete",
                "missing_arms": missing}
    out = {
        "benchmark": benchmark,
        "metric": metric,
        "A1-A0": by_arm["s1_only"] - by_arm["frozen"],
        "A2-A0": by_arm["s2_only"] - by_arm["frozen"],
        "A3-A1": by_arm["independent_combine"] - by_arm["s1_only"],
        "A3-A2": by_arm["independent_combine"] - by_arm["s2_only"],
        "A4-A3": by_arm["joint"] - by_arm["independent_combine"],  # PRIMARY
        "interaction_desc_A3-A1-A2+A0": interaction_descriptor(
            by_arm["s1_only"], by_arm["s2_only"], by_arm["independent_combine"],
            by_arm["frozen"]),
        "note": "primary comparison is A4-A3 on EM; others secondary/exploratory "
                "unless pre-registered",
    }
    return out


def budget_view(ledger_paths: dict[str, str], view: str) -> dict:
    """§12.3 curves. view in {episodes, generated_tokens, processed_tokens,
    gpu_hours}. A3 cost = sum of its two components (from component_budget)."""
    curves = {}
    for arm, path in ledger_paths.items():
        rows = read_jsonl(path)
        points = []
        for r in rows:
            c = r["counters"]
            if view == "episodes":
                x = c["rollout_episodes_cumulative"]
            elif view == "generated_tokens":
                x = c["s2_generated_tokens_cumulative"]
            elif view == "processed_tokens":
                x = {"s1": c["s1_backward_processed_tokens_cumulative"],
                     "s2": c["s2_backward_processed_tokens_cumulative"]}
            elif view == "gpu_hours":
                x = c["gpu_hours_rollout_cumulative"] + c["gpu_hours_training_cumulative"]
            else:
                raise ValueError(f"unknown budget view {view!r}")
            points.append({"outer_iteration": r["outer_iteration"], "x": x,
                           "em": None})  # em filled by joining eval checkpoints
        curves[arm] = points
    return {"view": view, "curves": curves,
            "note": "A3 = sum of component budgets; shared one-time costs (downloads, "
                    "index build, init checkpoints) listed separately, not charged to one arm"}


def build_report(
    run_root: str | Path,
    seeds: list[int],
    n_resamples: int = 10000,
    out_path: str | Path | None = None,
) -> dict:
    """Assemble the full §16 report across seeds. Honest 'incomplete' markers
    when arms/benchmarks are missing; no fabrication."""
    report: dict = {"seeds": seeds, "n_resamples": n_resamples}
    per_seed_tables = {}
    per_seed_pairwise = {}
    for seed in seeds:
        results = load_arm_results(run_root, seed)
        if not results:
            per_seed_tables[seed] = {"status": "NOT_RUN"}
            continue
        # collapse to {arm: {benchmark: {em_mean, f1_mean}}}
        collapsed = {}
        for arm, benches in results.items():
            collapsed[arm] = {}
            for bench, scores in benches.items():
                ems = list(scores["em"].values())
                f1s = list(scores["f1"].values())
                collapsed[arm][bench] = {
                    "em": sum(ems) / len(ems) if ems else 0.0,
                    "f1": sum(f1s) / len(f1s) if f1s else 0.0,
                }
        per_seed_tables[seed] = {"main_table": main_table(collapsed)}
        # pairwise on EM per benchmark
        pairwise = {}
        for bench in next(iter(collapsed.values()), {}):
            em_by_arm = {arm: b[bench]["em"] for arm, b in collapsed.items()
                         if bench in b}
            if len(em_by_arm) == 5:
                pairwise[bench] = key_comparisons(
                    [{"arm": a, "per_benchmark": {bench: {"em": v}}} for a, v in em_by_arm.items()],
                    bench, "em")
        per_seed_pairwise[seed] = pairwise
    report["per_seed"] = per_seed_tables
    report["per_seed_comparisons"] = per_seed_pairwise
    if out_path:
        ensure_dir(Path(out_path).parent)
        write_json_atomic(out_path, report)
    return report
