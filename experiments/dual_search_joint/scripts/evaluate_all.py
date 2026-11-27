"""evaluate_all.py — unified evaluation across the five arms (spec §19 step 7).

Same eval entry for A0..A4: A3 runs through exactly the same path as the
others, using its composition manifest — no special-casing. Supports
--protocol {per_model,episodes,gpu_hours} and --dry-run.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from common.config import load_config, resolved_config_path  # noqa: E402
from common.io_utils import write_json_atomic  # noqa: E402
from common.triton_threadsafe_autotune import apply as _triton_threadsafe  # noqa: E402

_triton_threadsafe()  # r22b: serialize triton autotune miss→benchmark (08u4f root cause)


def resolve_pair_for_arm(cfg: dict, run_root: str) -> dict:
    """Model sources for each arm at evaluation time (§11: arms differ only in
    checkpoint provenance)."""
    arm = cfg["experiment"]["arm"]
    seed = cfg["experiment"]["seed"]
    run_dir = Path(run_root) / arm / f"seed{seed}"
    pair = {
        "arm": arm,
        "s1_checkpoint": cfg["models"]["s1"]["init_path"],
        "s2_checkpoint": cfg["models"]["s2"]["init_path"],
        "provenance": "initial_pair",
    }
    if arm in ("s1_only", "s2_only", "joint"):
        final = run_dir / "checkpoints"
        if final.is_dir():
            pair["provenance"] = "trained_final_pair"
            pair["run_dir"] = str(run_dir)
    if arm == "independent_combine":
        pair["provenance"] = "composition_manifest"
        pair["combine_manifest"] = cfg.get("composition", {}).get("combine_manifest",
                                                                  "manifests/a3_combine.json")
    return pair


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/base.yaml")
    ap.add_argument("--arm", default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--protocol", default="per_model",
                    choices=["per_model", "episodes", "gpu_hours"])
    ap.add_argument("--run-root", default="runs")
    ap.add_argument("--benchmark", default=None, help="restrict to one benchmark block")
    ap.add_argument("--stochastic", action="store_true",
                    help="supplementary stochastic eval (3 seeds, training temp)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("overrides", nargs="*", default=[])
    args = ap.parse_args()

    overrides = list(args.overrides)
    if args.seed is not None:
        overrides.append(f"experiment.seed={args.seed}")
    cfg = load_config(args.config, arm=args.arm, overrides=overrides)
    if args.protocol:
        cfg.setdefault("budget", {})["protocol"] = args.protocol

    arm = cfg["experiment"]["arm"]
    pair = resolve_pair_for_arm(cfg, args.run_root)
    out_dir = Path(args.run_root) / arm / f"seed{cfg['experiment']['seed']}" / "eval"
    out_dir.mkdir(parents=True, exist_ok=True)
    resolved = resolved_config_path(cfg, out_dir)

    if args.dry_run:
        print(json.dumps({"arm": arm, "pair": pair, "out": str(out_dir),
                          "protocol": args.protocol}, indent=2))
        return 0

    try:
        from data.prepare import load_tasks

        manifest_path = args.benchmark and cfg["data"]["eval_manifest"]
        tasks = load_tasks(cfg["data"]["eval_manifest"],
                           block_dataset=args.benchmark)
        if not tasks:
            print("no eval tasks found (prepare data first: python -m data.prepare)")
            return 2
        smoke_n = int(cfg.get("evaluation", {}).get("eval_smoke_n") or 0)
        if smoke_n:
            tasks = tasks[:smoke_n]  # deterministic head slice for the smoke gate
        answers = {t["task_id"]: t["answers"] for t in tasks}
        runtime_mode = cfg.get("runtime", {}).get("mode", "auto")
        if runtime_mode in ("real", "auto"):
            from scripts.real_runtime import build_real_runtime

            rt = build_real_runtime(cfg, str(out_dir))
        else:
            from scripts.runtime import build_runtime

            rt = build_runtime(cfg, str(out_dir))
        if getattr(rt, "mode", None) == "stub":
            print("evaluate_all NOT_RUN: stub runtime is not eligible for formal results")
            return 3
        for note in getattr(rt, "notes", []):
            print(f"[runtime] {note}")
        seeds = ([42] if not args.stochastic
                 else list(cfg["evaluation"]["seeds"])[: int(cfg["evaluation"]["stochastic_repeats"])])
        all_rows = []
        from evaluation.evaluate import run_eval, write_eval_results

        async def _eval_all_seeds():
            # one event loop for the whole pass: the vLLM AsyncLLMEngine binds
            # background tasks to the loop it was first awaited on; re-running
            # asyncio.run per seed would strand them on a dead loop
            out_pairs = []
            for eval_seed in seeds:
                results = await run_eval(
                    loop=rt.loop, tasks=tasks, task_answers=answers,
                    pair_version=(f"{arm}-s1", f"{arm}-s2"), arm=arm,
                    eval_seed=eval_seed,
                    mode="stochastic" if args.stochastic else "deterministic",
                )
                out_pairs.append((eval_seed, results))
            return out_pairs

        for eval_seed, results in asyncio.run(_eval_all_seeds()):
            bench_tag = args.benchmark or "all"
            # layout: <run_root>/<arm>/seed<S>/eval/<benchmark>/seed<E>.jsonl
            # (matches evaluation.report.load_arm_results glob)
            out_file = out_dir / bench_tag / f"seed{eval_seed}.jsonl"
            out_file.parent.mkdir(parents=True, exist_ok=True)
            write_eval_results(str(out_file), results)
            all_rows.extend(results)
            em = sum(r.em for r in results) / max(1, len(results))
            print(f"[{arm} seed={eval_seed}] n={len(results)} EM={em:.4f} "
                  f"mode={'stochastic' if args.stochastic else 'deterministic'}")
        return 0
    except RuntimeError as e:
        print(f"evaluate_all NOT_RUN: {e}")
        return 3


if __name__ == "__main__":
    raise SystemExit(main())
