"""train.py — main training entry (spec §19 step 6, §9).

One coordinator for A1/A2/A4 (arm config switches train_s1/train_s2). A0 never
trains; A3 never trains (use scripts/combine.py).

--dry-run: parse configs, print the five-arm model sources, training targets,
budgets and output paths; allocate no GPU, start nothing (spec §19).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from common.config import config_digest, describe, load_config, resolved_config_path  # noqa: E402
from common.io_utils import write_json_atomic  # noqa: E402
from common.triton_threadsafe_autotune import apply as _triton_threadsafe  # noqa: E402

_triton_threadsafe()  # r22b: serialize triton autotune miss→benchmark (08u4f root cause)


def plan_runs(cfg: dict, run_root: str = "runs") -> dict:
    """The five-arm plan with actual model sources (used by --dry-run)."""
    arm = cfg["experiment"]["arm"]
    tr = cfg["training"]
    N = (int(tr["questions_per_outer_iteration"]) * int(tr["group_size"])
         * int(tr["outer_iterations"]))
    plan = {
        "arm": arm,
        "train_s1": bool(tr["train_s1"]),
        "train_s2": bool(tr["train_s2"]),
        "protocol_p_collected_episodes": N,
        "s1_source": cfg["models"]["s1"]["init_path"],
        "s2_source": cfg["models"]["s2"]["init_path"],
        "output_dir": f"{run_root}/{arm}/seed{cfg['experiment']['seed']}",
        "budget_protocol": cfg["experiment"].get("budget_protocol", "per_model"),
    }
    if arm == "independent_combine":
        comp = cfg.get("composition", {})
        plan["composition"] = {
            "s1_from": comp.get("s1_from_arm"),
            "s2_from": comp.get("s2_from_arm"),
            "note": "no training; checkpoints come from those runs at the same seed",
        }
    if arm == "frozen":
        plan["note"] = "A0 trains nothing; evaluate the initial pair only"
    return plan


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/base.yaml")
    ap.add_argument("--arm", default=None)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--run-root", default="runs")
    ap.add_argument("overrides", nargs="*", default=[])
    args = ap.parse_args()

    cfg = load_config(args.config, arm=args.arm, overrides=args.overrides)
    plan = plan_runs(cfg, args.run_root)

    if args.dry_run:
        print(describe(cfg))
        print(json.dumps(plan, indent=2))
        return 0

    arm = cfg["experiment"]["arm"]
    if arm in ("frozen", "independent_combine"):
        print(f"arm={arm} trains nothing: "
              + ("A0 evaluates the initial pair (evaluation.evaluate)." if arm == "frozen"
                 else "A3 composes checkpoints (scripts.combine)."))
        return 2

    out_dir = Path(plan["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    resolved = resolved_config_path(cfg, out_dir)
    write_json_atomic(out_dir / "plan.json", {**plan, "config_digest": config_digest(cfg)})

    try:
        from training.coordinator import DualPolicyCoordinator
        from training.verl_bridge import probe_verl

        verl = probe_verl()
        runtime_mode = cfg.get("runtime", {}).get("mode", "auto")
        if runtime_mode in ("real", "auto"):
            from scripts.real_runtime import build_real_runtime

            rt = build_real_runtime(cfg, str(out_dir), purpose="train")
        else:
            from scripts.runtime import build_runtime

            rt = build_runtime(cfg, str(out_dir), mode=runtime_mode)
        if getattr(rt, "mode", "real") == "stub" and not cfg.get("runtime", {}).get("allow_stub_training"):
            print(json.dumps({
                "status": "NOT_RUN",
                "reason": "stub runtime is not eligible for training; run on the GPU "
                          "cluster with the locked verl/vllm/peft environment",
                "verl_integration": verl.to_dict(),
                "plan": plan,
            }, indent=2))
            return 3
        for note in getattr(rt, "notes", []):
            print(f"[runtime] {note}")

        # ---- real-mode engine construction happens here on the GPU machine:
        # S1 worker (policies.s1_worker.S1PolicyWorker with torch model +
        # attach_optimizer), S2 trainable = S2ReplayUpdater (fresh RL LoRA over
        # the frozen S2₀ base, call-level replay update §8.5), and the
        # DualPolicyCoordinator below with the same sync semantics.
        from data.prepare import load_tasks

        tasks = load_tasks(cfg["data"]["train_manifest"])
        answers = {t["task_id"]: t["answers"] for t in tasks}

        s2_replay_update = None
        if getattr(rt, "mode", "real") == "real" and cfg["training"].get("train_s2"):
            import torch
            from peft import LoraConfig, TaskType, get_peft_model
            from policies.loaders import load_text_policy
            from policies.s2_replay_updater import S2ReplayUpdater

            s2_model, s2_tok, _rep = load_text_policy(
                cfg["models"]["s2"]["init_path"], role="s2", purpose="training",
                attach_fresh_lora=True, lora_cfg=cfg["models"]["s2"])
            # r22 Stage 3: device leaves hardcode (was always cuda:2). The 1n8g
            # layout pins the trainer to its own EXCLUSIVE card via entry
            # override (runtime.devices.s2_trainer=cuda:2) — structurally
            # ending the r19/r20 engine-vs-trainer shared-card OOM era.
            s2_model.to(cfg.get("runtime", {}).get("devices", {}).get(
                "s2_trainer", "cuda:2"))  # vLLM rollout 独占 cuda:0；S2 trainer 用 cuda:2
            # rollout 侧 vLLM 引擎持 bf16 底座；训练侧 autograd 只对新 LoRA
            s2_replay_update = S2ReplayUpdater(
                model=s2_model, tokenizer=s2_tok,
                lr=float(cfg["models"]["s2"]["learning_rate"]),
                max_grad_norm=float(cfg["training"]["max_grad_norm"]),
                # r23: row batching over the per-row replay loop (1 = legacy
                # path; >1 batches rows into padded forwards with an on-GPU
                # equivalence probe — see S2ReplayUpdater module docstring)
                row_batch=int(cfg.get("runtime", {}).get("s2_replay_row_batch", 1)),
            )
            print(f"[train] S2ReplayUpdater ready (fresh RL LoRA, replay update, "
                  f"row_batch={s2_replay_update.row_batch})")

        # r23: optional background S2-update pipeline (overlaps the next
        # rollout; safe because the rollout engine is the frozen S2₀). Off by
        # default — runtime.s2_update_pipeline=true turns it on.
        s2_pipeline = None
        if cfg.get("runtime", {}).get("s2_update_pipeline") and s2_replay_update is not None:
            from training.s2_pipeline import S2UpdatePipeline

            s2_pipeline = S2UpdatePipeline(s2_replay_update)
            print("[train] S2 update pipeline ON (background thread, FIFO minibatch order)")

        coordinator = DualPolicyCoordinator(
            cfg=cfg,
            s1_worker=rt.s1_worker,
            s2_trainable=s2_replay_update,
            loop=rt.loop,
            task_answers=answers,
            run_dir=str(out_dir),
            s2_replay_update=s2_replay_update,
            s2_pipeline=s2_pipeline,
        )
        order = cfg.get("data", {}).get("shuffle_seed", 1729)
        ordered = sorted(tasks, key=lambda t: _stable_key(t["task_id"], order))
        cursor = 0
        start_iter = 1

        # ---- resume from the last COMMITTED pair checkpoint (attempt restarts
        # must not fork version semantics: a re-run s2-N with different weights
        # than the original s2-N breaks provenance §14.1) ----
        from training.checkpoints import load_latest_pair, apply_pair_resume

        resume = load_latest_pair(out_dir / "checkpoints")
        if resume is not None:
            _ck_it, pair_info = resume
            start_iter = _ck_it + 1  # the committed pair IS iteration N; resume at N+1
            apply_pair_resume(coordinator, pair_info, s2_replay_update)
            cursor = pair_info.get("data_cursor", {}).get("episode_offset", 0)
            print(f"[train] RESUMED at outer_iteration={start_iter} "
                  f"pair={pair_info.get('s1_version')}/{pair_info.get('s2_version')}")
        from training.checkpoints import validate_initial_pair_manifest

        init_manifest_path = Path(cfg.get("init_pair_manifest",
                                          "checkpoints/init/init_pair.json"))
        if getattr(rt, "mode", "real") == "stub" and not init_manifest_path.is_file():
            # stub runs carry stub provenance; real runs MUST have the real
            # init pair (gateway stays hard for real mode)
            init_manifest = {"protocol_revision": "stub", "s1": {}, "s2": {},
                             "stub_provenance": True}
        else:
            init_manifest = json.loads(init_manifest_path.read_text())
            validate_initial_pair_manifest(init_manifest)
        (out_dir / "init_pair_ref.json").write_text(json.dumps(init_manifest))

        async def _run():
            nonlocal cursor
            for it in range(start_iter, int(cfg["training"]["outer_iterations"]) + 1):
                batch = _next_questions(ordered, cursor,
                                        int(cfg["training"]["questions_per_outer_iteration"]))
                cursor = batch["next_cursor"]
                art = await coordinator.train_outer_iteration(batch["tasks"], it, cursor)
                ckpt = None
                ckpt_every = int(cfg["training"].get("interval_outer_iterations")
                                 or cfg["evaluation"]["interval_outer_iterations"])
                if it % ckpt_every == 0 or it == int(cfg["training"]["outer_iterations"]):
                    s1_dir = out_dir / "checkpoints" / f"s1_iter_{it:06d}"
                    s2_dir = out_dir / "checkpoints" / f"s2_iter_{it:06d}"
                    # r23: flush records + ledger through `it`, then gate the
                    # pipeline so the S2 adapter save can never interleave
                    # with an AdamW step (torn-weights guard); resume after.
                    if s2_pipeline is not None:
                        await coordinator.pause_s2_pipeline_for_checkpoint(it)
                    if cfg["training"]["train_s1"] and getattr(rt, "mode", "real") == "real":
                        from policies.loaders import save_adapter

                        save_adapter(coordinator.s1.torch_model, s1_dir)
                    if cfg["training"]["train_s2"] and getattr(rt, "mode", "real") == "real" and s2_replay_update is not None:
                        s2_replay_update.torch_model.save_pretrained(str(s2_dir))
                    if s2_pipeline is not None:
                        s2_pipeline.resume()
                    if getattr(rt, "mode", "real") == "stub":
                        # stub mode publishes empty provenance dirs; formal
                        # checkpoints only ever come from real-mode runs
                        s1_dir.mkdir(parents=True, exist_ok=True)
                        s2_dir.mkdir(parents=True, exist_ok=True)
                        (s1_dir / "STUB_NOT_FORMAL.json").write_text("{}")
                        (s2_dir / "STUB_NOT_FORMAL.json").write_text("{}")
                    ckpt = coordinator.save_iteration_checkpoint(
                        outer_iteration=it,
                        s1_adapter_dir=str(s1_dir) if cfg["training"]["train_s1"] else None,
                        s2_adapter_dir=str(s2_dir) if cfg["training"]["train_s2"] else None,
                        initial_pair_manifest=str(out_dir / "init_pair_ref.json"),
                        resolved_config=str(resolved),
                        data_cursor=cursor,
                    )
                print(f"[iter {it}] reward={art.reward_mean:.4f} "
                      f"zero_var={art.zero_variance_fraction:.2f} pair={art.pair_version}")

        async def _finish():
            # r23: drain every pending record/future so iterations.jsonl and
            # budget.jsonl are complete before the DONE gate counts rows
            await coordinator.flush_through(None)
            if s2_pipeline is not None:
                s2_pipeline.pause()
                await s2_pipeline.wait_idle()

        asyncio.run(_run())
        asyncio.run(_finish())
        write_json_atomic(out_dir / "DONE.json", {"status": "SUCCEED",
                                                  "arm": arm,
                                                  "protocol": cfg["experiment"]["protocol_revision"]})
        return 0
    except RuntimeError as e:
        write_json_atomic(out_dir / "DONE.json", {"status": "NOT_RUN", "reason": str(e)})
        print(f"train NOT_RUN: {e}")
        return 3


def _stable_key(task_id: str, seed: int) -> int:
    from common.rng import stable_int_hash

    return stable_int_hash([seed, task_id])


def _next_questions(ordered: list[dict], cursor: int, k: int) -> dict:
    """Deterministic cyclic question stream; records actual repetition counts
    (spec §12.1: presentation count != dataset coverage)."""
    n = len(ordered)
    if n == 0:
        raise ValueError("empty task list")
    tasks = [ordered[(cursor + i) % n] for i in range(k)]
    return {"tasks": tasks, "next_cursor": (cursor + k) % n}


if __name__ == "__main__":
    raise SystemExit(main())
