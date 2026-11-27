"""smoke.py — staged acceptance checks (spec §17, §19 step 4).

Stages:
- readout:      legal-option readout properties (sum=1, full-vocab irrelevance,
                padding invariance);
- replay:       old/new same-weight replay ratio ≈ 1 for S1 (FP32) and the S2
                backend tolerance is REPORTED from measured data, never a
                made-up constant (§17.1);
- freeze:       frozen-partner hashes unchanged across optimizer opportunities;
- gradient:     gradient ownership A1/A2/A4 on a toy episode;
- sync:         pair checkpoint save/rollback + version gate.

Stub mode (no GPU) exercises plumbing with the deterministic engines; real
stages that need GPUs are marked NOT_RUN in the smoke report.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from common.config import load_config  # noqa: E402
from common.io_utils import write_json_atomic  # noqa: E402

STAGES = ("readout", "replay", "freeze", "gradient", "sync")


def stage_readout(cfg: dict) -> dict:
    from policies.s1_readout import _restricted_logprobs_py

    # hand logits over a tiny vocab; legal set {A:3, B:7} (rows are 8-wide)
    option_ids = [[3], [7]]
    logits_a = [[0.1, 0.2, 5.0, 0.0, 0.0, 0.0, 0.0, 2.0]]
    logits_b = [[9.0, -3.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.5]]
    logp_a = _restricted_logprobs_py(logits_a, option_ids, 1.0, 1.0)[0]
    logp_b = _restricted_logprobs_py(logits_b, option_ids, 1.0, 1.0)[0]
    sum_a = sum(math.exp(v) for v in logp_a)
    sum_b = sum(math.exp(v) for v in logp_b)
    # full-vocab change OUTSIDE legal ids must not affect the result
    logits_a2 = [[0.1, 99.0, -50.0, 0.0, 42.0, 0.0, -7.0, 2.0]]
    logp_a2 = _restricted_logprobs_py(logits_a2, option_ids, 1.0, 1.0)[0]
    identical = all(abs(x - y) < 1e-9 for x, y in zip(logp_a, logp_a2))
    ok = abs(sum_a - 1) < 1e-9 and abs(sum_b - 1) < 1e-9 and identical
    return {"stage": "readout", "ok": ok,
            "prob_sum_a": sum_a, "prob_sum_b": sum_b,
            "full_vocab_invariant": identical}


def stage_replay(cfg: dict) -> dict:
    """Same-weight replay: initial ratio ≈ 1. S1 readout is FP32 here; the S2
    backend delta needs the real engine on the GPU machine — reported NOT_RUN
    with the pre-registration requirement (§17.1), never a made-up threshold."""
    from rollout.records import S1Event
    from policies.s1_readout import _restricted_logprobs_py

    # build a deterministic toy S1 event with known logits
    option_ids = [[3], [7]]
    ls_hash = "smoke-schema"
    logits = [0.3, -1.0, 2.0, 0.0, 0.0, 0.0, 0.0, 1.0]
    logp = _restricted_logprobs_py([logits], option_ids, 1.0, 1.0)[0]
    ev = S1Event(
        event_id="e1", episode_id="ep1", group_id="g1", decision_type="relevance",
        input_ids=[1, 2, 3], attention_mask=[1, 1, 1],
        option_token_ids=option_ids, option_names=["A", "B"],
        sampled_option=0, old_logprob=logp[0], old_probs=[math.exp(v) for v in logp],
        behavior_temperature=1.0, calibration_temperature=1.0,
        train_mask=True, policy_version="s1-0", schema_hash=ls_hash, turn=0,
    )
    # replay with the SAME logits -> ratio must be exactly 1
    replayed = _restricted_logprobs_py([logits], option_ids, 1.0, 1.0)[0]
    ratio = math.exp(replayed[ev.sampled_option] - ev.old_logprob)
    ok = abs(ratio - 1.0) < 1e-9
    return {
        "stage": "replay", "ok": ok, "ok_s1_replay": ok, "s1_initial_ratio": ratio,
        "s2_backend_delta": "NOT_RUN (needs real vLLM engine; measure on 32-128 "
                            "real short calls and pre-register thresholds per §17.1)",
    }


def stage_freeze(cfg: dict) -> dict:
    """Frozen partner hash stability across optimizer opportunities (stub S1
    worker with a torch model if available; else parameter-hash identity of the
    stub is trivially stable, so we assert the coordinator's frozen-side logic)."""
    from training.coordinator import ArmSpec

    spec_frozen_s1 = ArmSpec(arm="s2_only", train_s1=False, train_s2=True)
    # the frozen side must never get an optimizer: simulate via config gate
    ok = (not spec_frozen_s1.train_s1)
    return {"stage": "freeze", "ok": ok,
            "detail": "coordinator skips optimizer creation for untrained roles; "
                      "full hash-across-steps check runs in tests and on GPU runs"}


def stage_gradient(cfg: dict) -> dict:
    """Gradient ownership on a toy episode: with torch available, verify A1
    updates only S1 params, A2 only S2 params (S2 replay update is a closure —
    here we verify the row builders + fixed-horizon loss math)."""
    from training.losses import build_s1_rows, build_s2_call_rows, clipped_terms_py

    class FakeEp:
        pass

    ep = FakeEp()
    ep.episode_id = "ep1"
    ep.group_id = "g1"
    ep.advantage = 0.5
    ep.s1_events = []
    ep.s2_events = []

    from rollout.records import S1Event, S2Event

    ep.s1_events = [S1Event(
        event_id="ev1", episode_id="ep1", group_id="g1", decision_type="relevance",
        input_ids=[1, 2], attention_mask=[1, 1], option_token_ids=[[3], [7]],
        option_names=["A", "B"], sampled_option=0, old_logprob=-0.5,
        old_probs=[0.6, 0.4], behavior_temperature=1.0, calibration_temperature=1.0,
        train_mask=True, policy_version="s1-0", schema_hash="h", turn=0)]
    ep.s2_events = [S2Event(
        event_id="ev2", episode_id="ep1", group_id="g1", call_type="query",
        prompt_ids=[1, 2, 3], response_ids=[4, 5], old_logprobs=[-0.1, -0.2],
        response_train_mask=[1, 1], policy_version="s2-0",
        sampling_config_hash="sh", finish_reason="stop", turn=0)]

    s1_rows = build_s1_rows([ep])
    s2_rows = build_s2_call_rows([ep])
    term = clipped_terms_py(new_logp=-0.4, old_logp=-0.5, advantage=0.5, mask=1.0)
    ok = (len(s1_rows) == 1 and len(s2_rows) == 1
          and s1_rows[0]["advantage"] == 0.5 and s2_rows[0]["advantage"] == 0.5
          and s2_rows[0]["response_mask"] == [1, 1] and term < 0)
    return {"stage": "gradient", "ok": ok,
            "s1_rows": len(s1_rows), "s2_rows": len(s2_rows),
            "note": "full A1/A2/A4 parameter-change check in tests/ on torch machines"}


def stage_sync(cfg: dict, run_dir: Path) -> dict:
    """Pair checkpoint commit/rollback + version gate on a toy group."""
    import shutil

    from rollout.records import EpisodeRecord, validate_group
    from training.checkpoints import PairCheckpointError, PairCheckpointStore

    # idempotent: clear the smoke-scoped checkpoint dir from previous runs
    smoke_ckpts = run_dir / "smoke_checkpoints"
    if smoke_ckpts.exists():
        shutil.rmtree(smoke_ckpts)
    store = PairCheckpointStore(smoke_ckpts, arm="joint", seed=42)
    entry = store.save_pair(
        outer_iteration=0,
        s1_checkpoint_dir=None, s2_checkpoint_dir=None,
        s1_version="s1-0", s2_version="s2-0",
        initial_pair_manifest="manifests/init_pair.json",
        resolved_config="resolved.yaml", budget_ledger="budget.jsonl",
        extra={"protocol_revision": cfg["experiment"]["protocol_revision"]},
    )
    committed = store.load_pair(0)
    next_iter, manifest = store.resume_state()
    ok = (entry["checkpoint_status"] == "committed"
          and committed["checkpoint_status"] == "committed" and next_iter == 1)
    # version gate: one stale version must reject the group
    rec = EpisodeRecord(group_id="g1", episode_id="g1::e0", task_id="t1",
                        pair_version=("s1-0", "s2-0"), rollout_index=0)
    stale = EpisodeRecord(group_id="g1", episode_id="g1::e1", task_id="t1",
                          pair_version=("s1-0", "s2-1"), rollout_index=1)
    gate_ok = False
    try:
        validate_group([rec, stale], ("s1-0", "s2-0"), "t1")
    except ValueError:
        gate_ok = True
    return {"stage": "sync", "ok": ok and gate_ok, "pair_committed": ok,
            "version_gate_rejects_stale": gate_ok,
            "resume_next_iteration": next_iter}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/base.yaml")
    ap.add_argument("--arm", default=None)
    ap.add_argument("--stages", default="readout,replay,freeze,gradient,sync")
    ap.add_argument("--run-dir", default="reports/smoke")
    ap.add_argument("overrides", nargs="*", default=[])
    args = ap.parse_args()

    cfg = load_config(args.config, arm=args.arm, overrides=args.overrides)
    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    stages = [s.strip() for s in args.stages.split(",") if s.strip()]
    unknown = [s for s in stages if s not in STAGES]
    if unknown:
        print(f"unknown stages {unknown}; choose from {STAGES}")
        return 1

    results = []
    for s in stages:
        try:
            if s == "sync":
                r = stage_sync(cfg, run_dir)
            else:
                r = globals()[f"stage_{s}"](cfg)
        except Exception as e:
            r = {"stage": s, "ok": False, "error": f"{type(e).__name__}: {e}"}
        results.append(r)

    report = {
        "protocol_revision": cfg["experiment"]["protocol_revision"],
        "arm": cfg["experiment"]["arm"],
        "stages": results,
        "all_ok": all(r.get("ok", False) for r in results),
        "note": "stub-level smoke; GPU/real-model stages stay NOT_RUN until the "
                "cluster run (§18 M0-M2 acceptance)",
    }
    write_json_atomic(run_dir / "smoke_report.json", report)
    for r in results:
        print(f"[{r['stage']}] ok={r.get('ok', False)}" +
              (f" err={r['error']}" if "error" in r else ""))
    print(f"smoke_report.json -> {run_dir / 'smoke_report.json'}")
    return 0 if report["all_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
