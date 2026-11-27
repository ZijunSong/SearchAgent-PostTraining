"""combine.py — build the A3 manifest (spec §1.1, §19 step 7).

A3 = direct composition of the A1 (S1ᴬ) and A2 (S2ᴮ) checkpoints. This script
ONLY generates the composition manifest; it must NOT start any training task,
run any optimizer step, tune thresholds or adjust prompts. Provenance checks:
each component's fixed training partner must hash to the corresponding initial
model (S1ᴬ trained against S2₀; S2ᴮ against S1₀).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from common.hashing import hash_dir  # noqa: E402
from common.io_utils import write_json_atomic  # noqa: E402
from training.checkpoints import PairCheckpointError, a3_combine_manifest  # noqa: E402


def load_run_manifest(run_dir: str | Path, arm: str, checkpoint: str = "final") -> dict:
    run_dir = Path(run_dir)
    # final pair manifest from the training run's checkpoint store
    pairs = sorted(run_dir.glob("checkpoints/pair_*/manifest.json"))
    if not pairs:
        raise FileNotFoundError(f"no committed pair checkpoints under {run_dir}")
    manifest = json.loads(pairs[-1].read_text())
    if manifest.get("arm") != arm:
        raise PairCheckpointError(f"run {run_dir} is arm={manifest.get('arm')!r}, expected {arm!r}")
    if checkpoint != "final":
        raise ValueError("protocol v1 uses the final checkpoint for the main result (§12.4)")
    # The trainer's own record of the fixed partner (hash of the initial
    # checkpoint each side trained against) lives in plan.json; the pair
    # manifest's initial_reference_only block is the fallback.
    plan_partner = {}
    plan_path = Path(manifest.get("resolved_config", "x")).parent / "plan.json"
    if plan_path.is_file():
        plan_partner = json.loads(plan_path.read_text()).get("fixed_partner", {}) or {}

    return {
        "arm": arm,
        "seed": manifest.get("seed"),
        "run_dir": str(run_dir),
        "final_s1_checkpoint": (manifest.get("s1_checkpoint") or {}).get("checkpoint"),
        "final_s1_files_hash": (manifest.get("s1_checkpoint") or {}).get("files_hash"),
        "final_s2_checkpoint": (manifest.get("s2_checkpoint") or {}).get("checkpoint"),
        "final_s2_files_hash": (manifest.get("s2_checkpoint") or {}).get("files_hash"),
        # the fixed partner each side trained against — must hash to the
        # corresponding INITIAL model for A3 composition (§17 provenance)
        "fixed_partner": {
            "s2": plan_partner.get("s2") or _partner_block(manifest, "s1_checkpoint"),
            "s1": plan_partner.get("s1") or _partner_block(manifest, "s2_checkpoint"),
        },
    }


def _partner_block(manifest: dict, key: str) -> dict | None:
    block = manifest.get(key) or {}
    if block.get("source") == "initial_reference_only":
        # frozen side: partner = the initial checkpoint referenced by the run
        init = manifest.get("initial_pair_manifest")
        return {"source": "initial", "ref": init, "files_hash": block.get("files_hash")}
    # the trained side's partner is the OTHER side's initial reference — the
    # trainer records it in the run's plan.json. v1.1 plan.json carried a
    # fixed_partner block (hash included); v1.2 plan.json records the partner
    # directories as s1_source/s2_source paths only, so the dir hash is
    # recomputed here and verified against the init manifest by
    # a3_combine_manifest's partner_ok (§17 provenance, hash comparison).
    plan_path = Path(manifest.get("resolved_config", "x")).parent / "plan.json"
    if plan_path.is_file():
        plan = json.loads(plan_path.read_text())
        ref = plan.get("s2_source") if key == "s1_checkpoint" else plan.get("s1_source")
        if not ref:
            return None
        return {"source": "initial", "ref": ref, "files_hash": hash_dir(ref)}
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--s1-run", required=True, help="run dir of the s1_only training")
    ap.add_argument("--s2-run", required=True, help="run dir of the s2_only training")
    ap.add_argument("--checkpoint", default="final")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--init-manifest", default="checkpoints/init/init_pair.json")
    ap.add_argument("--out", default="manifests/a3_combine.json")
    args = ap.parse_args()

    try:
        s1_run = load_run_manifest(args.s1_run, "s1_only", args.checkpoint)
        s2_run = load_run_manifest(args.s2_run, "s2_only", args.checkpoint)
        init = json.loads(Path(args.init_manifest).read_text())
        manifest = a3_combine_manifest(args.out, s1_run, s2_run, init, args.seed)
    except (PairCheckpointError, FileNotFoundError) as e:
        write_json_atomic(Path(args.out).with_suffix(".rejected.json"), {
            "status": "REJECTED", "reason": str(e),
        })
        print(f"combine REJECTED: {e}")
        return 2

    print(json.dumps(manifest, indent=2))
    print(f"A3 combine manifest written (no training was started): {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
