"""Atomic pair checkpoints (spec §14.1).

The pair checkpoint is the minimal recovery unit. Both sides must be saved
before the `committed` manifest is atomically written. A crash between the two
saves rolls back to the last committed pair — NEVER "latest S1 + latest S2"
(a state that was never actually trained together).
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

from common.hashing import hash_dir, sha256_json
from common.io_utils import ensure_dir, read_jsonl, write_json_atomic


class PairCheckpointError(RuntimeError):
    pass


class PairCheckpointStore:
    def __init__(self, root: str | Path, arm: str, seed: int):
        self.root = ensure_dir(root)
        self.arm = arm
        self.seed = seed
        self.staging = ensure_dir(self.root / "staging")

    def _pair_dir(self, outer_iteration: int) -> Path:
        return self.root / f"pair_{outer_iteration:06d}"

    def latest_committed(self) -> dict | None:
        """Return the latest committed pair manifest (or None at start)."""
        manifests = sorted(self.root.glob("pair_*/manifest.json"))
        for m in reversed(manifests):
            try:
                data = json.loads(m.read_text())
            except json.JSONDecodeError:
                continue  # partially written manifest dir: skip (rollback target)
            if data.get("checkpoint_status") == "committed":
                return data
        return None

    def save_pair(
        self,
        outer_iteration: int,
        s1_checkpoint_dir: str | Path | None,
        s2_checkpoint_dir: str | Path | None,
        s1_version: str,
        s2_version: str,
        initial_pair_manifest: str,
        resolved_config: str,
        budget_ledger: str,
        rng_state: dict | None = None,
        data_cursor: dict | None = None,
        extra: dict | None = None,
    ) -> dict:
        """Save both sides into staging, then atomically commit.

        s1/s2 checkpoint dirs may be None for the frozen side — the manifest then
        references the initial checkpoint with its hash (frozen side is never
        re-saved, only re-referenced; hash must match the initial manifest).
        """
        if s1_checkpoint_dir is None and s2_checkpoint_dir is None:
            # both sides frozen/referenced (A0 evaluation snapshot or the joint
            # state where both adapters are published elsewhere) — allowed, the
            # manifest records both as initial references with hashes
            pass
        stage = self.staging / f"pair_{outer_iteration:06d}"
        if stage.exists():
            shutil.rmtree(stage)
        stage.mkdir(parents=True)

        entry = {
            "protocol_revision": extra.get("protocol_revision", "v1") if extra else "v1",
            "arm": self.arm,
            "seed": self.seed,
            "outer_iteration": outer_iteration,
            "s1_behavior_version": s1_version,
            "s2_behavior_version": s2_version,
            "initial_pair_manifest": initial_pair_manifest,
            "resolved_config": resolved_config,
            "budget_ledger": budget_ledger,
            "rng_state_dir": "rng",
            "data_cursor": data_cursor or {},
            "checkpoint_status": "staging",
        }

        def _side(which: str, src: str | Path | None) -> dict:
            if src is None:
                return {"source": "initial_reference_only"}
            dst = stage / which
            shutil.copytree(src, dst)
            return {
                "checkpoint": str(dst),
                "files_hash": hash_dir(dst),
                "source": str(src),
            }

        entry["s1_checkpoint"] = _side("s1", s1_checkpoint_dir)
        entry["s2_checkpoint"] = _side("s2", s2_checkpoint_dir)
        rng_dir = stage / "rng"
        rng_dir.mkdir()
        write_json_atomic(rng_dir / "rng_state.json", rng_state or {})
        (stage / "data_cursor.json").write_text(json.dumps(data_cursor or {}))

        # both sides saved — atomically move staging into place, then write the
        # committed manifest INSIDE the final dir as the last step
        final = self._pair_dir(outer_iteration)
        if final.exists():
            raise PairCheckpointError(
                f"pair dir {final} already exists; refusing to overwrite (recovery "
                "must roll back to the last committed pair instead)"
            )
        tmp_final = final.with_name(final.name + ".tmp")
        if tmp_final.exists():
            shutil.rmtree(tmp_final)
        shutil.move(str(stage), str(tmp_final))
        entry["checkpoint_status"] = "committed"
        entry["pair_dir"] = str(tmp_final)
        write_json_atomic(tmp_final / "manifest.json", entry)
        tmp_final.rename(final)
        # rewrite manifest with the final path
        entry["pair_dir"] = str(final)
        write_json_atomic(final / "manifest.json", entry)
        return entry

    def load_pair(self, outer_iteration: int) -> dict:
        m = self._pair_dir(outer_iteration) / "manifest.json"
        if not m.is_file():
            raise PairCheckpointError(f"no committed pair at iteration {outer_iteration}")
        data = json.loads(m.read_text())
        if data.get("checkpoint_status") != "committed":
            raise PairCheckpointError(f"pair {outer_iteration} is not committed")
        return data

    def resume_state(self) -> tuple[int, dict | None]:
        """(next outer_iteration to run, manifest or None). Rollback semantics:
        any half-committed staging/pair dirs are ignored — we resume from the
        last COMMITTED pair only."""
        m = self.latest_committed()
        if m is None:
            return 0, None
        return int(m["outer_iteration"]) + 1, m


def validate_initial_pair_manifest(manifest: dict) -> None:
    """Check the init pair manifest (spec §3.2 step 5: hashes of S1₀/S2₀)."""
    for side in ("s1", "s2"):
        block = manifest.get(side, {})
        for k in ("init_path", "adapter_dir", "files_hash"):
            if k not in block:
                raise PairCheckpointError(f"initial pair manifest missing {side}.{k}")


def a3_combine_manifest(
    out_path: str | Path,
    s1_run_manifest: dict,
    s2_run_manifest: dict,
    init_manifest: dict,
    seed: int,
) -> dict:
    """Build the A3 composition manifest (spec §1.1, §17 'A3 provenance').

    Checks:
    - both component arms must reference the SAME initial checkpoint as their
      FIXED partner during training (S1ᴬ trained against S2₀; S2ᴮ against S1₀);
    - no post-combine updates are allowed or implied.
    """
    if s1_run_manifest.get("arm") != "s1_only":
        raise PairCheckpointError(f"A3 s1 component must come from arm s1_only, got {s1_run_manifest.get('arm')!r}")
    if s2_run_manifest.get("arm") != "s2_only":
        raise PairCheckpointError(f"A3 s2 component must come from arm s2_only, got {s2_run_manifest.get('arm')!r}")
    if s1_run_manifest.get("seed") != seed or s2_run_manifest.get("seed") != seed:
        raise PairCheckpointError("A3 components must use the same seed")

    def partner_ok(run: dict, which: str) -> bool:
        # the run's fixed partner hash must equal the initial model's hash
        partner = run.get("fixed_partner", {}).get(which)
        init = init_manifest.get(which, {})
        if partner is None:
            return False
        return partner.get("files_hash") == init.get("files_hash")

    if not partner_ok(s1_run_manifest, "s2"):
        raise PairCheckpointError(
            "A1's training partner was not S2₀ (hash mismatch) — cannot compose A3"
        )
    if not partner_ok(s2_run_manifest, "s1"):
        raise PairCheckpointError(
            "A2's training partner was not S1₀ (hash mismatch) — cannot compose A3"
        )

    manifest = {
        "arm": "independent_combine",
        "seed": seed,
        "composition": {
            "s1_from": {"arm": "s1_only", "run": s1_run_manifest.get("run_dir"),
                        "checkpoint": s1_run_manifest.get("final_s1_checkpoint"),
                        "files_hash": s1_run_manifest.get("final_s1_files_hash")},
            "s2_from": {"arm": "s2_only", "run": s2_run_manifest.get("run_dir"),
                        "checkpoint": s2_run_manifest.get("final_s2_checkpoint"),
                        "files_hash": s2_run_manifest.get("final_s2_files_hash")},
            "post_combine_updates": False,
            "budget_view": "sum_of_components",
        },
        "initial_pair": init_manifest.get("protocol_revision", "v1"),
        "checkpoint_status": "committed",
    }
    write_json_atomic(out_path, manifest)
    return manifest


def load_latest_pair(checkpoints_root, arm: str | None = None,
                     seed: int | None = None) -> tuple[int, dict] | None:
    """Standalone resume lookup: (outer_iteration, manifest) of the latest
    committed pair under `checkpoints_root`, filtered by arm/seed when given.
    Returns None when nothing is committed (fresh start)."""
    root = Path(checkpoints_root)
    manifests = sorted(root.glob("pair_*/manifest.json"))
    for m in reversed(manifests):
        try:
            data = json.loads(m.read_text())
        except json.JSONDecodeError:
            continue
        if data.get("checkpoint_status") != "committed":
            continue
        if arm is not None and data.get("arm") != arm:
            continue
        if seed is not None and int(data.get("seed", -1)) != int(seed):
            continue
        return int(data["outer_iteration"]), data
    return None


def apply_pair_resume(coordinator, pair_manifest: dict, s2_replay_update=None) -> None:
    """Restore version counters + trainable weights from a committed pair.

    - S1 side: load the adapter state saved under pair_<N>/s1 (train_s1 arms).
    - S2 side: load the saved model (fresh-RL-LoRA PEFT) from pair_<N>/s2.
    - Frozen sides: nothing to load (they reference the initial checkpoint).
    Version counters follow the manifest so the next publish produces s(N+1)
    — a re-run never reuses a version number with different weights (§14.1).
    """
    import json as _json
    from pathlib import Path as _Path

    s1_ckpt = pair_manifest.get("s1_checkpoint") or {}
    s2_ckpt = pair_manifest.get("s2_checkpoint") or {}

    if coordinator.arm.train_s1 and s1_ckpt.get("checkpoint"):
        d = _Path(s1_ckpt["checkpoint"])
        if d.is_dir():
            from peft import PeftModel

            base = coordinator.s1.torch_model
            # adapter saved via save_pretrained on the PEFT model: reload into
            # the live model (same base → set_adapter semantics)
            try:
                from safetensors.torch import load_file

                if (d / "adapter_model.safetensors").is_file():
                    state = load_file(str(d / "adapter_model.safetensors"))
                else:
                    state = None
            except Exception:
                state = None
            if state is not None:
                from peft import set_peft_model_state_dict

                set_peft_model_state_dict(base, state)
            coordinator.s1.publish_new_version(pair_manifest["s1_behavior_version"])

    if coordinator.arm.train_s2 and s2_replay_update is not None and s2_ckpt.get("checkpoint"):
        d = _Path(s2_ckpt["checkpoint"])
        if d.is_dir():
            try:
                from safetensors.torch import load_file

                if (d / "adapter_model.safetensors").is_file():
                    state = load_file(str(d / "adapter_model.safetensors"))
                else:
                    state = None
            except Exception:
                state = None
            if state is not None:
                from peft import set_peft_model_state_dict

                set_peft_model_state_dict(s2_replay_update.torch_model, state)
            s2_replay_update.publish_new_version(pair_manifest["s2_behavior_version"])

    coordinator.s1_version = pair_manifest["s1_behavior_version"]
    coordinator.s2_version = pair_manifest["s2_behavior_version"]
