"""prepare_init.py — build the shared initial pair S1₀ + S2₀ (spec §3, §19 step 3).

Steps (§3.2):
1. locate the SearchJev adapter + its exact base revision + label_space +
   calibration files (manifests record hashes);
2. merge the existing SearchJev LoRA into the base -> full S1₀ weights;
3. attach a NEW, initially output-preserving RL LoRA (train only this adapter);
4. S2₀ = fixed Qwen3.5 checkpoint + a fresh RL LoRA under the same rule;
5. verify adapter identity over 32 fixed inputs; save start-point hashes.

No automatic S2 protocol SFT (spec §3.4: only a separate, recorded, common
warm-up step — never arm-specific).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from common.config import ConfigError, load_config  # noqa: E402
from common.hashing import hash_dir, sha256_file  # noqa: E402
from common.io_utils import write_json_atomic  # noqa: E402


def _require_real_env() -> None:
    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401
        import peft  # noqa: F401
    except ImportError as e:
        raise RuntimeError(
            f"prepare_init requires torch/transformers/peft (got {e}). On a CPU-only "
            "machine this step is honestly NOT_RUN — do not fake init checkpoints."
        ) from e


def build_s1_init(cfg: dict, out_dir: Path) -> dict:
    """Merge SearchJev LoRA -> S1₀ -> attach fresh RL LoRA -> verify identity.

    When `s1_merge_only` is set (A0 frozen path), the merged weights ARE S1₀:
    no fresh RL LoRA is attached and `merged_dir` is the init checkpoint.
    """
    _require_real_env()
    import torch

    from policies.loaders import load_text_policy, save_adapter, verify_adapter_identity

    s1_cfg = cfg["models"]["s1"]
    base_dir = Path(s1_cfg["init_path"])
    if not base_dir.is_dir():
        raise FileNotFoundError(f"S1 init path missing: {base_dir}")
    merge_only = bool(s1_cfg.get("s1_merge_only", False))
    merged_dir = out_dir / "s1_0_merged"
    lora_dir = out_dir / "s1_0"
    if merge_only and merged_dir.resolve() == lora_dir.resolve():
        raise ConfigError("merge_only requires distinct merged_dir/lora_dir")

    # 1-2. load base + merge the existing SearchJev adapter (already merged in
    # the shipped checkpoint when adapter files are absent)
    model, tok, rep = load_text_policy(base_dir, role="s1", purpose="training",
                                       attach_fresh_lora=False)
    merged_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(merged_dir))
    tok.save_pretrained(str(merged_dir))

    # carry the released calibration/label_space files next to S1₀
    import shutil

    for fname in ("calibration.json", "label_space.json"):
        src = base_dir / fname
        if src.is_file():
            shutil.copy(src, merged_dir / fname)

    if merge_only:
        # A0 frozen: S1₀ = the merged weights themselves (no fresh RL LoRA)
        label_spaces_path = merged_dir / "label_space.json"
        t_cal = 1.0
        calib = merged_dir / "calibration.json"
        if calib.is_file():
            from policies.s1_searchjev import load_calibration_t_cal
            t_cal = load_calibration_t_cal(calib)
        from policies.loaders import build_s1_label_spaces

        label_spaces = build_s1_label_spaces(merged_dir, t_cal=t_cal)
        (merged_dir / "label_space_project.json").write_text(json.dumps(label_spaces, indent=2))
        manifest = {
            "role": "s1",
            "mode": "merge_only_frozen",
            "init_path": str(base_dir),
            "merged_dir": str(merged_dir),
            "merged_files_hash": hash_dir(merged_dir),
            "label_spaces": label_spaces,
            "t_cal": t_cal,
            "loader_report": rep.to_dict(),
            "note": "A0 frozen: no fresh RL LoRA attached; merged SearchJev weights are S1₀",
        }
        write_json_atomic(out_dir / "s1_0_manifest.json", manifest)
        return manifest

    # 3. fresh RL LoRA on S1₀ (training arms)
    model, tok, rep2 = load_text_policy(merged_dir, role="s1", purpose="training",
                                        attach_fresh_lora=True,
                                        lora_cfg=s1_cfg)
    # 5. identity verification over 32 fixed inputs
    identity = verify_adapter_identity(model, tok, n_inputs=32)
    if not identity["ok"]:
        raise RuntimeError(
            f"fresh RL LoRA is not output-preserving at init: {identity}"
        )
    save_info = save_adapter(model, lora_dir)

    # label spaces verified against the ACTUAL tokenizer (§3.1/§8.1)
    from policies.loaders import build_s1_label_spaces

    label_spaces = build_s1_label_spaces(merged_dir, t_cal=1.0)
    (lora_dir / "label_space.json").write_text(json.dumps(label_spaces, indent=2))

    manifest = {
        "role": "s1",
        "mode": "merge_plus_fresh_lora",
        "init_path": str(base_dir),
        "merged_dir": str(merged_dir),
        "adapter_dir": str(lora_dir),
        "files_hash": hash_dir(lora_dir),
        "merged_files_hash": hash_dir(merged_dir),
        "adapter_identity_check": identity,
        "label_spaces": label_spaces,
        "loader_report": rep2.to_dict(),
        "save_info": save_info,
    }
    write_json_atomic(out_dir / "s1_0_manifest.json", manifest)
    return manifest


def build_s2_init(cfg: dict, out_dir: Path) -> dict:
    """S2₀ = fixed Qwen3.5 checkpoint + fresh RL LoRA + identity verification."""
    _require_real_env()
    import torch  # noqa: F401

    from policies.loaders import load_text_policy, save_adapter, verify_adapter_identity

    s2_cfg = cfg["models"]["s2"]
    base_dir = Path(s2_cfg["init_path"])
    if not base_dir.is_dir():
        raise FileNotFoundError(f"S2 init path missing: {base_dir}")
    lora_dir = out_dir / "s2_0"
    model, tok, rep = load_text_policy(base_dir, role="s2", purpose="training",
                                       attach_fresh_lora=True, lora_cfg=s2_cfg)
    identity = verify_adapter_identity(model, tok, n_inputs=32)
    if not identity["ok"]:
        raise RuntimeError(f"fresh RL LoRA is not output-preserving at init: {identity}")
    save_info = save_adapter(model, lora_dir)
    manifest = {
        "role": "s2",
        "init_path": str(base_dir),
        "adapter_dir": str(lora_dir),
        "files_hash": hash_dir(lora_dir),
        "adapter_identity_check": identity,
        "loader_report": rep.to_dict(),
        "save_info": save_info,
        "thinking": bool(s2_cfg.get("thinking", True)),
    }
    write_json_atomic(out_dir / "s2_0_manifest.json", manifest)
    return manifest


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/base.yaml")
    ap.add_argument("--arm", default=None)
    ap.add_argument("--out-dir", default="checkpoints/init")
    ap.add_argument("--searchjev-adapter", default=None,
                    help="HF snapshot dir of SearchJev/SearchJev-0.8B (adapter/ + "
                         "label_space.json + calibration.json); merges it into S1₀ first")
    ap.add_argument("--s1-base", default=None,
                    help="S1 base checkpoint dir (defaults to the adapter's recorded base)")
    ap.add_argument("--skip-s2", action="store_true",
                    help="only build S1₀ (A0 uses the frozen S2₀ checkpoint directly)")
    ap.add_argument("overrides", nargs="*", default=[])
    args = ap.parse_args()

    cfg = load_config(args.config, arm=args.arm, overrides=args.overrides)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.searchjev_adapter:
        # §3.2 step 1-2: merge the released SearchJev LoRA -> S1₀, then point
        # the s1 config at the merged dir for the fresh-LoRA steps below.
        from policies.loaders import merge_searchjev_lora

        merged = out_dir / "s1_0"
        merge_manifest = merge_searchjev_lora(
            args.searchjev_adapter, base_model=args.s1_base, out_dir=merged)
        # carry the released calibration/label_space files next to S1₀
        import shutil

        src = Path(args.searchjev_adapter)
        for fname in ("calibration.json", "label_space.json"):
            if (src / fname).is_file():
                shutil.copy(src / fname, merged / fname)
        cfg["models"]["s1"]["init_path"] = str(merged)
        cfg["models"]["s1"]["tokenizer_path"] = str(merged)
        write_json_atomic(out_dir / "s1_0_merge_manifest.json", merge_manifest)
        print(f"S1₀ merged -> {merged}")

    try:
        s1_m = build_s1_init(cfg, out_dir)
        s2_m = None if args.skip_s2 else build_s2_init(cfg, out_dir)
    except RuntimeError as e:
        # honest NOT_RUN artifact (no fake init checkpoints on CPU-only machines)
        write_json_atomic(out_dir / "init_pair.json", {
            "status": "NOT_RUN",
            "reason": str(e),
            "protocol_revision": cfg["experiment"]["protocol_revision"],
        })
        print(f"prepare_init NOT_RUN: {e}")
        return 2

    pair = {
        "status": "OK",
        "protocol_revision": cfg["experiment"]["protocol_revision"],
        "s1": {"init_path": s1_m["merged_dir"],
               "adapter_dir": s1_m.get("adapter_dir"),
               "files_hash": s1_m.get("files_hash", s1_m.get("merged_files_hash")),
               "mode": s1_m.get("mode")},
        "identity_checks": {"s1": s1_m.get("adapter_identity_check")},
    }
    if s2_m is not None:
        pair["s2"] = {"init_path": s2_m["init_path"], "adapter_dir": s2_m["adapter_dir"],
                      "files_hash": s2_m["files_hash"]}
        pair["identity_checks"]["s2"] = s2_m["adapter_identity_check"]
    else:
        # --skip-s2 (A0/A1/A2 entries): S2₀ used directly without a fresh RL
        # LoRA. The manifest still records its hash — A1/A2 training validates
        # BOTH sides' provenance (§3.2 step 5 applies to the whole pair).
        s2_dir = Path(cfg["models"]["s2"]["init_path"])
        pair["s2"] = {"init_path": str(s2_dir),
                      "adapter_dir": None,
                      "files_hash": hash_dir(s2_dir),
                      "note": "frozen S2₀ (no fresh RL LoRA); hash recorded for pair validation"}
    write_json_atomic(out_dir / "init_pair.json", pair)
    print(f"init pair committed: {out_dir / 'init_pair.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
