"""doctor.py — environment & dependency check (spec §19 step 1, §18 M0).

Writes doctor.json. Every check reports an honest status: OK / MISSING /
NOT_RUN (never fabricated). GPU absence on this machine is a recorded fact,
not an error to hide.
"""

from __future__ import annotations

import argparse
import importlib
import json
import platform
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from common.config import describe, load_config  # noqa: E402
from common.io_utils import write_json_atomic  # noqa: E402

sys.path.insert(0, "/mnt/songzijun/SearchAgent-PostTraining/experiments/dual_search_joint")


def _try_import(name: str) -> tuple[bool, str | None]:
    try:
        m = importlib.import_module(name)
        return True, getattr(m, "__version__", "unknown")
    except Exception as e:  # ImportError and anything else (broken installs)
        return False, f"{type(e).__name__}: {e}"


def _probe_verl_checkout() -> dict:
    from training.verl_bridge import probe_verl

    rep = probe_verl()
    return rep.to_dict()


def check_gpu() -> dict:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10,
        )
        if out.returncode == 0 and out.stdout.strip():
            gpus = [l.strip() for l in out.stdout.strip().splitlines()]
            return {"status": "OK", "gpus": gpus}
        return {"status": "MISSING", "detail": f"nvidia-smi rc={out.returncode}"}
    except FileNotFoundError:
        return {"status": "MISSING", "detail": "nvidia-smi not found (no GPU on this machine)"}
    except Exception as e:
        return {"status": "ERROR", "detail": str(e)}


def check_models(cfg: dict) -> dict:
    """Check configured model dirs exist structurally (spec §18 M0: S1 weights
    must read out correct labels; actual readout needs torch on GPU machine)."""
    out = {}
    for role in ("s1", "s2"):
        p = Path(cfg["models"][role]["init_path"])
        if p.is_dir() and (p / "config.json").is_file():
            from policies.loaders import inspect_model_dir

            rep = inspect_model_dir(p, role)
            out[role] = {"status": "OK", "report": rep.to_dict()}
        else:
            out[role] = {
                "status": "MISSING",
                "detail": f"{p} not found or missing config.json (prepare_init must run)",
            }
    return out


def check_python_env() -> dict:
    deps = {}
    for name in ("numpy", "yaml", "torch", "transformers", "peft", "vllm",
                 "ray", "hydra", "omegaconf", "datasets", "pyarrow"):
        ok, ver = _try_import(name)
        deps[name] = {"available": ok, "version": ver}
    return {
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "deps": deps,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/base.yaml")
    ap.add_argument("--arm", default=None)
    ap.add_argument("overrides", nargs="*", default=[])
    args = ap.parse_args()

    cfg = load_config(args.config, arm=args.arm, overrides=args.overrides)
    doctor = {
        "protocol_revision": cfg["experiment"]["protocol_revision"],
        "config": {
            "summary": describe(cfg),
            "digest_sha": __import__("hashlib").blake2b(
                json.dumps(cfg, sort_keys=True, default=str).encode(), digest_size=8
            ).hexdigest(),
        },
        "python_env": check_python_env(),
        "gpu": check_gpu(),
        "verl_integration": _probe_verl_checkout(),
        "models": check_models(cfg),
        "honesty_note": "MISSING/NOT_RUN entries are facts, not failures to hide; "
                        "formal runs must show GPU=OK and the locked deps available",
    }
    # one-line readiness summary
    py = doctor["python_env"]["deps"]
    doctor["readiness"] = {
        "pure_logic": "OK" if py["numpy"]["available"] and py["yaml"]["available"] else "MISSING",
        "s1_training": "OK" if py["torch"]["available"] and py["transformers"]["available"]
                       and py["peft"]["available"] else "MISSING",
        "s2_rollout": "OK" if py["vllm"]["available"] and doctor["gpu"]["status"] == "OK" else "NOT_RUN",
        "verl_bridge": "OK" if doctor["verl_integration"].get("verl_available") else "NOT_RUN",
    }
    out_path = Path(cfg.get("reports_dir", "reports")) / "doctor.json"
    write_json_atomic(out_path, doctor)
    print(json.dumps(doctor["readiness"], indent=2))
    print(f"doctor.json -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
