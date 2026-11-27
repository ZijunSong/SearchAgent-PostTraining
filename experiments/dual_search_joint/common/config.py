"""Config loading for dual_search_joint.

Spec §11: these YAMLs are project-top-level configs; arm configs only switch
train_s1/train_s2 and composition source. We deliberately do NOT pull in Hydra
as a hard dependency here — the overlay language is a tiny subset:

    python -m scripts.train arm=joint experiment.seed=42 key.sub=42 key.sub=str

Precedence: base.yaml -> arm config (selected by `arm=` key) -> CLI dotlist
overrides. The fully merged result is emitted as resolved.yaml (spec §11
"输出完整 resolved.yaml").
"""

from __future__ import annotations

import copy
import dataclasses
import json
import os
from pathlib import Path
from typing import Any, Mapping, Sequence

import yaml

ARM_NAMES = ("frozen", "s1_only", "s2_only", "independent_combine", "joint")

VALID_ARMS = frozenset(ARM_NAMES)

# reward task_metric protocols — env.reward is the single source of truth
from env.reward import VALID_TASK_METRICS  # noqa: E402


class ConfigError(ValueError):
    """Raised for malformed config values; fail fast, never silently substitute."""


def _deep_merge(base: dict, override: Mapping[str, Any]) -> dict:
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, Mapping) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _parse_scalar(raw: str) -> Any:
    """Parse a dotlist scalar: int/float/bool/null when unambiguous, else str."""
    low = raw.lower()
    if low in ("null", "none", "~"):
        return None
    if low == "true":
        return True
    if low == "false":
        return False
    try:
        return int(raw)
    except ValueError:
        pass
    try:
        return float(raw)
    except ValueError:
        pass
    return raw


def parse_dotlist(items: Sequence[str]) -> dict:
    """Parse `a.b.c=value` CLI overrides into a nested dict."""
    out: dict[str, Any] = {}
    for item in items:
        if "=" not in item:
            raise ConfigError(f"override must look like key.path=value, got {item!r}")
        key, _, raw = item.partition("=")
        key = key.strip().strip('"')
        if not key:
            raise ConfigError(f"empty key in override {item!r}")
        node = out
        parts = key.split(".")
        for part in parts[:-1]:
            node = node.setdefault(part, {})
            if not isinstance(node, dict):
                raise ConfigError(f"conflicting override path at {key!r}")
        node[parts[-1]] = _parse_scalar(raw.strip().strip('"'))
    return out


def load_config(
    config_path: str | os.PathLike,
    arm: str | None = None,
    overrides: Sequence[str] = (),
) -> dict:
    """Load base.yaml, apply the arm group merge and CLI dotlist overrides.

    `arm=` may come either from the CLI `arm` argument or from an override
    (`arm=joint`), but not conflict between the two.
    """
    path = Path(config_path)
    if not path.is_file():
        raise ConfigError(f"config file not found: {path}")
    with open(path) as f:
        base = yaml.safe_load(f) or {}
    if not isinstance(base, dict):
        raise ConfigError(f"top-level config must be a mapping: {path}")

    cli = parse_dotlist(overrides)
    arm_cli = cli.pop("arm", None)
    if arm is not None and arm_cli is not None and str(arm_cli) != arm:
        raise ConfigError(f"conflicting arm: --arm {arm} vs override arm={arm_cli}")
    arm_name = str(arm if arm is not None else arm_cli or base.get("experiment", {}).get("arm", "joint"))
    if arm_name not in VALID_ARMS:
        raise ConfigError(f"unknown arm {arm_name!r}; expected one of {sorted(VALID_ARMS)}")

    arm_cfg_path = path.parent / "arm" / f"{arm_name}.yaml"
    if not arm_cfg_path.is_file():
        raise ConfigError(f"arm config not found: {arm_cfg_path}")
    with open(arm_cfg_path) as f:
        arm_cfg = yaml.safe_load(f) or {}

    merged = _deep_merge(base, arm_cfg)
    merged = _deep_merge(merged, cli)
    merged.setdefault("experiment", {})["arm"] = arm_name
    merged["resolved_arm_config"] = str(arm_cfg_path)
    merged["resolved_base_config"] = str(path)

    validate_config(merged)
    return merged


def validate_config(cfg: dict) -> None:
    """Fail-fast validation of protocol invariants (spec §5, §8, §11, §12)."""
    exp = cfg.get("experiment", {})
    arm = exp.get("arm")
    if arm not in VALID_ARMS:
        raise ConfigError(f"unknown arm {arm!r}")
    train = cfg.get("training", {})
    train_s1 = bool(train.get("train_s1"))
    train_s2 = bool(train.get("train_s2"))
    if arm == "frozen" and (train_s1 or train_s2):
        raise ConfigError("arm=frozen must set train_s1=false train_s2=false")
    if arm == "s1_only" and (not train_s1 or train_s2):
        raise ConfigError("arm=s1_only must set train_s1=true train_s2=false")
    if arm == "s2_only" and (train_s1 or not train_s2):
        raise ConfigError("arm=s2_only must set train_s1=false train_s2=true")
    if arm == "joint" and not (train_s1 and train_s2):
        raise ConfigError("arm=joint must set train_s1=true train_s2=true")
    if arm == "independent_combine":
        comp = cfg.get("composition", {})
        if bool(train_s1 or train_s2):
            raise ConfigError("arm=independent_combine must not train (spec §1.1)")
        if not comp.get("s1_from_arm") or not comp.get("s2_from_arm"):
            raise ConfigError("independent_combine requires composition.s1_from_arm/s2_from_arm")

    env = cfg.get("environment", {})
    if int(env.get("max_search_calls", 0)) <= 0:
        raise ConfigError("environment.max_search_calls must be > 0")
    if int(env.get("retrieval_top_k", 0)) <= 0:
        raise ConfigError("environment.retrieval_top_k must be > 0")
    if int(env.get("max_keep_docs", 0)) > int(env.get("retrieval_top_k", 0)):
        raise ConfigError("environment.max_keep_docs must be <= retrieval_top_k")
    if int(env.get("reserve_final_generated_tokens", 0)) <= 0:
        raise ConfigError("environment.reserve_final_generated_tokens must be > 0")
    if int(env.get("max_query_generated_tokens", 0)) <= 0:
        raise ConfigError("environment.max_query_generated_tokens must be > 0")

    tr = cfg.get("training", {})
    if int(tr.get("group_size", 0)) < 2:
        raise ConfigError("training.group_size must be >= 2 for a within-group std")
    if int(tr.get("optimizer_minibatch_episodes", 0)) <= 0:
        raise ConfigError("training.optimizer_minibatch_episodes must be > 0")
    if int(tr.get("questions_per_outer_iteration", 0)) <= 0:
        raise ConfigError("training.questions_per_outer_iteration must be > 0")
    if int(tr.get("s1_fixed_horizon", 0)) <= 0 or int(tr.get("s2_fixed_horizon", 0)) <= 0:
        raise ConfigError("s1_fixed_horizon/s2_fixed_horizon must be > 0")
    if arm == "independent_combine" and comp.get("require_same_seed", True) and comp.get("allow_post_combine_updates", True):
        raise ConfigError("independent_combine requires require_same_seed=true and allow_post_combine_updates=false")

    rew = cfg.get("reward", {})
    if rew.get("task_metric", "alias_max_token_f1") not in VALID_TASK_METRICS:
        # spec §8.3: v1.1 uses alias-max token F1; binary_em is the recorded
        # protocol v1.2 change (2026-11-07 A2 retrain). Anything else is invalid.
        raise ConfigError(
            f"reward.task_metric must be one of {VALID_TASK_METRICS}, "
            f"got {rew.get('task_metric')!r}"
        )


def resolved_config_path(cfg: dict, out_dir: str | os.PathLike) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    p = out / "resolved.yaml"
    with open(p, "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)
    return p


def config_digest(cfg: dict) -> str:
    payload = json.dumps(cfg, sort_keys=True, default=str)
    import hashlib

    return hashlib.blake2b(payload.encode("utf-8"), digest_size=16).hexdigest()


def describe(cfg: dict) -> str:
    """Human-readable summary used by --dry-run."""
    exp = cfg.get("experiment", {})
    train = cfg.get("training", {})
    comp = cfg.get("composition", {})
    lines = [
        f"arm={exp.get('arm')} seed={exp.get('seed')} protocol={exp.get('protocol_revision')}",
        f"budget_protocol={exp.get('budget_protocol')}",
        f"train_s1={train.get('train_s1')} train_s2={train.get('train_s2')}",
        f"Q={train.get('questions_per_outer_iteration')} G={train.get('group_size')} "
        f"outer_iterations={train.get('outer_iterations')} "
        f"minibatch_episodes={train.get('optimizer_minibatch_episodes')}",
        f"s1 init={cfg.get('models', {}).get('s1', {}).get('init_path')}",
        f"s2 init={cfg.get('models', {}).get('s2', {}).get('init_path')}",
    ]
    if exp.get("arm") == "independent_combine":
        lines.append(
            f"composition: s1_from={comp.get('s1_from_arm')} s2_from={comp.get('s2_from_arm')} "
            f"(no training; combine-only)"
        )
    return "\n".join(lines)


def dataclass_to_dict(obj: Any) -> Any:
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return {k: dataclass_to_dict(v) for k, v in dataclasses.asdict(obj).items()}
    if isinstance(obj, dict):
        return {k: dataclass_to_dict(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [dataclass_to_dict(v) for v in obj]
    return obj
