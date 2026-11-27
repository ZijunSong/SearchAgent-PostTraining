"""工程配置系统：common.yaml + experiments/*.yaml 分层合并 + CLI 点路径覆盖。

本工程配置不是 verl 原生配置；training/verl_adapter.py 负责把 ResolvedConfig 映射到锁定 verl 字段。
"""
from __future__ import annotations

import copy
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .utils.hashing import sha256_json
from .utils.io import read_yaml, write_yaml


def _ensure_ssl_defaults() -> None:
    """企业环境常见：Python 默认 CA 路径为空导致 https 校验失败（curl 正常）。

    未显式设置 SSL_CERT_FILE 时指向系统 CA bundle；不绕过校验、不关闭验证。
    """
    import os

    ca = "/etc/ssl/certs/ca-certificates.crt"
    if not os.environ.get("SSL_CERT_FILE") and os.path.exists(ca):
        os.environ["SSL_CERT_FILE"] = ca


_ensure_ssl_defaults()

# 00 §6.2 预算常量（与 configs/common.yaml 的 budget 段一致；代码侧再断言一次，防配置漂移）
BUDGET_CONTRACT = {
    "max_atomic_calls": 12,
    "max_assistant_turns": 13,
    "max_new_tokens_per_turn": 512,
    "max_generated_tokens_per_episode": 4096,
    "max_context_tokens": 16384,
    "max_prompt_tokens": 2048,
    "max_rollout_tokens": 14336,
    "final_reserve_tokens": 512,
    "tool_timeout_s": 10.0,
    "episode_deadline_s": 180.0,
}

EXPERIMENT_NAMES = ("A", "B", "C", "D")

# 允许组间不同的键（05 §2.1）；audit experiment-matrix 以此为准
ALLOWED_EXPERIMENT_DIFFS = {
    "experiment",
    "agent.max_calls_per_turn",
    "agent.executor",
    "agent.observation_mode",
    "sft.data_view",
    "rl.data_view",
    "runtime",
    "compression",
    "system_instruction",  # 对应工具数量限制的简短 system 文本
}


def project_root() -> Path:
    """工程根目录：环境变量 SAL_ROOT 优先，否则按包位置推断。"""
    env = os.environ.get("SAL_ROOT")
    if env:
        return Path(env).resolve()
    here = Path(__file__).resolve()
    # src/search_agent_latency/config.py -> 工程根
    return here.parents[2]


def artifacts_root(cfg: dict | None = None) -> Path:
    root = project_root()
    if cfg is None:
        cfg = load_common()
    return (root / cfg["paths"]["artifacts"]).resolve()


def deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in override.items():
        if k in out and isinstance(out[k], dict) and isinstance(v, dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def set_dotted(d: dict, key: str, value: Any) -> None:
    parts = key.split(".")
    cur = d
    for p in parts[:-1]:
        cur = cur.setdefault(p, {})
        if not isinstance(cur, dict):
            raise ValueError(f"cannot set {key}: {p} is not a mapping")
    cur[parts[-1]] = value


def get_dotted(d: dict, key: str, default: Any = None) -> Any:
    cur: Any = d
    for p in key.split("."):
        if not isinstance(cur, dict) or p not in cur:
            return default
        cur = cur[p]
    return cur


def parse_overrides(pairs: list[str]) -> dict:
    """解析 ['a.b=c', ...]；值用 YAML 标量解析（数字/布尔/字符串）。"""
    out: dict = {}
    for pair in pairs:
        if "=" not in pair:
            raise ValueError(f"override must be key=value, got {pair!r}")
        key, raw = pair.split("=", 1)
        value = read_yaml_str(raw)
        set_dotted(out, key.strip(), value)
    return out


def read_yaml_str(raw: str) -> Any:
    import yaml

    return yaml.safe_load(raw)


def load_common() -> dict:
    path = project_root() / "configs" / "common.yaml"
    if not path.exists():
        raise FileNotFoundError(f"configs/common.yaml not found at {path}")
    return read_yaml(path)


def load_experiment_yaml(name: str) -> dict:
    path = project_root() / "configs" / "experiments" / f"{name}.yaml"
    if not path.exists():
        raise FileNotFoundError(f"experiment config not found: {path}")
    return read_yaml(path)


@dataclass
class ResolvedConfig:
    """分层合并后的完整配置；.data 为可序列化 dict，另有 hash/导出能力。"""

    experiment: str
    data: dict = field(default_factory=dict)
    sources: list[str] = field(default_factory=list)

    def get(self, key: str, default: Any = None) -> Any:
        return get_dotted(self.data, key, default)

    @property
    def hash(self) -> str:
        return sha256_json(self.data)

    def to_yaml(self) -> str:
        import yaml

        return yaml.safe_dump(self.data, allow_unicode=True, sort_keys=False)

    def write(self, path: str | Path) -> None:
        write_yaml(path, self.data)

    # ---- 常用段的类型化访问 ----
    @property
    def budget(self) -> dict:
        return self.data["budget"]

    @property
    def agent(self) -> dict:
        return self.data["agent"]

    @property
    def assets(self) -> dict:
        return self.data["assets"]

    def assert_budget_contract(self) -> None:
        for k, v in BUDGET_CONTRACT.items():
            actual = self.data["budget"].get(k)
            if actual != v:
                raise AssertionError(f"budget.{k} drifted from contract: {actual} != {v}")


def resolve_experiment(name: str, overrides: list[str] | dict | None = None) -> ResolvedConfig:
    if name not in EXPERIMENT_NAMES:
        raise ValueError(f"unknown experiment {name!r}; expected one of {EXPERIMENT_NAMES}")
    common = load_common()
    exp = load_experiment_yaml(name)
    merged = deep_merge(common, exp)
    merged["experiment"] = name
    sources = ["configs/common.yaml", f"configs/experiments/{name}.yaml"]
    if overrides:
        ov = parse_overrides(overrides) if isinstance(overrides, list) else overrides
        merged = deep_merge(merged, ov)
        sources.append(f"cli_overrides:{sha256_json(ov)[:8]}")
    cfg = ResolvedConfig(experiment=name, data=merged, sources=sources)
    cfg.assert_budget_contract()
    return cfg


def load_cluster_config(path: str | Path) -> dict:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"cluster config not found: {p}")
    return read_yaml(p)


def config_diff(base: dict, other: dict, prefix: str = "") -> dict[str, tuple[Any, Any]]:
    """返回 {dotted_key: (base_value, other_value)} 的差异（含单侧存在）。"""
    diffs: dict[str, tuple[Any, Any]] = {}
    keys = set(base) | set(other)
    for k in sorted(keys):
        dotted = f"{prefix}{k}"
        bv, ov = base.get(k, _MISSING), other.get(k, _MISSING)
        if isinstance(bv, dict) and isinstance(ov, dict):
            diffs.update(config_diff(bv, ov, prefix=f"{dotted}."))
        elif bv != ov:
            diffs[dotted] = (None if bv is _MISSING else bv, None if ov is _MISSING else ov)
    return diffs


class _Missing:
    def __repr__(self) -> str:  # pragma: no cover
        return "<MISSING>"


_MISSING = _Missing()
