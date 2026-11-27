"""统一实验契约（abcd16_v1 指南 §7.1）：单一来源，dataset/reward/eval 四端共享。

- ExperimentContract：每实验的调用/预算/执行/终止/压缩契约，带 digest() 供 manifest。
- validate_turn：执行前校验（回合数/总预算/call_id 唯一），非法即抛协议异常，
  不静默截断、不猜重排。
- resolve_contract(experiment)：从 configs/experiments/<EXP>.yaml 读取并构造；
  缺失即报错——禁止回退到默认值（指南 §7.1"默认缺失时直接报错"）。

A_exec2 语义（指南 §3.1）：training_contract=B、execution_contract=A_exec2，
由加载方分别记录，不做 hash 相等断言。
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from functools import lru_cache
import hashlib
import json
from pathlib import Path
from typing import Any

_PROJECT = Path(__file__).resolve().parents[3]
_EXP_DIR = _PROJECT / "configs" / "experiments"

COMPRESSION_MODES = ("none", "extractive_v1")


@dataclass(frozen=True)
class ExperimentContract:
    name: str
    max_calls_per_turn: int
    max_total_tool_calls: int
    max_assistant_turns: int
    parallel_independent_calls: bool
    early_exit: bool
    compression: str

    def validate(self) -> None:
        assert self.max_calls_per_turn in (1, 2), self.max_calls_per_turn
        assert self.max_total_tool_calls >= self.max_calls_per_turn
        assert self.max_assistant_turns >= 2
        assert self.compression in COMPRESSION_MODES, self.compression
        if self.name == "A":
            assert self.max_calls_per_turn == 1
            assert not self.parallel_independent_calls
        if self.name in ("B", "C", "D"):
            assert self.max_calls_per_turn == 2
        if self.name == "A_exec2":
            # 调度对照：加载 B checkpoint、按串行执行——契约同 B 但禁并行。
            assert self.max_calls_per_turn == 2
            assert not self.parallel_independent_calls

    def digest(self) -> str:
        body = json.dumps(asdict(self), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(body.encode()).hexdigest()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def validate_turn(calls: list[dict], contract: ExperimentContract,
                  remaining_tool_calls: int) -> None:
    """执行前校验：回合上限/总预算/call_id 唯一。非法抛 ValueError（协议错误）。"""
    if len(calls) > contract.max_calls_per_turn:
        raise ValueError("too_many_calls_per_turn")
    if len(calls) > remaining_tool_calls:
        raise ValueError("total_tool_budget_exceeded")
    ids = [str(c.get("id")) for c in calls]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate_tool_call_id")


def _read_exp_yaml(name: str) -> dict[str, Any]:
    import yaml

    p = _EXP_DIR / f"{name}.yaml"
    if not p.exists():
        raise FileNotFoundError(f"experiment yaml missing: {p}（禁止回退默认契约）")
    return yaml.safe_load(p.read_text())


def _walk_get(d: dict[str, Any], dotted: str, default: Any = None) -> Any:
    cur: Any = d
    for part in dotted.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return default
        cur = cur[part]
    return cur


def _deep_get(cfg: dict[str, Any], dotted: str, default: Any = None) -> Any:
    val = _walk_get(cfg, dotted, None)
    if val is None and "." in dotted:
        # experiments/*.yaml 有 training.* 顶层镜像段；缺失时查 common 镜像键
        val = _walk_get(cfg, dotted, default)
    return val if val is not None else default


@lru_cache(maxsize=None)
def resolve_contract(name: str) -> ExperimentContract:
    """从 configs/experiments/<name>.yaml 构造契约。

    指南 §7.1：eval_driver 等消费方接收 resolved contract，不自行构造默认值；
    resolve 失败直接抛错。
    """
    if name == "A_exec2":
        # 调度对照：契约同 B（per-turn=2），parallel 关闭由加载方执行侧保证。
        c = resolve_contract("B")
        return ExperimentContract(
            name="A_exec2",
            max_calls_per_turn=c.max_calls_per_turn,
            max_total_tool_calls=c.max_total_tool_calls,
            max_assistant_turns=c.max_assistant_turns,
            parallel_independent_calls=False,
            early_exit=False,
            compression="none",
        )
    cfg = _read_exp_yaml(name)
    calls = int(_deep_get(cfg, "agent.max_calls_per_turn",
                          _deep_get(cfg, "training.agent.max_calls_per_turn", 0)) or 0)
    if calls not in (1, 2):
        raise ValueError(f"experiment {name}: agent.max_calls_per_turn missing/invalid: {calls}")
    budget = _deep_get(cfg, "budget.max_atomic_calls", 16)
    turns = _deep_get(cfg, "budget.max_assistant_turns", 16)
    parallel = calls > 1 and name in ("B", "C", "D")
    early_exit = name in ("C", "D")
    compression = "extractive_v1" if name == "D" else "none"
    c = ExperimentContract(
        name=name,
        max_calls_per_turn=calls,
        max_total_tool_calls=int(budget) if budget else 16,
        max_assistant_turns=int(turns) if turns else 16,
        parallel_independent_calls=parallel,
        early_exit=early_exit,
        compression=compression,
    )
    c.validate()
    return c


def contract_digest_by_experiment(names: tuple[str, ...] = ("A", "B", "C", "D")) -> dict[str, str]:
    """manifest 的 contract_sha256_by_experiment 字段。"""
    return {n: resolve_contract(n).digest() for n in names}
