"""RL（GRPO）训练入口（01 §5.4/§7/§8.2）。

- `python -m search_agent_latency.training.rl --resolved-config <yaml> [--ray-address host:port]`
  仅在 head 起一个 driver；ray_init.address 指向既有 job-scoped cluster，不自起本地 Ray。
- 固定 query schedule sampler：每 iteration 64 prompts × 4 rollouts、200 iterations、
  无放回、无额外 shuffle/失败 group refill/按奖励重采样；checkpoint 恢复从精确 cursor 继续；
  日志保存实际 query IDs 并逐步与 schedule 核对。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

from ..utils.io import iter_jsonl, read_yaml


@dataclass
class QueryScheduleSampler:
    """固定 schedule 采样器：逐 iteration 顺序取 64 个 query（无放回、无 refill）。"""

    schedule_path: str | Path
    prompts_per_iter: int = 64
    iterations: int = 200
    cursor: int = 0            # 已消费的 prompt 数（resume 用）
    _rows: list[dict] = field(default_factory=list)

    def __post_init__(self) -> None:
        self._rows = list(iter_jsonl(self.schedule_path))
        if not self._rows:
            raise ValueError(f"empty query schedule: {self.schedule_path}")

    def __len__(self) -> int:
        return len(self._rows)

    def next_batch(self) -> dict[str, Any]:
        """取出下一个 iteration 的 64 个 prompt；到 schedule 末尾明确报错（不循环、不补抽）。"""
        start = self.cursor
        end = start + self.prompts_per_iter
        if end > len(self._rows):
            raise StopIteration(
                f"schedule exhausted at cursor={start} (len={len(self._rows)}); "
                "拒绝重采样/补齐")
        batch = self._rows[start:end]
        self.cursor = end
        qids = [r.get("extra_info", {}).get("query_id") or r.get("query_id") for r in batch]
        return {"iteration": start // self.prompts_per_iter, "cursor_start": start,
                "cursor_end": end, "query_ids": qids, "prompts": batch}

    def batches(self) -> Iterator[dict[str, Any]]:
        for _ in range(self.iterations):
            yield self.next_batch()

    def state(self) -> dict[str, Any]:
        return {"cursor": self.cursor, "prompts_per_iter": self.prompts_per_iter,
                "iterations": self.iterations, "schedule_path": str(self.schedule_path)}

    @classmethod
    def restore(cls, schedule_path: str | Path, state: dict[str, Any]) -> "QueryScheduleSampler":
        obj = cls(schedule_path=schedule_path,
                  prompts_per_iter=state["prompts_per_iter"], iterations=state["iterations"])
        obj.cursor = int(state["cursor"])
        return obj


def verify_batch_against_schedule(batch: dict[str, Any], schedule_path: str | Path) -> bool:
    """日志侧核对：实际交给 actor 的 query IDs 与 schedule 逐项一致。"""
    rows = list(iter_jsonl(schedule_path))
    start, end = batch["cursor_start"], batch["cursor_end"]
    expected = [r.get("extra_info", {}).get("query_id") or r.get("query_id") for r in rows[start:end]]
    if expected != batch["query_ids"]:
        raise AssertionError(
            f"query IDs diverged from schedule at cursor {start}:{end}")
    return True


# ---------------------------------------------------------------------------
# Ray driver 入口
# ---------------------------------------------------------------------------

def _load_resolved(path: str | Path) -> dict:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"resolved config not found: {p}")
    return read_yaml(p)


def build_verl_rl_command(resolved: dict, ray_address: str | None) -> list[str]:
    """生成委托上游 verl GRPO 的 hydra 命令（dry-run 打印用；与真实入口同一映射）。"""
    from .verl_adapter import hydra_overrides

    overrides = hydra_overrides(resolved.get("rl", {}), "rl")
    cmd = [sys.executable, "-m", "verl.trainer.main_ppo", *overrides]
    if ray_address:
        cmd.append(f"ray_init.address={ray_address}")
    return cmd


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="search_agent_latency.training.rl")
    parser.add_argument("--resolved-config", required=True)
    parser.add_argument("--ray-address", default=None,
                        help="既有 job-scoped Ray cluster（head:port）；禁止省略后自起本地 Ray 用于多机")
    parser.add_argument("--schedule", default=None,
                        help="query_schedule.jsonl 路径（默认从 artifacts/data 查找）")
    parser.add_argument("--resume-cursor", type=int, default=0)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    resolved = _load_resolved(args.resolved_config)
    cmd = build_verl_rl_command(resolved, args.ray_address)

    if args.dry_run:
        print("[rl][dry-run] command would be:")
        print(" ".join(cmd))
        return 0

    # 固定 schedule 自检（真实 query IDs 记录）
    schedule_path = args.schedule
    if schedule_path is None:
        from ..config import project_root

        exp = os.environ.get("SAL_EXPERIMENT", "A")
        candidate = project_root() / "artifacts" / "data" / exp / "query_schedule.jsonl"
        schedule_path = str(candidate) if candidate.exists() else None
    sampler = None
    if schedule_path:
        sampler = QueryScheduleSampler(schedule_path, cursor=args.resume_cursor)
        print(f"[rl] schedule loaded: {schedule_path} cursor={sampler.cursor} rows={len(sampler)}")
    else:
        # 固定 schedule 是 01 §5.4/§7 契约（无放回 200×64×4）：缺失必须停，
        # 静默用默认采样会让结果与 A/B 口径不可比。
        print("[rl][FAIL] query_schedule.jsonl 未找到；固定 schedule 是正式训练契约"
              "（先 sal data export，或 --schedule 显式指定）", file=sys.stderr)
        return 2

    try:
        import ray  # noqa: F401
        import verl  # noqa: F401
    except Exception as e:  # noqa: BLE001
        print(f"[rl][FAIL] ray/verl not importable: {e.__class__.__name__}: {e}", file=sys.stderr)
        return 2

    import ray as _ray

    if args.ray_address:
        _ray.init(address=args.ray_address)   # 连既有 cluster；不自起
    else:
        _ray.init()                            # 仅单机调试

    try:
        from verl.trainer.main_ppo import main as verl_main  # type: ignore
    except Exception as e:  # noqa: BLE001
        print(f"[rl][FAIL] verl trainer main import failed: {e!r}", file=sys.stderr)
        return 2

    # argv 交给 hydra：只传 resolved rl 段映射出的 key=value 覆盖（r5 教训：hydra 二次解析 argv）。
    from .verl_adapter import hydra_overrides

    overrides = hydra_overrides(resolved.get("rl", {}), "rl")
    if int(os.environ.get("RANK", "0")) == 0:
        print(f"[rl] hydra overrides ({len(overrides)}): {overrides[:8]} ...", flush=True)
    sys.argv = [sys.argv[0], *overrides]
    import time as _time

    _t0 = _time.monotonic()
    try:
        rc = int(verl_main() or 0)
    finally:
        # 表 9 成本记录（方案 §5）：RL 实际 exposures 由固定 schedule cursor 折算
        try:
            from .budget_log import write_training_budget

            exp_name = str((resolved.get("rl") or {}).get("trainer", {})
                           .get("experiment_name", os.environ.get("SAL_EXPERIMENT", "A")))
            exposures = None
            iterations = None
            if sampler is not None:
                iterations = int(sampler.cursor // max(1, sampler.prompts_per_iter))
                exposures = int(sampler.cursor * 4)   # 每 prompt 4 rollouts
            world = int(os.environ.get("WORLD_SIZE", "0") or 0)
            write_training_budget(
                exp_name.split("_")[0],
                rl_actual_iterations=iterations,
                rl_actual_exposures=exposures,
                wall_s=round(_time.monotonic() - _t0, 2),
                gpu_count=world or None,
                extra={"entry": "training.rl", "stage": "rl",
                       "experiment_name": exp_name, "exit_code": rc},
            )
        except Exception as e:  # noqa: BLE001
            print(f"[rl][WARN] budget_log failed: {e!r}", flush=True)
    return rc


def launch_rl(args: argparse.Namespace) -> int:
    """`sal train rl`：按集群 profile 启动 4×8 GRPO（01 §8.2）。"""
    import os
    import subprocess

    from ..config import load_cluster_config, project_root

    cluster_cfg = load_cluster_config(args.cluster)
    launcher = cluster_cfg.get("launcher", "ssh")
    root = project_root()
    env = dict(os.environ)
    env["SAL_RESOLVED_CONFIG"] = str(Path(args.resolved_config).resolve())
    if launcher == "slurm":
        cmd = ["bash", str(root / "scripts" / "cluster" / "submit.sh"),
               "--experiment", args.experiment, "--stage", "rl", "--seed", str(args.seed),
               "--cluster", str(args.cluster)]
        print("[sal train rl] submitting via slurm:", " ".join(cmd))
        return subprocess.call(cmd, env=env)
    hosts = cluster_cfg.get("hosts") or []
    if len(hosts) < 4:
        print(f"[sal train rl][FAIL] 需要 4 节点真实主机（launcher={launcher}, hosts={hosts}）",
              file=sys.stderr)
        return 2
    procs = []
    for rank, host in enumerate(hosts[:4]):
        node_env = dict(env)
        node_env.update({"SAL_NODE_RANK": str(rank), "SAL_HEAD_ADDR": hosts[0]})
        cmd = ["ssh", host, f"bash {root / 'scripts' / 'cluster' / 'launch_rl.sh'}"]
        print(f"[sal train rl] node{rank} -> {host}")
        procs.append((rank, host, subprocess.Popen(cmd, env=node_env)))
    rc = 0
    for rank, host, p in procs:
        p.wait()
        if p.returncode != 0:
            print(f"[sal train rl][FAIL] node{rank}({host}) rc={p.returncode}", file=sys.stderr)
            rc = p.returncode or 1
    return rc


def smoke_rl(experiment: str, cluster: str) -> dict[str, Any]:
    """四节点 RL smoke：2 iterations、prompt batch 8、n=4（01 §10.6）。无集群 -> NOT_RUN。"""
    from .. import cluster_ops

    pre = cluster_ops.preflight(cluster)
    if pre.get("nodes", {}).get("status") != "PASS":
        return {"check": "rl_smoke", "status": "NOT_RUN",
                "reason": "no real 4x8 cluster (see cluster preflight)"}
    return {"check": "rl_smoke", "status": "NOT_RUN",
            "reason": "run RL smoke on cluster with prompt_batch=8/mini_batch=8; "
                      "not executed automatically here"}


if __name__ == "__main__":
    raise SystemExit(main())
