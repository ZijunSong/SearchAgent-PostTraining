"""checkpoint 导出/校验/恢复（01 §9）。

- export_checkpoint：复用 verl model merger 的实际 CLI/库（先探测 --help；不得手工拼 rank 分片）。
- verify_export：校验 safetensors index 分片齐全、config/tokenizer/template/processor 存在。
- resume_meta：核对 experiment/seed/lock 哈希/query schedule cursor；
  默认不自动捡同目录其他实验 checkpoint；--resume 显式；SFT→RL 只继承权重。
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..config import project_root
from ..utils.hashing import sha256_file
from ..utils.io import read_json, write_json


class CheckpointError(RuntimeError):
    pass


def find_verl_merger_cli() -> list[str] | None:
    """探测锁定 verl 的 model merger CLI（不同 commit 路径可能不同，以实际 --help 为准）。

    探测必须带 `merge` 子命令：锁定 commit（7e14b6be）的 argparse 有 required
    subparsers，仅 `--help` 能通过不代表 merge 参数形态可用。
    """
    candidates = [
        [sys.executable, "-m", "verl.model_merger"],
        [sys.executable, "-m", "verl.model_merger.merge"],
    ]
    for cmd in candidates:
        try:
            p = subprocess.run(cmd + ["merge", "--help"], capture_output=True, text=True, timeout=60)
            if p.returncode == 0:
                return cmd
        except Exception:  # noqa: BLE001
            continue
    return None


def export_checkpoint(experiment: str, stage: str, step: str | int, out_dir: str | Path | None = None) -> Path:
    """导出可评测的 HF 目录（FSDP 分片 -> merger -> 完整 checkpoint）。

    verl（commit 7e14b6be）实际保存目录是 `global_step_{step}`（无补零，见
    verl/utils/checkpoint/checkpoint_handler.py:95）；`step_*` 是旧测试命名，一并兼容。
    """
    if stage not in ("sft", "rl"):
        raise ValueError(f"stage must be sft|rl, got {stage!r}")
    root = project_root()
    ckpt_root = root / "artifacts" / "runs" / experiment / stage / "checkpoints"
    if step == "latest":
        candidates = [p for p in ckpt_root.glob("global_step_*") if p.is_dir()] if ckpt_root.exists() else []
        if not candidates:
            candidates = [p for p in ckpt_root.glob("step_*") if p.is_dir()] if ckpt_root.exists() else []
        if not candidates:
            raise CheckpointError(f"no checkpoint under {ckpt_root} (globbed global_step_* and step_*)")
        ckpt_dir = _latest_ckpt_dir(candidates)
    else:
        ckpt_dir = ckpt_root / f"global_step_{int(step)}"
        if not ckpt_dir.exists():
            ckpt_dir = ckpt_root / f"step_{int(step):06d}"
        if not ckpt_dir.exists():
            ckpt_dir = ckpt_root / f"step_{step}"
    if not ckpt_dir.exists():
        raise CheckpointError(f"checkpoint dir not found: {ckpt_dir}")

    out = Path(out_dir) if out_dir else ckpt_dir.parent / f"export_{ckpt_dir.name}"
    out.mkdir(parents=True, exist_ok=True)

    # 旧 trainer 布局在 global_step_N/actor/ 下放分片；本 commit 的 engine 路径直接放
    # global_step_N/（fsdp_config.json + model_world_size_*_rank_*.pt）。两级都探测。
    local_dir = ckpt_dir / "actor"
    if not (local_dir / "fsdp_config.json").exists():
        local_dir = ckpt_dir
    if not (local_dir / "fsdp_config.json").exists():
        raise CheckpointError(f"fsdp_config.json not found under {ckpt_dir} (nor its actor/ subdir)")

    merger = find_verl_merger_cli()
    if merger is None:
        raise CheckpointError(
            "verl model merger CLI not found (verl env not installed? run scripts/bootstrap.sh). "
            "拒绝手工拼接 rank 分片。")
    # 锁定 commit 的 merger CLI：`merge --backend fsdp --local_dir <ckpt> --target_dir <out>`
    # （--model-path/--target-dir 是不存在的参数，argparse rc=2）。
    cmd = merger + ["merge", "--backend", "fsdp",
                    "--local_dir", str(local_dir), "--target_dir", str(out)]
    print("[checkpoint] running:", " ".join(cmd))
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        raise CheckpointError(f"model merger failed rc={p.returncode}: {p.stderr[-2000:]}")
    write_json(out / "export_meta.json", {
        "experiment": experiment, "stage": stage, "step": str(step),
        "source_ckpt": str(ckpt_dir), "merger_local_dir": str(local_dir), "merger_cmd": cmd,
    })
    return out


def _latest_ckpt_dir(candidates: list[Path]) -> Path:
    """按 step 数字取最大（global_step_9 排在 global_step_10 之前的字符串序陷阱）。"""
    def _key(p: Path) -> int:
        digits = "".join(c for c in p.name if c.isdigit())
        return int(digits) if digits else -1

    return sorted(candidates, key=_key)[-1]


def verify_export(out_dir: str | Path) -> dict[str, Any]:
    """校验导出目录：分片 index 齐全、config/tokenizer/template/processor 存在、非 LFS 指针。"""
    out = Path(out_dir)
    problems: list[str] = []
    required = ["config.json", "tokenizer_config.json"]
    optional_required_if_present = ["chat_template.jinja", "preprocessor_config.json",
                                    "model.safetensors.index.json"]
    for name in required:
        if not (out / name).exists():
            problems.append(f"missing:{name}")
    index = out / "model.safetensors.index.json"
    shard_files = sorted(out.glob("*.safetensors"))
    if not shard_files:
        problems.append("missing:safetensors_shards")
    if index.exists():
        idx = read_json(index)
        want = sorted(set(idx.get("weight_map", {}).values()))
        have = {p.name for p in shard_files}
        for shard in want:
            if shard not in have:
                problems.append(f"missing_shard:{shard}")
    else:
        problems.append("missing:model.safetensors.index.json")
    for p in shard_files:
        head = p.open("rb").read(64)
        if head.startswith(b"version https://git-lfs"):
            problems.append(f"lfs_pointer:{p.name}")
    for name in optional_required_if_present:
        if name == "model.safetensors.index.json":
            continue
        if (out / name).exists() is False and name == "chat_template.jinja":
            problems.append("missing:chat_template.jinja")   # Qwen3.8 必须有模板
    status = "PASS" if not problems else "FAIL"
    return {"status": status, "out_dir": str(out), "shards": len(shard_files),
            "problems": problems}


@dataclass
class ResumeMeta:
    experiment: str
    seed: int
    stage: str
    lock_hashes: dict[str, str] = field(default_factory=dict)
    query_schedule_cursor: int = 0
    optimizer_step: int = 0
    checkpoint_dir: str = ""
    rng_state_saved: bool = False


def write_resume_meta(meta: ResumeMeta, ckpt_dir: str | Path) -> Path:
    path = Path(ckpt_dir) / "resume_meta.json"
    write_json(path, {
        "experiment": meta.experiment, "seed": meta.seed, "stage": meta.stage,
        "lock_hashes": meta.lock_hashes,
        "query_schedule_cursor": meta.query_schedule_cursor,
        "optimizer_step": meta.optimizer_step,
        "checkpoint_dir": meta.checkpoint_dir,
        "rng_state_saved": meta.rng_state_saved,
    })
    return path


def check_resume_meta(ckpt_dir: str | Path, *, experiment: str, seed: int,
                      stage: str, lock_hashes: dict[str, str] | None = None) -> ResumeMeta:
    """恢复前核对；默认不自动捡同目录其他实验 checkpoint。"""
    path = Path(ckpt_dir) / "resume_meta.json"
    if not path.exists():
        raise CheckpointError(f"resume_meta.json missing in {ckpt_dir}; refuse silent resume")
    row = read_json(path)
    problems = []
    if row.get("experiment") != experiment:
        problems.append(f"experiment {row.get('experiment')!r} != {experiment!r}")
    if int(row.get("seed", -1)) != int(seed):
        problems.append(f"seed {row.get('seed')!r} != {seed}")
    if row.get("stage") != stage:
        problems.append(f"stage {row.get('stage')!r} != {stage!r}")
    for k, v in (lock_hashes or {}).items():
        if row.get("lock_hashes", {}).get(k) != v:
            problems.append(f"lock hash mismatch: {k}")
    if problems:
        raise CheckpointError("resume meta mismatch:\n" + "\n".join(problems))
    return ResumeMeta(
        experiment=row["experiment"], seed=int(row["seed"]), stage=row["stage"],
        lock_hashes=row.get("lock_hashes", {}),
        query_schedule_cursor=int(row.get("query_schedule_cursor", 0)),
        optimizer_step=int(row.get("optimizer_step", 0)),
        checkpoint_dir=row.get("checkpoint_dir", str(ckpt_dir)),
        rng_state_saved=bool(row.get("rng_state_saved", False)),
    )


def inheritance_weights_only(from_stage_ckpt: str | Path, to_stage: str) -> dict[str, Any]:
    """SFT->RL 只继承权重并初始化 RL optimizer（不复用 SFT optimizer 状态）。"""
    src = Path(from_stage_ckpt)
    if not (src / "config.json").exists():
        raise CheckpointError(f"source is not an exported HF checkpoint: {src}")
    return {"weights_from": str(src), "target_stage": to_stage,
            "optimizer": "fresh", "scheduler": "fresh",
            "note": "跨阶段只继承权重；optimizer/RNG/scheduler 重新初始化"}


def list_checkpoints(ckpt_root: str | Path) -> list[Path]:
    """按 step 升序列出 checkpoint 目录（verl 命名 global_step_*，兼容旧 step_*）。"""
    root = Path(ckpt_root)
    if not root.exists():
        return []
    items = [p for p in root.glob("global_step_*") if p.is_dir()]
    items += [p for p in root.glob("step_*") if p.is_dir()]

    def _key(p: Path) -> int:
        digits = "".join(c for c in p.name if c.isdigit())
        return int(digits) if digits else -1

    return sorted(items, key=_key)


def select_retained_checkpoints(ckpt_root: str | Path, keep_last: int = 2) -> dict[str, Any]:
    """01 §9 保留策略：最后两个可恢复 checkpoint + 被选中 best。

    best 判据：checkpoint 目录内 metrics.json 的 selection_metric（默认 dev_quality 关键指标，
    取最大）；无 metrics.json 时不判 best（如实记 not_available），不静默拿最后一名充数。
    """
    cks = list_checkpoints(ckpt_root)
    retained = [str(p) for p in cks[-keep_last:]] if cks else []
    best: str | None = None
    best_metric: float | None = None
    judged: list[dict] = []
    for p in cks:
        mfile = p / "metrics.json"
        if not mfile.exists():
            judged.append({"ckpt": str(p), "metric": None, "reason": "metrics.json missing"})
            continue
        try:
            row = read_json(mfile)
            metric = row.get("selection_metric", row.get("dev_quality"))
            if metric is None:
                judged.append({"ckpt": str(p), "metric": None, "reason": "no selection_metric"})
                continue
            metric = float(metric)
            judged.append({"ckpt": str(p), "metric": metric})
            if best_metric is None or metric > best_metric:
                best, best_metric = str(p), metric
        except Exception as e:  # noqa: BLE001
            judged.append({"ckpt": str(p), "metric": None, "reason": f"{e.__class__.__name__}: {e}"})
    return {
        "ckpt_root": str(ckpt_root),
        "all": [str(p) for p in cks],
        "retained_last": retained,
        "keep_last": keep_last,
        "best": best,
        "best_metric": best_metric,
        "best_status": "selected" if best else ("not_available" if cks else "no_checkpoints"),
        "judged": judged,
    }
