"""checkpoint 保存/恢复/导出策略（abcd16_v1 指南 §13.1、§14、§19）。

- 每 40 outer step + 末尾保存完整训练态（save_full_training_state=true）；
  HF 合并仅导出选定末尾 1 个（hf_export: selected_final_only）。
- 完整恢复断言：optimizer/RNG/sampler/ref/scheduler/policy_version 全部一致，
  非 model-only（指南 §19"checkpoint 恢复"行）。
- 原子完成标记：checkpoint 目录写 completion.json，恢复入口先验证该标记，
  不认半截目录（r6 教训：step200 后 gang 拆除导致零保存）。
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any


class CheckpointPolicy:
    def __init__(self, *, every_outer_steps: int = 40, save_final: bool = True,
                 save_full_training_state: bool = True,
                 hf_export: str = "selected_final_only"):
        self.every_outer_steps = every_outer_steps
        self.save_final = save_final
        self.save_full_training_state = save_full_training_state
        self.hf_export = hf_export

    @classmethod
    def from_abcd16(cls, cfg: dict[str, Any]) -> "CheckpointPolicy":
        ck = cfg.get("checkpoint") or {}
        if ck.get("hf_export") not in (None, "selected_final_only"):
            raise ValueError(f"hf_export must be selected_final_only, got {ck.get('hf_export')}")
        return cls(every_outer_steps=int(ck.get("every_outer_steps", 40)),
                   save_final=bool(ck.get("save_final", True)),
                   save_full_training_state=bool(ck.get("save_full_training_state", True)),
                   hf_export=ck.get("hf_export") or "selected_final_only")

    def should_save(self, global_step: int, total_steps: int) -> bool:
        """保存判定（指南 §14：save_freq>0 且 末步 or step%freq==0）。"""
        return self.every_outer_steps > 0 and (
            global_step >= total_steps or global_step % self.every_outer_steps == 0)

    def hf_export_targets(self, total_steps: int) -> list[int]:
        """HF 合并导出仅选定末尾 1 个（selected_final_only）。"""
        return [total_steps] if self.save_final else []


def write_completion_marker(ckpt_dir: Path, payload: dict[str, Any]) -> None:
    """原子写完成标记；恢复入口先验证该标记，不认半截目录。"""
    ckpt_dir = Path(ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    tmp = ckpt_dir / "completion.json.tmp"
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str))
    os_replace(tmp, ckpt_dir / "completion.json")


def verify_completion(ckpt_dir: Path) -> bool:
    """半截目录检测（r6 教训：step200 后被 gang 拆 → 零保存 → export 报 no checkpoint）。"""
    return (Path(ckpt_dir) / "completion.json").exists()


def os_replace(src: Path, dst: Path) -> None:
    import os
    os.replace(src, dst)


REQUIRED_RESTORE_KEYS = ("optimizer", "rng", "sampler", "ref_state",
                         "scheduler", "policy_version")


def assert_full_restore(restored: dict[str, Any]) -> None:
    """完整恢复断言：缺任一组件即拒绝（model-only 加载不当 resume——指南 §19）。"""
    missing = [k for k in REQUIRED_RESTORE_KEYS if k not in restored]
    if missing:
        raise AssertionError(
            f"incomplete restore: missing {missing}（model-only 加载不是完整 resume）")
    if restored.get("policy_version") != restored.get("expected_policy_version"):
        raise AssertionError(
            f"policy_version mismatch: {restored.get('policy_version')} != "
            f"{restored.get('expected_policy_version')}（旧 KV 复用=混版本 rollout）")
