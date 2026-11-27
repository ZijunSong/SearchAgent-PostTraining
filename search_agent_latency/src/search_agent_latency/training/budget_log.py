"""训练/离线成本与 checkpoint 往返审计记录器（方案 §5 表 9/表 10）。

- write_training_budget：SFT/RL 训练出口记录实际 updates/iterations/exposures/
  assistant loss token、训练 GPU-hours、教师/变换成本、FP8 导出耗时、峰值显存。
  未知项写 None（表里显示 NOT_RUN），不估算不伪造。
- write_roundtrip_audit：checkpoint 保存/复载前后同配置评测对比（表 10）。
产物：artifacts/runs/<group>/training_budget.json、roundtrip_audit.json，
由 sal report build 汇入 reports/plan_tables/table09/10。
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from ..config import project_root


def write_training_budget(
    group: str,
    *,
    sft_actual_updates: int | None = None,
    rl_actual_iterations: int | None = None,
    rl_actual_exposures: int | None = None,
    assistant_loss_tokens: int | None = None,
    wall_s: float | None = None,
    gpu_count: int | None = None,
    teacher_gpu_hours: float | None = None,
    transform_cpu_hours: float | None = None,
    fp8_export_s: float | None = None,
    peak_mem_gib: float | None = None,
    extra: dict[str, Any] | None = None,
) -> Path:
    """记录表 9 字段。training_gpu_hours 由 wall_s×gpu_count 推出（如实标注推导）。"""
    run_dir = project_root() / "artifacts" / "runs" / group
    run_dir.mkdir(parents=True, exist_ok=True)
    path = run_dir / "training_budget.json"
    old: dict[str, Any] = {}
    if path.exists():
        try:
            old = json.loads(path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            old = {}
    gpu_hours = None
    if wall_s is not None and gpu_count:
        gpu_hours = round(wall_s / 3600.0 * float(gpu_count), 4)
    row = {
        "group": group,
        "sft_actual_updates": sft_actual_updates if sft_actual_updates is not None else old.get("sft_actual_updates"),
        "rl_actual_iterations": rl_actual_iterations if rl_actual_iterations is not None else old.get("rl_actual_iterations"),
        "rl_actual_exposures": rl_actual_exposures if rl_actual_exposures is not None else old.get("rl_actual_exposures"),
        "assistant_loss_tokens": assistant_loss_tokens if assistant_loss_tokens is not None else old.get("assistant_loss_tokens"),
        "teacher_gpu_hours": teacher_gpu_hours if teacher_gpu_hours is not None else old.get("teacher_gpu_hours"),
        "transform_cpu_hours": transform_cpu_hours if transform_cpu_hours is not None else old.get("transform_cpu_hours"),
        "fp8_export_s": fp8_export_s if fp8_export_s is not None else old.get("fp8_export_s"),
        "peak_mem_gib": peak_mem_gib if peak_mem_gib is not None else old.get("peak_mem_gib"),
        "wall_s_total": round(float(old.get("wall_s_total") or 0.0) + float(wall_s or 0.0), 2),
        "training_gpu_hours": round(float(old.get("training_gpu_hours") or 0.0)
                                    + float(gpu_hours or 0.0), 4),
        "training_gpu_hours_basis": "sum(wall_s * gpu_count) over stages",
        "recorded_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    if extra:
        row["extra"] = {**dict(old.get("extra") or {}), **extra}
    elif old.get("extra"):
        row["extra"] = old["extra"]
    path.write_text(json.dumps(row, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def write_roundtrip_audit(
    checkpoint: str,
    *,
    em_before_pct: float | None = None,
    em_after_pct: float | None = None,
    grounded_before_pct: float | None = None,
    grounded_after_pct: float | None = None,
    format_kernel: str | None = None,
    save_load_checks: dict[str, Any] | None = None,
) -> Path:
    """记录表 10：同配置评测的保存/复载前后对比（缺失项 None -> NOT_RUN）。"""
    run_dir = project_root() / "artifacts" / "runs" / checkpoint
    run_dir.mkdir(parents=True, exist_ok=True)
    d_em = (None if em_before_pct is None or em_after_pct is None
            else round(em_after_pct - em_before_pct, 3))
    d_gr = (None if grounded_before_pct is None or grounded_after_pct is None
            else round(grounded_after_pct - grounded_before_pct, 3))
    row = {
        "checkpoint": checkpoint,
        "em_before_pct": em_before_pct,
        "em_after_pct": em_after_pct,
        "delta_em_pp": d_em,
        "grounded_before_pct": grounded_before_pct,
        "grounded_after_pct": grounded_after_pct,
        "delta_grounded_pp": d_gr,
        "format_kernel": format_kernel,
        "save_load_checks": save_load_checks or {},
        "recorded_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    path = run_dir / "roundtrip_audit.json"
    path.write_text(json.dumps(row, ensure_ascii=False, indent=2), encoding="utf-8")
    return path
