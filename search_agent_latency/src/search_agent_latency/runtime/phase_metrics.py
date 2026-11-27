"""分阶段账本（abcd16_v1 指南 §9.1）：每 outer step 的完整时间与计数记录。

字段对齐指南 §9.1 表格：step_wall_s / rollout_s / tool_queue_s / tool_exec_s /
old_logprob_s / ref_logprob_s / actor_update_s（forward/backward/optimizer 三段）/
weight_sync_s / checkpoint_s / eval_s / prompt/episode/turn_row 计数 /
assistant/tool/prefill tokens / valid_group_rate / peak_alloc。

使用单调时钟（time.monotonic）；不强制全局 synchronize（指南 §9.1
"计时本身不改变生产速度"）。
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any


@dataclass
class PhaseSpan:
    name: str
    start: float
    end: float = 0.0

    @property
    def seconds(self) -> float:
        return (self.end or time.monotonic()) - self.start


class PhaseLedger:
    """一个 outer step 的分阶段账本。用法：

    ledger = PhaseLedger(step=42)
    with ledger.phase("rollout"):
        ...rollout...
    with ledger.phase("actor_update", sub=("forward", "backward", "optimizer")):
        ...
    ledger.count("episodes", 64); ledger.count("valid_groups", 12)
    ledger.gpu_peak("rank0", allocated_gb=71.2, reserved_gb=73.5, free_gb=6.1)
    row = ledger.finalize()
    """

    def __init__(self, step: int):
        self.step = step
        self._start = time.monotonic()
        self._spans: dict[str, float] = {}
        self._subs: dict[str, dict[str, float]] = {}
        self._open: dict[str, float] = {}
        self._counts: dict[str, float] = {}
        self._gpu_peaks: dict[str, dict[str, float]] = {}
        self._notes: list[str] = []

    def phase(self, name: str):
        ledger = self

        class _Ctx:
            def __enter__(self):
                ledger._open[name] = time.monotonic()
                return ledger

            def __exit__(self, *exc):
                ledger.end_phase(name)
                return False

        return _Ctx()

    def start_phase(self, name: str) -> None:
        self._open[name] = time.monotonic()

    def end_phase(self, name: str) -> None:
        if name in self._open:
            t = time.monotonic()
            self._spans[name] = self._spans.get(name, 0.0) + (t - self._open.pop(name))

    def sub_phase(self, parent: str, name: str, seconds: float) -> None:
        self._subs.setdefault(parent, {})[name] = seconds

    def count(self, name: str, value: float) -> None:
        self._counts[name] = self._counts.get(name, 0.0) + value

    def gpu_peak(self, rank: str, *, allocated_gb: float, reserved_gb: float,
                 free_gb: float) -> None:
        cur = self._gpu_peaks.get(rank)
        cand = {"allocated_gb": allocated_gb, "reserved_gb": reserved_gb,
                "free_gb": free_gb}
        if cur is None:
            self._gpu_peaks[rank] = cand
        else:
            self._gpu_peaks[rank] = {
                "allocated_gb": max(cur["allocated_gb"], allocated_gb),
                "reserved_gb": max(cur["reserved_gb"], reserved_gb),
                "free_gb": min(cur["free_gb"], free_gb),
            }

    def note(self, text: str) -> None:
        self._notes.append(text)

    def finalize(self) -> dict[str, Any]:
        for name in list(self._open):
            self.end_phase(name)
        all_peaks = [v for v in self._gpu_peaks.values()]
        row: dict[str, Any] = {
            "step": self.step,
            "step_wall_s": time.monotonic() - self._start,
        }
        row.update({f"phase_{k}_s": round(v, 3) for k, v in sorted(self._spans.items())})
        for parent, subs in sorted(self._subs.items()):
            for name, v in sorted(subs.items()):
                row[f"sub_{parent}_{name}_s"] = round(v, 3)
        row.update({f"count_{k}": v for k, v in sorted(self._counts.items())})
        if all_peaks:
            row["gpu_peak_max_allocated_gb"] = max(p["allocated_gb"] for p in all_peaks)
            row["gpu_peak_max_reserved_gb"] = max(p["reserved_gb"] for p in all_peaks)
            row["gpu_peak_min_free_gb"] = min(p["free_gb"] for p in all_peaks)
            row["gpu_ranks"] = self._gpu_peaks
        if self._notes:
            row["notes"] = self._notes
        return row
