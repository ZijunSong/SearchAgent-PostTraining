"""evaluation 包：指标 / 评测协调器 / 统计 / 可比性审计（05 §2、§7-§9）。

- metrics：官方 Hotpot/MuSiQue 指标与 grounded 口径（共享脊柱，只读）
- runner：部署+episode 执行、trace.jsonl 事件 schema、三种时间与两种时延 profile
- statistics：query 配对 bootstrap、Bonferroni 检验族、非劣界与报告产物
- audit：experiment-matrix / lineage / datasets 可比性审计
"""
from __future__ import annotations

__all__ = ["metrics", "runner", "statistics", "audit"]
