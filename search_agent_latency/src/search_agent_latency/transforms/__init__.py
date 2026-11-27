"""transforms 包：B 并行化 / C 证据充分终止 / D 轻量压缩（02 §4、03 §2-§6、04 §3/§5）。

- parallelize：A→B 保守批量转换（read-read 合并、教师批次提案、依赖检查、真实重放）
- early_stop：B→C 前缀充分终止（覆盖/试答/保守判定/轨迹重构/泄漏审计）
- compress：D 工具结果确定性抽取与 expand（委托 retrieval.renderer 单一实现）
"""
from __future__ import annotations

from .compress import RenderedObservation, render_expand, render_observation
from .early_stop import (build_stopped_trajectory, enumerate_prefixes,
                         judge_prefix, probe_answer, transform_b_to_c,
                         visible_gold_coverage)
from .parallelize import (consolidate_reads, propose_batch, transform_a_to_b,
                          validate_dependencies, validate_quality)

__all__ = [
    "RenderedObservation",
    "render_observation",
    "render_expand",
    "consolidate_reads",
    "propose_batch",
    "validate_dependencies",
    "validate_quality",
    "transform_a_to_b",
    "enumerate_prefixes",
    "visible_gold_coverage",
    "probe_answer",
    "judge_prefix",
    "build_stopped_trajectory",
    "transform_b_to_c",
]
