"""data 子系统：下载/校验、全局语料、划分、示范筛选与导出（00 §5、01 §5）。

对外 API 与 docs/IMPLEMENTATION_CONTRACT.md 对齐：
- hotpot/musique：download / verify / load_questions
- corpus：canonical_text / doc_id_for / build_corpus / load_docs / load_labels
- splits：build_splits
- demonstrations：轨迹结构与 CPU 侧筛选（GPU 教师 rollout 在外部执行）
- export：SFT/RL parquet、query_schedule、样本顺序 manifest
"""
from __future__ import annotations

from .corpus import (
    DocRegistry,
    build_corpus,
    canonical_text,
    doc_full_hash,
    doc_id_for,
    load_doc_aliases,
    load_docs,
    load_labels,
)
from .demonstrations import (
    DIAGNOSTIC_CATEGORIES,
    D_TRANSFORM_PATHS,
    DTransformResult,
    ProbeBudget,
    ProbeRunLog,
    TrajectoryQualification,
    assert_rendered_only_rows,
    audit_transformed_visibility,
    build_diagnostic_set,
    build_lineage,
    check_action_param_provenance,
    classify_diagnostic_case,
    load_trajectories,
    qualify_trajectory,
    run_prefix_probes,
    select_demonstrations,
    transform_c_to_d,
)
from .export import (
    ExportError,
    build_query_schedule,
    build_rl_sample,
    build_sft_sample,
    export_experiment,
    load_rl_parquet,
    load_sft_parquet,
    write_query_schedule,
    write_rl_parquet,
    write_sft_parquet,
)
from . import hotpot, musique
from .splits import (
    DEFAULT_SPLIT_SEED,
    DEFAULT_TARGETS,
    build_splits,
    group_near_duplicates,
    normalize_question,
)

__all__ = [
    "DIAGNOSTIC_CATEGORIES",
    "D_TRANSFORM_PATHS",
    "DocRegistry",
    "DEFAULT_SPLIT_SEED",
    "DEFAULT_TARGETS",
    "DTransformResult",
    "ExportError",
    "ProbeBudget",
    "ProbeRunLog",
    "TrajectoryQualification",
    "assert_rendered_only_rows",
    "audit_transformed_visibility",
    "build_corpus",
    "build_diagnostic_set",
    "build_lineage",
    "build_query_schedule",
    "build_rl_sample",
    "build_sft_sample",
    "build_splits",
    "canonical_text",
    "check_action_param_provenance",
    "classify_diagnostic_case",
    "doc_full_hash",
    "doc_id_for",
    "export_experiment",
    "group_near_duplicates",
    "hotpot",
    "load_doc_aliases",
    "load_docs",
    "load_labels",
    "load_rl_parquet",
    "load_sft_parquet",
    "load_trajectories",
    "musique",
    "normalize_question",
    "qualify_trajectory",
    "run_prefix_probes",
    "select_demonstrations",
    "transform_c_to_d",
    "write_query_schedule",
    "write_rl_parquet",
    "write_sft_parquet",
]
