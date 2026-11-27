"""《后训练推理加速方案》§5 表 1-12 结果表产物生成器（增量补充，不改实验语义）。

从真实记录（artifacts/eval/<exp>/{episodes,summary,quality}.json、
artifacts/data/{B,C,D}/transform_report.json、artifacts/runs/*/training_budget.json、
artifacts/runs/*/roundtrip_audit.json、locks/*、manifests/*）生成可直接填表的 CSV；
任何缺失写 NOT_RUN（方案规定：待填=NOT_RUN，不是零），不填模拟值。

产物（reports/plan_tables/）：
  table01_main_quality.csv / table02_main_latency.csv / table03_noninferiority.csv
  table04_behavior_tokens.csv / table05_latency_breakdown.csv
  table06_transform_mechanism.csv / table07_mechanism_ablation.csv
  table08_subsets.csv / table08_failure_rates.csv
  table09_training_cost.csv / table10_checkpoint_roundtrip.csv
  table11_mtp_compat.csv / table12_reproducibility.csv
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from ..utils.io import atomic_write_text
from .metrics import aggregate_quality

# 表 1 行（9 个模型行）；表 2/7/8/10/11 的模型行同此风格
QUALITY_ROWS = ("initial_qwen_plus_A_runtime", "A-SFT", "A-RL",
                "B-SFT", "B-RL", "C-SFT", "C-RL", "D-SFT", "D-RL")
RL_MODELS = ("A-RL", "B-RL", "C-RL", "D-RL")
MECH_ROWS = (
    ("A_batch_runtime", "不学习，只暴露批量能力有多少收益？"),
    ("B_serial_executor", "同一批次与轮数下，纯工具并发贡献？"),
    ("B-SFT", "RL前的并行行为参考"),
    ("B-RL", "RL是否保留并行习惯？"),
    ("C-SFT", "RL前的终止行为参考"),
    ("C-RL", "RL是否保留证据充分终止？"),
    ("C_compact_runtime", "没有D训练，仅压缩有多少收益／损失？"),
    ("D_standard_runtime", "D训练与紧凑观察各自起什么作用？"),
)
NR = "NOT_RUN"


def _csv(header: Sequence[str], rows: Sequence[Sequence[Any]], path: Path) -> None:
    lines = [",".join(header)]
    for r in rows:
        lines.append(",".join("" if v is None else str(v) for v in r))
    atomic_write_text(path, "\n".join(lines) + "\n")


def _val(x: Any, nd: int = 2) -> Any:
    if x is None:
        return None
    try:
        return round(float(x), nd)
    except (TypeError, ValueError):
        return x


def _pct(x: Any) -> Any:
    return _val(None if x is None else 100.0 * float(x))


def _episode_means(episodes: Sequence[dict], keys: Sequence[str]) -> dict:
    out: dict[str, Any] = {}
    if not episodes:
        return {k: None for k in keys}
    for k in keys:
        vals = [e.get(k) for e in episodes if e.get(k) is not None]
        if k.endswith("_s") or k.endswith("_ms"):
            out[k] = sum(float(v) for v in vals) / len(vals) if vals else None
        else:
            out[k] = sum(float(v) for v in vals) / len(vals) if vals else None
    return out


def _failure_rates(episodes: Sequence[dict]) -> dict:
    """表 8 失败统计：工具错误率按原子调用分母，其余按 episode 分母。"""
    if not episodes:
        return {}
    n_ep = len(episodes)
    atomic = sum(int(e.get("atomic_calls") or 0) for e in episodes)
    tool_err = sum(int(e.get("tool_error_count") or 0) for e in episodes)
    proto_fail = sum(1 for e in episodes if e.get("protocol_fail") or e.get("status") == "protocol_error")
    invalid_cite = sum(1 for e in episodes if e.get("invalid_citation"))
    budget_forced = sum(1 for e in episodes if e.get("budget_forced_final"))
    ctx_limit = sum(1 for e in episodes if e.get("termination_reason") == "context_limit")
    timeout = sum(1 for e in episodes if e.get("termination_reason") == "episode_timeout"
                  or e.get("status") == "timeout")
    return {
        "tool_error_rate_pct": _pct(tool_err / atomic) if atomic else None,
        "protocol_fail_rate_pct": _pct(proto_fail / n_ep),
        "invalid_citation_episode_rate_pct": _pct(invalid_cite / n_ep),
        "budget_forced_rate_pct": _pct(budget_forced / n_ep),
        "context_limit_rate_pct": _pct(ctx_limit / n_ep),
        "timeout_rate_pct": _pct(timeout / n_ep),
        "n_episodes": n_ep,
        "n_atomic_calls": atomic,
    }


def build_plan_tables(
    out_dir: str | Path,
    *,
    results: Mapping[str, dict] | None = None,
    results_dir: str | Path | None = None,
    root: str | Path | None = None,
) -> dict:
    """生成表 1-12 CSV。results 结构同 statistics._load_results（含 _mechanism 可选）。"""
    from .statistics import _load_results  # 复用装载器

    out = Path(out_dir) / "plan_tables"
    out.mkdir(parents=True, exist_ok=True)
    root_p = Path(root) if root else Path(__file__).resolve().parents[2]
    if results is None:
        rdir = Path(results_dir) if results_dir else root_p / "artifacts" / "eval"
        results = _load_results(rdir)

    def _eps(exp: str) -> list[dict]:
        return list((results.get(exp) or {}).get("episodes") or [])

    def _qual(exp: str) -> dict:
        return (results.get(exp) or {}).get("quality") or {}

    written: list[str] = []

    # ---- 表 1 主质量 ----
    rows = []
    for model in QUALITY_ROWS:
        exp_key = {"initial_qwen_plus_A_runtime": "initial"}.get(model, model)
        q = _qual(exp_key)
        eps = _eps(exp_key)
        agg = aggregate_quality(eps) if eps else {}
        hp = agg.get("hotpotqa") or {}
        mq = agg.get("musique") or {}

        def qv(field: str, src: dict) -> Any:
            if field in src and src[field] is not None:
                return _val(src[field])
            v = q.get(field)
            if isinstance(v, dict):
                v = v.get("point_pp", v.get("value"))
            return _val(v)

        rows.append([
            model,
            qv("answer_em", q) if not hp else _val(hp.get("em_pct")),
            qv("answer_f1", q) if not hp else _val(hp.get("answer_f1_pct")),
            qv("support_f1", q) if not hp else _val(hp.get("support_f1_pct")),
            qv("joint_f1", q) if not hp else _val(hp.get("joint_f1_pct")),
            qv("grounded_success", q) if not hp else _val(hp.get("grounded_pct")),
            qv("citation_valid_rate", q) if not hp else _val(hp.get("citation_valid_pct")),
            qv("musique_em", q) if not mq else _val(mq.get("em_pct")),
            qv("musique_support_f1", q) if not mq else _val(mq.get("support_f1_pct")),
            qv("musique_grounded", q) if not mq else _val(mq.get("grounded_pct")),
        ])
    _csv(["model", "hotpot_em_pct", "answer_f1_pct", "support_f1_pct", "joint_f1_pct",
          "grounded_success_pct", "citation_valid_rate_pct",
          "musique_em_pct", "musique_support_f1_pct", "musique_grounded_pct"],
         rows, out / "table01_main_quality.csv")
    written.append("table01_main_quality.csv")

    # ---- 表 2 主时延（L1/L8；Hotpot 512 为主，MuSiQue 复制表另报 dataset 列）----
    rows = []
    for model in RL_MODELS:
        for load in ("L1", "L8"):
            profile = "latency_single" if load == "L1" else "latency_load8"
            for dataset in ("hotpotqa", "musique"):
                eps = [e for e in _eps(model) if e.get("profile") == profile
                       and (e.get("dataset") or "hotpotqa") == dataset]
                if not eps:
                    eps = _eps(model) if (profile == "quality" and dataset == "hotpotqa") else []
                if not eps:
                    rows.append([model, load, dataset] + [None] * 7 + [NR])
                    continue
                t_e2e = sorted(float(e["t_e2e_s"]) for e in eps if e.get("t_e2e_s") is not None)
                t_ff = sorted(float(e["t_first_final_content_s"]) for e in eps
                              if e.get("t_first_final_content_s") is not None)
                ok = sum(1 for e in eps if e.get("status") == "ok")
                to = sum(1 for e in eps if e.get("status") == "timeout")
                n = len(eps)

                def _q(vals: Sequence[float], q: float) -> float | None:
                    if not vals:
                        return None
                    pos = (len(vals) - 1) * q
                    lo = int(pos)
                    hi = min(lo + 1, len(vals) - 1)
                    return vals[lo] + (vals[hi] - vals[lo]) * (pos - lo)

                rows.append([
                    model, load, dataset,
                    _val(_q(t_e2e, 0.5)), _val(_q(t_e2e, 0.95)),
                    _val(sum(t_e2e) / len(t_e2e)) if t_e2e else None,
                    _val(_q(t_ff, 0.5)),
                    None,  # P50 降低 vs A%（下一段相对行统一计算）
                    None,
                    _val(100.0 * ok / n), _val(100.0 * to / n),
                    "OK",
                ])
    # 计算 vs A 比值列（同 dataset 同 load 的 P50/P95）
    base: dict[tuple[str, str], tuple[float | None, float | None]] = {}
    for r in rows:
        if r[0] == "A-RL" and r[-1] == "OK":
            base[(r[1], r[2])] = (r[3], r[4])
    for r in rows:
        b = base.get((r[1], r[2]))
        if b and b[0] and r[3] is not None:
            r[7] = _val(100.0 * (1 - float(r[3]) / b[0]))
            if b[1] and r[4] is not None:
                r[8] = _val(100.0 * (1 - float(r[4]) / b[1]))
    _csv(["model", "load", "dataset", "e2e_p50_s", "e2e_p95_s", "e2e_mean_s",
          "first_final_content_p50_s", "p50_reduction_vs_A_pct", "p95_reduction_vs_A_pct",
          "success_rate_pct", "timeout_rate_pct", "status"],
         rows, out / "table02_main_latency.csv")
    written.append("table02_main_latency.csv")

    # ---- 表 3 非劣与统计（记录点；正式 CI 需 quality.json 的 bootstrap 产物）----
    pairs = (("A-RL", "initial"), ("B-RL", "A-RL"), ("C-RL", "A-RL"),
             ("D-RL", "A-RL"), ("C-RL", "B-RL"), ("D-RL", "C-RL"))
    rows = []
    for m, ref in pairs:
        qm, qr = _qual(m), _qual(ref)
        def _pp(q: dict, key: str) -> Any:
            v = q.get(key)
            return v.get("point_pp") if isinstance(v, dict) else v
        d_em = _pp(qm, "answer_em")
        d_em_ref = _pp(qr, "answer_em")
        d_gr = _pp(qm, "grounded_success")
        d_gr_ref = _pp(qr, "grounded_success")
        rows.append([
            f"{m}-{ref}",
            _val(None if d_em is None or d_em_ref is None else d_em - d_em_ref),
            _val(qm.get("answer_em_lcb_pp") if isinstance(qm.get("answer_em"), dict) else None),
            _val(None if d_gr is None or d_gr_ref is None else d_gr - d_gr_ref),
            _val(qm.get("grounded_lcb_pp") if isinstance(qm.get("grounded_success"), dict) else None),
            ("诊断" if ref == "initial" else ("辅助" if (m, ref) in (("C-RL", "B-RL"), ("D-RL", "C-RL")) else NR)),
            ("诊断" if ref == "initial" else ("辅助" if (m, ref) in (("C-RL", "B-RL"), ("D-RL", "C-RL")) else NR)),
            qm.get("p50_ratio_ci_vs_A") if m != "A-RL" else "参考",
            qm.get("p95_ratio_ci_vs_A") if m != "A-RL" else "参考",
        ])
    _csv(["comparison", "delta_em_pp", "delta_em_lcb_adj_pp", "delta_grounded_pp",
          "delta_grounded_lcb_adj_pp", "gate_1pp", "strict_zero_regression_gate",
          "p50_ratio_95ci", "p95_ratio_95ci"],
         rows, out / "table03_noninferiority.csv")
    written.append("table03_noninferiority.csv")

    # ---- 表 4 行为与 token（episode 均值）----
    rows = []
    for model in RL_MODELS:
        eps = _eps(model)
        if not eps:
            rows.append([model] + [NR] * 9)
            continue
        m = _episode_means(eps, ["llm_requests", "tool_batches", "atomic_calls",
                                 "raw_tokens", "action_param_tokens", "final_answer_tokens",
                                 "input_tokens_total", "actual_uncached_input_tokens"])
        widths = [e.get("atomic_calls") for e in eps if e.get("tool_batches")]
        avg_w = (sum(e["atomic_calls"] for e in eps if e.get("tool_batches"))
                 / sum(e["tool_batches"] for e in eps if e.get("tool_batches"))) if any(
            e.get("tool_batches") for e in eps) else None
        rows.append([
            model,
            _val(m["llm_requests"]), _val(m["tool_batches"]), _val(m["atomic_calls"]),
            _val(avg_w), _val(m["raw_tokens"], 1), _val(m["action_param_tokens"], 1),
            _val(m["final_answer_tokens"], 1), _val(m["input_tokens_total"], 1),
            _val(m["actual_uncached_input_tokens"], 1),
        ])
    _csv(["model", "llm_requests_mean", "serial_tool_rounds_mean", "atomic_calls_mean",
          "avg_batch_width", "output_tokens_total_mean", "action_param_tokens_mean",
          "final_answer_tokens_mean", "input_tokens_total_mean", "uncached_input_tokens_mean"],
         rows, out / "table04_behavior_tokens.csv")
    written.append("table04_behavior_tokens.csv")

    # ---- 表 5 时延拆解 ----
    rows = []
    for model in RL_MODELS:
        eps = _eps(model)
        if not eps:
            rows.append([model] + [NR] * 9)
            continue
        m = _episode_means(eps, ["model_queue_s", "input_protocol_s", "prefill_tokens",
                                 "decode_tokens", "tool_critical_path_s",
                                 "compression_wall_ms", "other_coord_s"])
        ttft_lists = [e.get("llm_ttft_samples") or ([e["llm_ttft_s"]] if e.get("llm_ttft_s") is not None else [])
                      for e in eps]
        all_ttft = sorted(x for lst in ttft_lists for x in lst)
        p50_ttft = all_ttft[len(all_ttft) // 2] * 1000 if all_ttft else None
        tpot = [e.get("llm_tpot_s") for e in eps if e.get("llm_tpot_s") is not None]
        rows.append([
            model,
            _val(m["model_queue_s"], 4) if m["model_queue_s"] is not None else "不可观测",
            _val(m["input_protocol_s"], 4),
            _val(m["prefill_tokens"], 1) if m["prefill_tokens"] is not None else "不可观测",
            _val(m["decode_tokens"], 1) if m["decode_tokens"] is not None else "不可观测",
            _val(m["tool_critical_path_s"], 4),
            _val(m["compression_wall_ms"], 2),
            _val(m["other_coord_s"], 4),
            _val(p50_ttft, 1) if p50_ttft is not None else "不可观测",
            _val(sum(tpot) / len(tpot) * 1000, 3) if tpot else "不可观测",
        ])
    _csv(["model", "model_queue_mean_s", "input_protocol_mean_s", "prefill_cum_mean",
          "decode_cum_mean", "tool_critical_path_mean_s", "compression_mean_ms",
          "other_coord_mean_s", "ttft_p50_ms", "tpot_eff_ms"],
         rows, out / "table05_latency_breakdown.csv")
    written.append("table05_latency_breakdown.csv")

    # ---- 表 6 数据变换与终止/压缩机制 ----
    rows = []
    for exp in ("B", "C", "D"):
        rep_path = root_p / "artifacts" / "data" / exp / "transform_report.json"
        if rep_path.exists():
            rep = json.loads(rep_path.read_text(encoding="utf-8"))
            rows.append([
                exp,
                rep.get("common_query_count"),
                _val(rep.get("transform_rate_pct")),
                _val(rep.get("candidate_replay_pass_rate_pct")),
                _val(rep.get("final_replay_pass_rate_pct")),
                rep.get("rounds_shortened_vs_prev"),
                _val(rep.get("premature_final_rate_pct")),
                _val(rep.get("post_coverage_extra_rounds")),
                _val(rep.get("observation_token_ratio_after_before")) if exp == "D" else "不适用",
                _val(rep.get("expand_calls_per_query")) if exp == "D" else "不适用",
                _val(rep.get("standard_observation_fallback_rate_pct")) if exp == "D" else "不适用",
            ])
        else:
            rows.append([exp] + [NR] * 10)
    _csv(["group", "common_queries", "transform_rate_pct", "candidate_replay_pass_rate_pct",
          "final_replay_pass_rate_pct", "rounds_shortened_vs_prev", "premature_final_rate_pct",
          "post_coverage_extra_rounds", "observation_token_ratio", "expand_calls_per_query",
          "standard_fallback_rate_pct"],
         rows, out / "table06_transform_mechanism.csv")
    written.append("table06_transform_mechanism.csv")

    # ---- 表 7 机制消融 ----
    mech = (results.get("_mechanism") or {}) if isinstance(results, Mapping) else {}
    rows = []
    for cfg_name, question in MECH_ROWS:
        item = mech.get(cfg_name) or {}
        if item:
            rows.append([
                cfg_name, question,
                _val(item.get("grounded_pct")), _val(item.get("e2e_p50_s"), 4),
                _val(item.get("e2e_p95_s"), 4), _val(item.get("tool_rounds")),
                _val(item.get("output_tokens"), 1), _val(item.get("uncached_input_tokens"), 1),
                "OK",
            ])
        else:
            rows.append([cfg_name, question] + [NR] * 6 + [NR])
    _csv(["config", "control_question", "grounded_pct", "e2e_p50_s", "e2e_p95_s",
          "tool_rounds", "output_tokens", "uncached_input_tokens", "status"],
         rows, out / "table07_mechanism_ablation.csv")
    written.append("table07_mechanism_ablation.csv")

    # ---- 表 8 子集与失败统计 ----
    rows = []
    subsets = (("bridge", lambda e: e.get("question_type") == "bridge"),
               ("comparison", lambda e: e.get("question_type") == "comparison"),
               ("long_observation_hard", lambda e: e.get("subset") == "long_observation_hard"))
    for sub_name, pred in subsets:
        counts = []
        cells = []
        for model in RL_MODELS:
            eps = [e for e in _eps(model) if pred(e)]
            counts.append(len(eps))
            if eps:
                gs = sum(1 for e in eps if e.get("grounded_success"))
                t = sorted(float(e["t_e2e_s"]) for e in eps if e.get("t_e2e_s") is not None)
                cells.append(_val(100.0 * gs / len(eps)))
                cells.append(_val(t[int((len(t) - 1) * 0.95)], 3) if t else None)
            else:
                cells.extend([NR, NR])
        rows.append([sub_name, counts[0]] + cells)
    _csv(["subset", "n_samples", "A_grounded_pct", "A_p95_s", "B_grounded_pct", "B_p95_s",
          "C_grounded_pct", "C_p95_s", "D_grounded_pct", "D_p95_s"],
         rows, out / "table08_subsets.csv")
    written.append("table08_subsets.csv")

    rows = []
    for model in RL_MODELS:
        eps = _eps(model)
        fr = _failure_rates(eps)
        rows.append([model] + [_val(fr.get(k)) for k in (
            "tool_error_rate_pct", "protocol_fail_rate_pct",
            "invalid_citation_episode_rate_pct", "budget_forced_rate_pct",
            "context_limit_rate_pct", "timeout_rate_pct")] or [NR] * 6)
    _csv(["model", "tool_error_rate_pct", "protocol_fail_rate_pct",
          "invalid_citation_episode_rate_pct", "budget_forced_rate_pct",
          "context_limit_rate_pct", "timeout_rate_pct"],
         rows, out / "table08_failure_rates.csv")
    written.append("table08_failure_rates.csv")

    # ---- 表 9 训练与离线成本 ----
    rows = []
    for exp in ("A", "B", "C", "D"):
        bp = root_p / "artifacts" / "runs" / exp / "training_budget.json"
        rec: dict[str, Any] = {}
        if bp.exists():
            rec = json.loads(bp.read_text(encoding="utf-8"))
        if rec:
            rows.append([
                exp, rec.get("sft_actual_updates"), rec.get("rl_actual_iterations"),
                rec.get("rl_actual_exposures"), rec.get("assistant_loss_tokens"),
                _val(rec.get("training_gpu_hours")), _val(rec.get("teacher_gpu_hours")),
                _val(rec.get("transform_cpu_hours")), _val(rec.get("fp8_export_s")),
                _val(rec.get("peak_mem_gib")),
            ])
        else:
            rows.append([exp] + [NR] * 9)
    _csv(["group", "sft_actual_updates", "rl_actual_iterations", "rl_actual_exposures",
          "assistant_loss_tokens", "training_gpu_hours", "teacher_gpu_hours",
          "transform_cpu_hours", "fp8_export_s", "peak_mem_gib"],
         rows, out / "table09_training_cost.csv")
    written.append("table09_training_cost.csv")

    # ---- 表 10 checkpoint 保存/复载审计（BF16 口径见文档偏差记录）----
    rows = []
    for name in ("initial", "A-RL", "B-RL", "C-RL", "D-RL"):
        rp = root_p / "artifacts" / "runs" / name / "roundtrip_audit.json"
        if rp.exists():
            rec = json.loads(rp.read_text(encoding="utf-8"))
            rows.append([
                name, _val(rec.get("em_before_pct")), _val(rec.get("em_after_pct")),
                _val(rec.get("delta_em_pp")), _val(rec.get("grounded_before_pct")),
                _val(rec.get("grounded_after_pct")), _val(rec.get("delta_grounded_pp")),
                rec.get("format_kernel"), rec.get("save_load_checks"),
            ])
        else:
            rows.append([name] + [NR] * 8)
    _csv(["checkpoint", "em_before_pct", "em_after_pct", "delta_em_pp",
          "grounded_before_pct", "grounded_after_pct", "delta_grounded_pct",
          "format_kernel", "save_load_checks"],
         rows, out / "table10_checkpoint_roundtrip.csv")
    written.append("table10_checkpoint_roundtrip.csv")

    # ---- 表 11 MTP 组合（可选阶段；整表 NOT_RUN 待填）----
    rows = []
    for model in RL_MODELS:
        for mtp in ("off", "on"):
            rows.append([
                model, mtp, "不适用" if mtp == "off" else NR,
                "不适用" if mtp == "off" else NR,
                NR, NR, NR, NR, NR,
                "不适用" if mtp == "off" else NR,
            ])
    _csv(["fp8_model", "mtp", "head", "accepted_draft_per_step", "output_tokens_per_step",
          "e2e_p50_s", "e2e_p95_s", "em_pct", "grounded_pct", "draft_adapt_gpu_hours"],
         rows, out / "table11_mtp_compat.csv")
    written.append("table11_mtp_compat.csv")

    # ---- 表 12 复现与审计 ----
    repro = root_p / "reports" / "reproducibility_manifest.json"
    rm = json.loads(repro.read_text(encoding="utf-8")) if repro.exists() else {}
    rows = []
    for field in ("code_verl_vllm_sha", "revision_sft_rl_ckpt_hash", "fp8_recipe_calib_hash",
                  "query_ids_schedule_hash", "corpus_bm25_index_hash",
                  "template_schema_reward_hash", "gpu_driver_cuda_kernel",
                  "resolved_config_trace_timestamps", "smoke_resume_fp8_reload_status"):
        cells = []
        for exp in "ABCD":
            v = (rm.get(exp) or {}).get(field, rm.get(field))
            cells.append(v if v is not None else NR)
        rows.append([field] + cells)
    _csv(["field", "A", "B", "C", "D"], rows, out / "table12_reproducibility.csv")
    written.append("table12_reproducibility.csv")

    index = {"written": written, "note": "缺数据处 NOT_RUN（方案：待填=NOT_RUN 不是零）",
             "source": "real records only"}
    (out / "plan_tables_index.json").write_text(json.dumps(index, ensure_ascii=False, indent=2),
                                                encoding="utf-8")
    return {"out": str(out), "tables": written}
