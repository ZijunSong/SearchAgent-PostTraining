"""evaluation/audit.py —— 可比性审计（05 §2）+ C 终止类别区分（03 §2/§7）。

契约要点：
- audit_experiment_matrix（05 §2.1/§2.2）：用 config.resolve_experiment + config_diff +
  config.ALLOWED_EXPERIMENT_DIFFS 自动核对四组配置。允许差异仅限 05 §2.1 清单
  （experiment 名/输出目录/RL init、每回合调用上限、简短 system 指令、SFT 动作结构、
  D 的 observation renderer 与展开动作等）；其余（模型 revision、tokenizer、预算、工具 schema、
  BM25/index/corpus hashes、SFT query IDs、RL schedule、优化器/GRPO/KL、reward 代码哈希、
  评测硬件/缓存策略等）必须完全相同，任何差异即 FAIL。
- audit_lineage：训练 lineage 与 dev/test query 无泄漏（03 §6 检查 8 的数据侧）。
- audit_datasets：SFT query IDs 逐项相同、RL schedule 逐项相同、8192 条数、
  epochs/更新预算相同。
- 缺产物输出 FAIL/NOT_RUN 明细，**不得放行**（strict=True 缺产物=FAIL；strict=False 缺产物=NOT_RUN；
  任何真实违规一律 FAIL）。
- classify_final_category / summarize_termination_categories（03 §2/§7）：
  **提前结束 / 缺证据结束 / 预算强制结束** 三分与比率统计。仅离线分析（带 private_gold 的
  judge 层）；不得在线读取该分类控制 Agent。
"""
from __future__ import annotations

import datetime
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from ..config import (ALLOWED_EXPERIMENT_DIFFS, config_diff,
                      project_root, resolve_experiment)
from ..utils.hashing import sha256_file, sha256_json

# 05 §2.2 必须全同的字段（点路径；与 ALLOWED_EXPERIMENT_DIFFS 互补，展示/断言用）
REQUIRED_IDENTICAL_KEYS = (
    "assets.model_repo",
    "assets.model_dtype",
    "assets.thinking",
    "training.sft.unique_queries",
    "training.sft.epochs",
    "training.sft.lr",
    "training.sft.global_batch_size",
    "training.sft.loss",
    "training.rl.iterations",
    "training.rl.prompt_batch_size",
    "training.rl.samples_per_prompt",
    "training.rl.kl_coef",
    "retrieval.top_k",
    "protocol.read_window_max_tokens",
    "budget.max_atomic_calls",
    "budget.max_assistant_turns",
)


def _status_for_missing(strict: bool) -> str:
    return "FAIL" if strict else "NOT_RUN"


def _now() -> str:
    return datetime.datetime.now().isoformat()


# ---------------------------------------------------------------------------
# 05 §2.1/§2.2 实验矩阵差异审计
# ---------------------------------------------------------------------------

def diff_key_allowed(key: str) -> bool:
    """差异键是否在 05 §2.1 允许清单（精确键或允许段的子路径）。"""
    if key in ALLOWED_EXPERIMENT_DIFFS:
        return True
    return any(key.startswith(a + ".") for a in ALLOWED_EXPERIMENT_DIFFS)


def audit_experiment_matrix(
    experiments: Sequence[str],
    strict: bool = False,
    *,
    configs: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict:
    """四组配置差异审计（05 §2）。

    configs 可注入已 resolve 的配置 dict（测试用）；缺省走 config.resolve_experiment。
    """
    names = [str(e) for e in experiments]
    if len(names) < 2:
        return {"status": "FAIL", "reason": "need at least two experiments to compare",
                "experiments": names}
    resolved: dict[str, dict] = {}
    errors: dict[str, str] = {}
    for name in names:
        if configs is not None and name in configs:
            resolved[name] = dict(configs[name])
            continue
        try:
            cfg = resolve_experiment(name)
            resolved[name] = dict(cfg.data)
            cfg.assert_budget_contract()
        except Exception as e:  # noqa: BLE001
            errors[name] = f"{type(e).__name__}: {e}"

    pairs: list[dict] = []
    violations: list[dict] = []
    base = names[0]
    for other in names[1:]:
        if base not in resolved or other not in resolved:
            continue
        diffs = config_diff(resolved[base], resolved[other])
        allowed: dict[str, list] = {}
        bad: dict[str, list] = {}
        for key, (bv, ov) in sorted(diffs.items()):
            if diff_key_allowed(key):
                allowed[key] = [bv, ov]
            else:
                bad[key] = [bv, ov]
                violations.append({"pair": f"{base}->{other}", "key": key,
                                   "values": [bv, ov]})
        # 05 §2.2 逐键断言（两边都必须存在且相等）
        missing_required: list[str] = []
        for key in REQUIRED_IDENTICAL_KEYS:
            a = _get_dotted(resolved[base], key)
            b = _get_dotted(resolved[other], key)
            if a is None or b is None:
                missing_required.append(key)
            elif a != b:
                bad.setdefault(key, [a, b])
                violations.append({"pair": f"{base}->{other}", "key": key, "values": [a, b]})
        pairs.append({"base": base, "other": other, "allowed_diffs": allowed,
                      "violating_diffs": bad,
                      "missing_required_identical_keys": missing_required})
    if errors:
        status = _status_for_missing(strict)
        return {"status": status, "experiments": names, "errors": errors,
                "pairs": pairs, "violations": violations,
                "checked_allowed_keys": sorted(ALLOWED_EXPERIMENT_DIFFS),
                "generated_at": _now()}
    missing_required_total = sorted({
        key for pair in pairs for key in pair.get("missing_required_identical_keys", [])})
    if violations:
        status = "FAIL"
    elif missing_required_total and strict:
        # 严格模式：05 §2.2 必须全同的键缺失也不得放行
        status = "FAIL"
    else:
        status = "PASS"
    return {
        "status": status,
        "experiments": names,
        "pairs": pairs,
        "violations": violations,
        "violation_count": len(violations),
        "missing_required_identical_keys": missing_required_total,
        "checked_allowed_keys": sorted(ALLOWED_EXPERIMENT_DIFFS),
        "required_identical_keys": list(REQUIRED_IDENTICAL_KEYS),
        "generated_at": _now(),
    }


def _get_dotted(d: Mapping[str, Any], key: str) -> Any:
    cur: Any = d
    for part in key.split("."):
        if not isinstance(cur, Mapping) or part not in cur:
            return None
        cur = cur[part]
    return cur


# ---------------------------------------------------------------------------
# lineage 泄漏审计
# ---------------------------------------------------------------------------

def _load_splits(path: Path) -> dict | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _split_query_ids(splits: Mapping[str, Any], name: str) -> list[str]:
    node = (splits.get("splits") or {}).get(name) or splits.get(name) or {}
    ids = node.get("query_ids")
    return [str(q) for q in (ids or [])]


def _load_training_lineage(root: Path, exp: str) -> dict | None:
    """训练 lineage 读取：artifacts/data/<exp>/sample_order.json 或 manifests/<exp>_sample_order.json。

    返回 {"query_ids": [...], "source": path, "lineage_query_ids": [...]}；缺失返回 None。
    """
    candidates = [
        root / "artifacts" / "data" / exp / "sample_order.json",
        root / "manifests" / f"{exp}_sample_order.json",
    ]
    for p in candidates:
        if not p.exists():
            continue
        doc = json.loads(p.read_text(encoding="utf-8"))
        query_ids: list[str] = []
        lineage_ids: list[str] = []
        artifacts = doc.get("artifacts") or {}
        for art in artifacts.values():
            query_ids.extend(str(q) for q in (art.get("query_id_order") or []))
        for row in doc.get("lineage_rows") or []:
            for key in ("query_id", "eval_query_id", "source_query_id"):
                if row.get(key):
                    lineage_ids.append(str(row[key]))
        if not query_ids:
            query_ids = [str(q) for q in (doc.get("query_ids") or [])]
        return {"query_ids": query_ids, "lineage_query_ids": lineage_ids,
                "source": str(p), "sha256": sha256_file(p)}
    return None


def audit_lineage(
    experiments: Sequence[str],
    strict: bool = False,
    *,
    root: str | Path | None = None,
    splits: Mapping[str, Any] | None = None,
    training_lineage: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict:
    """训练 lineage 与 dev/test query 无泄漏审计（03 §6 检查 8 / 05 §2）。

    - dev/test 侧：manifests/splits.json 的 dev_quality / dev_latency / hotpot_eval / musique_eval；
    - 训练侧：各实验 sample_order/lineage 中的 query_id（含变换 lineage 引用的来源 query）。
    """
    names = [str(e) for e in experiments]
    base = Path(root) if root is not None else project_root()
    splits_doc = dict(splits) if splits is not None else _load_splits(base / "manifests" / "splits.json")
    eval_ids: set[str] = set()
    eval_sources: dict[str, int] = {}
    if splits_doc is not None:
        for split_name in ("dev_quality", "dev_latency", "hotpot_eval", "musique_eval", "smoke_train"):
            ids = _split_query_ids(splits_doc, split_name)
            eval_sources[split_name] = len(ids)
            if split_name in ("dev_quality", "dev_latency", "hotpot_eval", "musique_eval"):
                eval_ids.update(ids)

    per_exp: dict[str, dict] = {}
    leaks: list[dict] = []
    missing: list[dict] = []
    if splits_doc is None:
        missing.append({"artifact": "manifests/splits.json"})
    for exp in names:
        if training_lineage is not None and exp in training_lineage:
            lin = dict(training_lineage[exp])
        else:
            lin = _load_training_lineage(base, exp)
        if lin is None:
            missing.append({"artifact": f"training lineage for {exp}"})
            per_exp[exp] = {"status": _status_for_missing(strict), "reason": "lineage_missing"}
            continue
        train_ids = [str(q) for q in (lin.get("query_ids") or [])]
        lineage_ids = [str(q) for q in (lin.get("lineage_query_ids") or [])]
        overlap = sorted((set(train_ids) | set(lineage_ids)) & eval_ids)
        status = "PASS" if not overlap else "FAIL"
        if overlap:
            leaks.append({"experiment": exp, "overlap": overlap[:20], "n_overlap": len(overlap)})
        per_exp[exp] = {
            "status": status,
            "source": lin.get("source", "injected"),
            "n_train_query_ids": len(train_ids),
            "n_lineage_query_ids": len(lineage_ids),
            "overlap": overlap[:20],
        }

    if leaks:
        status = "FAIL"
    elif missing:
        status = _status_for_missing(strict)
    else:
        status = "PASS"
    return {
        "status": status,
        "experiments": names,
        "eval_query_sources": eval_sources,
        "n_eval_query_ids": len(eval_ids),
        "per_experiment": per_exp,
        "leaks": leaks,
        "missing_artifacts": missing,
        "generated_at": _now(),
    }


# ---------------------------------------------------------------------------
# 数据集审计
# ---------------------------------------------------------------------------

def _load_dataset_manifests(root: Path, exp: str) -> dict | None:
    """artifacts/data/<exp>/sample_order.json + query_schedule.jsonl（缺失返回 None）。"""
    order_path = root / "artifacts" / "data" / exp / "sample_order.json"
    if not order_path.exists():
        alt = root / "manifests" / f"{exp}_sample_order.json"
        if alt.exists():
            order_path = alt
        else:
            return None
    doc = json.loads(order_path.read_text(encoding="utf-8"))
    sft_ids: list[str] = []
    for art in (doc.get("artifacts") or {}).values():
        if "sft_train" in str(art.get("path", "")) or "sft_train" in str(art):
            sft_ids = [str(q) for q in (art.get("query_id_order") or [])]
    if not sft_ids:
        for art in (doc.get("artifacts") or {}).values():
            ids = [str(q) for q in (art.get("query_id_order") or [])]
            if ids:
                sft_ids = ids
                break
    schedule_path = root / "artifacts" / "data" / exp / "query_schedule.jsonl"
    schedule_sha = None
    n_schedule = 0
    if schedule_path.exists():
        schedule_sha = sha256_file(schedule_path)
        with open(schedule_path, "r", encoding="utf-8") as f:
            n_schedule = sum(1 for line in f if line.strip())
    qs = doc.get("query_schedule") or {}
    if schedule_sha is None and qs.get("sha256"):
        schedule_sha = str(qs["sha256"])
        n_schedule = int(qs.get("rows") or 0)
    return {"sft_query_ids": sft_ids, "order_sha256": sha256_json(sft_ids),
            "schedule_sha256": schedule_sha, "schedule_rows": n_schedule,
            "order_path": str(order_path)}


def audit_datasets(
    experiments: Sequence[str],
    strict: bool = False,
    *,
    root: str | Path | None = None,
    datasets: Mapping[str, Mapping[str, Any]] | None = None,
    configs: Mapping[str, Mapping[str, Any]] | None = None,
    expected_sft_count: int = 8192,
) -> dict:
    """数据集审计（05 §2.2）：SFT query IDs 相同、RL schedule 相同、8192 条数、epochs/更新预算相同。

    datasets 可注入 {exp: {"sft_query_ids": [...], "schedule_sha256": "..."}}（测试用）。
    """
    names = [str(e) for e in experiments]
    base = Path(root) if root is not None else project_root()
    per_exp: dict[str, dict] = {}
    missing: list[dict] = []
    problems: list[dict] = []

    loaded: dict[str, dict] = {}
    for exp in names:
        if datasets is not None and exp in datasets:
            loaded[exp] = dict(datasets[exp])
        else:
            doc = _load_dataset_manifests(base, exp)
            if doc is None:
                missing.append({"artifact": f"dataset manifests for {exp}"})
                per_exp[exp] = {"status": _status_for_missing(strict),
                                "reason": "dataset_manifests_missing"}
                continue
            loaded[exp] = doc

    if loaded:
        ref_exp = next(iter(loaded))
        ref = loaded[ref_exp]
        ref_ids = [str(q) for q in (ref.get("sft_query_ids") or [])]
        ref_schedule = ref.get("schedule_sha256")
        for exp, doc in loaded.items():
            ids = [str(q) for q in (doc.get("sft_query_ids") or [])]
            entry: dict[str, Any] = {"n_sft_query_ids": len(ids),
                                     "order_sha256": sha256_json(ids),
                                     "schedule_sha256": doc.get("schedule_sha256")}
            status = "PASS"
            if len(ids) != expected_sft_count:
                status = "FAIL"
                problems.append({"experiment": exp, "problem": "sft_count_mismatch",
                                 "expected": expected_sft_count, "actual": len(ids)})
            if ids != ref_ids:
                status = "FAIL"
                problems.append({"experiment": exp, "problem": "sft_query_ids_not_identical",
                                 "n_only_in_exp": len(set(ids) - set(ref_ids)),
                                 "n_only_in_ref": len(set(ref_ids) - set(ids))})
            if doc.get("schedule_sha256") != ref_schedule:
                status = "FAIL"
                problems.append({"experiment": exp, "problem": "rl_schedule_not_identical",
                                 "expected_sha256": ref_schedule,
                                 "actual_sha256": doc.get("schedule_sha256")})
            entry["status"] = status
            per_exp[exp] = entry

    # epochs / 更新预算（配置侧必须全同）
    budget_problems: list[dict] = []
    resolved_cfgs: dict[str, dict] = {}
    for exp in names:
        if configs is not None and exp in configs:
            resolved_cfgs[exp] = dict(configs[exp])
        else:
            try:
                resolved_cfgs[exp] = dict(resolve_experiment(exp).data)
            except Exception as e:  # noqa: BLE001
                budget_problems.append({"experiment": exp, "problem": "config_unresolved",
                                        "error": f"{type(e).__name__}: {e}"})
    ref_cfg = None
    ref_name = None
    for exp, cfg in resolved_cfgs.items():
        ref_cfg, ref_name = cfg, exp
        break
    if ref_cfg is not None:
        for key in ("training.sft.unique_queries", "training.sft.epochs",
                    "training.sft.global_batch_size", "training.rl.iterations",
                    "training.rl.prompt_batch_size", "training.rl.samples_per_prompt"):
            ref_val = _get_dotted(ref_cfg, key)
            for exp, cfg in resolved_cfgs.items():
                val = _get_dotted(cfg, key)
                if val != ref_val:
                    budget_problems.append({"experiment": exp, "problem": "training_budget_mismatch",
                                            "key": key, "expected": ref_val, "actual": val})

    if problems or budget_problems:
        status = "FAIL"
    elif missing:
        status = _status_for_missing(strict)
    else:
        status = "PASS"
    return {
        "status": status,
        "experiments": names,
        "expected_sft_count": expected_sft_count,
        "per_experiment": per_exp,
        "problems": problems,
        "training_budget_problems": budget_problems,
        "missing_artifacts": missing,
        "generated_at": _now(),
    }


# ---------------------------------------------------------------------------
# 03 §2/§7：终止类别区分（提前结束 / 缺证据结束 / 预算强制结束）
# ---------------------------------------------------------------------------

TERMINATION_CATEGORY_EARLY = "early_final"                  # 提前结束
TERMINATION_CATEGORY_MISSING_EVIDENCE = "missing_evidence_final"   # 缺证据结束
TERMINATION_CATEGORY_BUDGET = "budget_forced_final"          # 预算强制结束
TERMINATION_CATEGORY_OTHER = "other"                         # timeout/基础设施等（不硬塞进三类）

TERMINATION_CATEGORIES = (
    TERMINATION_CATEGORY_EARLY,
    TERMINATION_CATEGORY_MISSING_EVIDENCE,
    TERMINATION_CATEGORY_BUDGET,
    TERMINATION_CATEGORY_OTHER,
)


def _trajectory_messages(trajectory: Mapping[str, Any]) -> list[dict]:
    msgs = trajectory.get("messages") if isinstance(trajectory, Mapping) else None
    return [dict(m) for m in (msgs or [])]


def _is_budget_forced(trajectory: Mapping[str, Any]) -> bool:
    stats = dict(trajectory.get("stats") or {})
    return bool(stats.get("budget_forced_final")) or \
        str(stats.get("termination_reason") or "") == "budget_forced_final"


def _has_final_answer(trajectory: Mapping[str, Any]) -> bool:
    if trajectory.get("final_answer") is not None:
        return True
    return any(m.get("role") == "assistant" and not (m.get("tool_calls") or [])
               and str(m.get("content") or "").strip()
               for m in _trajectory_messages(trajectory))


def classify_final_category(
    trajectory: Mapping[str, Any],
    private_gold: Mapping[str, Any],
) -> dict[str, Any]:
    """终止三分（03 §2/§7）——区分三种结束方式：

    - ``early_final``（提前结束）：模型自主产出合法最终回答，且最终回答时 gold 支持事实
      **全部可见**。earliness 程度用 ``post_coverage_extra_rounds`` 刻画（=0 表示覆盖完整
      当轮即结束，>0 表示之后又做了若干决策轮才结束）。
    - ``missing_evidence_final``（缺证据结束）：模型自主产出最终回答，但 gold 支持事实
      未全部可见（即 03 §7 的 premature_final）。
    - ``budget_forced_final``（预算强制结束）：预算耗尽进入强制 final。
    - ``other``：episode_timeout/基础设施错误等无最终回答的结束（不硬塞进三类）。

    仅离线分析（private_gold 只进本 judge 层）；**不得**在线读取该分类控制 Agent。
    """
    msgs = _trajectory_messages(trajectory)
    budget_forced = _is_budget_forced(trajectory)
    stats = dict(trajectory.get("stats") or {})
    termination_reason = str(stats.get("termination_reason") or "")

    if not msgs:
        return {
            "category": TERMINATION_CATEGORY_OTHER,
            "natural_final": False,
            "budget_forced": budget_forced,
            "premature": False,
            "coverage": 0,
            "covered": [],
            "missing": [],
            "post_coverage_extra_rounds": 0,
            "assistant_turns": int(stats.get("assistant_turns") or 0),
            "atomic_calls": int(stats.get("atomic_calls") or 0),
            "reason": termination_reason or "trajectory_has_no_messages",
        }

    # 延迟 import：audit 不依赖 transforms 的导入时序
    from ..transforms.early_stop import (post_coverage_extra_rounds,
                                         premature_final, visible_gold_coverage)

    cov = visible_gold_coverage(msgs, dict(private_gold))
    missing_evidence = premature_final({"messages": msgs}, dict(private_gold))
    post_cov = post_coverage_extra_rounds(dict(trajectory), dict(private_gold))

    if budget_forced:
        category = TERMINATION_CATEGORY_BUDGET
        reason = termination_reason or "budget_forced_final"
    elif not _has_final_answer(trajectory):
        category = TERMINATION_CATEGORY_OTHER
        reason = termination_reason or "no_final_answer"
    elif missing_evidence:
        category = TERMINATION_CATEGORY_MISSING_EVIDENCE
        reason = "gold_support_not_all_visible_at_final"
    else:
        category = TERMINATION_CATEGORY_EARLY
        reason = "natural_final_with_full_gold_visibility"

    return {
        "category": category,
        "natural_final": (not budget_forced) and _has_final_answer(trajectory),
        "budget_forced": budget_forced,
        "premature": bool(missing_evidence and _has_final_answer(trajectory) and not budget_forced),
        "coverage": cov.coverage,
        "covered": [list(p) for p in cov.covered],
        "missing": [list(p) for p in cov.missing],
        "post_coverage_extra_rounds": int(post_cov),
        "assistant_turns": int(stats.get("assistant_turns") or 0),
        "atomic_calls": int(stats.get("atomic_calls") or 0),
        "reason": reason,
    }


def summarize_termination_categories(
    trajectories: Sequence[Mapping[str, Any]],
    labels: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    """批量终止分类 + 03 §7 比率：natural_final_rate / budget_forced_final_rate /
    premature_final_rate 与 post_coverage_extra_rounds 分布。labels 缺失的 query 如实跳过。"""
    counts = {c: 0 for c in TERMINATION_CATEGORIES}
    rows: list[dict] = []
    skipped: list[str] = []
    post_cov_vals: list[int] = []
    natural = 0
    budget_forced = 0
    premature = 0
    for traj in trajectories:
        qid = str(traj.get("query_id") or "")
        gold = labels.get(qid)
        if gold is None:
            skipped.append(qid)
            continue
        info = classify_final_category(traj, dict(gold))
        info["query_id"] = qid
        rows.append(info)
        counts[info["category"]] = counts.get(info["category"], 0) + 1
        natural += int(info["natural_final"])
        budget_forced += int(info["budget_forced"])
        premature += int(info["premature"])
        post_cov_vals.append(int(info["post_coverage_extra_rounds"]))
    n = len(rows)
    return {
        "n_trajectories": n,
        "n_skipped_missing_labels": len(skipped),
        "skipped_query_ids": skipped[:20],
        "category_counts": counts,
        "natural_final_rate": (natural / n) if n else 0.0,
        "budget_forced_final_rate": (budget_forced / n) if n else 0.0,
        "premature_final_rate": (premature / n) if n else 0.0,
        "post_coverage_extra_rounds_mean": (sum(post_cov_vals) / n) if n else 0.0,
        "post_coverage_extra_rounds_max": max(post_cov_vals) if post_cov_vals else 0,
        "rows": rows,
    }


def compare_termination_categories(
    b_trajectories: Sequence[Mapping[str, Any]],
    c_trajectories: Sequence[Mapping[str, Any]],
    labels: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    """03 §7 机制对照：同一 runtime 下 B vs C 的终止行为配对比较（时延差异来自学到的行为）。

    对共享 query 配对统计：C 决策轮数更少/相等/更多的题数、终止类别迁移矩阵、
    saved_decision_rounds 分布。缺失任一侧的 query 记入 unpaired。
    """
    from ..transforms.early_stop import post_coverage_extra_rounds

    b_by = {str(t.get("query_id") or ""): t for t in b_trajectories}
    c_by = {str(t.get("query_id") or ""): t for t in c_trajectories}
    shared = sorted(set(b_by) & set(c_by))
    transitions: dict[str, int] = {}
    c_fewer = c_equal = c_more = 0
    saved_rounds: list[int] = []
    per_query: list[dict] = []
    for qid in shared:
        gold = labels.get(qid)
        if gold is None:
            continue
        b_info = classify_final_category(b_by[qid], dict(gold))
        c_info = classify_final_category(c_by[qid], dict(gold))
        key = f"{b_info['category']}->{c_info['category']}"
        transitions[key] = transitions.get(key, 0) + 1
        delta = int(b_info["assistant_turns"]) - int(c_info["assistant_turns"])
        saved_rounds.append(delta)
        if delta > 0:
            c_fewer += 1
        elif delta == 0:
            c_equal += 1
        else:
            c_more += 1
        per_query.append({
            "query_id": qid,
            "b": {k: b_info[k] for k in ("category", "assistant_turns", "atomic_calls",
                                         "post_coverage_extra_rounds")},
            "c": {k: c_info[k] for k in ("category", "assistant_turns", "atomic_calls",
                                         "post_coverage_extra_rounds")},
            "delta_assistant_turns": delta,
        })
    n = len(per_query)
    return {
        "n_paired": n,
        "n_unpaired": len(set(b_by) ^ set(c_by)),
        "c_fewer_turns": c_fewer,
        "c_equal_turns": c_equal,
        "c_more_turns": c_more,
        "saved_decision_rounds_mean": (sum(saved_rounds) / n) if n else 0.0,
        "category_transitions": dict(sorted(transitions.items())),
        "per_query": per_query,
        "post_coverage_note": "post_coverage_extra_rounds 仅离线统计，不在线控制 Agent（03 §7）",
    }
