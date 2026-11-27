"""教师轨迹/示范数据结构与 CPU 侧筛选（01 §5.1）+ C 前缀试答预算/provenance/诊断集（03）。

真正的 GPU 教师 rollout（冻结 Qwen3.8-27B、temperature=0.7/top_p=0.8/top_k=20、
每题最多 4 条）不在本模块执行；本模块只做 CPU 侧筛选与登记：

合格标准（缺一不可）：
- 最终答案官方 EM=1（对 answer 与 answer_aliases 任一命中即算）；
- 全部 gold 支持句已被观察（含 MuSiQue 段落级 (doc_id, sid=0)）；
- 引用都可见（引用的每一对 (doc_id, sid) 均已观察）；
- support precision>=0.8 且 recall=1（引用集合 vs gold 支持集合）；
- 在 A/B/C/D 共同预算内（00 §6.2：12 原子调用 / 13 回合 / 每轮 512 / 全 episode 4096）。

每题按锁定顺序取第一条合格（selection=first_qualifying，不选最慢、不在末尾补无效搜索）；
lineage 记 teacher_revision / source_trajectory_id / seed / 采样参数。
输出 sft_selected_ids.json 与 selection_report.json（失败率与原因统计）。

C 前缀试答（03 §2/§4.2/§4.4）：
- ProbeBudget：**独立预算**——每候选前缀最多 2 次、每题最多 3 个候选（=最多 6 次试答）、
  答案上限 512 tokens。与 A 教师轨迹预算、episode 预算互不共享。
- ProbeRunLog：试答日志 provenance——trial input hash、实际完整 messages、采样配置、
  输出与评估结果逐条落盘（可审计后续信息是否混入）。
- build_diagnostic_set：03 §4.4 反例诊断集（5 类），只进诊断不进 SFT 正例。
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

from ..config import BUDGET_CONTRACT
from ..evaluation.metrics import answer_metrics
from ..utils.hashing import sha256_json
from ..utils.io import write_json

SELECTION_RULE = "first_qualifying"

REQUIRED_TRAJECTORY_FIELDS = (
    "trajectory_id",
    "query_id",
    "messages",
    "final_answer",
    "citations",
    "observed_pairs",
    "stats",
    "seed",
    "teacher_revision",
    "sampling",
)

SUPPORT_PRECISION_MIN_DEFAULT = 0.8


@dataclass
class TrajectoryQualification:
    ok: bool
    reasons: list[str] = field(default_factory=list)
    metrics: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# 外部轨迹 JSONL 接口
# ---------------------------------------------------------------------------

def load_trajectories(path: str | Path) -> list[dict]:
    """读取外部教师轨迹 JSONL（每行一条）。

    行结构（外部生成，GPU rollout 侧负责）：
      trajectory_id/query_id/messages/final_answer/citations/observed_pairs/stats/
      seed/teacher_revision/sampling[/candidate_index]
    JSON 解析失败报明确文件与行号；字段缺失不在加载期抛错，由筛选器计为 malformed。
    """
    p = Path(path)
    out: list[dict] = []

    with open(p, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise ValueError(f"{p}: line {i + 1}: invalid JSON ({e})") from e
    return out


def validate_trajectory_shape(traj: dict) -> list[str]:
    """结构校验，返回错误列表（空=通过）。"""
    errors: list[str] = []
    if not isinstance(traj, dict):
        return ["trajectory is not an object"]
    for fld in REQUIRED_TRAJECTORY_FIELDS:
        if fld not in traj:
            errors.append(f"missing field {fld}")
    if errors:
        return errors
    msgs = traj["messages"]
    if not isinstance(msgs, list) or not msgs:
        errors.append("messages must be a non-empty list")
    stats = traj["stats"]
    if not isinstance(stats, dict):
        errors.append("stats must be an object")
    else:
        for fld in ("atomic_calls", "assistant_turns", "generated_tokens", "max_tokens_per_turn"):
            if not isinstance(stats.get(fld), int) or isinstance(stats.get(fld), bool):
                errors.append(f"stats.{fld} must be int")
    citations = traj["citations"]
    if not isinstance(citations, list):
        errors.append("citations must be a list")
    else:
        for c in citations:
            if not isinstance(c, dict) or not isinstance(c.get("doc_id"), str) or not all(
                isinstance(s, int) and not isinstance(s, bool) for s in c.get("sentence_ids", [])
            ):
                errors.append("citation entries must be {doc_id, sentence_ids:[int]}")
                break
    observed = traj["observed_pairs"]
    if not isinstance(observed, list):
        errors.append("observed_pairs must be a list of [doc_id, sid]")
    return errors


def citation_pairs(traj: dict) -> list[tuple[str, int]]:
    out: list[tuple[str, int]] = []
    for c in traj["citations"]:
        for sid in c["sentence_ids"]:
            out.append((c["doc_id"], int(sid)))
    return out


def observed_pair_set(traj: dict) -> set[tuple[str, int]]:
    out: set[tuple[str, int]] = set()
    for item in traj["observed_pairs"]:
        out.add((str(item[0]), int(item[1])))
    return out


# ---------------------------------------------------------------------------
# 合格判定
# ---------------------------------------------------------------------------

def qualify_trajectory(
    traj: dict,
    gold: dict,
    budget: dict | None = None,
    *,
    support_precision_min: float = SUPPORT_PRECISION_MIN_DEFAULT,
) -> TrajectoryQualification:
    """按 01 §5.1 共同合格标准判定单条轨迹。reasons 列出全部未达标项。"""
    budget = dict(BUDGET_CONTRACT if budget is None else budget)
    shape_errors = validate_trajectory_shape(traj)
    if shape_errors:
        return TrajectoryQualification(False, [f"malformed:{e}" for e in shape_errors], {})

    reasons: list[str] = []
    metrics: dict = {}

    # EM=1（answer 或任一 alias）
    gold_answers = [gold.get("answer", "")] + list(gold.get("answer_aliases") or [])
    em = max(answer_metrics(str(traj["final_answer"]), str(a)).em for a in gold_answers)
    metrics["em"] = em
    if em != 1:
        reasons.append("em_not_1")

    observed = observed_pair_set(traj)
    gold_pairs = [(str(g["doc_id"]), int(g["sid"])) for g in gold.get("gold_support") or []]
    metrics["n_gold_support"] = len(gold_pairs)

    # 全部 gold 支持句已观察
    unseen_gold = [p for p in gold_pairs if p not in observed]
    if unseen_gold:
        reasons.append("gold_support_not_observed")
        metrics["unseen_gold_support"] = [list(p) for p in unseen_gold]

    # 引用可见
    cites = citation_pairs(traj)
    invisible = [p for p in cites if p not in observed]
    metrics["n_citations"] = len(cites)
    if invisible:
        reasons.append("citations_not_visible")
        metrics["invisible_citations"] = [list(p) for p in invisible]

    # support precision>=0.8 且 recall=1（引用集合 vs gold 支持集合）
    gold_set = set(gold_pairs)
    pred_set = set(cites)
    tp = len(pred_set & gold_set)
    precision = tp / len(pred_set) if pred_set else 0.0
    recall = tp / len(gold_set) if gold_set else 0.0
    metrics["support_precision"] = precision
    metrics["support_recall"] = recall
    if recall < 1.0:
        reasons.append("support_recall_lt_1")
    if precision < support_precision_min:
        reasons.append("support_precision_lt_min")

    # 共同预算内（00 §6.2）
    stats = traj["stats"]
    metrics.update(
        {
            "atomic_calls": stats.get("atomic_calls"),
            "assistant_turns": stats.get("assistant_turns"),
            "generated_tokens": stats.get("generated_tokens"),
            "max_tokens_per_turn": stats.get("max_tokens_per_turn"),
            "budget_forced_final": bool(stats.get("budget_forced_final", False)),
        }
    )
    over_budget = (
        int(stats["atomic_calls"]) > int(budget["max_atomic_calls"])
        or int(stats["assistant_turns"]) > int(budget["max_assistant_turns"])
        or int(stats["generated_tokens"]) > int(budget["max_generated_tokens_per_episode"])
        or int(stats["max_tokens_per_turn"]) > int(budget["max_new_tokens_per_turn"])
    )
    if over_budget:
        reasons.append("budget_exceeded")

    # 单回合多调用过滤（11-06 主表评测发现的训练问题）：01_A 契约 max_calls_per_turn=1，
    # 但教师轨迹 47% 含单回合双 tool_call，SFT 原样学习导致评测时模型输出双调用被
    # runner 可恢复反馈循环拒绝 → 预算耗尽 → too_many_calls_unrepaired 全灭。
    # 合格判定按契约严格过滤（整条轨迹排除——截断会破坏消息配对与观察链）。
    from ..protocols.messages import parse_tool_calls_qwen3_coder

    max_calls_per_turn = int(traj.get("agent_cfg", {}).get("max_calls_per_turn", 1))
    multi_call_turns = 0
    for msg in traj["messages"]:
        if msg.get("role") != "assistant":
            continue
        calls, _ = parse_tool_calls_qwen3_coder(msg.get("content") or "")
        if len(calls) > max_calls_per_turn:
            multi_call_turns += 1
    if multi_call_turns:
        reasons.append("multi_call_per_turn_violates_contract")
        metrics["multi_call_turns"] = multi_call_turns

    return TrajectoryQualification(ok=not reasons, reasons=reasons, metrics=metrics)


# ---------------------------------------------------------------------------
# lineage 与筛选
# ---------------------------------------------------------------------------

def build_lineage(traj: dict, teacher_cfg: dict | None = None) -> dict:
    """lineage：teacher_revision / source_trajectory_id / seed / 采样参数（01 §5.2）。"""
    sampling = dict(traj.get("sampling") or {})
    teacher_cfg = teacher_cfg or {}
    lineage = {
        "teacher_revision": traj.get("teacher_revision"),
        "source_trajectory_id": traj.get("trajectory_id"),
        "seed": traj.get("seed"),
        "temperature": sampling.get("temperature", teacher_cfg.get("temperature")),
        "top_p": sampling.get("top_p", teacher_cfg.get("top_p")),
        "top_k": sampling.get("top_k", teacher_cfg.get("top_k")),
        "max_trajectories_per_query": sampling.get(
            "max_trajectories_per_query", teacher_cfg.get("max_trajectories_per_query")
        ),
        "selection": SELECTION_RULE,
    }
    if traj.get("candidate_index") is not None:
        lineage["candidate_index"] = traj["candidate_index"]
    return lineage


def select_demonstrations(
    trajectories: Iterable[dict],
    labels: dict[str, dict],
    *,
    cfg: dict | None = None,
    out_dir: str | Path | None = None,
    target_count: int | None = None,
    budget: dict | None = None,
    support_precision_min: float = SUPPORT_PRECISION_MIN_DEFAULT,
) -> dict:
    """CPU 侧筛选：每题按锁定顺序取第一条合格，直到 target_count 个不同 query。

    写 out_dir/sft_selected_ids.json（锁定选择）与 out_dir/selection_report.json（失败率统计）。
    cfg 为 data 段（读 teacher 采样参数与 sft_selected 目标数）。
    """
    cfg = cfg or {}
    teacher_cfg = dict(cfg.get("teacher") or {})
    if target_count is None:
        target_count = int(cfg.get("sft_selected", 8192))

    traj_list = list(trajectories)
    # 锁定顺序：candidate_index 缺失时按文件行序；组内按该顺序取第一条合格
    order_index = {id(t): i for i, t in enumerate(traj_list)}

    def _locked_key(t: dict) -> tuple[int, int]:
        ci = t.get("candidate_index")
        ci_val = int(ci) if isinstance(ci, int) and not isinstance(ci, bool) else order_index[id(t)]
        return (ci_val, order_index[id(t)])

    by_query: dict[str, list[dict]] = {}
    query_order: list[str] = []
    for t in traj_list:
        qid = str(t.get("query_id", ""))
        if qid not in by_query:
            by_query[qid] = []
            query_order.append(qid)
        by_query[qid].append(t)

    reason_counts: dict[str, int] = {}
    per_query: dict[str, dict] = {}
    selected_query_ids: list[str] = []
    selected_lineage: dict[str, dict] = {}
    queries_without_qualifying: list[str] = []
    n_qualified_total = 0

    for qid in query_order:
        candidates = sorted(by_query[qid], key=_locked_key)
        gold = labels.get(qid)
        entry: dict[str, Any] = {
            "n_candidates": len(candidates),
            "n_qualified": 0,
            "selected_trajectory_id": None,
            "candidate_outcomes": [],
        }
        if gold is None:
            entry["error"] = "no_gold_label"
            reason_counts["no_gold_label"] = reason_counts.get("no_gold_label", 0) + len(candidates)
            per_query[qid] = entry
            queries_without_qualifying.append(qid)
            continue
        for traj in candidates:
            result = qualify_trajectory(
                traj, gold, budget=budget, support_precision_min=support_precision_min
            )
            outcome = {
                "trajectory_id": traj.get("trajectory_id"),
                "ok": result.ok,
                "reasons": result.reasons,
                "metrics": result.metrics,
            }
            entry["candidate_outcomes"].append(outcome)
            for reason in result.reasons:
                key = "malformed" if reason.startswith("malformed") else reason
                reason_counts[key] = reason_counts.get(key, 0) + 1
            if result.ok:
                entry["n_qualified"] += 1
                n_qualified_total += 1
                if entry["selected_trajectory_id"] is None:
                    entry["selected_trajectory_id"] = traj.get("trajectory_id")
                    entry["selected_lineage"] = build_lineage(traj, teacher_cfg)
        if entry["selected_trajectory_id"] is not None and len(selected_query_ids) < target_count:
            selected_query_ids.append(qid)
            selected_lineage[qid] = entry["selected_lineage"]
        elif entry["selected_trajectory_id"] is not None:
            entry["note"] = "qualified_but_over_target"
        else:
            queries_without_qualifying.append(qid)
        per_query[qid] = entry

    achieved = len(selected_query_ids)
    selected_ids_doc = {
        "selection_rule": SELECTION_RULE,
        "target": target_count,
        "achieved": achieved,
        "locked": True,
        "selected_query_ids": selected_query_ids,
        "lineage": selected_lineage,
        "teacher_sampling": {
            "temperature": teacher_cfg.get("temperature"),
            "top_p": teacher_cfg.get("top_p"),
            "top_k": teacher_cfg.get("top_k"),
            "max_trajectories_per_query": teacher_cfg.get("max_trajectories_per_query"),
        },
    }
    n_queries = len(query_order)
    report = {
        "n_trajectories": len(traj_list),
        "n_queries": n_queries,
        "n_qualified_trajectories": n_qualified_total,
        "n_selected_queries": achieved,
        "target": target_count,
        "shortfall": max(0, target_count - achieved),
        "failure_reasons": dict(sorted(reason_counts.items())),
        "failure_rate": (round(1.0 - n_qualified_total / len(traj_list), 6) if traj_list else None),
        "queries_without_qualifying": queries_without_qualifying,
        "n_queries_without_qualifying": len(queries_without_qualifying),
        "per_query": per_query,
        "budget": dict(BUDGET_CONTRACT if budget is None else budget),
        "support_precision_min": support_precision_min,
    }

    manifest = {
        "selection_rule": SELECTION_RULE,
        "target": target_count,
        "achieved": achieved,
        # selected_count：消费侧（pipeline.select_sft / cli select-sft）的判分键；
        # 与 achieved 同值，别名防键名漂移再把成功判成 PARTIAL/空跑。
        "selected_count": achieved,
        "n_queries": n_queries,
        "n_trajectories": len(traj_list),
        "n_qualified_trajectories": n_qualified_total,
        "failure_reasons": report["failure_reasons"],
        "queries_without_qualifying": len(queries_without_qualifying),
    }
    if out_dir is not None:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        write_json(out / "sft_selected_ids.json", selected_ids_doc)
        write_json(out / "selection_report.json", report)
        manifest["sft_selected_ids_path"] = str(out / "sft_selected_ids.json")
        manifest["selection_report_path"] = str(out / "selection_report.json")
    return manifest


# ---------------------------------------------------------------------------
# C 前缀试答：独立预算（03 §2/§4.2）
# ---------------------------------------------------------------------------

@dataclass
class ProbeBudget:
    """冻结教师前缀试答的**独立预算**（03 §4.2）。

    与 A 教师轨迹预算（00 §6.2：12 原子调用/4 候选轨迹）和 episode 预算互不共享：
    - 每个候选前缀最多 max_probes_per_prefix 次（默认 2，两个固定 seed 各 1 次）；
    - 每题最多 max_candidate_prefixes 个满足覆盖条件的候选前缀（默认 3）；
    - 合计每题最多 max_probes_per_query=6 次试答；短答案上限 max_answer_tokens=512 tokens。

    probe_counts 与 transforms.early_stop.probe_answer 共享（同一前缀哈希计数，
    不重复记账）。
    """

    max_probes_per_prefix: int = 2
    max_candidate_prefixes: int = 3
    max_answer_tokens: int = 512
    probe_counts: dict[str, int] = field(default_factory=dict)   # 前缀哈希 -> 已试答次数
    prefixes_probed: int = 0    # 已开始试答的不同候选前缀数
    trials_used: int = 0

    @property
    def max_probes_per_query(self) -> int:
        return int(self.max_probes_per_prefix) * int(self.max_candidate_prefixes)

    def remaining_trials(self) -> int:
        return max(0, self.max_probes_per_query - self.trials_used)

    def can_probe(self, prefix_key: str) -> tuple[bool, str]:
        """(allowed, reason)：三重上限——每前缀、每题候选前缀数、每题总试答数。"""
        used = int(self.probe_counts.get(prefix_key, 0))
        if used >= self.max_probes_per_prefix:
            return False, f"prefix_probe_limit:{used}/{self.max_probes_per_prefix}"
        if used == 0 and self.prefixes_probed >= self.max_candidate_prefixes:
            return False, f"candidate_prefix_limit:{self.prefixes_probed}/{self.max_candidate_prefixes}"
        if self.trials_used >= self.max_probes_per_query:
            return False, f"query_probe_limit:{self.trials_used}/{self.max_probes_per_query}"
        return True, ""

    def record_trial(self, prefix_key: str) -> None:
        """登记一次试答开始（per-prefix 计数由 probe_answer 借 probe_counts 递增）。"""
        if prefix_key not in self.probe_counts:
            self.probe_counts[prefix_key] = 0
            self.prefixes_probed += 1
        self.trials_used += 1

    def to_dict(self) -> dict:
        return {
            "max_probes_per_prefix": self.max_probes_per_prefix,
            "max_candidate_prefixes": self.max_candidate_prefixes,
            "max_answer_tokens": self.max_answer_tokens,
            "max_probes_per_query": self.max_probes_per_query,
            "prefixes_probed": self.prefixes_probed,
            "trials_used": self.trials_used,
            "remaining_trials": self.remaining_trials(),
            "probe_counts": dict(self.probe_counts),
        }


@dataclass
class ProbeRunLog:
    """试答日志（03 §4.2）：逐条保存 trial input hash、实际完整 messages、采样配置、
    输出与评估结果——用于审计是否有后续信息混入试答输入。"""

    trials: list[dict] = field(default_factory=list)

    def record(
        self,
        *,
        query_id: str,
        prefix_key: str,
        trial: Any,
        label: Any = None,
        prefix_index: int | None = None,
    ) -> dict:
        body = trial.to_dict() if hasattr(trial, "to_dict") else dict(trial)
        evaluation: dict = {}
        if label is not None:
            metrics = {m.get("seed"): m for m in getattr(label, "trial_metrics", [])}
            evaluation = dict(metrics.get(body.get("seed"), {}))
        if not isinstance(prefix_index, int) or isinstance(prefix_index, bool):
            prefix_index = None
        row = {
            "query_id": query_id,
            "prefix_index": prefix_index,
            "prefix_key": prefix_key,
            **body,
            "evaluation": evaluation,
        }
        self.trials.append(row)
        return row

    def write_jsonl(self, path: str | Path) -> dict:
        from ..utils.hashing import sha256_file

        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        write_json_rows = [json.dumps(r, ensure_ascii=False) for r in self.trials]
        with open(p, "w", encoding="utf-8") as f:
            for line in write_json_rows:
                f.write(line + "\n")
        return {"path": str(p), "rows": len(self.trials), "sha256": sha256_file(p)}


def run_prefix_probes(
    prefix: Any,
    private_gold: dict,
    frozen_teacher: Callable[..., str],
    *,
    budget: ProbeBudget,
    log: ProbeRunLog | None = None,
    query_id: str = "",
    counter: Any = None,
    seeds: Sequence[int] | None = None,
) -> tuple[list, Any]:
    """冻结教师前缀试答编排（03 §4.2）：独立预算内按固定 seed 试答 + 保守判定 + provenance 登记。

    只把真实前缀 messages 交给教师（不带后续/原最终答案/gold 支持句）；
    预算耗尽即停，不虚构结果。返回 (trials, StopLabel)。
    """
    from ..transforms.early_stop import FIXED_PROBE_SEEDS, judge_prefix, probe_answer

    msgs = [dict(m) for m in (prefix.messages if hasattr(prefix, "messages")
                              else (prefix["messages"] if isinstance(prefix, dict) else prefix))]
    prefix_key = sha256_json(msgs)
    trials: list = []
    for seed in (tuple(seeds) if seeds is not None else FIXED_PROBE_SEEDS):
        allowed, _reason = budget.can_probe(prefix_key)
        if not allowed:
            break
        budget.record_trial(prefix_key)
        trial = probe_answer(
            msgs, frozen_teacher, seed,
            counter=counter,
            max_answer_tokens=budget.max_answer_tokens,
            max_probes_per_prefix=budget.max_probes_per_prefix,
            probe_counts=budget.probe_counts,
        )
        trials.append(trial)
    label = judge_prefix(prefix, trials, private_gold)
    if log is not None:
        # 注意 getattr(list, "index") 会拿到 list.index 方法：只接受真实 int
        prefix_index = getattr(prefix, "index", None)
        if not isinstance(prefix_index, int) or isinstance(prefix_index, bool):
            prefix_index = getattr(prefix, "prefix_index", None)
            if not isinstance(prefix_index, int) or isinstance(prefix_index, bool):
                prefix_index = None
        for t in trials:
            log.record(query_id=query_id, prefix_key=prefix_key, trial=t,
                       label=label, prefix_index=prefix_index)
    return trials, label


# ---------------------------------------------------------------------------
# 03 §4.4 不充分前缀反例诊断集
# ---------------------------------------------------------------------------

DIAGNOSTIC_CATEGORIES = (
    "answer_correct_support_missing",    # 答案正确但支持事实缺失
    "one_hop_only_multihop_answer",      # 只有一跳证据却回答了多跳结论
    "comparison_missing_entity",         # 比较题缺少其中一个实体的材料
    "negation_or_time_uncovered",        # 否定/时间限定未被相关证据覆盖
    "probe_inconsistent",                # 多次试答不一致
)

# §4.4 第 4 类只能按题面关键词启发式检测（非语义完备）；如实标注检测方式
_NEGATION_TIME_PATTERN = re.compile(
    r"\b(not|never|no longer|neither|without|except|before|after|until|prior to"
    r"|first|last|earliest|latest|most recent|previous|following)\b",
    re.IGNORECASE)


def _as_dict_label(label: Any) -> dict:
    return label.to_dict() if hasattr(label, "to_dict") else dict(label or {})


def _as_trial_rows(trials: Iterable[Any]) -> list[dict]:
    out = []
    for t in trials:
        row = t.to_dict() if hasattr(t, "to_dict") else dict(t)
        out.append(row)
    return out


def _em_one(answer: str | None, private_gold: dict) -> int:
    golds = [str(private_gold.get("answer", ""))] + [str(a) for a in
                                                     (private_gold.get("answer_aliases") or [])]
    return max(answer_metrics(str(answer or ""), g).em for g in golds)


def _normalized_answer(answer: str | None) -> str:
    return " ".join(str(answer or "").lower().split())


def classify_diagnostic_case(
    query_id: str,
    private_gold: dict,
    label: Any,
    trials: Iterable[Any],
    *,
    question: str = "",
    prefix_index: int | None = None,
) -> list[dict]:
    """识别单题/单前缀的 03 §4.4 反例类别（可命中多类）。空列表 = 无反例。

    只做诊断登记；这些状态的 SFT 监督仍是 B 的合法继续动作（未达安全前缀的轨迹全保留），
    **不得**把错误答案当 SFT 正例。
    """
    lab = _as_dict_label(label)
    rows = _as_trial_rows(trials)
    gold_pairs = [(str(g["doc_id"]), int(g["sid"])) for g in private_gold.get("gold_support") or []]
    covered_pairs = {tuple(p) for p in (lab.get("covered") or [])}
    missing_pairs = {tuple(p) for p in (lab.get("missing") or [])}
    question = question or str(private_gold.get("question", ""))
    answers = [r.get("answer") for r in rows if not r.get("error")]
    em_any = any(_em_one(a, private_gold) == 1 for a in answers)

    cases: list[dict] = []

    def _add(category: str, detail: dict) -> None:
        cases.append({
            "query_id": query_id,
            "question": question,
            "category": category,
            "prefix_index": prefix_index,
            "safe_stop": bool(lab.get("safe_stop")),
            "coverage": lab.get("coverage"),
            "covered": sorted([list(p) for p in covered_pairs]),
            "missing": sorted([list(p) for p in missing_pairs]),
            "trial_answers": [{"seed": r.get("seed"), "answer": r.get("answer"),
                               "citations": r.get("citations"), "error": r.get("error")}
                              for r in rows],
            "label_reasons": list(lab.get("reasons") or []),
            "detail": detail,
        })

    # 1) 答案正确但支持事实缺失（或引用不合格）
    # citation_ok=None 表示轨迹级条目未做引用判定：只按覆盖缺失触发，不误报
    citation_ok_raw = lab.get("citation_ok")
    citation_bad = (citation_ok_raw is False)
    if em_any and (int(lab.get("coverage") or 0) != 1 or citation_bad):
        _add("answer_correct_support_missing", {
            "em_any": 1,
            "coverage": lab.get("coverage"),
            "citation_ok": citation_ok_raw,
        })

    # 2) 只有一跳证据却回答了多跳结论：gold>=2 句且只覆盖了严格一部分
    if em_any and len(gold_pairs) >= 2 and covered_pairs and len(covered_pairs) < len(gold_pairs):
        _add("one_hop_only_multihop_answer", {
            "n_gold_support": len(gold_pairs),
            "n_covered": len(covered_pairs),
        })

    # 3) 比较题缺少其中一个实体的材料
    gold_docs = {d for d, _ in gold_pairs}
    covered_docs = {d for d, _ in covered_pairs}
    if str(private_gold.get("type", "")) == "comparison" and gold_docs - covered_docs:
        _add("comparison_missing_entity", {
            "gold_doc_ids": sorted(gold_docs),
            "covered_doc_ids": sorted(covered_docs),
            "missing_doc_ids": sorted(gold_docs - covered_docs),
        })

    # 4) 否定/时间限定未被相关证据覆盖（题面关键词启发式）
    if int(lab.get("coverage") or 0) != 1 and _NEGATION_TIME_PATTERN.search(question):
        _add("negation_or_time_uncovered", {
            "detection": "question_keyword_heuristic",
            "matched": sorted({m.group(0).lower()
                               for m in _NEGATION_TIME_PATTERN.finditer(question)}),
        })

    # 5) 多次试答不一致（只看真实固定 seed 试答；轨迹终态行不混入本类）
    probe_answers = {_normalized_answer(r.get("answer"))
                     for r in rows
                     if not r.get("error") and isinstance(r.get("seed"), int)
                     and not isinstance(r.get("seed"), bool) and r.get("answer") is not None}
    if len(probe_answers) >= 2:
        _add("probe_inconsistent", {"distinct_answers": sorted(probe_answers)})

    return cases


def build_diagnostic_set(entries: Sequence[dict]) -> dict:
    """03 §4.4：反例诊断集（工程检查用；不进 SFT 正例，不是部署时的标签）。

    entries 元素：{query_id, private_gold, label, trials, question?, prefix_index?}。
    返回 {cases, counts, n_entries}。
    """
    cases: list[dict] = []
    for e in entries:
        cases.extend(classify_diagnostic_case(
            str(e.get("query_id", "")),
            dict(e.get("private_gold") or {}),
            e.get("label"),
            e.get("trials") or [],
            question=str(e.get("question", "")),
            prefix_index=e.get("prefix_index"),
        ))
    counts = {c: 0 for c in DIAGNOSTIC_CATEGORIES}
    for case in cases:
        counts[case["category"]] = counts.get(case["category"], 0) + 1
    return {
        "n_entries": len(entries),
        "n_cases": len(cases),
        "counts": counts,
        "cases": cases,
        "note": "03 §4.4 反例诊断集：只用于训练数据 QA；不作为 SFT 正例，不进部署输入",
    }


# ---------------------------------------------------------------------------
# D 环境重放与三条处理路径（04 §5）
# ---------------------------------------------------------------------------

D_TRANSFORM_PATHS = ("normal", "recovery", "conservative_expand")

# §5.1 参数来源检查关注的原子：实体（原文大写词）、数字/含数字标识符；普通词不检查
_ENTITY_ATOM_RE = re.compile(r"\b[A-Z][A-Za-z0-9_'-]+\b")
_DIGIT_ATOM_RE = re.compile(r"\d+")
_IDLIKE_ATOM_RE = re.compile(r"\b\w*\d\w*\b")


def _param_atoms(text: str) -> set[str]:
    """04 §5.1 关注的参数原子：实体名、数字与含数字标识符（小写归一）。"""
    atoms = {m.group(0).lower() for m in _ENTITY_ATOM_RE.finditer(text)}
    atoms |= set(_DIGIT_ATOM_RE.findall(text))
    atoms |= {m.group(0).lower() for m in _IDLIKE_ATOM_RE.finditer(text)}
    return atoms


def _message_text_atoms(messages: Sequence[dict]) -> set[str]:
    """上下文可见文本中的实体/数字原子（含工具 payload 文本）。"""
    out: set[str] = set()
    for m in messages:
        out |= _param_atoms(str(m.get("content") or ""))
    return out


def _raw_sentence_texts_from_payload(payload: str | dict) -> dict[int, str]:
    """标准窗口 raw_result 的句原文（sid -> text）。"""
    obj = json.loads(payload) if isinstance(payload, str) else payload
    out: dict[int, str] = {}
    for s in (obj or {}).get("sentences") or []:
        if isinstance(s, dict) and "sid" in s and s.get("text") is not None:
            out[int(s["sid"])] = str(s["text"])
    return out


def check_action_param_provenance(
    action: dict,
    *,
    removed_atoms: set[str],
    visible_messages: Sequence[dict],
    discovered_docs: set[str],
) -> dict:
    """04 §5.1 参数来源检查：被删掉且未在其他可见信息中出现的实体/数字/ID 不得沿用。

    - read 的 doc_id 必须已发现（search 结果里可见）；
    - query/其他字符串参数中的实体/数字原子，不得命中 removed_atoms
      （被压缩删掉且不在当前可见上下文的原子）；
    - 结构参数（start_sid/start_offset/top_k/expand 布尔）不做原子检查。
    """
    args = dict(action.get("arguments") or {})
    name = str(action.get("name") or "")
    visible_text = " ".join(str(m.get("content") or "") for m in visible_messages).lower()
    violations: list[dict] = []

    if name == "read":
        doc_id = str(args.get("doc_id", ""))
        if doc_id and doc_id not in discovered_docs:
            violations.append({"param": "doc_id", "value": doc_id,
                               "reason": "doc_not_discovered"})

    for key, val in args.items():
        if key in ("doc_id", "expand", "top_k", "start_sid", "start_offset"):
            continue
        if not isinstance(val, str):
            continue
        # 原子被删且在可见文本（不区分大小写、词边界）中不存在 => 不能沿用该目标（04 §5.1）
        bad = sorted(a for a in _param_atoms(val)
                     if a in removed_atoms
                     and not re.search(rf"\b{re.escape(a)}\b", visible_text))
        if bad:
            violations.append({"param": key, "value": val,
                               "reason": "uses_removed_atoms", "atoms": bad})
    return {"ok": not violations, "violations": violations}


def _render_read_for_d(
    raw_window: dict,
    *,
    public_question: str,
    originating_search_query: str,
    vis: Any,
    compression_config: dict | None,
    counter: Any,
    expand: bool,
):
    """统一 D renderer（04 §5.2：环境始终用 D renderer，expand 参数决定原文返回）。"""
    from ..transforms.compress import render_observation

    return render_observation(
        raw_window, public_question, originating_search_query,
        vis,
        compression_config,
        counter=counter,
        expand=expand,
    )


def _update_vis_from_payload(vis: Any, name: str, args: dict, payload: str) -> None:
    from ..transforms.parallelize import _update_visibility_from_payload

    _update_visibility_from_payload(vis, name, args, payload)


def _tool_call_records(messages: Sequence[dict]) -> list[tuple[int, dict]]:
    """(assistant 消息下标, call)：按轨迹顺序的全部工具动作。"""
    out: list[tuple[int, dict]] = []
    for i, m in enumerate(messages):
        if m.get("role") != "assistant":
            continue
        for tc in m.get("tool_calls") or []:
            fn = tc.get("function") or {}
            args = fn.get("arguments") or {}
            if isinstance(args, str):
                args = json.loads(args) if args else {}
            out.append((i, {"name": str(fn.get("name", "")), "arguments": dict(args),
                            "id": str(tc.get("id") or "")}))
    return out


def _tool_payloads_by_id(messages: Sequence[dict]) -> dict[str, str]:
    out: dict[str, str] = {}
    for m in messages:
        if m.get("role") == "tool" and m.get("tool_call_id"):
            out[str(m["tool_call_id"])] = str(m.get("content") or "")
    return out


@dataclass
class DTransformResult:
    """04 §5 单条 C→D 转换结果。path ∈ normal | recovery | conservative_expand。"""

    trajectory: dict
    path: str
    report: dict = field(default_factory=dict)


def _assemble_trajectory(
    *,
    query_id: str,
    system_msg: dict,
    user_msg: dict,
    rounds: list[tuple[dict, list[tuple[dict, str]]]],
    final_msg: dict,
    vis: Any,
    source: dict,
    path: str,
    extra_stats: dict | None = None,
) -> dict:
    """组装 D 轨迹（与 A/B/C 同构）。rounds: [(assistant_msg, [(call, payload)])]。"""
    msgs = [dict(system_msg), dict(user_msg)]
    atomic = 0
    for a_msg, pairs in rounds:
        msgs.append(dict(a_msg))
        for call, payload in pairs:
            atomic += 1
            msgs.append({"role": "tool", "content": payload,
                         "tool_call_id": str(call.get("id") or f"call_{atomic}")})
    msgs.append(dict(final_msg))
    turns = sum(1 for m in msgs if m.get("role") == "assistant")
    from ..utils.tokens import WordFallbackTokenCounter

    counter = WordFallbackTokenCounter()
    gen = sum(int(counter.count(str(m.get("content") or "")))
              for m in msgs if m.get("role") == "assistant")
    observed = sorted([list(p) for p in vis.visible_pairs()]) if vis is not None else []
    src_stats = dict(source.get("stats") or {})
    stats = {
        "atomic_calls": atomic,
        "assistant_turns": turns,
        "generated_tokens": gen,
        "max_tokens_per_turn": int(src_stats.get("max_tokens_per_turn", 512)),
        "budget_forced_final": False,
        "generated_tokens_basis": "word_fallback",
    }
    if extra_stats:
        stats.update(extra_stats)
    final_obj = {}
    try:
        final_obj = json.loads(str(final_msg.get("content") or "") or "{}")
    except json.JSONDecodeError:
        final_obj = {}
    return {
        "trajectory_id": f"d_{path}_{source.get('query_id', query_id)}"
                         f"_{sha256_json(msgs)[:8]}",
        "query_id": query_id,
        "messages": msgs,
        "final_answer": final_obj.get("answer", source.get("final_answer")),
        "citations": final_obj.get("citations", source.get("citations") or []),
        "observed_pairs": observed,
        "stats": stats,
        "seed": source.get("seed", 0),
        "teacher_revision": source.get("teacher_revision", "frozen_teacher"),
        "sampling": dict(source.get("sampling") or {}),
        "transform_provenance": {
            "transform": "c_to_d",
            "path": path,
            "source_trajectory_id": source.get("trajectory_id"),
        },
    }


def _replay_d(
    c_trajectory: dict,
    *,
    tool_env: Any,
    public_question: str,
    compression_config: dict | None,
    counter: Any,
    force_expand: bool,
) -> tuple[list[tuple[dict, list[tuple[dict, str]]]], Any, dict, list[dict]]:
    """把 C 轨迹的动作在 D 环境重放（force_expand=True 时 read 一律 expand=true）。

    raw_result 优先取 C 记录的原始返回（确定性同源），tool_env 提供时真实重新执行。
    返回 (rounds, vis, stats, step_checks)；step_checks 记录逐步 §5.1 来源检查。
    """
    from ..protocols.visibility import VisibilityState

    msgs = list(c_trajectory.get("messages") or [])
    payloads = _tool_payloads_by_id(msgs)
    vis = VisibilityState()
    rounds: list[tuple[dict, list[tuple[dict, str]]]] = []
    step_checks: list[dict] = []
    raw_atoms_seen: set[str] = set()
    n_expand = 0
    n_fallback = 0
    raw_tokens_total = 0
    rendered_tokens_total = 0
    compression_ms = 0.0
    i = 0
    current_round: tuple[dict, list[tuple[dict, str]]] | None = None
    current_src_idx = -1

    for a_idx, call in _tool_call_records(msgs):
        if a_idx != current_src_idx:
            a_msg = msgs[a_idx]
            if force_expand:
                # 路径 3：assistant 轮里 read 动作改写为合法 expand=true（模型可执行监督）
                a_msg = dict(a_msg)
                new_calls = []
                for tc in a_msg.get("tool_calls") or []:
                    fn = dict(tc.get("function") or {})
                    args_c = fn.get("arguments") or {}
                    if isinstance(args_c, str):
                        args_c = json.loads(args_c) if args_c else {}
                    args_c = dict(args_c)
                    if str(fn.get("name", "")) == "read":
                        args_c["expand"] = True
                    fn["arguments"] = args_c
                    new_calls.append({**tc, "function": fn})
                a_msg["tool_calls"] = new_calls
            current_round = (a_msg, [])
            rounds.append(current_round)
            current_src_idx = a_idx
        name, args = call["name"], dict(call["arguments"])
        expand = bool(args.get("expand", False)) or force_expand
        if expand and name == "read":
            n_expand += 1
        if force_expand and name == "read" and not bool(args.get("expand", False)):
            args = {**args, "expand": True}
            call = {**call, "arguments": args}

        # §5.1：动作参数来源检查（对被删原子）在执行前进行
        removed = raw_atoms_seen - _message_text_atoms(
            [m for m in msgs[:a_idx] if m.get("role") in ("system", "user")]
            + [mm for r in rounds for mm in
               [r[0]] + [{"role": "tool", "content": p} for _, p in r[1]]])
        check = check_action_param_provenance(
            {"name": name, "arguments": args},
            removed_atoms=removed,
            visible_messages=[m for m in msgs[:a_idx] if m.get("role") in ("system", "user")]
            + [mm for r in rounds for mm in
               [r[0]] + [{"role": "tool", "content": p} for _, p in r[1]]],
            discovered_docs=set(vis.discovered_docs),
        )
        step_checks.append({"action_index": len(step_checks), "name": name,
                            "arguments": args, **check})

        call_id = str(call.get("id") or "")
        if name == "search":
            if tool_env is not None:
                payload = tool_env.execute(name, args) if hasattr(tool_env, "execute") \
                    else getattr(tool_env, name)(**args)
                if not isinstance(payload, str):
                    payload = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
            else:
                payload = payloads.get(call_id, "")
                if not payload:
                    raise ValueError(f"C 轨迹缺 search 返回：{call_id}")
            _update_vis_from_payload(vis, name, args, payload)
        elif name == "read":
            if tool_env is not None:
                raw = tool_env.execute(name, args) if hasattr(tool_env, "execute") \
                    else getattr(tool_env, name)(**args)
                if isinstance(raw, str):
                    raw = json.loads(raw)
            else:
                raw = json.loads(payloads.get(call_id, "") or "{}")
            if not isinstance(raw, dict) or "sentences" not in raw:
                raise ValueError(f"C 轨迹缺 read 标准窗口：{call_id}")
            raw_atoms_seen |= _param_atoms(
                " ".join(_raw_sentence_texts_from_payload(raw).values()))
            origin = vis.document_query_origins.get(str(args.get("doc_id", "")), "")
            t0 = time.monotonic()
            obs = _render_read_for_d(
                raw, public_question=public_question, originating_search_query=origin,
                vis=vis, compression_config=compression_config, counter=counter,
                expand=expand)
            compression_ms += (time.monotonic() - t0) * 1000.0
            payload = obs.payload
            raw_tokens_total += int(obs.raw_tokens)
            rendered_tokens_total += int(obs.visible_tokens)
            if (obs.compression_meta or {}).get("compression_fallback_reason"):
                n_fallback += 1
            _update_vis_from_payload(vis, name, args, payload)
        else:
            raise ValueError(f"unknown tool {name!r}")
        current_round[1].append((call, payload))

    stats = {"read_expand_count": n_expand, "compression_fallback_count": n_fallback,
             "raw_observation_tokens": raw_tokens_total,
             "rendered_observation_tokens": rendered_tokens_total,
             "compression_wall_ms": round(compression_ms, 3)}
    return rounds, vis, stats, step_checks


def _final_citations_visible(final_msg: dict, vis: Any) -> tuple[bool, list]:
    """04 §5.1：最终答案引用的每个句子必须实际可见。"""
    from ..protocols.final_answer import parse_final_answer

    parsed = parse_final_answer(str(final_msg.get("content") or ""))
    if not parsed.ok or parsed.final is None:
        return False, [{"reason": "final_unparseable"}]
    visible = vis.visible_pairs()
    missing = []
    for c in parsed.final.citations:
        for sid in c.sentence_ids:
            if (c.doc_id, int(sid)) not in visible:
                missing.append([c.doc_id, int(sid)])
    return (not missing), [{"reason": "citation_not_visible", "pairs": missing}] if missing else []


def transform_c_to_d(
    c_trajectory: dict,
    *,
    tool_env: Any = None,
    frozen_teacher: Callable[..., str] | None = None,
    private_gold: dict | None = None,
    compression_config: dict | None = None,
    counter: Any = None,
    max_resamples: int = 2,
    max_teacher_turns: int = 12,
    budget: dict | None = None,
) -> DTransformResult:
    """04 §5 单条 C→D：D 环境逐步重放 + 固定顺序三路径。

    1) 正常压缩路径：参数来源与最终引用可见性均通过 -> 保留 C 动作/最终回答，只替换真实观察；
    2) 压缩后恢复路径：冻结教师只看 D 前缀继续（search/read/expand），最多 max_resamples=2
       次重采样，按共同质量标准（qualify_trajectory）过滤；教师不看原 C 后缀与 gold；
    3) 保守原文动作路径：C 的 read 改为合法 expand=true 重放并验证（预算不增、无旁路开关）。
    仍失败如实报 FAIL（按规格应为模板/重放 bug，修复后继续）。
    """
    if counter is None:
        from ..utils.tokens import WordFallbackTokenCounter
        counter = WordFallbackTokenCounter()
    msgs = list(c_trajectory.get("messages") or [])
    system_msg = next((m for m in msgs if m.get("role") == "system"), {"role": "system",
                                                                     "content": "sys"})
    user_msg = next((m for m in msgs if m.get("role") == "user"), {"role": "user", "content": ""})
    final_msg = next((m for m in reversed(msgs)
                      if m.get("role") == "assistant" and not (m.get("tool_calls") or [])
                      and str(m.get("content") or "").strip()), {"role": "assistant",
                                                                 "content": "{}",
                                                                 "tool_calls": []})
    public_question = str(user_msg.get("content") or "")
    qid = str(c_trajectory.get("query_id", ""))
    report: dict = {"query_id": qid, "transform": "c_to_d", "path": None,
                    "recovery_attempts": 0, "reject_reasons": []}

    # ---- 路径 1：正常压缩 ----
    try:
        rounds, vis, stats, step_checks = _replay_d(
            c_trajectory, tool_env=tool_env, public_question=public_question,
            compression_config=compression_config, counter=counter, force_expand=False)
        report["step_checks"] = step_checks
        report.update(stats)
        prov_ok = all(c["ok"] for c in step_checks)
        cites_ok, cites_detail = _final_citations_visible(final_msg, vis)
        report["final_citations_ok"] = cites_ok
        if prov_ok and cites_ok:
            traj = _assemble_trajectory(
                query_id=qid, system_msg=system_msg, user_msg=user_msg, rounds=rounds,
                final_msg=final_msg, vis=vis, source=c_trajectory, path="normal",
                extra_stats=stats)
            report["path"] = "normal"
            return DTransformResult(trajectory=traj, path="normal", report=report)
        if not prov_ok:
            report["reject_reasons"].append("param_provenance_violation")
        if not cites_ok:
            report["reject_reasons"].append("final_citations_not_visible")
            report["citation_detail"] = cites_detail
    except Exception as e:  # noqa: BLE001
        report["reject_reasons"].append(f"replay_error:{type(e).__name__}:{e}")

    # ---- 路径 2：压缩后恢复（冻结教师续写，≤2 次重采样）----
    prefix_rounds: list[tuple[dict, list[tuple[dict, str]]]] = []
    prefix_traj_msgs = [system_msg, user_msg]
    try:
        rounds, vis, stats, step_checks = _replay_d(
            c_trajectory, tool_env=tool_env, public_question=public_question,
            compression_config=compression_config, counter=counter, force_expand=False)
        # 失败动作所在整轮及之后舍弃（批次是原子助手轮，不能半批保留）
        action_to_round: dict[int, int] = {}
        k = 0
        for ri, (_a, pairs) in enumerate(rounds):
            for _ in pairs:
                action_to_round[k] = ri
                k += 1
        first_bad = next((c["action_index"] for c in step_checks if not c["ok"]), None)
        if first_bad is None and not report.get("final_citations_ok", True):
            first_bad = k  # 引用失败：整段动作保留，教师只需重写最终回答
        cut = len(rounds) if first_bad is None else action_to_round.get(first_bad, len(rounds))
        prefix_rounds = rounds[:cut]
        for a_msg, pairs in prefix_rounds:
            prefix_traj_msgs.append(a_msg)
            for call, payload in pairs:
                prefix_traj_msgs.append({"role": "tool", "content": payload,
                                         "tool_call_id": str(call.get("id") or "")})
    except Exception as e:  # noqa: BLE001
        report["reject_reasons"].append(f"prefix_build_error:{type(e).__name__}:{e}")

    if frozen_teacher is not None and tool_env is not None and private_gold is not None:
        from ..protocols.final_answer import parse_final_answer
        from ..protocols.messages import split_assistant_response
        from ..protocols.visibility import VisibilityState

        for attempt in range(1, int(max_resamples) + 1):
            report["recovery_attempts"] = attempt
            attempt_msgs = [dict(m) for m in prefix_traj_msgs]
            vis_r = VisibilityState()
            for a_msg, pairs in prefix_rounds:
                for call, payload in pairs:
                    _update_vis_from_payload(vis_r, call["name"], call["arguments"], payload)
            rounds_r = list(prefix_rounds)
            finals: list[dict] = []
            ok_attempt = False
            for turn in range(int(max_teacher_turns)):
                try:
                    text = str(frozen_teacher(attempt_msgs, seed=101 + attempt,
                                              max_tokens=512))
                except TypeError:
                    text = str(frozen_teacher(attempt_msgs))
                _preamble, calls, parse_errors, is_final = split_assistant_response(text)
                if is_final or not calls:
                    parsed = parse_final_answer(text)
                    if parsed.ok and parsed.final is not None:
                        finals.append({"role": "assistant", "content": text, "tool_calls": []})
                        ok_attempt = True
                        break
                    if parse_errors or not calls:
                        break  # 本轮尝试失败 -> 下一次重采样
                pairs: list[tuple[dict, str]] = []
                a_msg = {"role": "assistant", "content": "",
                         "tool_calls": [{"type": "function",
                                         "id": f"call_r{attempt}_{turn}_{k}",
                                         "function": {"name": c.name,
                                                      "arguments": dict(c.arguments)}}
                                        for k, c in enumerate(calls)]}
                for k, c in enumerate(calls):
                    args = dict(c.arguments)
                    try:
                        payload = (tool_env.execute(c.name, args)
                                   if hasattr(tool_env, "execute")
                                   else getattr(tool_env, c.name)(**args))
                        if not isinstance(payload, str):
                            payload = json.dumps(payload, ensure_ascii=False,
                                                 separators=(",", ":"))
                    except Exception:  # noqa: BLE001
                        payload = json.dumps({"error": {"code": "tool_failure"}},
                                             separators=(",", ":"))
                    call_rec = {"name": c.name, "arguments": args,
                                "id": f"call_r{attempt}_{turn}_{k}"}
                    if c.name == "read":
                        raw = json.loads(payload) if isinstance(payload, str) else payload
                        if isinstance(raw, dict) and "sentences" in raw:
                            origin = vis_r.document_query_origins.get(
                                str(args.get("doc_id", "")), "")
                            obs = _render_read_for_d(
                                raw, public_question=public_question,
                                originating_search_query=origin, vis=vis_r,
                                compression_config=compression_config, counter=counter,
                                expand=bool(args.get("expand", False)))
                            payload = obs.payload
                    _update_vis_from_payload(vis_r, c.name, args, payload)
                    pairs.append((call_rec, payload))
                rounds_r.append((a_msg, pairs))
                attempt_msgs.append(a_msg)
                for call_rec, payload in pairs:
                    attempt_msgs.append({"role": "tool", "content": payload,
                                         "tool_call_id": str(call_rec["id"])})
            if ok_attempt and finals:
                traj = _assemble_trajectory(
                    query_id=qid, system_msg=system_msg, user_msg=user_msg,
                    rounds=rounds_r, final_msg=finals[-1], vis=vis_r, source=c_trajectory,
                    path="recovery", extra_stats=stats)
                qual = qualify_trajectory(traj, dict(private_gold),
                                          budget=dict(BUDGET_CONTRACT if budget is None
                                                      else budget))
                report["recovery_quality"] = {"ok": qual.ok, "reasons": qual.reasons,
                                              "metrics": qual.metrics}
                if qual.ok:
                    report["path"] = "recovery"
                    return DTransformResult(trajectory=traj, path="recovery", report=report)

    # ---- 路径 3：保守原文动作（read -> expand=true，预算不增）----
    try:
        rounds, vis, stats, step_checks = _replay_d(
            c_trajectory, tool_env=tool_env, public_question=public_question,
            compression_config=compression_config, counter=counter, force_expand=True)
        report["conservative_step_checks"] = step_checks
        prov_ok = all(c["ok"] for c in step_checks)
        cites_ok, cites_detail = _final_citations_visible(final_msg, vis)
        if prov_ok and cites_ok:
            traj = _assemble_trajectory(
                query_id=qid, system_msg=system_msg, user_msg=user_msg, rounds=rounds,
                final_msg=final_msg, vis=vis, source=c_trajectory,
                path="conservative_expand", extra_stats=stats)
            # 预算不增：原子调用数不得超过原 C 轨迹
            src_atomic = int((c_trajectory.get("stats") or {}).get("atomic_calls") or 0)
            if src_atomic and traj["stats"]["atomic_calls"] > src_atomic:
                report["reject_reasons"].append("conservative_budget_exceeded")
            else:
                report.update(stats)   # 保守路径的 expand 计数/压缩统计以最终轨迹为准
                report["path"] = "conservative_expand"
                report["conservative_note"] = (
                    "expand=true 真实工具动作回原文；削弱压缩率，比例在数据集层报告")
                return DTransformResult(trajectory=traj, path="conservative_expand",
                                        report=report)
        report["reject_reasons"].append("conservative_still_invalid")
    except Exception as e:  # noqa: BLE001
        report["reject_reasons"].append(f"conservative_error:{type(e).__name__}:{e}")

    report["path"] = "FAILED"
    return DTransformResult(trajectory=dict(c_trajectory), path="FAILED", report=report)


# ---------------------------------------------------------------------------
# 04 §9 strict-visibility 审计（D 行 vs C 行逐项核对）
# ---------------------------------------------------------------------------

def audit_transformed_visibility(c_row: dict, d_row: dict, report: dict) -> dict:
    """04 §9 验收 1/2/4/6/8 的逐条审计（strict-visibility 用）。

    - citation 反查：D 最终引用的每对 (doc_id, sid) 在 D 观察里可见且原文逐字来自 raw；
    - expand 逐字：expand=true 的 read payload 与 C 同动作 payload 逐字一致；
    - 删除句不误计可见：被压缩省略的句对不得出现在 D observed_pairs（除非此前已可见）；
    - 预算不增：D 原子调用数 <= C；
    - 输出协议一致：final answer 与 citations 结构/内容与 C 相同（三路径都不改 final 格式）。
    """
    problems: list[str] = []

    # 输出协议一致
    if d_row.get("final_answer") != c_row.get("final_answer"):
        problems.append("final_answer_changed")
    if d_row.get("citations") != c_row.get("citations"):
        problems.append("citations_changed")

    # 预算不增
    c_atomic = int((c_row.get("stats") or {}).get("atomic_calls") or 0)
    d_atomic = int((d_row.get("stats") or {}).get("atomic_calls") or 0)
    if c_atomic and d_atomic > c_atomic:
        problems.append("atomic_calls_increased")

    c_payloads = _tool_payloads_by_id(c_row.get("messages") or [])
    c_calls = {str(call.get("id") or ""): call
               for _i, call in _tool_call_records(c_row.get("messages") or [])}

    # expand 逐字一致 + 逐字反查 + 删除句可见性
    d_msgs = d_row.get("messages") or []
    visible_pairs: set[tuple[str, int]] = set()
    raw_texts: dict[tuple[str, int], str] = {}
    for m in d_msgs:
        if m.get("role") != "tool":
            continue
        call_id = str(m.get("tool_call_id") or "")
        call = c_calls.get(call_id)
        payload = str(m.get("content") or "")
        if call and call["name"] == "read" and bool((call.get("arguments") or {}).get("expand")):
            if payload != c_payloads.get(call_id, ""):
                problems.append(f"expand_payload_not_verbatim:{call_id}")
        try:
            obj = json.loads(payload)
        except json.JSONDecodeError:
            continue
        for s in obj.get("sentences") or []:
            if not isinstance(s, dict) or "start_offset" not in s:
                continue
            key = (str(obj.get("doc_id", "")), int(s["sid"]))
            if s.get("is_complete"):
                visible_pairs.add(key)
        # raw 原文登记（C 同动作的 raw 窗口）用于逐字反查
        if call and call["name"] == "read":
            try:
                raw = json.loads(c_payloads.get(call_id, "") or "{}")
                for s in raw.get("sentences") or []:
                    if isinstance(s, dict) and "sid" in s:
                        raw_texts[(str(raw.get("doc_id", "")), int(s["sid"]))] = str(s.get("text", ""))
            except json.JSONDecodeError:
                pass

    # citation 反查：可见 + 原文逐字
    for c in d_row.get("citations") or []:
        for sid in c.get("sentence_ids") or []:
            pair = (str(c.get("doc_id")), int(sid))
            if pair not in visible_pairs:
                problems.append(f"citation_not_visible:{pair[0]}#{pair[1]}")
            else:
                for m in d_msgs:
                    if m.get("role") != "tool":
                        continue
                    try:
                        obj = json.loads(str(m.get("content") or ""))
                    except json.JSONDecodeError:
                        continue
                    if str(obj.get("doc_id", "")) != pair[0]:
                        continue
                    for s in obj.get("sentences") or []:
                        if isinstance(s, dict) and int(s.get("sid", -1)) == pair[1] \
                                and "start_offset" in s:
                            raw_text = raw_texts.get(pair, "")
                            if raw_text and str(s.get("text", "")) != raw_text:
                                problems.append(f"citation_text_not_verbatim:{pair[0]}#{pair[1]}")

    # 删除句不误计可见：observed_pairs 中每对都必须真在 D 观察里完整出现
    for item in d_row.get("observed_pairs") or []:
        pair = (str(item[0]), int(item[1]))
        if pair not in visible_pairs:
            problems.append(f"observed_pair_not_actually_visible:{pair[0]}#{pair[1]}")

    return {"query_id": d_row.get("query_id"), "path": report.get("path"),
            "status": "PASS" if not problems else "FAIL", "problems": problems}


# ---------------------------------------------------------------------------
# 04 §6：训练上下文只含 rendered observation
# ---------------------------------------------------------------------------

_RAW_FIELD_BANS = ("raw_result", "raw_window", "raw_payload")


def assert_rendered_only_rows(rows: Sequence[dict]) -> dict:
    """04 §6 契约：RL/SFT 训练行只含渲染后的 observation。

    raw_result 可留在旁路诊断记录，但**不得**被 dataset collator 再拼回训练上下文；
    tool 消息文本里不得携带 raw_result/raw_window 字段。返回 {"status", "problems"}。
    """
    problems: list[str] = []

    def _scan(obj: Any, path: str) -> None:
        if isinstance(obj, dict):
            for k, v in obj.items():
                if str(k).lower() in _RAW_FIELD_BANS:
                    problems.append(f"{path}.{k}: raw 字段不得进训练行（04 §6）")
                _scan(v, f"{path}.{k}")
        elif isinstance(obj, list):
            for i, v in enumerate(obj):
                _scan(v, f"{path}[{i}]")
        elif isinstance(obj, str):
            low = obj.lower()
            for banned in _RAW_FIELD_BANS:
                if f'"{banned}"' in low:
                    problems.append(f"{path}: 工具文本携带 {banned}（04 §6）")

    for n, row in enumerate(rows):
        _scan(row, f"rows[{n}]")
    return {"status": "PASS" if not problems else "FAIL", "problems": problems[:20]}
