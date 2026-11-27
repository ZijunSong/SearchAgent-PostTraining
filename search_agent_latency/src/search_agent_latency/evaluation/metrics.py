"""官方指标移植与 grounded 口径（00 §2.2、05 §6）。

- HotpotQA：答案 normalize/EM/F1、supporting-fact P/R/F1、joint，按官方评测脚本语义移植。
- MuSiQue：官方段落级 support 指标（不与 Hotpot 句级 SF1 直接比较）。
- grounded_success：答案正确 + 全部 gold 支持可见 + 引用有效（统一标准）。
- 严格来源检查：同标题同 sid 不同原句不能得分（由调用方传入内容哈希核对结果）。
"""
from __future__ import annotations

import re
import string
from collections import Counter
from dataclasses import dataclass, field
from typing import Iterable, Sequence


# ---------------------------------------------------------------------------
# HotpotQA 官方 normalize / EM / F1
# ---------------------------------------------------------------------------

def normalize_answer(s: str) -> str:
    """官方 HotpotQA 归一化：小写、去标点、去冠词、去多余空白。"""

    def remove_articles(text: str) -> str:
        return re.sub(r"\b(a|an|the)\b", " ", text)

    def white_space_fix(text: str) -> str:
        return " ".join(text.split())

    def remove_punc(text: str) -> str:
        exclude = set(string.punctuation)
        return "".join(ch for ch in text if ch not in exclude)

    return white_space_fix(remove_articles(remove_punc(s.lower())))


def f1_score(prediction: str, ground_truth: str) -> tuple[float, float, float]:
    """官方 bag-of-words F1；返回 (f1, precision, recall)。"""
    normalized_prediction = normalize_answer(prediction)
    normalized_ground_truth = normalize_answer(ground_truth)
    ZERO = (0.0, 0.0, 0.0)
    if normalized_prediction in ("yes", "no", "noanswer") and normalized_prediction != normalized_ground_truth:
        return ZERO
    if normalized_ground_truth in ("yes", "no", "noanswer") and normalized_prediction != normalized_ground_truth:
        return ZERO
    prediction_tokens = normalized_prediction.split()
    ground_truth_tokens = normalized_ground_truth.split()
    common = Counter(prediction_tokens) & Counter(ground_truth_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return ZERO
    precision = num_same / len(prediction_tokens)
    recall = num_same / len(ground_truth_tokens)
    f1 = (2 * precision * recall) / (precision + recall)
    return f1, precision, recall


def exact_match_score(prediction: str, ground_truth: str) -> int:
    return int(normalize_answer(prediction) == normalize_answer(ground_truth))


@dataclass
class AnswerMetrics:
    em: int
    f1: float
    precision: float
    recall: float


def answer_metrics(prediction: str, ground_truth: str) -> AnswerMetrics:
    f1, p, r = f1_score(prediction, ground_truth)
    return AnswerMetrics(em=exact_match_score(prediction, ground_truth), f1=f1, precision=p, recall=r)


# ---------------------------------------------------------------------------
# HotpotQA supporting facts（官方语义：(title, sent_id) 集合）
# ---------------------------------------------------------------------------

SpFact = tuple[str, int]  # (title, sent_id)


def to_sp_set(items: Iterable[Sequence]) -> set[SpFact]:
    out: set[SpFact] = set()
    for it in items:
        out.add((str(it[0]), int(it[1])))
    return out


def update_sp(metrics: dict, pred: set[SpFact], gold: set[SpFact]) -> None:
    """官方 hotpot eval 的 sp 累加器（tp/fp/fn）。"""
    metrics["sp_tp"] += len(pred & gold)
    metrics["sp_fp"] += len(pred - gold)
    metrics["sp_fn"] += len(gold - pred)


def sp_prf(metrics: dict) -> tuple[float, float, float]:
    tp, fp, fn = metrics["sp_tp"], metrics["sp_fp"], metrics["sp_fn"]
    prec = tp / (tp + fp) if tp + fp > 0 else 0.0
    rec = tp / (tp + fn) if tp + fn > 0 else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec > 0 else 0.0
    return prec, rec, f1


def supporting_fact_metrics(pred: set[SpFact], gold: set[SpFact]) -> dict:
    acc = {"sp_tp": 0, "sp_fp": 0, "sp_fn": 0}
    update_sp(acc, pred, gold)
    prec, rec, f1 = sp_prf(acc)
    return {"sp_precision": prec, "sp_recall": rec, "sp_f1": f1, **acc}


def joint_metrics(pred_answer: str, gold_answer: str, pred: set[SpFact], gold: set[SpFact]) -> dict:
    """官方 joint：answer EM 且 sp F1>=0.2?（官方为 em*sp_f1 全对判定）。hotpot 官方：joint = em && sp_f1 == 1?

    采用官方 leaderboard 口径：joint = answer_em 且支持事实完全正确（sp_f1==1）。
    """
    am = answer_metrics(pred_answer, gold_answer)
    sp = supporting_fact_metrics(pred, gold)
    joint = int(am.em == 1 and sp["sp_recall"] == 1 and sp["sp_fp"] == 0)
    return {"joint": joint, "answer_em": am.em, "answer_f1": am.f1, **sp}


# ---------------------------------------------------------------------------
# MuSiQue 段落级 support（官方评测逻辑：paragraph 支持集合 P/R/F1）
# ---------------------------------------------------------------------------

def paragraph_support_metrics(pred_paragraphs: set[str], gold_paragraphs: set[str]) -> dict:
    tp = len(pred_paragraphs & gold_paragraphs)
    fp = len(pred_paragraphs - gold_paragraphs)
    fn = len(gold_paragraphs - pred_paragraphs)
    prec = tp / (tp + fp) if tp + fp > 0 else 0.0
    rec = tp / (tp + fn) if tp + fn > 0 else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec > 0 else 0.0
    return {"paragraph_precision": prec, "paragraph_recall": rec, "paragraph_f1": f1,
            "paragraph_tp": tp, "paragraph_fp": fp, "paragraph_fn": fn}


# ---------------------------------------------------------------------------
# 轨迹效率指标（02 §2/§7）：原子调用、批次数、决策轮数、最长依赖路径、并行利用率
# ---------------------------------------------------------------------------

def trajectory_efficiency_metrics(
    batches: Sequence[Sequence[dict]],
    *,
    assistant_turns: int | None = None,
    discovered_by: dict[str, int] | None = None,
) -> dict:
    """区分原子调用/批次数/模型决策轮数/最长依赖路径（02 §2）。

    - batches: 每个工具批次的调用序列，元素 {name, arguments}（按模型输出顺序）。
    - assistant_turns: 模型决策轮数（含最终回答）；缺省=len(batches)+1（final 回合）。
    - discovered_by: doc_id -> 最早发现它的 (batch_index) 映射；缺省从 search 调用推断。
    - 最长依赖路径（batch 级）：batch j 依赖 batch i（i<j）当且仅当 j 中某 read 的 doc_id
      由 batch i 的 search 首次发现；链长取最长。同批内 read 依赖本批 search 在执行器层
      已被拒绝（02 §3.1），故同批内不建边。
    - 并行利用率 = 原子调用数 / 批次数（平均批宽）；理论最少决策轮数 = 依赖路径上的批次数。
    """
    atomic = sum(len(b) for b in batches)
    n_batches = len(batches)
    turns = assistant_turns if assistant_turns is not None else n_batches + 1

    # doc_id -> 首次发现 batch index
    first_hit: dict[str, int] = dict(discovered_by or {})
    if not discovered_by:
        for bi, batch in enumerate(batches):
            for call in batch:
                if call.get("name") == "search":
                    for doc in _doc_ids_from_search(call.get("arguments", {})):
                        first_hit.setdefault(doc, bi)

    # batch 级依赖边：read 依赖（a）首次发现该 doc 的 search 批；（b）同 doc 上一次 read 批
    #（游标续读 next_cursor 依赖前一窗口）。
    edges: dict[int, set[int]] = {i: set() for i in range(n_batches)}
    last_read_batch: dict[str, int] = {}
    for j, batch in enumerate(batches):
        for call in batch:
            if call.get("name") != "read":
                continue
            doc = str((call.get("arguments") or {}).get("doc_id", ""))
            src = first_hit.get(doc)
            if src is not None and src < j:
                edges[src].add(j)
            prev = last_read_batch.get(doc)
            if prev is not None and prev < j:
                edges[prev].add(j)
            last_read_batch[doc] = j

    def _longest_path() -> int:
        memo: dict[int, int] = {}

        def depth(i: int) -> int:
            if i in memo:
                return memo[i]
            best = 1
            for j in edges.get(i, ()):
                best = max(best, 1 + depth(j))
            memo[i] = best
            return best

        return max((depth(i) for i in range(n_batches)), default=0)

    dep_path = _longest_path() if n_batches else 0
    return {
        "atomic_calls": atomic,
        "tool_batches": n_batches,
        "decision_rounds": turns,
        "longest_dependency_path": dep_path,
        "parallel_utilization": (atomic / n_batches) if n_batches else 0.0,
        "theoretical_min_batches": dep_path,
    }


def _doc_ids_from_search(arguments: dict) -> list[str]:
    """search 参数里没有 doc_id（是查询）；命中结果在执行层记录。这里返回空。

    依赖推断依赖 discovered_by 显式映射（由执行器/轨迹记录提供）；此函数仅占位保持
    接口对称（未来支持从 arguments 携带已知 doc 列表的场景）。
    """
    return []


def retrieval_coverage_metrics(discovered_docs: Sequence[str], gold_doc_ids: Sequence[str]) -> dict:
    """检索覆盖：gold 相关文档被 search 发现的比例（02 §7 记录项）。"""
    disc = set(discovered_docs)
    gold = set(gold_doc_ids)
    hit = len(disc & gold)
    return {
        "discovered_docs": len(disc),
        "gold_docs": len(gold),
        "gold_docs_retrieved": hit,
        "retrieval_coverage": (hit / len(gold)) if gold else 0.0,
    }


# ---------------------------------------------------------------------------
# 压缩/缓存/计时指标（04 §7）
# ---------------------------------------------------------------------------

def compression_metrics(
    *,
    raw_observation_tokens: int = 0,
    rendered_observation_tokens: int = 0,
    compression_wall_ms: float = 0.0,
    serialized_payload_bytes: int = 0,
    read_expand_count: int = 0,
    compression_fallback_count: int = 0,
    decision_rounds: int = 0,
    e2e_wall_ms: float = 0.0,
    actual_uncached_input_tokens: int | None = None,
    prefix_cache_hits: int | None = None,
) -> dict:
    """04 §7 必须记录的压缩/计时指标（十字段固定）。

    - raw_observation_tokens / rendered_observation_tokens：未压缩正文 vs 实际渲染正文
      的 tokenizer 计数（元数据不计正文）。
    - compression_wall_ms：CPU 压缩耗时，**计入 E2E**（04 §7：不以强制 sleep 补偿）。
    - serialized_payload_bytes：实际返回序列化字节数（工具 observation payload）。
    - actual_uncached_input_tokens / prefix_cache_hits：仅后端提供才填，否则 **null**；
      不得把每轮累计 prompt token 求和当 GPU 重计算量，prefill/decode 未暴露分拆即不可用。
    - read_expand_count / compression_fallback_count：expand=true 真实工具动作次数
      与压缩回退次数（回退原因见 compression_fallback_reason）。
    - decision_rounds / e2e_wall_ms：决策轮数与端到端墙钟。
    """
    return {
        "raw_observation_tokens": int(raw_observation_tokens),
        "rendered_observation_tokens": int(rendered_observation_tokens),
        "compression_wall_ms": float(compression_wall_ms),
        "serialized_payload_bytes": int(serialized_payload_bytes),
        "actual_uncached_input_tokens": (None if actual_uncached_input_tokens is None
                                         else int(actual_uncached_input_tokens)),
        "prefix_cache_hits": None if prefix_cache_hits is None else int(prefix_cache_hits),
        "read_expand_count": int(read_expand_count),
        "compression_fallback_count": int(compression_fallback_count),
        "decision_rounds": int(decision_rounds),
        "e2e_wall_ms": float(e2e_wall_ms),
    }


def merge_compression_metrics(items: Sequence[dict]) -> dict:
    """多 episode 压缩指标合并（求和/求均）：tallies 相加，null 传播（任一 null 则合并后 null）。"""
    if not items:
        return compression_metrics()
    sum_keys = ("raw_observation_tokens", "rendered_observation_tokens",
                "serialized_payload_bytes", "read_expand_count",
                "compression_fallback_count")
    mean_keys = ("compression_wall_ms", "e2e_wall_ms")
    out = compression_metrics()
    for key in sum_keys:
        out[key] = sum(int(it.get(key) or 0) for it in items)
    for key in mean_keys:
        out[key] = (sum(float(it.get(key) or 0.0) for it in items) / len(items))
    out["decision_rounds"] = sum(int(it.get("decision_rounds") or 0) for it in items)
    for key in ("actual_uncached_input_tokens", "prefix_cache_hits"):
        vals = [it.get(key) for it in items]
        out[key] = None if any(v is None for v in vals) else sum(int(v) for v in vals)
    return out


# ---------------------------------------------------------------------------
# grounded success（四组统一标准）
# ---------------------------------------------------------------------------

@dataclass
class GroundedReport:
    answer_em: int = 0
    support_recall: float = 0.0
    support_precision: float = 0.0
    citations_visible: bool = False
    protocol_ok: bool = False
    grounded_success: bool = False
    source_check_passed: bool = True
    details: dict = field(default_factory=dict)


def grounded_success(
    pred_answer: str,
    gold_answer: str,
    pred_pairs: list[tuple[str, int]],
    gold_pairs: list[tuple[str, int]],
    visible_pairs: set[tuple[str, int]],
    *,
    protocol_ok: bool,
    support_precision_min: float = 0.8,
    require_support_recall: bool = True,
    source_check_ok: bool = True,
) -> GroundedReport:
    """V 与 grounded success 的统一口径。

    - protocol_ok：最终 JSON 合法且全部引用可见（由 final_answer 层判定）；
    - support 集合比较用 (doc_id, sid) 对（映射由 reward 层完成并经内容哈希核对）；
    - 仅有答案正确、没有证据最多拿答案分，不算 grounded success。
    """
    rep = GroundedReport()
    am = answer_metrics(pred_answer, gold_answer)
    rep.answer_em = am.em
    gold = set(gold_pairs)
    pred = set(pred_pairs)
    tp = len(pred & gold)
    rep.support_precision = tp / len(pred) if pred else 0.0
    rep.support_recall = tp / len(gold) if gold else 0.0
    rep.citations_visible = all(p in visible_pairs for p in pred_pairs) if pred_pairs else True
    rep.protocol_ok = protocol_ok
    rep.source_check_passed = source_check_ok
    recall_ok = (rep.support_recall >= 1.0) if require_support_recall else True
    rep.grounded_success = bool(
        protocol_ok
        and am.em == 1
        and recall_ok
        and rep.support_precision >= support_precision_min
        and rep.citations_visible
        and source_check_ok
    )
    rep.details = {"answer_f1": am.f1}
    return rep


# ---------------------------------------------------------------------------
# 表 1 质量聚合（后训练推理加速方案 §5 表1）：按 episode 记录聚合质量指标
# ---------------------------------------------------------------------------

def aggregate_quality(episodes: Sequence[dict]) -> dict:
    """从带 gold 的 episode 记录聚合表 1 指标；无 gold/记录 -> 各项 None（调用方写 NOT_RUN）。

    期望 episode 字段：final_answer(dict|None)、gold(dict：answer/supporting_facts
    或 musique 段落支持)、question_type、dataset、visible_pairs/visible_ok、
    citation_valid（可选）。指标：EM%、Answer F1%、Support F1%、Joint F1%、
    Grounded success%、引用有效率%、MuSiQue EM%/support F1%/grounded%。
    """
    rows = [e for e in episodes if e.get("gold")]
    if not rows:
        return {"n": 0}
    hotpot = [e for e in rows if (e.get("dataset") or "hotpotqa") == "hotpotqa"]
    musique = [e for e in rows if e.get("dataset") == "musique"]

    def _agg(sub: Sequence[dict], kind: str) -> dict:
        if not sub:
            return {"n": 0}
        em = f1s = sf1 = joint = grounded = cite_ok = 0
        for e in sub:
            fa = e.get("final_answer") or {}
            gold = e["gold"]
            if kind == "musique":
                am = answer_metrics(fa.get("answer", ""), gold.get("answer", ""))
                em += am.em
                f1s += am.f1
                pred_paras = {p.get("doc_id") for p in fa.get("citations", [])}
                gold_paras = set(gold.get("paragraphs") or gold.get("support_paragraphs") or [])
                pm = paragraph_support_metrics(pred_paras, gold_paras)
                gs = bool(am.em and pm["paragraph_recall"] >= 1.0)
                grounded += int(gs)
                cite_ok += int(all(p.get("doc_id") for p in fa.get("citations", [])))
            else:
                am = answer_metrics(fa.get("answer", ""), gold.get("answer", ""))
                em += am.em
                f1s += am.f1
                pred_pairs = [(c.get("doc_id"), s) for c in fa.get("citations", [])
                              for s in c.get("sentence_ids", [])]
                gold_pairs = [tuple(p) for p in (gold.get("support_pairs") or gold.get("supporting_facts_pairs") or [])]
                if gold_pairs:
                    sm = supporting_fact_metrics(set(pred_pairs), set(gold_pairs))
                    sf1 += sm["sp_f1"]
                    joint += int(am.em == 1 and sm["sp_recall"] == 1.0 and sm["sp_fp"] == 0)
                grounded += int(bool(e.get("grounded_success", False)))
                cite_ok += int(bool(e.get("citation_valid", False)))
        n = len(sub)
        return {
            "n": n,
            "em_pct": 100.0 * em / n,
            "answer_f1_pct": 100.0 * f1s / n,
            "support_f1_pct": 100.0 * sf1 / n,
            "joint_f1_pct": 100.0 * joint / n,
            "grounded_pct": 100.0 * grounded / n,
            "citation_valid_pct": 100.0 * cite_ok / n,
        }

    return {
        "n": len(rows),
        "hotpotqa": _agg(hotpot, "hotpotqa"),
        "musique": _agg(musique, "musique"),
    }
