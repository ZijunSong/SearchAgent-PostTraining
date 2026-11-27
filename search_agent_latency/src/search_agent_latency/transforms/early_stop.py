"""transforms/early_stop.py —— 实验 C：B→C 证据充分终止学习（03 §2-§6）。

契约要点（03）：
- 前缀只在**工具批次完整结束后**切分；排除 budget-forced-final / 未修复解析错误 / token 超限 /
  上下文不透明截断的候选（03 §4.1）。
- 充分性（03 §3，保守操作定义）：
    safe_stop(h) = coverage(h) && answer_ok(h) && citation_ok(h) && stable(h)
  coverage：gold 支持句全部**完整**出现；answer_ok：冻结教师只看此前缀的短答案过官方 EM；
  citation_ok：引用内容可见、support recall=1、precision>=0.8、无伪造引用；
  stable：两个**固定**采样 seed 的试答都满足答案与引用要求。
- 冻结教师试答（03 §4.2）：只收真实前缀，不收后续部分/原最终答案/gold 支持句；
  每前缀最多 2 次、每题最多 3 个满足覆盖条件的候选前缀、答案上限 512 tokens；
  保存 trial input hash、完整 messages、采样配置、输出与评估结果。
- 主 SFT 一题一条（03 §4.3）：25% anchor 由 hash(query_id+transform_seed) 预先固定；
  其余取最早 safe_stop 前缀；无实际减少则 no-op 保留 B；无安全前缀或任何失败保留 B 轨迹。
- private_gold 仅离线 judge；训练输入/executor/parser/renderer 不接收（03 §2）。
- 反事实标签泄漏审计：03 §6 八条检查函数化（audit_no_leakage 及 check_*）。
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Sequence

from ..evaluation.metrics import answer_metrics
from ..protocols.final_answer import parse_final_answer
from ..protocols.visibility import covers_full, merge_intervals
from ..utils.hashing import sha256_json
from ..utils.tokens import WordFallbackTokenCounter

# 两个固定采样 seed（03 §3 stable 判定；预登记后不得按 test 收益调整）
FIXED_PROBE_SEEDS = (101, 202)
# 03 §4.2 预算
MAX_PROBES_PER_PREFIX = 2
MAX_CANDIDATE_PREFIXES = 3
MAX_ANSWER_TOKENS = 512
# 03 §4.3 anchor 比例（预登记固定）
ANCHOR_MOD = 4          # hash % 4 == 0 -> anchor（25%）
DEFAULT_TRANSFORM_SEED = 20261027
SUPPORT_PRECISION_MIN = 0.8


# ---------------------------------------------------------------------------
# 小工具
# ---------------------------------------------------------------------------

def _tool_calls_of(msg: dict) -> list[dict]:
    out = []
    for i, tc in enumerate(msg.get("tool_calls") or []):
        fn = tc.get("function") or {}
        args = fn.get("arguments") or {}
        if isinstance(args, str):
            args = json.loads(args) if args else {}
        out.append({"name": str(fn.get("name", "")), "arguments": dict(args),
                    "id": str(tc.get("id") or f"call_{i}")})
    return out


def _gold_support_pairs(private_gold: dict) -> list[tuple[str, int]]:
    out: list[tuple[str, int]] = []
    for item in private_gold.get("gold_support") or []:
        if isinstance(item, dict):
            out.append((str(item["doc_id"]), int(item["sid"])))
        else:
            out.append((str(item[0]), int(item[1])))
    return out


def _gold_sentence_lengths(private_gold: dict) -> dict[tuple[str, int], int]:
    raw = private_gold.get("sentence_lengths") or {}
    out: dict[tuple[str, int], int] = {}
    for k, v in raw.items():
        if isinstance(k, str) and "#" in k:
            doc_id, _, sid = k.rpartition("#")
            out[(doc_id, int(sid))] = int(v)
        elif isinstance(k, (list, tuple)):
            out[(str(k[0]), int(k[1]))] = int(v)
    return out


def _prefix_visibility(prefix_messages: Sequence[dict]) -> tuple[set[str], set[tuple[str, int]], dict]:
    """从工具消息重建可见性：(discovered_docs, 完整可见句对, 片段区间)。

    - 只按**实际返回内容**计证据；search 预览不算完整句；
    - 整句可见判定：片段 is_complete，或（句长已知时）片段区间并集覆盖 [0, len)；
      只呈现一半句子不得计为已完整可见（03 §6 检查 4）。
    """
    discovered: set[str] = set()
    intervals: dict[tuple[str, int], list[tuple[int, int]]] = {}
    complete: set[tuple[str, int]] = set()
    for msg in prefix_messages:
        if msg.get("role") != "tool":
            continue
        try:
            obj = json.loads(msg.get("content") or "")
        except json.JSONDecodeError:
            continue
        if not isinstance(obj, dict):
            continue
        results = obj.get("results")
        if isinstance(results, list):
            for r in results:
                if isinstance(r, dict) and r.get("doc_id"):
                    discovered.add(str(r["doc_id"]))
            continue
        doc_id = str(obj.get("doc_id") or "")
        if not doc_id:
            continue
        discovered.add(doc_id)
        for s in obj.get("sentences") or []:
            if not isinstance(s, dict) or "start_offset" not in s:
                continue  # 去重短引用等非原文条目不新增可见性
            key = (doc_id, int(s["sid"]))
            a, b = int(s["start_offset"]), int(s["end_offset"])
            intervals.setdefault(key, []).append((a, b))
            intervals[key] = merge_intervals(intervals[key])
            if s.get("is_complete"):
                complete.add(key)
    return discovered, complete, intervals


def _is_pair_fully_visible(
    pair: tuple[str, int],
    complete: set[tuple[str, int]],
    intervals: dict,
    lengths: dict[tuple[str, int], int],
) -> bool:
    if pair in complete:
        return True
    ivs = intervals.get(pair)
    length = lengths.get(pair)
    if ivs and length is not None:
        return covers_full(list(ivs), length)
    return False  # 保守：句长未知且非完整片段 => 不计完整可见


# ---------------------------------------------------------------------------
# 前缀枚举（03 §4.1）
# ---------------------------------------------------------------------------

@dataclass
class PrefixRecord:
    """一个工具批次完整结束后的候选前缀。"""

    index: int
    round_index: int            # 已完成的 assistant 决策轮数（含本批次轮）
    batch_id: int
    messages: list[dict] = field(default_factory=list)
    eligible: bool = True
    exclusion_reasons: list[str] = field(default_factory=list)
    query_id: str = ""
    source_stats: dict = field(default_factory=dict)


def enumerate_prefixes(trajectory: dict) -> list[PrefixRecord]:
    """枚举合法候选前缀（03 §4.1）。

    - 只在工具批次完整结束（该批全部 tool 结果按序入上下文）后切分；
    - 轨迹含 budget-forced-final / 未修复解析错误 / token 超限 / 上下文不透明截断时，
      全部候选标记 ineligible 并记录原因。
    """
    msgs = [dict(m) for m in trajectory.get("messages") or []]
    if not msgs:
        raise ValueError("trajectory has no messages")
    stats = dict(trajectory.get("stats") or {})
    exclude: list[str] = []
    if stats.get("budget_forced_final"):
        exclude.append("budget_forced_final")
    # 未修复解析错误：协议错误反馈 tool 消息（call_protocol）出现即视为含解析错误
    for m in msgs:
        if m.get("role") == "tool" and str(m.get("tool_call_id") or "") == "call_protocol":
            exclude.append("unrepaired_parse_error")
            break
    budget = stats.get("budget") or {}
    gen = int(stats.get("generated_tokens") or 0)
    max_gen = int(budget.get("max_generated_tokens_per_episode", 4096))
    if gen > max_gen:
        exclude.append("token_budget_exceeded")
    if stats.get("context_truncated"):
        exclude.append("context_opaquely_truncated")

    records: list[PrefixRecord] = []
    batch_id = 0
    round_index = 0
    i = 0
    idx = 0
    while i < len(msgs):
        m = msgs[i]
        if m.get("role") == "assistant":
            round_index += 1
            calls = _tool_calls_of(m)
            j = i + 1
            tool_indices = []
            while j < len(msgs) and msgs[j].get("role") == "tool":
                tool_indices.append(j)
                j += 1
            if calls:
                batch_id += 1
                if len(tool_indices) == len(calls):
                    # 批次完整结束：切分点在最后一个 tool 结果之后
                    cut = tool_indices[-1] + 1
                    records.append(PrefixRecord(
                        index=idx, round_index=round_index, batch_id=batch_id,
                        messages=msgs[:cut], eligible=not exclude,
                        exclusion_reasons=list(exclude),
                        query_id=str(trajectory.get("query_id", "")),
                        source_stats=dict(stats),
                    ))
                    idx += 1
                else:
                    # 批次不完整（结构异常）：不切分
                    pass
            i = j
        else:
            i += 1
    return records


# ---------------------------------------------------------------------------
# 覆盖与试答（03 §3 / §4.2）
# ---------------------------------------------------------------------------

@dataclass
class CoverageReport:
    """coverage(h)：gold 支持句是否全部完整出现在前缀。"""

    coverage: int
    covered: list[tuple[str, int]] = field(default_factory=list)
    missing: list[tuple[str, int]] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {"coverage": self.coverage,
                "covered": [list(p) for p in self.covered],
                "missing": [list(p) for p in self.missing]}


def visible_gold_coverage(prefix: dict | Sequence[dict], private_gold: dict) -> CoverageReport:
    """coverage(h)（03 §3）：支持句在 doc store 里但未呈现给模型 => coverage=0（03 §6 检查 3）。"""
    msgs = prefix.messages if isinstance(prefix, PrefixRecord) else (
        prefix["messages"] if isinstance(prefix, dict) else list(prefix))
    _, complete, intervals = _prefix_visibility(msgs)
    lengths = _gold_sentence_lengths(private_gold)
    covered: list[tuple[str, int]] = []
    missing: list[tuple[str, int]] = []
    pairs = _gold_support_pairs(private_gold)
    for pair in pairs:
        if _is_pair_fully_visible(pair, complete, intervals, lengths):
            covered.append(pair)
        else:
            missing.append(pair)
    return CoverageReport(coverage=int(not missing), covered=covered, missing=missing)


@dataclass
class ProbeTrial:
    """一次前缀试答的完整 provenance（03 §4.2）。"""

    seed: int
    trial_input_hash: str
    messages: list[dict] = field(default_factory=list)   # 完整 messages（=真实前缀）
    sampling: dict = field(default_factory=dict)
    output: str = ""
    answer: str | None = None
    citations: list[dict] = field(default_factory=list)
    answer_tokens: int | None = None
    error: str | None = None

    def to_dict(self) -> dict:
        return {
            "seed": self.seed,
            "trial_input_hash": self.trial_input_hash,
            "messages": self.messages,
            "sampling": dict(self.sampling),
            "output": self.output,
            "answer": self.answer,
            "citations": self.citations,
            "answer_tokens": self.answer_tokens,
            "error": self.error,
        }


def probe_answer(
    prefix_messages: dict | Sequence[dict],
    frozen_teacher: Callable[..., str],
    seed: int,
    *,
    counter: Any = None,
    max_answer_tokens: int = MAX_ANSWER_TOKENS,
    max_probes_per_prefix: int = MAX_PROBES_PER_PREFIX,
    probe_counts: dict[str, int] | None = None,
) -> ProbeTrial:
    """冻结教师前缀试答（03 §4.2）。

    - 只收真实前缀 messages，不收完整轨迹后续/原最终答案/gold 支持句；
    - seed 必须是两个固定 seed 之一；每前缀最多 2 次（probe_counts 记录调用次数防超限）；
    - 短答案上限 512 tokens；保存 trial input hash、完整 messages、采样配置、输出与解析结果。
    """
    msgs = [dict(m) for m in (prefix_messages.messages if isinstance(prefix_messages, PrefixRecord)
                              else (prefix_messages["messages"] if isinstance(prefix_messages, dict)
                                    else prefix_messages))]
    if seed not in FIXED_PROBE_SEEDS:
        raise ValueError(f"probe seed must be one of {FIXED_PROBE_SEEDS}, got {seed}")
    key = sha256_json(msgs)
    if probe_counts is not None:
        used = int(probe_counts.get(key, 0))
        if used >= max_probes_per_prefix:
            raise ValueError(f"probe budget exhausted for prefix {key[:12]} "
                             f"({used}/{max_probes_per_prefix})")
        probe_counts[key] = used + 1

    sampling = {"seed": seed, "max_tokens": max_answer_tokens, "thinking": False,
                "stop": "final_json_only_no_tool_calls"}
    trial = ProbeTrial(seed=seed, trial_input_hash=key, messages=msgs, sampling=sampling)
    try:
        out = frozen_teacher(msgs, seed=seed, max_tokens=max_answer_tokens)
    except TypeError:
        out = frozen_teacher(msgs)
    except Exception as e:  # noqa: BLE001
        trial.error = f"teacher_error:{e}"
        return trial
    trial.output = str(out)
    counter = counter or WordFallbackTokenCounter()
    tokens = int(counter.count(_answer_text_of(trial.output)))
    trial.answer_tokens = tokens
    if tokens > max_answer_tokens:
        trial.error = "answer_exceeds_token_cap"
        return trial
    parsed = parse_final_answer(trial.output)
    if not parsed.ok or parsed.final is None:
        trial.error = f"malformed_final:{parsed.error}"
        return trial
    trial.answer = parsed.final.answer
    trial.citations = [{"doc_id": c.doc_id, "sentence_ids": list(c.sentence_ids)}
                       for c in parsed.final.citations]
    return trial


def _answer_text_of(output: str) -> str:
    parsed = parse_final_answer(output)
    return parsed.final.answer if parsed.ok and parsed.final is not None else (output or "")


# ---------------------------------------------------------------------------
# 充分性判断（03 §3）
# ---------------------------------------------------------------------------

@dataclass
class StopLabel:
    """safe_stop 判定结果（03 §3 保守操作定义）。"""

    safe_stop: bool
    coverage: int = 0
    answer_ok: bool = False
    citation_ok: bool = False
    stable: bool = False
    reasons: list[str] = field(default_factory=list)
    trial_metrics: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "safe_stop": self.safe_stop,
            "coverage": self.coverage,
            "answer_ok": self.answer_ok,
            "citation_ok": self.citation_ok,
            "stable": self.stable,
            "reasons": list(self.reasons),
            "trial_metrics": [dict(t) for t in self.trial_metrics],
        }


def _answer_em(answer: str, private_gold: dict) -> int:
    golds = [str(private_gold.get("answer", ""))] + [str(a) for a in
                                                     (private_gold.get("answer_aliases") or [])]
    return max(answer_metrics(answer, g).em for g in golds)


def _trial_citation_ok(
    trial: ProbeTrial,
    visible_pairs: set[tuple[str, int]],
    private_gold: dict,
) -> tuple[bool, dict]:
    """citation_ok：引用全部可见、无伪造引用、support recall=1 且 precision>=0.8（03 §3）。"""
    gold = set(_gold_support_pairs(private_gold))
    cited: list[tuple[str, int]] = []
    fabricated: list[tuple[str, int]] = []
    for c in trial.citations:
        for sid in c.get("sentence_ids") or []:
            pair = (str(c["doc_id"]), int(sid))
            cited.append(pair)
            if pair not in visible_pairs:
                fabricated.append(pair)
    pred = set(cited)
    tp = len(pred & gold)
    precision = tp / len(pred) if pred else 0.0
    recall = tp / len(gold) if gold else 0.0
    ok = (not fabricated) and recall >= 1.0 and precision >= SUPPORT_PRECISION_MIN
    return ok, {
        "fabricated_citations": [list(p) for p in fabricated],
        "support_precision": precision,
        "support_recall": recall,
        "n_citations": len(cited),
    }


def judge_prefix(
    prefix: dict | Sequence[dict] | PrefixRecord,
    candidates: Sequence[ProbeTrial],
    private_gold: dict,
) -> StopLabel:
    """保守充分性判定（03 §3）：safe_stop = coverage && answer_ok && citation_ok && stable。

    stable：两个固定 seed 的试答都满足答案与引用要求（缺任一 seed 即不稳定）。
    """
    msgs = prefix.messages if isinstance(prefix, PrefixRecord) else (
        prefix["messages"] if isinstance(prefix, dict) else list(prefix))
    cov = visible_gold_coverage(msgs, private_gold)
    _, complete, intervals = _prefix_visibility(msgs)
    lengths = _gold_sentence_lengths(private_gold)
    visible_pairs = {p for p in set(_gold_support_pairs(private_gold))
                     if _is_pair_fully_visible(p, complete, intervals, lengths)}
    # 引用可见性按全部完整可见句判定（含非 gold 句）
    all_visible = set(complete)
    for pair, ivs in intervals.items():
        if _is_pair_fully_visible(pair, complete, intervals, lengths):
            all_visible.add(pair)
    visible_pairs = all_visible

    reasons: list[str] = []
    by_seed: dict[int, ProbeTrial] = {}
    trial_metrics: list[dict] = []
    for t in candidates:
        if t.error:
            trial_metrics.append({"seed": t.seed, "ok": False, "error": t.error})
            reasons.append(f"trial_seed_{t.seed}:{t.error}")
            continue
        em = _answer_em(t.answer or "", private_gold)
        cit_ok, cit_detail = _trial_citation_ok(t, visible_pairs, private_gold)
        trial_metrics.append({"seed": t.seed, "ok": True, "em": em,
                              "citation_ok": cit_ok, **cit_detail})
        by_seed[t.seed] = t
        if em != 1:
            reasons.append(f"trial_seed_{t.seed}:answer_em_0")
        if not cit_ok:
            reasons.append(f"trial_seed_{t.seed}:citation_ok_0")

    seeds_present = set(by_seed)
    complete_seeds = set()
    for t in by_seed.values():
        em = _answer_em(t.answer or "", private_gold)
        cit_ok, _ = _trial_citation_ok(t, visible_pairs, private_gold)
        if em == 1 and cit_ok:
            complete_seeds.add(t.seed)
    answer_ok = bool(by_seed) and all(
        _answer_em(t.answer or "", private_gold) == 1 for t in by_seed.values())
    citation_ok = bool(by_seed) and all(
        _trial_citation_ok(t, visible_pairs, private_gold)[0] for t in by_seed.values())
    stable = complete_seeds == set(FIXED_PROBE_SEEDS)
    if not stable:
        reasons.append("not_stable_across_fixed_seeds")

    safe = bool(cov.coverage == 1 and answer_ok and citation_ok and stable)
    if cov.coverage != 1:
        reasons.append("coverage_0")
    return StopLabel(safe_stop=safe, coverage=cov.coverage, answer_ok=answer_ok,
                     citation_ok=citation_ok, stable=stable, reasons=reasons,
                     trial_metrics=trial_metrics)


# ---------------------------------------------------------------------------
# 停止轨迹构造（03 §4.3）
# ---------------------------------------------------------------------------

def build_stopped_trajectory(
    prefix: dict | Sequence[dict] | PrefixRecord,
    candidate_answer: ProbeTrial | dict,
    *,
    source_trajectory: dict | None = None,
    counter: Any = None,
) -> dict:
    """保留真实 prefix + 第一次合格试答的 final assistant 消息，重构 C 轨迹。

    重新执行该 prefix 的可见性验证（observed_pairs 按实际工具返回重建）；
    provenance 链完整保存（trial input hash / 采样配置 / 来源轨迹）。
    """
    msgs = [dict(m) for m in (prefix.messages if isinstance(prefix, PrefixRecord) else (
        prefix["messages"] if isinstance(prefix, dict) else prefix))]
    if isinstance(candidate_answer, ProbeTrial):
        if candidate_answer.error or candidate_answer.answer is None:
            raise ValueError("candidate_answer trial is not qualifying")
        answer = candidate_answer.answer
        citations = candidate_answer.citations
        trial_meta = {"trial_input_hash": candidate_answer.trial_input_hash,
                      "seed": candidate_answer.seed,
                      "sampling": dict(candidate_answer.sampling)}
    else:
        answer = str(candidate_answer.get("answer", ""))
        citations = list(candidate_answer.get("citations") or [])
        trial_meta = {"trial_input_hash": sha256_json(candidate_answer)}

    final_payload = json.dumps({"answer": answer, "citations": citations},
                               ensure_ascii=False, separators=(",", ":"))
    out_msgs = msgs + [{"role": "assistant", "content": final_payload, "tool_calls": []}]

    _, complete, intervals = _prefix_visibility(msgs)
    lengths = _gold_sentence_lengths({})  # 停止轨迹不读 gold；只按 is_complete 记观察
    observed = sorted([list(p) for p in complete])
    observed += sorted([list(p) for p, ivs in intervals.items()
                        if p not in complete and _is_pair_fully_visible(p, complete, intervals, lengths)])
    atomic_calls = sum(len(_tool_calls_of(m)) for m in msgs if m.get("role") == "assistant")
    assistant_turns = sum(1 for m in out_msgs if m.get("role") == "assistant")
    counter = counter or WordFallbackTokenCounter()
    gen = sum(int(counter.count(str(m.get("content") or "")))
              for m in out_msgs if m.get("role") == "assistant")

    src = dict(source_trajectory or {})
    return {
        "trajectory_id": f"c_stop_{src.get('query_id', prefix.query_id if isinstance(prefix, PrefixRecord) else '')}"
                         f"_{sha256_json(out_msgs)[:8]}",
        "query_id": str(src.get("query_id") or (prefix.query_id if isinstance(prefix, PrefixRecord) else "")),
        "messages": out_msgs,
        "final_answer": answer,
        "citations": citations,
        "observed_pairs": observed,
        "stats": {
            "atomic_calls": atomic_calls,
            "assistant_turns": assistant_turns,
            "generated_tokens": gen,
            "max_tokens_per_turn": int((src.get("stats") or {}).get("max_tokens_per_turn", 512)),
            "budget_forced_final": False,
            "generated_tokens_basis": "tokenizer" if not isinstance(counter, WordFallbackTokenCounter)
                                      else "word_fallback",
        },
        "seed": src.get("seed", 0),
        "teacher_revision": src.get("teacher_revision", "frozen_teacher"),
        "sampling": dict(src.get("sampling") or {}),
        "transform_provenance": {
            "transform": "b_to_c_early_stop",
            "prefix_rounds": sum(1 for m in msgs if m.get("role") == "assistant"),
            "source_trajectory_id": src.get("trajectory_id"),
            **trial_meta,
        },
    }


# ---------------------------------------------------------------------------
# 主入口：transform_b_to_c
# ---------------------------------------------------------------------------

def is_anchor(query_id: str, transform_seed: int = DEFAULT_TRANSFORM_SEED) -> bool:
    """25% anchor 预先固定（03 §4.3）：hash(query_id+transform_seed) % 4 == 0。"""
    h = hashlib.sha256(f"{query_id}+{transform_seed}".encode("utf-8")).hexdigest()
    return int(h, 16) % ANCHOR_MOD == 0


@dataclass
class EarlyStopResult:
    """B→C 单条转换结果：最终轨迹（失败/anchor/no-op = 原 B）+ 报告。"""

    trajectory: dict
    report: dict = field(default_factory=dict)

    @property
    def applied(self) -> bool:
        return bool(self.report.get("safe_stop_applied"))


def transform_b_to_c(
    trajectory: dict,
    private_gold: dict,
    frozen_teacher: Callable[..., str] | None = None,
    *,
    transform_seed: int = DEFAULT_TRANSFORM_SEED,
    max_candidate_prefixes: int = MAX_CANDIDATE_PREFIXES,
    max_probes_per_prefix: int = MAX_PROBES_PER_PREFIX,
    counter: Any = None,
    budget: Any = None,
    log: Any = None,
) -> EarlyStopResult:
    """B→C 单条转换（03 §4.3）。

    1) hash(query_id+transform_seed) 判 anchor（25% 预登记固定）——anchor 保留 B；
    2) 扫描合法前缀，对满足 coverage 的前缀按固定顺序试答（每题最多 3 个候选、每前缀 2 次）；
    3) 找最早 safe_stop 前缀：无实际减少后续调用/决策则保留 B 并标 no-op；
       否则接第一次合格试答的 final 消息；
    4) 无安全前缀或任何失败保留 B 原轨迹。

    budget/log 为可选注入（duck-typed）：
    - budget：data.demonstrations.ProbeBudget（独立预算；can_probe/record_trial/probe_counts），
      缺省用与之等价的内置 probe_counts 计数；
    - log：data.demonstrations.ProbeRunLog（试答日志 provenance），缺省不落日志。
    无论注入与否，report["probe_trials"] 均保存完整试答 provenance（03 §4.2）。
    """
    src = dict(trajectory)
    qid = str(src.get("query_id", ""))
    report: dict = {
        "transform": "b_to_c",
        "query_id": qid,
        "transform_seed": transform_seed,
        "anchor": False,
        "safe_stop_applied": False,
        "noop": False,
        "prefixes_scanned": 0,
        "prefixes_probed": 0,
        "trials": 0,
        "reject_reasons": [],
        "probe_trials": [],
    }
    if is_anchor(qid, transform_seed):
        report["anchor"] = True
        report["reject_reasons"].append("anchor_keeps_b")
        return EarlyStopResult(trajectory=src, report=report)

    prefixes = enumerate_prefixes(src)
    report["prefixes_scanned"] = len(prefixes)
    eligible = [p for p in prefixes if p.eligible]
    for p in prefixes:
        if not p.eligible:
            report["reject_reasons"].extend(f"prefix_{p.index}:{r}" for r in p.exclusion_reasons)
    if not eligible:
        report["reject_reasons"].append("no_eligible_prefix")
        return EarlyStopResult(trajectory=src, report=report)

    src_stats = dict(src.get("stats") or {})
    src_atomic = int(src_stats.get("atomic_calls") or 0)
    src_rounds = int(src_stats.get("assistant_turns") or 0)

    probe_counts: dict[str, int] = getattr(budget, "probe_counts", None) \
        if budget is not None else {}
    if probe_counts is None:
        probe_counts = {}
    max_answer_tokens = int(getattr(budget, "max_answer_tokens", MAX_ANSWER_TOKENS)
                            if budget is not None else MAX_ANSWER_TOKENS)
    probed_prefixes = 0
    for prefix in eligible:
        cov = visible_gold_coverage(prefix, private_gold)
        if cov.coverage != 1:
            continue  # 只试答满足覆盖条件的候选（03 §4.1 节省离线教师计算）
        if probed_prefixes >= max_candidate_prefixes:
            break
        if frozen_teacher is None:
            report["reject_reasons"].append("no_frozen_teacher")
            break
        prefix_key = sha256_json([dict(m) for m in prefix.messages])
        if budget is not None:
            allowed, budget_reason = budget.can_probe(prefix_key)
            if not allowed:
                report["reject_reasons"].append(f"prefix_{prefix.index}:budget:{budget_reason}")
                continue
        probed_prefixes += 1
        report["prefixes_probed"] += 1
        trials: list[ProbeTrial] = []
        for seed in FIXED_PROBE_SEEDS[:max_probes_per_prefix]:
            if budget is not None:
                allowed, budget_reason = budget.can_probe(prefix_key)
                if not allowed:
                    report["reject_reasons"].append(
                        f"prefix_{prefix.index}:budget:{budget_reason}")
                    break
                budget.record_trial(prefix_key)
            trial = probe_answer(prefix.messages, frozen_teacher, seed,
                                 counter=counter,
                                 max_answer_tokens=max_answer_tokens,
                                 max_probes_per_prefix=max_probes_per_prefix,
                                 probe_counts=probe_counts)
            trials.append(trial)
            report["trials"] += 1
        label = judge_prefix(prefix, trials, private_gold)
        report.setdefault("labels", []).append(
            {"prefix_index": prefix.index, **label.to_dict()})
        by_seed_eval = {m.get("seed"): m for m in label.trial_metrics}
        for t in trials:
            body = t.to_dict()
            body.update({"prefix_index": prefix.index, "prefix_key": prefix_key,
                         "query_id": qid,
                         "evaluation": dict(by_seed_eval.get(t.seed, {}))})
            report["probe_trials"].append(body)
            if log is not None:
                log.record(query_id=qid, prefix_key=prefix_key, trial=t,
                           label=label, prefix_index=prefix.index)
        if not label.safe_stop:
            report["reject_reasons"].extend(
                f"prefix_{prefix.index}:{r}" for r in label.reasons)
            continue
        # 第一次合格试答（按 seed 顺序）
        first_ok = next((t for t in trials
                         if not t.error and t.answer is not None
                         and _answer_em(t.answer, private_gold) == 1), None)
        if first_ok is None:
            report["reject_reasons"].append(f"prefix_{prefix.index}:no_qualifying_trial")
            continue
        stopped = build_stopped_trajectory(prefix, first_ok,
                                           source_trajectory=src, counter=counter)
        saved_atomic = src_atomic - int(stopped["stats"]["atomic_calls"])
        saved_rounds = src_rounds - int(stopped["stats"]["assistant_turns"])
        if saved_atomic <= 0 and saved_rounds <= 0:
            # 没有实际减少后续调用/决策：no-op 保留 B（03 §4.3）
            report["noop"] = True
            report["reject_reasons"].append(f"prefix_{prefix.index}:no_actual_reduction")
            return EarlyStopResult(trajectory=src, report=report)
        report["safe_stop_applied"] = True
        report["safe_stop_prefix_index"] = prefix.index
        report["saved_atomic_calls_in_sft"] = max(0, saved_atomic)
        report["saved_decision_rounds_in_sft"] = max(0, saved_rounds)
        return EarlyStopResult(trajectory=stopped, report=report)

    if "no_safe_prefix" not in report["reject_reasons"]:
        report["reject_reasons"].append("no_safe_prefix")
    return EarlyStopResult(trajectory=src, report=report)


def post_coverage_extra_rounds(trajectory: dict, private_gold: dict) -> int:
    """post_coverage_extra_rounds（03 §7）：第一处 gold 覆盖完整后的后续决策轮数。

    仅离线统计；不得在线读取该值控制 Agent。
    """
    prefixes = enumerate_prefixes(trajectory)
    first_cov_round: int | None = None
    for p in prefixes:
        if visible_gold_coverage(p, private_gold).coverage == 1:
            first_cov_round = p.round_index
            break
    if first_cov_round is None:
        return 0
    total_rounds = int((trajectory.get("stats") or {}).get("assistant_turns")
                       or sum(1 for m in trajectory.get("messages", []) if m.get("role") == "assistant"))
    return max(0, total_rounds - first_cov_round)


def premature_final(trajectory: dict, private_gold: dict) -> bool:
    """premature_final（03 §7）：最终回答时 gold 支持事实未全部可见。"""
    msgs = [dict(m) for m in trajectory.get("messages") or []]
    cov = visible_gold_coverage(msgs, private_gold)
    return cov.coverage != 1


def transform_dataset_b_to_c(
    trajectories: Iterable[dict],
    labels: dict[str, dict],
    frozen_teacher: Callable[..., str] | None = None,
    *,
    transform_seed: int = DEFAULT_TRANSFORM_SEED,
    counter: Any = None,
    budget_factory: Callable[[], Any] | None = None,
    probe_log: Any = None,
    **kwargs: Any,
) -> dict:
    """数据集级 B→C：8192 一题一条、query_id 集不变；聚合 03 §7 指标。

    budget_factory：每题新建一个独立预算（data.demonstrations.ProbeBudget）；
    probe_log：跨题共享的试答日志（03 §4.2 provenance）。
    """
    rows: list[dict] = []
    reports: dict[str, dict] = {}
    input_ids: list[str] = []
    seen: set[str] = set()
    premature = 0
    natural = 0
    budget_forced = 0
    post_cov: list[int] = []
    for traj in trajectories:
        qid = str(traj.get("query_id", ""))
        if not qid:
            raise ValueError("trajectory missing query_id")
        if qid in seen:
            raise ValueError(f"duplicate query_id in B dataset: {qid}")
        seen.add(qid)
        input_ids.append(qid)
        gold = labels.get(qid)
        if gold is None:
            raise ValueError(f"missing private gold for {qid}")
        budget = budget_factory() if budget_factory is not None else None
        result = transform_b_to_c(traj, gold, frozen_teacher,
                                  transform_seed=transform_seed, counter=counter,
                                  budget=budget, log=probe_log, **kwargs)
        rows.append(result.trajectory)
        reports[qid] = result.report
        if premature_final(result.trajectory, gold):
            premature += 1
        if bool((result.trajectory.get("stats") or {}).get("budget_forced_final")):
            budget_forced += 1
        else:
            natural += 1
        post_cov.append(post_coverage_extra_rounds(result.trajectory, gold))
    out_ids = [str(r.get("query_id", "")) for r in rows]
    if out_ids != input_ids:
        raise AssertionError("transform must preserve one row per query in order")
    n = len(rows)
    applied = sum(1 for r in reports.values() if r.get("safe_stop_applied"))
    return {
        "rows": rows,
        "reports": reports,
        "query_ids": out_ids,
        "counts": {"input": len(input_ids), "output": n, "transformed": applied,
                   "anchor": sum(1 for r in reports.values() if r.get("anchor")),
                   "noop": sum(1 for r in reports.values() if r.get("noop"))},
        "safe_stop_transform_rate": (applied / n) if n else 0.0,
        "early_stop_sft_signal": applied > 0,
        "prefixes_scanned": sum(r.get("prefixes_scanned", 0) for r in reports.values()),
        "prefixes_probed": sum(r.get("prefixes_probed", 0) for r in reports.values()),
        "saved_atomic_calls_in_sft": sum(r.get("saved_atomic_calls_in_sft", 0)
                                         for r in reports.values()),
        "saved_decision_rounds_in_sft": sum(r.get("saved_decision_rounds_in_sft", 0)
                                            for r in reports.values()),
        "natural_final_rate": (natural / n) if n else 0.0,
        "budget_forced_final_rate": (budget_forced / n) if n else 0.0,
        "premature_final_rate": (premature / n) if n else 0.0,
        "post_coverage_extra_rounds_mean": (sum(post_cov) / n) if n else 0.0,
    }


# ---------------------------------------------------------------------------
# 反事实标签泄漏审计（03 §6 八条检查）
# ---------------------------------------------------------------------------

def check_probe_input_matches_online(prefix_messages: Sequence[dict],
                                     trial: ProbeTrial) -> dict:
    """检查 1：probe 输入与同位置在线模型可见内容一致。"""
    online_hash = sha256_json([dict(m) for m in prefix_messages])
    ok = trial.trial_input_hash == online_hash
    return {"check": "probe_input_matches_online",
            "status": "PASS" if ok else "FAIL",
            "detail": {"trial_input_hash": trial.trial_input_hash,
                       "online_hash": online_hash}}


def check_trial_replay_without_suffix(trial: ProbeTrial, teacher_replay: Callable[..., str],
                                      *, counter: Any = None) -> dict:
    """检查 2：删除后续 observation 后试答可由该输入独立重放（不复制后续答案）。"""
    replay = teacher_replay(trial.messages, seed=trial.seed,
                            max_tokens=int(trial.sampling.get("max_tokens", MAX_ANSWER_TOKENS)))
    parsed = parse_final_answer(str(replay))
    answer = parsed.final.answer if parsed.ok and parsed.final is not None else None
    ok = answer is not None and answer == trial.answer
    return {"check": "trial_replay_without_suffix",
            "status": "PASS" if ok else "FAIL",
            "detail": {"replayed_answer": answer, "trial_answer": trial.answer}}


def check_hidden_doc_not_counted(private_gold: dict, prefix_messages: Sequence[dict]) -> dict:
    """检查 3：支持句在 doc store 而未呈现给模型时 coverage=0。"""
    cov = visible_gold_coverage(list(prefix_messages), private_gold)
    ok = cov.coverage == 0
    return {"check": "hidden_doc_not_counted",
            "status": "PASS" if ok else "FAIL",
            "detail": cov.to_dict()}


def check_partial_sentence_not_visible(pair: tuple[str, int], prefix_messages: Sequence[dict],
                                       sentence_length: int) -> dict:
    """检查 4：只呈现支持句的一半不能计作已完整可见。"""
    _, complete, intervals = _prefix_visibility(list(prefix_messages))
    visible = _is_pair_fully_visible(pair, complete, intervals, {pair: sentence_length})
    ok = not visible
    return {"check": "partial_sentence_not_visible",
            "status": "PASS" if ok else "FAIL",
            "detail": {"pair": list(pair), "visible": visible,
                       "intervals": [list(iv) for iv in intervals.get(pair, [])]}}


def check_bad_sid_citation_rejected(trial: ProbeTrial, prefix_messages: Sequence[dict],
                                    private_gold: dict) -> dict:
    """检查 5：引用有效 doc_id、错误 sid => citation_ok 拒绝（视作伪造引用）。"""
    msgs = list(prefix_messages)
    _, complete, intervals = _prefix_visibility(msgs)
    lengths = _gold_sentence_lengths(private_gold)
    visible = {p for p in set(complete)}
    for pair, ivs in intervals.items():
        if _is_pair_fully_visible(pair, complete, intervals, lengths):
            visible.add(pair)
    ok_flag, detail = _trial_citation_ok(trial, visible, private_gold)
    ok = not ok_flag and bool(detail.get("fabricated_citations"))
    return {"check": "bad_sid_citation_rejected",
            "status": "PASS" if ok else "FAIL",
            "detail": detail}


def check_tool_error_answer_not_positive(prefix_messages: Sequence[dict],
                                         private_gold: dict) -> dict:
    """检查 6：工具错误里偶然包含答案字符串，不产生充分性正标签（coverage 仍按真实句判定）。"""
    cov = visible_gold_coverage(list(prefix_messages), private_gold)
    ok = cov.coverage == 0
    return {"check": "tool_error_answer_not_positive",
            "status": "PASS" if ok else "FAIL",
            "detail": cov.to_dict()}


def check_no_label_concat_in_prompt(probe_messages: Sequence[dict]) -> dict:
    """检查 7：不同前缀的 labels / 离线 debug reason 不拼入 prompt。"""
    banned = ("safe_stop", "gold_support", "coverage=", "judge_prefix", "debug_reason")
    hits = []
    for m in probe_messages:
        text = str(m.get("content") or "")
        for token in banned:
            if token in text:
                hits.append(token)
    ok = not hits
    return {"check": "no_label_concat_in_prompt",
            "status": "PASS" if ok else "FAIL",
            "detail": {"hits": hits}}


def check_eval_queries_not_in_training_lineage(training_query_ids: Iterable[str],
                                               eval_query_ids: Iterable[str]) -> dict:
    """检查 8：当前验证集/test query 不存在于 transformed training lineage。"""
    overlap = sorted(set(training_query_ids) & set(eval_query_ids))
    ok = not overlap
    return {"check": "eval_queries_not_in_training_lineage",
            "status": "PASS" if ok else "FAIL",
            "detail": {"overlap": overlap[:20], "n_overlap": len(overlap)}}


def audit_no_leakage(
    *,
    probe_trial: ProbeTrial,
    prefix_messages: Sequence[dict],
    private_gold: dict,
    teacher_replay: Callable[..., str] | None = None,
    hidden_gold: dict | None = None,
    partial_prefix: Sequence[dict] | None = None,
    partial_pair: tuple[str, int] | None = None,
    partial_length: int | None = None,
    bad_sid_trial: ProbeTrial | None = None,
    tool_error_prefix: Sequence[dict] | None = None,
    tool_error_gold: dict | None = None,
    training_query_ids: Iterable[str] = (),
    eval_query_ids: Iterable[str] = (),
    counter: Any = None,
) -> dict:
    """运行 03 §6 八条泄漏检查并汇总（每条独立可测，见各 check_*）。

    案例素材（hidden_gold / partial_* / bad_sid_trial / tool_error_*）由调用方提供；
    未提供即 NOT_RUN，不虚构案例。
    """
    checks: list[dict] = [
        check_probe_input_matches_online(prefix_messages, probe_trial),
    ]
    if teacher_replay is not None:
        checks.append(check_trial_replay_without_suffix(probe_trial, teacher_replay,
                                                        counter=counter))
    else:
        checks.append({"check": "trial_replay_without_suffix", "status": "NOT_RUN",
                       "detail": {"reason": "no teacher_replay provided"}})
    if hidden_gold is not None:
        checks.append(check_hidden_doc_not_counted(hidden_gold, list(prefix_messages)))
    else:
        checks.append({"check": "hidden_doc_not_counted", "status": "NOT_RUN",
                       "detail": {"reason": "no hidden-gold case provided"}})
    if partial_pair is not None and partial_length is not None and partial_prefix is not None:
        checks.append(check_partial_sentence_not_visible(partial_pair, partial_prefix,
                                                         partial_length))
    else:
        checks.append({"check": "partial_sentence_not_visible", "status": "NOT_RUN",
                       "detail": {"reason": "no partial-sentence case provided"}})
    if bad_sid_trial is not None:
        checks.append(check_bad_sid_citation_rejected(bad_sid_trial, prefix_messages, private_gold))
    else:
        checks.append({"check": "bad_sid_citation_rejected", "status": "NOT_RUN",
                       "detail": {"reason": "no bad-sid trial provided"}})
    if tool_error_prefix is not None:
        checks.append(check_tool_error_answer_not_positive(
            tool_error_prefix, tool_error_gold if tool_error_gold is not None else private_gold))
    else:
        checks.append({"check": "tool_error_answer_not_positive", "status": "NOT_RUN",
                       "detail": {"reason": "no tool-error case provided"}})
    checks.append(check_no_label_concat_in_prompt(probe_trial.messages))
    checks.append(check_eval_queries_not_in_training_lineage(training_query_ids, eval_query_ids))
    status = "PASS"
    if any(c["status"] == "FAIL" for c in checks):
        status = "FAIL"
    elif any(c["status"] == "NOT_RUN" for c in checks):
        status = "PARTIAL"
    return {"status": status, "checks": checks}


# ---------------------------------------------------------------------------
# 03 §6 人工可读 QA 导出与 strict 审计素材
# ---------------------------------------------------------------------------

def export_qa_examples(
    source_trajectories: Sequence[dict],
    dataset_result: dict,
    labels: dict[str, dict],
    out_dir: str | Path,
    *,
    n_per_group: int = 20,
) -> dict:
    """03 §6：训练数据 QA 的人工可读导出——三组各至少 20 例（不足如实记 shortfall）。

    - transformed_success：变换成功例（safe_stop 应用）——真实前缀、接上的 final 引用、
      裁决理由、节省轮数/调用；
    - correct_but_insufficient：答对但不充分例（试答 EM=1 但该前缀 safe_stop=False）——
      前缀、引用、裁决理由；
    - hard_no_transform：无变换难例（试答过但无安全前缀，保留 B）——B 轨迹、拒绝理由。

    这是训练数据 QA，**不是**部署时使用的标签（03 §6）。
    """
    from pathlib import Path as _Path
    from ..utils.io import write_json, write_jsonl

    out = _Path(out_dir) / "qa_export"
    out.mkdir(parents=True, exist_ok=True)
    reports: dict[str, dict] = dict(dataset_result.get("reports") or {})
    rows_by_qid = {str(r.get("query_id", "")): r for r in dataset_result.get("rows") or []}
    src_by_qid = {str(t.get("query_id", "")): t for t in source_trajectories}

    def _prefix_msgs(qid: str, prefix_index: int | None) -> list[dict]:
        src = src_by_qid.get(qid)
        if src is None:
            return []
        try:
            prefs = enumerate_prefixes(src)
        except ValueError:
            return []
        for p in prefs:
            if p.index == prefix_index:
                return p.messages
        return []

    def _trial_ok_em(trial: dict, gold: dict) -> int:
        eval_ = trial.get("evaluation") or {}
        if "em" in eval_:
            return int(eval_["em"])
        return _answer_em(str(trial.get("answer") or ""), gold)

    success_rows: list[dict] = []
    insufficient_rows: list[dict] = []
    hard_rows: list[dict] = []

    for qid, rep in reports.items():
        gold = dict(labels.get(qid) or {})
        trials = list(rep.get("probe_trials") or [])
        labels_by_prefix = {l.get("prefix_index"): l for l in rep.get("labels") or []}

        if rep.get("safe_stop_applied") and len(success_rows) < n_per_group:
            pidx = rep.get("safe_stop_prefix_index")
            lab = labels_by_prefix.get(pidx) or {}
            stop_trial = next((t for t in trials
                               if t.get("prefix_index") == pidx and _trial_ok_em(t, gold) == 1), {})
            row_tr = rows_by_qid.get(qid) or {}
            success_rows.append({
                "query_id": qid,
                "category": "transformed_success",
                "question": gold.get("question"),
                "prefix_index": pidx,
                "prefix_messages": _prefix_msgs(qid, pidx),
                "attached_final": {"answer": row_tr.get("final_answer"),
                                   "citations": row_tr.get("citations")},
                "trial_used": {"seed": stop_trial.get("seed"),
                               "answer": stop_trial.get("answer"),
                               "citations": stop_trial.get("citations"),
                               "trial_input_hash": stop_trial.get("trial_input_hash")},
                "verdict_reasons": lab.get("reasons") or [],
                "label": {k: lab.get(k) for k in
                          ("safe_stop", "coverage", "answer_ok", "citation_ok", "stable")},
                "saved_atomic_calls_in_sft": rep.get("saved_atomic_calls_in_sft"),
                "saved_decision_rounds_in_sft": rep.get("saved_decision_rounds_in_sft"),
            })

        for t in trials:
            if len(insufficient_rows) >= n_per_group:
                break
            if t.get("error"):
                continue
            if _trial_ok_em(t, gold) != 1:
                continue
            lab = labels_by_prefix.get(t.get("prefix_index")) or {}
            if lab.get("safe_stop"):
                continue
            insufficient_rows.append({
                "query_id": qid,
                "category": "correct_but_insufficient",
                "source": "probe_trial",
                "question": gold.get("question"),
                "prefix_index": t.get("prefix_index"),
                "prefix_messages": _prefix_msgs(qid, t.get("prefix_index")),
                "trial": {"seed": t.get("seed"), "answer": t.get("answer"),
                          "citations": t.get("citations"),
                          "trial_input_hash": t.get("trial_input_hash")},
                "verdict_reasons": lab.get("reasons") or [],
                "label": {k: lab.get(k) for k in
                          ("safe_stop", "coverage", "answer_ok", "citation_ok", "stable")},
            })

        # 轨迹级"答对但不充分"：最终回答 EM=1 但 gold 支持未全部可见（03 §7 premature）
        if len(insufficient_rows) < n_per_group:
            row_tr = rows_by_qid.get(qid) or src_by_qid.get(qid) or {}
            msgs = row_tr.get("messages") or []
            if msgs and _answer_em(str(row_tr.get("final_answer") or ""), gold) == 1:
                cov = visible_gold_coverage(msgs, gold)
                if cov.coverage != 1:
                    insufficient_rows.append({
                        "query_id": qid,
                        "category": "correct_but_insufficient",
                        "source": "trajectory_final",
                        "question": gold.get("question"),
                        "prefix_index": None,
                        "prefix_messages": msgs,
                        "trial": {"seed": "trajectory_final",
                                  "answer": row_tr.get("final_answer"),
                                  "citations": row_tr.get("citations")},
                        "verdict_reasons": ["trajectory_final_state",
                                            "gold_support_not_all_visible_at_final"],
                        "label": {"safe_stop": False, "coverage": cov.coverage,
                                  "covered": [list(p) for p in cov.covered],
                                  "missing": [list(p) for p in cov.missing]},
                    })

        if (not rep.get("safe_stop_applied") and not rep.get("anchor")
                and "no_safe_prefix" in (rep.get("reject_reasons") or [])
                and len(hard_rows) < n_per_group):
            src = src_by_qid.get(qid) or {}
            hard_rows.append({
                "query_id": qid,
                "category": "hard_no_transform",
                "question": gold.get("question"),
                "reject_reasons": rep.get("reject_reasons") or [],
                "b_trajectory": {"final_answer": src.get("final_answer"),
                                 "citations": src.get("citations"),
                                 "stats": src.get("stats"),
                                 "messages": src.get("messages") or []},
                "probe_labels": list(rep.get("labels") or []),
            })

    files = {
        "transformed_success.jsonl": success_rows,
        "correct_but_insufficient.jsonl": insufficient_rows,
        "hard_no_transform.jsonl": hard_rows,
    }
    for name, rows in files.items():
        write_jsonl(out / name, rows)
    summary = {
        "n_per_group_target": n_per_group,
        "counts": {name.replace(".jsonl", ""): len(rows) for name, rows in files.items()},
        "shortfall": {name.replace(".jsonl", ""): max(0, n_per_group - len(rows))
                      for name, rows in files.items()},
        "files": {name: str(out / name) for name in files},
        "note": "03 §6 训练数据 QA 导出（20/20/20）：带前缀、引用与裁决理由；非部署标签",
    }
    write_json(out / "qa_export_report.json", summary)
    return summary


def build_strict_audit_material(
    sample_gold: dict,
    *,
    probe_trial: ProbeTrial | None = None,
    prefix_messages: Sequence[dict] | None = None,
    teacher_replay: Callable[..., str] | None = None,
    training_query_ids: Iterable[str] = (),
    eval_query_ids: Iterable[str] = (),
) -> dict:
    """为 audit_no_leakage 构造 03 §6 检查 3-6 的验证素材。

    素材由**真实 gold 支持句**派生的最小反例（合成前缀），用于验证检查器本身：
    - hidden_gold：只给题面不给任何证据（支持句在 store 但未呈现）=> coverage=0；
    - partial_*：只呈现 gold 句前一半 => 不计完整可见；
    - bad_sid_trial：引用有效 doc_id + 错误 sid => 判伪造；
    - tool_error_*：工具错误文本里含答案字符串 => 不产生充分性正标签。
    probe_trial/prefix_messages 优先用调用方的真实试答（检查 1/2/7）；缺失时交由
    audit_no_leakage 记 NOT_RUN，不虚构。
    """
    gold_pairs = [(str(g["doc_id"]), int(g["sid"])) for g in sample_gold.get("gold_support") or []]
    if not gold_pairs:
        raise ValueError("sample_gold has no gold_support to derive audit cases from")
    doc_id, sid = gold_pairs[0]
    answer = str(sample_gold.get("answer", ""))

    # 检查 3：题面在、证据不在
    hidden_prefix = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": str(sample_gold.get("question", ""))},
    ]
    # 检查 4：只呈现半句（句长取真实 gold 句长：sentence_lengths 缺省合成 20 字符句）
    lengths_raw = sample_gold.get("sentence_lengths") or {}
    full_len = None
    for k, v in lengths_raw.items():
        if (isinstance(k, str) and k == f"{doc_id}#{sid}") or (isinstance(k, (list, tuple))
                                                               and list(k) == [doc_id, sid]):
            full_len = int(v)
    if full_len is None:
        full_len = 20  # 句长未知时的最小合成句
    half = 0 if full_len <= 1 else max(1, full_len // 2)
    partial_text = "x" * half
    partial_prefix = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": str(sample_gold.get("question", ""))},
        {"role": "assistant", "content": "", "tool_calls": [
            {"type": "function", "id": "call_0",
             "function": {"name": "read", "arguments": {"doc_id": doc_id, "start_sid": sid,
                                                        "start_offset": 0, "expand": False}}}]},
        {"role": "tool", "tool_call_id": "call_0", "content": json.dumps({
            "doc_id": doc_id, "title": "t", "window_start": {"sid": sid, "offset": 0},
            "next_cursor": None,
            "sentences": [{"sid": sid, "text": partial_text, "start_offset": 0,
                           "end_offset": half, "is_complete": False}],
        }, ensure_ascii=False, separators=(",", ":"))},
    ]
    # 检查 5：doc 有效、sid 无效的引用
    bad_sid_trial = ProbeTrial(
        seed=FIXED_PROBE_SEEDS[0], trial_input_hash=sha256_json(hidden_prefix),
        messages=list(hidden_prefix), sampling={"seed": FIXED_PROBE_SEEDS[0]},
        output=json.dumps({"answer": answer,
                           "citations": [{"doc_id": doc_id, "sentence_ids": [sid + 999]}]}),
        answer=answer,
        citations=[{"doc_id": doc_id, "sentence_ids": [sid + 999]}],
    )
    # 检查 6：工具错误文本含答案字符串
    tool_error_prefix = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": str(sample_gold.get("question", ""))},
        {"role": "assistant", "content": "", "tool_calls": [
            {"type": "function", "id": "call_0",
             "function": {"name": "search", "arguments": {"query": "q", "top_k": 5}}}]},
        {"role": "tool", "tool_call_id": "call_0", "content": json.dumps({
            "error": {"code": "tool_error",
                      "message": f"internal error while parsing: {answer}"},
        }, ensure_ascii=False, separators=(",", ":"))},
    ]

    # 检查 3 用的 hidden gold：支持句在 doc store 但**未呈现**（合成隐藏 doc），
    # 与真实前缀解耦——无论真实试答前缀内容如何，都必须 coverage=0
    hidden_gold = {
        "answer": answer,
        "answer_aliases": list(sample_gold.get("answer_aliases") or []),
        "question": str(sample_gold.get("question", "")),
        "gold_support": [{"doc_id": "d_audit_hidden", "sid": 0}],
        "sentence_lengths": {"d_audit_hidden#0": 20},
    }

    material: dict = {
        "hidden_gold": hidden_gold,
        "partial_prefix": partial_prefix,
        "partial_pair": (doc_id, sid),
        "partial_length": full_len,   # 完整句长：半句片段 [0,half) 不得计完整可见
        "bad_sid_trial": bad_sid_trial,
        "tool_error_prefix": tool_error_prefix,
        "tool_error_gold": dict(sample_gold),
        "training_query_ids": list(training_query_ids),
        "eval_query_ids": list(eval_query_ids),
        "material_source": "real" if probe_trial is not None else "synthetic",
    }
    if probe_trial is not None and prefix_messages is not None:
        material["probe_trial"] = probe_trial
        material["prefix_messages"] = list(prefix_messages)
    else:
        # 无真实试答时用最小合成试答（如实标 synthetic），保证检查 1/7 仍被行使
        synth_trial = ProbeTrial(
            seed=FIXED_PROBE_SEEDS[0], trial_input_hash=sha256_json(hidden_prefix),
            messages=list(hidden_prefix), sampling={"seed": FIXED_PROBE_SEEDS[0]},
            output=json.dumps({"answer": answer,
                               "citations": [{"doc_id": doc_id, "sentence_ids": [sid]}]}),
            answer=answer,
            citations=[{"doc_id": doc_id, "sentence_ids": [sid]}],
        )
        material["probe_trial"] = synth_trial
        material["prefix_messages"] = list(hidden_prefix)
    if teacher_replay is not None:
        material["teacher_replay"] = teacher_replay
    return material
