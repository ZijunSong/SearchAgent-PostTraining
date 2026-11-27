"""transforms/parallelize.py —— 实验 B：A→B 保守批量转换（02 §4）。

契约要点（02 §3/§4）：
- 最低风险转换先做 read-read：相邻两个 read 仅当两个 doc_id 在**第一个 read 之前**已被发现，
  且第二个 read 参数不依赖第一个 read 返回内容时，才合并为同一个 assistant turn；
  删除中间多余 assistant 边界，保留两份工具结果、正文、顺序与其后行为；
  重放校验 observation hash（真实工具重新返回内容必须与原轨迹逐字节一致）。
- search-search 批次走生成路线：把**批次前可见历史**交给冻结教师，输出最多两个此时可执行的查询；
  不给后续搜索结果或 gold。离线执行并继续真实 rollout，再按共同答案与证据标准筛选。
- 依赖检查至少拒绝：未知 doc_id、工具结果占位符、由后续观察才出现的实体。
  文字层面的“未出现过”不是严格语义独立证明；无法可靠确认时保持串行（保守回退）。
- 转换失败一律回退该 query 原始 A 轨迹（仍是合法 B 单调用行为）；一题一条、不删题。
  记录 parallel_transform_applied / 最大批次宽度 / 前后轮数 / 拒绝原因。

接口（契约 transforms API）：
    consolidate_reads(trajectory) -> ConsolidationResult（.trajectory + .report）
    propose_batch(prefix, frozen_teacher) -> CandidateBatch
    validate_dependencies(prefix_snapshot, batch) -> DependencyReport
    replay_and_continue(prefix, batch, tool_env, frozen_teacher) -> Trajectory
    validate_quality(trajectory, private_gold) -> report
    transform_a_to_b(...) -> ParallelTransformResult（主入口）
    transform_dataset_a_to_b(...) -> 数据集级报告（8192 一题一条不变量）
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Sequence

from ..config import BUDGET_CONTRACT
from ..protocols.final_answer import parse_final_answer
from ..protocols.messages import parse_tool_calls_qwen3_coder, split_assistant_response
from ..protocols.tools import ALLOWED_TOOLS, READ_TOOL, SEARCH_TOOL, coerce_arguments
from ..protocols.visibility import VisibilityState
from ..utils.hashing import sha256_json, sha256_text

# 最多批次宽度（02 §1：每回合最多 2 个工具）
MAX_CALLS_PER_TURN_B = 2
# 每题最多批次提案次数（02 §4.3）
MAX_BATCH_PROPOSALS = 2

# 占位符词表：批次参数里出现即拒绝（02 §4.2 “工具结果占位符”）
_PLACEHOLDER_TOKENS = {
    "TODO", "FIXME", "TBD", "PLACEHOLDER", "UNKNOWN", "XXX", "FILL",
    "NONE", "NULL", "N/A", "NA", "?", "...", "TO_FILL", "FILL_ME",
}
_PLACEHOLDER_RE = re.compile(r"^[A-Z][A-Z0-9_]{2,}_(PLACEHOLDER|TOKEN|VALUE|ID)$")


def _is_placeholder(value: Any) -> bool:
    s = str(value).strip()
    if not s:
        return True
    up = s.upper()
    return up in _PLACEHOLDER_TOKENS or bool(_PLACEHOLDER_RE.match(up))


_TOKEN_RE = re.compile(r"[0-9A-Za-z_]{3,}")


def _lex_tokens(text: str) -> set[str]:
    """词法 token（小写、长度>=3）；用于“实体来源”保守判定，不承担语义独立证明。"""
    return {t.lower() for t in _TOKEN_RE.findall(text or "")}


# ---------------------------------------------------------------------------
# 轨迹 / 消息结构小工具（轨迹 schema 见 data.demonstrations.REQUIRED_TRAJECTORY_FIELDS）
# ---------------------------------------------------------------------------

def trajectory_messages(trajectory: dict | Sequence[dict]) -> list[dict]:
    """接受轨迹 dict 或消息列表，返回 OpenAI 风格消息列表（防御性拷贝）。"""
    msgs = trajectory["messages"] if isinstance(trajectory, dict) else trajectory
    if not isinstance(msgs, list) or not msgs:
        raise ValueError("trajectory messages must be a non-empty list")
    return [dict(m) for m in msgs]


def _tool_calls_of(msg: dict) -> list[dict]:
    out = []
    for i, tc in enumerate(msg.get("tool_calls") or []):
        fn = tc.get("function") or {}
        args = fn.get("arguments") or {}
        if isinstance(args, str):
            args = json.loads(args) if args else {}
        out.append({
            "name": str(fn.get("name", "")),
            "arguments": dict(args),
            "id": str(tc.get("id") or f"call_{i}"),
        })
    return out


def _make_assistant_msg(content: str, calls: Sequence[dict]) -> dict:
    return {
        "role": "assistant",
        "content": content or "",
        "tool_calls": [
            {"type": "function", "id": c["id"],
             "function": {"name": c["name"], "arguments": dict(c["arguments"])}}
            for c in calls
        ],
    }


def _make_tool_msg(call_id: str, content: str) -> dict:
    return {"role": "tool", "content": content or "", "tool_call_id": call_id}


@dataclass
class _Segment:
    """一个 assistant 回合段：assistant 消息 + 其后连续 tool 结果。"""

    assistant_index: int
    calls: list[dict] = field(default_factory=list)
    tool_indices: list[int] = field(default_factory=list)


def _segments(messages: Sequence[dict]) -> list[_Segment]:
    segs: list[_Segment] = []
    i = 0
    while i < len(messages):
        m = messages[i]
        if m.get("role") == "assistant":
            seg = _Segment(assistant_index=i, calls=_tool_calls_of(m))
            j = i + 1
            while j < len(messages) and messages[j].get("role") == "tool":
                seg.tool_indices.append(j)
                j += 1
            segs.append(seg)
            i = j
        else:
            i += 1
    return segs


def _search_doc_ids(payload: str) -> list[str]:
    """search 标准 observation -> doc_id 列表（解析失败返回空，不猜）。"""
    try:
        obj = json.loads(payload)
    except (json.JSONDecodeError, TypeError):
        return []
    rows = obj.get("results") if isinstance(obj, dict) else None
    if not isinstance(rows, list):
        return []
    return [str(r["doc_id"]) for r in rows if isinstance(r, dict) and r.get("doc_id")]


def _discovered_before(messages: Sequence[dict], segs: Sequence[_Segment], seg_idx: int) -> set[str]:
    """seg_idx 之前（不含本段）所有 search 结果揭示的 doc_id。"""
    found: set[str] = set()
    for seg in segs[:seg_idx]:
        for call, t_idx in zip(seg.calls, seg.tool_indices):
            if call["name"] == SEARCH_TOOL:
                found.update(_search_doc_ids(messages[t_idx].get("content", "")))
    return found


def observation_hash(content: str) -> str:
    """标准 observation 内容哈希（重放校验口径）。"""
    return sha256_text(content or "")


def _assistant_rounds(messages: Sequence[dict]) -> int:
    return sum(1 for m in messages if m.get("role") == "assistant")


def _max_batch_width(messages: Sequence[dict]) -> int:
    widths = [len(_tool_calls_of(m)) for m in messages if m.get("role") == "assistant"]
    return max(widths) if widths else 0


def _parse_read_cursor(payload: str) -> dict | None:
    """read 标准 observation 的 next_cursor（无则 None）。"""
    try:
        obj = json.loads(payload)
    except (json.JSONDecodeError, TypeError):
        return None
    if not isinstance(obj, dict):
        return None
    cur = obj.get("next_cursor")
    return dict(cur) if isinstance(cur, dict) else None


# ---------------------------------------------------------------------------
# 依赖检查（02 §4.2）
# ---------------------------------------------------------------------------

@dataclass
class DependencyReport:
    """批次依赖检查结果：ok=False 时必须保持串行。"""

    ok: bool
    reasons: list[str] = field(default_factory=list)
    per_call: list[dict] = field(default_factory=list)
    checked: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {"ok": self.ok, "reasons": list(self.reasons),
                "per_call": [dict(c) for c in self.per_call], "checked": dict(self.checked)}


def validate_dependencies(prefix_snapshot: dict, batch: "CandidateBatch | Sequence[dict]") -> DependencyReport:
    """检查批次参数是否全部由批次前可见信息可靠支撑（02 §4.2）。

    prefix_snapshot 键：
      - discovered_docs: 前缀结束时已发现 doc_id 集合（必填）
      - visible_text: 前缀全部模型可见文本（用于实体来源判定；缺失时该检查记 unverified）
      - later_observation_text: 前缀之后才出现的观察文本（用于区分“后续观察实体”）
    拒绝：未知 doc_id / 占位符 / 由后续观察才出现的实体；无法可靠确认时保持串行。
    """
    calls = list(batch.calls) if isinstance(batch, CandidateBatch) else [dict(c) for c in batch]
    reasons: list[str] = []
    per_call: list[dict] = []
    discovered = {str(d) for d in (prefix_snapshot.get("discovered_docs") or [])}
    visible_text = str(prefix_snapshot.get("visible_text") or "")
    later_text = prefix_snapshot.get("later_observation_text")
    checked = {"unknown_doc_id": True, "placeholder": True,
               "entity_from_later_observation": later_text is not None}

    if not calls:
        return DependencyReport(False, ["empty_batch"], [], checked)
    if len(calls) > MAX_CALLS_PER_TURN_B:
        reasons.append(f"batch width {len(calls)} exceeds max {MAX_CALLS_PER_TURN_B}")

    for idx, call in enumerate(calls):
        entry: dict[str, Any] = {"index": idx, "name": call.get("name"), "ok": True, "reasons": []}
        name = str(call.get("name") or "")
        if name not in ALLOWED_TOOLS:
            entry["ok"] = False
            entry["reasons"].append("unknown_tool")
            reasons.append(f"call[{idx}]: unknown tool {name!r}")
            per_call.append(entry)
            continue
        try:
            args = coerce_arguments(name, call.get("arguments") or {})
        except ValueError as e:
            entry["ok"] = False
            entry["reasons"].append(f"invalid_arguments:{e}")
            reasons.append(f"call[{idx}]: invalid arguments: {e}")
            per_call.append(entry)
            continue
        entry["arguments"] = args

        # 1) 未知 doc_id（read 必须已在前缀中发现；本批 search 结果不能供同批 read 用）
        if name == READ_TOOL:
            doc_id = str(args["doc_id"])
            if doc_id not in discovered:
                entry["ok"] = False
                entry["reasons"].append("unknown_doc_id")
                reasons.append(f"call[{idx}]: doc_id {doc_id!r} not discovered before the batch")

        # 2) 占位符
        for key, value in args.items():
            if key in ("top_k", "start_sid", "start_offset", "expand"):
                continue
            if _is_placeholder(value):
                entry["ok"] = False
                entry["reasons"].append(f"placeholder:{key}")
                reasons.append(f"call[{idx}]: argument {key} looks like a placeholder: {value!r}")

        # 3) 由后续观察才出现的实体
        if later_text is not None:
            later_only = _lex_tokens(str(later_text)) - _lex_tokens(visible_text)
            hits: set[str] = set()
            for key, value in args.items():
                hits |= (_lex_tokens(str(value)) & later_only)
            if hits:
                entry["ok"] = False
                entry["reasons"].append("entity_from_later_observation")
                reasons.append(
                    f"call[{idx}]: argument references entity/ies only present in later observations: "
                    f"{sorted(hits)[:5]}")
        else:
            entry.setdefault("warnings", []).append("entity_origin_unverified")

        per_call.append(entry)

    return DependencyReport(ok=not reasons, reasons=reasons, per_call=per_call, checked=checked)


# ---------------------------------------------------------------------------
# 教师批次提案（02 §4.2 生成路线）
# ---------------------------------------------------------------------------

@dataclass
class CandidateBatch:
    """冻结教师对批次前历史给出的候选工具批次。"""

    calls: list[dict] = field(default_factory=list)
    teacher_text: str = ""
    input_hash: str = ""
    errors: list[str] = field(default_factory=list)
    source: str = "teacher_proposal"

    @property
    def ok(self) -> bool:
        return not self.errors and bool(self.calls)

    def to_dict(self) -> dict:
        return {"calls": [dict(c) for c in self.calls], "input_hash": self.input_hash,
                "errors": list(self.errors), "source": self.source}


def propose_batch(
    prefix: dict | Sequence[dict],
    frozen_teacher: Callable[..., str],
    *,
    seed: int = 0,
    max_tokens: int = 512,
) -> CandidateBatch:
    """给冻结教师**批次前可见历史**，请其输出最多两个此时可执行的查询（02 §4.2）。

    - 教师只看 prefix，不接收后续搜索结果或 gold 标签；
    - 输出 >2 个调用、解析错误或 0 个调用都记为错误批次（不静默截断）。
    """
    msgs = trajectory_messages(prefix)
    input_hash = sha256_json(msgs)
    text = _call_teacher(frozen_teacher, msgs, seed=seed, max_tokens=max_tokens)
    calls_raw, parse_errors = parse_tool_calls_qwen3_coder(text)
    errors = [f"parse:{e}" for e in parse_errors]
    calls = [{"name": c.name, "arguments": dict(c.arguments)} for c in calls_raw]
    if not calls:
        errors.append("no_calls")
    if len(calls) > MAX_CALLS_PER_TURN_B:
        errors.append(f"too_many_calls:{len(calls)}")
    return CandidateBatch(calls=calls, teacher_text=text, input_hash=input_hash, errors=errors)


def _call_teacher(frozen_teacher: Callable[..., str], messages: list[dict], *,
                  seed: int, max_tokens: int) -> str:
    """教师鸭子类型：callable(messages, seed=..., max_tokens=...) -> str。"""
    try:
        out = frozen_teacher(messages, seed=seed, max_tokens=max_tokens)
    except TypeError:
        out = frozen_teacher(messages)
    return str(out)


# ---------------------------------------------------------------------------
# read-read 合并（02 §4.1）
# ---------------------------------------------------------------------------

@dataclass
class ConsolidationResult:
    """consolidate_reads 结果：合并后的轨迹 + 转换报告。"""

    trajectory: dict
    report: dict = field(default_factory=dict)


def _pair_independent(
    messages: Sequence[dict],
    segs: Sequence[_Segment],
    k: int,
) -> tuple[bool, list[str], dict]:
    """相邻两段 read-read 是否允许合并（保守；不确定即拒绝）。"""
    reasons: list[str] = []
    seg_a, seg_b = segs[k], segs[k + 1]
    info: dict = {}
    if len(seg_a.calls) != 1 or len(seg_b.calls) != 1:
        return False, ["not_single_call_turns"], info
    call_a, call_b = seg_a.calls[0], seg_b.calls[0]
    if call_a["name"] != READ_TOOL or call_b["name"] != READ_TOOL:
        return False, ["not_read_read"], info
    try:
        args_a = coerce_arguments(READ_TOOL, call_a["arguments"])
        args_b = coerce_arguments(READ_TOOL, call_b["arguments"])
    except ValueError as e:
        return False, [f"invalid_arguments:{e}"], info

    # 两个 doc_id 都必须在**第一个 read 之前**已发现
    discovered = _discovered_before(messages, segs, k)
    info["discovered_before_first_read"] = sorted(discovered)
    if args_a["doc_id"] not in discovered:
        reasons.append("first_read_doc_not_discovered_before_pair")
    if args_b["doc_id"] not in discovered:
        reasons.append("second_read_doc_discovered_by_same_or_later_action")

    # 第二个 read 参数不得依赖第一个 read 返回内容
    obs_a = messages[seg_a.tool_indices[0]].get("content", "") if seg_a.tool_indices else ""
    cursor = _parse_read_cursor(obs_a)
    if cursor is not None and args_b["doc_id"] == args_a["doc_id"]:
        if (int(args_b["start_sid"]), int(args_b["start_offset"])) == (
                int(cursor.get("sid", -1)), int(cursor.get("offset", -1))):
            reasons.append("second_read_continues_first_read_next_cursor")
    for key, value in args_b.items():
        if key in ("top_k", "start_sid", "start_offset", "expand"):
            continue
        if _is_placeholder(value):
            reasons.append(f"second_read_placeholder_argument:{key}")
    prefix_text = "".join(
        str(m.get("content") or "") for m in messages[: seg_a.assistant_index])
    later_only = _lex_tokens(obs_a) - _lex_tokens(prefix_text)
    hits: set[str] = set()
    for key, value in args_b.items():
        if key in ("top_k", "start_sid", "start_offset", "expand"):
            continue
        hits |= (_lex_tokens(str(value)) & later_only)
    if hits:
        reasons.append(f"second_read_argument_from_first_observation:{sorted(hits)[:5]}")

    return (not reasons), reasons, info


def consolidate_reads(trajectory: dict, *, tool_env: Any = None) -> ConsolidationResult:
    """保守 read-read 合并（02 §4.1）。

    - 只合并相邻两个单 read 回合，且两 doc_id 均在第一个 read 前已发现、第二参数不依赖第一返回；
    - 合并后保留两份实际工具结果（逐字节不变，observation hash 一致）与其后行为；
    - tool_env 提供时用真实工具重放两条 read 并校验 observation hash；
    - 任一校验失败保持串行，拒绝原因记入报告。
    """
    src = dict(trajectory)
    msgs = trajectory_messages(trajectory)
    segs = _segments(msgs)
    reject_reasons: list[str] = []
    merged_pairs = 0
    replay_checked = 0
    replay_ok = 0
    rounds_before = _assistant_rounds(msgs)

    k = 0
    while k + 1 < len(segs):
        ok, reasons, info = _pair_independent(msgs, segs, k)
        if not ok:
            if reasons and reasons != ["not_read_read"] and reasons != ["not_single_call_turns"]:
                reject_reasons.extend(reasons)
            k += 1
            continue
        seg_a, seg_b = segs[k], segs[k + 1]
        # 重放校验：真实工具重新返回内容必须与原轨迹 observation hash 相同
        if tool_env is not None:
            replay_checked += 1
            mismatches = []
            original_error = False
            try:
                for seg in (seg_a, seg_b):
                    call = seg.calls[0]
                    original = msgs[seg.tool_indices[0]].get("content", "")
                    # 原轨迹该调用本身就是工具失败（如历史 "Event loop is closed"）：
                    # 无观察可验，保守不合并，但不属重放不一致（strict 不应误杀）
                    try:
                        _o = json.loads(original) if isinstance(original, str) else {}
                        if isinstance(_o, dict) and "error" in _o:
                            original_error = True
                            break
                    except Exception:  # noqa: BLE001
                        pass
                    payload = _call_tool(tool_env, call["name"], call["arguments"])
                    if observation_hash(payload) != observation_hash(original):
                        mismatches.append(call["id"])
            except ReplayError as e:
                # 工具环境不可用/重放失败：保守保持串行
                reject_reasons.append(f"replay_error:{e}")
                k += 1
                continue
            if original_error:
                reject_reasons.append("original_tool_error")
                k += 1
                continue
            if mismatches:
                reject_reasons.append(f"replay_hash_mismatch:{mismatches}")
                k += 1
                continue
            replay_ok += 1

        # 合并：删中间 assistant 边界；两工具结果与顺序原样保留
        merged_calls = [
            {"id": seg_a.calls[0]["id"], "name": seg_a.calls[0]["name"],
             "arguments": dict(seg_a.calls[0]["arguments"])},
            {"id": seg_b.calls[0]["id"], "name": seg_b.calls[0]["name"],
             "arguments": dict(seg_b.calls[0]["arguments"])},
        ]
        content_a = str(msgs[seg_a.assistant_index].get("content") or "")
        content_b = str(msgs[seg_b.assistant_index].get("content") or "")
        merged_content = content_a if not content_b else (
            content_a + ("\n" + content_b if content_a else content_b))
        new_msgs: list[dict] = []
        new_msgs.extend(msgs[: seg_a.assistant_index])
        new_msgs.append(_make_assistant_msg(merged_content, merged_calls))
        new_msgs.append(_make_tool_msg(seg_a.calls[0]["id"],
                                       msgs[seg_a.tool_indices[0]].get("content", "")))
        new_msgs.append(_make_tool_msg(seg_b.calls[0]["id"],
                                       msgs[seg_b.tool_indices[0]].get("content", "")))
        new_msgs.extend(msgs[seg_b.tool_indices[0] + 1 :])
        msgs = new_msgs
        merged_pairs += 1
        # 重新分段；合并后的段是 2-call 段，不再参与合并（最大批次宽度 2）
        segs = _segments(msgs)
        k += 1

    rounds_after = _assistant_rounds(msgs)
    out = dict(src)
    out["messages"] = msgs
    report = {
        "transform": "consolidate_reads",
        "merged_pairs": merged_pairs,
        "rounds_before": rounds_before,
        "rounds_after": rounds_after,
        "max_batch_width": _max_batch_width(msgs),
        "reject_reasons": reject_reasons,
        "replay_checked": replay_checked,
        "replay_ok": replay_ok,
        "observation_hashes": [observation_hash(m.get("content", ""))
                               for m in msgs if m.get("role") == "tool"],
    }
    return ConsolidationResult(trajectory=out, report=report)


# ---------------------------------------------------------------------------
# 重放并继续 rollout（02 §4.2）
# ---------------------------------------------------------------------------

class ReplayError(RuntimeError):
    """重放/继续 rollout 失败（调用方回退原始 A 轨迹）。"""


def _call_tool(tool_env: Any, name: str, arguments: dict) -> str:
    """工具环境鸭子类型：execute(name, args) 优先，否则同名方法；返回标准 observation 字符串。"""
    args = dict(arguments)
    try:
        if hasattr(tool_env, "execute"):
            payload = tool_env.execute(name, args)
        else:
            fn = getattr(tool_env, name, None)
            if fn is None:
                raise ReplayError(f"tool_env has no handler for {name!r}")
            payload = fn(**args)
    except ReplayError:
        raise
    except Exception as e:  # noqa: BLE001
        raise ReplayError(f"tool_env error for {name!r}: {type(e).__name__}: {e}") from e
    if isinstance(payload, str):
        return payload
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


def _update_visibility_from_payload(vis: VisibilityState, name: str, args: dict, payload: str) -> None:
    """按实际返回内容更新可见性（与 agent.loop 同口径）。"""
    if name == SEARCH_TOOL:
        vis.note_search_hit(str(args.get("query", "")), _search_doc_ids(payload),
                            call_index=0, batch_id=0)
    elif name == READ_TOOL and payload:
        try:
            obj = json.loads(payload)
        except json.JSONDecodeError:
            return
        doc_id = str(obj.get("doc_id") or args.get("doc_id") or "")
        if doc_id not in vis.discovered_docs:
            return
        sentence_texts: dict[int, str] = {}
        fragments: list[dict] = []
        for s in obj.get("sentences") or []:
            if not isinstance(s, dict) or "start_offset" not in s:
                continue
            sid = int(s["sid"])
            fragments.append({"sid": sid,
                              "start_offset": int(s["start_offset"]),
                              "end_offset": int(s["end_offset"])})
            # 完整句用片段文本定长；部分句用 end_offset+1 保守防误判整句可见
            if s.get("is_complete"):
                sentence_texts[sid] = str(s.get("text", ""))
            else:
                sentence_texts[sid] = "x" * (int(s["end_offset"]) + 1)
        if fragments:
            vis.note_read_window(doc_id, sentence_texts, fragments)


def replay_and_continue(
    prefix: dict | Sequence[dict],
    batch: CandidateBatch | Sequence[dict],
    tool_env: Any,
    frozen_teacher: Callable[..., str],
    *,
    query_id: str = "",
    seed: int = 0,
    budget: dict | None = None,
    max_calls_per_turn: int = MAX_CALLS_PER_TURN_B,
    counter: Any = None,
    teacher_revision: str = "frozen_teacher",
    sampling: dict | None = None,
) -> dict:
    """执行批次并继续真实 rollout（02 §4.2）。

    - 批次按模型输出顺序追加工具结果；继续 rollout 由冻结教师按前缀条件化生成；
    - 后续行为全部重新生成，不机械接回不再成立的后缀；
    - 失败（预算耗尽无合法 final、协议持续错误等）抛 ReplayError，由调用方回退 A 轨迹。
    """
    budget = dict(BUDGET_CONTRACT if budget is None else budget)
    calls = list(batch.calls) if isinstance(batch, CandidateBatch) else [dict(c) for c in batch]
    if not calls:
        raise ReplayError("empty batch")
    if len(calls) > max_calls_per_turn:
        raise ReplayError(f"batch width {len(calls)} exceeds max_calls_per_turn={max_calls_per_turn}")
    msgs = trajectory_messages(prefix)
    vis = VisibilityState()
    # 前缀可见性重放
    segs = _segments(msgs)
    for seg in segs:
        for call, t_idx in zip(seg.calls, seg.tool_indices):
            _update_visibility_from_payload(vis, call["name"], call["arguments"],
                                            msgs[t_idx].get("content", ""))
    atomic_calls = sum(len(s.tool_indices) for s in segs)
    generated = 0

    def _count(text: str) -> int:
        return int(counter.count(text)) if counter is not None else max(1, len(str(text).split()))

    # 执行批次（同一执行前快照验证后并发语义执行；结果按模型输出顺序落盘）
    snapshot_docs = set(vis.discovered_docs)
    dep = validate_dependencies(
        {"discovered_docs": sorted(snapshot_docs),
         "visible_text": "".join(str(m.get("content") or "") for m in msgs)},
        calls)
    if not dep.ok:
        raise ReplayError(f"batch dependency check failed: {dep.reasons}")
    next_call_id = 1 + max(
        (int(str(c["id"]).split("_")[-1]) for s in segs for c in s.calls
         if str(c["id"]).split("_")[-1].isdigit()), default=0)
    norm_calls = []
    for c in calls:
        norm_calls.append({"id": f"call_{next_call_id}", "name": c["name"],
                           "arguments": dict(c["arguments"])})
        next_call_id += 1
    payloads: list[str] = []
    for c in norm_calls:
        if atomic_calls >= int(budget["max_atomic_calls"]):
            raise ReplayError("atomic call budget exhausted during batch replay")
        payloads.append(_call_tool(tool_env, c["name"], c["arguments"]))
        atomic_calls += 1
    msgs.append(_make_assistant_msg("", norm_calls))
    for c, payload in zip(norm_calls, payloads):
        msgs.append(_make_tool_msg(c["id"], payload))
        _update_visibility_from_payload(vis, c["name"], c["arguments"], payload)

    # 继续真实 rollout：后续条件不成立的行为一律重新生成
    assistant_turns = _assistant_rounds(msgs)
    final_text = ""
    max_turns = int(budget["max_assistant_turns"])
    while assistant_turns < max_turns:
        text = _call_teacher(frozen_teacher, msgs, seed=seed,
                             max_tokens=int(budget["max_new_tokens_per_turn"]))
        generated += _count(text)
        if generated > int(budget["max_generated_tokens_per_episode"]):
            raise ReplayError("generated token budget exceeded during replay rollout")
        _, calls_new, parse_errors, is_final = split_assistant_response(text)
        assistant_turns += 1
        if is_final:
            res = parse_final_answer(text)
            if res.ok and res.final is not None:
                msgs.append(_make_assistant_msg(text, []))
                final_text = text
                break
            # 畸形 final：继续给一次反馈机会的语义下直接失败（离线转换不做无限重试）
            raise ReplayError(f"malformed final during replay: {res.error}")
        if parse_errors or not calls_new:
            raise ReplayError(f"protocol error during replay: {parse_errors or 'no_calls'}")
        if len(calls_new) > max_calls_per_turn:
            raise ReplayError(f"too_many_calls during replay: {len(calls_new)}")
        if atomic_calls + len(calls_new) > int(budget["max_atomic_calls"]):
            raise ReplayError("atomic call budget exhausted during replay rollout")
        ids = []
        for i, c in enumerate(calls_new):
            ids.append(f"call_r{assistant_turns}_{i}")
        norm = [{"id": i, "name": c.name, "arguments": dict(c.arguments)}
                for i, c in zip(ids, calls_new)]
        outs = [_call_tool(tool_env, c["name"], c["arguments"]) for c in norm]
        msgs.append(_make_assistant_msg(text, norm))
        for c, payload in zip(norm, outs):
            msgs.append(_make_tool_msg(c["id"], payload))
            _update_visibility_from_payload(vis, c["name"], c["arguments"], payload)
            atomic_calls += 1
    else:
        raise ReplayError("no legal final answer within assistant turn budget")

    res = parse_final_answer(final_text)
    if not res.ok or res.final is None:  # 上面已验证；防御性再查
        raise ReplayError(f"final answer failed re-validation: {res.error}")
    citations = [{"doc_id": c.doc_id, "sentence_ids": list(c.sentence_ids)}
                 for c in res.final.citations]
    return {
        "trajectory_id": f"b_replay_{query_id or 'unknown'}_{sha256_json(msgs)[:8]}",
        "query_id": query_id,
        "messages": msgs,
        "final_answer": res.final.answer,
        "citations": citations,
        "observed_pairs": sorted([list(p) for p in vis.visible_pairs()]),
        "stats": {
            "atomic_calls": atomic_calls,
            "assistant_turns": _assistant_rounds(msgs),
            "generated_tokens": generated,
            "max_tokens_per_turn": int(budget["max_new_tokens_per_turn"]),
            "budget_forced_final": False,
            "generated_tokens_basis": "tokenizer" if counter is not None else "word_fallback",
        },
        "seed": seed,
        "teacher_revision": teacher_revision,
        "sampling": dict(sampling or {}),
        "replay": {"batch_input_hash": batch.input_hash if isinstance(batch, CandidateBatch) else "",
                   "replayed": True},
    }


# ---------------------------------------------------------------------------
# 质量验证（02 §4.2 共同答案与证据标准）
# ---------------------------------------------------------------------------

def validate_quality(trajectory: dict, private_gold: dict) -> dict:
    """按共同合格标准验证重放轨迹（EM=1 + gold 支持全观察 + 引用可见 + support P/R + 预算）。

    private_gold 仅离线 judge 使用（02 §4.2 / 03 §2）；模型输入与工具服务不得接收。
    复用 data.demonstrations.qualify_trajectory 保持单一判定实现。
    """
    from ..data.demonstrations import qualify_trajectory

    result = qualify_trajectory(trajectory, private_gold, budget=BUDGET_CONTRACT)
    return {"ok": result.ok, "reasons": list(result.reasons), "metrics": dict(result.metrics)}


# ---------------------------------------------------------------------------
# 主入口：transform_a_to_b
# ---------------------------------------------------------------------------

@dataclass
class ParallelTransformResult:
    """A→B 单条转换结果：最终轨迹（失败=原 A）+ 完整报告。"""

    trajectory: dict
    report: dict = field(default_factory=dict)

    @property
    def applied(self) -> bool:
        return bool(self.report.get("parallel_transform_applied"))


def transform_a_to_b(
    trajectory: dict,
    *,
    tool_env: Any = None,
    frozen_teacher: Callable[..., str] | None = None,
    private_gold: dict | None = None,
    max_batch_proposals: int = MAX_BATCH_PROPOSALS,
    seed: int = 0,
    counter: Any = None,
    budget: dict | None = None,
) -> ParallelTransformResult:
    """主入口（02 §4.3）：read-read 合并 -> 最多 2 个批次提案 -> 验证 -> 失败回退原始 A 轨迹。

    顺序固定：1) 保守 read-read 合并；2) 对可用前缀最多 max_batch_proposals 次教师批次提案；
    3) 依赖验证 + 真实重放 + validate_quality；4) 任一步失败使用该 query 原始 A 轨迹。
    报告记录 parallel_transform_applied / 最大批次宽度 / 前后轮数 / 拒绝原因。
    """
    src = dict(trajectory)
    original_rounds = _assistant_rounds(trajectory_messages(src))
    reject_reasons: list[str] = []
    proposals_tried = 0

    consolidation = consolidate_reads(src, tool_env=tool_env)
    current = consolidation.trajectory
    reject_reasons.extend(consolidation.report.get("reject_reasons", []))

    # 教师批次提案路径（可选；缺 tool_env / frozen_teacher 时如实记原因，不虚构转换）
    adopted_replay = False
    if frozen_teacher is not None and tool_env is not None and private_gold is not None:
        msgs_cur = trajectory_messages(current)
        segs_cur = _segments(msgs_cur)
        # 可用前缀：每个工具批次完整结束处（最后一个含工具结果的段之后）
        boundaries = [s.tool_indices[-1] + 1 for s in segs_cur if s.tool_indices]
        for boundary in boundaries:
            if proposals_tried >= max_batch_proposals:
                break
            prefix_msgs = msgs_cur[:boundary]
            proposals_tried += 1
            batch = propose_batch(prefix_msgs, frozen_teacher, seed=seed)
            if not batch.ok:
                reject_reasons.append(f"proposal_rejected:{batch.errors}")
                continue
            segs_p = _segments(prefix_msgs)
            discovered = _discovered_before(prefix_msgs, segs_p, len(segs_p))
            # 后续观察文本用于“后续观察实体”判定
            later_obs = "".join(str(m.get("content") or "")
                                for m in msgs_cur[boundary:]
                                if m.get("role") == "tool")
            snapshot = {
                "discovered_docs": sorted(discovered),
                "visible_text": "".join(str(m.get("content") or "") for m in prefix_msgs),
                "later_observation_text": later_obs,
            }
            dep = validate_dependencies(snapshot, batch)
            if not dep.ok:
                reject_reasons.append(f"dependency_rejected:{dep.reasons}")
                continue
            try:
                replayed = replay_and_continue(
                    prefix_msgs, batch, tool_env, frozen_teacher,
                    query_id=str(trajectory.get("query_id", "")), seed=seed,
                    budget=budget, counter=counter)
            except ReplayError as e:
                reject_reasons.append(f"replay_failed:{e}")
                continue
            quality = validate_quality(replayed, private_gold)
            if not quality["ok"]:
                reject_reasons.append(f"quality_rejected:{quality['reasons']}")
                continue
            current = replayed
            adopted_replay = True
            break
    elif frozen_teacher is None:
        reject_reasons.append("batch_proposal_skipped:no_frozen_teacher")
    elif tool_env is None:
        reject_reasons.append("batch_proposal_skipped:no_tool_env")
    elif private_gold is None:
        reject_reasons.append("batch_proposal_skipped:no_private_gold")

    final_msgs = trajectory_messages(current)
    applied = bool(consolidation.report.get("merged_pairs")) or adopted_replay
    report = {
        "transform": "a_to_b",
        "parallel_transform_applied": applied,
        "max_batch_width": _max_batch_width(final_msgs),
        "rounds_before": original_rounds,
        "rounds_after": _assistant_rounds(final_msgs),
        "merged_read_pairs": consolidation.report.get("merged_pairs", 0),
        "proposals_tried": proposals_tried,
        "adopted_teacher_batch": adopted_replay,
        "replay_verified": consolidation.report.get("replay_ok", 0),
        "reject_reasons": reject_reasons,
        "fallback_to_a": (not applied),
    }
    return ParallelTransformResult(trajectory=current, report=report)


def transform_dataset_a_to_b(
    trajectories: Iterable[dict],
    **kwargs: Any,
) -> dict:
    """数据集级 A→B 转换（02 §4.3）：8192 query 一题一条、query_id 集不变、不删题。

    返回 {"rows", "reports", "query_ids", "counts", "parallel_sft_signal", ...}。
    """
    rows: list[dict] = []
    reports: dict[str, dict] = {}
    seen: set[str] = set()
    input_ids: list[str] = []
    for traj in trajectories:
        qid = str(traj.get("query_id", ""))
        if not qid:
            raise ValueError("trajectory missing query_id")
        if qid in seen:
            raise ValueError(f"duplicate query_id in A dataset: {qid}")
        seen.add(qid)
        input_ids.append(qid)
        result = transform_a_to_b(traj, **kwargs)
        rows.append(result.trajectory)
        reports[qid] = result.report
    applied = sum(1 for r in reports.values() if r.get("parallel_transform_applied"))
    out_ids = [str(r.get("query_id", "")) for r in rows]
    if out_ids != input_ids:
        raise AssertionError("transform must preserve one row per query in order")
    return {
        "rows": rows,
        "reports": reports,
        "query_ids": out_ids,
        "counts": {"input": len(input_ids), "output": len(rows), "transformed": applied},
        "parallel_sft_signal": applied > 0,
        "transform_rate": (applied / len(rows)) if rows else 0.0,
    }
