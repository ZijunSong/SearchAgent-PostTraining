"""工具观察渲染（契约 04 §2-§4、00 §6.1）：search 预览渲染 + read 标准/抽取两种可见结果。

- `render_search`：标题 + doc_id + 原序排名 + preview；预览标注为 preview，不计完整句证据。
- `render_read_standard`：调 utils.tokens.fit_sentence_window 得到 <=1024 tokenizer tokens 的
  原文窗口（窗口/游标语义与 fit_sentence_window 逐字段一致）。
- `render_read_extractive`：D 模式（mode=extractive_sentences）：先标准窗口再在窗口内选句。
  expand=true 时返回与 standard **逐字一致** 的 payload；含超长单句片段时回退标准窗口并记
  `compression_fallback_reason`；渲染后不比标准返回更短时同样回退。
- `RenderedObservation`：payload（模型可见 JSON 字符串）、raw_tokens、visible_tokens、
  fragments（供 VisibilityState 更新）、compression_meta。
- offset 一律 Unicode code-point；选句不改写原文、不重新编号（sid 保持原号）。
- 选句打分只用公开信息（public_question + originating_search_query）做确定性词法匹配，
  与索引共用 lexical_tokens 规范化；压缩函数不接受 gold/答案/未来 query。
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Iterable

from .index import lexical_tokens
from ..utils.tokens import fit_sentence_window

# D 压缩默认配置（与 configs/experiments/D.yaml 的 compression 段一致，04 §3.2 初始参数）
DEFAULT_COMPRESSION_CONFIG: dict[str, Any] = {
    "mode": "extractive_sentences",
    "compress_search_preview": False,
    "raw_read_body_budget": 1024,
    "compact_read_body_budget": 512,
    "preserve_first_sentence": True,
    "preserve_neighbor_sentences": 1,
    "deduplicate_already_visible_sentences": True,
    "rewrite_history": False,
    "neural_compressor": None,
}

# 标准 read 正文窗口上限（00 §6.1：1,024 模型 tokenizer tokens，元数据另计）
DEFAULT_READ_MAX_TOKENS = 1024

# 已完整可见句的短引用标记（不是原文；原句仍在上下文中，visibility 保留，04 §3.3）
_REPEATED_MARKER = "[repeated] this sentence is already fully visible in context"
# 展开提示（只讲工具语义，不含协议闭合标记）
_EXPAND_HINT = (
    "use read with expand=true at the same cursor to get the full standard window; "
    "further pages need another read at next_cursor"
)


@dataclass
class RenderedObservation:
    """一次工具观察的模型可见结果及其审计信息（契约 retrieval/renderer API）。"""

    payload: str                 # 模型可见 JSON 字符串
    raw_tokens: int              # 未压缩正文 token 数（标准窗口正文；元数据另计）
    visible_tokens: int          # 实际可见正文 token 数
    fragments: list[dict] = field(default_factory=list)   # [{sid,start_offset,end_offset}] 供 visibility
    compression_meta: dict = field(default_factory=dict)  # 压缩审计（含 compression_fallback_reason）


# ---------------------------------------------------------------------------
# 通用小工具
# ---------------------------------------------------------------------------

def _json_dumps(obj: Any) -> str:
    """确定性紧凑 JSON（键序由调用方 dict 构造顺序固定）。"""
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


def _body_tokens(counter: Any, texts: Iterable[str]) -> int:
    """正文 token 计数：按行连接后真实 tokenizer 计数（不按字符估算）。"""
    return int(counter.count("\n".join(texts)))


def _fragments_of(window: dict) -> list[dict]:
    return [
        {"sid": int(s["sid"]), "start_offset": int(s["start_offset"]), "end_offset": int(s["end_offset"])}
        for s in window.get("sentences", [])
    ]


def _standard_payload(window: dict) -> str:
    """标准 read 可见 payload：doc_id/title/window_start/next_cursor/sentences。

    expand=true 必须与此 payload **逐字一致**；token 统计属元数据不入 payload。
    """
    return _json_dumps({
        "doc_id": window.get("doc_id", ""),
        "title": window.get("title", ""),
        "window_start": window.get("window_start"),
        "next_cursor": window.get("next_cursor"),
        "sentences": [
            {
                "sid": int(s["sid"]),
                "text": s["text"],
                "start_offset": int(s["start_offset"]),
                "end_offset": int(s["end_offset"]),
                "is_complete": bool(s["is_complete"]),
            }
            for s in window.get("sentences", [])
        ],
    })


def render_standard_window(window: dict, counter: Any, *, raw_tokens: int | None = None) -> RenderedObservation:
    """把一个标准原文窗口（fit_sentence_window 输出 + doc_id/title）渲染为 RenderedObservation。"""
    texts = [s["text"] for s in window.get("sentences", [])]
    used = int(window.get("token_count", _body_tokens(counter, texts))) if raw_tokens is None else int(raw_tokens)
    return RenderedObservation(
        payload=_standard_payload(window),
        raw_tokens=used,
        visible_tokens=used,
        fragments=_fragments_of(window),
        compression_meta={
            "mode": "standard",
            "raw_read_body_budget": used,
            "compression_fallback_reason": None,
        },
    )


# ---------------------------------------------------------------------------
# search 渲染
# ---------------------------------------------------------------------------

def render_search(
    results: list[dict],
    counter: Any,
    *,
    query: str = "",
    compress_search_preview: bool = False,
) -> RenderedObservation:
    """search 结果渲染：标题 + doc_id + 原序排名 + preview（00 §6.1）。

    - preview 已在建索引时按 <=128 tokenizer tokens 截断；此处原样保留并标注 is_preview。
    - 预览不计完整句证据：fragments 恒为空，不进入 visibility 完整句集合。
    - 04 §3.1：默认 compress_search_preview=false（v1 只压缩 read 正文）；显式打开时报
      NotImplementedError（单独子消融未实现，不用 TODO 冒充完成）。
    """
    if compress_search_preview:
        raise NotImplementedError(
            "compress_search_preview is not implemented in v1 (04 section 3.1: D first version compresses read body only)"
        )
    if not isinstance(results, list):
        raise ValueError("render_search: results must be a list")
    rows = []
    total = 0
    for item in results:
        preview = item.get("preview_text", "")
        total += int(counter.count(preview))
        rows.append({
            "rank": int(item.get("rank", len(rows) + 1)),
            "doc_id": item.get("doc_id", ""),
            "title": item.get("title", ""),
            "preview_text": preview,
            "is_preview": True,
        })
    payload = _json_dumps({
        "query": query,
        "results": rows,
        "preview_note": "preview_text is the document opening (<=128 tokens); previews are not complete-sentence evidence",
    })
    return RenderedObservation(
        payload=payload,
        raw_tokens=total,
        visible_tokens=total,
        fragments=[],
        compression_meta={
            "mode": "search_preview",
            "compress_search_preview": False,
            "preview_is_evidence": False,
            "n_results": len(rows),
            "compression_fallback_reason": None,
        },
    )


# ---------------------------------------------------------------------------
# read 渲染：标准窗口
# ---------------------------------------------------------------------------

def render_read_standard(
    doc: dict,
    start_sid: int,
    start_offset: int,
    counter: Any,
    max_tokens: int = DEFAULT_READ_MAX_TOKENS,
) -> RenderedObservation:
    """标准 read：调 fit_sentence_window 得到原文窗口并渲染（A/B/C 普通与 expand 相同口径）。"""
    from .index import sentence_texts

    texts = sentence_texts(doc)
    window = fit_sentence_window(counter, texts, max_tokens, start_sid, start_offset)
    window = {
        "doc_id": doc.get("doc_id", ""),
        "title": doc.get("title", ""),
        **window,
    }
    obs = render_standard_window(window, counter)
    obs.compression_meta["raw_read_body_budget"] = int(max_tokens)
    return obs


# ---------------------------------------------------------------------------
# read 渲染：D 抽取模式
# ---------------------------------------------------------------------------

def _merge_compression_config(cfg: dict | None) -> dict:
    out = dict(DEFAULT_COMPRESSION_CONFIG)
    if cfg:
        out.update(cfg)
    if out.get("mode") != "extractive_sentences":
        raise ValueError(f"unsupported compression.mode: {out.get('mode')!r}")
    if out.get("rewrite_history"):
        raise ValueError("compression.rewrite_history must be false (04 section 1: old context is kept)")
    if out.get("neural_compressor") is not None:
        raise ValueError("compression.neural_compressor must be null (04 section 1: no neural compressor in v1)")
    return out


def _coalesce_sid_ranges(sids: Iterable[int]) -> list[list[int]]:
    """有序 sid 列表 -> 连续区间 [[start, end_inclusive], ...]。"""
    out: list[list[int]] = []
    for sid in sorted(set(int(s) for s in sids)):
        if out and sid == out[-1][1] + 1:
            out[-1][1] = sid
        else:
            out.append([sid, sid])
    return out


def _score_sentences(entries: list[dict], question: str, search_query: str) -> dict[int, float]:
    """确定性词法匹配评分（04 §3.2 步骤 2）：公开问题 + 来源查询的词面共现计分。

    与索引共用 lexical_tokens 规范化；不使用 IDF 语料统计、不训练模型、不看 gold。
    """
    q_counts: dict[str, int] = {}
    for tok in lexical_tokens(f"{question or ''} {search_query or ''}"):
        q_counts[tok] = q_counts.get(tok, 0) + 1
    scores: dict[int, float] = {}
    for e in entries:
        s = 0.0
        t_counts: dict[str, int] = {}
        for tok in lexical_tokens(str(e.get("text", ""))):
            t_counts[tok] = t_counts.get(tok, 0) + 1
        for tok, qf in q_counts.items():
            s += float(t_counts.get(tok, 0) * qf)
        scores[int(e["sid"])] = s
    return scores


def select_extractive_sentences(
    window: dict,
    question: str,
    search_query: str,
    cfg: dict | None,
    counter: Any,
    *,
    visible_pairs: set[tuple[str, int]] | None = None,
    oversized_sids: set[int] | None = None,
) -> RenderedObservation:
    """D 抽取核心：在标准窗口内确定性选句，返回 RenderedObservation（契约 04 §3.2）。

    - window: 标准原文窗口（fit_sentence_window 输出 + doc_id/title；server /read 返回同构）。
    - visible_pairs: 当前上下文已完整可见的 (doc_id, sid)；开启去重时以短引用代替原文。
    - oversized_sids: 超长单句（整句 token 数 > raw 预算）的 sid；含此类部分句片段时直接
      回退标准窗口。为 None 时保守地把所有部分句片段当作超长单句处理。
    - 回退路径的 payload 与标准窗口逐字一致，原因记 compression_fallback_reason。
    """
    c = _merge_compression_config(cfg)
    raw_budget = int(c["raw_read_body_budget"])
    compact_budget = int(c["compact_read_body_budget"])
    preserve_first = bool(c["preserve_first_sentence"])
    neighbors = int(c["preserve_neighbor_sentences"])
    dedupe = bool(c["deduplicate_already_visible_sentences"])
    doc_id = str(window.get("doc_id", ""))

    def _standard() -> RenderedObservation:
        obs = render_standard_window(window, counter)
        obs.compression_meta["raw_read_body_budget"] = raw_budget
        return obs

    entries = list(window.get("sentences", []))
    if not entries:
        # 空窗口：无正文可压缩，原样返回
        obs = _standard()
        obs.compression_meta["compression_fallback_reason"] = "empty_window"
        return obs

    # 1) 超长单句片段 -> 直接回退标准窗口（00 §6.1 / 04 §3.2）
    for e in entries:
        sid = int(e["sid"])
        partial = not bool(e["is_complete"])
        if not partial:
            continue
        if oversized_sids is None or sid in oversized_sids:
            obs = _standard()
            obs.compression_meta["compression_fallback_reason"] = "oversized_sentence_fragment"
            return obs

    raw_tokens = int(window.get("token_count", _body_tokens(counter, [e["text"] for e in entries])))
    # 2) 窗口本身不超过紧凑预算 -> 原样返回，不产生额外摘要（04 §3.2 步骤 1）
    if raw_tokens <= compact_budget:
        obs = _standard()
        obs.compression_meta["passthrough_reason"] = "window_within_compact_budget"
        return obs

    visible = visible_pairs or set()
    # 3) 已完整可见句 -> 短引用（04 §3.3：仅对上下文中完整出现的同一 (doc_id,sid) 去重）
    reference_sids: list[int] = []
    real_entries: list[dict] = []
    for e in entries:
        sid = int(e["sid"])
        if dedupe and bool(e["is_complete"]) and (doc_id, sid) in visible:
            reference_sids.append(sid)
        else:
            real_entries.append(e)

    # 只在完整句中选句；部分句（非超长、被预算截尾/续读残段）不入选，按原文丢弃
    candidates = [e for e in real_entries if bool(e["is_complete"])]
    if not candidates:
        obs = _standard()
        obs.compression_meta["compression_fallback_reason"] = "no_complete_sentence_in_window"
        return obs

    scores = _score_sentences(candidates, question, search_query)
    by_sid = {int(e["sid"]): e for e in candidates}
    cand_order = sorted(by_sid, key=lambda s: (-scores[s], s))  # 分高优先，tie 用 sid 升序

    def _entries_tokens(sids: Iterable[int]) -> int:
        return _body_tokens(counter, [by_sid[s]["text"] for s in sorted(sids)])

    def _reference_tokens() -> int:
        if not reference_sids:
            return 0
        return _body_tokens(counter, [_REPEATED_MARKER] * len(reference_sids))

    selected: set[int] = set()
    base_cost = _reference_tokens()
    # 首句优先保留（04 §3.2 步骤 3：维持实体定义）
    if preserve_first:
        first_sid = min(by_sid)
        if base_cost + _entries_tokens([first_sid]) > compact_budget:
            obs = _standard()
            obs.compression_meta["compression_fallback_reason"] = "first_sentence_exceeds_compact_budget"
            return obs
        selected.add(first_sid)

    for sid in cand_order:
        if sid in selected:
            continue
        group = {sid}
        # 高分句的相邻句一并保留（preserve_neighbor_sentences 控制每侧数量）
        for step in range(1, neighbors + 1):
            for nb in (sid - step, sid + step):
                if nb in by_sid and nb not in selected:
                    group.add(nb)
        if base_cost + _entries_tokens(selected | group) <= compact_budget:
            selected |= group
            continue
        # 邻句放不下时退而只收本句
        if base_cost + _entries_tokens(selected | {sid}) <= compact_budget:
            selected.add(sid)

    if not selected:
        obs = _standard()
        obs.compression_meta["compression_fallback_reason"] = "empty_selection"
        return obs

    # 4) 按原文 sid 顺序输出（不改写、不重编号）
    out_entries: list[dict] = []
    for e in entries:
        sid = int(e["sid"])
        if sid in reference_sids:
            out_entries.append({"sid": sid, "text": _REPEATED_MARKER, "repeated": True})
        elif sid in selected:
            out_entries.append({
                "sid": sid,
                "text": e["text"],
                "start_offset": int(e["start_offset"]),
                "end_offset": int(e["end_offset"]),
                "is_complete": bool(e["is_complete"]),
            })

    shown_sids = {int(e["sid"]) for e in out_entries if "start_offset" in e}
    omitted_ranges = _coalesce_sid_ranges(
        int(e["sid"]) for e in entries if int(e["sid"]) not in shown_sids
    )
    payload = _json_dumps({
        "doc_id": doc_id,
        "title": window.get("title", ""),
        "mode": "extractive_sentences",
        "window_start": window.get("window_start"),
        "next_cursor": window.get("next_cursor"),
        "sentences": out_entries,
        "omitted_sid_ranges": omitted_ranges,
        "expand_hint": _EXPAND_HINT,
    })

    # 5) 渲染后（含元数据）不比标准返回更短 -> 回退标准返回（04 §3.2 步骤 7）
    std = _standard()
    if int(counter.count(payload)) >= int(counter.count(std.payload)):
        std.compression_meta["compression_fallback_reason"] = "not_shorter_than_standard"
        return std

    visible_tokens = _body_tokens(counter, [str(e["text"]) for e in out_entries])
    return RenderedObservation(
        payload=payload,
        raw_tokens=raw_tokens,
        visible_tokens=visible_tokens,
        fragments=[
            {
                "sid": int(e["sid"]),
                "start_offset": int(e["start_offset"]),
                "end_offset": int(e["end_offset"]),
            }
            for e in out_entries
            if "start_offset" in e
        ],
        compression_meta={
            "mode": "extractive_sentences",
            "raw_read_body_budget": raw_budget,
            "compact_read_body_budget": compact_budget,
            "selected_sids": sorted(selected),
            "repeated_sids": sorted(reference_sids),
            "omitted_sid_ranges": omitted_ranges,
            "preserve_first_sentence": preserve_first,
            "preserve_neighbor_sentences": neighbors,
            "deduplicate_already_visible_sentences": dedupe,
            "compression_fallback_reason": None,
        },
    )


def render_read_extractive(
    doc: dict,
    start_sid: int,
    start_offset: int,
    counter: Any,
    *,
    max_tokens: int = DEFAULT_READ_MAX_TOKENS,
    public_question: str = "",
    originating_search_query: str = "",
    compression_config: dict | None = None,
    visible_pairs: set[tuple[str, int]] | None = None,
    expand: bool = False,
) -> RenderedObservation:
    """D 模式 read：先标准窗口，再窗口内选句；expand=true 返回与 standard 逐字一致的窗口。

    - public_question / originating_search_query：仅公开信息，供确定性词法选句评分；
      函数签名不接受 gold 标签、最终答案或未公开的未来 query（04 §2）。
    - 超长单句片段（整句 > raw 预算）直接回退标准窗口并记 compression_fallback_reason。
    """
    from .index import sentence_texts

    c = _merge_compression_config(compression_config)
    raw_budget = int(c["raw_read_body_budget"])
    texts = sentence_texts(doc)
    window = fit_sentence_window(counter, texts, raw_budget, start_sid, start_offset)
    window = {
        "doc_id": doc.get("doc_id", ""),
        "title": doc.get("title", ""),
        **window,
    }

    if expand:
        # expand=true 必须与标准窗口逐字一致（04 §4）；compression_meta 单独标注
        obs = render_standard_window(window, counter)
        obs.compression_meta["raw_read_body_budget"] = raw_budget
        obs.compression_meta["expand"] = True
        return obs

    # 超长单句判定：整句 token 数超过 raw 预算的句子（00 §6.1 部分句窗口）
    oversized: set[int] = set()
    for idx, text in enumerate(texts):
        if int(counter.count(text)) > raw_budget:
            oversized.add(idx)

    return select_extractive_sentences(
        window,
        public_question,
        originating_search_query,
        c,
        counter,
        visible_pairs=visible_pairs,
        oversized_sids=oversized,
    )
