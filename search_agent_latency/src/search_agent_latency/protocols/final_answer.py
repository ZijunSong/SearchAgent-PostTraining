"""最终答案 JSON 严格解析与引用可见性校验（00 §6.1）。

最终 JSON 形如 {"answer": "...", "citations": [{"doc_id": "d_...", "sentence_ids": [0, 2]}]}。
- 引用列表去重；每项 (doc_id, sid) 必须已**完整呈现**给模型（可见性并集覆盖整句）。
- search 截断片段不算完整句证据；空答案（拒答）合法但 EM=0/SF1=0。
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from .visibility import VisibilityState


@dataclass
class Citation:
    doc_id: str
    sentence_ids: list[int]

    def pairs(self) -> list[tuple[str, int]]:
        return [(self.doc_id, sid) for sid in self.sentence_ids]


@dataclass
class FinalAnswer:
    answer: str
    citations: list[Citation] = field(default_factory=list)

    def citation_pairs(self) -> list[tuple[str, int]]:
        out: list[tuple[str, int]] = []
        for c in self.citations:
            out.extend(c.pairs())
        return out


@dataclass
class FinalParseResult:
    ok: bool
    final: FinalAnswer | None = None
    error: str | None = None
    visible_ok: bool = False
    invisible_pairs: list[tuple[str, int]] = field(default_factory=list)


_JSON_CANDIDATE_RE = re.compile(r"\{.*\}", re.DOTALL)


def extract_json_object(text: str) -> dict[str, Any] | None:
    """从模型输出提取最终答案 JSON。

    允许外层有说明文字、工具观察等其他 JSON 对象；优先取**最后一个**含 "answer" 键的
    平衡对象（整段 response 解析场景：工具观察 JSON 在前、最终 JSON 在后），否则退回
    最后一个平衡对象，再退回首个。
    """
    text = text.strip()
    if not text:
        return None
    try:
        obj = json.loads(text)
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        pass
    # 平衡扫描收集全部顶层对象
    objs: list[dict[str, Any]] = []
    depth = 0
    start = -1
    for i, ch in enumerate(text):
        if ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}" and depth > 0:
            depth -= 1
            if depth == 0 and start >= 0:
                try:
                    obj = json.loads(text[start : i + 1])
                    if isinstance(obj, dict):
                        objs.append(obj)
                except json.JSONDecodeError:
                    pass
                start = -1
    if not objs:
        return None
    for obj in reversed(objs):
        if "answer" in obj:
            return obj
    return objs[-1]


def parse_final_answer(text: str) -> FinalParseResult:
    """严格解析：answer 必须是字符串，citations 必须是 [{doc_id, sentence_ids:[int]}] 列表。"""
    obj = extract_json_object(text)
    if obj is None:
        return FinalParseResult(False, error="malformed_final_json")
    if "answer" not in obj:
        return FinalParseResult(False, error="missing_answer_field")
    answer = obj["answer"]
    if not isinstance(answer, str):
        return FinalParseResult(False, error="answer_not_string")
    raw_citations = obj.get("citations", [])
    if not isinstance(raw_citations, list):
        return FinalParseResult(False, error="citations_not_list")
    citations: list[Citation] = []
    seen_docs: dict[str, set[int]] = {}
    for item in raw_citations:
        if not isinstance(item, dict):
            return FinalParseResult(False, error="citation_item_not_object")
        doc_id = item.get("doc_id")
        sids = item.get("sentence_ids")
        if not isinstance(doc_id, str) or not doc_id:
            return FinalParseResult(False, error="citation_doc_id_invalid")
        if not isinstance(sids, list) or not all(isinstance(s, int) and not isinstance(s, bool) for s in sids):
            return FinalParseResult(False, error="citation_sentence_ids_invalid")
        # 去重：同一 doc_id 合并、sid 去重保序
        bucket = seen_docs.setdefault(doc_id, set())
        merged: list[int] = []
        for s in sids:
            if s not in bucket:
                bucket.add(s)
                merged.append(s)
        if merged:
            citations.append(Citation(doc_id=doc_id, sentence_ids=merged))
    return FinalParseResult(True, final=FinalAnswer(answer=answer, citations=citations))


def check_citation_visibility(final: FinalAnswer, visibility: VisibilityState) -> FinalParseResult:
    """每项 (doc_id, sid) 必须已完整呈现；不可见或未知 doc 均为 V=0。"""
    invisible: list[tuple[str, int]] = []
    for doc_id, sid in final.citation_pairs():
        if doc_id not in visibility.discovered_docs or not visibility.is_sentence_fully_visible(doc_id, sid):
            invisible.append((doc_id, sid))
    return FinalParseResult(True, final=final, visible_ok=not invisible, invisible_pairs=invisible)


def parse_and_check(text: str, visibility: VisibilityState) -> FinalParseResult:
    """解析 + 可见性校验合一：协议正确且引用全部可见才算 V=1。"""
    res = parse_final_answer(text)
    if not res.ok or res.final is None:
        return res
    checked = check_citation_visibility(res.final, visibility)
    checked.error = res.error
    return checked
