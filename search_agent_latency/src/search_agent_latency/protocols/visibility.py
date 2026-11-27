"""Episode 可见性与状态记录（01 §2/§4、00 §6.1、03 §2）。

- discovered_docs：已通过 search 发现的文档
- visible_sentences / visible_fragments：按**实际返回内容**更新（不能从库中整篇全文更新）
- document_query_origins：doc_id -> 公开 search query（最近一批命中中最小 call_index 的查询）
- 可见性按片段字符区间并集；只有覆盖原句全部字符时才进入完整句集合
- record_batch_end（03 §2）：每个工具批次完整结束后记录当时的**完整可见原句**
  （batch_snapshots），供前缀切分/覆盖审计使用；只记已完整可见的句子文本，
  半句片段不进快照
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable

Interval = tuple[int, int]  # [start, end) Unicode code-point 偏移区间


def merge_intervals(intervals: Iterable[Interval]) -> list[Interval]:
    items = sorted((a, b) for a, b in intervals if b > a)
    out: list[Interval] = []
    for a, b in items:
        if out and a <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


def covers_full(intervals: list[Interval], length: int) -> bool:
    return bool(intervals) and intervals[0][0] == 0 and intervals[-1][1] >= length


@dataclass
class VisibilityState:
    """一个 episode 内模型实际可见的文档/句子状态。"""

    discovered_docs: set[str] = field(default_factory=set)
    visible_sentences: set[tuple[str, int]] = field(default_factory=set)
    visible_fragments: dict[tuple[str, int], list[Interval]] = field(default_factory=dict)
    document_query_origins: dict[str, str] = field(default_factory=dict)
    # 03 §2：每个工具批次完整结束后的完整可见原句快照（按批次顺序 append）
    batch_snapshots: list[dict[str, Any]] = field(default_factory=list)
    # 内部：doc 命中批次记录（batch_id, call_index, query），origin 取最近一批最小 call_index
    _doc_hits: dict[str, tuple[int, int, str]] = field(default_factory=dict)
    _sentence_lengths: dict[tuple[str, int], int] = field(default_factory=dict)
    _sentence_texts: dict[tuple[str, int], str] = field(default_factory=dict)

    def note_search_hit(
        self,
        query: str,
        doc_ids: list[str],
        call_index: int,
        batch_id: int,
    ) -> None:
        """search 返回后登记发现文档与查询来源。多个查询命中取最近一批中的最小 call_index。"""
        for doc_id in doc_ids:
            self.discovered_docs.add(doc_id)
            prev = self._doc_hits.get(doc_id)
            # 更近的 batch 覆盖旧记录；同 batch 内保留更小 call_index
            if prev is None or batch_id > prev[0] or (batch_id == prev[0] and call_index < prev[1]):
                self._doc_hits[doc_id] = (batch_id, call_index, query)
                self.document_query_origins[doc_id] = query
        # search 预览摘要不登记为完整句证据

    def note_read_window(
        self,
        doc_id: str,
        sentence_texts: dict[int, str],
        fragments: list[dict],
    ) -> None:
        """read 返回后按实际片段更新可见性。

        fragments: [{sid, start_offset, end_offset}]（与返回给模型的片段一致）；
        sentence_texts: sid -> 完整原句（用于句长完整性判定与批次快照原句记录）。
        """
        if doc_id not in self.discovered_docs:
            raise ValueError(f"read on undiscovered doc_id {doc_id!r}")
        for frag in fragments:
            sid = int(frag["sid"])
            a, b = int(frag["start_offset"]), int(frag["end_offset"])
            key = (doc_id, sid)
            text = sentence_texts.get(sid, "")
            length = len(text)
            self._sentence_lengths[key] = length
            if text:
                self._sentence_texts[key] = text
            self.visible_fragments.setdefault(key, []).append((a, b))
            self.visible_fragments[key] = merge_intervals(self.visible_fragments[key])
            # 与 transforms.early_stop._prefix_visibility 同口径：is_complete 标记完整句，
            # 或片段区间并集覆盖 [0, len)；只呈现一半不得计完整可见（03 §6 检查 4）
            if frag.get("is_complete") or covers_full(self.visible_fragments[key], length):
                self.visible_sentences.add(key)

    def record_batch_end(self, batch_id: int) -> dict[str, Any]:
        """03 §2：工具批次完整结束后记录当时的完整可见原句快照。

        只收录**已完整可见**的句子（visible_sentences）及其原句文本；
        半句片段、search 预览不进快照。返回本次快照（同时 append 到 batch_snapshots）。
        """
        sentences = []
        for doc_id, sid in sorted(self.visible_sentences):
            sentences.append({
                "doc_id": doc_id,
                "sid": sid,
                "text": self._sentence_texts.get((doc_id, sid), ""),
            })
        snap = {
            "batch_id": int(batch_id),
            "discovered_docs": sorted(self.discovered_docs),
            "complete_visible_sentences": sentences,
        }
        self.batch_snapshots.append(snap)
        return snap

    def complete_visible_texts(self) -> dict[tuple[str, int], str]:
        """当前完整可见原句集合：{(doc_id, sid): 原句文本}。"""
        return {p: self._sentence_texts[p] for p in sorted(self.visible_sentences)
                if p in self._sentence_texts}

    def is_sentence_fully_visible(self, doc_id: str, sid: int) -> bool:
        return (doc_id, sid) in self.visible_sentences

    def visible_pairs(self) -> set[tuple[str, int]]:
        return set(self.visible_sentences)

    def snapshot(self) -> dict[str, Any]:
        return {
            "discovered_docs": sorted(self.discovered_docs),
            "visible_sentences": sorted([list(p) for p in self.visible_sentences]),
            "visible_fragments": {
                f"{d}:{s}": [list(iv) for iv in ivs]
                for (d, s), ivs in sorted(self.visible_fragments.items())
            },
            "document_query_origins": dict(self.document_query_origins),
            "batch_snapshots": [dict(s) for s in self.batch_snapshots],
        }


TERMINATION_REASONS = (
    "natural_final",
    "budget_forced_final",
    "context_limit",
    "episode_timeout",
    "protocol_error",
    "infrastructure_error",
)


@dataclass
class EpisodeState:
    """01 §4 episode 记录。可见性由执行器依实际返回内容更新。"""

    episode_id: str
    question_id: str
    model_revision: str
    experiment: str
    seed: int
    visibility: VisibilityState = field(default_factory=VisibilityState)
    attempted_calls: int = 0          # 完整提出的工具尝试（含被拒绝批）
    atomic_calls: int = 0             # 实际发出的原子调用（executed）
    tool_batches: int = 0
    assistant_turns: int = 0
    generated_tokens: int = 0
    termination_reason: str = "natural_final"
    budget_forced_final: bool = False
    events: list[dict] = field(default_factory=list)
    extra: dict[str, Any] = field(default_factory=dict)

    def record_event(self, event: str, **fields: Any) -> None:
        import time

        rec = {"event": event, "t_ns": time.monotonic_ns()}
        rec.update(fields)
        self.events.append(rec)

    def to_dict(self) -> dict[str, Any]:
        return {
            "episode_id": self.episode_id,
            "question_id": self.question_id,
            "model_revision": self.model_revision,
            "experiment": self.experiment,
            "seed": self.seed,
            "attempted_calls": self.attempted_calls,
            "atomic_calls": self.atomic_calls,
            "tool_batches": self.tool_batches,
            "assistant_turns": self.assistant_turns,
            "generated_tokens": self.generated_tokens,
            "termination_reason": self.termination_reason,
            "budget_forced_final": self.budget_forced_final,
            "events": self.events,
            "visibility": self.visibility.snapshot(),
            "extra": self.extra,
        }
