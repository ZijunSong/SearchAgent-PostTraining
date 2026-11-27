"""Public search state (spec §5.3, §7).

The public view contains only question / corpus_id / task_id; answers and
supporting info NEVER enter the model prompt, retrieval query, S1 input or
runtime controller (spec §4.2).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .prompts import EVIDENCE_HEADER, NO_EVIDENCE_NOTE, RETRIEVAL_RESULT_TEMPLATE


@dataclass
class KeptDoc:
    doc_id: str
    title: str
    text: str
    retriever_rank: int
    turn: int
    score: float = 0.0
    fallback_keep: bool = False


@dataclass
class PublicSearchState:
    task_id: str
    question: str
    corpus_id: str
    kept_docs: list[KeptDoc] = field(default_factory=list)
    turn: int = 0
    searches_used: int = 0

    @classmethod
    def from_task(cls, public_view: dict[str, Any]) -> "PublicSearchState":
        for k in ("task_id", "question", "corpus_id"):
            if k not in public_view:
                raise ValueError(f"public view missing {k!r}")
        return cls(
            task_id=public_view["task_id"],
            question=public_view["question"],
            corpus_id=public_view["corpus_id"],
        )

    def add_evidence(self, kept: list[KeptDoc]) -> None:
        self.kept_docs.extend(kept)

    def render_evidence(self, max_chars: int) -> str:
        """Deterministic oldest-evidence-first truncation (spec §11 history_truncation).

        Truncation is deterministic given the same kept docs: we keep oldest
        evidence whole until the budget is exhausted, then drop the rest, and
        record which docs were dropped (the loop logs this).
        """
        kept_parts: list[str] = []
        dropped: list[str] = []
        remaining = max_chars
        for d in self.kept_docs:
            chunk = RETRIEVAL_RESULT_TEMPLATE.format(
                rank=d.retriever_rank, title=d.title, text=d.text
            )
            if len(chunk) <= remaining:
                kept_parts.append(chunk)
                remaining -= len(chunk)
            else:
                dropped.append(d.doc_id)
        body = "\n\n".join(kept_parts) if kept_parts else NO_EVIDENCE_NOTE
        return EVIDENCE_HEADER + "\n" + body, dropped

    def public_view(self) -> dict[str, Any]:
        return {"task_id": self.task_id, "question": self.question, "corpus_id": self.corpus_id}


def make_relevance_inputs(
    state: PublicSearchState,
    query: str,
    docs: list[dict],
) -> list[dict]:
    """Inputs for S1 KEEP/DROP decisions over one retrieval's candidates (spec §5.1)."""
    inputs = []
    for d in docs:
        inputs.append(
            {
                "doc": d,
                "query": query,
                "question": state.question,
                "evidence_index": [k.doc_id for k in state.kept_docs],
            }
        )
    return inputs


def make_sufficiency_input(state: PublicSearchState, remaining_searches: int) -> dict:
    return {
        "question": state.question,
        "evidence": [{"doc_id": d.doc_id, "title": d.title, "text": d.text,
                      "retriever_rank": d.retriever_rank} for d in state.kept_docs],
        "searches_used": state.searches_used,
        "remaining_searches": remaining_searches,
    }
