"""D：保留证据的轻量工具结果压缩（abcd16_v1 指南 §12）。

- 第一版 extractive_v1：问题词匹配 + BM25 句分（可选）句级抽取，无额外 LLM 调用。
- 保留 title/doc_id/原始 sentence_id/数值/关系句与邻句；正文按原句顺序，不重编号。
- 只压缩刚收到的工具结果（写入历史后不再重写旧历史——指南 §12.2 prefix cache 保护）。
- 不使用 gold supporting facts；不给删减句"不可见引用"假高分（§12.1）。
- 阈值起点：trigger=768 tokens，target=512 tokens/response，~25% 软溢出允许（§12.1）。
"""
from __future__ import annotations

import re
from typing import Any

from ..utils.tokens import get_token_counter

DEFAULT_TRIGGER_TOKENS = 768
DEFAULT_TARGET_TOKENS = 512
_VERSION = "extractive_v1"

_STOP = {"the", "a", "an", "of", "in", "on", "at", "to", "for", "and", "or", "is",
         "was", "were", "by", "with", "from", "what", "which", "who", "when", "where"}


def _question_terms(question: str) -> set[str]:
    return {w.lower() for w in re.findall(r"[A-Za-z0-9]+", question)
            if len(w) > 2 and w.lower() not in _STOP}


def _score_sentence(text: str, terms: set[str], *, has_number: bool,
                    title_sentence: bool, is_relation: bool) -> float:
    score = 0.0
    low = text.lower()
    for t in terms:
        if t in low:
            score += 1.0
    if has_number:
        score += 0.5
    if title_sentence:
        score += 0.3
    if is_relation:
        score += 0.7
    return score


_REL_RE = re.compile(
    r"\b(is|was|were|are|born|directed|wrote|created|founded|married|died|"
    r"released|published|won|member|part of|capital|located)\b", re.IGNORECASE)
_NUM_RE = re.compile(r"\d")


def compress_observation(question: str, observation: dict[str, Any], tokenizer: Any,
                         *, target_tokens: int = DEFAULT_TARGET_TOKENS,
                         trigger_tokens: int = DEFAULT_TRIGGER_TOKENS,
                         neighbor_window: int = 1) -> dict[str, Any]:
    """对单条工具观测做句级抽取压缩；低于触发阈值原样返回（带 compression 元数据）。

    observation schema（与 runner render 对齐）：
      {doc_id, title, sentences: [{sentence_id, text}], ...}
    返回含 compression: {version, original_tokens, visible_tokens, overflow}。
    """
    counter = get_token_counter(None) if tokenizer is None else None
    tok = tokenizer or counter

    def n_tokens(text: str) -> int:
        if tokenizer is not None:
            return len(tokenizer.encode(text, add_special_tokens=False))
        if counter is not None:
            return counter.count(text)
        return max(1, len(text.split()))

    sentences = list(observation.get("sentences") or [])
    original_tokens = sum(n_tokens(s.get("text", "")) for s in sentences) + n_tokens(
        observation.get("title", ""))
    if original_tokens <= trigger_tokens:
        return _pack(observation, sentences, original_tokens, overflow=False, n_tokens=n_tokens)

    terms = _question_terms(question)
    scored = []
    for order, s in enumerate(sentences):
        text = s.get("text", "")
        is_title = s.get("sentence_id") == 0
        scored.append({
            "order": order,
            "sentence_id": s.get("sentence_id"),
            "text": text,
            "score": _score_sentence(text, terms, has_number=bool(_NUM_RE.search(text)),
                                     title_sentence=is_title,
                                     is_relation=bool(_REL_RE.search(text))),
        })

    # 贪心选句：高分优先，直到 target；相邻句窗口保留上下文
    ranked = sorted(scored, key=lambda s: (-s["score"], s["order"]))
    chosen_orders: set[int] = set()
    used = n_tokens(observation.get("title", ""))
    for s in ranked:
        t = n_tokens(s["text"])
        if used + t > target_tokens * 1.25:  # ~25% 软溢出允许（§12.1）
            continue
        chosen_orders.add(s["order"])
        used += t
        for nb in range(max(0, s["order"] - neighbor_window),
                        min(len(sentences), s["order"] + neighbor_window + 1)):
            if nb not in chosen_orders:
                nt = n_tokens(sentences[nb].get("text", ""))
                if used + nt <= target_tokens * 1.25:
                    chosen_orders.add(nb)
                    used += nt

    chosen = sorted((s for s in scored if s["order"] in chosen_orders),
                    key=lambda s: s["order"])
    visible_tokens = used
    return _pack(observation, [
        {"sentence_id": s["sentence_id"], "text": s["text"]} for s in chosen
    ], original_tokens, overflow=visible_tokens > target_tokens, n_tokens=n_tokens)


def _pack(observation: dict[str, Any], sentences: list[dict[str, Any]],
          original_tokens: int, *, overflow: bool, n_tokens: Any) -> dict[str, Any]:
    return {
        "doc_id": observation.get("doc_id"),
        "title": observation.get("title"),
        "sentences": sentences,
        "compression": {
            "version": _VERSION,
            "original_tokens": original_tokens,
            "visible_tokens": sum(n_tokens(s.get("text", "")) for s in sentences),
            "overflow": overflow,
        },
    }
