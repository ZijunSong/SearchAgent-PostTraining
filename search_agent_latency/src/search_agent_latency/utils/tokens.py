"""模型 tokenizer 计数与预算。

契约（00 §6.1）：原文窗口、预览、工具响应上限均按**模型 tokenizer tokens** 计数（元数据另计），
不得用 Python 字符数估算 token。真实计数器加载 Qwen3.8-27B 固定 revision 的 tokenizer 文件。
"""
from __future__ import annotations

import functools
import threading
from pathlib import Path
from typing import Protocol

_lock = threading.Lock()
_registry: dict[str, "TokenCounter"] = {}


class TokenCounter(Protocol):
    def count(self, text: str) -> int: ...
    def encode(self, text: str) -> list[int]: ...
    def decode(self, ids: list[int]) -> str: ...


class TransformersTokenCounter:
    """真实模型 tokenizer 计数器（transformers AutoTokenizer）。"""

    def __init__(self, tokenizer_dir: str | Path):
        from transformers import AutoTokenizer  # 延迟导入，避免服务环境硬依赖

        self.tokenizer_dir = str(tokenizer_dir)
        self.tokenizer = AutoTokenizer.from_pretrained(self.tokenizer_dir, trust_remote_code=True)

    def count(self, text: str) -> int:
        return len(self.tokenizer.encode(text, add_special_tokens=False))

    def encode(self, text: str) -> list[int]:
        return self.tokenizer.encode(text, add_special_tokens=False)

    def decode(self, ids: list[int]) -> str:
        return self.tokenizer.decode(ids, skip_special_tokens=False)


class WordFallbackTokenCounter:
    """仅用于无 tokenizer 的静态检查；**不得**用于正式窗口/预算计算。

    记录来源以便审计拒绝其结果进入正式产物。
    """

    kind = "word_fallback_not_for_formal_use"

    def count(self, text: str) -> int:
        return len(text.split())

    def encode(self, text: str) -> list[int]:
        raise RuntimeError("word fallback counter cannot encode; install real tokenizer")

    def decode(self, ids: list[int]) -> str:
        raise RuntimeError("word fallback counter cannot decode")


def get_token_counter(tokenizer_dir: str | Path | None = None) -> TokenCounter:
    """按 tokenizer 目录缓存真实计数器。tokenizer_dir 必须含 tokenizer.json/tokenizer_config.json。"""
    if tokenizer_dir is None:
        from ..config import load_common

        assets = load_common()["assets"]
        tokenizer_dir = assets.get("model_local_dir") or assets.get("model_target_dir")
    key = str(Path(tokenizer_dir).resolve())
    with _lock:
        if key not in _registry:
            _registry[key] = TransformersTokenCounter(key)
        return _registry[key]


@functools.lru_cache(maxsize=4)
def cached_token_counter(tokenizer_dir: str) -> TokenCounter:
    return get_token_counter(tokenizer_dir)


def fit_sentence_window(
    counter: TokenCounter,
    sentences: list[str],
    max_tokens: int,
    start_sid: int = 0,
    start_offset: int = 0,
) -> dict:
    """从 (start_sid, start_offset) 起取整句窗口，直到 token 预算。

    返回 window: {sentences: [{sid, text, start_offset, end_offset, is_complete}],
                  window_start:{sid,offset}, next_cursor:{sid,offset}|None, token_count}。
    - offset 为原句 Unicode code-point 偏移；
    - 超长单句按 tokenizer 预算切出原文字符区间（不丢字、不重叠、不重新断句）；
    - next_cursor 到文档末尾为 None。
    """
    if start_sid < 0 or start_sid >= len(sentences):
        raise ValueError(f"start_sid out of range: {start_sid} (doc has {len(sentences)} sentences)")
    out_sents: list[dict] = []
    used = 0
    sid = start_sid
    offset = max(0, start_offset)
    n = len(sentences)
    while sid < n:
        text = sentences[sid]
        if offset > len(text):
            raise ValueError(f"start_offset {offset} beyond sentence {sid} length {len(text)}")
        if offset == len(text):
            sid += 1
            offset = 0
            continue
        piece_text = text[offset:]
        piece_tokens = counter.count(piece_text)
        if used + piece_tokens <= max_tokens:
            # 整段（到句尾）可完整放入；is_complete 仅当覆盖整句 [0, len)
            out_sents.append({
                "sid": sid,
                "text": piece_text,
                "start_offset": offset,
                "end_offset": len(text),
                "is_complete": offset == 0,
            })
            used += piece_tokens
            sid += 1
            offset = 0
            continue
        # 超长单句：按 tokenizer 预算切出原文字符区间（不丢字、不重叠、不重新断句）
        cut = _binary_fit_chars(counter, piece_text, max_tokens - used)
        if cut > 0:
            out_sents.append({
                "sid": sid,
                "text": piece_text[:cut],
                "start_offset": offset,
                "end_offset": offset + cut,
                "is_complete": False,
            })
            used += counter.count(piece_text[:cut])
            offset += cut
        break  # 预算耗尽
    next_cursor = None if sid >= n else {"sid": sid, "offset": offset}
    return {
        "sentences": out_sents,
        "window_start": {"sid": start_sid, "offset": start_offset},
        "next_cursor": next_cursor,
        "token_count": used,
    }


def _binary_fit_chars(counter: TokenCounter, text: str, budget: int) -> int:
    """返回 text 的最长 Unicode 前缀长度（code-point 数），使 token 数 <= budget。"""
    if budget <= 0:
        return 0
    if counter.count(text) <= budget:
        return len(text)
    lo, hi = 1, len(text)
    best = 0
    while lo <= hi:
        mid = (lo + hi) // 2
        if counter.count(text[:mid]) <= budget:
            best = mid
            lo = mid + 1
        else:
            hi = mid - 1
    return best
