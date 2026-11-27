"""稳定哈希工具：文件/文本/JSON 的 sha256，用于锁文件、doc_id 与审计。"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


def sha256_file(path: str | Path, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_json(obj: Any) -> str:
    """确定性 JSON 哈希（sort_keys + 紧凑分隔符 + UTF-8）。"""
    payload = json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str)
    return sha256_text(payload)


def short_hash(text: str, n: int = 16) -> str:
    return sha256_text(text)[:n]
