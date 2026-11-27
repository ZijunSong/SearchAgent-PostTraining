"""Content hashing helpers (spec §3.2, §14.1: hashes must be stable and audited)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


def sha256_file(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_json(obj: Any) -> str:
    return sha256_bytes(json.dumps(obj, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8"))


def normalize_question(q: str) -> str:
    """Whitespace/case-normalized question text for dedup (spec §4.4)."""
    return " ".join(q.lower().split())


def question_hash(q: str) -> str:
    return sha256_bytes(normalize_question(q).encode("utf-8"))


def hash_dir(dir_path: str | Path) -> dict:
    """Hash every file in a directory (relative path -> sha256). Small dirs only:
    intended for adapter/config/manifest dirs, not full model bases."""
    out: dict[str, str] = {}
    root = Path(dir_path)
    if not root.exists():
        raise FileNotFoundError(f"cannot hash missing dir: {root}")
    for p in sorted(root.rglob("*")):
        if p.is_file():
            out[str(p.relative_to(root))] = sha256_file(p)
    return out


def schema_hash(option_names: list[str], option_token_ids: list[list[int]]) -> str:
    return sha256_json({"options": option_names, "tokens": option_token_ids})
