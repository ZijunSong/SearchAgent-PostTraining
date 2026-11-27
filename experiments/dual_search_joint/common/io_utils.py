"""Structured IO: JSONL append, atomic writes, parquet-optional token arrays.

Spec §7: long token arrays may go to Arrow/Parquet with a JSONL index; when
pyarrow is unavailable we fall back to .npy, and when numpy is unavailable to a
plain compressed npz-free binary file. The index always carries the exact path.
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any, Iterable, Mapping


def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def read_jsonl(path: str | Path) -> list[dict]:
    out = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def append_jsonl(path: str | Path, obj: Mapping[str, Any]) -> None:
    ensure_dir(Path(path).parent)
    with open(path, "a") as f:
        f.write(json.dumps(obj, ensure_ascii=False, default=str) + "\n")


def write_jsonl(path: str | Path, rows: Iterable[Mapping[str, Any]]) -> None:
    ensure_dir(Path(path).parent)
    with open(path, "w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")


def write_json_atomic(path: str | Path, obj: Any) -> None:
    """Atomic JSON write: temp file + fsync + rename (spec §14.1 committed manifest)."""
    path = Path(path)
    ensure_dir(path.parent)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(obj, f, ensure_ascii=False, indent=2, default=str)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def write_bytes_atomic(path: str | Path, data: bytes) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def save_token_array(path: str | Path, tokens: list[int]) -> dict:
    """Save a long token array; returns index metadata (path, length, encoding)."""
    path = Path(path)
    ensure_dir(path.parent)
    try:
        import numpy as np

        arr = np.asarray(tokens, dtype=np.int64)
        np.save(str(path) + ".npy", arr)
        return {"path": str(path) + ".npy", "length": len(tokens), "encoding": "npy.int64"}
    except ImportError:
        # struct-based fallback; keep the exact same suffix contract
        import struct

        with open(str(path) + ".i64", "wb") as f:
            f.write(struct.pack(f">{len(tokens)}q", *tokens))
        return {"path": str(path) + ".i64", "length": len(tokens), "encoding": "raw.bigendian.int64"}


def load_token_array(meta: Mapping[str, Any]) -> list[int]:
    enc = meta["encoding"]
    p = meta["path"]
    if enc == "npy.int64":
        import numpy as np

        return np.load(p).tolist()
    if enc == "raw.bigendian.int64":
        import struct

        with open(p, "rb") as f:
            data = f.read()
        n = len(data) // 8
        return list(struct.unpack(f">{n}q", data))
    raise ValueError(f"unknown token array encoding {enc!r}")
