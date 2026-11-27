"""Episode serialization (spec §7): JSONL index rows + sidecar token arrays."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

from common.io_utils import ensure_dir, write_jsonl

from .records import EpisodeRecord


class EpisodeStore:
    """Writes one JSONL per outer iteration: index rows with sidecar refs."""

    def __init__(self, root: str | Path):
        self.root = ensure_dir(root)
        self.sidecar_root = ensure_dir(self.root / "sidecar")

    def iteration_dir(self, outer_iteration: int) -> Path:
        d = ensure_dir(self.root / f"iter_{outer_iteration:06d}" / "sidecar")
        return d.parent

    def write_iteration(self, outer_iteration: int, records: Iterable[EpisodeRecord]) -> Path:
        it_dir = self.iteration_dir(outer_iteration)
        sidecar = it_dir / "sidecar"
        rows = []
        for rec in records:
            rows.append(rec.index_row(sidecar))
        out = it_dir / "episodes.jsonl"
        write_jsonl(out, rows)
        return out

    def read_iteration(self, outer_iteration: int) -> list[EpisodeRecord]:
        it_dir = self.iteration_dir(outer_iteration)
        path = it_dir / "episodes.jsonl"
        sidecar = it_dir / "sidecar"
        out = []
        with open(path) as f:
            for line in f:
                if line.strip():
                    out.append(EpisodeRecord.from_index_row(json.loads(line), sidecar))
        return out
