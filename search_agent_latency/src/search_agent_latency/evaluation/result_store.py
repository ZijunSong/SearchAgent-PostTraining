"""结果版本隔离存储（abcd16_v1 指南 §7.4 / §19"结果完整性"）。

- 目录：outputs/<run_id>/<experiment>/<checkpoint_id>/<split>/<load_id>/
  manifest.json + episodes.part-00000.jsonl + metrics.json + completion.json
- 唯一键：run_id/model_fingerprint/experiment/checkpoint/split/load/repeat/question_uid
- 分片完成后原子写 completion.json；断点续评只跳过同一键（模型/语料/工具/契约/
  采样/负载 hash 全一致）下的已完成 question_uid——不能只凭 question_uid 跳过。
- 禁止覆盖旧 run：每次评测新 run_id 子目录，旧产物用于审计与复现（11-06 base
  hotpot 好数据被覆盖事故的直接对策）。
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_run_key(*, run_id: str, model_fingerprint: str, experiment: str,
                  checkpoint_id: str, split: str, load_id: str, repeat: int) -> str:
    body = json.dumps([run_id, model_fingerprint, experiment, checkpoint_id,
                       split, load_id, repeat], separators=(",", ":"))
    return hashlib.sha256(body.encode()).hexdigest()[:16]


def result_dir(output_root: Path, *, run_id: str, experiment: str,
               checkpoint_id: str, split: str, load_id: str, repeat: int) -> Path:
    d = output_root / run_id / experiment / checkpoint_id / split / load_id
    if repeat:
        d = d / f"rep{repeat}"
    d.mkdir(parents=True, exist_ok=True)
    return d


class ResultStore:
    """一次评测 run 的版本化存储。episode 逐条 append；完结时原子写 completion。"""

    def __init__(self, out_dir: Path, *, run_id: str, model_fingerprint: str,
                 experiment: str, checkpoint_id: str, split: str, load_id: str,
                 repeat: int = 0, corpus_hash: str = "", retrieval_config_hash: str = "",
                 contract_digest: str = ""):
        self.dir = result_dir(out_dir, run_id=run_id, experiment=experiment,
                              checkpoint_id=checkpoint_id, split=split,
                              load_id=load_id, repeat=repeat)
        self.run_key = build_run_key(run_id=run_id, model_fingerprint=model_fingerprint,
                                     experiment=experiment, checkpoint_id=checkpoint_id,
                                     split=split, load_id=load_id, repeat=repeat)
        self._episode_path = self.dir / "episodes.part-00000.jsonl"
        self._done_keys_path = self.dir / "done_keys.json"
        self._done: set[str] = set()
        if self._done_keys_path.exists():
            self._done = set(json.loads(self._done_keys_path.read_text()))
        self.manifest = {
            "run_id": run_id,
            "model_fingerprint": model_fingerprint,
            "experiment": experiment,
            "checkpoint_id": checkpoint_id,
            "split": split,
            "load_id": load_id,
            "repeat": repeat,
            "run_key": self.run_key,
            "corpus_hash": corpus_hash,
            "retrieval_config_hash": retrieval_config_hash,
            "contract_digest": contract_digest,
        }
        if not (self.dir / "manifest.json").exists():
            (self.dir / "manifest.json").write_text(
                json.dumps(self.manifest, ensure_ascii=False, indent=2))
        self._ep_fh = open(self._episode_path, "a", encoding="utf-8")

    def done_qids(self) -> set[str]:
        """断点续评：仅返回本 run_key 下已完成的 question_uid。"""
        return set(self._done)

    def question_key(self, question_uid: str) -> str:
        return f"{self.run_key}:{question_uid}"

    def append_episode(self, row: dict[str, Any], question_uid: str) -> None:
        self._ep_fh.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
        self._ep_fh.flush()
        self._done.add(question_uid)
        self._done_keys_path.write_text(json.dumps(sorted(self._done)))

    def write_metrics(self, metrics: dict[str, Any]) -> None:
        (self.dir / "metrics.json").write_text(
            json.dumps(metrics, ensure_ascii=False, indent=2, default=str))

    def complete(self, final_summary: dict[str, Any]) -> None:
        self._ep_fh.close()
        tmp = self.dir / "completion.json.tmp"
        tmp.write_text(json.dumps(
            {"manifest": self.manifest, "summary": final_summary,
             "completed_qids": len(self._done)},
            ensure_ascii=False, indent=2, default=str))
        os.replace(tmp, self.dir / "completion.json")
