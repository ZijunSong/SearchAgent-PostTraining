"""Retrieval client (spec §4.3).

Unified wrapper over the (frozen) retrieval service. Caching is keyed by the
EXACT retriever input (query, top_k, corpus_id/revision) — never by semantic
similarity. Ties in score are broken by doc_id for a fixed ordering. Every
result carries doc_id/title/text/retriever_rank/score/corpus_revision.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Protocol

from common.io_utils import ensure_dir, read_jsonl

RESULT_FIELDS = ("doc_id", "title", "text", "retriever_rank", "score", "corpus_revision")

# r22 Stage 1: dedicated executor for the blocking urllib calls. asyncio's
# default to_thread pool is min(32, cpu+4) — too small for 64 concurrent
# episodes × (1 /search + 5 /read) requests; sizing above the worst-case
# in-flight request count keeps the pool out of the critical path.
RETRIEVAL_EXECUTOR = ThreadPoolExecutor(max_workers=128,
                                        thread_name_prefix="sal-rt")


class Retriever(Protocol):
    async def search(self, query: str, top_k: int, corpus_id: str) -> list[dict]: ...


class RetrievalError(RuntimeError):
    """Infrastructure failure — retried at the same starting point, never scored
    as a model reward of 0 (spec §5.4)."""


def cache_key(query: str, top_k: int, corpus_id: str) -> str:
    payload = json.dumps({"q": query, "k": top_k, "c": corpus_id}, sort_keys=True)
    return hashlib.blake2b(payload.encode("utf-8"), digest_size=16).hexdigest()


def normalize_results(raw: list[dict], corpus_revision: str) -> list[dict]:
    """Validate, fix ordering (score desc, doc_id asc tiebreak), assign ranks.

    corpus_revision is filled from the client pin when absent (the service does
    not return it; the client owns that identity) — but REQUIRED fields are
    strictly validated: doc_id/title/text/score."""
    REQUIRED = ("doc_id", "title", "text", "score")
    out = []
    for d in raw:
        missing = [f for f in REQUIRED if f not in d]
        if missing:
            raise RetrievalError(f"retrieval result missing fields {missing}: keys={sorted(d.keys())}")
        out.append(dict(d))
    out.sort(key=lambda d: (-float(d["score"]), str(d["doc_id"])))
    for i, d in enumerate(out):
        d.setdefault("corpus_revision", corpus_revision)
        d["retriever_rank"] = i + 1
    return out


class HttpRetriever:
    """Client for the Search-R1-style local retrieval service.

    The endpoint is expected to accept POST /search {"query":..., "top_k":...}
    and return {"results": [...]}. Adaptation to the actual frozen service is
    isolated here (spec §2.1 "RetrievalClient 适配").
    """

    def __init__(
        self,
        base_url: str,
        corpus_id: str,
        corpus_revision: str,
        timeout_s: float = 30.0,
        max_retries: int = 3,
        retry_backoff_s: float = 1.5,
    ):
        self.base_url = base_url.rstrip("/")
        self.corpus_id = corpus_id
        self.corpus_revision = corpus_revision
        self.timeout_s = timeout_s
        self.max_retries = max_retries
        self.retry_backoff_s = retry_backoff_s

    def _post_search(self, query: str, top_k: int) -> list[dict]:
        body = json.dumps({"query": query, "top_k": top_k}).encode("utf-8")
        last_err: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                req = urllib.request.Request(
                    self.base_url + "/search",
                    data=body,
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                    payload = json.loads(resp.read().decode("utf-8"))
                results = payload.get("results", payload) if isinstance(payload, dict) else payload
                if not isinstance(results, list):
                    raise RetrievalError(f"unexpected retrieval payload type {type(results)}")
                return results
            except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError, RetrievalError) as e:
                last_err = e
                time.sleep(self.retry_backoff_s * (attempt + 1))
        raise RetrievalError(f"retrieval failed after {self.max_retries} attempts: {last_err}") from last_err

    async def search(self, query: str, top_k: int, corpus_id: str) -> list[dict]:
        if corpus_id != self.corpus_id:
            raise RetrievalError(
                f"corpus mismatch: client pinned {self.corpus_id!r}, request {corpus_id!r}"
            )
        # r22 Stage 1: the blocking urllib call moves to the thread pool — it
        # used to run inline and freeze the entire event loop (and with it all
        # 7 sibling episodes of the group) for the full HTTP duration.
        raw = await asyncio.get_running_loop().run_in_executor(
            RETRIEVAL_EXECUTOR, self._post_search, query, top_k)
        return normalize_results(raw, self.corpus_revision)


class CachedRetriever:
    """Exact-input cache over any Retriever. Cache dir layout: one JSONL shard per
    key prefix; entries carry full input + corpus revision."""

    def __init__(self, inner: Retriever, cache_dir: str | Path):
        self.inner = inner
        self.cache_dir = ensure_dir(cache_dir)
        self._mem: dict[str, list[dict]] = {}
        self.hits = 0
        self.misses = 0
        # r22 Stage 1: concurrent episodes can miss on the same shard; the old
        # read-all-then-rewrite would race (lost rows) and duplicate work.
        self._shard_lock = asyncio.Lock()

    def _shard(self, key: str) -> Path:
        return self.cache_dir / f"retrieval_{key[:4]}.jsonl"

    def _load_shard(self, key: str) -> None:
        p = self._shard(key)
        if not p.exists():
            return
        for row in read_jsonl(p):
            self._mem[row["key"]] = row["results"]

    async def search(self, query: str, top_k: int, corpus_id: str) -> list[dict]:
        key = cache_key(query, top_k, corpus_id)
        if key in self._mem:
            self.hits += 1
            return [dict(d) for d in self._mem[key]]
        self._load_shard(key)
        if key in self._mem:
            self.hits += 1
            return [dict(d) for d in self._mem[key]]
        self.misses += 1
        results = await self.inner.search(query, top_k, corpus_id)
        self._mem[key] = results
        # r22 Stage 1: append-only shard write under the lock (the old
        # read-whole-shard + rewrite would lose rows under concurrent misses
        # and rewrote the whole file on every miss). read_jsonl tolerates
        # duplicate keys (later row wins in _load_shard), so an append-only
        # log is semantically identical to the old layout.
        async with self._shard_lock:
            shard = self._shard(key)
            with open(shard, "a", encoding="utf-8") as f:
                f.write(json.dumps({"key": key, "query": query, "top_k": top_k,
                                    "corpus_id": corpus_id, "results": results},
                                   ensure_ascii=False, default=str) + "\n")
        return [dict(d) for d in results]


class OfflineCorpusRetriever:
    """Deterministic in-memory retriever over a fixed corpus snapshot.

    Used for smoke/tests and for corpus snapshots that ship a precomputed BM25
    index dump. Implements a trivial lexical overlap scorer — NOT a replacement
    for the frozen production retriever; when the manifest pins BM25/dense, the
    HttpRetriever must point at that service (spec §4.3: retriever identity
    recorded in manifest and frozen).
    """

    def __init__(self, docs: list[dict], corpus_id: str, corpus_revision: str):
        missing = [f for f in ("doc_id", "title", "text") if not docs or f not in docs[0]]
        if missing:
            raise ValueError(f"corpus docs missing fields {missing}")
        self.docs = docs
        self.corpus_id = corpus_id
        self.corpus_revision = corpus_revision

    async def search(self, query: str, top_k: int, corpus_id: str) -> list[dict]:
        if corpus_id != self.corpus_id:
            raise RetrievalError(f"corpus mismatch: {corpus_id!r} != {self.corpus_id!r}")
        import math
        import re
        from collections import Counter

        q_tokens = Counter(re.findall(r"\w+", query.lower()))
        scored = []
        for d in self.docs:
            d_tokens = Counter(re.findall(r"\w+", (d["title"] + " " + d["text"]).lower()))
            overlap = sum(min(c, d_tokens[t]) for t, c in q_tokens.items())
            norm = math.sqrt(sum(d_tokens.values())) or 1.0
            scored.append((overlap / norm, d))
        scored.sort(key=lambda s: (-s[0], str(s[1]["doc_id"])))
        out = []
        for score, d in scored[:top_k]:
            out.append({
                "doc_id": d["doc_id"],
                "title": d["title"],
                "text": d["text"],
                "retriever_rank": 0,  # assigned by normalize_results
                "score": float(score),
                "corpus_revision": self.corpus_revision,
            })
        return normalize_results(out, self.corpus_revision)


class SalRetriever:
    """Adapter over the search_agent_latency (SAL) retrieval service.

    The SAL service pins top_k=5 at runtime (00 §6.1) and /search returns only
    a ≤128-token preview per doc; full sentence-window text comes from /read.
    This adapter composes search+read so callers get the same shape as every
    other Retriever (doc_id/title/text/retriever_rank/score/corpus_revision).
    Ties are already broken by doc_id server-side; ranks are re-assigned
    identically by normalize_results.
    """

    def __init__(self, base_url: str, corpus_id: str, corpus_revision: str,
                 timeout_s: float = 30.0, max_retries: int = 3,
                 retry_backoff_s: float = 1.5, read_max_tokens: int = 512):
        self.http = HttpRetriever(base_url, corpus_id, corpus_revision,
                                  timeout_s=timeout_s, max_retries=max_retries,
                                  retry_backoff_s=retry_backoff_s)
        self.corpus_id = corpus_id
        self.corpus_revision = corpus_revision
        self.read_max_tokens = int(read_max_tokens)

    def _post(self, path: str, body: dict) -> dict:
        req = urllib.request.Request(
            self.http.base_url + path,
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        last_err: Exception | None = None
        for attempt in range(self.http.max_retries):
            try:
                with urllib.request.urlopen(req, timeout=self.http.timeout_s) as resp:
                    return json.loads(resp.read().decode("utf-8"))
            except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as e:
                last_err = e
                time.sleep(self.http.retry_backoff_s * (attempt + 1))
        raise RetrievalError(f"SAL {path} failed after {self.http.max_retries} attempts: {last_err}") from last_err

    def _read_text(self, doc_id: str) -> str:
        # SAL /read pins the window server-side (protocol.read_window_max_tokens,
        # 1024 tokens); expand=true returns the standard window verbatim.
        payload = self._post("/read", {"doc_id": doc_id, "start_sid": 0,
                                       "start_offset": 0, "expand": True})
        if "error" in payload:
            # unknown doc_id etc: keep the preview as the text, never fabricate
            return ""
        # fit_sentence_window returns dicts: {sid, text, start_offset,
        # end_offset, is_complete} (SAL utils/tokens.py) — join the text fields
        sents = payload.get("sentences") or []
        parts = []
        for s in sents:
            if isinstance(s, dict):
                t = s.get("text", "")
            else:
                t = s
            if t:
                parts.append(t)
        return " ".join(parts).strip()

    async def search(self, query: str, top_k: int, corpus_id: str) -> list[dict]:
        if corpus_id != self.corpus_id:
            raise RetrievalError(
                f"corpus mismatch: client pinned {self.corpus_id!r}, request {corpus_id!r}"
            )
        # NOTE: bypass HttpRetriever.search — it normalize_results()s the raw
        # SAL payload (preview_text/rank, no text field) and would raise
        # "missing fields" BEFORE we get the chance to enrich via /read.
        # We normalize ONCE here, after enrichment.
        #
        # r22 Stage 1: both the /search and the 5×/read calls used to run
        # inline in the event loop, serially — 6 blocking HTTP round trips per
        # retrieval, freezing all sibling episodes. /read calls are independent
        # per doc, so they go to the thread pool concurrently (6×RTT → ~2×RTT).
        raw = await asyncio.get_running_loop().run_in_executor(
            RETRIEVAL_EXECUTOR, self.http._post_search, query, top_k)
        read_ids = [d.get("doc_id") for d in raw]
        _loop = asyncio.get_running_loop()
        fulls = await asyncio.gather(*[
            _loop.run_in_executor(RETRIEVAL_EXECUTOR, self._read_text, doc_id)
            if doc_id else _none_text()
            for doc_id in read_ids
        ])
        out = []
        for d, full in zip(raw, fulls):
            text = full or d.get("preview_text", "")
            out.append({
                "doc_id": d.get("doc_id"),
                "title": d.get("title", ""),
                "text": text,
                "retriever_rank": d.get("rank", 0),
                "score": d.get("score", 0.0),
            })
        return normalize_results(out, self.corpus_revision)


async def _none_text() -> str:
    """gather-compatible no-op for rows missing a doc_id."""
    return ""


def build_retriever(env_cfg: dict) -> Retriever:
    """Build the pinned retriever from the environment config block."""
    kind = env_cfg.get("retriever_kind", "http")
    corpus_id = env_cfg["corpus_id"]
    corpus_revision = env_cfg["corpus_revision"]
    if kind == "sal_http":
        return SalRetriever(
            base_url=env_cfg["retriever_url"],
            corpus_id=corpus_id,
            corpus_revision=corpus_revision,
            timeout_s=float(env_cfg.get("retrieval_timeout_s", 30.0)),
            read_max_tokens=int(env_cfg.get("sal_read_max_tokens", 512)),
        )
    if kind == "http":
        return HttpRetriever(
            base_url=env_cfg["retriever_url"],
            corpus_id=corpus_id,
            corpus_revision=corpus_revision,
            timeout_s=float(env_cfg.get("retrieval_timeout_s", 30.0)),
        )
    if kind == "offline_corpus":
        docs = json.loads(Path(env_cfg["offline_corpus_path"]).read_text())
        return OfflineCorpusRetriever(docs, corpus_id, corpus_revision)
    raise RetrievalError(f"unknown retriever_kind {kind!r}")


def corpus_identity_block(env_cfg: dict) -> dict:
    """Corpus identity that must be recorded for every benchmark (spec §4.1)."""
    return {
        "corpus_id": env_cfg.get("corpus_id"),
        "corpus_revision": env_cfg.get("corpus_revision"),
        "retriever_kind": env_cfg.get("retriever_kind"),
        "retriever_url": env_cfg.get("retriever_url"),
        "retrieval_top_k": env_cfg.get("retrieval_top_k"),
    }
