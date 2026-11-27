"""Runtime assembly: build loop/worker/adapter/retriever from a resolved config.

Two operating modes:
- stub (no GPU/torch deps): deterministic stub engine + stub S1 worker; used by
  smoke/tests/doctor plumbing checks. Clearly flagged in every artifact.
- real (GPU machine): loads actual models via policies.loaders; requires the
  locked deps; failures are loud, never silently degraded to stub.

The default label spaces (KEEP/DROP, CONTINUE/STOP) are defined here for stub
mode with fixed token ids; real mode verifies them against the actual tokenizer
via loaders.build_s1_label_spaces.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from common.hashing import schema_hash

from env.controller import KEEP, DROP, CONTINUE, STOP
from env.retrieval_client import CachedRetriever, OfflineCorpusRetriever, build_retriever

from policies.s1_worker import S1PolicyWorker
from policies.stub_engine import StubS1Tokenizer, StubS2Engine, StubTokenizer

# Deterministic stub label-space ids (stub mode only — real mode re-verifies
# against the actual tokenizer and refuses single-token violations).
STUB_LABEL_SPACES = {
    "relevance": {
        "options": [KEEP, DROP],
        "option_token_ids": [[11], [12]],
        "t_cal": 1.0,
        "schema_hash": schema_hash([KEEP, DROP], [[11], [12]]),
    },
    "sufficiency": {
        "options": [CONTINUE, STOP],
        "option_token_ids": [[21], [22]],
        "t_cal": 1.0,
        "schema_hash": schema_hash([CONTINUE, STOP], [[21], [22]]),
    },
}


@dataclass
class Runtime:
    mode: str  # "stub" | "real"
    loop: Any
    s1_worker: Any
    s2_adapter: Any
    retriever: Any
    tokenizer_s1: Any
    label_spaces: dict
    notes: list[str]


def _offline_retriever_from_env(env_cfg: dict):
    corpus_path = env_cfg.get("offline_corpus_path")
    corpus_id = env_cfg["corpus_id"]
    revision = env_cfg.get("corpus_revision", "stub-rev0")
    if corpus_path and Path(corpus_path).is_file():
        text = Path(corpus_path).read_text()
        stripped = text.lstrip()
        if stripped.startswith("["):
            docs = json.loads(text)
        else:  # JSONL corpus dump
            docs = [json.loads(line) for line in text.splitlines() if line.strip()]
    else:
        # tiny deterministic fallback corpus for plumbing smoke only
        docs = [
            {"doc_id": f"stub-{i}", "title": f"Stub Doc {i}",
             "text": f"stub document {i} about the question topic with keyword{i}"}
            for i in range(1, 9)
        ]
    return OfflineCorpusRetriever(docs, corpus_id=corpus_id, corpus_revision=revision)


def build_runtime(cfg: dict, run_dir: str, mode: str | None = None,
                  cache_retrieval: bool = True) -> Runtime:
    from policies.s2_adapter import S2ProtocolAdapter
    from rollout.dual_search_loop import DeterministicTruncator, DualSearchLoop, LoopConfig

    env_cfg = cfg["environment"]
    notes: list[str] = []
    requested = mode or ("stub" if env_cfg.get("retriever_kind") == "offline_corpus" or
                         cfg.get("runtime", {}).get("force_stub") else "real")
    if requested == "real":
        # Real mode needs torch+transformers(+peft for S1 training). Refuse loud.
        try:
            import torch  # noqa: F401
            import transformers  # noqa: F401
        except ImportError as e:
            raise RuntimeError(
                f"real runtime requested but torch/transformers unavailable: {e}. "
                "Refusing to silently degrade to stub (formal results must be real)."
            ) from e
        from policies.loaders import build_s1_label_spaces

        label_spaces = build_s1_label_spaces(cfg["models"]["s1"]["tokenizer_path"])
        notes.append("real mode: model loading happens in train/eval entries on the GPU machine")
        # The real-mode loop assembly continues in scripts/train.py where the
        # engines are constructed per role; here we only verify env pieces.
        retriever = build_retriever(env_cfg)
        if cache_retrieval:
            retriever = CachedRetriever(retriever, f"{run_dir}/retrieval_cache")
        return Runtime(mode="real", loop=None, s1_worker=None, s2_adapter=None,
                       retriever=retriever, tokenizer_s1=None,
                       label_spaces=label_spaces, notes=notes)

    # ---------------- stub mode ----------------
    notes.append("STUB runtime: deterministic engine, NOT eligible for formal results")
    retriever = _offline_retriever_from_env(env_cfg)
    if cache_retrieval:
        retriever = CachedRetriever(retriever, f"{run_dir}/retrieval_cache")
    tok = StubS1Tokenizer()
    engine = StubS2Engine()
    s2_adapter = S2ProtocolAdapter(engine=engine, tokenizer=tok,
                                   max_context_tokens=env_cfg["max_s2_context_tokens"])
    s1_worker = S1PolicyWorker(
        model_path="stub", label_spaces=STUB_LABEL_SPACES, version="s1-0",
        seed=cfg["experiment"]["seed"], max_input_tokens=env_cfg["max_s1_input_tokens"],
        training_enabled=True,
    )
    if cfg["training"].get("train_s1"):
        # stub mode: no torch model, so the worker records the optimizer
        # contract but produces zero valid gradient events (§15 discipline);
        # attach_optimizer would fail without torch, so mark the contract only.
        class _StubOpt:
            def zero_grad(self): pass
        s1_worker.optimizer = _StubOpt()
    loop_cfg = LoopConfig.from_cfg(env_cfg)
    truncator = DeterministicTruncator(max_chars=env_cfg["max_s1_input_tokens"] * 4)
    loop = DualSearchLoop(
        cfg=loop_cfg, s2_adapter=s2_adapter, s1_sampler=s1_worker,
        retriever=retriever, s1_tokenizer=tok, s1_label_spaces=STUB_LABEL_SPACES,
        truncator=truncator, seed=cfg["experiment"]["seed"],
    )
    return Runtime(mode="stub", loop=loop, s1_worker=s1_worker,
                   s2_adapter=s2_adapter, retriever=retriever, tokenizer_s1=tok,
                   label_spaces=STUB_LABEL_SPACES, notes=notes)
