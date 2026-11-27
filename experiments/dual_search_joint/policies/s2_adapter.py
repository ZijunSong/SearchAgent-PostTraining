"""S2 engine adapter (spec §8.2, §5.2).

Contract between the search loop and the S2 engine (vLLM-backed in production,
a pure-python stub for smoke/tests). The adapter:

- renders the two fixed call templates (query / final);
- requests token IDs + logprobs back (recorded as behavior probabilities);
- enforces the per-call budget: query calls <= max_query_generated_tokens and
  the protected final reserve (spec §5.3);
- never re-renders history: each call's prompt_ids are built once and stored in
  the event (call-level replay, spec §7.2).

Sampling (spec §8.2, first round): temperature=1, top_p=1, top_k disabled,
repetition_penalty=1, no grammar constraints. If any of these change, the
new/old/reference probability definitions must change with it — the sampling
config hash is recorded on every event so a mismatch fails loudly.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
from dataclasses import dataclass, field
from typing import Any, Protocol

from env.prompts import (
    ANSWER_CLOSE,
    ANSWER_OPEN,
    FINAL_CALL_PROMPT,
    QUERY_CALL_PROMPT,
    QUERY_CLOSE,
    QUERY_OPEN,
    S2_SYSTEM_PROMPT,
)

OPEN_TO_CLOSE = {QUERY_OPEN: QUERY_CLOSE, ANSWER_OPEN: ANSWER_CLOSE}


def sampling_config_hash(sampling: dict) -> str:
    return hashlib.blake2b(
        json.dumps(sampling, sort_keys=True).encode("utf-8"), digest_size=8
    ).hexdigest()


def parse_tagged(text: str, open_tag: str) -> str | None:
    """Extract the first tagged span; returns None when absent or unclosed.
    Reasoning before the tag is allowed (spec §5.2)."""
    close_tag = OPEN_TO_CLOSE[open_tag]
    start = text.find(open_tag)
    if start == -1:
        return None
    body_start = start + len(open_tag)
    end = text.find(close_tag, body_start)
    if end == -1:
        return None
    return text[body_start:end].strip()


class S2Engine(Protocol):
    """Engine protocol. Production implementation wraps vLLM (async); the test
    implementation is a deterministic sync stub, run via asyncio.to_thread."""

    def generate(
        self,
        prompt_text: str,
        max_new_tokens: int,
        sampling: dict,
        stop: list[str] | None = None,
    ) -> dict:
        """Returns {text, prompt_ids, response_ids, old_logprobs, finish_reason}.

        Sync engines implement this and are dispatched with asyncio.to_thread;
        async engines additionally implement `agenerate` (same signature,
        awaited) which takes precedence."""
        ...


def _wants_async(engine: Any) -> bool:
    ag = getattr(engine, "agenerate", None)
    return callable(ag) and not isinstance(getattr(engine, "generate", None), type(None)) and \
        getattr(engine, "PREFER_ASYNC", False)


async def engine_generate(engine: Any, prompt_text: str, max_new_tokens: int,
                          sampling: dict, stop: list[str] | None) -> dict:
    """Dispatch to agenerate when the engine declares PREFER_ASYNC, else run the
    sync generate in a worker thread (keeps the stub fully sync)."""
    if getattr(engine, "PREFER_ASYNC", False) and callable(getattr(engine, "agenerate", None)):
        return await engine.agenerate(prompt_text, max_new_tokens, sampling, stop=stop)
    return await asyncio.to_thread(engine.generate, prompt_text, max_new_tokens,
                                   sampling, stop)


@dataclass
class S2CallResult:
    text: str
    prompt_ids: list[int]
    response_ids: list[int]
    old_logprobs: list[float]
    finish_reason: str
    sampling_config_hash: str
    truncated: bool = False


@dataclass
class S2ProtocolAdapter:
    engine: S2Engine
    tokenizer: Any  # must expose .encode(text) -> list[int]
    sampling: dict = field(default_factory=lambda: {
        "temperature": 1.0, "top_p": 1.0, "top_k": 0, "repetition_penalty": 1.0,
    })
    max_context_tokens: int = 16384
    eval_mode: bool = False

    def __post_init__(self) -> None:
        if self.eval_mode:
            # §16.1 primary evaluation: greedy decode. This is an EVAL-only
            # channel (training/rollout stays at protocol temp=1 per §8.2);
            # the independent sampling hash makes eval calls distinguishable
            # from training calls in every recorded event.
            bad = {k: self.sampling[k] for k in ("top_p", "repetition_penalty")
                   if k in self.sampling and float(self.sampling[k]) != 1.0}
            if "top_k" in self.sampling and int(self.sampling["top_k"]) not in (0, -1):
                bad["top_k"] = self.sampling["top_k"]
            if bad or float(self.sampling.get("temperature", 0.0)) not in (0.0,):
                raise ValueError(
                    f"eval_mode requires greedy (temperature=0/top_p=1/top_k off/rp=1); got {self.sampling}. "
                    "Training-mode sampling is fixed by protocol v1 and unchanged."
                )
        else:
            bad = {}
            for k in ("temperature", "top_p", "repetition_penalty"):
                if k in self.sampling and float(self.sampling[k]) != 1.0:
                    bad[k] = self.sampling[k]
            if "top_k" in self.sampling and int(self.sampling["top_k"]) not in (0, -1):
                bad["top_k"] = self.sampling["top_k"]
            if bad:
                raise ValueError(
                    f"protocol v1 fixes S2 sampling to temp=1/top_p=1/top_k off/rp=1; got {bad}. "
                    "Changing this requires a new protocol revision recorded everywhere. "
                    "(Eval greedy decoding uses S2ProtocolAdapter(eval_mode=True).)"
                )
        self._hash = sampling_config_hash(self.sampling)

    # -- prompt rendering ----------------------------------------------------
    def render_query_prompt(self, question: str, evidence_block: str,
                            remaining_searches: int) -> str:
        return S2_SYSTEM_PROMPT + "\n\n" + QUERY_CALL_PROMPT.format(
            question=question,
            evidence_block=evidence_block,
            remaining_searches=remaining_searches,
            open=QUERY_OPEN,
            close=QUERY_CLOSE,
        )

    def render_final_prompt(self, question: str, evidence_block: str) -> str:
        return S2_SYSTEM_PROMPT + "\n\n" + FINAL_CALL_PROMPT.format(
            question=question,
            evidence_block=evidence_block,
            open=ANSWER_OPEN,
            close=ANSWER_CLOSE,
        )

    # -- call execution ------------------------------------------------------
    async def _call(self, prompt_text: str, max_new_tokens: int, stop: list[str] | None) -> S2CallResult:
        prompt_ids = list(self.tokenizer.encode(prompt_text))
        if len(prompt_ids) > self.max_context_tokens - max_new_tokens:
            # Context overflow is handled upstream by deterministic truncation of
            # the evidence block (spec §5.4); if it still overflows, fail loudly.
            raise ValueError(
                f"prompt {len(prompt_ids)} tokens + {max_new_tokens} new exceeds "
                f"context {self.max_context_tokens}"
            )
        out = await engine_generate(self.engine, prompt_text, max_new_tokens,
                                    self.sampling, stop)
        return S2CallResult(
            text=out["text"],
            prompt_ids=prompt_ids,
            response_ids=[int(t) for t in out["response_ids"]],
            old_logprobs=[float(v) for v in out["old_logprobs"]],
            finish_reason=str(out.get("finish_reason", "unknown")),
            sampling_config_hash=self._hash,
        )

    async def query_call(self, question: str, evidence_block: str, remaining_searches: int,
                         max_query_generated_tokens: int) -> tuple[S2CallResult, str | None]:
        """One query generation. Returns (call, parsed_query_or_None).

        If the tag is not produced (including truncation), the query is invalid:
        the already-generated tokens are kept in the event and the episode ends
        as model_invalid_query (spec §5.3/§5.4) — the tokens still carry their
        recorded logprobs for training.
        """
        prompt = self.render_query_prompt(question, evidence_block, remaining_searches)
        stop = [QUERY_CLOSE]
        call = await self._call(prompt, max_query_generated_tokens, stop)
        query = parse_tagged(call.text, QUERY_OPEN)
        truncated = call.finish_reason == "length"
        if truncated and query is None:
            # keep generated tokens, treat as invalid (spec §5.3)
            return call, None
        if query is None:
            return call, None
        return call, query

    async def final_call(self, question: str, evidence_block: str,
                         max_final_tokens: int) -> tuple[S2CallResult, str | None]:
        prompt = self.render_final_prompt(question, evidence_block)
        stop = [ANSWER_CLOSE]
        call = await self._call(prompt, max_final_tokens, stop)
        answer = parse_tagged(call.text, ANSWER_OPEN)
        return call, answer

    @staticmethod
    def validate_final(text: str) -> str:
        """Episode status from the final call (spec §5.3 validate_final)."""
        if parse_tagged(text, ANSWER_OPEN) is not None:
            return "ok"
        return "model_invalid_answer"
