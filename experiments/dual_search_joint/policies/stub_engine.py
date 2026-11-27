"""Deterministic stub S2 engine + tokenizer for CPU smoke/tests.

Explicitly NOT a policy: it exists so the loop/controller/recording plumbing
can be exercised on machines without GPU/vLLM. Formal results never come from
this engine (same honesty rule as the S1 worker stub). It deterministically
produces <query>/<answer> spans derived from the prompt content.
"""

from __future__ import annotations

import hashlib
import math
import re


class StubTokenizer:
    """Word-hash tokenizer: stable, dependency-free, NOT the model tokenizer."""

    def __init__(self, pad_token_id: int = 0, vocab_size: int = 8192):
        self.pad_token_id = pad_token_id
        self.vocab_size = vocab_size

    def encode(self, text: str) -> list[int]:
        ids = []
        for w in re.findall(r"\w+", text.lower()):
            h = int.from_bytes(hashlib.blake2b(w.encode(), digest_size=4).digest(), "big")
            ids.append(1 + h % (self.vocab_size - 1))
        return ids

    def decode(self, ids: list[int]) -> str:
        return " ".join(f"t{i}" for i in ids)

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True,
                            enable_thinking=False) -> str:
        """Pass-through render (stub has no chat template). DualSearchLoop's
        searchjev mode wraps S1 inputs with this; the test fixture asserts the
        loop plumbing, not template contents."""
        parts = [m.get("content", "") for m in messages]
        if add_generation_prompt:
            parts.append("")
        return "\n".join(parts)


class StubS2Engine:
    """Deterministic engine: emits a query span from the Question line, an
    answer span derived from prompt hashes. Logprobs are deterministic
    pseudo-values. finish_reason is always 'stop'."""

    def __init__(self, mode: str = "query_or_answer", failure_rate: float = 0.0):
        self.mode = mode
        self.failure_rate = failure_rate
        self.calls = 0

    def generate(self, prompt_text: str, max_new_tokens: int, sampling: dict,
                 stop: list[str] | None = None) -> dict:
        self.calls += 1
        # NOTE: the system prompt mentions BOTH tags, so tag presence is not a
        # final-call signal; the per-call instruction phrases are.
        is_final = "answer the question" in prompt_text
        m = re.search(r"Question: (.+)", prompt_text)
        question = m.group(1).strip() if m else "unknown question"
        if is_final:
            h = hashlib.blake2b(("ans|" + question).encode(), digest_size=4).hexdigest()
            body = f"stub answer {h[:8]}"
            open_tag, close_tag = "<answer>", "<" + "/answer>"
        else:
            # a query that changes as evidence accumulates (so the loop advances)
            ev_idx = prompt_text.count("[1]")
            h = hashlib.blake2b(f"{question}|{ev_idx}".encode(), digest_size=4).hexdigest()
            body = f"stub query {h[:8]}"
            open_tag, close_tag = "<query>", "<" + "/query>"
        text = f"Stub reasoning for {'final' if is_final else 'query'}.\n{open_tag}{body}{close_tag}"
        tok = StubTokenizer()
        response_ids = tok.encode(body)[:max(1, max_new_tokens)]
        logprobs = [-0.02 - 0.001 * (i % 7) for i in range(len(response_ids))]
        return {
            "text": text,
            "prompt_ids": tok.encode(prompt_text),
            "response_ids": response_ids,
            "old_logprobs": logprobs,
            "finish_reason": "stop",
        }


class StubS1Tokenizer(StubTokenizer):
    pass
