"""S1 policy worker (spec §10.5, §8.1).

One Ray worker owning the S1 model. Two mutually exclusive phases per outer
iteration:

- ROLLOUT: batched prefill of cached REAL inputs (tokenized once by the loop,
  stored in the events) + first-token option readout + categorical sampling.
  No optimizer exists in this phase.
- UPDATE: replay forward over the same cached real input_ids (never re-query a
  DB or re-tokenize an approximation), compute the fixed-horizon clipped
  categorical loss (spec §8.5) and update ONLY the fresh RL LoRA.

The frozen partner (arm s2_only) loads an inference model, runs under no_grad,
and never gets an optimizer — no weight decay, no scheduler ticks, no steps
(spec §15: distinguish zero-gradient steps from real updates).

`model.eval()` does NOT disable autograd: we keep gradients flowing in eval
mode (dropout is disabled anyway; spec §10.5).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from common.rng import derive_seed, stable_int_hash

# r22b-eval hotfix: triton Autotuner.run 并发首调竞态 —— fla_cache_autotune 的
# check_disk_cache/_bench 在并行线程下读到 None config → "TypeError: 'NoneType'
# object is not a mapping"（xv1bd/bkcft smoke 实锤；r18 训练 S1 串行故从未暴露）。
# 进程级锁只串行化每个 kernel-shape 的首次 autotune；之后走 autotuner cache，
# 锁无竞争、稳态吞吐不受影响。数学不变：argmax/采样只依赖锁内算出的 logits+per-event seed。
import threading as _threading
_TRITON_AUTOTUNE_LOCK = _threading.Lock()

from .s1_readout import (
    LabelSpace,
    entropy_py,
    restricted_logprobs,
    sample_option_py,
)


@dataclass
class S1DecisionInput:
    """One decision input prepared by the loop (already tokenized — the ACTUAL
    input the policy saw, spec §7.2)."""

    input_ids: list[int]
    attention_mask: list[int]
    label_space: str  # "relevance" | "sufficiency"
    event_id: str
    episode_id: str


@dataclass
class S1DecisionOutput:
    event_id: str
    episode_id: str
    sampled_option: int
    option_name: str
    old_logprob: float
    old_probs: list[float]
    entropy: float


class S1PolicyWorker:
    """Torch-backed S1 worker; falls back to a pure-python stub ONLY when torch
    is unavailable (smoke on CPU-only machines) — the stub is for plumbing tests
    and is never eligible for formal results (honest NOT_RUN discipline)."""

    def __init__(
        self,
        model_path: str,
        label_spaces: dict,
        version: str,
        seed: int,
        max_input_tokens: int = 2048,
        training_enabled: bool = True,
        torch_model=None,
        tokenizer=None,
        torch=None,
        stub_rng_seed: int = 0,
    ):
        # build_s1_label_spaces mixes metadata strings (tokenizer_class /
        # prompt_template_sha / note) with the two label-space dicts — accept
        # only mapping values (r2-A1: string value crashed from_mapping).
        self.label_spaces = {k: (v if isinstance(v, LabelSpace) else LabelSpace.from_mapping(
            options=v["options"],
            token_ids=v["option_token_ids"],
            t_cal=float(v.get("t_cal", 1.0)),
            schema_hash=v["schema_hash"],
        )) for k, v in label_spaces.items() if isinstance(v, dict)}
        if "relevance" not in self.label_spaces or "sufficiency" not in self.label_spaces:
            raise ValueError("label_spaces must define relevance and sufficiency")
        self.version = version
        self.seed = seed
        self.max_input_tokens = max_input_tokens
        self.training_enabled = training_enabled
        self.torch_model = torch_model
        self.tokenizer = tokenizer
        self.torch = torch
        self.stub_rng_seed = stub_rng_seed
        self.optimizer = None
        self.scheduler = None
        self._stub_rng_counter = 0

    # ------------------------------------------------------------------ setup
    def attach_optimizer(self, lr: float, weight_decay: float = 0.0,
                         max_grad_norm: float = 1.0):
        import torch

        if self.torch_model is None:
            raise RuntimeError("cannot attach optimizer without a torch model")
        params = [p for p in self.torch_model.parameters() if p.requires_grad]
        if not params:
            raise RuntimeError("no trainable parameters")
        if weight_decay != 0.0:
            raise ValueError("protocol v1 fixes weight_decay=0 (spec §15)")
        self.max_grad_norm = max_grad_norm
        self.optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)

    def has_optimizer(self) -> bool:
        return self.optimizer is not None

    # ---------------------------------------------------------------- rollout
    def _stub_next_logprobs(self, label_space: str) -> list[float]:
        """Deterministic pseudo-probs for the no-torch stub (NOT for formal use)."""
        import random

        rng = random.Random(self.stub_rng_seed + self._stub_rng_counter)
        self._stub_rng_counter += 1
        n = len(self.label_spaces[label_space].options)
        raw = [rng.random() + 0.1 for _ in range(n)]
        z = sum(raw)
        return [math.log(v / z) for v in raw]

    def _last_nonpad_index(self, attention_mask: list[int]) -> int:
        last = -1
        for i, m in enumerate(attention_mask):
            if m:
                last = i
        if last < 0:
            raise ValueError("all-padding row")
        return last

    def prefill_sample(self, batch: list[S1DecisionInput]) -> list[S1DecisionOutput]:
        """Batched prefill + restricted readout + sampling. Returns per-row outputs.

        r22b-eval hotfix: triton Autotuner.run has a concurrent-first-call race
        (fla_cache_autotune → check_disk_cache/_bench reads self.nargs/None config
        under parallel threads → `TypeError: 'NoneType' object is not a mapping`,
        xv1bd/bkcft smoke 实锤). A process-wide lock serializes only the FIRST
        autotune per kernel shape; subsequent calls hit the autotuner cache and
        the lock is uncontended (no steady-state throughput loss). Math is
        unchanged: argmax/sampling outcomes depend only on logits + per-event
        seed, both computed inside the lock per call.
        """
        outs: list[S1DecisionOutput] = []
        if self.torch_model is not None:
            import torch
            device = next(self.torch_model.parameters()).device
            maxlen = max(len(b.input_ids) for b in batch)
            pad_id = self.tokenizer.pad_token_id or 0
            # LEFT padding (SearchJev readout convention: readout at the final
            # position of every row; restricted_menu_logits requires the last
            # attention column all-ones). Events still store the UNPADDED ids.
            # Tensors on the model device (r13/r2 同款 device 错位预防).
            input_ids = torch.full((len(batch), maxlen), pad_id, dtype=torch.long,
                                   device=device)
            attn = torch.zeros((len(batch), maxlen), dtype=torch.long, device=device)
            for i, b in enumerate(batch):
                if len(b.input_ids) > self.max_input_tokens:
                    raise ValueError(f"S1 input {len(b.input_ids)} > max {self.max_input_tokens}")
                input_ids[i, maxlen - len(b.input_ids):] = torch.tensor(b.input_ids, device=device)
                attn[i, maxlen - len(b.attention_mask):] = torch.tensor(b.attention_mask, device=device)
            with torch.no_grad(), _TRITON_AUTOTUNE_LOCK:
                logits = self.torch_model(input_ids=input_ids, attention_mask=attn).logits
            for i, b in enumerate(batch):
                pos = maxlen - 1  # left-padded: readout position is the last column
                row_logits = logits[i, pos]
                ls = self.label_spaces[b.label_space]
                logp = restricted_logprobs(
                    row_logits.unsqueeze(0), ls.option_token_ids, t_cal=ls.t_cal, t_sample=1.0
                )[0]
                import random

                # per-event seed from the §14.2 tuple; stable across processes
                # (never Python hash() — see common.rng.stable_int_hash).
                # Generator must live on the logp device (CUDA worker: CPU
                # generator + cuda tensor => RuntimeError, r10-A1 实锤).
                g = torch.Generator(device=logp.device.type)
                g.manual_seed(derive_seed(self.seed, b.episode_id, 0, 0, "s1",
                                          stable_int_hash([b.event_id]) % (2**31)))
                action = int(torch.multinomial(logp.exp(), 1, generator=g).item())
                outs.append(S1DecisionOutput(
                    event_id=b.event_id,
                    episode_id=b.episode_id,
                    sampled_option=action,
                    option_name=ls.options[action],
                    old_logprob=float(logp[action].item()),
                    old_probs=[float(v) for v in logp.exp()],
                    entropy=float(-(logp.exp() * logp).sum().item()),
                ))
            return outs
        # stub path (no torch): deterministic pseudo sampling, clearly not formal
        for b in batch:
            ls = self.label_spaces[b.label_space]
            logp = self._stub_next_logprobs(b.label_space)
            class _R:
                """Deterministic per-event rng derived from the §14.2 tuple."""
                def __init__(self, seed_int):
                    import random as _r
                    self._r = _r.Random(seed_int & 0x7FFFFFFF)
                def random(self) -> float:
                    return self._r.random()
            r = _R(stable_int_hash([self.seed, b.episode_id, b.event_id,
                                    self._stub_rng_counter]))
            action, chosen = sample_option_py(logp, r)
            outs.append(S1DecisionOutput(
                event_id=b.event_id,
                episode_id=b.episode_id,
                sampled_option=action,
                option_name=ls.options[action],
                old_logprob=chosen,
                old_probs=[math.exp(v) for v in logp],
                entropy=entropy_py(logp),
            ))
        return outs

    # ----------------------------------------------------------------- update
    def compute_loss_and_backward(
        self,
        rows: list[dict],
        n_episodes: int,
        horizon: int,
        clip_eps: float,
        advantage_of_episode: dict[str, float],
    ) -> dict:
        """Replay forward on cached real inputs and take ONE backward.

        rows: [{"input_ids", "attention_mask", "label_space", "sampled_option",
                "old_logprob", "episode_id"}] — the actual rollout events.
        Loss normalization: fixed denominator n_episodes * horizon (spec §8.5);
        invalid events masked out. Returns metrics incl. clip fraction.
        """
        if not self.training_enabled or self.optimizer is None:
            raise RuntimeError("update phase called on a worker without an optimizer")
        if self.torch_model is None:
            # stub mode: no real model — zero valid gradient events, no step
            # (honest §15 semantics: opportunity recorded, scheduler not advanced)
            return {"loss": 0.0, "clip_fraction": 0.0, "entropy": 0.0, "n_events": 0,
                    "grad_norm": None, "stepped": False,
                    "stub_mode": True}
        import torch

        device = next(self.torch_model.parameters()).device
        valid = [r for r in rows if r.get("valid", True)]
        terms = []
        clip_hits = 0
        n_events = 0
        entropy_sum = 0.0
        self.optimizer.zero_grad()
        if valid:
            pad_id = self.tokenizer.pad_token_id or 0
            # Gradient-chunked update: a full-minibatch forward materializes
            # logits [rows, maxlen, vocab] fp32 — 96-192 rows × 2048 × 151936
            # × 4B = 60-240 GB (r11-A1 OOM 实锤, 79GB card). Chunk to
            # CHUNK rows per forward, backward immediately per chunk (grads
            # accumulate across chunks; the loss denominator stays the
            # protocol-wide n_episodes * horizon, so chunking is exact).
            # r23: chunk size leaves hardcode — runtime.s1_update_chunk_rows
            # (default 4 = the historical value; the 8-card r23 layout gives
            # S1 an exclusive card, so 16 rows/chunk ≈ 4× fewer kernel-launch
            # serial passes at ~5GB/chunk logits → ~20GB peak, still safe).
            CHUNK = int(getattr(self, "update_chunk_rows", 4) or 4)
            denom = float(n_episodes * horizon)
            for c0 in range(0, len(valid), CHUNK):
                chunk = valid[c0:c0 + CHUNK]
                maxlen = max(len(r["input_ids"]) for r in chunk)
                # LEFT padding on the model device — MUST match the rollout-side
                # prefill_sample layout exactly (SearchJev readout at the final
                # position; RoPE offsets differ between LEFT/RIGHT padding, so a
                # RIGHT-padded replay would not reproduce the behavior logprob —
                # §17 "old/new 同权重重放" acceptance).
                input_ids = torch.full((len(chunk), maxlen), pad_id, dtype=torch.long,
                                       device=device)
                attn = torch.zeros((len(chunk), maxlen), dtype=torch.long, device=device)
                for i, r in enumerate(chunk):
                    input_ids[i, maxlen - len(r["input_ids"]):] = torch.tensor(r["input_ids"], device=device)
                    attn[i, maxlen - len(r["attention_mask"]):] = torch.tensor(r["attention_mask"], device=device)
                logits = self.torch_model(input_ids=input_ids, attention_mask=attn).logits
                chunk_terms = []
                for i, r in enumerate(chunk):
                    pos = maxlen - 1  # left-padded: readout at the last column (same as rollout)
                    ls = self.label_spaces[r["label_space"]]
                    logp = restricted_logprobs(
                        logits[i, pos].unsqueeze(0), ls.option_token_ids, t_cal=ls.t_cal, t_sample=1.0
                    )[0]
                    new_logp = logp[int(r["sampled_option"])]
                    old_logp = torch.tensor(float(r["old_logprob"]), device=device)
                    adv = torch.tensor(float(advantage_of_episode[r["episode_id"]]), device=device)
                    ratio = torch.exp(new_logp - old_logp)
                    unclipped = ratio * adv
                    clipped = ratio.clamp(1 - clip_eps, 1 + clip_eps) * adv
                    term = -torch.minimum(unclipped, clipped)
                    chunk_terms.append(term / denom)
                    n_events += 1
                    if float(ratio.clamp(1 - clip_eps, 1 + clip_eps).item()) != float(ratio.item()):
                        clip_hits += 1
                    entropy_sum += float(-(logp.exp() * logp).sum().item())
                # per-chunk backward frees this chunk's autograd graph before
                # the next forward (fp32 0.8B: peak ~4 rows × logits ≈ 5 GB).
                # empty_cache after each chunk: varying maxlen per chunk
                # fragments the caching allocator across the 24-48 chunk passes
                # of one update (r15-A1: 62GB accumulated → OOM at iter2 even
                # though iter1 completed; expandable_segments is set env-side,
                # this is the belt-and-braces in-process guard).
                chunk_loss = torch.stack(chunk_terms).sum()
                chunk_loss.backward()
                loss_val = float(chunk_loss.detach().item())
                terms.append(loss_val)
                del logits, chunk_loss
                torch.cuda.empty_cache()

        if n_events == 0:
            return {"loss": 0.0, "clip_fraction": 0.0, "entropy": 0.0, "n_events": 0,
                    "grad_norm": None, "stepped": False}

        loss = None  # grads already accumulated per chunk; total for logging:
        total_loss = sum(terms)
        grad_norm = torch.nn.utils.clip_grad_norm_(
            [p for p in self.torch_model.parameters() if p.requires_grad], self.max_grad_norm
        )
        self.optimizer.step()
        return {
            "loss": total_loss,
            "clip_fraction": clip_hits / n_events,
            "entropy": entropy_sum / n_events,
            "n_events": n_events,
            "grad_norm": float(grad_norm),
            "stepped": True,
        }

    # ------------------------------------------------------------- versioning
    def publish_new_version(self, new_version: str) -> None:
        self.version = new_version

    def parameter_hash(self) -> str:
        """Hash of trainable params — used by the freeze check (§17)."""
        import hashlib

        if self.torch_model is None:
            return "stub"
        h = hashlib.blake2b(digest_size=16)
        for n, p in sorted(self.torch_model.named_parameters()):
            h.update(n.encode())
            h.update(p.detach().numpy().tobytes())
        return h.hexdigest()
