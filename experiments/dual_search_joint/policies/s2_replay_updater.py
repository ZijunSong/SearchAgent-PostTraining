"""S2 replay updater (spec §8.5/§9, A2/A4 training side).

Symmetric to S1PolicyWorker.compute_loss_and_backward: one optimizer owning a
fresh RL LoRA over the frozen S2₀ base; the update phase REPLAYS each S2Event's
own (prompt_ids + response_ids) with teacher forcing and applies the fixed-
horizon token-level clipped loss  L2 = sum(-min(r*A, clip(r)*A)) / (B*8192).

Design points pinned by the spec:
- call-level replay: the event stores prompt_ids/response_ids recorded at
  behavior time (§7.2). Nothing is re-tokenized: ids are replayed verbatim.
- old_logprob per token comes from the event (behavior snapshot). Backend delta
  honesty (§17.1): replay runs on Transformers while behavior came from vLLM —
  the delta is EXPECTED and is reported (backend_logprob_delta_mean), not hidden.
- advantage is COPIED per episode (§10.3), never recomputed at call level.
- fixed denominator B*H2 with B = optimizer-minibatch episode count (§8.5);
  each response chunk scales its OWN backward by the fixed denominator, so the
  accumulated gradient is mathematically identical to one whole-minibatch
  backward (gradients are linear); exactly ONE optimizer.step() per coordinator
  minibatch (§9.1).
- only the fresh RL LoRA trains (PEFT lora_B=0 at init = identity, §3.2).

Memory contract (r19-A2 OOM fix, 2026-11-20):
- the S2 trainer owns cuda:2 (79GB) alone on the 2n16g layout, with the fp32
  Qwen3.5-9B base (~38GB weights) resident. The r18 "microbatch_tokens" knob
  only chunked ROW accumulation — a single row still forwarded the whole
  sequence and materialized [T, vocab] fp32 logits + log_softmax (~8-24GB),
  which OOM'd even at microbatch_tokens=2048 (hgkxd: 77.4GB allocated on GPU2).
- now each row is processed in response chunks of `response_chunk_tokens`
  (default 2048): chunk forward runs `ids[:P+ce-1]` with `logits_to_keep=K`
  (transformers ≥5.17 slices the lm_head input, so only the K response rows of
  [K, vocab] logits ever exist), per-token logprobs come from fused
  cross_entropy instead of a full [K, vocab] fp32 log_softmax, and each chunk
  backward()s immediately so the autograd graph never spans two chunks.
- gradient checkpointing (use_reentrant=False) keeps the 32-layer activations
  at boundary size; model.train() is enforced because checkpointing is a no-op
  under eval mode.

r23 row batching (2026-11-27, 8-card full-utilization profile):
- `row_batch` > 1 groups call rows into ONE padded forward per chunk-step
  (left padding + explicit position_ids, footprint-sorted so padding waste
  stays bounded). The per-token PPO math is unchanged: each row's tokens enter
  the loss through its own CE slice against its own targets, the fixed
  denominator B*H2 scales each chunk-step's single summed backward, and grads
  accumulate across chunk-steps — the accumulated gradient equals the per-row
  loop's up to fp reassociation.
- Correctness gate (belt-and-braces): the FIRST batched call probes
  batched-vs-per-row token logprob agreement under no_grad on real rows.
  max|delta| > 0.05 (a padding/position bug shifts logprobs O(1)+; bf16
  kernel-tiling noise is ~1e-2) flips the updater to the legacy per-row path
  for the REST OF THE RUN. A wrong batching implementation can cost speed,
  never silently corrupt gradients.
"""

from __future__ import annotations

from typing import Any


def plan_s2_row_batches(
    rows: list[dict], row_batch: int, chunk_tokens: int,
    batch_token_budget: int = 32768,
) -> list[list[int]]:
    """Group row indices into forward batches (pure function; unit-tested).

    - sorted by full footprint (prompt + whole response) so a batch's padded
      lengths are similar → bounded padding waste;
    - a batch breaks when it reaches `row_batch` rows, when adding the next
      row would exceed `batch_token_budget` total padded tokens (gradient-
      checkpointing boundary activations scale with batch_tokens — the
      absolute cap keeps worst-case memory flat), or when the next row's
      footprint exceeds 4× the batch's minimum (ratio cap);
    - rows never reordered in the returned sense — batches are index lists;
      the caller accumulates grads over batches, and grad accumulation is
      order-independent up to fp reassociation.
    """
    footprint = [
        max(1, len(r.get("prompt_ids", [])) + len(r.get("response_ids", [])) - 1)
        for r in rows
    ]
    order = sorted(range(len(rows)), key=lambda i: footprint[i])
    batches: list[list[int]] = []
    cur: list[int] = []
    cur_min = 0
    cur_tokens = 0
    for i in order:
        f = footprint[i]
        if cur and (
            len(cur) >= row_batch
            or cur_tokens + f > batch_token_budget
            or f > 4 * cur_min
        ):
            batches.append(cur)
            cur, cur_min, cur_tokens = [], 0, 0
        if not cur:
            cur_min = f
        cur.append(i)
        cur_tokens += f
    if cur:
        batches.append(cur)
    return batches


class S2ReplayUpdater:
    def __init__(self, model, tokenizer, lr: float, max_grad_norm: float = 1.0,
                 response_chunk_tokens: int = 1024, version: str = "s2-0",
                 gradient_checkpointing: bool = True,
                 row_batch: int = 1, batch_token_budget: int = 32768):
        import torch

        self.torch_model = model
        self.tokenizer = tokenizer
        self.version = version
        # r19-A2 (2026-11-20) OOM 实锤：microbatch_tokens 只按行分块累积，
        # 单行 forward 仍整体过 → [T, 248320] fp32 logits+log_softmax ~10-24GB
        # 把 cuda:2 (79GB) 打满（hgkxd 77.4GB allocated）。改为行内 response
        # chunk：每 chunk 单独 forward(logits_to_keep)+fused CE+即时 backward，
        # autograd 图从不跨 chunk。梯度累积语义不变（固定分母 B*H2 每 chunk
        # 各自 scale，线性等价）。
        # r21-A2 (2026-11-21)：chunk 2048→1024——qw7ta iter421 的长尾 5.36GB
        # 单块申请（K=2048 × vocab 248320 fp32）在碎片化池里接不住，砍半到
        # ~2.7GB（梯度线性等价不变，只是分块粒度变化）。
        self.response_chunk_tokens = int(response_chunk_tokens)
        # r23 row batching (see module docstring): 1 = legacy per-row path
        self.row_batch = max(1, int(row_batch))
        self.batch_token_budget = max(1, int(batch_token_budget))
        self._batch_mode = self.row_batch > 1
        self._probe_report: dict | None = None
        trainable = [p for p in model.parameters() if p.requires_grad]
        if not trainable:
            raise RuntimeError(
                "S2ReplayUpdater: no trainable parameters (attach a fresh RL LoRA first)")
        if gradient_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
            # checkpointing is a no-op under eval mode — enforce train mode
            model.train()
            model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False})
        self.optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.0)
        self.max_grad_norm = max_grad_norm

    # ------------------------------------------------------------------
    def _replay_row_backward(self, r: dict, denom: float, clip_eps: float,
                             advantage: float, device) -> dict:
        """Forward+backward ONE call row in response chunks; returns detached
        per-row stats. Each chunk's backward is scaled by the FIXED denominator
        (B*H2), so accumulated grads equal the whole-row backward (linear)."""
        import torch
        import torch.nn.functional as F

        prompt_ids = r["prompt_ids"]
        response_ids = r["response_ids"]
        n_prompt = len(prompt_ids)
        n_resp = len(response_ids)
        # position P+j-1 predicts response token j (j=0 needs the prompt's last
        # position), so a non-empty prompt is a hard precondition of the
        # logits_to_keep alignment below.
        assert n_prompt >= 1, "S2ReplayUpdater: empty prompt_ids in call row"
        old_list = [float(v) for v in r["old_log_probs"]]
        mask_list = r.get("response_mask") or [1] * n_resp
        ids = torch.tensor([prompt_ids + response_ids], device=device)

        term_full = 0.0  # detached logging sum (unnormalized)
        n_events = 0
        clip_hits = 0
        delta_sum = 0.0
        delta_vals: list[float] = []

        cs = 0
        while cs < n_resp:
            ce = min(cs + self.response_chunk_tokens, n_resp)
            K = ce - cs
            # prefix through input position P+ce-2: its last K logits rows sit
            # exactly at positions P+cs-1 .. P+ce-2, which predict response
            # tokens cs .. ce-1.
            prefix = ids[:, : n_prompt + ce - 1]
            logits = self.torch_model(input_ids=prefix, logits_to_keep=K).logits[0]
            targets = ids[0, n_prompt + cs: n_prompt + ce]
            # -CE ≡ log_softmax(...).gather(target); fused kernel avoids the
            # [K, vocab] fp32 log_softmax materialization
            new_logps = -F.cross_entropy(logits.float(), targets, reduction="none")
            old = torch.tensor(old_list[cs:ce], device=device)
            mask = torch.tensor([float(m) for m in mask_list[cs:ce]], device=device)
            ratio = torch.exp(new_logps - old.detach())
            unclipped = ratio * advantage
            clipped = ratio.clamp(1 - clip_eps, 1 + clip_eps) * advantage
            term = -torch.minimum(unclipped, clipped) * mask
            (term.sum() / denom).backward()

            term_full += float(term.detach().sum())
            n_events += int(mask.sum().item())
            clip_hits += int((ratio.clamp(1 - clip_eps, 1 + clip_eps) != ratio)
                             .sum().item())
            per_tok = (new_logps.detach() - old).abs().tolist()
            delta_sum += float(sum(per_tok))
            delta_vals.extend(per_tok)
            cs = ce
            # r20-A2 (2026-11-21) 碎片化 OOM（qw7ta iter421：57.75 allocated +
            # 7.95 reserved-unallocated，长尾 5.36GB 单块申请差 1.52GB）：变长
            # chunk 的 caching-allocator 碎块跨 400+ iters 积累。统计提取完后
            # 逐 chunk 释放 logits 与缓存（belt-and-braces，与 A1 r16 同款）。
            del logits, new_logps, term, ratio, unclipped, clipped, mask, old
            torch.cuda.empty_cache()

        return {"term_full": term_full, "n_events": n_events,
                "clip_hits": clip_hits, "delta_sum": delta_sum,
                "delta_vals": delta_vals}

    # -------------------------------------------------------------- r23 batch
    def _batched_logprobs_nograd(self, rows: list[dict], device) -> list[list[float]]:
        """no_grad batched per-token replay logprobs (probe side A).
        The model stays in TRAIN mode: dropout is 0.0 (numerically identical)
        and eval() would silently disable gradient checkpointing — the probe
        must not blow up activation memory on long sample rows."""
        import torch

        with torch.no_grad():
            return self._replay_batch_forward_logprobs(rows, device)

    def _replay_batch_forward_logprobs(self, rows: list[dict], device) -> list[list[float]]:
        """Batched chunk-step loop: ONE padded forward per step over all active
        rows; returns per-row concatenated per-token replay logprobs. With grad
        enabled the same construction is used for the real update (the PPO
        backward is a single summed backward per chunk-step — see
        _replay_batch_backward)."""
        import torch
        import torch.nn.functional as F

        chunk = self.response_chunk_tokens
        n_prompt = [len(r["prompt_ids"]) for r in rows]
        n_resp = [len(r["response_ids"]) for r in rows]
        pad_id = self.tokenizer.pad_token_id or 0
        out: list[list[float]] = [[] for _ in rows]
        n_steps = max((n + chunk - 1) // chunk for n in n_resp)
        for _t in range(n_steps):
            active = [i for i in range(len(rows)) if n_resp[i] > _t * chunk]
            if not active:
                break
            cs = {i: _t * chunk for i in active}
            ce = {i: min(cs[i] + chunk, n_resp[i]) for i in active}
            K = {i: ce[i] - cs[i] for i in active}
            K_max = max(K.values())
            L = {i: n_prompt[i] + ce[i] - 1 for i in active}
            L_max = max(L.values())
            input_ids = torch.full((len(active), L_max), pad_id, dtype=torch.long, device=device)
            attn = torch.zeros((len(active), L_max), dtype=torch.long, device=device)
            pos = torch.zeros((len(active), L_max), dtype=torch.long, device=device)
            for j, i in enumerate(active):
                # predictor of response token j sits at input position
                # n_prompt+j-1 → this chunk's predictors are the LAST K_i
                # positions of prompt + response[:ce-1] (same alignment as the
                # per-row path; LEFT padding keeps RoPE offsets content-only)
                ids_i = rows[i]["prompt_ids"] + rows[i]["response_ids"][: ce[i] - 1]
                input_ids[j, L_max - L[i]:] = torch.tensor(ids_i, device=device)
                attn[j, L_max - L[i]:] = 1
                pos[j, L_max - L[i]:] = torch.arange(L[i], device=device)
            logits = self.torch_model(input_ids=input_ids, attention_mask=attn,
                                      position_ids=pos, logits_to_keep=K_max).logits
            for j, i in enumerate(active):
                w0 = K_max - ce[i] + cs[i]  # window offset of this chunk's first predictor
                logp_slice = logits[j, w0: w0 + K[i]]
                targets = torch.tensor(rows[i]["response_ids"][cs[i]: ce[i]], device=device)
                new_logps = -F.cross_entropy(logp_slice.float(), targets, reduction="none")
                out[i].extend(new_logps.detach().tolist())
            del logits
        return out

    def _row_logprobs_nograd(self, r: dict, device) -> list[float]:
        """no_grad legacy per-row replay logprobs (probe side B; mirrors
        _replay_row_backward's forward math exactly). Train mode kept — see
        _batched_logprobs_nograd."""
        import torch
        import torch.nn.functional as F

        with torch.no_grad():
            prompt_ids, response_ids = r["prompt_ids"], r["response_ids"]
            n_prompt, n_resp = len(prompt_ids), len(response_ids)
            ids = torch.tensor([prompt_ids + response_ids], device=device)
            logps: list[float] = []
            cs = 0
            while cs < n_resp:
                ce = min(cs + self.response_chunk_tokens, n_resp)
                K = ce - cs
                logits = self.torch_model(
                    input_ids=ids[:, : n_prompt + ce - 1], logits_to_keep=K).logits[0]
                targets = ids[0, n_prompt + cs: n_prompt + ce]
                new_logps = -F.cross_entropy(logits.float(), targets, reduction="none")
                logps.extend(new_logps.tolist())
                cs = ce
        return logps

    def probe_row_batch_equivalence(self, sample_rows: list[dict],
                                    device, tol: float = 0.05) -> dict:
        """Compare batched vs per-row replay logprobs under no_grad. Runs once
        (first batched update) on real rows; a fail flips _batch_mode off for
        the rest of the run (module docstring r23)."""
        rows = [r for r in sample_rows
                if r.get("response_ids") and r.get("old_log_probs")][: self.row_batch]
        if len(rows) < 2:
            # batch of 1 is trivially the per-row path; nothing to disprove
            return {"pass": True, "n_rows": len(rows), "max_delta": 0.0,
                    "note": "trivial (single-row sample)"}
        batched = self._batched_logprobs_nograd(rows, device)
        per_row = [self._row_logprobs_nograd(r, device) for r in rows]
        max_delta = 0.0
        for b, p in zip(batched, per_row):
            assert len(b) == len(p), "probe length mismatch (batching alignment bug)"
            for xb, xp in zip(b, p):
                max_delta = max(max_delta, abs(xb - xp))
        return {"pass": bool(max_delta <= tol), "n_rows": len(rows),
                "max_delta": float(max_delta), "tol": tol}

    def _replay_batch_backward(self, rows: list[dict], denom: float, clip_eps: float,
                               advantages: list[float], device) -> dict:
        """Forward+backward a WHOLE batch per chunk-step: one padded forward,
        all rows' PPO terms summed into ONE backward (identical accumulation
        semantics to per-row backwards — grads are linear — with B× fewer
        kernel-launch serial passes)."""
        import torch
        import torch.nn.functional as F

        chunk = self.response_chunk_tokens
        B = len(rows)
        n_prompt = [len(r["prompt_ids"]) for r in rows]
        n_resp = [len(r["response_ids"]) for r in rows]
        pad_id = self.tokenizer.pad_token_id or 0
        term_full = [0.0] * B
        n_events = [0] * B
        clip_hits = [0] * B
        delta_sum = [0.0] * B
        delta_vals: list[list[float]] = [[] for _ in range(B)]
        n_steps = max((n + chunk - 1) // chunk for n in n_resp)
        for _t in range(n_steps):
            active = [i for i in range(B) if n_resp[i] > _t * chunk]
            if not active:
                break
            cs = {i: _t * chunk for i in active}
            ce = {i: min(cs[i] + chunk, n_resp[i]) for i in active}
            K = {i: ce[i] - cs[i] for i in active}
            K_max = max(K.values())
            L = {i: n_prompt[i] + ce[i] - 1 for i in active}
            L_max = max(L.values())
            input_ids = torch.full((len(active), L_max), pad_id, dtype=torch.long, device=device)
            attn = torch.zeros((len(active), L_max), dtype=torch.long, device=device)
            pos = torch.zeros((len(active), L_max), dtype=torch.long, device=device)
            for j, i in enumerate(active):
                ids_i = rows[i]["prompt_ids"] + rows[i]["response_ids"][: ce[i] - 1]
                input_ids[j, L_max - L[i]:] = torch.tensor(ids_i, device=device)
                attn[j, L_max - L[i]:] = 1
                pos[j, L_max - L[i]:] = torch.arange(L[i], device=device)
            logits = self.torch_model(input_ids=input_ids, attention_mask=attn,
                                      position_ids=pos, logits_to_keep=K_max).logits
            step_terms = []
            for j, i in enumerate(active):
                w0 = K_max - ce[i] + cs[i]
                logp_slice = logits[j, w0: w0 + K[i]]
                targets = torch.tensor(rows[i]["response_ids"][cs[i]: ce[i]], device=device)
                # -CE ≡ log_softmax(...).gather(target); fused kernel avoids the
                # [K, vocab] fp32 log_softmax materialization (per-row path note)
                new_logps = -F.cross_entropy(logp_slice.float(), targets, reduction="none")
                old = torch.tensor([float(v) for v in rows[i]["old_log_probs"][cs[i]: ce[i]]],
                                   device=device)
                mask = torch.tensor(
                    [float(m) for m in (rows[i].get("response_mask") or [1] * n_resp[i])[cs[i]: ce[i]]],
                    device=device)
                adv = advantages[i]
                ratio = torch.exp(new_logps - old.detach())
                unclipped = ratio * adv
                clipped = ratio.clamp(1 - clip_eps, 1 + clip_eps) * adv
                term = -torch.minimum(unclipped, clipped) * mask
                step_terms.append(term)
                term_full[i] += float(term.detach().sum())
                n_events[i] += int(mask.sum().item())
                clip_hits[i] += int((ratio.clamp(1 - clip_eps, 1 + clip_eps) != ratio)
                                    .sum().item())
                per_tok = (new_logps.detach() - old).abs().tolist()
                delta_sum[i] += float(sum(per_tok))
                delta_vals[i].extend(per_tok)
            # ONE summed backward per chunk-step: grads accumulate across
            # steps into the same .grad buffers (fixed-denominator scaling
            # preserved — identical to the per-row loop, linear in the terms)
            (torch.stack([t.sum() for t in step_terms]).sum() / denom).backward()
            del logits, step_terms
            torch.cuda.empty_cache()
        return {"term_full": term_full, "n_events": n_events,
                "clip_hits": clip_hits, "delta_sum": delta_sum,
                "delta_vals": delta_vals}

    def __call__(self, rows: list[dict], n_episodes: int, horizon: int,
                 clip_eps: float, advantage_of_episode: dict[str, float]) -> dict:
        import torch

        # Row key contract: build_s2_call_rows (training/losses.py) emits
        # "old_log_probs" (token list) + "response_ids" + "response_mask".
        # A previous version filtered on r.get("old_logprobs") — a key that
        # NEVER existed in call rows — so `valid` was always [] and the updater
        # silently early-returned stepped=False every minibatch: no S2 update
        # ever happened (r10-r17 的 s2_clip/s2_grad_norm 全 None 的真根因)，
        # while add_s2_backward still counted tokens in the ledger.
        # Fail loudly on contract drift instead of silently no-op'ing again.
        valid = []
        for r in rows:
            if r.get("valid", True) is False:
                continue
            if not r.get("response_ids") or not r.get("old_log_probs"):
                raise KeyError(
                    "S2ReplayUpdater row missing required keys response_ids/"
                    "old_log_probs — build_s2_call_rows contract drift")
            valid.append(r)
        if not valid or n_episodes <= 0:
            return {"loss": 0.0, "clip_fraction": 0.0, "n_events": 0,
                    "grad_norm": None, "stepped": False,
                    "backend_logprob_delta_mean": None}

        device = next(self.torch_model.parameters()).device
        denom = n_episodes * horizon
        n_events = 0
        clip_hits = 0
        delta_sum = 0.0
        delta_vals: list[float] = []  # per-token |replay - behavior| for the p99
        terms_full = 0.0  # logging value (unnormalized sum)

        self.optimizer.zero_grad()

        # r23 dispatch: batched path (row_batch > 1) with a first-use
        # equivalence probe; a probe fail permanently falls back to per-row.
        use_batch = self._batch_mode and len(valid) > 1
        if use_batch and self._probe_report is None:
            self._probe_report = self.probe_row_batch_equivalence(valid, device)
            if not self._probe_report["pass"]:
                use_batch = False
                self._batch_mode = False  # rest of the run stays legacy
            print(f"[s2-replay] row-batch probe: {self._probe_report} "
                  f"→ mode={'batched' if use_batch else 'per-row fallback'}", flush=True)
        elif not self._batch_mode:
            use_batch = False

        if use_batch:
            batches = plan_s2_row_batches(valid, self.row_batch,
                                          self.response_chunk_tokens,
                                          self.batch_token_budget)
            for batch_idx in batches:
                rows_b = [valid[i] for i in batch_idx]
                advs = [float(advantage_of_episode[rows_b[j]["episode_id"]])
                        for j in range(len(rows_b))]
                stats = self._replay_batch_backward(
                    rows_b, denom, clip_eps, advs, device)
                terms_full += sum(stats["term_full"])
                n_events += sum(stats["n_events"])
                clip_hits += sum(stats["clip_hits"])
                delta_sum += sum(stats["delta_sum"])
                for dv in stats["delta_vals"]:
                    delta_vals.extend(dv)
        else:
            for r in valid:
                stats = self._replay_row_backward(
                    r, denom, clip_eps,
                    float(advantage_of_episode[r["episode_id"]]), device)
                terms_full += stats["term_full"]
                n_events += stats["n_events"]
                clip_hits += stats["clip_hits"]
                delta_sum += stats["delta_sum"]
                delta_vals.extend(stats["delta_vals"])

        if n_events == 0:
            # zero-masked rows already backward'd zero grads; nothing to step
            return {"loss": 0.0, "clip_fraction": 0.0, "n_events": 0,
                    "grad_norm": None, "stepped": False,
                    "backend_logprob_delta_mean": None}

        loss_value = terms_full / denom
        grad_norm = torch.nn.utils.clip_grad_norm_(
            [p for p in self.torch_model.parameters() if p.requires_grad],
            self.max_grad_norm)
        self.optimizer.step()
        delta_p99 = None
        if delta_vals:
            sv = sorted(delta_vals)
            delta_p99 = sv[min(len(sv) - 1, int(0.99 * len(sv)))]
        return {
            "loss": loss_value,
            "clip_fraction": clip_hits / max(1, n_events),
            "n_events": n_events,
            "grad_norm": float(grad_norm),
            "stepped": True,
            "backend_logprob_delta_mean": delta_sum / max(1, n_events),
            "backend_logprob_delta_p99": delta_p99,
        }

    def publish_new_version(self, new_version: str) -> None:
        self.version = new_version
