"""Real-mode runtime assembly for A0 (and later arms) on the GPU machine.

Builds the actual engines from a resolved config:
- S2: S2VLLMEngine (vLLM, TP=1, one GPU) wrapped by S2ProtocolAdapter
      (eval_mode for greedy §16.1);
- S1: S1WorkerReal over the merged S1₀ checkpoint on its own GPU
      (inference-only, argmax §16.1 — training arms use S1PolicyWorker);
- retrieval: SalRetriever (search+read over the SAL BM25 service) behind
  CachedRetriever (exact-key);
- loop: the same DualSearchLoop used by stub runs (one code path, real
  engines, s1_prompt_mode="searchjev").

Failures are loud: a missing checkpoint or a torch import error aborts with a
clear message and the entry writes DONE.json status=NOT_RUN (never stub).
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from env.retrieval_client import CachedRetriever, build_retriever  # noqa: E402


@dataclass
class RealRuntime:
    loop: object
    s1_worker: object
    s2_adapter: object
    retriever: object
    tokenizer_s1: object
    label_spaces: dict
    notes: list


class S1WorkerReal:
    """Inference-only S1 sampler over the real model (A0 frozen; §10.5 rollout
    phase semantics; §16.1 eval argmax over legal options). prefill_sample
    consumes loop-built batches (already tokenized through the SearchJev chat
    template) and does restricted readout."""

    def __init__(self, model, tok, label_spaces: dict, seed: int, max_input_tokens: int):
        self.torch_model = model
        self.tokenizer = tok
        self.label_spaces = {k: v for k, v in label_spaces.items()
                             if k in ("relevance", "sufficiency")}
        self.seed = seed
        self.max_input_tokens = max_input_tokens

    def prefill_sample(self, batch):
        import torch

        from policies.s1_readout import restricted_logprobs

        device = next(self.torch_model.parameters()).device
        outs = []
        maxlen = max(len(b.input_ids) for b in batch)
        pad_id = self.tokenizer.pad_token_id or 0
        # LEFT padding (SearchJev readout convention — readout at final position);
        # inputs MUST be on the model's device (r13: cpu ids vs cuda:1 weights)
        input_ids = torch.full((len(batch), maxlen), pad_id, dtype=torch.long,
                               device=device)
        attn = torch.zeros((len(batch), maxlen), dtype=torch.long, device=device)
        for i, b in enumerate(batch):
            input_ids[i, maxlen - len(b.input_ids):] = torch.tensor(b.input_ids)
            attn[i, maxlen - len(b.attention_mask):] = torch.tensor(b.attention_mask)
        with torch.no_grad():
            logits = self.torch_model(input_ids=input_ids, attention_mask=attn).logits
        for i, b in enumerate(batch):
            row_logits = logits[i, maxlen - 1]
            ls = self.label_spaces[b.label_space]
            logp = restricted_logprobs(row_logits.unsqueeze(0), ls["option_token_ids"],
                                       t_cal=float(ls.get("t_cal", 1.0)), t_sample=1.0)[0]
            probs = logp.exp()
            best = int(probs.argmax().item())  # §16.1 argmax over legal options
            outs.append(type("S1Out", (), {
                "event_id": b.event_id, "episode_id": b.episode_id,
                "sampled_option": best, "option_name": ls["options"][best],
                "old_logprob": float(logp[best].item()),
                "old_probs": [float(v) for v in probs],
                "entropy": float(-(probs * logp).sum().item()),
            })())
        return outs


def build_real_runtime(cfg: dict, run_dir: str, purpose: str = "eval") -> RealRuntime:
    """Construct all real engines. Requires GPU + locked deps; raises loudly.

    purpose="eval":  S2 greedy (§16.1), S1 argmax (S1WorkerReal), S1 on cuda:1.
    purpose="train": S2 protocol temp=1 (§8.2), S1 trainable S1PolicyWorker on
                     cuda:1 with a fresh RL LoRA + optimizer (§10.5); S2 rollout
                     engine keeps cuda:0. Both purposes share the same loop.
    """
    if purpose not in ("eval", "train"):
        raise ValueError(f"purpose must be eval|train, got {purpose!r}")
    from policies.loaders import build_s1_label_spaces, load_text_policy
    from policies.s2_adapter import S2ProtocolAdapter
    from policies.s2_vllm_engine import S2VLLMEngine, S2VLLMEngineConfig
    from rollout.dual_search_loop import DeterministicTruncator, DualSearchLoop, LoopConfig

    env_cfg = cfg["environment"]
    notes: list[str] = []

    # ---- label spaces (verifies A/B single tokens against the S1 tokenizer) --
    t_cal = 1.0
    calib_path = cfg["models"]["s1"].get("calibration_path")
    if calib_path and Path(calib_path).is_file():
        from policies.s1_searchjev import load_calibration_t_cal
        t_cal = load_calibration_t_cal(calib_path)
        notes.append(f"S1 t_cal={t_cal} (SearchJev noul temperature)")
    label_spaces = build_s1_label_spaces(cfg["models"]["s1"]["tokenizer_path"], t_cal=t_cal)

    # ---- S1 worker: eval=argmax inference; train&train_s1=fresh RL LoRA ----
    # arm-driven: A2 (s2_only) keeps S1 FROZEN even in train purpose (§9.2)
    rt_cfg = cfg.get("runtime", {})
    _dev_s1 = rt_cfg.get("devices", {}).get("s1", "cuda:1")  # r22: device leaves hardcode
    if purpose == "train" and bool(cfg["training"].get("train_s1")):
        from policies.s1_worker import S1PolicyWorker

        s1_model, s1_tok, s1_rep = load_text_policy(
            cfg["models"]["s1"]["init_path"], role="s1", purpose="training",
            attach_fresh_lora=True, lora_cfg=cfg["models"]["s1"])
        s1_model.to(_dev_s1)
        s1_model.eval()  # eval mode ≠ no autograd (§10.5)
        s1_worker = S1PolicyWorker(
            model_path=cfg["models"]["s1"]["init_path"], label_spaces=label_spaces,
            version="s1-0", seed=cfg["experiment"]["seed"],
            max_input_tokens=env_cfg["max_s1_input_tokens"],
            training_enabled=True, torch_model=s1_model, tokenizer=s1_tok)
        s1_worker.attach_optimizer(
            lr=float(cfg["models"]["s1"]["learning_rate"]),
            max_grad_norm=float(cfg["training"]["max_grad_norm"]))
        # r23: update chunk size leaves hardcode (see s1_worker compute_loss_and_backward)
        s1_worker.update_chunk_rows = int(rt_cfg.get("s1_update_chunk_rows", 4))
        notes.append(f"S1 TRAINABLE: {s1_rep.model_class} on {_dev_s1} (fresh RL LoRA + optimizer, chunk_rows={s1_worker.update_chunk_rows})")
    else:
        s1_model, s1_tok, s1_rep = load_text_policy(
            cfg["models"]["s1"]["init_path"], role="s1", purpose="inference")
        s1_model.to(_dev_s1)
        s1_model.eval()
        notes.append(f"S1 loaded: {s1_rep.model_class} on {_dev_s1}")
        s1_worker = S1WorkerReal(s1_model, s1_tok, label_spaces,
                                 seed=cfg["experiment"]["seed"],
                                 max_input_tokens=env_cfg["max_s1_input_tokens"])

    # ---- S2 engine ----------------------------------------------------------
    from transformers import AutoTokenizer
    s2_tok = AutoTokenizer.from_pretrained(cfg["models"]["s2"]["tokenizer_path"])
    # optional trained-adapter merge: arm eval passes models.s2.init_path =
    # the MERGED trained checkpoint dir (built by the eval entry) — keep this
    # symmetric with A0 (merged full weights, same engine path, clean compare).
    s2_cfg = S2VLLMEngineConfig(
        model_path=cfg["models"]["s2"]["init_path"],
        max_model_len=env_cfg["max_s2_context_tokens"],
        enable_thinking=bool(cfg["models"]["s2"].get("thinking", True)),
        # train purpose: the S2 replay model (9B bf16 ~18GB + LoRA optimizer +
        # activations) shares cuda:0 with this vLLM engine — 0.90 KV pool would
        # OOM both; 0.45 leaves ~44GB for the trainer.
        # r22: both the utilization and the device leave hardcode; the 1n8g
        # layout gives the engine an EXCLUSIVE card (util 0.90 via entry
        # override), structurally ending the r19/r20 engine-vs-trainer OOM era.
        # r22b: native vLLM DP — N engine cores each own one GPU (util applies
        # per core), internal least-loaded routing; adapter/loop unaware.
        gpu_memory_utilization=(
            float(rt_cfg.get("vllm_gpu_memory_utilization_train", 0.45))
            if purpose == "train"
            else float(rt_cfg.get("vllm_gpu_memory_utilization_eval", 0.90))),
        data_parallel_size=int(rt_cfg.get("vllm_data_parallel_size", 1)),
    )
    s2_engine = S2VLLMEngine(s2_cfg, tokenizer=s2_tok,
                             device=rt_cfg.get("devices", {}).get("vllm", "cuda:0"))

    if purpose == "train":
        # protocol v1 training sampling (§8.2): temp=1/top_p=1/top_k off/rp=1
        train_sampling = {"temperature": 1.0, "top_p": 1.0, "top_k": 0,
                          "repetition_penalty": 1.0}
        s2_adapter = S2ProtocolAdapter(engine=s2_engine, tokenizer=s2_tok,
                                       sampling=train_sampling,
                                       max_context_tokens=env_cfg["max_s2_context_tokens"])
        notes.append("S2 adapter: TRAINING sampling temp=1 (§8.2); thinking=%s" % s2_cfg.enable_thinking)
    else:
        eval_sampling = {"temperature": 0.0, "top_p": 1.0, "top_k": 0,
                         "repetition_penalty": 1.0}
        s2_adapter = S2ProtocolAdapter(engine=s2_engine, tokenizer=s2_tok,
                                       sampling=eval_sampling, eval_mode=True,
                                       max_context_tokens=env_cfg["max_s2_context_tokens"])
        notes.append("S2 adapter: eval_mode greedy (§16.1); thinking=%s" % s2_cfg.enable_thinking)

    # ---- retriever ----------------------------------------------------------
    retriever = build_retriever(env_cfg)
    retriever = CachedRetriever(retriever, f"{run_dir}/retrieval_cache")
    notes.append(f"retriever kind={env_cfg.get('retriever_kind')} corpus={env_cfg.get('corpus_id')}")

    # ---- loop ---------------------------------------------------------------
    loop_cfg = LoopConfig.from_cfg(env_cfg)
    truncator = DeterministicTruncator(max_chars=env_cfg["max_s1_input_tokens"] * 4)
    loop = DualSearchLoop(
        cfg=loop_cfg, s2_adapter=s2_adapter, s1_sampler=s1_worker,
        retriever=retriever, s1_tokenizer=s1_tok, s1_label_spaces=label_spaces,
        truncator=truncator, seed=cfg["experiment"]["seed"],
        s1_prompt_mode="searchjev",
    )
    notes.append("S1 prompts: SearchJev noul chat-template format")

    return RealRuntime(loop=loop, s1_worker=s1_worker, s2_adapter=s2_adapter,
                       retriever=retriever, tokenizer_s1=s1_tok,
                       label_spaces=label_spaces, notes=notes)
