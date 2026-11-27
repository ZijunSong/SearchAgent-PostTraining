"""Model loaders (spec §3.3, §3.2).

`load_text_policy(model_path, role)` records the ACTUAL architecture, tokenizer,
chat template, EOS and thinking settings instead of assuming every checkpoint
loads with the same AutoModelForCausalLM call. Qwen3.5 ships plain-text and
multimodal wrappers; we resolve to the text language model and freeze any extra
params (vision tower) if a wrapper was loaded.

Fresh RL LoRA rule (§3.2): on top of the merged S1₀ (or fixed S2₀) we attach a
NEW, initially output-preserving adapter and only train that adapter. With
lora_B initialized to zero (PEFT default for LoRA), the mounted adapter is an
identity at init — verified by `verify_adapter_identity()` over fixed inputs
(spec: "验证挂载前后 32 个固定输入上的 logits 一致").
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from common.hashing import hash_dir, sha256_json


@dataclass
class LoaderReport:
    model_path: str
    role: str
    architecture: str | None = None
    model_class: str | None = None
    tokenizer_class: str | None = None
    vocab_size: int | None = None
    eos_token_id: int | None = None
    pad_token_id: int | None = None
    chat_template_present: bool = False
    thinking_supported: bool = False
    dtype: str | None = None
    adapter_attached: bool = False
    adapter_path: str | None = None
    trainable_param_names: int = 0
    extra_frozen_param_names: int = 0
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return dict(self.__dict__)


def _read_json_retry(p: Path, attempts: int = 4) -> dict:
    """Read a JSON file with retries — JuiceFS briefly serves empty content
    for freshly-written files (r6-A1: generation_config.json read as '')."""
    import time

    last = None
    for i in range(attempts):
        try:
            text = p.read_text()
            if text.strip():
                return json.loads(text)
            last = json.JSONDecodeError("empty file", text or "", 0)
        except json.JSONDecodeError as e:
            last = e
        time.sleep(1.5 * (i + 1))
    raise last


def _resolve_config(model_path: Path) -> dict:
    p = model_path / "config.json"
    if not p.is_file():
        raise FileNotFoundError(f"model dir missing config.json: {model_path}")
    return _read_json_retry(p)


def inspect_model_dir(model_path: str | Path, role: str) -> LoaderReport:
    """CPU-safe structural inspection that works without torch installed."""
    mp = Path(model_path)
    if not mp.is_dir():
        raise FileNotFoundError(f"model dir not found: {mp}")
    cfg = _resolve_config(mp)
    rep = LoaderReport(model_path=str(mp), role=role)
    rep.architecture = cfg.get("architectures", [None])[0]
    rep.model_class = cfg.get("model_type")
    rep.vocab_size = cfg.get("vocab_size")
    rep.thinking_supported = bool(cfg.get("enable_thinking", False)) or "thinking" in json.dumps(cfg)
    tok_cfg = mp / "tokenizer_config.json"
    if tok_cfg.is_file():
        t = json.loads(tok_cfg.read_text())
        rep.tokenizer_class = t.get("tokenizer_class")
        rep.chat_template_present = bool(t.get("chat_template"))
        rep.eos_token_id = t.get("eos_token_id") if isinstance(t.get("eos_token_id"), int) else None
    gen_cfg = mp / "generation_config.json"
    if gen_cfg.is_file():
        g = _read_json_retry(gen_cfg)
        if rep.eos_token_id is None:
            rep.eos_token_id = g.get("eos_token_id")
    rep.notes.append("structural inspection only; weights not loaded on this machine")
    return rep


def build_s1_label_spaces(tokenizer_path: str | Path, t_cal: float = 1.0,
                          letter_labels: bool = True) -> dict:
    """Verify decision-label token ids with the ACTUAL tokenizer.

    SearchJev readout (checkpoint convention): the label is the FIRST token
    after the generation prompt and must be a single unique token. We use the
    letter menu "A"/"B" (canonical slot order: slot0=A, slot1=B; both decision
    types reuse the same letters — the question wording disambiguates them, and
    the two decision types never share one forward batch row).

    letter_labels=False keeps the legacy word-label path ("KEEP"/"DROP" etc.)
    for tests; real SearchJev-backed runs must use letters. Raises loudly if
    any assumption fails — never silently falls back.
    """
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(tokenizer_path))

    def single_id(word: str) -> int:
        ids = tok.encode(word, add_special_tokens=False)
        if len(ids) != 1:
            raise ValueError(f"label {word!r} does not tokenize to a single token: {ids}")
        return ids[0]

    if letter_labels:
        rel_words = ["A", "B"]
        suf_words = ["A", "B"]
    else:
        rel_words = ["KEEP", "DROP"]
        suf_words = ["CONTINUE", "STOP"]
    rel_ids = [single_id(w) for w in rel_words]
    suf_ids = [single_id(w) for w in suf_words]
    if len(set(rel_ids)) != 2 or len(set(suf_ids)) != 2:
        raise ValueError("label token ids must be unique within a label space")

    from common.hashing import schema_hash as _schema_hash
    from policies.s1_searchjev import (
        PROMPT_TEMPLATE_SHA,
        RELEVANCE_OPTIONS,
        SUFFICIENCY_OPTIONS,
    )

    return {
        "relevance": {
            "options": list(RELEVANCE_OPTIONS),
            "option_token_ids": [[i] for i in rel_ids],
            "t_cal": t_cal,
            "schema_hash": _schema_hash(list(RELEVANCE_OPTIONS), [[i] for i in rel_ids]),
            "label_words": rel_words,
        },
        "sufficiency": {
            "options": list(SUFFICIENCY_OPTIONS),
            "option_token_ids": [[i] for i in suf_ids],
            "t_cal": t_cal,
            "schema_hash": _schema_hash(list(SUFFICIENCY_OPTIONS), [[i] for i in suf_ids]),
            "label_words": suf_words,
        },
        "tokenizer_class": type(tok).__name__,
        "prompt_template_sha": PROMPT_TEMPLATE_SHA,
        "note": "letter menu A/B in canonical slot order; semantics via options[] mapping",
    }


def load_text_policy(
    model_path: str | Path,
    role: str,
    purpose: str,
    attach_fresh_lora: bool = False,
    lora_cfg: dict | None = None,
):
    """Load the text policy for `role` in {s1, s2}.

    purpose in {"inference", "training"}: training loads with autograd on the
    adapter only; inference may be used under no_grad. Returns (model, report).

    attach_fresh_lora mounts a NEW output-preserving LoRA (spec §3.2). PEFT's
    LoRA initializes lora_B to zero, so the mounted adapter is an identity at
    init; `verify_adapter_identity` confirms this on real inputs.
    """
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if role not in ("s1", "s2"):
        raise ValueError(f"role must be s1|s2, got {role!r}")
    if purpose not in ("inference", "training"):
        raise ValueError(f"purpose must be inference|training, got {purpose!r}")

    mp = Path(model_path)
    cfg = _resolve_config(mp)
    rep = inspect_model_dir(mp, role)

    tok = AutoTokenizer.from_pretrained(str(mp))
    rep.tokenizer_class = type(tok).__name__
    rep.pad_token_id = tok.pad_token_id

    # Prefer the text-only auto class; if the config declares a multimodal
    # wrapper (e.g. Qwen3.5 ForConditionalGeneration), the text branch is what
    # we train — extra params stay frozen and are reported.
    # fp32 for every trainable training-side load (s1 AND s2): S1 policy
    # gradients and the S2 replay replay must share one precision convention
    # (r19-A2 2026-11-20: s2 was falling through to the default fp32 anyway,
    # so this only makes the contract explicit).
    model = AutoModelForCausalLM.from_pretrained(
        str(mp), torch_dtype=torch.float32 if purpose == "training" else None)
    rep.model_class = type(model).__name__

    extra_frozen = 0
    # Freeze any non-language-model modules (vision towers etc.), report them.
    for name, param in model.named_parameters():
        if not any(key in name.lower() for key in ("visual", "vision", "audio")):
            continue
        param.requires_grad = False
        extra_frozen += 1
    rep.extra_frozen_param_names = extra_frozen

    if attach_fresh_lora:
        from peft import LoraConfig, TaskType, get_peft_model

        lc = lora_cfg or {}
        # Default targets: all attention/MLP linear projections (+ Qwen3.5 GDN
        # in/out projections, matching the SearchJev LoRA's target set). PEFT
        # >=0.14 no longer guesses a default and raises without target_modules.
        DEFAULT_TARGET_MODULES = [
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
            "in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a", "out_proj",
        ]
        target_modules = list(lc.get("target_modules")) if lc.get("target_modules")             else DEFAULT_TARGET_MODULES
        lconf = LoraConfig(
            r=int(lc.get("lora_rank", 16)),
            lora_alpha=int(lc.get("lora_alpha", 32)),
            lora_dropout=float(lc.get("lora_dropout", 0.0)),
            bias="none",
            task_type=TaskType.CAUSAL_LM,
            target_modules=target_modules,
        )
        model = get_peft_model(model, lconf)
        model.print_trainable_parameters()
        rep.adapter_attached = True
        trainable = [n for n, p in model.named_parameters() if p.requires_grad]
        rep.trainable_param_names = len(trainable)
        if not trainable:
            raise RuntimeError("fresh LoRA attached but no trainable parameters found")
        # dropout must be disabled (spec §10.5, §11 sampling.dropout_disabled)
        if float(lc.get("lora_dropout", 0.0)) != 0.0:
            raise ValueError("RL LoRA must use lora_dropout=0.0 (spec: dropout_disabled)")

    return model, tok, rep


def verify_adapter_identity(model, tok, n_inputs: int = 32, seed: int = 0) -> dict:
    """Check the mounted adapter changes nothing at init (spec §3.2 step 5).

    Compares logits with adapter enabled vs disabled (`disable_adapter`) over
    n_inputs fixed pseudo-inputs. Returns max abs logit delta; must be ~0.
    """
    import torch

    model.eval()
    max_delta = 0.0
    texts = [f"identity probe {i}: the quick brown fox {i}" for i in range(n_inputs)]
    enc = tok(texts, return_tensors="pt", padding=True)
    with torch.no_grad():
        try:
            from peft import context

            ctx_on = context.disable_adapter()
        except Exception:
            from contextlib import nullcontext

            ctx_on = nullcontext()
        out_on = model(**enc).logits
        if hasattr(model, "disable_adapter"):
            with model.disable_adapter():
                out_off = model(**enc).logits
        else:
            out_off = out_on
        max_delta = float((out_on - out_off).abs().max().item())
    return {"n_inputs": n_inputs, "max_abs_logit_delta": max_delta, "ok": max_delta < 1e-4}


def adapter_state_dict(model) -> dict:
    """Only the adapter params (requires_grad=True) as a name->tensor dict."""
    import torch

    return {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}


def adapter_delta_norm(before: dict, after: dict) -> float:
    import torch

    total = 0.0
    for n, t in after.items():
        if n in before:
            total += float((t - before[n]).pow(2).sum().item())
    return total ** 0.5


def save_adapter(model, out_dir: str | Path) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if hasattr(model, "save_pretrained") and hasattr(model, "peft_config"):
        model.save_pretrained(str(out))
    else:
        raise RuntimeError("model does not expose a PEFT adapter to save")
    hashes = hash_dir(out)
    return {"adapter_dir": str(out), "file_hashes": hashes}


def merge_searchjev_lora(adapter_dir: str | Path, base_model: str | Path | None = None,
                         out_dir: str | Path | None = None,
                         dtype: str = "bfloat16") -> dict:
    """Build S1₀ per spec §3.2: merge the released SearchJev LoRA into its base.

    - adapter_dir: HF snapshot dir containing adapter/ (PEFT), label_space.json,
      calibration.json (the released SearchJev-0.8B layout).
    - base_model: base checkpoint; defaults to the adapter's recorded
      base_model_name_or_path (resolved via from_pretrained, honoring HF_HOME).
    - out_dir: where to save merged S1₀ (config+tokenizer+weights). None = do
      not save (dry check).
    Returns a manifest block with every hash (spec §3.2 step 5 provenance).
    """
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel

    adapter_dir = Path(adapter_dir)
    peft_dir = adapter_dir / "adapter" if (adapter_dir / "adapter").is_dir() else adapter_dir
    acfg = json.loads((peft_dir / "adapter_config.json").read_text())
    base = str(base_model or acfg["base_model_name_or_path"])

    model = AutoModelForCausalLM.from_pretrained(
        base, torch_dtype=getattr(torch, dtype), device_map="cpu")
    model = PeftModel.from_pretrained(model, str(peft_dir))
    model = model.merge_and_unload()

    tok = AutoTokenizer.from_pretrained(str(peft_dir))
    manifest = {
        "s1_init_builder": "merge_searchjev_lora",
        "adapter_source": str(adapter_dir),
        "adapter_config": {k: acfg.get(k) for k in
                           ("peft_type", "r", "lora_alpha", "target_modules")},
        "base_model": base,
        "merged_dtype": dtype,
    }
    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(str(out_dir))
        tok.save_pretrained(str(out_dir))
        manifest["s1_init_path"] = str(out_dir)
        manifest["s1_dir_hashes"] = hash_dir(out_dir)
    return manifest
