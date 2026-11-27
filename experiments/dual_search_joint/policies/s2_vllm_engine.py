"""Real S2 engine: vLLM-backed generation for one fixed checkpoint (spec §8.2).

- One TP=1 engine on one GPU (Qwen3.5-9B bf16 ≈ 18 GB weights; A0 eval only
  needs decode, not training).
- Sampling for eval_mode is greedy (temperature=0) per §16.1; rollout mode
  passes protocol temp=1 (§8.2) — the sampling dict comes from the adapter.
- `logprobs=1` returns the logprob of each SAMPLED token: recorded verbatim as
  behavior old_logprobs (§7.2/§8.2: never overwrite with recomputed values).
- `include_stop_str_in_output=True` keeps the closing tag in `text` so
  parse_tagged sees `<query>...</query>` exactly like the stub engine.
- The chat template wrapper (enable_thinking=False + add_generation_prompt)
  lives here: the adapter renders protocol prompts as plain text and this
  engine wraps them into the Qwen3.5 chat format before generation. The raw
  prompt_text is ALSO encoded without the template and stored in the event —
  the recorded prompt_ids are the raw protocol ids (call-level replay of the
  protocol prompt); the template wrap is a fixed, versioned runtime detail
  recorded in engine_config.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class S2VLLMEngineConfig:
    model_path: str
    max_model_len: int = 16384
    gpu_memory_utilization: float = 0.90
    dtype: str = "bfloat16"
    enable_thinking: bool = False
    max_concurrency: int = 16
    # r22b (GPU 利用率实践): native vLLM data parallelism — ONE AsyncLLMEngine
    # hosting N engine cores (cuda:0..N-1), internal least-loaded request
    # routing (v1 engine/core_client.get_core_engine_for_request). The
    # adapter/loop hold a single engine reference and are fully unaware.
    # TP stays 1 so there is no all-reduce (disable_custom_all_reduce's gm402
    # TP>1 deadlock patch stays moot).
    data_parallel_size: int = 1
    engine_kwargs: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {**{k: v for k, v in self.__dict__.items() if k != "engine_kwargs"},
                "engine_kwargs": self.engine_kwargs}


class S2VLLMEngine:
    """Async engine. `PREFER_ASYNC` makes S2ProtocolAdapter await agenerate."""

    PREFER_ASYNC = True

    def __init__(self, cfg: S2VLLMEngineConfig, tokenizer: Any, engine: Any = None,
                 device: str = "cuda:0"):
        self.cfg = cfg
        self.tok = tokenizer
        self._engine = engine  # injectable for tests; lazily built otherwise
        # r22 Stage 3: the engine's GPU leaves hardcode (was always cuda:0 via
        # default device placement). vLLM pins to the CURRENT cuda device at
        # build time, so setting it here is the supported selection mechanism.
        self._device = str(device)
        self._req_counter = 0

    def _build(self):
        if self._engine is not None:
            return
        import torch
        from vllm import AsyncLLMEngine
        from vllm.engine.arg_utils import AsyncEngineArgs

        dp = int(self.cfg.data_parallel_size)
        if dp > 1:
            # DP mode: vLLM owns cuda:0..dp-1 placement itself (one engine
            # core per GPU, spawned procs) — no explicit set_device here.
            if dp > torch.cuda.device_count():
                raise RuntimeError(
                    f"data_parallel_size={dp} exceeds visible cuda devices "
                    f"({torch.cuda.device_count()})")
        else:
            _idx = int(self._device.split(":")[-1]) if ":" in self._device else 0
            if _idx >= torch.cuda.device_count():
                raise RuntimeError(
                    f"S2VLLMEngine device {self._device} out of range "
                    f"(visible cuda devices: {torch.cuda.device_count()})")
            torch.cuda.set_device(_idx)  # loud, explicit placement (r22: was implicit)
        args = AsyncEngineArgs(
            model=self.cfg.model_path,
            max_model_len=self.cfg.max_model_len,
            gpu_memory_utilization=self.cfg.gpu_memory_utilization,
            dtype=self.cfg.dtype,
            tensor_parallel_size=1,
            data_parallel_size=dp,
            disable_custom_all_reduce=True,  # gm402 TP>1 deadlock patch (TRIM lesson)
            # gm402 池 flashinfer gdn_prefill_sm90 内核坏（device major 乱码 32764-32767，
            # r10 CUDA-graph fatal / r11 卸载后 ModuleNotFoundError fatal）——官方开关：
            # additional_config["gdn_prefill_backend"]="triton" 强制 Triton/FLA 实现
            #（vllm 0.19 gdn_linear_attn.py ChunkGatedDeltaRule.__init__）。
            additional_config={"gdn_prefill_backend": "triton"},
            **self.cfg.engine_kwargs,
        )
        self._engine = AsyncLLMEngine.from_engine_args(args)

    def _wrap_prompt(self, prompt_text: str) -> str:
        return self.tok.apply_chat_template(
            [{"role": "user", "content": prompt_text}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=self.cfg.enable_thinking,
        )

    async def agenerate(self, prompt_text: str, max_new_tokens: int,
                        sampling: dict, stop: list[str] | None = None) -> dict:
        self._build()
        from vllm import SamplingParams
        from vllm.inputs import TextPrompt

        wrapped = self._wrap_prompt(prompt_text)
        sp = SamplingParams(
            temperature=float(sampling.get("temperature", 1.0)),
            top_p=float(sampling.get("top_p", 1.0)),
            top_k=int(sampling.get("top_k", 0)) or -1,
            repetition_penalty=float(sampling.get("repetition_penalty", 1.0)),
            max_tokens=int(max_new_tokens),
            stop=list(stop) if stop else None,
            include_stop_str_in_output=True,
            logprobs=1,
        )
        # vLLM 0.19 AsyncLLM.generate(prompt, sampling_params, request_id):
        # - is an ASYNC GENERATOR (awaiting it raises TypeError) — consume with
        #   `async for` and keep the final RequestOutput;
        # - requires an explicit unique request_id per call.
        request_id = f"dual-s2-{self._req_counter}"
        self._req_counter += 1
        final = None
        async for out in self._engine.generate(TextPrompt(prompt=wrapped), sp,
                                               request_id):
            final = out
        if final is None:
            raise RuntimeError("vLLM async generate returned no outputs")
        out0 = final.outputs[0]
        resp_ids = list(out0.token_ids)
        old_logprobs: list[float] = []
        lp = out0.logprobs or []
        for i, tid in enumerate(resp_ids):
            if i < len(lp) and tid in lp[i]:
                old_logprobs.append(float(lp[i][tid].logprob))
            else:
                # missing logprob entry must be loud in the audit, not silently 0
                old_logprobs.append(float("nan"))
        return {
            "text": out0.text,
            "prompt_ids": list(self.tok.encode(prompt_text)),  # raw protocol ids (see module doc)
            "response_ids": resp_ids,
            "old_logprobs": old_logprobs,
            "finish_reason": str(out0.finish_reason),
            "engine": "vllm",
        }

    def engine_config_block(self) -> dict:
        """Provenance for every event's sampling_config_hash cross-check."""
        return {
            "class": "S2VLLMEngine",
            "config": self.cfg.to_dict(),
            "prompt_wrap": "qwen35_chat_template(add_generation_prompt=True, enable_thinking=%s)" % self.cfg.enable_thinking,
            "recorded_prompt_ids": "raw protocol prompt (template NOT included)",
        }
