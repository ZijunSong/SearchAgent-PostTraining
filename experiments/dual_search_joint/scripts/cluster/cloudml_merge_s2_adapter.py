"""CloudML-side manual BA merge (training tree -> multimodal tree key remap).

Why manual: the adapter was trained on AutoModelForCausalLM (text-only tree,
model.layers.*), eval must load the FULL multimodal checkpoint
(Qwen3_5ForConditionalGeneration, model.language_model.layers.*) or vLLM finds
~500 visual.* weights uninitialized. PEFT cannot reconcile the two trees, so we
apply W += (B @ A) * (alpha/r) directly with explicit key remapping.

Validated on dev machine: 248/248 adapter modules map to base keys; shapes
match; scale = lora_alpha/lora_rank = 32/16 = 2.0 (base.yaml).
"""
import json
import os
import re
import shutil
import sys

import torch
from safetensors.torch import load_file, save_file
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForConditionalGeneration

BASE = os.environ.get("MERGE_BASE", "/mnt/songzijun/models/Qwen3.5-9B")
ADAPTER = os.environ["MERGE_ADAPTER"]
OUT = os.environ["MERGE_OUT"]
ALPHA_OVER_R = float(os.environ.get("MERGE_SCALE", "2.0"))  # lora_alpha/lora_rank

# merge 产物必须与训练 adapter 的 LoRA 目标一致；只动 text 分支
model = Qwen3_5ForConditionalGeneration.from_pretrained(BASE, torch_dtype=torch.bfloat16)
sd = load_file(os.path.join(ADAPTER, "adapter_model.safetensors"))

lora_pairs = {}
for k, v in sd.items():
    m = re.match(r"base_model\.model\.(model\..+)\.lora_([AB])\.weight", k)
    if m:
        lora_pairs.setdefault(m.group(1), {})["A" if m.group(2) == "A" else "B"] = v

print(f"adapter modules: {len(lora_pairs)}")
dm = model.state_dict()
applied, miss = 0, []
for base_key, pair in lora_pairs.items():
    A, B = pair.get("A"), pair.get("B")
    if A is None or B is None:
        miss.append(("half_pair", base_key))
        continue
    target_key = base_key.replace("model.", "model.language_model.", 1) + ".weight"
    if target_key not in dm:
        alt = base_key + ".weight"
        if alt in dm:
            target_key = alt
        else:
            miss.append(("no_key", base_key))
            continue
    W = dm[target_key].to(torch.float32)
    delta = (B.to(torch.float32) @ A.to(torch.float32)) * ALPHA_OVER_R
    if W.shape != delta.shape:
        miss.append(("shape", base_key))
        continue
    dm[target_key] = (W + delta).to(torch.bfloat16)
    applied += 1

if applied != len(lora_pairs):
    print(f"FATAL: applied {applied}/{len(lora_pairs)}; miss={miss[:10]}")
    sys.exit(1)

model.load_state_dict(dm, strict=True)
model.save_pretrained(OUT)
from transformers import AutoTokenizer
AutoTokenizer.from_pretrained(BASE).save_pretrained(OUT)
# 底座 config+processor 五件还原（transformers save 会重写 config）
for f in ("config.json", "generation_config.json", "preprocessor_config.json",
          "video_preprocessor_config.json", "chat_template.jinja"):
    if os.path.exists(os.path.join(BASE, f)):
        shutil.copy(os.path.join(BASE, f), os.path.join(OUT, f))
print(f"DONE applied={applied}/{len(lora_pairs)} -> {OUT}")
print("config model_type:", json.load(open(os.path.join(OUT, "config.json"))).get("model_type"))
