"""S1 trained-adapter merge (A3/A1-eval). S1 tree is TEXT-ONLY on both sides
(AutoModelForCausalLM at train; s1_0_merged base is Qwen3_5ForCausalLM), so a
standard PEFT merge works — no cross-tree remap needed (unlike S2).
Post-merge: restore base config files (transformers save rewrites them).
"""
import json
import os
import shutil
import sys

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

BASE = os.environ["MERGE_BASE"]
ADAPTER = os.environ["MERGE_ADAPTER"]
OUT = os.environ["MERGE_OUT"]

model = AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=torch.bfloat16)
model = PeftModel.from_pretrained(model, ADAPTER)
model = model.merge_and_unload()
tok = AutoTokenizer.from_pretrained(BASE)
model.save_pretrained(OUT)
tok.save_pretrained(OUT)
for f in ("config.json", "generation_config.json", "chat_template.jinja"):
    if os.path.exists(os.path.join(BASE, f)):
        shutil.copy(os.path.join(BASE, f), os.path.join(OUT, f))
print(f"DONE s1 merge -> {OUT}")
print("config model_type:", json.load(open(os.path.join(OUT, "config.json"))).get("model_type"))
