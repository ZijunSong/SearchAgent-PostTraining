#!/usr/bin/env bash
# cloudml_entry_A_sft_diag.sh —— SFT 输出协议崩坏诊断（05 §6 主表评测发现问题后的根因定位）。
# 单卡 TP=1 serve export_sft + 5 题 dev_quality + dump 原始输出文本（trace/episodes 都不落文本）。
set -euo pipefail

CODE_ROOT="/mnt/songzijun/SearchAgent-PostTraining/search_agent_latency"
OUT_ROOT="/mnt/songzijun/outputs/searchagent-latency-A-sft-diag"
LOGS="${OUT_ROOT}/logs"
mkdir -p "${LOGS}"
log() { echo "[sft-diag $(date '+%H:%M:%S')] $*"; }
export PYTHONPATH="${CODE_ROOT}/src:${PYTHONPATH:-}"

NODE_RANK="${CLUSTER_CLOUDML_ROLE_INDEX:-0}"
[ "${NODE_RANK}" != "0" ] && { sleep infinity; }

TEACH_PY="$(command -v python3)"

# GPU 保活
KA="${OUT_ROOT}/.stamps/ka"
mkdir -p "$(dirname "${KA}")"; rm -f "${KA}"
( while [ ! -f "${KA}" ]; do python3 -c "import torch; a=torch.randn(256,256,device='cuda:0'); (a@a).sum().item()" >/dev/null 2>&1 || true; sleep 10; done ) &
KAPID=$!

# vLLM venv（缓存命中）
EVAL_VENV="/tmp/sal-eval-vllm-env"
CACHE="${OUT_ROOT}/../searchagent-latency-A-eval/.cache/vllm-env-torch2.13.0_vllm0.32.0"
if [ ! -x "${EVAL_VENV}/bin/python" ] && [ -x "${CACHE}/bin/python" ]; then
  log "cache HIT"; cp -a "${CACHE}" "${EVAL_VENV}" 2>/dev/null || cp -aL "${CACHE}" "${EVAL_VENV}"
fi
[ -x "${EVAL_VENV}/bin/python" ] || python3 -m venv "${EVAL_VENV}"
"${EVAL_VENV}/bin/pip" install --no-cache-dir -q --index-url "https://pkgs.d.xiaomi.net/artifactory/api/pypi/pypi-virtual/simple" \
  "torch==2.13.0" "vllm==0.32.0" "transformers==5.16.1" > "${LOGS}/install.log" 2>&1 || true
"${EVAL_VENV}/bin/python" -c "import vllm; print('EVAL_VLLM_OK', vllm.__version__)"

# retrieval server（BM25 纯 CPU，TEACH_PY 即可——需 transformers）
"${TEACH_PY}" -m pip install --no-cache-dir -q --index-url "https://pkgs.d.xiaomi.net/artifactory/api/pypi/pypi-virtual/simple" \
  pyyaml pyarrow numpy httpx fastapi uvicorn bm25s transformers tokenizers safetensors huggingface_hub >/dev/null 2>&1 || true
"${TEACH_PY}" - <<PY &
import uvicorn
from search_agent_latency.retrieval.server import create_app
from search_agent_latency.config import load_common
cfg = load_common()
app = create_app("${CODE_ROOT}/artifacts/data/corpus/index",
                 "${CODE_ROOT}/artifacts/data/corpus/public_corpus", cfg)
uvicorn.run(app, host="0.0.0.0", port=8790, log_level="warning")
PY
RPID=$!
for i in $(seq 1 150); do curl -sf http://127.0.0.1:8790/healthz >/dev/null && break; sleep 2; done
log "retrieval up"

# vLLM serve export_sft（TP=1 单卡）。
# r4=dn1bv 死因：FlashInfer 采样器 JIT 编译需 ninja（单卡环境无 nvcc/ninja）→ FileNotFoundError。
# 禁用 flashinfer 采样器（走 torch 原生 top-k/top-p，诊断口径无损）+ GDN prefill 走 triton 免 JIT。
# r2/r6 教训：单卡 Mamba cache blocks（~324-357）撑不起 max_num_seqs 默认 1024，必须显式 32。
VLLM_USE_FLASHINFER_SAMPLER=0 \
"${EVAL_VENV}/bin/python" -m vllm.entrypoints.openai.api_server \
  --model /mnt/songzijun/outputs/searchagent-latency-A-seed1/export_sft --served-model-name model \
  --tensor-parallel-size 1 --port 8000 --max-model-len 16384 --gpu-memory-utilization 0.90 \
  --max-num-seqs 32 --safetensors-load-strategy=prefetch --gdn-prefill-backend triton \
  > "${LOGS}/vllm.log" 2>&1 &
VPID=$!
for i in $(seq 1 450); do curl -sf http://127.0.0.1:8000/health >/dev/null && break; sleep 2; done
curl -sf http://127.0.0.1:8000/health >/dev/null || { echo "FATAL: vllm not up" >&2; tail -20 "${LOGS}/vllm.log"; exit 1; }
log "vLLM up (TP=1)"

# 诊断脚本：5 题原始输出 dump（三种口径：纯文本协议+tools+tool_choice 组合对照）
"${TEACH_PY}" - <<'PY' 2>&1 | tee "${LOGS}/diag_report.txt"
import json, httpx
from search_agent_latency.evaluation.eval_driver import load_split_queries
qs = load_split_queries("dev_quality")[:5]
url = "http://127.0.0.1:8000/v1/chat/completions"

def call(payload):
    r = httpx.post(url, json=payload, timeout=300.0)
    if r.status_code != 200:
        return f"HTTP {r.status_code}: {r.text[:300]}"
    m = r.json()["choices"][0]["message"]
    return json.dumps({"content": m.get("content"), "tool_calls": m.get("tool_calls"),
                       "reasoning": (m.get("reasoning_content") or "")[:200]}, ensure_ascii=False)

import sys
sys.path.insert(0, "/mnt/songzijun/SearchAgent-PostTraining/search_agent_latency/src")
from search_agent_latency.protocols.tools import system_prompt_for

print("=" * 30, "口径A：评测 runner 原样（system+user，无 tools）", "=" * 10)
for q in qs[:3]:
    msgs = [{"role": "system", "content": system_prompt_for(1)},
            {"role": "user", "content": q["question"]}]
    print("Q:", q["question"][:60])
    print("OUT:", call({"model": "model", "messages": msgs, "temperature": 0.0,
                        "max_tokens": 512, "seed": 0,
                        "chat_template_kwargs": {"enable_thinking": False}})[:900])
    print("-" * 60)

print("=" * 30, "口径B：runner 第二轮形态（system+user+assistant+tool 观察后）", "=" * 10)
q = qs[0]
msgs = [{"role": "system", "content": system_prompt_for(1)},
        {"role": "user", "content": q["question"]},
        {"role": "assistant", "content": '<tool_call>\n{"name": "search", "arguments": {"query": "test"}}\n</tool_call>'},
        {"role": "user", "content": '[search] doc d_1 | Title: t\n[0] sentence text here'}]
print("OUT:", call({"model": "model", "messages": msgs, "temperature": 0.0,
                    "max_tokens": 512, "seed": 0,
                    "chat_template_kwargs": {"enable_thinking": False}})[:900])
PY

touch "${KA}"; kill ${KAPID} ${VPID} ${RPID} 2>/dev/null || true
log "DIAG_DONE（报告：${LOGS}/diag_report.txt）"
