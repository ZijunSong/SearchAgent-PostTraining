#!/usr/bin/env bash
# cloudml_entry_B_eval.sh —— A 实验 eval 驱动 entry（05 §6 主表）：
#   3 模型（base/sft/rl）× 4 split（dev_quality/dev_latency/hotpot_eval/musique_eval）。
# 单节点多卡：vLLM serve 1 个模型（TP=4）+ retrieval server + eval_driver 循环。
# 模型切换 = 重启 vLLM serve（--served-model-name 恒 model，client 无感）。
# SAL_EVAL_MODELS / SAL_EVAL_SPLITS 可缩范围（默认全量）。
set -euo pipefail

CODE_ROOT="/mnt/songzijun/SearchAgent-PostTraining/search_agent_latency"
OUT_ROOT="/mnt/songzijun/outputs/searchagent-latency-B-eval"
LOGS="${OUT_ROOT}/logs"
mkdir -p "${LOGS}"
log() { echo "[cloudml-B-eval $(date '+%H:%M:%S')] $*"; }

NODE_RANK="${CLUSTER_CLOUDML_ROLE_INDEX:-${NODE_RANK:-0}}"
if [ "${NODE_RANK}" != "0" ]; then
  log "node${NODE_RANK}: eval driver runs on node0 only; idle exit"
  sleep infinity
fi

# ---- 依赖 ----
export PYTHONPATH="${CODE_ROOT}/src:${PYTHONPATH:-}"
TEACH_PY="$(command -v python3)"
# retrieval server import 链需要 transformers/tokenizer 族（pfeol/wxlqw 20 retry 全灭同因：
# retrieval/server.py -> corpus/index -> transformers tokenizer）。eval_driver 走 OpenAI HTTP
# 不需要 torch/vllm（模型侧由 vLLM serve 承担），这里只补 import 链轻依赖。
"${TEACH_PY}" -m pip install --no-cache-dir -q --index-url "https://pkgs.d.xiaomi.net/artifactory/api/pypi/pypi-virtual/simple" \
  pyyaml pyarrow numpy httpx fastapi uvicorn bm25s transformers tokenizers safetensors \
  "huggingface_hub" 2>&1 | tail -1 || true
"${TEACH_PY}" - <<'PY' || { echo "FATAL: retrieval import 链不完整" >&2; exit 1; }
import importlib
for m in ("transformers", "tokenizers", "safetensors", "bm25s", "pyarrow", "yaml", "httpx", "fastapi", "uvicorn"):
    importlib.import_module(m)
print("EVAL_IMPORTS_OK", flush=True)
PY

# vLLM serve 依赖（hesis 10 retry 实锤：eval entry 从不装 vllm，api_server 裸跑必缺）。
# 训练 entry 的四件套版本（torch 2.10.0 / vllm 0.19.1 / tf 5.17.0）——Qwen3.8 arch 由 0.19.1 支持。
log "install vllm serve stack (four-pack)"
"${TEACH_PY}" -m pip install --no-cache-dir --index-url "https://pkgs.d.xiaomi.net/artifactory/api/pypi/pypi-virtual/simple" \
  "torch==2.10.0" "transformers==5.17.0" "vllm==0.19.1" accelerate 2>&1 | tail -2
"${TEACH_PY}" - <<'PY' || { echo "FATAL: vllm serve 栈不完整" >&2; exit 1; }
import importlib
import torch, vllm, transformers
print("VLLM_SERVE_OK", {"torch": torch.__version__, "vllm": vllm.__version__,
                        "transformers": transformers.__version__,
                        "gpu_count": torch.cuda.device_count()}, flush=True)
PY

# ---- GPU 保活（90min 低利用率终止对策；评测循环启动后自停）----
KEEPALIVE_MARKER="${OUT_ROOT}/.stamps/gpu_keepalive.stop"
mkdir -p "$(dirname "${KEEPALIVE_MARKER}")"
rm -f "${KEEPALIVE_MARKER}"
(
  while [ ! -f "${KEEPALIVE_MARKER}" ]; do
    python3 - <<'PY' >/dev/null 2>&1 || true
import torch
for i in range(torch.cuda.device_count()):
    a = torch.randn(512, 512, device=f"cuda:{i}")
    (a @ a).sum().item()
PY
    sleep 30
  done
) &
KEEPALIVE_PID=$!
log "GPU keepalive started (pid=${KEEPALIVE_PID})"

# ---- retrieval server（全 eval 共享）----
RET_PORT=8790
SAL_RETRIEVAL_URL="http://127.0.0.1:${RET_PORT}"
log "start retrieval server ${SAL_RETRIEVAL_URL}"
"${TEACH_PY}" - <<PY &
import uvicorn
from search_agent_latency.retrieval.server import create_app
from search_agent_latency.config import load_common
cfg = load_common()
app = create_app("${CODE_ROOT}/artifacts/data/corpus/index",
                 "${CODE_ROOT}/artifacts/data/corpus/public_corpus", cfg)
uvicorn.run(app, host="0.0.0.0", port=${RET_PORT}, log_level="info", access_log=False)
PY
RET_PID=$!
for i in $(seq 1 150); do
  curl -sf "${SAL_RETRIEVAL_URL}/healthz" >/dev/null && break; sleep 2
done
curl -sf "${SAL_RETRIEVAL_URL}/healthz" >/dev/null || { echo "FATAL: retrieval server not up" >&2; exit 1; }
log "retrieval up"

# ---- 模型清单 ----
declare -A MODELS=(
  [base]="/mnt/songzijun/models/Qwen3.8-27B"
  [sft]="/mnt/songzijun/outputs/searchagent-latency-B-seed1/export_sft"
  [rl]="/mnt/songzijun/outputs/searchagent-latency-B-seed1/export_rl_r7"
)
MODELS_TO_RUN="${SAL_EVAL_MODELS:-base sft rl}"
SPLITS_TO_RUN="${SAL_EVAL_SPLITS:-dev_quality dev_latency hotpot_eval musique_eval}"

# 诊断（11-07）：dump 模型输出原文（sft 的 no_calls 之谜）
export SAL_EVAL_DUMP_TEXT=1
EVAL_PY="${TEACH_PY}"
VLLM_PORT=8000
FAILURES=0

for stage in ${MODELS_TO_RUN}; do
  mp="${MODELS[${stage}]}"
  # rl 导出可能仍在跑（export 任务串行依赖）：等它出产物（最多 120min），避免整个 eval FATAL
  if [ ! -f "${mp}/model.safetensors.index.json" ]; then
    log "${stage} model 尚未就绪 (${mp}) -> 等待导出完成（最多 120min）"
    up=0
    for i in $(seq 1 360); do
      [ -f "${mp}/model.safetensors.index.json" ] && [ -f "${mp}/config.json" ] && { up=1; break; }
      sleep 20
    done
    [ "${up}" = "1" ] || { log "FATAL: ${stage} model 等待超时: ${mp}"; exit 1; }
    log "${stage} model 就绪"
  fi
  [ -f "${mp}/config.json" ] || { log "FATAL: ${stage} model missing: ${mp}"; exit 1; }

  log "=== start vLLM serve ${stage} (${mp}) TP=4 port=${VLLM_PORT} ==="
  # 不加 --enable-auto-tool-choice/--tool-call-parser：driver 只发 tools 字段
  # （触发 chat template 工具段）不发 tool_choice，vLLM 不会走 auto 校验（无 400）。
  # 11-07 r18 实锤：开 parser 后 qwen3coder_tool_parser 间歇 ValueError(substring not
  # found) 把 <tool_call> 解析成结构化 tool_calls → content 空 → runner 的 qwen3_coder
  # 文本协议 no_calls → protocol_error 洪水（sft 910/rl 817）。文本协议在 content 里
  # 看完整 XML，runner 侧自行解析——与训练 rollout 读取路径一致。
  "${TEACH_PY}" -m vllm.entrypoints.openai.api_server \
    --model "${mp}" --served-model-name model \
    --tensor-parallel-size 4 --port "${VLLM_PORT}" \
    --max-model-len 16384 --gpu-memory-utilization 0.90 \
    --no-enable-log-requests \
    > "${LOGS}/vllm_${stage}.log" 2>&1 &
  VLLM_PID=$!
  up=0
  # 1800s：JuiceFS 冷缓存下 18 shard × ~70s ≈ 20min（11-07 r22 at10 实锤 600s 不够）
  for i in $(seq 1 900); do
    curl -sf "http://127.0.0.1:${VLLM_PORT}/health" >/dev/null && { up=1; break; }
    sleep 2
  done
  [ "${up}" = "1" ] || { log "FATAL: vLLM ${stage} not up (1800s)"; tail -20 "${LOGS}/vllm_${stage}.log"; exit 1; }
  log "vLLM ${stage} up (pid=${VLLM_PID})"

  # 训练接管 GPU：停保活
  touch "${KEEPALIVE_MARKER}" 2>/dev/null || true

  for split in ${SPLITS_TO_RUN}; do
    OUT_DIR="${OUT_ROOT}/${stage}_${split}"
    # 断点续（11-06 r6 被平台低利用率终止教训）：summary.json status=OK 且 failed==0 才跳——
    # r8 教训：r6 死前 runner 对部分完成的 hotpot 也写了 status=OK summary（5087 failed 计入），
    # 只查 status 会让真没跑完的 split 被骗过
    if [ -f "${OUT_DIR}/summary.json" ] && \
       "${EVAL_PY}" -c "
import json,sys
s=json.load(open('${OUT_DIR}/summary.json'))
c=s.get('counts',{})
sys.exit(0 if s.get('status')=='OK' and c.get('failed',0)==0 and c.get('ok',0)>0 else 1)" 2>/dev/null; then
      log "skip ${stage} × ${split}（已完成: ${OUT_DIR}/summary.json）"
      continue
    fi
    log "--- eval ${stage} × ${split} -> ${OUT_DIR} ---"
    # quality 面板并发 64（GPU 利用率）；dev_latency 是**精确计时面板**（P50/P90/P95 主表），
    # 并发 64 会让 episode 互相排队毁掉计时（11-05 r12 实锤 254/256 timeout）——按预登记
    # load8 口径用并发 8
    concurrency="--concurrency 64"
    [ "${split}" = "dev_latency" ] && concurrency="--concurrency 8"
    if "${EVAL_PY}" -m search_agent_latency.evaluation.eval_driver \
        --model-base-url "http://127.0.0.1:${VLLM_PORT}/v1" \
        --retrieval-url "${SAL_RETRIEVAL_URL}" \
        --experiment "${EXPERIMENT}" \
        --split "${split}" --stage "${stage}" --model-path "${mp}" \
        --out "${OUT_DIR}" ${concurrency} \
        > "${LOGS}/eval_${stage}_${split}.log" 2>&1; then
      log "eval ${stage} × ${split} done: $(tail -1 "${LOGS}/eval_${stage}_${split}.log")"
    else
      log "WARN: eval ${stage} × ${split} FAILED (rc=$?)"; FAILURES=$((FAILURES+1))
      tail -5 "${LOGS}/eval_${stage}_${split}.log"
    fi
  done

  log "stop vLLM ${stage} (pid=${VLLM_PID})"
  kill "${VLLM_PID}" 2>/dev/null || true
  sleep 15
  # 恢复保活（下一个模型起 serve 前有安装/拉起间隙）
  rm -f "${KEEPALIVE_MARKER}"
done

touch "${KEEPALIVE_MARKER}"
kill "${KEEPALIVE_PID}" 2>/dev/null || true
kill "${RET_PID}" 2>/dev/null || true

if [ "${FAILURES}" != "0" ]; then
  echo "FATAL: ${FAILURES} eval combos failed" >&2
  exit 1
fi
log "EVAL_ALL_DONE"
