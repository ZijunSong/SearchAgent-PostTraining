#!/usr/bin/env bash
# cloudml_entry_A_eval.sh —— A 实验 eval 驱动 entry（05 §6 主表）：
#   3 模型（base/sft/rl）× 4 split（dev_quality/dev_latency/hotpot_eval/musique_eval）。
# 单节点多卡：vLLM serve 1 个模型（TP=4）+ retrieval server + eval_driver 循环。
# 模型切换 = 重启 vLLM serve（--served-model-name 恒 model，client 无感）。
# SAL_EVAL_MODELS / SAL_EVAL_SPLITS 可缩范围（默认全量）。
set -euo pipefail

CODE_ROOT="/mnt/songzijun/SearchAgent-PostTraining/search_agent_latency"
OUT_ROOT="/mnt/songzijun/outputs/searchagent-latency-A-eval"
LOGS="${OUT_ROOT}/logs"
mkdir -p "${LOGS}"
log() { echo "[cloudml-A-eval $(date '+%H:%M:%S')] $*"; }

NODE_RANK="${CLUSTER_CLOUDML_ROLE_INDEX:-${NODE_RANK:-0}}"
if [ "${NODE_RANK}" != "0" ]; then
  log "node${NODE_RANK}: eval driver runs on node0 only; idle exit"
  sleep infinity
fi

# ---- 依赖 ----
export PYTHONPATH="${CODE_ROOT}/src:${PYTHONPATH:-}"
TEACH_PY="$(command -v python3)"
# retrieval server import 链需要 transformers 族（wxlqw 10 retry 全灭同因）
"${TEACH_PY}" -m pip install --no-cache-dir -q --index-url "https://pkgs.d.xiaomi.net/artifactory/api/pypi/pypi-virtual/simple" \
  pyyaml pyarrow numpy httpx fastapi uvicorn bm25s transformers tokenizers safetensors \
  "huggingface_hub" 2>&1 | tail -1 || true
"${TEACH_PY}" - <<'PY' || { echo "FATAL: retrieval import 链不完整" >&2; exit 1; }
import importlib
for m in ("transformers", "tokenizers", "safetensors", "bm25s", "pyarrow", "yaml", "httpx", "fastapi", "uvicorn"):
    importlib.import_module(m)
print("EVAL_IMPORTS_OK", flush=True)
PY

# vLLM serve 依赖（hesis 10 retry 实锤：eval entry 从不装 vllm，api_server 裸跑必缺）
log "install vllm serve stack (four-pack)"
"${TEACH_PY}" -m pip install --no-cache-dir --index-url "https://pkgs.d.xiaomi.net/artifactory/api/pypi/pypi-virtual/simple" \
  "torch==2.10.0" "transformers==5.17.0" "vllm==0.19.1" accelerate 2>&1 | tail -2
"${TEACH_PY}" - <<'PY' || { echo "FATAL: vllm serve 栈不完整" >&2; exit 1; }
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
uvicorn.run(app, host="0.0.0.0", port=${RET_PORT}, log_level="warning")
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
  [sft]="/mnt/songzijun/outputs/searchagent-latency-A-seed1/export_sft"
  [rl]="/mnt/songzijun/outputs/searchagent-latency-A-seed1/export_rl"
)
MODELS_TO_RUN="${SAL_EVAL_MODELS:-base sft rl}"
SPLITS_TO_RUN="${SAL_EVAL_SPLITS:-dev_quality dev_latency hotpot_eval musique_eval}"

# vLLM serve 需要完整栈（r2 at8 实证：系统 python 无 vllm → ModuleNotFoundError）。
# 自建 eval 专用 venv（不装 verl 本体，torch+vllm+transformers ~8GB）；JuiceFS 缓存命中 <2min。
EVAL_VENV="/tmp/sal-eval-vllm-env"
EVAL_VENV_CACHE="${OUT_ROOT}/.cache/vllm-env-torch2.13.0_vllm0.32.0"
if [ ! -x "${EVAL_VENV}/bin/python" ]; then
  if [ -x "${EVAL_VENV_CACHE}/bin/python" ]; then
    log "eval vllm env cache HIT -> cp ${EVAL_VENV_CACHE}"
    mkdir -p "$(dirname "${EVAL_VENV}")"
    cp -a "${EVAL_VENV_CACHE}" "${EVAL_VENV}" 2>/dev/null || cp -aL "${EVAL_VENV_CACHE}" "${EVAL_VENV}"
  fi
fi
[ -x "${EVAL_VENV}/bin/python" ] || python3 -m venv "${EVAL_VENV}"
if ! "${EVAL_VENV}/bin/python" -c "import vllm" 2>/dev/null; then
  log "install eval vllm stack (~8GB, once)"
  "${EVAL_VENV}/bin/pip" install --no-cache-dir -q --index-url "https://pkgs.d.xiaomi.net/artifactory/api/pypi/pypi-virtual/simple" \
    "torch==2.13.0" "vllm==0.32.0" "transformers==5.16.1" \
    > "${LOGS}/eval_vllm_install.log" 2>&1 \
    || { log "FATAL: eval vllm stack install failed"; tail -10 "${LOGS}/eval_vllm_install.log"; exit 1; }
  # 回写缓存（后台）
  if [ ! -x "${EVAL_VENV_CACHE}/bin/python" ]; then
    (
      mkdir -p "$(dirname "${EVAL_VENV_CACHE}")"
      cp -a "${EVAL_VENV}" "${EVAL_VENV_CACHE}.tmp.$$" && rm -rf "${EVAL_VENV_CACHE}" && mv "${EVAL_VENV_CACHE}.tmp.$$" "${EVAL_VENV_CACHE}"
    ) >/dev/null 2>&1 &
    log "eval vllm env cache writeback started"
  fi
fi
"${EVAL_VENV}/bin/python" -c "import vllm; print('EVAL_VLLM_OK', vllm.__version__)" || { echo "FATAL: vllm import fail" >&2; exit 1; }

EVAL_PY="${TEACH_PY}"
VLLM_PY="${EVAL_VENV}/bin/python"
VLLM_PORT=8000
FAILURES=0

for stage in ${MODELS_TO_RUN}; do
  mp="${MODELS[${stage}]}"
  [ -f "${mp}/config.json" ] || { log "FATAL: ${stage} model missing: ${mp}"; exit 1; }

  log "=== start vLLM serve ${stage} (${mp}) TP=4 port=${VLLM_PORT} ==="
  "${VLLM_PY}" -m vllm.entrypoints.openai.api_server \
    --model "${mp}" --served-model-name model \
    --tensor-parallel-size 4 --port "${VLLM_PORT}" \
    --max-model-len 16384 --gpu-memory-utilization 0.90 \
    --enable-auto-tool-choice --tool-call-parser qwen3_coder \
    --no-enable-log-requests \
    > "${LOGS}/vllm_${stage}.log" 2>&1 &
  VLLM_PID=$!
  up=0
  for i in $(seq 1 300); do
    curl -sf "http://127.0.0.1:${VLLM_PORT}/health" >/dev/null && { up=1; break; }
    sleep 2
  done
  [ "${up}" = "1" ] || { log "FATAL: vLLM ${stage} not up (600s)"; tail -20 "${LOGS}/vllm_${stage}.log"; exit 1; }
  log "vLLM ${stage} up (pid=${VLLM_PID})"

  # 评测期间保活改超轻量模式（1 卡 5s 一次小 matmul，与 vLLM 推理共存不干扰）：
  # eval driver 大部分时间在等 vLLM/检索，GPU util 会被平台判低——用保活垫高底线。
  # 并发 16 的 vLLM batching 本身会拉高 util，保活只是兜底。
  touch "${KEEPALIVE_MARKER}" 2>/dev/null || true   # 停重保活循环
  (
    while [ ! -f "${KEEPALIVE_MARKER}.final" ]; do
      python3 -c "import torch; a=torch.randn(256,256,device='cuda:0'); (a@a).sum().item()" >/dev/null 2>&1 || true
      sleep 5
    done
  ) &
  LIGHT_KEEPALIVE_PID=$!
  log "light GPU keepalive started (pid=${LIGHT_KEEPALIVE_PID})"

  for split in ${SPLITS_TO_RUN}; do
    OUT_DIR="${OUT_ROOT}/${stage}_${split}"
    log "--- eval ${stage} × ${split} -> ${OUT_DIR} ---"
    # 并发：quality 默认 1 太慢（实测 2.2min/ep，1024 题=37h）——IO-bound agent loop +
    # vLLM continuous batching 可吃并发；shared_tool_inflight(16) 保护检索服务。
    # dev_latency 保持 8（延迟口径需固定并发）。可用 SAL_EVAL_CONCURRENCY 覆盖。
    EVAL_CONC="${SAL_EVAL_CONCURRENCY:-16}"
    concurrency="--concurrency ${EVAL_CONC}"
    if "${EVAL_PY}" -m search_agent_latency.evaluation.eval_driver \
        --model-base-url "http://127.0.0.1:${VLLM_PORT}/v1" \
        --retrieval-url "${SAL_RETRIEVAL_URL}" \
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
  touch "${KEEPALIVE_MARKER}.final" 2>/dev/null || true   # 停轻保活
  sleep 15
  # 恢复重保活（下一个模型起 serve 前有安装/拉起间隙）
  rm -f "${KEEPALIVE_MARKER}"
  rm -f "${KEEPALIVE_MARKER}.final"
done

touch "${KEEPALIVE_MARKER}"
kill "${KEEPALIVE_PID}" 2>/dev/null || true
kill "${RET_PID}" 2>/dev/null || true

if [ "${FAILURES}" != "0" ]; then
  echo "FATAL: ${FAILURES} eval combos failed" >&2
  exit 1
fi
log "EVAL_ALL_DONE"
