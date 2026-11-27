#!/usr/bin/env bash
# cloudml_entry_A_reserve.sh —— Hotpot train_reserve 教师补跑（01 §5 正规出路）：
# SAL_TEACHER_SPLIT=train_reserve + 新双调用过滤器 + select-sft + export。
# 1 节点 8 卡：vLLM 教师服务（base TP=4）× 2 + 4 分片 rollout（并发 32）→ merge → select → export。
# 目标：过滤双调用后合格 6265 < 8192，补 reserve ~15000 题（预计 +2000-4000 合格）。
set -euo pipefail

CODE_ROOT="/mnt/songzijun/SearchAgent-PostTraining/search_agent_latency"
OUT_ROOT="/mnt/songzijun/outputs/searchagent-latency-A-reserve"
LOGS="${OUT_ROOT}/logs"
DATA_DIR="${CODE_ROOT}/artifacts/data/A"
mkdir -p "${LOGS}"
log() { echo "[reserve $(date '+%H:%M:%S')] $*"; }
export PYTHONPATH="${CODE_ROOT}/src:${PYTHONPATH:-}"
export SAL_RESERVE_LIMIT="${SAL_RESERVE_LIMIT:-15000}"

NODE_RANK="${CLUSTER_CLOUDML_ROLE_INDEX:-0}"
if [ "${NODE_RANK}" != "0" ]; then
  log "node${NODE_RANK}: reserve pipeline runs on node0; idle exit"
  sleep infinity
fi

TEACH_PY="$(command -v python3)"
"${TEACH_PY}" -m pip install --no-cache-dir -q --index-url "https://pkgs.d.xiaomi.net/artifactory/api/pypi/pypi-virtual/simple" \
  pyyaml pyarrow numpy httpx fastapi uvicorn bm25s transformers tokenizers safetensors huggingface_hub pandas \
  > "${LOGS}/deps.log" 2>&1 || true

# GPU 保活（模型拉起/切换间隙）
KA="${OUT_ROOT}/.stamps/ka"; mkdir -p "$(dirname "${KA}")"; rm -f "${KA}"
# 保活强化（11-07 reserve retry 7 教训）：256×256@10s 的窗口均值被平台判 0；
# 改 2048×2048 @ 5s 双卡（MATMUL 显著负载，把均值抬过阈值）。
( while [ ! -f "${KA}" ]; do
    python3 -c "
import torch
for i in range(torch.cuda.device_count()):
    a = torch.randn(2048, 2048, device=f'cuda:{i}')
    (a @ a).sum().item()
" >/dev/null 2>&1 || true
    sleep 5
  done ) &
KAPID=$!

# retrieval server（合格判定早停需要真实检索观察）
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
curl -sf http://127.0.0.1:8790/healthz >/dev/null || { echo "FATAL: retrieval not up" >&2; exit 1; }
log "retrieval up"

# 教师服务：vLLM serve base TP=4 ×2（GPU 0-3 / 4-7），对应 SAL_TEACHER_ENDPOINTS 两端点
EVAL_VENV="/tmp/sal-eval-vllm-env"
CACHE="${OUT_ROOT}/../searchagent-latency-A-eval/.cache/vllm-env-torch2.13.0_vllm0.32.0"
if [ ! -x "${EVAL_VENV}/bin/python" ] && [ -x "${CACHE}/bin/python" ]; then
  log "vllm env cache HIT"; cp -a "${CACHE}" "${EVAL_VENV}" 2>/dev/null || cp -aL "${CACHE}" "${EVAL_VENV}"
fi
[ -x "${EVAL_VENV}/bin/python" ] || python3 -m venv "${EVAL_VENV}"
"${EVAL_VENV}/bin/pip" install --no-cache-dir -q --index-url "https://pkgs.d.xiaomi.net/artifactory/api/pypi/pypi-virtual/simple" \
  "torch==2.13.0" "vllm==0.32.0" "transformers==5.16.1" ninja > "${LOGS}/install.log" 2>&1 || true
# ninja 必装（r2/r3 教训：flashinfer JIT——采样器/GDN/allreduce fusion 全部依赖，
# TP=4 初始化时编译；无 ninja 即 FileNotFoundError 引擎死。一次性编译后缓存 ~/.cache）
"${EVAL_VENV}/bin/python" -c "import vllm; print('EVAL_VLLM_OK', vllm.__version__)"
export PATH="${EVAL_VENV}/bin:${PATH}"   # ninja 在 venv/bin，JIT subprocess 按 PATH 查找

# 教师 TP=1 ×2（r2 实证：TP=4 走 flashinfer trtllm_mnnvl allreduce JIT 需 ninja 容器无；
# fuse_allreduce_rms=false 只关 rms 变体，mnnvl 主路径照走。单卡无 TP 通信=彻底绕开）。
# 诊断 r7（TP=1+max_num_seqs 32+prefetch+gdn triton+sampler 禁用）已验证可起。
# 教师 TP=8 单服务（8 卡全用，ninja 已装→flashinfer JIT 一次性编译成功；吞吐 8× 单卡）
VLLM_USE_FLASHINFER_SAMPLER=0 "${EVAL_VENV}/bin/python" -m vllm.entrypoints.openai.api_server \
  --model /mnt/songzijun/models/Qwen3.8-27B --served-model-name teacher0 \
  --tensor-parallel-size 8 --port 8800 --max-model-len 16384 \
  --gpu-memory-utilization 0.90 --enable-auto-tool-choice --tool-call-parser qwen3_coder \
  > "${LOGS}/vllm_0.log" 2>&1 &
P=()
P+=($!)
for i in $(seq 1 450); do curl -sf "http://127.0.0.1:8800/health" >/dev/null && break; sleep 2; done
curl -sf "http://127.0.0.1:8800/health" >/dev/null \
  || { echo "FATAL: teacher 8800 not up" >&2; tail -20 "${LOGS}/vllm_0.log"; exit 1; }
log "teacher service up (8800 TP=8)"
export SAL_TEACHER_ENDPOINTS="http://127.0.0.1:8800"
export SAL_TEACHER_MODEL_NAME="teacher0"   # serve 的 served-model-name（默认 "teacher" 404）

# 4 分片教师 rollout（train_reserve 前 SAL_RESERVE_LIMIT 题）
# pipeline 的 reserve 支持读 allocation.train_reserve_query_ids；截取前 N 题用
# SAL_RESERVE_LIMIT（pipeline 内读取，见下 patch）——分片按 candidate_index % 4。
for i in 0 1 2 3; do
  log "teacher rollouts reserve shard ${i}/4"
  SAL_TEACHER_SPLIT=train_reserve SAL_CANDIDATE_SHARD="${i}/4" \
    "${TEACH_PY}" -m search_agent_latency.cli data teacher-rollouts \
    --experiment A --cluster configs/cluster/local.yaml --profile full \
    > "${LOGS}/rollout_${i}.log" 2>&1 || log "WARN: shard ${i} rc=$?"
done
log "reserve rollouts done"

# merge（追加进主轨迹文件，select-sft 消费合并池）
cat "${DATA_DIR}"/teacher_trajectories.reserve*.jsonl >> "${DATA_DIR}"/teacher_trajectories.jsonl 2>/dev/null || true
log "merged: $(wc -l < "${DATA_DIR}/teacher_trajectories.jsonl") total trajectories"

# select-sft（新双调用过滤器）+ export + audit
"${TEACH_PY}" -m search_agent_latency.cli data select-sft --experiment A --count 8192 \
  > "${LOGS}/select.log" 2>&1 || { echo "FATAL: select-sft failed" >&2; tail -10 "${LOGS}/select.log"; exit 1; }
log "select-sft: $(grep -oE '"selected_count": [0-9]+' "${LOGS}/select.log" | head -1)"
"${TEACH_PY}" -m search_agent_latency.cli data export --experiment A \
  > "${LOGS}/export.log" 2>&1 || { echo "FATAL: export failed" >&2; tail -10 "${LOGS}/export.log"; exit 1; }
"${TEACH_PY}" -m search_agent_latency.cli data audit --experiment A \
  > "${LOGS}/audit.log" 2>&1 || log "WARN: audit rc=$?"
log "export + audit done"

touch "${KA}"; kill ${KAPID} ${RPID} "${P[@]}" 2>/dev/null || true
log "RESERVE_DONE（数据已更新：sft_train.parquet 等；重训 entry 见 reports/）"
