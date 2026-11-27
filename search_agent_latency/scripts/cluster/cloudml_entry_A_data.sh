#!/usr/bin/env bash
# cloudml_entry_A_data.sh —— 实验 A 的**CPU 数据准备**入口（教师 rollout/选择/导出/审计）。
#
# 动机：教师走外部 Qwen3.8-27B-FP8 服务 + CPU 检索，完全不需要 GPU；
# 把它从 4x8 GPU 任务中拆出来，32 卡只跑 SFT->RL（GPU 碎片调度更容易命中，
# 且不再拿稀缺 GPU 干等 API）。
#
# 单 pod 即可（默认）；也支持多 pod：设 NODE_RANK=0..N-1 与 NODE_COUNT=N 走分片。
# 哨兵与 GPU 入口共用 ${OUT}/.stamps：完成后写 teacher_done.node0..3 + data_exported，
# GPU 任务起来后自动跳过数据阶段。
set -euo pipefail

export PYTHONUNBUFFERED=1
export SSL_CERT_FILE="${SSL_CERT_FILE:-/etc/ssl/certs/ca-certificates.crt}"

CODE_ROOT="/mnt/songzijun/SearchAgent-PostTraining/search_agent_latency"
export CODE_ROOT
export SAL_ROOT="${CODE_ROOT}"
export PYTHONPATH="${CODE_ROOT}/src:${PYTHONPATH:-}"

NODE_RANK="${NODE_RANK:-${PET_NODE_RANK:-${NODE_INDEX:-0}}}"
NODE_COUNT="${NODE_COUNT:-1}"
OUT="${OUT:-/mnt/songzijun/outputs/searchagent-latency-A-seed1}"
export OUT
STAMPS="${OUT}/.stamps"
LOGS="${OUT}/logs"
mkdir -p "${OUT}" "${STAMPS}" "${LOGS}"
exec > >(tee -a "${LOGS}/data_node${NODE_RANK}.log") 2>&1

log() { echo "[cloudml-A-data node${NODE_RANK} $(date +%H:%M:%S)] $*"; }
stamp() { touch "${STAMPS}/$1"; }

log "START out=${OUT} host=$(hostname) node_rank=${NODE_RANK} node_count=${NODE_COUNT}"
cd "${CODE_ROOT}"

# ---- 轻依赖（不含 vllm/torch：教师是外部服务；transformers 仅供检索服务 tokenizer 计数）----
TEACH_PY="$(command -v python3)"
log "install light deps"
"${TEACH_PY}" -m pip install --no-cache-dir -q --index-url "https://pkgs.d.xiaomi.net/artifactory/api/pypi/pypi-virtual/simple" \
  pyyaml pyarrow numpy httpx fastapi uvicorn "huggingface_hub" "datasets" pytest bm25s \
  transformers tokenizers sentencepiece 2>&1 | tail -2 || true
"${TEACH_PY}" -c "import yaml, pyarrow, numpy, httpx, bm25s, fastapi, transformers, tokenizers; print('LIGHT_DEPS_OK', __import__('sys').executable)"

if [ -z "${SAL_TEACHER_ENDPOINTS:-}" ]; then
  echo "FATAL: SAL_TEACHER_ENDPOINTS 未设置（教师必须是已部署服务，如 Qwen3.8-27B-FP8）" >&2
  exit 1
fi
export SAL_TEACHER_REVISION="${SAL_TEACHER_REVISION:-external:${SAL_TEACHER_ENDPOINTS}}"
log "teacher=${SAL_TEACHER_ENDPOINTS} model=${SAL_TEACHER_MODEL_NAME:-} revision=${SAL_TEACHER_REVISION}"

# ---- 数据校验（数据/模型准备已前置；缺失则明确失败）----
if "${TEACH_PY}" -m search_agent_latency.cli data verify; then
  log "raw data verified (pre-staged)"
else
  echo "FATAL: raw data 未准备完整（先在开发机：sal data download/verify/build-corpus/build-splits）" >&2
  exit 1
fi
if [ ! -f "${CODE_ROOT}/manifests/corpus.json" ] || [ ! -d "${CODE_ROOT}/artifacts/data/corpus/index" ]; then
  log "build corpus + index"
  "${TEACH_PY}" -m search_agent_latency.cli data build-corpus --config configs/data/hotpot_global_v1.yaml
fi
if [ ! -f "${CODE_ROOT}/manifests/splits.json" ]; then
  log "build splits"
  "${TEACH_PY}" -m search_agent_latency.cli data build-splits
fi

# ---- 检索服务（CPU）----
RET_PORT=$((8790 + NODE_RANK))
export SAL_RETRIEVAL_URL="http://127.0.0.1:${RET_PORT}"
log "start retrieval server ${SAL_RETRIEVAL_URL}"
# 错峰加载索引（4 pod 同时冷读 JuiceFS 索引会互相拖慢）+ 等待放宽到 300s（上次 60s 不够）
sleep $((NODE_RANK * 8))
"${TEACH_PY}" - <<PY &
import time
t0 = time.time()
import uvicorn
from search_agent_latency.retrieval.server import create_app
from search_agent_latency.config import load_common
cfg = load_common()
app = create_app("${CODE_ROOT}/artifacts/data/corpus/index",
                 "${CODE_ROOT}/artifacts/data/corpus/public_corpus", cfg)
print(f"RETRIEVAL_APP_READY load_s={time.time()-t0:.1f}", flush=True)
uvicorn.run(app, host="0.0.0.0", port=${RET_PORT}, log_level="warning")
PY
RET_PID=$!
for i in $(seq 1 150); do
  curl -sf "${SAL_RETRIEVAL_URL}/healthz" >/dev/null && break; sleep 2
done
curl -sf "${SAL_RETRIEVAL_URL}/healthz" >/dev/null || { echo "FATAL: retrieval server not up (300s)" >&2; exit 1; }
log "retrieval up"

# ---- 教师 rollout：分片序号 i/4 与 GPU 任务产物命名一致（shard{i}of4）----
# 单 pod 顺序跑全部 4 片；多 pod 时每 pod 跑自己的一片（NODE_RANK/NODE_COUNT）。
DATA_DIR="${CODE_ROOT}/artifacts/data/A"
mkdir -p "${DATA_DIR}"
source "${CODE_ROOT}/scripts/cluster/shard_lock.sh"

# ---- 教师 rollout：分片认领（与 GPU 任务互斥，可分摊负载）----
if [ "${NODE_COUNT}" = "1" ]; then
  SHARDS="0 1 2 3"
else
  SHARDS="${NODE_RANK}"
fi
for i in ${SHARDS}; do
  set +e; try_claim "teacher_shard${i}"; rc=$?; set -e
  if [ "${rc}" = "2" ]; then
    log "shard ${i}/4 已完成，跳过"
    continue
  fi
  if [ "${rc}" = "3" ]; then
    log "shard ${i}/4 被他人认领（GPU 任务？），等待其 done"
    wait_unit_done "teacher_shard${i}" 21600
    continue
  fi
  log "teacher rollouts shard ${i}/4 (concurrency=${SAL_TEACHER_CONCURRENCY:-32})"
  SAL_CANDIDATE_SHARD="${i}/4" "${TEACH_PY}" -m search_agent_latency.cli data teacher-rollouts \
    --experiment A --cluster configs/cluster/local.yaml --profile full
  finish_shard "teacher_shard${i}"
done

# ---- 收尾（merge/select/dev_quality/export/审计）全局单份 ----
if [ "${NODE_RANK}" = "0" ]; then
  # 多 pod 时 node0 可能先跑完自己的一片：收尾前必须等齐 4 片（防 cat 到不完整数据）
  for i in 0 1 2 3; do wait_unit_done "teacher_shard${i}" 28800; done
  set +e; try_claim "data_finalize"; frc=$?; set -e
  if [ "${frc}" = "2" ]; then
    log "finalize 已完成（他人执行）"
  elif [ "${frc}" = "3" ]; then
    log "data_finalize 被他人认领；等待其完成"
    wait_unit_done "data_finalize" 7200
  else
    total_rows=$(cat "${DATA_DIR}"/teacher_trajectories.shard*of4.jsonl 2>/dev/null | wc -l)
    log "teacher shard rows total=${total_rows}"
    if [ "${total_rows}" -le 0 ]; then
      echo "FATAL: 教师轨迹 0 行（查教师服务/检索服务/题面加载）" >&2
      exit 1
    fi
    cat "${DATA_DIR}"/teacher_trajectories.shard*of4.jsonl > "${DATA_DIR}/teacher_trajectories.jsonl"
    "${TEACH_PY}" -m search_agent_latency.cli data select-sft --experiment A --count 8192
    SAL_TEACHER_SPLIT=dev_quality SAL_CANDIDATE_SHARD=0/1 \
      "${TEACH_PY}" -m search_agent_latency.cli data teacher-rollouts --experiment A \
        --cluster configs/cluster/local.yaml --profile full \
      || log "WARN: dev_quality 轨迹未生成（sft_val 将为空）"
    "${TEACH_PY}" -m search_agent_latency.cli data export --experiment A
    "${TEACH_PY}" - <<'PYEOF' || exit 1
import os, sys
import pyarrow.parquet as pq
n = pq.read_metadata(os.environ["CODE_ROOT"] + "/artifacts/data/A/sft_train.parquet").num_rows
print("SFT_TRAIN_ROWS", n, flush=True)
sys.exit(0 if n > 0 else 1)
PYEOF
    "${TEACH_PY}" -m search_agent_latency.cli data audit --experiment A --strict
    "${TEACH_PY}" -m search_agent_latency.cli train resolve --experiment A --seed 1 \
      --out "${OUT}/resolved_A.yaml"
    touch "${STAMPS}/data_exported"
    finish_shard "data_finalize"
  fi
fi

# 兼容哨兵（GPU 入口以 data_exported 为准；teacher_done 供旧版等待逻辑）
if [ "${NODE_RANK}" = "0" ] && [ -f "${STAMPS}/data_exported" ]; then
  for i in 0 1 2 3; do touch "${STAMPS}/teacher_done.node${i}"; done
fi
kill "${RET_PID}" 2>/dev/null || true
log "DATA_PIPELINE_DONE"
