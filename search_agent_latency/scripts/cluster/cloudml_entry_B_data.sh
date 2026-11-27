#!/usr/bin/env bash
# cloudml_entry_B_data.sh —— 实验 B 的 CPU 数据收尾入口（transform A->B + export/audit/resolve）。
# 纯 CPU（教师=外部服务 + 本地检索），与 GPU 训练解耦：数据落地后 GPU 任务直接进 SFT。
# 产物/哨兵写 $OUT（与 B GPU 任务共用 OUT/.stamps/data_exported）。
set -euo pipefail

export PYTHONUNBUFFERED=1
export SSL_CERT_FILE="${SSL_CERT_FILE:-/etc/ssl/certs/ca-certificates.crt}"

CODE_ROOT="/mnt/songzijun/SearchAgent-PostTraining/search_agent_latency"
export CODE_ROOT
export SAL_ROOT="${CODE_ROOT}"
export PYTHONPATH="${CODE_ROOT}/src:${PYTHONPATH:-}"

EXPERIMENT="${SAL_EXPERIMENT:-B}"
case "${EXPERIMENT}" in B|C|D) ;; *) echo "FATAL: SAL_EXPERIMENT must be B|C|D, got ${EXPERIMENT}" >&2; exit 1 ;; esac
case "${EXPERIMENT}" in
  B) PARENT=A; STRICT_FLAG="--strict-replay" ;;
  C) PARENT=B; STRICT_FLAG="--strict-prefix-audit" ;;
  D) PARENT=C; STRICT_FLAG="--strict-visibility" ;;
esac

OUT="${OUT:-/mnt/songzijun/outputs/searchagent-latency-B-seed1}"
export OUT
STAMPS="${OUT}/.stamps"
LOGS="${OUT}/logs"
mkdir -p "${OUT}" "${STAMPS}" "${LOGS}"
exec > >(tee -a "${LOGS}/data_cpu.log") 2>&1

log() { echo "[cloudml-${EXPERIMENT}-data $(date +%H:%M:%S)] $*"; }

log "START experiment=${EXPERIMENT} parent=${PARENT} out=${OUT} host=$(hostname)"
cd "${CODE_ROOT}"

TEACH_PY="$(command -v python3)"
log "install light deps"
"${TEACH_PY}" -m pip install --no-cache-dir -q --index-url "https://pkgs.d.xiaomi.net/artifactory/api/pypi/pypi-virtual/simple" \
  pyyaml pyarrow numpy httpx fastapi uvicorn "huggingface_hub" "datasets" pytest bm25s \
  transformers tokenizers sentencepiece 2>&1 | tail -2 || true
"${TEACH_PY}" -c "import yaml, pyarrow, numpy, httpx, bm25s, fastapi, transformers, tokenizers; print('LIGHT_DEPS_OK', __import__('sys').executable)"

# 父视图数据必须就绪（A 的 8192）
PARENT_ROWS="$("${TEACH_PY}" - <<PY
import pyarrow.parquet as pq
print(pq.read_metadata("${CODE_ROOT}/artifacts/data/${PARENT}/sft_train.parquet").num_rows)
PY
)"
if [ "${PARENT_ROWS}" != "8192" ]; then
  echo "FATAL: ${PARENT} sft_train=${PARENT_ROWS} != 8192" >&2; exit 1
fi
log "${PARENT} 数据就绪（8192 行）"

# 幂等：已产出则跳过
if [ -f "${STAMPS}/data_exported" ] && [ -f "${CODE_ROOT}/artifacts/data/${EXPERIMENT}/sft_train.parquet" ]; then
  log "数据已就绪，跳过"; exit 0
fi

# 检索服务（重放校验需要）
RET_PORT=8790
export SAL_RETRIEVAL_URL="http://127.0.0.1:${RET_PORT}"
log "start retrieval server ${SAL_RETRIEVAL_URL}"
"${TEACH_PY}" - <<PY &
import uvicorn
from search_agent_latency.retrieval.server import create_app
from search_agent_latency.config import load_common
cfg = load_common()
app = create_app("${CODE_ROOT}/artifacts/data/corpus/index",
                 "${CODE_ROOT}/artifacts/data/corpus/public_corpus", cfg)
uvicorn.run(app, host="127.0.0.1", port=${RET_PORT}, log_level="warning")
PY
RET_PID=$!
for i in $(seq 1 150); do
  curl -sf "${SAL_RETRIEVAL_URL}/healthz" >/dev/null && break; sleep 2
done
curl -sf "${SAL_RETRIEVAL_URL}/healthz" >/dev/null || { echo "FATAL: retrieval server not up" >&2; exit 1; }
log "retrieval up"

# 教师端点（批次提案）
if [ -z "${SAL_TEACHER_ENDPOINTS:-}" ]; then
  echo "FATAL: SAL_TEACHER_ENDPOINTS 未设置（批次提案需要冻结教师）" >&2; exit 1
fi
export SAL_TRANSFORM_CONCURRENCY="${SAL_TRANSFORM_CONCURRENCY:-48}"
log "transform ${PARENT} -> ${EXPERIMENT}（${STRICT_FLAG}，concurrency=${SAL_TRANSFORM_CONCURRENCY}）"
"${TEACH_PY}" -m search_agent_latency.cli data transform --from "${PARENT}" --to "${EXPERIMENT}" ${STRICT_FLAG}

log "export / audit / resolve"
"${TEACH_PY}" -m search_agent_latency.cli data export --experiment "${EXPERIMENT}"
"${TEACH_PY}" -m search_agent_latency.cli data audit --experiment "${EXPERIMENT}" --strict --compare-to "${PARENT}"
"${TEACH_PY}" -m search_agent_latency.cli train resolve --experiment "${EXPERIMENT}" --seed 1 \
  --out "${OUT}/resolved_${EXPERIMENT}.yaml"

"$TEACH_PY" - <<PY
import pyarrow.parquet as pq
n = pq.read_metadata("${CODE_ROOT}/artifacts/data/${EXPERIMENT}/sft_train.parquet").num_rows
print("SFT_TRAIN_ROWS", n, flush=True)
assert n == 8192, f"{n} != 8192"
PY

touch "${STAMPS}/data_exported"
log "DATA_PIPELINE_DONE"
