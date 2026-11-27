#!/usr/bin/env bash
# cloudml_entry_dual_merge_s2.sh —— 训练 S2 adapter 手工 BA merge（CloudML GPU 节点，~3min）。
# 键名映射已本地验证 248/248；merge 完成后同 job 直接接正式 eval（不浪费 8 卡 gang）。
set -euo pipefail

CODE_ROOT="/mnt/songzijun/SearchAgent-PostTraining/experiments/dual_search_joint"
SAL_ROOT="/mnt/songzijun/SearchAgent-PostTraining/search_agent_latency"
OUT="${OUT:?OUT required}"
ADAPTER="${MERGE_ADAPTER:?MERGE_ADAPTER required}"
LOGS="${OUT}/logs"
mkdir -p "${LOGS}"
log() { echo "[$(date '+%F %T')] $*" | tee -a "${LOGS}/merge_entry.log"; }
log "merge entry start; adapter=${ADAPTER}"

PY="$(command -v python3)"
INTERNAL_PIP="https://pkgs.d.xiaomi.net/artifactory/api/pypi/pypi-virtual/simple"

# ---- 依赖（自愈） --------------------------------------------------------------
if ! "${PY}" -c "import torch, transformers, safetensors" 2>/dev/null; then
  log "install deps"
  "${PY}" -m pip install --no-cache-dir -q --index-url "${INTERNAL_PIP}" \
    "torch==2.10.0" "transformers==5.17.0" "safetensors" pyyaml > "${LOGS}/merge_deps.log" 2>&1
fi
"${PY}" -c "import torch, transformers, safetensors; print('DEPS_OK')" || { echo "FATAL" >&2; exit 1; }

# ---- 手工 merge（GPU 加速 BA 矩阵乘） ------------------------------------------
export MERGE_BASE=/mnt/songzijun/models/Qwen3.5-9B
export MERGE_ADAPTER="${ADAPTER}"
export MERGE_OUT="${OUT}/checkpoints/s2_trained_merged"
export MERGE_SCALE=2.0
"${PY}" "${CODE_ROOT}/scripts/cluster/cloudml_merge_s2_adapter.py" 2>&1 | tee "${LOGS}/merge.log" | grep -vE "Loading|it/s" | tail -5
test -f "${MERGE_OUT}/model.safetensors.index.json" -o -f "${MERGE_OUT}/model.safetensors" || { echo "FATAL: merge output missing" >&2; exit 1; }
test "$(python3 -c "import json; print(json.load(open('${MERGE_OUT}/config.json'))['model_type'])")" = "qwen3_5" || { echo "FATAL: config model_type wrong" >&2; exit 1; }
log "merge OK; eval merged weights"

# ---- 直通 eval（复用 trained-eval entry 的 eval+DONE 段） -----------------------
export EVAL_ARM=s2_only
export TRAINED_S2_ADAPTER="${ADAPTER}"
# 让 trained-eval entry 跳过 merge（产物已存在）
exec bash "${CODE_ROOT}/scripts/cluster/cloudml_entry_dual_eval_trained.sh"
