#!/usr/bin/env bash
# cloudml_export_sft_1n8g.sh —— A/B SFT 1n8g 重训 ckpt 重导出（第 18 层坑修复）：
# entry 哨兵复用旧 export_sft（违约数据模型），新 8-rank ckpt 需手动 merger 成 HF。
# CPU-only 单节点：跑 verl model_merger（FSDP 分片 -> HF），A/B 两个 ckpt 顺序导出。
set -euo pipefail
export PYTHONUNBUFFERED=1
CODE_ROOT="/mnt/songzijun/SearchAgent-PostTraining/search_agent_latency"
export SAL_ROOT="${CODE_ROOT}"
export PYTHONPATH="${CODE_ROOT}/src:${PYTHONPATH:-}"
OUT_A="/mnt/songzijun/outputs/searchagent-latency-A-seed1"
OUT_B="/mnt/songzijun/outputs/searchagent-latency-B-seed1"
LOGS_A="${OUT_A}/logs"
LOGS_B="${OUT_B}/logs"
exec > >(tee -a "${LOGS_A}/export_1n8g.log") 2>&1
log() { echo "[export-1n8g $(date +%H:%M:%S)] $*"; }

export HF_HUB_OFFLINE=1

# verl venv：持久缓存命中则用；否则装 torch+verl editable+core deps（fail-loud 探测）
VERL_ENV="/tmp/sal-verl-env"
CACHE="${OUT_B}/.cache/verl-env-torch2.13.0_vllm0.32.0_tf5.16.1_fla0.5.2"
if [ ! -x "${VERL_ENV}/bin/python" ] && [ -x "${CACHE}/bin/python" ]; then
  log "verl env cache HIT -> cp"
  cp -a "${CACHE}" "${VERL_ENV}" 2>/dev/null || cp -aL "${CACHE}" "${VERL_ENV}"
fi
if [ ! -x "${VERL_ENV}/bin/python" ]; then
  python3 -m venv "${VERL_ENV}"
  "${VERL_ENV}/bin/pip" install --no-cache-dir -q --index-url "https://pkgs.d.xiaomi.net/artifactory/api/pypi/pypi-virtual/simple" \
    "torch==2.13.0" 2>&1 | tail -2 || true
fi
log "pip install verl editable (no-deps)"
"${VERL_ENV}/bin/pip" install --no-cache-dir -q --no-deps -e "${CODE_ROOT}/third_party/verl" 2>&1 | tail -2
log "pip install core deps（fail-loud）"
"${VERL_ENV}/bin/pip" install --no-cache-dir --index-url "https://pkgs.d.xiaomi.net/artifactory/api/pypi/pypi-virtual/simple" \
  "ray" "transformers" "accelerate" "numpy" "tensordict" "pyarrow" "omegaconf" "hydra-core" \
  "pyzmq" "msgspec" "codetiming" "dill" "pandas" "peft" "pybind11" "packaging" \
  "cachetools" "einops" 2>&1 | tail -5
"${VERL_ENV}/bin/python" - <<'PY' || { echo "FATAL: merger import 链不完整" >&2; exit 1; }
import importlib
missing = []
for m in ("ray", "omegaconf", "hydra", "torch", "transformers", "accelerate",
          "tensordict", "pyarrow", "pandas", "numpy"):
    try:
        importlib.import_module(m)
    except Exception as e:
        missing.append(f"{m}: {e}")
if missing:
    print("MISSING:", *missing, sep="\n  ", flush=True)
    raise SystemExit(1)
print("MERGER_IMPORTS_OK", flush=True)
PY

# A/B 两个 SFT ckpt 顺序导出（8-rank 分片，无 actor 子层——SFT ckpt 布局与 RL 不同）
export TARGET_A="${OUT_A}/export_sft"
export TARGET_B="${OUT_B}/export_sft"
export CKPT_A="${CODE_ROOT}/artifacts/runs/A/sft/checkpoints/global_step_128"
export CKPT_B="${CODE_ROOT}/artifacts/runs/B/sft/checkpoints/global_step_128"

for TAG in A B; do
  CKPT_VAR="CKPT_${TAG}"
  CKPT="${!CKPT_VAR}"
  TARGET_VAR="TARGET_${TAG}"
  TARGET="${!TARGET_VAR}"
  LOGS_VAR="LOGS_${TAG}"
  L="${!LOGS_VAR}"

  # 旧 export_sft 移除（复用哨兵坑：目录存在即跳过导出——先移除再导出）
  if [ -d "${TARGET}" ]; then
    mv "${TARGET}" "${TARGET}.old.$(date +%s)" && log "${TAG} 旧 export_sft 已移除（保留审计）"
  fi

  # SFT ckpt hf 子树：verl sft 保存时写 huggingface/（config/tokenizer）——拷入目标
  log "=== export ${TAG}: merger ${CKPT} -> ${TARGET} ==="
  "${VERL_ENV}/bin/python" -m verl.model_merger merge --backend fsdp \
    --local_dir "${CKPT}" --target_dir "${TARGET}" > "${L}/merger_${TAG}.log" 2>&1 \
    || { echo "FATAL: merger ${TAG} failed" >&2; tail -10 "${L}/merger_${TAG}.log"; exit 1; }
  python3 - "${TARGET}" <<PY
import json, sys
target = sys.argv[1]
import os
files = os.listdir(target)
assert "model.safetensors.index.json" in files, f"index missing: {files}"
print(json.dumps({"tag": "${TAG}", "status": "PASS", "files": sorted(files)[:6]}))
PY
  log "${TAG} export verified"
done
log "EXPORT_1N8G_DONE（A/B export_sft 均为新 ckpt 合并产物）"
