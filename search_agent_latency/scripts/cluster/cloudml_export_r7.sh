#!/usr/bin/env bash
# cloudml_export_r7.sh —— r7 200-ckpt 手动导出（B-RL 训练已完成，entry 内置 export 因
# 目录隔离路径不匹配失败：export 硬编码 runs/{EXPERIMENT}/rl，而 r7 ckpt 在 runs/B_rl_r7）。
# 最小任务：单节点 CPU-only 跑 verl model_merger（FSDP 分片 -> HF 完整目录），不需要 GPU。
set -euo pipefail
export PYTHONUNBUFFERED=1
CODE_ROOT="/mnt/songzijun/SearchAgent-PostTraining/search_agent_latency"
export SAL_ROOT="${CODE_ROOT}"
export PYTHONPATH="${CODE_ROOT}/src:${PYTHONPATH:-}"
OUT="${OUT:-/mnt/songzijun/outputs/searchagent-latency-B-seed1}"
export OUT
LOGS="${OUT}/logs"
exec > >(tee -a "${LOGS}/export_r7.log") 2>&1
log() { echo "[export-r7 $(date +%H:%M:%S)] $*"; }

CKPT="${CODE_ROOT}/artifacts/runs/B_rl_r7/checkpoints/global_step_200"
TARGET="${OUT}/export_rl_r7"
log "ckpt=${CKPT} target=${TARGET}"
test -d "${CKPT}/actor" || { echo "FATAL: ckpt actor 目录缺失" >&2; exit 1; }
test -f "${CKPT}/actor/model_world_size_32_rank_0.pt" || { echo "FATAL: actor 分片缺失" >&2; exit 1; }

# verl venv：持久缓存（三补丁之一）命中则用；否则装 torch(CPU)+verl editable
VERL_ENV="/tmp/sal-verl-env"
VERL_ENV_CACHE="${OUT}/.cache/verl-env-torch2.13.0_vllm0.32.0_tf5.16.1_fla0.5.2"
if [ ! -x "${VERL_ENV}/bin/python" ] && [ -x "${VERL_ENV_CACHE}/bin/python" ]; then
  log "verl env cache HIT -> cp"
  cp -a "${VERL_ENV_CACHE}" "${VERL_ENV}" 2>/dev/null || cp -aL "${VERL_ENV_CACHE}" "${VERL_ENV}"
fi
if [ ! -x "${VERL_ENV}/bin/python" ]; then
  python3 -m venv "${VERL_ENV}"
  "${VERL_ENV}/bin/pip" install --no-cache-dir -q --index-url "https://pkgs.d.xiaomi.net/artifactory/api/pypi/pypi-virtual/simple" \
    "torch==2.13.0" --index-url "https://pkgs.d.xiaomi.net/artifactory/api/pypi/pypi-virtual/simple" 2>&1 | tail -2 || true
fi
log "pip install verl editable (no-deps)"
"${VERL_ENV}/bin/pip" install --no-cache-dir -q --no-deps -e "${CODE_ROOT}/third_party/verl" 2>&1 | tail -2
log "pip install core deps（fail-loud，任何失败直接退出——静默吞错已烧 5 attempt）"
"${VERL_ENV}/bin/pip" install --no-cache-dir --index-url "https://pkgs.d.xiaomi.net/artifactory/api/pypi/pypi-virtual/simple" \
  "ray" "transformers" "accelerate" "numpy" "tensordict" "pyarrow" "omegaconf" "hydra-core" \
  "pyzmq" "msgspec" "codetiming" "dill" "pandas" "peft" "pybind11" "packaging" \
  "cachetools" "einops" 2>&1 | tail -5
log "pip install vllm（大包，单独装）"
"${VERL_ENV}/bin/pip" install --no-cache-dir --index-url "https://pkgs.d.xiaomi.net/artifactory/api/pypi/pypi-virtual/simple" \
  "vllm==0.32.0" "torchdata" 2>&1 | tail -3
log "import 链探测"
"${VERL_ENV}/bin/python" - <<'PY' || { echo "FATAL: merger import 链不完整" >&2; exit 1; }
import importlib
missing = []
for m in ("ray", "omegaconf", "hydra", "torch", "transformers", "accelerate",
          "tensordict", "pyarrow", "pandas", "numpy", "vllm"):
    try:
        importlib.import_module(m)
    except Exception as e:
        missing.append(f"{m}: {e}")
if missing:
    print("MISSING:", *missing, sep="\n  ", flush=True)
    raise SystemExit(1)
print("MERGER_IMPORTS_OK", flush=True)
PY

log "run verl model_merger (fsdp -> HF)"
rm -rf "${TARGET}"; mkdir -p "${TARGET}"
# HF_HUB_OFFLINE=1：merger 只读本地 FSDP 分片；新版 huggingface_hub 会把绝对路径当 repo id
# 去 hub 校验（OSError: Repo id must be in the form ...，20:02 at 实锤），offline 关掉该行为
export HF_HUB_OFFLINE=1
# verl RL ckpt 布局：<ckpt>/actor/{fsdp_config.json, model_world_size_32_rank_*.pt, huggingface/}
# ——A-rl 成功 merge 的 local_dir 正是 actor/ 层（export_meta 实锤）。r4 死因=local_dir 指 ckpt 根
# （fsdp_config.json 在 actor/ 下找不到）。修正 local_dir=actor 层。
MERGE_DIR="${CKPT}/actor"
# huggingface 树补齐（B_rl_r7 训练时未存 hf_config；A-rl actor/huggingface 有完整树可 cp，
# 同 base 模型）——11-05 已 cp 到位（6 文件），这里幂等兜底。
HF_TREE="${MERGE_DIR}/huggingface"
if [ ! -f "${HF_TREE}/config.json" ]; then
  log "actor/ 缺 huggingface/ 子树 -> 从 A-sft ckpt cp（同 base 模型）"
  mkdir -p "${HF_TREE}"
  cp /mnt/songzijun/SearchAgent-PostTraining/search_agent_latency/artifacts/runs/A/sft/checkpoints/global_step_128/huggingface/* "${HF_TREE}/"
fi
test -f "${HF_TREE}/config.json" && test -f "${MERGE_DIR}/fsdp_config.json" \
  || { echo "FATAL: merge 前置文件缺失（huggingface/config.json 或 actor/fsdp_config.json）" >&2; exit 1; }
"${VERL_ENV}/bin/python" -m verl.model_merger merge \
  --backend fsdp \
  --local_dir "${MERGE_DIR}" \
  --target_dir "${TARGET}" 2>&1 | tail -20

test -f "${TARGET}/model.safetensors.index.json" && test -f "${TARGET}/config.json" \
  || { echo "FATAL: 导出不完整（缺 index/config）" >&2; exit 1; }
log "EXPORT_DONE -> ${TARGET}"
ls -la "${TARGET}" | head -8
