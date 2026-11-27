#!/usr/bin/env bash
# train.sh —— 正式训练入口（05 §5）。四组 A/B/C/D 同一 4×8 配置。
# 用法: bash scripts/train.sh --experiment A --stage sft|rl|all --seed 1 [--cluster configs/cluster/local.yaml]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${ROOT}"
export SAL_ROOT="${ROOT}"
export PYTHONPATH="${ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"

EXPERIMENT=""
STAGE="all"
SEED=1
CLUSTER_CFG="configs/cluster/local.yaml"
PROFILE="full"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --experiment) EXPERIMENT="$2"; shift 2 ;;
    --stage) STAGE="$2"; shift 2 ;;
    --seed) SEED="$2"; shift 2 ;;
    --cluster) CLUSTER_CFG="$2"; shift 2 ;;
    --profile) PROFILE="$2"; shift 2 ;;
    -h|--help) sed -n '2,4p' "$0"; exit 0 ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done
case "${EXPERIMENT}" in A|B|C|D) ;; *) echo "--experiment must be A|B|C|D" >&2; exit 2 ;; esac
case "${STAGE}" in sft|rl|all) ;; *) echo "--stage must be sft|rl|all" >&2; exit 2 ;; esac

SAL=(python3 -m search_agent_latency.cli)
OUT_ROOT="${ROOT}/artifacts/runs/${EXPERIMENT}/seed${SEED}"
mkdir -p "${OUT_ROOT}"

echo "[train] experiment=${EXPERIMENT} stage=${STAGE} seed=${SEED} profile=${PROFILE}"
echo "[train] output root: ${OUT_ROOT}"

# 1) 生成/校验 resolved 配置（verl_adapter 映射 + coverage 断言）
RESOLVED="${OUT_ROOT}/resolved_${EXPERIMENT}.yaml"
"${SAL[@]}" train resolve --experiment "${EXPERIMENT}" --seed "${SEED}" --out "${RESOLVED}"

run_stage() {
  local stage="$1"
  echo "[train] ==== stage ${stage} ===="
  if [[ "${stage}" == "sft" ]]; then
    "${SAL[@]}" train sft --experiment "${EXPERIMENT}" --seed "${SEED}" \
      --resolved-config "${RESOLVED}" --cluster "${CLUSTER_CFG}" --profile "${PROFILE}"
  else
    "${SAL[@]}" train rl --experiment "${EXPERIMENT}" --seed "${SEED}" \
      --resolved-config "${RESOLVED}" --cluster "${CLUSTER_CFG}" --profile "${PROFILE}"
  fi
  # 导出验证（每阶段 checkpoint 与数据/配置 hash 匹配才可跳过）
  "${SAL[@]}" checkpoint export --experiment "${EXPERIMENT}" --stage "${stage}" --step latest \
    --out "${OUT_ROOT}/export_${stage}"
}

case "${STAGE}" in
  sft) run_stage sft ;;
  rl)  run_stage rl ;;
  all) run_stage sft; run_stage rl ;;
esac
echo "[train] done. budget report: ${OUT_ROOT}/training_budget.json"
