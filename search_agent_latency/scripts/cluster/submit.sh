#!/usr/bin/env bash
# submit.sh —— Slurm 提交入口（05 §5）：SFT 与 RL 用 job dependency 顺序跑（或同一 allocation）。
# 用法: bash scripts/cluster/submit.sh --experiment A --stage all --seed 1
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

EXPERIMENT=""
STAGE="all"
SEED=1
CLUSTER_CFG="${ROOT}/configs/cluster/local.yaml"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --experiment) EXPERIMENT="$2"; shift 2 ;;
    --stage) STAGE="$2"; shift 2 ;;
    --seed) SEED="$2"; shift 2 ;;
    --cluster) CLUSTER_CFG="$2"; shift 2 ;;
    -h|--help) sed -n '2,3p' "$0"; exit 0 ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done
case "${EXPERIMENT}" in A|B|C|D) ;; *) echo "--experiment must be A|B|C|D" >&2; exit 2 ;; esac
case "${STAGE}" in sft|rl|all) ;; *) echo "--stage must be sft|rl|all" >&2; exit 2 ;; esac
command -v sbatch >/dev/null || { echo "sbatch not found; use SSH profile launcher instead" >&2; exit 2; }
[[ -f "${CLUSTER_CFG}" ]] || { echo "cluster config not found: ${CLUSTER_CFG}" >&2; exit 2; }

submit_one() {
  local stage="$1" dep="${2:-}"
  local -a cmd=(sbatch --nodes=4 --ntasks-per-node=1 --gpus-per-node=8
    --job-name="sal_${EXPERIMENT}_${stage}_s${SEED}"
    --output="${ROOT}/artifacts/runs/slurm/sal_${EXPERIMENT}_${stage}_s${SEED}_%j.out")
  [[ -n "${dep}" ]] && cmd+=(--dependency="afterok:${dep}")
  cmd+=("${SCRIPT_DIR}/sbatch_stage.sh" "${EXPERIMENT}" "${stage}" "${SEED}" "${CLUSTER_CFG}")
  "${cmd[@]}"
}

if [[ "${STAGE}" == "all" ]]; then
  out_sft="$(submit_one sft)"
  job_sft="$(awk '{print $NF}' <<<"${out_sft}")"
  out_rl="$(submit_one rl "${job_sft}")"
  echo "${out_sft}"
  echo "${out_rl}"
else
  submit_one "${STAGE}"
fi
