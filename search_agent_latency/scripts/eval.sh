#!/usr/bin/env bash
# eval.sh —— 评测入口（05 §6/§7）。quality=greedy 质量；latency=固定部署资源时延。
# 用法: bash scripts/eval.sh --experiment A --stage rl --profile quality|latency|latency_single|latency_load8
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${ROOT}"
export SAL_ROOT="${ROOT}"
export PYTHONPATH="${ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"

EXPERIMENT=""
STAGE="rl"
PROFILE="quality"
SEED=1
while [[ $# -gt 0 ]]; do
  case "$1" in
    --experiment) EXPERIMENT="$2"; shift 2 ;;
    --stage) STAGE="$2"; shift 2 ;;
    --profile) PROFILE="$2"; shift 2 ;;
    --seed) SEED="$2"; shift 2 ;;
    -h|--help) sed -n '2,3p' "$0"; exit 0 ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done
case "${EXPERIMENT}" in A|B|C|D) ;; *) echo "--experiment must be A|B|C|D" >&2; exit 2 ;; esac

SAL=(python3 -m search_agent_latency.cli)
OUT_DIR="${ROOT}/artifacts/eval/${EXPERIMENT}_${STAGE}_${PROFILE}_seed${SEED}"
mkdir -p "${OUT_DIR}"

echo "[eval] experiment=${EXPERIMENT} stage=${STAGE} profile=${PROFILE} -> ${OUT_DIR}"
case "${PROFILE}" in
  quality|latency|latency_single|latency_load8)
    "${SAL[@]}" eval run --experiment "${EXPERIMENT}" --stage "${STAGE}" --profile "${PROFILE}" --out "${OUT_DIR}"
    ;;
  *)
    echo "unknown profile: ${PROFILE}" >&2; exit 2 ;;
esac
"${SAL[@]}" report build --out "${ROOT}/reports"
echo "[eval] done -> ${OUT_DIR}"
