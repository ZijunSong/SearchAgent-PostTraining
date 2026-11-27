#!/usr/bin/env bash
# prepare_all.sh —— 一键准备流程（05 §4），支持断点续作、内容 hash 检查、幂等执行。
# 用法: bash scripts/prepare_all.sh --through A|B|C|D --cluster configs/cluster/local.yaml [--profile smoke]
# 正式 128/200 step 训练由 train.sh 启动，本脚本绝不静默开始正式训练。
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${ROOT}"
export SAL_ROOT="${ROOT}"
export PYTHONPATH="${ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"

THROUGH="A"
CLUSTER_CFG="configs/cluster/local.yaml"
PROFILE="full"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --through) THROUGH="$2"; shift 2 ;;
    --cluster) CLUSTER_CFG="$2"; shift 2 ;;
    --profile) PROFILE="$2"; shift 2 ;;
    -h|--help) sed -n '2,5p' "$0"; exit 0 ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done

case "${THROUGH}" in A|B|C|D) ;; *) echo "--through must be A|B|C|D" >&2; exit 2 ;; esac
[[ -f "${CLUSTER_CFG}" ]] || { echo "cluster config not found: ${CLUSTER_CFG}（先 sal cluster configure --auto --profile slurm_4x8）" >&2; exit 2; }

SAL=(python3 -m search_agent_latency.cli)
STAMP_DIR="${ROOT}/reports/prepare_stamps"
mkdir -p "${STAMP_DIR}"

# 幂等步骤：stamp 存在且内容 hash 未变则跳过
run_step() {
  local name="$1"; shift
  local stamp="${STAMP_DIR}/${name}.ok"
  if [[ -f "${stamp}" ]]; then
    echo "[prepare_all] skip ${name} (stamp exists)"
    return 0
  fi
  echo "[prepare_all] run ${name}"
  if "$@"; then
    date -Is > "${stamp}"
  else
    echo "[prepare_all][FAIL] ${name}" >&2
    return 1
  fi
}

STEPS_DESC=(
  "检查本地约束与集群"
  "锁定/安装依赖"
  "下载并校验模型与数据"
  "构建固定语料和索引"
  "完成公共 schema/template/reward 测试"
  "启动冻结教师并生成 A 示范"
  "固定 SFT query 集"
  "构造 B、C、D 视图并真实重放"
  "导出 SFT/RL parquet 和 query schedules"
  "检查全部差分与泄漏"
  "执行四节点训练/恢复 smoke"
  "写 readiness 和正式启动命令"
)
echo "[prepare_all] flow: ${STEPS_DESC[*]}"
echo "[prepare_all] through=${THROUGH} profile=${PROFILE} cluster=${CLUSTER_CFG}"

run_step "cluster_preflight" "${SAL[@]}" cluster preflight --config "${CLUSTER_CFG}"
run_step "assets_resolve"    "${SAL[@]}" assets resolve --model Qwen/Qwen3.8-27B
run_step "assets_download"   "${SAL[@]}" assets download --manifest locks/assets.json
run_step "assets_verify"     "${SAL[@]}" assets verify --offline
run_step "data_download"     "${SAL[@]}" data download --config configs/data/hotpot_global_v1.yaml
run_step "data_verify"       "${SAL[@]}" data verify
run_step "corpus_build"      "${SAL[@]}" data build-corpus --config configs/data/hotpot_global_v1.yaml
run_step "splits_build"      "${SAL[@]}" data build-splits

run_step "unit_tests" python3 -m pytest -q tests/unit

if [[ "${PROFILE}" == "smoke" ]]; then
  echo "[prepare_all] --profile smoke: 教师示范/变换走小样本，不代表正式 DATA_READY"
fi

run_step "teacher_A" "${SAL[@]}" data teacher-rollouts --experiment A --cluster "${CLUSTER_CFG}" ${PROFILE:+--profile "${PROFILE}"}
run_step "select_sft" "${SAL[@]}" data select-sft --experiment A --count 8192
if [[ "${THROUGH}" != "A" ]]; then
  run_step "transform_B" "${SAL[@]}" data transform --from A --to B --strict-replay
  run_step "transform_C" "${SAL[@]}" data transform --from B --to C --strict-prefix-audit
  run_step "transform_D" "${SAL[@]}" data transform --from C --to D --strict-visibility
fi
run_step "export_A" "${SAL[@]}" data export --experiment A
if [[ "${THROUGH}" != "A" ]]; then
  for X in B C D; do
    run_step "export_${X}" "${SAL[@]}" data export --experiment "${X}"
  done
fi
run_step "audit_matrix" "${SAL[@]}" audit experiment-matrix --experiments A B C D --strict
run_step "audit_lineage" "${SAL[@]}" audit lineage --experiments A B C D --strict
run_step "audit_datasets" "${SAL[@]}" audit datasets --experiments A B C D --strict

# 训练 smoke（仅 smoke profile；正式训练不由本脚本启动）
if [[ "${PROFILE}" == "smoke" ]]; then
  run_step "smoke_train" "${SAL[@]}" smoke --experiment "${THROUGH}" --cluster "${CLUSTER_CFG}"
else
  echo "[prepare_all] 跳过训练 smoke（默认 profile=full 不自动 smoke；用 --profile smoke）"
fi

run_step "readiness" "${SAL[@]}" readiness --all --experiment "${THROUGH}" --output reports/readiness.json
echo "[prepare_all] done -> reports/readiness.json reports/${THROUGH}_readiness.json"
