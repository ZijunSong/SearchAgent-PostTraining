#!/usr/bin/env bash
# sbatch_stage.sh —— 单个 Slurm allocation 内的阶段执行（srun 启动 4 个 launcher，不是 32 个 torchrun）。
# 用法（由 submit.sh 传入）: sbatch_stage.sh <experiment> <sft|rl> <seed> <cluster_cfg>
set -euo pipefail

EXPERIMENT="$1"
STAGE="$2"
SEED="$3"
CLUSTER_CFG="$4"
export SAL_EXPERIMENT="${EXPERIMENT}"   # launch_rl.sh 的 query_schedule 路径按此选实验

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
export SAL_ROOT="${ROOT}"
export PYTHONPATH="${ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"

: "${SLURM_JOB_NUM_NODES:?must run under sbatch}"
: "${SLURM_NODELIST:?SLURM_NODELIST missing}"
export SAL_NODES="${SLURM_JOB_NUM_NODES}"
export SAL_GPUS_PER_NODE="${SAL_GPUS_PER_NODE:-8}"

# 解析真实 head 地址（不硬编码网卡名）：解析真实主机名
HEAD_HOST="$(scontrol show hostnames "${SLURM_NODELIST}" | head -1)"
HEAD_ADDR="$(python3 - "${HEAD_HOST}" <<'PY'
import socket, sys
host = sys.argv[1]
try:
    infos = socket.getaddrinfo(host, None, socket.AF_INET, socket.SOCK_STREAM)
    print(infos[0][4][0])
except Exception as e:
    raise SystemExit(f"cannot resolve head host {host}: {e}")
PY
)"
export SAL_HEAD_ADDR="${HEAD_ADDR}"
export SAL_MASTER_ADDR="${HEAD_ADDR}"

# 端口探测：默认 29500 起，冲突则递增
PORT="$(python3 - <<'PY'
import socket
for p in range(29500, 29600):
    s = socket.socket()
    try:
        s.bind(("", p)); s.close(); print(p); break
    except OSError:
        s.close()
else:
    raise SystemExit("no free port in 29500..29599")
PY
)"
export SAL_MASTER_PORT="${PORT}"
export SAL_RAY_PORT="${SAL_RAY_PORT:-6379}"

# resolved 配置（同一份分发到共享路径）
OUT_ROOT="${ROOT}/artifacts/runs/${EXPERIMENT}/seed${SEED}"
RESOLVED="${OUT_ROOT}/resolved_${EXPERIMENT}.yaml"
mkdir -p "${OUT_ROOT}"
python3 -m search_agent_latency.cli train resolve --experiment "${EXPERIMENT}" --seed "${SEED}" --out "${RESOLVED}"
export SAL_RESOLVED_CONFIG="${RESOLVED}"

echo "[sbatch_stage] experiment=${EXPERIMENT} stage=${STAGE} seed=${SEED} head=${HEAD_ADDR} port=${PORT} nodes=${SAL_NODES}"

if [[ "${STAGE}" == "sft" ]]; then
  # srun 启动 4 个 launch_sft_node.sh（每节点 1 个 launcher / 8 workers）
  srun --ntasks="${SAL_NODES}" --ntasks-per-node=1 \
    "${SCRIPT_DIR}/launch_sft_node.sh"
else
  srun --ntasks="${SAL_NODES}" --ntasks-per-node=1 \
    "${SCRIPT_DIR}/launch_rl.sh"
fi
