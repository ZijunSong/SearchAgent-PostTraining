#!/usr/bin/env bash
# launch_sft_node.sh —— SFT 每节点启动脚本（01 §8.1）。
# Slurm srun 每节点调用一次（ntasks-per-node=1），内部 torchrun 8 workers；
# nnodes 取 SAL_NODES（entry 按 SAL_NNODES 注入，2 节点=16 卡 / 4 节点=32 卡）。
# 环境变量由 launcher 解析真实 Slurm/SSH 信息生成：SAL_NODE_RANK/SAL_MASTER_ADDR/SAL_MASTER_PORT/SAL_RESOLVED_CONFIG
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
export SAL_ROOT="${ROOT}"
export PYTHONPATH="${ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"

: "${SAL_NODE_RANK:?SAL_NODE_RANK must be set by launcher}"
: "${SAL_MASTER_ADDR:?SAL_MASTER_ADDR must be set by launcher}"
: "${SAL_MASTER_PORT:?SAL_MASTER_PORT must be set by launcher}"
: "${SAL_RESOLVED_CONFIG:?SAL_RESOLVED_CONFIG must be set by launcher}"
: "${SAL_NODES:=4}"
: "${SAL_GPUS_PER_NODE:=8}"

[[ -f "${SAL_RESOLVED_CONFIG}" ]] || { echo "resolved config not found: ${SAL_RESOLVED_CONFIG}" >&2; exit 2; }

# rank/world size 启动记录
START_LOG="${ROOT}/artifacts/runs/launch_records/sft_node${SAL_NODE_RANK}_$(date +%Y%m%dT%H%M%S).json"
mkdir -p "$(dirname "${START_LOG}")"
python3 - "$START_LOG" "${SAL_NODE_RANK}" "${SAL_MASTER_ADDR}" "${SAL_MASTER_PORT}" "${SAL_RESOLVED_CONFIG}" <<'PY'
import json, os, platform, sys
out, rank, addr, port, cfg = sys.argv[1:6]
json.dump({
    "role": "sft_node_launcher", "node_rank": int(rank), "world_size": int(os.environ.get("SAL_NODES", 4)) * int(os.environ.get("SAL_GPUS_PER_NODE", 8)),
    "master_addr": addr, "master_port": int(port), "resolved_config": cfg,
    "host": platform.node(), "cuda_visible": os.environ.get("CUDA_VISIBLE_DEVICES"),
}, open(out, "w"), indent=2)
print("launch record:", out)
PY

torchrun \
  --nnodes="${SAL_NODES}" \
  --nproc_per_node="${SAL_GPUS_PER_NODE}" \
  --node_rank="${SAL_NODE_RANK}" \
  --master_addr="${SAL_MASTER_ADDR}" \
  --master_port="${SAL_MASTER_PORT}" \
  -m search_agent_latency.training.sft \
  --resolved-config "${SAL_RESOLVED_CONFIG}"
