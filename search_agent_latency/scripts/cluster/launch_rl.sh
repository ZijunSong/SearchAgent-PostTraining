#!/usr/bin/env bash
# launch_rl.sh —— RL（GRPO）四节点启动（01 §8.2）。
# 同一 4×8 allocation：head 起 job-scoped Ray cluster；其余节点加入；head 跑唯一 driver。
# 禁止 ray stop --force 清理整机；只清理本次记录的 PID/process group/temp-dir。
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
export SAL_ROOT="${ROOT}"
export PYTHONPATH="${ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"

: "${SAL_NODE_RANK:?SAL_NODE_RANK must be set by launcher (0..3)}"
: "${SAL_HEAD_ADDR:?SAL_HEAD_ADDR must be set (real reachable head IP; NOT localhost)}"
: "${SAL_RESOLVED_CONFIG:?SAL_RESOLVED_CONFIG must be set by launcher}"
: "${SAL_NODES:=4}"
: "${SAL_GPUS_PER_NODE:=8}"
: "${SAL_RAY_PORT:=6379}"
: "${SAL_RAY_DASHBOARD_PORT:=8265}"
: "${SAL_RAY_NUM_CPUS:=0}"   # 0/空 = 不传 --num-cpus（ray 自动探测）；>0 才显式覆盖
: "${SAL_DRIVER_WAIT_SEC:=86400}"   # worker 等 driver 完成标记的总超时（24h）
[[ "${SAL_HEAD_ADDR}" == "localhost" || "${SAL_HEAD_ADDR}" == "127.0.0.1" ]] && {
  echo "[launch_rl] SAL_HEAD_ADDR must be a real reachable IP in multi-node config" >&2; exit 2; }

# ray start 的 --num-cpus 是显式资源覆盖：传 0 表示该节点 0 CPU，默认 num_cpus=1 的
# task/actor（reward/数据侧）会永远调度不出来。仅显式正数才传。
RAY_CPU_ARGS=()
if [[ "${SAL_RAY_NUM_CPUS}" =~ ^[0-9]+$ ]] && [ "${SAL_RAY_NUM_CPUS}" -gt 0 ]; then
  RAY_CPU_ARGS=(--num-cpus="${SAL_RAY_NUM_CPUS}")
fi

JOB_TAG="sal_rl_$(date +%Y%m%dT%H%M%S)_node${SAL_NODE_RANK}"
RAY_TMP="${TMPDIR:-/tmp}/${JOB_TAG}_ray"
LOG_DIR="${ROOT}/artifacts/runs/rl_logs/${JOB_TAG}"
mkdir -p "${RAY_TMP}" "${LOG_DIR}"
PID_FILE="${LOG_DIR}/owned_pids.txt"
: > "${PID_FILE}"
START_TS="$(date +%s)"

# driver 完成标记：必须跨节点同名且与时间戳无关。
# 旧实现 node0 touch `${JOB_TAG}_driver.done`（含 _node0），worker 等 `${JOB_TAG%_node*}_driver.done`
# （还含各自 date，节点间不一致）→ 名字永不匹配 → 训练结束后 worker 永久挂死。
# 优先 OUT/.stamps（CloudML entry 导出 OUT），否则按实验名落在共享 runs 目录。
SAL_EXPERIMENT="${SAL_EXPERIMENT:-A}"
if [ -n "${OUT:-}" ]; then
  mkdir -p "${OUT}/.stamps"
  DONE_MARKER="${SAL_RL_DONE_MARKER:-${OUT}/.stamps/rl_driver_done}"
else
  DONE_MARKER="${SAL_RL_DONE_MARKER:-${ROOT}/artifacts/runs/rl_logs/${SAL_EXPERIMENT}_driver.done}"
fi

wait_driver_done() {
  # 等待 marker 且要求其 mtime >= 本进程启动时刻（防上一次运行的陈旧标记让 worker 提前退出）。
  # 总超时（P1-6）：head 暴死（节点故障/OOM）时 marker 永不写，worker 不能无限挂到平台兜底。
  echo "[launch_rl] node${SAL_NODE_RANK} waiting for driver done marker: ${DONE_MARKER} (timeout ${SAL_DRIVER_WAIT_SEC}s)"
  local waited=0
  while true; do
    if [ -f "${DONE_MARKER}" ]; then
      local m
      m="$(stat -c %Y "${DONE_MARKER}" 2>/dev/null || echo 0)"
      [ "${m}" -ge "${START_TS}" ] && return 0
    fi
    sleep 10
    waited=$((waited + 10))
    if [ "${waited}" -ge "${SAL_DRIVER_WAIT_SEC}" ]; then
      echo "[launch_rl][FAIL] driver done marker not seen in ${SAL_DRIVER_WAIT_SEC}s; giving up" >&2
      return 1
    fi
  done
}

cleanup() {
  local rc=$?
  echo "[launch_rl] cleanup (rc=${rc}); owned pids only"
  if [[ -s "${PID_FILE}" ]]; then
    while read -r pid pgid; do
      kill -TERM "-${pgid}" 2>/dev/null || kill -TERM "${pid}" 2>/dev/null || true
    done < "${PID_FILE}"
  fi
  rm -rf "${RAY_TMP}" || true
  exit "${rc}"
}
trap cleanup EXIT INT TERM

start_head() {
  echo "[launch_rl] node0 starting Ray head at ${SAL_HEAD_ADDR}:${SAL_RAY_PORT}"
  set -m
  # --block：ray start 否则立即返回，$! 是秒退的 CLI 进程，PID_FILE 记的是死 PID，
  # cleanup 既杀不掉 raylet 又会 rm 掉活进程的 temp-dir（P1-6）。
  ray start --block --head \
    --node-ip-address="${SAL_HEAD_ADDR}" \
    --port="${SAL_RAY_PORT}" \
    --dashboard-port="${SAL_RAY_DASHBOARD_PORT}" \
    --num-gpus="${SAL_GPUS_PER_NODE}" \
    "${RAY_CPU_ARGS[@]}" \
    --temp-dir="${RAY_TMP}" \
    --include-dashboard=false \
    > "${LOG_DIR}/ray_head.log" 2>&1 &
  echo "$! $!" >> "${PID_FILE}"
  set +m
}

start_worker() {
  echo "[launch_rl] node${SAL_NODE_RANK} joining ${SAL_HEAD_ADDR}:${SAL_RAY_PORT}"
  set -m
  ray start --block --address="${SAL_HEAD_ADDR}:${SAL_RAY_PORT}" \
    --num-gpus="${SAL_GPUS_PER_NODE}" \
    "${RAY_CPU_ARGS[@]}" \
    --temp-dir="${RAY_TMP}" \
    > "${LOG_DIR}/ray_worker_node${SAL_NODE_RANK}.log" 2>&1 &
  echo "$! $!" >> "${PID_FILE}"
  set +m
}

wait_cluster_ready() {
  # 仅 head 执行：等待所有节点加入且 GPU 数够。
  # 用 ray API 而非解析 `ray status` 文本（P1-7：旧 awk 从不复位 Active 段、GPU 行首个数字
  # 常是节点 IP 的一段，>=32 恒真/永不真，就绪检查形同虚设且可能误杀）。
  [[ "${SAL_NODE_RANK}" != "0" ]] && return 0
  echo "[launch_rl] waiting for >= ${SAL_NODES} nodes / $((SAL_NODES * SAL_GPUS_PER_NODE)) GPUs"
  python3 - "${SAL_HEAD_ADDR}:${SAL_RAY_PORT}" "${SAL_NODES}" "$((SAL_NODES * SAL_GPUS_PER_NODE))" <<'PY'
import sys, time
import ray

addr, want_nodes, want_gpus = sys.argv[1], int(sys.argv[2]), float(sys.argv[3])
ray.init(address=addr, logging_level="ERROR", include_dashboard=False)
deadline = time.time() + 600
last = "no nodes yet"
while time.time() < deadline:
    nodes = [n for n in ray.nodes() if n.get("Alive")]
    gpus = sum(float((n.get("Resources") or {}).get("GPU", 0) or 0) for n in nodes)
    last = f"nodes={len(nodes)} gpus={gpus:g}"
    if len(nodes) >= want_nodes and gpus >= want_gpus:
        print(f"[launch_rl] cluster ready: {last}", flush=True)
        ray.shutdown()
        sys.exit(0)
    time.sleep(5)
print(f"[launch_rl][FAIL] cluster not ready in 600s: {last} (want nodes>={want_nodes} gpus>={want_gpus})", flush=True)
ray.shutdown()
sys.exit(1)
PY
}

run_driver() {
  # 只在 head 启动唯一 driver；ray_init.address 指向既有 cluster
  if [[ "${SAL_NODE_RANK}" != "0" ]]; then
    echo "[launch_rl] node${SAL_NODE_RANK} is a Ray worker; staying alive until job ends"
    # worker 保持存活至训练结束：等待 driver 侧共享完成标记（超时视为失败，P1-6）
    if wait_driver_done; then return 0; else return 1; fi
  fi
  SAL_RAY_ADDRESS="${SAL_HEAD_ADDR}:${SAL_RAY_PORT}" \
  SAL_DRIVER_LOG="${LOG_DIR}/driver.log" \
    python3 -m search_agent_latency.training.rl \
      --resolved-config "${SAL_RESOLVED_CONFIG}" \
      --ray-address "${SAL_HEAD_ADDR}:${SAL_RAY_PORT}" \
      --schedule "${CODE_ROOT:-${ROOT}}/artifacts/data/${SAL_EXPERIMENT:-A}/query_schedule.jsonl" \
      2>&1 | tee "${LOG_DIR}/driver.log"
  local rc=${PIPESTATUS[0]}
  touch "${DONE_MARKER}"
  if [[ ${rc} -ne 0 ]]; then
    echo "[launch_rl][FAIL] driver rc=${rc}; first exception and node logs in ${LOG_DIR}" >&2
    find "${ROOT}/artifacts/runs" -name "*.log" -newer "${LOG_DIR}" 2>/dev/null | head -50 > "${LOG_DIR}/related_logs.txt" || true
  fi
  return ${rc}
}

case "${SAL_NODE_RANK}" in
  0) start_head ;;
  *) start_worker ;;
esac
wait_cluster_ready
run_driver
echo "[launch_rl] finished on node${SAL_NODE_RANK}"
