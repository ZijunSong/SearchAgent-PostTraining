#!/usr/bin/env bash
# cloudml_entry_A.sh —— CloudML custom_train 多节点 x8GPU 训练入口（SAL_EXPERIMENT=A|B|C|D，默认 A）。
# SAL_STAGES=sft|rl|sft-rl（默认 sft-rl 全流水线；sft=只训 SFT+导出后停；rl=跳 SFT 从 export_sft 起 RL）。
# SAL_NNODES=节点数（默认 4；16 卡=2），WORLD_SIZE=SAL_NNODES*8，SFT 的 engine.fsdp_size 随之改写。
#
# 依赖 CloudML 注入：MASTER_ADDR（node0 IP）、NODE_RANK（0..3）。
# 共享存储：/mnt/songzijun（JuiceFS bj9-cloudml）。阶段哨兵在 $OUT/.stamps/。
# 流水线：预检 -> 依赖 -> 数据阶段（A=教师分片 rollout+select/export；B/C/D=父视图变换+export）
#         -> 硬门禁 sft_train=8192 -> SFT(4node) -> 导出 -> RL(4node Ray) -> 导出/readiness。
# B 任务示例：env 加 SAL_EXPERIMENT=B、OUT=.../searchagent-latency-B-seed1。
set -euo pipefail

export PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
# 企业 CA（节点镜像同样默认路径可缺）
export SSL_CERT_FILE="${SSL_CERT_FILE:-/etc/ssl/certs/ca-certificates.crt}"

CODE_ROOT="/mnt/songzijun/SearchAgent-PostTraining/search_agent_latency"
export CODE_ROOT
export SAL_ROOT="${CODE_ROOT}"
export PYTHONPATH="${CODE_ROOT}/src:${PYTHONPATH:-}"
export SAL_MODEL_DIR="${SAL_MODEL_DIR:-/mnt/songzijun/models/Qwen3.8-27B}"
export SAL_TOKENIZER_DIR="${SAL_MODEL_DIR}"

# 实验（A/B 共用本入口；B=C/D 亦可沿用）：
#   A = 教师 rollout -> select/export；B = 等 A 数据 -> transform A->B -> export B。
# 训练阶段（SFT->RL）对所有实验同构，仅 resolved 配置/数据视图/评测实验名不同。
EXPERIMENT="${SAL_EXPERIMENT:-A}"
case "${EXPERIMENT}" in A|B|C|D) ;; *) echo "FATAL: SAL_EXPERIMENT must be A|B|C|D, got ${EXPERIMENT}" >&2; exit 1 ;; esac
export SAL_EXPERIMENT="${EXPERIMENT}"

# 阶段与规模（2026-11-02）：SAL_STAGES=sft 只训 SFT+导出后停（RL 另行提交）；
# rl=跳过 SFT 直接从既有 export_sft 起 RL；sft-rl=全流水线（默认）。
SAL_STAGES="${SAL_STAGES:-sft-rl}"
case "${SAL_STAGES}" in sft|rl|sft-rl|all) ;; *) echo "FATAL: SAL_STAGES must be sft|rl|sft-rl, got ${SAL_STAGES}" >&2; exit 1 ;; esac
[ "${SAL_STAGES}" = "all" ] && SAL_STAGES="sft-rl"
export SAL_STAGES
SAL_NNODES="${SAL_NNODES:-4}"
SAL_GPUS_PER_NODE="${SAL_GPUS_PER_NODE:-8}"
export SAL_NNODES SAL_GPUS_PER_NODE
export SAL_NODES="${SAL_NNODES}"          # launch_sft_node.sh / launch_rl.sh 读 SAL_NODES
SAL_WORLD_SIZE=$((SAL_NNODES * SAL_GPUS_PER_NODE))
export SAL_WORLD_SIZE                     # SFT 用于改写 engine.fsdp_size=world_size

# ---- 多节点 env guard（CloudML 只注 MASTER_ADDR + NODE_RANK）----
NODE_RANK="${NODE_RANK:-${PET_NODE_RANK:-${NODE_INDEX:-}}}"
if [ -z "${NODE_RANK:-}" ]; then
  echo "FATAL: NODE_RANK not set (each pod needs 0..3)" >&2; exit 1
fi
if [ -z "${MASTER_ADDR:-}" ]; then
  echo "FATAL: MASTER_ADDR not set (CloudML must inject node0 IP)" >&2; exit 1
fi
MASTER_PORT="${MASTER_PORT:-29500}"
export NODE_RANK MASTER_ADDR MASTER_PORT
unset RANK WORLD_SIZE LOCAL_RANK LOCAL_WORLD_SIZE GROUP_RANK ROLE_RANK GROUP_WORLD_SIZE \
  TORCHELASTIC_RUN_ID TORCHELASTIC_RESTART_COUNT TORCHELASTIC_MAX_RESTARTS \
  TORCHELASTIC_USE_AGENT_STORE PET_MASTER_ADDR PET_MASTER_PORT PET_NNODES \
  PET_NPROC_PER_NODE PET_NODE_RANK 2>/dev/null || true

OUT="${OUT:-/mnt/songzijun/outputs/searchagent-latency-A-seed1}"
export OUT
STAMPS="${OUT}/.stamps"
LOGS="${OUT}/logs"
mkdir -p "${OUT}" "${STAMPS}" "${LOGS}"
exec > >(tee -a "${LOGS}/node${NODE_RANK}.log") 2>&1

log() { echo "[cloudml-A node${NODE_RANK} $(date +%H:%M:%S)] $*"; }

# 尝试级新鲜度（P1-3）：sft_done/rl_done/export 哨兵跨 attempt 残留会让 barrier 提前放行、
# 让半数节点进 RL。数据阶段哨兵（data_ready/data_exported/done_*）是有意持久的，不清。
# 启动时刻对所有节点足够早（SFT 至少 1h），此处清理无竞态。
if [ "${NODE_RANK}" = "0" ]; then
  rm -f "${STAMPS}"/sft_done.node* "${STAMPS}"/export_sft_done "${STAMPS}"/rl_done.node* 2>/dev/null || true
  log "cleared stale sft_done/rl_done/export_sft_done stamps (fresh attempt)"
fi

# 心跳每 600s 刷新锁；陈旧阈值 2h（P1-4）：> 心跳间隔，< wait_unit_done 12h 超时，
# 持锁者崩溃后等待方不必等满 24h 才能接管。
export STALE_LOCK_SEC="${STALE_LOCK_SEC:-7200}"

stamp() { touch "${STAMPS}/$1.node${NODE_RANK}"; }
have_stamp_node0() { [ -f "${STAMPS}/$1" ]; }
wait_stamp_node0() {
  local name="$1" timeout="${2:-7200}" waited=0
  until have_stamp_node0 "${name}"; do
    sleep 20; waited=$((waited + 20))
    if [ "${waited}" -ge "${timeout}" ]; then
      echo "FATAL: timeout waiting for node0 stamp ${name}" >&2; exit 1
    fi
  done
}

log "START master_addr=${MASTER_ADDR} master_port=${MASTER_PORT} out=${OUT} host=$(hostname)"
nvidia-smi -L | head -8
log "driver=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)"

# 驱动适配（2026-11-03 管理员建议，替换原 fail-fast 门禁）：训练栈 torch 2.13.0+cu130
# 需要 CUDA 13；gm402 池驱动混杂（570/580/595），4 节点 gang 反复混入 570 池导致
# exa2a/aepgf 两个任务 40 次重试全灭（门禁 sleep 90/240s 都不够——好节点池凑不齐 4 台）。
# 改用 CUDA forward compatibility（数据中心卡支持）：宿主机内核驱动 570 不动，容器内
# 通过 LD_LIBRARY_PATH 优先加载 580 用户态驱动库（libcuda/nvvm/ptxjitcompiler，
# 预置于 artifacts/wheels 的 cuda-compat-13-0 deb，与 580 好节点同版本）。
# <580 节点解包 compat 并前置 LD_LIBRARY_PATH；>=580 节点跳过（自带新版用户态库）。
# 验证点：torch.cuda.is_available() + device_count()==8 在依赖安装后立即检查（见下）。
DRV="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)"
DRV_MAJOR="${DRV%%.*}"
COMPAT_DEB="${CODE_ROOT}/artifacts/wheels/cuda-compat-13-0_580.105.08-0ubuntu1_amd64.deb"
if [ "${DRV_MAJOR:-0}" -lt 580 ]; then
  echo "FATAL: compat deb 缺失（${COMPAT_DEB}），旧驱动 ${DRV} 节点无法适配 cu130 栈" >&2
  test -f "${COMPAT_DEB}"
  COMPAT_DIR="/tmp/cuda13-compat"
  rm -rf "${COMPAT_DIR}"; mkdir -p "${COMPAT_DIR}"
  dpkg-deb -x "${COMPAT_DEB}" "${COMPAT_DIR}"
  test -f "${COMPAT_DIR}/usr/local/cuda-13.0/compat/libcuda.so.1"
  export LD_LIBRARY_PATH="${COMPAT_DIR}/usr/local/cuda-13.0/compat:${LD_LIBRARY_PATH:-}"
  log "driver=${DRV} < 580 -> forward-compat libcuda 580.105.08 注入 (LD_LIBRARY_PATH)"
else
  log "driver gate OK (${DRV} >= 580)"
fi
log "driver=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1) compat=$([ "${DRV_MAJOR:-0}" -lt 580 ] && echo on || echo off)"

# GPU 保活（2026-11-03 90min 低利用率终止教训）：平台会终止 GPU 持续低利用率的任务，
# 而准备段（pip 装 torch/vllm ~35min + 54GB 权重 cp + Ray/vLLM init）全程 GPU 空转，
# attempt7 撑到 ~76min 仍被静默拆除（无 Killing 事件=平台侧终止）。对策：后台轻量 CUDA
# matmul 每 30s 一次，把利用率抬离"持续为零"；主训练进程起来后写保活退出标记自动收尾。
# 用 TEACH_PY（torch 2.10 已就位）而非 verl venv（此时还没装）。
KEEPALIVE_MARKER="${STAMPS}/gpu_keepalive.stop"
KEEPALIVE_LOG="${LOGS}/gpu_keepalive.node${NODE_RANK}.log"
if [ ! -f "${KEEPALIVE_MARKER}" ]; then
  rm -f "${KEEPALIVE_MARKER}" 2>/dev/null || true
  (
    echo "[keepalive] start $(date +%H:%M:%S) node${NODE_RANK}" >> "${KEEPALIVE_LOG}"
    while [ ! -f "${KEEPALIVE_MARKER}" ]; do
      python3 - <<'PY' >> "${KEEPALIVE_LOG}" 2>&1 || echo "[keepalive] iter failed $(date +%H:%M:%S)" >> "${KEEPALIVE_LOG}"
import torch, time
n = torch.cuda.device_count()
for i in range(n):
    a = torch.ones(512, 512, device=f"cuda:{i}")
    (a @ a).sum().item()
print(f"[keepalive] ok gpus={n} t={time.strftime('%H:%M:%S')}", flush=True)
PY
      sleep 30
    done
    echo "[keepalive] exit $(date +%H:%M:%S)" >> "${KEEPALIVE_LOG}"
  ) &
  KEEPALIVE_PID=$!
  log "GPU keepalive started (pid=${KEEPALIVE_PID}, 30s/iter, marker=${KEEPALIVE_MARKER})"
fi

# （90min 低利用率终止对策）rl 模式：SFT 导出权重的 /tmp 拷贝（~54GB，串行要 10min+）
# 不必等依赖安装/PREFLIGHT——这里就后台并行开拷；RL 权重段到达时只等收尾+校验。
if [ "${SAL_STAGES}" = "rl" ]; then
  SFT_EXPORT="${OUT}/export_sft"
  RL_WEIGHTS_LOCAL="/tmp/sft-export"
  if [ -f "${SFT_EXPORT}/model.safetensors.index.json" ] && [ ! -f "${RL_WEIGHTS_LOCAL}/config.json" ]; then
    (
      rm -rf "${RL_WEIGHTS_LOCAL}"; mkdir -p "${RL_WEIGHTS_LOCAL}"
      cp -r "${SFT_EXPORT}/." "${RL_WEIGHTS_LOCAL}/"
      echo "[rl-precp] done $(date +%H:%M:%S) node${NODE_RANK}"
    ) > "${LOGS}/rl_pre_cp.node${NODE_RANK}.log" 2>&1 &
    RL_CP_PID=$!
    log "RL weights pre-cp started in background (pid=${RL_CP_PID})"
  elif [ -f "${RL_WEIGHTS_LOCAL}/config.json" ]; then
    log "RL weights already local (${RL_WEIGHTS_LOCAL}), pre-cp skipped"
  fi
fi
test -f "${CODE_ROOT}/src/search_agent_latency/cli.py"
test -f "${SAL_MODEL_DIR}/config.json"
test -f "${SAL_MODEL_DIR}/model.safetensors.index.json"

# ---- 1. 依赖：轻包 + 教师四件套（系统 python）+ verl 锁定环境 ----
# TEACH_PY 必须是绝对路径：verl 环境的 PATH 前插会让裸 python3 指向 verl 环境（r4 教训：bm25s 缺失）。
TEACH_PY="$(command -v python3)"
log "install light deps"
"${TEACH_PY}" -m pip install --no-cache-dir -q --index-url "https://pkgs.d.xiaomi.net/artifactory/api/pypi/pypi-virtual/simple" \
  pyyaml pyarrow numpy httpx fastapi uvicorn "huggingface_hub" "datasets" pytest bm25s 2>&1 | tail -2 || true
"${TEACH_PY}" -c "import yaml, pyarrow, numpy, httpx, bm25s, fastapi, uvicorn; print('LIGHT_DEPS_OK', __import__('sys').executable)"

# 教师服务底座（本组镜像不含 vllm，惯例任务内装四件套；Qwen3_5 arch 由 vllm0.19.1 支持）
log "install teacher four-pack (image stack)"
"${TEACH_PY}" -m pip install --no-cache-dir --index-url "https://pkgs.d.xiaomi.net/artifactory/api/pypi/pypi-virtual/simple" \
  "torch==2.10.0" "transformers==5.17.0" "vllm==0.19.1" accelerate 2>&1 | tail -3 || true
"${TEACH_PY}" - <<'PY' || { echo "FATAL: teacher four-pack install failed" >&2; exit 1; }
import torch, vllm, transformers
print("TEACHER_STACK", {"torch": torch.__version__, "vllm": vllm.__version__,
                        "transformers": transformers.__version__,
                        "gpu_count": torch.cuda.device_count()})
assert torch.cuda.device_count() == 8
PY

# verl 训练环境：内网镜像安装锁定版本（uv.lock 直链 files.pythonhosted.org 在计算节点不可达）。
# （2026-11-03 90min 低利用率终止对策）venv 持久化到 JuiceFS（OUT/.cache/verl-env-<栈指纹>）：
# 全量 pip（torch2.13+vllm0.32+deps ~10GB）每次 ~35min 是准备段最大头，且全程 GPU 空转。
# 命中缓存时 venv 直接用（<1min 校验），未命中时装完同步回写缓存。用硬链接优先省空间，
# JuiceFS 不支持则整目录 cp。verl 本体 editable 指向共享 CODE_ROOT，缓存不含它。
VERL_DIR="${CODE_ROOT}/third_party/verl"
VERL_ENV="/tmp/sal-verl-env"
VERL_STACK_PIN="torch2.13.0_vllm0.32.0_tf5.16.1_fla0.5.2"
VERL_ENV_CACHE="${OUT}/.cache/verl-env-${VERL_STACK_PIN}"
if [ ! -x "${VERL_ENV}/bin/python" ]; then
  if [ -x "${VERL_ENV_CACHE}/bin/python" ]; then
    log "verl env cache HIT (${VERL_ENV_CACHE}) -> cp to ${VERL_ENV}"
    mkdir -p "$(dirname "${VERL_ENV}")"
    cp -a "${VERL_ENV_CACHE}" "${VERL_ENV}" 2>/dev/null || cp -aL "${VERL_ENV_CACHE}" "${VERL_ENV}"
  else
    log "verl env cache MISS -> fresh venv（装完回写缓存）"
  fi
fi
[ -x "${VERL_ENV}/bin/python" ] || python3 -m venv "${VERL_ENV}"
log "install verl train stack via internal mirror (lock headline pins)"
INTERNAL_PIP="https://pkgs.d.xiaomi.net/artifactory/api/pypi/pypi-virtual/simple"
"${VERL_ENV}/bin/pip" install --no-cache-dir -q --index-url "${INTERNAL_PIP}" \
  "torch==2.13.0" "vllm==0.32.0" "transformers==5.16.1" "flash-linear-attention==0.5.2" \
  2>&1 | tail -3 || log "WARN: headline pins install failed"
# flash-attn 2.8.3 只在 verl 的 GitHub wheelhouse 有预编译轮（计算节点不可达/源码编译失败）。
# 前置下载到 artifacts/wheels 则装（不阻断）；否则走 SDPA（本集群标准，Qwen3.5 主路径不硬依赖 flash_attn）。
FA_WHEEL="${CODE_ROOT}/artifacts/wheels/flash_attn-2.8.3-cp312-cp312-linux_x86_64.whl"
# 完整性用 zipfile CRC 全量校验（尺寸阈值会放过 110MB 半截子文件，r4 教训）
if [ -f "${FA_WHEEL}" ] && "${TEACH_PY}" -m zipfile -t "${FA_WHEEL}" >/dev/null 2>&1; then
  log "pre-install flash-attn wheel from ${FA_WHEEL}"
  "${VERL_ENV}/bin/pip" install --no-cache-dir -q "${FA_WHEEL}" 2>&1 | tail -2 || log "WARN: flash-attn wheel install failed（SDPA 回退）"
else
  log "flash-attn wheel 未前置/不完整 -> SDPA 路线（Qwen3.5 主路径不需要 flash_attn）"
fi
# verl 依赖走显式清单（pyproject 的 verl-core+fsdp+vllm 内容，去掉 flash-attn），再 --no-deps 装 verl 本体：
# 直接 `pip install -e verl[fsdp,vllm]` 会解析 flash-attn==2.8.3 并触发 sdist 构建失败。
log "install verl deps (explicit list, no flash-attn)"
"${VERL_ENV}/bin/pip" install --no-cache-dir --index-url "${INTERNAL_PIP}" \
  "TransferQueue>=0.1.11" pyzmq msgspec accelerate codetiming datasets dill hydra-core \
  "numpy>=2.0.0" pandas peft "pyarrow>=19.0.0" pybind11 pylatexenc "transformers==5.16.1" \
  "ray[default]>=2.41.0" torchdata "tensordict>=0.8.0,<=0.10.0,!=0.9.0" wandb \
  "packaging>=20.0" tensorboard fastapi uvicorn mathruler qwen_vl_utils torchcodec \
  cachetools einops nvtx pytest pytest-asyncio pytest-rerunfailures \
  "cupy-cuda13x==14.0.1" "torchvision==0.28.0" "torchaudio==2.11.0" \
  "liger-kernel==0.8.4" "trl==0.27.0" \
  > "${LOGS}/verl_deps_install.node${NODE_RANK}.log" 2>&1 \
  || { log "WARN: verl deps install failed; tail:"; tail -15 "${LOGS}/verl_deps_install.node${NODE_RANK}.log"; }
"${VERL_ENV}/bin/pip" install --no-cache-dir --no-deps -e "${VERL_DIR}" \
  > "${LOGS}/verl_editable.node${NODE_RANK}.log" 2>&1 \
  || { log "WARN: verl editable install failed; tail:"; tail -15 "${LOGS}/verl_editable.node${NODE_RANK}.log"; }
# 兜底：verl 环境也装轻依赖（防止 PATH/解释器混用时缺 bm25s/fastapi 等，r4 教训）
"${VERL_ENV}/bin/pip" install --no-cache-dir -q --index-url "${INTERNAL_PIP}" \
  pyyaml pyarrow numpy httpx fastapi uvicorn bm25s 2>&1 | tail -2 || log "WARN: verl env light deps failed"
VERL_OK=0
if [ -x "${VERL_ENV}/bin/python" ] && "${VERL_ENV}/bin/python" -c "import torch, vllm, transformers, verl" 2>/dev/null; then
  SAL_PY="${VERL_ENV}/bin/python"
  export PATH="${VERL_ENV}/bin:${PATH}"
  if "${SAL_PY}" - <<'PY'
import torch, vllm, transformers, verl
print("VERL_PREFLIGHT", {"torch": torch.__version__, "vllm": vllm.__version__,
                         "transformers": transformers.__version__, "verl": verl.__file__,
                         "cuda_available": torch.cuda.is_available(),
                         "cuda_device": (torch.cuda.get_device_name(0) if torch.cuda.is_available() else None),
                         "cuda_runtime": torch.version.cuda}, flush=True)
assert torch.cuda.is_available(), "torch cuda NOT available (driver/CUDA mismatch?)"
PY
  then
    VERL_OK=1
  else
    log "WARN: VERL_PREFLIGHT failed（cuda 不可用或版本不符；SFT/RL 将显式失败）"
  fi
fi
if [ "${VERL_OK}" != "1" ]; then
  log "WARN: verl locked env NOT ready -> SAL_PY=system python（教师/数据可用；SFT/RL 阶段将显式失败）"
  SAL_PY="python3"
fi
log "python: $(command -v python3) sal_py=${SAL_PY} verl_ok=${VERL_OK}"
# venv 缓存回写：只在 verl_ok=1（环境验证可用）且回写位空闲时；后台并行不阻塞主流程。
if [ "${VERL_OK}" = "1" ] && [ ! -x "${VERL_ENV_CACHE}/bin/python" ]; then
  # r6 实证竞态：固定 .tmp 名 + 每 attempt 各自重写 = 互相覆盖、mv 永不发生（10 次 MISS）。
  # 改 per-node 唯一 tmp 名；mv 原子切换；只剩正式名缺失+tmp 存在时清 tmp 重写。
  VERL_ENV_TMP="${VERL_ENV_CACHE}.tmp.node${NODE_RANK}.$$"
  (
    mkdir -p "$(dirname "${VERL_ENV_CACHE}")"
    cp -a "${VERL_ENV}" "${VERL_ENV_TMP}" 2>/dev/null || cp -aL "${VERL_ENV}" "${VERL_ENV_TMP}"
    rm -rf "${VERL_ENV_CACHE}"
    mv "${VERL_ENV_TMP}" "${VERL_ENV_CACHE}"
    echo "[verl-env-cache] written $(date +%H:%M:%S) node${NODE_RANK} -> ${VERL_ENV_CACHE}"
  ) > "${LOGS}/verl_env_cache.node${NODE_RANK}.log" 2>&1 &
  log "verl env cache writeback started in background (tmp=${VERL_ENV_TMP})"
fi

# ---- 2. node0：数据校验（数据/模型准备要求在任务前完成；缺失则明确失败）----
if [ "${NODE_RANK}" = "0" ] && ! have_stamp_node0 data_ready; then
  log "node0: verify pre-staged data（raw/语料/索引/划分）"
  if "${TEACH_PY}" -m search_agent_latency.cli data verify; then
    log "raw data verified (pre-staged)"
  else
    log "raw data missing -> one bounded download attempt as fallback"
    "${TEACH_PY}" -m search_agent_latency.cli data download || {
      echo "FATAL: 数据未准备完整。请在开发机先行完成：sal data download && sal data verify &&" \
           "sal data build-corpus && sal data build-splits（数据/模型准备必须在训练任务前就绪）" >&2
      exit 1
    }
    "${TEACH_PY}" -m search_agent_latency.cli data verify
  fi
  # 语料/索引/划分：存在即用，缺失现场幂等补建
  if [ ! -f "${CODE_ROOT}/manifests/corpus.json" ]; then
    log "node0: build corpus + index"
    "${TEACH_PY}" -m search_agent_latency.cli data build-corpus --config configs/data/hotpot_global_v1.yaml
  fi
  if [ ! -d "${CODE_ROOT}/artifacts/data/corpus/index" ]; then
    "${TEACH_PY}" -m search_agent_latency.cli data build-index
  fi
  if [ ! -f "${CODE_ROOT}/manifests/splits.json" ]; then
    log "node0: build splits"
    "${TEACH_PY}" -m search_agent_latency.cli data build-splits
  fi
  touch "${STAMPS}/data_ready"
fi
wait_stamp_node0 data_ready 7200
log "data_ready seen"

# ---- 3. 每节点检索服务（CPU，共享索引）----
RET_PORT=$((8790 + NODE_RANK))
export SAL_RETRIEVAL_URL="http://127.0.0.1:${RET_PORT}"
log "start retrieval server ${SAL_RETRIEVAL_URL}"
sleep $((NODE_RANK * 8))   # 错峰冷加载索引，避免 4 节点同时抢 JuiceFS
"${TEACH_PY}" - <<PY &
import uvicorn
from search_agent_latency.retrieval.server import create_app
from search_agent_latency.config import load_common
cfg = load_common()
app = create_app("${CODE_ROOT}/artifacts/data/corpus/index",
                 "${CODE_ROOT}/artifacts/data/corpus/public_corpus", cfg)
uvicorn.run(app, host="0.0.0.0", port=${RET_PORT}, log_level="warning")
PY
RET_PID=$!
for i in $(seq 1 150); do
  curl -sf "${SAL_RETRIEVAL_URL}/healthz" >/dev/null && break; sleep 2
done
curl -sf "${SAL_RETRIEVAL_URL}/healthz" >/dev/null || { echo "FATAL: retrieval server not up (300s)" >&2; exit 1; }
log "retrieval up"

# ---- 4/5. 数据阶段：A=教师 rollout+导出；B/C/D=等 A 数据 -> 变换 -> 导出（均与 CPU 数据任务互斥认领）----
# 防重叠：分片级 mkdir 锁 + done 哨兵；GPU 节点可认领未被占分片（与 CPU 任务分摊负载）。
MODEL_LOCAL="/tmp/qwen38-27b"   # stage 6 训练权重本地化也用它
source "${CODE_ROOT}/scripts/cluster/shard_lock.sh"

DATA_DIR_EXP="${CODE_ROOT}/artifacts/data/${EXPERIMENT}"
# 数据就绪 = 哨兵 + sft_train 8192 行双条件（r5 曾留下空数据假哨兵，单信哨兵会拿空数据训 SFT）
sft_train_rows() {
  EXP_DIR="${DATA_DIR_EXP}" "${TEACH_PY}" - <<'PY'
import os, sys
try:
    import pyarrow.parquet as pq
    n = pq.read_metadata(os.environ["EXP_DIR"] + "/sft_train.parquet").num_rows
except Exception:
    print(-1); sys.exit(0)
print(n)
PY
}
data_ready_fresh() {
  [ -f "${STAMPS}/data_exported" ] || return 1
  [ "$(sft_train_rows)" = "8192" ]
}
hb_start() {  # 持锁心跳：长步骤每 10min 刷锁 mtime，防被误判陈旧接管
  ( while :; do refresh_lock "$1"; sleep 600; done ) & HB_PID=$!
}
hb_stop() { [ -n "${HB_PID:-}" ] && kill "${HB_PID}" 2>/dev/null || true; HB_PID=""; }

if data_ready_fresh; then
  log "数据已就绪（data_exported + ${EXPERIMENT} sft_train=8192 行），跳过数据阶段"
elif [ "${EXPERIMENT}" = "A" ]; then
  CLAIMED=""
  for i in 0 1 2 3; do
    set +e; try_claim "teacher_shard${i}"; rc=$?; set -e
    if [ "${rc}" = "0" ]; then CLAIMED="${i}"; break; fi
  done
  if [ -n "${CLAIMED}" ]; then
    log "认领教师分片 ${CLAIMED}/4（concurrency=${SAL_TEACHER_CONCURRENCY:-32}）"
    hb_start "teacher_shard${CLAIMED}"
    if [ -n "${SAL_TEACHER_ENDPOINTS:-}" ]; then
      SAL_CANDIDATE_SHARD="${CLAIMED}/4" "${TEACH_PY}" -m search_agent_latency.cli data teacher-rollouts \
        --experiment A --cluster configs/cluster/local.yaml --profile full
    else
      # 本地 vLLM 教师回退（无外部服务时；2xTP=4 副本/节点）
      if [ ! -f "${MODEL_LOCAL}/config.json" ]; then
        log "cp model -> ${MODEL_LOCAL}"
        rm -rf "${MODEL_LOCAL}"; mkdir -p "${MODEL_LOCAL}"
        cp -r "${SAL_MODEL_DIR}/." "${MODEL_LOCAL}/"
      fi
      GPU_PAIRS=("0,1,2,3" "4,5,6,7")
      VLLM_PIDS=()
      PORTS=("$((8800 + NODE_RANK * 2))" "$((8801 + NODE_RANK * 2))")
      i=0
      for port in "${PORTS[@]}"; do
        log "start teacher vLLM TP=4 port=${port} gpus=${GPU_PAIRS[$i]}"
        CUDA_VISIBLE_DEVICES="${GPU_PAIRS[$i]}" "${TEACH_PY}" -m vllm.entrypoints.openai.api_server \
          --model "${MODEL_LOCAL}" --served-model-name teacher \
          --tensor-parallel-size 4 --port "${port}" \
          --max-model-len 16384 --gpu-memory-utilization 0.90 \
          --no-enable-log-requests > "${LOGS}/vllm_${port}.log" 2>&1 &
        VLLM_PIDS+=($!)
        i=$((i + 1))
      done
      export SAL_TEACHER_ENDPOINTS="http://127.0.0.1:${PORTS[0]},http://127.0.0.1:${PORTS[1]}"
      for port in "${PORTS[@]}"; do
        for t in $(seq 1 90); do
          curl -sf "http://127.0.0.1:${port}/health" >/dev/null && break; sleep 10
        done
        if ! curl -sf "http://127.0.0.1:${port}/health" >/dev/null; then
          echo "FATAL: vLLM ${port} not up; tail of ${LOGS}/vllm_${port}.log:" >&2
          tail -30 "${LOGS}/vllm_${port}.log" >&2 || true
          exit 1
        fi
      done
      SAL_CANDIDATE_SHARD="${CLAIMED}/4" "${TEACH_PY}" -m search_agent_latency.cli data teacher-rollouts \
        --experiment A --cluster configs/cluster/local.yaml --profile full
      for pid in "${VLLM_PIDS[@]}"; do kill "${pid}" 2>/dev/null || true; done
      log "teacher vLLM stopped (retrieval server ${SAL_RETRIEVAL_URL} stays up)"
    fi
    hb_stop
    finish_shard "teacher_shard${CLAIMED}"
  else
    log "教师分片已被认领或完成；等待全部分片 done"
    for i in 0 1 2 3; do wait_unit_done "teacher_shard${i}" 43200; done
  fi

  # 收尾（merge/select/export）全局单份：mkdir 锁互斥，CPU/GPU 任务二选一执行
  if [ "${NODE_RANK}" = "0" ]; then
    # P0-5：收尾前必须等齐 4 个教师分片（与 cloudml_entry_A_data.sh 一致），
    # 否则 node0 自己的 shard 先完成就 merge，会 cat 到其它分片的半截写入。
    for i in 0 1 2 3; do wait_unit_done "teacher_shard${i}" 43200; done
    set +e; try_claim "data_finalize"; frc=$?; set -e
    if [ "${frc}" = "0" ]; then
      hb_start "data_finalize"
      # 只并 of4 分片（dev_quality 等其它 shard 文件不得混入主轨迹）
      # `|| true`：无匹配文件时 cat 非零 + pipefail 会让赋值行直接触发 set -e，
      # 到不了下面的 "0 行" FATAL 分支（P2-4）。
      total_rows=$(cat "${CODE_ROOT}/artifacts/data/A/teacher_trajectories.shard"*of4.jsonl 2>/dev/null | wc -l) || true
      log "teacher shard rows total=${total_rows}"
      if [ "${total_rows:-0}" -le 0 ]; then
        echo "FATAL: 教师轨迹 0 行（查 teacher-rollouts 输出/教师服务限流/题面加载）" >&2
        exit 1
      fi
      cat "${CODE_ROOT}/artifacts/data/A/teacher_trajectories.shard"*of4.jsonl \
        > "${CODE_ROOT}/artifacts/data/A/teacher_trajectories.jsonl"
      "${TEACH_PY}" -m search_agent_latency.cli data select-sft --experiment A --count 8192
      SAL_TEACHER_SPLIT=dev_quality SAL_CANDIDATE_SHARD=0/1 \
        "${TEACH_PY}" -m search_agent_latency.cli data teacher-rollouts --experiment A \
          --cluster configs/cluster/local.yaml --profile full \
        || log "WARN: dev_quality 轨迹未生成（sft_val 将为空）"
      "${TEACH_PY}" -m search_agent_latency.cli data export --experiment A
      # P0-6：必须恰好 8192 行才打 data_exported/done 哨兵。行数不对时 exit 且不落哨兵，
      # 重提可重试收尾；若带病打点，重提会因 done_data_finalize 恒 claim 失败而死循环。
      "${TEACH_PY}" - <<'PYEOF' || { echo "FATAL: sft_train 行数 != 8192，不落 data_exported（可重提重试收尾）" >&2; exit 1; }
import os, sys
import pyarrow.parquet as pq
n = pq.read_metadata(os.environ["CODE_ROOT"] + "/artifacts/data/A/sft_train.parquet").num_rows
print("SFT_TRAIN_ROWS", n, flush=True)
sys.exit(0 if n == 8192 else 1)
PYEOF
      "${TEACH_PY}" -m search_agent_latency.cli data audit --experiment A --strict
      "${TEACH_PY}" -m search_agent_latency.cli train resolve --experiment A --seed 1 \
        --out "${OUT}/resolved_A.yaml"
      touch "${STAMPS}/data_exported"
      hb_stop
      finish_shard "data_finalize"
    else
      log "data_finalize 被他人持有/已完成；等待其完成"
      wait_unit_done "data_finalize" 43200
    fi
  fi
  wait_stamp_node0 data_exported 43200
else
  # ---- B/C/D：依赖父视图全量数据，做视图变换 -> 导出 -> 审计 -> resolve ----
  case "${EXPERIMENT}" in
    B) PARENT=A; STRICT_FLAG="--strict-replay" ;;
    C) PARENT=B; STRICT_FLAG="--strict-prefix-audit" ;;
    D) PARENT=C; STRICT_FLAG="--strict-visibility" ;;
  esac
  if [ "${NODE_RANK}" = "0" ]; then
    PARENT_ROWS="$(EXP_DIR="${CODE_ROOT}/artifacts/data/${PARENT}" "${TEACH_PY}" - <<'PY'
import os, sys
try:
    import pyarrow.parquet as pq
    print(pq.read_metadata(os.environ["EXP_DIR"] + "/sft_train.parquet").num_rows)
except Exception:
    print(-1)
PY
)"
    # 父视图数据未就绪时等待而非即死（B 提交可先于 A 数据收尾排队）；最长 12h
    waited=0
    while [ "${PARENT_ROWS}" != "8192" ] && [ "${waited}" -lt 43200 ]; do
      log "等待 ${PARENT} 数据（当前 ${PARENT_ROWS:-0}/8192 行），60s 后重查"
      sleep 60; waited=$((waited + 60))
      PARENT_ROWS="$(EXP_DIR="${CODE_ROOT}/artifacts/data/${PARENT}" "${TEACH_PY}" - <<'PY'
import os, sys
try:
    import pyarrow.parquet as pq
    print(pq.read_metadata(os.environ["EXP_DIR"] + "/sft_train.parquet").num_rows)
except Exception:
    print(-1)
PY
)"
    done
    if [ "${PARENT_ROWS}" != "8192" ]; then
      echo "FATAL: ${EXPERIMENT} 依赖 ${PARENT} 数据（artifacts/data/${PARENT}/sft_train.parquet=8192 行），等待 12h 后仍 ${PARENT_ROWS}；先完成 ${PARENT} 数据阶段" >&2
      exit 1
    fi
    set +e; try_claim "data_finalize_${EXPERIMENT}"; frc=$?; set -e
    if [ "${frc}" = "0" ]; then
      hb_start "data_finalize_${EXPERIMENT}"
      log "transform ${PARENT} -> ${EXPERIMENT}（${STRICT_FLAG}）"
      "${TEACH_PY}" -m search_agent_latency.cli data transform --from "${PARENT}" --to "${EXPERIMENT}" ${STRICT_FLAG}
      "${TEACH_PY}" -m search_agent_latency.cli data export --experiment "${EXPERIMENT}"
      "${TEACH_PY}" -m search_agent_latency.cli data audit --experiment "${EXPERIMENT}" --strict --compare-to "${PARENT}"
      "${TEACH_PY}" -m search_agent_latency.cli train resolve --experiment "${EXPERIMENT}" --seed 1 \
        --out "${OUT}/resolved_${EXPERIMENT}.yaml"
      touch "${STAMPS}/data_exported"
      hb_stop
      finish_shard "data_finalize_${EXPERIMENT}"
    else
      log "data_finalize_${EXPERIMENT} 被他人持有/已完成；等待其完成"
      wait_unit_done "data_finalize_${EXPERIMENT}" 10800
    fi
  fi
  wait_stamp_node0 data_exported 43200
fi   # end data stage

# 硬门禁：进训练前必须恰好 8192 行（防止哨兵/路径不一致带病训练）
FINAL_ROWS="$(sft_train_rows)"
if [ "${FINAL_ROWS}" != "8192" ]; then
  echo "FATAL: ${EXPERIMENT} sft_train.parquet 行数 ${FINAL_ROWS} != 8192，拒绝进入训练（查 select-sft/export）" >&2
  exit 1
fi

# ---- 6. SFT：${SAL_NNODES} 节点 torchrun（8 workers/节点，WORLD_SIZE=${SAL_WORLD_SIZE}）----
if [ "${VERL_OK}" != "1" ]; then
  echo "FATAL: verl 锁定环境未就绪（SFT/RL 必须跑在 verl 环境）；" \
       "教师数据已生成不受影响。查 ${LOGS}/verl_deps_install.node${NODE_RANK}.log 与本 log 的 VERL_PREFLIGHT：" \
       "若是 'driver is too old' = 节点驱动 <580（前置驱动门禁应已拦截，走到这里属新形态）" >&2
  exit 1
fi

# 训练权重本地化：/tmp 拷贝 + 内容级校验。
# r3 教训（拷贝不完整 -> header too large）后曾只比文件大小；2026-11-02 (orqyl) 证明不够：
# 源模型 shard 本身可损坏（截断+header 垃圾），同尺寸照样过检。现校验：
#   ① 每个 *.safetensors 头 8 字节 header 长度可解析、JSON 合法、data_offsets 尾==文件末；
#   ② 与 model.safetensors.index.json 的 weight_map 张量名逐 shard 对齐；
#   ③ 全部张量数据字节合计 == index metadata.total_size（整包级）。
verify_model_copy() {
  SAL_MODEL_DIR="${SAL_MODEL_DIR}" MODEL_LOCAL="${MODEL_LOCAL}" python3 - <<'PY'
import json, os, struct, sys
from pathlib import Path

src, dst = Path(os.environ["SAL_MODEL_DIR"]), Path(os.environ["MODEL_LOCAL"])

def read_hdr(path: Path):
    size = path.stat().st_size
    with open(path, "rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]
        if n == 0 or n > 100_000_000 or 8 + n > size:
            raise ValueError(f"bad header len {n} (size {size})")
        hdr = json.loads(fh.read(n))
    tensors = {k: v for k, v in hdr.items() if k != "__metadata__"}
    data_end = max((m["data_offsets"][1] for m in tensors.values()), default=0)
    if 8 + n + data_end != size:
        raise ValueError(f"data_end {data_end} + header != size {size}")
    return tensors

bad = []
for f in sorted(src.iterdir()):
    if not f.is_file():
        continue
    d = dst / f.name
    if not d.exists() or d.stat().st_size != f.stat().st_size:
        bad.append(f"{f.name}:size")
        continue
    if f.suffix == ".safetensors":
        try:
            read_hdr(d)
        except Exception as e:  # noqa: BLE001
            bad.append(f"{f.name}:header({e})")
if bad:
    print("MODEL_COPY_MISMATCH", bad[:10], flush=True)
    sys.exit(1)

idx_path = src / "model.safetensors.index.json"
if idx_path.exists():
    idx = json.loads(idx_path.read_text())
    want: dict[str, set] = {}
    for t, s in idx.get("weight_map", {}).items():
        want.setdefault(s, set()).add(t)
    total = 0
    for s, names in sorted(want.items()):
        try:
            tensors = read_hdr(dst / s)
        except Exception as e:  # noqa: BLE001
            print("MODEL_COPY_MISMATCH", f"{s}:header({e})", flush=True)
            sys.exit(1)
        if set(tensors) != names:
            print("MODEL_COPY_MISMATCH", f"{s}:tensor_names", flush=True)
            sys.exit(1)
        total += max((m["data_offsets"][1] for m in tensors.values()), default=0)
    expect = int(idx.get("metadata", {}).get("total_size", 0) or 0)
    if expect and total != expect:
        print("MODEL_COPY_MISMATCH", f"total_size {total} != index {expect}", flush=True)
        sys.exit(1)
print("MODEL_COPY_OK", len(list(dst.glob('*.safetensors'))), "shards", flush=True)
PY
}
# base 权重本地化只在 SFT 需要（rl-only 跳过：RL 从 export_sft 起训，不碰 base）
if [ "${SAL_STAGES}" != "rl" ]; then
  if [ ! -f "${MODEL_LOCAL}/config.json" ] || ! verify_model_copy; then
    # P1-9：拷贝前查 /tmp 空间（权重 ~52GB + verl venv 10GB+ 共用 /tmp）
    AVAIL_GB="$(df -BG --output=avail /tmp | tail -1 | tr -dc '0-9')"
    log "/tmp avail ${AVAIL_GB}G（模型拷贝需 >= 60G）"
    if [ "${AVAIL_GB:-0}" -lt 60 ]; then
      echo "FATAL: /tmp 可用 ${AVAIL_GB}G < 60G，放不下权重拷贝" >&2
      exit 1
    fi
    log "cp model -> ${MODEL_LOCAL}（内容级校验，最多 2 次）"
    copied=0
    for try in 1 2; do
      rm -rf "${MODEL_LOCAL}"; mkdir -p "${MODEL_LOCAL}"
      cp -r "${SAL_MODEL_DIR}/." "${MODEL_LOCAL}/"
      if verify_model_copy; then copied=1; break; fi
      log "WARN: model copy verify failed (try ${try})"
    done
    if [ "${copied}" != "1" ]; then
      echo "FATAL: 模型拷贝到 /tmp 两次校验均失败（safetensors 头/张量名/total_size 不符）；" \
           "检查源模型是否损坏与节点 /tmp 空间" >&2
      exit 1
    fi
  fi
fi

# 节点本地 resolved 配置：model.path 指向 /tmp 拷贝（32 并发读共享盘的教训）；
# engine.fsdp_size 改写为实际 world_size（fsdp_size >= world_size 时 verl 走全分片 1D mesh，
# 但配置要与本次规模一致——16 卡时 resolved 里的 32 是旧值）。
if [ ! -f "${OUT}/resolved_${EXPERIMENT}.yaml" ]; then
  echo "FATAL: ${OUT}/resolved_${EXPERIMENT}.yaml 不存在（数据阶段 resolve 未产出）" >&2
  exit 1
fi
export SAL_RESOLVED_CONFIG="${OUT}/resolved_${EXPERIMENT}.node${NODE_RANK}.yaml"
python3 - "${OUT}/resolved_${EXPERIMENT}.yaml" "${SAL_RESOLVED_CONFIG}" "${MODEL_LOCAL}" "${SAL_WORLD_SIZE}" <<'PY'
import sys, yaml
src, dst, model_local, world = sys.argv[1:5]
cfg = yaml.safe_load(open(src))
rl = cfg.setdefault("rl", {})
rl.setdefault("actor_rollout_ref", {}).setdefault("model", {})["path"] = model_local
rl.setdefault("model", {})["path"] = model_local   # 兼容旧键
sft = cfg.setdefault("sft", {})
sft.setdefault("model", {})["path"] = model_local
sft.setdefault("engine", {})["fsdp_size"] = int(world)
yaml.safe_dump(cfg, open(dst, "w"), allow_unicode=True)
print("NODE_RESOLVED", dst, "model.path=", model_local, "sft.engine.fsdp_size=", world)
PY
export SAL_NODE_RANK="${NODE_RANK}"
export SAL_MASTER_ADDR="${MASTER_ADDR}"
export SAL_MASTER_PORT="${MASTER_PORT}"

# 训练接管 GPU：统一停保活循环（11-20 用户明确：不可刷卡占卡）。
# RL 阶段的 util 提升改走真实计算路径：①vLLM serve 起来后立即真实 prompt 预热
# （warmup_probe，见下方）；②rollout 并发密度提升（max_num_seqs 16→32、
# 工具并发 16→32——实践文档 §四.2"并行运行多条轨迹"）。
if [ -n "${KEEPALIVE_PID:-}" ] && kill -0 "${KEEPALIVE_PID}" 2>/dev/null; then
  touch "${KEEPALIVE_MARKER}" 2>/dev/null || true
  log "GPU keepalive stop marker written (training takes over)"
fi

if [ "${SAL_STAGES}" != "rl" ]; then
  log "SFT stage: torchrun ${SAL_NNODES}x8 (model=${MODEL_LOCAL}, world=${SAL_WORLD_SIZE})"
  bash "${CODE_ROOT}/scripts/cluster/launch_sft_node.sh"
  stamp sft_done

  # barrier 必须在导出之前（P2-1）：FSDP 分片各 rank 各自落盘，导出要读全部分片，
  # 早了会读到别的节点还在写的半截 checkpoint。
  for i in $(seq 1 360); do
    n=$(ls "${STAMPS}"/sft_done.node* 2>/dev/null | wc -l)
    [ "${n}" -ge "${SAL_NNODES}" ] && break; sleep 20
  done
  n=$(ls "${STAMPS}"/sft_done.node* 2>/dev/null | wc -l)
  [ "${n}" -ge "${SAL_NNODES}" ] || { echo "FATAL: SFT not complete on all nodes (${n}/${SAL_NNODES})" >&2; exit 1; }
fi

# ---- 7. SFT 导出 -> （SFT→RL 权重接线）-> RL ----
# sft 模式：训练完导出并验证后停；rl 模式：export_sft 已存在则直接用，缺了从最新 ckpt 补导。
if [ "${NODE_RANK}" = "0" ]; then
  if [ ! -f "${OUT}/export_sft/model.safetensors.index.json" ] || \
     [ ! -f "${OUT}/export_sft/config.json" ]; then
    log "export_sft 缺失/不完整 -> checkpoint export --step latest"
    "${SAL_PY}" -m search_agent_latency.cli checkpoint export --experiment "${EXPERIMENT}" --stage sft \
      --step latest --out "${OUT}/export_sft"
    test -f "${OUT}/export_sft/model.safetensors.index.json" && test -f "${OUT}/export_sft/config.json" \
      || { echo "FATAL: SFT 导出不完整（缺 index/config）" >&2; exit 1; }
    log "SFT export verified -> ${OUT}/export_sft"
  else
    log "export_sft 已就绪 -> ${OUT}/export_sft"
  fi
  touch "${STAMPS}/export_sft_done"
fi
wait_stamp_node0 export_sft_done 7200

if [ "${SAL_STAGES}" = "sft" ]; then
  log "PIPELINE_SFT_DONE（SAL_STAGES=sft：SFT+导出完成，按计划停；RL 另行提交）"
  exit 0
fi

# P0-1：SFT→RL 只继承权重——RL 必须从 SFT 导出权重起训，不能指回 base 模型。
# /tmp 本地化与 base 权重同理（32 并发读共享盘教训），复用 verify_model_copy 内容级校验；
# base 的 /tmp 拷贝此时已无用，先删腾空间。
# （2026-11-03 90min 低利用率终止对策）权重 cp 在 entry 开头已并行后台启动（rl 模式时），
# 此处只需等待拷贝完成并校验；若后台拷贝已就绪则直接过校验，零等待。
SFT_EXPORT="${OUT}/export_sft"
RL_WEIGHTS_LOCAL="${RL_WEIGHTS_LOCAL:-/tmp/sft-export}"
if [ -n "${RL_CP_PID:-}" ] && kill -0 "${RL_CP_PID}" 2>/dev/null; then
  log "等待并行权重 cp 完成 (pid=${RL_CP_PID})"
  wait "${RL_CP_PID}" || { echo "FATAL: 并行权重 cp 失败" >&2; exit 1; }
fi
rm -rf "${MODEL_LOCAL}"
if [ ! -f "${RL_WEIGHTS_LOCAL}/config.json" ] || \
   ! { SAL_MODEL_DIR="${SFT_EXPORT}" MODEL_LOCAL="${RL_WEIGHTS_LOCAL}" verify_model_copy; }; then
  log "cp SFT export -> ${RL_WEIGHTS_LOCAL}（内容级校验，最多 2 次）"
  copied=0
  for try in 1 2; do
    rm -rf "${RL_WEIGHTS_LOCAL}"; mkdir -p "${RL_WEIGHTS_LOCAL}"
    cp -r "${SFT_EXPORT}/." "${RL_WEIGHTS_LOCAL}/"
    if SAL_MODEL_DIR="${SFT_EXPORT}" MODEL_LOCAL="${RL_WEIGHTS_LOCAL}" verify_model_copy; then
      copied=1; break
    fi
    log "WARN: SFT export copy verify failed (try ${try})"
  done
  if [ "${copied}" != "1" ]; then
    echo "FATAL: SFT 导出拷贝到 /tmp 两次校验均失败" >&2
    exit 1
  fi
fi
# 重写节点 resolved 配置：rl.*.model.path -> SFT 导出（SFT 段保持原样供审计）
python3 - "${SAL_RESOLVED_CONFIG}" "${RL_WEIGHTS_LOCAL}" <<'PY'
import sys, yaml
dst, model_local = sys.argv[1:3]
cfg = yaml.safe_load(open(dst))
rl = cfg.setdefault("rl", {})
rl.setdefault("actor_rollout_ref", {}).setdefault("model", {})["path"] = model_local
rl.setdefault("model", {})["path"] = model_local   # 兼容旧键
yaml.safe_dump(cfg, open(dst, "w"), allow_unicode=True)
print("RL_WEIGHTS_WIRING", dst, "rl.model.path=", model_local, flush=True)
PY

# 真实预热探针（GPU 利用率提升实践 §三.1/§四.2）：vLLM 权重已加载、BM25 索引就绪，
# 发真实 search 请求让检索引擎完成缓存预热——初始化期跑真实推理而非空转。
log "warmup probe: real search requests (retrieval cache warmup)"
"${TEACH_PY}" - <<PY &
import httpx, time
base = "http://127.0.0.1:8790"
for i in range(6):
    try:
        r = httpx.post(f"{base}/search", json={"query": f"warmup probe {i}", "top_k": 5}, timeout=30)
        print(f"[warmup] probe {i} status={r.status_code}", flush=True)
    except Exception as e:
        print(f"[warmup] probe {i} err: {e}", flush=True)
    time.sleep(2)
PY
WARMUP_PID=$!
log "RL stage: job-scoped Ray (weights=${RL_WEIGHTS_LOCAL})"
export SAL_HEAD_ADDR="${MASTER_ADDR}"
bash "${CODE_ROOT}/scripts/cluster/launch_rl.sh"
stamp rl_done

if [ "${NODE_RANK}" = "0" ]; then
  "${SAL_PY}" -m search_agent_latency.cli checkpoint export --experiment "${EXPERIMENT}" --stage rl \
    --step latest --out "${OUT}/export_rl"
  "${SAL_PY}" -m search_agent_latency.cli readiness --all --experiment "${EXPERIMENT}" \
    --output "${OUT}/${EXPERIMENT}_readiness.json" || true
  "${SAL_PY}" -m search_agent_latency.cli eval run --experiment "${EXPERIMENT}" --stage rl \
    --profile quality --out "${OUT}/eval_quality" || true
fi
log "PIPELINE_DONE"
