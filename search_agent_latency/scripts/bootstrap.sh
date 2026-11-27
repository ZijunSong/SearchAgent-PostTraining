#!/usr/bin/env bash
# bootstrap.sh —— 环境与依赖准备（00 §4）。
# 1) 克隆锁定 verl SHA 到 third_party/verl（脏目录拒绝覆盖）
# 2) verl 环境 uv sync --frozen --all-packages --extra fsdp --extra vllm
#    业务包不重解训练依赖：以 PYTHONPATH 方式加入（uv sync 不会移除）
# 3) 检索服务独立环境：bm25s + FastAPI + uvicorn + httpx + Hub/datasets
# 4) 版本一致性预检 + 写 locks/sources.json / locks/environment.json
# 不用 eval 拼接命令；参数一律数组/结构化传递。
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${ROOT}"

# ---- 可配置项（环境变量覆盖；不改源码） ----
VERL_REPO="${VERL_REPO:-https://github.com/verl-project/verl}"
VERL_SHA="${VERL_SHA:-7e14b6be05ab19b2edc63543d25dde901abcc81e}"
VERL_DIR="${VERL_DIR:-${ROOT}/third_party/verl}"
# CLAUDE.md 铁律：不在 /mnt 创建 venv/conda；环境放 /opt
ENV_ROOT="${SAL_ENV_ROOT:-/opt/search-agent-latency}"
VERL_ENV="${VERL_ENV:-${ENV_ROOT}/verl-env}"
RETRIEVAL_ENV="${RETRIEVAL_ENV:-${ENV_ROOT}/retrieval-env}"
INTERNAL_PIP_INDEX="${INTERNAL_PIP_INDEX:-https://pkgs.d.xiaomi.net/artifactory/api/pypi/pypi-virtual/simple}"
SKIP_VERL_SYNC="${SKIP_VERL_SYNC:-0}"   # 1=跳过 verl 重量级安装（仅建服务环境与锁文件）

log() { printf '[bootstrap] %s\n' "$*"; }
fail() { printf '[bootstrap][FAIL] %s\n' "$*" >&2; exit 1; }

# ---- 1. verl 克隆（固定 SHA；拒绝脏 third_party 覆盖） ----
clone_verl() {
  if [[ -d "${VERL_DIR}/.git" ]]; then
    local dirty
    dirty="$(git -C "${VERL_DIR}" status --porcelain | head -1 || true)"
    if [[ -n "${dirty}" ]]; then
      fail "third_party/verl is dirty; refusing to overwrite. Clean or move it manually: ${VERL_DIR}"
    fi
    local have
    have="$(git -C "${VERL_DIR}" rev-parse HEAD)"
    if [[ "${have}" != "${VERL_SHA}" ]]; then
      log "verl HEAD ${have} != pinned ${VERL_SHA}; checking out pinned SHA"
      git -C "${VERL_DIR}" fetch --all --tags >/dev/null 2>&1 || true
      git -C "${VERL_DIR}" checkout --detach "${VERL_SHA}" || fail "cannot checkout ${VERL_SHA}"
    fi
  elif [[ -e "${VERL_DIR}" ]] && [[ -n "$(ls -A "${VERL_DIR}" 2>/dev/null)" ]]; then
    fail "third_party/verl exists but is not a git checkout; refusing to overwrite: ${VERL_DIR}"
  else
    mkdir -p "$(dirname "${VERL_DIR}")"
    git clone "${VERL_REPO}" "${VERL_DIR}"
    git -C "${VERL_DIR}" checkout --detach "${VERL_SHA}"
  fi
  local now
  now="$(git -C "${VERL_DIR}" rev-parse HEAD)"
  [[ "${now}" == "${VERL_SHA}" ]] || fail "verl SHA mismatch after checkout: ${now}"
  log "verl pinned at ${now}"
}

# ---- 2. verl 训练环境（uv sync --frozen；环境目录在 /opt） ----
sync_verl_env() {
  if [[ "${SKIP_VERL_SYNC}" == "1" ]]; then
    log "SKIP_VERL_SYNC=1 -> skip verl uv sync (training env NOT installed)"
    return 0
  fi
  command -v uv >/dev/null || fail "uv not found in PATH"
  mkdir -p "${ENV_ROOT}"
  # UV_PROJECT_ENVIRONMENT 把 venv 指到 /opt，避免 /mnt 建 venv。
  # --system-certs：企业 CA 环境 uv 默认不读系统证书（GitHub wheelhouse 会 UnknownIssuer）。
  local -a uv_args=(sync --frozen --all-packages --extra fsdp --extra vllm --system-certs)
  ( cd "${VERL_DIR}" && UV_PROJECT_ENVIRONMENT="${VERL_ENV}" \
      SSL_CERT_FILE="${SSL_CERT_FILE:-/etc/ssl/certs/ca-certificates.crt}" \
      uv "${uv_args[@]}" ) \
    || fail "verl uv sync failed"
  log "verl env ready at ${VERL_ENV}"
}

# ---- 3. 检索服务独立环境 ----
sync_retrieval_env() {
  local -a pkgs=(
    "bm25s" "fastapi" "uvicorn" "httpx"
    "huggingface_hub" "datasets" "pyarrow" "pyyaml" "numpy" "pytest"
  )
  if [[ ! -d "${RETRIEVAL_ENV}" ]]; then
    python3 -m venv "${RETRIEVAL_ENV}"
  fi
  local -a pip_args=(install -q --upgrade pip)
  "${RETRIEVAL_ENV}/bin/pip" "${pip_args[@]}" >/dev/null
  local -a pip_install=(install -q --index-url "${INTERNAL_PIP_INDEX}" --extra-index-url "https://pypi.org/simple")
  "${RETRIEVAL_ENV}/bin/pip" "${pip_install[@]}" "${pkgs[@]}" || fail "retrieval env install failed"
  log "retrieval env ready at ${RETRIEVAL_ENV}"
}

# ---- 4. 版本一致性预检（四节点跑同一脚本；此处打本机） ----
verify_versions() {
  local -a out=()
  out+=("$(python3 --version 2>&1)")
  out+=("verl_sha=$(git -C "${VERL_DIR}" rev-parse HEAD)")
  if [[ -x "${VERL_ENV}/bin/python" ]]; then
    out+=("$("${VERL_ENV}/bin/python" - <<'PY'
try:
    import torch, transformers
    print(f"torch={torch.__version__} transformers={transformers.__version__} cuda={torch.cuda.is_available()}")
    try:
        import vllm; print(f"vllm={vllm.__version__}")
    except Exception as e: print(f"vllm=MISSING({e.__class__.__name__})")
    try:
        import fla; print(f"fla={getattr(fla,'__version__','unknown')}")
    except Exception as e: print(f"fla=MISSING({e.__class__.__name__})")
    try:
        import verl; print(f"verl_pkg={verl.__file__}")
    except Exception as e: print(f"verl_pkg=MISSING({e.__class__.__name__})")
except Exception as e:
    print(f"torch=MISSING({e})")
PY
)")
  else
    out+=("verl_env=ABSENT")
  fi
  out+=("$("${RETRIEVAL_ENV}/bin/python" - <<'PY' 2>/dev/null || echo 'retrieval_env=ABSENT'
import bm25s, fastapi, uvicorn, httpx, datasets
print(f"bm25s={getattr(bm25s,'__version__','?')} fastapi={fastapi.__version__} datasets={datasets.__version__}")
PY
)")
  printf '%s\n' "${out[@]}"
}

write_locks() {
  mkdir -p "${ROOT}/locks" "${ROOT}/reports"
  local py="${RETRIEVAL_ENV}/bin/python"
  [[ -x "${py}" ]] || py=python3
  "${py}" - "$ROOT" "${VERL_REPO}" "${VERL_SHA}" "${VERL_ENV}" "${RETRIEVAL_ENV}" <<'PY'
import json, os, platform, subprocess, sys
root, repo, sha, venv, renv = sys.argv[1:6]
def sh(cmd):
    try: return subprocess.check_output(cmd, shell=True, text=True).strip()
    except Exception as e: return f"ERROR:{e}"
sources = {
    "verl": {"repository": repo, "commit": sha,
             "path": os.path.join(root, "third_party", "verl"),
             "verified_head": sh(f"git -C {root}/third_party/verl rev-parse HEAD")},
    "note": "业务包以 PYTHONPATH 加入 verl 环境，不重解训练依赖；安装以 verl uv.lock 为准",
}
envinfo = {
    "python": sys.version,
    "platform": platform.platform(),
    "verl_env": venv,
    "retrieval_env": renv,
    "cuda_available": sh("python3 -c 'import torch;print(torch.cuda.is_available())'"),
}
with open(os.path.join(root, "locks", "sources.json"), "w") as f:
    json.dump(sources, f, indent=2, ensure_ascii=False)
with open(os.path.join(root, "locks", "environment.json"), "w") as f:
    json.dump(envinfo, f, indent=2, ensure_ascii=False)
print("locks/sources.json locks/environment.json written")
PY
}

main() {
  log "root=${ROOT}"
  clone_verl
  sync_verl_env
  sync_retrieval_env
  log "---- version preflight ----"
  verify_versions
  write_locks
  log "bootstrap done. env root: ${ENV_ROOT}"
  log "注意：业务包运行时设置 PYTHONPATH=${ROOT}/src（train/eval 脚本已内置）"
}

main "$@"
