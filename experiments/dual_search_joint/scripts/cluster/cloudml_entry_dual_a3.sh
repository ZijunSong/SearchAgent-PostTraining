#!/usr/bin/env bash
# cloudml_entry_dual_a3.sh —— A3 (independent_combine) 组合评测 entry。
# A3 = S1ᴬ(来自 A1 s1_only 训练) + S2ᴮ(来自 A2 s2_only 训练) 直接组合，零额外训练（§1.1）。
# 流程: 等待/校验 A1+A2 训练产物 → combine.py 生成组合 manifest（provenance 门）→
#       S1ᴬ 手工 BA merge（跨树）+ S2ᴮ 复用 A2 eval 的 merge 产物 → smoke 门 → formal 2000 题。
set -euo pipefail

CODE_ROOT="/mnt/songzijun/SearchAgent-PostTraining/experiments/dual_search_joint"
SAL_ROOT="/mnt/songzijun/SearchAgent-PostTraining/search_agent_latency"
S1_RUN="${S1_RUN:?A1 training run dir (…/runs/s1_only/seed42)}"
S2_RUN="${S2_RUN:?A2 training run dir (…/runs/s2_only/seed42)}"
A2_EVAL_OUT="${A2_EVAL_OUT:?A2 eval OUT (holds the merged s2_trained_merged)}"
OUT="${OUT:-/mnt/songzijun/outputs/dual_a3_eval_20261107_r1}"
LOGS="${OUT}/logs"
STAMPS="${OUT}/stamps"
mkdir -p "${LOGS}" "${STAMPS}"
log() { echo "[$(date '+%F %T')] $*" | tee -a "${LOGS}/entry.log"; }
log "A3 combine-eval entry start; OUT=${OUT}"

PY="$(command -v python3)"
INTERNAL_PIP="https://pkgs.d.xiaomi.net/artifactory/api/pypi/pypi-virtual/simple"

# ---- 1. 依赖自愈 ---------------------------------------------------------------
if ! "${PY}" -c "import torch, transformers, peft, safetensors, yaml, vllm" 2>/dev/null; then
  log "deps install"
  "${PY}" -m pip install --no-cache-dir -q --index-url "${INTERNAL_PIP}" \
    pyyaml pyarrow numpy httpx fastapi uvicorn bm25s huggingface_hub \
    "torch==2.10.0" "transformers==5.17.0" "vllm==0.19.1" "peft==0.21.0" accelerate \
    "flash-linear-attention==0.6.0" safetensors > "${LOGS}/deps_install.log" 2>&1
  "${PY}" -m pip uninstall -y -q flashinfer-python flashinfer-cubin flashinfer-jit-cache \
    >> "${LOGS}/deps_install.log" 2>&1 || true
fi
"${PY}" -c "import torch, transformers, peft, vllm, safetensors; print('DEPS_OK')" || { echo "FATAL" >&2; exit 1; }

# ---- 2. 检查训练产物存在（A1 可能晚于本 job 启动——最多等 24h） --------------------
for i in $(seq 1 288); do
  A1_CKPT=$(ls -d "${S1_RUN}"/checkpoints/pair_* 2>/dev/null | sort | tail -1 || true)
  [ -n "${A1_CKPT}" ] && [ -f "${A1_CKPT}/manifest.json" ] && break
  log "waiting for A1 checkpoint (${i}/288, 5min interval)…"
  sleep 300
done
A1_CKPT=$(ls -d "${S1_RUN}"/checkpoints/pair_* 2>/dev/null | sort | tail -1)
[ -n "${A1_CKPT}" ] && [ -f "${A1_CKPT}/manifest.json" ] || { echo "FATAL: A1 checkpoint never appeared" >&2; exit 1; }
A2_CKPT=$(ls -d "${S2_RUN}"/checkpoints/pair_* 2>/dev/null | sort | tail -1)
[ -n "${A2_CKPT}" ] && [ -f "${A2_CKPT}/manifest.json" ] || { echo "FATAL: A2 checkpoint missing" >&2; exit 1; }
log "A1 ckpt=${A1_CKPT}; A2 ckpt=${A2_CKPT}"

# ---- 3. combine manifest（provenance 门；组合绝不训练 §1.1） ----------------------
export HF_HUB_OFFLINE=1
(cd "${CODE_ROOT}" && "${PY}" -m scripts.combine \
    --s1-run "${S1_RUN}" --s2-run "${S2_RUN}" \
    --init-manifest "${OUT}/checkpoints/init/init_pair.json" \
    --out "${OUT}/manifests/a3_combine.json" \
) > "${LOGS}/combine.log" 2>&1 || { echo "FATAL: combine rejected — see combine.log" >&2; tail -15 "${LOGS}/combine.log" >&2; exit 1; }
log "combine manifest OK"

# ---- 4. S1ᴬ 手工 BA merge（跨树；方案同 A2 eval 已验证） --------------------------
if [ ! -f "${OUT}/checkpoints/s1_trained_merged/model.safetensors" ] && \
   [ ! -f "${OUT}/checkpoints/s1_trained_merged/model.safetensors.index.json" ]; then
  S1_ADAPTER_DIR="${A1_CKPT}/s1"
  test -f "${S1_ADAPTER_DIR}/adapter_model.safetensors" || { echo "FATAL: A1 adapter missing" >&2; exit 1; }
  log "merge S1ᴬ adapter (manual BA, GPU)"
  MERGE_BASE="/mnt/songzijun/outputs/dual_search_joint_a0_v11_20261105_r15/checkpoints/init/s1_0_merged" \
  MERGE_ADAPTER="${S1_ADAPTER_DIR}" \
  MERGE_OUT="${OUT}/checkpoints/s1_trained_merged" \
  MERGE_SCALE=2.0 \
  "${PY}" "${CODE_ROOT}/scripts/cluster/cloudml_merge_s1_adapter.py" 2>&1 | tee "${LOGS}/merge_s1.log" | grep -vE "Loading|it/s" | tail -4
  test -f "${OUT}/checkpoints/s1_trained_merged/config.json" || { echo "FATAL: s1 merge output missing" >&2; exit 1; }
else
  log "S1ᴬ merged weights already present"
fi
# S2ᴮ 直接复用 A2 eval 的 merge 产物
S2_MERGED="${A2_EVAL_OUT}/checkpoints/s2_trained_merged"
test -f "${S2_MERGED}/config.json" || { echo "FATAL: A2 merged s2 missing (${S2_MERGED})" >&2; exit 1; }
S1_MERGED="${OUT}/checkpoints/s1_trained_merged"
log "eval paths: S1ᴬ=${S1_MERGED} S2ᴮ=${S2_MERGED}"

# ---- 5. SAL 检索 ---------------------------------------------------------------
export PYTHONPATH="${SAL_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"
RET_PORT=8790
SAL_RETRIEVAL_URL="http://127.0.0.1:${RET_PORT}"
if ! curl -sf "${SAL_RETRIEVAL_URL}/healthz" > /dev/null 2>&1; then
  "${PY}" - <<PY > "${LOGS}/retrieval_server.log" 2>&1 &
import uvicorn
from search_agent_latency.retrieval.server import create_app
from search_agent_latency.config import load_common
app = create_app("${SAL_ROOT}/artifacts/data/corpus/index",
                 "${SAL_ROOT}/artifacts/data/corpus/public_corpus", load_common())
uvicorn.run(app, host="127.0.0.1", port=${RET_PORT}, log_level="warning")
PY
  for i in $(seq 1 180); do curl -sf "${SAL_RETRIEVAL_URL}/healthz" >/dev/null 2>&1 && break; sleep 2; done
fi
curl -sf "${SAL_RETRIEVAL_URL}/healthz" >/dev/null || { echo "FATAL: retrieval down" >&2; exit 1; }
log "retrieval up"

# ---- 6. smoke（内容判定门） + formal eval ----------------------------------------
smoke_ok_flag() {
  local f
  for f in "${OUT}"/smoke/independent_combine/seed42/eval/*/seed42.jsonl; do
    [ -f "$f" ] || continue
    if [ "$(wc -l < "$f")" -ge 24 ] && "${PY}" -c "
import json, sys
rows = [json.loads(l) for l in open('$f')]
bad = sum(1 for r in rows if str(r.get('status','')).startswith('infra') or not r.get('n_searches'))
sys.exit(1 if bad else 0)
" 2>/dev/null; then return 0; fi
  done
  return 1
}
if ! smoke_ok_flag; then
  log "smoke 32q"
  (cd "${CODE_ROOT}" && "${PY}" -m scripts.evaluate_all --arm independent_combine --seed 42 \
      --run-root "${OUT}/smoke" --benchmark hotpotqa \
      evaluation.eval_smoke_n=32 \
      models.s1.init_path="${S1_MERGED}" \
      models.s1.tokenizer_path="${S1_MERGED}" \
      models.s1.calibration_path="/mnt/songzijun/outputs/dual_search_joint_a0_v11_20261105_r15/checkpoints/init/s1_0_merged/calibration.json" \
      models.s2.init_path="${S2_MERGED}" \
      models.s2.tokenizer_path=/mnt/songzijun/models/Qwen3.5-9B \
      models.s2.thinking=false \
      environment.retriever_kind=sal_http \
      environment.retriever_url="${SAL_RETRIEVAL_URL}" \
      environment.corpus_id=hotpot_musique_pooled_v1 \
      environment.corpus_revision=hotpot_musique_pooled_v1_bm25s0.3.15 \
      data.eval_manifest=manifests/heldout_eval.json \
      runtime.mode=real \
  ) > "${LOGS}/smoke.log" 2>&1 || { echo "FATAL: smoke failed" >&2; tail -30 "${LOGS}/smoke.log" >&2; exit 1; }
  sync; sleep 10
  "${PY}" - "${OUT}/smoke" <<'PY' || { echo "FATAL: smoke gates failed" >&2; exit 1; }
import json, sys, glob, time
rows = None
for attempt in range(4):
    try:
        rows = [json.loads(l) for f in glob.glob(sys.argv[1] + "/*/seed*/eval/*/seed*.jsonl")
                if "cache" not in f for l in open(f)]
        break
    except json.JSONDecodeError:
        if attempt == 3: raise
        time.sleep(8)
bad = sum(1 for r in rows if str(r.get("status","")).startswith("infra") or not r.get("n_searches"))
print(f"SMOKE n={len(rows)} bad={bad}")
if len(rows) < 24 or bad: raise SystemExit("smoke gate failed")
PY
fi
log "formal eval start (arm=independent_combine)"
(cd "${CODE_ROOT}" && "${PY}" -m scripts.evaluate_all --arm independent_combine --seed 42 \
    --run-root "${OUT}/runs" \
    models.s1.init_path="${S1_MERGED}" \
    models.s1.tokenizer_path="${S1_MERGED}" \
    models.s1.calibration_path="/mnt/songzijun/outputs/dual_search_joint_a0_v11_20261105_r15/checkpoints/init/s1_0_merged/calibration.json" \
    models.s2.init_path="${S2_MERGED}" \
    models.s2.tokenizer_path=/mnt/songzijun/models/Qwen3.5-9B \
    models.s2.thinking=false \
    environment.retriever_kind=sal_http \
    environment.retriever_url="${SAL_RETRIEVAL_URL}" \
    environment.corpus_id=hotpot_musique_pooled_v1 \
    environment.corpus_revision=hotpot_musique_pooled_v1_bm25s0.3.15 \
    data.eval_manifest=manifests/heldout_eval.json \
    runtime.mode=real \
) 2>&1 | tee "${LOGS}/eval.log" | grep -vE "EngineCore|WARNING|Capturing|Loading|INFO |it/s" | tail -12
sync; sleep 5

# ---- 7. DONE -------------------------------------------------------------------
"${PY}" - "${OUT}" <<'PY'
import glob, json, sys
out = sys.argv[1]
files = [f for f in glob.glob(out + "/runs/*/seed*/eval/**/seed*.jsonl", recursive=True) if "cache" not in f]
rows = [json.loads(l) for f in files for l in open(f)]
bad = sum(1 for r in rows if str(r.get("status", "")).startswith("infra") or not r.get("n_searches"))
done = {"status": "SUCCEED" if len(rows) == 2000 and not bad else "FAILED",
        "arm": "independent_combine", "n_result_rows": len(rows), "n_bad_rows": bad, "out": out}
open(out + "/DONE.json", "w").write(json.dumps(done, indent=2))
print("DONE:", done)
PY
log "A3 entry complete"
