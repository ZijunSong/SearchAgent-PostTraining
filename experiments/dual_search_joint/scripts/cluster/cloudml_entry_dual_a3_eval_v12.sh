#!/usr/bin/env bash
# cloudml_entry_dual_a3_eval_v12.sh —— A3 (independent_combine) 组合评测 entry（v1.2 1-epoch 口径）。
#
# A3 = S1ᴬ(来自 A1 s1_only 1-epoch) + S2ᴮ(来自 A2 s2_only 1-epoch) 直接组合，零额外训练（§08 doc / §1.1）。
# 流程: 依赖自愈（与 eval_trained 同配方，含 triton 3.8 两段钉 + flashinfer 卸载）→
#       输入校验（adapter 哈希 == pair manifest）→ combine.py provenance 门（搭档哈希比对 init
#       manifest；v1.2 plan.json 只记路径，现场 hash_dir 重算比对）→ SAL 检索 → 32 题 smoke（门）→
#       正式 2000 题（arm=independent_combine，greedy/argmax）→ DONE.json。
# 权重策略: 直接复用 A1/A2 eval 的 merge 产物（字节级同源，不重 merge——A1/A2 的 formal 数字
#       即出自这两份权重）。S1ᴬ=.../dual_s1_only_trained_eval_20261126_r1/checkpoints/s1_trained_merged
#       S2ᴮ=.../dual_s2_only_trained_eval_20261126_r1/checkpoints/s2_trained_merged
set -euo pipefail

CODE_ROOT="/mnt/songzijun/SearchAgent-PostTraining/experiments/dual_search_joint"
SAL_ROOT="/mnt/songzijun/SearchAgent-PostTraining/search_agent_latency"
OUT="${OUT:-/mnt/songzijun/outputs/dual_a3_eval_20261127_r1}"
S1_RUN="${S1_RUN:-/mnt/songzijun/outputs/dual_s1_only_2n16g_20261120_r18/runs/s1_only/seed42}"
S2_RUN="${S2_RUN:-/mnt/songzijun/outputs/dual_s2_only_2n16g_20261121_r21/runs/s2_only/seed42}"
INIT_MANIFEST="${INIT_MANIFEST:-/mnt/songzijun/outputs/dual_s1_only_2n16g_20261120_r18/checkpoints/init/init_pair.json}"
S1_MERGED="${S1_MERGED:-/mnt/songzijun/outputs/dual_s1_only_trained_eval_20261126_r1/checkpoints/s1_trained_merged}"
S2_MERGED="${S2_MERGED:-/mnt/songzijun/outputs/dual_s2_only_trained_eval_20261126_r1/checkpoints/s2_trained_merged}"
LOGS="${OUT}/logs"
STAMPS="${OUT}/stamps"
mkdir -p "${LOGS}" "${STAMPS}"
log() { echo "[$(date '+%F %T')] $*" | tee -a "${LOGS}/entry.log"; }
log "A3 combine-eval entry (v1.2) start; OUT=${OUT}"

PY="$(command -v python3)"
INTERNAL_PIP="https://pkgs.d.xiaomi.net/artifactory/api/pypi/pypi-virtual/simple"

# ---- 1. 依赖自愈（与 eval_trained.sh 完全同配方：triton 3.8 两段钉 + flashinfer 卸载） ----
if "${PY}" - <<'PY' 2>/dev/null
import torch, transformers, vllm, peft, yaml, fastapi, uvicorn, bm25s, fla
assert torch.cuda.device_count() >= 2
import triton
assert tuple(int(x) for x in triton.__version__.split(".")[:3]) >= (3, 8, 0), (
    f"triton {triton.__version__} < 3.8: fla Hopper #640 autotuner TypeError; re-run deps install")
import transformers.models.qwen3_5
try:
    import flashinfer
    raise SystemExit(1)
except ImportError:
    pass
PY
then
  log "deps preflight PASS"
else
  log "deps (re)install"
  "${PY}" -m pip install --no-cache-dir -q --index-url "${INTERNAL_PIP}" \
    pyyaml pyarrow numpy httpx fastapi uvicorn bm25s huggingface_hub \
    "torch==2.10.0" "transformers==5.17.0" "vllm==0.19.1" "peft==0.21.0" accelerate \
    "flash-linear-attention==0.6.0" > "${LOGS}/deps_install.log" 2>&1
  "${PY}" -m pip install --no-cache-dir -q --index-url "${INTERNAL_PIP}" \
    --no-deps "triton==3.8.0" >> "${LOGS}/deps_install.log" 2>&1
  "${PY}" -m pip uninstall -y -q flashinfer-python flashinfer-cubin flashinfer-jit-cache \
    >> "${LOGS}/deps_install.log" 2>&1 || true
  "${PY}" -c "import torch, vllm, peft, fla, yaml, triton; assert torch.cuda.device_count() >= 2; assert tuple(int(x) for x in triton.__version__.split('.')[:3]) >= (3, 8, 0), f'triton {triton.__version__} < 3.8 after reinstall'; print('DEPS_OK triton', triton.__version__)" \
    || { echo "FATAL: dep preflight failed" >&2; exit 1; }
fi

# ---- 2. 输入校验：merge 产物齐全 + adapter 哈希 == pair manifest ------------------
test -f "${S1_MERGED}/config.json" && test -f "${S1_MERGED}/calibration.json" \
  || { echo "FATAL: S1 merged weights incomplete: ${S1_MERGED}" >&2; exit 1; }
test -f "${S2_MERGED}/config.json" \
  || { echo "FATAL: S2 merged weights incomplete: ${S2_MERGED}" >&2; exit 1; }
test -f "${INIT_MANIFEST}" || { echo "FATAL: init manifest missing" >&2; exit 1; }
log "input checks: S1ᴬ=${S1_MERGED} S2ᴮ=${S2_MERGED}"
(cd "${CODE_ROOT}" && "${PY}" - <<PY
import json, sys
sys.path.insert(0, "${CODE_ROOT}")
from common.hashing import hash_dir
s1_dir = "${S1_RUN}/checkpoints/s1_iter_001250"
s2_dir = "${S2_RUN}/checkpoints/s2_iter_001250"
m1 = json.load(open("${S1_RUN}/checkpoints/pair_001250/manifest.json"))
m2 = json.load(open("${S2_RUN}/checkpoints/pair_001250/manifest.json"))
assert m1.get("arm") == "s1_only" and m1.get("outer_iteration") == 1250, "A1 pair manifest mismatch"
assert m2.get("arm") == "s2_only" and m2.get("outer_iteration") == 1250, "A2 pair manifest mismatch"
h1 = hash_dir(s1_dir); assert h1 == m1["s1_checkpoint"]["files_hash"], "A1 s1_iter_001250 hash mismatch"
h2 = hash_dir(s2_dir); assert h2 == m2["s2_checkpoint"]["files_hash"], "A2 s2_iter_001250 hash mismatch"
print("adapter hash checks OK (s1_iter_001250, s2_iter_001250 == pair manifests)")
PY
) > "${LOGS}/adapter_hash_check.log" 2>&1 || { echo "FATAL: adapter hash check failed" >&2; tail -10 "${LOGS}/adapter_hash_check.log" >&2; exit 1; }
log "adapter provenance checks OK"

# ---- 3. combine manifest（provenance 门；组合绝不训练） ----------------------------
export HF_HUB_OFFLINE=1
(cd "${CODE_ROOT}" && "${PY}" -m scripts.combine \
    --s1-run "${S1_RUN}" --s2-run "${S2_RUN}" \
    --init-manifest "${INIT_MANIFEST}" \
    --out "${OUT}/manifests/a3_combine.json" \
) > "${LOGS}/combine.log" 2>&1 || { echo "FATAL: combine rejected — see combine.log" >&2; tail -15 "${LOGS}/combine.log" >&2; exit 1; }
test -f "${OUT}/manifests/a3_combine.json" || { echo "FATAL: combine manifest missing" >&2; exit 1; }
log "combine manifest OK (partner-hash gate passed)"

# ---- 4. SAL 检索 -----------------------------------------------------------------
export PYTHONPATH="${SAL_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"
RET_PORT=8790
SAL_RETRIEVAL_URL="http://127.0.0.1:${RET_PORT}"
if curl -sf "${SAL_RETRIEVAL_URL}/healthz" > /dev/null 2>&1; then
  log "retrieval already up"
else
  log "start SAL retrieval server"
  "${PY}" - <<PY > "${LOGS}/retrieval_server.log" 2>&1 &
import uvicorn
from search_agent_latency.retrieval.server import create_app
from search_agent_latency.config import load_common
app = create_app("${SAL_ROOT}/artifacts/data/corpus/index",
                 "${SAL_ROOT}/artifacts/data/corpus/public_corpus", load_common())
uvicorn.run(app, host="127.0.0.1", port=${RET_PORT}, log_level="warning")
PY
  for i in $(seq 1 180); do curl -sf "${SAL_RETRIEVAL_URL}/healthz" >/dev/null 2>&1 && break; sleep 2; done
  curl -sf "${SAL_RETRIEVAL_URL}/healthz" >/dev/null || { echo "FATAL: retrieval down" >&2; exit 1; }
fi
log "retrieval up"

# ---- 5. smoke（内容判定门） + formal eval ----------------------------------------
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
      --run-root "${OUT}/smoke" \
      evaluation.eval_smoke_n=32 \
      models.s1.init_path="${S1_MERGED}" \
      models.s1.tokenizer_path="${S1_MERGED}" \
      models.s1.calibration_path="${S1_MERGED}/calibration.json" \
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
if len(rows) < 24: raise SystemExit(f"smoke rows {len(rows)} < 24")
infra = sum(1 for r in rows if str(r.get("status","")).startswith("infra"))
zs = sum(1 for r in rows if not r.get("n_searches"))
print(f"SMOKE n={len(rows)} infra={infra} zero_search={zs}")
if infra or zs: raise SystemExit("smoke gate failed")
PY
fi
log "formal eval start (arm=independent_combine)"
(cd "${CODE_ROOT}" && "${PY}" -m scripts.evaluate_all --arm independent_combine --seed 42 \
    --run-root "${OUT}/runs" \
    composition.combine_manifest="${OUT}/manifests/a3_combine.json" \
    models.s1.init_path="${S1_MERGED}" \
    models.s1.tokenizer_path="${S1_MERGED}" \
    models.s1.calibration_path="${S1_MERGED}/calibration.json" \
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

# ---- 6. DONE -------------------------------------------------------------------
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
