#!/usr/bin/env bash
# cloudml_entry_dual_a0.sh —— S1/S2 五路实验 A0 (frozen) 正式评测 entry（CloudML 单节点 8 卡）。
#
# 流程: 依赖安装（钉版本硬断言）→ SAL 检索服务 → S1₀ 构建（SearchJev merge）→
#       doctor → 32 题 smoke（fail-fast 门）→ 正式 eval（hotpot 1000 + musique 1000）→ DONE.json。
# 全部输出在 ${OUT}；未显式成功不写 SUCCEED（DONE.json 状态诚实）。
set -euo pipefail

CODE_ROOT="/mnt/songzijun/SearchAgent-PostTraining/experiments/dual_search_joint"
SAL_ROOT="/mnt/songzijun/SearchAgent-PostTraining/search_agent_latency"
OUT="${OUT:-/mnt/songzijun/outputs/dual_search_joint_a0_v11_20261105_r15}"
LOGS="${OUT}/logs"
STAMPS="${OUT}/stamps"
mkdir -p "${LOGS}" "${STAMPS}"

log() { echo "[$(date '+%F %T')] $*" | tee -a "${LOGS}/entry.log"; }

# ---- 0. 基本检查 ------------------------------------------------------------
test -f "${CODE_ROOT}/configs/base.yaml" || { echo "FATAL: module missing" >&2; exit 1; }
test -f "${SAL_ROOT}/artifacts/data/corpus/index/index_manifest.json" || { echo "FATAL: BM25 index missing" >&2; exit 1; }
test -f "/mnt/songzijun/models/Qwen3.5-9B/config.json" || { echo "FATAL: S2 model missing" >&2; exit 1; }
log "dual_search_joint A0 entry start; OUT=${OUT}"

PY="$(command -v python3)"
INTERNAL_PIP="https://pkgs.d.xiaomi.net/artifactory/api/pypi/pypi-virtual/simple"

# ---- 1. 依赖安装（自愈：预检不过就重装——pip 包不跨容器，stamps 会假 OK，r4 教训） ----
if "${PY}" - <<'PY' 2>/dev/null
import torch, transformers, vllm, peft, yaml, fastapi, uvicorn, bm25s, fla
assert torch.cuda.device_count() >= 2
import transformers.models.qwen3_5
try:
    import flashinfer  # gm402 池 flashinfer gdn 内核坏（device major 乱码值），见 r10 教训
    HAVE_FI = True
except ImportError:
    HAVE_FI = False
if HAVE_FI:
    raise SystemExit("flashinfer present -> needs uninstall (gdn kernel broken on gm402)")
PY
then
  log "deps preflight PASS -> skip install"
else
  log "deps preflight FAIL -> (re)install (torch 2.10.0 / tf 5.17.0 / vllm 0.19.1 / peft / fla; flashinfer FORCED OUT)"
  "${PY}" -m pip install --no-cache-dir -q --index-url "${INTERNAL_PIP}" \
    pyyaml pyarrow numpy httpx fastapi uvicorn bm25s huggingface_hub \
    "torch==2.10.0" "transformers==5.17.0" "vllm==0.19.1" "peft==0.21.0" accelerate \
    "flash-linear-attention==0.6.0" \
    > "${LOGS}/deps_install.log" 2>&1
  # flashinfer 的 gdn_prefill_sm90 内核在 gm402 池上 device major 读出乱码（32764-32767/0），
  # CUDA graph 编译期 fatal（r10 实锤）。Qwen3.5 gdn 走 fla/torch 参考实现即可。
  "${PY}" -m pip uninstall -y -q flashinfer-python flashinfer-cubin flashinfer-jit-cache \
    >> "${LOGS}/deps_install.log" 2>&1 || true
  "${PY}" - <<'PY' || { echo "FATAL: dep preflight failed" >&2; exit 1; }
import torch, transformers, vllm, peft
print("DEPS", {"torch": torch.__version__, "tf": transformers.__version__,
               "vllm": vllm.__version__, "peft": peft.__version__,
               "gpus": torch.cuda.device_count()})
assert torch.cuda.device_count() >= 2, "need >=2 GPUs (S2 vLLM + S1 worker)"
import transformers.models.qwen3_5  # tf>=5.6 required for Qwen3.5
import fla  # flash-linear-attention 的导入名是 fla 不是 flash_linear_attention (RSI 坑)
import yaml, fastapi, uvicorn, bm25s
try:
    import flashinfer
    raise SystemExit("FATAL: flashinfer still importable -> gdn kernel will kill EngineCore")
except ImportError:
    pass  # 期望状态
print("DEPS_OK (no flashinfer)")
PY
fi
touch "${STAMPS}/deps_ok"

# ---- 2. SAL 检索服务（自愈：healthz 不通就重启——进程不跨容器） --------------------
export PYTHONPATH="${SAL_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"
RET_PORT=8790
SAL_RETRIEVAL_URL="http://127.0.0.1:${RET_PORT}"
if curl -sf "${SAL_RETRIEVAL_URL}/healthz" > /dev/null 2>&1; then
  log "retrieval already up -> skip start"
else
  log "start SAL retrieval server on :${RET_PORT}"
  "${PY}" - <<PY > "${LOGS}/retrieval_server.log" 2>&1 &
import uvicorn
from search_agent_latency.retrieval.server import create_app
from search_agent_latency.config import load_common
cfg = load_common()
app = create_app("${SAL_ROOT}/artifacts/data/corpus/index",
                 "${SAL_ROOT}/artifacts/data/corpus/public_corpus", cfg)
uvicorn.run(app, host="127.0.0.1", port=${RET_PORT}, log_level="warning")
PY
  RET_PID=$!
  log "retrieval pid=${RET_PID}; waiting healthz"
  UP=0
  for i in $(seq 1 180); do
    curl -sf "${SAL_RETRIEVAL_URL}/healthz" > /dev/null 2>&1 && { UP=1; break; }
    sleep 2
  done
  [ "${UP}" = "1" ] || { echo "FATAL: retrieval server not up (360s)" >&2; tail -30 "${LOGS}/retrieval_server.log" >&2; exit 1; }
  log "retrieval up; version: $(curl -s "${SAL_RETRIEVAL_URL}/version" | head -c 300)"
fi
touch "${STAMPS}/retrieval_ok"

# ---- 3. S1₀ 合并（模型已预下载到共享存储；计算节点无外网） --------------------
# 产物存在性判断（stamps 只作日志提示——容器重建后 pip 包丢失时 stamps 会假 OK，r4 教训）
if [ ! -f "${OUT}/checkpoints/init/s1_0_merged/model.safetensors.index.json" ] && \
   [ ! -f "${OUT}/checkpoints/init/s1_0_merged/model.safetensors" ]; then
  SNAPSHOT="/mnt/songzijun/models/SearchJev-0.8B"
  S1_BASE="/mnt/songzijun/models/Qwen3.5-0.8B"
  test -f "${SNAPSHOT}/adapter/adapter_config.json" || { echo "FATAL: SearchJev snapshot missing (${SNAPSHOT})" >&2; exit 1; }
  test -f "${S1_BASE}/config.json" || { echo "FATAL: Qwen3.5-0.8B base missing (${S1_BASE})" >&2; exit 1; }
  export HF_HUB_OFFLINE=1
  log "merge SearchJev LoRA -> S1₀ (frozen: merge-only, no fresh RL LoRA) via prepare_init"
  (cd "${CODE_ROOT}" && "${PY}" -m scripts.prepare_init \
      --config configs/base.yaml \
      --searchjev-adapter "${SNAPSHOT}" \
      --s1-base "${S1_BASE}" \
      --skip-s2 \
      --out-dir "${OUT}/checkpoints/init" \
      models.s1.s1_merge_only=true \
      models.s2.init_path=/mnt/songzijun/models/Qwen3.5-9B \
      models.s2.tokenizer_path=/mnt/songzijun/models/Qwen3.5-9B \
      models.s2.thinking=false \
      environment.retriever_kind=sal_http \
      environment.retriever_url="${SAL_RETRIEVAL_URL}" \
      environment.corpus_id=hotpot_musique_pooled_v1 \
      environment.corpus_revision=hotpot_musique_pooled_v1_bm25s0.3.15 \
      data.eval_manifest=manifests/heldout_eval.json \
      runtime.mode=real \
  ) > "${LOGS}/prepare_init.log" 2>&1 || { echo "FATAL: prepare_init failed" >&2; tail -30 "${LOGS}/prepare_init.log" >&2; exit 1; }
  tail -5 "${LOGS}/prepare_init.log"
else
  log "S1₀ merged weights already present -> skip merge"
fi
touch "${STAMPS}/init_ok"

# ---- 4. doctor（GPU/模型/检索全绿门） -----------------------------------------
(cd "${CODE_ROOT}" && "${PY}" -m scripts.doctor --config configs/base.yaml \
    models.s1.init_path="${OUT}/checkpoints/init/s1_0_merged" \
    models.s1.tokenizer_path="${OUT}/checkpoints/init/s1_0_merged" \
    models.s1.calibration_path="${OUT}/checkpoints/init/s1_0_merged/calibration.json" \
    models.s2.init_path=/mnt/songzijun/models/Qwen3.5-9B \
    environment.retriever_kind=sal_http \
    environment.retriever_url="${SAL_RETRIEVAL_URL}" \
    runtime.mode=real \
) | tee "${LOGS}/doctor.log" | tail -20

# ---- 5. 32 题 smoke（fail-fast 门；通过判定=行数达标且无 infra/TypeError 垃圾行） --
smoke_ok_flag() {
  local f
  for f in "${OUT}"/smoke/frozen/seed42/eval/*/seed42.jsonl; do
    [ -f "$f" ] || continue
    if [ "$(wc -l < "$f")" -ge 24 ]; then return 0; fi
  done
  return 1
}
if ! smoke_ok_flag; then
  log "smoke: 32-question mini eval (parse/infra gates)"
  (cd "${CODE_ROOT}" && "${PY}" -m scripts.evaluate_all --arm frozen --seed 42 \
      --run-root "${OUT}/smoke" \
      evaluation.eval_smoke_n=32 \
      models.s1.init_path="${OUT}/checkpoints/init/s1_0_merged" \
      models.s1.tokenizer_path="${OUT}/checkpoints/init/s1_0_merged" \
      models.s1.calibration_path="${OUT}/checkpoints/init/s1_0_merged/calibration.json" \
      models.s2.init_path=/mnt/songzijun/models/Qwen3.5-9B \
      models.s2.tokenizer_path=/mnt/songzijun/models/Qwen3.5-9B \
      models.s2.thinking=false \
      environment.retriever_kind=sal_http \
      environment.retriever_url="${SAL_RETRIEVAL_URL}" \
      environment.corpus_id=hotpot_musique_pooled_v1 \
      environment.corpus_revision=hotpot_musique_pooled_v1_bm25s0.3.15 \
      data.eval_manifest=manifests/heldout_eval.json \
      runtime.mode=real \
  ) > "${LOGS}/smoke.log" 2>&1 || { echo "FATAL: smoke failed" >&2; tail -40 "${LOGS}/smoke.log" >&2; exit 1; }
  "${PY}" - "${OUT}/smoke" <<'PY' || { echo "FATAL: smoke gates failed" >&2; exit 1; }
import json, sys, glob
root = sys.argv[1]
rows = [json.loads(l) for f in glob.glob(root + "/**/*.jsonl", recursive=True) for l in open(f)]
if len(rows) < 24:
    raise SystemExit(f"smoke rows too few: {len(rows)} < 24")
pf = sum(1 for r in rows if r.get("parse_failure"))
infra = sum(1 for r in rows if str(r.get("status", "")).startswith("infra"))
zero_search = sum(1 for r in rows if not r.get("n_searches"))
print(f"SMOKE n={len(rows)} parse_failure={pf} ({pf/len(rows):.1%}) infra_error={infra} "
      f"zero_search={zero_search} em_mean={sum(r.get('em', 0) for r in rows)/len(rows):.4f}")
if pf / len(rows) > 0.30:
    raise SystemExit(f"parse failure rate {pf/len(rows):.1%} > 30% — model/format mismatch, aborting formal eval")
if infra > 0:
    raise SystemExit(f"{infra} infra errors in smoke — retrieval/engine unstable, aborting (r5 教训: TypeError 全灭不拦=假 SUCCEED)")
if zero_search:
    raise SystemExit(f"{zero_search}/{len(rows)} rows with 0 searches — every episode must search at least once (spec §5.1)")
PY
  touch "${STAMPS}/smoke_ok"
fi

# ---- 6. 正式评测（hotpot 1000 + musique 1000；完成判定=两个 benchmark JSONL 齐 1000 行） ----
eval_complete() {
  [ -f "${OUT}/runs/frozen/seed42/eval/hotpotqa/seed42.jsonl" ] && \
  [ -f "${OUT}/runs/frozen/seed42/eval/musique/seed42.jsonl" ] && \
  [ "$(wc -l < "${OUT}/runs/frozen/seed42/eval/hotpotqa/seed42.jsonl")" = "1000" ] && \
  [ "$(wc -l < "${OUT}/runs/frozen/seed42/eval/musique/seed42.jsonl")" = "1000" ] && \
  EVAL_OUT="${OUT}" "${PY}" - <<'PYEOF'
import json, os, sys
bad = 0
import os
for f in (os.environ["EVAL_OUT"] + "/runs/frozen/seed42/eval/hotpotqa/seed42.jsonl",
          os.environ["EVAL_OUT"] + "/runs/frozen/seed42/eval/musique/seed42.jsonl"):
    for line in open(f):
        r = json.loads(line)
        if str(r.get("status", "")).startswith("infra") or not r.get("n_searches"):
            bad += 1
sys.exit(1 if bad else 0)
PYEOF
}
if ! eval_complete; then
  log "formal eval start (frozen arm, heldout_eval manifest)"
  (cd "${CODE_ROOT}" && "${PY}" -m scripts.evaluate_all --arm frozen --seed 42 \
      --run-root "${OUT}/runs" \
      models.s1.init_path="${OUT}/checkpoints/init/s1_0_merged" \
      models.s1.tokenizer_path="${OUT}/checkpoints/init/s1_0_merged" \
      models.s1.calibration_path="${OUT}/checkpoints/init/s1_0_merged/calibration.json" \
      models.s2.init_path=/mnt/songzijun/models/Qwen3.5-9B \
      models.s2.tokenizer_path=/mnt/songzijun/models/Qwen3.5-9B \
      models.s2.thinking=false \
      environment.retriever_kind=sal_http \
      environment.retriever_url="${SAL_RETRIEVAL_URL}" \
      environment.corpus_id=hotpot_musique_pooled_v1 \
      environment.corpus_revision=hotpot_musique_pooled_v1_bm25s0.3.15 \
      data.eval_manifest=manifests/heldout_eval.json \
      runtime.mode=real \
  ) 2>&1 | tee "${LOGS}/eval.log" | tail -30
  touch "${STAMPS}/eval_done"
fi

# ---- 7. DONE -----------------------------------------------------------------
"${PY}" - "${OUT}" <<'PY'
import glob, json, sys
out = sys.argv[1]
# 只审计 eval 结果文件（r14 教训:glob runs/** 会把 retrieval_cache 行误判为 bad）
rows = [json.loads(l) for f in glob.glob(out + "/runs/*/seed*/eval/**/seed*.jsonl", recursive=True) if "cache" not in f for l in open(f)]
bad = sum(1 for r in rows if str(r.get("status", "")).startswith("infra") or not r.get("n_searches"))
done = {"status": "SUCCEED" if rows and not bad else "FAILED",
        "n_result_rows": len(rows), "n_bad_rows": bad, "out": out}
open(out + "/DONE.json", "w").write(json.dumps(done, indent=2))
print("DONE:", done)
PY
log "A0 entry complete"
