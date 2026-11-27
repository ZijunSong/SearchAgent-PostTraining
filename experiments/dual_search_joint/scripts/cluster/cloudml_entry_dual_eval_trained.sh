#!/usr/bin/env bash
# cloudml_entry_dual_eval_trained.sh —— 训练后 arm 的正式评测 entry（A2 先行；A1/A4 复用）。
#
# 用法: EVAL_ARM=s2_only TRAINED_S2_ADAPTER=<adapter dir> bash cloudml_entry_dual_eval_trained.sh
#       （A1 时换 EVAL_ARM=s1_only + TRAINED_S1_ADAPTER）
# 流程: 依赖自愈 → merge 训练 LoRA 进底座（完整权重，与 A0 引擎路径同构）→ SAL 检索 →
#       doctor → 32 题 smoke（门）→ 正式 eval（hotpot 1000 + musique 1000，greedy/argmax）→ DONE.json。
set -euo pipefail

CODE_ROOT="/mnt/songzijun/SearchAgent-PostTraining/experiments/dual_search_joint"
SAL_ROOT="/mnt/songzijun/SearchAgent-PostTraining/search_agent_latency"
ARM="${EVAL_ARM:?EVAL_ARM must be s1_only|s2_only|joint}"
OUT="${OUT:-/mnt/songzijun/outputs/dual_${ARM}_eval_20261106_r1}"
LOGS="${OUT}/logs"
STAMPS="${OUT}/stamps"
mkdir -p "${LOGS}" "${STAMPS}"

log() { echo "[$(date '+%F %T')] $*" | tee -a "${LOGS}/entry.log"; }

test -f "${CODE_ROOT}/configs/base.yaml" || { echo "FATAL: module missing" >&2; exit 1; }
log "dual ${ARM} trained-eval entry start; OUT=${OUT}"

PY="$(command -v python3)"
INTERNAL_PIP="https://pkgs.d.xiaomi.net/artifactory/api/pypi/pypi-virtual/simple"

# ---- 1. 依赖自愈（与 A0/train entry 相同配方） --------------------------------
if "${PY}" - <<'PY' 2>/dev/null
import torch, transformers, vllm, peft, yaml, fastapi, uvicorn, bm25s, fla
assert torch.cuda.device_count() >= 2
import triton
assert tuple(int(x) for x in triton.__version__.split(".")[:3]) >= (3, 8, 0), (
    f"triton {triton.__version__} < 3.8: fla Hopper #640 autotuner TypeError (kox8f/xv1bd); re-run deps install")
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
  # torch 2.10.0 hard-pins triton==3.6.0 — fla 0.6.0 Hopper autotuner dies with
  # TypeError: 'NoneType' object is not a mapping on 3.6 (kox8f smoke 实锤).
  # Override with --no-deps (same two-step recipe as the train entry).
  "${PY}" -m pip install --no-cache-dir -q --index-url "${INTERNAL_PIP}" \
    --no-deps "triton==3.8.0" >> "${LOGS}/deps_install.log" 2>&1
  "${PY}" -m pip uninstall -y -q flashinfer-python flashinfer-cubin flashinfer-jit-cache \
    >> "${LOGS}/deps_install.log" 2>&1 || true
  "${PY}" -c "import torch, vllm, peft, fla, yaml, triton; assert torch.cuda.device_count() >= 2; assert tuple(int(x) for x in triton.__version__.split('.')[:3]) >= (3, 8, 0), f'triton {triton.__version__} < 3.8 after reinstall'; print('DEPS_OK triton', triton.__version__)" \
    || { echo "FATAL: dep preflight failed" >&2; exit 1; }
fi

# ---- 2. SAL 检索服务 ----------------------------------------------------------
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

# ---- 3. merge 训练 LoRA -> 完整权重（产物存在性判断；与 A0 引擎路径同构） --------
S2_MODEL="/mnt/songzijun/models/Qwen3.5-9B"
if [ "${ARM}" = "s2_only" ] || [ "${ARM}" = "joint" ]; then
  TRAINED_S2_ADAPTER="${TRAINED_S2_ADAPTER:?TRAINED_S2_ADAPTER required for ${ARM}}"
  test -f "${TRAINED_S2_ADAPTER}/adapter_config.json" || { echo "FATAL: adapter missing" >&2; exit 1; }
fi
if [ "${ARM}" = "s1_only" ] || [ "${ARM}" = "joint" ]; then
  TRAINED_S1_ADAPTER="${TRAINED_S1_ADAPTER:?TRAINED_S1_ADAPTER required for ${ARM}}"
  test -f "${TRAINED_S1_ADAPTER}/adapter_config.json" || { echo "FATAL: adapter missing" >&2; exit 1; }
fi

EVAL_S2_PATH="${S2_MODEL}"
if [ -n "${TRAINED_S2_ADAPTER:-}" ] && \
   { [ ! -f "${OUT}/checkpoints/s2_trained_merged/model.safetensors" ] && \
     [ ! -f "${OUT}/checkpoints/s2_trained_merged/model.safetensors.index.json" ]; }; then
  log "merge trained S2 adapter -> full weights"
  (cd "${CODE_ROOT}" && "${PY}" - <<PY
import sys
sys.path.insert(0, "${CODE_ROOT}")
import torch
from transformers import AutoTokenizer
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForConditionalGeneration
from peft import PeftModel

base = "${S2_MODEL}"
adapter = "${TRAINED_S2_ADAPTER}"
out = "${OUT}/checkpoints/s2_trained_merged"
# MUST use the multimodal class: AutoModelForCausalLM silently drops the
# visual branch → vLLM (multimodal config) then finds ~500 visual.* weights
# uninitialized (attempt3 root cause). Text-only LoRA targets are untouched.
model = Qwen3_5ForConditionalGeneration.from_pretrained(base, torch_dtype=torch.bfloat16)
model = PeftModel.from_pretrained(model, adapter)
model = model.merge_and_unload()
tok = AutoTokenizer.from_pretrained(base)
model.save_pretrained(out)
tok.save_pretrained(out)
print("merged (full multimodal weights) ->", out)
PY
  ) > "${LOGS}/merge_s2.log" 2>&1 || { echo "FATAL: s2 merge failed" >&2; tail -20 "${LOGS}/merge_s2.log" >&2; exit 1; }
  # transformers merge 重写 config（qwen3_5→qwen3_5_text, vLLM 拒载）且不存
  # processor 文件（vLLM/AutoProcessor 要 preprocessor_config）——全部从底座还原
  for f in config.json generation_config.json preprocessor_config.json video_preprocessor_config.json chat_template.jinja; do
    [ -f "${S2_MODEL}/$f" ] && cp "${S2_MODEL}/$f" "${OUT}/checkpoints/s2_trained_merged/$f"
  done
  log "s2 merged + base config/processor files restored"
fi
[ -f "${OUT}/checkpoints/s2_trained_merged/model.safetensors" ] && EVAL_S2_PATH="${OUT}/checkpoints/s2_trained_merged"

# S1: A0/A2 用冻结 S1₀（r15 的 merge 产物）；A1/joint 时 merge 训练 adapter
EVAL_S1_PATH="/mnt/songzijun/outputs/dual_search_joint_a0_v11_20261105_r15/checkpoints/init/s1_0_merged"
if [ -n "${TRAINED_S1_ADAPTER:-}" ] && \
   { [ ! -f "${OUT}/checkpoints/s1_trained_merged/model.safetensors" ] && \
     [ ! -f "${OUT}/checkpoints/s1_trained_merged/model.safetensors.index.json" ]; }; then
  log "merge trained S1 adapter -> full weights"
  export MERGE_ARM="${ARM}"
  (cd "${CODE_ROOT}" && "${PY}" - <<PY
import os, sys
sys.path.insert(0, "${CODE_ROOT}")
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

base = "${EVAL_S1_PATH}"
adapter = "${TRAINED_S1_ADAPTER}"
out = "${OUT}/checkpoints/s1_trained_merged"
# joint 的 S1 侧是 Qwen3.5 多模态包装类；s1_only 的底座是纯文本 causal LM。
# 注意：bash 变量只能做字符串插值，比较必须用 Python 原生 ==（r22 修复：
# 曾写 bash 单等号 "…} = "joint" 进 heredoc → SyntaxError，t6jyq 首跑实锤）
if os.environ.get("MERGE_ARM") == "joint":
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForConditionalGeneration
    model = Qwen3_5ForConditionalGeneration.from_pretrained(base, torch_dtype=torch.bfloat16)
else:
    model = AutoModelForCausalLM.from_pretrained(base, torch_dtype=torch.bfloat16)
model = PeftModel.from_pretrained(model, adapter)
model = model.merge_and_unload()
tok = AutoTokenizer.from_pretrained(base)
model.save_pretrained(out)
tok.save_pretrained(out)
print("merged ->", out)
PY
  ) > "${LOGS}/merge_s1.log" 2>&1 || { echo "FATAL: s1 merge failed" >&2; tail -20 "${LOGS}/merge_s1.log" >&2; exit 1; }
  # calibration.json/label_space*.json 是 s1_0_merged 的 runtime 依赖（smoke/eval 都读
  # EVAL_S1_PATH/calibration.json），save_pretrained 不会带出来，必须从底座还原
  for f in config.json generation_config.json preprocessor_config.json video_preprocessor_config.json chat_template.jinja calibration.json label_space.json label_space_project.json; do
    [ -f "${EVAL_S1_PATH}/$f" ] && cp "${EVAL_S1_PATH}/$f" "${OUT}/checkpoints/s1_trained_merged/$f"
  done
  log "s1 merged + base config/processor/calibration files restored"
fi
[ -f "${OUT}/checkpoints/s1_trained_merged/model.safetensors" ] && EVAL_S1_PATH="${OUT}/checkpoints/s1_trained_merged"
test -f "${EVAL_S1_PATH}/config.json" || { echo "FATAL: S1 eval path missing" >&2; exit 1; }
log "eval paths: S1=${EVAL_S1_PATH} S2=${EVAL_S2_PATH}"

# ---- 4. 32 题 smoke（门） ------------------------------------------------------
smoke_ok_flag() {
  # 内容有效判定（非文件存在——r5/A2-eval 两现假放行）：≥24 行且 0 infra/zero-search
  local f
  for f in "${OUT}"/smoke/${ARM}/seed42/eval/*/seed42.jsonl; do
    [ -f "$f" ] || continue
    if [ "$(wc -l < "$f")" -ge 24 ] && \
       "${PY}" -c "
import json, sys
rows = [json.loads(l) for l in open('$f')]
bad = sum(1 for r in rows if str(r.get('status','')).startswith('infra') or not r.get('n_searches'))
sys.exit(1 if bad else 0)
" 2>/dev/null; then
      return 0
    fi
  done
  return 1
}
if ! smoke_ok_flag; then
  log "smoke 32q"
  (cd "${CODE_ROOT}" && "${PY}" -m scripts.evaluate_all --arm "${ARM}" --seed 42 \
      --run-root "${OUT}/smoke" \
      evaluation.eval_smoke_n=32 \
      models.s1.init_path="${EVAL_S1_PATH}" \
      models.s1.tokenizer_path="${EVAL_S1_PATH}" \
      models.s1.calibration_path="${EVAL_S1_PATH}/calibration.json" \
      models.s2.init_path="${EVAL_S2_PATH}" \
      models.s2.tokenizer_path="${S2_MODEL}" \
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

# ---- 5. 正式 eval --------------------------------------------------------------
log "formal eval start (arm=${ARM}, trained checkpoints)"
(cd "${CODE_ROOT}" && "${PY}" -m scripts.evaluate_all --arm "${ARM}" --seed 42 \
    --run-root "${OUT}/runs" \
    models.s1.init_path="${EVAL_S1_PATH}" \
    models.s1.tokenizer_path="${EVAL_S1_PATH}" \
    models.s1.calibration_path="${EVAL_S1_PATH}/calibration.json" \
    models.s2.init_path="${EVAL_S2_PATH}" \
    models.s2.tokenizer_path="${S2_MODEL}" \
    models.s2.thinking=false \
    environment.retriever_kind=sal_http \
    environment.retriever_url="${SAL_RETRIEVAL_URL}" \
    environment.corpus_id=hotpot_musique_pooled_v1 \
    environment.corpus_revision=hotpot_musique_pooled_v1_bm25s0.3.15 \
    data.eval_manifest=manifests/heldout_eval.json \
    runtime.mode=real \
) 2>&1 | tee "${LOGS}/eval.log" | grep -vE "EngineCore|WARNING|Capturing|Loading|INFO |it/s" | tail -15
sync; sleep 5

# ---- 6. DONE -------------------------------------------------------------------
"${PY}" - "${OUT}" "${ARM}" <<'PY'
import glob, json, sys
out, arm = sys.argv[1], sys.argv[2]
files = [f for f in glob.glob(out + "/runs/*/seed*/eval/**/seed*.jsonl", recursive=True) if "cache" not in f]
rows = [json.loads(l) for f in files for l in open(f)]
bad = sum(1 for r in rows if str(r.get("status", "")).startswith("infra") or not r.get("n_searches"))
done = {"status": "SUCCEED" if len(rows) == 2000 and not bad else "FAILED",
        "arm": arm, "n_result_rows": len(rows), "n_bad_rows": bad, "out": out}
open(out + "/DONE.json", "w").write(json.dumps(done, indent=2))
print("DONE:", done)
PY
log "entry complete"
