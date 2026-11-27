#!/usr/bin/env bash
# cloudml_entry_dual_train.sh —— S1/S2 五路实验 A1/A2 训练 entry（CloudML 4node32gpu pri5）。
#
# 用法: SAL_ARM=s1_only|s2_only bash cloudml_entry_dual_train.sh
#       （可选 OUT=<新输出根> TRAIN_ITERS=2500 CKPT_EVERY=100）
# 流程: 依赖自愈 → SAL 检索服务（node0）→ S1₀/S2 路径准备 → 32 题 smoke（fail-fast）→
#       训练（默认 2500 outer iters=2 epoch，每 100 iter 存 checkpoint，reward=v1.2 binary_em）→ DONE.json。
# v1.2（2026-11-07）：A2 r9 重训——reward 三档 1.1/0.1/0（binary EM + 0.1 格式分，无油耗项）；
# 训练时长 ~80h（r9 实测 ~1.9min/iter × 2500），旧行为（32 iters/v1.1 F1）可用
# TRAIN_ITERS=32 + 去 experiment.protocol_revision/reward.task_metric 覆盖恢复（须新 OUT）。
# 主进程在 node0：rollout vLLM(S2 cuda:0) + S1 训练(cuda:1) + S2 replay(cuda:2)；
# 其余节点/卡保留（本初版单协调器进程不数据并行，规格 §10.5 S1 单卡初版，S2 replay 同构）。
set -euo pipefail

CODE_ROOT="/mnt/songzijun/SearchAgent-PostTraining/experiments/dual_search_joint"
SAL_ROOT="/mnt/songzijun/SearchAgent-PostTraining/search_agent_latency"
ARM="${SAL_ARM:?SAL_ARM must be s1_only or s2_only}"
OUT="${OUT:-/mnt/songzijun/outputs/dual_${ARM}_4n32g_20261105_r1}"
LOGS="${OUT}/logs"
STAMPS="${OUT}/stamps"
mkdir -p "${LOGS}" "${STAMPS}"
# CloudML 只注 MASTER_ADDR+NODE_RANK（fallback PET_NODE_RANK/NODE_INDEX，SAL entry 同款）；
# 缺失即 FATAL——默认 0 会让 4 个节点全当 node0（r6-A2 实锤：4 份训练同时写同一 OUT）
NODE_RANK="${NODE_RANK:-${PET_NODE_RANK:-${NODE_INDEX:-}}}"
if [ -z "${NODE_RANK:-}" ]; then
  echo "FATAL: NODE_RANK not set (each pod needs 0..3)" >&2
  exit 1
fi

log() { echo "[$(date '+%F %T')] node${NODE_RANK} $*" | tee -a "${LOGS}/entry.n${NODE_RANK}.log"; }

# r20-A2 (2026-11-21) 碎片化 OOM：变长 chunk 碎块跨 400+ iters 打毛 allocator
# 池（qw7ta iter421：7.95GB reserved-unallocated）。expandable_segments 从
# 分配器层面治本；vllm 0.19.1 + 本布局（vLLM cuda:0 / trainer cuda:2）与
# A1 r16 同款已验证安全（CLAUDE.md 的冲突警告只针对 vllm 0.8.5）。
export PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-expandable_segments:True}"

test -f "${CODE_ROOT}/configs/base.yaml" || { echo "FATAL: module missing" >&2; exit 1; }
log "dual ${ARM} training entry start; OUT=${OUT}"

PY="$(command -v python3)"
INTERNAL_PIP="https://pkgs.d.xiaomi.net/artifactory/api/pypi/pypi-virtual/simple"

# ---- 1. 依赖自愈（与 A0 entry 相同配方：torch2.10.0/tf5.17.0/vllm0.19.1/peft/fla0.6.0/无 flashinfer） ----
if "${PY}" - <<'PY' 2>/dev/null
import torch, transformers, vllm, peft, yaml, fastapi, uvicorn, bm25s, fla
assert torch.cuda.device_count() >= 8
import triton
assert tuple(int(x) for x in triton.__version__.split(".")[:2]) >= (3, 7), (
    f"triton {triton.__version__} < 3.7: fla gated chunk_bwd_dqkwg wrong results on Hopper (#640)")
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
    "flash-linear-attention==0.6.0" > "${LOGS}/deps_install.n${NODE_RANK}.log" 2>&1
  # torch 2.10.0 hard-pins triton==3.6.0 (exact) — but fla 0.6.0 requires >=3.7.1
  # for the Hopper gated-chunk backward kernel (#640). Override in-place with
  # --no-deps (no resolver): training never invokes torch.compile, so torch's
  # pin is inert; vllm 0.19.1 accepts triton>=3.2.
  "${PY}" -m pip install --no-cache-dir -q --index-url "${INTERNAL_PIP}" \
    --no-deps "triton==3.8.0" >> "${LOGS}/deps_install.n${NODE_RANK}.log" 2>&1
  "${PY}" -m pip uninstall -y -q flashinfer-python flashinfer-cubin flashinfer-jit-cache \
    >> "${LOGS}/deps_install.n${NODE_RANK}.log" 2>&1 || true
  "${PY}" -c "import torch, vllm, peft, fla, yaml; assert torch.cuda.device_count() >= 8; print('DEPS_OK')" \
    || { echo "FATAL: dep preflight failed" >&2; exit 1; }
fi

# ---- 2. node0: SAL 检索服务；其余节点 healthz 等待 ----
export PYTHONPATH="${SAL_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"
if [ "${NODE_RANK}" = "0" ]; then
  RET_PORT=8790
  SAL_RETRIEVAL_URL="http://127.0.0.1:${RET_PORT}"
  if ! curl -sf "${SAL_RETRIEVAL_URL}/healthz" > /dev/null 2>&1; then
    log "start SAL retrieval server"
    "${PY}" - <<PY > "${LOGS}/retrieval_server.log" 2>&1 &
import uvicorn
from search_agent_latency.retrieval.server import create_app
from search_agent_latency.config import load_common
app = create_app("${SAL_ROOT}/artifacts/data/corpus/index",
                 "${SAL_ROOT}/artifacts/data/corpus/public_corpus", load_common())
uvicorn.run(app, host="0.0.0.0", port=${RET_PORT}, log_level="warning")
PY
    for i in $(seq 1 180); do curl -sf "${SAL_RETRIEVAL_URL}/healthz" >/dev/null 2>&1 && break; sleep 2; done
    curl -sf "${SAL_RETRIEVAL_URL}/healthz" >/dev/null || { echo "FATAL: retrieval down" >&2; exit 1; }
  fi
  log "retrieval up"
  touch "${STAMPS}/retrieval_ok"
else
  # 非 node0：本 entry 初版单协调器，无任务，等待哨兵后退出（避免空烧 GPU）
  # 2500 iter × ~5min/iter ≈ 210h，sleep 600 × 1400 = 233h（余量 >10%）；曾用 sleep 300×60=5h
  # 导致 node1 提前退场、PyTorchJob 判 succeed 拆掉 master（r17 elu3s 事故，iter77/2500 假成功）
  log "non-zero node: standby (single-coordinator initial version)"
  for i in $(seq 1 1400); do
    [ -f "${STAMPS}/train_done" ] && break
    sleep 600
  done
  log "standby exit"
  exit 0
fi

# ---- 3. S1₀ merge（产物存在性判断） ----
if [ ! -f "${OUT}/checkpoints/init/s1_0_merged/model.safetensors" ] && \
   [ ! -f "${OUT}/checkpoints/init/s1_0_merged/model.safetensors.index.json" ]; then
  export HF_HUB_OFFLINE=1
  log "merge S1₀"
  (cd "${CODE_ROOT}" && "${PY}" -m scripts.prepare_init \
      --config configs/base.yaml \
      --searchjev-adapter /mnt/songzijun/models/SearchJev-0.8B \
      --s1-base /mnt/songzijun/models/Qwen3.5-0.8B \
      --skip-s2 --out-dir "${OUT}/checkpoints/init" \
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
  ) > "${LOGS}/prepare_init.log" 2>&1 || { echo "FATAL: prepare_init failed" >&2; tail -20 "${LOGS}/prepare_init.log" >&2; exit 1; }
else
  log "S1₀ already present"
fi
# init_pair.json 完整性：缺失或缺 s2.files_hash（旧格式）则轻量重建——
# 只读已有 s1_0_manifest + hash S2₀ 目录写 manifest，绝不重跑 merge（r6-A1 教训：
# 重跑会把 s1_0_merged 当 base 再 merge 且可能撞 JuiceFS 瞬时空 JSON）
if [ ! -f "${OUT}/checkpoints/init/init_pair.json" ] || ! "${PY}" -c "
import json, sys
m = json.load(open('${OUT}/checkpoints/init/init_pair.json'))
sys.exit(0 if m.get('s2', {}).get('files_hash') and m.get('s1', {}).get('files_hash') else 1)
" 2>/dev/null; then
  log "(re)build init_pair.json (lightweight, no re-merge)"
  "${PY}" - "${OUT}/checkpoints/init" <<'PY'
import json, sys
from pathlib import Path
sys.path.insert(0, "/mnt/songzijun/SearchAgent-PostTraining/experiments/dual_search_joint")
from common.hashing import hash_dir

init = Path(sys.argv[1])
s1_man = json.load(open(init / "s1_0_manifest.json"))
s1_merged = Path(s1_man["merged_dir"])
pair = {
    "status": "OK",
    "protocol_revision": "v1.2",  # manifest build era; S1₀/S2₀ weights unchanged from v1.1 (reward-only change)
    "s1": {"init_path": str(s1_merged), "adapter_dir": None,
           "files_hash": s1_man.get("merged_files_hash") or hash_dir(s1_merged),
           "mode": s1_man.get("mode")},
    "s2": {"init_path": "/mnt/songzijun/models/Qwen3.5-9B",
           "adapter_dir": None,
           "files_hash": hash_dir(Path("/mnt/songzijun/models/Qwen3.5-9B")),
           "note": "frozen S2₀ (no fresh RL LoRA); hash recorded for pair validation"},
}
out = init / "init_pair.json"
tmp = out.with_suffix(".json.tmp")
tmp.write_text(json.dumps(pair, indent=1))
tmp.rename(out)
print("init_pair.json written:", out)
PY
fi

# ---- 4. 32 题 smoke（fail-fast 门；复用 A0 entry 的门逻辑） ----
smoke_ok_flag() {
  local f
  for f in "${OUT}"/smoke/${ARM}/seed42/eval/*/seed42.jsonl; do
    [ -f "$f" ] || continue
    [ "$(wc -l < "$f")" -ge 24 ] && return 0
  done
  return 1
}
if ! smoke_ok_flag; then
  log "smoke 32q (arm=${ARM} rollout+training dry path)"
  (cd "${CODE_ROOT}" && "${PY}" -m scripts.evaluate_all --arm "${ARM}" --seed 42 \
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
  ) > "${LOGS}/smoke.log" 2>&1 || { echo "FATAL: smoke failed" >&2; tail -30 "${LOGS}/smoke.log" >&2; exit 1; }
  sync; sleep 10  # JuiceFS flush lag: gate reads right after the eval process exits (r6-A2: 半截 JSONL)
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
        time.sleep(8)  # JuiceFS flush lag — retry reads
if rows is None: raise SystemExit("smoke gate: unreadable JSONL after retries")
if len(rows) < 24: raise SystemExit(f"smoke rows {len(rows)} < 24")
infra = sum(1 for r in rows if str(r.get("status","")).startswith("infra"))
zs = sum(1 for r in rows if not r.get("n_searches"))
print(f"SMOKE n={len(rows)} infra={infra} zero_search={zs}")
if infra or zs: raise SystemExit("smoke gate: infra/zero-search rows present")
PY
fi

# ---- 5. 训练（2 epoch：10000 题×2 / 8 题/iter = 2500 outer iters，每 100 iter checkpoint；----
# ----      reward=protocol v1.2 binary_em（1.1/0.1/0 三档，无油耗项，2026-11-07 A2 retrain）） ----
# r9（32 iters=0.026 epoch）reward 平坦 + eval 持平的两大修：奖励三档化（格式失败有梯度）+ 数据覆盖率 2.56%→200%
TRAIN_ITERS="${TRAIN_ITERS:-2500}"
# r17 教训：100 iter ≈ 5-8h 敞口，死在 iter77 时 0 个 committed pair 全损。
# 25 iter ≈ 1.2-2h：崩一次最多丢 25 iter；2500 iter 共 100 个 pair 目录（~24GB，可接受）。
CKPT_EVERY="${CKPT_EVERY:-25}"

# ---- 5b. 脏 OUT 守卫：有 iterations 记录但无 committed pair ⇒ 复用必混 provenance ----
# （合法 resume 场景 = jsonl 有行且存在 committed pair，由 train.py 从 last pair 续跑，不拦）
"${PY}" - "${OUT}" "${ARM}" <<'PY' || { echo "FATAL: dirty OUT — use a fresh OUT root" >&2; exit 1; }
import glob, json, sys
out, arm = sys.argv[1], sys.argv[2]
n_rows = 0
path = f"{out}/runs/{arm}/seed42/iterations.jsonl"
try:
    with open(path) as f:
        n_rows = sum(1 for l in f if l.strip())
except FileNotFoundError:
    pass
committed = 0
# pair 真实路径是 runs/{arm}/seed42/checkpoints/（OUT 顶层 checkpoints/ 只放
# init）；r21 首个非 fresh OUT 复用实锤顶层路径 glob 恒 0 → 合法 resume 被误杀
for m in glob.glob(f"{out}/runs/{arm}/seed42/checkpoints/pair_*/manifest.json"):
    try:
        if json.loads(open(m).read()).get("checkpoint_status") == "committed":
            committed += 1
    except Exception:
        pass
if n_rows and not committed:
    raise SystemExit(f"OUT has {n_rows} iteration rows but 0 committed pair "
                     f"(dead-weight provenance); refusing to reuse")
print(f"OUT guard ok: rows={n_rows} committed_pairs={committed}")
PY
log "training start: arm=${ARM} iters=${TRAIN_ITERS} Q=8 G=8 ckpt_every=${CKPT_EVERY} reward=binary_em(v1.2)"
(cd "${CODE_ROOT}" && "${PY}" -m scripts.train --arm "${ARM}" --run-root "${OUT}/runs" \
    experiment.protocol_revision=v1.2 \
    reward.task_metric=binary_em \
    training.outer_iterations="${TRAIN_ITERS}" \
    training.questions_per_outer_iteration=8 \
    training.group_size=8 \
    training.interval_outer_iterations="${CKPT_EVERY}" \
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
    data.train_manifest=manifests/train.json \
    data.eval_manifest=manifests/heldout_eval.json \
    init_pair_manifest="${OUT}/checkpoints/init/init_pair.json" \
    runtime.mode=real \
    runtime.group_parallel=true \
    runtime.rollout_max_concurrency=64 \
    runtime.vllm_data_parallel_size=4 \
    runtime.devices.vllm="cuda:0" \
    runtime.devices.s1="cuda:4" \
    runtime.devices.s2_trainer="cuda:5" \
    runtime.vllm_gpu_memory_utilization_train=0.85 \
) 2>&1 | tee "${LOGS}/train.log" | tail -40
touch "${STAMPS}/train_done"

# ---- 6. DONE（强校验：iter 数达标 + 最后 committed pair 对齐才算 SUCCEED；r17 教训：
# ----      旧门 iters 非空即 SUCCEED，77/2500 假成功无告警） ----
"${PY}" - "${OUT}" "${ARM}" "${TRAIN_ITERS}" <<'PY'
import glob, json, os, sys
out, arm, train_iters = sys.argv[1], sys.argv[2], int(sys.argv[3])
it_path = f"{out}/runs/{arm}/seed42/iterations.jsonl"
iters = []
if os.path.isfile(it_path):
    for line in open(it_path):
        line = line.strip()
        if line:
            try:
                iters.append(json.loads(line))
            except json.JSONDecodeError:
                pass  # JuiceFS flush lag: trailing half line ignored (head rows committed)
committed = []
# pair 真实路径是 runs/{arm}/seed42/checkpoints/（OUT 顶层 checkpoints/ 只放
# init）；与上方脏 OUT 守卫同款路径——旧 glob 顶层恒 0 → 满额训练也误判
# NO_COMMITTED_CKPT 假失败（r21 探索发现，2026-11-24 修复）
for m in sorted(glob.glob(f"{out}/runs/{arm}/seed42/checkpoints/pair_*/manifest.json")):
    try:
        d = json.loads(open(m).read())
        if d.get("checkpoint_status") == "committed":
            committed.append(int(d["outer_iteration"]))
    except Exception:
        pass
last_pair = committed[-1] if committed else None
if not iters:
    status = "EMPTY"
elif last_pair is None:
    status = "NO_COMMITTED_CKPT"
elif len(iters) < train_iters or last_pair < train_iters:
    status = "PARTIAL"
else:
    status = "SUCCEED"
done = {"status": status, "arm": arm, "train_iters_expected": train_iters,
        "n_iterations_logged": len(iters), "last_committed_pair": last_pair,
        "n_committed_pairs": len(committed), "out": out}
open(f"{out}/DONE.json", "w").write(json.dumps(done, indent=2))
print("DONE:", done)
if status != "SUCCEED":
    sys.exit(1)  # entry 非 0 退出 → CloudML 判 FAILED，杜绝假成功
PY
log "entry complete"
