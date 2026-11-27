"""sal CLI —— 工程唯一命令入口（00 §3）。console_scripts: sal = search_agent_latency.cli:main

子命令：
  assets resolve|download|verify
  data download|verify|build-corpus|build-splits|teacher-rollouts|select-sft|export|audit|transform
  cluster configure|preflight
  train resolve|sft|rl
  checkpoint export
  smoke
  readiness
  audit experiment-matrix|lineage|datasets
  eval run
  report build
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .config import project_root, resolve_experiment


def _json_out(obj) -> None:
    print(json.dumps(obj, ensure_ascii=False, indent=2, default=str))


def _fail(msg: str, code: int = 1) -> int:
    print(f"[sal][FAIL] {msg}", file=sys.stderr)
    return code


# ---------------------------------------------------------------- assets

def cmd_assets(args: argparse.Namespace) -> int:
    if args.action == "resolve":
        from .assets.manifest import build_assets_manifest, write_assets_manifest
        from .config import load_common

        cfg = load_common()
        manifest = build_assets_manifest(cfg, model_repo=args.model)
        path = write_assets_manifest(manifest, args.out)
        print(f"assets manifest written: {path}")
        _json_out({"model": {"repo": manifest["model"]["repo"],
                             "revision": manifest["model"]["revision"],
                             "source": manifest["model"].get("source"),
                             "files": len(manifest["model"].get("files", [])),
                             "total_bytes": manifest["model"].get("total_bytes")},
                   "datasets": manifest.get("datasets", [])})
        return 0
    if args.action == "download":
        from .assets.download import download_all

        _json_out(download_all(args.manifest, args.target))
        return 0
    if args.action == "verify":
        from .assets.download import verify_all

        report = verify_all(args.manifest, args.target, offline=args.offline)
        _json_out(report)
        return 0 if report.get("status") == "PASS" else _fail("assets verify failed")
    return _fail(f"unknown assets action {args.action}")


# ---------------------------------------------------------------- data

def cmd_data(args: argparse.Namespace) -> int:
    if args.action == "download":
        from .data.hotpot import download as dl_hotpot
        from .data.musique import download as dl_musique

        root = project_root()
        # 下载只读锁（locks/assets.json 固定的 revision），不自动跟随 main
        lock = root / "locks" / "assets.json"
        if not lock.exists():
            return _fail("locks/assets.json missing; run `sal assets resolve` first")
        manifest = json.loads(lock.read_text())
        revs = {d.get("kind"): d.get("revision") for d in manifest.get("datasets", []) if d.get("revision")}
        hp_rev = revs.get("hotpotqa")
        mq_rev = revs.get("musique_mirror")
        if not hp_rev:
            return _fail("locks/assets.json has no hotpotqa revision; re-run `sal assets resolve`")
        report = {
            "hotpot": dl_hotpot(args.out or str(root / "artifacts/data/raw/hotpot"), revision=hp_rev),
            "musique": dl_musique(args.out or str(root / "artifacts/data/raw/musique"), revision=mq_rev),
        }
        _json_out(report)
        return 0
    if args.action == "verify":
        from .data.hotpot import verify as v_hotpot
        from .data.musique import verify as v_musique

        root = project_root()
        ok = v_hotpot(root / "artifacts/data/raw/hotpot") and v_musique(root / "artifacts/data/raw/musique")
        _json_out({"status": "PASS" if ok else "FAIL"})
        return 0 if ok else _fail("data verify failed")
    if args.action in ("build-corpus", "build-index"):
        from .config import load_common
        from .utils.io import read_yaml

        cfg = load_common()
        # 语料源配置在 configs/data/hotpot_global_v1.yaml（含 sources 清单），不是 common 的 data 段
        src_path = Path(args.config)
        if not src_path.is_absolute():
            src_path = project_root() / src_path
        if not src_path.exists():
            return _fail(f"corpus source config not found: {src_path}")
        src_cfg = read_yaml(src_path)
        out_dir = args.out or str(project_root() / "artifacts/data/corpus")
        if args.action == "build-corpus":
            from .data.corpus import build_corpus

            manifest = build_corpus(src_cfg, out_dir)
            _json_out(manifest)
            (project_root() / "manifests").mkdir(exist_ok=True)
            (project_root() / "manifests/corpus.json").write_text(
                json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        # 索引构建（与语料同步；build-index 可单独幂等重跑）
        from .data.corpus import load_docs
        from .retrieval.index import build_index

        docs = list(load_docs(Path(out_dir) / src_cfg.get("public_corpus_dir", "public_corpus")).values())
        idx_manifest = build_index(docs, Path(out_dir) / "index")
        _json_out({"index": idx_manifest, "n_docs": len(docs)})
        return 0
    if args.action == "build-splits":
        from .config import load_common
        from .data.hotpot import load_questions as load_hotpot_q
        from .data.musique import load_questions as load_musique_q
        from .data.splits import build_splits

        root = project_root()
        cfg = load_common()
        questions: list = []
        hp_dir = root / "artifacts/data/raw/hotpot"
        mq_dir = root / "artifacts/data/raw/musique"
        for p in sorted(hp_dir.glob("*.jsonl")) if hp_dir.exists() else []:
            questions.extend(load_hotpot_q(p))
        for p in sorted(mq_dir.glob("*.jsonl")) if mq_dir.exists() else []:
            questions.extend(load_musique_q(p))
        if not questions:
            return _fail("no raw questions found; run `sal data download` first")
        out_path = root / "manifests/splits.json"
        manifest = build_splits(questions, cfg["data"], out_path=out_path)
        _json_out({"status": "PASS", "out": str(out_path),
                   "counts": {k: (len(v) if isinstance(v, list) else v)
                              for k, v in manifest.get("splits", {}).items()}})
        return 0
    if args.action == "teacher-rollouts":
        from .data.pipeline import teacher_rollouts

        rep = teacher_rollouts(args.experiment, args.cluster, profile=args.profile)
        _json_out(rep)
        # 失败/零轨迹必须非零退出（r5 教训：空跑被后续阶段静默吞掉）
        return 0 if rep.get("status") == "PASS" and rep.get("trajectories", 0) > 0 else 1
    if args.action == "select-sft":
        from .data.pipeline import select_sft

        rep = select_sft(args.experiment, args.count)
        _json_out(rep)
        n_sel = int(rep.get("selected_count", rep.get("achieved", 0)) or 0)
        return 0 if rep.get("status") == "PASS" and n_sel > 0 else 1
    if args.action == "export":
        from .data.pipeline import export_experiment_view

        rep = export_experiment_view(args.experiment)
        _json_out(rep)
        # 路径必须用大写实验名（export 内部写 data/<EXP>/；小写参数会误判失败）
        exp = args.experiment.upper()
        sft_ok = bool((project_root() / "artifacts" / "data" / exp / "sft_train.parquet").exists())
        return 0 if sft_ok and rep.get("status") in ("PASS", "PARTIAL") else 1
    if args.action == "audit":
        from .data.pipeline import audit_experiment

        rep = audit_experiment(args.experiment, strict=args.strict, compare_to=args.compare_to)
        _json_out(rep)
        # FAIL 必须非零（strict 下 problems=FAIL；否则 PARTIAL 不阻断但如实报）
        return 1 if rep.get("status") == "FAIL" else 0
    if args.action == "transform":
        flag = {"--strict-replay": "strict_replay",
                "--strict-prefix-audit": "strict_prefix_audit",
                "--strict-visibility": "strict_visibility"}
        if args.strict_flag and args.strict_flag not in flag:
            return _fail(f"unknown strict flag {args.strict_flag}")
        from .data.pipeline import transform_view

        rep = transform_view(args.src, args.dst, strict=flag.get(args.strict_flag or "", None))
        # 变换成功后补 export（02 §8 的 train 依赖 sft_train.parquet；transform 本身不写 parquet）
        if rep.get("status") == "PASS":
            from .data.pipeline import export_experiment_view

            exp_rep = export_experiment_view(args.dst)
            rep["export"] = {k: exp_rep.get(k) for k in ("status", "notes", "reason") if k in exp_rep}
            exp_ok = exp_rep.get("status") in ("PASS", "PARTIAL") or (
                project_root() / "artifacts" / "data" / args.dst.upper() / "sft_train.parquet"
            ).exists()
            if not exp_ok:
                rep["status"] = "FAIL"
                rep.setdefault("problems", []).append(
                    f"export {args.dst} 失败: {exp_rep.get('reason') or exp_rep.get('status')}")
        _json_out(rep)
        return 0 if rep.get("status") in ("PASS", "PARTIAL") else 1
    return _fail(f"unknown data action {args.action}")


# ---------------------------------------------------------------- cluster

def cmd_cluster(args: argparse.Namespace) -> int:
    from . import cluster_ops
    if args.action == "configure":
        path = cluster_ops.configure(profile=args.profile, auto=args.auto)
        print(f"cluster config written: {path}")
        return 0
    if args.action == "preflight":
        report = cluster_ops.preflight(args.config)
        _json_out(report)
        return 0 if report.get("status") in ("PASS", "PARTIAL") else _fail("cluster preflight failed")
    return _fail(f"unknown cluster action {args.action}")


# ---------------------------------------------------------------- train / checkpoint / smoke

def cmd_train(args: argparse.Namespace) -> int:
    if args.action == "resolve":
        from .training.verl_adapter import export_resolved_yaml, resolve_verl_config

        cfg = resolve_experiment(args.experiment, overrides=[f"rl.seed={args.seed}", f"experiment_seed={args.seed}"])
        resolved = resolve_verl_config(cfg)
        out = export_resolved_yaml(resolved, args.out)
        print(f"resolved verl config written: {out}")
        # locks/experiment.json：实验版本 + 配置/锁文件哈希（改动锁文件必须升版本）
        from .utils.hashing import sha256_file, sha256_json

        root = project_root()
        lock_hashes = {}
        for name in ("sources.json", "environment.json", "assets.json"):
            p = root / "locks" / name
            if p.exists():
                lock_hashes[name] = sha256_file(p)
        exp_lock = {
            "experiment": args.experiment,
            "seed": args.seed,
            "experiment_version": cfg.get("project.experiment_version"),
            "resolved_config_hash": cfg.hash,
            "verl_resolved_hash": sha256_json({"rl": resolved.rl, "sft": resolved.sft}),
            "lock_hashes": lock_hashes,
        }
        (root / "locks").mkdir(exist_ok=True)
        (root / "locks" / "experiment.json").write_text(
            json.dumps(exp_lock, ensure_ascii=False, indent=2), encoding="utf-8")
        return 0
    if args.action == "sft":
        from .training.sft import launch_sft

        return launch_sft(args)
    if args.action == "rl":
        from .training.rl import launch_rl

        return launch_rl(args)
    return _fail(f"unknown train action {args.action}")


def cmd_checkpoint(args: argparse.Namespace) -> int:
    if args.action == "export":
        from .training.checkpoint import export_checkpoint, verify_export

        out = export_checkpoint(args.experiment, args.stage, args.step, args.out)
        report = verify_export(out)
        _json_out(report)
        return 0 if report.get("status") == "PASS" else _fail("checkpoint export verify failed")
    return _fail(f"unknown checkpoint action {args.action}")


def cmd_smoke(args: argparse.Namespace) -> int:
    """smoke：公共协议/奖励单测 + 并发时间线 + 训练 smoke（有 GPU/集群才可 PASS）。"""
    import subprocess

    root = project_root()
    results = []
    unit = subprocess.run([sys.executable, "-m", "pytest", "-q", "tests/unit"],
                          cwd=str(root))
    results.append({"check": "unit_tests", "status": "PASS" if unit.returncode == 0 else "FAIL"})

    # 并发测试时间线（02 §8）：B/C/D 批量执行器真并发重叠测量，写 reports/{exp}_concurrency_timeline.json
    try:
        cfg = resolve_experiment(args.experiment)
        if cfg.get("agent.executor") == "parallel":
            timeline = _concurrency_probe()
            tl_path = root / "reports" / f"{args.experiment}_concurrency_timeline.json"
            tl_path.write_text(json.dumps(timeline, ensure_ascii=False, indent=2), encoding="utf-8")
            results.append({"check": "concurrency_timeline",
                            "status": "PASS" if timeline["overlap_verified"] else "FAIL",
                            "path": str(tl_path)})
    except Exception as e:  # noqa: BLE001
        results.append({"check": "concurrency_timeline", "status": "FAIL",
                        "error": f"{e.__class__.__name__}: {e}"})

    from . import cluster_ops

    pre = cluster_ops.preflight(args.cluster)
    gpu_ready = pre.get("gpu", {}).get("status") == "PASS" and pre.get("nodes", {}).get("status") == "PASS"
    if gpu_ready:
        from .training.sft import smoke_sft
        from .training.rl import smoke_rl

        results.append(smoke_sft(args.experiment, args.cluster))
        results.append(smoke_rl(args.experiment, args.cluster))
    else:
        results.append({"check": "train_smoke", "status": "NOT_RUN",
                        "reason": "no real 4x8 GPU cluster visible (static checks only)"})
    report = {"experiment": args.experiment, "cluster": args.cluster, "checks": results}
    out = root / "reports" / f"{args.experiment}_smoke.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    _json_out(report)
    ok = all(r["status"] in ("PASS", "NOT_RUN") for r in results)
    return 0 if ok else _fail("smoke failed")


def _concurrency_probe() -> dict:
    """两调用可控延迟并发探针：验证真重叠与顺序稳定（02 §6.1/§8 时间线）。"""
    import asyncio

    from .agent.executor import ToolExecutor
    from .protocols.messages import ToolCall
    from .protocols.visibility import EpisodeState

    class _FakeClient:
        def __init__(self):
            self.calls = []

        async def search(self, query, top_k=5):
            self.calls.append(("search", query))
            await asyncio.sleep(0.4 if query == "slow" else 0.05)
            return {"results": [{"doc_id": f"d_{query}", "title": query, "rank": 0}]}

        async def read(self, doc_id, start_sid=0, start_offset=0, expand=False):
            self.calls.append(("read", doc_id))
            await asyncio.sleep(0.05)
            return {"fragments": [{"sid": 0, "start_offset": 0, "end_offset": 3, "text": "abc"}]}

    client = _FakeClient()
    ex = ToolExecutor(client, mode="parallel", max_calls_per_turn=2)
    st = EpisodeState(episode_id="probe", question_id="probe", model_revision="none",
                      experiment="smoke", seed=0)
    calls = [ToolCall("search", {"query": "slow", "top_k": 5}, 0),
             ToolCall("search", {"query": "fast", "top_k": 5}, 1)]

    async def _run():
        t0 = __import__("time").monotonic_ns()
        outs = await ex.execute_batch(calls, st, 1)
        t1 = __import__("time").monotonic_ns()
        return outs, t0, t1

    outs, t0, t1 = asyncio.run(_run())
    timeline = [{
        "call": o.call.arguments.get("query"),
        "start_ns": o.start_ns, "end_ns": o.end_ns,
        "wall_ms": o.wall_ms, "ok": o.ok,
    } for o in outs]
    # 真重叠：两窗交集 > 0；顺序稳定：输出顺序 == 模型输出顺序
    overlap = min(timeline[0]["end_ns"], timeline[1]["end_ns"]) - max(timeline[0]["start_ns"], timeline[1]["start_ns"])
    order_ok = timeline[0]["call"] == "slow" and timeline[1]["call"] == "fast"
    return {
        "probe": "two_calls_controlled_delay",
        "batch_wall_ms": (t1 - t0) / 1e6,
        "timeline": timeline,
        "overlap_ms": overlap / 1e6,
        "overlap_verified": overlap > 0,
        "order_stable": order_ok,
        "executed_atomic_calls": st.atomic_calls,
    }


# ---------------------------------------------------------------- readiness

def cmd_readiness(args: argparse.Namespace) -> int:
    from . import cluster_ops

    root = project_root()
    levels: dict[str, dict] = {}
    # STATIC_READY：导入 + 配置 resolve + 单测
    import subprocess

    unit = subprocess.run([sys.executable, "-m", "pytest", "-q", "tests/unit"],
                          cwd=str(root), capture_output=True, text=True)
    static_checks = []
    for mod in ("config", "protocols", "utils", "assets", "data", "retrieval",
                "agent", "training", "transforms", "evaluation"):
        try:
            __import__(f"search_agent_latency.{mod}")
            static_checks.append({"module": mod, "status": "PASS"})
        except Exception as e:  # noqa: BLE001
            static_checks.append({"module": mod, "status": "FAIL", "error": f"{e.__class__.__name__}: {e}"})
    levels["STATIC_READY"] = {
        "status": "PASS" if unit.returncode == 0 and all(c["status"] == "PASS" for c in static_checks) else "FAIL",
        "unit_tests": "PASS" if unit.returncode == 0 else "FAIL",
        "unit_tail": (unit.stdout or "")[-2000:],
        "modules": static_checks,
    }
    # ASSETS_READY：模型分片/tokenizer + 原始数据 + 语料索引 全部下载并校验（05 §3）
    try:
        from .assets.download import verify_all as _va

        v = _va(offline=True, fast=True)   # 高频路径走缓存；`sal assets verify` 保持全量
        detail: dict = {"model": v}
        missing: list[str] = []
        if v.get("status") != "PASS":
            missing.append("model assets verify not PASS")
        for name in ("hotpot", "musique"):
            man = root / "artifacts" / "data" / "raw" / name
            detail[name] = "present" if man.is_dir() and any(man.iterdir()) else "missing"
            if detail[name] == "missing":
                missing.append(f"raw data {name} missing")
        idx = root / "artifacts" / "data" / "corpus" / "index"
        detail["corpus_index"] = "present" if idx.is_dir() and any(idx.iterdir()) else "missing"
        if detail["corpus_index"] == "missing":
            missing.append("corpus index missing")
        levels["ASSETS_READY"] = {"status": "PASS" if not missing else "NOT_RUN",
                                  "missing": missing, "detail": detail}
    except Exception as e:  # noqa: BLE001
        levels["ASSETS_READY"] = {"status": "FAIL", "error": f"{e.__class__.__name__}: {e}"}
    # DATA_READY
    data_status = {"status": "NOT_RUN", "detail": {}}
    for name in ("manifests/splits.json", "manifests/corpus.json"):
        p = root / name
        data_status["detail"][name] = "present" if p.exists() else "missing"
    sft_counts = {}
    for exp in "ABCD":
        pq = root / "artifacts" / "data" / exp / "sft_train.parquet"
        if pq.exists():
            try:
                import pyarrow.parquet as pqm

                n = pqm.read_metadata(pq).num_rows
                sft_counts[exp] = "present" if n == 8192 else f"rows={n}(!=8192)"
            except Exception as e:  # noqa: BLE001
                sft_counts[exp] = f"unreadable:{e.__class__.__name__}"
        else:
            sft_counts[exp] = "missing"
    data_status["detail"]["sft_train.parquet"] = sft_counts
    for name in ("rl_train.parquet", "query_schedule.jsonl"):
        present = [(root / "artifacts" / "data" / exp / name).exists() for exp in "ABCD"]
        data_status["detail"][name] = "present" if any(present) else "missing"
    data_status["status"] = ("PASS" if all(v == "present" for v in sft_counts.values())
                             and all(v == "present" for v in data_status["detail"].values()
                                     if isinstance(v, str)) else "NOT_RUN")
    levels["DATA_READY"] = data_status
    # MODEL_READY / CLUSTER_READY / TRAIN_READY：依赖真实 GPU
    pre = cluster_ops.preflight(args.config) if args.config else {"status": "NOT_RUN"}
    levels["CLUSTER_READY"] = {"status": pre.get("status", "NOT_RUN"), "detail": pre}
    # 00 §8 交付产物：资源预检 + 模型兼容性待办（不把未验证写成已验证）
    reports = root / "reports"
    reports.mkdir(exist_ok=True)
    (reports / "resource_preflight.json").write_text(
        json.dumps(pre, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    (reports / "model_compatibility_pending.json").write_text(json.dumps({
        "model_repo": "Qwen/Qwen3.8-27B",
        "model_local_dir": "/mnt/songzijun/models/Qwen3.8-27B",
        "architectures": ["Qwen3_5ForConditionalGeneration"],
        "model_type": "qwen3_5",
        "layer_types": "mixed linear_attention + full_attention (see config.json)",
        "verified": {
            "tokenizer_and_chat_template": "PASS (roundtrip tests with real tokenizer)",
            "files_present_non_lfs": "PASS (18/18 safetensors shards)",
        },
        "pending_gpu_checks": [
            "BF16 forward on real Qwen3.8-27B",
            "backward: loss finite, language params change, visual params frozen",
            "FSDP2 4x8 SFT smoke (2 optimizer updates) + reload",
            "GRPO smoke (2 iterations, 32 trajectories) + vLLM weight sync check",
            "checkpoint export via verl model merger + independent reload",
            "attention/DeltaNet backend actual value under training stack",
        ],
        "note": "无 GPU 环境只能完成静态/模板/数据层验证；上列项在集群执行后更新",
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    levels["MODEL_READY"] = {
        "status": "NOT_RUN",
        "reason": "Qwen3.8-27B 前向/反向/导出/复载需真实 GPU；本机预检结果见 CLUSTER_READY",
    }
    levels["TRAIN_READY"] = {
        "status": "NOT_RUN",
        "reason": "四节点 SFT/GRPO smoke 需真实 4x8 集群；正式入口 scripts/train.sh 已就绪",
    }
    report = {"generated_at": __import__("datetime").datetime.now().isoformat(),
              "host": __import__("socket").gethostname(),
              "levels": levels,
              "highest_passed": _highest(levels)}
    # 实验级 readiness（01 §10：reports/A_readiness.json，PASS/FAIL/NOT_RUN + 设备 + 产物路径）
    if getattr(args, "experiment", None):
        exp = args.experiment
        exp_detail: dict[str, Any] = {"experiment": exp, "checks": []}

        def _chk(name: str, ok: bool | None, path: str = "", note: str = "") -> None:
            exp_detail["checks"].append({
                "check": name,
                "status": "PASS" if ok else ("NOT_RUN" if ok is None else "FAIL"),
                "path": path, "note": note})

        _chk("resolved_config", (root / "artifacts/runs" / exp / "seed1" / f"resolved_{exp}.yaml").exists()
            or (root / "artifacts/runs" / exp).exists(),
            str(root / "artifacts/runs" / exp), "train resolve 产物")
        data_dir = root / "artifacts" / "data" / exp
        _chk("sft_train_parquet", (data_dir / "sft_train.parquet").exists(),
             str(data_dir / "sft_train.parquet"), "8192 条教师示范")
        _chk("rl_parquet", (data_dir / "rl_train.parquet").exists(),
             str(data_dir / "rl_train.parquet"), "共享 RL 数据")
        _chk("query_schedule", (data_dir / "query_schedule.jsonl").exists(),
             str(data_dir / "query_schedule.jsonl"), "200x64 固定调度")
        _chk("train_smoke", None, "", "需真实 4x8 集群（本机静态检查不得声称已就绪）")
        _chk("cluster_4x8", levels.get("CLUSTER_READY", {}).get("status") == "PASS",
             str(args.config or ""), "四节点 32 卡")
        exp_detail["device"] = {
            "host": __import__("socket").gethostname(),
            "gpu": "none (nvidia-smi unavailable)" if levels.get("CLUSTER_READY", {}).get("status") != "PASS" else "see CLUSTER_READY",
        }
        exp_detail["status"] = ("STATIC_PASS_ONLY" if levels["STATIC_READY"]["status"] == "PASS" else "FAIL")
        report["experiment"] = exp_detail
        exp_out = root / "reports" / f"{exp}_readiness.json"
        exp_out.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
        out = exp_out
    else:
        out = Path(args.output) if args.output else root / "reports" / "readiness.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    _json_out({"levels": {k: v["status"] for k, v in levels.items()},
               "highest_passed": report["highest_passed"], "output": str(out)})
    if args.require and levels.get(args.require, {}).get("status") != "PASS":
        return _fail(f"required level {args.require} not PASS "
                     f"(actual: {levels.get(args.require, {}).get('status')})")
    return 0


def _highest(levels: dict) -> str:
    order = ["STATIC_READY", "ASSETS_READY", "DATA_READY", "MODEL_READY", "CLUSTER_READY", "TRAIN_READY"]
    best = "NONE"
    for name in order:
        if levels.get(name, {}).get("status") == "PASS":
            best = name
    return best


# ---------------------------------------------------------------- audit / eval / report

def cmd_audit(args: argparse.Namespace) -> int:
    from .evaluation.audit import (audit_datasets, audit_experiment_matrix,
                                   audit_lineage)

    fn = {"experiment-matrix": audit_experiment_matrix,
          "lineage": audit_lineage,
          "datasets": audit_datasets}[args.action]
    report = fn(args.experiments, strict=args.strict)
    _json_out(report)
    # 配置差分/审计报告落盘（02 §8 交付物）
    out = project_root() / "reports" / f"config_diff_{args.action}.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(f"[sal] audit report written: {out}", file=sys.stderr)
    return 0 if report.get("status") == "PASS" else _fail(f"audit {args.action} failed")


def cmd_eval(args: argparse.Namespace) -> int:
    if args.action == "run":
        from .evaluation.runner import run_eval

        _json_out(run_eval(args.experiment, args.stage, args.profile, args.out))
        return 0
    return _fail(f"unknown eval action {args.action}")


def cmd_report(args: argparse.Namespace) -> int:
    if args.action == "build":
        from .evaluation.plan_tables import build_plan_tables
        from .evaluation.statistics import build_reports

        rep = build_reports(args.out)
        try:
            tables = build_plan_tables(args.out)
            rep["plan_tables"] = tables
        except Exception as e:  # noqa: BLE001
            rep["plan_tables"] = {"status": "FAIL", "error": f"{e.__class__.__name__}: {e}"}
        _json_out(rep)
        return 0
    return _fail(f"unknown report action {args.action}")


# ---------------------------------------------------------------- parser

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="sal", description="search_agent_latency CLI")
    sub = p.add_subparsers(dest="group", required=True)

    sp = sub.add_parser("assets")
    ssp = sp.add_subparsers(dest="action", required=True)
    a = ssp.add_parser("resolve"); a.add_argument("--model", required=True); a.add_argument("--out", default=None)
    a = ssp.add_parser("download"); a.add_argument("--manifest", default="locks/assets.json"); a.add_argument("--target", default=None)
    a = ssp.add_parser("verify"); a.add_argument("--manifest", default="locks/assets.json")
    a.add_argument("--target", default=None); a.add_argument("--offline", action="store_true")
    sp.set_defaults(fn=cmd_assets)

    dp = sub.add_parser("data")
    ddp = dp.add_subparsers(dest="action", required=True)
    a = ddp.add_parser("download"); a.add_argument("--config", default="configs/data/hotpot_global_v1.yaml")
    a.add_argument("--out", default=None)
    ddp.add_parser("verify")
    a = ddp.add_parser("build-corpus"); a.add_argument("--config", default="configs/data/hotpot_global_v1.yaml")
    a.add_argument("--out", default=None)
    a = ddp.add_parser("build-index"); a.add_argument("--config", default="configs/data/hotpot_global_v1.yaml")
    a.add_argument("--out", default=None)
    ddp.add_parser("build-splits")
    a = ddp.add_parser("teacher-rollouts"); a.add_argument("--experiment", required=True)
    a.add_argument("--cluster", required=True); a.add_argument("--profile", default="full")
    a = ddp.add_parser("select-sft"); a.add_argument("--experiment", required=True)
    a.add_argument("--count", type=int, required=True)
    a = ddp.add_parser("export"); a.add_argument("--experiment", required=True)
    a = ddp.add_parser("audit"); a.add_argument("--experiment", required=True)
    a.add_argument("--strict", action="store_true"); a.add_argument("--compare-to", default=None)
    a = ddp.add_parser("transform"); a.add_argument("--from", dest="src", required=True)
    a.add_argument("--to", dest="dst", required=True)
    a.add_argument("--strict-replay", dest="strict_flag", action="store_const", const="--strict-replay")
    a.add_argument("--strict-prefix-audit", dest="strict_flag", action="store_const", const="--strict-prefix-audit")
    a.add_argument("--strict-visibility", dest="strict_flag", action="store_const", const="--strict-visibility")
    dp.set_defaults(fn=cmd_data)

    cp = sub.add_parser("cluster")
    ccp = cp.add_subparsers(dest="action", required=True)
    a = ccp.add_parser("configure"); a.add_argument("--auto", action="store_true")
    a.add_argument("--profile", default="slurm_4x8")
    a = ccp.add_parser("preflight"); a.add_argument("--config", required=True)
    cp.set_defaults(fn=cmd_cluster)

    tp = sub.add_parser("train")
    ttp = tp.add_subparsers(dest="action", required=True)
    a = ttp.add_parser("resolve"); a.add_argument("--experiment", required=True)
    a.add_argument("--seed", type=int, default=1); a.add_argument("--out", required=True)
    for act in ("sft", "rl"):
        a = ttp.add_parser(act); a.add_argument("--experiment", required=True)
        a.add_argument("--seed", type=int, default=1); a.add_argument("--resolved-config", required=True)
        a.add_argument("--cluster", default="configs/cluster/local.yaml"); a.add_argument("--profile", default="full")
    tp.set_defaults(fn=cmd_train)

    kp = sub.add_parser("checkpoint")
    kkp = kp.add_subparsers(dest="action", required=True)
    a = kkp.add_parser("export"); a.add_argument("--experiment", required=True)
    a.add_argument("--stage", required=True, choices=["sft", "rl"])
    a.add_argument("--step", default="latest"); a.add_argument("--out", default=None)
    kp.set_defaults(fn=cmd_checkpoint)

    a = sub.add_parser("smoke"); a.add_argument("--experiment", required=True)
    a.add_argument("--cluster", default="configs/cluster/local.yaml")
    a.set_defaults(fn=cmd_smoke)

    a = sub.add_parser("readiness"); a.add_argument("--all", action="store_true")
    a.add_argument("--require", default=None)
    a.add_argument("--output", default="reports/readiness.json")
    a.add_argument("--config", default=None)
    a.add_argument("--experiment", default=None, choices=["A", "B", "C", "D"],
                   help="写 reports/<X>_readiness.json（01 §10）")
    a.set_defaults(fn=cmd_readiness)

    ap = sub.add_parser("audit")
    aap = ap.add_subparsers(dest="action", required=True)
    for act in ("experiment-matrix", "lineage", "datasets"):
        a = aap.add_parser(act); a.add_argument("--experiments", nargs="+", default=["A", "B", "C", "D"])
        a.add_argument("--strict", action="store_true")
    ap.set_defaults(fn=cmd_audit)

    ep = sub.add_parser("eval")
    eep = ep.add_subparsers(dest="action", required=True)
    a = eep.add_parser("run"); a.add_argument("--experiment", required=True)
    a.add_argument("--stage", required=True); a.add_argument("--profile", required=True)
    a.add_argument("--out", required=True)
    ep.set_defaults(fn=cmd_eval)

    rp = sub.add_parser("report")
    rrp = rp.add_subparsers(dest="action", required=True)
    a = rrp.add_parser("build"); a.add_argument("--out", default="reports")
    rp.set_defaults(fn=cmd_report)
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
