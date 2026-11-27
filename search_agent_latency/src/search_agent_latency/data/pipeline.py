"""数据管线编排（01 §5.3 数据命令）：teacher-rollouts / select-sft / transform / audit。

GPU 教师轨迹生成（01 §5.1）：冻结初始 Qwen3.8-27B、thinking off、teacher 采样
temperature=0.7/top_p=0.8/top_k=20、每题最多 4 条、最多 12 次工具调用。
教师服务为 OpenAI 兼容 vLLM endpoint（8 个 TP=4 副本，分时复用 32 卡）；
本机无 GPU/endpoint 时诚实返回 NOT_RUN，绝不伪造轨迹。
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, Callable, Mapping

from ..config import load_common, project_root, resolve_experiment
from ..utils.io import read_jsonl, write_json, write_jsonl


def _artifacts_root() -> Path:
    return project_root() / "artifacts"


def _split_manifest() -> dict:
    path = project_root() / "manifests" / "splits.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing; run `sal data build-splits` first")
    return json.loads(path.read_text())


def _load_question_texts(raw: Path | None = None) -> dict[str, dict]:
    """query_id -> {question, ...}：题面从 raw 数据加载。

    splits.json 只有分组/成员（不含题面），题面权威来源是 raw jsonl（00 §5）。
    r5 教训：曾经从 splits 取 queries 映射导致教师 0 条空跑。
    """
    from .hotpot import load_questions as hp_load
    from .musique import load_questions as mq_load

    raw = Path(raw) if raw is not None else _artifacts_root() / "data" / "raw"
    out: dict[str, dict] = {}
    hp_dir, mq_dir = raw / "hotpot", raw / "musique"
    if hp_dir.is_dir():
        for p in sorted(hp_dir.glob("*.jsonl")):
            for q in hp_load(p):
                out[str(q.get("query_id"))] = q
    if mq_dir.is_dir():
        for p in sorted(mq_dir.glob("*.jsonl")):
            for q in mq_load(p):
                out[str(q.get("query_id"))] = q
    return out


# ---------------------------------------------------------------------------
# teacher-rollouts
# ---------------------------------------------------------------------------

def _teacher_endpoints() -> list[str]:
    """教师服务端点：SAL_TEACHER_ENDPOINTS 逗号分隔；或本地 vLLM（GPU 存在时）。"""
    env = os.environ.get("SAL_TEACHER_ENDPOINTS", "")
    if env.strip():
        return [e.strip() for e in env.split(",") if e.strip()]
    return []


def _vllm_available() -> bool:
    try:
        import vllm  # noqa: F401
        import torch

        return torch.cuda.is_available()
    except Exception:  # noqa: BLE001
        return False


def _teacher_model_fn_factory(endpoint: str, sampling: dict, model_name: str | None = None):
    """构造 model_fn(messages_openai, turn) -> 文本：OpenAI 兼容 chat completions。

    model_name 可用 SAL_TEACHER_MODEL_NAME 覆盖（如外部部署的 Qwen3.8-27B-FP8 服务）。
    5xx/超时指数退避重试（服务偶发 502 不得杀死整片轨迹）；重试耗尽抛 TeacherCallError
    由调用方按题容错。
    """
    import time as _time

    import httpx

    if model_name is None:
        model_name = os.environ.get("SAL_TEACHER_MODEL_NAME", "teacher")

    class TeacherCallError(RuntimeError):
        pass

    def model_fn(messages: list[dict], turn: int) -> str:
        from ..protocols.tools import TOOL_SCHEMAS

        payload = {
            "model": model_name,
            "messages": messages,
            # 01 §3：工具 schema 必须随请求交官方 chat template 序列化。
            # 缺 tools 的实测后果（2026-10-30，71087 条轨迹）：模型幻觉 web_search 等
            # 自有工具名、从不调用 read -> observed_pairs 全空 -> 合格轨迹 0。
            "tools": TOOL_SCHEMAS,
            "temperature": float(sampling.get("temperature", 0.7)),
            "top_p": float(sampling.get("top_p", 0.8)),
            "top_k": int(sampling.get("top_k", 20)),
            "max_tokens": 512,
            # vLLM/模板变量走 chat_template_kwargs，保证每轮 enable_thinking=false（00 §1）
            "chat_template_kwargs": {"enable_thinking": False},
        }
        url = f"{endpoint.rstrip('/')}/v1/chat/completions"
        last_err: Exception | None = None
        # fail-fast：60s 超时 + 8 次短退避。用于规避半死 rank（收请求不生成、
        # 吞吐 0 的 rank0 场景）：快速失败重试大概率落到健康 rank，不在死 rank 上傻等 180s。
        for attempt in range(8):
            try:
                resp = httpx.post(url, json=payload, timeout=60.0)
                resp.raise_for_status()
                msg = resp.json()["choices"][0]["message"]
                content = msg.get("content") or ""
                tcs = msg.get("tool_calls") or []
                # 兼容结构化 tool_calls 响应：渲染回 qwen3_coder XML 文本供 loop 解析
                if tcs and "<tool_call>" not in content:
                    from ..protocols.messages import render_tool_call_qwen3_coder

                    blocks = []
                    for tc in tcs:
                        fn = tc.get("function") or {}
                        args = fn.get("arguments") or {}
                        if isinstance(args, str):
                            try:
                                args = json.loads(args)
                            except Exception:  # noqa: BLE001
                                args = {"raw": args}
                        blocks.append(render_tool_call_qwen3_coder(str(fn.get("name", "")), args))
                    content = (content + "\n" if content else "") + "\n".join(blocks)
                return content
            except Exception as e:  # noqa: BLE001
                last_err = e
                _time.sleep(min(10.0, 0.5 * (2 ** attempt)))
        raise TeacherCallError(f"teacher call failed after retries: {last_err!r}")

    return model_fn


def teacher_rollouts(
    experiment: str,
    cluster_cfg: str,
    *,
    profile: str = "full",
    out_path: str | Path | None = None,
    max_trajectories_per_query: int = 4,
) -> dict[str, Any]:
    """对 sft_candidates 生成教师轨迹（每题 <=4 条），写 JSONL。

    前置：检索服务已启动（SAL_RETRIEVAL_URL 或默认 localhost:8787）、
    教师 vLLM 端点已就绪（SAL_TEACHER_ENDPOINTS）。缺任一 -> NOT_RUN 并列缺项。
    """
    cfg = load_common()["data"]
    splits = _split_manifest()
    # 目标集合可选（默认 sft_candidates；SAL_TEACHER_SPLIT=dev_quality 生成验证轨迹；
    # train_reserve = 01 §5 候选不足时的 Hotpot reserve 扩展池，行仍写入同名 shard 文件，
    # resume 按 query_id 去重，merge/select 自动覆盖扩容候选）
    split_name = os.environ.get("SAL_TEACHER_SPLIT", "sft_candidates")
    if split_name == "train_reserve":
        candidates = list((splits.get("allocation") or {}).get("train_reserve_query_ids") or [])
        # reserve 补跑限流（01 §5 只允许 reserve 扩展一次；SAL_RESERVE_LIMIT 截取前 N 题
        # ——分片按 candidate_index % n 切，截前缀保证各分片不重叠）
        limit_env = os.environ.get("SAL_RESERVE_LIMIT", "").strip()
        if limit_env.isdigit() and int(limit_env) > 0 and len(candidates) > int(limit_env):
            candidates = candidates[: int(limit_env)]
    else:
        candidates = splits.get("splits", {}).get(split_name) or splits.get(split_name) or []
    if isinstance(candidates, dict):
        candidates = candidates.get("query_ids", [])
    queries = _load_question_texts()
    # 私有 gold（仅用于 CPU 侧合格判定/早停；不进任何模型输入）
    labels: dict[str, dict] = {}
    labels_path = _artifacts_root() / "data" / "corpus" / "private_labels" / "labels.jsonl"
    if labels_path.exists():
        for row in read_jsonl(labels_path):
            labels[str(row.get("query_id"))] = row
    out = Path(out_path) if out_path else _artifacts_root() / "data" / experiment / "teacher_trajectories.jsonl"
    if out_path is None and split_name not in ("sft_candidates", "train_reserve"):
        out = out.with_name(f"{split_name}_trajectories.jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)

    endpoints = _teacher_endpoints()
    missing: list[str] = []
    if not endpoints:
        if _vllm_available():
            missing.append("teacher_endpoints: GPU 可用但未提供 SAL_TEACHER_ENDPOINTS（8×TP=4 服务）")
        else:
            missing.append("teacher_endpoints: 无 GPU 且无 SAL_TEACHER_ENDPOINTS")
    retrieval_url = os.environ.get("SAL_RETRIEVAL_URL", "http://127.0.0.1:8787")
    if not candidates:
        missing.append("sft_candidates: manifests/splits.json 无候选（先 build-splits）")
    if missing:
        return {"experiment": experiment, "status": "NOT_RUN", "missing": missing,
                "trajectories": 0, "out": str(out)}

    from ..agent.executor import ToolExecutor
    from ..agent.loop import run_episode
    from ..retrieval.client import RetrievalClient

    sampling = cfg.get("teacher", {})
    limit = 32 if profile == "smoke" else len(candidates)
    # 多节点分片：SAL_CANDIDATE_SHARD="i/n" 时按 candidate_index % n == i 取子集，
    # 输出文件带 shard 后缀（node0 合并后走 select-sft）。
    shard_env = os.environ.get("SAL_CANDIDATE_SHARD", "").strip()
    shard_tag = ""
    if shard_env:
        try:
            shard_i, shard_n = (int(x) for x in shard_env.split("/"))
            if not (0 <= shard_i < shard_n):
                raise ValueError
        except ValueError:
            return {"experiment": experiment, "status": "FAIL",
                    "reason": f"SAL_CANDIDATE_SHARD must be 'i/n', got {shard_env!r}"}
        candidates = [c for j, c in enumerate(candidates) if j % shard_n == shard_i]
        limit = min(limit, len(candidates))
        if shard_n > 1:
            # 单分片（0/1，如 dev_quality）不加后缀：export 读 dev_quality_trajectories.jsonl
            shard_tag = f".shard{shard_i}of{shard_n}"
            out = out.with_name(out.name.replace(".jsonl", f"{shard_tag}.jsonl"))
    written = 0
    failures: dict[str, int] = {}
    rows: list[dict] = []
    client = RetrievalClient(retrieval_url, timeout_s=float(cfg.get("tool_timeout_s", 10.0)))
    ep = endpoints[0]

    import asyncio

    def _one(question_id: str, question: str, candidate_index: int, seed: int) -> list[dict]:
        from .demonstrations import qualify_trajectory

        model_fn = _teacher_model_fn_factory(ep, sampling)
        executor = ToolExecutor(client, mode="serial", max_calls_per_turn=1)
        gold = labels.get(question_id)
        out_rows = []
        for k in range(max_trajectories_per_query):
            try:
                res = run_episode(model_fn, question, question_id, executor,
                                  {"agent": {"max_calls_per_turn": 1}, "budget": {}},
                                  seed=seed + k, experiment=experiment)
            except Exception as e:  # noqa: BLE001 - 单次尝试失败不杀整片（502 等）
                failures["teacher_call_error"] = failures.get("teacher_call_error", 0) + 1
                continue
            if not res.protocol_ok:
                failures["malformed_final"] = failures.get("malformed_final", 0) + 1
                continue
            observed = sorted([list(p) for p in res.state.visibility.visible_pairs()])
            row = {
                "trajectory_id": f"{question_id}#t{k}",
                "query_id": question_id,
                "messages": [m.to_openai() for m in res.messages],
                "final_answer": res.final_answer.get("answer", "") if res.final_answer else "",
                "citations": res.final_answer.get("citations", []) if res.final_answer else [],
                "observed_pairs": observed,
                "stats": {
                    "atomic_calls": res.state.atomic_calls,
                    "assistant_turns": res.state.assistant_turns,
                    "generated_tokens": res.state.generated_tokens,
                    "max_tokens_per_turn": 512,
                    "budget_forced_final": res.state.budget_forced_final,
                },
                "seed": seed + k,
                "teacher_revision": os.environ.get("SAL_TEACHER_REVISION", "initial_qwen3.8_27b"),
                "sampling": dict(sampling),
                "candidate_index": candidate_index,
            }
            out_rows.append(row)
            # 01 §5.1：按预定顺序取第一条合格即停（"每题最多 4 条"是上限非配额）
            if gold is not None:
                q = qualify_trajectory(row, gold)
                if q.ok:
                    break
        return out_rows

    # 并发 rollout（教师是外部服务 + CPU 检索，串行会把 2.4 万候选拖成数周）。
    # 并发度 SAL_TEACHER_CONCURRENCY（默认 32）；线程池内各自 asyncio.run，
    # 共享 ToolExecutor 的公共在飞信号量（跨 episode 总限额，A 同享）。
    from concurrent.futures import ThreadPoolExecutor, as_completed

    concurrency = max(1, int(os.environ.get("SAL_TEACHER_CONCURRENCY", "32")))

    # 断点续跑 + 增量落盘：每题完成后立即原子追加（线程安全），重启跳过文件里已有 query_id。
    # 9h 教训：片尾一次性写盘，一次 502 就丢整片。
    import threading

    out.parent.mkdir(parents=True, exist_ok=True)
    done_qids: set[str] = set()
    if out.exists():
        for line in out.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                done_qids.add(str(json.loads(line).get("query_id")))
            except Exception:  # noqa: BLE001
                continue
    resume_note = f"resume: skip {len(done_qids)} done queries" if done_qids else "fresh shard"
    print(f"[teacher_rollouts] {out.name}: {resume_note}", flush=True)
    fh = open(out, "a", encoding="utf-8")
    write_lock = threading.Lock()

    def _flush(qid: str, rows_q: list[dict]) -> None:
        with write_lock:
            for r in rows_q:
                fh.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
            fh.flush()
            if rows_q:
                # 仅"有轨迹"才算完成；0 轨迹的题续跑时重试（采样随机，有新机会合格）
                done_qids.add(qid)

    jobs = []
    skipped = 0
    for i, qid in enumerate(candidates[:limit]):
        if qid in done_qids:
            skipped += 1
            continue
        question = queries.get(qid, {}).get("question", "")
        if not question:
            failures["missing_question"] = failures.get("missing_question", 0) + 1
            continue
        jobs.append((qid, question, i, 1000 + i))

    def _one_safe(job: tuple) -> list[dict]:
        try:
            rows_q = _one(*job)
            _flush(job[0], rows_q)
            return rows_q
        except Exception as e:  # noqa: BLE001 - 单题失败不杀整片
            failures["worker_crash"] = failures.get("worker_crash", 0) + 1
            return []

    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futs = [pool.submit(_one_safe, job) for job in jobs]
        for fut in as_completed(futs):
            rows.extend(fut.result())
    fh.close()
    written = len(done_qids)
    total_rows = 0
    try:
        with open(out, "r", encoding="utf-8") as fh2:
            total_rows = sum(1 for line in fh2 if line.strip())
    except OSError:
        total_rows = len(rows)
    return {"experiment": experiment,
            "status": "PASS" if total_rows > 0 else "FAIL",
            "trajectories": total_rows, "new_trajectories": len(rows),
            "completed_queries": written, "queries": min(limit, len(candidates)),
            "resume_skipped": skipped,
            "failures": failures, "out": str(out),
            "sampling": sampling, "endpoints": endpoints}


# ---------------------------------------------------------------------------
# select-sft
# ---------------------------------------------------------------------------

def select_sft(experiment: str, count: int) -> dict[str, Any]:
    """从教师轨迹选 SFT 示范（每题第一条合格，锁 sft_selected_ids.json）。"""
    from .demonstrations import load_trajectories, select_demonstrations

    cfg = load_common()["data"]
    traj_path = _artifacts_root() / "data" / experiment / "teacher_trajectories.jsonl"
    if not traj_path.exists():
        return {"experiment": experiment, "status": "NOT_RUN",
                "reason": f"teacher trajectories missing: {traj_path}（先 sal data teacher-rollouts）"}
    labels_path = _artifacts_root() / "data" / "corpus" / "private_labels" / "labels.jsonl"
    labels = {}
    if labels_path.exists():
        for row in read_jsonl(labels_path):
            labels[row["query_id"]] = row
    else:
        return {"experiment": experiment, "status": "FAIL",
                "reason": f"private labels missing: {labels_path}（先 sal data build-corpus）"}
    trajs = load_trajectories(traj_path)
    out_dir = _artifacts_root() / "data" / experiment
    report = select_demonstrations(trajs, labels, cfg=cfg, out_dir=out_dir, target_count=count)
    report["experiment"] = experiment
    achieved = int(report.get("selected_count", report.get("achieved", 0)) or 0)
    report["selected_count"] = achieved
    report["status"] = "PASS" if achieved >= count else "PARTIAL"
    return report


# ---------------------------------------------------------------------------
# transform（B/C/D 数据视图）
# ---------------------------------------------------------------------------

def _load_view_trajectories(view_dir: Path) -> list[dict]:
    """读一个数据视图的轨迹：teacher_trajectories.jsonl；空/缺失时回落 shard 文件按序合并。"""
    main = view_dir / "teacher_trajectories.jsonl"
    rows = read_jsonl(main) if main.exists() else []
    if rows:
        return rows
    shard_rows: list[dict] = []
    for shard in sorted(view_dir.glob("teacher_trajectories.shard*of*.jsonl")):
        shard_rows.extend(read_jsonl(shard))
    return shard_rows


def _load_private_labels(labels_path: Path | None = None) -> dict[str, dict]:
    p = labels_path or (_artifacts_root() / "data" / "corpus" / "private_labels" / "labels.jsonl")
    if not Path(p).exists():
        raise FileNotFoundError(f"private labels missing: {p}（先 sal data build-corpus）")
    labels: dict[str, dict] = {}
    for row in read_jsonl(p):
        qid = str(row.get("query_id"))
        if qid in labels:
            raise ValueError(f"duplicate query_id in labels.jsonl: {qid}")
        labels[qid] = row
    return labels


def _probe_teacher_from_endpoints(endpoints: list[str], sampling: dict) -> Callable[..., str]:
    """构造冻结教师前缀试答 callable：probe(messages, seed=, max_tokens=) -> 文本。

    采样约束（禁止新工具调用、要求 final JSON）只作为**采样配置**施加于 API 请求
    （seed/max_tokens 透传、enable_thinking=false），不改 messages、不追加 user 指令——
    trial.messages 与在线前缀逐字节一致（03 §4.2/§6 检查 1）。约束声明记入试答 sampling。
    """
    import time as _time

    import httpx

    endpoint = endpoints[0]
    model_name = os.environ.get("SAL_TEACHER_MODEL_NAME", "teacher")
    temperature = float(sampling.get("temperature", 0.7))
    top_p = float(sampling.get("top_p", 0.8))
    top_k = int(sampling.get("top_k", 20))

    def probe_teacher(messages: list[dict], seed: int = 0, max_tokens: int = 512) -> str:
        payload = {
            "model": model_name,
            "messages": [dict(m) for m in messages],
            "temperature": temperature,
            "top_p": top_p,
            "top_k": top_k,
            "max_tokens": int(max_tokens),
            "seed": int(seed),
            # final JSON 采样约束（03 §4.2）：API 级声明，不追加任何消息
            "final_json_only": True,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        url = f"{endpoint.rstrip('/')}/v1/chat/completions"
        last_err: Exception | None = None
        for attempt in range(8):
            try:
                resp = httpx.post(url, json=payload, timeout=60.0)
                resp.raise_for_status()
                return resp.json()["choices"][0]["message"]["content"] or ""
            except Exception as e:  # noqa: BLE001
                last_err = e
                _time.sleep(min(10.0, 0.5 * (2 ** attempt)))
        raise RuntimeError(f"probe teacher call failed after retries: {last_err!r}")

    return probe_teacher


def _try_token_counter():
    """真实 Qwen tokenizer 计数器（有模型目录时）；否则词表回退（basis 如实记录）。"""
    candidates = [
        os.environ.get("SAL_TOKENIZER_DIR", ""),
        str(_artifacts_root() / "assets" / "models" / "Qwen3.8-27B"),
        "/mnt/songzijun/models/Qwen3.8-27B",
    ]
    for c in candidates:
        if c and (Path(c) / "tokenizer_config.json").exists():
            try:
                from ..utils.tokens import TransformersTokenCounter
                return TransformersTokenCounter(c)
            except Exception:  # noqa: BLE001
                continue
    from ..utils.tokens import WordFallbackTokenCounter
    return WordFallbackTokenCounter()


def transform_a_to_b_view(
    src_dir: str | Path,
    dst_dir: str | Path,
    *,
    strict: bool = False,
    frozen_teacher: Callable[..., str] | None = None,
    labels_path: str | Path | None = None,
    tool_env: Any = None,
    counter: Any = None,
) -> dict[str, Any]:
    """数据集级 A->B（02 §4/§8）：读 A 视图轨迹，保守转换，产出 B 全套产物。

    产物（dst_dir）：
    - teacher_trajectories.jsonl：B 轨迹视图（一题一条、query 集与 A 逐项相同）；
    - sft_selected_ids.json：沿用 A 的选择（转换不改 query 集）；
    - dev_quality_trajectories.jsonl：dev_quality 同规则变换（验证用，不进训练）；
    - b_transform_report.json：表 6 B 行（变换率/重放通过率/前后轮次/拒绝原因）；
    - b_readiness.json。

    不变量（02 §4.3）：8192 一题一条、query_id 集不变、不删题；任一步失败保留
    该 query 原 A 轨迹。strict=True 时重放 hash 不一致直接 FAIL（不静默回退掩盖）。
    教师批次提案为可选增强（无 frozen_teacher 时只做 read-read 合并，如实记原因）。
    """
    from ..transforms.parallelize import transform_a_to_b
    from .demonstrations import build_lineage

    src = Path(src_dir)
    dst = Path(dst_dir)
    dst.mkdir(parents=True, exist_ok=True)
    a_rows = _load_view_trajectories(src)
    missing: list[str] = []
    if not a_rows:
        missing.append(f"A 视图轨迹缺失：{src}/teacher_trajectories.jsonl（先完成 A 教师数据）")

    labels: dict[str, dict] = {}
    try:
        labels = _load_private_labels(Path(labels_path) if labels_path else None)
    except FileNotFoundError as e:
        missing.append(str(e))

    tool_env_built = tool_env
    if tool_env_built is None:
        url = os.environ.get("SAL_RETRIEVAL_URL", "")
        if url:
            tool_env_built = _sync_retrieval_tool_env(url)
        else:
            missing.append("重放 tool_env 缺失：SAL_RETRIEVAL_URL 未配置（strict-replay 需要检索服务）")

    readiness: dict[str, Any] = {"experiment": "B", "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                                 "checks": {}}
    if missing:
        readiness["status"] = "NOT_RUN"
        readiness["missing"] = missing
        write_json(dst / "b_readiness.json", readiness)
        return {"experiment": "B", "status": "NOT_RUN", "missing": missing,
                "from": "A", "to": "B", "outputs": {"b_readiness": str(dst / "b_readiness.json")}}

    counter = counter or _try_token_counter()
    sampling = (load_common().get("data") or {}).get("teacher") or {}

    # 冻结教师接线（02 §4.2 批次提案）：默认从 SAL_TEACHER_ENDPOINTS 构造，与 B→C 同源。
    if frozen_teacher is None:
        try:
            eps = _teacher_endpoints()
        except Exception:  # noqa: BLE001
            eps = []
        if eps:
            frozen_teacher = _probe_teacher_from_endpoints(eps, dict(sampling))

    def _one_row_per_query(rows: list[dict], sel_path_p: Path | None) -> list[dict]:
        """输入契约（02 §4.3）：一题一条 = A-SFT 锁定的首条合格轨迹。

        全量 teacher_trajectories.jsonl 每题 1~4 条候选：直接变换会把重复候选记
        problem（--strict-replay 下整体 FAIL），且取文件首行会变换到未合格样本。
        有 sft_selected_ids.json 时按 lineage.source_trajectory_id 对齐 select 选择；
        否则（如 dev_quality）按 candidate_index/行序取首条。
        """
        if not rows:
            return rows
        want_ids: list[str] = []
        lineage: dict[str, dict] = {}
        if sel_path_p is not None and sel_path_p.exists():
            sel = json.loads(sel_path_p.read_text())
            want_ids = [str(q) for q in (
                sel.get("selected_query_ids") or sel.get("selected_ids") or sel.get("ids") or [])]
            lineage = sel.get("lineage") or {}
        by_tid = {str(r.get("trajectory_id")): r for r in rows if r.get("trajectory_id") is not None}
        by_qid: dict[str, dict] = {}
        for r in rows:  # 文件行序 = candidate 产生顺序（k=0..3），首条即最低 candidate
            qid = str(r.get("query_id"))
            if qid and qid not in by_qid:
                by_qid[qid] = r
        if not want_ids:
            return list(by_qid.values())
        picked = []
        for q in want_ids:
            tid = (lineage.get(q) or {}).get("source_trajectory_id")
            row = by_tid.get(str(tid)) if tid is not None else None
            if row is None:
                row = by_qid.get(q)
            if row is not None:
                picked.append(row)
        return picked

    def _convert(rows: list[dict], tag: str) -> tuple[list[dict], dict[str, dict], list[str]]:
        out_rows: list[dict] = []
        reports: dict[str, dict] = {}
        problems: list[str] = []
        seen: set[str] = set()
        jobs: list[dict] = []
        for traj in rows:
            qid = str(traj.get("query_id", ""))
            if not qid:
                problems.append("trajectory missing query_id")
                continue
            if qid in seen:
                problems.append(f"duplicate query_id in {tag}: {qid}")
                continue
            seen.add(qid)
            jobs.append(traj)

        def _one(traj: dict) -> tuple[dict, dict, list[str]]:
            qid = str(traj.get("query_id", ""))
            gold = labels.get(qid)
            result = transform_a_to_b(
                traj,
                tool_env=tool_env_built,
                frozen_teacher=frozen_teacher,
                private_gold=gold,
                counter=counter_used,
            )
            row_problems: list[str] = []
            # strict-replay 契约：重放 hash 不一致/重放错误不得静默回退掩盖
            if strict:
                for rr in result.report.get("reject_reasons", []):
                    if str(rr).startswith(("replay_hash_mismatch", "replay_error")):
                        row_problems.append(f"{qid}: {rr}")
            row = dict(result.trajectory)
            lineage_b = build_lineage(row, dict(sampling))
            lineage_b["transform_provenance"] = {
                "from": "A", "to": "B", "strict_replay": bool(strict), "tag": tag,
                "parallel_transform_applied": bool(result.report.get("parallel_transform_applied")),
            }
            row["lineage"] = lineage_b
            return row, dict(result.report), row_problems

        # 并行变换（2026-11-02）：每题的教师提案/真实重放是 LLM 在环 IO，串行会拖 3-8h。
        # 线程池保序回填；tokenizer 计数加锁（并发安全）。SAL_TRANSFORM_CONCURRENCY 默认 16。
        import threading as _threading
        from concurrent.futures import ThreadPoolExecutor

        concurrency = max(1, int(os.environ.get("SAL_TRANSFORM_CONCURRENCY", "16")))
        counter_used = counter
        if counter_used is not None:
            class _LockedCounter:
                def __init__(self, c: Any) -> None:
                    self._c = c
                    self._l = _threading.Lock()

                def count(self, text: str) -> int:
                    with self._l:
                        return self._c.count(text)

                def __getattr__(self, name: str) -> Any:
                    return getattr(self._c, name)

            counter_used = _LockedCounter(counter)

        if concurrency == 1:
            results = [_one(t) for t in jobs]
        else:
            with ThreadPoolExecutor(max_workers=concurrency) as pool:
                results = list(pool.map(_one, jobs))
        for row, rep, row_probs in results:
            out_rows.append(row)
            reports[str(row.get("query_id"))] = rep
            problems.extend(row_probs)
        if [str(r.get("query_id", "")) for r in out_rows] != [str(r.get("query_id", "")) for r in rows if str(r.get("query_id", ""))]:
            problems.append(f"{tag}: transform must preserve one row per query in order")
        return out_rows, reports, problems

    b_rows, reports, problems = _convert(_one_row_per_query(a_rows, src / "sft_selected_ids.json"), "train")
    if strict and problems:
        readiness["status"] = "FAIL"
        readiness["problems"] = problems
        write_json(dst / "b_readiness.json", readiness)
        return {"experiment": "B", "status": "FAIL", "problems": problems,
                "from": "A", "to": "B"}
    write_jsonl(dst / "teacher_trajectories.jsonl", b_rows)

    # selected ids 沿用 A（转换不改 query 集）；lineage.source_trajectory_id 更新为 B 轨迹 id
    sel_src = src / "sft_selected_ids.json"
    b_tid_by_qid = {str(r.get("query_id")): r.get("trajectory_id") for r in b_rows}
    if sel_src.exists():
        sel_doc = json.loads(sel_src.read_text(encoding="utf-8"))
        for q, lin in (sel_doc.get("lineage") or {}).items():
            if isinstance(lin, dict) and q in b_tid_by_qid and b_tid_by_qid[q] is not None:
                lin["source_trajectory_id"] = b_tid_by_qid[q]
        write_json(dst / "sft_selected_ids.json", sel_doc)
    else:
        ids = [str(r.get("query_id")) for r in b_rows]
        write_json(dst / "sft_selected_ids.json",
                   {"selected_query_ids": ids, "selected_ids": ids})

    # dev_quality 同规则变换（验证用，不进训练；同样一题一条）
    val_src = src / "dev_quality_trajectories.jsonl"
    if val_src.exists():
        v_rows, v_reports, v_problems = _convert(
            _one_row_per_query(read_jsonl(val_src), None), "dev_quality")
        write_jsonl(dst / "dev_quality_trajectories.jsonl", v_rows)
    else:
        v_rows, v_problems = [], ["A 的 dev_quality 轨迹缺失（B 验证视图为空）"]

    applied = sum(1 for r in reports.values() if r.get("parallel_transform_applied"))
    report = {
        "from": "A", "to": "B", "strict_replay": bool(strict),
        "common_query_count": len(b_rows),
        "transform_rate_pct": round(100.0 * applied / len(b_rows), 3) if b_rows else 0.0,
        "candidate_replay_pass_rate_pct": round(
            100.0 * sum(1 for r in reports.values() if r.get("replay_verified")) / len(reports), 3)
            if reports else 0.0,
        # 最终轨迹重放一致性：出现 replay_hash_mismatch/replay_error 即不通过（原键 replay_ok 不存在，恒 100% 是假指标）
        "final_replay_pass_rate_pct": round(
            100.0 * sum(1 for r in reports.values()
                        if not any(str(rr).startswith(("replay_hash_mismatch", "replay_error"))
                                   for rr in r.get("reject_reasons", []))) / len(reports), 3)
            if reports else 0.0,
        "rounds_before_mean": round(sum(r.get("rounds_before", 0) for r in reports.values()) / len(reports), 3) if reports else None,
        "rounds_after_mean": round(sum(r.get("rounds_after", 0) for r in reports.values()) / len(reports), 3) if reports else None,
        "max_batch_width": max((r.get("max_batch_width", 1) for r in reports.values()), default=1),
        "parallel_sft_signal": applied > 0,
        "problems": problems,
        "val_rows": len(v_rows),
        "val_problems": v_problems,
    }
    write_json(dst / "b_transform_report.json", report)
    readiness.update({"status": "PASS" if b_rows and not problems else "FAIL",
                      "rows": len(b_rows), "transformed": applied,
                      "parallel_sft_signal": applied > 0})
    write_json(dst / "b_readiness.json", readiness)
    return {"experiment": "B", "status": readiness["status"], "from": "A", "to": "B",
            "rows": len(b_rows), "transformed": applied,
            "parallel_sft_signal": applied > 0,
            "report": report,
            "outputs": {"teacher_trajectories": str(dst / "teacher_trajectories.jsonl"),
                        "transform_report": str(dst / "b_transform_report.json"),
                        "readiness": str(dst / "b_readiness.json")}}


def transform_b_to_c_view(
    src_dir: str | Path,
    dst_dir: str | Path,
    *,
    strict: bool = False,
    frozen_teacher: Callable[..., str] | None = None,
    labels_path: str | Path | None = None,
    qa_examples: int = 20,
    counter: Any = None,
) -> dict[str, Any]:
    """数据集级 B→C（03 §9）：读 B 视图 + 共同冻结教师，产出 C 全套产物。

    产物（dst_dir）：
    - teacher_trajectories.jsonl：C 轨迹视图（一题一条，与 B query 集逐项相同）；
    - sft_train.parquet：主 SFT（条数/epochs/更新预算与 A/B 相同，继承配置）；
    - prefix_stop_labels.jsonl：前缀标签 sidecar（每题每个批次边界前缀的覆盖与裁决）；
    - probe_trials.jsonl：试答日志（trial input hash/完整 messages/采样配置/输出/评估）；
    - early_stop_transform_report.json：早停转换报告（03 §7 指标 + 逐题报告）；
    - diagnostic_negatives.jsonl：03 §4.4 反例诊断集；
    - c_readiness.json：C readiness；
    - strict 时：leakage_audit.json + qa_export/（03 §6 20/20/20 人工可读导出）。

    C 数据准备只依赖 B 数据视图与共同冻结教师（不要求 B-RL 已训练）。
    无冻结教师端点时诚实 NOT_RUN，绝不伪造试答/标签。
    """
    from ..evaluation.audit import summarize_termination_categories
    from ..transforms.early_stop import (audit_no_leakage, build_strict_audit_material,
                                         export_qa_examples, visible_gold_coverage,
                                         transform_dataset_b_to_c, enumerate_prefixes)
    from .demonstrations import (ProbeBudget, ProbeRunLog, build_diagnostic_set,
                                 build_lineage)

    src = Path(src_dir)
    dst = Path(dst_dir)
    dst.mkdir(parents=True, exist_ok=True)
    missing: list[str] = []

    b_rows = _load_view_trajectories(src)
    if not b_rows:
        missing.append(f"B 视图轨迹缺失：{src}/teacher_trajectories.jsonl（先 sal data transform --from A --to B）")
    try:
        labels = _load_private_labels(Path(labels_path) if labels_path else None)
    except FileNotFoundError as e:
        labels = {}
        missing.append(str(e))

    sampling = (load_common().get("data") or {}).get("teacher") or {}
    teacher = frozen_teacher
    teacher_source = "injected"
    if teacher is None:
        endpoints = _teacher_endpoints()
        if endpoints:
            teacher = _probe_teacher_from_endpoints(endpoints, sampling)
            teacher_source = f"endpoints:{len(endpoints)}"
        else:
            teacher_source = "none"
            missing.append("冻结教师端点缺失：SAL_TEACHER_ENDPOINTS 未配置（前缀试答需要共同冻结教师）")

    readiness: dict[str, Any] = {
        "experiment": "C",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "checks": {},
    }
    if missing:
        readiness["status"] = "NOT_RUN"
        readiness["missing"] = missing
        write_json(dst / "c_readiness.json", readiness)
        return {"experiment": "C", "status": "NOT_RUN", "missing": missing,
                "from": "B", "to": "C", "outputs": {"c_readiness": str(dst / "c_readiness.json")}}

    # 逐题独立预算 + 跨题试答日志（03 §4.2）
    probe_log = ProbeRunLog()
    counter = counter or _try_token_counter()
    dataset = transform_dataset_b_to_c(
        b_rows, labels, teacher,
        counter=counter,
        budget_factory=ProbeBudget,
        probe_log=probe_log,
    )

    # --- C 轨迹视图 + SFT parquet（export 同口径：去重/互斥断言）---
    teacher_cfg = dict(sampling)
    sft_items: list[dict] = []
    for row in dataset["rows"]:
        item = dict(row)
        lineage = build_lineage(item, teacher_cfg)
        lineage["transform_provenance"] = item.get("transform_provenance")
        rep = dataset["reports"].get(str(item.get("query_id")), {})
        lineage["transform_decision"] = {
            k: rep.get(k) for k in ("anchor", "safe_stop_applied", "noop",
                                    "safe_stop_prefix_index", "reject_reasons")
        }
        item["lineage"] = lineage
        sft_items.append(item)
    write_jsonl(dst / "teacher_trajectories.jsonl", sft_items)

    try:
        splits = _split_manifest()
        split_note = None
    except FileNotFoundError as e:
        splits = {"splits": {}}
        split_note = f"splits 缺失，eval 互斥检查跳过：{e}"
    split_sets = splits.get("splits", {})

    def _ids(key: str) -> list[str]:
        val = split_sets.get(key) or []
        if isinstance(val, dict):   # manifests/splits.json 真实形状：{target,actual,query_ids,...}
            val = val.get("query_ids") or []
        return [x if isinstance(x, str) else x.get("query_id") for x in val]

    # --- SFT parquet（03 §9：C/sft_train.parquet，一题一条；write 内含去重断言）---
    from .export import ExportError, build_sft_sample, write_sft_parquet

    eval_ids = set(_ids("hotpot_eval") + _ids("musique_eval"))
    try:
        sft_rows = [build_sft_sample(it["query_id"], it["messages"], it["lineage"])
                    for it in sft_items]
        sft_meta = write_sft_parquet(sft_rows, dst / "sft_train.parquet")
    except ExportError as e:
        readiness["status"] = "FAIL"
        readiness["missing"] = [f"sft parquet: {e}"]
        write_json(dst / "c_readiness.json", readiness)
        return {"experiment": "C", "status": "FAIL", "from": "B", "to": "C",
                "reason": f"sft parquet export failed: {e}"}
    overlap = sorted({r["query_id"] for r in sft_rows} & eval_ids)

    # --- RL 产物继承 B（05 §2.2：RL 问题集/schedule 与 B 逐项相同，字节级拷贝留痕）---
    from ..utils.hashing import sha256_file

    inherited: dict[str, Any] = {}
    for name in ("rl_train.parquet", "rl_val.parquet", "query_schedule.jsonl",
                 "rl_schedule_train.parquet"):
        s, d = src / name, dst / name
        if not s.exists():
            inherited[name] = {"status": "MISSING_IN_B"}
            continue
        d.write_bytes(s.read_bytes())
        src_hash, dst_hash = sha256_file(s), sha256_file(d)
        inherited[name] = {"status": "COPIED", "source_sha256": src_hash,
                           "sha256": dst_hash, "identical": src_hash == dst_hash}

    # --- 前缀标签 sidecar：每题每个批次边界前缀的覆盖与裁决 ---
    reports = dataset["reports"]
    prefix_rows: list[dict] = []
    for traj in b_rows:
        qid = str(traj.get("query_id"))
        rep = reports.get(qid, {})
        labels_by_prefix = {l.get("prefix_index"): l for l in rep.get("labels") or []}
        probed_keys = {t.get("prefix_index") for t in rep.get("probe_trials") or []}
        try:
            prefs = enumerate_prefixes(traj)
        except ValueError:
            continue
        for p in prefs:
            cov = visible_gold_coverage(p, labels[qid])
            lab = labels_by_prefix.get(p.index)
            if rep.get("anchor"):
                decision = "anchor_keeps_b"
            elif rep.get("safe_stop_applied") and rep.get("safe_stop_prefix_index") == p.index:
                decision = "selected_for_stop"
            elif p.index in probed_keys:
                decision = "probed_rejected"
            elif not p.eligible:
                decision = "ineligible"
            elif cov.coverage != 1:
                decision = "coverage_incomplete"
            else:
                decision = "not_probed"
            prefix_rows.append({
                "query_id": qid,
                "prefix_index": p.index,
                "round_index": p.round_index,
                "batch_id": p.batch_id,
                "eligible": p.eligible,
                "exclusion_reasons": list(p.exclusion_reasons),
                "coverage": cov.to_dict(),
                "decision": decision,
                "label": lab,
            })
    write_jsonl(dst / "prefix_stop_labels.jsonl", prefix_rows)

    # --- 试答日志 + 早停转换报告 ---
    probe_path = probe_log.write_jsonl(dst / "probe_trials.jsonl")
    first_rep = next(iter(reports.values()), {}) if reports else {}
    report = {
        "transform": "b_to_c",
        "from": "B",
        "to": "C",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "transform_seed": first_rep.get("transform_seed"),
        "teacher_source": teacher_source,
        "token_counter_basis": type(counter).__name__,
        "counts": dataset["counts"],
        "metrics_03_7": {k: dataset[k] for k in (
            "safe_stop_transform_rate", "early_stop_sft_signal",
            "prefixes_scanned", "prefixes_probed",
            "saved_atomic_calls_in_sft", "saved_decision_rounds_in_sft",
            "natural_final_rate", "budget_forced_final_rate",
            "premature_final_rate", "post_coverage_extra_rounds_mean")},
        "probe_budget": {"max_probes_per_prefix": ProbeBudget().max_probes_per_prefix,
                         "max_candidate_prefixes": ProbeBudget().max_candidate_prefixes,
                         "max_probes_per_query": ProbeBudget().max_probes_per_query,
                         "trials_total": len(probe_log.trials)},
        "per_query": reports,
    }
    write_json(dst / "early_stop_transform_report.json", report)

    # --- 03 §4.4 反例诊断集 ---
    from .demonstrations import qualify_trajectory

    diag_entries = []
    rows_by_qid = {str(r.get("query_id")): r for r in dataset["rows"]}
    for traj in b_rows:
        qid = str(traj.get("query_id"))
        rep = reports.get(qid, {})
        labels_by_prefix = {l.get("prefix_index"): l for l in rep.get("labels") or []}
        trials_by_prefix: dict[Any, list[dict]] = {}
        for t in rep.get("probe_trials") or []:
            trials_by_prefix.setdefault(t.get("prefix_index"), []).append(t)
        for pidx, lab in labels_by_prefix.items():
            diag_entries.append({
                "query_id": qid,
                "question": labels[qid].get("question", ""),
                "private_gold": labels[qid],
                "label": lab,
                "trials": trials_by_prefix.get(pidx, []),
                "prefix_index": pidx,
            })
        # 轨迹级终态反例：答对但缺证据/单跳答多跳/比较缺实体等（03 §4.4），
        # 试答行用该轨迹自己的最终回答（含 probe 试答行用于不一致性检查）
        c_row = rows_by_qid.get(qid) or traj
        gold = labels[qid]
        cov = visible_gold_coverage(c_row.get("messages") or [], gold)
        qual = qualify_trajectory(c_row, gold)
        cit_ok = not any(r in ("citations_not_visible", "support_recall_lt_1",
                               "support_precision_lt_min") for r in qual.reasons)
        em_ok = bool(qual.metrics.get("em"))
        final_row = {"seed": "trajectory_final", "answer": c_row.get("final_answer"),
                     "citations": c_row.get("citations"), "error": None}
        diag_entries.append({
            "query_id": qid,
            "question": gold.get("question", ""),
            "private_gold": gold,
            "label": {"safe_stop": False, "coverage": cov.coverage,
                      "covered": [list(p) for p in cov.covered],
                      "missing": [list(p) for p in cov.missing],
                      "answer_ok": em_ok, "citation_ok": cit_ok,
                      "reasons": ["trajectory_final_state"] + list(qual.reasons)},
            "trials": [final_row] + [t for ts in trials_by_prefix.values() for t in ts],
            "prefix_index": None,
        })
    diag = build_diagnostic_set(diag_entries)
    write_jsonl(dst / "diagnostic_negatives.jsonl", diag["cases"])

    # --- 终止三分统计（03 §2/§7，离线 judge 层）---
    termination = summarize_termination_categories(dataset["rows"], labels)

    outputs = {
        "c_trajectories": str(dst / "teacher_trajectories.jsonl"),
        "sft_train": sft_meta,
        "prefix_stop_labels": str(dst / "prefix_stop_labels.jsonl"),
        "probe_trials": probe_path,
        "early_stop_transform_report": str(dst / "early_stop_transform_report.json"),
        "diagnostic_negatives": str(dst / "diagnostic_negatives.jsonl"),
        "rl_inherited_from_b": inherited,
    }

    leakage = None
    if strict:
        # 03 §6 八条泄漏审计：真实试答（检查 1/2/7）+ 真实 gold 派生反例（3/6）+ lineage（8）
        first_trial = probe_log.trials[0] if probe_log.trials else None
        sample_gold = labels[next(iter(labels))] if labels else {}
        material = build_strict_audit_material(
            sample_gold,
            training_query_ids=[str(t.get("query_id")) for t in b_rows],
            eval_query_ids=_ids("hotpot_eval") + _ids("musique_eval"),
        )
        from ..transforms.early_stop import ProbeTrial

        probe_trial = material.pop("probe_trial")
        prefix_messages = material.pop("prefix_messages")
        material_source = material.pop("material_source")
        teacher_replay = material.pop("teacher_replay", None)
        if first_trial is not None:
            real = ProbeTrial(
                seed=int(first_trial.get("seed", 0)),
                trial_input_hash=str(first_trial.get("trial_input_hash", "")),
                messages=list(first_trial.get("messages") or []),
                sampling=dict(first_trial.get("sampling") or {}),
                output=str(first_trial.get("output", "")),
                answer=first_trial.get("answer"),
                citations=list(first_trial.get("citations") or []),
                answer_tokens=first_trial.get("answer_tokens"),
                error=first_trial.get("error"),
            )
            # 检查 1 用源轨迹重新枚举的前缀对照（非 trial 自证）：输入与在线可见一致
            online_msgs = None
            src_traj = next((t for t in b_rows
                             if str(t.get("query_id")) == str(first_trial.get("query_id"))), None)
            if src_traj is not None:
                try:
                    for p in enumerate_prefixes(src_traj):
                        if p.index == first_trial.get("prefix_index"):
                            online_msgs = p.messages
                            break
                except ValueError:
                    online_msgs = None
            probe_trial = real
            prefix_messages = list(online_msgs or first_trial.get("messages") or [])
            material_source = "real"
            teacher_replay = teacher
        leakage = audit_no_leakage(
            probe_trial=probe_trial,
            prefix_messages=prefix_messages,
            private_gold=sample_gold,
            teacher_replay=teacher_replay,
            **material,
        )
        leakage["material_source"] = material_source
        write_json(dst / "leakage_audit.json", leakage)
        outputs["leakage_audit"] = str(dst / "leakage_audit.json")

        qa = export_qa_examples(b_rows, dataset, labels, dst, n_per_group=qa_examples)
        outputs["qa_export"] = qa

    # --- readiness ---
    n_rows = int(sft_meta.get("rows") or 0)
    cfg_c = resolve_experiment("C")
    expected = int(_get_dotted_safe(cfg_c.data, "training.sft.unique_queries") or 8192)
    epochs = _get_dotted_safe(cfg_c.data, "training.sft.epochs")
    gbs = int(_get_dotted_safe(cfg_c.data, "training.sft.global_batch_size") or 0)
    # 128 optimizer updates = unique_queries * epochs / global_batch_size（03 §4.3 推导口径）
    derived_updates = (expected * int(epochs) // gbs) if (epochs and gbs) else None
    query_id_identity = (dataset["query_ids"] == [str(t.get("query_id")) for t in b_rows])
    readiness["checks"] = {
        "b_view_trajectories": len(b_rows),
        "labels": len(labels),
        "frozen_teacher": teacher_source,
        "query_set_identity_b": query_id_identity,
        "sft_rows": n_rows,
        "expected_sft_rows": expected,
        "sft_count_ok": n_rows == len(b_rows),
        "eval_overlap": overlap,
        "epochs_inherited": epochs,
        "global_batch_size_inherited": gbs,
        "optimizer_updates_derived": derived_updates,
        "rl_schedule_inherited_from_config": _get_dotted_safe(cfg_c.data, "training.rl.iterations"),
        "rl_artifacts_inherited_from_b": inherited,
        "early_stop_sft_signal": dataset["early_stop_sft_signal"],
        "safe_stop_transform_rate": dataset["safe_stop_transform_rate"],
        "anchor_count": dataset["counts"]["anchor"],
        "anchor_ratio": (dataset["counts"]["anchor"] / max(1, dataset["counts"]["input"])),
        "termination_categories": termination["category_counts"],
        "leakage_audit_status": (leakage or {}).get("status", "NOT_RUN"),
    }
    if split_note:
        readiness["checks"]["split_note"] = split_note
    problems = []
    if not query_id_identity:
        problems.append("query 集与 B 不一致")
    if n_rows != len(b_rows):
        problems.append(f"sft rows {n_rows} != B 轨迹数 {len(b_rows)}")
    if overlap:
        problems.append(f"SFT 与 eval query 重叠 {len(overlap)}（03 §6 检查 8）")
    if strict and (leakage or {}).get("status") == "FAIL":
        problems.append("leakage audit FAIL")
    readiness["problems"] = problems
    readiness["status"] = "FAIL" if problems else "PASS"
    write_json(dst / "c_readiness.json", readiness)
    outputs["c_readiness"] = str(dst / "c_readiness.json")

    return {
        "experiment": "C",
        "from": "B",
        "to": "C",
        "status": readiness["status"],
        "strict_prefix_audit": strict,
        "metrics": report["metrics_03_7"],
        "counts": dataset["counts"],
        "diagnostic_cases": diag["n_cases"],
        "termination_categories": termination["category_counts"],
        "outputs": outputs,
        "problems": problems,
    }


def _sync_retrieval_tool_env(url: str) -> Any:
    """检索服务的同步 tool_env 适配（POST /search /read，与 RetrievalClient 同请求形状）。

    返回**字符串**且与 executor 无 renderer 回退逐字节同口径（compact JSON、read 去
    sentence_texts）：B 变换的 observation hash 重放校验要求轨迹记录与重放返回同字节。
    """
    import httpx

    class _Env:
        def execute(self, name: str, args: dict) -> str:
            path = "/search" if name == "search" else "/read"
            # 60s（2026-11-02）：并发变换下 10s 会大面积 ReadTimeout 被 strict 误杀
            resp = httpx.post(f"{url.rstrip('/')}{path}", json=dict(args), timeout=60.0)
            resp.raise_for_status()
            raw = resp.json()
            if name == "search":
                docs = raw.get("results", []) if isinstance(raw, dict) else list(raw or [])
                return json.dumps({"results": docs}, ensure_ascii=False, separators=(",", ":"))
            if not isinstance(raw, dict):
                raw = {"sentences": raw}
            return json.dumps({k: v for k, v in raw.items() if k != "sentence_texts"},
                             ensure_ascii=False, separators=(",", ":"))

    return _Env()


def transform_c_to_d_view(
    src_dir: str | Path,
    dst_dir: str | Path,
    *,
    strict: bool = False,
    frozen_teacher: Callable[..., str] | None = None,
    labels_path: str | Path | None = None,
    tool_env: Any = None,
    counter: Any = None,
    compression_config: dict | None = None,
) -> dict[str, Any]:
    """数据集级 C→D（04 §5/§10）：逐题 D 环境重放三路径，产出 D 全套产物。

    产物（dst_dir）：
    - teacher_trajectories.jsonl：D 轨迹视图（一题一条，query 集/条数/输出协议与 C 一致）；
    - sft_train.parquet：D-SFT（不增更新预算）；
    - compression_rules.json：冻结压缩规则（04 §3.2 配置与实现要点）；
    - d_transform_report.json：正常/恢复/保守路径比例 + 逐题报告；
    - token_cpu_overhead.json：raw vs rendered token、CPU 压缩耗时、序列化字节（04 §7/§10）；
    - d_readiness.json：D readiness；
    - strict-visibility 时：visibility_audit.json（04 §9 逐条审计）。

    raw_result 同源说明：默认用 C 记录的原始返回确定性重渲染（检索固定索引下与真实重执行
    同结果）；tool_env 注入（或 SAL_RETRIEVAL_URL）时真实重新执行。压缩后恢复路径需要
    tool_env + 冻结教师；缺任一即不跑该路径并如实计入报告。
    """
    from ..evaluation.metrics import compression_metrics, merge_compression_metrics
    from ..retrieval.renderer import DEFAULT_COMPRESSION_CONFIG
    from .demonstrations import (audit_transformed_visibility, build_lineage,
                                 transform_c_to_d)

    src = Path(src_dir)
    dst = Path(dst_dir)
    dst.mkdir(parents=True, exist_ok=True)
    missing: list[str] = []

    c_rows = _load_view_trajectories(src)
    if not c_rows:
        missing.append(f"C 视图轨迹缺失：{src}/teacher_trajectories.jsonl"
                       "（先 sal data transform --from B --to C）")
    try:
        labels = _load_private_labels(Path(labels_path) if labels_path else None)
    except FileNotFoundError as e:
        labels = {}
        missing.append(str(e))

    env_source = "recorded_returns"
    if tool_env is None:
        url = os.environ.get("SAL_RETRIEVAL_URL", "").strip()
        if url:
            try:
                tool_env = _sync_retrieval_tool_env(url)
                env_source = f"retrieval:{url}"
            except Exception as e:  # noqa: BLE001
                missing.append(f"tool_env 构建失败：{e}")
        else:
            env_source = "recorded_returns"

    teacher_source = "injected"
    if frozen_teacher is None:
        endpoints = _teacher_endpoints()
        if endpoints:
            sampling = (load_common().get("data") or {}).get("teacher") or {}
            frozen_teacher = _probe_teacher_from_endpoints(endpoints, sampling)
            teacher_source = f"endpoints:{len(endpoints)}"
        else:
            teacher_source = "none"

    readiness: dict[str, Any] = {"experiment": "D", "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                                 "checks": {}}
    if missing:
        readiness["status"] = "NOT_RUN"
        readiness["missing"] = missing
        write_json(dst / "d_readiness.json", readiness)
        return {"experiment": "D", "status": "NOT_RUN", "from": "C", "to": "D",
                "missing": missing,
                "outputs": {"d_readiness": str(dst / "d_readiness.json")}}

    cfg = dict(DEFAULT_COMPRESSION_CONFIG)
    if compression_config:
        cfg.update(compression_config)
    counter = counter or _try_token_counter()

    rows: list[dict] = []
    reports: dict[str, dict] = {}
    audit_rows: list[dict] = []
    path_counts = {p: 0 for p in ("normal", "recovery", "conservative_expand", "FAILED")}
    per_obs_metrics: list[dict] = []

    for c_row in c_rows:
        qid = str(c_row.get("query_id"))
        gold = labels.get(qid)
        result = transform_c_to_d(
            c_row,
            tool_env=tool_env,
            frozen_teacher=frozen_teacher,
            private_gold=dict(gold) if gold else None,
            compression_config=cfg,
            counter=counter,
        )
        rows.append(result.trajectory)
        reports[qid] = result.report
        path_counts[result.path] = path_counts.get(result.path, 0) + 1
        per_obs_metrics.append(compression_metrics(
            raw_observation_tokens=int(result.report.get("raw_observation_tokens") or 0),
            rendered_observation_tokens=int(result.report.get("rendered_observation_tokens") or 0),
            compression_wall_ms=float(result.report.get("compression_wall_ms") or 0.0),
            read_expand_count=int(result.report.get("read_expand_count") or 0),
            compression_fallback_count=int(result.report.get("compression_fallback_count") or 0),
            decision_rounds=int((result.trajectory.get("stats") or {}).get("assistant_turns") or 0),
        ))
        audit_rows.append(audit_transformed_visibility(c_row, result.trajectory, result.report))

    # query 集与 C 逐项相同、一题一条（04 §9 验收 8）
    in_ids = [str(t.get("query_id")) for t in c_rows]
    out_ids = [str(r.get("query_id")) for r in rows]
    if out_ids != in_ids:
        return {"experiment": "D", "status": "FAIL", "from": "C", "to": "D",
                "reason": "D 输出 query 集/顺序与 C 不一致"}

    write_jsonl(dst / "teacher_trajectories.jsonl", rows)

    # D-SFT parquet（协议/条数与 C 一致；导出断言去重）
    from .demonstrations import assert_rendered_only_rows
    from .export import ExportError, build_sft_sample, write_sft_parquet

    sft_items = []
    for row in rows:
        item = dict(row)
        lineage = build_lineage(item, {})
        lineage["transform_provenance"] = item.get("transform_provenance")
        item["lineage"] = lineage
        sft_items.append(item)
    try:
        # 04 §6：训练行只含 rendered observation（raw 仅旁路诊断，不进 collator）
        rendered_only = assert_rendered_only_rows(sft_items)
        if rendered_only["status"] != "PASS":
            raise ExportError(f"raw 字段泄漏进训练行：{rendered_only['problems'][:3]}")
        sft_rows = [build_sft_sample(it["query_id"], it["messages"], it["lineage"])
                    for it in sft_items]
        sft_meta = write_sft_parquet(sft_rows, dst / "sft_train.parquet")
    except ExportError as e:
        readiness["status"] = "FAIL"
        write_json(dst / "d_readiness.json", readiness)
        return {"experiment": "D", "status": "FAIL", "from": "C", "to": "D",
                "reason": f"sft parquet export failed: {e}"}

    # 压缩规则 + 三路径比例 + token/CPU 开销（04 §10）
    write_json(dst / "compression_rules.json", {
        "config": cfg,
        "source": "configs/experiments/D.yaml compression 段（04 §3.2 冻结默认值）",
        "rules": [
            "search 预览默认不压缩（compress_search_preview=false，单列子消融）",
            "read 先标准窗口（1024 tokens）再窗口内确定性选句（词法匹配，与索引同 normalization）",
            "优先保留首句 + 高分句及相邻句；按原文 sid 顺序返回；不重编号、不改写",
            "预算按 tokenizer 计数；渲染不比标准短则回退并记 compression_fallback_reason",
            "仅对上下文已完整可见的同 (doc_id,sid) 以短引用去重；不做跨文档模糊去重",
            "expand=true 返回与 C 逐字一致的标准窗口（真实工具动作，计时计调用）",
        ],
    })
    n_total = len(rows)
    path_ratios = {p: {"count": c, "ratio": (c / n_total) if n_total else 0.0}
                   for p, c in path_counts.items()}
    write_json(dst / "d_transform_report.json", {
        "transform": "c_to_d", "from": "C", "to": "D",
        "env_source": env_source, "teacher_source": teacher_source,
        "counts": {"input": n_total, "output": n_total, **path_counts},
        "path_ratios": path_ratios,
        "note": "保守原文动作路径削弱压缩率，比例如上（04 §5.2）",
        "per_query": reports,
    })
    merged = merge_compression_metrics(per_obs_metrics)
    merged["serialized_payload_bytes"] = sum(
        int(r.get("serialized_payload_bytes") or 0) for r in reports.values())
    merged["compression_ratio"] = (
        (merged["rendered_observation_tokens"] / merged["raw_observation_tokens"])
        if merged["raw_observation_tokens"] else None)
    write_json(dst / "token_cpu_overhead.json", merged)

    strict_audit = None
    if strict:
        fails = [a for a in audit_rows if a["status"] != "PASS"]
        strict_audit = {
            "status": "PASS" if not fails else "FAIL",
            "n_rows": len(audit_rows),
            "n_failed": len(fails),
            "failed": fails[:20],
            "rows": audit_rows,
            "checks_note": "04 §9 1/2/4/6/8：citation 反查/expand 逐字/删除句不误计/预算不增/协议一致",
        }
        write_json(dst / "visibility_audit.json", strict_audit)

    # RL 产物从 C 继承（05 §2.2 可比性；D-RL 与 C 同 schedule）
    from ..utils.hashing import sha256_file

    inherited: dict[str, Any] = {}
    for name in ("rl_train.parquet", "rl_val.parquet", "query_schedule.jsonl",
                 "rl_schedule_train.parquet"):
        s, d = src / name, dst / name
        if not s.exists():
            inherited[name] = {"status": "MISSING_IN_C"}
            continue
        d.write_bytes(s.read_bytes())
        h1, h2 = sha256_file(s), sha256_file(d)
        inherited[name] = {"status": "COPIED", "source_sha256": h1, "sha256": h2,
                           "identical": h1 == h2}

    problems = []
    if any(r.get("path") == "FAILED" for r in reports.values()):
        problems.append("存在 FAILED 路径（模板/参数/重放 bug，按 04 §5.2 应修复后继续）")
    if strict and strict_audit and strict_audit["status"] == "FAIL":
        problems.append("strict-visibility 审计 FAIL")
    n_rows = int(sft_meta.get("rows") or 0)
    readiness["checks"] = {
        "c_view_trajectories": len(c_rows),
        "sft_rows": n_rows,
        "query_set_identity_c": out_ids == in_ids,
        "sft_count_ok": n_rows == len(c_rows),
        "path_counts": path_counts,
        "path_ratios": {p: v["ratio"] for p, v in path_ratios.items()},
        "compression_ratio_rendered_over_raw": merged["compression_ratio"],
        "raw_observation_tokens": merged["raw_observation_tokens"],
        "rendered_observation_tokens": merged["rendered_observation_tokens"],
        "compression_wall_ms_total": merged["compression_wall_ms"],
        "read_expand_count": merged["read_expand_count"],
        "compression_fallback_count": merged["compression_fallback_count"],
        "env_source": env_source,
        "teacher_source": teacher_source,
        "recovery_available": bool(frozen_teacher is not None and tool_env is not None
                                   and labels),
        "strict_visibility_audit": (strict_audit or {}).get("status", "NOT_RUN"),
        "rl_artifacts_inherited_from_c": inherited,
    }
    readiness["problems"] = problems
    readiness["status"] = "FAIL" if problems else "PASS"
    write_json(dst / "d_readiness.json", readiness)

    return {
        "experiment": "D", "from": "C", "to": "D", "status": readiness["status"],
        "strict_visibility": strict,
        "counts": {"input": n_total, "output": n_total, **path_counts},
        "path_ratios": {p: v["ratio"] for p, v in path_ratios.items()},
        "compression": {"raw_observation_tokens": merged["raw_observation_tokens"],
                        "rendered_observation_tokens": merged["rendered_observation_tokens"],
                        "compression_ratio": merged["compression_ratio"],
                        "compression_wall_ms": merged["compression_wall_ms"]},
        "outputs": {
            "d_trajectories": str(dst / "teacher_trajectories.jsonl"),
            "sft_train": sft_meta,
            "compression_rules": str(dst / "compression_rules.json"),
            "d_transform_report": str(dst / "d_transform_report.json"),
            "token_cpu_overhead": str(dst / "token_cpu_overhead.json"),
            "visibility_audit": str(dst / "visibility_audit.json") if strict_audit else None,
            "d_readiness": str(dst / "d_readiness.json"),
            "rl_inherited_from_c": inherited,
        },
        "problems": problems,
    }


def _get_dotted_safe(d: Mapping[str, Any], key: str) -> Any:
    cur: Any = d
    for part in key.split("."):
        if not isinstance(cur, Mapping) or part not in cur:
            return None
        cur = cur[part]
    return cur


def transform_view(src: str, dst: str, *, strict: str | None = None) -> dict[str, Any]:
    """A->B / B->C / C->D 变换入口。strict: strict_replay/strict_prefix_audit/strict_visibility。

    view 级入口签名统一为 fn(src_dir=, dst_dir=, strict=)。
    """
    pair = (src.upper(), dst.upper())
    plan = {("A", "B"): ("search_agent_latency.data.pipeline", "transform_a_to_b_view",
                         "strict_replay"),
            ("B", "C"): ("search_agent_latency.data.pipeline", "transform_b_to_c_view",
                         "strict_prefix_audit"),
            ("C", "D"): ("search_agent_latency.data.pipeline", "transform_c_to_d_view",
                         "strict_visibility")}
    if pair not in plan:
        return {"status": "FAIL", "reason": f"unsupported transform {src}->{dst}"}
    mod_name, fn_name, want_strict = plan[pair]
    if strict is not None and strict != want_strict:
        return {"status": "FAIL",
                "reason": f"{src}->{dst} expects --{want_strict.replace('_', '-')}"}
    import importlib

    mod = importlib.import_module(mod_name)
    fn = getattr(mod, fn_name, None)
    if fn is None:
        return {"status": "FAIL",
                "reason": f"{mod_name}.{fn_name} 未实现（不得以 TODO 冒充完成）"}
    src_dir = _artifacts_root() / "data" / src.upper()
    dst_dir = _artifacts_root() / "data" / dst.upper()
    result = fn(src_dir=src_dir, dst_dir=dst_dir, strict=(strict is not None))
    result.setdefault("from", src)
    result.setdefault("to", dst)
    # 方案表 6 数据源：落 transform_report.json（sal report build 汇入 table06_transform_mechanism）
    rep_path = _artifacts_root() / "data" / dst.upper() / "transform_report.json"
    rep_path.parent.mkdir(parents=True, exist_ok=True)
    rep_path.write_text(json.dumps(result, ensure_ascii=False, indent=2, default=str),
                        encoding="utf-8")
    result["transform_report"] = str(rep_path)
    return result


# ---------------------------------------------------------------------------
# export（SFT/RL parquet + query_schedule）
# ---------------------------------------------------------------------------

def export_experiment_view(experiment: str) -> dict[str, Any]:
    """组装导出输入并调用 export.export_experiment（01 §5.3/§5.4）。"""
    from .export import export_experiment

    exp = experiment.upper()
    cfg = load_common()["data"]
    root = project_root()
    data_dir = _artifacts_root() / "data" / exp
    traj_path = data_dir / "teacher_trajectories.jsonl"
    sel_path = data_dir / "sft_selected_ids.json"
    if not traj_path.exists() or not sel_path.exists():
        return {"experiment": exp, "status": "NOT_RUN",
                "reason": f"需要教师轨迹与选择结果（{traj_path.name}/{sel_path.name}）"}
    sel = json.loads(sel_path.read_text())
    # select 写侧键名是 selected_query_ids（demonstrations.select_demonstrations）；
    # 兼容 transform 回填的 selected_ids/ids。键名不认会把全部选择当空 -> "选中轨迹为空" 假失败。
    selected_ids = [str(q) for q in (
        sel.get("selected_query_ids") or sel.get("selected_ids") or sel.get("ids") or [])]
    lineage = sel.get("lineage") or {}
    rows_by_tid: dict[str, dict] = {}
    rows_by_qid: dict[str, dict] = {}
    for row in read_jsonl(traj_path):
        qid = str(row.get("query_id"))
        tid = row.get("trajectory_id")
        if tid is not None:
            rows_by_tid[str(tid)] = row
        if qid in selected_ids and qid not in rows_by_qid:
            rows_by_qid[qid] = row
    # 必须取 select 锁定的“首条合格轨迹”（lineage.source_trajectory_id），
    # 不是文件首行——合格轨迹可能是 candidate k=1..3，取首行会训到未合格样本。
    sft_train = []
    for q in selected_ids:
        want_tid = (lineage.get(q) or {}).get("source_trajectory_id")
        row = rows_by_tid.get(str(want_tid)) if want_tid is not None else None
        if row is None:
            row = rows_by_qid.get(q)   # 兜底：无 lineage 的旧产物按首行
        if row is not None:
            sft_train.append(row)
    if not sft_train:
        return {"experiment": exp, "status": "FAIL", "reason": "选中轨迹为空"}

    splits = _split_manifest()
    queries = _load_question_texts()
    split_sets = splits.get("splits", {})

    def _qs(names: list[str]) -> list[dict]:
        out = []
        for qid in names:
            q = queries.get(qid, {})
            if q.get("question"):
                out.append({"query_id": qid, "question": q["question"]})
        return out

    def _ids(key: str) -> list[str]:
        val = split_sets.get(key) or []
        if isinstance(val, dict):   # manifests/splits.json 真实形状：{target,actual,query_ids,...}
            val = val.get("query_ids") or []
        return [x if isinstance(x, str) else x.get("query_id") for x in val]

    rl_train = _qs(_ids("rl_train"))
    rl_val = _qs(_ids("dev_quality"))
    # SFT 验证轨迹从 dev_quality 独立生成（未生成时为空 -> PARTIAL 记录）。
    # 兼容带 shard 后缀的历史产物；一题一条（同题多文件/多候选时按文件序+行序取首条），
    # 与 sft_train 的去重口径一致，防 export 校验 duplicate query_id。
    val_rows_by_qid: dict[str, dict] = {}
    for val_p in sorted(data_dir.glob("dev_quality_trajectories*.jsonl")):
        for row in read_jsonl(val_p):
            qid = str(row.get("query_id"))
            if qid and qid not in val_rows_by_qid:
                val_rows_by_qid[qid] = row
    sft_val = list(val_rows_by_qid.values())
    result = export_experiment(
        experiment=exp,
        cfg=cfg,
        sft_train=sft_train,
        sft_val=sft_val,
        rl_train_questions=rl_train,
        rl_val_questions=rl_val,
        out_dir=data_dir,
        manifests_dir=root / "manifests",
        # 02 §1：A 每回合 1 调用；B/C/D 每回合最多 2 调用（system 指令随之不同）
        max_calls_per_turn=1 if exp == "A" else 2,
        eval_query_ids=_ids("hotpot_eval") + _ids("musique_eval"),
    )
    result["experiment"] = exp
    if not sft_val:
        result["status"] = "PARTIAL"
        result.setdefault("notes", []).append(
            "sft_val 为空：dev_quality 教师轨迹未生成（GPU 教师 rollout 后补）")
    else:
        # 成功路径必须带 status（否则消费侧把缺键当 FAIL——2026-11-02 B 数据任务误伤）
        result.setdefault("status", "PASS")
    return result


# ---------------------------------------------------------------------------
# data audit
# ---------------------------------------------------------------------------

def audit_experiment(experiment: str, *, strict: bool = False,
                     compare_to: str | None = None) -> dict[str, Any]:
    """审计导出产物：条数、query ID 去重/互斥、与 compare_to 的 query 集一致。"""
    exp = experiment.upper()
    data_dir = _artifacts_root() / "data" / exp
    problems: list[str] = []
    detail: dict[str, Any] = {}

    def _ids_from_parquet(path: Path) -> set[str]:
        import pyarrow.parquet as pq

        table = pq.read_table(path)
        col = "query_id" if "query_id" in table.column_names else None
        if col is None and "extra_info" in table.column_names:
            import pyarrow as pa

            extra = table.column("extra_info").to_pylist()
            return {json.loads(json.dumps(e)).get("query_id", "") for e in extra}
        return set(table.column(col).to_pylist()) if col else set()

    sft = data_dir / "sft_train.parquet"
    if not sft.exists():
        problems.append(f"missing {sft}")
    else:
        import pyarrow.parquet as pq

        n = pq.read_metadata(sft).num_rows
        detail["sft_train_rows"] = n
        if strict and n != 8192:
            problems.append(f"sft_train rows {n} != 8192")
        ids = _ids_from_parquet(sft)
        detail["sft_unique_query_ids"] = len(ids)
        if strict and len(ids) != n:
            problems.append(f"query ID 去重失败: unique {len(ids)} != rows {n}")

    if compare_to:
        other = _artifacts_root() / "data" / compare_to.upper()
        o_sft = other / "sft_train.parquet"
        if o_sft.exists() and sft.exists():
            a, b = _ids_from_parquet(sft), _ids_from_parquet(o_sft)
            detail["compare_to"] = compare_to
            detail["query_id_symmetric_diff"] = len(a ^ b)
            if strict and a != b:
                problems.append(f"SFT query ID 集与 {compare_to} 不一致（对称差 {len(a ^ b)}）")

    status = "PASS" if not problems else ("FAIL" if strict else "PARTIAL")
    return {"experiment": exp, "status": status, "problems": problems, "detail": detail}
