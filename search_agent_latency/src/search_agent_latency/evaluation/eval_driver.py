"""A 实验 eval 驱动（05 §6 主表）：初始 Qwen / SFT-final / RL-final × 4 split。

- model_client：vLLM OpenAI 兼容 /v1/chat/completions（tools 注入 qwen3_coder 工具协议，
  enable_thinking=false 每轮生效——与教师/RL rollout 同口径）；
- retrieval_client：复用 retrieval.client.RetrievalClient（runner 侧 _execute_tool_call
  是同步调用，而 RetrievalClient 是 async——这里用 sync 包装，event loop 按调用惰性起）；
- queries：manifests/splits.json 成员 + labels.jsonl（query_id -> question/answer/gold）。
  gold 键按 metrics.aggregate_quality 期望构造：answer / support_pairs（hotpot 句级
  (title, sid) 对）/ paragraphs（musique 段落 idx）。

用法（集群节点上）：
  python -m search_agent_latency.evaluation.eval_driver \
    --model-base-url http://127.0.0.1:8000/v1 \
    --retrieval-url http://127.0.0.1:8790 \
    --split dev_quality --stage rl \
    --model-path /mnt/songzijun/outputs/searchagent-latency-A-seed1/export_rl \
    --out artifacts/eval/A_rl_dev_quality
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
from pathlib import Path

from ..retrieval.client import RetrievalClient
from .runner import run_eval

_ARTIFACTS = Path(__file__).resolve().parents[3] / "artifacts"
_LABELS = _ARTIFACTS / "data" / "corpus" / "private_labels" / "labels.jsonl"
_SPLITS = Path(__file__).resolve().parents[3] / "manifests" / "splits.json"


class SyncRetrievalAdapter:
    """RetrievalClient(async) -> runner 期望的同步接口。

    run_one_episode 走 ThreadPoolExecutor 并发（每 episode 一个线程）。RetrievalClient
    按 (loop) 惰性建 httpx.AsyncClient，但**单实例跨 64 线程共享时有竞态**：_ensure_client
    的检查-重建无锁，并发下 client 被多个 loop 交叉使用 → "Event loop is closed"/
    RuntimeError → tool_execution_error 洪水（11-06 r12 sft/rl 全灭 28954 次实锤，
    r6 并发 1 时无此问题）。
    修：**threading.local per-thread 独立 adapter/client**——每个 worker 线程首次使用时
    建自己的 RetrievalClient，loop 本地生命周期天然安全，无锁无竞态。
    """

    def __init__(self, base_url: str, timeout_s: float = 20.0):
        self._base_url = base_url
        self._timeout_s = timeout_s
        self._local = threading.local()

    def _client_for_thread(self):
        c = getattr(self._local, "client", None)
        if c is None:
            c = RetrievalClient(base_url=self._base_url, timeout_s=self._timeout_s)
            self._local.client = c
        return c

    def search(self, query: str, top_k: int = 5) -> list[dict]:
        import asyncio

        return self._run(self._client_for_thread().search(query, top_k=top_k))

    def read(self, doc_id: str, start_sid: int = 0, start_offset: int = 0,
             expand: bool = False) -> dict:
        import asyncio

        return self._run(self._client_for_thread().read(doc_id, start_sid=start_sid,
                                                        start_offset=start_offset,
                                                        expand=expand))

    def _run(self, coro):
        import asyncio

        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None
        if loop is not None:
            raise RuntimeError("SyncRetrievalAdapter must be used in worker threads, not a running loop")
        return asyncio.run(coro)


class VLLMChatClient:
    """model_client 协议：generate(messages, seed=..., max_tokens=...) -> str。

    - tools 注入 TOOL_SCHEMAS（qwen3_coder 协议，与训练 rollout 同源）；
    - enable_thinking=False（00 §1 口径）；
    - greedy（quality/latency 主表口径，05 §7.3）。
    """

    def __init__(self, base_url: str, model_name: str = "model",
                 timeout_s: float = 600.0, max_retries: int = 8):
        import httpx

        self._http = httpx.Client(timeout=timeout_s)
        self._url = base_url.rstrip("/") + "/chat/completions"
        self._model = model_name
        self._max_retries = max_retries

    def generate(self, messages: list[dict], *, seed: int = 0,
                 max_tokens: int = 512) -> str:
        from ..protocols.tools import TOOL_SCHEMAS

        payload = {
            "model": self._model,
            "messages": messages,
            # 工具协议与训练一致（根因修复，diag_report 实锤）：SFT/RL 训练渲染时
            # chat template 注入 1943 token 的 "# Tools" 段（tools 字段触发），模型学
            # 的是"带工具段的 prompt → XML tool_call"。评测不发 tools = prompt 缺段
            # → SFT/RL 行为崩坏（95.5% missing_answer_field），base 不敏感所以正常。
            # 恢复发 tools + serve 端 --enable-auto-tool-choice --tool-call-parser
            # qwen3_coder（vLLM 内置，与本工程 XML 协议同源）→ 400 根除 + prompt 一致。
            # tool_choice="none"：显式压制 vLLM OpenAI 层的 auto 语义——11-06/11-07 实锤
            # 「带 tools 且未显式 tool_choice」vLLM 默认按 auto 校验（要求 serve 端开
            # --enable-auto-tool-choice，否则 400）。none=服务端不做结构化解析，<tool_call>
            # XML 原样留在 content——runner 的 qwen3_coder 文本协议自行解析（与训练
            # rollout 读取路径一致），且规避 qwen3coder parser 间歇 ValueError 崩溃。
            "tools": TOOL_SCHEMAS,
            "tool_choice": "none",
            "temperature": 0.0,
            "top_p": 1.0,
            "max_tokens": int(max_tokens),
            "seed": int(seed),
            "chat_template_kwargs": {"enable_thinking": False},
        }
        last: Exception | None = None
        for attempt in range(self._max_retries):
            try:
                resp = self._http.post(self._url, json=payload)
                if resp.status_code >= 400:
                    # 400 响应体是定位关键（wxlqw/pfeol/91v4z 三任务 100% 400 却只见 Bad Request）：
                    # vLLM 的 detail JSON 在 body 里，不落 APIServer 日志
                    raise RuntimeError(
                        f"HTTP {resp.status_code}: {resp.text[:500]}")
                resp.raise_for_status()
                msg = resp.json()["choices"][0]["message"]
                content = msg.get("content") or ""
                tcs = msg.get("tool_calls") or []
                if tcs and "<tool_call>" not in content:
                    from ..protocols.messages import render_tool_call_qwen3_coder

                    blocks = []
                    for tc in tcs:
                        fn = tc.get("function") or {}
                        args = fn.get("arguments") or {}
                        if isinstance(args, str):
                            try:
                                args = json.loads(args)
                            except json.JSONDecodeError:
                                pass
                        blocks.append(render_tool_call_qwen3_coder(fn.get("name", ""), args))
                    content = (content + "".join(blocks)) if content else "".join(blocks)
                return content
            except Exception as e:  # noqa: BLE001 —— 短退避重试（rank 抖动），最后抛出
                last = e
                import time

                time.sleep(min(2 ** attempt, 30))
        raise RuntimeError(f"model generate failed after {self._max_retries} retries: {last!r}")


def load_split_queries(split: str) -> list[dict]:
    """splits.json 成员 × labels.jsonl -> runner 期望的 queries（question/query_id/gold/...）。"""
    splits = json.loads(_SPLITS.read_text())
    entry = splits.get("splits", {}).get(split)
    if not entry:
        raise SystemExit(f"unknown split: {split}")
    want = set(entry["query_ids"])

    by_id: dict[str, dict] = {}
    with open(_LABELS) as f:
        for line in f:
            d = json.loads(line)
            if d.get("query_id") in want:
                by_id[d["query_id"]] = d
    missing = want - set(by_id)
    if missing:
        print(f"[eval_driver] WARN: {len(missing)} qids missing from labels.jsonl", file=sys.stderr)

    queries: list[dict] = []
    for qid in sorted(want):
        d = by_id.get(qid)
        if not d:
            continue
        dataset = d.get("dataset") or "hotpotqa"
        if dataset == "musique":
            gold = {
                "answer": d.get("answer", ""),
                "paragraphs": sorted({gs.get("paragraph_idx") for gs in (d.get("gold_support") or [])
                                     if gs.get("paragraph_idx") is not None}),
            }
        else:
            gold = {
                "answer": d.get("answer", ""),
                "support_pairs": [[gs.get("title"), gs.get("sid")] for gs in (d.get("gold_support") or [])],
            }
        queries.append({
            "query_id": qid,
            "question": d.get("question", ""),
            "gold": gold,
            "dataset": "musique" if dataset == "musique" else "hotpotqa",
            "question_type": d.get("type") or d.get("level") or "",
        })
    return queries


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="search_agent_latency.evaluation.eval_driver")
    ap.add_argument("--model-base-url", required=True, help="vLLM OpenAI 兼容 base（…/v1）")
    ap.add_argument("--retrieval-url", required=True, help="retrieval server base")
    ap.add_argument("--split", required=True,
                    choices=("dev_quality", "dev_latency", "hotpot_eval", "musique_eval"))
    ap.add_argument("--stage", default="rl", choices=("base", "sft", "rl"))
    ap.add_argument("--experiment", default="A", choices=("A", "B"),
                    help="实验契约：A=max_calls 1/serial；B=max_calls 2/parallel（决定 runner 的回合调用上限）")
    ap.add_argument("--model-path", default="", help="审计用：被评模型路径（写进 summary）")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--concurrency", type=int, default=None,
                    help="默认 quality=1 / latency_load8=8（PROFILE_CONCURRENCY）")
    ap.add_argument("--limit", type=int, default=0, help=">0 时只评前 N 题（smoke 用）")
    args = ap.parse_args(argv)

    queries = load_split_queries(args.split)
    if args.limit > 0:
        queries = queries[: args.limit]
    if not queries:
        raise SystemExit("no queries resolved")

    model = VLLMChatClient(args.model_base_url)
    retrieval = SyncRetrievalAdapter(args.retrieval_url)

    # TokenCounter（11-07 终局定位）：render/compression 全链要 counter.count()，
    # eval_driver 此前不传 → ctx.counter=None → 'NoneType' object has no attribute
    # 'count' → 28954+ 次 tool_execution_error（12 层坑最后一层）。
    from ..utils.tokens import get_token_counter
    counter = get_token_counter(args.model_path or None)
    print(f"[eval_driver] token counter ready: {type(counter).__name__}", flush=True)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    # 指南 §7.1：评测接收 resolved contract，缺失/失败直接报错——禁止回退默认值
    # （旧 except 回退曾把契约问题静默成"A 硬编码"，sft/rl 全灭的成因之一）。
    from ..config import resolve_experiment
    from ..contracts.experiment import resolve_contract
    cfg = resolve_experiment(args.experiment)
    contract = resolve_contract(args.experiment)
    exp_max_calls = contract.max_calls_per_turn
    print(f"[eval_driver] experiment={args.experiment} contract={contract.digest()[:8]} "
          f"max_calls_per_turn={exp_max_calls} parallel={contract.parallel_independent_calls} "
          f"early_exit={contract.early_exit}", flush=True)
    summary = run_eval(
        experiment=args.experiment, stage=args.stage,
        profile="quality" if args.split == "dev_quality" else
                ("latency_load8" if args.split == "dev_latency" else "quality"),
        out_dir=str(out), model_client=model, retrieval_client=retrieval,
        queries=queries, seed=args.seed, concurrency=args.concurrency,
        counter=counter, max_calls_per_turn=exp_max_calls,
    )
    summary.setdefault("model_path", args.model_path)
    summary.setdefault("split", args.split)
    (out / "driver_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    print(json.dumps({k: summary.get(k) for k in ("status", "n_episodes", "split", "model_path")},
                     ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
