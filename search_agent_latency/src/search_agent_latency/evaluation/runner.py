"""evaluation/runner.py —— 部署+episode 执行协调器（05 §7-§8）。

契约要点：
- trace.jsonl 事件 schema 精确字段（05 §8）：
  run_id / episode_id / query_id / event / round_index / call_index / tool /
  start_ns / end_ns / status / raw_tokens / visible_tokens / input_hash / output_hash。
- 三种时间分开（05 §7.2）：
  T_E2E：协调器收到请求 -> 最终答案与引用 JSON 完整生成且通过协议解析（不含离线 gold 评分）；
  T_first_final_content：最终回答正文开始出现（首个工具 token / “正在搜索” 不算首个答案）；
  每次 LLM 请求的 TTFT/TPOT 与工具时间用于定位瓶颈。
- 两个预登记 profile（05 §7.3）：latency_single（同时刻一个 episode）、
  latency_load8（8 个 episode 闭环并发）。失败保留真实 deadline/状态，不删失败样本。
- 用同一协调器 monotonic clock 测请求/响应时长；后端不提供 prefill/decode 分拆或 cache hit
  时填 null，不得用未经验证的 token/s 公式伪造（05 §8）。
- termination_reason 取 protocols.visibility.TERMINATION_REASONS。
- 重放/调试运行标 replay_not_wallclock_claim（05 §7.3），不得当主时延证据。
- 模型与检索接口用可注入 client（鸭子类型），无 GPU 环境可跑合成 episode 冒烟；
  无真实 checkpoint/服务时 run_eval 输出 status=NOT_RUN 空表并写 failures.jsonl，不编造结果。
"""
from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeoutError
from dataclasses import dataclass
from typing import Any, Sequence

from ..config import BUDGET_CONTRACT, resolve_experiment
from ..protocols.final_answer import parse_and_check
from ..protocols.messages import split_assistant_response
from ..protocols.tools import (READ_TOOL, SEARCH_TOOL, ToolError, serialize_error,
                               system_prompt_for, validate_tool_call)
from ..protocols.visibility import TERMINATION_REASONS, EpisodeState, VisibilityState
from ..retrieval.renderer import (render_search, render_standard_window,
                                  select_extractive_sentences)
from ..utils.hashing import sha256_json, sha256_text
from ..utils.io import write_json, write_jsonl
from .metrics import compression_metrics

# 05 §8 事件 schema 精确字段（顺序固定，缺值写 null，不加不减）
TRACE_FIELDS = (
    "run_id", "episode_id", "query_id", "event", "round_index", "call_index",
    "tool", "start_ns", "end_ns", "status", "raw_tokens", "visible_tokens",
    "input_hash", "output_hash",
)

PROFILES = ("quality", "latency_single", "latency_load8")
PROFILE_CONCURRENCY = {"quality": 1, "latency_single": 1, "latency_load8": 8}

# 机制对照（02 §7 / 04 §8）：不训练新权重，只换 runtime；主表仍用 quality/latency 预登记 profile。
# weights_from 记录应加载的实验权重；其余为 runtime 覆盖项。
MECHANISM_PROFILES = {
    # A-RL 权重在批量可用的 B runtime 中直接评测（仅改工具执行接口的收益）
    "A_batch_runtime": {"weights_from": "A", "max_calls_per_turn": 2,
                        "executor": "parallel", "observation_mode": "standard"},
    # B-RL 权重仍一次生成两调用，但服务按顺序执行（隔离工具并发的收益）
    "B_serial_executor": {"weights_from": "B", "max_calls_per_turn": 2,
                          "executor": "serial", "observation_mode": "standard"},
    # C-RL 权重 + D 压缩 runtime（直接压缩的收益）
    "C_compact_runtime": {"weights_from": "C", "max_calls_per_turn": 2,
                          "executor": "parallel", "observation_mode": "extractive"},
    # D-RL 权重回到全文观察（压缩训练与 observation 的交互）
    "D_standard_runtime": {"weights_from": "D", "max_calls_per_turn": 2,
                           "executor": "parallel", "observation_mode": "standard"},
}
ALL_PROFILES = PROFILES + tuple(MECHANISM_PROFILES)

# 后端能力：未提供即 null（05 §8 不得伪造）
NULLABLE_BACKEND_METRICS = ("ttft_s", "tpot_s", "prefill_tokens", "decode_tokens",
                            "actual_uncached_input_tokens", "prefix_cache_hits",
                            "model_queue_s")


# ---------------------------------------------------------------------------
# trace 记录
# ---------------------------------------------------------------------------

class TraceRecorder:
    """trace.jsonl 写入器：每个事件恰好 TRACE_FIELDS 15 个字段（缺失写 null）。

    并发安全（eval_driver 提到 quality concurrency=16）：write+flush 原子化，
    避免多线程写同一 fh 造成行交错。
    """

    def __init__(self, path: str, run_id: str):
        import threading

        self.path = str(path)
        self.run_id = run_id
        self._fh = open(self.path, "w", encoding="utf-8")
        self._lock = threading.Lock()

    def emit(self, **fields: Any) -> dict:
        row = {k: None for k in TRACE_FIELDS}
        row["run_id"] = self.run_id
        for k, v in fields.items():
            if k not in row:
                raise ValueError(f"unknown trace field {k!r}; schema is fixed to {TRACE_FIELDS}")
            row[k] = v
        with self._lock:
            self._fh.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
            self._fh.flush()
        return row

    def close(self) -> None:
        self._fh.close()


def _percentile(values: Sequence[float], q: float) -> float | None:
    if not values:
        return None
    xs = sorted(values)
    if len(xs) == 1:
        return float(xs[0])
    pos = (len(xs) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(xs) - 1)
    frac = pos - lo
    return float(xs[lo] * (1 - frac) + xs[hi] * frac)


def _summary_stats(values: Sequence[float]) -> dict:
    vals = [float(v) for v in values if v is not None]
    if not vals:
        return {"n": 0, "mean": None, "p50": None, "p90": None, "p95": None}
    return {
        "n": len(vals),
        "mean": sum(vals) / len(vals),
        "p50": _percentile(vals, 0.50),
        "p90": _percentile(vals, 0.90),
        "p95": _percentile(vals, 0.95),
    }


# ---------------------------------------------------------------------------
# 可注入 client 鸭子类型
# ---------------------------------------------------------------------------
# model_client.generate(messages, seed=..., max_tokens=...) -> str | dict
#   dict 形态可带后端指标：text / ttft_s / tpot_s / prefill_tokens / decode_tokens /
#   prefix_cache_hits / output_tokens；缺省一律 null，不推算。
# retrieval_client.search(query, top_k=...) -> list[dict]（doc_id/title/rank/score/preview_text）
# retrieval_client.read(doc_id, start_sid=..., start_offset=..., expand=...) -> 标准窗口 dict


@dataclass
class _LLMMetrics:
    text: str = ""
    ttft_s: float | None = None
    tpot_s: float | None = None
    prefill_tokens: int | None = None
    decode_tokens: int | None = None
    prefix_cache_hits: int | None = None
    output_tokens: int | None = None
    model_queue_s: float | None = None


def _call_model(model_client: Any, messages: list[dict], *, seed: int,
                max_tokens: int) -> _LLMMetrics:
    gen = getattr(model_client, "generate", model_client)
    out = gen(list(messages), seed=seed, max_tokens=max_tokens)
    if isinstance(out, str):
        return _LLMMetrics(text=out)
    if isinstance(out, dict):
        metrics = _LLMMetrics(text=str(out.get("text", "")))
        for key in NULLABLE_BACKEND_METRICS:
            if key in out and out[key] is not None:
                setattr(metrics, key, out[key])
        if out.get("output_tokens") is not None:
            metrics.output_tokens = int(out["output_tokens"])
        return metrics
    raise TypeError(f"model_client.generate must return str or dict, got {type(out)!r}")


def _execute_tool_call(
    retrieval_client: Any,
    name: str,
    arguments: dict,
    *,
    observation_mode: str,
    public_question: str,
    originating_search_query: str,
    visible: VisibilityState,
    counter: Any,
    timeout_s: float,
) -> tuple[str, dict, str | None]:
    """执行单个工具调用 -> (payload_str, render_meta, error_code)。单调用独立超时。

    render_meta（04 §7）：raw_tokens/visible_tokens/compression_wall_ms/
    serialized_payload_bytes/compression_fallback_reason/expand。
    """
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            fut = pool.submit(_tool_payload, retrieval_client, name, arguments,
                              observation_mode, public_question,
                              originating_search_query, visible, counter)
            payload, render_meta = fut.result(timeout=timeout_s)
    except FutureTimeoutError:
        err = ToolError("tool_timeout", f"{name} exceeded {timeout_s}s deadline")
        return serialize_error(err), _empty_render_meta(arguments), "tool_timeout"
    except Exception as e:  # noqa: BLE001
        err = ToolError("tool_execution_error", f"{type(e).__name__}: {e}")
        # 诊断（11-07）：内层异常文本此前只进对话序列，100% 复现时无法采样——打 stderr
        import sys as _sys
        print(f"[tool-exec-error] tool={name} args={str(arguments)[:120]} "
              f"{type(e).__name__}: {str(e)[:200]}", file=_sys.stderr, flush=True)
        return serialize_error(err), _empty_render_meta(arguments), "tool_execution_error"
    return payload, render_meta, None


def _empty_render_meta(arguments: dict) -> dict:
    return {"raw_tokens": 0, "visible_tokens": 0, "compression_wall_ms": 0.0,
            "serialized_payload_bytes": 0, "compression_fallback_reason": None,
            "expand": bool(arguments.get("expand", False))}


def _render_observation_meta(obs: Any, render_wall_ms: float) -> tuple[str, dict]:
    """渲染结果 -> (payload, meta)。render_wall_ms 为纯 CPU 渲染/压缩耗时（04 §7）。"""
    payload = obs.payload
    meta = {
        "raw_tokens": int(getattr(obs, "raw_tokens", 0)),
        "visible_tokens": int(getattr(obs, "visible_tokens", 0)),
        "compression_wall_ms": float(render_wall_ms),
        "serialized_payload_bytes": len(payload.encode("utf-8")),
        "compression_fallback_reason": (getattr(obs, "compression_meta", {}) or {}).get(
            "compression_fallback_reason"),
        "expand": bool((getattr(obs, "compression_meta", {}) or {}).get("expand", False)),
    }
    return payload, meta


def _tool_payload(
    retrieval_client: Any,
    name: str,
    arguments: dict,
    observation_mode: str,
    public_question: str,
    originating_search_query: str,
    visible: VisibilityState,
    counter: Any,
) -> tuple[str, dict]:
    """执行检索调用并渲染 observation；返回 (payload, render_meta)。

    compression_wall_ms 只计 CPU 渲染/压缩段（不含检索调用），并计入 E2E（04 §7）。
    """
    if name == SEARCH_TOOL:
        resp = retrieval_client.search(str(arguments.get("query", "")),
                                       top_k=int(arguments.get("top_k", 5)))
        # RetrievalClient.search 返回 /search JSON dict（{'query','top_k','results'}），
        # 失败返回 {'error': {...}}（11-06 实锤：runner 原来直接 list(dict) → 遍历出键名
        # → render AttributeError → tool_execution_error 洪水 28954 次）。此处解包：
        if isinstance(resp, dict) and "error" in resp:
            err_payload = resp["error"]
            err = ToolError(str(err_payload.get("code", "tool_error")),
                            str(err_payload.get("message", err_payload))[:200])
            # 诊断（11-07）：server 端结构化错误的请求参数与错误文本——定位 100% 复现源
            print(f"[search-error] args={str(arguments)[:150]} err={err.message[:150]}",
                  file=sys.stderr, flush=True)
            return serialize_error(err), _empty_render_meta(arguments), "tool_execution_error"
        results = resp.get("results", []) if isinstance(resp, dict) else list(resp)
        t0 = time.monotonic_ns()
        obs = render_search(list(results), counter,
                            query=str(arguments.get("query", "")))
        render_ms = (time.monotonic_ns() - t0) / 1e6
    elif name == READ_TOOL:
        window = retrieval_client.read(
            str(arguments.get("doc_id", "")),
            start_sid=int(arguments.get("start_sid", 0)),
            start_offset=int(arguments.get("start_offset", 0)),
            expand=bool(arguments.get("expand", False)),
        )
        if not isinstance(window, dict):
            raise TypeError("retrieval_client.read must return a standard window dict")
        t0 = time.monotonic_ns()
        if bool(arguments.get("expand", False)) or observation_mode == "standard":
            obs = render_standard_window(window, counter)
        else:
            pairs = set(visible.visible_pairs())
            obs = select_extractive_sentences(
                window, public_question, originating_search_query, None, counter,
                visible_pairs=pairs)
        render_ms = (time.monotonic_ns() - t0) / 1e6
    else:
        raise ValueError(f"unknown tool {name!r}")
    payload, meta = _render_observation_meta(obs, render_ms)
    meta["expand"] = bool(arguments.get("expand", False))   # 以模型动作参数为准（04 §4）
    return payload, meta


def _payload_tokens(payload: str, counter: Any, name: str, observation_mode: str,
                    arguments: dict) -> tuple[int, int]:
    """(raw_tokens, visible_tokens)：raw=未压缩正文，visible=实际可见正文（04 §7）。"""
    if counter is None:
        return 0, 0
    total = int(counter.count(payload))
    if name == SEARCH_TOOL or observation_mode == "standard" or arguments.get("expand"):
        return total, total
    # 抽取模式：visible 由 sentences 原文条目计，其余元数据不计正文
    try:
        obj = json.loads(payload)
        texts = [str(s.get("text", "")) for s in obj.get("sentences") or []
                 if isinstance(s, dict) and "start_offset" in s]
        visible = int(counter.count("\n".join(texts))) if texts else 0
    except json.JSONDecodeError:
        visible = total
    return total, visible


def _update_visibility(vis: VisibilityState, name: str, arguments: dict, payload: str) -> None:
    try:
        obj = json.loads(payload)
    except json.JSONDecodeError:
        return
    if name == SEARCH_TOOL and isinstance(obj, dict):
        doc_ids = [str(r["doc_id"]) for r in obj.get("results") or []
                   if isinstance(r, dict) and r.get("doc_id")]
        vis.note_search_hit(str(arguments.get("query", "")), doc_ids, 0, 0)
    elif name == READ_TOOL and isinstance(obj, dict):
        doc_id = str(obj.get("doc_id") or arguments.get("doc_id") or "")
        if doc_id not in vis.discovered_docs:
            return
        sentence_texts: dict[int, str] = {}
        fragments: list[dict] = []
        for s in obj.get("sentences") or []:
            if not isinstance(s, dict) or "start_offset" not in s:
                continue
            sid = int(s["sid"])
            fragments.append({"sid": sid, "start_offset": int(s["start_offset"]),
                              "end_offset": int(s["end_offset"])})
            if s.get("is_complete"):
                sentence_texts[sid] = str(s.get("text", ""))
            else:
                sentence_texts[sid] = "x" * (int(s["end_offset"]) + 1)
        if fragments:
            vis.note_read_window(doc_id, sentence_texts, fragments)


# ---------------------------------------------------------------------------
# 单 episode 执行
# ---------------------------------------------------------------------------

@dataclass
class _EpisodeCtx:
    run_id: str
    episode_id: str
    query_id: str
    experiment: str
    stage: str
    profile: str
    recorder: TraceRecorder
    counter: Any
    replay: bool


def run_one_episode(
    model_client: Any,
    retrieval_client: Any,
    question: str,
    query_id: str,
    *,
    ctx: _EpisodeCtx,
    seed: int = 0,
    budget: dict | None = None,
    max_calls_per_turn: int = 1,
    observation_mode: str = "standard",
    public_question: str = "",
    executor: str = "parallel",
    question_type: str = "",
    dataset: str = "hotpotqa",
    subset: str = "",
    gold: dict | None = None,
) -> dict:
    """执行一个带完整计时/trace 的 episode（05 §7-§8）。

    - 单调时钟贯穿全程；每次 LLM 请求与工具调用独立计时；
    - 同回合多个工具按模型输出顺序落 tool messages（并发执行、顺序稳定）；
    - 超时/失败保留真实 deadline 与状态，termination_reason 取 TERMINATION_REASONS。
    """
    budget = dict(BUDGET_CONTRACT if budget is None else budget)
    deadline_s = float(budget.get("episode_deadline_s", 180.0))
    tool_timeout_s = float(budget.get("tool_timeout_s", 10.0))
    max_atomic = int(budget["max_atomic_calls"])
    max_turns = int(budget["max_assistant_turns"])
    max_gen = int(budget["max_generated_tokens_per_episode"])

    t0 = time.monotonic_ns()
    rec = ctx.recorder
    vis = VisibilityState()
    state = EpisodeState(episode_id=ctx.episode_id, question_id=query_id,
                         model_revision="injected_or_resolved", experiment=ctx.experiment,
                         seed=seed)
    messages: list[dict] = [
        {"role": "system", "content": system_prompt_for(max_calls_per_turn)},
        {"role": "user", "content": question},
    ]
    counter = ctx.counter

    def _count(text: str) -> int:
        return int(counter.count(text)) if counter is not None else max(1, len(str(text).split()))

    def _elapsed_s() -> float:
        return (time.monotonic_ns() - t0) / 1e9

    rec.emit(event="episode_start", episode_id=ctx.episode_id, query_id=query_id,
             round_index=0, call_index=0, tool=None,
             start_ns=t0, end_ns=time.monotonic_ns(), status="ok",
             raw_tokens=0, visible_tokens=0,
             input_hash=sha256_json(messages), output_hash=None)

    record: dict[str, Any] = {
        "run_id": ctx.run_id,
        "episode_id": ctx.episode_id,
        "query_id": query_id,
        "experiment": ctx.experiment,
        "stage": ctx.stage,
        "profile": ctx.profile,
        "seed": seed,
        "deadline_s": deadline_s,
        "replay_not_wallclock_claim": bool(ctx.replay),
        "llm_requests": 0,
        "llm_ttft_s": None,
        "llm_tpot_s": None,
        "prefill_tokens": None,
        "decode_tokens": None,
        "actual_uncached_input_tokens": None,
        "prefix_cache_hits": None,
        "raw_tokens": 0,
        "visible_tokens": 0,
        "atomic_calls": 0,
        "tool_batches": 0,
        "assistant_turns": 0,
        "tool_time_s": 0.0,
        "llm_time_s": 0.0,
        "t_first_final_content_s": None,
        "protocol_ok": False,
        "visible_ok": False,
        "final_answer": None,
        # 04 §7 压缩/计时十字段（actual_uncached_input_tokens/prefix_cache_hits 缺省 null）
        "raw_observation_tokens": 0,
        "rendered_observation_tokens": 0,
        "compression_wall_ms": 0.0,
        "serialized_payload_bytes": 0,
        "read_expand_count": 0,
        "compression_fallback_count": 0,
        "decision_rounds": 0,
        "e2e_wall_ms": 0.0,
        # 方案表 4/5/8 记录项（行为与 token、时延拆解、子集与失败统计）
        "question_type": question_type,
        "dataset": dataset,
        "subset": subset,
        "gold": gold,
        "action_param_tokens": 0,
        "final_answer_tokens": 0,
        "input_tokens_total": 0,
        "model_queue_s": None,
        "input_protocol_s": 0.0,
        "tool_critical_path_s": 0.0,
        "llm_ttft_samples": [],
        "tool_error_count": 0,
        "protocol_fail": False,
        "invalid_citation": False,
    }
    ttfts: list[float] = []
    tpots: list[float] = []
    termination = "natural_final"
    status = "ok"
    failure: dict | None = None

    round_index = 0
    while True:
        if _elapsed_s() > deadline_s:
            termination = "episode_timeout"
            status = "timeout"
            failure = {"reason": "episode_deadline_exceeded",
                       "deadline_s": deadline_s, "elapsed_s": _elapsed_s(),
                       "deadline_source": "budget.episode_deadline_s"}
            break
        round_index += 1
        # 输入/协议开销：请求序列化+token 计数（方案表 5「输入／协议」，实测不估算）
        prep_start = time.monotonic_ns()
        _payload = json.dumps(messages, ensure_ascii=False, default=str)
        record["input_tokens_total"] += _count(_payload)
        record["input_protocol_s"] += (time.monotonic_ns() - prep_start) / 1e9
        req_start = time.monotonic_ns()
        try:
            lm = _call_model(model_client, messages, seed=seed + round_index,
                             max_tokens=int(budget["max_new_tokens_per_turn"]))
        except Exception as e:  # noqa: BLE001
            end = time.monotonic_ns()
            rec.emit(event="llm_error", episode_id=ctx.episode_id, query_id=query_id,
                     round_index=round_index, call_index=0, tool=None,
                     start_ns=req_start, end_ns=end, status="error",
                     raw_tokens=0, visible_tokens=0,
                     input_hash=sha256_json(messages), output_hash=None)
            termination = "infrastructure_error"
            status = "error"
            failure = {"reason": f"model_client_error:{type(e).__name__}", "detail": str(e),
                       "deadline_s": deadline_s, "elapsed_s": _elapsed_s()}
            # 即时可见（11-06 musique 100% 400 教训：detail 原来等 episode 收尾才写，
            # 全灭时 episodes/failures 都不会落盘 → 死因现场丢失。print 进 driver 的
            # eval_*.log，与 trace 并行可读）
            print(f"[llm_error] {ctx.episode_id} q={query_id} {failure['detail'][:400]}",
                  file=sys.stderr, flush=True)
            break
        end = time.monotonic_ns()
        record["llm_requests"] += 1
        record["llm_time_s"] += (end - req_start) / 1e9
        if lm.ttft_s is not None:
            ttfts.append(float(lm.ttft_s))
        if lm.model_queue_s is not None:
            record["model_queue_s"] = float(lm.model_queue_s)
        record["llm_ttft_samples"] = list(ttfts)
        if lm.tpot_s is not None:
            tpots.append(float(lm.tpot_s))
        if lm.prefill_tokens is not None:
            record["prefill_tokens"] = (record["prefill_tokens"] or 0) + int(lm.prefill_tokens)
        if lm.decode_tokens is not None:
            record["decode_tokens"] = (record["decode_tokens"] or 0) + int(lm.decode_tokens)
        if lm.prefix_cache_hits is not None:
            record["prefix_cache_hits"] = (record["prefix_cache_hits"] or 0) + int(lm.prefix_cache_hits)

        gen_tokens = _count(lm.text)
        record["raw_tokens"] += gen_tokens
        state.generated_tokens += gen_tokens
        state.assistant_turns += 1
        record["assistant_turns"] = state.assistant_turns
        rec.emit(event="llm_end", episode_id=ctx.episode_id, query_id=query_id,
                 round_index=round_index, call_index=0, tool=None,
                 start_ns=req_start, end_ns=end,
                 status="ok", raw_tokens=gen_tokens, visible_tokens=0,
                 input_hash=sha256_json(messages), output_hash=sha256_text(lm.text))

        preamble, calls, parse_errors, is_final = split_assistant_response(lm.text)
        # 诊断（11-07）：sft/rl 输出 126tok/轮全 no_calls——dump 每回合模型输出原文
        # 前 200 字符到 stderr（eval_*.log），真容一击可见。采样率 1/50 控制量。
        import os as _os
        if _os.environ.get("SAL_EVAL_DUMP_TEXT") == "1" and (
                ctx.episode_id.endswith("_0") or _os.environ.get("SAL_EVAL_DUMP_ALL") == "1"):
            print(f"[lm-text] q={query_id} round={round_index} is_final={is_final} "
                  f"calls={len(calls)} text[:200]={lm.text[:200]!r}", file=sys.stderr, flush=True)
        # 方案表 4：动作/参数 token 与最终答案 token 分开记
        if is_final:
            record["final_answer_tokens"] += gen_tokens
        else:
            record["action_param_tokens"] += gen_tokens

        if is_final:
            res = parse_and_check(lm.text, vis)
            final_visible = end if lm.ttft_s is None else req_start + int(lm.ttft_s * 1e9)
            record["t_first_final_content_s"] = (final_visible - t0) / 1e9
            if res.ok and res.final is not None:
                messages.append({"role": "assistant", "content": lm.text, "tool_calls": []})
                record["protocol_ok"] = True
                record["visible_ok"] = res.visible_ok
                record["invalid_citation"] = bool(getattr(res, "invisible_pairs", []))
                record["final_answer"] = {
                    "answer": res.final.answer,
                    "citations": [{"doc_id": c.doc_id, "sentence_ids": list(c.sentence_ids)}
                                  for c in res.final.citations],
                }
                termination = "natural_final"
                rec.emit(event="final", episode_id=ctx.episode_id, query_id=query_id,
                         round_index=round_index, call_index=0, tool=None,
                         start_ns=req_start, end_ns=end, status="ok",
                         raw_tokens=gen_tokens, visible_tokens=0,
                         input_hash=sha256_json(messages), output_hash=sha256_text(lm.text))
                break
            # 畸形 final JSON：预算内给可恢复反馈；预算耗尽记 budget_forced_final
            err = ToolError("protocol_error", res.error or "malformed_final_json")
            record["protocol_fail"] = True
            messages.append({"role": "assistant", "content": lm.text, "tool_calls": []})
            messages.append({"role": "tool", "content": serialize_error(err),
                             "tool_call_id": "call_protocol"})
            if state.assistant_turns >= max_turns or state.generated_tokens >= max_gen:
                termination = "budget_forced_final"
                status = "error"
                failure = {"reason": "budget_forced_final_after_malformed_final",
                           "error": err.message, "deadline_s": deadline_s,
                           "elapsed_s": _elapsed_s()}
                break
            continue

        if parse_errors or not calls:
            err = ToolError("protocol_error", "; ".join(parse_errors) or "no_calls")
            # 历史 assistant 消息不带结构化 tool_calls：content 已含完整 <tool_call>
            # XML（qwen3.8 模板按 content 渲染，语义等价）；且 vLLM 0.32 的 message
            # 校验只认 type='custom' 形态，发 type='function' 即 400（r9 实证）。
            messages.append({"role": "assistant", "content": lm.text})
            messages.append({"role": "tool", "content": serialize_error(err),
                             "tool_call_id": "call_protocol"})
            if state.assistant_turns >= max_turns:
                termination = "protocol_error"
                status = "error"
                failure = {"reason": "unrepaired_protocol_error", "error": err.message,
                           "deadline_s": deadline_s, "elapsed_s": _elapsed_s()}
                break
            continue

        if len(calls) > max_calls_per_turn:
            # 超额调用不被默默截断：整批可恢复错误反馈（02 §3.2）
            err = ToolError("too_many_calls",
                            f"at most {max_calls_per_turn} tool call(s) per turn, got {len(calls)}")
            messages.append({"role": "assistant", "content": lm.text})
            messages.append({"role": "tool", "content": serialize_error(err),
                             "tool_call_id": "call_protocol"})
            if state.assistant_turns >= max_turns:
                termination = "protocol_error"
                status = "error"
                failure = {"reason": "too_many_calls_unrepaired", "deadline_s": deadline_s,
                           "elapsed_s": _elapsed_s()}
                break
            continue

        if state.atomic_calls + len(calls) > max_atomic:
            err = ToolError("budget_exhausted",
                            f"atomic call budget {max_atomic} would be exceeded")
            messages.append({"role": "assistant", "content": lm.text})
            messages.append({"role": "tool", "content": serialize_error(err),
                             "tool_call_id": "call_protocol"})
            termination = "budget_forced_final"
            status = "error"
            failure = {"reason": "atomic_budget_exhausted", "deadline_s": deadline_s,
                       "elapsed_s": _elapsed_s()}
            break

        # 执行工具批：executor=parallel 时真并发（线程池上限 2、独立超时、单项失败不影响他项），
        # executor=serial 时顺序执行（B_serial_executor 诊断）；均按模型输出顺序回填（02 §3.2）。
        state.tool_batches += 1
        record["tool_batches"] = state.tool_batches
        snapshot_docs = set(vis.discovered_docs)

        def _run_one(i: int, call, validation) -> dict:
            from ..agent.executor import shared_tool_inflight

            t_start = time.monotonic_ns()
            render_meta = _empty_render_meta(call.arguments)
            if not validation.ok:
                t_end = time.monotonic_ns()
                payload = serialize_error(validation.error or ToolError("invalid_arguments", "?"))
                raw_tok, vis_tok = 0, 0
                err_code = validation.error.code if validation.error else "invalid_arguments"
            else:
                search_query = (str(call.arguments.get("query", ""))
                                if call.name == SEARCH_TOOL else "")
                inflight = shared_tool_inflight()   # 跨 episode 公共限额（02 §3.2，A 同享）
                inflight.acquire()
                try:
                    payload, render_meta, err_code = _execute_tool_call(
                        retrieval_client, call.name, validation.arguments,
                        observation_mode=observation_mode,
                        public_question=public_question or question,
                        originating_search_query=search_query,
                        visible=vis, counter=counter, timeout_s=tool_timeout_s)
                finally:
                    inflight.release()
                t_end = time.monotonic_ns()
                raw_tok, vis_tok = _payload_tokens(payload, counter, call.name,
                                                   observation_mode, validation.arguments)
                # RenderedObservation 元数据优先（raw=标准窗口正文、visible=实际渲染正文）
                if render_meta.get("raw_tokens"):
                    raw_tok = int(render_meta["raw_tokens"])
                    vis_tok = int(render_meta["visible_tokens"])
            return {"call": call, "payload": payload, "start": t_start, "end": t_end,
                    "status": "ok" if err_code is None else err_code,
                    "raw_tokens": raw_tok, "visible_tokens": vis_tok, "err_code": err_code,
                    "validation": validation, "render_meta": render_meta}

        validated = []
        for i, call in enumerate(calls):
            validated.append((i, call, validate_tool_call(
                call.name, call.arguments,
                discovered_docs=snapshot_docs,
                remaining_atomic_calls=max_atomic - state.atomic_calls)))

        batch_t0 = time.monotonic_ns()
        if executor == "parallel" and len(validated) > 1:
            from concurrent.futures import ThreadPoolExecutor

            with ThreadPoolExecutor(max_workers=2) as pool:
                futures = [pool.submit(_run_one, i, call, v) for i, call, v in validated]
                results = [f.result() for f in futures]     # 按提交顺序取回 = 模型输出顺序
        else:
            results = [_run_one(i, call, v) for i, call, v in validated]
        batch_t1 = time.monotonic_ns()

        call_rows: list[dict] = []
        tool_msg_entries: list[dict] = []
        for r in results:
            call_rows.append({k: r[k] for k in ("call", "payload", "start", "end", "status",
                                                "raw_tokens", "visible_tokens")})
            record["tool_time_s"] += (r["end"] - r["start"]) / 1e9
            state.atomic_calls += 1
            # 04 §7 压缩/计时累计（raw vs rendered、CPU 压缩耗时、序列化字节、expand/回退计数）
            meta = r.get("render_meta") or {}
            record["raw_observation_tokens"] += int(r["raw_tokens"])
            record["rendered_observation_tokens"] += int(r["visible_tokens"])
            record["compression_wall_ms"] += float(meta.get("compression_wall_ms") or 0.0)
            record["serialized_payload_bytes"] += int(meta.get("serialized_payload_bytes") or 0)
            if meta.get("expand"):
                record["read_expand_count"] += 1
            if meta.get("compression_fallback_reason"):
                record["compression_fallback_count"] += 1
            # 可见性按批次完成后、模型输出顺序合并（02 §2：批次共享执行前快照）
            if r["err_code"] is None and r["validation"].ok:
                _update_visibility(vis, r["call"].name, r["validation"].arguments, r["payload"])
            else:
                record["tool_error_count"] += 1   # 表 8 工具错误率（原子调用分母）
        record["tool_batch_wall_s"] = record.get("tool_batch_wall_s", 0.0) + \
            (batch_t1 - batch_t0) / 1e9
        # 表 5 工具关键路径 = 各批墙钟之和（批间串行）
        record["tool_critical_path_s"] = record["tool_batch_wall_s"]
        record["atomic_calls"] = state.atomic_calls
        record["visible_tokens"] += sum(r["visible_tokens"] for r in call_rows)

        # 同上：不带结构化 tool_calls（content 文本协议；vLLM 0.32 只认 custom 形态）
        messages.append({"role": "assistant", "content": preamble or ""})
        for i, r in enumerate(call_rows):
            tool_msg_entries.append({"role": "tool", "content": r["payload"],
                                     "tool_call_id": f"call_{round_index}_{i}"})
            rec.emit(event="tool_end", episode_id=ctx.episode_id, query_id=query_id,
                     round_index=round_index, call_index=state.atomic_calls - len(call_rows) + i,
                     tool=r["call"].name, start_ns=r["start"], end_ns=r["end"],
                     status=r["status"], raw_tokens=r["raw_tokens"],
                     visible_tokens=r["visible_tokens"],
                     input_hash=sha256_json({"name": r["call"].name,
                                             "arguments": r["call"].arguments}),
                     output_hash=sha256_text(r["payload"]))
        messages.extend(tool_msg_entries)

    elapsed = _elapsed_s()
    record.update({
        "status": status,
        "termination_reason": termination if termination in TERMINATION_REASONS
        else "infrastructure_error",
        "t_e2e_s": elapsed,
        "failure": failure,
        "termination_reasons_note": "see protocols.visibility.TERMINATION_REASONS",
    })
    # 04 §7：decision_rounds / e2e_wall_ms + 逐 episode 压缩指标汇总
    record["decision_rounds"] = int(record.get("assistant_turns") or 0)
    record["e2e_wall_ms"] = float(elapsed) * 1000.0
    # 表 5 其他协调开销 = E2E − LLM − 工具关键路径 − 压缩 − 输入/协议（不与分位数相加）
    record["other_coord_s"] = max(0.0, float(elapsed)
                                 - float(record.get("llm_time_s") or 0.0)
                                 - float(record.get("tool_critical_path_s") or 0.0)
                                 - float(record.get("compression_wall_ms") or 0.0) / 1000.0
                                 - float(record.get("input_protocol_s") or 0.0))
    record["compression_metrics"] = compression_metrics(
        raw_observation_tokens=record["raw_observation_tokens"],
        rendered_observation_tokens=record["rendered_observation_tokens"],
        compression_wall_ms=record["compression_wall_ms"],
        serialized_payload_bytes=record["serialized_payload_bytes"],
        read_expand_count=record["read_expand_count"],
        compression_fallback_count=record["compression_fallback_count"],
        decision_rounds=record["decision_rounds"],
        e2e_wall_ms=record["e2e_wall_ms"],
        actual_uncached_input_tokens=record.get("actual_uncached_input_tokens"),
        prefix_cache_hits=record.get("prefix_cache_hits"),
    )
    if ttfts:
        record["llm_ttft_s"] = sum(ttfts) / len(ttfts)
    if tpots:
        record["llm_tpot_s"] = sum(tpots) / len(tpots)
    # 后端未提供 prefill/decode 分拆或 cache hit 时保持 null（05 §8）
    rec.emit(event="episode_end", episode_id=ctx.episode_id, query_id=query_id,
             round_index=round_index, call_index=0, tool=None,
             start_ns=t0, end_ns=time.monotonic_ns(),
             status=status, raw_tokens=record["raw_tokens"],
             visible_tokens=record["visible_tokens"],
             input_hash=sha256_json(messages), output_hash=None)
    return record


# ---------------------------------------------------------------------------
# run_eval 协调器
# ---------------------------------------------------------------------------

def run_eval(
    experiment: str,
    stage: str,
    profile: str,
    out_dir: str,
    *,
    model_client: Any = None,
    retrieval_client: Any = None,
    queries: Sequence[dict] | None = None,
    counter: Any = None,
    seed: int = 0,
    replay: bool = False,
    concurrency: int | None = None,
    budget: dict | None = None,
    max_calls_per_turn: int | None = None,
    observation_mode: str | None = None,
    run_id: str | None = None,
    executor: str | None = None,
) -> dict:
    """评测协调器（05 §7-§8）。

    - model_client / retrieval_client 可注入（鸭子类型）；无真实 checkpoint/服务时
      输出 status=NOT_RUN 空表并写 failures.jsonl，**不得编造结果**。
    - profile: quality / latency_single / latency_load8（预登记固定，05 §7.3）
      或机制对照 A_batch_runtime / B_serial_executor / C_compact_runtime / D_standard_runtime
      （02 §7 / 04 §8：只换 runtime，不训练新权重）。
    - 产出：out_dir/{trace.jsonl, episodes.jsonl, failures.jsonl, summary.json}。
    """
    from pathlib import Path

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    run_id = run_id or f"run_{experiment}_{stage}_{profile}_{int(time.time())}"
    mechanism: dict | None = None
    if profile in MECHANISM_PROFILES:
        mechanism = dict(MECHANISM_PROFILES[profile])
        if mechanism.get("weights_from") and mechanism["weights_from"] != experiment:
            raise ValueError(
                f"mechanism profile {profile!r} expects --experiment "
                f"{mechanism['weights_from']!r} (got {experiment!r})")
        max_calls_per_turn = max_calls_per_turn or mechanism.get("max_calls_per_turn")
        observation_mode = observation_mode or mechanism.get("observation_mode")
        executor = executor or mechanism.get("executor")
    elif profile not in PROFILES:
        raise ValueError(f"unknown profile {profile!r}; expected one of {ALL_PROFILES}")
    executor = executor or "parallel"

    # 配置解析（实验配置不存在时退回公共预算；不伪造实验字段）
    cfg_max_calls = 1
    cfg_obs_mode = observation_mode or "standard"
    cfg_budget = dict(BUDGET_CONTRACT if budget is None else budget)
    try:
        resolved = resolve_experiment(experiment)
        cfg_max_calls = int(resolved.get("agent.max_calls_per_turn", 1))
        cfg_obs_mode = observation_mode or str(resolved.get("agent.observation_mode", "standard"))
    except Exception:  # noqa: BLE001
        pass
    if max_calls_per_turn is not None:
        cfg_max_calls = int(max_calls_per_turn)

    failures: list[dict] = []
    if model_client is None or retrieval_client is None or not queries:
        reason = ("no model client or retrieval client bound (no real checkpoint/service available)"
                  if (model_client is None or retrieval_client is None)
                  else "no evaluation queries provided")
        failures.append({
            "run_id": run_id, "experiment": experiment, "stage": stage, "profile": profile,
            "reason": reason, "status": "NOT_RUN",
            "deadline_s": cfg_budget.get("episode_deadline_s"),
        })
        write_jsonl(out / "episodes.jsonl", [])
        write_jsonl(out / "failures.jsonl", failures)
        write_jsonl(out / "trace.jsonl", [])
        summary = {
            "run_id": run_id, "experiment": experiment, "stage": stage, "profile": profile,
            "status": "NOT_RUN", "reason": reason,
            "mechanism": mechanism, "executor": executor,
            "counts": {"episodes": 0, "ok": 0, "failed": 0, "timeout": 0},
            "timing": None,
            "replay_not_wallclock_claim": bool(replay),
            "termination_reasons": {},
            "backends": {"prefill_decode_split": None, "cache_hits": None,
                         "note": "null when backend does not expose the metric (no fabrication)"},
            "outputs": {"trace": str(out / "trace.jsonl"), "episodes": str(out / "episodes.jsonl"),
                        "failures": str(out / "failures.jsonl")},
        }
        write_json(out / "summary.json", summary)
        return summary

    recorder = TraceRecorder(str(out / "trace.jsonl"), run_id)
    records: list[dict] = []
    try:
        n_workers = int(concurrency or PROFILE_CONCURRENCY.get(profile, 1))

        def _job(item: tuple[int, dict]) -> dict:
            idx, q = item
            ctx = _EpisodeCtx(
                run_id=run_id,
                episode_id=f"ep_{experiment}_{stage}_{q.get('query_id', idx)}_{idx}",
                query_id=str(q.get("query_id", f"q{idx}")),
                experiment=experiment, stage=stage, profile=profile,
                recorder=recorder, counter=counter, replay=replay,
            )
            return run_one_episode(
                model_client, retrieval_client,
                str(q.get("question", "")), str(q.get("query_id", f"q{idx}")),
                ctx=ctx, seed=seed + idx, budget=cfg_budget,
                max_calls_per_turn=cfg_max_calls, observation_mode=cfg_obs_mode,
                public_question=str(q.get("question", "")),
                executor=executor,
                question_type=str(q.get("type") or q.get("question_type") or ""),
                dataset=str(q.get("dataset") or "hotpotqa"),
                subset=str(q.get("subset") or ""),
                gold=q.get("gold"))

        items = list(enumerate(queries))
        if n_workers <= 1:
            records = [_job(it) for it in items]
        else:
            with ThreadPoolExecutor(max_workers=n_workers) as pool:
                records = list(pool.map(_job, items))
    finally:
        recorder.close()

    ok_records = [r for r in records if r["status"] == "ok"]
    failed = [r for r in records if r["status"] != "ok"]
    for r in failed:
        failures.append({
            "run_id": run_id, "experiment": experiment, "stage": stage, "profile": profile,
            "episode_id": r["episode_id"], "query_id": r["query_id"],
            "status": r["status"], "termination_reason": r["termination_reason"],
            "deadline_s": r["deadline_s"], "t_e2e_s": r["t_e2e_s"],
            "failure": r.get("failure"),
        })

    # 超时/失败样本保留真实 deadline 与耗时，不做“只报最快成功集”的过滤（05 §7.2）
    def _times(key: str) -> list[float]:
        return [r[key] for r in records if r.get(key) is not None]

    timing = {
        "t_e2e_s": _summary_stats([r["t_e2e_s"] for r in records]),
        "t_first_final_content_s": _summary_stats(_times("t_first_final_content_s")),
        "tool_time_s": _summary_stats([r["tool_time_s"] for r in records]),
        "llm_ttft_s": _summary_stats(_times("llm_ttft_s")) if _times("llm_ttft_s") else None,
        "llm_tpot_s": _summary_stats(_times("llm_tpot_s")) if _times("llm_tpot_s") else None,
        "scope": "all episodes incl. failures/timeouts with real elapsed; "
                 "successful-only subset is diagnostic, not the main table",
    }
    term_counts: dict[str, int] = {}
    for r in records:
        term_counts[r["termination_reason"]] = term_counts.get(r["termination_reason"], 0) + 1

    write_jsonl(out / "episodes.jsonl", records)
    write_jsonl(out / "failures.jsonl", failures)
    summary = {
        "run_id": run_id, "experiment": experiment, "stage": stage, "profile": profile,
        "status": "OK",
        "mechanism": mechanism,
        "executor": executor,
        "counts": {"episodes": len(records), "ok": len(ok_records),
                   "failed": len(failed), "timeout":
                       sum(1 for r in records if r["termination_reason"] == "episode_timeout")},
        "timing": timing,
        "termination_reasons": term_counts,
        "replay_not_wallclock_claim": bool(replay),
        "backends": {
            "prefill_decode_split": None if any(r["prefill_tokens"] is None for r in records)
            else "reported",
            "cache_hits": None if any(r["prefix_cache_hits"] is None for r in records)
            else "reported",
            "note": "null when backend does not expose the metric (no fabrication)",
        },
        "outputs": {"trace": str(out / "trace.jsonl"), "episodes": str(out / "episodes.jsonl"),
                    "failures": str(out / "failures.jsonl")},
    }
    write_json(out / "summary.json", summary)
    return summary
