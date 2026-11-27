"""02_B 并行运行时单测：效率指标、机制对照、批次并发、stop 断言、并发时间线。"""
from __future__ import annotations

import time

import pytest

from search_agent_latency.evaluation.metrics import (retrieval_coverage_metrics,
                                                     trajectory_efficiency_metrics)
from search_agent_latency.evaluation.runner import (MECHANISM_PROFILES, TraceRecorder,
                                                    _EpisodeCtx, run_eval, run_one_episode)


# ---------------------------------------------------------------------------
# 效率指标（02 §2：原子调用/批次数/决策轮数/最长依赖路径）
# ---------------------------------------------------------------------------

def test_efficiency_metrics_serial_vs_batched():
    # 串行：4 个批次各 1 调用（read 依赖前一批 search 的发现）
    serial = [
        [{"name": "search", "arguments": {"query": "a"}}],
        [{"name": "read", "arguments": {"doc_id": "d_a"}}],
        [{"name": "search", "arguments": {"query": "b"}}],
        [{"name": "read", "arguments": {"doc_id": "d_b"}}],
    ]
    m = trajectory_efficiency_metrics(serial, discovered_by={"d_a": 0, "d_b": 2})
    assert m["atomic_calls"] == 4
    assert m["tool_batches"] == 4
    assert m["decision_rounds"] == 5
    # 依赖路径=发现→使用链深（search_a→read_a、search_b→read_b 各深 2）
    assert m["longest_dependency_path"] == 2
    assert m["parallel_utilization"] == 1.0

    # 批量化：2 个批次各 2 调用（read-read 合并）
    batched = [
        [{"name": "search", "arguments": {"query": "a"}},
         {"name": "search", "arguments": {"query": "b"}}],
        [{"name": "read", "arguments": {"doc_id": "d_a"}},
         {"name": "read", "arguments": {"doc_id": "d_b"}}],
    ]
    mb = trajectory_efficiency_metrics(batched, discovered_by={"d_a": 0, "d_b": 0})
    assert mb["atomic_calls"] == 4
    assert mb["tool_batches"] == 2
    assert mb["decision_rounds"] == 3
    assert mb["longest_dependency_path"] == 2     # search批 -> read批
    assert mb["parallel_utilization"] == 2.0


def test_efficiency_metrics_chain_depth():
    """search->read（发现 d）->read（同 doc 翻页仍算依赖链）链深按批次计。"""
    batches = [
        [{"name": "search", "arguments": {"query": "a"}}],
        [{"name": "read", "arguments": {"doc_id": "d_a"}}],
        [{"name": "read", "arguments": {"doc_id": "d_a"}}],
    ]
    m = trajectory_efficiency_metrics(batches, discovered_by={"d_a": 0})
    assert m["longest_dependency_path"] == 3


def test_efficiency_metrics_no_self_batch_edges():
    """同批内 read 依赖本批 search 已被执行器拒绝；指标层也不建同批边（02 §3.1）。"""
    batches = [[
        {"name": "search", "arguments": {"query": "a"}},
        {"name": "read", "arguments": {"doc_id": "d_a"}},
    ]]
    m = trajectory_efficiency_metrics(batches, discovered_by={"d_a": 0})
    assert m["longest_dependency_path"] == 1


def test_retrieval_coverage():
    cov = retrieval_coverage_metrics(["d_a", "d_x"], ["d_a", "d_b"])
    assert cov["gold_docs_retrieved"] == 1
    assert cov["retrieval_coverage"] == 0.5


# ---------------------------------------------------------------------------
# 机制对照 profile（02 §7 / 04 §8）
# ---------------------------------------------------------------------------

def test_mechanism_profiles_registered():
    assert set(MECHANISM_PROFILES) == {"A_batch_runtime", "B_serial_executor",
                                       "C_compact_runtime", "D_standard_runtime"}
    assert MECHANISM_PROFILES["A_batch_runtime"]["max_calls_per_turn"] == 2
    assert MECHANISM_PROFILES["B_serial_executor"]["executor"] == "serial"
    assert MECHANISM_PROFILES["C_compact_runtime"]["observation_mode"] == "extractive"
    assert MECHANISM_PROFILES["D_standard_runtime"]["observation_mode"] == "standard"


def test_mechanism_profile_weights_mismatch_rejected(tmp_path):
    with pytest.raises(ValueError, match="expects --experiment"):
        run_eval("B", "rl", "A_batch_runtime", str(tmp_path))


def test_mechanism_profile_not_run_is_honest(tmp_path):
    """无模型/服务时机制对照同样 NOT_RUN（不伪造），summary 记 mechanism 覆盖项。"""
    summary = run_eval("A", "rl", "A_batch_runtime", str(tmp_path / "out"))
    assert summary["status"] == "NOT_RUN"
    assert summary["mechanism"]["weights_from"] == "A"
    assert summary["executor"] == "parallel"


# ---------------------------------------------------------------------------
# 批次并发执行（02 §3.2：真并发 + 顺序稳定）
# ---------------------------------------------------------------------------

class _SlowClient:
    """同步检索客户端替身（runner._tool_payload 走同步接口）；阻塞 sleep 验证线程池并发。"""

    def __init__(self, delays):
        self.delays = delays
        self.events = []

    def search(self, query, top_k=5):
        self.events.append(("start", query, time.monotonic_ns()))
        time.sleep(self.delays.get(query, 0.01))
        self.events.append(("end", query, time.monotonic_ns()))
        return [{"doc_id": f"d_{query}", "title": query, "rank": 0, "score": 1.0,
                 "preview_text": "abc"}]

    def read(self, doc_id, start_sid=0, start_offset=0, expand=False):
        self.events.append(("start", f"read:{doc_id}", time.monotonic_ns()))
        time.sleep(self.delays.get(doc_id, 0.01))
        self.events.append(("end", f"read:{doc_id}", time.monotonic_ns()))
        return {"window_start": {"sid": start_sid, "offset": start_offset},
                "next_cursor": None,
                "sentences": [{"sid": 0, "text": "abc", "start_offset": 0,
                               "end_offset": 3, "is_complete": True}]}


class _SeqModel:
    """按轮次返回脚本化输出的假模型（generate()->dict 接口）。"""

    def __init__(self, texts: list[str]):
        self.texts = list(texts)

    def generate(self, messages, seed=0, max_tokens=0):
        text = self.texts.pop(0) if self.texts else '{"answer":"x","citations":[]}'
        return {"text": text, "ttft_s": 0.01, "tpot_s": 0.01, "output_tokens": 10}


def _two_call_text():
    from search_agent_latency.protocols.messages import render_tool_call_qwen3_coder

    return (render_tool_call_qwen3_coder("search", {"query": "slow", "top_k": 5})
            + render_tool_call_qwen3_coder("search", {"query": "fast", "top_k": 5}))


def test_runner_batch_concurrent_overlaps(tmp_path):
    """runner 批次执行真并发：慢+快两调用窗口重叠，顺序仍按模型输出。"""
    client = _SlowClient({"slow": 0.35, "fast": 0.05})
    tmp = tmp_path / "trace.jsonl"
    ctx = _EpisodeCtx(run_id="r", episode_id="e", query_id="q", experiment="B",
                      stage="rl", profile="quality", recorder=TraceRecorder(str(tmp), "r"),
                      counter=None, replay=False)
    model = _SeqModel([_two_call_text(), '{"answer":"x","citations":[]}'])
    rec = run_one_episode(model, client, "question", "q", ctx=ctx,
                          max_calls_per_turn=2, executor="parallel")
    assert rec["atomic_calls"] == 2
    starts = {q: t for ev, q, t in client.events if ev == "start"}
    ends = {q: t for ev, q, t in client.events if ev == "end"}
    assert ends["fast"] < ends["slow"], "expected overlap (fast finished while slow running)"
    import json

    lines = [json.loads(l) for l in tmp.read_text().splitlines() if l.strip()]
    tool_ends = [l for l in lines if l.get("event") == "tool_end"]
    assert [t["tool"] for t in tool_ends] == ["search", "search"]
    # 时间字段为真实 monotonic 量
    assert tool_ends[0]["start_ns"] > 0 and tool_ends[0]["end_ns"] >= tool_ends[0]["start_ns"]


def test_runner_serial_executor_no_overlap(tmp_path):
    client = _SlowClient({"slow": 0.15, "fast": 0.02})
    tmp = tmp_path / "trace.jsonl"
    ctx = _EpisodeCtx(run_id="r", episode_id="e", query_id="q", experiment="B",
                      stage="rl", profile="B_serial_executor",
                      recorder=TraceRecorder(str(tmp), "r"), counter=None, replay=False)
    model = _SeqModel([_two_call_text(), '{"answer":"x","citations":[]}'])
    rec = run_one_episode(model, client, "question", "q", ctx=ctx,
                          max_calls_per_turn=2, executor="serial")
    assert rec["atomic_calls"] == 2
    starts = {q: t for ev, q, t in client.events if ev == "start"}
    ends = {q: t for ev, q, t in client.events if ev == "end"}
    assert ends["slow"] <= starts["fast"], "serial executor must not overlap calls"


# ---------------------------------------------------------------------------
# stop-token 断言（02 §3.3）与并发探针
# ---------------------------------------------------------------------------

def test_rollout_stop_not_tool_close_only():
    from search_agent_latency.config import resolve_experiment
    from search_agent_latency.training.verl_adapter import resolve_verl_config

    for exp in "ABCD":
        resolved = resolve_verl_config(resolve_experiment(exp))
        stop = resolved.rl.get("actor_rollout_ref", {}).get("rollout", {}).get("stop")
        assert stop is None, f"{exp}: rollout.stop must be unset (not tool-close only)"


def test_smoke_concurrency_probe_timeline():
    from search_agent_latency import cli

    timeline = cli._concurrency_probe()
    assert timeline["overlap_verified"] is True
    assert timeline["order_stable"] is True
    assert timeline["executed_atomic_calls"] == 2
    assert timeline["overlap_ms"] > 0


# ---------------------------------------------------------------------------
# 跨 episode 公共在飞限额（02 §3.2：A/B/C/D 同一总限额）
# ---------------------------------------------------------------------------

def test_global_inflight_limit_across_episodes():
    """两个 episode 并发跑批时，公共信号量把总在飞压到限额内。"""
    import asyncio
    import threading

    from search_agent_latency.agent.executor import ToolExecutor, shared_tool_inflight
    from search_agent_latency.protocols.messages import ToolCall
    from search_agent_latency.protocols.visibility import EpisodeState

    class _AsyncClient:
        """executor 走 async 接口（duck-type async search/read）。"""

        def __init__(self):
            self.events = []

        async def search(self, query, top_k=5):
            self.events.append(("start", query, time.monotonic_ns()))
            await asyncio.sleep(0.15)
            self.events.append(("end", query, time.monotonic_ns()))
            return [{"doc_id": f"d_{query}", "title": query, "rank": 0,
                     "score": 1.0, "preview_text": "abc"}]

        async def read(self, doc_id, start_sid=0, start_offset=0, expand=False):
            return {"fragments": []}

    shared = threading.Semaphore(1)          # 人为收紧到 1 验证互斥
    client = _AsyncClient()
    ex_a = ToolExecutor(client, mode="parallel", max_calls_per_turn=2, global_semaphore=shared)
    ex_b = ToolExecutor(client, mode="parallel", max_calls_per_turn=2, global_semaphore=shared)
    st_a = EpisodeState(episode_id="a", question_id="q", model_revision="r", experiment="B", seed=1)
    st_b = EpisodeState(episode_id="b", question_id="q", model_revision="r", experiment="B", seed=2)

    async def _both():
        await asyncio.gather(
            ex_a.execute_batch([ToolCall("search", {"query": "a", "top_k": 5}, 0),
                                ToolCall("search", {"query": "b", "top_k": 5}, 1)], st_a, 1),
            ex_b.execute_batch([ToolCall("search", {"query": "a", "top_k": 5}, 0),
                                ToolCall("search", {"query": "b", "top_k": 5}, 1)], st_b, 1),
        )

    asyncio.run(_both())
    # 信号量=1：事件序列必须两两互斥（每次 start 前必有一次 end）
    ev = [e[0] for e in client.events]
    inflight = 0
    peak = 0
    for e in ev:
        inflight += 1 if e == "start" else -1
        peak = max(peak, inflight)
    assert peak == 1, f"global inflight exceeded limit, peak={peak}"
    assert st_a.atomic_calls == 2 and st_b.atomic_calls == 2


def test_default_executors_share_global_limit():
    """未显式传信号量的执行器默认共享同一公共限额（A 同样使用该总限额）。"""
    from search_agent_latency.agent.executor import ToolExecutor, shared_tool_inflight

    ex_a = ToolExecutor(_SlowClient({}), mode="serial", max_calls_per_turn=1)
    ex_b = ToolExecutor(_SlowClient({}), mode="parallel", max_calls_per_turn=2)
    assert ex_a.global_semaphore is ex_b.global_semaphore is shared_tool_inflight()
