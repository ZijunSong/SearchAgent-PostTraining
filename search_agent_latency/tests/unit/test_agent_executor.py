"""批次执行器单测（02 §3/§6）：并发重叠、顺序稳定、依赖拒绝、超时、配额。"""
from __future__ import annotations

import asyncio
import time

import pytest

from search_agent_latency.agent.executor import ToolExecutor
from search_agent_latency.agent.termination import BudgetLedger
from search_agent_latency.protocols.messages import ToolCall
from search_agent_latency.protocols.visibility import EpisodeState


class FakeClient:
    """可控延迟的假检索客户端。"""

    def __init__(self, delays: dict[str, float] | None = None):
        self.delays = delays or {}
        self.calls: list[tuple] = []

    async def search(self, query: str, top_k: int = 5) -> dict:
        self.calls.append(("search", query))
        await asyncio.sleep(self.delays.get(query, 0.01))
        return {"results": [{"doc_id": f"d_{query}", "title": query, "rank": 0}]}

    async def read(self, doc_id: str, start_sid: int = 0, start_offset: int = 0,
                   expand: bool = False) -> dict:
        self.calls.append(("read", doc_id))
        await asyncio.sleep(self.delays.get(doc_id, 0.01))
        return {"fragments": [{"sid": 0, "start_offset": 0, "end_offset": 5}],
                "window_start": {"sid": start_sid, "offset": start_offset},
                "next_cursor": None}


def _state(discovered: set[str] | None = None) -> EpisodeState:
    st = EpisodeState(episode_id="e", question_id="q", model_revision="r", experiment="B", seed=1)
    st.visibility.discovered_docs |= discovered or set()
    return st


def _run(coro):
    return asyncio.run(coro)


def test_parallel_overlap_real_concurrency():
    client = FakeClient({"a": 0.3, "b": 0.3})
    ex = ToolExecutor(client, mode="parallel", max_calls_per_turn=2)
    st = _state()
    calls = [ToolCall("search", {"query": "a", "top_k": 5}, 0),
             ToolCall("search", {"query": "b", "top_k": 5}, 1)]
    t0 = time.monotonic()
    outs = _run(ex.execute_batch(calls, st, 1, BudgetLedger()))
    elapsed = time.monotonic() - t0
    assert all(o.ok for o in outs)
    assert elapsed < 0.55, f"expected overlap, got {elapsed:.2f}s"
    assert st.atomic_calls == 2


def test_order_stable_when_latency_swapped():
    client = FakeClient({"a": 0.3, "b": 0.01})
    ex = ToolExecutor(client, mode="parallel", max_calls_per_turn=2)
    st = _state()
    calls = [ToolCall("search", {"query": "a", "top_k": 5}, 0),
             ToolCall("search", {"query": "b", "top_k": 5}, 1)]
    outs = _run(ex.execute_batch(calls, st, 1, BudgetLedger()))
    # 慢的先提交 -> 输出顺序仍按模型输出顺序
    assert outs[0].call.arguments["query"] == "a"
    assert outs[1].call.arguments["query"] == "b"
    assert outs[0].end_ns > outs[1].end_ns


def test_dependency_reject_same_batch_search_then_read():
    client = FakeClient()
    ex = ToolExecutor(client, mode="parallel", max_calls_per_turn=2)
    st = _state()
    # read 引用本批 search 才产生的 doc_id -> 快照中不存在 -> 拒绝
    calls = [ToolCall("search", {"query": "a", "top_k": 5}, 0),
             ToolCall("read", {"doc_id": "d_a", "start_sid": 0, "start_offset": 0, "expand": False}, 1)]
    outs = _run(ex.execute_batch(calls, st, 1, BudgetLedger()))
    assert outs[0].ok
    assert not outs[1].ok
    assert outs[1].error.code == "unknown_doc_id"


def test_read_only_discovered_docs():
    client = FakeClient()
    ex = ToolExecutor(client, mode="serial", max_calls_per_turn=1)
    st = _state({"d_known"})
    calls = [ToolCall("read", {"doc_id": "d_unknown", "start_sid": 0, "start_offset": 0, "expand": False}, 0)]
    outs = _run(ex.execute_batch(calls, st, 1, BudgetLedger()))
    assert not outs[0].ok and outs[0].error.code == "unknown_doc_id"
    calls = [ToolCall("read", {"doc_id": "d_known", "start_sid": 0, "start_offset": 0, "expand": False}, 1)]
    outs = _run(ex.execute_batch(calls, st, 2, BudgetLedger()))
    assert outs[0].ok


def test_single_timeout_keeps_other_result():
    client = FakeClient({"slow": 5.0, "fast": 0.01})
    ex = ToolExecutor(client, mode="parallel", max_calls_per_turn=2, timeout_s=0.2)
    st = _state()
    calls = [ToolCall("search", {"query": "slow", "top_k": 5}, 0),
             ToolCall("search", {"query": "fast", "top_k": 5}, 1)]
    outs = _run(ex.execute_batch(calls, st, 1, BudgetLedger()))
    assert not outs[0].ok and outs[0].error.code == "tool_timeout"
    assert outs[1].ok
    assert st.atomic_calls == 1   # executed 只计成功实际执行


def test_quota_two_calls_increment_by_two():
    client = FakeClient()
    ex = ToolExecutor(client, mode="parallel", max_calls_per_turn=2)
    st = _state()
    calls = [ToolCall("search", {"query": "x", "top_k": 5}, 0),
             ToolCall("search", {"query": "y", "top_k": 5}, 1)]
    _run(ex.execute_batch(calls, st, 1, BudgetLedger()))
    assert st.atomic_calls == 2
    assert st.attempted_calls == 2


def test_over_calls_rejected_not_truncated():
    client = FakeClient()
    ex = ToolExecutor(client, mode="parallel", max_calls_per_turn=2)
    st = _state()
    calls = [ToolCall("search", {"query": str(i), "top_k": 5}, i) for i in range(3)]
    outs = _run(ex.execute_batch(calls, st, 1, BudgetLedger()))
    assert len(outs) == 3                       # 不静默截断
    assert all(not o.ok and o.error.code == "too_many_calls" for o in outs)
    assert st.atomic_calls == 0
    assert st.attempted_calls == 3              # 全部计入 attempted


def test_budget_exhausted_rejects_batch():
    client = FakeClient()
    ex = ToolExecutor(client, mode="serial", max_calls_per_turn=1)
    st = _state({"d0"})
    budget = BudgetLedger()
    budget.register_proposed_calls(12)
    calls = [ToolCall("read", {"doc_id": "d0", "start_sid": 0, "start_offset": 0, "expand": False}, 0)]
    outs = _run(ex.execute_batch(calls, st, 1, budget))
    assert not outs[0].ok and outs[0].error.code == "budget_exhausted"


def test_top_k_must_be_five():
    client = FakeClient()
    ex = ToolExecutor(client, mode="serial", max_calls_per_turn=1)
    st = _state()
    calls = [ToolCall("search", {"query": "q", "top_k": 3}, 0)]
    outs = _run(ex.execute_batch(calls, st, 1, BudgetLedger()))
    assert not outs[0].ok and outs[0].error.code == "invalid_arguments"
