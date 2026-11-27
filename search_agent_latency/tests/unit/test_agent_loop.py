"""episode loop 单测（01 §4/§10 错误面）。"""
from __future__ import annotations

import asyncio

from search_agent_latency.agent.executor import ToolExecutor
from search_agent_latency.agent.loop import run_episode
from search_agent_latency.protocols.messages import render_tool_call_qwen3_coder


class FakeClient:
    async def search(self, query: str, top_k: int = 5) -> dict:
        return {"results": [{"doc_id": f"d_{query}", "title": query, "rank": 0}]}

    async def read(self, doc_id: str, start_sid: int = 0, start_offset: int = 0,
                   expand: bool = False) -> dict:
        return {"fragments": [{"sid": 0, "start_offset": 0, "end_offset": 5, "text": "hello"}],
                "window_start": {"sid": start_sid, "offset": start_offset}, "next_cursor": None}


CFG = {"agent": {"max_calls_per_turn": 1}, "budget": {}}


def _executor(mode="serial", max_calls=1):
    return ToolExecutor(FakeClient(), mode=mode, max_calls_per_turn=max_calls)


def test_direct_final_answer_no_tools():
    def model(msgs, turn):
        return '{"answer":"42","citations":[]}'

    res = run_episode(model, "what?", "q1", _executor(), CFG, seed=1)
    assert res.protocol_ok and res.final_answer["answer"] == "42"
    assert res.state.termination_reason == "natural_final"
    assert res.state.assistant_turns == 1
    assert res.state.atomic_calls == 0


def test_search_then_read_then_final():
    seq = [
        render_tool_call_qwen3_coder("search", {"query": "x", "top_k": 5}),
        render_tool_call_qwen3_coder("read", {"doc_id": "d_x", "start_sid": 0, "start_offset": 0, "expand": False}),
        '{"answer":"hello","citations":[{"doc_id":"d_x","sentence_ids":[0]}]}',
    ]

    def model(msgs, turn):
        return seq[min(turn, 2)]

    res = run_episode(model, "q", "q2", _executor(), CFG, seed=1)
    assert res.protocol_ok and res.visible_ok
    assert res.state.atomic_calls == 2
    assert res.state.visibility.is_sentence_fully_visible("d_x", 0)
    assert res.final_answer["citations"][0]["doc_id"] == "d_x"


def test_tool_call_ids_unique_across_episode():
    """回归（2026-10-29）：call_id 必须 episode 内单调唯一。

    历史缺陷：parse 每回合 call_index 从 0 起，call_id=call_{index} 跨回合重复
    （call_0/call_1 循环），以 tool_call_id 为键的配对后写覆盖先写。
    """
    seq = [
        render_tool_call_qwen3_coder("search", {"query": "x", "top_k": 5}),
        render_tool_call_qwen3_coder("read", {"doc_id": "d_x", "start_sid": 0, "start_offset": 0, "expand": False}),
        render_tool_call_qwen3_coder("search", {"query": "y", "top_k": 5}),
        render_tool_call_qwen3_coder("read", {"doc_id": "d_y", "start_sid": 0, "start_offset": 0, "expand": False}),
        '{"answer":"hello","citations":[]}',
    ]

    def model(msgs, turn):
        return seq[min(turn, 4)]

    res = run_episode(model, "q", "q-callid", _executor(), CFG, seed=1)
    assert res.protocol_ok
    call_ids = [tc.call_id for m in res.messages for tc in (m.tool_calls or [])]
    assert len(call_ids) == 4
    assert len(set(call_ids)) == 4, f"tool_call_id 跨回合重复: {call_ids}"
    tool_ids = [m.tool_call_id for m in res.messages if m.role == "tool"]
    assert set(tool_ids) == set(call_ids)


def test_multi_call_in_A_protocol_error_not_silent_truncate():
    calls_text = (render_tool_call_qwen3_coder("search", {"query": "a", "top_k": 5})
                  + render_tool_call_qwen3_coder("search", {"query": "b", "top_k": 5}))
    seq = [calls_text, '{"answer":"ok","citations":[]}']

    def model(msgs, turn):
        return seq[min(turn, 1)]

    res = run_episode(model, "q", "q3", _executor(), CFG, seed=1)
    assert res.state.atomic_calls == 0                # 整批不执行
    assert res.state.attempted_calls == 2             # 两次尝试计 attempted
    assert res.state.tool_batches == 0
    # 可恢复反馈回到模型（tool 消息存在）
    assert any(m.role == "tool" for m in res.messages)
    assert res.protocol_ok


def test_illegal_zero_call_text_consumes_turn():
    seq = ["just chatting without tools", '{"answer":"x","citations":[]}']

    def model(msgs, turn):
        return seq[min(turn, 1)]

    res = run_episode(model, "q", "q4", _executor(), CFG, seed=1)
    assert res.state.assistant_turns == 2              # 非法文本消耗一个回合
    assert res.protocol_ok


def test_budget_exhaustion_forces_final_only():
    counter_calls = {"n": 0}

    def model(msgs, turn):
        counter_calls["n"] += 1
        if turn >= 12:
            return '{"answer":"forced","citations":[]}'
        return render_tool_call_qwen3_coder("search", {"query": f"q{turn}", "top_k": 5})

    res = run_episode(model, "q", "q5", _executor(), CFG, seed=1)
    assert res.state.assistant_turns <= 13
    assert res.state.atomic_calls <= 12
    # 12 次调用用尽后 final-only
    assert res.protocol_ok or res.state.budget_forced_final


def test_bad_doc_rejected_recoverable():
    seq = [render_tool_call_qwen3_coder("read", {"doc_id": "d_nope", "start_sid": 0, "start_offset": 0, "expand": False}),
           '{"answer":"y","citations":[]}']

    def model(msgs, turn):
        return seq[min(turn, 1)]

    res = run_episode(model, "q", "q6", _executor(), CFG, seed=1)
    assert res.state.atomic_calls == 0
    assert res.state.attempted_calls == 1
    assert res.protocol_ok


def test_B_two_calls_parallel():
    calls_text = (render_tool_call_qwen3_coder("search", {"query": "a", "top_k": 5})
                  + render_tool_call_qwen3_coder("search", {"query": "b", "top_k": 5}))
    seq = [calls_text, '{"answer":"z","citations":[]}']

    def model(msgs, turn):
        return seq[min(turn, 1)]

    cfg = {"agent": {"max_calls_per_turn": 2}, "budget": {}}
    res = run_episode(model, "q", "q7", _executor(mode="parallel", max_calls=2), cfg, seed=1,
                      experiment="B")
    assert res.state.atomic_calls == 2
    assert res.state.tool_batches == 1
    assert res.protocol_ok
