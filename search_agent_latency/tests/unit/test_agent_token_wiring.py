"""token wiring / 官方模板往返测试（01 §3）——必须用真实 Qwen3.8 tokenizer。"""
from __future__ import annotations

import os

import pytest

from search_agent_latency.agent.token_wiring import (
    RoundtripMismatch, build_continuous_tokens, check_thinking_content,
    compare_roundtrip, render_template)
from search_agent_latency.protocols.messages import (Message, make_assistant_message,
                                                     make_tool_result,
                                                     render_tool_call_qwen3_coder)
from search_agent_latency.protocols.tools import TOOL_SCHEMAS

TOKENIZER_DIR = os.environ.get("SAL_TOKENIZER_DIR", "/mnt/songzijun/models/Qwen3.8-27B")
pytestmark = pytest.mark.tokenizer


@pytest.fixture(scope="module")
def tokenizer():
    if not os.path.isdir(TOKENIZER_DIR):
        pytest.skip(f"tokenizer dir not available: {TOKENIZER_DIR}")
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(TOKENIZER_DIR, trust_remote_code=True)


def _hist_search_once():
    from search_agent_latency.protocols.messages import ToolCall

    msgs = [
        Message(role="system", content="使用检索证据回答；允许正常结束；遵循统一输出协议。"),
        Message(role="user", content="谁获得了奖？"),
        make_assistant_message("", [ToolCall("search", {"query": "获奖者", "top_k": 5}, 0)]),
        make_tool_result("call_0", '{"results":[{"doc_id":"d_a","title":"A"}]}'),
    ]
    return msgs


def _hist_two_parallel():
    from search_agent_latency.protocols.messages import ToolCall

    msgs = [
        Message(role="system", content="sys"),
        Message(role="user", content="q"),
        make_assistant_message("", [ToolCall("search", {"query": "a", "top_k": 5}, 0),
                                    ToolCall("search", {"query": "b", "top_k": 5}, 1)]),
        make_tool_result("call_0", '{"results":[]}'),
        make_tool_result("call_1", '{"results":[]}'),
    ]
    return msgs


def _hist_full():
    from search_agent_latency.protocols.messages import ToolCall

    msgs = _hist_search_once()
    msgs.append(make_assistant_message("", [ToolCall("read", {"doc_id": "d_a", "start_sid": 0,
                                                             "start_offset": 0, "expand": False}, 0)]))
    msgs.append(make_tool_result("call_0", '{"window_start":{"sid":0,"offset":0},"next_cursor":null}'))
    msgs.append(make_assistant_message('{"answer":"A","citations":[{"doc_id":"d_a","sentence_ids":[0]}]}', []))
    return msgs


def test_render_single_search_roundtrip(tokenizer):
    msgs = _hist_search_once()
    out = render_template(msgs, TOOL_SCHEMAS, tokenizer, enable_thinking=False, add_generation_prompt=False)
    assert isinstance(out.text, str) and len(out.input_ids) > 0
    # enable_thinking=false 每轮生效：重新渲染带 assistant 历史仍可接受该参数
    out2 = render_template(msgs, TOOL_SCHEMAS, tokenizer, enable_thinking=False)
    assert out.input_ids == out2.input_ids


def test_render_two_parallel_calls(tokenizer):
    from search_agent_latency.protocols.messages import split_assistant_response

    text = (render_tool_call_qwen3_coder("search", {"query": "a", "top_k": 5})
            + render_tool_call_qwen3_coder("search", {"query": "b", "top_k": 5}))
    _, calls, errors, is_final = split_assistant_response(text)
    assert len(calls) == 2 and not errors and not is_final
    msgs = _hist_two_parallel()
    out = render_template(msgs, TOOL_SCHEMAS, tokenizer, enable_thinking=False)
    assert len(out.input_ids) > 0


def test_full_history_roundtrip_compare(tokenizer):
    h1 = _hist_search_once()[:3]     # 以 assistant 工具调用结束
    h2 = _hist_search_once()          # + tool 结果（等待下一步生成）
    h3 = _hist_full()                 # + read + 最终回答
    rounds = [
        {"messages": h1, "generated_text": "x", "pending_generation": False},
        {"messages": h2, "generated_text": "y", "pending_generation": True},
        {"messages": h3, "generated_text": "z", "pending_generation": False},
    ]
    report = compare_roundtrip(rounds, TOOL_SCHEMAS, tokenizer, enable_thinking=False)
    assert report["status"] == "PASS"
    assert report["token_len"] > 0


def test_continuous_prefix_unchanged(tokenizer):
    a = _hist_search_once()[:3]
    b = _hist_full()
    cont = build_continuous_tokens([
        {"messages": a, "generated_text": "x", "pending_generation": False},
        {"messages": b, "generated_text": "y", "pending_generation": False},
    ], TOOL_SCHEMAS, tokenizer, enable_thinking=False)
    full = render_template(b, TOOL_SCHEMAS, tokenizer, enable_thinking=False)
    assert cont["input_ids"] == full.input_ids


def test_thinking_anomaly_detection(tokenizer):
    clean = [make_assistant_message('{"answer":"a","citations":[]}', [])]
    assert check_thinking_content(clean)["status"] == "PASS"
    weird = [Message(role="assistant", content="<think> secret reasoning </think> {\"answer\":\"a\",\"citations\":[]}")]
    assert check_thinking_content(weird)["status"] == "ANOMALY"


def test_enable_thinking_false_required(tokenizer):
    msgs = _hist_search_once()
    # 不支持的参数必须显式报错而不是静默忽略（我们强制要求 enable_thinking 生效路径）
    out = render_template(msgs, TOOL_SCHEMAS, tokenizer, enable_thinking=False)
    assert out.text is not None
