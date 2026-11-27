"""统一 OpenAI HTTP 边界（abcd16_v1 指南 §7.2）。

- `serialize_tool_calls_http()`：把内部 ToolCall/Message 列表序列化为 HTTP 合规
  形态——function.arguments 一律 JSON string；已是字符串先验证可解析为 JSON object，
  不重复 dumps 导致双重转义。
- 训练（agent/loop model_fn）与评测（eval_driver/runner）共用此边界，禁止下游
  各自猜形状（指南 §7.2"禁止下游反复猜形状"）。
- 保留 tools schema、call_id、tool message 与完整多轮上下文；服务端结构化
  tool_calls（qwen3_coder parser 开启时）渲染回 XML 文本由调用方决定。
"""
from __future__ import annotations

import json
from typing import Any


def _ensure_json_string(arguments: Any) -> str:
    """arguments → 合法 JSON object 字符串；已是 string 先验证，不重复 dumps。"""
    if isinstance(arguments, str):
        try:
            parsed = json.loads(arguments)
        except json.JSONDecodeError as e:
            raise ValueError(f"tool_call arguments string is not valid JSON: {e}") from e
        if not isinstance(parsed, dict):
            raise ValueError("tool_call arguments must decode to a JSON object")
        return arguments
    if isinstance(arguments, dict):
        return json.dumps(arguments, ensure_ascii=False)
    raise TypeError(f"tool_call arguments must be dict or JSON string, got {type(arguments).__name__}")


def serialize_tool_call_http(tc: dict[str, Any]) -> dict[str, Any]:
    """单条 tool_call → HTTP 形态。输入可为 ToolCall.to_openai() 输出。"""
    fn = tc.get("function") or {}
    return {
        "type": tc.get("type", "function"),
        "id": tc.get("id") or "",
        "function": {
            "name": fn.get("name", ""),
            "arguments": _ensure_json_string(fn.get("arguments", {})),
        },
    }


def serialize_message_http(msg: dict[str, Any]) -> dict[str, Any]:
    """单条 message → HTTP 形态（assistant.tool_calls 的 arguments 字符串化）。"""
    out = dict(msg)
    if out.get("role") == "assistant" and out.get("tool_calls"):
        out["tool_calls"] = [serialize_tool_call_http(tc) for tc in out["tool_calls"]]
    return out


def serialize_messages_http(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """多轮 messages → HTTP 形态。三轮历史（search→read→final，含双调用与
    JSON arguments 历史）全量合规——指南 §19"HTTP 三轮"检查的实现载体。"""
    return [serialize_message_http(m) for m in messages]
