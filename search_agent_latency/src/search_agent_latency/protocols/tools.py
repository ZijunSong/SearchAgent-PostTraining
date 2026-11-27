"""统一工具 schema 与运行时校验（00 §6.1）。四组从 A 起暴露同一 schema。

search(query: string, top_k: integer = 5)  —— top_k 固定 5，运行时校验必须为 5
read(doc_id: string, start_sid: integer = 0, start_offset: integer = 0, expand: boolean = false)
  —— 只能读取本 episode 已通过 search 发现的 doc_id；expand 从 A 起即支持。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

SEARCH_TOOL = "search"
READ_TOOL = "read"
ALLOWED_TOOLS = (SEARCH_TOOL, READ_TOOL)
FIXED_TOP_K = 5

# OpenAI 风格 function schema（交官方 chat template 序列化；参数对象由模型生成）
TOOL_SCHEMAS: list[dict] = [
    {
        "type": "function",
        "function": {
            "name": SEARCH_TOOL,
            "description": "Search the fixed global corpus. Returns ranked documents with title, doc_id and a short preview.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "search query"},
                    "top_k": {"type": "integer", "description": "number of results; must be 5", "default": FIXED_TOP_K},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": READ_TOOL,
            "description": "Read a discovered document from a sentence cursor. expand=true returns the standard full-text window.",
            "parameters": {
                "type": "object",
                "properties": {
                    "doc_id": {"type": "string", "description": "document id discovered via search"},
                    "start_sid": {"type": "integer", "description": "start sentence id", "default": 0},
                    "start_offset": {"type": "integer", "description": "unicode code-point offset inside the sentence", "default": 0},
                    "expand": {"type": "boolean", "description": "return the standard original-text window", "default": False},
                },
                "required": ["doc_id"],
            },
        },
    },
]

# 统一 system 指令（仅工具批次上限相关的简短差异允许在 experiments 配置覆盖）
# 末句为 00 §6 最终 JSON 协议的最小表述：冻结教师实测（2026-10-30，51/51 轨迹）只输出
# {"answer"} 不带 citations -> support P/R 恒 0 -> 合格 0/8192。协议必须在 prompt 里可发现，
# 且四组共享同一 base（可比性不变，组间仍只差批次数行）。
SYSTEM_PROMPT_BASE = ("使用检索证据回答；允许正常结束；遵循统一输出协议："
                      "最终回答为 JSON {\"answer\": \"短答案\", \"citations\": "
                      "[{\"doc_id\": \"d_...\", \"sentence_ids\": [0, 2]}]}，"
                      "引用的句子必须来自已观察到的原文。")
SYSTEM_PROMPT_CALLS_PER_TURN = {
    1: "每个 assistant 回合最多调用 1 个工具。",
    2: "每个 assistant 回合最多调用 2 个工具，且参数必须在本轮之前已知。",
}


def system_prompt_for(max_calls_per_turn: int, extra: str | None = None) -> str:
    if max_calls_per_turn not in SYSTEM_PROMPT_CALLS_PER_TURN:
        raise ValueError(f"unsupported max_calls_per_turn={max_calls_per_turn}")
    parts = [SYSTEM_PROMPT_BASE, SYSTEM_PROMPT_CALLS_PER_TURN[max_calls_per_turn]]
    if extra:
        parts.append(extra)
    return "\n".join(parts)


@dataclass
class ToolError:
    """结构化、可恢复的工具错误反馈（模型可见；计入原子调用预算）。"""

    code: str
    message: str

    def to_payload(self) -> dict:
        return {"error": {"code": self.code, "message": self.message}}


@dataclass
class ToolValidation:
    ok: bool
    error: ToolError | None = None
    arguments: dict[str, Any] = field(default_factory=dict)


def coerce_arguments(name: str, raw: dict[str, Any]) -> dict[str, Any]:
    """把模型给出的参数（多为字符串）转为 schema 类型；非法类型抛 ValueError。"""
    if name not in ALLOWED_TOOLS:
        raise ValueError(f"unknown tool: {name!r}")
    if name == SEARCH_TOOL:
        query = raw.get("query")
        if query is None or not str(query).strip():
            raise ValueError("search.query must be a non-empty string")
        out: dict[str, Any] = {"query": str(query)}
        top_k = raw.get("top_k", FIXED_TOP_K)
        out["top_k"] = _to_int("search.top_k", top_k)
        return out
    # read
    doc_id = raw.get("doc_id")
    if doc_id is None or not str(doc_id).strip():
        raise ValueError("read.doc_id must be a non-empty string")
    out = {"doc_id": str(doc_id)}
    out["start_sid"] = _to_int("read.start_sid", raw.get("start_sid", 0))
    out["start_offset"] = _to_int("read.start_offset", raw.get("start_offset", 0))
    out["expand"] = _to_bool("read.expand", raw.get("expand", False))
    return out


def _to_int(field_name: str, v: Any) -> int:
    if isinstance(v, bool):
        raise ValueError(f"{field_name} must be integer, got bool")
    if isinstance(v, int):
        return v
    if isinstance(v, float) and v.is_integer():
        return int(v)
    if isinstance(v, str):
        s = v.strip()
        try:
            return int(s)
        except ValueError as e:
            raise ValueError(f"{field_name} must be integer, got {v!r}") from e
    raise ValueError(f"{field_name} must be integer, got {v!r}")


def _to_bool(field_name: str, v: Any) -> bool:
    if isinstance(v, bool):
        return v
    if isinstance(v, str):
        s = v.strip().lower()
        if s in ("true", "1", "yes"):
            return True
        if s in ("false", "0", "no"):
            return False
    raise ValueError(f"{field_name} must be boolean, got {v!r}")


def validate_tool_call(
    name: str,
    arguments: dict[str, Any],
    *,
    discovered_docs: set[str],
    remaining_atomic_calls: int,
) -> ToolValidation:
    """运行时校验：top_k 必须为 5；read 只能读已发现 doc_id；预算充足。"""
    if remaining_atomic_calls <= 0:
        return ToolValidation(False, ToolError("budget_exhausted", "no atomic tool calls remaining"))
    try:
        args = coerce_arguments(name, arguments)
    except ValueError as e:
        return ToolValidation(False, ToolError("invalid_arguments", str(e)))
    if name == SEARCH_TOOL:
        if args["top_k"] != FIXED_TOP_K:
            return ToolValidation(False, ToolError(
                "invalid_arguments", f"search.top_k must be {FIXED_TOP_K}, got {args['top_k']}"))
        return ToolValidation(True, arguments=args)
    # read
    if args["doc_id"] not in discovered_docs:
        return ToolValidation(False, ToolError(
            "unknown_doc_id",
            f"doc_id {args['doc_id']!r} has not been discovered via search in this episode"))
    if args["start_sid"] < 0 or args["start_offset"] < 0:
        return ToolValidation(False, ToolError("invalid_arguments", "start_sid/start_offset must be >= 0"))
    return ToolValidation(True, arguments=args)


def serialize_error(err: ToolError) -> str:
    import json

    return json.dumps(err.to_payload(), ensure_ascii=False)
