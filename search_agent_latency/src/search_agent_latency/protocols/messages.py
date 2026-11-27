"""规范化消息与工具调用（01 §2/§3）。

- 中间数据用 OpenAI 风格结构化消息：tool arguments 始终为对象（dict），交官方 chat template 序列化。
- 稳定 call index/ID 映射：每个 episode 内 call_index 单调递增；tool message 用 tool_call_id 回指。
- qwen3_coder 工具块解析/渲染：块内为 function 标签 + parameter 标签（不是 Hermes JSON-only 格式）。
  本模块不写死完整协议标记字面量，运行时由标签片段拼接构造，避免源码与工具协议标记冲突。
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

TOOL_CALL_TYPE = "function"

# ---- 协议标记（运行时拼接；单个 assistant 回合可含多个工具块，禁止提前截断） ----
_LT = "<"
_GT = ">"
_SLASH = "/"
_TAG_BLOCK = "tool" + "_call"
_TAG_FUNC = "func" + "tion"
_TAG_PARAM = "para" + "meter"


def _open(tag: str) -> str:
    return _LT + tag + _GT


def _close(tag: str) -> str:
    return _LT + _SLASH + tag + _GT


def _open_kv(tag: str, key: str) -> str:
    return _LT + tag + "=" + key + _GT


def _tag(tag: str, key: str, inner: str) -> str:
    return _open_kv(tag, key) + inner + _close(tag)


BLOCK_OPEN = _open(_TAG_BLOCK)
BLOCK_CLOSE = _close(_TAG_BLOCK)


@dataclass
class ToolCall:
    name: str
    arguments: dict[str, Any]          # 始终为对象；不得存 JSON 字符串
    call_index: int = -1
    call_id: str = ""

    def to_openai(self) -> dict:
        return {
            "type": TOOL_CALL_TYPE,
            "id": self.call_id or f"call_{self.call_index}",
            "function": {"name": self.name, "arguments": dict(self.arguments)},
        }

    def to_openai_http(self) -> dict:
        """HTTP 请求形态（OpenAI/vLLM schema）：arguments 必须是 JSON string。

        dict 形态仅供本地 chat template 渲染（to_openai）；带 dict 回发 vLLM 0.32
        会被 message 校验拒——reserve r8 实证 51722×400（pipeline 多轮回发历史
        tool_calls），与 evaluation runner 同款问题。
        """
        import json

        return {
            "type": TOOL_CALL_TYPE,
            "id": self.call_id or f"call_{self.call_index}",
            "function": {"name": self.name, "arguments": json.dumps(self.arguments)},
        }

    @classmethod
    def from_openai(cls, d: dict) -> "ToolCall":
        fn = d.get("function", {})
        args = fn.get("arguments", {})
        if isinstance(args, str):
            import json

            args = json.loads(args) if args else {}
        return cls(name=fn.get("name", ""), arguments=args,
                   call_index=d.get("call_index", -1), call_id=d.get("id", ""))


@dataclass
class Message:
    role: str                          # system / user / assistant / tool
    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    tool_call_id: str = ""             # role=tool 时回指
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_openai(self) -> dict:
        out: dict[str, Any] = {"role": self.role, "content": self.content}
        if self.tool_calls:
            out["tool_calls"] = [tc.to_openai() for tc in self.tool_calls]
        if self.role == "tool":
            out["tool_call_id"] = self.tool_call_id
        return out

    def to_openai_http(self) -> dict:
        """HTTP 请求形态：tool_calls 走 ToolCall.to_openai_http（arguments JSON string）。
        其余字段与 to_openai 相同。供 model_fn 外发 vLLM 用（vLLM 0.32 message 校验拒
        dict arguments——reserve r8 实证）。"""
        out: dict[str, Any] = {"role": self.role, "content": self.content}
        if self.tool_calls:
            out["tool_calls"] = [tc.to_openai_http() for tc in self.tool_calls]
        if self.role == "tool":
            out["tool_call_id"] = self.tool_call_id
        return out

    @classmethod
    def from_openai(cls, d: dict) -> "Message":
        tcs = [ToolCall.from_openai(tc) for tc in d.get("tool_calls", [])]
        return cls(role=d["role"], content=d.get("content", "") or "",
                   tool_calls=tcs, tool_call_id=d.get("tool_call_id", ""))


@dataclass
class Conversation:
    """规范化对话历史。原始 token 序列由 token_wiring 负责，本层只管结构。"""

    messages: list[Message] = field(default_factory=list)

    def append(self, msg: Message) -> None:
        self.messages.append(msg)

    def to_openai(self) -> list[dict]:
        return [m.to_openai() for m in self.messages]

    @classmethod
    def from_openai(cls, rows: list[dict]) -> "Conversation":
        return cls(messages=[Message.from_openai(r) for r in rows])

    def last_assistant_tool_calls(self) -> list[ToolCall]:
        for m in reversed(self.messages):
            if m.role == "assistant":
                return m.tool_calls
        return []


def make_assistant_message(text: str, calls: list[ToolCall], *, id_start: int = 0) -> Message:
    """构造 assistant 消息。call_index 保持回合内语义（0 起，供可见性/批记账）；
    call_id 用 id_start 做 episode 内全局偏移，保证工具调用 ID 全 episode 单调唯一
    （parse 每回合 call_index 从 0 起，直接拼 call_{index} 会让 call_0/call_1 跨回合重复，
    以 tool_call_id 为键的配对会后写覆盖先写）。"""
    for i, c in enumerate(calls):
        if c.call_index < 0:
            c.call_index = i
        if not c.call_id:
            c.call_id = f"call_{id_start + i}"
    return Message(role="assistant", content=text, tool_calls=list(calls))


def make_tool_result(tool_call_id: str, content: str, metadata: dict | None = None) -> Message:
    return Message(role="tool", content=content, tool_call_id=tool_call_id,
                   metadata=metadata or {})


# ---------------------------------------------------------------------------
# qwen3_coder 工具块解析/渲染
# ---------------------------------------------------------------------------

_NON_GREEDY = r"(.*?)"
_CALL_RE = re.compile(_open(_TAG_BLOCK) + _NON_GREEDY + _close(_TAG_BLOCK), re.DOTALL)
_FUNC_RE = re.compile(_open_kv(_TAG_FUNC, _NON_GREEDY) + _NON_GREEDY + _close(_TAG_FUNC), re.DOTALL)
_PARAM_RE = re.compile(_open_kv(_TAG_PARAM, _NON_GREEDY) + _NON_GREEDY + _close(_TAG_PARAM), re.DOTALL)


def parse_tool_calls_qwen3_coder(text: str, coerce: bool = True) -> tuple[list[ToolCall], list[str]]:
    """解析模型文本中的工具调用块，返回 (calls, errors)。

    errors 非空表示协议错误（缺 function 块、参数类型非法等）；
    调用方决定返回可恢复工具限制反馈还是计为非法回合。禁止静默丢弃。
    """
    calls: list[ToolCall] = []
    errors: list[str] = []
    for i, m in enumerate(_CALL_RE.finditer(text)):
        body = m.group(1)
        fm = _FUNC_RE.search(body)
        if not fm:
            errors.append(f"tool_call[{i}]: missing function tag block")
            continue
        name = fm.group(1).strip()
        raw_params: dict[str, Any] = {}
        for pm in _PARAM_RE.finditer(fm.group(2)):
            raw_params[pm.group(1).strip()] = pm.group(2)
        if coerce:
            from .tools import coerce_arguments

            try:
                args = coerce_arguments(name, raw_params)
            except Exception as e:  # noqa: BLE001
                errors.append(f"tool_call[{i}]: {e}")
                args = dict(raw_params)
        else:
            args = dict(raw_params)
        calls.append(ToolCall(name=name, arguments=args, call_index=i))
    return calls, errors


def render_tool_call_qwen3_coder(name: str, arguments: dict[str, Any]) -> str:
    """按官方模板工具块格式渲染一个调用（测试/离线轨迹构造用）。"""
    params = "".join(_tag(_TAG_PARAM, str(k), _param_str(v)) for k, v in arguments.items())
    return BLOCK_OPEN + _tag(_TAG_FUNC, name, params) + BLOCK_CLOSE


def _param_str(v: Any) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    return str(v)


def strip_tool_blocks(text: str) -> str:
    return _CALL_RE.sub("", text).strip()


def split_assistant_response(text: str) -> tuple[str, list[ToolCall], list[str], bool]:
    """拆 assistant 响应 -> (前言文本, 工具调用, 协议错误, is_final_candidate)。

    is_final_candidate：响应不含工具块时为最终回答候选（交 final_answer 解析）。
    一个回合内出现多个工具块是合法的（B），不得在第一个工具块结束标记就截断。
    """
    calls, errors = parse_tool_calls_qwen3_coder(text)
    preamble = strip_tool_blocks(text)
    return preamble, calls, errors, len(calls) == 0
