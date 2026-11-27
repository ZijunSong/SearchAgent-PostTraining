"""协议层：消息、工具 schema、最终答案、可见性。四组 A/B/C/D 共用一套实现。"""
from .messages import (
    Conversation,
    Message,
    ToolCall,
    make_assistant_message,
    make_tool_result,
    parse_tool_calls_qwen3_coder,
    render_tool_call_qwen3_coder,
    split_assistant_response,
    strip_tool_blocks,
)
from .tools import (
    ALLOWED_TOOLS,
    FIXED_TOP_K,
    READ_TOOL,
    SEARCH_TOOL,
    TOOL_SCHEMAS,
    ToolError,
    ToolValidation,
    coerce_arguments,
    serialize_error,
    system_prompt_for,
    validate_tool_call,
)
from .final_answer import (
    Citation,
    FinalAnswer,
    FinalParseResult,
    check_citation_visibility,
    parse_and_check,
    parse_final_answer,
)
from .visibility import EpisodeState, VisibilityState, covers_full, merge_intervals

__all__ = [
    "Conversation", "Message", "ToolCall", "make_assistant_message", "make_tool_result",
    "parse_tool_calls_qwen3_coder", "render_tool_call_qwen3_coder", "split_assistant_response",
    "strip_tool_blocks",
    "ALLOWED_TOOLS", "FIXED_TOP_K", "READ_TOOL", "SEARCH_TOOL", "TOOL_SCHEMAS",
    "ToolError", "ToolValidation", "coerce_arguments", "serialize_error",
    "system_prompt_for", "validate_tool_call",
    "Citation", "FinalAnswer", "FinalParseResult", "check_citation_visibility",
    "parse_and_check", "parse_final_answer",
    "EpisodeState", "VisibilityState", "covers_full", "merge_intervals",
]
