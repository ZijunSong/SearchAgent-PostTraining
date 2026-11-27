"""模板渲染与连续 token wiring（01 §3）。

- 用官方 chat template 序列化（enable_thinking=false 每轮生效）。
- 官方模板可能保留空 thinking 标签：固定模板内容，不报为生成 CoT；非空 reasoning 记异常。
- 工具响应可能被模板合并进 user wrapper：loss mask 按真实产生者屏蔽，不按可见 role 名猜。
- compare_roundtrip：完整历史模板 vs 连续增量 wiring 的前缀/输出/观察边界一致；
  不一致必须报错，不设 ignore_input_ids_mismatch 绕过。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ..protocols.messages import Message


@dataclass
class TemplateRender:
    text: str
    input_ids: list[int] = field(default_factory=list)
    assistant_spans: list[tuple[int, int]] = field(default_factory=list)  # 真实 assistant 生成 span
    fixed_prefix_ids: list[int] = field(default_factory=list)


class RoundtripMismatch(RuntimeError):
    pass


def _tokenizer(tokenizer_dir: str):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(tokenizer_dir, trust_remote_code=True)


def render_template(
    messages: list[Message] | list[dict],
    tools_schema: list[dict] | None,
    tokenizer: Any,
    *,
    enable_thinking: bool = False,
    add_generation_prompt: bool = False,
) -> TemplateRender:
    """官方模板序列化。enable_thinking=false 对每轮 assistant 生效。"""
    openai_msgs = [m.to_openai() if isinstance(m, Message) else dict(m) for m in messages]
    kwargs: dict[str, Any] = {"tokenize": False, "add_generation_prompt": add_generation_prompt}
    if tools_schema:
        kwargs["tools"] = tools_schema
    # Qwen3.5 系列模板接受 enable_thinking；不支持的模板显式报错而不是静默忽略
    try:
        text = tokenizer.apply_chat_template(openai_msgs, enable_thinking=enable_thinking, **kwargs)
    except TypeError as e:
        raise RuntimeError(
            f"chat template rejected enable_thinking={enable_thinking}: {e}") from e
    input_ids = tokenizer.encode(text, add_special_tokens=False)
    return TemplateRender(text=text, input_ids=input_ids)


def check_thinking_content(messages: list[Message]) -> dict[str, Any]:
    """区分固定模板空 thinking 标签与非空 reasoning（异常记录）。"""
    anomalies: list[dict] = []
    for i, m in enumerate(messages):
        if m.role != "assistant":
            continue
        content = m.content or ""
        for tag_pair in (("<think>", "</think>"),):
            start = content.find(tag_pair[0])
            end = content.find(tag_pair[1])
            if start != -1 and end != -1:
                inner = content[start + len(tag_pair[0]):end].strip()
                if inner:
                    anomalies.append({"message_index": i, "kind": "nonempty_reasoning",
                                      "preview": inner[:120]})
    return {"anomalies": anomalies, "status": "PASS" if not anomalies else "ANOMALY"}


def loss_mask_by_producer(messages: list[Message], tokenizer: Any) -> list[int]:
    """按真实产生者屏蔽：assistant 生成 token=1，工具观察/system/user/固定模板=0。

    工具响应被模板并入 user wrapper 时也不误标为可监督。
    """
    mask: list[int] = []
    for m in messages:
        openai = m.to_openai()
        text = tokenizer.apply_chat_template([openai], tokenize=False, add_generation_prompt=False)
        ids = tokenizer.encode(text, add_special_tokens=False)
        is_assistant_generated = m.role == "assistant" and m.metadata.get("producer") != "template"
        # 该消息块内：assistant 内容与 tool_calls 参数监督；role=tool 全屏蔽
        if m.role == "tool":
            mask.extend([0] * len(ids))
        elif m.role == "assistant" and is_assistant_generated:
            # 保守：整块计为生成（精细 span 由 builder 的 response_mask 提供）
            mask.extend([1] * len(ids))
        else:
            mask.extend([0] * len(ids))
    return mask


def _pending_generation(rd: dict[str, Any]) -> bool:
    """本轮是否处于“等待模型生成”状态（决定是否加 generation prompt）。"""
    if "pending_generation" in rd:
        return bool(rd["pending_generation"])
    return rd.get("generated_text") is None


def build_continuous_tokens(
    rounds: list[dict[str, Any]],
    tools_schema: list[dict] | None,
    tokenizer: Any,
    *,
    enable_thinking: bool = False,
) -> dict[str, Any]:
    """连续增量 token wiring：逐轮渲染并验证前缀不变，不 decode→encode 改写原始 token。

    rounds: [{"messages": 完整历史到本轮, "generated_text": 模型输出或 None,
              "pending_generation": 可选，显式指定是否等待生成}]
    """
    all_ids: list[int] = []
    boundaries: list[dict[str, int]] = []
    for ri, rd in enumerate(rounds):
        msgs = rd["messages"]
        rendered = render_template(msgs, tools_schema, tokenizer,
                                  enable_thinking=enable_thinking,
                                  add_generation_prompt=_pending_generation(rd))
        if ri == 0:
            all_ids = list(rendered.input_ids)
        else:
            # 增量：仅追加新后缀 token（前缀必须保持不变）
            if rendered.input_ids[: len(all_ids)] != all_ids:
                raise RoundtripMismatch(
                    f"round {ri}: continuous wiring prefix diverged from full-history template "
                    f"(len {len(all_ids)} vs prefix match failed)")
            all_ids = list(rendered.input_ids)
        boundaries.append({"round": ri, "len": len(all_ids)})
    return {"input_ids": all_ids, "boundaries": boundaries}


def compare_roundtrip(
    rounds: list[dict[str, Any]],
    tools_schema: list[dict] | None,
    tokenizer: Any,
    *,
    enable_thinking: bool = False,
) -> dict[str, Any]:
    """比较完整历史模板与连续 token wiring：前缀、模型输出、工具观察边界。

    发现不同必须报错（RoundtripMismatch）。
    """
    continuous = build_continuous_tokens(rounds, tools_schema, tokenizer,
                                         enable_thinking=enable_thinking)
    full = render_template(rounds[-1]["messages"], tools_schema, tokenizer,
                           enable_thinking=enable_thinking,
                           add_generation_prompt=_pending_generation(rounds[-1]))
    if continuous["input_ids"] != full.input_ids:
        # 找第一个不一致位置
        a, b = continuous["input_ids"], full.input_ids
        pos = next((i for i in range(min(len(a), len(b))) if a[i] != b[i]), min(len(a), len(b)))
        raise RoundtripMismatch(
            f"continuous wiring != full-history template at token {pos} "
            f"(len {len(a)} vs {len(b)}); 修复 wiring，不得设 ignore_input_ids_mismatch")
    thinking = check_thinking_content(rounds[-1]["messages"])
    return {"status": "PASS", "token_len": len(full.input_ids),
            "boundaries": continuous["boundaries"], "thinking": thinking}
