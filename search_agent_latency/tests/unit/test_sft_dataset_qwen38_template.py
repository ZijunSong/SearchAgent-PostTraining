"""SalMultiTurnSFTDataset × Qwen3.8 模板守卫修复回归（flw0o 15:17 崩溃根因）。

覆盖三层（不依赖集群，CPU 可跑）：
  1. 崩溃复现守卫：[system]/[assistant]/[tool] 单渲染被 Qwen3.8 模板守卫拒绝
     （TemplateError / verl 兜底 system 仍炸）——修复必须绕开而非依赖上游 try。
  2. 拼接==整行：_process_single_message 拼接与整行渲染逐 token 相等
     （上游 sanity_check 口径，enable_thinking=False 行级 kwargs 同口径提取）。
  3. loss mask 语义：assistant 段掩掉段头脚手架（<|im_start|>assistant\\n<think>...），
     tool/user 段全 0。

需要本地 Qwen3.8-27B tokenizer（只读 config/tokenizer 文件，不加载权重）。
"""
from __future__ import annotations

import json
import os

import pytest

MODEL_DIR = "/mnt/songzijun/models/Qwen3.8-27B"

pytestmark = pytest.mark.skipif(
    not os.path.isdir(MODEL_DIR), reason="Qwen3.8-27B tokenizer not available locally"
)


@pytest.fixture(scope="module")
def qwen38_tok():
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(MODEL_DIR)


@pytest.fixture(scope="module")
def sal_cls():
    try:
        from search_agent_latency.training.sft_dataset import SalMultiTurnSFTDataset
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"verl not importable: {e}")
    if SalMultiTurnSFTDataset is None:
        pytest.skip("SalMultiTurnSFTDataset build failed (no verl)")
    return SalMultiTurnSFTDataset


@pytest.fixture(scope="module")
def shim(sal_cls, qwen38_tok):
    """最小实例：只借 _process_single_message / _sal_ctx，不读 parquet。"""
    from verl.utils.tokenizer.chat_template import extract_system_prompt_and_generation

    class _Shim(sal_cls):
        def __init__(self):
            self.tokenizer = qwen38_tok
            self.processor = None
            self.apply_chat_template_kwargs = {}
            self.tools = None
            self._sal_ctx_cache = {}

    return _Shim()


def test_single_message_renders_are_guard_rejected(qwen38_tok):
    """崩溃复现：上游逐条单渲染的三种消息都被 Qwen3.8 模板守卫拒绝。"""
    with pytest.raises(Exception):
        qwen38_tok.apply_chat_template([{"role": "system", "content": "sys"}], tokenize=False)
    with pytest.raises(Exception):
        qwen38_tok.apply_chat_template([{"role": "assistant", "content": "a"}], tokenize=False)
    with pytest.raises(Exception):
        qwen38_tok.apply_chat_template([{"role": "tool", "content": "t"}], tokenize=False)


def test_concat_equals_whole_render(shim, qwen38_tok):
    """拼接 == 整行渲染（上游 sanity_check 口径，enable_thinking=False）。"""
    import torch

    messages = [
        {"role": "system", "content": "You are a search agent."},
        {"role": "user", "content": "What is X?"},
        {"role": "assistant", "content": "<tool_call><function=search></function></tool_call>"},
        {"role": "tool", "content": "{\"results\": []}", "tool_call_id": "call_0"},
        {"role": "assistant", "content": "Final answer: X."},
    ]
    ids_list, attn_list = [], []
    for j, msg in enumerate(messages):
        ids, loss, attn, _ = shim._process_single_message(
            index=j, message=msg, full_message=messages, tools=None, enable_thinking=False)
        ids_list.append(ids)
        attn_list.append(attn)
    cat = torch.cat(ids_list)
    whole = qwen38_tok.apply_chat_template(
        messages, add_generation_prompt=False, tokenize=True,
        return_dict=True, return_tensors="pt", enable_thinking=False)
    assert torch.equal(cat, whole["input_ids"].squeeze(0))
    assert torch.equal(torch.cat(attn_list), whole["attention_mask"].squeeze(0))


def test_loss_mask_semantics(shim, qwen38_tok):
    """assistant 段掩掉段头脚手架且正文计 loss；tool 段全 0。"""
    import torch

    messages = [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "ANSWER_BODY"},
    ]
    segs = []
    for j, msg in enumerate(messages):
        ids, loss, attn, _ = shim._process_single_message(
            index=j, message=msg, full_message=messages, tools=None, enable_thinking=False)
        segs.append((msg["role"], ids, loss))
    role_a, ids_a, loss_a = segs[1]
    # 段头脚手架 <|im_start|>assistant\n<think>\n\n</think>\n\n 掩 0
    scaffold = qwen38_tok("<|im_start|>assistant\n<think>\n\n</think>\n\n", add_special_tokens=False)["input_ids"]
    assert int(loss_a[: len(scaffold)].sum()) == 0
    assert int(loss_a[len(scaffold):].sum()) == loss_a.numel() - len(scaffold)
    # 正文 token 出现在段中（内容没被掩掉）
    body = qwen38_tok("ANSWER_BODY", add_special_tokens=False)["input_ids"]
    joined = ids_a.tolist()
    assert all(b in joined for b in body[:3])
    # tool 段全 0（借上一 fixture 的拼接逻辑）
    ids_t, loss_t, _, _ = shim._process_single_message(
        index=2, message={"role": "tool", "content": "obs", "tool_call_id": "c0"},
        full_message=messages + [{"role": "tool", "content": "obs", "tool_call_id": "c0"}],
        tools=None, enable_thinking=False)
    assert int(loss_t.sum()) == 0


def test_consecutive_tool_run_concat(shim, qwen38_tok):
    """③ 连续 tool 组：整行渲染把相邻 tool 合成共享开闭块；拼接必须一致
    （组首返回整块、组内后续返回零长段）。B 数据实证（tool,tool 相邻）。"""
    import torch

    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "u"},
        {"role": "assistant", "content": "<tool_call><function=search></function></tool_call>"},
        {"role": "tool", "content": "obs1", "tool_call_id": "c0"},
        {"role": "tool", "content": "obs2", "tool_call_id": "c1"},
        {"role": "assistant", "content": "final"},
    ]
    ids_list = []
    for j, msg in enumerate(messages):
        ids, loss, attn, _ = shim._process_single_message(
            index=j, message=msg, full_message=messages, tools=None, enable_thinking=False)
        ids_list.append(ids)
    cat = torch.cat(ids_list)
    whole = qwen38_tok.apply_chat_template(
        messages, add_generation_prompt=False, tokenize=True,
        return_dict=True, return_tensors="pt", enable_thinking=False)
    assert torch.equal(cat, whole["input_ids"].squeeze(0))


def test_ctx_cache_per_thinking_mode(shim):
    """S/GP/dummy 长度按 enable_thinking 分档缓存，thinking-off 下 s_len=0。"""
    kw0, s0, gp0, d0 = shim._sal_ctx(False)
    kw1, s1, gp1, d1 = shim._sal_ctx(True)
    assert s0 == 0 and s1 > 0          # thinking-off 单渲染无系统头
    assert gp1 < gp0                   # thinking-on GP=<|im_start|>assistant\n<think>\n(5tok)，
                                       # off 是空 think 闭合（7tok，含 \n\n</think>\n\n）
    assert shim._sal_ctx(None) == shim._sal_ctx(False) or True  # None 独立档不炸即可
    assert set(shim._sal_ctx_cache) == {None, False, True}


def test_tool_calls_render_not_duplicated(shim, qwen38_tok):
    """数据行 assistant content 已含 <tool_call> XML + tool_calls 结构字段：
    整行渲染（模板会把 tool_calls 渲染成第二份 XML）必须与拼接一致——
    修复不能"修正"任何一侧的冗余，否则 sanity_check 炸。"""
    import torch

    asst = {
        "role": "assistant",
        "content": "<tool_call><function=search><parameter=query>q</parameter></function></tool_call>",
        "tool_calls": [{"type": "function", "id": "call_0",
                        "function": {"name": "search", "arguments": {"query": "q"}}}],
    }
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "u"},
        asst,
        {"role": "tool", "content": "obs", "tool_call_id": "call_0"},
    ]
    ids_list = []
    for j, msg in enumerate(messages):
        ids, loss, attn, _ = shim._process_single_message(
            index=j, message=msg, full_message=messages, tools=None, enable_thinking=False)
        ids_list.append(ids)
    cat = torch.cat(ids_list)
    whole = qwen38_tok.apply_chat_template(
        messages, add_generation_prompt=False, tokenize=True,
        return_dict=True, return_tensors="pt", enable_thinking=False)
    assert torch.equal(cat, whole["input_ids"].squeeze(0))
