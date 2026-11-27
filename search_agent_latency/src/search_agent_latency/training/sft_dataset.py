"""SFT 数据集扩展（01 §6 允许：仅扩展 dataset / loss adapter / 冻结 hook）。

上游 MultiTurnSFTDataset 的 tools 列直接喂 chat template；本工程 parquet 的 tools 列
存 JSON 字符串（schema 异构，arrow 无法直接表达），模板会把字符串按字符迭代——
故在此 JSON 解析回 list[dict]。

另修上游逐条渲染 × Qwen3.8 模板守卫的集成 bug（2026-11-02，flw0o attempt-0 实证）：

① 硬崩（TemplateError）：上游对每条消息单渲染 `apply_chat_template([message])`，
   Qwen3.8 模板守卫要求"至少一条 user"且"system 必须在最前"——
   `[system]`/`[assistant]`/`[tool]` 单渲染全数 raise；
   verl wrapper 兜底 `[dummy_user, message]` 对 system 又触发
   "System message must be at the beginning"（15:17 flw0o rank5 exit1 根因）。
   处置：system 用 `[system, dummy_user]` 渲染后裁掉 dummy-user 尾块；
   assistant/tool 走 `[dummy_user, message]` 兜底后剥 dummy 前缀。

② 同口径提取（此前 15:43 一版修复的错误与教训）：模板的系统头与 think 脚手架
   随 enable_thinking 变化，而本工程 8192 行 enable_thinking 全为 False——
   类默认（thinking-on）提取的 system_prompt=42tok / generation_prompt=5tok 与
   行级渲染（thinking-off：`[user]` 单渲染无系统头、assistant 段头脚手架为
   `<think>\n\n</think>\n\n` 全段）口径不符：剥 42tok 会把整条 user 消息剥空、
   system 分支裁剪公式得负长度留下 dummy 残块——拼接 ≠ 整行渲染，
   上游 sanity_check 必炸（e2e 复核在 row0 实证，该版从未上集群）。
   处置：S/GP/dummy 块长全部按行级 kwargs（enable_thinking 逐行值）提取并缓存。

③ 连续 tool 组（B 数据实证）：模板把相邻 tool 渲染为共享一个 `<|im_start|>user`
   开块、组内以单 `\n` 分隔、仅组尾加 `<|im_end|>\n` 的连续块；逐条单渲染则每条
   都带完整开/闭块——A 数据无相邻 tool 故首验通过，B（transform 视图）有。
   处置：连续 tool 组整体渲染 `[dummy_user, *run]` 后剥 dummy 前缀，组首返回整块
   token、组内后续成员返回零长段（loss 全 0 语义不变）。

验证（enable_thinking=False 口径，上游 sanity_check 逐 token 相等）：
  A sft_train 8192/8192 + sft_val 415/415；B sft_train 8192/8192 + sft_val 129/129。

hydra 侧：data.custom_cls.path=<本文件> data.custom_cls.name=SalMultiTurnSFTDataset
"""
from __future__ import annotations

import json
from typing import Any


def parse_tools_cell(value: Any) -> Any:
    """tools 单元格 -> list[dict]（已是 list 则原样；JSON 串则解析）。"""
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return []
        parsed = json.loads(text)
        if not isinstance(parsed, list):
            raise ValueError("tools JSON must be a list of tool schema objects")
        return parsed
    return value


def _make_class():
    from verl.utils.dataset.multiturn_sft_dataset import MultiTurnSFTDataset
    from verl.utils.tokenizer.chat_template import extract_system_prompt_and_generation

    class SalMultiTurnSFTDataset(MultiTurnSFTDataset):
        """MultiTurnSFTDataset + tools JSON 解析 + Qwen3.8 模板守卫修复（其余语义不变）。"""

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            if self.tools is not None:
                self.tools = [parse_tools_cell(t) for t in self.tools]
            self._sal_ctx_cache: dict[Any, tuple[dict, int, int, int]] = {}

        # ---- 同口径渲染上下文（见模块 docstring ②）----
        def _sal_ctx(self, enable_thinking):
            """(render kwargs, len(S), len(GP), len(dummy_user))，按行级 kwargs 提取并缓存。

            S=系统块（thinking-off 时为 0）、GP=assistant 段头脚手架
            （`<|im_start|>assistant\\n<think>...`）、dummy_user=垫底 user 块。
            """
            key = None if enable_thinking is None else bool(enable_thinking)
            if key in self._sal_ctx_cache:
                return self._sal_ctx_cache[key]
            kwargs = {**self.apply_chat_template_kwargs}
            if key is not None:
                kwargs["enable_thinking"] = key
            tokenizer = self.processor if self.processor is not None else self.tokenizer
            sys_ids, gen_ids = extract_system_prompt_and_generation(tokenizer, **kwargs)
            dummy_user = {"role": "user", "content": [{"type": "text", "text": ""}]}
            dummy_ids, _, _ = self._sal_render([dummy_user], kwargs=kwargs)
            ctx = (kwargs, len(sys_ids), len(gen_ids), int(dummy_ids.shape[0]))
            self._sal_ctx_cache[key] = ctx
            return ctx

        def _sal_render(self, messages, tools=None, kwargs=None):
            """return (input_ids 1-D, attention_mask 1-D, 剩余 inputs dict)；失败抛原异常。"""
            processor = self.processor if self.processor is not None else self.tokenizer
            inputs = dict(processor.apply_chat_template(
                messages, tools=tools, add_generation_prompt=False,
                tokenize=True, return_dict=True, return_tensors="pt", **(kwargs or {})))
            input_ids = inputs.pop("input_ids")[0]
            attention_mask = inputs.pop("attention_mask")[0]
            return input_ids, attention_mask, inputs

        def _process_single_message(self, index, message, full_message=None,
                                    tools=None, enable_thinking=None):
            import torch

            kwargs, s_len, gp_len, dummy_len = self._sal_ctx(enable_thinking)
            dummy_user = {"role": "user", "content": [{"type": "text", "text": ""}]}

            # ① system：`[system]` 单渲染被守卫拒（无 user）、`[dummy, system]` 又被
            #    "system 必须在最前"拒 -> `[system, dummy_user]` 渲染后裁 dummy-user 尾块。
            if message.get("role") == "system":
                pair_ids, pair_attn, inputs = self._sal_render(
                    [message, dummy_user], tools=tools, kwargs=kwargs)
                u_dummy_len = dummy_len - s_len  # dummy 渲染 = S + U_dummy
                cut = pair_ids.shape[0] - u_dummy_len
                input_ids = pair_ids[:cut]
                attention_mask = pair_attn[:cut]
                loss_mask = torch.zeros_like(attention_mask)
                return input_ids, loss_mask, attention_mask, inputs

            # ③ 连续 tool 组整体渲染（模板把相邻 tool 合成共享开闭块的连续段；
            #    逐条渲染各带完整开闭块，拼接必 ≠ 整行）。组首返回整块 token，
            #    组内后续成员返回零长段；full_message 用于识别 run 边界。
            if message.get("role") == "tool" and full_message is not None and index > 0 \
                    and full_message[index - 1].get("role") == "tool":
                # 组内非首成员：块已由组首整体返回
                empty = torch.zeros(0, dtype=torch.long)
                return empty, torch.zeros(0, dtype=torch.long), empty, {}

            try:
                input_ids, attention_mask, inputs = self._sal_render(
                    [message], tools=tools, kwargs=kwargs)
                # 仅当单渲染确以系统块开头时剥（thinking-off 的 Qwen3.8 无系统头，
                # s_len=0 自动跳过；thinking-on 时 [user] 单渲染带 S，剥之）。
                if index != 0 and s_len:
                    input_ids = input_ids[s_len:]
                    attention_mask = attention_mask[s_len:]
            except Exception:
                # assistant/tool 单渲染被 "No user query found" 拒 ->
                # [dummy_user, message]（tool 为组首时 [dummy_user, *run]）渲染后
                # 剥 dummy 前缀（S+U_dummy，同 kwargs）。
                if message.get("role") == "tool" and full_message is not None:
                    run = [message]
                    k = index + 1
                    while k < len(full_message) and full_message[k].get("role") == "tool":
                        run.append(full_message[k])
                        k += 1
                    out_ids, out_attn, inputs = self._sal_render(
                        [dummy_user, *run], kwargs=kwargs)
                else:
                    out_ids, out_attn, inputs = self._sal_render(
                        [dummy_user, message], kwargs=kwargs)
                input_ids = out_ids[dummy_len:]
                attention_mask = out_attn[dummy_len:]

            if message["role"] == "assistant":
                loss_mask = torch.ones_like(attention_mask)
                loss_mask[:gp_len] = 0
            else:
                loss_mask = torch.zeros_like(attention_mask)
            return input_ids, loss_mask, attention_mask, inputs

    return SalMultiTurnSFTDataset


try:
    SalMultiTurnSFTDataset = _make_class()
except Exception:  # noqa: BLE001 - 裸导入（无 verl）时保持模块可导入
    SalMultiTurnSFTDataset = None   # type: ignore[assignment,misc]
