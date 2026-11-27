"""Episode 主循环（01 §2/§4/§7.1）。

- run_episode：CPU 可测的 episode controller（预算/工具/可见性/终止/事件）。
- SearchAgentLoop：verl AgentLoop 适配（延迟 import verl；未安装 verl 时模块可导入）。
  AgentLoopOutput 语义：response_mask 仅真实 assistant 生成位；工具观察位屏蔽；
  reward 落最后一个有效 assistant 生成位置；无有效生成的失败轨迹返回 0 奖励。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from ..config import BUDGET_CONTRACT
from ..protocols.final_answer import parse_and_check
from ..protocols.messages import (Message, ToolCall, make_assistant_message,
                                  make_tool_result, split_assistant_response)
from ..protocols.tools import (ToolError, serialize_error,
                               system_prompt_for, validate_tool_call)
from ..protocols.visibility import EpisodeState, VisibilityState
from .executor import ToolExecutor, ToolOutcome
from .termination import (BudgetLedger, budget_error_payload,
                          decide_mid_episode, decide_termination)


@dataclass
class EpisodeResult:
    state: EpisodeState
    messages: list[Message] = field(default_factory=list)
    final_answer: dict[str, Any] | None = None
    final_text: str = ""
    protocol_ok: bool = False
    visible_ok: bool = False
    outcomes: list[ToolOutcome] = field(default_factory=list)
    extra: dict[str, Any] = field(default_factory=dict)


def run_episode(
    model_fn: Callable[[list[dict], int], str],
    question: str,
    question_id: str,
    executor: ToolExecutor,
    cfg: dict[str, Any],
    seed: int = 0,
    *,
    experiment: str = "A",
    model_revision: str = "unknown",
    episode_id: str = "",
    counter: Any = None,
    max_calls_per_turn: int | None = None,
) -> EpisodeResult:
    """执行一个 episode。

    model_fn(messages_openai_dicts, turn_index) -> assistant 文本（含/不含工具块）。
    counter：TokenCounter（预算检查用实际序列化 token）。
    """
    agent_cfg = cfg.get("agent", {})
    budget_cfg = cfg.get("budget", BUDGET_CONTRACT)
    max_calls = max_calls_per_turn or int(agent_cfg.get("max_calls_per_turn", 1))
    budget = BudgetLedger(**{k: budget_cfg[k] for k in BudgetLedger.__dataclass_fields__
                             if k in budget_cfg})
    state = EpisodeState(
        episode_id=episode_id or f"ep_{question_id}_{seed}",
        question_id=question_id,
        model_revision=model_revision,
        experiment=experiment,
        seed=seed,
    )
    messages: list[Message] = [
        Message(role="system", content=system_prompt_for(max_calls)),
        Message(role="user", content=question),
    ]
    outcomes_all: list[ToolOutcome] = []
    appended_tokens = 0
    final_text = ""
    final_obj = None
    protocol_ok = False
    visible_ok = False

    def _count(text: str) -> int:
        return counter.count(text) if counter is not None else max(1, len(text.split()))

    state.record_event("episode_start", question_id=question_id, seed=seed)
    next_call_id = 0   # tool call_id 全 episode 单调唯一（parse 的 call_index 是回合内的）
    protocol_seq = 0   # 可恢复协议反馈的伪调用 id 唯一（call_protocol_N）
    while True:
        mid = decide_mid_episode(budget)
        turn = budget.assistant_turns
        # HTTP 外发走统一边界 openai_http（arguments JSON string；vLLM 0.32 校验拒
        # dict——reserve r8 实证 51722×400）。本地 chat template 渲染（token_wiring）仍用 dict。
        from ..protocols.openai_http import serialize_messages_http
        text = model_fn(serialize_messages_http([m.to_openai() for m in messages]), turn)
        gen_tokens = _count(text)
        budget.register_turn(gen_tokens)
        state.assistant_turns = budget.assistant_turns
        state.generated_tokens = budget.generated_tokens
        state.record_event("generation", turn_index=turn, tokens=gen_tokens,
                           final_only=mid["final_only"])

        preamble, calls, parse_errors, is_final_candidate = split_assistant_response(text)

        # 最终回答候选（无工具块）
        if is_final_candidate:
            res = parse_and_check(text, state.visibility)
            if res.ok and res.final is not None:
                messages.append(make_assistant_message(text, []))
                final_text = text
                final_obj = {"answer": res.final.answer,
                             "citations": [{"doc_id": c.doc_id, "sentence_ids": c.sentence_ids}
                                           for c in res.final.citations]}
                protocol_ok = True
                visible_ok = res.visible_ok
                state.termination_reason = "natural_final"
                state.record_event("final", protocol_ok=True, visible_ok=res.visible_ok)
                break
            # 畸形最终 JSON / 非法零调用文本：消耗回合
            if mid["final_only"]:
                # 预算强制：不能再给反馈回合
                state.termination_reason = "budget_forced_final"
                state.budget_forced_final = True
                state.record_event("final", protocol_ok=False, forced=True,
                                   error=res.error or "malformed_final_json")
                break
            err = ToolError("protocol_error",
                            (res.error or "malformed_final_json") +
                            "; expect final JSON {\"answer\": \"...\", \"citations\": "
                            "[{\"doc_id\": \"d_...\", \"sentence_ids\": [0]}]}")
            messages.append(make_assistant_message(text, []))
            messages.append(make_tool_result(f"call_protocol_{protocol_seq}", serialize_error(err)))
            protocol_seq += 1
            appended_tokens += _count(serialize_error(err))
            state.record_event("protocol_error", detail=err.message)
            continue

        # 含工具调用：A 协议错误（多调用）→ 可恢复反馈，不静默截断
        if len(calls) > max_calls:
            err = ToolError("too_many_calls",
                            f"at most {max_calls} tool call(s) per assistant turn, got {len(calls)}")
            state.attempted_calls += len(calls)
            budget.register_proposed_calls(len(calls))
            messages.append(make_assistant_message(text, calls, id_start=next_call_id))
            next_call_id += len(calls)
            # 可恢复反馈：每个被拒调用各得一条同 id 错误响应（OpenAI 配对契约；单条伪 id
            # 会让 export 校验“tool_call_id 不匹配”且被拒调用无响应）
            err_payload = serialize_error(err)
            for c in calls:
                messages.append(make_tool_result(c.call_id or f"call_protocol_{protocol_seq}", err_payload))
            appended_tokens += _count(err_payload) * max(1, len(calls))
            state.record_event("protocol_error", detail=err.message, proposed=len(calls))
            if decide_mid_episode(budget)["final_only"]:
                continue  # 下一回合强制 final-only
            continue

        if mid["final_only"] or not calls:
            # final-only 回合不允许发新调用；把工具块视为协议错误并强制结束
            state.termination_reason = "budget_forced_final"
            state.budget_forced_final = True
            state.record_event("final", forced=True, detail="tool_call_in_final_only_or_empty")
            break

        if parse_errors:
            # 解析协议错误：给可恢复反馈，不执行未知行为
            err = ToolError("protocol_error", "; ".join(parse_errors))
            state.attempted_calls += len(calls)
            budget.register_proposed_calls(len(calls))
            messages.append(make_assistant_message(text, calls, id_start=next_call_id))
            next_call_id += len(calls)
            err_payload = serialize_error(err)
            for c in calls:
                messages.append(make_tool_result(c.call_id or f"call_protocol_{protocol_seq}", err_payload))
            appended_tokens += _count(err_payload) * max(1, len(calls))
            state.record_event("protocol_error", detail=err.message)
            continue

        # 执行工具批
        state.tool_batches += 1
        batch_id = state.tool_batches
        outcomes = _run_batch(executor, calls, state, batch_id, budget)
        outcomes_all.extend(outcomes)
        messages.append(make_assistant_message(text, calls, id_start=next_call_id))
        next_call_id += len(calls)
        for out in outcomes:
            # 工具结果放进剩余上下文预算检查
            result_tokens = _count(out.payload_str)
            if not budget.fits_tool_result(appended_tokens, result_tokens):
                payload = budget_error_payload(budget, kind="tool_result_overflow")
                messages.append(make_tool_result(out.call.call_id or f"call_{out.call.call_index}", payload))
                appended_tokens += _count(payload)
                state.termination_reason = "context_limit"
                state.budget_forced_final = True
                state.record_event("budget_error", kind="tool_result_overflow")
                return EpisodeResult(state=state, messages=messages, final_answer=None,
                                     final_text="", protocol_ok=False, visible_ok=False,
                                     outcomes=outcomes_all)
            messages.append(make_tool_result(out.call.call_id or f"call_{out.call.call_index}",
                                             out.payload_str))
            appended_tokens += result_tokens
            # 可见性按实际返回内容更新
            _update_visibility(state, out)

    result = EpisodeResult(state=state, messages=messages, final_answer=final_obj,
                           final_text=final_text, protocol_ok=protocol_ok,
                           visible_ok=visible_ok, outcomes=outcomes_all)
    state.extra["final_only"] = decide_mid_episode(budget)["final_only"]
    state.record_event("episode_end", termination_reason=state.termination_reason,
                       atomic_calls=state.atomic_calls, attempted_calls=state.attempted_calls)
    return result


def _run_batch(executor: ToolExecutor, calls: list[ToolCall], state: EpisodeState,
               batch_id: int, budget: BudgetLedger) -> list[ToolOutcome]:
    import asyncio

    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        loop = None
    if loop is not None:
        # 已在事件循环内（async 环境）：由调用方负责；同步路径用 asyncio.run 不可用
        raise RuntimeError("run_episode is synchronous; call executor.execute_batch from async context")
    outcomes = asyncio.run(executor.execute_batch(calls, state, batch_id, budget))
    # executed 计数由 executor 更新 state.atomic_calls；同步 ledger
    budget.register_executed_calls(max(0, state.atomic_calls - budget.executed_calls))
    return outcomes


def _update_visibility(state: EpisodeState, out: ToolOutcome) -> None:
    if out.call.name == "search" and out.ok:
        import json

        try:
            payload = json.loads(out.payload_str)
            docs = payload.get("results", [])
            doc_ids = [d.get("doc_id") for d in docs if d.get("doc_id")]
        except Exception:  # noqa: BLE001
            doc_ids = []
        query = out.call.arguments.get("query", "")
        state.visibility.note_search_hit(query, doc_ids, out.call.call_index, state.tool_batches)
    elif out.call.name == "read" and out.ok and out.visible_fragments:
        doc_id = out.call.arguments.get("doc_id", "")
        sentence_texts = {int(f["sid"]): f.get("full_sentence_text", f.get("text", ""))
                          for f in out.visible_fragments}
        state.visibility.note_read_window(doc_id, sentence_texts, out.visible_fragments)


# ---------------------------------------------------------------------------
# verl AgentLoop 适配
# ---------------------------------------------------------------------------

class SearchAgentLoop:
    """verl experimental.agent_loop.AgentLoop 的适配（延迟 import verl）。

    AgentLoopOutput 语义（01 §7.1）：
    - response_ids 含生成 token 和插入的工具 token；
    - response_mask=1 仅真实 assistant 生成位置；
    - response_logprobs 与真实采样 token 对齐，观察位置用安全占位并屏蔽；
    - reward 放在最后一个有效 assistant 生成位置；无有效生成返回 0 奖励；
    - 原始 token 不经 decode→encode 改写；需要追加上下文时使用 builder。
    """

    def __init__(self, *args: Any, **kwargs: Any):
        self.args = args
        self.kwargs = kwargs

    @classmethod
    def is_registered(cls) -> bool:
        try:
            import verl.experimental.agent_loop  # noqa: F401
            return True
        except Exception:  # noqa: BLE001
            return False

    def build_output(self, *, response_ids: list[int], response_mask: list[int],
                     response_logprobs: list[float | None], reward: float,
                     extra_fields: dict[str, Any]) -> dict[str, Any]:
        """构造 AgentLoopOutput 兼容 dict（verl 侧转换为 dataclass）。"""
        if len(response_ids) != len(response_mask) or len(response_ids) != len(response_logprobs):
            raise ValueError("response_ids/mask/logprobs length mismatch")
        valid_idx = [i for i, m in enumerate(response_mask) if m == 1]
        if not valid_idx:
            reward = 0.0
            reward_pos = None
        else:
            reward_pos = valid_idx[-1]
        return {
            "response_ids": response_ids,
            "response_mask": response_mask,
            "response_logprobs": response_logprobs,
            "reward": reward,
            "reward_position": reward_pos,
            "extra_fields": extra_fields,
        }


# ---------------------------------------------------------------------------
# SearchAgentLoop：verl AgentLoopBase 之上的正式 rollout 循环（01 §7.1/02 §3）
# 复用上游 ToolAgentLoop 的连续 token wiring 与并发 gather；覆写：
#   - 工具路由到本工程检索服务（search/read），可见性按实际返回更新；
#   - 超额调用/超预算：可恢复错误反馈，不静默截断（02 §3.2）；
#   - 每轮生成上限 512、工具闭合标记不作停止符（02 §3.3）；
#   - extra_fields 携带 qid/visible_pairs/budget_forced_final 等供 reward 使用。
# verl 存在时才可实例化（懒构建）；裸导入不受影响。
# ---------------------------------------------------------------------------


class _SchemaShim:
    """把 OpenAI 风格 tool schema 包装成上游 tool_schema 接口（model_dump）。"""

    def __init__(self, schema: dict):
        self._schema = dict(schema)

    def model_dump(self, **kwargs) -> dict:
        return dict(self._schema)


class _ToolShim:
    """search/read 的占位工具对象（执行不走上游工具框架，走 _call_tool 覆写）。

    tool_schema 必须是真 pydantic OpenAIFunctionToolSchema：ToolAgentLoop 抽取
    tool call 时取 ``tool.tool_schema`` 传给 tool_parser（r6 at8 实证 _SchemaShim
    在 _parse_xml_function_call 的 ``config.type`` 属性访问处崩）；render 侧
    （ct_* → apply_chat_template）吃 model_dump 后的 dict，由 self.tool_schemas
    （list[dict]）单独提供。
    """

    def __init__(self, schema: dict):
        from verl.tools.schemas import OpenAIFunctionToolSchema

        self.name = schema["function"]["name"]
        self.tool_schema = OpenAIFunctionToolSchema.model_validate(schema)


class _NoStopParser:
    """工具解析器代理：解析照常，但不向生成注入工具闭合停止符（02 §3.3）。"""

    def __init__(self, inner):
        self._inner = inner

    @property
    def stop_token_ids(self):  # noqa: D401
        return []

    def __getattr__(self, item):
        return getattr(self._inner, item)


def _build_search_agent_loop_class():
    import json as _json

    from verl.experimental.agent_loop.tool_agent_loop import ToolAgentLoop
    from verl.tools.schemas import ToolResponse

    from .executor import ToolOutcome  # noqa: F401
    from ..protocols.tools import ToolError, serialize_error, validate_tool_call
    from ..protocols.visibility import VisibilityState

    class SearchAgentLoop(ToolAgentLoop):
        """实验 A/B/C/D 的 rollout 循环（default_agent_loop=search_agent）。"""

        def __init__(self, *args, **kwargs):
            kwargs.pop("tools", None)     # 工具走本工程检索服务，不依赖上游工具注册
            super().__init__(*args, tools=None, **kwargs)
            from ..protocols.tools import FIXED_TOP_K, TOOL_SCHEMAS

            self._schemas = list(TOOL_SCHEMAS)
            self.tools = {}
            for s in self._schemas:
                shim = _ToolShim(s)
                self.tools[shim.name] = shim
            # TOOL_SCHEMAS 是裸 dict（OpenAI 风格），非 pydantic——直接拷贝；
            # 调 .model_dump() 会 AttributeError（r6 at8 实证：AgentLoopWorkerTQ 全灭）。
            self.tool_schemas = [dict(s) for s in self._schemas]
            self.tool_parser = _NoStopParser(self.tool_parser)
            self._top_k = FIXED_TOP_K
            # 每轨迹状态（loop 实例 per-trajectory 创建）
            self._vis = VisibilityState()
            self._attempted = 0
            self._atomic = 0
            self._gen_tokens = 0
            self._assistant_turns = 0
            self._budget_forced = False
            self._tool_errors = 0

        # ---- 预算（00 §6.2 全组统一）----
        _MAX_ATTEMPTED = 12
        _MAX_TURNS = 13
        _MAX_GEN = 4096
        _MAX_GEN_PER_TURN = 512

        def _budget_left_for_tools(self) -> bool:
            return (self._attempted < self._MAX_ATTEMPTED
                    and self._assistant_turns < self._MAX_TURNS - 1
                    and self._gen_tokens < self._MAX_GEN)

        # ---- 生成（每轮 512 上限；工具停止符已由代理禁用）----
        async def _handle_generating_state(self, agent_data, sampling_params, ignore_termination: bool = False):
            from verl.experimental.agent_loop.tool_agent_loop import AgentState

            sp = dict(sampling_params)
            cap = int(sp.get("max_tokens") or self._MAX_GEN_PER_TURN)
            sp["max_tokens"] = min(cap, self._MAX_GEN_PER_TURN)
            self._assistant_turns += 1
            state = await super()._handle_generating_state(agent_data, sp, ignore_termination=ignore_termination)
            self._gen_tokens = len(agent_data.response_ids)
            if state == AgentState.PROCESSING_TOOLS and not self._budget_left_for_tools():
                if self._budget_forced:
                    # final-only 回合仍发工具调用：终止（模型未给最终 JSON，V=0 自然体现）
                    self._tool_errors += 1
                    return AgentState.TERMINATED
                self._budget_forced = True
                return await self._final_only_feedback(agent_data)
            return state

        async def _final_only_feedback(self, agent_data):
            """预算耗尽：给统一预算错误并转入 final-only（不执行任何调用）。"""
            from verl.experimental.agent_loop.tool_agent_loop import AgentState

            err = serialize_error(ToolError(
                "budget_exhausted",
                "atomic-call/turn budget exhausted; answer now with the final JSON (no more tool calls)"))
            add = []
            for tc in agent_data.tool_calls:
                msg = {"role": "tool", "content": err}
                if getattr(tc, "tool_call_id", None) is not None:
                    msg["tool_call_id"] = tc.tool_call_id
                add.append(msg)
            self._attempted += len(agent_data.tool_calls)
            pre = list(agent_data.messages)
            agent_data.messages.extend(add)
            await self._merge_ctx_async(pre, agent_data)
            return AgentState.GENERATING

        # ---- 工具执行（不静默截断；可见性按实际返回）----
        async def _handle_processing_tools_state(self, agent_data):
            from verl.experimental.agent_loop.tool_agent_loop import AgentState

            calls = list(agent_data.tool_calls)
            if len(calls) > self.max_parallel_calls:
                # 超额：全部给可恢复错误（不执行、不静默 calls[:1]），计 attempted
                err = serialize_error(ToolError(
                    "too_many_calls",
                    f"at most {self.max_parallel_calls} tool call(s) per assistant turn, got {len(calls)}"))
                self._attempted += len(calls)
                self._tool_errors += len(calls)
                add = []
                for tc in calls:
                    msg = {"role": "tool", "content": err}
                    if getattr(tc, "tool_call_id", None) is not None:
                        msg["tool_call_id"] = tc.tool_call_id
                    add.append(msg)
                pre = list(agent_data.messages)
                agent_data.messages.extend(add)
                await self._merge_ctx_async(pre, agent_data)
                return AgentState.GENERATING
            return await super()._handle_processing_tools_state(agent_data)

        async def _merge_ctx_async(self, pre_messages, agent_data):
            schemas = getattr(agent_data, "_active_tool_schemas", self.tool_schemas)
            merge_result, response_mask, response_logprobs = await self.ct_merge_context_msg(
                pre_messages, agent_data.messages, agent_data.prompt_ids,
                agent_data.response_mask,
                agent_data.response_logprobs if agent_data.response_logprobs else None,
                tools=schemas,
            )
            agent_data.prompt_ids = merge_result.token_ids
            agent_data.response_mask = response_mask
            if agent_data.response_logprobs:
                agent_data.response_logprobs = response_logprobs or []

        async def _call_tool(self, tool_call, tools_kwargs, agent_data):
            """路由 search/read 到本工程检索服务；更新可见性；错误结构化返回。"""
            import time as _time

            name = getattr(tool_call, "name", "")
            raw_args = getattr(tool_call, "arguments", {})
            self._attempted += 1
            try:
                args = _json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
            except Exception as e:  # noqa: BLE001
                self._tool_errors += 1
                return ToolResponse(text=serialize_error(ToolError("invalid_arguments", str(e)))), 0.0, {}

            v = validate_tool_call(name, args, discovered_docs=set(self._vis.discovered_docs),
                                   remaining_atomic_calls=self._MAX_ATTEMPTED - self._attempted + 1)
            if not v.ok:
                self._tool_errors += 1
                return ToolResponse(text=serialize_error(v.error or ToolError("invalid_arguments", "?"))), 0.0, {}

            try:
                payload, frags, extra = await asyncio.wait_for(
                    self._dispatch_tool(name, v.arguments), timeout=float(self._budget_tool_timeout()))
            except asyncio.TimeoutError:
                self._tool_errors += 1
                return ToolResponse(text=serialize_error(ToolError(
                    "tool_timeout", f"{name} exceeded {self._budget_tool_timeout()}s"))), 0.0, {}
            except Exception as e:  # noqa: BLE001
                self._tool_errors += 1
                return ToolResponse(text=serialize_error(ToolError(
                    "tool_failure", f"{type(e).__name__}: {e}"))), 0.0, {}

            self._atomic += 1
            self._update_visibility(name, v.arguments, frags, extra)
            if len(payload) > self.max_tool_response_length:
                # 明确错误而非静默截断（01 §7.3）
                self._tool_errors += 1
                return ToolResponse(text=serialize_error(ToolError(
                    "tool_response_too_long",
                    f"serialized response exceeds {self.max_tool_response_length} limit; "
                    "narrow the window via start_sid/start_offset"))), 0.0, {}
            return ToolResponse(text=payload), 0.0, {}

        def _budget_tool_timeout(self) -> float:
            return float(BUDGET_CONTRACT["tool_timeout_s"])

        async def _dispatch_tool(self, name, args):
            """真实检索服务调用（异步 httpx 客户端）；返回 (payload, fragments, extra)。"""
            import os as _os

            from ..retrieval.client import RetrievalClient

            url = _os.environ.get("SAL_RETRIEVAL_URL", "http://127.0.0.1:8787")
            client = getattr(self, "_retr_client", None)
            if client is None or getattr(client, "_base_url", url) != url:
                client = RetrievalClient(url, timeout_s=self._budget_tool_timeout())
                self._retr_client = client
            if name == "search":
                raw = await client.search(args["query"], top_k=int(args.get("top_k", 5)))
                results = raw.get("results", raw if isinstance(raw, list) else [])
                payload = _json.dumps({"results": results}, ensure_ascii=False)
                return payload, [], {"doc_ids": [d.get("doc_id") for d in results if d.get("doc_id")],
                                     "query": args.get("query", "")}
            raw = await client.read(args["doc_id"], start_sid=int(args.get("start_sid", 0)),
                                    start_offset=int(args.get("start_offset", 0)),
                                    expand=bool(args.get("expand", False)))
            payload = _json.dumps(raw, ensure_ascii=False)
            frags = [{"sid": int(s.get("sid", 0)), "start_offset": int(s.get("start_offset", 0)),
                      "end_offset": int(s.get("end_offset", 0)), "text": s.get("text", "")}
                     for s in (raw.get("sentences") or [])]
            return payload, frags, {"doc_id": args.get("doc_id", "")}

        def _update_visibility(self, name, args, frags, extra):
            if name == "search":
                self._vis.note_search_hit(extra.get("query", args.get("query", "")),
                                          extra.get("doc_ids", []),
                                          self._atomic, self._assistant_turns)
            else:
                texts = {int(f["sid"]): f.get("text", "") for f in frags}
                try:
                    self._vis.note_read_window(extra.get("doc_id", args.get("doc_id", "")), texts, frags)
                except Exception:  # noqa: BLE001 - 可见性记录失败不影响 rollout
                    pass

        # ---- 输出：补充契约要求的 extra_fields ----
        async def run(self, sampling_params, **kwargs):
            extra_info = kwargs.get("extra_info", {}) or {}
            out = await super().run(sampling_params, **kwargs)
            ef = out.extra_fields
            ef["query_id"] = extra_info.get("query_id", "")
            ef["visible_pairs"] = sorted([list(p) for p in self._vis.visible_pairs()])
            ef["discovered_docs"] = sorted(self._vis.discovered_docs)
            ef["atomic_calls"] = self._atomic
            ef["attempted_calls"] = self._attempted
            ef["tool_errors"] = self._tool_errors
            ef["assistant_turns"] = self._assistant_turns
            ef["generated_tokens"] = self._gen_tokens
            ef["budget_forced_final"] = self._budget_forced
            ef["termination_reason"] = (
                "budget_forced_final" if self._budget_forced
                else ("context_limit" if self._gen_tokens >= self._MAX_GEN else "natural_final")
            )
            return out

    return SearchAgentLoop


try:  # verl 存在时暴露类（hydra `_target_` 用）；否则保持可导入
    SearchAgentLoop = _build_search_agent_loop_class()
except Exception:  # noqa: BLE001
    SearchAgentLoop = None   # type: ignore[assignment]
