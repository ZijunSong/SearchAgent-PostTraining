"""工具批次执行器（02 §3 严格语义、01 §4）。

- execute_batch(calls, state, batch_id)：执行前冻结 discovered_docs 快照；
  本批 search 新返回的 doc_id 不能被同一批 read 引用。
- serial/parallel 两种 scheduler；episode 内最大并发 2；跨 episode 公共 semaphore。
- 每工具独立 timeout（默认 10s），一项失败不取消已成功的一项。
- 结果按**模型输出顺序**追加（不按完成顺序），网络抖动不改变后续模型输入。
- attempted 与 executed 分开计数；超额/非法整批返回可恢复错误，不静默截断。
"""
from __future__ import annotations

import asyncio
import os
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol

from ..protocols.messages import ToolCall
from ..protocols.tools import ToolError, serialize_error, validate_tool_call
from ..protocols.visibility import EpisodeState
from .termination import BudgetLedger

# ---------------------------------------------------------------------------
# 跨 episode 公共在飞工具限额（02 §3.2：A/B/C/D 同一总限额，防检索服务过载）
# 用 threading.Semaphore：跨 asyncio.run 事件循环与线程池均安全。
# ---------------------------------------------------------------------------

_SHARED_TOOL_INFLIGHT: threading.Semaphore | None = None
_SHARED_TOOL_LOCK = threading.Lock()
DEFAULT_MAX_INFLIGHT_TOOLS = 16


def shared_tool_inflight(limit: int | None = None) -> threading.Semaphore:
    """进程级共享的在飞工具调用信号量（首次调用确定限额）。

    限额优先级：显式 limit > 环境变量 SAL_MAX_INFLIGHT_TOOLS > 配置 retrieval.server.max_inflight_tools > 默认 16。
    """
    global _SHARED_TOOL_INFLIGHT
    with _SHARED_TOOL_LOCK:
        if _SHARED_TOOL_INFLIGHT is None:
            if limit is None:
                env = os.environ.get("SAL_MAX_INFLIGHT_TOOLS", "")
                if env.strip().isdigit():
                    limit = int(env)
                else:
                    try:
                        from ..config import load_common

                        limit = int(load_common().get("retrieval", {}).get("server", {})
                                    .get("max_inflight_tools", DEFAULT_MAX_INFLIGHT_TOOLS))
                    except Exception:  # noqa: BLE001
                        limit = DEFAULT_MAX_INFLIGHT_TOOLS
            _SHARED_TOOL_INFLIGHT = threading.Semaphore(max(1, int(limit)))
        return _SHARED_TOOL_INFLIGHT


class RetrievalClientProtocol(Protocol):
    async def search(self, query: str, top_k: int = 5) -> dict: ...
    async def read(self, doc_id: str, start_sid: int = 0, start_offset: int = 0,
                   expand: bool = False) -> dict: ...


@dataclass
class ToolOutcome:
    call: ToolCall
    ok: bool
    payload_str: str
    error: ToolError | None = None
    start_ns: int = 0
    end_ns: int = 0
    visible_fragments: list[dict] = field(default_factory=list)
    raw_tokens: int = 0
    visible_tokens: int = 0
    # 04 §2 实际返回记录：序列化 payload 字节与 expand 动作标记（expand/pagination 照常计费）
    payload_bytes: int = 0
    expand: bool = False

    @property
    def wall_ms(self) -> float:
        return (self.end_ns - self.start_ns) / 1e6


class ToolExecutor:
    """批量工具执行器。client 为注入的检索客户端（duck-type async search/read）。"""

    def __init__(
        self,
        client: RetrievalClientProtocol,
        *,
        mode: str = "serial",
        max_calls_per_turn: int = 1,
        max_concurrency_per_episode: int = 2,
        timeout_s: float = 10.0,
        global_semaphore: threading.Semaphore | None = None,
        renderer: Callable[..., Any] | None = None,
    ):
        if mode not in ("serial", "parallel"):
            raise ValueError(f"unknown executor mode {mode!r}")
        self.client = client
        self.mode = mode
        self.max_calls_per_turn = max_calls_per_turn
        self.max_concurrency_per_episode = max_concurrency_per_episode
        self.timeout_s = timeout_s
        # 跨 episode 公共限额（02 §3.2）：缺省即共享信号量，A/B/C/D 同一总限额
        self.global_semaphore = global_semaphore if global_semaphore is not None else shared_tool_inflight()
        self.renderer = renderer

    async def execute_batch(
        self,
        calls: list[ToolCall],
        state: EpisodeState,
        batch_id: int,
        budget: BudgetLedger | None = None,
    ) -> list[ToolOutcome]:
        n = len(calls)
        # 1) 整批校验：数量、剩余预算（批前快照）
        if n == 0:
            return []
        remaining_before = (budget.max_atomic_calls - budget.attempted_calls) if budget is not None else 10 ** 9
        state.attempted_calls += n          # 完整提出的工具尝试计 attempted
        if budget is not None:
            budget.register_proposed_calls(n)
        if n > self.max_calls_per_turn:
            err = ToolError("too_many_calls",
                            f"at most {self.max_calls_per_turn} tool call(s) per assistant turn, got {n}")
            return [self._error_outcome(c, err) for c in calls]
        if n > remaining_before:
            err = ToolError("budget_exhausted",
                            f"only {remaining_before} atomic call(s) remaining, batch proposes {n}")
            return [self._error_outcome(c, err) for c in calls]
        # 2) 冻结执行前快照，逐调用 schema/可见性校验
        snapshot = set(state.visibility.discovered_docs)
        validated: list[tuple[ToolCall, dict[str, Any]]] = []
        errors: list[ToolError | None] = []
        for c in calls:
            v = validate_tool_call(c.name, c.arguments,
                                   discovered_docs=snapshot,
                                   remaining_atomic_calls=remaining_before)
            if not v.ok:
                errors.append(v.error)
                validated.append((c, {}))
            else:
                errors.append(None)
                validated.append((c, v.arguments))
        # 3) 执行（保序回传）
        if self.mode == "serial":
            outcomes = []
            for (call, args), err in zip(validated, errors):
                if err is not None:
                    outcomes.append(self._error_outcome(call, err))
                else:
                    outcomes.append(await self._run_one(call, args, state, batch_id))
            return outcomes
        # parallel：整批并发，结果按输入顺序
        sem = asyncio.Semaphore(self.max_concurrency_per_episode)

        async def guarded(call: ToolCall, args: dict) -> ToolOutcome:
            async with sem:
                return await self._run_one(call, args, state, batch_id)

        tasks = []
        for (call, args), err in zip(validated, errors):
            if err is not None:
                tasks.append(asyncio.sleep(0, result=self._error_outcome(call, err)))
            else:
                tasks.append(guarded(call, args))
        results = await asyncio.gather(*tasks, return_exceptions=True)
        outcomes = []
        for (call, _), res in zip(validated, results):
            if isinstance(res, BaseException):
                outcomes.append(self._error_outcome(
                    call, ToolError("infrastructure_error", f"{res.__class__.__name__}: {res}")))
            else:
                outcomes.append(res)
        return outcomes

    def _error_outcome(self, call: ToolCall, err: ToolError) -> ToolOutcome:
        return ToolOutcome(call=call, ok=False, payload_str=serialize_error(err), error=err,
                           start_ns=0, end_ns=0)

    async def _run_one(self, call: ToolCall, args: dict, state: EpisodeState, batch_id: int) -> ToolOutcome:
        # 公共在飞限额（02 §3.2）：线程安全信号量，经 to_thread 等待以免阻塞事件循环
        sem = self.global_semaphore
        if sem is not None:
            await asyncio.to_thread(sem.acquire)
        try:
            return await self._run_one_inner(call, args, state, batch_id)
        finally:
            if sem is not None:
                sem.release()

    async def _run_one_inner(self, call: ToolCall, args: dict, state: EpisodeState, batch_id: int) -> ToolOutcome:
        start = time.monotonic_ns()
        is_expand = bool(args.get("expand", False))
        try:
            raw = await asyncio.wait_for(self._dispatch(call.name, args), timeout=self.timeout_s)
        except asyncio.TimeoutError:
            err = ToolError("tool_timeout", f"tool {call.name} exceeded {self.timeout_s}s")
            payload = serialize_error(err)
            return ToolOutcome(call=call, ok=False, payload_str=payload, error=err,
                               start_ns=start, end_ns=time.monotonic_ns(),
                               payload_bytes=len(payload.encode("utf-8")), expand=is_expand)
        except Exception as e:  # noqa: BLE001
            err = ToolError("tool_failure", f"{e.__class__.__name__}: {e}")
            payload = serialize_error(err)
            return ToolOutcome(call=call, ok=False, payload_str=payload, error=err,
                               start_ns=start, end_ns=time.monotonic_ns(),
                               payload_bytes=len(payload.encode("utf-8")), expand=is_expand)
        end = time.monotonic_ns()
        payload_str, fragments = self._render(call.name, args, raw, state)
        outcome = ToolOutcome(call=call, ok=True, payload_str=payload_str,
                              start_ns=start, end_ns=end, visible_fragments=fragments,
                              payload_bytes=len(payload_str.encode("utf-8")), expand=is_expand)
        state.atomic_calls += 1              # 实际发出的调用（expand/pagination 同样计费，04 §4）
        state.record_event("tool_end", tool=call.name, call_index=call.call_index,
                           batch_id=batch_id, status="ok", wall_ms=outcome.wall_ms,
                           payload_bytes=outcome.payload_bytes, expand=is_expand)
        return outcome

    async def _dispatch(self, name: str, args: dict) -> dict:
        if name == "search":
            return await self.client.search(args["query"], top_k=args.get("top_k", 5))
        return await self.client.read(args["doc_id"], start_sid=args.get("start_sid", 0),
                                      start_offset=args.get("start_offset", 0),
                                      expand=bool(args.get("expand", False)))

    def _render(self, name: str, args: dict, raw: dict, state: EpisodeState) -> tuple[str, list[dict]]:
        """把原始返回渲染为模型可见 payload + 可见片段。

        renderer 由 observation_mode 决定（standard / extractive）；无 renderer 时用
        紧凑 JSON（测试/回退）。可见性只按实际返回内容更新。
        """
        import json

        if self.renderer is not None:
            rendered = self.renderer(name, args, raw, state)
            if isinstance(rendered, tuple):
                return rendered
            return rendered.payload_str, rendered.visible_fragments
        if name == "search":
            # 兼容 dict（{"results": [...]}）与 list（裸结果列表）两种检索端返回
            if isinstance(raw, list):
                docs = raw
            else:
                docs = raw.get("results", [])
            payload = json.dumps({"results": docs}, ensure_ascii=False, separators=(",", ":"))
            return payload, []
        if isinstance(raw, list):
            frags = raw
            payload = json.dumps({"fragments": frags}, ensure_ascii=False, separators=(",", ":"))
            return payload, list(frags)
        # 真实检索端 read 返回 "sentences"（测试 fake 用 "fragments"）：两者都要识别。
        # 只认 "fragments" 会让 visible_fragments 恒空 -> observed_pairs 全空 -> 证据
        # 可见性判定 100% 不通过（2026-10-30 实测）。
        frags = raw.get("sentences") or raw.get("fragments") or []
        payload = json.dumps({k: v for k, v in raw.items() if k != "sentence_texts"},
                             ensure_ascii=False, separators=(",", ":"))
        return payload, list(frags)


async def gather_preserving_order(jobs: list) -> list:
    """按输入顺序返回结果（02 §3.2 伪代码接口）。"""
    return list(await asyncio.gather(*jobs))
