"""同轮工具执行：依赖判定、并行/串行、排序、deadline 与限流（abcd16_v1 指南 §10.1）。

- validate_independent：依赖判定（指南 §3.3）——search+read 跨依赖、read 未可见
  doc_id、同轮 search 依赖本轮结果均判为不可并行，报协议错误不猜测重排。
- execute_turn：parallel_independent_calls 契约开启且 calls>1 时 gather 并行；
  否则按固定顺序串行（A/A_exec2 语义）。统一失败策略：首个不可恢复错误终止
  episode（A_exec2 与 B 一致——指南 §10.1"不能 A/B 各用一套"）。
- 返回按原调用顺序（call_id 对齐），禁止按完成先后改序。
"""
from __future__ import annotations

import asyncio
import json
import time
from typing import Any

from ..contracts.experiment import ExperimentContract, validate_turn


def validate_independent(calls: list[dict[str, Any]], visible_doc_ids: set[str]) -> list[str]:
    """依赖判定，返回错误列表（空=全部可并行）。

    规则（指南 §3.3）：
    - read(docA)：docA 必须在回合开始时已可见；
    - 同轮 read 的 doc_id 若需等待同轮 search 结果 → 不可并行；
    - search+search 无共享写状态默认可并行（查询重复率另行统计）。
    """
    errors: list[str] = []
    seen_read_docs: set[str] = set()
    for i, c in enumerate(calls):
        name = str(c.get("function", {}).get("name") or c.get("name", ""))
        args = c.get("function", {}).get("arguments") or {}
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except (json.JSONDecodeError, ValueError):
                args = {}
        if name == "read":
            doc_id = str(args.get("doc_id", ""))
            if doc_id and doc_id not in visible_doc_ids:
                errors.append(f"call[{i}] read doc {doc_id} not visible at turn start")
            seen_read_docs.add(doc_id)
    return errors


async def execute_turn(
    calls: list[dict[str, Any]], *,
    contract: ExperimentContract,
    visible_doc_ids: set[str],
    deadline: float,
    client: Any,
    semaphore: asyncio.Semaphore,
    executor_fn: Any,
) -> list[dict[str, Any]]:
    """执行同轮调用，返回按原顺序的结果行（含 queue_s/exec_s/status）。

    client: 已注入的检索/读取执行器（run_one 内调用 executor_fn 执行单调用）。
    executor_fn: callable(call_dict, timeout_s) -> payload dict（同步实现包线程池）。
    """
    validate_turn(calls, contract, contract.max_total_tool_calls)
    if contract.parallel_independent_calls and len(calls) > 1:
        dep_errors = validate_independent(calls, visible_doc_ids)
        if dep_errors:
            raise ValueError("parallel_dependency_violation: " + "; ".join(dep_errors))

    async def run_one(call: dict[str, Any]) -> dict[str, Any]:
        queued_at = time.monotonic()
        remaining = deadline - queued_at
        if remaining <= 0:
            raise TimeoutError("episode_deadline")
        async with semaphore:
            started_at = time.monotonic()
            remaining = deadline - started_at
            loop = asyncio.get_running_loop()
            payload = await loop.run_in_executor(
                None, executor_fn, call, min(15.0, remaining))
            return {
                "call_id": call.get("id") or "",
                "payload": payload,
                "queue_s": started_at - queued_at,
                "exec_s": time.monotonic() - started_at,
            }

    if contract.parallel_independent_calls and len(calls) > 1:
        results = await asyncio.gather(*(run_one(c) for c in calls),
                                       return_exceptions=True)
        rows: list[dict[str, Any]] = []
        for call, res in zip(calls, results):
            if isinstance(res, BaseException):
                rows.append({"call_id": call.get("id") or "", "payload": None,
                             "error": f"{type(res).__name__}: {res}",
                             "status": "tool_execution_error"})
            else:
                res["status"] = "ok"
                rows.append(res)
        return rows

    rows = []
    for call in calls:
        try:
            res = await run_one(call)
            res["status"] = "ok"
            rows.append(res)
        except Exception as exc:  # noqa: BLE001 —— 首个不可恢复错误即终止（统一失败策略）
            rows.append({"call_id": call.get("id") or "", "payload": None,
                         "error": f"{type(exc).__name__}: {exc}",
                         "status": "tool_execution_error"})
            break
    return rows
