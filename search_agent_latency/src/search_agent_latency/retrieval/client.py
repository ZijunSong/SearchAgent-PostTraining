"""异步检索客户端（契约 retrieval/client API、00 §6.2 工具超时 10s）。

- `RetrievalClient(base_url, timeout_s=10.0)`：httpx.AsyncClient 包装 search/read/health/version。
- 工具超时/连接失败**返回结构化错误**（{"error": {"code","message"}}，与 protocols.tools.ToolError
  同形状），不把裸异常抛给上层；程序性用法错误（如非字符串 query）仍抛 ValueError。
- httpx 延迟 import：裸 Python 下 import 本模块必须成功（硬规则 4）。
"""
from __future__ import annotations

from typing import Any

ERR_TOOL_TIMEOUT = "tool_timeout"
ERR_TOOL_CONNECTION = "tool_connection_error"
ERR_INVALID_RESPONSE = "invalid_response"


def _error(code: str, message: str) -> dict:
    # 诊断（11-07 集群 100% tool_execution_error）：client 层错误此前静默进 dict，
    # 调用方只见 err_code 不见 message——打 stderr 供 eval_*.log 采样
    import sys as _sys
    print(f"[retrieval-client-error] {code}: {message[:200]}", file=_sys.stderr, flush=True)
    return {"error": {"code": code, "message": message}}


class RetrievalClient:
    """检索服务异步客户端。async with 用法或直接调用均可（客户端按需惰性创建）。"""

    def __init__(self, base_url: str, timeout_s: float = 10.0):
        if not isinstance(base_url, str) or not base_url.strip():
            raise ValueError("base_url must be a non-empty string")
        self.base_url = base_url.rstrip("/")
        self.timeout_s = float(timeout_s)
        self._client: Any = None
        self._owner_loop: Any = None

    # ---- 生命周期 ----
    def _ensure_client(self) -> Any:
        # 按 event loop 惰性创建：同一 client 跨 asyncio.run/线程复用会绑定已关闭的
        # loop，续用抛 "Event loop is closed"（2026-11-02 定位的教师数据 tool_failure 根因）
        import asyncio

        try:
            loop: Any = asyncio.get_running_loop()
        except RuntimeError:
            loop = None
        if self._client is not None and self._owner_loop is not loop:
            self._client = None
        if self._client is None:
            import httpx  # 延迟 import

            self._client = httpx.AsyncClient(base_url=self.base_url, timeout=self.timeout_s)
            self._owner_loop = loop
        return self._client

    async def aclose(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    async def __aenter__(self) -> "RetrievalClient":
        self._ensure_client()
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        await self.aclose()

    # ---- 传输 ----
    async def _request(self, method: str, path: str, body: dict | None = None) -> dict:
        import httpx  # 延迟 import；异常类型需要它

        client = self._ensure_client()
        try:
            if body is None:
                resp = await client.request(method, path)
            else:
                resp = await client.request(method, path, json=body)
        except httpx.TimeoutException as e:
            # 工具超时：结构化错误（00 §6.2 完整记录超时，不静默消失）
            return _error(ERR_TOOL_TIMEOUT, f"{path} timed out after {self.timeout_s}s: {e}")
        except httpx.HTTPError as e:
            return _error(ERR_TOOL_CONNECTION, f"{path} connection error: {e}")
        try:
            data = resp.json()
        except Exception as e:  # noqa: BLE001
            return _error(ERR_INVALID_RESPONSE, f"{path} returned non-JSON (status {resp.status_code}): {e}")
        if not isinstance(data, dict):
            return _error(ERR_INVALID_RESPONSE, f"{path} returned non-object JSON (status {resp.status_code})")
        # 服务端结构化错误（unknown_doc_id 等）原样透传，交上层按错误码处理
        return data

    # ---- 工具 API ----
    async def search(self, query: str, top_k: int = 5) -> dict:
        """search(query)；成功返回服务 /search JSON，失败/超时返回 {"error": {...}}。"""
        if not isinstance(query, str):
            raise ValueError("search: query must be str")
        return await self._request("POST", "/search", {"query": query, "top_k": top_k})

    async def read(
        self,
        doc_id: str,
        start_sid: int = 0,
        start_offset: int = 0,
        expand: bool = False,
    ) -> dict:
        """read(doc_id, start_sid, start_offset, expand)；错误结构同 search。"""
        if not isinstance(doc_id, str) or not doc_id:
            raise ValueError("read: doc_id must be a non-empty string")
        return await self._request("POST", "/read", {
            "doc_id": doc_id,
            "start_sid": start_sid,
            "start_offset": start_offset,
            "expand": expand,
        })

    async def health(self) -> dict:
        """GET /healthz。"""
        return await self._request("GET", "/healthz")

    async def version(self) -> dict:
        """GET /version（corpus/index hashes、bm25 参数、服务版本）。"""
        return await self._request("GET", "/version")
