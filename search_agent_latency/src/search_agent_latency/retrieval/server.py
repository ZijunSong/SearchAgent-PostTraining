"""检索服务（契约 01 §4、00 §6.1）：FastAPI app 提供 /healthz /version /search /read。

- `create_app(index_dir, corpus_dir, cfg)`：cfg 为 ResolvedConfig 或 dict（可含 retrieval 段）。
- 同步 BM25 / 窗口拟合工作放 CPU 线程池执行，避免阻塞 asyncio 事件循环（01 §4）。
- /version 返回 corpus/index hashes、bm25 参数（k1/b）与服务版本。
- /search 在全局固定索引执行；top_k 运行时校验必须为 5（00 §6.1，禁止组间改变召回深度）。
- /read 返回 fit_sentence_window 语义的原文窗口；未知 doc_id 返回结构化错误码
  `unknown_doc_id`，**绝不自动 search**。expand=true 返回标准原文窗口（与 standard 逐字一致；
  D 的抽取压缩在 renderer 层做，服务侧四组同窗口）。
- 错误统一结构化：{"error": {"code": "...", "message": "..."}}；offset 为 Unicode code-point。
- fastapi 延迟 import：裸 Python 下 import 本模块必须成功（硬规则 4）。
"""
from __future__ import annotations

import asyncio
import functools
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from .index import FIXED_TOP_K, BM25Index, load_corpus_docs
from ..utils.tokens import fit_sentence_window

SERVICE_NAME = "search-agent-retrieval"
SERVICE_VERSION = "0.1.0"

# 结构化错误码（与 protocols.tools.ToolError 的 {"error": {...}} 形状一致）
ERR_UNKNOWN_DOC_ID = "unknown_doc_id"
ERR_INVALID_ARGUMENTS = "invalid_arguments"
ERR_INVALID_CURSOR = "invalid_cursor"


def _cfg_get(cfg: Any, dotted: str, default: Any = None) -> Any:
    """cfg 兼容 ResolvedConfig（.get 点路径）与裸 dict。"""
    if cfg is None:
        return default
    if hasattr(cfg, "get") and not isinstance(cfg, dict):
        return cfg.get(dotted, default)
    cur: Any = cfg
    for part in dotted.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return default
        cur = cur[part]
    return cur


def _error_payload(code: str, message: str) -> dict:
    return {"error": {"code": code, "message": message}}


def create_app(
    index_dir: str | Path,
    corpus_dir: str | Path,
    cfg: Any = None,
    counter: Any = None,
) -> Any:
    """构建 FastAPI app（服务版本/哈希/线程池参数从索引 manifest 与 cfg 读取）。

    counter 可注入（测试用轻量替身）；默认真实 Qwen3.8-27B tokenizer 计数器。
    """
    from fastapi import FastAPI
    from fastapi.responses import JSONResponse

    index = BM25Index.load(index_dir)
    docs = load_corpus_docs(corpus_dir)
    if counter is None:
        from ..utils.tokens import get_token_counter

        counter = get_token_counter(_cfg_get(cfg, "retrieval.tokenizer_dir", None))
    threadpool_size = int(_cfg_get(cfg, "retrieval.server.threadpool_size", 32))
    read_max_tokens = int(_cfg_get(cfg, "protocol.read_window_max_tokens", 1024))
    pool = ThreadPoolExecutor(max_workers=max(1, threadpool_size), thread_name_prefix="sal-retrieval")

    version_payload = {
        "service": SERVICE_NAME,
        "service_version": SERVICE_VERSION,
        "corpus_hash": index.corpus_hash,
        "index_hash": index.index_hash,
        "bm25": {"method": index.bm25_params.get("method"), "k1": index.bm25_params.get("k1"),
                 "b": index.bm25_params.get("b")},
        "n_docs": index.n_docs,
        "preview_max_tokens": int(index.manifest.get("preview_max_tokens", 128)),
        "offset_unit": "unicode_codepoint",
    }

    def _run(fn: Any, /, *args: Any, **kwargs: Any) -> Any:
        """把同步 CPU 工作（BM25/窗口拟合）丢进线程池，并测量排队/服务时长。

        计时走**响应头**（X-SAL-Queue-Ms / X-SAL-Service-Ms），不进响应体——
        保证 expand=true 与普通 read 的 body 逐字一致（04 §4）。
        """
        async def _wrapped() -> tuple[Any, dict]:
            import time as _time

            loop = asyncio.get_running_loop()
            submitted = _time.monotonic_ns()

            def _task() -> Any:
                started = _time.monotonic_ns()
                out = fn(*args, **kwargs)
                finished = _time.monotonic_ns()
                return out, (started - submitted) / 1e6, (finished - started) / 1e6

            out, queue_ms, service_ms = await loop.run_in_executor(pool, _task)
            headers = {"X-SAL-Queue-Ms": f"{queue_ms:.3f}", "X-SAL-Service-Ms": f"{service_ms:.3f}"}
            return out, headers

        return _wrapped()

    def _do_search(query: str, top_k: int) -> dict:
        return {"query": query, "top_k": top_k, "results": index.search(query, top_k=top_k)}

    def _do_read(doc_id: str, start_sid: int, start_offset: int, expand: bool) -> dict:
        doc = docs[doc_id]
        # load_corpus_docs 返回的 sentences 已是按 sid 对齐的 list[str]
        window = fit_sentence_window(counter, doc["sentences"], read_max_tokens, start_sid, start_offset)
        # 服务侧四组同窗口：expand=true 与普通 read 返回逐字一致（D 的压缩在 renderer 层）；
        # 响应体不回显 expand，保证两次调用可逐字比较。
        return {
            "doc_id": doc_id,
            "title": doc["title"],
            "mode": "standard",
            "window_start": window["window_start"],
            "next_cursor": window["next_cursor"],
            "sentences": window["sentences"],
            "token_count": window["token_count"],
        }

    from contextlib import asynccontextmanager

    @asynccontextmanager
    async def _lifespan(_app: Any):
        yield
        pool.shutdown(wait=False)

    # 注意：handler 参数注解会按本模块全局名解析（from __future__ import annotations），
    # 故用内置 dict 承接 JSON body，不在闭包注解里引用 fastapi.Request。
    app = FastAPI(title=SERVICE_NAME, version=SERVICE_VERSION, lifespan=_lifespan)

    @app.get("/healthz")
    async def healthz() -> dict:
        return {
            "status": "ok",
            "service": SERVICE_NAME,
            "n_docs": index.n_docs,
            "corpus_hash": index.corpus_hash,
        }

    @app.get("/version")
    async def version() -> dict:
        return dict(version_payload)

    @app.post("/search")
    async def search(body: dict) -> Any:
        if not isinstance(body, dict):
            return JSONResponse(_error_payload(ERR_INVALID_ARGUMENTS, "request body must be a JSON object"), status_code=400)
        query = body.get("query")
        if not isinstance(query, str) or not query.strip():
            return JSONResponse(_error_payload(ERR_INVALID_ARGUMENTS, "search.query must be a non-empty string"),
                                status_code=400)
        top_k = body.get("top_k", FIXED_TOP_K)
        if isinstance(top_k, bool) or not isinstance(top_k, int):
            return JSONResponse(_error_payload(ERR_INVALID_ARGUMENTS, "search.top_k must be an integer"), status_code=400)
        # 00 §6.1：top_k 固定 5，运行时校验必须为 5（禁止组间改变召回深度）
        if top_k != FIXED_TOP_K:
            return JSONResponse(
                _error_payload(ERR_INVALID_ARGUMENTS, f"search.top_k must be {FIXED_TOP_K}, got {top_k}"),
                status_code=400,
            )
        out, timing_headers = await _run(_do_search, query, top_k)
        return JSONResponse(out, headers=timing_headers)

    @app.post("/read")
    async def read(body: dict) -> Any:
        if not isinstance(body, dict):
            return JSONResponse(_error_payload(ERR_INVALID_ARGUMENTS, "request body must be a JSON object"), status_code=400)
        doc_id = body.get("doc_id")
        if not isinstance(doc_id, str) or not doc_id.strip():
            return JSONResponse(_error_payload(ERR_INVALID_ARGUMENTS, "read.doc_id must be a non-empty string"),
                                status_code=400)
        start_sid = body.get("start_sid", 0)
        start_offset = body.get("start_offset", 0)
        expand = body.get("expand", False)
        if isinstance(start_sid, bool) or not isinstance(start_sid, int):
            return JSONResponse(_error_payload(ERR_INVALID_ARGUMENTS, "read.start_sid must be an integer"), status_code=400)
        if isinstance(start_offset, bool) or not isinstance(start_offset, int):
            return JSONResponse(_error_payload(ERR_INVALID_ARGUMENTS, "read.start_offset must be an integer"),
                                status_code=400)
        if not isinstance(expand, bool):
            return JSONResponse(_error_payload(ERR_INVALID_ARGUMENTS, "read.expand must be a boolean"), status_code=400)
        if start_sid < 0 or start_offset < 0:
            return JSONResponse(_error_payload(ERR_INVALID_CURSOR, "start_sid/start_offset must be >= 0"),
                                status_code=400)
        # 未知 doc_id：结构化错误，绝不自动 search（01 §4）
        if doc_id not in docs:
            return JSONResponse(
                _error_payload(ERR_UNKNOWN_DOC_ID,
                               f"doc_id {doc_id!r} is unknown; it has not been discovered via search"),
                status_code=404,
            )
        try:
            out, timing_headers = await _run(_do_read, doc_id, start_sid, start_offset, expand)
            return JSONResponse(out, headers=timing_headers)
        except ValueError as e:
            return JSONResponse(_error_payload(ERR_INVALID_CURSOR, str(e)), status_code=400)

    return app
