"""检索子系统（契约 00 §2.2/§6.1、01 §4、04 §2-§4）。

- index：bm25s 稀疏索引（build_index / BM25Index）+ 词法规范化 lexical_tokens
- server：FastAPI 检索服务（create_app -> /healthz /version /search /read）
- client：异步 httpx 客户端（RetrievalClient；超时/连接错误结构化返回）
- renderer：工具观察渲染（RenderedObservation / render_search / render_read_standard /
  render_read_extractive / select_extractive_sentences）

可选依赖（bm25s/fastapi/httpx）一律在使用处延迟 import，裸 Python 可导入本包。
"""
from __future__ import annotations

from .index import (
    FIXED_TOP_K,
    PREVIEW_MAX_TOKENS,
    BM25Index,
    build_index,
    doc_body_text,
    doc_index_text,
    lexical_tokens,
    load_corpus_docs,
    sentence_texts,
    truncate_preview,
)
from .renderer import (
    DEFAULT_COMPRESSION_CONFIG,
    DEFAULT_READ_MAX_TOKENS,
    RenderedObservation,
    render_read_extractive,
    render_read_standard,
    render_search,
    render_standard_window,
    select_extractive_sentences,
)
from .client import RetrievalClient
from .server import SERVICE_NAME, SERVICE_VERSION, create_app

__all__ = [
    "FIXED_TOP_K",
    "PREVIEW_MAX_TOKENS",
    "DEFAULT_COMPRESSION_CONFIG",
    "DEFAULT_READ_MAX_TOKENS",
    "BM25Index",
    "RenderedObservation",
    "RetrievalClient",
    "SERVICE_NAME",
    "SERVICE_VERSION",
    "build_index",
    "create_app",
    "doc_body_text",
    "doc_index_text",
    "lexical_tokens",
    "load_corpus_docs",
    "render_read_extractive",
    "render_read_standard",
    "render_search",
    "render_standard_window",
    "select_extractive_sentences",
    "sentence_texts",
    "truncate_preview",
]
