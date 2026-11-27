"""BM25 稀疏检索索引（契约 00 §2.2/§5.2/§6.1、01 §4、docs/IMPLEMENTATION_CONTRACT.md）。

- 复用 bm25s 的索引/持久化/scoring，**不自己实现 BM25 公式**；bm25s 延迟 import，
  保证裸 Python 下 `import search_agent_latency.retrieval.index` 成功（硬规则 4）。
- 词法规范化 `lexical_tokens` 为纯 Python（小写 + (?u)\\b\\w\\w+\\b 词形，无停用词/词干）：
  索引侧与 D 压缩选句打分侧共用同一规范化，保证确定性（04 §3.2 步骤 2）。
- `build_index(docs, index_dir)` 写 bm25s 索引 + 文档元数据 + `index_manifest.json`
  （corpus_hash / index_hash / bm25 参数），返回 manifest。
- `BM25Index.search(query, top_k=5)` 按得分排序，**tie 用 doc_id 打破**；
  `preview_text` = 文档开头原文，用真实模型 tokenizer 截到 <=128 tokens，标注为 preview
  （预览不计完整句证据，见 00 §6.1）。
- offset 一律 Unicode code-point（与 utils.tokens.fit_sentence_window 同口径）。
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

from ..utils.hashing import sha256_file, sha256_json, sha256_text
from ..utils.io import read_json, read_jsonl, write_json, write_jsonl

# 契约常量（00 §6.1）：search 固定 top_k=5；预览最多 128 tokenizer tokens
FIXED_TOP_K = 5
PREVIEW_MAX_TOKENS = 128
DEFAULT_TOKENIZER_DIR = "/mnt/songzijun/models/Qwen3.8-27B"

INDEX_SCHEMA_VERSION = 1
MANIFEST_NAME = "index_manifest.json"
DOCS_META_NAME = "retrieval_docs.jsonl"

# 与 bm25s 默认 token_pattern（scikit-learn CountVectorizer 口径）一致的词形正则；
# 小写 + 该正则即为索引/打分共享的确定性词法规范化。
_TOKEN_RE = re.compile(r"(?u)\b\w\w+\b")


def lexical_tokens(text: str) -> list[str]:
    """词法规范化：小写 + (?u)\\b\\w\\w+\\b 词形；不做停用词删除/词干化。

    索引构建、BM25 查询与 D 压缩（04 §3.2）选句打分共用本函数，保证跨环境确定性。
    """
    return _TOKEN_RE.findall(text.lower())


def sentence_texts(doc: dict) -> list[str]:
    """按 sid 顺序返回句原文列表（下标即 sid）。

    校验 sid 从 0 连续编号（00 §5.2 句子结构）；重复/断号/负号抛 ValueError。
    """
    raw = doc.get("sentences")
    if not isinstance(raw, list) or not raw:
        raise ValueError(f"doc {doc.get('doc_id')!r}: sentences must be a non-empty list")
    n = len(raw)
    out: list[str | None] = [None] * n
    for item in raw:
        if not isinstance(item, dict):
            raise ValueError(f"doc {doc.get('doc_id')!r}: sentence entry must be a mapping")
        sid = item.get("sid")
        text = item.get("text")
        if not isinstance(sid, int) or isinstance(sid, bool) or sid < 0 or sid >= n:
            raise ValueError(f"doc {doc.get('doc_id')!r}: bad sid {sid!r} (need contiguous 0..{n - 1})")
        if not isinstance(text, str):
            raise ValueError(f"doc {doc.get('doc_id')!r}: sentence text must be str")
        if out[sid] is not None:
            raise ValueError(f"doc {doc.get('doc_id')!r}: duplicate sid {sid}")
        out[sid] = text
    if any(t is None for t in out):
        missing = [i for i, t in enumerate(out) if t is None]
        raise ValueError(f"doc {doc.get('doc_id')!r}: missing sids {missing}")
    return [t for t in out if t is not None]


def doc_body_text(doc: dict) -> str:
    """文档开头原文的基准文本：句子按 sid 顺序以单空格连接。"""
    return " ".join(sentence_texts(doc))


def doc_index_text(doc: dict) -> str:
    """进入 BM25 的文档文本：标题 + 换行 + 正文（标题是检索的重要词面）。"""
    return f"{doc.get('title', '')}\n{doc_body_text(doc)}"


def fit_prefix_chars(counter: Any, text: str, budget: int) -> int:
    """返回 text 的最长 Unicode 前缀长度（code-point 数），使 tokenizer token 数 <= budget。"""
    if budget <= 0:
        return 0
    if counter.count(text) <= budget:
        return len(text)
    lo, hi = 1, len(text)
    best = 0
    while lo <= hi:
        mid = (lo + hi) // 2
        if counter.count(text[:mid]) <= budget:
            best = mid
            lo = mid + 1
        else:
            hi = mid - 1
    return best


def truncate_preview(counter: Any, body_text: str, max_tokens: int = PREVIEW_MAX_TOKENS) -> str:
    """文档开头原文截到 <=max_tokens tokenizer tokens（原文前缀，不丢中间字；尾部空白剥掉）。"""
    cut = fit_prefix_chars(counter, body_text, max_tokens)
    return body_text[:cut].rstrip()


def corpus_hash_of(docs: Sequence[dict]) -> str:
    """语料哈希：按输入顺序对 (doc_id, 索引文本 sha256) 的确定性 JSON 哈希。"""
    rows = [{"doc_id": d.get("doc_id"), "index_text_sha256": sha256_text(doc_index_text(d))} for d in docs]
    return sha256_json(rows)


def _dir_file_hashes(index_dir: Path, exclude: Iterable[str]) -> dict[str, str]:
    exclude = set(exclude)
    out: dict[str, str] = {}
    for p in sorted(index_dir.iterdir()):
        if p.is_file() and p.name not in exclude:
            out[p.name] = sha256_file(p)
    return out


def build_index(
    docs: list[dict],
    index_dir: str | Path,
    counter: Any = None,
    bm25_params: dict | None = None,
) -> dict:
    """构建 bm25s 稀疏索引并落盘，返回 manifest dict（同时写 index_manifest.json）。

    - docs: 00 §5.2 文档结构 {doc_id, title, sentences:[{sid,text}], ...}
    - counter: tokenizer 计数器；默认真实 Qwen3.8-27B tokenizer（preview 截断用，不许用词数估算）
    - bm25_params: {"k1":1.5, "b":0.75}，默认取 1.5/0.75（configs/common.yaml retrieval.bm25）
    """
    index_dir = Path(index_dir)
    index_dir.mkdir(parents=True, exist_ok=True)
    if not isinstance(docs, list) or not docs:
        raise ValueError("build_index: docs must be a non-empty list")
    doc_ids: list[str] = []
    seen: set[str] = set()
    for d in docs:
        doc_id = d.get("doc_id")
        if not isinstance(doc_id, str) or not doc_id:
            raise ValueError(f"build_index: bad doc_id {doc_id!r}")
        if doc_id in seen:
            raise ValueError(f"build_index: duplicate doc_id {doc_id!r}")
        seen.add(doc_id)
        sentence_texts(d)  # 结构校验
        doc_ids.append(doc_id)

    params = {"k1": 1.5, "b": 0.75}
    if bm25_params:
        params.update({k: float(bm25_params[k]) for k in ("k1", "b") if k in bm25_params})

    # preview 用真实 tokenizer 截断（<=128 tokens，文档开头原文前缀）
    if counter is None:
        from ..utils.tokens import get_token_counter

        counter = get_token_counter(DEFAULT_TOKENIZER_DIR)
    docs_meta = []
    for d in docs:
        body = doc_body_text(d)
        docs_meta.append({
            "doc_id": d["doc_id"],
            "title": d.get("title", ""),
            "preview_text": truncate_preview(counter, body, PREVIEW_MAX_TOKENS),
            "body_tokens": int(counter.count(body)),
        })
    write_jsonl(index_dir / DOCS_META_NAME, docs_meta)

    # BM25 索引（bm25s 延迟 import；分词用共享 lexical_tokens 规范化）
    import bm25s

    tokenized = [lexical_tokens(doc_index_text(d)) for d in docs]
    model = bm25s.BM25(k1=params["k1"], b=params["b"])
    model.index(tokenized, show_progress=False)
    model.save(str(index_dir), show_progress=False)

    file_hashes = _dir_file_hashes(index_dir, exclude=[MANIFEST_NAME])
    manifest = {
        "schema_version": INDEX_SCHEMA_VERSION,
        "library": "bm25s",
        "library_version": str(getattr(bm25s, "__version__", "unknown")),
        "bm25": {
            "method": str(getattr(model, "method", "unknown")),
            "k1": params["k1"],
            "b": params["b"],
            "token_normalization": "lower+regex(?u)\\b\\w\\w+\\b",
        },
        "n_docs": len(docs),
        "doc_ids": doc_ids,
        "preview_max_tokens": PREVIEW_MAX_TOKENS,
        "preview_is_evidence": False,
        "corpus_hash": corpus_hash_of(docs),
        "index_hash": sha256_json(file_hashes),
        "index_files": file_hashes,
    }
    write_json(index_dir / MANIFEST_NAME, manifest)
    return manifest


@dataclass
class BM25Index:
    """已落盘 bm25s 索引的只读加载与查询（01 §4：得分排序，tie 用 doc_id 打破）。"""

    index_dir: Path
    model: Any
    manifest: dict
    docs_meta: list[dict] = field(default_factory=list)
    _by_id: dict[str, dict] = field(default_factory=dict)

    # ---- 构造 ----
    @classmethod
    def load(cls, index_dir: str | Path, mmap: bool = False) -> "BM25Index":
        """加载索引 + 元数据；corpus/index hash 以 manifest 为准。"""
        import bm25s  # 延迟 import

        index_dir = Path(index_dir)
        manifest = read_json(index_dir / MANIFEST_NAME)
        docs_meta = read_jsonl(index_dir / DOCS_META_NAME)
        model = bm25s.BM25.load(str(index_dir), load_corpus=False, mmap=mmap, show_progress=False, verbosity=0)
        # 完整性核对：manifest 记录的 bm25 参数必须与实际加载一致
        for key in ("k1", "b"):
            declared = float(manifest["bm25"][key])
            actual = float(getattr(model, key))
            if abs(declared - actual) > 1e-9:
                raise RuntimeError(f"bm25 param {key} mismatch: manifest={declared} model={actual}")
        if len(docs_meta) != int(manifest["n_docs"]):
            raise RuntimeError("docs meta count mismatch with manifest n_docs")
        by_id = {row["doc_id"]: row for row in docs_meta}
        if len(by_id) != len(docs_meta):
            raise RuntimeError("duplicate doc_id in retrieval_docs.jsonl")
        return cls(index_dir=index_dir, model=model, manifest=manifest, docs_meta=docs_meta, _by_id=by_id)

    # ---- 元数据 ----
    @property
    def corpus_hash(self) -> str:
        return str(self.manifest["corpus_hash"])

    @property
    def index_hash(self) -> str:
        return str(self.manifest["index_hash"])

    @property
    def bm25_params(self) -> dict:
        """bm25 参数（含 k1/b）；服务 /version 原样上报。"""
        return dict(self.manifest["bm25"])

    @property
    def n_docs(self) -> int:
        return len(self.docs_meta)

    def get_doc_meta(self, doc_id: str) -> dict | None:
        return self._by_id.get(doc_id)

    # ---- 查询 ----
    def search(self, query: str, top_k: int = FIXED_TOP_K) -> list[dict]:
        """返回 [{doc_id, title, rank, score, preview_text, is_preview}]。

        - 按得分降序；得分相同按 doc_id 升序打破 tie（确定性）。
        - rank 为返回列表中的原序排名（1 起）。
        - preview_text 为 <=128 tokenizer tokens 的文档开头原文，`is_preview=True` 标注
          其为预览（不计完整句证据，不得用于引用）。
        - 空查询（无词法 token）返回 []，不臆造结果。
        """
        if not isinstance(query, str):
            raise ValueError("search: query must be str")
        if top_k <= 0:
            raise ValueError("search: top_k must be positive")
        tokens = lexical_tokens(query)
        if not tokens:
            return []
        scores = self.model.get_scores(tokens)
        # 兼容 (n,) 与 (1, n) 两种返回形状
        if hasattr(scores, "reshape"):
            scores = scores.reshape(-1)
        score_list = [float(s) for s in scores]
        if len(score_list) != self.n_docs:
            raise RuntimeError(f"score vector length {len(score_list)} != n_docs {self.n_docs}")
        order = sorted(range(self.n_docs), key=lambda i: (-score_list[i], self.docs_meta[i]["doc_id"]))
        out: list[dict] = []
        for rank, i in enumerate(order[: min(top_k, self.n_docs)], start=1):
            meta = self.docs_meta[i]
            out.append({
                "doc_id": meta["doc_id"],
                "title": meta.get("title", ""),
                "rank": rank,
                "score": score_list[i],
                "preview_text": meta.get("preview_text", ""),
                "is_preview": True,
            })
        return out


def load_corpus_docs(corpus_dir: str | Path) -> dict[str, dict]:
    """读取公共语料 docs.jsonl -> {doc_id: {doc_id, title, sentences(list[str], 下标=sid), n_sids}}。

    corpus_dir 指向 `public_corpus/` 本身或其上一级（自动找 `public_corpus/docs.jsonl`）。
    文档行结构见 00 §5.2。只读公共语料，不接触 private_labels。
    """
    corpus_dir = Path(corpus_dir)
    candidates = [corpus_dir / "docs.jsonl", corpus_dir / "public_corpus" / "docs.jsonl"]
    path = next((p for p in candidates if p.exists()), None)
    if path is None:
        raise FileNotFoundError(f"docs.jsonl not found under {corpus_dir} (tried {candidates})")
    out: dict[str, dict] = {}
    for row in read_jsonl(path):
        doc_id = row.get("doc_id")
        if not isinstance(doc_id, str) or not doc_id:
            raise ValueError(f"bad doc_id in {path}: {doc_id!r}")
        if doc_id in out:
            raise ValueError(f"duplicate doc_id in {path}: {doc_id!r}")
        texts = sentence_texts(row)
        out[doc_id] = {
            "doc_id": doc_id,
            "title": row.get("title", ""),
            "sentences": texts,
            "n_sids": len(texts),
        }
    return out
