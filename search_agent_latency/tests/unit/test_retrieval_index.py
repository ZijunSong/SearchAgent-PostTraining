"""retrieval/index.py 单测：bm25s 索引构建/加载、tie 打破、preview 截断、哈希与语料加载。

契约依据：00 §5.2/§6.1、01 §4、docs/IMPLEMENTATION_CONTRACT.md retrieval/index。
真实 tokenizer 测试用 /mnt/songzijun/models/Qwen3.8-27B（marker: tokenizer）。
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

pytest.importorskip("bm25s")      # 检索服务环境（/opt/search-agent-latency/retrieval-env）

from search_agent_latency.retrieval import index as rindex
from search_agent_latency.retrieval.index import (
    BM25Index,
    build_index,
    doc_body_text,
    doc_index_text,
    lexical_tokens,
    load_corpus_docs,
    sentence_texts,
    truncate_preview,
)


class FakeCounter:
    """词级计数替身（仅测试注入；正式计数必须真实模型 tokenizer）。"""

    def count(self, text: str) -> int:
        return len(text.split())

    def encode(self, text: str) -> list[int]:
        return list(range(len(text.split())))

    def decode(self, ids: list[int]) -> str:
        raise RuntimeError("fake counter cannot decode")


def make_doc(doc_id: str, title: str, sent_texts: list[str]) -> dict:
    return {
        "doc_id": doc_id,
        "title": title,
        "sentences": [{"sid": i, "text": t} for i, t in enumerate(sent_texts)],
        "source_dataset": "hotpotqa",
        "content_sha256": "x",
    }


def fill_sentence(i: int) -> str:
    return f"filler alpha beta gamma delta epsilon zeta eta theta {i}"


# ---------------------------------------------------------------------------
# 词法规范化与文档文本
# ---------------------------------------------------------------------------

def test_lexical_tokens_normalization() -> None:
    assert lexical_tokens("Hello, World! Qwen3.8-27B") == ["hello", "world", "qwen3", "27b"]
    assert lexical_tokens("a b cd") == ["cd"]  # (?u)\b\w\w+\b：单字符不计
    assert lexical_tokens("") == []


def test_sentence_texts_requires_contiguous_sids() -> None:
    doc = make_doc("d_x", "T", ["one", "two"])
    assert sentence_texts(doc) == ["one", "two"]
    bad = {"doc_id": "d_y", "title": "T", "sentences": [{"sid": 0, "text": "a"}, {"sid": 2, "text": "b"}]}
    with pytest.raises(ValueError):
        sentence_texts(bad)
    dup = {"doc_id": "d_z", "title": "T", "sentences": [{"sid": 0, "text": "a"}, {"sid": 0, "text": "b"}]}
    with pytest.raises(ValueError):
        sentence_texts(dup)


def test_doc_text_helpers() -> None:
    doc = make_doc("d_x", "Title A", ["s0 text", "s1 text"])
    assert doc_body_text(doc) == "s0 text s1 text"
    assert doc_index_text(doc).startswith("Title A\n")


# ---------------------------------------------------------------------------
# 构建 / 加载 / 检索
# ---------------------------------------------------------------------------

def test_build_load_search_ranks_and_tie_break(tmp_path: Path) -> None:
    docs = [
        make_doc("d_02", "Beta", ["the quantum tunneling effect was observed in the laboratory"]),
        make_doc("d_01", "Alpha", ["the quantum tunneling effect was observed in the laboratory"]),
        make_doc("d_03", "Gamma", ["gardening tips for roses and tulips in the garden"]),
    ]
    manifest = build_index(docs, tmp_path / "idx", counter=FakeCounter())
    assert manifest["n_docs"] == 3
    assert manifest["bm25"]["k1"] == 1.5 and manifest["bm25"]["b"] == 0.75
    assert manifest["preview_is_evidence"] is False

    idx = BM25Index.load(tmp_path / "idx")
    results = idx.search("quantum tunneling laboratory", top_k=3)
    assert [r["doc_id"] for r in results] == ["d_01", "d_02", "d_03"]  # tie 用 doc_id 升序打破
    assert [r["rank"] for r in results] == [1, 2, 3]
    assert results[0]["score"] == results[1]["score"] > results[2]["score"]  # 正文相同 -> 得分 tie
    for r in results:
        assert set(("doc_id", "title", "rank", "score", "preview_text")) <= set(r)
        assert r["is_preview"] is True
    assert idx.corpus_hash == manifest["corpus_hash"]
    assert idx.index_hash == manifest["index_hash"]
    assert idx.bm25_params["k1"] == 1.5 and idx.bm25_params["b"] == 0.75
    assert idx.n_docs == 3
    # top_k 截断
    assert len(idx.search("quantum tunneling laboratory", top_k=1)) == 1


def test_search_relevant_doc_first_and_empty_query(tmp_path: Path) -> None:
    docs = [
        make_doc("d_a", "Roses", ["roses tulips garden soil water sunlight"]),
        make_doc("d_b", "Physics", ["quantum entanglement experiment laboratory result published"]),
    ]
    build_index(docs, tmp_path / "idx", counter=FakeCounter())
    idx = BM25Index.load(tmp_path / "idx")
    res = idx.search("laboratory experiment quantum", top_k=5)
    assert res[0]["doc_id"] == "d_b"
    # 无词法 token 的空查询不臆造结果
    assert idx.search("!!! ...", top_k=5) == []
    # OOV 查询：全员 0 分，tie 用 doc_id 打破（确定性）
    oov = idx.search("zzzz yyyy", top_k=5)
    assert [r["doc_id"] for r in oov] == ["d_a", "d_b"]
    assert all(r["score"] == 0.0 for r in oov)


def test_preview_is_prefix_and_within_budget(tmp_path: Path) -> None:
    body_words = [f"w{i:03d}" for i in range(300)]
    docs = [make_doc("d_long", "Long", [" ".join(body_words)])]
    build_index(docs, tmp_path / "idx", counter=FakeCounter())
    idx = BM25Index.load(tmp_path / "idx")
    preview = idx.search("anything here", top_k=1)[0]["preview_text"]
    body = doc_body_text(docs[0])
    assert body.startswith(preview)                     # 文档开头原文前缀
    assert FakeCounter().count(preview) <= 128          # <=128 tokenizer tokens
    assert FakeCounter().count(preview) == 128          # 尽量长：词级计数下应正好取满


def test_truncate_preview_exact_prefix() -> None:
    text = " ".join(f"tok{i}" for i in range(50))
    out = truncate_preview(FakeCounter(), text, 10)
    assert out == " ".join(f"tok{i}" for i in range(10))
    assert text.startswith(out)


def test_hashes_deterministic_and_manifest_files(tmp_path: Path) -> None:
    docs = [
        make_doc("d_01", "Alpha", ["one two three"]),
        make_doc("d_02", "Beta", ["four five six"]),
    ]
    m1 = build_index(docs, tmp_path / "i1", counter=FakeCounter())
    m2 = build_index(docs, tmp_path / "i2", counter=FakeCounter())
    assert m1["corpus_hash"] == m2["corpus_hash"]
    assert m1["index_hash"] == m2["index_hash"]      # 索引产物逐字节确定
    assert m1["corpus_hash"] and m1["index_hash"]
    assert m1["index_files"] and m2["index_files"]
    # manifest 不参与 index_hash 自身
    assert rindex.MANIFEST_NAME not in m1["index_files"]


def test_load_rejects_corrupted_manifest_params(tmp_path: Path) -> None:
    docs = [make_doc("d_01", "Alpha", ["one two three"])]
    build_index(docs, tmp_path / "idx", counter=FakeCounter())
    mp = tmp_path / "idx" / rindex.MANIFEST_NAME
    manifest = json.loads(mp.read_text(encoding="utf-8"))
    manifest["bm25"]["k1"] = 9.9
    mp.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(RuntimeError, match="k1"):
        BM25Index.load(tmp_path / "idx")


def test_build_index_validates_inputs(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        build_index([], tmp_path / "idx", counter=FakeCounter())
    with pytest.raises(ValueError):
        build_index([make_doc("d_1", "A", ["x"]), make_doc("d_1", "B", ["y"])], tmp_path / "idx2",
                    counter=FakeCounter())


def test_load_corpus_docs(tmp_path: Path) -> None:
    corpus_root = tmp_path / "corpus"
    pub = corpus_root / "public_corpus"
    pub.mkdir(parents=True)
    rows = [
        make_doc("d_01", "Alpha", ["a one", "a two"]),
        make_doc("d_02", "Beta", ["b one"]),
    ]
    with open(pub / "docs.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    docs = load_corpus_docs(corpus_root)          # 也支持指向上一级
    assert set(docs) == {"d_01", "d_02"}
    assert docs["d_01"]["sentences"] == ["a one", "a two"]
    assert docs["d_02"]["n_sids"] == 1
    assert load_corpus_docs(pub)["d_01"]["title"] == "Alpha"
    with pytest.raises(FileNotFoundError):
        load_corpus_docs(tmp_path / "empty")


# ---------------------------------------------------------------------------
# 真实 tokenizer（/mnt/songzijun/models/Qwen3.8-27B）
# ---------------------------------------------------------------------------

@pytest.mark.tokenizer
def test_real_tokenizer_preview_and_counts(tmp_path: Path) -> None:
    from search_agent_latency.utils.tokens import get_token_counter

    counter = get_token_counter(rindex.DEFAULT_TOKENIZER_DIR)
    sample = "Qwen3.8-27B tokenizer counts real model tokens, not Python words."
    n = counter.count(sample)
    print(f"[real-tokenizer] {sample!r} -> {n} tokens")
    assert n == len(counter.encode(sample))          # count/encode 口径一致
    assert n > 0 and n < 20

    body = " ".join("the quick brown fox jumps over the lazy dog again and again".split() * 40)
    docs = [make_doc("d_real", "Real", [body])]
    build_index(docs, tmp_path / "idx", counter=counter)   # build 也走真实 tokenizer
    idx = BM25Index.load(tmp_path / "idx")
    preview = idx.search("quick brown fox", top_k=1)[0]["preview_text"]
    n_preview = counter.count(preview)
    print(f"[real-tokenizer] preview tokens = {n_preview}, body tokens = {counter.count(body)}")
    assert 0 < n_preview <= 128                       # <=128 tokenizer tokens
    assert body.startswith(preview)                   # 文档开头原文
