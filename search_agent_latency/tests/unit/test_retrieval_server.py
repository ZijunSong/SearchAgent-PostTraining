"""retrieval/server.py 单测：/healthz /version /search /read（fastapi.testclient）。

契约依据：01 §4（检索服务与 episode 状态）、00 §6.1（top_k=5 / unknown_doc_id / 窗口语义）。
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

pytest.importorskip("bm25s")      # 检索服务环境（/opt/search-agent-latency/retrieval-env）
pytest.importorskip("fastapi")

from search_agent_latency.retrieval.index import build_index
from search_agent_latency.retrieval.server import create_app


class FakeCounter:
    """词级计数替身（测试注入；正式计数用真实模型 tokenizer）。"""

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


DOCS = [
    make_doc("d_01", "Tunneling", [
        "the quantum tunneling effect was observed",
        "researchers published the laboratory result today",
        "the apparatus used a very thin barrier",
        "temperatures stayed near absolute zero",
        "the team repeated the experiment twice",
    ]),
    make_doc("d_02", "Gardening", [
        "roses need sunlight and water",
        "tulips bloom in the spring",
    ]),
    make_doc("d_03", "History", [
        "the bridge was built in the old century",
        "the town grew near the river",
    ]),
]


@pytest.fixture()
def app_env(tmp_path: Path):
    """建索引 + 语料 + app（FakeCounter 注入；线程池小一点便于测试）。"""
    corpus_root = tmp_path / "corpus"
    pub = corpus_root / "public_corpus"
    pub.mkdir(parents=True)
    with open(pub / "docs.jsonl", "w", encoding="utf-8") as f:
        for d in DOCS:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    index_dir = tmp_path / "idx"
    build_index(list(DOCS), index_dir, counter=FakeCounter())
    cfg = {
        "retrieval": {"server": {"threadpool_size": 2}},
        "protocol": {"read_window_max_tokens": 1024},
    }
    app = create_app(index_dir, corpus_root, cfg, counter=FakeCounter())
    from fastapi.testclient import TestClient

    with TestClient(app) as client:
        yield client, index_dir


# ---------------------------------------------------------------------------
# /healthz /version
# ---------------------------------------------------------------------------

def test_healthz_and_version(app_env) -> None:
    client, _ = app_env
    r = client.get("/healthz")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"
    assert r.json()["n_docs"] == 3

    v = client.get("/version").json()
    assert v["service_version"]
    assert v["corpus_hash"] and v["index_hash"]           # corpus/index hashes
    assert v["bm25"]["k1"] == 1.5 and v["bm25"]["b"] == 0.75
    assert v["bm25"]["method"]
    assert v["offset_unit"] == "unicode_codepoint"


# ---------------------------------------------------------------------------
# /search
# ---------------------------------------------------------------------------

def test_search_ranked_and_top_k_fixed(app_env) -> None:
    client, _ = app_env
    r = client.post("/search", json={"query": "quantum tunneling laboratory"})
    assert r.status_code == 200
    body = r.json()
    assert body["top_k"] == 5
    results = body["results"]
    assert results[0]["doc_id"] == "d_01"
    assert [x["rank"] for x in results] == list(range(1, len(results) + 1))
    assert all(x["is_preview"] for x in results)

    # 00 §6.1：top_k 运行时必须为 5，禁止组间改变召回深度
    bad = client.post("/search", json={"query": "x y", "top_k": 3})
    assert bad.status_code == 400
    assert bad.json()["error"]["code"] == "invalid_arguments"

    noq = client.post("/search", json={"top_k": 5})
    assert noq.status_code == 400
    assert noq.json()["error"]["code"] == "invalid_arguments"


# ---------------------------------------------------------------------------
# /read
# ---------------------------------------------------------------------------

def test_read_window_fields_and_pagination(app_env) -> None:
    client, _ = app_env
    r = client.post("/read", json={"doc_id": "d_01", "start_sid": 0, "start_offset": 0})
    assert r.status_code == 200
    w = r.json()
    assert w["doc_id"] == "d_01" and w["title"] == "Tunneling"
    assert w["window_start"] == {"sid": 0, "offset": 0}
    assert w["mode"] == "standard"
    texts = [s["text"] for s in w["sentences"]]
    assert texts[0] == "the quantum tunneling effect was observed"
    for s in w["sentences"]:
        assert set(("sid", "text", "start_offset", "end_offset", "is_complete")) <= set(s)
        assert s["start_offset"] == 0 and s["end_offset"] == len(s["text"])
        assert s["is_complete"] is True
    assert w["next_cursor"] is None     # 5 短句一次读完
    assert w["token_count"] > 0


def test_read_pagination_no_loss_no_overlap(tmp_path: Path) -> None:
    """小预算窗口翻页：按 (sid,offset) 拼回原文，保证不丢字、不重叠、不重新断句。"""
    corpus_root = tmp_path / "corpus"
    pub = corpus_root / "public_corpus"
    pub.mkdir(parents=True)
    doc = make_doc("d_page", "Paged", [
        "the quantum tunneling effect was observed",
        "researchers published the laboratory result today",
        "the apparatus used a very thin barrier",
    ])
    with open(pub / "docs.jsonl", "w", encoding="utf-8") as f:
        f.write(json.dumps(doc, ensure_ascii=False) + "\n")
    index_dir = tmp_path / "idx"
    build_index([doc], index_dir, counter=FakeCounter())
    cfg = {"protocol": {"read_window_max_tokens": 8}, "retrieval": {"server": {"threadpool_size": 2}}}
    app = create_app(index_dir, corpus_root, cfg, counter=FakeCounter())
    from fastapi.testclient import TestClient

    with TestClient(app) as client:
        cursor = {"sid": 0, "offset": 0}
        pieces: dict[int, list[tuple[int, int, str]]] = {}
        for _ in range(10):  # 上限防死循环
            r = client.post("/read", json={
                "doc_id": "d_page",
                "start_sid": cursor["sid"],
                "start_offset": cursor["offset"],
                "expand": False,
            })
            assert r.status_code == 200
            w = r.json()
            assert w["window_start"] == cursor
            for s in w["sentences"]:
                pieces.setdefault(s["sid"], []).append((s["start_offset"], s["end_offset"], s["text"]))
            if w["next_cursor"] is None:
                break
            cursor = w["next_cursor"]
        else:
            pytest.fail("pagination did not terminate")
    # 拼回原文：每个 sid 的区间连续覆盖 [0, len)，文本与原句逐字一致
    for sid, sent in enumerate(doc["sentences"]):
        intervals = sorted(pieces[sid])
        assert intervals[0][0] == 0
        assert intervals[-1][1] == len(sent["text"])
        acc = ""
        for start, end, text in intervals:
            assert start == len(acc)                    # 不重叠、不丢字
            acc += text
        assert acc == sent["text"]                      # 不重新断句、不改写


def test_read_unknown_doc_id_structured_no_auto_search(app_env) -> None:
    client, _ = app_env
    r = client.post("/read", json={"doc_id": "d_not_discovered", "start_sid": 0})
    assert r.status_code == 404
    body = r.json()
    assert body["error"]["code"] == "unknown_doc_id"
    assert "results" not in body            # 绝不自动 search
    assert "sentences" not in body


def test_read_expand_identical_to_standard(app_env) -> None:
    client, _ = app_env
    a = client.post("/read", json={"doc_id": "d_01", "start_sid": 1, "start_offset": 0, "expand": False})
    b = client.post("/read", json={"doc_id": "d_01", "start_sid": 1, "start_offset": 0, "expand": True})
    assert a.status_code == 200 and b.status_code == 200
    assert a.text == b.text                  # expand=true 与 standard 逐字一致
    ja, jb = a.json(), b.json()
    assert ja["sentences"] == jb["sentences"]
    assert ja["window_start"] == jb["window_start"] == {"sid": 1, "offset": 0}


def test_read_invalid_cursor(app_env) -> None:
    client, _ = app_env
    r = client.post("/read", json={"doc_id": "d_01", "start_sid": 99})
    assert r.status_code == 400
    assert r.json()["error"]["code"] == "invalid_cursor"
    neg = client.post("/read", json={"doc_id": "d_01", "start_sid": 0, "start_offset": -1})
    assert neg.status_code == 400
    assert neg.json()["error"]["code"] in ("invalid_cursor", "invalid_arguments")
    bad = client.post("/read", json={"doc_id": "d_01", "start_sid": "0"})
    assert bad.status_code == 400
    assert bad.json()["error"]["code"] == "invalid_arguments"


def test_read_explicit_offset_resume(app_env) -> None:
    """start_offset 为 Unicode code-point：从句中间续读不丢字。"""
    client, _ = app_env
    full = client.post("/read", json={"doc_id": "d_02", "start_sid": 0, "start_offset": 0}).json()
    s0 = full["sentences"][0]
    offset = 6                                    # 跳过 "roses "
    part = client.post("/read", json={"doc_id": "d_02", "start_sid": 0, "start_offset": offset}).json()
    assert part["window_start"] == {"sid": 0, "offset": offset}
    piece = part["sentences"][0]
    assert piece["text"] == s0["text"][offset:]   # 原文字符区间，不丢字
    assert piece["is_complete"] is False
    assert piece["start_offset"] == offset and piece["end_offset"] == len(s0["text"])
