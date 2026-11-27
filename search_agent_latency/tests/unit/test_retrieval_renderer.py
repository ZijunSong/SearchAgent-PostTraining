"""retrieval/renderer.py 单测：search 预览渲染、标准 read 窗口、D 抽取压缩与 expand 逐字一致。

契约依据：04 §2-§4（renderer/压缩/expand）、00 §6.1（窗口/预览/offset 口径）。
除 tokenizer 用例外测试注入轻量计数替身；至少一个用例用真实 Qwen3.8 tokenizer。
"""
from __future__ import annotations

import json

import pytest

from search_agent_latency.retrieval.renderer import (
    DEFAULT_COMPRESSION_CONFIG,
    RenderedObservation,
    render_read_extractive,
    render_read_standard,
    render_search,
    select_extractive_sentences,
)
from search_agent_latency.utils.tokens import fit_sentence_window


class FakeCounter:
    """词级计数替身（测试注入；正式计数必须真实模型 tokenizer）。"""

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
    }


def fill_sentence(i: int) -> str:
    return f"filler alpha beta gamma delta epsilon zeta eta theta {i}"


def big_doc() -> dict:
    """60 句 x 10 词 = 600 词（> compact 512，< raw 1024）；两句含查询词面。"""
    sents = [fill_sentence(i) for i in range(60)]
    sents[7] = "quantum tunneling discovered by team near the old mill today"
    sents[20] = "quantum tunneling discovered again in the deep laboratory caves today"
    assert all(len(s.split()) == 10 for s in sents)
    return make_doc("d_big", "BigDoc", sents)


BIG_CFG = {"raw_read_body_budget": 1024, "compact_read_body_budget": 512}


# ---------------------------------------------------------------------------
# search 渲染
# ---------------------------------------------------------------------------

def test_render_search_marks_preview_and_no_fragments() -> None:
    results = [
        {"doc_id": "d_1", "title": "Alpha", "rank": 1, "score": 2.5, "preview_text": "alpha beta gamma"},
        {"doc_id": "d_2", "title": "Beta", "rank": 2, "score": 1.5, "preview_text": "delta epsilon"},
    ]
    obs = render_search(results, FakeCounter(), query="alpha beta")
    assert isinstance(obs, RenderedObservation)
    payload = json.loads(obs.payload)
    assert payload["query"] == "alpha beta"
    assert [r["rank"] for r in payload["results"]] == [1, 2]
    for row, src in zip(payload["results"], results):
        assert row["doc_id"] == src["doc_id"] and row["title"] == src["title"]
        assert row["preview_text"] == src["preview_text"]
        assert row["is_preview"] is True                      # 标注为 preview
    assert "not complete-sentence evidence" in payload["preview_note"]
    assert obs.fragments == []                                # 预览不计完整句证据
    assert obs.raw_tokens == obs.visible_tokens == 3 + 2
    assert obs.compression_meta["preview_is_evidence"] is False


def test_render_search_rejects_preview_compression() -> None:
    with pytest.raises(NotImplementedError):
        render_search([], FakeCounter(), compress_search_preview=True)


# ---------------------------------------------------------------------------
# read 标准窗口
# ---------------------------------------------------------------------------

def test_render_read_standard_matches_fit_sentence_window() -> None:
    doc = big_doc()
    counter = FakeCounter()
    obs = render_read_standard(doc, 0, 0, counter, max_tokens=1024)
    texts = [s["text"] for s in doc["sentences"]]
    window = fit_sentence_window(counter, texts, 1024, 0, 0)
    payload = json.loads(obs.payload)
    assert payload["doc_id"] == "d_big" and payload["title"] == "BigDoc"
    assert payload["window_start"] == window["window_start"]
    assert payload["next_cursor"] == window["next_cursor"]
    assert payload["sentences"] == [
        {
            "sid": s["sid"],
            "text": s["text"],
            "start_offset": s["start_offset"],
            "end_offset": s["end_offset"],
            "is_complete": s["is_complete"],
        }
        for s in window["sentences"]
    ]
    assert obs.raw_tokens == obs.visible_tokens == window["token_count"]
    assert obs.fragments == [
        {"sid": s["sid"], "start_offset": s["start_offset"], "end_offset": s["end_offset"]}
        for s in window["sentences"]
    ]
    assert obs.compression_meta["mode"] == "standard"


# ---------------------------------------------------------------------------
# D 抽取压缩
# ---------------------------------------------------------------------------

def test_extractive_small_window_passthrough() -> None:
    doc = make_doc("d_small", "Small", [fill_sentence(i) for i in range(10)])  # 100 词 <= 512
    counter = FakeCounter()
    std = render_read_standard(doc, 0, 0, counter)
    obs = render_read_extractive(doc, 0, 0, counter, compression_config=BIG_CFG)
    assert obs.payload == std.payload                          # 原样返回（逐字）
    assert obs.compression_meta["passthrough_reason"] == "window_within_compact_budget"
    assert obs.compression_meta["compression_fallback_reason"] is None


def test_extractive_expand_identical_to_standard() -> None:
    doc = big_doc()
    counter = FakeCounter()
    std = render_read_standard(doc, 0, 0, counter)
    obs = render_read_extractive(doc, 0, 0, counter, compression_config=BIG_CFG, expand=True)
    assert obs.payload == std.payload                          # expand=true 逐字一致
    assert obs.raw_tokens == std.raw_tokens
    assert obs.visible_tokens == std.visible_tokens
    assert obs.fragments == std.fragments
    # 同游标续读的 expand 同样一致
    std2 = render_read_standard(doc, 3, 0, counter)
    obs2 = render_read_extractive(doc, 3, 0, counter, compression_config=BIG_CFG, expand=True)
    assert obs2.payload == std2.payload


def test_extractive_selects_relevant_keeps_order_and_text() -> None:
    doc = big_doc()
    counter = FakeCounter()
    obs = render_read_extractive(
        doc, 0, 0, counter,
        public_question="quantum tunneling discovered in which year",
        originating_search_query="quantum tunneling discovered",
        compression_config=BIG_CFG,
    )
    assert obs.compression_meta["mode"] == "extractive_sentences"
    assert obs.compression_meta["compression_fallback_reason"] is None
    assert obs.raw_tokens == 600
    assert obs.visible_tokens <= 512                            # 紧凑预算按 tokenizer 计数
    payload = json.loads(obs.payload)
    sents = payload["sentences"]
    sids = [s["sid"] for s in sents]
    assert sids == sorted(sids)                                 # 原文 sid 顺序
    assert len(sids) == len(set(sids))
    assert 0 in sids                                            # preserve_first_sentence
    for hit in (6, 7, 8, 19, 20, 21):
        assert hit in sids                                      # 高分句 + 邻句
    for s in sents:
        original = doc["sentences"][s["sid"]]["text"]
        assert s["text"] == original                            # 不改写原文
        assert s["start_offset"] == 0 and s["end_offset"] == len(original)
        assert s["is_complete"] is True
    assert payload["mode"] == "extractive_sentences"
    assert payload["expand_hint"]
    # omitted_sid_ranges 覆盖被丢弃 sid，且与选中集合不相交
    omitted = set()
    for a, b in payload["omitted_sid_ranges"]:
        omitted.update(range(a, b + 1))
    assert omitted.isdisjoint(set(sids))
    assert omitted | set(sids) == set(range(60))
    # fragments 只含实际返回原文片段
    assert [f["sid"] for f in obs.fragments] == sids


def test_extractive_dedupe_already_visible_sentences() -> None:
    doc = big_doc()
    counter = FakeCounter()
    visible = {("d_big", 0), ("d_big", 7)}
    obs = render_read_extractive(
        doc, 0, 0, counter,
        public_question="quantum tunneling discovered",
        originating_search_query="quantum tunneling discovered",
        compression_config=BIG_CFG,
        visible_pairs=visible,
    )
    payload = json.loads(obs.payload)
    by_sid = {s["sid"]: s for s in payload["sentences"]}
    assert by_sid[0]["repeated"] is True and by_sid[7]["repeated"] is True
    assert by_sid[0]["text"] != doc["sentences"][0]["text"]      # 短引用，不是原文
    assert obs.compression_meta["repeated_sids"] == [0, 7]
    assert 0 not in [f["sid"] for f in obs.fragments]            # 引用不登记新片段
    assert 7 not in [f["sid"] for f in obs.fragments]

    # 关闭去重：原文完整回传
    cfg = dict(BIG_CFG, deduplicate_already_visible_sentences=False)
    obs2 = render_read_extractive(
        doc, 0, 0, counter,
        public_question="quantum tunneling discovered",
        originating_search_query="quantum tunneling discovered",
        compression_config=cfg,
        visible_pairs=visible,
    )
    by_sid2 = {s["sid"]: s for s in json.loads(obs2.payload)["sentences"]}
    assert by_sid2[7]["text"] == doc["sentences"][7]["text"]
    assert obs2.compression_meta["repeated_sids"] == []


def test_extractive_fallback_oversized_sentence_fragment() -> None:
    """超长单句（整句 > raw 预算）被窗口截断 -> 直接回退标准窗口。"""
    doc = make_doc("d_long", "Long", [" ".join(f"word{i:03d}" for i in range(150))])
    counter = FakeCounter()
    cfg = {"raw_read_body_budget": 100, "compact_read_body_budget": 50}
    std = render_read_standard(doc, 0, 0, counter, max_tokens=100)
    obs = render_read_extractive(
        doc, 0, 0, counter,
        public_question="word010",
        originating_search_query="word010",
        compression_config=cfg,
    )
    assert obs.compression_meta["compression_fallback_reason"] == "oversized_sentence_fragment"
    assert obs.payload == std.payload                           # 回退 = 标准窗口逐字一致
    assert obs.fragments == std.fragments


def test_extractive_fallback_not_shorter_than_standard() -> None:
    """窗口仅略超紧凑预算时，抽取+元数据不比标准返回短 -> 回退标准返回。"""
    doc = make_doc("d_tiny", "Tiny", [fill_sentence(i) for i in range(52)])  # 520 词 > 512
    counter = FakeCounter()
    std = render_read_standard(doc, 0, 0, counter)
    obs = render_read_extractive(doc, 0, 0, counter, compression_config=BIG_CFG)
    assert obs.compression_meta["compression_fallback_reason"] == "not_shorter_than_standard"
    assert obs.payload == std.payload


def test_extractive_select_contract_on_window() -> None:
    """select_extractive_sentences 可直接吃 server /read 同构窗口（供 transforms/compress 复用）。"""
    doc = big_doc()
    counter = FakeCounter()
    std = render_read_standard(doc, 0, 0, counter)
    window = {
        "doc_id": "d_big",
        "title": "BigDoc",
        "window_start": {"sid": 0, "offset": 0},
        "next_cursor": None,
        "sentences": json.loads(std.payload)["sentences"],
        "token_count": std.raw_tokens,
    }
    obs = select_extractive_sentences(window, "quantum tunneling discovered", "quantum tunneling", BIG_CFG, counter)
    assert obs.compression_meta["mode"] == "extractive_sentences"
    assert obs.visible_tokens <= 512
    # oversized_sids=None 时保守：部分句片段一律回退
    partial = dict(window, sentences=[dict(window["sentences"][0], is_complete=False, end_offset=3)])
    obs2 = select_extractive_sentences(partial, "", "", BIG_CFG, counter)
    assert obs2.compression_meta["compression_fallback_reason"] == "oversized_sentence_fragment"


def test_compression_config_rejects_forbidden_options() -> None:
    doc = big_doc()
    counter = FakeCounter()
    with pytest.raises(ValueError):
        render_read_extractive(doc, 0, 0, counter, compression_config={"rewrite_history": True})
    with pytest.raises(ValueError):
        render_read_extractive(doc, 0, 0, counter, compression_config={"neural_compressor": "tiny-model"})
    with pytest.raises(ValueError):
        render_read_extractive(doc, 0, 0, counter, compression_config={"mode": "llm_summary"})


def test_default_compression_config_matches_experiment_d() -> None:
    """默认压缩配置必须与 configs/experiments/D.yaml 的 compression 段一致。"""
    assert DEFAULT_COMPRESSION_CONFIG == {
        "mode": "extractive_sentences",
        "compress_search_preview": False,
        "raw_read_body_budget": 1024,
        "compact_read_body_budget": 512,
        "preserve_first_sentence": True,
        "preserve_neighbor_sentences": 1,
        "deduplicate_already_visible_sentences": True,
        "rewrite_history": False,
        "neural_compressor": None,
    }


# ---------------------------------------------------------------------------
# 真实 tokenizer（/mnt/songzijun/models/Qwen3.8-27B）
# ---------------------------------------------------------------------------

@pytest.mark.tokenizer
def test_real_tokenizer_render_counts_and_expand() -> None:
    from search_agent_latency.retrieval.index import DEFAULT_TOKENIZER_DIR
    from search_agent_latency.utils.tokens import get_token_counter

    counter = get_token_counter(DEFAULT_TOKENIZER_DIR)
    doc = make_doc("d_real", "Real", [
        "The quantum tunneling effect was observed in the laboratory on Monday.",
        "Researchers published the result and repeated the whole experiment twice.",
    ])
    std = render_read_standard(doc, 0, 0, counter)
    window = fit_sentence_window(counter, [d["text"] for d in doc["sentences"]], 1024, 0, 0)
    body = "\n".join(s["text"] for s in window["sentences"])
    print(f"[real-tokenizer] window body tokens = {counter.count(body)}, window token_count = {window['token_count']}")
    assert std.raw_tokens == window["token_count"] == std.visible_tokens
    assert std.raw_tokens > 0
    exp = render_read_extractive(doc, 0, 0, counter, expand=True)
    assert exp.payload == std.payload                           # 真实 tokenizer 下 expand 仍逐字一致
    assert counter.count("tunneling effect") > 0                # 真实 tokenizer 可用
