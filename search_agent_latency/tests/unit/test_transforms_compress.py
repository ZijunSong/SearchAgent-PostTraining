"""transforms/compress.py 单测（04 §2-§5）：确定性抽取、预算、回退、上下文内去重、
expand 与 standard 逐字一致。委托 retrieval.renderer.select_extractive_sentences 的单一实现。
"""
from __future__ import annotations

import json

import pytest

from search_agent_latency.protocols.visibility import VisibilityState
from search_agent_latency.retrieval.renderer import (render_read_standard,
                                                     render_standard_window)
from search_agent_latency.transforms import compress as D
from search_agent_latency.transforms.compress import (render_expand, render_observation,
                                                      visible_pairs_from_state)


class FakeCounter:
    def count(self, text: str) -> int:
        return len(str(text).split())

    def encode(self, text: str) -> list[int]:
        return list(range(len(str(text).split())))

    def decode(self, ids: list[int]) -> str:
        raise RuntimeError("fake counter cannot decode")


COUNTER = FakeCounter()
CFG = {"raw_read_body_budget": 1024, "compact_read_body_budget": 512}


def fill_sentence(i: int) -> str:
    return f"filler alpha beta gamma delta epsilon zeta eta theta {i}"


def make_window(sent_texts: list[str], doc_id: str = "d1", title: str = "Doc1") -> dict:
    sents = []
    for sid, text in enumerate(sent_texts):
        sents.append({"sid": sid, "text": text, "start_offset": 0,
                      "end_offset": len(text), "is_complete": True})
    return {"doc_id": doc_id, "title": title,
            "window_start": {"sid": 0, "offset": 0}, "next_cursor": None,
            "sentences": sents,
            "token_count": COUNTER.count("\n".join(sent_texts))}


def big_window() -> dict:
    """60 句 x 10 词 = 600 词（> compact 512，< raw 1024）；两句含查询词面。"""
    sents = [fill_sentence(i) for i in range(60)]
    sents[7] = "quantum tunneling discovered by team near the old mill today"
    sents[20] = "quantum tunneling discovered again in the deep laboratory caves today"
    return make_window(sents)


QUESTION = "when was quantum tunneling discovered"
SEARCH_QUERY = "quantum tunneling discovery"


# ---------------------------------------------------------------------------
# 确定性与预算
# ---------------------------------------------------------------------------

def test_render_observation_deterministic():
    w = big_window()
    o1 = render_observation(w, QUESTION, SEARCH_QUERY, None, CFG, counter=COUNTER)
    o2 = render_observation(dict(w), QUESTION, SEARCH_QUERY, None, dict(CFG), counter=COUNTER)
    assert o1.payload == o2.payload
    assert o1.compression_meta == o2.compression_meta
    assert o1.fragments == o2.fragments


def test_render_observation_respects_compact_budget():
    w = big_window()
    obs = render_observation(w, QUESTION, SEARCH_QUERY, None, CFG, counter=COUNTER)
    assert obs.compression_meta["mode"] == "extractive_sentences"
    assert obs.raw_tokens == 600
    assert obs.visible_tokens <= 512
    assert obs.visible_tokens < obs.raw_tokens
    # 抽取句子为原文（不改写）且按 sid 顺序
    body = json.loads(obs.payload)
    sids = [s["sid"] for s in body["sentences"] if "start_offset" in s]
    assert sids == sorted(sids)
    for s in body["sentences"]:
        if "start_offset" in s:
            assert s["text"] == big_window()["sentences"][s["sid"]]["text"]


def test_window_within_compact_budget_passes_through():
    w = make_window([fill_sentence(i) for i in range(20)])  # 200 词 <= 512
    obs = render_observation(w, QUESTION, SEARCH_QUERY, None, CFG, counter=COUNTER)
    assert obs.payload == render_standard_window(w, COUNTER).payload
    assert obs.compression_meta.get("passthrough_reason") == "window_within_compact_budget"


# ---------------------------------------------------------------------------
# 回退
# ---------------------------------------------------------------------------

def test_oversized_sentence_fragment_falls_back_to_standard():
    w = make_window(["single " * 600])  # 单句 600 词，超 compact 预算
    w["sentences"][0]["is_complete"] = False
    obs = render_observation(w, QUESTION, SEARCH_QUERY, None, CFG, counter=COUNTER)
    assert obs.compression_meta["compression_fallback_reason"] == "oversized_sentence_fragment"
    assert obs.payload == render_standard_window(w, COUNTER).payload


def test_config_validation_rejects_forbidden_options():
    w = big_window()
    with pytest.raises(ValueError, match="rewrite_history"):
        render_observation(w, QUESTION, SEARCH_QUERY, None,
                           {**CFG, "rewrite_history": True}, counter=COUNTER)
    with pytest.raises(ValueError, match="neural_compressor"):
        render_observation(w, QUESTION, SEARCH_QUERY, None,
                           {**CFG, "neural_compressor": "some-model"}, counter=COUNTER)
    with pytest.raises(ValueError, match="mode"):
        render_observation(w, QUESTION, SEARCH_QUERY, None,
                           {**CFG, "mode": "llm_summary"}, counter=COUNTER)


# ---------------------------------------------------------------------------
# 去重（仅当前上下文已完整出现的同一 (doc_id, sid)）
# ---------------------------------------------------------------------------

def test_dedupes_only_fully_visible_pairs():
    w = big_window()
    vis = VisibilityState()
    vis.discovered_docs.add("d1")
    # sid 7：完整可见 -> 去重为短引用；sid 20：只呈现前半 -> 必须保留原文
    full7 = big_window()["sentences"][7]["text"]
    full20 = big_window()["sentences"][20]["text"]
    vis.note_read_window("d1", {7: full7, 20: full20},
                         [{"sid": 7, "start_offset": 0, "end_offset": len(full7)},
                          {"sid": 20, "start_offset": 0, "end_offset": len(full20) // 2}])
    assert vis.is_sentence_fully_visible("d1", 7)
    assert not vis.is_sentence_fully_visible("d1", 20)

    obs = render_observation(w, QUESTION, SEARCH_QUERY, vis, CFG, counter=COUNTER)
    body = json.loads(obs.payload)
    by_sid = {s["sid"]: s for s in body["sentences"]}
    assert by_sid[7].get("repeated") is True
    assert "discovered by team" not in by_sid[7]["text"]
    if 20 in by_sid:
        assert "discovered again" in by_sid[20]["text"]
    assert 7 in obs.compression_meta["repeated_sids"]
    # 被移除支持句不误记可见（fragments 不含去重句）
    assert all(f["sid"] != 7 for f in obs.fragments)


def test_visible_pairs_from_state_accepts_snapshot_dict():
    snap = {"visible_sentences": [["d1", 7], ["d1", 20]]}
    assert visible_pairs_from_state(snap) == {("d1", 7), ("d1", 20)}
    assert visible_pairs_from_state(None) == set()


# ---------------------------------------------------------------------------
# expand 逐字一致（04 §4）
# ---------------------------------------------------------------------------

def test_expand_equals_standard_verbatim():
    w = big_window()
    expanded = render_observation(w, QUESTION, SEARCH_QUERY, None, CFG,
                                  counter=COUNTER, expand=True)
    standard = render_read_standard({"doc_id": "d1", "title": "Doc1",
                                     "sentences": [
                                         {"sid": s["sid"], "text": s["text"]}
                                         for s in w["sentences"]]},
                                    0, 0, COUNTER, max_tokens=1024)
    assert expanded.payload == standard.payload
    assert expanded.payload == render_expand(w, CFG, counter=COUNTER).payload
    assert expanded.compression_meta.get("expand") is True
    assert expanded.fragments == standard.fragments


def test_expand_counts_as_real_action_metadata():
    w = big_window()
    expanded = render_expand(w, CFG, counter=COUNTER)
    # expand 的可见 token 与标准窗口一致（不省 token，只在模型主动 expand 时返回原文）
    assert expanded.visible_tokens == expanded.raw_tokens
