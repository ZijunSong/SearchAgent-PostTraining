"""统一质量奖励 R_Q 测试（01 §7.2）。"""
from __future__ import annotations

import pytest

from search_agent_latency.protocols.visibility import VisibilityState
from search_agent_latency.training.reward import (GoldLabel, LabelStore, RewardConfig,
                                                  compute_reward, compute_reward_from_final_text)


def _gold(answer="Paris", sp=None, docs=None):
    sp = sp or [("Doc A", 0)]
    docs = docs or [{
        "doc_id": "d_a",
        "title": "Doc A",
        "aliases": ["hotpot:1"],
        "sentences": [{"sid": 0, "text": "The capital is Paris."}],
    }]
    return GoldLabel.from_dict({
        "query_id": "hotpot:1",
        "answer": answer,
        "supporting_facts": [{"title": t, "sent_id": s} for t, s in sp],
        "docs": docs,
    })


def _vis(pairs, discovered=None):
    v = VisibilityState()
    for doc_id, sid in pairs:
        v.discovered_docs.add(doc_id)
        v.visible_sentences.add((doc_id, sid))
    for d in discovered or []:
        v.discovered_docs.add(d)
    return v


def test_perfect_answer_and_citations():
    gold = _gold()
    vis = _vis([("d_a", 0)])
    out = compute_reward("Paris", [("d_a", 0)], gold, vis)
    assert out.reward == pytest.approx(0.6 * 1.0 + 0.4 * 1.0)
    assert out.v == 1


def test_answer_correct_without_evidence_no_support_score():
    gold = _gold()
    vis = _vis([])   # 引用不可见
    out = compute_reward("Paris", [("d_a", 0)], gold, vis)
    assert out.v == 0
    assert out.reward == 0.0


def test_invisible_citation_zero():
    gold = _gold()
    vis = _vis([], discovered=["d_a"])
    out = compute_reward("Paris", [("d_a", 0)], gold, vis)
    assert out.v == 0


def test_refusal_zero():
    gold = _gold()
    vis = _vis([("d_a", 0)])
    out = compute_reward("", [], gold, vis)
    assert out.reward == 0.0
    assert out.is_refusal is True


def test_malformed_final_json_zero():
    gold = _gold()
    vis = _vis([("d_a", 0)])
    out = compute_reward(None, [], gold, vis)   # None = 协议失败
    assert out.reward == 0.0 and out.v == 0


def test_same_title_sid_different_sentence_no_score():
    """同标题同 sid、不同原句（内容哈希不符）不得支持分。"""
    gold = _gold(docs=[
        {"doc_id": "d_real", "title": "Doc A", "aliases": [],
         "sentences": [{"sid": 0, "text": "The capital is Paris."}]},
        {"doc_id": "d_fake", "title": "Doc A", "aliases": [],
         "sentences": [{"sid": 0, "text": "Totally different sentence."}]},
    ])
    vis = _vis([("d_fake", 0)])
    out = compute_reward("Paris", [("d_fake", 0)], gold, vis)
    assert out.f1_support == 0.0 or out.support_precision == 0.0
    assert out.grounded_success is False


def test_support_precision_boundary_08():
    """support precision >=0.8 才算 grounded；4 预测 3 命中 = 0.75 -> 不算。"""
    gold = _gold(sp=[("Doc A", 0), ("Doc A", 1)], docs=[
        {"doc_id": "d_a", "title": "Doc A", "aliases": [],
         "sentences": [{"sid": 0, "text": "s0"}, {"sid": 1, "text": "s1"}]},
        {"doc_id": "d_b", "title": "Doc B", "aliases": [],
         "sentences": [{"sid": 0, "text": "s0"}, {"sid": 1, "text": "s1"}]},
    ])
    vis = _vis([("d_a", 0), ("d_a", 1), ("d_b", 0), ("d_b", 1)])
    pairs = [("d_a", 0), ("d_a", 1), ("d_b", 0)]   # 3 预测 2 命中 = 0.667
    out = compute_reward("Paris", pairs, gold, vis)
    assert out.support_recall == 1.0
    assert out.support_precision == pytest.approx(2 / 3)
    assert out.grounded_success is False
    # 奖励仍按公式给 support F1 分量（V=1、引用可见）；FP 计入 F1
    assert out.v == 1
    assert out.reward == pytest.approx(0.6 + 0.4 * (2 * (2 / 3) * 1 / (2 / 3 + 1)))


def test_label_key_resolution():
    gold = _gold()
    store = LabelStore.from_rows([gold.__dict__] if False else [{
        "query_id": "hotpot:1", "answer": "Paris",
        "supporting_facts": [{"title": "Doc A", "sent_id": 0}],
        "docs": [{"doc_id": "d_a", "title": "Doc A", "aliases": [],
                  "sentences": [{"sid": 0, "text": "The capital is Paris."}]}],
    }])
    got = store.resolve_ground_truth("label-key:hotpot:1")
    assert got.answer == "Paris"
    vis = _vis([("d_a", 0)])
    out = compute_reward("Paris", [("d_a", 0)], got, vis)
    assert out.reward == pytest.approx(1.0)


def test_records_only_metrics_not_in_reward():
    gold = _gold()
    vis = _vis([("d_a", 0)])
    out = compute_reward("Paris", [("d_a", 0)], gold, vis,
                         tool_calls=[
                             {"name": "search", "arguments": {"query": "a"}},
                             {"name": "search", "arguments": {"query": "a"}},
                             {"name": "search", "arguments": {"query": "b"}},
                         ],
                         latency_s=3.0)
    assert out.reward == pytest.approx(1.0)   # 时延/重复率不入 reward
    assert out.latency_s == 3.0               # 只记录
    assert out.duplicate_call_rate == pytest.approx(1 / 3)   # 只记录


def test_compute_from_final_text():
    gold = _gold()
    vis = _vis([("d_a", 0)])
    text = '{"answer":"Paris","citations":[{"doc_id":"d_a","sentence_ids":[0]}]}'
    out = compute_reward_from_final_text(text, gold, vis)
    assert out.reward == pytest.approx(1.0)
