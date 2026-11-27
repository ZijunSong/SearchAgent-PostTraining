"""splits.py 单元测试（合成 fixtures）。

覆盖：规范化与精确/近重复分组、eval 重复排除、split_seed 确定性、
split 互斥、不足不跨 split 补齐、阈值与冲突清单落盘。
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from search_agent_latency.data import splits as splits_mod


def make_q(
    qid: str,
    question: str,
    dataset: str = "hotpotqa",
    split: str = "train",
    answerable: bool = True,
) -> dict:
    return {
        "query_id": qid,
        "dataset": dataset,
        "split": split,
        "question": question,
        "answer": "x",
        "answer_aliases": [],
        "support_level": "sentence" if dataset == "hotpotqa" else "paragraph",
        "supporting_facts": [],
        "type": None,
        "level": None,
        "answerable": answerable,
    }


LONG_BASE = (
    "alpha bravo charlie delta echo foxtrot golf hotel india juliet "
    "kilo lima mike november oscar papa quebec romeo sierra tango"
)
LONG_NEAR = (
    "alpha bravo charlie delta echo foxtrot golf hotel india juliet "
    "kilo lima mike november oscar papa quebec romeo sierra uniform"
)
# eval 重叠家族：与 LONG_BASE 词汇表完全隔离，避免链式误并组
EVAL_Q = (
    "evalfam one two three four five six seven eight nine ten "
    "eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty"
)
EVAL_Q_NEAR = EVAL_Q.replace("twenty", "twentyone")


def test_normalize_question_and_grouping():
    assert splits_mod.normalize_question("What is the capital of France?") == "what is capital of france"
    # 精确重复（大小写/标点差异）同组
    groups = splits_mod.group_near_duplicates(
        [("a", "Who wrote Dune?"), ("b", "who wrote dune!"), ("c", "Who wrote Dune")]
    )
    assert groups == [["a", "b", "c"]]

    # 近重复：20 token 中 1 个不同 -> Jaccard 19/21≈0.905 >= 0.9
    j = splits_mod.jaccard(
        splits_mod.token_set(splits_mod.normalize_question(LONG_BASE)),
        splits_mod.token_set(splits_mod.normalize_question(LONG_NEAR)),
    )
    assert j >= 0.9
    groups = splits_mod.group_near_duplicates([("a", LONG_BASE), ("b", LONG_NEAR)])
    assert groups == [["a", "b"]]

    # 不相关问题不同组
    groups = splits_mod.group_near_duplicates(
        [("a", LONG_BASE), ("b", "completely unrelated question words here")]
    )
    assert sorted(groups) == [["a"], ["b"]]


@pytest.fixture()
def question_pool() -> list[dict]:
    qs: list[dict] = []
    # 20 个互不相近的训练题（token 集合完全互斥，避免意外近重复）
    for i in range(20):
        qs.append(make_q(f"hotpot:train{i:02d}", f"uniqueq{i:02d}alpha uniqueq{i:02d}beta uniqueq{i:02d}gamma"))
    # 训练近重复对（应整组同 split，只留一个代表）
    qs.append(make_q("hotpot:dup1", LONG_BASE))
    qs.append(make_q("hotpot:dup2", LONG_NEAR))
    # 与 hotpot 官方 validation 精确重复的训练题 -> 排除
    qs.append(make_q("hotpot:overlap_exact", "What is the official validation question"))
    # 与 musique dev 近重复的训练题 -> 排除
    qs.append(make_q("hotpot:overlap_near", EVAL_Q_NEAR))
    # 官方 validation（其中一题与上面训练题重复）
    qs.append(
        make_q(
            "hotpot:val0",
            "What is the official validation question",
            "hotpotqa",
            "validation",
        )
    )
    qs.append(make_q("hotpot:val1", "another official validation question words", "hotpotqa", "validation"))
    qs.append(make_q("hotpot:val2", "yet another validation question body", "hotpotqa", "validation"))
    # musique dev：2 个 answerable + 1 个 unanswerable（后者不进 musique_eval）
    qs.append(make_q("musique:dev0", EVAL_Q, "musique", "dev"))
    qs.append(make_q("musique:dev1", "musique dev one question tokens", "musique", "dev"))
    qs.append(make_q("musique:dev2", "musique dev two question tokens", "musique", "dev", answerable=False))
    return qs


SMALL_CFG = {
    "split_seed": 20261027,
    "sft_candidates": 4,
    "rl_train": 3,
    "dev_quality": 2,
    "dev_latency": 1,
    "smoke_train": 1,
}


def test_build_splits_deterministic_disjoint_and_exclusions(question_pool: list[dict], tmp_path: Path):
    out1 = tmp_path / "splits1.json"
    out2 = tmp_path / "splits2.json"
    m1 = splits_mod.build_splits(question_pool, SMALL_CFG, out_path=out1)
    m2 = splits_mod.build_splits(question_pool, SMALL_CFG, out_path=out2)
    assert out1.exists()

    # 确定性：两次结果逐项相同（含分配顺序哈希）
    assert m1["splits"] == m2["splits"]
    assert m1["allocation"] == m2["allocation"]
    assert m1["exclusions"] == m2["exclusions"]
    assert m1["allocation"]["order_sha256"] == m2["allocation"]["order_sha256"]

    # eval 重复排除（精确 + 近重复各一条），且 eval 全量保留
    excluded = set(m1["exclusions"]["query_ids"])
    assert excluded == {"hotpot:overlap_exact", "hotpot:overlap_near"}
    assert m1["splits"]["hotpot_eval"]["query_ids"] == [
        "hotpot:val0",
        "hotpot:val1",
        "hotpot:val2",
    ]
    assert m1["splits"]["musique_eval"]["query_ids"] == ["musique:dev0", "musique:dev1"]

    # 互斥 + 不超目标 + 不含被排除/eval 题
    seen: set[str] = set()
    for name in splits_mod.SPLIT_ORDER:
        ids = m1["splits"][name]["query_ids"]
        assert len(ids) == m1["splits"][name]["actual"] <= m1["splits"][name]["target"]
        assert not (set(ids) & seen)
        seen |= set(ids)
        assert not (set(ids) & excluded)
        assert not (set(ids) & {"hotpot:val0", "hotpot:val1", "hotpot:val2", "musique:dev0", "musique:dev1"})
    # 总分配数 = 去重后训练组代表数
    total_pool = m1["dedup"]["n_train_pool"]
    assert m1["dedup"]["n_duplicates_dropped"] >= 1  # dup1/dup2 同组只留代表
    assert len(seen) == total_pool - m1["dedup"]["n_duplicates_dropped"] - m1["exclusions"]["count"] - (
        m1["allocation"]["n_train_reserve"]
    )

    # 近重复对：恰好一个代表进入分配或 reserve，另一个记为重复丢弃
    dropped = set(m1["counts"]["dropped_duplicate_query_ids"])
    assigned_or_reserve = seen | set(m1["allocation"]["train_reserve_query_ids"])
    dup_home = {"hotpot:dup1", "hotpot:dup2"} & assigned_or_reserve
    assert len(dup_home) == 1
    assert {"hotpot:dup1", "hotpot:dup2"} - dup_home <= dropped

    # 阈值固定并记录
    assert m1["dedup"]["token_jaccard_threshold"] == 0.9
    assert m1["dedup"]["char_trigram_threshold"] == 0.9
    assert "near_dup_rule" in m1["dedup"]
    assert m1["conflict_count"] >= 1  # eval 重叠进冲突清单
    assert any(c["type"] == "eval_question_overlap" for c in m1["conflicts"])


def test_insufficient_no_cross_fill(tmp_path: Path):
    qs = [make_q(f"hotpot:t{i}", f"smallpool question number {i} tokens") for i in range(5)]
    cfg = {
        "split_seed": 20261027,
        "sft_candidates": 3,
        "rl_train": 3,
        "dev_quality": 2,
        "dev_latency": 2,
        "smoke_train": 2,
    }
    m = splits_mod.build_splits(qs, cfg, out_path=tmp_path / "s.json")
    sp = m["splits"]
    assert sp["sft_candidates"]["actual"] == 3
    assert sp["rl_train"]["actual"] == 2  # 池子只剩 2 个，不从别的 split 抽
    assert sp["dev_quality"]["actual"] == 0
    assert sp["dev_latency"]["actual"] == 0
    assert sp["smoke_train"]["actual"] == 0
    assert sp["dev_quality"]["insufficient"] is True
    assert sp["sft_candidates"]["insufficient"] is False
    assigned = sum(len(sp[n]["query_ids"]) for n in splits_mod.SPLIT_ORDER)
    assert assigned == 5  # 恰好用尽池子，无跨 split 补齐也无重复


def test_near_dup_pair_never_crosses_splits(tmp_path: Path):
    qs = [
        make_q("hotpot:train0", "uniqueq0alpha uniqueq0beta uniqueq0gamma"),
        make_q("hotpot:train1", "uniqueq1alpha uniqueq1beta uniqueq1gamma"),
        make_q("hotpot:dup1", LONG_BASE),
        make_q("hotpot:dup2", LONG_NEAR),
        make_q("hotpot:train4", "uniqueq4alpha uniqueq4beta uniqueq4gamma"),
    ]
    cfg = {"split_seed": 7, "sft_candidates": 2, "rl_train": 2, "dev_quality": 1, "dev_latency": 1, "smoke_train": 1}
    m = splits_mod.build_splits(qs, cfg, out_path=tmp_path / "s.json")
    home: dict[str, str] = {}
    for name in splits_mod.SPLIT_ORDER:
        for qid in m["splits"][name]["query_ids"]:
            home[qid] = name
    # dup1/dup2 只留一个代表，另一个绝不出现在任何 split
    kept = [q for q in ("hotpot:dup1", "hotpot:dup2") if q in home]
    assert len(kept) == 1
    dropped = [q for q in ("hotpot:dup1", "hotpot:dup2") if q in m["counts"]["dropped_duplicate_query_ids"]]
    assert len(dropped) == 1
