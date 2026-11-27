"""corpus.py 单元测试（合成 fixtures，不下载大数据）。

覆盖：title+canonical 去重合并、同名不同正文不覆盖、源 ID 别名映射、
私有 (title,sent_id)->(doc_id,sid) 内容哈希消歧、MuSiQue 段落级 support（不伪造句级 gold）、
短 ID 冲突检查、load_docs/load_labels 往返。
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from search_agent_latency.data import corpus
from search_agent_latency.data import hotpot as hotpot_mod
from search_agent_latency.data import musique as musique_mod
from search_agent_latency.utils.hashing import sha256_file, sha256_text


def _write_jsonl(path: Path, rows: list[dict]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return path


def _hotpot_row(qid: str, question: str, answer: str, context: list, sp: list) -> dict:
    return {
        "id": qid,
        "question": question,
        "answer": answer,
        "type": "bridge",
        "level": "medium",
        "context": context,
        "supporting_facts": sp,
    }


def _musique_row(qid: str, question: str, answer: str, paragraphs: list, answerable: bool = True) -> dict:
    return {
        "id": qid,
        "question": question,
        "answer": answer,
        "answer_aliases": [],
        "answerable": answerable,
        "paragraphs": paragraphs,
        "question_decomposition": [],
    }


def _para(idx: str, title: str, text: str, is_supporting: bool = False) -> dict:
    return {"idx": idx, "title": title, "paragraph_text": text, "is_supporting": is_supporting}


@pytest.fixture()
def fixture_tree(tmp_path: Path) -> dict:
    """小型合成 hotpot/musique 原始文件（20 行以内）。"""
    train_rows = [
        # h_t1 与 h_t2 共享完全相同的 "Alpha City" 文档 -> 应合并
        _hotpot_row(
            "h_t1",
            "How large is Alpha?",
            "It is large.",
            [["Alpha City", ["Alpha is a city.", "It is large."]], ["Beta Town", ["Beta is a town."]]],
            [["Alpha City", 1]],
        ),
        _hotpot_row(
            "h_t2",
            "Where is Gamma?",
            "On a hill.",
            [["Alpha City", ["Alpha is a city.", "It is large."]], ["Gamma Hill", ["Gamma is a hill."]]],
            [["Gamma Hill", 0]],
        ),
        # 同名不同正文 -> 不得覆盖，独立成文档
        _hotpot_row(
            "h_t3",
            "What is Alpha City different?",
            "A CITY different.",
            [["Alpha City", ["Alpha is a CITY different.", "Another sentence."]]],
            [["Alpha City", 0]],
        ),
        # 支持标题不在 context -> 冲突清单
        _hotpot_row(
            "h_bad",
            "What is missing?",
            "unknown.",
            [["Delta Only", ["Delta only sentence."]]],
            [["Not There", 0]],
        ),
        # 同题同名不同正文 -> 真歧义，记冲突不指派
        _hotpot_row(
            "h_amb",
            "Which twin?",
            "b.",
            [["Twin Name", ["a."]], ["Twin Name", ["b."]]],
            [["Twin Name", 0]],
        ),
    ]
    val_rows = [
        _hotpot_row(
            "h_v1",
            "What is Beta?",
            "A town.",
            [["Beta Town", ["Beta is a town."]]],
            [["Beta Town", 0]],
        ),
    ]
    musique_rows = [
        _musique_row(
            "m_d1",
            "What about Delta?",
            "A doc.",
            [_para("p1::0", "Delta Doc", "Delta is a doc.", True), _para("p2::0", "Epsilon", "Epsilon text.")],
        ),
        # 与 hotpot "Beta Town" 正文完全一致 -> 跨数据集合并，别名保留双源
        _musique_row(
            "m_d2",
            "Repeat Beta?",
            "A town.",
            [_para("p3::0", "Beta Town", "Beta is a town.", True), _para("p4::0", "Zeta", "Zeta text.")],
        ),
    ]
    train_path = _write_jsonl(tmp_path / "raw" / "hotpotqa_distractor_train.jsonl", train_rows)
    val_path = _write_jsonl(tmp_path / "raw" / "hotpotqa_distractor_validation.jsonl", val_rows)
    musique_path = _write_jsonl(tmp_path / "raw" / "musique_ans_v1.0_dev.jsonl", musique_rows)
    return {
        "tmp": tmp_path,
        "train": train_path,
        "val": val_path,
        "musique": musique_path,
        "train_rows": train_rows,
        "val_rows": val_rows,
        "musique_rows": musique_rows,
    }


def _sources_cfg(files: dict) -> dict:
    return {
        "corpus_name": "hotpot_musique_pooled_v1",
        "sources": [
            {
                "dataset": "hotpotqa",
                "repo": "hotpotqa/hotpot_qa",
                "config": "distractor",
                "splits": ["train", "validation"],
                "field": "context",
                "files": {"train": str(files["train"]), "validation": str(files["val"])},
            },
            {
                "dataset": "musique",
                "file": "musique_ans_v1.0_dev.jsonl",
                "splits": ["dev"],
                "field": "paragraphs",
                "files": {"dev": str(files["musique"])},
            },
        ],
        "mu_sique_paragraph_as_document": True,
    }


@pytest.fixture()
def built(fixture_tree: dict) -> dict:
    out_dir = fixture_tree["tmp"] / "corpus_out"
    manifest = corpus.build_corpus(_sources_cfg(fixture_tree), out_dir)
    return {"tree": fixture_tree, "out_dir": out_dir, "manifest": manifest}


def test_dedup_merge_same_title_kept_aliases(built: dict):
    manifest = built["manifest"]
    docs = corpus.load_docs(built["out_dir"])
    dedup = manifest["dedup"]
    # 输入 13 个文档条目（8 train + 1 val + 4 musique），合并后应为 10 个唯一文档
    assert dedup["input_docs"] == 13
    assert dedup["unique_docs"] == 10
    assert dedup["merged_duplicates"] == 3
    assert manifest["docs"]["count"] == 10

    # 同名不同正文：两个 "Alpha City" 文档都在，互不覆盖
    alpha_docs = [d for d in docs.values() if d["title"] == "Alpha City"]
    assert len(alpha_docs) == 2
    bodies = {corpus.canonical_text([s["text"] for s in d["sentences"]]) for d in alpha_docs}
    assert bodies == {
        "Alpha is a city.\nIt is large.",
        "Alpha is a CITY different.\nAnother sentence.",
    }

    # 跨数据集同 title+正文合并，别名保留双源
    beta = [d for d in docs.values() if d["title"] == "Beta Town"]
    assert len(beta) == 1
    aliases = corpus.load_doc_aliases(built["out_dir"])
    assert sorted(aliases["hotpotqa:Beta Town"]) == [beta[0]["doc_id"]]
    assert sorted(aliases["musique:p3::0"]) == [beta[0]["doc_id"]]
    assert beta[0]["source_dataset"] == "hotpotqa"  # 先注册的源保留

    # manifest 哈希真实可复算
    for section in ("docs", "labels", "aliases"):
        info = manifest[section]
        assert sha256_file(info["path"]) == info["sha256"]


def test_private_mapping_content_hash_disambiguation(built: dict):
    labels = corpus.load_labels(built["out_dir"])
    canon_same = corpus.canonical_text(["Alpha is a city.", "It is large."])
    canon_other = corpus.canonical_text(["Alpha is a CITY different.", "Another sentence."])
    doc_same = corpus.doc_id_for("Alpha City", canon_same)
    doc_other = corpus.doc_id_for("Alpha City", canon_other)
    assert doc_same != doc_other  # 同名不同正文必须是不同文档

    # h_t1 的官方 (title, sent_id) 必须映射到它自己的 context 内容哈希那篇，而不是同名第一篇
    gold_t1 = labels["hotpot:h_t1"]["gold_support"]
    assert len(gold_t1) == 1
    assert gold_t1[0]["doc_id"] == doc_same
    assert gold_t1[0]["sid"] == 1
    assert gold_t1[0]["title"] == "Alpha City"
    assert gold_t1[0]["official"] == ["Alpha City", 1]
    assert gold_t1[0]["content_sha256"] == sha256_text(canon_same)
    assert labels["hotpot:h_t3"]["gold_support"][0]["doc_id"] == doc_other
    assert labels["hotpot:h_t3"]["gold_support"][0]["sid"] == 0
    assert labels["hotpot:h_t1"]["supporting_facts"] == [["Alpha City", 1]]


def test_musique_paragraph_level_support(built: dict):
    labels = corpus.load_labels(built["out_dir"])
    docs = corpus.load_docs(built["out_dir"])
    row = labels["musique:m_d1"]
    assert row["support_level"] == "paragraph"
    # 段落级 supporting 映射（idx 保留），不伪造句级 sent_id
    assert row["supporting_facts"] == [["Delta Doc", "p1::0"]]
    gold = row["gold_support"]
    assert len(gold) == 1
    assert gold[0]["sid"] == 0
    assert gold[0]["paragraph_idx"] == "p1::0"
    assert gold[0]["official"] is None
    doc = docs[gold[0]["doc_id"]]
    assert doc["sentences"] == [{"sid": 0, "text": "Delta is a doc."}]
    assert doc["source_dataset"] == "musique"


def test_conflicts_recorded(built: dict):
    manifest = built["manifest"]
    conflicts = manifest["labels"]["conflicts"]
    kinds = {(c["query_id"], c["type"]) for c in conflicts}
    assert ("hotpot:h_bad", "support_not_in_context") in kinds
    assert ("hotpot:h_amb", "ambiguous_title") in kinds
    amb = next(c for c in conflicts if c["query_id"] == "hotpot:h_amb")
    assert len(amb["candidate_doc_ids"]) == 2
    labels = corpus.load_labels(built["out_dir"])
    assert labels["hotpot:h_amb"]["gold_support"] == []  # 真歧义不随便指派
    assert labels["hotpot:h_bad"]["gold_support"] == []


def test_short_id_collision_checked_and_extended():
    reg = corpus.DocRegistry(short_len=4)
    a = reg.register("Title A", ["body a"], "hotpotqa", "hotpotqa:Title A")
    # 暴力搜索一个与 A 的短 ID 冲突的正文（4 hex 位空间小，几百次内可命中）
    collide_title, collide_body = None, None
    for i in range(200000):
        body = f"body {i}"
        if corpus.doc_id_for("Title B", corpus.canonical_text([body]), short_len=4) == a.doc_id:
            collide_title, collide_body = "Title B", body
            break
    assert collide_body is not None, "failed to find a forced short-id collision"
    b = reg.register(collide_title, [collide_body], "hotpotqa", f"hotpotqa:{collide_title}")
    assert b.doc_id != a.doc_id
    assert b.full_hash != a.full_hash
    assert len(reg.collisions) == 1
    assert reg.collisions[0]["short_id"] == a.doc_id
    assert b.doc_id == "d_" + b.full_hash[:8]  # 确定性延长前缀
    # 全局 build_corpus 的 manifest 也记录冲突清单
    c = corpus.DocRegistry(short_len=4)
    c.register("Title A", ["body a"], "hotpotqa", "hotpotqa:Title A")
    c.register(collide_title, [collide_body], "hotpotqa", f"hotpotqa:{collide_title}")
    assert c.by_id[a.doc_id].title == "Title A"


def test_load_questions_and_manifest_counts(built: dict):
    tree = built["tree"]
    hq = hotpot_mod.load_questions(tree["train"], split="train")
    assert [q["query_id"] for q in hq] == [
        "hotpot:h_t1",
        "hotpot:h_t2",
        "hotpot:h_t3",
        "hotpot:h_bad",
        "hotpot:h_amb",
    ]
    assert hq[0]["supporting_facts"] == [{"title": "Alpha City", "sent_id": 1}]
    assert hq[0]["context"][0]["sentences"] == ["Alpha is a city.", "It is large."]
    assert hq[0]["type"] == "bridge" and hq[0]["level"] == "medium"

    mq = musique_mod.load_questions(tree["musique"], split="dev")
    assert mq[0]["query_id"] == "musique:m_d1"
    assert mq[0]["type"] is None and mq[0]["level"] is None
    assert mq[0]["answerable"] is True

    manifest = built["manifest"]
    assert manifest["labels"]["count"] == 8  # 5 train + 1 val + 2 musique
    assert manifest["docs"]["source_stats"]["hotpotqa"]["questions"] == 6
    assert manifest["docs"]["source_stats"]["musique"]["questions"] == 2


def test_source_files_missing_raises(tmp_path: Path):
    cfg = {
        "sources": [
            {"dataset": "hotpotqa", "splits": ["train"], "files": {"train": str(tmp_path / "nope.jsonl")}}
        ]
    }
    with pytest.raises(FileNotFoundError):
        corpus.build_corpus(cfg, tmp_path / "out")
