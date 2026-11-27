"""export.py / demonstrations.py 单元测试（合成 fixtures，pyarrow 真实往返）。

覆盖：SFT parquet 嵌套字段往返后 arguments 保持对象、tools/enable_thinking/lineage、
RLHFDataset schema、query_schedule 数量与确定性（200x64x4、seed 决定顺序、四组逐项相同）、
样本顺序 manifest、query ID 严格去重、示范筛选 first_qualifying 与失败率统计。
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from search_agent_latency.data import demonstrations as demos
from search_agent_latency.data import export as exp
from search_agent_latency.utils.io import read_json


def make_sft_item(query_id: str, question: str, answer: str, doc_id: str = "d_abc01234abc01234") -> dict:
    final = json.dumps({"answer": answer, "citations": [{"doc_id": doc_id, "sentence_ids": [0]}]})
    messages = [
        {"role": "system", "content": "system rules"},
        {"role": "user", "content": question},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "type": "function",
                    "id": "call_0",
                    "function": {"name": "search", "arguments": {"query": "q1", "top_k": 5}},
                }
            ],
        },
        {"role": "tool", "content": '{"results": []}', "tool_call_id": "call_0"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "type": "function",
                    "id": "call_1",
                    "function": {
                        "name": "read",
                        "arguments": {"doc_id": doc_id, "start_sid": 0, "start_offset": 0, "expand": False},
                    },
                }
            ],
        },
        {"role": "tool", "content": '{"window": []}', "tool_call_id": "call_1"},
        {"role": "assistant", "content": final},
    ]
    lineage = {
        "teacher_revision": "rev-1",
        "source_trajectory_id": f"t-{query_id}",
        "seed": 11,
        "temperature": 0.7,
        "top_p": 0.8,
        "top_k": 20,
        "max_trajectories_per_query": 4,
        "selection": "first_qualifying",
    }
    return {"query_id": query_id, "messages": messages, "lineage": lineage}


# ---------------------------------------------------------------------------
# SFT parquet 往返
# ---------------------------------------------------------------------------

def test_sft_parquet_roundtrip_arguments_stay_objects(tmp_path: Path):
    item = make_sft_item("hotpot:q1", "Who won?", "Alice")
    sample = exp.build_sft_sample(item["query_id"], item["messages"], item["lineage"])
    info = exp.write_sft_parquet([sample], tmp_path / "sft_train.parquet")
    assert info["rows"] == 1

    loaded = exp.load_sft_parquet(tmp_path / "sft_train.parquet")
    assert len(loaded) == 1
    row = loaded[0]
    assert row["query_id"] == "hotpot:q1"
    assert row["enable_thinking"] is False
    assert row["messages"] == sample["messages"]  # arguments 以对象逐字往返
    # 工具调用 arguments 保持 dict（对象），不是 JSON 字符串
    args_search = row["messages"][2]["tool_calls"][0]["function"]["arguments"]
    args_read = row["messages"][4]["tool_calls"][0]["function"]["arguments"]
    assert isinstance(args_search, dict) and args_search == {"query": "q1", "top_k": 5}
    assert isinstance(args_read, dict)
    assert args_read == {"doc_id": "d_abc01234abc01234", "start_sid": 0, "start_offset": 0, "expand": False}
    # tools 还原完整 schema（search/read）
    assert [t["function"]["name"] for t in row["tools"]] == ["search", "read"]
    assert row["lineage"]["teacher_revision"] == "rev-1"
    assert row["lineage"]["source_trajectory_id"] == "t-hotpot:q1"
    assert row["lineage"]["seed"] == 11

    # 裸 pyarrow 读取：嵌套 struct 同样是对象
    import pyarrow.parquet as pq

    raw = pq.read_table(tmp_path / "sft_train.parquet").to_pylist()[0]
    raw_args = raw["messages"][2]["tool_calls"][0]["function"]["arguments"]
    assert isinstance(raw_args, dict) and raw_args["query"] == "q1"
    assert raw["enable_thinking"] is False


def test_sft_roundtrip_partial_args_and_false_flag(tmp_path: Path):
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "q"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"type": "function", "id": "c0", "function": {"name": "read", "arguments": {"doc_id": "d_x"}}}
            ],
        },
        {"role": "tool", "content": "ok", "tool_call_id": "c0"},
        {"role": "assistant", "content": "final"},
    ]
    sample = exp.build_sft_sample("hotpot:q2", messages, {"teacher_revision": "r"})
    exp.write_sft_parquet([sample], tmp_path / "s.parquet")
    row = exp.load_sft_parquet(tmp_path / "s.parquet")[0]
    args = row["messages"][2]["tool_calls"][0]["function"]["arguments"]
    assert args == {"doc_id": "d_x"}  # 缺省参数不填充假值

    # expand=False 必须保留（falsy 但不是缺失）
    messages2 = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "q"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "type": "function",
                    "id": "c0",
                    "function": {"name": "read", "arguments": {"doc_id": "d_x", "expand": False}},
                }
            ],
        },
        {"role": "tool", "content": "ok", "tool_call_id": "c0"},
        {"role": "assistant", "content": "final"},
    ]
    sample2 = exp.build_sft_sample("hotpot:q3", messages2, {"teacher_revision": "r"})
    exp.write_sft_parquet([sample2], tmp_path / "s2.parquet")
    row2 = exp.load_sft_parquet(tmp_path / "s2.parquet")[0]
    assert row2["messages"][2]["tool_calls"][0]["function"]["arguments"]["expand"] is False


def test_sft_args_lenient_struct_strict_structure():
    """2026-11-02 契约：野键不入锁定 struct（raw 保留在消息）、stringly 可逆归一；
    消息结构错误（如无 assistant 结尾）仍硬报错。"""
    bad = make_sft_item("hotpot:qb", "q", "a")
    bad["messages"][2]["tool_calls"][0]["function"]["arguments"] = {"query": "q", "top_k": "5", "bogus": 1}
    sample = exp.build_sft_sample(bad["query_id"], bad["messages"], bad["lineage"])
    # raw 保留在样本消息里（监督内容不动）
    assert sample["messages"][2]["tool_calls"][0]["function"]["arguments"]["bogus"] == 1
    # 解析视图：野键丢弃、top_k 归一为 int
    struct = exp.arguments_to_struct({"query": "q", "top_k": "5>", "bogus": 1})
    assert struct == {"query": "q", "top_k": 5, "doc_id": None, "start_sid": None,
                      "start_offset": None, "expand": None}
    with pytest.raises(exp.ExportError):
        exp.build_sft_sample("hotpot:qc", [{"role": "user", "content": "only user"}], {})


# ---------------------------------------------------------------------------
# RL parquet
# ---------------------------------------------------------------------------

def test_rl_parquet_schema_roundtrip(tmp_path: Path):
    rows = [
        exp.build_rl_sample("hotpot:r1", "Question one?", "rl_train", system_prompt="sys text"),
        exp.build_rl_sample("hotpot:r2", "Question two?", "rl_val", system_prompt="sys text"),
    ]
    info = exp.write_rl_parquet(rows[:1], tmp_path / "rl_train.parquet")
    assert info["rows"] == 1
    exp.write_rl_parquet(rows[1:], tmp_path / "rl_val.parquet")
    got = exp.load_rl_parquet(tmp_path / "rl_train.parquet")[0]
    assert got["data_source"] == "hotpot_global_v1"
    assert got["ability"] == "search_qa"
    assert got["prompt"] == [
        {"role": "system", "content": "sys text"},
        {"role": "user", "content": "Question one?"},
    ]
    assert got["reward_model"] == {"style": "rule", "ground_truth": "label-key:hotpot:r1"}
    assert got["extra_info"] == {"query_id": "hotpot:r1", "split": "rl_train"}


# ---------------------------------------------------------------------------
# query_schedule
# ---------------------------------------------------------------------------

def test_query_schedule_counts_and_determinism():
    ids = [f"hotpot:rl{i:05d}" for i in range(20000)]
    rows = exp.build_query_schedule(ids)
    assert len(rows) == 200 * 64 == 12800
    assert {r["rollouts_per_prompt"] for r in rows} == {4}
    by_iter: dict[int, int] = {}
    for r in rows:
        by_iter[r["iteration"]] = by_iter.get(r["iteration"], 0) + 1
    assert len(by_iter) == 200 and set(by_iter.values()) == {64}
    assert [r["exposure_index"] for r in rows] == list(range(12800))
    assert len({r["query_id"] for r in rows}) == 12800  # 一轮无放回
    assert {r["schedule_seed"] for r in rows} == {20261027}

    again = exp.build_query_schedule(ids)
    assert again == rows  # 同 seed 逐项相同（四组共用）
    other = exp.build_query_schedule(ids, seed=123)
    assert other != rows

    with pytest.raises(exp.ExportError):
        exp.build_query_schedule(ids[:100], iterations=2, prompts_per_iter=64)


# ---------------------------------------------------------------------------
# export_experiment 与严格去重
# ---------------------------------------------------------------------------

CFG = {
    "split_seed": 20261027,
    "query_schedule_iterations": 2,
    "query_schedule_prompts_per_iter": 2,
    "rollouts_per_prompt": 4,
    "teacher": {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "max_trajectories_per_query": 4},
}


def test_export_experiment_writes_all_artifacts(tmp_path: Path):
    sft_train = [make_sft_item(f"hotpot:s{i}", f"Q{i}?", f"A{i}") for i in range(2)]
    sft_val = [make_sft_item("hotpot:v0", "Val?", "B")]
    rl_train = [
        {"query_id": f"hotpot:rl{i}", "question": f"RL question {i}?"} for i in range(4)
    ]
    rl_val = [{"query_id": "hotpot:rv0", "question": "RL val question?"}]
    manifest = exp.export_experiment(
        experiment="A",
        cfg=CFG,
        sft_train=sft_train,
        sft_val=sft_val,
        rl_train_questions=rl_train,
        rl_val_questions=rl_val,
        out_dir=tmp_path / "dataA",
        manifests_dir=tmp_path / "manifests",
        eval_query_ids={"hotpot:eval0"},
    )
    out = tmp_path / "dataA"
    for name in ("sft_train.parquet", "sft_val.parquet", "rl_train.parquet", "rl_val.parquet", "query_schedule.jsonl"):
        assert (out / name).exists()
    # sft_val 来自独立轨迹，不与训练重叠
    assert exp.load_sft_parquet(out / "sft_train.parquet")[0]["query_id"] == "hotpot:s0"
    assert exp.load_sft_parquet(out / "sft_val.parquet")[0]["query_id"] == "hotpot:v0"
    assert manifest["counts"] == {"sft_train": 2, "sft_val": 1, "rl_train": 4, "rl_val": 1}

    # 样本顺序 manifest：每实验一份（data/<exp>/ 与 manifests/<exp>_ 双写，防跨实验互踩）
    order = read_json(out / "sample_order.json")
    assert order["experiment"] == "A"
    assert read_json(tmp_path / "manifests" / "A_sample_order.json")["experiment"] == "A"
    assert order["artifacts"]["sft_train.parquet"]["query_id_order"] == ["hotpot:s0", "hotpot:s1"]
    assert order["artifacts"]["rl_train.parquet"]["rows"] == 4
    assert order["query_schedule"]["iterations"] == 2
    assert order["query_schedule"]["rows"] == 4
    assert order["query_schedule"]["rollouts_per_prompt"] == 4
    assert order["query_schedule"]["schedule_seed"] == 20261027


def test_export_strict_query_id_dedup(tmp_path: Path):
    sft_train = [make_sft_item("hotpot:s0", "Q?", "A"), make_sft_item("hotpot:s0", "Q?", "A")]
    common = dict(
        experiment="A",
        cfg=CFG,
        sft_val=[make_sft_item("hotpot:v0", "V?", "B")],
        rl_train_questions=[{"query_id": f"hotpot:rl{i}", "question": "q?"} for i in range(4)],
        rl_val_questions=[{"query_id": "hotpot:rv0", "question": "q?"}],
        out_dir=tmp_path / "a",
        manifests_dir=tmp_path / "m",
    )
    with pytest.raises(exp.ExportError, match="duplicate query_id"):
        exp.export_experiment(sft_train=sft_train, **common)

    # 跨产物重叠也不允许
    clash = [make_sft_item("hotpot:s0", "Q?", "A"), make_sft_item("hotpot:rl0", "Q?", "A")]
    with pytest.raises(exp.ExportError, match="overlap"):
        exp.export_experiment(sft_train=clash, **common)

    # 与 eval 重叠不允许
    eval_clash = [make_sft_item("hotpot:eval0", "Q?", "A")]
    with pytest.raises(exp.ExportError, match="eval"):
        exp.export_experiment(sft_train=eval_clash, eval_query_ids={"hotpot:eval0"}, **common)


# ---------------------------------------------------------------------------
# 示范筛选（CPU 侧；GPU 教师 rollout 在外部执行）
# ---------------------------------------------------------------------------

def _gold(qid: str, doc_id: str = "d_abc01234abc01234") -> dict:
    return {
        "query_id": qid,
        "answer": "Alice",
        "answer_aliases": ["Ally"],
        "support_level": "sentence",
        "gold_support": [{"doc_id": doc_id, "sid": 0, "title": "T", "official": ["T", 0]}],
    }


def _traj(qid: str, tid: str, *, answer: str = "Alice", cite: tuple = ("d_abc01234abc01234", 0),
          observed: list | None = None, candidate_index: int = 0, atomic_calls: int = 4) -> dict:
    doc_id, sid = cite
    return {
        "trajectory_id": tid,
        "query_id": qid,
        "candidate_index": candidate_index,
        "messages": make_sft_item(qid, "Q?", answer)["messages"],
        "final_answer": answer,
        "citations": [{"doc_id": doc_id, "sentence_ids": [sid]}],
        "observed_pairs": observed if observed is not None else [[doc_id, sid]],
        "stats": {
            "atomic_calls": atomic_calls,
            "assistant_turns": 5,
            "generated_tokens": 800,
            "max_tokens_per_turn": 300,
            "budget_forced_final": False,
        },
        "seed": 1234,
        "teacher_revision": "rev-1",
        "sampling": {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "max_trajectories_per_query": 4},
    }


def test_select_demonstrations_first_qualifying_and_report(tmp_path: Path):
    qids = ["hotpot:d0", "hotpot:d1", "hotpot:d2"]
    labels = {q: _gold(q) for q in qids}
    # d0: 第 1 条不合格（答案错），第 2 条合格 -> 取第 2 条
    # d1: 全部不合格 -> 不入选并统计失败原因
    # d2: 两条都合格 -> 取锁定顺序第一条
    trajs = [
        _traj("hotpot:d0", "t0a", answer="Wrong", candidate_index=0),
        _traj("hotpot:d0", "t0b", candidate_index=1),
        _traj("hotpot:d1", "t1a", cite=("d_abc01234abc01234", 1), candidate_index=0),  # 未观察/未覆盖 gold
        _traj("hotpot:d1", "t1b", observed=[], candidate_index=1),
        _traj("hotpot:d2", "t2a", candidate_index=0),
        _traj("hotpot:d2", "t2b", candidate_index=1),
    ]
    cfg = {"sft_selected": 2, "teacher": {"temperature": 0.7, "top_p": 0.8, "top_k": 20}}
    manifest = demos.select_demonstrations(trajs, labels, cfg=cfg, out_dir=tmp_path)
    assert manifest["achieved"] == 2
    assert manifest["target"] == 2
    # selected_count 是消费侧判分键（曾缺失导致 select-sft CLI 永远 exit 1）
    assert manifest["selected_count"] == 2

    ids_doc = read_json(tmp_path / "sft_selected_ids.json")
    assert ids_doc["selection_rule"] == "first_qualifying"
    assert ids_doc["selected_query_ids"] == ["hotpot:d0", "hotpot:d2"]
    assert ids_doc["lineage"]["hotpot:d0"]["source_trajectory_id"] == "t0b"  # 第一条合格
    assert ids_doc["lineage"]["hotpot:d2"]["source_trajectory_id"] == "t2a"
    assert ids_doc["lineage"]["hotpot:d0"]["teacher_revision"] == "rev-1"
    assert ids_doc["lineage"]["hotpot:d0"]["seed"] == 1234
    assert ids_doc["lineage"]["hotpot:d0"]["selection"] == "first_qualifying"

    report = read_json(tmp_path / "selection_report.json")
    assert report["n_trajectories"] == 6
    assert report["n_queries_without_qualifying"] == 1
    assert report["queries_without_qualifying"] == ["hotpot:d1"]
    assert report["failure_reasons"].get("em_not_1", 0) >= 1
    assert report["failure_reasons"].get("support_recall_lt_1", 0) >= 1
    assert 0.0 <= report["failure_rate"] <= 1.0


def test_select_export_roundtrip_locked_trajectory(tmp_path: Path, monkeypatch):
    """回归（2026-10-29）：export 必须认 selected_query_ids 键，并取 select 锁定的
    首条合格轨迹（lineage.source_trajectory_id），而非 teacher_trajectories 文件首行。

    历史缺陷：export 查 selected_ids/ids 恒空 -> “选中轨迹为空”假失败；
    即便有 id 也按行序取首条 -> d0 会训到答案错误的 t0a 而非合格的 t0b。
    """
    from search_agent_latency.data import pipeline as P

    qids = ["hotpot:d0", "hotpot:d2"]
    labels = {q: _gold(q) for q in qids + ["hotpot:d1"]}
    trajs = [
        _traj("hotpot:d0", "t0a", answer="Wrong", candidate_index=0),
        _traj("hotpot:d0", "t0b", candidate_index=1),
        _traj("hotpot:d2", "t2a", candidate_index=0),
    ]
    art = tmp_path / "artifacts"
    data_a = art / "data" / "A"
    data_a.mkdir(parents=True)
    with open(data_a / "teacher_trajectories.jsonl", "w", encoding="utf-8") as f:
        for t in trajs:
            f.write(json.dumps(t, ensure_ascii=False) + "\n")
    cfg = {"sft_selected": 2, "teacher": {"temperature": 0.7, "top_p": 0.8, "top_k": 20}}
    demos.select_demonstrations(trajs, labels, cfg=cfg, out_dir=data_a)

    monkeypatch.setattr(P, "_artifacts_root", lambda: art)
    monkeypatch.setattr(P, "load_common", lambda: {"data": CFG})
    monkeypatch.setattr(P, "_split_manifest", lambda: {"splits": {
        "rl_train": [f"hotpot:rl{i}" for i in range(4)],
        "dev_quality": ["hotpot:rv0"],
        "hotpot_eval": [], "musique_eval": [],
    }})
    monkeypatch.setattr(P, "_load_question_texts", lambda: {
        **{q: {"question": "Q?"} for q in qids},
        **{f"hotpot:rl{i}": {"question": "RL?"} for i in range(4)},
        "hotpot:rv0": {"question": "RV?"},
    })
    rep = P.export_experiment_view("A")
    assert rep["status"] in ("PASS", "PARTIAL"), rep
    assert (data_a / "sft_train.parquet").exists()

    rows = exp.load_sft_parquet(data_a / "sft_train.parquet")
    assert [r["query_id"] for r in rows] == ["hotpot:d0", "hotpot:d2"]
    by_qid = {r["query_id"]: r for r in rows}
    # 锁定选择：d0=t0b（第一条合格），不是文件首行 t0a（答案 Wrong）
    assert by_qid["hotpot:d0"]["lineage"]["source_trajectory_id"] == "t0b"
    assert by_qid["hotpot:d2"]["lineage"]["source_trajectory_id"] == "t2a"


def test_qualify_budget_and_visibility():
    gold = _gold("hotpot:d0")
    ok = demos.qualify_trajectory(_traj("hotpot:d0", "t"), gold)
    assert ok.ok and ok.reasons == []

    over = _traj("hotpot:d0", "t", atomic_calls=13)
    assert "budget_exceeded" in demos.qualify_trajectory(over, gold).reasons

    invisible = _traj("hotpot:d0", "t", observed=[])
    res = demos.qualify_trajectory(invisible, gold)
    assert "citations_not_visible" in res.reasons
    assert "gold_support_not_observed" in res.reasons

    partial = _traj("hotpot:d0", "t", cite=("d_abc01234abc01234", 0), observed=[("d_abc01234abc01234", 0)])
    # 引用含未见句 -> 不可见
    partial["citations"] = [{"doc_id": "d_abc01234abc01234", "sentence_ids": [0]}, {"doc_id": "d_zz", "sentence_ids": [1]}]
    res = demos.qualify_trajectory(partial, gold)
    assert "citations_not_visible" in res.reasons

    malformed = {"query_id": "hotpot:d0"}
    res = demos.qualify_trajectory(malformed, gold)
    assert any(r.startswith("malformed") for r in res.reasons)


def test_select_demonstrations_shortfall_reported(tmp_path: Path):
    labels = {"hotpot:d0": _gold("hotpot:d0")}
    trajs = [_traj("hotpot:d0", "t0", answer="Wrong")]
    manifest = demos.select_demonstrations(trajs, labels, cfg={"sft_selected": 8}, out_dir=tmp_path)
    assert manifest["achieved"] == 0
    report = read_json(tmp_path / "selection_report.json")
    assert report["shortfall"] == 8  # 不足不造假
