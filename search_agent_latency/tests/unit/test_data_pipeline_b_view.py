"""A→B 视图变换的输入契约回归（2026-10-29）。

历史缺陷：
- 全量 teacher_trajectories.jsonl 每题 1~4 条候选直接变换 -> duplicate query_id 记
  problem（--strict-replay 下整体 FAIL），且取文件首行而非 select 锁定的首条合格轨迹；
- select 写 selected_query_ids、B 侧 sft_selected_ids 回填用 selected_ids，键名漂移。
"""
from __future__ import annotations

import json
from pathlib import Path

from search_agent_latency.data import pipeline as P
from search_agent_latency.utils.io import read_json


class FakeToolEnv:
    """重放鸭子类型：execute(name, args) -> observation 字符串。"""

    def execute(self, name: str, args: dict) -> str:
        return json.dumps({"results": []}, ensure_ascii=False, separators=(",", ":"))


def _messages(query: str) -> list[dict]:
    final = json.dumps({"answer": "Alice", "citations": [{"doc_id": "d_abc01234abc01234", "sentence_ids": [0]}]})
    return [
        {"role": "system", "content": "system rules"},
        {"role": "user", "content": query},
        {"role": "assistant", "content": "", "tool_calls": [
            {"type": "function", "id": "call_0",
             "function": {"name": "search", "arguments": {"query": "q1", "top_k": 5}}}]},
        {"role": "tool", "content": '{"results": []}', "tool_call_id": "call_0"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"type": "function", "id": "call_1",
             "function": {"name": "read", "arguments": {"doc_id": "d_abc01234abc01234",
                                                        "start_sid": 0, "start_offset": 0, "expand": False}}}]},
        {"role": "tool", "content": '{"window": []}', "tool_call_id": "call_1"},
        {"role": "assistant", "content": final},
    ]


def _traj(qid: str, tid: str, candidate_index: int) -> dict:
    return {
        "trajectory_id": tid, "query_id": qid, "candidate_index": candidate_index,
        "messages": _messages("Q?"), "final_answer": "Alice",
        "citations": [{"doc_id": "d_abc01234abc01234", "sentence_ids": [0]}],
        "observed_pairs": [["d_abc01234abc01234", 0]],
        "stats": {"atomic_calls": 4, "assistant_turns": 5, "generated_tokens": 800,
                  "max_tokens_per_turn": 300, "budget_forced_final": False},
        "seed": 1, "teacher_revision": "rev-1",
        "sampling": {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "max_trajectories_per_query": 4},
    }


def _gold(qid: str) -> dict:
    return {
        "query_id": qid, "answer": "Alice", "answer_aliases": ["Ally"],
        "support_level": "sentence",
        "gold_support": [{"doc_id": "d_abc01234abc01234", "sid": 0, "title": "T", "official": ["T", 0]}],
    }


def _write_labels(path: Path, qids: list[str]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for q in qids:
            f.write(json.dumps(_gold(q), ensure_ascii=False) + "\n")
    return path


def test_transform_a_to_b_input_contract_one_row_per_selected_query(tmp_path: Path):
    """多候选输入 -> 变换只吃 select 锁定的每题一条；strict 不再因重复候选 FAIL。"""
    src = tmp_path / "A"
    dst = tmp_path / "B"
    src.mkdir()
    trajs = [
        _traj("hotpot:q1", "t-q1-0", 0),   # 文件首行（假设不合格/非锁定）
        _traj("hotpot:q1", "t-q1-1", 1),   # select 锁定的轨迹
        _traj("hotpot:q2", "t-q2-0", 0),
    ]
    with open(src / "teacher_trajectories.jsonl", "w", encoding="utf-8") as f:
        for t in trajs:
            f.write(json.dumps(t, ensure_ascii=False) + "\n")
    sel = {
        "selection_rule": "first_qualifying", "target": 2, "achieved": 2, "locked": True,
        "selected_query_ids": ["hotpot:q1", "hotpot:q2"],
        "lineage": {
            "hotpot:q1": {"source_trajectory_id": "t-q1-1"},
            "hotpot:q2": {"source_trajectory_id": "t-q2-0"},
        },
    }
    (src / "sft_selected_ids.json").write_text(json.dumps(sel, ensure_ascii=False), encoding="utf-8")
    labels = _write_labels(tmp_path / "labels.jsonl", ["hotpot:q1", "hotpot:q2"])

    rep = P.transform_a_to_b_view(
        src, dst, strict=True, tool_env=FakeToolEnv(), labels_path=labels)
    assert rep["status"] == "PASS", rep
    assert not rep["report"]["problems"], rep["report"]["problems"]
    assert rep["rows"] == 2

    b_rows = [json.loads(line) for line in
              (dst / "teacher_trajectories.jsonl").read_text(encoding="utf-8").splitlines() if line]
    assert [r["query_id"] for r in b_rows] == ["hotpot:q1", "hotpot:q2"]
    # 变换的是锁定轨迹 t-q1-1，不是文件首行 t-q1-0
    by_qid = {r["query_id"]: r for r in b_rows}
    assert by_qid["hotpot:q1"]["lineage"]["source_trajectory_id"] == "t-q1-1"

    # B 侧 selected ids 键名与 query 集保持一致（lineage 轨迹 id 已换算为 B 行）
    sel_b = read_json(dst / "sft_selected_ids.json")
    assert sel_b["selected_query_ids"] == ["hotpot:q1", "hotpot:q2"]
    assert sel_b["lineage"]["hotpot:q1"]["source_trajectory_id"] == "t-q1-1"


def test_transform_a_to_b_strict_flags_replay_mismatch(tmp_path: Path):
    """strict-replay 契约：重放 hash 不一致不得静默回退掩盖，须记 problem 并 FAIL。"""

    class MismatchEnv:
        def execute(self, name: str, args: dict) -> str:
            return json.dumps({"results": [], "tampered": True}, ensure_ascii=False,
                              separators=(",", ":"))

    # 先 search 揭示两个 doc，再两相邻单 read（read-read 可合并候选），重放内容与原轨迹不一致
    def read_msgs(qid: str) -> list[dict]:
        final = json.dumps({"answer": "Alice", "citations": []})
        msgs = [{"role": "system", "content": "s"}, {"role": "user", "content": "Q?"},
                {"role": "assistant", "content": "", "tool_calls": [
                    {"type": "function", "id": "call_s",
                     "function": {"name": "search", "arguments": {"query": "q", "top_k": 5}}}]},
                {"role": "tool",
                 "content": json.dumps({"results": [{"doc_id": "d_abc01234abc01234"},
                                                    {"doc_id": "d_def01234def01234"}]},
                                       ensure_ascii=False, separators=(",", ":")),
                 "tool_call_id": "call_s"}]
        for i, d in enumerate(["d_abc01234abc01234", "d_def01234def01234"]):
            msgs += [
                {"role": "assistant", "content": "", "tool_calls": [
                    {"type": "function", "id": f"call_{i}",
                     "function": {"name": "read", "arguments": {
                         "doc_id": d, "start_sid": 0, "start_offset": 0, "expand": False}}}]},
                {"role": "tool", "content": '{"window": []}', "tool_call_id": f"call_{i}"},
            ]
        msgs.append({"role": "assistant", "content": final})
        return msgs

    src = tmp_path / "A"
    dst = tmp_path / "B"
    src.mkdir()
    row = _traj("hotpot:q1", "t-q1-0", 0)
    row["messages"] = read_msgs("hotpot:q1")
    (src / "teacher_trajectories.jsonl").write_text(
        json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")
    sel = {"selected_query_ids": ["hotpot:q1"],
           "lineage": {"hotpot:q1": {"source_trajectory_id": "t-q1-0"}}}
    (src / "sft_selected_ids.json").write_text(json.dumps(sel, ensure_ascii=False), encoding="utf-8")
    labels = _write_labels(tmp_path / "labels.jsonl", ["hotpot:q1"])

    rep = P.transform_a_to_b_view(
        src, dst, strict=True, tool_env=MismatchEnv(), labels_path=labels)
    assert rep["status"] == "FAIL"
    assert any("replay_hash_mismatch" in p for p in rep.get("problems", [])), rep
