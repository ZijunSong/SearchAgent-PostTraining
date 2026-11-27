"""transforms/parallelize.py 单测（02 §3/§4/§6）：依赖拒绝、read-read 合并、重放 hash、
批次提案、失败回退与 8192 一题一条不变量。全合成数据 + mock，无 GPU。
"""
from __future__ import annotations

import json

import pytest

from search_agent_latency.protocols.messages import render_tool_call_qwen3_coder
from search_agent_latency.transforms import parallelize as P


class FakeCounter:
    def count(self, text: str) -> int:
        return len(str(text).split())

    def encode(self, text: str) -> list[int]:
        return list(range(len(str(text).split())))

    def decode(self, ids: list[int]) -> str:
        raise RuntimeError("fake counter cannot decode")


# ---------------------------------------------------------------------------
# 合成轨迹构件
# ---------------------------------------------------------------------------

def search_payload(query: str, doc_ids: list[str]) -> str:
    return json.dumps({
        "query": query,
        "results": [{"rank": i + 1, "doc_id": d, "title": f"T{i}",
                     "preview_text": f"preview {d}", "is_preview": True}
                    for i, d in enumerate(doc_ids)],
        "preview_note": "preview not evidence",
    }, ensure_ascii=False, separators=(",", ":"))


def read_payload(doc_id: str, sent_texts: list[str], *, next_cursor=None,
                 complete=True, spans=None) -> str:
    sents = []
    for sid, text in enumerate(sent_texts):
        if spans is not None and sid in spans:
            a, b = spans[sid]
            sents.append({"sid": sid, "text": text[a:b], "start_offset": a,
                          "end_offset": b, "is_complete": False})
        else:
            sents.append({"sid": sid, "text": text, "start_offset": 0,
                          "end_offset": len(text), "is_complete": complete})
    return json.dumps({
        "doc_id": doc_id, "title": f"Title {doc_id}", "window_start": {"sid": 0, "offset": 0},
        "next_cursor": next_cursor, "sentences": sents,
    }, ensure_ascii=False, separators=(",", ":"))


def tc(name: str, args: dict, call_id: str) -> dict:
    return {"type": "function", "id": call_id,
            "function": {"name": name, "arguments": dict(args)}}


def assistant(content: str, calls: list[dict]) -> dict:
    return {"role": "assistant", "content": content, "tool_calls": calls}


def tool(call_id: str, payload: str) -> dict:
    return {"role": "tool", "content": payload, "tool_call_id": call_id}


def serial_a_trajectory(*, second_read_args=None, second_doc_discovered=True,
                        next_cursor=None) -> dict:
    """A 串行轨迹：search 发现 d1/d2 -> read d1 -> read d2 -> final。"""
    msgs = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "Who founded the mill?"},
        assistant("", [tc("search", {"query": "mill founder", "top_k": 5}, "call_0")]),
        tool("call_0", search_payload("mill founder", ["d1", "d2"] if second_doc_discovered
                                      else ["d1"])),
        assistant("", [tc("read", {"doc_id": "d1", "start_sid": 0, "start_offset": 0,
                                   "expand": False}, "call_1")]),
        tool("call_1", read_payload("d1", ["Alice built the old mill", "It opened 1901"],
                                    next_cursor=next_cursor)),
        assistant("", [tc("read", second_read_args or {"doc_id": "d2", "start_sid": 0,
                                                       "start_offset": 0, "expand": False},
                          "call_2")]),
        tool("call_2", read_payload("d2", ["Bob joined later"])),
        assistant(json.dumps({"answer": "Alice",
                              "citations": [{"doc_id": "d1", "sentence_ids": [0]}]}), []),
    ]
    return {
        "trajectory_id": "traj_a_1",
        "query_id": "q1",
        "messages": msgs,
        "final_answer": "Alice",
        "citations": [{"doc_id": "d1", "sentence_ids": [0]}],
        "observed_pairs": [["d1", 0], ["d1", 1], ["d2", 0]],
        "stats": {"atomic_calls": 3, "assistant_turns": 4, "generated_tokens": 40,
                  "max_tokens_per_turn": 512, "budget_forced_final": False},
        "seed": 7,
        "teacher_revision": "frozen-teacher",
        "sampling": {"temperature": 0.7},
    }


def private_gold() -> dict:
    return {
        "answer": "Alice",
        "answer_aliases": [],
        "gold_support": [{"doc_id": "d1", "sid": 0}, {"doc_id": "d2", "sid": 0}],
    }


# ---------------------------------------------------------------------------
# consolidate_reads
# ---------------------------------------------------------------------------

def test_consolidate_merges_independent_read_read():
    traj = serial_a_trajectory()
    res = P.consolidate_reads(traj)
    assert res.report["merged_pairs"] == 1
    assert res.report["max_batch_width"] == 2
    assert res.report["rounds_after"] == res.report["rounds_before"] - 1
    msgs = res.trajectory["messages"]
    widths = [len(m.get("tool_calls") or []) for m in msgs if m.get("role") == "assistant"]
    assert 2 in widths
    # 两份实际工具结果逐字节保留、顺序不变
    tool_contents = [m["content"] for m in msgs if m.get("role") == "tool"]
    orig_contents = [m["content"] for m in traj["messages"] if m.get("role") == "tool"]
    assert tool_contents == orig_contents
    # 重放校验的 observation hash 与原轨迹一致
    orig_hashes = [P.observation_hash(c) for c in orig_contents]
    assert res.report["observation_hashes"] == orig_hashes


def test_consolidate_rejects_undiscovered_second_doc():
    traj = serial_a_trajectory(second_doc_discovered=False)
    res = P.consolidate_reads(traj)
    assert res.report["merged_pairs"] == 0
    assert any("second_read_doc" in r for r in res.report["reject_reasons"])


def test_consolidate_rejects_next_cursor_dependency():
    traj = serial_a_trajectory(
        second_read_args={"doc_id": "d1", "start_sid": 5, "start_offset": 0, "expand": False},
        next_cursor={"sid": 5, "offset": 0})
    res = P.consolidate_reads(traj)
    assert res.report["merged_pairs"] == 0
    assert any("next_cursor" in r for r in res.report["reject_reasons"])


def test_consolidate_replay_hash_mismatch_keeps_serial():
    traj = serial_a_trajectory()

    class DriftingEnv:
        def execute(self, name, args):
            if name == "read" and args.get("doc_id") == "d2":
                return read_payload("d2", ["MUTATED content"])
            if name == "read":
                return read_payload("d1", ["Alice built the old mill", "It opened 1901"])
            return search_payload("mill founder", ["d1", "d2"])

    res = P.consolidate_reads(traj, tool_env=DriftingEnv())
    assert res.report["merged_pairs"] == 0
    assert any("replay_hash_mismatch" in r for r in res.report["reject_reasons"])
    # 未合并时消息保持原样
    assert res.trajectory["messages"] == traj["messages"]


# ---------------------------------------------------------------------------
# validate_dependencies
# ---------------------------------------------------------------------------

def test_validate_dependencies_rejects_unknown_doc_id():
    batch = P.CandidateBatch(calls=[{"name": "read",
                                     "arguments": {"doc_id": "d_unknown", "start_sid": 0,
                                                   "start_offset": 0, "expand": False}}])
    rep = P.validate_dependencies({"discovered_docs": ["d1"]}, batch)
    assert not rep.ok
    assert any("unknown_doc_id" in r or "not discovered" in r for r in rep.reasons)


def test_validate_dependencies_rejects_placeholder():
    batch = P.CandidateBatch(calls=[{"name": "search", "arguments": {"query": "TODO", "top_k": 5}}])
    rep = P.validate_dependencies({"discovered_docs": []}, batch)
    assert not rep.ok
    assert any("placeholder" in r for r in rep.reasons)


def test_validate_dependencies_rejects_entity_from_later_observation():
    batch = P.CandidateBatch(calls=[{"name": "search",
                                     "arguments": {"query": "Zephyrine mill", "top_k": 5}}])
    rep = P.validate_dependencies({
        "discovered_docs": [],
        "visible_text": "Who founded the mill? ordinary prefix words",
        "later_observation_text": "The Zephyrine corporation bought it in 1999",
    }, batch)
    assert not rep.ok
    assert any("later" in r for r in rep.reasons)


def test_validate_dependencies_rejects_batch_from_same_batch_search():
    # 本批 search 才可能产生的 doc_id 不能被同批 read 引用（02 §3.1）
    batch = P.CandidateBatch(calls=[
        {"name": "search", "arguments": {"query": "mill", "top_k": 5}},
        {"name": "read", "arguments": {"doc_id": "d_from_this_search", "start_sid": 0,
                                       "start_offset": 0, "expand": False}},
    ])
    rep = P.validate_dependencies({"discovered_docs": ["d1"]}, batch)
    assert not rep.ok


# ---------------------------------------------------------------------------
# propose_batch
# ---------------------------------------------------------------------------

def test_propose_batch_parses_two_queries_and_teacher_sees_only_prefix():
    traj = serial_a_trajectory()
    prefix = traj["messages"][:4]  # search 批次边界之后
    seen: dict = {}

    def teacher(messages, seed=0, max_tokens=512):
        seen["messages"] = messages
        q1 = render_tool_call_qwen3_coder("search", {"query": "Alice university", "top_k": 5})
        q2 = render_tool_call_qwen3_coder("search", {"query": "Alice doctorate", "top_k": 5})
        return q1 + q2

    batch = P.propose_batch(prefix, teacher)
    assert batch.ok
    assert [c["name"] for c in batch.calls] == ["search", "search"]
    assert batch.input_hash == P.sha256_json([dict(m) for m in prefix])
    # 教师只收到批次前历史：不得包含后续 read 观察
    assert all("Alice built the old mill" not in str(m.get("content", ""))
               for m in seen["messages"])


def test_propose_batch_rejects_more_than_two_calls():
    def teacher(messages, seed=0, max_tokens=512):
        return "".join(render_tool_call_qwen3_coder("search", {"query": f"q{i}", "top_k": 5})
                       for i in range(3))

    batch = P.propose_batch([{"role": "user", "content": "q"}], teacher)
    assert not batch.ok
    assert any("too_many_calls" in e for e in batch.errors)


# ---------------------------------------------------------------------------
# replay_and_continue / validate_quality
# ---------------------------------------------------------------------------

class FakeToolEnv:
    """确定性工具环境：search/read 返回与合成轨迹一致的标准 observation。"""

    def __init__(self):
        self.calls: list[tuple[str, dict]] = []
        self.docs = {
            "d1": ["Alice built the old mill", "It opened 1901"],
            "d2": ["Bob joined later"],
        }

    def execute(self, name, args):
        self.calls.append((name, dict(args)))
        if name == "search":
            return search_payload(str(args.get("query", "")), ["d1", "d2"])
        doc_id = str(args.get("doc_id", "d1"))
        return read_payload(doc_id, self.docs.get(doc_id, ["filler sentence"]))


def scripted_teacher(responses: list[str]):
    state = {"i": 0}

    def teacher(messages, seed=0, max_tokens=512):
        text = responses[state["i"]]
        state["i"] += 1
        return text

    return teacher


def test_replay_and_continue_builds_valid_b_trajectory():
    prefix = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "Who founded the mill?"},
    ]
    batch = P.CandidateBatch(calls=[
        {"name": "search", "arguments": {"query": "Alice university", "top_k": 5}},
        {"name": "search", "arguments": {"query": "Alice doctorate", "top_k": 5}},
    ])
    teacher = scripted_teacher([
        render_tool_call_qwen3_coder("read", {"doc_id": "d1", "start_sid": 0,
                                              "start_offset": 0, "expand": False}),
        json.dumps({"answer": "Alice",
                    "citations": [{"doc_id": "d1", "sentence_ids": [0]}]}),
    ])
    traj = P.replay_and_continue(prefix, batch, FakeToolEnv(), teacher,
                                 query_id="q1", counter=FakeCounter())
    widths = [len(m.get("tool_calls") or []) for m in traj["messages"]
              if m.get("role") == "assistant"]
    assert widths[0] == 2  # 批次宽度 2
    assert traj["final_answer"] == "Alice"
    gold = {"answer": "Alice", "answer_aliases": [],
            "gold_support": [{"doc_id": "d1", "sid": 0}]}
    quality = P.validate_quality(traj, gold)
    assert quality["ok"], quality["reasons"]


def test_validate_quality_fails_when_gold_support_unseen():
    traj = serial_a_trajectory()
    gold = {"answer": "Alice", "answer_aliases": [],
            "gold_support": [{"doc_id": "d9", "sid": 3}]}
    report = P.validate_quality(traj, gold)
    assert not report["ok"]
    assert "gold_support_not_observed" in report["reasons"]


# ---------------------------------------------------------------------------
# transform_a_to_b 主入口与数据集不变量
# ---------------------------------------------------------------------------

def test_transform_a_to_b_consolidation_and_teacher_rejection_fallback():
    traj = serial_a_trajectory()

    def bad_teacher(messages, seed=0, max_tokens=512):
        return render_tool_call_qwen3_coder("read", {"doc_id": "d_unknown",
                                                     "start_sid": 0, "start_offset": 0,
                                                     "expand": False})

    result = P.transform_a_to_b(traj, tool_env=FakeToolEnv(), frozen_teacher=bad_teacher,
                                private_gold=private_gold(), counter=FakeCounter())
    rep = result.report
    assert rep["merged_read_pairs"] == 1
    assert rep["parallel_transform_applied"] is True
    assert rep["max_batch_width"] == 2
    assert rep["rounds_after"] == rep["rounds_before"] - 1
    assert any("dependency_rejected" in r for r in rep["reject_reasons"])
    # 教师批次失败后不采纳；最终轨迹仍是合并后的 A（合法 B 行为）
    assert not rep["adopted_teacher_batch"]


def test_transform_a_to_b_falls_back_to_original_on_any_failure():
    traj = serial_a_trajectory()

    class MixedEnv:
        """read 正常（可校验合并），search 故障（批次重放失败）。"""

        def __init__(self):
            self.docs = FakeToolEnv().docs

        def execute(self, name, args):
            if name == "search":
                raise RuntimeError("search service down")
            doc_id = str(args.get("doc_id", "d1"))
            return read_payload(doc_id, self.docs.get(doc_id, ["filler"]))

    def teacher(messages, seed=0, max_tokens=512):
        return render_tool_call_qwen3_coder("search", {"query": "mill water wheel", "top_k": 5})

    result = P.transform_a_to_b(traj, tool_env=MixedEnv(), frozen_teacher=teacher,
                                private_gold=private_gold(), counter=FakeCounter())
    # 依赖通过但批次重放失败 -> 不采纳；read-read 合并仍可用（保守转换保留）
    assert any("replay_failed" in r for r in result.report["reject_reasons"])
    assert not result.report["adopted_teacher_batch"]
    assert result.report["merged_read_pairs"] == 1

    # 工具环境完全不可用：合并也保守回退，最终轨迹逐条等于原始 A
    class NoEnv:
        def execute(self, name, args):
            raise RuntimeError("tool env down")

    result2 = P.transform_a_to_b(traj, tool_env=NoEnv(), frozen_teacher=teacher,
                                 private_gold=private_gold(), counter=FakeCounter())
    assert result2.report["merged_read_pairs"] == 0
    assert result2.trajectory["messages"] == traj["messages"]
    assert any("replay_error" in r for r in result2.report["reject_reasons"])


def test_transform_a_to_b_without_teacher_only_consolidates():
    traj = serial_a_trajectory()
    result = P.transform_a_to_b(traj)
    assert result.report["proposals_tried"] == 0
    assert any("no_frozen_teacher" in r for r in result.report["reject_reasons"])
    assert result.report["parallel_transform_applied"] is True  # read-read 合并成功


def test_transform_dataset_one_row_per_query():
    t1 = serial_a_trajectory()
    t2 = serial_a_trajectory()
    t2["query_id"] = "q2"
    out = P.transform_dataset_a_to_b([t1, t2])
    assert out["query_ids"] == ["q1", "q2"]
    assert out["counts"]["input"] == out["counts"]["output"] == 2
    assert isinstance(out["parallel_sft_signal"], bool)

    dup = serial_a_trajectory()  # 同 query_id 重复 -> 报错
    with pytest.raises(ValueError, match="duplicate"):
        P.transform_dataset_a_to_b([t1, dup])
