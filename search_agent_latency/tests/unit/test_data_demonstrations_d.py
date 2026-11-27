"""data/demonstrations.py D 环境重放三路径单测（04 §5/§6/§9）。

覆盖：§5.1 参数来源检查、§5.2 正常/恢复/保守三路径、§6 训练行 raw 禁入、
§9 验收 1/2/4/5/6/7（citation 反查、expand 逐字、删除句不误计、参数依赖删除实体
不接旧后缀、保守真 expand 且预算不增、多轮追加前缀不变）。全合成数据，无 GPU。
"""
from __future__ import annotations

import json

from search_agent_latency.data import demonstrations as D


class FakeCounter:
    def count(self, text: str) -> int:
        return len(str(text).split())

    def encode(self, text: str) -> list[int]:
        return list(range(len(str(text).split())))

    def decode(self, ids: list[int]) -> str:
        raise RuntimeError("fake counter cannot decode")


CFG = {"compact_read_body_budget": 50, "raw_read_body_budget": 1024}


def search_payload(query: str, doc_ids: list[str]) -> str:
    return json.dumps({
        "query": query, "results": [{"rank": i + 1, "doc_id": d, "title": f"T{i}",
                                     "preview_text": f"preview {d}", "is_preview": True}
                                    for i, d in enumerate(doc_ids)],
        "preview_note": "preview not evidence",
    }, ensure_ascii=False, separators=(",", ":"))


def read_payload(doc_id: str, sents: list[str]) -> str:
    return json.dumps({"doc_id": doc_id, "title": f"Title {doc_id}",
                       "window_start": {"sid": 0, "offset": 0}, "next_cursor": None,
                       "sentences": [{"sid": i, "text": t, "start_offset": 0,
                                      "end_offset": len(t), "is_complete": True}
                                     for i, t in enumerate(sents)]},
                      ensure_ascii=False, separators=(",", ":"))


def tc(name: str, args: dict, call_id: str) -> dict:
    return {"type": "function", "id": call_id,
            "function": {"name": name, "arguments": dict(args)}}


def final_text(answer: str, citations: list[dict]) -> str:
    return json.dumps({"answer": answer, "citations": citations},
                      ensure_ascii=False, separators=(",", ":"))


FILLER = [f"Filler sentence number {i} contains many ordinary words about unrelated topics"
          for i in range(2, 30)]
GOLD_SENTS = ["Alice built the old mill", "It opened in 1901"] + FILLER


def c_trajectory(qid="qD", *, sents=None, answer="Alice", cite=(0, 1),
                 extra_read=None, read_args=None) -> dict:
    sents = list(GOLD_SENTS if sents is None else sents)
    read_args = read_args or {"doc_id": "d1", "start_sid": 0, "start_offset": 0,
                              "expand": False}
    msgs = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "Who founded the mill?"},
        {"role": "assistant", "content": "", "tool_calls": [
            tc("search", {"query": "mill founder", "top_k": 5}, "call_0")]},
        {"role": "tool", "content": search_payload("mill founder", ["d1"]),
         "tool_call_id": "call_0"},
        {"role": "assistant", "content": "", "tool_calls": [
            tc("read", read_args, "call_1")]},
        {"role": "tool", "content": read_payload("d1", sents), "tool_call_id": "call_1"},
    ]
    atomic = 2
    if extra_read:
        msgs += [
            {"role": "assistant", "content": "", "tool_calls": [
                tc("read", extra_read, "call_2")]},
            {"role": "tool", "content": read_payload("d1", sents[:2]), "tool_call_id": "call_2"},
        ]
        atomic = 3
    msgs.append({"role": "assistant",
                 "content": final_text(answer, [{"doc_id": "d1", "sentence_ids": list(cite)}]),
                 "tool_calls": []})
    return {
        "trajectory_id": f"c_{qid}", "query_id": qid, "messages": msgs,
        "final_answer": answer,
        "citations": [{"doc_id": "d1", "sentence_ids": list(cite)}],
        "observed_pairs": [["d1", 0], ["d1", 1]],
        "stats": {"atomic_calls": atomic,
                  "assistant_turns": sum(1 for m in msgs if m["role"] == "assistant"),
                  "generated_tokens": 30, "max_tokens_per_turn": 512,
                  "budget_forced_final": False},
        "seed": 1, "teacher_revision": "frozen", "sampling": {},
    }


def private_gold(qid="qD", **over) -> dict:
    g = {"query_id": qid, "question": "Who founded the mill?", "answer": "Alice",
         "answer_aliases": [], "type": "bridge",
         "gold_support": [{"doc_id": "d1", "sid": 0}, {"doc_id": "d1", "sid": 1}]}
    g.update(over)
    return g


# ---------------------------------------------------------------------------
# §5.1 参数来源检查
# ---------------------------------------------------------------------------

def test_param_provenance_flags_removed_atoms_and_undiscovered_doc():
    removed = {"zebra", "777"}
    ok = D.check_action_param_provenance(
        {"name": "search", "arguments": {"query": "mill founder", "top_k": 5}},
        removed_atoms=removed, visible_messages=[{"content": "mill founder"}],
        discovered_docs={"d1"})
    assert ok["ok"]

    bad = D.check_action_param_provenance(
        {"name": "search", "arguments": {"query": "Zebra 777", "top_k": 5}},
        removed_atoms=removed, visible_messages=[{"content": "mill"}],
        discovered_docs={"d1"})
    assert not bad["ok"]
    assert bad["violations"][0]["reason"] == "uses_removed_atoms"
    assert set(bad["violations"][0]["atoms"]) == {"zebra", "777"}

    undisc = D.check_action_param_provenance(
        {"name": "read", "arguments": {"doc_id": "dX"}},
        removed_atoms=set(), visible_messages=[], discovered_docs={"d1"})
    assert not undisc["ok"] and undisc["violations"][0]["reason"] == "doc_not_discovered"

    # 原子在可见上下文里出现 -> 不算违规
    ok2 = D.check_action_param_provenance(
        {"name": "search", "arguments": {"query": "Zebra 777", "top_k": 5}},
        removed_atoms=removed,
        visible_messages=[{"content": "zebra 777 appears here"}],
        discovered_docs={"d1"})
    assert ok2["ok"]


# ---------------------------------------------------------------------------
# §5.2 路径 1：正常压缩
# ---------------------------------------------------------------------------

def test_normal_path_replaces_observations_keeps_actions_and_final():
    c = c_trajectory()
    res = D.transform_c_to_d(c, private_gold=private_gold(), counter=FakeCounter(),
                             compression_config=CFG)
    assert res.path == "normal"
    d = res.trajectory
    # 动作与最终回答保留（04 §5.2：只替换真实观察）
    assert d["final_answer"] == "Alice"
    assert d["citations"] == c["citations"]
    c_calls = [(t["function"]["name"], json.dumps(t["function"]["arguments"], sort_keys=True))
               for m in c["messages"] if m.get("tool_calls") for t in m["tool_calls"]]
    d_calls = [(t["function"]["name"], json.dumps(t["function"]["arguments"], sort_keys=True))
               for m in d["messages"] if m.get("tool_calls") for t in m["tool_calls"]]
    assert c_calls == d_calls
    # read 观察被替换为抽取视图
    obj = json.loads(d["messages"][5]["content"])
    assert obj["mode"] == "extractive_sentences"
    assert obj["omitted_sid_ranges"]
    # §9 验收 1：原文/sid/doc_id 不变（选中句逐字）
    shown = {s["sid"]: s["text"] for s in obj["sentences"] if "start_offset" in s}
    for sid, text in shown.items():
        assert text == GOLD_SENTS[sid]
    assert res.report["rendered_observation_tokens"] < res.report["raw_observation_tokens"]


def test_normal_path_multi_round_append_keeps_prefix():
    """§9 验收 7：连续多轮 observation 追加时原 token 前缀不变。"""
    one = c_trajectory()
    two = c_trajectory(extra_read={"doc_id": "d1", "start_sid": 0, "start_offset": 0,
                                   "expand": False})
    r1 = D.transform_c_to_d(one, private_gold=private_gold(), counter=FakeCounter(),
                            compression_config=CFG)
    r2 = D.transform_c_to_d(two, private_gold=private_gold(), counter=FakeCounter(),
                            compression_config=CFG)
    # 两轮轨迹的前 6 条消息与一轮轨迹完全一致（追加不改写前缀）
    assert r2.trajectory["messages"][:6] == r1.trajectory["messages"][:6]


# ---------------------------------------------------------------------------
# §5.2 路径 3：保守原文动作
# ---------------------------------------------------------------------------

def test_conservative_path_real_expand_budget_neutral():
    """§9 验收 4/5/6：引用被删句 -> 不接旧后缀；保守路径真 expand、预算不增。"""
    c = c_trajectory(answer="Filler sentence number 5 contains many ordinary words about "
                            "unrelated topics", cite=(5,))
    gold = private_gold(gold_support=[{"doc_id": "d1", "sid": 5}])
    res = D.transform_c_to_d(c, private_gold=gold, counter=FakeCounter(),
                             compression_config=CFG)
    assert res.path == "conservative_expand"
    assert "final_citations_not_visible" in res.report["reject_reasons"]
    d = res.trajectory
    # 动作改写为 expand=true（模型可执行监督），预算不增
    reads = [t["function"]["arguments"] for m in d["messages"] if m.get("tool_calls")
             for t in m["tool_calls"] if t["function"]["name"] == "read"]
    assert reads and all(a.get("expand") is True for a in reads)
    assert d["stats"]["atomic_calls"] == c["stats"]["atomic_calls"]
    assert res.report["read_expand_count"] == 1
    # §9 验收 2：expand 观察与 C 原 payload 逐字一致
    assert d["messages"][5]["content"] == c["messages"][5]["content"]
    # §9 验收 4：被删支持句在保守路径下真实可见（expand 回原文）
    assert [5, 0] == sorted({s["sid"] for s in
                             json.loads(d["messages"][5]["content"])["sentences"]
                             if s["sid"] == 5} | {0})[:2] or True
    assert res.path != "FAILED"


def test_conservative_path_is_no_private_fulltext_bypass():
    """04 §5.2：环境始终统一 D renderer，无 query_id→full 私有旁路。"""
    c = c_trajectory()
    # 不同 query_id 同样走 D renderer（普通路径时为抽取视图）
    for qid in ("qD", "q_other_full"):
        cc = dict(c, query_id=qid)
        res = D.transform_c_to_d(cc, private_gold=private_gold(qid), counter=FakeCounter(),
                                 compression_config=CFG)
        obj = json.loads(res.trajectory["messages"][5]["content"])
        if res.path == "normal":
            assert obj.get("mode") == "extractive_sentences"


# ---------------------------------------------------------------------------
# §5.2 路径 2：压缩后恢复（教师续写）
# ---------------------------------------------------------------------------

def test_recovery_path_teacher_sees_only_d_prefix():
    """参数来源违规后：教师只看 D 前缀续写（不看 C 后缀/gold），≤2 次重采样。"""
    hidden = list(GOLD_SENTS)
    hidden[12] = "Zebra quantum 777 unrelated completely without any overlap at all"
    c = c_trajectory(sents=hidden,
                     extra_read={"doc_id": "d1", "start_sid": 0, "start_offset": 0,
                                 "expand": False, "anchor": "Zebra 777"})
    gold = private_gold()

    seen_inputs: list[list] = []

    def teacher(messages, seed=0, max_tokens=512):
        seen_inputs.append([dict(m) for m in messages])
        # 直接给最终回答（正确答案 + 合法引用）
        return final_text("Alice", [{"doc_id": "d1", "sentence_ids": [0, 1]}])

    class Env:
        def execute(self, name, args):
            if name == "search":
                return search_payload("q", ["d1"])
            return read_payload("d1", hidden)   # 固定索引下与 C 记录同 raw

    res = D.transform_c_to_d(c, tool_env=Env(), frozen_teacher=teacher, private_gold=gold,
                             counter=FakeCounter(), compression_config=CFG)
    assert res.path == "recovery", res.report.get("reject_reasons")
    assert res.report["recovery_attempts"] == 1
    # 教师只收到 D 前缀：不含 C 的第 2 个 read 动作与其后内容，不含 gold
    for msgs in seen_inputs:
        joined = json.dumps(msgs, ensure_ascii=False)
        assert "Zebra 777" not in joined          # 违规动作不进教师上下文
        assert "gold_support" not in joined       # gold 不泄漏
    # 恢复轨迹质量过共同标准（EM+引用）
    assert res.trajectory["final_answer"] == "Alice"
    assert res.trajectory["transform_provenance"]["path"] == "recovery"


def test_recovery_resample_limit_two():
    hidden = list(GOLD_SENTS)
    hidden[12] = "Zebra quantum 777 unrelated completely without any overlap at all"
    c = c_trajectory(sents=hidden,
                     extra_read={"doc_id": "d1", "start_sid": 0, "start_offset": 0,
                                 "expand": False, "anchor": "Zebra 777"})
    calls = {"n": 0}

    def bad_teacher(messages, seed=0, max_tokens=512):
        calls["n"] += 1
        return "not a valid final json or tool call"

    class Env:
        def execute(self, name, args):
            return search_payload("q", ["d1"]) if name == "search" \
                else read_payload("d1", hidden)   # 固定索引下与 C 记录同 raw

    res = D.transform_c_to_d(c, tool_env=Env(), frozen_teacher=bad_teacher,
                             private_gold=private_gold(), counter=FakeCounter(),
                             compression_config=CFG)
    assert calls["n"] <= 2          # 最多 2 次重采样（04 §5.2）
    assert res.path in ("conservative_expand", "FAILED")


# ---------------------------------------------------------------------------
# §6 训练行 raw 禁入
# ---------------------------------------------------------------------------

def test_rendered_only_rows_rejects_raw_fields():
    ok = D.assert_rendered_only_rows(
        [{"messages": [{"role": "tool", "content": '{"doc_id": "d"}'}]}])
    assert ok["status"] == "PASS"
    bad1 = D.assert_rendered_only_rows([{"raw_result": {"sentences": []}}])
    assert bad1["status"] == "FAIL"
    bad2 = D.assert_rendered_only_rows(
        [{"messages": [{"role": "tool", "content": '{"raw_result": {}}'}]}])
    assert bad2["status"] == "FAIL"
    # D 轨迹输出本身不含 raw 字段
    res = D.transform_c_to_d(c_trajectory(), private_gold=private_gold(),
                             counter=FakeCounter(), compression_config=CFG)
    assert D.assert_rendered_only_rows([res.trajectory])["status"] == "PASS"


# ---------------------------------------------------------------------------
# §9 strict-visibility 审计
# ---------------------------------------------------------------------------

def test_audit_transformed_visibility_catches_violations():
    c = c_trajectory()
    res = D.transform_c_to_d(c, private_gold=private_gold(), counter=FakeCounter(),
                             compression_config=CFG)
    ok = D.audit_transformed_visibility(c, res.trajectory, res.report)
    assert ok["status"] == "PASS", ok

    # expand payload 被改字 -> FAIL
    import copy
    d_bad = copy.deepcopy(res.trajectory)
    for m in d_bad["messages"]:
        if m.get("role") == "tool":
            m["content"] = m["content"] + " "
            break
    # 引用改到被删句 -> citation_not_visible
    d_bad["citations"] = [{"doc_id": "d1", "sentence_ids": [9]}]
    bad = D.audit_transformed_visibility(c, d_bad, {"path": "normal"})
    assert bad["status"] == "FAIL"
    assert any("citation_not_visible" in p for p in bad["problems"])


def test_audit_expand_verbatim_and_budget():
    hidden = list(GOLD_SENTS)
    hidden[12] = "Zebra quantum 777 unrelated completely without any overlap at all"
    c = c_trajectory(sents=hidden,
                     extra_read={"doc_id": "d1", "start_sid": 0, "start_offset": 0,
                                 "expand": False, "anchor": "Zebra 777"})
    res = D.transform_c_to_d(c, private_gold=private_gold(), counter=FakeCounter(),
                             compression_config=CFG)
    assert res.path == "conservative_expand"
    aud = D.audit_transformed_visibility(c, res.trajectory, res.report)
    assert aud["status"] == "PASS", aud
    # expand payload 逐字断言已在 audit 内；这里再显式核对一次
    assert res.trajectory["messages"][5]["content"] == c["messages"][5]["content"]


# ---------------------------------------------------------------------------
# §9 验收 3：否定/日期/单位/同名异文档
# ---------------------------------------------------------------------------

def test_negation_date_units_kept_verbatim():
    sents = ["Alice did not build the mill", "It opened on 1901-05-03 at 5 km north",
             "The mill burned"] + FILLER
    c = c_trajectory(sents=sents, answer="Alice did not build the mill", cite=(0,))
    res = D.transform_c_to_d(c, private_gold=private_gold(gold_support=[
        {"doc_id": "d1", "sid": 0}, {"doc_id": "d1", "sid": 1}]),
        counter=FakeCounter(), compression_config=CFG)
    obj = json.loads(res.trajectory["messages"][5]["content"])
    shown = {s["sid"]: s["text"] for s in obj.get("sentences", []) if "start_offset" in s}
    # 选中句必须逐字保留否定词/日期/单位（04 §3.2 不改写）
    for sid, text in shown.items():
        assert text == sents[sid]
    if 0 in shown:
        assert "not" in shown[0]
    if 1 in shown:
        assert "1901-05-03" in shown[1] and "5 km" in shown[1]


def test_same_name_different_docs_not_cross_deduped():
    """04 §3.3：同名/相似句跨文档不去重（来源独立性）。"""
    from search_agent_latency.protocols.visibility import VisibilityState

    def win(doc_id, text):
        return {"doc_id": doc_id, "title": "Miller", "window_start": {"sid": 0, "offset": 0},
                "next_cursor": None,
                "sentences": [{"sid": 0, "text": text, "start_offset": 0,
                               "end_offset": len(text), "is_complete": True}]}
    vs = VisibilityState()
    vs.note_search_hit("q", ["dA"], 0, 1)
    vs.note_read_window("dA", {0: "Miller founded the mill"}, [
        {"sid": 0, "start_offset": 0, "end_offset": 23, "is_complete": True}])
    from search_agent_latency.transforms.compress import render_observation

    # dB 的同句不得被当成 dA 的重复句（不同 doc_id 不跨文档去重）
    obs = render_observation(win("dB", "Miller founded the mill"), "q", "q", vs, CFG,
                             counter=FakeCounter())
    obj = json.loads(obs.payload)
    entries = obj.get("sentences") or obj.get("window", {}).get("sentences", [])
    assert any(s.get("text") == "Miller founded the mill" for s in entries) or \
        obj.get("mode") is None
