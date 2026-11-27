"""data/demonstrations.py C 前缀试答独立预算/provenance/诊断集单测（03 §2/§4.2/§4.4）。"""
from __future__ import annotations

import json

from search_agent_latency.data import demonstrations as D
from search_agent_latency.transforms import early_stop as E


class FakeCounter:
    def count(self, text: str) -> int:
        return len(str(text).split())

    def encode(self, text: str) -> list[int]:
        return list(range(len(str(text).split())))

    def decode(self, ids: list[int]) -> str:
        raise RuntimeError("fake counter cannot decode")


def search_payload(query: str, doc_ids: list[str]) -> str:
    return json.dumps({
        "query": query,
        "results": [{"rank": i + 1, "doc_id": d, "title": f"T{i}",
                     "preview_text": f"preview {d}", "is_preview": True}
                    for i, d in enumerate(doc_ids)],
        "preview_note": "preview not evidence",
    }, ensure_ascii=False, separators=(",", ":"))


def read_payload(doc_id: str, sent_texts: list[str]) -> str:
    sents = [{"sid": i, "text": t, "start_offset": 0, "end_offset": len(t), "is_complete": True}
             for i, t in enumerate(sent_texts)]
    return json.dumps({"doc_id": doc_id, "title": f"Title {doc_id}",
                       "window_start": {"sid": 0, "offset": 0}, "next_cursor": None,
                       "sentences": sents}, ensure_ascii=False, separators=(",", ":"))


def tc(name: str, args: dict, call_id: str) -> dict:
    return {"type": "function", "id": call_id,
            "function": {"name": name, "arguments": dict(args)}}


def final_text(answer: str, citations: list[dict]) -> str:
    return json.dumps({"answer": answer, "citations": citations},
                      ensure_ascii=False, separators=(",", ":"))


def make_prefix_messages(read_docs: dict[str, list[str]] | None = None) -> list[dict]:
    """search->read d1 完整覆盖 gold 的前缀。"""
    read_docs = read_docs or {"d1": ["Alice built the old mill", "It opened in 1901"]}
    msgs = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "Who founded the mill?"},
        {"role": "assistant", "content": "", "tool_calls": [
            tc("search", {"query": "mill founder", "top_k": 5}, "call_0")]},
        {"role": "tool", "content": search_payload("mill founder", list(read_docs)),
         "tool_call_id": "call_0"},
    ]
    for i, (doc, sents) in enumerate(read_docs.items()):
        msgs.append({"role": "assistant", "content": "", "tool_calls": [
            tc("read", {"doc_id": doc, "start_sid": 0, "start_offset": 0, "expand": False},
               f"call_{i + 1}")]})
        msgs.append({"role": "tool", "content": read_payload(doc, sents),
                     "tool_call_id": f"call_{i + 1}"})
    return msgs


def private_gold() -> dict:
    return {"answer": "Alice", "answer_aliases": ["Alice Miller"],
            "question": "Who founded the mill?",
            "gold_support": [{"doc_id": "d1", "sid": 0}, {"doc_id": "d1", "sid": 1}]}


def good_teacher(answer: str = "Alice", citations: list[dict] | None = None):
    cites = citations or [{"doc_id": "d1", "sentence_ids": [0, 1]}]

    def teacher(messages, seed=0, max_tokens=512):
        return final_text(answer, cites)

    return teacher


# ---------------------------------------------------------------------------
# ProbeBudget（独立预算，03 §4.2）
# ---------------------------------------------------------------------------

def test_probe_budget_independent_limits():
    b = D.ProbeBudget()
    assert b.max_probes_per_query == 6 == 3 * 2
    k1, k2, k3, k4 = "p1", "p2", "p3", "p4"
    # 每前缀最多 2 次
    for i in range(2):
        ok, _ = b.can_probe(k1)
        assert ok
        b.record_trial(k1)
        b.probe_counts[k1] = b.probe_counts.get(k1, 0) + 1   # probe_answer 递增语义
    ok, reason = b.can_probe(k1)
    assert not ok and "prefix_probe_limit" in reason
    # 每题最多 3 个候选前缀
    for k in (k2, k3):
        ok, _ = b.can_probe(k)
        assert ok
        b.record_trial(k)
        b.probe_counts[k] = 1
    ok, reason = b.can_probe(k4)
    assert not ok and "candidate_prefix_limit" in reason
    assert b.prefixes_probed == 3
    # 每题总试答数上限 6
    b2 = D.ProbeBudget()
    for i in range(6):
        ok, _ = b2.can_probe(f"k{i // 2}")
        assert ok, i
        b2.record_trial(f"k{i // 2}")
        b2.probe_counts[f"k{i // 2}"] = b2.probe_counts.get(f"k{i // 2}", 0) + 1
    ok, reason = b2.can_probe("k3")
    assert not ok
    assert b2.remaining_trials() == 0
    d = b2.to_dict()
    assert d["trials_used"] == 6 and d["max_probes_per_query"] == 6


def test_probe_budget_isolated_from_a_teacher_budget():
    # 与 A 教师轨迹预算（12 原子调用/4 候选）互不共享：默认值只含试答额度
    b = D.ProbeBudget()
    assert b.max_probes_per_prefix == E.MAX_PROBES_PER_PREFIX
    assert b.max_candidate_prefixes == E.MAX_CANDIDATE_PREFIXES
    assert b.max_answer_tokens == E.MAX_ANSWER_TOKENS == 512
    assert not hasattr(b, "atomic_calls")


# ---------------------------------------------------------------------------
# run_prefix_probes + ProbeRunLog provenance（03 §4.2）
# ---------------------------------------------------------------------------

def test_run_prefix_probes_budget_and_provenance_log(tmp_path):
    msgs = make_prefix_messages()
    gold = private_gold()
    budget = D.ProbeBudget()
    log = D.ProbeRunLog()
    trials, label = D.run_prefix_probes(msgs, gold, good_teacher(),
                                        budget=budget, log=log, query_id="q9",
                                        counter=FakeCounter())
    assert len(trials) == 2                      # 两个固定 seed
    assert label.safe_stop
    assert budget.trials_used == 2 and budget.prefixes_probed == 1
    # provenance：trial input hash、完整 messages、采样配置、输出、评估结果
    assert len(log.trials) == 2
    for row in log.trials:
        assert row["query_id"] == "q9"
        assert row["trial_input_hash"] == E.sha256_json([dict(m) for m in msgs])
        assert row["messages"] == [dict(m) for m in msgs]
        assert row["sampling"]["seed"] in E.FIXED_PROBE_SEEDS
        assert row["output"].startswith("{")
        assert row["evaluation"].get("em") == 1
    meta = log.write_jsonl(tmp_path / "probe_trials.jsonl")
    assert meta["rows"] == 2 and meta["sha256"]
    lines = [json.loads(l) for l in (tmp_path / "probe_trials.jsonl").read_text().splitlines()]
    assert len(lines) == 2 and lines[0]["trial_input_hash"]


def test_run_prefix_probes_stops_at_budget():
    msgs = make_prefix_messages()
    gold = private_gold()
    budget = D.ProbeBudget(max_probes_per_prefix=1, max_candidate_prefixes=3)
    trials, label = D.run_prefix_probes(msgs, gold, good_teacher(),
                                        budget=budget, counter=FakeCounter())
    assert len(trials) == 1      # 预算耗尽不虚构第二条
    assert not label.stable      # 单 seed 不稳定 => 不得标 safe_stop
    assert not label.safe_stop


def test_probe_seed_must_be_fixed():
    msgs = make_prefix_messages()
    try:
        E.probe_answer(msgs, good_teacher(), 7, counter=FakeCounter())
        raise AssertionError("non-fixed seed must be rejected")
    except ValueError:
        pass


# ---------------------------------------------------------------------------
# 03 §4.4 反例诊断集
# ---------------------------------------------------------------------------

def _label_dict(coverage=1, covered=None, missing=None, safe=True, citation_ok=True):
    covered = covered if covered is not None else [["d1", 0], ["d1", 1]]
    missing = missing if missing is not None else []
    return {"safe_stop": safe, "coverage": coverage, "covered": covered, "missing": missing,
            "answer_ok": True, "citation_ok": citation_ok, "stable": True,
            "reasons": [] if safe else ["x"]}


def test_diagnostic_answer_correct_but_support_missing():
    gold = private_gold()
    cases = D.classify_diagnostic_case(
        "q", gold,
        _label_dict(coverage=0, covered=[], missing=[["d1", 0], ["d1", 1]], safe=False,
                    citation_ok=False),
        [{"seed": 101, "answer": "Alice", "citations": [], "error": None}])
    assert [c["category"] for c in cases] == ["answer_correct_support_missing"]
    # 错误答案不进反例 1（不是"答对"）
    cases2 = D.classify_diagnostic_case(
        "q", gold, _label_dict(coverage=0, covered=[], missing=[["d1", 0], ["d1", 1]],
                              safe=False, citation_ok=False),
        [{"seed": 101, "answer": "Bob", "citations": [], "error": None}])
    assert "answer_correct_support_missing" not in [c["category"] for c in cases2]


def test_diagnostic_one_hop_and_comparison_and_negation():
    gold = private_gold()  # gold 2 句
    # 只覆盖一跳 + 答对
    cases = D.classify_diagnostic_case(
        "q", gold,
        _label_dict(coverage=0, covered=[["d1", 0]], missing=[["d1", 1]], safe=False),
        [{"seed": 101, "answer": "Alice", "citations": [], "error": None}])
    cats = [c["category"] for c in cases]
    assert "one_hop_only_multihop_answer" in cats
    assert "answer_correct_support_missing" in cats

    # 比较题缺一个实体材料
    gold_c = dict(gold)
    gold_c["type"] = "comparison"
    gold_c["gold_support"] = [{"doc_id": "dA", "sid": 0}, {"doc_id": "dB", "sid": 0}]
    cases3 = D.classify_diagnostic_case(
        "q", gold_c,
        _label_dict(coverage=0, covered=[["dA", 0]], missing=[["dB", 0]], safe=False),
        [{"seed": 101, "answer": "Alice", "citations": [], "error": None}])
    assert "comparison_missing_entity" in [c["category"] for c in cases3]
    det = next(c for c in cases3 if c["category"] == "comparison_missing_entity")
    assert det["detail"]["missing_doc_ids"] == ["dB"]

    # 否定/时间限定未覆盖（题面启发式）
    gold_n = dict(gold)
    gold_n["question"] = "Who was NOT the founder before 1901?"
    cases4 = D.classify_diagnostic_case(
        "q", gold_n,
        _label_dict(coverage=0, covered=[], missing=[["d1", 0], ["d1", 1]], safe=False),
        [{"seed": 101, "answer": "Alice", "citations": [], "error": None}])
    hit = next(c for c in cases4 if c["category"] == "negation_or_time_uncovered")
    assert hit["detail"]["detection"] == "question_keyword_heuristic"


def test_diagnostic_probe_inconsistent():
    gold = private_gold()
    cases = D.classify_diagnostic_case(
        "q", gold, _label_dict(safe=False),
        [{"seed": 101, "answer": "Alice", "citations": [], "error": None},
         {"seed": 202, "answer": "Alice Miller", "citations": [], "error": None}])
    assert "probe_inconsistent" in [c["category"] for c in cases]
    # 轨迹终态行（非固定 seed 试答）不参与不一致性判定
    cases2 = D.classify_diagnostic_case(
        "q", gold, _label_dict(safe=False),
        [{"seed": 101, "answer": "Alice", "citations": [], "error": None},
         {"seed": "trajectory_final", "answer": "Alice Miller", "citations": [], "error": None}])
    assert "probe_inconsistent" not in [c["category"] for c in cases2]


def test_build_diagnostic_set_aggregates_and_is_not_sft_positive():
    gold = private_gold()
    entries = [{
        "query_id": "q", "question": gold["question"], "private_gold": gold,
        "label": _label_dict(coverage=0, covered=[], missing=[["d1", 0], ["d1", 1]],
                             safe=False, citation_ok=False),
        "trials": [{"seed": 101, "answer": "Alice", "citations": [], "error": None}],
    }]
    out = D.build_diagnostic_set(entries)
    assert out["n_cases"] == 1
    assert out["counts"]["answer_correct_support_missing"] == 1
    assert "SFT 正例" in out["note"]
