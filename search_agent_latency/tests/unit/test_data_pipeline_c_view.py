"""B→C 数据集级视图与 03 §8 验收测试：产物齐备、行为约束、部署无 private_labels。

全合成 B 视图 + mock 冻结教师，无 GPU。
"""
from __future__ import annotations

import json

import pytest

from search_agent_latency.data import pipeline as P
from search_agent_latency.transforms import early_stop as E


class FakeCounter:
    def count(self, text: str) -> int:
        return len(str(text).split())

    def encode(self, text: str) -> list[int]:
        return list(range(len(str(text).split())))

    def decode(self, ids: list[int]) -> str:
        raise RuntimeError("fake counter cannot decode")


D1_SENTS = ["Alice built the old mill", "It opened in 1901"]


def search_payload(query: str, doc_ids: list[str]) -> str:
    return json.dumps({
        "query": query, "results": [{"rank": i + 1, "doc_id": d, "title": f"T{i}",
                                     "preview_text": f"preview {d}", "is_preview": True}
                                    for i, d in enumerate(doc_ids)],
        "preview_note": "preview not evidence",
    }, ensure_ascii=False, separators=(",", ":"))


def read_payload(doc_id: str, sent_texts: list[str], spans: dict | None = None) -> str:
    sents = []
    for sid, text in enumerate(sent_texts):
        if spans and sid in spans:
            a, b = spans[sid]
            sents.append({"sid": sid, "text": text[a:b], "start_offset": a,
                          "end_offset": b, "is_complete": False})
        else:
            sents.append({"sid": sid, "text": text, "start_offset": 0,
                          "end_offset": len(text), "is_complete": True})
    return json.dumps({"doc_id": doc_id, "title": f"Title {doc_id}",
                       "window_start": {"sid": 0, "offset": 0}, "next_cursor": None,
                       "sentences": sents}, ensure_ascii=False, separators=(",", ":"))


def tc(name: str, args: dict, call_id: str) -> dict:
    return {"type": "function", "id": call_id,
            "function": {"name": name, "arguments": dict(args)}}


def final_text(answer: str, citations: list[dict]) -> str:
    return json.dumps({"answer": answer, "citations": citations},
                      ensure_ascii=False, separators=(",", ":"))


def b_trajectory(qid: str, *, extra_confirm_batch: bool = True) -> dict:
    msgs = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "Who founded the mill?"},
        {"role": "assistant", "content": "", "tool_calls": [
            tc("search", {"query": "mill founder", "top_k": 5}, "call_0")]},
        {"role": "tool", "content": search_payload("mill founder", ["d1", "d2"]),
         "tool_call_id": "call_0"},
        {"role": "assistant", "content": "", "tool_calls": [
            tc("read", {"doc_id": "d1", "start_sid": 0, "start_offset": 0, "expand": False},
               "call_1")]},
        {"role": "tool", "content": read_payload("d1", D1_SENTS), "tool_call_id": "call_1"},
    ]
    atomic = 2
    if extra_confirm_batch:
        msgs += [
            {"role": "assistant", "content": "", "tool_calls": [
                tc("search", {"query": "mill founder confirm", "top_k": 5}, "call_2")]},
            {"role": "tool", "content": search_payload("mill founder confirm", ["d1"]),
             "tool_call_id": "call_2"},
        ]
        atomic = 3
    msgs.append({"role": "assistant",
                 "content": final_text("Alice", [{"doc_id": "d1", "sentence_ids": [0, 1]}]),
                 "tool_calls": []})
    turns = sum(1 for m in msgs if m["role"] == "assistant")
    return {
        "trajectory_id": f"traj_{qid}", "query_id": qid, "messages": msgs,
        "final_answer": "Alice",
        "citations": [{"doc_id": "d1", "sentence_ids": [0, 1]}],
        "observed_pairs": [["d1", 0], ["d1", 1]],
        "stats": {"atomic_calls": atomic, "assistant_turns": turns,
                  "generated_tokens": 30, "max_tokens_per_turn": 512,
                  "budget_forced_final": False},
        "seed": 3, "teacher_revision": "frozen-teacher", "sampling": {"temperature": 0.7},
    }


def private_gold(qid: str) -> dict:
    return {"query_id": qid, "dataset": "hotpotqa", "split": "train",
            "question": "Who founded the mill?", "answer": "Alice",
            "answer_aliases": ["Alice Miller"], "type": "bridge",
            "gold_support": [{"doc_id": "d1", "sid": 0}, {"doc_id": "d1", "sid": 1}]}


def good_teacher(answer: str = "Alice", citations: list[dict] | None = None):
    cites = citations if citations is not None else [{"doc_id": "d1", "sentence_ids": [0, 1]}]

    def teacher(messages, seed=0, max_tokens=512):
        return final_text(answer, cites)

    return teacher


def non_anchor_qids(n: int) -> list[str]:
    out = []
    i = 0
    while len(out) < n:
        if not E.is_anchor(f"q{i}", E.DEFAULT_TRANSFORM_SEED):
            out.append(f"q{i}")
        i += 1
    return out


def _write_view(tmp_path, trajs, golds):
    src, dst = tmp_path / "B", tmp_path / "C"
    src.mkdir()
    with open(src / "teacher_trajectories.jsonl", "w") as f:
        for t in trajs:
            f.write(json.dumps(t, ensure_ascii=False) + "\n")
    lp = tmp_path / "labels.jsonl"
    with open(lp, "w") as f:
        for g in golds:
            f.write(json.dumps(g, ensure_ascii=False) + "\n")
    return src, dst, lp


# ---------------------------------------------------------------------------
# 端到端（03 §9 产物）
# ---------------------------------------------------------------------------

def test_transform_b_to_c_view_writes_all_03_9_products(tmp_path):
    qids = non_anchor_qids(2)
    trajs = [b_trajectory(q) for q in qids]
    golds = [private_gold(q) for q in qids]
    src, dst, lp = _write_view(tmp_path, trajs, golds)
    result = P.transform_b_to_c_view(src, dst, strict=True, frozen_teacher=good_teacher(),
                                     labels_path=lp, counter=FakeCounter())
    assert result["status"] == "PASS", result.get("problems")
    assert result["metrics"]["early_stop_sft_signal"] is True
    assert result["counts"]["transformed"] == 2
    # 03 §9 产物齐备
    for name in ("teacher_trajectories.jsonl", "sft_train.parquet",
                 "prefix_stop_labels.jsonl", "probe_trials.jsonl",
                 "early_stop_transform_report.json", "diagnostic_negatives.jsonl",
                 "c_readiness.json", "leakage_audit.json"):
        assert (dst / name).exists(), name
    assert (dst / "qa_export" / "qa_export_report.json").exists()
    leak = json.loads((dst / "leakage_audit.json").read_text())
    assert leak["status"] == "PASS"
    assert {c["check"] for c in leak["checks"]} >= {
        "probe_input_matches_online", "trial_replay_without_suffix",
        "hidden_doc_not_counted", "partial_sentence_not_visible",
        "bad_sid_citation_rejected", "tool_error_answer_not_positive",
        "no_label_concat_in_prompt", "eval_queries_not_in_training_lineage"}
    # 试答日志 provenance
    trials = [json.loads(l) for l in (dst / "probe_trials.jsonl").read_text().splitlines()]
    assert trials and all(t["trial_input_hash"] and t["messages"] and t["evaluation"]
                          for t in trials)
    # C 轨迹：一题一条、query 集与 B 一致
    rows = [json.loads(l) for l in (dst / "teacher_trajectories.jsonl").read_text().splitlines()]
    assert [r["query_id"] for r in rows] == qids
    ready = json.loads((dst / "c_readiness.json").read_text())
    assert ready["checks"]["query_set_identity_b"] is True
    assert ready["checks"]["sft_count_ok"] is True
    assert ready["checks"]["leakage_audit_status"] == "PASS"
    report = json.loads((dst / "early_stop_transform_report.json").read_text())
    assert set(report["metrics_03_7"]) >= {
        "prefixes_scanned", "prefixes_probed", "safe_stop_transform_rate",
        "saved_atomic_calls_in_sft", "saved_decision_rounds_in_sft",
        "natural_final_rate", "budget_forced_final_rate", "premature_final_rate",
        "post_coverage_extra_rounds_mean"}


def test_transform_b_to_c_view_early_stop_reduces_rounds(tmp_path):
    qids = non_anchor_qids(1)
    src, dst, lp = _write_view(tmp_path, [b_trajectory(qids[0])], [private_gold(qids[0])])
    result = P.transform_b_to_c_view(src, dst, frozen_teacher=good_teacher(),
                                     labels_path=lp, counter=FakeCounter())
    assert result["metrics"]["saved_decision_rounds_in_sft"] >= 1
    rows = [json.loads(l) for l in (dst / "teacher_trajectories.jsonl").read_text().splitlines()]
    # 早停：去掉冗余 confirm 批（B 4 个 assistant 轮 -> C 3 个）
    assert sum(1 for m in rows[0]["messages"] if m["role"] == "assistant") == 3
    # 试答约束不进训练输入（03 §4.2：不保留为训练中的额外 user 指令）
    for m in rows[0]["messages"]:
        if m["role"] == "user":
            assert "final JSON" not in str(m.get("content") or "")


def test_transform_b_to_c_view_no_teacher_is_honest_not_run(tmp_path):
    qids = non_anchor_qids(1)
    src, dst, lp = _write_view(tmp_path, [b_trajectory(qids[0])], [private_gold(qids[0])])
    monkey = pytest.MonkeyPatch()
    try:
        monkey.delenv("SAL_TEACHER_ENDPOINTS", raising=False)
        result = P.transform_b_to_c_view(src, dst, frozen_teacher=None,
                                         labels_path=lp, counter=FakeCounter())
    finally:
        monkey.undo()
    assert result["status"] == "NOT_RUN"
    assert any("冻结教师" in m or "teacher" in m.lower() for m in result["missing"])
    assert not (dst / "sft_train.parquet").exists()   # 不伪造标签/轨迹
    assert not (dst / "probe_trials.jsonl").exists()
    ready = json.loads((dst / "c_readiness.json").read_text())
    assert ready["status"] == "NOT_RUN"


# ---------------------------------------------------------------------------
# 03 §8 行为
# ---------------------------------------------------------------------------

def test_correct_answer_but_insufficient_never_becomes_stop(tmp_path):
    """答对但缺证据/引用不合格不得成为早停监督（03 §8）；进诊断集，不进 SFT 正例。"""
    qids = non_anchor_qids(1)
    # 教师答对但伪造引用（sid 9 不存在于前缀）=> citation_ok=0
    bad_teacher = good_teacher(answer="Alice",
                               citations=[{"doc_id": "d1", "sentence_ids": [9]}])
    src, dst, lp = _write_view(tmp_path, [b_trajectory(qids[0])], [private_gold(qids[0])])
    result = P.transform_b_to_c_view(src, dst, strict=True, frozen_teacher=bad_teacher,
                                     labels_path=lp, counter=FakeCounter())
    assert result["counts"]["transformed"] == 0
    rows = [json.loads(l) for l in (dst / "teacher_trajectories.jsonl").read_text().splitlines()]
    # 保留 B 原轨迹（含 confirm 批）——不把错误答案当 SFT 正例
    assert sum(1 for m in rows[0]["messages"] if m["role"] == "assistant") == 4
    # 答对但不充分进 QA 导出/诊断，且裁决理由可见
    insuff = [json.loads(l) for l in
              (dst / "qa_export" / "correct_but_insufficient.jsonl").read_text().splitlines()]
    assert insuff and insuff[0]["verdict_reasons"]
    assert all(r.get("label", {}).get("safe_stop") is not True for r in insuff)


def test_early_stop_sft_signal_false_when_no_safe_prefix(tmp_path):
    """全数据无可提前前缀：如实记录 early_stop_sft_signal=false，C==B（03 §8）。"""
    qids = non_anchor_qids(2)
    wrong = good_teacher(answer="Wrong Answer")
    src, dst, lp = _write_view(tmp_path, [b_trajectory(q) for q in qids],
                               [private_gold(q) for q in qids])
    result = P.transform_b_to_c_view(src, dst, frozen_teacher=wrong,
                                     labels_path=lp, counter=FakeCounter())
    assert result["metrics"]["early_stop_sft_signal"] is False
    assert result["counts"]["transformed"] == 0
    b_rows = [json.loads(l) for l in (src / "teacher_trajectories.jsonl").read_text().splitlines()]
    c_rows = [json.loads(l) for l in (dst / "teacher_trajectories.jsonl").read_text().splitlines()]
    assert [r["messages"] for r in c_rows] == [r["messages"] for r in b_rows]
    report = json.loads((dst / "early_stop_transform_report.json").read_text())
    assert report["metrics_03_7"]["early_stop_sft_signal"] is False


def test_anchor_query_keeps_b(tmp_path):
    anchor = None
    i = 0
    while anchor is None:
        if E.is_anchor(f"q{i}", E.DEFAULT_TRANSFORM_SEED):
            anchor = f"q{i}"
        i += 1
    src, dst, lp = _write_view(tmp_path, [b_trajectory(anchor)], [private_gold(anchor)])
    result = P.transform_b_to_c_view(src, dst, frozen_teacher=good_teacher(),
                                     labels_path=lp, counter=FakeCounter())
    assert result["counts"]["anchor"] == 1
    assert result["counts"]["transformed"] == 0
    rows = [json.loads(l) for l in (dst / "teacher_trajectories.jsonl").read_text().splitlines()]
    assert sum(1 for m in rows[0]["messages"] if m["role"] == "assistant") == 4  # 原 B


# ---------------------------------------------------------------------------
# 03 §8 部署：完全不加载 private_labels，仍可自主终止
# ---------------------------------------------------------------------------

def test_deployment_agent_terminates_without_private_labels(tmp_path, monkeypatch):
    import inspect

    from search_agent_latency.agent import executor, loop, termination, token_wiring
    from search_agent_latency.agent.loop import run_episode

    # 静态：agent 部署层不引用 private labels / gold 支持
    for mod in (loop, executor, termination, token_wiring):
        src_text = inspect.getsource(mod)
        for token in ("private_labels", "private_gold", "gold_support", "labels.jsonl",
                      "oracle_can_stop"):
            assert token not in src_text, f"{mod.__name__} 引用了 {token}"

    # 动态：labels 目录不可用仍自然终止
    monkeypatch.setenv("SAL_PRIVATE_LABELS_DIR", str(tmp_path / "nonexistent_labels"))

    class FakeClient:
        async def search(self, query: str, top_k: int = 5) -> dict:
            return {"results": [{"doc_id": "d_x", "title": "t", "rank": 0}]}

        async def read(self, doc_id: str, start_sid: int = 0, start_offset: int = 0,
                       expand: bool = False) -> dict:
            return {"fragments": [{"sid": 0, "start_offset": 0, "end_offset": 5,
                                   "text": "hello"}],
                    "window_start": {"sid": start_sid, "offset": start_offset},
                    "next_cursor": None}

    def model(msgs, turn):
        return '{"answer":"42","citations":[]}'

    cfg = {"agent": {"max_calls_per_turn": 1}, "budget": {}}
    ex = executor.ToolExecutor(FakeClient(), mode="serial", max_calls_per_turn=1)
    res = run_episode(model, "what?", "q_dep", ex, cfg, seed=1)
    assert res.state.termination_reason == "natural_final"
    assert res.final_answer["answer"] == "42"
