"""evaluation/runner.py 单测（05 §7-§8）：trace schema 精确字段、三种时间、
TTFT/TPOT/cache null 口径、真实 deadline、termination_reason 枚举、latency_load8、
replay 标注与 NOT_RUN 不编造。全合成 episode + mock client，无 GPU。
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

from search_agent_latency.evaluation.runner import (NULLABLE_BACKEND_METRICS, TRACE_FIELDS,
                                                    run_eval)
from search_agent_latency.protocols.messages import render_tool_call_qwen3_coder
from search_agent_latency.protocols.visibility import TERMINATION_REASONS


class FakeCounter:
    def count(self, text: str) -> int:
        return len(str(text).split())

    def encode(self, text: str) -> list[int]:
        return list(range(len(str(text).split())))

    def decode(self, ids: list[int]) -> str:
        raise RuntimeError("fake counter cannot decode")


def final_text(answer: str = "Alice", doc_id: str = "d1", sid: int = 0) -> str:
    return json.dumps({"answer": answer,
                       "citations": [{"doc_id": doc_id, "sentence_ids": [sid]}]},
                      ensure_ascii=False, separators=(",", ":"))


class FakeModel:
    """脚本化模型 client：按调用顺序返回文本或 {text + 后端指标}。"""

    def __init__(self, responses: list):
        self.responses = list(responses)
        self.calls = 0

    def generate(self, messages, seed=0, max_tokens=512):
        resp = self.responses[min(self.calls, len(self.responses) - 1)]
        self.calls += 1
        return resp


class FakeRetrieval:
    def __init__(self, delay_first_search_s: float = 0.0):
        self.delay_first_search_s = delay_first_search_s
        self.searches = 0

    def search(self, query, top_k=5):
        self.searches += 1
        if self.delay_first_search_s and self.searches == 1:
            time.sleep(self.delay_first_search_s)
        return [
            {"doc_id": "d1", "title": "Mill", "rank": 1, "score": 1.0,
             "preview_text": "Alice built the old mill"},
            {"doc_id": "d2", "title": "Annex", "rank": 2, "score": 0.5,
             "preview_text": "the annex opened later"},
        ]

    def read(self, doc_id, start_sid=0, start_offset=0, expand=False):
        text = "Alice built the old mill"
        return {"doc_id": doc_id, "title": "Mill",
                "window_start": {"sid": start_sid, "offset": start_offset},
                "next_cursor": None,
                "sentences": [{"sid": 0, "text": text, "start_offset": 0,
                               "end_offset": len(text), "is_complete": True}],
                "token_count": 5}


QUERIES = [{"query_id": "q1", "question": "Who founded the mill?"}]


def _run(tmp_path: Path, *, experiment="A", profile="latency_single", model=None,
         retrieval=None, queries=None, **kwargs):
    out = tmp_path / "eval_out"
    return run_eval(experiment, "rl", profile, str(out),
                    model_client=model, retrieval_client=retrieval,
                    queries=queries, counter=FakeCounter(), **kwargs), out


# ---------------------------------------------------------------------------
# trace schema 与事件
# ---------------------------------------------------------------------------

def test_trace_schema_exact_fields_and_events(tmp_path):
    model = FakeModel([
        render_tool_call_qwen3_coder("search", {"query": "mill founder", "top_k": 5}),
        render_tool_call_qwen3_coder("read", {"doc_id": "d1", "start_sid": 0,
                                              "start_offset": 0, "expand": False}),
        final_text(),
    ])
    summary, out = _run(tmp_path, model=model, retrieval=FakeRetrieval(),
                        queries=QUERIES)
    assert summary["status"] == "OK"
    rows = [json.loads(l) for l in (out / "trace.jsonl").read_text().splitlines() if l.strip()]
    assert rows, "trace must not be empty"
    for row in rows:
        assert tuple(row.keys()) == TRACE_FIELDS  # 精确 15 字段、顺序固定
    events = [r["event"] for r in rows]
    assert "episode_start" in events and "llm_end" in events
    assert "tool_end" in events and "final" in events and "episode_end" in events
    tool_rows = [r for r in rows if r["event"] == "tool_end"]
    assert [r["tool"] for r in tool_rows] == ["search", "read"]
    assert tool_rows[0]["call_index"] == 0 and tool_rows[1]["call_index"] == 1
    # monotonic clock：start_ns < end_ns 且非负
    for r in rows:
        if r["start_ns"] is not None and r["end_ns"] is not None:
            assert 0 <= r["start_ns"] <= r["end_ns"]
    # 哈希真实（非占位）
    for r in tool_rows:
        assert r["input_hash"] and r["output_hash"]


def test_three_time_dimensions_recorded(tmp_path):
    model = FakeModel([
        render_tool_call_qwen3_coder("search", {"query": "mill founder", "top_k": 5}),
        final_text(),
    ])
    summary, out = _run(tmp_path, model=model, retrieval=FakeRetrieval(), queries=QUERIES)
    rec = json.loads((out / "episodes.jsonl").read_text().splitlines()[0])
    assert rec["t_e2e_s"] > 0
    assert rec["t_first_final_content_s"] is not None
    assert 0 < rec["t_first_final_content_s"] <= rec["t_e2e_s"] + 1e-6
    assert rec["tool_time_s"] > 0
    assert rec["llm_time_s"] > 0
    timing = summary["timing"]
    assert timing["t_e2e_s"]["n"] == 1
    assert timing["t_e2e_s"]["p50"] is not None
    assert timing["tool_time_s"]["n"] == 1
    # “正在搜索”类前言不算首个答案：首轮工具回合未设 t_first_final_content
    rows = [json.loads(l) for l in (out / "trace.jsonl").read_text().splitlines() if l.strip()]
    first_llm = next(r for r in rows if r["event"] == "llm_end")
    assert first_llm["raw_tokens"] > 0


def test_backend_metrics_null_when_not_provided(tmp_path):
    model = FakeModel([
        render_tool_call_qwen3_coder("search", {"query": "mill founder", "top_k": 5}),
        final_text(),
    ])
    summary, out = _run(tmp_path, model=model, retrieval=FakeRetrieval(), queries=QUERIES)
    rec = json.loads((out / "episodes.jsonl").read_text().splitlines()[0])
    assert rec["llm_ttft_s"] is None
    assert rec["llm_tpot_s"] is None
    for key in ("prefill_tokens", "decode_tokens",
                "actual_uncached_input_tokens", "prefix_cache_hits"):
        assert rec[key] is None, key
    assert summary["backends"]["prefill_decode_split"] is None
    assert summary["backends"]["cache_hits"] is None

    # 后端显式提供时才填
    model2 = FakeModel([
        {"text": final_text(), "ttft_s": 0.01, "tpot_s": 0.002,
         "prefill_tokens": 120, "decode_tokens": 30, "prefix_cache_hits": 7},
    ])
    summary2, out2 = _run(tmp_path, model=model2, retrieval=FakeRetrieval(),
                          queries=QUERIES)
    rec2 = json.loads((out2 / "episodes.jsonl").read_text().splitlines()[0])
    assert rec2["llm_ttft_s"] == pytest.approx(0.01)
    assert rec2["llm_tpot_s"] == pytest.approx(0.002)
    assert rec2["prefill_tokens"] == 120 and rec2["prefix_cache_hits"] == 7
    assert set(NULLABLE_BACKEND_METRICS) >= {"ttft_s", "prefix_cache_hits"}


# ---------------------------------------------------------------------------
# 终止原因 / deadline / 失败保留
# ---------------------------------------------------------------------------

def test_timeout_keeps_real_deadline(tmp_path):
    model = FakeModel([final_text()])
    summary, out = _run(tmp_path, model=model, retrieval=FakeRetrieval(), queries=QUERIES,
                        budget={**_base_budget(), "episode_deadline_s": 0.0})
    assert summary["status"] == "OK"  # 执行完成；episode 级超时被如实记录
    rec = json.loads((out / "episodes.jsonl").read_text().splitlines()[0])
    assert rec["termination_reason"] == "episode_timeout"
    assert rec["termination_reason"] in TERMINATION_REASONS
    assert rec["status"] == "timeout"
    assert rec["failure"]["deadline_s"] == 0.0
    assert rec["deadline_s"] == 0.0
    fails = [json.loads(l) for l in (out / "failures.jsonl").read_text().splitlines() if l.strip()]
    assert fails and fails[0]["deadline_s"] == 0.0
    assert summary["counts"]["timeout"] == 1


def _base_budget() -> dict:
    from search_agent_latency.config import BUDGET_CONTRACT

    return dict(BUDGET_CONTRACT)


def test_malformed_final_leads_to_budget_forced_final(tmp_path):
    model = FakeModel(["not json at all"])
    summary, out = _run(tmp_path, model=model, retrieval=FakeRetrieval(), queries=QUERIES)
    rec = json.loads((out / "episodes.jsonl").read_text().splitlines()[0])
    assert rec["termination_reason"] in TERMINATION_REASONS
    assert rec["termination_reason"] == "budget_forced_final"
    assert rec["status"] == "error"
    assert rec["failure"] is not None
    assert rec["failure"]["deadline_s"] is not None  # 保留真实 deadline
    for reason in summary["termination_reasons"]:
        assert reason in TERMINATION_REASONS


def test_model_error_is_infrastructure_error(tmp_path):
    class Boom:
        def generate(self, messages, seed=0, max_tokens=512):
            raise RuntimeError("endpoint gone")

    summary, out = _run(tmp_path, model=Boom(), retrieval=FakeRetrieval(), queries=QUERIES)
    rec = json.loads((out / "episodes.jsonl").read_text().splitlines()[0])
    assert rec["termination_reason"] == "infrastructure_error"
    assert "endpoint gone" in rec["failure"]["reason"] + rec["failure"]["detail"]


# ---------------------------------------------------------------------------
# 超额调用反馈 / 批次顺序稳定
# ---------------------------------------------------------------------------

def test_batch_tool_order_stable_despite_response_jitter(tmp_path):
    two_calls = (render_tool_call_qwen3_coder("search", {"query": "slow query", "top_k": 5})
                 + render_tool_call_qwen3_coder("search", {"query": "fast query", "top_k": 5}))
    model = FakeModel([two_calls, final_text()])
    # 第一项响应慢、第二项快：tool messages 顺序仍按模型输出顺序
    summary, out = _run(tmp_path, experiment="B", model=model,
                        retrieval=FakeRetrieval(delay_first_search_s=0.05),
                        queries=QUERIES)
    rows = [json.loads(l) for l in (out / "trace.jsonl").read_text().splitlines() if l.strip()]
    tool_rows = [r for r in rows if r["event"] == "tool_end"]
    assert [r["call_index"] for r in tool_rows] == [0, 1]
    assert all(r["tool"] == "search" for r in tool_rows)


def test_too_many_calls_gives_recoverable_error_not_silent_truncation(tmp_path):
    three = "".join(render_tool_call_qwen3_coder("search", {"query": f"q{i}", "top_k": 5})
                    for i in range(3))
    model = FakeModel([three, final_text()])
    summary, out = _run(tmp_path, model=model, retrieval=FakeRetrieval(), queries=QUERIES)
    rows = [json.loads(l) for l in (out / "trace.jsonl").read_text().splitlines() if l.strip()]
    assert not [r for r in rows if r["event"] == "tool_end"]  # 超额批次未执行
    rec = json.loads((out / "episodes.jsonl").read_text().splitlines()[0])
    # 后续模型可恢复：下一回合给出 final
    assert rec["protocol_ok"] is True


# ---------------------------------------------------------------------------
# profile / replay / NOT_RUN
# ---------------------------------------------------------------------------

def test_latency_load8_runs_eight_concurrent_episodes(tmp_path):
    model = FakeModel([
        render_tool_call_qwen3_coder("search", {"query": "mill founder", "top_k": 5}),
        final_text(),
    ])
    queries = [{"query_id": f"q{i}", "question": f"question {i}"} for i in range(8)]
    summary, out = _run(tmp_path, profile="latency_load8", model=model,
                        retrieval=FakeRetrieval(), queries=queries)
    assert summary["counts"]["episodes"] == 8
    assert summary["profile"] == "latency_load8"
    recs = [json.loads(l) for l in (out / "episodes.jsonl").read_text().splitlines() if l.strip()]
    assert len(recs) == 8
    assert {r["query_id"] for r in recs} == {q["query_id"] for q in queries}
    assert summary["timing"]["t_e2e_s"]["n"] == 8


def test_replay_runs_are_flagged(tmp_path):
    model = FakeModel([final_text()])
    summary, out = _run(tmp_path, model=model, retrieval=FakeRetrieval(), queries=QUERIES,
                        replay=True)
    assert summary["replay_not_wallclock_claim"] is True
    rec = json.loads((out / "episodes.jsonl").read_text().splitlines()[0])
    assert rec["replay_not_wallclock_claim"] is True


def test_not_run_without_clients_writes_failures_and_no_fake_results(tmp_path):
    summary, out = _run(tmp_path, model=None, retrieval=None, queries=QUERIES)
    assert summary["status"] == "NOT_RUN"
    assert summary["counts"] == {"episodes": 0, "ok": 0, "failed": 0, "timeout": 0}
    assert summary["timing"] is None
    fails = [json.loads(l) for l in (out / "failures.jsonl").read_text().splitlines() if l.strip()]
    assert fails and fails[0]["status"] == "NOT_RUN"
    assert (out / "episodes.jsonl").read_text().strip() == ""
    assert (out / "trace.jsonl").read_text().strip() == ""
    assert (out / "summary.json").exists()
    # 不得编造任何指标
    assert "t_e2e_s" not in json.dumps(summary)


def test_unknown_profile_rejected(tmp_path):
    with pytest.raises(ValueError, match="profile"):
        run_eval("A", "rl", "latency_bogus", str(tmp_path / "x"),
                 model_client=FakeModel([final_text()]), retrieval_client=FakeRetrieval(),
                 queries=QUERIES, counter=FakeCounter())
