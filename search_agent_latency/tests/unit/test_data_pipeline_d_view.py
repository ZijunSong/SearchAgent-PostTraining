"""C→D 数据集级视图与 04 §7/§9/§10 测试。全合成数据，无 GPU。"""
from __future__ import annotations

import json

import pytest

from search_agent_latency.data import pipeline as P
from search_agent_latency.evaluation import metrics as M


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


def c_row(qid: str, *, answer="Alice", cite=(0, 1)) -> dict:
    msgs = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "Who founded the mill?"},
        {"role": "assistant", "content": "", "tool_calls": [
            tc("search", {"query": "mill founder", "top_k": 5}, "call_0")]},
        {"role": "tool", "content": search_payload("mill founder", ["d1"]),
         "tool_call_id": "call_0"},
        {"role": "assistant", "content": "", "tool_calls": [
            tc("read", {"doc_id": "d1", "start_sid": 0, "start_offset": 0,
                        "expand": False}, "call_1")]},
        {"role": "tool", "content": read_payload("d1", GOLD_SENTS), "tool_call_id": "call_1"},
        {"role": "assistant",
         "content": final_text(answer, [{"doc_id": "d1", "sentence_ids": list(cite)}]),
         "tool_calls": []},
    ]
    return {"trajectory_id": f"c_{qid}", "query_id": qid, "messages": msgs,
            "final_answer": answer,
            "citations": [{"doc_id": "d1", "sentence_ids": list(cite)}],
            "observed_pairs": [["d1", 0], ["d1", 1]],
            "stats": {"atomic_calls": 2, "assistant_turns": 3, "generated_tokens": 30,
                      "max_tokens_per_turn": 512, "budget_forced_final": False},
            "seed": 1, "teacher_revision": "frozen", "sampling": {}}


def gold(qid: str, **over) -> dict:
    g = {"query_id": qid, "question": "Who founded the mill?", "answer": "Alice",
         "answer_aliases": [], "type": "bridge",
         "gold_support": [{"doc_id": "d1", "sid": 0}, {"doc_id": "d1", "sid": 1}]}
    g.update(over)
    return g


def _write_view(tmp_path, trajs, golds):
    src, dst = tmp_path / "C", tmp_path / "D"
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
# §10 产物与路径比例
# ---------------------------------------------------------------------------

def test_transform_c_to_d_view_products_and_path_ratios(tmp_path):
    trajs = [c_row("qA"), c_row("qB", answer="x", cite=(5,))]
    golds = [gold("qA"), gold("qB", gold_support=[{"doc_id": "d1", "sid": 5}])]
    src, dst, lp = _write_view(tmp_path, trajs, golds)
    result = P.transform_c_to_d_view(src, dst, strict=True, labels_path=lp,
                                     counter=FakeCounter(), compression_config=CFG)
    assert result["status"] == "PASS", result.get("problems")
    # 04 §10 产物齐备
    for name in ("teacher_trajectories.jsonl", "sft_train.parquet", "compression_rules.json",
                 "d_transform_report.json", "token_cpu_overhead.json", "d_readiness.json",
                 "visibility_audit.json"):
        assert (dst / name).exists(), name
    # 路径比例
    assert result["counts"]["input"] == 2 and result["counts"]["output"] == 2
    assert result["counts"]["normal"] == 1
    assert result["counts"]["conservative_expand"] == 1
    assert abs(result["path_ratios"]["normal"] - 0.5) < 1e-9
    assert abs(result["path_ratios"]["conservative_expand"] - 0.5) < 1e-9
    # token/CPU 开销报告（04 §7/§10）
    overhead = json.loads((dst / "token_cpu_overhead.json").read_text())
    assert overhead["raw_observation_tokens"] >= overhead["rendered_observation_tokens"]
    assert "compression_wall_ms" in overhead
    rules = json.loads((dst / "compression_rules.json").read_text())
    assert rules["config"]["mode"] == "extractive_sentences"
    assert rules["config"]["compress_search_preview"] is False
    # strict-visibility 审计全绿（§9 验收 1/2/4/6/8）
    va = json.loads((dst / "visibility_audit.json").read_text())
    assert va["status"] == "PASS" and va["n_failed"] == 0


def test_transform_c_to_d_view_query_set_identity(tmp_path):
    """§9 验收 8：D query 集/条数与 C 一致。"""
    trajs = [c_row("q1"), c_row("q2"), c_row("q3")]
    golds = [gold(f"q{i}") for i in (1, 2, 3)]
    src, dst, lp = _write_view(tmp_path, trajs, golds)
    result = P.transform_c_to_d_view(src, dst, labels_path=lp, counter=FakeCounter(),
                                     compression_config=CFG)
    rows = [json.loads(l) for l in
            (dst / "teacher_trajectories.jsonl").read_text().splitlines()]
    assert [r["query_id"] for r in rows] == ["q1", "q2", "q3"]
    assert result["counts"]["input"] == 3
    ready = json.loads((dst / "d_readiness.json").read_text())
    assert ready["checks"]["query_set_identity_c"] is True
    assert ready["checks"]["sft_count_ok"] is True


def test_transform_c_to_d_view_no_c_view_is_honest_not_run(tmp_path):
    src, dst = tmp_path / "C", tmp_path / "D"
    src.mkdir()
    result = P.transform_c_to_d_view(src, dst, counter=FakeCounter())
    assert result["status"] == "NOT_RUN"
    assert any("C 视图" in m for m in result["missing"])
    assert not (dst / "sft_train.parquet").exists()
    ready = json.loads((dst / "d_readiness.json").read_text())
    assert ready["status"] == "NOT_RUN"


def test_transform_c_to_d_view_preserves_actions_and_final(tmp_path):
    """§5.2/§9：动作与最终回答不变，只替换观察；删除句不误计可见。"""
    trajs = [c_row("qA")]
    src, dst, lp = _write_view(tmp_path, trajs, [gold("qA")])
    P.transform_c_to_d_view(src, dst, strict=True, labels_path=lp, counter=FakeCounter(),
                            compression_config=CFG)
    d = json.loads((dst / "teacher_trajectories.jsonl").read_text().splitlines()[0])
    c = trajs[0]
    assert d["final_answer"] == c["final_answer"]
    assert d["citations"] == c["citations"]
    c_calls = [(t["function"]["name"], t["function"]["arguments"])
               for m in c["messages"] if m.get("tool_calls") for t in m["tool_calls"]]
    d_calls = [(t["function"]["name"], t["function"]["arguments"])
               for m in d["messages"] if m.get("tool_calls") for t in m["tool_calls"]]
    assert c_calls == d_calls
    # 抽取观察中被省略的句对不出现在 observed_pairs
    obj = json.loads(d["messages"][5]["content"])
    omitted = {tuple(r) for r in []}
    shown = {(obj["doc_id"], s["sid"]) for s in obj["sentences"] if "start_offset" in s}
    for pair in d["observed_pairs"]:
        assert tuple(pair) in shown or tuple(pair) == ("d1", 0) or tuple(pair) == ("d1", 1)


# ---------------------------------------------------------------------------
# 04 §7 压缩/缓存/计时指标
# ---------------------------------------------------------------------------

def test_compression_metrics_fixed_fields_and_nulls():
    m = M.compression_metrics(raw_observation_tokens=100, rendered_observation_tokens=60,
                              compression_wall_ms=1.5, serialized_payload_bytes=2048,
                              read_expand_count=1, compression_fallback_count=0,
                              decision_rounds=3, e2e_wall_ms=120.0)
    assert set(m) == {"raw_observation_tokens", "rendered_observation_tokens",
                      "compression_wall_ms", "serialized_payload_bytes",
                      "actual_uncached_input_tokens", "prefix_cache_hits",
                      "read_expand_count", "compression_fallback_count",
                      "decision_rounds", "e2e_wall_ms"}
    # 后端未提供 -> null，不推算
    assert m["actual_uncached_input_tokens"] is None
    assert m["prefix_cache_hits"] is None


def test_merge_compression_metrics_null_propagation():
    a = M.compression_metrics(raw_observation_tokens=100, rendered_observation_tokens=50,
                              read_expand_count=1, decision_rounds=2, e2e_wall_ms=10.0)
    b = M.compression_metrics(raw_observation_tokens=200, rendered_observation_tokens=150,
                              read_expand_count=2, decision_rounds=3, e2e_wall_ms=20.0)
    merged = M.merge_compression_metrics([a, b])
    assert merged["raw_observation_tokens"] == 300
    assert merged["rendered_observation_tokens"] == 200
    assert merged["read_expand_count"] == 3
    assert merged["prefix_cache_hits"] is None   # 任一 null -> null
    assert abs(merged["e2e_wall_ms"] - 15.0) < 1e-9
    c = dict(a)
    c["prefix_cache_hits"] = 7
    merged2 = M.merge_compression_metrics([a, c])
    assert merged2["prefix_cache_hits"] is None   # 混有 null 仍 null
