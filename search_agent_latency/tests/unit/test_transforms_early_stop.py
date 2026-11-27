"""transforms/early_stop.py 单测（03 §3-§6）：前缀切分/排除、coverage、试答 provenance、
保守判定、停止轨迹、anchor/no-op/回退与八条泄漏检查。全合成数据 + mock，无 GPU。
"""
from __future__ import annotations

import json

import pytest

from search_agent_latency.transforms import early_stop as E


class FakeCounter:
    def count(self, text: str) -> int:
        return len(str(text).split())

    def encode(self, text: str) -> list[int]:
        return list(range(len(str(text).split())))

    def decode(self, ids: list[int]) -> str:
        raise RuntimeError("fake counter cannot decode")


# ---------------------------------------------------------------------------
# 合成构件
# ---------------------------------------------------------------------------

def search_payload(query: str, doc_ids: list[str]) -> str:
    return json.dumps({
        "query": query,
        "results": [{"rank": i + 1, "doc_id": d, "title": f"T{i}",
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
    return json.dumps({
        "doc_id": doc_id, "title": f"Title {doc_id}",
        "window_start": {"sid": 0, "offset": 0}, "next_cursor": None,
        "sentences": sents,
    }, ensure_ascii=False, separators=(",", ":"))


def tc(name: str, args: dict, call_id: str) -> dict:
    return {"type": "function", "id": call_id,
            "function": {"name": name, "arguments": dict(args)}}


def final_text(answer: str, citations: list[dict]) -> str:
    return json.dumps({"answer": answer, "citations": citations},
                      ensure_ascii=False, separators=(",", ":"))


D1_SENTS = ["Alice built the old mill", "It opened in 1901"]


def b_trajectory(*, extra_confirm_batch: bool = True, read_spans: dict | None = None) -> dict:
    """B 轨迹：search -> read d1（完整覆盖 gold 支持句）-> [冗余 confirm] -> final。"""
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
        {"role": "tool", "content": read_payload("d1", D1_SENTS, spans=read_spans),
         "tool_call_id": "call_1"},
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
        "trajectory_id": "traj_b_1",
        "query_id": "qB",
        "messages": msgs,
        "final_answer": "Alice",
        "citations": [{"doc_id": "d1", "sentence_ids": [0, 1]}],
        "observed_pairs": [["d1", 0], ["d1", 1]],
        "stats": {"atomic_calls": atomic, "assistant_turns": turns,
                  "generated_tokens": 30, "max_tokens_per_turn": 512,
                  "budget_forced_final": False},
        "seed": 3,
        "teacher_revision": "frozen-teacher",
        "sampling": {"temperature": 0.7},
    }


def private_gold() -> dict:
    return {"answer": "Alice", "answer_aliases": ["Alice Miller"],
            "gold_support": [{"doc_id": "d1", "sid": 0}, {"doc_id": "d1", "sid": 1}]}


def good_teacher_factory(answer: str = "Alice",
                         citations: list[dict] | None = None):
    cites = citations or [{"doc_id": "d1", "sentence_ids": [0, 1]}]

    def teacher(messages, seed=0, max_tokens=512):
        return final_text(answer, cites)

    return teacher


def non_anchor_qid(seed: int = E.DEFAULT_TRANSFORM_SEED) -> str:
    i = 0
    while E.is_anchor(f"q{i}", seed):
        i += 1
    return f"q{i}"


def anchor_qid(seed: int = E.DEFAULT_TRANSFORM_SEED) -> str:
    i = 0
    while not E.is_anchor(f"q{i}", seed):
        i += 1
    return f"q{i}"


# ---------------------------------------------------------------------------
# enumerate_prefixes
# ---------------------------------------------------------------------------

def test_enumerate_prefixes_only_at_batch_boundaries():
    traj = b_trajectory()
    prefixes = E.enumerate_prefixes(traj)
    assert [p.batch_id for p in prefixes] == [1, 2, 3]
    assert all(p.eligible for p in prefixes)
    # 每个前缀以完整工具批次结束（最后一条是 tool 消息）
    for p in prefixes:
        assert p.messages[-1]["role"] == "tool"
    # round_index 单调
    assert [p.round_index for p in prefixes] == [1, 2, 3]


def test_enumerate_prefixes_excludes_budget_forced_and_parse_error():
    traj = b_trajectory()
    traj["stats"]["budget_forced_final"] = True
    assert all(not p.eligible for p in E.enumerate_prefixes(traj))
    assert any("budget_forced_final" in r for p in E.enumerate_prefixes(traj)
               for r in p.exclusion_reasons)

    traj2 = b_trajectory()
    traj2["messages"].insert(6, {"role": "tool", "content": "{\"error\": {}}",
                                 "tool_call_id": "call_protocol"})
    assert all(not p.eligible for p in E.enumerate_prefixes(traj2))
    assert any("unrepaired_parse_error" in r for p in E.enumerate_prefixes(traj2)
               for r in p.exclusion_reasons)


# ---------------------------------------------------------------------------
# visible_gold_coverage
# ---------------------------------------------------------------------------

def test_coverage_full_and_partial():
    traj = b_trajectory()
    prefixes = E.enumerate_prefixes(traj)
    cov1 = E.visible_gold_coverage(prefixes[0], private_gold())
    assert cov1.coverage == 0  # read 之前只有 search 预览，不计完整句证据
    cov2 = E.visible_gold_coverage(prefixes[1], private_gold())
    assert cov2.coverage == 1
    assert set(cov2.covered) == {("d1", 0), ("d1", 1)}

    # 只呈现支持句的一半 -> coverage=0（03 §6 检查 4）
    traj_half = b_trajectory(read_spans={1: (0, 5)})
    prefixes_half = E.enumerate_prefixes(traj_half)
    cov_half = E.visible_gold_coverage(prefixes_half[1], private_gold())
    assert cov_half.coverage == 0
    assert ("d1", 1) in cov_half.missing


def test_coverage_hidden_doc_in_store_not_counted():
    # 支持句存在于 doc store（gold 知道句长）但未呈现 -> 0（03 §6 检查 3）
    gold = dict(private_gold())
    gold["gold_support"] = [{"doc_id": "d_hidden", "sid": 0}]
    gold["sentence_lengths"] = {"d_hidden#0": 12}
    traj = b_trajectory()
    prefixes = E.enumerate_prefixes(traj)
    assert E.visible_gold_coverage(prefixes[1], gold).coverage == 0


# ---------------------------------------------------------------------------
# probe_answer
# ---------------------------------------------------------------------------

def test_probe_answer_saves_provenance():
    traj = b_trajectory()
    prefix = E.enumerate_prefixes(traj)[1]
    counts: dict[str, int] = {}
    trial = E.probe_answer(prefix.messages, good_teacher_factory(), E.FIXED_PROBE_SEEDS[0],
                           counter=FakeCounter(), probe_counts=counts)
    assert trial.error is None
    assert trial.answer == "Alice"
    assert trial.trial_input_hash == E.sha256_json([dict(m) for m in prefix.messages])
    assert trial.messages == [dict(m) for m in prefix.messages]
    assert trial.sampling["seed"] == E.FIXED_PROBE_SEEDS[0]
    assert trial.sampling["max_tokens"] == 512
    # 每前缀最多 2 次
    E.probe_answer(prefix.messages, good_teacher_factory(), E.FIXED_PROBE_SEEDS[1],
                   counter=FakeCounter(), probe_counts=counts)
    with pytest.raises(ValueError, match="probe budget"):
        E.probe_answer(prefix.messages, good_teacher_factory(), E.FIXED_PROBE_SEEDS[0],
                       counter=FakeCounter(), probe_counts=counts)


def test_probe_answer_rejects_non_fixed_seed_and_token_cap():
    traj = b_trajectory()
    prefix = E.enumerate_prefixes(traj)[1]
    with pytest.raises(ValueError, match="probe seed"):
        E.probe_answer(prefix.messages, good_teacher_factory(), 7, counter=FakeCounter())

    long_answer = " ".join(["word"] * 600)

    def long_teacher(messages, seed=0, max_tokens=512):
        return final_text(long_answer, [])

    trial = E.probe_answer(prefix.messages, long_teacher, E.FIXED_PROBE_SEEDS[0],
                           counter=FakeCounter())
    assert trial.error == "answer_exceeds_token_cap"


# ---------------------------------------------------------------------------
# judge_prefix
# ---------------------------------------------------------------------------

def _two_good_trials(prefix) -> list:
    return [E.probe_answer(prefix.messages, good_teacher_factory(), seed,
                           counter=FakeCounter())
            for seed in E.FIXED_PROBE_SEEDS]


def test_judge_prefix_safe_stop_requires_all_four():
    traj = b_trajectory()
    prefix = E.enumerate_prefixes(traj)[1]
    label = E.judge_prefix(prefix, _two_good_trials(prefix), private_gold())
    assert label.safe_stop
    assert (label.coverage, label.answer_ok, label.citation_ok, label.stable) == (1, True, True, True)


def test_judge_prefix_not_stable_with_single_seed():
    traj = b_trajectory()
    prefix = E.enumerate_prefixes(traj)[1]
    one = [E.probe_answer(prefix.messages, good_teacher_factory(), E.FIXED_PROBE_SEEDS[0],
                          counter=FakeCounter())]
    label = E.judge_prefix(prefix, one, private_gold())
    assert not label.safe_stop
    assert not label.stable


def test_judge_prefix_rejects_wrong_answer_and_fabricated_citation():
    traj = b_trajectory()
    prefix = E.enumerate_prefixes(traj)[1]
    bad_ans = [E.probe_answer(prefix.messages, good_teacher_factory(answer="Bob"), seed,
                              counter=FakeCounter())
               for seed in E.FIXED_PROBE_SEEDS]
    label = E.judge_prefix(prefix, bad_ans, private_gold())
    assert not label.safe_stop
    assert not label.answer_ok

    bad_cite = [E.probe_answer(prefix.messages,
                               good_teacher_factory(citations=[{"doc_id": "d1",
                                                                "sentence_ids": [9]}]),
                               seed, counter=FakeCounter())
                for seed in E.FIXED_PROBE_SEEDS]
    label2 = E.judge_prefix(prefix, bad_cite, private_gold())
    assert not label2.citation_ok
    assert any("citation" in r for r in label2.reasons)


# ---------------------------------------------------------------------------
# build_stopped_trajectory
# ---------------------------------------------------------------------------

def test_build_stopped_trajectory_keeps_real_prefix_and_first_qualifying_answer():
    traj = b_trajectory()
    prefix = E.enumerate_prefixes(traj)[1]
    trials = _two_good_trials(prefix)
    stopped = E.build_stopped_trajectory(prefix, trials[0], source_trajectory=traj,
                                         counter=FakeCounter())
    assert stopped["messages"][: len(prefix.messages)] == prefix.messages
    assert stopped["messages"][-1]["role"] == "assistant"
    assert json.loads(stopped["messages"][-1]["content"])["answer"] == "Alice"
    assert stopped["stats"]["atomic_calls"] == 2  # 原轨迹 3，去掉冗余 confirm 批次
    assert stopped["stats"]["assistant_turns"] == 3  # prefix 2 轮 + final
    assert stopped["transform_provenance"]["trial_input_hash"] == trials[0].trial_input_hash


# ---------------------------------------------------------------------------
# transform_b_to_c
# ---------------------------------------------------------------------------

def test_transform_b_to_c_applies_early_stop_and_saves_rounds():
    traj = b_trajectory()
    traj["query_id"] = non_anchor_qid()
    result = E.transform_b_to_c(traj, private_gold(), good_teacher_factory(),
                                counter=FakeCounter())
    rep = result.report
    assert rep["safe_stop_applied"] is True
    assert rep["anchor"] is False
    assert rep["prefixes_scanned"] == 3
    assert rep["prefixes_probed"] >= 1
    assert rep["saved_atomic_calls_in_sft"] == 1
    assert rep["saved_decision_rounds_in_sft"] == 1
    # 最终轨迹 = 真实 prefix + 试答 final
    assert result.trajectory["messages"][-1]["role"] == "assistant"
    assert result.trajectory["stats"]["atomic_calls"] == 2


def test_transform_b_to_c_anchor_keeps_b():
    traj = b_trajectory()
    traj["query_id"] = anchor_qid()
    result = E.transform_b_to_c(traj, private_gold(), good_teacher_factory(),
                                counter=FakeCounter())
    assert result.report["anchor"] is True
    assert result.trajectory == traj


def test_transform_b_to_c_noop_when_no_actual_reduction():
    traj = b_trajectory(extra_confirm_batch=False)  # 只有一个批次：早停不减少任何调用/轮数
    traj["query_id"] = non_anchor_qid()
    result = E.transform_b_to_c(traj, private_gold(), good_teacher_factory(),
                                counter=FakeCounter())
    assert result.report["noop"] is True
    assert result.trajectory == traj


def test_transform_b_to_c_fallback_when_no_safe_prefix():
    traj = b_trajectory()
    traj["query_id"] = non_anchor_qid()
    result = E.transform_b_to_c(traj, private_gold(),
                                good_teacher_factory(answer="Wrong"),
                                counter=FakeCounter())
    assert result.report["safe_stop_applied"] is False
    assert any("no_safe_prefix" in r for r in result.report["reject_reasons"])
    assert result.trajectory == traj


def test_transform_dataset_b_to_c_aggregates_metrics():
    t1 = b_trajectory()
    t1["query_id"] = non_anchor_qid()
    t2 = b_trajectory()
    t2["query_id"] = non_anchor_qid() + "_x"
    while E.is_anchor(t2["query_id"]):
        t2["query_id"] += "x"
    labels = {t1["query_id"]: private_gold(), t2["query_id"]: private_gold()}
    out = E.transform_dataset_b_to_c([t1, t2], labels, good_teacher_factory(),
                                     counter=FakeCounter())
    assert out["counts"]["input"] == out["counts"]["output"] == 2
    assert out["query_ids"] == [t1["query_id"], t2["query_id"]]
    assert 0.0 <= out["safe_stop_transform_rate"] <= 1.0
    assert out["early_stop_sft_signal"] is True
    assert "premature_final_rate" in out
    assert out["post_coverage_extra_rounds_mean"] >= 0

    with pytest.raises(ValueError, match="missing private gold"):
        E.transform_dataset_b_to_c([t1], {}, good_teacher_factory(), counter=FakeCounter())


def test_premature_final_and_post_coverage_rounds():
    gold = private_gold()
    traj = b_trajectory()
    assert E.premature_final(traj, gold) is False
    early_traj = b_trajectory()
    # 支持句缺失的轨迹（read 只给一半）-> premature
    early_traj = b_trajectory(read_spans={0: (0, 5), 1: (0, 5)})
    assert E.premature_final(early_traj, gold) is True
    assert E.post_coverage_extra_rounds(traj, gold) == 2  # 覆盖后还有 confirm 批次 + final


# ---------------------------------------------------------------------------
# 03 §6 八条泄漏检查
# ---------------------------------------------------------------------------

def _prefix_and_trial():
    traj = b_trajectory()
    prefix = E.enumerate_prefixes(traj)[1]
    trial = E.probe_answer(prefix.messages, good_teacher_factory(),
                           E.FIXED_PROBE_SEEDS[0], counter=FakeCounter())
    return traj, prefix, trial


def test_leakage_checks_1_2_input_and_replay():
    traj, prefix, trial = _prefix_and_trial()
    c1 = E.check_probe_input_matches_online(prefix.messages, trial)
    assert c1["status"] == "PASS"
    c1_bad = E.check_probe_input_matches_online(prefix.messages[:-1], trial)
    assert c1_bad["status"] == "FAIL"

    replayed = good_teacher_factory()
    c2 = E.check_trial_replay_without_suffix(trial, replayed)
    assert c2["status"] == "PASS"

    def diverging_teacher(messages, seed=0, max_tokens=512):
        return final_text("Copied From Later Answer", [])

    c2_bad = E.check_trial_replay_without_suffix(trial, diverging_teacher)
    assert c2_bad["status"] == "FAIL"


def test_leakage_checks_3_4_5_6_visibility_and_citations():
    traj, prefix, trial = _prefix_and_trial()
    gold_hidden = {"answer": "Alice", "answer_aliases": [],
                   "gold_support": [{"doc_id": "d_hidden", "sid": 0}],
                   "sentence_lengths": {"d_hidden#0": 20}}
    assert E.check_hidden_doc_not_counted(gold_hidden, prefix.messages)["status"] == "PASS"

    traj_half = b_trajectory(read_spans={1: (0, 5)})
    prefix_half = E.enumerate_prefixes(traj_half)[1]
    c4 = E.check_partial_sentence_not_visible(("d1", 1), prefix_half.messages, len(D1_SENTS[1]))
    assert c4["status"] == "PASS"

    bad_trial = E.probe_answer(prefix.messages,
                               good_teacher_factory(citations=[{"doc_id": "d1",
                                                                "sentence_ids": [7]}]),
                               E.FIXED_PROBE_SEEDS[0], counter=FakeCounter())
    assert E.check_bad_sid_citation_rejected(bad_trial, prefix.messages,
                                             private_gold())["status"] == "PASS"

    # 工具错误里偶然包含答案字符串 -> 不产生充分性正标签
    err_prefix = [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "", "tool_calls": [
            tc("search", {"query": "x", "top_k": 5}, "call_0")]},
        {"role": "tool", "content": json.dumps({"error": {"code": "tool_timeout",
                                                          "message": "answer is Alice"}}),
         "tool_call_id": "call_0"},
    ]
    assert E.check_tool_error_answer_not_positive(err_prefix, private_gold())["status"] == "PASS"


def test_leakage_checks_7_8_labels_and_lineage():
    _, _, trial = _prefix_and_trial()
    assert E.check_no_label_concat_in_prompt(trial.messages)["status"] == "PASS"
    dirty = [{"role": "user", "content": "q gold_support=[d1#0]"}]
    assert E.check_no_label_concat_in_prompt(dirty)["status"] == "FAIL"

    ok = E.check_eval_queries_not_in_training_lineage(["t1", "t2"], ["dev1", "dev2"])
    assert ok["status"] == "PASS"
    bad = E.check_eval_queries_not_in_training_lineage(["t1", "dev1"], ["dev1", "dev2"])
    assert bad["status"] == "FAIL"
    assert bad["detail"]["n_overlap"] == 1


def test_audit_no_leakage_aggregate():
    traj, prefix, trial = _prefix_and_trial()
    hidden_gold = {"answer": "Alice", "answer_aliases": [],
                   "gold_support": [{"doc_id": "d_hidden", "sid": 0}],
                   "sentence_lengths": {"d_hidden#0": 20}}
    report = E.audit_no_leakage(
        probe_trial=trial,
        prefix_messages=prefix.messages,
        private_gold=private_gold(),
        teacher_replay=good_teacher_factory(),
        hidden_gold=hidden_gold,
        partial_prefix=E.enumerate_prefixes(b_trajectory(read_spans={1: (0, 5)}))[1].messages,
        partial_pair=("d1", 1),
        partial_length=len(D1_SENTS[1]),
        bad_sid_trial=E.probe_answer(
            prefix.messages,
            good_teacher_factory(citations=[{"doc_id": "d1", "sentence_ids": [7]}]),
            E.FIXED_PROBE_SEEDS[0], counter=FakeCounter()),
        tool_error_prefix=E.enumerate_prefixes(b_trajectory(read_spans={0: (0, 5),
                                                                       1: (0, 5)}))[1].messages,
        training_query_ids=["t1"],
        eval_query_ids=["dev1"],
    )
    assert {c["check"] for c in report["checks"]} >= {
        "probe_input_matches_online", "trial_replay_without_suffix",
        "hidden_doc_not_counted", "partial_sentence_not_visible",
        "bad_sid_citation_rejected", "tool_error_answer_not_positive",
        "no_label_concat_in_prompt", "eval_queries_not_in_training_lineage"}
    assert report["status"] == "PASS"


# ---------------------------------------------------------------------------
# 独立预算/试答日志注入（03 §4.2）与 QA/strict 素材（03 §6）
# ---------------------------------------------------------------------------

def test_transform_b_to_c_accepts_injected_budget_and_log():
    from search_agent_latency.data import demonstrations as D

    qid = non_anchor_qid()
    traj = b_trajectory()
    traj["query_id"] = qid
    budget = D.ProbeBudget()
    log = D.ProbeRunLog()
    result = E.transform_b_to_c(traj, private_gold(), good_teacher_factory(),
                                counter=FakeCounter(), budget=budget, log=log)
    assert result.applied
    assert budget.trials_used == 2 and budget.prefixes_probed == 1
    assert len(log.trials) == 2
    # report 内嵌完整试答 provenance（03 §4.2）
    ptrials = result.report["probe_trials"]
    assert len(ptrials) == 2
    for t in ptrials:
        assert t["trial_input_hash"] and t["messages"] and t["sampling"] and t["evaluation"]
    # 预算耗尽时不得继续试答
    tiny = D.ProbeBudget(max_probes_per_prefix=0)
    result2 = E.transform_b_to_c(traj, private_gold(), good_teacher_factory(),
                                 counter=FakeCounter(), budget=tiny)
    assert not result2.applied
    assert any("budget" in r for r in result2.report["reject_reasons"])


def test_export_qa_examples_three_groups_with_shortfall(tmp_path):
    from search_agent_latency.data import demonstrations as D

    qid_ok = non_anchor_qid()
    qid_anchor = anchor_qid()
    t_ok = b_trajectory()
    t_ok["query_id"] = qid_ok
    t_anchor = b_trajectory()
    t_anchor["query_id"] = qid_anchor
    labels = {qid_ok: private_gold(), qid_anchor: private_gold()}
    # 强制难例：错误答案 teacher
    def wrong_teacher(messages, seed=0, max_tokens=512):
        return final_text("Nobody", [])

    hard_qid = "qhard"
    t_hard = b_trajectory()
    t_hard["query_id"] = hard_qid
    labels[hard_qid] = dict(private_gold(), answer="Zed",
                            gold_support=[{"doc_id": "d1", "sid": 0}, {"doc_id": "d1", "sid": 1}])
    labels[hard_qid]["answer"] = "Zed"

    trajs = [t_ok, t_anchor, t_hard]
    out = E.transform_dataset_b_to_c(
        trajs, labels,
        lambda msgs, seed=0, max_tokens=512: (final_text("Alice", [{"doc_id": "d1",
                                                                    "sentence_ids": [0, 1]}])
                                              if msgs is not None else ""),
        counter=FakeCounter())
    # 难例用 wrong_teacher 单独转
    hard_res = E.transform_b_to_c(t_hard, labels[hard_qid], wrong_teacher,
                                  counter=FakeCounter())
    out["reports"][hard_qid] = hard_res.report
    out["rows"] = [r if r.get("query_id") != hard_qid else hard_res.trajectory
                   for r in out["rows"]]

    summary = E.export_qa_examples(trajs, out, labels, tmp_path, n_per_group=20)
    assert set(summary["counts"]) == {"transformed_success", "correct_but_insufficient",
                                      "hard_no_transform"}
    # 不足 20 如实记 shortfall，不造数
    assert summary["counts"]["transformed_success"] >= 1
    assert all(v > 0 for v in summary["shortfall"].values())
    qa_dir = tmp_path / "qa_export"
    succ = [json.loads(l) for l in (qa_dir / "transformed_success.jsonl").read_text().splitlines()]
    assert succ and succ[0]["prefix_messages"] and succ[0]["verdict_reasons"] is not None
    hard = [json.loads(l) for l in (qa_dir / "hard_no_transform.jsonl").read_text().splitlines()]
    assert any(r["query_id"] == hard_qid for r in hard)
    assert (qa_dir / "qa_export_report.json").exists()


def test_build_strict_audit_material_all_checks_pass():
    gold = private_gold()
    traj, prefix, trial = _prefix_and_trial()
    material = E.build_strict_audit_material(
        gold, probe_trial=trial, prefix_messages=prefix.messages,
        training_query_ids=["t1"], eval_query_ids=["dev1"])
    assert material["material_source"] == "real"
    probe_trial = material.pop("probe_trial")
    prefix_messages = material.pop("prefix_messages")
    material.pop("material_source")
    material.pop("teacher_replay", None)
    report = E.audit_no_leakage(probe_trial=probe_trial, prefix_messages=prefix_messages,
                                private_gold=gold, teacher_replay=good_teacher_factory(),
                                **material)
    assert report["status"] == "PASS", report
    # 无真实试答时合成素材如实标注，检查仍全绿
    material2 = E.build_strict_audit_material(gold, training_query_ids=["t1"],
                                              eval_query_ids=["dev1"])
    assert material2["material_source"] == "synthetic"
    pt2 = material2.pop("probe_trial")
    pm2 = material2.pop("prefix_messages")
    material2.pop("material_source")
    material2.pop("teacher_replay", None)
    report2 = E.audit_no_leakage(probe_trial=pt2, prefix_messages=pm2, private_gold=gold,
                                 **material2)
    # 缺 teacher_replay 时诚实 PARTIAL（检查 2 NOT_RUN），但不得 FAIL
    assert report2["status"] == "PARTIAL", report2
    assert {c["check"] for c in report2["checks"]} == {
        "probe_input_matches_online", "trial_replay_without_suffix", "hidden_doc_not_counted",
        "partial_sentence_not_visible", "bad_sid_citation_rejected",
        "tool_error_answer_not_positive", "no_label_concat_in_prompt",
        "eval_queries_not_in_training_lineage"}
    assert any(c["check"] == "trial_replay_without_suffix" and c["status"] == "NOT_RUN"
               for c in report2["checks"])
    assert not any(c["status"] == "FAIL" for c in report2["checks"])
