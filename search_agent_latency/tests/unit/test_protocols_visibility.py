"""protocols/visibility.py 批次边界可见原句记录单测（03 §2）。"""
from __future__ import annotations

from search_agent_latency.protocols.visibility import (EpisodeState, VisibilityState,
                                                      covers_full, merge_intervals)


def test_merge_and_covers_full():
    assert merge_intervals([(2, 5), (0, 3), (8, 9)]) == [(0, 5), (8, 9)]
    assert covers_full([(0, 5)], 5)
    assert not covers_full([(0, 5)], 6)
    assert not covers_full([], 0)


def test_batch_end_records_complete_visible_original_sentences():
    vs = VisibilityState()
    vs.note_search_hit("q1", ["d1"], call_index=0, batch_id=1)
    t0 = "Alice built the mill"
    t1 = "It opened later"
    vs.note_read_window("d1", {0: t0, 1: t1},
                        [{"sid": 0, "start_offset": 0, "end_offset": len(t0), "is_complete": True},
                         {"sid": 1, "start_offset": 0, "end_offset": 4, "is_complete": False}])
    snap = vs.record_batch_end(1)
    # 完整句进快照并带原句；半句不进
    assert snap["batch_id"] == 1
    assert snap["complete_visible_sentences"] == [
        {"doc_id": "d1", "sid": 0, "text": t0}]
    assert snap["discovered_docs"] == ["d1"]
    # 第二批补全 sid1 后快照更新（03 §2：每批次结束后的完整可见原句）
    vs.note_read_window("d1", {1: t1},
                        [{"sid": 1, "start_offset": 0, "end_offset": len(t1), "is_complete": True}])
    snap2 = vs.record_batch_end(2)
    texts = {(s["doc_id"], s["sid"]): s["text"] for s in snap2["complete_visible_sentences"]}
    assert texts[("d1", 1)] == t1
    assert len(vs.batch_snapshots) == 2
    assert vs.complete_visible_texts()[("d1", 0)] == t0


def test_read_on_undiscovered_doc_rejected():
    vs = VisibilityState()
    try:
        vs.note_read_window("dX", {0: "t"}, [{"sid": 0, "start_offset": 0, "end_offset": 1}])
        raise AssertionError("should reject read on undiscovered doc")
    except ValueError:
        pass


def test_partial_fragments_union_become_complete_and_snapshot_captures_text():
    vs = VisibilityState()
    vs.note_search_hit("q", ["d1"], 0, 1)
    vs.note_read_window("d1", {0: "abcdefghij"},
                        [{"sid": 0, "start_offset": 0, "end_offset": 5, "is_complete": False}])
    snap = vs.record_batch_end(1)
    assert snap["complete_visible_sentences"] == []
    vs.note_read_window("d1", {0: "abcdefghij"},
                        [{"sid": 0, "start_offset": 5, "end_offset": 10, "is_complete": False}])
    assert vs.is_sentence_fully_visible("d1", 0)
    snap2 = vs.record_batch_end(2)
    assert snap2["complete_visible_sentences"][0]["text"] == "abcdefghij"


def test_snapshot_includes_batch_snapshots_and_episode_state_roundtrip():
    vs = VisibilityState()
    vs.note_search_hit("q", ["d1"], 0, 1)
    vs.note_read_window("d1", {0: "s"}, [{"sid": 0, "start_offset": 0, "end_offset": 1,
                                          "is_complete": True}])
    vs.record_batch_end(1)
    st = EpisodeState(episode_id="e", question_id="q", model_revision="m",
                      experiment="C", seed=1, visibility=vs)
    d = st.to_dict()
    assert d["visibility"]["batch_snapshots"][0]["batch_id"] == 1
    assert d["visibility"]["batch_snapshots"][0]["complete_visible_sentences"][0]["text"] == "s"
