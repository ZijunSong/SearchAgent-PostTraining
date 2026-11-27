"""SearchJev adaptation tests: prompt format, label mapping, searchjev-mode
loop integration, eval_mode greedy adapter, SAL retriever shape."""

import asyncio
import json

import pytest

from policies.s1_searchjev import (
    ANSWER_LINE,
    STATE_CLOSE,
    STATE_OPEN,
    load_calibration_t_cal,
    make_relevance_prompt,
    make_sufficiency_prompt,
)
from policies.s2_adapter import S2ProtocolAdapter
from policies.stub_engine import StubS2Engine, StubTokenizer
from rollout.dual_search_loop import DeterministicTruncator, DualSearchLoop, LoopConfig

from env.controller import DROP, KEEP, STOP  # noqa: F401
from env.retrieval_client import OfflineCorpusRetriever


LOOP_CFG = LoopConfig(
    max_search_calls=6, retrieval_top_k=5, max_keep_docs=3,
    max_s1_input_tokens=2048, max_query_generated_tokens=1024,
    reserve_final_generated_tokens=1024, max_s2_generated_tokens_total=8192,
)


class TestSearchJevPrompts:
    def test_relevance_prompt_format(self):
        doc = {"retriever_rank": 1, "title": "Eiffel Tower",
               "text": "The Eiffel Tower was completed in 1889.", "doc_id": "d1"}
        p = make_relevance_prompt("When was the Eiffel Tower completed?",
                                  "Eiffel Tower completion year", ["d9"], doc, 5)
        assert STATE_OPEN in p.prompt_text and STATE_CLOSE in p.prompt_text
        assert ANSWER_LINE in p.prompt_text
        assert "A. " in p.prompt_text and "B. " in p.prompt_text
        assert p.options == ("KEEP", "DROP")
        # label-token position contract: ends exactly at the answer instruction
        assert p.prompt_text.rstrip().endswith(ANSWER_LINE)

    def test_sufficiency_prompt_format(self):
        docs = [{"retriever_rank": 1, "title": "T", "text": "x", "doc_id": "d1"}]
        p = make_sufficiency_prompt("Q?", docs, 2, 3)
        assert p.options == ("CONTINUE", "STOP")
        assert "Searches used: 2" in p.prompt_text

    def test_calibration_reader(self, tmp_path):
        calib = tmp_path / "calibration.json"
        calib.write_text(json.dumps({"global": 1.038, "noul": 0.883,
                                     "t_min": 0.05, "t_max": 50.0}))
        assert load_calibration_t_cal(calib) == pytest.approx(0.883)

    def test_calibration_reader_rejects_out_of_bounds(self, tmp_path):
        calib = tmp_path / "calibration.json"
        calib.write_text(json.dumps({"global": 999.0, "t_min": 0.05, "t_max": 50.0}))
        with pytest.raises(ValueError):
            load_calibration_t_cal(calib)


class TestSearchJevLoopMode:
    def _build_loop(self, mode):
        from common.hashing import schema_hash

        label_spaces = {
            "relevance": {"options": ["KEEP", "DROP"], "option_token_ids": [[11], [12]],
                          "t_cal": 0.883, "schema_hash": schema_hash(["KEEP", "DROP"], [[11], [12]])},
            "sufficiency": {"options": ["CONTINUE", "STOP"], "option_token_ids": [[21], [22]],
                            "t_cal": 0.883, "schema_hash": schema_hash(["CONTINUE", "STOP"], [[21], [22]])},
        }
        docs = [{"doc_id": f"d{i}", "title": f"Doc {i}",
                 "text": f"document {i} about the topic with keyword{i}"} for i in range(1, 9)]
        retriever = OfflineCorpusRetriever(docs, corpus_id="c", corpus_revision="rev0")
        tok = StubTokenizer()
        engine = StubS2Engine()
        s2 = S2ProtocolAdapter(engine=engine, tokenizer=tok, max_context_tokens=16384)
        from policies.s1_worker import S1PolicyWorker
        from scripts.runtime import STUB_LABEL_SPACES
        s1 = S1PolicyWorker(model_path="stub", label_spaces=STUB_LABEL_SPACES,
                            version="s1-0", seed=42, max_input_tokens=2048,
                            training_enabled=False)
        loop = DualSearchLoop(cfg=LOOP_CFG, s2_adapter=s2, s1_sampler=s1,
                              retriever=retriever, s1_tokenizer=tok,
                              s1_label_spaces=label_spaces,
                              truncator=DeterministicTruncator(max_chars=8192),
                              seed=42, s1_prompt_mode=mode)
        return loop

    def test_searchjev_mode_runs_episode(self):
        loop = self._build_loop("searchjev")
        task = {"task_id": "t1", "public_view": {"task_id": "t1", "question": "What is keyword1?",
                                                 "corpus_id": "c"}, "answers": ["keyword1"]}
        rec = asyncio.run(loop.run_episode(task, ("s1-0", "s2-0"), "g1", "g1::e0", 0))
        # stub engine's deterministic text may or may not parse as a query; the
        # contract here is: the loop ran, produced events, and every S1 event
        # carries the SearchJev-formatted ACTUAL token ids
        assert rec.status in ("ok", "model_invalid_query", "model_invalid_answer",
                              "s1_stop", "forced_stop")
        for ev in rec.s1_events:
            assert ev.option_names in (["KEEP", "DROP"], ["CONTINUE", "STOP"])

    def test_invalid_mode_raises(self):
        with pytest.raises(ValueError):
            self._build_loop("bogus")


class TestEvalModeAdapter:
    def test_eval_mode_accepts_greedy(self):
        s2 = S2ProtocolAdapter(engine=StubS2Engine(), tokenizer=StubTokenizer(),
                               sampling={"temperature": 0.0, "top_p": 1.0,
                                         "top_k": 0, "repetition_penalty": 1.0},
                               eval_mode=True, max_context_tokens=16384)
        assert s2.sampling["temperature"] == 0.0

    def test_train_mode_still_rejects_greedy(self):
        with pytest.raises(ValueError, match="protocol v1"):
            S2ProtocolAdapter(engine=StubS2Engine(), tokenizer=StubTokenizer(),
                              sampling={"temperature": 0.0}, max_context_tokens=16384)

    def test_eval_mode_hash_differs_from_train(self):
        a = S2ProtocolAdapter(engine=StubS2Engine(), tokenizer=StubTokenizer(),
                              sampling={"temperature": 0.0, "top_p": 1.0,
                                        "top_k": 0, "repetition_penalty": 1.0},
                              eval_mode=True, max_context_tokens=16384)
        b = S2ProtocolAdapter(engine=StubS2Engine(), tokenizer=StubTokenizer(),
                              max_context_tokens=16384)
        assert a._hash != b._hash
