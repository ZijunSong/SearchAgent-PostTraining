"""DualSearchLoop (spec §5.3).

Runs one complete episode with the fixed controller rules:
- turn loop over max_search_calls; first turn always searches;
- S2 query call -> retrieval -> S1 KEEP/DROP per doc (sampled, batched) ->
  fixed keep rule (max 3, retriever order, rank-1 fallback) ->
  CONTINUE/STOP (sampled except forced final round) -> next query or final;
- every event stores its ACTUAL tokenized inputs (call-level replay);
- forced stop produces NO stop-action event and NO policy gradient for it,
  while the same round's doc judgments are recorded normally;
- model format failure keeps all generated actions and scores task 0; the
  trajectory remains a legal group member;
- retrieval/infra failures raise InfraFailure for retry-at-same-startpoint
  handling upstream (spec §5.4).
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass
from typing import Any

from common.hashing import sha256_json
from common.rng import derive_seed

from env.controller import (
    CONTINUE,
    DROP,
    KEEP,
    STOP,
    EpisodeBudget,
    ControllerAudit,
    controller_keep,
    next_stop_decision,
)
from env.prompts import NO_EVIDENCE_NOTE
from env.state import (
    KeptDoc,
    PublicSearchState,
    make_relevance_inputs,
    make_sufficiency_input,
)
from env.retrieval_client import RetrievalError

from .records import S1Event, S2Event


class InfraFailure(RuntimeError):
    """Infrastructure-level failure (retrieval timeout, engine crash). Distinct
    from model failure: retried from the same start point, never scored 0."""


@dataclass
class LoopConfig:
    max_search_calls: int
    retrieval_top_k: int
    max_keep_docs: int
    max_s1_input_tokens: int
    max_query_generated_tokens: int
    reserve_final_generated_tokens: int
    max_s2_generated_tokens_total: int

    @classmethod
    def from_cfg(cls, env_cfg: dict) -> "LoopConfig":
        return cls(
            max_search_calls=int(env_cfg["max_search_calls"]),
            retrieval_top_k=int(env_cfg["retrieval_top_k"]),
            max_keep_docs=int(env_cfg["max_keep_docs"]),
            max_s1_input_tokens=int(env_cfg["max_s1_input_tokens"]),
            max_query_generated_tokens=int(env_cfg["max_query_generated_tokens"]),
            reserve_final_generated_tokens=int(env_cfg["reserve_final_generated_tokens"]),
            max_s2_generated_tokens_total=int(env_cfg["max_s2_generated_tokens_total"]),
        )


class DeterministicTruncator:
    """Shared deterministic evidence cropping (spec §5.4: same function for all
    five arms; records what was dropped)."""

    def __init__(self, max_chars: int):
        # char budget approximating the token budget (4 chars/token); the exact
        # tokenizer count is enforced by the S2 adapter's context check.
        self.max_chars = max_chars

    def render(self, state: PublicSearchState) -> tuple[str, list[str]]:
        return state.render_evidence(self.max_chars)


class DualSearchLoop:
    def __init__(
        self,
        cfg: LoopConfig,
        s2_adapter,           # policies.s2_adapter.S2ProtocolAdapter
        s1_sampler,           # callable -> S1PolicyWorker-like (prefill_sample)
        retriever,            # env.retrieval_client.Retriever
        s1_tokenizer,         # S1 tokenizer (encode + pad id)
        s1_label_spaces: dict,
        truncator: DeterministicTruncator,
        seed: int,
        s1_prompt_mode: str = "plain",  # "plain" (stub/tests) | "searchjev" (real)
    ):
        self.cfg = cfg
        self.s2 = s2_adapter
        self.s1 = s1_sampler
        self.retriever = retriever
        self.s1_tokenizer = s1_tokenizer
        self.label_spaces = s1_label_spaces
        self.truncator = truncator
        self.seed = seed
        if s1_prompt_mode not in ("plain", "searchjev"):
            raise ValueError(f"unknown s1_prompt_mode {s1_prompt_mode!r}")
        self.s1_prompt_mode = s1_prompt_mode

    # -- S1 input construction (actual tokens, cropped deterministically) ----
    # NOTE: exactly ONE definition. A duplicated plain-path definition used to
    # shadow this one (later def wins), silently dropping the SearchJev chat
    # template wrap for the real runtime — the r11-period rollout prompts would
    # then diverge from the SearchJev readout convention. Never re-add a second
    # same-name method in this class.
    def _tokenize_s1(self, text: str) -> tuple[list[int], list[int]]:
        if self.s1_prompt_mode == "searchjev":
            # text is ALREADY the rendered SearchJev user content; wrap it in
            # the chat template so the next token is the bare label token.
            from policies.s1_searchjev import SYSTEM_PROMPT_EN
            wrapped = self.s1_tokenizer.apply_chat_template(
                [{"role": "system", "content": SYSTEM_PROMPT_EN},
                 {"role": "user", "content": text}],
                tokenize=False, add_generation_prompt=True, enable_thinking=False)
            ids = self.s1_tokenizer.encode(wrapped)
            if len(ids) > self.cfg.max_s1_input_tokens:
                ids = ids[: self.cfg.max_s1_input_tokens]  # deterministic head-truncate
            return ids, [1] * len(ids)
        ids = self.s1_tokenizer.encode(text)
        if len(ids) > self.cfg.max_s1_input_tokens:
            # keep the FIRST max tokens (question-first layout); deterministic
            ids = ids[: self.cfg.max_s1_input_tokens]
        return ids, [1] * len(ids)

    def _make_s1_events(
        self,
        decision_type: str,
        inputs: list[dict],
        outputs: list,
        episode_id: str,
        group_id: str,
        s1_version: str,
        turn: int,
    ) -> list[S1Event]:
        ls = self.label_spaces[decision_type]
        events = []
        for inp, out in zip(inputs, outputs):
            input_ids, attention_mask = self._tokenize_s1(inp["text"])
            events.append(S1Event(
                event_id=out.event_id,
                episode_id=episode_id,
                group_id=group_id,
                decision_type=decision_type,
                input_ids=input_ids,
                attention_mask=attention_mask,
                option_token_ids=ls["option_token_ids"],
                option_names=ls["options"],
                sampled_option=out.sampled_option,
                old_logprob=out.old_logprob,
                old_probs=list(out.old_probs),
                behavior_temperature=1.0,
                calibration_temperature=float(ls.get("t_cal", 1.0)),
                train_mask=True,
                policy_version=s1_version,
                schema_hash=ls["schema_hash"],
                turn=turn,
                doc_rank=inp.get("doc", {}).get("retriever_rank"),
            ))
        return events

    async def run_episode(
        self,
        task: dict,
        pair_version: tuple[str, str],
        group_id: str,
        episode_id: str,
        rollout_index: int,
    ) -> Any:
        """Run one episode; returns an EpisodeRecord (status reflects outcome)."""
        from rollout.records import EpisodeRecord

        t_start = time.time()
        s1_version, s2_version = pair_version
        state = PublicSearchState.from_task(task["public_view"])
        budget = EpisodeBudget(
            max_search_calls=self.cfg.max_search_calls,
            max_s2_generated_tokens_total=self.cfg.max_s2_generated_tokens_total,
            max_query_generated_tokens=self.cfg.max_query_generated_tokens,
            reserve_final_generated_tokens=self.cfg.reserve_final_generated_tokens,
        )
        audit = ControllerAudit()
        rec = EpisodeRecord(
            group_id=group_id,
            episode_id=episode_id,
            task_id=task["task_id"],
            pair_version=pair_version,
            rollout_index=rollout_index,
        )
        status = "pending"
        # r22 Stage 0: per-episode blocking-time accumulators. These three are
        # the components that historically ran INLINE in the event loop (Stage 1
        # offloads them to threads); coordinator rolls them up per iteration and
        # the sum-vs-walltime ratio is the serialization coefficient.
        _s2_s = 0.0
        _ret_s = 0.0
        _s1_s = 0.0

        try:
            for turn in range(self.cfg.max_search_calls):
                # ---- S2 query call (always on the first turn) --------------
                evidence_block, dropped = self.truncator.render(state)
                if dropped:
                    audit.note(kind="evidence_truncated", turn=turn, dropped=dropped)
                _t = time.time()
                call, query = await self.s2.query_call(
                    state.question,
                    evidence_block,
                    remaining_searches=self.cfg.max_search_calls - turn,
                    max_query_generated_tokens=budget.query_call_budget(),
                )
                _s2_s += time.time() - _t
                budget.record_generation(len(call.response_ids))
                rec.s2_events.append(S2Event(
                    event_id=f"{episode_id}::s2::q{turn}",
                    episode_id=episode_id,
                    group_id=group_id,
                    call_type="query",
                    prompt_ids=call.prompt_ids,
                    response_ids=call.response_ids,
                    old_logprobs=list(call.old_logprobs),
                    response_train_mask=[1] * len(call.response_ids),
                    policy_version=s2_version,
                    sampling_config_hash=call.sampling_config_hash,
                    finish_reason=call.finish_reason,
                    turn=turn,
                    behavior_logprobs=list(call.old_logprobs),
                    parsed_text=query,
                    valid=query is not None,
                ))
                rec.n_s2_generated_tokens += len(call.response_ids)
                rec.s2_input_tokens += len(call.prompt_ids)
                if query is None:
                    status = "model_invalid_query"
                    rec.failure_kind = "model"
                    rec.s2_call_s, rec.retrieval_s, rec.s1_forward_s = _s2_s, _ret_s, _s1_s
                    return self._finish(rec, state, audit, status, t_start, turn + 1)

                # ---- retrieval -------------------------------------------
                _t = time.time()
                docs = await self.retriever.search(
                    query, top_k=self.cfg.retrieval_top_k, corpus_id=state.corpus_id
                )
                _ret_s += time.time() - _t
                rec.retrievals.append({
                    "turn": turn,
                    "query": query,
                    "docs": [
                        {k: d.get(k) for k in ("doc_id", "title", "retriever_rank", "score",
                                               "corpus_revision")}
                        for d in docs
                    ],
                    "n_docs": len(docs),
                })
                budget.record_search()
                audit.n_retrievals += 1
                audit.docs_seen += len(docs)

                # ---- S1 KEEP/DROP (batched; sampled; forced rules don't apply
                # here — every doc gets a real sampled action) ----------------
                rel_inputs = make_relevance_inputs(state, query, docs)
                text_inputs = []
                for inp in rel_inputs:
                    d = inp["doc"]
                    if self.s1_prompt_mode == "searchjev":
                        from policies.s1_searchjev import make_relevance_prompt
                        text_inputs.append({
                            **inp,
                            "text": make_relevance_prompt(
                                state.question, query, inp["evidence_index"], d,
                                remaining_turns=self.cfg.max_search_calls - turn,
                            ).prompt_text,
                        })
                    else:
                        text_inputs.append({
                            **inp,
                            "text": (
                                f"Question: {state.question}\nQuery: {query}\n"
                                f"Kept evidence so far: {', '.join(inp['evidence_index']) or 'none'}\n"
                                f"Candidate [{d['retriever_rank']}] {d['title']}: {d['text']}\n"
                                "Keep this document? Answer KEEP or DROP."
                            ),
                        })
                # Empty retrieval (degenerate query => BM25 0 hits): no docs to
                # judge — skip the S1 batch entirely (a zero-row forward would
                # die on max([]); r10-A2 iter180 实锤). controller_keep([]) below
                # returns empty kept, matching "nothing retrieved, nothing kept".
                if not text_inputs:
                    decisions = []
                    s1_events = []
                    keep = controller_keep(docs, decisions, max_keep=self.cfg.max_keep_docs)
                    kept_docs: list[KeptDoc] = []
                    audit.note(kind="empty_retrieval", turn=turn, query=query)
                else:
                    dec_batch = []
                    for j, ti in enumerate(text_inputs):
                        dec_batch.append(_S1BatchRow(
                            input_ids=None, attention_mask=None, label_space="relevance",
                            event_id=f"{episode_id}::s1::r{turn}d{j}",
                            episode_id=episode_id,
                        ))
                    # The worker tokenizes nothing itself; we pre-tokenize here so the
                    # event stores the ACTUAL input (spec §7.2).
                    for row, ti in zip(dec_batch, text_inputs):
                        row.input_ids, row.attention_mask = self._tokenize_s1(ti["text"])
                    # r22 Stage 1: the torch forward moved to a worker thread —
                    # it used to run inline in the event loop, freezing the 7
                    # sibling episodes for the full CUDA call. Worker is a pure
                    # function over its batch (no_grad/argmax for the frozen S1;
                    # per-event torch.Generator for trainable S1), so thread
                    # interleaving cannot change any sampling outcome.
                    _t = time.time()
                    dec_outputs = await asyncio.to_thread(
                        self.s1.prefill_sample, dec_batch)
                    _s1_s += time.time() - _t
                    s1_events = self._make_s1_events(
                        "relevance", text_inputs, dec_outputs, episode_id, group_id,
                        s1_version, turn,
                    )
                    rec.s1_events.extend(s1_events)
                    rec.n_s1_decisions += len(s1_events)
                    rec.s1_input_tokens += sum(len(e.input_ids) for e in s1_events)
                    decisions = [o.option_name for o in dec_outputs]
                    audit.keep_actions += decisions.count(KEEP)
                    audit.drop_actions += decisions.count(DROP)
                    keep = controller_keep(docs, decisions, max_keep=self.cfg.max_keep_docs)
                    kept_docs = [
                        KeptDoc(
                            doc_id=docs[i]["doc_id"],
                            title=docs[i]["title"],
                            text=docs[i]["text"],
                            retriever_rank=docs[i]["retriever_rank"],
                            turn=turn,
                            score=docs[i].get("score", 0.0),
                            fallback_keep=keep.fallback_keep and i == keep.kept[0],
                        )
                        for i in keep.kept
                    ]
                state.add_evidence(kept_docs)
                rec.controller_results.append({
                    "turn": turn,
                    "kept": [docs[i]["doc_id"] for i in keep.kept],
                    "fallback_keep": keep.fallback_keep,
                    "raw_actions": keep.raw_actions,
                    "n_kept": len(keep.kept),
                    "n_dropped": keep.n_dropped,
                })
                audit.kept_docs += len(keep.kept)
                if keep.fallback_keep:
                    audit.fallback_keeps += 1

                # ---- stop decision ---------------------------------------
                last_round = turn + 1 >= self.cfg.max_search_calls
                if last_round or budget.must_stop_for_budget():
                    reason = "last_round" if last_round else "generation_budget"
                    rec.controller_results.append({
                        "turn": turn, "forced_stop": True, "reason": reason,
                        "stop_action_sampled": False,
                    })
                    audit.forced_stops += 1
                    status = "forced_stop"
                    break

                suf_state = make_sufficiency_input(
                    state, remaining_searches=self.cfg.max_search_calls - turn - 1
                )
                if self.s1_prompt_mode == "searchjev":
                    from policies.s1_searchjev import make_sufficiency_prompt
                    suf_text = make_sufficiency_prompt(
                        suf_state["question"], suf_state["evidence"],
                        suf_state["searches_used"], suf_state["remaining_searches"],
                    ).prompt_text
                else:
                    suf_text = (
                        f"Question: {suf_state['question']}\n"
                        f"Evidence kept ({len(suf_state['evidence'])} docs): "
                        + "; ".join(f"[{e['title']}]" for e in suf_state["evidence"])[: self.cfg.max_s1_input_tokens]
                        + f"\nSearches used: {suf_state['searches_used']}. "
                        "Is the evidence sufficient to answer? Answer CONTINUE or STOP."
                    )
                suf_ids, suf_mask = self._tokenize_s1(suf_text)
                suf_batch = [_S1BatchRow(
                    input_ids=suf_ids, attention_mask=suf_mask, label_space="sufficiency",
                    event_id=f"{episode_id}::s1::s{turn}", episode_id=episode_id,
                )]
                _t = time.time()
                suf_out = (await asyncio.to_thread(
                    self.s1.prefill_sample, suf_batch))[0]
                _s1_s += time.time() - _t
                suf_event = self._make_s1_events(
                    "sufficiency",
                    [{**suf_state, "text": suf_text}],
                    [suf_out],
                    episode_id, group_id, s1_version, turn,
                )[0]
                rec.s1_events.append(suf_event)
                rec.n_s1_decisions += 1
                rec.s1_input_tokens += len(suf_event.input_ids)
                if suf_out.option_name == STOP:
                    audit.sampled_stops += 1
                    status = "s1_stop"
                    break
                audit.note(kind="s1_continue", turn=turn)

            # ---- final answer -------------------------------------------
            evidence_block, dropped = self.truncator.render(state)
            final_call, answer = await self.s2.final_call(
                state.question,
                evidence_block,
                max_final_tokens=budget.final_call_budget(),
            )
            budget.record_generation(len(final_call.response_ids))
            rec.s2_events.append(S2Event(
                event_id=f"{episode_id}::s2::final",
                episode_id=episode_id,
                group_id=group_id,
                call_type="final",
                prompt_ids=final_call.prompt_ids,
                response_ids=final_call.response_ids,
                old_logprobs=list(final_call.old_logprobs),
                response_train_mask=[1] * len(final_call.response_ids),
                policy_version=s2_version,
                sampling_config_hash=final_call.sampling_config_hash,
                finish_reason=final_call.finish_reason,
                turn=self.cfg.max_search_calls,
                behavior_logprobs=list(final_call.old_logprobs),
                parsed_text=answer,
                valid=answer is not None,
            ))
            rec.n_s2_generated_tokens += len(final_call.response_ids)
            rec.s2_input_tokens += len(final_call.prompt_ids)
            if answer is None:
                status = "model_invalid_answer"
                rec.failure_kind = "model"
            elif status == "pending":
                status = "ok"
        except RetrievalError as e:
            rec.failure_kind = "infra"
            raise InfraFailure(f"episode {episode_id} infra failure: {e}") from e

        rec.n_searches = budget.searches_used
        rec.s2_call_s, rec.retrieval_s, rec.s1_forward_s = _s2_s, _ret_s, _s1_s
        return self._finish(rec, state, audit, status or "ok", t_start,
                            n_retrievals=audit.n_retrievals)

    def _finish(self, rec, state, audit, status, t_start, n_retrievals=None):
        rec.status = status
        rec.n_searches = n_retrievals if n_retrievals is not None else audit.n_retrievals
        rec.state_hash = sha256_json({
            "task_id": state.task_id,
            "kept": [(d.doc_id, d.retriever_rank, d.turn) for d in state.kept_docs],
        })
        rec.walltime_s = time.time() - t_start
        return rec


@dataclass
class _S1BatchRow:
    input_ids: list[int] | None
    attention_mask: list[int] | None
    label_space: str
    event_id: str
    episode_id: str
