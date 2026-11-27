"""Search-loop controller (spec §5.1).

Rules (fixed, environment-owned, identical across all five arms):
- max 6 search calls per episode, top-5 docs each;
- S1 decides KEEP/DROP per candidate; at most `max_keep_docs` (3) kept per
  retrieval, in RAW RETRIEVER ORDER (never re-ranked by S1 probabilities);
- if all candidates are DROPped, keep retriever rank 1 as fallback and record
  `fallback_keep=true`;
- after each retrieval S1 decides CONTINUE/STOP; round 6 forces STOP WITHOUT
  sampling a stop action and WITHOUT producing a policy gradient for it;
  S1 doc judgments on the last round still count normally;
- the first turn ALWAYS issues a search (no zero-search path).

The keep rule depends only on sampled discrete actions + fixed retriever order.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

KEEP = "KEEP"
DROP = "DROP"
CONTINUE = "CONTINUE"
STOP = "STOP"

RELEVANCE_OPTIONS = [KEEP, DROP]
SUFFICIENCY_OPTIONS = [CONTINUE, STOP]


@dataclass
class KeepResult:
    kept: list[int]  # indices into the candidate list, in retriever order
    fallback_keep: bool
    raw_actions: list[str]  # raw sampled actions, for audit (may be all DROP)
    n_dropped: int


def controller_keep(
    docs: list[dict],
    decisions: list[str],
    max_keep: int,
) -> KeepResult:
    """Apply fixed keep rule over sampled discrete actions.

    `decisions[i]` is the raw sampled action for `docs[i]`. Kept docs are the
    first `max_keep` KEEP actions in retriever order. If nothing is kept, the
    retriever-rank-1 doc is kept as fallback.
    """
    if len(decisions) != len(docs):
        raise ValueError(f"decisions {len(decisions)} != docs {len(docs)}")
    kept: list[int] = []
    for i, action in enumerate(decisions):
        if action == KEEP:
            kept.append(i)
            if len(kept) == max_keep:
                break
    fallback = False
    if not kept and docs:
        # fallback: retriever rank 1 = index 0 (docs are in retriever order)
        kept = [0]
        fallback = True
    return KeepResult(
        kept=kept,
        fallback_keep=fallback,
        raw_actions=list(decisions),
        n_dropped=len(docs) - len([d for d in decisions if d == KEEP]),
    )


@dataclass
class StopDecision:
    sampled: bool = False          # was a stop action actually sampled this round?
    action: str | None = None      # CONTINUE/STOP if sampled
    forced: bool = False
    forced_reason: str | None = None
    policy_gradient_eligible: bool = False


@dataclass
class EpisodeBudget:
    max_search_calls: int
    max_s2_generated_tokens_total: int
    max_query_generated_tokens: int
    reserve_final_generated_tokens: int
    generated_so_far: int = 0
    searches_used: int = 0

    def remaining_total_generation(self) -> int:
        return max(0, self.max_s2_generated_tokens_total - self.generated_so_far)

    def query_call_budget(self) -> int:
        """Query calls may use at most max_query_generated_tokens, but the final
        answer's reserve is protected (spec §5.3)."""
        return max(0, min(self.max_query_generated_tokens,
                          self.remaining_total_generation() - self.reserve_final_generated_tokens))

    def final_call_budget(self) -> int:
        """Final answer gets at least the reserve, at most the remaining total."""
        return max(self.reserve_final_generated_tokens if self.remaining_total_generation() > 0 else 0,
                   self.remaining_total_generation())

    def record_generation(self, n_tokens: int) -> None:
        self.generated_so_far += int(n_tokens)

    def record_search(self) -> None:
        self.searches_used += 1

    def must_stop_for_budget(self) -> bool:
        """Stop when the next query call could not even produce a minimal query
        (i.e. the protected reserve is all that remains)."""
        return self.query_call_budget() <= 0


def next_stop_decision(
    turn: int,  # 0-based index of the retrieval just completed
    budget: EpisodeBudget,
    sampled_stop_action: str | None,
) -> StopDecision:
    """Decide whether to stop after a retrieval round.

    The last round (`turn + 1 == max_search_calls`) forces STOP: no stop action
    is sampled, no policy gradient is produced for it. Otherwise the sampled
    action decides. Budget exhaustion also forces stop.
    """
    last_round = turn + 1 >= budget.max_search_calls
    if last_round:
        return StopDecision(forced=True, forced_reason="last_round", policy_gradient_eligible=False)
    if budget.must_stop_for_budget():
        return StopDecision(forced=True, forced_reason="generation_budget", policy_gradient_eligible=False)
    if sampled_stop_action is None:
        raise ValueError("non-forced stop requires a sampled action")
    if sampled_stop_action not in SUFFICIENCY_OPTIONS:
        raise ValueError(f"invalid stop action {sampled_stop_action!r}")
    return StopDecision(
        sampled=True,
        action=sampled_stop_action,
        policy_gradient_eligible=True,
    )


@dataclass
class ControllerAudit:
    """Per-episode aggregate of controller behavior for §15 logging."""

    n_retrievals: int = 0
    fallback_keeps: int = 0
    forced_stops: int = 0
    sampled_stops: int = 0
    keep_actions: int = 0
    drop_actions: int = 0
    docs_seen: int = 0
    kept_docs: int = 0
    events: list[dict] = field(default_factory=list)

    def note(self, **kw: Any) -> None:
        self.events.append(kw)

    def summary(self) -> dict:
        return {
            "n_retrievals": self.n_retrievals,
            "fallback_keeps": self.fallback_keeps,
            "forced_stops": self.forced_stops,
            "sampled_stops": self.sampled_stops,
            "keep_actions": self.keep_actions,
            "drop_actions": self.drop_actions,
            "docs_seen": self.docs_seen,
            "kept_docs": self.kept_docs,
        }
