"""预算与终止语义单测（00 §6.2）。"""
from __future__ import annotations

import pytest

from search_agent_latency.agent.termination import (BudgetLedger, budget_error_payload,
                                                    decide_mid_episode, decide_termination)
from search_agent_latency.config import BUDGET_CONTRACT


def test_budget_contract_defaults():
    b = BudgetLedger()
    assert b.max_atomic_calls == BUDGET_CONTRACT["max_atomic_calls"] == 12
    assert b.max_assistant_turns == 13
    assert b.max_new_tokens_per_turn == 512
    assert b.max_generated_tokens_per_episode == 4096
    assert b.max_context_tokens == 16384
    assert b.final_reserve_tokens == 512


def test_atomic_budget_counts_attempted():
    b = BudgetLedger()
    b.register_proposed_calls(5)
    assert b.attempted_calls == 5
    assert b.remaining_calls() == 7
    assert b.can_propose_calls(7)
    assert not b.can_propose_calls(8)
    b.register_executed_calls(3)
    assert b.executed_calls == 3 and b.attempted_calls == 5


def test_turn_and_gen_budget():
    b = BudgetLedger()
    for _ in range(12):
        b.register_turn(300)
    assert b.remaining_turns() == 1
    assert b.remaining_gen_tokens() == 4096 - 3600
    mid = decide_mid_episode(b)
    assert mid["final_only"] is True       # 仅剩最后回合 -> final-only
    assert mid["budget_forced_final"] is True


def test_context_budget():
    b = BudgetLedger()
    assert b.context_budget_ok(2048, 14336 - 512)
    assert not b.context_budget_ok(2049, 0)          # prompt 超限
    assert not b.context_budget_ok(2048, 14337)      # 拼接超限
    assert not b.fits_tool_result(14336, 1)          # 无空间
    assert b.fits_tool_result(14300, 36)


def test_decide_termination_priority():
    b = BudgetLedger()
    d = decide_termination(parsed_final=True, budget=b)
    assert d.termination_reason == "natural_final"
    d = decide_termination(parsed_final=False, budget=b, timed_out=True)
    assert d.termination_reason == "episode_timeout"
    d = decide_termination(parsed_final=False, budget=b, context_exceeded=True)
    assert d.termination_reason == "context_limit" and d.budget_forced_final
    b.register_turn(100)
    for _ in range(12):
        b.register_turn(100)
    d = decide_termination(parsed_final=False, budget=b)
    assert d.termination_reason == "budget_forced_final" and d.final_only
    d.validate()  # 原因必须在枚举内


def test_budget_error_payload_is_compact():
    b = BudgetLedger()
    payload = budget_error_payload(b)
    assert "budget_context_budget" in payload
    assert len(payload) < 512
