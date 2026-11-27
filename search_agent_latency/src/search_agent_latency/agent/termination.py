"""预算记账与终止决策（00 §6.2、01 §4）。

统一预算：原子调用 <=12（按 attempted 计）、assistant 回合 <=13（含最终回答）、
每轮生成 <=512、全 episode 生成 <=4096、上下文 <=16384（prompt <=2048、拼接 <=14336、
为最后回答保留 512）。预算耗尽进入全组相同的 final-only 回合并记 budget_forced_final=true，
不算学到的早停。预算检查用实际序列化 token（注入 TokenCounter）。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ..config import BUDGET_CONTRACT
from ..protocols.visibility import TERMINATION_REASONS


@dataclass
class BudgetLedger:
    """episode 预算记账。attempted 计入原子预算；executed 另计。"""

    max_atomic_calls: int = BUDGET_CONTRACT["max_atomic_calls"]
    max_assistant_turns: int = BUDGET_CONTRACT["max_assistant_turns"]
    max_new_tokens_per_turn: int = BUDGET_CONTRACT["max_new_tokens_per_turn"]
    max_generated_tokens_per_episode: int = BUDGET_CONTRACT["max_generated_tokens_per_episode"]
    max_context_tokens: int = BUDGET_CONTRACT["max_context_tokens"]
    max_prompt_tokens: int = BUDGET_CONTRACT["max_prompt_tokens"]
    max_rollout_tokens: int = BUDGET_CONTRACT["max_rollout_tokens"]
    final_reserve_tokens: int = BUDGET_CONTRACT["final_reserve_tokens"]
    tool_response_max_tokens: int = 2048

    attempted_calls: int = 0
    executed_calls: int = 0
    assistant_turns: int = 0
    generated_tokens: int = 0

    def remaining_calls(self) -> int:
        return max(0, self.max_atomic_calls - self.attempted_calls)

    def remaining_gen_tokens(self) -> int:
        return max(0, self.max_generated_tokens_per_episode - self.generated_tokens)

    def remaining_turns(self) -> int:
        return max(0, self.max_assistant_turns - self.assistant_turns)

    def can_propose_calls(self, n: int) -> bool:
        return self.attempted_calls + n <= self.max_atomic_calls

    def register_proposed_calls(self, n: int) -> None:
        self.attempted_calls += n

    def register_executed_calls(self, n: int) -> None:
        self.executed_calls += n

    def register_turn(self, generated_tokens: int) -> None:
        self.assistant_turns += 1
        self.generated_tokens += max(0, generated_tokens)

    def context_budget_ok(self, prompt_tokens: int, appended_tokens: int) -> bool:
        """prompt<=2048 且 appended<=14336 且 prompt+appended+final_reserve<=16384。"""
        return (prompt_tokens <= self.max_prompt_tokens
                and appended_tokens <= self.max_rollout_tokens
                and prompt_tokens + appended_tokens + self.final_reserve_tokens <= self.max_context_tokens)

    def fits_tool_result(self, current_appended_tokens: int, new_result_tokens: int) -> bool:
        return current_appended_tokens + new_result_tokens <= self.max_rollout_tokens


@dataclass
class TerminationDecision:
    termination_reason: str = "natural_final"
    budget_forced_final: bool = False
    final_only: bool = False
    detail: dict[str, Any] = field(default_factory=dict)

    def validate(self) -> None:
        if self.termination_reason not in TERMINATION_REASONS:
            raise ValueError(f"unknown termination_reason {self.termination_reason!r}")


def decide_termination(
    *,
    parsed_final: bool,
    budget: BudgetLedger,
    protocol_error: bool = False,
    context_exceeded: bool = False,
    timed_out: bool = False,
    infrastructure_error: bool = False,
) -> TerminationDecision:
    """终止决策。优先级：infra/timeout/context > 协议结束 > 预算强制。"""
    if infrastructure_error:
        d = TerminationDecision("infrastructure_error"); d.validate(); return d
    if timed_out:
        d = TerminationDecision("episode_timeout"); d.validate(); return d
    if context_exceeded:
        d = TerminationDecision("context_limit", budget_forced_final=True, final_only=True)
        d.validate(); return d
    if parsed_final:
        d = TerminationDecision("natural_final"); d.validate(); return d
    turns_left = budget.remaining_turns()
    gen_left = budget.remaining_gen_tokens()
    if turns_left <= 1 or gen_left < 1:
        # 最后可用回合必须转入 final-only
        d = TerminationDecision("budget_forced_final", budget_forced_final=True, final_only=True,
                                detail={"turns_left": turns_left, "gen_left": gen_left})
        d.validate(); return d
    if protocol_error:
        d = TerminationDecision("protocol_error", final_only=False,
                                detail={"turns_left": turns_left, "continue": True})
        d.validate(); return d
    d = TerminationDecision("natural_final", final_only=False, detail={"continue": True})
    d.validate(); return d


def decide_mid_episode(budget: BudgetLedger) -> dict[str, Any]:
    """回合间决策：是否进入 final-only（预算耗尽或仅剩最后回合）。"""
    turns_left = budget.remaining_turns()
    gen_left = budget.remaining_gen_tokens()
    final_only = turns_left <= 1 or gen_left < 1
    return {
        "final_only": final_only,
        "budget_forced_final": final_only,
        "turns_left": turns_left,
        "gen_left": gen_left,
        "calls_left": budget.remaining_calls(),
    }


def budget_error_payload(budget: BudgetLedger, kind: str = "context_budget") -> str:
    """统一紧凑预算错误（模型可见；进 final-only）。"""
    import json

    return json.dumps({
        "error": {
            "code": f"budget_{kind}",
            "message": "tool result does not fit the remaining context budget; answer now with the final JSON",
            "remaining_calls": budget.remaining_calls(),
            "remaining_gen_tokens": budget.remaining_gen_tokens(),
        }
    }, ensure_ascii=False)
