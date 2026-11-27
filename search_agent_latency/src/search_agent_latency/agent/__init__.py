"""Agent 运行时：episode loop、serial/parallel executor、终止预算、token wiring。"""
from .termination import BudgetLedger, TerminationDecision, budget_error_payload, decide_mid_episode, decide_termination
from .executor import RetrievalClientProtocol, ToolExecutor, ToolOutcome, gather_preserving_order
from .loop import EpisodeResult, SearchAgentLoop, run_episode
from .token_wiring import (RoundtripMismatch, TemplateRender, build_continuous_tokens,
                           check_thinking_content, compare_roundtrip, loss_mask_by_producer,
                           render_template)

__all__ = [
    "BudgetLedger", "TerminationDecision", "budget_error_payload",
    "decide_mid_episode", "decide_termination",
    "RetrievalClientProtocol", "ToolExecutor", "ToolOutcome", "gather_preserving_order",
    "EpisodeResult", "SearchAgentLoop", "run_episode",
    "RoundtripMismatch", "TemplateRender", "build_continuous_tokens",
    "check_thinking_content", "compare_roundtrip", "loss_mask_by_producer", "render_template",
]
