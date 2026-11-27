"""verl bridge (spec §10).

This module is the ADAPTATION LAYER between the project protocol and the locked
verl checkout. It intentionally does NOT reimplement distributed training: it

1. documents the located upstream symbols (§10.6, filled by scripts/doctor and
   docs/integration_map.md on the GPU machine);
2. converts project call rows into the upstream batch structure (DataProto or
   the locked version's equivalent);
3. registers the project `dual_event_grpo` policy loss via the upstream
   registry, carrying the FULL-EPISODE fixed denominator (§10.4) instead of
   per-call token means;
4. keeps behavior_log_probs as the audit truth alongside upstream
   old_log_probs (§10.3).

Everything here requires the locked verl checkout on a GPU machine; on this
repo the module imports lazily and reports NOT_RUN honestly when verl is
absent. Never copy the whole upstream verl into this project (§10.6: prefer
out-of-project wrapping; upstream patches as separate commits).
"""

from __future__ import annotations

import importlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

REQUIRED_SYMBOLS = [
    # (module, symbol, purpose)
    ("verl.experimental.agent_loop.agent_loop", "AgentLoopBase", "DualSearchLoop base"),
    ("verl.experimental.agent_loop.agent_loop", "AgentLoopOutput", "loop output struct"),
    ("verl.trainer.ppo.ray_trainer", "RayPPOTrainer", "coordinator base"),
    ("verl.trainer.ppo.ray_trainer", "compute_advantage", "skip/replace per-row advantage"),
    ("verl.trainer.ppo.core_algos", "register_policy_loss", "dual_event_grpo registration"),
    ("verl.workers.actor.dp_actor", "update_policy", "actor update entry"),
]

# Known-good locations verified against verl commit
# 7e14b6be05ab19b2edc63543d25dde901abcc81e (search_agent_latency/third_party/verl):
VERIFIED_LOCATIONS = {
    "AgentLoopBase": "verl/experimental/agent_loop/agent_loop.py:240",
    "AgentLoopOutput": "verl/experimental/agent_loop/agent_loop.py:88",
    "RayPPOTrainer": "verl/trainer/ppo/ray_trainer.py:286",
    "compute_advantage": "verl/trainer/ppo/ray_trainer.py:187",
    "register_policy_loss": "verl/trainer/ppo/core_algos.py:53",
    "update_policy": "verl/workers/actor/dp_actor.py (locate at runtime)",
}


@dataclass
class VerlIntegrationReport:
    verl_available: bool = False
    verl_version: str | None = None
    verl_commit: str | None = None
    symbols: dict = field(default_factory=dict)
    missing: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return dict(self.__dict__)


def probe_verl(verl_path: str | Path | None = None) -> VerlIntegrationReport:
    """Read-only §10.6 probe: verify the required upstream symbols exist in the
    checked-out verl (filesystem scan; no GPU, no import side effects)."""
    rep = VerlIntegrationReport()
    roots = []
    if verl_path:
        roots.append(Path(verl_path))
    # common checkout locations in this workspace
    roots.append(Path("/mnt/songzijun/SearchAgent-PostTraining/search_agent_latency/third_party/verl"))

    verl_root = next((r for r in roots if (r / "verl").is_dir()), None)
    if verl_root is None:
        rep.missing = [f"{m}:{s}" for m, s, _ in REQUIRED_SYMBOLS]
        rep.notes.append("verl checkout not found; integration NOT_RUN on this machine")
        return rep
    rep.verl_available = True
    rep.notes.append(f"verl root: {verl_root}")

    git_head = verl_root / ".git" / "HEAD"
    if git_head.is_file():
        ref = git_head.read_text().strip()
        if ref.startswith("ref:"):
            ref_path = verl_root / ".git" / ref[5:]
            if ref_path.is_file():
                rep.verl_commit = ref_path.read_text().strip()

    checks = {
        "AgentLoopBase": ("verl/experimental/agent_loop/agent_loop.py", "class AgentLoopBase"),
        "AgentLoopOutput": ("verl/experimental/agent_loop/agent_loop.py", "class AgentLoopOutput"),
        "RayPPOTrainer": ("verl/trainer/ppo/ray_trainer.py", "class RayPPOTrainer"),
        "compute_advantage": ("verl/trainer/ppo/ray_trainer.py", "def compute_advantage"),
        "register_policy_loss": ("verl/trainer/ppo/core_algos.py", "def register_policy_loss"),
        "update_policy": ("verl/workers/actor/dp_actor.py", "def update_policy"),
    }
    for name, (rel, needle) in checks.items():
        p = verl_root / rel
        if not p.is_file():
            rep.missing.append(name)
            rep.symbols[name] = "FILE_MISSING"
            continue
        try:
            text = p.read_text(errors="replace")
        except OSError as e:
            rep.missing.append(name)
            rep.symbols[name] = f"READ_ERROR:{e}"
            continue
        line_no = next((i + 1 for i, line in enumerate(text.splitlines())
                        if needle in line), None)
        rep.symbols[name] = f"{rel}:{line_no}" if line_no else f"{needle!r} NOT_FOUND"
        if line_no is None:
            rep.missing.append(name)
    return rep


def call_rows_to_dataproto_rows(rows: list[dict]) -> list[dict]:
    """Convert project S2 call rows to the flat per-row tensors verl expects
    (spec §10.3 table). This stays engine-agnostic; the actual DataProto
    construction happens in the locked-version worker on the GPU machine.

    Per row: input_ids = prompt+response concat, attention_mask, position_ids,
    responses, response_mask, old_log_probs, advantages (episode-copied),
    episode_id/group_id (non-tensor), loss_denominator (B*H2 set by the
    coordinator per minibatch).
    """
    out = []
    for r in rows:
        prompt_ids = r["prompt_ids"]
        response_ids = r["response_ids"]
        out.append({
            "input_ids": list(prompt_ids) + list(response_ids),
            "attention_mask": [1] * (len(prompt_ids) + len(response_ids)),
            "position_ids": list(range(len(prompt_ids) + len(response_ids))),
            "responses": list(response_ids),
            "response_mask": list(r["response_mask"]),
            "old_log_probs": list(r["old_log_probs"]),
            "behavior_log_probs": list(r["behavior_log_probs"]),
            "advantages": [float(r["advantage"])] * len(response_ids),
            "episode_id": r["episode_id"],
            "group_id": r["group_id"],
            "event_id": r["event_id"],
            "call_type": r["call_type"],
            "loss_denominator": None,  # B*H2, injected per minibatch
            "sampling_config": r["sampling_config"],
            "policy_version": r["policy_version"],
        })
    return out


DUAL_EVENT_GRPO_LOSS_SOURCE = '''
# Register with the LOCKED verl's policy loss registry (spec §10.4):
#
#   from verl.trainer.ppo.core_algos import register_policy_loss
#
#   @register_policy_loss("dual_event_grpo")
#   def dual_event_grpo(old_log_prob, log_prob, advantages, response_mask, ...):
#       # ratio per token (S2) computed from new vs BEHAVIOR old logprobs
#       ratio = (log_prob - old_log_prob).exp()
#       # advantages: episode-level, copied onto each token — NOT recomputed
#       # per call row (spec §10.3)
#       unclipped = ratio * advantages
#       clipped = ratio.clamp(1 - eps, 1 + eps) * advantages
#       per_token = -torch.minimum(unclipped, clipped) * response_mask
#       # FIXED DENOMINATOR: sum over all tokens / (B * H2), where B is the
#       # optimizer minibatch's complete episode count and H2 = 8192. The
#       # denominator is injected by the coordinator; do NOT mean-reduce per
#       # call then mean-reduce calls (that would re-weight long vs short
#       # calls and change scale with episode structure — spec §10.4).
#       denom = loss_denominator  # B * H2 from coordinator
#       loss = per_token.sum() / denom
#       # DDP/FSDP averaging correction: if the framework mean-reduces
#       # gradients across ranks, multiply by world_size so the global sum
#       # semantics hold (spec §10.4 微批与多卡).
#       return loss, extra_metrics
#
# Verification requirement (spec §10.4 最小验收): the same offline events must
# produce matching gradients under 1-GPU full batch, 1-GPU microbatched, and
# 2-GPU sharded runs within numerical tolerance, across varying episode
# lengths and call counts (tests cover the pure-math core; the distributed
# check runs on the GPU machine and is recorded in reports/).
'''


def write_loss_patch_skeleton(out_path: str | Path) -> Path:
    """Emit the registration skeleton for the GPU machine (kept as a doc, not
    executed here)."""
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(DUAL_EVENT_GRPO_LOSS_SOURCE)
    return p
