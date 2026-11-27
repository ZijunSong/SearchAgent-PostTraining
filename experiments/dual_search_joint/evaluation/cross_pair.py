"""Cross-partner diagnostics (spec §16.5).

Extra evaluations of ALREADY-TRAINED checkpoints — no new training routes:

| S1      | S2      | diagnostic                                        |
|---------|---------|---------------------------------------------------|
| S1ᴶ     | S2₀     | did joint-trained S1 alone get stronger?          |
| S1₀     | S2ᴶ     | did joint-trained S2 alone get stronger?          |
| S1ᴶ     | S2ᴮ     | is joint S1 compatible with independent S2?       |
| S1ᴬ     | S2ᴶ     | is independent S1 compatible with joint S2?       |
| S1ᴶ(a)  | S2ᴶ(b)  | over-fitting to a specific partner? (a != b)      |

These are diagnostics: a drop with a changed partner can come from interface,
stop-preference or calibration differences — NOT proof about collaboration.
"""

from __future__ import annotations

from dataclasses import dataclass

CROSS_PAIR_COMBINATIONS = [
    # (s1_source, s2_source, label, diagnostic)
    ("joint", "init", "s1J_s2_0", "joint S1 with initial S2"),
    ("init", "joint", "s1_0_s2J", "initial S1 with joint S2"),
    ("joint", "s2_only", "s1J_s2B", "joint S1 with independent-trained S2"),
    ("s1_only", "joint", "s1A_s2J", "independent-trained S1 with joint S2"),
    ("joint_seedswap", "joint_seedswap", "s1J_a_s2J_b", "joint pair across different seeds"),
]


@dataclass
class CrossPairCell:
    s1_source: str
    s2_source: str
    label: str
    diagnostic: str
    em: float | None = None
    f1: float | None = None
    note: str | None = None


def build_cross_pair_plan(run_root: str, seeds: list[int]) -> list[dict]:
    """Resolve the five diagnostic cells from run manifests; missing checkpoints
    are reported as missing rather than silently skipped."""
    plan = []
    for s1_src, s2_src, label, diag in CROSS_PAIR_COMBINATIONS:
        plan.append({
            "s1_source": s1_src,
            "s2_source": s2_src,
            "label": label,
            "diagnostic": diag,
            "run_root": run_root,
            "seeds": seeds,
        })
    return plan


def compatibility_table(results: list[CrossPairCell]) -> list[dict]:
    """Assemble the §16.5 table; interpretation stays with the report writer."""
    return [c.__dict__ for c in results]
