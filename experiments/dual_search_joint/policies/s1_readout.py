"""S1 legal-option readout (spec §8.1).

pi(a|x) = softmax over the LEGAL option tokens only, with fixed calibration and
sampling temperatures. The full-vocab softmax probability of a label is NOT the
legal-option probability. Label token IDs must be unique and verified against
the actual tokenizer; a schema change to label semantics must be re-recorded.

Batching note (spec §13.3): S1 decisions over one retrieval's candidates are
independent — we support batched prefill where each row is one decision input,
and we take logits at each row's LAST NON-PADDING position. Left- and
right-padded variants of the same input must give identical option logits.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

OptionSpace = list[str]


@dataclass(frozen=True)
class LabelSpace:
    """A fixed label space: option names + verified single/multi-token ids."""

    options: tuple[str, ...]
    option_token_ids: tuple[tuple[int, ...], ...]
    t_cal: float = 1.0
    schema_hash: str = ""

    def __post_init__(self) -> None:
        if len(self.options) != len(self.option_token_ids):
            raise ValueError("options/option_token_ids length mismatch")
        if not self.options:
            raise ValueError("empty label space")
        if self.t_cal <= 0:
            raise ValueError("t_cal must be > 0")
        flat = [t for opt in self.option_token_ids for t in opt]
        if len(flat) != len(set(flat)):
            raise ValueError("legal option token ids must be unique across the label space")
        if not self.schema_hash:
            raise ValueError("label space requires a schema hash")

    @classmethod
    def from_mapping(cls, options: Sequence[str], token_ids: Sequence[Sequence[int]],
                     t_cal: float, schema_hash: str) -> "LabelSpace":
        return cls(
            options=tuple(options),
            option_token_ids=tuple(tuple(int(t) for t in ids) for ids in token_ids),
            t_cal=float(t_cal),
            schema_hash=schema_hash,
        )


def restricted_logprobs(logits, option_token_ids, t_cal: float = 1.0, t_sample: float = 1.0):
    """Torch-free-safe restricted softmax over legal option tokens.

    Works with torch tensors when available; also provides a pure-python path
    for CPU tests. logits: [B, vocab] at each row's last non-padding position.
    Returns [B, n_options] log-softmax over options in the given order.

    The sum over options of exp() is 1; full-vocab tokens outside the legal set
    have zero influence (this is the property §17 'legal option readout' checks).
    """
    try:
        import torch

        if isinstance(logits, torch.Tensor):
            assert t_cal > 0 and t_sample > 0
            # ids follow logits' device (r13: caller may pass cuda logits; the
            # default as_tensor() lands on CPU and index_select raises)
            ids = torch.as_tensor([ids[0] for ids in option_token_ids],
                                  device=logits.device)
            selected = logits.float().index_select(-1, ids)
            return (selected / (t_cal * t_sample)).log_softmax(dim=-1)
    except ImportError:
        pass
    return _restricted_logprobs_py(logits, option_token_ids, t_cal, t_sample)


def _restricted_logprobs_py(logits: Sequence[Sequence[float]], option_token_ids,
                            t_cal: float, t_sample: float) -> list[list[float]]:
    if t_cal <= 0 or t_sample <= 0:
        raise ValueError("temperatures must be positive")
    first_ids = [ids[0] for ids in option_token_ids]
    out = []
    for row in logits:
        selected = [float(row[i]) / (t_cal * t_sample) for i in first_ids]
        m = max(selected)
        exps = [math.exp(v - m) for v in selected]
        z = sum(exps)
        out.append([math.log(e / z) for e in exps])
    return out


def sample_option(logp, generator=None):
    """Sample one option from the restricted distribution.

    Returns (action_index, chosen_logprob). With torch and a generator supplied,
    uses torch.multinomial on the exp of the (log-)probs; the pure-python path
    uses a provided random.Random-like generator via `.random()`.
    """
    try:
        import torch

        if isinstance(logp, torch.Tensor):
            probs = logp.exp()
            action = torch.multinomial(probs, 1, generator=generator).squeeze(-1)
            chosen_logp = logp.gather(-1, action.unsqueeze(-1) if action.dim() == 0 else action[:, None])
            if action.dim() == 0:
                return int(action.item()), float(chosen_logp.squeeze().item())
            return action.tolist(), chosen_logp.squeeze(-1).tolist()
    except ImportError:
        pass
    raise TypeError("sample_option(torch path) requires a torch tensor logp; "
                    "use sample_option_py for the pure-python path")


def sample_option_py(logp_row: Sequence[float], rng) -> tuple[int, float]:
    """Pure-python categorical sample; rng must expose .random() in [0,1)."""
    probs = [math.exp(v) for v in logp_row]
    z = sum(probs)
    u = rng.random()
    acc = 0.0
    for i, p in enumerate(probs):
        acc += p / z
        if u < acc:
            return i, logp_row[i]
    return len(probs) - 1, logp_row[-1]


def argmax_option(logp_row: Sequence[float]) -> tuple[int, float]:
    """Evaluation-mode argmax (spec §16.1: S1 uses argmax over legal options)."""
    best = max(range(len(logp_row)), key=lambda i: logp_row[i])
    return best, logp_row[best]


def entropy_py(logp_row: Sequence[float]) -> float:
    probs = [math.exp(v) for v in logp_row]
    return -sum(p * v for p, v in zip(probs, logp_row) if p > 0)


def categorical_kl_py(logp_p: Sequence[float], logp_q: Sequence[float]) -> float:
    """KL(p || q) over the legal option set, pure python (exact, no sampling)."""
    probs = [math.exp(v) for v in logp_p]
    return sum(p * (lp - lq) for p, lp, lq in zip(probs, logp_p, logp_q) if p > 0)
