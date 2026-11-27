"""RNG derivation (spec §14.2).

Never use Python's built-in `hash()` for seeding: it is process-randomized for
strings. Use a stable blake2b digest of the tuple instead, combined through
numpy SeedSequence so per-event streams are independent and reproducible.
"""

from __future__ import annotations

import hashlib
import secrets
import uuid
from typing import Sequence


def stable_int_hash(parts: Sequence[object], digest_size: int = 8) -> int:
    """Stable, process-independent hash of a tuple of parts."""
    h = hashlib.blake2b(digest_size=digest_size)
    for p in parts:
        h.update(str(p).encode("utf-8"))
        h.update(b"\x1f")  # unit separator to avoid ambiguity
    return int.from_bytes(h.digest(), "big")


def derive_seed(
    experiment_seed: int,
    task_id: str,
    prompt_occurrence: int,
    rollout_index: int,
    role: str,
    event_index: int = 0,
) -> int:
    """Derive a per-event seed from the spec §14.2 tuple."""
    return stable_int_hash(
        [experiment_seed, task_id, prompt_occurrence, rollout_index, role, event_index],
        digest_size=8,
    ) % (2**31 - 1)


def stable_uuid(parts: Sequence[object]) -> str:
    """Deterministic UUIDv5-style id from stable parts (namespace fixed)."""
    ns = uuid.UUID("8f0c9d6e-1a2b-4c3d-8e5f-0a1b2c3d4e5f")
    return str(uuid.uuid5(ns, "\x1f".join(str(p) for p in parts)))


def new_run_id(prefix: str = "run") -> str:
    """Random run id for runs that must NOT be derived from content."""
    return f"{prefix}-{secrets.token_hex(4)}"


def event_id(episode_id: str, kind: str, index: int) -> str:
    return f"{episode_id}:{kind}:{index}"
