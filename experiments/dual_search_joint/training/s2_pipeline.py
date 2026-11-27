"""r23: background S2 minibatch-update pipeline (2026-11-27).

Runs S2ReplayUpdater minibatch calls on a dedicated worker thread while the
coordinator proceeds with the next rollout. Overlap is safe because the
rollout-side S2 engine is the FROZEN S2₀ (s2_vllm_engine has no adapter
hot-swap; verl_bridge is a skeleton) — nothing ever reads the training LoRA
between updates, so pipelining changes walltime only, not semantics.

Ordering: FIFO queue + one worker thread → minibatch update order is exactly
the submission order (the coordinator's inline order). Adam's stepwise
updates are not permutation-invariant across minibatches, so this invariant
is what makes the pipeline loss-equivalent to the inline path.

Failures: the exception propagates through the item's future AND kills the
worker (draining all later items with the same error, so no future can hang).
The coordinator re-raises at its next await → job exits → the standard
resume-from-last-committed-pair recovery applies (identical to any crash).

Checkpoint consistency: pause() gates the worker BEFORE its next item; the
coordinator then drains all futures it cares about and waits for idle —
save_pretrained can never interleave with an AdamW step (torn-weights guard).
"""

from __future__ import annotations

import asyncio
import queue
import threading
import time
import traceback
from concurrent.futures import Future
from dataclasses import dataclass, field
from typing import Any


@dataclass
class _Item:
    outer_iteration: int
    mb_idx: int
    kwargs: dict = field(default_factory=dict)
    future: Future = field(default_factory=Future)


class S2UpdatePipeline:
    def __init__(self, updater):
        self.updater = updater
        self._q: "queue.Queue[_Item | None]" = queue.Queue()
        self._lock = threading.Lock()
        self._paused = threading.Event()      # set ⇒ worker waits before next item
        self._current: _Item | None = None
        self._dead: BaseException | None = None
        self.stats = {"submitted": 0, "completed": 0, "failed": 0}
        self._thread = threading.Thread(
            target=self._worker, name="s2-update-pipeline", daemon=True)
        self._thread.start()

    # ------------------------------------------------------------------ api
    def submit(self, outer_iteration: int, mb_idx: int, **kwargs) -> Future:
        """Enqueue one minibatch update; returns its Future (result = the
        updater's metrics dict)."""
        fut: Future = Future()
        with self._lock:
            if self._dead is not None:
                fut.set_exception(RuntimeError(
                    f"s2 pipeline already dead: {self._dead}"))
                return fut
        self._q.put(_Item(outer_iteration, mb_idx, kwargs, fut))
        self.stats["submitted"] += 1
        return fut

    async def wait_future(self, fut: Future) -> dict:
        return await asyncio.wrap_future(fut)

    def pause(self) -> None:
        """Gate the worker: it finishes its CURRENT item, then blocks before
        touching the model again until resume()."""
        self._paused.set()

    def resume(self) -> None:
        self._paused.clear()

    async def wait_idle(self) -> None:
        """Await 'no item running and no item can touch the model'. While
        paused, queued items sit BEHIND the gate (they are picked up only
        after resume), so paused + current=None ⇒ model untouched — the
        checkpoint save_pretrained window."""
        while True:
            with self._lock:
                busy = self._current is not None
            if not busy and (self._paused.is_set() or self._q.empty()):
                return
            await asyncio.sleep(0.05)

    def lag_items(self) -> int:
        """Submitted-but-not-finished updates (observability only)."""
        with self._lock:
            busy = 1 if self._current is not None else 0
        return self._q.qsize() + busy

    def describe(self) -> dict:
        with self._lock:
            cur = self._current.outer_iteration if self._current is not None else None
            dead = str(self._dead) if self._dead is not None else None
        return {"stats": dict(self.stats), "current_iter": cur,
                "queued": self._q.qsize(), "paused": self._paused.is_set(),
                "dead": dead}

    # --------------------------------------------------------------- worker
    def _worker(self) -> None:
        while True:
            item = self._q.get()
            if item is None:
                return
            # checkpoint gate BEFORE touching the model
            while self._paused.is_set():
                time.sleep(0.05)
            self._current = item
            try:
                result = self.updater(**item.kwargs)
                item.future.set_result(result)
                self.stats["completed"] += 1
            except BaseException as e:  # noqa: BLE001 — surface everything
                self.stats["failed"] += 1
                traceback.print_exc()
                self._fail_all(e)
                return
            finally:
                self._current = None

    def _fail_all(self, e: BaseException) -> None:
        """Mark the pipeline dead and fail every queued item with the same
        error so no future can hang its awaiter."""
        with self._lock:
            if self._dead is not None:
                return
            self._dead = e
        while True:
            try:
                item = self._q.get_nowait()
            except queue.Empty:
                break
            if item is not None and not item.future.done():
                item.future.set_exception(RuntimeError(
                    f"s2 pipeline dead ({e}); item dropped: iter "
                    f"{item.outer_iteration} mb {item.mb_idx}"))
