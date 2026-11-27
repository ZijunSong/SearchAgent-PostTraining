"""Thread-safe triton autotuning (r22b hotfix, 2026-11-26).

Root cause (08u4f traceback, iron-clad): with the r22 rollout running 64
episodes concurrently, multiple worker threads can hit the SAME triton
Autotuner with the same key on their first kernel call. triton 3.8.0's
Autotuner.run has NO locking around its `key not in self.cache` → benchmark()
critical section: concurrent benchmarks race on the shared `self.cache` dict
and one thread reads `self.cache[key]` as None mid-write → 
`{**self.nargs, ..., **self.cache[key].all_kwargs()}` raises
TypeError('NoneType' object is not a mapping). Single-threaded rollouts (r21)
never triggered it; the DP=4 + 64-concurrency rollout hits it on iter 1.

Fix: wrap Autotuner.run with a per-instance double-checked lock. The cache-hit
fast path stays lock-free (dict reads are GIL-safe); only the miss →
autotune/benchmark section serializes, which costs one benchmark per unique
key per process and nothing thereafter.

Import this module ONCE at process start (train.py / evaluate_all entry) —
the patch applies to every @triton.autotune-decorated kernel, including all
fla (flash-linear-attention) GDN kernels used by the Qwen3.5 rollout engine.
"""

from __future__ import annotations

import threading

_PATCHED = False
_PATCH_LOCK = threading.Lock()


def apply() -> None:
    """Idempotent global patch: serialize triton Autotuner miss→benchmark."""
    global _PATCHED
    with _PATCH_LOCK:
        if _PATCHED:
            return
        try:
            import triton
            from triton.runtime.autotuner import Autotuner
        except ImportError:
            # no triton in this env (CPU dev boxes / retrieval-env) — nothing to
            # patch; GPU cluster envs always have it
            _PATCHED = True
            return

        if getattr(Autotuner, "_r22b_threadsafe", False):
            _PATCHED = True
            return

        _orig_run = Autotuner.run

        def _threadsafe_run(self, *args, **kwargs):
            # Fast path: key already tuned (GIL-safe dict read) → no lock.
            try:
                key = self._r22b_key(*args, **kwargs)
            except Exception:
                key = None  # key derivation failed → fall back to locked path
            if key is not None and key in self.cache:
                return _orig_run(self, *args, **kwargs)
            lock = getattr(self, "_r22b_lock", None)
            if lock is None:
                lock = self._r22b_lock = threading.Lock()
            # Double-checked: the first thread through the lock does the
            # benchmarking; the rest re-check the cache and skip.
            with lock:
                if key is not None and key in self.cache:
                    return _orig_run(self, *args, **kwargs)
                return _orig_run(self, *args, **kwargs)

        def _r22b_key(self, *args, **kwargs):
            if len(self.configs) <= 1:
                return None
            all_args = {**dict(zip(self.arg_names, args)), **kwargs}
            _args = {k: v for (k, v) in all_args.items() if k in self.arg_names}
            key = [_args[k] for k in self.keys if k in _args]
            for _, arg in _args.items():
                if hasattr(arg, "dtype"):
                    key.append(str(arg.dtype))
            return tuple(key)

        Autotuner.run = _threadsafe_run
        Autotuner._r22b_key = _r22b_key
        Autotuner._r22b_threadsafe = True
        _PATCHED = True
