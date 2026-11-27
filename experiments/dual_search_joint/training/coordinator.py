"""DualPolicyCoordinator (spec §9).

Synchronous first version. One outer iteration:

1. pin the current pair (v1, v2) — frozen during rollout;
2. collect G complete episodes per question under that pair;
3. validate group integrity / input hashes / behavior logprobs / versions;
4. score episodes, compute ONE group advantage per original question;
5. map episode advantage to its S1 events and S2 events;
6. compute loss/gradient only for trained roles; frozen roles have NO optimizer;
7. after BOTH backwards complete, clip and step each trained role;
8. publish the new pair, wait for weight sync before the next rollout;
9. this round's rollouts lose training eligibility (audit data retained).

Arms share ONE coordinator: A1/A2/A4 differ only in train_s1/train_s2 flags
(§9.2). A0 never calls training; A3 only builds a manifest.
"""

from __future__ import annotations

import asyncio
import time
from collections import deque
from concurrent.futures import Future
from dataclasses import dataclass, field
from typing import Any

from common.logging_utils import IterationLogger, blank_iteration_record

from env.reward import SEARCH_COST_WEIGHT, GENERATION_COST_WEIGHT

from .advantage import attach_group_advantages
from .budgets import BudgetLedger
from .checkpoints import PairCheckpointStore
from .losses import (
    S1_FIXED_HORIZON,
    S2_FIXED_HORIZON,
    build_s1_rows,
    build_s2_call_rows,
    fixed_horizon_loss,
)


class CoordinatorError(RuntimeError):
    pass


@dataclass
class ArmSpec:
    arm: str
    train_s1: bool
    train_s2: bool

    @classmethod
    def from_cfg(cls, cfg: dict) -> "ArmSpec":
        tr = cfg["training"]
        return cls(arm=cfg["experiment"]["arm"],
                   train_s1=bool(tr["train_s1"]), train_s2=bool(tr["train_s2"]))


@dataclass
class IterationArtifacts:
    outer_iteration: int
    pair_version: tuple[str, str]
    n_groups: int
    n_episodes: int
    reward_mean: float | None
    zero_variance_fraction: float
    s1_metrics: dict = field(default_factory=dict)
    s2_metrics: dict = field(default_factory=dict)
    s1_clip_fraction: float = 0.0
    s2_clip_fraction: float = 0.0
    backend_logprob_delta_p99: float | None = None


@dataclass
class _PendingRecord:
    """r23 pipelining handoff: everything needed to finish an iteration's
    bookkeeping once its background S2 updates complete. Records finalize in
    submission order (iterations.jsonl append order == iteration order)."""
    outer_iteration: int
    rec: dict
    art: IterationArtifacts
    next_pair: tuple[str, str]
    s2_futures: list[Future] = field(default_factory=list)
    ledger_closures: list = field(default_factory=list)  # callables, legacy order
    published_ts: float = 0.0


class DualPolicyCoordinator:
    def __init__(
        self,
        cfg: dict,
        s1_worker,            # policies.s1_worker.S1PolicyWorker (training side or frozen)
        s2_trainable,         # S2 training handle or None when frozen
        loop,                 # rollout.dual_search_loop.DualSearchLoop
        task_answers: dict[str, list[str]],
        run_dir: str | Any,
        s2_replay_update=None,  # callable(rows, advantage_of_episode) -> metrics
        max_infra_retries: int = 3,
        s2_pipeline=None,     # r23: training.s2_pipeline.S2UpdatePipeline or None (inline)
    ):
        self.cfg = cfg
        self.arm = ArmSpec.from_cfg(cfg)
        self.s1 = s1_worker
        self.s2_trainable = s2_trainable
        self.s2_replay_update = s2_replay_update
        self.s2_pipeline = s2_pipeline
        self.loop = loop
        self.task_answers = task_answers
        self.run_dir = run_dir

        tr = cfg["training"]
        self.group_size = int(tr["group_size"])
        self.questions_per_iter = int(tr["questions_per_outer_iteration"])
        self.minibatch_episodes = int(tr["optimizer_minibatch_episodes"])
        self.ppo_passes = int(tr.get("ppo_passes", 1))
        self.clip_eps = float(tr["clip_epsilon"])
        self.h1 = int(tr.get("s1_fixed_horizon", S1_FIXED_HORIZON))
        self.h2 = int(tr.get("s2_fixed_horizon", S2_FIXED_HORIZON))
        if self.h1 != S1_FIXED_HORIZON or self.h2 != S2_FIXED_HORIZON:
            # pre-registered horizons; changing them is a protocol revision
            raise CoordinatorError(
                f"fixed horizons are pre-registered (36/8192), got {self.h1}/{self.h2}"
            )
        if self.ppo_passes != 1:
            raise CoordinatorError("protocol v1 fixes ppo_passes=1 (spec §8.5)")

        self.ledger = BudgetLedger(
            path=f"{run_dir}/budget.jsonl",
            arm=self.arm.arm,
            seed=cfg["experiment"]["seed"],
            budget_protocol=cfg["experiment"].get("budget_protocol", "per_model"),
        )
        self.checkpoints = PairCheckpointStore(
            root=f"{run_dir}/checkpoints", arm=self.arm.arm,
            seed=cfg["experiment"]["seed"],
        )
        self.logger = IterationLogger(f"{run_dir}/iterations.jsonl")

        from rollout.group_collector import GroupCollector

        self.collector = GroupCollector(
            loop=loop,
            task_answers=task_answers,
            group_size=self.group_size,
            max_infra_retries=max_infra_retries,
            search_cost_weight=SEARCH_COST_WEIGHT,
            generation_cost_weight=GENERATION_COST_WEIGHT,
            max_search_calls_denom=int(cfg["environment"]["max_search_calls"]),
            max_generated_tokens_denom=int(cfg["environment"]["max_s2_generated_tokens_total"]),
            task_metric=str(cfg.get("reward", {}).get("task_metric", "alias_max_token_f1")),
            # r22 Stage 2: rollout concurrency leaves hard-default land (was
            # always 8). The engine-side KV pool and SAL server tolerate this
            # via internal queuing; entry overrides it per job.
            max_concurrency=int(cfg.get("runtime", {}).get("rollout_max_concurrency", 8)),
        )

        self.s1_version = "s1-0"
        self.s2_version = "s2-0"
        # r23 pipelining: records awaiting their background S2 updates, in
        # submission order (head first). iterations.jsonl append order and
        # budget.jsonl per-iter contiguity are both preserved by flushing the
        # deque strictly in order.
        self._pending: deque[_PendingRecord] = deque()

    # ------------------------------------------------------------ versions
    def pin_pair(self) -> tuple[str, str]:
        return (self.s1_version, self.s2_version)

    def publish_pair_and_wait_sync(self) -> tuple[str, str]:
        """Bump versions; in the real cluster the S2 engine weight sync barrier
        and S1 adapter publish happen here (verl_bridge for S2, worker publish
        for S1). The barrier completes before the next rollout starts (§9.1 8)."""
        s1_v = f"{self.s1_version.rsplit('-', 1)[0]}-{int(self.s1_version.rsplit('-', 1)[1]) + 1}" if self.arm.train_s1 else self.s1_version
        s2_v = f"{self.s2_version.rsplit('-', 1)[0]}-{int(self.s2_version.rsplit('-', 1)[1]) + 1}" if self.arm.train_s2 else self.s2_version
        # frozen side must keep its initial version (spec §9.2)
        if self.arm.train_s1 and self.s1.has_optimizer():
            self.s1.publish_new_version(s1_v)
        self.s1_version = s1_v if self.arm.train_s1 else self.s1_version
        self.s2_version = s2_v if self.arm.train_s2 else self.s2_version
        return (self.s1_version, self.s2_version)

    # ------------------------------------------------------- one outer iter
    async def train_outer_iteration(
        self,
        tasks: list[dict],
        outer_iteration: int,
        data_cursor: int = 0,
    ) -> IterationArtifacts:
        from rollout.records import group_id_for

        if not self.arm.train_s1 and not self.arm.train_s2:
            raise CoordinatorError("frozen arm never trains (A0 does not call this)")

        version_pair = self.pin_pair()

        # r23: finalize any earlier iteration whose background S2 updates are
        # done — this is the pipelining boundary (the previous iter's record
        # lands while THIS iter's rollout runs)
        await self._flush_ready()

        # r22 Stage 0: per-stage wall-clock attribution (additive logging keys
        # only — no behavioral change). The blocking-sum vs walltime ratio from
        # the per-episode rollup below is the concurrency coefficient used to
        # verify the 8-GPU utilization overhaul actually took effect.
        import time as _time
        _t0 = _time.monotonic()

        # 1-2. collect G complete episodes per question under the pinned pair.
        # r22 Stage 2: the Q groups now run CONCURRENTLY (was a serial for).
        # Ordering invariant (hard requirement): groups must be inserted in
        # task order — `episodes` flattening at step 5-7 derives the minibatch
        # membership from groups.values() order, and Adam's stepwise updates
        # are NOT permutation-invariant across minibatches. The ordered zip
        # below preserves the serial implementation's exact layout; episode
        # RESULTS are order-independent (per-episode state is local, S2
        # sampling is unseeded vLLM RNG, frozen S1 is argmax), so concurrency
        # changes no distribution — only walltime.
        group_parallel = bool(self.cfg.get("runtime", {}).get("group_parallel", True))
        groups: dict[str, list] = {}
        group_order: list[str] = []
        _gids = [group_id_for(self.arm.arm, self.cfg["experiment"]["seed"],
                              outer_iteration, task["task_id"])
                 for task in tasks[: self.questions_per_iter]]
        if group_parallel:
            _results = await asyncio.gather(*[
                self.collector.collect_group(task, version_pair, gid)
                for task, gid in zip(tasks[: self.questions_per_iter], _gids)
            ])
        else:
            _results = []
            for task, gid in zip(tasks[: self.questions_per_iter], _gids):
                _results.append(await self.collector.collect_group(task, version_pair, gid))
        for task, gid, records in zip(tasks[: self.questions_per_iter], _gids, _results):
            groups[gid] = records
            group_order.append(gid)

        # 3. group integrity was validated inside collect_group (version gate)
        _t_rollout = _time.monotonic()

        # 4. score + one advantage per original question
        reward_stats = [self.collector.score_group(g) for g in groups.values()]
        adv_report = attach_group_advantages(groups)
        _t_score = _time.monotonic()

        n_episodes = sum(len(g) for g in groups.values())
        all_rewards = [r for g in groups.values() for r in
                       (rec.reward for rec in g)]
        reward_mean = sum(all_rewards) / len(all_rewards)

        # 5-7. minibatches over episodes; both backwards before either steps.
        # r23: S1 updates run inline (on-policy weights on their own card);
        # S2 minibatch updates are submitted to the background pipeline when
        # one is wired (overlapping the NEXT rollout — the rollout-side S2
        # engine is the frozen S2₀, so nothing reads the training LoRA between
        # updates). With the pipeline OFF this loop is byte-identical to the
        # pre-r23 sequential behavior. ALL ledger writes are captured as
        # closures in legacy order and executed at record finalize, so
        # budget.jsonl keeps per-iter contiguous entries + the cumulative
        # snapshot in ledger.append stays exact.
        episodes = [rec for g in groups.values() for rec in g]
        s1_metrics_agg = []
        s2_futures: list[Future] = []
        ledger_closures: list = []
        mb_size = self.minibatch_episodes
        n_mb = (len(episodes) + mb_size - 1) // mb_size
        for mb_idx in range(n_mb):
            chunk = episodes[mb_idx * mb_size:(mb_idx + 1) * mb_size]
            mb_ids = {e.episode_id for e in chunk}
            advantage_of_episode = {e.episode_id: e.advantage for e in chunk}

            s1_rows = build_s1_rows(episodes, mb_ids) if self.arm.train_s1 else []
            s2_rows = build_s2_call_rows(episodes, mb_ids) if self.arm.train_s2 else []

            # backward phase: both roles compute gradients BEFORE any step
            s1_m = {}
            if self.arm.train_s1 and s1_rows:
                s1_m = self.s1.compute_loss_and_backward(
                    rows=s1_rows,
                    n_episodes=len(chunk),
                    horizon=self.h1,
                    clip_eps=self.clip_eps,
                    advantage_of_episode=advantage_of_episode,
                )
                _n_tok_s1 = sum(len(r["input_ids"]) for r in s1_rows)
                _stepped_s1 = bool(s1_m.get("stepped", False))
                ledger_closures.append(
                    lambda _n=_n_tok_s1, _s=_stepped_s1: self.ledger.add_s1_backward(n_tokens=_n))
                ledger_closures.append(
                    lambda _s=_stepped_s1: self.ledger.record_step_opportunity("s1", _s))
            elif self.arm.train_s1:
                # zero valid S1 events: record opportunity, no step (§15)
                ledger_closures.append(lambda: self.ledger.record_step_opportunity("s1", False))

            if self.arm.train_s2 and s2_rows and self.s2_replay_update is not None:
                _n_tok_s2 = sum(len(r["response_ids"]) for r in s2_rows)
                if self.s2_pipeline is not None:
                    fut = self.s2_pipeline.submit(
                        outer_iteration, mb_idx,
                        rows=s2_rows,
                        n_episodes=len(chunk),
                        horizon=self.h2,
                        clip_eps=self.clip_eps,
                        advantage_of_episode=dict(advantage_of_episode),
                    )
                    s2_futures.append(fut)
                    ledger_closures.append(
                        lambda _f=fut, _n=_n_tok_s2: self._settle_s2_ledger(_f, _n))
                else:
                    s2_m = self.s2_replay_update(
                        rows=s2_rows,
                        n_episodes=len(chunk),
                        horizon=self.h2,
                        clip_eps=self.clip_eps,
                        advantage_of_episode=advantage_of_episode,
                    )
                    _stepped_s2 = bool(s2_m.get("stepped", False))
                    ledger_closures.append(
                        lambda _m=s2_m, _n=_n_tok_s2: self._settle_s2_ledger_inline(_m, _n))
            elif self.arm.train_s2:
                ledger_closures.append(lambda: self.ledger.record_step_opportunity("s2", False))

            s1_metrics_agg.append(s1_m)

        # 8. publish new pair (version bump; the S2 training weights keep
        # advancing in the background — the rollout engine is frozen S2₀, and
        # checkpoint-time flushes gate the pipeline before any save)
        _t_backward = _time.monotonic()
        new_pair = self.publish_pair_and_wait_sync()
        _t_total = _time.monotonic()

        f1s = [r.reward_breakdown.get("task_f1", 0.0) for r in episodes]
        ems = [r.reward_breakdown.get("task_em", 0.0) for r in episodes]
        keep_events = [e for r in episodes for e in r.s1_events
                       if e.decision_type == "relevance"]
        # per-episode blocking-time rollup (r22 Stage 0). Sum of the three
        # blocking components over ALL episodes vs total rollout walltime is
        # the serialization coefficient: ~0.7+ when calls run inline in the
        # event loop, →0 after Stage 1 to_thread offload + Stage 2 concurrency.
        def _sum_attr(attr: str) -> float:
            return float(sum(getattr(r, attr, 0.0) or 0.0 for r in episodes))
        wall_sum = float(sum(getattr(r, "walltime_s", 0.0) or 0.0 for r in episodes))
        rollup = {
            "s2_call_s": _sum_attr("s2_call_s"),
            "retrieval_s": _sum_attr("retrieval_s"),
            "s1_forward_s": _sum_attr("s1_forward_s"),
            "walltime_s": wall_sum,
        }
        art = IterationArtifacts(
            outer_iteration=outer_iteration,
            pair_version=new_pair,
            n_groups=len(groups),
            n_episodes=n_episodes,
            reward_mean=reward_mean,
            zero_variance_fraction=(adv_report.zero_variance_groups / max(1, adv_report.n_groups)),
            s1_metrics=_merge_metrics(s1_metrics_agg),
            s2_metrics={},
        )

        rec = blank_iteration_record(self.arm.arm, self.cfg["experiment"]["seed"],
                                     outer_iteration, list(new_pair))
        rec["train"].update({
            "reward_mean": reward_mean,
            "answer_f1_mean": sum(f1s) / len(f1s) if f1s else None,
            "answer_em_mean": sum(ems) / len(ems) if ems else None,
            "zero_variance_group_fraction": art.zero_variance_fraction,
            "s1_keep_rate": (sum(1 for e in keep_events if e.option_names[e.sampled_option] == "KEEP")
                             / len(keep_events)) if keep_events else None,
            "forced_stop_rate": (sum(1 for r in episodes if r.status == "forced_stop") / n_episodes)
                                 if n_episodes else None,
            "model_parse_failure_rate": (sum(1 for r in episodes if r.status.startswith("model_invalid"))
                                         / n_episodes) if n_episodes else None,
            "s1_clip_fraction": art.s1_metrics.get("clip_fraction"),
            "s2_clip_fraction": None,   # r23: filled at finalize (background S2)
            "s1_entropy": art.s1_metrics.get("entropy"),
            "s1_grad_norm": art.s1_metrics.get("grad_norm"),
            "s2_grad_norm": None,
            # backend honesty (§17.1): vLLM-behavior vs Transformers-replay
            # delta — reported, never hidden; None when nothing stepped.
            "backend_logprob_delta_p99": None,
            # r22 Stage 0: per-stage wall-clock attribution + event-loop
            # blocking rollup (additive keys; blocking_sum/walltime ≈ the
            # serialization coefficient — Stage 1/2 must drive it toward 0)
            "stage_rollout_s": _t_rollout - _t0,
            "stage_score_s": _t_score - _t_rollout,
            # r23: with the pipeline ON this is the INLINE update phase
            # (S1 loop + S2 submits); the S2 chain overlaps the next rollout
            # and surfaces in s2_flush_lag_s at finalize.
            "stage_backward_s": _t_backward - _t_score,
            "stage_total_s": _t_total - _t0,
            "rollout_s2_call_s": rollup.get("s2_call_s"),
            "rollout_retrieval_s": rollup.get("retrieval_s"),
            "rollout_s1_forward_s": rollup.get("s1_forward_s"),
            "rollout_walltime_s": rollup.get("walltime_s"),
            # r23 pipelining observability (additive)
            "s2_pipeline_enabled": self.s2_pipeline is not None,
            "s2_pipeline_submitted_mbs": len(s2_futures),
            "s2_pipeline_queued_at_publish": (
                self.s2_pipeline.lag_items() if self.s2_pipeline is not None else None),
        })
        pending = _PendingRecord(
            outer_iteration=outer_iteration,
            rec=rec,
            art=art,
            next_pair=tuple(new_pair),
            s2_futures=list(s2_futures),
            ledger_closures=list(ledger_closures) + [
                lambda: self.ledger.add_episodes(n_valid=n_episodes, n_infra_retries=0),
                lambda: self.ledger.add_s1_rollout(
                    n_decisions=sum(r.n_s1_decisions for r in episodes),
                    n_input_tokens=sum(r.s1_input_tokens for r in episodes)),
                lambda: self.ledger.add_s2_rollout(
                    n_input_tokens=sum(r.s2_input_tokens for r in episodes),
                    n_generated_tokens=sum(r.n_s2_generated_tokens for r in episodes)),
            ],
            published_ts=_time.monotonic(),
        )
        self._pending.append(pending)
        # flush whatever is already finished (earlier iters, and this one when
        # its S2 chain is done — in steady state that happens next iter's
        # rollout has already started, which IS the overlap)
        await self._flush_ready()
        return art

    # ------------------------------------------------------------ r23 flush
    def _settle_s2_ledger_inline(self, s2_m: dict, n_tokens: int) -> None:
        self.ledger.add_s2_backward(n_tokens=n_tokens)
        self.ledger.record_step_opportunity("s2", bool(s2_m.get("stepped", False)))

    def _settle_s2_ledger(self, fut: Future, n_tokens: int) -> None:
        """Executed at finalize — the future is already resolved (flush awaits
        it first); surfaces a failed background update as the real error."""
        s2_m = fut.result()
        self._settle_s2_ledger_inline(s2_m, n_tokens)

    async def _flush_ready(self) -> int:
        """Finalize every pending record whose S2 futures are ALL resolved,
        strictly in submission order. Non-blocking."""
        n = 0
        while self._pending:
            head = self._pending[0]
            if not all(f.done() for f in head.s2_futures):
                break
            await self._finalize_record(head)
            self._pending.popleft()
            n += 1
        return n

    async def flush_through(self, outer_iteration: int | None = None) -> None:
        """Blocking finalize: all pending records up to (and including)
        `outer_iteration` (None = everything). Awaits unresolved S2 futures in
        order — a failed pipeline update re-raises here. train.py calls this
        before checkpoints and before DONE so iterations.jsonl/budget.jsonl
        are complete and the S2 adapter state matches the record."""
        while self._pending:
            head = self._pending[0]
            if outer_iteration is not None and head.outer_iteration > outer_iteration:
                break
            for f in head.s2_futures:
                if not f.done():
                    await asyncio.wrap_future(f)
            await self._finalize_record(head)
            self._pending.popleft()

    async def pause_s2_pipeline_for_checkpoint(self, outer_iteration: int) -> None:
        """Checkpoint path: flush bookkeeping through `outer_iteration`, then
        gate the pipeline and wait until it holds no in-flight model access —
        the adapter save can never interleave with an AdamW step. Caller must
        resume() afterwards."""
        if self.s2_pipeline is not None:
            self.s2_pipeline.pause()
        await self.flush_through(outer_iteration)
        if self.s2_pipeline is not None:
            await self.s2_pipeline.wait_idle()

    async def _finalize_record(self, pending: _PendingRecord) -> None:
        art = pending.art
        if pending.s2_futures:
            s2_results = [f.result() for f in pending.s2_futures]
            art.s2_metrics = _merge_metrics(s2_results)
        for closure in pending.ledger_closures:
            closure()
        self.ledger.append(pending.outer_iteration, list(pending.next_pair))
        rec = pending.rec
        rec["train"]["s2_clip_fraction"] = art.s2_metrics.get("clip_fraction")
        rec["train"]["s2_grad_norm"] = art.s2_metrics.get("grad_norm")
        rec["train"]["backend_logprob_delta_p99"] = art.s2_metrics.get("backend_logprob_delta_p99")
        rec["train"]["s2_flush_lag_s"] = _time.monotonic() - pending.published_ts
        b = self.ledger.totals()
        rec["budget"].update({
            "rollout_episodes_cumulative": b["rollout_episodes_cumulative"],
            "s1_decisions_cumulative": b["s1_decisions_cumulative"],
            "s1_input_processed_tokens_cumulative": b["s1_input_processed_tokens_cumulative"],
            "s2_input_processed_tokens_cumulative": b["s2_input_processed_tokens_cumulative"],
            "s2_generated_tokens_cumulative": b["s2_generated_tokens_cumulative"],
            "s1_backward_processed_tokens_cumulative": b["s1_backward_processed_tokens_cumulative"],
            "s2_backward_processed_tokens_cumulative": b["s2_backward_processed_tokens_cumulative"],
            "gpu_hours_rollout_cumulative": b["gpu_hours_rollout_cumulative"],
            "gpu_hours_training_cumulative": b["gpu_hours_training_cumulative"],
        })
        self.logger.log(rec)

    def save_iteration_checkpoint(
        self,
        outer_iteration: int,
        s1_adapter_dir: str | None,
        s2_adapter_dir: str | None,
        initial_pair_manifest: str,
        resolved_config: str,
        data_cursor: int = 0,
    ) -> dict:
        return self.checkpoints.save_pair(
            outer_iteration=outer_iteration,
            s1_checkpoint_dir=s1_adapter_dir if self.arm.train_s1 else None,
            s2_checkpoint_dir=s2_adapter_dir if self.arm.train_s2 else None,
            s1_version=self.s1_version,
            s2_version=self.s2_version,
            initial_pair_manifest=initial_pair_manifest,
            resolved_config=resolved_config,
            budget_ledger=f"{self.run_dir}/budget.jsonl",
            data_cursor={"episode_offset": data_cursor},
        )


def _merge_metrics(metrics_list: list[dict]) -> dict:
    out: dict[str, Any] = {}
    stepped = [m for m in metrics_list if m.get("stepped")]
    if not stepped:
        return out
    for k in ("loss", "clip_fraction", "entropy", "grad_norm"):
        vals = [m[k] for m in stepped if m.get(k) is not None]
        if vals:
            out[k] = sum(vals) / len(vals)
    # p99 across ALL stepped minibatches (max-of-p99 is a conservative p99):
    p99s = [m["backend_logprob_delta_p99"] for m in stepped
            if m.get("backend_logprob_delta_p99") is not None]
    if p99s:
        out["backend_logprob_delta_p99"] = max(p99s)
    out["n_events"] = sum(m.get("n_events", 0) for m in stepped)
    out["n_stepped"] = len(stepped)
    return out
