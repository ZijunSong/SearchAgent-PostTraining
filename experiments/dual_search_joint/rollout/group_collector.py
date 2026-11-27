"""Group collector (spec §9.1 steps 1-4, §12.1).

Collects G complete episodes per question for one outer iteration. Group
completeness counts ONLY valid episodes: model failures are legal group
members (kept), infrastructure failures are retried from the same starting
point up to a pre-registered limit; if retries are exhausted the whole group is
re-collected or marked invalid — never padded with model failures to fake
completeness, and never refilled selectively (spec §5.4 "不要为得到完整 group
只补采失败答案").
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import Any

from env.reward import episode_reward
from rollout.dual_search_loop import InfraFailure

from .records import EpisodeRecord, validate_group


@dataclass
class CollectionReport:
    n_groups: int = 0
    n_episodes_total: int = 0
    n_model_failures: int = 0
    n_infra_retries: int = 0
    n_invalid_groups: int = 0
    all_zero_groups: int = 0
    notes: list[str] = field(default_factory=list)


class GroupCollector:
    def __init__(
        self,
        loop,                # DualSearchLoop
        task_answers: dict[str, list[str]],   # task_id -> answers (reward-only view)
        group_size: int,
        max_infra_retries: int = 3,
        search_cost_weight: float = 0.05,
        generation_cost_weight: float = 0.02,
        max_search_calls_denom: int = 6,
        max_generated_tokens_denom: int = 8192,
        task_metric: str = "alias_max_token_f1",
        max_concurrency: int = 8,
    ):
        self.loop = loop
        self.task_answers = task_answers
        self.group_size = group_size
        self.max_infra_retries = max_infra_retries
        self.scw = search_cost_weight
        self.gcw = generation_cost_weight
        self.ms_denom = max_search_calls_denom
        self.mg_denom = max_generated_tokens_denom
        self.task_metric = task_metric
        self.semaphore = asyncio.Semaphore(max_concurrency)

    async def _collect_one_episode(
        self, task: dict, pair_version, group_id: str, rollout_index: int,
    ) -> EpisodeRecord:
        episode_id = f"{group_id}::e{rollout_index}"
        last_err: Exception | None = None
        for attempt in range(self.max_infra_retries + 1):
            try:
                async with self.semaphore:
                    return await self.loop.run_episode(
                        task, pair_version, group_id, episode_id, rollout_index
                    )
            except InfraFailure as e:
                last_err = e
                # same starting point retry (spec §5.4)
                continue
        raise RuntimeError(
            f"episode {episode_id} failed after {self.max_infra_retries} infra retries: {last_err}"
        )

    async def collect_group(
        self, task: dict, pair_version, group_id: str,
    ) -> list[EpisodeRecord]:
        """G episodes for one question, all under the same pinned pair version."""
        coros = [
            self._collect_one_episode(task, pair_version, group_id, i)
            for i in range(self.group_size)
        ]
        results = await asyncio.gather(*coros, return_exceptions=True)
        errs = [r for r in results if isinstance(r, Exception)]
        if errs:
            # whole-group re-collection decision belongs to the coordinator; here
            # we surface the failure loudly (no partial groups silently accepted)
            # r22b: full traceback for the FIRST error — 'first error: repr' alone
            # hid the failing frame twice in a row (9wzfe executor kwarg needed a
            # repro, beugo NoneType-mapping still has no location)
            import traceback as _tb
            _tb_str = "".join(
                _tb.format_exception(type(errs[0]), errs[0], errs[0].__traceback__))
            raise RuntimeError(
                f"group {group_id} collection failed for {len(errs)}/{self.group_size} "
                f"episodes; first error: {errs[0]!r}\n"
                f"first-error traceback:\n{_tb_str}"
            )
        records = [r for r in results if isinstance(r, EpisodeRecord)]
        validate_group(records, pair_version, task["task_id"])
        return records

    def score_group(self, records: list[EpisodeRecord]) -> dict:
        """Attach reward to each episode of a complete group. Model failures
        score task 0 but stay in the group (spec §5.4/§8.3)."""
        task_id = records[0].task_id
        answers = self.task_answers.get(task_id)
        if not answers:
            raise KeyError(f"no answers recorded for task {task_id!r}")
        rewards = []
        for r in records:
            model_invalid = r.status in ("model_invalid_query", "model_invalid_answer")
            br = episode_reward(
                final_answer=r.final_answer if r.final_answer is not None else _last_answer(r),
                answers=answers,
                model_invalid=model_invalid,
                n_searches=r.n_searches,
                n_s2_generated_tokens=r.n_s2_generated_tokens,
                search_cost_weight=self.scw,
                generation_cost_weight=self.gcw,
                max_search_calls=self.ms_denom,
                max_generated_tokens=self.mg_denom,
                task_metric=self.task_metric,
            )
            r.reward = br["reward"]
            r.reward_breakdown = br
            rewards.append(br["reward"])
        return {"mean": sum(rewards) / len(rewards), "rewards": rewards}

    def report(self) -> CollectionReport:
        return CollectionReport()


def _last_answer(r: EpisodeRecord) -> str | None:
    finals = [e for e in r.s2_events if e.call_type == "final"]
    if not finals:
        return None
    return finals[-1].parsed_text
