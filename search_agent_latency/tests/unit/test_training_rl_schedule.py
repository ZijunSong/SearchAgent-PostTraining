"""固定 query schedule sampler 测试（01 §5.4）。"""
from __future__ import annotations

import json

import pytest

from search_agent_latency.training.rl import (QueryScheduleSampler,
                                              verify_batch_against_schedule)


def _write_schedule(tmp_path, n=200):
    path = tmp_path / "query_schedule.jsonl"
    rows = [{"iteration": i // 4, "query_id": f"hotpot:{i}", "rollout": j,
             "extra_info": {"query_id": f"hotpot:{i}"}}
            for i in range(n) for j in range(4)]
    # schedule 是 prompt 顺序表：64 prompt/iter × 200 iter = 12800 行
    path.write_text("\n".join(json.dumps(r) for r in rows[: n]) + "\n")
    return path


def test_schedule_batches_no_refill(tmp_path):
    path = _write_schedule(tmp_path, 200)
    sampler = QueryScheduleSampler(path, prompts_per_iter=64, iterations=2)
    b1 = sampler.next_batch()
    assert b1["iteration"] == 0 and len(b1["query_ids"]) == 64
    assert b1["cursor_start"] == 0 and b1["cursor_end"] == 64
    b2 = sampler.next_batch()
    assert b2["cursor_start"] == 64
    # 无放回：两批无重复
    assert not set(b1["query_ids"]) & set(b2["query_ids"])
    # 耗尽后明确报错，不循环/不补抽
    with pytest.raises(StopIteration):
        for _ in range(10):
            sampler.next_batch()


def test_schedule_deterministic(tmp_path):
    path = _write_schedule(tmp_path, 200)
    a = QueryScheduleSampler(path, prompts_per_iter=64, iterations=2)
    b = QueryScheduleSampler(path, prompts_per_iter=64, iterations=2)
    assert [x["query_ids"] for x in a.batches()] == [x["query_ids"] for x in b.batches()]


def test_cursor_resume(tmp_path):
    path = _write_schedule(tmp_path, 200)
    a = QueryScheduleSampler(path, prompts_per_iter=64, iterations=3)
    a.next_batch()
    state = a.state()
    b = QueryScheduleSampler.restore(path, state)
    assert b.cursor == 64
    batch = b.next_batch()
    assert batch["cursor_start"] == 64
    # 恢复后的批与不中断路径一致
    c = QueryScheduleSampler(path, prompts_per_iter=64, iterations=3)
    c.next_batch()
    assert c.next_batch()["query_ids"] == batch["query_ids"]


def test_verify_batch_against_schedule(tmp_path):
    path = _write_schedule(tmp_path, 200)
    sampler = QueryScheduleSampler(path, prompts_per_iter=64, iterations=1)
    batch = sampler.next_batch()
    assert verify_batch_against_schedule(batch, path)
    tampered = dict(batch)
    tampered["query_ids"] = list(batch["query_ids"])
    tampered["query_ids"][0] = "hotpot:9999"
    with pytest.raises(AssertionError, match="diverged"):
        verify_batch_against_schedule(tampered, path)
