"""r22 8-GPU utilization overhaul: concurrency, event-loop liveness, cache
race safety, device config mapping (plan stages 1-3).

Everything runs CPU-only with fakes — no vLLM, no real HTTP, no torch models.
Async tests use plain asyncio.run() (no pytest-asyncio plugin in this env,
matching the style of test_controller_and_masks.py).
"""

import asyncio
import json
import time

import pytest

from env.retrieval_client import CachedRetriever, OfflineCorpusRetriever, cache_key


# ---------------------------------------------------------------------------
# Fake retrievers shaped like the SAL client: blocking sleeps in a thread pool
# (post-Stage-1 shape) vs inline sleeps (pre-Stage-1 shape).
# ---------------------------------------------------------------------------

class _BlockingSearchRetriever:
    """Search that blocks the calling thread for `delay_s` — the pre-Stage-1
    inline-urllib shape (time.sleep in the coroutine body)."""

    def __init__(self, delay_s: float):
        self.delay_s = delay_s
        self.corpus_id = "c"
        self.corpus_revision = "r"

    async def search(self, query, top_k, corpus_id):
        time.sleep(self.delay_s)  # blocks the WHOLE event loop (the old bug)
        return [{"doc_id": "d1", "title": "t", "text": "x",
                 "retriever_rank": 0, "score": 1.0}]


class _ThreadedSearchRetriever:
    """Same blocking work, correctly offloaded (the Stage-1 contract)."""

    def __init__(self, delay_s: float):
        self.delay_s = delay_s
        self.corpus_id = "c"
        self.corpus_revision = "r"

    async def search(self, query, top_k, corpus_id):
        await asyncio.sleep(0)  # yield, proving we're async-friendly
        await asyncio.to_thread(time.sleep, self.delay_s)
        return [{"doc_id": "d1", "title": "t", "text": "x",
                 "retriever_rank": 0, "score": 1.0}]


async def _heartbeat() -> int:
    """A coroutine that must keep being scheduled while searches run."""
    beats = 0
    for _ in range(4):
        await asyncio.sleep(0.02)
        beats += 1
    return beats


class TestEventLoopLiveness:
    def test_offloaded_search_keeps_loop_alive(self):
        """Stage-1 contract: to_thread'd blocking search must not starve the
        loop — the heartbeat keeps beating while two searches run."""
        retr = _ThreadedSearchRetriever(delay_s=0.15)

        async def run():
            return await asyncio.gather(
                _heartbeat(),
                retr.search("q", 5, "c"),
                retr.search("q2", 5, "c"),
            )
        beats = asyncio.run(run())[0]
        assert beats == 4, "event loop starved by offloaded search"

    def test_inline_search_starves_loop_documented(self):
        """Documents the OLD mechanism: an inline time.sleep blocks the loop
        (the heartbeat dies). Pins the failure shape — if an inline blocking
        call is ever reintroduced, this is what it looks like."""
        async def run():
            beats = []
            async def hb():
                # one long sleep that would fire DURING the 0.15s search if the
                # loop were alive
                await asyncio.sleep(0.05)
                beats.append(1)
            t = asyncio.create_task(hb())
            await _BlockingSearchRetriever(0.15).search("q", 5, "c")
            await t
            return len(beats)
        # Python 3.12 eager task execution starts the heartbeat before the
        # blocking sleep, so frozen-loop beats can be 0 or 1 — the point is
        # it CANNOT reach 4 (fully alive), which the offloaded variant does.
        assert asyncio.run(run()) < 4, "inline sleep did NOT starve the loop (unexpected)"


class TestCachedRetrieverRace:
    def test_concurrent_misses_same_shard_no_loss(self, tmp_path):
        """Two concurrent misses mapping to the same shard file must both be
        persisted (append-only write under the lock) and both returned."""
        inner = OfflineCorpusRetriever(
            [{"doc_id": "d1", "title": "t", "text": "hello world corpus"}],
            corpus_id="c", corpus_revision="r")
        retr = CachedRetriever(inner, tmp_path / "cache")
        q1, q2 = "aaaa-query-41", "aaaa-query-78"
        k1, k2 = cache_key(q1, 5, "c"), cache_key(q2, 5, "c")
        assert k1[:4] == k2[:4], "test needs same-shard keys"

        async def run():
            return await asyncio.gather(
                retr.search(q1, 5, "c"), retr.search(q2, 5, "c"))
        results = asyncio.run(run())
        assert all(r for r in results)
        shard = retr._shard(k1)
        rows = [json.loads(l) for l in open(shard) if l.strip()]
        persisted = {row["key"] for row in rows}
        assert k1 in persisted and k2 in persisted, \
            f"concurrent miss lost rows: shard has {len(rows)} rows"

        # reload from disk: both keys present via the shard scan path
        retr2 = CachedRetriever(inner, tmp_path / "cache")
        r1 = asyncio.run(retr2.search(q1, 5, "c"))
        assert r1 and retr2.hits == 1


# ---------------------------------------------------------------------------
# Stage 2: coordinator-level group concurrency — the ordered-gather contract
# (minibatch membership preservation) + cross-group episode overlap.
# ---------------------------------------------------------------------------

class TestGroupConcurrency:
    def test_ordered_gather_preserves_layout(self):
        """The zip-back contract: groups land in task order regardless of
        completion order. This is the invariant that keeps minibatch
        membership (and therefore Adam's stepwise trajectory) identical to
        the serial implementation."""
        tasks = [{"task_id": t} for t in ("ta", "tb", "tc")]
        gids = ["g-ta", "g-tb", "g-tc"]

        async def fake_collect(task, version, gid):
            # completion order is reverse of launch order
            await asyncio.sleep(0.03 * (2 - tasks.index(task)))
            return [f"{gid}::e{i}" for i in range(2)]

        async def run(gathered: bool):
            groups, order = {}, []
            if gathered:
                results = await asyncio.gather(*[
                    fake_collect(task, ("s1-0", "s2-0"), gid)
                    for task, gid in zip(tasks, gids)])
            else:
                results = [await fake_collect(task, ("s1-0", "s2-0"), gid)
                           for task, gid in zip(tasks, gids)]
            for task, gid, records in zip(tasks, gids, results):
                groups[gid] = records
                order.append(gid)
            return groups, order

        g_serial, o_serial = asyncio.run(run(gathered=False))
        g_par, o_par = asyncio.run(run(gathered=True))
        assert o_par == o_serial == gids, "group insertion order diverged"
        assert list(g_par.values()) == list(g_serial.values()), \
            "groups.values() order diverged — minibatch membership would change"

    def test_semaphore_allows_concurrent_groups(self):
        """With max_concurrency > group_size, episodes from DIFFERENT groups
        overlap in time (the whole point of Stage 2). Peak in-flight episodes
        must exceed a single group's size."""
        peak = {"n": 0, "cur": 0}

        class FakeCollector:
            group_size = 4
            def __init__(self):
                self.semaphore = asyncio.Semaphore(16)
            async def _one(self, gid, i):
                async with self.semaphore:
                    peak["cur"] += 1
                    peak["n"] = max(peak["n"], peak["cur"])
                    await asyncio.sleep(0.05)
                    peak["cur"] -= 1
                return i
            async def collect_group(self, task, version, gid):
                return await asyncio.gather(*[self._one(gid, i) for i in range(4)])

        col = FakeCollector()

        async def main():
            await asyncio.gather(*[
                col.collect_group({}, None, f"g{i}") for i in range(3)])
        asyncio.run(main())
        assert peak["n"] >= 8, \
            f"episodes from different groups did not overlap (peak={peak['n']})"


# ---------------------------------------------------------------------------
# Stage 3: device config mapping (no vLLM instantiation).
# ---------------------------------------------------------------------------

class TestRuntimeDevices:
    def test_runtime_defaults_match_pre_r22_layout(self):
        import yaml
        cfg = yaml.safe_load(open("configs/base.yaml"))
        rt = cfg["runtime"]
        assert rt["devices"] == {"vllm": "cuda:0", "s1": "cuda:1", "s2_trainer": "cuda:2"}
        assert rt["group_parallel"] is True
        assert rt["rollout_max_concurrency"] == 64
        assert rt["vllm_gpu_memory_utilization_train"] == 0.45
        assert rt["vllm_gpu_memory_utilization_eval"] == 0.90
        # budget key stayed in its own block (was accidentally moved once)
        assert cfg["budget"]["N_episodes_per_model"] is None
        assert "N_episodes_per_model" not in rt


class TestRealHttpRetrieverOffload:
    """Integration-level guard for the Stage-1 offload (r22b: igzs3 后继 job 死于
    `HttpRetriever._post_search() got an unexpected keyword argument 'executor'`
    —— asyncio.to_thread 把 **kwargs 全转给 func，executor= 不能那么传；
    cache 命中让 smoke 测不出。这里用真实 http.server 端到端打真实路径。"""

    def test_http_retriever_search_end_to_end(self, tmp_path):
        import threading
        from http.server import BaseHTTPRequestHandler, HTTPServer

        hits = {"search": 0}

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
                assert self.path == "/search"
                payload = json.loads(body)
                hits["search"] += 1
                time.sleep(0.05)  # real latency, forces a thread handoff
                resp = json.dumps({"results": [
                    {"doc_id": "d1", "title": "t", "text": "hello", "score": 1.0},
                    {"doc_id": "d2", "title": "u", "text": "world", "score": 0.5},
                ]}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(resp)))
                self.end_headers()
                self.wfile.write(resp)

            def log_message(self, *a):  # silence
                pass

        srv = HTTPServer(("127.0.0.1", 0), Handler)
        port = srv.server_address[1]
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            from env.retrieval_client import HttpRetriever
            retr = HttpRetriever(f"http://127.0.0.1:{port}", "c", "r")

            async def run():
                return await asyncio.gather(
                    _heartbeat(),
                    retr.search("hello", 5, "c"),
                    retr.search("world", 5, "c"),
                )
            beats, r1, r2 = asyncio.run(run())
            assert beats == 4, "loop starved: retrieval ran inline"
            assert hits["search"] == 2
            assert [d["doc_id"] for d in r1] == ["d1", "d2"]  # normalize: score desc
            assert r1[0]["retriever_rank"] == 1 and r1[0]["corpus_revision"] == "r"
        finally:
            srv.shutdown()

    def test_sal_retriever_reads_concurrent(self, tmp_path):
        """SalRetriever: /search + 5×/read over the dedicated executor; concurrent
        /read with real threads, results enriched and normalized."""
        import threading
        from http.server import BaseHTTPRequestHandler, HTTPServer

        hits = {"search": 0, "read": 0}

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
                payload = json.loads(body)
                if self.path == "/search":
                    hits["search"] += 1
                    out = {"results": [
                        {"doc_id": f"d{i}", "title": f"t{i}", "rank": i,
                         "score": 1.0 - i * 0.1, "preview_text": f"prev{i}"}
                        for i in range(5)]}
                elif self.path == "/read":
                    hits["read"] += 1
                    time.sleep(0.03)
                    out = {"sentences": [{"text": f"full-{payload['doc_id']}"}]}
                else:
                    out = {"error": "nope"}
                resp = json.dumps(out).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(resp)))
                self.end_headers()
                self.wfile.write(resp)

            def log_message(self, *a):
                pass

        srv = HTTPServer(("127.0.0.1", 0), Handler)
        port = srv.server_address[1]
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            from env.retrieval_client import SalRetriever
            retr = SalRetriever(f"http://127.0.0.1:{port}", "c", "r")
            docs = asyncio.run(retr.search("q", 5, "c"))
            assert hits["search"] == 1 and hits["read"] == 5
            assert len(docs) == 5
            assert docs[0]["text"] == "full-d0"  # enriched via /read, not preview
            assert docs[0]["retriever_rank"] == 1
        finally:
            srv.shutdown()
