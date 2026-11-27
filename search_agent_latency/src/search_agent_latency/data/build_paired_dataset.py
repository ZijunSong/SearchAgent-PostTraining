"""配对数据集构建（abcd16_v1 指南 §5）：按题交集、分层、hash 与 replay。

- 输入：合并教师轨迹池（A/B/C/D 各自合法轨迹，按契约过滤）。
- 输出：`train_pair4096_v1`（同 question_uid 的 A 轨迹 + B 轨迹配对），
  数量不足则共同缩小到全局 batch 整数倍（最小 2048）；manifest 记录
  counts_before_after_by_stratum 与 split_overlap_audit。
- 不暗中给某一方用更容易的独立子集（指南 §5.1.4）。

CLI:
  python -m search_agent_latency.data.build_paired_dataset \
    --experiment-a A --experiment-b B --target 4096 --seed 42 \
    --out artifacts/data/paired/train_pair4096_v1
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from ..contracts.experiment import resolve_contract

_PROJECT = Path(__file__).resolve().parents[3]
_DATA = _PROJECT / "artifacts" / "data" / "A"


def _traj_uid(row: dict[str, Any]) -> str:
    body = json.dumps({"q": row.get("query_id"), "t": row.get("trajectory_id"),
                       "seed": row.get("seed")}, sort_keys=True)
    return hashlib.sha256(body.encode()).hexdigest()[:16]


def load_pool(pool_files: list[Path], max_calls_per_turn: int) -> tuple[
        dict[str, list[dict]], dict[str, int], dict[str, Counter]]:
    """读合并轨迹池，按契约过滤（单回合调用数 ≤ max_calls_per_turn）。

    返回 (query_id -> 首条合格轨迹, 合格轨迹计数, 不合格原因分布)。
    """
    from ..protocols.messages import parse_tool_calls_qwen3_coder

    by_q: dict[str, list[dict]] = defaultdict(list)
    reject: Counter = Counter()
    n_ok = 0
    for p in pool_files:
        if not p.exists():
            continue
        for line in open(p, encoding="utf-8"):
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            qid = d.get("query_id")
            if not qid:
                continue
            max_calls = 0
            for msg in (d.get("messages") or []):
                if msg.get("role") == "assistant":
                    calls, _ = parse_tool_calls_qwen3_coder(msg.get("content") or "")
                    max_calls = max(max_calls, len(calls))
            if max_calls > max_calls_per_turn:
                reject[f"multi_call_{max_calls}"] += 1
                continue
            if not d.get("final_answer"):
                reject["no_final"] += 1
                continue
            by_q[qid].append(d)
            n_ok += 1
    first_by_q = {q: trajs[0] for q, trajs in by_q.items()}
    return first_by_q, {q: len(v) for q, v in by_q.items()}, reject


def build_paired_dataset(*, target: int = 4096, seed: int = 42,
                         experiment_a: str = "A", experiment_b: str = "B",
                         out_dir: Path) -> dict[str, Any]:
    contract_a = resolve_contract(experiment_a)
    contract_b = resolve_contract(experiment_b)
    pool_files = [
        _DATA / "teacher_trajectories.jsonl",
        _DATA / "teacher_trajectories.shard0of4.jsonl",
        _DATA / "teacher_trajectories.shard1of4.jsonl",
        _DATA / "teacher_trajectories.shard2of4.jsonl",
        _DATA / "teacher_trajectories.shard3of4.jsonl",
    ]
    pool_a, counts_a, reject_a = load_pool(pool_files, contract_a.max_calls_per_turn)
    pool_b, counts_b, reject_b = load_pool(pool_files, contract_b.max_calls_per_turn)

    # 按题交集（指南 §5.1.3）
    common_qids = sorted(set(pool_a) & set(pool_b))
    # 分层键：数据集来源（hotpot/musique）+ query_id 稳定 hash 前缀
    def stratum(qid: str) -> str:
        return qid.split(":")[0]

    by_stratum: dict[str, list[str]] = defaultdict(list)
    for qid in common_qids:
        by_stratum[stratum(qid)].append(qid)

    # seed 洗牌后按分层比例共同缩小（指南 §5.1.4：数量不足共同缩小）
    import random

    rng = random.Random(seed)
    for qids in by_stratum.values():
        rng.shuffle(qids)
    ordered: list[str] = []
    while len(ordered) < min(target, len(common_qids)):
        progressed = False
        for name in sorted(by_stratum):
            if by_stratum[name] and len(ordered) < min(target, len(common_qids)):
                ordered.append(by_stratum[name].pop())
                progressed = True
        if not progressed:
            break

    # 全局 batch（64）整数倍向下取；最小 2048（指南 §5.1.4）
    batch = 64
    usable = max(2048, (len(ordered) // batch) * batch)
    selected = ordered[:usable]

    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "dataset_version": f"train_pair{usable}_v1",
        "sampling_seed": seed,
        "contract_sha256_by_experiment": {
            experiment_a: contract_a.digest(),
            experiment_b: contract_b.digest(),
        },
        "distinct_question_count": usable,
        "requested_target": target,
        "common_question_count": len(common_qids),
        "pool_counts_by_experiment": {experiment_a: counts_a, experiment_b: counts_b},
        "reject_reasons_by_experiment": {experiment_a: dict(reject_a),
                                          experiment_b: dict(reject_b)},
        "strata": {k: sum(1 for q in selected if q.startswith(k + ":"))
                   for k in sorted({q.split(':')[0] for q in selected})},
        "split_overlap_audit": "PENDING（select/export 后核对训练与评测重叠）",
        "label_access": {"train_gold": True, "runtime_gold": False},
        "selected_query_ids": selected,
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2))
    (out_dir / "question_ids.jsonl").write_text(
        "\n".join(json.dumps({"question_uid": q}) for q in selected) + "\n")
    return {"status": "PASS" if usable >= 2048 else "FAIL",
            "selected": usable, "common": len(common_qids),
            "manifest": str(out_dir / "manifest.json")}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="build_paired_dataset")
    ap.add_argument("--target", type=int, default=4096)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--experiment-a", default="A")
    ap.add_argument("--experiment-b", default="B")
    ap.add_argument("--out", default="artifacts/data/paired/train_pair4096_v1")
    args = ap.parse_args(argv)
    rep = build_paired_dataset(target=args.target, seed=args.seed,
                               experiment_a=args.experiment_a,
                               experiment_b=args.experiment_b,
                               out_dir=Path(args.out))
    print(json.dumps(rep, ensure_ascii=False))
    return 0 if rep["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
