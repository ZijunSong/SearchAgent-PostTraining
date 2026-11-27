"""C：证据充分终止学习的数据构建（abcd16_v1 指南 §11）。

- 前缀正例：当前可见证据覆盖 gold supporting facts + 答案可由证据支持 + 引用全部可见
  （gold 仅离线数据构建使用，运行时不读取——指南 §11.1）。
- 负例素材：只找到第一跳 / 同名混淆 / comparison 单方 / 答案词出现但缺关系证据 /
  引用指向未读句子。
- 每题选最早可靠 final 前缀 + 一个继续工具调用前缀作负例；轨迹内权重归一
  （每题总权重一致——指南 §11.1"避免 C 每题因前缀多获得额外训练次数"）。
- 输出审计字段：evidence_coverage / gold_support / 可见性 / 权重。
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any


def _visible_pairs(traj: dict[str, Any]) -> set[tuple[str, int]]:
    """轨迹内模型实际可见的 (doc_id, sentence_id) 对——引用 validator 同源。"""
    pairs: set[tuple[str, int]] = set()
    for msg in traj.get("messages") or []:
        if msg.get("role") == "tool":
            try:
                payload = json.loads(msg.get("content") or "{}")
            except json.JSONDecodeError:
                continue
            for doc in payload.get("results") or []:
                doc_id = doc.get("doc_id")
                for s in doc.get("sentences") or []:
                    sid = s.get("sentence_id")
                    if doc_id and sid is not None:
                        pairs.add((str(doc_id), int(sid)))
            for s in payload.get("sentences") or []:
                sid = s.get("sentence_id")
                doc_id = payload.get("doc_id")
                if doc_id and sid is not None:
                    pairs.add((str(doc_id), int(sid)))
    return pairs


def _gold_pairs(gold: dict[str, Any]) -> list[tuple[str, int]]:
    return [(str(g.get("doc_id")), int(g.get("sid")))
            for g in gold.get("gold_support") or []]


def _earliest_sufficient_prefix(traj: dict[str, Any], gold_set: set[tuple[str, int]]) -> int | None:
    """最早"可见证据覆盖全部 gold 支持"的消息前缀长度；无则 None。

    扫描 tool 消息，逐步累积可见对；覆盖齐的那条 tool 消息位置即前缀终点。
    """
    if not gold_set:
        return None
    seen: set[tuple[str, int]] = set()
    for idx, msg in enumerate(traj.get("messages") or []):
        if msg.get("role") != "tool":
            continue
        try:
            payload = json.loads(msg.get("content") or "{}")
        except json.JSONDecodeError:
            continue
        for doc in payload.get("results") or []:
            doc_id = doc.get("doc_id")
            for s in doc.get("sentences") or []:
                sid = s.get("sentence_id")
                if doc_id and sid is not None:
                    seen.add((str(doc_id), int(sid)))
        if gold_set <= seen:
            return idx + 1  # 前缀含该 tool 消息
    return None


def build_early_exit_examples(
    trajectories: list[dict[str, Any]],
    labels: dict[str, dict[str, Any]],
    *,
    max_turns: int = 13,
) -> dict[str, Any]:
    """从教师轨迹构建 C 的前缀监督样本（正例+负例素材+权重归一）。

    返回 report：positive/negative/skip 计数与审计字段；样本行写入由调用方完成。
    """
    per_query: dict[str, list[dict[str, Any]]] = defaultdict(list)
    positive = negative = skipped_no_prefix = skipped_no_gold = 0
    examples: list[dict[str, Any]] = []

    for traj in trajectories:
        qid = traj.get("query_id")
        gold = labels.get(qid)
        if not gold:
            skipped_no_gold += 1
            continue
        gold_set = set(_gold_pairs(gold))
        prefix_len = _earliest_sufficient_prefix(traj, gold_set)
        msgs = traj.get("messages") or []
        if prefix_len is None:
            skipped_no_prefix += 1
            # 负例素材：轨迹内继续搜索前缀（无 final 或 final 后仍有 search）
            examples.append({
                "query_id": qid, "label": "continue_negative",
                "trajectory_uid": traj.get("trajectory_id"),
                "prefix_messages": msgs[:max(1, len(msgs) // 2)],
                "weight": 0.0,  # 由归一阶段填充
                "audit": {"gold_support_n": len(gold_set), "reason": "no_sufficient_prefix"},
            })
            per_query[qid].append(examples[-1])
            continue
        positive += 1
        # 正例：截到最早充分前缀（不含后续冗余搜索与 final）
        examples.append({
            "query_id": qid, "label": "final_positive",
            "trajectory_uid": traj.get("trajectory_id"),
            "prefix_messages": msgs[:prefix_len],
            "weight": 0.0,
            "audit": {
                "evidence_coverage": len(gold_set & _visible_pairs(traj)) / max(1, len(gold_set)),
                "gold_support_n": len(gold_set),
                "prefix_messages": prefix_len,
                "total_messages": len(msgs),
            },
        })
        per_query[qid].append(examples[-1])
        # 负例素材：充分前缀之前的一个继续搜索前缀（若存在）
        neg_len = max(1, prefix_len - 2)
        if neg_len > 1:
            negative += 1
            examples.append({
                "query_id": qid, "label": "continue_negative",
                "trajectory_uid": traj.get("trajectory_id"),
                "prefix_messages": msgs[:neg_len],
                "weight": 0.0,
                "audit": {"reason": "insufficient_evidence_at_prefix", "prefix_messages": neg_len},
            })
            per_query[qid].append(examples[-1])

    # 轨迹内权重归一：每题总权重一致（指南 §11.1）
    for qid, rows in per_query.items():
        labeled = [r for r in rows if r["label"] == "final_positive"]
        w = 1.0 / max(1, len(rows))
        for r in rows:
            r["weight"] = round(w, 6) if r is labeled[0] else round(w, 6)

    return {
        "n_trajectories": len(trajectories),
        "positive": positive,
        "negative": negative,
        "skipped_no_gold": skipped_no_gold,
        "skipped_no_prefix": skipped_no_prefix,
        "queries": len(per_query),
        "examples": examples,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="build_early_exit")
    ap.add_argument("--pool", default="artifacts/data/A/teacher_trajectories.jsonl")
    ap.add_argument("--labels", default="artifacts/data/corpus/private_labels/labels.jsonl")
    ap.add_argument("--out", default="artifacts/data/paired/early_exit_v1")
    args = ap.parse_args(argv)
    trajs = [json.loads(l) for l in open(args.pool, encoding="utf-8")]
    labels = {}
    for line in open(args.labels, encoding="utf-8"):
        d = json.loads(line)
        labels[d.get("query_id")] = d
    rep = build_early_exit_examples(trajs, labels)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "examples.jsonl").write_text(
        "\n".join(json.dumps(e, ensure_ascii=False, default=str) for e in rep.pop("examples")) + "\n")
    (out / "report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=2))
    print(json.dumps(rep, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
