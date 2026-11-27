"""划分与固定预算（00 §5.3）。

契约要点：
- 先按规范化问题做精确 + 近重复分组（近重复 = 归一化 token 集合 Jaccard>=0.9 或
  char 3-gram 相似度>=阈值；阈值固定并写入 manifest），再分配 split；
- 先排除与 Hotpot 官方 validation / MuSiQue dev 的问题重复（精确或近重复）；
- split_seed=20261027 的确定性分配；分组是原子单位，近重复不得跨 split；
- 集合规模：sft_candidates 24576 / rl_train 32768 / dev_quality 1024 / dev_latency 256 /
  smoke_train 32（从训练池固定抽）/ hotpot_eval=官方 validation 全量 /
  musique_eval=官方 answerable dev 全量；
- 数量不足不得跨 split 补齐；输出实际分组/去重数量与冲突清单到 manifests/splits.json。
"""
from __future__ import annotations

import math
import random
import unicodedata
import string
from pathlib import Path
from typing import Iterable

from ..utils.hashing import sha256_json
from ..utils.io import write_json

# 近重复阈值（固定并记录；两条件取或）
TOKEN_JACCARD_THRESHOLD = 0.9
CHAR_TRIGRAM_THRESHOLD = 0.9

# split 分配顺序（表序即优先级；不足时后面的 split 记实际值，不从别的 split 补）
SPLIT_ORDER = ("sft_candidates", "rl_train", "dev_quality", "dev_latency", "smoke_train")
DEFAULT_TARGETS = {
    "sft_candidates": 24576,
    "rl_train": 32768,
    "dev_quality": 1024,
    "dev_latency": 256,
    "smoke_train": 32,
}
DEFAULT_SPLIT_SEED = 20261027

_PUNCT_TABLE = str.maketrans({c: " " for c in string.punctuation})
_ARTICLES = {"a", "an", "the"}


# ---------------------------------------------------------------------------
# 问题规范化与近重复分组
# ---------------------------------------------------------------------------

def normalize_question(text: str) -> str:
    """规范化问题：NFKC + casefold + 标点转空格 + 压缩空白 + 去英文冠词。"""
    s = unicodedata.normalize("NFKC", str(text)).casefold()
    s = s.translate(_PUNCT_TABLE)
    tokens = [t for t in s.split() if t not in _ARTICLES]
    return " ".join(tokens)


def token_set(norm: str) -> frozenset[str]:
    return frozenset(norm.split())


def char_trigrams(norm: str) -> frozenset[str]:
    s = norm.replace(" ", "_")
    if len(s) < 3:
        return frozenset([s]) if s else frozenset()
    return frozenset(s[i : i + 3] for i in range(len(s) - 2))


def jaccard(a: frozenset | set, b: frozenset | set) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    inter = len(a & b)
    union = len(a | b)
    return inter / union if union else 0.0


class _UnionFind:
    def __init__(self, n: int):
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)


def _prefix_tokens(tokens: list[str], freq: dict[str, int], threshold: float) -> list[str]:
    """prefix filtering：Jaccard>=t 的两集必共享前缀（按全局频率升序 + 字典序）。"""
    if not tokens:
        return []
    ordered = sorted(tokens, key=lambda t: (freq.get(t, 0), t))
    keep = max(1, len(ordered) - math.ceil(threshold * len(ordered)) + 1)
    return ordered[:keep]


def group_near_duplicates(
    items: list[tuple[str, str]],
    *,
    token_threshold: float = TOKEN_JACCARD_THRESHOLD,
    trigram_threshold: float = CHAR_TRIGRAM_THRESHOLD,
) -> list[list[str]]:
    """把 (item_id, raw_question) 分组（精确相同 + 近重复并查集合并）。

    近重复判定（阈值固定）：归一化 token 集合 Jaccard>=token_threshold 或
    char 3-gram Jaccard>=trigram_threshold。候选对用 prefix filtering 生成，结果与全量比较一致。
    """
    norms = {item_id: normalize_question(raw) for item_id, raw in items}
    ids = [item_id for item_id, _ in items]
    uf = _UnionFind(len(items))
    index_of = {item_id: i for i, item_id in enumerate(ids)}

    # 1) 精确分组
    by_norm: dict[str, int] = {}
    for item_id in ids:
        key = norms[item_id]
        if key in by_norm:
            uf.union(index_of[item_id], by_norm[key])
        else:
            by_norm[key] = index_of[item_id]

    # 2) 近重复：token 前缀倒排 + trigram 前缀倒排（两个模态都查，取或）
    token_sets = {item_id: sorted(token_set(norms[item_id])) for item_id in ids}
    tri_sets = {item_id: sorted(char_trigrams(norms[item_id])) for item_id in ids}
    for sets, threshold in ((token_sets, token_threshold), (tri_sets, trigram_threshold)):
        freq: dict[str, int] = {}
        for toks in sets.values():
            for t in toks:
                freq[t] = freq.get(t, 0) + 1
        buckets: dict[str, list[str]] = {}
        for item_id in ids:
            for t in _prefix_tokens(sets[item_id], freq, threshold):
                buckets.setdefault(t, []).append(item_id)
        for bucket in buckets.values():
            if len(bucket) < 2:
                continue
            for i in range(len(bucket)):
                for j in range(i + 1, len(bucket)):
                    a, b = bucket[i], bucket[j]
                    if uf.find(index_of[a]) == uf.find(index_of[b]):
                        continue
                    sa = frozenset(sets[a])
                    sb = frozenset(sets[b])
                    if jaccard(sa, sb) >= threshold:
                        uf.union(index_of[a], index_of[b])

    groups: dict[int, list[str]] = {}
    for item_id in ids:
        groups.setdefault(uf.find(index_of[item_id]), []).append(item_id)
    return [sorted(members) for _, members in sorted(groups.items())]


# ---------------------------------------------------------------------------
# build_splits
# ---------------------------------------------------------------------------

def _target_sizes(cfg: dict) -> dict[str, int]:
    out = {}
    for name in SPLIT_ORDER:
        val = cfg.get(name, DEFAULT_TARGETS[name])
        out[name] = int(val)
    return out


def build_splits(
    questions: list[dict],
    cfg: dict,
    *,
    out_path: str | Path | None = None,
    token_threshold: float = TOKEN_JACCARD_THRESHOLD,
    trigram_threshold: float = CHAR_TRIGRAM_THRESHOLD,
) -> dict:
    """执行 00 §5.3 划分，写 manifests/splits.json 并返回 manifest dict。

    questions：load_questions 规范化记录（含 dataset/split 字段）。
    cfg：data 段（sft_candidates/rl_train/dev_quality/dev_latency/smoke_train/split_seed）。
    """
    split_seed = int(cfg.get("split_seed", DEFAULT_SPLIT_SEED))
    targets = _target_sizes(cfg)

    hotpot_eval: list[dict] = []
    musique_eval: list[dict] = []
    train_pool: list[dict] = []
    ignored: dict[str, int] = {}
    for q in questions:
        ds, split = q.get("dataset"), str(q.get("split", "")).lower()
        if ds == "hotpotqa" and split in ("validation", "val"):
            hotpot_eval.append(q)
        elif ds == "musique" and split == "dev":
            if q.get("answerable", True) is False:
                ignored["musique_dev_unanswerable"] = ignored.get("musique_dev_unanswerable", 0) + 1
            else:
                musique_eval.append(q)
        elif ds == "hotpotqa" and split == "train":
            train_pool.append(q)
        else:
            key = f"{ds}:{split}"
            ignored[key] = ignored.get(key, 0) + 1

    # 分组输入：训练池 + eval 全量（eval 只用于排除重复，不参与训练分配）
    items: list[tuple[str, str]] = [(q["query_id"], q["question"]) for q in train_pool + hotpot_eval + musique_eval]
    is_eval: dict[str, bool] = {q["query_id"]: True for q in hotpot_eval + musique_eval}
    for q in train_pool:
        is_eval[q["query_id"]] = False
    groups = group_near_duplicates(items, token_threshold=token_threshold, trigram_threshold=trigram_threshold)

    conflicts: list[dict] = []
    excluded_ids: list[str] = []
    kept_reps: list[str] = []
    dropped_dupes: list[str] = []
    group_records: list[dict] = []
    train_group_count = 0
    for members in groups:
        train_members = [m for m in members if not is_eval.get(m, True)]
        eval_members = [m for m in members if is_eval.get(m, False)]
        record = {"members": members, "n_train": len(train_members), "n_eval": len(eval_members)}
        group_records.append(record)
        if not train_members:
            continue
        if eval_members:
            # 与官方 validation / musique dev 问题重复（精确或近重复）→ 全组排除出训练
            excluded_ids.extend(train_members)
            conflicts.append(
                {
                    "type": "eval_question_overlap",
                    "train_query_ids": train_members,
                    "eval_query_ids": eval_members,
                }
            )
            continue
        train_group_count += 1
        rep = min(train_members)  # 代表取最小 query_id（确定性）
        kept_reps.append(rep)
        dropped_dupes.extend(m for m in train_members if m != rep)

    # 确定性分配：排序后按 split_seed 洗牌，再按表序切块
    kept_reps.sort()
    order = list(kept_reps)
    random.Random(split_seed).shuffle(order)
    alloc: dict[str, list[str]] = {}
    cursor = 0
    insufficient: dict[str, bool] = {}
    for name in SPLIT_ORDER:
        take = targets[name]
        chunk = order[cursor : cursor + take]
        cursor += len(chunk)
        alloc[name] = chunk
        insufficient[name] = len(chunk) < take
    train_reserve = order[cursor:]

    splits_out: dict[str, dict] = {}
    for name in SPLIT_ORDER:
        splits_out[name] = {
            "target": targets[name],
            "actual": len(alloc[name]),
            "query_ids": alloc[name],
            "insufficient": insufficient[name],
        }
    splits_out["hotpot_eval"] = {
        "target": "official_validation_full",
        "actual": len(hotpot_eval),
        "query_ids": sorted(q["query_id"] for q in hotpot_eval),
        "insufficient": False,
    }
    splits_out["musique_eval"] = {
        "target": "official_answerable_dev_full",
        "actual": len(musique_eval),
        "query_ids": sorted(q["query_id"] for q in musique_eval),
        "insufficient": False,
    }

    manifest = {
        "split_seed": split_seed,
        "dedup": {
            "normalize": "NFKC+casefold+punct_to_space+drop_articles+collapse_ws",
            "token_jaccard_threshold": token_threshold,
            "char_trigram_threshold": trigram_threshold,
            "near_dup_rule": "token_jaccard>=thr OR char_trigram_jaccard>=thr",
            "n_input_questions": len(questions),
            "n_train_pool": len(train_pool),
            "n_groups_total": len(groups),
            "n_train_groups": train_group_count,
            "n_duplicates_dropped": len(dropped_dupes),
        },
        "exclusions": {
            "rule": "与 hotpot 官方 validation / musique dev 问题精确或近重复的训练问题整组排除",
            "count": len(excluded_ids),
            "query_ids": sorted(excluded_ids),
        },
        "counts": {
            "ignored": ignored,
            "dropped_duplicate_query_ids": sorted(dropped_dupes),
        },
        "allocation": {
            "rule": "排序后 split_seed 洗牌，按表序切块；不足记 actual，不跨 split 补齐",
            "order_sha256": sha256_json(order),
            "n_train_reserve": len(train_reserve),
            "train_reserve_query_ids": train_reserve,
        },
        "splits": splits_out,
        "conflicts": conflicts,
        "conflict_count": len(conflicts),
        "groups": group_records,
    }
    if out_path is None:
        from ..config import project_root

        out_path = project_root() / "manifests" / "splits.json"
    write_json(out_path, manifest)
    manifest["out_path"] = str(out_path)
    return manifest
