"""统一质量奖励 R_Q（01 §7.2），四组 A/B/C/D 共用。

    R_Q = 1[V] * (0.6 * EM_answer + 0.4 * F1_support)

- V = 最终 JSON 协议正确 **且** 全部引用 (doc_id,sid) 已完整可见。
  空答案（含拒答）、畸形最终 JSON、引用不可见 => V=0。
- 拒答是合法空答案：协议可通过但 EM=0、SF1=0，不得因快速失败获得任何奖励。
- 工具中途可恢复错误不参与奖励计算，不抹掉最终成功（奖励只看最终答案与引用）。
- support 集合的 (doc_id,sid) 须映射回官方 (title,sent_id)：经私有 label store 的
  源别名与内容哈希核对；同标题、同 sid、不同原句不得分（防止文档名碰撞刷分）。
- 仅有答案正确、没有证据的输出最多拿答案分（0.6*EM），不能自动获得支持分。
- 额外只记录、不进入 reward：grounded success、证据覆盖率、串行轮数、重复调用率、
  原子调用数、时延（见 RewardBreakdown 对应字段）。

ground_truth 键是 label-key 形式（"label-key:<qid>"）：reward adapter 从私有 label store
查标签；模型输入永远不含 gold。reward 侧允许读 private label store，agent/工具服务不允许。

官方指标复用 evaluation/metrics.py（normalize/EM/F1、supporting-fact P/R/F1、grounded）。
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

# 绝对导入（不是相对）：verl 可能按文件加载本模块（spec_from_file_location），此时
# __package__ 为空，相对导入会 ImportError。接线侧（verl_adapter）用 pkg:// 前缀走
# import_module（正常包上下文）——注意文件式加载还会在 dataclass 注解解析处因
# sys.modules 未注册而炸，故 reward 的正式接线必须是 pkg://search_agent_latency/training/reward。
from search_agent_latency.evaluation.metrics import (
    SpFact,
    answer_metrics,
    grounded_success,
    sp_prf,
    supporting_fact_metrics,
    update_sp,
)
from search_agent_latency.protocols.final_answer import parse_final_answer
from search_agent_latency.protocols.visibility import EpisodeState, VisibilityState
from search_agent_latency.utils.hashing import sha256_text
from search_agent_latency.utils.io import read_jsonl

LABEL_KEY_PREFIX = "label-key:"

# map_pair 状态：ok=身份核对通过；collision=同标题同 sid 不同原句；unmapped=未知文档/句子
MAP_OK = "ok"
MAP_COLLISION = "collision"
MAP_UNMAPPED = "unmapped"


class RewardError(Exception):
    """奖励计算配置/输入错误。"""


class LabelLookupError(RewardError):
    """label-key 查不到标签或标签行非法。"""


# ---------------------------------------------------------------------------
# 私有 label store
# ---------------------------------------------------------------------------


@dataclass
class GoldLabel:
    """单个 query 的私有标签（gold 答案 + 官方支持事实 + 严格来源核对材料）。

    - sp_official：官方 (title, sent_id) 支持事实集合（Hotpot 句级口径）。
    - sp_sent_sha256：官方支持句**原句内容哈希**，用于严格来源核对。
    - doc_titles / doc_sent_sha256：本 query 相关文档（含同名碰撞文档）的
      doc_id -> title、doc_id -> {sid: 原句哈希}。预测 (doc_id,sid) 只有在
      标题一致、sid 存在、且内容哈希与官方原句一致时才映射为官方键。
    - doc_aliases：doc_id -> 源别名列表（可审计；语料去重合并后的源 ID）。
    """

    query_id: str
    answer: str
    sp_official: tuple[SpFact, ...]
    sp_sent_sha256: dict[SpFact, str]
    doc_titles: dict[str, str]
    doc_sent_sha256: dict[str, dict[int, str]]
    doc_aliases: dict[str, list[str]] = field(default_factory=dict)

    def map_pair(self, doc_id: str, sid: int) -> tuple[SpFact | None, str]:
        """(doc_id,sid) -> 官方 (title,sent_id)，带严格内容核对。

        同标题、同 sid、不同原句（内容哈希不一致）返回 (None, MAP_COLLISION)，
        不得获得支持分。非 gold 句按 (title,sid) 记为预测支持（precision 侧 FP 候选）。
        """
        title = self.doc_titles.get(doc_id)
        if title is None:
            return None, MAP_UNMAPPED
        sent_hashes = self.doc_sent_sha256.get(doc_id, {})
        pred_hash = sent_hashes.get(int(sid))
        if pred_hash is None:
            return None, MAP_UNMAPPED
        key: SpFact = (title, int(sid))
        if key in self.sp_sent_sha256:
            official_hash = self.sp_sent_sha256[key]
            if official_hash is None or official_hash != pred_hash:
                # 同名同 sid 的另一篇文档 / 官方句哈希歧义：身份不符，不得冒名得分
                return None, MAP_COLLISION
        return key, MAP_OK

    def map_pair_title_only(self, doc_id: str, sid: int) -> tuple[SpFact | None, str]:
        """不做内容核对的映射（仅报告官方口径原版输出，不进 reward）。"""
        title = self.doc_titles.get(doc_id)
        if title is None or int(sid) not in self.doc_sent_sha256.get(doc_id, {}):
            return None, MAP_UNMAPPED
        return (title, int(sid)), MAP_OK

    @classmethod
    def from_dict(cls, row: Mapping[str, Any]) -> "GoldLabel":
        """从 label store 行构造（schema 见 LabelStore 文档字符串）。"""
        try:
            query_id = str(row["query_id"])
            answer = row["answer"]
        except (KeyError, TypeError) as e:
            raise LabelLookupError(f"label row missing query_id/answer: {e}") from e
        if not isinstance(answer, str):
            raise LabelLookupError(f"label row {query_id!r}: answer must be str")

        sp: list[SpFact] = []
        for item in row.get("supporting_facts", []) or []:
            if isinstance(item, Mapping):
                sp.append((str(item["title"]), int(item["sent_id"])))
            else:
                sp.append((str(item[0]), int(item[1])))

        sp_hashes: dict[SpFact, str | None] = {}
        raw_hashes = row.get("sp_sent_sha256", {}) or {}
        if isinstance(raw_hashes, Mapping):
            for k, v in raw_hashes.items():
                title, _, sid = str(k).rpartition("#")
                sp_hashes[(title, int(sid))] = str(v)
        else:
            for item in raw_hashes:
                sp_hashes[(str(item["title"]), int(item["sent_id"]))] = str(item["sha256"])

        doc_titles: dict[str, str] = {}
        doc_sent_sha256: dict[str, dict[int, str]] = {}
        doc_aliases: dict[str, list[str]] = {}
        for doc in row.get("docs", row.get("support_docs", [])) or []:
            doc_id = str(doc["doc_id"])
            doc_titles[doc_id] = str(doc["title"])
            doc_aliases[doc_id] = [str(a) for a in doc.get("aliases", []) or []]
            sent_map: dict[int, str] = {}
            for sent in doc.get("sentences", []) or []:
                sid = int(sent["sid"])
                if "sha256" in sent and sent["sha256"]:
                    sent_map[sid] = str(sent["sha256"])
                elif "text" in sent:
                    sent_map[sid] = sha256_text(str(sent["text"]))
                else:
                    raise LabelLookupError(
                        f"label row {query_id!r} doc {doc_id!r} sid {sid}: need sha256 or text")
            doc_sent_sha256[doc_id] = sent_map

        # 未显式提供官方支持句哈希时，从 docs 推导；同名歧义（多个不同原句）记 None，
        # map_pair 将拒绝任何冒名得分（00 §5.2：歧义不允许随便取同名第一篇）。
        for key in sp:
            if key in sp_hashes:
                continue
            title, sid = key
            cand = {sent_map[sid] for did, sent_map in doc_sent_sha256.items()
                    if doc_titles.get(did) == title and sid in sent_map}
            if len(cand) == 1:
                sp_hashes[key] = next(iter(cand))
            else:
                sp_hashes[key] = None

        return cls(
            query_id=query_id,
            answer=answer,
            sp_official=tuple(sp),
            sp_sent_sha256=sp_hashes,
            doc_titles=doc_titles,
            doc_sent_sha256=doc_sent_sha256,
            doc_aliases=doc_aliases,
        )


class LabelStore:
    """私有 label store 读取器（reward adapter 专用；模型输入/工具服务无读取接口）。

    行 schema（private_labels/labels.jsonl，data.corpus.build_corpus 负责产出）::

        {
          "query_id": "hotpot:<id>",
          "answer": "<官方答案>",
          "supporting_facts": [["<title>", 3], ...],
          "sp_sent_sha256": {"<title>#3": "<sha256 官方原句>"} ,
          "docs": [
            {"doc_id": "d_...", "title": "<title>", "aliases": ["<源 ID>"],
             "sentences": [{"sid": 3, "sha256": "<sha256>", "text": "<可选原句>"}]}
          ]
        }

    sp_sent_sha256 也可用列表形式 [{"title":..,"sent_id":..,"sha256":..}]。
    """

    def __init__(self, labels: Mapping[str, GoldLabel]):
        self._labels = dict(labels)

    def __len__(self) -> int:
        return len(self._labels)

    def gold_for(self, query_id: str) -> GoldLabel:
        try:
            return self._labels[str(query_id)]
        except KeyError:
            raise LabelLookupError(f"no label for query_id {query_id!r}") from None

    def resolve_ground_truth(self, ground_truth: str) -> GoldLabel:
        """按 label-key 形式（"label-key:<qid>"）查标签；也接受裸 query_id。"""
        if not isinstance(ground_truth, str) or not ground_truth:
            raise LabelLookupError(f"ground_truth must be non-empty str, got {ground_truth!r}")
        key = ground_truth
        if key.startswith(LABEL_KEY_PREFIX):
            key = key[len(LABEL_KEY_PREFIX):]
        return self.gold_for(key)

    @classmethod
    def from_rows(cls, rows: Iterable[Mapping[str, Any]]) -> "LabelStore":
        labels: dict[str, GoldLabel] = {}
        for row in rows:
            gold = GoldLabel.from_dict(row)
            if gold.query_id in labels:
                raise LabelLookupError(f"duplicate query_id in label store: {gold.query_id!r}")
            labels[gold.query_id] = gold
        return cls(labels)

    @classmethod
    def load(cls, private_dir: str | Path) -> "LabelStore":
        """从 private_labels/ 目录（或 labels.jsonl 路径）加载。"""
        p = Path(private_dir)
        if p.is_dir():
            p = p / "labels.jsonl"
        if not p.exists():
            raise LabelLookupError(f"private label store not found: {p}")
        return cls.from_rows(read_jsonl(p))


def visibility_from_snapshot(snapshot: Mapping[str, Any]) -> VisibilityState:
    """从 episode 可见性快照（VisibilityState.snapshot()）重建可见性状态。

    用于 reward adapter 在离线/异步打分时核对引用可见性；不读取任何 gold 字段。
    """
    vis = VisibilityState()
    for doc_id in snapshot.get("discovered_docs", []) or []:
        vis.discovered_docs.add(str(doc_id))
    for pair in snapshot.get("visible_sentences", []) or []:
        vis.visible_sentences.add((str(pair[0]), int(pair[1])))
    for key, ivs in (snapshot.get("visible_fragments") or {}).items():
        doc_id, _, sid = str(key).rpartition(":")
        vis.visible_fragments[(doc_id, int(sid))] = [(int(a), int(b)) for a, b in ivs]
    for doc_id, q in (snapshot.get("document_query_origins") or {}).items():
        vis.document_query_origins[str(doc_id)] = str(q)
    return vis


# ---------------------------------------------------------------------------
# 奖励配置
# ---------------------------------------------------------------------------


@dataclass
class RewardConfig:
    """training.reward 配置段（默认值与 configs/common.yaml 一致）。"""

    name: str = "rq_quality"
    answer_weight: float = 0.6
    support_weight: float = 0.4
    support_precision_min: float = 0.8
    require_support_recall: bool = True
    require_visible_citations: bool = True

    @classmethod
    def from_cfg(cls, cfg: Any) -> "RewardConfig":
        if cfg is None:
            return cls()
        if isinstance(cfg, cls):
            return cfg
        # ResolvedConfig（点路径 .get + .data）
        if hasattr(cfg, "get") and hasattr(cfg, "data"):
            return cls(
                name=str(cfg.get("training.reward.name", cls.name)),
                answer_weight=float(cfg.get("training.reward.answer_weight", cls.answer_weight)),
                support_weight=float(cfg.get("training.reward.support_weight", cls.support_weight)),
                support_precision_min=float(
                    cfg.get("training.reward.support_precision_min", cls.support_precision_min)),
                require_support_recall=bool(
                    cfg.get("training.reward.require_support_recall", cls.require_support_recall)),
                require_visible_citations=bool(
                    cfg.get("training.reward.require_visible_citations", cls.require_visible_citations)),
            )
        if isinstance(cfg, Mapping):
            if isinstance(cfg.get("training"), Mapping) and isinstance(cfg["training"].get("reward"), Mapping):
                section = cfg["training"]["reward"]
            elif isinstance(cfg.get("reward"), Mapping):
                section = cfg["reward"]
            else:
                section = cfg
            return cls(
                name=str(section.get("name", cls.name)),
                answer_weight=float(section.get("answer_weight", cls.answer_weight)),
                support_weight=float(section.get("support_weight", cls.support_weight)),
                support_precision_min=float(
                    section.get("support_precision_min", cls.support_precision_min)),
                require_support_recall=bool(
                    section.get("require_support_recall", cls.require_support_recall)),
                require_visible_citations=bool(
                    section.get("require_visible_citations", cls.require_visible_citations)),
            )
        raise TypeError(f"unsupported cfg type for RewardConfig: {type(cfg)!r}")


# ---------------------------------------------------------------------------
# RewardBreakdown
# ---------------------------------------------------------------------------


@dataclass
class RewardBreakdown:
    """R_Q 及伴随指标。除 reward 外的字段全部只记录、不进 reward。"""

    reward: float
    v: int
    protocol_ok: bool
    answer_nonempty: bool
    citations_visible: bool
    is_refusal: bool
    em_answer: float
    f1_support: float                      # 严格来源核对后（进 reward）
    support_precision: float
    support_recall: float
    sp_tp: int
    sp_fp: int
    sp_fn: int
    f1_support_title_only: float = 0.0     # 仅报告：不做内容核对的标题口径
    source_check_ok: bool = True
    grounded_success: bool = False         # 只记录
    evidence_coverage: float = 0.0         # 只记录：gold 支持句被完整观察的比例
    serial_rounds: int | None = None       # 只记录：串行轮数（assistant turns）
    duplicate_call_rate: float = 0.0       # 只记录
    atomic_calls: int | None = None        # 只记录
    latency_s: float | None = None         # 只记录
    detail: dict = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "reward": self.reward,
            "v": self.v,
            "protocol_ok": self.protocol_ok,
            "answer_nonempty": self.answer_nonempty,
            "citations_visible": self.citations_visible,
            "is_refusal": self.is_refusal,
            "em_answer": self.em_answer,
            "f1_support": self.f1_support,
            "support_precision": self.support_precision,
            "support_recall": self.support_recall,
            "sp_tp": self.sp_tp,
            "sp_fp": self.sp_fp,
            "sp_fn": self.sp_fn,
            "f1_support_title_only": self.f1_support_title_only,
            "source_check_ok": self.source_check_ok,
            "grounded_success": self.grounded_success,
            "evidence_coverage": self.evidence_coverage,
            "serial_rounds": self.serial_rounds,
            "duplicate_call_rate": self.duplicate_call_rate,
            "atomic_calls": self.atomic_calls,
            "latency_s": self.latency_s,
            "detail": dict(self.detail),
        }


# ---------------------------------------------------------------------------
# 核心打分
# ---------------------------------------------------------------------------


def _dedup_pairs(pred_pairs: Sequence[Sequence]) -> list[tuple[str, int]]:
    out: list[tuple[str, int]] = []
    seen: set[tuple[str, int]] = set()
    for item in pred_pairs:
        pair = (str(item[0]), int(item[1]))
        if pair not in seen:
            seen.add(pair)
            out.append(pair)
    return out


def _support_counts(
    pred_pairs: Sequence[tuple[str, int]],
    gold: GoldLabel,
    *,
    strict: bool,
) -> tuple[dict, int, int]:
    """返回 (官方 sp 累加器 {sp_tp,sp_fp,sp_fn}, 未映射数, 碰撞数)。

    复用官方 sp_prf 计算 P/R/F1；未映射引用（含同名碰撞）计入 sp_fp，
    防止靠文档名碰撞提高 precision。
    """
    unmapped = 0
    collisions = 0
    pred_keys: set[SpFact] = set()
    for doc_id, sid in pred_pairs:
        key, status = gold.map_pair(doc_id, sid) if strict else gold.map_pair_title_only(doc_id, sid)
        if key is None:
            unmapped += 1
            if status == MAP_COLLISION:
                collisions += 1
        else:
            pred_keys.add(key)
    acc = {"sp_tp": 0, "sp_fp": unmapped, "sp_fn": 0}
    gold_set = set(gold.sp_official)
    update_sp(acc, pred_keys, gold_set)
    return acc, unmapped, collisions


def _duplicate_call_rate(tool_calls: Sequence[Any] | None) -> float:
    if not tool_calls:
        return 0.0
    seen: list[str] = []
    for call in tool_calls:
        if isinstance(call, Mapping):
            name = str(call.get("name", call.get("function", {}).get("name", "")))
            args = call.get("arguments", call.get("function", {}).get("arguments", {}))
        else:
            name = str(getattr(call, "name", ""))
            args = getattr(call, "arguments", {})
        seen.append(json.dumps({"name": name, "args": args}, sort_keys=True, ensure_ascii=False, default=str))
    unique = len(set(seen))
    return (len(seen) - unique) / len(seen)


def compute_reward(
    pred_answer: str | None,
    pred_pairs: Sequence[Sequence],
    gold: GoldLabel | Mapping[str, Any],
    visibility: VisibilityState,
    cfg: RewardConfig | Mapping[str, Any] | Any = None,
    *,
    episode: EpisodeState | None = None,
    tool_calls: Sequence[Any] | None = None,
    latency_s: float | None = None,
) -> RewardBreakdown:
    """计算 R_Q（01 §7.2）。

    - pred_answer: 最终答案字符串；**None 表示最终 JSON 畸形/协议失败**；
      空字符串是合法空答案（拒答）。
    - pred_pairs: 最终答案引用的 (doc_id, sid) 列表（协议层已去重，这里再防御性去重）。
    - gold: GoldLabel 或 label store 行 dict。
    - visibility: 本 episode 实际可见性（由执行器按真实返回内容更新）。
    - cfg: RewardConfig / ResolvedConfig / 配置 dict。
    - episode/tool_calls/latency_s: 仅用于附加记录字段，不影响 reward。

    工具中途可恢复错误不进入本函数输入：最终成功不因中间错误被抹掉。
    """
    rcfg = RewardConfig.from_cfg(cfg)
    if not isinstance(gold, GoldLabel):
        gold = GoldLabel.from_dict(gold)

    pairs = _dedup_pairs(pred_pairs or [])
    protocol_ok = pred_answer is not None
    answer_text = "" if pred_answer is None else str(pred_answer)
    answer_nonempty = protocol_ok and bool(answer_text.strip())
    is_refusal = protocol_ok and not answer_nonempty

    visible_pairs = visibility.visible_pairs()
    citations_visible = all(p in visible_pairs for p in pairs)
    v = 1 if (protocol_ok and answer_nonempty
              and (citations_visible or not rcfg.require_visible_citations)) else 0

    am = answer_metrics(answer_text, gold.answer)
    em = float(am.em)

    acc, unmapped, collisions = _support_counts(pairs, gold, strict=True)
    prec, rec, f1_support = sp_prf(acc)      # sp_prf 返回 (P, R, F1)
    acc_title, _, _ = _support_counts(pairs, gold, strict=False)
    _, _, f1_title_only = sp_prf(acc_title)

    reward = v * (rcfg.answer_weight * em + rcfg.support_weight * f1_support)

    # 严格来源核对后的 grounded 指标（官方原版 support 输出同时保留）
    strict_keys = [key for key, _ in (gold.map_pair(d, s) for d, s in pairs) if key is not None]
    visible_keys: set[SpFact] = set()
    for doc_id, sid in visible_pairs:
        key, status = gold.map_pair(doc_id, sid)
        if key is not None:
            visible_keys.add(key)
    source_check_ok = collisions == 0
    g = grounded_success(
        answer_text,
        gold.answer,
        strict_keys,
        list(gold.sp_official),
        [(t, s) for (t, s) in visible_keys],
        protocol_ok=protocol_ok and answer_nonempty,
        support_precision_min=rcfg.support_precision_min,
        require_support_recall=rcfg.require_support_recall,
        source_check_ok=source_check_ok,
    )

    gold_set = set(gold.sp_official)
    covered = sum(1 for key in gold_set if key in visible_keys)
    evidence_coverage = covered / len(gold_set) if gold_set else 0.0

    serial_rounds = int(episode.assistant_turns) if episode is not None else None
    atomic_calls = int(episode.atomic_calls) if episode is not None else None

    detail = {
        "answer_f1": am.f1,
        "answer_precision": am.precision,
        "answer_recall": am.recall,
        "unmapped_citations": unmapped,
        "collision_mismatches": collisions,
        "official_support": supporting_fact_metrics(
            {k for k, _ in (gold.map_pair_title_only(d, s) for d, s in pairs) if k is not None},
            gold_set),
        "reward_config": {
            "name": rcfg.name,
            "answer_weight": rcfg.answer_weight,
            "support_weight": rcfg.support_weight,
            "support_precision_min": rcfg.support_precision_min,
        },
    }
    return RewardBreakdown(
        reward=float(reward),
        v=v,
        protocol_ok=protocol_ok,
        answer_nonempty=answer_nonempty,
        citations_visible=citations_visible,
        is_refusal=is_refusal,
        em_answer=em,
        f1_support=float(f1_support),
        support_precision=float(prec),
        support_recall=float(rec),
        sp_tp=int(acc["sp_tp"]),
        sp_fp=int(acc["sp_fp"]),
        sp_fn=int(acc["sp_fn"]),
        f1_support_title_only=float(f1_title_only),
        source_check_ok=source_check_ok,
        grounded_success=bool(g.grounded_success),
        evidence_coverage=float(evidence_coverage),
        serial_rounds=serial_rounds,
        duplicate_call_rate=_duplicate_call_rate(tool_calls),
        atomic_calls=atomic_calls,
        latency_s=latency_s,
        detail=detail,
    )


def compute_reward_from_final_text(
    final_text: str | None,
    gold: GoldLabel | Mapping[str, Any],
    visibility: VisibilityState,
    cfg: RewardConfig | Mapping[str, Any] | Any = None,
    **kwargs: Any,
) -> RewardBreakdown:
    """便捷入口：直接给最终 assistant 文本，内部做严格 JSON 解析。

    畸形 JSON -> pred_answer=None（协议失败，V=0）；解析成功则取 answer 与引用对。
    """
    if final_text is None:
        return compute_reward(None, [], gold, visibility, cfg, **kwargs)
    parsed = parse_final_answer(str(final_text))
    if not parsed.ok or parsed.final is None:
        return compute_reward(None, [], gold, visibility, cfg, **kwargs)
    return compute_reward(
        parsed.final.answer,
        parsed.final.citation_pairs(),
        gold,
        visibility,
        cfg,
        **kwargs,
    )


# ---------------------------------------------------------------------------
# verl reward 接口（reward.custom_reward_function）：compute_score
# ---------------------------------------------------------------------------

_LABEL_STORE_CACHE: dict[str, "LabelStore"] = {}


def _label_store(private_labels_dir: str | None = None) -> "LabelStore":
    """私有 label store（进程内缓存）；目录可用 SAL_PRIVATE_LABELS_DIR 覆盖。"""
    import os

    key = private_labels_dir or os.environ.get("SAL_PRIVATE_LABELS_DIR", "")
    if not key:
        from search_agent_latency.config import project_root

        key = str(project_root() / "artifacts" / "data" / "corpus" / "private_labels")
    if key not in _LABEL_STORE_CACHE:
        _LABEL_STORE_CACHE[key] = LabelStore.load(key)
    return _LABEL_STORE_CACHE[key]


def compute_score(
    data_source: str = "",
    solution_str: str = "",
    ground_truth: str = "",
    extra_info: dict | None = None,
    **kwargs,
) -> dict:
    """verl reward.custom_reward_function 入口（签名对齐 reward_loop NaiveRewardManager）。

    - solution_str：整段 response 解码文本（含工具观察），最终 JSON 取末尾 answer 形对象；
    - ground_truth："label-key:<qid>"（私有 label store 键）；
    - extra_info：dataset extra_info + loop tool_extra_fields（含 visible_pairs/termination 等）。
    返回 {"score": R_Q, ...}：score 进训练，其余字段进 reward_extra_info（只记录）。
    """
    extra = dict(extra_info or {})
    qid = extra.get("query_id") or ""
    if isinstance(ground_truth, str) and ground_truth.startswith("label-key:"):
        qid = ground_truth[len("label-key:"):] or qid

    # 可见性：loop extra_fields 提供；缺失时按不可见处理（V=0 的保守方向）
    raw_vis = extra.get("visible_pairs") or extra.get("visibility", {}).get("visible_sentences") or []
    vis = VisibilityState()
    for pair in raw_vis:
        doc_id, sid = str(pair[0]), int(pair[1])
        vis.discovered_docs.add(doc_id)
        vis.visible_sentences.add((doc_id, sid))

    try:
        gold = _label_store().resolve_ground_truth(ground_truth or f"label-key:{qid}")
    except Exception as e:  # noqa: BLE001
        return {"score": 0.0, "v": 0, "error": f"label_lookup:{e.__class__.__name__}"}

    rb = compute_reward_from_final_text(solution_str, gold, vis, None)
    return {
        "score": float(rb.reward),
        "v": int(rb.v),
        "em_answer": float(rb.em_answer),
        "f1_support": float(rb.f1_support),
        "grounded_success": bool(rb.grounded_success),
        "is_refusal": bool(rb.is_refusal),
        "atomic_calls": extra.get("atomic_calls"),
        "termination_reason": extra.get("termination_reason"),
    }
