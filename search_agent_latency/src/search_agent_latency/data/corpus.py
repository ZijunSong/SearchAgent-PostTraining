"""全局语料 hotpot_musique_pooled_v1 构建（00 §5.2）。

契约要点：
- HotpotQA train+validation 全部 context 文档 + MuSiQue dev 全部 paragraphs 去重后构成固定全局索引；
  每次查询搜索同一全局集合，不按题目过滤候选、不按 gold 预筛文档。
- doc_id = "d_" + sha256(title + canonical_text) 前 16 位；全长稳定哈希 + 短 ID 冲突检查
  （冲突时确定性延长前缀并在 manifest 记录，不同正文不覆盖、不合并）。
- 相同 title 不同正文不覆盖；标题+正文全一致才合并。
- MuSiQue 每个原始 paragraph = 一个公共文档，全文记内部 sid=0（工程引用单位，不是官方句子标注）。
- 私有映射把官方 (title, sent_id) 对应到 (doc_id, sid)；歧义用原始 context 内容哈希解决，
  不允许随便取同名第一篇。MuSiQue 保留段落级 supporting 映射，不伪造句级 gold。
- 检索器只读 public_corpus/；答案与 support 标签放 private_labels/，agent/压缩器/工具服务无读取接口。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

from ..utils.hashing import sha256_file, sha256_text
from ..utils.io import write_json, write_jsonl
from . import hotpot as hotpot_mod
from . import musique as musique_mod

CORPUS_NAME_DEFAULT = "hotpot_musique_pooled_v1"
PUBLIC_DIRNAME = "public_corpus"
PRIVATE_DIRNAME = "private_labels"
DOCS_FILENAME = "docs.jsonl"
LABELS_FILENAME = "labels.jsonl"
ALIASES_FILENAME = "doc_aliases.jsonl"
MANIFEST_FILENAME = "corpus_manifest.json"


# ---------------------------------------------------------------------------
# 稳定哈希与 doc_id
# ---------------------------------------------------------------------------

def canonical_text(sentences: Iterable[str]) -> str:
    """规范化正文：每句压缩空白后以换行连接（仅用于哈希；输出保留原句原文）。"""
    return "\n".join(" ".join(str(s).split()) for s in sentences)


def doc_full_hash(title: str, canonical: str) -> str:
    """全长稳定哈希 sha256(title + canonical_text)（00 §5.2）。"""
    return sha256_text(str(title) + canonical)


def doc_id_for(title: str, canonical: str, short_len: int = 16) -> str:
    """公共文档 ID：d_ + 全长哈希前 short_len 位。"""
    return "d_" + doc_full_hash(title, canonical)[:short_len]


@dataclass
class DocRecord:
    doc_id: str
    full_hash: str
    title: str
    sentences: list[dict]              # [{sid, text}] 保留原句原文
    content_sha256: str                # canonical_text 的 sha256（歧义消解用）
    source_dataset: str
    source_ids: set[str] = field(default_factory=set)   # 全部源 ID 别名

    def to_public_row(self) -> dict:
        return {
            "doc_id": self.doc_id,
            "title": self.title,
            "sentences": list(self.sentences),
            "source_dataset": self.source_dataset,
            "content_sha256": self.content_sha256,
        }


class DocRegistry:
    """文档去重登记簿：title+canonical 全哈希为合并键，短 ID 冲突确定性延长。"""

    def __init__(self, short_len: int = 16):
        self.short_len = short_len
        self.by_full: dict[str, DocRecord] = {}
        self.by_id: dict[str, DocRecord] = {}
        self.collisions: list[dict] = []
        self.input_docs = 0
        self.merged_duplicates = 0

    def register(
        self,
        title: str,
        sentence_texts: list[str],
        source_dataset: str,
        source_id: str,
    ) -> DocRecord:
        """登记一个文档（按 title+canonical 合并；返回已存在的记录时累加别名）。"""
        self.input_docs += 1
        canonical = canonical_text(sentence_texts)
        full = doc_full_hash(title, canonical)
        existing = self.by_full.get(full)
        if existing is not None:
            self.merged_duplicates += 1
            existing.source_ids.add(source_id)
            return existing
        content_sha = sha256_text(canonical)
        doc_id = "d_" + full[: self.short_len]
        # 短 ID 冲突检查：同短 ID 不同全长哈希 → 确定性延长前缀，记录冲突
        n = self.short_len
        while doc_id in self.by_id and self.by_id[doc_id].full_hash != full:
            self.collisions.append(
                {"short_id": doc_id, "full_hash": full, "conflicting_full_hash": self.by_id[doc_id].full_hash}
            )
            n += 4
            if n > len(full):
                raise RuntimeError(f"doc_id collision unresolvable for {full}")
            doc_id = "d_" + full[:n]
        rec = DocRecord(
            doc_id=doc_id,
            full_hash=full,
            title=str(title),
            sentences=[{"sid": i, "text": t} for i, t in enumerate(sentence_texts)],
            content_sha256=content_sha,
            source_dataset=source_dataset,
            source_ids={source_id},
        )
        self.by_full[full] = rec
        self.by_id[doc_id] = rec
        return rec

    def lookup_by_content(self, title: str, sentence_texts: list[str]) -> DocRecord | None:
        return self.by_full.get(doc_full_hash(title, canonical_text(sentence_texts)))


# ---------------------------------------------------------------------------
# 源文件解析
# ---------------------------------------------------------------------------

def default_raw_dir() -> Path:
    """默认原始数据目录：artifacts/data/raw（工程根按 SAL_ROOT/包位置解析）。"""
    from ..config import artifacts_root, load_common

    return artifacts_root(load_common()) / "data" / "raw"


def _resolve_source_files(source: dict, raw_dir: Path) -> dict[str, Path]:
    """把 sources 配置项解析为 {split: 原始文件路径}。

    支持三种写法：显式 files 映射、单文件 path、按 dataset 默认文件名（download 产出）。
    """
    dataset = source["dataset"]
    splits = list(source.get("splits") or ["train"])
    files = source.get("files") or {}
    if files:
        out: dict[str, Path] = {}
        for split in splits:
            if split not in files:
                raise FileNotFoundError(f"source {dataset}: missing file for split {split!r}")
            p = Path(files[split])
            if not p.exists():
                raise FileNotFoundError(f"source {dataset}: file not found: {p}")
            out[split] = p
        return out
    if source.get("path"):
        p = Path(source["path"])
        if not p.exists():
            raise FileNotFoundError(f"source {dataset}: file not found: {p}")
        return {split: p for split in splits}
    out = {}
    for split in splits:
        if dataset == "hotpotqa":
            name = hotpot_mod.raw_filename(split)
            candidates = [raw_dir / name, raw_dir / "hotpot" / name]
        elif dataset == "musique":
            name = musique_mod.raw_filename(split)
            candidates = [raw_dir / name, raw_dir / "musique" / name]
        else:
            raise ValueError(f"unsupported dataset {dataset!r}; provide files/path explicitly")
        p = next((c for c in candidates if c.exists()), None)
        if p is None:
            raise FileNotFoundError(
                f"source {dataset}: file not found: tried {[str(c) for c in candidates]} (run download first)")
        out[split] = p
    return out


# ---------------------------------------------------------------------------
# build_corpus
# ---------------------------------------------------------------------------

def build_corpus(
    sources_cfg: dict,
    out_dir: str | Path,
    *,
    raw_dir: str | Path | None = None,
    short_len: int = 16,
) -> dict:
    """构建 public_corpus/docs.jsonl + private_labels/{labels,doc_aliases}.jsonl，返回 manifest dict。"""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    raw = Path(raw_dir) if raw_dir is not None else default_raw_dir()
    corpus_name = sources_cfg.get("corpus_name", CORPUS_NAME_DEFAULT)
    public_dir = out / sources_cfg.get("public_corpus_dir", PUBLIC_DIRNAME)
    private_dir = out / sources_cfg.get("private_labels_dir", PRIVATE_DIRNAME)
    public_dir.mkdir(parents=True, exist_ok=True)
    private_dir.mkdir(parents=True, exist_ok=True)

    registry = DocRegistry(short_len=short_len)
    labels: list[dict] = []
    conflicts: list[dict] = []
    source_stats: dict[str, dict[str, int]] = {}

    for source in sources_cfg.get("sources", []):
        dataset = source["dataset"]
        if dataset not in ("hotpotqa", "musique"):
            raise ValueError(f"unsupported dataset {dataset!r}")
        files = _resolve_source_files(source, raw)
        stats = source_stats.setdefault(dataset, {"files": 0, "questions": 0, "docs": 0})
        for split, path in files.items():
            stats["files"] += 1
            if dataset == "hotpotqa":
                questions = hotpot_mod.load_questions(path, split=split)
            else:
                questions = musique_mod.load_questions(path, split=split)
            for q in questions:
                stats["questions"] += 1
                if dataset == "hotpotqa":
                    stats["docs"] += _ingest_hotpot_question(q, registry, conflicts, labels)
                else:
                    stats["docs"] += _ingest_musique_question(q, registry, conflicts, labels)

    docs_rows = [rec.to_public_row() for _, rec in sorted(registry.by_id.items())]
    docs_path = public_dir / DOCS_FILENAME
    write_jsonl(docs_path, docs_rows)

    labels_sorted = sorted(labels, key=lambda r: r["query_id"])
    labels_path = private_dir / LABELS_FILENAME
    write_jsonl(labels_path, labels_sorted)

    alias_rows = []
    for _, rec in sorted(registry.by_id.items()):
        alias_rows.append(
            {
                "doc_id": rec.doc_id,
                "full_hash": rec.full_hash,
                "content_sha256": rec.content_sha256,
                "title": rec.title,
                "source_dataset": rec.source_dataset,
                "aliases": sorted(
                    [
                        {"dataset": sid.split(":", 1)[0], "source_id": sid.split(":", 1)[1]}
                        for sid in rec.source_ids
                    ],
                    key=lambda a: (a["dataset"], a["source_id"]),
                ),
            }
        )
    aliases_path = private_dir / ALIASES_FILENAME
    write_jsonl(aliases_path, alias_rows)

    manifest = {
        "corpus_name": corpus_name,
        "public_corpus_dir": str(public_dir),
        "private_labels_dir": str(private_dir),
        "docs": {
            "count": len(docs_rows),
            "path": str(docs_path),
            "sha256": sha256_file(docs_path),
            "source_stats": source_stats,
        },
        "dedup": {
            "key": "sha256(title + canonical_text)",
            "short_len": short_len,
            "input_docs": registry.input_docs,
            "merged_duplicates": registry.merged_duplicates,
            "unique_docs": len(registry.by_full),
            "short_id_collisions": registry.collisions,
        },
        "labels": {
            "count": len(labels_sorted),
            "path": str(labels_path),
            "sha256": sha256_file(labels_path),
            "conflicts": conflicts,
            "conflict_count": len(conflicts),
        },
        "aliases": {
            "count": len(alias_rows),
            "path": str(aliases_path),
            "sha256": sha256_file(aliases_path),
        },
        "mu_sique_paragraph_as_document": bool(sources_cfg.get("mu_sique_paragraph_as_document", True)),
    }
    write_json(out / MANIFEST_FILENAME, manifest)
    return manifest


def _ingest_hotpot_question(q: dict, registry: DocRegistry, conflicts: list[dict], labels: list[dict]) -> int:
    """登记该题全部 context 文档并写入私有 (title,sent_id)->(doc_id,sid) 映射。"""
    n_docs = 0
    # 用原始 context 内容哈希消歧：同名不同正文时必须指向本题 context 构建出的那篇
    entries: list[tuple[str, list[str], DocRecord]] = []
    for entry in q["context"]:
        title, sents = entry["title"], entry["sentences"]
        rec = registry.register(title, sents, "hotpotqa", f"hotpotqa:{title}")
        entries.append((title, sents, rec))
        n_docs += 1
    gold_support: list[dict] = []
    for fact in q["supporting_facts"]:
        title, sent_id = fact["title"], int(fact["sent_id"])
        candidates = [rec for (t, sents, rec) in entries if t == title and 0 <= sent_id < len(sents)]
        # 内容哈希消歧：同题同名多条目时按内容全哈希去重后再判定
        uniq: dict[str, DocRecord] = {rec.full_hash: rec for rec in candidates}
        if len(uniq) == 1:
            rec = next(iter(uniq.values()))
            gold_support.append(
                {
                    "doc_id": rec.doc_id,
                    "sid": sent_id,
                    "title": title,
                    "official": [title, sent_id],
                    "content_sha256": rec.content_sha256,
                }
            )
        elif len(uniq) == 0:
            conflicts.append(
                {"query_id": q["query_id"], "type": "support_not_in_context", "official": [title, sent_id]}
            )
        else:
            # 真歧义（同题同名不同正文）：不允许随便取第一篇，记冲突且不指派
            conflicts.append(
                {
                    "query_id": q["query_id"],
                    "type": "ambiguous_title",
                    "official": [title, sent_id],
                    "candidate_doc_ids": sorted(rec.doc_id for rec in uniq.values()),
                }
            )
    labels.append(
        {
            "query_id": q["query_id"],
            "dataset": q["dataset"],
            "split": q["split"],
            "question": q["question"],
            "answer": q["answer"],
            "answer_aliases": q["answer_aliases"],
            "support_level": "sentence",
            "supporting_facts": [[f["title"], f["sent_id"]] for f in q["supporting_facts"]],
            "gold_support": gold_support,
            "type": q.get("type"),
            "level": q.get("level"),
        }
    )
    return n_docs


def _ingest_musique_question(q: dict, registry: DocRegistry, conflicts: list[dict], labels: list[dict]) -> int:
    """MuSiQue：每 paragraph 一个文档（全文内部 sid=0），support 映射保持段落级。"""
    n_docs = 0
    para_by_idx: dict[str, DocRecord] = {}
    for para in q["paragraphs"]:
        rec = registry.register(para["title"], [para["paragraph_text"]], "musique", f"musique:{para['idx']}")
        para_by_idx[str(para["idx"])] = rec
        n_docs += 1
    gold_support: list[dict] = []
    for fact in q["supporting_facts"]:
        pidx = str(fact["paragraph_idx"])
        rec = para_by_idx.get(pidx)
        if rec is None:
            conflicts.append(
                {"query_id": q["query_id"], "type": "support_paragraph_not_found", "paragraph_idx": pidx}
            )
            continue
        gold_support.append(
            {
                "doc_id": rec.doc_id,
                "sid": 0,  # 全文内部 sid=0；官方支持段落指标用 source paragraph ID 计算
                "title": fact["title"],
                "official": None,
                "paragraph_idx": pidx,
                "content_sha256": rec.content_sha256,
            }
        )
    labels.append(
        {
            "query_id": q["query_id"],
            "dataset": q["dataset"],
            "split": q["split"],
            "question": q["question"],
            "answer": q["answer"],
            "answer_aliases": q["answer_aliases"],
            "support_level": "paragraph",
            "supporting_facts": [[f["title"], f["paragraph_idx"]] for f in q["supporting_facts"]],
            "gold_support": gold_support,
            "type": None,
            "level": None,
        }
    )
    return n_docs


# ---------------------------------------------------------------------------
# 加载（检索器只读 public；reward 侧读 private）
# ---------------------------------------------------------------------------

def _resolve_dir(path: Path, inner: str, filename: str) -> Path:
    direct = path / filename
    if direct.exists():
        return direct
    nested = path / inner / filename
    if nested.exists():
        return nested
    raise FileNotFoundError(f"{filename} not found under {path} or {path / inner}")


def load_docs(corpus_dir: str | Path) -> dict[str, dict]:
    """读取 public_corpus/docs.jsonl -> {doc_id: 文档行}。"""
    from ..utils.io import read_jsonl

    p = _resolve_dir(Path(corpus_dir), PUBLIC_DIRNAME, DOCS_FILENAME)
    rows = read_jsonl(p)
    out: dict[str, dict] = {}
    for row in rows:
        doc_id = row["doc_id"]
        if doc_id in out:
            raise ValueError(f"duplicate doc_id in docs.jsonl: {doc_id}")
        out[doc_id] = row
    return out


def load_labels(private_dir: str | Path) -> dict[str, dict]:
    """读取 private_labels/labels.jsonl -> {query_id: gold 行}（含官方映射，agent 不可读）。"""
    from ..utils.io import read_jsonl

    p = _resolve_dir(Path(private_dir), PRIVATE_DIRNAME, LABELS_FILENAME)
    rows = read_jsonl(p)
    out: dict[str, dict] = {}
    for row in rows:
        qid = row["query_id"]
        if qid in out:
            raise ValueError(f"duplicate query_id in labels.jsonl: {qid}")
        out[qid] = row
    return out


def load_doc_aliases(private_dir: str | Path) -> dict[str, list[str]]:
    """读取源 ID 别名映射 -> {f'{dataset}:{source_id}': [doc_id, ...]}。"""
    from ..utils.io import read_jsonl

    p = _resolve_dir(Path(private_dir), PRIVATE_DIRNAME, ALIASES_FILENAME)
    out: dict[str, list[str]] = {}
    for row in read_jsonl(p):
        for alias in row.get("aliases", []):
            key = f"{alias['dataset']}:{alias['source_id']}"
            out.setdefault(key, []).append(row["doc_id"])
    return out
