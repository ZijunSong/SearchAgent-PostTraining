"""HotpotQA distractor train/validation 下载、校验与规范化加载（00 §5.1）。

契约要点：
- 来源锁定 `hotpotqa/hotpot_qa`、`distractor` 配置的 train 与 validation 两份官方 split；
- 下载支持续传：已完成且校验通过的文件跳过，失败文件单独重试；失败必须列出明确文件名；
- `verify` 校验 schema + sha256（哈希以下载清单为准，逐文件重算）；
- `load_questions` 输出规范化问题记录，句/段编号沿用作者原始索引，不重新断句。
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Iterable, Iterator

from ..utils.hashing import sha256_file
from ..utils.io import read_json, write_json, write_jsonl

REPO = "hotpotqa/hotpot_qa"
CONFIG = "distractor"
SPLITS: tuple[str, ...] = ("train", "validation")
DATASET_NAME = "hotpotqa"
RAW_FILE_PATTERN = "hotpotqa_distractor_{split}.jsonl"
MANIFEST_NAME = "hotpotqa_download_manifest.json"
SCHEMA_VERSION = "hotpot_qa_distractor_v1"

# 原始行必填字段（schema 校验；id 允许 id/_id 两种上游写法）
REQUIRED_RAW_FIELDS = ("question", "answer", "context", "supporting_facts", "type", "level")


class DownloadError(RuntimeError):
    """下载失败。failed_files 为明确失败文件名；partial 为已成功部分（供续传）。"""

    def __init__(self, message: str, *, failed_files: list[str] | None = None, partial: dict | None = None):
        super().__init__(message)
        self.failed_files: list[str] = list(failed_files or [])
        self.partial: dict = dict(partial or {})


def raw_filename(split: str) -> str:
    return RAW_FILE_PATTERN.format(split=split)


def raw_path(out_dir: str | Path, split: str) -> Path:
    return Path(out_dir) / raw_filename(split)


def manifest_path(out_dir: str | Path) -> Path:
    return Path(out_dir) / MANIFEST_NAME


# ---------------------------------------------------------------------------
# 下载（HF datasets；失败列明确文件名，支持续传）
# ---------------------------------------------------------------------------

def _fetch_split_rows(repo: str, config: str, split: str, cache_dir: Path, revision: str | None) -> list[dict]:
    """拉取一个 split 的原始行。可被测试 monkeypatch。

    优先直链 parquet（hf_hub_download，可续传；企业网下 load_dataset 构建器易卡死），
    元数据/文件清单不可知时回退 datasets.load_dataset。
    """
    rows = _fetch_split_rows_parquet(repo, config, split, cache_dir, revision)
    if rows is not None:
        return rows
    try:
        from datasets import load_dataset  # 延迟 import：裸 Python 导入本模块不需 datasets
    except ImportError as e:  # pragma: no cover - 环境缺依赖时明确报错
        raise DownloadError(f"datasets package is required to download {repo}", failed_files=[]) from e
    kwargs: dict[str, Any] = {"split": split, "cache_dir": str(cache_dir)}
    if revision:
        kwargs["revision"] = revision
    ds = load_dataset(repo, config, **kwargs)
    return [dict(row) for row in ds]


def _hf_endpoint() -> str:
    """HF 文件端点：企业网直连 LFS 常被限速/停滞，默认优先 hf-mirror；可用 HF_ENDPOINT 覆盖。"""
    import os

    return os.environ.get("HF_ENDPOINT", "https://hf-mirror.com").rstrip("/")


def _hf_api_endpoint() -> str:
    """HF 元数据端点：hf-mirror 的 /api 在本网常悬挂，默认用 huggingface.co。"""
    import os

    return os.environ.get("HF_API_ENDPOINT", "https://huggingface.co").rstrip("/")


def _normalize_parquet_rows(rows: list[dict]) -> list[dict]:
    """parquet struct 列式 -> 经典 list 形（load_questions/校验器口径）。

    HF hotpot_qa parquet 的 context 是 {title:[...], sentences:[[...]]}、
    supporting_facts 是 {title:[...], sent_id:[...]}（平行数组 struct）；
    兼容已是 list 形的行，原样返回。
    """
    out: list[dict] = []
    for row in rows:
        row = dict(row)
        ctx = row.get("context")
        if isinstance(ctx, dict) and isinstance(ctx.get("title"), list):
            titles = ctx.get("title") or []
            sents = ctx.get("sentences") or [[]] * len(titles)
            row["context"] = [[str(t), [str(s) for s in (ss or [])]]
                              for t, ss in zip(titles, sents)]
        sp = row.get("supporting_facts")
        if isinstance(sp, dict) and isinstance(sp.get("title"), list):
            titles = sp.get("title") or []
            sids = sp.get("sent_id") or [0] * len(titles)
            row["supporting_facts"] = [[str(t), int(s)] for t, s in zip(titles, sids)]
        out.append(row)
    return out


def _fetch_split_rows_parquet(repo: str, config: str, split: str, cache_dir: Path,
                              revision: str | None) -> list[dict] | None:
    """直链下载 <config>/<split>-*.parquet 并读行；清单不可知时返回 None 走 fallback。

    元数据走 _hf_api_endpoint（huggingface.co），字节走 _hf_endpoint（hf-mirror），
    curl 断点续传（hf_hub_download 在本企业网对 LFS CDN 常卡 0 字节）。
    """
    try:
        import pyarrow.parquet as pq
        from huggingface_hub import HfApi
    except ImportError:
        return None
    try:
        api = HfApi(endpoint=_hf_api_endpoint())
        info = api.dataset_info(repo, revision=revision, files_metadata=False)
        want_prefix = f"{config}/{split}-"
        names = [s.rfilename for s in (info.siblings or [])
                 if s.rfilename.startswith(want_prefix) and s.rfilename.endswith(".parquet")]
        if not names:
            return None
    except Exception:  # noqa: BLE001  —— 元数据失败交给 fallback
        return None
    out: list[dict] = []
    for name in sorted(names):
        url = f"{_hf_endpoint()}/datasets/{repo}/resolve/{revision}/{name}"
        dest = cache_dir / "parquet" / name.replace("/", "__")
        # 已存在且可完整读取（parquet 自校验）-> 跳过下载；
        # 否则 curl -C - 续传（注意：完整文件再续传会 416/rc=22，故必须先做本短路）。
        loaded = False
        if dest.exists() and dest.stat().st_size > 0:
            try:
                out.extend(pq.read_table(dest).to_pylist())
                loaded = True
            except Exception:  # noqa: BLE001  —— 残缺文件走续传
                loaded = False
        if loaded:
            continue
        try:
            _curl_download_resumable(url, dest)
        except Exception as e:  # noqa: BLE001
            raise DownloadError(f"{repo}: failed to download {name}: {e}",
                                failed_files=[name]) from e
        table = pq.read_table(dest)
        out.extend(table.to_pylist())
    return _normalize_parquet_rows(out)


def _curl_download_resumable(url: str, dest: Path, retries: int = 5,
                             max_time_s: int = 3600) -> Path:
    """curl -C - 断点续传下载；失败重试后抛 RuntimeError。

    停滞检测：60s 内 <1KB/s 视为停滞中止（-C - 续传保留已下部分，跨通道/跨次累积）；
    单次总时限 max_time_s，防止网络悬挂把上层重试循环挂死。
    """
    import subprocess

    dest.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["curl", "-sL", "--fail", "--retry", str(retries), "--retry-delay", "3",
           "--speed-limit", "1024", "--speed-time", "60", "--max-time", str(max_time_s),
           "-C", "-", "-o", str(dest), url]
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0 or not dest.exists() or dest.stat().st_size == 0:
        raise RuntimeError(f"curl failed rc={p.returncode}: {p.stderr[-500:]} for {url}")
    return dest


def _validate_raw_row(row: dict) -> list[str]:
    """单行 schema 校验，返回错误列表（空表示通过）。"""
    errors: list[str] = []
    if not (isinstance(row, dict) and (row.get("id") or row.get("_id"))):
        errors.append("missing id")
    for field in REQUIRED_RAW_FIELDS:
        if field not in row:
            errors.append(f"missing field {field}")
    ctx = row.get("context")
    if isinstance(ctx, list):
        for entry in ctx:
            title, sents = _parse_context_entry(entry)
            if not isinstance(title, str) or not isinstance(sents, list) or not all(
                isinstance(s, str) for s in sents
            ):
                errors.append("malformed context entry")
                break
    elif "context" in row:
        errors.append("context is not a list")
    sp = row.get("supporting_facts")
    if isinstance(sp, list):
        for item in sp:
            if _parse_supporting_fact(item) is None:
                errors.append("malformed supporting_facts entry")
                break
    elif "supporting_facts" in row:
        errors.append("supporting_facts is not a list")
    return errors


def _parse_context_entry(entry: Any) -> tuple[str, list[str]]:
    """兼容 [title, sentences]、(title, sentences) 与 {"title":..,"sentences":..} 三种上游形态。"""
    if isinstance(entry, dict):
        return str(entry.get("title", "")), [str(s) for s in entry.get("sentences", [])]
    if isinstance(entry, (list, tuple)) and len(entry) == 2:
        title, sents = entry
        return str(title), [str(s) for s in (sents or [])]
    return "", []


def _parse_supporting_fact(item: Any) -> tuple[str, int] | None:
    """兼容 [title, sent_id] 与 {"title":..,"sent_id":..}；非法返回 None。"""
    if isinstance(item, dict):
        title, sid = item.get("title"), item.get("sent_id")
        if isinstance(title, str) and isinstance(sid, int) and not isinstance(sid, bool):
            return title, sid
        return None
    if isinstance(item, (list, tuple)) and len(item) == 2:
        title, sid = item
        if isinstance(title, str) and isinstance(sid, int) and not isinstance(sid, bool):
            return title, sid
        return None
    return None


def download(
    out_dir: str | Path,
    *,
    repo: str = REPO,
    config: str = CONFIG,
    splits: Iterable[str] = SPLITS,
    revision: str | None = None,
    force: bool = False,
) -> dict:
    """下载 distractor train+validation 到 out_dir，写下载清单（路径+sha256）。

    续传语义：目标文件已存在且 sha256 与清单一致则跳过；失败的文件单独记录，
    其余文件照常完成，最后以 DownloadError.failed_files 明确列出失败文件名。
    重跑 download 只会重试失败文件。
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cache_dir = out / "hf_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "dataset": DATASET_NAME,
        "repo": repo,
        "config": config,
        "revision": revision,
        "splits": list(splits),
        "schema_version": SCHEMA_VERSION,
        "files": {},
        "failed_files": [],
    }
    if manifest_path(out).exists() and not force:
        prev = read_json(manifest_path(out))
        manifest["files"] = dict(prev.get("files", {}))

    failed_files: list[str] = []
    for split in splits:
        dest = raw_path(out, split)
        name = dest.name
        prev_entry = manifest["files"].get(split)
        if not force and dest.exists() and prev_entry:
            try:
                if sha256_file(dest) == prev_entry.get("sha256"):
                    continue  # 已完成，续传跳过
            except OSError:
                pass
        try:
            rows = _fetch_split_rows(repo, config, split, cache_dir, revision)
        except Exception as e:  # noqa: BLE001 - 失败必须列文件名，不吞原因
            failed_files.append(name)
            manifest["files"].pop(split, None)
            manifest.setdefault("errors", {})[split] = f"{type(e).__name__}: {e}"
            continue
        tmp = dest.with_suffix(dest.suffix + ".part")
        n = write_jsonl(tmp, rows)
        os.replace(tmp, dest)
        # schema 全量校验（写盘后校验，失败即删，避免坏文件被续传误跳过）
        row_errors = [err for row in rows for err in _validate_raw_row(row)]
        if row_errors:
            dest.unlink(missing_ok=True)
            failed_files.append(name)
            manifest.setdefault("errors", {})[split] = f"schema: {row_errors[:5]}"
            continue
        manifest["files"][split] = {
            "path": str(dest),
            "file": name,
            "sha256": sha256_file(dest),
            "rows": n,
        }
        manifest.pop("errors", None)
    manifest["failed_files"] = failed_files
    write_json(manifest_path(out), manifest)
    if failed_files:
        raise DownloadError(
            f"hotpotqa download failed for files: {failed_files}",
            failed_files=failed_files,
            partial=manifest,
        )
    return manifest


def verify(data_dir: str | Path, manifest: dict | None = None) -> bool:
    """校验 schema + sha256；缺失 split、不匹配或坏行都返回 False（不完整不算通过）。"""
    out = Path(data_dir)
    try:
        if manifest is None:
            manifest = read_json(manifest_path(out))
        files = manifest.get("files", {})
        expected = list(manifest.get("splits") or SPLITS)
        if not files or set(files) < set(expected):
            return False
        for split, entry in files.items():
            dest = Path(entry.get("path") or raw_path(out, split))
            if not dest.exists():
                return False
            if sha256_file(dest) != entry.get("sha256"):
                return False
            for row in _iter_jsonl_rows(dest):
                if _validate_raw_row(row):
                    return False
        return True
    except Exception:  # noqa: BLE001 - 校验函数只返回布尔
        return False


def _iter_jsonl_rows(path: Path) -> Iterator[dict]:
    import json

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def _infer_split_from_name(path: str | Path) -> str | None:
    name = Path(path).name.lower()
    if "train" in name:
        return "train"
    if "validation" in name or "valid" in name:
        return "validation"
    if "dev" in name:
        return "dev"
    return None


# ---------------------------------------------------------------------------
# 规范化问题加载
# ---------------------------------------------------------------------------

def load_questions(path: str | Path, split: str | None = None) -> list[dict]:
    """规范化 HotpotQA 原始行为统一问题记录。

    输出字段：query_id/dataset/split/question/answer/answer_aliases/support_level/
    supporting_facts/type/level/context。supporting_facts 为 [{"title","sent_id"}]，
    context 为 [{"title","sentences":[原文句子]}]，句号沿用官方索引，不重新断句。
    """
    p = Path(path)
    split = split or _infer_split_from_name(p) or "unknown"
    out: list[dict] = []
    for i, row in enumerate(_iter_jsonl_rows(p)):
        errors = _validate_raw_row(row)
        if errors:
            raise ValueError(f"{p}: line {i + 1}: invalid hotpot row ({errors})")
        raw_id = row.get("id") or row.get("_id")
        context = []
        for entry in row["context"]:
            title, sents = _parse_context_entry(entry)
            context.append({"title": title, "sentences": sents})
        sp = []
        for item in row["supporting_facts"]:
            parsed = _parse_supporting_fact(item)
            assert parsed is not None  # 上面 schema 已校验
            sp.append({"title": parsed[0], "sent_id": parsed[1]})
        out.append(
            {
                "query_id": f"hotpot:{raw_id}",
                "dataset": DATASET_NAME,
                "split": split,
                "question": str(row["question"]),
                "answer": str(row["answer"]),
                "answer_aliases": [str(a) for a in row.get("answer_aliases") or []],
                "support_level": "sentence",
                "supporting_facts": sp,
                "type": row.get("type"),
                "level": row.get("level"),
                "context": context,
                "answerable": True,
            }
        )
    return out
