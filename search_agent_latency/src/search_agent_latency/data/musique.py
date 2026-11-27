"""MuSiQue-Ans dev 下载、校验与规范化加载（00 §5.1）。

契约要点：
- 优先官方 stonybrooknlp/musique 的 `download_data.sh` 发布包（脚本用 gdown 从 Google Drive 拉
  musique_v1.0.zip，内含 musique_ans_v1.0_dev.jsonl；解析脚本得到直链/文件 ID 后下载解包）；
- 官方分发不可达时回退镜像 HF 数据集 `dgslibisey/MuSiQue` 的 `musique_ans_v1.0_dev.jsonl`，
  并在清单中记录镜像来源与 SHA，不能混入不同版本（本模块只产出固定版本文件名）；
- 下载支持续传（完成文件跳过、断点 Range 续传、失败列明确文件名）；
- `load_questions` 保留段落级 supporting 映射（不伪造句级 gold）；每段落=一个文档、内部 sid=0。
"""
from __future__ import annotations

import io
import json
import os
import re
import tarfile
import zipfile
from pathlib import Path
from typing import Any, Callable, Iterator

from ..utils.hashing import sha256_file
from ..utils.io import read_json, write_json

OFFICIAL_REPO_URL = "https://github.com/stonybrooknlp/musique"
OFFICIAL_SCRIPT_URL = "https://raw.githubusercontent.com/stonybrooknlp/musique/main/download_data.sh"
MIRROR_REPO = "dgslibisey/MuSiQue"
MIRROR_REPO_TYPE = "dataset"
MIRROR_FILE = "musique_ans_v1.0_dev.jsonl"

DATASET_NAME = "musique"
SPLITS: tuple[str, ...] = ("dev",)
RAW_FILE_PATTERN = "musique_ans_v1.0_{split}.jsonl"
MANIFEST_NAME = "musique_download_manifest.json"
SCHEMA_VERSION = "musique_ans_v1.0"

REQUIRED_RAW_FIELDS = ("question", "answer", "answer_aliases", "answerable", "paragraphs")


class DownloadError(RuntimeError):
    """下载失败。failed_files 为明确失败文件名；partial 为已成功部分（供续传）。"""

    def __init__(self, message: str, *, failed_files: list[str] | None = None, partial: dict | None = None):
        super().__init__(message)
        self.failed_files: list[str] = list(failed_files or [])
        self.partial: dict = dict(partial or {})


def raw_filename(split: str = "dev") -> str:
    return RAW_FILE_PATTERN.format(split=split)


def raw_path(out_dir: str | Path, split: str = "dev") -> Path:
    return Path(out_dir) / raw_filename(split)


def manifest_path(out_dir: str | Path) -> Path:
    return Path(out_dir) / MANIFEST_NAME


# ---------------------------------------------------------------------------
# 低层 HTTP（可被测试替换 fetch）
# ---------------------------------------------------------------------------

def _http_fetch(url: str, start: int = 0) -> tuple[int, bytes]:
    """下载 URL 字节；start>0 时用 Range 续传。返回 (status, chunk)。

    status 206=续传成功，200=服务端不支持 Range（调用方需从头重下）。
    """
    import urllib.request

    headers = {"User-Agent": "search-agent-latency/1.0"}
    if start > 0:
        headers["Range"] = f"bytes={start}-"
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=60) as resp:
        return int(resp.status), resp.read()


def _download_url(url: str, dest: Path, fetch: Callable[[str, int], tuple[int, bytes]] | None = None) -> Path:
    """下载到 dest，支持断点续传（dest.part 作为断点文件，完成后原子改名）。"""
    fetch = fetch or _http_fetch
    part = dest.with_suffix(dest.suffix + ".part")
    offset = part.stat().st_size if part.exists() else 0
    status, chunk = fetch(url, offset)
    if offset > 0 and status == 206:
        with open(part, "ab") as f:
            f.write(chunk)
    else:
        # 服务端返回 200（不支持 Range）或首次下载：从头写
        with open(part, "wb") as f:
            f.write(chunk)
    os.replace(part, dest)
    return dest


def _fetch_text(url: str) -> str:
    status, chunk = _http_fetch(url, 0)
    if status != 200:
        raise RuntimeError(f"unexpected status {status} for {url}")
    return chunk.decode("utf-8")


_URL_RE = re.compile(r"https?://[^\s\"'<>`]+")
# 官方 download_data.sh 实际用 gdown 从 Google Drive 拉 musique_v1.0.zip（含 musique_ans_v1.0_*）
_GDRIVE_ID_RES = (
    re.compile(r"gdown\s+(?:--id\s+|[^\s]*\bid[=\s])([A-Za-z0-9_-]{10,})"),
    re.compile(r"drive\.google\.com/file/d/([A-Za-z0-9_-]{10,})"),
)
_ZIP_NAME_RE = re.compile(r'ZIP_NAME="([^"]+)"')


def _parse_official_assets(script_text: str) -> list[dict]:
    """从 download_data.sh 提取官方发布资产：直链 URL 或 gdown/Google Drive 文件 ID。

    返回 [{"kind": "url"|"gdrive", "url"/"file_id", "name"}]，dev/ans 包优先（确定性排序）。
    """
    m = _ZIP_NAME_RE.search(script_text)
    zip_name = m.group(1) if m else None
    assets: list[dict] = []
    for u in _URL_RE.findall(script_text):
        low = u.lower()
        if "musique" not in low:
            continue
        if not (low.endswith(".tar.gz") or low.endswith(".tgz") or low.endswith(".zip") or low.endswith(".jsonl")):
            continue
        assets.append({"kind": "url", "url": u, "name": Path(u.split("?")[0]).name})
    seen_ids: set[str] = set()
    for rx in _GDRIVE_ID_RES:
        for gm in rx.finditer(script_text):
            fid = gm.group(1)
            if fid in seen_ids:
                continue
            seen_ids.add(fid)
            assets.append({"kind": "gdrive", "file_id": fid, "name": zip_name or f"gdrive_{fid}.zip"})

    def _score(a: dict) -> tuple[int, str]:
        low = (a["name"] + " " + a.get("url", "")).lower()
        s = 0
        if "ans" in low:
            s += 4
        if "dev" in low:
            s += 2
        if "1.0" in low or "v1.0" in low:
            s += 1
        return (-s, a["name"])

    assets.sort(key=_score)
    return assets


def _gdrive_urls(file_id: str) -> list[str]:
    """Google Drive 公开文件的直链候选（usercontent 优先，uc 兜底）。"""
    return [
        f"https://drive.usercontent.google.com/download?id={file_id}&export=download&confirm=t",
        f"https://drive.google.com/uc?export=download&id={file_id}",
    ]


def _looks_like_html(path: Path) -> bool:
    """Google Drive 大文件可能回 HTML 中转页；识别后换下一 URL。"""
    try:
        with open(path, "rb") as f:
            head = f.read(512).lstrip().lower()
        return head.startswith(b"<!doctype html") or head.startswith(b"<html") or head.startswith(b"<head")
    except OSError:
        return False


def _extract_dev_member(archive_path: Path, dest: Path) -> bool:
    """从 tar.gz/zip 中抽出 musique_ans_v1.0_dev.jsonl 到 dest；找不到返回 False。"""
    name = archive_path.name.lower()
    if name.endswith(".tar.gz") or name.endswith(".tgz"):
        with tarfile.open(archive_path, "r:gz") as tf:
            for member in tf.getmembers():
                if Path(member.name).name == MIRROR_FILE and member.isfile():
                    src = tf.extractfile(member)
                    if src is None:
                        return False
                    with open(dest, "wb") as out, src:
                        out.write(src.read())
                    return True
        return False
    if name.endswith(".zip"):
        with zipfile.ZipFile(archive_path) as zf:
            for member in zf.namelist():
                if Path(member).name == MIRROR_FILE and not member.endswith("/"):
                    with zf.open(member) as src, open(dest, "wb") as out:
                        out.write(src.read())
                    return True
        return False
    return False


def _download_official(
    out_dir: Path,
    dest: Path,
    *,
    fetch_text: Callable[[str], str] | None = None,
    fetch_download: Callable[[str, Path], Path] | None = None,
) -> dict:
    """官方路径：解析 download_data.sh 发布资产并下载/解包。失败抛异常（由调用方决定回退）。"""
    fetch_text = fetch_text or _fetch_text
    fetch_download = fetch_download or _download_url
    script_text = fetch_text(OFFICIAL_SCRIPT_URL)
    assets = _parse_official_assets(script_text)
    if not assets:
        raise RuntimeError("download_data.sh contains no musique asset")
    errors: list[str] = []
    for asset in assets:
        urls = [asset["url"]] if asset["kind"] == "url" else _gdrive_urls(asset["file_id"])
        tmp = out_dir / ("official_" + asset["name"])
        for url in urls:
            try:
                fetch_download(url, tmp)
                if _looks_like_html(tmp):
                    tmp.unlink(missing_ok=True)
                    errors.append(f"{url}: HTML interstitial")
                    continue
                if tmp.name.lower().endswith(".jsonl"):
                    os.replace(tmp, dest)
                elif not _extract_dev_member(tmp, dest):
                    tmp.unlink(missing_ok=True)
                    errors.append(f"{url}: no {MIRROR_FILE} member")
                    continue
                tmp.unlink(missing_ok=True)
                return {
                    "source": "official",
                    "source_repo": OFFICIAL_REPO_URL,
                    "source_url": url,
                    "source_asset": asset["name"],
                    "download_data_sh": OFFICIAL_SCRIPT_URL,
                }
            except Exception as e:  # noqa: BLE001 - 尝试下一个候选 URL
                tmp.unlink(missing_ok=True)
                errors.append(f"{url}: {type(e).__name__}: {e}")
    raise RuntimeError("official download failed: " + "; ".join(errors))


def _download_mirror(dest: Path, revision: str | None = None) -> dict:
    """镜像路径：HF 数据集 dgslibisey/MuSiQue 的 musique_ans_v1.0_dev.jsonl。

    多通道回退（hf-mirror 对个别 repo 会中途掐断；huggingface.co 走 302 CDN 可用）：
    同一 dest 断点续传跨通道累积。文件已完整（全行 JSON 可解析）则直接跳过下载。
    revision 缺省时退回 main 并如实记录（正式流程由 CLI 传 locks 锁定 revision）。
    """
    import os

    from .hotpot import _curl_download_resumable

    def _complete() -> bool:
        if not dest.exists() or dest.stat().st_size == 0:
            return False
        try:
            with open(dest, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        json.loads(line)
            return True
        except Exception:  # noqa: BLE001
            return False

    if _complete():
        return {"source": "hf_mirror_cached", "source_repo": MIRROR_REPO,
                "source_url": f"cached:{dest}", "revision": revision,
                "revision_pinned": revision is not None}

    rev = revision or "main"
    endpoints = []
    for ep in (os.environ.get("HF_ENDPOINT", "https://hf-mirror.com"),
               "https://huggingface.co"):
        ep = ep.rstrip("/")
        if ep not in endpoints:
            endpoints.append(ep)
    errors: list[str] = []
    for ep in endpoints:
        url = f"{ep}/datasets/{MIRROR_REPO}/resolve/{rev}/{MIRROR_FILE}"
        try:
            _curl_download_resumable(url, dest, max_time_s=3600)
            if _complete():
                return {
                    "source": "hf_mirror",
                    "source_repo": MIRROR_REPO,
                    "source_url": url,
                    "revision": revision,
                    "revision_pinned": revision is not None,
                }
            errors.append(f"{ep}: incomplete after download")
        except Exception as e:  # noqa: BLE001
            errors.append(f"{ep}: {e}")
    raise RuntimeError("; ".join(errors))


# ---------------------------------------------------------------------------
# schema 校验
# ---------------------------------------------------------------------------

def _validate_raw_row(row: dict) -> list[str]:
    errors: list[str] = []
    if not (isinstance(row, dict) and row.get("id")):
        errors.append("missing id")
    for field in REQUIRED_RAW_FIELDS:
        if field not in row:
            errors.append(f"missing field {field}")
    paras = row.get("paragraphs")
    if isinstance(paras, list):
        for p in paras:
            if not isinstance(p, dict) or not isinstance(p.get("title"), str) or not isinstance(
                p.get("paragraph_text"), str
            ):
                errors.append("malformed paragraphs entry")
                break
            if "idx" not in p:
                errors.append("paragraph missing idx")
                break
    elif "paragraphs" in row:
        errors.append("paragraphs is not a list")
    aliases = row.get("answer_aliases")
    if aliases is not None and not isinstance(aliases, list):
        errors.append("answer_aliases is not a list")
    return errors


def _iter_jsonl_rows(path: Path) -> Iterator[dict]:
    import json

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


# ---------------------------------------------------------------------------
# 下载 / 校验 / 加载
# ---------------------------------------------------------------------------

def download(
    out_dir: str | Path,
    *,
    allow_mirror_fallback: bool = True,
    force: bool = False,
    split: str = "dev",
    revision: str | None = None,
    fetch_text: Callable[[str], str] | None = None,
    fetch_download: Callable[[str, Path], Path] | None = None,
) -> dict:
    """下载 musique_ans_v1.0_dev.jsonl：优先官方发布包，失败回退镜像并记录来源与 SHA。

    续传：目标文件已存在且 schema+清单 sha 通过则跳过；断点由 _download_url 的 .part 处理。
    两条路径都失败时抛 DownloadError，failed_files 明确列出失败文件名。
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    dest = raw_path(out, split)
    name = dest.name
    prev = read_json(manifest_path(out)) if manifest_path(out).exists() else {}
    if not force and dest.exists():
        entry = prev.get("files", {}).get(split)
        if entry and entry.get("sha256") == sha256_file(dest):
            rows_ok = True
            for row in _iter_jsonl_rows(dest):
                if _validate_raw_row(row):
                    rows_ok = False
                    break
            if rows_ok:
                return prev

    source_info: dict | None = None
    errors: list[str] = []
    try:
        source_info = _download_official(
            out, dest, fetch_text=fetch_text, fetch_download=fetch_download
        )
    except Exception as e:  # noqa: BLE001
        errors.append(f"official: {type(e).__name__}: {e}")
        source_info = None
    if source_info is None and allow_mirror_fallback:
        try:
            source_info = _download_mirror(dest, revision=revision)
        except Exception as e:  # noqa: BLE001
            errors.append(f"mirror: {type(e).__name__}: {e}")
            source_info = None

    if source_info is None:
        manifest = {
            "dataset": DATASET_NAME,
            "schema_version": SCHEMA_VERSION,
            "files": {},
            "failed_files": [name],
            "errors": errors,
        }
        write_json(manifest_path(out), manifest)
        raise DownloadError(
            f"musique download failed for files: [ {name} ] ({'; '.join(errors)})",
            failed_files=[name],
            partial=manifest,
        )

    # 写盘后 schema 校验；坏文件删除并按失败上报
    row_errors: list[str] = []
    n_rows = 0
    if dest.exists():
        for i, row in enumerate(_iter_jsonl_rows(dest)):
            n_rows += 1
            errs = _validate_raw_row(row)
            if errs:
                row_errors.append(f"line {i + 1}: {errs}")
                break
    else:
        row_errors.append("output file missing after download")
    if row_errors:
        dest.unlink(missing_ok=True)
        manifest = {
            "dataset": DATASET_NAME,
            "schema_version": SCHEMA_VERSION,
            "files": {},
            "failed_files": [name],
            "errors": errors + row_errors,
            **source_info,
        }
        write_json(manifest_path(out), manifest)
        raise DownloadError(
            f"musique download failed for files: [ {name} ] (schema: {row_errors})",
            failed_files=[name],
            partial=manifest,
        )

    manifest = {
        "dataset": DATASET_NAME,
        "schema_version": SCHEMA_VERSION,
        "files": {
            split: {
                "path": str(dest),
                "file": name,
                "sha256": sha256_file(dest),
                "rows": n_rows,
            }
        },
        "failed_files": [],
        **source_info,
    }
    write_json(manifest_path(out), manifest)
    return manifest


def verify(data_dir: str | Path, manifest: dict | None = None) -> bool:
    """校验 schema + sha256（含版本文件名固定为 musique_ans_v1.0_*，不混版本）。"""
    out = Path(data_dir)
    try:
        if manifest is None:
            manifest = read_json(manifest_path(out))
        files = manifest.get("files", {})
        if not files:
            return False
        if manifest.get("schema_version") != SCHEMA_VERSION:
            return False
        for split, entry in files.items():
            if Path(entry.get("file", "")).name != raw_filename(split):
                return False
            dest = Path(entry.get("path") or raw_path(out, split))
            if not dest.exists():
                return False
            if sha256_file(dest) != entry.get("sha256"):
                return False
            for row in _iter_jsonl_rows(dest):
                if _validate_raw_row(row):
                    return False
        return True
    except Exception:  # noqa: BLE001
        return False


def _infer_split_from_name(path: str | Path) -> str:
    name = Path(path).name.lower()
    if "dev" in name:
        return "dev"
    if "train" in name:
        return "train"
    if "test" in name:
        return "test"
    return "unknown"


def load_questions(path: str | Path, split: str | None = None) -> list[dict]:
    """规范化 MuSiQue 原始行为统一问题记录（00 §5.2：段落级 support，不伪造句级 gold）。

    supporting_facts 为段落级 [{"title","paragraph_idx"}]；paragraphs 保留原始
    idx/title/paragraph_text/is_supporting。type/level 官方无此字段，置 None。
    """
    p = Path(path)
    split = split or _infer_split_from_name(p)
    out: list[dict] = []
    for i, row in enumerate(_iter_jsonl_rows(p)):
        errors = _validate_raw_row(row)
        if errors:
            raise ValueError(f"{p}: line {i + 1}: invalid musique row ({errors})")
        paragraphs = []
        sp: list[dict] = []
        for para in row["paragraphs"]:
            entry = {
                "idx": str(para.get("idx")),
                "title": str(para["title"]),
                "paragraph_text": str(para["paragraph_text"]),
                "is_supporting": bool(para.get("is_supporting", False)),
            }
            paragraphs.append(entry)
            if entry["is_supporting"]:
                sp.append({"title": entry["title"], "paragraph_idx": entry["idx"]})
        out.append(
            {
                "query_id": f"musique:{row['id']}",
                "dataset": DATASET_NAME,
                "split": split,
                "question": str(row["question"]),
                "answer": str(row["answer"]),
                "answer_aliases": [str(a) for a in row.get("answer_aliases") or []],
                "support_level": "paragraph",
                "supporting_facts": sp,
                "type": None,
                "level": None,
                "paragraphs": paragraphs,
                "answerable": bool(row.get("answerable", True)),
            }
        )
    return out
