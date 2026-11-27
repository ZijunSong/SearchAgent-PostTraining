"""资产 resolve 与锁文件（00 §4）。

第一次 resolve 用 HfApi.model_info(...).sha 固定完整 revision；下载/校验记录每个文件尺寸与哈希。
数据仓库同样通过 API 固定 revision；以后下载只读锁，不自动跟随 main。
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from ..config import project_root
from ..utils.hashing import sha256_file
from ..utils.io import write_json, read_json

LFS_POINTER_PREFIX = "version https://git-lfs"
LFS_POINTER_MAX_BYTES = 1024


def is_lfs_pointer(path: Path) -> bool:
    try:
        if path.stat().st_size > LFS_POINTER_MAX_BYTES:
            return False
        head = path.read_text(encoding="utf-8", errors="ignore")[:200]
        return head.startswith(LFS_POINTER_PREFIX)
    except OSError:
        return False


def hub_model_revision(repo: str, token: str | None = None) -> str:
    """固定完整 revision（HfApi.model_info().sha）。不可达时明确失败，不猜。"""
    from huggingface_hub import HfApi

    api = HfApi(token=token)
    info = api.model_info(repo)
    sha = getattr(info, "sha", None)
    if not sha:
        raise RuntimeError(f"HfApi.model_info({repo!r}) returned no sha; cannot pin revision")
    return sha


def hub_dataset_revision(repo: str, token: str | None = None) -> str:
    from huggingface_hub import HfApi

    api = HfApi(token=token)
    info = api.dataset_info(repo)
    sha = getattr(info, "sha", None)
    if not sha:
        raise RuntimeError(f"HfApi.dataset_info({repo!r}) returned no sha; cannot pin revision")
    return sha


def scan_local_model_dir(model_dir: str | Path, required_files: list[str] | None = None) -> dict[str, Any]:
    """扫描本地权重目录：真实分片、尺寸、sha256、非 LFS 指针检查。"""
    model_dir = Path(model_dir)
    if not model_dir.is_dir():
        raise FileNotFoundError(f"model dir not found: {model_dir}")
    files: list[dict[str, Any]] = []
    total = 0
    for p in sorted(model_dir.iterdir()):
        if not p.is_file():
            continue
        if is_lfs_pointer(p):
            raise RuntimeError(f"Git LFS pointer (not real weights): {p}")
        size = p.stat().st_size
        total += size
        files.append({"name": p.name, "size": size, "sha256": sha256_file(p)})
    names = {f["name"] for f in files}
    # safetensors 分片完整性：index 引用的每个分片必须存在
    index_path = model_dir / "model.safetensors.index.json"
    missing: list[str] = []
    if index_path.exists():
        idx = json.loads(index_path.read_text())
        for shard in sorted(set(idx.get("weight_map", {}).values())):
            if shard not in names:
                missing.append(shard)
    if missing:
        raise RuntimeError(f"missing safetensors shards in {model_dir}: {missing}")
    for req in required_files or []:
        if req not in names:
            raise RuntimeError(f"required file missing in {model_dir}: {req}")
    return {"files": files, "total_bytes": total, "missing_shards": missing}


def resolve_model_asset(
    repo: str,
    local_dir: str | Path | None,
    tokenizer_files: list[str] | None = None,
) -> dict[str, Any]:
    """生成模型资产条目：hub revision 固定 + 本地文件清单哈希。"""
    revision = hub_model_revision(repo)
    entry: dict[str, Any] = {
        "kind": "model",
        "repo": repo,
        "revision": revision,
        "dtype": "bfloat16",
    }
    if local_dir and Path(local_dir).is_dir():
        scan = scan_local_model_dir(local_dir, required_files=tokenizer_files)
        entry.update({
            "source": "local_dir",
            "local_dir": str(Path(local_dir).resolve()),
            "files": scan["files"],
            "total_bytes": scan["total_bytes"],
        })
    else:
        entry.update({"source": "hub", "local_dir": None, "files": [], "total_bytes": 0})
    return entry


def resolve_dataset_asset(repo: str, kind: str = "dataset") -> dict[str, Any]:
    revision = hub_dataset_revision(repo)
    return {"kind": kind, "repo": repo, "revision": revision}


def build_assets_manifest(cfg: dict, model_repo: str | None = None) -> dict[str, Any]:
    """按 common.yaml 的 assets 段构建 locks/assets.json 内容。"""
    assets = cfg["assets"]
    model_repo = model_repo or assets["model_repo"]
    manifest: dict[str, Any] = {
        "generated_by": "sal assets resolve",
        "model": resolve_model_asset(
            model_repo,
            assets.get("model_local_dir"),
            tokenizer_files=assets.get("tokenizer_files"),
        ),
        "datasets": [],
    }
    ds = assets.get("datasets", {})
    if ds.get("hotpot_repo"):
        manifest["datasets"].append(resolve_dataset_asset(ds["hotpot_repo"], kind="hotpotqa"))
    if ds.get("musique_mirror_repo"):
        try:
            manifest["datasets"].append(resolve_dataset_asset(ds["musique_mirror_repo"], kind="musique_mirror"))
        except Exception as e:  # noqa: BLE001  —— 记录失败原因，不静默
            manifest["datasets"].append({
                "kind": "musique_mirror", "repo": ds.get("musique_mirror_repo"),
                "error": f"{e.__class__.__name__}: {e}",
            })
    return manifest


def write_assets_manifest(manifest: dict[str, Any], path: str | Path | None = None) -> Path:
    path = Path(path) if path else project_root() / "locks" / "assets.json"
    write_json(path, manifest)
    return path


def load_assets_manifest(path: str | Path | None = None) -> dict[str, Any]:
    path = Path(path) if path else project_root() / "locks" / "assets.json"
    return read_json(path)
