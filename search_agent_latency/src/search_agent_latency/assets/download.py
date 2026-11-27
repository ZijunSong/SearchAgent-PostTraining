"""资产下载/物化与离线校验（00 §4）。

- rank 0 单次执行到共享路径；32 进程不得并发下载同一套权重。
- 本地已有官方完整权重时以硬链接/复制物化到目标目录（记录方式），不重复 54GB 下载。
- verify --offline 逐文件校验尺寸+sha256 与锁一致，且非 Git LFS 指针。
"""
from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import Any

from ..config import project_root
from ..utils.hashing import sha256_file
from ..utils.io import read_json, write_json
from .manifest import is_lfs_pointer, load_assets_manifest


def disk_free_bytes(path: str | Path) -> int:
    p = Path(path)
    while not p.exists():
        p = p.parent
    return shutil.disk_usage(p).free


def materialize_model(entry: dict[str, Any], target_dir: str | Path | None = None,
                      allow_copy: bool = True) -> dict[str, Any]:
    """把模型物化到 target_dir（默认 artifacts/assets/models/<name>）。

    source=local_dir：硬链接优先（同一文件系统），失败再复制；source=hub：
    snapshot_download 到锁住的 revision。返回 {target_dir, method, files, total_bytes}。
    """
    target = Path(target_dir) if target_dir else (
        project_root() / "artifacts" / "assets" / "models" / entry["repo"].split("/")[-1])
    target.mkdir(parents=True, exist_ok=True)
    expected_total = int(entry.get("total_bytes") or 0)
    free = disk_free_bytes(target)
    if expected_total and free < expected_total:
        raise RuntimeError(
            f"insufficient disk for model: need ~{expected_total / 2**30:.1f}GiB, "
            f"free {free / 2**30:.1f}GiB at {target}")

    method = "copy"
    if entry.get("source") == "local_dir" and entry.get("local_dir"):
        src_dir = Path(entry["local_dir"])
        for f in entry.get("files", []):
            src = src_dir / f["name"]
            dst = target / f["name"]
            if dst.exists() and dst.stat().st_size == f["size"]:
                continue
            if not src.exists():
                raise FileNotFoundError(f"source file missing: {src}")
            if is_lfs_pointer(src):
                raise RuntimeError(f"source is LFS pointer: {src}")
            tmp = dst.with_name(dst.name + ".partial")
            if tmp.exists():
                tmp.unlink()
            try:
                os.link(src, tmp)
                method = "hardlink"
            except OSError:
                if not allow_copy:
                    raise
                shutil.copy2(src, tmp)
                method = "copy"
            os.replace(tmp, dst)
    else:
        from huggingface_hub import snapshot_download

        snapshot_download(
            repo_id=entry["repo"],
            revision=entry["revision"],
            local_dir=str(target),
            max_workers=4,   # rank0 单次下载
        )
        method = "hub_snapshot_download"
    return {"target_dir": str(target), "method": method,
            "files": len(entry.get("files", [])) or None, "total_bytes": expected_total}


def verify_model(entry: dict[str, Any], target_dir: str | Path | None = None,
                 offline: bool = True, fast: bool = False) -> dict[str, Any]:
    """逐文件校验：存在、尺寸一致、sha256 一致、非 LFS 指针。返回 PASS/FAIL 报告。

    fast=True：利用上次全量校验缓存（locks/.assets_verify_cache.json，按 size+mtime
    判定文件未变则免重哈希）；任何变更过的文件仍全量哈希。`sal assets verify` 默认
    全量；readiness 等高频路径用 fast（报告里如实标 hash_mode）。
    """
    if target_dir:
        root = Path(target_dir)
    elif entry.get("local_dir"):
        root = Path(entry["local_dir"])
    else:
        root = project_root() / "artifacts" / "assets" / "models" / entry["repo"].split("/")[-1]
    cache_path = project_root() / "locks" / ".assets_verify_cache.json"
    cache: dict[str, Any] = {}
    if fast and cache_path.exists():
        try:
            cache = read_json(cache_path)
        except Exception:  # noqa: BLE001
            cache = {}
    problems: list[str] = []
    checked = 0
    reused = 0
    new_cache: dict[str, Any] = {}
    for f in entry.get("files", []):
        p = root / f["name"]
        if not p.exists():
            problems.append(f"missing:{f['name']}")
            continue
        if is_lfs_pointer(p):
            problems.append(f"lfs_pointer:{f['name']}")
            continue
        st = p.stat()
        if st.st_size != f["size"]:
            problems.append(f"size_mismatch:{f['name']}({st.st_size}!={f['size']})")
            continue
        sig = {"size": st.st_size, "mtime_ns": st.st_mtime_ns}
        cached = cache.get(f["name"])
        if fast and cached and cached.get("size") == sig["size"] \
                and cached.get("mtime_ns") == sig["mtime_ns"] \
                and cached.get("sha256") == f["sha256"]:
            new_cache[f["name"]] = {**sig, "sha256": f["sha256"]}
            checked += 1
            reused += 1
            continue
        digest = sha256_file(p)
        if digest != f["sha256"]:
            problems.append(f"sha256_mismatch:{f['name']}")
            continue
        new_cache[f["name"]] = {**sig, "sha256": digest}
        checked += 1
    if not problems and checked == len(entry.get("files", [])) and entry.get("files"):
        write_json(cache_path, {"root": str(root), "files": new_cache,
                                "verified_at": __import__("datetime").datetime.now().isoformat()})
    expected = len(entry.get("files", []))
    status = "PASS" if not problems and checked == expected and expected > 0 else "FAIL"
    return {"status": status, "checked_files": checked, "expected_files": expected,
            "hash_mode": "fast_cached" if fast else "full",
            "reused_cached_hashes": reused,
            "problems": problems, "root": str(root), "offline": offline}


def download_all(manifest_path: str | Path | None = None,
                 model_target_dir: str | Path | None = None) -> dict[str, Any]:
    manifest = load_assets_manifest(manifest_path)
    results: dict[str, Any] = {"model": None, "datasets": []}
    model = manifest.get("model")
    if model:
        results["model"] = materialize_model(model, model_target_dir)
    for ds in manifest.get("datasets", []):
        if "error" in ds:
            results["datasets"].append({"repo": ds.get("repo"), "status": "FAIL",
                                        "problems": [ds["error"]]})
            continue
        results["datasets"].append({"repo": ds.get("repo"), "revision": ds.get("revision"),
                                    "status": "NOT_RUN",
                                    "note": "dataset download handled by `sal data download` (resumable)"})
    return results


def verify_all(manifest_path: str | Path | None = None,
               model_target_dir: str | Path | None = None,
               offline: bool = True, fast: bool = False) -> dict[str, Any]:
    manifest = load_assets_manifest(manifest_path)
    results: dict[str, Any] = {"model": None, "datasets": []}
    model = manifest.get("model")
    if model:
        results["model"] = verify_model(model, model_target_dir, offline=offline, fast=fast)
    results["status"] = results["model"]["status"] if results.get("model") else "NOT_RUN"
    return results
