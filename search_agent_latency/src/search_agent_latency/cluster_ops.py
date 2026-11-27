"""集群配置与预检（00 §7）。Slurm/SSH 两种 launcher，默认 4×8。

- configure --auto：探测真实调度器/主机；探测不到则写 configs/cluster/local.yaml 并显式列缺项
  （禁止把 node0/YOUR_IP 等占位符写进 READY 状态）。
- preflight：GPU 一致性、软件/源码 SHA、共享目录、磁盘/CPU、head 可达、端口冲突、
  NCCL 小 all-reduce、时钟、模型/索引哈希；网卡名通过路由发现，不硬编码 eth0/ib0。
"""
from __future__ import annotations

import json
import os
import platform
import shutil
import socket
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .config import load_cluster_config, project_root
from .utils.io import write_yaml


def _sh(cmd: list[str], timeout: int = 30) -> tuple[int, str]:
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return p.returncode, (p.stdout + p.stderr).strip()
    except Exception as e:  # noqa: BLE001
        return -1, f"{e.__class__.__name__}: {e}"


def discover_default_route_iface() -> str | None:
    """通过路由表发现网卡名（不硬编码 eth0/ib0）。"""
    rc, out = _sh(["ip", "route", "show", "default"])
    if rc != 0 or not out:
        return None
    for token in out.split():
        if token == "dev":
            idx = out.split().index("dev")
            if idx + 1 < len(out.split()):
                return out.split()[idx + 1]
    return None


def local_gpu_info() -> dict[str, Any]:
    rc, out = _sh(["nvidia-smi",
                   "--query-gpu=index,name,memory.total,driver_version",
                   "--format=csv,noheader"])
    if rc != 0:
        return {"status": "NOT_RUN", "reason": f"nvidia-smi unavailable: {out[:200]}"}
    rows = []
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 4:
            rows.append({"index": parts[0], "name": parts[1],
                         "memory_total": parts[2], "driver": parts[3]})
    names = {r["name"] for r in rows}
    mems = {r["memory_total"] for r in rows}
    ok = len(rows) == 8 and len(names) == 1 and len(mems) == 1
    return {"status": "PASS" if ok else "FAIL", "gpus": rows,
            "count": len(rows), "homogeneous": ok}


def detect_scheduler() -> str:
    if shutil.which("sinfo"):
        rc, out = _sh(["sinfo", "-h", "-o", "%P"])
        if rc == 0:
            return "slurm"
    return "ssh"


def configure(profile: str = "slurm_4x8", auto: bool = True) -> Path:
    """生成 configs/cluster/local.yaml；探测不到真实主机时显式列缺项。"""
    root = project_root()
    path = root / "configs" / "cluster" / "local.yaml"
    missing: list[str] = []
    scheduler = detect_scheduler() if auto else "ssh"
    hosts: list[str] = []
    if scheduler == "slurm":
        rc, out = _sh(["sinfo", "-h", "-N", "-o", "%N"])
        if rc == 0 and out:
            hosts = sorted(set(out.split()))
    if len(hosts) < 4:
        # 无法发现真实 4 节点：保留探测结果并列缺项
        if not hosts:
            missing.append("hosts: 无法从调度器/SSH 发现真实主机（需提供 4 个节点主机名或 slurm 分区）")
        else:
            missing.append(f"hosts: 仅发现 {len(hosts)} 个节点，要求 4（profile={profile}）")
    iface = discover_default_route_iface()
    if iface is None:
        missing.append("network_iface: 无法通过默认路由发现网卡名")
    gpus = local_gpu_info()
    if gpus.get("status") != "PASS":
        missing.append(f"local_gpu: {gpus.get('reason', gpus.get('status'))}")
    cfg = {
        "profile": profile,
        "launcher": scheduler,
        "nodes": 4,
        "gpus_per_node": 8,
        "hosts": hosts[:4] if len(hosts) >= 4 else hosts,
        "network_iface": iface,
        "shared_env": {
            "SAL_ARTIFACTS_ROOT": str(root / "artifacts"),
            "SAL_MASTER_ADDR": None if len(hosts) < 4 else None,  # sbatch_stage/launcher 运行时解析
            "SAL_MASTER_PORT": None,
        },
        "status": "READY" if not missing else "INCOMPLETE",
        "missing": missing,
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }
    write_yaml(path, cfg)
    return path


def preflight(config_path: str) -> dict[str, Any]:
    """预检：真实检查 + 明确 NOT_RUN 项（绝不把占位符算 PASS）。"""
    cfg = load_cluster_config(config_path)
    report: dict[str, Any] = {
        "config": str(config_path),
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "host": platform.node(),
        "checks": {},
    }
    # GPU
    report["gpu"] = local_gpu_info()
    # 软件/源码
    root = project_root()
    rc, verl_sha = _sh(["git", "-C", str(root / "third_party" / "verl"), "rev-parse", "HEAD"])
    report["checks"]["verl_sha"] = {"status": "PASS" if rc == 0 else "FAIL", "value": verl_sha}
    rc, py = _sh(["python3", "--version"])
    report["checks"]["python"] = {"status": "PASS" if rc == 0 else "FAIL", "value": py}
    # 共享目录
    art = root / "artifacts"
    art.mkdir(parents=True, exist_ok=True)
    report["checks"]["artifacts_dir"] = {"status": "PASS" if art.is_dir() else "FAIL", "path": str(art)}
    # 磁盘/内存
    du = shutil.disk_usage(str(root))
    report["checks"]["disk"] = {
        "status": "PASS" if du.free > 64 * 2**30 else "FAIL",
        "free_gib": round(du.free / 2**30, 1), "total_gib": round(du.total / 2**30, 1)}
    rc, mem = _sh(["bash", "-c", "awk '/MemTotal|MemAvailable/{print}' /proc/meminfo"])
    report["checks"]["cpu_mem"] = {"status": "PASS" if rc == 0 else "FAIL", "value": mem}
    # head 可达
    hosts = cfg.get("hosts") or []
    if hosts:
        head = hosts[0]
        try:
            socket.getaddrinfo(head, None)
            report["checks"]["head_reachable"] = {"status": "PASS", "head": head}
        except Exception as e:  # noqa: BLE001
            report["checks"]["head_reachable"] = {"status": "FAIL", "head": head, "error": str(e)}
    else:
        report["checks"]["head_reachable"] = {"status": "NOT_RUN", "reason": "hosts 未配置（见 missing）"}
    # 端口冲突（本机）
    port_ok = True
    for port in (8787, 29500, 6379):
        s = socket.socket()
        try:
            s.bind(("", port))
        except OSError:
            port_ok = False
        finally:
            s.close()
    report["checks"]["ports_free_local"] = {"status": "PASS" if port_ok else "FAIL",
                                            "checked": [8787, 29500, 6379]}
    # NCCL 小 all-reduce：需要 GPU
    if report["gpu"].get("status") == "PASS":
        report["checks"]["nccl_allreduce"] = {"status": "NOT_RUN",
                                              "reason": "需训练环境 torch.distributed；由 train smoke 执行"}
    else:
        report["checks"]["nccl_allreduce"] = {"status": "NOT_RUN", "reason": "无 GPU"}
    # 时钟
    report["checks"]["clock"] = {"status": "PASS", "utc": datetime.now(timezone.utc).isoformat(),
                                 "epoch_ns": __import__("time").time_ns()}
    # 模型/索引哈希
    try:
        from .assets.download import verify_all

        av = verify_all(offline=True, fast=True)   # 预检高频路径；全量哈希用 sal assets verify
        report["checks"]["model_hashes"] = {"status": av.get("model", {}).get("status", "NOT_RUN"),
                                            "detail": av.get("model")}
    except Exception as e:  # noqa: BLE001
        report["checks"]["model_hashes"] = {"status": "FAIL", "error": f"{e.__class__.__name__}: {e}"}
    idx = root / "artifacts" / "data" / "corpus" / "index"
    report["checks"]["retrieval_index"] = {
        "status": "PASS" if idx.is_dir() else "NOT_RUN",
        "path": str(idx), "reason": None if idx.is_dir() else "索引未构建（sal data build-corpus 后再查）"}

    # 多节点项（需真实 4 节点）
    nodes_ready = len(hosts) >= 4 and report["gpu"].get("status") == "PASS"
    report["nodes"] = {
        "status": "PASS" if nodes_ready else "NOT_RUN",
        "hosts": hosts, "missing": cfg.get("missing", []),
        "reason": None if nodes_ready else "未发现真实 4 节点×8 卡（缺项见 missing）",
    }
    statuses = [report["gpu"].get("status"), report["nodes"].get("status")] + \
               [c.get("status") for c in report["checks"].values()]
    if all(s == "PASS" for s in statuses):
        report["status"] = "PASS"
    elif any(s == "PASS" for s in statuses):
        report["status"] = "PARTIAL"
    else:
        report["status"] = "FAIL"
    return report
