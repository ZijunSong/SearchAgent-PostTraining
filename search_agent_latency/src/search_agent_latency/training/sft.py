"""SFT 训练入口（01 §6/§8.1）。

- `python -m search_agent_latency.training.sft --resolved-config <yaml>`（torchrun 启动）
  把解析后的配置交给上游 verl SFTTrainer，不再多次 Hydra 解析。
- assistant-only loss：sequence_mean_assistant_token_mean
  L = (1/B) Σ_i (Σ_t m_it CE_it) / max(1, Σ_t m_it)（长轨迹不因工具正文更长而权重更大）。
- 参数冻结 hook：按实际模块名前缀冻结视觉塔/视觉投影，打印并断言参数统计；关 MTP/推测解码。
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any

from ..utils.io import read_yaml


# ---------------------------------------------------------------------------
# assistant-only loss（纯 torch，可单测）
# ---------------------------------------------------------------------------

def sequence_mean_assistant_token_mean_loss(logits, labels, assistant_mask):
    """逐轨迹 assistant-token-mean，再对轨迹取平均。

    logits: (B, T, V)；labels: (B, T)；assistant_mask: (B, T) ∈ {0,1}。
    非 assistant 位置 mask=0 不计损失；空 mask 轨迹贡献 0。
    """
    import torch
    import torch.nn.functional as F

    if logits.dim() != 3:
        raise ValueError(f"logits must be (B,T,V), got {tuple(logits.shape)}")
    bsz, seqlen, _ = logits.shape
    if labels.shape != (bsz, seqlen) or assistant_mask.shape != (bsz, seqlen):
        raise ValueError("labels/assistant_mask shape mismatch")
    logprobs = F.log_softmax(logits.float(), dim=-1)
    target = labels.clamp(min=0)
    ce = -logprobs.gather(-1, target.unsqueeze(-1)).squeeze(-1)   # (B, T)
    mask = assistant_mask.float()
    per_seq = (ce * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
    # 空 mask 轨迹：per_seq=0 但不计入平均？契约：对轨迹取平均（含空轨迹为 0 权重等价于 0 贡献）
    return per_seq.mean()


class AssistantTokenMeanLoss:
    """可被 TrainingWorker.set_loss_fn 使用的 loss 封装。"""

    def __init__(self, ignore_index: int = -100):
        self.ignore_index = ignore_index

    def __call__(self, logits, labels, assistant_mask=None):
        if assistant_mask is None:
            assistant_mask = (labels != self.ignore_index).long()
        return sequence_mean_assistant_token_mean_loss(logits, labels, assistant_mask)


# ---------------------------------------------------------------------------
# 参数冻结（按实际模块名前缀；打印统计并断言）
# ---------------------------------------------------------------------------

def freeze_by_prefixes(model, prefixes: list[str]) -> dict[str, Any]:
    """冻结匹配前缀的参数；返回统计并断言冻结生效。"""
    import torch

    frozen, trainable = 0, 0
    frozen_params, trainable_params = 0, 0
    matched: list[str] = []
    for name, p in model.named_parameters():
        hit = any(name.startswith(pref) or f".{pref}" in name for pref in prefixes)
        p.requires_grad = not hit
        if hit:
            frozen += 1
            frozen_params += p.numel()
            matched.append(name)
        else:
            trainable += 1
            trainable_params += p.numel()
    if prefixes and not matched:
        raise AssertionError(
            f"freeze prefixes {prefixes} matched NO parameters; "
            "refuse to pretend freezing succeeded (check real module names)")
    stats = {
        "freeze_prefixes": prefixes,
        "frozen_tensors": frozen,
        "trainable_tensors": trainable,
        "frozen_params": frozen_params,
        "trainable_params": trainable_params,
        "matched_examples": matched[:10],
    }
    # 断言：冻结参数确实无梯度
    for name, p in model.named_parameters():
        if any(name.startswith(pref) or f".{pref}" in name for pref in prefixes):
            assert not p.requires_grad, f"freeze failed for {name}"
    return stats


def disable_mtp_and_speculative(config: Any) -> dict[str, Any]:
    """关闭 MTP 训练与推测解码（00 §4）。"""
    applied = {"mtp_disabled": False, "speculative_decoding": False}
    if isinstance(config, dict):
        config.setdefault("training", {})
        tr = config["training"]
        tr["freeze_mtp"] = True
        tr["speculative_decoding"] = False
        applied["mtp_disabled"] = True
        applied["speculative_decoding"] = True
        return applied
    # 对象属性路径（如 verl config）
    for attr in ("mtp", "use_mtp", "num_mtp_layers"):
        if hasattr(config, attr):
            try:
                setattr(config, attr, 0 if attr == "num_mtp_layers" else False)
                applied["mtp_disabled"] = True
            except Exception:  # noqa: BLE001
                pass
    return applied


# ---------------------------------------------------------------------------
# torchrun 入口
# ---------------------------------------------------------------------------

def _load_resolved(path: str | Path) -> dict:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"resolved config not found: {p}")
    return read_yaml(p)


def build_verl_sft_command(resolved: dict) -> list[str]:
    """生成委托上游 verl SFT 的 hydra 命令（dry-run 打印用）。"""
    from .verl_adapter import hydra_overrides

    overrides = hydra_overrides(resolved.get("sft", {}), "sft")
    return [sys.executable, "-m", "verl.trainer.sft_trainer", *overrides]


def sal_sft_loss(config, model_output, data, dp_group=None):
    """替换上游 batch token-mean 的 sft_loss：sequence_mean_assistant_token_mean（01 §6）。

    L = (1/B) Σ_i (Σ_t m_it CE_it) / max(1, Σ_t m_it)。
    输入沿用上游接口（nested 或 padded 两种 data 形态）；返回 (loss, metrics)。
    归一化：本地逐轨迹 mean 再平均，与全局 batch 归一化一致（等分片时 = 全局均值），
    故不乘上游的 dp_size 修正（上游是 token-mean 的补偿项）。
    """
    import torch

    log_prob = model_output["log_probs"]
    pad_mode = data.get("pad_mode") if hasattr(data, "get") else None
    try:
        from verl.utils.dataset.dataset_utils import DatasetPadMode
        from verl.utils import tensordict_utils as tu
        pad_mode = tu.get_non_tensor_data(data=data, key="pad_mode", default=DatasetPadMode.NO_PADDING)
        is_no_pad = pad_mode == DatasetPadMode.NO_PADDING
    except Exception:  # noqa: BLE001  —— 无 verl 时按 nested 判断
        is_no_pad = hasattr(log_prob, "values")

    per_sample = []
    loss_mask = None
    try:
        loss_mask = data["loss_mask"]
    except Exception:  # noqa: BLE001
        loss_mask = None
    if is_no_pad and loss_mask is not None and hasattr(loss_mask, "values"):
        # NO_PADDING：log_prob/loss_mask 为 jagged nested tensor（verl
        # transformer_impl 用 nested_tensor_from_jagged 组装），unbind() 产物即
        # per-sample 1-D strided tensor，直接用——不能调 .values()（仅 sparse
        # layout 有意义，strided 直接 raise，r9 首个 train_batch 实证）。
        for lp_i, lm_i in zip(log_prob.unbind(), loss_mask.unbind()):
            lmv = torch.roll(lm_i, shifts=-1, dims=0)   # 对齐 log_prob 左移一位
            n = float(lmv.sum())
            if n > 0:
                per_sample.append(-(lp_i * lmv).sum() / n)
    else:
        response_mask = data["response_mask"].to(torch.bool)
        for i in range(log_prob.shape[0]):
            m = response_mask[i]
            n = float(m.sum())
            if n > 0:
                per_sample.append(-(log_prob[i][m]).mean())
    if not per_sample:
        return torch.zeros((), device="cpu"), {"n_trained_seqs": 0}
    loss = torch.stack(per_sample).mean()
    return loss, {"n_trained_seqs": len(per_sample)}


def freeze_visual_if_present(model) -> dict:
    """冻结视觉塔/视觉投影（00 §4）：视觉参数存在时必须命中并冻结；不存在（纯文本路径）如实记录。"""
    names = [n for n, _ in model.named_parameters()]
    has_visual = any(("visual" in n) or ("vision" in n) for n in names)
    if not has_visual:
        return {"visual_params_present": False, "note": "纯文本加载路径无视觉参数，冻结要求平凡满足"}
    stats = freeze_by_prefixes(model, ["visual", "vision", "model.visual", "model.visual_proj"])
    return {"visual_params_present": True, **stats}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="search_agent_latency.training.sft")
    parser.add_argument("--resolved-config", required=True)
    parser.add_argument("--dry-run", action="store_true",
                        help="打印将执行的 verl 命令（无 verl 环境时唯一合法退出 0 路径）")
    args = parser.parse_args(argv)

    resolved = _load_resolved(args.resolved_config)
    cmd = build_verl_sft_command(resolved)

    # 冻结与开关（不猜 freeze_vision：用真实模块名前缀）
    freeze_prefixes = resolved.get("coverage", {}).get("training.freeze_modules_prefixes", "")
    applied = disable_mtp_and_speculative(resolved)

    try:
        import verl  # noqa: F401
        from verl.trainer.sft_trainer import main as verl_main  # type: ignore
    except Exception as e:  # noqa: BLE001
        if args.dry_run:
            print("[sft][dry-run] verl unavailable; command would be:")
            print(" ".join(cmd))
            print(f"[sft][dry-run] freeze hook prefixes: {freeze_prefixes}")
            print(f"[sft][dry-run] applied: {applied}")
            return 0
        print(f"[sft][FAIL] verl not importable: {e.__class__.__name__}: {e}. "
              "安装训练环境（scripts/bootstrap.sh）后重试；--dry-run 仅供静态检查", file=sys.stderr)
        return 2

    rank = int(os.environ.get("RANK", "0"))
    if rank == 0:
        print(f"[sft] resolved config: {args.resolved_config}")
        print(f"[sft] freeze hook prefixes: {freeze_prefixes}; applied: {applied}")
        print(f"[sft] hydra overrides ({len(cmd) - 2}): {cmd[2:][:8]} ...", flush=True)

    # 1) loss 替换：上游 sft_loss 是 batch token-mean，按 01 §6 换成 seq-mean-token-mean。
    #    SFTTrainer._build_engine 在运行时 from verl.workers.utils.losses import sft_loss，
    #    因此打补丁该模块符号即可被 set_loss_fn 拾取。
    import verl.workers.utils.losses as _verl_losses

    _verl_losses.sft_loss = sal_sft_loss

    # 2) 视觉塔冻结钩子（模型经 transformers from_pretrained 加载后立即冻结）。
    try:
        import transformers as _tf

        for _cls_name in ("AutoModelForCausalLM", "AutoModel", "AutoModelForImageTextToText"):
            _cls = getattr(_tf, _cls_name, None)
            if _cls is None:
                continue
            _orig = _cls.from_pretrained

            def _make(orig, cls_name):
                def _wrapped(*a, **kw):
                    model = orig(*a, **kw)
                    try:
                        info = freeze_visual_if_present(model)
                        if int(os.environ.get("RANK", "0")) == 0:
                            print(f"[sft] FREEZE_HOOK {cls_name}: {info}", flush=True)
                    except Exception as e:  # noqa: BLE001
                        print(f"[sft][WARN] freeze hook failed: {e!r}", flush=True)
                    return model
                return _wrapped

            _cls.from_pretrained = _make(_orig, _cls_name)
    except Exception as e:  # noqa: BLE001
        print(f"[sft][WARN] freeze hook install failed: {e!r}", flush=True)

    # 3) argv 交给 hydra：只传 resolved 映射出的 key=value 覆盖。
    #    （r5 教训：hydra main 会二次解析 sys.argv，--resolved-config 会被判非法参数。
    #     2026-11-02 教训：cmd 是 `python -m verl.trainer.sft_trainer <overrides...>`，
    #     cmd[2:] 会把模块名当 override 传入 -> "missing EQUAL" 全 rank 挂；与 rl.py
    #     同口径直接取 hydra_overrides。）
    from .verl_adapter import hydra_overrides

    overrides = hydra_overrides(resolved.get("sft", {}), "sft")
    sys.argv = [sys.argv[0], *overrides]
    import time as _time

    _t0 = _time.monotonic()
    try:
        rc = int(verl_main() or 0)
    finally:
        # 表 9 成本记录（方案 §5）：实际 wall/GPU 数入账；updates 等由 trainer 日志核对后补
        try:
            from .budget_log import write_training_budget

            world = int(os.environ.get("WORLD_SIZE", "0") or 0)
            peak = None
            try:
                import torch

                if torch.cuda.is_available():
                    peak = round(max(torch.cuda.max_memory_allocated(i)
                                     for i in range(torch.cuda.device_count())) / 2**30, 2)
            except Exception:  # noqa: BLE001
                pass
            exp_name = str(resolved.get("trainer", {}).get("experiment_name", "A_seed1"))
            write_training_budget(
                exp_name.split("_")[0],
                sft_actual_updates=None,
                wall_s=round(_time.monotonic() - _t0, 2),
                gpu_count=world or None,
                peak_mem_gib=peak,
                extra={"entry": "training.sft", "stage": "sft",
                       "experiment_name": exp_name, "dry_run": bool(args.dry_run)},
            )
        except Exception as e:  # noqa: BLE001
            print(f"[sft][WARN] budget_log failed: {e!r}", flush=True)
    return rc


def launch_sft(args: argparse.Namespace) -> int:
    """`sal train sft`：按集群 profile 启动 4×8 SFT（01 §8.1）。"""
    from .. import cluster_ops

    cluster_cfg = cluster_ops.load_cluster_config(args.cluster) if hasattr(cluster_ops, "load_cluster_config") \
        else __import__("search_agent_latency.config", fromlist=["load_cluster_config"]).load_cluster_config(args.cluster)
    launcher = cluster_cfg.get("launcher", "ssh")
    root = Path(__import__("search_agent_latency.config", fromlist=["project_root"]).project_root())
    script = root / "scripts" / "cluster" / "launch_sft_node.sh"
    env = dict(os.environ)
    env["SAL_RESOLVED_CONFIG"] = str(Path(args.resolved_config).resolve())
    if launcher == "slurm":
        import subprocess

        cmd = ["bash", str(root / "scripts" / "cluster" / "submit.sh"),
               "--experiment", args.experiment, "--stage", "sft", "--seed", str(args.seed),
               "--cluster", str(args.cluster)]
        print("[sal train sft] submitting via slurm:", " ".join(cmd))
        return subprocess.call(cmd, env=env)
    hosts = cluster_cfg.get("hosts") or []
    if len(hosts) < 4:
        print(f"[sal train sft][FAIL] 需要 4 节点真实主机（当前 launcher={launcher}, hosts={hosts}）；"
              "请先 sal cluster configure --auto --profile slurm_4x8", file=sys.stderr)
        return 2
    import subprocess

    procs = []
    for rank, host in enumerate(hosts[:4]):
        node_env = dict(env)
        node_env.update({
            "SAL_NODE_RANK": str(rank),
            "SAL_MASTER_ADDR": hosts[0],
            "SAL_MASTER_PORT": "29500",
        })
        cmd = ["ssh", host, f"bash {script}"]
        print(f"[sal train sft] node{rank} -> {host}")
        procs.append((rank, host, subprocess.Popen(cmd, env=node_env)))
    rc = 0
    for rank, host, p in procs:
        p.wait()
        if p.returncode != 0:
            print(f"[sal train sft][FAIL] node{rank}({host}) rc={p.returncode}", file=sys.stderr)
            rc = p.returncode or 1
    return rc


def smoke_sft(experiment: str, cluster: str) -> dict[str, Any]:
    """四节点 SFT smoke：2 optimizer updates（01 §10.5）。无集群 -> NOT_RUN。"""
    from .. import cluster_ops

    pre = cluster_ops.preflight(cluster)
    if pre.get("nodes", {}).get("status") != "PASS":
        return {"check": "sft_smoke", "status": "NOT_RUN",
                "reason": "no real 4x8 cluster (see cluster preflight)"}
    return {"check": "sft_smoke", "status": "NOT_RUN",
            "reason": "run scripts/train.sh with smoke overrides (2 updates) on the cluster; "
                      "not executed automatically here"}


if __name__ == "__main__":
    raise SystemExit(main())
