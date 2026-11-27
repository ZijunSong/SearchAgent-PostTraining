"""abcd16_v1 逻辑配置 → 锁定 verl 配置适配器（指南 §14）。

- 输入：项目级 abcd16_v1 YAML（指南 §13.3 schema + 实验覆盖层）。
- 输出：verl 原生键值映射（仅显式映射的键，未知键报错——指南 §14
  "拒绝未知/未生效参数"）。
- 关键映射（指南 §14 表格）已在 MAPPING 中逐一核对；ambiguous 项
  （ppo_mini_batch_size 是否乘 n）由运行时断言检查（assert_batch_semantics）。

用法：
  cfg = load_abcd16_yaml("configs/abcd16/base_B.yaml")
  verl_overrides = to_verl_overrides(cfg)   # 喂给 verl 的 key=value 列表
  assert_batch_semantics(resolved_runtime)  # 运行时批量断言
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

# 逻辑字段 → verl 入口（指南 §14 表格；ambiguous 处标注 ASSERT）
MAPPING: dict[str, dict[str, Any]] = {
    "rl.prompts_per_outer_step": {
        "verl": "data.train_batch_size",
        "note": "实际 loader 产出 16 个不同 prompt",
    },
    "rl.group_n": {
        "verl": "actor_rollout_ref.rollout.n",
        "note": "group 按同 question+policy_version 归组",
    },
    "rl.advantage_estimator": {
        "verl": "algorithm.adv_estimator",
        "note": "不得误建 critic",
    },
    "rl.desired_global_episode_mini_batch": {
        "verl": "actor_rollout_ref.actor.ppo_mini_batch_size",
        "note": "ASSERT: 部分 fork 乘 n——读运行时 mini size 决定 16/64（指南 §14.1）",
    },
    "rl.ppo_epochs": {
        "verl": "actor_rollout_ref.actor.ppo_epochs",
        "note": "optimizer.step 计数 = outer step 数（预期 1/step）",
    },
    "rl.actor_token_budget_initial": {
        "verl": "actor_rollout_ref.actor.ppo_max_token_len_per_gpu",
        "note": "单位每 GPU 还是每并行 group",
    },
    "rl.old_logprob_token_budget_initial": {
        "verl": "actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu",
        "note": "old 前向不得沿用 actor micro 限制",
    },
    "rl.ref_logprob_token_budget_initial": {
        "verl": "actor_rollout_ref.ref.log_prob_max_token_len_per_gpu",
        "note": "需同时启用对应动态 batch",
    },
    "rl.learning_rate": {
        "verl": "actor_rollout_ref.actor.optim.lr",
        "note": "warmup 单位为 optimizer update",
    },
    "rl.clip_ratio": {
        "verl": "actor_rollout_ref.actor.clip_ratio",
    },
    "rl.grad_clip": {
        "verl": "actor_rollout_ref.actor.optim.clip_grad",
    },
    "rl.warmup_optimizer_updates": {
        "verl": "actor_rollout_ref.actor.optim.lr_warmup_steps",
        "note": "单位 optimizer update（指南 §14.2：与 stop 步数分开保存）",
    },
    "rl.schedule_after_warmup": {
        "verl": "actor_rollout_ref.actor.optim.lr_scheduler_type",
        "note": "constant=新建协议；沿用旧 cosine 时停止步用原 schedule 前缀",
    },
    "rl.actor_micro_batch_initial": {
        "verl": "actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu",
        "note": "动态 batch 打开后以 token 预算为准",
    },
    "rl.dynamic_token_batching": {
        "verl": "actor_rollout_ref.actor.use_dynamic_bsz",
    },
    "rl.gradient_checkpointing": {
        "verl": "actor_rollout_ref.actor.gradient_checkpointing",
    },
    "rl.kl_loss_coefficient": {
        "verl": "actor_rollout_ref.actor.kl_loss_coef",
    },
    "rl.use_kl_loss": {
        "verl": "actor_rollout_ref.actor.use_kl_loss",
    },
    "rl.use_kl_in_reward": {
        "verl": "algorithm.use_kl_in_reward",
        "note": "防与 KL loss 双算",
    },
    "rl.entropy_coefficient": {
        "verl": "actor_rollout_ref.actor.entropy_coeff",
    },

    "rollout.temperature": {
        "verl": "actor_rollout_ref.rollout.temperature",
    },
    "rollout.top_p": {
        "verl": "actor_rollout_ref.rollout.top_p",
    },
    "rollout.top_k": {
        "verl": "actor_rollout_ref.rollout.top_k",
    },
    "rollout.enable_thinking": {
        "verl": "actor_rollout_ref.rollout.multi_turn.enable",
        "note": "no-thinking 经 chat_template_kwargs 与 adapter 双确认",
    },
    "rollout.gpu_memory_utilization": {
        "verl": "actor_rollout_ref.rollout.gpu_memory_utilization",
        "note": "同卡训练起点 0.50，按全相位峰值试 0.55/0.60",
    },
    "rollout.max_num_seqs_per_replica": {
        "verl": "actor_rollout_ref.rollout.max_num_seqs",
        "note": "16 起点与 64 episode/工具等待共同校准",
    },
    "rollout.max_num_batched_tokens": {
        "verl": "actor_rollout_ref.rollout.max_num_batched_tokens",
        "note": "单调度步 token 批量，非 model context",
    },
    "runtime.episode_deadline_s": {
        "verl": "actor_rollout_ref.rollout.multi_turn.timeout",
        "note": "契约值 180s；由 runtime 层消费",
    },
    "rollout.tensor_parallel_size": {
        "verl": "actor_rollout_ref.rollout.tensor_model_parallel_size",
        "note": "每副本 TP 卡数；TP4×4 副本用满 16 卡",
    },
    "rl.stop_outer_steps": {
        "verl": "trainer.total_training_steps",
        "note": "epoch 上限不提前结束；LR 不因 stop 改写（指南 §14.2）",
    },
    "checkpoint.every_outer_steps": {
        "verl": "trainer.save_freq",
        "note": "已实证需显式映射；不能停留在平台 env",
    },
}


def _deep_merge(base: dict, overlay: dict) -> dict:
    """指南 §13.3：adapter 需深度合并覆盖层，禁止浅覆盖丢失 max_total_tool_calls 等。"""
    out = dict(base)
    for k, v in overlay.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


_BASE = Path(__file__).resolve().parents[3] / "configs" / "abcd16" / "base_B.yaml"


def load_abcd16_yaml(path: str | Path) -> dict[str, Any]:
    cfg = yaml.safe_load(Path(path).read_text())
    if cfg.get("schema_version") != "abcd16_v1":
        raise ValueError(f"schema_version must be abcd16_v1, got {cfg.get('schema_version')}")
    exp = cfg.get("experiment")
    if exp not in ("A", "B", "C", "D", "A_exec2"):
        raise ValueError(f"unknown experiment: {exp}")
    # 覆盖层（C/D.yaml）深度合并到基础配置 base_B.yaml（指南 §13.3：禁止浅覆盖
    # 丢失 max_total_tool_calls 等字段）；A.yaml 仅 contract 覆盖（跳过 merge，
    # per-turn=1 语义在 resolve_contract 中固定）。
    if "sft" not in cfg and exp != "A":
        base = yaml.safe_load(_BASE.read_text())
        cfg = _deep_merge(base, cfg)
    contract = cfg.get("contract") or {}
    calls = int(contract.get("max_calls_per_turn", 0))
    if exp == "A" and calls not in (0, 1):
        raise ValueError("A 必须 per-turn=1（指南 §3.1：不覆写原始 A）")
    if exp == "A":
        calls = calls or 1
    if exp in ("B", "C", "D") and calls != 2:
        raise ValueError(f"{exp} 必须 per-turn=2")
    if "sft" in cfg and cfg.get("sft", {}).get("no_padding") is not True:
        raise ValueError("sft.no_padding 必须为 true（NO_PADDING 路径已跑通并修复 jagged）")
    return cfg


def to_verl_overrides(cfg: dict[str, Any]) -> list[str]:
    """把 abcd16_v1 逻辑配置编译为 verl 覆盖列表；未映射键报错（指南 §14）。"""
    flat: dict[str, Any] = {}

    def walk(d: dict, pfx: str = "") -> None:
        for k, v in d.items():
            key = f"{pfx}{k}"
            if isinstance(v, dict):
                walk(v, key + ".")
            else:
                flat[key] = v

    walk(cfg)
    out: list[str] = []
    unknown: list[str] = []
    for key, val in flat.items():
        mapped = MAPPING.get(key)
        if mapped is None:
            # 非训练键（data/precision/contract/length/monitor/rollout 服务参数等）
            # 属于 entry/契约层消费，不属于 verl 映射面。
            if key.startswith(("schema_version", "experiment", "seed", "resources",
                               "precision", "data.", "contract.", "length.",
                               "sft.", "optimizer.", "monitor.", "compression.",
                               "runtime.", "checkpoint.hf_export",
                               "checkpoint.save_final", "checkpoint.save_full_training_state",
                               "rl.add_latency_reward", "rl.reference_policy",
                               "rl.reward_config_mode", "rl.desired_optimizer_updates_per_outer_step",
                               "rollout.backend", "rollout.require_prefix_cache_compatibility_check")):
                continue
            unknown.append(key)
            continue
        out.append(f"{mapped['verl']}={_fmt(val)}")
    if unknown:
        raise ValueError("unmapped abcd16_v1 keys（指南 §14：拒绝未知/未生效参数）: "
                         + ", ".join(sorted(unknown)))
    # 显式断言类附加键（指南 §14 表格"必须核对"列；只补 MAPPING 未覆盖的）
    out.append("actor_rollout_ref.model.use_remove_padding=true")
    out.append("actor_rollout_ref.actor.optim.weight_decay=0.0")
    out.append("trainer.logger=[console]")
    # 重训语义：disable auto-resume——旧 default_local_dir 里的 ckpt 是 2 节点
    # 16-rank 且来自违约数据训练，恢复反而错误（r11-retrain 实证 FileNotFoundError
    # model_world_size_8_rank_4：auto 找到旧 ckpt 后按 world=8 加载 rank 越界）。
    out.append("trainer.resume_mode=disable")
    return out


def assert_batch_semantics(runtime: dict[str, Any], *,
                           prompts_per_step: int = 16, group_n: int = 4) -> None:
    """运行时批量断言（指南 §14.1）：16 prompts × 4 rollouts = 64 episodes；
    optimizer updates/outer step = 1（无显式跳过）。

    runtime 需含：mini_batch_size（运行时读到的实际值）、n（rollout.n）、
    episodes_per_step、optimizer_step_delta。
    """
    mini = int(runtime.get("mini_batch_size", 0))
    n = int(runtime.get("n", 0))
    eps = int(runtime.get("episodes_per_step", 0))
    delta = int(runtime.get("optimizer_step_delta", -1))
    expected_mini_variants = (prompts_per_step, prompts_per_step * group_n)
    if mini not in expected_mini_variants:
        raise AssertionError(
            f"ppo_mini_batch_size={mini} 不在预期集合 {expected_mini_variants}"
            f"（fork 是否乘 n——指南 §14.1）")
    if eps != prompts_per_step * group_n:
        raise AssertionError(f"episodes/step={eps} ≠ {prompts_per_step}*{group_n}")
    if delta != 1:
        raise AssertionError(f"optimizer_step_delta={delta} ≠ 1（指南 §14.1 强制断言）")


def _fmt(v: Any) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    return str(v)
