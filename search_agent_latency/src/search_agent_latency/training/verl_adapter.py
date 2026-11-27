"""工程配置 -> 锁定 verl（commit 7e14b6be05ab19b2edc63543d25dde901abcc81e）字段映射（01 §6/§7.3）。

- 输出 resolved YAML + coverage 报告（每个工程配置字段被谁消费；未消费字段 -> 报错）。
- assert_resolved 校验 01 §7.3 全部必须字段，避免继承上游默认值。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..config import ResolvedConfig, project_root
from ..utils.io import write_yaml

VERL_COMMIT = "7e14b6be05ab19b2edc63543d25dde901abcc81e"

# 01 §7.3 必须显式映射并断言的字段（key -> 期望值）
REQUIRED_RL_FIELDS = {
    "algorithm.adv_estimator": "grpo",
    "algorithm.use_kl_in_reward": False,
    "algorithm.rollout_correction.rollout_is": "token",
    "algorithm.rollout_correction.rollout_is_threshold": 2.0,
    "algorithm.rollout_correction.rollout_rs": None,
    "algorithm.rollout_correction.bypass_mode": False,
    "algorithm.filter_groups.enable": False,
    "actor_rollout_ref.actor.strategy": "fsdp2",
    "actor_rollout_ref.ref.strategy": "fsdp2",
    "actor_rollout_ref.actor.use_kl_loss": True,
    "actor_rollout_ref.actor.kl_loss_coef": 0.01,
    "actor_rollout_ref.actor.kl_loss_type": "low_var_kl",
    "actor_rollout_ref.actor.loss_agg_mode": "seq-mean-token-mean",
    "actor_rollout_ref.actor.clip_ratio": 0.2,
    "actor_rollout_ref.actor.clip_ratio_low": 0.2,
    "actor_rollout_ref.actor.clip_ratio_high": 0.2,
    "actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu": 1,
    "actor_rollout_ref.actor.use_dynamic_bsz": False,
    "actor_rollout_ref.rollout.name": "vllm",
    "actor_rollout_ref.rollout.n": 4,
    "actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu": 1,
    "actor_rollout_ref.rollout.calculate_log_probs": True,
    "actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu": 1,
    "trainer.total_training_steps": 200,
    "trainer.v1.trainer_mode": "sync",
    "trainer.v1.sampler.sync_refill_failed_groups": False,
    "data.max_prompt_length": 2048,
    "data.max_response_length": 14336,
    "actor_rollout_ref.rollout.prompt_length": 2048,
    "actor_rollout_ref.rollout.response_length": 14336,
    "actor_rollout_ref.rollout.max_model_len": 16384,
    "actor_rollout_ref.rollout.multi_turn.enable": True,
    # 01 §3：qwen3_coder 工具解析（schema 默认 hermes，必须显式覆盖）
    "actor_rollout_ref.rollout.multi_turn.format": "qwen3_coder",
    "actor_rollout_ref.rollout.multi_turn.max_assistant_turns": 13,
    "reward.custom_reward_function.name": "compute_score",
    # agent loop 配置在 actor_rollout_ref.rollout.agent.*（锁定 commit 真实命名空间）；
    # 02 §3.3：不把工具块结束标记设为停止符——schema 无 stop 字段，由 assert_no_tool_stop 断言。
    "actor_rollout_ref.rollout.agent.default_agent_loop": "search_agent",
}

# 01 §6 SFT 映射（engine=fsdp 是 Hydra config group 选择，记 engine_group；
# 不得把 engine=fsdp2 当成已存在的 group）
REQUIRED_SFT_FIELDS = {
    "engine_group": "fsdp",
    "engine.strategy": "fsdp2",
    "engine.fsdp_size": 32,
    # 锁定 commit 的 engine/fsdp.yaml 字段名是 model_dtype（01 §6 写作 engine.dtype，按实际 schema 修正）
    "engine.model_dtype": "bfloat16",
    "engine.ulysses_sequence_parallel_size": 1,
    "data.micro_batch_size_per_gpu": 1,
    "data.use_dynamic_bsz": False,
    "data.max_length": 16384,
    "data.truncation": "error",
    "data.pad_mode": "no_padding",
    "model.use_remove_padding": False,
    "model.enable_gradient_checkpointing": True,
    "optim.lr": 5e-6,
    "optim.lr_warmup_steps_ratio": 0.03,
    "optim.weight_decay": 0.01,
    "optim.clip_grad": 1.0,
    "trainer.total_epochs": 2,
    "trainer.total_training_steps": 128,
}


@dataclass
class ResolvedVerlConfig:
    rl: dict[str, Any] = field(default_factory=dict)
    sft: dict[str, Any] = field(default_factory=dict)
    coverage: dict[str, str] = field(default_factory=dict)   # 工程字段 -> 消费者
    coverage_report: dict[str, Any] = field(default_factory=dict)

    def to_yaml(self) -> str:
        import yaml

        return yaml.safe_dump({"rl": self.rl, "sft": self.sft, "coverage": self.coverage},
                              allow_unicode=True, sort_keys=False)


def _set(d: dict, dotted: str, value: Any) -> None:
    parts = dotted.split(".")
    cur = d
    for p in parts[:-1]:
        nxt = cur.get(p)
        if not isinstance(nxt, dict):
            nxt = {}
            cur[p] = nxt
        cur = nxt
    cur[parts[-1]] = value


def _get(d: dict, dotted: str, default: Any = None) -> Any:
    cur: Any = d
    for p in dotted.split("."):
        if not isinstance(cur, dict) or p not in cur:
            return default
        cur = cur[p]
    return cur


# 只审计这些配置子树中的叶子字段
_AUDITED_SUBTREES = ("assets", "budget", "agent", "training", "cluster", "retrieval", "protocol")

# 非 verl 消费方（前缀 -> 消费组件）
_NON_VERL_CONSUMERS = {
    "assets.datasets.": "assets.manifest.resolve_dataset_asset",
    "assets.tokenizer_files": "assets.manifest.scan_local_model_dir",
    "assets.model_local_dir": "assets.manifest + training freeze/export",
    "assets.model_target_dir": "assets.download.materialize_model",
    "assets.model_revision": "assets.manifest.hub_model_revision",
    "assets.thinking": "agent.token_wiring.render_template(enable_thinking=False)",
    "retrieval.bm25.": "retrieval.index.build_index",
    "retrieval.server.": "retrieval.server.create_app",
    "retrieval.top_k": "protocols.tools.FIXED_TOP_K + retrieval.index.search",
    "retrieval.preview_max_tokens": "retrieval.index preview rendering",
    "protocol.tools": "protocols.tools.TOOL_SCHEMAS",
    "protocol.read_window_max_tokens": "retrieval.renderer.render_read_standard",
    "protocol.tool_response_max_tokens": "retrieval.renderer + agent.loop context budget",
    "protocol.final_json_schema": "protocols.final_answer.parse_final_answer",
    "protocol.offset_unit": "utils.tokens.fit_sentence_window",
    "data.": "data.hotpot/musique/corpus/splits/demonstrations/export",
    "training.reward.": "training.reward.compute_reward",
    "training.freeze_modules_prefixes": "training.sft.freeze_hook",
    "training.freeze_mtp": "training.sft.freeze_hook",
    "training.speculative_decoding": "training.rl rollout kwargs (disabled)",
    "training.init_model": "training.sft/rl init",
    "training.sft.loss": "training.sft.sequence_mean_assistant_token_mean",
    "training.sft.unique_queries": "data.export (8192 SFT queries)",
    "training.sft.save_steps": "training.checkpoint.save schedule",
    "training.rl.algorithm": "verl_adapter REQUIRED_RL_FIELDS adv_estimator",
    "training.rl.save_every": "training.checkpoint.save schedule",
    "cluster.train_backend": "training.verl_adapter actor/ref strategy=fsdp2",
    "cluster.rollout_backend": "actor_rollout_ref.rollout.name=vllm",
    "cluster.ray.": "scripts/cluster/launch_rl.sh",
    "cluster.retrieval_reserved_cpus": "scripts/cluster/sbatch_stage.sh",
    "agent.tools": "protocols.tools.ALLOWED_TOOLS",
    "budget.tool_timeout_s": "agent.executor.ToolExecutor.timeout_s",
    "budget.episode_deadline_s": "agent.loop deadline enforcement",
    "budget.max_new_tokens_per_turn": "agent.termination.BudgetLedger",
    "budget.max_generated_tokens_per_episode": "agent.termination.BudgetLedger",
    "budget.max_atomic_calls": "agent.termination.BudgetLedger",
    "budget.max_assistant_turns": "agent.termination.BudgetLedger",
    "budget.max_context_tokens": "agent.termination.BudgetLedger",
    "budget.max_prompt_tokens": "agent.termination.BudgetLedger",
    "budget.max_rollout_tokens": "agent.termination.BudgetLedger",
    "budget.final_reserve_tokens": "agent.termination.BudgetLedger",
}


def resolve_verl_config(exp_cfg: ResolvedConfig) -> ResolvedVerlConfig:
    """把工程 ResolvedConfig 映射为 verl 字段；未消费的工程字段 -> AssertionError。"""
    data = exp_cfg.data
    rl: dict[str, Any] = {}
    sft: dict[str, Any] = {}
    coverage: dict[str, str] = {}

    def consume(proj_key: str, verl_key: str, value: Any, section: str = "rl") -> Any:
        """登记消费并写入 verl 字段。"""
        coverage[proj_key] = f"{section}:{verl_key}"
        _set(rl if section == "rl" else sft, verl_key, value)
        return value

    def note(proj_key: str, consumer: str) -> None:
        coverage[proj_key] = consumer

    # ---- 必须字段（契约常量）先铺底 ----
    for k, v in REQUIRED_RL_FIELDS.items():
        _set(rl, k, v)
    for k, v in REQUIRED_SFT_FIELDS.items():
        _set(sft, k, v)

    # ---- 模型与初始化 ----
    model_path = _get(data, "assets.model_local_dir") or _get(data, "assets.model_repo")
    _set(rl, "actor_rollout_ref.model.path", model_path)   # RL 的 model 在 actor_rollout_ref.model 命名空间
    _set(sft, "model.path", model_path)                    # SFT 的 model 在顶层
    note("assets.model_repo", "rl:actor_rollout_ref.model.path + sft:model.path")

    # ---- 数据文件（导出 parquet；绝对路径防 cwd 歧义）----
    _root = project_root()
    _data_dir = _root / "artifacts" / "data" / exp_cfg.experiment
    _set(sft, "data.train_files", str(_data_dir / "sft_train.parquet"))
    _set(sft, "data.val_files", str(_data_dir / "sft_val.parquet"))
    _set(rl, "data.train_files", str(_data_dir / "rl_schedule_train.parquet"))
    _set(rl, "data.val_files", str(_data_dir / "rl_val.parquet"))
    note("data.", "verl data.train_files/val_files 指向导出 parquet（其余字段见 data.* 消费登记）")

    # ---- multi_turn 运行参数（锁定 schema 命名空间 actor_rollout_ref.rollout.multi_turn.*）----
    _calls = int(_get(data, "agent.max_calls_per_turn", 1))
    _set(rl, "actor_rollout_ref.rollout.multi_turn.max_parallel_calls", _calls)
    _set(rl, "actor_rollout_ref.rollout.multi_turn.max_tool_response_length",
         _get(data, "protocol.tool_response_max_tokens", 2048))
    _set(rl, "actor_rollout_ref.rollout.agent.agent_loop_config_path",
         str(_root / "configs" / "verl_agent_loop.yaml"))
    note("protocol.tool_response_max_tokens", "rl:multi_turn.max_tool_response_length")

    # ---- 奖励接线（reward.custom_reward_function -> training.reward.compute_score）----
    # 走 verl 的 pkg:// 前缀（load_module -> importlib.import_module，正常包上下文）。
    # 文件路径（spec_from_file_location、不注册 sys.modules）会在 dataclass 注解解析处炸，
    # 且相对导入无包上下文——见 training/reward.py 头注。
    _set(rl, "reward.custom_reward_function.path", "pkg://search_agent_latency/training/reward")
    note("training.reward.name", "rl:reward.custom_reward_function.name=compute_score + path=pkg://search_agent_latency/training/reward")

    # ---- SFT 数据集扩展（tools 列 JSON 解析；01 §6 允许的 dataset 扩展）----
    _set(sft, "data.custom_cls.path", str(_root / "src" / "search_agent_latency" / "training" / "sft_dataset.py"))
    _set(sft, "data.custom_cls.name", "SalMultiTurnSFTDataset")
    note("assets.thinking", "sft:enable_thinking 列 + rl:data.apply_chat_template_kwargs.enable_thinking=false")
    _set(rl, "data.apply_chat_template_kwargs.enable_thinking", False)

    # ---- gm402 vLLM custom all-reduce 坑（TRIM 同款，2026-11-03 bbfze at3 实证）----
    # vLLM TP=4 rollout 拉起时 Capturing CUDA graphs (FULL) 阶段
    # `Cuda error custom_all_reduce.cuh:164 'invalid argument'` → 引擎死亡 → gang 全灭。
    # verl 的 _VERL_MANAGED_VLLM_ARGS 黑名单不含该键，engine_kwargs.vllm 放行。
    _set(rl, "actor_rollout_ref.rollout.engine_kwargs.vllm.disable_custom_all_reduce", True)
    note("training.rollout_ar", "actor_rollout_ref.rollout.engine_kwargs.vllm.disable_custom_all_reduce=true（gm402 custom AR bug）")

    # ---- trainer 命名与输出 ----
    _exp = exp_cfg.experiment
    _seed = int(exp_cfg.get("experiment_seed", 1) or 1)
    for _section in (rl, sft):
        _set(_section, "trainer.project_name", "search_agent_latency")
        _set(_section, "trainer.experiment_name", f"{_exp}_seed{_seed}")
    _set(sft, "trainer.default_local_dir", str(_root / "artifacts" / "runs" / _exp / "sft" / "checkpoints"))
    _set(rl, "trainer.default_local_dir", str(_root / "artifacts" / "runs" / _exp / "rl" / "checkpoints"))
    note("assets.model_dtype", "training:actor_rollout_ref.model.fsdp_config.param_dtype")
    # RL 的 dtype 在 actor 的 fsdp_config（engine/fsdp.yaml 映射），非 model.fsdp_config
    consume("assets.model_dtype", "actor_rollout_ref.actor.fsdp_config.model_dtype",
            _get(data, "assets.model_dtype"))
    note("training.precision", "sft:engine.model_dtype（REQUIRED_SFT_FIELDS 断言）")
    consume("training.update", "actor_rollout_ref.actor.strategy",
            "fsdp2" if _get(data, "training.update") == "full_language_model" else "unsupported")
    note("training.init_model", "training.sft/rl init weights")

    # ---- RL 主干 ----
    consume("training.rl.kl_coef", "actor_rollout_ref.actor.kl_loss_coef", _get(data, "training.rl.kl_coef"))
    consume("training.rl.kl_loss_type", "actor_rollout_ref.actor.kl_loss_type",
            _get(data, "training.rl.kl_loss_type"))
    consume("training.rl.use_kl_in_reward", "algorithm.use_kl_in_reward",
            _get(data, "training.rl.use_kl_in_reward"))
    consume("training.rl.lr", "actor_rollout_ref.actor.optim.lr", _get(data, "training.rl.lr"))
    consume("training.rl.iterations", "trainer.total_training_steps", _get(data, "training.rl.iterations"))
    consume("training.rl.prompt_batch_size", "data.train_batch_size", _get(data, "training.rl.prompt_batch_size"))
    consume("training.rl.samples_per_prompt", "actor_rollout_ref.rollout.n",
            _get(data, "training.rl.samples_per_prompt"))
    consume("training.rl.ppo_epochs", "actor_rollout_ref.actor.ppo_epochs",
            _get(data, "training.rl.ppo_epochs"))
    consume("training.rl.ppo_mini_batch_size", "actor_rollout_ref.actor.ppo_mini_batch_size",
            _get(data, "training.rl.ppo_mini_batch_size"))
    consume("training.rl.temperature", "actor_rollout_ref.rollout.temperature",
            _get(data, "training.rl.temperature"))
    consume("training.rl.top_p", "actor_rollout_ref.rollout.top_p", _get(data, "training.rl.top_p"))
    consume("training.rl.top_k", "actor_rollout_ref.rollout.top_k", _get(data, "training.rl.top_k"))
    # 锁定 schema 无 repetition/presence_penalty 字段；两值为中性（1.0/0.0）时等价默认，
    # 仅登记不进 hydra overrides（01 §1 明确为中性采样设置）。
    note("training.rl.repetition_penalty", "中性值=1.0（schema 无该字段，等价默认）")
    note("training.rl.presence_penalty", "中性值=0.0（schema 无该字段，等价默认）")
    consume("training.rl.entropy_coef", "actor_rollout_ref.actor.entropy_coeff",
            _get(data, "training.rl.entropy_coef"))
    consume("training.rl.filter_groups", "algorithm.filter_groups.enable",
            _get(data, "training.rl.filter_groups"))
    consume("training.rl.clip_ratio", "actor_rollout_ref.actor.clip_ratio",
            _get(data, "training.rl.clip_ratio"))
    _set(rl, "actor_rollout_ref.actor.clip_ratio_low", _get(data, "training.rl.clip_ratio"))
    _set(rl, "actor_rollout_ref.actor.clip_ratio_high", _get(data, "training.rl.clip_ratio"))
    consume("training.rl.loss_agg_mode", "actor_rollout_ref.actor.loss_agg_mode",
            _get(data, "training.rl.loss_agg_mode"))
    consume("training.rl.rollout_correction.rollout_is",
            "algorithm.rollout_correction.rollout_is",
            _get(data, "training.rl.rollout_correction.rollout_is"))
    consume("training.rl.rollout_correction.rollout_is_threshold",
            "algorithm.rollout_correction.rollout_is_threshold",
            _get(data, "training.rl.rollout_correction.rollout_is_threshold"))
    consume("training.rl.rollout_correction.rollout_rs",
            "algorithm.rollout_correction.rollout_rs",
            _get(data, "training.rl.rollout_correction.rollout_rs"))
    consume("training.rl.rollout_correction.bypass_mode",
            "algorithm.rollout_correction.bypass_mode",
            _get(data, "training.rl.rollout_correction.bypass_mode"))
    consume("training.rl.latency_reward_coef", "training.rl.latency_reward_coef (recorded)",
            _get(data, "training.rl.latency_reward_coef"))
    note("training.rl.algorithm", "verl_adapter REQUIRED_RL_FIELDS.adv_estimator=grpo")
    note("training.rl.save_every", "training.checkpoint save schedule")

    # ---- 长度/预算 ----
    consume("budget.max_prompt_tokens", "data.max_prompt_length", _get(data, "budget.max_prompt_tokens"))
    consume("budget.max_rollout_tokens", "data.max_response_length", _get(data, "budget.max_rollout_tokens"))
    consume("budget.max_context_tokens", "actor_rollout_ref.rollout.max_model_len",
            _get(data, "budget.max_context_tokens"))
    _set(rl, "actor_rollout_ref.rollout.prompt_length", _get(data, "budget.max_prompt_tokens"))
    _set(rl, "actor_rollout_ref.rollout.response_length", _get(data, "budget.max_rollout_tokens"))
    note("budget.max_atomic_calls", "agent.termination.BudgetLedger")
    note("budget.max_assistant_turns", "agent.termination.BudgetLedger")
    note("budget.max_new_tokens_per_turn", "agent.termination.BudgetLedger")
    note("budget.max_generated_tokens_per_episode", "agent.termination.BudgetLedger")
    note("budget.final_reserve_tokens", "agent.termination.BudgetLedger")
    note("budget.tool_timeout_s", "agent.executor.ToolExecutor.timeout_s")
    note("budget.episode_deadline_s", "agent.loop episode deadline")

    # ---- agent / runtime ----
    consume("agent.max_calls_per_turn", "agent.max_calls_per_turn",
            _get(data, "agent.max_calls_per_turn"))
    consume("agent.executor", "agent.executor", _get(data, "agent.executor"))
    consume("agent.observation_mode", "agent.observation_mode", _get(data, "agent.observation_mode"))
    note("agent.tools", "protocols.tools.TOOL_SCHEMAS")

    # ---- cluster ----
    consume("cluster.nodes", "trainer.nnodes", _get(data, "cluster.nodes"))
    consume("cluster.gpus_per_node", "trainer.n_gpus_per_node", _get(data, "cluster.gpus_per_node"))
    consume("cluster.fsdp_shard_size", "engine.fsdp_size", _get(data, "cluster.fsdp_shard_size"), "sft")
    consume("cluster.sequence_parallel_size", "engine.ulysses_sequence_parallel_size",
            _get(data, "cluster.sequence_parallel_size"), "sft")
    consume("cluster.rollout_tensor_parallel_size", "actor_rollout_ref.rollout.tensor_model_parallel_size",
            _get(data, "cluster.rollout_tensor_parallel_size"))
    note("cluster.train_backend", "verl_adapter actor/ref strategy=fsdp2")
    note("cluster.rollout_backend", "actor_rollout_ref.rollout.name=vllm")
    note("cluster.ray.", "scripts/cluster/launch_rl.sh")
    note("cluster.retrieval_reserved_cpus", "scripts/cluster/sbatch_stage.sh")

    # ---- SFT ----
    consume("training.sft.lr", "optim.lr", _get(data, "training.sft.lr"), "sft")
    consume("training.sft.warmup_ratio", "optim.lr_warmup_steps_ratio",
            _get(data, "training.sft.warmup_ratio"), "sft")
    consume("training.sft.weight_decay", "optim.weight_decay", _get(data, "training.sft.weight_decay"), "sft")
    consume("training.sft.max_grad_norm", "optim.clip_grad", _get(data, "training.sft.max_grad_norm"), "sft")
    consume("training.sft.micro_batch_size_per_gpu", "data.micro_batch_size_per_gpu",
            _get(data, "training.sft.micro_batch_size_per_gpu"), "sft")
    consume("training.sft.global_batch_size", "data.train_batch_size",
            _get(data, "training.sft.global_batch_size"), "sft")
    consume("training.sft.epochs", "trainer.total_epochs", _get(data, "training.sft.epochs"), "sft")
    consume("training.sft.pad_mode", "data.pad_mode", _get(data, "training.sft.pad_mode"), "sft")
    consume("training.sft.use_remove_padding", "model.use_remove_padding",
            _get(data, "training.sft.use_remove_padding"), "sft")
    consume("training.sft.gradient_checkpointing", "model.enable_gradient_checkpointing",
            _get(data, "training.sft.gradient_checkpointing"), "sft")
    note("training.sft.loss", "training.sft sequence_mean_assistant_token_mean loss")
    note("training.sft.unique_queries", "data.export sft_selected 8192")
    note("training.sft.save_steps", "training.checkpoint save schedule")
    note("training.freeze_modules_prefixes", "training.sft freeze_hook (视觉塔/投影)")
    note("training.freeze_mtp", "training.sft freeze_hook")
    note("training.speculative_decoding", "training.rl rollout kwargs (disabled)")

    # ---- 非 verl 组件消费登记（其余子树） ----
    for prefix, consumer in _NON_VERL_CONSUMERS.items():
        for leaf in _iter_leaves(data, prefix):
            coverage.setdefault(leaf, consumer)

    resolved = ResolvedVerlConfig(rl=rl, sft=sft, coverage=coverage)
    resolved.coverage_report = _coverage_report(data, coverage)
    if resolved.coverage_report["unconsumed"]:
        raise AssertionError(
            "unconsumed project config fields (fix adapter mapping): "
            f"{resolved.coverage_report['unconsumed']}")
    assert_resolved(resolved)
    return resolved


def _iter_leaves(data: dict, prefix: str) -> list[str]:
    out: list[str] = []

    def walk(d: dict, pfx: str) -> None:
        for k, v in d.items():
            key = f"{pfx}{k}"
            if isinstance(v, dict):
                walk(v, key + ".")
            elif key.startswith(prefix) or key == prefix.rstrip("."):
                out.append(key)

    for subtree in _AUDITED_SUBTREES:
        if subtree in data and isinstance(data[subtree], dict):
            walk(data[subtree], subtree + ".")
    return out


def _coverage_report(data: dict, coverage: dict) -> dict:
    leaves: list[str] = []

    def walk(d: dict, prefix: str = "") -> None:
        for k, v in d.items():
            key = f"{prefix}{k}"
            if isinstance(v, dict):
                walk(v, key + ".")
            else:
                leaves.append(key)

    for subtree in _AUDITED_SUBTREES:
        if subtree in data and isinstance(data[subtree], dict):
            walk(data[subtree], subtree + ".")
    unconsumed = sorted(set(leaves) - set(coverage))
    return {"audited_leaves": len(leaves),
            "consumed": sorted(coverage),
            "unconsumed": unconsumed}


def assert_resolved(resolved: ResolvedVerlConfig) -> None:
    """断言 01 §7.3/§6 必须字段，防继承上游默认值。"""
    problems: list[str] = []
    for key, expect in REQUIRED_RL_FIELDS.items():
        actual = _get(resolved.rl, key)
        if actual != expect:
            problems.append(f"rl {key}: {actual!r} != {expect!r}")
    for key, expect in REQUIRED_SFT_FIELDS.items():
        actual = _get(resolved.sft, key)
        if actual != expect:
            problems.append(f"sft {key}: {actual!r} != {expect!r}")
    if problems:
        raise AssertionError("verl resolved config assertion failed:\n" + "\n".join(problems))


def export_resolved_yaml(resolved: ResolvedVerlConfig, path: str | Path) -> Path:
    path = Path(path)
    write_yaml(path, {"rl": resolved.rl, "sft": resolved.sft,
                      "coverage": resolved.coverage,
                      "coverage_report": resolved.coverage_report,
                      "verl_commit": VERL_COMMIT})
    return path


# ---------------------------------------------------------------------------
# hydra overrides 构造（喂给 verl @hydra.main 的入口；白名单制防 unknown key）
# ---------------------------------------------------------------------------

def _hydra_value(v: Any) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if v is None:
        return "null"
    if isinstance(v, (int, float)):
        return str(v)
    return str(v)


# 非 verl schema 键（工程自有），不得传给 hydra
_HYDRA_EXCLUDE_PREFIXES = (
    "engine_group", "coverage", "training.", "cluster.", "agent.", "protocol.",
)


def hydra_overrides(section: dict[str, Any], kind: str) -> list[str]:
    """把 resolved 段（rl/sft）展开为 hydra `key=value` 覆盖列表。

    kind: "sft" -> verl.trainer.sft_trainer（config_name=sft_trainer_engine）
          "rl"  -> verl.trainer.main_ppo（config_name=ppo_trainer）
    白名单过滤：仅输出锁定 commit schema 里真实存在的键；
    engine_group=fsdp 转为 config-group 选择 `engine=fsdp`。
    """
    out: list[str] = []
    flat: list[tuple[str, Any]] = []

    def walk(d: dict, pfx: str = "") -> None:
        for k, v in d.items():
            key = f"{pfx}{k}"
            if isinstance(v, dict):
                walk(v, key + ".")
            else:
                flat.append((key, v))

    walk(section)
    if kind not in ("sft", "rl"):
        raise ValueError(f"kind must be sft|rl, got {kind!r}")

    # config-group 选择
    engine_group = section.get("engine_group")
    if engine_group:
        out.append(f"engine={engine_group}")

    for key, value in flat:
        if key.startswith(_HYDRA_EXCLUDE_PREFIXES):
            continue
        if key in ("trainer.logger", "data.shuffle"):
            continue   # 下方强制覆盖，避免重复/被白名单行反超
        # struct 模式下空 dict 子键（如 legacy_data.yaml 的
        # apply_chat_template_kwargs: {} / mm_processor_kwargs: {}）不能直接
        # key=value 覆盖——OmegaConf 报 "Key ... is not in struct"；hydra 的
        # append 语法 `+key=value` 对已有 dict 是追加子键、对新键是创建，两者皆合法。
        # （nfucb r1 实证：data.apply_chat_template_kwargs.enable_thinking=false
        #   普通 override 被 ppo_trainer struct 拒，attempt0 十连败根因。）
        if kind == "rl" and key.startswith("data.apply_chat_template_kwargs."):
            out.append(f"+{key}={_hydra_value(value)}")
            continue
        if kind == "sft":
            # SFT schema 白名单
            allowed = key.startswith(("data.", "model.", "engine.", "optim.", "trainer.",
                                      "checkpoint.", "profiler."))
            if allowed:
                out.append(f"{key}={_hydra_value(value)}")
        else:
            # RL schema 白名单（ppo_trainer）
            allowed = (
                key.startswith(("algorithm.", "actor_rollout_ref.", "data.", "trainer.", "critic.",
                                "reward.", "reward_model.", "ref."))
            )
            if allowed:
                out.append(f"{key}={_hydra_value(value)}")

    # 强制覆盖（放最后，hydra 以最后一次为准；不依赖 section 是否提供）：
    # 1) logger 默认 ['console','wandb']，内网节点 wandb.init 无凭据会在 fit()/训练起点挂
    #    （verl/utils/tracking.py 无 try/except）——只留 console。
    # 2) RL dataloader 默认 shuffle=True 会打乱固定 query schedule（契约：顺序即 schedule）。
    # 3) gm402 vLLM custom all-reduce bug（bbfze at3 实证：TP=4 rollout 拉起 Capturing
    #    CUDA graphs (FULL) 阶段 `Cuda error custom_all_reduce.cuh:164 'invalid argument'`
    #    → 引擎死亡）。在此强制而非 resolve 阶段注入：resolved yaml 是 data 阶段产物且被
    #    data_exported 哨兵跳过 re-resolve（stale yaml 坑），运行时强制覆盖不依赖 yaml 新鲜度。
    out.append("trainer.logger=[console]")
    # SFT 重训语义（ir10r/r11-npank 实证）：verl sft resume_mode=auto 会在
    # default_local_dir 找到旧 2 节点 16-rank ckpt（global_step_128），1n8g world=8
    # 按 8-rank 命名加载 rank_4 → FileNotFoundError。重训必须从 base 权重开始，
    # 禁用 auto-resume（旧 ckpt 保留作审计，不删除）。
    if kind == "sft":
        out.append("trainer.resume_mode=disable")
    if kind == "rl":
        out.append("data.shuffle=false")
        # gm402 vLLM custom all-reduce bug（bbfze at3 实证：TP=4 rollout 拉起 Capturing
        # CUDA graphs (FULL) 阶段 `Cuda error custom_all_reduce.cuh:164 'invalid argument'`
        # → 引擎死亡）。engine_kwargs.vllm 在 ppo_trainer struct 里是空 dict，普通 override
        # 被拒须 `+` append；但 resolve 阶段 _set 已把该键写进 resolved dict 时，walk 会先输出
        # 一行普通覆盖——再追加 `+` 行会撞 OmegaConf 重复键（cwdff r5 at2/3 实证：
        # "Could not override ... Key 'disable_custom_all_reduce' is not in struct"）。
        # 幂等处理：仅当 walk 未输出该键时才追加 `+` 行。
        _ar_key = "actor_rollout_ref.rollout.engine_kwargs.vllm.disable_custom_all_reduce"
        if not any(l.startswith(_ar_key + "=") for l in out):
            out.append(f"+{_ar_key}=true")
        # 4) reward 必须走 pkg://（importlib.import_module，注册 sys.modules）。stale resolved
        #    yaml（data 阶段产物，data_exported 哨兵跳过 re-resolve）里是绝对 file 路径——
        #    spec_from_file_location 加载不注册 sys.modules，RewardLoopWorker spawn 子进程里
        #    dataclass 装饰器 _is_type 按 cls.__module__ 查 sys.modules 得 None →
        #    AttributeError: 'NoneType' object has no attribute '__dict__'（r6 at11/13 实证，
        #    栈: load_module:191 spec 分支 → reward.py:65 @dataclass）。运行时强制纠正。
        # 6) rollout 批密度（GPU 利用率提升实践 §四.2）：max_num_seqs 16→32，
        #    continuous batching 让多 episode 同时 decode，减少单请求等待——
        #    已含 +append 幂等（engine_kwargs.vllm 空 dict struct 同款）。
        _ms_key = "actor_rollout_ref.rollout.max_num_seqs"
        if not any(l.startswith(_ms_key + "=") for l in out):
            out.append(f"+{_ms_key}=32")
        _rw_key = "reward.custom_reward_function.path"
        if not any(l.startswith(_rw_key + "=pkg://") for l in out):
            out = [l for l in out if not l.startswith(_rw_key + "=")]
            out.append(f"{_rw_key}=pkg://search_agent_latency/training/reward")
        # 5) RL checkpoint 必须落盘（r7 at1 实证：save_freq=-1 全程零 ckpt，200 iter 权重随
        #    gang 拆除丢失 → export 报 no checkpoint）。verl ray_trainer 保存条件 =
        #    save_freq>0 且（末步 or step%save_freq==0）。按用户指示每 50 iter 存一次：
        #    50/100/150/200 四个 ckpt（末步 200 由 is_last_step 强制覆盖）。
        #    运行时强制，不依赖 resolved yaml 新鲜度。
        out.append("trainer.save_freq=50")
    return out
