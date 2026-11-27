# integration_map.md — §10.6 upstream symbol location

> 按规格 §10.6 在已检出依赖中运行只读搜索后的定位结果。**在 GPU 机器上必须用
> `python -m scripts.doctor` 重新生成并核对**（不同 verl 检出行号会漂移）。

## 已定位符号（本工作区 verl 检出）

检出：`/mnt/songzijun/SearchAgent-PostTraining/search_agent_latency/third_party/verl`
commit `7e14b6be05ab19b2edc63543d25dde901abcc81e`（2026-10-27）

| 符号 | 位置 | 用途（本项目） |
|---|---|---|
| `AgentLoopBase` | `verl/experimental/agent_loop/agent_loop.py:240` | `DualSearchLoop` 的基类（§10.1） |
| `AgentLoopOutput` | `verl/experimental/agent_loop/agent_loop.py:88` | loop 输出结构；sidecar 数据携带 S1 events/pair_version（§10.1） |
| `RayPPOTrainer` | `verl/trainer/ppo/ray_trainer.py:286` | `DualPolicyCoordinator` 封装基础（§10.2） |
| `compute_advantage` | `verl/trainer/ppo/ray_trainer.py:187` | **跳过**：上游按 response rows 算 advantage 的步骤由项目按原始问题一次计算替代（§10.2） |
| `register_policy_loss` | `verl/trainer/ppo/core_algos.py:53` | 注册 `dual_event_grpo` 固定分母 loss（§10.4） |
| `update_policy` | `verl/workers/actor/dp_actor.py`（GPU 机器运行时定位精确行号） | S2 actor 更新入口 |

重新生成命令（§10.6 原文）：

```bash
rg -n 'class AgentLoopBase|class AgentLoopOutput' third_party/verl/verl
rg -n 'class RayPPOTrainer|def compute_advantage' third_party/verl/verl
rg -n 'register_policy_loss|def update_policy|def update_actor' third_party/verl/verl
rg -n 'class JEVPredictor|logits|label_space' third_party/SearchJev/training
```

## SearchJev（S1 起点）

本工作区**未检出** SearchJev 仓库（`third_party/SearchJev` 不存在）。M0 前需：
1. `git clone https://github.com/EvoScientist/SearchJev` 到锁定 commit；
2. 记录其 modeling / inference / loss / calibration 入口到本文件；
3. 按 §3.2 合并官方 adapter → S1₀ → 挂全新 RL LoRA。
在 SearchJev 检出并核对前，`scripts.prepare_init` 如实 NOT_RUN，不伪造 S1₀。

## Search-R1（检索环境）

同上未检出。检索服务按 §4.3 冻结后，`env/retrieval_client.py` 的
`HttpRetriever` 适配实际 endpoint；`corpus_revision` 在数据准备时锁定。

## 本项目桥接层（不复制上游代码）

- `training/verl_bridge.py`：符号探测（`probe_verl`）、call rows → 上游批结构
  转换（§10.3 表）、`dual_event_grpo` 注册骨架（含固定分母 B×H2 与
  world_size 修正说明，见模块内 `DUAL_EVENT_GRPO_LOSS_SOURCE`）。
- 改上游只以单独 commit 补丁形式进行（§10.6 "优先项目外封装"）。

## §10.4 最小验收（分布式归一化）

同一组离线事件在 1 卡整批 / 1 卡分微批 / 2 卡分片下梯度数值一致；覆盖不同
episode 长度与 call 数。纯数学核心已由 `tests/test_gradient_ownership.py` +
`tests/test_group_advantage.py` 覆盖（CPU）；分布式三配置验收在 GPU 机器执行
并记入 `reports/`（未跑前标 NOT_RUN）。
