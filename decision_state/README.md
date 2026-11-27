# decision_state 目录索引

> 两条实验线的决策/汇报文档按线分目录（2026-11-20 重组）。

## `latency_ab/` —— 后训练加速线（SearchAgent Latency，规格 01_A～04_D）

标准 SearchAgent 的 SFT/RL 基线与三项后训练加速实验（A/B/C/D），工程根 `search_agent_latency/`。

| 文档 | 内容 |
|---|---|
| 01_工程交付汇报_search_agent_latency.md | 工程总体交付（数据/语料/索引/划分 + A-D 实验框架） |
| 02_A实验实施与CloudML任务汇报.md | A 实验（标准 SFT 与 RL 基线）实施 + CloudML 任务史 |
| 03_B实验实施汇报.md | B 实验（并行调用学习与执行） |
| 04_C实验实施汇报.md | C 实验（证据充分终止学习） |
| 05_D实验实施汇报.md | D 实验（工具结果轻量压缩与按需展开） |
| 09_A_B_实验全景_主表与重训决策_20261108.md | A/B 主表评测快照 + 数据契约问题 + 重训决策（11-08 时点） |
| 10_A_B_实验全记录_20261120.md | A/B 全记录：训练、评测、故障链与当前状态（最新） |

## `line_s1s2_joint/` —— System 1/2 联合训练线（五路对照实验，规格 S1_S2_Five_Arm_Joint_Training_Implementation）

双模型（S1=SearchJev-0.8B 判断 / S2=Qwen3.5-9B 生成）五路对照：A0 冻结 / A1 只训 S1 / A2 只训 S2 / A3 组合 / A4 联合。

| 文档 | 内容 |
|---|---|
| 06_五路实验_A0_汇报.md | A0（frozen）基线 2000 题首跑，formal |
| 07_五路实验_A1A2_汇报.md | A2 v1.1 训练 + eval（与 A0 持平 → 触发 v1.2 重训） |
| 08_五路实验_A0A2_动机方法效果分析.md | A0/A1/A2/A3 动机·方法·效果科普版分析（A1 结果/分析留待回填） |
| 09_五路实验_A1A2_重训v1.2_历程与问题全景.md | **当前最新**：v1.2 三档奖励重训全历程（A1 七层修复链 / A2 平台层三连坑 / 有效信号 / 恢复路径） |

## 两线关系
- 共用同一工程基建（检索服务、评测驱动、CloudML entry 模板），代码在不同子目录（`search_agent_latency/` vs `experiments/dual_search_joint/`），互不混线。
- 两线曾在 11-20 争抢同一 workspace 配额（gm402 128 卡），见 line_s1s2_joint/09 §4.3。
