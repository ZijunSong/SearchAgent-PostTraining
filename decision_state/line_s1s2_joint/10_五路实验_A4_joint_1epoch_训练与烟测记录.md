# 10_五路实验_A4_joint_1epoch_训练与烟测记录

> 日期：2026-11-26。状态：**正式训练中**（r1 = t-20261126212116-o2tde，1250 iters，预估 ~110h；烟测 fs5qy 已 SUCCEED）。
> 前序文档：09（A1/A2 重训历程与问题全景）。本文档记录 A4（S1/S2 联合训练）从发起到收官的全过程。

---

## 1. 实验目的

五路对照实验（A0 不训练 / A1 只训 S1 / A2 只训 S2 / A3 组合 / A4 联合）的最后一臂：
**A4 = S1 和 S2 在同一个 coordinator 下联合 RL 训练**（`train_s1=true + train_s2=true`，
双 RL LoRA，v1.2 binary_em 三档奖励 1.1/0.1/0）。

- **训练量**：1 epoch = **1250 iters**（训练池 10000 题 ×1，Q=8/iter），与 A1 的 1-epoch
  截停口径严格一致（A1 job jaesn 也是 1250 iters 截停后 eval）。
- **目的**：对照 A1（只训 S1，1-epoch eval：hotpot EM 50.75% / musique 24.42%）与
  A2（只训 S2），回答"S1/S2 同时训练是否优于单独训练各自的 1-epoch 组合"。
- **评测**：训练收官后按 A0/A1 同口径跑 2000 题 eval（hotpot 1000 + musique 1000，
  greedy/argmax，SAL BM25 冻结检索），补齐 09 文档 §8 五路对照表。

## 2. 实现与配置

- 代码：`experiments/dual_search_joint`（与 A1/A2 共享 entry/loop/coordinator，
  `arm=joint` 只是 `train_s1/train_s2` 双开，接线已在 stub 层和 97+ 单测验证）。
- entry：`scripts/cluster/cloudml_entry_dual_train.sh`（SAL_ARM=joint）。
- **布局（r22b，1n8g 8 卡）**：vLLM 原生 DP=4 占 cuda:0-3（S2 rollout，util 0.85，
  least-loaded 路由）+ S1 可训 worker cuda:4（fresh RL LoRA + AdamW）+ S2 replay
  trainer cuda:5。6/8 卡实质工作，与《GPU利用率提升实践》对齐（r22b 设计）。
- checkpoint：每 25 iter 存 pair（S1+S2 双 adapter），`DONE.json` 强校验门
  （SUCCEED 需 iters≥1250 且 last_pair≥1250）。

## 3. 风险识别与烟测决策（为什么先跑 2-iter 烟测）

两层风险叠加，均**无真机先例**：

1. **r22b 新 entry 从未真正训过一轮**：11-24 落地的改造（vLLM DP=4、device 出
   config、去阻塞、8-group 并发）只过了 107+110 tests，r22 首跑（igzs3）在开训前
   就被停了；A1（jaesn，1262 iters）跑的是 11-24 之前的旧布局（2n16g）。
2. **joint 臂真机训练路径未跑过**：A1 验证了 S1 更新路径、A2 验证了 S2 更新路径，
   但"同一个 coordinator 内两条更新路径同时跑 + 双 adapter pair checkpoint"只有
   stub 级验证。

处置（对齐 CLAUDE.md 烟测铁律，且当前队列空闲 75 卡、无排队成本）：
先发 **TRAIN_ITERS=2 + CKPT_EVERY=1** 的 8 卡烟测任务，端到端验证
32 题烟测门 → S1/S2 双更新 → 双 adapter pair checkpoint → iterations 落盘，
通过后人工停止，再发正式 1250-iter 任务（全新 OUT，保证 formal OUT 不混烟测行）。

## 4. 任务与 yaml

| 任务 | jobName | job ID | TRAIN_ITERS | OUT |
|---|---|---|---|---|
| 烟测 | yewu-exp-dual-joint-1n8g-20261126-smoke | t-20261126204354-fs5qy | 2（CKPT_EVERY=1） | outputs/dual_joint_1n8g_20261126_smoke |
| 正式 | yewu-exp-dual-joint-1n8g-20261126-r1 | t-20261126212116-o2tde | 1250 | outputs/dual_joint_1n8g_20261126_r1 |

yaml 位置：`experiments/dual_search_joint/scripts/cluster/cloudml_job_dual_joint_1n8g_20261126_{smoke,r1}.yaml`
（1 节点 × 8 卡 gm402，队列 2334，pri 5，tag MemQA-General-V5）。
预估时长：烟测 1.5h；正式 72h（joint ~3.5-4.5min/iter，对照 A1 旧布局 3.7min/iter、
A2 r21 4.6min/iter，DP=4 后 rollout 应显著提速）。

## 5. 迭代记录（问题与解决）

### 2026-11-26 发起
- 提交烟测任务 fs5qy。首提被平台拒：**描述超 500 字符**——压缩两个 yaml 描述后通过。
- 队列空闲（idle 75 卡），烟测任务即时调度，全程无排队。

### 烟测结果（fs5qy，t-20261126204354-fs5qy）——**SUCCEED，烟测通过** ✅

时间线：20:44 提交即起跑 → 20:49 deps preflight PASS + S1₀ merge → 20:52 32 题烟测门
通过（arm=joint rollout+eval 路径无 FATAL）→ 20:57 训练开始 → 21:12 iter2 完成 →
DONE.json **status=SUCCEED**（2 iters / 2 committed pairs / last_pair=2 全对齐），
job 自然 succeed 退出，GPU 已释放。

烟测质量信号（smoke 口径，不入正式汇总）：
| 项 | iter 1 | iter 2 | 判读 |
|---|---|---|---|
| pair_version | ['s1-1','s2-1'] | ['s1-2','s2-2'] | **双 adapter 版本递增，joint pair checkpoint 真机首次跑通** |
| reward_mean | 0.539 | 0.588 | 健康（A1 起点 0.60 / A2 起点 0.45 区间内，且上行） |
| answer_em_mean | 0.453 | 0.500 | 健康 |
| grad_norm | s1 0.60 / s2 0.011 | — | S1/S2 双真梯度 |
| rollout_s | 317（warmup） | **81** | DP=4 生效，r21 的 ~4.6min/iter 显著改善 |
| backward_s | 488（warmup） | **234** | S1 分块更新 + S2 replay 串行，稳态可接受 |
| 布局 | EngineCore_DP0-3 四引擎 + S1 TRAINABLE cuda:4 | — | 与 r22b 设计一致 |

**稳态速率实测 ~5.3min/iter**（81+234s）→ 1250 iters ≈ **110h**，据此把正式任务预估从
72h 修正为 110h（烟测前高估了 DP=4 的整体提速——rollout 快了，但 backward 双更新
串行段未变）。

### 正式任务发起
- **r1 已提交：t-20261126212116-o2tde**（yewu-exp-dual-joint-1n8g-20261126-r1，
  TRAIN_ITERS=1250，OUT=outputs/dual_joint_1n8g_20261126_r1，全新 OUT 不混烟测行）。
- 早期健康看门狗盯到 iter 2 committed（rollout 81s + backward 234s ≈ 与烟测稳态一致即健康）。
- **早期健康实锤（21:21 提交）：21:29 烟测门过 → 21:35 开训 → iter 2 committed，
  reward 0.673 / EM 0.578（pair ['s1-2','s2-2']），起步健康；iter1-2 含 warmup（~8.8min/iter），
  稳态待观察（预估按 5.3min/iter 110h，告警阈值 132h）**。
- 预计 ~110h（~12-01 收官），DONE 强校验门 + 每 25 iter pair checkpoint 兜底。

### 2026-11-27 上午隔夜巡检（iter 93，运行 10.9h）
- **状态：running 连续无重启**，93/1250 iters（7.4%），pair_000025/050/075 三checkpoint committed，节奏正确。
- **实测稳态步时 7.2min/iter**（rollout ~116-147s + backward ~285-350s），比烟测的 5.3min/iter 慢
  （正式数据分布更难 + 64 并发满载下 backward 段更长）→ **总时长修正为 ~150h，ETA ~2026-12-03**；
  会触发平台"超预估 120%"告警（预估 110h，实际约 150h），属预估偏差非故障，无需处理。
- reward 曲线：前10 均值 0.685 → 中段(41-50) 0.662 → 后10 0.634；EM 0.595 → 0.547。
  小幅回落仍在噪声带内（对照 A2 v1.2：前 400 iters 也是先跌后涨，iter 526 才创新高）；
  单 iter 最高 reward 0.981 / EM 0.891（iter 59），信号活跃。近 20 iter parse_fail 率 11.6%，正常区间。

---

## 6. 正式结果

（待填——区分 smoke / formal artifact，smoke 数值不入正式汇总）
