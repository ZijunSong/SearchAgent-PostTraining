# System 1 / System 2 联合训练：2 节点 16 卡代码改进与参数配置说明

版本：v1.0；日期：2026-11-20（北京时间）。

适用目标：①形成可投稿的分析型论文，回答“训练谁、如何组合、共同适应何时有用”；②筛选能进入 Search Agent 后训练业务的有效方案；③在 2 节点、每节点 8 卡上，把一次有明确结论的实验迭代控制在 24–72 小时。

依据：本次上传的《09_五路实验_A1A2_重训v1.2_历程与问题全景.md》（下称“09 记录”），以及先前的《S1_S2_Five_Arm_Joint_Training_Implementation.md》（2026-11-03，下称“原设计”）。**09 记录描述运行事实，原设计描述先前规格；冲突时以 09 记录和服务器实际 resolved config / committed checkpoint 为准。**本次没有拿到当前源码、服务器或 GPU，以下是可交给 coding agent 执行的改造规格，没有声称已修改代码或实测加速。

文中路径：`env/reward.py`、`configs/base.yaml`、`scripts/cluster/cloudml_entry_dual_train.sh`、`dual_search_loop.py`、`losses.py` 等名字来自 09 记录；其他新增文件、函数和配置键均为**项目待实现接口**。配置示例不能直接视作 verl / vLLM / Transformers 的原生完整配置。

## 0. 建议先执行的决定

1. **先评测 A2 的 committed iter 500，再决定补多少训练。**保留 2500 轮长程任务，但不再把“跑满 2500 才做第一次正式判断”作为前提。训练 reward 的后段上涨，需要在固定 held-out 上验证。
2. **第一优先级修 S1 的 logits 路径。**先用相同 FP32 和相同损失，只计算决策位置 logits，消除 `[B,L,V]` 大张量；随后再验证“仅合法标签的输出投影”和 BF16。不能长期只靠 chunk=4 与逐 chunk `empty_cache()`维持训练。
3. **16 卡保持 global Q=8、G=8、每轮 64 episodes。**减卡时调整 worker 映射和 microbatch，不默认把问题数、组大小、optimizer batch 或训练机会一起减半。
4. **单 seed 五路短周期默认 512 轮/训练路线，三条训练任务为 A1、A2、A4。**A0 是基线评测，A3 是 A1/A2 检查点组合评测，五路不是五次训练。
5. **把论文完整结论与单次迭代分开。**24–72 小时优先产出预算曲线、五路 pilot 与机制诊断；3 seeds、1024/2500 轮和规模扩展作为后续实验批次，不能保证全部在一个周期完成。
6. **保留 v1.2 三档奖励主线，暂不加成本惩罚和新信用分配算法。**先把吞吐、更新正确性、版本同步、评测闭环做实，再研究奖励或协同优化。

在当前材料下，不能承诺“16 卡全量三路各 2500 轮、多个 seeds、全部评测两天结束”。能承诺的工程方式是：先 profile，按实际每轮时间生成可行预算，再用固定预算得出可解释的对照。

## 1. 对当前结果和恢复状态的重新判断

### 1.1 已知事实与尚未证明的结论

| 项目 | 09 记录支持的事实 | 本轮应采用的判断 |
|---|---|---|
| A0 | Hotpot EM 27.30%，MuSiQue EM 8.90% | 历史锚点；须核对题单、模型、预算与评分 hash 后才能直接复用 |
| A2 v1.1 | 32 轮；27.50% / 8.30%，与 A0 基本持平 | 短训未显示收益，不证明 S2 训练无效 |
| A2 v1.2 | 日志到 547；已明确保存 pair_000500；后段训练 reward/EM 上扬 | 值得立即评测 checkpoint 500，尚无泛化有效性的正式证据 |
| A1 v1.2 | 日志到 35，未到保存点，无 pair checkpoint | 从共同起点重跑，不能恢复为 iter 36 |
| A4 | 09 未提供有效训练/评测结果 | 尚不能说联合训练有效，也不能说联合无效 |
| 资源与平台 | 4n32g 排队、suspend、配额、无声杀反复出现；2n16g probe 可过 | 减少 gang 规模有现实价值，但不等于吞吐自然翻倍或时限已经消失 |
| 软件依赖 | 有一套已跑通的历史组合及 override | 先固化可运行镜像；不能凭一次安装成功认定整个版本栈完全兼容 |

09 中“奖励设计 > 训练量”“三档奖励明确起效”的措辞应降为**待检验假设**：v1.1 和 v1.2 同时改变了奖励、训练时长，且观察到的题目段和随机性不同，不能仅凭两条曲线区分因果。现在最有价值的新增信息，是 checkpoint 500 的同口径 held-out 结果。

### 1.2 修正 checkpoint 500 与恢复 548 的矛盾

09 一处记录 `pair_000500`、`cursor=4000`，另一处写“从 iter 548 续”。在 Q=8 时，500×8=4000 与已提交 checkpoint 一致。

**恢复应以 committed state 为准：**

- 若最新完整 checkpoint 为 500，应从 **501** 开始，恢复该点的 optimizer、scheduler、RNG、数据游标和双方模型版本；日志 501–547 视为未提交尝试。
- 只有存在经过验证的 **547 全状态恢复点**，才可从 548 继续；仅有训练日志、adapter 文件或修改 manifest 数字不够。
- 到 500 时，两轮内各有多少 optimizer steps，应读取保存状态，不按“4×500”覆盖真实计数；零有效梯度角色可能没有实际 step。
- 若原任务改了数据顺序、Q/G、损失分母或 reward，另开 protocol / run，不能伪装为完全等价续训。

2n16g 下改变 world size 后，优化器是否可重新分片、随机数是否能映射，是需要实际验证的恢复能力。**可恢复到合法训练状态，不代表可以复现 32 卡下一条完全相同的随机轨迹。**跨 world size 的转换失败时，从 adapter 启动是 warm start，需要重记 optimizer 与训练预算，不能叫 exact resume。

### 1.3 三档奖励应写出带门控的定义

保持当前 v1.2 的具体 `format_ok` 判定逻辑，不在加速改造中扩展或收紧格式要求。显式定义：

\[
R=\mathbf{1}[\mathrm{format\_ok}](\mathrm{EM}+0.1),\qquad R\in\{0,0.1,1.1\}.
\]

它与 `EM + 0.1*format_ok` 等价的条件是：格式错时 EM 必须强制为 0。否则会出现第四档 1.0。评分实现中单独保存 `raw_em`、`gated_em`、`format_ok`、`reward`，防止此类口径漂移。

格式分并不能保证非零策略梯度：某题 8 条轨迹全部格式错，或全部格式对且答错，group advantage 仍全部为 0。reward=0 的样本也可能因组内均值高于 0 而获得负 advantage。应观察**组内奖励方差与有效动作梯度**，不能用“本轮不是全零奖励”替代。

## 2. 五路实验与两种目标怎么对齐

### 2.1 五路定义保持不变

| 路线 | 采集时的模型搭档 | 更新对象 | 最终评测组合 |
|---|---|---|---|
| A0 | S1₀ + S2₀ | 无 | S1₀ + S2₀ |
| A1 | S1 随训练变化 + 固定 S2₀ | S1 RL adapter | S1ᴬ + S2₀ |
| A2 | 固定 S1₀ + S2 随训练变化 | S2 RL adapter | S1₀ + S2ᴮ |
| A3 | 引用独立完成的 A1、A2 | 不新增训练 | S1ᴬ + S2ᴮ |
| A4 | S1 与 S2 共同随轮次变化 | 双方 RL adapters | S1ᴶ + S2ᴶ |

冻结搭档在训练阶段仍按共同采样协议采样；冻结指参数不更新。A1 不得偷偷使用 A2-500 作搭档。A4 从 A2-500 启动是额外的 warm-start joint 实验，须有同起点 A1/A2 对照，不能直接放进“共同原始起点”的主表。

### 2.2 论文与业务使用同一批基础训练，选择标准不同

| 目标 | 主问题 | 主比较/指标 | 决策方式 |
|---|---|---|---|
| 分析论文 | 共同适应是否优于独立训练后组合，在哪些状态下有效 | A4−A3；EM；证据保留、误停止、query 质量、搭档交换 | 多 seed、预算曲线、固定环境的诊断与受控干预 |
| 业务应用 | 在质量约束下，哪种训练方式带来可部署收益 | A0/A1/A2/A3/A4 的 EM/recall、P50/P95 延迟、超时、搜索数、token | 先质量门槛，再延迟与总成本；允许选 A1 或 A2 |
| 工程迭代 | 每个周期能否产出有用的证据 | 完成时间、有效训练比例、失败损失、评测覆盖 | 先减少无效计算、恢复损失与重复部署 |

业务不必强行使用 A4；如果 A2 更稳且延迟更低，应该部署 A2。论文也不需要预设 A4 获胜，可信的适用边界、独立组合的失配及负结果都可以成为研究内容。

## 3. 24–72 小时预算：明确能完成什么

### 3.1 当前全量规模的正确算术

默认 Q=8 个原始问题、每题 G=8 条轨迹：

\[
B_{\rm outer}=64,\quad N_{\rm episodes}=64I,\quad
N_{\rm question\ presentations}=8I.
\]

训练池为 10,000 题且按不放回洗牌遍历时，2500 轮对应 20,000 次问题呈现，即 2 个 question epochs、160,000 episodes；不是 160,000 个独立问题。512 轮对应 4096 次呈现、32,768 episodes，即 0.4096 question epoch。实际唯一问题数以采样日志为准。

| 每条训练路线 I | 单路 episodes | A1+A2+A4 总采集 episodes | 每路 question presentations |
|---:|---:|---:|---:|
| 128 | 8,192 | 24,576 | 1,024 |
| 256 | 16,384 | 49,152 | 2,048 |
| 512 | 32,768 | 98,304 | 4,096 |
| 1024 | 65,536 | 196,608 | 8,192 |
| 2500 | 160,000 | 480,000 | 20,000 |

A3 的方法成本为相应 A1+A2 的成本之和；实际实验总支出只计算已执行任务一次，不因 A3 引用而再次计费。

### 3.2 用实测每轮时间判断可行性

取 16 卡稳态后各路平均每轮耗时 `t1,t2,t4`，它们包括 rollout、检索等待、更新、同步及摊销 checkpoint 时间。单 seed 五路墙钟：

\[
T=I(t_1+t_2+t_4)+T_{\rm all\ eval}+T_{\rm init}+T_{\rm restart}.
\]

共享 16 卡时，三路按顺序执行；不假设三条任务都各拿 16 卡并行。训练阶段与评测共用资源也要记入墙钟。24/48/72 小时对应的理想 16 卡预算分别为 384/768/1152 reserved GPU-hours，排队时间另记。

**512 轮×三路**，假设为初始化、评测和重启预留以下时间，则三路平均每轮最多为：

| 总周期 | 非训练预留 | 平均单轮上限 | 解释 |
|---|---:|---:|---|
| 24h | 6h | 42.2s | 需要很好的实测吞吐，不能先承诺 |
| 48h | 8h | 93.8s | 推荐以此作为第一版验收目标 |
| 72h | 10h | 145.3s | 吞吐较慢时仍有机会完成单 seed 闭环 |

预留只是规划值，必须用 eval pilot 和实际初始化时间替换。若每路均为 90s/轮：三路 512 轮约 38.4h，另加评测等开销；三路 2500 轮约 187.5h，显然超过 72h。

单独一条 2500 轮任务，在扣除所有非训练时间前，24/48/72h 所需单轮上限分别为 34.6/69.1/103.7s。不能把“单路三天可跑完”当成“五路完整三天可跑完”。

09 中 A1“35 轮约 1h”、A2 r17“约 146 轮/3.6h”只提供 32 卡粗略量级，包含不明启动/重启开销。没有 16 卡 profile 前，不机械按 0.5 或 2 倍换算。

### 3.3 推荐分层实验包

| 档位 | 预算与起点 | 评测 | 产出用途 |
|---|---|---|---|
| recovery-diagnostic | 已有 A2-500，不训练 | 先 128–256 题诊断，再跑原 2000 题清单 | 判断已有成本是否兑现收益，独立于新五路任务 |
| smoke64 | Q=2,G=4，4–8 轮，独立临时目录 | 32 题；不作研究结论 | 梯度、同步、mask、保存恢复、OOM |
| fast512（默认） | A1/A2/A4 各 512 轮，Q8G8，共同起点，1 seed | 固定 dev 曲线+最终固定 held-out | 目标 48h，允许 72h；用于迭代与机制筛选 |
| evidence1024 | 同一协议延长到 1024 轮 | 复用同一 dev；冻结选择规则 | 短训信号不足时延长，另记实验批次 |
| long2500 | 当前 2 epochs 计划 | 中途预算点及最终 2000 题 | 长程收敛与最终比较，不阻塞首轮诊断 |
| paper-confirm | 锁定方案后至少 3 seeds；主预算预注册 | 固定同分布+跨分布；再做规模扩展 | 支撑正式论断，多个 1–3 天批次累计完成 |

512 轮是**时间预算选择，不是已知充分训练量**。若 512 轮组内信号或 held-out 改善仍弱，应标记“短预算未检出收益”，不能宣称 joint 无效。确认实验的固定预算应在独立 pilot 后确定。

## 4. 16 卡资源与模型容量配置

### 4.1 先补齐必须从实际工程读取的字段

09 明确 S1 是 Qwen3.5-0.8B 的 FP32 训练路径，但没有完整给出 S2 型号、adapter 配置和 GPU 放置。原设计推荐 0.8B+9B，**不能把推荐当作当前确已部署 9B 的证据**。下表未读出前，doctor 应阻止正式运行：

| 字段 | 获取来源 | 处理原则 |
|---|---|---|
| S1/S2 精确底座与 revision | init pair、模型 config、resolved.yaml | 记录 architecture 与 weights hash |
| 旧 adapter 合并/新增 RL adapter 关系 | prepare_init 与 PEFT config | 关闭 RL adapter 后必须回到真实 S1₀/S2₀ |
| 实际 trainable 参数 | named_parameters 和 optimizer param groups | 保存名称、形状、数量；确认是否确实只训练 adapter |
| LoRA rank/alpha/targets | adapter_config.json | 续训完全继承；新训统一锁定 |
| 当前 actor/rollout 拓扑 | 启动器与 worker registry | 先保留可运行实现，再修改资源映射 |
| GPU 型号、显存、互联 | doctor / nvidia-smi / NCCL smoke | 16×80GB 与 16×141GB 分开估算，不等价 |
| 训练损失与 batch | 实际 losses/loop/resolved config | 原设计规格需与已部署实现核对 |

下文资源表以 **S1≈0.8B、S2≈9B、16×80GB 或更大、LoRA、BF16 S2**作为容量试跑起点。若实际 S2 为 27B，使用 §4.4 的独立容量分支，不能硬套单卡方案。

### 4.2 优先评估现有两卡执行单元能否缩到 8 组

09 提到 GPU0 的 vLLM EngineCore 与 GPU1 的主进程，可以据此检查现有布局；这**不是已证明所有角色都按下表部署**。建议目标布局：

| 节点 | 本地 GPU 对 | rollout 卡 | learner/decision 卡 |
|---|---|---|---|
| node0 | (0,1),(2,3),(4,5),(6,7) | 偶数 GPU：S2 vLLM，TP=1 | 奇数 GPU：S1 worker；按 arm 加载 S2 actor |
| node1 | 同上 4 对 | 同上 | 同上 |

目标为 8 个 rollout replicas、8 个 learner ranks；64 episodes/outer iteration，每个执行单元可承担某一问题的 8 条轨迹。**Q=8 是全局数，不是每 rank 8 题。**若每 rank 错配 Q8，采集量会扩大 8 倍。

A1 learner 卡加载可训练 S1；A2 learner 卡需要冻结 S1 与可训练 S2；A4 要处理双方更新。若两模型共驻同卡，A4 先采用 S1/S2 顺序 backward，减少峰值；两者完成后按协调器规则 step。S2 rollout 卡上不同时塞另一套训练模型。

此布局的前提：S2 actor 能在单卡 token microbatch 下通过长输入反向，训练副本已有或能以小改动实现一致梯度聚合；A4 共驻显存也通过验证。**若当前工程不是 DDP，不直接设置 WORLD_SIZE=8 就开跑。**先确认更新是中央聚合、参数服务器还是 DDP；重复聚合会把梯度算错。

### 4.3 共驻不成立时的 16 卡拆分布局

若 A4 在 learner 卡上仍超显存，采用一个独立命名的布局，先 smoke 再比较吞吐：

| 节点 | GPU | 角色 | 并行建议 |
|---|---|---|---|
| node0 | 0–7 | S2 rollout | 9B 时优先 8 个 TP1 engines |
| node1 | 0–3 | S1 推理与 LoRA learner | 4 个副本，更新时 DP4 |
| node1 | 4–7 | S2 actor | 先评估 DP4 单卡 fit；不 fit 时复用现有已支持的 FSDP4 |

S1 rollout 与 update 分阶段使用同一组 S1 workers；S2 actor 与 vLLM 分离，避免反复 sleep/wake。A4 双方在不同 GPU 上可同时 backward，再做 pair publication barrier。只迁移 adapter/必要状态，不每轮重建完整模型。

这是**容量后备设计**，需要现有框架桥接、RPC 与同步支持；不能为了赶两天周期先重写一套分布式训练系统。优先完成选择性 logits 和现有布局 profile，再决定是否需要它。

### 4.4 若实际 S2 是 27B

27B BF16 仅参数就约 54GB（十进制估算），还未计激活、GDN 状态、KV、优化器、临时 buffer。LoRA 只减少可训练参数和 optimizer 状态，不消除底座与激活。

- 不保证 80GB 单卡同时容纳 27B actor 和 S1。
- rollout 先评估节点内 TP2：node0 8 卡形成 4 个 engine；actor 使用 node1 的 4 卡已验证分片，S1 用另 4 卡。64 episodes 在 4 engines 中排队，保持 Q/G 不变。
- 该分支只有模型/后端支持相应并行与 LoRA 时成立；否则先用单独的新协议完成 0.8B+9B 主分析，27B 留作规模验证。更换模型不能标成“27B 原任务等价加速”。
- 27B 的吞吐目标独立 profile，不沿用 9B 的 48h 预测。

## 5. 修改前的性能基线与日志

### 5.1 用 10–20 轮真实 profile 定位，而不是只看 GPU 利用率

先用 2–3 轮 warm-up，不计入稳态；计时 10–20 轮，保存 raw JSONL；有时间再做 2 小时稳定性运行。GPU kernel 计时用 CUDA events，阶段墙钟在自然边界同步；不要每个算子都 `cuda.synchronize()` 污染结果。长轨迹尾部单独报告 P95，均值用于总时长预算。

每轮至少输出：

```json
{
  "outer_iter": 1,
  "pair_before": ["s1-0", "s2-0"],
  "global_questions": 8,
  "episodes_committed": 64,
  "time_s": {
    "rollout_critical_path": null,
    "s1_service_busy": null,
    "s2_generation_busy": null,
    "retrieval_wait_sum": null,
    "s1_update": null,
    "s2_update": null,
    "pair_sync": null,
    "checkpoint": null,
    "outer_wall": null
  },
  "tokens": {
    "s1_forward_input": null,
    "s1_backward_input": null,
    "s2_prompt": null,
    "s2_generated": null,
    "s2_backward": null,
    "padded_backward": null
  },
  "signal": {
    "mean_em": null,
    "format_ok_rate": null,
    "reward_var_positive_group_fraction": null,
    "s1_policy_grad_nonzero": null,
    "s2_policy_grad_nonzero": null
  }
}
```

`null` 均为待实测，不能填模拟性能。异步检索与模型忙时可能重叠，**分项之和不一定等于 outer_wall**。对并发阶段既记忙时之和，也记 critical path。按角色/进程记录 peak allocated、reserved、设备总已用显存以及 allocator retries/OOM。

### 5.2 瓶颈决定改造顺序

| profile 结果 | 首选改造 | 验证方式 |
|---|---|---|
| S1 update 高、词表张量大、频繁清 cache | §6 只算决策位置/合法标签；分桶 | 同离线 batch logits 与梯度等价，显存和时长下降 |
| S2 rollout 占主要墙钟 | §8 异步采集、合并请求、复用常驻 engines | 同解码协议下 episodes/s 与尾延迟 |
| S2 update 主要耗时且 padding 大 | token microbatch、局部长度分桶、验证过的 fused logprob | loss 分母与训练 token ownership 不变 |
| GPU 空闲、检索或 Python 主循环串行 | 检索异步、CPU 线程池、批量 S1 RPC | critical path 下降；随机采样可复现 |
| 初始化/重启耗时大 | 镜像、预分发模型与索引、增量 checkpoint | 冷启动与恢复墙钟，不只稳态 token/s |
| 同步耗时大 | 仅发 RL adapter、减少落盘与完整 merge | 新旧版本正确，发布耗时下降 |

Amdahl 约束：若 S1 update 只占端到端 20%，即便把它无限加速，总体上限也只有 1.25×。如果 70% 时间是 S2 rollout，修 S1 可以解决 OOM，却不会单独把四天变成一天。

## 6. S1 代码改造：先消除全序列词表输出

### 6.1 为什么 chunk 方案只能作为兜底

09 给出的 V=151,936、L≤2048、FP32 下：

\[
M_{\rm logits}=B\times L\times V\times 4\ {m bytes}.
\]

| B | L | 单 logits 张量约占用（GiB） |
|---:|---:|---:|
| 4 | 2048 | 4.64 |
| 8 | 2048 | 9.27 |
| 96 | 2048 | 111.3 |
| 192 | 2048 | 222.6 |

这还没有计梯度、临时计算和 backbone 激活。S1 实际只需要每条输入的一个决策位置、约 2 个合法标签 logits。先计算 `[B,L,V]` 再取最后一行或做 `gather`，不会省掉已经生成的大张量。

### 6.2 R1：最小改动——LM head 之前只选决策位置

优先检查当前实际模型 forward 是否支持 `logits_to_keep`，以及 PEFT wrapper 是否传透该参数。Qwen3.5 当前官方接口有这一参数，但不能据此认定服务器锁定版本也支持。[R1]

若使用经验证的 left padding，且每条输入的最后物理位置确实是最后有效 token，可采用以下接口：

```python
# 项目示意；模型类/多模态 wrapper 由 loader 适配。
def last_position_option_logp(model, batch, option_ids, temperature):
    assert bool(batch["attention_mask"][:, -1].all())
    assert float(temperature) > 0
    out = model(
        input_ids=batch["input_ids"],
        attention_mask=batch["attention_mask"],
        use_cache=False,
        output_hidden_states=False,
        return_dict=True,
        logits_to_keep=1,
    )
    assert out.logits.shape[1] == 1
    selected = out.logits[:, 0, :].index_select(-1, option_ids).float()
    return (selected / temperature).log_softmax(-1)
```

此处把 head 输出从 `[B,L,V]` 变成 `[B,1,V]`。例如 B=4、FP32 的 logits 约 2.32MiB，**这是该张量的缩减，不代表总显存或整步时长也缩减 2048 倍**。backbone 仍要读取完整输入，反向所需激活仍然存在。

不能对右 padding 直接调用 `logits_to_keep=1`，那会读取 PAD 的位置。替代方案：在模型适配层获得经过正确 final norm 的文本 `last_hidden_state`，按 attention mask 计算每行最后有效索引，再调用 head。索引不能统一写成 `attention_mask.sum(-1)-1`，因为它只适用于右 padding。

```python
def last_valid_position(attention_mask):
    assert bool(attention_mask.bool().any(-1).all())
    pos = torch.arange(attention_mask.shape[1], device=attention_mask.device)
    return pos.expand_as(attention_mask).masked_fill(
        ~attention_mask.bool(), -1
    ).max(-1).values
```

对 GDN/混合注意力模型，左右 padding、position IDs 与状态 reset 必须用真实模型验收。若已锁定实现对 left padding 不等价，保持旧 padding，采用 backbone gather 路径；不要用一个断言掩盖模型语义错误。

**禁止**用 `output_hidden_states=True` 返回所有层后在外面随便选一层；这可能增加显存，并遗漏最终归一化/文本包装逻辑。适配器只输出需要的最终文本状态，保留完整 autograd。

### 6.3 R2：可选进一步优化——只投影合法选项

当输出头是已验证的普通 `nn.Linear`、没有 head LoRA / 量化 wrapper / 额外变换时：

```python
import torch
import torch.nn.functional as F

def selected_linear_logits(h_last, lm_head, option_ids):
    # h_last: [B, hidden]，来自有梯度的 backbone。
    # 不要在此函数外对 backbone 使用 no_grad/inference_mode。
    if type(lm_head) is not torch.nn.Linear:
        raise TypeError("需要模型适配器处理非普通输出头")
    w = lm_head.weight.index_select(0, option_ids)
    b = None if lm_head.bias is None else lm_head.bias.index_select(0, option_ids)
    return F.linear(h_last, w, b)
```

合法集内归一化满足：

\[
\pi_1(a\mid x)=\operatorname{softmax}_{a\in\mathcal V_d}
\left(z_a/(T_{\rm cal,d}T_{\rm sample})\right).
\]

线性输出先选词表行与先完整投影再选列在实数算术下等价。[R2]保留张量索引的梯度关系，不能 `detach` hidden states、权重或复制成不连图的新 Parameter。head 冻结也不妨碍梯度经 head 回传到 backbone LoRA。

如 head 带 LoRA，直接切 `base_layer.weight` 会丢掉 adapter 分支；如存在 logit scaling/softcap/bias，须保留实际完整变换。未支持时回退 R1，而不是静默少算一部分模型。不同 `decision_type` 按实际合法 token 列表分别处理，保持原标签映射及固定校准温度。

R1 已解决主要词表显存问题；**R2 是增量优化，不能让复杂的 head 改造延误首轮可运行方案**。

### 6.4 正确性验收

用 32–128 条真实 relevance/sufficiency 输入，包含空历史、最长输入和不同 padding：

1. 固定 FP32、eval 模式（仍允许梯度）、关闭 dropout，用旧完整路径与新路径比较合法 logits、logprobs、选项概率、loss。
2. 相同 old_logp、advantage、固定分母和 batch 切分下，比较所有 trainable 参数梯度与一次 optimizer step 的参数 delta。
3. FP32 同后端可从 `atol=1e-4, rtol=1e-4` 开始定位；近零梯度另看绝对误差。阈值需由数值分布和核实现确认，不能随意放宽到掩盖位置错误。
4. 报告最大值、P99 误差与超差输入；检查动作 argmax 是否只在接近 tie 时变化。
5. 再做两小时真实训练稳定性，确认不是“前 2 轮不 OOM”就宣称修复完成。

### 6.5 precision 与 allocator 的改造顺序

默认先 **FP32 + R1** 保留当前概率路径。R1 稳定后把 BF16 作为单独工程候选：backbone BF16/经验证 autocast，LoRA/optimizer 状态按现有框架正确维护；合法 logits、log-softmax、ratio、reward/advantage 使用 FP32。GDN 的具体算子可能有 FP32 累积或 dtype 要求，不全局强制 cast。[R3]

BF16 必须同时改变 S1 rollout 与 replay 的计算路径并核对 logprob；不能 rollout FP32、update BF16 却假设行为概率完全一致。所有待比较训练路线使用相同精度协议；历史结果保留其原标签。

- 保留当前已验证的 `expandable_segments:True` 作为 allocator 候选，按训练进程设置；不要全局污染 vLLM 子进程的环境。
- `empty_cache()` 释放未使用 cache，不释放仍被引用的 tensor，不是解决大 logits 的根治方法。[R3]
- R1 通过后先保留当前 chunk=4，建立新稳态；随后逐级增加 token budget，并把逐 chunk 清 cache 改为“阶段边界/allocator 重试时触发”的候选，比较峰值和吞吐。
- 不直接删除已验证兜底；2 小时稳定性通过后再锁定新策略。

## 7. loss 与 microbatch：减卡后保持同一个训练问题

### 7.1 明确 global batch、optimizer batch 与显存切分

原设计为每轮 64 episodes、4 个 optimizer minibatches、每个 16 episodes、一轮 PPO pass。**须核对当前实际工程是否相同**，再作为新训练默认。三个量要分开：

| 名称 | 默认 | 变化的意义 |
|---|---:|---|
| outer questions × group | 8×8=64 episodes | 决定采样与 group advantage |
| optimizer minibatch | 全局 16 episodes | 每轮至多 4 次 optimizer 更新机会 |
| forward/backward microbatch | 按角色 token budget | 只影响显存与执行切分，不重新计算 advantage |

把 optimizer minibatch 从 16 改成 64 会把每轮更新次数从 4 降为 1，不是纯工程加速。把四个 microbatch 各自 `.mean()` 再相加也不等价，尤其当长度和事件数不同时。

### 7.2 保留固定 episode/horizon 分母

若当前实现确实采用原设计固定尺度，应继续：

\[
L_k=\frac{1}{B_{\rm opt}H_k}\sum_{i,e}\ell^{(k)}_{i,e},\quad
H_1=36,\ H_2=8192,\ B_{\rm opt}=16.
\]

S1 每个实际采样动作、S2 每个实际生成 token 只出现一次。query 与 final 的 thinking/输出均按既定 ownership 参与 S2 loss；检索文档、prompt 和上轮输出作为当前 prompt 的部分均不再次作目标。外部强制 STOP、fallback KEEP 不制造策略动作。

TRL 等框架提供多种聚合和 reward scaling，但其默认会随版本变化，不能用名称相近的默认 loss 替换当前公式。[R4]如实际工程采用不同公式，先记录事实并做离线梯度对照，再决定是否修复；修复导致训练目标变化时重标协议。

### 7.3 DDP 平均的缩放

若每个 rank 只持有局部事件，且 **DDP 对梯度做 world_size=P 的平均**，局部 loss 应按以下量反向：

\[
L_{k,r}=\frac{P}{B_{\rm opt}H_k}\sum_{(i,e)\in r}\ell^{(k)}_{i,e}.
\]

平均后才是全局所需梯度。若框架已补偿、使用求和聚合或本就分发全局 batch，不再额外乘 P。当前工程必须给出唯一的 `distributed_reduction` 所有者，避免同一梯度重复 all-reduce 或重复除卡数。[R5]

```python
# 单个 optimizer minibatch 内的示意，不是现有框架原生接口。
optimizer.zero_grad(set_to_none=True)
scale = reduction_factor / (global_optimizer_episodes * fixed_horizon)
for micro in local_event_microbatches:
    terms = clipped_surrogate_terms(micro)  # old/advantage 已 detach
    loss = terms.float().sum() * scale
    loss.backward()
# 由已明确的框架完成梯度聚合；随后只 clip/step 一次。
finish_gradient_reduction()
clip_grad_norm_and_step_once()
```

GDN/LoRA 的不同角色可能有不同 process group，应分别读取 P，不把 rollout replicas 数当作 learner world size。

### 7.4 长度分桶限制在 optimizer minibatch 内

- 先按统一 episode order 切出固定 16 episodes 的 optimizer minibatch，再在其内部对 event/call rows 排序、分桶和 microbatch。
- 不为了少 padding 把不同 optimizer minibatches 的样本重新全局排序，否则改变更新顺序和 PPO ratio 演化。
- S1 token microbatch 起步 `max_rows=4,max_padded_tokens=8192`，R1 稳定后候选 `max_rows=8/16,max_padded_tokens=16384/32768`；这些是试跑值，不是显存保证。
- S2 每卡起步最多 1 条 call row，`max_padded_tokens=24576` 只是 admission ceiling，不意味着这个峰值一定 fit。若 24k 长调用反向不 fit，用已支持的 activation checkpointing/分片；不能在工程中偷偷截成 8k。
- 不支持 varlen/sequence packing 的 GDN 后端，不启用 packing。支持时也要验证独立样本间递归状态 reset，不能把两个 episode 拼成一条状态流。

8 个 learner ranks、Bopt=16 时，按 episodes 均分可每 rank 2 episodes；每个 episode 的多个 call rows 仍可能需要多个 microbatches。若某 rank 没有有效 S1 事件，仍需与其他 ranks 保持相同 collective 顺序；可用框架支持的空梯度占位或显式梯度汇总，不能一边 return 另一边等待 NCCL。

各rank的microbatch数量也可能不同。若直接用DDP，每次backward默认可能触发collective，不能任由各rank以不同次数同步。使用现有框架支持的梯度累积路径，或在正确覆盖forward/backward的`no_sync`范围内累积，再以一致的同步边界归约；手工梯度汇总则对同一有序LoRA参数集合执行一次归约。具体实现需验证unused参数与空rank，不能同时使用DDP自动归约和手工再次归约。所有grad clipping都在全局梯度形成后执行。

### 7.5 零 advantage 与零梯度

同题组内 reward 相等时，advantage=0。若 KL/entropy 等附加损失均为 0，可以跳过该组对更新的 forward/backward，但保留完整 rollout、reward 与预算，固定分母仍按原 16 episodes 计算。不能重采到“有差异组”为止，或改用剩余 active episodes 重新除分母。

若整个 optimizer minibatch 的某角色无有效梯度，该角色不 step、不推进 scheduler；记录一次 scheduled opportunity。否则 Adam 动量即使在零当前梯度下也可能改变参数。该规则三路统一；若启用了非零 KL/entropy，不能仅根据 advantage=0 决定跳过。

多卡验收使用同一离线 batch 比较 1/2/8 ranks、不同 microbatch 切法和不均匀事件数，核对梯度与 optimizer delta。需要的是能发现减卡后尺度错误的测试，而不是新增大量镜像实现的单元测试。

## 8. rollout 与 S2 更新：提高并发但保留 on-policy 边界

### 8.1 在同一 pair 内异步执行

当前一轮固定 `(s1_version,s2_version)`，收齐 Q×G 的完整轨迹后才更新。可以并发 query 生成、BM25 请求、S1 决策和 final 生成；不能让某一组先完成、更新了 S2，再用新 S2 继续同轮剩余轨迹。

```python
# 项目协调器示意。
pair = await pin_current_pair()
tasks = make_fixed_question_groups(q=8, g=8, pair=pair)
traces = await run_with_bounded_concurrency(tasks, engines, s1_service)
assert_complete_groups(traces, expected_pair=pair)
reward_and_attach_question_advantages(traces)
await update_enabled_roles(traces)  # 只消费这一轮，不重算分组
await publish_pair_and_wait_all_replicas_ack()
```

- episode 的随机数根据 `seed,task_id,presentation_index,rollout_index,role,event_index` 派生，不按异步完成先后从一个共享 RNG 抽样。
- S1 使用正确设备上的 generator。09 的 `device.type` 修复还需在多 GPU 情况确认 generator 绑定实际 tensor device；优先 `torch.Generator(device=logp.device)`，并验证锁定 PyTorch 的行为。
- 每个 S2 请求带唯一 request_id、pair version、temperature、token budget、sampling seed；timeout/cancel 要能追溯。
- 先把同一 pair 的并发做足，不引入跨版本 replay buffer、actor lag 或一边训练一边生成的新算法问题。

### 8.2 S1 服务批处理与 CPU 开销

S1 relevance 的候选文档判断可以合批；sufficiency 判断依赖保留后的证据，保持顺序依赖。服务端先按 `decision_type,calibration_id,policy_version` 分队列，再按 token budget 合批。

建议起点：`batch_wait_ms=2`、`max_wait_ms=5`、`max_rows=16`、`max_padded_tokens=32768`。与 update 的 microbatch 分开配置，服务端是 no-grad forward。达到 token ceiling 或等待上限即发 batch，不等待凑满 16 行。

缓存实际 tokenizer 输出，键为模板 hash、原始文本、tokenizer revision、裁剪规则；限制 RAM 占用并记录命中率。不要在 RPC 间传大量重复 JSON 历史；传 doc IDs / token arrays 或去重的不可变对象。Trace 仍须能还原**实际输入 token IDs**，不能只保存事后重建模板。

### 8.3 vLLM 起始参数

以 09 提及的 vLLM 0.19.1 对应版本文档核对字段，不直接抄当前 latest。以下是 9B、独占 rollout GPU、同协议下的性能试跑起点。[R6]

| 参数 | 起始值 | 调整规则 |
|---|---:|---|
| tensor_parallel_size | 1 | 9B 单卡先 profile；27B 分支另设 TP2 |
| dtype | bfloat16 | 继承实际模型支持；FP8 另作部署验证 |
| gpu_memory_utilization | 0.80 | 通过长调用后试 0.85；显式保留临时与同步空间 |
| max_num_seqs | 16 | 看实际在途数，Q8G8/8 engines 可能每 engine 只有 8 条轨迹 |
| max_num_batched_tokens | 8192 | 压测后试 16384；它是调度 token 上限，不是 episode 生成上限 |
| enable_chunked_prefill | true（兼容时） | 模型/版本 smoke 不支持则显式记录关闭 |
| enable_prefix_caching | true（正确失效时） | 必须确认混合注意力、LoRA 与更新失效支持；否则先关 |
| enforce_eager | smoke=true | 稳定后单独测试 false；比较 graph 显存与吞吐 |
| max_model_len | 24576 的容量候选 | 必须由实际 prompt+本次输出预算上界推导，不等于改变旧协议 |

原设计 `max_s2_context_tokens=16384` 的实际含义需要查部署代码：若它指 prompt 上限，8k 输出最坏需要 engine 容量 24576；若它已经指总上下文，不能再默认多放 8192 token。**engine 容量、prompt 裁剪上限、单次输出上限、episode 总生成预算是四个不同约束，分别断言。**

主线保留原协议的每题总生成 ≤8192、query 每次 ≤1024、final 至少预留 1024、search≤6、top-5/max-keep-3、S1 输入≤2048。若实际已部署值不同，兼容续训先继承实际值；新实验统一定值后重标协议。

### 8.4 不靠静默缩短思考获得“等价加速”

先做请求并发、批处理和常驻进程。若仍无法满足时间，可以另建 `short4096` 性能实验：episode 生成 4096、query≤512、final 预留1024；但它改变了任务预算与截断率，必须让全部路线使用相同设置，重跑 A0，并单独报告。固定损失 H2 是否保持8192或改为4096也要预注册，不能由 output cap 自动隐式改变。

默认不把 G8 改 G2/G4。只考虑独立二值正确性时，有胜有负组的近似概率为：

\[
P_{\rm mixed}=1-p^G-(1-p)^G.
\]

| 假设单轨迹成功率 p | G=2 | G=4 | G=8 |
|---:|---:|---:|---:|
| 0.089 | 16.2% | 31.1% | 52.6% |
| 0.273 | 39.7% | 71.5% | 92.2% |

这只是独立同分布伯努利近似，不是根据 A0 greedy 分数推断真实训练概率；三档奖励、同题难度与轨迹相关性都会改变它。它说明低成功率时减小 G 可能明显减少学习信号，应依据实际 group 方差决定，而非只按 GPU 数减半。

### 8.5 S2 更新只优化正确的生成 token

- 每次 query/final 调用保留原始 prompt、generated IDs、行为 logprobs、stop reason、mask 与版本。
- 不只训练最终答案 token，否则学习不到 query；不把工具返回文本算作自生成目标。
- 全词表归一化对 S2 仍然必要，**不能把 S1 的“两标签 softmax”推广到 S2 只算已采样 token logits**。
- 若 S2 也因 `[B,L,V]` 物化而慢，优先用锁定框架已验证的 fused linear/logprob 或分块词表归一化实现，同时核对精确梯度。只在 forward 后 gather 已选 token 不会省掉完整 logits。
- 不把长调用直接沿序列切开后独立前向：那会丢失跨片上下文/GDN 状态。允许框架正确的 activation checkpointing、分片或保持完整上下文的已验证分块算法。

主线一轮 PPO pass、clip=0.2、KL=0、entropy bonus=0；学习率和损失尺度先继承。新训 pilot 候选为 S1 `2e-6`、S2 `1e-6`；它们来自原设计的保守起点，不是当前最优实测值。若 S1 的固定 H1 导致更新过小，先看梯度/adapter delta/行为 KL，再在独立 dev pilot 统一调整，不直接给 A4 更高学习率。

### 8.6 old/new 与 pair 发布

S1 合法概率含 `T_cal × T_sample`；S2 主线优先 temperature=1、top_p=1、禁用 top-k、repetition penalty=1，以减少处理后采样分布的不一致。当前续训先继承已部署设置，若不同不能静默覆盖。

首次更新前使用同权重重放，检查 ratio≈1。S2 BF16 跨 vLLM/训练后端误差单独量化，不把重算值覆盖行为值。先核查模板、EOS、LoRA版本和概率变换；必要的 importance correction 使用现有框架已支持实现，统一启用并记录，不能临时发明一套未验证修正。

每轮只同步新增 RL adapter，所有 rollout replicas ACK 后发布新 pair。需要完整 merge 的离线评测在**复制的评测目录**执行，按现有已验证 merge 流程验证；不要每个 optimizer step merge 完整底座，也不要在训练模型上反复 merge/unmerge。

更新了任何 adapter 时，旧 prefix/KV/GDN 状态不能继续被新权重请求复用。缓存键需包含真实 adapter/version 身份，并在更新边界使用锁定后端支持的失效机制；未验证前关闭跨更新 prefix cache。仅改一个前端版本字符串不一定能让后端 cache 真正失效。

## 9. 检索与失败处理

### 9.1 BM25 本地化与精确缓存

每节点一个受控检索服务或共享已验证服务，启动时一次性加载固定索引，不每个 episode 重建。CPU 线程池、请求并发和 tokenization worker 数由节点核心数/RAM实测决定，防止 8 workers 各开大线程池产生过度订阅。

缓存键至少包含：原始 query（或检索器实际执行的确定性规范化结果）、top_k、corpus revision、index revision、tokenizer/retriever version、filter 配置。返回同一有序文档列表，固定 tie-breaking。不要用语义近似缓存改变检索结果。

空结果是合法结果，应缓存并记录；超时/连接失败不是空结果。保留 09 已修的 `dec_batch=[]` 守卫：跳过空 relevance batch，保持当前 `controller_keep([])` 和后续 controller 的既定语义，不能顺手改成强制 STOP 或伪造一个文档。

### 9.2 两类失败分开

| 事件 | 训练处理 | 成本与日志 |
|---|---|---|
| 模型格式错、答错、到生成上限 | 合法失败轨迹，参与同题 group | 保留全部生成与已采样动作 |
| 正常空检索 | 合法环境状态，按现有控制器继续 | `empty_retrieval` 与后续行为可审计 |
| BM25 超时、GPU故障、RPC断开 | 限次恢复；无法恢复时本轮不提交更新 | 所有尝试消耗计入基础设施账 |
| 节点/训练中途被杀 | 从最近完整 pair 重跑未提交部分 | 不根据日志进度跳过数据 |

基础设施失败的补采规则预先固定。可以保留同 pair 下其他已完成轨迹并重试坏请求，但必须证明权重未变、请求幂等且没有选择性丢弃模型失败。若做不到，整组/整轮回滚。重试上限到达后写明确 failure，不能无限重采直到答案正确。

## 10. checkpoint、平台回收与 DONE 合约

### 10.1 保存粒度按时间上限控制

当前 every100 在 90s/轮时可能损失 2.5h。建议：**每 25 轮或距上次完整提交 900 秒，先到者在 outer boundary 保存**；首次训练完成 iter1/5/10 额外保存，避免 A1 再次在首个 100 前全部丢失。计时阈值遇单轮过长时会超出 900s 一个 outer iteration，应如实记录。

只有可恢复全状态的 checkpoint 才计入保护周期，单独保存 adapter weights 不能代替 optimizer/RNG/data cursor。测量完整保存开销，目标摊销≤约3%；若磁盘太慢，先做 adapter/状态去重、仅写变化数据，不能只为漂亮吞吐把保护周期拉回数小时。

保留最近 3 个完整恢复点，加固定预算 milestones（128/256/512/1024/2500）与需评测的历史500。冻结侧引用共同起点，不每次复制底座。按 quota 计算新增状态、临时双份写入和 trace 的峰值空间。

### 10.2 原子 pair 保存

建议 `pair_<iter>.tmp.<run_uuid>` → 写双方 adapter/optimizer/scheduler/RNG/cursor、每个 shard 的大小与 hash → 所有角色 ACK → 写 committed manifest → 原子发布为不可变 pair → 更新 latest 指针。不同文件系统或对象存储不保证 POSIX rename 时，使用其等价的 commit marker/条件写协议。

manifest 至少包含：

```json
{
  "status": "committed",
  "run_uuid": "GENERATED_AT_RUNTIME",
  "arm": "joint",
  "protocol_hash": "RESOLVED_AT_RUNTIME",
  "outer_iter": 500,
  "next_outer_iter": 501,
  "global_question_presentations": 4000,
  "s1_version": "READ_ACTUAL_STATE",
  "s2_version": "READ_ACTUAL_STATE",
  "s1_optimizer_steps": "READ_ACTUAL_STATE",
  "s2_optimizer_steps": "READ_ACTUAL_STATE",
  "world_size_at_save": "READ_ACTUAL_STATE",
  "relative_state_paths": {},
  "data_state": "relative/path",
  "rng_state": "relative/path",
  "budget_state": "relative/path",
  "files_sha256": {}
}
```

以上 `READ_*` 是 schema 说明，实际 manifest 不可留占位值。新版本优先使用相对路径；迁移旧绝对路径时解析 manifest，只修改已声明的路径字段并重新校验，不对整个 JSON 文本全局字符串替换。双角色任一未完成就不能发布 pair；恢复时忽略 `.tmp` 与半提交目录。

同一个 OUT 只允许一个 writer；每次提交创建唯一 run_uuid，入口检查 job/OUT/target/protocol diff 与 writer 锁。新作业名不等于安全隔离，不能让两个 job 同时推进同一输出目录。

### 10.3 把“平台 success”与“完成实验”分开

`DONE.json` 只由协调器在目标轮次完成、最终 pair 持久化后写出，包含 target_iter、last_committed_iter、protocol_hash、final_pair_hash、完成时间和预算汇总。另写 `EVAL_DONE.json` 表示预定评测完成。

验收需要：

- final committed iter 等于预定 target；pair 文件、状态与 hash 完整。
- 训练日志按 run lineage 去重后，覆盖从初始到 target 的**唯一有效 outer iterations**；续训目录可能只存后缀日志，不能机械要求当前文件恰好 target 行。
- 重试和回滚段保留在 attempt ledger，不当成新的有效训练进度。
- `DONE.json` 与 final manifest 一致，不能在 shell 的无条件 `finally/trap` 中写 DONE。
- 任一 worker 失败向 coordinator 传播并停止提交；entry 保留正确退出码，禁止 `|| true` 抹去失败。

### 10.4 平台时限的处理

09 两次约 19150s 被杀提示可能存在约 5.3h 的固定回收，但尚未确证规则。记录 `start/heartbeat/last_commit/kill` 时间，与调度事件一同留证。优先使用 16 卡减小调度门槛和更密 checkpoint。

如果后续证据确认固定时限，可把 job 切成约4h的安全段，在时间预算前一个 outer boundary 保存退出；下一段显式恢复。是否自动重提取决于平台支持与配额规则，不能保证自动续跑，也不应反复高频提交抢占。排队时长和 running 时长分别计量。

### 10.5 降卡恢复验收

先用复制的 iter500 做只读验证与一次短续训：加载8 learner ranks、比对adapter hash/optimizer张量/游标，固定输入检查概率，跑2轮，完整保存，再从新点重启1轮。32卡保存的分片状态须通过现有官方框架的重分片功能或经验证转换工具加载，禁止手工丢分片凑数。

无跨 world-size RNG 映射时，记录新的 execution revision 和派生随机数规则；从 501 合法继续，但不宣称逐 bit 重现。若 optimizer 状态无法转换，保留原 long run 等32卡窗口，16卡从统一起点执行新的 fast512；不要用 adapter-only warm start冒充续训。

## 11. 依赖、入口与启动时间

09 记录 torch2.10.0、Triton pin 与 fla backward 的冲突，以及 `--no-deps` override 后局部跑通。这证明当前部署有一个可运行路径，**不证明“训练不用 torch.compile，所以 torch 对 Triton 的约束完全无效”**；Triton 可能被其他内核或依赖间接使用。

推荐顺序：

1. 从真正完成 A1 update 和 A2 稳定训练的环境导出镜像 digest、wheel/hash、`pip freeze`、CUDA/driver、GPU型号、项目 commit，保留该已知可运行基线。
2. 增加 `doctor`：版本、import、S1 forward/backward、S2 vLLM rollout、S2 update、adapter同步、allocator、NCCL、save/load 各跑一次。
3. 若保留 override，doctor 把它标为显式兼容性例外并跑相应内核测试，不在每次启动重新求解依赖。
4. 在独立分支评估官方互相兼容的新组合，全部 smoke 通过后才替换镜像；不边跑论文对照边升级 main/latest。
5. rollout与trainer拆环境只在跨进程协议与实际后端支持时使用，不为了避开pip冲突临时复制一套不兼容API。

入口沿用 `scripts/cluster/cloudml_entry_dual_train.sh`，新加 profile/arm/target 解析和 dry-run。保留平台已验证规则：必须使用已有 `--tag`，不注入平台禁止自定义的 `PYTHONUNBUFFERED`；可在实际 Python 调用使用 `python -u`，但仍遵守当前平台校验。

初始化时只由一个准备进程负责模型/索引分发，其他 workers等待校验完成；每个节点把频繁读取的模型、tokenizer、BM25索引放本地快盘，provenance与checkpoint写可靠路径。减少下载、重复pip、重复编译带来的“每次被杀都重新交学费”。

## 12. 数据、评测与阶段退出条件

### 12.1 保持当前 10k 训练池，先建身份清单

不在本轮加速时顺手改变数据混合。实际训练来源、题目顺序、别名、去重、长度分布从当前 manifests读取；原设计建议的Hotpot+2Wiki不是已确认的数据事实。

每个样本保留task_id、dataset/source_id、question hash、答案别名、corpus_id。答案与supporting事实只进入reward/离线分析，不进模型prompt和运行时控制器。已有SearchJev初始化的预训练来源也应审计，不能只因新训练split不重叠就声称彻底没有污染。

建议新的开发集512题，从**实际训练来源中从未进入训练的分区**固定抽取；不能从已经用过的10k里临时抽512再声称held-out。若找不到额外题，另建数据revision并记录训练池变化。固定监控集256题作为dev子集，所有路线、预算点使用同一题单。

主held-out继续使用历史2000题清单，并保存各benchmark实际数量；材料没有给出精确构成，不能假定必为各1000题。MuSiQue若用作跨分布最终评测，则其final held-out不参与调参、early-stop或挑checkpoint。

### 12.2 评测分层，训练中不反复跑全量

| 时机 | 题单 | 用途/预算 |
|---|---|---|
| 新engine/模型初始化 | 固定32题 | 格式、检索、版本、merge是否正常 |
| A2-500首次诊断 | 128–256题 | 发现灾难性退化/评分问题；不能替代正式2000题 |
| 128/256/512预算点 | 固定dev监控256题 | 学习曲线、长度与成本变化；共同频率 |
| 每个预定最终预算 | 固定held-out2000题×五路 | 主表；A0能复用须hash与评测部署一致 |
| 锁定后确认 | 相同held-out与独立业务集 | 多seed、外部泛化、业务门槛 |

正式final checkpoint按预定训练预算选；若要best-dev，单独注册频率/指标/平局规则，不能测试集选最优。A3只组合相同预算点的A1/A2，不能穷举checkpoint笛卡尔积后挑最好。

五路每轮评测都是完整episode，而非G=8训练采样：主评测S1 argmax、S2 greedy；随机评测另设固定seeds。最多评测episodes数、生成token总量、并发、超时和重试预先计入周期。

### 12.3 评测墙钟先测出来

用至少64题、尽量覆盖两benchmark和长度分层的pilot，估计分benchmark均值及长尾，不只拿32个短题的速度外推。粗预算：

\[
T_{\rm eval}\approx\frac{N_{\rm episode}\times\bar t_{\rm episode}}{C_{\rm effective}}
+T_{\rm load/merge/warmup}.
\]

`C_effective`由实际并发吞吐反推，不等于max_num_seqs。两benchmark、多路共享检索服务时要看饱和情况。若五路2000题加监控超过预留8h，预算计算应直接减掉更多评测时间，而非省略慢路线或更换短题子集。

### 12.4 统一停止/延长规则

- smoke或离线重放发现概率、ownership、梯度、version错误：停止正式采集，修复后重跑受影响预算。
- 某路格式成功率、有效group比例异常：先检查配置/环境与采样，不基于结果为该路单独换reward或训练题。
- fast512到达预算：全部保存并评测，即使训练reward不好也不丢掉该路线。
- pilot显示未充分学习且资源允许：锁定后将所有比较路线延长至同一1024/2500预算；若只延长一条，明确是单路探索，不能继续当作同预算主表。
- 提前安全退出保存为PAUSED/FAILED，不写DONE；已commit进度照常可复用。

## 13. 参数配置：可交给实现者的默认规格

### 13.1 配置分层与继承

建议建立三类配置，禁止用一份base到处手改：

1. `legacy_resume.yaml`：从实际iter500的resolved config派生，只允许经验证的资源/执行改动；完整继承init/reward/optimizer/scheduler/data。
2. `fast512_2n16g.yaml`：从共同起点开始的新实验，下文给出推荐值；新配置与legacy的差异单独导出，不声称与旧轨迹数值一致。
3. `long2500_2n16g.yaml`：若从fast512延长，除target与保存/评测milestones外不改训练语义；保证学习率计划不依赖未知的最终target。若与原2500旧协议不同，另记新revision。

`semantic_hash`覆盖模型、adapter、概率、数据、reward、loss与训练超参；`execution_hash`覆盖硬件、并发、分桶、微批、镜像等实现信息；`budget_id`覆盖target与评测计划。FP32等价读出经验证后可以保持semantic hash；BF16、截断、batch、LR等改变应反映在相关协议中。

### 13.2 fast512 主配置示例

以下为**待实现项目schema**，由bridge映射到当前稳定后端。`???` 是必须从服务器补齐的字段，OmegaConf/doctor应拒绝缺失值；不能用猜测的S2路径或LoRA targets自动填充。

```yaml
# configs/profiles/fast512_2n16g.yaml
experiment:
  name: dual_system_fast512
  semantic_revision: v1.2_binaryem_fast_profile_1
  execution_revision: two_node_16gpu_s1_last_position
  seed: 42
  arm: joint                         # s1_only / s2_only / joint
  budget_protocol: per_model
  output_dir: ???                    # 每个arm/seed独立目录
  init_pair_manifest: ???

runtime:
  nodes: 2
  gpus_per_node: 8
  gpu_memory_gib_min: 80
  topology: paired_8                 # 容量smoke失败时另选split_8_4_4
  rollout_replicas: 8
  s1_learner_world_size: 8
  s2_learner_world_size: 8
  reduction_owner: ???               # 当前框架唯一聚合所有者
  container_digest: ???
  dependency_lock: ???

models:
  s1:
    init_path: ???
    tokenizer_revision: ???
    label_space_path: ???
    calibration_path: ???
    dtype: float32                   # 首轮先保留当前S1精度
    readout: last_position           # 验证后可换selected_option_head
    trainable_scope: rl_adapter
    lora_rank: 16                    # 仅新训推荐；resume读取adapter_config
    lora_alpha: 32
    lora_dropout: 0.0
    lora_target_modules: ???         # 从实际混合注意力架构核对
    learning_rate: 0.000002
    use_cache_during_update: false
  s2:
    init_path: ???
    tokenizer_revision: ???
    expected_capacity_branch: s2_9b  # doctor核实，27B使用独立拓扑
    dtype: bfloat16
    thinking: true                   # 与共同init及原协议一致
    trainable_scope: rl_adapter
    lora_rank: 16
    lora_alpha: 32
    lora_dropout: 0.0
    lora_target_modules: ???
    learning_rate: 0.000001

data:
  train_manifest: ???
  train_expected_unique_questions: 10000
  shuffle_seed: 1729
  sampling: shuffled_without_replacement
  dev_monitor_manifest: ???          # 固定256题，与训练无重叠
  dev_full_manifest: ???             # 固定512题
  heldout_manifest: ???              # 沿用实际2000题清单
  heldout_expected_total: 2000
  corpus_manifest: ???

environment:
  retrieval_top_k: 5
  max_keep_docs: 3
  max_search_calls: 6
  max_s1_input_tokens: 2048
  deployed_s2_length_semantics: ???   # prompt_limit / total_context_limit
  max_s2_context_tokens: 16384       # 含义必须明确，不由bridge猜测
  max_s2_generated_tokens_total: 8192
  max_query_generated_tokens: 1024
  reserve_final_generated_tokens: 1024
  confidence_delegation: false
  all_drop_fallback: retriever_first
  empty_retrieval_policy: inherit_locked_controller
  history_truncation: deterministic_oldest_evidence_first

sampling:
  s1:
    mode: categorical
    sample_temperature: 1.0
    calibration: frozen_file
  s2:
    temperature: 1.0
    top_p: 1.0
    top_k: 0                        # bridge翻译为后端的禁用语义
    repetition_penalty: 1.0
  dropout_disabled: true
  rng_scheme: per_episode_per_event

reward:
  task_metric: binary_em
  task_weight: 1.0
  format_weight: 0.1
  invalid_format_forces_em_zero: true
  format_predicate_revision: ???
  search_cost_weight: 0.0
  generation_cost_weight: 0.0
  assert_reward_values: [0.0, 0.1, 1.1]

training:
  questions_per_outer_iteration_global: 8
  group_size: 8
  outer_iterations: 512
  optimizer_minibatch_episodes_global: 16
  ppo_passes: 1
  clip_epsilon: 0.2
  max_grad_norm: 1.0
  weight_decay: 0.0
  optimizer: inherit_verified_adamw
  optimizer_beta1: 0.9
  optimizer_beta2: 0.999
  optimizer_epsilon: 0.00000001
  scheduler: constant_after_warmup
  warmup_nonzero_optimizer_steps: 100 # 新训统一值；旧resume不覆盖
  s1_fixed_horizon: 36
  s2_fixed_horizon: 8192
  reference_kl_s1: 0.0
  reference_kl_s2: 0.0
  entropy_bonus_s1: 0.0
  entropy_bonus_s2: 0.0
  advantage_scope: original_question
  advantage_std: population
  advantage_epsilon: 0.000001
  skip_zero_advantage_compute: true  # 仅在无其他损失时跳过，分母不变
  step_empty_role: false
  s1_microbatch:
    max_rows: 4
    max_padded_tokens: 8192
    bucket_within_optimizer_minibatch: true
  s2_microbatch:
    max_rows: 1
    max_padded_tokens: 24576          # 入场上限，须通过最长调用容量验收
    bucket_within_optimizer_minibatch: true
    activation_checkpointing: inherit_verified_backend

rollout:
  pin_pair_per_outer_iteration: true
  max_policy_lag: 0
  global_episode_concurrency: 64
  max_infra_retries: 2
  vllm:
    tensor_parallel_size: 1
    dtype: bfloat16
    gpu_memory_utilization: 0.80
    max_num_seqs: 16
    max_num_batched_tokens: 8192
    max_model_len: 24576            # 仍须通过上述长度语义检查
    enable_chunked_prefill: true
    enable_prefix_caching: false    # 更新失效验证前保守关闭
    enforce_eager: false            # smoke阶段覆盖为true
  s1_service:
    batch_wait_ms: 2
    max_wait_ms: 5
    max_rows: 16
    max_padded_tokens: 32768

checkpoint:
  every_outer_iterations: 25
  max_seconds_since_commit: 900
  bootstrap_iterations: [1, 5, 10]
  milestones: [128, 256, 512]
  keep_recent_full: 3
  atomic_pair_commit: true
  save_optimizer_scheduler_rng_cursor: true

evaluation:
  dev_iterations: [128, 256, 512]
  dev_monitor_questions: 256
  final_heldout_questions: 2000
  checkpoint_selection: fixed_budget_final
  s1_mode: argmax
  s2_mode: greedy
  inference_protocol_manifest: ???
  stochastic_eval_repeats: 0       # 首轮不阻塞；确认阶段另加

budget:
  target_wall_hours: 48
  max_planned_wall_hours: 72
  include_initialization_evaluation_restart: true
  write_forecast_before_submit: true
```

这套新训超参不是对服务器旧配置的完整还原。尤其LoRA rank/targets、LR、warmup、Adam参数和长度语义必须导出diff；如果要复用旧A2进入同一主表，应先证明这些语义一致。LoRA rank变化后已有optimizer/adapter不能直接等价加载。

### 13.3 三条训练路线只改arm开关

```yaml
# configs/arms/s1_only.yaml
arm:
  name: s1_only
  train_s1: true
  train_s2: false
  frozen_s2_source: initial_pair
```

```yaml
# configs/arms/s2_only.yaml
arm:
  name: s2_only
  train_s1: false
  train_s2: true
  frozen_s1_source: initial_pair
```

```yaml
# configs/arms/joint.yaml
arm:
  name: joint
  train_s1: true
  train_s2: true
```

统一入口检查`experiment.arm == arm.name`。冻结侧不创建optimizer，但仍加载当前训练采样协议。A3配置只包含两个manifest引用和相同预算点，入口对A3调用任何train方法应报错。

### 13.4 各档位覆盖值

| 字段 | smoke | fast512默认 | evidence1024 | long2500 |
|---|---:|---:|---:|---:|
| global Q | 2 | 8 | 8 | 8 |
| G | 4 | 8 | 8 | 8 |
| outer iters | 4–8 | 512 | 1024 | 2500 |
| global optimizer B | 8 | 16 | 16 | 16 |
| PPO passes | 1 | 1 | 1 | 1 |
| checkpoint | 每轮 | 25轮或900s | 同左 | 同左 |
| 固定保存/评测点 | 1/2/4 | 128/256/512 | 加1024 | 加1000/1500/2000/2500 |
| seeds | 42 | 42 | pilot后锁定 | 确认阶段42/43/44 |

smoke不进入预算公平主表。若256轮预算点已保存，只延长target而不重置optimizer/scheduler/data/RNG；fast到long的可延长性须用测试验证。legacy2500若采用不同warmup计划，不直接替换成100步。

### 13.5 建议实现的配置断言

doctor / dry-run至少检查：

- `Q*G=64`、`64 % Bopt == 0`，learner切分合法；卡数变化不改global数量。
- 同题所有rollout来自同一pair；reward只有三档；答案别名评分正确。
- trainable参数集合与optimizer完全相同；冻结侧hash不变。
- 每个decision_type的合法token唯一、单token映射正确、温度正数。
- S2生成budgets满足final预留，engine容量足以接受合法最长调用；与旧长度语义不冲突。
- `binary_em`时成本权重均0；KL/entropy非0时不能无条件skip zero advantage。
- 标签头带LoRA等未支持特征时拒绝selected-option-head，不静默绕过。
- `resume`不允许覆盖rank/targets/data/reward/loss/LR schedule；允许的执行变化有显式记录。
- 未提供镜像digest、init、corpus、数据和依赖身份时不发正式job。

## 14. 代码修改任务单与实现顺序

### 14.1 首先定位真实符号

在当前实验模块根目录运行以下只读定位，再把实际路径写入`implementation_map.md`；不要按原设计目录名直接创建重复实现。

```bash
rg --files -g 'AGENTS.md' -g '*dual*' -g '*s1*' -g '*loss*' -g '*checkpoint*' -g '*reward*' -g '*.yaml'
rg -n 'build_s1_rows|decision_type|label_space|logits_to_keep|empty_cache' .
rg -n 'load_latest_pair|pair_|DONE.json|TRAIN_ITERS|CKPT_EVERY' .
rg -n 'optimizer.step|backward\(|all_reduce|DistributedDataParallel|compute_binary_em_reward' .
```

已有97 tests green是历史记录，不等于新改造已验证；先跑当前基线的必要测试，保留commit和结果。只增加能识别本次语义/恢复错误的测试。

### 14.2 改造表

| 优先级 | 模块（实际路径需定位） | 必须修改 | 验收/收益 |
|---|---|---|---|
| P0 | S1模型worker/readout | R1：head前选位置；保留标签与温度；use_cache=false | 离线logit/梯度等价；消除全序列词表输出 |
| P0 | `losses.py`及update loop | 固定global分母；microbatch不单独mean；唯一梯度聚合 | 不同microbatch/ranks同梯度 |
| P0 | checkpoint manager / entry | 时间触发、原子pair、真实恢复iter、DONE合约 | 注入中断后不跳轮、不半恢复 |
| P0 | configs / doctor | global Q/G/B与16卡映射；真实模型/依赖/长度语义 | dry-run显示准确预算与角色 |
| P0 | evaluation | A2-500立即评测；五路相同题单与协议 | 尽早知道收益，不等2500 |
| P1 | `dual_search_loop.py` | 同pair异步、bounded concurrency、独立RNG、保留空检索守卫 | 吞吐提高而非跨版本采样 |
| P1 | S1服务 | 文档批判断、短窗口合批、tokenizer复用 | 降RPC/Python等待 |
| P1 | retrieval client | 精确cache、服务常驻、timeout与空结果分离 | 降检索等待，行为不变 |
| P1 | S2 backend bridge | token batching、常驻engine、adapter-only同步 | 降padding与每轮重载 |
| P2 | S1 selected head / BF16 | 分开验证与profile后启用 | 进一步减时/减显存 |
| P2 | 确有容量瓶颈时 | split布局或现有FSDP支持 | A4可运行且总墙钟可控 |

**首轮必做P0，P1按profile收益排序，P2不阻塞首轮闭环。**不先迁移训练框架、不先改信用分配、不先引入异步off-policy训练。

### 14.3 最少但关键的验证

| 验证 | 具体构造 | 通过条件 |
|---|---|---|
| S1读出 | 真实长短输入、两decision types、左右padding | 合法logit/logp、LoRA梯度与旧路径一致 |
| 三档reward | 对/错答案×格式对/错；别名；空answer | 值域仅0/0.1/1.1；format错时gated_EM=0 |
| group advantage | 2题×4rollouts，人为不同奖励 | 同题计算，population std；全同奖励无NaN且adv=0 |
| owner与mask | 轨迹中工具插入特征token、多个query/final调用 | 工具不作target，前轮输出不重复计loss |
| microbatch/DDP | 同一离线batch，含空rank与长短事件 | 梯度/参数delta一致，不挂collective |
| 冻结与同步 | A1/A2/A4各2轮；人为送入旧pair版本 | 正确角色改变；旧版本被拒；冻结不漂移 |
| checkpoint事务 | 写完S1未写S2时kill；commit后kill | 前者恢复旧pair，后者恢复新pair；游标一致 |
| 32→16卡恢复 | 复制500加载、2轮、保存再加载 | 可恢复状态完整，不能把500跳成548 |
| 真运行稳定性 | 真实环境2h含长输入、空检索分支 | 不OOM、无积累泄漏，预算账连续 |

测试数不作为目标。每个失败应对应一个明确的实验可信度或稳定性问题。

### 14.4 待实现的统一CLI

以下`python -m scripts.*`为建议新增/接入的接口，不声称当前仓库已存在。实际job提交仍通过当前已验证cluster entry；先让entry调用统一CLI，避免两套默认target冲突。

```bash
# 只解析与验证，不分配GPU
python -m scripts.dual_doctor --profile configs/profiles/fast512_2n16g.yaml --dry-run

# 离线等价与实际容量/依赖检查
python -m scripts.dual_verify --profile configs/profiles/fast512_2n16g.yaml --checks readout,loss,reward,mask,resume

# 从真实日志生成耗时预测
python -m scripts.dual_forecast --profile-root outputs/profile_2n16g --wall-hours 48 --reserve-hours 8

# 复制历史500状态做评测；不改训练检查点
python -m scripts.dual_evaluate --pair-manifest PATH_TO_COMMITTED_500 --eval-manifest PATH_TO_LOCKED_2000 --out outputs/a2_500_eval

# 三路顺序使用同一16卡池，各自独立OUT
python -m scripts.dual_train --profile configs/profiles/fast512_2n16g.yaml --arm s1_only --seed 42 --target-iters 512 --out outputs/fast512_s1_seed42
python -m scripts.dual_train --profile configs/profiles/fast512_2n16g.yaml --arm s2_only --seed 42 --target-iters 512 --out outputs/fast512_s2_seed42
python -m scripts.dual_train --profile configs/profiles/fast512_2n16g.yaml --arm joint --seed 42 --target-iters 512 --out outputs/fast512_joint_seed42

# 只组合，不训练；provenance验证两者搭档都是对应初始模型
python -m scripts.dual_combine --s1-pair outputs/fast512_s1_seed42/checkpoints/pair_000512/manifest.json --s2-pair outputs/fast512_s2_seed42/checkpoints/pair_000512/manifest.json --out outputs/fast512_a3_seed42

# 按原清单统一评测与统计；A0复用需完整hash校验
python -m scripts.dual_evaluate_all --run-root outputs --budget-iters 512 --seeds 42 --protocol-manifest PATH_TO_LOCKED_INFERENCE_PROTOCOL
python -m scripts.dual_report --run-root outputs --budget-iters 512 --seeds 42 --paired-bootstrap 10000
```

实际cluster entry已有`TRAIN_ITERS=2500`默认，因此接线时必须确保`--target-iters`、profile与环境变量三者冲突即报错，不能表面要求512却后台跑2500。`CKPT_EVERY`同理；新增时间触发与每轮触发取先到者。

### 14.5 forecast最小逻辑

实现者可先用简单、可审计的预测函数；均值读取实测profile，预留时间包含所有eval与init，不填乐观估计：

```python
def choose_common_budget(mean_step_s, wall_hours, overhead_hours,
                         allowed=(128, 256, 512, 1024, 2500)):
    # mean_step_s: 三条路线的端到端稳态均值，含摊销checkpoint。
    required = ("s1_only", "s2_only", "joint")
    if any(k not in mean_step_s or mean_step_s[k] <= 0 for k in required):
        raise ValueError("缺少三路真实profile")
    train_seconds = (wall_hours - overhead_hours) * 3600
    if train_seconds <= 0:
        raise ValueError("评测/初始化已耗尽周期预算")
    max_iters = int(train_seconds / sum(mean_step_s[k] for k in required))
    feasible = [i for i in allowed if i <= max_iters]
    if not feasible:
        raise RuntimeError("当前周期不足以完成最小五路包，需先修吞吐或明确缩小任务")
    return max(feasible)
```

另外报告基于长尾/重启的保守预测；上函数没有包含排队不确定性，也不能保证未来轨迹长度恒定。训练后若policy改变长度，滚动更新预测，但不依据test分数临时只砍掉表现差的路线。

## 15. 论文：从五路对照扩展成分析证据

### 15.1 三个研究问题

| 研究问题 | 核心实验 | 需要观察的机制 |
|---|---|---|
| RQ1：收益来自训练哪一方？ | A1/A2/A3/A4相对A0，按预算画学习曲线 | S1决策、S2 query/答案，谁先变化、谁制约收益 |
| RQ2：共同适应何时优于独立组合？ | A4−A3，多seed/数据集/预算；交换搭档 | 接口失配、停止偏好、证据需求和搭档依赖 |
| RQ3：收益能否转化为质量与时延改进？ | 质量–token/检索/延迟前沿；不同S2容量或难度 | 是否靠更多思考/搜索换质量，是否过拟合搭档 |

已有SearchJev研究快决策与慢推理分工；MemDuet已包含双策略联合优化。[R7][R8]因此不以“首次联合S1/S2”为贡献。本项目更合适的定位是**训练对象、独立组合与共同适应的系统分析，以及它们的成本与适用边界**。五路本身是必要起点，不足以保证顶会论文价值。

### 15.2 预算公平性必须给三种视图

设每个可训练角色获得N个episode训练机会：A1采N、A2采N、A3引用两者合计2N、A4采N并更新双方。该主协议回答“同样每角色训练机会下，独立还是共同适应更好”，不保证总采集或算力相等。

同时补充：

1. **相同总采集量**：A3使用A1/A2各N/2的预算点，与A4的N对比。此时A3每个角色训练机会更少，解释需保留这一点。
2. **相同GPU-hours/processed tokens**：用真实ledger的预算截点构造曲线，A3取两个组件成本之和；组件分配比例在dev固定，不在test上搜索最优组合。
3. **相同推理成本附近**：比较EM与实际搜索数、输入/输出token、延迟，避免把长轨迹收益都解释为联合机制。

不能把相同outer iteration称为所有意义上的“完全公平”。组内无差异、基础设施失败、冻结模型推理的成本都不能抹去。

### 15.3 机制诊断优先复用已有checkpoint

建议用固定小诊断集512题、固定预算checkpoint，先增加评测，不立刻新增训练算法：

| 诊断 | 操作 | 支持的解释与限制 |
|---|---|---|
| 搭档交换 | S1ᴶ+S2₀、S1₀+S2ᴶ、S1ᴶ+S2ᴮ、S1ᴬ+S2ᴶ | 区分单侧变强与搭档依赖；下降也可能是接口失配 |
| 跨seed交换 | S1ᴶ(seed a)+S2ᴶ(seed b) | 检查只对特定搭档过度适配；少量seed不能证明普遍性 |
| 固定状态的S1对照 | 所有S1读取同一批真实公共状态 | 看KEEP/STOP变化，避免只比较各自不同轨迹 |
| 固定证据的S2对照 | 相同问题、query阶段/证据上下文，比较S2₀/S2ᴮ/S2ᴶ | 分离输入证据差异与生成能力；属离线诊断 |
| 证据覆盖/误停止 | 在可映射gold supporting事实的子集统计 | gold只作离线标签，不进入正常控制器 |
| 长度/难度分层 | 按预先定义的原始难度、初始A0状态分层 | 避免按训练后成功/失败挑样本制造解释 |

局部指标：可用证据recall/precision、证据不足时误STOP率、证据充分后多余search、query重复率、无效query、final冗长、S1熵、合法选项KL、format与混合奖励组比例。没有完整gold映射时报告覆盖率，不给所有题伪造gold标签。

若进一步做因果性更强的干预，可在诊断集上固定某个决策或共享证据再运行后续S2，并把干预成本单列。不要从“联合后正确率高且KEEP更多”直接推导KEEP增加是收益原因。

### 15.4 统计与最小可检测效应

主对比预先定为A4−A3，主质量指标EM；每benchmark单独报告，macro按benchmark等权。按同一question_id做配对bootstrap，建议10,000次；每个训练seed先计算差异，再给跨seed均值/标准差与逐seed结果。随机评测重复按题聚类，不把同题多次rollout当独立题。

2000题总数不意味着每benchmark对1pp变化都有足够检验能力。对两个方法的配对正确性，若不一致结果比例约d，差异标准误量级约`√(d/n)`。例如n=1000、d=0.1，95%区间半宽约1.96pp；小幅正负波动可能无法判定。该例仅用于样本量规划，不是本项目实测。

单seed fast512能筛选方向，不能替代多seed稳定性；三seed也不足以穷尽训练随机性。多重比较要做校正或明确探索性。零差异的结论应结合置信区间与训练充分性，不把“未显著”写成“严格等价”。

### 15.5 推荐论文图表与成立条件

- 主表：五路×benchmark，EM/F1、search、S1决策数、S2输入/输出token、P50/P95与训练GPU-hours。
- 图1：训练预算曲线，包含A3组件成本之和，与A4比较。
- 图2：固定状态下的S1行为变化与证据/停止诊断，结合S2收益分解。
- 图3：搭档交换矩阵；至少一个不同S2容量或独立外部数据的验证。
- 附录：概率/梯度验证、版本与resume记录、全部seeds、失败样本、环境与数据身份。

若A4≈A2，核心结论是当前设定下S1联合更新必要性不足；若A4≈A3，说明独立优化已经能解释多数收益；若A4更准但更慢，报告质量成本取舍。只有跨seed/数据/预算的额外收益与诊断相符，才进一步研究新的联合信用分配。

## 16. 业务筛选与部署验证

### 16.1 离线门槛与线上性能分别测

先在固定、从未用于训练选择的业务query集上测答案正确性与业务需要的recall。EM不能自动等同“业务recall”；召回需明确目标实体/信息点、标注和评分规则。

在pilot后与业务方锁定门槛。可用以下作为讨论起点，**不是已获验证或已被业务接受的指标**：质量不劣于基线超过0.5pp，且P95改善至少10%；或同成本下质量提升达到预定实际价值。使用置信区间评估不劣性，小样本不能只凭点估计过门槛。

延迟基准：同一硬件与部署资源、相同并发/到达率、固定warm-up、相同检索索引/缓存规则、同样输出上限与timeout。轮换路线执行顺序。既报端到端用户延迟，也拆分S1、S2、检索；训练rollout吞吐不能替代在线P95。

### 16.2 候选选择顺序

1. 剔除质量、格式、超时或稳定性不达标的候选。
2. 在达标者中比较P50/P95、GPU/CPU消耗、搜索次数与token。
3. 优先选择业务收益稳定、改造成本可接受的路线；无需偏向A4。
4. 对选定checkpoint在独立业务holdout复核，不反复用同一评测集选择新候选。

离线通过后生成可部署的versioned pair包、回滚包和固定协议清单；灰度/线上写入作为后续明确授权的部署动作，不由本说明自动执行。

### 16.3 训练与部署的精度分开

主训练与论文比较先固定BF16/FP32协议；若业务要求FP8部署，选定候选后再做BF16→FP8量化，统一测A0和候选的质量与时延变化。S1合法标签概率接近tie时也要检查决策翻转。不能把A0用BF16、A4用FP8的时延差全部算成联合训练收益。

部署包包含双方底座revision、RL adapter、label_space、固定calibration、prompt/controller/retriever/length/scorer版本、engine配置、正确的merge验证、回滚指针。训练态卡分配不直接当作生产资源预算。

## 17. 24–72 小时执行计划与交付

### 17.1 第一轮工程落地与后续稳定迭代分开

首次改造涉及模型适配、分布式归一化和恢复验证，**其开发耗时没有实测，不能计作必然两天完工**。下面的1–3天指P0已通过后，一次实验从预检/启动到评测结论的周期。首次改造过程中即可独立评测A2-500，提前获得有用信息。

### 17.2 稳定后的48h目标计划

| 阶段 | 计划 | 时间约束/退出条件 |
|---|---|---|
| 预检与profile | 检查输入hash、执行doctor、各路profile/已有稳定profile复用 | 用真实均值生成forecast；不能只测A2推A4 |
| 三路训练 | A1→A2→A4，各512轮；checkpoint与dev穿插 | 三路总训练约≤40h才满足48h保留8h的设定 |
| A0/A3及final eval | A0校验或重评，A3组合，全部预定held-out | 评测pilot预测纳入预留；可复用合法已完成结果 |
| 报告与决策 | 配对结果、预算账、失败样本、下一轮选择 | 明确已完成路线与缺失证据，不填造结果 |

训练与评测若竞争同一16卡池，不能把两者时长当成完全重叠。若profile预测需要60–70h，执行72h档；若仍超过，优先提效或使用较小**共同**预算256，并明确此次是短预算pilot。长训可以拆为多个可恢复批次继续。

### 17.3 优先执行的前五项

1. 校验并评测历史A2-500，恢复入口从committed状态推导下一轮。
2. S1实现FP32 R1，完成真实输入logit/梯度等价与显存profile。
3. 完成16卡Q8G8/Bopt16映射、DDP归一化和A4容量smoke。
4. 时间触发原子checkpoint、DONE合约与依赖镜像固化。
5. profile三条训练路线与评测，生成预算后顺序运行fast512五路包。

### 17.4 coding agent最终交付清单

- 代码变更、实际文件映射与commit；清楚区分纯执行优化和训练语义变化。
- `resolved.yaml`、语义/执行/预算hash、init/corpus/data/dependency manifests；旧新配置diff。
- S1读出与多卡loss等价报告，关键mask/reward/sync/恢复测试结果。
- 16卡各角色显存与吞吐profile，48/72h forecast及实际耗时对照。
- A1/A2/A4完整checkpoint lineage；A3只读组合provenance；DONE/EVAL_DONE证据。
- 五路逐题结果、逐预算/逐seed指标、EM/F1与真实token/检索/延迟/总成本。
- 现有A2-500的独立诊断结论；未评测或未完成的项目明确留空。
- 业务候选与回滚包，或不部署的具体证据；下一批确认实验只列高价值缺口。

本轮成功标准是：**16卡上完成可恢复、预算一致的对照，并能解释下一步该不该继续联合训练**；不是把某一条训练reward变高，或在平台显示success时就宣布研究成立。

## 18. 参考资料与核查边界

内部依据为09记录与2026-11-03原设计。以下外部资料在2026-11-20核对，公开latest/main文档可能继续变化；实施必须以实际锁定版本源码和smoke为准。文中的性能、预算与阈值均为本说明的规划/算术/建议，未冒充这些来源的测量结果。

- [R1：Transformers Qwen3.5模型文档](https://huggingface.co/docs/transformers/model_doc/qwen3_5)：`logits_to_keep`与模型包装接口；不保证当前服务器版本支持相同调用。
- [R2：PyTorch functional.linear](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.linear.html)：线性投影定义；只选合法词表行的等价性由线性运算直接推导。
- [R3：PyTorch CUDA内存管理](https://docs.pytorch.org/docs/stable/notes/cuda.html)：allocator、`empty_cache`与`expandable_segments`。BF16数值/内核适配需本项目自行验证。
- [补充：PyTorch AMP](https://docs.pytorch.org/docs/stable/amp.html)：按算子选择混合精度，而非强制所有算子和状态使用同一dtype。
- [R4：TRL GRPOTrainer](https://huggingface.co/docs/trl/grpo_trainer)：group reward scaling与不同loss聚合选项；本项目固定损失公式不由默认值替代。
- [R5：PyTorch DistributedDataParallel](https://docs.pytorch.org/docs/stable/generated/torch.nn.parallel.DistributedDataParallel.html)：梯度同步语义；本项目bridge必须核对实际平均/求和与额外缩放。
- [R6：vLLM v0.19.1 Engine Arguments](https://docs.vllm.ai/en/v0.19.1/configuration/engine_args/)：按09记录所用版本核对调度/显存/LoRA相关配置；新版本字段或行为不能直接照搬。
- [R7：SearchJev: A Calibrated System-1 Model for Search Agents](https://arxiv.org/abs/2610.05107)：快决策模型与慢推理分工；原始置信度委托不等同本项目固定离散控制器。
- [R8：MemDuet: Learning Dual-Process Memory for Long-Context Reasoning](https://arxiv.org/abs/2610.19928)：已有双策略分阶段与联合优化先例；不以首次联合S1/S2为创新主张。
- [补充：PEFT LoRA文档](https://huggingface.co/docs/peft/developer_guides/lora)：adapter挂载、目标模块与合并的版本相关行为，需检查真实GDN模块和输出头是否被覆盖。
