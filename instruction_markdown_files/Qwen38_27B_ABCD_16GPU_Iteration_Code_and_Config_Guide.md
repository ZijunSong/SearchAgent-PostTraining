# Qwen3.8-27B Search Agent A/B/C/D：16 卡短周期迭代、代码改进与参数配置指南

日期：2026-11-20（北京时间）  
适用资源：2 节点 × 每节点 8 卡，合计 16 卡  
目标：常规候选 24–48 小时完成一次方向验证；首次修复和 A/B/C/D 单种子筛选争取 48–72 小时完成。

> 证据边界：以附件 `10_A_B_实验全记录_20261120(1).md` 为当前项目依据。本文没有获得项目源码、实际 GPU 型号、完整生效 YAML、训练日志或服务器权限，因此是交给代码实施者的详细方案，不是已完成的代码补丁或新实测报告。已知路径与建议新增路径分别标注。所有吞吐、显存和时长目标均需 16 卡校准，不能当作效果承诺。
>
> 此前 WM/SARL/MSA 的 v68、32 卡、2000 步记录属于另一运行口径。不能直接用它的 200 秒/步、4k×1ep=500 步等数字替代本项目。这里按附件的 SearchAgent-PostTraining 口径重新记账。C/D 的具体实现尚未在附件中出现，本文将“证据充分时终止”和“轻量工具结果压缩”操作化；它们是待实现、待验证的方案。

## 1. 建议直接采用的决策

**先修契约和评测，复用已有 B 模型取得有效分数；保留严格单调用 A，不通过改名消除对照差异。随后用固定配对数据、64 步 SFT + 80 步 GRPO 做 A/B/C/D 单种子筛选。训练仍用完整 BF16 参数更新、vLLM rollout、同步 GRPO；正式部署再单独验证 FP8。**

| 优先级 | 决定 | 原因 |
|---|---|---|
| P0 | 统一数据/SFT/RL/评测的实验契约，消除硬编码 | 目前已有两条训练线的分数被协议问题阻断，先获得有效结果的收益最大 |
| P0 | B 旧 SFT/RL 只重评，不重训；A 旧权重作为历史产物保留 | 附件明确 B 双调用合法，A 原严格单调用数据被污染 |
| P0 | 保留 A=`max_calls_per_turn=1`；新增 `A_exec2` 调度桥接对照 | 直接将 A 改为 2 会改变研究问题，无法再称原始单调用基线 |
| P1 | 不为凑 8192 再采 reserve；从现有池构建配对 4096 题，数量不足则共同缩小 | 已有采集失败链长，新增 reserve 96% 双调用不适合严格 A |
| P1 | 先复用已跑通训练 backend；不为了本轮时间目标重写 trainer | 16 卡的收益依赖显存治理、批量、启动与评测，不依赖更换框架 |
| P1 | 80 步方向筛选，120 步确认；200 步以上留给正式复核 | 把停止步数与 LR schedule 分开，不等价地宣称 80 步代表充分收敛 |
| P1 | 平时 dev128、dev_quality1024 和 latency256 分层使用 | 避免每个 checkpoint 都跑 9822 道 holdout |
| P2 | 通过筛选后补训练种子、独立业务集、第二模型和正式分析 | 2–3 天完成方向验证，不等于完成顶会论文证据 |

一开始就可做的最低成本判断是：**同一个 B checkpoint，在 `A_exec2` 串行执行和 B 并行执行下重评。** 这无需任何训练，直接回答“调度并行本身带来多少收益”。随后严格 A/B 的训练对比才回答“学习不同工具调用策略带来多少额外收益”。

## 2. 现有记录说明了什么

### 2.1 不能把过去两周的故障时间当成模型训练的必要成本

| 项目 | 附件报告值 | 可以得出的结论 | 不能直接得出的结论 |
|---|---|---|---|
| A-SFT | 2n16g，128 步，约 33 秒/步 | 主循环约 4224 秒，即 1.17 小时 | 所有新数据、长度和 backend 都能保持 33 秒/步 |
| A-RL | 200 步，约 65–70 秒/步 | 主循环约 3.61–3.89 小时 | 附件未清楚标该任务 GPU 数，不能当作 16 卡基准 |
| 训练学习信号 | A reward 到约 0.18 平台；B 约 0.13–0.24 | 后续要检查奖励分解和有效 group | 不能仅凭总 reward 断言策略学会有效搜索 |
| 旧/新教师池 | 双调用比例 47% / 96% | 难题更易触发双调用，过滤会改变题目分布 | 过滤后样本与原 8192 难度一致 |
| 严格 A 合格候选 | 6265，少于 8192 | 优先使用现有数据，核实去重后题数 | 6265 条一定对应 6265 个不同问题 |
| B 评测 | 硬编码 A 契约导致 SFT/RL 被拒 | 参数化契约后应优先重评 | B 新分数、加速比或质量无损已经成立 |
| 全量评测 | Hotpot 7405，MuSiQue 2417 | 两者合计 9822 题，应限频 | 7405 与记录中 7395 natural_final 的差额可直接丢弃 |

当前最应减少的是无效采集、JIT/依赖重建、错误的协议拒绝、重复导出、服务冷启动和无版本覆盖。RL kernel 加速要做，但不是在这些问题未修复前的第一项。

### 2.2 将三类速度分开

1. **实验迭代速度**：从提交一个候选配置到得到可信开发集结果的墙钟时间。
2. **训练计算效率**：有效 rollout/小时、有效 actor tokens/秒、GPU·h/有效更新。
3. **部署推理速度**：相同质量要求、相同负载下的端到端请求延迟。

减少训练 steps 能提高第一项，但不证明第二项提高；B/C/D 的推理变快也不保证训练同样变快。论文与业务主表都要分别报告。

## 3. A/B/C/D 的定义与可解释对照

### 3.1 固定命名，不覆写原始 A

| 名称 | 单轮调用上限 | 执行方式 | 终止策略 | 工具观测 | 要回答的问题 |
|---|---:|---|---|---|---|
| A | 1 | 串行 | 原协议自由 final，统一预算 | 原始返回 | 常规单调用 SFT→RL 基线 |
| A_exec2 | 2 | 同轮调用按固定顺序串行 | 与 B 相同 | 与 B 相同 | 同一个 checkpoint 下，调度并行的净贡献 |
| B | 2 | 仅相互独立的调用并行 | 与 A 相同的预算 | 原始返回 | 工具调用批处理策略 + 并行执行的综合效果 |
| C | 2 | 同 B | 学习证据充分后输出 final | 原始返回 | 能否减少无收益轮次并保持质量 |
| D | 2 | 同 B | 同 C | 保留引用锚点的轻量抽取 | 能否减少重复 prefill/上下文成本并保持证据 |

`A_exec2` 是辅助对照，不是第五个需要从头训练的模型。它应首先加载与 B **完全相同**的 checkpoint，关闭 executor 并行；不能拿 A 的单调用模型充当这个对照。

附件中的 B 是“两调用参数全监督 + 工具并行执行”。它尚未证明“生成第二个调用参数时，第一个调用已执行”的流式重叠，更没有证明训练过程中的 actor 更新与 rollout 并行。如果论文继续使用“学习与执行并行”这样的表述，必须先写明指的是哪一个时间轴。当前最准确的 B 名称是“批量工具调用与独立调用并行执行”。

### 3.2 公平性需要同时给出两个视角

**受控预算视角**：A/B/C/D 每请求总工具调用预算一致，例如 16；相同上下文上限、语料、检索参数、最大 assistant 回合数和 timeout。B 每轮最多 2 次不意味着总共允许 32 次。记录实际总调用和预算耗尽比例。

**业务部署视角**：固定服务资源和并发负载，允许各方法自然使用不同轮数/调用数，比较质量约束下的延迟与成本。若 A/B 最大回合相同、但单轮上限不同，说明 B 潜在可用调用上限更高；不能省略这个限制。

统一默认建议：总工具调用预算 16、最大 assistant 回合 16（含 final）；实际最终取值先审计附件对应旧配置。若旧配置不同，纯工程对照沿用旧值；新受控协议整体重建后再用建议值。超限统一记终止原因，不静默截断双调用为单调用。

### 3.3 工具并行必须服从依赖关系

- `search(q1)` 与 `search(q2)`：无共享写状态时可并行，但应另记查询重复率。
- `read(docA)` 与 `read(docB)`：两个 doc_id 都已存在于回合开始时的可见集合，才可并行。
- `search(q)` 与 `read(docA)`：仅当 docA 在该回合之前已可见、read 不依赖本轮 search 时可并行。
- `search(q)` 与“读取此次搜索才知道的文档”：必须跨回合，不能称为独立并行。

并行返回按原调用顺序写入历史，保持 call_id 对齐；禁止按完成先后改变观测顺序。离线 replay 无法完全模拟在线策略后续分叉，因此它是机制分析，不替代在线端到端结果。

## 4. 48–72 小时目标与可计算预算

### 4.1 定义“完成一轮”

| 档位 | 产出 | 是否适合 1–3 天 |
|---|---|---|
| 日常候选迭代 | 一个训练候选 + 匹配对照 + dev1024/latency256 | 目标 24–48h；基础设施稳定后可更短 |
| 首次 A/B/C/D 筛选 | 4 个单种子快速模型 + 调度对照 + 开发集分析 | 目标 48–72h，前提是数据和 16 卡准入通过 |
| 论文正式结论 | 充分训练、多 seed、独立测试、机制/外推实验 | 不承诺在同一轮 2–3 天全部完成 |

第一次实现 C/D、修复训练/评测并运行所有实验，可能超过运行预算。把开发工期与 GPU 作业墙钟分别记录，不能通过漏记开发和排队宣称迭代达标。

### 4.2 明确预算公式

```text
T_suite = T_data_cpu + T_runtime_setup
        + Σ T_SFT + Σ T_RL
        + T_eval + T_export + T_analysis + T_recovery

T_RL = N_outer_steps × mean_step_seconds
N_rollout_episodes = N_outer_steps × prompts_per_step × group_n
GPU·h = Σ(该阶段实际占用GPU数 × 该阶段墙钟小时)
```

正式 step 均值包含 rollout、工具等待、old/ref logprob、actor update 和权重同步；周期验证/保存若另计，必须从 step 计时中排除，避免重复加总。checkpoint 与 eval 的阻塞时间单独记账。

快速档建议 `prompts=16, group=4, outer_steps=80`：每个候选生成 5120 条 episode、消费 1280 个 prompt slot；如果无放回采样，对应 1280 个不同问题。**4096 题母集不意味着 80 步已经训练完 1 epoch。** 200 步消费 3200 个 prompt slot；256 步才是 4096/16 的一个 prompt epoch。

### 4.3 首轮四候选的条件预算

下表均为目标估算；同一套 16 卡顺序跑，不隐含另有训练卡或评测卡。CPU 数据处理可与 GPU 工作重叠，整体预算先保守相加。

| 阶段 | 假设 | 估算 |
|---|---|---:|
| 数据配对、协议回放、C/D 数据构建 | 不新采全量教师；CPU 为主 | 4–8h |
| 环境/模型预取、B 旧模型小评、16 卡短测 | 包含启动和小范围校准 | 3–6h |
| 4 组 SFT | 每组64步、沿用历史33秒/步仅作估算 | 2.35h |
| 4 组 RL | 每组80步、完整step均值120秒 | 10.67h |
| 开发集质量和延迟评测 | 按实测吞吐排程，预留而非保证 | 6–10h |
| 保存/导出/分析 | 少量导出，不导出每个checkpoint | 2–4h |
| 故障恢复与波动余量 | 一次局部重试 | 8–12h |
| 合计 | 上述条件同时满足 | **36.0–53.0h** |

如果完整 RL 均值为 180 秒/步，四组 RL 约 16h，合计约 41.3–58.3h；240 秒/步时 RL 约 21.33h，合计约 46.7–63.7h。另有长尾和排队时就可能超过 72h，必须提前发 ETA，不用减质量预算隐藏超时。

120 秒/步只是准入目标，不是模型规格给出的速度保证。若校准后估计四候选超 72h，**本轮先完成 B 复评 + A 修复 + 一个 C/D 候选的方向验证，其余顺延；明确报告矩阵尚未完成**。日常迭代在固定有效基线之后只训练受影响的候选，不重复四模型全量跑。

### 4.4 用评测吞吐反算，避免评测成为下一次瓶颈

首次筛选四模型各跑 dev_quality1024、latency256 在并发1与8各3遍，约：

```text
质量：4 × 1024 = 4096 episodes
延迟：4 × 256 × 2负载 × 3重复 = 6144 episodes
合计：10240 episodes（不含base/额外诊断/中途验证）
```

要在 8h 完成，混合负载平均需约 0.356 episode/s。并发1的延迟测量有不可并发压缩的时间下界；将其占用的引擎数、两模型是否能在不同设备独立测量纳入计划。如果实测达不到，就优先每配置一次 latency256，候选入围后补重复，不通过增大“低并发”测量的并发来赶时间。

一套 base+A/B/C/D 全量 holdout 为 `5×9822=49110` episodes；0.25 episode/s 时纯评测约 54.57h，未含延迟重复。**全量 holdout 不能每次迭代都跑。** 若这些集合已经被用于多轮调参，应称固定公开 benchmark，不能再当作未见的业务盲测。

## 5. 数据方案：复用当前池，建立配对样本

### 5.1 不采用“为了 8192 再采一轮 reserve”

目前严格 A 合格候选不足，核心不是缺总轨迹，而是采集契约与监督目标不匹配。新增 reserve 中 96% 双调用，继续相同采样大概率仍浪费。也不建议为凑数把严格 A 契约改成 2，再把结果当作原始 A。

按以下顺序处理：

1. 读取合并池的真实 schema，建立 `question_uid` 和 `trajectory_uid`；核对 87724 行、37809 题是否确为最新无重复快照。
2. 统一 replay validator，把可用轨迹分为严格单调用、合法双调用和不可回放三类；失败原因按题和轨迹分别统计，允许一条多原因，不把计数相加当分母。
3. 求“有合格严格 A 轨迹”和“有合格 B 轨迹”的 question_uid 交集。按问题来源、跳数、bridge/comparison、原始难度标签和观测长度桶分层。
4. 首选固定 4096 题，每题选一条 A 和一条 B；不足 4096 则使用共同可得的数量，向下取全局 batch 的整数倍，最小建议 2048。不得暗中给 A 用更容易的独立子集。
5. B 轨迹可来源于现有合法双调用轨迹，或对独立连续调用作可回放的合并；需要证明两次参数生成不依赖中间观测。没有合法变换就保留原形，不强行构造并行。
6. C 从相同训练问题的可见证据前缀构造“继续/输出 final”监督；D 对相同训练轨迹工具观测做固定抽取，再验证答案引用可见。两者的实际可用题数和覆盖变化必须记账。

若 C/D 过滤导致不足，应给所有训练对照一个共同子集，或把数据变化作为独立因子；不能把多变量变化归因为单一机制。对筛选后的容易子集取得收益，须在完整 dev 难题分层复核。

### 5.2 默认数据分层

| 名称 | 目标量 | 用途 | 要求 |
|---|---:|---|---|
| `train_pair4096_v1` | 4096 distinct questions | A/B/C/D 快速训练母集 | 同问题ID、保留不同合法轨迹，数量不足共同缩小 |
| `train_smoke256_v1` | 256 | 实际工具/长度/协议烟测 | 来自训练母集，含边界样本 |
| `dev_monitor128_v1` | 128 | step0/40/80 趋势 | 从 dev_quality 固定分层选取；不作显著性主证据 |
| `dev_quality1024` | 1024 | 候选筛选与质量诊断 | 沿用附件分割，先查与训练/holdout重叠 |
| `dev_latency256` | 256 | 控制负载延迟 | 与质量集重叠允许但须标明，不计作额外独立样本 |
| `hotpot_eval` | 7405 | 限频公开 benchmark 复核 | 使用官方问题全集与 scorer，不删失败题 |
| `musique_eval` | 2417 | 限频跨数据分布复核 | 审计数据准备是否已用于训练或选择 |
| `business_test_frozen` | 建议1000–3000，视业务可得性 | 真实 Search Agent 应用验证 | 业务 recall、检索源、工具延迟与引用口径单独固定 |

同一原问题的改写/多次采样必须归入同一 split。去重至少包括数据集原始 ID 和规范化问题 hash；共享文档库本身并不等于 QA 泄漏，但检索 corpus 版本和官方 benchmark 构建规则必须说明。

### 5.3 每个数据版本的 manifest

```json
{
  "dataset_version": "train_pair4096_v1",
  "sampling_seed": 42,
  "source_pool_sha256": "实际文件hash",
  "corpus_snapshot": "实际语料快照hash",
  "retrieval_config_sha256": "实际检索配置hash",
  "contract_sha256_by_experiment": {},
  "distinct_question_count": 4096,
  "question_uid_file": "question_ids.jsonl",
  "trajectory_uid_file_by_experiment": {},
  "counts_before_after_by_stratum": {},
  "split_overlap_audit": "必须完成",
  "label_access": {"train_gold": true, "runtime_gold": false}
}
```

上面的 4096 是目标 schema 示例，实际写入真实计数，不能给不足样本的文件标成 4096。

### 5.4 A 的缺失轨迹只做小规模定向补齐

如果交集太小且确实需要补：只为缺失问题采 1–2 条严格 A 教师轨迹，先用 128 题验证单调用生成约束真正生效。`parallel_tool_calls=false` 是否能约束 Qwen parser 取决于具体版本，不能把 HTTP 字段当保证；需模板/结构约束与 replay 共同验证。超过上限则明确拒收，不把第二个调用丢弃后冒充合法监督。

不通过添加伪造 assistant 回合把双调用文本机械拆成两轮；不将未执行的工具结果拼进监督。只有从相同初始状态回放、得到真实观测的序列化改写，才能进入 A 池。定向采集必须设置问题数和小时数上限，不能再次演变成 13 小时全池重采。

## 6. 代码实施地图

附件唯一明确的评测代码路径是 `src/search_agent_latency/evaluation/eval_driver.py`。下面其他路径为**建议模块**；先搜索实际调用点，扩展现有实现，不假设它们已经存在。

| 优先级 | 建议落点 | 改动 | 验收产物 |
|---|---|---|---|
| P0 | `contracts/experiment.py` | 单一来源的实验契约与配置hash | dataset/runner/reward/eval四端hash一致 |
| P0 | 已知 `evaluation/eval_driver.py` | 删除 A 硬编码，传入实验契约 | A单调用、B双调用各自可通过 |
| P0 | `protocols/openai_http.py` | 统一 tools字段、历史arguments字符串化、call_id校验 | 连续3轮真实HTTP工具回归 |
| P0 | `data/build_paired_dataset.py` | 按题交集、分层、hash和replay | 配对manifest及失败分布 |
| P0 | `evaluation/result_store.py` | run_id分目录、追加写、完整键去重 | split不覆盖、可断点续评 |
| P1 | `runtime/tool_executor.py` | 依赖判定、并行、排序、deadline和限流 | 同轨迹串并行观测内容一致 |
| P1 | `runtime/phase_metrics.py` | driver墙钟、各rank峰值、token与等待 | 16卡20步计时报告 |
| P1 | `training/config_adapter.py` | 逻辑参数映射到锁定verl版本，未知键报错 | 生效配置和运行时批量断言 |
| P1 | `training/checkpoint_policy.py` | 完整恢复、少导出、原子完成标记 | 恢复后下一更新与配置一致 |
| P2 | `data/build_early_exit.py` | 可见证据前缀、stop/continue正负样本 | C训练标签审计 |
| P2 | `runtime/observation_compressor.py` | 无gold的抽取压缩、原句ID保留 | D证据可见与压缩成本报告 |
| P2 | `analysis/paired_report.py` | 逐题配对bootstrap、分层、Pareto | 开发集决策报告 |

实施前在实际仓库根目录定位：

```bash
rg -n 'max_calls_per_turn|too_many_calls|SYSTEM_PROMPT|strict_replay' src configs
rg -n 'eval_driver|aggregate_quality|natural_final|episode_deadline|save_freq' src configs
rg -n 'ppo_mini_batch_size|train_batch_size|rollout.n|use_dynamic_bsz|no_padding' .
rg -n 'compute_log_prob|compute_ref_log_prob|update_actor|update_weights|sleep|wake_up' .
rg -n 'data_exported|export_sft|export_rl|selection_report|function.arguments' .
```

如果目录名不同，修改搜索范围；搜索结果用来确认调用链，不把本文建议路径原样当成已存在的文件。

## 7. P0：先让数据、训练和评测使用同一契约

### 7.1 统一配置与显式校验

```python
# 建议新增 contracts/experiment.py；业务适配需接入现有配置加载器
from dataclasses import asdict, dataclass
import hashlib
import json

@dataclass(frozen=True)
class ExperimentContract:
    name: str
    max_calls_per_turn: int
    max_total_tool_calls: int
    max_assistant_turns: int
    parallel_independent_calls: bool
    early_exit: bool
    compression: str

    def validate(self):
        assert self.max_calls_per_turn in (1, 2)
        assert self.max_total_tool_calls >= self.max_calls_per_turn
        assert self.max_assistant_turns >= 2
        assert self.compression in ('none', 'extractive_v1')
        if self.name == 'A':
            assert self.max_calls_per_turn == 1
            assert not self.parallel_independent_calls
        if self.name in ('B', 'C', 'D'):
            assert self.max_calls_per_turn == 2

    def digest(self):
        body = json.dumps(asdict(self), sort_keys=True, separators=(',', ':'))
        return hashlib.sha256(body.encode()).hexdigest()

def validate_turn(calls, contract, remaining_tool_calls):
    if len(calls) > contract.max_calls_per_turn:
        raise ValueError('too_many_calls_per_turn')
    if len(calls) > remaining_tool_calls:
        raise ValueError('total_tool_budget_exceeded')
    ids = [call['id'] for call in calls]
    if len(ids) != len(set(ids)):
        raise ValueError('duplicate_tool_call_id')
```

校验必须在执行前发生；出现非法输出保留完整原始轨迹和失败类型。修改 `eval_driver.py` 使它接收最终 resolved contract，而不是自己再构造一份 A 默认值。默认缺失时直接报错，不能回退到 `max_calls_per_turn=1`。

同一契约控制 SYSTEM_PROMPT 文案、教师 replay、select、SFT 导出、RL runner 和 eval。不同训练/执行实验允许不同 hash，但一个实验内部的同角色链路必须一致。`A_exec2` 加载 B 模型时同时记录 `training_contract=B`、`execution_contract=A_exec2`，这是有意的调度干预，不能被简单 hash相等断言误拒。

### 7.2 统一 OpenAI HTTP 边界，禁止下游反复猜形状

- 训练和评测均复用一个 `to_openai_http()`；assistant.tool_calls 的 `function.arguments` 在 HTTP 历史里始终是合法 JSON string。
- 内部规范形态可以用 dict，但只在边界序列化一次；已经是字符串时先验证可解析为 JSON object，不重复 `json.dumps` 导致双重转义。
- 保留 tools schema、call_id、对应 tool message 与完整多轮上下文；首次请求成功不代表三轮历史成功。
- 当前已验证 `qwen3_coder` parser 与 `--enable-auto-tool-choice` 组合优先保留；以实际 tokenizer/template验证，不追逐最新版 parser。
- 延续附件不发送未经验证的 `tool_choice` 的请求路径。模型最终结构化答案仍由同一个 final parser 验证。

vLLM 的自动调用解析与严格结构约束是不同能力，parser支持范围也不同；服务成功启动不保证参数或调用数量总是合法。[S3]

### 7.3 把失败从“所有样本 0 ok”变成可定位事件

逐题至少区分：

```text
natural_final / protocol_error / too_many_calls_per_turn
total_tool_budget_exceeded / max_turns / context_overflow
llm_timeout / tool_timeout / retrieval_error / cancellation
invalid_citation / final_parse_error / infrastructure_error
```

质量分母使用固定全集。策略造成的失败计零；基础设施失败另给比例，修复后可按预先规则重跑完整对应分片，不能只补成功题。timeout也纳入延迟/失败率报告，不能只统计成功请求的低延迟。

### 7.4 结果不可覆盖

建议目录：

```text
outputs/<run_id>/<experiment>/<checkpoint_id>/<split>/<load_id>/
  manifest.json
  episodes.part-00000.jsonl
  metrics.json
  completion.json
```

写入唯一键包括 `run_id/model_fingerprint/experiment/checkpoint/split/load/repeat/question_uid`。分片完成后原子写 `completion.json`，聚合前检查全集唯一性与数量。断点续评只跳过同一模型、语料、工具、契约、采样和负载hash下的已完成键；不能只凭question_uid跳过。

`data_exported` 哨兵改为带依赖hash的 manifest；数据、契约或代码变化即失效。禁止直接清理整个旧输出目录“避免脏数据”，旧产物用于审计和复现。

## 8. P1：16 卡的训练与 rollout 拓扑

### 8.1 先识别实际硬件和 backend

启动前记录 GPU 型号、每卡显存、节点内互联、节点间带宽、CPU可用内存与容器cgroup上限、NVMe空间。A800-80G与H20-141G不能共用一个未经验收的显存利用率配置。

**优先复用当前已经跑通 Qwen3.8 的 backend。** 如果本项目当前是FSDP，就先优化FSDP；如果是Megatron，就先保留Megatron。不能因另一业务仓库使用Megatron便默认本项目也一样。完整模型的 `config.json`、architectures、tokenizer/chat_template、模型revision和实际参数dtype必须入manifest，防止平台别名解析成其他模型。

| 角色 | 默认候选 | 替代候选 | 说明 |
|---|---|---|---|
| actor训练，若已跑通Megatron | TP4、PP1、DP4，CP1、无EP | 已验证支持时TP8、PP1、DP2 | TP组完整放在单节点，DP跨节点 |
| actor训练，若已跑通FSDP | 沿用原分片策略，16卡完整分片 | 已支持时测试FSDP2 | 不在首轮同时换backend；长上下文SP须独立验收 |
| rollout默认 | TP4×4副本，所有16卡分时使用 | TP2×8副本 | TP2每副本权重更多，但副本数更多；以有效episode/s决定 |
| ref | 冻结BF16分片模型，无梯度 | 沿用已验证offload | KL开启时保留ref，不以省前向的方式改变算法 |
| critic | GRPO不新增value critic | — | 不能误启用PPO value网络增加预算 |
| 部署评测 | 固定TP2或TP4，所有方法一致 | 在入围候选上再比较部署拓扑 | 训练吞吐拓扑不等于线上低延迟拓扑 |

TP4×DP4在这里代表16卡Megatron actor候选；FSDP的16卡分片不能简单叫TP4×DP4。rollout的“4副本”指4个模型副本，不是并行工具调用的4个请求。

只做最小拓扑短测：TP4默认，显存通过且rollout占主要瓶颈时再测TP2。TP8仅在actor显存/通信证据支持时考虑，不扫描所有组合。

### 8.2 一套16卡采用同卡分时同步，不预留8卡给训练、8卡给rollout

先沿用框架的hybrid engine与原生offload，明确相位：

```text
rollout完成所有episode并冻结policy_version
→ rollout释放KV/按原生机制sleep
→ actor/ref按需恢复，计算old/ref logprob
→ actor forward/backward/optimizer
→ 训练状态按已验证机制卸载或分片驻留
→ rollout只恢复权重区，分桶同步新权重
→ 更新成功后使旧prefix/KV状态失效
→ 恢复KV，发布新policy_version，开始下一轮
```

顺序是职责示意，具体logprob位于sleep前后以框架实现为准；不得在模型还睡眠时发起普通前向。不是手写一套把所有tensor `.to('cpu')` 的状态搬运器。optimizer master weights、m/v、分片元数据与异步event必须由原生接口一致处理。

vLLM支持sleep与分阶段wake权重/KV；用于RLHF权重更新时，可在权重装载完成后再恢复KV来控制峰值。[S4] 实际verl版本若已封装这一过程，只加计时和准入，不绕过封装重复调用。

若某backend不支持该模型安全offload或权重切换，先尝试原项目已验证路径；短测仍失败则明确16卡阻塞原因。不要承诺靠`empty_cache()`或降低vLLM比例就能解决训练状态重叠。8卡训练+8卡rollout会使训练每卡状态更多，在16卡限制下不是默认补救方案。

### 8.3 显存与主机内存的粗预算

按27B dense参数、BF16参数+梯度、FP32 master+m+v，仅用于核对量级：

```text
BF16 weights:        27e9 × 2 = 54 GB ≈ 50.29 GiB
BF16 gradients:      27e9 × 2 = 54 GB
FP32 master + m + v: 27e9 × 12 = 324 GB
总量：432 GB ≈ 402.33 GiB
```

若梯度实际FP32，总量为486 GB≈452.62 GiB。部分optimizer没有独立master副本，或使用不同精度，因此以上不是实测。27B也可能是产品标称，需要按实际numel重算。

完全16路分片时，432GB/16≈25.15GiB/卡仅是静态状态下界，尚无激活、通信、logits、ref和rollout。Megatron TP4/DP4若只有optimizer按DP分片而参数/梯度按TP复制，按上述假设每卡约为：

```text
weights 54/4 + grads 54/4 + optimizer 324/(4×4)
= 47.25 GB ≈ 44.01 GiB
```

因此不能用“总显存1280GB大于模型54GB”判断训练安全；也不能用FSDP的25.15GiB估算直接套到Megatron。

offload则反向增加CPU峰值。全量训练状态平均分到两节点时，上述总量的一半约201GiB/节点，另加ref、rollout副本、pinned缓冲、checkpoint和进程。实际offload对象可能少于全量，但256GiB限额节点不能无条件认为够。每节点至少预留测得峰值之外20%主机内存；GPU准入建议至少预留`max(8GiB, 总显存10%)`，这是工程目标，实际按碎片和临时峰值调整。

## 9. P1：按证据优化训练主循环

### 9.1 首先补齐分阶段账本

每个outer step记录：

| 时间或计数 | 记录口径 |
|---|---|
| `step_wall_s` | driver从本轮数据取出到下一轮可开始的完整墙钟 |
| `rollout_s` | 含多轮模型请求与工具等待；另记LLM服务总span |
| `tool_queue_s/tool_exec_s` | 每个调用排队/实际执行，不能将并行span简单相加当请求延迟 |
| `old_logprob_s/ref_logprob_s` | 两个前向分开；包含RPC等待的driver边界 |
| `actor_update_s` | forward/backward/optimizer，另拆三段供定位 |
| `weight_sync_s` | wake_weights、转换、传输、后处理、wake_KV分别记录 |
| `checkpoint_s/eval_s` | 记录是否阻塞；避免与step_wall重复计入总预算 |
| `prompt/episode/train_row_count` | 按真实展开方式，防止turn展开使样本数骤增 |
| `assistant_tokens/tool_tokens/prefill_tokens` | 生成量、观测量和每轮累计实际输入计算量分开 |
| `valid_group_rate/active_group_rate` | 协议有效group与奖励非同值group分别报告 |
| `peak_alloc/reserved/device_free` | 所有rank的最大峰值和最小free，不只rank0 |

常规运行使用单调时钟与框架已有计时；CUDA异步kernel需用event或短测profile核实。不要每个小段都全局synchronize，避免计时本身改变生产速度。trace只抽样保留短/中/长episode与失败episode，原始大对象不全部写日志。

### 9.2 优先级一：去padding和动态token批量

- SFT延续附件已跑通的`NO_PADDING`路径，修复过的jagged `.values()` 处理要保留。loss只覆盖assistant应学习的token，不对system/user/tool观测计算SFT损失。
- RL在当前模型与backend支持时启用remove_padding与动态token batch；保留序列边界、position、attention语义、response mask和还原顺序。hybrid/GDN类架构必须单独验证，不能因是Qwen家族便默认通用packing有效。
- `loss下降到0.12`不足以验证监督正确：抽查工具参数、final、引用是否有非零loss token，确认没有只学模板、漏学答案或把tool文本作为目标。
- 先保留现有gradient checkpointing；短测安全后再增大actor token budget。不要同时取消重计算与翻倍micro。

verl提供remove_padding、动态批量和独立前向/反向预算；rollout的副本数、TP和批量也可独立调节。[S1] 本文数值只是本项目起点，并不是上游对27B模型的推荐值。

动态预算默认先用“每GPU计算分组最多约1条最大长度轨迹”的token额度，随后试2条。假设实际最大训练序列16k，可从16384向24576/32768试；模型SP/CP或实现单位不同要相应修正。不得设置预算小于最长样本后靠截断凑过去，也不得因为上游例子给2倍就直接在80G卡上启用32768。

### 9.3 优先级二：old/ref logprob用独立前向预算

无梯度logprob通常可使用比actor更新更大的token batch。分别测试：

```text
M0：当前已跑通批量、当前重计算
M1：M0 + actor动态批量/去padding（若之前未启用）
M2：M1 + old/ref前向token budget各约1.5倍
M3：M2 + actor token budget增加约25%（仅有显存余量时）
```

每个候选先固定真实短/中/长轨迹replay，排除初始化后计时，检查loss与梯度/顺序一致性；只对最佳一项做20步在线GRPO回归。不要为每个小开关再训练200步。

保留old/ref logprob默认语义，不用rollout logprob直接替代作为本轮基础优化。两者可能有temperature、生成裁剪、token mask和权重版本差异；只看相关系数不证明可互换。若将来验证bypass，作为单独算法兼容实验记账。

### 9.4 优先级三：避免为巨大logits/entropy计算额外付费

保持原reward/KL语义。原baseline entropy coefficient为0时，检查是否仍在反向图中构建全词表entropy；保留诊断所需的低频无梯度统计即可。若entropy coefficient非0，不得直接删除该项。CE/logprob优先使用当前已验证的chunked/fused路径，不在第一轮引入新内核。

gradient accumulation下是否每micro都同步梯度，应以实际backend审计。降低同步次数可能增加未分片梯度驻留，必须比较峰值，不能仅凭通信减少就开启`no_sync`。这类更换归约时序的优化单独短测。

### 9.5 优先级四：减少固定开销

1. 训练中同步权重走框架原生分桶传输；不要每个outer step先写54.7GB HF目录，再由vLLM重启读取。
2. 训练过程保持BF16参数和已验证BF16 rollout；检查最终有效quantization配置，不能仅凭dtype字符串断言无FP8转换。
3. 普通checkpoint保存分片训练态；仅每次运行选定末尾或入围点做HF合并。CPU-only导出可在释放GPU后执行，但共享CPU/磁盘竞争计入墙钟。
4. 使用已构建、锁版本的镜像或可复用环境；ninja/flashinfer编译依赖提前装好并预热。缓存成功验证后持久化，不能每次故障后从零安装。
5. 模型先分发到两节点本地缓存，校验hash后启动；tokenize、SFT导出和BM25索引准备在占GPU前完成。
6. 不把伪造GPU矩阵运算“保活”作为实验加速手段；优先申请明确的训练/CPU预处理资源与合理启动窗口。若平台不可避免有保活，记录其资源开销并从有效吞吐中区分。

### 9.6 prefix cache只作为兼容性通过后的优化

多轮历史可复用prefix，可能减少prefill；它不会直接缩短新token decode。[S5] 同episode尽量路由到同一rollout副本，避免迁移后cache命中下降。模型参数更新、模板/历史变更后须使旧cache失效；不能跨policy_version复用旧权重下的KV。

D改写工具观测会改变后续prefix，因此压缩率高不代表一定更快。完整记录cache命中和prefill时间。hybrid状态缓存支持因具体模型/vLLM版本而异，不兼容就保留关闭状态，不把启用它作为16卡能跑的必要条件。

## 10. P1：工具执行和检索服务的稳定性与速度

### 10.1 async executor的最小改造

下面是职责骨架；`validate_independent`、RPC客户端和结果类型必须接入现有实现。它展示如何保持调用顺序、共享episode deadline和显式记录失败，不是可直接替换生产代码的完整executor。

```python
import asyncio
import time

async def execute_turn(calls, *, contract, state, deadline, client, semaphore):
    validate_turn(calls, contract, state.remaining_tool_calls)
    validate_arguments_and_visibility(calls, state.visible_doc_ids)
    validate_independent(calls, state)  # 依赖不合法应报协议错误，不能猜测重排

    async def run_one(call):
        queued_at = time.monotonic()
        remaining = deadline - queued_at
        if remaining <= 0:
            raise TimeoutError('episode_deadline')
        # 排队也包含在全episode deadline内
        async with asyncio.timeout(remaining):
            async with semaphore:
                started_at = time.monotonic()
                remaining = deadline - started_at
                result = await client.execute(
                    call, timeout=min(state.per_tool_timeout_s, remaining)
                )
                return {
                    'call_id': call['id'], 'payload': result,
                    'queue_s': started_at - queued_at,
                    'exec_s': time.monotonic() - started_at,
                }

    if contract.parallel_independent_calls and len(calls) > 1:
        # gather按输入顺序返回；异常也必须写回可观测的失败记录
        results = await asyncio.gather(
            *(run_one(call) for call in calls), return_exceptions=True
        )
    else:
        results = []
        for call in calls:
            try:
                results.append(await run_one(call))
            except Exception as exc:
                results.append(exc)
                # 同轮后续是否继续须遵守统一失败策略，不能A/B各用一套
                break

    return normalize_results_and_failures(calls, results, state)
```

统一失败策略：默认发生首个不可恢复错误即终止该episode并计失败；并行已发出的调用可能仍产生实际成本，要记录并取消/回收。若使用“允许部分工具失败后继续”的策略，A_exec2与B须一致，并为未执行调用生成明确状态，不能漏call_id。取消HTTP等待不保证服务端计算停止，需要工具层支持取消或记录残余执行。

训练runner与eval必须用同一executor。外层episode并发与内层tool并发分别限流，不能`64 episodes × 2 tools`无上限冲击BM25。

### 10.2 检索预热与client生命周期

- 先启动BM25服务并加载索引，固定快照528503 docs是否为当前值；health endpoint就绪不足以代表查询已预热，执行固定少量查询和read探针。
- 沿用附件已修复的per-thread client，或重构为单event-loop async client；两者选一，不让同一个client跨线程/跨loop复用。
- 检索服务与模型服务分别暴露ready与版本；启动模型前就判断语料和索引hash是否匹配。
- 低并发延迟评测固定工具cache策略；主表采用真实服务或统一受控cache，不对B返回缓存而A命中冷查询。
- CPU/Mem并发短测从4、8、16起步；出现排队主导就限制并发，不能只提高HTTP timeout掩盖过载。

## 11. C：证据充分终止学习的最小可验证实现

### 11.1 先学会何时final，再考虑改变reward

建议第一版用**前缀SFT + 原始GRPO质量奖励**。不同时引入独立judge、额外大模型前向、复杂latency reward和新解析协议。现有final动作就是停止动作，不需要再加一次“是否停止”的模型调用。

训练前缀的正例必须同时满足：当前可见证据足以覆盖该训练问题的gold supporting facts、答案可由当前证据支持、输出引用全部可见。gold只在离线训练数据构建中使用，运行时不得读取gold答案或supporting facts。

负例包含：只找到第一跳、同名实体混淆、comparison只覆盖一方、答案词出现但缺关系证据、引用指向未读句子。不能把“出现答案字符串”直接标为证据充分。

对每题选一个最早可靠final前缀，再保留一个继续工具调用前缀作为负例素材；用轨迹内权重归一使每题总权重一致。扩展前缀增加了监督行数和token量，必须报告；若比较固定更新预算，可用加权采样避免C每题因前缀多而获得额外训练次数。

### 11.2 在线策略与误停诊断

在线只根据问题、已见工具结果和自身动作决定继续或final。评估`false_stop_rate`需要事后用标注审计，但不能把该审计结果反馈给测试时策略。质量指标仍覆盖全部问题。

在**训练或开发诊断集**上，对提前final的状态执行一次预算内的反事实继续搜索，统计可恢复的F1/支持事实增益。这个“继续”分支本身有执行成本，应单列诊断GPU·h，不能用于用户请求主延迟。它是可实现的受限探针，不是全知oracle，也不能证明所有漏证据都能被找到。

### 11.3 延迟reward只作为第二版

首版通过后，再比较质量门控的cost penalty。示意：

```text
R_new = R_original - λ × normalized_cost × I(quality达到预设阈值)
```

质量阈值只用于训练奖励；线上不访问gold。`normalized_cost`首选稳定可复现的assistant token/工具调用/轮数代理，不直接用受集群负载影响很大的原始wall time。λ先从很小值如0.01、0.03单独筛选，值域取决于原reward尺度，不能照搬到0.18平均reward却不审计分量。失败样本零cost惩罚也可能诱导failure规避，须检查失败率和质量分布；完整原始失败惩罚保留。

C最终至少比较“前缀SFT、仅cost reward、两者结合”的小规模消融，正式结论不能把reward变化与早停监督的贡献混为一项。

## 12. D：保留证据的轻量工具结果压缩

### 12.1 第一版采用无额外LLM调用的抽取

默认使用问题词匹配/现有BM25句子分数进行句级抽取，优先保留标题、doc_id、原始sentence_id、数值、关系句和适量邻句。正文按原句顺序返回，不给删减后的句子重新编号。压缩器输入仅为问题、当前工具原始返回和已见上下文；不使用gold supporting facts。

建议初始“触发阈值=768 tokens，目标=512 tokens/response，允许约25%可测软溢出”。这是新D策略的起点，不是纯工程开关。若schema/id/必要句已经超额，不切碎句子：返回明确的`compression_overflow`或按既定受控策略保留完整返回，并记录成本。工具原始hard cap沿用共同协议；不能借D压缩暗中减小A/B/C的工具预算。

抽取保留的是模型实际可见句子。引用validator不能因为原始全文在后台缓存里就允许引用被删句子，否则D会获得“不可见证据引用”的假高分。

```python
def compress_observation(question, observation, tokenizer, target_tokens=512):
    # observation.sentences元素须保留原始sentence_id
    scored = score_sentences_without_gold(question, observation.sentences)
    chosen = select_full_sentences_with_neighbors(
        scored, observation, tokenizer, target_tokens
    )
    chosen = sorted(chosen, key=lambda s: s.original_order)
    return {
        'doc_id': observation.doc_id,
        'title': observation.title,
        'sentences': [
            {'sentence_id': s.sentence_id, 'text': s.text} for s in chosen
        ],
        'compression': {
            'version': 'extractive_v1',
            'original_tokens': token_count(observation, tokenizer),
            'visible_tokens': token_count(chosen, tokenizer),
        },
    }
```

此骨架中scorer与select函数需要实现并按schema测试；不要让示例占位函数进入训练后才首次执行。

### 12.2 为什么先压缩新观测，保留历史前缀稳定

第一版只压缩刚收到的工具结果，然后写入历史；不在每轮重写整个旧历史，以减少prefix cache破坏和证据引用漂移。原始结果离线保存用于审计，不进入policy可见上下文。若模型后来需要省略句子，可发起正常read，成本纳入总调用预算。

训练时D必须看到同一个压缩器的结果，不能只在评测时替换工具返回；否则只是分布扰动实验。可额外做同一C模型压缩on/off，作为即插即用兼容性对照，但应与D的适配训练效果分开报告。

### 12.3 必须记录的成本与损伤

| 指标 | 定义 |
|---|---|
| compression ratio | 可见tool tokens / 原tool tokens |
| compressor CPU time | 排队、tokenize、抽取、序列化的完整额外时间 |
| evidence retention | 事后检查原可见gold证据中仍可见的比例；只作评测诊断 |
| repeated read rate | 被删内容导致额外read的比例和耗时 |
| cumulative prefill | 每次LLM请求实际输入长度之和，不只最终上下文长度 |
| final latency benefit | 压缩后总请求时间与同负载C对照的差，含压缩器自身成本 |

只有省下的prefill/调度成本大于压缩与补读成本，D才是有效加速；“token少30%”不能自动写成“latency降低30%”。

## 13. 参数配置：快速档、确认档、正式档

### 13.1 继承项与新协议必须分开

附件未提供完整reward、LR、batch、模型context和GPU型号。实施时先导出旧A/B的resolved配置：**验证纯工程提速时，reward、KL、采样、LR轨迹和任务预算全部继承。** 下表提供的是在无法复用完整旧配置时，新建`abcd16_v1`受控协议的明确起始值；所有组一起使用，不能只给优化组换参后与旧分数直接比较。

| 项目 | 快速筛选 q80 | 确认 q120 | 正式 f200 起点 |
|---|---:|---:|---:|
| GPU | 2×8=16 | 同左 | 同左，按实测预算排程 |
| 参数更新精度 | BF16完整微调 | 同左 | 同左 |
| rollout权重精度 | 已验证BF16、禁用未声明量化 | 同左 | 同左 |
| 训练问题母集 | 配对4096 | 相同 | 配对8192仅在数据充分时；否则保留4096 |
| SFT global batch（轨迹槽位） | 64 | 64 | 64 |
| SFT updates | 64，即4096槽位 | 默认复用q80的SFT | 128仅在使用8192时；否则按实题数计算 |
| SFT LR | 1e-5 | 同左 | 同左或独立LR选择实验 |
| SFT schedule | warmup4步后constant | 同左 | 沿用同schedule，确保共同前缀一致 |
| RL prompts/outer step | 16 | 16 | 16 |
| GRPO group n | 4 | 4 | 主表4；仅入围方法另测8 |
| rollout episodes/outer step | 64 | 64 | 64 |
| 逻辑global PPO mini | 64 episodes | 同左 | 同左 |
| PPO epochs | 1 | 1 | 1 |
| 预期optimizer updates/outer step | 1，运行时核实 | 1 | 1 |
| RL outer steps | 80 | 120 | 200；平台/质量趋势未稳定则说明不足 |
| RL actor LR | 1e-6 | 同左 | 同左 |
| RL schedule | warmup10个optimizer updates后constant | 同左 | 同左 |
| AdamW betas / eps / wd | (0.9,0.999) / 1e-8 / 0 | 同左 | 同左 |
| grad clip | 1.0 | 同左 | 同左 |
| PPO clip ratio | 0.2 | 同左 | 同左 |
| reference / KL | 每组自身SFT作为固定ref；KL loss coeff=0.001 | 同左 | 同左；系数单独调优需重建对照 |
| KL estimator | 沿用已验证实现；无旧值时先用已支持的k3类实现 | 同左 | 同左 |
| reward中另加KL | 关闭，防止与KL loss双算 | 同左 | 同左 |
| entropy coeff | 0，新协议起点 | 同左 | 同左；非零旧值不能作纯工程删减 |
| rollout sampling | temperature0.7、top_p0.95、top_k=-1/禁用 | 同左 | 同左 |
| no-thinking | true，确认template和服务实际生效 | 同左 | 同左 |
| 训练主seed | 42 | 42，再对入围组43 | 建议42/43/44 |
| 小验证 | step0/40/80，dev128 | step0/40/80/120 | 每50步dev128，末尾dev1024 |
| 完整恢复checkpoint | 每40步+末尾 | 每40步+末尾 | 每50步+末尾 |
| HF合并导出 | 只选定末尾1个 | 只选定末尾1个 | 最终/入围点，不全量逐点导出 |

q120可以从q80完整checkpoint恢复，继续40步；这是相同协议下的继续训练。新seed必须从相同SFT起点独立启动，不能从seed42末尾改随机种子当seed43。

SFT对C的多前缀数据采用按题归一和采样，故“64步=4096槽位”不自动等于覆盖所有C监督行；报告真实题覆盖和token暴露。标准SFT如果4096轨迹、无重复且batch64，64步才恰为1epoch。

**已有B旧模型只用于恢复有效结果和探索，不与新q80严格A当作等预算主表。** 两者的训练数据/步数不同，正式比较要重建共同协议，或明确用已有B parent建立后续匹配分支。

### 13.2 长度、任务与服务参数

以下为新受控协议的起点；如果旧基线p99长度超出，先按已有任务上限运行并重新计算时长，不能为了16卡目标偷偷缩预算。

| 参数 | 起点 | 调整规则 |
|---|---:|---|
| model最大上下文 | 16384 tokens | 先确认模型支持；基线context溢出>1%则检查长度或统一上调 |
| 初始prompt上限 | 2048 tokens，含system/tools模板 | 超限报错并留样；不得自动删问题 |
| episode assistant累计生成上限 | 4096 tokens | 包括所有调用参数、final和控制文本 |
| 单回合生成上限 | 1024 tokens | adapter须区分单轮与episode；达到上限保留失败信息 |
| 最大训练拼接序列 | 16384 tokens | 包括全部tool observation；不能仅以prompt+response两字段估算 |
| 总工具调用预算 | 16 | A/B/C/D一致；旧协议不同则做整体版本变更 |
| assistant回合上限 | 16，含final | A/B/C/D一致；防止每轮2次导致隐藏预算优势 |
| tool原始hard cap | 新协议建议1024 tokens/response | A/B/C共用，D从同一原始返回抽取；旧值不同须整体重评 |
| search/read参数 | 原项目固定快照及实际top-k | 不凭空修改top-k，只为速度降低检索深度是另一实验 |
| 单tool timeout | 15s | 先短测，真实服务p99更高则统一调整 |
| episode deadline | 180s | 包括排队/LLM/tool；吞吐评测先按负载校准，不按模型组改 |
| transient retry | 最多1次 | 只重试明确定义的可恢复错误，记录耗时和重试成本 |
| rollout TP | 4 | 容量通过后与TP2短测，保持每TP组节点内 |
| vLLM max_num_seqs/replica | 16 | 先保守，与64 episode和工具等待共同校准 |
| max_num_batched_tokens | 4096 | 这是单调度步token批量，不是model context上限 |
| chunked prefill | 仅当前模型/版本支持时启用 | 不支持则取消此开关并校准batch与context |
| gpu_memory_utilization | 0.50，起点 | 同卡训练下按全相位峰值试0.55/0.60，不自动升0.9 |
| prefix caching | 兼容性通过后启用 | 参数更新必须失效；入围组固定同策略 |
| CUDA graph | 沿用已验证设置 | 初始化过慢/峰值高时短测eager；两组统一后重测速度 |
| 工具服务最大并发 | 16，起点 | 训练与评测外层限流，依据CPU/队列实测 |

工具观测很多时，16k很可能先于总生成预算用尽；报告`context_overflow`。采用不同上下文上限属于任务预算变化，不能称纯工程加速。若最大样本长于dynamic token预算，必须增预算或改成合法的单样本处理路径，不能直接过滤困难样本。

### 13.3 逻辑配置YAML示例

**这是建议新增的项目级schema，需由`config_adapter`编译到当前verl与服务配置；不要原样作为verl原生YAML运行。** YAML本身可解析，`inherit_from_verified_baseline`是适配器必须实现的显式模式，旧奖励配置不存在时应拒绝启动并要求先重建reward基线，不能回退上游默认reward。

```yaml
schema_version: abcd16_v1
experiment: B
seed: 42
resources:
  nodes: 2
  gpus_per_node: 8
  colocated_sync: true
precision:
  train_parameters: bfloat16
  rollout_parameters: bfloat16
  deployment_quantization: separate_fp8_validation
data:
  paired_question_target: 4096
  sampling_seed: 42
  require_distinct_question_ids: true
  require_split_overlap_audit: true
contract:
  max_calls_per_turn: 2
  max_total_tool_calls: 16
  max_assistant_turns: 16
  parallel_independent_calls: true
  early_exit: false
  compression: none
length:
  max_model_context_tokens: 16384
  max_initial_prompt_tokens: 2048
  max_episode_generated_tokens: 4096
  max_turn_generated_tokens: 1024
  max_training_sequence_tokens: 16384
  original_tool_response_hard_cap_tokens: 1024
sft:
  global_trajectory_batch: 64
  stop_optimizer_updates: 64
  learning_rate: 0.00001
  warmup_optimizer_updates: 4
  schedule_after_warmup: constant
  assistant_only_loss: true
  no_padding: true
rl:
  advantage_estimator: grpo
  prompts_per_outer_step: 16
  group_n: 4
  desired_global_episode_mini_batch: 64
  ppo_epochs: 1
  desired_optimizer_updates_per_outer_step: 1
  stop_outer_steps: 80
  learning_rate: 0.000001
  warmup_optimizer_updates: 10
  schedule_after_warmup: constant
  clip_ratio: 0.2
  grad_clip: 1.0
  actor_micro_batch_initial: 1
  dynamic_token_batching: true
  actor_token_budget_initial: 16384
  old_logprob_token_budget_initial: 16384
  ref_logprob_token_budget_initial: 16384
  gradient_checkpointing: true
  reward_config_mode: inherit_from_verified_baseline
  add_latency_reward: false
  use_kl_loss: true
  kl_loss_coefficient: 0.001
  use_kl_in_reward: false
  reference_policy: own_sft_checkpoint
  entropy_coefficient: 0.0
optimizer:
  name: adamw
  betas: [0.9, 0.999]
  eps: 0.00000001
  weight_decay: 0.0
rollout:
  backend: vllm
  tensor_parallel_size: 4
  temperature: 0.7
  top_p: 0.95
  top_k: -1
  enable_thinking: false
  max_num_seqs_per_replica: 16
  max_num_batched_tokens: 4096
  gpu_memory_utilization: 0.50
  require_prefix_cache_compatibility_check: true
runtime:
  episode_deadline_s: 180
  per_tool_timeout_s: 15
  max_tool_concurrency: 16
  max_transient_retries: 1
monitor:
  dev_subset_questions: 128
  eval_outer_steps: [0, 40, 80]
checkpoint:
  every_outer_steps: 40
  save_final: true
  save_full_training_state: true
  hf_export: selected_final_only
compression:
  mode: none
  trigger_tokens: 768
  target_tokens: 512
  preserve_original_sentence_ids: true
```

A/B/C/D差异只放以下覆盖层，其余参数继承同一基础配置：

```yaml
# A覆盖
experiment: A
contract:
  max_calls_per_turn: 1
  parallel_independent_calls: false
  early_exit: false
  compression: none
```

```yaml
# C覆盖：启用前缀监督数据；首版不改reward
experiment: C
contract:
  early_exit: true
data:
  sft_variant: evidence_prefix_v1
```

```yaml
# D覆盖：在C策略上使用同一离线/在线压缩器
experiment: D
contract:
  early_exit: true
  compression: extractive_v1
data:
  sft_variant: evidence_prefix_compressed_v1
compression:
  mode: extractive_v1
```

adapter需深度合并这些覆盖层，禁止YAML浅覆盖丢失`max_total_tool_calls`等字段。`early_exit=false`表示没有额外证据前缀训练/早停机制，**不禁止A/B正常输出final**。

## 14. 逻辑参数映射到verl：最容易再出错的位置

上游配置字段可作为定位入口，不代表当前fork与文档完全相同。以下映射需在锁定commit检查，导出完整resolved配置后由运行时对象再次验证。[S2]

| 逻辑字段 | 常见verl入口 | 必须核对 |
|---|---|---|
| prompts/step=16 | `data.train_batch_size` | 实际数据loader产出16个不同prompt |
| group_n=4 | `actor_rollout_ref.rollout.n` | group按同question+policy_version归组，不跨题 |
| GRPO | `algorithm.adv_estimator` | 没有误建critic，group标准化与mask正确 |
| global episode mini=64 | `actor_rollout_ref.actor.ppo_mini_batch_size` | 某fork会再乘n，不能不看代码直接写64 |
| PPO epochs=1 | `actor_rollout_ref.actor.ppo_epochs` | 实际optimizer.step计数=预期 |
| actor micro=1 | `actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu` | 动态batch打开后以token预算为准 |
| actor动态token预算 | `actor_rollout_ref.actor.use_dynamic_bsz` / `ppo_max_token_len_per_gpu` | 单位是每GPU还是每模型并行group，SP系数如何处理 |
| old-logprob预算 | `actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu` | old/ref前向不能意外沿用actor micro限制 |
| ref预算 | `actor_rollout_ref.ref.log_prob_max_token_len_per_gpu` | 同时启用对应动态batch设置 |
| remove padding | `actor_rollout_ref.model.use_remove_padding`及actor路径 | 此模型和backend确实执行了该路径 |
| RL LR | `actor_rollout_ref.actor.optim.lr`等 | horizon、warmup单位为optimizer update还是outer step |
| max_model_context | rollout backend/model字段 | 不等价于`data.max_prompt_length` |
| 单轮/episode生成上限 | 多轮agent-loop与rollout sampler两处 | response_length在当前实现的真实含义 |
| TP4 rollout | `actor_rollout_ref.rollout.tensor_model_parallel_size` | 每副本4卡，4副本完整使用16卡 |
| 保存频率 | `trainer.save_freq` | 附件已证实需显式映射；不能停留在平台env |
| 停止80步 | `trainer.total_training_steps`或当前driver等价项 | epoch上限不提前结束，LR不因stop改写 |
| checkpoint恢复 | trainer/worker restore入口 | 恢复optimizer/RNG/sampler/ref/scheduler，非只加载模型 |

### 14.1 batch与optimizer计数的强制断言

本协议逻辑目标：

```text
16 prompts × 4 rollouts = 64 episodes/outer step
global mini = 64 episodes
PPO epochs = 1
因此每outer step恰好1次optimizer update（不含显式跳过）
```

如果worker初始化把`ppo_mini_batch_size`乘以n，则原生配置先填16；若不乘，填64。必须读取实际运行时mini size，再决定映射。不能同时乘两次得到256或把mini写太小导致每步多次更新。

某些多轮实现把每个assistant turn变成一条训练row；64 episode可能对应数百row。此时需按episode聚合权重与优势，防止长轨迹得到成倍优化权重。日志同时打印`episodes=64、turn_rows、loss_tokens、optimizer_step_delta`。

静态batch示例：Megatron TP4/DP4，每DP replica分到16 episode，micro1对应16次累积；FSDP16路数据并行分到4 episode，micro1对应4次累积。动态token batch的micro数量会变，归一化必须保持预期样本/token权重。SP或turn展开存在时上述算术要重新打印确认。

### 14.2 不要把80步“短跑”改成另一个LR实验

如果沿用旧200步cosine schedule，停止80步时仍使用原schedule的前80步；恢复到120步继续同一轨迹。只有从零新建本指南的constant协议时才使用warmup10后constant，并对全部组一致应用。

停止步数、scheduler horizon、warmup单位应分开保存。通过导出前120步LR序列确认q80与q120共同前缀一致。只恢复model时须命名为“重新启动适配训练”，不能称完整resume。

### 14.3 有效group决定学习速度

GRPO在同题全部rollout奖励相同的group上可能没有任务优势信号。每步记录有效/无效/奖励全零/全相同group，以及各分层数量。`group=4`是本方案计算预算选择，不是附件已知GRPO原值。

若active group长期很低，先检查reward链是否读到真实答案、工具和引用，再分析题目难度。不能立即用动态过滤丢掉所有低奖励题；这会改变训练分布。增加n至8会翻倍episode预算，应作为独立训练预算对照，不能隐瞒额外算力。

## 15. 评测：同时服务论文分析与业务落地

### 15.1 先恢复已有B结果

优先顺序：

1. 修复`eval_driver`实验契约并做32题覆盖search+search/search+read/read+read的真实回归。
2. 对base、B-SFT、B-RL在dev_monitor128上各评一次，检查natural_final、协议有效率、引用可见率和失败分布。
3. B-SFT/B-RL通过后跑dev_quality1024；同一个B-RL分别用A_exec2/B执行，在latency256并发1下测一次。
4. 若模型质量很差，先审查实际轨迹、奖励与loss mask，不立即投入C/D训练。

旧A的0 ok不是模型答题质量为0的证据；它混合了监督违约与严格评测拒绝。原始strict A主表必须使用合法数据重建模型，不能只把eval上限放宽后追认。

### 15.2 latency的两个负载档

| 档位 | 设置 | 主要回答 |
|---|---|---|
| 低负载 | client并发1、固定模型TP、相同warmup | 单请求关键路径是否缩短 |
| 业务负载 | 并发8起步，固定到达过程与总请求；必要时再加16 | 工具并行/压缩是否改善吞吐或加重排队 |

并发固定的closed-loop测试和固定QPS的open-loop测试分别报告；业务最终建议补一个预设QPS的open-loop，不以动态降低到达率隐藏P95。服务器预热、模型加载不计入稳态请求延迟，但单列冷启动时间；请求的LLM/tool排队计入端到端。

基础设施相同、模型精度相同、检索cache状态策略相同、最大预算相同。warmup用不在计分集的小样本，A/B/C/D顺序轮换以降低集群漂移影响。训练期间不要同时在同GPU跑主表latency。

### 15.3 指标定义

| 维度 | 必须输出 |
|---|---|
| 问答质量 | 官方EM/F1、supporting-fact P/R/F1、joint，固定原始分母 |
| Grounded success | 明确项目规则，例如EM=1且gold支持覆盖且所有引用可见；若已有定义则沿用 |
| 业务质量 | 业务目标recall与其分母、引用正确率；不能把公开QA EM当成业务recall |
| 有效性 | natural_final、protocol_valid、citation_visible、各类失败比例 |
| 推理成本 | 全请求latency均值/P50/P95、可选P99，token、轮数、工具调用、重试 |
| 关键路径 | LLM prefill/decode、工具排队/执行、压缩、服务队列、串并行overlap |
| 训练成本 | wall time、GPU·h、有效episode/小时、有效group/小时、实际训练token |
| C风险 | false stop、误停后可恢复收益、bridge/comparison漏证据 |
| D风险 | evidence retention、重复read、压缩耗时、cache命中变化 |

latency256适合筛选P50/P95，P99只有很少尾部样本，正式P99应增加到至少约1000–2000请求并报告不确定性。超时用deadline下的观测时长和失败标记进入主账，另报成功子集延迟；不能把超时当成已知真实完成时间，也不能从分母中删掉。

### 15.4 逐题配对统计，不用单次均值判断“无损”

逐题保存同一question_uid的质量与延迟，做10000次配对bootstrap；latency差异以每题重复的中位数或预先固定的汇总量为单位，不能把同一题多次请求当独立题扩充样本量。多个训练seed先报告每seed结果，再报告均值/方差；正式区间可使用分层bootstrap，不把所有episode混池掩盖seed波动。

开发阶段建议的入围门槛（不是已证实的统计结论）：

- dev1024：F1点估计相对基线下降不超过1pp，supporting-fact F1下降不超过2pp，协议失败率无明显增加。
- latency256：低负载P50至少改善10%或P95至少改善10%，且另一个指标不出现明显恶化；目标值用于筛选，正式业务收益阈值按SLA固定。
- 不满足质量置信区间要求时标为“证据不足”，不是“已无损”。1024题通常不足以证明所有1pp非劣，增加样本或报告区间。
- 入围后在独立业务测试上用预先设定的recall非劣界限复核。业务recall不得显著下降只是必要条件，具体阈值由实际产品要求给出。

最终checkpoint按预注册规则选，例如固定末尾，或在固定dev监控点中先满足质量约束再选最低延迟；选择规则与搜索次数进入报告。不可用holdout挑checkpoint再报同一集合上的“最终无偏成绩”。

## 16. 面向分析型顶会论文：值得形成的核心结论

单纯“并行两次调用更快”“压缩token更少”很容易成为工程常识。更有价值的问题是：**给定任务依赖结构、证据充分性与实际服务开销，哪种优化在何种条件下有效，何时失效，如何以可测指标预测收益。** 投稿档次不能由实验数量或速度保证，需要形成可复现、有解释力的新发现。

### 16.1 三个研究问题

| 研究问题 | 实验 | 能支持的结论 |
|---|---|---|
| RQ1：工具并行收益由什么决定？ | 同B模型A_exec2/B；按独立调用对比例、tool占比、难度分层 | 分离调度加速与策略学习的贡献，找出并行失效区间 |
| RQ2：多做的轮次何时无收益？ | B/C配对；最早可靠证据前缀、误停与继续诊断 | 证据充分性、冗余搜索与质量风险之间的关系 |
| RQ3：观测压缩何时缩短端到端时间？ | C/D；上下文长度、cache命中、补读与压缩成本 | token缩减与真实延迟收益之间的条件关系 |

### 16.2 请求关键路径模型

在逐轮同步agent且同轮独立tool并行的简化条件下：

```text
T_request = Σturns (T_llm_turn + T_tool_critical_path + T_compress)
          + T_queue_and_runtime

同轮两工具串行：T_tool_critical_path ≈ t1 + t2
同轮两工具并行：T_tool_critical_path ≈ max(t1, t2) + scheduling_overhead
```

相同B模型、相同工具输出的理想串并行差约为`min(t1,t2)`减调度开销；在线资源争用会改变`t1/t2`，所以要用实际并发重测。

若原请求中可理想二路并行的时间占比为f，则理想总加速上限为`1/(1-f+f/2)`。例如f=0.2时约1.11倍；工具本来很快时，只靠工具并行很难显著提升总延迟。这个式子是分析假设下的上界，不是对模型的新测量。

C主要改变求和项数量；D主要改变未来轮的prefill长度与压缩开销。三者共享同一关键路径，不能把各自加速比相乘当作D预期收益。

### 16.3 最小额外分析矩阵

| 轴 | 建议取值 | 成本控制 |
|---|---|---|
| 工具延迟 | 实际BM25；另加0/100/500/1000ms受控延迟 | 固定128题诊断，注入延迟单列，不冒充真实业务 |
| 请求负载 | 并发1/8；入围时再测16或固定QPS | 相同服务资源与到达轨迹 |
| 证据/上下文长度 | 原数据短/中/长分位桶 | 使用自然桶，不凭截断问题制造短上下文 |
| 调用依赖 | 独立search对、依赖read链、comparison/bridge | 人工审计少量样本验证自动标签 |
| 学习阶段 | base/SFT/RL | 首先沿用已有B产物，其他组只对入围模型补齐 |
| 模型泛化 | 27B主线；一个已验证工具能力的较小模型或另一家族 | 在主要结论明确后补，不把单模型结论写成普适规律 |
| 数据泛化 | Hotpot/MuSiQue + 独立真实业务集 | 公开集的EM与业务recall分别报告 |

基于固定轨迹DAG与实测span重排，可构造调度收益探针；但真实在线策略会分叉、队列会变化，不能把回放得到的下界当作已实现的在线latency。

### 16.4 消融与负结果

- B：同checkpoint executor串/并行；严格A/B训练策略差异。两个问题分别回答。
- C：证据前缀监督有/无；小cost penalty有/无。已经训练早停的模型不能简单将flag关闭就视为B，final后强行继续是反事实探针，会改变策略。
- D：同C模型直接启用压缩的即插即用结果；D适配训练后的结果；随机/固定头部截断的成本相近基线。压缩基线只用于研究对比，不进入业务默认链。
- 独立性检查：B并行可能增加瞬时CPU排队，C可能漏comparison证据，D可能破坏prefix命中或触发补读。无收益/负收益区间是分析论文的重要数据，应完整保留。

不必首轮做完整`2×2×2`训练矩阵；先用关键对照定位机制。若主张存在交互效应，正式实验再做有针对性的组合，并报告不同组合实际训练token、额外前缀监督与适配次数。

### 16.5 训练预算公平性的两条路线

**路线一，论文主表优先：** A/B/C/D从同一原始BF16基座独立开始，使用同问题母集、可解释的数据变换、相同SFT更新/采样权重与相同GRPO outer预算。记录每组实际token和GPU·h；相同步数不自动等算力，必要时补等GPU·h曲线。参考模型各自固定SFT，且明确这使KL锚点随SFT策略变化。

**路线二，业务迭代优先：** 复用共同B checkpoint，分别分支为B继续训练控制组、C适配、D适配，给相同额外更新预算。若D继承C再训练，比较D时必须给C相同额外训练预算的控制组；不能将D累计更多更新的收益全算为压缩。分支实验只回答“共同parent之后的适配效果”，与路线一单独列主表。

首次建议：先复评旧B用于诊断，随后按路线一跑q80单种子筛选；若数据构建工期过长，日常业务采用路线二并清楚命名。不要把旧B200步、重建A80步、C/D各继续80步拼成“等训练预算A/B/C/D”主表。

## 17. 业务接入：按可验证收益逐项启用

| 阶段 | 交付 | 通过条件 |
|---|---|---|
| 离线修复 | 有效B评测、合法A、可复现runner | 格式/引用链和失败分母可信 |
| 调度接入 | independent calls并行，可配置串行回退 | 固定质量与负载下延迟收益，工具服务不过载 |
| C策略 | 证据充分后自然final | 业务recall/引用质量在预设界限内，误停分层可接受 |
| D压缩 | extractive_v1、可见句ID、原始结果审计 | 延迟净收益，证据保留和补读率可接受 |
| FP8部署验证 | BF16训练后的量化候选 | 同checkpoint量化前后格式、质量、latency分别复评 |

本方案不假设真实业务只有BM25。若业务工具为公网搜索、页面读取、多源检索，必须保留真实工具延迟、失败/限流和查询分布进行独立测试。固定语料上的收益只能作为候选机制证据，不能直接当成业务上线收益。

FP8只在后训练完成后的部署阶段介入。保存量化配置、校准数据与模型指纹；A/B/C/D先在同BF16精度比较，再对入围组做BF16/FP8交叉。不能将更低精度与B/C/D同时改变后只给一个加速比。

业务回退点分别是：关闭工具并行的executor开关、使用上一版无C策略checkpoint、关闭D压缩且加载匹配训练/验证过的策略。C已经写入模型策略，不能保证一个运行时开关就把它恢复成B。

## 18. 执行顺序与16卡准入门槛

### 18.1 阶段0：CPU侧准备，尽量不占训练卡

1. 冻结旧A/B产物与manifest，查明旧RL实际GPU数、backend和完整配置。
2. 实施统一contract、HTTP适配、结果版本隔离；先做离线replay和32题真实工具回归。
3. 预取模型、锁定镜像/依赖、安装ninja并预热已知JIT路径；先使检索服务ready。
4. 构建配对母集、dev128与C/D数据版本，核实loss mask/可见引用/题目重叠。

以上失败先修复，不提交小时级训练重试。

### 18.2 阶段1：真实16卡容量与速度校准

依次执行：

1. **3个完整outer steps**：必须跨过首次真实optimizer.step、sleep/wake、权重同步、下一轮rollout；只跑前向不算显存通过。
2. **20步在线测试**：覆盖真实短/中/长轨迹，至少一次checkpoint→恢复；统计峰值、host RSS、step阶段分解和有效group。
3. 最长合法上下文单独做一次前向+反向+下一轮rollout，确认最坏长度可执行；不能只用平均长度证明容量。
4. 用去除初始化后的step均值与长尾修正估算q80/q120 ETA；初始化、保存和eval另计。

| 门槛 | 建议标准 | 不通过时 |
|---|---|---|
| 协议链 | 32题中基础设施协议错误为0；模型自身非法输出单列 | 先修协议，不跑长任务 |
| GPU容量 | 各rank都满足实测峰值余量，无逐步增长 | 原生offload、减动态micro/graph预算，保留任务预算 |
| CPU容量 | cgroup/主机可用内存有余量，无swap/OOMKill | 减重复副本和buffer、调整原生offload；记录16卡限制 |
| 权重一致 | 下一轮所有引擎policy_version一致，旧KV失效 | 修同步，禁止异步混版本rollout |
| 批量计数 | 16 prompts、64 episodes、预期optimizer_delta=1 | 修adapter，不能靠表面step速度验收 |
| 学习有效性 | reward分量真实、assistant mask正确、有active groups | 修reward/数据，不能把零梯度快跑当加速 |
| 速度目标 | mean step争取≤120s；≤240s时重新排48–72h预算 | 按占比优化；必要时缩本轮候选矩阵并明确未完成项 |

如果最长样本容量无法通过，不能悄悄过滤后继续主表；可建立明确的短上下文开发协议单独筛选，但要用原任务预算另行验证，且原16卡目标仍标为未解决。

### 18.3 阶段2：快速筛选，不一次展开所有实验

建议顺序：

1. 旧B的base/SFT/RL开发集复评 + A_exec2/B调度对照。
2. 合法A的SFT64→GRPO80，得到可信严格基线。
3. 新协议B的SFT64→GRPO80，作为等预算A/B对照；旧B无需为“恢复分数”而重训，新B是公平预算实验。
4. C快速版；只有B/C质量门槛通过或问题可定位后再进入D。
5. D快速版；输出开发集质量、latency、成本、误停和证据保留报告。

每组step0/40/80用固定dev128。出现基础设施错误全灭立即停止该作业做局部修复；出现模型质量下降则保留结果、分析轨迹，不能一律当infra重试。只对明确可恢复的失败自动重试一次，checkpoint优先恢复，不重新采全池数据。

### 18.4 阶段3：只对入围候选加预算

q80方向明确后继续至q120；q120仍改善再f200。正式建议至少3个训练seed，报告全部点，不只最佳seed。对某一优化没有效果的结论，须确认学习预算足以表达该机制；80步无收益只意味着“快速预算下未观察到可靠收益”。

## 19. 必要验证清单：验证真实不变量

这些检查针对当前已有的实质故障，不要求为每个配置开关写镜像单元测试。

| 检查 | 具体构造 | 失败意味着什么 |
|---|---|---|
| contract正反例 | A双调用应拒；B双调用应合法；总预算超限应拒 | 训练与评测口径仍未统一 |
| HTTP三轮 | search→read→final，含双调用和JSON arguments历史 | 首轮请求通过仍不足以证明链路可用 |
| executor等价 | 同初始状态、同静态工具结果，串/并行按call_id得到相同内容和顺序 | 调度对照混入语义变化 |
| 数据配对与泄漏 | 同question ID集合、distinct计数、训练与评测交叉检查 | 对照可能只比较不同题目难度 |
| SFT/RL mask | 人工抽查参数、final、tool观测与padding的loss位置 | 学习信号与速度统计不可信 |
| token batching还原 | 固定batch静态/动态的loss、梯度量级和样本顺序相符 | packing或归一化改变目标 |
| C输入审计 | 推理轨迹中没有gold字段；只读visible evidence | 早停性能可能来自标注泄漏 |
| D引用审计 | 删除句子不可引用、原始ID不重排、补读有真实成本 | grounded指标被后台原文“补全” |
| checkpoint恢复 | 完整恢复后LR、sampler位置、ref、policy_version和下一个batch一致 | 不能将model-only加载当resume |
| 结果完整性 | 每split全集计数、无重键、旧run未覆盖 | 主表可能混版本或只统计成功样本 |

数值等价不要求逐bit一致；以相同有效目标、误差可解释且梯度/更新合理为准。分布式非确定性变化时保留对照和容差依据，不能给一个未经校准的统一阈值。

## 20. 交给代码实施者的任务单

### P0：先恢复可信结果

- [ ] 导出旧A/B真实模型身份、GPU数、backend、reward和生效配置。
- [ ] 引入统一ExperimentContract，移除eval_driver的A硬编码。
- [ ] 保留严格A，新增A_exec2调度干预，training/execution contract分开记录。
- [ ] 统一HTTP参数序列化，跑三轮真实工具回归。
- [ ] 评测改run_id目录、完整键断点、全集分母和失败分类。
- [ ] 修复B评测并获得base/B-SFT/B-RL的有效开发集分数。

### P1：让16卡快速档稳定跑

- [ ] 构建4096目标配对题母集，数量不足共同缩小并记录分层变化。
- [ ] 建立项目级逻辑YAML与verl适配器，拒绝未知/未生效参数。
- [ ] 增加phase账本、实际批量/optimizer计数和全rank GPU/CPU峰值。
- [ ] 复用当前backend，验证同卡分时、原生offload和权重/KV切换。
- [ ] 保留已修复NO_PADDING/jagged逻辑，审计assistant loss mask。
- [ ] 仅短测去padding、动态token budget、独立old/ref前向预算。
- [ ] 保存完整训练态每40步+末尾，HF仅导出选定checkpoint。
- [ ] 通过3步+20步+最长合法样本后，再提交80步任务。

### P2：验证C/D并形成分析结果

- [ ] C前缀数据含充分证据正例与缺跳/歧义负例，推理不访问gold。
- [ ] D使用固定抽取器，保留原句ID，训练与推理同实现。
- [ ] 输出A/B/C/D开发集配对质量、延迟和成本表。
- [ ] 补A_exec2/B调度结果、C误停探针、D补读和prefill分析。
- [ ] 入围后q120/f200、补seed、限频holdout和独立业务recall。
- [ ] 最终BF16→FP8部署交叉验证，不混入方法主表。

## 21. 本轮必须交付的报告格式

每个作业在开始时写`run_manifest.json`，结束时写`decision_report.md`。至少包含：

```text
1. 代码commit/diff hash、镜像、依赖、模型/语料/tokenizer指纹
2. training/execution contract、数据manifest、seed、parent checkpoint
3. 实际硬件、训练/rollout拓扑、精度、显存/主机峰值
4. SFT更新数、RL outer/optimizer更新数、实际prompt/episode/token
5. 阶段墙钟、GPU·h、数据准备/排队/重试/导出是否包含
6. 全集质量指标、失败分布、逐题配对结果、质量区间
7. 并发1/8的P50/P95、成功子集与全请求账、超时与队列
8. C误停/D证据保留/补读/压缩开销/前缀命中
9. 相对共同基线的变化、可解释限制、是否继续到120步
10. 未完成项：不要将缺失正式测试、第二模型或多seed写成已验证
```

首次运行不要预填新模型EM/F1、recall或加速百分比。附件只有base×Hotpot等少量有效结果，当前不能给出C/D的真实收益，也不能保证最终投稿等级。

## 22. 参考依据与版本说明

本文的实验状态和历史耗时来自用户附件；此前两份WM/SARL/MSA方案仅用于识别不同运行口径，本文没有把其32卡性能继承为本项目事实。

以下上游资料于2026-11-20核查，仅支持相应功能和配置含义，不支持本文的时长、显存或效果目标。实施必须锁定实际fork的commit，文档`latest`不是升级指令：

- [S1：verl Performance Tuning Guide](https://verl.readthedocs.io/en/latest/perf/perf_tuning.html)：remove_padding、动态batch和rollout调优的功能入口。
- [S2：verl Config Explanation](https://verl.readthedocs.io/en/latest/examples/config.html)：train batch、PPO mini/micro、epochs等原生配置语义；仍需核对fork运行时归一化。
- [S3：vLLM Tool Calling](https://docs.vllm.ai/en/latest/features/tool_calling/)：工具调用parser、自动调用与结构约束支持范围。
- [S4：vLLM Sleep Mode](https://docs.vllm.ai/en/latest/features/sleep_mode/)：sleep及分权重/KV唤醒、RLHF权重更新流程。
- [S5：vLLM Automatic Prefix Caching](https://docs.vllm.ai/en/latest/features/automatic_prefix_caching/)：prefix复用减少prefill，收益依赖历史共享和模型支持。




