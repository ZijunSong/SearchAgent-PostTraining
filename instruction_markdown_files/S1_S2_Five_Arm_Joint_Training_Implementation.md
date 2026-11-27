# Search Agent 的 System 1 / System 2 五路训练对比：代码实现说明

版本：v1.0；资料核查日期：2026-11-03。

本文面向实现实验的 coding agent。目标是得到可复现、可审计的五路对比结果，判断：小型搜索决策模型与大型推理生成模型共同训练，是否比单独训练或分别训练后组合更有效。

**建议主线：verl + vLLM 负责 S2 的多轮生成与分布式训练，SearchJev + Transformers/PEFT 负责 S1 的选项概率与 LoRA 更新，复用 Search-R1 的检索服务、数据处理与答案评分。新增代码集中在统一搜索循环、事件记录、S1 分类策略损失，以及双策略训练协调器。**

本文是实现规格，不是已运行的软件包。下文标为“项目自定义”的类、配置键和命令需要按此文档实现；不应误认为是 verl、TRL 或 SearchJev 已存在的 API。本次没有运行 GPU 训练，也没有验证任何具体 GPU 上的吞吐或显存。

## 0. 实验边界：先回答一个明确问题

研究问题：在同一个搜索环境、同一套初始模型、同一个奖励和同一个控制器下，**共同适应搭档的训练是否产生额外收益？**

本轮固定以下条件：

- S1：非自回归选项决策，负责候选文档的 KEEP/DROP，以及搜索轮结束后的 CONTINUE/STOP。
- S2：自回归生成搜索 query 和最终答案；可保留模型原生 thinking。
- 检索器、语料、候选数、上下文裁剪、搜索次数上限、答案评分器均固定。
- 训练算法统一为基于完整任务终局反馈的 group-relative clipped policy optimization；S1 和 S2 使用各自正确的动作概率。
- 不增加 OPD、反事实信用分配、可学习路由器、记忆进化等新模块。先完成五路实验，再另设方法创新实验。

**与 SearchJev 的关系要明确：**原工作是训练 S1，固定 S2，并设计置信度委托。本方案借用其首 token 合法选项读出与模型初始化；主实验采用更简单的离散搜索控制，不保留置信度委托，以免“谁来执行判断”和“判断结果是什么”同时变化。这是 SearchJev-inspired 的受控实验，不能声称是原论文端到端结果的精确复现。[1][2]

MemDuet 已有小模型筛选、大模型处理、最后联合优化两套策略的先例。因此，本实验不以“首次联合训练 System 1 和 System 2”为贡献；重点是严格分离训练收益、组合收益和相互适应收益。[3]

## 1. 五条路线的精确定义

记共同起点为 S1₀、S2₀。下标 0 表示本实验开始时的已确定检查点，并不表示未经预训练或未经任何监督训练。

| 编号 | 名称 | 训练中运行的搭档 | 更新哪些参数 | 最终评测组合 |
|---|---|---|---|---|
| A0 | frozen | S1₀ + S2₀ | 无 | S1₀ + S2₀ |
| A1 | s1_only | S1 随训练改变，S2 始终为 S2₀ | S1 的 RL LoRA | S1ᴬ + S2₀ |
| A2 | s2_only | S1 始终为 S1₀，S2 随训练改变 | S2 的 RL LoRA | S1₀ + S2ᴮ |
| A3 | independent_combine | 两个独立任务：A1 和 A2 | 两个任务各更新一方 | S1ᴬ + S2ᴮ，直接组合 |
| A4 | joint | S1 和 S2 都随训练改变 | 两套 RL LoRA | S1ᴶ + S2ᴶ |

### 1.1 A3 最容易被实现错

在“每个模型获得相同训练机会”的主协议下，A3 **直接引用 A1 和 A2 的检查点，不需要再训练一次**。

- S1ᴬ 的搭档必须一直是 S2₀。
- S2ᴮ 的搭档必须一直是 S1₀。
- 组合之后不再做任何参数更新、联合微调、阈值调优或提示词特供。
- 先训练 S1，再固定训练后的 S1 去训练 S2，是 sequential adaptation，不是本表的 independent_combine。
- 让 S1、S2 每隔若干步轮流更新，属于交替联合适应，也不是 A3。

独立组合有可能互不兼容，这是要测量的现象。不能通过单独修改 A3 的控制器把它修好。

### 1.2 冻结不等于不采样

主训练协议中，所有参与 rollout 的 S1/S2，包括冻结搭档，都使用统一的训练采样设置。冻结只意味着不更新参数。不能让 A2 的 S1 使用 argmax，却让 A4 的 S1 随机采样，否则同时改变了训练环境。

评测时统一改用第 16 节约定的推理协议。

## 2. 复用哪些成熟代码，具体改哪里

### 2.1 主实现栈

| 组件 | 复用项目 | 复用内容 | 本项目新增或改造 |
|---|---|---|---|
| S2 训练基础设施 | verl | actor、reference、FSDP/Megatron、批处理、vLLM 权重同步与优化器 | trainer 协调层、预计算 advantage 接口、episode 归一化损失 |
| 多轮搜索执行 | verl Agent Loop | 异步 rollout、生成服务、工具调用期间的非训练 token 处理 | DualSearchLoop，调用 S1 服务并写事件 |
| S1 模型与初始化 | SearchJev | schema、标签映射、首输出位置 logits 读出、已有模型 | 可采样离散动作、行为概率记录、RL 更新 |
| S1 参数高效训练 | Transformers + PEFT | 正向/反向、LoRA、保存与加载 | S1PolicyWorker 和分类 GRPO loss |
| 检索环境 | Search-R1 | 固定本地语料、检索服务、已有 QA 数据处理 | RetrievalClient 适配、稳定缓存、语料版本记录 |
| 调度与配置 | Ray + Hydra/OmegaConf | 分布式 worker、配置覆盖与资源绑定 | DualPolicyCoordinator 与五路 manifest |
| 指标与分析 | NumPy/Pandas/SciPy 或自写短分析脚本 | 表格、置信区间、绘图 | 配对差异、预算曲线、交叉搭档分析 |

verl 的 Agent Loop 提供自定义搜索循环入口及生成 token / response mask 等接口；它不是一个声明“两个模型同时训练”就能自动完成本实验的开关。需要显式增加 S1 worker 和训练协调器。[4][5]

### 2.2 为什么不直接创建两个 GRPOTrainer

TRL 的 GRPOTrainer 提供自定义 rollout_func，可用于单策略实验；但该接口仍围绕一个待训练的 model 和生成 token 概率展开。仅创建两个 trainer，不会自动共享完整任务的 group advantage，也不会保证双方版本同步。S1 的“合法选项内归一化概率”也不是全词表生成一个标签的概率。[6]

因此本轮不以两个独立 TRL Trainer 作为联合训练主线。若现有工程已稳定使用 TRL，可复用第 8 节数学定义实现同等协调器，但必须通过同一套验收，不能混用两套默认损失。

### 2.3 rLLM 可复用，但不能把多角色当成多模型

rLLM 有搜索 Agent 示例和 solver–judge 联合优化示例，可以参考工作流与 episode 数据结构。但示例中的两个角色可能共用一个 rollout engine / 一个模型配置。不能据“multi-agent”字样就判定其已原生支持两个异构模型、独立优化器和本方案 S1 分类读出。[7]

主线不同时引入 rLLM 和 Agent Lightning，避免叠加编排层。已有 rLLM 项目可以在其上实现同一协议，但需先做双 model_id 和双优化器验证。

### 2.4 锁版本，而不是猜一套能装上的版本号

实施时从当前可运行的 verl + Qwen3.5 组合起步。保存：

```yaml
# manifests/dependencies.yaml，项目生成；下列值必须由实际环境填写
python_version: RESOLVE_ON_MACHINE
cuda_driver: RESOLVE_ON_MACHINE
torch_version: RESOLVE_ON_MACHINE
verl_commit: RESOLVE_FULL_SHA
vllm_version: RESOLVE_ON_MACHINE
transformers_version: RESOLVE_ON_MACHINE
peft_version: RESOLVE_ON_MACHINE
flash_linear_attention_version: RESOLVE_ON_MACHINE
searchjev_commit: RESOLVE_FULL_SHA
search_r1_commit: RESOLVE_FULL_SHA
container_digest: RESOLVE_IF_USED
```

正式实验禁止未填 revision 或 SHA。先通过第 18 节兼容性 smoke，再锁依赖；不要分别照搬 Search-R1 旧版环境和最新 verl 后直接混装。

## 3. 模型起点与 LoRA 的处理

### 3.1 推荐起步规模

| 阶段 | S1 | S2 | 用途 |
|---|---|---|---|
| 工程 smoke | 可运行的小型 SearchJev 或兼容替身 | 可运行的小型 Qwen | 验证概率、mask、冻结与同步；不用于研究结论 |
| 首轮主实验 | SearchJev-0.8B | Qwen3.5-9B | 先完成五路闭环与多 seed |
| 规模验证 | 相同 S1 起点 | Qwen3.5-27B | 检查结论是否跨 S2 规模成立 |
| 可选敏感性 | SearchJev-4B | 9B 或 27B | 区分 S1 容量与训练方式 |

0.8B + 9B 是本实验建议，不是 SearchJev 论文的原配置。原论文主要端到端 S2 为 27B。[1]

### 3.2 统一起点生成流程

1. 下载并固定 SearchJev adapter、其精确底座 revision、label_space 和 calibration 文件。
2. 按官方模型加载逻辑合并已有 SearchJev LoRA，得到完整 S1₀ 权重。
3. 在 S1₀ 上挂一个**全新的、初始不改变输出的 RL LoRA**，只训练这个 adapter。
4. S2₀ 使用固定的 Qwen3.5 检查点，再挂同样规则的新 RL LoRA。
5. 验证挂载前后 32 个固定输入上的 logits 一致，保存起点 hashes。

这样做的好处是，关闭“新增 RL LoRA”时得到真正的 S1₀，而不会误退回尚未训练成 SearchJev 的 Qwen 底座。如果直接继续训练官方 SearchJev adapter，也可以，但必须另存 S1₀ reference；不能用 disable_adapter() 冒充 S1₀。[2][9]

### 3.3 模型加载器不可拍脑袋统一

Qwen3.5 存在纯文本与多模态包装、不同 config 和模型类。复用官方模型代码的加载方式，建立 `load_text_policy(model_path, role)`，记录实际 architecture、tokenizer、chat_template、EOS 和 thinking 设置；不要假设任意检查点都能被相同的 AutoModelForCausalLM 调用加载。[8]

先不训练视觉分支。若保留多模态包装，确认实际只走文本前向，且额外参数保持冻结。

### 3.4 可选的 S2 协议预热

先用 100 个非评测问题检查 query / answer 格式。如果原模型已能稳定遵循协议，不做 SFT；若大量解析失败，可做一次共同的格式 SFT，然后把这个结果重新定义为所有五路共用的 S2₀。预热数据、成本和结果单独报告。不能只给 A4 预热。

## 4. 数据与搜索环境

### 4.1 分层数据计划

以下规模是建议配额，不是声称已经取得的样本量。数据准备脚本要核对实际可用 split、许可和题目数量，不够时修改 manifest，不能静默复制样本冒充新增数据。

| 层次 | 数据建议 | 建议规模 | 用途 |
|---|---|---|---|
| 联合训练集 | HotpotQA train + 2WikiMultiHopQA train | 去重后先取 10k，总规模可扩至 30k | 学习筛选、停止、query 与答案 |
| 调参开发集 | 上述数据的训练分区中预留 | 共 512–1,000 题 | 共同超参、奖励系数、预算设定 |
| 同分布评测 | 官方可公开获取的 dev 中独立保留 | 每数据集 1,000 题或完整可用 dev | 测试训练场景收益 |
| 跨数据集评测 | MuSiQue 的未参与训练公开 split | 1,000 题或完整可用 split | 更复杂组合泛化 |
| 单跳补充 | PopQA 或 NQ 的独立公开评测 split | 1,000 题 | 检查是否过度搜索 |
| 困难外部补充 | BrowseComp-Plus | 先 pilot，后独立报告 | 接近 SearchJev 场景，但核对专用 corpus |

第一轮只做“联合训练集 + 两个同分布评测 + MuSiQue”；后两类不阻塞五路实现。使用公开 dev 作为论文测试集时，命名 `heldout_eval`，不要写成官方 hidden test。

不要把 BrowseComp-Plus 直接连接到不匹配的 Wikipedia 语料，再把搜不到答案解释为训练失效。每个 benchmark 需要记录 corpus identity；同一个 benchmark 的五路必须共享完全相同环境。

### 4.2 统一数据格式

```json
{
  "task_id": "hotpotqa/train/actual_source_id",
  "dataset": "hotpotqa",
  "split": "train",
  "question": "问题文本",
  "answers": ["规范答案", "可接受别名"],
  "supporting_doc_ids": [],
  "corpus_id": "wiki_snapshot_locked",
  "source_record_id": "actual_source_id"
}
```

`answers` 和 supporting 信息只进入 reward / 离线分析，绝不能进入模型 prompt、检索 query、S1 判断输入或运行时控制器。支持证据在检索库中的映射可能不完整，需单独保存映射成功率。

### 4.3 检索服务

优先复用 Search-R1 的本地检索服务及其数据准备链路，而不是在线搜索。可沿用已跑通的检索器；是否为 BM25 或 dense retriever 必须写入 manifest，并全程冻结。[10]

项目统一包装：

```python
from typing import Protocol

class Retriever(Protocol):
    async def search(self, query: str, top_k: int,
                     corpus_id: str) -> list[dict]: ...
```

每个结果至少包含 `doc_id, title, text, retriever_rank, score, corpus_revision`。相同 query 的排序规则固定；并列时按 doc_id 打破平局。缓存只按检索器精确输入和版本复用，不按“语义相近 query”复用。

### 4.4 泄漏与可回答性核查

- train / dev / heldout 按原始 task_id、规范化问题 hash 去重。
- 保存近重复检测结果；有实体或模板重叠时记录，不能声称无任何泄漏。
- 在 dev 子集上测 gold evidence coverage 或可检索性；这属于环境诊断，不用 gold docs 替代正式检索。
- 原有 SearchJev 已使用过部分搜索数据。需审计其公开训练来源与本实验评测交叉；无法排除时如实记录，五路共同起点能控制部分相对比较，但不能消除绝对分数污染。

## 5. 固定搜索循环：先做两类 S1 决策

### 5.1 控制器规则

建议默认：最多 6 次 search，每次返回 top-5 文档；S1 分别判断 KEEP/DROP，再按检索原始顺序最多保留 3 篇。若全部 DROP，固定保留 retriever rank 1 作为保底，记录 `fallback_keep=true`。

保留规则必须只依赖“采样出的离散动作 + 固定检索顺序”。不要在 KEEP 集合里再按当前 S1 连续概率排序，否则引入一个未记录的、随模型变化的控制路径。

每轮检索后，S1 根据 question、累计保留证据和公开历史决定 CONTINUE/STOP。第 6 轮结束强制 STOP，不采样停止动作、不产生该动作的策略梯度。S1 的文档判断仍正常记录。

S2 在 CONTINUE 时生成下一条 query，在 STOP 或预算耗尽时生成最终答案。首轮一定生成 query 并搜索，避免“没检索就答”的路径在不同路线中占比不同。若以后允许零搜索，应另设实验版本。

### 5.2 S2 输出协议

采用两个固定调用模板，比在一个自由文本流里猜测 query/answer 分界更容易审计：

- query 调用：输出 `<query>...</query>`；允许前置的模型原生 reasoning。
- final 调用：输出 `<answer>...</answer>`；允许前置 reasoning。

不启用语法约束解码作为主协议，减少处理后采样概率与原始 logits 不一致的问题。无法解析则按第 5.4 节处理。若改用约束解码，必须把约束后的归一化概率用于 old/new logprob，并通过额外测试。

### 5.3 项目自定义循环伪代码

```python
async def run_episode(task, pair, env, cfg, rng):
    # task 的公开视图只包含 question / corpus_id / task_id
    state = PublicSearchState.from_task(task.public_view())
    trace = EpisodeTrace.new(task.task_id, pair.version)

    for turn in range(cfg.max_search_calls):
        query_event = await pair.s2.generate_query(state, trace.remaining_budget())
        trace.add(query_event)
        query = parse_query(query_event.generated_text)
        if query is None:
            return trace.finish(status="model_invalid_query")

        docs = await env.search(query, top_k=cfg.retrieval_top_k)
        trace.add_retrieval(query, docs)
        decision_inputs = make_relevance_inputs(state, query, docs)
        decisions = await pair.s1.sample_batch(decision_inputs, rng)
        trace.add_many(decisions)

        # 固定保留原始检索顺序；截断与 fallback 都是环境规则
        kept = controller_keep(docs, decisions, max_keep=cfg.max_keep_docs)
        state.add_evidence(kept)
        trace.add_controller_result(kept)

        budget_stop = trace.must_stop_for_budget()
        last_round = turn + 1 == cfg.max_search_calls
        if budget_stop or last_round:
            trace.add_forced_stop(reason="budget_or_last_round")
            break

        stop_event = await pair.s1.sample(make_sufficiency_input(state), rng)
        trace.add(stop_event)
        if stop_event.action_name == "STOP":
            break

    final_event = await pair.s2.generate_answer(state, trace.remaining_budget())
    trace.add(final_event)
    return trace.finish(status=validate_final(final_event.generated_text))
```

这些是项目接口，不是上游可直接调用的类。`remaining_budget()` 必须为最终答案保留预算：总生成上限 8,192 token，至少预留 1,024 token 给 final；query 调用每次最多 1,024 token。若 query 因长度上限未产生完整标签，保留已生成 token 并按无效 query 结束。

### 5.4 错误、空检索和截断

| 情况 | 运行与训练处理 |
|---|---|
| 模型输出 query/answer 格式错误 | 模型失败，保留所有生成动作，答案得分为 0；不删轨迹 |
| 正常返回空结果 | 合法环境状态；进入统一无证据提示，再做停止判断；不能伪造文档 |
| 检索服务超时、显卡异常 | 基础设施失败，限次同起点重试；若仍失败，整组补采或记 invalid batch，不当作模型奖励 0 |
| 到达 search 上限 | 环境强制 STOP；没有虚构 S1 动作 |
| 到达总生成预算 | 根据预留规则转 final；若 final 仍不完整，答案得分 0 |
| 上下文超过上限 | 使用五路共享的确定性裁剪函数；记录删掉哪些文档/token |

不要“为得到完整 group”只补采失败答案、低分或零奖励样本。模型失败是组内合法样本；只有基础设施错误才触发按预注册规则重采。

## 6. 目录与接口规格

建议新建独立实验目录 `experiments/dual_search_joint/`。如果以后接入 Capability_Evolution，把它作为新模块挂载，不改已有 HarnessOPD/TRIM 训练流程。本次没有审计或修改该仓库。

```text
experiments/dual_search_joint/
  README.md
  pyproject.toml
  configs/
    base.yaml
    arm/{frozen,s1_only,s2_only,independent_combine,joint}.yaml
    budget/{per_model,episodes,gpu_hours}.yaml
    model/{s08_s9,s08_s27,s4_s9}.yaml
  data/
    prepare.py
    split.py
    audit_overlap.py
  env/
    retrieval_client.py
    controller.py
    state.py
    prompts.py
    reward.py
  policies/
    s1_readout.py
    s1_worker.py
    s2_adapter.py
    loaders.py
  rollout/
    dual_search_loop.py
    records.py
    group_collector.py
    serializers.py
  training/
    coordinator.py
    advantage.py
    categorical_loss.py
    s2_event_loss.py
    verl_bridge.py
    budgets.py
    checkpoints.py
  evaluation/
    evaluate.py
    cross_pair.py
    metrics.py
    paired_bootstrap.py
    report.py
  scripts/
    prepare_init.py
    doctor.py
    smoke.py
    train.py
    combine.py
    evaluate_all.py
  tests/
    test_readout.py
    test_logprob_replay.py
    test_gradient_ownership.py
    test_group_advantage.py
    test_controller_and_masks.py
    test_checkpoint_pair.py
    test_budget_ledger.py
```

## 7. 事件记录：让每一次更新都有可追溯输入

### 7.1 三层标识

- `group_id`：一次 outer iteration 中同一个问题的 G 条完整任务轨迹。
- `episode_id`：一条完整搜索轨迹。
- `event_id`：一次 S1 决策或一次 S2 生成调用。

不能按单次 S2 调用、文档或局部状态重新凑 group。组内 G 条轨迹的共同起点是原始问题，不是被中途选择出来的某个子问题。

```python
from dataclasses import dataclass, field

@dataclass
class S1Event:
    event_id: str
    episode_id: str
    decision_type: str
    input_ids: list[int]
    attention_mask: list[int]
    option_token_ids: list[int]
    option_names: list[str]
    sampled_option: int
    old_logprob: float
    old_probs: list[float]
    behavior_temperature: float
    calibration_temperature: float
    train_mask: bool
    policy_version: str
    schema_hash: str

@dataclass
class S2Event:
    event_id: str
    episode_id: str
    call_type: str
    prompt_ids: list[int]
    response_ids: list[int]
    old_logprobs: list[float]
    response_train_mask: list[int]
    policy_version: str
    sampling_config_hash: str
    finish_reason: str

@dataclass
class EpisodeRecord:
    group_id: str
    episode_id: str
    task_id: str
    pair_version: tuple[str, str]
    s1_events: list[S1Event] = field(default_factory=list)
    s2_events: list[S2Event] = field(default_factory=list)
    reward: float | None = None
    advantage: float | None = None
    status: str = "pending"
```

实际实现另存检索结果、控制器动作、answer、reward 分解、公共状态 hash 和耗时；长 token 数组可放 Arrow/Parquet，索引写 JSONL。

### 7.2 必须保存实际输入 token

S2 多次调用时可能重建历史、裁剪证据或切换模板。因此主线采用 **call-level replay**：每次调用保存自己的 prompt_ids 和 response_ids，再从原始问题级 episode 传播 advantage。

不要把多次调用的输出文本事后拼成一条 token 序列，然后假设它等同于生成时的上下文。这对重新渲染 chat template、滑动窗口和裁剪后的历史通常不成立。

S1 同样保存裁剪后的实际 token，不能训练时再重新查数据库、重新排列候选选项或重新跑 tokenizer 得到“近似输入”。

### 7.3 token 所属权

| 内容 | S1 loss | S2 loss |
|---|---|---|
| S1 实际采样的 KEEP/DROP、CONTINUE/STOP | 合法选项分类概率 | 无 |
| S2 实际生成的 query、reasoning、answer token | 无 | 有 |
| 检索文档、系统提示词、用户问题、插入的 S1 决策文本 | 无 | 只作为上下文，不作为目标 token |
| 环境强制停止或保底保留 | 无 | 无 |
| EOS 等由模型实际采样的结束 token | 无 | 按实际生成路径计入 |

后续 prompt 里出现的上一轮 S2 输出只是上下文；其生成概率已在上一轮 event 计过，不能再作为目标重复训练。

## 8. 概率、奖励与训练损失

### 8.1 S1 的动作概率必须在合法选项内归一化

对于状态 x、合法标签 token 集合 V，S1 输出：

\[
\pi_\phi(a\mid x)=\operatorname{softmax}_{a\in V}
\left(z_\phi(x,a)/(T_{\mathrm{cal}}T_{\mathrm{sample}})\right).
\]

使用固定的输出类型校准温度 T_cal；主训练采样温度 T_sample=1。初始 calibration 文件和标签空间在五路之间完全一致。RL 后校准可能退化，这是诊断指标，不能在每条路线单独重拟合温度来隐式改变训练策略。

```python
import torch

def restricted_logprobs(logits, option_token_ids, t_cal=1.0, t_sample=1.0):
    # logits: [B, vocab]，已取最后一个非 padding 输入位置
    assert t_cal > 0 and t_sample > 0
    ids = torch.as_tensor(option_token_ids, device=logits.device)
    selected = logits.float().index_select(-1, ids)
    return (selected / (t_cal * t_sample)).log_softmax(dim=-1)

def sample_option(logp, generator):
    probs = logp.exp()
    action = torch.multinomial(probs, 1, generator=generator).squeeze(-1)
    chosen_logp = logp.gather(-1, action[:, None]).squeeze(-1)
    return action, chosen_logp
```

标签 A/B 是否确实为单 token，须用实际 tokenizer 检验；合法 token ID 必须唯一。若 schema 改变 A/B 的语义，保存当时映射。不要把 `softmax(full_vocab)[A]` 当成 `softmax(logits[A,B])[A]`。[2]

主训练不能用 argmax 后伪装成采样动作，因为这样没有所宣称的随机策略探索。冻结搭档也按相同策略采样。评测 argmax 另行统一。

### 8.2 S2 的概率与解码设置

初版采用：temperature=1、top_p=1、top_k disabled、repetition penalty=1、无额外语法约束。这样 rollout 行为分布最接近训练时的全词表 softmax，减少截断采样与 logprob 不匹配。

记录 vLLM 实际返回的 token IDs 和 logprobs，并用相同权重在训练 backend 重算用于审计。若改用 temperature≠1，则 new/old/reference 的概率定义必须一致地应用相应温度；top-p 等处理器也需要匹配。不要悄悄使用“原始 logits 的概率”解释另一套采样分布。

训练和推理引擎之间仍可能有数值差异。保存行为 logprob，报告 `backend_logprob_delta`；使用锁定 verl 版本支持的 off-policy correction 时，记录方法和阈值并对所有路线一致启用。不能用重算值覆盖行为值后宣称误差为零。

### 8.3 统一奖励

建议第一轮使用答案 F1 作为平滑的任务分数，同时报告 EM；复杂题也可按数据集官方答案评分实现。短答案取所有合法别名的最大得分。模型格式错误时任务分数为 0。

\[
R(\tau)=F1(\hat y,y^*)
-0.05\frac{N_{\mathrm{search}}}{6}
-0.02\frac{N_{\mathrm{S2,out}}}{8192}.
\]

这是本实验建议默认值，不是来自 SearchJev 的原始奖励。两个成本项均按实际消耗计算，不对分母再动态归一化。第一轮不使用 wall-clock 延迟作奖励，避免机器负载噪声影响策略。

主实验五路共用这套奖励。另做一次 cost coefficient=0 的敏感性实验，检查联合收益是否仅来自更激进的成本压缩。主要结论同时看 EM/F1 和实际成本，不能只看加权 reward。

不要加入“KEEP gold 文档奖励”“S1 与 S2 判断一致奖励”或“调用大模型奖励”。这些会改变待回答的问题，且可能把错误共识当成协作。

### 8.4 每个原始问题只计算一次 group advantage

每组 G 条完整轨迹：

\[
A_{q,g}=\frac{R_{q,g}-\overline R_q}{\mathrm{std}(R_{q,1:G})+10^{-6}}.
\]

使用总体标准差（`unbiased=False`），detach 后同时分发给此 episode 的 S1 动作和 S2 token。组内 reward 完全相等时，advantage 置 0，记录该组；不能只保留有胜负的组而不计入成本。

```python
def group_advantages(rewards, eps=1e-6):
    # rewards: [Q, G]，已跨 worker 收齐，不含基础设施损坏组
    r = rewards.float()
    std = r.std(dim=-1, keepdim=True, unbiased=False)
    centered = r - r.mean(dim=-1, keepdim=True)
    a = torch.where(std > 0, centered / (std + eps), torch.zeros_like(r))
    return a.detach()
```

同一组所有轨迹必须来自相同 `(s1_version, s2_version)`；不能按完成先后把不同 policy version 的轨迹拼成一个 group。

### 8.5 两种粒度的 clipped policy loss

对模型 k 的某个实际采样事件 e（S1 的一个选项，或 S2 的一个 token）：

\[
r^{(k)}_{i,e}=\exp(\log\pi_k(a_{i,e}\mid x_{i,e})
-\log\pi_{k,\mathrm{old}}(a_{i,e}\mid x_{i,e})),
\]

\[
\ell^{(k)}_{i,e}=-\min\left(r^{(k)}_{i,e}A_i,
\operatorname{clip}(r^{(k)}_{i,e},1-\epsilon,1+\epsilon)A_i\right).
\]

`old` 是本轮 rollout 行为快照；`reference` 是固定初始模型，两者不是同一个概念。

为防止某路因轨迹长短变化而自动改变归一化，采用固定分母：

\[
L_1=\frac{1}{B H_1}\sum_{i=1}^{B}\sum_{e\in E_i^1}\ell^{(1)}_{i,e},
\qquad
L_2=\frac{1}{B H_2}\sum_{i=1}^{B}\sum_{e\in E_i^2}\ell^{(2)}_{i,e}.
\]

其中 B 是本次优化 minibatch 的完整 episode 数，H1=36（6×5 文档判断 + 最多 6 个停止判断的固定上界），H2=8192。无效事件 mask=0；缺少的动作/token 相当于补零。实际停止判断最多 5 次，仍使用预注册固定上界 36。

此处是**固定尺度、事件级 clipped surrogate**。它借用 GRPO 的组内 advantage，不应声称与某个框架默认 GRPO 的长度归一化、或完整联合轨迹比率严格相同。分别 clipping 是易实现的近似；大量更新可能让联合策略漂移，初版采用一轮 PPO pass、较小学习率和版本同步控制风险。

主实验额外 reference KL 系数设为 0，避免先引入双策略 KL 的定义争议；如训练明显漂移，可在独立 dev pilot 中统一选定正系数，再把全部训练路线从共同起点重跑。S1 可对合法选项使用精确 categorical KL，S2 复用经验证的 reference KL 实现，但应报告其采样估计方式。

固定分母是预注册选择，不能直接依赖 TRL/verl 随版本变化的默认 `loss_type`。S1/S2 分别有优化器和学习率，勿把两类事件扔进统一 token 平均池。此处的 B 是完整的 optimizer minibatch 所含 episode 数，不是某个显存 microbatch 的行数。

初版每轮 64 条 episode 拆成 4 个 optimizer minibatch，每个 16 条；advantage 已在收齐整组后计算，拆分不会重算 advantage。若只用一个 minibatch、一次 pass，则同步同 backend 下首次 ratio 本来就接近 1，clipping 几乎不起作用，这是该更新设置的正常结果，不能据此判断 clipping 实现失效。

```python
def clipped_terms(new_logp, old_logp, advantage, mask, clip_eps=0.2):
    # 输入广播后形状一致；old_logp / advantage 均不带梯度
    ratio = torch.exp(new_logp - old_logp.detach())
    a = advantage.detach()
    unclipped = ratio * a
    clipped = ratio.clamp(1 - clip_eps, 1 + clip_eps) * a
    return -torch.minimum(unclipped, clipped) * mask

def fixed_horizon_loss(terms, n_episodes, horizon):
    # terms 可来自多个 event；每个目标 action/token 只出现一次
    return terms.sum() / (n_episodes * horizon)
```

### 8.6 这里没有跨离散文本的直接反向传播

S1 的梯度来自自身选项 logprob，S2 的梯度来自自身生成 token logprob；最终 reward 和 advantage 不带梯度。S2 prompt 内包含的 S1 选择结果、检索文本是环境状态。

联合训练的耦合来自**共同采集的任务轨迹和共同终局反馈**，不需要用 Gumbel-Softmax 把筛文档变成连续门，也不需要反向传播穿过检索器。

## 9. 双策略协调器：一轮训练的完整顺序

### 9.1 同步式初版

1. 固定当前双模型版本 `(v1, v2)`，进入 rollout 阶段。
2. 为 Q 个问题各采集 G 条完整轨迹，冻结阶段内不做任何 optimizer step。
3. 校验组完整性、输入 hash、行为 logprob、policy version。
4. 计算 episode reward，并在每个问题内计算 advantage。
5. 将同一 episode 的 advantage 映射到 S1 events 与 S2 events。
6. 对要更新的模型计算 loss 和梯度；冻结模型不创建 optimizer，不回传梯度。
7. 完成本 minibatch 两个模型的梯度计算后，分别 clip 和 step。
8. 所有 minibatch 完成后，发布新的 S1/S2 版本；vLLM 完成权重同步后才开始下一轮。
9. 丢弃本轮 rollout 的训练资格，保留审计数据；不无条件重放旧轨迹。

```python
async def train_outer_iteration(coordinator, tasks, arm):
    version_pair = await coordinator.pin_pair()
    groups = await coordinator.collect_groups(
        tasks=tasks, num_generations=coordinator.cfg.group_size,
        version_pair=version_pair,
    )
    validate_groups(groups, expected_pair=version_pair)
    score_complete_episodes(groups)
    attach_group_advantages(groups)

    for episode_batch in iter_episode_minibatches(groups):
        # 为本 batch 固定 B、跨 rank 归一化信息
        batches = split_events_and_set_denominators(episode_batch)
        if arm.train_s1:
            await coordinator.s1.zero_grad()
            await coordinator.s1.backward(batches.s1)
        if arm.train_s2:
            await coordinator.s2.zero_grad()
            await coordinator.s2.backward(batches.s2)

        # 两套 backward 完成后再 step；中途不允许启动新 rollout
        if arm.train_s1:
            await coordinator.s1.clip_and_step()
        if arm.train_s2:
            await coordinator.s2.clip_and_step()

    await coordinator.publish_pair_and_wait_sync(arm)
    await coordinator.record_budget_and_checkpoint()
```

`split_events_and_set_denominators` 等均为项目接口。大型分布式 worker 的 forward/backward API 可按框架合并，但必须保持上述版本、组、归一化语义。

### 9.2 独立训练与联合训练共用同一协调器

- A1：`train_s1=true, train_s2=false`，S2 版本永远等于 S2₀。
- A2：`train_s1=false, train_s2=true`，S1 版本永远等于 S1₀。
- A4：二者为 true，每轮都重新采集当前 pair 的轨迹。
- A0：不调用训练函数。
- A3：只生成组合 manifest，然后调用相同评测入口。

不要另写一份简化 A1/A2 训练器，否则很容易让三路使用不同 reward、长度惩罚或异常处理。

## 10. 对 verl 的最小改造清单

### 10.1 rollout 扩展

参照上游 `verl/experimental/agent_loop/agent_loop.py` 的 AgentLoopBase / AgentLoopOutput 实现项目 `DualSearchLoop`。保留上游生成服务和并发管理，增加：

- 调用独立的 S1 inference RPC。
- 保存每次 S2 调用的完整 event，而不只保存最终拼接文本。
- 将 S1 events、episode_id、group_id 和 pair_version 写入自定义 sidecar 数据；这些信息不能在序列化或分发时丢失。
- 使用 `trace_store_uri` 等索引字段关联大型 token 数组；具体由锁定版本的输出结构决定。

若上游默认 AgentLoopOutput 只支持单条拼接 response，不能直接假装支持任意 call-level replay。项目 bridge 应从 sidecar 构建训练用 call rows；Agent Loop 的标准输出只承担必要调度兼容，不作为唯一真值。

### 10.2 trainer 扩展

以锁定版本的 PPO Ray trainer 为基础封装 `DualPolicyCoordinator`，只在以下边界插入逻辑：

1. 生成前 pin 两套 policy version。
2. 收集后按原始问题计算一次 reward/advantage。
3. 跳过上游按 response rows 再计算 advantage 的步骤。
4. 为 S2 构造 `DataProto` 或该版本等价批结构。
5. 调用 S1 worker 更新与 S2 actor 更新，并统一发布下一版本。

不要同时启用上游额外 reward KL、重复 normalization 或只保留非零 reward 的过滤器。

### 10.3 S2 的 call rows

每行是一条 S2Event，而非一个原始问题。至少携带：

| 张量/字段 | 含义 |
|---|---|
| input_ids / attention_mask / position_ids | 原始调用的 prompt 与 response，按上游要求构造 |
| responses | 此调用实际生成 token |
| response_mask | 只有此调用实际生成的目标 token 为 1 |
| old_log_probs | 同一组行为策略的概率 |
| advantages | 从 episode 复制，不按 call rows 重算 |
| episode_id / group_id | 原始任务映射 |
| loss_denominator | 本 minibatch 的 B×H2，不是 row_count×row_length |
| sampling_config / policy_version | 重放核查 |

旧事件字段可以映射到上游 `old_log_probs`，但需保留独立的 `behavior_log_probs` 真值以审计 backend 差异。若启用 correction，不能混淆其分母是哪一套概率。

### 10.4 actor loss 扩展

上游存在 policy loss registry；以实际锁定版本的 `register_policy_loss` / loss_fn 接口为准，添加项目的 `dual_event_grpo`，或对子类 actor 的 loss reduction 做最小覆盖。[5]

**关键不在名字，而在归一化：**必须把完整 episode 的固定分母传入。不应对每个 call 求平均后再平均 calls，否则一个短 query 和一个长答案会得到相同权重，也会让多轮轨迹改变训练尺度。

微批与多卡：对 local event sum 使用 global episode denominator；若框架 DDP/FSDP 默认将梯度跨 rank 平均，要补上相应 world_size 因子。梯度累积同理，不能每个 microbatch 再除一次全局 batch 后，又由上游自动除 accumulation steps。

最小验收：同一组离线事件，用 1 卡整批、1 卡分微批、2 卡分片计算出的参数梯度在数值容差内一致；覆盖不同 episode 长度与不同 call 数。

### 10.5 S1 worker

初版使用 Ray worker 内的 Transformers/PEFT 单卡模型：

- rollout 阶段只做 batched prefill 和首 token 选项读出。
- update 阶段对缓存的真实输入重放前向并反向更新 RL LoRA。
- 同一个 worker 中阶段互斥，不需要每轮重启 HTTP 服务或导出完整模型。
- 禁用 adapter dropout；`model.eval()` 不等于禁止梯度，可以在 eval mode 下保留 autograd。
- 需要梯度检查点或分片时再加 Accelerate/FSDP；0.8B 初版不额外引入第二套复杂分布式引擎。

S1 与 S2 的 policy parameters、优化器、learning rate scheduler 完全分离。冻结侧只加载推理模型，使用 no_grad，确保没有隐式 weight decay 或残留 step。

### 10.6 实施前定位上游符号

在已检出的依赖中运行以下只读搜索，填入 `integration_map.md`。不要按本文文件名盲改已经迁移的上游代码。

```bash
rg -n 'class AgentLoopBase|class AgentLoopOutput' third_party/verl/verl
rg -n 'class RayPPOTrainer|def compute_advantage' third_party/verl/verl
rg -n 'register_policy_loss|def update_policy|def update_actor' third_party/verl/verl
rg -n 'class JEVPredictor|logits|label_space' third_party/SearchJev/training
```

以上文件夹由实施者检出；这不是当前环境中已经存在的目录。优先项目外封装，必要的上游补丁保存为单独 commit，勿复制整个旧版 verl 到新项目并继续漂移。

## 11. 配置：五路只改变训练对象和检查点来源

下列 YAML 是**项目顶层配置**，由 `verl_bridge.py` 转换为锁定版本的上游配置，不是直接传给 `verl.trainer.main_ppo` 的完整参数集。

```yaml
# configs/base.yaml
experiment:
  name: dual_search_joint_v1
  seed: 42
  protocol_revision: v1
  arm: joint
  budget_protocol: per_model

models:
  s1:
    init_path: checkpoints/init/s1_0
    tokenizer_path: checkpoints/init/s1_0
    label_space_path: checkpoints/init/s1_0/label_space.json
    calibration_path: checkpoints/init/s1_0/calibration.json
    lora_rank: 16
    lora_alpha: 32
    lora_dropout: 0.0
    learning_rate: 0.000002
  s2:
    init_path: checkpoints/init/s2_0
    tokenizer_path: checkpoints/init/s2_0
    lora_rank: 16
    lora_alpha: 32
    lora_dropout: 0.0
    learning_rate: 0.000001
    thinking: true

data:
  train_manifest: manifests/train.json
  dev_manifest: manifests/dev.json
  eval_manifest: manifests/heldout_eval.json
  shuffle_seed: 1729

environment:
  retriever_url: http://127.0.0.1:8000
  corpus_manifest: manifests/corpus.json
  retrieval_top_k: 5
  max_keep_docs: 3
  max_search_calls: 6
  max_s1_input_tokens: 2048
  max_s2_context_tokens: 16384
  max_s2_generated_tokens_total: 8192
  max_query_generated_tokens: 1024
  reserve_final_generated_tokens: 1024
  confidence_delegation: false
  all_drop_fallback: retriever_first
  history_truncation: deterministic_oldest_evidence_first

sampling:
  s1:
    mode: categorical
    temperature: 1.0
  s2:
    temperature: 1.0
    top_p: 1.0
    top_k: 0
    repetition_penalty: 1.0
  dropout_disabled: true

training:
  questions_per_outer_iteration: 8
  group_size: 8
  outer_iterations: 256
  optimizer_minibatch_episodes: 16
  ppo_passes: 1
  clip_epsilon: 0.2
  max_grad_norm: 1.0
  weight_decay: 0.0
  warmup_ratio: 0.05
  scheduler: constant_after_warmup
  s1_fixed_horizon: 36
  s2_fixed_horizon: 8192
  reference_kl_s1: 0.0
  reference_kl_s2: 0.0
  entropy_bonus_s1: 0.0
  entropy_bonus_s2: 0.0
  advantage_scope: original_question
  advantage_std: population
  advantage_epsilon: 0.000001
  train_s1: true
  train_s2: true

reward:
  task_metric: alias_max_token_f1
  invalid_model_output_score: 0.0
  search_cost_weight: 0.05
  generation_cost_weight: 0.02

evaluation:
  interval_outer_iterations: 32
  checkpoint_selection: final
  primary_s1_mode: argmax
  primary_s2_mode: greedy
  stochastic_repeats: 3
  seeds: [42, 43, 44]
```

学习率是保守 pilot 起点，不是声称最佳。固定 horizon 会影响梯度尺度，所以不要直接套用别人的 token-mean learning rate。只在共同 dev pilot 上检查梯度和更新量，再统一锁定；不为 A4 单独搜索更优学习率。

对应 arm 配置：

```yaml
# configs/arm/frozen.yaml
experiment:
  arm: frozen
training:
  train_s1: false
  train_s2: false
```

```yaml
# configs/arm/s1_only.yaml
experiment:
  arm: s1_only
training:
  train_s1: true
  train_s2: false
```

```yaml
# configs/arm/s2_only.yaml
experiment:
  arm: s2_only
training:
  train_s1: false
  train_s2: true
```

```yaml
# configs/arm/independent_combine.yaml
experiment:
  arm: independent_combine
training:
  train_s1: false
  train_s2: false
composition:
  s1_from_arm: s1_only
  s2_from_arm: s2_only
  require_same_seed: true
  allow_post_combine_updates: false
```

```yaml
# configs/arm/joint.yaml
experiment:
  arm: joint
training:
  train_s1: true
  train_s2: true
```

Hydra ConfigStore 或 defaults 的具体注册由项目实现。示例命令中的 `arm=...` 必须能实际解析以上 config group，并输出完整 resolved.yaml。

## 12. 预算公平性：至少两套视图

**不存在一个数字能同时保证采集量、每个模型训练机会、生成 token、训练 FLOPs、GPU-hours 全部相同。**五路都跑 256 steps 就宣称“算力公平”，不成立。

### 12.1 主协议 P：按每个模型的任务训练机会对齐

设每个要训练的模型在 N 条完整任务轨迹上更新，更新轮数、问题顺序、group_size、优化器设置相同。

| 路线 | 采集完整轨迹数 | S1 获得更新的 episode 数 | S2 获得更新的 episode 数 |
|---|---:|---:|---:|
| A0 | 0 | 0 | 0 |
| A1 | N | N | 0 |
| A2 | N | 0 | N |
| A3 | 2N，来自 A1+A2 | N | N |
| A4 | N | N | N |

默认 Q=8、G=8、256 outer iterations，则 N=16,384。每个训练任务问题呈现次数为 2,048；不等于已经遍历 10k 训练集一遍。保存实际唯一问题数与重复次数。

这个协议适合回答：“两边训练机会相同，面对固定搭档分别训练，还是共同适应更好？”

它**不保证**各模型实际处理 token 或决策数相同，因为策略会改变搜索长度。必须另报真实 token、S1 决策数、总 forward/backward token 与 GPU-hours。A4 使用更少不同 episode，但更新两个模型；A3 不是免费的“一个训练任务”。

### 12.2 辅协议 E：按总采集 episode 数对齐

固定 A3 总采集上限 N：A1 取 N/2 的检查点，A2 取 N/2 的检查点，组合；A4 使用 N。此时 A3 每个模型训练机会只有 A4 的一半，所以结论应表述为“在相同采集预算下的系统表现”，不能当成相同参数更新量的纯协作证据。

可以通过主协议训练过程中的中间检查点获得 N/2 组合，无需重训，但应按相应训练预算截点计成本，不能把“已跑完整条长任务”的事后实际成本抹掉。方法比较的预算曲线和本次实际总实验支出分开记录。

### 12.3 辅协议 C：按算力预算画曲线

用预算 ledger 生成 EM/F1 对以下横轴的曲线：

1. 累计 rollout episode；
2. 累计 S2 generated token；
3. 累计 training processed token，分别 S1/S2；
4. 累计 GPU-hours，包括推理与训练角色，另列 CPU 检索成本。

A3 的预算是两个独立组件的预算之和。构造预算 C 下的 A3 时，预先固定均分组件预算，或在 dev 中固定分配比例；不能用测试集挑最优的 S1 checkpoint × S2 checkpoint 组合。

GPU-hours 的主口径为按实际占用设备数×时间积分的设备小时，同时列出 reserved GPU-hours。不同卡型不直接合并为等价算力；同一比较尽量使用同型号机器。不把“冻结模型没有 backward”误记为完全无成本。

ledger 分开统计有效训练 episode、全部 rollout attempts 和基础设施重试。超时之前已经产生的 token、报错前占用的 GPU 时间也计入实际总成本；不能因为该组没有进入 optimizer 就从总账删除。共享的下载、索引构建和初始检查点准备成本另列，不只加在某一路上。

### 12.4 checkpoint 选择规则

主结果使用预定预算结束时的 final checkpoint，降低因两路选择最优检查点机会不同产生的偏差。dev 曲线可以完整报告。若使用 best-dev，须预注册选择指标、评测频率和联合 pair 选择方式，且五路一致。

不得给 A3 穷举整个 checkpoint 笛卡尔积，却只给 A4 一个 final pair；反之也不可以。

## 13. GPU 资源与效率实现

### 13.1 先 profile，再决定卡的分配

硬件卡型、显存和互联尚未指定。以下为调度方案示意，不是保证 9B/27B 在这些卡数上必然能运行。

八卡节点起步可尝试：S1 worker 占 1 张，S2 rollout 占 2 张，S2 training 占其余 5 张；具体 tensor parallel / FSDP world_size、LoRA 支持和后端限制由 smoke 决定。若框架或模型需要其他合法并行规模，修改角色映射而不改变实验协议。

更保守的路径是复用 verl 已跑通的 colocated actor/rollout 资源池，另外给 S1 独占卡。不要为了凑固定卡数在不支持的 parallel group 上硬跑。

27B 扩展必须重新 profile：模型权重、激活、KV cache、optimizer 和必要 reference 都计入。LoRA 只减少可训练参数及优化器状态，不等于不需要驻留底座和激活。

### 13.2 需要记录的速度指标

| 指标 | 解释 |
|---|---|
| s1_prefill_tokens/s | S1 读入文本的速度；不报告无意义的“输出 token/s” |
| s1_decisions/s 与 decision latency | 实际选项判断吞吐与延迟 |
| s2_prompt_tokens/s、s2_generation_tokens/s | 分开看 prefill 与 decode |
| rollout_episode/s | 系统端到端采集速度 |
| update_walltime_s1/s2 | 两套模型反向与优化器耗时 |
| sync_walltime_s1/s2 | 发布与权重同步成本 |
| peak_allocated/reserved_memory | 按角色记录 |

每次 S1 只有一个动作，并不代表它只处理一个 token：它仍要 prefill 最长 2,048 token 的状态。总账要记录 S1 input processed token，避免小模型重复读长历史成为隐形瓶颈。

### 13.3 优先做的加速

1. **同轮文档判断批处理。**一个 query 的最多 5 个独立文档输入一起前向；不同 episode 的同类输入也可做小窗口动态 batch。
2. **S1 输入结构化裁剪。**保留原问题、当前 query、候选正文，以及短的累计证据索引；不要把 S2 全部 thinking 反复喂给 S1。停止判断保留必要证据，但统一采用 2,048 token 上限。
3. **检索请求精确缓存。**只缓存固定环境结果，不跨 policy version 缓存 S1/S2 输出。
4. **长度分桶和 token microbatch。**先确认模型支持的 padding/packing，再优化；Qwen3.5 混合注意力相关实现不可直接沿用所有旧模型假设。
5. **只更新新增 LoRA。**冻结底座并关闭 dropout；优化器只接收 `requires_grad=True` 参数。
6. **组间异步执行，组内同步版本。**可以同时采集多个问题，但一个 outer iteration 内不边采集边更新。
7. **限制全量 logits 的显存。**S1 尽可能仅取得最后输入位置 logits；若加载器支持 `logits_to_keep` 等功能，核实语义后使用。否则至少避免保存 [batch, seq, vocab] 到 trace。

不在第一版引入跨版本 replay buffer、异步 actor lag、在线样本筛选。这些会让不同训练路线承担不同 off-policy 偏差。

## 14. 检查点、随机数与恢复

### 14.1 pair checkpoint 是最小恢复单位

```json
{
  "protocol_revision": "v1",
  "arm": "joint",
  "outer_iteration": 32,
  "s1_checkpoint": "relative/path/to/s1_adapter",
  "s2_checkpoint": "relative/path/to/s2_adapter",
  "s1_behavior_version": "s1-32",
  "s2_behavior_version": "s2-32",
  "initial_pair_manifest": "manifests/init_pair.json",
  "resolved_config": "resolved.yaml",
  "budget_ledger": "budget.jsonl",
  "rng_state_dir": "rng",
  "data_cursor": "data_cursor.json",
  "checkpoint_status": "committed"
}
```

还需保存两个 optimizer/scheduler 状态、loader 状态、检索版本和依赖锁定文件。冻结侧只引用初始检查点即可，但 hash 必须一致。

双方都保存成功后原子写入 `committed` manifest。崩溃发生在只更新/保存了一方时，回滚到上一个完整 pair，而不是用“最新 S1 + 最新 S2”拼出从未实际训练过的状态。

### 14.2 随机数管理

使用 NumPy SeedSequence 或同等稳定方案，从 `(experiment_seed, task_id 的稳定 hash, prompt_occurrence, rollout_index, role, event_index)` 派生 RNG。

不要使用 Python 默认 `hash()` 派生 seed；它可能跨进程变化。异步 worker 的完成顺序也不能改变组内 seed。

不同路线共享问题顺序与 seed 规则，但行为变了以后轨迹分叉很正常。不能声称两路后续每一步都严格“相同随机数、相同状态”。

### 14.3 缓存可复用范围

| 缓存 | 能否跨路线复用 | 必须包含的 key |
|---|---|---|
| 固定 tokenizer 后的数据 | 可以 | tokenizer revision、模板、预处理版本 |
| 检索结果 | 可以 | 精确 query、top-k、corpus/index revision、检索配置 |
| S1 logits / 决策 | 通常不可以 | 至少 policy version、实际 input_ids、schema、温度 |
| S2 completion | 不用于新 on-policy rollout 复用 | policy version、输入、采样配置、seed；仅审计用途 |
| 初始模型 reference logits | 可以按严格相同输入缓存 | reference hash、输入、输出目标位置 |

## 15. 必须落盘的日志

每个 outer iteration 一行结构化日志，并保存可聚合的 episode 明细。

```json
{
  "arm": "joint",
  "seed": 42,
  "outer_iteration": 32,
  "pair_version": ["s1-32", "s2-32"],
  "train": {
    "reward_mean": null,
    "answer_f1_mean": null,
    "answer_em_mean": null,
    "zero_variance_group_fraction": null,
    "s1_keep_rate": null,
    "s1_stop_round_mean": null,
    "all_drop_fallback_rate": null,
    "forced_stop_rate": null,
    "model_parse_failure_rate": null,
    "s1_clip_fraction": null,
    "s2_clip_fraction": null,
    "s1_entropy": null,
    "s1_grad_norm": null,
    "s2_grad_norm": null,
    "s1_adapter_delta_norm": null,
    "s2_adapter_delta_norm": null,
    "backend_logprob_delta_p99": null
  },
  "budget": {
    "rollout_episodes_cumulative": null,
    "s1_decisions_cumulative": null,
    "s1_input_processed_tokens_cumulative": null,
    "s2_input_processed_tokens_cumulative": null,
    "s2_generated_tokens_cumulative": null,
    "s1_backward_processed_tokens_cumulative": null,
    "s2_backward_processed_tokens_cumulative": null,
    "gpu_hours_rollout_cumulative": null,
    "gpu_hours_training_cumulative": null
  }
}
```

null 表示待真实运行填入，不是模拟实验数值。训练 log 中保留非平滑原始值；图中可以平滑但需说明。

还要记录两类模型各自的 optimizer_steps，而非只记录 outer_iteration。若某组 advantage 为 0 或没有有效 S1 events，区分“执行了零梯度 step”与“真正有策略更新”；防止 scheduler/weight decay 带来额外变化。

**初版约定：**weight_decay=0；完全无有效梯度的角色不 step，其 scheduler 也不前进，但记录一次 scheduled opportunity。这个规则三条训练路线一致。预算表同时报告 scheduled 和 nonzero-gradient steps。

## 16. 评测与结果解释

### 16.1 主评测协议

- 所有路线共用冻结的检索器、top-k、search 上限、裁剪函数、生成预算和提示词。
- S1 对合法选项使用 argmax；S2 使用统一 greedy 设置，包括相同 thinking 开关和 EOS/stop 条件。
- 每个训练 seed 的检查点都在同一题单上评测。A0 可以复用一次确定性结果，但基础设施仍须相同；如果使用随机评测则按实际重复执行。
- 补充随机评测：S1/S2 都使用训练采样温度，对每题执行 3 个固定 evaluation seeds，统计单次运行成功率；不把三次选最好称作 pass@1。
- 不用训练过的 S2 自己判定自己的答案正确。短答案优先官方规则；如额外用 LLM judge，固定第三方 judge、模板和版本，并保存原始判定。

### 16.2 主结果表

每个 benchmark 分别报告，再给各 benchmark 等权的 macro；不要把不同大小题集直接混池成一个总分。

| 路线 | EM | F1 | search/题 | S1 判断/题 | S2 生成 token/题 | S2 输入 token/题 | 时间中位数/P95 | 总训练 GPU-hours |
|---|---|---|---|---|---|---|---|---|
| A0 frozen | 待测 | 待测 | 待测 | 待测 | 待测 | 待测 | 待测 | 0 |
| A1 s1_only | 待测 | 待测 | 待测 | 待测 | 待测 | 待测 | 待测 | 待测 |
| A2 s2_only | 待测 | 待测 | 待测 | 待测 | 待测 | 待测 | 待测 | 待测 |
| A3 independent_combine | 待测 | 待测 | 待测 | 待测 | 待测 | 待测 | 待测 | A1+A2 的对应预算之和 |
| A4 joint | 待测 | 待测 | 待测 | 待测 | 待测 | 待测 | 待测 | 待测 |

推理延迟必须在同一角色部署资源、并发、warm-up 和缓存规则下测量；轮换各路线执行顺序，记录检索耗时，避免先跑的一路承担冷启动。训练角色分配不能直接拿来当推理延迟对比部署。

### 16.3 关键比较

1. `A1 − A0`：优化搜索决策的收益。
2. `A2 − A0`：优化推理生成的收益。
3. `A3 − A1`、`A3 − A2`：独立组件合并是否有益。
4. **`A4 − A3`：主协议下共同适应相对独立组合的收益。**
5. 在同样推理成本附近，A4 是否仍有更高 EM/F1。

可以补充描述性指标 `A3 − A1 − A2 + A0`，观察组合效果是否偏离简单加和。但准确率是有界非线性指标，该式不能自动解释为因果“协同贡献”。

### 16.4 统计分析

- 至少 3 个训练 seeds；单 seed pilot 不能作为稳定结论。
- 每个 seed 内按相同 question_id 计算配对差异。
- 每个 benchmark 做 question-level paired bootstrap，10,000 次重采样，给 95% CI。
- 先计算每个 seed 的差异，再汇总均值、标准差和逐 seed 结果。可补充 seed→question 分层 bootstrap，但 3 seeds 对训练随机性的估计仍有限。
- 不把“同一题的 3 次随机 rollout”当成 3 个独立问题扩大样本量；按题聚类。
- 预注册主对比 A4−A3、主质量指标 EM，F1/成本为辅助。其余多重比较做校正或明确标为探索性。

“统计显著”不等于值得部署；同时设 practical threshold，例如 dev pilot 后预注册至少 1pp EM 或同质量下至少 10% 的成本降低，再独立检验。

### 16.5 交叉搭档诊断：不新增训练路线

利用已经训练的检查点额外评测：

| S1 | S2 | 诊断用途 |
|---|---|---|
| S1ᴶ | S2₀ | 联合训练的 S1 单独是否变强 |
| S1₀ | S2ᴶ | 联合训练的 S2 单独是否变强 |
| S1ᴶ | S2ᴮ | 联合 S1 是否兼容独立 S2 |
| S1ᴬ | S2ᴶ | 独立 S1 是否兼容联合 S2 |
| S1ᴶ(seed a) | S2ᴶ(seed b) | 是否只对特定搭档过度适配 |

这是诊断，不是“换搭档下降就证明协作”。下降也可能来自接口、停止偏好和校准差异。需核对公共协议，并结合筛选/停止的局部行为解释。

### 16.6 S1 局部指标

在可映射 supporting facts 的题目子集上，报告保留证据 recall/precision、所需证据齐全前的误 STOP 比例、证据齐全后的多余搜索次数。没有完整 gold supporting docs 的题不要强行打此标签。

单独建立冻结的局部诊断集，检查 RL 后 ECE/Brier/决策准确率是否退化。**主实验已关闭置信度委托，故不能从最终答案提升推导出“置信度校准更好”。**

### 16.7 什么结论允许写

| 观察 | 可以支持 | 不能自动支持 |
|---|---|---|
| A4 只在更长轨迹下更准 | 更多推理预算可能有益 | 联合适应机制更强 |
| A4 优于 A0，但不优于 A2 | 系统可训练 | S1 的联合更新必要 |
| A4 优于 A3，跨 seed/数据集一致且成本相近 | 当前设定下共同适应有效 | 所有快慢模型都应联合训练 |
| A4 更省 token，EM 明显下降 | 不同质量成本取舍 | 无损加速 |
| A3 明显退化 | 独立优化可能不兼容 | 联合方法具有特定新算法贡献 |
| 只有一个小 benchmark 正向 | 局部探索性结果 | 稳定普适收益 |

## 17. 高价值验证：实现正确性优先于铺大量实验

这些测试直接决定五路结果是否可信，不是为了追求测试数量。

| 测试 | 构造方式 | 必须满足 |
|---|---|---|
| 合法选项读出 | 小 logits 人工例子 | 合法概率和为 1；全词表其余 token 不影响结果 |
| padding 与 token 位置 | 同一输入不同左右 padding | 选项 logits 一致；实际使用最后非 padding 位置 |
| old/new 同权重重放 | 固定 event，同模型同温度 | 初始 ratio 接近 1；S1 FP32 读出误差应很小，S2 backend 容差需实测锁定 |
| 梯度所有权 | 同一 toy episode 跑 A1/A2/A4 | A1 只改 S1，A2 只改 S2，A4 两者改；A0/A3 不改参数 |
| 冻结搭档校验 | 多个 optimizer opportunity 前后 hash | 冻结侧参数与 adapter 均不变 |
| advantage scope | 人工 2 题×4 轨迹，故意不同 reward | 只在原始问题内归一化，不跨题、不按 call 重新分组 |
| 全零差异组 | 全成功或全失败且成本相同 | advantage=0，无 NaN，记录 compute，不过滤该题 |
| token mask | 文档中插入独特 token；多次调用 | 工具/提示不作目标；上一轮输出不重复计 loss |
| 动作与控制器 | 全 DROP、KEEP 超限、最后一轮 | raw action 与实际保留区分；强制行为无虚构 logprob |
| 微批/多卡归一化 | 同一离线 batch 不同切分 | 梯度与单批参考一致，尤其有长短 episode 时 |
| 双 checkpoint 恢复 | 在两侧保存中间注入崩溃 | 恢复完整 pair，不恢复半提交 pair |
| 版本门 | 人为混入一个旧 policy_version | 整组拒绝训练，明确报错 |
| A3 provenance | 引用实际 A1/A2 manifest | 两者训练搭档 hash 均为对应初始模型；组合无额外更新 |
| budget ledger | 人工 episode 数与 token 数 | A3 成本为两个组件相加；共享实验不重复实际计费 |

### 17.1 后端概率容差不要虚构为通用常数

先对 32–128 条真实短调用做跨 backend logprob 对比，输出 mean/P95/P99 和按 token 位置分解。S1 同 backend 可先用 1e-4 量级作为工程检查起点；S2 BF16、不同 kernel 的数值差异可能更大，应根据实测分布预注册阈值。

若误差随长度明显累积，先排查模板、temperature、EOS、位置编码、padding、模型 revision、LoRA 权重同步，再谈 importance correction；不能靠放宽阈值掩盖错误。

### 17.2 真实小规模训练验收

在最终搜索环境跑至少 2 outer iterations，G≥4，有人工核验的成功/失败轨迹。必须看到：

- A1/A2/A4 的参数变化符合角色开关。
- 两种模型的 old logprob、advantage、有效 mask、loss 有限。
- 能从日志恢复一条完整轨迹，解释其正负 advantage 及每个动作所属。
- 冻结搭档在下一轮仍加载原始权重。
- A4 新 pair 在下一轮采集前完成同步。

不要求 smoke 中 reward 必须上升；两步偶然涨分不是训练正确性的证据。

## 18. 分阶段实施与验收顺序

### M0：依赖与模型兼容

交付：`doctor.json`、依赖锁、初始 pair manifest。

先确认 S1 官方权重能读出正确标签，S2 能进行真实文本生成与反向，verl actor 和 vLLM 支持所选 Qwen3.5 路径。任何不支持项明确报错，不静默替换另一架构模型跑正式实验。

### M1：只跑 A0，固定环境

完成 32 题真实 eval，人工抽查至少 10 条轨迹。确认 query 可检索、文本正确进入 S1/S2、STOP 行为合理、评分器与别名处理正确。环境没跑通前不启动 RL。

### M2：接通 A1

只更新 S1，以 S2₀ 为固定随机搭档。先跑 synthetic unit checks，再跑 2–4 轮真实采集。验证 restricted probabilities 与 gradient ownership。

### M3：接通 A2

只更新 S2，以 S1₀ 为固定随机搭档。重点核对 call-level replay、tool mask、episode advantage 和微批归一化。避免回退成“只训练最终 answer token”。

### M4：构造 A3

从 M2/M3 已产出的相同预算检查点生成组合 manifest，执行同样评测。确认没有训练任务被意外启动。

### M5：接通 A4

将相同训练协调器的两个更新开关都打开。验证双版本 barrier、双 optimizer、同步权重和 pair checkpoint。不要为 A4 加新的奖励或输入字段。

### M6：单 seed pilot

建议 Q=4、G=4、16 outer iterations，共 256 条 episode/训练路线；原始训练题池独立于评测。A3 使用 A1/A2 对应检查点。pilot 只用于发现实现问题、估算实际成本、选择统一超参。

若大部分 group 无 reward 差异，先看初始成功率、格式失败、检索覆盖和采样多样性。不要先给某条路线加额外 shaping。必要时统一修改训练难度或 group size，并更新 protocol revision 后全部重跑。

### M7：正式五路、多 benchmark、多 seed

先做 0.8B + 9B 的完整协议 P，3 个训练 seeds；训练 3 类任务 A1/A2/A4，共 9 次训练。A0 是初始评测，A3 是组合评测，不是额外两次训练。

然后生成协议 E 与 C 的预算曲线；确认有稳定信息后，再做 27B 扩展和 S1 容量变化。不要一开始同时展开所有模型规模、loss、门控与新信用分配。

## 19. 预期命令行接口

以下全部为**要实现的项目 CLI**。上游依赖安装遵循已锁定项目的官方方式，本节不提供未经验证的整套 pip 版本拼盘。

```bash
# 1. 检查实际环境与模型支持；所有命令在实验模块根目录执行
python -m scripts.doctor --config configs/base.yaml

# 2. 固定数据、split 和语料身份
python -m data.prepare --config configs/base.yaml
python -m data.audit_overlap --config configs/base.yaml

# 3. 生成所有路线共用起点；不自动开展 S2 SFT
python -m scripts.prepare_init --config configs/base.yaml

# 4. 工程 smoke 与真实小样本验收
python -m scripts.smoke --config configs/base.yaml --stages readout,replay,freeze,gradient,sync
pytest -q tests

# 5. 先做固定系统评测
python -m evaluation.evaluate arm=frozen experiment.seed=42

# 6. 主协议三类训练
python -m scripts.train arm=s1_only experiment.seed=42
python -m scripts.train arm=s2_only experiment.seed=42
python -m scripts.train arm=joint experiment.seed=42

# 7. 组合与统一评测
python -m scripts.combine --s1-run runs/s1_only/seed42 --s2-run runs/s2_only/seed42 --checkpoint final
python -m scripts.evaluate_all --seed 42 --protocol per_model

# 8. 对其余 seeds 重复相同流程后，汇总逐 seed 及配对统计
python -m evaluation.report --run-root runs --seeds 42,43,44 --paired-bootstrap 10000

# 9. 预算截点与交叉搭档诊断
python -m evaluation.report --run-root runs --budget-view episodes,gpu_hours
python -m evaluation.cross_pair --run-root runs --seeds 42,43,44
```

实施后应提供一个 `--dry-run`：只解析配置、显示五路实际模型来源、训练对象、预算与输出路径，不分配 GPU、不启动训练。

若集成到分布式作业系统，`scripts.train` 内部启动/连接 Ray，再创建资源池；不要同时用未协调的 `torchrun` 和多个 Ray driver 抢占同一 GPU。

## 20. 故障定位表

| 现象 | 优先排查 | 不应首先做 |
|---|---|---|
| S1 loss 变化但输出几乎不变 | 固定分母尺度、adapter 目标层、梯度、实际参数同步、组内 advantage | 立即改新算法 |
| A2/A4 新旧 ratio 一开始就偏离 1 | 模板、温度、token IDs、padding、旧权重版本、vLLM 同步 | 把 old_logprob 覆盖成 new_logprob |
| 所有路线 EM≈0 | 输出解析、答案别名、检索环境、问题语言和 corpus 匹配 | 宣称任务太难 |
| A1/A4 很快全 DROP | 成本惩罚、保底规则、reward 成功率、训练信号 | 悄悄改 A4 的 fallback |
| 搜索很少、reward 高但 EM 降 | 成本压缩超过质量收益；对比奖励各分项 | 只汇报 reward |
| A4 收敛慢且 clip fraction 高 | 两模型同时漂移、学习率、每批更新量、版本滞后 | 重放更多旧轨迹 |
| A3 比 A1/A2 都差 | 独立适配后的交互变化、证据长度与停止偏好 | 组合后额外训练再仍叫 A3 |
| A4 准确率高但明显更慢 | 搜索/输入/输出 token 增加，S1 重读开销 | 宣称联合训练提高效率 |
| 改 GPU 数后结论反转 | global denominator、DDP averaging、随机数、batch effective size | 将差异归因于 seed |

## 21. Coding agent 的交付清单与硬性边界

最终需要交付：

1. 可运行的独立实验模块及依赖锁，不破坏现有训练项目。
2. 五路 resolved configs 与 provenance manifests。
3. 固定检索器、数据 split、语料 revision、评分器版本及重叠审计。
4. S1 合法选项读出、离散动作采样与 old_logprob 记录。
5. S2 多次调用的原始输入、目标 token、old_logprob 与 mask。
6. 问题级 group advantage、两类事件 loss、统一归一化验证。
7. 双角色训练协调器、冻结验证、版本同步、原子 pair checkpoint。
8. 可实际运行的 smoke / tests / train / combine / eval / report CLI。
9. 单 seed pilot 的真实日志、成本估算与失败样本，不填造结果。
10. 正式实验的逐题结果、逐 seed 结果、配对差异、预算曲线和报告。

不要做以下替代：

- 用一个共享模型的两套提示词代替两个异构模型，然后仍声称验证本实验。
- 用全词表标签生成的概率代替 S1 合法选项概率。
- 把冻结一方的轨迹成本当成 0。
- 只更新 A4 的 S2，然后把 S1 推理接入叫“联合训练”。
- 用 A1 的轨迹离线训练 A2，却声称 A2 是固定 S1₀ 下的 on-policy 训练。
- 把 A3 的分阶段共同适应误记成独立训练后组合。
- 给 A4 更多 warm-up、额外数据、额外奖励或更好的检索器。
- 把 synthetic 单元测试通过写成真实搜索训练结果。
- 为所有调用重建一个虚构上下文，导致重放概率和行为概率不对应。

## 22. 首轮结果出来后的决策规则

- **A4 跨 seed、同分布和 MuSiQue 均优于 A3，且成本相近：**值得进一步研究联合训练的信用分配与能力依赖。
- **A4≈A3，二者都优于 A1/A2：**更像两边各自变强，先不要包装为协作机制突破。
- **A4≈A2：**S1 联合更新的必要性不足；检查其动作是否实际影响轨迹，以及其初始能力是否已足够。
- **A4 只在同分布好、跨数据集差：**优先研究共适应的泛化与搭档依赖，不扩大“通用协同”结论。
- **成本变高才有收益：**先做相同推理预算比较，再决定是否值得做新方法。
- **所有差异不稳定：**先给出可信的负结果和局限；不通过反复改任务、挑 seed 或挑预算点追求正结论。

五路实验的第一价值，是弄清“训练谁”与“是否共同适应”的真实差别。只有在这层事实建立后，再把“如何分配 S1/S2 训练信用”作为后续方法问题。

## 参考资料与核查范围

下列为论文、官方仓库和官方文档。链接对应的 main/latest 会变化，实际实现必须记录依赖 SHA；本文不声称这些项目已经原生支持本规格的全部行为。

[1] **SearchJev: A Calibrated System-1 Model for Search Agents**，重点 §3、§4.3、附录 D/I。论文：<https://arxiv.org/html/2610.05107v2>。

[2] **SearchJev 官方训练代码**。核查了 README 所列的 modeling、inference、loss、calibration 及训练入口；没有逐行审计或本地运行整个仓库。<https://github.com/EvoScientist/SearchJev>。

[3] **MemDuet: Learning Dual-Process Memory for Long-Context Reasoning**，重点 §3.3.3、附录 B.3 的双策略联合优化与 LoRA 配置。论文：<https://arxiv.org/pdf/2610.19928>；官方项目：<https://jiangchengsong.github.io/MemDuet/>。

[4] **verl Agent Loop 官方文档与源码入口**。<https://verl.readthedocs.io/en/latest/advance/agent_loop.html>；<https://github.com/verl-project/verl/blob/main/verl/experimental/agent_loop/agent_loop.py>。

[5] **verl PPO 核心算法与 policy loss 扩展入口**。<https://verl.readthedocs.io/en/latest/_modules/verl/trainer/ppo/core_algos.html>；主仓库：<https://github.com/verl-project/verl>。

[6] **TRL GRPOTrainer 官方文档**，包含 rollout_func、采样、损失和 normalization 选项。<https://huggingface.co/docs/trl/grpo_trainer>。

[7] **rLLM 官方示例**，仅作为搜索工作流与多角色训练结构参考。搜索示例：<https://rllm-project.readthedocs.io/en/stable/examples/search/>；solver–judge 示例：<https://rllm-project.readthedocs.io/en/stable/examples/solver_judge/>；当前仓库：<https://github.com/rllm-org/rllm>。旧示例与当前仓库 API 可能不一致，不能混用。

[8] **Transformers Qwen3.5 官方模型文档**。<https://huggingface.co/docs/transformers/model_doc/qwen3_5>。

[9] **PEFT LoRA 官方文档**，用于 adapter 挂载、合并、保存与加载。<https://huggingface.co/docs/peft/developer_guides/lora>。

[10] **Search-R1 官方仓库**，用于复用固定检索环境与 QA 训练基础。<https://github.com/PeterGriffinJin/Search-R1>。

[11] **Accelerate / DeepSpeed 官方文档**，仅作 S1 分片扩展或资源不足时的后备参考；初版 S1 优先单卡。<https://huggingface.co/docs/accelerate/usage_guides/deepspeed>。
