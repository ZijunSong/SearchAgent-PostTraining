# 01｜实验 A：标准 Search Agent 的 SFT＋RL 基线

前置：完成 00 的工程、资源与数据划分。本文要求实现真实训练、权重同步和评测接口，不是只创建配置文件。完成后 A 可以独立进行四节点 32 卡 SFT→GRPO。B/C/D 必须复用这里的训练主干。

## 1. A 的定义与默认配置

A 是 thinking off、逐次搜索/阅读、允许正常结束的 Search Agent。每个 assistant 回合最多调用一个工具。它可以在证据充分时直接回答，不设最低轮数，不插入额外复核，不人为制造低效轨迹。

以下是本工程配置，不是可原样传给 verl 的完整配置；`verl_adapter.py` 必须将它们映射到锁定版本的真实字段，输出 resolve 后的 YAML。

```yaml
experiment: A
model:
  repo: Qwen/Qwen3.8-27B
  thinking: false
  precision: bf16
  update: full_language_model
agent:
  max_calls_per_turn: 1
  executor: serial
  observation_mode: standard
  tools: [search, read]
  max_atomic_calls: 12
  max_assistant_turns: 13
  max_new_tokens_per_turn: 512
  max_generated_tokens_per_episode: 4096
  max_context_tokens: 16384
sft:
  init: assets.initial_model
  unique_queries: 8192
  epochs: 2
  global_batch_size: 128
  micro_batch_size_per_gpu: 1
  optimizer_updates: 128
  learning_rate: 0.000005
  warmup_ratio: 0.03
  weight_decay: 0.01
  max_grad_norm: 1.0
  loss: sequence_mean_assistant_token_mean
rl:
  init: checkpoints.A.sft_final
  algorithm: grpo
  iterations: 200
  prompt_batch_size: 64
  samples_per_prompt: 4
  ppo_epochs: 1
  ppo_mini_batch_size: 64
  learning_rate: 0.000001
  kl_coef: 0.01
  entropy_coef: 0.0
  temperature: 1.0
  top_p: 1.0
  top_k: -1
  repetition_penalty: 1.0
  presence_penalty: 0.0
  latency_reward_coef: 0.0
  filter_groups: false
cluster:
  nodes: 4
  gpus_per_node: 8
  train_backend: fsdp2
  fsdp_shard_size: 32
  sequence_parallel_size: 1
  rollout_backend: vllm
  rollout_tensor_parallel_size: 4
```

这里的 RL 采样采用 temperature=1、top_p=1、top_k=-1、无重复/存在惩罚，以减少行为分布与训练 softmax 的额外差异；不是复述官方聊天推荐值。数据教师可以使用下文的独立采样配置，评测可以 greedy。不要只改某组采样参数。即便如此，训练与 vLLM 的数值实现仍可能有差异，须记录行为 log-prob 并使用下述统一 correction 配置；不能拿候选列表的归一化分数冒充真实采样 log-prob。

## 2. 最先实现的模块

| 文件 | 必须实现的职责 |
|---|---|
| `protocols/messages.py` | 规范化工具调用及对话消息，保存原始 token 序列 |
| `protocols/visibility.py` | 每个 episode 已发现文档、已完整看到句子的集合 |
| `protocols/final_answer.py` | 严格解析答案 JSON，检查引用可见性 |
| `retrieval/server.py` | 独立 CPU search/read 服务、版本和健康检查 |
| `agent/loop.py` | 复用 verl ToolAgentLoop，落实预算、工具和 token mask |
| `training/reward.py` | 统一质量奖励，四组共同使用 |
| `training/sft.py` | 适配多轮 SFT，assistant-only loss |
| `training/rl.py` | 同步 GRPO 启动，固定 query schedule |
| `training/checkpoint.py` | SFT→RL、RL→部署的合法模型导出及复载 |

## 3. 先修正模板和 parser，再跑数据

Qwen3.8 使用 Qwen3.5 系列工具格式。保留 OpenAI 风格的结构化消息作为中间数据，工具 arguments 为对象，交由官方 template 序列化。模板会输出 `<tool_call>` 内的 `<function=...>` / `<parameter=...>`，不能套用 Hermes 的 JSON-only parser。

verl 配置以 `actor_rollout_ref.rollout.multi_turn.format=qwen3_coder` 为起点。外部 vLLM 服务使用 `--enable-auto-tool-choice --tool-call-parser qwen3_coder`。训练内 token server 不需要再通过外部 OpenAI server 绕一圈；直接复用 verl `server_manager.generate`。

必须编写 `test_template_roundtrip`：

1. 一次 search、两次并列 search、search→tool→read→tool→final 均能序列化、解析。
2. `enable_thinking=false` 在每轮生效，不仅在初始 prompt 生效。
3. 官方模板可能保留空 `<think>...</think>`，这是固定模板内容；禁止把空标记误报成生成的 CoT。
4. 非空 reasoning 作为异常记录，不用事后删字符串掩盖训练问题。
5. 工具响应可能被模板合并进 user wrapper，不能据可见 role 名猜 loss mask；按真实产生者屏蔽。
6. 比较完整历史模板与连续 token wiring 的前缀、模型输出和工具观察边界；发现不同必须修正，不设置 `ignore_input_ids_mismatch=true` 跳过。
7. 一个回合末的 EOS 应真正结束本轮；不能在第一个 `</tool_call>` 就截断，为 B 预留多调用能力。

应复用上游 Continuous Token builder。若官方模板与 builder 不一致，以固定 revision 的完整模板语义为准，在局部 adapter 修正，并用已记录真实 token 再算 policy log-prob。不得将工具原文或模板补入 token 标为模型生成。

## 4. 检索服务和 episode 状态

实现 `/healthz`、`/version`、`/search`、`/read`。服务返回 corpus/index hashes、服务版本和 bm25 参数。`search` 在全局固定索引执行，按得分排序，tie 用 doc_id 打破；CPU 线程池执行同步 BM25 工作，避免阻塞 asyncio 事件循环。

为每个 episode 保存：

```text
episode_id, question_id, model_revision, experiment, seed
discovered_docs: set[doc_id]
visible_sentences: set[(doc_id, sid)]
visible_fragments: map[(doc_id, sid), list[character_interval]]
document_query_origins: map[doc_id, public_search_query]
atomic_calls, assistant_turns, generated_tokens
termination_reason, budget_forced_final
events: generation/tool/render/final 的带时间记录
```

可见性数据由本地执行器依据**实际返回内容**更新，不能从数据库中整篇全文更新。`read` 请求未知 doc_id 时返回结构化错误，不能偷偷自动 search。

A 多调用输出应记录协议错误并提供可恢复的工具限制反馈，不执行剩余未知行为、不静默 `calls[:1]`。每个完整提出的工具尝试都计入 attempted 原子调用预算，实际发出的调用另计 executed；非法零调用文本每次也消耗 assistant 回合，不能免费死循环。

同一 episode 的 observation 可以记录到磁盘供重放，但主时延评测不使用轨迹专用结果缓存。索引 mmap、文档库/OS 页缓存允许使用，四组一致。

## 5. 准备真实 SFT 示范

### 5.1 默认教师

使用冻结的初始 Qwen3.8-27B 本身作为本地教师，thinking off，部署 8 个 TP=4 服务副本使用同一组 32 卡。数据准备和训练分时进行，不同时驻留第二套教师。该教师不看标准答案、support 标签、候选题目专属文档集合。

对 `sft_candidates` 按锁定顺序每题最多生成 4 条 A 行为轨迹，采样 temperature=0.7、top_p=0.8、top_k=20，最多 12 次工具调用。CPU 规则验证器在轨迹完成后检查答案及证据。按预定顺序取**第一条合格**示范，不选最慢轨迹，不在末尾添加无效搜索。B/C/D 数据变换中的教师统一沿用这组采样参数；每次生成的 seed 和配置写入 lineage。

合格标准：最终答案官方 EM=1；全部 gold 支持句已被观察；引用都可见；support precision≥0.8 且 recall=1；在 A/B/C/D 共同预算内。先获得 8,192 个不同 query 的示范，再锁定 `sft_selected_ids.json`。这些是经过筛选的真实 rollout，不能称人类标注。

若 24,576 候选仍不足：保留失败率和原因；允许只从未分配的 Hotpot train reserve 扩展一次，并更新 split manifest。不能从 RL/dev/test 偷题，不能复制成功轨迹凑数，不能将 gold 文档直接伪装成 search 输出。`--profile smoke` 可少量运行，正式 DATA_READY 必须满足实际计数；ASSETS_READY 只表示原始资源齐全。

### 5.2 公共消息结构

```json
{
  "query_id":"hotpot:<id>",
  "messages":[
    {"role":"system","content":"使用检索证据回答；允许正常结束；遵循统一输出协议。"},
    {"role":"user","content":"真实问题"},
    {"role":"assistant","content":"","tool_calls":[{"type":"function","function":{"name":"search","arguments":{"query":"基于已知信息的查询","top_k":5}}}]},
    {"role":"tool","content":"实际返回的JSON字符串"}
  ],
  "tools":[],
  "enable_thinking":false,
  "lineage":{"teacher_revision":"锁定SHA","source_trajectory_id":"..."}
}
```

此例只演示字段；真正数据必须有完整 tools schema 和最终 assistant 回答。不要照抄示例占位文本造数据。Parquet 嵌套字段往返后 arguments 类型必须保持对象。所有推理标注、gold、质量分与时间信息放 sidecar，不得拼进 messages。

### 5.3 数据命令

```bash
sal data teacher-rollouts --experiment A --cluster configs/cluster/local.yaml
sal data select-sft --experiment A --count 8192
sal data export --experiment A
sal data audit --experiment A --strict
```

生成 `artifacts/data/A/sft_train.parquet`、`sft_val.parquet`、共享 `rl_train.parquet`、`rl_val.parquet`、私有 label store、样本顺序 manifest。SFT 验证轨迹从 `dev_quality` 独立生成，不进训练；验证损失只作观察，正式 checkpoint 选择规则见 05。

### 5.4 RL parquet 与问题顺序

RL 数据只含初始 system/user prompt，不含 teacher 的动作、最终答案或工具 observation。采用锁定版本 `RLHFDataset` 的实际 schema，至少落实如下字段；这里的字符串是格式示例：

```json
{
  "data_source":"hotpot_global_v1",
  "prompt":[
    {"role":"system","content":"本组统一工具和输出规则"},
    {"role":"user","content":"真实问题"}
  ],
  "ability":"search_qa",
  "reward_model":{"style":"rule","ground_truth":"label-key:<qid>"},
  "extra_info":{"query_id":"hotpot:<id>","split":"rl_train"}
}
```

`ground_truth` 默认是私有 label store 的索引键，由 CPU reward adapter 查取标签；不是给模型拼接的答案。若上游 dataset 需单独的 agent_name/tools 字段，在 adapter 中按真实消费位置映射并测试；不能写入一个无人读取的字段。tool schema 从共同锁定配置加载。四组共享 question IDs 和原始 question pool，system 中只改变允许的批次数；不要通过复制完整示范替代在线 RL。

实现固定 schedule sampler：按每个 seed 的 `query_schedule.jsonl` 逐批取出 64 个 query，在 200 iterations 后停止。关闭额外 shuffle、失败 group refill 和按奖励重采样；checkpoint 恢复从精确 cursor 继续。日志保存实际交给 actor 的 query IDs，逐步与 schedule 核对。验证用 n=1、greedy，不消耗训练 schedule，也不写入训练数据。

## 6. SFT 实现

优先使用 `verl.trainer.sft_trainer` + `MultiTurnSFTDataset`。需要自定义时，仅扩展 dataset、loss adapter 和参数冻结 hook，不重写 FSDP。

关键映射：

```text
data.train_batch_size=128
data.micro_batch_size_per_gpu=1
data.use_dynamic_bsz=false
data.max_length=16384
data.truncation=error
data.messages_key=messages
data.tools_key=tools
data.enable_thinking_default=false
data.ignore_input_ids_mismatch=false
engine=fsdp
engine.strategy=fsdp2
engine.fsdp_size=32
engine.dtype=bfloat16
engine.ulysses_sequence_parallel_size=1
model.enable_gradient_checkpointing=true
optim.lr=5e-6
optim.lr_warmup_steps_ratio=0.03
optim.weight_decay=0.01
optim.clip_grad=1.0
trainer.total_epochs=2
trainer.total_training_steps=128
trainer.nnodes=4
trainer.n_gpus_per_node=8
```

先采用未跨样本 packing 的保守模式：`data.pad_mode=right`、`model.use_remove_padding=false`，micro batch 1；避免混合 DeltaNet 的状态跨样本串联。若内存或速度不可接受，再按同一补丁启用已验证的 varlen 路线，要求单样本与 batched forward 数值、重置边界和梯度测试通过。四组同一 packing/attention 模式，不只优化 D。

SFT 损失为每条轨迹 assistant token 的平均，再对轨迹取平均：

\[
L=\frac1B\sum_i\frac{\sum_t m_{it}\,CE_{it}}{\max(1,\sum_t m_{it})}.
\]

这样不会因为 A 较长就给每个 A query 更大总权重。工具参数和最终答案属于 assistant token，监督；tool observations、system/user、padding、固定生成前缀不监督。若上游默认是全 batch token mean，使用 `TrainingWorker.set_loss_fn` 的公开模式替换小型 loss function，并在 DDP/FSDP 下正确按 global batch 归一化。不得改变四组间的 loss 归一化。

显存初始策略为梯度检查点、参数与 optimizer state 分片、logit/loss 分块。CPU offload 可作为统一集群 profile 的开关，先用实测选定，再锁定四组同一设置。不得单独给 D 更大的训练 batch。

## 7. RL：多轮 GRPO 与统一奖励

### 7.1 on-policy loop

注册 `SearchAgentLoop`，在 `agent_loop_config_path` 指向的配置中声明模块路径；确认 Ray workers 可导入项目。将默认 loop 指向它，并打开 multi_turn。工具执行器复用 `BaseTool` 或直接包装现有工具调用接口，episode 状态放 loop 层，不能因每次 tool create/release 而丢失。

`AgentLoopOutput` 中：

- `response_ids` 包含生成 token 和插入的工具 token。
- `response_mask=1` 仅限真实 assistant 生成位置。
- `response_logprobs` 与真实采样 token 对齐，观察位置用安全占位并屏蔽。
- `extra_fields` 保存轨迹指标、结束原因、可见性和 qid；工具文本中不得携带奖励标签。
- 原始 token 不经 decode→encode 改写；需要追加上下文时使用 builder。
- Reward 放在最后一个有效 assistant 生成位置。异常以 tool 消息结尾时不要把 reward 落在被屏蔽的最后一位，应按生成 mask 寻址；无有效生成的失败轨迹明确返回 0 奖励。

不要复写已采样的前缀，不向当前 rollout 加入后续轨迹信息。所有四组采用同步 on-policy rollout，初版关闭异步训练、speculative decoding 和 MTP。

### 7.2 质量奖励

复用 Hotpot 官方 normalize/EM/SF1，令 V 为输出协议正确且所有引用均可见：

\[
R_Q=\mathbf1[V]\,(0.6\,EM_{answer}+0.4\,F1_{support}).
\]

句子级 support 集用 `(doc_id,sid)` 映射回官方支持事实。仅有答案正确、没有证据的输出最多获得答案分，不能自动获得支持分。空答案、畸形最终 JSON 或引用不可见信息时 V=0；工具中途可恢复错误不直接抹掉最终成功。拒答作为合法空答案但 EM=0、SF1=0，不能因快速失败获得效率奖励。

映射前核对原始内容哈希/源别名；同标题、同 sid、不同原句不能获得正确支持分。保留官方 metric 原版输出，同时报告严格来源检查后的支持与 grounded 指标，不能靠文档名碰撞提高 reward。

额外只记录而不加入 reward：grounded success、证据覆盖率、串行轮数、重复调用率、原子调用数和时延。所有组都允许自然提前结束，不设置 A 的最低工具次数。

使用每组自己的 SFT checkpoint 作为初始 actor 与冻结 KL reference；说明这是相同的训练规则、不同的 SFT 参考分布。禁止 ref 随 actor 更新。KL 默认采用上游 `low_var_kl`、系数 0.01，`algorithm.use_kl_in_reward=false` 避免重复计算。无 critic。

### 7.3 真实配置与预算校验

重点覆盖 `algorithm.adv_estimator=grpo`、`actor_rollout_ref.actor.strategy=fsdp2`、`actor_rollout_ref.ref.strategy=fsdp2`、`actor_rollout_ref.rollout.name=vllm`、`actor_rollout_ref.rollout.n=4`、`trainer.total_training_steps=200`、`trainer.v1.trainer_mode=sync`。

还须显式映射并在 resolved config 断言以下字段，避免继承上游默认值：

```text
actor_rollout_ref.actor.use_kl_loss=true
actor_rollout_ref.actor.kl_loss_coef=0.01
actor_rollout_ref.actor.kl_loss_type=low_var_kl
actor_rollout_ref.actor.loss_agg_mode=seq-mean-token-mean
actor_rollout_ref.actor.clip_ratio=0.2
actor_rollout_ref.actor.clip_ratio_low=0.2
actor_rollout_ref.actor.clip_ratio_high=0.2
actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1
actor_rollout_ref.actor.use_dynamic_bsz=false
actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1
actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1
actor_rollout_ref.rollout.calculate_log_probs=true
algorithm.use_kl_in_reward=false
algorithm.rollout_correction.rollout_is=token
algorithm.rollout_correction.rollout_is_threshold=2.0
algorithm.rollout_correction.rollout_rs=null
algorithm.rollout_correction.bypass_mode=false
algorithm.filter_groups.enable=false
trainer.v1.sampler.sync_refill_failed_groups=false
```

采用上游 decoupled old-policy 路线，记录 rollout/old/ref 三种 log-prob；工具观察和固定模板位置都不参与 PPO、KL、importance ratio 或长度归一化。逐轨迹 assistant-token-mean 使各轨迹的损失权重不随工具正文长度变化。importance clipping 的阈值是统一工程默认值，并不保证精确无偏；记录权重分布、截断率和引擎 log-prob 差异。若固定 commit 的适配层字段不同，追踪实际消费者修正映射，不以删掉整个检查解决问题。

长度字段显式设置 `data.max_prompt_length=2048`、`data.max_response_length=14336`、rollout `prompt_length=2048`、`response_length=14336`、`max_model_len=16384`。打开 `multi_turn.enable`，选择 `agent.default_agent_loop=search_agent` 并提供 `agent.agent_loop_config_path`。工具单次序列化响应上限设为 2,048 tokens，包含元数据；新 loop 遇到超限应返回明确错误，不复用上游静默截断路径。每轮实际生成上限 512 和总生成上限 4,096 由 episode controller 执行，不能将 14,336 当成每轮生成量。ref/old log-prob 同样关闭跨样本 packing，默认 micro batch=1。

`data.train_batch_size=64` 是 prompt 数，rollout 后为 256 条轨迹。检查锁定代码中 `ppo_mini_batch_size` 是否被乘 n；在该规则下设为 64 prompt-equivalents，目标每个 iteration 处理全部 256 条轨迹一次。不要把文档中的 64 再乘一次传入导致有效 batch 变大。将实际每次 optimizer 更新消费的 qid 数/trajectory 数写日志并在 smoke 断言。

训练 200 iterations，不因为更快就让 B/C/D 跑更多 iterations。不启用按正确率过滤全对/全错 prompt group，否则四组实际看见的 query 不一致。GRPO 全组同分时优势为零属于正常，记录 zero-advantage-group 比率，不通过造奖励打破。

## 8. 四节点启动脚本必须实现到可运行

### 8.1 SFT

`scripts/cluster/launch_sft_node.sh` 被 Slurm 每节点调用一次，内部使用已经准备好的同一 Python 环境：

```bash
torchrun \
  --nnodes=4 \
  --nproc_per_node=8 \
  --node_rank="$SAL_NODE_RANK" \
  --master_addr="$SAL_MASTER_ADDR" \
  --master_port="$SAL_MASTER_PORT" \
  -m search_agent_latency.training.sft \
  --resolved-config "$SAL_RESOLVED_CONFIG"
```

`training.sft` 应把解析后的配置交给上游 SFTTrainer/主入口，避免多次 Hydra 解析。实现时确认环境变量均由 launcher 解析真实 Slurm/SSH 信息生成，提供默认端口探测，缺失时报错。保存 rank/world size 启动记录。

Slurm job 默认 `nodes=4`、`ntasks-per-node=1`、`gpus-per-node=8`，每节点为数据加载/检索预留 CPU。srun 启动的是 4 个上述脚本。SSH 路线从解析出的 hosts 文件分别设置 rank 0—3，等待所有子进程并传播失败 exit code。

### 8.2 RL

`scripts/cluster/launch_rl.sh` 在同一 4×8 allocation 中：

1. 启动 job-scoped Ray head，显式绑定实际 head IP、端口、GPU=8、CPU 配额、独立 temp-dir。
2. 其余三个节点分别加入相同 cluster，不能连 localhost；worker 进程保持存活至训练结束。
3. 使用 Ray 状态查询等待**恰好四节点、32 GPU**，验证 placement，不只相信配置字符串。
4. 只在 head 启动一个 `search_agent_latency.training.rl` driver，向 verl 传 `ray_init.address` 指向现有 cluster；防止 driver 另起本地 Ray。
5. driver 成功退出后协调结束本 job 的 workers；trap 只清理本次记录的 PID/process group/temp-dir，不 `ray stop --force` 清理整机共享服务。
6. 失败时保存第一处异常、各节点日志与剩余 checkpoint，并返回非零。

默认通过当前 verl 的官方 Ray runtime environment 路线或统一绝对 Python 路径分发环境；不得让 head 用 uv 环境、workers 用系统 Python。

## 9. checkpoint、导出与恢复

SFT 在 step 32/64/96/128 保存；RL 每 25 iterations 保存，保留最后两个可恢复 checkpoint 及被选中 best checkpoint。保存 model、optimizer、scheduler、RNG、dataloader/query schedule cursor、各锁文件哈希。

实现 `sal checkpoint export --experiment A --stage sft --step 128`。复用 verl model merger 的实际 CLI/库，先检查该固定 commit 的 `--help`；不能直接拼接 rank 分片文件。导出包含 config/tokenizer/template/processor，校验分片 index。RL `init` 使用导出的 SFT checkpoint 而非初始模型。

恢复必须核对 experiment/seed/lock/query cursor；默认不自动捡同目录其他实验 checkpoint。实现显式 `--resume`，同一个训练中断续跑才读取 optimizer；跨 SFT→RL 只继承权重并初始化 RL optimizer。

## 10. 必须执行的验收

按以下顺序，修到成功再继续：

1. CPU：schema、dataset split、官方 metric、parser、visibility、reward 的单元测试。
2. 真实 Qwen template：序列化→parser→模板往返及 loss mask；不能用小模型 tokenizer 代替。
3. 真实检索：随机训练问题 search/read，未知 doc 拒绝、分页正确、没有 gold 字段。
4. Qwen3.8-27B：BF16 forward/backward，一步 loss 有限、语言参数变化、视觉参数不变。
5. 四节点 SFT smoke：2 optimizer updates，32 ranks，保存并复载。
6. 四节点 RL smoke：2 iterations、prompt batch 8、n=4，32 条轨迹；同时把 ppo_mini_batch_size 设为 8 prompt-equivalents，micro batch=1，保持全部 32 卡参与。不能沿用正式 64 的 minibatch 导致 batch 不可整除。检查真实工具交互、old/new log-prob 有限、mask 生效；正式训练恢复 64×4 配置。
7. 在更新前后对同一固定输入检查 actor 与 rollout 同步结果，防止 vLLM 仍使用初始权重；允许数值误差但不允许版本不同。
8. 恢复 smoke：从 checkpoint 继续一步；对比不中断路径的 qid cursor、optimizer step 和 RNG 恢复。
9. 导出模型在独立部署服务上完成 16 个真实问题，最终答案与引用可解析。

接口测试建议显式构造：工具返回含答案但被截断未显示、同名不同内容文档、两条工具调用、完全无工具回答、超时、输出超长。它们对应真实错误面，不只测试当前实现的 happy path。

完成入口：

```bash
bash scripts/prepare_all.sh --through A --cluster configs/cluster/local.yaml
bash scripts/train.sh --experiment A --stage sft --seed 1
bash scripts/train.sh --experiment A --stage rl --seed 1
bash scripts/eval.sh --experiment A --stage rl --profile quality
```

`prepare_all --through A` 必须实际准备模型、索引和 SFT/RL parquet，并执行 smoke；正式 128/200 step 训练由 train 启动，不因准备命令而静默开始。输出 `reports/A_readiness.json`，列出 PASS/FAIL/NOT_RUN、实际设备和产物路径。无 GPU 的机器只能输出静态检查通过，不能声称四节点训练已就绪。

## 11. 上游依据

- [固定版 Qwen3.5-27B FSDP2 示例](https://github.com/verl-project/verl/blob/7e14b6be05ab19b2edc63543d25dde901abcc81e/examples/grpo_trainer/run_qwen3_5_27b_fsdp.sh)
- [固定版多轮 SFT dataset](https://github.com/verl-project/verl/blob/7e14b6be05ab19b2edc63543d25dde901abcc81e/verl/utils/dataset/multiturn_sft_dataset.py)
- [固定版工具 parser](https://github.com/verl-project/verl/blob/7e14b6be05ab19b2edc63543d25dde901abcc81e/verl/experimental/agent_loop/tool_parser.py)
- [verl 多轮 rollout 说明](https://verl.readthedocs.io/en/latest/sglang_multiturn/multiturn.html)

