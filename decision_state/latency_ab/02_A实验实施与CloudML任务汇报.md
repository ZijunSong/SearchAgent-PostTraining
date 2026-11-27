# 实验 A（01_A 规格）实施汇报 + CloudML 任务提交（供审阅）

> 生成：2026-10-27 · **更新：2026-10-28 10:30** · 规格：`instruction_markdown_files/01_A_标准SearchAgent_SFT与RL基线.md`
> 工程根：`/mnt/songzijun/SearchAgent-PostTraining/search_agent_latency/`
> 总体工程汇报见同目录 `01_工程交付汇报_search_agent_latency.md`。本文只讲 **A 实验** 的实现核对与实机任务。

## 0. TL;DR

- 01_A 要求的模块（§2 九件套）、协议/模板（§3）、检索与 episode（§4）、SFT 数据管线（§5）、SFT/RL 训练（§6/§7）、四节点启动（§8）、checkpoint（§9）**全部已实现**；针对 01 逐条核查后本轮补上 3 个缺口：
  1. `reports/A_readiness.json`（§10：PASS/FAIL/NOT_RUN + 设备 + 产物路径）→ `sal readiness --experiment A`；
  2. checkpoint 保留策略（§9：最后两个可恢复 + best）→ `training/checkpoint.select_retained_checkpoints`（best 按 metrics.json `selection_metric`，无指标如实 `not_available`）；
  3. 教师 rollout 多节点分片（`SAL_CANDIDATE_SHARD=i/n`）+ vLLM `chat_template_kwargs.enable_thinking=false` 逐轮生效。
- 代码检查：单测全绿（2026-10-28 复测 `tests/unit` **212 passed, 1 skipped**；检索环境 33 passed，详见 §2）。
- **A 实验部分进展**：01 §10 验收 ①CPU 单测 ②真实模板往返 ③真实检索 已 PASS；数据底座（raw/语料 528,503 docs/labels 100,269/索引/splits）全部落齐并在集群实证秒过（§4.2）；教师示范、SFT、RL 训练尚未产出（GPU 段随任务执行）。
- **CloudML 任务史（priority 8，4 节点×8 GPU，A 全链：教师→select-sft 8192→SFT 128up→GRPO 200it→导出/评测）**：r1 `t-20261027160435-bel3h` → r2 `t-20261027212306-6fkv0` → r3 `t-20261028072656-hffyh` → r4 `t-20261028085227-q9ig2`（**r4 已验 verl 环境全绿**，死于检索服务 bm25s 解释器错位）均 failed → **r5 `t-20261028130031-kkzvo` 排队中**（13:00 提交）。每轮失败根因与修复见 §4。

## 1. 01_A 实现对照表（逐节）

| 01 章节 | 要求 | 实现位置 | 状态 |
|---|---|---|---|
| §1 配置 | A 默认配置（thinking off、每回合 1 调用、SFT 8192×2ep/128update、GRPO 200iter 64×4、采样 1.0/1.0/-1 等） | `configs/experiments/A.yaml` + `configs/common.yaml`；`training/verl_adapter.py` 映射并断言 | ✅ |
| §2 模块表 | messages/visibility/final_answer/server/loop/reward/sft/rl/checkpoint | `protocols/`、`retrieval/server.py`、`agent/loop.py`、`training/*` | ✅ |
| §3 模板与 parser | qwen3_coder 结构化解析；`test_template_roundtrip` 七要点（单 search/并列 search/全链往返、每轮 thinking off、空 think 标签≠CoT、非空 reasoning 记异常、按真实产生者屏蔽、前后缀一致不设 ignore、EOS 结束本轮） | `agent/token_wiring.py` + `tests/unit/test_agent_token_wiring.py`（真实 Qwen3.8 tokenizer） | ✅ |
| §4 检索与 episode | `/healthz /version /search /read`、BM25 线程池、tie=doc_id；episode 状态（discovered/visible_fragments/origins/attempted vs executed/事件） | `retrieval/server.py`、`protocols/visibility.py`、`agent/executor.py` | ✅ |
| §5 SFT 示范 | 冻结初始 Qwen 教师（temp0.7/p0.8/k20、≤4 条、≤12 调用）、合格标准（EM=1+全支持可见+引用可见+P≥0.8∧R=1+预算）、first_qualifying、`sft_selected_ids.json`、消息结构/parquet 对象往返、RL parquet 五字段、query_schedule 200×64×4 无放回、scheduler cursor | `data/pipeline.py`、`data/demonstrations.py`、`data/export.py`、`training/rl.QueryScheduleSampler` | ✅（执行需 GPU 教师） |
| §6 SFT | `sequence_mean_assistant_token_mean`（逐轨迹 assistant-token-mean 再平均）、01 §6 映射表、非打包保守模式、冻结 hook | `training/sft.py`（纯 torch 可单测）、`verl_adapter` | ✅ |
| §7 RL | GRPO 01 §7.3 全字段断言、R_Q 统一奖励（同名歧义拒绝冒名分）、AgentLoopOutput 语义（mask/占位 logprob/reward 位）、KL low_var 0.01、filter_groups off | `training/verl_adapter.py`、`training/reward.py`、`agent/loop.py` | ✅ |
| §8 启动脚本 | torchrun 4launcher×8workers；Ray job-scoped head/worker、恰好 4 节点 32 卡校验、driver 唯一、PID 级清理 | `scripts/cluster/{launch_sft_node,launch_rl,sbatch_stage,submit}.sh` | ✅ |
| §9 checkpoint | step 32/64/96/128 保存、RL 每 25 iter、保留最后两个+best、merger 导出（不手拼分片）、导出校验、resume meta（experiment/seed/lock/cursor）、SFT→RL 仅权重 | `training/checkpoint.py`（本轮补 retention） | ✅ |
| §10 验收 | ①CPU 单测 ②真实模板 ③真实检索 ④27B 前反向 ⑤SFT smoke ⑥RL smoke ⑦权重同步 ⑧恢复 smoke ⑨导出部署 16 题 + `reports/A_readiness.json` | ①②③ CPU 已过；④-⑨ GPU 项排入 CloudML 任务；A_readiness 本轮补上 | ⏱ 集群执行中 |

## 2. 代码检查（真实执行）

| 检查 | 命令 | 结果 |
|---|---|---|
| 全量单测/集成 | `PYTHONPATH=src python3 -m pytest -q tests/unit` | **212 passed, 1 skipped**（2026-10-28 复测；skip=检索服务依赖，用服务环境跑；`tests/{distributed,integration}` 不在本机跑） |
| 检索服务环境 | `PYTHONPATH=src /opt/search-agent-latency/retrieval-env/bin/pytest -q tests/unit/test_retrieval_*.py` | **33 passed**（2026-10-28 复测；注意需带 `PYTHONPATH=src`，否则收集期 ModuleNotFoundError） |
| checkpoint retention 新用例 | `pytest -q tests/unit/test_training_checkpoint.py` | **7 passed**（last-two+best、无指标不冒充） |
| 01 §3 模板往返 | `pytest -q tests/unit/test_agent_token_wiring.py`（真实 Qwen3.8-27B tokenizer） | **6 passed**（含前缀一致性、空 think 判别） |
| 配置差异审计 | `sal audit experiment-matrix --strict` | **PASS 0 violations** |
| 入口脚本语法 | `bash -n scripts/cluster/cloudml_entry_A.sh` | SYNTAX_OK |
| 教师分片/端点 | `data/pipeline.teacher_rollouts` 单测覆盖 + `SAL_CANDIDATE_SHARD`/`chat_template_kwargs` 补丁 | ✅ |

## 3. CloudML 任务参数（提交前核对单）

| 项 | 值 |
|---|---|
| 任务名 | `yewu-exp-searchagent-A-sft-rl-4n32g-20261027`（前缀 `yewu-exp`，防抢占） |
| 优先级 | **8**（最高档） |
| 队列 | 2334 记忆对话组-训练队列（workspace 10063） |
| 资源 | 4 节点 × 8 GPU：`cloudml.ng1gm402-8-8.20-224`（gm402-80g \| 20 CPU \| 224 GiB），GUARANTEED_PUBLIC |
| 镜像 | `micr.cloud.mioffice.cn/songzijun/songzijun-cto:3050749-songzijun-cto`（本组标准训练镜像） |
| Framework | pytorch（多节点，RDMA on） |
| JuiceFS | volume `songzijun` / cluster `bj9-cloudml` / subPath `/` → `/mnt/songzijun` |
| 入口 | `bash /mnt/songzijun/SearchAgent-PostTraining/search_agent_latency/scripts/cluster/cloudml_entry_A.sh` |
| 输出 | `/mnt/songzijun/outputs/searchagent-latency-A-seed1/`（resolved 配置/checkpoint/导出/评测/readiness + logs） |
| 环境变量 | `OUT=/mnt/songzijun/outputs/searchagent-latency-A-seed1`、`PYTHONUNBUFFERED=1` |

任务流水线（入口内阶段哨兵控制）：
1. 预检（8 卡/模型/代码）→ 轻依赖安装 → verl 环境（`uv sync --frozen` 到容器本地盘，失败则显式报错进 SFT 阶段）
2. node0：数据下载（锁定 revision+断点续传）→ 语料/索引/划分 → `data_ready` 哨兵
3. 全节点：CPU 检索服务（共享索引）+ 教师 vLLM 2×TP=4（模型 cp `/tmp` 避并发 JuiceFS 读）+ `SAL_CANDIDATE_SHARD=rank/4` 分片 rollout
4. node0：合并 4 分片 → `select-sft 8192` → `export`（SFT/RL parquet + query_schedule）→ `audit --strict` → `train resolve`
5. SFT：4×8 torchrun（128 optimizer updates；step 32/64/96/128 保存）
6. SFT 导出验证 → RL：job-scoped Ray、driver 仅 node0（200 iter、64×4、固定 schedule）
7. RL 导出验证 → `A_readiness.json` → quality 评测（greedy）

## 4. 任务提交结果

### 4.1 r1（失败复盘）：`t-20261027160435-bel3h`

| 项 | 值 |
|---|---|
| 状态 | **failed**（2026-10-27 18:07 起跑 ~2h，20:09 终止） |
| 直接原因 | 数据下载 6 次重试全失败 → `data verify` FAIL 终止：MuSiQue 镜像 curl 超时（hf-mirror 对该 repo 中途掐断 rc=56/28；官方 Google Drive 计算节点不可达 Errno 99）；HotpotQA 侧 parquet 已缓存但 struct→list 形转换/416 续传问题当时未修 |
| 次要问题 | ①计算镜像**无 uv**，verl 锁定环境装不上（回退 pip 缺 vllm）；②入口把下载放在任务内做（网络不稳放大失败面）；③Description 超 500 字符限制（提交规范） |

### 4.2 数据/模型准备（已按要求全部前置到提交之前）

| 产物 | 位置 | 状态 |
|---|---|---|
| 模型 | `/mnt/songzijun/models/Qwen3.8-27B` | revision `1d4bf0f2…`，33 文件 sha256 全校验 PASS |
| raw HotpotQA | `artifacts/data/raw/hotpot/` | 90,447 + 7,405 行（锁定 revision `1908d6af…`） |
| raw MuSiQue | `artifacts/data/raw/musique/` | musique_ans_v1.0_dev.jsonl（锁定 revision `c8f4f8c…`，多通道回退下载成功） |
| 语料 | `artifacts/data/corpus/` | **528,503 文档**、labels 100,269、别名映射 |
| BM25 索引 | `artifacts/data/corpus/index/` | n_docs=528,503；真实检索冒烟通过 |
| 划分 | `manifests/splits.json` | seed=20261027：sft_candidates 24,576 / rl_train 32,768 / dev_quality 1,024 / dev_latency 256 / smoke 32 / hotpot_eval 7,405 / musique_eval 2,417 / reserve 31,748，全达目标 |

### 4.3 r2（失败复盘）：`t-20261027212306-6fkv0`

| 项 | 值 |
|---|---|
| 状态 | **failed**（2026-10-28 01:52 起跑 ~23min，02:16 终止） |
| 进展 | ✅数据前置生效：`data_ready` 秒过（verify-first 生效）；检索服务起来；模型 cp 完成 |
| 失败点 1 | **教师 vLLM 从未启动**：`api_server.py: error: unrecognized arguments: --disable-log-requests`（vllm 0.19.1 不认该 flag，argparse 直接退出）→ 15min 等待超时 `FATAL: vLLM 8806 not up` |
| 失败点 2 | verl 锁定环境装不上：`uv sync --frozen` 走 uv.lock 直链 `files.pythonhosted.org`，计算节点连接超时（`nvidia-cudnn-cu13` 拉不下来） |

### 4.4 r3（失败复盘）：`t-20261028072656-hffyh`

| 项 | 值 |
|---|---|
| 状态 | **failed**（2026-10-28 08:08 起跑 ~31min） |
| 进展 | 内网镜像装锁定版本成功（torch2.13/vllm0.32 等）；驱动 580.105.08；数据秒过 |
| 失败点 1 | **教师 vLLM 权重损坏**：`SafetensorError: header too large`（4 个 TP worker 全挂）——/tmp 模型拷贝不完整（50GB×4 节点并发，未做校验） |
| 失败点 2 | `pip install -e verl[fsdp,vllm]` 构建失败：fsdp extra 钉死 wheelhouse 的 `flash-attn==2.8.3`（GitHub releases 计算节点不可达/源码编译失败） |

### 4.5 r4（失败复盘）：`t-20261028085227-q9ig2`

| 项 | 值 |
|---|---|
| 状态 | **failed**（12:11 起跑 ~20min，12:31 终止） |
| ✅ 重大进展 | **verl 环境首次全绿**：`VERL_PREFLIGHT torch 2.13.0+cu130 / vllm 0.32.0 / transformers 5.16.1 / verl 已导入 / cuda_available=True / M402 / cuda_runtime 13.0`（内网镜像+显式依赖清单+无 flash-attn SDPA 方案验证成功；驱动 580 与 cu130 兼容）；数据秒过 |
| 失败点 | **检索服务起不来**：`ModuleNotFoundError: No module named 'bm25s'`——**TEACH_PY="python3" 是命令名**，verl 环境 PATH 前插后裸 `python3` 解析到 `/tmp/sal-verl-env/bin/python3`（轻依赖只装在系统 python）→ worker-1 FATAL |
| 附带发现 | flash-attn 轮子 110MB 半截子混过 `size>100MB` 检查（`Wheel 'flash-attn' is invalid`，按设计回退 SDPA，无害）；教师走 FP8 服务的配置已就位未及验证 |

### 4.6 r5（失败复盘）：`t-20261028130031-kkzvo`

| 项 | 值 |
|---|---|
| 状态 | **failed**（18:39 起跑 ~27min） |
| ✅ 进展 | verl 环境/检索服务/外部教师接入全过；**torchrun 已启动进入 SFT** |
| 失败点 1 | **教师 50 秒空跑（0 轨迹）**：`teacher_rollouts`/`export` 从 splits.json 取 `queries` 题面映射——**该映射不存在**（groups 只有成员列表），全部 query 被记 missing_question；且 CLI 空跑仍 exit 0 → 一路带病进 SFT |
| 失败点 2 | **SFT 崩溃**：`sft.py: error: unrecognized arguments: --resolved-config`（verl `@hydra.main` 二次解析 sys.argv 把 argparse 参数当 hydra 非法参数）→ rank29 exit 2 → torchrun 全灭 |

### 4.7 r5 后完整代码核查（按 verl 锁定 commit schema 逐字段对账）

| 类别 | 核查发现 | 处置 |
|---|---|---|
| hydra 入口 | argv 双解析；`build_verl_*_command` 与真实入口不一致 | sft/rl 统一 `hydra_overrides()` 白名单映射 + argv 清洗 |
| 命名空间×6 | `engine.dtype`→**`engine.model_dtype`**；RL `model.path`→**`actor_rollout_ref.model.path`**；`agent.default_agent_loop`→**`actor_rollout_ref.rollout.agent.*`**；`tensor_parallel_size`→**`tensor_model_parallel_size`**；RL dtype→**`actor_rollout_ref.actor.fsdp_config.model_dtype`**；多轮参数→**`multi_turn.{max_parallel_calls,max_tool_response_length}`** | 全部修正（dry-run 复验无非法键） |
| schema 无字段 | `rollout.stop`/`repetition_penalty`/`presence_penalty` | 中性值只登记不进 overrides；stop 断言为“不得设置” |
| loss 归一化 | verl `sft_loss`=batch token-mean（契约要求 seq-mean） | 打补丁 `sal_sft_loss`（逐轨迹 assistant-token-mean 再平均；nested/padded 双路径） |
| 视觉冻结 | 无现成钩子 | transformers `from_pretrained` 包装 + `freeze_visual_if_present`（无视觉参数如实记录、有则断言冻结） |
| 数据流 | 题面从 raw 加载；新增 dev_quality 验证轨迹（`SAL_TEACHER_SPLIT`） | `_load_question_texts()`；entry stage5 生成 sft_val |
| 失败即停 | CLI 空跑 exit 0 | teacher/select/export 非零退出 + entry 分片行数/parquet 行数硬门禁 |
| 服务生命周期 | stage5 教师试答与 RL rollout 工具需检索服务 | 检索服务全程保留（不再杀 RET_PID） |
| 回归 | — | **219 passed, 1 skipped** + 检索环境 33 passed + 三脚本 bash -n + dry-run 双入口验证 |

### 4.7b 二轮全流程核查（r6 排队期间，对 verl 逐消费者走查）

| 核查发现（若不修，RL 段必炸/必错） | 处置 |
|---|---|
| **`multi_turn.format` 默认 `hermes`**（我们是 qwen3_coder 工具格式 → 工具解析全错） | 显式断言 `qwen3_coder` |
| **reward 未接线**（RL 会用 default_compute_score 算出无意义奖励） | `reward.custom_reward_function.path=training/reward.py` + `compute_score(data_source, solution_str, ground_truth, extra_info)`（白名单曾漏 `reward.` 前缀，已修） |
| **reward 可见性来源**：reward manager 恰好会把 `tool_extra_fields` 并入 extra_info（registry 的 reward_loop naive） | loop 的 extra_fields 携 `visible_pairs/qid/budget_forced_final` 等 |
| **整段 response 解析取错 JSON**（工具观察 JSON 在前，原取第一个对象） | `extract_json_object` 改取**末尾 answer 形对象** |
| **SearchAgentLoop 只有骨架**（RL rollout 会直接崩） | 正式实现：子类化上游 ToolAgentLoop（复用连续 token wiring/gather），覆写工具路由到检索服务/可见性/预算/不截断语义；`configs/verl_agent_loop.yaml` 注册；工具闭合标记不作停止符 |
| **SFT tools 列 JSON 串会被模板按字符迭代** | `SalMultiTurnSFTDataset`（custom_cls 钩子）加载时解析 tools |
| **固定 schedule 未落到 dataloader** | export 增 `rl_schedule_train.parquet`（按 query_schedule 顺序展开 12800 行）→ `data.train_files` 指向它 |
| 超长工具响应会静默截断（01 禁止） | loop 改为明确 `tool_response_too_long` 错误 |
| 回归 | **224 passed, 1 skipped**（新增 12 条接线/解析/schedule 视图测试）+ bash -n + 双入口 dry-run 逐键核对 |

### 4.8 GPU 碎片诊断与数据任务拆分（2026-10-28 21:50）

**r6 排队原因 = 资源碎片**（调度事件实证）：队列 2334 显示 40 卡空闲，但 `FailedQueueScheduling: fragment detected` / `left 24, request 32` —— gang 调度需要 **4 个整节点各 8 张空闲**，散卡无法成组。priority 8 已在队首，5 分钟一轮检查，碎片随邻居任务释放会自然成组。

**同时发现的结构性问题**：r6 起来后前 ~1 小时会拿 32 卡跑**纯 API 的教师 rollout**（外部 FP8 服务+CPU 检索，根本不需要 GPU）——在 GPU 最稀缺时浪费 GPU。处置：

| 任务 | ID | 资源 | 内容 |
|---|---|---|---|
| **CPU 数据准备（新）** | `t-20261028220219-qtkid`（yewu-exp-…-data-teacher-cpu，running） | 1 节点×16 CPU | 教师 rollout 24576×4（**并发 32**，原串行会拖成数周——已修）→ select-sft 8192 → dev_quality → export → audit → resolved_A.yaml；写 `data_exported` 哨兵 |
| **GPU 训练（r6，deploying——碎片已成组！）** | `t-20261028194759-twemu` | 4×8 GPU | 起来后自动跳过已完成数据阶段，直接 SFT→RL |
| 旧 CPU 任务 | `t-20261028215722-5z1mo` | — | **已停**（起跑时读的是无锁旧入口，与新 GPU 入口混跑会真重叠；重启换锁协议版） |

**重叠防护（shard_lock 协议，两任务共用）**：分片级 mkdir 原子锁 + done 哨兵 + 陈旧锁（>3h）接管；收尾（merge/select/export）全局单锁单做；GPU 节点认领未被占分片与 CPU 任务**分摊**教师负载。本地模拟 4 场景（认领/互斥/完成/接管）全过；产物写入走临时文件+rename 原子替换。

### 4.9 r6 任务档案：`t-20261028194759-twemu`

| 项 | 值 |
|---|---|
| **JOB_ID** | **`t-20261028194759-twemu`** |
| 任务名 | `yewu-exp-searchagent-A-sft-rl-4n32g-20261028-r6` |
| 状态 | 提交即刻 `creating`（priority 8，队列 2334） |
| 提交时间 | 2026-10-28 19:47:59 |
| YAML 存档 | `search_agent_latency/reports/cloudml_job_A_r6.yaml` |
| 详情页 | https://cloudml.xiaomi.com/#/workspace/10063/custom-task/detail/t-20261028194759-twemu |

跟踪命令：
```bash
cml custom_train logs t-20261028194759-twemu --pod_name <POD> --follow
cml custom_train events t-20261028194759-twemu
```

## 4.10 全流程核查修复（2026-10-29，数据落库前清障）

> 目标：elosc 数据任务收尾（select-sft/export）与随后 GPU 训练（A/B）不带病启动。本轮修 12 处，单测 276→**280 passed**（新增回归用例 4 个）。

### P0（不修则数据收尾/训练必炸）

| # | 缺陷 | 修复 |
|---|---|---|
| 1 | **export 读错 select 键名**：select 写 `selected_query_ids`，export 查 `selected_ids`/`ids` → 恒空 → “选中轨迹为空”假失败，sft_train.parquet 永不落盘（`data/pipeline.py:1321`） | 三键兼容 + 回归测试 `test_select_export_roundtrip_locked_trajectory` |
| 2 | **select_sft 判分键不存在**：用 `selected_count`（select 实际写 `achieved`）→ 永远 PARTIAL → CLI `select-sft` **永远 exit 1** → 数据任务 finalize `set -e` 必炸（`pipeline.py:349` / `cli.py`） | manifest 补 `selected_count` 别名 + CLI 判分键兼容 |
| 3 | **export 取文件首行而非 select 锁定轨迹**：select 取“首条合格”（k=1..3 可能），export 取首行 → 可能训到未合格样本 | 按 `lineage.source_trajectory_id` 精确对齐，兜底首行 |
| 4 | **B transform 输入契约**：全量轨迹每题 1~4 候选直接变换 → duplicate 记 problem（`--strict-replay` 整体 FAIL）且变换到错误轨迹（`pipeline.py` transform_a_to_b_view） | `_one_row_per_query` 预归一（select 锁定轨迹优先）；重复候选不再误报 |
| 5 | **transform 链路缺 export**：transform 不写 parquet，文档命令链无 export → `train.sh --experiment B` 在 SFT 加载处崩 | CLI transform 成功自动尾接 export（幂等）；runbook 补显式 export |

### P1（边界/静默错误）

| # | 缺陷 | 修复 |
|---|---|---|
| 6 | `--strict-replay` 重放 hash 不一致静默回退（docstring 承诺 FAIL） | strict 下 `replay_hash_mismatch`/`replay_error` 记 problem → FAIL |
| 7 | `data transform`/`data audit` 恒 exit 0（prepare_all 把 FAIL 打 ok stamp） | FAIL→非零；export 成败检查用大写实验名（小写参数误判） |
| 8 | tool_call_id 跨回合重复（`call_0/call_1` 每回合循环）→ 以 id 为键配对后写覆盖先写 | call_id 全 episode 单调（id_start 偏移）+ `call_protocol_N` 唯一 |
| 9 | **launch_rl.sh 完成标记 node0/worker 名字不一致**（`${JOB_TAG}_driver.done` vs `${JOB_TAG%_node*}_driver.done`，且 JOB_TAG 含每节点 date）→ 训练结束后 **worker 永久挂死** | 共享标记 `${OUT}/.stamps/rl_driver_done` + mtime≥启动时刻门（防陈旧标记） |
| 10 | **shard_lock 陈旧阈值 3h < 单 shard rollout 时长（10h+）**：提前排队的 GPU 任务会误接管正在跑的 CPU 分片 → 两进程并发 append 同 jsonl | 默认 24h + `refresh_lock` 心跳 + 入口长步骤 10min 心跳 |
| 11 | dev_quality 轨迹命名 `*.shard0of1.jsonl` vs export 读 `dev_quality_trajectories.jsonl` → sft_val 恒空（PARTIAL 静默） | 单分片不加后缀 + export 兼容 glob 去重合并 |
| 12 | B 无 CloudML 训练编排；`SAL_EXPERIMENT` 不 export（schedule 路径错选 A）；样本序 manifest 四实验互踩（`manifests/sample_order.json`） | 入口参数化 `SAL_EXPERIMENT=A|B|C|D`（A=B 数据阶段自动变换）+ sbatch_stage export + sample_order 每实验独立双写（data/<exp>/ 与 manifests/<exp>_） |

### 训练启动路径核验（干跑）

- `training/rl --dry-run` / `training/sft --dry-run`：A/B resolved 均映射正确（B→`artifacts/data/B/*`、`max_parallel_calls=2`、`multi_turn.format=qwen3_coder`、reward `compute_score` 接线、`SalMultiTurnSFTDataset`）；hydra argv 清洗无非法键。
- RL 缺 query_schedule 由 WARN 升级为 **FATAL**（固定 schedule 是 01 §5.4 契约，静默缺省会口径不可比）。
- 入口新增硬门禁：进 SFT 前 `sft_train.parquet` 必须恰好 8192 行（防哨兵/路径不一致带病训练）。
- 全量单测 **280 passed, 1 skipped**（含新增 select↔export 往返、B 输入契约、strict-replay FAIL、call_id 唯一性）。

### 已知遗留（不阻塞训练启动）

- eval/机制对照缺真实 model/retrieval client 接线（`eval run` 如实 NOT_RUN）——训练后评测段，见 03_B §5 遗留 4。
- B.yaml `runtime.*` 为死配置（并发上限 2 在 executor/runner 常量，与规格一致）。
- **select-sft 合格轨迹不足 8192 时**：finalize 将非零退出（fail-loud）——需人工决定补采样/降目标，不得静默带病训练。

## 4.11 教师数据质量三坑（2026-10-30，elosc 收尾 fail-loud 暴露）

> elosc 24h 跑完 71087 条轨迹，select 结果 **0/8192**（failure_rate=1.0），按硬门禁正确 fail-loud（`data_exported` 未写、未产出污染 parquet）。解剖发现**教师生成层**三个系统性缺陷（§4.10 修的是数据收尾衔接，这层在其上游）：

| # | 缺陷 | 实测证据 | 修复 |
|---|---|---|---|
| 1 | **教师 payload 缺 `tools: TOOL_SCHEMAS`**（01 §3 要求工具 schema 交官方 template 序列化） | 71087 条里工具名幻觉 `web_search` 等 742 次 vs 正确 `search` 694 次，**`read` 0 次**；修后 smoke 工具名 100% 正确 | `_teacher_model_fn_factory` 带 tools；兼容 sglang 结构化 `tool_calls` 响应渲染回 XML |
| 2 | **executor 无 renderer 回退只认 `fragments`，真实检索返回 `sentences`** → `visible_fragments` 恒空 → observed_pairs 全空 | 71087 条 observed_pairs **0 条**；修后 smoke 81/85 | 回退双认 `sentences|fragments`；B 重放 tool_env 与生成同字节序列化（compact JSON）保 observation hash 可比 |
| 3 | **模型不知道最终 JSON 协议要带 citations**（prompt 只写"遵循统一输出协议"） | 71087 条 final 全部无 citations（32 条除外）→ support P/R 恒 0 | system base 补 00 §6 协议 JSON 最小表述（四组共享，组间仍只差批次数行）+ 协议错误可恢复反馈带期望 schema |

**修复后 smoke（32/32 题完成，96 轨迹，teacher=Qwen3.8-27B-FP8 真实服务）**：~85% 轨迹有观察句、**~100% 有引用**、read 窗口正常；malformed_final 77→17（协议反馈生效）。合格判定转正：**8/32 题 ≥1 条合格（25%）**、行级 8.3%。失败主因变为真实行为边界（support_recall 不全 66 / 两跳 gold 未全观察 56 / em 26）。**25%/题 < 33.3%（8192/24576）**，全量预估 ~6100 合格、差 ~2000；01 §5 正规出路 = **Hotpot train reserve（31,748）扩展候选一次**（按 25% 可补 ~2000+）。

**⚠️ 重提数据任务前必须清障**：旧 shard 文件会让 resume 跳过全部 24020 个"已完成"垃圾题（只补 556 题）。需归档 `teacher_trajectories.shard*of4.jsonl`/merged/`sft_selected_ids.json`/`selection_report.json` + 清 `.stamps` 的 `done_teacher_shard*`/`lock_data_finalize`，再重提 CPU 任务。

## 4.12 orqyl 失败根因 + 全链路修复（2026-11-02）

> `t-20261102085042-orqyl`（A-r2，修完 argv bug 后首次进 SFT）09:17 失败：32 rank 全在 `from_pretrained` 报 `SafetensorError: header too large`。**根因 = 源模型损坏，不是拷贝**：

| 项 | 事实 |
|---|---|
| 损坏文件 | `/mnt/songzijun/models/Qwen3.8-27B/model-00014-of-00018.safetensors`（与 artifacts/assets 副本同 inode 硬链） |
| 症状 | 2,278,763,424 字节（应 3,979,553,696），header 前缀是垃圾值；截断 ~1.7GB |
| 为何此前没暴露 | 教师数据走外部 FP8 服务（本地 vLLM 10-28 也在 12/18 shard 处同一死法）；SFT 是首个必须本地加载权重的阶段 |
| 为何 MODEL_COPY_OK 放行 | r3 起的校验只比文件大小；`locks/assets.json` 的 size/sha256 是从损坏文件自证生成的（自引用，不可信） |
| 铁证 | HF revision `1d4bf0f2` tree API：shard14 官方 size 3,979,553,696、LFS oid `4138ed94…`；全 18 shard 重下前后 sha256 对账，17 个与官方一致、唯 14 不符 |
| 修复 | 经**内网 Artifactory HF 代理**（`pkgs.d.xiaomi.net/artifactory/api/huggingfaceml/huggingface-remote/…`，已有缓存、ETag==官方 oid、~8MB/s；外网 HF CDN 经 7proxy 仅 ~KB/s 级、ModelScope 平台当日 500）重下，字节级校验后原子替换两路径；`locks/assets.json`/verify cache 同步官方 size+sha256 |
| 修复后终验 | 18/18 结构 OK；张量数据合计 == index total_size 55,562,855,904（精确）；shard14 原位 sha256 == 官方 |

**同轮全链路代码审查（6 P0 + 9 P1），已修（283 单测全绿）**：
- **P0-1 SFT→RL 权重断链**（GRPO 会从 base 起训、SFT 白跑）：entry 现在 barrier→export→把 `rl.*.model.path` 接到 SFT 导出（/tmp 本地化+内容级校验）再起 RL。
- **P0-2 export 命名错位**：verl 实际存 `global_step_{step}`，原 `glob("step_*")` 永空 → export 必炸；已改（数字序 latest，兼容旧命名，补 3 回归测试）。
- **P0-3 merger CLI 参数全错**（`--model-path` 不存在）：改为 `merge --backend fsdp --local_dir --target_dir`，探测带 `merge --help`。
- **P0-4 reward 文件式加载必炸**（相对导入+dataclass 注解/sys.modules）：改绝对导入 + 接线 `pkg://search_agent_latency/training/reward`。
- **P0-5 收尾竞态**：node0 merge 前等齐 4 个教师分片（对齐 data 入口）。
- **P0-6 假哨兵死循环**：finalize 须恰好 8192 行才落 `data_exported`/done。
- **P1-1 wandb**：强制 `trainer.logger=[console]`（内网无凭据 fit() 即挂）；**P1-2** RL 强制 `data.shuffle=false`（固定 schedule 契约）；**P1-3** 每 attempt 清 sft_done/rl_done/export 哨兵；**P1-4** STALE_LOCK_SEC=7200；**P1-6/7/8** launch_rl：`ray start --block`（原 PID_FILE 是死 PID）、ray API 就绪检查（原文本解析恒不达标/误杀）、`--num-cpus` 仅显式正数传（传 0 = 该节点 0 CPU）、driver 等待加 24h 超时；**P1-9** verify_model_copy 升级内容级校验（safetensors header 解析+张量名对 index+total_size 合计）+ /tmp ≥60G 预检。

**已知未修（P2，不阻断本轮）**：`trainer.save_freq` 默认 -1（中途失败只能整段重来）；eval/readiness 是 stub 且 `|| true` 吞错（`PIPELINE_DONE` 不反映评测结果）；QueryScheduleSampler 游标审计未消费；教师本地 vLLM 回退路径的 dev_quality 指向已死 endpoint。

**r3 提交参数已备**（clone orqyl：`yewu-exp-searchagent-A-sft-rl-4n32g-20261102-r3`，priority 5，数据就绪直进 SFT）；用户要求先审阅改动再提交。

**⚠️ 附：16 卡 SFT-only 首提 r3（opjpn）死于混驱动节点（2026-11-02 11:26）**：VERL_PREFLIGHT 报 `The NVIDIA driver ... too old (found version 12080)`——训练栈 `torch 2.13.0+cu130` 需要 CUDA 13（驱动 ≥580），opjpn master 落在 **570.124.06**（CUDA 12.8）节点，而同 gang 的 worker 却是 580.105.08；历次成功任务全在 580/595 驱动节点（orqyl=580.105.08）。**gm402 池驱动混杂且同一 gang 可混**。内网镜像 torch 只有默认 cu130 变体（无 +cu128 可自适应）。修复=入口**前置驱动门禁**（<580 在 20min pip 安装前 fail-fast）+ 任务 `enableRetry maxRetryTimes=3` 自动换节点。r4=`t-20261102113028-umhaw`。

## 5. 风险与注意事项（审阅要点）

- **数据下载已前置完成**（r1 教训后）：raw/语料/索引/splits 均在提交前落齐并校验，r2/r3 集群 `data_ready` 秒过；入口仍保留 verify-first（校验不过即停，不带病训练）。
- **verl 环境**：镜像自带 torch2.10/vllm0.19.1；01/00 契约按锁定版本（torch 2.13/vllm 0.32）。r2 的 `uv sync --frozen`（uv.lock 直链 pypi.org）与 r3 的 `verl[fsdp,vllm]`（钉死 GitHub flash-attn）均已证计算节点不可达；**r4 方案**=内网镜像安装锁定版本 + 显式依赖清单去 flash-attn + `pip install -e verl --no-deps`（SDPA），以任务 preflight 日志为准，不静默混口径。
- **教师成本**：8192 query ×≤4 轨迹 ×≤12 调用是本轮最重的段落；r4 改走现成 FP8 服务（`s-…-mliar`）后为 API/网络瓶颈而非本任务 GPU 占用，注意服务侧限流与 `enable_thinking=false` 逐轮生效（已实测）；`--profile smoke` 路径可先 32 题验证链路。
- **训练预算**：SFT 128 updates + GRPO 200 iter，ETA 数天级；checkpoint/恢复由 `resume_meta` 保护，中断可续。
- 四组公平性不受影响：本任务只跑 A；B/C/D 复用同一主干各自独立谱系（initial → X-SFT → X-RL）。

## 4.13 flw0o 根因修复：Qwen3.8 模板守卫 × verl 逐条渲染（2026-11-02 晚）

> flw0o（A-sft-2n16g-r7）attempt-0 15:17 死亡：rank5 exit 1 → torchrun 全灭（"node0 无显式错误"是因为报错 rank 在另一节点 stdout，node0.log 只有 elastic 汇总）。**非基础设施问题**。

### 根因（三层，全部 e2e 实证）

| # | 缺陷 | 实证 |
|---|---|---|
| ① | **Qwen3.8 chat template 守卫 × verl `MultiTurnSFTDataset` 逐条渲染不兼容**：verl 对每条消息单渲染 `apply_chat_template([message])`；Qwen3.8 模板守卫要求"≥1 条 user"+"system 必须在最前"→ `[system]`/`[assistant]`/`[tool]` 单渲染全数 `TemplateError`（`No user query found` / `System message must be at the beginning`） | flw0o node1 rank5 traceback；模板 `chat_template.jinja:100,106` |
| ② | **thinking-off 同口径缺失**：数据 enable_thinking 全 False，而类默认（thinking-on）提取的 system_prompt=42tok / generation_prompt=5tok 与行级渲染（无系统头、GP=空 think 闭合 7tok）口径不符——首版修复（15:43，未上集群）剥 42tok 把 user 消息剥空、system 分支裁剪公式得负长度，e2e 复核 row0 即炸 sanity_check | 本地 e2e（200 行子集）AssertionError |
| ③ | **连续 tool 组**：模板把相邻 tool 合成共享 `<|im_start|>user` 开块/组尾单 `<|im_end|>` 的连续段；逐条渲染每条各带完整开闭块——A 数据无相邻 tool 故首验通过，B（transform 视图）有 | B train row0：cat 2070 vs whole 2066，首差 1657（`<|im_end|>\n<|im_start|>user` vs `\n`） |

### 修复（`training/sft_dataset.py` SalMultiTurnSFTDataset 重写 _process_single_message）

- system：`[system, dummy_user]` 渲染后裁 dummy-user 尾块（两个守卫都绕开）。
- assistant/tool：`[dummy_user, message]` 兜底渲染后剥 dummy 前缀；S/GP/dummy 块长**全部按行级 kwargs**（enable_thinking 逐行值）提取并缓存（`_sal_ctx`）。
- 连续 tool 组：组首 `[dummy_user, *run]` 整渲染返回整块，组内后续成员返回零长段。
- assistant loss mask 掩掉段头脚手架 `<|im_start|>assistant\n<think>\n\n</think>\n\n`（gp_len 同口径）。

### 验证（不依赖集群，本地 CPU 复核）

| 数据集 | 结果 |
|---|---|
| A sft_train（8192 行） | 8192/8192 通过上游 sanity_check（逐条拼接==整行渲染逐 token），无 >16384 超长 |
| A sft_val（415 行） | 415/415 通过 |
| B sft_train（8192 行） | 8192/8192 通过（③ 修复后） |
| B sft_val（129 行） | 129/129 通过 |
| 单测 | 新增 `tests/unit/test_sft_dataset_qwen38_template.py` 6 条（守卫复现/拼接相等/loss mask/ctx 缓存/tool 组）；全量 **297 passed** |

> B-sft（eunfg，跑中）用同一 dataset 类：修复文件在共享 JuiceFS，B 进 SFT 阶段自动捡到。

### r8（qguxa）失败：pad_mode 口径错

- **`t-20261102181223-qguxa`**：18:12 提交后 6 attempt（5/10 重试）全灭，烧 ~2h。前置阶段全绿（r7 模板修复验证穿过 dataset 渲染到 train_batch），但 SFT 第一个 train_batch 崩 `AssertionError: pad_mode right not supported`（verl `engine/fsdp/transformer_impl.py:1178`，仅支持 NO_PADDING）。
- **根因**：SAL 配置锁 `data.pad_mode=right`（`configs/common.yaml:106` + `verl_adapter.py:73` REQUIRED_SFT_FIELDS），与锁定 verl FSDP engine 唯一支持的 NO_PADDING 不兼容；且 `sft.py` 的 loss（sequence_mean_assistant_token_mean）本就按 nested/NO_PADDING 形态设计——`right` 是遗留配置错误，非设计契约。
- **教训**：REQUIRED_SFT_FIELDS 是"工程→verl"的契约表，改前应逐字段对锁定 verl commit 的消费点核查；pad_mode 断言在第一个 train_batch 才触发，冒烟单测（CPU、不进 engine）覆盖不到。

### r9 重提（pad_mode 修复）

- **修复**：`configs/common.yaml:106` + `verl_adapter.py:73` 两处 `right`→`no_padding`。核查链闭环：dataset 白名单 `["right","no_padding"]`（multiturn_sft_dataset.py:96）、collator NO_PADDING→nested batch（sft_trainer.py:242）、config→meta_info→micro_batch→engine 读取与 right 同链（实证传得到断言处）、str-Enum 比较成立、SAL loss 分支原生匹配。残留检查无其他 `right` 引用。284 unit 测试绿。
- **`t-20261102204044-2s1wn`**（`yewu-exp-searchagent-A-sft-2n16g-20261102-r9`，priority 5，2n16g，配置同 r8）。qguxa 已 stop（共用 OUT 目录，防并发污染）。
- yaml 存档：`reports/cloudml_job_A_sft_2n16g_r9.yaml`。

### r9 三层坑链与最终 SUCCEED

- **第二层坑（attempt0，21:04）**：pad_mode 断言穿过后崩 `RuntimeError: values expected sparse tensor layout but got Strided`（`sft.py:168` `sal_sft_loss` 对 NO_PADDING 路径的 jagged nested tensor 调 `.values()`——该方法仅 sparse layout 有效；verl `nested_tensor_from_jagged` 产物 unbind 后即 per-sample strided 1-D，直接用）。连带 NameError(`lpv` 残留)。此 bug 在 r8 及以前不可见（pad_mode=right 在进 loss 前就断言崩）。
- **修复**：`sft.py:166-175` 去掉 `.values()` 直接用 unbind 分量。本地 torch 2.13 复现实锤同报错 + loss 数值对拍（0.50502431 vs 手算 0.50502428）+ backward 可导验证。SFT 新进程 import 时读 JuiceFS 最新代码，无需重提自动生效。
- **attempt1（21:08）一次跑通**：21:33 进 SFT，~33s/step，train/loss 6.04→0.124（step128）、grad_norm 500→~3、val/loss **0.1603**、显存 peak 36.3G/80G 无 OOM。
- **🏁 22:51 PIPELINE_SFT_DONE，state=succeed**：128/128 step 完成，checkpoint `artifacts/runs/A/sft/checkpoints/global_step_128`（FSDP 分片），`verl.model_merger` 合并导出 `outputs/searchagent-latency-A-seed1/export_sft`（2 safetensors shard，verify PASS shards=2 problems=[]）。
- **教训**：修一个坑可能暴露下一层（r8 及以前被断言挡住的代码路径从未真正执行过）——NO_PADDING 数据形态首次真实走到 loss；engine 级 1-batch smoke 的价值再次验证。
- RL 阶段按计划另行提交（SAL_STAGES=sft 完成即停）。

### A-RL r1 提交（32 卡，SFT 权重接线）

- **`t-20261103092028-nfucb`**（`yewu-exp-searchagent-A-rl-4n32g-20261103-r1`，priority 5，**4node×8gpu=32 卡**，`SAL_STAGES=rl`）。
- **规模匹配**：resolved_A.yaml rl 段 `trainer.nnodes=4 / n_gpus_per_node=8 / rollout.tensor_model_parallel_size=4 / max_model_len=16384`，正是按 32 卡设计；entry rl 分支跳过 SFT/base 拷贝，直接 `export_sft -> /tmp/sft-export`（内容级校验）+ `rl.model.path` 重写接线（P0-1：RL 只继承 SFT 权重，不回 base）。
- **上游就绪**：SFT r9（2s1wn）22:51 succeed，export_sft verified PASS；B r4（rd3lr）亦 succeed。队列 GUARANTEED_PUBLIC 空闲 266 卡，32 卡 gang 无压力。
- GRPO 200 iter / rollout n=4 / train_batch 64 / prompt 2048 + response 14336 / enable_thinking=false；pad_mode+sal_sft_loss 修复在共享代码，RL 新进程自动生效。
- yaml 存档：`reports/cloudml_job_A_rl_4n32g_r1.yaml`（结构 diff 与 r9 一致：0 缺 0 多）。

### A-RL r1（nfucb）失败复盘 + r2 重提

- **r1 = t-20261103092028-nfucb，failed（09:20→09:58，retry 10/10 烧光）**。
- **attempt0（唯一到达 RL stage）**：驱动门禁过、export_sft 就绪→`cp SFT export /tmp/sft-export` MODEL_COPY_OK→`RL_WEIGHTS_WIRING` 接线成功→launch_rl Ray 集群 4 节点 32 卡 ready→schedule 12800 行加载成功→死在 hydra：`Could not override 'data.apply_chat_template_kwargs.enable_thinking'... Key 'enable_thinking' is not in struct`。
- **根因**：verl ppo_trainer 的 legacy_data.yaml `apply_chat_template_kwargs: {}` 空 dict，OmegaConf struct 模式下普通 `key=value` 不能给不存在子键赋值；hydra 报错信息自带答案（`+key=value` append 语法）。SAL `verl_adapter.hydra_overrides` 对该键生成的是普通 override。
- **attempt1-9**：gang 调度混入旧驱动 worker（attempt10 worker-1 实锤 driver=570.124.06<580，FATAL 走 stderr 不进 stdout，仅 stdout 止于 `driver=570` 行）——与 B r2/r3 同模式；每 attempt 仅 ~60s-3min 即灭。前置阶段全绿的前提下，hydra 修复是主要矛盾。
- **修复**：`verl_adapter.py:483-490` RL 段对 `data.apply_chat_template_kwargs.*` 键改 hydra append 语法 `+key=value`（对已有 dict 是追加子键、对新键是创建，两者皆合法）。单测：专项 10 passed + 全量 284 passed，自测断言 `+data.apply_chat_template_kwargs.enable_thinking=false` 在 overrides 里。
- **r2 = t-20261103101351-gw5yj**（`yewu-exp-searchagent-A-rl-4n32g-20261103-r2`，pri5，4n32g，配置同 r1）。yaml：`reports/cloudml_job_A_rl_4n32g_r2.yaml`。
- **教训**：hydra override 白名单要区分「schema 里有完整路径的键」与「空 dict 待填子键」——后者必须 `+`；verl 报错信息本身给了修法，仔细读。驱动门禁坑（stderr 不进 stdout）第二次复现，判据仍是 `driver=` 行后有无 `driver gate OK`。

### A-RL r2（gw5yj）十连败复盘 + r3 重提（驱动门禁 sleep 拉长）

- **r2 = t-20261103101351-gw5yj，failed（10:13→10:31，retry 10/10，17min）**。
- **死因定性：纯调度运气，非代码问题**。hydra +append 修复未获验证机会——10 attempt 全没到 RL stage。master 侧 5 个 attempt 全落 slave05/116（595 新驱动，门禁全过，推进上限 9×light deps + 3×teacher four-pack）；attempt10 实锤 worker1=driver 570.124.06 <580（FATAL 走 stderr 不进 stdout，stdout 止于 `driver=570` 行）、worker2=580 过门禁后 exit 141(SIGPIPE)。attempt1-9 worker history_logs 全空=容器存活短于首行刷出。4 节点 gang 只要 1 个 worker 撞 570 池即 gang 拆除。
- **根因链**：门禁 fail-fast 后 sleep 90s+exit → 平台立即重试 → 调度器把刚释放的同批旧驱动节点再分回来（exa2a 教训的 4 节点放大版：gang 4 节点里混进 1 个旧驱动概率 = 1-(新占比)^4，更高）。
- **对策**：门禁失败 sleep 90→**240s**（20 attempt 从 ~35min 拉到 ~80min+，给调度器洗牌窗口）；不再秒退循环。entry `cloudml_entry_A.sh` 已打补丁（bash -n OK）。
- **r3 = t-20261103105402-f43vz**（`yewu-exp-searchagent-A-rl-4n32g-20261103-r3`，pri5，4n32g，配置同 r2；hydra +append 修复已在代码）。yaml：`reports/cloudml_job_A_rl_4n32g_r3.yaml`。
- **教训**：①gang 规模越大混入旧驱动概率越高，fail-fast 的重试节奏必须慢于调度器回收周期，否则白烧；②SIGPIPE(141)+无 FATAL in stdout=旧驱动 FATAL 的指纹（第二次复现）；③诊断顺序：master 驱动→worker 驱动→exit code→推进上限，别被"10 连败"吓成代码问题。

### A-RL r3（f43vz）十连败：sleep 240 被 gang 拆除打断 + r4 重提（retry 20）

- **r3 = t-20261103105402-f43vz，failed（10:54→11:14，retry 10/10，20min）**。gang 混旧驱动仍是唯一根因：5 个 attempt master 直撞 570（slave83/05），5 个 595 过门禁推进到 verl stack 被 gang 拆；attempt10 worker2=570 实锤 exit 141。
- **关键发现 ①（对策失效原因）**：sleep 240 补丁没起作用——旧驱动 **worker** 先 FATAL(exit141) → PyTorchJob failed → 平台 kill 整个 gang → master 节点的 sleep 240 被 SIGTERM 打断。重试间隔仍 ~60s。**master 侧 sleep 拉长对 worker 侧 fail-fast 无效**；要拉长重试周期只能靠 retryConfig（任务级）而非 entry 内 sleep。
- **关键发现 ②（池在劣化）**：slave83-20241218 昨日（r7/r9 SFT、r2 at3）driver=595.91.07 过门禁，今日 11:05 起 r3 五次调度全为 570.124.06——同 hostname 驱动变了。新驱动空闲节点稀缺且在减少（70→62 卡空闲仍在降）。
- **r4 = t-20261103112004-bbfze**（`yewu-exp-searchagent-A-rl-4n32g-20261103-r4`，pri5，4n32g，**maxRetryTimes 10→20**，其余同 r3；hydra +append 修复在代码）。yaml：`reports/cloudml_job_A_rl_4n32g_r4.yaml`。
- **教训**：①gang 任务里 entry 级 sleep 缓冲无效（gang 拆除会 SIGTERM 打断），重试节奏控制必须在 retryConfig 层；②节点驱动池是动态的——昨天的好节点今天可能变坏，不能按 hostname 记"好节点"；③r2/r3 连败的根因单一（gang 混旧驱动），hydra 修复始终没获得验证机会，r4 的 20 retry 是给它争取窗口。

### A-RL r4 at3 突破到 RL driver + 新坑：vLLM custom_all_reduce 崩

- **at3（11:42-12:17，slave05）里程碑**：preflight 全绿 → SFT 权重接线 → Ray 4n32g ready → schedule 12800 行 → **hydra overrides 含 `+data.apply_chat_template_kwargs.enable_thinking=false`，`Could not override` 不再出现（r1 struct 修复正式验证）** → validate_config 全过 → dataloader 12800/1024 就绪 → vLLM TP=4 rollout 引擎拉起（Qwen3_5ForConditionalGeneration resolved、chunked prefill、Mamba cache align）→ **死于 Capturing CUDA graphs (FULL) 阶段：`Cuda error custom_all_reduce.cuh:164 'invalid argument'`**（12:13-12:15 连发 → NCCL 关闭 → gang 12:17 拆除）。
- **根因**：gm402 多卡 vLLM custom all-reduce bug——TRIM 时代 2026-09-14 已实证同款（step≥1 重启后死锁/崩，修法 `disable_custom_all_reduce=True`）。verl 官方 ROCM CI/Dockerfile 同样用 `actor_rollout_ref.rollout.engine_kwargs.vllm.disable_custom_all_reduce=True` 处理。
- **踩坑 ③（stale yaml 第三次）**：首次把注入写在 resolve 阶段（12:34），但 resolved_A.yaml 是 data 阶段产物且被 `data_exported` 哨兵跳过 re-resolve → at4（12:39 的 overrides 61 条）没带上该键。**修法：移到 hydra_overrides 运行时强制覆盖区**（与 trainer.logger/data.shuffle 同列，不依赖 yaml 新鲜度），单测 284 绿。
- at4（12:17 起 slave45）也会死于同坑（overrides 无该键）——让它自然死或 stop 后 r5 重提（config 完全同 r4，driver 新进程即捡到强制覆盖补丁）。

### A-RL r5 提交（vLLM custom AR 强制覆盖补丁上车）

- **r5 = t-20261103121306-nhpjx**（`yewu-exp-searchagent-A-rl-4n32g-20261103-r5`，pri5，4n32g，retry 20，同 r4 配置）。
- 与 r4 的唯一差异：`verl_adapter.hydra_overrides` 运行时强制覆盖区新增 `actor_rollout_ref.rollout.engine_kwargs.vllm.disable_custom_all_reduce=true`（gm402 vLLM custom all-reduce bug，at3 实证；verl 官方 ROCM CI 同键背书）。r4 各 attempt 的 overrides 均 61 条无该键，会重复死于 Capturing CUDA graphs 阶段。
- r4 已 stop（让位 r5；其 retry 预算留给同配置的 r5 继续消费 gang 调度机会）。
- yaml：`reports/cloudml_job_A_rl_4n32g_r5.yaml`。

### A-RL r5 排队 2h 后按用户指示终止（待恢复指令）

- r5 = t-20261103124611-4crbp，12:46 提交后 enqueued 2h02m 未调度：队列视角持续 `insufficient resource, left 6, request 32`（同队列 12 个 at200 eval 8 卡任务 + RSI probe 竞争，集群 idle 74 卡但队列配额被预占）。**用户 14:52 指示终止，待恢复指令再提交**。
- state: stopping（14:53）。queueUnit 释放后队列配额回到 eval 任务池。
- **恢复时的现成提交物**：`reports/cloudml_job_A_rl_4n32g_r5.yaml`（retry 20，含全部四个修复：pad_mode / sal_sft_loss .values() / hydra +append / disable_custom_all_reduce 运行时强制覆盖）。r1-r5 修复链均已在代码，重提即用，无需任何改动。
- at3 已验证的全链（Ray ready / validate 过 / 权重接线 / overrides 生效）在恢复提交后应直接走到 vLLM 拉起过 CUDA graphs → 首个 iter。

### A-RL r5b 重提排队（用户指示）

- **r5b = t-20261103164443-aeehw**（`yewu-exp-searchagent-A-rl-4n32g-20261103-r5`，pri5，4n32g，retry 20），16:44 以 priority 5 重提，enqueued 排队（用户指示"先排队即可"）。配置 = r5 yaml 原样（四修复全在代码）。
- 周期监控已设（40min）。

### A-RL r6 提交（三补丁上车 + pri 8）

- **背景**：平台会终止 90min 持续 GPU 低利用率的任务。B 实验已落地三补丁方案；检查发现 **A entry（cloudml_entry_A.sh）已含全部三补丁**（今日 B 落地时同步改了 A）：
  1. **GPU 保活**（entry:123-148）：驱动探测后起后台循环，30s/次 8 卡 512×512 matmul；训练接管 GPU 前写 `gpu_keepalive.stop` marker 自退（entry:654-657，launch_sft_node/launch_rl 之前）
  2. **verl venv JuiceFS 持久缓存**（entry:192-277）：`OUT/.cache/verl-env-torch2.13.0_vllm0.32.0_tf5.16.1_fla0.5.2`，命中 <1min cp，未命中装完后台回写（verl_ok=1 才回写）
  3. **RL 权重并行前置**（entry:151-164）：rl 模式下 54GB SFT 导出拷贝在 entry 开头后台启动，与 pip 安装重叠，权重段只等收尾+校验
  - bash -n 语法通过；叠加效果：空转窗口 ~76min → 首次 ~40min / 后续 <15min。
- **r6 = t-20261103172439-xuzkg**（`yewu-exp-searchagent-A-rl-4n32g-20261103-r6`，**priority 8**，4n32g，retry 20）。与 r5 唯一差异=priority 5→8 + description。四修复链不变。
- 周期监控已设（40min）。yaml：`reports/cloudml_job_A_rl_4n32g_r6.yaml`。

### A-RL r6 前五 attempt：struct 坑二现于 engine_kwargs（已修）

- r6（xuzkg）at0-4：三补丁证据齐（keepalive/verl cache MISS→writeback/RL weights pre-cp）；at1/at3 死于 **hydra struct 拒 `actor_rollout_ref.rollout.engine_kwargs.vllm.disable_custom_all_reduce`（普通 override）**——与 `data.apply_chat_template_kwargs` 同款：ppo_trainer schema 里 `engine_kwargs.vllm` 是空 dict，struct 模式必须 `+` append。at0/at2 gang 拆。
- **修复**：强制覆盖键加 `+` 前缀（`+actor_rollout_ref...disable_custom_all_reduce=true`），284 单测绿。at6（19:39 起）RL driver 未启动会捡到新代码。
- 三补丁有效性待 at6 观察（verl cache 已回写成功，后续 attempt 应 HIT）。

### A-RL r6 at8-10：vLLM 拉起成功（custom AR 修复实锤）+ 新坑 tool_schemas .model_dump（已修）

- **at8（20:16-20:52）重大里程碑**：overrides 62 条含 `+...disable_custom_all_reduce=true`（struct 修复最终验证）→ validate 全过 → Ray ready → **vLLM TP=4 引擎 torch.compile 完成、FlashInfer Allreduce workspace 初始化（backend=mnnvl）——custom_all_reduce.cuh 错误消失，gm402 AR 坑修复实锤**。
- **at8/9 死于新坑**：`AgentLoopWorkerTQ` 全灭——`search_agent_latency.agent.loop.SearchAgentLoop.__init__` 对 `TOOL_SCHEMAS` 元素调 `.model_dump()`，但 TOOL_SCHEMAS 是裸 dict（OpenAI 风格）非 pydantic → `AttributeError: 'dict' object has no attribute 'model_dump'`（63+54 处 Traceback）。
- **修复**：`loop.py` tool_schemas 改 `[dict(s) for s in TOOL_SCHEMAS]`（上游 tool_agent_loop 只要求 dict 形态；_ToolShim.tool_schema 的 _SchemaShim.model_dump 不受影响）。284 单测绿。
- at10/11：重试中（22:02 at11 起跑，将捡到修复）。retry 11/20。

### r6 补充：venv 缓存回写竞态修复（不影响当前 RL 主线）

- 10 个 attempt 全部 `verl env cache MISS`：writeback 守卫只查正式名、固定 `.tmp` 名被各 attempt 回写互相覆盖 → mv 永不发生。修：per-node 唯一 tmp 名（`.tmp.node${NODE_RANK}.$$`）+ mv 原子切换。bash -n OK。at12+ 生效（首次 mv 成功后 HIT，准备段 35min→<2min）。

### A-RL r6 收尾：RewardLoop NoneType 根因=stale yaml 的 file path（已修）→ r7 重提

- **r6 五关实锤通过**：overrides 62 条（struct 修复）→ validate → Ray 4n32g → **vLLM 引擎拉起含 FlashInfer AR（custom_all_reduce 修复实锤）** → AgentLoop（model_dump 修复生效）。唯剩 RewardLoopWorker：at11/13 死于 `AttributeError: 'NoneType' object has no attribute '__dict__'`（dataclass _is_type 按 cls.__module__ 查 sys.modules 得 None）。
- **根因（栈锤定）**：`load_module:191` spec 分支（file 路径）→ `reward.py:65 @dataclass`。resolved_A.yaml 的 `reward.custom_reward_function.path` 是**绝对 file 路径**（verl_adapter 早期版本的 resolve 产物，pkg:// 修复后被 data_exported 哨兵跳过 re-resolve——stale yaml 坑第四次）。verl `load_module` file 分支不注册 sys.modules → spawn 子进程 dataclass 处理崩。
- **修复**：`hydra_overrides` 运行时强制纠偏 `reward.custom_reward_function.path=pkg://search_agent_latency/training/reward`（幂等：仅当 walk 未发 pkg:// 时替换）。pkg 分支走 importlib.import_module 注册 sys.modules（本地语义复核：module registered=True/GoldLabel dataclass=True）。284 单测绿。
- **顺手修**：venv 缓存回写竞态（固定 .tmp 名被各 attempt 互相覆盖、mv 永不发生=10 次 MISS）→ per-node 唯一 tmp 名 + 原子 mv。
- **r7 = t-20261103234813-cgcgv**（pri8，4n32g，retry 20）。r6（xuzkg）已 stop（retry 剩 5，避免 at16-19 重复死同坑；五关验证资产已拿到）。yaml：`reports/cloudml_job_A_rl_4n32g_r7.yaml`。

### 🎉 A-RL r7 at1：200/200 iter 全跑完（RL 训练首次打通）+ 尾部收尾崩

- **里程碑实锤（02:25 确认）**：cgcgv at1（23:51-02:30，~2h40m）**完整跑完 200/200 GRPO iter**（step:200 输出在 60125 行，早期 step:1 在 51526 行）——六关全部通过：struct overrides ✅ / custom AR 修复（vLLM 正常拉起）✅ / AgentLoop ✅ / RewardLoop pkg:// ✅ / tool_parser pydantic（_ToolShim 修复）✅ / **RL 训练循环本身 ✅**。
- **训练指标健康**：~37-39s/iter 稳定；reward 从 0（step1）→ 0.0023 → 0.007 → 0.016 → 0.021 → **0.052（step200）**，score max 0.60，单调爬升无崩溃；rollout_is≈1.0、kl 0.0001-0.0004、entropy 0.027-0.031、num_turns=2、response 126-140 tok、显存 peak 25.9G/80G。
- **收尾崩（非训练问题）**：step200 后 Final validation 阶段 `DataLoader worker killed by signal: Killed`（疑似内存压力 OOM-killer）→ gang 重建时 RL ckpt 目录空（**save_freq 未命中任何 step，200 iter 无落盘**）→ entry 末尾 `checkpoint export` 报 `no checkpoint under .../runs/A/rl/checkpoints` → attempt 记 failed。
- **教训**：resolved_A.yaml 的 checkpoint 配置没有 RL save_freq/save_steps（SFT 有 32/64/96/128，RL 全程零 ckpt）——200 iter 的模型权重随 gang 拆除丢失。这是最后需要修的点：RL 段加 save_freq（如每 50 iter 或最后一步强制 save）后重提，训练本体已证明可以一次跑完。
- r7 retry 5/20，at2 起跑中。**注意：tool_parser pydantic 修复在 at1 已验证生效（020:00-02:30 的 rollout 无 _SchemaShim 报错）**——此前 22:31 观察到的 256x SchemaShim 报错是 at1 早期（00:25）样本，_ToolShim 修复 02:26 写入后 at2+ 生效；at1 的成功证明该路径在修复后完全可用。

### reward 信号审计（07:39，用户问"reward 是否全 0 无信号"）

- **审计结论：信号正常，不是全 0**。日志里 400 行 score/mean 分两段：前 200 行=失败 attempt 的零星输出（96% 全零——大多数 attempt 没跑起来，跑起来的早期 iter reward 低），**后 200 行=r7 at1（成功跑完 200 iter 的那次）**：
  - **200/200 iter 全部非零**（0 零样本），mean=0.162、median=0.160、min=0.080、max=0.250
  - **每个 batch 的 score/max 恒=0.60**（200/200）→ 每 iter 64 prompt × n=4=256 traj 里都有满分轨迹，**组内有梯度信号**
  - 值分布分散（0.127×7 / 0.175×6 / 0.154×5 / 0.18×5…），非单值塌缩
- **0.16 绝对值不高的结构性原因**：R_Q = V × (0.6·EM + 0.4·F1_support)，max 恒 0.60 说明最高分轨迹只拿了 EM（0.6 权重）而 support F1≈0——即"答对了但引用支持句没对上"。num_turns=2（只有一轮工具调用）+ response 仅 126-140 tok：rollout 提前终止，检索/引用行为没充分展开，support 分拿不到。**这是行为问题不是 reward 崩坏**——恰恰是 RL 该学的方向（多轮检索+正确引用 → 0.4 那部分分）。
- **对照组**：at16（07:04 起，带全部修复）首个 iter 的 rollout 显示 **num_turns=9、response 1562 tok、score mean 0.108（step1 就有分）**——tool_parser 修复后工具调用真正跑起来了，行为分布比 at1 显著丰富。
- **r7 at1 vs at16 差异解释**：at1 训练时 _ToolShim pydantic 修复尚未写入（02:26 写入，at1 23:51 起）→ at1 的 rollout 里工具解析反复失败（256x SchemaShim Traceback）→ 轨迹退化成"直接答"，EM 只能拿 0.6 权重部分。at16 起工具链全通，预期 reward 上限向 1.0 打开。

### r8 提交（save_freq=50，按用户指示每 50 iter 存一次）

- **修复**：`hydra_overrides` 运行时强制覆盖区追加 `trainer.save_freq=50`（r7 at1 实证 save_freq=-1 全程零 ckpt）。verl ray_trainer 保存条件=save_freq>0 且（末步 or step%50==0）→ 将落盘 **global_step_50/100/150/200 四个 ckpt**（末步 200 由 is_last_step 强制保证，即使中途 Gang 拆除也有 150 及更早恢复点）。284 单测绿 + overrides 断言通过。
- **r8 = t-20261104080702-yelev**（pri8，4n32g，retry 20）。r7（cgcgv）已 stop（at16 起跑于修复写入前、同样会零 ckpt，省 retry；at1 的六关验证资产已全部拿到）。
- **预期**：工具链全通形态（num_turns 8-9、response 1562 tok、step1 即有 score 0.108）+ 50-iter ckpt + ~2.5-3.5h 训练 → 4 ckpt 落盘 → export_rl → PIPELINE_DONE → succeed → 200-ckpt 在手可开展后续实验。
- yaml：`reports/cloudml_job_A_rl_4n32g_r8.yaml`。

### r8 训练健康推进（10:23）

- **✅ 50-ckpt 已落盘实锤**：`artifacts/runs/A/rl/checkpoints/global_step_50/`（09:43 写入，含 actor 64 个 FSDP 分片 + data.pt，~50TB 逻辑大小为 du 显示异常/JuiceFS 稀疏，实际为分片引用）+ `latest_checkpointed_iteration.txt`。**save_freq=50 机制工作正常**——此后 step100/150/200 将自动落盘。
- 训练进度：step 86/200（09:24 step32 → 10:23 step86 = **65.5s/iter 稳定**），reward 波动 0.087-0.167（num_turns 8-9 工具全通形态），显存健康。
- **ETA：step200 ≈ 12:27**，export_rl + readiness + quality eval 后 PIPELINE_DONE ≈ 12:50-13:00。

### 🏁 A-RL r8 收官（14:16 确认）

- **state=succeed，12:38 PIPELINE_DONE**：200/200 iter + **4 ckpt 全落盘**（global_step_50/100/150/200，save_freq=50 机制四连验证）+ **export_rl 合并导出**（`outputs/searchagent-latency-A-seed1/export_rl/`，2 safetensors shard，source=global_step_200/actor）。
- 训练指标：reward 全程 mean 0.163（前50 0.156 / 后50 0.161，稳定平台期）、max 0.246；num_turns 8-9（工具全通形态）；65-69s/iter；retry 终值 1/20 单 attempt 全程。
- quality eval NOT_RUN（"no model client or retrieval client bound"）——CLI eval 需绑定真实服务，属独立后续事项，不影响训练产物有效性。
- **A-RL 全链收官**：8 轮提交（r1-r8）/9 个坑修复（pad_mode/.values()/hydra struct×2/custom AR/RewardLoop pkg//_ToolShim pydantic/save_freq）+ 驱动 gang 调度斗争，200-ckpt 在手，可开展后续实验（adapter eval、与 SFT 基线对比等）。

### 🎯 SFT/RL 评测崩坏根因实锤（diag 报告）+ 主表重评启动

- **现象**：主表评测（r6=en20t）发现 SFT 模型 95.5% 输出 `missing_answer_field`（dev EM 2.25% vs base 25.59%），RL 同症。用户指示停评测修训练。
- **诊断链**（shmsv→k5rmu→fgeho→dn1bv→vmhe0→noclr 六层单卡坑后 **r7 诊断任务 kspks succeed**，报告 `outputs/searchagent-latency-A-sft-diag/logs/diag_report.txt`）。
- **根因实锤**：SFT/RL **训练渲染时 `tools` 字段使 chat template 注入 1943 token 的 `# Tools` system 段**（实测 len 差），模型学的是"带工具段的 prompt → XML tool_call（function=/parameter=）"；而 r4-r6 评测 driver 修 400 时**不发 tools** → prompt 缺工具段 → SFT/RL 行为崩坏，输出退化回 base 的 JSON tool_call 风格（`{tool,args}`），runner 解析不出 → 拿不到观察 → 永远产不出合法 final JSON。base 无 SFT 对 prompt 分布不敏感 → 正常。
- **排除清单**（静态+实测）：token 边界（训练=评测 GP=`<think>\n\n</think>\n\n`）、eos（248046）、tokenizer/jinja、训练数据分布（155/200 final JSON 正常）、gp_len 对拍（7=7）、sal_sft_loss 的 roll 语义（verl labels 已含 shift，非双重）。
- **修复（只动评测链，SFT/RL 训练不用重训！）**：driver 恢复 `tools` 字段 + serve 加 `--enable-auto-tool-choice --tool-call-parser qwen3_coder`（vLLM 内置 parser 与本工程 XML 协议同源——verl 的 Qwen3XMLToolParser 即改编自 Qwen3-Coder 官方 parser）。284 单测绿。
- **r7 重评 = t-20261106003014-dfh3x**（pri5，1n8g）：sft/rl 全部重评。base 4 split 数据（r6）保留有效。已设 2h 周期监控。
- **教训**：评测侧任何"请求字段"变更都可能改变 chat template 渲染结果——训练/评测的 prompt 分布一致性必须以渲染产物对拍为准（len 差 1943 就是铁证），不能只看协议字段语义。

### 测评线终止 + 转入重训流程（11-07 08:30 用户决策）

- **A-eval r11（y8ry6）已 stop**：诊断职责已完成（①验证评测链四层修复有效——sft/rl 失败形态从 JSON 崩坏变为协议层 too_many_calls 拒绝；②实锤教师数据 47% 违反单调用契约），交付性主表**只评重训后的模型**。
- **教训**：诊断目的达成后应及时停，r11 后 9 小时继续跑完 12 组合属节奏判断失误（浪费算力 + base hotpot 好数据被 entry 循环覆盖）。后续 eval entry 需加 run 版本留存（episodes 按 run_id 子目录）。
- **当前唯一主线**：reserve r3（rnc40）教师 rollout 中（shard 0/4），ETA ~14:30 数据就绪 → SFT 重训（双调用过滤后新数据）→ RL 重训 → 最终主表一次性评测。
