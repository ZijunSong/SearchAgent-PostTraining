# search_agent_latency 工程交付汇报（供审阅）

> 生成：2026-10-27 · **更新：2026-10-28**（增补 A 实验部分进展：数据/语料/索引/划分落齐、CloudML r1→r4 任务史）· 对应规格：`instruction_markdown_files/00_工程契约_*.md` ～ `05_统一验收_*.md`
> 工程根：`/mnt/songzijun/SearchAgent-PostTraining/search_agent_latency/`
> 本文是交付汇报存档（05 §12 清单口径），细节以仓库内 `reports/implementation_status.json`、`reports/readiness.json`、`reports/A_readiness.json` 为准。A 实验实现核对与 CloudML 任务详情见同目录 `02_A实验实施与CloudML任务汇报.md`。

## 0. TL;DR

- 六份规格要求的**全部代码已实现**并单测通过：系统 Python `tests/unit` **212 passed, 1 skipped**（2026-10-28 复测；skip 为检索服务依赖，见 §7 环境）；检索服务环境 `/opt/search-agent-latency/retrieval-env` **33/33 passed**（同日复测）。
- 真实产物已拿到：模型资产锁定+校验（revision `1d4bf0f2…`，33 文件 50.2GiB sha256 全通过）、verl 锁定 checkout（`7e14b6be…`）、配置差异审计 PASS；**数据链已全部落齐**——raw HotpotQA 90,447+7,405 行 / MuSiQue dev 2,417 行（sha256+revision 锁定）、语料 **528,503** docs（1,021,682 去重合并）、labels **100,269**、BM25 索引建成、splits seed=20261027 各集全达目标（见 §2）。
- **A 实验（01_A）已部分推进**：规格 §10 验收 ①CPU 单测 ②真实 Qwen 模板往返 ③真实检索 已 PASS；④-⑨（BF16 前反向 / SFT smoke / RL smoke / 权重同步 / 恢复 smoke / 导出部署）为 GPU 项，随集群任务执行。教师示范、SFT、RL 训练**尚未开始产出**。
- **CloudML 4 节点×8 卡任务**（A 全链流水线，priority 8）：r1 `t-20261027160435-bel3h`、r2 `t-20261027212306-6fkv0`、r3 `t-20261028072656-hffyh` 均 **failed**（每轮根因与修复链见 02 文档 §4）；r4 `t-20261028085227-q9ig2`（2026-10-28 08:52 提交）**排队中**。r2/r3 已在集群验证：数据前置 verify-first 秒过、检索服务可起。
- **TRAIN_READY=NOT_RUN**：本机无 GPU（`nvidia-smi` 缺失）；GPU smoke/正式训练必须在集群执行。未伪造任何指标/哈希/READY 状态；缺项全部显式列出。

## 1. 项目路径与代码概要

**`/mnt/songzijun/SearchAgent-PostTraining/search_agent_latency/`**（独立工程，不动其他训练方法）。
CLI：`sal`（console_scripts 已注册；开发态 `PYTHONPATH=src python3 -m search_agent_latency.cli`）。

| 子系统 | 文件 | 职责要点 |
|---|---|---|
| 配置/工具 | `config.py`、`utils/{hashing,io,tokens}.py` | common+experiments 分层解析、预算契约断言、真实 Qwen tokenizer 计数、`fit_sentence_window`（Unicode code-point 游标、超长句区间切分不丢字不重叠） |
| 协议 | `protocols/{messages,tools,final_answer,visibility}.py` | qwen3_coder 工具块解析/渲染（多调用不提前截断）、`top_k=5` 运行时强校验、`read` 仅限已发现 doc_id、最终 JSON 严格解析+引用可见性、片段区间并集可见性、`EpisodeState` |
| 检索 | `retrieval/{index,server,client,renderer}.py` | bm25s 全局稀疏索引（tie=doc_id、preview≤128 tokens 标预览）、FastAPI `/healthz /version /search /read`（CPU 线程池、未知 doc 结构化错误不自动 search、expand 与 standard 逐字一致）、httpx 异步客户端（超时/连接错误结构化返回）、standard/extractive 双 renderer（确定性抽取、回退原因、不重编号） |
| Agent | `agent/{loop,executor,termination,token_wiring}.py` | serial/parallel 执行器（episode 并发 2、独立超时、单项失败不取消他项、按模型输出顺序回传、执行前快照依赖检查、attempted/executed 分计）、预算 final-only（`budget_forced_final`）、`run_episode`+`SearchAgentLoop`（verl 延迟 import；response_mask 仅真实生成位、reward 落最后有效生成位）、官方模板往返+连续 token wiring 前缀一致（真实 tokenizer 验证） |
| 数据 | `data/{hotpot,musique,corpus,splits,demonstrations,export,pipeline}.py` | 续传下载（元数据/字节双通道、curl `-C -`、停滞检测）、`hotpot_musique_pooled_v1` 语料（sha256 doc_id、同名不同正文不覆盖、源 ID 别名、MuSiQue paragraph=内部 sid=0）、`split_seed=20261027` 精确+近重复分组互斥划分、教师轨迹筛选（EM=1+全支持可见+引用可见+P≥0.8∧R=1+预算内、first_qualifying、lineage）、SFT/RL parquet（arguments 对象往返）、`query_schedule` 200 iter×64 prompt×4 rollouts 无放回 |
| 训练 | `training/{reward,verl_adapter,sft,rl,checkpoint}.py` | `R_Q=1[V]·(0.6·EM+0.4·F1_support)`（同名同 sid 歧义拒绝冒名分；gold 仅 reward 层可见）、verl 字段映射+coverage 强制（未消费配置即报错）+01 §7.3 全字段断言、`sequence_mean_assistant_token_mean` assistant-only loss、视觉前缀冻结断言（不猜不存在的配置）、固定 query schedule sampler（cursor 恢复、拒绝 refill/重采样）、verl merger 导出+分片校验+resume meta 校验、checkpoint retention（最后两个可恢复+best，无指标如实 `not_available`） |
| 变换/评测 | `transforms/{parallelize,early_stop,compress}.py`、`evaluation/{metrics,runner,statistics,audit}.py` | B read-read 保守合并+依赖校验+重放 hash；C 前缀 `safe_stop=coverage∧answer_ok∧citation_ok∧stable`、25% anchor 预登记、泄漏审计 8 条；D 确定性抽取压缩+expand 逐字恢复；官方 Hotpot normalize/EM/F1/SF/joint+MuSiQue 段落级；trace.jsonl 15 字段、T_E2E/T_first_final_content/TTFT·TPOT 三口径（后端不暴露则 null 不伪造）；paired bootstrap+Bonferroni 非劣检验族；experiment-matrix/lineage/datasets 三审计 |
| 入口 | `scripts/{bootstrap,prepare_all,train,eval}.sh`、`scripts/cluster/{submit,sbatch_stage,launch_sft_node,launch_rl,cloudml_entry_A}.sh` | srun=4 launcher（非 32 torchrun）、Ray job-scoped head/worker（真实 head IP、端口探测、恰好 4 节点 32 卡校验、PID 级清理不 `ray stop --force`）、断点续作 prepare 流程、CloudML 全链入口（阶段哨兵 `.stamps/`） |

## 2. 模型、数据、索引路径与 revision

| 资产 | 位置 | revision / 状态 |
|---|---|---|
| 主模型 Qwen3.8-27B | `/mnt/songzijun/models/Qwen3.8-27B`（`Qwen3_5ForConditionalGeneration`，混合线性注意力，18 safetensors 分片） | `1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0`；33 文件 50.2GiB 逐文件 sha256，`sal assets verify --offline` **33/33 PASS**（非 LFS 指针）→ `locks/assets.json` |
| raw HotpotQA distractor | `artifacts/data/raw/hotpot/` | **已落齐**：train 90,447 行 + validation 7,405 行，revision `1908d6afbbead072334abe2965f91bd2709910ab`，逐文件 sha256 → `hotpotqa_download_manifest.json` |
| raw MuSiQue ans v1.0 dev | `artifacts/data/raw/musique/` | **已落齐**：2,417 行，revision `c8f4f8c9465fb69d31a8eae894c3fd509c4ca321`（hf-mirror 多通道回退下载成功），sha256 → `musique_download_manifest.json` |
| verl | `third_party/verl` | `7e14b6be05ab19b2edc63543d25dde901abcc81e`（克隆+检出验证）。环境策略（r2-r4 迭代后）：内网镜像安装锁定版本（torch 2.13/vllm 0.32 等）+ 显式依赖清单（verl-core+fsdp+vllm，**去 flash-attn**）+ `pip install -e verl --no-deps`；flash-attn 轮子 `artifacts/wheels/` 前置下载中（到货则装，缺省 SDPA） |
| 检索服务环境 | `/opt/search-agent-latency/retrieval-env` | bm25s 0.3.15 / fastapi 0.162 / httpx 0.28.1 / uvicorn 0.54（独立于训练环境，符合 00 §2.2） |
| 语料/标签/索引 | `artifacts/data/corpus/`（`public_corpus/` + `private_labels/` + `index/`） | **已建成**（2026-10-27）：`hotpot_musique_pooled_v1` **528,503** docs（输入 1,021,682，sha256(title+canonical_text) 合并重复 493,179，无 short-id 碰撞；docs.jsonl sha256 已记）；labels **100,269**（含 support_not_in_context 冲突显式记录不冒名）；BM25 索引 n_docs=528,503，真实检索冒烟通过 |
| 数据划分 | `manifests/splits.json` | **已生成**：`split_seed=20261027`，输入 100,269 问、去重丢 43、与官方 eval 精确/近重复排除 0；sft_candidates 24,576 / rl_train 32,768 / dev_quality 1,024 / dev_latency 256 / smoke 32 / hotpot_eval 7,405 / musique_eval 2,417 / reserve 31,748，**全达目标** |

## 3. 四组 SFT 数据 / query 集 / 变换比例

**部分完成**——数据底座（raw/语料/labels/索引/划分）已就绪并校验；教师轨迹与 parquet 尚未产出（依赖 GPU/教师服务）：
- `sal data teacher-rollouts --experiment A`：冻结初始 Qwen3.8-27B、thinking off、temp 0.7/top_p 0.8/top_k 20、每题 ≤4 条、≤12 调用。⚠️ 执行通道变更（r2/r3 教师 vLLM 起服务失败后）：改用现成部署 **Qwen3.8-27B-FP8** 服务 `s-20260730150312-cjf4o-mliar`（SGLang，已实测 `chat_template_kwargs.enable_thinking=false` 逐轮生效），任务内不再起 vLLM/拷贝权重；lineage 如实记 `cloudml-service:s-…-mliar@Qwen3.8-27B-FP8`（**FP8 量化口径，与契约 BF16 初始模型同源不同精度，已登记为偏差**）。支持 `SAL_CANDIDATE_SHARD=i/n` 多节点分片。
- `sal data select-sft --experiment A --count 8192`：合格=官方 EM=1 ∧ 全 gold 支持句已观察 ∧ 引用可见 ∧ support P≥0.8∧R=1 ∧ 共同预算内；锁定顺序取第一条合格；写 `sft_selected_ids.json`+失败率统计。**未执行**。
- `sal data transform --from A --to B --strict-replay` 等：B 转换失败保留同 query 原 A 轨迹（一题一条 8192 不变）；`parallel_transform_applied`/转换率待真实轨迹后如实统计（为零则报 `parallel_sft_signal=false`，不造数）。
- query 集互斥/去重由 `sal data audit --strict` 与 `sal audit datasets` 强制（划分已落盘，见 §2）。

## 4. 四节点 smoke

**NOT_RUN**（smoke 级）：本机无 GPU、无 slurm/4 节点主机。`configs/cluster/local.yaml` 显式列 missing（hosts/GPU/网卡发现），无占位符 READY。`sal smoke --experiment A` → `unit_tests: PASS`、`train_smoke: NOT_RUN (no real 4x8 GPU cluster)`。

集群侧进展（CloudML 4×8 任务，非 smoke 正式产物）：r2/r3 已实证数据前置 verify-first 在集群秒过、CPU 检索服务可起、模型可 cp 到本地盘；教师服务/verl 环境两处失败已定位并修（见 02 §4.3-4.4）。01 §10.5-10.9 的 SFT/RL smoke、权重同步、恢复、导出复载待 r4 执行后逐项落 `reports/A_readiness.json`。

## 5. TRAIN_READY 状态与未完成项

**TRAIN_READY=NOT_RUN**（当前最高 `STATIC_READY=PASS`；ASSETS_READY 随 §2 数据落齐已实质满足、待 readiness 命令复核刷新）：

1. **GPU 待验**（`reports/model_compatibility_pending.json`）：BF16 前向/反向（语言参数变、视觉参数冻结）、FSDP2 4×8 SFT smoke+复载、GRPO smoke+vLLM 权重同步、verl merger 导出复载、attention/DeltaNet 后端实测值。
2. ~~raw 全量下载~~ **已完成**（2026-10-27，见 §2；r1 的下载失败根因=入口任务内下载+网络不稳，已前置到提交前）。
3. **教师示范生成**（8192×SFT 数据）：执行通道已定（FP8 服务分片 rollout，见 §3），待 r4 集群执行。
4. **verl 训练环境收尾**：改内网镜像锁定版本+显式依赖清单（无 flash-attn，SDPA）；`flash_attn-2.8.3` 轮子 `artifacts/wheels/` 前置下载中（GitHub 限速，到货则装）。
5. **SFT→RL→导出→评测全链**：随 r4 流水线执行（SFT 128 updates → GRPO 200 iter，checkpoint 由 `resume_meta` 保护可续）。

实录：`reports/implementation_status.json`（模块/命令/产物/阻塞逐项）；任务史与失败复盘：`02_A实验实施与CloudML任务汇报.md` §4（r1-r4 均有 job ID 与 YAML 存档 `reports/cloudml_job_A_r*.yaml`）。

## 6. 正式启动命令（集群就绪后直接复制）

```bash
bash scripts/bootstrap.sh
sal cluster configure --auto --profile slurm_4x8
bash scripts/prepare_all.sh --through A --cluster configs/cluster/local.yaml   # 模型/数据/语料/索引/教师/导出/审计/smoke
sal readiness --all --require TRAIN_READY

bash scripts/train.sh --experiment A --stage all --seed 1    # SFT→导出验证→RL→导出验证
bash scripts/eval.sh  --experiment A --stage rl --profile quality
# Slurm：scripts/cluster/submit.sh --experiment A --stage all --seed 1
# CloudML（当前采用）：bash scripts/cluster/cloudml_entry_A.sh（阶段哨兵 OUT/.stamps/）
```

- 资源画像：每组 **4 节点 × 8 GPU**（H100 80GB/H200 级）；SFT=`torchrun` 32 workers（`WORLD_SIZE=32`）；GRPO=job-scoped Ray cluster + 单 driver，vLLM TP=4（8 replicas），actor/ref FSDP2 world 32。
- 输出目录：训练 `artifacts/runs/A/seed1/`（resolved 配置/checkpoint/导出/training_budget.json），评测 `artifacts/eval/A_rl_quality_seed1/`，报告 `reports/`；CloudML 任务输出 `/mnt/songzijun/outputs/searchagent-latency-A-seed1/`（logs + .stamps）。
- 快速迭代 seed=1；最终确认按固定 seeds `[1,2,3]` 重复（同一训练 checkpoint 上换采样 seed 不算独立训练 seed）。

## 7. 评测/报告：已跑与未跑

**已跑**：
- `sal audit experiment-matrix --experiments A B C D --strict` → **PASS 0 violations**（§2.1 允许差异 vs §2.2 必须全同逐项核对）。
- `sal audit lineage/datasets --strict` → 缺训练产物时按设计 **FAIL 不放行**。
- `sal eval run` / `sal report build` 无服务冒烟 → **NOT_RUN 空表 + failures.jsonl + frontier NOT_RUN 说明**（无模拟值）。
- CPU 单测/集成（2026-10-28 复测）：`tests/unit` **212 passed, 1 skipped**；检索服务环境 `test_retrieval_*` **33 passed**。覆盖 schema、split、官方指标、parser、visibility、reward、预算、并发/依赖/超时错误面、模板往返、数据导出 roundtrip、统计可复现、审计矩阵。
- 真实检索冒烟（BM25 索引 528,503 docs）：search/read 链路通过。

**未跑（依赖集群/数据）**：教师示范与 SFT/RL 正式训练；四组质量/时延评测；机制对照 5 项（A_batch_runtime、B_serial_executor、B-SFT/C-SFT vs RL 保留、C_compact_runtime、D_standard_runtime）；paired bootstrap 非劣结论。

## 8. 环境与工程红线备忘

- **本机限制**：无 GPU；Python 默认 CA 路径空 → `config.py` 自愈 `SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt`（curl 正常、Python https 校验失败问题）；uv 需 `--system-certs`。
- **venv 一律 `/opt/search-agent-latency/*`**（CLAUDE.md 禁止 /mnt 建 venv）。
- **下载只读锁**：revision 一律取 `locks/assets.json`，不自动跟随 main。
- **禁止伪造**：所有缺项 PASS/FAIL/NOT_RUN 如实标注；评测空表不填模拟提升；失败任务（r1-r3）不进任何正式汇总。
- **四组公平性**：训练继承独立（初始 Qwen → X-SFT → X-RL）；等 query/更新预算（128 SFT updates + 200 GRPO iter），不声称等 FLOPs；统一 R_Q（latency_coef=0）。教师 FP8 服务口径偏差仅影响 A（及后续同教师组）数据生成的采样分布，lineage 已登记，不影响四组间共享的 query/预算/奖励契约。
- 代码细节契约：`search_agent_latency/docs/IMPLEMENTATION_CONTRACT.md`。
