面向接手 MiSearchAgent（MSA）模型训练工作的同学。覆盖：业务现状与线上链路、代码库与分支、训练数据、训练流程（SearchAgentRL + CML）、评测体系（rag-eval）、分节奏工作计划、已知坑。
1. MSA 业务与现状（5 分钟了解）
1.1 MSA 是什么
MiSearchAgent（MSA）是小米产品垂直领域的检索问答 agent：收到用户 query 后，先 pre_search 预检索，再进入多轮「检索 → 证据策展 → 精读」循环，最后 end(answer=...) 给出答案。核心机制是 EM（EvidenceManager，证据管理）：每轮把命中文档策展进证据池，只把真正进入池子的证据喂给模型，避免上下文膨胀。
一条 query 的完整协议链（训练与推理同协议）：
pre_search → [search / curate / read]×N → end(answer=...)
1.2 必读入口
内容
地址
MSA 代码库 API 集成文档
https://git.n.xiaomi.com/xiongzhuang3/MiSearchAgent/-/blob/main/docs/api_integration.md
测试 GUI（手工验证效果）
http://mi-search-agent-p4t.ai.srv/gui
EM 架构升级方案（飞书，技术方案正本）
https://mi.feishu.cn/wiki/NBxFwQK0HiSXY0kx0UIcO30Bnmh
线上模型部署（qw38-27B 接口）
https://cloudml.xiaomi.com/\#/workspace/10063/model-service/detail/s-20260730150312-cjf4o?from=list\&selectedDeploymentId=s-20260730150312-cjf4o-mliar\&tab=deployment-info
仓库概览
MiSearchAgent/docs/misearchagent_overview.md
评测结果汇总
MiSearchAgent/docs/evaluation.md
1.3 现状关键数字（历史快照）
- 线上服务：s-20260730150312-cjf4o（内部称 jf4o），模型 vllm/Qwen3.8-27B-FP8；评测本机另跑 vllm/Qwen3.8-27B（8766 端口）。
- 检索质量基线（n100_334 评测集，2026-10 各臂，均 vllm/Qwen3.8-27B-FP8 多轮）：M26 on_pre+on_wm 0.860 / off 0.800 / 线上臂 0.900；xiaoai-mi 接口（xk）qr 0.860 / er 0.782，MSA b0 臂 0.806 / 0.756。
- 产品高频评测（hq129，2026-10-26 定稿，323 GT 点）：query_recall 0.752 / evidence_recall 0.710 / accuracy 0.527。
1.4 评测实验怎么组织（脑图）
实验 = 评测集（n100_334 / hq129）× 臂（模型 + EM/pre_search 开关 + 预算）。臂命名规范：off_pre+off_wm 这类形式；对比必跑 rag-eval compare 且 baseline 在前；最优加粗。消融只改单一变量，预算不对称的对比作废。


---

2. 代码库与分支

2.1 仓库地图

仓库
地址
本地路径
角色
MiSearchAgent
https://git.n.xiaomi.com/xiongzhuang3/MiSearchAgent.git
/mnt/xiongzhuang3/code/AgentRL/MiSearchAgent
业务 agent（推理协议、EM、训练 runner 适配器、评测挂链）
SearchAgentRL
https://git.n.xiaomi.com/xiongzhuang3/SearchAgentRL.git
/mnt/xiongzhuang3/code/AgentRL/SearchAgentRL
训练框架（verl 派生的 GRPO），含 CML job 配置与流程规范
rag-eval
git@git.n.xiaomi.com:wangfeng35/rag-eval.git
/mnt/xiongzhuang3/code/AgentRL/rag-eval
RAG 多引擎评测系统（检索召回 + 回复质量 + 对比）
corpus（数据，非仓库）
—
/mnt/xiongzhuang3/code/AgentRL/corpus
训练/评测数据

两仓关系见 AgentRL/AGENTS.md：SearchAgentRL 是通用训练框架（search-r1 与 msa 是平行任务族），MiSearchAgent 是被训练的目标 agent；训练逻辑不改推理默认行为。

2.2 分支地图

MiSearchAgent

分支
用途
main
出货主干
dev/daily
日常开发主线（EM 机制、协议升级从这里合入）
msa-em-rl
当前训练工作分支（RL runner：capture_turn_rows、pre_search、EM 初始化、end$$answer=$$ 提取；HEAD ed95a57）
msa-rl
早期 trainer 参考（无 EM 能力，不要整分支移植）

SearchAgentRL

分支
用途
main
框架主干
msa-rl
MSA 训练老基线（CML 镜像可解析的老 commit ec6af74c 在这里）
msa-em-rl
当前训练工作分支（动态逐轮训练行等，已 push：94fa9b1、b72bfb2、60998e0、bb83148）
search-r1-gc-grpo
Search-R1 过程奖励实验（gc-GRPO），与 MSA 线并行

2.3 训练方案文档与开发状态

文档
位置
SearchAgentRL 代码拆解教程（新手首选，逐层讲 GRPO 训练）
SearchAgentRL/workspaces/tutorial.md
Search-R1→SearchAgentRL 知识迁移
SearchAgentRL/workspaces/blog.md
MSA Search-R1 训练计划与进度
SearchAgentRL/workspaces/plan/misearchagent_search_r1_plan_and_progress.md
EM 相关方案
MiSearchAgent/docs/plan/（wm 渐进策展、harness 改造等）
当前 EM+训练实施计划（本机）
/root/.claude/plans/dapper-sleeping-llama.md

开发状态（2026-11-02）：

- msa-em-rl 已完成：动态逐轮训练行（每轮冻结实际 context/action tokens、rollout logprob、action mask、turn index、trajectory/session 标识；训练时不重渲染 EM）、GRPO 按完整 trajectory 计 reward 与 advantage 再广播到 turn rows、rollout 完整性屏障（不完整组 fail-closed 排除）、trajectory-mean-token-mean loss 聚合、rag-eval adapter。本地测试全绿（focused 45 项 + 全量回归 154 项，9 项失败已证明 pre-existing）。
  
- CML pilot 调试中（第 6 次提交 t-20261102193739-os2eu 运行中；失败史与修复逐次记录在 SearchAgentRL/workspaces/exp/test/pilot_msa_em_pure_grpo_0805_100steps.md：前三次死于镜像 numpy/scipy 导入链与环境变量注入、第 4 次 num_cpus=32 配额不足静默挂起、第 5 次 AgentLoopManagerTQ 读 ActorHandle 属性崩溃，均已修）。
  

---

3. 训练数据与评测集

3.1 现役 RL 训练集（0805，最新）

目录：/mnt/xiongzhuang3/code/AgentRL/corpus/msa-train-datasets/msa-train-0805/

数据集
路径
规模
用途
train
0805_msa_rl_train_6654.parquet
6654
GRPO 训练
val
0805_msa_rl_val_200.parquet
200
训练中验证
test
../rag_eval_test_200.parquet
200
训练中 test

同目录有对应 jsonl 版本。数据侧未来迭代的原料：拒识采样数据（/mnt/xiongzhuang3/code/AgentRL/artifacts/baseline_real_qwen3_4b_full/，169,615 条，准入唯一特征 value_score）与 DSW 训练集（含 hotpotqa 须剔除），详见 §7 节奏 3。

3.2 评测集

评测集
定位
位置
n100_334（唯一日常评测集，2026-10-16 拍板）
检索质量，100 分母，失败/缺行记 0
rag-eval/data/input/common_car_retrieval_509_1012_n100_334.jsonl
hq129（2026-10-26 定稿）
全产品线高频 query，323 GT 点（只留客观事实，语料冲突以语料为准）
rag-eval/data/output/1026_hq129_gtbuild/hq129_merged.jsonl


---

4. 训练：SearchAgentRL + CML

4.1 训练方案要点（msa-em-rl 分支）

1. 纯 RL（GRPO）：无 SFT 预热，从 Qwen3-4B-Instruct-2507 直接训；0805 业务 reward。
  
2. reward 配置：0.9 检索 + 0 证据 + 0.1 格式，叠加 precision weight 0.1 与 gate（阈值 10 / slope 30）；实现 workspaces/mi_search_agent_rl/reward/compute_score.py。
  
3. 动态逐轮训练行：每条 trajectory 按轮拆行，每行冻结当轮实际使用的 context/action tokens 与 mask；GRPO 组统计以完整 trajectory 为单位，reward 只计一次，advantage 广播到该轨迹各 action row；loss_agg_mode=trajectory-mean-token-mean（turn 内 token mean → trajectory 内 turn mean → 轨迹间 mean）。静态 append-only 路径默认不变（框架兼容原则）。
  
4. 训推一致：训练用出货推理同一套 EM 参数（em_pool_doc_chars=1000、pre_search_pool_budget_chars=7000）；训练 turn cap=12，出货 cap=10（终验以 10 为主，报告中单列差异）。
  
5. 完整性屏障：prompt marker（expected_rollouts/uid）→ 动态行 tags（uid/session_id/trajectory_id）→ finished/failure marker → ReplayBuffer 按组核对会话覆盖，不完整组排除并 kv_clear。
  
4.2 训练配置速览（当前 pilot）

项
值
基座模型
Qwen3-4B-Instruct-2507（/mnt/xiongzhuang3/cloudml/models/Qwen3-4B-Instruct-2507）
算法
GRPO：n=5、lr 1e-6、KL 0.001（low_var）、adv 标准化、mini_batch 32
数据
0805 train 6654 / val 200 / test 200，batch 64
上下文
max_prompt 8192 / max_response 16384，过滤超长
轮次
max_assistant_turns 12（训练）/ 10（出货验收）
步数
100 steps × 2 epochs，save/test freq 25，val_before_train
资源
workspace 10063、queue 2334（记忆对话组-训练队列）、1 节点 8×ng1gm402-80g、GUARANTEED_PUBLIC、priority 5、ray num_cpus 64（tq.init\(\) 10 + verl PG 24 + worker 开销，32 会静默挂起）
镜像
micr.cloud.mioffice.cn/mi-search-agent/mi-search-agent:3050749-agent-rl-cu129-0731（torch 2.10+cu129、vllm 0.17.1、系统 python3 无 conda）
输出
/mnt/xiongzhuang3/cloudml/mi-search-agent-rl/output/{EXP_NAME}/{logs,rollout,val,test,metrics}

Job YAML 在 SearchAgentRL/workspaces/cloudml/（exp_* 与 cml_* 前缀是历史实验，当前 pilot 是 pilot_msa_em_pure_grpo_0805_100steps_DRAFT.yaml）。

4.3 提交与运行

# 1) 本地预检（数据/模型路径、双仓 pin、EM/reward 配置字符串）
cd /mnt/xiongzhuang3/code/AgentRL/SearchAgentRL
SEARCHAGENTRL_COMMIT=$(git rev-parse HEAD) \
MISEARCHAGENT_COMMIT=$(git -C ../MiSearchAgent rev-parse HEAD) \
  bash workspaces/cloudml/preflight_msa_em_pilot.sh

# 2) 提交（写操作，确认资源参数后执行；--env 注入的双仓 SHA 必须与 YAML envConfigs 一致）
SEARCHAGENTRL_COMMIT=... MISEARCHAGENT_COMMIT=... \
  /root/.cloudml-cli/bin/cml custom_train submit \
  --filename workspaces/cloudml/pilot_msa_em_pure_grpo_0805_100steps_DRAFT.yaml \
  --env "SEARCHAGENTRL_COMMIT=..." --env "MISEARCHAGENT_COMMIT=..."

# 3) 跟踪（只读）
/root/.cloudml-cli/bin/cml custom_train describe <JOB_ID>          # 状态 + pod 名
/root/.cloudml-cli/bin/cml custom_train logs <JOB_ID> --pod_name <POD> --lines 500

提交与跟踪规范：训练任务从提交、监控、诊断、重启到报告，一律按 SearchAgentRL/workspaces/skills/train-monitor 的标准流程执行——实验命名 {type}_{月日}_{mode}_{框架}_{task}_{model}_{data}_{特殊flag}（YAML/报告/日志/输出目录/W\&B 名完全一致）；每次启动在 workspaces/exp/{YYYY-MM}/（正式 exp）或 workspaces/exp/test/（smoke/gate）建独立 md 报告；失败重提复用原实验名与报告、追加失败原因与修复动作；完成后汇总指标交 train-report 出完整报告。

两个必知坑：

- CML GitLab 镜像陈旧：codeConfig.codeCommit 只能解析老 commit（如 ec6af74c），新 push 的 commit 报「不存在」。绕行：codeConfig 用可解析老基线，imageCommand 里 SSH fetch 真实分支后 checkout --detach <真实 SHA>（pilot YAML 已内置此逻辑）。
  
- 镜像内 numpy/scipy 双 site 不一致：运行时 numpy 2.x + 老 scipy 会让 transformers→sklearn→scipy 导入链崩（np.long）。已在 imageCommand 里 pip install -U 'scipy>=1.13' 修复并加导入 smoke。
  
4.4 训练健康监控

四类指标（缺一不完整）：训练健康（loss/entropy/grad_norm/截断率/advantage NaN）、行为（tool_call_count 及 turn 分布、工具组合 top3、results_num 拆 tool_call_count vs results/query）、质量（val reward 分项、测试集指标）、效率（step 时间、token 成本）。

- 日志：console + TensorBoard + W\&B（WANDB_MODE=offline，api.wandb.ai 不可达，online 会挂死 wandb.init）；训练期统一按 train-monitor 标准流程跟踪（命名/报告/流程规范见 §4.3）。
  
- 关键告警：tool_call_count 连续 3 step 上升 \>10%、too_many_turn_rate \>0.5、entropy \<0.05 或持续升高、reward_identical \>0.8、advantages NaN/grad_norm=0、响应截断率、全零 reward。
  
- 历史教训：gate=10 长训曾在 step180 崩溃（tool_call_count 失控撞 turn cap → 100% 截断 score=0 → advantages NaN → 熵塌陷 0.015 不自愈）。发现异常先看 TB entropy 曲线。
  

---

5. 评测：rag-eval 与 msa-eval

5.1 rag-eval 是什么

/mnt/xiongzhuang3/code/AgentRL/rag-eval（git@git.n.xiaomi.com:wangfeng35/rag-eval.git）：GT 生成 → 多引擎检索 → LLM-as-Judge 召回评估 → 回复质量评估 → 实验对比的完整链路。核心概念：实验（exp）、引擎（engine）、Ground Truth 知识点、召回评估（full/partial/missed）、回复评估（意图/知识/安全/风格 0-3 分）、GSB 对比。

常用命令：

cd /mnt/xiongzhuang3/code/AgentRL/rag-eval
# ① 一键评测（检索 + 召回 + 回复 + 报告落盘）
PYTHONPATH=. python3 -m rag_eval.cli -m retrieve_eval \
  -i data/input/common_car_retrieval_509_1012_n100_334.jsonl \
  -w data/output/<MMDD>_v1012_334/ \
  --engines <引擎名> --engines-config tasks/<配置>.yaml \
  --eval-response --samples 100

# ② 两实验逐 query 对比（baseline 在前，输出目录即拷）
PYTHONPATH=. python3 -m rag_eval.cli -m compare \
  -w data/output/<MMDD>_v1012_334/ \
  --exp-names <baseline>,<trained> --baseline <baseline>

评测结果唯一落盘目录：rag-eval/data/output/{MMDD}_{vXXX_N}/。

5.2 MSA 评测怎么做（msa-eval skill）

评测唯一入口是 msa-eval skill（SearchAgentRL/workspaces/skills/msa-eval/SKILL.md），两种场景：

1. 通用模型对比（主场景）：本地起一个 MSA 服务，多模型后端（mify / hf/\* vLLM 网关 / 不同模型名）跑同一份评测集；换模型只改 engines yaml 的 model/hf_api_base，不动服务。LLM key 在 MiSearchAgent/llm_api_key.env（不入库），judge 模型走 .env 的 VLLM_MODEL。
  
2. RL 训练 ckpt 评测（变种，节奏 2 验收用）：训练 ckpt 是 FSDP 分片 → 合并为 HF → 起 vLLM pool → MSA 指向 pool → baseline vs trained 对比（完整流程见 msa-eval skill 附录「RL 训练 ckpt 评测变种」）。
  
5.3 指标口径

主表指标（评测规范）：query_recall / evidence_recall、recall_docs、LLM 调用数、e2e；回复质量单列 accuracy/satisfaction（judge v2）；EM 机制单列 EM acc（exact match）。

口径注意：

- query 级召回公式较松（complete 点任一 full 即过），区分检索质量看 evidence_recall 或 KP 级一致率，不要只看 query_recall。
  
- judge v2：EM 短路 + sr1qa 中文不对称 prompt；judge 与 agent 共用 CML 后端——测 e2e 耗时要把 judge 排到生成之后，否则数字失真。
  
- 改 GT 后必删 retrieve_eval_{recall,response}_intermediate 缓存，否则判分静默复用旧结果。
  
- 评测集失败/缺行/error 记 0（n100_334 分母 100 恒不变）。
  

---

6. 其他工具

工具
位置
用途
cml CLI
/root/.cloudml-cli/bin/cml
CloudML 提交/状态/日志（命令见 §4.3）
git SSH
—
git.n.xiaomi.com 用 id_ed25519（xiongzhuang3）；验证身份 ssh -T


---

7. 工作计划
1. 完成 MSA 现状评估（基于 Qwen3.8-27B-FP8 接口）
截止 2026 年 10 月，已完成：n100_334 全臂（M26 on/off、线上臂、xk 接口三臂、b0/b1s 时间预算对比）、hq129 终版指标；fast/smart 两路归因已收口（ed95a57）。
[] 用 msa-eval 在 Qwen3.8-27B-FP8 模型（https://cloudml.xiaomi.com/#/workspace/10063/model-service/detail/s-20260730150312-cjf4o?from=list&selectedDeploymentId=s-20260730150312-cjf4o-mliar&tab=deployment-info）上复跑一次 n100_334，产出与 evaluation.md 对齐的基线报告。
2. 基于 SearchAgentRL 跑通训练，完成初步模型评测 🔄 进行中
- 开发已完成（§2.3），本地测试全绿；CML pilot 第 6 次提交 t-20261102193739-os2eu 运行中（失败史见 §2.3）。
- 验收：训练健康四类指标达标 → 100 steps × 2 epochs 完成 → ckpt FSDP→HF 合并 → vLLM pool → msa-eval 对比基座（Qwen3-4B 同基座未训练 vs 训练后）→ n100_334 + hq129 双评测集交付对比报告（rag-eval compare，baseline 在前）。
- 终验用出货 cap=10，训练 cap=12 的差异单列。
3. 训练迭代计划（从哪些方面迭代）
迭代维度
具体方向
现状/依据
数据
拒识采样 value_score 分层筛选（原料在 artifacts/baseline_real_qwen3_4b_full/）、难度重采样、DSW 混训（剔除 hotpotqa）、评测集扩容
全对 32.4% / 全错 40.9% / 中间 26.7%，筛选空间大
reward
权重/精度权/gate 调参；过程奖励 gc-GRPO（另线）
pw 0.1 曾使 results_num 3.7→1.8；gate=10 长训有崩溃史
EM/协议
训练-推理 EM 参数一致性、turn cap 12→10 影响、pre_search 预算、单轮 vs 多轮拆分
emcap=1000 已对齐；61 单轮 vs 39 多轮表现差异大
算法/稳定性
熵塌陷治理、截断控制、KL/entropy coeff、trajectory 聚合变体
熵塌陷历史 0.015 不自愈；截断 100% 直接 score=0
模型
基座升级（4B→8B/27B）、SFT 预热（当前纯 RL）
线上 27B 检索强（xk 0.860），训练 4B 天花板待探
效率
动态行 token 成本、长度分桶、batching
sum_t(context+action tokens) 实测，超预算先调 batching 不砍 EM 预算
迭代纪律：一次实验只改一个变量；对比必跑 rag-eval compare；评测集唯一 n100_334；消融臂命名与呈现按评测规范；每一步结论回写 evaluation.md / 飞书。

---
8. 已知坑速查
坑
症状
处置
CML codeCommit 镜像陈旧
新 commit 报「不存在」
SSH overlay（§4.3）
镜像 numpy/scipy 导入链
np.long AttributeError
pip install -U 'scipy>=1.13'（已内置）
提交忘带 --env
pod 启动守卫直接报 VAR: Set reviewed ...
YAML envConfigs 已带 SHA；submit 仍显式 --env
ray num_cpus 与 TQ 撞配额
colocated 打印后无任何 worker 日志，PG 永久 PENDING 卡 pg.ready()（无超时，静默挂死）
配额账：verl PG 8×\{CPU:3,GPU:1\}=24 + tq.init\(\) 10（controller1+storagePG8+ROFR1）+ AgentLoopWorker 8 + LB 1 ≈ 44，ray_init.num_cpus 必须 ≥64（老代码无 TQ 时 32 够用）；启动期加 ray 资源 smoke 显式暴露
RAG 持久缓存每样本全量 load
val_before_train 起跑后长时间完全静默（worker 无输出，只有 TQ KV_LIST 轮询）
train.yaml rag_cache_persist_enable=true 时，每样本构造 SearchAgent→每个 RAG 工具→RAGCache 全量读 persist 目录（历史 14GB、JuiceFS 无块缓存），8 worker 并发 = TB 级冷读永无尽头。训练 job 必须 \export MI_SEARCH_RL_DISABLE_PERSIST_CACHE=1 MI_SEARCH_RAG_CACHE_PERSIST_ENABLE=0\（对齐 exp_0805，preflight 已加防回归）
评测缓存
改 GT 后指标不变
删 retrieve_eval_*_intermediate
judge 抢后端
e2e 虚高
测耗时先排 judge，共用后端串行
WandB online
wandb.init 挂死
一律 WANDB_MODE=offline
JuiceFS 递归 grep
拖死全机 FUSE
grep 必须 --include/先 find
训练崩溃
step 中段 tool_call_count 失控/熵塌陷/NaN
盯 TB entropy + 截断率，早停
评测集口径
query_recall 掩盖 KP 分歧
用 er/KP 级一致率下结论


---

9. 术语速查

术语
含义
EM / wm
EvidenceManager，证据管理机制（行文与臂名用 em：on_em/off_em；EM acc=exact match）
pre_search / pre
预检索头：先检索一圈喂进 EM 池再开始多轮
curate / read
证据池内文档的策展/精读协议动作
GRPO
组相对策略优化（verl 实现，n 条 rollout 组内算 advantage）
turn rows / 动态行
每条 trajectory 按轮拆分的训练行
n100_334 / hq129
两套评测集（§3.2）
臂（arm）
评测对照里的一组（模型+开关+预算）配置
