# search_agent_latency

evidence-grounded Search Agent 的 SFT→GRPO 四组消融工程（A/B/C/D）：固定全局语料 BM25 检索、
`search`/`read` 统一工具协议、verl + FSDP2 + vLLM 四节点 32 卡训练、统一质量奖励与可比性审计。

规格来源：`../instruction_markdown_files/00_工程契约_*.md` ～ `05_统一验收_*.md`。
本 README 只给入口；契约细节见 `docs/IMPLEMENTATION_CONTRACT.md` 与各规格文档。

## 四组定义（训练继承严格独立）

| 实验 | SFT 轨迹 | 在线执行 | 工具正文 |
|---|---|---|---|
| A | 普通串行 | 每回合 1 调用 | standard |
| B | 合法批量化 | 每回合≤2，并发 | standard |
| C | B＋证据充分的前缀结束 | 与 B 相同（无 stop oracle） | standard |
| D | C＋压缩观察及展开恢复 | 与 C 相同 | extractive + expand |

正式谱系：初始 Qwen/Qwen3.8-27B → X-SFT → X-RL（X∈{A,B,C,D} 各自从同一初始 checkpoint 开始）。
四组均 128 个 SFT optimizer updates → 200 个 GRPO iterations；等 query/更新预算（不声称等 FLOPs）。

## 目录

```
configs/            common.yaml + experiments/{A,B,C,D}.yaml + cluster/data/eval
src/search_agent_latency/
  assets/           模型/数据 resolve、下载、离线校验
  data/             hotpot/musique/语料/splits/示范/导出
  protocols/        消息、工具 schema、最终答案、可见性
  retrieval/        bm25s 索引、FastAPI 服务、客户端、standard/extractive renderer
  agent/            episode loop、serial/parallel executor、终止、token wiring
  training/         sft/rl/reward/verl_adapter/checkpoint
  transforms/       parallelize(B)/early_stop(C)/compress(D)
  evaluation/       runner/metrics/statistics/audit
scripts/            bootstrap.sh prepare_all.sh train.sh eval.sh cluster/*
locks/ manifests/ reports/ artifacts/
third_party/verl/   git checkout @ 7e14b6be05ab19b2edc63543d25dde901abcc81e
```

## 快速开始

```bash
bash scripts/bootstrap.sh                                  # verl 环境 + 检索服务环境（/opt 下）
sal cluster configure --auto --profile slurm_4x8
bash scripts/prepare_all.sh --through D --cluster configs/cluster/local.yaml
sal readiness --all --require TRAIN_READY

bash scripts/train.sh --experiment A --stage all --seed 1
bash scripts/eval.sh  --experiment A --stage rl --profile quality
```

`sal` = `python3 -m search_agent_latency.cli`（console_scripts 已注册；开发态用 `PYTHONPATH=src`）。

## 模型

主模型 `Qwen/Qwen3.8-27B`（BF16，`enable_thinking=false`）。本地权重目录
`/mnt/songzijun/models/Qwen3.8-27B`（18 个 safetensors 分片，`Qwen3_5ForConditionalGeneration`，
qwen3_5 混合线性注意力架构）。`sal assets resolve` 用 `HfApi.model_info(...).sha` 固定完整 revision；
下载/校验记录每个分片尺寸与哈希（`locks/assets.json`）。

## 状态

实现进度与真实产物见 `reports/implementation_status.json` 与 `reports/readiness.json`。
状态字段 PASS/FAIL/NOT_RUN；无 GPU/无节点时不标 PASS。
