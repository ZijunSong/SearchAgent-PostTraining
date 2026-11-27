# dual_search_joint

System 1 / System 2 五路训练对比（SearchJev-inspired 受控实验）。按
`instruction_markdown_files/S1_S2_Five_Arm_Joint_Training_Implementation.md`（v1.0）实现。

## 五路

| 编号 | 名称 | 训练中更新的参数 | 最终组合 |
|---|---|---|---|
| A0 | frozen | 无 | S1₀ + S2₀ |
| A1 | s1_only | S1 RL LoRA | S1ᴬ + S2₀ |
| A2 | s2_only | S2 RL LoRA | S1₀ + S2ᴮ |
| A3 | independent_combine | 无（直接引用 A1/A2 检查点） | S1ᴬ + S2ᴮ |
| A4 | joint | 两套 RL LoRA | S1ᴶ + S2ᴶ |

A3 **不训练**：`scripts/combine.py` 只生成组合 manifest（记录 A1/A2 训练时的搭档
hash 必须等于初始模型），然后走与其它四路完全相同的评测入口。

## 目录

- `common/` 配置加载、RNG 派生、hash、结构化日志
- `env/` 检索客户端、控制器、公共状态、提示词、奖励
- `policies/` S1 读出/采样、模型加载器、S2 适配、S1 PolicyWorker
- `rollout/` 事件记录（call-level replay）、双搜索循环、组收集
- `training/` advantage、固定分母 loss、预算账本、原子 pair checkpoint、协调器、verl 桥
- `evaluation/` 评测、配对 bootstrap、交叉搭档、报告
- `data/` 数据准备、split、泄漏审计
- `scripts/` doctor / prepare_init / smoke / train / combine / evaluate_all CLI
- `configs/` base + arm×5 + budget×3 + model×3
- `tests/` 覆盖规格 §17 验收表的 7 个测试文件

## 运行

```bash
# 本机（无 GPU）可跑：纯逻辑单测与 doctor 的非 GPU 项
pytest -q tests
python -m scripts.doctor --config configs/base.yaml

# 集群（有 GPU/verl/vllm/peft）：按 docs/integration_map.md 先做 §10.6 符号定位
python -m scripts.train --dry-run arm=joint experiment.seed=42
python -m scripts.train arm=s1_only experiment.seed=42
...
```

状态与未跑项（GPU/verl/vllm/peft 在本机不可用）见 `reports/` 与
`docs/integration_map.md`——诚实标注 `NOT_RUN`，不伪造结果。
