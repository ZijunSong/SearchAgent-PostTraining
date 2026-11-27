# r22b 重启手册（A2 s2_only，1n8g 利用率对齐版）

> ⚠️ 2026-11-26 更新：按《GPU 利用率提升实践》对齐后升级为 r22b——在 r22 基础上加
> **vLLM 原生 DP=4**（cuda:0-3 四引擎 util0.85 + 内部 least-loaded 路由），S1→cuda:4、
> trainer 独占 cuda:5。6/8 卡实质工作，估 8 卡平均利用率 ~50-55%，iter 预期 ~2min。

> 状态（2026-11-26）：r22 首跑（igzs3）为让位其他实验被停止，**未开始训练**（iterations 仍 1098，
> 最新 committed checkpoint = pair_001075）。代码改造已全部落地，随时可重提。

## 一键重提

```bash
cd /mnt/songzijun/SearchAgent-PostTraining/experiments/dual_search_joint
cml custom_train submit --filename scripts/cluster/cloudml_job_dual_s2_only_1n8g_20261124_r22.yaml --tag MemQA-General-V5
```

- yaml 已就绪：`scripts/cluster/cloudml_job_dual_s2_only_1n8g_20261124_r22.yaml`
  （1 节点 × 8 卡 gm402，pri5，rdma=false，OUT 复用 r21）
- **无需任何载荷迁移**：OUT=`/mnt/songzijun/outputs/dual_s2_only_2n16g_20261121_r21` 就是 r21 的完整
  OUT（pair_000025-001075 + provenance 全在），entry 脏 OUT 守卫放行（runs 路径 glob），train.py
  自动从 pair_001075 resume（iter1076 起跑，余 1425 iter 到 2500）
- jobName 若想换新（避免与旧 igzs3 记录重名混淆）：把 yaml 里
  `jobName: yewu-exp-dual-s2_only-1n8g-20261124-r22` 改成 `-r22b` 后缀即可，**OUT 别动**

## 起跑后验证清单（前 20 分钟看一眼）

1. 日志出现 `RESUMED at outer_iteration=1076`（master pod stdout）
2. ~~旧清单~~（r22b 布局见下方 5/6 项）
3. iterations.jsonl 新增行含 Stage 0 埋点键：`stage_rollout_s / rollout_retrieval_s / rollout_s1_forward_s`
4. 并发系数 = `(rollout_retrieval_s + rollout_s1_forward_s) / rollout_walltime_s`，
   r21 旧值 ~0.7+，r22 应 <0.15（去阻塞+并发生效的铁证）
5. 实测速率：预期 **~2 min/iter**（DP=4 后 rollout ~4×；r21 是 ~4.6 min）；若仍 >3.5 min 说明 DP 未生效，
   查日志引擎是否起了 4 个 core（`data_parallel_size=4` + 4 个 EngineCore pid）
6. `nvidia-smi` 期望 6 卡有负载：cuda:0-3 各 ~67G（util0.85）、cuda:4 S1 ~5G、cuda:5 trainer 50-65G；
   enableMetrics 已开（util 曲线走平台观测）
7. 文档判据（GPU 利用率实践 §四.3）：不只看 util——记录单位卡时产出
   （完整 episodes/卡时 = 每卡每小时完成的 episode 数），真机数据出来后决定是否加 Stage4 流水线重叠

## 本轮改造内容（2026-11-24 落地，107+110 tests 双环境绿）

| 层 | 文件 | 改动 |
|---|---|---|
| 去阻塞 | env/retrieval_client.py | SAL /search+5×/read 全部 to_thread（专用 128 线程池），5 read 并行；CachedRetriever 加锁+append-only |
| 去阻塞 | rollout/dual_search_loop.py | S1 forward（relevance+sufficiency）to_thread |
| 并发 | training/coordinator.py | 8 group 有序 gather（minibatch 顺序逐位不变）+并发度 64 出 config |
| **DP（r22b）** | policies/s2_vllm_engine.py + real_runtime.py | vLLM 原生 data_parallel_size=4（4 engine core 各占一卡，least-loaded 路由，TP=1 无 all-reduce），出 config |
| 布局 | configs/base.yaml + real_runtime.py + train.py + s2_vllm_engine.py | device 全出 config；1n8g：vLLM 独占 cuda:0 util 0.90 / S1 cuda:1 / trainer 独占 cuda:2 |
| entry | cloudml_entry_dual_train.sh | DONE 门 glob 修复 + runtime override 传递（无 + 前缀） |
| 观测 | coordinator + dual_search_loop | per-stage 计时键（stage_*/rollout_*） |

## 已知坑（重提时别踩）

- **NODE_RANK 不能自定义**（平台保留 env）——yaml 里别加，单节点平台自动注 0
- **config bridge 无 hydra `+` 前缀语义**——entry override 直接写 `runtime.x=y`
- smoke 门读 OUT 已有结果会跳过（省 ~10 分钟启动）
- 假 succeed 铁律：收工三验 = DONE.json status==SUCCEED + iterations.jsonl 2500 行 + pair_002500 存在
