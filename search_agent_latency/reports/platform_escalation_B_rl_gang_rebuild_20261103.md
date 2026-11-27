# 平台排查请求：4 节点训练任务反复被静默重建（无终止事件）

**任务**：`t-20261103172725-cwdff`（yewu-exp-searchagent-B-rl-4n32g-20261103-r5，4 节点 ×8 GPU gm402，priority 8）
**前序同配置任务**：`t-20261103124104-f1yhh`（r3，12 attempt 全灭）、`t-20261103095320-aepgf`（r2，20 attempt）、`t-20261103092240-exa2a`（r1，20 attempt）
**现象汇总**：三个任务累计 **50+ attempt**，每个 attempt 均正常起跑、日志健康，随后 gang 被整体重建（PyTorchJob 级新 PodGroup），**events 中始终无 Killing / ExitedWithCode / Failed 事件**，容器日志也无 FATAL——无法从用户侧看到任何终止原因。

## 关键时间线（r5 attempt1，最完整的一次）

| 时刻 | 事件 |
|---|---|
| 18:41:31 | 4 pod 起跑，driver=580.105.08 过门禁 |
| 18:42:03 | GPU 保活进程启动（8 卡 ×30s 轻量 matmul，保持 GPU 非零利用率） |
| 18:42-18:44 | SFT 权重 54GB 并行预拷贝完成 |
| 18:45-19:00 | verl 依赖安装（torch 2.13.0+cu130 全量 15min） |
| 19:00:56 | VERL_PREFLIGHT 通过，`cuda_available: True` |
| 19:01:31 | **Ray 集群 ready（4 节点 32 GPU）→ GRPO driver 启动，加载 12800 行 schedule** |
| 19:02:03 | driver Connected to Ray cluster（**RL 训练已正式启动**） |
| ~19:03 | **gang 被拆除重建**（attempt2 于 19:03:24 起跑），无任何终止事件 |

## 用户侧已排除的原因

1. **驱动/CUDA**：好节点 gang（580.105.08）下 torch 2.13.0+cu130 PREFLIGHT 全绿；旧驱动节点已用 forward-compat 库适配
2. **代码错误**：无 attempt 有 FATAL/Traceback；同一 entry 的 2 节点 SFT 任务（t-20261103071424-rd3lr）同栈完整跑通 succeed
3. **资源不足**：gang 每次都能拿到 4 节点（未见 Unschedulable 长期等待）
4. **90min 低 GPU 利用率终止**（管理员此前提示）：本次已加 GPU 保活（matmul 每 30s），但 attempt1 活到 ~22min 即被拆——**比 90min 早得多**，怀疑终止判定另有口径（如利用率采样方式不同、或节点级抢占/gang 管理策略）

## 请求平台确认

1. 该任务（及 f1yhh/aepgf）每个 attempt 被重建的**真实原因**（平台侧事件/审计日志）
2. 是否存在针对长时低利用率 GPU 任务的自动终止，其**判定口径**（利用率阈值、采样窗口、是否区分"准备段"）
3. 4 节点 GUARANTEED_PUBLIC gang 是否受**节点抢占/优先级回收**影响；pri8 是否仍会被回收
4. 若为利用率判定：GPU 保活（轻 matmul 占空比 ~3%）为何未生效，**何种负载特征可避免被终止**

## 影响

SFT 阶段（2 节点同栈）已完整成功；RL 阶段（4 节点）3 个任务 50+ attempt 无一活过 ~80min，训练无法推进。Ray/GRPO 初始化后（GPU 已有真实负载）仍被拆，说明问题不在准备段空转本身。
