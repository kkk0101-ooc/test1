# 十一、Benchmark、可观测性与故障排查

[返回学习清单](学习清单.md#inference-list-observability-debugging)

目标：用可重放负载和原始记录验证系统性能，建立“现象 → 假设 → 证据 → 根因 → 修复 → 回归”闭环。

## 小主题导航

- [1. Benchmark 设计](#bench-1-design)
  - [协议与负载](#bench-1-1-protocol)
  - [Open-loop、Closed-loop 与遗漏](#bench-1-2-arrivals)
  - [时间边界、分位数与 Goodput](#bench-1-3-metrics)
  - [原始记录与公平对比](#bench-1-4-records)
- [2. 可观测性](#bench-2-observability)
- [3. 常见故障树](#bench-3-debugging)
- [4. 实践任务](#bench-practice)
- [5. 验收标准](#bench-acceptance)

---

<a id="bench-1-design"></a>

## 1. Benchmark 设计

<a id="bench-1-1-protocol"></a>

### 1.1 先定义问题与协议

测试前固定：

```text
在线/离线场景、目标 SLO 与有效请求定义
模型/Tokenizer/模板/权重摘要
权重和 KV 精度、引擎/驱动/库版本
GPU 数量、拓扑、共享状态与功耗设置
输入/输出 Token 长度、到达过程、并发/速率
采样、EOS/停止规则、缓存策略
Warm-up、测量窗口、排空规则、重复次数
错误/超时/取消/拒绝处理与统计分母
```

请求长度应报告实际 Token 数。固定 `max_new_tokens` 不保证实际输出相同，因为 EOS 和停止条件可能提前结束。

### 1.2 负载分布

可以使用真实脱敏 Trace，或可解释的合成分布。至少覆盖：短交互、长 Prompt、长生成、长度混合与突发。

Prefix 重复率也是实验变量。反复发送完全相同 Prompt 的高缓存命中结果，不能直接代表无重复业务。

<a id="bench-1-2-arrivals"></a>

### 1.3 Closed-loop

固定 $C$ 个客户端，每个请求结束后再发下一个：

$$
Q\approx\frac{C}{W+Z}
$$

$W$ 是平均请求时间，$Z$ 是客户端思考/等待时间。服务变慢时，实际到达率自动下降，适合测固定并发下的性能，却不代表独立外部到达负载。

### 1.4 Open-loop

预先确定到达时间，请求调度不等待上一请求完成。泊松到达的间隔可写为：

$$
\Delta t=-\frac{\ln U}{\lambda},\qquad U\sim Uniform(0,1)
$$

记录计划发送与实际发送时间，检查压测客户端自身是否跟得上。安全并发上限触发时，应记录延迟发送或拒绝，不能悄悄变成另一种负载。

### 1.5 Coordinated Omission

若服务暂停一秒，而客户端恰好在等上一个请求，期间本应到达的请求没有发出，也没有进入延迟统计，会低估外部负载下的排队长尾。

对有预定到达计划的测试，分别记录：

$$
T_{schedule\ delay}=t_{sent}-t_{scheduled}
$$

$$
T_{observed}=t_{done}-t_{sent},\qquad
T_{from\ schedule}=t_{done}-t_{scheduled}
$$

第二种包含客户端发射迟滞，不应伪装成纯服务时间；两者都保留才能区分压测器与服务瓶颈。

<a id="bench-1-3-metrics"></a>

### 1.6 同时钟域的时间戳

客户端使用单调时钟定义：

```text
t0：实际发送请求前
t1：收到首个有效输出 Token/内容 Chunk
ti：收到第 i 个可观测输出
tN：收到最后内容
tdone：协议完整结束
```

$$
TTFT=t_1-t_0,\qquad
ITL_i=t_i-t_{i-1}
$$

逐 Token 时间确实可观测且 $N_{out}\geq2$ 时：

$$
TPOT=\frac{t_N-t_1}{N_{out}-1},\qquad
T_{content}=TTFT+(N_{out}-1)TPOT
$$

只有一个输出 Token 时 TPOT 记为 `N/A`。一个 SSE Chunk 含多个 Token 时，客户端测得的是 Chunk 间隔，不能伪造 Token 级 ITL；文本增量重新 Tokenize 也未必能恢复模型的原始 Token 边界。

服务端另外记录收到请求、入队、开始执行、Prefill 完成等时间；不要直接相减客户端与服务端时钟。跨机器阶段分析需 Trace 关联和明确的时钟同步误差。

### 1.7 吞吐、Goodput 与统计窗口

在一致窗口 $\Delta t$ 内：

$$
Q_{req}=\frac{N_{completed}}{\Delta t},\qquad
Q_{out}=\frac{\sum_r N_{out,r}}{\Delta t}
$$

$$
Goodput=\frac{N_{successful\ and\ SLO\ qualified}}{\Delta t}
$$

窗口有两种常见组织：

- 固定请求集：从测量开始发出到全部请求终止，包含最终排空时间。
- 稳态时间窗：按窗口内完成请求或输出事件统计，并明确跨窗口请求如何纳入延迟。

不能分子统计排空完成的所有 Token，分母却只算发请求时间。另报 Offered、Admitted、Completed、Failed、Rejected 和 Timed-out，避免只统计成功请求掩盖故障。

### 1.8 P50/P95/P99 与波动

延迟分位数来自逐请求样本；不要平均多个实例的 P99 来充当全服务 P99。需要合并原始样本，或按兼容直方图合并后估计。

区分：

- 请求级 TPOT 分位数：每请求先算平均 TPOT。
- Token 级 ITL 分位数：对所有间隔统计，长输出请求权重更大。

记录样本数、运行次数与统计方式。小样本 P99 不稳定；相关请求序列的置信区间应考虑批次/时间相关性，可按独立运行或时间块重采样，而非盲目把所有 Token 当独立样本。

超时请求不是已观测到完整延迟的成功样本；单独报告超时率和截止时间，不把超时长度随意填成真实完成延迟。

<a id="bench-1-4-records"></a>

### 1.9 原始逐请求记录

建议字段：

```text
run_id、request_id、trace_id、模型/实例版本
计划发送偏移、实际发送偏移
首内容、末内容、完整结束偏移
输入/输出 Token 数、Token/Chunk 观测口径
成功/拒绝/超时/取消/失败状态、错误阶段
缓存命中 Token、路由实例、采样配置标识
服务端队列与执行阶段时长（若可观测）
```

原始 Prompt/响应按权限和脱敏策略保存，不应默认写入全部监控记录。指标系统避免用 Request ID 做高基数标签；Request ID 放在日志与 Trace 中关联。

### 1.10 公平对比与质量

相同资源预算、请求 Trace、采样规则和 SLO 下比较方案；每次改变一个主要变量。不同缓存冷热状态应单独报告，编译/加载耗时与稳态分开。

性能改善后还需对照任务分数、输出长度和停止原因。错误地提前结束输出可能提高 Tokens/s 或降低延迟，但不是等价加速。

---

<a id="bench-2-observability"></a>

## 2. 可观测性

### 2.1 请求级 Trace

```text
入口/鉴权 → Tokenization → 准入/排队
→ Prefill chunks → Decode steps
→ Detokenization → 网络发送 → 清理
```

重叠阶段不能直接全部相加。Trace 应识别关键路径，并保留版本、实例、Rank/并行组和请求关联。

### 2.2 四类指标

| 层次 | 最小指标 |
|---|---|
| 服务 | 到达/接受/完成率、Waiting/Running、排队时间、TTFT/ITL/E2E、错误率 |
| GPU | 利用率、显存、功耗、温度、设备错误；必要时 SM/Tensor/HBM 细项 |
| Cache | Total/Free/Active/Cached Blocks、命中 Token、分配失败、抢占/换出 |
| 系统与通信 | CPU、内存、I/O、NIC 带宽、Collective 时间、慢 Rank |

GPU 利用率是活动信号，不是有效工作证明；KV Pool 预分配后的高显存也不一定是泄漏。

### 2.3 Logs、Metrics 与 Trace

- Metrics：低开销连续观察趋势与告警。
- Logs：记录离散状态、失败原因和上下文。
- Trace/Profile：还原请求和设备工作时序，定位关键路径。

统一 Run/Request/Model/Instance 标识，限制逐 Token 日志和重度 Profiler 采集范围。诊断工具本身会改变时延，正式性能应另测无重度采集的运行。

### 2.4 告警

按 SLO 违约、错误率、OOM、GPU 异常、队列增长和 KV 压力设计告警。使用持续窗口与流量门槛，避免单次短峰触发抖动。

队列持续增长但吞吐不再增长通常比单次 GPU 利用率下降更接近容量问题。

---

<a id="bench-3-debugging"></a>

## 3. 常见故障树

### 3.1 延迟升高

```text
先确认工作负载/版本/统计口径是否变化
├── 排队增加：到达率、准入、可用副本
├── CPU 增加：模板、Tokenization、序列化、锁
├── Prefill 增加：Prompt 变长、缓存未命中、Chunk 策略
├── Decode 增加：Batch/上下文变化、KV 访问、抢占
├── GPU 空洞：发射、同步、输入准备
├── 通信增加：拓扑、消息大小、慢 Rank
└── 返回增加：代理缓冲、客户端背压、网络/I/O
```

先分解“客户端慢”和“模型执行慢”，再做局部优化。

### 3.2 OOM

按发生时机定位：

| 时机 | 可能主项 |
|---|---|
| 模型加载 | 权重、量化转换临时副本、Context |
| Warm-up/捕图 | Workspace、图内存池、多形状常驻 |
| 长 Prompt | 激活、Logits、Attention 中间值 |
| 高并发 Decode | KV 增长、候选数量、回收缺失 |
| 多卡通信/训练 | Gather 峰值、通信缓冲、梯度/优化器 |

对照 `allocated`、`reserved`、进程显存和引擎 Block 指标，避免重复记账。释放缓存分配器的空闲池不能释放仍被引用的 KV 或 Tensor，不应把清缓存当作泄漏修复。

### 3.3 Busy 与 Idle

| 现象 | 进一步证据 |
|---|---|
| GPU Idle、CPU Busy | Tokenization/调度热点、发射线程与锁 |
| GPU Busy、吞吐低 | HBM、低效 Kernel、无效重算、通信等待 |
| 显存高、GPU Idle | 预分配池、等待输入、暂停状态，不直接等于算力不足 |
| 网络 Busy、GPU 等待 | TP/EP/CP 通信、KV 传输或权重加载 |
| I/O Busy | 模型/数据/Checkpoint/日志路径竞争 |

### 3.4 NCCL Timeout 与 Straggler

先收集每 Rank 的最后完成步骤，检查某 Rank 是否先 OOM、数据阻塞或退出，再核对 Collective 类型、顺序和形状。通信组中最后到达者可以让所有其他 Rank 显示长通信时间。

增加 Timeout 不是控制流错误的修复。故障定位细节见[第八章](八、分布式系统与集合通信基础.md#dist-4-nccl)。

### 3.5 吞吐下降但 GPU 利用率高

依次检查请求长度、有效输出、Prefix 命中、重算/抢占、低精度回退、Kernel 形状、通信、热降频和共享干扰。

用“完成的有效 Token/资源时间”判断效率，不用 Busy 时间替代。

### 3.6 Kernel/量化后的质量回退

```text
固定完全相同的输入 Token 和模型状态
→ 检查 dtype、Mask、位置、Scale、布局
→ 找首个明显偏离的层/算子
→ 比较 Logits 与采样状态
→ 复测目标任务
```

区分数值微差导致的采样分叉和真正的语义/数值错误。不要为了保住性能结论而放宽未预先约定的质量门槛。

---

<a id="bench-practice"></a>

## 4. 实践任务

### 4.1 可复现 Benchmark

编写能重放 Trace、记录逐请求结果的客户端，支持独立的固定并发与计划到达模式。给每轮测试设置请求数、持续时间、并发和 Token 上限，避免无界压力。

输出曲线：

- TTFT—并发/到达率。
- TPOT/ITL—并发/到达率。
- 吞吐/Goodput—并发/到达率。
- 峰值显存与 KV—上下文/活跃序列数。

### 4.2 四类故障演练

仅在拥有权限的隔离实例中进行，不修改共享网络或影响其他 GPU 作业。

| 场景 | 有界模拟方式 | 应得到的证据 |
|---|---|---|
| 过载 | 有上限的阶梯到达率 | 队列、拒绝、TTFT 与恢复 |
| OOM/容量不足 | 降低测试实例内存预算或使用 Mock 分配失败 | 失败阶段、显存账本、回收 |
| 慢 Rank | 在自有训练/通信代码中加入有限延迟 | 各 Rank 到达时序和等待 |
| 网络抖动 | 应用级测试代理模拟有限延迟 | 模型侧正常、客户端尾延迟变化 |

每份记录包含：现象、配置、假设、证据、根因、修复与相同负载回归。未执行的演练标为未执行，不编造故障日志。

---

<a id="bench-acceptance"></a>

## 5. 验收标准

- [ ] 能解释压测到达过程与 Coordinated Omission。
- [ ] 时间戳同域、窗口一致、Token/Chunk 口径清晰。
- [ ] 报告分位数、样本量、波动、错误率与 Goodput。
- [ ] 能从原始记录重算汇总指标，而不依赖截图。
- [ ] 至少定位一种计算、访存、通信或调度瓶颈，并完成回归。
- [ ] 性能结论同时检查任务质量、稳定性与资源成本。

[返回学习清单](学习清单.md#inference-list-observability-debugging)
