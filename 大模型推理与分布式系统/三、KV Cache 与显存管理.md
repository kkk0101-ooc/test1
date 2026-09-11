# 三、KV Cache 与显存管理

[返回学习清单](学习清单.md#inference-list-kv-cache)

本章从推理系统视角回答五个问题：

1. 一条序列的 KV Cache 到底占多少显存？
2. 为什么模型权重能放进 GPU，服务在高并发或长上下文下仍会 OOM？
3. PagedAttention 如何管理不等长、持续增长的缓存？
4. Prefix Cache、抢占和分层缓存如何影响延迟与吞吐？
5. KV Cache 量化节省了多少容量，又引入了哪些性能和质量代价？

模型层面的 Prefill、Decode、K/V 来源和 MHA/GQA/MQA 原理，见[《八、KV Cache 与长上下文基础原理》](../深度学习与Transformer及LLM原理/八、KV%20Cache%20与长上下文基础原理.md)。本章重点讨论容量、分配、复用、淘汰、量化和观测，不重复展开 Transformer 基本原理。

统一记号：

| 记号 | 含义 |
|---|---|
| $L$ | Transformer 层数 |
| $B$ | 同时驻留的逻辑序列数，不一定等于外部请求数 |
| $S$ | 每条序列已缓存的 Token 数；不等长时写作 $S_i$ |
| $N_h$ | Query Head 数 |
| $N_{kv}$ | Key/Value Head 数 |
| $D_h$ | 每个 Attention Head 的维度 |
| $b$ | 每个 KV 元素的字节数 |
| $P$ | 每个 KV Block 可容纳的 Token 数 |
| $C_{token}$ | 每个缓存 Token 在整个模型上占用的 KV 载荷字节数 |
| $M_{other}$ | 权重之外、KV 之外的 Context、Workspace、Graph Pool 等显存 |

除非特别说明，本章公式计算的是**逻辑 KV 数据载荷**。实际引擎还可能有 Block 对齐、Scale、Block Table、内存池预留、Tensor Padding、CUDA Graph Pool 和分布式通信缓冲，因此进程显存不会与理论值完全相等。

## 知识点导航

- [1. KV Cache 计算](#kv-sys-1-calculation)
- [2. 分页与缓存生命周期](#kv-sys-2-paging-lifecycle)
- [3. KV Cache 量化](#kv-sys-3-quantization)
- [4. 实践任务](#kv-sys-4-practice)
- [5. 验收标准](#kv-sys-5-acceptance)

---

<a id="kv-sys-1-calculation"></a>

## 1. KV Cache 计算

### 1.1 缓存内容与语义形状

第 $l$ 层对当前隐藏状态计算 Query、Key 和 Value：

$$
Q^{(l)}=X^{(l)}W_Q^{(l)},\qquad
K^{(l)}=X^{(l)}W_K^{(l)},\qquad
V^{(l)}=X^{(l)}W_V^{(l)}
$$

自回归 Decode 时，历史 Query 不会再被后续 Token 使用；历史 Key 和 Value 会被新 Query 反复读取。因此每一层都缓存历史 K/V，典型**语义形状**为：

$$
K_{cache}^{(l)},V_{cache}^{(l)}
\in\mathbb R^{B\times N_{kv}\times S\times D_h}
$$

这里强调“语义形状”，因为真实实现可能采用：

```text
[num_blocks, block_size, num_kv_heads, head_dim]
[num_blocks, num_kv_heads, block_size, head_dim]
按 Vector Width 再切一维的布局
K 与 V 分开存储，或在某些维度上打包存储
```

布局变化是为了连续访问、向量化和 Kernel 效率，不改变每个 Token、每层都需要一份 K 和一份 V 的事实。

Query 使用 $N_h$ 个 Head，但缓存只保存 $N_{kv}$ 个 KV Head：

- MHA：$N_{kv}=N_h$。
- GQA：$1<N_{kv}<N_h$，一组 Query Head 共享一组 K/V。
- MQA：$N_{kv}=1$，所有 Query Head 共享一组 K/V。

不要把 Query 的形状 $[B,N_h,1,D_h]$ 直接代入 KV 公式，也不要把 Hidden Size $d=N_hD_h$ 与 KV Width $N_{kv}D_h$ 混为一谈。

### 1.2 总显存公式的逐项推导

单层、单条序列、单个 Token 的 K 元素数为：

$$
N_{kv}D_h
$$

K 和 V 各一份，所以整个模型中每缓存一个 Token 的字节数为：

$$
C_{token}=2LN_{kv}D_hb
$$

若 $B$ 条序列长度均为 $S$：

$$
\boxed{M_{KV}=2LBSN_{kv}D_hb}
$$

若序列长度不同，应按实际驻留 Token 数求和：

$$
\boxed{M_{KV}=C_{token}\sum_{i=1}^{B}S_i}
$$

这比用 $B\cdot S_{max}$ 更接近逻辑有效载荷。连续张量加 Padding 的实现可能接近 $B\cdot S_{max}$；分页实现则通常按 Block 向上取整。

常见元素字节数的理想值：

| KV 格式 | $b$ | 只按数据载荷计算的容量比例 |
|---|---:|---:|
| FP32 | 4 Bytes | 2 倍于 FP16/BF16 |
| FP16/BF16 | 2 Bytes | 基准 |
| FP8/INT8 | 1 Byte | 约为 FP16/BF16 的 $1/2$ |
| INT4 | 0.5 Byte | 理想情况下约为 $1/4$ |

低比特格式的真实占用还要加 Scale、Zero Point、对齐与 Packing，不能只把位宽代入后就当成实测值。

### 1.3 一个可以复算的示例

假设模型与负载为：

```text
L       = 32
B       = 16
S       = 4096
N_h     = 32
N_kv    = 8
D_h     = 128
KV dtype = BF16，b = 2 Bytes
```

每个 Token 的 KV 载荷：

$$
\begin{aligned}
C_{token}
&=2\times32\times8\times128\times2\\
&=131072\ \text{Bytes}\\
&=128\ \text{KiB}
\end{aligned}
$$

每条 4096 Token 序列：

$$
128\ \text{KiB}\times4096=512\ \text{MiB}
$$

16 条序列：

$$
512\ \text{MiB}\times16=8192\ \text{MiB}=8\ \text{GiB}
$$

因此理论 KV 载荷是 8 GiB。它不是该进程的总显存，也不表示 8 GiB 空闲显存就一定能稳定运行；引擎仍需为权重、临时 Workspace、CUDA Graph 和安全余量留空间。

### 1.4 MHA、GQA 与 MQA 的缓存比例

当 $L,B,S,D_h,b$ 相同：

$$
\frac{M_{\text{GQA/MQA}}}{M_{\text{MHA}}}
=\frac{N_{kv}}{N_h}
$$

在上例中 $N_h=32$：

| 结构 | $N_{kv}$ | 16 条、4096 Token 的理论 KV | 相对 MHA |
|---|---:|---:|---:|
| MHA | 32 | 32 GiB | $1$ |
| GQA | 8 | 8 GiB | $1/4$ |
| MQA | 1 | 1 GiB | $1/32$ |

这个比例只描述 KV Cache。GQA/MQA 还会改变 K/V 投影参数量、Attention Kernel 形状和可能的模型质量，不代表整个模型显存或端到端延迟也按相同比例变化。

### 1.5 从空闲显存估算 Token 容量

先建立显存账本：

$$
\begin{aligned}
M_{device}\approx{}&M_{weight}+M_{KV,pool}+M_{workspace}+M_{graph}\\
&+M_{context/comm}+M_{fragment}+M_{reserve}
\end{aligned}
$$

允许给 KV Pool 的预算近似为：

$$
M_{KV,budget}=M_{device}-M_{weight}-M_{other}-M_{reserve}
$$

若暂不考虑分页对齐和元数据，最多驻留的总 Token 数为：

$$
T_{capacity}\approx
\left\lfloor\frac{M_{KV,budget}}{C_{token}}\right\rfloor
$$

如果每条序列平均已缓存 $\bar S$ 个 Token，粗略并发上界为：

$$
B_{capacity}\approx
\left\lfloor\frac{T_{capacity}}{\bar S}\right\rfloor
$$

这只是容量上界，不是可承诺并发。请求在运行中还会继续生成，准入时必须为未来增长、峰值 Workspace 和调度波动留余量。按当前长度装满 KV Pool，下一轮 Decode 就可能因无可用 Block 而抢占或 OOM。

### 1.6 分布式并行下应算“每卡”还是“全局”

前面的公式默认整个模型的 KV 全部在一个设备上。分布式执行时必须按实际切分方式算每个 Rank：

- Tensor Parallel 若把 KV Head 均匀切分，单卡 KV 约为全局的 $1/TP$。
- 当 $N_{kv}<TP$、Head 数不能整除，或实现复制 KV Head 时，不能直接除以 $TP$。
- Pipeline Parallel 中，每个 Stage 只保存本 Stage 所含层的 KV，应把 $L$ 换成本地层数。
- Context/Sequence Parallel 是否切 KV、沿哪个维度切，取决于具体框架与 Kernel。
- Data Parallel 或多副本服务通常每个副本都有自己的权重和 KV，不能把副本数当成分摊因子。

因此应分别报告：

```text
单 Rank 的 KV 载荷与显存上限
全部 Rank 的 KV 载荷总和
是否存在 KV Head 复制、Padding 或负载不均衡
```

### 1.7 Beam Search、多候选与共享前缀

普通采样的一条请求通常对应一条活跃序列；Beam Search 或 `best_of > 1` 会让一个外部请求对应多条逻辑序列。若候选数为 $K$，完全独立复制时的最坏情况接近：

$$
M_{KV,candidates}\approx K\cdot M_{KV,single}
$$

高效实现可以让候选共享不可变前缀，并只为分叉后的后缀分配新块：

$$
M_{KV}\approx M_{prefix}+\sum_{k=1}^{K}M_{suffix,k}
$$

其关键机制是引用计数和 Copy-on-Write：

```text
公共 Prompt Blocks：多个候选只读共享
              ↓ 分叉
候选 A：追加自己的后缀 Blocks
候选 B：追加自己的后缀 Blocks
```

如果共享块的最后一块尚未填满，继续写入前必须确认它是当前序列独占的；否则需要复制后再写，避免一个候选修改另一个候选看到的缓存。

所以评估 Beam Search 时不能只看外部请求数，要记录：

- 实际活跃逻辑序列数。
- 共享前缀 Token/Block 数。
- 分叉后各候选的驻留长度。
- 被淘汰候选何时真正释放引用。

### 1.8 滑动窗口、局部注意力与上下文截断

若每层只允许关注最近 $W$ 个 Token，稳定阶段的理论缓存长度可由不断增长的 $S$ 限制为：

$$
S_{eff}=\min(S,W)
$$

于是：

$$
M_{KV,window}\approx2LBN_{kv}D_hb\min(S,W)
$$

但真实模型可能有：

- 一部分层使用滑动窗口，另一部分层使用全局注意力。
- Sink Token、Global Token 或特殊位置始终保留。
- RoPE/位置编码要求缓存逻辑位置持续递增，不能因物理槽位循环覆盖而重置。
- Kernel 为对齐保留额外块。

因此“窗口是 4096”不一定意味着全模型只缓存 4096 个位置。混合层模型应逐层计算：

$$
M_{KV}=\sum_{l=1}^{L}
2BN_{kv}^{(l)}D_h^{(l)}b^{(l)}S_{eff}^{(l)}
$$

上下文截断与滑动窗口也不完全相同：

- 上下文截断通常在输入侧丢掉旧 Token，模型根本看不到被截断内容。
- 滑动窗口是模型 Attention 规则或运行时策略，只允许新 Token 读取限定范围。
- 清除物理 KV 只有在后续计算确定不会再访问这些位置时才安全。

---

<a id="kv-sys-2-paging-lifecycle"></a>

## 2. 分页与缓存生命周期

### 2.1 连续分配为什么浪费显存

最直接的实现是为每条序列准备一段连续 KV 空间。但生成长度事先未知，会遇到两种选择：

```text
按 max_length 预留：地址稳定，但请求提前结束时大量槽位从未使用
按实际长度扩容：节省预留，但需要搬迁、重新分配或寻找更大的连续区间
```

两类碎片要分开：

- 内部碎片：分配单元内部没有被有效数据使用的空间。例如预留 8192 Token，最终只用了 600 Token。
- 外部碎片：总空闲量足够，但散落成多个小洞，无法满足一个大的连续分配。

连续 Batch Tensor 还可能为不同长度序列 Padding：

$$
T_{allocated}=B\cdot S_{max},\qquad
T_{useful}=\sum_{i=1}^{B}S_i
$$

其 Token 槽位利用率为：

$$
U_{token}=\frac{\sum_iS_i}{B\cdot S_{max}}
$$

请求长度差异越大，Padding 浪费通常越严重。

### 2.2 PagedAttention 的核心抽象

分页思路把逻辑连续的 Token 序列拆为固定容量的逻辑块，再把逻辑块映射到任意空闲物理块：

```text
逻辑 Token：  0 ... 15 | 16 ... 31 | 32 ... 39
逻辑 Block：     L0    |     L1     |    L2
                  │           │           │
Block Table：     7           2          11
                  │           │           │
物理 Pool：     Block 7     Block 2    Block 11
```

Attention Kernel 根据 Block Table 找到历史 K/V。逻辑位置仍按 $0,1,2,\ldots$ 排列，物理地址无需连续。

若 Block Size 为 $P$，长度 $S_i$ 的序列需要：

$$
n_i=\left\lceil\frac{S_i}{P}\right\rceil\ \text{Blocks}
$$

分配的 Token 槽位为：

$$
T_{allocated}=P\sum_i\left\lceil\frac{S_i}{P}\right\rceil
$$

尾块内部碎片为：

$$
T_{waste}=T_{allocated}-\sum_iS_i
$$

每条序列的尾块最多浪费 $P-1$ 个槽位；若结束位置对 Block 均匀分布，平均约浪费 $(P-1)/2$ 个槽位。这个均匀假设只用于直觉，真实值必须由工作负载统计。

PagedAttention 的主要作用是：

- 避免为未知最大长度一次性预留连续空间。
- 把外部碎片问题转化为固定大小 Block 的空闲池管理。
- 让不同序列或候选通过 Block Table 共享只读前缀。
- 让请求逐块增长、逐块回收，并支持连续批处理。

它**不改变 Attention 的数学结果**。同一个 Query 仍读取相同逻辑位置的 K/V；改变的是 K/V 的物理布局和访问 Kernel。它也不会消除 KV 本身的线性容量需求或长上下文 Attention 的读取成本。

### 2.3 Block Size 的权衡

Block Size $P$ 不是越小越好：

| 较小 Block | 较大 Block |
|---|---|
| 尾块浪费通常更小 | Block Table 更短，元数据更少 |
| 分配和回收粒度更细 | 地址计算与间接访问可能更简单 |
| Block 数、引用计数与调度操作更多 | Kernel 更容易形成较大的连续 Tile |
| Block Table 读取与寻址开销可能更大 | 短请求的尾块浪费更明显 |

选择应同时看：

```text
请求长度与结束位置分布
Prefix Cache 的匹配粒度
Block Table/分配器 CPU 成本
Attention Kernel 的吞吐与带宽
KV Pool 有效利用率
```

只报告“碎片下降”不足以证明端到端收益；如果小 Block 让 Kernel 和调度明显变慢，Goodput 仍可能下降。

### 2.4 一条请求的缓存生命周期

典型状态变化：

```text
到达与 Tokenization
  ↓ 估算最坏增长、检查准入
查找 Prefix Cache
  ↓ 命中块增加引用；未命中部分申请空闲块
Prefill 写入 K/V
  ↓
Decode：每产生新输入位置，追加 K/V
  ↓ 当前尾块满时申请新块
完成 / 取消 / 超时
  ↓ 活跃引用减一
可复用前缀继续驻留，或块回到 Free Pool
```

关键动作如下。

#### 创建与准入

调度器至少需要知道输入 Token 数、最大输出长度、当前空闲 Block 和策略允许的超卖程度。

严格预留全部未来 Block 可以降低运行中资源不足风险，但会降低并发；只按当前长度分配可提高利用率，却可能在 Decode 途中发生抢占。两者之间是容量与可预测性的权衡。

#### 扩展

每轮 Decode 会为每条实际执行的逻辑序列新增一个位置的 K/V。若尾块仍有空间，写入尾块；若已满，从 Free Pool 分配新块并更新 Block Table。

共享尾块不可直接原地改写。引用计数大于 1 时需要 Copy-on-Write，或从一开始只共享完整的不可变块。

#### 完成与释放

请求完成不一定意味着所有 Block 立即清空：

- 非缓存模式：引用归零后直接回到 Free Pool。
- Prefix Cache 模式：可缓存块保留内容，成为可被淘汰的 Cached Block。
- 仍被其他序列共享：只减少引用计数，最后一个引用释放后才可回收。

取消、异常、超时和 Worker 重启路径也必须释放引用；否则会出现逻辑泄漏，即指标中的可用 Block 持续下降。

### 2.5 抢占：重计算还是换出

当 Free Block 不足时，引擎可能暂停某些序列以让高优先级或可推进请求继续。常见策略：

#### Recompute

释放被抢占请求的 KV；恢复时重新 Prefill 已知 Token，重建缓存。

```text
优点：不需要传输完整 KV 到 CPU
代价：恢复时重复计算，TTFT/ITL 抖动，算力消耗增加
```

#### Swap / CPU Offload

把 KV 从 GPU 搬到 CPU 内存，恢复时搬回：

$$
T_{swap}\gtrsim\frac{M_{moved}}{BW_{effective}}+T_{software}
$$

```text
优点：避免重新计算全部历史 Token
代价：PCIe/NVLink-C2C 带宽、Pinned Memory、同步和队列开销
```

选择取决于 Prompt 重算成本、KV 大小、互连带宽、预计暂停时间和系统负载。长 Prompt 不一定总适合 Swap：它的 KV 也更大，搬运可能同样昂贵。应实测恢复延迟，而不是只比较理论 FLOPs 与字节数。

抢占次数高通常说明过度准入、KV Pool 太小、长请求挤压或调度策略不匹配。它可以防止立即 OOM，但不能凭空增加服务容量。

### 2.6 Prefix Caching 的安全匹配与复用

Prefix Cache 复用的是“相同前缀经过相同模型计算后得到的 K/V”，不是相似文本。有效匹配通常至少绑定：

- 完全相同的 Token ID 序列及有效长度。
- 模型权重与版本。
- Tokenizer、Chat Template 和特殊 Token 规则。
- Adapter/LoRA、Prompt Tuning 等会改变隐藏状态的配置。
- 位置 ID、RoPE 配置、Attention 结构和相关运行参数。
- KV dtype、量化 Scale 规则和物理布局兼容性。
- 租户或安全命名空间。

可以用 Hash 快速索引，但哈希命中后仍应有可靠的身份绑定或碰撞防护，不能把“哈希相同”无条件当成“缓存内容合法相同”。

分页系统通常按完整 Block 复用：

```text
请求 A：| block 0 | block 1 | block 2 的一部分 |
请求 B：| block 0 | block 1 | 后续不同          |

稳定可共享：前两个完整块
尾块：需由实现决定是否复制、校验或重新计算
```

共享块需要引用计数：

$$
\operatorname{refcount}(block)=\text{正在使用该块的序列数}
$$

只有 `refcount = 0` 的缓存块才能被安全淘汰并重用；活跃引用不能因 LRU 排名低就直接覆盖。

### 2.7 Hit Rate 为什么不能单独代表收益

“命中率”有多种口径：

$$
HitRate_{request}=\frac{\text{至少命中一个块的请求数}}{\text{总请求数}}
$$

$$
HitRate_{token}=\frac{\text{命中的前缀 Token 数}}{\text{可缓存的前缀 Token 总数}}
$$

请求命中率相同，命中 16 Token 与命中 8000 Token 的收益显然不同。Prefix Cache 主要减少命中部分的 Prefill 计算，常改善执行侧 TTFT 和 Prefill 吞吐；它通常不会直接减少后续每步需要读取的全部历史 KV，所以 TPOT 未必改善。

端到端净收益近似为：

$$
\begin{aligned}
\Delta T_{net}\approx{}&T_{prefill,saved}-T_{lookup}-T_{metadata}\\
&-T_{copy/COW}-T_{contention}
\end{aligned}
$$

还可能出现：缓存保留挤占活跃请求的 KV 空间，使抢占增加或可服务并发下降。因此实验必须同时报告命中 Token 数、TTFT、TPOT、Goodput、Block 占用和抢占，而不是只看 Hit Rate。

### 2.8 淘汰策略：LRU、优先级与 TTL

缓存块在无活跃引用时才进入可淘汰集合。常见信号：

- LRU：优先淘汰最长时间未访问的块。
- Priority：低业务优先级或低复用价值先淘汰。
- TTL：超过生存时间后失效。
- Size/Cost Aware：考虑块数、重算成本和历史命中价值。

策略应区分两类资源：

```text
Active KV：当前请求下一轮仍要读取，不能普通淘汰
Cached Prefix：当前无活跃引用，为未来可能命中而保留，可淘汰
```

TTL 到期也不应破坏正在使用的块；它通常表示“不再接受新的缓存命中”，等活跃引用归零后再回收。

合理策略需要避免：

- 大前缀一次性污染整个缓存。
- 高频短前缀被低价值长前缀挤出。
- 一个租户耗尽共享 KV Pool。
- 淘汰与立即重建来回振荡。

### 2.9 CPU Offload、分层缓存与远端 KV

缓存层次可抽象为：

```text
GPU HBM：最低访问延迟，容量最小
CPU Pinned Memory：容量更大，经 PCIe/C2C 搬运
本地 SSD：更慢，需要序列化与 I/O
远端内存/存储：还要承担网络 RTT、带宽和拥塞
```

把容量移到更低层，不表示 Attention Kernel 能无代价直接使用它。若每个 Decode Step 都要把大段历史 KV 拉回 GPU，传输往往成为主瓶颈。分层缓存更适合：

- 暂停中的会话，稍后整段恢复。
- 跨请求可复用的长前缀。
- 有明确热/冷区分，且迁移可与计算重叠的负载。

至少估算：

$$
T_{fetch}\gtrsim RTT+\frac{M_{KV,fetch}}{BW_{effective}}
$$

并检查传输是否与权重加载、网络通信或其他请求争用 PCIe/NIC。压缩可以减少传输量，但又会加入压缩、反压缩和格式转换。

### 2.10 多租户隔离、隐私与侧信道

共享 Prefix Cache 会把不同请求的执行状态放在同一资源池中，至少需要考虑：

- 访问控制：租户 A 不应仅凭构造相同前缀就复用租户 B 的私有缓存。
- 生命周期：释放后的物理块重新分配前，Kernel 必须只读取有效长度；必要时清零敏感内容。
- 时间侧信道：命中与未命中的 TTFT 差异可能暴露某个前缀是否曾出现。
- Hash Flooding/碰撞：恶意输入可能放大查找成本或误导缓存索引。
- 容量隔离：单租户长上下文可能驱逐其他租户热点或触发全局抢占。
- 日志与指标：不要把原始 Prompt、Token 或可逆缓存标识无边界暴露。

可采用租户命名空间、访问策略绑定、配额、加盐键、速率限制和敏感工作负载禁用跨请求复用。清零是否必要取决于内存安全边界与 Kernel 正确性，但“逻辑释放”本身不等于物理字节已经擦除。

### 2.11 应观测哪些指标

建议最小指标集：

| 类别 | 指标 | 解释 |
|---|---|---|
| 容量 | Total/Free/Used KV Blocks | KV Pool 的物理状态 |
| 有效载荷 | Active Tokens、Allocated Slots | 区分真实 Token 与对齐槽位 |
| 碎片 | $1-ActiveTokens/AllocatedSlots$ | 主要反映尾块或 Padding 浪费 |
| 缓存 | Prefix Hit Requests/Tokens/Blocks | 必须标明分母口径 |
| 生命周期 | Allocation、Free、COW 次数 | 发现泄漏和共享成本 |
| 调度 | Preemption、Recompute、Swap 次数与字节 | 发现容量压力 |
| 延迟 | TTFT、ITL/TPOT、恢复延迟 | 观察对用户的影响 |
| 结果 | OOM、拒绝、超时、取消、Goodput | 不能只看 GPU 利用率 |

一个常用但必须写清口径的利用率是：

$$
U_{block}=\frac{N_{\text{allocated blocks}}}{N_{\text{total blocks}}}
$$

它不等于 Token 槽位利用率；大量只写了一个 Token 的尾块也可以让 $U_{block}$ 很高。

### 2.12 为什么“权重能放下”仍会 OOM

常见原因按证据链排查：

1. KV 随活跃序列数和上下文长度增长，权重则基本固定。
2. KV Pool 启动时已按较高比例预留，其他 Workspace 无法获得连续或足够空间。
3. Prefill 峰值临时张量、Attention Workspace 或 Logits 大于稳态 Decode。
4. CUDA Graph 为多个 Shape Bucket 建立独立内存池。
5. 框架 Reserved Memory、分配器碎片与实际 Allocated Memory 不同。
6. Tensor Parallel 的 KV 实际被复制，而估算时错误地除以卡数。
7. Beam、`best_of` 或多候选让逻辑序列数高于请求数。
8. 异常/取消路径没有释放 Block，形成缓存泄漏。
9. 量化权重节省了显存，但 KV 仍是 BF16，并在长上下文下成为主项。

诊断时至少对照：

```text
理论权重 Storage
理论 KV 有效载荷
KV Pool 总大小、已用 Block 和有效 Token
框架 Allocated / Reserved / Peak Memory
nvidia-smi 进程级显存
OOM 发生阶段：启动、Prefill、Decode 扩展还是通信
```

---

<a id="kv-sys-3-quantization"></a>

## 3. KV Cache 量化

### 3.1 量化对象与目标

KV Cache 量化把历史 K/V 以更低精度存储，目标是降低：

1. 每个 Token 的常驻缓存字节数。
2. Decode 读取历史 K/V 的 HBM 流量。
3. 同一显存预算下因 KV 导致的并发或上下文上限。

它与权重量化是两件事：

```text
权重量化：压缩 Wq/Wk/Wv/MLP 等模型参数
KV 量化：压缩每个请求运行时产生且持续增长的 K/V
```

可以量化权重但保留 BF16 KV，也可以使用 BF16 权重配 FP8/INT8 KV。必须分别记录两者格式。

若低精度数据平均每元素为 $b_q$ 字节，不计元数据：

$$
M_{KV,q}=2LBSN_{kv}D_hb_q
$$

相对原始格式的理想比例：

$$
R_{ideal}=\frac{b_q}{b_{origin}}
$$

例如 BF16 到 FP8/INT8 的理想载荷减半，但真实比例应为：

$$
R_{actual}=\frac{M_{data,q}+M_{scale}+M_{zero}+M_{padding}}{M_{data,origin}}
$$

### 3.2 基本量化公式

对称整数均匀量化可写成：

$$
s=\frac{\max(|x|)}{q_{max}},\qquad
q=\operatorname{clip}\left(\operatorname{round}\left(\frac{x}{s}\right),q_{min},q_{max}\right)
$$

反量化：

$$
\hat x=sq
$$

非对称量化加入 Zero Point $z$：

$$
q=\operatorname{clip}\left(\operatorname{round}\left(\frac{x}{s}\right)+z,q_{min},q_{max}\right)
$$

$$
\hat x=s(q-z)
$$

FP8 仍是浮点格式，但通常也需要根据张量动态范围选择 Scale。不同 FP8 格式的指数位和尾数位不同，动态范围与精度也不同；不能把“FP8”视为一个完全确定的数值方案。

### 3.3 为什么 K 和 V 应分别评估

K 参与 Query-Key 点积并影响 Softmax 权重：

$$
A=\operatorname{softmax}\left(\frac{QK^T}{\sqrt{D_h}}\right)
$$

V 被这些权重加权求和：

$$
O=AV
$$

两者处于不同运算位置，数值分布、异常值方向和误差传播方式都可能不同。K 的误差可能改变注意力排序和 Softmax 分布，V 的误差直接进入输出加权和；不能预设二者一定适合相同粒度、同一 Scale 或相同位宽。

应分别观测：

- 不同层、Head、Token 和 Channel 的绝对值范围。
- 离群值与长上下文下 Scale 漂移。
- K/V 重构误差。
- Attention 输出、Logits 与最终任务指标的变化。

“单步误差很小”也不保证长生成质量不变，因为每个生成 Token 又会成为后续输入，误差可能改变采样路径。

### 3.4 量化粒度

Scale 覆盖的元素越少，越能适应局部分布，但元数据和归约/索引成本越高。

| 粒度 | Scale 的典型共享范围 | 优点 | 代价 |
|---|---|---|---|
| Per-tensor | 整个 K 或 V Tensor | 元数据最少，实现简单 | 易被局部离群值支配 |
| Per-token | 一个 Token 的一组或全部通道 | 适应随 Token 变化的范围 | 每次追加都要统计并保存 Scale |
| Per-head | 每个 KV Head 单独 Scale | 适应 Head 间差异 | Scale 数量增加 |
| Per-channel | 每个特征 Channel 单独 Scale | 对通道离群值更细致 | 元数据多，Kernel 更复杂 |
| Group-wise | 每 $G$ 个 Channel 一组 | 精度与开销折中 | 需要选 Group Size 和对齐 |

这些维度可以组合，例如 Per-token Per-head 或按 Channel Group。文档必须把 Scale 对应的轴写清楚，仅写“INT8 KV”不足以复现。

若每组 $G$ 个量化元素共享一份 $b_s$ 字节 Scale 和 $b_z$ 字节 Zero Point，则平均字节数近似为：

$$
b_{effective}=b_q+\frac{b_s+b_z}{G}
$$

再加上块对齐和 Packing 后，才能得到真实容量。对于 INT4，Nibble 打包和尾组 Padding 尤其不能忽略。

### 3.5 写入与读取路径

未量化 KV：

```text
新 K/V（BF16/FP16）
→ 直接写入 KV Cache
→ Attention Kernel 读取
```

量化 KV：

```text
新 K/V
→ 统计范围 / 计算 Scale
→ Quantize + Pack
→ 写入低精度 KV 与 Scale
→ Decode 读取
→ Dequantize 或在 Attention Kernel 内融合转换
```

净性能取决于：

$$
T_{quantized}\approx
T_{\text{read compressed}}+T_{dequant}+T_{attention}+T_{metadata}
$$

若 Decode 受 HBM 带宽限制，压缩读取且反量化融合良好，TPOT 可能下降；若上下文短、Batch 小、Kernel 支持差或需要额外中间 Tensor，量化/反量化开销可能抵消带宽收益。

Prefill 还要承担新 KV 的量化与写入，TTFT 可能改善、持平或变差。量化主要带来的容量增长也可能允许更高并发，进而改变排队和 Goodput；不能只用单请求延迟概括服务收益。

### 3.6 Kernel 支持是硬边界

一个配置能表示 FP8/INT8 KV，不代表当前硬件与 Attention Kernel 能高效执行。需要确认：

- GPU 架构是否支持所需转换或低精度路径。
- Prefill、Decode、PagedAttention、FlashAttention 是否都支持该 KV 格式。
- MHA/GQA/MQA、Head Dimension、Block Size 是否落在支持范围。
- Tensor Parallel、Prefix Cache、CUDA Graph 是否兼容。
- Scale 的粒度和布局是否与 Kernel 期望一致。
- 不支持时是拒绝启动、回退到高精度，还是走低效通用 Kernel。

最危险的情况是“配置接受了，但静默回退”：容量或速度与预期不符，却被误认为量化本身无效。验证时应查看启动日志、Profiler Kernel 名称、实际缓存 dtype 和显存斜率。

### 3.7 质量验证不能只测短文本

至少分三层验证：

1. 数值层：K/V 重构误差、Attention 输出误差、Logits 差异。
2. 模型层：Perplexity、固定提示下的生成一致性或概率分布差异。
3. 任务层：长上下文检索、代码、推理、摘要等目标任务指标。

应覆盖：

```text
短 / 中 / 接近最大长度的上下文
不同 Prompt 类型与输出长度
Greedy 等确定性解码，以及真实 Sampling 配置
正常样本与对异常值敏感的样本
```

Greedy 结果完全一致是很强但不总必要的标准；任务质量不下降也不等于逐 Token 数值相同。实验前要预先定义容差和可接受的任务指标边界。

### 3.8 Prefix Cache 与量化的组合边界

共享缓存必须确保数据格式完全兼容。缓存身份除 Token 和模型外，还应绑定：

```text
KV dtype / FP8 格式
K 与 V 各自的量化方案
Scale 粒度、Group Size 和布局版本
Block Size 与 Kernel 布局版本
```

如果一个请求期望 BF16 KV，另一个请求期望 FP8 KV，不能仅因前缀相同就把同一物理块直接解释为两种格式。可选择按格式建立不同缓存命名空间、做显式转换，或统一服务实例的 KV 配置。转换会产生额外延迟和显存峰值，必须计入收益。

---

<a id="kv-sys-4-practice"></a>

## 4. 实践任务

### 4.1 手算并用脚本复核 KV 大小

先手算以下组合：

```text
固定：L=32, N_h=32, D_h=128
N_kv：32 / 8 / 1
B：1 / 8 / 32
S：512 / 4096 / 32768
dtype：BF16 / FP8 或 INT8
```

再用以下纯 Python 脚本复核。脚本只计算理论载荷，不读取模型，也不代表引擎实际显存：

```python
from math import ceil


def kv_bytes(layers, batch, seq_len, kv_heads, head_dim, bytes_per_elem):
    return 2 * layers * batch * seq_len * kv_heads * head_dim * bytes_per_elem


def paged_kv_bytes(
    layers, seq_lens, kv_heads, head_dim, bytes_per_elem, block_size
):
    token_bytes = 2 * layers * kv_heads * head_dim * bytes_per_elem
    allocated_slots = sum(ceil(s / block_size) * block_size for s in seq_lens)
    useful_slots = sum(seq_lens)
    return {
        "payload_bytes": useful_slots * token_bytes,
        "allocated_bytes": allocated_slots * token_bytes,
        "wasted_bytes": (allocated_slots - useful_slots) * token_bytes,
        "slot_utilization": useful_slots / allocated_slots,
    }


size = kv_bytes(
    layers=32,
    batch=16,
    seq_len=4096,
    kv_heads=8,
    head_dim=128,
    bytes_per_elem=2,
)
print(f"logical KV payload: {size / 2**30:.3f} GiB")

stats = paged_kv_bytes(
    layers=32,
    seq_lens=[17, 31, 33, 63],
    kv_heads=8,
    head_dim=128,
    bytes_per_elem=2,
    block_size=16,
)
print(stats)
```

验算顺序固定为：

```text
每 Token 字节数
→ 每序列字节数
→ 全部活跃序列
→ 分页向上取整
→ 量化元数据
→ 分布式每 Rank 实际切分
```

同时明确使用 GB 还是 GiB：

$$
1\ \text{GB}=10^9\ \text{Bytes},\qquad
1\ \text{GiB}=2^{30}\ \text{Bytes}
$$

### 4.2 对比理论值与实际显存斜率

不要只测一个点。固定模型和 Batch，改变缓存 Token 总数，拟合：

$$
M_{observed}\approx M_{fixed}+\alpha T_{cached}
$$

理论斜率是：

$$
\alpha_{theory}=C_{token}

$$

实验步骤：

1. Warm-up 后记录空载稳态显存。
2. 使用固定长度输出，逐步增加 Prompt 长度或活跃序列数。
3. 记录有效 Token、已分配 Block、Allocated、Reserved 和进程显存。
4. 用相邻点差分，而不是直接用总显存减理论权重。
5. 解释 $\alpha_{observed}$ 与理论值的差异：Block 对齐、Head 复制、Scale、Padding、内存池或测量边界。

对 MHA/GQA/MQA 的模型，应比较“每新增一个缓存 Token 的显存斜率”，而不是比较不同模型的总显存；不同模型的权重、层数和 Workspace 可能不同。

### 4.3 观察 Block、碎片与抢占

构造长度差异明显的请求集：

```text
短：Prompt 64，输出 16
中：Prompt 1024，输出 128
长：Prompt 8192，输出 512
到达模式：固定并发与泊松到达各一组
```

每个时间窗口记录：

| 字段 | 目的 |
|---|---|
| Active Requests / Sequences | 区分请求与候选序列 |
| Active Tokens | 理论有效载荷 |
| Allocated/Free/Total Blocks | KV Pool 压力 |
| Tail Waste Slots | Block 内部碎片 |
| Prefix Cached Blocks | 与 Active KV 分开 |
| Preemption/Recompute/Swap | 容量不足行为 |
| TTFT、ITL/TPOT、Goodput | 用户侧结果 |
| Reject/OOM/Timeout | 稳定性边界 |

逐步提高到达率，找出以下拐点：

```text
KV Block 利用率明显上升
→ 首次抢占
→ ITL/P99 TTFT 恶化
→ 拒绝或 OOM
```

如果引擎允许调 Block Size，对相同请求 Trace 重放。既比较尾块浪费，也比较 Kernel 时间、调度 CPU、TTFT 和 Goodput。

### 4.4 Prefix Cache 对照实验

构造至少四组工作负载：

| 组别 | 公共前缀 | 后缀 | 目的 |
|---|---:|---:|---|
| A | 0% | 全部不同 | 建立无命中基线 |
| B | 短公共前缀 | 大部分不同 | 测小命中的固定开销 |
| C | 长公共前缀 | 少量不同 | 测高价值命中 |
| D | 文本看似相同但 Token/Adapter/租户绑定不同 | 不同 | 验证失效和隔离 |

控制模型、输入总长度、输出长度、到达率、Batch 策略和随机种子。至少报告：

```text
Request Hit Rate
Token/Block Hit Rate
每请求命中 Token 分布
执行侧 Prefill 时间和客户端 TTFT
TPOT/ITL、吞吐与 Goodput
Cached/Active Blocks
淘汰、COW 与抢占次数
```

预期结论应由数据决定。即使长前缀命中节省大量 Prefill，也可能因排队、缓存争用或网络成本而没有等比例改善端到端 TTFT。

### 4.5 KV 量化对照实验

固定以下变量：

```text
同一模型权重与权重量化格式
同一硬件、并行拓扑和软件版本
同一请求 Trace、采样参数和随机种子
同一 Block Size、调度策略与显存利用率配置
```

仅改变 KV 格式与量化方案，例如：

```text
BF16 基线
FP8：记录具体格式和 Scale 粒度
INT8：记录对称/非对称、K/V 粒度、Group Size
```

从四个维度比较：

1. 容量：每 Token 实测显存斜率、最大驻留 Token、最大稳定并发。
2. 性能：TTFT、TPOT/ITL、Prefill/Decode Token/s、Goodput、Kernel 和 HBM 指标。
3. 质量：数值误差、Perplexity、短/长上下文任务指标、生成稳定性。
4. 稳定性：OOM、回退、NaN/Inf、长时间运行泄漏和 Prefix Cache 兼容性。

量化实验必须检查实际 Kernel 路径。若结果没有容量变化，先确认缓存是否真的以低精度存储；若容量减半但 TPOT 变差，检查反量化是否融合以及是否生成了大中间 Tensor。

### 4.6 实验记录模板

```markdown
# KV Cache 实验记录

## 环境
- GPU / 驱动 / CUDA：
- 框架与 Commit：
- 模型与权重精度：
- TP / PP / 副本数：
- KV dtype / 量化 Scale / Group：
- Block Size / KV Pool 配置：

## 工作负载
- Prompt / Output 长度分布：
- 并发或到达率：
- Sampling / Beam / best_of：
- Prefix 重复率：
- Warm-up 与测量窗口：

## 理论值
- C_token：
- 逻辑 KV Payload：
- 分页后的 Allocated Slots/Bytes：
- 每 Rank 预期值与切分假设：

## 实测
- Allocated / Reserved / nvidia-smi：
- Active/Cached/Free Blocks：
- TTFT / ITL / TPOT / Goodput：
- Preemption / Swap / OOM：
- 质量指标：

## 结论边界
- 容量收益：
- 性能收益：
- 质量变化：
- 未解释差额与待验证项：
```

---

<a id="kv-sys-5-acceptance"></a>

## 5. 验收标准

完成本章后，应能不看资料回答：

1. 为什么缓存 K/V 而通常不缓存历史 Query？每层缓存的语义形状是什么？
2. 如何从 $L,B,S,N_{kv},D_h,b$ 推导 $M_{KV}=2LBSN_{kv}D_hb$？最前面的 2 来自哪里？
3. 不等长序列为什么应使用 $\sum_iS_i$？分页后又为什么要对每条序列按 Block 向上取整？
4. MHA、GQA、MQA 的理论 KV 比例是什么？为什么整个模型显存和延迟不一定按该比例变化？
5. Tensor Parallel 下为什么不能总把 KV 简单除以 $TP$？
6. Beam Search 为什么会增加逻辑序列数？共享前缀和 Copy-on-Write 如何降低复制？
7. 滑动窗口如何限制缓存增长？为什么混合 Attention 层必须逐层计算？
8. 内部碎片与外部碎片分别是什么？连续预留和分页分配各有什么代价？
9. PagedAttention 的逻辑块、物理块和 Block Table 分别是什么？它改变了 Attention 数学结果吗？
10. Block Size 为什么需要在尾块浪费、元数据、调度和 Kernel 效率之间权衡？
11. 请求创建、扩展、共享、抢占、恢复、完成和取消时，Block 如何变化？
12. Recompute 与 CPU Swap 分别消耗什么资源？如何估算传输下界？
13. Prefix Cache 的有效身份为什么不能只绑定原始文本？引用计数解决什么问题？
14. Request Hit Rate 与 Token Hit Rate 有何不同？为什么高命中率不保证 Goodput 提升？
15. LRU、优先级和 TTL 只能直接淘汰哪类块？为什么不能覆盖 Active KV？
16. 远端 KV Cache 为什么是容量—带宽—延迟权衡，而不是免费扩容？
17. 多租户共享缓存有哪些访问控制、数据残留和时间侧信道风险？
18. BF16 到 FP8/INT8 为什么只是理论载荷减半？真实值还要加入哪些开销？
19. K 与 V 为什么需要分别校准和验证？Per-token、Per-head、Per-channel、Group-wise 的权衡是什么？
20. 什么条件下 KV 量化可能改善 TPOT？什么情况下反而会变慢？

数量级验收题：

```text
模型：L=32，N_h=32，N_kv=8，D_h=128，BF16 KV
负载：B=16，每条缓存 S=4096

应得到：
C_token = 128 KiB / Token
单序列  = 512 MiB
总 KV   = 8 GiB

若改为 MHA（N_kv=32），其他条件相同，总 KV 为 32 GiB。
若改为 MQA（N_kv=1），其他条件相同，总 KV 为 1 GiB。
```

故障定位验收：

给定“BF16 权重只占 14 GiB，24 GiB GPU 却在高并发时报 OOM”，应先建立下列证据链，而不是直接归因于框架泄漏：

```text
确认每 Rank 的层数、KV Head 与 dtype
→ 计算每 Token KV 字节数
→ 统计 Active Sequence、实际缓存 Token 与候选数
→ 加入 Block 对齐、Scale 和 KV Pool 预留
→ 检查 Prefill Workspace、Graph Pool、Allocated/Reserved
→ 确认 OOM 发生阶段以及是否有抢占/释放异常
```

实践验收：

- 能手算至少一个模型在三种并发、三种上下文长度和两种 KV 精度下的容量。
- 能用实测显存—缓存 Token 斜率验证理论值，并解释固定项与对齐差额。
- 能从 Block 指标和时间线定位尾块浪费、缓存泄漏、过度准入或抢占抖动。
- 能用受控实验说明 Prefix Cache 节省了哪些 Prefill 工作，以及为什么 TPOT 未必改善。
- 能同时用容量、性能、质量和稳定性证据评价一次 KV 量化，而不是只报告“显存下降”。

如果只能背诵 KV 公式，却不能区分逻辑载荷、物理 Block、KV Pool 和进程总显存，或者把 PagedAttention 解释成“减少 Attention 计算量”，就还没有达到本章验收标准。
