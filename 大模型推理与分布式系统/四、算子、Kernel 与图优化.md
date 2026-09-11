# 四、算子、Kernel 与图优化

[返回学习清单](学习清单.md#inference-list-kernel-optimization)

目标：区分计算、访存和发射开销，选择合适的优化，并同时验证数值与端到端性能。

## 小主题导航

- [1. 核心优化方法](#kernel-1-methods)
  - [算子融合](#kernel-1-1-fusion)
  - [FlashAttention 与在线 Softmax](#kernel-1-2-flash-attention)
  - [FLOPs、容量与 HBM 流量](#kernel-1-3-three-costs)
  - [GEMM/GEMV 与阶段差异](#kernel-1-4-shapes)
  - [常见融合算子](#kernel-1-5-fused-operators)
  - [编译、CUDA Graph 与 Autotune](#kernel-1-6-compilation)
- [2. 正确性边界](#kernel-2-correctness)
- [3. 实践任务](#kernel-practice)
- [4. 验收标准](#kernel-acceptance)

---

<a id="kernel-1-methods"></a>

## 1. 核心优化方法

<a id="kernel-1-1-fusion"></a>

### 1.1 算子融合：减少中间张量与发射次数

以 $y=\operatorname{SiLU}(x+b)$ 为例：

```text
分离：读取 x、b → 写回中间 z → 再读 z → 写回 y
融合：读取 x、b → 在寄存器中计算 z、SiLU → 写回 y
```

若中间张量有 $N$ 个元素，每元素 $b_e$ 字节，省去一次完整写入和读取可减少约：

$$
\Delta V_{HBM}\approx 2Nb_e
$$

粗略耗时模型：

$$
T\approx n_{launch}t_{launch}
+\max\left(\frac{F}{P_{effective}},\frac{V_{HBM}}{BW_{effective}}\right)
$$

这是单段工作负载的近似，实际应按依赖和重叠分析关键路径。

融合可能增加寄存器压力、产生 Spill、降低 Occupancy，或限制最优 GEMM 算法，因此不是融合越多越快。

<a id="kernel-1-2-flash-attention"></a>

### 1.2 FlashAttention：不把完整分数矩阵落到 HBM

标准注意力：

$$
O=\operatorname{softmax}\left(\frac{QK^T}{\sqrt{D_h}}+M\right)V
$$

朴素实现会物化 $[B,N_h,S,S]$ 的分数或概率矩阵；FlashAttention 对 Q/K/V 分块，在片上累积结果，减少该中间矩阵的 HBM 读写。

对一个 Query 行，令新块分数为 $s_j$，维护最大值 $m$、指数和 $\ell$、未归一化加权和 $u$：

$$
\begin{aligned}
m'&=\max(m,\max_j s_j)\\
\ell'&=e^{m-m'}\ell+\sum_j e^{s_j-m'}\\
u'&=e^{m-m'}u+\sum_j e^{s_j-m'}v_j\\
O&=u/\ell
\end{aligned}
$$

这就是在线 Softmax 的关键：最大值更新后，把旧累积量缩放到同一数值尺度，再加入新块。

- 对相同输入和 Mask，在实数运算下计算相同注意力，不是稀疏近似。
- 浮点归约顺序不同，结果不要求逐位一致。
- 稠密全注意力仍有 $O(S^2D)$ 计算量，主要减少 HBM 流量和中间存储。
- 因果实现可以跳过无效上三角块，但不能据此称复杂度变成 $O(S)$。
- KV Cache 是历史 K/V 的持久状态；FlashAttention 不消除它。

<a id="kernel-1-3-three-costs"></a>

### 1.3 三种不同的优化对象

| 对象 | 衡量方式 | 例子 | 不能推出什么 |
|---|---|---|---|
| FLOPs | 实际执行的运算量 | 跳过 Mask 块、可执行的结构化稀疏 | FLOPs 少不保证 Kernel 更快 |
| 显存容量 | 活跃/峰值/常驻字节 | 不物化注意力矩阵、权重量化 | 容量下降不保证访存同比下降 |
| HBM 流量 | 实际读写字节 | Tiling、融合、片上复用 | 流量下降不保证计算受限算子加速 |

算术强度与 Roofline：

$$
I=\frac{F}{V_{HBM}},\qquad
P\leq\min(P_{peak},I\cdot BW_{HBM})
$$

分析时注明流量属于 HBM、L2、PCIe 还是网络，不要混用带宽。

<a id="kernel-1-4-shapes"></a>

### 1.4 GEMM、GEMV 与 Prefill/Decode

线性层：

$$
X_{[T,d_{in}]}W_{[d_{in},d_{out}]}
\rightarrow Y_{[T,d_{out}]},\qquad
F\approx2Td_{in}d_{out}
$$

| 场景 | Token 维度 $T$ | 常见特点 |
|---|---:|---|
| Prefill | Batch 内待处理 Prompt Token 总数 | 较大 GEMM，权重复用多 |
| Batch=1 Decode | 1 | 接近 GEMV，权重读取难摊薄 |
| 多请求 Decode | 活跃序列数 | 窄 GEMM，随 Batch 增大提高复用 |

Tensor Core 收益取决于 dtype、矩阵尺寸、布局、Tile 利用率和硬件，不是“调用矩阵乘”就能达到峰值。为了对齐而 Padding 也有额外工作量。

Prefill Attention 的 Query 长度通常较大；Decode 常是一个 Query 读取长 KV。后者可能需要沿 KV 长度划分并行工作，再合并部分 Softmax 统计量，不能把 Prefill 的最佳 Kernel 参数直接照搬。

<a id="kernel-1-5-fused-operators"></a>

### 1.5 常见融合算子

| 算子 | 核心计算 | 主要节省 |
|---|---|---|
| Fused RMSNorm | $x/\sqrt{\operatorname{mean}(x^2)+\epsilon}\odot\gamma$ | 归约、缩放的中间张量；有时融合残差 |
| Fused MLP | $\bigl(\operatorname{SiLU}(XW_g)\odot XW_u\bigr)W_d$ | Gate/Activation/Multiply 的读写与发射 |
| Fused RoPE | 对 Q/K 成对通道做位置旋转 | 单独旋转、布局变换或 KV 写入开销 |
| Fused Sampling | 过滤、概率变换与采样 | 多个小 Kernel、CPU 往返和同步 |

“Fused MLP”不一定是整段 MLP 只用一个 Kernel；通常指部分 GEMM Epilogue 或门控操作融合，应查看实际 Trace。

<a id="kernel-1-6-compilation"></a>

### 1.6 `torch.compile`、AOT 与形状特化

```text
Python/框架图 → 图捕获与分解 → 优化/融合 → 后端生成代码 → 执行
```

- `torch.compile`：尝试捕获可编译图并生成优化执行路径；Python 控制流或不支持操作可能造成 Graph Break。
- AOT：提前完成某些捕获、编译或导出步骤，减少部署期工作；具体产物和适用范围取决于工具链。
- Shape Specialization：针对特定形状、步幅、dtype 或约束生成代码，换取优化空间。
- Dynamic Shape：减少形状变化带来的重新编译，但优化程度和支持范围需实测。

必须把首次编译耗时和稳态运行耗时分开。Shape 不断变化可能触发重复编译，导致平均值正常但长尾恶化。

### 1.7 CUDA Graph：重放工作图，不等于算子融合

```text
预热 → 准备稳定输入缓冲区 → 捕获工作图 → 更新缓冲区内容 → 重放
```

CUDA Graph 减少重复 CPU 提交开销；算子融合减少 Kernel 数及中间读写，两者可以组合。

常见推理框架捕获要求：

- 重放时图结构、所用缓冲区地址和资源生命周期兼容。
- 形状变化常通过预捕获多个 Bucket、Padding 或受支持的图更新处理。
- 捕获中不能随意加入依赖 CPU 读取 GPU 值的动态分支。
- 图专用内存池和多 Bucket 会增加常驻显存。

CUDA Graph 并非在所有底层用法中绝对禁止动态变化；这里讨论常见框架的静态重放路径。

### 1.8 Triton Autotune

典型搜索项：`BLOCK_M/N/K`、`num_warps`、`num_stages`、布局与分块策略。

$$
\theta^*=\arg\min_{\theta\in\Theta_{valid}}T(\theta;\text{shape,dtype,device})
$$

先排除数值错误、越界和资源超限配置，再比较性能。调参输入应覆盖生产形状；不能把搜索耗时混入稳态结果，也不能反复修改有状态输出却不重置测试输入。

---

<a id="kernel-2-correctness"></a>

## 2. 正确性边界

### 2.1 三个验证层级

$$
(a+b)+c\neq a+(b+c)\quad\text{可能在浮点计算中成立}
$$

| 层级 | 检查项 | 含义 |
|---|---|---|
| 数值接近 | Shape、有限性、最大误差、相对误差 | 局部计算满足容差 |
| 生成一致 | 固定输入下 Token 或分布差异 | 采样路径是否变化 |
| 任务质量 | 正确率、PPL、检索或代码指标 | 业务目标是否退化 |

常见逐元素容差：

$$
|y_i-\hat y_i|\leq atol+rtol|\hat y_i|
$$

其中 $\hat y$ 为参考结果。接近零时相对误差不稳定，应同时报告绝对误差。

### 2.2 最小测试覆盖

- 长度 1、不能整除 Tile 的长度、空 Padding 区域和不同有效长度。
- 实际支持的非连续布局、dtype、Head Dimension 和 Mask。
- 大幅值、极小值、含离群值输入，以及首次和多次重放。
- 推理用 `eval()` 与 `inference_mode()`；训练用途还需检查梯度。
- 固定种子、采样参数和版本；跨 Kernel/硬件不自动保证逐位确定性。

Greedy 在前两名 Logits 极接近时也可能因微小误差换 Token；不能仅凭文本不同就认定实现错误，也不能只凭平均误差小就宣布任务质量无损。

---

<a id="kernel-practice"></a>

## 3. 实践任务

### 3.1 比较朴素 Attention 与 FlashAttention

固定 Q/K/V、因果 Mask、dtype、Dropout=0 和长度集合，分别测：

```text
输出误差
Warm-up 后 GPU 时间
峰值 Allocated/Reserved
实际使用的 Kernel
不同序列长度下的耗时和显存曲线
```

框架的 SDPA 接口可能自动选择不同后端；应确认走到目标 Kernel，而不是仅凭接口名称认定用了 FlashAttention。大 $S$ 的朴素实现容易 OOM，先用小规模估算峰值再扩大。

### 3.2 PyTorch、编译与 Triton 三版本

选用同一函数：

$$
y=x\sigma(x)
$$

PyTorch 基线与编译入口：

```python
import torch


def silu_reference(x):
    return x * torch.sigmoid(x)


silu_compiled = torch.compile(silu_reference)
```

Triton 最小实现：

```python
import torch
import triton
import triton.language as tl


@triton.jit
def silu_kernel(x_ptr, y_ptr, n, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = offsets < n
    x = tl.load(x_ptr + offsets, mask=valid, other=0).to(tl.float32)
    y = x / (1.0 + tl.exp(-x))
    tl.store(y_ptr + offsets, y, mask=valid)


def silu_triton(x):
    y = torch.empty_like(x)
    n = x.numel()
    silu_kernel[(triton.cdiv(n, 256),)](x, y, n, BLOCK=256)
    return y
```

该 Triton 示例限定为非空、连续 CUDA Tensor；调用前准备符合条件的输入。分别覆盖长度 1、257 和较大张量，按 dtype 设定误差容差。

### 3.3 从局部加速到整请求

使用 [CUDA Event 与 Profiler 方法](一、计算机系统、GPU%20与性能基础.md#sys-practice) 计时，另测无 Profiler 的端到端性能。

若优化部分占原耗时比例 $f$，局部加速 $s$ 倍：

$$
S_{overall}=\frac{1}{(1-f)+f/s}
$$

例如 $f=0.1,s=2$，总体仅约 $1.053$ 倍。必须比较 TTFT、TPOT、Goodput，而不是只展示一个 Kernel 的加速比。

---

<a id="kernel-acceptance"></a>

## 4. 验收标准

- [ ] 能从数据路径说明一次融合省掉哪些读写和发射。
- [ ] 能写出在线 Softmax 更新式，解释 FlashAttention 不物化完整分数矩阵。
- [ ] 能区分 FLOPs、显存容量、HBM 流量与 Launch Overhead。
- [ ] 能解释 Prefill 与 Decode 为什么需要不同 Kernel 策略。
- [ ] 能区分图编译、算子融合和 CUDA Graph 重放。
- [ ] 能给出优化前后的数值、任务质量与端到端性能证据。

[返回学习清单](学习清单.md#inference-list-kernel-optimization)
