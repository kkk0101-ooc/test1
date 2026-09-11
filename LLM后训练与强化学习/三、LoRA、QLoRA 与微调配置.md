# 三、LoRA、QLoRA 与微调配置

[返回学习清单](学习清单.md#posttrain-list-peft)

目标：算清可训练参数、显存与计算的差异，并正确保存 Adapter、基座与 Reference 的身份。

## 小主题导航

- [1. LoRA 的矩阵分解与参数量](#pt-peft-lora)
- [2. 初始化、缩放与 Target Modules](#pt-peft-config)
- [3. QLoRA、NF4 与计算精度](#pt-peft-qlora)
- [4. 显存、梯度累积与重计算](#pt-peft-memory)
- [5. 保存、合并与 Reference](#pt-peft-reference)
- [6. 对照实验与验收](#pt-peft-practice)

---

<a id="pt-peft-lora"></a>

## 1. LoRA 的矩阵分解与参数量

对列向量输入 $x\in\mathbb R^{d_{in}}$：

$$
y=W_0x+\frac\alpha r BAx
$$

$$
W_0\in\mathbb R^{d_{out}\times d_{in}},\quad A\in\mathbb R^{r\times d_{in}},\quad B\in\mathbb R^{d_{out}\times r}
$$

冻结 $W_0$，只训练 $A,B$。有效增量的秩满足：

$$
\operatorname{rank}(BA)\le r
$$

参数量：

$$
N_{\mathrm{full}}=d_{out}d_{in},\qquad N_{\mathrm{LoRA}}=r(d_{in}+d_{out})
$$

### 手算示例

$d_{in}=d_{out}=4096,r=8$：

$$
N_{\mathrm{LoRA}}=8(4096+4096)=65536
$$

$$
\frac{N_{\mathrm{LoRA}}}{N_{\mathrm{full}}}=\frac{65536}{4096^2}=0.00390625\approx0.39\%
$$

这里只计算一个无 Bias 的线性层。整模还取决于挂载层数、目标矩阵、额外可训练 Head 或 Embedding。

低秩限制针对权重更新，不意味着输出矩阵或整个模型表示都被限制为秩 $r$。

<a id="pt-peft-config"></a>

## 2. 初始化、缩放与 Target Modules

### 初始化

标准常见做法是 $A$ 随机初始化、$B=0$，初始 $BA=0$，因此初始输出与基座一致。

在这个初始化下，第一步 $A$ 的梯度可为零，因为其梯度路径包含 $B$；$B$ 先开始变化。这不自动表示训练出错。

### 主要超参数

| 参数 | 作用 | 检查重点 |
|---|---|---|
| Rank $r$ | 更新子空间容量 | 越大不保证越好，也增加参数与计算 |
| Alpha $\alpha$ | 标准 LoRA 的增量缩放 | 标准比例为 $\alpha/r$，变体需另查 |
| Dropout | 对 Adapter 路径作正则化 | 训练与评测模式是否一致 |
| Target Modules | 决定挂在哪些矩阵 | 名称与实际模型结构匹配 |
| 学习率、Epoch | 控制优化强度 | 不从其他模型直接照搬 |
| Batch/有效 Token | 控制梯度统计 | 与梯度累积、长度一起记录 |

Attention 中的 Q/K/V/O 投影和 MLP 中的上投影、门控、下投影都可能挂载 LoRA。融合 QKV、GQA 或不同架构的模块名称与形状不一定相同。

### 真实参数审计

应输出：

```text
参数名称 / shape / dtype / requires_grad / numel
可训练参数总量 / 总参数量 / 优化器实际接收的参数
```

不要只看配置中写了 `r=8` 就认为仅有 Adapter 在训练。新增特殊 Token 后若需要训练 Embedding，也必须显式计入。

<a id="pt-peft-qlora"></a>

## 3. QLoRA、NF4 与计算精度

QLoRA 的核心是：量化并冻结基座，在其上训练较高精度的低秩 Adapter。

$$
y=\operatorname{dequant}(Q(W_0))x+\frac\alpha r BAx
$$

`dequant` 在这里表示计算所需的反量化，不要求把整模永久展开成高精度权重。

| 组件 | 作用 | 不等于什么 |
|---|---|---|
| NF4 | 为近似正态分布权重设计的 4-bit 表示 | 所有张量都是 4-bit |
| Double Quantization | 进一步量化部分量化常数 | 再把所有激活压成更低比特 |
| Compute Dtype | 控制矩阵运算所用精度，如 BF16 | 权重存储精度 |
| Paged Optimizer | 通过内存分页机制缓解优化器相关显存峰值 | 消除全部 OOM |

Adapter 参数、梯度、优化器状态、激活、归一化计算和临时缓冲区各有自己的精度。

QLoRA 不直接更新离散的 4-bit 基座权重编码；它通过低秩增量改变有效模型行为。

<a id="pt-peft-memory"></a>

## 4. 显存、梯度累积与重计算

训练峰值显存可分解为：

$$
M\approx M_{\mathrm{base}}+M_{\mathrm{trainable}}+M_{\mathrm{grad}}+M_{\mathrm{optimizer}}+M_{\mathrm{activation}}+M_{\mathrm{temporary}}
$$

Rollout 还需考虑 KV Cache；多模型 RL 还需分别计算 Reference、Critic 和奖励组件。

### 为什么少训练参数不等于少量计算

虽然基座不保存参数梯度，仍需经过基座前向，并将梯度传回前层 Adapter。长上下文的激活与 Attention 计算并不会因为 Rank 小就消失。

### 三种常见资源手段

| 手段 | 主要收益 | 代价或边界 |
|---|---|---|
| BF16/FP16 | 减少部分存储、提高硬件吞吐 | BF16 精度较粗；FP16 范围较小，常需 Loss Scaling |
| 梯度累积 | 用多个小 Micro-batch 达到较大更新 Batch | 不减少单条超长序列的显存 |
| Gradient Checkpointing | 少保存激活，反向时重算 | 增加计算与训练时间 |

等大小 Micro-batch、常规数据并行时：

$$
B_{\mathrm{effective}}=B_{\mathrm{micro}}\times K_{\mathrm{accum}}\times W_{\mathrm{data\ parallel}}
$$

长度变化时，还要核对有效监督 Token 总数及 Loss 归约，不能只匹配样本 Batch。

### 选择全参数、LoRA 还是 QLoRA

- 全参数：更新自由度大，但梯度与优化器状态成本高。
- LoRA：适合资源有限、需要保存多个任务 Adapter 的场景。
- QLoRA：进一步降低冻结基座存储，但有量化误差、内核与部署兼容性要求。

没有一种方案能只靠参数比例预测任务效果、峰值显存或每步速度。

<a id="pt-peft-reference"></a>

## 5. 保存、合并与 Reference

### 保存不只是 Adapter 权重

至少绑定：

```text
基座模型 ID + 不可变 Revision
Adapter 权重、结构、缩放与目标层
Tokenizer、词表与 Chat Template
额外训练的 Head/Embedding
训练参数、数据版本、评测协议
量化格式、计算精度与依赖版本
```

加载后应重新执行任务评测，而不是只检查没有报错。

### 合并

非量化情形的代数形式：

$$
W_{\mathrm{merged}}=W_0+\frac\alpha r BA
$$

量化、反量化与重新量化会引入舍入误差；部分实现对直接合并量化权重存在限制。即使能加载，合并后也应比较 Logits、任务效果和工具调用格式。

### 冻结 Reference 的常见陷阱

若 SFT 结果是：

$$
W_{\mathrm{SFT}}=W_0+\Delta W_{\mathrm{SFT}}
$$

偏好训练要求 Reference 为 $W_{\mathrm{SFT}}$，关闭当前 Adapter 得到的却可能是 $W_0$，并不是所需 Reference。

可采用独立冻结副本、冻结的 SFT Adapter，或经过验证的合并快照；关键是实际前向函数与选定 Reference 一致。

冻结需要同时检查：

- Reference 参数不进入优化器，`requires_grad=False`。
- 前向不保留梯度，评测状态与 Dropout 口径明确。
- Actor 更新或切换 Adapter 不会改变 Reference 输出。
- Reference 概率缓存绑定到精确模型、模板、Token 和 Mask。

<a id="pt-peft-practice"></a>

## 6. 对照实验与验收

从同一基座、同一数据划分与同一有效训练预算出发，只改变一个因素：

1. 两个 Rank。
2. 仅 Attention 与 Attention + MLP。
3. LoRA 与 QLoRA。

记录：

| 项目 | 必填内容 |
|---|---|
| 参数 | 可训练数量、总量、目标模块 |
| 资源 | 峰值显存、每步耗时、总训练时间 |
| 数据 | 训练样本与有效 Token、截断比例 |
| 能力 | 独立任务成功率、格式与通用能力回归 |
| 部署 | 重载、合并或重新量化后的复评 |

- [ ] 能从矩阵形状手算新增参数。
- [ ] 能解释 QLoRA 的存储精度与计算精度。
- [ ] 能识别激活而非参数造成的 OOM。
- [ ] 能核对真实可训练参数与冻结 Reference。
- [ ] 能重复加载产物并复现评测配置。
