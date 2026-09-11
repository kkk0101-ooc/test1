# 四、Self-Attention 与 Multi-Head Attention

[返回学习列表](学习列表.md#learning-list-self-attention-mha)

目标：能从输入张量推导 `Q,K,V`、注意力分数、注意力权重和输出形状，并能手写 Scaled Dot-Product Attention 与 Multi-Head Attention。

核心公式：

$$
\operatorname{Attention}(Q,K,V)
=
\operatorname{softmax}
\left(
\frac{QK^T}{\sqrt{d_k}}
\right)V
$$

统一记号：

```text
B: batch size
T: 序列长度
Tq: Query 序列长度
Tk: Key/Value 序列长度
D: 模型隐藏维度，也常写作 d_model
H: 注意力头数
Dh: 每个头的维度，Dh = D / H
d_k: Key/Query 的最后一维；标准 MHA 中 d_k = Dh

X:      [B, T, D]
Q:      [B, H, Tq, Dh]
K:      [B, H, Tk, Dh]
V:      [B, H, Tk, Dh]
scores: [B, H, Tq, Tk]
weights:[B, H, Tq, Tk]
out:    [B, H, Tq, Dh] -> [B, Tq, D]
```

## 知识点导航

- [1. Query、Key、Value 的来源和语义](#attn-1-qkv-source-semantics)
- [2. Q、K、V 和注意力矩阵的形状推导](#attn-2-shape-inference)
- [3. 点积注意力的完整计算过程](#attn-3-scaled-dot-product)
- [4. 为什么缩放因子是 sqrt(d_k)](#attn-4-sqrt-dk-scaling)
- [5. Self-Attention 如何建立 Token 间依赖](#attn-5-token-dependency)
- [6. Padding Mask 和 Causal Mask 的区别](#attn-6-padding-causal-mask)
- [7. Decoder 为什么必须使用 Causal Mask](#attn-7-decoder-causal-mask)
- [8. Multi-Head Attention 的拆分、并行计算与拼接](#attn-8-mha-split-parallel-concat)
- [9. 多头注意力相对单头注意力的作用](#attn-9-mha-vs-single-head)
- [10. 注意力权重不等同于完整因果解释](#attn-10-attention-not-causality)
- [11. 标准 Attention 的时间和空间复杂度](#attn-11-complexity)
- [12. 完整实践任务](#attn-12-practice)

---

<a id="attn-1-qkv-source-semantics"></a>

## 1. Query、Key、Value 的来源和语义

### 1.1 Self-Attention 中的来源

Self-Attention 的 `Q,K,V` 都来自同一个输入序列 `X`，但经过三组不同的线性投影：

$$
Q=XW_Q+b_Q
$$

$$
K=XW_K+b_K
$$

$$
V=XW_V+b_V
$$

若：

```text
X:   [B, T, D]
W_Q: [D, D]
W_K: [D, D]
W_V: [D, D]
```

则投影后：

```text
Q: [B, T, D]
K: [B, T, D]
V: [B, T, D]
```

标准 Multi-Head Attention 会再把最后一维拆成多个头：

```text
[B, T, D] -> [B, T, H, Dh] -> [B, H, T, Dh]
```

其中：

$$
Dh=\frac{D}{H}
$$

### 1.2 三者语义

可以把注意力理解为一次可微的软检索：

```text
Query: 当前位置想找什么信息
Key:   每个被读取位置拿什么特征来和 Query 匹配
Value: 每个被读取位置真正贡献给输出的内容
```

对第 `i` 个 Query 和第 `j` 个 Key：

$$
s_{ij}=q_i\cdot k_j
$$

匹配分数越大，Softmax 后第 `i` 个位置从第 `j` 个位置读取的权重越大：

$$
\alpha_{ij}=
\frac{\exp(s_{ij}/\sqrt{d_k})}
{\sum_{\ell}\exp(s_{i\ell}/\sqrt{d_k})}
$$

第 `i` 个输出是所有 Value 的加权和：

$$
o_i=\sum_j \alpha_{ij}v_j
$$

注意：`Q,K,V` 不是人工定义的语法角色，而是训练出来的线性表示空间。说 “Query 问、Key 匹配、Value 输出” 是帮助记忆的解释，不代表模型显式存了自然语言问题和答案。

### 1.3 Cross-Attention 中的来源

Self-Attention：

```text
Q, K, V 都来自同一个 X
```

Cross-Attention：

```text
Q 来自当前解码器 hidden
K, V 来自编码器输出或外部记忆
```

形状可以不同：

```text
decoder hidden: [B, Tq, D]
encoder hidden: [B, Tk, D]

Q: [B, H, Tq, Dh]
K: [B, H, Tk, Dh]
V: [B, H, Tk, Dh]
scores: [B, H, Tq, Tk]
```

所以注意力矩阵不一定是方阵。只有 `Tq = Tk = T` 的 Self-Attention 才得到 `[B,H,T,T]`。

---

<a id="attn-2-shape-inference"></a>

## 2. Q、K、V 和注意力矩阵的形状推导

### 2.1 单头 Self-Attention

设单头维度为 `d_k`，输入：

```text
X:   [B, T, D]
W_Q: [D, d_k]
W_K: [D, d_k]
W_V: [D, d_v]
```

线性投影：

```text
Q = X @ W_Q   -> [B, T, d_k]
K = X @ W_K   -> [B, T, d_k]
V = X @ W_V   -> [B, T, d_v]
```

注意力分数：

```text
Q:              [B, T, d_k]
K.transpose:    [B, d_k, T]
Q @ K^T:        [B, T, T]
```

权重和值相乘：

```text
weights:        [B, T, T]
V:              [B, T, d_v]
weights @ V:    [B, T, d_v]
```

对应到单个样本：

$$
QK^T\in\mathbb{R}^{T\times T}
$$

其中第 `i` 行表示第 `i` 个 Token 对所有 Token 的读取分数。

### 2.2 多头 Self-Attention

标准写法通常令 `D` 可被 `H` 整除：

$$
Dh=\frac{D}{H}
$$

投影后先得到：

```text
Q_linear: [B, T, D]
K_linear: [B, T, D]
V_linear: [B, T, D]
```

再拆头：

```text
Q: [B, H, T, Dh]
K: [B, H, T, Dh]
V: [B, H, T, Dh]
```

计算分数时只让每个头内部的 `Dh` 维做点积：

```text
Q:           [B, H, T, Dh]
K^T:         [B, H, Dh, T]
scores:      [B, H, T, T]
weights:     [B, H, T, T]
head_out:    [B, H, T, Dh]
concat:      [B, T, H*Dh] = [B, T, D]
output proj: [B, T, D]
```

### 2.3 形状推导口诀

```text
最后两维做矩阵乘法，前面的维度做 batch 广播。

Q: [B, H, Tq, Dh]
K: [B, H, Tk, Dh]
Q @ K.transpose(-2, -1)
   [B, H, Tq, Dh] @ [B, H, Dh, Tk]
-> [B, H, Tq, Tk]

weights @ V
   [B, H, Tq, Tk] @ [B, H, Tk, Dh]
-> [B, H, Tq, Dh]
```

---

<a id="attn-3-scaled-dot-product"></a>

## 3. 点积注意力的完整计算过程

给定：

```text
Q: [B, H, Tq, Dh]
K: [B, H, Tk, Dh]
V: [B, H, Tk, Dh]
```

### 3.1 计算分数

$$
S=\frac{QK^T}{\sqrt{d_k}}
$$

形状：

```text
S: [B, H, Tq, Tk]
```

展开到元素：

$$
S_{b,h,i,j}
=
\frac{
\sum_{r=1}^{d_k}Q_{b,h,i,r}K_{b,h,j,r}
}{\sqrt{d_k}}
$$

### 3.2 加 Mask

Mask 的目标是把不允许读取的位置变成极小值，使 Softmax 后权重接近 0：

$$
S'_{b,h,i,j}=
\begin{cases}
S_{b,h,i,j}, & \text{allowed}(i,j)=1 \\
-\infty, & \text{allowed}(i,j)=0
\end{cases}
$$

实现里通常使用当前 dtype 可表示的很小负数：

```python
scores = scores.masked_fill(mask == 0, torch.finfo(scores.dtype).min)
```

前提是每个 Query 至少有一个允许读取的 Key。若一整行都被屏蔽，使用真正的 `-inf` 会令 Softmax 产生 `NaN`；使用有限的 `finfo.min` 则会错误地产生均匀分布。实践代码因此应显式拒绝全 Mask 行。

### 3.3 Softmax 得到权重

对最后一维 `Tk` 做 Softmax：

$$
A=\operatorname{softmax}(S',\operatorname{dim}=-1)
$$

形状：

```text
A: [B, H, Tq, Tk]
```

每一行归一化：

$$
\sum_{j=1}^{Tk}A_{b,h,i,j}=1
$$

### 3.4 对 Value 加权求和

$$
O=AV
$$

形状：

```text
A: [B, H, Tq, Tk]
V: [B, H, Tk, Dh]
O: [B, H, Tq, Dh]
```

元素形式：

$$
O_{b,h,i,r}
=
\sum_{j=1}^{Tk}A_{b,h,i,j}V_{b,h,j,r}
$$

### 3.5 PyTorch 最小实现

```python
import math
import torch
import torch.nn.functional as F

def scaled_dot_product_attention(q, k, v, attn_mask=None):
    """
    q: [B, H, Tq, Dh]
    k: [B, H, Tk, Dh]
    v: [B, H, Tk, Dh]
    attn_mask: 可广播到 [B, H, Tq, Tk]，True/1 表示允许注意
    """
    dk = q.size(-1)
    scores = q @ k.transpose(-2, -1) / math.sqrt(dk)  # [B,H,Tq,Tk]

    if attn_mask is not None:
        mask = attn_mask.to(dtype=torch.bool, device=scores.device)
        if not mask.any(dim=-1).all():
            raise ValueError("each query must attend to at least one key")
        scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)

    weights = F.softmax(scores, dim=-1)               # [B,H,Tq,Tk]
    output = weights @ v                              # [B,H,Tq,Dh]
    return output, weights
```

`softmax` 必须沿 `Tk` 维归一化，即每个 Query 对所有可读取 Key 的分布。

---

<a id="attn-4-sqrt-dk-scaling"></a>

## 4. 为什么缩放因子是 sqrt(d_k)

假设 `q` 和 `k` 的各维近似独立，均值为 0，方差为 1：

$$
q_r,k_r\sim(0,1)
$$

点积：

$$
s=q\cdot k=\sum_{r=1}^{d_k}q_rk_r
$$

因为：

$$
\mathbb{E}[q_rk_r]=0
$$

$$
\operatorname{Var}(q_rk_r)
=
\mathbb{E}[q_r^2]\mathbb{E}[k_r^2]
=1
$$

独立相加后：

$$
\operatorname{Var}(s)=d_k
$$

标准差：

$$
\operatorname{Std}(s)=\sqrt{d_k}
$$

若不缩放，`d_k` 越大，点积分数的幅度越大，Softmax 越容易饱和：

```text
分数差距过大 -> Softmax 接近 one-hot -> 梯度变小 -> 训练更不稳定
```

除以 `sqrt(d_k)` 后：

$$
\operatorname{Var}
\left(
\frac{s}{\sqrt{d_k}}
\right)
=1
$$

因此缩放不是为了改变最大值位置，而是为了控制分数尺度，让 Softmax 工作在更合适的数值范围内。

---

<a id="attn-5-token-dependency"></a>

## 5. Self-Attention 如何建立 Token 间依赖

对某一层、某一个头，输出位置 `i` 是所有位置 Value 的加权和：

$$
o_i=\sum_{j=1}^{T}\alpha_{ij}v_j
$$

权重：

$$
\alpha_{ij}
=
\operatorname{softmax}_j
\left(
\frac{q_i\cdot k_j}{\sqrt{d_k}}
\right)
$$

所以第 `i` 个 Token 的新表示不只来自自身，也来自所有被允许读取的 Token：

```text
旧 hidden_i
  -> q_i
  -> 和所有 k_j 匹配
  -> 用 alpha_ij 聚合所有 v_j
  -> 得到上下文化后的 hidden_i'
```

例子：

```text
句子: The animal did not cross the street because it was tired.
```

某层某头里，`it` 的 Query 可能对 `animal` 的 Key 给出较高分数，使 `it` 的输出混入 `animal` 的 Value 信息。经过多层堆叠，Token 表示会反复读取和改写上下文。

必须区分：

```text
Embedding 阶段: 同一个 Token ID 查到同一行向量。
Attention 之后: 同一个 Token 在不同上下文中得到不同 hidden state。
```

没有位置机制时，Self-Attention 本身只看内容相似性，不知道顺序。位置编码、RoPE 或相对位置偏置负责给注意力注入顺序信息。

---

<a id="attn-6-padding-causal-mask"></a>

## 6. Padding Mask 和 Causal Mask 的区别

### 6.1 Padding Mask

Padding Mask 用来屏蔽补齐位置。它解决的是 batch 内不同序列长度的问题：

```text
input_ids:
[[12, 31, 45,  0,  0],
 [18, 29, 33, 51, 72]]

attention_mask:
[[ 1,  1,  1,  0,  0],
 [ 1,  1,  1,  1,  1]]
```

如果 `1` 表示有效 Token，`0` 表示 PAD，则 Key 侧 mask 形状常写成：

```text
valid_tokens: [B, Tk]
key_mask:     [B, 1, 1, Tk]
```

它会广播到：

```text
scores:       [B, H, Tq, Tk]
```

含义：所有 Query 都不能读 PAD Key。

```python
valid_tokens = torch.tensor([
    [1, 1, 1, 0, 0],
    [1, 1, 1, 1, 1],
], dtype=torch.bool)                 # [B,Tk]

padding_mask = valid_tokens[:, None, None, :]  # [B,1,1,Tk]
```

### 6.2 Causal Mask

Causal Mask 用来屏蔽未来位置。它解决的是自回归预测不能偷看未来的问题。

对长度 `T=5`：

```text
causal mask, 1 表示允许注意:

[[1, 0, 0, 0, 0],
 [1, 1, 0, 0, 0],
 [1, 1, 1, 0, 0],
 [1, 1, 1, 1, 0],
 [1, 1, 1, 1, 1]]
```

形状常写成：

```text
causal_mask: [1, 1, Tq, Tk]
```

当 `Tq = Tk = T` 时：

```python
T = 5
causal_mask = torch.ones(T, T, dtype=torch.bool).tril()
causal_mask = causal_mask[None, None, :, :]  # [1,1,T,T]
```

### 6.3 两种 Mask 合并

Padding Mask 管“哪些 Token 是假的”，Causal Mask 管“哪些未来位置不能看”。

```text
combined_mask = padding_mask & causal_mask
```

形状：

```text
padding_mask: [B, 1, 1, T]
causal_mask:  [1, 1, T, T]
combined:     [B, 1, T, T]
scores:       [B, H, T, T]
```

---

<a id="attn-7-decoder-causal-mask"></a>

## 7. Decoder 为什么必须使用 Causal Mask

Decoder-only 语言模型训练目标是 Next Token Prediction：

$$
P(x_1,\ldots,x_T)=\prod_{t=1}^{T}P(x_t\mid x_{<t})
$$

训练时通常把整段序列并行送入模型：

```text
input:  [x1, x2, x3, x4]
label:  [x2, x3, x4, x5]
```

若没有 Causal Mask，位置 `t` 的 hidden state 可以直接读到 `x_{t+1}, x_{t+2}, ...`：

```text
预测 x4 时已经看过 x4 或未来 Token -> 训练泄漏
```

Causal Mask 强制：

$$
\alpha_{ij}=0,\quad j>i
$$

因此第 `i` 个位置只能依赖当前位置及历史位置：

```text
position i can attend to positions <= i
```

推理时自回归生成本来就是逐 Token 追加，模型自然没有未来 Token；训练时为了并行计算整段序列，必须显式加 Causal Mask 来模拟同样的信息边界。

Encoder-only 模型如 BERT 通常不使用 Causal Mask，因为它的目标允许双向上下文；但仍需要 Padding Mask 屏蔽 PAD。

---

<a id="attn-8-mha-split-parallel-concat"></a>

## 8. Multi-Head Attention 的拆分、并行计算与拼接

### 8.1 从单头到多头

Multi-Head Attention 不是顺序做 `H` 次注意力，而是把投影后的维度拆成 `H` 份并行计算。

设：

```text
X: [B, T, D]
H: head 数
Dh = D / H
```

线性投影：

$$
Q=XW_Q,\quad K=XW_K,\quad V=XW_V
$$

```text
Q,K,V: [B, T, D]
```

拆头：

```text
[B, T, D]
-> view as [B, T, H, Dh]
-> transpose to [B, H, T, Dh]
```

每个头：

$$
\operatorname{head}_h
=
\operatorname{Attention}(Q_h,K_h,V_h)
$$

拼接：

$$
O=\operatorname{Concat}(\operatorname{head}_1,\ldots,\operatorname{head}_H)W_O
$$

形状：

```text
head_out: [B, H, T, Dh]
transpose: [B, T, H, Dh]
concat:    [B, T, H*Dh] = [B, T, D]
W_O:       [D, D]
output:    [B, T, D]
```

### 8.2 PyTorch 形状代码

```python
import torch
from torch import nn

B, T, D, H = 2, 4, 8, 2
Dh = D // H
x = torch.randn(B, T, D)

q_proj = nn.Linear(D, D)
q_linear = q_proj(x)                         # [B,T,D]
q = q_linear.view(B, T, H, Dh).transpose(1, 2)

print(q_linear.shape)                        # torch.Size([2, 4, 8])
print(q.shape)                               # torch.Size([2, 2, 4, 4])
```

`transpose` 后的张量通常不连续，拼回 `[B,T,D]` 前常用：

```python
x = x.transpose(1, 2).contiguous().view(B, T, D)
```

或：

```python
x = x.transpose(1, 2).reshape(B, T, D)
```

### 8.3 参数量

标准 MHA 中：

```text
W_Q: [D, D]
W_K: [D, D]
W_V: [D, D]
W_O: [D, D]
```

忽略 bias：

$$
N_{MHA}=4D^2
$$

如果包含 bias：

$$
N_{MHA}=4D^2+4D
$$

头数改变时，若 `D` 不变，标准 MHA 的主要参数量基本不变；变化的是每个头的维度 `Dh`。

---

<a id="attn-9-mha-vs-single-head"></a>

## 9. 多头注意力相对单头注意力的作用

单头注意力只在一个表示子空间里计算匹配和聚合：

```text
one Q/K/V space -> one attention pattern -> one weighted sum
```

多头注意力把表示拆成多个子空间：

```text
head 1: 可能关注局部邻近
head 2: 可能关注长距离依赖
head 3: 可能关注语法或位置模式
...
```

更准确地说，多头提供了多个独立的投影和注意力分布：

$$
\operatorname{head}_h
=
\operatorname{softmax}
\left(
\frac{XW_Q^{(h)}(XW_K^{(h)})^T}{\sqrt{Dh}}
\right)
XW_V^{(h)}
$$

然后通过输出投影重新混合：

$$
O=\operatorname{Concat}(\operatorname{head}_1,\ldots,\operatorname{head}_H)W_O
$$

主要作用：

- 允许不同头学习不同的匹配关系和信息聚合方式。
- 在相同 `D` 下，把一个大注意力空间拆成多个较小子空间，提升表达的多样性。
- 输出投影 `W_O` 可以重新组合各头信息。

注意：更多头不必然更好。若 `D` 固定，`H` 越大则 `Dh` 越小，单个头的表达能力会下降；实际效果依赖模型规模、训练数据和任务。

---

<a id="attn-10-attention-not-causality"></a>

## 10. 注意力权重不等同于完整因果解释

注意力权重表示在某一层、某一头、某个 Query 位置上，Value 被加权求和时的系数：

$$
o_i=\sum_j\alpha_{ij}v_j
$$

但它不等同于完整因果解释，原因至少有四个：

- Value 向量本身已经是前面层计算后的结果，可能混合了其他 Token 的信息。
- 后续还有输出投影、残差连接、归一化、FFN 和更多层，会继续改变信息流。
- 多个头之间会被 `W_O` 重新混合，单个头的高权重不代表最终输出主要由它决定。
- 高注意力权重表示“被读取得多”，不等于“对最终 logits 或 loss 的因果贡献最大”。

更严谨的分析通常需要干预或梯度类方法，例如：

```text
ablation: 移除某个头/某个 Token 信息后观察输出变化
activation patching: 替换中间激活观察因果效应
gradient/attribution: 计算输出对输入或中间状态的敏感性
```

因此可以说：

```text
attention weights 是局部信息聚合权重；
不是完整、全局、因果的模型解释。
```

---

<a id="attn-11-complexity"></a>

## 11. 标准 Attention 的时间和空间复杂度

设：

```text
B: batch size
T: 序列长度
D: hidden size
H: head 数
Dh = D / H
```

### 11.1 QKV 和输出投影

四个线性层：

```text
Q, K, V, O projection
```

每个约为：

$$
O(BTD^2)
$$

合计：

$$
O(BTD^2)
$$

常数约为 4。

### 11.2 注意力分数和聚合

每个头计算：

```text
QK^T:     [T,Dh] @ [Dh,T] -> [T,T]
weights V:[T,T] @ [T,Dh] -> [T,Dh]
```

所有头合计：

$$
O(BHT^2Dh)=O(BT^2D)
$$

所以标准 MHA 的主要时间复杂度：

$$
O(BTD^2+BT^2D)
$$

当 `T` 很长时，`BT^2D` 是 Attention 的核心瓶颈。

### 11.3 空间复杂度

注意力分数和权重的形状是：

```text
scores:  [B, H, T, T]
weights: [B, H, T, T]
```

因此标准实现的注意力矩阵空间：

$$
O(BHT^2)
$$

`Q,K,V` 和输出激活为：

$$
O(BTD)
$$

训练还需要保存中间激活用于反向传播，实际显存通常高于只看前向张量的估算。

### 11.4 序列长度翻倍的影响

若 `B,H,D` 固定，序列长度从 `T` 变成 `2T`：

```text
QKV 投影: 约 2 倍
注意力矩阵: 约 4 倍
QK^T 与 weights@V: 约 4 倍
KV Cache 长度: 约 2 倍
```

这是长上下文模型需要稀疏注意力、FlashAttention、MQA/GQA、分块或缓存优化的重要原因。FlashAttention 通过分块计算避免把完整注意力矩阵写回显存，主要降低中间显存占用和显存读写；精确全注意力的算术复杂度仍是 $O(T^2)$。

---

<a id="attn-12-practice"></a>

## 12. 实践任务

以下代码默认使用 PyTorch，先在 CPU 上跑通形状和数值，再迁移到 GPU。

安装依赖：

```bash
python3 -m pip install torch
```

<a id="attn-practice-1-scaled-dot-product"></a>

### 实践 1：手写 Scaled Dot-Product Attention

```python
import math
import torch
import torch.nn.functional as F

def scaled_dot_product_attention(q, k, v, attn_mask=None):
    """
    q: [B,H,Tq,Dh]
    k: [B,H,Tk,Dh]
    v: [B,H,Tk,Dh]
    attn_mask: None 或可广播到 [B,H,Tq,Tk]，True 表示允许
    """
    dk = q.size(-1)
    scores = q @ k.transpose(-2, -1) / math.sqrt(dk)

    if attn_mask is not None:
        attn_mask = attn_mask.to(dtype=torch.bool, device=scores.device)
        if not attn_mask.any(dim=-1).all():
            raise ValueError("each query must attend to at least one key")
        scores = scores.masked_fill(
            ~attn_mask,
            torch.finfo(scores.dtype).min,
        )

    weights = F.softmax(scores, dim=-1)
    output = weights @ v
    return output, weights

B, H, T, Dh = 2, 3, 4, 5
q = torch.randn(B, H, T, Dh)
k = torch.randn(B, H, T, Dh)
v = torch.randn(B, H, T, Dh)

output, weights = scaled_dot_product_attention(q, k, v)
assert output.shape == (B, H, T, Dh)
assert weights.shape == (B, H, T, T)
torch.testing.assert_close(weights.sum(dim=-1), torch.ones(B, H, T))
```

必须能解释：

```text
scores 的最后一维是 Key 位置
softmax(dim=-1) 让每个 Query 对所有 Key 的权重和为 1
output 的每个位置是 Value 的加权和
```

<a id="attn-practice-2-masks"></a>

### 实践 2：手写 Padding Mask 和 Causal Mask

Padding Mask：

```python
def make_padding_mask(attention_mask):
    """
    attention_mask: [B,T]，1/True 表示有效 Token
    return: [B,1,1,T]
    """
    return attention_mask.to(torch.bool)[:, None, None, :]

attention_mask = torch.tensor([
    [1, 1, 1, 0],
    [1, 1, 1, 1],
])
padding_mask = make_padding_mask(attention_mask)
assert padding_mask.shape == (2, 1, 1, 4)
```

Causal Mask：

```python
def make_causal_mask(
    query_len, key_len=None, query_start=None, device=None
):
    """
    用于 Self-Attention。默认假设 Query 对应 Key 序列末尾。
    return: [1,1,query_len,key_len]，True 表示允许
    """
    if key_len is None:
        key_len = query_len
    if query_start is None:
        query_start = key_len - query_len
    if query_start < 0 or query_start + query_len > key_len:
        raise ValueError("query positions must lie inside key positions")

    query_positions = (
        query_start + torch.arange(query_len, device=device)
    )[:, None]
    key_positions = torch.arange(key_len, device=device)[None, :]
    return (key_positions <= query_positions)[None, None, :, :]

causal_mask = make_causal_mask(4)
print(causal_mask[0, 0].int())

# KV Cache：唯一 Query 位于位置 3，可以读取位置 0..3。
cached_mask = make_causal_mask(query_len=1, key_len=4)
assert cached_mask[0, 0, 0].tolist() == [True, True, True, True]
```

若 Query 不是 Key 序列末尾的连续片段，必须显式传入其起始绝对位置 `query_start`。Cross-Attention 的 Query 与 Key 来自不同序列，不能直接套用这个 Self-Attention 因果位置关系。

合并：

```python
combined_mask = padding_mask & causal_mask
assert combined_mask.shape == (2, 1, 4, 4)
```

检查被 mask 的位置：

```python
B, H, T, Dh = 2, 1, 4, 3
q = torch.randn(B, H, T, Dh)
k = torch.randn(B, H, T, Dh)
v = torch.randn(B, H, T, Dh)

_, weights = scaled_dot_product_attention(q, k, v, combined_mask)
assert torch.all(weights[0, 0, :, 3] == 0)  # 第一个样本的 PAD key 被屏蔽
assert torch.all(weights[0, 0].triu(diagonal=1) == 0)  # 未来位置被屏蔽
```

<a id="attn-practice-3-manual-mha"></a>

### 实践 3：手写 Multi-Head Attention，并标注关键张量形状

```python
import torch
from torch import nn

class ManualMultiHeadAttention(nn.Module):
    def __init__(self, embed_dim, num_heads, bias=True):
        super().__init__()
        if embed_dim % num_heads != 0:
            raise ValueError("embed_dim must be divisible by num_heads")

        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads

        self.q_proj = nn.Linear(embed_dim, embed_dim, bias=bias)
        self.k_proj = nn.Linear(embed_dim, embed_dim, bias=bias)
        self.v_proj = nn.Linear(embed_dim, embed_dim, bias=bias)
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=bias)

    def split_heads(self, x):
        B, T, D = x.shape
        x = x.view(B, T, self.num_heads, self.head_dim)
        return x.transpose(1, 2)  # [B,H,T,Dh]

    def merge_heads(self, x):
        B, H, T, Dh = x.shape
        x = x.transpose(1, 2).contiguous()  # [B,T,H,Dh]
        return x.view(B, T, H * Dh)         # [B,T,D]

    def forward(self, x, attn_mask=None, return_weights=False):
        """
        x: [B,T,D]
        attn_mask: None 或可广播到 [B,H,T,T]
        """
        q = self.split_heads(self.q_proj(x))  # [B,H,T,Dh]
        k = self.split_heads(self.k_proj(x))  # [B,H,T,Dh]
        v = self.split_heads(self.v_proj(x))  # [B,H,T,Dh]

        head_out, weights = scaled_dot_product_attention(
            q, k, v, attn_mask
        )                                     # [B,H,T,Dh], [B,H,T,T]
        concat = self.merge_heads(head_out)   # [B,T,D]
        output = self.out_proj(concat)        # [B,T,D]

        if return_weights:
            return output, weights
        return output

B, T, D, H = 2, 4, 8, 2
x = torch.randn(B, T, D)
module = ManualMultiHeadAttention(D, H)
output, weights = module(x, return_weights=True)

assert output.shape == (B, T, D)
assert weights.shape == (B, H, T, T)
```

必须能从代码里指出：

```text
q_proj/k_proj/v_proj: [B,T,D] -> [B,T,D]
split_heads:          [B,T,D] -> [B,H,T,Dh]
attention:            [B,H,T,Dh] -> [B,H,T,Dh]
merge_heads:          [B,H,T,Dh] -> [B,T,D]
out_proj:             [B,T,D] -> [B,T,D]
```

<a id="attn-practice-4-compare-torch"></a>

### 实践 4：与 torch.nn.MultiheadAttention 的输出对照测试

`torch.nn.MultiheadAttention` 默认把 `Q,K,V` 的投影权重合在一个 `in_proj_weight` 里。为了对照，把手写模块的参数复制进去。

```python
import torch
from torch import nn

torch.manual_seed(42)
B, T, D, H = 2, 4, 8, 2
x = torch.randn(B, T, D)

manual = ManualMultiHeadAttention(D, H, bias=True)
torch_mha = nn.MultiheadAttention(
    embed_dim=D,
    num_heads=H,
    dropout=0.0,
    bias=True,
    batch_first=True,
)

with torch.no_grad():
    torch_mha.in_proj_weight.copy_(
        torch.cat(
            [
                manual.q_proj.weight,
                manual.k_proj.weight,
                manual.v_proj.weight,
            ],
            dim=0,
        )
    )
    torch_mha.in_proj_bias.copy_(
        torch.cat(
            [
                manual.q_proj.bias,
                manual.k_proj.bias,
                manual.v_proj.bias,
            ],
            dim=0,
        )
    )
    torch_mha.out_proj.weight.copy_(manual.out_proj.weight)
    torch_mha.out_proj.bias.copy_(manual.out_proj.bias)

manual_out, manual_weights = manual(x, return_weights=True)
torch_out, torch_weights = torch_mha(
    x,
    x,
    x,
    need_weights=True,
    average_attn_weights=False,
)

torch.testing.assert_close(manual_out, torch_out, atol=1e-6, rtol=1e-5)
torch.testing.assert_close(
    manual_weights,
    torch_weights,
    atol=1e-6,
    rtol=1e-5,
)
```

对照时要固定：

```text
dropout=0.0
batch_first=True
相同权重和 bias
相同 mask 语义
average_attn_weights=False
```

若带 Causal Mask，必须先对齐具体 API 的布尔语义：

```text
本文手写函数：                         True = 允许注意
torch.nn.functional.scaled_dot_product_attention：True = 允许注意
torch.nn.MultiheadAttention：           True = 禁止注意
```

因此把本文二维 `allowed_mask` 传给 `nn.MultiheadAttention` 前需要取反：

```python
allowed_mask = make_causal_mask(T)[0, 0]  # [T,T]，True = 允许
torch_mha_mask = ~allowed_mask             # [T,T]，True = 禁止
```

浮点加性 Mask 通常用 `0` 表示保留、负无穷表示禁止。无论使用哪个接口，都应以当前 PyTorch 文档为准，并用小矩阵验证方向。

<a id="attn-practice-5-manual-matrix"></a>

### 实践 5：用小矩阵人工计算一次完整注意力

令：

$$
Q=
\begin{bmatrix}
1 & 0\\
0 & 1
\end{bmatrix},
\quad
K=
\begin{bmatrix}
1 & 0\\
1 & 1
\end{bmatrix},
\quad
V=
\begin{bmatrix}
1 & 2\\
3 & 4
\end{bmatrix}
$$

这里 `T=2,d_k=2`。

第一步：

$$
QK^T=
\begin{bmatrix}
1 & 1\\
0 & 1
\end{bmatrix}
$$

第二步缩放：

$$
S=\frac{QK^T}{\sqrt{2}}
=
\begin{bmatrix}
0.7071 & 0.7071\\
0 & 0.7071
\end{bmatrix}
$$

第三步逐行 Softmax：

$$
\operatorname{softmax}([0.7071,0.7071])=[0.5,0.5]
$$

$$
\operatorname{softmax}([0,0.7071])
\approx[0.3302,0.6698]
$$

所以：

$$
A\approx
\begin{bmatrix}
0.5000 & 0.5000\\
0.3302 & 0.6698
\end{bmatrix}
$$

第四步乘以 `V`：

$$
O=AV
\approx
\begin{bmatrix}
2.0000 & 3.0000\\
2.3395 & 3.3395
\end{bmatrix}
$$

用 PyTorch 验证：

```python
import math
import torch
import torch.nn.functional as F

Q = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
K = torch.tensor([[1.0, 0.0], [1.0, 1.0]])
V = torch.tensor([[1.0, 2.0], [3.0, 4.0]])

scores = Q @ K.T / math.sqrt(2)
weights = F.softmax(scores, dim=-1)
output = weights @ V

print(scores)
print(weights)
print(output)
```

手算时每一行都要单独做 Softmax，不能对整个矩阵一起归一化。

---

## 13. 本章验收

- [ ] 能写出 `Attention(Q,K,V)=softmax(QK^T/sqrt(d_k))V` 并解释每一项。
- [ ] 能区分 `Q,K,V` 的来源、形状和语义。
- [ ] 能从 `[B,T,D]` 推导到 `[B,H,T,Dh]`、`[B,H,T,T]`、`[B,T,D]`。
- [ ] 能解释缩放因子 `sqrt(d_k)` 与点积方差的关系。
- [ ] 能说明 Self-Attention 如何让每个 Token 聚合其他 Token 信息。
- [ ] 能分别手写 Padding Mask、Causal Mask，并解释二者用途。
- [ ] 能说明 Decoder 训练时不用 Causal Mask 会造成未来信息泄漏。
- [ ] 能手写 MHA 的投影、拆头、注意力、拼接和输出投影。
- [ ] 能说明多头注意力提供多个投影子空间和注意力分布。
- [ ] 能解释注意力权重为什么不是完整因果解释。
- [ ] 能推导标准 Attention 的时间复杂度 `O(BTD^2 + BT^2D)` 和注意力矩阵空间 `O(BHT^2)`。

[返回学习列表](学习列表.md#learning-list-self-attention-mha)
