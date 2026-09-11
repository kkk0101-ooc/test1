# 五、Transformer Block 与模型架构

[返回学习列表](学习列表.md#learning-list-transformer-block-architecture)

目标：理解一个 Transformer Block 内部怎样组合 Attention、FFN、残差连接和归一化，并能区分 Encoder-only、Decoder-only、Encoder-Decoder 三类架构及常见位置编码方式。

统一记号：

```text
B: batch size
T: 序列长度
V: 词表大小
D: hidden size / d_model
H: 注意力头数
Dh: 每个头维度，Dh = D / H
Hkv: KV Head 数；标准 MHA 中 Hkv = H，GQA/MQA 中 Hkv < H
Dff: FFN 中间层维度，通常约为 4D，SwiGLU 中常用其他比例
L: Transformer Block 层数

input_ids: [B, T]
hidden:    [B, T, D]
logits:    [B, T, V]
```

一个 Decoder-only Block 的常见 Pre-Norm 结构：

```text
x
-> x + CausalSelfAttention(Norm(x))
-> y + FFN(Norm(y))
-> output
```

公式：

$$
u=x+\operatorname{MHA}(\operatorname{Norm}(x))
$$

$$
y=u+\operatorname{FFN}(\operatorname{Norm}(u))
$$

## 知识点导航

- [1. Attention、FFN、残差连接和归一化的组合方式](#block-1-attention-ffn-residual-norm)
- [2. 残差连接为什么有助于深层网络训练](#block-2-residual-training)
- [3. FFN 在每个 Token 位置上的计算方式](#block-3-ffn-per-token)
- [4. GELU、SwiGLU 等 FFN 激活与门控结构](#block-4-gelu-swiglu)
- [5. LayerNorm、RMSNorm 的位置与作用](#block-5-layernorm-rmsnorm)
- [6. Pre-Norm 和 Post-Norm 的结构差异](#block-6-prenorm-postnorm)
- [7. Pre-Norm 通常更容易训练的原因](#block-7-prenorm-easier)
- [8. Transformer 架构类别](#block-8-architecture-types)
- [9. 三类架构适合的任务形式](#block-9-task-forms)
- [10. Decoder-only Transformer 的完整计算流程](#block-10-decoder-only-flow)
- [11. 自回归模型为何只能使用当前及历史 Token](#block-11-autoregressive-history)
- [12. Cross-Attention 与 Self-Attention 的区别](#block-12-cross-vs-self-attention)
- [13. 绝对位置编码的基本思想](#block-13-absolute-position)
- [14. RoPE 的核心思想及相对位置信息](#block-14-rope-relative-position)
- [15. RoPE 为什么应用于 Q、K 而不是 V](#block-15-rope-qk-not-v)
- [16. ALiBi、位置插值等长上下文位置方法](#block-16-long-context-position)
- [17. 完整实践任务](#block-17-practice)

---

<a id="block-1-attention-ffn-residual-norm"></a>

## 1. Attention、FFN、残差连接和归一化的组合方式

Transformer Block 的两个核心子层：

```text
Attention: 在 Token 维度上混合信息
FFN/MLP:   在每个 Token 位置上独立变换通道特征
```

每个子层外面通常包一层残差连接和归一化：

```text
Residual: x + SubLayer(...)
Norm:     LayerNorm 或 RMSNorm
```

### 1.1 Pre-Norm Block

现代 LLM 常用 Pre-Norm：

$$
u=x+\operatorname{Attention}(\operatorname{Norm}(x))
$$

$$
y=u+\operatorname{FFN}(\operatorname{Norm}(u))
$$

形状：

```text
x:       [B, T, D]
Norm(x): [B, T, D]
Attn:    [B, T, D]
u:       [B, T, D]
Norm(u): [B, T, D]
FFN:     [B, T, D]
y:       [B, T, D]
```

### 1.2 Post-Norm Block

原始 Transformer 论文使用 Post-Norm：

$$
u=\operatorname{Norm}(x+\operatorname{Attention}(x))
$$

$$
y=\operatorname{Norm}(u+\operatorname{FFN}(u))
$$

对比：

```text
Pre-Norm:  先 Norm，再子层，再残差加回
Post-Norm: 先子层，再残差加回，再 Norm
```

### 1.3 信息混合位置

Attention 和 FFN 的分工：

```text
Attention:
  输入 [B,T,D]
  输出位置 i 可以读取位置 j 的信息
  负责 token mixing

FFN:
  输入 [B,T,D]
  每个位置独立使用同一组 MLP 参数
  负责 channel mixing
```

一个 Block 内部：

```text
Self-Attention 让每个 Token 看上下文
FFN 对每个 Token 的上下文化表示做非线性变换
Residual 保留原表示并提供梯度通路
Norm 控制激活尺度，稳定训练
```

---

<a id="block-2-residual-training"></a>

## 2. 残差连接为什么有助于深层网络训练

没有残差时，一层可写成：

$$
y=F(x)
$$

有残差时：

$$
y=x+F(x)
$$

反向传播的雅可比为：

$$
\frac{\partial y}{\partial x}
=
I+\frac{\partial F(x)}{\partial x}
$$

所以梯度中始终有一条近似恒等路径：

$$
\frac{\partial \mathcal{L}}{\partial x}
=
\frac{\partial \mathcal{L}}{\partial y}
\left(I+\frac{\partial F}{\partial x}\right)
$$

直观含义：

```text
没有残差: 梯度必须连续穿过每个非线性子层
有残差:   梯度可以沿 identity path 更直接地传回浅层
```

残差还让每个子层只需要学习对当前表示的修正量：

$$
F(x)=y-x
$$

而不是从零重新生成完整输出。这对深层网络尤其重要，因为每层可以在已有表示基础上小步更新。

注意：残差连接不能单独解决所有训练问题。深层 Transformer 仍需要合适的归一化、初始化、学习率、warmup、梯度裁剪和数值精度设置。

---

<a id="block-3-ffn-per-token"></a>

## 3. FFN 在每个 Token 位置上的计算方式

Transformer FFN 不是在序列维度上卷积或循环，而是对每个 Token 位置独立使用同一组 MLP 参数。

对单个位置：

$$
\operatorname{FFN}(x_t)
=
\phi(x_tW_1+b_1)W_2+b_2
$$

形状：

```text
x_t: [D]
W_1: [D, Dff]
b_1: [Dff]
W_2: [Dff, D]
b_2: [D]
```

这里统一把 $x_t$ 写成行向量，因此数学记号使用 $x_tW_1$。对应到 PyTorch，`nn.Linear(D, Dff).weight` 的实际存储形状是 `[Dff,D]`，前向内部等价于 $x_tW_1+b_1$，其中数学上的 $W_1$ 是该存储矩阵的转置。

对整个 batch：

```text
X:        [B, T, D]
Linear 1: [B, T, Dff]
Act:      [B, T, Dff]
Linear 2: [B, T, D]
```

第 `t` 个位置的输出只直接依赖第 `t` 个位置的输入：

$$
y_{b,t,:}=\operatorname{FFN}(x_{b,t,:})
$$

不同 Token 间的信息交换发生在 Attention 中，不发生在标准 FFN 中：

```text
Attention: [B,T,D] 中的 T 维相互读取
FFN:       每个 t 独立处理，只混合 D 维通道
```

参数量：

$$
N_{FFN}=D\times Dff+Dff + Dff\times D+D
$$

忽略 bias：

$$
N_{FFN}\approx 2DDff
$$

若 `Dff=4D`：

$$
N_{FFN}\approx 8D^2
$$

这通常比标准 MHA 的 `4D^2` 参数更多。

---

<a id="block-4-gelu-swiglu"></a>

## 4. GELU、SwiGLU 等 FFN 激活与门控结构

### 4.1 ReLU 与 GELU FFN

ReLU FFN：

$$
\operatorname{FFN}(x)=\operatorname{ReLU}(xW_1+b_1)W_2+b_2
$$

GELU FFN：

$$
\operatorname{FFN}(x)=\operatorname{GELU}(xW_1+b_1)W_2+b_2
$$

GELU 的定义：

$$
\operatorname{GELU}(x)=x\Phi(x)
$$

其中 `Phi` 是标准正态分布的累积分布函数。常用近似：

$$
\operatorname{GELU}(x)\approx
0.5x\left(
1+\tanh\left(\sqrt{\frac{2}{\pi}}(x+0.044715x^3)\right)
\right)
$$

GELU 相比 ReLU 更平滑，并允许负值区域保留小的连续输出。

### 4.2 SwiGLU

SwiGLU 是门控 FFN。常见写法：

$$
\operatorname{SwiGLU}(x)
=
\left(\operatorname{SiLU}(xW_g)\odot xW_u\right)W_d
$$

其中：

$$
\operatorname{SiLU}(z)=z\sigma(z)
$$

形状：

```text
x:        [B, T, D]
gate:     xW_g -> [B, T, Dff]
up:       xW_u -> [B, T, Dff]
hidden:   SiLU(gate) * up -> [B, T, Dff]
down:     hidden W_d -> [B, T, D]
```

忽略 bias 时参数量：

$$
N_{SwiGLU}\approx 3DDff
$$

因为有 `W_g,W_u,W_d` 三个矩阵。为了让参数量接近普通 `4D` FFN，实际模型常把 SwiGLU 的 `Dff` 设得小于 `4D`。

PyTorch 形式：

```python
class SwiGLUFeedForward(nn.Module):
    def __init__(self, embed_dim, ffn_dim):
        super().__init__()
        self.gate_proj = nn.Linear(embed_dim, ffn_dim, bias=False)
        self.up_proj = nn.Linear(embed_dim, ffn_dim, bias=False)
        self.down_proj = nn.Linear(ffn_dim, embed_dim, bias=False)

    def forward(self, x):
        gate = torch.nn.functional.silu(self.gate_proj(x))
        up = self.up_proj(x)
        return self.down_proj(gate * up)
```

门控的直观作用：

```text
up 分支提供候选特征
gate 分支控制哪些通道通过
逐元素乘法让 FFN 具备更强的通道选择能力
```

---

<a id="block-5-layernorm-rmsnorm"></a>

## 5. LayerNorm、RMSNorm 的位置与作用

归一化通常沿 hidden 维度 `D` 计算，对每个样本、每个 Token 独立进行。

### 5.1 LayerNorm

对 `x_{b,t,:}`：

$$
\mu_{b,t}=\frac{1}{D}\sum_{r=1}^{D}x_{b,t,r}
$$

$$
\sigma^2_{b,t}=\frac{1}{D}\sum_{r=1}^{D}(x_{b,t,r}-\mu_{b,t})^2
$$

$$
\operatorname{LayerNorm}(x_{b,t,r})
=
\gamma_r
\frac{x_{b,t,r}-\mu_{b,t}}{\sqrt{\sigma^2_{b,t}+\epsilon}}
+\beta_r
$$

形状：

```text
x:      [B, T, D]
gamma:  [D]
beta:   [D]
output: [B, T, D]
```

LayerNorm 不沿 batch 维统计，因此不像 BatchNorm 那样依赖 batch 内样本分布。

### 5.2 RMSNorm

RMSNorm 不减均值，只按均方根缩放：

$$
\operatorname{RMS}(x_{b,t,:})
=
\sqrt{
\frac{1}{D}\sum_{r=1}^{D}x_{b,t,r}^2+\epsilon
}
$$

$$
\operatorname{RMSNorm}(x_{b,t,r})
=
\gamma_r\frac{x_{b,t,r}}{\operatorname{RMS}(x_{b,t,:})}
$$

形状同样是：

```text
x:      [B, T, D]
gamma:  [D]
output: [B, T, D]
```

RMSNorm 少了均值中心化和通常的 bias 项，计算更简单，现代 LLM 中很常见。

### 5.3 Norm 在 Block 中的作用

归一化主要控制激活尺度：

```text
限制每层输入分布漂移
减少过大激活进入 Attention 或 FFN
让优化器更容易使用稳定学习率
```

Pre-Norm 中，Norm 放在子层输入前：

```text
Norm(x) -> Attention/FFN -> Residual Add
```

Post-Norm 中，Norm 放在残差加法后：

```text
Attention/FFN -> Residual Add -> Norm
```

---

<a id="block-6-prenorm-postnorm"></a>

## 6. Pre-Norm 和 Post-Norm 的结构差异

### 6.1 Pre-Norm

$$
x_{l+1}=x_l+F_l(\operatorname{Norm}(x_l))
$$

两子层版本：

$$
u_l=x_l+\operatorname{MHA}(\operatorname{Norm}(x_l))
$$

$$
x_{l+1}=u_l+\operatorname{FFN}(\operatorname{Norm}(u_l))
$$

特点：

```text
残差主路径更接近 identity
子层输入被归一化
深层训练通常更稳定
最后常在所有 block 后再加一个 final_norm
```

### 6.2 Post-Norm

$$
x_{l+1}=\operatorname{Norm}(x_l+F_l(x_l))
$$

两子层版本：

$$
u_l=\operatorname{Norm}(x_l+\operatorname{MHA}(x_l))
$$

$$
x_{l+1}=\operatorname{Norm}(u_l+\operatorname{FFN}(u_l))
$$

特点：

```text
每个子层输出立刻被 Norm 控制尺度
原始 Transformer 使用这种结构
较深模型中更依赖 warmup、初始化和其他稳定化技巧
```

### 6.3 结构图

```text
Pre-Norm:
x -> Norm -> SubLayer -> + -> out
|                      ^
+----------------------+

Post-Norm:
x -> SubLayer -> + -> Norm -> out
|              ^
+--------------+
```

同一个 `SubLayer` 可以是 Self-Attention，也可以是 FFN。

---

<a id="block-7-prenorm-easier"></a>

## 7. Pre-Norm 通常更容易训练的原因

Pre-Norm 的单层形式：

$$
x_{l+1}=x_l+F_l(\operatorname{Norm}(x_l))
$$

如果忽略子层对梯度的复杂影响，残差主路径让梯度可以更直接地从深层传回浅层：

$$
\frac{\partial x_{l+1}}{\partial x_l}
=
I+
\frac{\partial F_l}{\partial \operatorname{Norm}(x_l)}
\frac{\partial \operatorname{Norm}(x_l)}{\partial x_l}
$$

其中 `I` 对应恒等残差路径。

Post-Norm：

$$
x_{l+1}=\operatorname{Norm}(x_l+F_l(x_l))
$$

梯度必须经过每层的 Norm：

$$
\frac{\partial x_{l+1}}{\partial x_l}
=
\frac{\partial \operatorname{Norm}}{\partial z_l}
\left(I+\frac{\partial F_l}{\partial x_l}\right)
$$

当层数很深时，连续穿过许多 Norm 和子层会让梯度传播更敏感。

简化结论：

```text
Pre-Norm:  更稳定，适合很深的 Transformer，现代 LLM 常用
Post-Norm: 原始结构，浅层或配合稳定化技巧也可训练
```

边界：Pre-Norm 不是无条件更好。不同模型还会使用残差缩放、特殊初始化、DeepNorm、Sandwich Norm 等方法改变训练稳定性和最终效果。

---

<a id="block-8-architecture-types"></a>

## 8. Transformer 架构类别

### 8.1 Encoder-only

Encoder-only 使用双向 Self-Attention：

```text
每个位置可以看左侧和右侧上下文
通常不使用 Causal Mask
仍需要 Padding Mask
```

流程：

```text
input_ids -> embedding + position
-> N 个 Encoder Block
-> 每个位置的上下文化表示
-> 分类头、序列标注头、句向量池化或 MLM 头
```

典型任务：

```text
文本分类
语义匹配
命名实体识别
抽取式问答
Embedding / rerank
Masked Language Modeling
```

### 8.2 Decoder-only

Decoder-only 使用 Causal Self-Attention：

```text
每个位置只能看自己和历史位置
用于自回归 next token prediction
```

流程：

```text
input_ids -> embedding + position
-> N 个 Decoder Block
-> final norm
-> LM head
-> logits [B,T,V]
```

典型任务：

```text
续写
对话
代码生成
工具调用文本生成
通用 next token prediction
```

### 8.3 Encoder-Decoder

Encoder-Decoder 包含两个部分：

```text
Encoder: 双向 Self-Attention 编码输入
Decoder: Causal Self-Attention 生成输出
Decoder Cross-Attention: 用 Q 读取 Encoder 的 K,V
```

Decoder Block 常见结构：

```text
Causal Self-Attention
Cross-Attention
FFN
```

典型任务：

```text
机器翻译
摘要
输入输出结构差异明显的 seq2seq 任务
语音识别文本解码等多模态编码到文本解码任务
```

---

<a id="block-9-task-forms"></a>

## 9. 三类架构各自适合的任务形式

| 架构 | 注意力边界 | 输出形式 | 适合任务 |
|---|---|---|---|
| Encoder-only | 双向上下文 | 整句或每 Token 表示 | 分类、匹配、抽取、Embedding |
| Decoder-only | 只能看历史 | 逐 Token 生成 | 语言模型、对话、代码生成 |
| Encoder-Decoder | 输入双向编码，输出因果解码 | 条件生成 | 翻译、摘要、seq2seq |

### 9.1 Encoder-only 的核心优势

Encoder-only 在每一层都能同时看左右文：

$$
h_t=f(x_1,\ldots,x_T)
$$

适合需要完整理解输入的任务，但不能直接按自回归方式生成长文本。若要生成，通常需要额外设计解码过程。

### 9.2 Decoder-only 的核心优势

Decoder-only 对联合概率建模：

$$
P(x_1,\ldots,x_T)=\prod_{t=1}^{T}P(x_t\mid x_{<t})
$$

训练目标和生成过程一致，都是 next token prediction，因此适合统一成“给上下文，预测下一个 Token”的任务格式。

### 9.3 Encoder-Decoder 的核心优势

Encoder-Decoder 显式区分输入序列和输出序列：

$$
P(y_1,\ldots,y_M\mid x_1,\ldots,x_T)
=
\prod_{m=1}^{M}P(y_m\mid y_{<m},x_{1:T})
$$

当输入和输出长度、语言或模态差异很大时，这种结构更自然。

---

<a id="block-10-decoder-only-flow"></a>

## 10. Decoder-only Transformer 的完整计算流程

以 next token prediction 为例：

```text
raw text
-> tokenizer
-> input_ids [B,T]
-> token embedding [B,T,D]
-> position information [B,T,D] 或作用在 Q,K 上
-> L 个 Decoder Block
-> final norm [B,T,D]
-> LM head [B,T,V]
-> logits
-> shift labels
-> cross entropy loss
```

### 10.1 训练时的标签右移

给定序列：

```text
tokens: [x1, x2, x3, x4, x5]
```

常见训练对齐：

```text
input:  [x1, x2, x3, x4]
label:  [x2, x3, x4, x5]
```

模型在位置 `t` 输出的 logits 用来预测下一个 Token：

$$
\operatorname{logits}_{b,t,:}
\rightarrow
\operatorname{target}_{b,t}=x_{b,t+1}
$$

形状：

```text
logits: [B, T, V]
labels: [B, T]
loss:   CrossEntropy(logits.reshape(B*T,V), labels.reshape(B*T))
```

### 10.2 Block 内部流程

第 `l` 层：

```text
h_l: [B,T,D]
mask: causal mask [1,1,T,T]

a_l = CausalSelfAttention(Norm(h_l), mask)  # [B,T,D]
u_l = h_l + a_l                             # [B,T,D]
m_l = FFN(Norm(u_l))                        # [B,T,D]
h_{l+1} = u_l + m_l                         # [B,T,D]
```

最后：

```text
h_L:       [B,T,D]
final_norm:[B,T,D]
lm_head:   [B,T,V]
```

若输入 embedding 和输出 LM head 权重共享：

```text
token_embedding.weight: [V,D]
lm_head.weight:         [V,D]
```

参数可以指向同一个矩阵，以减少参数量并改善输入输出词表表示的一致性。

---

<a id="block-11-autoregressive-history"></a>

## 11. 自回归模型为何只能使用当前及历史 Token

自回归语言模型的概率分解：

$$
P(x_{1:T})=\prod_{t=1}^{T}P(x_t\mid x_{<t})
$$

训练时预测 `x_{t+1}`：

$$
P(x_{t+1}\mid x_{\le t})
$$

因此位置 `t` 的 hidden state 只能依赖：

```text
x_1, x_2, ..., x_t
```

不能依赖：

```text
x_{t+1}, x_{t+2}, ...
```

否则训练时会发生未来信息泄漏：

```text
模型在预测下一个 Token 前已经看到了答案
```

Causal Mask 的数学约束：

$$
\alpha_{ij}=0,\quad j>i
$$

其中 `i` 是 Query 位置，`j` 是 Key/Value 位置。

推理时生成循环：

```text
prefix -> logits at last position -> sample next token
append next token -> repeat
```

生成第 `t+1` 个 Token 时，未来 Token 尚不存在，因此训练时必须用 Causal Mask 让并行前向计算遵守同样的信息边界。

---

<a id="block-12-cross-vs-self-attention"></a>

## 12. Cross-Attention 与 Self-Attention 的区别

Self-Attention：

```text
Q, K, V 来自同一序列
```

公式：

$$
Q=XW_Q,\quad K=XW_K,\quad V=XW_V
$$

形状：

```text
X: [B,T,D]
Q,K,V: [B,H,T,Dh]
scores: [B,H,T,T]
```

Cross-Attention：

```text
Q 来自当前解码器 hidden
K,V 来自编码器输出或外部记忆
```

公式：

$$
Q=YW_Q,\quad K=XW_K,\quad V=XW_V
$$

形状：

```text
decoder hidden Y: [B,Tq,D]
encoder output X: [B,Tk,D]

Q: [B,H,Tq,Dh]
K: [B,H,Tk,Dh]
V: [B,H,Tk,Dh]
scores: [B,H,Tq,Tk]
out: [B,Tq,D]
```

信息方向：

```text
Self-Attention: 当前序列内部互相读取
Cross-Attention: 解码器位置读取编码器输入信息
```

Encoder-Decoder 生成第 `m` 个输出 Token 时：

$$
P(y_m\mid y_{<m},x_{1:T})
$$

其中 `y_{<m}` 由 decoder causal self-attention 提供，`x_{1:T}` 由 cross-attention 读取。

---

<a id="block-13-absolute-position"></a>

## 13. 绝对位置编码的基本思想

如果没有任何位置机制，Self-Attention 对 Token 顺序本身不敏感，只会随输入置换一起置换输出。位置编码给模型提供“第几个位置”的信息。

最直接的方式：

$$
h_t=e_{token_t}+p_t
$$

形状：

```text
token_embedding:    [V,D]
position_embedding: [Tmax,D]
input_ids:          [B,T]
position_ids:       [B,T] 或 [T]

token vectors:      [B,T,D]
position vectors:   [B,T,D]
hidden:             [B,T,D]
```

### 13.1 可学习绝对位置 Embedding

模型直接学习一个表：

$$
P\in\mathbb{R}^{T_{max}\times D}
$$

第 `t` 个位置取：

$$
p_t=P_t
$$

优点是简单；缺点是外推到训练长度之外通常较弱。

### 13.2 正弦位置编码

原始 Transformer 使用固定正弦位置编码：

$$
PE_{pos,2i}=\sin\left(\frac{pos}{10000^{2i/D}}\right)
$$

$$
PE_{pos,2i+1}=\cos\left(\frac{pos}{10000^{2i/D}}\right)
$$

它不需要学习位置表，并让不同频率的正弦余弦组合表示位置。

### 13.3 绝对位置的边界

绝对位置编码直接告诉模型“这是第 `t` 个位置”，但注意力分数本身仍由内容相似性计算。现代 LLM 常使用 RoPE，把位置信息注入到 `Q,K` 的匹配过程，而不是直接加到 hidden 上。

---

<a id="block-14-rope-relative-position"></a>

## 14. RoPE 的核心思想及其如何表达相对位置信息

RoPE，全称 Rotary Position Embedding。它对每个位置的 `Q,K` 做旋转变换。

对二维向量：

$$
R_m=
\begin{bmatrix}
\cos(m\theta) & -\sin(m\theta)\\
\sin(m\theta) & \cos(m\theta)
\end{bmatrix}
$$

位置 `m` 上：

$$
q'_m=R_mq_m
$$

$$
k'_n=R_nk_n
$$

注意力分数：

$$
(q'_m)^Tk'_n
=
(R_mq_m)^T(R_nk_n)
$$

因为旋转矩阵满足：

$$
R_m^TR_n=R_{n-m}
$$

所以：

$$
(q'_m)^Tk'_n
=
q_m^TR_{n-m}k_n
$$

分数里出现了相对距离 `n-m`。这就是 RoPE 能表达相对位置信息的核心。

### 14.1 多维 RoPE

实际中把 `Dh` 维拆成多个二维 pair：

```text
(x_0, x_1), (x_2, x_3), ..., (x_{Dh-2}, x_{Dh-1})
```

每个 pair 使用不同频率：

$$
\theta_i=\theta_{base}^{-2i/Dh}
$$

常见实现用 `cos` 和 `sin` 做等价计算：

```text
x_rotated = x * cos + rotate_half(x) * sin
```

其中 `rotate_half` 对每个二维 pair 执行：

```text
[a, b] -> [-b, a]
```

### 14.2 RoPE 作用位置

流程：

```text
hidden [B,T,D]
-> q,k,v projection
-> q,k reshape to [B,H,T,Dh]
-> apply RoPE to q,k
-> q @ k^T
-> softmax
-> weights @ v
```

RoPE 不增加一个可学习位置表。它通过确定性的旋转函数把位置信息注入注意力分数。

---

<a id="block-15-rope-qk-not-v"></a>

## 15. RoPE 应用于 Q、K 而不是 V 的原因

注意力计算分两步：

```text
Q,K 决定读哪里
V 决定读到什么内容
```

公式：

$$
A=\operatorname{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)
$$

$$
O=AV
$$

RoPE 应用于 `Q,K`，会改变注意力分数：

$$
A_{ij}
=
\operatorname{softmax}_j
\left(
\frac{(R_iq_i)^T(R_jk_j)}{\sqrt{d_k}}
\right)
$$

这样位置关系影响“匹配”和“读取权重”。

如果对 `V` 也旋转：

```text
被聚合的内容向量会被位置旋转
输出 O = A V' 中的内容表示也被位置坐标系混入
后续层需要额外解开或适配这种旋转
```

标准 RoPE 只旋转 `Q,K` 的理由：

```text
位置主要用于决定 token 之间该如何匹配
Value 更像被读取的内容本身
让位置影响 attention score，而不是直接扭曲被汇聚的内容
```

边界：有些研究会探索对 Value 或其他路径注入位置，但标准 Decoder-only LLM 的 RoPE 通常作用于 `Q,K`。

---

<a id="block-16-long-context-position"></a>

## 16. ALiBi、位置插值等长上下文位置方法

### 16.1 ALiBi

ALiBi 不加位置向量，也不旋转 `Q,K`，而是在注意力分数上加入与距离相关的线性偏置。

对 causal attention：

$$
S_{h,i,j}
=
\frac{q_{h,i}\cdot k_{h,j}}{\sqrt{d_k}}
+m_h(j-i)
$$

其中 `j <= i`，`m_h>0` 是第 `h` 个头的斜率。因为 `j-i <= 0`，距离越远，偏置越负。不同头使用不同的正斜率。

直观作用：

```text
越远的位置先验上越不容易被注意
不同头使用不同斜率，覆盖不同距离尺度
```

ALiBi 的优点是对长于训练长度的序列有一定外推能力，因为它不依赖固定长度的位置表。

### 16.2 位置插值

位置插值常用于把模型扩展到更长上下文。核心想法是把更长的位置索引压缩回训练时见过的范围。

若训练最大长度为 `L_train`，目标长度为 `L_target`：

$$
pos' = pos\cdot \frac{L_{train}}{L_{target}}
$$

然后用 `pos'` 计算 RoPE 角度或位置函数。

直观含义：

```text
原来 0..L_train 的位置范围
被拉伸到覆盖 0..L_target
```

代价是相邻位置的角度差变小，模型对局部距离的分辨率可能改变。实际长上下文扩展常结合继续训练、NTK scaling、YaRN 等方法。

### 16.3 长上下文不是只改位置编码

长上下文还受以下因素影响：

```text
Attention 的 O(T^2) 计算和注意力矩阵开销
训练时是否见过长距离依赖
数据中是否有需要跨长距离利用的信息
评测是否真的考察长上下文能力
```

KV Cache 的元素数约为：

$$
N_{KV}=2BLTH_{kv}D_h
$$

系数 `2` 对应 K 和 V。标准 MHA 中 $H_{kv}D_h=D$，因此可写为 $O(BLTD)$；只讨论单样本时才可省略 $B$。MQA/GQA 通过令 $H_{kv}<H$ 减少缓存。

所以“能输入更长”不等于“能有效使用全部上下文”。

---

<a id="block-17-practice"></a>

## 17. 实践任务

以下代码用于理解结构和形状，默认使用 PyTorch。

安装依赖：

```bash
python3 -m pip install torch
```

<a id="block-practice-1-transformer-block"></a>

### 实践 1：实现简化 Transformer Block

```python
import math
import torch
from torch import nn
import torch.nn.functional as F

def make_causal_mask(seq_len, device=None):
    mask = torch.ones(seq_len, seq_len, dtype=torch.bool, device=device)
    return mask.tril()[None, None, :, :]  # [1,1,T,T]

def scaled_dot_product_attention(q, k, v, attn_mask=None):
    dk = q.size(-1)
    scores = q @ k.transpose(-2, -1) / math.sqrt(dk)  # [B,H,T,T]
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

class CausalSelfAttention(nn.Module):
    def __init__(self, embed_dim, num_heads):
        super().__init__()
        if embed_dim % num_heads != 0:
            raise ValueError("embed_dim must be divisible by num_heads")
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)

    def split_heads(self, x):
        B, T, D = x.shape
        x = x.view(B, T, self.num_heads, self.head_dim)
        return x.transpose(1, 2)  # [B,H,T,Dh]

    def merge_heads(self, x):
        B, H, T, Dh = x.shape
        x = x.transpose(1, 2).contiguous()
        return x.view(B, T, H * Dh)  # [B,T,D]

    def forward(self, x, attn_mask=None):
        q = self.split_heads(self.q_proj(x))  # [B,H,T,Dh]
        k = self.split_heads(self.k_proj(x))  # [B,H,T,Dh]
        v = self.split_heads(self.v_proj(x))  # [B,H,T,Dh]
        out, weights = scaled_dot_product_attention(q, k, v, attn_mask)
        out = self.out_proj(self.merge_heads(out))  # [B,T,D]
        return out, weights

class FeedForward(nn.Module):
    def __init__(self, embed_dim, ffn_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(embed_dim, ffn_dim),
            nn.GELU(),
            nn.Linear(ffn_dim, embed_dim),
        )

    def forward(self, x):
        return self.net(x)  # [B,T,D]

class TransformerBlock(nn.Module):
    def __init__(self, embed_dim, num_heads, ffn_dim, norm_style="pre"):
        super().__init__()
        if norm_style not in {"pre", "post"}:
            raise ValueError("norm_style must be 'pre' or 'post'")
        self.norm_style = norm_style
        self.attn = CausalSelfAttention(embed_dim, num_heads)
        self.ffn = FeedForward(embed_dim, ffn_dim)
        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)

    def forward(self, x, attn_mask=None):
        if self.norm_style == "pre":
            attn_out, weights = self.attn(self.norm1(x), attn_mask)
            x = x + attn_out
            x = x + self.ffn(self.norm2(x))
            return x, weights

        attn_out, weights = self.attn(x, attn_mask)
        x = self.norm1(x + attn_out)
        x = self.norm2(x + self.ffn(x))
        return x, weights

B, T, D, H, Dff = 2, 5, 16, 4, 64
x = torch.randn(B, T, D)
mask = make_causal_mask(T)
block = TransformerBlock(D, H, Dff, norm_style="pre")
y, weights = block(x, mask)

assert y.shape == (B, T, D)
assert weights.shape == (B, H, T, T)
```

必须能解释：

```text
Attention 输入输出都是 [B,T,D]
FFN 输入输出都是 [B,T,D]
残差相加要求形状完全相同
Norm 不改变形状
```

<a id="block-practice-2-mini-decoder"></a>

### 实践 2：堆叠多个 Block，构建小型 Decoder-only Transformer

```python
class MiniDecoderOnlyTransformer(nn.Module):
    def __init__(
        self,
        vocab_size,
        max_seq_len,
        embed_dim,
        num_heads,
        ffn_dim,
        num_layers,
        norm_style="pre",
    ):
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, embed_dim)
        self.position_embedding = nn.Embedding(max_seq_len, embed_dim)
        self.blocks = nn.ModuleList(
            [
                TransformerBlock(
                    embed_dim,
                    num_heads,
                    ffn_dim,
                    norm_style=norm_style,
                )
                for _ in range(num_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(embed_dim)
        self.lm_head = nn.Linear(embed_dim, vocab_size, bias=False)
        self.lm_head.weight = self.token_embedding.weight

    def forward(self, input_ids, labels=None):
        B, T = input_ids.shape
        position_ids = torch.arange(T, device=input_ids.device)
        position_ids = position_ids[None, :].expand(B, T)

        x = self.token_embedding(input_ids)        # [B,T,D]
        x = x + self.position_embedding(position_ids)

        attn_mask = make_causal_mask(T, device=input_ids.device)
        for block in self.blocks:
            x, _ = block(x, attn_mask)

        x = self.final_norm(x)                     # [B,T,D]
        logits = self.lm_head(x)                   # [B,T,V]

        if labels is None:
            return logits

        loss = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            labels.reshape(-1),
        )
        return logits, loss

vocab_size = 100
model = MiniDecoderOnlyTransformer(
    vocab_size=vocab_size,
    max_seq_len=32,
    embed_dim=32,
    num_heads=4,
    ffn_dim=128,
    num_layers=2,
)

tokens = torch.randint(0, vocab_size, (2, 9))
input_ids = tokens[:, :-1].contiguous()  # [B,8]
labels = tokens[:, 1:].contiguous()      # [B,8]，真实右移标签
logits, loss = model(input_ids, labels)

assert logits.shape == (2, 8, vocab_size)
assert loss.ndim == 0
```

这里直接从同一个 `[B,9]` Token 片段构造输入与右移标签，位置 `t` 的 logits 对齐 `tokens[:,t+1]`。真实数据若含 PAD，还需要将无效标签位置排除在 Loss 外。

<a id="block-practice-3-params-shapes"></a>

### 实践 3：打印并解释参数量及每一层张量形状

参数统计：

```python
def count_parameters(module):
    return sum(p.numel() for p in module.parameters())

print("total parameters:", count_parameters(model))

for name, parameter in model.named_parameters():
    print(name, tuple(parameter.shape), parameter.numel())
```

注册 Hook 打印关键模块输出形状：

```python
def shape_hook(name):
    def hook(module, inputs, output):
        if isinstance(output, tuple):
            shape = tuple(output[0].shape)
        else:
            shape = tuple(output.shape)
        print(f"{name}: {shape}")
    return hook

handles = []
for name, module in model.named_modules():
    if isinstance(module, (nn.Embedding, nn.Linear, nn.LayerNorm)):
        handles.append(module.register_forward_hook(shape_hook(name)))

try:
    _ = model(input_ids)
finally:
    for handle in handles:
        handle.remove()
```

手算估算：

```text
Token Embedding: V * D
Position Embedding: Tmax * D
单层 MHA: 4D^2 + 4D
单层 GELU FFN: 2D*Dff + Dff + D
每个 LayerNorm: 2D
每个 Block 有 2 个 LayerNorm
Final Norm: 2D
LM Head: 若与 token_embedding 共享权重，则不新增 V*D
```

对上面的 `vocab_size=100,max_seq_len=32,D=32,H=4,Dff=128,L=2`：

```text
Token Embedding: 100 * 32 = 3200
Position Embedding: 32 * 32 = 1024
单层 MHA: 4 * 32 * 32 + 4 * 32 = 4224
单层 FFN: 32*128 + 128 + 128*32 + 32 = 8352
单层 Norm: 2 * (2 * 32) = 128
单个 Block: 4224 + 8352 + 128 = 12704
2 个 Block: 25408
Final Norm: 64
共享 LM Head 后总计: 3200 + 1024 + 25408 + 64 = 29696
```

实际结果以代码打印为准，因为 bias、权重共享、FFN 类型都会影响参数量。

<a id="block-practice-4-prenorm-postnorm-curves"></a>

### 实践 4：对比 Pre-Norm 与 Post-Norm 的前向结构和训练曲线

先构造一个极小 next-token 数据集：

```python
def make_toy_batch(batch_size, seq_len, vocab_size, device="cpu"):
    start = torch.randint(0, vocab_size, (batch_size, 1), device=device)
    steps = torch.arange(seq_len + 1, device=device)[None, :]
    tokens = (start + steps) % vocab_size
    input_ids = tokens[:, :-1]
    labels = tokens[:, 1:]
    return input_ids, labels
```

训练函数：

```python
def train_toy(norm_style, steps=200, device="cpu"):
    torch.manual_seed(42)
    model = MiniDecoderOnlyTransformer(
        vocab_size=50,
        max_seq_len=16,
        embed_dim=64,
        num_heads=4,
        ffn_dim=256,
        num_layers=4,
        norm_style=norm_style,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    losses = []

    for step in range(steps):
        input_ids, labels = make_toy_batch(
            batch_size=32,
            seq_len=16,
            vocab_size=50,
            device=device,
        )
        optimizer.zero_grad(set_to_none=True)
        _, loss = model(input_ids, labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        losses.append(loss.item())
    return losses

pre_losses = train_toy("pre")
post_losses = train_toy("post")
print("pre first/last:", pre_losses[0], pre_losses[-1])
print("post first/last:", post_losses[0], post_losses[-1])
```

绘图：

```python
import matplotlib.pyplot as plt

plt.plot(pre_losses, label="Pre-Norm")
plt.plot(post_losses, label="Post-Norm")
plt.xlabel("step")
plt.ylabel("cross entropy")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("prenorm_postnorm_curve.png", dpi=160)
```

记录对比：

```text
1. 两个模型是否使用相同随机种子和相同数据生成方式。
2. loss 是否稳定下降。
3. 是否出现 NaN/Inf。
4. 梯度范数是否异常放大。
5. 增加层数或学习率后，哪种结构更容易不稳定。
```

不要用一次 toy run 得出普遍结论。这个实验只用于观察结构差异和训练稳定性的直观现象。

---

## 18. 本章验收

- [ ] 能写出 Pre-Norm 与 Post-Norm 的公式。
- [ ] 能解释 Attention 做 token mixing，FFN 做 channel mixing。
- [ ] 能说明残差连接的 `I + dF/dx` 梯度通路。
- [ ] 能写出 FFN 的逐 Token 公式和参数量。
- [ ] 能区分 GELU FFN 与 SwiGLU FFN 的形状和参数差异。
- [ ] 能写出 LayerNorm 和 RMSNorm 的计算公式。
- [ ] 能说明 Pre-Norm 通常更稳定的原因和边界。
- [ ] 能区分 Encoder-only、Decoder-only、Encoder-Decoder 的注意力边界和任务形式。
- [ ] 能画出 Decoder-only 从 `input_ids` 到 `logits` 的完整流程。
- [ ] 能解释 Causal Mask 与自回归概率分解的关系。
- [ ] 能区分 Self-Attention 和 Cross-Attention 的 Q/K/V 来源。
- [ ] 能写出绝对位置编码和 RoPE 的核心公式。
- [ ] 能解释 RoPE 通过 `R_m^T R_n = R_{n-m}` 表达相对距离。
- [ ] 能说明 RoPE 为什么主要作用于 Q、K。
- [ ] 能说明 ALiBi 和位置插值的基本思想及长上下文边界。
- [ ] 能运行四项实践，并保存参数量、形状日志和训练曲线。

[返回学习列表](学习列表.md#learning-list-transformer-block-architecture)
