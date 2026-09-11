# 三、Tokenization 与输入表示

[返回学习列表](学习列表.md#learning-list-tokenization-input)

目标：理解文本如何经过 Tokenizer 变成整数 ID，再通过 Embedding 变成 Transformer 可以处理的向量。

```text
原始文本
  -> 规范化与预分词（具体规则由 Tokenizer 决定）
  -> Token 序列
  -> Token ID: [B, T]
  -> Token Embedding: [B, T, D]
  -> 加入位置信息
  -> Transformer
```

统一记号：

```text
B：batch size               T：序列 Token 数
V：词表大小                 D：隐藏维度/Embedding 维度
input_ids： [B, T]          embedding weight： [V, D]
hidden：    [B, T, D]       attention_mask：   [B, T]
```

## 知识点导航

- [1. Token、词表、Token ID 与特殊 Token](#tok-1-token-vocab-id-special)
- [2. 字符级、词级与子词级分词](#tok-2-granularity)
- [3. BPE 的基本合并过程](#tok-3-bpe)
- [4. SentencePiece 的用途与思想](#tok-4-sentencepiece)
- [5. WordPiece、Byte-level BPE 与 Unigram](#tok-5-tokenizer-families)
- [6. Token Embedding 的形状与查表](#tok-6-token-embedding)
- [7. 为什么必须表示位置](#tok-7-position)
- [8. 词表大小的影响](#tok-8-vocab-size)
- [9. 未知字符、多语言与代码文本](#tok-9-edge-cases)
- [10. 完整实践任务](#tok-10-practice)

---

<a id="tok-1-token-vocab-id-special"></a>

## 1. Token、词表、Token ID 与特殊 Token

### 1.1 四个基本概念

```text
Token：Tokenizer 输出的基本单元，不一定等于一个“词”。
词表：Token 与整数 ID 之间的固定映射。
Token ID：模型实际接收的整数索引。
特殊 Token：用于表达序列边界、填充、掩码等控制信息的 Token。
```

设词表为：

$$
\mathcal{V}=\{t_0,t_1,\ldots,t_{V-1}\},
\qquad
\operatorname{id}(t_i)=i
$$

Tokenizer 的两个核心方向：

$$
\operatorname{encode}(\text{text})
    =[i_1,i_2,\ldots,i_T]
$$

$$
\operatorname{decode}([i_1,i_2,\ldots,i_T])
    =\text{text}'
$$

多数情况下希望 `decode(encode(text))` 与原文本一致，但这不是无条件保证：大小写折叠、Unicode 规范化、空白清理和特殊 Token 处理都可能改变结果。

示意词表：

| Token | ID |
|---|---:|
| `[PAD]` | 0 |
| `[UNK]` | 1 |
| `hello` | 2 |
| `world` | 3 |
| `!` | 4 |

```text
"hello world!"
-> ["hello", "world", "!"]
-> [2, 3, 4]
```

ID 只是查表索引，`3` 本身不表示“比 `2` 更大”或语义更接近。

### 1.2 常见特殊 Token

| 特殊 Token | 常见作用 | 注意点 |
|---|---|---|
| BOS | 序列开始 | 有些模型不使用或自动添加 |
| EOS | 序列结束、停止生成 | 可能同时存在多个停止 ID |
| PAD | 将 batch 中序列补到同一长度 | 应配合 `attention_mask` |
| UNK | 无法由词表表示的内容 | Byte fallback 可减少或消除它 |
| MASK | 掩码语言模型的训练占位符 | Decoder-only 模型通常不用 |
| CLS | 整段序列的聚合位置 | 常见于 BERT 类模型 |
| SEP | 句子或片段分隔 | 不等同于普通标点 |

特殊 Token 的名称、ID、添加位置完全由具体模型约定决定，不要硬编码“BOS 一定是 1”之类的假设。

Padding 后常见张量：

```text
input_ids:
[[101, 2001, 102,   0],
 [101, 2023, 2003, 102]]      # [B=2, T=4]

attention_mask:
[[1, 1, 1, 0],
 [1, 1, 1, 1]]                # 1 表示有效位置，0 表示 PAD
```

`attention_mask` 的具体语义仍以模型接口为准。不要仅因为设置了 `padding_idx` 就省略注意力掩码；前者控制 Embedding 参数更新，后者控制注意力是否读取 PAD 位置。

### 1.3 必须区分的三层对象

```text
原始文本 "playing"
Token 字符串 ["play", "##ing"]
Token ID [2377, 2075]
```

`##`、`▁`、`Ġ` 等往往是 Tokenizer 用来显示“词内续接”或“前导空格”的记号，不一定是原文中真实出现的字符。观察分词时应同时打印 Token、ID、offset 和解码结果。

---

<a id="tok-2-granularity"></a>

## 2. 字符级、词级与子词级分词

以 `unhappiness` 为例：

```text
字符级： [u, n, h, a, p, p, i, n, e, s, s]
词级：   [unhappiness]
子词级： [un, happi, ness]       # 仅为示意，真实结果取决于词表
```

| 粒度 | 词表 | 序列长度 | 未登录内容 | 主要特点 |
|---|---:|---:|---|---|
| 字符级 | 较小到中等 | 长 | 较少，但 Unicode 字符集合仍很大 | 规则简单，语义被拆得较碎 |
| 词级 | 很大 | 短 | 明显 | 完整词语义直观，但词形变化和长尾词困难 |
| 子词级 | 中等 | 中等 | 少 | 在词表大小与序列长度之间折中 |
| 字节级 | 固定基础字母表 256 | 通常更长 | 理论上无未知字节 | 可覆盖任意 UTF-8 字节序列 |

子词方法让高频片段保持较完整，让低频词退化为更小单元：

```text
高频词： transformer -> [transformer]
低频词： transformers_xyz -> [transform, ers, _, x, y, z]
```

以上仍是示意。分词结果不是由英语词法直接决定，而是由训练语料、规范化规则、预分词器、词表和合并规则共同决定。

还要区分三个容易混淆的“字符”：

```text
Unicode code point：Python len(text) 大致统计的单位
grapheme cluster： 用户视觉上看到的字符，如某些 emoji 组合
UTF-8 byte：       真实存储字节；一个中文 code point 常占 3 字节
```

所以报告“字符数”时必须写清统计口径。

---

<a id="tok-3-bpe"></a>

## 3. BPE 的基本合并过程

BPE（Byte Pair Encoding）的核心是：反复统计相邻符号对，将最高频的符号对合并成一个新符号。

设当前语料中的相邻符号对计数为：

$$
c(a,b)=\sum_{s\in\mathcal{D}}\operatorname{count}_{s}(a,b)
$$

每一轮选择：

$$
(a^*,b^*)=\arg\max_{(a,b)}c(a,b)
$$

然后把所有不重叠的 `a* b*` 替换为新符号 `a*b*`，并将该合并追加到有序规则表。

### 3.1 极小手算示例

为便于手算，语料是三个已经按词切开的样本：

```text
low | low | lower
```

初始符号为字符，不跨 `|` 统计相邻对。若频次相同，固定选择表中从左到右第一次出现的 pair。

| 轮次 | 选择的 pair | 频次 | 合并后的语料 |
|---:|---|---:|---|
| 0 | — | — | `l o w ; l o w ; l o w e r` |
| 1 | `(l, o) -> lo` | 3 | `lo w ; lo w ; lo w e r` |
| 2 | `(lo, w) -> low` | 3 | `low ; low ; low e r` |
| 3 | `(low, e) -> lowe` | 1 | `low ; low ; lowe r` |
| 4 | `(lowe, r) -> lower` | 1 | `low ; low ; lower` |

得到有顺序的合并规则：

```text
1. l + o    -> lo
2. lo + w   -> low
3. low + e  -> lowe
4. lowe + r -> lower
```

这里故意省略词尾符号，只展示合并机制。真实实现通常还会处理空格、词边界或字节映射；并列频次的 tie-break 规则也必须固定，否则训练结果可能不同。

### 3.2 训练与编码不是同一件事

```text
训练阶段：从训练语料统计 pair，学习词表和“有先后顺序”的合并规则。
编码阶段：固定词表与规则，对新文本应用已学到的规则；不重新统计新文本。
```

若初始词表大小为 `V0`，执行 `M` 次有效合并，则理想情况下：

$$
V\approx V_0+M+V_{special}
$$

实际词表还受保留字符、byte fallback、特殊 Token 和实现细节影响。

BPE 优化的是训练语料上的频繁共现和压缩效果，不保证每个 Token 都是语言学上的词素，也不保证 Token 自身具有稳定语义。

---

<a id="tok-4-sentencepiece"></a>

## 4. SentencePiece 的用途与基本思想

SentencePiece 首先是一个直接从原始句子训练和执行分词的工具体系，不是与 BPE、Unigram 并列的唯一一种合并算法。它通常支持：

```text
SentencePiece + BPE
SentencePiece + Unigram
```

基本思想：

- 不强制依赖英语式“先按空格切词”，更适合中文、日文及混合文本。
- 将空格作为可编码信息，常显示为 `▁`；例如 `Hello world` 可能显示为 `[▁Hello, ▁world]`。
- 在模型文件中固定规范化规则、词表、分数和特殊 Token 配置。
- 可配置词表大小、字符覆盖率、特殊 Token、byte fallback 等，但并非所有模型都会启用所有能力。

一个常见流程是：

```text
原始文本
-> Unicode 规范化（由模型配置决定）
-> 用 ▁ 显式表示空格/词边界
-> BPE 或 Unigram 切分
-> ID
```

`▁` 使空格信息进入可学习表示，但规范化可能合并连续空白或改变兼容字符。代码、表格和要求逐字符还原的任务尤其要检查具体 SentencePiece 模型是否可逆。

---

<a id="tok-5-tokenizer-families"></a>

## 5. WordPiece、Byte-level BPE 与 Unigram

| 方法 | 训练核心 | 编码核心 | 未知字符处理 | 常见辨识特征 |
|---|---|---|---|---|
| BPE | 反复合并高频 pair | 按已学习的优先级合并 | 取决于初始字母表/fallback | 合并规则表 |
| WordPiece | 选择更能改善词表建模效果的片段 | 常用最长匹配优先 | 匹配失败时可能产生 UNK | BERT 中常见 `##ing` |
| Byte-level BPE | 在字节映射基础上学习 BPE | 文本先转 UTF-8 字节再合并 | 任意字节均可表示 | 常见空格显示符号 `Ġ`，但依实现而异 |
| Unigram | 从大候选词表出发，估计概率并逐步剪枝 | 选择概率最高/代价最低的切分 | 依字符覆盖和 fallback 配置 | 可给同一句子多个候选切分 |

### 5.1 WordPiece

WordPiece 不应简单理解为“换了名字的 BPE”。不同实现的训练细节不完全相同，常见思想是让合并更关注片段的相对关联，而不只看 pair 的绝对频次。编码时常使用最长匹配优先：

```text
playing -> play + ##ing
```

`##` 表示该片段接在词内部，是显示约定而不是原文本内容。若某个词无法完全分解为已知片段，某些 WordPiece 实现会令整个词变成 `[UNK]`。

### 5.2 Byte-level BPE

UTF-8 把任意文本表示为 0 到 255 的字节序列，因此 256 个字节可构成无 OOV 的基础覆盖：

$$
\text{text}\xrightarrow{\mathrm{UTF\text{-}8}}[b_1,\ldots,b_n]
\xrightarrow{\mathrm{BPE}}[t_1,\ldots,t_T]
$$

优势是任意 Unicode 文本、代码和异常字符都能编码；代价是某些非拉丁字符可能先被拆成多个字节，若训练语料没有把它们充分合并，序列会变长。界面里看到的奇怪字符可能只是可打印的字节映射，不代表文本损坏。

### 5.3 Unigram

Unigram 给每个候选 Token 一个概率。对一种切分 `s=(t_1,\ldots,t_m)`：

$$
P(s)=\prod_{j=1}^{m}P(t_j),
\qquad
s^*=\arg\max_s P(s)
$$

等价地最小化负对数代价：

$$
s^*=\arg\min_s\sum_{j=1}^{m}-\log P(t_j)
$$

训练通常从较大的候选词表开始，迭代估计 Token 概率并剪除贡献较小的候选项。因为它定义了切分概率，还可在训练时采样不同切分，形成 subword regularization。

---

<a id="tok-6-token-embedding"></a>

## 6. Token Embedding 的形状与查表过程

Token ID 是离散整数，不能直接表达语义距离。模型维护一个可学习矩阵：

$$
E\in\mathbb{R}^{V\times D}
$$

对于 `input_ids[b,t]=i`，查表结果为：

$$
H_{b,t,:}=E_{i,:}
$$

因此形状变化为：

```text
input_ids: [B, T]       dtype = torch.long
E.weight:  [V, D]       dtype = 浮点数
hidden:    [B, T, D]
```

查表等价于 one-hot 与矩阵相乘，但实际不会构造巨大的 one-hot 张量：

$$
\operatorname{onehot}(i)E=E_{i,:}
$$

Embedding 参数量：

$$
N_{embedding}=V\times D
$$

例如 `V=50,000`、`D=4,096`：

$$
50,000\times4,096=204,800,000
$$

即约 2.048 亿参数。若输入 Embedding 与输出语言模型头不共享权重，输出头还可能再增加约 `V\times D` 个参数。

PyTorch 查表：

```python
import torch
from torch import nn

V, D = 10, 4
embedding = nn.Embedding(
    num_embeddings=V,
    embedding_dim=D,
    padding_idx=0,
)

input_ids = torch.tensor([
    [2, 5, 7],
    [4, 3, 0],
], dtype=torch.long)                    # [B=2, T=3]

hidden = embedding(input_ids)           # [2, 3, 4]

print(embedding.weight.shape)           # torch.Size([10, 4])
print(input_ids.shape, input_ids.dtype) # torch.Size([2, 3]) torch.int64
print(hidden.shape)                     # torch.Size([2, 3, 4])
torch.testing.assert_close(hidden[0, 1], embedding.weight[5])
```

同一个 ID 在进入上下文层之前总取得同一行静态向量。经过 Self-Attention 和 FFN 后，同一 Token 在不同上下文中的 hidden state 才会不同。

`padding_idx=0` 会使该行在该 Embedding 模块的反向传播中不更新，但它不能代替 `attention_mask`。重复 ID 的梯度会累加到同一行。

---

<a id="tok-7-position"></a>

## 7. 为什么位置编码是必要的

只使用 Token Embedding 时：

```text
"我 爱 你" -> [E_我, E_爱, E_你]
"你 爱 我" -> [E_你, E_爱, E_我]
```

Self-Attention 根据内容计算相关性，但其公式本身没有“第几个位置”的概念。忽略 Mask 和位置机制时，对任意置换矩阵 `P`：

$$
\operatorname{SelfAttention}(PX)
=P\operatorname{SelfAttention}(X)
$$

这称为置换等变：输入顺序被置换，输出只会跟着做同样的置换，网络无法仅凭内容知道绝对或相对次序。

最直接的绝对位置方案是：

$$
X_{b,t,:}=E_{token\_id_{b,t},:}+P_{t,:}
$$

`P` 可以是固定正弦位置编码，也可以是可学习位置 Embedding。现代 LLM 还常通过 RoPE 修改 `Q,K`，或通过相对位置偏置把距离信息加入 Attention 分数。

需要区分：

```text
Token Embedding：回答“当前位置是什么 Token？”
位置机制：      回答“它位于哪里，和其他 Token 相距多远？”
```

位置信息不必总以“加到 Token Embedding 上”的形式存在；RoPE 和 Attention bias 都是在 Attention 内部注入位置。

---

<a id="tok-8-vocab-size"></a>

## 8. 词表大小对压缩率、序列长度和模型能力的影响

定义一段文本的 Token 数为 `N_t`、Unicode code point 数为 `N_c`、UTF-8 字节数为 `N_b`。至少同时报告：

$$
r_{c/t}=\frac{N_c}{N_t}
\quad\text{字符/Token}
$$

$$
r_{b/t}=\frac{N_b}{N_t}
\quad\text{字节/Token}
$$

$$
r_{t/c}=\frac{N_t}{N_c}
\quad\text{Token/字符}
$$

这里的“压缩率”只是文本长度与 Token 长度之比，不是 gzip 等无损压缩算法的压缩率。字符统计也要注明是否按 code point、视觉字符还是字节。

| 词表变化 | 可能收益 | 可能代价 |
|---|---|---|
| 更大 | 高频词、短语或代码片段可成为单个 Token，平均序列可能更短 | Embedding/输出头更大，Softmax 更贵，低频 Token 学不充分 |
| 更小 | 参数更多留给网络主体，Token 复用更充分，长尾更易拆解 | 序列更长，Attention 和 KV Cache 开销增大，语义片段更碎 |

序列长度影响标准 Self-Attention：

$$
\text{Attention score 数量}=B\times H\times T^2
$$

而词表大小直接影响 Embedding 与输出投影：

$$
N_{embed}=VD,
\qquad
\text{logits shape}=[B,T,V]
$$

因此在固定总参数预算下，扩大 `V` 可能压缩序列，却也会占用更多 Embedding/输出头参数；缩小 `V` 会减少词表参数，却可能使 `T` 增长。二者的真实取舍必须在目标语言、代码比例、训练数据量、上下文长度和推理硬件上实测。

注意：词表更大通常但不必然令所有文本的 Token 数更少。Tokenizer 的规范化、预分词、训练语料和算法变化也会改变结果，不能只用 `V` 预测压缩效果。

---

<a id="tok-9-edge-cases"></a>

## 9. 未知字符、多语言文本和代码文本的分词问题

### 9.1 未知字符与异常文本

字符不在初始字母表且没有 fallback 时，可能产生 `UNK`，造成信息丢失：

```text
不同原文 -> 相同 [UNK] -> 模型无法再区分
```

Byte-level 或 byte fallback 能表示任意 UTF-8 字节，但“可表示”不等于“表示高效”：罕见字符可能占多个 Token。

必须测试：

```text
空字符串、连续空格、换行、制表符
emoji 与组合 emoji
全角/半角、重音组合、不可见字符
生僻汉字、乱码替换符 �、不同 Unicode 规范形式
```

### 9.2 多语言文本

同一词表的容量会在不同语言之间分配。训练语料较少的语言可能被切得更碎；没有空格的语言也不能依赖英语式预分词。

比较不同语言时，应报告每种语言的 `字符/Token` 和 `字节/Token`，不要直接用未经对齐的句子下结论。翻译后的句子信息量、字符数本来就可能不同。

### 9.3 代码、数字与空白

代码中的空格、缩进、换行、运算符和标识符都是信息：

```python
def add(x, y):
    return x + y
```

需要观察：

- 四个空格与一个制表符是否被区分。
- 常见运算符 `==`、`!=`、`->` 是否被合并。
- `snake_case`、`camelCase` 和长变量名如何拆分。
- 数字是逐位、按若干位还是整体编码；不要假设一个整数等于一个 Token。
- `decode(encode(code))` 是否逐字节还原，包括末尾换行。

数字分词边界会影响算术模式。例如 `123456` 可能被切成 `[123, 456]`，也可能是 `[1, 23, 45, 6]`；具体结果只能查询该 Tokenizer，不能凭数字大小推断。

### 9.4 最小审计清单

```text
1. 记录 Tokenizer 名称、revision 和本地文件版本。
2. 明确 add_special_tokens、padding、truncation、max_length。
3. 同时保存原文、Token 字符串、ID、offset、attention_mask。
4. 检查 UNK 数量及 encode/decode 往返结果。
5. 统计字符、UTF-8 字节、Token 三种长度。
6. 训练与推理必须使用同一 Tokenizer 配置。
```

模型权重与 Tokenizer 不是可随意互换的组件。即使两个词表大小相同，只要 Token-to-ID 映射不同，同一个 ID 就会查到错误的 Embedding 行。

---

<a id="tok-10-practice"></a>

## 10. 实践任务

以下 Hugging Face 示例统一使用 `bert-base-multilingual-cased`，便于比较英文、中文、数字和代码。首次运行会下载 Tokenizer；实践 4 还会下载模型权重。正式实验应固定模型 revision，并记录 `transformers` 版本。

安装依赖：

```bash
python3 -m pip install torch transformers
```

<a id="tok-practice-1-hf-comparison"></a>

### 实践 1：比较自然语言、中文、数字和代码的分词结果

```python
from transformers import AutoTokenizer

MODEL_NAME = "bert-base-multilingual-cased"
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True)

samples = {
    "natural_language": "Tokenization changes the effective context length.",
    "chinese": "今天天气很好，我们学习分词。",
    "numbers": "The values are 123456, 3.14159, and 2026-09-11.",
    "code": "def add(x, y):\n    return x + y\n",
}

print("name_or_path:", tokenizer.name_or_path)
print("class:", type(tokenizer).__name__)
print("vocab_size:", tokenizer.vocab_size)
print("len(tokenizer):", len(tokenizer))
print("special_tokens_map:", tokenizer.special_tokens_map)

for category, text in samples.items():
    encoded = tokenizer(
        text,
        add_special_tokens=False,
        return_attention_mask=True,
        return_offsets_mapping=True,
        return_special_tokens_mask=True,
    )
    ids = encoded["input_ids"]
    tokens = tokenizer.convert_ids_to_tokens(ids)

    print(f"\n[{category}]")
    print("repr(text):", repr(text))
    print("tokens:", tokens)
    print("ids:", ids)
    print("attention_mask:", encoded["attention_mask"])
    print("special_tokens_mask:", encoded["special_tokens_mask"])
    print("offsets:", encoded["offset_mapping"])
    print("decoded:", repr(tokenizer.decode(ids)))
    print("unk_count:", ids.count(tokenizer.unk_token_id))
```

实验时保持以下条件一致：

```text
同一个 Tokenizer
add_special_tokens=False
不 padding、不 truncation
保留原始空白和换行
```

然后回答：

- 中文是否接近逐字切分？英文词尾是否带 `##`？
- 长数字是一个 Token 还是多个 Token？标点是否独立？
- 代码的缩进和换行能否从 `decode` 完整恢复？
- 是否出现 `[UNK]`？哪类文本的 Token 最密集？

注意：`decode` 可能按照该 Tokenizer 的规范化方式重建空格，所以输出不一定逐字符等于原文。这正是需要记录的实验结果，不应手工修饰。

`tokenizer.vocab_size` 通常表示基础词表大小，`len(tokenizer)` 通常还包含运行时新增的 Token；两者可能不同。与模型配套时，实际可用 ID 范围还必须和 `model.get_input_embeddings().weight.shape[0]` 对齐。

<a id="tok-practice-2-compression"></a>

### 实践 2：统计字符数、Token 数和压缩比例

复用实践 1 的 `tokenizer` 和 `samples`：

```python
def measure(text: str, tokenizer) -> dict:
    ids = tokenizer.encode(text, add_special_tokens=False)
    codepoints = len(text)
    utf8_bytes = len(text.encode("utf-8"))
    token_count = len(ids)

    return {
        "codepoints": codepoints,
        "utf8_bytes": utf8_bytes,
        "tokens": token_count,
        "chars_per_token": (
            codepoints / token_count if token_count else float("nan")
        ),
        "bytes_per_token": (
            utf8_bytes / token_count if token_count else float("nan")
        ),
        "tokens_per_char": (
            token_count / codepoints if codepoints else float("nan")
        ),
    }

for category, text in samples.items():
    result = measure(text, tokenizer)
    print(category, result)
```

若要统计整个数据集，先分别求和，再计算整体比例：

$$
r_{c/t}^{dataset}
=\frac{\sum_i N_{c,i}}{\sum_i N_{t,i}}
$$

不要直接平均每条文本的 `chars_per_token`，否则短文本会获得与长文本相同的权重。

```python
totals = {"codepoints": 0, "utf8_bytes": 0, "tokens": 0}

for text in samples.values():
    result = measure(text, tokenizer)
    for key in totals:
        totals[key] += result[key]

print({
    **totals,
    "chars_per_token": totals["codepoints"] / totals["tokens"],
    "bytes_per_token": totals["utf8_bytes"] / totals["tokens"],
    "tokens_per_char": totals["tokens"] / totals["codepoints"],
})
```

比较不同 Tokenizer 时必须使用完全相同的原始文本集合和特殊 Token 配置，同时报告 Tokenizer 名称/版本。否则“压缩率更好”的结论不可复现。

<a id="tok-practice-3-manual-bpe"></a>

### 实践 3：手工执行小型 BPE

对语料 `low | low | lower` 执行四轮合并，先遮住第 3.1 节答案，自己填写：

| 轮次 | 本轮所有 pair 及频次 | 选择的 pair | 合并后的三个样本 |
|---:|---|---|---|
| 0 | — | — | `l o w ; l o w ; l o w e r` |
| 1 |  |  |  |
| 2 |  |  |  |
| 3 |  |  |  |
| 4 |  |  |  |

规则：不跨样本边界统计；一轮只选择一个 pair；并列时选择从左到右第一次出现者；每轮合并后重新统计。完成后与[第 3.1 节](#tok-3-bpe)核对。

可用下面的最小程序检查手算结果：

```python
from collections import Counter

sequences = [list("low"), list("low"), list("lower")]

def pair_counts(sequences):
    return Counter(
        pair
        for sequence in sequences
        for pair in zip(sequence, sequence[1:])
    )

def merge_pair(sequence, pair):
    merged = []
    index = 0
    while index < len(sequence):
        if (
            index + 1 < len(sequence)
            and (sequence[index], sequence[index + 1]) == pair
        ):
            merged.append(sequence[index] + sequence[index + 1])
            index += 2
        else:
            merged.append(sequence[index])
            index += 1
    return merged

for round_index in range(1, 5):
    counts = pair_counts(sequences)
    best_pair = max(counts, key=counts.get)
    sequences = [merge_pair(sequence, best_pair) for sequence in sequences]
    print(round_index, best_pair, counts[best_pair], sequences)
```

Python `Counter` 保留首次插入顺序，`max(..., key=counts.get)` 在频次并列时返回第一次出现的 pair，与本例 tie-break 一致。生产实现必须显式约定并验证 tie-break，不能依赖未声明的容器行为。

<a id="tok-practice-4-embedding-shapes"></a>

### 实践 4：查看 Token Embedding 权重及张量形状

```python
import torch
from transformers import AutoModel, AutoTokenizer

MODEL_NAME = "bert-base-multilingual-cased"
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True)
model = AutoModel.from_pretrained(MODEL_NAME)
model.eval()

texts = ["hello world", "你好，世界"]
batch = tokenizer(texts, padding=True, return_tensors="pt")
embedding = model.get_input_embeddings()

print("input_ids:", batch["input_ids"].shape, batch["input_ids"].dtype)
print("attention_mask:", batch["attention_mask"].shape)
print("embedding weight:", embedding.weight.shape)

token_vectors = embedding(batch["input_ids"])
print("lookup output:", token_vectors.shape)

with torch.inference_mode():
    outputs = model(**batch)
print("last_hidden_state:", outputs.last_hidden_state.shape)

B, T = batch["input_ids"].shape
V, D = embedding.weight.shape
assert token_vectors.shape == (B, T, D)
assert outputs.last_hidden_state.shape == (B, T, D)

token_id = batch["input_ids"][0, 1]
torch.testing.assert_close(
    token_vectors[0, 1],
    embedding.weight[token_id],
)
```

必须解释清楚：

```text
batch["input_ids"]          [B, T]     离散整数索引
embedding.weight            [V, D]     可训练参数
embedding(input_ids)        [B, T, D]  上下文层之前的查表结果
outputs.last_hidden_state   [B, T, D]  经过多层上下文化后的表示
```

二者形状相同不代表数值或含义相同。还可检查输入/输出权重是否共享：

```python
output_embedding = model.get_output_embeddings()
if output_embedding is None:
    print("当前 AutoModel 不包含语言模型输出头")
else:
    tied = embedding.weight.data_ptr() == output_embedding.weight.data_ptr()
    print("output embedding:", output_embedding.weight.shape)
    print("weights tied:", tied)
```

`AutoModel` 通常只加载骨干网络，可能没有输出语言模型头；要研究词表 logits，应按任务改用 `AutoModelForMaskedLM` 或 `AutoModelForCausalLM`。

---

## 11. 本章验收

- [ ] 能区分原始文本、Token 字符串、Token ID 和 Embedding 向量。
- [ ] 能解释字符级、词级、子词级和字节级分词的取舍。
- [ ] 能手工执行 BPE 合并，并说明训练阶段与编码阶段的区别。
- [ ] 能说明 SentencePiece 是工具体系，BPE/Unigram 是其可选算法。
- [ ] 能比较 BPE、WordPiece、Byte-level BPE 和 Unigram。
- [ ] 能从 `[B,T]` 推导 Embedding 输出 `[B,T,D]` 和参数量 `V D`。
- [ ] 能用置换等变性解释为什么 Transformer 需要位置机制。
- [ ] 能同时报告字符/Token、字节/Token，并说明统计口径。
- [ ] 能检查 UNK、多语言、数字、空白和代码的分词边界。
- [ ] 能运行四项实践并保存 Tokenizer 身份、输入与结果。

[返回学习列表](学习列表.md#learning-list-tokenization-input)
