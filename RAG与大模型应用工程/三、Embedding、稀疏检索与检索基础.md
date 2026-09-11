# 三、Embedding、稀疏检索与检索基础

[返回学习清单](学习清单.md#rag-list-embedding-retrieval)

目标：掌握 Dense、Sparse 与 Hybrid 检索的计算方式，能在固定语料和证据标签上比较效果，而不是只凭向量分数判断答案正确性。

## 小主题导航

- [1. Embedding 与相关性](#rag-3-1)
- [2. 点积、余弦与欧氏距离](#rag-3-2)
- [3. Embedding 模型选择](#rag-3-3)
- [4. 批量编码与版本一致性](#rag-3-4)
- [5. 倒排索引、TF-IDF 与 BM25](#rag-3-5)
- [6. Dense、Sparse 与 Hybrid](#rag-3-6)
- [7. Top-k、阈值与过滤](#rag-3-7)
- [8. 检索评测集与难负例](#rag-3-8)
- [9. 非对称、多语言与领域适配](#rag-3-9)
- [10. 加权融合与 RRF](#rag-3-10)
- [11. 实践与验收](#rag-3-practice)

---

<a id="rag-3-1"></a>

## 1. Embedding 与相关性

$$
\mathbf q=f_q(query)\in\mathbb R^d,\qquad
\mathbf x_i=f_d(chunk_i)\in\mathbb R^d
$$

$$
rank(q,D)=\operatorname{argsort}_{i}\;s(\mathbf q,\mathbf x_i)
$$

表示由模型训练目标决定。两个句子讨论同一主题，可能只差一个否定词或日期，向量却仍很接近。

```text
查询：试用期员工可以报销培训费吗？
候选 A：正式员工可以报销培训费。
候选 B：试用期员工不在本政策报销范围内。
```

A 主题相关，但 B 才直接约束问题。相似度不是事实蕴含概率，也不是答案置信度。

<a id="rag-3-2"></a>

## 2. 点积、余弦与欧氏距离

$$
s_{dot}(\mathbf q,\mathbf x)=\mathbf q^\top\mathbf x
$$

$$
s_{cos}(\mathbf q,\mathbf x)
=\frac{\mathbf q^\top\mathbf x}{\|\mathbf q\|_2\|\mathbf x\|_2}
$$

$$
d_{L2}(\mathbf q,\mathbf x)=\sqrt{\sum_j(q_j-x_j)^2}
$$

对单位归一化向量 $\hat{\mathbf q},\hat{\mathbf x}$：

$$
s_{dot}(\hat{\mathbf q},\hat{\mathbf x})=s_{cos}(\mathbf q,\mathbf x)
$$

$$
\|\hat{\mathbf q}-\hat{\mathbf x}\|_2^2=2-2s_{cos}(\mathbf q,\mathbf x)
$$

所以在双方都归一化时，余弦降序、点积降序和欧氏距离升序给出等价排序。未归一化时不能套用这个结论；模长可能包含模型训练出的信号。

```python
import math

def cosine(a, b):
    if not a or len(a) != len(b):
        raise ValueError("vectors must have the same nonzero dimension")
    if not all(math.isfinite(x) for x in a + b):
        raise ValueError("vectors must be finite")
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(x * x for x in b))
    if na == 0 or nb == 0:
        raise ValueError("cosine is undefined for zero vectors")
    return sum(x * y for x, y in zip(a, b)) / (na * nb)

assert math.isclose(cosine([1.0, 0.0], [1.0, 1.0]), 1 / math.sqrt(2))
```

示例接收 Python 数值列表。实际向量库可能返回负点积、余弦距离或平方 L2，应确认分数方向与阈值定义。

<a id="rag-3-3"></a>

## 3. Embedding 模型选择

| 维度 | 要核对的问题 |
|---|---|
| 语言 | 中文、英文、混合代码和跨语言查询是否受支持？ |
| 领域 | 企业缩写、产品名、专业术语是否有区分能力？ |
| 输入规范 | 是否要求 `query:`、`passage:` 或任务指令？ |
| 长度 | 最大 Token 数是多少？超长输入如何处理？ |
| 输出 | 向量维度、池化方式、归一化和距离度量是什么？ |
| 成本 | 批量吞吐、设备需求、API 成本与数据出域限制？ |
| 许可 | 许可证、商业使用与模型权重分发条件？ |

不要只看通用排行榜。先在自己的代表性 Query 与难负例上比较，记录索引大小和在线延迟。

<a id="rag-3-4"></a>

## 4. 批量编码与版本一致性

若有 $N$ 个 Chunk、批大小为 $B$、维度为 $d$：

```text
每批输入：B 条符合模型规范的文本
每批输出：[B, d]
完整矩阵：[N, d]
```

必须检查：

- 空文本、全空白、非有限向量和异常维度不能进入索引。
- 输出顺序与输入 ID 对齐；异步返回时显式保存映射。
- 记录截断比例，避免正文后半段静默丢失。
- 本地模型推理使用评估模式和无梯度计算，批量按长度组织可减少 Padding。
- 固定权重修订、Tokenizer、前缀、池化、归一化与精度配置。

```text
embedding_space_id = 模型修订 + Tokenizer + 前缀/指令 + 池化 + 归一化 + 维度
```

同维度不等于同向量空间。更换模型或文档预处理后，通常需要重编码文档并重建索引；仅调整查询侧时也必须标记为新配置并验证与原文档表示的兼容性。

<a id="rag-3-5"></a>

## 5. 倒排索引、TF-IDF 与 BM25

倒排索引保存 `词项 → 出现该词项的文档及统计量`，查询时无需逐个扫描全部文档文本。

一种平滑 TF-IDF 定义：

$$
w(t,d)=tf(t,d)\left[\log\frac{N+1}{df(t)+1}+1\right]
$$

TF 表示词在文档中出现的强度，IDF 降低常见词的区分权重。TF 与平滑方式有多种实现，比较时固定口径。

常见 BM25 形式：

$$
BM25(q,d)=\sum_{t\in q}IDF(t)
\frac{f(t,d)(k_1+1)}{f(t,d)+k_1\left(1-b+b\frac{|d|}{avgdl}\right)}
$$

$$
IDF(t)=\log\left(1+\frac{N-df(t)+0.5}{df(t)+0.5}\right)
$$

- $f(t,d)$：词频；$df(t)$：包含该词的文档数。
- $k_1$：词频饱和控制，出现次数增加的收益逐渐降低。
- $b$：长度归一化强度，`b=0` 时不做文档长度归一化。
- $|d|,avgdl$：文档长度和语料平均长度，通常以分词后的词项数计算。

中文分词、大小写、词干、停用词、编号和代码符号处理会显著影响稀疏检索。不要把“BM25 不行”与分析器配置错误混为一谈。

<a id="rag-3-6"></a>

## 6. Dense、Sparse 与 Hybrid

| 方法 | 擅长 | 常见失败 |
|---|---|---|
| Dense | 同义表达、自然语言语义 | 精确编号、罕见术语、否定条件 |
| Sparse | 编号、术语、关键词精确匹配 | 无字面重合的语义改写 |
| Hybrid | 合并两类召回优势 | 候选增多、去重与融合成本 |

Sparse 不只指 BM25，也包括学习得到的稀疏表示。Hybrid 的收益取决于候选互补性，不是简单把两路数量相加。

对同一问题记录三种集合：只被 Dense 命中的相关块、只被 Sparse 命中的相关块、两者都命中的相关块。

<a id="rag-3-7"></a>

## 7. Top-k、阈值与过滤

$$
D_{allowed}=\{d\in D:authorized(user,d)\land metadata\_match(q,d)\}
$$

$$
C=TopK\{d\in D_{allowed}:s(q,d)\ge\tau\}
$$

上述写法适用于相似度越大越好的分数。距离越小越好时不等号方向相反。

- Top-k 控制数量，不保证候选包含答案。
- 阈值控制最低分，但阈值不可在不同模型、语料或距离定义间直接复用。
- 元数据过滤可表达日期和文档类型；权限过滤来自可信授权上下文。
- 先在全库取 k 条再后过滤，可能既暴露越权内容，又使合法候选不足。
- 增大 k 通常增加覆盖，也会增加重排和上下文处理成本。

无候选要保留为明确状态，不能为凑够 k 条而放宽租户或权限限制。

<a id="rag-3-8"></a>

## 8. 检索评测集与难负例

每条样本至少记录：

```text
query_id, query, corpus_version, auth_scope,
relevant_document_ids, relevant_chunk_ids,
answerable, query_type, annotation_basis
```

难负例例子：同产品不同版本、同制度不同员工范围、同编号不同年度、主题相近但缺少所问字段。

标注不完整会把未标注的真相关结果误判为负例；明确是否使用完整相关集或仅有部分已知证据。切分策略变化时，优先通过原文位置重新映射标签，不能继续使用已失效的 Chunk ID。

数据拆分按来源、文档族或时间控制泄漏，避免同一问法的近重复出现在调优集与测试集。

<a id="rag-3-9"></a>

## 9. 非对称、多语言与领域适配

- **对称检索**：句子找近义句，输入两端形式相似。
- **非对称检索**：短问题找长答案段落，两端任务角色不同。
- **多语言检索**：查询与文档语言可能不同，需单独测试跨语言子集。
- **领域适配**：通过领域数据训练或微调表示，必须隔离最终测试集。

常见对比学习目标：

$$
\mathcal L_q=-\log
\frac{\exp(s(q,d^+)/\tau)}
{\exp(s(q,d^+)/\tau)+\sum_j\exp(s(q,d_j^-)/\tau)}
$$

这里 $\tau>0$ 是训练温度，不是答案生成温度。Hard Negative 应难以区分但确实不相关；漏标的正例作为负例会损害训练。

<a id="rag-3-10"></a>

## 10. 加权融合与 RRF

加权分数融合：

$$
s(d)=\alpha\tilde s_{dense}(d)+(1-\alpha)\tilde s_{sparse}(d)
$$

$\tilde s$ 必须有明确归一化或校准方式。BM25 分数与余弦分数范围不同，不能默认直接相加；按查询做 Min-Max 也可能因离群值不稳定。

RRF（Reciprocal Rank Fusion）只使用排名：

$$
RRF(d)=\sum_{r:d\in L_r}\frac{w_r}{c+rank_r(d)}
$$

排名从 1 开始，$c>0$ 为平滑常数，$w_r$ 为检索路权重；未出现在某一路列表中的文档贡献 0。

例如 `c=60`，A 在两路中排名 1、3，B 排名 2、1：

$$
s_A=\frac1{61}+\frac1{63},\qquad
s_B=\frac1{62}+\frac1{61}
$$

B 的融合分数略高。`60` 是演示参数，不是所有任务的最优值。RRF 避免直接比较原始分数，但会丢弃分数差距信息，仍需调候选预算与权重。

---

<a id="rag-3-practice"></a>

## 11. 实践与验收

<a id="rag-3-practice-1"></a>

### 实践 1：BM25、Dense 与 Hybrid 基线

固定切分、权限范围、问题和证据标签，分别运行三种检索。报告 Recall@K、MRR、查询延迟、索引大小与建库时间；相关指标定义见[第八章](八、评测集、指标、错误分析与持续优化.md#rag-8-3)。

保存每条 Query 的候选 ID、分数、排名、模型与索引版本，不只保存宏观平均值。

<a id="rag-3-practice-2"></a>

### 实践 2：四类查询失败分析

构造专有名词、同义改写、数字编号、主题相关但答案错误四个子集。为每类报告哪一路召回补回证据，以及 Hybrid 是否引入更多难负例。

验收：能够区分“召回到了相似文本”和“召回到了能回答问题的文本”。

<a id="rag-3-practice-3"></a>

### 实践 3：表示版本迁移

分别修改模型修订、查询/文档前缀、归一化配置，记录表示空间身份变化。文档编码变化时建立新索引，与旧索引并行验证后切换。

验收：不把新查询向量直接写入或混查未经验证的旧空间；保留旧版本可回滚，迁移收益有固定评测支持。

[返回学习清单](学习清单.md#rag-list-embedding-retrieval)
