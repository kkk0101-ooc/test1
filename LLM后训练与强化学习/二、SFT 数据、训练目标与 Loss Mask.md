# 二、SFT 数据、训练目标与 Loss Mask

[返回学习清单](学习清单.md#posttrain-list-sft)

目标：从原始对话构造正确的 Token、Labels 与 Mask，确认模型到底在模仿哪些位置。

## 小主题导航

- [1. 数据结构与工具对话](#pt-sft-data)
- [2. Chat Template 与角色边界](#pt-sft-template)
- [3. SFT 目标、Teacher Forcing 与 Shift](#pt-sft-objective)
- [4. Attention Mask 与 Loss Mask](#pt-sft-mask)
- [5. Token 平均、样本平均与 Packing](#pt-sft-reduction)
- [6. 数据质量与划分](#pt-sft-quality)
- [7. 最小张量实践与验收](#pt-sft-practice)

---

<a id="pt-sft-data"></a>

## 1. 数据结构与工具对话

### Instruction/Input/Output

```json
{
  "instruction": "计算两个整数的和，只输出结果。",
  "input": "2 和 3",
  "output": "5"
}
```

最终必须映射到模型训练时使用的提示与回答格式，字段名称本身不决定模型输入。

### Messages

```json
{
  "messages": [
    {"role": "system", "content": "按用户要求计算，必要时使用工具。"},
    {"role": "user", "content": "2 加 3 等于多少？"},
    {"role": "assistant", "content": "5"}
  ]
}
```

### 工具调用轨迹

工具数据至少保留：工具名、参数、调用 ID、对应返回值和最终回答。

```text
user:      查询 2 + 3
assistant: tool_call(id=c1, name=add, arguments={a:2,b:3})
tool:      tool_call_id=c1, result=5
assistant: 结果是 5。
```

具体 `tool_calls` 字段和参数编码服从目标模型及框架的模板约定；不要把一种接口的 JSON 原样套给所有模型。

外部工具结果是条件信息；模型生成的工具名与参数通常属于需要监督的 Assistant 动作。

<a id="pt-sft-template"></a>

## 2. Chat Template 与角色边界

原始消息经模板转换，可能变成：

```text
[BOS][SYSTEM]...[END_TURN][USER]...[END_TURN]
[ASSISTANT]工具调用...[END_TURN][TOOL]5[END_TURN]
[ASSISTANT]结果是 5。[EOS]
```

以上是示意符号，不是某个模型的真实特殊 Token。

必须核对：

1. 模板是否已经插入 BOS/EOS，后续 Tokenization 是否又重复添加。
2. 训练完整 Assistant 回答时，是否误加了一个等待生成的新 Assistant 前缀。
3. 生成提示是否以目标模型所需的 Assistant 前缀结束。
4. 多轮对话中的结束轮次 Token 与整段终止 Token 是否不同。
5. 模板是否支持 Assistant Mask；不能只凭配置名假定返回正确。

角色边界应来自结构化消息与模板元数据，不应依赖在文本中搜索 `assistant:` 等可被正文重复出现的字符串。

<a id="pt-sft-objective"></a>

## 3. SFT 目标、Teacher Forcing 与 Shift

对完整序列 $z_{1:T}$，令 $m_t$ 标记第 $t$ 个目标 Token 是否监督：

$$
\mathcal L_{\mathrm{SFT}}=-\frac{\sum_{i}\sum_{t=2}^{T}m_{i,t}\log\pi_\theta(z_{i,t}\mid z_{i,<t})}{\sum_i\sum_{t=2}^{T}m_{i,t}}
$$

Teacher Forcing：每个位置条件于数据中的真实历史 Token，不使用上一个位置的采样结果作为训练输入。

| 张量 | 形状 | 含义 |
|---|---|---|
| `input_ids` | `[B,T]` | 完整输入 Token |
| `attention_mask` | `[B,T]` | 常见接口中标记非 Padding |
| `labels` | `[B,T]` | 与完整序列同位置，忽略处为 `-100` |
| `logits` | `[B,T,V]` | 各输入位置预测下一 Token 的分数 |
| `shift_logits` | `[B,T-1,V]` | 去掉最后一个预测位置 |
| `shift_labels` | `[B,T-1]` | 去掉第一个目标位置 |

常见因果语言模型内部完成：

```text
logits[:, :-1]  对齐  labels[:, 1:]
```

若调用模型的内置 Loss，先确认它是否自动 Shift；不能调用者和模型各移一次。

### 第一个回答 Token 由谁预测

```text
输入序列：[BOS, 问题, ASSISTANT_START, 答案, EOS]
监督目标：[忽略, 忽略, 忽略,          答案, EOS]
```

`ASSISTANT_START` 位置的 Logits 预测“答案”。所以应按**目标 Token 的角色**决定标签，而不是按 Logits 所在输入位置的角色直接掩码。

<a id="pt-sft-mask"></a>

## 4. Attention Mask 与 Loss Mask

| Mask | 约束 | 不代表什么 |
|---|---|---|
| Causal Mask | 不能读取未来 | 不自动排除用户标签 |
| Padding Attention Mask | 不读取填充位置 | 不必然屏蔽填充位置的 Loss |
| Loss Mask | 哪些目标计算损失 | 不切断这些输入对后续预测的作用 |

Assistant-only 的一种约定：

| 目标内容 | 是否计算 SFT Loss |
|---|---|
| System、User 内容 | 否 |
| 模型生成的工具调用 | 是 |
| Tool Observation | 否 |
| Assistant 最终回答 | 是 |
| Assistant 有效结束 Token | 按模板约定，通常是 |
| Padding | 否 |

“用户 Token 不计算 Loss”不等于“用户内容无梯度影响”：后续回答的损失仍会通过 Attention 反向传播到处理用户输入的网络计算。

### 多轮监督

- **所有 Assistant 轮次**：同时学习工具调用、中间可见回复与最终回答。
- **仅最后一轮**：前面轮次只作条件，最后回答提供直接监督。

两者训练目标不同。若只监督最终回答，不应声称已经直接监督了此前工具参数。

### EOS、PAD 与截断

- PAD 与 EOS 可能共用 Token ID，应依据实际 Padding 位置屏蔽，而不是把所有该 ID 都设为 `-100`。
- 回答全部被截掉的样本没有有效监督，应在数据阶段报告并处理。
- 截断工具调用 JSON 会破坏动作，截断正确答案可能把“不完整回答”误当作正例。
- 全部标签被 Mask 时，平均交叉熵可能产生 NaN；不应靠把分母改为 1 静默接受无效数据。

<a id="pt-sft-reduction"></a>

## 5. Token 平均、样本平均与 Packing

令第 $i$ 条回答有 $n_i$ 个有效 Token，负对数概率为 $\ell_{i,t}$。

按 Token 平均：

$$
\mathcal L_{\mathrm{token}}=\frac{\sum_i\sum_t m_{i,t}\ell_{i,t}}{\sum_i n_i}
$$

先按样本平均：

$$
\mathcal L_{\mathrm{sample}}=\frac1B\sum_i\frac{\sum_t m_{i,t}\ell_{i,t}}{n_i}
$$

前者给每个有效 Token 相同权重，长回答贡献更多；后者让每条回答总权重相同。两者不是仅在日志单位上不同。

### Sequence Packing

将多条短样本拼入一个长序列可以减少 Padding，但独立样本需要明确边界。

对位置 $i,j$，一种隔离规则是：

$$
\operatorname{visible}(i,j)=\mathbf1[j\le i]\,\mathbf1[\operatorname{sample}(i)=\operatorname{sample}(j)]
$$

同时处理边界目标、位置编号与模型支持的 Attention 实现。只有 EOS 或重置 Position ID，不会自动阻止跨样本 Attention。

若有意允许跨样本读取，应把它作为训练协议说明，而不是误认为与逐样本训练完全等价。

<a id="pt-sft-quality"></a>

## 6. 数据质量与划分

```text
登记来源与许可
-> 清理隐私、凭证、模板残留与错误示范
-> 精确/近重复聚类
-> 按任务来源、仓库、模板族或时间划分集合
-> 模板化与 Tokenization
-> 检查 Mask、长度、截断和动作有效性
```

需区分：

- 正确答案：最终结果正确。
- 正确轨迹：动作合法，证据确实支持最终结果。
- 流畅解释：语言自然，但可能包含虚构步骤或不成立的推理。

不能用流畅解释替代可验证示范，也不能把失败工具调用直接标为正确行为。

统计至少包含：任务族、难度、长度分位数、有效监督 Token 数、截断率、去重率、全 Mask 样本数、集合之间的任务重叠。

<a id="pt-sft-practice"></a>

## 7. 最小张量实践与验收

以下代码直接对合成 Logits 计算 Loss，不调用模型内置 Loss，因此 Shift 只在这里发生一次。

```python
import torch
import torch.nn.functional as F

torch.manual_seed(0)
input_ids = torch.tensor([[1, 2, 3, 4, 5, 0]])
labels = torch.tensor([[-100, -100, -100, 4, 5, -100]])
logits = torch.randn(1, 6, 8, requires_grad=True)

shift_logits = logits[:, :-1, :].contiguous()
shift_labels = labels[:, 1:].contiguous()
valid = shift_labels.ne(-100)
assert valid.sum().item() == 2
assert shift_labels[valid].tolist() == [4, 5]

loss_sum = F.cross_entropy(
    shift_logits.reshape(-1, 8),
    shift_labels.reshape(-1),
    ignore_index=-100,
    reduction="sum",
)
loss = loss_sum / valid.sum()
loss.backward()

assert torch.isfinite(loss)
assert logits.grad[0, 2].abs().sum() > 0
assert logits.grad[0, 3].abs().sum() > 0
assert torch.count_nonzero(logits.grad[0, [0, 1, 4, 5]]) == 0
```

此处被屏蔽的 **Logits 位置**梯度为零，不代表真实 Transformer 对应的输入隐藏状态梯度都为零。

### 从张量检查到最小训练

1. 打印单轮、多轮、工具轨迹的 Token 字符串、角色、标签和有效位置。
2. 用少量干净训练样本做过拟合检查，确认优化器确实更新预期参数。
3. 用固定生成协议检查是否能输出完整答案、合法工具参数和正确结束 Token。
4. 在独立验证任务上比较全序列监督与 Assistant-only，不能只比较不同目标的 Loss 大小。

- [ ] 能解释第一个回答 Token 的预测位置。
- [ ] 能保留真实 EOS、排除 Padding，并拒绝全 Mask 样本。
- [ ] 能说明工具 Observation 作为条件但不直接作为动作标签。
- [ ] 能说明两种 Loss 归约对长回答权重的影响。
- [ ] 能检查 Packing 是否真的隔离样本。

后续概率计算见[训练工程](十二、训练工程、可观测性与恢复.md#pt-engineering-logprob)。
