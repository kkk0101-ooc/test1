# 六、SFT、偏好学习与 RL 数据接口

[返回学习清单](学习清单.md#agent-data-list-training-export)

目标：把同一批原始轨迹导出为不同训练目标需要的数据，保持上下文、监督位置、奖励来源与原始划分一致。

本章讨论数据接口，不展开优化算法；训练方法见 [LLM 后训练与强化学习](../LLM后训练与强化学习/学习清单.md)。

## 小主题导航

- [1. 原始轨迹与训练表示](#agent-data-export-representation)
- [2. SFT Loss Mask 与标签对齐](#agent-data-export-sft)
- [3. 片段、截断与 Packing](#agent-data-export-segments)
- [4. chosen/rejected 的可比性](#agent-data-export-preference)
- [5. RL 记录、策略身份与奖励](#agent-data-export-rl)
- [6. 导出溯源与实践验收](#agent-data-export-practice)

---

<a id="agent-data-export-representation"></a>

## 1. 原始轨迹与训练表示

```text
Task + 真实交互日志 + 独立验证
  ├── SFT：选择要模仿的 Assistant 输出
  ├── Preference：选择同条件下有证据的相对偏好
  └── RL：保存策略动作、环境反馈、奖励与终止信息
```

训练样本至少保留 `sample_id`、`task_id`、`run_id`、`split`、导出规则版本及验证证据引用。来源不同的样本不要只用最终文本内容混合后丢失身份。

对话格式示意：

```text
System：系统要求与工具定义
User：任务
Assistant：工具调用 read_file(arguments)
Tool：与 tool_call_id 对应的真实返回
Assistant：工具调用 edit_file(arguments)
Tool：实际执行结果
Assistant：最终提交
```

目标模型可能使用不同的角色 Token、工具序列化与结束标记。应使用对应 Tokenizer / Chat Template，不自行拼接一种“通用格式”后默认所有模型兼容。

<a id="agent-data-export-sft"></a>

## 2. SFT Loss Mask 与标签对齐

$$
\mathcal L_{\mathrm{SFT}}
=-\frac{1}{\sum_t m_t}\sum_t m_t
\log p_\theta(x_t\mid x_{<t}),\qquad m_t\in\{0,1\}
$$

要求 $\sum_t m_t>0$。该式按受监督 Token 平均，长轨迹通常贡献更多 Token；若先按轨迹平均再取均值，权重口径会不同。

| Token 来源 | 通常是否监督 | 原因 |
|---|---|---|
| System / User | 否 | 作为输入条件 |
| 工具 Observation | 否 | 是环境反馈，不是策略动作 |
| 正确 Assistant 工具调用与参数 | 是 | 部署时需要模型生成 |
| 正确 Assistant 最终答案 | 是 | 属于模型交付 |
| Padding | 否 | 不是真实序列 |
| 已标明的错误 Assistant 动作 | 不作正向模仿 | 可作为后续纠错上下文 |

“不计算 Loss”不等于“不允许关注”。工具反馈虽然屏蔽监督，仍应作为后续动作可见的上下文。

一个已知 Token 边界时的标签构造例子：

```python
def make_labels(input_ids, supervise_mask, attention_mask):
    if not (len(input_ids) == len(supervise_mask) == len(attention_mask)):
        raise ValueError("token and mask lengths must match")
    labels = [
        token if supervise and visible else -100
        for token, supervise, visible in zip(
            input_ids, supervise_mask, attention_mask
        )
    ]
    if labels:
        labels[0] = -100
    if not any(label != -100 for label in labels):
        raise ValueError("sample has no supervised target")
    return labels


ids = [10, 11, 20, 21, 30, 31, 0]
supervise = [0, 0, 1, 1, 0, 1, 0]
visible = [1, 1, 1, 1, 1, 1, 0]
assert make_labels(ids, supervise, visible) == [-100, -100, 20, 21, -100, 31, -100]
```

这里的 Token ID 仅用于展示 Mask。真实边界应来自模板提供的 Assistant Mask 或经验证的 Token 范围，不能假定每条消息单独编码后再拼接与完整模板编码完全相同。

### 标签移位

对于在模型内部执行移位的 Causal LM，传入的 `labels` 与 `input_ids` 对齐。内部通常比较：

```text
logits[..., :-1, :] ↔ labels[..., 1:]
```

不要在外部提前移位后又让模型再移位。若手写 Loss，就由自己的实现完成且只完成一次对齐。

<a id="agent-data-export-segments"></a>

## 3. 片段、截断与 Packing

| 导出粒度 | 优势 | 必要上下文 |
|---|---|---|
| 整轨迹 | 学习长程衔接 | 完整交互与任务约束 |
| 按轮次 | 控制样本长度 | 该轮动作生成前的实际上下文 |
| 局部纠错 | 强化特定恢复技能 | 错误状态、真实反馈与正确修正 |

失败轨迹可用于生成纠错示范，但必须区分原始执行与人工/模型修订。修订动作需要重新执行验证，不能沿用原动作的 Observation 假装修订发生过。

截断时检查：

- 是否切断 JSON 工具参数或结束标记。
- 是否留下调用却丢失返回，或留下返回却丢失调用。
- 是否删除决定动作所需的权限、错误或状态。
- 是否把未完成片段误标为完整成功轨迹。

Packing 若要保持多个样本独立，应采用支持样本边界的 Attention 与位置处理，并屏蔽跨样本预测边界。只在样本之间插入 EOS，不保证后一个样本无法看到前一个样本。

<a id="agent-data-export-preference"></a>

## 4. chosen/rejected 的可比性

基本形式：

$$
(x,y^+,y^-,\mathrm{reason},\mathrm{evidence})
$$

比较条件至少相同：任务、初态、工具权限和可比预算。先比较目标与硬约束，再按照预先声明的效率规则比较。

| 候选关系 | 处理 |
|---|---|
| 成功且合规 vs 明确失败 | 可形成有证据的偏好 |
| 都成功，成本有稳定差异 | 可按已冻结的效率规则比较 |
| 都失败但有明确部分目标差异 | 仅在 Rubric 定义相对质量时比较 |
| 分数接近、证据不足或不可比较 | 保留平局/不确定，不强行造对 |

整轨迹偏好比较同任务下的两次交互；局部动作偏好要求动作生成前的状态相同，不能把不同上下文下的两个动作直接作为一对。

DPO 常见目标为：

$$
\mathcal L_{\mathrm{DPO}}
=-\log\sigma\left(\beta\left[
\log\frac{\pi_\theta(y^+\mid x)}{\pi_{\mathrm{ref}}(y^+\mid x)}
-\log\frac{\pi_\theta(y^-\mid x)}{\pi_{\mathrm{ref}}(y^-\mid x)}
\right]\right)
$$

在多轮 Agent 数据里，$\log\pi(y\mid x)$ 的实现应对应策略生成的动作 Token，在每步真实上下文条件下求和；Observation 影响后续条件，但通常不作为策略生成内容计入。

不同候选有不同 Observation，因此需要明确支持多轮动作 Mask 的实现，不能仅把全部日志塞入普通文本 `chosen/rejected` 字段就认为训练含义正确。

<a id="agent-data-export-rl"></a>

## 5. RL 记录、策略身份与奖励

常见记录：

| 字段 | 用途 |
|---|---|
| `policy_version` | 说明谁生成了动作 |
| `context_ref` / `action_tokens` | 还原动作及其条件 |
| `reward` / `reward_source` / `verifier_version` | 追踪奖励证据 |
| `terminated` / `truncated` | 区分环境终止与外部截断 |
| `old_logprobs` | 在算法要求时计算概率比 |
| `value` / `advantage` | 由具体算法决定是否需要 |

动作概率必须注明是模型原始分布还是经过 Temperature、Top-k / Top-p 处理后的行为分布；其含义应与训练算法要求一致。

例如概率比：

$$
r_t(\theta)
=\exp\left(\log\pi_\theta(a_t\mid c_t)
-\log\pi_{\mathrm{behavior}}(a_t\mid c_t)\right)
$$

旧策略记录不完整时不能事后猜测 `old_logprobs`。旧版本生成的数据属于该旧策略；在线采集不自动意味着对当前策略 On-policy。

奖励可以来自最终结果或过程检查，但不要把“格式合法”“调用成功”“目标完成”当成同一奖励。硬性权限约束应独立检查，不能任由高结果分抵消越权行为。

预算截断后是否 Bootstrap 取决于环境和算法定义，应保留足够信息，不把所有停止都写成同一种 `done`。

<a id="agent-data-export-practice"></a>

## 6. 导出溯源与实践验收

```text
原始轨迹 → 监督动作选择 → 模板与 Tokenizer → Token + Mask
          → 导出版本 → 样本 ID 与来源索引
```

1. 从同一批轨迹导出 SFT 样本、偏好对和奖励记录。
2. 解码每个 Token，并并列展示角色、监督 Mask 与标签。
3. 检查工具参数被监督、工具反馈只作条件、Padding 被屏蔽。
4. 检查偏好对同源、可比、证据可追溯，且没有跨划分。
5. 检查无监督 Token、边界截断、空偏好和未知策略版本等案例。

- [ ] 导出样本可以反查原运行、验证与筛选理由。
- [ ] Chat Template、Tokenizer、Mask 规则都有版本。
- [ ] 能解释移位只发生一次及 Observation 为什么仍可被关注。
- [ ] 数据导出成功与实际训练效果验证分开报告。

[返回学习清单](学习清单.md#agent-data-list-training-export)
