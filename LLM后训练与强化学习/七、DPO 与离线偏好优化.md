# 七、DPO 与离线偏好优化

[返回学习清单](学习清单.md#posttrain-list-dpo)

目标：从 KL 正则化策略推导 DPO，正确计算偏好对的回答概率，并用最小张量检查 Loss 与梯度。

## 小主题导航

- [1. 偏好数据与同条件比较](#pt-dpo-data)
- [2. 从最优策略到隐式奖励](#pt-dpo-derivation)
- [3. 标准 DPO Loss 与梯度](#pt-dpo-objective)
- [4. 回答 Log-prob、长度与 Reference](#pt-dpo-logprob)
- [5. Beta、覆盖与监控](#pt-dpo-monitoring)
- [6. IPO、ORPO、SimPO 与 KTO](#pt-dpo-variants)
- [7. 最小实现与验收](#pt-dpo-practice)

---

<a id="pt-dpo-data"></a>

## 1. 偏好数据与同条件比较

```text
prompt:   相同任务、上下文、工具与权限
chosen:   在明确定义的标准下更优的回答
rejected: 在相同标准下较差的回答
```

“更优”可以指正确性、任务完成度、偏好或多目标规则。必须明确优先级：不能一批以正确性为先，另一批只奖励更长更礼貌，却不记录标准变化。

检查：

- 是否真的是同一个 Prompt 和初始环境。
- chosen 是否确实优于 rejected；全错或全对候选不必强行组成偏好。
- 是否把答案泄漏进 Prompt 或把一侧回答截断成不同任务。
- 两侧的 Tokenization、EOS 与 Chat Template 是否一致。
- 同一任务的所有候选和偏好对是否位于同一数据划分。

静态偏好数据上的 DPO 是离线偏好优化，不应仅因为“离线”就等同于 Offline RL。

<a id="pt-dpo-derivation"></a>

## 2. 从最优策略到隐式奖励

考虑固定提示的 KL 正则化奖励目标：

$$
\max_\pi\;\mathbb E_{y\sim\pi}[r(x,y)]-\beta D_{\mathrm{KL}}(\pi\|\pi_{\mathrm{ref}})
$$

在可归一化和支持集条件满足时：

$$
\pi^*(y\mid x)=\frac{\pi_{\mathrm{ref}}(y\mid x)\exp(r(x,y)/\beta)}{Z(x)}
$$

移项得到：

$$
r(x,y)=\beta\log\frac{\pi^*(y\mid x)}{\pi_{\mathrm{ref}}(y\mid x)}+\beta\log Z(x)
$$

对同一 $x$ 的两个回答取差，$\beta\log Z(x)$ 抵消：

$$
r(x,y_w)-r(x,y_l)=\beta\left[\log\frac{\pi^*(y_w\mid x)}{\pi_{\mathrm{ref}}(y_w\mid x)}-\log\frac{\pi^*(y_l\mid x)}{\pi_{\mathrm{ref}}(y_l\mid x)}\right]
$$

将策略参数化为 $\pi_\theta$，代入 Bradley–Terry 偏好概率，就得到 DPO。

这解释了为什么不必先训练显式 Reward Model；并不意味着有限、带噪偏好数据一定能恢复真实奖励或全局最优策略。

<a id="pt-dpo-objective"></a>

## 3. 标准 DPO Loss 与梯度

定义：

$$
s_w=\log\pi_\theta(y_w\mid x)-\log\pi_{\mathrm{ref}}(y_w\mid x)
$$

$$
s_l=\log\pi_\theta(y_l\mid x)-\log\pi_{\mathrm{ref}}(y_l\mid x),\qquad z=\beta(s_w-s_l)
$$

$$
\boxed{\mathcal L_{\mathrm{DPO}}=-\mathbb E\log\sigma(z)}
$$

对一个偏好对：

$$
\frac{\partial\mathcal L}{\partial\log\pi_\theta(y_w\mid x)}=-\beta\sigma(-z),\qquad
\frac{\partial\mathcal L}{\partial\log\pi_\theta(y_l\mid x)}=\beta\sigma(-z)
$$

容易区分的偏好对梯度变小，尚未满足的偏好对获得更大权重。

### 为什么不是 chosen SFT 减去 rejected SFT

简单差分 $-\log\pi_\theta(y_w)+\log\pi_\theta(y_l)$ 没有 Reference 校正和依赖 Margin 的 Sigmoid 权重，不是标准 DPO。

隐式奖励可记为：

$$
\hat r_\theta(x,y)=\beta\log\frac{\pi_\theta(y\mid x)}{\pi_{\mathrm{ref}}(y\mid x)}
$$

它用于比较相对变化，不应当作跨模型已校准的“真实质量分”。

<a id="pt-dpo-logprob"></a>

## 4. 回答 Log-prob、长度与 Reference

标准序列概率：

$$
\log\pi_\theta(y\mid x)=\sum_{t=1}^{|y|}\log\pi_\theta(y_t\mid x,y_{<t})
$$

只累计回答目标，Prompt 为条件；EOS、特殊 Token 与多轮 Assistant 动作边界按数据协议确定，Padding 必须排除。

若将求和替换为：

$$
\frac1{|y|}\sum_t\log\pi_\theta(y_t\mid x,y_{<t})
$$

就改变了目标，不再是同一个标准 DPO。长度偏差应通过数据审计、对照或明确的方法变体处理，不能偷偷修改归约。

### Reference

- 标准 DPO 使用真正冻结的 Reference，常取 SFT 起点。
- 关闭正在训练的 Adapter 不保证恢复 SFT Reference。
- 若缓存 Reference Log-prob，缓存必须绑定回答 Token、Mask、模型与模板版本。
- 同一权重但 Dropout 状态不同，不保证初始 Log-prob 相同。

对模型完全一致、同输入、同确定性计算口径的情况：

$$
s_w=s_l=0\quad\Rightarrow\quad\mathcal L=\log2
$$

这是强有力的实现检查，但不是要求所有任意框架配置都自然满足。

<a id="pt-dpo-monitoring"></a>

## 5. Beta、覆盖与监控

### Beta 不是学习率

推导中 $\beta$ 是奖励与 KL 的相对系数；实际 DPO 中还决定 Sigmoid 输入和梯度尺度。改变 $\beta$ 同时影响目标参数化、饱和程度与优化动态，不能用一句“越大更新越大/越保守”概括所有有限训练结果。

### Margin 上升不保证 chosen 概率上升

例如两个序列 Log-prob 从：

```text
chosen:   -10 -> -11
rejected: -12 -> -15
```

chosen 的绝对概率下降，但二者差从 2 增大到 4。Reference 固定时，相对 Margin 可以改善。

每轮至少记录：

```text
chosen / rejected 平均 Log-prob
相对 Reference 的隐式奖励与 Margin
训练和验证偏好准确率
回答长度、截断比例
独立任务成功率、格式与通用能力回归
```

### 静态数据的覆盖限制

DPO 只直接观察数据中的候选。模型更新后生成新的失误形式，不一定被原偏好集覆盖。迭代采样可补充覆盖，但需保留旧任务族、困难任务和独立测试集。

<a id="pt-dpo-variants"></a>

## 6. IPO、ORPO、SimPO 与 KTO

| 方法 | 常见反馈形式 | 标准设定的 Reference | 主要区别 |
|---|---|---|---|
| DPO | 同提示偏好对 | 需要 | 对相对 Reference 的序列概率差做 Logistic Loss |
| IPO | 偏好对 | 需要 | 使用目标 Margin 的平方损失，缓解无界追求偏好分离的问题 |
| ORPO | 偏好对 | 不需独立 Reference | 示范 NLL 与偏好 Odds-ratio 惩罚联合训练 |
| SimPO | 偏好对 | 不需独立 Reference | 以长度归一化 Log-prob 构造奖励，并引入目标 Margin |
| KTO | 单回答的 desirable/undesirable 标签 | 常见设定需要 | 不要求显式成对标注，使用效用与参考比较 |

这是辨别数据与模型组件的导航，不是统一实现规范。阅读变体时应逐项写出它的 Loss、长度定义、参考项、超参数和归约；不能只改名称、沿用 DPO 公式。

<a id="pt-dpo-practice"></a>

## 7. 最小实现与验收

下例输入已经是回答 Token **求和后**的 Log-prob。

```python
import math
import torch
import torch.nn.functional as F

policy_chosen = torch.tensor([-2.0, -3.0], requires_grad=True)
policy_rejected = torch.tensor([-4.0, -5.0], requires_grad=True)
ref_chosen = policy_chosen.detach().clone()
ref_rejected = policy_rejected.detach().clone()
beta = 0.1

margin = (policy_chosen - ref_chosen) - (policy_rejected - ref_rejected)
loss = -F.logsigmoid(beta * margin).mean()
assert abs(loss.item() - math.log(2.0)) < 1e-6
loss.backward()
assert torch.all(policy_chosen.grad < 0)
assert torch.all(policy_rejected.grad > 0)
assert not ref_chosen.requires_grad
assert not ref_rejected.requires_grad
```

这里把 Log-prob 当作独立变量测试局部导数；真实模型中的回答概率共享参数，不保证每条回答的概率独立变化。

### 小规模实验

1. 从同一 SFT 模型生成候选，以可靠规则构造偏好对。
2. 在训练前抽查长度、截断、平局与标签错误。
3. 验证初始 Loss、Reference 冻结和回答 Mask。
4. 对照“原 SFT”“成功筛选后再 SFT”“DPO”。
5. 保持任务划分与评测预算一致，记录数据生成和验证成本。

- [ ] 能从最优策略关系解释隐式奖励。
- [ ] 能手算两个回答与 Reference 的四个 Log-prob。
- [ ] 能验证初始 $\log2$ 与 Policy-only 梯度。
- [ ] 能说明长度平均为什么改变标准目标。
- [ ] 能区分 Margin、chosen 概率与任务成功率。
