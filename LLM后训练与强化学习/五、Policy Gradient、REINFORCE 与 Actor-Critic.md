# 五、Policy Gradient、REINFORCE 与 Actor-Critic

[返回学习清单](学习清单.md#posttrain-list-policy-gradient)

目标：理解不可微采样如何产生策略梯度，手算 Baseline 与 GAE，并正确切断目标分支的梯度。

## 小主题导航

- [1. Log-derivative Trick 与策略梯度](#pt-pg-derivation)
- [2. REINFORCE 与停止梯度](#pt-pg-reinforce)
- [3. Baseline 与方差](#pt-pg-baseline)
- [4. Actor、Critic 与 Reward Model](#pt-pg-actor-critic)
- [5. GAE 与轨迹边界](#pt-pg-gae)
- [6. 归一化、熵与重要性采样](#pt-pg-normalization)
- [7. 最小实现与验收](#pt-pg-practice)

---

<a id="pt-pg-derivation"></a>

## 1. Log-derivative Trick 与策略梯度

先考虑有限轨迹、$\gamma=1$，环境和奖励函数不显式依赖策略参数：

$$
J(\theta)=\sum_\tau p_\theta(\tau)R(\tau)
$$

利用：

$$
\nabla_\theta p_\theta(\tau)=p_\theta(\tau)\nabla_\theta\log p_\theta(\tau)
$$

得到：

$$
\nabla_\theta J=\mathbb E_{\tau\sim\pi_\theta}\left[R(\tau)\nabla_\theta\log p_\theta(\tau)\right]
$$

环境转移不依赖 $\theta$，所以：

$$
\nabla_\theta\log p_\theta(\tau)=\sum_t\nabla_\theta\log\pi_\theta(a_t\mid h_t)
$$

去掉当前动作无法影响的过去奖励，可使用 Reward-to-go：

$$
\nabla_\theta J=\mathbb E\left[\sum_t\nabla_\theta\log\pi_\theta(a_t\mid h_t)G_t\right]
$$

对离散 Token、外部测试或工具执行都不需要反向传播；可微对象是**模型对已经采到的动作给出的 Log-prob**。

若严格定义 $J=\mathbb E[\sum_t\gamma^t r_t]$，使用从 $t$ 开始相对折扣的 $G_t$ 时，有限轨迹推导还包含外部权重 $\gamma^t$。不能无说明地混用不同折扣目标；本章 Actor 示例采用 $\gamma=1$。

<a id="pt-pg-reinforce"></a>

## 2. REINFORCE 与停止梯度

采样 $B$ 条轨迹，用实际回报构造最小化 Loss：

$$
\mathcal L_{\mathrm{actor}}=-\frac1B\sum_i\sum_t\log\pi_\theta(a_{i,t}\mid h_{i,t})\operatorname{stopgrad}(G_{i,t}-b_{i,t})
$$

- 优势为正：梯度倾向提高该动作相对概率。
- 优势为负：梯度倾向降低该动作相对概率。
- 参数共享和 Softmax 耦合使多个动作共同变化，不能保证一次更新后每个样本概率都严格按此变化。

应固定或停止梯度的对象包括：采样动作、奖励、Actor 使用的优势、旧策略概率与冻结 Reference。

不要写成对采样 Token ID 求导，也不要把 `argmax` 当成连续训练路径。

### 序列和 Token 归约

上式按轨迹平均、轨迹内求和，对应轨迹目标的估计。若改成全体 Token 平均或每条轨迹长度平均，会改变尺度或相对权重；长短序列混合时尤其要显式说明。

<a id="pt-pg-baseline"></a>

## 3. Baseline 与方差

给定状态，若 $b(s)$ 不依赖当前动作：

$$
\mathbb E_{a\sim\pi}[b(s)\nabla_\theta\log\pi_\theta(a\mid s)]
=b(s)\nabla_\theta\sum_a\pi_\theta(a\mid s)=0
$$

因此减去合适 Baseline 不改变期望策略梯度，可降低方差。任意糟糕 Baseline 并不保证降低方差。

常用：

$$
b(s)=V_\phi(s),\qquad\hat A_t=G_t-V_\phi(s_t)
$$

当 Baseline 由同一批样本估计时，要检查它是否通过当前动作/奖励依赖该样本；“同批均值”不能直接套用独立 Baseline 的无偏证明。组相对方法的有限组效应见 [GRPO](九、GRPO、组相对优势与%20RLVR.md#pt-grpo-advantage)。

<a id="pt-pg-actor-critic"></a>

## 4. Actor、Critic 与 Reward Model

| 角色 | 输入/输出 | 学习内容 |
|---|---|---|
| Actor | 历史 → 动作分布 | 应该怎么行动 |
| Critic | 状态/历史 → 未来回报估计 | 继续按当前策略会有多好 |
| Reward Model | 提示、回答或步骤 → 评分 | 按偏好标准如何评分 |

一个完整回答的奖励为 1，不意味着每个前缀的 Value 都为 1。前缀价值是从该前缀继续采样后的期望回报，还会随策略改变。

价值损失的一种形式：

$$
\mathcal L_V=\frac12\mathbb E_t\left[(V_\phi(s_t)-\operatorname{stopgrad}(\hat G_t))^2\right]
$$

包含熵奖励的总 Loss 可写为：

$$
\mathcal L=\mathcal L_{\mathrm{actor}}+c_V\mathcal L_V-c_H\mathcal H(\pi_\theta)
$$

若共享 Backbone，Value Loss 也可能更新共享表示；即便如此，Actor 中的优势仍应按算法定义 Detach，避免混入不是策略梯度的目标导数。

<a id="pt-pg-gae"></a>

## 5. GAE 与轨迹边界

用 $b_t$ 表示该转移是否允许 Bootstrap，用 $c_t$ 表示是否能继续递推到同一条采样片段的下一步：

$$
\delta_t=r_t+\gamma b_t V_{\mathrm{old}}(s_{t+1})-V_{\mathrm{old}}(s_t)
$$

$$
\hat A_t=\delta_t+\gamma\lambda c_t\hat A_{t+1}
$$

| 位置 | $b_t$ | $c_t$ |
|---|---:|---:|
| 同一连续片段内部 | 1 | 1 |
| 真正终止 | 0 | 0 |
| 片段末尾被截断，任务本可继续 | 1 | 0 |
| Padding | 不参与计算 | 0 |

若只有自然终止且没有片段截断，二者可同时写为 $1-d_t$。但把截断后的新 Episode 拼接进递推是错误的。

- $\lambda=0$：一步 TD 优势。
- $\lambda=1$：完整终止轨迹中，得到 $G_t-V(s_t)$。
- 中间值：混合多步估计，在 Critic 误差与回报方差之间权衡。

用于价值拟合的 Lambda-return 可构造为：

$$
\hat G_t=\hat A_t+V_{\mathrm{old}}(s_t)
$$

在 PPO 一轮更新中，这些旧价值、优势和回报目标通常固定。

<a id="pt-pg-normalization"></a>

## 6. 归一化、熵与重要性采样

### 优势归一化

$$
\tilde A_t=\frac{\hat A_t-\mu_A}{\sigma_A+\varepsilon}
$$

需说明统计范围：单任务、组、Batch 还是全局多卡；不包含 Padding。它可以改善数值尺度，也会改变样本相对权重和实际更新，不能把所有归一化方式视为等价。

奖励重缩放还会改变其相对 KL、Entropy 和 Value Loss 的比例。

### 熵

$$
\mathcal H(\pi(\cdot\mid s))=-\sum_a\pi(a\mid s)\log\pi(a\mid s)
$$

熵奖励鼓励分布不过早塌缩，但高熵不等于任务探索有效。大词表全分布熵与采样动作上的 `-log_prob` 估计也需区分。

### 重要性采样

$$
\mathbb E_{a\sim\pi}[f(a)]=\mathbb E_{a\sim\mu}\left[\frac{\pi(a)}{\mu(a)}f(a)\right]
$$

要求目标分布被行为分布覆盖。长轨迹概率比乘积可能使方差爆炸；PPO 的局部裁剪替代目标不是任意 Off-policy 数据的万能校正器。

<a id="pt-pg-practice"></a>

## 7. 最小实现与验收

### REINFORCE 的梯度方向

```python
import torch

torch.manual_seed(0)
logits = torch.tensor([[0.0, 0.0]], requires_grad=True)
action = torch.tensor([0])
advantage = torch.tensor([1.0])
log_prob = logits.log_softmax(-1).gather(-1, action[:, None]).squeeze(-1)
loss = -(log_prob * advantage.detach()).mean()
loss.backward()
assert logits.grad[0, 0] < 0
assert logits.grad[0, 1] > 0
```

梯度下降减去负梯度，因而提高动作 0 的 Logit。把优势换为 $-1$ 应反转方向。

### 不带 Padding 的单片段 GAE

```python
import torch

@torch.no_grad()
def gae_segment(rewards, values, next_values, bootstrap, trace, gamma=1.0, lam=1.0):
    advantages = torch.zeros_like(rewards)
    carry = torch.zeros((), dtype=rewards.dtype, device=rewards.device)
    for t in reversed(range(len(rewards))):
        delta = rewards[t] + gamma * bootstrap[t] * next_values[t] - values[t]
        carry = delta + gamma * lam * trace[t] * carry
        advantages[t] = carry
    return advantages, advantages + values

rewards = torch.tensor([0.0, 1.0])
values = torch.tensor([0.2, 0.4])
next_values = torch.tensor([0.4, 0.0])
advantages, returns = gae_segment(
    rewards, values, next_values,
    torch.tensor([1.0, 0.0]), torch.tensor([1.0, 0.0]),
)
assert torch.allclose(advantages, torch.tensor([0.8, 0.6]))
assert torch.allclose(returns, torch.ones(2))
```

批量实现应先按真实片段边界处理，并跳过 Padding；截断片段的 `next_values[-1]` 必须来自截断前最后的真实后继状态，而不是环境重置后的新状态。

- [ ] 能推导无需对离散动作或工具求导的原因。
- [ ] 能证明动作无关 Baseline 不改变期望梯度。
- [ ] 能区分奖励模型评分与价值模型估计。
- [ ] 能测试单步终止、完整多步、人工截断和 Padding。
- [ ] 能在相同环境比较有无 Baseline 的梯度波动与学习曲线。
