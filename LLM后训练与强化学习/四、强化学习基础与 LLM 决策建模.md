# 四、强化学习基础与 LLM 决策建模

[返回学习清单](学习清单.md#posttrain-list-rl-foundations)

目标：从状态、动作和奖励出发，区分回报与价值，并将语言生成和工具调用映射为决策过程。

## 小主题导航

- [1. MDP、策略与轨迹](#pt-rl-mdp)
- [2. Return、Value、Q 与 Advantage](#pt-rl-values)
- [3. Bellman、Monte Carlo 与 TD](#pt-rl-bellman)
- [4. On-policy、Off-policy 与价值型方法](#pt-rl-policy-data)
- [5. Token、回答与 Agent 决策](#pt-rl-llm)
- [6. 终止、截断与时间尺度](#pt-rl-boundaries)
- [7. 手算与验收](#pt-rl-practice)

---

<a id="pt-rl-mdp"></a>

## 1. MDP、策略与轨迹

马尔可夫决策过程：

$$
\mathcal M=(\mathcal S,\mathcal A,P,r,\gamma,p_0)
$$

| 符号 | 含义 |
|---|---|
| $s_t$ | 当前状态 |
| $a_t$ | 动作 |
| $P(s_{t+1}\mid s_t,a_t)$ | 状态转移分布 |
| $r_t$ | 执行动作后的即时奖励 |
| $\gamma\in[0,1]$ | 折扣因子 |
| $p_0$ | 初始状态分布 |
| $\pi_\theta(a_t\mid s_t)$ | 策略 |

马尔可夫性质要求：给定当前状态与动作，下一状态的分布不再需要更早历史。若“状态”只截取部分文本，未必满足这一条件。

轨迹：

$$
\tau=(s_0,a_0,r_0,s_1,a_1,r_1,\ldots,s_T)
$$

当环境与初始分布不依赖策略参数时：

$$
p_\theta(\tau)=p_0(s_0)\prod_{t=0}^{T-1}\pi_\theta(a_t\mid s_t)P(s_{t+1}\mid s_t,a_t)
$$

一个 Episode 是从初始化到任务结束的交互。探索是尝试不确定动作，利用是选择当前认为有利的动作；随机采样只提供探索机制，不保证探索有效。

<a id="pt-rl-values"></a>

## 2. Return、Value、Q 与 Advantage

回报是从当前开始的折扣奖励和：

$$
G_t=\sum_{k=t}^{T-1}\gamma^{k-t}r_k=r_t+\gamma G_{t+1}
$$

状态价值：

$$
V^\pi(s)=\mathbb E_\pi[G_t\mid s_t=s]
$$

动作价值：

$$
Q^\pi(s,a)=\mathbb E_\pi[G_t\mid s_t=s,a_t=a]
$$

优势：

$$
A^\pi(s,a)=Q^\pi(s,a)-V^\pi(s)
$$

| 量 | 问题 | 是单次采样值吗？ |
|---|---|---|
| $r_t$ | 这一步获得多少奖励？ | 可以是 |
| $G_t$ | 这次轨迹从现在起累计得到多少？ | 是 |
| $V^\pi(s)$ | 按策略继续，平均能得到多少？ | 是期望 |
| $Q^\pi(s,a)$ | 先选动作 $a$ 再继续，平均能得到多少？ | 是条件期望 |
| $A^\pi(s,a)$ | 这个动作比该状态的平均选择好多少？ | 是相对期望 |

因此不能从一条随机轨迹的一个回报直接得出真实 $V$ 或 $Q$；它只是样本估计。

在同一状态按策略平均：

$$
\mathbb E_{a\sim\pi}[A^\pi(s,a)]=0
$$

优势为负只代表比当前基线差，不一定代表最终任务失败。

<a id="pt-rl-bellman"></a>

## 3. Bellman、Monte Carlo 与 TD

### Bellman 期望关系

$$
V^\pi(s)=\mathbb E_{a\sim\pi,s'\sim P}[r(s,a,s')+\gamma V^\pi(s')]
$$

$$
Q^\pi(s,a)=\mathbb E_{s'\sim P}[r(s,a,s')+\gamma\mathbb E_{a'\sim\pi}Q^\pi(s',a')]
$$

终止状态的后续价值设为零。有限时域时，可将剩余时间包含在状态中。

### Monte Carlo

等 Episode 结束，以实际回报作为价值目标：

$$
V(s_t)\leftarrow V(s_t)+\eta(G_t-V(s_t))
$$

对完整的 On-policy 回报，目标不依赖另一个价值估计，通常方差较大。

### 一步 TD

$$
y_t^{\mathrm{TD}}=r_t+\gamma(1-d_t)V(s_{t+1})
$$

$$
\delta_t=y_t^{\mathrm{TD}}-V(s_t)
$$

以当前估计去构造新目标称为 Bootstrapping。它不必等待完整轨迹，但会受价值估计误差影响。

| 方法 | 目标 | 常见取舍 |
|---|---|---|
| MC | 完整采样回报 | 少 Bootstrap 偏差，回报方差可能大 |
| TD | 即时奖励加估计的未来价值 | 可快速更新，但依赖 Critic 质量 |
| 多步 TD/GAE | 不同长度回报的组合 | 调节偏差与方差 |

这些是典型趋势，不是对所有环境和估计器的严格优劣排序。

<a id="pt-rl-policy-data"></a>

## 4. On-policy、Off-policy 与价值型方法

- **行为策略 $\mu$**：实际产生样本。
- **目标策略 $\pi$**：希望评估或优化的策略。
- On-policy：二者一致，或算法允许的近似一致。
- Off-policy：二者不同，需要处理分布差异。

单步动作的重要性比：

$$
\rho_t=\frac{\pi(a_t\mid s_t)}{\mu(a_t\mid s_t)}
$$

它并不自动修正任意状态分布差异。完整轨迹比会包含多个时间步概率比的乘积，长轨迹中方差可能很大。

支持集要求：目标分布可能选到的动作，行为分布不能完全不覆盖，否则无法靠有限权重恢复未采到的部分。

### Q-learning 与 DQN

Q-learning 的一步目标：

$$
y_t=r_t+\gamma(1-d_t)\max_{a'}Q(s_{t+1},a')
$$

它使用最大动作价值而非当前策略的动作平均。DQN 以神经网络近似 $Q$，常配合经验回放与目标网络。

LLM 已经输出大词表上的策略概率，可直接利用预训练模型的 `log_prob` 做策略梯度；另外学习所有动作的可靠 Q 值与执行离散最大化往往困难，但不意味着价值型方法在语言任务中绝对不可用。

<a id="pt-rl-llm"></a>

## 5. Token、回答与 Agent 决策

### Token 级生成

$$
h_t=(x,y_{<t}),\qquad a_t=y_t
$$

$$
\log\pi_\theta(y\mid x)=\sum_t\log\pi_\theta(y_t\mid x,y_{<t})
$$

提示与已生成前缀构成策略可见历史，下一 Token 是动作，EOS 可以是结束动作。终局奖励常在最后一个动作后给出。

### 回答级 Contextual Bandit

将整个回答视为一个动作：

$$
x\sim\mathcal D,\qquad y\sim\pi_\theta(\cdot\mid x),\qquad R=R(x,y)
$$

它适合单次回答后直接评分的设定。Token 分解提供计算概率的方法，不一定要求为每个 Token 设计独立奖励。

### 多轮 Agent 与部分可观测性

```text
用户任务 -> 模型生成工具调用 -> 环境执行 -> Observation
         -> 模型根据历史继续决策 -> ... -> 终局结果
```

真实环境状态可能包含隐藏文件、服务内部状态或未知故障。策略只能使用可见历史 $h_t$ 或由它构造的状态估计，不能把环境真值默认当作可见输入。

外部 Observation 不属于模型采样动作，但会改变后续动作的条件分布。

<a id="pt-rl-boundaries"></a>

## 6. 终止、截断与时间尺度

| 事件 | Bootstrap 的依据 |
|---|---|
| 真正终止，如任务定义中的成功或失败 | 后续价值为零 |
| 采样器提前截断，但任务本来会继续 | 可用最终可见状态价值 Bootstrap |
| 剩余预算耗尽就是任务终点 | 按有限预算任务终止处理 |
| 环境异常 | 按事先定义的有效性、重试与计分协议处理 |

不是所有 `max_length` 都代表自然终止，也不是所有时间上限都必须 Bootstrap。任务定义必须先明确。

对 Token 级与工具级时间步，$\gamma$ 的含义不同：在 Token 级使用 $\gamma<1$ 会对较远的终局奖励更强折扣，可能形成长度偏好。

若希望比较不同执行耗时，工具级半马尔可夫建模还可按动作持续时间折扣，例如 $\gamma^{\Delta t}$；必须明确时间单位。

<a id="pt-rl-practice"></a>

## 7. 手算与验收

### 回报示例

$r=[0,1,2],\gamma=0.9$，真实终止：

$$
G_2=2,\qquad G_1=1+0.9\times2=2.8,\qquad G_0=0.9\times2.8=2.52
$$

### 一步 Bandit 的真实价值

两动作 $a,b$ 的奖励分别为 $2,0$，策略各以 $0.5$ 概率选择：

$$
Q(a)=2,\quad Q(b)=0,\quad V=1,\quad A(a)=1,\quad A(b)=-1
$$

采到 $a$ 的单次回报为 2，但策略的状态价值仍为 1。

### 实践

1. 用小型 Bandit 或 Gridworld 分别更新 MC 与 TD 价值，观察估计波动。
2. 对同一真实终止与人工截断轨迹手算 TD 目标。
3. 标注一条工具轨迹中的可见历史、模型动作、Observation 和奖励。

- [ ] 能区分样本回报与期望价值。
- [ ] 能说明 $A=Q-V$ 的相对含义。
- [ ] 能明确行为策略版本和采样条件。
- [ ] 能解释终局 0/1 奖励不是逐步正确性标签。
- [ ] 能写清终止、截断与奖励时间尺度。
