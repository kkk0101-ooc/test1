# 八、PPO 与 RLHF 训练闭环

[返回学习清单](学习清单.md#posttrain-list-ppo)

目标：算清 PPO 的裁剪方向，串起 Rollout、奖励、Critic、Reference 与有限多轮策略更新。

## 小主题导航

- [1. 四种模型角色](#pt-ppo-roles)
- [2. 概率比与裁剪目标](#pt-ppo-objective)
- [3. 正负优势的四种情况](#pt-ppo-clipping)
- [4. Value Loss、Entropy 与 KL](#pt-ppo-losses)
- [5. 一轮完整训练顺序](#pt-ppo-loop)
- [6. Batch、采样口径与诊断](#pt-ppo-engineering)
- [7. 最小实现与验收](#pt-ppo-practice)

---

<a id="pt-ppo-roles"></a>

## 1. 四种模型角色

| 角色 | 职责 | 训练时是否更新 |
|---|---|---|
| Actor | 产生回答与工具动作的策略 | 是 |
| Critic | 预测前缀/状态的未来回报 | 是 |
| Reference | 约束相对参考行为的偏离 | 通常冻结 |
| Reward Model/Verifier | 给完整回答或轨迹评分 | 通常在本阶段冻结 |

Old Policy 是本轮 Rollout 的行为策略快照，可以通过保存动作的旧 Log-prob 避免在每次优化时重新前向 Old 模型；它不是 Reference 的别名。

RLHF 指反馈来源，PPO 指策略优化方法。使用规则奖励的 PPO 不必训练人类偏好 Reward Model。

<a id="pt-ppo-objective"></a>

## 2. 概率比与裁剪目标

$$
\rho_t(\theta)=\frac{\pi_\theta(a_t\mid h_t)}{\pi_{\mathrm{old}}(a_t\mid h_t)}=\exp(\log\pi_\theta(a_t\mid h_t)-\log\pi_{\mathrm{old}}(a_t\mid h_t))
$$

PPO 裁剪的最大化目标：

$$
J_{\mathrm{clip}}=\mathbb E_t\left[\min\left(\rho_t\hat A_t,\operatorname{clip}(\rho_t,1-\epsilon,1+\epsilon)\hat A_t\right)\right]
$$

最小化 Policy Loss：

$$
\mathcal L_{\mathrm{policy}}=-J_{\mathrm{clip}}
$$

旧概率和优势在当前一轮数据优化中固定。LLM 实现通常在有效模型动作 Token 上计算 Token 级概率比；它不是直接把整条长序列概率比相乘。

该目标是局部替代目标，不是任意旧策略轨迹对真实在线目标的无偏估计。

<a id="pt-ppo-clipping"></a>

## 3. 正负优势的四种情况

令 $\epsilon=0.2$，区间为 $[0.8,1.2]$。

| $\hat A$ | $\rho$ | 未裁剪项 | 裁剪项 | $\min$ 结果 | 对 $\rho$ 的作用 |
|---:|---:|---:|---:|---:|---|
| $+1$ | $1.5$ | $1.5$ | $1.2$ | $1.2$ | 有利方向已超上界，此项变平 |
| $+1$ | $0.5$ | $0.5$ | $0.8$ | $0.5$ | 仍推动提高概率，纠正不利变化 |
| $-1$ | $1.5$ | $-1.5$ | $-1.2$ | $-1.5$ | 仍推动降低概率，纠正不利变化 |
| $-1$ | $0.5$ | $-0.5$ | $-0.8$ | $-0.8$ | 有利方向已超下界，此项变平 |

“有利方向”指在当前优势估计下提高替代目标。裁剪没有把实际策略概率硬限制在区间内。

一个样本的 Policy 项进入平台区后，其他样本、共享参数、Value Loss、Entropy 或 KL 仍可能改变它的概率。因此 Clipping 不保证全局 KL 永远小于某个阈值。

<a id="pt-ppo-losses"></a>

## 4. Value Loss、Entropy 与 KL

用固定旧价值计算 GAE：

$$
\hat G_t=\hat A_t+V_{\mathrm{old}}(s_t)
$$

一种常见总损失：

$$
\mathcal L=-J_{\mathrm{clip}}+c_V\mathbb E[(V_\phi-\hat G)^2]-c_H\mathcal H+\beta\mathcal L_{\mathrm{KL,ref}}
$$

- Value Loss：拟合回报，影响优势质量。
- Entropy：鼓励策略保持多样性。
- Reference KL：限制偏离选定参考策略。

如果已经把 Reference KL 加入奖励并进入 GAE，上式通常不再无意重复加入同一个惩罚。Value Clipping 等细节依具体算法配置说明。

### 两种 KL 不要混名

$$
D_{\mathrm{KL}}(\pi_{\mathrm{old}}\|\pi_\theta)
\quad\text{与}\quad
D_{\mathrm{KL}}(\pi_\theta\|\pi_{\mathrm{ref}})
$$

前者衡量本轮更新相对采样策略的变化，后者衡量相对训练参考点的变化；方向、采样历史和归约都必须记录。

日志中的“approx_kl”还可能使用不同近似式，应记录公式，不能凭变量名判断语义。

<a id="pt-ppo-loop"></a>

## 5. 一轮完整训练顺序

```text
1. 同步本轮行为策略版本
2. 从训练任务分布采样 Prompt / 环境
3. Rollout，保存动作、旧 Log-prob、Action Mask 与终止信息
4. Reward Model / Verifier 评分，计算 Reference Log-prob
5. 用旧 Critic 计算 Value、Bootstrap 与 GAE
6. 冻结该批旧概率、优势与回报目标
7. 将 Rollout Batch 划分成 Mini-batch / Micro-batch
8. 重算当前策略 Log-prob，有限次更新 Actor 和 Critic
9. 检查更新 KL、Reference KL、Ratio、Clip 与价值误差
10. 同步新策略，生成下一批数据
```

终止与截断分开：自然结束后价值为零；任务继续但采样片段中断时，可以 Bootstrap，但 GAE 不得接到另一条独立 Episode。

只对模型动作位置计算 Policy Loss，用户输入和工具 Observation 是条件，不是 Actor 生成的标签。

<a id="pt-ppo-engineering"></a>

## 6. Batch、采样口径与诊断

### 三种 Batch

- Rollout Batch：本轮生成的数据集合。
- Mini-batch：一次优化更新所使用的样本集合。
- Micro-batch：受显存约束拆出的前反向子批，可累积梯度。

Epoch 数表示同一 Rollout Batch 被复用几次。复用越多，样本相对当前策略越陈旧；重要性比与 Clipping 不支持无限复用。

### 更新前 Ratio 检查

在策略、输入、模板、有效 Token 与概率口径完全一致时：

$$
\rho_t\approx1
$$

若采样使用 Temperature、Top-p 或约束解码，行为分布可能不等于原始模型 Softmax。旧 Log-prob 必须说明对应哪一个分布，必要校正与支持集边界见 [Agent Rollout](十、Agent%20Rollout、长轨迹与信用分配.md#pt-agent-behavior)。

### 日志与证据

| 指标 | 优先解释 |
|---|---|
| Ratio 分位数 | 是否少量 Token 发生极端变化 |
| Clip Fraction | 有多少位置的 Ratio 越界，具体定义需声明 |
| Old-to-current KL | 每轮更新是否过大 |
| Reference KL | 是否远离固定参考点 |
| 优势均值、方差与极值 | 奖励尺度、归一化和 Critic 异常 |
| Value Loss/Explained Variance | Critic 是否能预测回报 |
| Entropy、长度、EOS | 探索塌缩、冗长或提前结束 |
| 独立成功率 | 奖励提升是否转化为真实任务改善 |

Explained Variance 的一种定义：

$$
\mathrm{EV}=1-\frac{\operatorname{Var}(\hat G-V)}{\operatorname{Var}(\hat G)}
$$

目标方差为零时它无定义，不应把 NaN 自动解释为 Critic 完美或失败。

### 成本分解

一轮至少涉及 Actor 生成、奖励计算、Reference 前向、旧价值估计，以及每次 Mini-batch 的 Actor/Critic 训练。共享 Backbone 或缓存会改变成本，不能简单认为“四个角色就是四个完整常驻模型”。

<a id="pt-ppo-practice"></a>

## 7. 最小实现与验收

```python
import torch

ratio = torch.tensor([1.5, 0.5, 1.5, 0.5], requires_grad=True)
advantage = torch.tensor([1.0, 1.0, -1.0, -1.0])
clipped = ratio.clamp(0.8, 1.2)
objective = torch.minimum(ratio * advantage, clipped * advantage)
assert torch.allclose(objective, torch.tensor([1.2, 0.5, -1.5, -0.8]))
loss = -objective.mean()
loss.backward()
assert torch.allclose(ratio.grad, torch.tensor([0.0, -0.25, 0.25, 0.0]))
```

真实概率比应由 Log-prob 差计算，旧 Log-prob 使用固定缓存；这段代码只验证裁剪函数的方向。

- [ ] 先在小型离散环境跑通 PPO，再接入 LLM 与工具环境。
- [ ] 能手算四种裁剪情况和最小化 Loss 的符号。
- [ ] 能验证更新前 Ratio、GAE 边界和 Action Mask。
- [ ] 能区分 Actor、Old、Reference、Critic 与奖励来源。
- [ ] 能解释 Clipping 为什么不是严格 KL 约束。
- [ ] 能用日志区分奖励错误、价值估计失败与更新过大。
