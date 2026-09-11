# 九、GRPO、组相对优势与 RLVR

[返回学习清单](学习清单.md#posttrain-list-grpo)

目标：理解同提示多候选如何替代独立 Critic，算清零方差组、长度归约与稀疏奖励的学习信号。

## 小主题导航

- [1. 组采样与组相对优势](#pt-grpo-advantage)
- [2. PPO 类更新与参考正则](#pt-grpo-objective)
- [3. 零优势组与探索概率](#pt-grpo-sparse)
- [4. 组大小、长度与任务权重](#pt-grpo-reduction)
- [5. RLVR 与变体比较](#pt-grpo-variants)
- [6. 最小实现与验收](#pt-grpo-practice)

---

<a id="pt-grpo-advantage"></a>

## 1. 组采样与组相对优势

对同一个提示 $x$，使用本轮行为策略采样 $G$ 个候选：

$$
y_1,\ldots,y_G\sim\pi_{\mathrm{old}}(\cdot\mid x),\qquad R_i=R(x,y_i)
$$

本章使用总体标准差，即分母为 $G$：

$$
\bar R=\frac1G\sum_iR_i,\qquad s_R=\sqrt{\frac1G\sum_i(R_i-\bar R)^2}
$$

$$
\hat A_i=\operatorname{stopgrad}\left(\frac{R_i-\bar R}{s_R+\varepsilon}\right)
$$

典型 GRPO 不单独训练 Critic，而是用同提示候选的相对结果估计优势。这里的 $\hat A_i$ 是训练估计器，不是真实 $Q^\pi-V^\pi$ 的精确值。

### 手算

对 $[0,0,1,1]$：

$$
\bar R=0.5,\qquad s_R=0.5,\qquad\hat A\approx[-1,-1,1,1]
$$

对 $[0,0,0,0]$ 或 $[1,1,1,1]$，中心化结果为零，优势全为零。

若使用样本标准差，即分母 $G-1$，第一组的非零优势约为 $\pm0.866$；两个约定不能混用。$G=1$ 没有组内相对差异，某些样本标准差接口还会产生 NaN。

### Baseline 的有限组效应

组均值包含当前回答自己的奖励，并非独立于该动作的 Baseline。只考虑未标准化的 $R_i-\bar R$，在独立同分布候选与简单 On-policy 条件下，组均值估计的期望梯度存在 $(G-1)/G$ 的缩放；再除随机组标准差还会改变任务权重。

因此不能把 GRPO 优势直接称为“严格无偏的真实 Advantage”。

<a id="pt-grpo-objective"></a>

## 2. PPO 类更新与参考正则

动作 Token 的概率比：

$$
\rho_{i,t}=\exp(\log\pi_\theta(y_{i,t}\mid h_{i,t})-\log\pi_{\mathrm{old}}(y_{i,t}\mid h_{i,t}))
$$

对一个提示组，一种按回答平均的目标是：

$$
J_x=\frac1G\sum_{i=1}^G\frac1{n_i}\sum_t m_{i,t}\left[\min\left(\rho_{i,t}\hat A_i,\operatorname{clip}(\rho_{i,t},1-\epsilon,1+\epsilon)\hat A_i\right)-\beta k_{i,t}\right]
$$

其中 $m_{i,t}$ 是动作 Mask，$n_i=\sum_t m_{i,t}>0$，$k_{i,t}$ 为实现中明确规定的 Reference KL 项。训练最小化 $-\mathbb E_x[J_x]$。

这是一种常见结构，不应当作所有 GRPO 变体的统一标准：是否使用 KL、KL 估计形式、采样分布、概率校正、归约方式都需单独记录。

一个回答的同一优势用于其多个动作 Token，不表示每个 Token 都被标注为正确或错误。最终成功可能包含冗余和错误后修复，最终失败也可能包含多数正确步骤。

<a id="pt-grpo-sparse"></a>

## 3. 零优势组与探索概率

组内奖励全相同时，组相对 Policy 项没有奖励差异信号；若存在非零 Reference KL、Entropy、辅助 SFT 等项，它们仍可能更新参数。

若每个候选独立成功的概率为 $p$，至少一个成功的概率为：

$$
P(\text{至少一个成功})=1-(1-p)^G
$$

对于二值奖励，组内有差异的概率为：

$$
P(\text{混合组})=1-p^G-(1-p)^G
$$

例如 $p=0.1,G=4$，至少一个成功约为 $0.3439$，混合组约为 $0.3438$。这些公式依赖独立且成功概率一致的近似，相关采样时不能直接套用。

### 全错、全对与验证器饱和

| 现象 | 可能解释 | 优先检查 |
|---|---|---|
| 大量全错 | 任务过难、基座不会、探索不足 | SFT 起点、任务难度与成功样本覆盖 |
| 大量全对 | 任务过易或奖励过宽松 | 困难任务覆盖与独立验证 |
| 输出不同但分数全相同 | Verifier 解析或奖励饱和 | 评分明细与边界样本 |
| 仅少数组有梯度 | 有效训练信号稀疏 | 非零优势组率及采样总成本 |

可尝试 SFT 热启动、课程学习、难度分桶、增加候选或经过验证的过程反馈。不能只删除困难组然后把训练成功率上升当作能力提升。

<a id="pt-grpo-reduction"></a>

## 4. 组大小、长度与任务权重

### Group Size

增加 $G$ 通常提高发现正例和构造相对信号的机会，但还增加：

- 生成 Token 与工具执行次数。
- 奖励/Verifier 调用。
- Reference 概率计算。
- 缓存、Batch 调度与权重同步等待。

Prompt 数 $P$ 与回答数 $PG$ 不是同一个 Batch。比较两个 $G$ 时至少报告总生成 Token 和任务覆盖，不能只固定更新步数。

### 两种长度归约

令 $\ell_{i,t}$ 表示 Token 级目标：

$$
L_{\mathrm{response}}=\frac1G\sum_i\frac1{n_i}\sum_t m_{i,t}\ell_{i,t}
$$

$$
L_{\mathrm{token}}=\frac{\sum_i\sum_t m_{i,t}\ell_{i,t}}{\sum_i n_i}
$$

前者让回答总权重相近，长回答中单个 Token 权重更小；后者让每个动作 Token 权重相同，长回答占更多总权重。

是否产生具体长度偏差还与奖励、优势符号、裁剪和截断交互，不能只看公式分母就断言输出一定变长或变短。

### 标准差归一化与难度

二值奖励中若经验成功比例为 $q$，忽略 $\varepsilon$：

$$
A_{\mathrm{success}}=\sqrt{\frac{1-q}{q}},\qquad A_{\mathrm{failure}}=-\sqrt{\frac q{1-q}}
$$

稀有正例会得到较大正优势，稀有负例会得到较大负优势。因此按组标准差归一化不仅稳定尺度，也改变不同组和难度的相对贡献。

<a id="pt-grpo-variants"></a>

## 5. RLVR 与变体比较

RLVR 强调奖励可自动验证，不绑定 GRPO。PPO 也可以使用同样的单元测试或答案检查。

| 维度 | 需要记录的具体选择 |
|---|---|
| 采样 | 每题候选数、动态重采样、失败组处理 |
| 裁剪 | 对称还是上下界不同、更新次数 |
| 优势 | 减均值、是否除标准差、统计范围 |
| 长度归约 | 按回答、有效 Token 或固定常数 |
| 超长输出 | 惩罚、截断 Mask、是否进入训练 |
| KL | 是否使用、Reference 身份与估计式 |

- **DAPO**：阅读重点包括非对称裁剪、动态采样、Token 级损失与超长输出处理。
- **Dr. GRPO**：阅读重点包括组标准差归一化与响应长度归约带来的偏差，以及相应调整。

具体实现可能只采纳部分机制；应列出真实配置与公式，不以方法名称代替实现说明。

<a id="pt-grpo-practice"></a>

## 6. 最小实现与验收

```python
import torch

rewards = torch.tensor([
    [0.0, 0.0, 1.0, 1.0],
    [0.0, 0.0, 0.0, 0.0],
    [1.0, 1.0, 1.0, 1.0],
])
centered = rewards - rewards.mean(dim=-1, keepdim=True)
std = centered.square().mean(dim=-1, keepdim=True).sqrt()
advantages = (centered / (std + 1e-6)).detach()
assert torch.isfinite(advantages).all()
assert torch.allclose(advantages[0], torch.tensor([-1.0, -1.0, 1.0, 1.0]), atol=1e-5)
assert torch.count_nonzero(advantages[1:]) == 0
```

### 小型实验顺序

1. 先验证基座能在训练任务中偶尔采样成功。
2. 保存每组候选、分项奖励、优势与采样参数。
3. 先验证更新前 Ratio 为 1，再训练有限步。
4. 比较组大小或归约方式，一次只改变一个因素。
5. 同时报 Pass@1、固定预算多候选效果、长度与总成本。

- [ ] 能手算三组奖励并说明总体/样本标准差差别。
- [ ] 能解释省去 Critic 后仍有的生成与评分成本。
- [ ] 能记录全对、全错、非零优势组与截断比例。
- [ ] 能解释奖励上涨但 Pass@1 不变的检查路径。
- [ ] 能区分真正探索改善与只筛掉困难任务。
