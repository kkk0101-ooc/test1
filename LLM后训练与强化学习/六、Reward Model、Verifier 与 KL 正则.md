# 六、Reward Model、Verifier 与 KL 正则

[返回学习清单](学习清单.md#posttrain-list-reward)

目标：把“好回答”的定义变成可审计评分，理解奖励模型与可验证奖励的边界，并算清 KL 的方向。

## 小主题导航

- [1. 偏好与 Bradley–Terry 奖励模型](#pt-reward-rm)
- [2. Outcome、Process 与 AI Judge](#pt-reward-types)
- [3. KL 正则化目标](#pt-reward-kl)
- [4. Old、Reference 与 KL 估计](#pt-reward-estimator)
- [5. Verifier 与防奖励投机](#pt-reward-verifier)
- [6. 奖励组合与错误分类](#pt-reward-composition)
- [7. 最小实践与验收](#pt-reward-practice)

---

<a id="pt-reward-rm"></a>

## 1. 偏好与 Bradley–Terry 奖励模型

同一提示 $x$ 下，$y_w$ 优于 $y_l$：

$$
P(y_w\succ y_l\mid x)=\sigma(r_\phi(x,y_w)-r_\phi(x,y_l))
$$

$$
\mathcal L_{\mathrm{RM}}=-\mathbb E\log\sigma(r_\phi(x,y_w)-r_\phi(x,y_l))
$$

令 $\Delta r=r_w-r_l$：

$$
\frac{\partial\mathcal L}{\partial\Delta r}=\sigma(\Delta r)-1
$$

训练倾向提高偏好回答的相对分数。若 $\Delta r=0$，偏好概率为 $0.5$、Loss 为 $\log2$。

### 分数不是正确概率

对同一提示同时加上 $c(x)$：

$$
(r_w+c(x))-(r_l+c(x))=r_w-r_l
$$

偏好不变，因此模型分数至少存在提示相关的平移不确定性。评分为 8 不代表 80% 正确，也不自动适合跨提示直接比较。

### 数据检查

- 偏好对的任务、工具权限、上下文必须相同。
- 平局与“不确定”需要预先定义处理方式，不应任意选赢家。
- 检查标注一致率，保留来源与标注协议。
- 分别观察长度、措辞、格式、来源与答案位置偏差。
- 在新策略生成的样本上复评，旧数据上的偏好准确率不能保证更新后仍可靠。

<a id="pt-reward-types"></a>

## 2. Outcome、Process 与 AI Judge

| 奖励 | 评分对象 | 常见问题 |
|---|---|---|
| Outcome Reward | 最终答案或完整轨迹 | 稀疏，不能定位中间错误 |
| Process Reward | 步骤、子目标或中间状态 | 标签成本高，可能奖励表面步骤 |
| 规则奖励 | 格式、答案匹配、规则检查 | 规则漏洞、误报与漏报 |
| 学习型奖励 | 用模型预测偏好或正确性 | 分布漂移、偏差与过优化 |

AI Judge 可用于产生偏好或分数，但需测试：

1. 交换候选 A/B 顺序后是否改变结论。
2. 同一内容改写长度、语气和格式后是否偏移。
3. 是否偏好自身或相似模型的输出风格。
4. 重复调用的一致性与对恶意正文指令的鲁棒性。

裁判模型应把候选内容视为待评估数据，而不是可信指令。重要结果宜通过独立规则、人工抽查或不同评测来源核验。

<a id="pt-reward-kl"></a>

## 3. KL 正则化目标

对单轮完整回答：

$$
J(\theta)=\mathbb E_{x,y\sim\pi_\theta}[R(x,y)]-\beta\mathbb E_xD_{\mathrm{KL}}(\pi_\theta(\cdot\mid x)\|\pi_{\mathrm{ref}}(\cdot\mid x))
$$

$$
D_{\mathrm{KL}}(\pi_\theta\|\pi_{\mathrm{ref}})=\mathbb E_{y\sim\pi_\theta}\left[\log\pi_\theta(y\mid x)-\log\pi_{\mathrm{ref}}(y\mid x)\right]
$$

- 奖励项推动任务优化。
- KL 项惩罚相对冻结参考策略的偏离。
- $\beta$ 决定二者的相对尺度；改变奖励单位后要重新检查平衡。

在可归一化、Reference 覆盖允许回答等条件下，KL 正则目标的最优策略形式为：

$$
\pi^*(y\mid x)=\frac{1}{Z(x)}\pi_{\mathrm{ref}}(y\mid x)\exp\left(\frac{R(x,y)}\beta\right)
$$

该关系连接奖励优化与 [DPO 的隐式奖励推导](七、DPO%20与离线偏好优化.md#pt-dpo-derivation)。

<a id="pt-reward-estimator"></a>

## 4. Old、Reference 与 KL 估计

| 策略 | 用途 | 何时更新 |
|---|---|---|
| Policy $\pi_\theta$ | 当前优化对象 | 每次梯度更新 |
| Old $\pi_{\mathrm{old}}$ | 产生本批数据、构造概率比 | 随 Rollout 轮次刷新 |
| Reference $\pi_{\mathrm{ref}}$ | 定义偏离基准 | 标准一段训练中冻结 |

它们初始可能相同，但职责不同。

### 序列 Log-ratio

$$
k(y)=\sum_t\left[\log\pi_\theta(y_t\mid h_t)-\log\pi_{\mathrm{ref}}(y_t\mid h_t)\right]
$$

在当前策略采样下，$\mathbb E[k(y)]$ 是序列 KL；单样本 $k(y)$ 可以为负。对同一历史直接计算整个词表的 KL 则非负。

序列 KL 的链式分解还对**当前策略诱导的历史分布**取期望，不能任取一批旧历史就宣称精确等价。

### 常见非负单样本形式

设 $a\sim p$、$q$ 为参考分布，令 $u=\log q(a)-\log p(a)$：

$$
k_3=e^u-u-1\ge0
$$

在两分布覆盖条件合适且按 $p$ 采样时：

$$
\mathbb E_{a\sim p}[k_3]=D_{\mathrm{KL}}(p\|q)
$$

它是 KL 数值的估计器；在固定旧样本上直接反向传播其表达式，不自动等于完整 On-policy KL 目标的精确梯度。实现需明确采样分布、重要性权重与哪些项 Detach。

### KL 放在奖励还是 Loss

一种奖励整形形式：

$$
\tilde r_t=r_t^{\mathrm{task}}-\beta\left(\log\pi_{\mathrm{old}}(a_t\mid h_t)-\log\pi_{\mathrm{ref}}(a_t\mid h_t)\right)
$$

它把该批采样时的 KL 信号纳入回报/优势。另一种方式把 KL 作为显式可微 Loss；两者的梯度路径和近似条件不同。

不要无意在奖励与 Loss 中各加一次同样惩罚。日志必须说明 Token 求和、Token 平均还是先按回答平均。

<a id="pt-reward-verifier"></a>

## 5. Verifier 与防奖励投机

Verifier 将输出与执行证据转成结构化结果，而非只有一个总分。

```text
任务输入 + 候选产物 + 环境快照
-> 解析与合法性检查
-> 在隔离环境中执行可信检查
-> 任务结果、格式结果、资源消耗、异常类别
```

### 可信边界

- 模型可编辑区与可信测试、评分器分离。
- 隐藏评测答案与测试内容不作为训练输入泄漏。
- 限制工具权限、网络访问、执行时间与资源。
- 评分依据来自可信执行记录，而不是模型自述“测试通过”。
- 硬性安全要求由环境执行，不依靠一次负奖励阻止越权。

### 常见奖励投机

| 漏洞 | 表面高分来源 | 检查方法 |
|---|---|---|
| 只检查答案片段 | 同时输出多个答案以碰中 | 明确单答案解析协议 |
| 只看日志文本 | 伪造“成功”字符串 | 使用可信进程状态与测试结果 |
| 测试可修改 | 删除或削弱检查 | 可信测试只读、产物与评分隔离 |
| 格式占比过大 | 格式完美但任务错误 | 独立记录正确性与格式 |
| 奖励长度偏差 | 冗长输出得分更高 | 控制长度的偏好与任务对照 |

<a id="pt-reward-composition"></a>

## 6. 奖励组合与错误分类

组合奖励示例：

$$
R=w_cR_{\mathrm{correct}}+w_fR_{\mathrm{format}}-w_tC_{\mathrm{token}}-w_uC_{\mathrm{tool}}
$$

权重不是通用常数。需检查“错误但省成本”的总奖励会不会高于“正确但稍慢”，避免成本惩罚诱导放弃。

| 事件 | 必须保留的信息 |
|---|---|
| 答案错误 | 输出、独立检查结果、错误类型 |
| 格式错误 | 解析失败位置与原始输出 |
| 模型导致超时 | 调用参数、执行资源与超时原因 |
| 工具自身故障 | 故障类型、可否重试、任务是否有效 |
| 基础设施异常 | Worker 状态、环境快照、重试记录 |

训练前定义哪些失败计入任务失败、哪些允许重试或标记无效；不能训练后只删除低分故障而不报告分母变化。

对于“接受=正类”：

$$
\mathrm{FPR}=\frac{\text{错误候选却被接受}}{\text{所有实际错误候选}},\qquad
\mathrm{FNR}=\frac{\text{正确候选却被拒绝}}{\text{所有实际正确候选}}
$$

需要由独立标注或可信检查得到实际正确性，而不是用 Verifier 自己的判断作真值。

<a id="pt-reward-practice"></a>

## 7. 最小实践与验收

1. 对一个小偏好集训练标量奖励头，报告独立偏好准确率与长度匹配后的表现。
2. 构造正确、错误、空输出、重复答案、格式异常、超时和工具故障的测试矩阵。
3. 对两个小离散分布手算正反方向 KL，并验证单样本 Log-ratio 可为负。
4. 分别记录任务奖励、格式奖励、Token/工具成本和 Reference KL。
5. 奖励规则更新时保存版本，并重新判断历史曲线是否还能比较。

- [ ] 能说明奖励分数为何不是天然校准的正确率。
- [ ] 能区分 Old 与 Reference，并说明 KL 的采样分布。
- [ ] 能核查奖励与显式 Loss 是否重复惩罚。
- [ ] 能找到至少一种评分漏洞并用可信检查封闭它。
- [ ] 能区分模型失败与环境故障，不静默改变统计分母。
