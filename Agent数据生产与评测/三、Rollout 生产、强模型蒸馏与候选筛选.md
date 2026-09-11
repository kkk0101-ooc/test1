# 三、Rollout 生产、强模型蒸馏与候选筛选

[返回学习清单](学习清单.md#agent-data-list-rollout)

目标：在固定任务与预算下生产真实交互轨迹，区分生成、筛选、部署选择与最终评测。

## 小主题导航

- [1. 专家示范与强模型蒸馏](#agent-data-rollout-distillation)
- [2. 多候选与有效多样性](#agent-data-rollout-candidates)
- [3. Rejection Sampling](#agent-data-rollout-rejection)
- [4. Best-of-N](#agent-data-rollout-best-of-n)
- [5. 环境、调度与预算](#agent-data-rollout-execution)
- [6. 生产漏斗与成本](#agent-data-rollout-yield)
- [7. 实践与验收](#agent-data-rollout-practice)

---

<a id="agent-data-rollout-distillation"></a>

## 1. 专家示范与强模型蒸馏

这里的轨迹蒸馏是“用强教师生成可验证示范，再训练学生”，不要求获得教师 Logits。

```text
固定任务 → 教师真实交互 → 提交产物 → 独立验证
→ 轨迹质量检查 → 学生模型训练数据
```

教师能力强不意味着每个动作正确，也不意味着其自评可信。应验证实际产物，并检查是否使用了学生部署时不存在的工具、权限或信息。

| 数据类型 | 主要用途 | 注意点 |
|---|---|---|
| 完整专家轨迹 | 学习多步决策与工具编排 | 长轨迹含冗余，不宜机械全量模仿 |
| 短成功轨迹 | 学习直接有效的策略 | 缺少失败恢复状态 |
| 纠错轨迹 | 学习识别错误与修正参数 | 错误动作不自动成为正向目标 |
| 恢复轨迹 | 学习受挫后继续完成任务 | 保留触发恢复所需的真实反馈 |

可见计划和动作依据可以记录；不要把未公开的隐藏思维过程作为必要数据来源。

<a id="agent-data-rollout-candidates"></a>

## 2. 多候选与有效多样性

同任务候选：

$$
\tau_{ij}\sim\pi_{\theta,\gamma_j}(\cdot\mid\mathcal T_i),
\qquad j=1,\ldots,n
$$

$\gamma_j$ 表示采样种子、温度或预先定义的策略配置。不同候选的初态、工具版本和权限应保持可比。

增加多样性的方式：

- 扩展任务来源、领域、工具组合与恢复情形。
- 在记录清楚的条件下改变采样配置或教师。
- 保留不同有效策略，而不是仅保留措辞改写。

不能把同一 Patch 的十种解释当成十个独立任务。分别统计任务数、候选数、唯一产物数和策略覆盖。

若候选之间共享发现、搜索树或中间状态，应标为协同/自适应搜索；不能把它们当作互不影响的独立 Rollout。

<a id="agent-data-rollout-rejection"></a>

## 3. Rejection Sampling

对每个候选应用预先冻结的接收规则：

$$
A(\tau)=\mathbf 1[
V(\tau)=\mathrm{pass}\ \land\ Q(\tau)=\mathrm{valid}
]
$$

$V$ 检查任务结果与约束，$Q$ 检查日志完整性、授权、脱敏和数据质量。

在给定任务、固定规则的理想化描述下：

$$
p_{\mathrm{accepted}}(\tau\mid\mathcal T)
\propto p_{\mathrm{teacher}}(\tau\mid\mathcal T)A(\tau)
$$

筛选改变了分布，容易解的任务可能贡献更多示范。扩大接收量时仍应控制各任务贡献，检查是否丢失困难任务和失败恢复状态。

保存全部候选及拒绝理由，例如：

```text
artifact_incorrect / constraint_violation / incomplete_log
sensitive_content / duplicate / verifier_undetermined
```

“验证通过”与“被接收为训练数据”是两件事；格式损坏的成功运行也可能无法导出训练样本。

<a id="agent-data-rollout-best-of-n"></a>

## 4. Best-of-N

Best-of-N 要实际选择一个交付候选：

$$
j^*=S(\tau_1,\ldots,\tau_N),\qquad
Y=V_{\mathrm{final}}(\tau_{j^*})
$$

其中 $S$ 是部署时可用的选择器，$V_{\mathrm{final}}$ 是独立最终判分。

| 方法 | 输出 | 回答的问题 |
|---|---|---|
| 拒绝采样 | 零个或多个合格候选 | 哪些候选进入数据集？ |
| Best-of-N | 一个候选，或按协议拒绝交付 | 实际选中的结果是否正确？ |
| Pass@N | 候选中是否至少一个通过 | 候选集合是否包含成功解？ |

如果用最终隐藏测试直接选择候选，就得到了 Oracle 选择结果，不代表部署选择器能力。训练任务可以使用其授权验证器过滤，但保留测试集不能作为生产筛选器。

例：候选真实判定为 `[失败, 成功, 失败, 失败]`。Pass@4 为 1；选择器若选中第一个候选，该任务的 Best-of-4 成功为 0。

生成 N 个候选再验证，与生成到第一个成功即停止不是同一预算协议，必须分开记录。

<a id="agent-data-rollout-execution"></a>

## 5. 环境、调度与预算

每个独立候选从可验证的初态开始：

```text
重置环境 → 校验初态 → 运行 Agent → 冻结提交产物
→ 独立验证 → 写入终态记录 → 回收环境
```

### 5.1 隔离什么

工作目录、数据库、会话、缓存、浏览器状态与临时文件都可能造成候选间污染。可共享只读依赖，不应共享会改变任务行为的可写状态。

### 5.2 三类重试

| 类型 | 含义 | 记账方式 |
|---|---|---|
| Agent 主动重试 | 轨迹内根据反馈纠错 | 同候选新增步骤与成本 |
| 候选重采样 | 从初态生成新策略轨迹 | 新 `candidate_id` |
| 基础设施恢复 | 工作者崩溃、服务异常后恢复 | 新 `attempt_id`，保留原记录 |

工具超时不能证明写操作未发生。先查询操作状态或利用受支持的幂等键去重，再决定是否补发；不支持确认时保留结果未知并按协议处理。

### 5.3 预算与续跑

$$
B=(B_{\mathrm{step}},B_{\mathrm{token}},B_{\mathrm{time}},
B_{\mathrm{tool}},B_{\mathrm{cost}})
$$

为独立验证预留预算；成本上限包含未选中的候选。记录预算耗尽，而不是静默少生成几个候选后仍声称固定 N。

队列与存储至少需要：唯一运行键、任务租约或认领机制、终态防覆盖、幂等提交、重复事件检测。断点续跑以落盘记录为准，不凭进程内计数恢复。

<a id="agent-data-rollout-yield"></a>

## 6. 生产漏斗与成本

不同统计单位分开写：

$$
\mathrm{TaskCoverage}
=\frac{\#\text{至少一个接收候选的任务}}{\#\text{计划任务}}
$$

$$
\mathrm{CompletionRate}
=\frac{\#\text{执行完成候选}}{\#\text{计划候选}}
$$

$$
\mathrm{AcceptanceRate}
=\frac{\#\text{最终接收候选}}{\#\text{计划候选}}
$$

$$
C_{\mathrm{effective}}
=\frac{C_{\mathrm{generation}}+C_{\mathrm{tools}}
+C_{\mathrm{selection}}+C_{\mathrm{verification}}}
{\#\text{去重后有效样本}}
$$

分母为零时比值未定义。单独列出生成失败、验证失败、不可判定、近重复和未执行候选，不能让这些记录从分母消失。

主动学习、课程学习和困难样本挖掘只在训练/开发池调整采样；还要保留代表性抽样，防止数据生产被某个裁判偏好主导。

<a id="agent-data-rollout-practice"></a>

## 7. 实践与验收

1. 在固定小任务集上预定每任务候选数与总预算。
2. 比较随机单候选、实际 Best-of-N 和拒绝采样接收集。
3. 报告任务覆盖、验证通过、去重后产量及全部成本。
4. 模拟工作者中断，验证续跑不会覆盖失败记录或重复计费。

- [ ] 能解释 Pass@N 为什么不是实际选择成功率。
- [ ] 能证明每个独立候选从同一初态开始。
- [ ] 成功、失败、超时、未完成和未执行都有明确去向。
- [ ] 验证器、选择器和接收规则均有版本记录。

[返回学习清单](学习清单.md#agent-data-list-rollout)
