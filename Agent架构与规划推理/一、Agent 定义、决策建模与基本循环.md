# 一、Agent 定义、决策建模与基本循环

[返回学习清单](学习清单.md#agent-architecture-list-foundation)

目标：明确 Agent 的系统边界，用状态、动作、反馈和验证描述一次完整决策，并运行一个不依赖框架的最小循环。

## 小主题导航

- [1. 聊天模型、工作流与 Agent](#agent-1-boundaries)
- [2. 基本循环与状态转换](#agent-1-loop)
- [3. 序贯决策与部分可观测性](#agent-1-decision)
- [4. 可恢复状态与执行轨迹](#agent-1-trace)
- [5. 策略与自主程度](#agent-1-autonomy)
- [6. 最小可运行循环](#agent-1-example)
- [实践任务](#agent-1-practice)
- [验收标准](#agent-1-acceptance)

---

<a id="agent-1-boundaries"></a>

## 1. 聊天模型、工作流与 Agent

| 系统 | 谁决定下一步 | 是否消费环境反馈 | 典型边界 |
|---|---|---|---|
| 普通聊天模型 | 模型生成当前回复 | 可以读取给定信息，但通常不自行驱动执行闭环 | 输出建议不代表完成操作 |
| 固定工作流 | 预定义节点与条件边 | 可以有分支、重试和持久状态 | 路径主要由开发者预先规定 |
| 自主 Agent | 策略根据目标、状态和反馈选择动作 | 必须把相关反馈用于后续决策 | 自由度更大，也更需要约束与验证 |

有状态、会调用工具都不是充分条件；固定工作流也可以具备这些能力。关键是**运行时决策的自由度与反馈闭环**。

### 1.1 四个组件不能混为一谈

| 组件 | 职责 | 不应承担的职责 |
|---|---|---|
| 模型 | 提出计划、动作或解释 | 把自己生成的文本视为执行证据 |
| Agent 宿主 | 管理状态、预算、调度、授权和终止 | 无条件相信模型的 `done` |
| 工具执行器 | 校验参数并执行允许的动作 | 根据工具输出擅自扩大权限 |
| 外部环境 | 文件、服务、数据库、测试进程等 | 保证每次观测都完整、及时、无歧义 |

```text
模型提出动作
→ 宿主检查范围、预算和权限
→ 执行器调用工具
→ 环境发生变化或返回数据
→ Observation 回到宿主
→ 更新状态并验证
```

Function Calling 只是模型表达动作的一种方式。模型输出调用参数、宿主接受调用、工具实际执行、目标达成，是四件不同的事。

工具协议与执行安全见[工具调用、环境与安全](../工具调用、环境与安全/学习清单.md)。

---

<a id="agent-1-loop"></a>

## 2. 基本循环与状态转换

```text
目标、约束、预算
→ initialize
→ plan
→ act
→ observe
→ verify
   ├─ 目标满足且证据有效 → finish
   ├─ 尚未完成且计划有效 → plan / 下一节点
   ├─ 假设或计划失效 → replan
   └─ 无法继续、预算耗尽或被取消 → finish（非成功）
```

| 对象 | 回答的问题 | 代码修复示例 |
|---|---|---|
| 目标 G | 最终要实现什么 | 空输入不崩溃且行为符合接口约定 |
| 硬约束 H | 哪些事不能违反 | 不改公共 API，不修改无关文件 |
| 状态 b | 当前已知什么、进行到哪里 | 已复现，待定位根因 |
| 动作 a | 下一次具体做什么 | 运行某个回归测试 |
| Observation o | 实际获得了什么反馈 | 退出码、测试数、错误日志 |
| 效用 / 奖励 | 如何比较动作或轨迹 | 成功收益减去成本与风险 |
| 终止条件 | 何时以及以什么状态停下 | 目标测试与回归检查通过 |

奖励可以是规划时的评分，也可以来自外部环境；Agent 不一定使用强化学习，更不一定在运行时更新模型参数。

每个状态都需要合法出口。例如 `act` 遇到权限拒绝应返回错误事件并进入恢复或终止，而不是继续声称动作已经完成。

---

<a id="agent-1-decision"></a>

## 3. 序贯决策与部分可观测性

统一记号：

$$
a_t\sim\pi(a\mid b_t,G,H,B_t),\qquad
s_{t+1}\sim T(s'\mid s_t,a_t)
$$

$$
o_{t+1}\sim O(o\mid s_{t+1},a_t),\qquad
b_{t+1}=U(b_t,a_t,o_{t+1})
$$

- $s_t$：真实环境状态，通常不能完整读取。
- $b_t$：依据历史信息维护的状态估计。
- $B_t$：剩余步骤、Token、时间、费用等预算。
- $\pi$：动作策略；$U$：有明确规则的状态更新。

### 3.1 为什么不是完全可观测问题

```text
测试超时
≠ 测试一定失败
≠ 测试一定还在运行
≠ 代码一定有死循环
```

可能解释包括环境拥塞、进程卡住、测试本身很慢或结果传输中断。下一步应收集可区分这些解释的证据。

若显式维护概率 Belief State：

$$
b_{t+1}(s')=
\frac{O(o_{t+1}\mid s',a_t)\sum_s T(s'\mid s,a_t)b_t(s)}
{\sum_{\tilde{s}}O(o_{t+1}\mid\tilde{s},a_t)\sum_s T(\tilde{s}\mid s,a_t)b_t(s)}
$$

这是已知转移模型与观测模型时的贝叶斯更新。工程 Agent 通常没有完整的 $T$、$O$，会用“事实、候选假设、证据、版本”近似表示 $b_t$，不能把模型自报置信度当作上述概率。

### 3.2 优化目标与成功条件分开

$$
\max_\pi\ \mathbb{E}_\pi\!\left[\sum_{t=0}^{\tau-1}\gamma^t r_t\right]
\quad\text{s.t. 硬约束与预算可行}
$$

$\tau$ 是终止步，$\gamma\in[0,1]$ 是折扣因子。高评分不等于任务通过；最终成功仍由用户目标对应的验证条件决定。

---

<a id="agent-1-trace"></a>

## 4. 可恢复状态与执行轨迹

应保存的最小信息：

```text
task_id、goal、constraints、plan_version、current_step
verified_facts、open_hypotheses、artifact_refs、failure_history
budget、status、termination_reason
```

一次动作记录的示例值：

```json
{
  "step_id": 3,
  "phase": "observe",
  "state_version": 5,
  "plan_version": 1,
  "action": {"name": "run_target_test", "test_id": "empty-input"},
  "decision_basis_refs": ["obs-2", "constraint-api"],
  "observation_ref": "obs-3",
  "environment_ref": "workspace-snapshot-2",
  "budget_before": {"actions_left": 8},
  "budget_after": {"actions_left": 7},
  "next_phase": "verify"
}
```

- 动作依据保存简要理由或证据引用，不依赖隐藏思维过程。
- 原始 Observation 与模型对它的解释分别保存。
- 任务恢复依赖状态、事件和产物，而不是重新让模型猜测聊天历史。
- 重放事件只恢复状态，不应再次执行已经发生的外部动作。

持久化与快照见[Agent 状态与工作记忆](../长上下文与Agent记忆/三、Agent%20状态与工作记忆.md)。

---

<a id="agent-1-autonomy"></a>

## 5. 策略与自主程度

确定性策略：

$$
a_t=f(b_t,G,H,B_t)
$$

随机策略：

$$
a_t\sim\pi(\cdot\mid b_t,G,H,B_t)
$$

- **利用**：选择当前证据下最可能有效的动作。
- **探索**：花费资源获取新信息，改善后续选择。
- 调低采样温度不保证整个系统可复现；并发调度、服务版本与外部环境也会影响结果。

```text
固定 DAG
→ 条件工作流
→ 有限状态机中的受限决策
→ 动态任务分解与动作选择
```

这不是能力排名。高风险且流程清晰的任务，较少自主性通常更容易审计；开放任务可以只在部分节点开放动态决策。

---

<a id="agent-1-example"></a>

## 6. 最小可运行循环

下面是可独立运行的 Python 3 示例：在本地模拟环境中把计数器从 0 增加到 2。它演示宿主循环，不包含 LLM、网络请求或持久化。

```python
import json


def run(max_actions=3):
    environment = {"value": 0}
    state = {
        "phase": "plan",
        "observed": None,
        "actions_left": max_actions,
        "status": "running",
    }
    trace = []
    action = None
    observation = None

    while state["phase"] != "finish":
        phase = state["phase"]
        before = state["actions_left"]

        if phase == "plan":
            action = "read" if state["observed"] is None else "increment"
            basis = "建立初始观测" if action == "read" else "已观测值小于目标"
            state["phase"] = "act"
        elif phase == "act":
            if state["actions_left"] <= 0:
                state.update(status="budget_exhausted", phase="finish")
            else:
                state["actions_left"] -= 1
                if action == "increment":
                    environment["value"] += 1
                observation = {"value": environment["value"]}
                state["phase"] = "observe"
        elif phase == "observe":
            state["observed"] = observation["value"]
            state["phase"] = "verify"
        elif phase == "verify":
            if state["observed"] == 2:
                state.update(status="success", phase="finish")
            else:
                state["phase"] = "plan"
        else:
            raise RuntimeError("非法状态")

        trace.append({
            "step_id": len(trace) + 1,
            "phase": phase,
            "state_summary": {"observed": state["observed"]},
            "action": action,
            "decision_basis": basis,
            "observation": observation if phase == "observe" else None,
            "budget_before": before,
            "budget_after": state["actions_left"],
            "next_phase": state["phase"],
        })

    receipt = {
        "status": state["status"],
        "observed_value": state["observed"],
        "actions_used": max_actions - state["actions_left"],
    }
    return receipt, trace


assert run(3)[0]["status"] == "success"
assert run(2)[0]["status"] == "budget_exhausted"
assert run(0)[0]["actions_used"] == 0
print(json.dumps(run(3)[0], ensure_ascii=False))
```

这里的 `step_id` 是状态迁移编号，`actions_used` 才是外部动作次数。真实系统还应分开统计模型调用、工具调用与重规划次数。

此例的工具结果直接提供模拟环境的权威值；真实环境的 Observation 可能陈旧或不完整，不能直接沿用这一假设。把 `plan` 换成模型调用也不自动补齐授权、错误恢复和证据验证。

<a id="agent-1-practice"></a>

## 实践任务

1. 运行示例，画出 `plan → act → observe → verify → finish` 的状态转换图。
2. 增加一次可识别的只读观测超时，验证失败不会被当作有效数值。
3. 将目标换成“定位本地测试失败原因”，分别定义目标、状态、动作与成功证据。
4. 给一条错误轨迹标出状态缺失、越权动作、未消费反馈和错误终止。

<a id="agent-1-acceptance"></a>

## 验收标准

- [ ] 能区分模型输出、宿主调度、工具执行和环境变化。
- [ ] 能用 $b_t,a_t,o_{t+1},B_t$ 解释每一轮决策。
- [ ] 不依赖隐藏推理文本即可还原执行过程。
- [ ] 示例在预算不足时明确结束，不声称目标完成。

[返回学习清单](学习清单.md#agent-architecture-list-foundation)
