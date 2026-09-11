# 三、Agent 状态与工作记忆

[返回学习清单](学习清单.md#context-memory-list-state)

目标：用结构化状态、事件与快照恢复任务，不依赖完整聊天历史或隐藏推理过程。

## 小主题导航

- [1. 状态建模](#cm-3-state)
- [2. 工作记忆](#cm-3-working)
- [3. Event Log、快照与物化状态](#cm-3-events)
- [实践任务](#cm-3-practice)
- [验收标准](#cm-3-acceptance)

---

<a id="cm-3-state"></a>

## 1. 状态建模

### 1.1 状态不是历史文本

| 对象 | 表达什么 | 例子 |
|---|---|---|
| 对话消息 | 谁说了什么 | 用户提出只改测试 |
| 任务状态 | 现在应该做什么 | 当前步骤为复现，剩余 8 步 |
| 工作记忆 | 当前假设及局部证据 | 怀疑边界值处理错误 |
| 环境状态 | 外部世界实际是什么 | 文件哈希、进程状态 |

Agent 保存的是基于观测的状态估计 $b_t$，不等于真实状态 $s_t$：

$$
b_{t+1}=U(b_t,a_t,o_{t+1})
$$

$U$ 应有明确规则；例如没有测试通过证据，不能把 `running` 改成 `completed`。

### 1.2 最小状态实例

下面是虚构代码修复任务的一份合法值示例，不是 JSON Schema：

```json
{
  "schema_version": 1,
  "task_id": "repair-001",
  "version": 7,
  "goal": "修复空输入处理并通过验收测试",
  "constraints": ["不得修改公共接口"],
  "plan": [
    {"id": "reproduce", "depends_on": [], "status": "completed"},
    {"id": "repair", "depends_on": ["reproduce"], "status": "running"}
  ],
  "current_step": "repair",
  "verified_facts": [
    {"key": "empty_input_fails", "value": true, "source_ref": "obs-6", "version": 1}
  ],
  "open_questions": ["是否存在相同调用路径"],
  "artifacts": ["log-6"],
  "budget": {"steps_left": 8, "tokens_left": 12000},
  "status": "running",
  "termination_reason": null
}
```

生产 Schema 应固定各层对象字段并设置 `additionalProperties: false`，不能只封闭最外层。`verified_facts.value` 按事实类型约束，避免任意嵌套对象绕过类型检查。

关键字段规则：

- `schema_version` 表示结构版本，`version` 表示本任务状态修订号。
- `current_step` 必须指向存在且可执行的计划节点。
- `status` 使用枚举；终止状态必须带终止原因。
- 预算非负，已完成节点有验收证据。
- 事实还应带观测时间、适用环境与验证方式；“值为真”不代表永久为真。

### 1.3 状态迁移与并发

```text
pending → running → completed
              ├→ blocked
              └→ failed
```

重规划、重新验证和恢复都应通过明确事件，而不是直接改数据库字段。

乐观并发控制：

$$
\operatorname{write}(b',\operatorname{expected\_version}=v)
\quad\text{仅当}\quad\operatorname{current\_version}=v
$$

成功后版本递增；失败后重读并合并，不能覆盖其他分支的更新。不同字段可按明确规则合并，同一事实的矛盾值必须保留冲突。

---

<a id="cm-3-working"></a>

## 2. 工作记忆

### 2.1 三类信息分开

```text
事实：测试 X 在工作树指纹 W 下返回退出码 1，来源 obs-6
假设：可能是空列表未处理，需要最小复现验证
决策：先增加空输入测试，依据用户限制与 obs-6
```

事实由证据支持，假设等待检验，决策说明选择了什么及依据。三者不可通过一次摘要合并成“空列表就是根因”。

### 2.2 生命周期

$$
\text{临时变量与假设}
\rightarrow\text{验证}
\rightarrow\text{结果、失败原因、Artifact 引用}
$$

子任务结束后：

- 保留后续依赖的输入/输出与验证结果。
- 保留被排除假设及排除证据，避免重复尝试。
- 删除可重建的临时细节，必要时归档原始事件。
- 只有具备跨任务价值的信息才进入长期记忆。

Scratchpad 可以帮助当前推理，但不能成为唯一恢复介质。应保存可公开审计的简要计划、动作、关键依据与结果。

---

<a id="cm-3-events"></a>

## 3. Event Log、快照与物化状态

### 3.1 三者关系

- **Event Log**：按序记录发生的状态变化。
- **Snapshot / Checkpoint**：保存某个已确认事件位置的完整状态。
- **物化状态**：由事件计算得到、用于快速查询的当前视图。

$$
b_n=\operatorname{fold}(U,b_k,e_{k+1},\ldots,e_n)
$$

恢复从快照 $b_k$ 开始，只重放后续事件，而不是从全部对话重新猜测进度。

### 3.2 事件最小字段

```json
{
  "event_id": "event-8",
  "task_id": "repair-001",
  "sequence": 8,
  "previous_version": 7,
  "next_version": 8,
  "kind": "observation_verified",
  "actor": "verifier",
  "observation_ref": "obs-8",
  "artifact_refs": ["log-8"]
}
```

还应记录发生时间和持久化时间。排序以任务序号或明确因果关系为准，不能只依赖可能漂移的墙上时钟。

### 3.3 一致性约束

| 异常 | 处理 |
|---|---|
| 同一事件重复投递 | 用事件 ID 幂等消费 |
| 事件乱序 | 缓冲、拒绝或补齐前置事件，不跳序 |
| 缺少事件 | 阻止把不完整状态标为可恢复 |
| 半条日志或损坏快照 | 校验长度、结构和校验和，使用已确认快照 |
| 状态已更新但日志未写入 | 在同一事务中提交事件和物化状态 |
| 数据库提交但索引未更新 | 用 Outbox/增量任务更新可重建索引 |

重放 Reducer 应是确定且无外部副作用的。重放“已发送请求”的事件不等于再次发送请求；外部动作恢复见[第九章](九、长程任务、断点恢复与错误累积控制.md#cm-9-checkpoint)。

快照至少绑定状态版本、最后事件序号、Schema 版本与 Artifact 引用。原始 Observation 必须可追溯，不能只有模型解释。

<a id="cm-3-practice"></a>

## 实践任务

1. 为代码修复任务编写封闭 Schema，测试未知字段、负预算和非法状态转换。
2. 实现确定性 Reducer、事件去重和每若干事件生成快照。
3. 在任一事件后终止进程，比较恢复状态与不中断执行的状态。
4. 注入事件重复、缺失、乱序，以及两次并发版本更新。
5. 修改外部文件，验证旧的“已验证事实”会被识别为需要重验。

<a id="cm-3-acceptance"></a>

## 验收标准

- [ ] 不读取完整聊天也能恢复目标、约束、当前步骤和预算。
- [ ] 每个完成状态都有原始结果与验证证据。
- [ ] 重放结果一致且不会重复执行外部动作。
- [ ] 并发更新不会静默丢失事实或覆盖冲突。

[返回学习清单](学习清单.md#context-memory-list-state)
