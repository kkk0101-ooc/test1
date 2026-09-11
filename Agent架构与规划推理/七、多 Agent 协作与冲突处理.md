# 七、多 Agent 协作与冲突处理

[返回学习清单](学习清单.md#agent-architecture-list-multi-agent)

目标：明确多 Agent 的职责、通信、资源所有权与最终责任，用实验判断并行收益是否超过协调成本。

## 小主题导航

- [1. 多 Agent 的使用条件](#agent-7-boundaries)
- [2. 协作架构与角色](#agent-7-patterns)
- [3. 结构化委派与交付](#agent-7-contract)
- [4. 共享状态、所有权与合并](#agent-7-state)
- [5. 事实冲突与仲裁](#agent-7-conflicts)
- [6. Worker 失败、回收与降级](#agent-7-recovery)
- [7. 通信成本与净收益](#agent-7-cost)
- [实践任务](#agent-7-practice)
- [验收标准](#agent-7-acceptance)

---

<a id="agent-7-boundaries"></a>

## 1. 多 Agent 的使用条件

多 Agent 不是简单多开几个模型，而是存在多个具有明确职责或局部状态的执行单元，以及可检查的协调协议。

区分：

- 同一 Agent 调用多个工具，不一定是多 Agent。
- Planner、Executor、Critic 的串行分工可以是多角色，不一定并行。
- 多个模型同时回答同一问题，不自动带来独立证据或更高正确率。

适合并行的条件：

$$
\operatorname{parallel\_ready}=
\operatorname{independent\_inputs}
\land\operatorname{separable\_resources}
\land\operatorname{merge\_defined}
\land\operatorname{budget\_available}
$$

| 适合的任务 | 不适合直接并行的任务 |
|---|---|
| 分别分析互不依赖的模块 | 后一个动作必须消费前一个动作结果 |
| 独立检查接口、测试覆盖和调用关系 | 多个执行器同时改同一工作树 |
| 在隔离候选中比较不同方案 | 多人操作同一个不可逆外部对象 |
| 对独立数据分区做同口径检查 | 输出合并规则尚不明确的开放讨论 |

任务足够小或串行依赖很强时，单 Agent 通常更简单、更便宜。

---

<a id="agent-7-patterns"></a>

## 2. 协作架构与角色

| 架构 | 组织方式 | 优点 | 主要风险 |
|---|---|---|---|
| Supervisor–Workers | 中央分派、回收与合并 | 责任清楚，便于预算控制 | Supervisor 瓶颈 |
| Planner–Executor–Critic | 分解、执行、批评分离 | 专业化契约清晰 | 交接丢信息、Critic 复述 |
| Role-based Collaboration | 按领域角色划分任务 | 适合不同能力与权限 | 角色标签有了但产物边界不清 |
| Blackboard | 各角色向共享任务板发布结果 | 便于增量协作 | 共享事实冲突与并发写入 |
| Debate | 多个候选论证相互质疑 | 可暴露不同假设 | 投票不代表真值，容易互相说服 |
| 去中心化协作 | 节点间自主协调 | 减少单点协调压力 | 收敛、终止和责任更难定义 |

Blackboard 不是一个任意可写的大 Prompt，而应有条目类型、来源、版本、所有权和冲突处理规则。

无论如何分工，都要指定一个最终责任方决定：结果是否可合并、是否满足验收、是否提交或终止。

---

<a id="agent-7-contract"></a>

## 3. 结构化委派与交付

### 3.1 委派契约

以下为只读代码分析任务的示例值：

```json
{
  "assignment_id": "assignment-3",
  "attempt_id": "attempt-1",
  "worker_role": "test-coverage-reviewer",
  "goal": "列出空输入路径已有测试与缺失覆盖",
  "input_refs": ["issue-17", "workspace-snapshot-4"],
  "read_scope": ["src/parser.py", "tests/"],
  "write_scope": [],
  "allowed_tools": ["read", "search"],
  "constraints": ["不修改文件", "不执行外部网络请求"],
  "deliverables": ["测试位置列表", "覆盖缺口及证据"],
  "acceptance": ["每个结论可追溯到文件位置", "无法确认的内容明确标记"],
  "budget": {"max_tool_calls": 8, "max_output_tokens": 1500},
  "deadline_seconds": 120,
  "merge_owner": "supervisor"
}
```

`allowed_tools` 等字段需要执行器真正约束；只写在 Prompt 里不等于权限隔离。Worker 不得通过转委派获得超过原任务的权限。

### 3.2 交付契约

```text
assignment_id、attempt_id、status
conclusions、evidence_refs、artifact_refs
unresolved_questions、failure_reason、budget_used
input_version、output_version
```

Worker 可以返回 `completed / partial / failed / blocked` 等约定状态，但它的 `completed` 只代表委派任务完成，不代表总任务已经成功。

只共享结论、证据、必要的简要依据与产物，不要求复制完整隐藏推理过程。摘要不能替代可访问的原始证据。

---

<a id="agent-7-state"></a>

## 4. 共享状态、所有权与合并

### 4.1 三类状态

| 状态 | 谁维护 | 典型内容 |
|---|---|---|
| 局部状态 | Worker | 当前子任务、局部假设、已使用额度 |
| 共享任务状态 | Supervisor 或受控状态服务 | 全局计划、约束、任务分配、合并状态 |
| 环境状态 | 实际工具与外部系统 | 文件版本、进程、配置修订 |

全局硬约束不能被 Worker 的局部策略覆盖。Worker 的证据应带环境版本，Supervisor 合并时重新检查适用性。

### 4.2 写入冲突的四种办法

1. **单写者**：Workers 只返回建议或候选 Patch，由一个执行器应用。
2. **隔离工作区**：每个 Worker 在独立副本中工作，之后集中合并。
3. **乐观并发控制**：提交带预期版本，不匹配则拒绝并重新评估。
4. **锁或租约**：明确资源所有者；租约过期后还要防止旧执行器继续写入。

对带租约的远端写入，可使用单调递增的 fencing token；资源端拒绝旧 token，不能仅依赖 Worker 自觉停止。

独立文件修改也可能有语义冲突。例如一个 Worker 改返回类型，另一个 Worker 按旧类型新增测试。文本合并无冲突不代表程序行为兼容。

### 4.3 合并流程

```text
核对委派范围与输入版本
→ 收集产物与原始证据
→ 检查事实冲突与资源重叠
→ 在单一候选版本上合并
→ 运行整体验证
→ 最终责任方决定交付或重规划
```

最终成功属于合并后的候选版本，不能把多个隔离分支各自通过直接相加为整体通过。

---

<a id="agent-7-conflicts"></a>

## 5. 事实冲突与仲裁

| 冲突类型 | 示例 | 处理 |
|---|---|---|
| 事实冲突 | A 说测试通过，B 说失败 | 比较命令、候选版本、环境和原始报告 |
| 方案冲突 | 两个方案都满足需求但成本不同 | 在统一约束下比较收益、成本和可逆性 |
| 资源冲突 | 两个 Worker 申请修改同一文件 | 调整所有权、串行化或隔离候选 |
| 目标冲突 | 一个追求最小修改，另一个扩大重构 | 以用户目标与硬约束裁决 |

事实冲突的例子：

```text
Worker A：test_empty 通过，工作树 W₁
Worker B：test_empty 失败，工作树 W₂
```

这不一定是同一个事实的矛盾。先统一待验证版本，再复测；不能直接投票决定“测试通过”。

若来源、版本和检查范围一致仍冲突，应保留 `conflicted` 状态并追加独立验证。无法解决时报告不确定，不强行合成一致结论。

### 5.1 群体偏差

多个 Worker 读取同一错误摘要，可能产生高度相关的错误。减少相关性的方法包括独立输入证据、不同检查方法和独立验收，而不是只增加角色名。

Debate 可用于提出反例和暴露假设；是否正确仍需回到证据。

---

<a id="agent-7-recovery"></a>

## 6. Worker 失败、回收与降级

```text
pending → leased → running → submitted → accepted
                        ├→ failed
                        ├→ timed_out
                        └→ cancelled
```

`submitted` 仅代表 Worker 返回结果，Supervisor 验证后才能 `accepted`。

| 事件 | 处理 |
|---|---|
| Worker 明确失败 | 保存局部证据，按错误类别恢复或重新分派 |
| Worker 超时 | 判断是否仍有在途动作，避免重复副作用 |
| 结果迟到 | 核对 attempt ID 与版本，不覆盖已接受的新结果 |
| 返回不完整产物 | 接受可验证部分，回收剩余任务 |
| 多个 Worker 争用同一资源 | 暂停冲突写入，重建所有权 |
| Supervisor 接近预算上限 | 停止扩散任务，优先回收与验证 |

重新分派使用新的 attempt ID，并保持 assignment ID 追踪同一个逻辑任务。完成消息重复到达时，应幂等处理。

可降级为单 Agent 串行执行，或返回部分结果。不能为了让全部 Worker “成功”而删除失败记录或放宽验收标准。

---

<a id="agent-7-cost"></a>

## 7. 通信成本与净收益

若串行执行耗时约为 $\sum_i T_i$，理想并行耗时近似：

$$
T_{parallel}\approx\max_i T_i+T_{dispatch}+T_{sync}+T_{merge}+T_{verify}
$$

仅当任务独立、资源足够且没有严重限流时，这个近似才合理。通信和最终验证可能抵消全部并行收益。

Amdahl 定律给出理想加速上界：

$$
S(n)\leq\frac{1}{(1-p)+p/n}
$$

$p$ 为可并行比例，$n$ 为并行度；实际还需扣除通信、资源竞争和失败恢复开销。

总 Token：

$$
Tokens_{total}=Tokens_{supervisor}
+\sum_i Tokens_{worker_i}
+Tokens_{merge}+Tokens_{verify}
$$

共享上下文可能被多次复制与计费。应使用最小必要委派上下文、证据引用和简洁产物，而不是向所有角色广播完整历史。

### 7.1 必须同时比较的指标

- 任务成功率与错误成功声明率。
- 墙钟延迟及尾部延迟。
- 总 Token、总费用、工具调用数。
- 冲突次数、重复探索量、回收与重试次数。
- 合并后的验收结果，而非 Worker 自报完成率。

多 Agent 只有在这些指标的任务目标权衡下有净收益才值得使用；“看起来分工清晰”不是实验结论。

<a id="agent-7-practice"></a>

## 实践任务

1. 让 Supervisor 分派三个独立只读任务：接口约定检查、调用路径检查、测试覆盖检查。
2. 为每个 Worker 定义范围、额度、产物与证据要求，集中验证后合并。
3. 注入两个结论冲突、一个 Worker 超时、旧结果迟到和重复完成消息。
4. 对比单 Agent、角色分工串行、并行多 Agent，保持任务、模型与总预算口径一致。

<a id="agent-7-acceptance"></a>

## 验收标准

- [ ] 委派任务有明确契约、权限和最终责任方。
- [ ] 并行写入有所有权协议，迟到结果不会覆盖新状态。
- [ ] 事实冲突通过原始证据与复核解决，而不是投票。
- [ ] Worker 失败可回收或降级，不重复未知结果的副作用。
- [ ] 报告整体成功、延迟与总成本，能解释多 Agent 何时反而更差。

[返回学习清单](学习清单.md#agent-architecture-list-multi-agent)
