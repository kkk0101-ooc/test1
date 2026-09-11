# 六、多线程、多进程与 asyncio

[返回学习清单](学习清单.md#python-list-concurrency)

目标：按工作负载选择并发方式，并让任务数、内存、超时、失败和退出行为都可控。`TaskGroup`、`asyncio.timeout` 示例要求 Python 3.11+。

## 小主题导航

- [1. 并发、并行与 GIL](#py6-models)
- [2. 线程池、锁与线程安全](#py6-threads)
- [3. 进程池、启动方式与通信成本](#py6-processes)
- [4. 协程、事件循环与 Task](#py6-async)
- [5. 有界队列、Worker 与背压](#py6-backpressure)
- [6. 异常、超时、取消与结构化并发](#py6-cancellation)
- [7. 并发测试与性能验收](#py6-practice)

---

<a id="py6-models"></a>

## 1. 并发、并行与 GIL

```text
并发：多个任务在一段时间内交替推进。
并行：多个任务在同一时刻实际执行。
```

| 工作负载 | 常见选择 | 原因 |
|---|---|---|
| 大量等待网络，调用库为同步接口 | 线程池 | 等待 I/O 时可让出执行机会 |
| 大量等待网络，完整调用链支持异步 | `asyncio` | 用较少线程协调许多等待任务 |
| 纯 Python CPU 密集任务 | 进程池 | 默认 GIL 构建下可使用多个 CPU 核 |
| 释放 GIL 的数值扩展计算 | 实测线程/进程 | 底层库可能已自行并行，需防止过度订阅 |

默认启用 GIL 的 CPython 构建中，同一进程的线程通常不能并行执行 Python 字节码，但阻塞 I/O 和释放 GIL 的扩展计算需要另行讨论。GIL 不保护跨多步操作的业务不变量，也不是数据库事务锁。

Python 3.13 起提供可选 free-threaded 构建；它不等于所有 Python 都没有 GIL，扩展兼容性和实际启用状态也需要检查。不要仅根据版本号断言线程一定能加速。

串行部分限制并行收益：

$$
S(p)\le\frac{1}{(1-f)+f/p}
$$

其中 $f$ 是可并行比例，$p$ 是并行执行单元数；真实运行还需计入启动、通信、锁竞争和调度开销。

<a id="py6-threads"></a>

## 2. 线程池、锁与线程安全

```python
from concurrent.futures import ThreadPoolExecutor, as_completed
from time import sleep

def simulated_io(value):
    sleep(0.01)
    return value * 2

with ThreadPoolExecutor(max_workers=4) as pool:
    futures = {pool.submit(simulated_io, value): value for value in range(6)}
    results = {}
    for future in as_completed(futures):
        original = futures[future]
        results[original] = future.result()
assert results == {value: value * 2 for value in range(6)}
```

`future.result()` 才会把任务异常重新抛到调用方；忽略 Future 就可能漏掉失败。`map` 按输入顺序产出结果，`as_completed` 按完成顺序产出；上例输入规模固定，海量输入不能一次性提交所有 Future。

### 多步共享状态使用锁

```python
from concurrent.futures import ThreadPoolExecutor
from threading import Lock

counts = {"done": 0}
lock = Lock()

def increment():
    with lock:
        counts["done"] += 1

with ThreadPoolExecutor(max_workers=4) as pool:
    list(pool.map(lambda _: increment(), range(100)))
assert counts["done"] == 100
```

- 临界区尽量短，不拿着锁等待网络。
- 多把锁按统一顺序获取，避免互相等待造成死锁。
- 线程通信可使用有容量上限的 `queue.Queue`。
- `future.result(timeout=...)` 只是限制调用方等待时间，不会杀死正在运行的线程。

底层 I/O 仍需自身超时；无法强制安全中断线程时，使用协作退出信号或调整任务隔离方式。

<a id="py6-processes"></a>

## 3. 进程池、启动方式与通信成本

将下面示例保存为独立脚本运行，而不是直接放进无法导入 `__main__` 的交互式环境：

```python
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp

def sum_squares(limit):
    return sum(value * value for value in range(limit))

def main():
    context = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=2, mp_context=context) as pool:
        results = list(pool.map(sum_squares, [10000, 20000]))
    assert results[0] == sum_squares(10000)

if __name__ == "__main__":
    main()
```

- `spawn` 启动新解释器并导入模块，需要入口保护。
- 任务函数应为可导入的顶层函数；局部函数和 lambda 通常不能直接交给进程池序列化。
- 输入和结果通常经序列化传输，修改子进程中的普通列表不会自动修改父进程列表。
- 大数组频繁往返可能抵消计算收益；按需使用任务分块或明确的共享内存方案。
- `fork`、`spawn`、`forkserver` 的默认值随平台和 Python 版本变化，不依赖默认启动方式。

进程间可使用 `multiprocessing.Queue`、Pipe 或共享内存；共享内存只解决数据位置，不自动解决同步与生命周期问题。

<a id="py6-async"></a>

## 4. 协程、事件循环与 Task

```python
import asyncio

async def fetch_value(value):
    await asyncio.sleep(0.01)
    return value * 2

async def main():
    coroutine = fetch_value(1)
    first = await coroutine
    task = asyncio.create_task(fetch_value(2))
    second = await task
    assert (first, second) == (2, 4)

asyncio.run(main())
```

```text
async def 调用：创建协程对象，不等于已经执行。
await coroutine：执行/等待该协程的结果。
create_task：将协程调度为 Task，由事件循环推进。
asyncio.run：顶层创建和关闭事件循环，不在运行中的事件循环内嵌套调用。
```

单个事件循环线程上，协程需要在可挂起的等待点让出执行机会。`async def` 内调用 `time.sleep`、同步 HTTP 请求或长循环，仍然会阻塞事件循环。

```python
import asyncio
from pathlib import Path

async def read_text(path):
    return await asyncio.to_thread(Path(path).read_text, encoding="utf-8")
```

`to_thread` 适合迁移阻塞 I/O；默认 GIL 构建下不等于把纯 Python CPU 计算变成多核并行。取消外层等待也不保证线程中的操作立即停止。

<a id="py6-backpressure"></a>

## 5. 有界队列、Worker 与背压

```text
只有 Semaphore：限制同时进入临界区的数量，但未必限制已创建的 Task 总数。
有界 Queue + 固定 Worker：同时限制等待队列和执行中任务。
背压：队列满时生产者等待，避免生产速度无限超过消费速度。
```

下面采用**单项失败则整批失败**的策略。`operation` 和 `consume` 都是异步可调用对象，结果按完成顺序处理，不在内部累计全部结果。

```python
import asyncio

async def run_bounded(items, operation, consume, workers=4, buffer_size=8, timeout=1.0):
    if workers < 1 or buffer_size < 1 or timeout <= 0:
        raise ValueError("并发数、队列容量和超时必须为正")
    queue = asyncio.Queue(maxsize=buffer_size)
    stop = object()

    async def produce():
        for item in items:
            await queue.put(item)
        for _ in range(workers):
            await queue.put(stop)

    async def work():
        while True:
            item = await queue.get()
            try:
                if item is stop:
                    return
                async with asyncio.timeout(timeout):
                    result = await operation(item)
                    await consume(result)
            finally:
                queue.task_done()

    async with asyncio.TaskGroup() as group:
        group.create_task(produce())
        for _ in range(workers):
            group.create_task(work())
```

辅助任务数为 `workers + 1`，内部待处理项数量为 $O(\text{buffer\_size}+\text{workers})$；这不包含输入本身、下游结果存储和单条记录大小。`items` 的推进必须是快速非阻塞操作；慢速文件或网络生产者需要异步迭代或线程适配。

接着运行：

```python
async def demo():
    output = []

    async def double(value):
        await asyncio.sleep(0)
        return value * 2

    async def collect(value):
        output.append(value)

    await run_bounded(range(10), double, collect, workers=3, buffer_size=2)
    assert sorted(output) == list(range(0, 20, 2))

asyncio.run(demo())
```

这里为了验证才把少量结果保存到列表。真实大量结果应逐条写入受控下游；有界输入队列不能弥补无限增长的结果列表。

<a id="py6-cancellation"></a>

## 6. 异常、超时、取消与结构化并发

| 机制 | 行为 |
|---|---|
| `TaskGroup` | 一个子任务发生非取消异常时，取消其他任务并等待清理，通常汇总为 `ExceptionGroup` |
| `gather` 默认模式 | 把首个异常传播给等待者，不自动保证取消所有其他任务 |
| `gather(return_exceptions=True)` | 把异常放入结果列表，调用方必须逐项检查 |
| `asyncio.timeout` | 超时后取消当前等待，在上下文外转换为 `TimeoutError` |
| `Task.cancel()` | 请求取消，在后续可处理的挂起点生效，不是强制杀线程 |

```python
import asyncio

async def wait_with_cleanup(resource, operation):
    try:
        return await operation()
    except asyncio.CancelledError:
        raise
    finally:
        await resource.aclose()
```

示例中的资源需提供可取消安全的异步关闭接口；不要捕获 `CancelledError` 后返回一个伪成功值。清理操作本身也可能失败或被再次取消，需要按所用资源的真实生命周期约定设计。

选择批处理失败策略：

- **Fail-fast**：任一失败即取消整批，适用于结果缺一不可的计算。
- **逐项收集**：只捕获预期业务异常并记录成功/失败，适用于独立任务；仍让取消信号传播。
- **事务补偿**：已经提交的数据库写入或远端副作用不会因取消 Task 自动撤销。

超时能限制合作式异步等待，但不能抢占一段不让出执行权的 Python 死循环。

<a id="py6-practice"></a>

## 7. 并发测试与性能验收

在本地可控服务上比较串行、线程池和异步客户端，禁止依赖付费 API 或对公共服务压测。

$$
\text{吞吐量}=\frac{\text{完成请求数}}{\text{总耗时}}
$$

同时报告成功率、p50/p95 延迟、峰值内存、并发数和连接池配置。并发提高可能降低总耗时，也可能因排队增加单请求延迟。

- [ ] 在 `operation` 中注入超时与异常，确认 `TaskGroup` 返回前所有子任务已收尾。
- [ ] 主动取消 `run_bounded`，验证生产者、Worker 和资源都退出，没有孤立 Task。
- [ ] 输入远大于队列容量，记录峰值任务数与内存，确认没有一次性创建全部 Task。
- [ ] 用纯 Python CPU 任务比较线程池与进程池，分别记录预热、启动和通信成本。
- [ ] 区分“停止等待”“取消协程”“停止线程”“回滚外部副作用”。

[返回学习清单](学习清单.md#python-list-concurrency)
