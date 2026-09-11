# 二、函数、类与 Python 常用抽象

[返回学习清单](学习清单.md#python-list-functions)

目标：用函数组织计算，用数据类表达数据，用协议和资源管理机制连接模块。示例以 Python 3.11+ 为基准。

## 小主题导航

- [1. 参数、返回值与可变默认参数](#py2-functions)
- [2. 作用域、闭包与延迟绑定](#py2-scope)
- [3. 类、方法、继承与组合](#py2-classes)
- [4. dataclass 与可变字段](#py2-dataclass)
- [5. 可迭代对象、迭代器与生成器](#py2-iteration)
- [6. 装饰器与 wraps](#py2-decorators)
- [7. 异常处理与异常链](#py2-exceptions)
- [8. 上下文管理器与资源清理](#py2-context)
- [9. 协议方法、相等性与哈希](#py2-protocols)
- [10. 实践与验收](#py2-practice)

---

<a id="py2-functions"></a>

## 1. 参数、返回值与可变默认参数

```python
def summarize(values, *, scale=1.0):
    total = sum(values) * scale
    return total, len(values)

amount, count = summarize([1, 2, 3], scale=2.0)
assert (amount, count) == (12.0, 3)
```

| 写法 | 含义 |
|---|---|
| `f(a, b=1)` | 位置或关键字传参 |
| `f(a, /, b)` | `/` 前的参数只能按位置传入 |
| `f(a, *, b)` | `*` 后的参数只能按关键字传入 |
| `f(*args)` | 收集额外位置参数为元组 |
| `f(**kwargs)` | 收集额外关键字参数为字典 |
| `f(*values, **options)` | 调用时解包参数 |

没有显式 `return` 时返回 `None`；`return a, b` 实际返回一个元组。传参传递的是对象引用，函数内重新绑定参数名不会重新绑定调用方变量，但修改共享可变对象会影响调用方。

### 默认参数只在定义时求值

```python
def append_bad(value, items=[]):
    items.append(value)
    return items

assert append_bad(1) == [1]
assert append_bad(2) == [1, 2]
```

独立列表应在每次调用时创建：

```python
def append_value(value, items=None):
    if items is None:
        items = []
    items.append(value)
    return items

assert append_value(1) == [1]
assert append_value(2) == [2]
```

时间戳和随机数作为默认参数也会在定义时固定；需要每次重新获取时，把计算放进函数体。

<a id="py2-scope"></a>

## 2. 作用域、闭包与延迟绑定

```text
LEGB：Local -> Enclosing -> Global -> Builtins
      当前函数 -> 外层函数 -> 模块 -> 内置名字
```

- 函数内赋值通常创建局部绑定；读取后再赋值可能触发 `UnboundLocalError`。
- `global` 重新绑定模块级名字；`nonlocal` 重新绑定外层函数已有名字。
- 修改一个已捕获列表的内容不等于重新绑定这个列表的名字。

```python
def make_counter():
    count = 0

    def increment():
        nonlocal count
        count += 1
        return count

    return increment

counter = make_counter()
assert (counter(), counter()) == (1, 2)
```

### 循环中的闭包

```python
bad = [lambda: index for index in range(3)]
good = [lambda index=index: index for index in range(3)]
assert [function() for function in bad] == [2, 2, 2]
assert [function() for function in good] == [0, 1, 2]
```

闭包调用时才读取外层绑定；默认参数则在每次创建函数时保存当前值。需要绑定参数时也可使用 `functools.partial`。

<a id="py2-classes"></a>

## 3. 类、方法、继承与组合

```python
class Task:
    category = "local"

    def __init__(self, title, completed=False):
        self.title = title
        self.completed = completed

    @classmethod
    def from_mapping(cls, data):
        return cls(data["title"], data.get("completed", False))

    @staticmethod
    def normalize_title(title):
        return title.strip()

    @property
    def pending(self):
        return not self.completed

    def finish(self):
        self.completed = True

first = Task.from_mapping({"title": "learn"})
second = Task("test")
first.finish()
assert not first.pending
assert second.pending
assert Task.normalize_title(" learn ") == "learn"
```

| 成员 | 隐式第一个参数 | 用途 |
|---|---|---|
| 实例方法 | `self` | 操作实例状态 |
| `classmethod` | `cls` | 替代构造方法、类级行为 |
| `staticmethod` | 无 | 放在类命名空间中的普通函数 |
| `property` | `self` | 用属性访问形式暴露计算或受控状态 |

类属性属于类，实例属性属于各实例；不要把每个实例应独立的列表定义成共享类属性。`staticmethod` 不比普通模块函数更高级，没有明显归属时用模块函数即可。

### 继承与组合

```text
继承：子类是父类的一种，应该满足父类对外契约。
组合：对象持有另一个对象，把部分工作委托给它。
```

例如任务服务持有一个存储对象，通常比“任务服务继承数据库连接”更合理。依赖替换详见[第四章](四、项目结构、依赖管理、类型与配置.md#py4-interfaces)。

<a id="py2-dataclass"></a>

## 4. `dataclass` 与可变字段

```python
from dataclasses import dataclass, field

@dataclass
class TaskResult:
    task_id: str
    success: bool
    messages: list[str] = field(default_factory=list)

first = TaskResult("a", True)
second = TaskResult("b", False)
first.messages.append("done")
assert first.messages == ["done"]
assert second.messages == []
assert first.messages is not second.messages
```

`default_factory` 为每个实例创建独立默认对象。`dataclass` 默认生成初始化、展示和相等比较等方法，但不会自动按注解校验外部数据。

```python
from dataclasses import dataclass

@dataclass(frozen=True)
class Coordinate:
    x: int
    y: int

assert Coordinate(1, 2) == Coordinate(1, 2)
assert len({Coordinate(1, 2), Coordinate(1, 2)}) == 1
```

`frozen=True` 限制字段重新赋值，不会递归冻结字段内部的列表或字典；可哈希性仍取决于字段及生成规则。

<a id="py2-iteration"></a>

## 5. 可迭代对象、迭代器与生成器

```text
可迭代对象：能通过 iter(obj) 取得迭代器。
迭代器：   能被 next(obj) 推进一步，耗尽时抛出 StopIteration。
生成器：   由含 yield 的函数或生成器表达式创建的一类迭代器。
```

```python
values = [10, 20]
iterator = iter(values)
assert next(iterator) == 10
assert next(iterator) == 20
assert next(iterator, None) is None
assert list(values) == [10, 20]
assert list(iterator) == []
```

逐条生成记录：

```python
def numbered_records(lines):
    for line_number, line in enumerate(lines, start=1):
        yield {"line": line_number, "text": line.rstrip("\n")}

records = numbered_records(["first\n", "second\n"])
assert next(records) == {"line": 1, "text": "first"}
assert list(records) == [{"line": 2, "text": "second"}]
```

生成器函数被调用时返回生成器对象，函数体在推进迭代时才执行。`list(generator)` 会一次性消耗剩余结果，不能因此宣称整个流程仍为常量内存。

如果生成器内部持有文件且调用方提前停止迭代，需要明确关闭生成器，或由外层 `with` 持有文件，再把行迭代器传给生成器。

<a id="py2-decorators"></a>

## 6. 装饰器与 `functools.wraps`

```text
@decorate
 def function(...): ...

等价于：function = decorate(function)
```

```python
import logging
from functools import wraps
from time import perf_counter

logger = logging.getLogger(__name__)

def timed(function):
    @wraps(function)
    def wrapper(*args, **kwargs):
        started = perf_counter()
        try:
            return function(*args, **kwargs)
        finally:
            logger.info(
                "function=%s elapsed_ms=%.3f",
                function.__name__,
                (perf_counter() - started) * 1000,
            )

    return wrapper

@timed
def add(left, right):
    return left + right

assert add(2, right=3) == 5
assert add.__name__ == "add"
assert add.__wrapped__(2, 3) == 5
```

`wraps` 保留函数名、文档等元信息，并设置 `__wrapped__`。同步包装器不能正确计量异步函数的实际执行时间；异步版本需要在 `async def wrapper` 内 `await function(...)`。

<a id="py2-exceptions"></a>

## 7. 异常处理与异常链

| 结构 | 执行条件 |
|---|---|
| `try` | 尝试执行可能失败的操作 |
| `except SpecificError` | 捕获对应类型及其子类 |
| `else` | `try` 正常结束，没有异常 |
| `finally` | 正常返回或异常离开时执行清理 |

```python
class InvalidTaskId(ValueError):
    pass

def parse_task_id(text):
    try:
        value = int(text)
    except ValueError as exc:
        raise InvalidTaskId("task_id 必须是整数") from exc
    else:
        if value <= 0:
            raise InvalidTaskId("task_id 必须为正数")
        return value

assert parse_task_id("12") == 12
try:
    parse_task_id("bad")
except InvalidTaskId as exc:
    assert isinstance(exc.__cause__, ValueError)
```

- 在能恢复或转换语义的层捕获异常；无法处理时保留堆栈继续向上抛出。
- 不用裸 `except` 吞掉退出、取消等信号；不把解析失败伪装成正常空结果。
- `finally` 内的 `return` 会覆盖之前的返回值或异常，应避免。
- 只在明确需要隐藏异常链时使用 `from None`，不能拿它遮蔽排错证据。

<a id="py2-context"></a>

## 8. 上下文管理器与资源清理

```text
with manager as value:
    body

进入：manager.__enter__()
退出：manager.__exit__(异常类型, 异常对象, traceback)
```

`__exit__` 返回真值表示抑制异常；通常应返回 `False` 或 `None` 让异常继续传播。

用 `contextlib.contextmanager` 表达“获取 → 使用 → 清理”：

```python
from contextlib import contextmanager
from io import StringIO

@contextmanager
def managed_buffer(text):
    buffer = StringIO(text)
    try:
        yield buffer
    finally:
        buffer.close()

with managed_buffer("hello") as normal:
    assert normal.read() == "hello"
assert normal.closed

try:
    with managed_buffer("hello") as failed:
        raise RuntimeError("simulated failure")
except RuntimeError:
    pass
assert failed.closed
```

生成器式上下文管理器需要恰好 `yield` 一次。多个动态资源可以使用 `ExitStack`，异步资源对应 `async with` 与 `AsyncExitStack`。

<a id="py2-protocols"></a>

## 9. 协议方法、相等性与哈希

| 方法 | 对应操作 |
|---|---|
| `__repr__` | 调试展示 `repr(obj)` |
| `__len__` | `len(obj)` |
| `__iter__`、`__next__` | 迭代 |
| `__enter__`、`__exit__` | `with` |
| `__eq__` | `==` |
| `__hash__` | `hash()`、字典键、集合成员 |

重写 `__eq__` 后不能继续假设原来的身份哈希仍适用；相等对象必须拥有相等的哈希。可变且按字段比较的对象通常不应可哈希，不要随意给数据类加 `unsafe_hash=True`。

协议是“对象支持哪些操作”的契约，不要求所有对象都继承同一个具体基类。

<a id="py2-practice"></a>

## 10. 实践与验收

- [ ] 给 `timed` 增加“抛出异常仍记录耗时、原异常继续传播”的测试。
- [ ] 用 `TaskResult` 表示两个任务结果，断言列表字段完全独立。
- [ ] 将 `numbered_records` 接到文件行迭代器上，不使用 `readlines()`。
- [ ] 用正常结束、函数提前返回、内部抛出异常三条路径验证资源关闭。
- [ ] 能解释闭包捕获绑定、默认参数求值时机、组合与继承的选择。

[返回学习清单](学习清单.md#python-list-functions)
