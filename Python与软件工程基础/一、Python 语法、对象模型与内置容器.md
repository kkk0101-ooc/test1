# 一、Python 语法、对象模型与内置容器

[返回学习清单](学习清单.md#python-list-basics)

目标：能判断一段 Python 代码操作的是哪个对象，选择合适的容器，并用断言验证结果。示例以 Python 3.11+ 为基准。

## 小主题导航

- [1. 条件、循环、推导式与解包](#py1-syntax)
- [2. 基本类型、文本与字节](#py1-types)
- [3. list、tuple、dict 与 set](#py1-containers)
- [4. 引用、赋值、浅拷贝与深拷贝](#py1-copy)
- [5. 可变性、可哈希性与相等性](#py1-identity)
- [6. 真值、短路与浮点数](#py1-truth)
- [7. 引用计数、垃圾回收与资源释放](#py1-gc)
- [8. 实践与验收](#py1-practice)

---

<a id="py1-syntax"></a>

## 1. 条件、循环、推导式与解包

### 1.1 条件与循环

```python
numbers = [3, -1, 0, 5]
positive = []
for index, value in enumerate(numbers):
    if value <= 0:
        continue
    positive.append((index, value))
assert positive == [(0, 3), (3, 5)]

count = 3
while count > 0:
    count -= 1
assert count == 0
```

- `break`：结束当前循环；`continue`：进入下一次迭代。
- `range(start, stop, step)` 不包含 `stop`，本身不创建完整列表。
- 循环的 `else` 在循环没有被 `break` 中断时执行，不表示“循环条件为假时执行一次”。

### 1.2 推导式与生成器表达式

```python
squares = [x * x for x in range(5) if x % 2 == 0]
lookup = {str(x): x * x for x in range(3)}
unique_lengths = {len(word) for word in ["a", "bb", "cc"]}
lazy_squares = (x * x for x in range(5))
assert squares == [0, 4, 16]
assert sum(lazy_squares) == 30
assert list(lazy_squares) == []
```

列表推导式立即构造列表；生成器表达式按需计算，遍历耗尽后不能从头重用。复杂的分支和副作用更适合普通循环。

### 1.3 切片、解包与配对

```python
values = [10, 20, 30, 40, 50]
assert values[1:4:2] == [20, 40]
assert values[::-1] == [50, 40, 30, 20, 10]
first, *middle, last = values
assert (first, middle, last) == (10, [20, 30, 40], 50)

names = ["alice", "bob"]
scores = [80, 95]
pairs = list(zip(names, scores, strict=True))
assert pairs == [("alice", 80), ("bob", 95)]
```

`zip` 默认按最短输入截断；Python 3.10+ 的 `strict=True` 可让长度不一致直接报错。列表切片创建新的外层列表，但其中的元素仍是原对象的引用。

<a id="py1-types"></a>

## 2. 基本类型、文本与字节

| 类型 | 关键性质 | 典型用途 |
|---|---|---|
| `int` | 整数精度受内存限制，不是固定 32 位 | 计数、索引 |
| `float` | 通常为 IEEE 754 双精度浮点数 | 近似数值计算 |
| `bool` | `True/False`，也是 `int` 的子类 | 条件状态 |
| `str` | 不可变 Unicode 文本 | 文本处理 |
| `bytes` | 不可变字节序列，索引结果为整数 | 文件、网络、编码结果 |
| `None` | 表示没有值的单例对象 | 缺省值、查询未命中 |

```python
text = "你好"
encoded = text.encode("utf-8")
assert len(text) == 2
assert len(encoded) == 6
assert encoded.decode("utf-8") == text
assert isinstance(True, int)
assert type(True) is not int
```

```text
str --encode(编码)--> bytes
bytes --decode(编码)--> str
```

`str(b"abc")` 得到的是字节对象的展示形式，不是解码；外部数据编码错误时应明确报错，不能默认用 `errors="ignore"` 丢弃内容。`len(str)` 统计 Unicode 码点，不一定等于屏幕上的可见字符数。

<a id="py1-containers"></a>

## 3. `list`、`tuple`、`dict` 与 `set`

| 容器 | 是否可变 | 顺序 | 重复元素 | 常见用途 |
|---|---|---|---|---|
| `list` | 是 | 按位置有序 | 允许 | 动态序列 |
| `tuple` | 容器本身不可变 | 按位置有序 | 允许 | 固定结构、多值返回 |
| `dict` | 是 | 保留插入顺序 | 键唯一 | 键值映射 |
| `set` | 是 | 不保证业务所需顺序 | 不允许重复 | 去重、集合运算 |

```python
items = [3, 1, 2]
items.append(4)
assert items.pop() == 4
assert sorted(items) == [1, 2, 3]
assert items == [3, 1, 2]
items.sort()
assert items == [1, 2, 3]

record = {"name": "alice", "score": 80}
record["score"] = 95
assert record.get("age") is None
assert "name" in record
assert list(record) == ["name", "score"]

left, right = {1, 2}, {2, 3}
assert left & right == {2}
assert left | right == {1, 2, 3}
assert left - right == {1}
```

- `sorted(iterable)` 返回新列表；`list.sort()` 原地排序并返回 `None`。
- `dict` 成员判断默认检查键；`dict.get()` 不能区分“键不存在”和“值本来就是 `None`”，需要时先检查 `key in mapping`。
- 单元素元组写成 `(value,)`；空集合写成 `set()`，`{}` 是空字典。
- 不在遍历字典或集合时直接改变其大小；先收集待删除项，再修改。

<a id="py1-copy"></a>

## 4. 引用、赋值、浅拷贝与深拷贝

```text
赋值：     新名字指向同一个对象。
浅拷贝：   新建外层容器，内层对象仍共享。
深拷贝：   递归复制可复制的对象图，并保留图内原有共享关系。
```

```python
from copy import deepcopy

original = [[1], [2]]
alias = original
shallow = original.copy()
deep = deepcopy(original)

original[0].append(9)
assert alias is original
assert shallow is not original
assert shallow[0] is original[0]
assert alias == shallow == [[1, 9], [2]]
assert deep == [[1], [2]]

original.append([3])
assert len(alias) == 3
assert len(shallow) == 2
```

### 原地修改与重新绑定

```python
items = [1]
alias = items
items += [2]
assert alias == [1, 2]

items = items + [3]
assert items == [1, 2, 3]
assert alias == [1, 2]
```

`+=` 是否原地修改取决于类型；不能将列表的行为套用到整数、字符串或所有自定义对象。

### 二维列表的共享引用

```python
bad = [[0] * 3] * 3
bad[0][0] = 1
assert bad == [[1, 0, 0], [1, 0, 0], [1, 0, 0]]
assert bad[0] is bad[1]

good = [[0] * 3 for _ in range(3)]
good[0][0] = 1
assert good == [[1, 0, 0], [0, 0, 0], [0, 0, 0]]
```

深拷贝不是修复数据结构设计的通用手段；文件、锁和网络连接也不能被当作普通数据随意深拷贝。

<a id="py1-identity"></a>

## 5. 可变性、可哈希性与相等性

```text
a == b：值是否相等，由类型的相等协议决定。
a is b：是否为同一个对象。
```

```python
a = [1, 2]
b = [1, 2]
assert a == b
assert a is not b

value = None
assert value is None
```

不要通过字符串驻留或小整数缓存解释业务正确性；比较值使用 `==`，判断 `None` 使用 `is None`。

可哈希对象必须满足：哈希值在其生命周期内稳定；若 `a == b`，则 `hash(a) == hash(b)`。反过来不成立，哈希值相同不代表值相等。

| 对象 | 能否作为字典键 | 原因 |
|---|---|---|
| `42`、`"name"` | 能 | 内置不可变、可哈希类型 |
| `(1, 2)` | 能 | 元素都可哈希 |
| `(1, [])` | 不能 | 内部列表不可哈希 |
| `[1, 2]`、`{1, 2}` | 不能 | 内置可变容器不可哈希 |
| `frozenset({1, 2})` | 能 | 不可变集合，元素可哈希 |

元组不能替换自己的元素，但元素所指向的列表仍可修改。自定义可变对象也可能按身份可哈希，因此“不可变”等同于“可哈希”并不是通用规则。

<a id="py1-truth"></a>

## 6. 真值、短路与浮点数

假值通常包括 `None`、`False`、数值零和空容器；字符串 `"0"` 与 `"False"` 都是真值。

```python
assert bool("False") is True
assert ([] or [1]) == [1]
assert (0 and "unused") == 0
```

`and/or` 返回操作数，而不是固定返回 `bool`，并且会短路求值。

```python
configured_limit = 0
limit = configured_limit if configured_limit is not None else 10
assert limit == 0
```

若 `0` 或空字符串是合法配置，不能写 `value or default` 把它们误当作缺失值。

浮点数近似比较：

$$
|a-b|\le\max(\text{rel\_tol}\cdot\max(|a|,|b|),\text{abs\_tol})
$$

```python
import math
from decimal import Decimal

assert 0.1 + 0.2 != 0.3
assert math.isclose(0.1 + 0.2, 0.3, rel_tol=1e-9, abs_tol=1e-12)
assert Decimal("0.1") + Decimal("0.2") == Decimal("0.3")
assert math.isnan(float("nan"))
```

靠近零的比较要考虑绝对容差；容差取决于业务误差预算。金额可用整数最小货币单位或从字符串构造的 `Decimal`，而非先引入浮点误差再转成 `Decimal`。

<a id="py1-gc"></a>

## 7. 引用计数、垃圾回收与资源释放

默认 CPython 主要通过引用计数管理对象生命周期，并通过循环垃圾回收处理部分引用环。

```text
del name：删除一个名字绑定，不保证对象立即销毁。
引用计数变为零：在常见 CPython 构建中通常会触发对象回收。
循环引用：可能需要循环垃圾回收器处理。
```

垃圾回收策略属于实现细节；不要依赖 `__del__`、离开作用域或进程退出及时关闭文件和连接。文件用 `with`，数据库与网络客户端用明确的上下文管理器或 `try/finally`。

资源管理详见[第二章](二、函数、类与%20Python%20常用抽象.md#py2-context)。

<a id="py1-practice"></a>

## 8. 实践与验收

### 8.1 词频、保序去重、分组与排序

```python
from collections import Counter, defaultdict

words = ["python", "sql", "python", "git"]
assert Counter(words) == {"python": 2, "sql": 1, "git": 1}
assert list(dict.fromkeys(words)) == ["python", "sql", "git"]

records = [
    {"name": "bob", "team": "A", "score": 80},
    {"name": "alice", "team": "A", "score": 95},
    {"name": "carol", "team": "B", "score": 95},
]
groups = defaultdict(list)
for row in records:
    groups[row["team"]].append(row["name"])
assert groups["A"] == ["bob", "alice"]

ranked = sorted(records, key=lambda row: (-row["score"], row["name"]))
assert [row["name"] for row in ranked] == ["alice", "carol", "bob"]
```

`dict.fromkeys` 要求元素可哈希；排序是稳定的，多字段排序要明确每个字段的升降序。

### 8.2 验收

- [ ] 能不用运行代码就画出嵌套列表的共享引用关系，再用断言验证。
- [ ] 能解释 `append()`、`sort()`、`copy()` 和 `sorted()` 的返回值及副作用。
- [ ] 能区分键缺失、值为 `None`、值为零与空容器。
- [ ] 能解释文本长度、编码后字节长度与解码失败。
- [ ] 为词频、分组和去重增加空输入、重复输入与大小写规则测试。

[返回学习清单](学习清单.md#python-list-basics)
