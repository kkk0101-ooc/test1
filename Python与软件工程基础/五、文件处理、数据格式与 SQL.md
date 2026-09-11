# 五、文件处理、数据格式与 SQL

[返回学习清单](学习清单.md#python-list-storage)

目标：把外部文件可靠地转换为可查询数据，并能解释解析失败、事务回滚与持久化的边界。示例以 Python 3.11+ 为基准。

## 小主题导航

- [1. 路径、编码与文件生命周期](#py5-files)
- [2. JSON、JSONL、CSV 与序列化](#py5-formats)
- [3. 关系表、约束、查询与 JOIN](#py5-sql)
- [4. 参数化 SQL、事务与 ACID](#py5-transactions)
- [5. 索引、查询计划与数据库选择](#py5-indexes)
- [6. 原子替换与目录边界](#py5-atomic-paths)
- [7. JSONL 入库与 CSV 导出实践](#py5-practice)

---

<a id="py5-files"></a>

## 1. 路径、编码与文件生命周期

```python
from pathlib import Path
from tempfile import TemporaryDirectory

with TemporaryDirectory() as directory:
    path = Path(directory) / "message.txt"
    path.write_text("你好\n", encoding="utf-8")
    with path.open("r", encoding="utf-8") as file:
        assert file.readline() == "你好\n"
    assert file.closed
    assert path.read_bytes() == "你好\n".encode("utf-8")
```

| 模式 | 行为 |
|---|---|
| `r` | 读取，不存在时报错 |
| `w` | 创建或截断已有文件 |
| `a` | 追加，不清空已有内容 |
| `x` | 排他创建，已存在时报错 |
| `rb/wb` | 二进制读写，不指定文本编码 |

相对路径相对于进程当前工作目录，不是天然相对于源码文件。项目资源、用户输入和输出目录要分别约定；大文件使用行迭代或分块读取，不用 `read()` 把整个文件放进内存。

| 情况 | 应区分的含义 |
|---|---|
| 文件不存在 | 路径或输入缺失 |
| 空文件 | 没有字节，不一定是合法 JSON |
| 空 JSONL 文件 | 若契约允许，表示零条记录 |
| 字段不存在 | 结构不符合约定或使用默认策略 |
| 字段为 `null` | 字段存在，但值为空 |
| 编码/语法损坏 | 输入错误，不能伪装为有效空结果 |

<a id="py5-formats"></a>

## 2. JSON、JSONL、CSV 与序列化

| 格式 | 特征 | 常见边界 |
|---|---|---|
| JSON | 一个完整 JSON 值，可嵌套 | 大数组通常需要整体解析或专用流式解析器 |
| JSONL | 每个物理行一个 JSON 值 | 空行、行号、单条记录大小 |
| CSV | 表格字段，转义由方言控制 | 引号、分隔符、换行、表头与类型转换 |

```python
import csv
import json
from io import StringIO

text = json.dumps({"title": "学习", "priority": 2}, ensure_ascii=False, allow_nan=False)
assert json.loads(text)["priority"] == 2

buffer = StringIO(newline="")
writer = csv.DictWriter(buffer, fieldnames=["id", "title"])
writer.writeheader()
writer.writerow({"id": 1, "title": "read, test"})
buffer.seek(0)
assert list(csv.DictReader(buffer)) == [{"id": "1", "title": "read, test"}]
```

- CSV 从文件读写时使用 `newline=""`，交给 `csv` 模块处理换行和引号，不手写 `split(",")`。
- JSON 不原生表示 `datetime`、集合和任意 Python 类；需要显式转换约定。
- 标准 JSON 不支持 `NaN/Infinity`；输出用 `allow_nan=False`，需要严格输入时拒绝非标准常量。
- 不对不可信数据执行 `eval`、`pickle.load` 或不安全 YAML 加载；使用 JSON 或显式安全解析器。
- 输入校验还应限制文件总量、单条大小和嵌套深度，防止正常接口被超大数据耗尽资源。

CSV 导出如果直接交给电子表格打开，用户字段以 `=`、`+`、`-`、`@` 等开头可能被解释为公式。机器交换格式和面向电子表格的安全展示应分开定义，不能只靠 CSV 引号消除公式风险。

<a id="py5-sql"></a>

## 3. 关系表、约束、查询与 `JOIN`

在独立的练习数据库中执行：

```sql
PRAGMA foreign_keys = ON;

CREATE TABLE users (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL UNIQUE
);

CREATE TABLE tasks (
    id INTEGER PRIMARY KEY,
    owner_id INTEGER NOT NULL REFERENCES users(id),
    title TEXT NOT NULL CHECK (length(trim(title)) > 0),
    status TEXT NOT NULL CHECK (status IN ('pending', 'done'))
);
```

| 概念 | 作用 |
|---|---|
| 主键 | 唯一标识一行 |
| 外键 | 保证引用到存在的关联行，具体约束策略由数据库决定 |
| `UNIQUE` | 约束业务唯一性，注意各数据库对 `NULL` 的规则 |
| `NOT NULL` | 不允许空值，不代表字符串不能空白 |
| `CHECK` | 对行字段施加条件 |
| `NULL` | 未知或缺失，不等于零或空字符串 |

SQLite 外键检查要为每个连接开启，且应在事务外设置。不要以为写了 `REFERENCES` 就必然已启用检查。

```sql
SELECT t.id, t.title, u.name
FROM tasks AS t
JOIN users AS u ON u.id = t.owner_id
WHERE t.status = 'pending'
ORDER BY t.id
LIMIT 20;

SELECT owner_id, COUNT(*) AS task_count
FROM tasks
GROUP BY owner_id
HAVING COUNT(*) >= 2;
```

- `WHERE` 过滤行，`HAVING` 过滤聚合后的分组。
- `INNER JOIN` 只保留匹配行；`LEFT JOIN` 保留左表行，无匹配的右侧字段为 `NULL`。
- 判断空值使用 `IS NULL`，不是 `= NULL`。
- `COUNT(*)` 统计行数，`COUNT(column)` 不统计该列为 `NULL` 的行。
- 没有 `ORDER BY` 就不承诺顺序；分页排序应带唯一键防止相同排序字段造成不稳定结果。

<a id="py5-transactions"></a>

## 4. 参数化 SQL、事务与 ACID

```python
import sqlite3

connection = sqlite3.connect(":memory:")
try:
    connection.execute("CREATE TABLE notes (id INTEGER PRIMARY KEY, title TEXT NOT NULL)")
    with connection:
        connection.execute("INSERT INTO notes (id, title) VALUES (?, ?)", (1, "learn"))
        connection.execute("INSERT INTO notes (id, title) VALUES (?, ?)", (2, "temporary"))
        connection.execute("UPDATE notes SET title = ? WHERE id = ?", ("learn SQL", 1))
        connection.execute("DELETE FROM notes WHERE id = ?", (2,))
    assert connection.execute("SELECT title FROM notes WHERE id = ?", (1,)).fetchone() == ("learn SQL",)
    user_input = "' OR 1=1 --"
    rows = connection.execute("SELECT id FROM notes WHERE title = ?", (user_input,)).fetchall()
    assert rows == []
finally:
    connection.close()
```

SQLite 使用 `?` 占位符，其他驱动可能采用不同占位语法。参数化只替换**值**，不能把任意用户输入当成表名、列名或排序语句；动态标识符使用代码内允许列表映射。

```text
Atomicity：   一组写操作全部生效或全部回滚。
Consistency：事务前后满足数据库约束与正确实现的业务规则。
Isolation：  并发事务互相可见的程度由隔离级别和数据库实现决定。
Durability： 已提交结果按数据库与存储配置提供持久性保证。
```

`with connection:` 在事务存在时负责正常提交或异常回滚，**不会关闭连接，也不是一进入就必然开启事务**。示例使用传统事务控制模式；需要在第一条查询前就建立事务时，应显式选择事务策略。

- 捕获异常后若要整批回滚，应让异常离开事务块或主动回滚，不能吞错后继续提交。
- 不在数据库写事务中等待慢速外部网络，避免长时间持锁。
- “先查询不存在，再插入”不是可靠并发唯一性保证，应让唯一约束做最终裁决。
- 新版 Python 的 SQLite 事务接口有变化，项目应固定版本并明确 `autocommit`/`isolation_level` 策略。

<a id="py5-indexes"></a>

## 5. 索引、查询计划与数据库选择

```sql
CREATE INDEX idx_tasks_owner_status ON tasks(owner_id, status);

EXPLAIN QUERY PLAN
SELECT id, title FROM tasks
WHERE owner_id = 1 AND status = 'pending'
ORDER BY id;
```

索引用额外存储和写入维护成本换取部分查询加速。复合索引的列顺序、过滤选择性和排序方式都会影响效果；不要宣称“建索引后所有查询都更快”，应比较执行计划和实际工作负载。

| 选择 | 适合 | 要关注 |
|---|---|---|
| SQLite | 本地工具、测试、小型单机服务 | 同一时刻写入竞争、备份、连接生命周期 |
| PostgreSQL | 多客户端服务、更复杂并发和查询 | 服务运维、权限、连接池、网络故障 |
| ORM | 对象映射和重复 CRUD 代码 | N+1 查询、实际 SQL、事务与连接管理 |

SQLite WAL 可改善读写并发，但不意味着无限并行写，也不适合把数据库文件随意放到不支持其锁语义的网络文件系统。

<a id="py5-atomic-paths"></a>

## 6. 原子替换与目录边界

### 6.1 临时文件加原子替换

```python
import os
from pathlib import Path
import tempfile

def atomic_write_text(path, text):
    path = Path(path)
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, delete=False
        ) as file:
            temporary_path = Path(file.name)
            file.write(text)
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
```

父目录必须已存在；临时文件放在同一目录，避免跨文件系统替换。

```text
原子可见性：读者看到旧文件或新文件，不看到写了一半的目标文件。
断电持久性：还涉及目录 fsync、文件系统、操作系统和存储设备语义。
```

上面的例子同步临时文件内容，但没有同步父目录，因此不承诺断电后的完整持久性。文件权限、并发写入和多文件一致性也需要独立处理；原子替换不等于事务数据库。

### 6.2 限制用户路径的目录边界

```python
from pathlib import Path

def resolve_inside(root, user_path):
    root = Path(root).resolve()
    relative = Path(user_path)
    if relative.is_absolute():
        raise ValueError("不允许绝对路径")
    target = (root / relative).resolve()
    if not target.is_relative_to(root):
        raise ValueError("路径越过允许目录")
    return target
```

不能用字符串 `startswith` 检查目录边界，`/safe-other` 不是 `/safe` 的子目录。该方法适用于目录结构可信且不会被其他进程恶意改动的场景；检查后符号链接被替换仍可能形成竞态，高对抗场景需基于目录句柄、禁止跟随链接等系统级措施。

<a id="py5-practice"></a>

## 7. JSONL 入库与 CSV 导出实践

练习记录严格为 `{"id": 1, "title": "learn"}`。先验证输入，整个文件在同一个写事务中导入，失败时不保留前半批记录。

```python
import csv
import json
import sqlite3
from pathlib import Path

def reject_constant(value):
    raise ValueError(f"非法 JSON 常量: {value}")

def iter_tasks(path):
    with Path(path).open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            try:
                row = json.loads(line, parse_constant=reject_constant)
                if not isinstance(row, dict) or set(row) != {"id", "title"}:
                    raise ValueError("字段必须为 id 和 title")
                if type(row["id"]) is not int or row["id"] <= 0:
                    raise ValueError("id 必须为正整数")
                if not isinstance(row["title"], str) or not row["title"].strip():
                    raise ValueError("title 必须为非空文本")
            except ValueError as exc:
                raise ValueError(f"第 {line_number} 行无效: {exc}") from exc
            yield row

def import_tasks(connection, path):
    with connection:
        for row in iter_tasks(path):
            connection.execute(
                "INSERT INTO imported_tasks (id, title) VALUES (?, ?)",
                (row["id"], row["title"]),
            )

def export_tasks(connection, path):
    with Path(path).open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["id", "title"])
        for row in connection.execute("SELECT id, title FROM imported_tasks ORDER BY id"):
            writer.writerow(row)
```

这份 CSV 是机器交换数据；面向电子表格展示时还需前文的公式安全处理。

以下示例接着运行，所有文件都位于临时目录：

```python
from tempfile import TemporaryDirectory

with TemporaryDirectory() as directory:
    root = Path(directory)
    source = root / "tasks.jsonl"
    source.write_text('{"id": 1, "title": "learn"}\n', encoding="utf-8")
    connection = sqlite3.connect(root / "tasks.db")
    try:
        connection.execute(
            "CREATE TABLE imported_tasks (id INTEGER PRIMARY KEY, title TEXT NOT NULL)"
        )
        import_tasks(connection, source)
        export_tasks(connection, root / "tasks.csv")
        assert connection.execute("SELECT COUNT(*) FROM imported_tasks").fetchone()[0] == 1

        source.write_text(
            '{"id": 2, "title": "first"}\n{"id": 1, "title": "duplicate"}\n',
            encoding="utf-8",
        )
        try:
            import_tasks(connection, source)
        except sqlite3.IntegrityError:
            pass
        else:
            raise AssertionError("重复主键应使事务失败")
        assert connection.execute("SELECT COUNT(*) FROM imported_tasks").fetchone()[0] == 1
    finally:
        connection.close()
```

全文件事务适合有界练习数据；大规模导入需明确分批提交、失败恢复与去重策略，不把“分批部分成功”宣称成全文件原子性。

### 验收

- [ ] 测试不存在、空文件、空行、非法 UTF-8、损坏 JSON、缺字段、`null` 和 `bool` 类型 ID。
- [ ] 测试重复主键和中途损坏，确认原有数据不变、前半批新增记录已回滚。
- [ ] 将 SQL 注入式文本作为标题，确认它只作为普通值保存和查询。
- [ ] 测试 `../`、绝对路径和指向目录外的符号链接。
- [ ] 比较索引前后的查询计划，并解释原子替换与断电持久性的区别。

[返回学习清单](学习清单.md#python-list-storage)
