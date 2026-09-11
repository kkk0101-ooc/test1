# 七、HTTP、API 开发与外部服务调用

[返回学习清单](学习清单.md#python-list-api)

目标：能区分网络、HTTP、数据格式与业务失败，设计输入可验证、权限明确、重试安全的接口。Python 示例以 3.11+ 为基准，第三方示例使用 HTTPX、FastAPI 和 Pydantic v2。

## 小主题导航

- [1. 从 DNS 到 HTTPS](#py7-http)
- [2. 方法、状态码与资源设计](#py7-contract)
- [3. 同步与异步 HTTP 客户端](#py7-clients)
- [4. 有限重试、退避与总时间预算](#py7-retries)
- [5. 幂等键与重复写入](#py7-idempotency)
- [6. FastAPI、Pydantic 与错误响应](#py7-server)
- [7. 认证、授权与输入边界](#py7-security)
- [8. 限流、连接池与流式协议](#py7-streaming)
- [9. 实践与验收](#py7-practice)

---

<a id="py7-http"></a>

## 1. 从 DNS 到 HTTPS

典型 HTTP/1.1 或 HTTP/2 请求：

```text
解析主机名 -> 建立 TCP 连接 -> TLS 握手及证书校验
          -> 发送 HTTP 请求 -> 接收响应 -> 复用或关闭连接
```

已有 DNS 缓存和连接池时可复用前面的结果；HTTP/3 使用基于 UDP 的 QUIC，不能把所有 HTTP 都解释成 TCP。

| 层 | 解决的问题 |
|---|---|
| DNS | 主机名对应哪些网络地址 |
| TCP | 有序可靠字节流，不提供应用消息边界 |
| TLS | 加密、完整性和服务端身份验证 |
| HTTP | 方法、资源、状态、Header 与消息体 |

HTTPS 不等于业务请求已获授权，也不代表响应内容可信。保留 TLS 证书校验，不用 `verify=False` 规避环境问题。

<a id="py7-contract"></a>

## 2. 方法、状态码与资源设计

| 方法 | 常见用途 | 语义上的幂等性 |
|---|---|---|
| GET | 查询资源 | 应幂等且无业务写副作用 |
| POST | 创建资源或执行操作 | 不默认幂等 |
| PUT | 按已知地址替换资源 | 应幂等 |
| PATCH | 局部修改 | 取决于操作设计 |
| DELETE | 删除资源 | 目标效果应幂等，不要求每次响应相同 |

| 状态码 | 含义 |
|---|---|
| `200/201/204` | 成功、创建成功、成功且无响应体 |
| `400/422` | 请求格式或语义不合法 |
| `401` | 未提供有效认证 |
| `403` | 已认证但无权限 |
| `404` | 资源不存在，也可用于隐藏他人资源的存在性 |
| `409` | 冲突，例如幂等键对应不同请求 |
| `429` | 请求过多，需要遵守服务端限流策略 |
| `500/502/503/504` | 服务端或上游错误，不代表都应无条件重试 |

任务服务的接口契约：

```text
POST /tasks                  创建任务，返回 201 和资源 ID
GET  /tasks/{task_id}         查询当前用户自己的任务
GET  /tasks?after_id=0&limit=20  按稳定顺序分页
```

`Content-Type` 表示当前消息体格式，`Accept` 表示客户端接受的格式；`Authorization` 传递认证凭据。不要把密钥放在 URL 查询参数里，URL 容易进入日志与历史记录。

<a id="py7-clients"></a>

## 3. 同步与异步 HTTP 客户端

下面函数的 `base_url` 由调用方提供；练习时仅连接本地可控服务。HTTPX 客户端负责连接池复用，调用结束后关闭。

```python
import httpx

def list_tasks(base_url, token, limit=20):
    timeout = httpx.Timeout(5.0, connect=1.0, pool=1.0)
    with httpx.Client(base_url=base_url, timeout=timeout) as client:
        response = client.get(
            "/tasks",
            params={"limit": limit},
            headers={"Authorization": f"Bearer {token}"},
        )
        response.raise_for_status()
        payload = response.json()
        if not isinstance(payload, dict) or not isinstance(payload.get("items"), list):
            raise ValueError("服务返回了不符合契约的任务列表")
        return payload["items"]
```

批量请求时在外层共享一个客户端，不在每次循环中创建客户端：

```python
import httpx

async def list_tasks_async(client, token, limit=20):
    response = await client.get(
        "/tasks",
        params={"limit": limit},
        headers={"Authorization": f"Bearer {token}"},
    )
    response.raise_for_status()
    return response.json()

async def fetch_once(base_url, token):
    async with httpx.AsyncClient(base_url=base_url, timeout=5.0) as client:
        return await list_tasks_async(client, token)
```

完整响应模型验证可以复用 Pydantic；异步函数返回 JSON 不代表字段已满足业务契约。

| 失败层 | 典型信号 | 处理方向 |
|---|---|---|
| 连接失败 | `httpx.ConnectError` | 地址、DNS、网络、TLS |
| 等待超时 | `httpx.TimeoutException` | 区分 connect/read/write/pool |
| HTTP 错误 | `httpx.HTTPStatusError` | 按状态码和接口语义分类 |
| 解析错误 | JSON 解码失败 | 服务响应或契约问题 |
| 业务错误 | 字段不符、状态不可用 | 不能仅凭 `200` 判成功 |

HTTPX 的读超时约束等待数据块的时间，不是整次业务操作的绝对截止时间；流式返回可能持续很久。

<a id="py7-retries"></a>

## 4. 有限重试、退避与总时间预算

指数退避加全抖动：

$$
d_k\sim U\left(0,\min(d_{max},d_0 2^k)\right)
$$

下面只重试幂等 GET 的部分网络失败与 `429/502/503/504`，最多尝试 `attempts` 次，总预算包含请求和等待。`Retry-After` 同时支持秒数与 HTTP 日期。

```python
import asyncio
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import math
import random
import httpx

def retry_after_seconds(value):
    if value is None:
        return None
    try:
        delay = float(value)
    except ValueError:
        try:
            when = parsedate_to_datetime(value)
            if when.tzinfo is None:
                when = when.replace(tzinfo=timezone.utc)
            delay = (when - datetime.now(timezone.utc)).total_seconds()
        except (TypeError, ValueError, OverflowError):
            return None
    return max(0.0, delay) if math.isfinite(delay) else None

async def get_json_with_retry(client, path, attempts=3, total_timeout=10.0):
    if attempts < 1 or total_timeout <= 0:
        raise ValueError("尝试次数和总超时必须为正")
    async with asyncio.timeout(total_timeout):
        for attempt in range(attempts):
            response = None
            try:
                response = await client.get(path)
                response.raise_for_status()
                return response.json()
            except httpx.HTTPStatusError as exc:
                if exc.response.status_code not in {429, 502, 503, 504}:
                    raise
                if attempt == attempts - 1:
                    raise
            except (httpx.ConnectError, httpx.TimeoutException):
                if attempt == attempts - 1:
                    raise
            delay = random.uniform(0.0, min(2.0, 0.2 * 2**attempt))
            if response is not None:
                requested = retry_after_seconds(response.headers.get("Retry-After"))
                if requested is not None:
                    delay = max(delay, requested)
            await asyncio.sleep(delay)
```

若服务端要求等待的时间超过剩余预算，外层超时结束操作，不提前违规重试。示例处理小型、非流式响应；大响应另需大小限制与流式关闭策略。

不要重试取消信号、所有 `4xx`、结构性解析错误或永久配置错误。重试也会放大负载，需和调用链总预算、限流及熔断策略统一。

<a id="py7-idempotency"></a>

## 5. 幂等键与重复写入

```text
客户端超时 != 服务端未执行
```

请求可能已经写入数据库，只是响应丢失。POST 重试需要服务端明确支持幂等键，不能只给请求加一个 Header 就认为完成了去重。

推荐同一事务内维护：

```text
认证主体 + 操作类型 + 幂等键 -> 规范化请求指纹 + 已保存响应
```

1. 校验并规范化输入，从认证上下文取得用户身份。
2. 对“用户、操作、幂等键”设置唯一约束。
3. 首次请求在事务内创建任务并保存响应。
4. 同键同指纹返回已有响应；同键不同指纹返回 `409`。
5. 并发重复请求由唯一约束与事务处理，不靠进程内字典做唯一保障。

键的作用域、有效期、处理中状态和清理规则必须写进接口契约。外部支付、邮件等不在本地数据库事务中的副作用，还需要对方的幂等支持或 Outbox 等专门方案。

<a id="py7-server"></a>

## 6. FastAPI、Pydantic 与错误响应

以下是可独立运行的**输入校验服务**，只预览任务，不创建数据库记录；完整创建与查询由本章实践连接第五章存储层。

将代码保存为练习项目的 `app.py`：

```python
from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field, field_validator

app = FastAPI()

class TaskCreate(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    title: str = Field(min_length=1, max_length=200)
    priority: int = Field(default=0, ge=0, le=5)

    @field_validator("title")
    @classmethod
    def normalize_title(cls, value):
        value = value.strip()
        if not value:
            raise ValueError("title 不能为空白")
        return value

class TaskPreview(BaseModel):
    title: str
    priority: int

@app.post("/tasks/preview", response_model=TaskPreview)
def preview_task(payload: TaskCreate):
    return TaskPreview(title=payload.title, priority=payload.priority)
```

```bash
python -m uvicorn app:app --host 127.0.0.1 --port 8000
```

`strict=True` 避免把字符串数字或布尔值悄悄转换成整数；`extra="forbid"` 拒绝未知字段。非法请求通常返回 `422`，预期业务错误可用 `HTTPException` 映射为明确状态码，内部错误不直接向客户端暴露堆栈或 SQL。

FastAPI 的普通 `def` 路由通常在线程池执行；在 `async def` 中直接调用同步 SQLite 或阻塞客户端仍会阻塞事件循环。数据库连接应按驱动的线程规则在使用它的线程中创建和关闭。

<a id="py7-security"></a>

## 7. 认证、授权与输入边界

```text
认证：你是谁？凭据是否有效？
授权：你是否能访问这条具体记录或执行该操作？
```

真正的记录接口应在认证成功后，从可信认证上下文取得 `owner_id`，而不是相信请求体自报的用户 ID。

```sql
SELECT id, title, status
FROM tasks
WHERE id = ? AND owner_id = ?;
```

将身份和资源过滤一起放入查询，列表接口也必须过滤资源归属。修改、删除、导出和分页接口都要执行同样的授权规则。

- 本地练习可使用环境变量注入两组测试凭据；部署前不要沿用硬编码示例密钥。
- 使用成熟认证库处理 Token 校验、过期、签名和密钥轮换；自定义随机 Token 比较使用适当的恒定时间比较。
- HTTP 使用 TLS；日志不保存完整认证 Header、密钥或敏感正文。
- 若允许用户提交待访问 URL，要防范 SSRF，限制目标地址与重定向；不能把任意 URL 当作可信上游。

上面的预览服务无敏感资源，也未实现认证；不能把它当成已完成安全控制的生产任务服务。

<a id="py7-streaming"></a>

## 8. 限流、连接池与流式协议

| 机制 | 限制对象 |
|---|---|
| Semaphore/Worker 数 | 同时进行的操作数 |
| 每秒请求限流 | 单位时间内发出的请求数 |
| 连接池 | 可同时持有或复用的连接数 |
| 有界队列 | 等待处理的任务数量 |

并发为 10 不等于每秒最多 10 次请求。稳态下可用 Little 定律估算：

$$
L=\lambda W
$$

$L$ 为平均在途数量，$\lambda$ 为吞吐率，$W$ 为平均系统内停留时间；排队和尾延迟仍需测量。

| 方式 | 通信方向 | 常见用途 |
|---|---|---|
| 普通 HTTP 响应 | 请求后返回一个结果 | CRUD、短任务 |
| SSE | 服务端持续向客户端发送事件 | 文本生成流、状态通知 |
| WebSocket | 建立连接后双向消息 | 交互控制、双向实时通信 |

网络读取块不等于一个完整事件或一个完整 JSON；SSE 按事件分隔解析，UTF-8 字符也可能跨底层字节块。使用增量解码或成熟客户端，不对每个原始块独立解码并假设它恰好是一条记录。

流式接口要考虑关闭连接、心跳、读取超时、客户端断开、重连游标和重复事件去重；中途断开不能伪装成完整成功。客户端使用 `with client.stream(...)` 或 `async with client.stream(...)` 保证退出时释放连接。

<a id="py7-practice"></a>

## 9. 实践与验收

- [ ] 连接第五章的 SQLite 存储，实现创建、查询与分页，使用类型化响应模型。
- [ ] 加入两个测试身份，验证用户 A 无法查询、修改或分页读到用户 B 的记录。
- [ ] 在本地模拟 `429`、`503`、无效 JSON、连接失败和慢响应，验证错误分类与最多尝试次数。
- [ ] 模拟“服务器已提交但客户端超时”，使用同一幂等键重试后数据库仍只有一条记录。
- [ ] 并发发送相同幂等键，验证同请求返回同一结果，不同请求返回冲突。
- [ ] 为异步客户端同时设置在途上限、连接池容量和总超时，不调用付费或公共压测目标。

[返回学习清单](学习清单.md#python-list-api)
