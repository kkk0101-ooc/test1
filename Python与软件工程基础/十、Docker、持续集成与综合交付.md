# 十、Docker、持续集成与综合交付

[返回学习清单](学习清单.md#python-list-delivery)

目标：把前九章的任务记录服务做成能安装、测试、持久化和部署的交付物，不额外引入 GPU、模型权重或付费 API。本章配置是练习模板，需要在自己的练习项目中完成实现后验证，并非当前仓库已部署的服务。

## 小主题导航

- [1. 镜像、容器、网络与持久化](#py10-concepts)
- [2. Dockerfile、构建上下文与缓存](#py10-image)
- [3. 运行时配置、权限与容器边界](#py10-runtime)
- [4. Docker Compose 与依赖就绪](#py10-compose)
- [5. 持续集成与构建验证](#py10-ci)
- [6. 优雅关闭、健康检查与回滚](#py10-operations)
- [7. 综合项目的模块与接口](#py10-project)
- [8. 完整验收矩阵](#py10-acceptance)
- [9. 必须能够独立回答的问题](#py10-questions)

---

<a id="py10-concepts"></a>

## 1. 镜像、容器、网络与持久化

| 概念 | 含义 |
|---|---|
| 镜像 Image | 只读层和启动配置组成的构建产物 |
| 容器 Container | 镜像的运行实例，带可写层和进程 |
| Dockerfile | 构建镜像的步骤 |
| 构建上下文 | 构建工具能读取的一组文件，受 `.dockerignore` 影响 |
| 端口映射 | 把主机端口转发到容器端口 |
| Volume | 独立于容器生命周期的持久化存储 |
| Bind mount | 将主机指定路径挂载到容器 |
| 容器网络 | 决定容器间及容器与主机的通信方式 |

```text
代码和运行依赖 -> 镜像
临时工作文件   -> 容器可写层或临时挂载
任务数据库     -> 明确的持久化 Volume
```

容器内的 `localhost` 指该容器自身，不是宿主机或其他容器。删除容器会丢失其可写层，数据库不能只保存在那里；`EXPOSE` 仅声明端口信息，不会自动对宿主机开放端口。

<a id="py10-image"></a>

## 2. Dockerfile、构建上下文与缓存

前置条件：按第四章组织包；将应用实现为 `task_records.api:app`；从已审核的依赖解析结果导出带固定版本及哈希的完整生产依赖文件 `requirements.lock`。该文件名只是本模板的约定，不能把任意工具的锁文件直接交给 pip。

```dockerfile
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

COPY requirements.lock ./
RUN python -m pip install --no-cache-dir --require-hashes -r requirements.lock

COPY pyproject.toml ./
COPY src ./src
RUN python -m pip install --no-cache-dir --no-deps . \
    && groupadd --gid 10001 app \
    && useradd --uid 10001 --gid app --no-create-home app \
    && mkdir -p /data \
    && chown app:app /data

USER 10001:10001
EXPOSE 8000

CMD ["python", "-m", "uvicorn", "task_records.api:app", "--host", "0.0.0.0", "--port", "8000"]
```

- 先复制依赖文件并安装，再复制源码：仅源码变化时更容易复用依赖层。
- `--no-deps` 假设运行依赖已通过完整锁定清单安装，不代表可以省略依赖声明。
- `pip install .` 默认可能在构建隔离环境中下载构建依赖；严格可复现流程还需锁定构建工具或安装 CI 已构建的 Wheel。
- 基础镜像标签会变化；正式固定环境时记录并使用实际核验的镜像 Digest，不编造 Digest。
- Exec 形式的 `CMD` 有利于信号直接传到应用进程。

`.dockerignore` 示例：

```text
.git
.venv
__pycache__
.pytest_cache
.mypy_cache
.ruff_cache
.env
.env.*
*.db
*.sqlite
*.sqlite3
data
secrets
dist
build
```

复制进镜像后再删除秘密，不能保证历史镜像层中没有秘密；应让秘密从一开始就不进入构建上下文或使用专门的构建 Secret 机制。

<a id="py10-runtime"></a>

## 3. 运行时配置、权限与容器边界

在独立练习项目、确认 Docker 可用后执行：

```bash
docker build -t task-records:local .
docker volume create task-records-data
docker run --rm --name task-records-local \
  --publish 127.0.0.1:8000:8000 \
  --mount source=task-records-data,target=/data \
  --env TASK_DB_PATH=/data/tasks.db \
  --cap-drop ALL \
  --security-opt no-new-privileges:true \
  --memory 512m --cpus 1 \
  task-records:local
```

应用需实际读取 `TASK_DB_PATH`，而不是只在命令行“设置了但从未使用”。镜像中的 `/data` 预设为应用用户可写；若复用其他来源 Volume 或主机目录，必须核对实际 UID/GID 与权限。

凭据通过受控 Secret 文件、编排平台 Secret 或运行时环境注入，避免作为命令行字面值留下历史记录；环境和容器元信息对有权限的运维人员仍可能可见。

容器共享宿主机内核，不等于绝对安全沙箱。不随意使用 `--privileged`、挂载 Docker Socket、挂载宿主机根目录或给予超出需求的网络权限。

<a id="py10-compose"></a>

## 4. Docker Compose 与依赖就绪

单应用加 SQLite Volume 的最小模板：

```yaml
services:
  app:
    build: .
    ports:
      - "127.0.0.1:8000:8000"
    environment:
      TASK_DB_PATH: /data/tasks.db
    volumes:
      - task-data:/data
    init: true
    cap_drop:
      - ALL
    security_opt:
      - no-new-privileges:true
    mem_limit: 512m
    cpus: 1.0
    stop_grace_period: 20s

volumes:
  task-data:
```

```bash
docker compose config
docker compose up --build
docker compose ps
docker compose logs app
```

SQLite 不需要额外数据库容器。若后续改用 PostgreSQL，Compose 服务名可作为内部主机名；`depends_on` 的普通启动顺序不表示数据库已接受连接，需要健康检查、适当依赖条件及应用自己的就绪处理。

`docker compose down` 通常保留命名 Volume，`down -v` 会删除 Volume 数据。涉及持久化数据时先确认备份与用途，不把删除 Volume 当作常规“修复”。

<a id="py10-ci"></a>

## 5. 持续集成与构建验证

最小流水线：

```text
检出指定提交
-> 准备固定 Python 版本
-> 按锁文件安装依赖
-> 格式检查和 Lint
-> 类型检查
-> 单元测试与集成测试
-> 构建 Wheel
-> 干净环境安装 Wheel 并运行入口
-> 构建镜像与容器冒烟测试
```

以第四章选择的 uv 工具链为例：

```bash
uv sync --locked --extra dev
uv run --locked --extra dev ruff check src tests
uv run --locked --extra dev ruff format --check src tests
uv run --locked --extra dev mypy src
uv run --locked --extra dev pytest
uv build
```

开发检查和生产镜像可以使用不同输出格式，但必须来自同一依赖解析与审核流程；若同时有 `uv.lock` 和导出的 `requirements.lock`，在 CI 验证导出一致，不能人工独立维护两份版本答案。

| 检查 | 能证明 | 不能证明 |
|---|---|---|
| Lint/类型检查 | 部分静态问题未出现 | 所有逻辑正确 |
| 单元测试 | 已覆盖输入的局部行为 | 网络和部署可用 |
| Wheel 构建 | 构建过程成功 | 所有运行文件都包含完整 |
| 镜像构建 | 镜像可生成 | 服务启动、权限和数据库路径正确 |
| 健康检查 | 特定检查条件满足 | 完整业务流程一定正确 |

CI 凭据采用最小权限，不向不可信 PR 作业暴露生产 Secret。不在测试中访问付费服务，不用 `|| true` 吞掉失败后继续报告绿色结果。

<a id="py10-operations"></a>

## 6. 优雅关闭、健康检查与回滚

### 6.1 优雅关闭

```text
收到终止信号 -> 停止接收新任务 -> 等待或取消在途任务
            -> 清理连接和文件 -> 刷出必要日志 -> 退出
```

编排器的退出宽限期应大于应用允许的收尾时间，但要有上界。已提交的外部副作用不会因进程退出自动回滚；未完成任务需要明确重试与幂等策略。

### 6.2 健康检查

- **存活检查**：进程是否还能响应，不宜把短暂依赖波动直接变成无限重启。
- **就绪检查**：是否能够处理新请求，例如数据库可访问、初始化已完成。
- **业务冒烟检查**：真实完成创建、查询和重启后查询，和前两者分开验证。

提供检查端点并不会自动让 Docker 或编排器执行它，需显式配置检查命令或探针。

### 6.3 回滚与版本记录

至少记录：Git 提交、Python 版本、依赖锁、构建工具、镜像 Digest、配置版本和数据库迁移版本。镜像回滚不等于数据库回滚；破坏性迁移前必须设计备份与兼容策略。

日志写到标准输出/错误，由运行平台收集；数据库备份需要一致性方法。SQLite 活跃写入或 WAL 模式下不要简单复制主数据库文件就宣称备份完整，可使用其备份 API 并测试恢复。

<a id="py10-project"></a>

## 7. 综合项目的模块与接口

### 7.1 功能边界

实现一个**可测试、可部署的任务记录服务**，不扩展到模型推理、复杂 Agent 编排或分布式任务平台。

```text
JSONL -> CLI 解析与校验 -> 业务服务 -> SQLite
HTTP  -> 认证与请求模型 -> 业务服务 -> SQLite -> 响应模型
异步批量客户端 -> 有界队列 -> 超时/有限重试 -> 任务 API
```

| 模块 | 应交付的能力 | 对应章节 |
|---|---|---|
| 数据模型 | 任务字段、状态、输入校验 | [函数与类](二、函数、类与%20Python%20常用抽象.md#py2-dataclass) |
| 项目与 CLI | 可安装包、配置覆盖、命令入口 | [项目工程](四、项目结构、依赖管理、类型与配置.md#py4-layout) |
| 存储 | 事务、唯一约束、查询、导入导出 | [文件与 SQL](五、文件处理、数据格式与%20SQL.md#py5-practice) |
| 批量客户端 | 有界队列、取消、超时 | [并发](六、多线程、多进程与%20asyncio.md#py6-backpressure) |
| API | 创建、查询、分页、资源归属和幂等 | [HTTP 与 API](七、HTTP、API%20开发与外部服务调用.md#py7-practice) |
| 质量 | 单元/集成测试、日志、故障模拟 | [测试与排错](八、测试、调试、日志与性能分析.md#py8-practice) |

### 7.2 数据与事务约定

```text
tasks：id、owner_id、title、status、created_at
idempotency：owner_id、operation、key、request_fingerprint、saved_response
```

- 时间使用有时区的 UTC 或明确格式的 UTC 字符串，避免无时区时间混用。
- 状态限制为明确集合，标题长度有上界，记录归属来自认证上下文。
- 幂等键唯一性至少限定到用户与操作；同键不同请求必须拒绝。
- 同一事务内保存任务与幂等结果，不先提交任务再尝试记录幂等信息。
- 列表使用稳定且含唯一键的排序，分页参数设置合理上限。
- CLI 导入先明确“整批回滚”还是“逐条结果”，不能混淆两种成功语义。

### 7.3 故障模拟

只使用本地可控服务或进程内测试传输，按固定次序产生：成功、`429`、`503`、无效 JSON、延迟响应、提交后响应丢失。断言实际重试次数、数据库行数和最终状态，不只看日志是否出现“retry”。

<a id="py10-acceptance"></a>

## 8. 完整验收矩阵

| 路径 | 操作 | 通过条件 |
|---|---|---|
| 干净安装 | 新环境安装 Wheel，仓库外运行 CLI | 无个人路径或隐式依赖 |
| 导入 | JSONL 导入合法任务 | 类型和字段符合约定，数据落库 |
| 事务失败 | 第二条记录损坏或重复 | 按全批策略时无半批提交 |
| API 正常 | 创建、查询、分页 | 响应与数据库一致 |
| 非法输入 | 空标题、越界优先级、额外字段 | 明确拒绝，无数据库副作用 |
| 权限 | 用户 A 访问 B 的任务 | 查询、列表、修改均拒绝泄露 |
| 幂等 | 同键并发、超时后重试 | 一次写入，同响应或明确冲突 |
| 并发取消 | 处理中取消整批 | Task 与连接收尾，无静默失败 |
| 容器权限 | 非 root 启动并写数据库 | Volume 权限正确 |
| 数据持久化 | 保留 Volume，重建容器后查询 | 原任务仍可查询 |
| 健康与业务 | 探针和完整业务流程分别执行 | 不互相冒充验证证据 |
| 质量门禁 | 格式、Lint、类型、测试、构建 | 全部通过，失败不能被忽略 |

记录每项检查的命令、环境、结果和未覆盖内容。**文档中有命令不等于命令已执行；未运行的 Docker、CI 或接口验收必须标为未验证。**

<a id="py10-questions"></a>

## 9. 必须能够独立回答的问题

| 问题 | 核心答案 |
|---|---|
| 为什么可变默认参数会共享状态？ | 默认表达式只在函数定义时求值，多次调用复用同一对象。 |
| 线程什么时候不能加速？ | 默认 GIL 构建下的纯 Python CPU 计算不能靠多线程获得字节码多核并行，且还有调度和锁开销。 |
| 类型提示为什么不是输入校验？ | 注解主要供工具检查，运行时不会自动解析和拒绝错误值。 |
| 超时后为什么不能直接重试写入？ | 服务端可能已经提交，只是响应未到达，需幂等或状态核对。 |
| 测试通过为什么不等于服务一定正确？ | 测试覆盖有限输入与环境，部署、权限、依赖和未知边界可能未覆盖。 |
| 健康检查通过为什么不等于数据不会丢？ | 探针只检查所定义条件，持久化路径、备份和恢复需要独立验证。 |
| 容器为什么不是绝对沙箱？ | 仍共享内核，挂载、权限、网络和运行时漏洞都影响隔离。 |

[返回学习清单](学习清单.md#python-list-delivery)
