# 九、Linux、Shell 与 Git 协作

[返回学习清单](学习清单.md#python-list-linux-git)

目标：能定位文件、进程与端口问题，安全调用外部命令，并完成可审查、可回退的 Git 协作流程。修改类 Git 命令仅在独立练习仓库操作，不直接套用到有未保存工作的目录。

## 小主题导航

- [1. 文件、权限、环境与进程](#py9-linux)
- [2. 查看、搜索、日志与端口定位](#py9-commands)
- [3. 管道、重定向、引号与退出码](#py9-shell)
- [4. 安全使用 subprocess](#py9-subprocess)
- [5. Git 工作区、暂存区与提交图](#py9-git-model)
- [6. 分支、合并、冲突与 Review](#py9-workflow)
- [7. ignore、撤销、Rebase 与排错](#py9-recovery)
- [8. 实践与验收](#py9-practice)

---

<a id="py9-linux"></a>

## 1. 文件、权限、环境与进程

| 概念 | 关键点 |
|---|---|
| 当前目录 | 相对路径的解析起点，使用 `pwd` 查看 |
| 权限 | owner/group/others 的读、写、执行权限 |
| 目录执行权限 | 能否穿过目录访问其内容，不等于执行文件 |
| 环境变量 | 子进程继承的键值配置，不会自动反向修改父进程 |
| PID/PPID | 进程及父进程标识，PID 可能被系统复用 |
| 标准流 | stdin 为 0，stdout 为 1，stderr 为 2 |
| 端口 | 网络端点的一部分，还需地址、协议与命名空间 |
| 信号 | 请求进程中断、终止或执行其他动作 |

文件删除主要受父目录权限及其他文件系统规则影响，不是只看文件本身是否可写。不要用 `chmod 777` 作为权限错误的通用解决方案。

`SIGTERM` 通常允许程序清理后退出，`SIGKILL` 不能被捕获处理。终止进程前确认 PID、所属用户与完整命令，不凭端口号就终止陌生服务。

<a id="py9-commands"></a>

## 2. 查看、搜索、日志与端口定位

以下是供学习使用的常见命令；工具是否安装、权限是否足够需要现场确认。

```bash
pwd
ls -lah
less application.log
tail -n 100 application.log
rg -n 'ERROR|Traceback' application.log
df -h
du -sh ./data
ps -ef
ss -ltnp
```

| 现象 | 优先检查 |
|---|---|
| 找不到文件 | 当前目录、绝对路径、大小写、挂载是否存在 |
| Permission denied | 路径各级目录权限、文件权限、用户身份 |
| Address already in use | 实际监听进程、绑定地址和端口 |
| 服务可启动但无法连接 | 绑定到 `127.0.0.1` 还是所有接口、端口映射、防火墙 |
| 磁盘写入失败 | 容量、inode、配额、只读挂载 |

`df` 查看文件系统级容量，`du` 统计目录可见内容，二者不一定一致。日志清理前先确认应用是否仍持有文件句柄，避免盲目删除仍在使用的数据。

<a id="py9-shell"></a>

## 3. 管道、重定向、引号与退出码

```text
command > out.log       标准输出覆盖写入文件
command >> out.log      标准输出追加到文件
command 2> error.log     标准错误写入文件
command > all.log 2>&1   标准输出和标准错误进入同一文件
producer | consumer     将前者标准输出作为后者标准输入
```

重定向顺序有意义；`2>&1 >out.log` 不等价于 `>out.log 2>&1`。覆盖重定向会截断已有文件，应先确认目标。

```bash
name='a file.txt'
python -c 'import sys; print(sys.argv[1])' "$name"
```

- 单引号保留字面值，双引号通常允许变量展开但避免空格拆分。
- 不带引号的变量展开可能引入分词和通配符扩展。
- `&&` 在前一个命令成功后才执行；`;` 不要求前一个成功。
- 退出码 `0` 表示成功，非零表示失败或工具特定状态。
- Bash 脚本中的 `set -o pipefail` 可让管道中上游失败反映到整体退出码；不能因此认为所有错误都自动得到处理。

来自用户的数据不要拼进 Shell 命令字符串，即使数据“看起来只是文件名”。

<a id="py9-subprocess"></a>

## 4. 安全使用 `subprocess`

```python
import subprocess
import sys

result = subprocess.run(
    [sys.executable, "-c", "import sys; print(sys.argv[1])", "a file; literal.txt"],
    check=True,
    capture_output=True,
    text=True,
    timeout=2.0,
)
assert result.stdout.strip() == "a file; literal.txt"
```

参数列表保留参数边界，默认 `shell=False`，分号只是数据。`check=True` 在非零退出时抛出 `CalledProcessError`，`timeout` 到期会抛出 `TimeoutExpired`。

失败路径测试：

```python
import subprocess
import sys

try:
    subprocess.run([sys.executable, "-c", "raise SystemExit(3)"], check=True)
except subprocess.CalledProcessError as exc:
    assert exc.returncode == 3
else:
    raise AssertionError("预期命令失败")

try:
    subprocess.run(
        [sys.executable, "-c", "import time; time.sleep(2)"],
        check=True,
        timeout=0.05,
    )
except subprocess.TimeoutExpired:
    pass
else:
    raise AssertionError("预期命令超时")
```

参数列表防止 Shell 注入，但不自动阻止被调用程序的**选项注入**；用户文件名以 `-` 开头时，对支持的工具使用 `--` 分隔选项与路径，或采用明确的路径解析与允许列表。

`capture_output=True` 会把输出保存在内存，大量输出应重定向到受控文件或流式消费。超时结束直接子进程不保证它创建的全部后代进程都退出，服务级管理需考虑进程组与生命周期。

<a id="py9-git-model"></a>

## 5. Git 工作区、暂存区与提交图

```text
工作区 --git add--> 暂存区 --git commit--> 本地提交
                                      --git push--> 远程仓库
远程仓库 --git fetch--> 本地远程跟踪引用
```

```text
A -- B -- C       main
      \
       D -- E     feature/tasks
```

- 提交保存一个文件树快照及父提交等元信息，不只是“修改行”。
- 分支是指向提交的可移动引用，`HEAD` 通常指向当前分支。
- `origin/main` 是本地记录的远程跟踪引用，不是实时网络查询。
- `fetch` 更新远程跟踪信息，不自动合并到当前工作区。

```bash
git status --short
git diff
git diff --cached
git log --oneline --graph --decorate -n 20
git branch -vv
```

`git diff` 主要看未暂存改动，`git diff --cached` 看即将提交的暂存内容；只检查其中之一可能漏掉错误。

<a id="py9-workflow"></a>

## 6. 分支、合并、冲突与 Review

在独立练习仓库中：

```bash
git switch -c feature/tasks
git status --short
git diff
git add src/task_records/service.py tests/test_service.py
git diff --cached
git commit -m "fix: preserve task ownership on lookup"
git fetch origin
```

暂存明确文件而不是无脑 `git add .`；提交前检查密钥、环境文件和大产物。远程发布会影响协作者，应在确认发布范围和权限后执行 `git push -u origin feature/tasks`。

### 合并与冲突

```text
确认工作区状态 -> 获取目标分支变化 -> 合并
-> 查看冲突双方意图 -> 编辑最终内容 -> 暂存解决结果 -> 完成合并
-> 重新运行相关测试 -> Review
```

不能通过统一选择“ours/theirs”跳过语义判断。冲突标记消失只证明文本合并结束，不证明接口与业务仍然一致。

`git pull` 是获取加集成，集成方式取决于参数和配置；团队要求只接受快进时可显式使用 `git pull --ff-only`，分叉时先理解差异再决定 Merge 或 Rebase。

PR Review 至少检查：改动目的、输入边界、失败路径、测试证据、依赖/配置变化和回滚影响。不要只看“CI 是绿色”。

<a id="py9-recovery"></a>

## 7. `.gitignore`、撤销、Rebase 与排错

练习项目的 `.gitignore` 可包含：

```gitignore
.venv/
__pycache__/
.pytest_cache/
.mypy_cache/
.ruff_cache/
.env
.env.*
!.env.example
dist/
build/
*.egg-info/
```

`.gitignore` 只影响未跟踪文件，不会自动移除已跟踪内容，也不能清除历史中的秘密。密钥误提交时首先撤销/轮换凭据，再协调历史清理，而不是只删除当前文件。

| 工具 | 主要效果 | 注意事项 |
|---|---|---|
| `revert` | 新增提交，反向应用已有提交 | 适合共享历史上的可审查撤销 |
| `restore` | 恢复工作区或暂存区内容 | 可能丢弃尚未提交的修改 |
| `reset` | 移动引用，并按模式更新暂存区/工作区 | `--hard` 可能丢失修改，不能随意用 |
| `stash` | 临时保存修改 | 默认不包括所有未跟踪/忽略文件，不是永久备份 |
| `rebase` | 在新基点重放提交 | 会改变提交 ID，勿随意重写已发布共享历史 |
| `reflog` | 查询本地引用曾经指向哪里 | 本地且有保留期限，不是远程备份 |

排查引入 Bug 的提交可使用 `git bisect`，每一步运行稳定的判定测试；遇到无法构建的提交要区分“不可判定”和“确实有 Bug”。结束后使用 `git bisect reset` 返回原位置，这与破坏性的 `git reset --hard` 不是同一个操作。

<a id="py9-practice"></a>

## 8. 实践与验收

- [ ] 在练习仓库完成建分支、暂存指定文件、提交、合并冲突和测试。
- [ ] 能解释工作区修改、已暂存修改与已提交内容的差别。
- [ ] 在不终止陌生进程的前提下定位服务 PID、监听端口与日志。
- [ ] 用 `subprocess.run` 验证含空格/分号的参数、非零退出和超时。
- [ ] 执行任何恢复命令前，能说明它改变哪个区域、是否丢数据、是否影响共享历史。

[返回学习清单](学习清单.md#python-list-linux-git)
