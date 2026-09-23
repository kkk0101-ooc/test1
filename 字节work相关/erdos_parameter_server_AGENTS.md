# Repository Guidelines

本文件用于约束 `parameter_server`（monorepo `lagrange/erdos` 的子目录 `erdos/parameter_server`）的协作流程与 C++ 工程规范，适用于功能开发、缺陷修复与重构。Parameter Server（PS）是字节内部模型的分布式存储服务：一个 PS 服务由多个 shard 组成，每个 shard 是一个 `parameter_server` 进程，内部维护 FID(Key) → Parameter(Value) 的映射。`erdos` monorepo 顶层还包含 `inference`（推理）、`trainer`（训练）等组件，本文仅聚焦 `parameter_server`。

## Branch Model（重要）

PS 各子组件长期迭代后分散在不同分支，改动前务必确认目标分支：

- **`master`**：默认主线。`ps_client`、`magnus`、`meepo`、`repair`、`parrot`、`cannon`、`tiny`、`training_client` 等子组件均在此分支维护。
- **`training_ps/master`**：PS server（`service/`）的 **training 训练场景** active 分支。
- **`online_ps/master`**：PS server（`service/`）的 **inference 推理场景** active 分支。

即 `parameter_server/service`（ps server）按场景分叉到 `training_ps/master` 与 `online_ps/master` 两条分支，其余子组件在 `master`。功能/修复应基于对应场景分支拉独立分支（建议 `feat/short-description`、`fix/bug-report`），经 MR 合入其目标分支。

## Project Structure & Module Organization

代码以 C++ 为主（约 500 个 `.cpp/.h`），辅以少量 Python 与 Shell 脚本。

**PS 引擎核心**
- **`core/`**：引擎核心抽象——`hash`（哈希表，含 `double_hash`）、`storage`（内存/SSD 存储）、`optimizer`、`parameter`、`coordinator`、`filter`（特征过滤）。
- **`ps_impl/`**：核心操作实现，`ParameterServer` 主类（`ps_impl/parameter_server.h`）及 `Push`/`Fetch`/`Load`/`Dump`/`Evict` 逻辑。
- **`service/`**：PS server 入口。主程序 `service/main.cpp`，请求处理 `service/parameter_server_handler_impl.cpp`，服务创建 `service/create_server.cpp`（对应 `training_ps/master`、`online_ps/master`）。
- **`common/`**：通用组件——状态码 `common/status.h`（复用 `lagrange::common::Status/Result/ErrorCode`）、gflags `common/gflags_def.cpp`、线程池、并发容器、dump/fetch/push wrapper。
- **`routing/`**：路由与 shard 定位（`routing.h`、`model_update_config.h`）。

**同步链路 / 数据管道组件（sync pipeline）**
- **`magnus/`**：PS 数据同步框架。核心基类 `magnus/sync_framework.h`（`SyncFramework`，`coordinator + pipeline + steps` 模型），`framework/steps/` 下有 `dispatch`/`fetch`/`push`/`push_mq` 等步骤。该目录同时承载多个衍生二进制：
  - `Magnus`（`magnus.h`/`magnus_main.cpp`）：主同步框架，产出 `magnus_archon_bin`。
  - **`meepo`**（`meepo.h`/`meepo_main.cpp`）：基于 Kafka（`librdkafka`）的同步工具，产出 `meepo_archon_bin`（BUILD 目标 `magnus:meepo_archon_bin`）。
  - **`repair`**（`repair.h`/`repair_main.cpp`）：数据修复工具，产出 `repair_archon_bin`（BUILD 目标 `magnus:repair_archon_bin`）。
- **`parrot/`**：PS 数据同步（training PS → online PS 集群同步），`psparrot.h`、`coordinator.cpp`、`bridge.cpp`，产出 `parrot_archon_bin`；含独立 `parrot/CHANGELOG`（SemVer）。
- **`cannon/`**：基于 `magnus` client_center + `routing` 的数据分发/落盘组件（`cannon.h`、`fid_filter.h`），产出 `cannon_archon_bin`。
- **`tiny/`**：PS 周边工具，产出 `tiny_bin`（BUILD 目标 `tiny:tiny_bin`）。

**客户端与工具**
- `ps_client/`（标准客户端）、`training_client/`（训练客户端，`ps_client.cpp`/`ps_router.cpp`）、`client/`（`archon_client` 等高性能客户端）。
- 说明：`gateway/` 已废弃；PS smart client `bifrost` / `bifrost_lightning` 在 erdos 之外的独立仓库（`data/bifrost`、`data/bifrost_lightning`）。
- `tools/`：调试工具（`traffic_dumper`、`dump_parser`、`stress_test`）；`docs/`：中英设计文档（`hash_en.md`、`storage_en.md`、`parameter_en.md`）；`tests/`：`unit_test/`、`functional_test/`、`diff_test/`。

## IDL & External Dependencies

IDL 以 Blade 依赖形式声明在 BUILD 中，格式 `仓库:分支@//target路径`。涉及两个**外部** IDL 仓库（非 erdos 内的 `erdos/idl`，后者是 Python/TF proto）：

- **Thrift IDL —— `idl/parameter_server`**：PS 的 RPC 协议（`parameter_server_thrift` / `parameter_server_archon`）。
- **Protobuf IDL —— `idl/matrix`**：模型/参数结构（`matrix_proto`、`matrix_tlearner_proto`、`model_feature_proto` 等）。

其他关键第三方依赖（见 `BUILD.share`）：`lagrange/common`（Status/线程池/工具）、`matrix/compression`、`cpp3rdlib/fbthrift`（archon）、`cpp3rdlib/thrift`、`boost`、`folly::IOBuf`、`librdkafka`（meepo）、`trace-client-cpp`、`cpputil/tcc`、glog。

## Build, Test, and Development Commands

使用 **Blade** 构建系统，产物输出到仓库根 `output/`。x86 工具链 `x86_64-clang1101`，ARM 为 `aarch64-aarch64-clang-1101`。

```bash
# 构建 PS server（自动识别 ARCH）→ output/bin/parameter_server[_archon]
export ARCH=x86_64
bash parameter_server/scripts/build.sh

# 各同步链路组件（在各自目录下）
bash parameter_server/magnus/build.sh          # magnus_archon_bin
bash parameter_server/magnus/build_meepo.sh    # meepo_archon_bin
bash parameter_server/magnus/build_reapir.sh   # repair_archon_bin
bash parameter_server/parrot/build.sh          # parrot_archon_bin
bash parameter_server/cannon/build_gcc8.sh     # cannon_archon_bin
bash parameter_server/tiny/build.sh            # tiny_bin

# 本地启动一个训练 PS（监听 11001）
cd output && bin/parameter_server_archon -port=11001 -zk_path=/parameter_server/test_ps -online_mode=false -shard_index=0
```

常用 gflags：`-zk_path`（须以 `/parameter_server/` 开头）、`-shard_index`、`-enable_shm`、`-online_mode`、`-use_ssd`/`-ssd_prefix`、`-port`/`-control_port`/`-async_port`、`-work_thread_num`，详见 `README.md`。

## Testing Guidelines

- **框架**：Google Test（gtest）。用例集中在 `tests/unit_test/`（40+ 用例，如 `crowd_hash_test.cc`、`storage_*_test.cpp`），Blade 目标在 `tests/unit_test/BUILD`（`cc_test`/`cc_binary`）。
- **运行**：
  ```bash
  bash parameter_server/scripts/build_unit_test.sh   # 构建 parameter_server_refactor_test（debug+BPT）
  # ASAN 版本，检查内存泄漏/越界
  blade build :parameter_server_asan_test --update-deps --bundle=debug --toolchain=x86_64-gcc830
  ./parameter_server_asan_test
  ```
- 测试文件以 `*_test.cpp`/`*_test.cc` 结尾；涉及存储、哈希、优化器、并发、同步链路的改动须补充/更新对应用例，并尽量跑通 ASAN。

## Coding Style & Naming Conventions

- **C++**：基于 Google Style（monorepo 根目录 `.clang-format`），缩进 **2 空格**、禁止 Tab、行宽 **80**。可使用 monorepo 根目录的 `clang-format.sh` 自动格式化，并使用 `cpplint-check.sh`（`CPPLINT.cfg`，`linelength=80`）检查。
- **强制 format 校验**：每次代码开发完成后，只要改动涉及
  `.c/.cpp/.cc/.cu/.cuh/.h` 文件，必须在 `parameter_server` 目录执行以下
  CI 同款检查。`$library_path` 和 `$clang_format` 须指向当前工具链对应的
  library 目录和 `clang-format` 可执行文件：
  ```bash
  find . | grep "\.\(c\|cpp\|cc\|cu\|cuh\|h\)$" > files
  cat files | LD_LIBRARY_PATH=$library_path xargs $clang_format \
    --style=file --dry-run --Werror
  rm files
  ```
  检查失败时，先用同一版本的 `clang-format` 修复相关文件，再重复执行
  上述检查，直至退出码为 0。若本次未修改上述 C/C++ 文件，应在最终验证
  结论中明确标记 format 检查为不适用，而不是省略。
- **命名**：类/方法 `PascalCase`（`ParameterServer`、`SyncFramework`、`FetchModels`），文件名 `snake_case`（`parameter_server_handler_impl.cpp`），头文件用 `#pragma once`。
- **Python/Shell**：Python 用 `flake8`（`.flake8`）+ `yapf`/`black`（`.style.yapf`、`black-format.sh`）。只要改动涉及 Python 文件，必须在 monorepo 根目录执行 CI 同款检查：
  ```bash
  pip install black==22.3.0
  black . --check
  ```
  检查失败时，执行 `./black-format.sh` 自动格式化，再重复运行 `black . --check`，直至退出码为 0。
- **注释/日志语言**：新增/修改的注释与日志一律**英文**；禁止在日志/错误信息打印密钥、token、隐私数据，必要时脱敏。

## Commit & Merge Request Guidelines

- 所有变更通过 MR 合入对应目标分支（`master` / `training_ps/master` / `online_ps/master`）；MR 描述说明变更目的、关键实现、兼容性/风险与验证方式；零散提交提 MR 前可 squash。
- 对外可见的特性/修复在 `CHANGELOG.md` 追加条目，格式 `- <描述>. [MR<编号>](<链接>)`，归入 `### Feature` / `### Bug Fix`；`parrot` 另有独立 `parrot/CHANGELOG`（SemVer）。
- **修改 IDL 依赖时**：优先在 `BUILD.share` 统一管理，避免在子组件 BUILD 中随意 override；如需 override 须在 MR 说明动机与协议兼容性影响（尤其 Thrift IDL client/server 分支一致性）。
- `.githook/pre-commit` 会拒绝大于 5MB 的文件（`clang-format.sh` 会自动安装该 hook）。

## Engineering Conventions & Self-Review

- **错误处理**：跨层统一用 `lagrange::common::Status`/`Result`/`ErrorCode`（`common/status.h`）；不吞错，错误须携带可定位信息（动作/阶段、关键标识如 `model_name`/`shard_index`/`fid`、根因）；区分“可预期失败”与“系统异常”。
- **并发与资源**：启动的线程/协程类资源必须可退出，避免泄露；共享状态加锁或用原子操作；map 并发读写显式保护；I/O/RPC/存储访问需有超时与取消。
- **代码复用**：优先复用 `common/`、`routing/`、`magnus/framework/` 等既有能力；避免复制粘贴分叉维护；修改公共逻辑须检查所有调用方并补充测试。
- **自检清单**：参数校验齐全、边界明确、不以异常/`abort` 作正常控制流；关键与错误路径有必要日志；命名清晰、函数不过长、避免深层嵌套；与既有分层（`core`/`ps_impl`/`service`/`common`/同步链路）及依赖方向一致；变更完成后必须执行适用的 format 校验，并用中文给出改动摘要与验证结论（format、构建、单测、必要时 ASAN）；未执行或不适用的项目须说明原因。
