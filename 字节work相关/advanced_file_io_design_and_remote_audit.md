# next_rec_lib 高级文件 IO 设计与远程实现审计

> 审计日期：2026-09-23（Asia/Shanghai）  
> 目标仓库：`git@code.byted.org:data-arch/next_rec_lib.git`  
> 目标目录：`store/embedding/storage/ssd`  
> 参考仓库：`git@code.byted.org:lagrange/erdos.git`  
> 任务范围：为独立 `SsdBackend` 引入统一文件 IO 抽象、Linux native AIO、
> `io_uring`、`O_DIRECT` 对齐 IO、批量提交，以及可选的生产者-消费者异步调度。

## 1. 结论先行

这个任务已经不是“从零实现”。远程代码库中存在三类相关实现：

1. `next_rec_lib` 的实验分支 `origin/exp/local-test-20260610` 已经为独立
   `store/embedding/storage/ssd` 实现过一套完整原型：`FileIoEngine` 抽象、
   Posix/io_uring/Linux AIO、v2 对齐文件布局、对齐 buffer pool、批量随机读和
   用户态异步 worker queue。分支最新提交为
   `23842395ce15d220257d39624bafd075f801592f`。
2. 当前 Hybrid V2/V4/V5 分支已经有生产者-消费者、`O_DIRECT`、libaio 和
   `io_uring` 实现。其中 Hybrid V5 同时支持 libaio/io_uring 读路径以及对齐
   buffered writer，是当前仓库内更适合复用的内核 IO 实现参考。
3. Erdos 当前远程也同时有 libaio 和 io_uring。会议中“公司里没有人做出
   io_uring”的描述是 2026-06-05 当时的信息，到 2026-09-23 已经过时。

但不能直接认为任务已经完成，也不应把实验分支整体合入主线：

- 实验分支相对当前 `origin/main` 已明显分叉：merge-base 是 `88f36698`，
  `origin/main...origin/exp/local-test-20260610` 的提交计数为 `95 / 14`。分支整体
  diff 涉及 92 个文件，并删除或替换了大量后来已经演进的模块。
- 实验实现使用手写 Linux syscall ABI；当前仓库已经依赖 `liburing` 和
  `libaio`，复用已验证的库接口比继续维护手写 ABI 更合适。
- v2 layout 只保证区域起点对齐，不保证每个随机 value 请求的 offset、length、
  output buffer 都对齐。典型小 value 随机读仍会回退 buffered IO。
- 实验中的“downstream buffer”主要解决对齐和生命周期，不是完整的“零散数据
  攒满一页再下发”的 staging/aggregation 层。
- 实验测试覆盖了基本读写、fallback、v2 layout 和析构 drain，但没有充分覆盖
  高并发、乱序完成、请求数超过 queue depth、错误注入、取消、partial submit、
  生命周期提前释放、真实 Direct IO 正向命中率和 crash point。

因此推荐方案是：**基于当前目标分支重新移植设计，不整体 cherry-pick 实验
分支；接口层参考实验分支，内核 IO 和队列层优先复用 Hybrid V5/V2 与 Erdos 的
成熟模式。**

## 2. 任务边界与术语

### 2.1 本地文件 IO 与远端存储不是同一层

本任务至少包含两个不同抽象，不应合并成一个大接口：

```text
TensorStore / Compactor
        |
        +-- SsdBackend / SsdFile             本地块文件语义
        |       |
        |       +-- FileIoEngine             pread/pwrite, AIO, io_uring
        |               |
        |               +-- local filesystem / NVMe SSD
        |
        +-- SnapshotBackend / Synchro        备份恢复语义
                |
                +-- RemoteFileSystem         HDFS / ByteStore
```

`FileIoEngine` 面向 fd、offset、length 和内存 buffer，解决本地随机/顺序 IO。
HDFS/ByteStore 面向路径或 object key、上传、下载、列举、提交和删除，解决远端
快照传输。两者失败语义、原子性和性能模型不同。

### 2.2 三个容易混淆的概念

- **Linux native AIO**：`io_submit` + `io_getevents`。通常应配合
  `O_DIRECT`，否则 `io_submit` 本身可能在 buffered IO 路径阻塞。
- **io_uring**：通过 SQE/CQE 批量提交和收割完成，可支持 read/write/fsync，
  也更适合后续注册 buffer、注册 fd、SQPOLL 等优化。
- **生产者-消费者队列**：用户态线程调度模型。把 Posix `pread/pwrite` 放进
  worker 线程可以释放调用线程，但它本身不等于内核异步 IO。

会议记录里的 `pwriter` 应为 POSIX `pwrite`。

## 3. 远程代码库审计快照

本次已执行 `git fetch origin --prune`，以下结论基于刷新后的 remote refs。

| 仓库 / 分支 | 最新审计点 | 与任务的关系 | 结论 |
|---|---|---|---|
| `next_rec_lib/origin/main` | `b535574a`，2026-09-02 | 独立 `SsdBackend` 主线 | 仍是 Posix `pread/pwrite/fsync` |
| `next_rec_lib/origin/exp/local-test-20260610` | `23842395`，2026-07-03 | 独立 SSD 高级 IO 原型 | 有完整原型，仅此远程分支包含整条提交链 |
| `next_rec_lib/origin/hybrid-v5` | `81305f37`，2026-09-09 | Hybrid V2/V4/V5 | 有 libaio/io_uring、Direct IO、队列 |
| `next_rec_lib/origin/hybrid-v5-iter` | `98210c4d`，2026-09-21 | Hybrid V5 新演进 | 有原生 HDFS client 和恢复优化 |
| 当前本地 `yeziqi/ssd-failed-keys-log` | `d8179797`，与远程一致 | Hybrid V5 诊断分支 | 可读参考代码，不应混入本任务改动 |
| `erdos/origin/online_ps/master` | `54bc7be4`，2026-09-21 | PS SSD 读路径 | libaio/io_uring + MPMCQueue + semaphore |
| `erdos/origin/master` | `45246bc0`，2026-09-23 | Trainer embedding V3 | libaio + 优先级队列 + callback |

### 3.1 实验分支提交链

`origin/exp/local-test-20260610` 中与任务直接相关的提交按顺序为：

| Commit | 内容 |
|---|---|
| `78736b2` | 引入 `FileIoEngine` 抽象 |
| `2aba453` | `SsdFile` batch IO 接入 submit/wait |
| `08023a7` | append 只 submit，commit 再 wait |
| `4101fa1` | lookup 按文件批量随机读 |
| `0acf0f4` | 增加 IO engine 工厂和配置 |
| `e56b211` | 增加 aligned write buffer |
| `9caf92f` | 实现 io_uring engine |
| `91e9047` | 实现 Linux AIO engine |
| `0ee601d` | 增加 SSD v2 对齐 layout |
| `2384239` | 增加 AsyncIoQueue + IoWorker |

这十个提交都只被 `origin/exp/local-test-20260610` 包含，未进入
`origin/main`。

### 3.2 HDFS 与 ByteStore 现状

- `origin/main` 已有 `synchro/hdfs/HdfsSynchro`，通过 `hadoop fs` CLI 做
  snapshot backup/restore；初始提交是 `53791ec`。
- `origin/hybrid-v5-iter` 在 `2b58bec`（2026-09-17）将 Hybrid V5 backup
  切换到 `NativeHdfsClient`，其接口实现位于
  `storage/hybrid_v5/remote/native_hdfs_client.{h,cc}`。
- 在 `next_rec_lib` 所有远程 refs 的 `store/embedding` 范围内搜索
  `bytestore`、`byte_store`、`ByteStore`，未发现 ByteStore 实现。

所以 HDFS 已有两套参考，ByteStore 仍是待实现项。

## 4. 当前独立 SsdBackend 的真实 IO 路径

### 4.1 文件布局

当前主线文件布局是：

```text
offset 0
  | FileMeta: 24 bytes
  | IndexArea: max_kv_count * sizeof(Index), sizeof(Index) = 16
  | DataArea : max_kv_count * value_size
```

代码位置：

- `next_rec_lib/store/embedding/storage/ssd/ssd_file.h:13-36`：24 字节
  `FileMeta`。
- `next_rec_lib/store/embedding/storage/ssd/ssd_file.cc:105-108`：
  `data_offset = 24 + max_kv_count * 16`。
- `next_rec_lib/store/embedding/storage/ssd/ssd_file.cc:122`：普通
  `O_RDWR` 打开，不带 `O_DIRECT`。

这意味着当前格式不能直接全量切到 `O_DIRECT`：header 后的 IndexArea 从 24
开始，天然不满足 4 KiB 对齐；DataArea 是否对齐取决于
`24 + 16 * max_kv_count`。

### 4.2 写路径与崩溃语义

当前写入分两步：

1. `SsdWriter::batch_put` 调用 `SsdFile::batch_append`。先写 value，再写 index，
   但不推进 `kv_count`。见 `ssd_writer.cc:20-59` 和
   `ssd_file.cc:181-215`。
2. `SsdBackend::add_index` 调用 `SsdFile::commit_to`；`commit_to` 先 fsync
   data/index，再写新 meta，最后再 fsync。见 `ssd_backend.cc:440-458` 和
   `ssd_file.cc:218-233`。

必须保留这个顺序：

```text
data/index write complete
        -> fsync data/index
        -> update kv_count + crc
        -> write meta
        -> fsync meta
        -> update in-memory agg_index
```

`kv_count` 是提交边界。未推进 `kv_count` 的尾部字节即使已经写入，重启后也
不可见。这是替换 IO 后端时不能破坏的核心正确性约束。

### 4.3 读路径

当前有三类读：

- `read_index_area`：reload/remove index 时连续读取 index 区。
- `batch_read`：pushdown 时连续读取 index + value 两个区间。
- `read_value_at`：lookup 命中后按 slot 做单 value 随机读。

`SsdBackend::batch_get` 已在锁内只复制 `shared_ptr<SsdFile>` 和 slot，锁外做
磁盘 IO，这个文件生命周期策略应保留。当前缺口是命中项仍逐个调用
`read_value_at`，需要先按 file 分组，再按页/连续 slot 合并。

## 5. 可复用参考实现

### 5.1 Erdos Parameter Server

调用链：

```text
ps_impl/fetch.cpp
  -> ACCESSOR_RUN_VEC_WITH_RET(... FetchSSDData ...)
  -> parameter_template.h::FetchSSDData
  -> UnifiedStorage::GetAsync
  -> SSDStorage::GetAsync
  -> IOCoordinator::AddReadReq
  -> worker dequeue batch
  -> AioReader::Read / UringAsyncReader::Read
  -> io_submit / io_uring_submit
  -> io_getevents / CQE
  -> request.ready = true
```

关键代码：

- `erdos/parameter_server/ps_impl/fetch.cpp:85-103`：生成 SSD 请求。
- `fetch.cpp:116-150`：等待 `ready` 并继续 Get。
- `core/storage/ssd_storage.cpp:65-104`：构造 `ReadRequest` 并入队。
- `core/storage/io_coordinator.h:33-53`：MPMC queue + semaphore 通知。
- `io_coordinator.cpp:38-61`：消费者批量 dequeue、submit、reap。
- `core/storage/async_io.h:153-218`：libaio reader。
- `async_io.h:220-280`：io_uring reader，使用 registered buffers。

可借鉴点：请求对象承载 buffer/offset/length/完成状态；生产者只入队；消费者
批量提交；完成后发布原子状态；对读延迟、queue wait 和 batch size 都有指标。

不建议照搬点：上层大量 busy-spin 等待 `ready`。在 next_rec_lib 的通用接口中
应优先使用 future/condition_variable；只有经过压测证明有收益时，才做“短暂自旋
后阻塞”的可配置优化。

### 5.2 Erdos Trainer Embedding V3

`erdos/origin/master` 的
`trainer/embedding/core/v3/storage/aio/aio_coordinator.{h,cc}` 提供：

- 多优先级 `folly::MPMCQueue`。
- worker 的 `cv.wait_for -> Reap -> Submit` 循环。
- `presubmit_callback` 和 completion callback。
- partial submit 的显式错误处理。

关键条件行：

- `aio_coordinator.cc:35-47`：worker loop。
- `aio_coordinator.cc:50-59`：按优先级出队。
- `aio_coordinator.cc:62-119`：prepare + `io_submit` + partial submit。
- `aio_coordinator.cc:123-145`：`io_getevents` 与 completion callback。
- `aio_coordinator.cc:148-152`：生产者入队并 notify。

这套实现适合参考 producer/consumer 和 priority，但析构只停止并 join，未明确
保证所有 queued/inflight 请求都完成；目标实现必须补齐 drain/complete-all
契约。

### 5.3 next_rec_lib Hybrid V2

`storage/hybrid_v2/async_io_coordinator.{h,cc}` 是很接近本任务的 libaio
实现：

- fd 使用 `O_DIRECT`。
- read 自动扩大到覆盖逻辑范围的 4 KiB 对齐 span，读入 bounce buffer 后只 copy
  用户需要的字节。
- write 使用调用方已对齐的 block buffer。
- `IoRequest` 通过 promise/future 通知完成。
- 优先级队列、批量 submit、partial submit、bounce buffer pool、shutdown drain
  都已存在。
- fsync 不交给 libaio，而是在 IO worker 上同步执行；注释明确指出 libaio fsync
  不可靠。

建议直接复用其“对齐 span + bounce pool + promise 生命周期”设计思想，但不要让
独立 SSD backend 依赖 Hybrid V2 的业务类型。

### 5.4 next_rec_lib Hybrid V5

`storage/hybrid_v5/ssd/async_io.{h,cc}` 同时支持：

- `SsdIoEngine::kLibaio` 与 `SsdIoEngine::kIoUring`。
- `SsdIoCoordinator` 的 MPMC queue、多个 IO worker、batch submit/reap。
- `SsdReadRequest` 的 ready/status/cancel/callback/lifetime callback。
- `O_DIRECT` 文件和 4 KiB bounce buffer。
- `SsdBufferedWriter` 的 page buffer、libaio writer 和 io_uring fixed-buffer writer。

关键位置：

- `async_io.h:31-73`：读请求生命周期与完成接口。
- `async_io.h:75-140`：coordinator、queue、worker 和 throttle。
- `async_io.cc:171-266`：libaio reader。
- `async_io.cc:268-375`：io_uring reader。
- `async_io.cc:377-525`：producer/consumer 和 completion。
- `async_io.cc:549-705`：对齐 buffered writer。
- `ssd_value_file.cc:21-30`：`O_DIRECT` 打开与 writer 创建。

这是当前仓库里最适合作为内核 IO 代码来源的实现。

### 5.5 独立 SSD 实验分支

实验分支的 `ssd_file_io.h` 已定义：

```text
FileIoMode: posix / io_uring / linux_aio
FileIoRequest: op / fd / buffer / len / offset
FileIoResult: errno / bytes
FileIoEngine: read_full / write_full / fsync_full / submit / wait
AsyncFileIoEngine: queue + worker wrapper
```

优点：

- 对 `SsdFile` 的侵入小，上层保持同步接口即可先获得 batch submit。
- append 在 `batch_append` submit，`commit_to` 才 wait，保留提交边界。
- lookup 按 file 聚合随机 read。
- v1/v2 layout 可共存，旧文件仍可打开。
- 初始化失败支持 fail-fast 或 fallback-to-posix。
- shutdown 先 stop accepting，再 drain queue，最后 join。

需要修正的生产级问题：

1. `PendingEntry` 使用 `weak_ptr<FileIoBatchState>`。通用 engine 不应依赖调用方
   一定保留 handle；kernel request 完成前必须由 engine/request state 强持有 buffer
   owner 和 completion state。
2. request 只保存裸 `void*`，生命周期靠注释约定。建议请求内显式保存
   `shared_ptr<void> buffer_owner` 或 `IoBufferLease`。
3. 手写 `io_uring_sqe`/`iocb` ABI 增加维护和兼容成本；仓库已有 `liburing` /
   `libaio` 依赖，应改为库 API。
4. Linux AIO 原型允许 buffered fd，但这可能让 `io_submit` 阻塞。生产配置应要求
   Linux AIO + `O_DIRECT`，否则明确降级为 Posix worker。
5. 多 worker 共享单 engine，engine 内全局 mutex 会限制并发。更合理的是每个
   IO worker 独占一个 ring/context，或使用单独 submission/completion poller。
6. `enable_downstream_buffer` 配置本身未决定 flush threshold；当前 buffer 是
   “一批一块”，不是跨 batch 聚合。
7. v2 layout 的 header/index/data 起点对齐了，但单 slot 随机读仍不对齐；需要
   bounce/coalesce 才能真正提高 Direct IO 命中率。
8. 未完整覆盖 SQ/CQ overflow、`len > UINT32_MAX`、fd 关闭竞态、取消后 buffer
   释放、engine 析构仍有 inflight、short IO 重试或失败策略。

## 6. 推荐目标架构

### 6.1 模块拆分

建议仍放在 SSD backend 所属边界内，避免为暂时只有一个调用方建立过宽的全局
抽象：

```text
store/embedding/storage/ssd/
  io/
    file_io_engine.h
    posix_file_io_engine.{h,cc}
    linux_aio_file_io_engine.{h,cc}
    io_uring_file_io_engine.{h,cc}
    async_io_coordinator.{h,cc}
    aligned_buffer_pool.{h,cc}
    io_request.h
  ssd_file.{h,cc}
  ssd_backend.{h,cc}
  ssd_writer.{h,cc}
```

当前 BUILD 已经收集 `storage/*/*/*.cc`，`storage/ssd/io/*.cc` 能自然纳入；实际
提交前仍应确认目标分支的 BUILD glob。

### 6.2 推荐接口

第一阶段不直接暴露 callback，先建立稳定的 batch handle：

```cpp
enum class FileIoOp { kRead, kWrite, kFsync };
enum class FileIoPriority { kForeground, kCommit, kFlush, kCompaction };

struct IoBufferLease {
  void* data = nullptr;
  size_t size = 0;
  std::shared_ptr<void> owner;
};

struct FileIoRequest {
  FileIoOp op;
  int fd;
  uint64_t offset;
  size_t length;
  IoBufferLease buffer;
  FileIoPriority priority = FileIoPriority::kForeground;
  uint64_t user_data = 0;
};

struct FileIoResult {
  Status status;
  size_t bytes = 0;
  uint64_t user_data = 0;
};

class FileIoBatch {
 public:
  virtual ~FileIoBatch() = default;
  virtual Status wait(std::vector<FileIoResult>* results) = 0;
  virtual bool ready() const = 0;
  virtual void cancel() = 0;
};

class FileIoEngine {
 public:
  virtual ~FileIoEngine() = default;
  virtual FileIoMode mode() const = 0;
  virtual std::unique_ptr<FileIoBatch> submit(
      std::span<const FileIoRequest> requests) = 0;

  Status submit_and_wait(std::span<const FileIoRequest> requests,
                         std::vector<FileIoResult>* results);
};
```

约束：

- engine/batch 必须强持有每个 request 的 buffer owner，直到 CQE/event 到达。
- `cancel()` 只改变完成交付，不允许提前释放仍在内核使用的 buffer。
- completion 允许乱序，但 result 按 `user_data` 或原下标回填。
- 所有请求必须得到且只得到一次 terminal result，包括 submit 失败、partial
  submit、shutdown 和 cancel。
- `fsync` 没有 buffer，但必须参与明确的顺序关系。

第二阶段再在 `FileIoBatch` 上增加 callback/future 适配，不需要再改 engine。

### 6.3 engine 实现选择

#### PosixFileIoEngine

- 继续处理 EINTR 和 short read/write。
- `submit_and_wait` 顺序执行，作为 correctness baseline 和 fallback。
- 若套 AsyncIoCoordinator，它只是 blocking worker backend，指标必须显示
  `actual_engine=posix`，不能标成 AIO。

#### LinuxAioFileIoEngine

- 使用 `libaio.h`，不手写 syscall ABI。
- 每个 IO worker 独占 `io_context_t`、iocb/event 数组。
- data/index read/write 要求 `O_DIRECT`；不满足时走 bounce 或 Posix fallback。
- partial submit：已接受部分保留 inflight，未接受部分重试 EAGAIN 或完成为错误。
- fsync 在 worker 上同步执行，延续 Hybrid V2 的已知可靠策略。

#### IoUringFileIoEngine

- 使用 `liburing`。
- 每个 worker 独占 ring，queue depth 是每 ring 的 inflight 上限。
- 初版使用普通 `io_uring_prep_read/write/fsync`；稳定后再评估 registered files、
  fixed buffers、SQPOLL。
- 请求超过 queue depth 时分批填 SQE，同时持续 reap CQE，不能只无限等待 SQ
  head 自行前进。
- `cqe->res < 0` 转 errno；read/write 的非完整结果按 short IO 处理。
- 不能在同一批里无序提交 data write、fsync、meta write。初版保持“wait writes
  -> fsync -> meta write -> fsync”最稳妥；后续若使用 linked SQE，必须有单独
  crash test 证明顺序。

## 7. Direct IO 与文件格式

### 7.1 Direct IO 三要素

一个请求走 `O_DIRECT` 前必须同时满足：

```text
offset % alignment == 0
length % alignment == 0
buffer_address % alignment == 0
```

alignment 默认 4096，但应在启动时结合文件系统/设备约束探测，并把最终值记录
到指标或日志。

### 7.2 v2 layout

推荐延续实验分支方案：

```text
V1: [24B FileMeta][IndexArea][DataArea]
V2: [4KiB HeaderPage][IndexArea][padding][DataArea][optional tail padding]
```

- HeaderPage 固定 4 KiB，meta 位于页首，其余 reserved 清零。
- IndexArea 起点为 4096。
- DataArea 起点为 `round_up(4096 + max_kv_count * 16, 4096)`。
- 文件末尾也建议 round-up 到 4096，避免 Direct IO 尾读跨 EOF。
- V1 只走 buffered IO；V2 才允许 Direct IO。
- 不原地改写 V1。旧文件继续按 V1 读取，新建文件使用 V2；通过自然 compact
  或离线 converter 逐步迁移。

### 7.3 为什么 v2 仍不足以保证随机读 Direct IO

假设 `Index` 为 16 字节、page size 为 4096：

- index 请求条数必须是 `4096 / gcd(4096, 16) = 256` 的倍数。
- value 请求条数必须是
  `4096 / gcd(4096, value_size)` 的倍数。
- begin slot 也必须满足对应 offset 对齐。

例如 `value_size=128` 时，value 需要 32 条一页，index 需要 256 条一页；同时
满足时自然 batch 是 256。`compact_batch_size=256` 在这种场景很合适。
但 `value_size=100` 时，value 需要 1024 条才能整页，固定 256 就不够。

因此 batch 大小应按 value size 动态计算：

```text
index_multiple = page / gcd(page, sizeof(Index))
value_multiple = page / gcd(page, value_size)
direct_batch_multiple = lcm(index_multiple, value_multiple)
```

### 7.4 随机读策略

随机 lookup 不应要求上游 output buffer 本身对齐。推荐流程：

1. `batch_get` 在 agg index 锁内收集 `(file, slot, output)`，随后释放锁。
2. 按 file 分组。
3. 将每个 value 的范围扩大到 4 KiB aligned span。
4. 相同页合并，连续页合并成更大 request。
5. 从 aligned bounce pool 借 buffer，批量 submit。
6. CQE 到达后把逻辑 value copy 到调用方 output。
7. 同一页多个 value 只做一次设备 read。

这比实验分支的“一 slot 一个 request，不对齐则 buffered fallback”更能兑现
Direct IO 的收益。

### 7.5 写 staging

建议维护独立的 `index_staging` 和 `value_staging`，或一块有两个 aligned view
的 owned buffer。flush 条件：

- 达到 `direct_batch_multiple`。
- 当前文件剩余 slot 不足，需要切文件。
- writer commit/flush。
- shutdown。

不足一页的尾批有两种策略：

- 默认使用 buffered fallback，保持空间紧凑和实现简单。
- 若强制 Direct IO，做 read-modify-write 或零填充到物理页，但逻辑
  `kv_count` 只推进真实条数；必须确保 padding 永远不可见。

初版建议 fallback，先通过指标观察尾批比例。

### 7.6 不要随意混用 buffered fd 与 O_DIRECT fd

同一 inode 的重叠范围混用 page cache 和 Direct IO 容易产生一致性和性能问题。
推荐：

- V2 data/index 尽量始终走 Direct fd；对齐尾批明确 fallback 时，完成后执行
  必要同步，并保证与 Direct 请求不并发覆盖同一范围。
- HeaderPage 也使用对齐 buffer，通过 Direct fd 写完整 4 KiB，减少混用。
- V1 全部走 buffered fd。

如果初版仍保留 dual-fd，必须在设计和测试中证明不同路径不重叠并且 commit
前都已完成。

## 8. 两阶段异步化

### 8.1 阶段一：保持业务同步接口

业务接口不变：

```text
batch_get / batch_put / batch_read / commit
  -> 组装 FileIoRequest batch
  -> engine.submit
  -> batch.wait
  -> 校验所有 completion
  -> 返回 Status
```

这个阶段已经能让 io_uring/libaio 并发处理同一 batch 内的多个请求，而且改动
面最小。写路径允许 append submit 后暂不等待，但 commit 必须 wait 全部 pending
writes 后才推进 meta。

### 8.2 阶段二：生产者-消费者

```text
producer: lookup / compactor / writer
        -> bounded priority queue
        -> IoWorker (one ring/context per worker)
        -> kernel submit
        -> reap completion
        -> promise/callback/cv
        -> caller continuation or wakeup
```

建议优先级：

1. foreground lookup read。
2. commit/meta/fsync，避免写提交长期卡住。
3. memory flush/write。
4. GC/pushdown/background read。

不能严格永久优先，应使用 weighted round-robin 或 aging，避免 compaction 和
flush 饥饿。

### 8.3 Backpressure

队列必须有界。队列满时策略应配置化并可观测：

- foreground：短暂等待到 deadline，超时返回 `kIOError`/明确 overloaded 状态。
- background：阻塞或降低 batch 生产速度。
- 不建议静默 fallback 到同步 IO，因为会让延迟尖刺难以诊断。

### 8.4 Shutdown 与取消

析构顺序：

```text
stop accepting
  -> wake all producers/workers
  -> drain queued requests
  -> reap all inflight completions
  -> complete every promise exactly once
  -> join workers
  -> destroy ring/context
  -> release buffers/fds
```

超时/取消后，request 仍要等内核 completion 才能释放 buffer。取消仅意味着不再
向用户 buffer copy 或将结果标记为 canceled，不能直接销毁 request。

## 9. HDFS / ByteStore 后端建议

### 9.1 复用远端文件系统抽象

Hybrid V5 已经形成适合 HDFS/ByteStore 的接口方向：

```cpp
class RemoteFileSystem {
 public:
  virtual RemoteResult mkdirs(path) = 0;
  virtual RemoteResult list(path, output) = 0;
  virtual RemoteResult exists(path, exists) = 0;
  virtual StreamResult upload(local_fd, expected_size, remote_path) = 0;
  virtual StreamResult download(remote_path, local_fd) = 0;
  virtual RemoteResult cat(remote_path, output) = 0;
  virtual RemoteResult move(source, target) = 0;
  virtual RemoteResult remove(path) = 0;
};
```

HDFS 可以参考 `origin/hybrid-v5-iter` 的 `NativeHdfsClient`。ByteStore 新实现
这个接口，并通过 URI scheme/factory 选择。

### 9.2 ByteStore 与 HDFS 的原子性差异

不能假设 ByteStore 一定支持 HDFS 式 atomic rename。建议增加 capability：

```text
supports_atomic_move
supports_put_if_absent
supports_strong_read_after_write
supports_range_read
```

- HDFS：临时路径 upload -> atomic move -> manifest commit。
- ByteStore：若无 rename，使用不可变 object key（带 content version）+ 最后写
  manifest/commit marker；恢复只信 manifest 引用的对象。

远端上传下载可以内部异步化，但不应复用本地 fd/offset 的 `FileIoEngine`。

## 10. 配置建议

建议 SSD 私有配置继续放 `LevelConfig::extra`，避免通用 `LevelConfig` 被具体
backend 字段持续膨胀。建议键：

```text
io.mode = posix | linux_aio | io_uring
io.queue_depth = 256
io.worker_threads = 1
io.user_queue_depth = 4096
io.direct = false
io.alignment = 4096
io.layout = v1 | v2
io.unaligned_policy = buffered_fallback | bounce | fail
io.init_failure_policy = fail_fast | fallback_posix
io.sqpoll = false
io.register_buffers = false
io.register_files = false
```

默认建议：

- 第一版默认 `posix + v1 + direct=false`，完全兼容。
- 灰度时使用 `io_uring + v2 + direct=true + bounce`。
- Linux AIO 只允许 `v2 + direct=true`。
- 生产环境默认 fail-fast；只有明确灰度需求时 fallback，并强制上报
  `configured_mode` 与 `actual_mode`。

## 11. 错误语义与可观测性

### 11.1 必须区分的错误

- engine 初始化失败。
- queue full / submit deadline。
- partial submit。
- CQE/event 返回负 errno。
- short read/write。
- 对齐不满足。
- buffered fallback。
- fsync/data write/meta write 各阶段失败。
- completion 超时或取消。
- shutdown reject。

### 11.2 指标

至少记录：

```text
io.configured_engine / io.actual_engine
io.queue.pending / io.inflight / io.queue_wait_us
io.submit_batch_size / io.completion_batch_size
io.device_latency_us / io.total_latency_us
io.bytes.logical / io.bytes.physical
io.direct_requests / io.buffered_requests / io.direct_hit_ratio
io.fallback{reason}
io.bounce_copy_bytes / io.coalesced_page_reads
io.submit_partial / io.submit_eagain / io.short_io / io.errors{stage,errno}
io.cancelled / io.timeout / io.shutdown_rejected
```

不能只打印“配置了 io_uring”；必须能证明实际请求是否走了 io_uring 和
`O_DIRECT`。

## 12. 分阶段实施计划

### MR 1：Posix 抽象，不改行为

- 新增 `FileIoEngine`、`FileIoRequest`、`FileIoResult`、`FileIoBatch`。
- 实现 `PosixFileIoEngine`。
- 把 `SsdFile` 中直接 `pread/pwrite/fsync` 替换为 engine。
- 保持 V1 layout 和现有同步行为。
- 使用 fake engine 验证请求 offset/len/顺序。

验收：全部现有测试通过，文件字节布局与 reload 行为不变。

### MR 2：批量接口与读写聚合

- `batch_read` 将 index/value 两个请求一次 submit。
- `batch_get` 按 file 聚合命中，再按页合并随机读。
- append submit 与 commit wait 分离。
- 明确 buffer owner。

验收：乱序 completion、short IO、任一请求失败时不错误更新 miss flag/kv_count。

### MR 3：io_uring

- 基于 liburing 实现 engine。
- 每 worker 一个 ring；先不启用 SQPOLL/registered resources。
- 支持 read/write/fsync、batch > queue depth、partial submit、EINTR。
- 加 configured/actual engine 指标和 init policy。

验收：与 Posix 结果逐字节一致；error injection 下每个 request 恰好完成一次。

### MR 4：Linux AIO

- 基于 libaio 实现。
- 只支持 Direct IO data/index；fsync 在 worker 同步执行。
- 复用与 io_uring 相同 request/batch 契约。

验收：同 MR 3，并覆盖 EAGAIN/partial submit。

### MR 5：V2 layout + Direct IO + buffer pool

- 新文件使用 4 KiB header、对齐 IndexArea/DataArea/tail。
- V1/V2 同时可读。
- aligned buffer pool、read bounce/coalesce、write staging。
- 增加 direct hit/fallback 指标。

验收：V1 原文件可读；V2 reopen/reload；真实 `O_DIRECT` 正向路径；未对齐 tail；
crash point 不突破 `kv_count` 提交边界。

### MR 6：真正异步 producer/consumer

- bounded priority queue。
- future/callback adapter。
- backpressure、deadline、cancel、shutdown drain。
- 第一轮只内部使用，业务同步 API 继续 wait。

验收：queue saturation、并发析构、cancel 后 buffer 生命周期、无 broken promise。

### MR 7：HDFS / ByteStore

- 抽出/复用 `RemoteFileSystem`。
- HDFS 使用 NativeHdfsClient。
- 实现 ByteStore client 和 capability。
- manifest 提交适配“有/无 atomic move”。

这一 MR 与本地高级 IO 解耦，可并行开发。

## 13. 测试计划

### 13.1 单元测试

- 每种 engine：0 请求、单请求、多请求、请求数大于 queue depth。
- 读写/fsync、乱序完成、EINTR、EAGAIN、partial submit、short IO。
- 同一 batch 部分成功、部分失败。
- handle 提前析构、cancel、timeout、engine shutdown。
- queue 满、多个 producer、多个 worker、公平性与无饥饿。
- V1/V2 create/open/reload/混合目录。
- Direct IO 三要素各自不满足时的 bounce/fallback/fail。
- 同页多 value 合并、跨页 value、EOF 尾页。
- aligned pool 不提前复用 inflight buffer。
- fd/file 由 request 强持有到 completion。

### 13.2 Crash consistency

在以下点注入进程退出并重启 reload：

1. data/index submit 前。
2. 部分 data/index completion 后。
3. data/index 全完成、第一次 fsync 前后。
4. meta write 前。
5. meta write 后、第二次 fsync 前。
6. meta fsync 后、agg_index 更新前。

期望始终只有两种状态：旧 `kv_count` 前缀，或完整的新 `kv_count` 前缀；不能
出现 meta 指向未完成数据。

### 13.3 并发正确性

- lookup 与 remove_index 并发，验证 `shared_ptr<SsdFile>` 保活。
- lookup 与 writer commit 并发，不能看见未提交 slot。
- compaction 与 foreground read 并发。
- shutdown 与 submit/reap 并发。
- 多 value-size chain 共用/不共用 coordinator 的隔离性。

### 13.4 实验分支现有测试缺口

实验分支已有基本测试，但在合入生产前至少还缺：

- 真正命中 `O_DIRECT` 的正向断言，而非只有“不对齐且禁止 fallback”测试。
- 并发 producer/worker 和 queue saturation。
- `n > queue_depth`。
- completion 乱序。
- buffer owner 提前释放。
- partial submit/short IO/error injection。
- shutdown 时同时存在 queued 与 kernel inflight。
- io_uring/libaio 与 Posix 的大规模结果一致性。

## 14. 压测与验收

### 14.1 基准矩阵

| 维度 | 取值 |
|---|---|
| engine | Posix / Posix worker / Linux AIO / io_uring |
| IO mode | buffered / Direct |
| workload | 顺序写、连续读、随机读、overwrite+GC、reload |
| value size | 32 / 64 / 100 / 128 / 256 / 1024 / 4096 |
| batch | 1 / 32 / 256 / 动态 direct multiple / > queue depth |
| concurrency | 1 / 4 / 16 producer；1 / 2 / 4 IO worker |
| queue depth | 32 / 128 / 256 / 1024 |

测量吞吐、p50/p95/p99/p999、CPU、context switch、IOPS、平均 request size、
direct hit ratio、bounce copy bytes、queue wait 和内存占用。

### 14.2 初始验收线

- correctness：所有 engine 与 Posix baseline 输出逐字节一致。
- durability：所有 crash point 只恢复到合法提交边界。
- fallback：配置与实际 engine、Direct/Buffered 比例完全可观测。
- page-friendly 顺序/compact 路径：Direct hit ratio 目标不低于 90%。
- foreground 随机读：在代表性线上 workload 上，吞吐和 p99 至少不比 Posix
  baseline 差 5%；真正收益目标应在拿到场景数据后再设。
- 无请求泄漏、无 buffer UAF、无 shutdown hang。

不要只用 microbenchmark 宣称“性能提升一截”。最终结论必须来自真实 value-size
分布、batch 分布和读写比例。

## 15. 风险清单

1. **文件格式兼容**：V2 不能覆盖写 V1，必须版本化并支持混合 reload。
2. **buffer 生命周期**：CQE 前释放是最危险的 UAF 类型。
3. **提交顺序**：异步化后不能让 meta 先于 data/index durable。
4. **Direct IO 命中率**：只有 layout 对齐而没有 bounce/coalesce，收益可能很低。
5. **buffered/Direct 混用**：同一 inode 重叠范围的 cache coherence 风险。
6. **libaio 假异步**：buffered fd 下 `io_submit` 可能阻塞。
7. **队列饥饿**：严格优先级可能让 compaction/flush 永久得不到执行。
8. **部分提交**：不能把未提交请求当成 inflight，也不能丢掉已提交请求。
9. **shutdown**：必须 complete-all，否则调用方可能永远 wait。
10. **过度共享**：多个 worker 共享一个带全局 mutex 的 ring/context 会抵消并发。
11. **过早优化**：SQPOLL、registered file/buffer 要在基础版本稳定且 profiling
    证明系统调用开销是瓶颈后再引入。
12. **远端接口混层**：HDFS/ByteStore 不能塞进本地 FileIoEngine。

## 16. 最终建议

1. 从目标主分支新开功能分支，不在当前 `yeziqi/ssd-failed-keys-log` 上混做。
2. 不整体 merge/cherry-pick `origin/exp/local-test-20260610`；按 MR 1-6 重新移植。
3. `FileIoEngine` 接口和 V1/V2 兼容思路参考实验分支。
4. io_uring/libaio 内核实现优先参考 Hybrid V5/V2，并直接用 `liburing`/`libaio`。
5. 第一个可交付版本只承诺“同步业务接口 + batch kernel IO”；producer/consumer
   作为下一 MR，避免一次改动同时改变文件格式、IO 引擎和业务完成语义。
6. Direct IO 必须与 v2 layout、aligned buffer、read bounce/coalesce 一起交付，
   不能只加 `O_DIRECT` flag。
7. HDFS/ByteStore 使用独立 `RemoteFileSystem`；HDFS 复用最新 NativeHdfsClient，
   ByteStore 新增实现并处理无 atomic rename 的 manifest 提交。

## 17. 主要源码索引

### 当前独立 SSD backend

- `next_rec_lib/store/embedding/storage/ssd/ssd_file.{h,cc}`
- `next_rec_lib/store/embedding/storage/ssd/ssd_backend.{h,cc}`
- `next_rec_lib/store/embedding/storage/ssd/ssd_writer.{h,cc}`
- `next_rec_lib/store/embedding/storage/ssd/ssd_push_down_reader.{h,cc}`

### next_rec_lib 参考

- `store/embedding/storage/hybrid_v2/async_io_coordinator.{h,cc}`
- `store/embedding/storage/hybrid_v2/io_coordinator.h`
- `store/embedding/storage/hybrid_v5/ssd/async_io.{h,cc}`
- `store/embedding/storage/hybrid_v5/ssd/ssd_value_file.{h,cc}`
- `origin/hybrid-v5-iter:store/embedding/storage/hybrid_v5/remote/`
  `native_hdfs_client.{h,cc}`
- `origin/exp/local-test-20260610:store/embedding/storage/ssd/`
  `ssd_file_io.{h,cc}`
- `origin/exp/local-test-20260610:store/embedding/storage/ssd/`
  `ssd_aligned_buffer_pool.{h,cc}`

### Erdos 参考

- `erdos/parameter_server/ps_impl/fetch.cpp`
- `erdos/parameter_server/core/storage/async_io.{h,cpp}`
- `erdos/parameter_server/core/storage/io_coordinator.{h,cpp}`
- `erdos/parameter_server/core/storage/ssd_storage.{h,cpp}`
- `origin/master:trainer/embedding/core/v3/storage/aio/aio_coordinator.{h,cc}`

## 18. 审计说明

本次工作是代码与远程分支审计，没有修改业务源码，也没有把实验分支 checkout
到当前工作树执行构建。因此本文能确认“远程存在实现及其代码语义”，不能确认
`origin/exp/local-test-20260610` 在当前 `origin/main` 上可直接编译或满足生产性能。
这正是建议按小 MR 重新移植并补齐测试的原因。
