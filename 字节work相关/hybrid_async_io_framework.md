# next_rec_lib Hybrid 异步 IO 框架详解

> 文档日期：2026-09-23  
> 代码仓库：`data-arch/next_rec_lib`  
> 分析范围：Hybrid V2/V3/V4/V5 的 SSD IO 框架、libaio、liburing、
> `O_DIRECT`、读写缓冲、生产者消费者模型和请求生命周期。

## 0. 文档主线

本文按照下面这条主线展开，既可以从头阅读，也可以把它直接作为技术汇报目录：

```text
项目摘要
  -> 研究背景
  -> 基线瓶颈
  -> 方案演进
  -> 核心代码
  -> 难点突破
  -> 实验结果
  -> 测试与落地
  -> 提交/文件索引
```

| 主线阶段 | 要回答的问题 | 对应章节 |
|---|---|---|
| 项目摘要 | 这套框架解决什么问题，最终形成了什么架构 | 第 1 节 |
| 研究背景 | 为什么同步 `pread/pwrite` 难以发挥 NVMe 并发能力，libaio/liburing 分别是什么 | 第 3、4 节 |
| 基线瓶颈 | 串行等待、Direct IO 对齐、小记录写放大、请求生命周期分别卡在哪里 | 第 3、6、11、12 节 |
| 方案演进 | V2、V3、V4、V5 在什么时间加入了哪些能力 | 第 2 节 |
| 核心代码 | 请求如何生成、排队、提交、完成；读写两条链路如何运行 | 第 5 至第 10 节 |
| 难点突破 | bounce buffer、页内 packing、尾页复用、partial submit、提交边界如何处理 | 第 7 至第 12 节 |
| 实验结果 | 现有测试已经证明了什么，尚未证明什么 | 第 13 节 |
| 测试与落地 | 还需补哪些验证，怎样迁移到独立 `SsdBackend` | 第 13 至第 15 节 |
| 提交/文件索引 | 关键 commit、当前源码和建议阅读顺序在哪里 | 第 2、16 节 |

需要特别说明：本文的“实验结果”目前主要是提交记录中的单元测试结果和现有测试
覆盖，不包含一组可用于宣称性能收益的正式 benchmark 数据。因此文档会区分：

- **已经验证**：功能 round trip、未对齐读取、跨页读取、并发请求完成、析构
  drain、libaio/io_uring 基本路径和部分生命周期约束。
- **尚未验证**：相对 `pread/pwrite` 的吞吐提升、p99 延迟改善、CPU 开销、最佳
  queue depth/worker 数、SQPOLL 收益、写 pipeline 收益和真实线上负载表现。

## 1. 先说结论

Hybrid 系列的高级 IO 并不是在 V5 一次性写出来的，而是两条设计路线先后演进：

1. **Hybrid V2 路线**：建立一个通用的 `IOCoordinator`，统一描述 read、write
   和 fsync。调用方创建 `IoRequest`，通过 promise/future 等待；coordinator
   使用 libaio、优先级队列和多个 IO worker 执行请求。
2. **Hybrid V3/V4/V5 路线**：把读写拆开。随机读统一进入共享
   `SsdIoCoordinator`，底层可以选择 libaio 或 io_uring；顺序写进入每个
   `SsdValueFile` 自己的 `SsdBufferedWriter`，先把小记录聚合成页，再用 libaio
   或 io_uring 写出。

V5 当前采用的是第二条路线。它的总体形态是：

```text
业务线程
  |
  | batch_get / SSD promotion
  v
SsdValueFile::read_value_async
  | 创建 SsdReadRequest
  v
SsdIoCoordinator::submit
  | blockingWrite
  v
folly::MPMCQueue                          生产者/消费者边界
  |
  +--> IO worker 0 --> AioReader / UringReader --> kernel
  +--> IO worker 1 --> AioReader / UringReader --> kernel
  +--> ...
  |
  v
completion: 校验 length/FID -> copy/callback -> release lock/file -> ready
```

```text
业务/淘汰/GC 线程
  | append([FID, modify_time, value])
  v
SsdValueFile::append
  | writer_mutex
  v
SsdBufferedWriter
  | 拼成 [length][payload]，在对齐内存中聚合小记录
  | flush 时补齐到 4 KiB
  +--> AioWriter   : io_submit -> io_getevents
  `--> UringWriter : write_fixed -> submit -> wait_cqe
```

这里有三个重要事实：

- **libaio/liburing 只负责和 Linux 内核交互**，不负责业务索引、FID 校验、
  resident promotion、锁生命周期或错误策略。
- **生产者消费者由 `SsdIoCoordinator` 实现**，不是 libaio/liburing 自动提供。
- **V5 的读是真正批量异步，写仍是“页缓冲后同步 flush”**。写侧虽然使用异步
  内核接口，但每次 flush 提交一个写请求后立即等待，并没有多个 write 并发在途。

## 2. 实现时间线和继承关系

### 2.1 四个关键提交

| 日期 | Commit | 实现内容 |
|---|---|---|
| 2026-08-04 | `625d7961b65bc6b69895f66c09b514cf84a6bb97` | Hybrid V2 增加 libaio coordinator、`O_DIRECT`、bounce buffer、优先级队列、promise/future 和 shutdown drain |
| 2026-08-09 | `f6b5a53ab1955706dbfaf521deb6adcb381e5dae` | Hybrid V3 首次提供可选 libaio/io_uring 的 SSD 读写框架 |
| 2026-08-11 | `47b18e82ab3a48e0b4c7cb2303de6a88d5537ac0` | 将 V3 SSD IO 模型带入 Hybrid V4，并增加相应测试 |
| 2026-08-22 | `73f7ce9a1566a79f90365d799b82c98bc7c92674` | 将 Hybrid V4 基线复制为 Hybrid V5，V5 从此拥有 libaio/io_uring 框架 |

四个提交的作者都是 `anxing`。其中 V3 提交说明明确写着：

> Port the Parameter Server single-file SSD framing and asynchronous IO model
> with selectable libaio or io_uring engines and request-owned file lifetime.

也就是说，V3/V4/V5 的实现不是凭空出现，而是把 Parameter Server 已有的单文件
SSD 和异步 IO 思路迁入 `next_rec_lib`，再针对 Hybrid 数据结构继续演进。

### 2.2 更完整的演进过程

```text
2026-08-04  Hybrid V2
  通用 IoRequest + libaio + future + priority queue
        |
        | 独立路线，强调统一 read/write/fsync 接口和强提交边界
        |
2026-08-09  Hybrid V3
  SsdReadRequest + SsdIoCoordinator
  可选 AioReader / UringReader
  可选 AioWriter / UringWriter
        |
2026-08-09  2539c6c6：增加 SSD promotion
2026-08-10  2d11214f：复用 SSD tail page
        |
2026-08-11  Hybrid V4 SSD value file
2026-08-14  6fbe3ba0：优化 hot path
2026-08-14  960fcddb：增加 SSD read throttling
2026-08-14  68426551：增加 metrics
        |
2026-08-22  复制为 Hybrid V5
2026-08-23  4184cf70：SSD record 保存 FID
2026-08-23  df9d8da1：简化 resident/SSD read
2026-08-24  3652fd2e：优化 SSV page packing
2026-09-02  f437947f：增加 SSD failed-key 诊断
2026-09-16  c7a98d54：继续完善 V5 IO error diagnostics
```

### 2.3 名称容易混淆

本文中的两个“V3”不是同一个东西：

- `next_rec_lib/store/embedding/storage/hybrid_v3`：next_rec_lib 的 Hybrid V3。
- `erdos/trainer/embedding/core/v3/storage/aio`：Erdos Trainer Embedding V3。

Hybrid V2 的提交说明称其参考了 “Hybrid Embedding v3 aio coordinator”，指的
是 Erdos Trainer 的实现；next_rec_lib Hybrid V3 又进一步移植了 Parameter
Server 的单文件 SSD 和可选 libaio/io_uring 思路。

## 3. 为什么要使用异步 IO

### 3.1 同步 pread 的限制

同步调用大致是：

```text
业务线程 -> pread -> 等磁盘完成 -> 处理结果 -> 下一个 pread
```

当一次 batch 中有很多不连续 SSD 地址时，每个请求都串行等待，设备队列深度
很难被填满。NVMe 可以并行处理很多请求，但同步串行调用没有把足够多的工作交给
设备。

### 3.2 异步 IO 的目标

异步模型把“发起请求”和“等待完成”分开：

```text
准备 N 个请求
  -> 一批提交给内核
  -> 内核/设备并发处理
  -> 按实际完成顺序回收 completion
  -> 将每个 completion 找回原请求
```

主要收益来源是：

- 一次系统调用提交或回收多个请求。
- SSD/NVMe 可以同时处理多个在途请求。
- 业务线程不必亲自阻塞在每个 `pread` 上。
- 可以在用户态做 batch、优先级、限流和 backpressure。

异步 IO 不保证天然更快。如果 batch 太小、写侧每次提交后立即等待、bounce
copy 太多，或者队列锁竞争严重，收益会被抵消。

## 4. libaio 和 liburing 分别做什么

### 4.1 libaio

libaio 是 Linux native AIO 的用户态封装。框架使用的核心接口是：

```cpp
io_queue_init(depth, &context);
io_prep_pread(iocb, fd, buffer, size, offset);
io_prep_pwrite(iocb, fd, buffer, size, offset);
io_submit(context, count, iocb_ptrs);
io_getevents(context, min_events, max_events, events, timeout);
io_queue_release(context);
```

每个 `iocb` 描述一个请求。`io_submit` 把多个 `iocb` 交给内核；
`io_getevents` 返回已完成请求。`iocb.data` 可以存放一个 token，completion
回来后用它定位原请求。

在本框架中的作用：

- V2：读、写统一通过 libaio coordinator。
- V3/V4/V5：`AioReader` 批量提交随机读；`AioWriter` 提交整页写。
- 与 `O_DIRECT` 配合，避免 buffered IO 在 `io_submit` 阶段发生不可预测阻塞。

限制：

- Linux native AIO 对普通文件最可靠的使用方式是 `O_DIRECT`。
- API 较老，扩展能力有限。
- 框架明确不依赖 libaio fsync：V2 在 IO worker 中同步调用 `fsync`。
- partial submit 是合法情况，必须区分“内核接受的前缀”和“未接受的尾部”。

### 4.2 liburing

liburing 是 io_uring 的用户态封装。核心概念是两组共享环形队列：

```text
SQ: Submission Queue  用户态放 SQE，告诉内核要做什么
CQ: Completion Queue  内核放 CQE，告诉用户态什么完成了
```

框架使用的主要接口：

```cpp
io_uring_queue_init_params(depth, &ring, &params);
io_uring_get_sqe(&ring);
io_uring_prep_read(sqe, fd, buffer, size, offset);
io_uring_prep_write_fixed(sqe, fd, buffer, size, offset, buffer_index);
io_uring_sqe_set_data64(sqe, token);
io_uring_submit(&ring);
io_uring_wait_cqe(&ring, &cqe);
io_uring_peek_cqe(&ring, &cqe);
io_uring_cqe_get_data64(cqe);
io_uring_cqe_seen(&ring, cqe);
io_uring_queue_exit(&ring);
```

在本框架中的作用：

- `UringReader`：把每个随机读编码为 SQE，CQE 返回后用 token 找回 slot/request。
- `UringWriter`：注册一块固定写 buffer，用 `write_fixed` 避免每次重新 pin/map
  用户内存。
- 可选 `IORING_SETUP_SQPOLL`，让内核轮询 submission queue，减少 submit
  系统调用，但会占用 CPU，并受权限和内核环境约束。

相比 libaio，io_uring 的扩展性更好，可以继续加入 registered files、fixed
buffers、linked operations、timeout/cancel 等。但当前 Hybrid 实现只使用了其中
一部分能力。

### 4.3 两者在本框架中的共同边界

`AioReader` 和 `UringReader` 都实现相同内部接口：

```cpp
class Reader {
 public:
  virtual size_t available() const = 0;
  virtual void submit(vector<shared_ptr<SsdReadRequest>>* requests) = 0;
  virtual void reap(bool wait) = 0;
  virtual size_t inflight() const = 0;
};
```

因此上层 `SsdIoCoordinator` 不关心内核接口差异，只做：

- 从队列取请求。
- 按 `available()` 组 batch。
- 调用 `submit()`。
- 调用 `reap()`。
- 统一执行 completion。

这就是实现可替换 IO engine 的关键边界。

## 5. Hybrid V5 整体对象关系

```text
TensorStore
  `-- HybridBackend
        |-- unique_ptr<SsdIoCoordinator>       全 backend 共享读协调器
        |     |-- MPMCQueue<SsdReadRequest>
        |     |-- Reader[io_threads]
        |     |     `-- AioReader 或 UringReader
        |     |-- worker thread[io_threads]
        |     `-- throttle thread
        |
        `-- HybridShard[shard_count]
              |-- raw ptr -> SsdIoCoordinator
              `-- ShardGeneration
                    |-- DoubleHash
                    |-- ResidentBlockCache
                    |-- FidAppendLog
                    `-- SsdValueFile[2]
                          |-- O_DIRECT fd
                          |-- writer_mutex
                          `-- SsdBufferedWriter
                                `-- AioWriter 或 UringWriter
```

默认配置位于 `hybrid_v5/hybrid_backend.h:36-46`：

```text
io_threads                  = 4
max_inflight_per_thread     = 256
io_queue_capacity           = 65536
io_engine                   = kLibaio
use_sqpoll                  = false
ssd_read_latency_threshold  = 1000 us
ssd_read_timeout            = 1000 us
throttle update interval    = 30 s
writer_buffer_pages         = 32
```

`HybridBackend::create` 只创建一个 `SsdIoCoordinator`，然后把裸指针注入每个
shard。backend 的成员声明顺序是 coordinator 在 shards 前面；C++ 析构顺序反过来，
因此 shards 会先析构，coordinator 后析构，裸指针在 shard 生命周期内有效。

每个 IO worker 都拥有独立 `AioReader` 或 `UringReader`，也就是独立
`io_context_t` 或 `io_uring`。多个 worker 共享的只有 MPMC queue 和全局计数器，
没有让多个线程争用同一个 ring/context。

## 6. V5 SSD 文件与记录格式

文件通过以下标志打开：

```cpp
O_CREAT | O_EXCL | O_RDWR | O_DIRECT | O_CLOEXEC
```

见 `hybrid_v5/ssd/ssd_value_file.cc:21-22`。

V5 在文件中保存的逻辑记录是：

```text
[payload_size: uint32]
[SsdRecordHeader]
  [fid: uint64]
  [modify_time: uint32]
[value: value_size bytes]
```

即完整长度为：

```text
4 + 12 + value_size
```

外层 `uint32 payload_size` 由 `SsdBufferedWriter::append` 写入。12 字节
`SsdRecordHeader` 定义在 `hybrid_v5/ssd/ssd_record.h:7-14`。

保存 FID 的目的不是帮助定位，而是在读回后校验“查询的 FID”和“磁盘记录的
FID”一致。索引或压缩签名发生 alias 时，读路径可以返回 `kIOError`，避免静默
返回另一个 FID 的 value。

## 7. V5 异步读完整流程

### 7.1 第一步：业务层识别 SSD 地址

`HybridShard::batch_get_generation` 先查 DoubleHash。地址是 file address 时：

1. 校验地址中的 `value_size_index`。
2. 根据 `ssd_index` 取得对应 `SsdValueFile`。
3. 根据动态 throttle 概率决定是否跳过本次 SSD 读。
4. 尝试在 resident cache 预留空间。
5. 调用 `SsdValueFile::read_value_async` 发起读请求。

代码集中在 `hybrid_v5/hybrid_shard.cc:511-642`。

### 7.2 两种读取目标

#### Promotion 读

如果 resident cache 可以预留一条记录：

- IO target 直接指向 resident record 的 value 区。
- 请求接管 FID slot lock，防止地址在完成前被并发修改。
- completion callback 在 IO 成功后：
  - 把 resident value copy 到用户输出。
  - 将 DoubleHash 地址从 SSD address 发布为 resident address。
  - 更新 resident key/byte 计数。
- request 析构时调用 lifetime callback，释放 resident reservation。

这种请求必须等到真实 IO 完成，不能超时后直接返回，因为它会修改持久的
resident 状态。

#### 临时读取

如果 resident cache 无空间：

- 立即释放索引锁。
- 从每线程 1 MiB `ThreadBuffer` 切一段临时空间作为 target。
- 先收集多个请求，最后统一等待并将数据复制到用户输出。
- thread buffer 空间不够时，先 drain 当前已提交请求，再从头复用。

这减少了每个 value 的小对象分配，但带来了超时后 buffer 复用的生命周期难题。

### 7.3 第二步：构造 SsdReadRequest

`SsdValueFile::read_value_async` 构造的 request 保存：

```text
file_                    shared_ptr，保证 fd/file 活到 completion
offset_                  record 起始位置
size_                    SsdRecordHeader + value 的长度
target_                  最终 value 目标地址
lock_                    FID slot lock 的所有权
expected_fid_            查询 FID
value_size_              value 长度
modify_time_target_      promotion 时写 resident modify_time
completion_callback_     promotion 发布地址
lifetime_release_callback_ 释放 resident reservation
```

随后调用 `SsdIoCoordinator::submit`。如果 enqueue 失败，它主动清理 callback、
lock、file，并把 request 标成 `kIOError + ready`，使上层不会永久等待。

### 7.4 第三步：生产者入队

`SsdIoCoordinator::submit` 的顺序是：

```text
validate request
  -> 检查 running
  -> 设置 submitted_at
  -> queue_.blockingWrite(request)
  -> outstanding++
  -> pending++
  -> cv.notify_one()
```

这里使用的是有界 `folly::MPMCQueue`。`blockingWrite` 意味着队列满时生产者会
等待，因此它提供 backpressure，但 submit 不是严格意义上的“永不阻塞”。

### 7.5 第四步：worker 批量取请求

每个 worker 独占一个 Reader。循环条件是：

```text
running || pending > 0 || this_reader.inflight > 0
```

worker 每轮：

1. 从共享 MPMC queue 取请求。
2. 最多取 `reader->available()` 个，即不超过本 worker 剩余内核槽位。
3. 一次调用 `reader->submit(&batch)`。
4. 有 inflight 时调用 `reap()`。
5. 没有 pending/inflight 时在 condition variable 上等待。

见 `hybrid_v5/ssd/async_io.cc:441-469`。

### 7.6 第五步：Direct IO 对齐和 bounce buffer

业务记录的 offset 和 size 通常不是 4 KiB 对齐，用户 output 地址也不保证
对齐，但 fd 是 `O_DIRECT`。因此 Reader 在提交前扩大实际读范围：

```text
logical:  [offset, offset + 4-byte length + payload size)
physical: [align_down(offset, 4096), align_up(logical_end, 4096))
```

并通过 `posix_memalign(4096, aligned_size)` 分配 bounce buffer。设备把整页数据
读进 bounce buffer，完成后再抽取逻辑记录。

例子：

```text
逻辑请求: offset=4090, total=100 bytes
实际 Direct IO: offset=0, size=8192 bytes
record 在 bounce 中的位置: 4090
```

这解决了 `O_DIRECT` 的 buffer/offset/length 三重对齐限制，但可能产生 read
amplification：为了几十字节 value 读取 4 KiB，跨页时读取 8 KiB。

### 7.7 第六步：libaio 提交和完成

`AioReader` 初始化时：

- `io_queue_init(max_inflight, &ioctx_)`。
- 预分配 `events_`、`iocbs_`、`iocb_ptrs_`。
- 维护 `ready_` slot 队列和 `requests_[slot]`。

提交时：

```text
ready_ 取 slot
  -> io_prep_pread(iocb, fd, bounce, aligned_size, aligned_offset)
  -> iocb.data = slot
  -> requests_[slot] = request
  -> io_submit(ioctx, prepared, iocb_ptrs)
```

`io_submit` 可能只接受前 N 个请求。代码把已接受的计入 inflight，未接受的请求
恢复 slot 并完成为 `kIOError`。

回收时：

```text
io_getevents
  -> event.data 得 slot
  -> requests_[slot] 得 request
  -> slot 回 ready_
  -> fill_request(request, event.res)
  -> coordinator.complete(request, status)
```

### 7.8 第七步：io_uring 提交和完成

`UringReader` 初始化时创建 ring，可选 `IORING_SETUP_SQPOLL`。提交时：

```text
ready_ 取 slot
  -> io_uring_get_sqe
  -> io_uring_prep_read
  -> user_data = slot + 1
  -> requests_[slot] = request
  -> io_uring_submit，直到已准备 SQE 全部提交
```

使用 `slot + 1` 是为了让 0 保留为无效 token。

回收时先 `wait_cqe` 或 `peek_cqe`，再：

```text
cqe.user_data -> slot
  -> requests_[slot]
  -> fill_request(request, cqe.res)
  -> io_uring_cqe_seen
  -> 继续 peek，批量清空当前 CQ
```

libaio 和 io_uring 最终都进入同一个 `fill_request + complete` 路径，因此业务
校验和生命周期语义保持一致。

### 7.9 第八步：解析并校验磁盘记录

`fill_request` 做以下检查：

1. completion result 必须覆盖完整逻辑记录。
2. 磁盘 `stored_size` 必须等于请求 size。
3. request 不能已经 canceled。
4. value-only 模式下，请求 size 必须等于 `12 + value_size`。
5. 解析 `SsdRecordHeader`。
6. `stored_fid` 必须等于 `expected_fid`。
7. 写回 modify_time 和 value。

其中 FID 校验是 V5 相比早期 V4 的重要增强。它把索引 alias 或地址错误从
“返回错误数据”变成可诊断的 `record_fid_mismatch`。

### 7.10 第九步：统一完成通知

`SsdIoCoordinator::complete` 的顺序是：

```text
采样记录延迟
  -> 若 canceled，强制 kIOError
  -> 执行 completion callback
  -> 清 callback
  -> release FID lock
  -> free bounce buffer
  -> release SsdValueFile shared_ptr
  -> status_ = status; ready_.store(true, release)
  -> outstanding--
```

等待方的 `ready_.load(acquire)` 与完成方的 release store 建立 happens-before，
因此看到 ready 后可以读取普通成员 `status_`。

请求持有 `shared_ptr<SsdValueFile>` 和 lock 是关键设计：文件可能已经被 GC 标记
删除，索引锁也可能从业务栈上移走，但只要 IO 未完成，它们就不会提前释放。

### 7.11 第十步：批量等待与结果处理

HybridShard 不会提交一个请求马上等待，而是先遍历 batch，把 SSD 请求都放到
`ssd_reads`；最后 `drain_ssd_reads()` 统一等待。这使同一 batch 中多个随机读能够
同时在设备上执行。

等待策略分两种：

- Promotion 请求调用 `wait()`，必须等真实完成。
- 临时读取调用 `wait_until_timeout(min(config_timeout, latency_threshold))`。超时
  后调用 `cancel()` 并返回 `kIOError`。

成功后更新 output/miss flag；失败时将 output 清零，并区分 timeout、普通 IO
错误和 FID mismatch 统计。

## 8. V5 写路径完整流程

### 8.1 为什么写路径需要 buffer

一条 value 通常远小于 4 KiB，而 `O_DIRECT` 写要求 buffer、offset、size 对齐。
如果每条记录单独落盘，就只能给每条记录补到整页，空间浪费非常大。

V5 的解决方案是：先把多条记录拼入一块对齐内存，再按完整页写 SSD。

### 8.2 append 的记录封装

业务侧先构造 payload：

```text
[fid:8][modify_time:4][value]
```

`SsdValueFile::append` 持有 `writer_mutex_`，调用 writer 后得到文件 offset，再
编码成 `UnifiedAddress::file(offset, ssd_index, value_size_index)`。

`SsdBufferedWriter::append` 在 payload 前再写一个 4 字节长度：

```text
[payload_size:4][payload]
```

### 8.3 小记录不跨页

当 record 小于 4 KiB 时，代码检查当前页剩余空间。如果记录会越过页尾，或者
结束位置刚好等于页尾（源码条件是 `>= page_end`），就把 buffer offset 推到下一页
再放记录。这样读取一条小记录最多读取一个 4 KiB page；代价是“本可刚好填满
当前页”的边界情况也会留下页尾 padding。

代价是页尾可能留下 padding，但随机读放大从跨页 8 KiB 降为单页 4 KiB。

### 8.4 buffer 满时 flush

默认 `writer_buffer_pages=32`，所以 writer buffer 默认是 128 KiB。append 导致
记录超出 buffer 时先 flush；文件空间则按 16 MiB 使用 `fallocate` 扩展。

flush size 为：

```text
align_up(buffer_offset, 4096)
```

因此提交给 `O_DIRECT` 的 write 总是整页。

### 8.5 AioWriter

`AioWriter`：

1. `posix_memalign` 分配对齐 buffer。
2. `io_queue_init(1)` 创建只有一个在途请求的 context。
3. flush 时 `io_prep_pwrite`。
4. `io_submit(..., 1)`。
5. 立即 `io_getevents(..., 1, 1)` 等待。
6. completion bytes 必须等于 flush size。

所以它使用了 libaio API，但当前写侧没有把多个 flush 并发在途。它的主要价值是
统一 Direct IO 实现，并为以后增加 pipeline 留出位置。

### 8.6 UringWriter

`UringWriter`：

1. 分配对齐 buffer。
2. 创建 depth=1 的 ring。
3. 用 `io_uring_register_buffers` 注册 buffer。
4. flush 时使用 `io_uring_prep_write_fixed`。
5. submit 一个 SQE。
6. 立即 wait 一个 CQE。
7. 校验 `cqe->res == flush_size`。

注册固定 buffer 可以减少每次 IO 的用户内存映射成本，但由于 queue depth 为 1
且提交后立即等待，当前实现没有发挥 io_uring 的批量和深队列能力。

### 8.7 尾页复用

这是写路径最精细的设计之一。假设实际写了 5000 字节：

```text
page 0: 4096 bytes，完整
page 1: 904 bytes 有效，剩余为 padding
flush : 实际向设备写 8192 bytes
```

flush 后不能直接把 buffer 清空并把 file offset 推到 8192，否则 page 1 剩余
3192 字节永远浪费。`preserve_tail_after_flush` 会：

1. 记住本次物理 flush 结束位置。
2. 找到最后一个逻辑非完整页的开始位置 4096。
3. 把其中 904 字节有效尾部移到 buffer 开头。
4. 下一次 append 从这 904 字节后继续。
5. 下一次 flush 重新写 page 1，内容包含旧 904 字节和新记录。

这是一种在内存里保持尾页镜像的 read-modify-write 优化：续写时不需要重新从
磁盘读尾页。对应修复提交是 2026-08-10 的 `2d11214f`。

### 8.8 flush、可见和持久化不是一回事

当前 V5 `SsdBufferedWriter::flush()` 会等待 write completion，但代码中没有
`fsync`。因此必须区分：

- **IO completion**：内核完成了 write 请求。
- **业务可见**：索引已经发布 SSD address，查询可能访问这条记录。
- **断电持久化**：设备缓存已经通过 fsync/fdatasync 等协议提交。

V5 在关键路径中通常先 `append + flush`，成功后才发布地址，所以避免查询读到尚未
完成的写；但它不是 V2 那种显式双 meta + fsync 的强 crash-consistency 协议。
如果要把这套框架移植给独立 `SsdBackend`，不能照搬 V5 的 flush 语义，必须保留
原有的“data/index 完成 -> fsync -> meta 提交 -> fsync”顺序。

## 9. Hybrid V2 的另一种设计

### 9.1 通用 IoRequest

V2 用一个结构统一 read/write/fsync：

```text
IoRequest
  op                 kRead / kWrite / kFsync
  priority           high / normal / low
  fd
  logical offset
  logical size
  caller buffer
  promise<Status>
  bounce buffer
  aligned offset/size
```

调用方在 submit 前取得 future，submit 只负责 enqueue，最终结果通过 future
交付。这个接口比 V5 的 read-specific request 更通用，更适合作为独立
`FileIoEngine` 的设计参考。

### 9.2 优先级队列

V2 为 high/normal/low 各维护一条 `folly::MPMCQueue`，dequeue 总是从高到低。
典型用途：

- foreground lookup read：高优先级。
- dirty flush：普通优先级。
- background GC：低优先级。

好处是在线请求不容易被后台大量 IO 淹没；风险是严格优先级可能让低优先级长期
饥饿，生产实现更适合加入 aging 或 weighted scheduling。

### 9.3 V2 read bounce

V2 与 V5 都把逻辑读扩大成 aligned span，但 V2 使用 `BounceBufferPool` 按 size
复用 buffer，而 V5 当前每次 request 都 `posix_memalign/free`。因此：

- V2 分配开销更低。
- V5 请求对象自包含、实现更直观。
- 如果移植到独立 SSD backend，应优先采用 pool，并增加容量上限和命中率指标。

### 9.4 V2 的 index/value 双 region writer

V2 文件布局把 index 区和 value 区分开，因此 writer 维护两个独立
`RegionState`：

```text
index_region: 当前 index 4 KiB block
value_region: 当前 value 4 KiB block
```

每追加一条记录：

1. Index 写入 index region。
2. value 写入 value region。
3. 任一区域填满 4 KiB，就独立提交一个 write request。
4. value 大于一页时可以连续发出多个完整页。

完整页提交时使用 `std::swap` 把 region buffer 交给 pending write，不发生 4 KiB
copy；尾部残页 commit 时必须保留原 buffer 给下次续写，因此复制一份 snapshot
提交。

writer 用 `in_flight_` 保存 `PendingBlock{aligned block, IoRequest, future}`，到达
上限后等待最老请求完成并回收 buffer。

### 9.5 V2 提交协议

V2 commit 顺序是：

```text
flush index residual
  -> flush value residual
  -> wait all write futures
  -> HybridFile::commit_to(next_slot)
```

`HybridFile` 的前 4 KiB 中保存两份 meta，分别位于不同 512B sector。
`commit_to` 的协议是：

```text
fsync data
  -> 修改 backup meta slot
  -> O_DIRECT 写完整 meta page
  -> fsync meta
  -> 内存中切换 effective slot
```

它只假设单个 512B sector 写入原子。即使 4 KiB meta page torn write，旧的
effective meta slot 仍保持字节不变，reload 可以选择有效版本。

V2 在 crash consistency 上比 V5 value log 更完整，也更接近独立
`SsdBackend` 的 `kv_count` 提交边界需求。

## 10. V2 与 V5 的设计对比

| 维度 | Hybrid V2 | Hybrid V5 |
|---|---|---|
| IO 接口 | 通用 read/write/fsync `IoRequest` | read coordinator 与 writer 分离 |
| 内核 engine | libaio | libaio 或 io_uring |
| 完成通知 | promise/future | atomic ready + callback + wait |
| 队列 | 三条优先级 MPMC queue | 一条共享 MPMC queue |
| 读对齐 | bounce pool | 每请求 posix_memalign bounce |
| 写布局 | index/value 双 region，整页写 | append-only record log，页 buffer |
| 写并发 | 多个 block 可 inflight | 单次 flush 一个请求并立即等待 |
| fsync | worker 同步 fsync + meta commit | value writer flush 不 fsync |
| 崩溃协议 | 双 meta、committed boundary | 依赖上层 generation/地址发布语义 |
| io_uring | 接口预留，当前 V2 实现只用 libaio | 已实现并可配置 |
| throttle | priority/backpressure | 延迟采样概率 throttle |

如果目标是给独立 `SsdBackend` 设计通用 File IO：

- 接口和提交协议更应参考 V2。
- io_uring 具体实现更应参考 V5。
- 请求/file/lock 生命周期应参考 V5。
- bounce pool 和多写请求在途应参考 V2。

## 11. 设计重点

### 11.1 逻辑请求与物理请求分离

上层只应描述“我要读 offset 的 size 字节到 target”，不应要求业务层理解
`O_DIRECT`。IO 层负责：

- align down/up。
- 分配 aligned bounce buffer。
- 提交物理请求。
- 从 bounce 中抽取逻辑结果。

这能避免 Direct IO 约束向整个存储系统扩散。

### 11.2 完成事件必须找得回原请求

异步完成顺序与提交顺序无关，需要稳定 token：

- libaio：`iocb.data = slot`，`event.data -> slot`。
- io_uring：`sqe.user_data = slot + 1`，`cqe.user_data -> slot`。

slot 对应 `requests_[slot]`，同时也是资源池槽位。completion 后才能把 slot 放回
ready queue。过早复用会让晚到的 completion 写错 request。

### 11.3 request 必须拥有依赖对象

请求至少要保活：

- 文件和 fd。
- bounce buffer。
- 目标内存或其 owner。
- 必要的索引锁。
- resident reservation。
- callback 捕获的 generation/address storage。

V5 用 `shared_ptr<SsdValueFile>`、`SlotLockGuard` 和 callback 来实现。仅保存裸 fd
和裸 buffer 指针不足以保证异步安全。

### 11.4 先批量 submit，再统一 wait

如果每次 `read_async` 后立刻 `wait`，异步接口会退化成同步。V5 在
`batch_get_generation` 中先填满 `ssd_reads`，遍历结束后再 drain，是吞吐收益的
必要条件。

### 11.5 正确处理 partial submit

`io_submit` 和 `io_uring_submit` 的返回值可能小于准备数量。正确处理必须：

- 已接受请求继续保持 inflight，等待真实 completion。
- 未接受请求重试或完成为错误。
- 每个请求恰好完成一次。
- inflight 计数只包含已被内核接受的请求。

### 11.6 shutdown 必须 drain

停止时不能直接 destroy context/ring。V2 和 V5 都采用：

```text
running=false
  -> notify workers
  -> worker 继续处理 pending 和自己的 inflight
  -> join
  -> release context/ring
```

否则 future/request 会永久等待，或内核仍引用已经释放的 buffer。

### 11.7 对齐和空间效率需要一起设计

Direct IO 并不只是给 `open` 增加 `O_DIRECT`。还需要：

- aligned buffer。
- aligned offset。
- aligned length。
- 页内 record packing。
- 尾页复用。
- 文件末尾对齐，避免 aligned read 超过 EOF。

V5 用 append log + tail-page reuse；V2 用 index/value region + residual block。
两种方式都在解决相同矛盾：设备要整页，业务 value 却很小。

### 11.8 IO 完成与业务提交分离

一个 write CQE 只说明该写请求完成，不等于：

- 索引已经发布。
- 事务已经提交。
- 数据已经断电持久。

上层必须定义提交边界。V2 是 `committed_kv_count`，独立 SSD backend 是
`kv_count`，V5 则主要依赖 append/flush 后再发布 UnifiedAddress。

## 12. 实现难点与现有风险

### 12.1 超时取消与 target buffer 复用竞态

这是 V5 当前代码明确承认的风险。临时读取超时后：

1. 业务线程调用 `cancel()`。
2. 不等待物理 IO completion 就返回。
3. thread-local buffer 可能被下一批请求复用。
4. 晚到的旧 IO 可能仍把数据写进同一片 buffer。

`fill_request` 在 memcpy 前检查 canceled，但检查和 memcpy 之间没有同步，所以仍有
竞态窗口。代码注释明确说明 late IO 允许覆盖复用后的 thread-buffer slice。

更稳妥的设计是让 request 强持有独立 buffer lease，物理 completion 后才回池；
timeout 只阻止 copy/publish，不允许目标存储提前复用。

### 12.2 V5 bounce buffer 每请求分配

V5 当前每个读在 `Reader::prepare` 中 `posix_memalign`，completion 时 `free`。
高 QPS 下 allocator 开销和内存碎片可能明显。V2 已有按 aligned span size 复用的
`BounceBufferPool`，应优先复用这个思路。

### 12.3 重复页读取

多个 value 可能位于同一 4 KiB 页，但当前每个 request 都分配一个 bounce 并提交
一次页读。对小 value 来说，会重复读同一页。

进一步优化需要在 enqueue 前按 `(fd, aligned_page)` 合并请求，完成后把同一页拆给
多个逻辑 request。难点是 fan-out completion、取消、不同 target 生命周期和公平性。

### 12.4 写侧并没有利用深队列

V5 `AioWriter` 和 `UringWriter` 都是 depth=1，flush 后立即等待。它解决了 Direct
IO 和接口选择，但没有让多个 page write 同时在途。

要提高写吞吐，需要至少双 buffer 或 buffer ring：

```text
buffer A 填满 -> submit A
业务继续填 buffer B
buffer B 填满 -> submit B
回收 A -> 再复用 A
```

这要求把 `file_offset`、buffer owner、错误传播和 flush barrier 都变成 per-request
状态。V2 的 `PendingBlock + future + in_flight_` 已经提供了参考。

### 12.5 严格优先级饥饿

V2 总是 high -> normal -> low。如果 foreground 请求持续饱和，GC 的 low queue
可能长期得不到调度，最后反过来造成空间压力。应考虑 weighted round-robin、aging
或为后台任务保留少量固定配额。

### 12.6 SQPOLL 运维成本

SQPOLL 可以减少 submit syscall，但会长期占 CPU，并可能需要额外权限或内核配置。
它必须通过压测证明收益，并暴露实际启用状态；不能只看配置为 true。

### 12.7 错误状态跨层传播

异步错误可能发生在 enqueue、prepare、partial submit、completion、record verify、
callback 或 flush。上层必须知道错误发生在哪一层。V5 后续增加了 expected/stored
FID 日志和 sticky background error，但通用 File IO 层仍应保留 errno、op、fd、
offset、length、engine 和阶段信息。

### 12.8 completion callback 的锁顺序

V5 promotion callback 在 request 仍持有 FID lock 时发布 resident address；
coordinator 在 callback 后才 reset lock。这保证“数据填好并发布地址”是一个受锁
保护的动作。改动 completion 顺序时必须避免：

- 先释放锁，另一个线程读到半初始化 resident record。
- callback 内重新获取相同锁造成自锁。
- callback 抛异常后资源没有清理。

### 12.9 析构中的 flush 错误被忽略

`AioWriter`、`UringWriter`、`SsdBufferedWriter` 的析构都会调用 `flush()`，但析构
无法把 `Status` 返回给调用方。正确业务路径必须显式调用 flush 并处理结果，不能
依赖析构 flush 保证数据成功落盘。

### 12.10 V5 读队列没有业务优先级

V5 所有 read 共用一条 MPMC queue。foreground get、promotion、GC clone 等请求
可能相互影响。V2 有 priority，但存在饥饿风险。独立 SSD backend 的实现应在两者
之间选择可控的加权优先级。

### 12.11 queue 发布与计数更新存在竞态窗口

V2 和 V5 都先执行 `blockingWrite(request)`，再递增 `pending_`；V5 还在发布后才
递增 `outstanding_`。队列一旦发布，消费者就可能立即读取请求，并先执行
`pending_.fetch_sub(1)`，甚至在极快完成时先执行 `outstanding_.fetch_sub(1)`。
如果生产者此时尚未完成对应的 `fetch_add`，无符号计数会暂时下溢成极大值。

这不只是指标不准：worker 的等待和退出条件也读取这些计数。生产者最终执行加法后
计数通常会重新归零，但竞态窗口内可能出现空队列忙轮询、错误的 pending/inflight
观测，shutdown 与并发 submit 时尤其难推理。对应代码是：

- V2 `async_io_coordinator.cc:102-108` 与 `:165-172`。
- V5 `ssd/async_io.cc:424-438` 与 `:441-469`。

更稳妥的做法是让“请求发布”和“可消费计数/信号”形成一个明确协议，例如先保留
计数再发布并在失败时回滚，或者使用与队列操作配套的 semaphore/event 作为唯一
调度真相；监控计数不应同时承担 worker 正确性条件。

## 13. 测试覆盖和验证证据

### 13.1 Hybrid V2

`tests/async_io_coordinator_test.cc` 覆盖：

- 未对齐读经过 bounce 后结果正确。
- 对齐写、fsync、未对齐读 round trip。
- 64 个并发请求全部完成。
- request completion 后可以 reset/reuse。
- 跨 4 KiB 页读取。
- 文件尾页读取。
- 参数校验。
- coordinator 析构时 drain 已入队请求。

提交说明记录 7 个测试通过；当前文件中可见后续扩展后的 8 个测试。

### 13.2 Hybrid V4/V5 路线

V4 SSD value file 测试覆盖：

- libaio round trip。
- io_uring round trip。
- 小记录不跨 4 KiB 页。
- flush 后复用尾页。
- 磁盘 length mismatch 返回 IO error。
- value-only read。
- request 保活 file 和 lock，完成后才释放。
- 拒绝来自错误 SSD index 的地址。

V5 backend 测试进一步覆盖：

- SSD record FID mismatch。
- 同 FID 并发 promotion 只发起一次读。
- batch get 先提交多个 promotion，再统一等待。
- get/put/eviction 并发。
- generation GC 与并发 put。

### 13.3 仍建议补的测试

- timeout 后 target buffer 不被晚到 IO 覆盖。
- bounce buffer pool 上限和复用正确性。
- 同页请求合并。
- io_uring SQ/CQ 接近满载。
- libaio/io_uring partial submit 和 errno 注入。
- worker 线程之间的负载均衡。
- shutdown 与并发 submit 的边界。
- writer 双 buffer、多 write inflight 和 flush barrier。
- write completion、fsync、地址发布之间的 crash point。
- SQPOLL 实际启用失败时的诊断/fallback。
- producer 发布请求与 pending/outstanding 计数更新之间的强制竞态测试。

## 14. 对独立 SsdBackend 的借鉴方式

不要直接复制某一个版本，应组合其优点：

```text
接口层
  借鉴 V2: 通用 IoRequest / priority / future / read-write-fsync

读实现
  借鉴 V5: 每 worker 独立 AioReader/UringReader，统一 completion
  借鉴 V2: BounceBufferPool
  新增     : 同页 read coalescing

写实现
  借鉴 V2: 双 region staging、PendingBlock、多 write inflight
  借鉴 V5: io_uring fixed buffer、尾页复用

生命周期
  借鉴 V5: request 强持有 file/lock/callback state
  修正     : timeout 后 buffer 直到物理 completion 才回池

提交协议
  保留独立 SSD: data/index completion -> fsync -> kv_count/meta -> fsync
  借鉴 V2    : 双 meta 或等价 torn-write 防护
```

推荐抽象：

```cpp
struct FileIoRequest {
  IoOp op;
  IoPriority priority;
  int fd;
  uint64_t offset;
  size_t size;
  void* buffer;
  std::shared_ptr<void> buffer_owner;
  std::shared_ptr<void> file_owner;
  uint64_t user_data;
};

class FileIoBatch {
 public:
  virtual Status wait(std::vector<FileIoResult>* results) = 0;
  virtual bool ready() const = 0;
  virtual void cancel() = 0;
};

class FileIoEngine {
 public:
  virtual std::unique_ptr<FileIoBatch> submit(
      std::span<const FileIoRequest> requests) = 0;
};
```

这里 `buffer_owner` 和 `file_owner` 是对现有实现最重要的增强：异步请求不能只靠
调用约定保活裸指针。

## 15. 性能优化优先级

按预期收益和风险，建议顺序如下：

1. 批量 submit、多请求同时 inflight。
2. bounce buffer 池化，消除每请求 malloc/free。
3. 按 file/page 合并随机读，减少重复 4 KiB IO。
4. 写侧双 buffer 或 buffer ring。
5. 指标化 queue wait、device latency、read amplification 和 direct hit。
6. registered buffers/files。
7. SQPOLL。

前四项解决的是架构级浪费；SQPOLL 解决的只是系统调用成本，通常不应最先做。

## 16. 阅读源码的推荐顺序

### 当前 V5

1. `storage/hybrid_v5/ssd/async_io.h`：先看对象和接口。
2. `storage/hybrid_v5/ssd/ssd_value_file.cc`：看 request 如何产生、文件如何打开。
3. `storage/hybrid_v5/ssd/async_io.cc:145-375`：看 libaio/io_uring Reader。
4. `async_io.cc:377-503`：看 queue、worker、completion。
5. `async_io.cc:549-789`：看 writer buffer 与两种写 engine。
6. `storage/hybrid_v5/hybrid_shard.cc:431-716`：看业务 batch 如何先 submit 后 wait。
7. `hybrid_shard.cc:1180-1300`：看 eviction 写 SSD 后再发布地址。
8. `storage/hybrid_v5/hybrid_backend.cc:213-421`：看 coordinator/file/shard 的组装。

### V2 对照

1. `storage/hybrid_v2/io_coordinator.h`。
2. `storage/hybrid_v2/async_io_coordinator.{h,cc}`。
3. `storage/hybrid_v2/hybrid_file_writer.{h,cc}`。
4. `storage/hybrid_v2/hybrid_file.{h,cc}`。
5. `tests/async_io_coordinator_test.cc`。

### 查看历史版本

```bash
git show 625d7961 -- store/embedding/storage/hybrid_v2
git show f6b5a53a:store/embedding/storage/hybrid_v3/ssd/async_io.cc
git show 47b18e82:store/embedding/storage/hybrid_v4/ssd/async_io.cc
git show 73f7ce9a:store/embedding/storage/hybrid_v5/ssd/async_io.cc
```

## 17. 总结

Hybrid 高级 IO 的核心不是某个单独的系统调用，而是以下部分共同组成的框架：

```text
业务 batch
  + 请求对象和生命周期
  + 有界生产者消费者队列
  + 每 worker 独立内核 IO context/ring
  + O_DIRECT 对齐和 bounce/staging buffer
  + completion token 到原请求的映射
  + callback/future/ready 完成通知
  + 索引锁和 resident promotion
  + 错误、超时、限流、shutdown drain
  + 明确的业务提交与持久化边界
```

libaio 和 liburing 只是其中“向内核提交并回收 IO”的一层。真正困难的是：如何
在异步完成、乱序返回和超时情况下，仍然保证 buffer、file、lock、索引和提交边界
全部正确。V2 在通用接口、buffer pool、写 pipeline 和持久化协议上更完整；V5 在
双 engine、业务整合、请求保活、promotion 和诊断上更成熟。给独立 SSD backend
实现高级 IO 时，应组合两者，而不是机械复制任意一个版本。
