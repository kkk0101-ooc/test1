# HDFS 下载提速项目总结

> 整理日期：2026-09-23  
> 目标仓库：`git@code.byted.org:data-arch/next_rec_lib.git`  
> 核心代码范围：`store/embedding/synchro`  
> 主要成果分支：`origin/modify4-main-integration`  
> 最终审计提交：`79578e95e700efc349d38594adaa2ead528bcb01`

## 1. 项目摘要

本项目面向 Local PS / TensorStore 从 HDFS 恢复本地 SSD checkpoint 时启动耗时较长的问题，对原有串行下载链路进行了系统性优化。工作并不止于“增加几个下载线程”，而是围绕吞吐、传输量、正确性、故障恢复、兼容性和可验证性完成了一套端到端方案：

1. 将 manifest 中的 checkpoint 文件从串行下载改造成可配置的文件级并行下载。
2. 引入逐文件 zstd 流式压缩与解压，在不产生本地压缩中间文件的前提下降低 HDFS 传输量。
3. 引入 staging、全量成功后统一发布、失败回滚和中断恢复机制，保证并发恢复不会暴露半成品。
4. 增加首字节、无进度和总耗时三类超时，并实现可控重试、指数退避和并发任务联动取消。
5. 根据实际传输字节数进行大文件优先调度，降低长尾文件拖慢整体恢复的问题。
6. 保留旧 manifest 和旧调用方兼容性，将优化实现与基线实现隔离，并通过 `impl=parallel` 显式选择。
7. 建立独立 benchmark、故障注入测试和真实 HDFS A/B/C 对照方法，使性能收益和正确性都可以复现。
8. 进一步研究并实现 native HDFS 数据面原型，通过一次 restore 复用一个 HDFS 连接，减少每文件拉起 Hadoop CLI/JVM 的成本。

已有真实 checkpoint 记录显示：36 个大文件的原始数据为 51.981 GB，逐文件 zstd 后为 40.303 GB，HDFS 传输量下降 22.47%；在相同文件级并发条件下，raw restore 三轮中位数为 252.893 秒，zstd restore 三轮中位数为 165.494 秒，恢复耗时进一步下降约 34.56%，相当于约 1.53 倍加速。

需要特别说明：现有记录没有保存“原始串行版本与并行 raw 版本”的最终实测中位数，因此不能仅凭现存材料量化纯并发优化的倍数。上述 1.53 倍是“并发 raw”与“并发 + zstd”的对比结果。

## 2. 研究背景

### 2.1 业务场景

TensorStore 会把内存及 SSD 中的 embedding 数据以 checkpoint 文件形式备份到 HDFS。在实例启动、迁移或故障恢复时，系统需要读取远端 manifest，把其中引用的 `.kv` 文件下载到本地 SSD，然后调用各 backend 的 `reload()` 重建索引。

恢复链路位于服务真正可用之前，因此 HDFS 下载耗时会直接进入实例启动时间。checkpoint 越大，服务扩缩容、故障拉起和版本发布受到的影响越明显。

其逻辑链路为：

```text
TensorStore 启动
    -> Synchro::restore()
    -> 读取最新 manifest
    -> 下载 manifest 引用的全部 checkpoint 对象
    -> 将文件发布到本地正式目录
    -> SnapshotBackend::reload()
    -> 重建 SSD 索引并开始服务
```

### 2.2 原始实现的性能瓶颈

基线版本在 `HdfsSynchro::restore_impl()` 中按 manifest 顺序逐文件执行：

```cpp
for (size_t i = 0; i < entries.size(); ++i) {
    const auto& e = entries[i];
    const std::string remote =
        p_.remote_base + "/" + e.rel + "." + std::to_string(e.version);
    const std::string local =
        mapper_.pick_prefix_round_robin() + "/" + e.rel;

    run_hadoop_checked({"-get", remote, local});
}
```

这一实现存在三个主要问题：

- **下载完全串行**：总下载时间近似等于所有文件下载耗时之和，无法利用多磁盘、多 DataNode 和节点网络带宽。
- **传输原始字节**：网络带宽成为瓶颈时，CPU 和本地盘仍有余量，但每个字节都必须从 HDFS 传输。
- **故障缺少细粒度治理**：单个 Hadoop 子进程卡住会拖住整个启动；简单并发后又会引入半文件、子进程泄漏、错误传播和中断恢复问题。

真实 checkpoint 的文件分布进一步说明了问题性质：

- 文件数：36。
- 单文件最小约 276 MiB。
- 单文件最大约 4 GiB。
- 原始总量：51.981 GB。
- HDFS 单流读取约 20 MB/s。

因此瓶颈不是“小文件过多”，而是多个大对象被单流、串行地搬运。适合采用“文件级并行 + 减少传输字节”的组合方案。

### 2.3 设计目标

本工作的目标可以概括为四点：

- **更快**：并行利用远端和本地 IO，并通过压缩减少网络传输量。
- **正确**：任何失败时都不能让 backend 读取部分恢复的 checkpoint。
- **兼容**：不强迫 `next_rec_serving` 改造；旧 raw manifest、旧配置和默认实现继续可用。
- **可验证**：有独立 benchmark、可观测日志、故障注入和 A/B/C 对照方法。

## 3. 技术方案总览

最终方案把恢复拆成“发现、计划、传输、发布、加载”五个阶段：

```text
最新 manifest
    |
    v
解析对象、codec、raw_size、compressed_size
    |
    v
构造 DownloadTask + largest-first 排序
    |
    v
N 个 worker 并行下载
    |
    +-- raw  : Hadoop 输出 -> staging 文件
    |
    +-- zstd : Hadoop 输出 -> 流式解压 -> staging 文件
    |
    +-- 每个 attempt：超时、重试、指数退避、取消
    |
    v
所有文件全部成功？
    |
    +-- 否 -> 终止其他下载、删除本地恢复结果、返回 kIOError
    |
    +-- 是 -> staging rename 到正式路径
                 -> backend reload
                 -> 清理 staging
```

方案的核心不是把 `-get` 放进线程池，而是建立了完整的事务边界：下载阶段只写 staging；全部文件成功后才发布；发布或 reload 任一步失败都回滚本地结果。

## 4. 方案演进与个人贡献

### 4.1 修改一：文件级并行恢复

首个核心提交为：

```text
994c522  embedding: parallelize HDFS restore downloads
```

这一阶段完成：

- 引入 `restore_download_concurrency`，取值范围限制为 `[1, 64]`。
- 把 manifest entry 转成独立 `DownloadTask`。
- 使用原子游标向多个 worker 分发任务。
- 使用 `.hdfs_restore_staging` 隔离未完成下载。
- 全部任务成功后才将 staging 文件 rename 到正式路径。
- 任一任务失败时停止继续取任务，保留第一个异常并统一回滚。
- 启动时检测上次中断留下的 staging，先清空本地状态再恢复。
- 用同一把 operation mutex 串行化 backup 与 restore。
- 补充并发成功、并发失败和中断恢复测试。

相比基线，该提交修改 5 个文件，新增 413 行、删除 56 行，其中核心实现位于 `hdfs_synchro.{h,cc}`。

### 4.2 修改二：逐文件 zstd 流式传输

核心提交为：

```text
48e31a8  embedding: add zstd HDFS checkpoints
f22852f  embedding: expose standalone HDFS restore testing
84144ea  build: use BPT zstd dependency
c293ccb  build: package HDFS restore benchmark
```

这一阶段解决网络传输字节过多的问题：

- 每个 `.kv` 文件独立压缩，继续保留文件级并行能力。
- backup 时用 libzstd 流式读取本地 `.kv`，直接写入 `hadoop fs -put -` 的 stdin。
- restore 时用 `hadoop fs -cat` 读取远端对象，边接收边解压到 staging 文件。
- 不在本地生成 `.zst` 中间文件，避免额外磁盘空间和一次完整落盘。
- 对 zstd frame 完整性、尾随数据和解压后 raw size 做严格校验。
- 本地 `.kv` 格式不变，恢复后仍由原有 `SsdFile::open/reload` 读取。
- 提供独立 `hdfs_restore_benchmark`，不依赖 serving 启动即可做真实 HDFS 对照实验。

逐文件方案没有选择“整个 shard 打包”，原因是 checkpoint 已经由 36 个大文件组成。整体打包会失去文件级并发，还会把单次失败的重传粒度扩大到整个 shard。

### 4.3 原生 HDFS client 研究与原型

相关提交为：

```text
43b22cf  embedding: add native HDFS client probe
97c6ded  embedding: package native HDFS probe runtime
254fc46  build: require native HDFS runtime for probe package
5165e50  embedding: add native HDFS restore client
631f3a6  build: allow SCM packaging without native HDFS runtime
```

该方向针对的是 Hadoop CLI 数据面的固定开销：基线/并行 CLI 模式每个对象都需要启动一个 Hadoop 进程，通常还伴随 JVM 初始化、认证和连接建立。原型实现改为：

- 每次 restore 创建一个 `NativeHdfsClient`。
- 一个 client 持有一个共享 `hdfsFS` 连接。
- 多个下载 worker 各自打开自己的 `hdfsFile`，共享连接并行读取。
- 支持 raw 和 zstd 数据对象的流式消费。
- manifest 列举、manifest 读取、backup 和 GC 仍走 CLI，先只替换大流量数据面。
- 记录 `connect_count`、`open_count`、`open_ms`、`first_byte_ms`、`read_ms`、`close_ms` 和 `total_ms`。
- native 失败时整次 restore 失败并清理，不在同一次恢复中静默降级到 CLI，避免语义和测量失真。

该实现位于 `origin/embedding-zstd-hdfs-checkpoints`，不属于最后的 `origin/modify4-main-integration` 集成点，应作为独立的研究/原型成果看待。

### 4.4 修改四：可靠性加固与长尾调度

核心提交为：

```text
fadd4a9  embedding: harden and prioritize HDFS restore
de9dc42  benchmark: reject disappearing restore samples
```

这一阶段把“正常情况下跑得快”提升为“异常情况下可控”：

- 三类 deadline：首字节超时、无进度超时、单次 attempt 总超时。
- 每文件独立重试，默认额外重试 2 次，最大允许 5 次。
- 重试采用指数退避，并封顶 60 秒。
- 只重试远端传输类临时错误；本地 IO 错误、zstd 损坏和大小不匹配直接失败。
- 每个 attempt 使用独立临时文件，失败后只删除本次 attempt。
- 一个文件最终失败后，通过原子取消标记通知其他 worker。
- Hadoop CLI 以独立进程组运行；取消或超时后先发 `SIGTERM`，宽限 2 秒后发 `SIGKILL`，并回收 leader，避免遗留 JVM/辅助进程。
- 以非阻塞 pipe + `poll` 驱动读取，正确处理 `EINTR`、`EAGAIN`、EOF 和 `POLLHUP`。
- 默认 largest-first 调度，优先启动预计传输字节最大的文件，以降低尾部拖延。
- manifest v3 增加 `compressed_size`，使压缩对象也能按真实传输大小排序。

### 4.5 与主线安全集成

核心提交为：

```text
95e6dd7  embedding: integrate HDFS restore optimizations
a65f3b3  embedding: isolate parallel HDFS synchro
79578e9  embedding: select HDFS synchro implementation by name
```

为了降低上线风险，没有直接替换旧实现，而是：

- 保留 `synchro/hdfs/` 作为原始 baseline。
- 将优化实现放入 `synchro/hdfs-parallel/`。
- 在 `Synchro::Config` 中增加 `impl`，默认值仍为 `default`。
- 注册 `(hdfs, parallel)` 和 `(file, parallel)` 两个命名实现。
- 只有显式设置 `config.impl = "parallel"` 才启用优化实现。
- baseline 和 parallel 同时编入 `tensor_store_lib`，便于灰度、对照和回滚。

这一步解决了优化代码如何进入主线的问题：新能力可用，但既有调用方和默认行为不被悄悄改变。

## 5. 核心代码解析

以下代码片段根据 `origin/modify4-main-integration@79578e9` 提炼，省略了日志和次要错误处理。

### 5.1 参数与保护边界

```cpp
struct Params {
    size_t restore_download_concurrency = 1;
    CheckpointCompression checkpoint_compression =
        CheckpointCompression::kNone;
    int zstd_compression_level = 1;
    int checkpoint_manifest_version = 2;

    uint64_t restore_download_first_byte_timeout_ms = 90000;
    uint64_t restore_download_idle_timeout_ms = 120000;
    uint64_t restore_download_total_timeout_ms = 1800000;
    size_t restore_download_max_retries = 2;
    uint64_t restore_download_retry_backoff_ms = 1000;
    RestoreSchedule restore_schedule = RestoreSchedule::kLargestFirst;
};
```

这里不是无限制开放并发和重试：并发度最大为 64，额外重试最多 5 次，单项 timeout 最大为 24 小时，退避最大为 60 秒。参数在构造阶段完成严格解析，拒绝负数、尾随字符和越界值。

配置优先级为：

```text
非空环境变量 > Synchro::Config.extra > 库默认值
```

主要环境变量包括：

```text
NEXT_REC_HDFS_RESTORE_DOWNLOAD_CONCURRENCY
NEXT_REC_HDFS_CHECKPOINT_COMPRESSION
NEXT_REC_HDFS_ZSTD_COMPRESSION_LEVEL
NEXT_REC_HDFS_RESTORE_DOWNLOAD_FIRST_BYTE_TIMEOUT_MS
NEXT_REC_HDFS_RESTORE_DOWNLOAD_IDLE_TIMEOUT_MS
NEXT_REC_HDFS_RESTORE_DOWNLOAD_TOTAL_TIMEOUT_MS
NEXT_REC_HDFS_RESTORE_DOWNLOAD_MAX_RETRIES
NEXT_REC_HDFS_RESTORE_DOWNLOAD_RETRY_BACKOFF_MS
NEXT_REC_HDFS_RESTORE_SCHEDULE
NEXT_REC_HDFS_CHECKPOINT_MANIFEST_VERSION
```

环境变量覆盖使旧 serving 无需增加 gflag 或修改构造链路，就能在库内进行实验；未设置时继续沿用配置和默认值。

### 5.2 下载任务化与 largest-first 调度

```cpp
struct DownloadTask {
    size_t index;
    std::string rel;
    uint64_t version;
    std::string remote;
    std::string final_local;
    std::string staging_local;
    CheckpointCompression codec;
    uint64_t expected_raw_size;
    uint64_t expected_transfer_size;
};

if (p_.restore_schedule == RestoreSchedule::kLargestFirst) {
    std::stable_sort(tasks.begin(), tasks.end(),
        [](const DownloadTask& lhs, const DownloadTask& rhs) {
            return lhs.expected_transfer_size >
                   rhs.expected_transfer_size;
        });
}

const size_t worker_count =
    std::min(p_.restore_download_concurrency, tasks.size());
```

调度使用稳定排序：

- manifest v3 使用精确 `compressed_size`。
- manifest v2 没有压缩后大小，只能退化为 `raw_size` 估算。
- manifest v1 没有大小信息，所有值为 0，稳定排序会保持原 manifest 顺序。

这样既优化新格式，也保证老格式行为可解释。

### 5.3 无锁任务领取和首错传播

```cpp
std::atomic<size_t> next_task{0};
std::atomic<size_t> completed_tasks{0};
std::atomic<size_t> total_attempts{0};
std::atomic<bool> failed{false};
std::mutex result_mu;
std::exception_ptr first_error;

const auto worker = [&]() {
    while (!failed.load(std::memory_order_acquire)) {
        const size_t task_index =
            next_task.fetch_add(1, std::memory_order_relaxed);
        if (task_index >= tasks.size()) return;

        try {
            // download one file with retry
        } catch (...) {
            const bool first_failure =
                !failed.exchange(true, std::memory_order_acq_rel);
            if (first_failure) {
                std::lock_guard<std::mutex> lk(result_mu);
                first_error = std::current_exception();
            }
            return;
        }
    }
};
```

任务索引用 atomic 分配，不需要一个中心任务队列及其锁。`failed` 是全局取消信号；只有第一个失败线程记录异常，其余线程尽快停止，主线程 join 后统一处理错误。

### 5.4 每文件 attempt、重试与退避

```cpp
for (size_t attempt_index = 0;
     attempt_index <= p_.restore_download_max_retries;
     ++attempt_index) {
    const std::string attempt_local =
        task.staging_local + ".attempt-" +
        std::to_string(attempt_index + 1);

    try {
        bytes = download_cli(task.remote, attempt_local, task.codec,
                             task.expected_raw_size, &failed);
        fs::rename(attempt_local, task.staging_local);
        break;
    } catch (const DownloadFailure& e) {
        fs::remove(attempt_local);
        const bool retry =
            e.retryable() &&
            attempt_index < p_.restore_download_max_retries &&
            !failed.load(std::memory_order_acquire);
        if (!retry) throw;
        sleep_for_retry(retry_backoff_ms(
            p_.restore_download_retry_backoff_ms, attempt_index), &failed);
    }
}
```

一个重要细节是“只重试可能恢复的错误”：

- HDFS 远端超时、读取错误、子进程异常退出：可重试。
- zstd frame 损坏、尾随数据、raw size 不匹配：不可重试。
- 本地文件创建或写入失败、部署/exec 失败：不可重试。

这避免了对确定性损坏对象进行无意义的重复下载。

### 5.5 三段式超时

```cpp
std::string expired_reason(TimePoint now) const {
    if (total_timeout_ms != 0 &&
        elapsed_ms(started, now) >= total_timeout_ms) {
        return "total timeout";
    }
    if (!saw_first_byte && !eof && first_byte_timeout_ms != 0 &&
        elapsed_ms(started, now) >= first_byte_timeout_ms) {
        return "first-byte timeout";
    }
    if ((saw_first_byte || eof) && idle_timeout_ms != 0 &&
        elapsed_ms(last_progress, now) >= idle_timeout_ms) {
        return "idle timeout";
    }
    return {};
}
```

三种超时分别识别三类故障：

- **first-byte timeout**：连接、认证、定位 DataNode 或首包阶段卡住。
- **idle timeout**：已经开始下载，但中途长时间没有任何新字节。
- **total timeout**：持续有少量进度，但整体速度异常慢，避免永不触发 idle timeout。

计时使用 `steady_clock`，不受系统时间回拨影响。读循环先 drain 已到达的数据，再判断 deadline，防止数据恰好在 poll 边界到达时被误判超时。

### 5.6 Hadoop 子进程的可控生命周期

下载不再通过一个不可控的阻塞调用完成，而是由 `DownloadProcess` 封装：

```cpp
// 关键点：原子设置 CLOEXEC，避免并发 fork/exec 时其他子进程继承 pipe。
pipe2(output_pipe, O_CLOEXEC);
pipe2(errpipe, O_CLOEXEC);

// 子进程成为独立进程组 leader。
setpgid(0, 0);
dup2(output_pipe[1], STDOUT_FILENO);
execv(hadoop_bin.c_str(), argv.data());
```

取消与析构时：

```cpp
kill(-pid_, SIGTERM);   // 终止整个 Hadoop/JVM 进程组
kill(pid_, SIGTERM);    // 极早 setup 失败时的兜底

// 宽限 2 秒，仍未退出则强杀并 waitpid 回收。
kill(-pid_, SIGKILL);
kill(pid_, SIGKILL);
waitpid(pid_, &status, 0);
```

这里专门处理了一个容易被忽略的工程问题：`hadoop` CLI 可能再拉起 JVM 或辅助进程，只杀父进程会留下后代。通过进程组、`waitid(WNOWAIT)` 和最终 `waitpid`，既防止进程泄漏，也避免 pid/pgid 在清理窗口中被复用。

### 5.7 流式 zstd：压缩即上传，下载即解压

backup 数据流：

```text
local .kv fd
    -> ZSTD_compressStream(level=1)
    -> pipe
    -> hadoop fs -put - <remote_tmp>
    -> hadoop fs -mv <remote_tmp> <remote_final>
```

restore 数据流：

```text
hadoop fs -cat <remote.zst>
    -> nonblocking pipe
    -> ZSTD_decompressStream
    -> .attempt-N
    -> staging
    -> final .kv
```

核心校验包括：

```cpp
if (zstd_frame_done && in.pos != in.size) {
    throw DownloadFailure("trailing data after zstd frame", false);
}
if (!zstd_frame_done || last_zstd_result != 0) {
    throw DownloadFailure("truncated zstd stream", false);
}
if (result.local_bytes != expected_raw_size) {
    throw DownloadFailure("restored raw size mismatch", false);
}
```

选择 level 1 的依据是：样本解压速度约 542.3–2107.6 MB/s，明显高于约 20 MB/s 的 HDFS 单流读取速度。此时用 CPU 换网络是有利的，而且流式实现不会引入一份完整压缩文件的本地空间。

### 5.8 staging 与统一提交

所有下载首先进入：

```text
<local_prefix>/.hdfs_restore_staging/<relative_path>
```

只有所有 worker 都成功后，主线程才逐项执行：

```cpp
for (const auto& task : tasks) {
    fs::create_directories(fs::path(task.final_local).parent_path());
    fs::rename(task.staging_local, task.final_local);
}

for (const auto& backend : backends_) {
    backend->reload();
}
cleanup_staging();
```

任一阶段失败都会执行 `mapper_.delete_all()`，使下一次启动从空状态重新恢复。启动时若发现 staging 目录残留，也把它视为上次恢复中断的证据，先清理本地再重试。

这套语义保证 backend 永远不会在并行下载尚未完成时加载一半新文件、一半旧文件。

### 5.9 显式选择优化实现

```cpp
Synchro::Config config;
config.remote_root = "hdfs://cluster/path";
config.impl = "parallel";
```

注册代码为：

```cpp
REGISTER_SYNCHRO_BACKEND_IMPL(
    hdfs, parallel,
    ::next_rec::store::embedding::hdfs_parallel::HdfsSynchro);
REGISTER_SYNCHRO_BACKEND_IMPL(
    file, parallel,
    ::next_rec::store::embedding::hdfs_parallel::HdfsSynchro);
```

`file://` 注册用于通过 Hadoop LocalFileSystem 做测试，不需要真实 HDFS daemon。

## 6. 攻克的关键难点

### 6.1 难点一：并发提速与恢复原子性冲突

最直接的并发实现是多个线程同时把文件写到正式目录，但这种做法一旦某个文件失败，目录里就会同时存在新文件、旧文件和半文件，`reload()` 无法判断哪些文件属于一次完整恢复。

解决方法是把恢复定义成两阶段过程：

1. **prepare**：所有 worker 只写 staging/attempt 文件。
2. **commit**：全部传输成功后，由主线程统一 rename 到正式路径，再 reload。

失败时清空本地前缀；重启时发现 staging 残留也从空状态重来。这个设计用本地文件系统 rename 构成清晰的发布边界，把性能优化和正确性解耦。

### 6.2 难点二：并发 CLI 下的 fd 继承与假 EOF

多个 worker 同时 `fork/exec` 时，如果 pipe 的写端被另一个无关子进程继承，即使当前下载进程已经结束，父线程也可能一直等不到 EOF。

解决方法是使用 `pipe2(..., O_CLOEXEC)`，在 pipe 创建时原子设置 close-on-exec，消除“先 pipe、后 fcntl”之间的竞态窗口。只有当前子进程显式映射到 stdout 的 fd 会跨 exec 保留。

### 6.3 难点三：超时后不能只退出线程

如果线程抛异常但 Hadoop/JVM 还在运行，会继续占用网络、CPU、fd，甚至继续写 pipe。并发越高，泄漏越严重。

解决方法是把每个下载作为独立进程组管理，在 RAII 析构路径中执行：

```text
SIGTERM 整个进程组
    -> 最多等待 2 秒
    -> SIGKILL 整个进程组
    -> waitpid 回收 leader
```

同时用 `waitid(..., WNOWAIT)` 保留 exited leader，避免清理后代之前 pid/pgid 被系统复用。

### 6.4 难点四：超时定义必须覆盖不同卡死模式

只有总超时会误杀正常的大文件；只有 idle 超时无法处理持续龟速；只有首包超时无法处理传输中断。因此拆分为首字节、idle 和 total 三个独立 deadline，并允许值为 0 时关闭指定约束。

### 6.5 难点五：重试不能掩盖确定性数据损坏

如果所有错误都重试，损坏的 zstd 对象会被重复下载多次，延长启动时间且掩盖根因。实现中用 `DownloadFailure(retryable)` 显式分类：远端瞬时故障可重试，格式损坏、本地 IO 和部署错误 fail-fast。

### 6.6 难点六：并行任务存在长尾

按 manifest 顺序分配任务时，如果最大的文件最后才开始，其他 worker 即使早已空闲，整体仍要等待这个大文件。

解决方法是 largest-first。manifest v3记录 `compressed_size` 后，可按真实远端字节排序；旧 v2 回退到 raw size，v1 保持原顺序。这样优化没有破坏历史格式兼容性。

### 6.7 难点七：压缩格式升级与回滚

直接修改原有 manifest 会导致旧二进制无法识别新对象。最终采用自描述、版本化格式：

```text
v1/raw:
#hdfs-synchro-manifest v1 backup_epoch=...
<rel> <version>

v2/zstd:
#hdfs-synchro-manifest v2 backup_epoch=...
<rel> <version> zstd <raw_size>

v3/zstd:
#hdfs-synchro-manifest v3 backup_epoch=...
<rel> <version> zstd <raw_size> <compressed_size>
```

新程序能够读取 v1、v2 和 v3；写格式可配置为 v2 或 v3。v2 保留回滚能力，v3提供精确调度信息。

### 6.8 难点八：不修改 serving 的前提下验证与灰度

为了控制影响范围，本工作将改动限制在 `next_rec_lib/store/embedding`：

- 通过环境变量覆盖参数，旧 serving 不需要新增 gflag。
- 增加独立 benchmark，绕开模型元信息、RPC 和资源注册等启动噪声。
- 将 parallel 实现与 baseline 分目录保留。
- 通过 `(scheme, impl)` 注册表显式选型，默认仍使用旧实现。

## 7. 实验设计与结果

### 7.1 对照组

历史实验设计了三个使用相同 serving 版本、只替换 `next_rec_lib` 的 SDP：

| 组别 | next_rec_lib | checkpoint | 并发 | 验证目的 |
| --- | --- | --- | ---: | --- |
| A baseline | `1a7bf562...` | raw v1 | 1 | 原始串行基线 |
| B modify1 | `994c522...` | raw v1 | 4 | 隔离验证文件并发收益 |
| C modify2 | `84144ea...` | zstd v2 | 4 | 验证并发基础上的压缩收益 |

三个版本使用同一测试壳，交错执行以降低 HDFS 集群时变负载带来的偏差，并检查：

- `status=0`。
- `local_files`、`local_bytes` 一致。
- `reloaded_files == local_files`。
- zstd 的 `remote_bytes < restored_bytes`。
- 最终 `.kv` checksum 摘要一致。

### 7.2 已记录的真实结果

真实 checkpoint 数据：

| 指标 | raw | zstd | 变化 |
| --- | ---: | ---: | ---: |
| HDFS 对象总量 | 51.981 GB | 40.303 GB | -22.47% |
| 三轮 restore 中位数 | 252.893 s | 165.494 s | -34.56% |
| 相对加速 | 1.00x | 1.53x | +52.81% |
| 按恢复后原始数据量估算的有效吞吐 | 205.55 MB/s | 314.10 MB/s | +52.81% |

其中 raw 与 zstd 都是在保留文件级并发的实验上下文中比较，因此这组数据隔离的是压缩带来的进一步收益。zstd 远端实际传输吞吐按 40.303 GB / 165.494 s 估算约为 243.53 MB/s；恢复后原始数据的有效吞吐更高，是因为网络只传输了压缩字节。

### 7.3 为什么 zstd 能带来净收益

实测解压速度为 542.3–2107.6 MB/s，而 HDFS 单流约为 20 MB/s。解压能力显著高于网络读取能力，所以：

```text
节省的 HDFS 传输时间 > 新增的 CPU 解压时间
```

再加上文件级并行，CPU 解压和多个远端流可以重叠执行，最终把 22.47% 的传输量下降转化为 34.56% 的恢复耗时下降。

### 7.4 当前证据边界

现有仓库材料记录了 B/C 方向的压缩收益，但没有留下 A/B 最终统计结果，因此本文不编造“并发相对串行提升多少倍”。如需形成完整结论，应使用现成 benchmark 在同一集群、同一 checkpoint 上重新执行 A/B/C 交错测试，并报告 median、p90 和 HDFS warning 数量。

## 8. 测试与质量保障

最终 `hdfs-parallel` 测试文件在审计快照中包含 43 个测试用例，registry 测试另有 4 个。重点覆盖：

- raw backup/restore round trip。
- 并行 restore round trip。
- zstd backup + parallel restore round trip。
- zstd 对象损坏、frame 截断、尾随数据和 raw size 不匹配。
- 任一并发下载失败后清理本地文件。
- 中断恢复留下 staging 后的重试。
- backend reload 失败后的回滚。
- 重复 manifest relative path 拒绝。
- 参数与环境变量优先级、边界值和非法格式。
- 首字节超时后重试成功。
- zstd 下载中途 idle timeout。
- 持续有进度但触发 total timeout。
- 重试耗尽后清理 attempt 文件。
- 损坏 zstd 对象不重试。
- 一个任务失败后取消其他 inflight 下载。
- v1 保持 manifest 顺序。
- v2 按 raw size 降序。
- v3 按 compressed size 降序。
- `impl=default` 与 `impl=parallel` 的注册和选择。

独立 benchmark 会通过 `SsdFile::open()` 打开每个恢复文件，从而校验 SSD 文件元数据和 CRC，而不仅仅是检查文件是否存在。它输出：

```text
status
local_files / local_bytes
reloaded_files
elapsed_ms
effective_MBps
compression / concurrency
timeouts / retries / schedule / manifest_version
```

这使测试同时覆盖 manifest 解析、真实 HDFS 下载、并发、流式解压、staging/rename 以及 SSD 文件可加载性。

## 9. 工程价值

### 9.1 性能价值

- 文件级并行打破串行耗时求和模型，利用多个 HDFS 数据流和本地磁盘。
- zstd 减少 22.47% 的远端传输字节。
- 已记录的并发 raw 到并发 zstd 恢复耗时下降 34.56%。
- largest-first 减少大文件排在尾部造成的 worker 空转。
- native client 原型进一步探索了复用连接、避免重复 Hadoop CLI/JVM 启动的空间。

### 9.2 稳定性价值

- staging + 统一发布避免半恢复状态。
- 超时、重试和取消避免单个坏连接无限拖住实例启动。
- 进程组治理避免 Hadoop/JVM 子进程泄漏。
- 明确区分可重试传输错误与不可重试数据损坏。
- 失败日志可定位到文件、attempt、首字节、传输字节和耗时阶段。

### 9.3 可演进价值

- baseline 与 parallel 并存，支持灰度和快速回退。
- manifest 版本化兼容历史对象。
- 配置集中在 `Synchro::Config.extra` 和环境变量，无需侵入 serving。
- benchmark 和 fake Hadoop 故障注入为后续优化提供了可重复实验基础。
- native client 将控制面与数据面拆分，为后续完全移除 per-file CLI 开销提供了路径。

## 10. 代码与分支索引

### 10.1 最终集成实现

远程分支：

```text
origin/modify4-main-integration
HEAD = 79578e95e700efc349d38594adaa2ead528bcb01
```

主要文件：

```text
store/embedding/synchro/hdfs-parallel/README.md
store/embedding/synchro/hdfs-parallel/hdfs_synchro.h
store/embedding/synchro/hdfs-parallel/hdfs_synchro.cc
store/embedding/synchro/hdfs-parallel/tests/hdfs_synchro_test.cc
store/embedding/synchro/hdfs-parallel/tests/synchro_registry_test.cc
store/embedding/synchro/hdfs-parallel/tools/hdfs_restore_benchmark.cc
store/embedding/synchro/synchro.h
store/embedding/synchro/synchro.cc
store/embedding/BUILD
build.sh
```

查看方式：

```bash
cd /data00/home/yeziqi.831/xperf_wksp/next_rec_lib
git show origin/modify4-main-integration:store/embedding/synchro/hdfs-parallel/hdfs_synchro.cc
```

### 10.2 修改四独立分支

```text
origin/modify4-hdfs
HEAD = de9dc42d20b7fee3ca240188e5b83a682f2e423d
```

该分支保留了可靠性加固和 benchmark 演进过程，也包含实验方案文档：

```text
store/embedding/修改2.md
```

### 10.3 native HDFS 原型分支

```text
origin/embedding-zstd-hdfs-checkpoints
HEAD = 631f3a6601d09a8bb2f77f4abd41964f41ea5153
```

主要文件：

```text
store/embedding/synchro/hdfs-parallel/native_hdfs_client.h
store/embedding/synchro/hdfs-parallel/native_hdfs_client.cc
store/embedding/synchro/hdfs-parallel/tests/native_hdfs_client_test.cc
store/embedding/synchro/hdfs-parallel/tests/native_hdfs_restore_test.cc
store/embedding/synchro/hdfs-parallel/tools/hdfs_native_client_probe.cc
```

### 10.4 当前本地 checkout 状态

当前本地 `next_rec_lib` checkout 为：

```text
branch: yeziqi/ssd-failed-keys-log
HEAD:   d817979
```

该 checkout 中没有 `synchro/hdfs-parallel/` 目录，只能看到未提速的 baseline：

```text
store/embedding/synchro/hdfs/hdfs_synchro.{h,cc}
```

因此阅读 HDFS 提速代码时，应使用上述远程分支，不能以当前工作树是否存在文件来判断成果是否存在。

## 11. 关键提交时间线

| 日期 | Commit | 内容 |
| --- | --- | --- |
| 2026-08-04 | `994c522` | 文件级并行下载、staging、失败回滚、中断恢复 |
| 2026-08-05 | `48e31a8` | 逐文件 zstd 流式 checkpoint |
| 2026-08-06 | `f22852f` | 独立 HDFS restore benchmark |
| 2026-08-06 | `84144ea` | 使用 BPT zstd 依赖 |
| 2026-08-06 | `c293ccb` | benchmark 打包 |
| 2026-08-11 | `134d2bb` | 将 parallel HDFS 实现独立成目录/目标 |
| 2026-08-17 | `43b22cf` | native HDFS client probe |
| 2026-08-17 | `97c6ded` | 打包 native HDFS runtime |
| 2026-08-20 | `5165e50` | native HDFS restore 数据面 |
| 2026-08-27 | `fadd4a9` | 超时、重试、取消和 largest-first |
| 2026-08-27 | `de9dc42` | benchmark 拒绝恢复过程中消失的样本 |
| 2026-08-28 | `95e6dd7` | 将 HDFS restore 优化集成到主线演进分支 |
| 2026-08-28 | `a65f3b3` | baseline/parallel 实现隔离 |
| 2026-08-28 | `79578e9` | 通过 `impl` 显式选择实现 |

## 12. 总结

这项工作的核心成果可以概括为：把 Local PS 的 HDFS 恢复从“串行、全量原始字节、不可治理的 CLI 调用”，演进为“文件级并行、可选流式压缩、可超时重试、可联动取消、具备事务式本地发布语义、兼容旧格式且可以独立压测”的完整恢复系统。

其中最有价值的部分不仅是吞吐提升，也包括为性能优化补齐了生产级边界：并发失败时不暴露半成品、超时后不遗留 Hadoop/JVM 子进程、损坏对象不盲目重试、旧调用方默认行为不改变、历史 manifest 仍然可读，并通过测试与 benchmark 建立可复现证据。
