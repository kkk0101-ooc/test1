# Embedding KV Store

定长 value 的内存 + SSD 分层 KV 存储。key = `fid: uint64`，value 是
固定字节数的 buffer，每条附带 `modify_time: uint64`（Unix epoch 秒，
同一 fid 单调不减由调用方保证）。

对外入口：[`tensor_store.h`](tensor_store.h) 的 `TensorStore`，提供
`insert_batch` / `lookup_batch` 两个业务接口（**二级指针**，外层下标 = 第几个
value size）。

`TensorStore` 内部持有 **N 条独立链**，每条链 = 一个 value size 的完整
`[Memory, SSD...]` 分层，各自独立 evict / compact / agg_index / 资源预算；
共用一个 Compactor 与一个 Synchro。本文 §1~§4 以**单条链**为视角描述分层 /
backend / compact 机制（对每条链同构生效），多链组合见 §5.1。

## 1. 整体架构

```
                 ┌───────────────┐
  insert_batch ─►│   Level0      │  ◄── 写入入口 (Memory backend)
                 └──────┬────────┘
                        │ evict 翻转
                        ▼
   ┌──────────────────────────────────────────────────────────────────┐
   │   Memory (Level)  ─►  SSD (Level)  ─►  ...                       │
   │       │                  │                                       │
   │       └─batch_get────────┴─batch_get──── ... ◄── lookup_batch 链 │
   └──────────────────────────────────────────────────────────────────┘
                        ▲
                        │ get_compact_reader / writer
                 ┌──────┴────────┐
                 │   Compactor   │  ◄── 后台单线程协调器
                 └───────────────┘
```

整个存储被压平为统一的 `Level` 抽象。第 0 层（Memory）实现 `Level0`
（即 `Level` + `batch_put`）作为写入入口；其余层只实现 `Level`。compact
路径上的数据搬运通过 `BlockReader` / `BlockWriter` 迭代器对完成，对
backend 内部 layout 完全不暴露。

## 2. 设计原则

- **两种 compact 信号**：
  - `low_valid_ratio`：本层失效条目占比过高 → 回收无效数据，典型做法
    是层内 GC（Reader/Writer 都在本层）。
  - `high_space_usage`：本层占用空间过大 → 外推到下一层，典型做法是
    层间下推（Reader 在本层，Writer 在下一层）。
  Reader 由 `get_compact_reader(CompactType)` 创建，让选块策略和
  触发信号对应起来。Writer 不需要知道 type，行为只是"在所属层 append
  新数据 + commit 后可见"。
- **下推不做合并**：层间下推 = 把上层 Block 数据原样写到下层。同
  fid 不取最新、不去重；下层 backend 内部自然完成覆盖。
- **层内 GC 做过滤**：丢弃整块全失效 / 全 TTL 过期的 Block。
- **全 hash 索引**：每层 `agg_index : fid → (block, slot)`，lookup 是
  O(1) 的 `unordered_map` 查询，没有 fid range invariant，不需要二分。
- **接口对外不暴露 offset / Block layout**：搬运统一 `BlockReader::
  batch_get` + `BlockWriter::batch_put`。
- **compact 全局单线程**：协调器循环每轮挑一个动作，避免破坏接口的
  "compaction 单线程"约定，简化各 backend 内部锁推理。
- **无 manifest**：崩溃恢复靠各 backend 自带 invariant + "下次 compact
  自然收敛"。提交边界用文件内 `kv_count` 标记；超出 kv_count 的尾部字节
  视为未提交，重启 load 时不可见、被后续写入覆盖。
- **错误分层**：业务路径返回 `Status`；结构性损坏（CRC 失败、文件被
  截断等）抛异常。

## 3. 抽象接口

抽象都在 [`storage/`](storage/) 下，没有独立的 cc_library，作为头文件
被各 backend / 顶层引用：

- [`status.h`](status.h) `Status`：业务错误码（`kOk` / `kInvalidArgument`
  / `kIOError` / `kNoSpace` / `kNotFound`）。
- [`types.h`](types.h) `Index{fid, modify_time}`：跨接口 + 磁盘共用，
  16 字节紧凑布局。
- [`storage/level.h`](storage/level.h) `Level` / `BlockReader` /
  `BlockWriter` / `CompactType`：
  - `batch_get(n, fids, values, miss_flags)` 业务查询，`miss_flags` 双
    向（入参 = 是否还要查；出参 = 本层是否仍 miss）。
  - `low_valid_ratio() / high_space_usage()`：协调器查询的两个 compact
    触发信号。
  - `get_compact_reader(CompactType) / get_compact_writer()`：获取
    一个 compact 路径的 Reader / Writer。Reader 析构 = abort（源数据保
    留），commit = 让所读条目从本层失效。Writer 析构 = abort（丢弃尚
    未 commit 的数据），commit = 让本次写入的条目对 lookup 可见。
    全局至多各一个，由协调器单线程串行化保证。`CompactType` 与
    `low_valid_ratio` / `high_space_usage` 一一对应，传给 Reader 作
    为选块依据；Writer 不需要 type。
- [`storage/level0.h`](storage/level0.h) `Level0`：在 `Level` 之上扩展
  `batch_put`，作为业务写入入口。`batch_put` 返回 `kOk` / `kNoSpace`，
  分别对应 "正常" / "evict 未排空再次写满"。
- [`storage/level_factory.h`](storage/level_factory.h) `LevelConfig` /
  `LevelRegistry` / `REGISTER_LEVEL_BACKEND` 宏：通用的层配置结构 +
  按 name 创建的工厂注册表。`LevelConfig` 是各 backend 字段的并集；
  每个 backend 在自己的 `.cc` 末尾通过 `REGISTER_LEVEL_BACKEND(name,
  Klass)` 注册，并提供静态 `create_from_config(const LevelConfig&)`
  把通用配置映射到 backend 自己的 `Config` 上。工厂自身不 include
  任何具体 backend 头文件。

## 4. Backend 实现

### 4.1 MemoryBackend（Memory 层）

[`storage/memory/memory_backend.{h,cc}`](storage/memory/memory_backend.h)。
实现 `Level0`（即 `Level` + `batch_put`）。

数据结构：`active_` + `evicted_` 两个 `unordered_map<fid, Slot>`，容量
上限作用于单个 buffer。翻转策略：

- 写入新 fid 后若 `active_.size() == capacity_` 且 `evicted_` 为空，
  整体 move 到 `evicted_`（双 buffer 翻转）。
- 写入新 fid 前若 `active_.size() == capacity_`（说明上一轮翻不动），
  返回 `kNoSpace`，已写入条目不回滚。
- 不变量：`active_.size() <= capacity_` 始终成立。
- modify_time 倒退或相等：丢弃 + 日志，不算错误。

`get_compact_reader()` 返回的 `MemoryReader` 构造时一次性把 `evicted_`
拍平拷贝到内部 buffer，不持锁；commit 时上写锁清空 `evicted_`。
`get_compact_writer()` 抛 `std::logic_error`：Memory 是最上层，不接收下推。

### 4.2 SsdBackend（SSD 层）

[`storage/ssd/`](storage/ssd/) 下按职责切分：

```
SsdFile          ── 单 block 物理文件：meta 校验 + 字节级 append / 批量读 / 提交边界推进
SsdBackend       ── 多个 SsdFile + agg_index_ + Reader/Writer
SsdGcReader      ── compact 读端（层内 GC：选低比例块 + 过滤 + 逐 slot 读）
SsdPushDownReader── compact 读端（层间下推：按空间选块 + 零过滤 + 批量读）
SsdWriter        ── compact 写端（层内 GC / 下推共用一份）
```

**核心模型：提交边界 = kv_count。** 每个 SsdFile 磁盘 layout
`FileMeta | IndexArea | DataArea`，`ftruncate` 一次性占位。`[0, kv_count)`
是已提交、对 lookup 可见的有效前缀。写入分成正交的两步：

- **落字节**（`batch_append`）：把 value/index 写进 `kv_count` 之后的
  slot，*不* 推进 `kv_count`、*不* fsync。
- **推边界**（`commit_to`）：fsync 数据 → 改 meta 的 kv_count + crc →
  fsync meta。只有这一步让新条目可见。

未推进 kv_count 的尾部字节对 lookup 不可见，崩溃或 abort 后等价没写过，
会被下次 append 覆盖。`kv_count == max_kv_count` 即 sealed（写满 = sealed，
无独立 seal 标志）。

**unsealed 文件可见 + 至多一个。** SSD 层可同时存在多个 sealed 文件与
*最多一个* unsealed 文件。unsealed 由当前 writer 持有续写，其已提交前缀
照常可见。覆盖序 = `(文件 seq, 文件内 slot)` 字典序：跨文件 seq 大者胜，
同文件内后写的 slot 胜。

**SsdBackend 状态与不变量：**
- `blocks_`（`vector<shared_ptr<SsdFile>>`，按 seq 升序）+ `agg_index_`
  （`fid → {SsdFile*, slot}`，裸指针由 blocks_ 的 shared_ptr 保活）。
- *不变量*：unsealed 文件 seq 最大、恒在 `blocks_` 末尾。writer 找/续写
  unsealed、backend 判断文件是否已登记，都只需看 `blocks_.back()`。
- 多目录 round-robin，文件名 `{seq}.kv`，seq 跨目录单调递增。
- `reload()`：扫目录 → 按 seq 排序 → 逆向重建 agg_index（seq/slot 大者先，
  fid 首现即最新版）→ 全失效的 sealed 文件直接删；unsealed 文件全部保留
  （含 kv_count==0 的空文件）→ 末尾一次性初始化 `sealed_bytes_` /
  `low_ratio_count_` 信号量（只统计存活 sealed 文件）。**构造函数不再
  自动调用 `reload()`**：load 路径统一由 synchro 在 TensorStore 构造序中
  显式触发（见 §5.1 / §5.3）；直接 new backend 后须自行调 `reload()`。
- compact 信号聚合量 `sealed_bytes_` / `low_ratio_count_` 只统计 sealed
  文件：load 末尾一次性初始化，运行期由 add_index / remove_index 增量维护。
- `high_space_usage` 有两类空间触发：
  - `layer_max_bytes_capacity`：本 backend 的 sealed 总字节超过层级软预算。
  - `fs_min_free_bytes`：任一 SSD 目录所在文件系统的
    `statvfs.f_bavail * statvfs.f_frsize` 低于低水位阈值。`0` 表示关闭。
    多个目录落在同一文件系统时按设备号去重；若本 backend 在低水位文件
    系统上没有可释放的 sealed block，则不触发，避免 compactor 空转。

**索引变更集中在 backend 单点**（统一锁推理）。两个内部接口：
- `add_index(file, n, indicies)`：writer commit 用。先 `commit_to` 推边界，
  新文件首次出现则登记进 `blocks_`，再把这批 slot 并入 agg_index（覆盖旧
  版本时旧属主 `valid_count--`），最后按"是否跨成 sealed"维护信号量。
- `remove_index(file)`：reader commit 用。整文件下线，清掉 agg_index 中仍
  指向它的 entry（含被 TTL 过滤、未被重写的残留——否则会悬垂），回收信号
  量，从 `blocks_` 移除并 mark_for_unlink。

**SsdGcReader**（层内 GC 路，对应 `kLowValidRatio`）：选**低有效比例**的
sealed block，即 `valid_count < invalid_ratio_threshold * kv_count`
（`is_low_ratio`，纯看有效条数占比，不看 TTL）。选块只取 sealed，*不选*
活跃 unsealed（满足下推/抢占模型对 reader 的约束）。batch_get 逐 slot 吐出
有效条目，过滤两类：被新版覆盖（agg_index 不再指向本 slot）、TTL 过期
（读时按 modify_time 算）。commit 对每个 picked 块调 `remove_index`。

**SsdPushDownReader**（层间下推路，对应 `kHighSpaceUsage`）：从最旧
（seq 最小）的 sealed block 起依次选。按层级预算触发时，选到本层预计释放
字节足够使 sealed 总字节回到 `layer_max_bytes_capacity` 以下；按
`fs_min_free_bytes` 触发时，只从低水位文件系统对应目录里的 sealed block
释放，直到预计释放量补足低水位缺口；同样只取 sealed。与 GC 路相反，
**不做任何过滤**（见 §2「下推不做合并」）：选中块的 `[0, kv_count)` 全部
slot 原样吐出，同 fid 去重 / 覆盖由下层 backend append 时自然完成；因 slot
连续，用 `SsdFile::batch_read` 按 kBatchSize 整段批量读（index 段 + value
段各一次 pread），比逐 slot 读更快。commit 与 GC 路一致，对每个 picked 块调
`remove_index`。

**SsdWriter**（层内 GC 与下推共用一份）：构造时复用末尾 unsealed 文件，
否则懒分配。batch_put 往当前文件 append，写满即 `add_index` 让该文件落定
并新建续写；commit 把尾部未满文件的 pending 条目 `add_index`。abort
（析构）为 no-op：未登记的 append 因 kv_count 未推进自然不可见。

崩溃语义：
- unsealed 尾部未提交字节因 kv_count 未推进而不可见，load 后被覆盖。
- "新文件已落盘但 reader.commit 未跑完" → 旧 block 仍在，重启 load 后 seq
  大的新 block 覆盖 agg_index，旧 block 全失效，下次 `low_valid_ratio`
  compact 自然回收。

### 4.3 Hybrid V2 Backend

[`storage/hybrid_v2/`](storage/hybrid_v2/) 是当前 hybrid 实现：单个
`Level0` facade 内按 fid 分 shard，每个 shard 独立管理 resident value、
Direct IO `.skv` 文件与后台 maintenance 状态。后台由
`HybridV2Compactor` 调度 shard-parallel 的 flush、失效位置回收、SSD GC
与 stale eviction。

内存压力检测继续复用
[`compactor/hybrid/numa_memory.{h,cc}`](compactor/hybrid/numa_memory.h)，
stale 淘汰目标计算继续复用
[`compactor/hybrid/stale_eviction.{h,cc}`](compactor/hybrid/stale_eviction.h)。
两者是 V2 的公共 helper，不属于已删除的 Hybrid V1 实现。

### 4.4 Hybrid V5 Backend

[`storage/hybrid_v5/`](storage/hybrid_v5/) 是当前 `TensorStore` facade
使用的 variable-size 实现。它保留 V4 DoubleHash、FID log 和 SSD generation
模型，把 resident memory 替换为每 shard 固定配额的 mixed-size block pool：

- `resident_quota_bytes` 是全局 resident byte quota；先向下换算为整 block，
  再平均分给 shard，余数不重分配。
- `resident_block_size` 默认 16 KiB，normal 模式要求至少 4 KiB 且为 2 的
  幂，THP 模式要求至少 2 MiB 且为 2 的幂。
- 每 shard 有固定 `append_lane_count_per_shard` 条 append lane，lane 通过
  TLS 稳定选取，但 block 不归线程私有。
- resident record 是无 padding 的
  `[fid:8][backing_ssd_address:8][modify_time:4][value]`；SSD record 是
  `[fid:8][modify_time:4][value]`，读取时校验 record FID 与查询 FID 一致；
  FID append log 仍作为 rehash 和 generation GC 的完整枚举来源。
- block 用一个 64-bit atomic 同时编码 acquire/release counter 和
  `Free/Active/Sealed/Evicting` 状态。get/put 在首级 FID 锁内 acquire block；
  acquire 对齐 RocksDB Fixed HyperClockCache，先乐观 `fetch_add` 再根据旧
  state 判断引用是否有效；CLOCK 只淘汰 cold sealed block。
- clean resident record 直接回退到已有 SSD address；dirty record 在不持
  FID 锁时写 SSD，再按 expected address 二次发布。
- eviction 进入 `Evicting` 后不可回退；SSD 错误设置 backend 级 sticky
  `background_error`，失败 block 永久隔离且不重试、不回收、不复用。该状态
  后续可用于把数据库切换为只读。
- generation GC 从 FID log 枚举，将保留值全部写入新 SSD generation，不复制
  旧 resident working set；并发 put 继续走 dual-write/cutover 协议。
- 兼容事件继续使用既有 `hybrid_v4.*` 指标名和 `kind=hybrid_v4` 标签。

## 5. 顶层组合

### 5.1 TensorStore

[`tensor_store.{h,cc}`](tensor_store.h)。**内部持有 N 条独立链**（每条链 =
一个 value size），把多 value size 的 facade 收进 `TensorStore` 内部。
`levels_` 类型为
`vector<vector<shared_ptr<Level>>>`：外层下标 i 对应 `value_sizes[i]`，内层
是该 size 的完整一条链（`[0]` = Level0 写入入口，`[1..]` = 可选下层）。每条链
各自独立：独立 value_size / agg_index / 资源预算 / evict / compact。单层
resident memory 模式不启动 compactor；多层模式仍按 `[Level0, SSD...]` 分层
compact。单层定长不变量不破坏，`Level` 等抽象接口签名不变。

逐链校验：`levels` 模板非空、每条链 `levels_[i][0]` 创建出来后必须可
`dynamic_cast<Level0*>`（即写入入口）；`value_sizes` 非空且每个 > 0。

`TensorStore::Config` 形如：

```cpp
struct Config {
    std::vector<size_t> value_sizes;  // 各 > 0；下标 i = 第 i 个 size，N = size()
    uint64_t ttl_seconds;             // 全局 TTL
    std::vector<LevelConfig> levels;  // 共享模板，非空；N 条链各复用一份
    size_t   shard = 0;               // 当前 kv store 的分片号（默认 0）
    Synchro::Config synchro;          // 备份/恢复；remote_root 空 = reload_only://
};
```

构造时（逐链建链，共享 `levels` 模板）：
1. 校验 `value_sizes` 非空且每个 > 0、`levels` 非空。
2. 对 `i = 0..N-1`：深拷贝 `levels` 模板，每层 `value_size` 覆写为
   `value_sizes[i]`（`ttl_seconds` 回填，调用方非零值优先）；**落盘层的
   `dirs` 在共享模板之上追加 `/<shard>/<value_size_idx>` 子目录**（Memory
   层 dirs 为空，跳过），使分片与 size 都进入相对路径并物理隔离。逐层
   `LevelRegistry::create(filled)` push 到 `levels_[i]`。
3. 逐链 `dynamic_cast<Level0*>(levels_[i][0].get())` 仅做类型校验。
4. `dynamic_pointer_cast<SnapshotBackend>` 把**所有链**实现了 SnapshotBackend
   的 level 拍平收集（与 `levels_` 共享引用计数；Memory 得空跳过），交给
   **单个** synchro。
5. `SynchroRegistry::create(synchro_cfg, backends)` 建 synchro（`remote_root`
   为空时默认 `reload_only://`），随后 `synchro_->restore(kPullIfEmpty)`
   统一完成 load（远端空 / reload_only 时 pull 为 no-op，仅 reload 本地）。
6. `make_compactor(compactor_kind, levels_, compactor_poll_interval)`
   （接二维链）创建 compactor——**必须
   在 restore 之后**，否则会在半建索引上跑 compact。工厂只按
   `compactor_kind` 创建实现，不检查或改写 levels；具体 compactor 构造函数
   自行校验 levels 是否匹配。默认 kind 为 `kPreemptive`，Hybrid V2 显式
   选择 `kHybridV2`；`compactor_poll_interval` 命名通用，当前由
   `HybridV2Compactor` 使用，<=0 时沿用其默认值。TensorStore 构造路径不
   分叉，仍统一注入 evict notify 回调。

`insert_batch` / `lookup_batch` 是**二级指针** API（外层下标 = 第几个 value
size，长度隐含 = N）：

```cpp
Status insert_batch(const size_t* n, const Index** indicies,
                    const uint8_t** values, Status* statuses);
Status lookup_batch(const size_t* n, const uint64_t** fids,
                    uint8_t** values, uint8_t** miss_flags, Status* statuses);
```

- 业务并发由 TensorStore 统一调度。所有非空 chain 平铺到进程级共享 get /
  put executor（各 16 线程）；实现 `PartitionedBackend` 的 level 继续展开为
  `(chain, partition)` 任务，普通 backend 每层一个任务。partition 方法必须
  同步执行，不得再提交到同一业务 executor 后等待。
- put 可以把所有 chain / partition 一次提交；get 的不同 chain 并行，但同一
  chain 仍按 level 顺序推进。当前 level 的最后一个 partition 完成后异步调度
  下一 level，worker 不等待其他 worker，因此单 worker executor 也不会因
  fan-in barrier 死锁。
- 结果写进各自 `statuses[i]`；`n[i] == 0` 跳过该链并置 `kOk`。
- 函数**返回值**只表示编排层：分发前外层指针为空 → `kInvalidArgument`；否则
  恒 `kOk`（单链业务失败如 `kNoSpace` 体现在 `statuses[i]`，**不影响**其他链、
  不回滚）。
- `insert_batch` 走 `static_cast<Level0*>(levels_[i][0].get())->batch_put`。
- `lookup_batch` 沿 `levels_[i]` 逐层 `batch_get`，全命中提前退出。
  **不重置 `miss_flags`**：尊重调用方传入的双向语义（非 0 = true，0 = false）——
  非 0 = 该条仍需查询，0 = 调用方（如上层缓存）已命中、跳过本条且其 value 不被
  触碰。调用方负责初始化 `miss_flags`。

`backup` / `restore` 透传到 `synchro_`，供外部手动触发。

析构顺序：`compactor_` 先析构（join 线程） → `synchro_` → `levels_`。
成员声明序为 `value_sizes_` → `levels_` → `synchro_` → `compactor_`，析构反向
即满足上序。`synchro_` 持有的 SnapshotBackend 与 `levels_` 共享引用计数，析构
期间 `levels_` 仍有效。

### 5.2 Compactor

[`compactor/`](compactor/)。`Compactor` 是后台 compact 协调器的**抽象基类**
（[`compactor/compactor.h`](compactor/compactor.h)，纯接口 + `notify(chain_idx)`
虚钩子 + `CompactorKind` 枚举 + `make_compactor(kind, levels)` 工厂）。具体
调度策略由实现类承载，按职责切目录：

```
compactor/compactor.{h,cc}       ── 抽象基类 + CompactorKind + make_compactor 工厂
compactor/hybrid/                ── V2 共用的 NUMA 内存检测 + stale 淘汰预测
compactor/hybrid_v2/             ── Hybrid V2 shard-parallel maintenance
compactor/polling/               ── 纯轮询实现（PollingCompactor）
compactor/preemptive/            ── 抢占式实现（PreemptiveCompactor，默认）
```

`make_compactor` 是普通工厂函数（不走字符串注册表）：compactor 同一时刻只
用一个实例，由 `TensorStore::Config::compactor_kind` 选择（默认
`kPreemptive`）。工厂只做 `switch(kind)` 并创建对应实现；levels 兼容性由
Polling / Preemptive / HybridV2Compactor 各自构造时校验：Polling 与
Preemptive 要求每条 chain 恰好两层，不检查具体 backend 类型；
HybridV2Compactor 要求每条 chain 恰好一个 Hybrid V2 backend。单层 resident
memory 显式搭配 `kEmpty`，Hybrid V2 显式搭配 `kHybridV2`。基类提供
`virtual void notify(size_t chain_idx)` 默认空实现：Empty/PollingCompactor
不重写（前者无动作，后者靠定时轮询），PreemptiveCompactor 重写做 cv
唤醒。

两个实现共享同一套**每条链动作优先级**（`pick_one_action_in_chain`）：
1. `chain[0]->high_space_usage()` —— Memory 有 evict（最紧急，阻塞 put），
   下推到 `chain[1]`。
2. 落盘层 `chain[k]->high_space_usage()`（`k = 1..m-1`）：非末层下推到
   `chain[k+1]`；末层无下层可推，reader 接空 writer 丢弃旧 sealed block。
3. 任一层 `chain[k]->low_valid_ratio()` —— 层内回收。

跨层下推 / 末级丢弃 / 层内 GC 的搬运统一：reader 一直读到读完，每批写到
writer；最后 **writer.commit() 先 / reader.commit() 后**（顺序硬约束，否则
源条目已失效而下层 commit 失败 → 数据丢；末级丢弃时 writer 是 no-op）。

**PollingCompactor**（[`compactor/polling/`](compactor/polling/)）：后台
**单线程、单实例**。**纯轮询**：sleep 10 秒醒来一次，每轮**外层 for-each 链、
内层按上述优先级**挑动作执行，把所有可执行动作做完再 sleep。sleep 分片 100ms
以便 `stopping_` 设置后能快速退出 join。所有动作都是不可抢占的 drain。

**PreemptiveCompactor**（[`compactor/preemptive/`](compactor/preemptive/)，
**默认**）：在轮询骨架上加两点增强，目标是让 Memory 翻转产生的 evict **尽快**
被搬到 SSD，避免 `insert_batch` 因双 buffer 翻不动而返回 `kNoSpace`。

- **cv 唤醒**：主循环用 `cv_.wait_for(kPollInterval, pred)`（`pred = notified_
  || stopping_`）替代分片 sleep。`MemoryBackend` 翻转产生 evict 时经
  `Level0::set_evict_notify_cb` 注入的回调调 `notify(chain_idx)`，设
  `notified_` 并 `cv_.notify_one()`，compactor 立刻醒来下推，不再死等
  kPollInterval。cb 由 `TensorStore` 逐链注入、闭包绑定链下标（Level0 接口
  不感知多链）；析构序为先对所有链 Memory `set_evict_notify_cb(nullptr)` 断链、
  再析构 compactor（join 线程），避免回调 fire 到悬空 compactor。
- **drain 抢占点**：`in_level_gc(Lk)` 与 `push_down(Lk→Lk+1, k≥1)` 的 drain
  循环里，每次 `reader_cur->batch_get` **之前**遍历所有链检查
  `chain[0]->high_space_usage()`；紧急链 == 被抢占动作所在链（chainX）→ 同链
  **splice**；紧急链是另一条 chainY → 跨链独立 `push_down(chainY.L0→L1)`。
  `push_down(L0→L1)` 自身**不设**抢占点（静态判据：源层为 level 0 不抢占，
  避免 splice 递归）。

**同链 splice（七步）**：被抢占动作的 writer（W1）与 splice 要用的 W_mem 同在
chainX 的 level 1、争同一个 writer 名额，必须腾挪：`W1.commit()` → 释放 W1 →
`W_mem = L1.get_compact_writer()` + `r_mem = L0.get_compact_reader()` → r_mem
drain 到 W_mem → `W_mem.commit()` → `r_mem.commit()`（清空 L0 evicted_）→
释放 W_mem → 重开 `W2 = L1.get_compact_writer()` 交回被抢占动作续写。覆盖序由
(文件 seq, 文件内 slot) 字典序保证 P1<P2<P3；被新版覆盖的过滤由 SSD GC reader
查 agg_index 是否仍指向本 slot 天然满足。失败时 W_mem/r_mem 析构 abort（未
commit 不可见、evicted_ 不变），中止被抢占动作交回主循环（W1 已 commit 的部分
是合法部分进度）。

**跨链抢占**：chainY 的 r_mem/W_mem 与 chainX 的 reader_cur/W1 分处不同 backend、
writer 名额互不争用，直接在 chainY 上独立跑一次普通 `push_down(L0→L1)`，**不碰**
chainX 的 W1/reader_cur，无覆盖序约束、无过滤约束。失败仅影响 chainY，留待重试。

`push_down` 永远在**同一条链相邻层**之间，不跨链（跨链抢占也只是各自链内
push_down）。

TODO：
- 跨 size 公平性：单线程顺序轮询所有链，某条链 compact 量大时可能拖慢其他链的
  evict 排空；N 为个位数时可忽略，v1 先轮询。
- 抢占点遍历所有链的开销在 N 较大时可优化为只扫 `notify(chain_idx)` 累积的
  紧急链集合（当前全量遍历，N 为个位数可忽略）。
- 三层及以上（`push_down(Lk→Lk+1, k≥1)`）的抢占目前无两层实例，作为通用机制
  储备；其对被抢占 reader 的影响与同链 splice 同构，三层起生效。

### 5.3 Synchro（备份 / 恢复）

[`synchro/`](synchro/)。把本地 SSD `.kv` 文件备份到远端、故障后拉回并
`reload()` 重建索引，可由外部手动调 `backup` / `restore` 触发；配置了真实远端
（`hdfs` / `file` scheme）且 `min_backup_interval_sec > 0` 时，`HdfsSynchro`
额外起一条**自发定时备份线程**（见下方"HdfsSynchro 要点"）。**备份是辅助功能**：
正确性不依赖它，它失效也不影响正常读写。

- **契约**（[`synchro/snapshot.h`](synchro/snapshot.h)）：`SnapshotFile`
  （`path()` / `fd()` / `content_version()`，存活期间所代表底层文件保活、
  不被 unlink）、`SnapshotBackend`（`make_snapshot()` 产 point-in-time 快照
  + `reload()` 重建索引）。`SsdFile` / `SsdBackend` 分别实现这两个契约。
  `content_version()` 是**语义中立的内容版本号**：只要文件对外可见内容变化
  就严格增大、否则不变。契约里**不泄露** SSD 语义（`SsdFile` 用提交边界
  `kv_count` 实现之，但那是实现细节）。synchro 用它做差量。
- **接口 + 工厂**（[`synchro/synchro.h`](synchro/synchro.h)）：`Synchro`
  纯接口（`backup` / `restore(LoadPolicy)` / `start()`）+ `Config`（`remote_root`
  + 本地 `prefixes` + `extra` 通用 KV 扩展字段——各实现约定自己的 key，未知
  实现忽略之，仿 `LevelConfig` "字段并集"思路但更松散）。`start()` 默认 no-op，
  由 `TensorStore` 在 store 完全就绪（restore 完成、compactor 起好、evict 回调
  注入）后调用一次，用于启动实现的后台工作（如 `HdfsSynchro` 自发定时备份）；
  `ReloadOnlySynchro` 不重写（无远端、不起线程）。`SynchroRegistry`
  仿 `LevelRegistry`，按 `remote_root` 的 URI scheme 分发；实现在自己 `.cc`
  末尾用 `REGISTER_SYNCHRO_BACKEND` 注册。`LoadPolicy`：`kPullIfEmpty`
  （本地非空仅 reload）/ `kForceOverwrite`（清空本地后无条件 pull）。
- **PrefixMapper**（[`synchro/prefix_mapper.h`](synchro/prefix_mapper.h)）：
  纯路径工具。约束：**prefixes 规范化后两两不嵌套**（违反抛异常），任一
  path 至多命中一个 prefix；`rel_of` 命中不到 prefix 抛异常；`delete_all`
  清空各 prefix 内容、保留 prefix 目录本身；`pick_prefix_round_robin`
  作为 pull 落点。
- **异常边界原则**：**只有构造阶段可以 fail-fast**。启动时 TensorStore 的
  `restore` 是 load 的唯一入口，失败则无法在正确索引上服务，构造函数据其
  返回的 `Status` 抛异常。**运行期**（业务线程调用）的 `backup` / `restore`
  一律不让异常逃逸——synchro 内部结构性错误用异常做控制流，但在 public 边界
  `try/catch` 兜住、记日志、返回 `Status`（如 `kIOError`）。理由：备份失效
  远比"让正在服务请求的进程崩溃"可接受。
- **实现**：
  - `HdfsSynchro`（[`synchro/hdfs/`](synchro/hdfs/)，scheme `hdfs` **与**
    `file`）：通过 shell out 原生 `hadoop fs` CLI（`fork`+`execv`，不经
    shell）读写远端。`hadoop fs` 原生支持任意 Hadoop 兼容 FS URI，故同一
    实现既服务 prod（`hdfs://ns:port/...` 真 HDFS）又服务单测 / mock
    （`file:///...` 走 hadoop 的 `LocalFileSystem`，无需 daemon），因此
    **双注册** `hdfs` + `file` 两个 scheme。关键设计见下方"HdfsSynchro
    要点"。
  - `ReloadOnlySynchro`（[`synchro/reload_only/`](synchro/reload_only/)，
    scheme `reload_only`）：**未配置远端时的默认实现**。无远端，`backup`
    仅对各 backend 调 `prepare_snapshot()` 推进本地持久化边界、`restore`
    忽略 policy 仅对各 backend 调 `reload()`。
    TensorStore 在 `remote_root` 为空时填 `reload_only://`，使构造序永远
    走 `synchro_->restore`、无分叉。
- **目录层级与 size 隔离**：全局 prefix（synchro `prefixes` / 模板 `dirs`）
  **不含** shard / value_size_idx。TensorStore 把各链 SSD `dirs` 拼成
  `<prefix>/<shard>/<value_size_idx>/`，文件名 `{seq}.kv`，并把 `shard`
  经 `Config::extra["shard"]` 注入 synchro（空 store / restore 时本地无
  文件、无法从 rel 反推 shard，必须显式告知）。synchro 对 size 无感知：
  `rel_of` 剥离 prefix 后，rel = `<shard>/<value_size_idx>/{seq}.kv` 这两级
  被原样带进远端，restore round-robin 不破坏；各 backend `reload()` 只扫
  自己 `dirs`，不会跨 size 误读。
- **配置稳定约束**：`prefixes`、各 backend 的 `dirs`、`shard` 配置在 backup /
  restore 之间必须稳定。
- **弱一致**：备份不做 fsync，依赖写入顺序，丢未提交尾部数据无所谓
  （`kv_count` 语义下尾部本就不可见）。允许上传期间源文件被 append：`-put`
  顺序读整文件，读到的内容一定 ⊇ 上传开始时的 `kv_count` 提交前缀，restore
  后 `reload()` 只信该前缀。冗余 / 孤儿靠下次 backup 的 GC 自然收敛。

**HdfsSynchro 要点**（原理与约束；实现见
[`synchro/hdfs/hdfs_synchro.{h,cc}`](synchro/hdfs/hdfs_synchro.h)）：

- **差量上传**：判据是 `content_version()`（**不是** mtime——确定性、无秒级
  竞态）。远端已存在同 rel 且当前 manifest 记录版本 == 本地版本才跳过，否则
  一律上传。"拿不准就传"永远正确。
- **每 shard 一份 manifest，只保留最新一份备份**（无多版本 PITR）。manifest
  是逐行文本（`rel \t content_version`，头行带 `backup_epoch`），记录本次
  备份的有效文件集 + 顺序；顺序 = 链0(seq升序)→链1→… **仅供自描述 / 调试**，
  restore 后各 backend `reload()` 按文件名 seq 自行重建覆盖序，不依赖此序。
  manifest id = 12 位零填充秒级 epoch，字典序 == 时间序（"找最新" = 字典序
  最大）。
- **远端数据对象不可变、绝不原地覆盖**：命名 `{seq}.kv.<version>`。上传一律
  "`-put` 到唯一临时名 `.tmp.<pid>.<uniq>` → `-mv` 到 final"，`-mv` 是原子
  提交点，中途失败只在远端留 `.tmp.*` 半成品、**从不破坏任何 final**。尾文件
  长大 = 新 version 成新对象，先加新、提交、再删旧，**全程无覆盖空窗**。已存在
  同 final（崩溃重试）则幂等跳过。
- **manifest `-mv` = 本次 backup 的提交点**：此前崩溃，旧 manifest 仍是真相、
  其引用的旧对象全程未删，restore 旧备份正常；本次已传的新对象成孤儿，下次
  GC 清掉。
- **GC 严格排在提交点之后**：删的都是"新 manifest 不引用"的对象（旧 manifest
  / 旧 version / 孤儿 / `.tmp.*` 残留），绝不碰当前 manifest 依赖的对象，故
  崩溃安全、幂等——中途崩只是少删几个无引用对象，下次收敛。
- **restore 精确 version、无兜底**：按当前 manifest 逐条 `-get`
  `{seq}.kv.<version>` → 本地 `{seq}.kv`。缺失即视为真实损坏 → 硬失败（单份
  备份本无回退）。
- **shell-out 错误处理**：非探测命令非零退出 → 抛（被 public 边界兜成
  `Status`）；**探测性 ls**（目录 / 对象可能尚不存在，如首次备份、幂等检查、
  manifest 撞名检查）非零退出**容忍**为空列表，且 stderr 重定向到
  `/dev/null` 避免刷屏 "No such file or directory"。
- **`extra` 约定 key**：`shard`（必填，缺失抛）、`hadoop_bin`（默认
  `/opt/tiger/yarn_deploy/hadoop/bin/hadoop`）、`min_backup_interval_sec`
  （默认 3600）。`min_backup_interval_sec` 双重语义：`> 0` 既是节流间隔、也是
  **自发备份周期**；`0` = 不节流 ＋ 不自发（纯手动，完全外部驱动）。
- **自发定时备份**：`min_backup_interval_sec > 0` 时，`start()`（由 `TensorStore`
  在 store 就绪后调一次）起一条定时线程，模仿 PreemptiveCompactor 的
  `stopping_ + cv_.wait_for + join` 骨架：先睡满一个周期再调 `backup()`，循环
  往复，析构经 cv_ 提前唤醒退出并 join。定时线程与手动调用共用 `backup()`，后者
  用 `backup_mu_` 的 `try_lock` 串行化（**手动 vs 自发 / 手动 vs 手动 / 自发 vs
  自发**三种竞争都覆盖：抢不到锁直接跳过返回 `kOk`）。自发那次若撞上刚手动备份，
  被 `backup_impl()` 既有节流检查自然去重。`restore` 不加锁（只在启动时发生，无
  竞争）。析构序上 `TensorStore` 先析构 `compactor_` 再 `synchro_`（`~HdfsSynchro`
  join 定时线程）后 `levels_`，故线程停止前其访问的 `SnapshotBackend`（由
  `backends_` 以 `shared_ptr` 持有）始终有效。`ReloadOnlySynchro` 不重写
  `start()`（无远端、不起线程）。
- **`-ls -C` 兼容性**：部分 hadoop 版本不支持 `-C`（报 "Illegal option"）。
  故统一**不使用 `-C`**，改用通用解析：取每行最后一个空白 token 为路径、跳过
  `Found N items` 汇总行与目录行（长格式权限列以 `d` 起头）。

## 6. 目录结构

```
next_rec_lib/store/embedding/
├── BUILD                          # tensor_store_lib + tensor_store_test + stress_test + kv_inspect
├── AGENTS.md
├── status.h
├── types.h                        # Index
├── tensor_store.{h,cc}            # 顶层
├── executor/
│   └── thread_pool.{h,cc}         # 共享 get/put + maintenance executor
├── compactor/
│   ├── compactor.{h,cc}           # 抽象基类 + CompactorKind + make_compactor 工厂
│   ├── polling/
│   │   └── polling_compactor.{h,cc}     # 纯轮询实现
│   └── preemptive/
│       └── preemptive_compactor.{h,cc}  # 抢占式实现（cv 唤醒 + drain 抢占点，默认）
├── storage/
│   ├── level.h                    # 抽象（纯头文件）
│   ├── level0.h                   # 抽象（纯头文件，Level + batch_put）
│   ├── partitioned_backend.h      # 可选业务 partition 同步接口
│   ├── level_factory.{h,cc}       # LevelConfig + LevelRegistry + 注册宏
│   ├── memory/
│   │   └── memory_backend.{h,cc}  # Level0，注册名 "memory"
│   │   └── folly_lru/
│   │       ├── folly_lru_backend.{h,cc}  # resident LRU Level0，注册名 "folly_lru"
│   │       └── README.md                 # 语义 / extra 配置 / 锁粒度说明
│   └── ssd/
│       ├── ssd_file.{h,cc}              # 单 block 物理文件
│       ├── ssd_backend.{h,cc}           # 注册名 "ssd"，agg_index + 信号量
│       ├── ssd_gc_reader.{h,cc}         # compact 读端（层内 GC）
│       ├── ssd_push_down_reader.{h,cc}  # compact 读端（层间下推）
│       └── ssd_writer.{h,cc}            # compact 写端
├── synchro/
│   ├── snapshot.h                 # SnapshotFile / SnapshotBackend 纯契约
│   ├── synchro.{h,cc}             # Synchro 接口 + Config + SynchroRegistry + 宏
│   ├── prefix_mapper.{h,cc}       # 纯路径逻辑工具（不碰 IO）
│   ├── hdfs/
│   │   └── hdfs_synchro.{h,cc}    # hadoop fs CLI 实现，注册名 "hdfs" + "file"
│   └── reload_only/
│       └── reload_only_synchro.{h,cc}  # 默认实现，注册名 "reload_only"
├── tools/
│   └── stress_test.cc             # 长时间压测 binary（1 writer + N reader）
│   └── kv_inspect.cc              # 离线遍历目录打印 kv 文件信息的 binary
└── tests/
    ├── tensor_store_test.cc        # 顶层多链集成测试
    ├── hdfs_synchro_test.cc        # HdfsSynchro 单测（file:/// mock，缺 hadoop 跳过）
    ├── folly_lru_backend_test.cc
    ├── memory_backend_test.cc
    ├── ssd_backend_test.cc
    └── ssd_file_test.cc
```

抽象 (`storage/level.h` / `storage/level0.h`) 不单独编译，作为头文件被
具体 backend / 顶层引用。`storage/level_factory.{h,cc}` 是工厂；具体
backend 在自己的 `.cc` 末尾通过 `REGISTER_LEVEL_BACKEND` 宏注册。

`synchro/` 同理：`snapshot.h` / `synchro.h` 是纯头/契约，具体实现
（`hdfs` / `reload_only`）在自己 `.cc` 末尾通过 `REGISTER_SYNCHRO_BACKEND`
宏注册（`hdfs` 实现同时注册 `hdfs` + `file` 两个 scheme）。BUILD 的 `srcs`
已纳入 `synchro/*.cc` 与 `synchro/*/*.cc`。

**注册可靠性**：上述自注册靠全局静态变量的构造副作用，其 `.o` 不被任何符号
直接引用，链接静态库时会被链接器按需丢弃（注册失效）。`tensor_store_lib` 在
BUILD 中设 `link_all_symbols = True`（整库 `--whole-archive` 链入），保证所有
backend / synchro 的注册副作用生效。

## 7. 编译与测试

工程使用 ByteDance Blade，BLADE_ROOT 在 workspace 顶层。Embedding 统一使用
clang20 + C++20，并通过 BUILD 的 `global_settler` 选择 Folly 2022 与新版
Archon 依赖。`next_rec_lib/build.sh` 会检查 clang20 工具链，缺失时通过
`bvc clone sys/ste/llvm20` 自动安装；构建时使用 bookworm depset，并过滤传递
依赖中的旧 C++ 标准参数。

构建库：

```bash
./next_rec_lib/build.sh
```

构建并跑测试：

```bash
blade build --toolchain=x86_64-x86_64-clang-2020 --enable-bpt \
            --bundle=debug --os=bookworm --recommend-depset \
            --cxxflags="-DUSE_FOLLY_2022 -std=c++20" \
            next_rec_lib/store/embedding:tensor_store_test
./next_rec_lib/store/embedding/tensor_store_test
```

首次构建后再次构建可省略 `--update-deps`。所有测试源文件放在
`tests/` 下，由根 BUILD 中的 `tensor_store_test` 一个 cc_test 入口
（`srcs=["tests/*.cc"]`）统一收集。

### 7.1 压测工具（stress_test）

[`tools/stress_test/`](tools/stress_test/)，BUILD 中的 `stress_test`
cc_binary。代码按 `options` / `store_config` / `workload` / `main` 拆分，
把存储拓扑 profile 与压测 scenario 做成两个正交维度：

- `--profile resident|tiered|hybrid_v2`
  - `resident`：单层 `[folly_lru]` + `CompactorKind::kEmpty`。
  - `tiered`：两层 `[memory|folly_concurrent_hash, ssd]` +
    `CompactorKind::kPreemptive`。
  - `hybrid_v2`：单层 `[hybrid_v2]` + `CompactorKind::kHybridV2`。backend
    内部按 fid 分 shard，并通过 `PartitionedBackend` 暴露同步 shard 操作；
    TensorStore 将 chain × shard 平铺到共享业务线程池。后台 maintenance 在
    shard 间并行，并使用 O_DIRECT + libaio 访问 `.skv` 文件。
- `--scenario steady|overwrite|reload`
  - `steady`：持续随机读写和在线校验。
  - `overwrite`：先顺序写出多个文件，再在小 hot key range 上反复覆盖，制造
    SSD 失效 slot 和文件 GC。
  - `reload`：仅允许 hybrid_v2；每轮执行写入 → 本地持久化边界 →
    析构 → 重建 → 全量 latest-version 校验。

```bash
blade build --toolchain=x86_64-x86_64-clang-2020 --enable-bpt \
            --bundle=debug --os=bookworm --recommend-depset \
            --cxxflags="-DUSE_FOLLY_2022 -std=c++20" \
            next_rec_lib/store/embedding:stress_test

# hybrid_v2 Direct IO + shard-parallel maintenance
./next_rec_lib/store/embedding/stress_test --profile hybrid_v2 \
            --scenario overwrite --seconds 600 --writers 4 --readers 8 \
            --value-sizes 32,64,256 --key-range 1000000 \
            --overwrite-key-range 100000 \
            --hybrid-v2-map-initial-size 1000000 \
            --hybrid-v2-file-max-kv-count 4096 \
            --hybrid-v2-shards 8 --verify-latest \
            --dir /path/to/stress --reset-dir
```

- **统一 workload**：writer / reader 只依赖 `TensorStore`，不感知单层或两层。
  多 writer 按 `fid % writers` 分片；每次 batch 只写 / 读一条 value-size 链，
  各链轮转，stdout 也按链独立报告吞吐、命中率和 `kNoSpace`。
- **自洽 value 编码**（要求 `value_size >= 24`）：布局
  `[0:8]=modify_time`、`[8:16]=fid`、`[16:24]=logical_version`，
  `[24:]=hash(fid, modify_time, logical_version)`。reader 校验 fid、时间和完整
  payload；`--verify-latest` 额外使用 per-chain/per-fid seqlock oracle，在查询
  前后无并发写时要求结果恰好等于最新已提交 logical version。
- **Hybrid V2 快速覆盖 SSD 路径**：hybrid_v2 压测默认把
  `bucket_seconds` 设为 1、`dirty_flush_lag_buckets` 设为 0；生产默认值下
  dirty flush 可能等待约 512–528 秒，短跑只会测到 resident 路径。
- **持久化边界**：`reload_only://` 的 `backup()` 不复制远端文件，但会对每个
  SnapshotBackend 调 `prepare_snapshot()`。Hybrid V2 当前按既定方案保持
  no-op，只依赖已由后台 sealed 的文件，全量 flush dirty 仍是明确 TODO。
  运行期异常在 synchro public 边界转换成 `kIOError`。
- **目录生命周期**：自动生成的临时目录启动前确保为空、退出时默认清理；
  显式 `--dir` 默认保留，只有 `--reset-dir` 才在启动前删除；`--keep-dir`
  可保留自动目录。总是先析构 store（join compactor）再清理目录。
- `SIGINT` / `SIGTERM` 优雅停机；`--help` 查看完整参数。

### 7.2 离线巡检工具（kv_inspect）

[`tools/kv_inspect.cc`](tools/kv_inspect.cc)，BUILD 中的 `kv_inspect`
cc_binary。给定一个目录，递归遍历其下所有 `.kv` 文件，按 tree 风格打印
层级与每个文件的信息（离线只读，不依赖 TensorStore / 不起后台线程）。

```bash
blade build --toolchain=x86_64-x86_64-clang-2020 --enable-bpt \
            --bundle=debug --os=bookworm --recommend-depset \
            --cxxflags="-DUSE_FOLLY_2022 -std=c++20" \
            next_rec_lib/store/embedding:kv_inspect
./next_rec_lib/store/embedding/kv_inspect /path/to/kv_root
```

- 每个文件经 `SsdFile::open` 读 `FileMeta`，逐行打印 `value_size` /
  `kv_count` / `max_kv_count`，写满（sealed）标 `(sealed)`。
- 打开失败（bad magic / crc / 截断等会抛异常）打印 `<error: ...>` 行，
  计入文件总数，但 kv / max 不累加。
- 末尾 `Total` 汇总：文件总数、所有文件 `kv_count` 之和、`max_kv_count` 之和。
- 对目录层级无假设（不限定 `<shard>/<value_size_idx>` 两级），故 value_size
  逐文件打印、不再标注 shard。

## 8. 不在范围内 / TODO

- HDD / 显存。
- 备份的远端实现：`hdfs`（同时服务 `hdfs://` 与 `file://` mock）+ 本地默认
  `reload_only`。`hdfs` 支持自发定时备份（`min_backup_interval_sec > 0`，见
  §5.3）。**未做**：多版本 PITR / 选历史版本恢复（当前只保留最新一份
  manifest、无回退）、文件内块级增量 / 去重（当前文件粒度差量）、走 `fd()`
  的上传、备份 CRC 校验（弱一致，不校验字节）。并发 `backup`（手动 vs 自发定时）
  由 `backup_mu_` 的 `try_lock` 串行化（抢不到即跳过）；`restore` 仍假设仅启动时
  单线程触发。
- compaction manifest（多文件 swap 的强崩溃语义）。当前依赖"下次
  compact 自然收敛"的弱语义。synchro 的 manifest 只用于备份集自描述 + GC，
  不提供跨文件事务。
- 最后一层（`levels[n-1]`）超限：当前跳过，靠 TTL 在自身 low_valid_ratio
  时自然清理；如果该层长期不接收 push 也不到 TTL，会持续超限。
- Memory backlog 持久化：`batch_put` 返回 `kNoSpace` 时直接交给上层，
  不缓存。
- 多 value size：`fid → size` 的服务端路由表（当前外层下标由调用方按位置直接
  给）、跨 size 动态资源借调（预算静态切分）均未做。
