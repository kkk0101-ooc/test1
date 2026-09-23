# Hybrid V5 `ssd_failed_keys` 四处分支代码分析

## 1. 分析范围与结论

本文分析当前工作区中的：

- `next_rec_lib/store/embedding/storage/hybrid_v5/hybrid_shard.cc`
- 函数 `HybridShard::batch_get_generation()`
- 当前行号 484、546、654、686 的四处 `stats->ssd_failed_keys += 1`

分析基于 `hybrid-v5` 分支、HEAD `1766a211fab18d1cc419cdf81e3b1945f0018604`，并包含 2026-09-01 工作区中尚未提交的诊断日志改动。因此后续源码变化可能使行号漂移，应优先按 `reason=...` 搜索。

核心结论：这四处计数并不都表示“SSD 设备读失败”。它们覆盖三类问题：

1. 已提交的异步 SSD read 最终失败；
2. Hash 中的 `UnifiedAddress` 与本次查询的 value-size class 不一致；
3. Hash 指向的 resident block/record 已经无效或属于另一个 FID。

四个计数点一共可输出 5 种不同的 `reason` 字符串：

- `io_error`
- `record_fid_mismatch`（SSD record 和 resident record 两条路径共用）
- `ssd_address_value_size_mismatch`
- `resident_address_value_size_mismatch`
- `block_free`

查找路径可以简化为：

```text
Hash 命中并取出 UnifiedAddress
├── file address
│   ├── value_size_index 不匹配 ──> 计数点 2（line 546）
│   └── 提交异步 SSD read
│       └── 非超时失败 ───────────> 计数点 1（line 484）
└── resident address
    ├── value_size_index 不匹配 ──> 计数点 3（line 654）
    └── acquire resident block
        ├── block 已 Free ─────────> 计数点 4（line 686）
        └── record FID 不匹配 ─────> 计数点 4（line 686）
```

## 2. 修改前和修改后的区别

### 2.1 修改前

修改前，`ssd_failed_keys` 的主要问题是：**只知道数量涨了，不知道是哪条分支涨的**。

四个 `stats->ssd_failed_keys += 1` 的可观测性如下：

| 分支 | 修改前能看到什么 | 修改前缺什么 |
|---|---|---|
| 异步 SSD read 失败 | 只有 `hybrid_v4.get.ssd_failed_keys` 增长 | 不知道是 SSD record FID 不一致、短读、submit 失败、size 不一致，还是其他 I/O 错误；也看不到 `query_fid/stored_fid` |
| SSD address value-size 不一致 | 会稍后输出一条旧的 `Hybrid V4 memory address allocator mismatch` 日志，`op=get_ssd` | 不在 `ssd_failed_keys += 1` 现场打印；日志名字容易误导，且不统一 |
| resident address value-size 不一致 | 会稍后输出一条旧的 `Hybrid V4 memory address allocator mismatch` 日志，`op=get_resident` | 不在 `ssd_failed_keys += 1` 现场打印；也不容易和 `ssd_failed_keys` 增量对应 |
| resident block free 或 resident record FID 不一致 | 只有 `hybrid_v4.get.ssd_failed_keys` 增长 | 完全没有 query/stored FID 日志，也不知道是 block 已 free 还是 record 指到了别的 FID |

所以修改前压测时如果只看到：

```text
hybrid_v4.get.ssd_failed_keys +N
```

只能判断“某些 key 被置零并计入 failed”，但不能直接回答：

- 是不是读到了别的 FID；
- 是 SSD 文件里的 record 错，还是 resident 内存里的 record 错；
- 是 address value-size class 错，还是普通 I/O 错；
- 哪个 FID 被查，实际读到哪个 FID。

### 2.2 修改后

修改后，没有改变原有指标、接口和返回行为，只是在每个 `ssd_failed_keys += 1` 后增加即时日志，统一前缀为：

```text
Hybrid V5 SSD failed key
```

压测后可以直接检索：

```bash
rg -n 'Hybrid V5 SSD failed key' <service-log>
```

四类日志如下：

| 分支 | 修改后日志 `reason` | 新增定位信息 |
|---|---|---|
| 异步 SSD read 失败 | `io_error` 或 `record_fid_mismatch` | `query_fid`、`stored_fid`、`stored_fid_valid`、`fid_hash`、`ssd_offset`、`status` |
| SSD address value-size 不一致 | `ssd_address_value_size_mismatch` | `query_fid`、`fid_hash`、raw `address`、address 内的 value-size index、查询期望 index |
| resident address value-size 不一致 | `resident_address_value_size_mismatch` | `query_fid`、`fid_hash`、raw `address`、address 内的 value-size index、查询期望 index |
| resident block free 或 resident record FID 不一致 | `block_free` 或 `record_fid_mismatch` | `query_fid`、`stored_fid`、`stored_fid_valid`、`fid_hash`、raw `address`、`block_state` |

最关键的变化是：当发生“读到的记录不是查询的 FID”时，现在能直接看到：

```text
query_fid=<请求的 FID>
stored_fid=<实际记录里的 FID>
stored_fid_valid=1
```

这能把“疑似哈希冲突/地址错连/旧地址”这类问题从单纯的 failed counter 中拆出来。严格说，日志只能证明 `query_fid != stored_fid`；是否真是 hash collision，还要结合 hash、address、eviction/GC 时间线继续判断。

### 2.3 示例对比

修改前只能看到类似：

```text
hybrid_v4.get.ssd_failed_keys +1
```

修改后，如果是 SSD 文件中 record FID 不一致，会看到类似：

```text
Hybrid V5 SSD failed key: reason=record_fid_mismatch status=2 query_fid=123 stored_fid=456 stored_fid_valid=1 fid_hash=... ssd_offset=...
```

如果是 resident 内存 record FID 不一致，会看到类似：

```text
Hybrid V5 SSD failed key: reason=record_fid_mismatch query_fid=123 stored_fid=456 stored_fid_valid=1 fid_hash=... address=0x... block_state=2
```

如果 resident block 已经 free，会看到：

```text
Hybrid V5 SSD failed key: reason=block_free query_fid=123 stored_fid=0 stored_fid_valid=0 fid_hash=... address=0x... block_state=0
```

其中 `stored_fid_valid=0` 表示没有安全地读取 stored fid，不能把 `stored_fid=0` 当成真实数据。

## 2. 四处分支总览

| 计数位置 | 检查阶段 | 直接触发条件 | 日志 `reason` | 是否真正发起 SSD read | 是否把本 shard 的 `result` 置为 `kIOError` |
|---|---|---|---|---:|---:|
| `hybrid_shard.cc:484` | drain 已提交的异步 read | `read_status != kOk` 且本次等待没有超时 | `record_fid_mismatch` 或 `io_error` | 是 | 否 |
| `hybrid_shard.cc:546` | SSD address 预检查 | address 中的 value-size index 与查询不一致 | `ssd_address_value_size_mismatch` | 否 | 是 |
| `hybrid_shard.cc:654` | resident address 预检查 | address 中的 value-size index 与查询不一致 | `resident_address_value_size_mismatch` | 否 | 是 |
| `hybrid_shard.cc:686` | resident record 校验 | block 为 `kFree`，或 record FID 与查询 FID 不同 | `block_free` 或 `record_fid_mismatch` | 否 | 是 |

四处分支对当前 key 都有相同的数据面处理：

- 将该 key 对应的输出 value 全部清零；
- 将 `miss_flags[group_index][batch_index]` 置为 `0`；
- 若 `stats != nullptr`，将 `ssd_failed_keys` 加一并打印新加的即时错误日志。

这里的 `miss_flags = 0` 语义不是“失败”或“未命中”，而是“该条已经被本层处理，不再继续查询”。对于当前 Hybrid V5 variable-size 单 backend 路径，调用方最终看到的是：该条 value 为全零，同时 miss flag 已清除。

另一个重要差异是：只有后三处地址/record 一致性错误显式执行 `result = Status::kIOError`。第一处异步 SSD read 失败不修改 `result`；如果同一批次没有触发别的错误，`batch_get_generation()` 仍可能返回 `kOk`。

## 3. 计数点 1：异步 SSD read 非超时失败

### 3.1 触发位置与条件

位置：`hybrid_shard.cc:442-505`，计数在 line 484。

`drain_ssd_reads()` 会等待之前提交的 `SsdReadRequest`：

- promotion read 直接等待完成，不走 get 侧超时分支；
- 使用 thread buffer 的普通 read 最多等待
  `min(config_.ssd_read_timeout_us, read_latency_threshold_us())`；
- 普通 read 等待超时后会设置 `timed_out=true`、调用 `cancel()`，并单独增加 `ssd_timeout_keys`。

所以 line 484 的准确条件是：

```text
read_status != Status::kOk
&& timed_out == false
&& stats != nullptr
```

它明确排除了本轮主动等待超时；超时在 line 482 计入 `ssd_timeout_keys`，不计入这里的 `ssd_failed_keys`。

### 3.2 如何区分 `record_fid_mismatch` 和 `io_error`

SSD record 格式为：

```text
[stored_size:4][fid:8][modify_time:4][value...]
```

`async_io.cc:68-73` 在成功读到并解析 `SsdRecordHeader` 后，先保存：

- `request->stored_fid_ = header.fid`
- `request->has_stored_fid_ = true`

然后比较 `header.fid` 和 `request->expected_fid_`。因此上层用下面的条件分类：

```cpp
has_stored_fid_ && stored_fid_ != expected_fid_
```

- 条件成立：`reason=record_fid_mismatch`。说明已经读到足够的数据并解析出了 SSD record header，但 offset 处记录的 FID 不是当前查询 FID。常见含义是 address 指错 record、地址陈旧、文件内容/索引关系损坏，或出现仅靠 hash 无法区分的错误关联。日志只能证明“不一致”，不能单独确定根因。
- 条件不成立：`reason=io_error`。这是兜底类别，表示失败发生在拿到一个可判定为 FID mismatch 的 header 之前，或者发生在之后的 completion 处理阶段。

`reason=io_error` 在当前实现中可能由以下底层条件产生：

| 来源 | 源码位置 | 含义 |
|---|---|---|
| `result < 0` 或读取字节数不足 | `ssd/async_io.cc:37-44` | 内核 read/CQE 报错，或发生短读，无法取得完整 record |
| `stored_size != request->size_` | `ssd/async_io.cc:47-50` | SSD record 的 4-byte 长度前缀与请求的 `header + value` 总大小不一致 |
| request 内部 size 不自洽 | `ssd/async_io.cc:65-66` | `request->size_` 不等于 `sizeof(SsdRecordHeader) + value_size_` |
| aligned bounce buffer 分配失败 | `ssd/async_io.cc:156-165` | `posix_memalign` 失败 |
| libaio 提交失败或只接受部分请求 | `ssd/async_io.cc:197-231` | 没被内核接受的请求直接以 `kIOError` 完成 |
| io_uring 无 SQE，或提交失败 | `ssd/async_io.cc:297-338` | 请求未成功进入 io_uring |
| libaio event / io_uring CQE 返回读错误或短读 | `ssd/async_io.cc:247-254`、`345-363` | completion result 经 `fill_request()` 转换为 `kIOError` |
| coordinator 已停止 | `ssd/async_io.cc:424-438`、`ssd_value_file.cc:146-156` | submit 返回错误，请求被直接完成为 `kIOError` |
| promotion completion callback 抛异常 | `ssd/async_io.cc:489-494` | 防御性 catch 会把异常转换成 `kIOError`；当前此调用点安装的 callback 正常不会抛异常 |

注意，当前日志没有记录 errno、libaio `event.res`、io_uring CQE `res`、实际读取字节数、`stored_size` 或具体 engine。因此看到 `reason=io_error` 后，仅凭这一条日志不能继续区分上表中的具体来源。

`async_io.cc:52-54` 和 `487-488` 也会把 cancelled request 转换为 `kIOError`，但当前代码唯一的 `cancel()` 调用就是本函数的普通-read 超时路径。该路径在上层保留了 `timed_out=true`，所以最终计入 `ssd_timeout_keys`，不会打印这里的 `reason=io_error`。

### 3.3 该日志记录了什么

日志模板位于 `hybrid_shard.cc:488-502`：

```text
Hybrid V5 SSD failed key:
reason=<record_fid_mismatch|io_error>
status=<Status 的整数值>
query_fid=<expected_fid_>
stored_fid=<从 SSD header 读出的 fid，未读到时为默认 0>
stored_fid_valid=<是否真正解析过 SSD header>
fid_hash=<本次查询使用的 hash>
ssd_offset=<UnifiedAddress 解出的文件 offset>
group_index=<输入 value-size group 下标>
batch_index=<该 group 内的 key 下标>
```

当前 `Status::kIOError` 的枚举整数值为 `2`。诊断时必须结合 `stored_fid_valid` 解读 `stored_fid`：当它为 `0` 时，`stored_fid=0` 只是 request 字段的默认值，并不表示磁盘上真的存了 FID 0。

### 3.4 该 key 后续发生什么

- output 被清零；
- miss flag 在 drain 的公共尾部置为 `0`；
- request 继续正常清理，随后 drain 其他请求；
- 不采集成功 read latency，也不增加 `ssd_hit_keys`；
- 不修改函数局部变量 `result`。

最后一点意味着，如果只有这种失败，shard 状态仍可能是 `kOk`。这与后三处失败的状态传播行为不同。

## 4. 计数点 2：SSD address 的 value-size index 不匹配

### 4.1 触发位置与条件

位置：`hybrid_shard.cc:535-558`，计数在 line 546。

Hash 命中并得到 file address 后，代码先比较：

```text
address.value_size_index() == item.value_size_index
```

不相等就触发该分支。`value_size_index` 是 `UnifiedAddress` bit 45 起的 8-bit 元数据，表示该 address 所属的 value-size class；它不是从 SSD record 内容中读取的长度。

这类错误说明 Hash 中保存的 SSD address 元数据与本次请求所期待的 value-size class 不一致。可能的上游原因包括请求用错 value-size group、slot/value-size 配置发生不兼容变化、地址关联陈旧或损坏等；本分支本身只证明两侧 index 不一致。因为检查发生在提交 read 之前，所以这里没有实际读取 SSD。

### 4.2 即时日志记录了什么

`hybrid_shard.cc:547-556` 记录：

```text
reason=ssd_address_value_size_mismatch
query_fid=<查询 FID>
fid_hash=<查询 FID 的 hash>
address=<完整 UnifiedAddress raw 值，十六进制>
stored_value_size_index=<address 中编码的 index>
query_value_size_index=<本次 BatchItem 期待的 index>
```

这里字段名中的 `stored_value_size_index` 指“保存在 UnifiedAddress 中的 index”，不是 SSD record 里读出来的字段。

### 4.3 同一次错误还会产生一条延迟日志

实际比较由 `address_has_value_size()` 完成。该 helper 在返回 false 前会无条件调用 `record_hybrid_v4_address_mismatch()`，把以下样本写入队列：

- `op=get_ssd`
- FID、FID hash、raw address
- address index、expected index
- 实际 byte `value_size`
- group index、batch index

监控后台线程约每秒 flush，并打印：

```text
Hybrid V4 memory address allocator mismatch: op=get_ssd ...
```

因此正常 HybridBackend 调用会为同一次错误产生两条日志：一条即时的 `Hybrid V5 SSD failed key`，以及一条稍后输出、名称仍沿用 Hybrid V4 的 address mismatch 日志。

### 4.4 该 key 后续发生什么

- 先释放 Hash accessor lock；
- output 清零；
- miss flag 置 `0`；
- `result = Status::kIOError`；
- 不提交 SSD read，所以不会因该分支增加 `ssd_read_keys`。

## 5. 计数点 3：resident address 的 value-size index 不匹配

### 5.1 触发位置与条件

位置：`hybrid_shard.cc:644-666`，计数在 line 654。

Hash 命中的 address 是 memory/resident address，但：

```text
address.value_size_index() != item.value_size_index
```

这说明 resident address 中编码的 value-size class 与当前查询期待值不一致。它不是 SSD I/O 错误；这里只是历史上复用了 `ssd_failed_keys` 这个统计字段。检查发生在 `resident.acquire()` 之前，所以不会按错误的 value size 解引用 resident record。

### 5.2 即时日志记录了什么

`hybrid_shard.cc:655-664` 记录：

```text
reason=resident_address_value_size_mismatch
query_fid=<查询 FID>
fid_hash=<查询 FID 的 hash>
address=<完整 UnifiedAddress raw 值，十六进制>
stored_value_size_index=<address 中编码的 index>
query_value_size_index=<本次 BatchItem 期待的 index>
```

与计数点 2 一样，`address_has_value_size()` 还会排队一条延迟的 Hybrid V4 address mismatch 日志；这里 `op=get_resident`，并额外带实际 byte value size、group index 和 batch index。

### 5.3 该 key 后续发生什么

- output 清零；
- miss flag 置 `0`；
- `result = Status::kIOError`；
- 没有 SSD read，也不会增加 `ssd_read_keys`；
- 本分支没有显式 reset accessor lock，lock 随本轮 `Accessor` 离开作用域而释放。

## 6. 计数点 4：resident block 已 Free 或 resident record FID 不匹配

### 6.1 触发位置与条件

位置：`hybrid_shard.cc:668-701`，计数在 line 686。

address 的 value-size index 已经通过检查，随后调用：

```cpp
generation->resident.acquire(address, item.value_size, &acquired)
```

触发错误的条件是：

```text
acquired_state == kFree
|| load_resident_fid(acquired.record) != query_fid
```

两种情况分别表示：

- `reason=block_free`：Hash 仍指向某个 resident address，但该地址所属 block 已是 `kFree`。代码按约定不解引用 free block 的 record；日志里的 `stored_fid=0` 是人为占位值。这个现象说明 Hash address 与 resident block 生命周期不一致。
- `reason=record_fid_mismatch`：block 仍可观察，但该 address 处 resident record header 中的 FID 与查询 FID 不同。它说明 Hash 指向了另一个 record，或者 address/record 关系已经陈旧或损坏。

非 Free 状态包括 `kActive`、`kSealed`、`kEvicting`。其中 Active/Sealed acquire 会形成 pin，错误路径会显式 release；Evicting 是在 FID slot lock 保护下的借用，不执行 release。

### 6.2 日志记录了什么

`hybrid_shard.cc:687-699` 记录：

```text
reason=<block_free|record_fid_mismatch>
query_fid=<查询 FID>
stored_fid=<resident record 中的 FID；Free 时固定写 0>
stored_fid_valid=<Free 时为 0，其他状态为 1>
fid_hash=<查询 FID 的 hash>
address=<完整 resident UnifiedAddress raw 值，十六进制>
block_state=<ResidentBlockState 的整数值>
```

`block_state` 当前编码为：

| 数值 | 状态 |
|---:|---|
| 0 | `kFree` |
| 1 | `kActive` |
| 2 | `kSealed` |
| 3 | `kEvicting` |

`record_fid_mismatch` 同时用于计数点 1 和计数点 4。区分方法是看字段：

- SSD record mismatch 带 `status`、`ssd_offset`、`group_index`、`batch_index`；
- resident record mismatch 带 `address`、`block_state`。

### 6.3 该 key 后续发生什么

- 必要时 release Active/Sealed block；
- 释放 Hash accessor lock；
- output 清零；
- miss flag 置 `0`；
- `result = Status::kIOError`；
- 不涉及 SSD read，却仍增加 `ssd_failed_keys`。

## 7. 统计、日志和返回状态如何向上层传播

### 7.1 `ssd_failed_keys` 指标

`GetStats.ssd_failed_keys` 定义在 `operation_stats.h:19-30`。每个 shard 的值在 `hybrid_backend.cc:133-147` 汇总，随后经 `record_hybrid_v4_get_metrics()` 写入 striped counters。监控线程约每秒 drain 一次，最终源码内的指标 basename 为：

```text
hybrid_v4.get.ssd_failed_keys
```

标签为：

```text
kind=hybrid_v4|shard=all
```

Hybrid V5 继续复用 `hybrid_v4.*` 名称和 `kind=hybrid_v4`，这是兼容设计，不是本文笔误。平台上的完整指标名还可能带 `init_metrics(prefix)` 注入的前缀。

这个指标只保留失败 key 总数，不按 `reason` 拆分。并且因为计数点 2 至 4 没有真正完成 SSD read，`ssd_failed_keys` 不是 `ssd_read_keys` 的严格子集；仅凭两个 counter 的差值不能推导物理 SSD 读失败率。具体原因只能从逐 key 日志判断。

### 7.2 `stats == nullptr` 时的差异

四个 `ssd_failed_keys += 1` 和紧随其后的 `Hybrid V5 SSD failed key` 日志都位于 `if (stats != nullptr)` 内。也就是说，直接调用 `HybridShard::batch_get(..., stats=nullptr)` 时：

- 清零 output、清除 miss flag、设置 `result` 等数据面行为不变；
- 不增加这四处计数；
- 不打印新加的即时 Hybrid V5 日志。

正常 `HybridBackend` 路径始终给 shard 传入 `&shard_stats[shard]`，所以生产主路径会计数并打印即时日志。两个 value-size mismatch 仍会调用不依赖 `stats` 的 `record_hybrid_v4_address_mismatch()`。

### 7.3 返回状态的粒度

- 计数点 1 不改变 shard `result`；若没有其他错误，该 shard 返回 `kOk`。
- 计数点 2、3、4 将 shard `result` 设为 `kIOError`。
- `HybridBackend::batch_get_impl()` 会把失败 shard 的状态写入该 shard 所涉及 group 的 `statuses[group_index]`。这个状态是 shard/group 粒度，不是单 key 粒度。
- `HybridBackend::batch_get_impl()` 自身在完成分发后仍返回 `kOk`；业务错误通过 `statuses[]` 表达。

所以诊断时应同时看逐 key 日志、`statuses[]` 和聚合 counter，不能把任意一个单独当成完整错误结果。

## 8. 运维判读速查

| 看到的日志特征 | 可以确定的事实 | 不能仅凭该日志确定的事 |
|---|---|---|
| `reason=io_error` | 异步 SSD request 非超时地以非 OK 完成 | 具体是系统 read 错误、短读、size prefix 错、buffer 分配失败还是 submit 失败 |
| `reason=record_fid_mismatch` 且有 `ssd_offset` | SSD offset 处 record header 的 FID 不等于 query FID | 是 hash collision、陈旧地址还是文件/索引损坏 |
| `reason=ssd_address_value_size_mismatch` | SSD address 编码的 value-size class 与查询不一致；尚未发起 SSD read | 磁盘 record 内容是否正常 |
| `reason=resident_address_value_size_mismatch` | resident address 编码的 value-size class 与查询不一致 | resident record 的实际 FID/value 内容 |
| `reason=block_free` | Hash 指向的 resident block 已处于 Free | block 为何先于 Hash address 失效 |
| `reason=record_fid_mismatch` 且有 `block_state` | resident address 处 record FID 不等于 query FID | 错误关联的最初来源 |

## 9. 最值得注意的代码行为

1. `ssd_failed_keys` 的名字比实际覆盖范围窄：它同时统计 SSD I/O、SSD address 元数据、resident address 元数据和 resident record 生命周期/FID 一致性错误。
2. 所有四类错误都会把该 key 标成“本层已处理”并返回全零 value，而不是保留 miss 让下一层继续查。
3. 异步 SSD read 非超时失败不会单独把 shard 状态改成 `kIOError`；后三类一致性错误会。
4. 两类 value-size mismatch 在常规路径会出现即时 Hybrid V5 日志和延迟 Hybrid V4 日志各一条。
5. `reason=io_error` 当前缺少底层 errno/result/实际读取长度，能定位到异步读链路，但不能从单条日志定位具体系统错误。
