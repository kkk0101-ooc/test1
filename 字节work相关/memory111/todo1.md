1. memory 优化 // parameter server, kv cache
1.0 std unordered map
1.1 开源 map 库：folly f14map（https://code.byted.org/cpp3rdlib/folly）; tbb.concurrent_hash_map（cpp3rdlib/tbb）; babylon::ConcurrentTransientHashMap (bpt/babylon); 
1.1.0 新加f14map_backend.h/cc; concurrent_backend.h/cc; babylon_backend.h/cc
1.1.1 不只是替换，当前实现有锁，这个锁能不能去掉
1.1.2 现在 map 大小固定的很死，多一个 key 少一个真的不行吗，肯定是可以的; if 分支能不能少一点；能不能不打断插入
1.2 为什么性能好，自己写个 hashmap
1.2.1 cache line 128byte；怎么设计 hashmap，查找的时候是缓存对齐的，并行查 N 各索引；sse
1.2.2 map 是怎么处理读写冲突的（现在读比写多很多）

---

## 对 1.1.1 / 1.1.2 的展开理解

这两句的意思不要写成“替换一个更快的 hashmap 就结束”，而要写成：**对同一个问题，当前 `std::unordered_map` 是什么状态；如果换成 `folly::F14Map` 是什么状态；如果换成 `tbb::concurrent_hash_map` 是什么状态；如果换成 `babylon::ConcurrentTransientHashMap` 是什么状态**。这样可以把“换 map”和“去锁 / 弹性容量 / 减少分支 / 不打断插入”拆开看。

### 1. “不只是替换，当前实现有锁，这个锁能不能去掉”

当前问题不是 `std::unordered_map` 本身慢一点这么简单，而是 `MemoryBackend` 外面包了一把全局锁：

```cpp
std::unordered_map<uint64_t, Slot> active_;
std::unordered_map<uint64_t, Slot> evicted_;
mutable std::shared_mutex mu_;
```

位置：`store/embedding/storage/memory/memory_backend.h:80`

现在的并发模型是：

- `batch_get` 拿共享锁：`store/embedding/storage/memory/memory_backend.cc:151`
- `batch_put` 拿独占锁：`store/embedding/storage/memory/memory_backend.cc:93`
- `MemoryReader::commit` 拿独占锁清空 `evicted_`：`store/embedding/storage/memory/memory_backend.cc:65`

也就是：读读可以并发，但只要有写入 / commit，所有读都会被挡住。读多写少场景下，这把 `shared_mutex` 很容易变成 lookup 尾延迟的来源。

#### 当前 `std::unordered_map` 是什么状态

- `std::unordered_map` 不是并发容器；并发读写不能裸跑。
- 所以当前只能在两张 map 外面加一把 `std::shared_mutex`。
- 好处是语义简单：`active_` / `evicted_` 的翻转、清空、查询都被同一把锁保护。
- 坏处是锁粒度太粗：一次 `batch_put` 或 `MemoryReader::commit` 会阻塞所有 `batch_get`。
- 如果只保留 `std::unordered_map`，想去掉全局锁，通常只能改成分片锁、RCU / snapshot、或者把 active / evicted 的切换改成原子指针 + epoch 管理；不是简单删锁。

#### 如果改为 `folly::F14Map` 是什么状态

- `folly::F14FastMap` / `F14ValueMap` 的优势主要是单线程 / 受保护场景下 lookup 更 cache-friendly，探测组更紧凑，通常比 `std::unordered_map` 更快。
- 但 F14 仍然不是“允许并发读写裸跑”的 concurrent map。
- 因此如果只是把 `std::unordered_map` 替换成 F14，外层 `shared_mutex` 仍然要保留；锁竞争问题不会自动消失。
- F14 更适合做第一步低风险优化：减少 map 内部 lookup 成本、减少 cache miss，但它解决的是“map 更快”，不是“锁去掉”。
- 如果目标是去掉全局锁，F14 需要配合分片：例如 `N` 个 shard，每个 shard 一张 F14 map + 一把锁；这样可以从“一把全局锁”降到“每个 shard 一把锁”。

#### 如果改为 `tbb::concurrent_hash_map` 是什么状态

- `tbb::concurrent_hash_map` 是并发容器，设计目标就是让不同 key / bucket 上的读写可以并发。
- 它可以把当前外层的全局 `shared_mutex` 往 map 内部细粒度锁迁移：读写同一个 key 仍需要同步，但不同 key 之间不必被一把大锁串行化。
- 对 `batch_get` / `batch_put` 这种按 fid 独立访问的路径，理论上更贴合：每个 fid 获取 accessor / const_accessor，命中后拷贝 value。
- 但 active / evicted 的整体翻转、`MemoryReader` 拍平 evicted、commit 清空 evicted 仍然不是单 key 操作，不能指望 concurrent map 自动解决全部同步问题。
- 所以 TBB 方案可以弱化或去掉 hot path 的全局锁，但仍需要重新设计“翻转 / snapshot / 清空”的同步边界。

#### 如果改为 `babylon::ConcurrentTransientHashMap` 是什么状态

- `babylon::ConcurrentTransientHashMap` 更接近“为高并发临时 KV / cache 场景准备的 concurrent hash map”。
- 如果它的接口能覆盖当前需求，它比 F14 更可能直接承担并发读写，减少 `batch_get` 与 `batch_put` 之间的全局互斥。
- “Transient”这个特性也比较贴近 Memory 层：MemoryBackend 本身就是上层写入入口 + 等待下推的 transient buffer，并不负责持久化。
- 但需要重点确认三件事：是否支持当前需要的覆盖写语义、是否支持安全遍历 / snapshot 给 compactor、是否支持批量清空或 generation 式淘汰。
- 如果 snapshot / 遍历能力不足，可能仍要额外维护 segment / generation；否则去掉了 map 外的大锁，却在 evict 读取时补回了复杂同步。

#### 这句话最终要表达的判断

> “不只是替换”指的是：F14 只能让单次 map 查询更快，但不能去掉外层锁；TBB / babylon 这类 concurrent map 才有机会把全局锁拆掉或下沉到容器内部；但 active / evicted 翻转、snapshot、commit 清空仍要重新设计，不能只改 typedef。

### 2. “现在 map 大小固定的很死，多一个 key 少一个真的不行吗，肯定是可以的；if 分支能不能少一点；能不能不打断插入”

当前容量和写入路径也不是单纯 map 类型问题。

`capacity_` 是单 buffer 固定容量：`store/embedding/storage/memory/memory_backend.h:37`

写新 fid 前，如果 `active_.size() == capacity_`，直接返回：

```cpp
if (active_.size() == capacity_) {
    return Status::kNoSpace;
}
```

位置：`store/embedding/storage/memory/memory_backend.cc:122`

写入后如果刚好等于 capacity，且 `evicted_` 为空，就马上翻转：

```cpp
if (active_.size() == capacity_ && evicted_.empty()) {
    evicted_ = std::move(active_);
    active_.clear();
}
```

位置：`store/embedding/storage/memory/memory_backend.cc:134`

所以当前行为是：容量边界很硬、batch 中间可能被 `kNoSpace` 打断、hot path 每条记录都要判断是否旧写入 / 是否覆盖 / 是否满 / 是否翻转。AGENTS 里也明确了：写入新 fid 前若 `active_.size() == capacity_`，返回 `kNoSpace`，已写入条目不回滚，位置：`store/embedding/AGENTS.md:105`。

#### 当前 `std::unordered_map` 是什么状态

- 当前是两个 `std::unordered_map`：`active_` 接新写入，`evicted_` 等待 compact 下推。
- `capacity_` 被当成硬边界：`active_.size() == capacity_` 就翻转；如果 `evicted_` 还没清空，就直接 `kNoSpace`。
- `std::unordered_map` 自身会 rehash，如果不提前 `reserve(capacity_)`，写入路径还可能出现 rehash 抖动。
- 为了维持 `active_.size() <= capacity_` 这个不变量，代码必须在每条新 fid 插入前检查容量，这就把容量判断放进了 hot loop。
- batch 语义也比较硬：一个 batch 前半部分可能已经写入，后半部分因为 `kNoSpace` 被打断，调用方只能看到一个整体错误码。

#### 如果改为 `folly::F14Map` 是什么状态

- F14 可以改善 lookup / insert 的局部性，减少 map 内部的 cache miss 和分支；对“if 分支能不能少一点”里的 map 内部探测成本有帮助。
- 但 F14 不会自动改变当前容量策略：`size == capacity` 就翻转、翻不了就 `kNoSpace` 的逻辑还在。
- F14 也不会自动解决“batch 中间被打断”：只要代码还在每条新 fid 前检查硬 capacity，行为仍然一样。
- 更合理的 F14 改法是配合 soft limit / hard limit：提前 `reserve`，允许 active 在一个 batch 内小幅 overflow，batch 结束后再判断是否需要翻转。
- 也可以把 put 拆成 fast path / slow path：常见覆盖写和未满插入走 F14 的快速路径；满了、翻转、evicted backlog 走慢路径，从而减少 hot loop 里的分支。

#### 如果改为 `tbb::concurrent_hash_map` 是什么状态

- TBB 可以让不同 fid 的插入 / 查询并发，但 `size()`、全局容量判断、整体翻转不再像单线程 map 那样便宜和直观。
- 如果仍然坚持“精确 size 到 capacity，一个 key 都不能多”，那就需要额外的原子计数或全局协调；这会把新的同步点加回来。
- 因此 TBB 更适合把 capacity 从精确硬边界改成水位线：用 approximate size / atomic counter 控制 high watermark，超过水位触发 compact，而不是在每条插入上做强一致容量判断。
- 对“不打断插入”，TBB 可以配合多 segment / evicted queue：当前 active segment 满了就切新 segment，旧 segment 进入待下推队列，写线程继续插入新 segment。
- 但 compactor 读取某个 segment 时，需要明确它是否 sealed；否则 concurrent map 边写边遍历的语义会比较复杂。

#### 如果改为 `babylon::ConcurrentTransientHashMap` 是什么状态

- babylon 的方向更适合把 MemoryBackend 设计成 transient segment：每个 segment 是一张并发 map，写满 / 达到水位后 sealed，随后交给 compactor。
- 这样 capacity 可以从“单张 map 精确等于 capacity 就失败”改为“active segment 有 soft limit，系统有 hard limit，sealed segment 进入 backlog”。
- 对“不打断插入”，更自然的模型是：active 达到水位后快速切到新 transient map，旧 map 只读下推；只要总 backlog 没超过 hard limit，业务写入不被中断。
- 对“if 分支少一点”，可以把 generation / segment 状态放在外层：hot path 只负责写当前 active；水位、切段、backlog、compact 通知走 slow path。
- 风险仍然在 compactor 侧：需要确认它能否稳定遍历 sealed map，或者是否要在 sealed 时导出 snapshot，否则下推一致性不好定义。

#### 这句话最终要表达的判断

> “大小固定得很死 / if 分支多 / 打断插入”指的是当前双 map + 硬 capacity + 单 evicted buffer 的模型太刚。F14 只能改善 map 内部性能；TBB / babylon 更适合进一步改成 concurrent segment、soft limit / hard limit、evicted queue、batch 边界切换。真正要解决问题，需要把容量控制和 evict 从每条插入的 hot path 里挪出去。

### 3. 整体翻译成人话

`todo1.md` 里的这两句：

```text
1.1.1 不只是替换，当前实现有锁，这个锁能不能去掉
1.1.2 现在 map 大小固定的很死，多一个 key 少一个真的不行吗，肯定是可以的; if 分支能不能少一点；能不能不打断插入
```

位置：`store/embedding/storage/memory/todo1.md:5`

可以理解成：

> 优化 MemoryBackend 不要只做“把 `std::unordered_map` 换成某个 hashmap”。当前 `std::unordered_map` 方案的问题是外层全局锁、硬 capacity、单 evicted buffer、batch 中间 `kNoSpace`；F14 主要解决单机 map 查找 / 插入效率，但不能去锁；TBB / babylon 才可能把读写并发做起来，但必须同时重做 segment、snapshot、capacity 水位和 compact 交接。目标是让读路径更轻、写路径不被 evict 阻塞、容量管理更弹性。

### 4. 如果要落到改造方向，优先级可以这样理解

#### 第一层：保留 `std::unordered_map`，先降低当前实现抖动

- 给 `active_` / `evicted_` 提前 `reserve(capacity_)`，减少 rehash。
- 把容量检查从“每条插入强判断”尽量前移到 batch 级别。
- 拆 fast path / slow path：覆盖写、未满插入走快路径；翻转、compact backlog 走慢路径。
- 仍然保留全局锁，属于低风险小改。

#### 第二层：换 F14，但承认它不是并发方案

- 用 `folly::F14FastMap` / `F14ValueMap` 提升 lookup / insert 的 cache locality。
- 外层锁仍然存在；如果要降低锁竞争，需要额外做 shard。
- 适合做 map 性能优化，不适合单独作为“去锁”答案。

#### 第三层：换 TBB / babylon，把锁从全局模型里拆出去

- 用 concurrent map 支撑不同 fid 的并发读写。
- 把 active 拆成 segment，sealed segment 交给 compactor。
- 用 soft limit / hard limit 替代精确 `size == capacity`。
- 用 evicted queue / backlog 吸收 compactor 延迟。

#### 第四层：重新定义 batch 和 evict 语义

- 尽量不要在 batch 中间隐式部分成功后返回 `kNoSpace`。
- active 达到水位后切新 segment，旧 segment 异步下推。
- compactor 落后时先积压 sealed segment，到 hard limit 后再背压。
- lookup 在 active + sealed segments 上按 generation 查询，保证新版本覆盖旧版本。

一句话总结：

> 这段 todo 的核心是：当前不是缺一个更快的 hashmap，而是 MemoryBackend 的并发模型、容量模型、evict 模型都太硬。F14 是局部提速；TBB / babylon 才是可能去掉全局锁、减少插入打断的方向，但必须和 segment / 水位线 / snapshot 一起设计。
