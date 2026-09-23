# insert_batch 和 lookup_batch 在 Memory 层的调用路径详解

本文专门说明 `TensorStore::insert_batch` 和 `TensorStore::lookup_batch` 两个业务接口的详细调用路径，重点放在 Memory 层，即 `MemoryBackend`。

当前 Memory 层是整个 embedding KV store 的第 0 层，也就是 `levels_[0]`：

- `insert_batch`：业务写入入口，最终调用 `MemoryBackend::batch_put`。
- `lookup_batch`：业务查询入口，先查 Memory 层，未命中再查后续层，例如 SSD。

相关核心代码位置：

- `TensorStore::insert_batch`：`store/embedding/tensor_store.cc:63`
- `TensorStore::lookup_batch`：`store/embedding/tensor_store.cc:70`
- `MemoryBackend::batch_put`：`store/embedding/storage/memory/memory_backend.cc:86`
- `MemoryBackend::batch_get`：`store/embedding/storage/memory/memory_backend.cc:143`
- Memory 层成员变量：`store/embedding/storage/memory/memory_backend.h:78`

---

## 1. 基础知识核心状态

MemoryBackend 里和业务读写最相关的字段是：

```cpp
size_t value_size_;
size_t capacity_;
std::unordered_map<uint64_t, Slot> active_;
std::unordered_map<uint64_t, Slot> evicted_;
mutable std::shared_mutex mu_;
```

位置：`store/embedding/storage/memory/memory_backend.h:78`

含义：

- `value_size_`：每条 value 的固定字节数。
- `capacity_`：单个 buffer 能容纳的最大 key 数。
- `active_`：当前正在接收写入的内存 map。
- `evicted_`：已经从 `active_` 翻转出来，等待后台 compactor 下推到下一层的内存 map。
- `mu_`：读写锁。

MemoryBackend 内部每条记录是一个 `Slot`：

```cpp
struct Slot {
    uint64_t modify_time;
    std::vector<uint8_t> value;
};
```

位置：`store/embedding/storage/memory/memory_backend.h:73`

也就是说，Memory 层保存的是：

```text
fid -> Slot{modify_time, value bytes}
```

### 1.1 active_ / evicted_ 使用 unordered_map 的基础知识

当前 `active_` 和 `evicted_` 都是：

```cpp
std::unordered_map<uint64_t, Slot>
```

它的典型实现可以理解成：

```text
bucket 数组 + 链式 node
```

大致结构是：

```text
bucket[0] -> node(fid_a, Slot) -> node(fid_b, Slot)
bucket[1] -> node(fid_c, Slot)
bucket[2] -> nullptr
...
```

和当前 MemoryBackend 相关的复杂度可以这样理解：

下面表格里的 `O(n)`，这里的 `n` 指的是**当前这张 map 里存的元素数量**，也就是 `map.size()`，例如 `active_.size()` 或 `evicted_.size()`；不是 bucket 数组长度。bucket 数组长度通常叫 `bucket_count`，它会影响平均每个 bucket 里的链有多长，从而影响平均性能，但复杂度里说的 `n` 一般按元素个数理解。

| 操作 | 当前代码里的例子 | 平均复杂度 | 最坏复杂度 | 说明 |
|---|---|---:|---:|---|
| `find(key)` | `active_.find(fid)` / `evicted_.find(fid)` | O(1) | O(n) | 先 hash 定位 bucket，再在 bucket 链上比较 key |
| `emplace(key, value)` | `active_.emplace(fid, slot)` | 平均 O(1) | O(n) | 可能触发 rehash，导致一次插入变慢 |
| `size()` | `active_.size()` | O(1) | O(1) | 一般容器内部维护元素个数 |
| `empty()` | `evicted_.empty()` | O(1) | O(1) | 等价于判断 size 是否为 0 |
| `clear()` | `active_.clear()` / `evicted_.clear()` | O(n) | O(n) | 要析构 / 释放所有元素 node |
| `std::move(map)` | `evicted_ = std::move(active_)` | 通常 O(1) | 依实现/allocator 而定 | 通常转移桶数组和节点所有权，不逐条拷贝元素 |

`evicted_ = std::move(active_)` 理想情况下，`unordered_map` 可以做类似这种事情：

```text
evicted_ 原来的资源先释放 / 清空

evicted_.bucket_array_ptr = active_.bucket_array_ptr
evicted_.bucket_count     = active_.bucket_count
evicted_.size             = active_.size
evicted_.hasher           = move(active_.hasher)
evicted_.key_equal        = move(active_.key_equal)
evicted_.allocator        = 按 allocator 规则处理

active_.bucket_array_ptr  = 空 / 指向一个空表
active_.bucket_count      = 0 或默认空表 bucket 数
active_.size              = 0
```

也就是把“指针和元信息”换主人。

搬之前：

```text
active_
├── bucket_ptr ───────────────┐
├── size = 3                  │
└── buckets / nodes           │
                              ▼
                         bucket array
                         ├── bucket[0] -> node(fid=1) -> node(fid=8)
                         ├── bucket[1] -> nullptr
                         └── bucket[2] -> node(fid=3)

evicted_
├── bucket_ptr = null / empty
└── size = 0
```

搬之后：

```text
evicted_
├── bucket_ptr ───────────────┐
├── size = 3                  │
└── buckets / nodes           │
                              ▼
                         bucket array
                         ├── bucket[0] -> node(fid=1) -> node(fid=8)
                         ├── bucket[1] -> nullptr
                         └── bucket[2] -> node(fid=3)

active_
├── bucket_ptr = null / empty
└── size = 0
```

关键点是：这里理想情况下不是逐个复制 `node(fid=...)`，也不是逐字节复制 `Slot.value` 里的 value buffer，而是让 `evicted_` 接管原来由 `active_` 管理的 bucket 数组和 node 链。原来这批资源由 `active_` 负责析构 / 释放；move 之后改由 `evicted_` 负责析构 / 释放。

之所以说“理想情况下 / 通常 O(1)”，是因为容器 move assignment 还受 allocator 规则影响：如果两个 map 的 allocator 可以传播或相等，通常可以直接接管内部资源；如果 allocator 不能兼容，标准库实现可能需要逐元素 move 到目标 map，此时就不再是 O(1)。当前 `active_` / `evicted_` 都是同一个类里的普通 `std::unordered_map`，通常使用相同默认 allocator，所以实际实现一般可以走资源接管路径。

为什么说 `find` 平均 O(1)？

```text
fid -> hash(fid) -> bucket 下标 -> 在该 bucket 链上找 fid
```

如果 hash 分布比较均匀，每个 bucket 里的链很短，所以平均接近 O(1)。

为什么最坏是 O(n)？

```text
如果大量 fid hash 到同一个 bucket，bucket 链会很长，find 就可能退化成遍历链表。
```

当前场景里，`fid` 是 `uint64_t`，`std::hash<uint64_t>` 通常比较直接，正常情况下 hash 分布不会太差；但从理论复杂度上，`unordered_map` 仍然有最坏 O(n) 的可能。

还需要注意 cache 友好性：

```text
std::unordered_map 的 node 通常分散在堆上。
find 时可能先访问 bucket 数组，再跳到 node，再沿链表跳转。
这种访问不连续，CPU cache 命中率通常不如 flat / SwissTable 风格 hashmap。
```

所以在本文后面看到 `active_.find(fid)` 或 `evicted_.find(fid)` 时，可以理解成：

```text
平均是一次 O(1) hash 查询，实际耗时受 hash 分布、bucket 数量、链长度、cache miss、是否 rehash 等因素影响。
```

---

## 2. insert_batch 调用路径

#### 2.1 总调用链

`insert_batch` 的业务调用链如下：

```text
业务方
  -> TensorStore::insert_batch(n, indicies, values)
     -> static_cast<Level0*>(levels_[0].get())->batch_put(n, indicies, values)
        -> MemoryBackend::batch_put(n, indicies, values)
```

其中：

- `levels_[0]` 是 MemoryBackend。
- `MemoryBackend` 实现了 `Level0`。
- `Level0` 在 `Level` 基础上扩展了 `batch_put`，作为写入入口。

---

### 3. TensorStore::insert_batch 做了什么

`TensorStore::insert_batch` 的代码是：

```cpp
Status TensorStore::insert_batch(size_t n,
                                 const Index* indicies,
                                 const uint8_t* values) {
    return static_cast<Level0*>(levels_[0].get())
        ->batch_put(n, indicies, values);
}
```

位置：`store/embedding/tensor_store.cc:63`

这里基本不做业务逻辑，只做一件事：

```text
把写入请求转发给第 0 层 Level0。
```

为什么可以直接 `static_cast<Level0*>`？

因为 `TensorStore` 构造时已经校验过：

```cpp
if (dynamic_cast<Level0*>(levels_[0].get()) == nullptr) {
    throw std::logic_error(
        "TensorStore: levels_[0] must be a Level0");
}
```

位置：`store/embedding/tensor_store.cc:31`

也就是说，构造时已经保证 `levels_[0]` 一定是 `Level0`，运行时 `insert_batch` 就可以用 `static_cast`，避免每次写入都做 `dynamic_cast`。

---

### 4. MemoryBackend::batch_put 的详细路径

`MemoryBackend::batch_put` 是 Memory 层真正处理写入的地方。

代码位置：`store/embedding/storage/memory/memory_backend.cc:86`

函数签名：

```cpp
Status MemoryBackend::batch_put(size_t n,
                                const Index* indicies,
                                const uint8_t* values)
```

入参含义：

- `n`：本批写入多少条。
- `indicies`：长度为 `n` 的 Index 数组，每个元素包含 `fid` 和 `modify_time`。
- `values`：长度为 `n * value_size_` 的连续 value buffer。

每条 value 的位置是：

```text
第 i 条 value 起始地址 = values + i * value_size_
```

---

### 5. batch_put 第一步：参数检查

代码：

```cpp
if (n > 0 && (indicies == nullptr || values == nullptr)) {
    return Status::kInvalidArgument;
}
```

位置：`store/embedding/storage/memory/memory_backend.cc:89`

含义：

```text
如果本批确实有数据要写，indicies 和 values 都不能为空。
```

如果 `n == 0`，则允许 `indicies == nullptr` 或 `values == nullptr`，因为没有实际数据需要访问。

---

### 6. batch_put 第二步：加写锁

代码：

```cpp
std::unique_lock<std::shared_mutex> lk(mu_);
```

位置：`store/embedding/storage/memory/memory_backend.cc:93`

这里拿的是独占锁，也就是写锁。

它会和以下操作互斥：

- 业务查询 `MemoryBackend::batch_get` 的共享锁。
- 后台 compact 提交 `MemoryReader::commit` 的写锁。
- 其他并发写入 `MemoryBackend::batch_put` 的写锁。

所以当前 Memory 层并发模型是：

```text
多个 lookup 可以并发。
insert 和 lookup 互斥。
insert 和 insert 互斥。
insert 和 MemoryReader::commit 互斥。
```

---

### 7. batch_put 第三步：逐条处理本批写入

核心循环：

```cpp
for (size_t i = 0; i < n; ++i) {
    const uint64_t fid = indicies[i].fid;
    const uint64_t mtime = indicies[i].modify_time;
    ...
}
```

位置：`store/embedding/storage/memory/memory_backend.cc:95`

每一条写入都会提取：

- `fid`
- `modify_time`
- 对应 value buffer

value buffer 地址是：

```cpp
values + i * value_size_
```

从数据结构角度看，这个循环里最核心的 map 操作是：

```cpp
auto it = active_.find(fid);
```

也就是每条写入先在 `active_` 这张 `std::unordered_map<uint64_t, Slot>` 里查一次。

因此，单条写入的主路径成本大致是：

```text
1 次 active_.find(fid)                  平均 O(1)
+ 可能的 value memcpy / vector assign   O(value_size_)
+ 新 fid 时可能 active_.emplace         平均 O(1)，但可能触发 rehash
+ 新 fid 插入后 size()/empty() 判断     O(1)
```

本批 `n` 条写入整体平均复杂度可以粗略看成：

```text
O(n) 次 hash 查询 + O(写入条数 * value_size_) 的 value 拷贝
```

但要注意两个可能导致延迟尖刺的点：

1. `active_.emplace(...)` 可能触发 `unordered_map` rehash。
2. `evicted_ = std::move(active_)` 后，后续 `active_` 重新增长时，如果没有提前 `reserve(capacity_)`，也可能再次扩容 / rehash。

---

### 8. batch_put 情况一：active_ 中已有 fid，且写入过旧

首先查 `active_`：

```cpp
auto it = active_.find(fid);
```

位置：`store/embedding/storage/memory/memory_backend.cc:99`

这里的 `find` 是 `std::unordered_map::find`：

```text
平均复杂度：O(1)
最坏复杂度：O(active_.size())
```

执行过程可以理解成：

```text
fid -> hash(fid) -> 定位 bucket -> 在 bucket 链上比较 fid
```

如果找到，返回指向对应 `Slot` 的 iterator；如果没找到，返回 `active_.end()`。

如果 `active_` 中已经有这个 fid，并且已有记录的 `modify_time` 大于等于本次写入的 `mtime`：

```cpp
if (it != active_.end() && it->second.modify_time >= mtime) {
    std::cerr << "MemoryBackend::batch_put: drop stale write "
              << "fid=" << fid
              << " incoming_mtime=" << mtime
              << " existing_mtime=" << it->second.modify_time
              << std::endl;
    continue;
}
```

位置：`store/embedding/storage/memory/memory_backend.cc:100`

则认为这是过期写入，直接丢弃。

这里有几个细节：

1. 只检查 `active_`，没有检查 `evicted_`。
2. `modify_time` 倒退或相等，都算 stale write。
3. stale write 不返回错误，只打日志并继续处理本批下一条。
4. 本条被丢弃，不会写入 Memory。
5. 这条路径没有 `emplace`，不会新增 unordered_map node，也不会触发 rehash。
6. 但这里有日志输出，若 stale write 很多，`std::cerr` 本身可能比 `find` 更影响性能。

调用路径状态：

```text
MemoryBackend::batch_put
  -> active_.find(fid)
  -> active_ 命中
  -> existing.modify_time >= incoming.modify_time
  -> drop stale write
  -> continue 下一条
```

---

### 9. batch_put 情况二：active_ 中已有 fid，且写入更新

如果 `active_` 里已有这个 fid，但本次 `modify_time` 更新，则直接覆盖：

```cpp
if (it != active_.end()) {
    it->second.modify_time = mtime;
    std::memcpy(it->second.value.data(),
                values + i * value_size_,
                value_size_);
    continue;
}
```

位置：`store/embedding/storage/memory/memory_backend.cc:110`

这条路径的特点：

- 不新增 key。
- 不增加 `active_.size()`。
- 不触发容量检查。
- 不触发 active 到 evicted 的翻转。
- 只是更新已有 `Slot` 的 `modify_time` 和 `value`。
- 不会触发 `unordered_map` rehash，因为没有插入新 node。

这条路径的主要成本是：

```text
active_.find(fid) 平均 O(1)
+ memcpy(value_size_) O(value_size_)
```

也就是说，如果 value 很大，覆盖已有 fid 时，真正主要成本可能不是 hash 查找，而是 value 拷贝。

调用路径状态：

```text
MemoryBackend::batch_put
  -> active_.find(fid)
  -> active_ 命中
  -> existing.modify_time < incoming.modify_time
  -> 更新 Slot.modify_time
  -> memcpy 覆盖 Slot.value
  -> continue 下一条
```

---

### 10. batch_put 情况三：active_ 中没有 fid，且 active_ 已满

如果 `active_` 中没有这个 fid，说明这是新 fid。

新 fid 写入前先检查 `active_` 是否已经满：

```cpp
if (active_.size() == capacity_) {
    return Status::kNoSpace;
}
```

位置：`store/embedding/storage/memory/memory_backend.cc:122`

这里的 `active_.size()` 是 `std::unordered_map::size()`：

```text
复杂度：O(1)
```

它通常只是读取容器内部维护的元素计数，不会遍历整张 map。

为什么这里满了就直接返回？

因为按照当前设计，`active_.size() == capacity_` 但还没有翻转，说明上一轮翻转条件没有满足。上一轮翻转条件是：

```cpp
active_.size() == capacity_ && evicted_.empty()
```

位置：`store/embedding/storage/memory/memory_backend.cc:134`

所以如果现在进入新 fid 写入前发现 `active_` 已满，通常意味着：

```text
active_ 已满
evicted_ 非空
上一轮 evicted_ 还没有被 compactor 下推并清空
不能再次翻转
只能返回 kNoSpace
```

注意注释里明确说：

```cpp
// 已写入的条目不回滚。
```

位置：`store/embedding/storage/memory/memory_backend.cc:121`

这意味着如果一个 batch 前半部分已经写入成功，后面遇到 `kNoSpace`，前面已写入的数据不会撤销。

调用路径状态：

```text
MemoryBackend::batch_put
  -> active_.find(fid)
  -> active_ 未命中
  -> active_.size() == capacity_
  -> return Status::kNoSpace
```

---

### 11. batch_put 情况四：active_ 中没有 fid，且 active_ 未满

如果是新 fid，并且 `active_` 还有空间，则构造新 Slot：

```cpp
Slot slot;
slot.modify_time = mtime;
slot.value.assign(values + i * value_size_,
                  values + (i + 1) * value_size_);
active_.emplace(fid, std::move(slot));
```

位置：`store/embedding/storage/memory/memory_backend.cc:126`

这里的 `value.assign(...)` 会把对应 value bytes 拷贝进 `std::vector<uint8_t>`。

这里涉及两类成本：

1. `slot.value.assign(...)`

   ```text
   复杂度：O(value_size_)
   ```

   它会为该条 value 准备 `std::vector<uint8_t>` 存储，并拷贝 `value_size_` 个字节。

2. `active_.emplace(fid, std::move(slot))`

   ```text
   平均复杂度：O(1)
   最坏复杂度：O(active_.size())
   ```

   `emplace` 会把新 fid 插入 `active_`。如果当前 bucket 数不够、负载因子过高，`unordered_map` 可能触发 rehash：

   ```text
   重新分配 bucket 数组
   -> 重新把已有 node 挂到新 bucket 上
   -> 单次插入耗时变大，造成延迟尖刺
   ```

   对读多写少场景来说，虽然写入不频繁，但如果某次 insert 触发 rehash，会持有 `mu_` 写锁更久，从而阻塞并发 lookup。

调用路径状态：

```text
MemoryBackend::batch_put
  -> active_.find(fid)
  -> active_ 未命中
  -> active_.size() < capacity_
  -> 构造 Slot
  -> 拷贝 value
  -> active_.emplace(fid, slot)
```

---

### 12. batch_put 插入新 fid 后：检查是否需要翻转

新 fid 插入 `active_` 后，会立即检查是否达到容量：

```cpp
if (active_.size() == capacity_ && evicted_.empty()) {
    evicted_ = std::move(active_);
    active_.clear();
}
```

位置：`store/embedding/storage/memory/memory_backend.cc:132`

这里是 Memory 层写入路径最关键的状态切换。

这里涉及几个 map 操作：

1. `active_.size()`

   ```text
   O(1)，判断 active_ 当前元素个数是否达到 capacity_。
   ```

2. `evicted_.empty()`

   ```text
   O(1)，判断 evicted_ 是否为空。
   ```

3. `evicted_ = std::move(active_)`

   ```text
   通常接近 O(1)，因为 unordered_map 的 move assignment 通常转移桶数组和 node 所有权，
   不是逐条拷贝 fid / Slot / value。
   ```

   这一步之后，原来 `active_` 里的节点所有权转移给 `evicted_`。

4. `active_.clear()`

   ```text
   对 move 后的 active_ 执行 clear。
   正常情况下 move 后 active_ 已经为空或处于有效但未指定状态，clear 用来确保 active_ 为空。
   ```

注意：`std::move(active_)` 只是转移 `unordered_map` 自身的内部资源，不会把每个 `Slot.value` 的字节重新拷贝一遍。因此翻转比“逐条复制 active_ 到 evicted_”便宜很多。

但也要注意一个性能点：

```text
move 后的 active_ 可能不再保留原 bucket 容量。
后续 active_ 重新插入新 fid 时，可能重新分配 bucket 并 rehash。
如果希望减少这种尖刺，可以考虑在翻转后对 active_ reserve(capacity_)。
```

#### 12.1 如果 active_ 没满

状态：

```text
active_.size() < capacity_
```

则不翻转，继续处理下一条。

#### 12.2 如果 active_ 满了，但 evicted_ 非空

状态：

```text
active_.size() == capacity_
evicted_.empty() == false
```

也不翻转。

但注意，正常情况下，在写入新 fid 前已经有：

```cpp
if (active_.size() == capacity_) return Status::kNoSpace;
```

所以“插入后 active_ 满且 evicted_ 非空”的状态，表示刚好本次插入把 `active_` 填满，但由于 `evicted_` 非空，不能翻转。此时本次 `batch_put` 还能继续循环；如果后面还有新 fid，再进入前置检查时就会返回 `kNoSpace`。

从 map 操作角度看，这个状态下 `active_` 已经达到 `capacity_`，后续再遇到新 fid 时不会再执行 `emplace`，而是在前置容量检查处直接返回 `kNoSpace`。因此不会无限制扩张 `active_`。

#### 12.3 如果 active_ 满了，且 evicted_ 为空

状态：

```text
active_.size() == capacity_
evicted_.empty() == true
```

执行翻转：

```text
evicted_ = std::move(active_)
active_.clear()
```

翻转后：

```text
active_ 变空，可以继续接收后续写入
evicted_ 持有刚才那一批写满的数据，等待 compactor 下推
```

这里的关键点是：

```text
evicted_ 接管的是原 active_ 的 unordered_map 内容。
lookup_batch 后续查 evicted_ 时，查到的就是这批刚翻转出来的数据。
```

调用路径状态：

```text
插入新 fid 成功
  -> active_.size() == capacity_
  -> evicted_.empty() == true
  -> evicted_ = std::move(active_)
  -> active_.clear()
  -> 继续处理 batch 后续条目
```

---

### 13. batch_put 正常结束

如果循环处理完所有 `n` 条，没有遇到 `kInvalidArgument` 或 `kNoSpace`，则返回：

```cpp
return Status::kOk;
```

位置：`store/embedding/storage/memory/memory_backend.cc:140`

完整成功路径可以概括为：

```text
TensorStore::insert_batch
  -> MemoryBackend::batch_put
     -> 参数检查
     -> 加写锁
     -> for each item:
        -> 查 active_
        -> 如果 active_ 有旧版本且 mtime 更新：覆盖
        -> 如果 active_ 有新版本或相同版本：丢弃 stale write
        -> 如果 active_ 没有该 fid：
           -> active_ 满则 kNoSpace
           -> active_ 未满则插入
           -> 插入后如果 active_ 满且 evicted_ 空：翻转到 evicted_
     -> 返回 kOk
```

---

### 14. insert_batch 的几个重要语义

#### 14.1 只写 Memory 层

`insert_batch` 不直接写 SSD。

它只写第 0 层 Memory：

```text
TensorStore::insert_batch
  -> levels_[0]->batch_put
  -> MemoryBackend::batch_put
```

Memory 写满后，只是翻转到 `evicted_`。

真正写 SSD 是后台 compactor 后续异步做的。

#### 14.2 active_ 和 evicted_ 都对 lookup 可见

写入如果还在 `active_`，lookup 能查到。

写满翻转到 `evicted_` 后，在 compactor 清空之前，lookup 也能查到。

这由 `MemoryBackend::batch_get` 决定，见后文。

#### 14.3 kNoSpace 不回滚本 batch 已写入部分

如果本批写入中途返回 `kNoSpace`，已经写入或覆盖的条目不会回滚。

对应注释：`store/embedding/storage/memory/memory_backend.cc:119`

#### 14.4 modify_time 只和 active_ 中已有记录比较

当前 `batch_put` 只查 `active_`：

```cpp
auto it = active_.find(fid);
```

位置：`store/embedding/storage/memory/memory_backend.cc:99`

没有在写入时查 `evicted_` 或 SSD。

所以写入路径的“过期写丢弃”只针对 `active_` 中已有 fid。

为什么 `batch_put` 只查 `active_`？核心原因是当前 MemoryBackend 把两个 map 分成了两个角色：

```text
active_  : 当前可写 buffer，业务 insert_batch 只写这里。
evicted_ : 已经翻转出来、等待 compactor 下推的冻结 buffer，业务写入不再修改它。
```

也就是说，`evicted_` 不是“另一个可写 map”，而是“上一轮写满后冻结下来的待下推快照”。如果 `batch_put` 也去查 / 改 `evicted_`，会带来几个问题：

1. **evicted_ 不再稳定**

   后台 compact 会创建 `MemoryReader` 读取 `evicted_`。当前设计希望 `evicted_` 在等待下推期间键值集合稳定，业务写入不再修改它。这样 `MemoryReader` 构造时可以把 `evicted_` 拷贝到自己的 buffer，后续迭代不需要一直持有 backend 锁。

2. **可能引入丢更新风险**

   假设 `MemoryReader` 已经把 `evicted_` 拷贝出来，业务线程又更新了 `evicted_` 里的某个 fid，最后 `MemoryReader::commit()` 清空 `evicted_`。如果没有额外版本检查 / copy-on-write / 增量追踪，这次业务更新就可能被清掉。

3. **写入路径会变长**

   当前每条写入只做一次：

   ```cpp
   active_.find(fid);
   ```

   平均是 O(1)。如果还查 `evicted_`，active miss 的路径就会变成：

   ```text
   active_.find(fid)
   evicted_.find(fid)
   ```

   写入持有的是 `mu_` 写锁，路径越长，lookup 被阻塞的时间越长。

4. **容量和状态机更复杂**

   当前容量模型很简单：

   ```text
   active_.size() <= capacity_
   evicted_ 是上一轮完整 buffer
   active_ 满且 evicted_ 为空时，active_ 整体 move 到 evicted_
   ```

   如果允许写 `evicted_`，就要定义是否允许往 `evicted_` 插新 fid、是否允许只更新已有 fid、更新后的数据如何和已被 reader 拷贝的数据同步等问题。

因此，当前设计选择：

```text
batch_put 只查 / 写 active_
batch_get 先查 active_，再查 evicted_
compactor 只读取 evicted_ 并在下推成功后清空 evicted_
```

如果同一个 fid 同时存在于 `active_` 和 `evicted_`，lookup 会先查 `active_`，因此返回 `active_` 中的新版本：

```text
active_  : fid=100 新版本
evicted_ : fid=100 老版本

lookup_batch
  -> active_.find(100) 命中
  -> 返回 active_ 新版本
  -> 不再使用 evicted_ 老版本
```

所以这是一种取舍：允许同 fid 短期在 `active_` / `evicted_` 中重复存在，用查询优先级保证可见版本正确，换来写入路径和 compact 路径更简单。

#### 14.5 insert_batch / lookup_batch 的同步路径里不调用 commit

这里需要特别说明：

> `insert_batch` 和 `lookup_batch` 这两个业务接口本身的同步调用路径里，**都不会直接调用 `commit()`**。

也就是说，业务线程调用：

```text
TensorStore::insert_batch(...)
```

时，同步链路只到：

```text
TensorStore::insert_batch
  -> MemoryBackend::batch_put
     -> 写 active_
     -> 必要时 active_ move 到 evicted_
     -> 返回 Status
```

不会在这个业务线程里继续调用：

```text
MemoryReader::commit
SsdWriter::commit
```

同理，业务线程调用：

```text
TensorStore::lookup_batch(...)
```

时，同步链路只到：

```text
TensorStore::lookup_batch
  -> MemoryBackend::batch_get
     -> 查 active_
     -> 查 evicted_
     -> 命中则拷贝 value，更新 miss_flags
  -> 必要时继续查后续层
  -> 返回 Status
```

也不会调用：

```text
MemoryReader::commit
SsdWriter::commit
```

`commit()` 属于 **compact 后台路径**，不是 `insert_batch` / `lookup_batch` 的业务同步路径。

更完整地说，`insert_batch` 只负责把数据写进 Memory：

```text
业务线程 insert_batch
  -> 写入 active_
  -> active_ 满时翻转到 evicted_
  -> 返回
```

之后由后台 compactor 线程异步发现 `evicted_` 非空：

```text
后台 compactor 线程
  -> MemoryBackend::high_space_usage
     -> 判断 evicted_ 非空
  -> Compactor::push_down
     -> MemoryBackend::get_compact_reader
        -> 创建 MemoryReader
     -> SsdBackend::get_compact_writer
        -> 创建 SsdWriter
     -> MemoryReader::batch_get
        -> 读出 evicted_ 快照
     -> SsdWriter::batch_put
        -> 写入 SSD 未提交区域
     -> SsdWriter::commit
        -> 让 SSD 数据对 lookup 可见
     -> MemoryReader::commit
        -> 清空 MemoryBackend::evicted_
```

所以，如果把“由一次 `insert_batch` 触发的数据最终落到 SSD 并释放 Memory backlog”也算进**异步后续链路**，那确实会用到 `commit()`；但如果只看 `insert_batch` 函数本身的同步调用栈，则不会用到 `commit()`。

可以把它理解成两段：

```text
第一段：业务同步路径
  insert_batch / lookup_batch
  不调用 commit

第二段：后台 compact 异步路径
  push_down / drain_and_commit
  会调用 writer.commit 和 reader.commit
```

---

## 3. lookup_batch 调用路径

#### 15.1 总调用链

`lookup_batch` 的业务调用链如下：

```text
业务方
  -> TensorStore::lookup_batch(n, fids, values, miss_flags)
     -> 初始化 miss_flags 全部为 true
     -> level[0]->batch_get(...)
        -> MemoryBackend::batch_get(...)
     -> 如果还有 miss，再查 level[1]
        -> SsdBackend::batch_get(...)
     -> 如果全部命中，提前退出
```

本文重点说明 Memory 层，也就是：

```text
TensorStore::lookup_batch
  -> MemoryBackend::batch_get
```

---

### 16. TensorStore::lookup_batch 做了什么

代码：

```cpp
Status TensorStore::lookup_batch(size_t n,
                                 const uint64_t* fids,
                                 uint8_t* values,
                                 bool* miss_flags) {
    if (n > 0 && (fids == nullptr || values == nullptr ||
                  miss_flags == nullptr)) {
        return Status::kInvalidArgument;
    }
    for (size_t i = 0; i < n; ++i) miss_flags[i] = true;

    for (auto& level : levels_) {
        Status s = level->batch_get(n, fids, values, miss_flags);
        if (s != Status::kOk) return s;
        bool any_miss = false;
        for (size_t i = 0; i < n; ++i) {
            if (miss_flags[i]) { any_miss = true; break; }
        }
        if (!any_miss) break;
    }
    return Status::kOk;
}
```

位置：`store/embedding/tensor_store.cc:70`

这个函数主要做四件事：

1. 参数检查。
2. 把所有 `miss_flags[i]` 初始化为 `true`。
3. 按层依次调用 `level->batch_get`。
4. 如果所有 fid 都命中了，就提前退出，不再查后续层。

---

### 17. lookup_batch 第一步：参数检查

代码：

```cpp
if (n > 0 && (fids == nullptr || values == nullptr ||
              miss_flags == nullptr)) {
    return Status::kInvalidArgument;
}
```

位置：`store/embedding/tensor_store.cc:74`

含义：

```text
如果 n > 0，那么 fids / values / miss_flags 都不能为空。
```

---

### 18. lookup_batch 第二步：初始化 miss_flags

代码：

```cpp
for (size_t i = 0; i < n; ++i) miss_flags[i] = true;
```

位置：`store/embedding/tensor_store.cc:78`

这一步非常重要。

`miss_flags` 是跨层查询的状态数组：

```text
miss_flags[i] == true
  表示第 i 个 fid 还没查到，后续层还需要继续查。

miss_flags[i] == false
  表示第 i 个 fid 已经在某一层命中，后续层应该跳过。
```

初始化为 `true` 表示：

```text
一开始所有 fid 都还没有命中。
```

---

### 19. lookup_batch 第三步：按层查询

代码：

```cpp
for (auto& level : levels_) {
    Status s = level->batch_get(n, fids, values, miss_flags);
    if (s != Status::kOk) return s;
    ...
}
```

位置：`store/embedding/tensor_store.cc:80`

第一轮 `level` 是 `levels_[0]`，也就是 MemoryBackend。

所以第一轮调用链是：

```text
TensorStore::lookup_batch
  -> levels_[0]->batch_get(n, fids, values, miss_flags)
     -> MemoryBackend::batch_get(n, fids, values, miss_flags)
```

---

### 20. MemoryBackend::batch_get 的详细路径

`MemoryBackend::batch_get` 是 Memory 层真正查询的地方。

代码位置：`store/embedding/storage/memory/memory_backend.cc:143`

函数签名：

```cpp
Status MemoryBackend::batch_get(size_t n,
                                const uint64_t* fids,
                                uint8_t* values,
                                bool* miss_flags)
```

入参含义：

- `n`：本批查询多少个 fid。
- `fids`：长度为 `n` 的 fid 数组。
- `values`：长度为 `n * value_size_` 的输出 buffer。
- `miss_flags`：长度为 `n` 的命中状态数组。

---

### 21. batch_get 第一步：参数检查

代码：

```cpp
if (n > 0 && (fids == nullptr || values == nullptr || miss_flags == nullptr)) {
    return Status::kInvalidArgument;
}
```

位置：`store/embedding/storage/memory/memory_backend.cc:147`

含义：

```text
如果 n > 0，则 fids / values / miss_flags 都不能为空。
```

---

### 22. batch_get 第二步：加共享锁

代码：

```cpp
std::shared_lock<std::shared_mutex> lk(mu_);
```

位置：`store/embedding/storage/memory/memory_backend.cc:151`

这里拿的是共享锁，也就是读锁。

并发语义：

```text
多个 MemoryBackend::batch_get 可以并发。
MemoryBackend::batch_get 和 MemoryBackend::batch_put 互斥。
MemoryBackend::batch_get 和 MemoryReader::commit 互斥。
```

这保证了查询期间 `active_` 和 `evicted_` 不会被写线程或 commit 线程修改。

---

### 23. batch_get 第三步：逐个 fid 查询

核心循环：

```cpp
for (size_t i = 0; i < n; ++i) {
    if (!miss_flags[i]) continue;

    auto it = active_.find(fids[i]);
    if (it == active_.end()) {
        it = evicted_.find(fids[i]);
        if (it == evicted_.end()) continue;
    }
    std::memcpy(values + i * value_size_,
                it->second.value.data(),
                value_size_);
    miss_flags[i] = false;
}
```

位置：`store/embedding/storage/memory/memory_backend.cc:153`

这个循环对每个 fid 执行以下逻辑。

从 `unordered_map` 操作角度看，单个 fid 的 Memory 查询最多会做两次 hash 查找：

```text
1. active_.find(fid)    平均 O(1)
2. 如果 active_ 未命中，再 evicted_.find(fid)    平均 O(1)
```

因此：

```text
active_ 命中：通常只需要 1 次 unordered_map::find
active_ 未命中但 evicted_ 命中：需要 2 次 unordered_map::find
Memory 完全 miss：也需要 2 次 unordered_map::find
```

每次命中后还会做一次：

```text
memcpy(value_size_)
```

所以 Memory 查询的平均成本可以粗略理解成：

```text
O(n) 次 hash 查找 + O(命中条数 * value_size_) 的 value 拷贝
```

由于 `active_` 和 `evicted_` 都是 node-based `std::unordered_map`，查询时可能出现 bucket 到 node 的指针跳转；这对大量 lookup 的 CPU cache 友好性不如连续内存布局的 flat hash map。

---

### 24. batch_get 情况一：miss_flags[i] 已经是 false

代码：

```cpp
if (!miss_flags[i]) continue;
```

位置：`store/embedding/storage/memory/memory_backend.cc:154`

如果 `miss_flags[i] == false`，说明第 i 个 fid 已经在更上层命中过。

对于 Memory 层来说，它是第 0 层，正常情况下刚进入 Memory 时所有 `miss_flags` 都是 true。

但这个接口是通用 Level 接口，所以每层都遵守这个规则：

```text
miss_flags[i] == false
  -> 不需要查这个 fid
  -> 直接 continue
```

---

### 25. batch_get 情况二：active_ 命中

首先查 `active_`：

```cpp
auto it = active_.find(fids[i]);
```

位置：`store/embedding/storage/memory/memory_backend.cc:156`

这里的 `active_.find` 是一次 `unordered_map` 查询：

```text
平均复杂度：O(1)
最坏复杂度：O(active_.size())
```

命中 `active_` 是最快的 Memory 命中路径，因为不需要再查 `evicted_`。

如果命中，则直接拷贝 value：

```cpp
std::memcpy(values + i * value_size_,
            it->second.value.data(),
            value_size_);
miss_flags[i] = false;
```

位置：`store/embedding/storage/memory/memory_backend.cc:161`

调用路径状态：

```text
MemoryBackend::batch_get
  -> miss_flags[i] == true
  -> active_.find(fid)
  -> active_ 命中
  -> memcpy 到 values + i * value_size_
  -> miss_flags[i] = false
```

`active_` 优先级高于 `evicted_`。

如果同一个 fid 同时存在于 `active_` 和 `evicted_`，Memory 查询返回 `active_` 中的版本。

这背后的语义是：

```text
active_ 是更新的一轮内存写入；
evicted_ 是上一轮翻转出来、等待下推的数据；
同 fid 同时存在时，active_ 通常代表更新版本，所以优先返回 active_。
```

从性能角度看，`active_` 命中路径成本大致是：

```text
active_.find(fid) 平均 O(1)
+ memcpy(value_size_)
```

---

### 26. batch_get 情况三：active_ 未命中，evicted_ 命中

如果 `active_` 没找到，则继续查 `evicted_`：

```cpp
if (it == active_.end()) {
    it = evicted_.find(fids[i]);
    if (it == evicted_.end()) continue;
}
```

位置：`store/embedding/storage/memory/memory_backend.cc:157`

这里的 `evicted_.find` 也是一次 `unordered_map` 查询：

```text
平均复杂度：O(1)
最坏复杂度：O(evicted_.size())
```

但因为它是在 `active_` 未命中之后才执行，所以这条路径至少有两次 hash 查询：

```text
active_.find(fid) 未命中
evicted_.find(fid) 命中
```

所以它通常比 active_ 直接命中多一次 hash / bucket / node 访问。

如果 `evicted_` 命中，也会拷贝 value，并把 `miss_flags[i]` 置 false：

```cpp
std::memcpy(values + i * value_size_,
            it->second.value.data(),
            value_size_);
miss_flags[i] = false;
```

位置：`store/embedding/storage/memory/memory_backend.cc:161`

调用路径状态：

```text
MemoryBackend::batch_get
  -> miss_flags[i] == true
  -> active_.find(fid)
  -> active_ 未命中
  -> evicted_.find(fid)
  -> evicted_ 命中
  -> memcpy 到 values + i * value_size_
  -> miss_flags[i] = false
```

这说明 `evicted_` 虽然已经等待下推，但在被 compactor commit 清空前，仍然对业务 lookup 可见。

从数据生命周期角度看：

```text
active_ 写满后 move 到 evicted_
  -> evicted_ 仍然是 Memory 可查数据
  -> 后台 compactor 写入 SSD 并 commit 成功后
  -> MemoryReader::commit 才会 clear evicted_
```

因此，`evicted_` 是“等待下推”状态，不是“已经不可见”状态。

---

### 27. batch_get 情况四：active_ 和 evicted_ 都未命中

如果两个 map 都没有找到：

```cpp
if (it == evicted_.end()) continue;
```

位置：`store/embedding/storage/memory/memory_backend.cc:159`

则直接 `continue`。

这条路径的 map 成本是：

```text
active_.find(fid) 未命中    平均 O(1)
evicted_.find(fid) 未命中   平均 O(1)
```

也就是说，Memory miss 的情况下，通常会比 active_ 直接命中多一次 `evicted_` 查询。

未命中时不会写 `values[i]`，也不会改 `miss_flags[i]`，这样后续层才知道这个 fid 还需要继续查询。

此时不会修改：

- `values[i]`
- `miss_flags[i]`

也就是说：

```text
miss_flags[i] 仍然是 true
```

这样 `TensorStore::lookup_batch` 后续会继续查下一层，例如 SSD。

调用路径状态：

```text
MemoryBackend::batch_get
  -> miss_flags[i] == true
  -> active_.find(fid) 未命中
  -> evicted_.find(fid) 未命中
  -> continue
  -> miss_flags[i] 保持 true
```

---

### 28. MemoryBackend::batch_get 正常结束

循环结束后返回：

```cpp
return Status::kOk;
```

位置：`store/embedding/storage/memory/memory_backend.cc:167`

完整 Memory 查询路径可以概括为：

```text
MemoryBackend::batch_get
  -> 参数检查
  -> 加共享锁
  -> for each fid:
     -> 如果 miss_flags[i] == false：跳过
     -> 查 active_
        -> 命中：拷贝 value，miss_flags[i] = false
     -> active_ 未命中：查 evicted_
        -> 命中：拷贝 value，miss_flags[i] = false
     -> 两者都未命中：miss_flags[i] 保持 true
  -> 返回 kOk
```

从复杂度角度总结：

```text
设查询 n 个 fid：

最好情况：全部 active_ 命中
  -> n 次 active_.find
  -> n 次 value memcpy

次优情况：全部 evicted_ 命中
  -> n 次 active_.find miss
  -> n 次 evicted_.find hit
  -> n 次 value memcpy

Memory 全 miss：
  -> n 次 active_.find miss
  -> n 次 evicted_.find miss
  -> 不拷贝 value
  -> miss_flags 保持 true，继续查下一层
```

平均复杂度通常仍可视为 O(n)，但常数项受以下因素影响：

- `active_` / `evicted_` 的 bucket 数和负载因子。
- hash 分布是否均匀。
- 是否存在长 bucket 链。
- node-based unordered_map 的 cache miss。
- 命中后 `value_size_` 大小带来的 memcpy 成本。

---

### 29. TensorStore::lookup_batch 如何决定是否继续查 SSD

Memory 层返回后，`TensorStore::lookup_batch` 会检查是否还有 miss：

```cpp
bool any_miss = false;
for (size_t i = 0; i < n; ++i) {
    if (miss_flags[i]) { any_miss = true; break; }
}
if (!any_miss) break;
```

位置：`store/embedding/tensor_store.cc:83`

含义：

```text
如果所有 miss_flags[i] 都是 false：
  说明全部 fid 已经在 Memory 命中。
  直接 break，不查 SSD。

如果还有某些 miss_flags[i] 是 true：
  说明这些 fid 在 Memory 没找到。
  继续查下一层，例如 SSD。
```

所以一次 lookup 的层级行为是：

```text
先查 Memory
  -> 命中的 fid：miss_flags 置 false，后续层跳过
  -> 未命中的 fid：miss_flags 保持 true，继续查 SSD
```

---

### 30. lookup_batch 的完整成功路径示例

假设查询 4 个 fid：

```text
fids = [10, 20, 30, 40]
```

初始：

```text
miss_flags = [true, true, true, true]
```

Memory 状态：

```text
active_  有 fid 10
evicted_ 有 fid 20
Memory 没有 fid 30 / 40
SSD      有 fid 30
所有层都没有 fid 40
```

#### 30.1 查 MemoryBackend::batch_get

查询后：

```text
fid 10 active_ 命中   -> values[0] 写入，miss_flags[0] = false
fid 20 evicted_ 命中  -> values[1] 写入，miss_flags[1] = false
fid 30 Memory 未命中  -> miss_flags[2] 保持 true
fid 40 Memory 未命中  -> miss_flags[3] 保持 true
```

此时：

```text
miss_flags = [false, false, true, true]
```

#### 30.2 TensorStore 发现还有 miss，继续查 SSD

SSD 层只会处理 `miss_flags[i] == true` 的条目。

```text
fid 10 miss_flags false -> SSD 跳过
fid 20 miss_flags false -> SSD 跳过
fid 30 miss_flags true  -> SSD 查询，命中后 miss_flags[2] = false
fid 40 miss_flags true  -> SSD 查询，仍未命中，miss_flags[3] 保持 true
```

最终：

```text
miss_flags = [false, false, false, true]
```

含义：

```text
10 命中 Memory active_
20 命中 Memory evicted_
30 命中 SSD
40 全层 miss
```

---

### 31. insert_batch 和 lookup_batch 的并发关系

Memory 层使用 `std::shared_mutex`：

- `insert_batch -> MemoryBackend::batch_put` 拿写锁。
- `lookup_batch -> MemoryBackend::batch_get` 拿读锁。

代码位置：

- 写锁：`store/embedding/storage/memory/memory_backend.cc:93`
- 读锁：`store/embedding/storage/memory/memory_backend.cc:151`

并发矩阵：

| 操作 A | 操作 B | 是否可以并发 | 原因 |
|---|---|---:|---|
| lookup_batch | lookup_batch | 可以 | 都拿共享锁 |
| lookup_batch | insert_batch | 不可以 | 读锁和写锁互斥 |
| insert_batch | insert_batch | 不可以 | 写锁和写锁互斥 |
| lookup_batch | MemoryReader::commit | 不可以 | lookup 读锁，commit 写锁 |
| insert_batch | MemoryReader::commit | 不可以 | 都是写锁 |

这个设计适合第一版读多写少场景：

```text
读多时，多个 lookup 可以并发。
写少时，偶发 insert 拿写锁阻塞读的影响相对可控。
```

但它也意味着：

```text
大 batch insert 会持有写锁较久，期间 Memory lookup 会被阻塞。
```

---

### 32. insert_batch 和 lookup_batch 与 active_ / evicted_ 的关系

#### 32.1 insert_batch 只写 active_

`insert_batch` 最终只会写 `active_`。

具体表现：

- 更新已有 fid：只更新 `active_` 中的记录。
- 新 fid：插入 `active_`。
- `active_` 满且 `evicted_` 为空：整体 move 到 `evicted_`。
- 不直接写 SSD。

#### 32.2 lookup_batch 同时查 active_ 和 evicted_

`lookup_batch` 到 Memory 层时，会：

1. 先查 `active_`。
2. 再查 `evicted_`。
3. active 优先于 evicted。

代码位置：`store/embedding/storage/memory/memory_backend.cc:156`

#### 32.3 evicted_ 的可见性

`evicted_` 表示“已经被踢出 active，等待下推”的数据。

但在 compactor 清空之前，它仍然对 lookup 可见。

所以状态是：

```text
active_  : 当前写入中的热数据，可查
evicted_ : 等待下推的数据，可查
SSD      : 已下推并提交的数据，可查
```

当 compactor 成功把 `evicted_` 写入 SSD，并且 writer commit 成功后，才会调用 `MemoryReader::commit` 清空 `evicted_`。

---

### 33. insert_batch 路径总结

`insert_batch` 总结版：

```text
TensorStore::insert_batch
  -> static_cast<Level0*>(levels_[0].get())->batch_put
     -> MemoryBackend::batch_put
        -> 参数检查
        -> 拿写锁
        -> 遍历每条写入
           -> 查 active_
           -> active_ 命中且旧写入：丢弃
           -> active_ 命中且新写入：覆盖 value
           -> active_ 未命中：
              -> active_ 满：返回 kNoSpace
              -> active_ 未满：插入新 Slot
              -> 插入后 active_ 满且 evicted_ 空：active_ 翻转到 evicted_
        -> 返回 kOk
```

核心状态变化：

```text
insert_batch 只直接修改 active_
active_ 写满后 move 到 evicted_
evicted_ 后续由 compactor 下推
```

---

### 34. lookup_batch 路径总结

`lookup_batch` 总结版：

```text
TensorStore::lookup_batch
  -> 参数检查
  -> miss_flags 全部置 true
  -> 遍历 levels_
     -> 第一层 MemoryBackend::batch_get
        -> 参数检查
        -> 拿共享锁
        -> 遍历每个 fid
           -> miss_flags false：跳过
           -> 查 active_
              -> 命中：拷贝 value，miss_flags 置 false
           -> active_ 未命中：查 evicted_
              -> 命中：拷贝 value，miss_flags 置 false
           -> 两者都未命中：miss_flags 保持 true
     -> TensorStore 检查是否还有 miss
        -> 没有 miss：提前结束
        -> 还有 miss：继续查下一层
  -> 返回 kOk
```

核心查询顺序：

```text
Memory active_ 优先
  -> Memory evicted_ 次之
     -> 后续层，例如 SSD
```

---

### 35. 一句话总结

`insert_batch` 和 `lookup_batch` 在 Memory 层的核心关系是：

```text
insert_batch：写 active_，active_ 满后翻到 evicted_
lookup_batch：先查 active_，再查 evicted_，Memory miss 才继续查 SSD
```

并发控制是：

```text
insert_batch 拿写锁
lookup_batch 拿读锁
多个 lookup 可以并发
insert 会阻塞 lookup
```
