1. std::unordered_map

bucket 数组 + 链表节点
链表法特点：冲突元素都挂在桶内链上，不看完整条链，无法确认“不存在”。

bucket数组
  ├─ bucket0 -> node(k1,v1) -> node(k2,v2) -> ...
  ├─ bucket1 -> node(k1_,v1_) -> node(k2_,v2_) -> ...
  └─ ...

内存模型: 
典型实现是 bucket 数组 + 链式节点。key 经过 hash 后映射到某个 bucket，落入同一 bucket 的元素通过链表或类似节点结构组织。bucket 数组通常连续，但元素 node 通常分散在堆上，因此整体内存不连续。
std::unordered_map rehash 时主要是重新分配 bucket 数组、重新挂链表，但node 本身不移动，所以元素 node 的地址通常不会变。

可以把一个 `std::unordered_map<fid, Slot>` 粗略想象成下面这样：

```
unordered_map object
├── bucket 数组指针
│   ├── bucket[0] -> node*
│   ├── bucket[1] -> node*
│   ├── bucket[2] -> nullptr
│   └── ...
├── bucket_count
├── size
├── hasher
├── key_equal
├── allocator
└── node 链表 / node 内存
    ├── node(fid=1, Slot)
    ├── node(fid=2, Slot)
    └── node(fid=3, Slot)
```

上面这些名词的含义：

| 名词 | 含义 |
| --- | --- |
| `unordered_map object` | `std::unordered_map` 这个 C++ 对象本身。它不是直接把所有 key/value 连续塞在对象里，而是保存一些管理信息，例如 bucket 数组在哪里、有多少元素、怎么 hash、怎么比较 key、怎么分配内存等。 |
| `bucket 数组指针` | 指向 bucket 数组的指针。bucket 数组可以理解成“哈希表的目录”。通常这段数组是连续内存，每个 bucket 里保存一个指向链表节点的指针，或者保存实现内部需要的等价信息。 |
| `bucket[i]` | 第 `i` 个桶。key 先经过 `hasher` 算出 hash 值，再通过 `hash % bucket_count` 或类似方式定位到某个 bucket。同一个 bucket 里可能有 0 个、1 个或多个元素。 |
| `bucket[0] -> node*` | 表示第 0 个 bucket 里有元素，bucket 里记录了指向第一个 node 的指针。后续冲突元素通常通过 node 里的 next 指针继续串起来。 |
| `bucket[2] -> nullptr` | 表示第 2 个 bucket 当前为空，没有任何元素落在这个桶里。查找某个 key 时，如果它应该落到这个 bucket，而 bucket 是空的，就可以直接判定不存在。 |
| `bucket_count` | bucket 的数量，也就是 bucket 数组长度。bucket 越多，平均每个 bucket 里的元素越少，冲突链越短，但 bucket 数组自身占用内存也越多。`rehash` / `reserve` 会改变这个值。 |
| `size` | 当前 map 里实际存了多少个元素，也就是 key/value pair 的个数。比如插入了 3 个不同 fid，`size == 3`。 |
| `hasher` | 哈希函数对象，用来把 key 映射成一个整数 hash 值。例如这里的 key 如果是 `fid`，就会对 `fid` 算 hash，然后决定它落到哪个 bucket。 |
| `key_equal` | key 相等判断函数对象。hash 相同或落到同一个 bucket 只代表“可能是同一个 key”，最终还要用 `key_equal` 判断两个 key 是否真的相等。 |
| `allocator` | 内存分配器，负责给 bucket 数组、node 节点等申请和释放内存。默认通常是 `std::allocator`。 |
| `node` | 链表节点，通常保存一个元素，也就是一个 key/value pair，例如 `fid -> Slot`，同时还会保存指向下一个 node 的指针。不同标准库实现细节不同，但大体都是 node-based 结构。 |
| `node(fid=1, Slot)` | 一个具体元素节点。`fid=1` 是 key，`Slot` 是 value。对于当前 embedding memory backend 来说，可以把它理解成某个 fid 对应的一份内存层数据位置/内容信息。 |
| `node 链表 / node 内存` | 所有元素 node 所在的内存区域。逻辑上，同一个 bucket 下的 node 会串成链表；物理上，这些 node 往往是一次次单独分配在堆上的，不一定连续，所以查找时可能需要多次指针跳转。 |

一次查找大致是：先用 `hasher(fid)` 算 hash，再根据 `bucket_count` 定位到某个 `bucket[i]`，然后从这个 bucket 指向的第一个 `node` 开始，沿链表逐个用 `key_equal` 比较 fid；找到就返回对应的 `Slot`，走到链表末尾还没找到就说明不存在。

性能表现: 
查找、插入、删除平均 O(1)，但最坏可能退化到 O(n)。
读操作由于节点分散、内存不连续，指针跳转多，CPU cache 命中率较低，性能差。
写操作平均较快，但插入可能触发 rehash，rehash 代价较高，会造成性能尖刺。
可使用 reserve() 提前分配空间以减少 rehash。

适合场景:
希望使用标准库，减少第三方依赖；
不适合场景:
cache 敏感场景；延迟敏感场景，因为 rehash 可能造成尖刺；





2. folly::f14map

开放寻址（open addressing）+ 分组探测（group probing）+ 元数据标签（metadata tags）+ SIMD/位运算加速匹配 + 连续内存cache-friendly 的高性能哈希表
开放寻址法特点：元素按探测规则落在一串槽位中；若查找过程中先遇到空槽，说明该元素若存在本应已在此前出现，因此可直接判定不存在。
metadata 不是完整 key，也不是完整 hash，它通常只是 hash 的一小部分，比如 7~8 bit 的一个小标签（tag / fingerprint）。


Group 0
metadata: [ 0x21       ][ EMPTY ][ 0x35        ][ 0x21       ]
slots:    [ dog(k1):v1 ][ ---   ][ fish(k2):v2 ][ ant(k3):v3 ]
Group 1
metadata: [ EMPTY ][ 0x44        ][ EMPTY ][ 0x18        ]
slots:    [ ---   ][ bird(k4):v4 ][ ---   ][ goat(k5):v5 ]
Group 2
metadata: [ 0x21        ][ 0x52        ][ 0x19       ][ 0x35  ]
slots:    [ lion(k6):v6 ][ wolf(k7):v7 ][ cow(k8):v8 ][ cat   ]
Group 3
metadata: [ EMPTY ][ EMPTY ][ 0x35       ][ 0x77          ]
slots:    [ ---   ][ ---   ][ fox(k9):v9 ][ bear(k10):v10 ]

上面这张图是F14ValueMap的结构图，不是F14NodeMap的。

eg: 要找 key = "cat"; hash("cat") 算出来：起始组 = Group 2 , tag = 0x35 （完整 hash = 0x12345678 某些位 → 用来算 group index；另外几位 → 用来算 tag），用 SIMD / 位运算在 group 的 metadata 中快速筛选候选槽位（参见 [f14map §11 SIMD / 批量看 metadata](./f14map.md#11-什么叫-simd--批量看-metadata)）
    即，先用 hash 定位到某一组，再用 metadata 里的小 tag 快速筛出“可能匹配”的槽位，最后只对这些候选槽位做真正的 key 比较；找不到就按组继续探测。

内存模型:
1. metadata 连续存储；
2. slot 通常按 group 连续存储；
3. 查找时先扫 metadata，而不是直接比较 key；
4. 同一个 group 内多个槽位可以一次性用 SIMD / 位运算比较；
5. 相比链表法，指针跳转更少，cache 友好性更好。
6. F14NodeMap比元素地址F14ValueMap:更稳定，类似 std::unordered_map。
    F14ValueMap: key-value 直接存放在哈希表 slot 中；cache 友好；
    F14NodeMap:元素存放在单独 node 中；哈希表 slot 中更多是指针或间接引用；cache 友好性不如 ValueMap；但元素地址更稳定，类似 std::unordered_map 的使用体验。
    F14FastMap:Folly 根据 key/value 类型选择较合适的实现；通常作为默认高性能选择。

性能表现:
查找平均复杂度: O(1)，但实际表现通常比 std::unordered_map 好一些。因为 std::unordered_map 经常追指针；F14 更多是在连续内存中扫描 metadata 和 slot。
插入平均复杂度: O(1)，通常比 std::unordered_map 少很多单独 node 分配，尤其是 F14ValueMap 这类 flat/value 实现。但它也有 rehash 问题，同样建议使用 reserve() 提前分配空间以减少 rehash。
删除平均复杂度: O(1)，不过开放寻址删除比链表法复杂一些。因为如果简单把 slot 标记为空，可能会错误中断后续 key 的查找。所以开放寻址哈希表通常会使用：deleted/tombstone 标记。


适合场景:
读多写多都可以，尤其适合大量查找操作场景。
不适合场景:
数据量很小，小 vector 可能更简单更快；对 ABI、编译体积、依赖复杂度非常敏感；


| 容器 | 是否线程安全 | 特点 |
| --- | --- | --- |
| `std::unordered_map` | 否 | 标准库哈希表，单线程常用 |
| `std::unordered_map + mutex` | 是 | 简单，但并发性能一般 |
| `tbb::concurrent_hash_map` | 是 | 细粒度并发控制，多线程读写友好 |
| `folly::F14Map` | 否 | 单线程/外部同步下性能很高 |
| `std::map` | 否 | 有序，红黑树 |





3. tbb::concurrent_hash_map

node-based 哈希表 + bucket 分桶 + 链式冲突处理 + 细粒度读写锁 + accessor 持锁访问。
accessor: 我要写这个元素；对该元素加独占锁；accessor 活着期间，其他线程不能同时写这个元素；通常也不能同时读这个元素。
const_accessor: 我要只读这个元素；对该元素加共享读锁；多个 const_accessor 可以并发读；但不能和 accessor 写锁并发。

tbb::concurrent_hash_map 是一个面向多线程读写的 node-based 并发哈希表。
它通过 bucket 级别和元素级别的细粒度同步机制，让不同 key 的访问尽量并发执行。
它的优势是并发安全和多线程吞吐，缺点是 node 分散、cache 友好性一般、锁有开销、不是 lock-free。
适合多线程共享 map 的 find / insert / update 场景，不适合单线程极致性能、极致低延迟、有序遍历或长时间持锁的场景。

hash table
├─ bucket[0]  --lock---> node -> node -> node
├─ bucket[1]  --lock---> node
├─ bucket[2]  --lock---> nullptr
├─ bucket[3]  --lock---> node -> node
└─ ...

bucket[i] {
    lock;
    node* head;
}
这里的 lock 是 bucket lock，表示：这个 bucket 或这个 bucket 对应的链表结构受到一个锁保护。它的作用是保护这个 bucket 下的链表结构，避免多个线程同时修改链表导致数据结构损坏。

node {
    next pointer;
    key-value pair;
    per-node lock / item lock;
}
per-node lock / item lock = 每个哈希表元素对应的细粒度锁，用来保护这个元素的读写访问。accessor 持有写锁，const_accessor 持有读锁；访问不同 key 时可以并发，访问同一个 key 时会同步等待。

┌──────────────────────────────────────────────┐
│ bucket[0] ──lock──> node ──> node             │
│                    lock    lock              │
│                    kv      kv                │
│                                              │
│ bucket[1] ──lock──> node                      │
│                    lock                      │
│                    kv                        │
│                                              │
│ bucket[2] ──lock──> empty                     │
│                                              │
│ bucket[3] ──lock──> node ──> node ──> node    │
│                    lock    lock    lock      │
│                    kv      kv      kv        │
└──────────────────────────────────────────────┘
bucket lock：保护 bucket 链表结构
item/node lock：保护某个元素的 value 读写

内存模型:
1. bucket 表用于根据 hash 定位桶；
2. 同一个 bucket 内的元素通过链表或类似 node 结构组织；
3. 元素 node 通常分散在堆上，不是连续存储；
4. tbb::concurrent_hash_map 的重点不是极致连续内存布局，而是并发安全。它通过 bucket 级别和元素级别的细粒度同步，让不同线程访问不同 key 时尽量并发执行。
5. bucket lock 用来保护 bucket 下的链表结构，比如插入、删除、修改 next 指针；item/node lock 用来保护某个元素的 value 读写；
6. accessor / const_accessor 是 RAII 风格的持锁访问句柄；RAII就是用对象的生命周期管理资源：构造时获取资源，析构时释放资源。例如std::lock_guard, std::unique_lock, std::unique_ptr, std::shared_ptr, std::ifstream, std::ofstream, tbb::concurrent_hash_map::accessor, tbb::concurrent_hash_map::const_accessor。
7. node-based 结构使元素地址相对稳定，rehash / 扩容时通常主要调整 bucket 结构，而不是移动元素本体；
8. 但由于 node 分散存储，cache 友好性不如 F14ValueMap / flat_hash_map 这类连续内存哈希表。

性能表现:
1. 查找平均复杂度: O(1)
支持多线程并发查找；不同 key，尤其是落在不同 bucket 的 key，可以并发访问；同一个 key 上，多个 const_accessor 可以并发读；如果某个线程持有 accessor 写锁，其他读写访问需要等待。
但 node 分散在堆上，cache 命中率一般；链表冲突严重时，需要遍历更长链表；每次访问需要加锁/解锁，有同步开销；单线程查找性能通常不如 folly::F14Map、absl::flat_hash_map 等高性能 flat hash map。
2. 插入平均复杂度: O(1)
多个线程插入不同 bucket 时可以并发；比 std::unordered_map + 全局 mutex 更适合高并发插入；但如果大量 key 落在同一个 bucket，会竞争同一个 bucket lock；node-based 结构通常需要单独分配 node，分配成本较高；扩容 / rehash 仍然有成本，高并发插入时可能出现额外竞争。
3. 删除平均复杂度: O(1)
erase 会和正在访问该元素的 accessor / const_accessor 同步。如果其他线程长期持有 accessor，erase 可能被阻塞。
4. 并发性能
tbb::concurrent_hash_map 的主要优势是并发访问：
std::unordered_map + mutex:
  整张表一把锁，同一时间通常只有一个线程能操作 map。
tbb::concurrent_hash_map:
  细粒度锁，不同 key / 不同 bucket 的访问可以并发。

适合场景:
多线程共享同一张 hash map；多线程频繁 find / insert / update；不同线程主要访问不同 key；希望比 std::unordered_map + 全局 mutex 有更好的并发吞吐；value 更新逻辑比较短，不会长时间持有 accessor；
不适合场景:
单线程场景；数据量很小的场景；极致 cache 友好的读性能场景；value 更新很重、accessor 会被长时间持有的场景；热点 key 非常集中，导致大量线程竞争同一个元素锁的场景；





4. babylon::ConcurrentTransientHashSet

SwissTable 风格开放寻址 + control byte 元数据 + 槽位级细粒度自旋锁 + 不支持删除的特化并发 hash set / hash map。
这里要分两层看：
1. `ConcurrentFixedSwissTable` 是底层固定容量表，基于 google SwissTable 思路，用 control byte 同时表达槽位状态、hash tag / fingerprint 以及并发插入时的槽位锁状态。它自己**不支持自动 rehash**。
2. `ConcurrentTransientHashSet` / `ConcurrentTransientHashMap` 是外层封装，在 fixed table 基础上通过“全局锁 + 新建更大 fixed table + 拷贝旧元素”的方式提供**自动扩容 rehash**。

这里的“容量”可以简单理解成：这张表当前预留了多少个 slot（槽位）给元素放置。例如容量是 1024，不代表一定已经有 1024 个元素，而是说底层大约有 1024 个可用槽位用于开放寻址探测和插入。由于开放寻址需要保留一部分空槽来保证探测效率，所以元素数量接近容量上限时，冲突会明显增加，查找/插入性能也会变差。

“容量固定”指的是：对单个 `ConcurrentFixedSwissTable` 对象来说，这批 control byte 数组和 slot 数组一旦按某个大小分配好，后续并不会像普通 `unordered_map` 那样在表快满时，自己原地扩成更大的表。也就是说，它创建时有多少个槽位，之后就一直是多少个槽位。

为什么要固定？因为它想把底层并发插入路径做得尽量简单、快、好推理：
1. 不需要在大量线程正在 find / insert 时，再处理“搬家到新表”的复杂并发同步；
2. 不需要在每个 slot / group 的细粒度并发协议之外，再额外处理 rehash 期间“旧表还能不能读、元素是否已经迁走、线程该看旧表还是新表”这类问题；
3. 这样底层可以更专注于把“固定大小的一张表上的并发查找/插入”做到高吞吐。

所以，`ConcurrentFixedSwissTable` 的语义更像是：给你一张固定大小、擅长并发插入和查找、但不会自己长大的表。表快满时，要么你一开始就给更大的容量，要么由外层 transient 容器触发扩容。

所以“fixed table 不自动 rehash”和“transient set / map 支持自动扩容”并不矛盾：前者说的是底层 `ConcurrentFixedSwissTable`，后者说的是外层 `ConcurrentTransientHashSet` / `ConcurrentTransientHashMap`。它真正牺牲掉的是**删除单个元素**；扩容是支持的，只是扩容路径不是槽位级并发，而是外层锁住后整表拷贝，因此应该尽量提前给足容量。

它的核心取舍是：为了把并发查找和并发插入做到很快，底层 fixed table 不处理删除，也不在 fixed table 内部做原地自动 rehash；外层 transient 容器再用较粗粒度的“锁 + 拷贝”补上扩容能力。适合“短生命周期、并发构建、构建后查询、最后统一 clear 复用”的 transient 场景。

https://github.com/baidu/babylon/blob/67cd1491ae46527f9c29565e937f23cf238c3747/docs/concurrent/transient_hash_table.zh-cn.md


SwissTable / control byte 大致结构如下。可以把它理解成两排数组：上面一排是每个 slot 的 1 字节元数据，下面一排才是真正存 key / value 的地方。

```
一个 ConcurrentTransientHashMap / HashSet
└── 当前使用的 ConcurrentFixedSwissTable，容量固定为 N

某个 Group:
    control bytes 数组:  ctrl[0], ctrl[1], ctrl[2], ... ctrl[N-1]
    slot payload 数组:   slot[0], slot[1], slot[2], ... slot[N-1]

ctrl[i] 是 slot[i] 的元数据，两者一一对应。
HashSet 的 slot 里只放 key；HashMap 的 slot 里放 key -> value。
```

举个 8 个 slot 的小表：

| slot 下标 | control byte 状态 | slot payload | 含义 |
| --- | --- | --- | --- |
| 0 | `FULL:0x21` | `k1 -> v1` | 已占用，tag 是 `0x21` |
| 1 | `EMPTY` | 未使用 | 空槽 |
| 2 | `INSERTING/LOCKED` | 正在构造 `kx -> vx` | 某个线程抢到了这个槽位，其他线程遇到它要等待 / 重试 |
| 3 | `FULL:0x35` | `k2 -> v2` | 已占用，tag 是 `0x35` |
| 4 | `EMPTY` | 未使用 | 空槽 |
| 5 | `FULL:0x44` | `k3 -> v3` | 已占用，tag 是 `0x44` |
| 6 | `FULL:0x21` | `k4 -> v4` | 已占用，tag 是 `0x21` |
| 7 | `EMPTY` | 未使用 | 空槽 |

Group = 连续的一小段 control byte，例如 slot[0..7]。
查找时先批量扫 control byte；只有 tag 可能相等的槽位，才会去下面的 slot payload 里比较完整 key。

例如要查 `key = k4`，假设 `hash(k4)` 算出来的起始 group 是上面这 8 个 slot，tag 是 `0x21`：
1. 先看 control byte，不直接比较所有 key；
2. 发现 slot 0 和 slot 6 的 tag 都是 `0x21`，它们只是“可能匹配”；
3. 再分别比较 slot 0 的完整 key `k1` 和 slot 6 的完整 key `k4`；
4. slot 6 key 相等，查找命中；
5. 如果一路探测遇到 `EMPTY`，说明这个 key 若存在本应已经出现在前面，因此可以判定不存在。

control byte 是每个 slot 对应的元数据。它通常记录：
1. 这个 slot 是 `EMPTY` 还是 `FULL`；
2. 如果是 `FULL`，保存 hash 的一小部分 fingerprint/tag；
3. 在并发实现里，还可以表示 `LOCKED` / `INSERTING` 等中间状态，用来让插入线程抢占某个 slot，避免多个线程同时构造同一个槽位。


查找 key 时：
1. 先根据 hash 定位起始 group；
2. 从 hash 中取一小段 fingerprint/tag，批量扫描 control byte，快速筛出“可能匹配”的槽位；
3. 只对候选槽位做真正的 key 比较；
4. 如果探测过程中遇到确定 EMPTY 的槽位，就可以判定不存在；
5. 遇到被其他线程短暂锁住的槽位时，需要按实现的并发协议等待/重试，避免读到半初始化元素。

插入 key 时：
1. 先按 SwissTable 的探测规则找候选槽位：先对 key 求 hash；用 hash 的一部分算起始 group（也就是先从哪一小段连续 slot 开始看），再取 hash 的另一小部分作为 tag；先批量扫描这个 group 的 control byte，优先找 tag 匹配的槽位和 `EMPTY` 槽位；如果这个 group 里没有合适位置，就继续探测下一个 group，再下一个 group，直到找到可插入位置或确认命中已有 key；
2. 找到空槽后，线程不会立刻往 slot 里写完整 key/value，而是先用原子 CAS 把这个 slot 对应的 control byte 从 `EMPTY` 改成 `LOCKED` / `INSERTING`；
3. 如果 CAS 成功，说明这个线程“占住”了这个空槽，其他线程看到该 control byte 是 `LOCKED` / `INSERTING` 时就不会同时写这个 slot，而是等待 / 重试；
4. 抢占成功的线程再在 slot payload 中构造完整元素；
5. 元素构造完成后，最后把 control byte 从 `LOCKED` / `INSERTING` 发布成正常的 `FULL:tag`；
6. 其他线程之后即可通过 tag 找到并读取该元素。

这里“继续探测下一个 group”可以粗略理解成：不是只盯着一个 slot 一个 slot 地慢慢找，而是以 group 为单位往后看。比如起始是 group0，如果 group0 里没有找到可用位置，就去看 group1，再不行看 group2……直到找到 `EMPTY` 槽位或者已有相同 key。SwissTable 的优势之一就是：每次先批量看一组 control byte，而不是一上来就逐个比较完整 key。

一个具体例子：假设要插入 `key = cat`，算出来起始 group 是 `group0`，tag 是 `0x21`。

`group0` 的 control byte 如下：

| slot | control byte | 含义 |
| --- | --- | --- |
| 0 | `FULL:0x12` | 已占用，但 tag 不同 |
| 1 | `FULL:0x33` | 已占用，但 tag 不同 |
| 2 | `FULL:0x44` | 已占用，但 tag 不同 |
| 3 | `FULL:0x18` | 已占用，但 tag 不同 |

此时 `group0` 里：
1. 没有 `EMPTY`，说明这一组没有空槽可直接插；
2. 也没有 `FULL:0x21`，说明这一组里没有“明显像是同一个 key”的候选槽位；
3. 所以继续探测下一个 group，也就是 `group1`。

`group1` 的 control byte 如下：

| slot | control byte | 含义 |
| --- | --- | --- |
| 4 | `FULL:0x52` | 已占用，但 tag 不同 |
| 5 | `EMPTY` | 空槽，可以作为插入候选 |
| 6 | `FULL:0x21` | tag 一样，可能是已有相同 key |
| 7 | `FULL:0x35` | 已占用，但 tag 不同 |

这时处理流程是：
1. 先看 `slot 6`，因为它的 tag 是 `0x21`，可能已经存着 `cat`；
2. 去 `slot 6` 的 payload 里比较完整 key；
3. 如果发现 `slot 6` 里的 key 不是 `cat`，那它只是一次 tag 碰撞；
4. 接着看 `slot 5`，它是 `EMPTY`，所以 `slot 5` 就是当前找到的可插入位置；
5. 这时线程会尝试用 CAS 把 `slot 5` 对应的 control byte 从 `EMPTY` 改成 `LOCKED` / `INSERTING`；
6. CAS 成功后，才真正开始往 `slot 5` 里构造 `cat` 对应的 key/value。

所以“按 SwissTable 的探测规则找候选槽位”，可以粗略总结成：
1. 先定位起始 group；
2. 先批量看这一组的 control byte；
3. 优先处理 tag 匹配的槽位；
4. 如果这组没法确定结果，就继续看下一组；
5. 找到 `EMPTY` 后，再尝试抢这个槽位。

CAS：Compare-And-Swap，它是一种 原子操作，常用于无锁/低锁并发编程。CAS 会先检查某个内存位置的值是不是“我期望的旧值”，如果是，就把它改成新值；如果不是，就什么都不改。整个过程是原子的，中间不会被其他线程打断。
     比较 + 修改 是一个不可分割的原子操作。也就是说，多个线程同时 CAS 同一个变量时，只有一个线程能成功把值改掉。


这里的“抢占槽位”可以理解成：control byte 不只是“这个槽位是否为空”的标记，还临时充当这个 slot 的小锁。谁先把 `EMPTY` 改成 `LOCKED` / `INSERTING`，谁就获得了这个 slot 的写入权；没抢到的线程不能写这个 slot，只能继续探测或重试。

这个设计的关键是锁粒度非常细：不是整张表一把锁，也不是 bucket 链表一把锁，而是直接落到 slot / control byte 级别。不同 key 落到不同槽位时，可以高度并发；同一个 key 或同一小段探测区域发生竞争时，才会产生自旋等待。



内存模型:
1. control byte / metadata 连续存储，用于表示 EMPTY、已占用 tag、锁定中等状态；
2. slot 数组也按 SwissTable 方式连续或分组连续存储，查找时优先扫描 control byte，而不是直接访问完整 key；
3. 同一 group 内多个 control byte 可以用 SIMD / 位运算批量比较，cache 友好性明显好于 node-based 链表哈希表；
4. 开放寻址意味着元素通常直接放在表内 slot 中，探测路径主要是连续内存访问，指针跳转少；
5. control byte 同时承担“元数据筛选”和“槽位并发同步”的职责，这是它和普通 flat_hash_map / SwissTable 的主要区别；
6. ConcurrentFixedSwissTable 容量固定，不支持删除和自动 rehash；
7. ConcurrentTransientHashSet / ConcurrentTransientHashMap 通过外层锁和整表拷贝提供自动扩容，所以比 fixed table 更实用，但扩容仍然是重操作；
8. clear() 后可以复用已经扩出来的容量，适合反复构建临时集合，避免每轮重新分配。


这里“通过外层锁和整表拷贝提供自动扩容”可以按下面的流程理解：
1. 平时大家并发访问的是当前这张 `ConcurrentFixedSwissTable`；
2. 当外层 `ConcurrentTransientHashSet` / `Map` 发现当前 fixed table 空间不够了，需要扩容时，不会让底层 table 自己一边并发插入一边原地变大；
3. 而是先在外层拿一把更粗粒度的锁，把这次扩容过程串行化，避免多个线程同时做扩容；
4. 分配一张更大的新 `ConcurrentFixedSwissTable`，比如从 1024 个 slot 换成 2048 或更多个 slot；
5. 把旧表里现有的元素一个个重新插入/搬运到新表里；（扩容搬迁时，至少要重新计算“在新表里的位置”。这往往表现为：重新对 key 做 hash，然后按新容量重新探测插入。  ）
6. 等新表准备好后，再把外层容器内部“当前使用的 table 指针/引用”切换到新表；
7. 之后新的查找和插入都去访问新表，旧表再被释放或回收。

之所以说这是“重操作”，是因为它不是改几个 control byte 就完事，而是要：停下来做一次串行扩容、申请更大内存、把整张旧表里的元素重插一遍、最后再切换表。因此它比普通插入贵得多，也会暂时影响并发路径。所以文档里才建议：如果能预估数据规模，最好一开始就给一个合适的初始容量。



性能表现:
1. 查找平均复杂度: O(1)
查找路径类似 SwissTable：先扫 control byte，再比较少量候选 key。由于 metadata 和 slot 更连续，cache 命中率通常优于 std::unordered_map / tbb::concurrent_hash_map 这类 node-based 结构。并发查找是线程安全的，多个线程查不同 key 通常能很好并行。
2. 插入平均复杂度: O(1)
并发插入是它的核心优化场景。插入只需要在目标槽位附近竞争 control byte 级别的小锁，不需要全局 mutex，也没有 tbb accessor 那种元素级 RAII 持锁成本。Babylon 文档的 benchmark 使用 100W 个 uint64_t 数据、多线程并发 insert，对比 tbb、folly、phmap、libcuckoo 等结构；在纯并发插入场景下，babylon::ConcurrentTransientHashSet 的吞吐非常突出。比如 hit ratio = 0.94、load factor = 0.47、16 线程时，文档中 babylon 达到 502512 qps，而 folly::AtomicHashMap 为 264550 qps，phmap::parallel_flat_hash_set 为 123456 qps。
3. 删除: 不支持
这是最重要的限制。开放寻址删除本来就需要 tombstone / backward shift 等额外机制；而该实现为了让 control byte 兼顾并发锁和快速探测，直接去掉删除能力，换取更简单、更快的查找/插入路径。
4. rehash / 扩容
ConcurrentFixedSwissTable 不自动 rehash，容量需要提前规划。ConcurrentTransientHashSet / Map 支持自动扩容，但方式是外层加锁并拷贝旧表到新表，因此扩容期间会有明显开销。单次使用时建议按数据规模指定合适初始容量；如果反复使用，可以依赖 clear() 保留已经扩出来的大表，而不是每次 clear 后都缩回很小的初始表。这样下一轮再插入大量元素时，就不需要从小表重新开始、也更不容易再次触发扩容，从而减少后续轮次的内存分配和整表搬迁成本。
5. 内存与 CPU
相比链表哈希表，连续 metadata + slot 更省 cache miss；相比普通单线程 flat hash map，它增加了 control byte 并发状态和自旋协议；相比分片锁结构，热点分片锁竞争更少，但热点 key / 高冲突探测区仍然会竞争。



适合场景:
多线程并发构建一个临时 set / map；只需要 find / emplace / 遍历 / clear，不需要 erase；数据生命周期呈“本轮构建 -> 本轮查询 -> 整体清空”的批处理模式；可以大致预估容量，或者可以接受偶发扩容；希望比 std::unordered_map + mutex、tbb::concurrent_hash_map、分片锁 flat_hash_map 有更高的并发插入吞吐。

不适合场景:
需要删除单个元素；需要长期在线维护、持续 insert / erase 混合负载；要求 iterator 在删除/并发更新下稳定；无法接受扩容时的锁 + 拷贝成本；value 更新逻辑复杂且需要原地修改；热点 key 极端集中，导致大量线程反复竞争同一槽位或同一探测区域；需要标准库兼容接口或尽量少引入第三方依赖。

和前面几类的直观对比:

| 容器 | 内存结构 | 并发方式 | 删除 | rehash / 扩容 | 主要优势 | 主要限制 |
| --- | --- | --- | --- | --- | --- | --- |
| `std::unordered_map` | bucket + node 链表 | 无，需外部加锁 | 支持 | 自动 rehash | 标准、通用 | cache 不友好，线程不安全 |
| `folly::F14Map` | SwissTable 风格 flat/group | 无，需外部加锁 | 支持 | 自动 rehash | 单线程/外部同步下很快 | 不是并发容器 |
| `tbb::concurrent_hash_map` | bucket + node + 锁 | bucket / node 细粒度锁，accessor 持锁 | 支持 | 支持 | 通用并发读写 | node 分散、锁和 accessor 成本高 |
| `babylon::ConcurrentTransientHashSet` | SwissTable 风格 control byte + slot | control byte 槽位级自旋锁 | 不支持 | fixed table 不支持；transient 外层锁 + 拷贝扩容 | 并发插入/查找吞吐高，cache 友好 | 只能用于不删除的 transient 场景 |





