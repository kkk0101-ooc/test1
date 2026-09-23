`tbb::concurrent_hash_map` 的底层可以概括为：

> **node-based 哈希表 + bucket 分桶 + 链式冲突处理 + 细粒度读写锁 + accessor 持锁访问。**

它不是 `folly::F14ValueMap` 那种 flat/open addressing 结构，而更接近：

```text
bucket 数组 / 分段 bucket 表
        +
每个 bucket 下挂链表节点
        +
bucket/节点级别的锁
```

---

## 1. 概念结构

可以近似理解成这样：

```text
hash table
├─ bucket[0]  --lock---> node -> node -> node
├─ bucket[1]  --lock---> node
├─ bucket[2]  --lock---> nullptr
├─ bucket[3]  --lock---> node -> node
└─ ...
```

    这里的：

    ```text
    bucket[0]  --lock---> node -> node -> node
    ```

    里的 **`lock`** 不是一个真实的箭头，而是表示：

    > **这个 bucket 或这个 bucket 对应的链表结构受到一个锁保护。**

    也可以叫：

    ```text
    bucket lock / bucket-level lock / 桶级锁
    ```

    它的作用是保护这个 bucket 下的链表结构，避免多个线程同时修改链表导致数据结构损坏。

    ---

    ## 1. 这个 lock 保护什么？

    假设：

    ```text
    bucket[0] -> nodeA -> nodeB -> nodeC
    ```

    这个 bucket lock 主要保护：

    ```text
    1. bucket[0] 的头指针；
    2. nodeA/nodeB/nodeC 之间的 next 指针；
    3. 插入新 node；
    4. 删除 node；
    5. 遍历链表时避免结构被并发破坏。
    ```

    比如插入时要改链表：

    ```text
    插入前：
    bucket[0] -> nodeA -> nodeB

    插入后：
    bucket[0] -> newNode -> nodeA -> nodeB
    ```

    这个过程要修改 `bucket[0]` 的头指针和 `newNode->next`，所以需要锁保护。

    ---

    ## 2. 为什么需要 bucket lock？

    如果没有锁，两个线程同时插入同一个 bucket，可能出问题。

    例如：

    ```text
    bucket[0] -> nodeA
    ```

    线程 1 想插入 `nodeX`：

    ```text
    bucket[0] -> nodeX -> nodeA
    ```

    线程 2 同时想插入 `nodeY`：

    ```text
    bucket[0] -> nodeY -> nodeA
    ```

    如果没有同步，最后可能变成：

    ```text
    bucket[0] -> nodeX -> nodeA
    ```

    或者：

    ```text
    bucket[0] -> nodeY -> nodeA
    ```

    另一个节点丢了。

    所以需要 bucket lock 来保证同一个 bucket 下的结构修改是安全的。

    ---

    ## 3. 它和 per-node lock / item lock 的区别

    可以这么区分：

    ```text
    bucket lock：保护哈希桶里的链表结构
    item lock：保护某个元素的 value 读写
    ```

    ### bucket lock

    保护的是结构：

    ```text
    bucket[3] -> node1 -> node2 -> node3
    ```

    比如：

    ```text
    插入 node；
    删除 node；
    修改 next 指针；
    修改 bucket 头指针。
    ```

    ---

    ### item lock

    保护的是某个节点里的数据：

    ```text
    node {
        key;
        value;
    }
    ```

    比如：

    ```cpp
    acc->second += 1;
    ```

    这里是在修改 value，需要 item lock。

    ---

    ## 4. 用图表示

    可以理解成：

    ```text
    hash table

    bucket[0]  [bucket lock]
        |
        v
    nodeA [item lock]
        |
        v
    nodeB [item lock]
        |
        v
    nodeC [item lock]

    bucket[1]  [bucket lock]
        |
        v
    nodeD [item lock]
    ```

    其中：

    ```text
    bucket lock：管这一条链表的结构
    item lock：管某个 node 里的 key-value 访问
    ```

    ---

    ## 5. 查找时这个 lock 怎么用？

    查找 key 时，大致流程可以理解为：

    ```text
    1. hash(key)
    2. 找到 bucket
    3. 进入 bucket 链表
    4. 遍历 node
    5. 找到目标 node
    6. 对目标 node 加 item lock
    7. 返回 accessor / const_accessor
    ```

    概念上可能是：

    ```text
    先用 bucket lock 保证链表结构安全；
    找到 node 后，再获取 node 的 item lock；
    然后释放 bucket lock；
    accessor 继续持有 item lock。
    ```

    也就是说：

    ```cpp
    tbb::concurrent_hash_map<int, int>::accessor acc;
    map.find(acc, 10);
    ```

    返回成功后，`acc` 持有的是目标元素的锁，而不是一直持有整个 bucket 的锁。

    ---

    ## 6. 插入时这个 lock 怎么用？

    插入时要改链表结构，所以 bucket lock 很重要。

    例如：

    ```cpp
    tbb::concurrent_hash_map<int, int>::accessor acc;
    map.insert(acc, 10);
    acc->second = 100;
    ```

    底层概念过程：

    ```text
    1. hash(10)
    2. 找到 bucket[i]
    3. 锁住 bucket[i]
    4. 遍历链表，看 key=10 是否已存在
    5. 如果不存在，分配新 node
    6. 把新 node 挂到 bucket[i] 链表中
    7. 锁住这个新 node
    8. 返回 accessor
    9. 释放 bucket lock
    ```

    之后：

    ```text
    acc 继续保护 key=10 这个元素的 value。
    ```

    ---

    ## 7. 删除时这个 lock 怎么用？

    删除也要修改链表结构。

    比如：

    ```text
    bucket[0] -> nodeA -> nodeB -> nodeC
    ```

    删除 `nodeB` 后：

    ```text
    bucket[0] -> nodeA -> nodeC
    ```

    这需要修改：

    ```text
    nodeA->next
    ```

    所以删除需要 bucket lock 保护结构。

    同时还要确保没有其他线程正通过 accessor 使用 `nodeB`。

    ---

    ## 8. 不同 bucket 可以并发

    如果线程访问不同 bucket，通常可以并发：

    ```text
    线程 A 修改 bucket[0]
    线程 B 修改 bucket[1]
    线程 C 读取 bucket[2]
    ```

    因为它们锁的是不同 bucket。

    这就是比全局一把锁更高效的地方。

    如果是全局锁：

    ```text
    整张 map 同一时刻只有一个线程能操作
    ```

    如果是 bucket lock：

    ```text
    不同 bucket 可以同时操作
    ```

    ---

    ## 9. 同一个 bucket 会竞争

    如果多个 key 刚好落到同一个 bucket：

    ```text
    bucket[0] -> nodeA -> nodeB -> nodeC
    ```

    那么这些操作可能会竞争同一个 bucket lock：

    ```text
    线程 A 插入 keyA，落入 bucket[0]
    线程 B 删除 keyB，落入 bucket[0]
    线程 C 查找 keyC，落入 bucket[0]
    ```

    它们之间就需要同步。

    所以 hash 函数质量和 bucket 数量也会影响并发性能。

    ---

    ## 10. 这个 lock 具体是什么类型？

    概念上你可以理解成：

    ```cpp
    std::mutex
    ```

    但 oneTBB 内部一般不会真的简单用 `std::mutex`。

    实际可能是类似：

    ```text
    spin_mutex
    spin_rw_mutex
    读写锁
    自旋锁
    内部定制锁
    ```

    具体类型取决于 oneTBB 的实现版本。

    所以更准确地说：

    > 图里的 `lock` 是一个概念化的同步机制，表示这个 bucket 的链表结构受内部锁保护。

    ---

    ## 11. 重要：图不是说 bucket 指针指向 lock

    这张图：

    ```text
    bucket[0]  --lock---> node -> node -> node
    ```

    不要理解成：

    ```text
    bucket[0] 里面存的是 lock，lock 再指向 node
    ```

    更准确的图应该是：

    ```text
    bucket[0] {
        lock;
        node* head;
    }
    ```

    也就是：

    ```text
    bucket[0]
    ├─ lock
    └─ head -> node -> node -> node
    ```

    ---

    ## 12. 一句话总结

    这里的 `lock` 指的是 **bucket 级别的锁**，用来保护这个 bucket 下的链表结构，比如插入、删除、修改 next 指针、遍历时防止结构被并发破坏。

    它和 `accessor` 持有的元素锁不同：

    ```text
    bucket lock：保护 bucket 链表结构
    item/node lock：保护某个元素的 value 读写
    ```

    所以可以把它理解成：

    ```text
    bucket[0]  --lock---> node -> node -> node
    ```

    等价于：

    ```text
    bucket[0] 有一把锁，操作 bucket[0] 这条链表前要先经过这把锁。
    ```

每个 node 里存储：

```text
node {
    next pointer;
    key-value pair;
    per-node lock / item lock;
}
```

    `per-node lock / item lock` 的意思是：

    > **每个元素节点自己带一个锁，或者每个元素对应一个独立的锁，用来保护这个元素的读写访问。**

    这里的 `node` 可以理解为哈希表里的一个元素节点：

    ```text
    node {
        next pointer;      // 指向同一个 bucket 中下一个节点
        key-value pair;    // 存储 key 和 value
        item lock;         // 保护这个 key-value 的锁
    }
    ```

    其中：

    ```text
    per-node lock = 每个 node 一个锁
    item lock     = 每个元素一个锁
    ```

    它们表达的是同一个意思。

    ---

    ## 1. 为什么需要 per-node lock？

    因为 `tbb::concurrent_hash_map` 支持多线程并发访问。

    假设 map 里有：

    ```text
    key=1 -> value=100
    key=2 -> value=200
    key=3 -> value=300
    ```

    如果线程 A 修改 `key=1`，线程 B 修改 `key=2`，它们没必要互相阻塞。

    如果整张表只有一把全局锁：

    ```text
    线程 A 修改 key=1 时，线程 B 不能修改 key=2
    ```

    并发性能差。

    但如果每个元素有自己的锁：

    ```text
    线程 A 锁住 key=1 的 node
    线程 B 锁住 key=2 的 node
    ```

    它们可以并发执行。

    ---

    ## 2. 它保护的是什么？

    `per-node lock / item lock` 主要保护这个节点里的：

    ```cpp
    std::pair<const Key, T>
    ```

    也就是：

    ```text
    key-value pair
    ```

    更准确地说，主要是保护 `value` 的读写。

    比如：

    ```cpp
    tbb::concurrent_hash_map<int, int> m;
    ```

    某个 node 里可能是：

    ```text
    key = 10
    value = 123
    lock = 当前元素的锁
    ```

    如果一个线程要修改：

    ```cpp
    m[10] = 456;
    ```

    它需要获得这个 node 的写锁。

    如果另一个线程同时读：

    ```cpp
    read m[10]
    ```

    它需要获得这个 node 的读锁。

    ---

    ## 3. 和 `accessor` 的关系

    在 `tbb::concurrent_hash_map` 里，你不是直接拿到裸引用，而是通过：

    ```cpp
    accessor
    const_accessor
    ```

    访问元素。

    ### `accessor`

    ```cpp
    tbb::concurrent_hash_map<int, int>::accessor acc;

    if (m.find(acc, 10)) {
        acc->second += 1;
    }
    ```

    这里的 `accessor` 可以理解为：

    > 持有了 `key=10` 对应 node 的写锁。

    只要 `acc` 还活着，这个元素就被锁住。

    ```cpp
    {
        tbb::concurrent_hash_map<int, int>::accessor acc;
        m.find(acc, 10);
        acc->second += 1;
    } // acc 析构，释放 item lock
    ```

    ---

    ### `const_accessor`

    ```cpp
    tbb::concurrent_hash_map<int, int>::const_accessor acc;

    if (m.find(acc, 10)) {
        std::cout << acc->second << "\n";
    }
    ```

    这里的 `const_accessor` 可以理解为：

    > 持有了 `key=10` 对应 node 的读锁。

    多个线程可以同时持有同一个元素的 `const_accessor`：

    ```text
    线程 A 读 key=10
    线程 B 读 key=10
    线程 C 读 key=10
    ```

    这些通常可以并发。

    但如果有线程要写：

    ```text
    线程 D 写 key=10
    ```

    它需要等待这些读锁释放。

    ---

    ## 4. 简单图示

    假设哈希表结构是：

    ```text
    bucket[5]
    |
    v
    node(key=10, value=100, lockA)
    |
    v
    node(key=22, value=200, lockB)
    |
    v
    node(key=37, value=300, lockC)
    ```

    每个 node 有自己的锁：

    ```text
    key=10 用 lockA
    key=22 用 lockB
    key=37 用 lockC
    ```

    如果线程访问不同 key：

    ```text
    线程 1 修改 key=10 -> 锁 lockA
    线程 2 修改 key=22 -> 锁 lockB
    线程 3 读取 key=37 -> 锁 lockC
    ```

    这些操作可以同时进行。

    如果两个线程访问同一个 key：

    ```text
    线程 1 修改 key=10 -> 锁 lockA
    线程 2 修改 key=10 -> 也想锁 lockA
    ```

    那线程 2 就需要等待线程 1 释放锁。

    ---

    ## 5. 和 bucket lock 的区别

    通常可以把锁分成两类理解：

    ```text
    bucket lock：保护哈希表结构，比如链表插入、删除、扩容等
    item lock：保护某个元素的 value 读写
    ```

    ### bucket lock 保护结构

    例如：

    ```text
    bucket[5] -> node1 -> node2 -> node3
    ```

    如果插入新节点：

    ```text
    bucket[5] -> new_node -> node1 -> node2 -> node3
    ```

    这个时候要修改链表指针，所以需要保护 bucket 的结构。

    ---

    ### item lock 保护元素内容

    比如：

    ```text
    node(key=10, value=100)
    ```

    如果只是修改：

    ```text
    value = 200
    ```

    那主要需要保护这个元素本身。

    ---

    ## 6. 一个类比

    你可以把哈希表想象成一个大柜子：

    ```text
    bucket = 柜子的抽屉
    node   = 抽屉里的文件袋
    value  = 文件袋里的内容
    ```

    锁有两种：

    ```text
    bucket lock：锁抽屉，防止别人同时改变抽屉中文件袋的排列
    item lock：锁某个文件袋，防止别人同时改这个文件袋里的内容
    ```

    如果两个人操作不同文件袋，就没必要锁整个柜子。

    ---

    ## 7. 注意：这只是概念描述

    我前面写的：

    ```cpp
    node {
        next pointer;
        key-value pair;
        per-node lock / item lock;
    }
    ```

    是一个**概念化模型**，方便理解。

    实际 oneTBB 的内部实现可能不是字面上这样写：

    ```cpp
    struct node {
        mutex lock;
        pair<Key, Value> kv;
        node* next;
    };
    ```

    它可能使用更复杂的内部类型，比如：

    ```text
    spin_rw_mutex
    scoped_lock
    bucket-level synchronization
    node-level synchronization
    segment table
    ```

    但从使用者角度可以理解为：

    > 每个元素访问会受到一个细粒度锁保护；`accessor` / `const_accessor` 就是这个锁的 RAII 句柄。

    ---

    ## 8. 一句话总结

    ```text
    per-node lock / item lock
    = 每个哈希表元素对应的细粒度锁，
    用来保护这个元素的读写访问。
    accessor 持有写锁，const_accessor 持有读锁；
    访问不同 key 时可以并发，访问同一个 key 时会同步等待。
    ```

整体更像：

```text
bucket array
  ├─ bucket0 -> node(k1, v1) -> node(k2, v2)
  ├─ bucket1 -> node(k3, v3)
  ├─ bucket2 -> empty
  └─ bucket3 -> node(k4, v4) -> node(k5, v5)
```

---

## 2. 冲突处理方式

`tbb::concurrent_hash_map` 典型上使用 **链式哈希 separate chaining**。

也就是说：

```text
hash(key) -> bucket index
```

如果多个 key 落到同一个 bucket，它们会挂在同一个 bucket 的链表里。

类似：

```text
bucket[5]
  ↓
node(key=12, value=a)
  ↓
node(key=38, value=b)
  ↓
node(key=73, value=c)
```

注意：

```text
同一个 bucket 的 key 不一定 hash 值完全相同；
只是 bucket 下标相同。
```

也就是：

```text
hash(k1) % bucket_count == hash(k2) % bucket_count
```

---

## 3. 内存模型

它是 **node-based**，不是连续内存结构。

大致是：

```text
bucket 数组相对连续；
元素 node 分散在堆上；
bucket 里保存 node 链表头指针；
node 之间通过 next 指针连接。
```

所以内存访问类似：

```text
bucket[i] -> node1 -> node2 -> node3
```

这意味着：

```text
cache 友好性不如 flat_hash_map / F14ValueMap；
但它换来的是更好的并发控制和元素地址稳定性。
```

---

## 4. 锁结构：细粒度锁

`tbb::concurrent_hash_map` 的核心不是单纯哈希表，而是它的并发控制。

它不是：

```text
整张 map 一把大锁
```

而是更细粒度：

```text
bucket 级别锁
+
node / element 级别锁
```

概念上可以理解为：

```text
bucket {
    mutex;
    node* head;
}

node {
    mutex;
    pair<const Key, T> item;
    node* next;
}
```

实际实现细节随 oneTBB 版本可能不同，但思想基本是：

```text
不同 bucket 可以并发访问；
不同 key 可以并发访问；
同一个 key 的读写通过 accessor 控制。
```

---

## 5. `accessor` 的本质

`tbb::concurrent_hash_map` 最重要的是：

```cpp
accessor
const_accessor
```

它们不是普通迭代器，而是 **带锁的访问句柄**。

---

### `accessor`

```cpp
tbb::concurrent_hash_map<K, V>::accessor acc;
```

表示：

```text
我要写这个元素；
对该元素加独占锁；
accessor 活着期间，其他线程不能同时写这个元素；
通常也不能同时读这个元素。
```

例如：

```cpp
tbb::concurrent_hash_map<int, int> m;

{
    tbb::concurrent_hash_map<int, int>::accessor acc;
    m.insert(acc, 1);
    acc->second += 10;
} // acc 析构，锁释放
```

---

### `const_accessor`

```cpp
tbb::concurrent_hash_map<K, V>::const_accessor acc;
```

表示：

```text
我要只读这个元素；
对该元素加共享读锁；
多个 const_accessor 可以并发读；
但不能和 accessor 写锁并发。
```

例如：

```cpp
{
    tbb::concurrent_hash_map<int, int>::const_accessor acc;
    if (m.find(acc, 1)) {
        std::cout << acc->second << "\n";
    }
} // acc 析构，读锁释放
```

---

## 6. 查找流程

查找一个 key 时，底层大致流程是：

```text
1. 计算 hash(key)
2. 根据 hash 找到 bucket
3. 进入 bucket 链表
4. 遍历链表，比较 key
5. 找到目标 node
6. 根据 accessor 类型加读锁或写锁
7. 返回 accessor
```

示意：

```text
find(key=38)

hash(38) -> bucket[5]

bucket[5]
  ↓
node(key=12)
  ↓
node(key=38)  ← 找到，加锁，返回 accessor
  ↓
node(key=73)
```

如果是：

```cpp
const_accessor acc;
map.find(acc, key);
```

则对元素加共享读锁。

如果是：

```cpp
accessor acc;
map.find(acc, key);
```

则对元素加独占写锁。

---

## 7. 插入流程

插入大致是：

```text
1. 计算 hash(key)
2. 找到 bucket
3. 锁住 bucket，防止链表结构被并发修改
4. 遍历 bucket 链表，看 key 是否已存在
5. 如果存在，锁住已有 node，返回 accessor
6. 如果不存在，分配新 node
7. 挂到 bucket 链表中
8. 锁住新 node，返回 accessor
```

代码：

```cpp
tbb::concurrent_hash_map<int, std::string> m;

tbb::concurrent_hash_map<int, std::string>::accessor acc;
m.insert(acc, 1);
acc->second = "hello";
```

底层概念：

```text
bucket[i]
  ↓
new node(key=1, value="")
```

然后 `acc` 持有这个 node 的写锁。

---

## 8. 删除流程

删除大致需要：

```text
1. 找到 bucket
2. 锁住 bucket，防止链表结构被并发修改
3. 找到目标 node
4. 确保没有其他 accessor 正在访问
5. 从链表中 unlink
6. 释放 node
```

例如：

```cpp
map.erase(1);
```

如果有其他线程正在访问该元素：

```cpp
tbb::concurrent_hash_map<int, int>::accessor acc;
map.find(acc, 1);
```

那么 erase 需要和这个访问同步，不能直接把别人正在访问的 node 释放掉。

---

## 9. 扩容 / rehash

`tbb::concurrent_hash_map` 也需要扩容。

当元素越来越多时：

```text
bucket 数量不够；
冲突链变长；
查找效率下降。
```

这时底层会扩展 bucket 表。

和 `std::unordered_map` 类似，扩容会涉及：

```text
分配更多 bucket；
重新组织元素到新的 bucket；
更新链表关系。
```

但因为它是并发容器，实现上通常会避免简单粗暴地全局长时间停顿，而是通过内部同步机制尽量支持并发扩展。

不过仍然要注意：

```text
扩容不是免费操作；
高并发插入时仍可能产生额外开销和竞争。
```

如果能预估数据量，可以提前设置容量或初始化 bucket 数量，减少扩容成本。

---

## 10. 和 `std::unordered_map` 的底层对比

### `std::unordered_map`

典型结构：

```text
bucket array
  ↓
node chain
```

例如：

```text
bucket[0] -> node -> node
bucket[1] -> node
bucket[2] -> empty
```

但它本身：

```text
不提供线程安全并发读写；
多线程写入需要外部加锁。
```

---

### `tbb::concurrent_hash_map`

也是类似：

```text
bucket array
  ↓
node chain
```

但多了：

```text
bucket 锁；
node 锁；
accessor / const_accessor；
并发安全的插入、查找、删除机制。
```

所以可以理解为：

```text
tbb::concurrent_hash_map ≈ 并发版 node-based unordered_map
```

但具体实现比简单的：

```cpp
std::unordered_map<K, V> + std::mutex
```

复杂得多，也细粒度得多。

---

## 11. 和 `folly::F14Map` 的底层对比

| 项目 | `tbb::concurrent_hash_map` | `folly::F14ValueMap` |
|---|---|---|
| 主要目标 | 并发安全 | 单线程/外部同步下高性能 |
| 底层结构 | bucket + node 链表 | metadata + slots |
| 冲突处理 | 链式哈希 | 开放寻址 |
| 元素存储 | node 分散存储 | slot 连续存储 |
| cache 友好性 | 一般 | 很好 |
| 并发读写 | 支持 | 不内置支持 |
| 锁 | 内部细粒度锁 | 无 |
| iterator/reference 稳定性 | node-based，较稳定 | value 版本较弱 |
| 适合场景 | 多线程共享 map | 高性能单线程 hash map |

---

## 12. 性能特点

### 优点

```text
1. 支持多线程并发读写；
2. 不同 key 通常可以并发访问；
3. 比 unordered_map + 全局 mutex 并发性能好；
4. accessor 模型可以精确控制元素访问生命周期；
5. node-based，元素地址相对稳定；
6. 适合高并发插入、查找、更新。
```

---

### 缺点

```text
1. node 分散存储，cache 友好性一般；
2. 链表冲突多时查找会变慢；
3. 内部锁有开销；
4. 不是 lock-free；
5. accessor 持有太久会阻塞其他线程；
6. 单线程性能通常不如 F14/flat_hash_map；
7. 并发 erase、遍历需要格外小心。
```

---

## 13. 一个简化底层图

可以把它想象成：

```text
tbb::concurrent_hash_map
┌──────────────────────────────────────────────┐
│ bucket table                                  │
│                                              │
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
```

访问时：

```text
线程 A 访问 bucket[0] 的 key=1
线程 B 访问 bucket[1] 的 key=9
线程 C 访问 bucket[3] 的 key=20
```

这些操作大概率可以并发进行。

但如果：

```text
线程 A 和线程 B 同时写同一个 key
```

则会被同一个 node 的锁串行化。

---

## 14. 一句话总结

> `tbb::concurrent_hash_map` 底层是一个 **node-based、链式哈希表**，通过 **bucket 级别和元素级别的细粒度锁** 实现并发安全；用户通过 `accessor` 和 `const_accessor` 持有元素锁来进行写访问和读访问。它的重点是 **多线程并发读写安全和并发性能**，而不是极致 cache 友好性。


