# NextRecLib 项目说明：DoubleHash、Adaptive QTZ8 与 Embedding KV Cache

## 1. 项目定位

NextRecLib 的这部分工作面向推荐系统中的海量 Embedding KV 存储。Key 是 `uint64_t fid`，Value 是 Embedding 或相关参数数据。系统需要在有限内存下支撑大量 Key，并在内存与 SSD 之间完成查询、写入、迁移和回收。

这不是 LLM 推理中的 Attention KV Cache，而是推荐系统 Parameter Server 场景中的 `FID -> Embedding` KV 存储。

可以把系统主链路简化为：

```text
请求中的 FID
  -> MurmurHash64A
  -> 分片
  -> DoubleHash 查找 UnifiedAddress
  -> 从 resident memory 或 SSD 读取 Embedding record
  -> 校验 record 中的完整 FID
  -> 如果 Value 使用 Adaptive QTZ8，则反量化为 float
  -> 交给 pooling、训练或推理计算
```

DoubleHash 和 Adaptive QTZ8 分别优化不同部分：

- **DoubleHash 优化索引**：降低每个 FID 的热索引内存成本，并快速定位 Value。
- **Adaptive QTZ8 优化数据**：把浮点 Embedding 压缩为 8-bit code，降低 Value 的内存、存储和传输开销。

一句话概括：**DoubleHash 让海量 Embedding 找得快、索引占用小；Adaptive QTZ8 让 Embedding 本身存得更省、传得更少，并能在读取后快速还原。**

---

## 2. DoubleHash 在 NextRecLib 中的作用

### 2.1 它解决什么问题

Hybrid V4/V5 中的 `DoubleHash` 是 Embedding KV 的核心地址索引。它不直接保存 Embedding，也不保存原始 FID，而是建立下面的紧凑映射：

```text
FID -> 64-bit fid_hash -> 短 fingerprint/sign + UnifiedAddress
```

可以把它理解成一本目录：DoubleHash 根据 FID 的 hash 快速给出一个候选地址，Hybrid V5 再去该地址读取真正的 record。

```text
查询 FID
  -> MurmurHash64A(fid)
  -> 按 fid_hash 分片
  -> DoubleHash::FindHash(fid_hash)
  -> UnifiedAddress
  -> resident memory 或 SSD record
  -> 用 record 中的完整 FID 做最终确认
  -> 返回 Embedding Value
```

写入时调用 `InsertHash` 创建或查找索引项，再把 resident/SSD 地址写进去；查询时调用 `FindHash` 取回地址；Value 在内存和 SSD 之间迁移时，索引项中的地址也会更新。容量达到阈值后，DoubleHash 还会通过 Rehash 扩容。

### 2.2 从 FID 到 fingerprint

请求中的 FID 是一个 8-byte `uint64_t`。NextRecLib 首先计算 64-bit `fid_hash`：

```cpp
const uint64_t fid_hash = MurmurHash64A(&fid, sizeof(fid), 0);
```

这个 `fid_hash` 用于选择 shard、计算第一层 bucket 和第二层 entry 的探测位置。随后，DoubleHash 使用 `simplehash32_0` 将它折叠为 32-bit sign：

```cpp
uint32_t h = (key >> 32) ^ key;
return h + (h == 0);
```

第二层真正参与匹配的是这个 sign 的低 31 bit：

```text
查询 FID
  │
  │ MurmurHash64A(fid)
  ▼
64-bit fid_hash
  │
  ├─ 用于 shard、bucket 和 probe 定位
  │
  └─ simplehash32_0(fid_hash)
       │
       ▼
     32-bit sign
       │
       ├─ 低 5 bit：第一层 SpinnedItem 的快速过滤 sign
       │
       └─ 低 31 bit：第二层 CrowdHash entry 的最终 fingerprint
```

第一层的 5 bit 是第二层 31-bit fingerprint 的一部分，不是额外增加的 5 bit。

相关代码：

- `fid_hash` 计算：`store/embedding/storage/hybrid_v5/sharded_batch.cc:55`
- 64 bit 折叠到 32 bit：`store/embedding/storage/hybrid_v5/double_hash/hash_func.h:115`
- 31-bit mask：`store/embedding/storage/hybrid_v5/double_hash/double_hash.h:720`
- 第一层 5-bit sign：`store/embedding/storage/hybrid_v5/double_hash/spinned_item.h:23`

### 2.3 两层索引结构

这里的 `DoubleHash` 不能简单理解为教科书中的 `h1(key) + i * h2(key)`。当前实现是一套两层紧凑索引：

```text
DoubleHash
│
├── 第一层：tables_[32] 组成的大表
│   │
│   └── table slot / SpinnedItem
│       ┌─────────────────────────────────────┐
│       │ 5-bit sign │ block_id │ probe_num  │
│       └─────────────────────────────────────┘
│            │           │           │
│            │           │           └── 二级 block 中的 probe 位置
│            │           └────────────── 指向一个 CrowdHash block
│            └────────────────────────── 先做一次快速过滤
│
└── 第二层：block_vec_ 中的 CrowdHash blocks
    │
    └── CrowdHash block
        ┌──────────────────────────────────────────┐
        │ entry 0: 31-bit sign │ UnifiedAddress   │
        │ entry 1: 31-bit sign │ UnifiedAddress   │
        │ entry 2: 31-bit sign │ UnifiedAddress   │
        │ ...                                      │
        └──────────────────────────────────────────┘
```

第一层 `PlainTable<SpinnedItem>` 被切成 32 个 table slice。它负责快速定位第二层的 `block_id + probe_num`，并先用 5-bit sign 排除明显不匹配的项。第二层 `CrowdHash` 再比较 31-bit sign；匹配后返回 entry 中保存的 `UnifiedAddress`。

查询过程如下：

```text
fid_hash + sign
   │
   ▼
按 fid_hash 计算第一层 bucket
   │
   ▼
比较 SpinnedItem 中的 5-bit sign
   │
   ├── 不匹配：继续 probe 下一个第一层 slot
   │
   └── 匹配：根据 block_id + probe_num 进入第二层
                  │
                  ▼
             比较 entry 的 31-bit sign
                  │
                  ├── 不匹配：继续第一层 probe/最终认为未找到
                  │
                  └── 匹配：返回 UnifiedAddress
```

核心实现位于 `store/embedding/storage/hybrid_v5/double_hash/double_hash.h`：`FindHash` 从第 297 行开始，第一层查找从第 500 行开始，进入第二层的 `GetValue` 位于第 660 行。第二层的 sign 比较位于 `crowd_hash.h:158`。

### 2.4 UnifiedAddress 保存什么

DoubleHash entry 的值不是 Embedding，而是一个 64-bit `UnifiedAddress`：

```text
DoubleHash entry
┌─────────────────┬────────────────────┐
│ 31-bit sign     │ UnifiedAddress     │
└─────────────────┴────────────────────┘
```

`UnifiedAddress` 把“数据在哪里”和少量校验元信息编码在一个 64-bit 值中：

```text
bit 63:
  0 = resident memory
  1 = SSD/file

bits 45..52:
  value_size_index

memory 地址：
  bits 0..44 = memory_offset

SSD 地址：
  bits 1..44 = file_offset
  bit 0      = ssd_index
```

因此拿到地址后，Hybrid V5 会先判断 `is_memory()` 或 `is_file()`，再根据 offset 读取 record。`value_size_index` 用来检查这个地址所属的 Value size class 是否与当前请求一致；如果不一致，说明候选地址不可信，系统不会继续读取它。定义见 `store/embedding/storage/hybrid_v5/double_hash/uaddr.h:10`。

### 2.5 为什么使用短 fingerprint

通用 HashMap 通常会在热索引中保存完整 Key、Value/地址以及较多容器元数据。DoubleHash 针对海量 Embedding KV 做了压缩：

```text
通用 HashMap 热索引：
  完整 FID + Value/地址 + 通用容器元数据

DoubleHash 热索引：
  短 fingerprint + UnifiedAddress + 紧凑路由信息

完整 FID：
  放在 resident/SSD record 中
```

这样可以减少热索引的内存占用，提高 CPU cache 利用率，让同等内存预算容纳更多 Key。代价是短 fingerprint 只能判断“很可能是这个 FID”，不能做绝对确认。

### 2.6 fingerprint alias / false hit

把 64-bit `fid_hash` 压缩为 31-bit fingerprint 后，不同 FID 必然可能拥有相同 fingerprint：

```text
FID A != FID B
fid_hash(A) != fid_hash(B)

但：
fingerprint(A) == fingerprint(B)
```

不过 fingerprint 相同不一定立即产生误命中。还需要查询路径落到对方所在的候选位置：

```text
FID A 已写入：
  fingerprint = X
  address = address_A

查询 FID B：
  fingerprint 也等于 X
  并且查找路径落到 A 的候选 entry

DoubleHash 只能看到 fingerprint 相同，
因此可能把 address_A 返回给 FID B。
```

这种情况更准确地叫 **fingerprint alias** 或 **false hit**，而不是笼统地说“64-bit hash 冲突”。需要区分：

| 类型 | 含义 | 系统如何处理 |
| --- | --- | --- |
| 完整 hash 冲突 | 两个 FID 的完整 64-bit hash 相同 | 当前固定 8-byte FID 的 MurmurHash 路径中不是主要问题 |
| bucket 冲突 | 不同 hash 取模后落到同一初始 bucket | 正常现象，由 probe 继续探测 |
| fingerprint 冲突 | 不同 FID 的 31-bit fingerprint 相同 | 若查找路径也重合，可能产生 false hit |

所以 DoubleHash 给出的语义应理解为：

> 这个 fingerprint 看起来像查询的 Key，先给出一个候选地址；最终是不是同一个 FID，需要数据 record 再确认。

### 2.7 Hybrid V5 如何用完整 FID 兜底

DoubleHash 本身不保存原始 FID，但 Hybrid V5 在 resident 和 SSD record 中都保存了完整 FID：

```text
resident record:
┌────────────┬─────────────────────┬─────────────┬─────────────┐
│ uint64 fid │ backing_ssd_address │ modify_time │ value bytes │
└────────────┴─────────────────────┴─────────────┴─────────────┘

SSD payload:
┌────────────┬─────────────┬─────────────┐
│ uint64 fid │ modify_time │ value bytes │
└────────────┴─────────────┴─────────────┘

SSD 文件中的物理 record 在 payload 前还带有 uint32 stored_size。
```

完整查询校验链路是：

```text
query FID
   │
   ▼
DoubleHash 返回候选 UnifiedAddress
   │
   ▼
检查 value_size_index
   │
   ├── 不一致：清零输出并计入 ssd_failed_keys
   │
   └── 一致：读取 resident/SSD record
                    │
                    ▼
             stored_fid == query_fid ?
                    │
                    ├── 是：复制并返回 Value
                    │
                    └── 否：不返回错误 Value，记录
                              record_fid_mismatch，清零输出，
                              并计入 ssd_failed_keys
```

resident 路径在复制 Value 前比较 `load_resident_fid(record)` 与查询 FID，条件位于 `hybrid_shard.cc:675`；不一致时同步路径设置 `kIOError`。SSD 路径在 `ssd/async_io.cc:72` 比较 `SsdRecordHeader.fid` 与期望 FID；异步读取失败会在完成处理阶段记录 `record_fid_mismatch` 和 `ssd_failed_keys`，但当前实现不会因此把外层 shard 结果统一改成 `kIOError`。

这层完整 FID 校验把潜在的静默错数据转化成可发现、可记录的一致性错误。Hybrid V4 对相同 value size 的 alias 缺少同等的完整 FID 兜底，可能静默返回错误 Value；不同 value size 的 alias 则更容易被地址中的 size-class 校验拦截。

### 2.8 我们做的 DoubleHash 相关工作

这部分工作的重点不是重新发明哈希算法，而是：

- 梳理 DoubleHash 作为 `FID hash -> resident/SSD 地址` 索引的职责；
- 还原第一层 `SpinnedItem` 与第二层 `CrowdHash` 的查询关系；
- 说明 5-bit 快速过滤、31-bit fingerprint 和 `UnifiedAddress` 各自负责什么；
- 区分正常 bucket 冲突、完整 hash 冲突和 fingerprint alias；
- 分析 alias 在相同和不同 Value size 下的影响；
- 核对 Hybrid V5 的 value-size 检查、完整 FID 校验、输出清零、错误状态和日志指标；
- 让潜在的错数据问题能够被发现、定位和统计。

面试中的简短说法：

> 在 NextRecLib 的 Hybrid KV Store 中，DoubleHash 是 FID 到 resident/SSD 地址的两层紧凑索引。它用 5-bit sign 做第一层过滤、用 31-bit fingerprint 匹配第二层 entry，以更低的热索引内存支撑海量 Embedding。短 fingerprint 可能产生 false hit，因此 Hybrid V5 会继续校验 record 中的完整 FID，避免静默返回错误数据。

---

## 3. Adaptive QTZ8 在 NextRecLib 中的作用

### 3.1 它解决什么问题

Embedding 通常包含大量 FP32 或 FP16 元素，Value payload 会占用大量内存、SSD 空间和网络带宽。Adaptive QTZ8 用一个字节表示一个普通向量元素，并保存少量 `min/max` 元数据。

假设已经接入完整业务链路，它的位置是：

```text
写入侧 float Embedding
  -> Adaptive QTZ8 量化
  -> 保存或传输 FP16 min/max + uint8 codes
  -> NextRecLib Fetch/查询读取压缩数据
  -> CPU 反量化为 float
  -> pooling、训练或推理计算
```

它的价值是用少量解码 CPU 成本换取更低的 Value 内存、存储和传输开销。

### 3.2 为什么叫 Adaptive

它不是所有 Embedding 共用一个固定量化范围，而是每段向量根据自身数据计算：

```text
min  = 当前向量最小值
max  = 当前向量最大值
step = (max - min) / 252
```

因此不同向量可以使用不同的 `min/max/step`，更适合 Embedding 行之间分布差异较大的场景。它可以理解成一种 per-vector 动态量化。

### 3.3 两种容易混淆的数据布局

Erdos PS 内部 Adaptive QTZ8 payload：

```text
[FP16 min][FP16 max][uint8 code x N]
```

完整 serving/fetch record 可能还带一个未量化的 bias：

```text
[FP16 bias][FP16 min][FP16 max][uint8 code x (vec_dim - 1)]
```

如果 `vec_dim` 包含 bias，则完整 record 大小是：

```text
2 + 2 + 2 + (vec_dim - 1) = vec_dim + 5 bytes
```

这两种布局使用同一套 Adaptive QTZ8 解码公式，但层次不同：

- 完整 record parser 负责解析 bias、min、max 和 codes；
- 底层 kernel 在已经拿到 `min`、`step` 和 codes 后，只负责把 codes 还原为 float。

### 3.4 量化过程

Erdos 的 `CalQtz8` 接收：

```cpp
QtzContext CalQtz8(const float* grad_ptr, size_t len, bool refresh);
```

`grad_ptr` 只是待量化 float 数组的首地址。名字中带 `grad`，是因为该数据通常来自更新/Push 路径；从算法角度看，它就是待压缩的 float 向量。

量化过程如下。

第一步，检查数据范围。Erdos 实现中如果元素绝对值大于 `3.0f`，则本次不使用 QTZ8。

第二步，为当前向量计算动态范围：

```cpp
min = min_element(values);
max = max(max_element(values), min + epsilon);
step = (max - min) / 252;
```

第三步，把普通非零值映射到线性格点：

```cpp
code = uint8_t(0.5f + (x - min) / step) + 3;
```

这里的 `0.5f + 截断` 相当于 round-to-nearest。最后加 3，是因为 code `0/1/2` 被保留给特殊值。

第四步，修正 near-zero 的符号：

```text
原值为 0                           -> code 0
原值 < 0，但普通还原值跨到了非负侧 -> code 1
原值 > 0，但普通还原值跨到了非正侧 -> code 2
其他值                             -> code 3..255
```

code `1/2` 的作用是避免很小的非零值经过舍入后丢失符号。

### 3.5 为什么除以 252，而不是 255

`uint8_t` 一共有 256 个取值，但前三个 code 有特殊含义：

```text
0 -> 精确零
1 -> 负的 near-zero
2 -> 正的 near-zero
```

普通线性区间使用 `3..255`。其中：

```text
code 3   -> min
code 255 -> max
```

从 3 到 255 之间正好有 252 个间隔，所以：

```text
step = (max - min) / 252
```

### 3.6 反量化公式

解码时，每个 code 按下面的映射还原：

```cpp
if (code == 0) return 0.0f;
if (code == 1) return -0.5f * step;
if (code == 2) return  0.5f * step;
return min + step * (code - 3);
```

完整映射是：

```text
0       -> 0
1       -> -0.5 * step
2       -> +0.5 * step
3       -> min
4       -> min + step
...
255     -> min + 252 * step = max
```

例如：

```text
min  = -126
max  = 126
step = 1
```

则：

```text
code 0   -> 0
code 1   -> -0.5
code 2   -> +0.5
code 3   -> -126
code 4   -> -125
code 255 -> 126
```

### 3.7 AVX2/FMA 如何加速解码

标量 `CalFP16` 一次处理一个 code。`SIMDCalFP16` 在 x86 上使用 256-bit AVX2 寄存器，一次处理 8 个 code：

1. `_mm_loadu_si64` 从任意对齐地址读取 8 个 `uint8_t` code。
2. `_mm256_cvtepu8_epi32` 将 8 个 unsigned byte 扩成 8 个 `int32` lane。
3. 生成三个 mask：`code == 1`、`code == 2`、`code > 2`。
4. `result` 初始为 0，因此 `code == 0` 的 lane 天然保留为 0。
5. `_mm256_blendv_ps` 按 lane 写入 `-0.5 * step` 和 `+0.5 * step`。
6. `_mm256_fmadd_ps` 计算普通值 `(code - 3) * step + min`。
7. 再通过 mask 把普通值写入 `code > 2` 的 lane。
8. `_mm256_storeu_ps` 一次写回 8 个 float。
9. 不足 8 个的尾部继续调用标量 `CalFP16`。

`__m256` 可以理解为一个放在 CPU SIMD 寄存器中的 `float[8]`，而 `__m256i` 是同样宽度的整数向量。`_mm256_*` intrinsic 通常会被编译器翻译成 `vpmovzxbd`、`vblendvps`、`vfmadd213ps` 等 CPU 指令。

### 3.8 mask 到底做什么

SIMD 一次处理 8 个 code，但每个 lane 可能属于不同分支。例如：

```text
code:  [0, 1, 2, 3, 4, 255, 1, 0]
mask1: [F, T, F, F, F, F,   T, F]  // code == 1
mask2: [F, F, T, F, F, F,   F, F]  // code == 2
mask3: [F, F, F, T, T, T,   F, F]  // code > 2
```

`_mm256_blendv_ps(a, b, mask)` 可以按 lane 理解为：

```cpp
result[i] = mask[i] ? b[i] : a[i];
```

整数比较得到的 true lane 是 `0xffffffff`，false lane 是 `0x00000000`。`_mm256_castsi256_ps` 只重新解释 bit，不做数值转换；`blendv` 根据每个 lane 的最高 bit 决定选 `a` 还是 `b`。

mask 的本质，是把标量代码中的四个条件分支变成 8 个 lane 上的并行条件选择。

### 3.9 SIMD 代码顺序为什么可以调整

Erdos 原实现是边计算 mask 边 blend；NextRecLib 版本把 `mask1/mask2/mask3` 先算完，再依次 blend。这个变化不影响结果，原因是：

- 三个 mask 都只依赖 `qtz_int32_value`，不依赖 `result`；
- `code == 1`、`code == 2`、`code > 2` 三个条件互斥；
- code 0 不命中任何 mask，始终保留初始值 0；
- 代码没有可观察副作用，只调整了临时变量的计算调度。

真正必须保持的数据依赖是：

```text
code - 3
  -> 转成 float
  -> FMA 计算 quantized_values
  -> 使用 mask3 blend 到 result
```

当前实现满足这条依赖链。因此这个 diff 不是业务计算顺序变化，而是无副作用临时量的调度变化。

### 3.10 编译选项与平台边界

QTZ8 x86 SIMD 实现需要：

```text
-mavx2
-mfma
-ffp-contract=off
```

其中 `-ffp-contract=off` 很重要：它避免编译器在标量尾部擅自把乘加融合成 FMA，从而造成与 Erdos 原标量实现的末位差异。显式 `_mm256_fmadd_ps` 仍然保留。

当前实现的边界：

- x86_64 编译目标默认要求运行机器支持 AVX2/FMA，没有 runtime dispatch；
- 老旧 x86 CPU 若不支持这些指令，可能触发 `SIGILL`；
- `ARM_BUILD=true` 时不加入 x86 flags，使用标量 fallback。

### 3.11 方案演进：早期 Proposed Plan 与最终落地

早期方案计划从 `next_rec_serving::AdaptiveQtz8CastTo` 移植完整单 record 解析器：

- 输入完整 `[bias][min][max][codes]` record；
- 输出 `float` 或 `Eigen::half`；
- 接口显式接收输入字节数和输出容量；
- 返回 `AdaptiveQtz8Status`；
- 做空指针、截断、容量和非有限边界检查；
- 只做标量解码，不做 AVX2。

后续确认“核心逻辑”的权威来源是 Erdos PS 的 `CalFP16/SIMDCalFP16`，最终 `feat/adaptive-qtz8-decompress` 分支采用了更底层的 kernel 方案：

```cpp
float CalFP16(float min, float step, uint8_t qtz_val);

void SIMDCalFP16(float min, float step, size_t len,
                 const uint8_t* qtz_ptr, float* output);
```

最终版本与早期方案的区别：

| 项目 | 早期 Proposed Plan | 最终实现 |
| --- | --- | --- |
| 参考入口 | next_rec_serving 完整 record decoder | Erdos PS `CalFP16/SIMDCalFP16` |
| 输入 | `[bias][min][max][codes]` | 已解析的 `min + step + codes` |
| 输出 | float / Eigen::half | float |
| 安全状态接口 | 有 | 无，保持 kernel 级接口 |
| SIMD | 不包含 | x86 AVX2/FMA，一次 8 个 |
| 编码 | 不包含 | 不包含 |
| 业务接入 | 不包含 | 不包含 |

因此不能把早期 `AdaptiveQtz8CastTo` API 和最终的 `CalFP16/SIMDCalFP16` 当成同时存在的现状。前者是完整 record 层设计，后者是最终落地的底层解码 kernel。

### 3.12 验证工作

最终实现的验证不只依赖代码阅读，还包括：

- 单元测试覆盖 `0/1/2/3/255` 和全部 256 个 code；
- 覆盖一个 AVX2 block、多个 block、少于 8 个元素的标量路径和 SIMD 尾部；
- 覆盖输入、输出未对齐；
- 将 SIMD 输出与标量公式逐元素比较；
- 独立对比 Erdos 与 NextRecLib，记录为 2,492 组 case、2,077,787 个元素 bitwise 一致；
- 通过反汇编确认生成 `vpmovzxbd`、`vblendvps` 和 `vfmadd213ps`。

对应测试命令为：

```bash
blade test //next_rec_lib/compression:qtz8_decompress_test \
  --toolchain=x86_64-x86_64-clang-2020 \
  --enable-bpt --os=bookworm --update-deps
```

### 3.13 当前代码边界与业务作用要分开说

从业务作用看，可以表述为：

> Adaptive QTZ8 在 NextRecLib 中负责降低 Embedding Value 的内存、存储和传输开销，并在查询后通过 AVX2/FMA 快速反量化为 float，供后续计算使用。

从当前代码状态看，需要更精确：

- QTZ8 代码位于 `feat/adaptive-qtz8-decompress` 分支；
- 模块提供底层 CPU 解码 kernel 和单元测试；
- 它不负责 QTZ8 编码，也不解析完整 serving record；
- 当前 kernel 尚未接入 `store`、`cache`、`gpu_pooling` 或 Fetch 主链路。

如果在简历或系统设计讨论中按“已经接入业务链路”的假设描述，可以使用前一段业务表述；做代码评审或陈述当前仓库状态时，则必须说明后一组边界。

### 3.14 我们做的 QTZ8 相关工作

这部分工作的核心是：

- 追溯 Erdos PS 的 Adaptive QTZ8 权威实现；
- 将标量 `CalFP16` 和 AVX2/FMA `SIMDCalFP16` 解码 kernel 移植到 NextRecLib；
- 保持特殊 code、线性公式和浮点计算顺序与原实现一致；
- 增加构建配置和单元测试；
- 通过大规模 bitwise 对比和反汇编验证正确性及 SIMD 指令生成。

面试中的简短说法：

> 在 NextRecLib 中引入 Adaptive QTZ8 Embedding 解码能力，将 Erdos PS 的标量及 AVX2/FMA kernel 迁移到独立 compression 模块，在降低 Embedding 内存、存储和传输成本的同时保证与原实现逐位一致。

---

## 4. DoubleHash 与 Adaptive QTZ8 如何共同优化内存

二者优化的对象不同，不能混为同一个方案：

| 层次 | 优化前的主要成本 | 使用的能力 | 作用 |
| --- | --- | --- | --- |
| Key/索引层 | 完整 FID、通用哈希表元数据 | DoubleHash | 压缩热索引，快速定位 resident/SSD 地址 |
| Value/Payload 层 | FP32/FP16 Embedding | Adaptive QTZ8 | 用 min/max + uint8 codes 压缩 Value |
| 正确性层 | signature false hit、数值实现差异 | 完整 FID 校验、bitwise parity | 防止错数据并保证解码兼容 |

整体效果可以概括为：

```text
DoubleHash：减少“找到一条 Embedding 需要多少索引内存”
QTZ8：      减少“这条 Embedding 本身需要多少数据空间”
```

它们共同服务于 Parameter Server / KV Cache 的内存优化目标。

---

## 5. 性能与正确性评估应该看什么

### 5.1 DoubleHash

- 索引 bytes/key 和进程 RSS；
- 可容纳 Key 数量；
- 负载因子、平均及 P99 probe 次数；
- Get/Put QPS 与 P95/P99 延迟；
- Rehash 耗时、峰值内存和并发影响；
- signature false hit 与 `record_fid_mismatch` 次数；
- `ssd_failed_keys` 的具体 reason 分布。

### 5.2 Adaptive QTZ8

- 压缩前后的 payload bytes；
- 内存、SSD 和网络字节数变化；
- 编码/解码吞吐以及 P95/P99 延迟；
- CPU 利用率和 AVX2/FMA 指令是否真正生成；
- 标量、SIMD 和 Erdos 原实现的一致性；
- MSE、MAE、最大误差、cosine similarity；
- 下游模型效果和线上业务指标变化。

没有真实测量数据时，不应编造节省比例、QPS 或延迟收益。理论上 FP32 payload 变成 8-bit code 接近 4:1，FP16 接近 2:1，但真实收益还会受到 min/max 元数据、record header、对齐、索引、内存碎片和副本数量影响。

---

## 6. 面试回答模板

### 6.1 一句话介绍项目

> 我负责推荐系统 Parameter Server 和 Embedding KV Cache 的内存优化：使用 DoubleHash 降低海量 FID 的热索引开销，并引入 Adaptive QTZ8 降低 Embedding Value 的内存、存储和传输成本。

### 6.2 DoubleHash 是做什么的

> DoubleHash 是 Hybrid KV Store 中从 FID hash 到 resident/SSD 统一地址的紧凑索引，用压缩 signature 降低单 Key 内存，并通过 record 中的完整 FID 校验避免误命中返回错数据。

### 6.3 QTZ8 是做什么的

> Adaptive QTZ8 为每段 Embedding 动态计算 min/max，把浮点元素压缩成 8-bit code；读取时通过 AVX2/FMA 批量还原成 float，以减少 Value 的内存、存储和网络开销。

### 6.4 我们具体做了什么

> DoubleHash 方向主要完成索引结构、31-bit signature alias 和 Hybrid V4/V5 一致性保护的分析；QTZ8 方向则把 Erdos PS 的标量及 AVX2/FMA 反量化 kernel 迁移到 NextRecLib，并通过单测、反汇编和两百多万元素的 bitwise 对比验证结果一致。

### 6.5 为什么不直接使用通用 ConcurrentHashMap

> 通用并发 HashMap 需要承担完整 Key、节点、桶、并发控制和 allocator 等通用成本。DoubleHash 针对 Embedding 地址索引做了紧凑布局，把完整 FID 放到 record 中做最终校验，因此热索引更小，同等内存预算能够服务更多 Key；代价是必须处理 signature alias 和 Rehash 的并发一致性。

### 6.6 为什么 QTZ8 还需要 SIMD

> QTZ8 节省了 Value 的存储和传输，但读取后增加了反量化计算。AVX2 一次处理 8 个 code，并使用 FMA 完成普通格点计算，可以降低解码开销，避免压缩收益被 CPU 成本抵消。

---

## 7. 简历表达

宽泛的一句话版本：

> 负责 TikTok Data 部门 Parameter Server 和 KV Cache 的内存优化，在 NextRecLib 中通过 DoubleHash 优化海量 Embedding KV 的索引与查询效率，并通过 QTZ8 压缩降低 Embedding 的内存、存储及传输开销。

技术细节更强的版本：

> 面向海量 Embedding KV 场景，分析并完善 Hybrid V4/V5 DoubleHash 索引的一致性保护，识别 31-bit signature 误命中并通过完整 FID 校验避免静默错读；迁移 Erdos Adaptive QTZ8 AVX2/FMA 解码 kernel，并通过大规模 bitwise 对比验证计算一致性。

---

## 8. 代码依据

### 8.1 DoubleHash / Hybrid V5

- `store/embedding/storage/hybrid_v5/hybrid_shard.h`：`using Hash = DoubleHash<>`。
- `store/embedding/storage/hybrid_v5/hybrid_shard.cc`：`InsertHash`、`FindHash`、resident/SSD 分流、完整 FID 校验与 `ssd_failed_keys`。
- `store/embedding/storage/hybrid_v5/double_hash/double_hash.h`：两级索引、查询、插入与 Rehash。
- `store/embedding/storage/hybrid_v5/double_hash/spinned_item.h`：第一层 block/probe/sign 路由信息。
- `store/embedding/storage/hybrid_v5/double_hash/crowd_hash.h`：第二层 signature 与 `UnifiedAddress` entry。
- `store/embedding/storage/hybrid_v5/double_hash/uaddr.h`：64-bit `UnifiedAddress` 编码。
- `store/embedding/storage/hybrid_v5/ssd/ssd_record.h`：SSD record 的完整 FID 与 modify time。
- `store/embedding/storage/hybrid_v5/memory/resident_block_cache.h`：resident record header。

### 8.2 Adaptive QTZ8

- Erdos `parameter_server/core/parameter/adaptive_qtz_vec_parameter.cpp`：`CalQtz8`、`CalFP16`、`SIMDCalFP16` 和 Fetch 解码路径，是本次核心 kernel 的权威来源。
- NextRecLib `feat/adaptive-qtz8-decompress` 分支的 `compression/qtz8_decompress.{h,cc}`：最终迁移的标量与 AVX2/FMA 解码实现。
- 同分支 `compression/qtz8_decompress_test.cc`：特殊 code、全部 code、SIMD block、标量尾部和未对齐输入测试。
- 同分支 `compression/BUILD`：`-mavx2`、`-mfma`、`-ffp-contract=off` 和 ARM fallback 配置。
- `next_rec_serving/src/resource/ps/qtz8_decompress.cc`：完整 `[bias][min][max][codes]` consumer-side record 解析参考，不是算法最初来源。

查看当前未检出分支中的 QTZ8 文件可使用：

```bash
git show feat/adaptive-qtz8-decompress:compression/qtz8_decompress.cc
git show feat/adaptive-qtz8-decompress:compression/qtz8_decompress_test.cc
git show feat/adaptive-qtz8-decompress:compression/BUILD
```
