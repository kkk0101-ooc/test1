# 一、计算机系统、GPU 与性能基础

[返回学习清单](学习清单.md#inference-list-system-foundations)

本章建立分析大模型推理系统所需的系统基础。核心目标不是背术语，而是能沿着下面的数据路径定位时间和资源消耗：

```text
请求线程 / 调度线程
        ↓
CPU 内存与 Page Cache
        ↓  H2D：PCIe / NVLink-C2C 等链路
GPU Global Memory（显存 / HBM）
        ↓
CUDA Kernel：Grid → Block → Warp → Thread
        ↓  多卡通信或 D2H
网络 / CPU / 流式响应
```

分析任何性能问题时，先回答四个问题：

1. 当前工作由 CPU、GPU、存储还是网络执行？
2. 执行单元是在计算、搬运数据、等待同步，还是等待调度？
3. 使用的时间和带宽是理论值、设备活动值，还是端到端有效值？
4. 优化后改善的是平均吞吐、尾延迟、SLO 达标率，还是仅提高了某个利用率指标？

---

<a id="sys-1-linux-concurrency"></a>

## 1. Linux 与并发基础

<a id="sys-1-1-process-thread-coroutine"></a>

### 1.1 进程、线程与协程

#### 进程 Process

进程是操作系统进行资源隔离和管理的基本单位。每个进程通常拥有独立的虚拟地址空间、文件描述符表和进程状态。

```text
进程 A：虚拟地址空间 A ──┐
                           ├─ 内核调度、物理内存、设备
进程 B：虚拟地址空间 B ──┘
```

- 隔离性强，一个进程崩溃通常不会直接破坏另一个进程的地址空间。
- 进程间共享数据需要 IPC，例如管道、Socket、共享内存或 RPC。
- 创建和切换通常比线程更重，但实际成本取决于地址空间、缓存和工作集，而不是固定常数。

#### 线程 Thread

线程是内核调度 CPU 时间的基本执行单元。同一进程内的线程共享代码、堆、全局变量和文件描述符，但各自拥有栈、寄存器和程序计数器。

```text
同一进程
├── 共享：虚拟地址空间、堆、文件描述符
├── 线程 1：栈、寄存器、程序计数器
└── 线程 2：栈、寄存器、程序计数器
```

线程间共享数据方便，但必须处理竞态、锁竞争和缓存一致性。Python 中 CPU 密集型字节码还会受 GIL 约束；底层 C/CUDA 算子可以释放 GIL，因此不能简单地说“Python 多线程一定不能并行”。

#### 协程 Coroutine

协程通常由用户态运行时调度，任务在 `await`、`yield` 等显式挂起点主动让出执行权。大量协程可以复用少量内核线程，适合高并发 I/O 等待。

```text
一个内核线程
├── 协程 A：运行 → await I/O ─────────→ 恢复
├── 协程 B：        运行 → await I/O ─→ 恢复
└── 协程 C：               运行 → 完成
```

协程不会自动让 CPU 密集计算并行。如果协程中执行长时间不让出的 CPU 工作，会阻塞整个事件循环。

#### 切换成本

```text
总成本 ≈ 调度开销
       + 寄存器/栈状态切换
       + TLB 与 CPU Cache 命中率变化
       + 共享数据同步和迁移成本
```

一般而言，用户态协程切换比内核线程切换轻，线程切换又常比跨地址空间的进程切换轻，但这只是常见趋势。若工作集破坏缓存或线程跨 NUMA 节点迁移，间接成本可能远大于调度动作本身。

大模型服务中的典型使用：

- 多进程：隔离不同 GPU Worker 或模型副本。
- 多线程：Tokenization、请求处理、通信进度和后处理。
- 协程：网络连接、异步请求队列和流式输出。

<a id="sys-1-2-virtual-memory"></a>

### 1.2 虚拟内存、页、缺页、内存映射与 Page Cache

程序访问的是虚拟地址，不直接访问物理地址。MMU 根据页表把虚拟页映射到物理页：

$$
\text{virtual address}
\xrightarrow{\text{page table / TLB}}
\text{physical address}
$$

虚拟地址通常可拆为：

$$
\text{virtual address}=\text{virtual page number}+\text{page offset}
$$

页是内存映射和保护的基本单位，常见基础页大小为 4 KiB；系统也可能使用 Huge Page。TLB 缓存近期的地址翻译结果，TLB Miss 会增加地址转换成本。

CPU 访问尚未建立有效映射的虚拟页时发生缺页异常：

- Minor Page Fault：所需页已在内存中，只需建立或修正映射。
- Major Page Fault：需要从磁盘等慢速设备读取数据，延迟通常明显更高。

“申请了内存”不等于“对应物理页已经全部分配”。按需分页会在首次触碰页面时才真正建立映射，所以首次访问大块内存可能比后续访问慢。

- `VIRT`：虚拟地址空间大小，不等于实际占用的物理内存。
- `RSS`：当前驻留在物理内存中的页总量，包含一部分共享页。
- `PSS`：把共享页按共享者数量折算后的占用，更适合估算多进程的实际分摊。

#### 内存映射 mmap

`mmap` 把文件或匿名对象映射到进程虚拟地址空间。程序像访问内存一样访问文件页，内核按需加载。

- 可按需读取大文件，不必一次把全部数据复制进用户缓冲区。
- 多个进程可以共享只读映射页。
- 适合权重文件加载、共享内存和随机访问。

但 `mmap` 不等于数据已在内存，更不等于“零成本”。首次访问仍可能触发 Major Page Fault；随机访问还可能造成频繁缺页。

#### Page Cache

Linux 会使用空闲内存缓存文件内容。普通 `read` 和文件映射通常都会利用 Page Cache：

```text
磁盘 / 网络文件系统
        ↓ 首次读取
Page Cache
        ↓ 复制或映射
进程地址空间
```

因此，第二次加载模型明显变快可能只是文件数据已经进入 Page Cache，而不一定是模型框架优化。`free` 中的 `buff/cache` 通常是可回收缓存，不能简单视为“内存泄漏”。

<a id="sys-1-3-concurrency-concepts"></a>

### 1.3 同步/异步、阻塞/非阻塞、并发/并行

这三组概念描述不同维度，不能混用。

| 概念 | 关注的问题 | 含义 |
|---|---|---|
| 同步 / 异步 | 结果如何通知 | 调用者等待结果，或任务提交后由事件、回调、Future 等通知完成 |
| 阻塞 / 非阻塞 | 当前线程是否能继续 | 系统调用是否让当前线程睡眠等待 |
| 并发 / 并行 | 多个任务如何推进 | 时间段内交错推进，或同一时刻在多个执行单元上运行 |

- 阻塞同步：线程调用 `read`，数据到达前线程睡眠，返回时结果已经可用。
- 非阻塞同步：线程调用 `read`，无数据时立刻得到 `EAGAIN`，随后主动重试。
- 异步：提交操作后立即继续，由完成事件、回调或 Future 告知结果。
- 单核可以并发执行多个任务，但不能在同一时刻真正并行执行多个 CPU 指令流。
- CUDA Kernel 发射通常对 CPU 异步；这不代表两个 Kernel 一定并行，它们还受 Stream 顺序、依赖和 GPU 资源限制。

<a id="sys-1-4-lock-atomic-race-deadlock-queue"></a>

### 1.4 锁、原子操作、竞态、死锁和生产者—消费者队列

多个执行单元并发访问共享状态，且结果取决于执行顺序时，就存在竞态。即使一条源代码看似简单，也可能包含读、改、写多个步骤：

```text
counter += 1

实际近似为：load counter → add 1 → store counter
```

两个线程交错执行时可能丢失更新。

- Mutex：同一时刻只允许一个线程进入临界区，能保护一组不变量，但竞争会导致等待和上下文切换。
- Read-Write Lock：读多写少时允许多个读者并发，写者独占。
- Atomic：保证特定读改写不可分割，适合计数器、状态位等简单状态；不能自动保护跨多个变量的复杂不变量。
- Semaphore：用计数限制同时进入某一区域的任务数量，常用于容量控制。
- Condition Variable：等待“某个条件成立”，通常与互斥锁配合。

经典死锁需要同时满足：互斥、持有并等待、不可抢占、循环等待。常见预防方式：

- 所有线程按统一顺序获取多把锁。
- 缩小临界区，不在持锁期间进行慢 I/O 或调用未知代码。
- 使用超时、`try_lock` 和故障日志。
- 能用消息传递或单所有者状态时，减少共享可变状态。

生产者—消费者队列是推理服务调度的基础模型：

```text
请求接收者（生产者） → 有界队列 → Batch 调度器 / GPU Worker（消费者）
```

- 生产速率长期大于消费速率时，队列必然增长；无界队列只是在推迟 OOM。
- 队列满时必须定义背压策略：阻塞、拒绝、降级或丢弃。
- 队列长度是等待任务数，不等于吞吐；它通常反映供需失衡。
- 仅把队列上限设大，会增加尾延迟，不能提高稳定处理能力。

<a id="sys-1-5-linux-observation-tools"></a>

### 1.5 Linux 基础排查工具

| 工具 | 重点观察 | 常用示例 |
|---|---|---|
| `top` / `htop` | 进程、线程 CPU、内存、Load Average | `top -H -p <PID>` |
| `ps` | 进程/线程的静态快照、状态和亲和性 | `ps -eLo pid,tid,psr,pcpu,pmem,stat,comm` |
| `free` | 可用内存、Page Cache、Swap | `free -h` |
| `vmstat` | 运行队列、换页、块 I/O、CPU 等待 | `vmstat 1` |
| `iostat` | 块设备吞吐、延迟和队列 | `iostat -xz 1` |
| `lsof` | 进程打开的文件、Socket 和设备 | `lsof -p <PID>` |

`vmstat 1` 的关键字段：

- `r`：等待或正在使用 CPU 的可运行任务数。持续远大于可用 CPU 数，可能存在 CPU 排队。
- `si/so`：每秒换入/换出；持续非零可能说明内存压力。
- `bi/bo`：块设备读入/写出。
- `us/sy/id/wa`：用户态、内核态、空闲和 I/O Wait 的 CPU 时间比例。

`iostat -xz 1` 的关键字段：

- `r/s`、`w/s`：每秒读写请求数；`rkB/s`、`wkB/s`：吞吐。
- `await`：请求的平均完成时间，通常包含排队与设备服务时间。
- `%util`：设备忙碌程度；对现代并行存储设备，不能单独把 100% 解释为性能上限。

`top` 中 Load Average 不是 CPU 利用率。Linux Load 包含可运行任务以及部分不可中断睡眠任务；高 Load 可能来自 CPU 竞争，也可能来自 I/O 卡住。

基础排查顺序：

```text
1. ps/top：谁在消耗资源，线程是否集中在少数 CPU？
2. free/vmstat：是否有内存压力、换页或长运行队列？
3. iostat：是否有存储排队和高延迟？
4. lsof：进程实际打开了哪些模型文件、设备与端口？
5. GPU Profiler：CPU 问题是否进一步造成 GPU 空洞？
```

<a id="sys-1-6-numa-pinned-zero-copy"></a>

### 1.6 NUMA、CPU 亲和性、Pinned Memory 与零拷贝

多路 CPU 服务器中，内存通常分属于不同 NUMA Node。CPU 访问本地节点内存通常比访问远端节点具有更低延迟和更高有效带宽。

```text
NUMA Node 0：CPU 0-... ─ 本地内存 0 ─ PCIe ─ GPU 0
          ╲              远端互联              ╱
NUMA Node 1：CPU ...   ─ 本地内存 1 ─ PCIe ─ GPU 1
```

如果为 GPU 0 准备数据的线程运行在 Node 1，且内存也分配在 Node 1，H2D 路径可能跨 NUMA 互联。可以查看：

```bash
lscpu
numactl --hardware
nvidia-smi topo -m
taskset -cp <PID>
```

CPU 亲和性把线程限制到指定 CPU；内存策略决定页面尽量从哪个 NUMA Node 分配。绑定错误会恶化性能，因此应结合 GPU、NIC 和 NUMA 拓扑设置，而不是盲目绑核。

普通 Pageable Host Memory 可能被操作系统换出或移动。GPU DMA 传输需要稳定的物理页，因此框架常先把数据复制到临时 Pinned（Page-locked）缓冲区。

```text
Pageable 内存：用户缓冲区 → 临时 Pinned 缓冲区 → DMA → GPU
Pinned 内存：  用户 Pinned 缓冲区 ───────────→ DMA → GPU
```

Pinned Memory 通常能提高 H2D/D2H 吞吐，也是许多真正异步 CPU↔GPU DMA 的必要条件。配合独立 Stream，数据传输可能与 Kernel 重叠。但 Pinned 页不能被正常换出，过量使用会挤压系统可分页内存，注册/注销本身也有成本。

PyTorch 常见路径：

```python
loader = DataLoader(dataset, pin_memory=True)
batch = batch.to("cuda", non_blocking=True)
```

`non_blocking=True` 只表达允许异步；是否真的重叠，还取决于源内存、Stream、硬件复制引擎以及后续依赖。

“零拷贝”不是唯一机制，必须说明省掉的是哪一次复制：

- `mmap`：减少文件读取到用户缓冲区时的显式复制和管理。
- `sendfile`：让文件数据在内核路径中直接送往 Socket，减少用户态往返。
- CUDA Mapped Host Memory：GPU 直接访问映射的 Host Memory，避免显式 H2D，但访问仍经过较慢的主机互联。
- GPUDirect 类技术：在支持的软硬件路径上减少 CPU 中转。

零拷贝不等于零数据移动。若 GPU 会重复访问一块数据，把它一次复制到 HBM 往往比每次跨 PCIe 读取更快。

<a id="sys-1-7-io-sse-streaming"></a>

### 1.7 同步 I/O、异步 I/O、SSE 与流式响应

```text
阻塞 I/O：
线程 → read() → 睡眠等待 → 数据就绪 → 返回

非阻塞 I/O + 事件循环：
线程 → epoll 等待多个 fd → 某 fd 就绪 → read() → 处理

异步 I/O：
提交读请求 → 执行其他工作 → 收到完成通知
```

`epoll` 解决的是“哪些文件描述符现在可读/可写”，通常仍由应用执行实际 `read/write`；`io_uring` 等接口可以支持更完整的异步提交与完成模型。

SSE（Server-Sent Events）是在一个长连接 HTTP 响应上，由服务器单向持续发送文本事件：

```text
客户端请求
   ↓
服务端设置 Content-Type: text/event-stream
   ↓
每生成若干 Token：data: {...}\n\n
   ↓
结束事件 / 关闭连接
```

SSE 适合服务器向客户端持续推送生成结果；若需要全双工消息，可使用 WebSocket 等机制。流式链路还应区分：GPU 生成 Token、CPU 采样与 Detokenization、序列化、Socket 写入、代理缓冲和客户端渲染。

所以“每 Token GPU 时间”不等于用户观察到的 ITL。若反向代理、TCP 缓冲或应用攒批，GPU 已经完成的 Token 也可能延迟送达。

---

<a id="sys-2-gpu-cuda"></a>

## 2. GPU 与 CUDA 基础

<a id="sys-2-1-host-device-kernel-stream-event"></a>

### 2.1 Host、Device、Kernel、Stream 与 Event

#### 基本对象

- Host：CPU 及其内存所在的一侧，运行 Python/C++ 服务、调度逻辑和 CUDA Runtime 调用。
- Device：GPU 及其显存所在的一侧，执行大规模并行计算。
- Kernel：在 GPU 上执行的函数；一次发射会创建大量线程执行同一段程序。
- Stream：Device 工作的有序命令队列。同一 Stream 内按顺序执行，不同 Stream 在依赖和资源允许时可能并发或重叠。
- Event：插入 Stream 的设备侧时间点，可用于表达依赖和测量 GPU 时间。

典型执行路径：

```text
Host 代码
  ├── enqueue H2D copy ─┐
  ├── launch kernel A   ├→ CUDA Stream → Device 执行
  ├── record event      │
  └── launch kernel B ──┘

CPU 提交完成 ≠ GPU 执行完成
```

CPU 发射 Kernel 通常只把命令排入队列，随后即可继续运行。只有遇到结果依赖、显式同步、隐式同步 API 或队列压力等情况，CPU 才可能等待 GPU。

同一 Stream 保证顺序：

```text
Stream 0：H2D(A) → Kernel(A) → D2H(A)
```

不同 Stream 只有在没有未解决的依赖且硬件资源允许时才可能重叠：

```text
Stream 0：H2D(A) ─────→ Kernel(A)
Stream 1：       Kernel(B) ─────→ D2H(B)
```

“放到不同 Stream”不等于“一定并行”。两个 Kernel 若各自占满 SM，仍可能串行；H2D 和 Kernel 能否重叠还取决于 Pinned Memory、复制引擎和数据依赖。

Event 除了计时，也能建立跨 Stream 依赖：

```python
producer.record_event(ready)
consumer.wait_event(ready)
```

这表示 Consumer Stream 在该 Event 完成后才能继续，但不要求整个 Device 同步。

<a id="sys-2-2-execution-hierarchy"></a>

### 2.2 Grid、Block、Warp 与 Thread

CUDA 的逻辑执行层次：

```text
Kernel launch
└── Grid
    ├── Block 0
    │   ├── Warp 0：Thread 0 ... 31
    │   └── Warp 1：Thread 32 ... 63
    ├── Block 1
    └── ...
```

- Thread：执行 Kernel 程序的逻辑线程，使用自己的索引和逻辑寄存器。
- Warp：NVIDIA GPU 上通常由 32 个相邻线程组成，是 SIMT 指令调度的基本单位。
- Block：一组可通过 Shared Memory 和块内同步协作的线程；整个 Block 被调度到同一个 SM。
- Grid：一次 Kernel 发射产生的全部 Block。
- SM（Streaming Multiprocessor）：实际容纳和调度多个 Block/Warp 的硬件单元。

一维线程常用全局索引：

$$
i=\text{blockIdx.x}\times\text{blockDim.x}+\text{threadIdx.x}
$$

若输入长度为 $N$，通常还要做边界判断：

```cuda
if (i < N) {
    y[i] = f(x[i]);
}
```

Block 之间原则上应可独立、以任意顺序执行。普通 Kernel 内可用 `__syncthreads()` 做 Block 内同步，但不能用它同步整个 Grid。需要全局同步时，最常见做法是结束当前 Kernel，再发射下一个 Kernel。

大模型算子不会简单地令“一个线程算一个矩阵”。高性能 GEMM/Attention 会把数据切成 Tile，让 Block/Warp 协作加载、计算和复用数据。

<a id="sys-2-3-memory-hierarchy"></a>

### 2.3 Global Memory、Shared Memory、Register 与 Cache

GPU 存储层次没有一个跨架构恒定的延迟数值，应重点掌握容量、作用域和管理方式：

| 存储 | 典型作用域 | 管理方式 | 特点 |
|---|---|---|---|
| Register | 单 Thread | 编译器分配 | 最靠近计算单元，容量很小；用量过多限制 Occupancy |
| Shared Memory | 单 Block | Kernel 显式组织 | 片上、低延迟，适合线程协作和 Tile 复用 |
| L1 Cache | SM 附近 | 硬件为主 | 缓存局部访问；具体结构随架构变化 |
| L2 Cache | 整个 GPU 共享 | 硬件为主 | 在 HBM 之前吸收跨 SM 的数据复用 |
| Global Memory / HBM | 整个 Device | 程序分配、硬件缓存 | 容量大、带宽高，但相对片上存储延迟高 |

数据复用是 Kernel 优化的核心：

```text
差：每次计算都从 HBM 重复读取同一元素

好：HBM → Shared Memory Tile / Cache → 多次计算复用
```

注意两个容易混淆的概念：

- CUDA 的 Local Memory 是线程私有的地址空间概念，但物理上通常位于显存，并非快速片上内存。
- 寄存器不足发生 Spill 时，值可能落到 Local Memory，从而产生额外显存流量。

Shared Memory 是 Block 共享资源，分配过多会减少一个 SM 能同时驻留的 Block 数；Register 用量也会产生类似约束。因此“更多缓存到片上”与“保留足够并发 Warp”之间需要权衡。

<a id="sys-2-4-data-transfers"></a>

### 2.4 H2D、D2H 与 D2D 数据传输

- H2D（Host to Device）：CPU 内存到 GPU 显存，例如把输入张量或权重传入 GPU。
- D2H（Device to Host）：GPU 显存到 CPU 内存，例如取回结果或诊断数据。
- D2D（Device to Device）：同一 GPU 内复制，或在支持 Peer Access 的 GPU 之间传输。

传输时间的基本下界：

$$
T_{\text{transfer}}\gtrsim
T_{\text{setup}}+
\frac{\text{Bytes}}{BW_{\text{effective}}}
$$

小传输通常更容易受固定启动开销支配；大传输更接近链路带宽上限。应报告有效带宽：

$$
BW_{\text{effective}}=
\frac{\text{Bytes transferred}}{T_{\text{transfer}}}
$$

常见优化原则：

- 避免在循环中频繁把小 Tensor H2D/D2H，尽量合并传输。
- 权重和 KV Cache 等反复使用的数据应尽量常驻 Device。
- 需要重叠 H2D 与计算时，使用 Pinned Host Memory、非阻塞复制和独立 Stream，并验证 Timeline。
- 多 GPU 传输先确认实际拓扑：同机 GPU 可能经过 NVLink/NVSwitch，也可能绕行 PCIe 和 CPU Root Complex。
- 一个 PyTorch Tensor 的 `.to("cuda")` 可能发生真实复制，也可能因已在目标设备而直接返回；应根据源设备和 Profiler 判断。

<a id="sys-2-5-warp-occupancy-memory"></a>

### 2.5 Warp Divergence、Occupancy、Coalescing 与 Bank Conflict

#### Warp Divergence

同一 Warp 中的线程执行不同控制流分支时，硬件需要用活动掩码分别执行相关路径：

```cuda
if (threadIdx.x % 2 == 0) {
    path_a();
} else {
    path_b();
}
```

如果一个 Warp 的一半线程走 A、一半走 B，两条路径可能都要执行，未参与当前路径的线程被屏蔽。性能损失取决于分支是否在线程间分歧、各路径工作量和编译器/架构行为。所有线程作出同样选择的分支不构成 Warp Divergence。

#### Occupancy

Occupancy 通常定义为一个 SM 上活跃 Warp 数占该 SM 支持的最大活跃 Warp 数的比例：

$$
\text{Occupancy}=
\frac{\text{active warps per SM}}
{\text{maximum active warps per SM}}
$$

它受以下资源共同限制：

- 每个 Block 的线程数与 Warp 数。
- 每个线程的 Register 用量。
- 每个 Block 的 Shared Memory 用量。
- 架构允许的最大 Block/Warp/Thread 数。

足够的活跃 Warp 能在某个 Warp 等待内存时执行其他 Warp，以隐藏延迟。但 Occupancy 高不等于性能必然高：已经达到延迟隐藏需求后，继续提高 Occupancy 未必有收益，还可能以减少寄存器或 Tile 复用为代价。

#### Memory Coalescing

一个 Warp 的 Global Memory 请求若落在少量连续、对齐的内存段中，硬件可以用较少的内存事务完成访问：

```text
合并良好：thread t 访问 x[base + t]
跨步访问：thread t 访问 x[base + t * stride]
```

同样读取 32 个元素，跨步或离散地址可能需要更多事务并搬运许多无用字节，导致有效带宽下降。矩阵转置、Layout 和 Tensor 是否 Contiguous 都可能影响合并访问。

#### Shared Memory Bank Conflict

Shared Memory 被划分为多个 Bank。同一 Warp 的多个线程访问同一个 Bank 的不同地址时，访问可能被拆成多次，形成 Bank Conflict。

```text
无冲突：相邻线程访问不同 Bank
有冲突：多个线程访问同一 Bank 的不同地址
广播：   多线程读取同一地址，通常可由硬件高效处理
```

常见缓解方法是改变 Shared Memory 布局，例如给二维 Tile 增加 Padding。具体 Bank 数量和映射应以目标 GPU 架构为准。

<a id="sys-2-6-async-timing"></a>

### 2.6 异步 Kernel 发射与正确计时

下面的墙钟计时通常只测到了 CPU 发射开销，而没有等待 GPU 完成：

```python
start = time.perf_counter()
y = torch.mm(a, b)  # 通常异步排队
elapsed = time.perf_counter() - start
```

方法一：在计时边界同步，测量 CPU 观察到的墙钟时间：

```python
torch.cuda.synchronize()
start = time.perf_counter()
y = torch.mm(a, b)
torch.cuda.synchronize()
elapsed_s = time.perf_counter() - start
```

方法二：使用 CUDA Event，测量同一 Stream 上两个设备事件之间的 GPU 时间：

```python
start = torch.cuda.Event(enable_timing=True)
end = torch.cuda.Event(enable_timing=True)

# Warm-up：排除首次初始化、JIT 和缓存建立等成本
for _ in range(10):
    torch.mm(a, b)
torch.cuda.synchronize()

start.record()
for _ in range(100):
    torch.mm(a, b)
end.record()
end.synchronize()

elapsed_ms = start.elapsed_time(end)
avg_ms = elapsed_ms / 100
```

计时必须说明边界：

- CUDA Event 适合测设备队列中的 GPU 工作，不包含前面的 CPU 调度、排队和后面的网络发送。
- 端到端延迟应在请求入口和响应完成处使用墙钟测量。
- 吞吐测试前需要 Warm-up，并执行足够多次重复，报告分布而非只报一次。
- 调试时可用同步执行定位异步报错，但强制同步会改变性能，不应用作正常基准设置。

<a id="sys-2-7-cuda-graph"></a>

### 2.7 CUDA Graph

常规执行中，CPU 每一步都要发起 CUDA API 和 Kernel Launch：

```text
普通：CPU launch A → launch B → launch C → 下一轮再重复

Graph：捕获 A → B → C 的依赖图
       CPU 一次 replay → GPU 重放整张图
```

若单个 Kernel 很短、每轮发射数量多，CPU Launch Overhead 可能造成 GPU 空洞。CUDA Graph 将一组操作捕获后整体重放，可以减少重复提交开销并让执行时间更稳定。

适合：

- 操作序列重复且稳定。
- Tensor Shape、控制流和内存地址可固定或落入少量 Bucket。
- 单次 GPU 工作较短，CPU 发射开销占比明显。

限制：

- 捕获期间的操作必须满足 CUDA Graph 捕获要求，并非所有库调用都支持。
- 重放依赖稳定的内存地址，通常需要预分配静态输入/输出缓冲区。
- 动态 Shape、动态控制流和请求 Batch 变化需要 Padding、Bucketing 或多张 Graph。
- Graph 减少的是提交开销，不会自动降低算子的 FLOPs 或 HBM 流量。

因此 CUDA Graph 更可能改善 Launch-bound 工作；若主要瓶颈是长时间 GEMM 或通信，它的收益通常有限。

<a id="sys-2-8-triton-basics"></a>

### 2.8 阅读基础 CUDA/Triton Kernel

阅读 Kernel 时先找四样东西：

1. 每个 Program/Block 负责哪一块输出，即 Tile。
2. 如何由 Program ID 和局部 Offset 计算全局地址。
3. 边界如何用 Mask 保护。
4. Block Size 如何影响并行度、访存和资源用量。

Triton 向量加法示意：

```python
@triton.jit
def add_kernel(x_ptr, y_ptr, out_ptr, n: tl.constexpr,
               BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(axis=0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n

    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    tl.store(out_ptr + offsets, x + y, mask=mask)
```

- `pid`：当前 Program Instance 的编号，类似确定当前处理哪个 Block/Tile。
- `offsets`：该 Program 处理的一组元素位置。
- `mask`：最后一个 Tile 超出 `n` 时屏蔽非法地址。
- `BLOCK_SIZE`：Tile 大小。太小可能并行工作不足、Launch 数增加；太大可能增加寄存器压力或无效元素。

真实 GEMM/Attention Kernel 还应继续观察：输入 Layout、Tile 在 Shared Memory/Register 中如何复用、归约维度、流水线 Stage、Warp 数以及数值精度。

---

<a id="sys-3-performance-models"></a>

## 3. 性能分析模型

<a id="sys-3-1-metrics"></a>

### 3.1 延迟、吞吐、带宽、FLOPs/FLOPS 与利用率

#### 延迟 Latency

完成一个操作或请求所需的时间：

$$
T=t_{\text{finish}}-t_{\text{start}}
$$

必须明确计时边界：

- Kernel Latency：单个 Kernel 在 GPU 上执行的时间。
- GPU Step Latency：若干 Kernel、Memcpy 和设备同步的总时间。
- 服务端延迟：从服务收到请求到服务完成响应。
- 客户端端到端延迟：还包含网络、代理和客户端处理。

多个阶段串行时，近似相加：

$$
T_{\text{e2e}}
=T_{\text{queue}}+T_{\text{CPU}}+T_{\text{H2D}}
+T_{\text{GPU}}+T_{\text{D2H}}+T_{\text{network}}
$$

若阶段发生重叠，则不能简单全部相加；应从 Timeline 观察关键路径。

#### 吞吐 Throughput

单位时间完成的工作量：

$$
Q=\frac{N_{\text{completed}}}{\Delta t}
$$

大模型服务可用请求/秒、输入 Token/秒、输出 Token/秒或总 Token/秒表示。不同请求长度下，只报请求/秒可能掩盖实际计算量；只报 Token/秒又可能掩盖单请求等待时间。

并发不等于吞吐。增加并发通常先提高设备利用率和吞吐，达到饱和点后主要增加排队与尾延迟。

#### 带宽 Bandwidth

单位时间搬运的字节数：

$$
BW=\frac{\text{Bytes moved}}{\Delta t}
$$

要区分：

- 理论峰值带宽：硬件规格上限。
- 实测链路带宽：基准测试在特定数据规模、方向和拓扑下得到的值。
- 算子有效带宽：根据算子必要字节量和耗时反推的值。

GB/s 与 GiB/s 不同：

$$
1\ \text{GB}=10^9\ \text{Bytes},\qquad
1\ \text{GiB}=2^{30}\ \text{Bytes}
$$

#### FLOPs 与 FLOPS

- FLOPs：Floating-point Operations，某项工作包含的浮点运算次数，是“工作量”。
- FLOP/s 或 FLOPS：每秒完成的浮点运算数，是“速率”。

例如矩阵乘法：

$$
A_{M\times K}B_{K\times N}=C_{M\times N}
$$

若把一次乘法和一次加法分别计为一次浮点操作，则近似：

$$
\text{FLOPs}_{\text{GEMM}}\approx 2MKN
$$

实测计算吞吐：

$$
P_{\text{achieved}}=\frac{2MKN}{T}
$$

比较峰值时必须保持数据类型和计数口径一致。FP32、TF32、FP16、BF16、FP8 的硬件峰值不同，是否使用 Tensor Core 也会改变上限。

#### 利用率 Utilization

“利用率”必须带定义：

- `nvidia-smi` 的 GPU-Util：采样窗口内 GPU 是否有 Kernel 活跃的时间比例，不等于计算单元达到了峰值 FLOPS。
- SM Active：SM 有活跃工作的周期比例。
- Tensor Core / ALU 利用率：特定执行管线的活跃程度。
- Memory Bandwidth Utilization：实际带宽相对可达或理论峰值的比例。
- Model FLOPs Utilization 等模型级指标：有效模型计算吞吐与设备峰值的比例，需要明确公式和峰值口径。

一个 Memory-bound Kernel 可以有很高 GPU-Util，但计算吞吐远低于峰值；一个低效的忙等 Kernel 也可以让 GPU 看起来一直“忙”。

<a id="sys-3-2-arithmetic-intensity"></a>

### 3.2 算术强度 Arithmetic Intensity

算术强度表示每搬运一个字节完成多少浮点运算：

$$
I=\frac{\text{FLOPs}}{\text{Bytes moved}}
\quad [\text{FLOPs/Byte}]
$$

这里的 Bytes 应与所分析的存储层次一致。GPU Roofline 通常关注 HBM 与计算单元之间的流量；若分析 PCIe，则要单独建立 Host↔Device 的传输模型。

例 1：读取两个 FP32 向量并写出一个 FP32 向量：

$$
y_i=a_i+b_i
$$

每个元素约有 1 FLOP，最低需要读取 8 Bytes、写入 4 Bytes：

$$
I\approx\frac{1}{12}=0.083\ \text{FLOPs/Byte}
$$

算术强度很低，通常更容易受内存带宽限制。

例 2：方阵 GEMM，忽略缓存不理想和写回以外的额外流量：

$$
C_{N\times N}=A_{N\times N}B_{N\times N}
$$

计算量约为 $2N^3$ FLOPs。若每个 FP16 输入各从 HBM 读取一次，FP16 输出写回一次，则理想最低流量约为 $6N^2$ Bytes：

$$
I_{\text{ideal}}\approx\frac{2N^3}{6N^2}=\frac{N}{3}
$$

矩阵越大、Tile 复用越充分，算术强度越高。实际值还受数据类型、Cache、重复读取、中间结果和实现影响。

增加算术强度通常依靠数据复用或融合，而不是凭空增加无用计算：

- Tiling：数据从 HBM 载入片上存储后被多次使用。
- Operator Fusion：中间结果不落回 HBM。
- Batch 增大：权重可能被更多 Token/样本复用。
- FlashAttention：通过分块和在线 Softmax 减少中间注意力矩阵的 HBM 读写。

<a id="sys-3-3-roofline"></a>

### 3.3 Roofline 模型

Roofline 给出特定算术强度下的性能上界：

$$
P\leq
\min\left(P_{\text{peak}},\ I\cdot BW_{\text{mem}}\right)
$$

其中：

- $P$：可达到的计算性能，单位 FLOP/s。
- $P_{\text{peak}}$：目标数据类型下的计算峰值。
- $I$：算术强度，单位 FLOPs/Byte。
- $BW_{\text{mem}}$：所分析存储层次的带宽，单位 Bytes/s。

转折点 Ridge Point：

$$
I^*=\frac{P_{\text{peak}}}{BW_{\text{mem}}}
$$

- 当 $I<I^*$，Roofline 上界为 $I\cdot BW_{\text{mem}}$，更可能 Memory-bound。
- 当 $I>I^*$，Roofline 上界为 $P_{\text{peak}}$，才有机会 Compute-bound。

算例：假设某 GPU 的目标精度峰值为 $100$ TFLOP/s，可达 HBM 带宽为 $2$ TB/s，则：

$$
I^*=\frac{100\times10^{12}}{2\times10^{12}}
=50\ \text{FLOPs/Byte}
$$

- 算子 $I=10$ 时，带宽屋顶为 $20$ TFLOP/s，不可能仅靠提高计算峰值达到 $100$ TFLOP/s。
- 算子 $I=100$ 时，理论上限由 $100$ TFLOP/s 的计算屋顶决定。

Roofline 是上界模型，不保证能达到屋顶。即便被归为 Compute-bound，性能也可能因低 Occupancy、依赖链、分支、布局、指令组合或小矩阵形状而远低于峰值。

<a id="sys-3-4-bottleneck-types"></a>

### 3.4 Compute-bound、Memory-bound、Communication-bound 与 Launch-bound

| 类型 | 主要限制 | Timeline / 指标特征 | 优化方向 |
|---|---|---|---|
| Compute-bound | ALU/Tensor Core 计算能力 | 长计算 Kernel；计算管线繁忙；已接近对应精度屋顶 | 更高效指令、Tensor Core、减少 FLOPs、改进矩阵形状 |
| Memory-bound | HBM/Cache 数据供给 | 内存带宽接近上限，计算管线未满；低算术强度 | 融合、Tiling、复用、压缩数据、改善合并访问 |
| Communication-bound | GPU 间或节点间通信 | NCCL/MPI 区间长，Kernel 等待 Collective；扩卡效率差 | 降低通信量、拓扑映射、重叠计算通信、优化 Collective |
| Launch-bound | CPU/Runtime 提交 | 大量短 Kernel，中间有 GPU 空洞；CPU API 时间显著 | 融合、CUDA Graph、减少同步、批量化 |

判断必须基于证据组合，而不是看到一个指标就下结论：

1. 用 Timeline 找关键路径及空洞。
2. 看 Kernel 时长、形状、计算/内存相关指标。
3. 计算 FLOPs、必要字节和有效带宽的数量级。
4. 设计只改变一个关键变量的实验。

常用验证实验：

- 增大矩阵或 Batch 后计算吞吐明显上升：原来可能形状过小或 Launch-bound。
- 融合多个逐元素算子后显著变快：原来可能受 Launch 和 HBM 中间结果读写限制。
- 改用更低字节数的数据类型后近似按字节比例提速：支持 Memory-bound 判断，但还要排除不同 Kernel 实现。
- 单卡正常、扩卡后大部分时间在 Collective：支持 Communication-bound 判断。
- 用 CUDA Graph 后短 Kernel 工作负载明显改善：支持 Launch-bound 判断。

瓶颈会随输入变化。例如大 Batch Prefill 可能更接近 Compute-bound，小 Batch Decode 的矩阵向量/窄矩阵运算可能更偏权重带宽受限。结论必须绑定模型、Batch、序列长度、精度、硬件和软件版本。

<a id="sys-3-5-little-law"></a>

### 3.5 Little 定律

稳定系统在长期平均意义下满足：

$$
L=\lambda W
$$

- $L$：系统内平均任务数，包括排队和服务中的任务。
- $\lambda$：稳定完成率或到达率，单位任务/秒。
- $W$：任务在系统内的平均停留时间，单位秒。

例如系统稳定处理 $20$ 请求/秒，平均端到端停留时间为 $0.5$ 秒：

$$
L=20\times0.5=10
$$

系统内平均约有 10 个请求。

Little 定律同样可用于 Token 或某个服务阶段，但三个量必须来自同一边界、同一任务定义。它是守恒关系，不直接说明“应该把并发设为多少”，也不保证系统在过载时稳定。

大模型服务中的意义：

- 在吞吐不变时，系统内请求数增加意味着平均停留时间增加。
- 达到容量上限后继续提高并发，完成率不能继续增长，主要结果是排队时间上升。
- 可用实测吞吐和延迟反查并发量是否在数量级上自洽。

对于开放到达系统，若长期有 $\lambda_{\text{arrival}}>\mu_{\text{service}}$，队列没有稳定均值，会持续增长；此时不能把一次短窗口测得的平均值当作稳态结论。

<a id="sys-3-6-tail-latency"></a>

### 3.6 平均值与 P95/P99 尾延迟

延迟的第 $p$ 分位数 $q_p$ 满足：

$$
P(T\leq q_p)\geq p
$$

P99 = 500 ms 表示至少约 99% 的样本延迟不超过 500 ms；它不是“最慢 1% 的平均值”。

平均值会掩盖少量严重慢请求。例如 99 个请求耗时 10 ms，1 个请求耗时 1000 ms：

$$
\bar T=\frac{99\times10+1000}{100}=19.9\ \text{ms}
$$

平均值看起来不到 20 ms，但仍有用户遭遇 1 秒延迟。

尾延迟常见来源：

- 排队和突发流量。
- 不同输入/输出长度造成的服务时间差异。
- Batch 中长请求拖慢短请求。
- Page Fault、文件系统抖动、内存回收或 CPU 调度。
- GPU Kernel、通信和请求调度竞争。
- 重试、超时、网络和代理缓冲。

报告分位数时必须同时记录：样本数、测试时长、并发/到达过程、请求长度分布、预热条件和分位数计算方式。只有 20 个样本时，P99 基本由极少数点决定，统计意义很弱。

<a id="sys-3-7-goodput-slo"></a>

### 3.7 利用率、SLO 与 Goodput

吞吐统计所有完成工作；Goodput 只统计满足业务有效性和服务目标的工作。请求级定义可写为：

$$
\text{Goodput}
=\frac{N_{\text{completed and SLO-qualified}}}{\Delta t}
$$

SLO 达标率：

$$
R_{\text{SLO}}
=\frac{N_{\text{SLO-qualified}}}{N_{\text{eligible}}}
$$

例如系统每秒完成 100 个请求，但只有 70 个满足 TTFT、ITL 和端到端延迟要求，则请求吞吐是 100 req/s，Goodput 只有 70 req/s。

“GPU 利用率 100%”可能对应三种完全不同的情况：

- 有效 Batch 正在高效计算，吞吐和 SLO 都好。
- 大量低优先级请求占满 GPU，关键请求超时。
- 低效 Kernel 长时间占用 GPU，但有效 Token 吞吐很低。

因此优化目标应写成带约束的问题，例如：

$$
\max \ \text{Goodput}
\quad\text{s.t.}\quad
P(TTFT\leq S_{TTFT})\geq 0.99,
\quad
P(ITL\leq S_{ITL})\geq 0.99
$$

而不是单独追求“GPU-Util 最大”。

---

<a id="sys-practice"></a>

## 4. 实践任务

<a id="sys-practice-1-gpu-observation"></a>

### 4.1 观察 GPU 利用率、显存与功耗

快速观察：

```bash
nvidia-smi
nvidia-smi dmon -s pucvmet -d 1
nvidia-smi pmon -s um -d 1
```

CSV 采样示例：

```bash
nvidia-smi \
  --query-gpu=timestamp,index,utilization.gpu,utilization.memory,memory.used,power.draw,clocks.sm,temperature.gpu \
  --format=csv \
  -l 1
```

如果环境部署了 DCGM，可观察更细的设备遥测；实际字段和命令以安装版本为准。实验记录至少包括：GPU 型号、驱动/CUDA 版本、功耗上限、时钟状态、显存、温度、采样周期和测试负载。

不要从 1 秒采样的 GPU-Util 推断毫秒级 Kernel 行为。短 Kernel 与空洞需要用 Profiler Timeline 观察。

<a id="sys-practice-2-cuda-event"></a>

### 4.2 比较 CUDA Event 与墙钟计时

使用下面的实验同时得到错误墙钟、同步墙钟和 CUDA Event 三种结果：

```python
import time
import torch

device = "cuda"
a = torch.randn(4096, 4096, device=device, dtype=torch.float16)
b = torch.randn(4096, 4096, device=device, dtype=torch.float16)

for _ in range(10):
    torch.mm(a, b)
torch.cuda.synchronize()

# 错误示范：大多只测到 CPU 发射时间
t0 = time.perf_counter()
torch.mm(a, b)
wrong_ms = (time.perf_counter() - t0) * 1e3
torch.cuda.synchronize()

# 同步墙钟：包含 CPU 发射与等待 GPU 完成
torch.cuda.synchronize()
t0 = time.perf_counter()
torch.mm(a, b)
torch.cuda.synchronize()
wall_ms = (time.perf_counter() - t0) * 1e3

# CUDA Event：设备侧经过时间
start = torch.cuda.Event(enable_timing=True)
end = torch.cuda.Event(enable_timing=True)
start.record()
torch.mm(a, b)
end.record()
end.synchronize()
event_ms = start.elapsed_time(end)

print({"wrong_ms": wrong_ms, "wall_ms": wall_ms, "event_ms": event_ms})
```

正式实验应循环多次，避免单次噪声，并报告 P50/P95 或均值与标准差。若 GPU 正被其他进程共享，还要记录干扰条件。

<a id="sys-practice-3-profiler"></a>

### 4.3 用 Profiler 区分 CPU、Kernel、Memcpy 与通信

PyTorch Profiler 示例：

```python
import torch
from torch.profiler import ProfilerActivity, profile, record_function

with profile(
    activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
    schedule=torch.profiler.schedule(wait=1, warmup=1, active=3, repeat=1),
    on_trace_ready=torch.profiler.tensorboard_trace_handler("./profiler_trace"),
    record_shapes=True,
    profile_memory=True,
    with_stack=True,
) as prof:
    for step, batch in enumerate(loader):
        with record_function("h2d"):
            batch = batch.to("cuda", non_blocking=True)
        with record_function("model_forward"):
            output = model(batch)
        prof.step()
```

Timeline 中依次检查：

1. CPU Thread 是否在发射 Kernel，还是被锁、I/O 或同步阻塞。
2. GPU Stream 上是否存在没有工作的空洞。
3. `Memcpy HtoD/DtoH` 是否与计算重叠，是否存在大量小复制。
4. Kernel 是少量长算子，还是大量微小算子。
5. 多卡任务中 `ncclAllReduce`、`ncclAllGather`、`ncclReduceScatter` 等通信区间是否位于关键路径。
6. CPU/GPU 时钟域和异步关系是否已由工具正确关联，不要用日志打印时间自行拼接 Timeline。

Nsight Systems 适合看系统级 CPU/GPU/通信时间线。具体命令随环境变化，一个常见入口是：

```bash
nsys profile \
  --trace=cuda,nvtx,osrt,cudnn,cublas \
  --sample=none \
  --output=report \
  python workload.py
```

Profiler 会引入额外开销，`record_shapes`、调用栈和内存追踪尤其明显。它适合定位结构，不应直接把开启重度 Profiling 后的端到端时间当作生产性能。

<a id="sys-practice-4-workload-diagnosis"></a>

### 4.4 判断矩阵乘、逐元素算子和小 Kernel 的瓶颈

#### 矩阵乘

实验变量：$M,N,K$、数据类型、是否启用 Tensor Core、Batch 和 Layout。

计算：

$$
P_{\text{GEMM}}=\frac{2MKN}{T}
$$

判断：大而规则的 GEMM 更可能接近 Compute-bound；很窄或很小的矩阵可能不能充分利用 Tensor Core，也可能受 Launch、访存和 Tile 效率限制。

#### 逐元素算子

实验示例：`y = gelu(x + bias)`。分别测分离算子和融合算子。

判断：每个元素只有少量 FLOPs，却需读取输入并写回中间结果，通常算术强度低。若融合后 Kernel 数和 HBM 流量下降、耗时明显改善，支持 Memory/Launch-bound 判断。

#### 小 Kernel

实验变量：固定总工作量，比较一次批量处理与许多次小调用。

判断：若 GPU Timeline 中每个 Kernel 很短、Kernel 之间有空洞，且融合或 CUDA Graph 明显提速，则更可能 Launch-bound。

建议记录表：

| Workload | Shape / dtype | Kernel 数 | GPU 时间 | FLOP/s | 有效 BW | 初步瓶颈 | 证据 |
|---|---|---:|---:|---:|---:|---|---|
| GEMM |  |  |  |  |  |  |  |
| Elementwise |  |  |  |  |  |  |  |
| Small kernels |  |  |  |  |  |  |  |

<a id="sys-practice-5-topology"></a>

### 4.5 绘制 CPU—GPU—网络拓扑

收集信息：

```bash
lscpu
numactl --hardware
lspci -tv
nvidia-smi topo -m
ip -br link
```

如果具备权限与工具，还可用 `hwloc-ls` / `lstopo` 查看 CPU、NUMA、PCIe 设备层次。网络设备到 NUMA Node 的对应关系可结合 `/sys/class/net/<iface>/device/numa_node` 等系统信息确认。

最终图至少标出：

```text
CPU Socket / NUMA Node
├── 本地内存容量
├── PCIe Root / Switch
│   ├── GPU 编号
│   └── NIC / RDMA 设备
└── CPU 核范围

GPU ↔ GPU：NVLink / NVSwitch / PCIe 路径
节点 ↔ 节点：NIC、链路速率、网络类型
```

拓扑图的价值在于解释路径。例如某 GPU 到某 NIC 是否需要跨 NUMA Node，两个 GPU 的 P2P 是否经过 NVLink，以及进程/线程/网卡亲和性应如何设置。

---

<a id="sys-acceptance"></a>

## 5. 验收标准

<a id="sys-acceptance-1-timeline"></a>

### 5.1 能读懂 Profiling Timeline

给定 Timeline，应按下面顺序回答：

1. 请求或 Step 的关键路径从哪里开始、在哪里结束？
2. GPU 空洞期间 CPU 在做什么：Tokenization、调度、锁等待、I/O，还是同步？
3. 哪些区间是 H2D/D2H/D2D，传输大小和有效带宽是否合理？
4. 哪些区间是计算 Kernel，它们是少量长 Kernel 还是大量小 Kernel？
5. 哪些区间是 NCCL/MPI 通信，是否与计算重叠，是否让其他 Stream 等待？
6. 优化目标是否真的位于关键路径？不在关键路径上的局部加速通常不会等比例降低端到端延迟。

典型模式：

```text
CPU：launch K1  launch K2        同步等待        launch K3
GPU：   K1 | K2 |        空洞        | Memcpy | K3
                     ↑
             检查 CPU 调度、锁、I/O 或隐式同步
```

不能仅凭“看到空白”断定 GPU 空闲：还应确认采集范围是否包含所有进程、设备、Stream，以及 Profiler 是否丢失事件。

<a id="sys-acceptance-2-roofline-reasoning"></a>

### 5.2 能用 Roofline 解释优化是否有效

标准回答模板：

1. 定义分析边界：哪个算子、什么 Shape/dtype、在哪个 GPU 上。
2. 估算 FLOPs 和目标存储层次的 Bytes moved。
3. 计算算术强度 $I$ 与转折点 $I^*$。
4. 判断当前更可能受计算屋顶还是带宽屋顶限制。
5. 说明优化改变了哪个量：FLOPs、Bytes、带宽利用率、计算利用率，还是 Launch/通信时间。
6. 用 Profiler 和实测结果验证，检查瓶颈是否已经迁移。

例：融合 `bias + activation`。

- 它几乎不减少必要数学 FLOPs。
- 它减少中间 Tensor 写回 HBM、再从 HBM 读出的流量，也减少一次 Kernel Launch。
- 因此对 Memory-bound 或 Launch-bound 的逐元素链更可能有效。
- 若总耗时主要由一个 Compute-bound GEMM 占据，融合只占极小比例的后处理，端到端收益会受 Amdahl 定律限制。

Amdahl 定律：若可优化部分占原总时间比例为 $f$，该部分加速 $s$ 倍，则整体加速比为：

$$
S_{\text{overall}}
=\frac{1}{(1-f)+\frac{f}{s}}
$$

例如某逐元素算子只占总时间的 10%，即使将它加速到无限快：

$$
S_{\max}=\frac{1}{1-0.1}=1.11
$$

因此，Roofline 用于判断“局部优化方向”，Timeline 和 Amdahl 定律用于判断“它对端到端是否重要”。

---

<a id="sys-summary"></a>

## 6. 本章速查

| 观察现象 | 先检查 | 不要直接下的结论 |
|---|---|---|
| GPU-Util 低 | CPU 调度、I/O、同步、Kernel 间空洞 | “GPU 算力不够” |
| GPU-Util 高但吞吐低 | Kernel 效率、带宽、无效工作、请求长度 | “GPU 已高效利用” |
| 显存够但 H2D 慢 | Pinned Memory、NUMA、传输粒度、链路 | “开启 `non_blocking` 就会重叠” |
| 第二次加载更快 | Page Cache、初始化与 Warm-up | “模型加载代码已优化” |
| 多卡扩展差 | 通信量、拓扑、负载均衡和同步 | “继续加 GPU 就会更快” |
| 平均延迟正常 | P95/P99、请求分布、排队和 SLO | “所有用户体验都正常” |
| 小 Kernel 很多 | Launch 间隙、融合和 CUDA Graph | “提高峰值 FLOPS 即可” |

完成本章后，应能把一次性能现象写成可验证链条：

```text
现象 → 指标定义 → Timeline 定位 → 性能模型假设
     → 单变量实验 → 结果验证 → 新瓶颈
```

[返回学习清单](学习清单.md#inference-list-system-foundations)
