HDFS 并行下载与 zstd 流式压缩恢复实验
1. 背景

现在 Local PS 从 HDFS 恢复数据，主要慢在“从 HDFS 把文件拉下来”这一步，不是本地磁盘慢，也不是程序写文件、读文件、校验文件慢。经过测试，本地盘写入、本地读取、md5 校验都挺快，速度明显比 HDFS 单个下载流快。

真实 HDFS 测试显示：
最大对象单流 fs -get 约 21.63 MB/s；
本地 direct write 约 1.7 GB/s；
本地 md5 约 535.81 MB/s；
多个 block/DataNode 出现 slow read。
所以优化方向应该围绕 HDFS 读取本身，而不是优先改本地落盘流程。

真实 HDFS restore 测试里，结果是：raw 356.268s, zstd 147.409s。zstd 明显更快，说明“减少 HDFS 传输字节”确实能带来收益。

第一步做并发下载，是为了解决“单个 HDFS 读取流太慢、还容易被慢 DataNode 拖住”的问题。原来 restore 按 manifest 一个文件一个文件串行拉取，只要某个文件遇到 slow read，整个 restore 就只能等它结束。改成多个文件同时下载后，不会减少总传输字节，但可以把多个 HDFS 读取流重叠起来，降低单个慢文件对总耗时的影响。

第二步做 zstd 压缩，是为了解决“从 HDFS 传输的数据太多”的问题。以hdfs://harunasg/home/byte_data_rec_lrm_sg_tensor_store/proj/checkpoint/dynamic_rank_torch_package_streaming_re_v2_from_6324045_r6476383_0/99/下真实 checkpoint 文件准备的测试集为例，原始大小是 51.981 GB，zstd 后是 40.303 GB，压缩后约为原来的 77.53%，也就是 HDFS传输字节减少 22.47%。同时前置实验显示 zstd 解压速度明显高于 HDFS 单流读取速度，因此 restore 阶段大概率不会卡在解压 CPU 上。



1.1 技术方案

第一步：
原来 restore 是按 manifest 顺序一个文件一个文件下载：
hadoop fs -get <remote> <local>
这样的问题是，只要某个文件遇到 HDFS slow read，整个 restore 就会被它卡住。
修改1把这一步改成并发下载：主线程先解析 manifest，生成所有下载任务，然后启动固定数量的 worker 同时下载多个文件。并发度由 新增参数 restore_download_concurrency 控制。

第二步：
修改2在修改1的并发下载基础上继续做压缩。它没有把整个 shard 打成一个大压缩包，而是对每个 .kv 文件单独做 zstd 压缩。
backup 流程是：
  本地 .kv
    -> zstd level 1 流式压缩
    -> hadoop fs -put -
    -> HDFS .zst 对象
    -> 写 v2 manifest
restore 流程是：
  读取 v2 manifest
    -> hadoop fs -cat .zst
    -> C++ 流式 zstd 解压
    -> 本地恢复原始 .kv
选择“逐文件压缩”是因为真实 checkpoint 只有几十个大文件，不是小文件太多的问题。如果把整个 shard 打成一个大包，会丢掉修改1已经做好的文件级并发下载能力；一旦失败，也要重传整个 shard。逐 .kv 压缩可以继续并发下载，每个文件独立恢复，失败重试粒度也只是一份 .kv 文件。


2. 环境准备
修改2:
测试环境为 SDP pod，使用真实 HDFS checkpoint：
HDFS root:  hdfs://harunasg/home/byte_data_rec_lrm_sg_tensor_store/proj/checkpoint/dynamic_rank_torch_package_streaming_re_v2_from_6324045_r6476383_0
shard: 99
Hadoop: /opt/tiger/yarn_deploy/hadoop/bin/hadoop
Benchmark: /opt/tiger/next_rec_lib/bin/hdfs_restore_benchmark
修改2 BVC 版本：1.0.0.42


修改4:
修改4 next_rec_lib commit：de9dc42d20b7fee3ca240188e5b83a682f2e423d
修改4 BVC 版本：1.0.0.67
SDP pod：dc53-p26-te0a-n056
RAW_ROOT：hdfs://harunasg/home/byte_data_rec_lrm_sg_tensor_store/proj/checkpoint/dynamic_rank_torch_package_streaming_re_v2_from_6324045_r6476383_0/.modify4_abc_probe_modify4_abc_20260828_032024/raw
ZSTD_ROOT：hdfs://harunasg/home/byte_data_rec_lrm_sg_tensor_store/proj/checkpoint/dynamic_rank_torch_package_streaming_re_v2_from_6324045_r6476383_0/.modify4_abc_probe_modify4_abc_20260828_032024/zstd
样本文件数/总 raw bytes：16 / 17819180734



3. 测试数据
3.1 2026-08-03
 完成 HDFS restore 前置诊断，确认 Hadoop CLI/HDFS 单次操作存在秒级固定开销，小文件 fs -get 也需要约 5s。多文件下载对照显示并发有明显收益：
8 个文件，总大小约 402M
  串行 fs -get: 75.626s
  并发 4 fs -get: 18.382s，约 4.1x
  并发 8 fs -get: 12.384s，约 6.1x
同时观察到 DFSClient slow read，说明真实瓶颈在 HDFS 读取链路和 DataNode/block 波动。

3.2 2026-08-04
完成修改1方案和代码落地：新增 restore 下载并发配置、Local PS gflag、worker 并发下载、staging + rename 提交流程、失败清理和中断恢复逻辑。并发默认值选择 4，原因是并发 4 收益明确，并发 8 虽然单次更快但波动和资源压力更高，先作为可配置项保留。

3.3 2026-08-05
开始修改2：设计 zstd checkpoint 格式和 v2 manifest。新增 checkpoint_compression、zstd_compression_level，backup 支持把本地 .kv 逐文件流式压缩后上传到 HDFS，restore 支持按 manifest 判断 raw/zstd，并对 .zst 对象边下载边解压。本地最终恢复出的仍是原始 .kv，TensorStore 和 reload 逻辑不需要改格式。

3.4 2026-08-06
补齐 v1/v2 manifest 兼容、回滚策略、benchmark 工具和测试入口。hdfs_restore_benchmark 可以绕过服务启动链路，直接测试HdfsSynchro 的真实 backup/restore。前置 zstd 样本显示压缩、解压速度明显高于 HDFS 单流读取速度，具备继续验证价值。

3.5 2026-08-07
完成小样本端到端验证。4 个文件恢复后本地数据约 1.94GB，对比 raw 串行和 zstd+并发4：
  A raw 串行 median: 56.447s
  C zstd+并发4 median: 18.815s
  elapsed reduction: 66.67%
  speedup: 3.000x
该结果证明 zstd restore 链路正确可用，并且组合方案在小样本上有明确收益。

3.6 2026-08-10——08-12
完成 Top4 高压缩收益样本的 A/B/C 拆分实验。样本为 4 个真实 HDFS .kv 对象：
  raw_bytes: 2866964002
  zstd_bytes: 1176425983
  selected_ratio: 0.4103
  transfer_reduction: 58.97%
  A raw 串行 median: 166.319s
  B raw+并发4 median: 64.997s
  C zstd+并发4 median: 34.577s
按中位数计算：
  B vs A: 耗时下降 60.92%，speedup 2.559x
  C vs B: 耗时下降 46.80%，speedup 1.880x
  C vs A: 耗时下降 79.21%，speedup 4.810x
这组数据说明，并发下载本身贡献很大；在同样并发4下，zstd 通过减少 HDFS 传输字节继续带来额外收益；两者组合后收益最明显。

补充 zstd 下 C2/C4 并发敏感性测试：
[图片]
可以看到，zstd restore 从并发 2 提到并发 4这个收益没有 raw 从串行提到并发 4 那么大。原因也比较直观：zstd 已经先把 HDFS 需要传的数据大幅压小了，传输量只剩原来的大约41%。这时候继续提高下载并发，能优化的 HDFS 传输时间已经少了一部分，剩下的耗时里，Hadoop 命令启动和调度、zstd 解压、本地写入，以及 HDFS slow read 本身的波动占比都会变高。

确认当前 hdfs-parallel 在并发4 下每个数据文件仍 fork/exec 一次hadoop fs -cat/-get，36 个文件会启动 36 次 JVM/DFSClient。决定先用独立 probe 验证 native HDFS 客户端复用收益，再决定是否改正式 restore 代码，避免直接引入构建依赖、鉴权和线程安全风险。



3.7 2026-08-13
探究修改3的可能性。
修改1解决的是“一个文件一个文件串行下载”的问题，把 restore 改成多个文件并发下载。修改2解决的是“HDFS 实际传输字节太多”的问题，把每个 .kv 文件单独做 zstd 压缩，restore 时边下载边解压。
修改3 尝试解决“每下载一个文件，仍然要重新启动一次 Hadoop CLI 进程” 的问题。以达到多个文件复用同一个 HDFS 客户端，不再反复启动 Hadoop CLI的目标。
代码实现中。

3.8 2026-08-17
设计 hdfs_native_client_probe 独立实验工具，定义三种 client-mode：cli（每文件启动 HadoopCLI，A 组基线）、reconnect（每文件重新 hdfsBuilderConnect，B 组）、shared（整轮一个 hdfsFS、 4 worker 共享，C 组）。probe 通过 dlopen() 加载 libhdfs_client.so，不静态链接，避免 SDP 容器依赖问题。确定输出字段：connect_count、open_count、cli_process_count、每文件 open/首字节/读取耗时、process_elapsed_ms、max_rss_kb。

3.9 2026-08-18
实现 probe 主体：参数解析、4 worker 线程池、三种客户端模式、SHA-256 checksum 校验、HDFS 短读/EINTR/EOF 处理、hdfsGetLastError() 统一报错。正确性和性能分开测——正确性轮开 checksum，性能轮关闭避免 CPU 干扰。新增 --checksum-output 保证 A/B/C 三组读到的字节完全一致。

3.10 2026-08-19
问题排查：LD_LIBRARY_PATH 污染问题。把NATIVE_LIBRARY设为/opt/tiger/native_libhdfs/lib/libhdfs_client.so后，因为next_rec_lib/lib 自带 libc.so.6，全局 export 会导致 date、ls 等系统命令报 GLIBC_2.33/2.34 不存在；改为在$DEPLOY_ROOT 下用相对 ./lib 启动二进制。确认 SDP 里 data/inf/hdfs_client 实际安装目录是 /opt/tiger/hdfs_client，不是旧文档里的 /opt/tiger/native_libhdfs。

在 SDP pod 执行 raw probe 前置实验。

3.11 2026-08-20
 HDFS slow read 仍会造成单轮波动。开始设计正式 restore 接入方案：新增 NativeHdfsClient RAII、restore_client=cli|native 开关，只替换数据文件读取，manifest/backup/管理操作仍走 CLI。

3.12 2026-08-21
在 hdfs-parallel 下实现 native restore 数据面。raw 路径：hdfsRead → staging 文件 → 校验 →rename；zstd 路径：hdfsRead 压缩流 → ZSTD_DStream 边下边解压 → staging → rename。每轮restore 建立一个共享 hdfsFS，4 个 worker 复用，每个文件独立 hdfsFile。native 读取中途失败直接报错退出，不静默切回 CLI。

3.13 2026-08-24
 完成 3 轮交替性能测试（顺序 A→B→C、C→B→A、B→A→C），关闭 checksum。三组正确性验证通过（checksum 一致，C connect_count=1/open_count=16），但性能结果不支持继续投入：C（共享 native客户端）相比 A（每文件 CLI）中位耗时下降仅约 3%-5%，且三轮中只有一轮 C 明显更快，另外两轮差异落在 HDFS slow read 波动范围内；B（每文件重连）与 A 接近，C 与 B 差异更小。主要耗时仍在 HDFS 实际传输和 DataNode slow read，JVM/CLI 启动开销在约 10 GiB、16 文件样本上占比远低于预期。
结论：native 客户端复用方向收益不足，停止修改3正式实现。
推测原因：
1. 小文件占比少，测试对象为几百 MB 到 2 GB 的大文件，启动开销、复用收益 会比 多个小文件的测试情况效果差。native 复用连接能省掉的启动次数和时间都很有限。
2. 16个文件并发4，每worker只处理约4个文件，CLI启动复用次数有限。
3. native客户端本身也有HDFS连接建立、block location查询、DataNode切换等开销，这些和CLI共享。
4. CLI模式下Hadoop的DFSClient有自己的重试和短路读取优化，native libhdfs_client不一定更快。

3.14 2026-08-25
增加超时、单文件重试和慢任务治理。当前下载使用阻塞 read() 和 waitpid()，没有首字节超时、空闲超时和总超时。修改后，每个文件下载都有超时保护和有限重试，卡住或失败会清理临时文件后再试，实在失败才停止整轮恢复。下载过程不会留下半截文件，也会连同卡住的 Hadoop 子进程一起回收。raw 和zstd 文件都能正常恢复，日志和 benchmark 也能看到重试、超时和耗时情况。目的是避免一个慢 DataNode 拖住整轮 restore。


3.15 2026-08-26
增加大文件优先调度。 之前的任务完全按 manifest 顺序分配，如果最后才启动一个最大文件，其他 worker 可能已经空闲，只剩这个文件拖尾。在 manifest v3 中增加 compressed_size，backup 时直接统计写入管道的压缩字节数；restore 按预计传输字节从大到小调度。

3.16 2026-08-27
增加调度新功能后在SDP中测试时发现问题：
- 16 个 .kv 文件已成功下载并完成 checksum，共 17,819,180,734 字节。
- 文件放在 /tmp 后，稍后被环境异步清理或配额回收；执行 backup 时本地目录已为空。
- benchmark 没有拒绝空源目录，反而返回 status=0，并在 HDFS 提交了只有 header、没有数据条目的空 manifest：
local_files=0
local_bytes=0
RAW_ENTRIES=0
- 这不是 HDFS 上传失败，也不是修改4 backup 主流程主动删除文件；问题是“临时盘文件消失 + benchmark 缺少空输入保护”组合导致的静默成功。
处理结果：
- 测试工作目录改到 /opt/tiger/data，不再使用 /tmp 存放大样本。
- benchmark 增加保护：空目录拒绝 backup；扫描期间文件数变化也直接失败，避免再提交空 checkpoint。
- 当前空的 $RAW_ROOT 应废弃，换新的 PROBE_ID 重测。


3.17 2026-08-28
在spd pod里修bug跑实验：
其中一轮的A/B/C实验数据如下：
[图片]
[图片]


[图片]
[图片]



[图片]
[图片]

把修改部分迁移到hdfs-parallel目录，hdfs目录保持修改前，验证代码正确性：
[图片]


4. 实验结果
本次测试的是 restore，也就是从 HDFS 下载 checkpoint 并恢复到本地的时间。
方案
做法
用途
A：未压缩、单线程下载（未修改）
不压缩，一次下载1个文件，按 manifest 原顺序下载，不开超时和重试
作为基线
B：zstd + 4并发（修改2）
zstd 压缩，一次并行下载4个文件，仍按 manifest 原顺序下载，不开超时和重试
观察“压缩 + 并行下载”带来的收益
C：zstd + 4并发 + 超时重试 + 大文件优先调度（修改4）
和 B 使用完全相同的 zstd 数据、并发数也是4；增加首字节/无进度/总耗时超时、失败重试，并优先下载大文件
观察“优先下载大文件，超时重试保护”带来的收益
为了测试修改4带来的效果，本轮从生产 checkpoint 的36个文件中选择了16个文件，总原始数据量约17.8 GB。
文件大小从约289 MB到2.0 GB，最大文件约为最小文件的6.9倍，适合观察“大文件最后才开始下载是否会拖慢整轮恢复”的问题。

五轮A/B/C：
[图片]
[图片]

测试结果
主指标看中位耗时，更能代表一轮正常 restore 的体感时间：
方案
代表能力
中位耗时
相比上一档
相比 A
A 原始方式
raw 文件、单线程下载
10分33.310秒
基线
基线
B 修改2方式
zstd 压缩、4并发下载
3分6.648秒
少7分26.662秒，下降70.5%，快3.39倍
下降70.5%，快3.39倍
C 修改4方式
B 的基础上增加超时重试和大文件优先
2分30.846秒
比 B 再少35.802秒，下降19.2%，快1.24倍
下降76.2%，快4.20倍
辅助指标看平均值和最慢一轮，用来判断波动和尾部表现：
方案
5轮平均耗时
最慢一轮
说明
A 原始方式
10分49.727秒
13分7.201秒
单线程 raw 下载，最容易被慢 HDFS 读拖住
B 修改2方式
2分53.408秒
3分27.055秒
压缩和并发后整体明显收敛
C 修改4方式
2分34.875秒
2分44.335秒
大文件优先后，本轮最慢耗时继续下降




5. 当前结论
本阶段围绕 Local PS HDFS restore 做了四轮优化和验证。

修改1主要解决串行下载问题，通过受控并发下载提升文件级并行度；
修改2在并发下载基础上引入逐文件 zstd 流式压缩，进一步降低 HDFS
实际传输字节。在 Top4 真实 HDFS 样本上，raw 串行到 raw 并发4 的中位耗时提升为 2.559x，raw 并发4 到 zstd 并发4 额外提升1.880x，两期组合提升 4.810x，说明“并发 + 压缩”是 restore 提速的主方向。
修改3尝试继续优化 Hadoop CLI 每个文件都要启动 JVM/DFSClient 的固定开销，验证 native HDFS 客户端复用方案。但从实验结论看，该路线没有达到继续接入 restore 主链路的收益和稳定性门槛，因此本阶段没有继续推进到正式链路，作为后续低优先级方向保留。
修改4回到修改2链路上继续增强，重点补齐单文件首字节超时、无进度超时、总耗时超时、失败重试、独立 attempt staging，以及大文件优先调度。

在 SDP 真实 HDFS restore 测试中，A 为未压缩单线程原始恢复，B 为修改2的 zstd + 4并发恢复，C 为修改4在 B 基础上增加超时重试和大文件优先调度。16个文件、约17.8GB样本下，A 中位耗时 10分33秒，B 降至 3分7秒，C 进一步降至 2分31秒；C 相比 B 中位耗时下降 19.2%，相比 A 下降 76.2%。这说明修改4在正常链路下没有性能回退，并进一步改善了多文件恢复的尾部等待问题。






移植 CPU 版本的 adaptive qtz8 解压逻辑到 next_rec_lib


2026-08-31

今日完成 Adaptive QTZ8 CPU 解压逻辑在 next_rec_lib 的第一阶段移植。
 在next_rec_lib 新增了独立的 compression 模块，提供 Adaptive QTZ8 Fetch record 的 CPU 标量解压/反量化能力。实现支持解析 PS Fetch 返回的压缩格式：
[FP16 bias][FP16 min][FP16 max][uint8 codes x (vec_dim - 1)]
按 Erdos Adaptive QTZ8 公式完成反量化：
step = (max - min) / 252
code == 0  -> 0
code == 1  -> -0.5 * step
code == 2  -> +0.5 * step
code >= 3  -> min + step * (code - 3)
并补充输入长度、输出容量、min/max 非有限值等安全检查，保证异常时不修改输出 buffer。

本次仅做移植和单测，未接入 next_rec_serving、Fetch/cache/store/GPU 业务链路。

代码位置：
https://code.byted.org/data-arch/next_rec_lib/tree/feat/adaptive-qtz8-decompress?ref_type=heads


理解错误：移植 CPU 版本的 adaptive qtz8 解压逻辑到 next_rec_lib——没有判断清楚指的是普通标量实现还是 AVX2/FMA SIMD 实现。

修改：
将 Erdos Parameter Server 的 Adaptive QTZ8 CPU 反量化逻辑移植到 next_rec_lib。
移植了 Adaptive QTZ8 的 CPU 解压功能：批量数据一次并行处理 8 个，最后不足 8 个的数据逐个处理。

https://code.byted.org/data-arch/next_rec_lib/tree/feat/adaptive-qtz8-decompress?ref_type=heads



分析压测时产生的极少量 ssd failed keys 原因


2026-09-01

当前 Hybrid V5 将四类失败合并计入ssd_failed_keys指标，分别是：
1. 查到的是 SSD 地址，地址本身看起来没问题，于是系统真的发起了 SSD read；但 read 回来后发现失败。
  - SSD read 完成后失败
  - （I/O prepare/submit 失败、内核返回负值、短读、读出的 record size 不对、读出的 record FID 不是当前请求的 FID，或者 completion callback 返回失败。）
  - 触发路径：drain_ssd_reads() 等待 read.request，非超时且 read_status != kOk
2. 查到的是 SSD 地址，但这个 SSD 地址里带的 value-size index 和当前请求不一致。
  - SSD read 前失败
  - 触发路径：address.is_file() 分支中，address_has_value_size("get_ssd", ...) 返回 false
3. 查到的是 resident 内存地址，但这个 resident 地址里带的 value-size index 和当前请求不一致。
  - 调用 resident.acquire() 前失败
  - 触发路径：resident 分支中，address_has_value_size("get_resident", ...) 返回 false
4. resident record 校验失败
  - 在把 value 拷贝到输出前，先检查 resident record header 时发现不对
  - address 指向的 block 已经是 free，或者 block 还在但这个位置的 record header 里保存的 FID 不是当前请求 FID。
  - 触发路径：resident 分支中，resident.acquire() 后发现 kFree 或 load_resident_fid(record) != fid


修改next_rec_lib/store/embedding/storage/hybrid_v5/hybrid_shard.cc:
 给 4 个 ssd_failed_keys += 1 后增加日志。
SSD/resident 记录不匹配时输出 query_fid、stored_fid。















2026-09-02

发布增加详细日志的next_rec_lib(1.0.0.72) 和 next_rec_serving(1.0.0.1278)
更新失败，todo

调研double hash：
1. Double hash 整体结构：两层哈希表
  - 第一层是快速索引。第一层是tables_[32] 组成的大表。它根据完整的 64 位 fid_hash 找位置，只保存：5 位 fingerprint + 二级 block 编号 + probe 次数。（第一层的 5 位 fingerprint 是 31 位 fingerprint 的一部分，用于快速过滤，不是额外的 5 位。）
  - 第二层是真正保存结果的位置。每个条目保存：31 位 fingerprint + UnifiedAddress。UnifiedAddress 指向 resident memory 或 SSD 上的数据。
2. Fingerprint 定义：
  - Fingerprint 可以理解成 FID 的“短身份证号”。
  - query_fid（64位）——> [MurmurHash64A] ——> fid_hash ——> fingerprint = ((fid_hash 高32位) XOR (fid_hash 低32位)) 的低31位 。
  - 作用：在不保存完整 64位 FID 的情况下，用一个31位短标识快速判断“这个表项是不是我要找的 key”。 即，用来省内存、加速 hash 查找。
3. 查询流程：
  query fid
    → 算 fid_hash
    → 算 fingerprint
    → 去 DoubleHash 找候选 entry
    → 比较 entry 里的 fingerprint
4. Hybrid V5所做的增强：
DoubleHash 哈希表本身不保存原始 FID。它保存的是“FID 的短指纹 + 数据地址”。但 Hybrid V5 会在 resident
    record 和 SSD record 中额外保存完整 FID，取数据时再做一次校验。
struct ResidentRecordHeader {
    uint64_t fid;
    UnifiedAddress backing_ssd_address;
    uint32_t modify_time;
};
if (acquired_state == ResidentBlockState::kFree || stored_fid != fid) {
      stats->ssd_failed_keys += 1;
}

struct SsdRecordHeader {
    uint64_t fid;
    uint32_t modify_time;
};
if (header.fid != request->expected_fid_) {
    return Status::kIOError;
}
kIOError --> stats->ssd_failed_keys += 1;
5. 为什么 double hash 会出现 hash 冲突？
  - 64 位信息压缩成了 31 位。64 位有 2^64 种可能，而 31 位只有 2^31 种可能。按照抽屉原理，一定会出现“FID A != FID B，fingerprint(A) == fingerprint(B)“的情况。
  - fingerprint 冲突：不同 FID 得到了相同的 31 位 fingerprint。这是 DoubleHash 为了节省内存主动接受的小概率风险。
6. 有冲突为什么还用 DoubleHash？
  - 因为 DoubleHash 的目标是省内存和提速：它在热哈希表里不存完整 FID，只存短 fingerprint 和地址，单条索引更小，cache 命中更好，适合海量 key。
  - 冲突是这个设计主动接受的低概率代价；Hybrid V5 再靠 resident/SSD record 里的完整 FID 做兜底校验，冲突时不返回错数据，而是识别成 record_fid_mismatch 并计入 ssd_failed_keys。
  


































