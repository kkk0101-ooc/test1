# Adaptive QTZ8 AVX2 CPU 反量化移植说明

## 1. 本次完成的事情

本次把 Erdos Parameter Server 中的 Adaptive QTZ8 CPU 反量化函数移植到
next_rec_lib/compression：

- 标量函数 CalFP16。
- x86 AVX2/FMA 函数 SIMDCalFP16。
- 直接验证这两个函数的单元测试。
- 编译 AVX2/FMA 实现所需的 BUILD 参数。

正确的移植源是：

- erdos/parameter_server/core/parameter/adaptive_qtz_vec_parameter.cpp:101
  的 CalFP16。
- erdos/parameter_server/core/parameter/adaptive_qtz_vec_parameter.cpp:112
  的 SIMDCalFP16。
- 函数声明参照
  erdos/parameter_server/core/parameter/adaptive_qtz_vec_parameter.h:19。
- AVX2/FMA 和浮点行为编译参数参照
  erdos/parameter_server/BUILD.share:451-463 附近的架构分支、-mavx2、-mfma
  和 -ffp-contract=off。
- 测试方法参照
  erdos/parameter_server/tests/unit_test/parameter_test.cpp:235 的
  AdaptiveQtzToFloat。

本次不是迁移 next_rec_serving::AdaptiveQtz8CastTo。之前按 serving 完整
Fetch record 做的标量 wrapper 已从当前代码中移除，包括 FP16 字节解析、bias
解析、float/Eigen::half 两个接口、状态码和 buffer 长度检查。

本次也没有修改 Fetch、cache、store、GPU pooling 或 next_rec_serving 调用链。

## 2. 名词说明

### 2.1 为什么叫 Adaptive QTZ8

QTZ8 表示把浮点数压缩为 8 bit 量化码，每个 code 是一个 uint8_t，取值范围
是 0 到 255。

Adaptive 表示每个向量根据自己的 min 和 max 计算量化步长：

~~~text
step = (max - min) / 252
~~~

不同向量可以使用不同的数值范围和步长，而不是全局固定一个范围，所以叫
Adaptive QTZ8。

### 2.2 反量化和解压是什么

在这里，“QTZ8 解压”和“QTZ8 反量化”说的是同一件核心工作：把一个字节的
量化 code 还原成 float。严格地说，反量化是算法名称，解压是从存储和传输
角度描述这个过程。

当前实现位置：

- 标量反量化：next_rec_lib/compression/qtz8_decompress.cc:10。
- AVX2/FMA 批量反量化：next_rec_lib/compression/qtz8_decompress.cc:23。

### 2.3 Fetch 是什么

Fetch 表示客户端从 PS（Parameter Server）读取某个 fid 对应的参数或
embedding。它通常和写入方向的 Push 或 Update 相对：

- Fetch：从 PS 拉取参数，PS 内部通常执行 Get。
- Push/Update：向 PS 写入梯度或新参数，PS 内部通常执行 Update。

本次移植的是 Fetch 解码链路底层可以使用的反量化内核，但本次没有把它接到
Fetch 调用链中。

## 3. 数据格式与当前接口的边界

线上单条完整 Adaptive QTZ8 Fetch record 可以表示为：

~~~text
[little-endian FP16 bias]
[little-endian FP16 min]
[little-endian FP16 max]
[uint8 code x (vec_dim - 1)]
~~~

### 3.1 little-endian 是什么

little-endian 是小端字节序。FP16 占 2 个字节，小端表示低位字节放在前面，
高位字节放在后面。例如 FP16 的 1.0 位模式是 0x3c00，在线上字节流中按
00 3c 存放。

### 3.2 uint8 code x (vec_dim - 1) 是什么

它表示后面连续存放 vec_dim - 1 个 8-bit 无符号量化码。每个 code 占 1 字节，
对应一个需要还原的非 bias embedding 元素。

完整 embedding 的第 0 维是 bias，意思是输出向量的第一个元素单独保存为
FP16 bias，不参加 QTZ8 编码；其余 vec_dim - 1 个元素才由 uint8 code
反量化得到。

### 3.3 3 x sizeof(FP16) 是什么

完整 record 前面有 bias、min、max 三个 FP16 字段。一个 FP16 占 2 字节，
所以：

~~~text
3 x sizeof(FP16) = 3 x 2 = 6 bytes
~~~

完整 record 大小因此是：

~~~text
3 x sizeof(FP16) + (vec_dim - 1) x sizeof(uint8)
= 6 + vec_dim - 1
= vec_dim + 5 bytes
~~~

### 3.4 当前函数处理哪一段

当前 SIMDCalFP16 不直接接收上述完整 record，也不解析 bias、FP16 min 或
FP16 max。它接收已经准备好的：

- min：已经转成 float 的最小值。
- step：调用方已经用 (max - min) / 252 算好的步长。
- len：code 数量。
- qtz_ptr：指向 uint8 code 数组。
- output：用于接收 float 结果的数组。

这个边界与 Erdos Parameter Server 的原始 SIMDCalFP16 一致。Erdos 的
AdaptiveQtzVecParameter::Get 在外层读取 min/max 并计算 step，然后才调用该
函数。本次只移植这一反量化内核，不移植外层 Fetch record parser。

## 4. 主要修改和代码详解

### 4.1 过去的代码逻辑

Erdos 原来把这两个函数放在 Parameter Server 参数实现文件中：

~~~text
AdaptiveQtzVecParameter::Get
  -> 从 FP16 元数据读取 min/max
  -> step = (max - min) / 252
  -> 找到 uint8 code 数组
  -> SIMDCalFP16
       -> 每轮用 AVX2/FMA 解 8 个 code
       -> 不足 8 个的尾部调用 CalFP16
~~~

该实现只能通过 Erdos Parameter Server 目标使用，next_rec_lib 原先没有独立的
同名 AVX2/FMA 反量化库。

迁移过程中曾有一版按照 next_rec_serving 的 AdaptiveQtz8CastTo 写成完整
Fetch record 的标量解码器。它虽然能解码，但不是本任务要求的 Parameter
Server AVX2 实现，因此当前版本已删除那套 API 和逻辑，改为直接移植 Erdos 的
CalFP16 与 SIMDCalFP16。

### 4.2 公开两个 Erdos 同语义接口

位置：next_rec_lib/compression/qtz8_decompress.h:9

参照：erdos/parameter_server/core/parameter/adaptive_qtz_vec_parameter.h:19

~~~cpp
float CalFP16(float min, float step, uint8_t qtz_val);

void SIMDCalFP16(float min,
                 float step,
                 size_t len,
                 const uint8_t* qtz_ptr,
                 float* output);
~~~

CalFP16 一次解一个 code；SIMDCalFP16 接收一段 code 数组并输出同样数量的
float。两者的参数和行为都与 Erdos 原函数对齐。

### 4.3 标量公式 CalFP16

位置：next_rec_lib/compression/qtz8_decompress.cc:10

参照：erdos/parameter_server/core/parameter/adaptive_qtz_vec_parameter.cpp:101

~~~cpp
float CalFP16(float min, float step, uint8_t qtz_val) {
    if (qtz_val == 0U) {
        return 0.0F;
    }
    if (qtz_val == 1U) {
        return -0.5F * step;
    }
    if (qtz_val == 2U) {
        return 0.5F * step;
    }
    return min + step * static_cast<float>(qtz_val - 3U);
}
~~~

它按 Adaptive QTZ8 规则处理四种情况：

- code 0 还原为精确的 0。
- code 1 还原为负半个步长。
- code 2 还原为正半个步长。
- code 3 到 255 按 min + step * (code - 3) 还原。

它既是独立的标量解码接口，也是 SIMD 函数处理末尾剩余元素时使用的基准逻辑。

### 4.4 准备 AVX2 向量常量

位置：next_rec_lib/compression/qtz8_decompress.cc:23

参照：erdos/parameter_server/core/parameter/adaptive_qtz_vec_parameter.cpp:112

~~~cpp
void SIMDCalFP16(float min,
                 float step,
                 size_t len,
                 const uint8_t* qtz_ptr,
                 float* output) {
    uint64_t i = 0;
#if defined(__x86_64__) || defined(_M_X64)
    const __m256 min_vec = _mm256_set1_ps(min);
    const __m256 step_vec = _mm256_set1_ps(step);
    const __m256 half_step =
        _mm256_mul_ps(step_vec, _mm256_set1_ps(0.5F));
    const __m256 negative_half_step =
        _mm256_mul_ps(half_step, _mm256_set1_ps(-1.0F));
~~~

说人话：AVX2 的一个 __m256 可以同时装 8 个 float。这段代码先把同一个 min、
step、半步长和负半步长分别复制成 8 份，后面的 8 个 code 就可以一起算，不用
每个元素都重复准备这些常量。

与 Erdos 一样，intrinsic 主循环只在 x86_64 条件下编译。

### 4.5 每次读取并判断 8 个 code

位置：next_rec_lib/compression/qtz8_decompress.cc:37

参照：erdos/parameter_server/core/parameter/adaptive_qtz_vec_parameter.cpp:122

~~~cpp
for (; i + 8 <= len; i += 8) {
    const __m256i qtz_int32_value =
        _mm256_cvtepu8_epi32(_mm_loadu_si64(qtz_ptr + i));
    __m256 result = _mm256_setzero_ps();
    const __m256i qtz_int32_minus_3_value =
        _mm256_sub_epi32(qtz_int32_value, _mm256_set1_epi32(3));

    const __m256 mask1 = _mm256_castsi256_ps(
        _mm256_cmpeq_epi32(qtz_int32_value, _mm256_set1_epi32(1)));
    const __m256 mask2 = _mm256_castsi256_ps(
        _mm256_cmpeq_epi32(qtz_int32_value, _mm256_set1_epi32(2)));
    const __m256 mask3 = _mm256_castsi256_ps(
        _mm256_cmpgt_epi32(qtz_int32_value, _mm256_set1_epi32(2)));
~~~

这段代码每轮从 qtz_ptr 读取 8 个字节，并把 8 个 uint8 扩展成 8 个 32-bit
整数。随后同时生成三组判断结果：哪些 code 等于 1，哪些等于 2，哪些大于 2。

result 初始全是 0，因此 code 0 不需要单独写值；没有被其他 mask 选中的位置
自然保留为 0。

_mm_loadu_si64 是非对齐读取，所以输入地址不要求 8 字节或 32 字节对齐。

### 4.6 同时算出并写回 8 个 float

位置：next_rec_lib/compression/qtz8_decompress.cc:51

参照：erdos/parameter_server/core/parameter/adaptive_qtz_vec_parameter.cpp:135

~~~cpp
result = _mm256_blendv_ps(result, negative_half_step, mask1);
result = _mm256_blendv_ps(result, half_step, mask2);

const __m256 qtz_float_minus_3_value =
    _mm256_cvtepi32_ps(qtz_int32_minus_3_value);
const __m256 quantized_values =
    _mm256_fmadd_ps(qtz_float_minus_3_value, step_vec, min_vec);
result = _mm256_blendv_ps(result, quantized_values, mask3);
_mm256_storeu_ps(output + i, result);
~~~

说人话：

- code 1 的位置选负半步长。
- code 2 的位置选正半步长。
- code 大于等于 3 的位置用 FMA 一次完成 (code - 3) * step + min。
- code 0 的位置继续保留 0。
- 最后把 8 个 float 一次写到 output。

_mm256_fmadd_ps 是 FMA 指令，把乘法和加法合在一起完成；
_mm256_storeu_ps 是非对齐写入，所以输出地址也不要求 32 字节对齐。

### 4.7 不足 8 个元素的尾部走标量

位置：next_rec_lib/compression/qtz8_decompress.cc:63

参照：erdos/parameter_server/core/parameter/adaptive_qtz_vec_parameter.cpp:148

~~~cpp
for (; i < len; ++i) {
    output[i] = CalFP16(min, step, qtz_ptr[i]);
}
~~~

AVX2 每轮只能完整处理 8 个 code。比如 len = 19 时，前 16 个由两轮 AVX2
处理，最后 3 个调用 CalFP16。如果 len 小于 8，整个输入都走标量循环。这样
既不会越界，也保证 SIMD 与标量公式相同。

### 4.8 BUILD 开启 AVX2/FMA

位置：next_rec_lib/compression/BUILD:1

参照：erdos/parameter_server/BUILD.share:451-463

~~~python
import os

qtz8_decompress_arch_flags = (
    []
    if os.environ.get("ARM_BUILD", "false") == "true"
    else ["-mavx2", "-mfma"]
)

cc_library(
    name="qtz8_decompress",
    srcs=[
        "qtz8_decompress.cc",
    ],
    incs=["."],
    export_incs=["."],
    optimize=[
        "-std=c++14",
        "-O2",
        "-g",
        "-ffp-contract=off",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-Wno-unused-parameter",
    ] + qtz8_decompress_arch_flags,
)
~~~

-mavx2 允许编译 AVX2 intrinsic，-mfma 允许编译 FMA intrinsic。它们只在
非 ARM 构建中加入 qtz8_decompress 库目标，没有给整个仓库统一开启。ARM_BUILD
为 true 时不传 x86 专用参数，源码会跳过 AVX2 主循环并使用标量循环。

-ffp-contract=off 对齐 Erdos 的 clang20 构建行为，避免编译器把 CalFP16 中普通的
乘法加法自动融合成标量 FMA，造成极少数输入产生 1 ULP 差异。它不会删除代码里
显式调用的 _mm256_fmadd_ps，因此 AVX2 主循环仍使用 FMA。

这与 Erdos 的构建假设一致：x86 产物要求运行机器支持 AVX2 和 FMA。本次没有
新增运行时 CPU feature dispatch，也没有新增非 AVX2 的 x86 fallback。

### 4.9 新增代码不保留注释

按要求，以下本次新增的代码文件不包含 // 或块注释：

- compression/qtz8_decompress.h
- compression/qtz8_decompress.cc
- compression/qtz8_decompress_test.cc

BUILD 中出现的双斜线只是 Blade 依赖标签语法，不是代码注释。

## 5. 单元测试

测试文件：next_rec_lib/compression/qtz8_decompress_test.cc

测试判断原则参照 Erdos 的 AdaptiveQtzToFloat：同一组 code 分别经过
SIMDCalFP16 和 CalFP16，逐元素比较结果。

### 5.1 对照 helper

位置：next_rec_lib/compression/qtz8_decompress_test.cc:13

参照：erdos/parameter_server/tests/unit_test/parameter_test.cpp:235

~~~cpp
void ExpectSIMDMatchesScalar(const std::vector<uint8_t>& codes,
                             float min,
                             float step) {
    std::vector<float> output(codes.size(), 123.0F);
    SIMDCalFP16(min, step, codes.size(), codes.data(), output.data());

    for (size_t i = 0; i < codes.size(); ++i) {
        EXPECT_NEAR(output[i], CalFP16(min, step, codes[i]), 1e-6F)
            << "at index " << i << ", code "
            << static_cast<uint32_t>(codes[i]);
    }
}
~~~

### 5.2 覆盖场景

| 位置 | 测试 | 验证内容 |
| --- | --- | --- |
| qtz8_decompress_test.cc:26 | ImplementsAdaptiveQtz8Formula | code 0、1、2、3、4、255 的标量公式 |
| qtz8_decompress_test.cc:38 | DecodesOneAvx2Block | 恰好 8 个 code 的一轮 AVX2，并与独立固定期望值比较 |
| qtz8_decompress_test.cc:51 | DecodesMultipleAvx2BlocksAndScalarTail | 多轮 AVX2 加 3 个标量尾部 |
| qtz8_decompress_test.cc:59 | DecodesEveryPossibleCode | 0 到 255 全部 code |
| qtz8_decompress_test.cc:68 | UsesScalarPathForLessThanEightCodes | 长度不足 8 时全部走标量 |
| qtz8_decompress_test.cc:73 | SupportsUnalignedInputAndOutput | 输入输出不对齐仍正确，且不覆盖边界外数据 |
| qtz8_decompress_test.cc:93 | AcceptsZeroLength | 长度为 0 时不读取空指针 |

### 5.3 测试命令和结果

~~~bash
PATH=/opt/tiger/typhoon-blade:$PATH blade test //next_rec_lib/compression:qtz8_decompress_test --toolchain=x86_64-x86_64-clang-2020 --enable-bpt --os=bookworm --update-deps
~~~

结果：7 个测试全部通过。

另外用 objdump 检查静态库，确认 CalFP16 的普通乘加被保留为 vmulss 加 vaddss，
SIMDCalFP16 中仍实际出现了：

- vpmovzxbd：把 8 个 uint8 扩展成 8 个 32-bit 整数。
- vblendvps：按 code mask 选择结果。
- vfmadd213ps：并行计算乘加公式。
- 256-bit vector store：一次写回 8 个 float。

因此当前产物确实包含 AVX2/FMA 实现，不是仅添加编译参数或把标量函数改名。

## 6. “只用移植，不用接入，单测能过就行”是什么意思

这句话在当前任务中的范围是：

- 把 Erdos 的反量化函数和必要 BUILD 配置放进 next_rec_lib。
- 提供可以独立链接的库目标。
- 用单元测试证明标量公式、AVX2 主循环和标量尾部正确。
- 不修改线上调用方，不让 Fetch、serving、cache、store 或 GPU pooling 立刻
  调用新函数。

所以代码完成后，能力已经存在于 next_rec_lib，但线上数据流不会自动发生变化。
以后如果要正式使用，还需要单独做“接入”：调用方增加依赖，并在合适位置调用
SIMDCalFP16。

## 7. 可以怎样汇报进度

可以简洁回复：

> 已将 Erdos Parameter Server 的 Adaptive QTZ8 AVX2/FMA 反量化内核移植到
> next_rec_lib，包括 CalFP16 标量公式、SIMDCalFP16 每轮 8 个 code 的 SIMD
> 解码和标量尾部；7 个单测全部通过，反汇编也确认产物包含 AVX2/FMA 指令。
> 本次只完成移植和测试，暂未接入 Fetch 或 serving 业务链路。

## 8. 文件清单

| 文件 | 状态 | 内容 |
| --- | --- | --- |
| compression/qtz8_decompress.h | 代码 | 声明 CalFP16 和 SIMDCalFP16 |
| compression/qtz8_decompress.cc | 代码 | Erdos 标量公式与 AVX2/FMA 主循环 |
| compression/qtz8_decompress_test.cc | 代码 | 7 个反量化单测 |
| compression/BUILD | 代码 | 库、测试目标和 AVX2/FMA 编译参数 |
| ADAPTIVE_QTZ8_PORTING_NOTES.md | 本地说明 | 修改思路、来源、代码解释和测试结果 |

compression 目录是此次 Adaptive QTZ8 工作中新建到 next_rec_lib 的独立模块
目录。该 Markdown 已通过 .git/info/exclude 排除，不会提交到远程仓库。
