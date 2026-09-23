#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <shared_mutex>
#include <unordered_map>
#include <vector>

#include "status.h"
#include "storage/level0.h"

namespace next_rec::store::embedding {

struct LevelConfig;

// MemoryBackend —— 内存型 backend，实现 Level0。
//
// 角色：
//   - 在 TensorStore 中作为最上层（levels[0]）：业务写入入口 +
//     可被业务查询的"最热"层。
//   - 容量固定，使用双 buffer 翻转策略：active_ 写满且 evicted_ 为空 →
//     active_ 整体翻转到 evicted_；evicted_ 非空时再次写满 → kNoSpace。
//   - 不接收下推：get_compact_writer 抛异常（最上层无下推来源）。
//   - 不需要层内 GC：low_valid_ratio == false（无失效条目占比概念）。
//   - high_space_usage == evicted_ 非空（有待下推数据）。
//
// 并发：
//   - batch_get：共享锁。
//   - batch_put：写锁（与 Reader::commit 串行）。
//   - Reader 构造时一次性拷贝 evicted_ 到内部 buffer，迭代期不持锁；
//     commit 时上写锁清空 evicted_。
class MemoryBackend final : public Level0 {
public:
    struct Config {
        size_t value_size;  // 单条 value 字节数，> 0
        size_t capacity;    // 单 buffer 上限（条数），> 0
    };

    explicit MemoryBackend(const Config& cfg);
    ~MemoryBackend() override = default;

    MemoryBackend(const MemoryBackend&) = delete;
    MemoryBackend& operator=(const MemoryBackend&) = delete;

    // 工厂入口：从通用 LevelConfig 中挑出本 backend 关心的字段构造。
    // 注册名为 "memory"。
    static std::shared_ptr<MemoryBackend> create_from_config(
        const LevelConfig& cfg);

    // ---- Level0 ----

    Status batch_put(size_t n,
                     const Index* indicies,
                     const uint8_t* values) override;

    // ---- Level ----

    Status batch_get(size_t n,
                     const uint64_t* fids,
                     uint8_t* values,
                     bool* miss_flags) override;

    bool low_valid_ratio() const override;
    bool high_space_usage() const override;

    std::unique_ptr<BlockReader> get_compact_reader(CompactReason reason) override;
    std::unique_ptr<BlockWriter> get_compact_writer() override;

private:
    friend class MemoryReader;

    struct Slot {
        uint64_t modify_time;
        std::vector<uint8_t> value;  // 长度 == value_size_
    };

    size_t value_size_;
    size_t capacity_;
    std::unordered_map<uint64_t, Slot> active_;
    std::unordered_map<uint64_t, Slot> evicted_;
    mutable std::shared_mutex mu_;
};

}  // namespace next_rec::store::embedding
