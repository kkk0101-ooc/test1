#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "status.h"
#include "storage/level0.h"

namespace next_rec::store::embedding {

struct LevelConfig;

// F14MapBackend —— 基于 folly::F14FastMap 的分片内存 backend。
//
// 与 MemoryBackend 保持相同的双 buffer 语义：active 接写入，达到 soft limit
// 且 evicted 为空时翻转到 evicted，compact reader commit 后清空 evicted。
// 为降低热写路径抖动，active 允许在单个 batch 内小幅超过 soft limit，但不会
// 超过 hard limit；batch 结束后再尝试翻转。
//
// 并发模型：
//   - 不再使用一把覆盖 active/evicted 的全局 shared_mutex。
//   - active / evicted 各拆成 N 个 shard；每个 shard 内是一张 F14 map + 一把
//     shared_mutex。
//   - batch_get 只锁命中 fid 所在 shard；batch_put 只锁目标 active shard。
//   - 翻转 / reader snapshot / commit 是低频结构性操作，会按固定顺序锁住相关
//     shard，避免与读写热路径共享同一把大锁。
class F14MapBackend final : public Level0 {
public:
    struct Config {
        size_t value_size;                 // 单条 value 字节数，> 0
        size_t capacity;                   // soft limit：期望单 buffer 上限，> 0
        size_t shard_count = 64;           // 分片数量，> 0
        size_t max_batch_overflow = 0;     // hard limit 额外余量；0 = 自动推导
    };

    explicit F14MapBackend(const Config& cfg);
    ~F14MapBackend() override;

    F14MapBackend(const F14MapBackend&) = delete;
    F14MapBackend& operator=(const F14MapBackend&) = delete;

    // 工厂入口：注册名为 "f14map"。
    static std::shared_ptr<F14MapBackend> create_from_config(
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
    friend class F14MapReader;

    struct Slot {
        uint64_t modify_time;
        std::vector<uint8_t> value;  // 长度 == value_size_
    };

    struct Shard;

    size_t shard_index(uint64_t fid) const;
    size_t hard_limit_for_batch(size_t n) const;
    bool reserve_active_slot(size_t hard_limit);
    void try_flip_active_to_evicted();
    void clear_evicted();
    Status put_one_slow(size_t i,
                        const Index* indicies,
                        const uint8_t* values,
                        size_t hard_limit);

    size_t value_size_;
    size_t capacity_;           // soft limit
    size_t max_batch_overflow_;
    size_t hard_capacity_;
    size_t shard_count_;
    std::vector<std::unique_ptr<Shard>> active_shards_;
    std::vector<std::unique_ptr<Shard>> evicted_shards_;
    // active buffer 已占用/已预留的条目数。新 fid 插入先 CAS 预占，避免多个
    // shard 并发插入时总条数超过本 batch 对应的 hard limit。
    std::atomic<size_t> active_size_{0};
    std::atomic<size_t> evicted_size_{0};
};

}  // namespace next_rec::store::embedding
