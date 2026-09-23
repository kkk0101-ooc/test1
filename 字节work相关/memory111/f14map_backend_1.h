#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <shared_mutex>
#include <vector>

#include <folly/container/F14Map.h>

#include "status.h"
#include "storage/level0.h"

namespace next_rec::store::embedding {

struct LevelConfig;

// F14MapBackend1 —— 在 MemoryBackend 基础上仅将 std::unordered_map 简单
// 替换为 folly::F14FastMap，其余双 buffer 与锁语义保持一致，用于横向对比。
class F14MapBackend1 final : public Level0 {
public:
    struct Config {
        size_t value_size;
        size_t capacity;
    };

    explicit F14MapBackend1(const Config& cfg);
    ~F14MapBackend1() override = default;

    F14MapBackend1(const F14MapBackend1&) = delete;
    F14MapBackend1& operator=(const F14MapBackend1&) = delete;

    static std::shared_ptr<F14MapBackend1> create_from_config(
        const LevelConfig& cfg);

    Status batch_put(size_t n,
                     const Index* indicies,
                     const uint8_t* values) override;
    Status batch_get(size_t n,
                     const uint64_t* fids,
                     uint8_t* values,
                     bool* miss_flags) override;

    bool low_valid_ratio() const override;
    bool high_space_usage() const override;

    std::unique_ptr<BlockReader> get_compact_reader(CompactReason reason) override;
    std::unique_ptr<BlockWriter> get_compact_writer() override;

private:
    friend class F14MapReader1;

    struct Slot {
        uint64_t modify_time;
        std::vector<uint8_t> value;
    };

    using Map = folly::F14FastMap<uint64_t, Slot>;

    size_t value_size_;
    size_t capacity_;
    Map active_;
    Map evicted_;
    mutable std::shared_mutex mu_;
};

}  // namespace next_rec::store::embedding
