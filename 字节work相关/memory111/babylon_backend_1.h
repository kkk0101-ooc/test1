#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <shared_mutex>
#include <unordered_map>
#include <vector>

#if __has_include(<babylon/concurrent/transient_hash_table.h>)
#include <babylon/concurrent/transient_hash_table.h>
#define NEXT_REC_HAS_BABYLON_TRANSIENT_HASH_MAP 1
#else
#define NEXT_REC_HAS_BABYLON_TRANSIENT_HASH_MAP 0
#endif

#include "status.h"
#include "storage/level0.h"

namespace next_rec::store::embedding {

struct LevelConfig;

// BabylonBackend1 —— 在 MemoryBackend 基础上将底层 map 替换为
// babylon::ConcurrentTransientHashMap，其余全局 shared_mutex/双 buffer 语义保持一致。
class BabylonBackend1 final : public Level0 {
public:
    struct Config {
        size_t value_size;
        size_t capacity;
    };

    explicit BabylonBackend1(const Config& cfg);
    ~BabylonBackend1() override = default;

    BabylonBackend1(const BabylonBackend1&) = delete;
    BabylonBackend1& operator=(const BabylonBackend1&) = delete;

    static std::shared_ptr<BabylonBackend1> create_from_config(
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
    friend class BabylonReader1;

    struct Slot {
        uint64_t modify_time;
        std::vector<uint8_t> value;
    };

#if NEXT_REC_HAS_BABYLON_TRANSIENT_HASH_MAP
    using Map = babylon::ConcurrentTransientHashMap<uint64_t, Slot>;
#else
    // 当前 devbox 的 Blade/BPT 无法拉取 bpt/babylon 时仍保留编译能力；有
    // babylon 头文件的环境会自动切回真实 ConcurrentTransientHashMap。
    using Map = std::unordered_map<uint64_t, Slot>;
#endif

    size_t value_size_;
    size_t capacity_;
    Map active_;
    Map evicted_;
    mutable std::shared_mutex mu_;
};

}  // namespace next_rec::store::embedding
