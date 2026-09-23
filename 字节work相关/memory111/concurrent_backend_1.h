#pragma once

#include <cstddef>
#include <cstdint>
#include <atomic>
#include <memory>
#include <mutex>
#include <vector>

#include <tbb/concurrent_hash_map.h>

#include "status.h"
#include "storage/level0.h"

namespace next_rec::store::embedding {

struct LevelConfig;

// ConcurrentBackend1 —— 在 MemoryBackend 基础上将底层 map 替换为
// tbb::concurrent_hash_map。读路径不再使用 MemoryBackend 的全局 shared_mutex；
// active/evicted 翻转通过 shared_ptr 发布，写路径仅在新 key 插入/翻转时短暂
// 串行化，以保留双 buffer 容量语义。
class ConcurrentBackend1 final : public Level0 {
public:
    struct Config {
        size_t value_size;
        size_t capacity;
    };

    explicit ConcurrentBackend1(const Config& cfg);
    ~ConcurrentBackend1() override = default;

    ConcurrentBackend1(const ConcurrentBackend1&) = delete;
    ConcurrentBackend1& operator=(const ConcurrentBackend1&) = delete;

    static std::shared_ptr<ConcurrentBackend1> create_from_config(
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
    friend class ConcurrentReader1;

    struct Slot {
        uint64_t modify_time;
        std::vector<uint8_t> value;
    };

    using Map = tbb::concurrent_hash_map<uint64_t, Slot>;

    class ActiveWriteGuard;

    std::shared_ptr<Map> load_active() const;
    std::shared_ptr<Map> load_evicted() const;
    void store_active(std::shared_ptr<Map> map);
    void store_evicted(std::shared_ptr<Map> map);
    std::shared_ptr<Map> make_empty_map() const;
    void begin_rotate_locked();
    void end_rotate_locked();
    void rotate_active_to_evicted_locked(std::shared_ptr<Map>* active);

    size_t value_size_;
    size_t capacity_;
    std::shared_ptr<Map> active_;
    std::shared_ptr<Map> evicted_;

    // 仅保护 active_/evicted_ 指针切换、evicted_ 清理，以及新 key 容量检查。
    // batch_get 不持有此锁；已有 key 的 batch_put 更新也不持有此锁。
    mutable std::mutex rotate_mu_;
    std::atomic<bool> rotating_{false};
    std::atomic<uint64_t> active_writers_{0};
};

}  // namespace next_rec::store::embedding
