#include "storage/memory/f14map_backend.h"

#include <algorithm>
#include <cstring>
#include <functional>
#include <iostream>
#include <mutex>
#include <shared_mutex>
#include <stdexcept>
#include <utility>

#include <folly/container/F14Map.h>
#include <folly/container/detail/F14Table.cpp>
#include <folly/lang/SafeAssert.cpp>
#include <folly/lang/ToAscii.cpp>

#include "storage/level_factory.h"

namespace next_rec::store::embedding {

struct F14MapBackend::Shard {
    using Map = folly::F14FastMap<uint64_t, Slot>;

    mutable std::shared_mutex mu;
    Map map;
};

// F14MapReader —— F14MapBackend 的 BlockReader 实现。
//
// Reader 构造时按 shard 拍平 evicted 快照；迭代期不再访问 backend map。
// commit 清空 evicted 所有 shard。compact 全局单线程保证同一时刻最多一个
// reader 存活。
class F14MapReader final : public BlockReader {
public:
    explicit F14MapReader(F14MapBackend* be) : be_(be) {
        const size_t n = be_->evicted_size_.load(std::memory_order_acquire);
        idx_buf_.reserve(n);
        val_buf_.reserve(n * be_->value_size_);

        for (const auto& shard : be_->evicted_shards_) {
            std::shared_lock<std::shared_mutex> lk(shard->mu);
            for (const auto& kv : shard->map) {
                idx_buf_.push_back(Index{kv.first, kv.second.modify_time});
                const size_t old_size = val_buf_.size();
                val_buf_.resize(old_size + be_->value_size_);
                std::memcpy(val_buf_.data() + old_size,
                            kv.second.value.data(),
                            be_->value_size_);
            }
        }
    }

    ~F14MapReader() override = default;  // 未 commit 即析构 = abort：源数据保留

    Status batch_get(size_t* n, Index** indicies, uint8_t** values) override {
        if (delivered_) {
            *n = 0;
            *indicies = nullptr;
            *values = nullptr;
            return Status::kOk;
        }
        delivered_ = true;
        *n = idx_buf_.size();
        *indicies = idx_buf_.data();
        *values = val_buf_.data();
        return Status::kOk;
    }

    Status commit() override {
        be_->clear_evicted();
        return Status::kOk;
    }

private:
    F14MapBackend* be_;
    std::vector<Index> idx_buf_;
    std::vector<uint8_t> val_buf_;
    bool delivered_ = false;
};

F14MapBackend::F14MapBackend(const Config& cfg)
    : value_size_(cfg.value_size),
      capacity_(cfg.capacity),
      max_batch_overflow_(cfg.max_batch_overflow == 0
                              ? std::max<size_t>(
                                    static_cast<size_t>(1),
                                    std::min<size_t>(cfg.capacity / 64, 4096))
                              : cfg.max_batch_overflow),
      hard_capacity_(cfg.capacity + max_batch_overflow_),
      shard_count_(cfg.shard_count) {
    if (value_size_ == 0 || capacity_ == 0 || shard_count_ == 0) {
        throw std::invalid_argument(
            "F14MapBackend: value_size, capacity and shard_count must be > 0");
    }

    active_shards_.reserve(shard_count_);
    evicted_shards_.reserve(shard_count_);
    const size_t reserve_per_shard = hard_capacity_ / shard_count_ + 1;
    for (size_t i = 0; i < shard_count_; ++i) {
        auto active = std::make_unique<Shard>();
        auto evicted = std::make_unique<Shard>();
        active->map.reserve(reserve_per_shard);
        evicted->map.reserve(reserve_per_shard);
        active_shards_.push_back(std::move(active));
        evicted_shards_.push_back(std::move(evicted));
    }
}

F14MapBackend::~F14MapBackend() = default;

size_t F14MapBackend::shard_index(uint64_t fid) const {
    return std::hash<uint64_t>{}(fid) % shard_count_;
}

size_t F14MapBackend::hard_limit_for_batch(size_t n) const {
    return capacity_ + std::min(n, max_batch_overflow_);
}

bool F14MapBackend::reserve_active_slot(size_t hard_limit) {
    size_t cur = active_size_.load(std::memory_order_relaxed);
    while (cur < hard_limit) {
        if (active_size_.compare_exchange_weak(cur,
                                               cur + 1,
                                               std::memory_order_acq_rel,
                                               std::memory_order_relaxed)) {
            return true;
        }
    }
    return false;
}

void F14MapBackend::try_flip_active_to_evicted() {
    if (active_size_.load(std::memory_order_acquire) < capacity_ ||
        evicted_size_.load(std::memory_order_acquire) != 0) {
        return;
    }

    std::vector<std::unique_lock<std::shared_mutex>> active_locks;
    std::vector<std::unique_lock<std::shared_mutex>> evicted_locks;
    active_locks.reserve(shard_count_);
    evicted_locks.reserve(shard_count_);
    for (const auto& shard : active_shards_) {
        active_locks.emplace_back(shard->mu);
    }
    for (const auto& shard : evicted_shards_) {
        evicted_locks.emplace_back(shard->mu);
    }

    const size_t active_count = active_size_.load(std::memory_order_acquire);
    if (active_count < capacity_ ||
        evicted_size_.load(std::memory_order_acquire) != 0) {
        return;
    }

    const size_t reserve_per_shard = hard_capacity_ / shard_count_ + 1;
    for (size_t i = 0; i < shard_count_; ++i) {
        evicted_shards_[i]->map = std::move(active_shards_[i]->map);
        active_shards_[i]->map = Shard::Map();
        active_shards_[i]->map.reserve(reserve_per_shard);
    }
    evicted_size_.store(active_count, std::memory_order_release);
    active_size_.store(0, std::memory_order_release);
}

void F14MapBackend::clear_evicted() {
    std::vector<std::unique_lock<std::shared_mutex>> locks;
    locks.reserve(shard_count_);
    for (const auto& shard : evicted_shards_) {
        locks.emplace_back(shard->mu);
    }
    for (const auto& shard : evicted_shards_) {
        shard->map.clear();
    }
    evicted_size_.store(0, std::memory_order_release);
}

Status F14MapBackend::put_one_slow(size_t i,
                                   const Index* indicies,
                                   const uint8_t* values,
                                   size_t hard_limit) {
    // 慢路径处理 active 已到 soft/hard limit、需要翻转或 evicted backlog 未清空
    // 的情况。先尝试翻转，且不能在持有单 shard 锁时锁全部 shard。
    try_flip_active_to_evicted();

    const uint64_t fid = indicies[i].fid;
    const uint64_t mtime = indicies[i].modify_time;
    auto& shard = *active_shards_[shard_index(fid)];
    std::unique_lock<std::shared_mutex> lk(shard.mu);

    auto it = shard.map.find(fid);
    if (it != shard.map.end()) {
        if (it->second.modify_time >= mtime) {
            std::cerr << "F14MapBackend::batch_put: drop stale write "
                      << "fid=" << fid
                      << " incoming_mtime=" << mtime
                      << " existing_mtime=" << it->second.modify_time
                      << std::endl;
            return Status::kOk;
        }
        it->second.modify_time = mtime;
        std::memcpy(it->second.value.data(),
                    values + i * value_size_,
                    value_size_);
        return Status::kOk;
    }

    if (!reserve_active_slot(hard_limit)) {
        return Status::kNoSpace;
    }

    Slot slot;
    slot.modify_time = mtime;
    slot.value.assign(values + i * value_size_,
                      values + (i + 1) * value_size_);
    shard.map.emplace(fid, std::move(slot));
    return Status::kOk;
}

Status F14MapBackend::batch_put(size_t n,
                                const Index* indicies,
                                const uint8_t* values) {
    if (n > 0 && (indicies == nullptr || values == nullptr)) {
        return Status::kInvalidArgument;
    }

    const size_t hard_limit = hard_limit_for_batch(n);

    // 若上一批已经达到 soft limit 但当时没完成翻转，本批开始先走一次慢路径翻转，
    // 让正常覆盖写/未满插入尽量留在下面的 hot loop。
    if (active_size_.load(std::memory_order_acquire) >= capacity_ &&
        evicted_size_.load(std::memory_order_acquire) == 0) {
        try_flip_active_to_evicted();
    }

    for (size_t i = 0; i < n; ++i) {
        const uint64_t fid = indicies[i].fid;
        const uint64_t mtime = indicies[i].modify_time;

        auto& shard = *active_shards_[shard_index(fid)];
        std::unique_lock<std::shared_mutex> lk(shard.mu);

        auto it = shard.map.find(fid);
        if (it != shard.map.end() && it->second.modify_time >= mtime) {
            // modify_time 倒退或相等：丢弃 + 日志，不算错误，本批继续。
            std::cerr << "F14MapBackend::batch_put: drop stale write "
                      << "fid=" << fid
                      << " incoming_mtime=" << mtime
                      << " existing_mtime=" << it->second.modify_time
                      << std::endl;
            continue;
        }

        if (it != shard.map.end()) {
            // 覆盖既有 fid：这是读多写少混合场景中的常见写路径，不增加容量，
            // 不触发翻转判断。
            it->second.modify_time = mtime;
            std::memcpy(it->second.value.data(),
                        values + i * value_size_,
                        value_size_);
            continue;
        }

        // 新 fid 插入也先走快速路径：只做一次原子预占，不在 hot loop 里立即
        // 翻转；允许 active 在本 batch 内小幅超过 soft limit。
        if (!reserve_active_slot(hard_limit)) {
            lk.unlock();
            const Status s = put_one_slow(i, indicies, values, hard_limit);
            if (s != Status::kOk) {
                return s;
            }
            continue;
        }

        Slot slot;
        slot.modify_time = mtime;
        slot.value.assign(values + i * value_size_,
                          values + (i + 1) * value_size_);
        shard.map.emplace(fid, std::move(slot));
    }

    // batch 结束后再判断是否需要翻转，避免每条新 fid 都在 hot loop 中检查并
    // 竞争全 shard 锁。
    if (active_size_.load(std::memory_order_acquire) >= capacity_ &&
        evicted_size_.load(std::memory_order_acquire) == 0) {
        try_flip_active_to_evicted();
    }

    return Status::kOk;
}

Status F14MapBackend::batch_get(size_t n,
                                const uint64_t* fids,
                                uint8_t* values,
                                bool* miss_flags) {
    if (n > 0 && (fids == nullptr || values == nullptr || miss_flags == nullptr)) {
        return Status::kInvalidArgument;
    }

    static thread_local std::vector<size_t> heads;
    static thread_local std::vector<size_t> next;
    static thread_local std::vector<size_t> touched;

    heads.assign(shard_count_, n);
    next.resize(n);
    touched.clear();
    touched.reserve(std::min(n, shard_count_));

    for (size_t i = 0; i < n; ++i) {
        if (miss_flags[i]) {
            const size_t shard_id = shard_index(fids[i]);
            if (heads[shard_id] == n) {
                touched.push_back(shard_id);
            }
            next[i] = heads[shard_id];
            heads[shard_id] = i;
        }
    }

    for (const size_t shard_id : touched) {
        {
            const auto& shard = *active_shards_[shard_id];
            std::shared_lock<std::shared_mutex> lk(shard.mu);
            for (size_t i = heads[shard_id]; i != n; i = next[i]) {
                if (!miss_flags[i]) continue;
                auto it = shard.map.find(fids[i]);
                if (it != shard.map.end()) {
                    std::memcpy(values + i * value_size_,
                                it->second.value.data(),
                                value_size_);
                    miss_flags[i] = false;
                }
            }
        }

        if (evicted_size_.load(std::memory_order_acquire) != 0) {
            const auto& shard = *evicted_shards_[shard_id];
            std::shared_lock<std::shared_mutex> lk(shard.mu);
            for (size_t i = heads[shard_id]; i != n; i = next[i]) {
                if (!miss_flags[i]) continue;
                auto it = shard.map.find(fids[i]);
                if (it != shard.map.end()) {
                    std::memcpy(values + i * value_size_,
                                it->second.value.data(),
                                value_size_);
                    miss_flags[i] = false;
                }
            }
        }
    }

    return Status::kOk;
}

bool F14MapBackend::low_valid_ratio() const {
    return false;
}

bool F14MapBackend::high_space_usage() const {
    return evicted_size_.load(std::memory_order_acquire) != 0;
}

std::unique_ptr<BlockReader> F14MapBackend::get_compact_reader(
    CompactReason /*reason*/) {
    return std::make_unique<F14MapReader>(this);
}

std::unique_ptr<BlockWriter> F14MapBackend::get_compact_writer() {
    throw std::logic_error(
        "F14MapBackend::get_compact_writer: memory is the top level "
        "and does not accept downward merges");
}

std::shared_ptr<F14MapBackend> F14MapBackend::create_from_config(
    const LevelConfig& cfg) {
    return std::make_shared<F14MapBackend>(F14MapBackend::Config{
        cfg.value_size, cfg.block_max_kv_capacity});
}

}  // namespace next_rec::store::embedding

REGISTER_LEVEL_BACKEND(f14map, ::next_rec::store::embedding::F14MapBackend);
