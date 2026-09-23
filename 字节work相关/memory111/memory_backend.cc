#include "storage/memory/memory_backend.h"

#include <cstring>
#include <iostream>
#include <stdexcept>
#include <utility>

#include "storage/level_factory.h"

namespace next_rec::store::embedding {

// MemoryReader —— MemoryBackend 的 BlockReader 实现。
//
// 创建前提（由 compactor 保证）：
//   - compact 全局单线程：同一时刻最多一个 MemoryReader 存活。
//   - Reader 仅在 high_space_usage()==true（即 evicted_ 非空）时被创建。
//
// 存续期不变量：
//   - 唯一会清空 evicted_ 的路径是 MemoryReader::commit，所以 Reader
//     存续期内 evicted_ 始终非空。
//   - batch_put 中 "evicted_ = std::move(active_)" 的翻转分支以
//     evicted_.empty() 为条件，evicted_ 非空时永远不触发 → Reader 存
//     续期内 evicted_ 的键值集合恒定，无写者。
//   - 因此构造时遍历 evicted_、batch_get 返回 Reader 内部 buffer，均
//     无需持 backend 锁。
//
// 加锁点：
//   - commit 时上写锁清空 evicted_，与并发业务 batch_get（shared_lock
//     读 evicted_）互斥。
//
// 放在命名空间作用域（不在匿名命名空间）以便 MemoryBackend 的 friend
// 声明能正确生效。
class MemoryReader final : public BlockReader {
public:
    explicit MemoryReader(MemoryBackend* be) : be_(be) {
        const size_t n = be_->evicted_.size();
        idx_buf_.reserve(n);
        val_buf_.resize(n * be_->value_size_);
        size_t i = 0;
        for (const auto& kv : be_->evicted_) {
            idx_buf_.push_back(Index{kv.first, kv.second.modify_time});
            std::memcpy(val_buf_.data() + i * be_->value_size_,
                        kv.second.value.data(),
                        be_->value_size_);
            ++i;
        }
    }

    ~MemoryReader() override = default;  // 未 commit 即析构 = abort：源数据保留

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
        std::unique_lock<std::shared_mutex> lk(be_->mu_);
        be_->evicted_.clear();
        return Status::kOk;
    }

private:
    MemoryBackend* be_;
    std::vector<Index>   idx_buf_;
    std::vector<uint8_t> val_buf_;
    bool delivered_ = false;
};

MemoryBackend::MemoryBackend(const Config& cfg)
    : value_size_(cfg.value_size), capacity_(cfg.capacity) {
    if (value_size_ == 0 || capacity_ == 0) {
        throw std::invalid_argument(
            "MemoryBackend: value_size and capacity must be > 0");
    }
}

Status MemoryBackend::batch_put(size_t n,
                                const Index* indicies,
                                const uint8_t* values) {
    if (n > 0 && (indicies == nullptr || values == nullptr)) {
        return Status::kInvalidArgument;
    }

    std::unique_lock<std::shared_mutex> lk(mu_);

    for (size_t i = 0; i < n; ++i) {
        const uint64_t fid = indicies[i].fid;
        const uint64_t mtime = indicies[i].modify_time;

        auto it = active_.find(fid);
        if (it != active_.end() && it->second.modify_time >= mtime) {
            // modify_time 倒退或相等：丢弃 + 日志，不算错误，本批继续。
            std::cerr << "MemoryBackend::batch_put: drop stale write "
                      << "fid=" << fid
                      << " incoming_mtime=" << mtime
                      << " existing_mtime=" << it->second.modify_time
                      << std::endl;
            continue;
        }

        if (it != active_.end()) {
            // 覆盖既有 fid：不增加容量，直接原地更新。
            it->second.modify_time = mtime;
            std::memcpy(it->second.value.data(),
                        values + i * value_size_,
                        value_size_);
            continue;
        }

        // 新 fid。前置不变量：active_.size() <= capacity_。
        // 若 active_ 已满，必然是上一轮翻转时 evicted_ 非空、未能翻转
        // 而保留下来的状态 → 直接 kNoSpace。已写入的条目不回滚。
        if (active_.size() == capacity_) {
            return Status::kNoSpace;
        }

        Slot slot;
        slot.modify_time = mtime;
        slot.value.assign(values + i * value_size_,
                          values + (i + 1) * value_size_);
        active_.emplace(fid, std::move(slot));

        // 写入后若达到 capacity 且 evicted_ 为空，立刻翻转，
        // 释放 active_ 容量给后续条目。
        if (active_.size() == capacity_ && evicted_.empty()) {
            evicted_ = std::move(active_);
            active_.clear();
        }
    }

    return Status::kOk;
}

Status MemoryBackend::batch_get(size_t n,
                                const uint64_t* fids,
                                uint8_t* values,
                                bool* miss_flags) {
    if (n > 0 && (fids == nullptr || values == nullptr || miss_flags == nullptr)) {
        return Status::kInvalidArgument;
    }

    std::shared_lock<std::shared_mutex> lk(mu_);

    for (size_t i = 0; i < n; ++i) {
        if (!miss_flags[i]) continue;

        auto it = active_.find(fids[i]);
        if (it == active_.end()) {
            it = evicted_.find(fids[i]);
            if (it == evicted_.end()) continue;
        }
        std::memcpy(values + i * value_size_,
                    it->second.value.data(),
                    value_size_);
        miss_flags[i] = false;
    }

    return Status::kOk;
}

bool MemoryBackend::low_valid_ratio() const {
    return false;
}

bool MemoryBackend::high_space_usage() const {
    std::shared_lock<std::shared_mutex> lk(mu_);
    return !evicted_.empty();
}

std::unique_ptr<BlockReader> MemoryBackend::get_compact_reader(CompactReason /*reason*/) {
    return std::make_unique<MemoryReader>(this);
}

std::unique_ptr<BlockWriter> MemoryBackend::get_compact_writer() {
    throw std::logic_error(
        "MemoryBackend::get_compact_writer: memory is the top level "
        "and does not accept downward merges");
}

std::shared_ptr<MemoryBackend> MemoryBackend::create_from_config(
    const LevelConfig& cfg) {
    return std::make_shared<MemoryBackend>(MemoryBackend::Config{
        cfg.value_size, cfg.block_max_kv_capacity});
}

}  // namespace next_rec::store::embedding

REGISTER_LEVEL_BACKEND(memory, ::next_rec::store::embedding::MemoryBackend);
