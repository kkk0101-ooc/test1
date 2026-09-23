#include "storage/memory/f14map_backend_1.h"

#include <cstring>
#include <iostream>
#include <mutex>
#include <stdexcept>
#include <utility>

#include "storage/level_factory.h"

namespace next_rec::store::embedding {

class F14MapReader1 final : public BlockReader {
public:
    explicit F14MapReader1(F14MapBackend1* be) : be_(be) {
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
    F14MapBackend1* be_;
    std::vector<Index> idx_buf_;
    std::vector<uint8_t> val_buf_;
    bool delivered_ = false;
};

F14MapBackend1::F14MapBackend1(const Config& cfg)
    : value_size_(cfg.value_size), capacity_(cfg.capacity) {
    if (value_size_ == 0 || capacity_ == 0) {
        throw std::invalid_argument(
            "F14MapBackend1: value_size and capacity must be > 0");
    }
    active_.reserve(capacity_);
    evicted_.reserve(capacity_);
}

Status F14MapBackend1::batch_put(size_t n,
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
            std::cerr << "F14MapBackend1::batch_put: drop stale write fid="
                      << fid << " incoming_mtime=" << mtime
                      << " existing_mtime=" << it->second.modify_time
                      << std::endl;
            continue;
        }
        if (it != active_.end()) {
            it->second.modify_time = mtime;
            std::memcpy(it->second.value.data(), values + i * value_size_, value_size_);
            continue;
        }

        if (active_.size() == capacity_) {
            return Status::kNoSpace;
        }

        Slot slot;
        slot.modify_time = mtime;
        slot.value.assign(values + i * value_size_, values + (i + 1) * value_size_);
        active_.emplace(fid, std::move(slot));

        if (active_.size() == capacity_ && evicted_.empty()) {
            evicted_ = std::move(active_);
            active_.clear();
            active_.reserve(capacity_);
        }
    }
    return Status::kOk;
}

Status F14MapBackend1::batch_get(size_t n,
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
        std::memcpy(values + i * value_size_, it->second.value.data(), value_size_);
        miss_flags[i] = false;
    }
    return Status::kOk;
}

bool F14MapBackend1::low_valid_ratio() const {
    return false;
}

bool F14MapBackend1::high_space_usage() const {
    std::shared_lock<std::shared_mutex> lk(mu_);
    return !evicted_.empty();
}

std::unique_ptr<BlockReader> F14MapBackend1::get_compact_reader(
    CompactReason /*reason*/) {
    return std::make_unique<F14MapReader1>(this);
}

std::unique_ptr<BlockWriter> F14MapBackend1::get_compact_writer() {
    throw std::logic_error(
        "F14MapBackend1::get_compact_writer: memory is the top level");
}

std::shared_ptr<F14MapBackend1> F14MapBackend1::create_from_config(
    const LevelConfig& cfg) {
    return std::make_shared<F14MapBackend1>(F14MapBackend1::Config{
        cfg.value_size, cfg.block_max_kv_capacity});
}

}  // namespace next_rec::store::embedding

REGISTER_LEVEL_BACKEND(f14map_1, ::next_rec::store::embedding::F14MapBackend1);
