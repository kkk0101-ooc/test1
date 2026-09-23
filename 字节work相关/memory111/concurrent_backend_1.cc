#include "storage/memory/concurrent_backend_1.h"

#include <cstring>
#include <iostream>
#include <stdexcept>
#include <thread>
#include <utility>

#include "storage/level_factory.h"

namespace next_rec::store::embedding {

class ConcurrentReader1 final : public BlockReader {
public:
    explicit ConcurrentReader1(ConcurrentBackend1* be)
        : be_(be), evicted_(be_->load_evicted()) {
        const size_t n = evicted_->size();
        idx_buf_.reserve(n);
        val_buf_.resize(n * be_->value_size_);
        size_t i = 0;
        for (const auto& kv : *evicted_) {
            ConcurrentBackend1::Map::const_accessor it;
            if (!evicted_->find(it, kv.first)) continue;
            idx_buf_.push_back(Index{it->first, it->second.modify_time});
            std::memcpy(val_buf_.data() + i * be_->value_size_,
                        it->second.value.data(),
                        be_->value_size_);
            ++i;
        }
        val_buf_.resize(idx_buf_.size() * be_->value_size_);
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
        std::lock_guard<std::mutex> lk(be_->rotate_mu_);
        if (be_->load_evicted() == evicted_) {
            be_->store_evicted(be_->make_empty_map());
        }
        return Status::kOk;
    }

private:
    ConcurrentBackend1* be_;
    std::shared_ptr<ConcurrentBackend1::Map> evicted_;
    std::vector<Index> idx_buf_;
    std::vector<uint8_t> val_buf_;
    bool delivered_ = false;
};

class ConcurrentBackend1::ActiveWriteGuard {
public:
    explicit ActiveWriteGuard(ConcurrentBackend1* be) : be_(be) {
        for (;;) {
            while (be_->rotating_.load(std::memory_order_acquire)) {
                std::this_thread::yield();
            }
            be_->active_writers_.fetch_add(1, std::memory_order_acq_rel);
            if (!be_->rotating_.load(std::memory_order_acquire)) {
                break;
            }
            be_->active_writers_.fetch_sub(1, std::memory_order_acq_rel);
        }
    }

    ~ActiveWriteGuard() {
        be_->active_writers_.fetch_sub(1, std::memory_order_acq_rel);
    }

    ActiveWriteGuard(const ActiveWriteGuard&) = delete;
    ActiveWriteGuard& operator=(const ActiveWriteGuard&) = delete;

private:
    ConcurrentBackend1* be_;
};

ConcurrentBackend1::ConcurrentBackend1(const Config& cfg)
    : value_size_(cfg.value_size), capacity_(cfg.capacity) {
    if (value_size_ == 0 || capacity_ == 0) {
        throw std::invalid_argument(
            "ConcurrentBackend1: value_size and capacity must be > 0");
    }
    active_ = make_empty_map();
    evicted_ = make_empty_map();
}

std::shared_ptr<ConcurrentBackend1::Map> ConcurrentBackend1::load_active() const {
    return std::atomic_load_explicit(&active_, std::memory_order_acquire);
}

std::shared_ptr<ConcurrentBackend1::Map> ConcurrentBackend1::load_evicted() const {
    return std::atomic_load_explicit(&evicted_, std::memory_order_acquire);
}

void ConcurrentBackend1::store_active(std::shared_ptr<Map> map) {
    std::atomic_store_explicit(&active_, std::move(map), std::memory_order_release);
}

void ConcurrentBackend1::store_evicted(std::shared_ptr<Map> map) {
    std::atomic_store_explicit(&evicted_, std::move(map), std::memory_order_release);
}

std::shared_ptr<ConcurrentBackend1::Map> ConcurrentBackend1::make_empty_map() const {
    auto map = std::make_shared<Map>();
    map->rehash(capacity_);
    return map;
}

void ConcurrentBackend1::begin_rotate_locked() {
    rotating_.store(true, std::memory_order_release);
    while (active_writers_.load(std::memory_order_acquire) != 0) {
        std::this_thread::yield();
    }
}

void ConcurrentBackend1::end_rotate_locked() {
    rotating_.store(false, std::memory_order_release);
}

void ConcurrentBackend1::rotate_active_to_evicted_locked(std::shared_ptr<Map>* active) {
    store_evicted(*active);
    *active = make_empty_map();
    store_active(*active);
}

Status ConcurrentBackend1::batch_put(size_t n,
                                     const Index* indicies,
                                     const uint8_t* values) {
    if (n > 0 && (indicies == nullptr || values == nullptr)) {
        return Status::kInvalidArgument;
    }

    std::vector<size_t> inserts;
    inserts.reserve(n);
    {
        ActiveWriteGuard guard(this);
        auto active = load_active();
        for (size_t i = 0; i < n; ++i) {
            const uint64_t fid = indicies[i].fid;
            const uint64_t mtime = indicies[i].modify_time;

            Map::accessor it;
            if (!active->find(it, fid)) {
                inserts.push_back(i);
                continue;
            }
            if (it->second.modify_time >= mtime) {
                std::cerr << "ConcurrentBackend1::batch_put: drop stale write fid="
                          << fid << " incoming_mtime=" << mtime
                          << " existing_mtime=" << it->second.modify_time
                          << std::endl;
                continue;
            }
            it->second.modify_time = mtime;
            std::memcpy(it->second.value.data(), values + i * value_size_, value_size_);
        }
    }

    for (const size_t i : inserts) {
        const uint64_t fid = indicies[i].fid;
        const uint64_t mtime = indicies[i].modify_time;

        std::lock_guard<std::mutex> lk(rotate_mu_);
        begin_rotate_locked();
        auto rotate_done = false;
        auto active = load_active();

        Map::accessor it;
        if (active->find(it, fid)) {
            if (it->second.modify_time >= mtime) {
                std::cerr << "ConcurrentBackend1::batch_put: drop stale write fid="
                          << fid << " incoming_mtime=" << mtime
                          << " existing_mtime=" << it->second.modify_time
                          << std::endl;
                end_rotate_locked();
                continue;
            }
            it->second.modify_time = mtime;
            std::memcpy(it->second.value.data(), values + i * value_size_, value_size_);
            end_rotate_locked();
            continue;
        }

        if (active->size() >= capacity_) {
            const auto evicted = load_evicted();
            if (!evicted->empty()) {
                end_rotate_locked();
                return Status::kNoSpace;
            }
            rotate_active_to_evicted_locked(&active);
            rotate_done = true;
        }

        Slot slot;
        slot.modify_time = mtime;
        slot.value.assign(values + i * value_size_, values + (i + 1) * value_size_);
        active->insert(std::make_pair(fid, std::move(slot)));

        if (!rotate_done && active->size() >= capacity_) {
            const auto evicted = load_evicted();
            if (evicted->empty()) {
                rotate_active_to_evicted_locked(&active);
            }
        }
        end_rotate_locked();
    }
    return Status::kOk;
}

Status ConcurrentBackend1::batch_get(size_t n,
                                     const uint64_t* fids,
                                     uint8_t* values,
                                     bool* miss_flags) {
    if (n > 0 && (fids == nullptr || values == nullptr || miss_flags == nullptr)) {
        return Status::kInvalidArgument;
    }

    const auto active = load_active();
    const auto evicted = load_evicted();
    for (size_t i = 0; i < n; ++i) {
        if (!miss_flags[i]) continue;
        {
            Map::const_accessor it;
            if (active->find(it, fids[i])) {
                std::memcpy(values + i * value_size_, it->second.value.data(), value_size_);
                miss_flags[i] = false;
                continue;
            }
        }
        Map::const_accessor it;
        if (!evicted->find(it, fids[i])) continue;
        std::memcpy(values + i * value_size_, it->second.value.data(), value_size_);
        miss_flags[i] = false;
    }
    return Status::kOk;
}

bool ConcurrentBackend1::low_valid_ratio() const {
    return false;
}

bool ConcurrentBackend1::high_space_usage() const {
    return !load_evicted()->empty();
}

std::unique_ptr<BlockReader> ConcurrentBackend1::get_compact_reader(
    CompactReason /*reason*/) {
    return std::make_unique<ConcurrentReader1>(this);
}

std::unique_ptr<BlockWriter> ConcurrentBackend1::get_compact_writer() {
    throw std::logic_error(
        "ConcurrentBackend1::get_compact_writer: memory is the top level");
}

std::shared_ptr<ConcurrentBackend1> ConcurrentBackend1::create_from_config(
    const LevelConfig& cfg) {
    return std::make_shared<ConcurrentBackend1>(ConcurrentBackend1::Config{
        cfg.value_size, cfg.block_max_kv_capacity});
}

}  // namespace next_rec::store::embedding

REGISTER_LEVEL_BACKEND(concurrent_1, ::next_rec::store::embedding::ConcurrentBackend1);
