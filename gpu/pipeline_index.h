// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include <cstdint>
#include <cstddef>
#include <vector>

namespace mariachii::gpu {

// Single owner. Compiler workers return stable indices, never pointers into the
// table. A failed allocation reuses its entry instead of consuming a new key.
class PipelineIndex {
public:
    struct Key {
        uint64_t vs, fs, state;
        bool operator==(const Key& other) const {
            return vs == other.vs && fs == other.fs && state == other.state;
        }
    };
    struct Lookup {
        uint32_t index;
        uint32_t pipeline;
        bool compile;
    };

    void Reset() {
        entries_.clear();
        entries_.reserve(8192);
        buckets_.assign(16384, kEmpty);
    }

    Lookup Begin(Key key, uint64_t frame) {
        size_t slot = FindSlot(key);
        uint32_t index = buckets_[slot];
        if (index != kEmpty) {
            auto& e = entries_[index];
            if (e.retry_frame == kNever || frame < e.retry_frame)
                return {index, e.pipeline, false};
            e.retry_frame = kNever;
        } else {
            if (entries_.size() * 2 >= buckets_.size()) {
                buckets_.assign(buckets_.size() * 2, kEmpty);
                for (uint32_t i = 0; i < entries_.size(); ++i)
                    buckets_[FindSlot(entries_[i].key)] = i;
                slot = FindSlot(key);
            }
            index = static_cast<uint32_t>(entries_.size());
            buckets_[slot] = index;
            entries_.push_back({key, kNever, 0u, 0u});
        }
        return {index, 0u, true};
    }

    void Publish(uint32_t index, uint32_t pipeline) {
        entries_[index].pipeline = pipeline;
        entries_[index].retry_frame = kNever;
        if (pipeline != 0u) entries_[index].fail_count = 0u;
    }

    void Retry(uint32_t index, uint64_t frame) {
        entries_[index].retry_frame = frame;
    }

    void FailPermanent(uint32_t index) {
        entries_[index].pipeline = 0u;
        entries_[index].retry_frame = kNever;
    }

    void RetryBackoff(uint32_t index, uint64_t current_frame) {
        auto& e = entries_[index];
        const uint8_t shift = (e.fail_count < 7u) ? e.fail_count : 7u;
        uint64_t delay = 1ull << shift;
        if (delay > 120ull) delay = 120ull;
        if (e.fail_count < 255u) ++e.fail_count;
        e.retry_frame = current_frame + delay;
    }

    template <typename Pred>
    uint32_t RemoveIf(Pred&& pred) {
        if (entries_.empty() || buckets_.empty()) return 0u;
        uint32_t write = 0u;
        uint32_t removed = 0u;
        for (uint32_t i = 0u; i < entries_.size(); ++i) {
            if (pred(entries_[i].key, entries_[i].pipeline)) {
                ++removed;
            } else {
                if (write != i) entries_[write] = entries_[i];
                ++write;
            }
        }
        if (removed == 0u) return 0u;
        entries_.resize(write);
        buckets_.assign(buckets_.size(), kEmpty);
        for (uint32_t i = 0u; i < entries_.size(); ++i) {
            buckets_[FindSlot(entries_[i].key)] = i;
        }
        return removed;
    }

private:
    static constexpr uint32_t kEmpty = UINT32_MAX;
    static constexpr uint64_t kNever = UINT64_MAX;
    struct Entry {
        Key key;
        uint64_t retry_frame;
        uint32_t pipeline;
        uint8_t fail_count = 0u;
    };
    std::vector<Entry> entries_;
    std::vector<uint32_t> buckets_;

    size_t FindSlot(Key key) const {
        uint64_t h = key.vs * 0x9e3779b97f4a7c15ull ^ key.fs * 0xbf58476d1ce4e5b9ull ^ key.state;
        h ^= h >> 33;
        size_t slot = h & (buckets_.size() - 1);
        while (buckets_[slot] != kEmpty && !(entries_[buckets_[slot]].key == key))
            slot = (slot + 1) & (buckets_.size() - 1);
        return slot;
    }
};

} // namespace mariachii::gpu
