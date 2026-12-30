// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include <algorithm>
#include <span>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace mariachii::gpu {

// Ordered guest deltas for a single queue submission. Group consecutive
// addresses with a 64-bit mask. A group of equal writes (e.g. a reset)
// needs no payload. Neither a gap nor an unchanged GPU word is overwritten.
class StorageWrites {
public:
    struct Update {
        size_t host_off;
        uint32_t value, entry_idx, word_idx;
    };

    struct Group {
        size_t host_off;
        uint64_t mask;
        uint32_t entry_idx, word_idx;
        uint32_t base, constant;
    };

    struct Word {
        size_t host_off;
        const uint32_t& value;
        uint32_t entry_idx, word_idx;
    };

    bool empty() const { return groups_.empty(); }
    size_t Bytes() const { return groups_.size()*sizeof(Group) + data_.size()*sizeof(uint32_t); }
    std::vector<Group>& Groups() { return groups_; }
    void clear() {
        groups_.clear();
        data_.clear();
    }

    void Add(Update p) {
        if (!groups_.empty()) {
            auto& g = groups_.back();
            const uint32_t d = p.word_idx - g.word_idx;
            if (p.entry_idx == g.entry_idx && d < 64 && (g.mask >> d) == 0 &&
                p.host_off == g.host_off + 4u*d) {
                if (g.base == kRepeat && g.constant != p.value) {
                    g.base = static_cast<uint32_t>(data_.size());
                    data_.insert(data_.end(), size_t(std::popcount(g.mask)), g.constant);
                }
                if (g.base != kRepeat) data_.push_back(p.value);
                g.mask |= uint64_t{1} << d;
                return;
            }
        }
        groups_.push_back({p.host_off, 1, p.entry_idx, p.word_idx, kRepeat, p.value});
    }

    // The caller joins all workers before merging in submission order.
    void Append(StorageWrites& worker) {
        if (worker.empty()) return;
        if (empty()) {
            groups_.swap(worker.groups_);
            data_.swap(worker.data_);
        } else {
            const uint32_t at = static_cast<uint32_t>(data_.size());
            data_.insert(data_.end(), worker.data_.begin(), worker.data_.end());
            for (Group g : worker.groups_) {
                if (g.base != kRepeat) g.base += at;
                groups_.push_back(g);
            }
        }
        worker.clear();
    }

    template<class F>
    void ForEach(F&& f) const {
        for (const auto& g : groups_) {
            uint32_t src = g.base;
            for (uint64_t bits = g.mask; bits; bits &= bits - 1) {
                const auto bit = static_cast<uint32_t>(std::countr_zero(bits));
                const uint32_t& value = g.base == kRepeat ? g.constant : data_[src++];
                f(Word{g.host_off + bit*4u, value, g.entry_idx, g.word_idx + bit});
            }
        }
    }

    // Drop writes superseded by DMA/upload operations, retaining the order of
    // the survivors. Reading a group by value permits in-place compaction.
    template<class Remove>
    void EraseIf(Remove&& remove) {
        size_t count = 0, out = 0;
        for (Group g : groups_) {
            const auto first = static_cast<uint32_t>(out);
            uint32_t src = g.base;
            for (uint64_t bits = g.mask; bits; bits &= bits - 1) {
                const auto bit = static_cast<uint32_t>(std::countr_zero(bits));
                if (remove(g.entry_idx, g.word_idx + bit)) {
                    g.mask &= ~(uint64_t{1} << bit);
                } else if (g.base != kRepeat) {
                    data_[out++] = data_[src];
                }
                ++src;
            }
            if (g.mask) {
                if (g.base != kRepeat) g.base = first;
                groups_[count++] = g;
            }
        }
        groups_.resize(count);
        data_.resize(out);
    }

    // Vulkan's 64 KiB limit applies per update, never to the whole frame.
    template<class F>
    void Emit(std::span<uint32_t, 16384> batch, F&& issue) const {
        size_t base = 0, n = 0;
        bool same = true;
        auto flush = [&] {
            if (n) issue(base, batch.data(), n, same);
            n = 0;
            same = true;
        };
        ForEach([&](const Word& p) {
            if (n && (p.host_off != base + n*4 || n == batch.size())) flush();
            if (n == 0) base = p.host_off;
            else if (batch[0] != p.value) same = false;
            batch[n++] = p.value;
        });
        flush();
    }
private:
    static constexpr uint32_t kRepeat = UINT32_MAX;
    std::vector<Group> groups_;
    std::vector<uint32_t> data_;
};

} // namespace mariachii::gpu
