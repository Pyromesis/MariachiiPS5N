// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace mariachii::gpu {

// The list is ordered by time. A first match can move a binding into a
// later range, including a size-only extension at the same address.
template<class Moves>
class StorageRelocations {
public:
    explicit StorageRelocations(const Moves& moves) : moves_(moves) {
        for (const auto& m : moves) {
            if (!m.old_sz) continue;
            const uint64_t first = m.old_hva >> 12;
            const uint64_t last = (m.old_hva + (m.old_sz - 1u)) >> 12;
            if (last - first >= 511u) {
                std::fill_n(pages_, 8u, UINT64_MAX);
                break;
            }
            for (uint64_t p = first; p <= last; ++p) {
                pages_[(p >> 6) & 7u] |= 1ull << (p & 63u);
            }
        }
    }

    void operator()(uint64_t& address, uint32_t& size) const {
        const uint64_t page = address >> 12;
        if (!(pages_[(page >> 6) & 7u] & (1ull << (page & 63u)))) return;
        for (const auto& m : moves_) {
            const uint64_t offset = address - m.old_hva;
            if (offset >= m.old_sz) continue;
            address = m.new_hva + offset;
            if (offset < m.new_sz) size = std::max(size, m.new_sz - static_cast<uint32_t>(offset));
        }
    }

private:
    const Moves& moves_;
    uint64_t pages_[8]{};
};

// A view that straddles two allocations connects both owners, including
// any views crossing the far end. Only combine fully shadowed byte ranges.
// Guest GPU addresses are 40-bit. Work in offsets to avoid end wrap.
struct StorageSpan {
    static constexpr uint32_t kMaxShadow = 512u * 1024u;
    uint64_t base;
    uint32_t bytes;

    // The index contains nonempty ranges sorted by start. An extension
    // between neighbours changes only this owner's prefix maximum.
    template<class Ranges>
    size_t IsolatedGrowthIndex(const Ranges& ranges, uint32_t owner, uint32_t old_bytes) const {
        const size_t miss = ranges.size();
        if (!old_bytes || bytes <= old_bytes || base > UINT64_MAX - bytes) return miss;
        const auto it = std::lower_bound(ranges.begin(), ranges.end(), base,
            [](const auto& r, uint64_t address) { return r.gva < address; });
        if (it == ranges.end() || it->gva != base || it->entry_idx != owner ||
            it->end != base + old_bytes) return miss;
        if (it != ranges.begin() && (it - 1)->prefix_max_end > base) return miss;
        if (it + 1 != ranges.end() && (it + 1)->gva < base + bytes) return miss;
        return static_cast<size_t>(it - ranges.begin());
    }

    // A grow or a new encompassing writer can retire a contiguous set
    // of owners. Validate the entire slice before changing the index.
    template<class Ranges, class Retired>
    static bool ReplaceOwners(Ranges& ranges, const typename Ranges::value_type& replacement,
                              size_t removed, bool growing, Retired retired) {
        if (replacement.end <= replacement.gva || !replacement.hva) return false;
        auto first = std::lower_bound(ranges.begin(), ranges.end(), replacement.gva,
            [](const auto& r, uint64_t va) { return r.gva < va; });
        auto next = first;
        if (growing) {
            if (next == ranges.end() || next->gva != replacement.gva ||
                next->entry_idx != replacement.entry_idx || next->end > replacement.end) return false;
            ++next;
        } else if (!removed) {
            return false;
        }
        for (size_t i = 0; i < removed; ++i, ++next) {
            if (next == ranges.end() || next->gva >= replacement.end || next->end > replacement.end ||
                next->entry_idx == replacement.entry_idx || !retired(next->entry_idx)) return false;
        }
        if (next != ranges.end() && next->gva < replacement.end) return false;
        // No removed end extends beyond the new end. A later unchanged
        // prefix maximum therefore proves the entire suffix still valid.
        const size_t pos = static_cast<size_t>(first - ranges.begin());
        ranges.erase(first + 1, next);
        ranges[pos] = replacement;
        uint64_t high = pos ? ranges[pos - 1].prefix_max_end : 0u;
        for (size_t i = pos; i < ranges.size(); ++i) {
            high = std::max(high, ranges[i].end);
            if (i != pos && ranges[i].prefix_max_end == high) break;
            ranges[i].prefix_max_end = high;
        }
        return true;
    }

    template<class Indices, class Entries>
    bool Expand(const Indices& indices, const Entries& entries) {
        if (!bytes || bytes > kMaxShadow) return false;
        uint32_t end = bytes;
        uint32_t previous;
        do {
            previous = end;
            for (const auto index : indices) {
                if (index >= entries.size()) continue;
                const auto& other = entries[index];
                if (!other.gpu_written || !other.host_va[0] || !other.size) continue;
                if (other.guest_va < base) {
                    // A different allocation already covers the proposed start.
                    if (base - other.guest_va < other.size) return false;
                    continue;
                }
                const auto off = other.guest_va - base;
                if (off >= end) continue;
                if (other.size > kMaxShadow - off) return false;
                const auto next = static_cast<uint32_t>(off) + other.size;
                if (end < next) end = next;
            }
        } while (previous != end);
        bytes = end;
        return true;
    }
};

} // namespace mariachii::gpu
