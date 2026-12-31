// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only


#include "kernel/microkernel_internal.h"
#include "gpu/parallel_recorder.h"
#include "platform/ps5/log.h"

#include <cstdio>
#include <cstring>

namespace mariachii::kernel {

namespace {
inline size_t TrackedSlotFor(uint64_t unit_va, size_t mask) {
    return static_cast<size_t>(((unit_va >> 16) * 0x9e3779b97f4a7c15ull) >> 47) & mask;
}
} // namespace

bool Microkernel::EnsureFastmemRangeMappedLocked(uint64_t va, size_t size, bool zero_if_already) {
    if (!guest_mem_ || !tracked_unit_vas_ || va == 0 || size == 0 || va + size < va) return false;
    constexpr uint64_t kU = memory::kUnitSize;
    const uint64_t end_va = va + size;
    const uint64_t start_u = va & ~(kU - 1);
    const uint64_t end_u = (end_va + kU - 1) & ~(kU - 1);
    constexpr size_t kMask = kTrackedTableSize - 1;
    for (uint64_t cur = start_u; cur < end_u; cur += kU) {
        const uint64_t seg_lo = (va > cur) ? va : cur;
        const uint64_t seg_hi = (end_va < cur + kU) ? end_va : (cur + kU);
        const size_t seg_len = static_cast<size_t>(seg_hi - seg_lo);
        size_t idx = TrackedSlotFor(cur, kMask);
        bool already = false;
        while (tracked_unit_vas_[idx] != 0) {
            if (tracked_unit_vas_[idx] == cur) {
                already = true;
                break;
            }
            idx = (idx + 1) & kMask;
        }
        if (already) {
            const size_t uid = static_cast<size_t>(tracked_unit_ids_[idx] & ~kTrackedAliasBit);
            if (!guest_mem_->MapFastmemUnit(cur, uid)) {
                return false;
            }
            if (zero_if_already) {
                std::memset(fastmem_base_ + seg_lo, 0, seg_len);
                cpu::MarkGuestDirtyPages(ActiveDirtyPages(), seg_lo, seg_len);
            }
            continue;
        }
        // If this 64 KiB unit is already backed by a live lazy range (e.g. a 4 KiB-aligned
        // edge shared with a retained tail of an unmapped SVC 0x2c range), reuse that lazy
        // unit and zero only the newly mapped subrange so live neighbor sub-pages stay intact.
        if (FindLazyAliasSourceLocked(cur, kU, nullptr)) {
            if (!guest_mem_->EnsureFastmemRangeResident(cur, kU)) {
                return false;
            }
            std::memset(fastmem_base_ + seg_lo, 0, seg_len);
            cpu::MarkGuestDirtyPages(ActiveDirtyPages(), seg_lo, seg_len);
            continue;
        }
        // Reuse a unit given back by Unmap*, else take a fresh one. Never run past kHeapFirstUnit:
        // those units back the lazy heap, so handing them out here would alias heap memory.
        size_t unit_id;
        if (phys_free_count_ > 0) {
            unit_id = phys_free_units_[--phys_free_count_];
        } else if (phys_next_unit_ < kHeapFirstUnit) {
            unit_id = phys_next_unit_++;
        } else if (!lazy_phys_free_.empty()) {
            auto& back = lazy_phys_free_.back();
            unit_id = back.first_unit + back.count - 1u;
            if (--back.count == 0u) lazy_phys_free_.pop_back();
        } else {
            static std::atomic<bool> logged_full{false};
            if (!logged_full.exchange(true, std::memory_order_relaxed)) {
                const size_t phys_cap = (kHeapFirstUnit > phys_first_unit_) ? (kHeapFirstUnit - phys_first_unit_) : 0u;
                platform::Log("kernel: map FAIL | all %zu phys units in use (%zu MiB), va=0x%llx size=0x%zx",
                              phys_cap, (phys_cap * memory::kUnitSize) >> 20,
                              static_cast<unsigned long long>(va), size);
            }
            return false;
        }
        if (!guest_mem_->EnsureWarm(unit_id) || !guest_mem_->MapFastmemUnit(cur, unit_id)) {
            if (phys_free_count_ < kPhysUnitCount) {
                phys_free_units_[phys_free_count_++] = static_cast<uint32_t>(unit_id); // not mapped anywhere
            }
            return false;
        }
        std::memset(fastmem_base_ + cur, 0, memory::kUnitSize); // fresh and reused units both start zeroed
        cpu::MarkGuestDirtyPages(ActiveDirtyPages(), cur, memory::kUnitSize);
        if (tracked_unit_count_ < kTrackedTableSize - 1024) {
            tracked_unit_vas_[idx] = cur;
            tracked_unit_ids_[idx] = static_cast<uint32_t>(unit_id);
            ++tracked_unit_count_;
        }
    }
    return true;
}

bool Microkernel::EnsureFastmemRangeMapped(uint64_t va, size_t size, bool zero_if_already) {
    pthread_mutex_lock(&mem_mtx_);
    const bool ok = EnsureFastmemRangeMappedLocked(va, size, zero_if_already);
    pthread_mutex_unlock(&mem_mtx_);
    return ok;
}

bool Microkernel::FindLazyAliasSourceLocked(uint64_t src, size_t size, size_t* out_first_unit) const {
    constexpr uint64_t kU = memory::kUnitSize;
    if ((src & (kU - 1)) != 0 || (size & (kU - 1)) != 0 || src + size < src) return false;
    const uint64_t heap_bytes = static_cast<uint64_t>(heap_mapped_units_) * kU;
    if (src >= kHeapBaseVa && src + size <= kHeapBaseVa + heap_bytes) {
        if (out_first_unit) {
            *out_first_unit = kHeapFirstUnit + static_cast<size_t>((src - kHeapBaseVa) >> memory::kUnitShift);
        }
        return true;
    }
    for (const auto& r : lazy_phys_ranges_) {
        if (src >= r.va && src + size <= r.va + r.size) {
            if (out_first_unit) {
                *out_first_unit = r.first_unit + static_cast<size_t>((src - r.va) >> memory::kUnitShift);
            }
            return true;
        }
    }
    return false;
}

bool Microkernel::FindAliasSourceUnitLocked(uint64_t unit_va, size_t* out_unit_id) const {
    constexpr uint64_t kU = memory::kUnitSize;
    if ((unit_va & (kU - 1)) != 0 || unit_va + kU < unit_va) return false;
    const uint64_t heap_bytes = static_cast<uint64_t>(heap_mapped_units_) * kU;
    if (unit_va >= kHeapBaseVa && unit_va + kU <= kHeapBaseVa + heap_bytes) {
        if (out_unit_id) {
            *out_unit_id = kHeapFirstUnit + static_cast<size_t>((unit_va - kHeapBaseVa) >> memory::kUnitShift);
        }
        return true;
    }
    for (const auto& r : lazy_phys_ranges_) {
        if (unit_va >= r.va && unit_va + kU <= r.va + r.size) {
            if (out_unit_id) {
                *out_unit_id = r.first_unit + static_cast<size_t>((unit_va - r.va) >> memory::kUnitShift);
            }
            return true;
        }
    }
    if (tracked_unit_vas_ != nullptr) {
        constexpr size_t kMask = kTrackedTableSize - 1;
        size_t idx = TrackedSlotFor(unit_va, kMask);
        while (tracked_unit_vas_[idx] != 0) {
            if (tracked_unit_vas_[idx] == unit_va) {
                if (out_unit_id) {
                    *out_unit_id = static_cast<size_t>(tracked_unit_ids_[idx] & ~kTrackedAliasBit);
                }
                return true;
            }
            idx = (idx + 1) & kMask;
        }
    }
    return false;
}

bool Microkernel::CanAliasRangeLocked(uint64_t src, size_t size) const {
    constexpr uint64_t kU = memory::kUnitSize;
    if (size == 0 || (src & (kU - 1)) != 0 || (size & (kU - 1)) != 0 || src + size < src) return false;
    if (FindLazyAliasSourceLocked(src, size, nullptr)) return true;
    for (uint64_t off = 0; off < size; off += kU) {
        if (!FindAliasSourceUnitLocked(src + off, nullptr)) return false;
    }
    return true;
}

bool Microkernel::MapLazyPhysicalRangeLocked(uint64_t va, size_t size, bool* out_slots_full,
                                             bool* out_limit_reached) {
    if (out_slots_full) *out_slots_full = false;
    if (out_limit_reached) *out_limit_reached = false;
    if (!guest_mem_ || va == 0 || size == 0 || va + size < va || va + size > memory::kFastmemSize) return false;
    constexpr uint64_t kU = memory::kUnitSize;
    if ((va & (kU - 1)) != 0 || (size & (kU - 1)) != 0) return false;
    const size_t num_units = size >> memory::kUnitShift;
    if (HasOverlappingRegionLocked(va, size)) {
        return false;
    }
    // Never create an overlapping lazy range if a prior partial 4 KiB unmap kept a neighbor unit in lazy_phys_ranges_.
    for (const auto& r : lazy_phys_ranges_) {
        if (va < r.va + r.size && va + size > r.va) {
            return false;
        }
    }
    if (tracked_unit_count_ > 0) {
        ReleaseFastmemRangeLocked(va, size);
    }
    size_t coalesce_idx = SIZE_MAX;
    size_t first_unit = 0;
    bool from_free = false;
    size_t free_idx = 0;
    // Prefer forward-coalescing onto an existing lazy range whose backing units extend contiguously,
    // so contiguous small-chunk svcMapPhysicalMemory loops stay in 1 lazy slot with 0 eager DM.
    for (size_t i = 0; i < lazy_phys_ranges_.size(); ++i) {
        const auto& r = lazy_phys_ranges_[i];
        if (r.va + r.size != va) continue;
        const size_t tail_unit = r.first_unit + static_cast<size_t>(r.size >> memory::kUnitShift);
        if (tail_unit == phys_next_unit_ && phys_next_unit_ + num_units <= kHeapFirstUnit) {
            coalesce_idx = i;
            first_unit = tail_unit;
            break;
        }
        for (size_t fi = 0; fi < lazy_phys_free_.size(); ++fi) {
            if (lazy_phys_free_[fi].first_unit == tail_unit && lazy_phys_free_[fi].count >= num_units) {
                coalesce_idx = i;
                first_unit = tail_unit;
                from_free = true;
                free_idx = fi;
                break;
            }
        }
        if (coalesce_idx != SIZE_MAX) break;
    }
    if (coalesce_idx == SIZE_MAX) {
        for (size_t i = 0; i < lazy_phys_free_.size(); ++i) {
            if (lazy_phys_free_[i].count >= num_units) {
                first_unit = lazy_phys_free_[i].first_unit;
                from_free = true;
                free_idx = i;
                break;
            }
        }
        if (!from_free) {
            if (phys_next_unit_ + num_units > kHeapFirstUnit) {
                if (out_limit_reached) *out_limit_reached = true;
                platform::Log("kernel: MapPhysicalMemory lazy FAIL | out of backing units (req=%zu avail=%zu) va=0x%llx sz=%.1f MiB",
                              num_units, (phys_next_unit_ < kHeapFirstUnit) ? (kHeapFirstUnit - phys_next_unit_) : 0u,
                              static_cast<unsigned long long>(va), static_cast<double>(size) / (1024.0 * 1024.0));
                return false;
            }
            first_unit = phys_next_unit_;
        }
    }
    if (!guest_mem_->AddLazyFastmemRange(va, size, first_unit)) {
        if (out_slots_full) *out_slots_full = true;
        platform::Log("kernel: MapPhysicalMemory lazy FAIL | AddLazyFastmemRange slots full va=0x%llx sz=%.1f MiB",
                      static_cast<unsigned long long>(va), static_cast<double>(size) / (1024.0 * 1024.0));
        return false;
    }
    if (!InsertMemoryRegionLocked(va, size, 5, 3)) {
        (void)guest_mem_->RemoveLazyFastmemSubrange(va, size);
        return false;
    }
    if (from_free) {
        if (lazy_phys_free_[free_idx].count == num_units) {
            lazy_phys_free_.erase(lazy_phys_free_.begin() + static_cast<ptrdiff_t>(free_idx));
        } else {
            lazy_phys_free_[free_idx].first_unit += num_units;
            lazy_phys_free_[free_idx].count -= num_units;
        }
    } else {
        phys_next_unit_ += num_units;
    }
    uint64_t log_base = va;
    uint64_t log_size = size;
    bool should_log = true;
    if (coalesce_idx != SIZE_MAX) {
        const uint64_t prev_sz = lazy_phys_ranges_[coalesce_idx].size;
        lazy_phys_ranges_[coalesce_idx].size += size;
        log_base = lazy_phys_ranges_[coalesce_idx].va;
        log_size = lazy_phys_ranges_[coalesce_idx].size;
        // Log coalesced growth only on 512 MiB milestones to avoid spamming tight 1 MiB mapping loops.
        should_log = (prev_sz >> 29) != (log_size >> 29);
    } else {
        lazy_phys_ranges_.push_back({va, size, first_unit});
    }
    lazy_phys_mapped_units_ += num_units;
    if (should_log) {
        platform::Log("kernel: MapPhysicalMemory(%.1f MiB) -> 0x%llx (lazy touch-on-demand, units=[%zu..%zu)%s)",
                      static_cast<double>(log_size) / (1024.0 * 1024.0),
                      static_cast<unsigned long long>(log_base),
                      (coalesce_idx != SIZE_MAX) ? (first_unit + num_units - static_cast<size_t>(log_size >> memory::kUnitShift)) : first_unit,
                      first_unit + num_units,
                      (coalesce_idx != SIZE_MAX) ? " coalesced" : "");
    }
    return true;
}

bool Microkernel::MapLazyPhysicalRange(uint64_t va, size_t size, bool* out_slots_full,
                                       bool* out_limit_reached) {
    pthread_mutex_lock(&mem_mtx_);
    const bool ok = MapLazyPhysicalRangeLocked(va, size, out_slots_full, out_limit_reached);
    pthread_mutex_unlock(&mem_mtx_);
    return ok;
}

bool Microkernel::UnmapLazyPhysicalRangeLocked(uint64_t va, size_t size) {
    if (!guest_mem_ || va == 0 || size == 0 || va + size < va) return false;
    constexpr uint64_t kU = memory::kUnitSize;
    const uint64_t unmap_end = va + size;
    bool unmapped_any = false;
    // Collect maximal 64 KiB runs inside each overlapping lazy range that have NO remaining
    // live mem_regions_ overlap (guaranteeing mem_regions_ and lazy_ranges_ never diverge).
    struct FreeSub {
        uint64_t sub_va = 0;
        uint64_t sub_end = 0;
    };
    std::vector<FreeSub> subs;
    for (size_t i = 0; i < lazy_phys_ranges_.size(); ) {
        const LazyPhysRange r = lazy_phys_ranges_[i];
        const uint64_t rend = r.va + r.size;
        if (unmap_end <= r.va || va >= rend) {
            ++i;
            continue;
        }
        const uint64_t scan_lo = std::max(r.va, va & ~(kU - 1));
        const uint64_t scan_hi = std::min(rend, (unmap_end + kU - 1) & ~(kU - 1));
        subs.clear();
        uint64_t run_lo = 0;
        for (uint64_t u = scan_lo; u < scan_hi; u += kU) {
            if (!HasOverlappingRegionLocked(u, kU)) {
                if (run_lo == 0) run_lo = u;
            } else if (run_lo != 0) {
                subs.push_back({run_lo, u});
                run_lo = 0;
            }
        }
        if (run_lo != 0) {
            subs.push_back({run_lo, scan_hi});
        }
        if (subs.empty()) {
            ++i;
            continue;
        }
        // Apply subrange removals to this lazy range from right to left so r.va stays valid
        // for earlier splits, or rebuild surviving fragments cleanly.
        bool any_removed = false;
        std::vector<LazyPhysRange> kept;
        uint64_t cur_va = r.va;
        size_t cur_unit = r.first_unit;
        for (const auto& s : subs) {
            const uint64_t sub_sz = s.sub_end - s.sub_va;
            size_t rel_first = 0;
            size_t rel_count = 0;
            if (!guest_mem_->RemoveLazyFastmemSubrange(s.sub_va, sub_sz, &rel_first, &rel_count)) {
                continue;
            }
            any_removed = true;
            unmapped_any = true;
            if (s.sub_va > cur_va) {
                kept.push_back({cur_va, s.sub_va - cur_va, cur_unit});
            }
            cur_va = s.sub_end;
            cur_unit = r.first_unit + static_cast<size_t>((cur_va - r.va) >> memory::kUnitShift);
            if (rel_count <= lazy_phys_mapped_units_) {
                lazy_phys_mapped_units_ -= rel_count;
            } else {
                lazy_phys_mapped_units_ = 0;
            }
            if (rel_count > 0) {
                // Insert sorted & coalesce adjacent freed backing spans.
                size_t pos = 0;
                while (pos < lazy_phys_free_.size() && lazy_phys_free_[pos].first_unit < rel_first) ++pos;
                lazy_phys_free_.insert(lazy_phys_free_.begin() + static_cast<ptrdiff_t>(pos), {rel_first, rel_count});
                if (pos + 1 < lazy_phys_free_.size() &&
                    lazy_phys_free_[pos].first_unit + lazy_phys_free_[pos].count == lazy_phys_free_[pos + 1].first_unit) {
                    lazy_phys_free_[pos].count += lazy_phys_free_[pos + 1].count;
                    lazy_phys_free_.erase(lazy_phys_free_.begin() + static_cast<ptrdiff_t>(pos + 1));
                }
                if (pos > 0 &&
                    lazy_phys_free_[pos - 1].first_unit + lazy_phys_free_[pos - 1].count == lazy_phys_free_[pos].first_unit) {
                    lazy_phys_free_[pos - 1].count += lazy_phys_free_[pos].count;
                    lazy_phys_free_.erase(lazy_phys_free_.begin() + static_cast<ptrdiff_t>(pos));
                }
                while (!lazy_phys_free_.empty() &&
                       lazy_phys_free_.back().first_unit + lazy_phys_free_.back().count == phys_next_unit_) {
                    phys_next_unit_ = lazy_phys_free_.back().first_unit;
                    lazy_phys_free_.pop_back();
                }
            }
        }
        if (!any_removed) {
            ++i;
            continue;
        }
        if (cur_va < rend) {
            kept.push_back({cur_va, rend - cur_va, cur_unit});
        }
        if (kept.empty()) {
            lazy_phys_ranges_.erase(lazy_phys_ranges_.begin() + static_cast<ptrdiff_t>(i));
        } else {
            lazy_phys_ranges_[i] = kept[0];
            for (size_t k = 1; k < kept.size(); ++k) {
                lazy_phys_ranges_.push_back(kept[k]);
            }
            ++i;
        }
    }
    return unmapped_any;
}

bool Microkernel::AliasHeapRangeToFastmem(uint64_t dst, uint64_t src, size_t size) {
    if (!guest_mem_ || !tracked_unit_vas_ || dst == 0 || src == 0 || size == 0) return false;
    constexpr uint64_t kU = memory::kUnitSize;
    if ((dst & (kU - 1)) != 0 || (src & (kU - 1)) != 0 || (size & (kU - 1)) != 0) return false;
    pthread_mutex_lock(&mem_mtx_);
    size_t src_first_unit = 0;
    const bool contiguous_lazy = FindLazyAliasSourceLocked(src, size, &src_first_unit);
    if (!contiguous_lazy && !CanAliasRangeLocked(src, size)) {
        pthread_mutex_unlock(&mem_mtx_);
        return false;
    }
    constexpr size_t kMask = kTrackedTableSize - 1;
    uint64_t mapped_off = 0;
    for (uint64_t off = 0; off < size; off += kU) {
        const uint64_t cur_dst = dst + off;
        const uint64_t cur_src = src + off;
        size_t unit_id = 0;
        if (contiguous_lazy) {
            unit_id = src_first_unit + static_cast<size_t>(off >> memory::kUnitShift);
        } else if (!FindAliasSourceUnitLocked(cur_src, &unit_id)) {
            pthread_mutex_unlock(&mem_mtx_);
            return false;
        }
        if (!guest_mem_->PinAndAliasUnit(unit_id, cur_src, cur_dst)) {
            if (mapped_off > 0) {
                // Roll back units already pinned and mapped by this call before failing.
                (void)guest_mem_->ReserveFastmemRange(dst, static_cast<size_t>(mapped_off));
                for (uint64_t roff = 0; roff < mapped_off; roff += kU) {
                    const uint64_t rdst = dst + roff;
                    size_t ridx = TrackedSlotFor(rdst, kMask);
                    while (tracked_unit_vas_[ridx] != 0 && tracked_unit_vas_[ridx] != rdst) {
                        ridx = (ridx + 1) & kMask;
                    }
                    if (tracked_unit_vas_[ridx] == rdst) {
                        const uint32_t raw_ruid = tracked_unit_ids_[ridx];
                        if ((raw_ruid & kTrackedAliasBit) != 0u) guest_mem_->UnpinUnit(raw_ruid & ~kTrackedAliasBit);
                        size_t hole = ridx;
                        size_t j = ridx;
                        for (;;) {
                            j = (j + 1) & kMask;
                            if (tracked_unit_vas_[j] == 0) break;
                            const size_t home = TrackedSlotFor(tracked_unit_vas_[j], kMask);
                            const bool stays = (hole <= j) ? (hole < home && home <= j) : (hole < home || home <= j);
                            if (!stays) {
                                tracked_unit_vas_[hole] = tracked_unit_vas_[j];
                                tracked_unit_ids_[hole] = tracked_unit_ids_[j];
                                hole = j;
                            }
                        }
                        tracked_unit_vas_[hole] = 0;
                        tracked_unit_ids_[hole] = 0;
                        --tracked_unit_count_;
                    }
                }
            }
            pthread_mutex_unlock(&mem_mtx_);
            return false;
        }
        size_t idx = TrackedSlotFor(cur_dst, kMask);
        bool exists = false;
        while (tracked_unit_vas_[idx] != 0) {
            if (tracked_unit_vas_[idx] == cur_dst) {
                const uint32_t old_raw = tracked_unit_ids_[idx];
                tracked_unit_ids_[idx] = static_cast<uint32_t>(unit_id) | kTrackedAliasBit;
                if ((old_raw & kTrackedAliasBit) != 0u) {
                    guest_mem_->UnpinUnit(old_raw & ~kTrackedAliasBit);
                } else if (old_raw >= phys_first_unit_ && old_raw < kHeapFirstUnit && phys_free_count_ < kPhysUnitCount) {
                    phys_free_units_[phys_free_count_++] = old_raw;
                }
                exists = true;
                break;
            }
            idx = (idx + 1) & kMask;
        }
        if (!exists && tracked_unit_count_ < kTrackedTableSize - 1024) {
            tracked_unit_vas_[idx] = cur_dst;
            tracked_unit_ids_[idx] = static_cast<uint32_t>(unit_id) | kTrackedAliasBit;
            ++tracked_unit_count_;
        }
        mapped_off += kU;
    }
    pthread_mutex_unlock(&mem_mtx_);
    return true;
}

bool Microkernel::IsHeapAliasedVa(uint64_t va) {
    if (!tracked_unit_vas_ || va == 0) return false;
    const uint64_t u_va = va & ~(static_cast<uint64_t>(memory::kUnitSize) - 1);
    pthread_mutex_lock(&mem_mtx_);
    constexpr size_t kMask = kTrackedTableSize - 1;
    size_t idx = TrackedSlotFor(u_va, kMask);
    bool aliased = false;
    while (tracked_unit_vas_[idx] != 0) {
        if (tracked_unit_vas_[idx] == u_va) {
            aliased = ((tracked_unit_ids_[idx] & kTrackedAliasBit) != 0u);
            break;
        }
        idx = (idx + 1) & kMask;
    }
    pthread_mutex_unlock(&mem_mtx_);
    return aliased;
}

bool Microkernel::HasOverlappingRegionLocked(uint64_t va, uint64_t size) const {
    if (size == 0 || mem_regions_.empty()) return false;
    const uint64_t end = va + size;
    if (end < va) return true;
    size_t lo = 0;
    size_t hi = mem_regions_.size();
    while (lo < hi) {
        const size_t mid = lo + (hi - lo) / 2;
        if (mem_regions_[mid].base < end) lo = mid + 1;
        else hi = mid;
    }
    if (lo == 0) return false;
    if (mem_regions_disjoint_) {
        const auto& r = mem_regions_[lo - 1];
        return r.base + r.size > va;
    }
    for (size_t i = lo; i > 0; --i) {
        const auto& r = mem_regions_[i - 1];
        if (r.base + r.size > va) return true;
    }
    return false;
}

bool Microkernel::IsRangeCoveredByTypeLocked(uint64_t va, uint64_t size, uint32_t expected_type) const {
    if (size == 0 || va + size < va || mem_regions_.empty()) return false;
    uint64_t cursor = va;
    const uint64_t end = va + size;
    size_t start_idx = 0;
    if (mem_regions_disjoint_) {
        size_t lo = 0;
        size_t hi = mem_regions_.size();
        while (lo < hi) {
            const size_t mid = lo + (hi - lo) / 2;
            if (mem_regions_[mid].base <= va) lo = mid + 1;
            else hi = mid;
        }
        start_idx = (lo > 0 && mem_regions_[lo - 1].base + mem_regions_[lo - 1].size > va) ? (lo - 1) : lo;
    }
    for (size_t i = start_idx; i < mem_regions_.size() && cursor < end; ++i) {
        const auto& r = mem_regions_[i];
        if (r.base + r.size <= cursor) continue;
        if (r.base > cursor) return false;
        if (r.type != expected_type) return false;
        const uint64_t r_end = r.base + r.size;
        cursor = (r_end < end) ? r_end : end;
    }
    return cursor == end;
}

bool Microkernel::RemoveMemoryRegionRangeLocked(uint64_t va, uint64_t size, uint32_t expected_type) {
    if (!IsRangeCoveredByTypeLocked(va, size, expected_type)) return false;
    const uint64_t end = va + size;
    size_t i = 0;
    if (mem_regions_disjoint_) {
        size_t lo = 0;
        size_t hi = mem_regions_.size();
        while (lo < hi) {
            const size_t mid = lo + (hi - lo) / 2;
            if (mem_regions_[mid].base <= va) lo = mid + 1;
            else hi = mid;
        }
        i = (lo > 0 && mem_regions_[lo - 1].base + mem_regions_[lo - 1].size > va) ? (lo - 1) : lo;
    }
    size_t erase_first = mem_regions_.size();
    size_t erase_last = mem_regions_.size();
    while (i < mem_regions_.size()) {
        auto& r = mem_regions_[i];
        if (r.base >= end) break;
        const uint64_t r_end = r.base + r.size;
        if (r_end <= va) {
            ++i;
            continue;
        }
        if (va <= r.base && end >= r_end) {
            if (erase_first == mem_regions_.size()) erase_first = i;
            erase_last = i + 1;
            ++i;
        } else if (va <= r.base && end < r_end) {
            r.base = end;
            r.size = r_end - end;
            break;
        } else if (va > r.base && end >= r_end) {
            r.size = va - r.base;
            ++i;
        } else {
            // Split interior unmap into [r.base, va) and [end, r_end).
            if (mem_regions_.size() >= kMaxMemRegions) return false;
            const GuestMemoryRegion right{end, r_end - end, r.type, r.perm};
            r.size = va - r.base;
            mem_regions_.insert(mem_regions_.begin() + static_cast<ptrdiff_t>(i + 1), right);
            break;
        }
    }
    if (erase_first < erase_last) {
        mem_regions_.erase(mem_regions_.begin() + static_cast<ptrdiff_t>(erase_first),
                           mem_regions_.begin() + static_cast<ptrdiff_t>(erase_last));
    }
    if (!mem_attr_spans_.empty()) UpdateSpanLocked(mem_attr_spans_, va, size, UINT32_MAX, 0);
    if (!mem_perm_spans_.empty()) UpdateSpanLocked(mem_perm_spans_, va, size, UINT32_MAX, 0);
    if (!mem_svc80_spans_.empty()) UpdateSpanLocked(mem_svc80_spans_, va, size, UINT32_MAX, 0);
    return true;
}

bool Microkernel::RemoveMemoryRegionsOfTypeInRangeLocked(uint64_t va, uint64_t size, uint32_t expected_type) {
    if (size == 0 || va + size < va || mem_regions_.empty()) return false;
    const uint64_t end = va + size;
    size_t i = 0;
    if (mem_regions_disjoint_) {
        size_t lo = 0;
        size_t hi = mem_regions_.size();
        while (lo < hi) {
            const size_t mid = lo + (hi - lo) / 2;
            if (mem_regions_[mid].base <= va) lo = mid + 1;
            else hi = mid;
        }
        i = (lo > 0 && mem_regions_[lo - 1].base + mem_regions_[lo - 1].size > va) ? (lo - 1) : lo;
    }
    bool removed_any = false;
    while (i < mem_regions_.size()) {
        auto& r = mem_regions_[i];
        if (r.base >= end) break;
        const uint64_t r_end = r.base + r.size;
        if (r_end <= va || r.type != expected_type) {
            ++i;
            continue;
        }
        const uint64_t cut_lo = (va > r.base) ? va : r.base;
        const uint64_t cut_hi = (end < r_end) ? end : r_end;
        removed_any = true;
        if (cut_lo <= r.base && cut_hi >= r_end) {
            mem_regions_.erase(mem_regions_.begin() + static_cast<ptrdiff_t>(i));
        } else if (cut_lo <= r.base && cut_hi < r_end) {
            r.base = cut_hi;
            r.size = r_end - cut_hi;
            ++i;
        } else if (cut_lo > r.base && cut_hi >= r_end) {
            r.size = cut_lo - r.base;
            ++i;
        } else {
            if (mem_regions_.size() >= kMaxMemRegions) break;
            const GuestMemoryRegion right{cut_hi, r_end - cut_hi, r.type, r.perm};
            r.size = cut_lo - r.base;
            mem_regions_.insert(mem_regions_.begin() + static_cast<ptrdiff_t>(i + 1), right);
            i += 2;
        }
        if (!mem_attr_spans_.empty()) UpdateSpanLocked(mem_attr_spans_, cut_lo, cut_hi - cut_lo, UINT32_MAX, 0);
        if (!mem_perm_spans_.empty()) UpdateSpanLocked(mem_perm_spans_, cut_lo, cut_hi - cut_lo, UINT32_MAX, 0);
        if (!mem_svc80_spans_.empty()) UpdateSpanLocked(mem_svc80_spans_, cut_lo, cut_hi - cut_lo, UINT32_MAX, 0);
    }
    return removed_any;
}

void Microkernel::UpdateSpanLocked(std::vector<GuestMemoryAttrSpan>& spans, uint64_t addr, uint64_t size,
                                   uint32_t mask, uint32_t val) {
    if (size == 0 || addr + size <= addr) return;
    const uint64_t end = addr + size;
    std::vector<GuestMemoryAttrSpan> next;
    next.reserve(spans.size() + 3u);
    auto push_span = [&](uint64_t b, uint64_t s, uint32_t a) {
        if (s == 0 || a == 0u) return;
        if (!next.empty() && next.back().base + next.back().size == b && next.back().attr == a) {
            next.back().size += s;
        } else {
            next.push_back({b, s, a});
        }
    };
    uint64_t cur = addr;
    for (const auto& sp : spans) {
        const uint64_t sp_end = sp.base + sp.size;
        if (sp_end <= addr) {
            push_span(sp.base, sp.size, sp.attr);
            continue;
        }
        if (sp.base >= end) {
            if (cur < end) {
                push_span(cur, end - cur, val & mask);
                cur = end;
            }
            push_span(sp.base, sp.size, sp.attr);
            continue;
        }
        if (sp.base < addr) {
            push_span(sp.base, addr - sp.base, sp.attr);
        }
        const uint64_t ov_start = sp.base > addr ? sp.base : addr;
        const uint64_t ov_end = sp_end < end ? sp_end : end;
        if (cur < ov_start) {
            push_span(cur, ov_start - cur, val & mask);
        }
        push_span(ov_start, ov_end - ov_start, (sp.attr & ~mask) | (val & mask));
        cur = ov_end;
        if (sp_end > end) {
            push_span(end, sp_end - end, sp.attr);
        }
    }
    if (cur < end) {
        push_span(cur, end - cur, val & mask);
    }
    spans.swap(next);
}

void Microkernel::QuerySpanLocked(const std::vector<GuestMemoryAttrSpan>& spans, uint64_t query_addr,
                                  uint64_t* io_base, uint64_t* io_size, uint32_t* out_attr) {
    if (spans.empty() || *io_size == 0) {
        *out_attr = 0u;
        return;
    }
    uint64_t b = *io_base;
    uint64_t e = b + *io_size;
    size_t lo = 0;
    size_t hi = spans.size();
    while (lo < hi) {
        const size_t mid = lo + (hi - lo) / 2;
        if (spans[mid].base <= query_addr) lo = mid + 1;
        else hi = mid;
    }
    if (lo > 0) {
        const auto& left = spans[lo - 1];
        const uint64_t left_end = left.base + left.size;
        if (query_addr < left_end) {
            if (left.base > b) b = left.base;
            if (left_end < e) e = left_end;
            *io_base = b;
            *io_size = (e > b) ? (e - b) : 0ull;
            *out_attr = left.attr;
            return;
        }
        if (left_end > b) b = left_end;
    }
    if (lo < spans.size()) {
        const uint64_t right_base = spans[lo].base;
        if (right_base < e) e = right_base;
    }
    *io_base = b;
    *io_size = (e > b) ? (e - b) : 0ull;
    *out_attr = 0u;
}

void Microkernel::ApplyMemoryAttributeQueryLocked(uint64_t addr, uint64_t* base, uint64_t* size,
                                                  uint32_t* attr, uint32_t* perm) const {
    QuerySpanLocked(mem_attr_spans_, addr, base, size, attr);
    if (!mem_svc80_spans_.empty()) {
        uint32_t svc80 = 0u;
        QuerySpanLocked(mem_svc80_spans_, addr, base, size, &svc80);
        *attr |= (svc80 & 0x20u);
    }
    uint32_t encoded = 0;
    QuerySpanLocked(mem_perm_spans_, addr, base, size, &encoded);
    if (encoded) *perm = encoded - 1u;
}

void Microkernel::QueryCpuMemoryMeta(uint64_t cpu_va, uint8_t* out_perm, uint32_t* out_attr, uint32_t* out_svc80) const {
    if (out_perm) *out_perm = 3u;
    if (out_attr) *out_attr = 0u;
    if (out_svc80) *out_svc80 = 0u;
    if (cpu_va == 0ull || has_mem_meta_spans_.load(std::memory_order_acquire) == 0u) return;
    pthread_mutex_lock(const_cast<pthread_mutex_t*>(&mem_mtx_));
    uint64_t b = cpu_va & ~0xFFFull;
    uint64_t s = 0x1000ull;
    if (out_perm && !mem_perm_spans_.empty()) {
        uint32_t enc = 0u;
        QuerySpanLocked(mem_perm_spans_, cpu_va, &b, &s, &enc);
        if (enc != 0u) *out_perm = static_cast<uint8_t>(enc - 1u);
    }
    if (out_attr && !mem_attr_spans_.empty()) {
        b = cpu_va & ~0xFFFull;
        s = 0x1000ull;
        QuerySpanLocked(mem_attr_spans_, cpu_va, &b, &s, out_attr);
    }
    if (out_svc80 && !mem_svc80_spans_.empty()) {
        b = cpu_va & ~0xFFFull;
        s = 0x1000ull;
        QuerySpanLocked(mem_svc80_spans_, cpu_va, &b, &s, out_svc80);
    }
    pthread_mutex_unlock(const_cast<pthread_mutex_t*>(&mem_mtx_));
}

bool Microkernel::InsertMemoryRegionLocked(uint64_t base, uint64_t size, uint32_t type, uint32_t perm) {
    if (size == 0 || base + size < base) return true;
    uint64_t end = base + size;
    // Sorted by ascending base; coalesce adjacent/overlapping regions with identical (type, perm)
    // matching Horizon KMemoryBlockManager so contiguous svcMapPhysicalMemory slabs stay compact.
    size_t lo = 0;
    size_t hi = mem_regions_.size();
    while (lo < hi) {
        const size_t mid = lo + (hi - lo) / 2;
        if (mem_regions_[mid].base < base) lo = mid + 1;
        else hi = mid;
    }
    size_t merged_idx = lo;
    if (lo > 0) {
        auto& left = mem_regions_[lo - 1];
        const uint64_t left_end = left.base + left.size;
        if (left.type == type && left.perm == perm && left_end >= base) {
            uint64_t merged_end = (left_end > end) ? left_end : end;
            size_t k = lo;
            while (k < mem_regions_.size() && mem_regions_[k].type == type &&
                   mem_regions_[k].perm == perm && mem_regions_[k].base <= merged_end) {
                const uint64_t ke = mem_regions_[k].base + mem_regions_[k].size;
                if (ke > merged_end) merged_end = ke;
                ++k;
            }
            left.size = merged_end - left.base;
            if (k > lo) {
                mem_regions_.erase(mem_regions_.begin() + static_cast<ptrdiff_t>(lo),
                                   mem_regions_.begin() + static_cast<ptrdiff_t>(k));
            }
            merged_idx = lo - 1;
            if (merged_idx + 1 < mem_regions_.size() &&
                mem_regions_[merged_idx].base + mem_regions_[merged_idx].size > mem_regions_[merged_idx + 1].base) {
                mem_regions_disjoint_ = false;
            }
            return true;
        }
    }
    size_t k = lo;
    while (k < mem_regions_.size() && mem_regions_[k].type == type &&
           mem_regions_[k].perm == perm && mem_regions_[k].base <= end) {
        const uint64_t ke = mem_regions_[k].base + mem_regions_[k].size;
        if (ke > end) end = ke;
        ++k;
    }
    if (k > lo) {
        mem_regions_[lo] = {base, end - base, type, perm};
        if (k > lo + 1) {
            mem_regions_.erase(mem_regions_.begin() + static_cast<ptrdiff_t>(lo + 1),
                               mem_regions_.begin() + static_cast<ptrdiff_t>(k));
        }
        merged_idx = lo;
    } else {
        if (mem_regions_.size() >= kMaxMemRegions) return false;
        mem_regions_.insert(mem_regions_.begin() + static_cast<ptrdiff_t>(lo),
                            GuestMemoryRegion{base, size, type, perm});
        merged_idx = lo;
    }
    if ((merged_idx > 0 &&
         mem_regions_[merged_idx - 1].base + mem_regions_[merged_idx - 1].size > mem_regions_[merged_idx].base) ||
        (merged_idx + 1 < mem_regions_.size() &&
         mem_regions_[merged_idx].base + mem_regions_[merged_idx].size > mem_regions_[merged_idx + 1].base)) {
        mem_regions_disjoint_ = false;
    }
    return true;
}

void Microkernel::RemoveHwAliasSubrangeLocked(uint64_t dst, uint64_t size) {
    if (size == 0 || dst + size < dst) return;
    const uint64_t end = dst + size;
    for (size_t ai = 0; ai < hw_alias_count_; ) {
        const HwAliasRange old = hw_aliases_[ai];
        const uint64_t o_end = old.dst + old.size;
        if (o_end <= dst || old.dst >= end) {
            ++ai;
            continue;
        }
        hw_aliases_[ai] = hw_aliases_[--hw_alias_count_];
        if (recorder_ != nullptr) {
            recorder_->RemoveHwAliasRange(old.dst, old.size);
        }
        if (old.dst < dst) {
            const uint64_t lsz = dst - old.dst;
            if (hw_alias_count_ < kMaxHwAliases) {
                hw_aliases_[hw_alias_count_++] = {old.dst, old.src, lsz};
            }
            if (recorder_ != nullptr) {
                recorder_->AddHwAliasRange(old.dst, old.src, lsz);
            }
        }
        if (o_end > end) {
            const uint64_t roff = end - old.dst;
            const uint64_t rsz = o_end - end;
            if (hw_alias_count_ < kMaxHwAliases) {
                hw_aliases_[hw_alias_count_++] = {end, old.src + roff, rsz};
            }
            if (recorder_ != nullptr) {
                recorder_->AddHwAliasRange(end, old.src + roff, rsz);
            }
        }
    }
}

void Microkernel::ReleaseFastmemRangeLocked(uint64_t va, size_t size) {
    if (!tracked_unit_vas_ || va == 0 || size == 0 || va + size < va) return;
    // Check every overlapped 64 KiB unit; per-unit HasOverlappingRegionLocked protects shared sub-pages.
    const uint64_t kU = memory::kUnitSize;
    const uint64_t start_u = va & ~(kU - 1);
    const uint64_t end_u = (va + size + kU - 1) & ~(kU - 1);
    constexpr size_t kMask = kTrackedTableSize - 1;
    uint64_t run_va = 0;
    size_t run_len = 0;
    uint32_t pending_free[512];
    size_t pending_cnt = 0;
    uint32_t pending_unpin[512];
    size_t unpin_cnt = 0;
    auto flush_run = [&]() {
        if (run_len > 0) {
            if (guest_mem_ != nullptr) {
                (void)guest_mem_->ReserveFastmemRange(run_va, run_len);
                // Unpin strictly AFTER the alias VA PTEs have been replaced with reserved entries.
                for (size_t i = 0; i < unpin_cnt; ++i) {
                    guest_mem_->UnpinUnit(pending_unpin[i]);
                }
            }
            for (size_t i = 0; i < pending_cnt; ++i) {
                if (phys_free_count_ < kPhysUnitCount) {
                    phys_free_units_[phys_free_count_++] = pending_free[i];
                }
            }
            run_va = 0;
            run_len = 0;
            pending_cnt = 0;
            unpin_cnt = 0;
        }
    };
    for (uint64_t cur = start_u; cur < end_u; cur += kU) {
        if (HasOverlappingRegionLocked(cur, kU)) {
            flush_run();
            continue;
        }
        size_t idx = TrackedSlotFor(cur, kMask);
        while (tracked_unit_vas_[idx] != 0 && tracked_unit_vas_[idx] != cur) {
            idx = (idx + 1) & kMask;
        }
        if (tracked_unit_vas_[idx] == 0) {
            flush_run();
            continue; // never mapped, or not tracked (table full)
        }
        const uint32_t raw_uid = tracked_unit_ids_[idx];
        if (run_len == 0) {
            run_va = cur;
        } else if (cur != run_va + run_len || pending_cnt >= 512 || unpin_cnt >= 512) {
            flush_run();
            run_va = cur;
        }
        run_len += kU;
        if ((raw_uid & kTrackedAliasBit) != 0u) {
            if (guest_mem_ != nullptr) {
                pending_unpin[unpin_cnt++] = raw_uid & ~kTrackedAliasBit;
            }
        } else if (raw_uid >= phys_first_unit_ && raw_uid < kHeapFirstUnit) {
            pending_free[pending_cnt++] = raw_uid;
        }
        // Backward-shift delete keeps every remaining entry reachable from its home slot.
        size_t hole = idx;
        size_t j = idx;
        for (;;) {
            j = (j + 1) & kMask;
            if (tracked_unit_vas_[j] == 0) break;
            const size_t home = TrackedSlotFor(tracked_unit_vas_[j], kMask);
            const bool stays = (hole <= j) ? (hole < home && home <= j) : (hole < home || home <= j);
            if (!stays) {
                tracked_unit_vas_[hole] = tracked_unit_vas_[j];
                tracked_unit_ids_[hole] = tracked_unit_ids_[j];
                hole = j;
            }
        }
        tracked_unit_vas_[hole] = 0;
        tracked_unit_ids_[hole] = 0;
        --tracked_unit_count_;
    }
    flush_run();
}

void Microkernel::ReleaseFastmemRange(uint64_t va, size_t size) {
    if (!tracked_unit_vas_ || va == 0 || size == 0 || va + size < va) return;
    const uint64_t kU = memory::kUnitSize;
    const uint64_t start_u = (va + kU - 1) & ~(kU - 1);
    const uint64_t end_u = (va + size) & ~(kU - 1);
    if (end_u > start_u) {
        ipc_.OnCpuMemoryUnmap(start_u, end_u - start_u);
    }
    pthread_mutex_lock(&mem_mtx_);
    ReleaseFastmemRangeLocked(va, size);
    pthread_mutex_unlock(&mem_mtx_);
}


void Microkernel::RegisterMemoryRegion(uint64_t base, uint64_t size, uint32_t type, uint32_t perm) {
    if (size == 0) return;
    pthread_mutex_lock(&mem_mtx_);
    if (!InsertMemoryRegionLocked(base, size, type, perm)) {
        static std::atomic<bool> s_logged_regions_full{false};
        if (!s_logged_regions_full.exchange(true, std::memory_order_relaxed)) {
            platform::Log("kernel: RegisterMemoryRegion FAIL | table full (%zu) type=%u perm=%u base=0x%llx sz=0x%llx",
                          kMaxMemRegions, type, perm,
                          static_cast<unsigned long long>(base), static_cast<unsigned long long>(size));
        }
    }
    pthread_mutex_unlock(&mem_mtx_);
}


} // namespace mariachii::kernel
