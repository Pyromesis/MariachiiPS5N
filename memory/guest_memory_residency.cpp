// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only


#include "guest_memory_internal.h"
#include "scene_residency.h"
#include "platform/hot_config.h"
#include "platform/ps5/log.h"

#include <ps5platform/heap.h>
#include <ps5platform/kernel.h>
#include <ps5platform/memory.h>

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <unistd.h>

namespace mariachii::memory {

bool GuestMemory::UpdateGameplayColdBand(uint64_t dm_free_bytes, bool gameplay) {
    if (!gameplay) {
        gameplay_cold_active_.store(false, std::memory_order_relaxed);
        return true;
    }
    bool active = gameplay_cold_active_.load(std::memory_order_relaxed);
    if (active) {
        if (dm_free_bytes > kGameplayColdExitWater) active = false;
    } else {
        if (dm_free_bytes < kGameplayColdEnterWater) active = true;
    }
    gameplay_cold_active_.store(active, std::memory_order_relaxed);
    return active;
}

bool GuestMemory::IsPrefetchThrottled(uint8_t priority) const {
    if (priority == 0u) return false;
    const uint64_t useful = residency_.prefetch_useful.load(std::memory_order_relaxed);
    const uint64_t wasted = residency_.prefetch_wasted.load(std::memory_order_relaxed);
    const uint64_t total = useful + wasted;
    if (total < 32ull) return false;
    return useful * 2ull < total;
}

bool GuestMemory::ReserveReadAheadFull() const {
    // Allow at most 64 MiB of unconfirmed speculation, including ordinary
    // prefetch. A raw guest load can go unobserved, so err on the low side.
    const auto issued = residency_.prefetch_warmed.load(std::memory_order_relaxed);
    const auto retired = residency_.prefetch_useful.load(std::memory_order_relaxed) +
                         residency_.prefetch_wasted.load(std::memory_order_relaxed);
    return issued > retired && issued - retired >= (64ull << 20) / kUnitSize;
}

void GuestMemory::NoteReserveReturn(size_t unit, uint64_t now_ns, uint64_t epoch) {
    // A burst can revisit a region in a different order from its upload.
    // If demand preempted an earlier hint, retry only after three more
    // distinct demand faults in the same region. Never expand the window.
    // No waiting, retry loop, or slot access on the signal path.
    auto& bucket = reserve_history_[unit / kNeighborhood];
    const uint32_t tick = static_cast<uint32_t>(now_ns >> 20);
    uint64_t old = bucket.load(std::memory_order_relaxed);
    const bool fresh = (old >> 48) == (epoch & 0xffffu) && tick - uint32_t(old >> 16) < 1024u;
    const uint64_t tag = (epoch << 48) | (uint64_t(tick) << 16);
    const uint64_t hit = 1ull << (unit % kNeighborhood);
    const uint64_t next = (fresh ? old : tag) | hit;
    if (next == old || !bucket.compare_exchange_strong(old, next, std::memory_order_relaxed)) return;
    const int hits = __builtin_popcount(unsigned(next & 0xffffu));
    if ((hits != 6 && hits != 9 && hits != 12) || ReserveReadAheadFull()) return;
    PushSignalSafeStrideHint(unit & ~(kNeighborhood - 1), kNeighborhood, true, epoch);
}

void GuestMemory::ContinueReserveStride(size_t u) {
    // Only actual, first-time consumption can renew a run. Neither a
    // speculative mapping nor a second read of it creates another request.
    if (!residency_.reserve_units.load(std::memory_order_relaxed)) return;
    const auto epoch = prefetch_epoch_.load(std::memory_order_relaxed);
    const auto key = (epoch << 32) | u;
    // Renew once in the latter half of an eight-unit group, even when
    // its last page was already warm and cannot signal consumption.
    constexpr uint64_t renewed = 1ull << 31;
    static_assert(kTotalUnits < renewed);
    uint64_t prev = last_prefetch_read_.load(std::memory_order_relaxed);
    const bool sent = ((prev ^ key) & ~(renewed | 7ull)) == 0 && (prev & renewed);
    const bool issue = !sent && (u & 7u) >= 4u && prev == key - 1 && !ReserveReadAheadFull();
    const auto next = key | ((sent || issue) ? renewed : 0);
    if (last_prefetch_read_.compare_exchange_strong(prev, next, std::memory_order_relaxed) && issue)
        PushSignalSafeStrideHint((u | size_t{7}) + 1, 16, true, epoch);
}

void GuestMemory::PushSignalSafeStrideHint(size_t first_unit, uint8_t unit_count, bool reserve_only,
                                          uint64_t epoch) {
    if (!prefetch_enabled_.load(std::memory_order_relaxed) ||
        first_unit >= kTotalUnits || unit_count == 0u) return;
    const uint32_t max_units = HOT_PARAM(prefetch_max_units);
    if (max_units == 0u) return;
    const uint8_t capped = static_cast<uint8_t>(std::min<uint32_t>({unit_count, max_units, 16u}));
    // A cancellation while restoring a page must also invalidate its hint.
    const uint64_t packed =
        (static_cast<uint64_t>(first_unit & 0xFFFFFFull)) |
        (static_cast<uint64_t>(capped) << 24) | (reserve_only ? kReserveStride : 0u) |
        (epoch << 32);
    if (packed == 0ull) return;
    const uint32_t idx = stride_ring_write_.fetch_add(1u, std::memory_order_relaxed) & (kStrideRingCap - 1u);
    stride_ring_[idx].store(packed, std::memory_order_release);
    stride_ring_pending_.fetch_add(1u, std::memory_order_release);
    SignalPrefetch();
}

void GuestMemory::DrainStrideRingLocked() {
    if (stride_ring_pending_.load(std::memory_order_acquire) == 0u) return;
    stride_ring_pending_.store(0u, std::memory_order_relaxed);
    const uint32_t max_units = HOT_PARAM(prefetch_max_units);
    const bool enabled = prefetch_enabled_.load(std::memory_order_acquire) && (max_units > 0u);
    const bool cold = gameplay_cold_active_.load(std::memory_order_relaxed);
    const size_t q_cap = enabled ? std::min<size_t>(kPrefetchQueueCap, max_units) : 0u;
    const size_t span_cap = enabled ? std::min<size_t>(16u, max_units) : 0u;
    const uint64_t cur_epoch = prefetch_epoch_.load(std::memory_order_acquire);
    const uint32_t cur_ep32 = static_cast<uint32_t>(cur_epoch & 0xFFFFFFFFull);
    for (size_t i = 0; i < kStrideRingCap; ++i) {
        const uint64_t packed = stride_ring_[i].exchange(0ull, std::memory_order_acquire);
        if (packed == 0ull) continue;
        const bool reserve_only = (packed & kReserveStride) != 0;
        if (!enabled || (cold && !reserve_only)) continue;
        const size_t u0 = static_cast<size_t>(packed & 0xFFFFFFull);
        const uint16_t cnt = static_cast<uint16_t>((packed >> 24) & 0x7Fu);
        const uint32_t ep32 = static_cast<uint32_t>(packed >> 32);
        if (ep32 != cur_ep32 || u0 >= kTotalUnits || cnt == 0u) {
            residency_.prefetch_cancelled.fetch_add(1u, std::memory_order_relaxed);
            continue;
        }
        if (IsPrefetchThrottled(2u)) {
            residency_.prefetch_throttled.fetch_add(1u, std::memory_order_relaxed);
            continue;
        }
        const size_t max_cnt = std::min<size_t>(cnt, std::min<size_t>(span_cap, kTotalUnits - u0));
        // Coalesce into prefetch_q_ (caller holds prefetch_mtx_).
        bool merged = false;
        const size_t u_end = u0 + max_cnt;
        for (size_t q = 0; q < prefetch_q_count_; ++q) {
            auto& qr = prefetch_q_[q];
            if (qr.epoch != cur_epoch || bool(qr.flags & PrefetchRequest::kReserveOnly) != reserve_only) continue;
            const size_t q_end = qr.unit_begin + qr.unit_count;
            if (u0 <= q_end && qr.unit_begin <= u_end) {
                const size_t lo = std::min(u0, qr.unit_begin);
                const size_t hi = std::max(u_end, q_end);
                if (hi - lo > span_cap) continue;
                qr.unit_begin = lo;
                qr.unit_count = static_cast<uint16_t>(hi - lo);
                residency_.prefetch_coalesced.fetch_add(1u, std::memory_order_relaxed);
                merged = true;
                break;
            }
        }
        if (!merged && prefetch_q_count_ < q_cap) {
            const uint8_t flags = reserve_only ? PrefetchRequest::kReserveOnly : 0x3u;
            prefetch_q_[prefetch_q_count_++] = {u0, static_cast<uint16_t>(max_cnt), 2u, flags, cur_epoch};
            residency_.prefetch_enqueued.fetch_add(1u, std::memory_order_relaxed);
        }
    }
}

bool GuestMemory::EnqueuePrefetchUnits(size_t first_unit, size_t unit_count, uint8_t priority,
                                       uint64_t epoch) {
    if (!initialized_ || unit_table_ == nullptr || first_unit >= kTotalUnits || unit_count == 0u) {
        return false;
    }
    const uint32_t max_units = HOT_PARAM(prefetch_max_units);
    if (!prefetch_enabled_.load(std::memory_order_acquire) || max_units == 0u) {
        return false;
    }
    if (IsPrefetchThrottled(priority)) {
        residency_.prefetch_throttled.fetch_add(1u, std::memory_order_relaxed);
        return false;
    }
    const size_t span_cap = std::min<size_t>(16u, max_units);
    const size_t q_cap = std::min<size_t>(kPrefetchQueueCap, max_units);
    size_t u0 = first_unit;
    size_t cnt = std::min<size_t>(unit_count, std::min<size_t>(span_cap, kTotalUnits - u0));
    // Trim leading/trailing units that are already Warm, Unbacked, or currently in-flight.
    auto need_prefetch = [&](size_t u) -> bool {
        const uint64_t w = unit_table_[u].load(std::memory_order_relaxed);
        const auto st = static_cast<UnitState>(w & kStateMask);
        if (st != UnitState::Parked && st != UnitState::Packed) return false;
        const size_t hb = u & 255u;
        if ((prefetch_inflight_bits_[hb >> 6].load(std::memory_order_relaxed) & (1ull << (hb & 63u))) != 0ull) {
            return false;
        }
        return true;
    };
    while (cnt > 0u && !need_prefetch(u0)) {
        ++u0;
        --cnt;
    }
    while (cnt > 0u && !need_prefetch(u0 + cnt - 1u)) {
        --cnt;
    }
    if (cnt == 0u) return false;

    const uint64_t cur_epoch = prefetch_epoch_.load(std::memory_order_acquire);
    const uint64_t req_epoch = (epoch != 0ull) ? epoch : cur_epoch;
    if (req_epoch != cur_epoch) {
        residency_.prefetch_cancelled.fetch_add(1u, std::memory_order_relaxed);
        return false;
    }

    pthread_mutex_lock(&prefetch_mtx_);
    const size_t u_end = u0 + cnt;
    for (size_t i = 0; i < prefetch_q_count_; ++i) {
        auto& qr = prefetch_q_[i];
        if (qr.epoch != req_epoch || (qr.flags & PrefetchRequest::kReserveOnly)) continue;
        const size_t q_end = qr.unit_begin + qr.unit_count;
        if (u0 <= q_end && qr.unit_begin <= u_end) {
            const size_t lo = std::min(u0, qr.unit_begin);
            const size_t hi = std::min(lo + span_cap, std::max(u_end, q_end));
            qr.unit_begin = lo;
            qr.unit_count = static_cast<uint16_t>(hi - lo);
            if (priority < qr.priority) qr.priority = priority;
            residency_.prefetch_coalesced.fetch_add(1u, std::memory_order_relaxed);
            pthread_mutex_unlock(&prefetch_mtx_);
            SignalPrefetch();
            return true;
        }
    }
    if (prefetch_q_count_ >= q_cap) {
        size_t victim = q_cap;
        uint8_t worst_prio = priority;
        for (size_t i = 0; i < prefetch_q_count_; ++i) {
            if (prefetch_q_[i].epoch != cur_epoch) {
                victim = i;
                break;
            }
            if (prefetch_q_[i].priority > worst_prio) {
                worst_prio = prefetch_q_[i].priority;
                victim = i;
            }
        }
        if (victim >= q_cap) {
            pthread_mutex_unlock(&prefetch_mtx_);
            return false;
        }
        residency_.prefetch_cancelled.fetch_add(1u, std::memory_order_relaxed);
        prefetch_q_[victim] = {u0, static_cast<uint16_t>(cnt), priority, 0x3u, req_epoch};
    } else {
        prefetch_q_[prefetch_q_count_++] = {u0, static_cast<uint16_t>(cnt), priority, 0x3u, req_epoch};
    }
    residency_.prefetch_enqueued.fetch_add(1u, std::memory_order_relaxed);
    pthread_mutex_unlock(&prefetch_mtx_);
    SignalPrefetch();
    return true;
}

bool GuestMemory::PrefetchFastmemRange(const uint8_t* fastmem_ptr, size_t len, uint8_t priority) {
    if (!initialized_ || fastmem_ptr == nullptr || fastmem_base_ == nullptr || len == 0u) return false;
    const uintptr_t base_addr = reinterpret_cast<uintptr_t>(fastmem_base_);
    const uintptr_t ptr_addr = reinterpret_cast<uintptr_t>(fastmem_ptr);
    if (ptr_addr < base_addr || ptr_addr >= base_addr + kFastmemSize) return false;
    const uint64_t gva = static_cast<uint64_t>(ptr_addr - base_addr);
    if (len > kFastmemSize || gva > kFastmemSize - len) return false;
    LazyRangeSnap lr{};
    if (!FindLazyRangeForVa(gva, len, &lr) || lr.size < kUnitSize) return false;
    const size_t u0 = lr.first_unit + static_cast<size_t>((gva - lr.va) >> kUnitShift);
    const size_t u1 = lr.first_unit + static_cast<size_t>(((gva + len - 1ull) - lr.va) >> kUnitShift);
    if (u1 >= kTotalUnits || u1 < u0) return false;
    return EnqueuePrefetchUnits(u0, (u1 - u0) + 1u, priority, prefetch_epoch_.load(std::memory_order_acquire));
}

void GuestMemory::CancelPendingPrefetch() {
    prefetch_epoch_.fetch_add(1u, std::memory_order_acq_rel);
    pthread_mutex_lock(&prefetch_mtx_);
    if (prefetch_q_count_ > 0u) {
        residency_.prefetch_cancelled.fetch_add(prefetch_q_count_, std::memory_order_relaxed);
        prefetch_q_count_ = 0u;
    }
    for (auto& s : stride_ring_) s.store(0ull, std::memory_order_relaxed);
    stride_ring_pending_.store(0u, std::memory_order_relaxed);
    pthread_mutex_unlock(&prefetch_mtx_);
}

#ifndef MARIACHII_PUBLIC_BUILD
uint32_t GuestMemory::SyncSimDmBallast(uint32_t target_mib) {
    constexpr uint64_t mib = 1ull << 20;
    if (target_mib > 4096u) target_mib = 4096u;
    const uint64_t target_bytes = static_cast<uint64_t>(target_mib) * mib;
    pthread_mutex_lock(&sim_dm_ballast_mtx_);
    uint64_t cur_bytes = sim_dm_ballast_bytes_.load(std::memory_order_relaxed);
    bool changed = false;

    // Shrink first (LIFO) when target_mib decreases or disables (0).
    while (sim_dm_ballast_count_ > 0u && cur_bytes > target_bytes) {
        const auto& top = sim_dm_ballast_chunks_[sim_dm_ballast_count_ - 1u];
        if (top.phys >= 0 && top.bytes > 0u) {
            (void)sceKernelReleaseDirectMemory(top.phys, top.bytes);
            cur_bytes = (cur_bytes >= top.bytes) ? (cur_bytes - top.bytes) : 0ull;
            changed = true;
        }
        sim_dm_ballast_chunks_[--sim_dm_ballast_count_] = {};
    }

    // Grow using real unmapped kernel Direct Memory (64 MiB -> 16 MiB -> 2 MiB steps,
    // preferring the upper DM band above GPU reserve so RADV's lower DM mirrors Fat/Slim).
    if (cur_bytes < target_bytes) {
        const int64_t dm_size = sceKernelGetDirectMemorySize();
        constexpr int64_t kGpuDmReserve = 5632ll * 1024 * 1024;
        const size_t steps[3] = {64ull * mib, 16ull * mib, 2ull * mib};
        while (cur_bytes < target_bytes && sim_dm_ballast_count_ < kMaxSimDmBallastChunks) {
            const uint64_t rem = target_bytes - cur_bytes;
            bool allocated = false;
            for (size_t step : steps) {
                if (step > rem && step > 2ull * mib) continue;
                const size_t req = (rem < step) ? ((rem + (2ull * mib - 1ull)) & ~(2ull * mib - 1ull)) : step;
                if (req == 0u || req > rem) continue;
                int64_t phys = -1;
                int32_t rc = (dm_size > kGpuDmReserve)
                                 ? sceKernelAllocateDirectMemory(kGpuDmReserve, dm_size, req, 2ull * mib,
                                                                 PS5_KERNEL_DIRECT_TYPE_CPU, &phys)
                                 : -1;
                if (rc != 0) {
                    rc = sceKernelAllocateDirectMemory(0, dm_size, req, 2ull * mib,
                                                       PS5_KERNEL_DIRECT_TYPE_CPU, &phys);
                }
                if (rc == 0 && phys >= 0) {
                    sim_dm_ballast_chunks_[sim_dm_ballast_count_++] = {phys, req};
                    cur_bytes += req;
                    changed = true;
                    allocated = true;
                    break;
                }
            }
            if (!allocated) break;
        }
    }

    sim_dm_ballast_bytes_.store(cur_bytes, std::memory_order_release);
    const uint32_t actual_mib = static_cast<uint32_t>(cur_bytes >> 20);
    hot::GlobalHotConfig().RecordSimDmBallast(actual_mib);
    pthread_mutex_unlock(&sim_dm_ballast_mtx_);

    if (changed) {
        struct ps5_memory_stats ms{};
        if (ps5_memory_query(&ms)) {
            platform::UpdateCachedDmStats(ms.total_bytes, ms.free_bytes, ms.largest_bytes);
            platform::Log("memory: sim_dm_ballast -> %u/%u MiB (chunks=%zu dm_free=%llu MiB largest=%llu MiB)",
                          actual_mib, target_mib, sim_dm_ballast_count_,
                          static_cast<unsigned long long>(ms.free_bytes >> 20),
                          static_cast<unsigned long long>(ms.largest_bytes >> 20));
        } else {
            platform::Log("memory: sim_dm_ballast -> %u/%u MiB (chunks=%zu)",
                          actual_mib, target_mib, sim_dm_ballast_count_);
        }
    }
    return actual_mib;
}
#endif

void GuestMemory::MarkGpuActiveUnits(uint64_t cpu_va, size_t bytes, uint32_t now_sec) {
    if (!initialized_ || history_ == nullptr || park_sec_ == nullptr || bytes == 0u) return;
    if (bytes > kFastmemSize || cpu_va > kFastmemSize - bytes) return;
    LazyRangeSnap lr{};
    if (!FindLazyRangeForVa(cpu_va, bytes, &lr) || lr.size < kUnitSize) return;
    const size_t u0 = lr.first_unit + static_cast<size_t>((cpu_va - lr.va) >> kUnitShift);
    const size_t u1 = lr.first_unit + static_cast<size_t>(((cpu_va + bytes - 1ull) - lr.va) >> kUnitShift);
    if (u1 >= kTotalUnits || u1 < u0) return;
    uint32_t eff_sec = now_sec;
    if (eff_sec == 0u) {
        const uint64_t t_now = platform::NowNs();
        eff_sec = static_cast<uint32_t>(
            (t_now > launch_ns_ ? (t_now - launch_ns_) : 0ull) / 1'000'000'000ull) + 1u;
    }
    const uint32_t swap_until = eff_sec + 60u;
    const uint32_t park_until = eff_sec + 30u;
    for (size_t u = u0; u <= u1; ++u) {
        RecordPrefetchConsumed(u);
        SetUnitTexCold(u, false);
        ProtectFromSwap(u, swap_until, eff_sec);
        uint32_t ps = park_sec_[u].load(std::memory_order_relaxed);
        while (ps != UINT32_MAX && ps < park_until &&
               !park_sec_[u].compare_exchange_weak(ps, park_until, std::memory_order_relaxed)) {}
    }
}

bool GuestMemory::PrefetchSingleUnit(size_t u, uint64_t req_epoch, bool reserve_only) {
    if (u >= kTotalUnits || unit_table_ == nullptr || backing_base_ == nullptr || fastmem_base_ == nullptr) {
        return false;
    }
    if (stop_stock_.load(std::memory_order_acquire) ||
        req_epoch != prefetch_epoch_.load(std::memory_order_acquire)) {
        return false;
    }
    if (IsUnitPinned(u)) return false;

    const uint64_t peek = unit_table_[u].load(std::memory_order_acquire);
    if ((peek & kBusyBit) != 0ull) return false;
    const auto peek_st = static_cast<UnitState>(peek & kStateMask);
    if (peek_st != UnitState::Parked && peek_st != UnitState::Packed) return false;
    if (reserve_only && !(peek & kReserveRamBit)) return false;

    LazyRangeSnap lr{};
    const auto range_gen = lazy_ranges_gen_.load(std::memory_order_acquire);
    if (!FindLazyRangeForUnit(u, &lr)) return false;
    if (reserve_only && (lr.slot || peek_st != UnitState::Packed)) return false;
    const uint64_t fastmem_gva = lr.va + static_cast<uint64_t>(u - lr.first_unit) * kUnitSize;
    if ((fastmem_gva & (kUnitSize - 1u)) != 0ull || fastmem_gva > kFastmemSize - kUnitSize) return false;

    if (peek_st == UnitState::Packed && stock_thread_running_ && StockCount() < kPrefetchMinStockUnits) {
        residency_.prefetch_preempted.fetch_add(1u, std::memory_order_relaxed);
        return false;
    }

    const size_t hb = u & 255u;
    const uint64_t hmask = 1ull << (hb & 63u);
    prefetch_inflight_bits_[hb >> 6].fetch_or(hmask, std::memory_order_relaxed);
    struct InflightClear {
        std::atomic<uint64_t>* word;
        uint64_t mask;
        ~InflightClear() { word->fetch_and(~mask, std::memory_order_relaxed); }
    } clear_inflight{&prefetch_inflight_bits_[hb >> 6], hmask};

    uint64_t word = 0;
    if (!TryLockUnit(u, word)) return false;
    const auto state = static_cast<UnitState>(word & kStateMask);
    if ((state != UnitState::Parked && state != UnitState::Packed) || IsUnitPinned(u) ||
        (reserve_only && state != UnitState::Packed) ||
        stop_stock_.load(std::memory_order_acquire) ||
        req_epoch != prefetch_epoch_.load(std::memory_order_acquire)) {
        UnlockUnit(u, word);
        return false;
    }

    const uint64_t t0 = platform::NowNs();
    const uint32_t now_sec = static_cast<uint32_t>(
        (t0 > launch_ns_ ? (t0 - launch_ns_) : 0ull) / 1'000'000'000ull) + 1u;

    int64_t phys = static_cast<int64_t>(word >> kPhysShift) << kUnitShift;
    PackedSlot* ps = nullptr;
    if (state == UnitState::Packed) {
        const size_t slot = word >> kPhysShift;
        if (slot >= kMaxPackedSlots || packed_slots_[slot].state.load(std::memory_order_acquire) != 1u) {
            UnlockUnit(u, word);
            return false;
        }
        ps = packed_slots_ + slot;
        // At low water only restore RAM-backed reserve units from stock.
        // No speculative storage reads or fallback allocations.
        if (reserve_only && (!ps->idle_reserve || ps->size > ColdReserve::kMaxPayload ||
                             StockCount() < kPrefetchMinStockUnits ||
                             scene_transition_reclaim_.load(std::memory_order_acquire))) {
            UnlockUnit(u, word);
            return false;
        }
        if (stock_thread_running_ && StockCount() < kPrefetchMinStockUnits) {
            residency_.prefetch_preempted.fetch_add(1u, std::memory_order_relaxed);
            UnlockUnit(u, word);
            return false;
        }
        if (!PopStockUnit(&phys)) {
            residency_.prefetch_preempted.fetch_add(1u, std::memory_order_relaxed);
            UnlockUnit(u, word);
            return false;
        }
        auto fail_packed = [&]() -> bool {
            FreePhys64K(phys);
            UnlockUnit(u, word);
            return false;
        };
        if (ps->size != 0u) {
            void* staging = PhysViewPtr(phys);
            const bool temporary = (staging == nullptr);
            if (temporary) {
                if (sceKernelMapDirectMemory(&staging, kUnitSize,
                                             PS5_KERNEL_PROT_CPU_READ | PS5_KERNEL_PROT_CPU_WRITE,
                                             0, phys, kUnitSize) != 0) {
                    return fail_packed();
                }
            }
            bool restored = true;
            if (ps->size == kCleanRoMarker) {
                restored = ReadCleanRo(ps->slab_idx, reinterpret_cast<uintptr_t>(ps->data),
                                       static_cast<uint8_t*>(staging), kUnitSize, false) &&
                           VerifyCleanRoUnit(u, static_cast<const uint8_t*>(staging));
            } else if (ps->size == kSwapSizeMarker) {
                restored = ReadSwap(ps->slab_idx, 0, static_cast<uint8_t*>(staging), kUnitSize, false);
            } else if (IsSwapCompSize(ps->size)) {
                const uint32_t off = SwapCompOffset(ps->size);
                const uint32_t clen = SwapCompLen(ps->size);
                FaultDecompScratch* sc = ClaimDecompScratch(/*is_prefetch=*/true);
                if (sc == nullptr) {
                    restored = false;
                } else {
                    const bool bounds_ok = (clen > 0u && clen <= sizeof(sc->gathered) && off < kUnitSize);
                    const bool read_ok = bounds_ok && ReadSwapCompressed(ps->slab_idx, off, sc->gathered, clen, false);
                    restored = read_ok && sc->Restore(ps->idle_reserve, staging, sc->gathered, clen) == kUnitSize;
                    sc->busy.store(false, std::memory_order_release);
                }
            } else {
                FaultDecompScratch* sc = ClaimDecompScratch(/*is_prefetch=*/true);
                if (sc == nullptr) {
                    restored = false;
                } else {
                    const auto* source = PackedSource(*ps, sc->gathered, sizeof(sc->gathered));
                    restored = sc->Restore(ps->idle_reserve, staging, source, ps->size) == kUnitSize;
                    sc->busy.store(false, std::memory_order_release);
                }
            }
            if (temporary) sceKernelMunmap(staging, kUnitSize);
            if (!restored) return fail_packed();
        }
    }

    if (range_gen != lazy_ranges_gen_.load(std::memory_order_acquire) ||
        req_epoch != prefetch_epoch_.load(std::memory_order_acquire) ||
        !prefetch_enabled_.load(std::memory_order_acquire)) {
        if (state == UnitState::Packed) FreePhys64K(phys);
        UnlockUnit(u, word);
        return false;
    }
    const bool defer_backing = reserve_only && !IsUnitPinned(u) && PhysViewPtr(phys);
    void* bva = backing_base_ + u * kUnitSize;
    if (!defer_backing && sceKernelMapDirectMemory(&bva, kUnitSize,
                                 PS5_KERNEL_PROT_CPU_READ | PS5_KERNEL_PROT_CPU_WRITE |
                                 PS5_KERNEL_PROT_GPU_READ | PS5_KERNEL_PROT_GPU_WRITE,
                                 PS5_KERNEL_MAP_FIXED, phys, kUnitSize) != 0) {
        if (state == UnitState::Packed) FreePhys64K(phys);
        UnlockUnit(u, word);
        return false;
    }
    void* fva = fastmem_base_ + fastmem_gva;
    const bool fastmem_ok = (sceKernelMapDirectMemory(&fva, kUnitSize,
                                                      PS5_KERNEL_PROT_CPU_READ | PS5_KERNEL_PROT_CPU_WRITE,
                                                      PS5_KERNEL_MAP_FIXED, phys, kUnitSize) == 0);
    if (defer_backing && !fastmem_ok) {
        FreePhys64K(phys);
        UnlockUnit(u, word);
        return false;
    }
    if (state == UnitState::Packed && ps != nullptr) {
        packed_units_.fetch_sub(1, std::memory_order_relaxed);
        ReleasePackedSlotRef(static_cast<size_t>(ps - packed_slots_));
    }
    SetUnitIncompressible(u, false);
    SetUnitTexCold(u, false);
    SetUnitPrefetched(u);
    const uint32_t cooldown = (state == UnitState::Packed) ? 25u : 20u;
    if (park_sec_[u] < now_sec + cooldown) park_sec_[u] = now_sec + cooldown;
    const size_t sub = static_cast<size_t>(phys >> kUnitShift);
    if (sub < kMaxDmBlocks * kDmBlockUnits) {
        dm_owner_unit_[sub].store(static_cast<uint32_t>(u), std::memory_order_relaxed);
    }
    const uint64_t new_word = (static_cast<uint64_t>(sub) << kPhysShift) |
                              static_cast<uint64_t>(UnitState::Warm) |
                              kPrefetchedBit |
                              (defer_backing ? kMissingBackingBit : 0u) |
                              (!fastmem_ok ? kMissingFastmemBit : 0u);
    UnlockUnit(u, new_word);
    residency_.prefetch_warmed.fetch_add(1u, std::memory_order_relaxed);
    residency_.prefetch_ns.fetch_add(platform::NowNs() - t0, std::memory_order_relaxed);
    return true;
}

void GuestMemory::SignalPrefetch() {
    if (!prefetch_sem_ready_.load(std::memory_order_acquire)) {
        return;
    }
    std::atomic_thread_fence(std::memory_order_seq_cst);
    if (prefetch_wake_pending_.exchange(1u, std::memory_order_acq_rel) == 0u) {
        (void)sem_post(&prefetch_sem_);
    }
}

void GuestMemory::NotifyDemandQuiet() {
    std::atomic_thread_fence(std::memory_order_seq_cst);
    if (prefetch_waiting_demand_.load(std::memory_order_acquire) != 0u &&
        fault_active_.load(std::memory_order_acquire) == 0u &&
        swap_readers_.load(std::memory_order_acquire) == 0u &&
        emergency_reclaim_waiters_.load(std::memory_order_acquire) == 0u) {
        SignalPrefetch();
    }
}

size_t GuestMemory::PrefetchUnitRun(size_t u0, size_t max_count, uint64_t req_epoch, bool reserve_only) {
    if (max_count == 0u) return 0u;
    if (reserve_only && scene_transition_reclaim_.load(std::memory_order_acquire) != 0u) {
        return 1u;
    }
    if (max_count == 1u || u0 >= kTotalUnits || unit_table_ == nullptr ||
        backing_base_ == nullptr || fastmem_base_ == nullptr) {
        (void)PrefetchSingleUnit(u0, req_epoch, reserve_only);
        return 1u;
    }
    if (stop_stock_.load(std::memory_order_acquire) ||
        !prefetch_enabled_.load(std::memory_order_acquire) ||
        req_epoch != prefetch_epoch_.load(std::memory_order_acquire)) {
        return 1u;
    }

    LazyRangeSnap lr{};
    const auto range_gen = lazy_ranges_gen_.load(std::memory_order_acquire);
    if (!FindLazyRangeForUnit(u0, &lr) || (reserve_only && lr.slot != 0u)) {
        (void)PrefetchSingleUnit(u0, req_epoch, reserve_only);
        return 1u;
    }
    const size_t avail_in_range = (lr.first_unit + lr.count > u0) ? (lr.first_unit + lr.count - u0) : 0u;
    const size_t max_run = std::min<size_t>({
        max_count, avail_in_range, static_cast<size_t>(HOT_PARAM(warm_run_units)), kDmBlockUnits});
    if (max_run < 2u || (stock_thread_running_ && StockCount() < kPrefetchMinStockUnits + 2u)) {
        (void)PrefetchSingleUnit(u0, req_epoch, reserve_only);
        return 1u;
    }

    uint64_t saved_words[kDmBlockUnits]{};
    PackedSlot* slots[kDmBlockUnits]{};
    size_t locked = 0u;
    for (; locked < max_run; ++locked) {
        const size_t uk = u0 + locked;
        if (IsUnitPinned(uk)) break;
        const uint64_t peek = unit_table_[uk].load(std::memory_order_acquire);
        if ((peek & (kStateMask | kBusyBit)) != static_cast<uint64_t>(UnitState::Packed)) break;
        if (reserve_only && !(peek & kReserveRamBit)) break;
        uint64_t w = 0ull;
        if (!TryLockUnit(uk, w)) break;
        const auto st = static_cast<UnitState>(w & kStateMask);
        const size_t sidx = w >> kPhysShift;
        PackedSlot* ps = (st == UnitState::Packed && sidx < kMaxPackedSlots) ? (packed_slots_ + sidx) : nullptr;
        const bool ok_slot = ps != nullptr && ps->state.load(std::memory_order_acquire) == 1u &&
                             !IsUnitPinned(uk) && ps->size <= PackedSlab::kMaxPayload &&
                             (!reserve_only || (ps->idle_reserve && ps->size <= ColdReserve::kMaxPayload &&
                                                scene_transition_reclaim_.load(std::memory_order_acquire) == 0u));
        if (!ok_slot) {
            UnlockUnit(uk, w);
            break;
        }
        saved_words[locked] = w;
        slots[locked] = ps;
    }
    if (locked < 2u) {
        if (locked == 1u) UnlockUnit(u0, saved_words[0]);
        (void)PrefetchSingleUnit(u0, req_epoch, reserve_only);
        return 1u;
    }
    if (stock_thread_running_ && StockCount() < kPrefetchMinStockUnits + 2u) {
        for (size_t i = 0u; i < locked; ++i) UnlockUnit(u0 + i, saved_words[i]);
        residency_.prefetch_preempted.fetch_add(1u, std::memory_order_relaxed);
        return 1u;
    }

    int64_t phys = -1;
    const size_t n = PopStockRun(locked, phys);
    while (locked > n) {
        --locked;
        UnlockUnit(u0 + locked, saved_words[locked]);
    }
    if (n < 2u) {
        residency_.prefetch_preempted.fetch_add(1u, std::memory_order_relaxed);
        (void)PrefetchSingleUnit(u0, req_epoch, reserve_only);
        return 1u;
    }

    const uint64_t t0 = platform::NowNs();
    const uint64_t fastmem_gva = lr.va + static_cast<uint64_t>(u0 - lr.first_unit) * kUnitSize;
    bool views_ok = (fastmem_gva & (kUnitSize - 1u)) == 0ull &&
                    fastmem_gva <= kFastmemSize - n * kUnitSize;
    for (size_t i = 0u; i < n && views_ok; ++i) {
        if (PhysViewPtr(phys + static_cast<int64_t>(i * kUnitSize)) == nullptr) {
            views_ok = false;
        }
    }
    if (!views_ok) {
        for (size_t i = 0u; i < n; ++i) {
            FreePhys64K(phys + static_cast<int64_t>(i * kUnitSize));
            UnlockUnit(u0 + i, saved_words[i]);
        }
        (void)PrefetchSingleUnit(u0, req_epoch, reserve_only);
        return 1u;
    }

    bool all_restored = true;
    for (size_t i = 0u; i < n; ++i) {
        void* staging = PhysViewPtr(phys + static_cast<int64_t>(i * kUnitSize));
        PackedSlot* ps = slots[i];
        if (ps->size == 0u) {
            std::memset(staging, 0, kUnitSize);
        } else {
            FaultDecompScratch* sc = ClaimDecompScratch(/*is_prefetch=*/true);
            if (sc == nullptr) {
                all_restored = false;
                break;
            }
            const auto* source = PackedSource(*ps, sc->gathered, sizeof(sc->gathered));
            const bool ok = sc->Restore(ps->idle_reserve, staging, source, ps->size) == kUnitSize;
            sc->busy.store(false, std::memory_order_release);
            if (!ok) {
                all_restored = false;
                break;
            }
        }
    }

    if (!all_restored ||
        (reserve_only && scene_transition_reclaim_.load(std::memory_order_acquire) != 0u) ||
        range_gen != lazy_ranges_gen_.load(std::memory_order_acquire) ||
        req_epoch != prefetch_epoch_.load(std::memory_order_acquire) ||
        !prefetch_enabled_.load(std::memory_order_acquire) ||
        stop_stock_.load(std::memory_order_acquire)) {
        for (size_t i = 0u; i < n; ++i) {
            FreePhys64K(phys + static_cast<int64_t>(i * kUnitSize));
            UnlockUnit(u0 + i, saved_words[i]);
        }
        return 1u;
    }

    const bool defer_backing = reserve_only;
    void* bva = backing_base_ + u0 * kUnitSize;
    if (!defer_backing &&
        sceKernelMapDirectMemory(&bva, n * kUnitSize,
                                 PS5_KERNEL_PROT_CPU_READ | PS5_KERNEL_PROT_CPU_WRITE |
                                 PS5_KERNEL_PROT_GPU_READ | PS5_KERNEL_PROT_GPU_WRITE,
                                 PS5_KERNEL_MAP_FIXED, phys, kUnitSize) != 0) {
        for (size_t i = 0u; i < n; ++i) {
            FreePhys64K(phys + static_cast<int64_t>(i * kUnitSize));
            UnlockUnit(u0 + i, saved_words[i]);
        }
        (void)PrefetchSingleUnit(u0, req_epoch, reserve_only);
        return 1u;
    }

    void* fva = fastmem_base_ + fastmem_gva;
    const bool fastmem_ok = (sceKernelMapDirectMemory(&fva, n * kUnitSize,
                                                      PS5_KERNEL_PROT_CPU_READ | PS5_KERNEL_PROT_CPU_WRITE,
                                                      PS5_KERNEL_MAP_FIXED, phys, kUnitSize) == 0);
    if (defer_backing && !fastmem_ok) {
        for (size_t i = 0u; i < n; ++i) {
            FreePhys64K(phys + static_cast<int64_t>(i * kUnitSize));
            UnlockUnit(u0 + i, saved_words[i]);
        }
        (void)PrefetchSingleUnit(u0, req_epoch, reserve_only);
        return 1u;
    }

    const uint64_t now_ns = platform::NowNs();
    const uint32_t now_sec = static_cast<uint32_t>(
        (now_ns > launch_ns_ ? (now_ns - launch_ns_) : 0ull) / 1'000'000'000ull) + 1u;
    const size_t base_sub = static_cast<size_t>(phys >> kUnitShift);
    for (size_t i = 0u; i < n; ++i) {
        const size_t uk = u0 + i;
        ReleasePackedSlotRef(static_cast<size_t>(saved_words[i] >> kPhysShift));
        SetUnitIncompressible(uk, false);
        SetUnitTexCold(uk, false);
        SetUnitPrefetched(uk);
        if (park_sec_[uk] < now_sec + 25u) park_sec_[uk] = now_sec + 25u;
        const size_t sub = base_sub + i;
        if (sub < kMaxDmBlocks * kDmBlockUnits) {
            dm_owner_unit_[sub].store(static_cast<uint32_t>(uk), std::memory_order_relaxed);
        }
        const uint64_t new_word = (static_cast<uint64_t>(sub) << kPhysShift) |
                                  static_cast<uint64_t>(UnitState::Warm) |
                                  kPrefetchedBit |
                                  (defer_backing ? kMissingBackingBit : 0u) |
                                  (!fastmem_ok ? kMissingFastmemBit : 0u);
        UnlockUnit(uk, new_word);
    }
    packed_units_.fetch_sub(n, std::memory_order_relaxed);
    residency_.prefetch_warmed.fetch_add(n, std::memory_order_relaxed);
    residency_.prefetch_ns.fetch_add(now_ns - t0, std::memory_order_relaxed);
    return n;
}

void* GuestMemory::PrefetchEntry(void* arg) {
    auto* self = static_cast<GuestMemory*>(arg);
#ifndef MARIACHII_HOST_BUILD
    // Run off CPU 5 (presentation) and Guest Cores 0-3 at priority 725 (below guest 600 & GPU 384).
    (void)scePthreadSetaffinity(pthread_self(), (1ull << 12) | (1ull << 11) | (1ull << 9) | (1ull << 7));
#endif
    scePthreadSetprio(pthread_self(), 725);
    platform::StallWatchdog::SetCurrentThreadName("guest-prefetch");
    while (!self->stop_stock_.load(std::memory_order_acquire)) {
        // Clear pending wake flag before inspecting any queue or hint so no
        // writer signal between inspection and sem_wait() can ever be lost.
        self->prefetch_wake_pending_.store(0u, std::memory_order_seq_cst);

        // 1. Service lock-free swap-cache run-ahead hints first (zero contention with demand reads).
        const bool demand_busy =
            self->swap_readers_.load(std::memory_order_acquire) != 0u ||
            self->emergency_reclaim_waiters_.load(std::memory_order_acquire) != 0u ||
            self->fault_active_.load(std::memory_order_acquire) != 0u;
        if (!demand_busy && self->swap_cache_ != nullptr) {
            const uint32_t hint = self->swap_cache_->pending.exchange(0u, std::memory_order_acquire);
            if (hint != 0u) {
                self->ReadSwapRun(static_cast<uint16_t>(hint - 1u), 0, nullptr, 0, false);
                continue;
            }
        }

        // 2. Pop highest-priority predictive residency request (event-driven sem_wait when idle).
        const uint32_t max_units_now = HOT_PARAM(prefetch_max_units);
        const bool prefetch_allowed =
            self->prefetch_enabled_.load(std::memory_order_acquire) && (max_units_now > 0u);
        const bool low_dm_cold = self->gameplay_cold_active_.load(std::memory_order_relaxed);
        PrefetchRequest req{};
        bool have_req = false;
        pthread_mutex_lock(&self->prefetch_mtx_);
        self->DrainStrideRingLocked();
        if (prefetch_allowed && self->prefetch_q_count_ > 0u && !demand_busy) {
            size_t best = 0u;
            for (size_t i = 1u; i < self->prefetch_q_count_; ++i) {
                const auto& cand = self->prefetch_q_[i];
                const auto& cur = self->prefetch_q_[best];
                const bool cand_res = (cand.flags & PrefetchRequest::kReserveOnly) != 0u;
                const bool cur_res = (cur.flags & PrefetchRequest::kReserveOnly) != 0u;
                if (low_dm_cold && cand_res != cur_res) {
                    if (cand_res) best = i;
                } else if (cand.priority < cur.priority ||
                           (cand.priority == cur.priority && cand_res && !cur_res)) {
                    best = i;
                }
            }
            req = self->prefetch_q_[best];
            self->prefetch_q_[best] = self->prefetch_q_[--self->prefetch_q_count_];
            have_req = true;
        }
        if (!have_req && !self->stop_stock_.load(std::memory_order_acquire)) {
            if (self->prefetch_sem_ready_.load(std::memory_order_acquire)) {
                const bool wait_for_demand =
                    demand_busy &&
                    (self->prefetch_q_count_ > 0u ||
                     self->stride_ring_pending_.load(std::memory_order_acquire) != 0u ||
                     (self->swap_cache_ != nullptr &&
                      self->swap_cache_->pending.load(std::memory_order_acquire) != 0u));
                self->prefetch_waiting_demand_.store(wait_for_demand ? 1u : 0u, std::memory_order_relaxed);
                pthread_mutex_unlock(&self->prefetch_mtx_);
                std::atomic_thread_fence(std::memory_order_seq_cst);

                const bool still_demand_busy =
                    self->swap_readers_.load(std::memory_order_acquire) != 0u ||
                    self->emergency_reclaim_waiters_.load(std::memory_order_acquire) != 0u ||
                    self->fault_active_.load(std::memory_order_acquire) != 0u;
                const bool woken_before_wait =
                    self->stop_stock_.load(std::memory_order_acquire) ||
                    self->prefetch_wake_pending_.load(std::memory_order_acquire) != 0u ||
                    (wait_for_demand && !still_demand_busy);
                if (!woken_before_wait) {
                    struct timespec ts{};
                    clock_gettime(CLOCK_REALTIME, &ts);
                    ts.tv_nsec += 15'000'000l;
                    if (ts.tv_nsec >= 1'000'000'000l) {
                        ts.tv_sec += 1;
                        ts.tv_nsec -= 1'000'000'000l;
                    }
                    while (sem_timedwait(&self->prefetch_sem_, &ts) != 0 && errno == EINTR) {
                    }
                }
                self->prefetch_waiting_demand_.store(0u, std::memory_order_relaxed);
                continue;
            }
            pthread_mutex_unlock(&self->prefetch_mtx_);
            continue;
        }
        pthread_mutex_unlock(&self->prefetch_mtx_);

        if (!have_req) continue;

        const uint64_t cur_epoch = self->prefetch_epoch_.load(std::memory_order_acquire);
        if (req.epoch != cur_epoch) {
            self->residency_.prefetch_cancelled.fetch_add(1u, std::memory_order_relaxed);
            continue;
        }
        uint64_t dm_free = UINT64_MAX;
        uint64_t dm_total = 0ull;
        const bool have_dm0 = platform::GetCachedDmStats(&dm_free, nullptr, &dm_total);
        // A renderer can request an imminent upload before normal read-ahead
        // is affordable. Restrict the whole request to the in-RAM reserve.
        const bool reserve_only = (req.flags & PrefetchRequest::kReserveOnly) ||
            (req.priority == 0u && have_dm0 && dm_total >= (6144ull << 20) &&
             dm_free < kGameplayColdEnterWater &&
             self->residency_.reserve_units.load(std::memory_order_relaxed) != 0);
        auto can_spend = [&](bool known) {
            if (reserve_only) return known && dm_free >= ColdReserve::kStorageFloor &&
                                     (req.priority == 0u || !self->ReserveReadAheadFull());
            return !known || dm_free >= (dm_total >= (6144ull << 20) ? kGameplayColdEnterWater : kPrefetchMinFreeDm);
        };
        if (!can_spend(have_dm0)) {
            self->residency_.prefetch_preempted.fetch_add(1u, std::memory_order_relaxed);
            continue;
        }
        for (size_t k = 0; k < req.unit_count;) {
            if (self->stop_stock_.load(std::memory_order_acquire) ||
                !self->prefetch_enabled_.load(std::memory_order_acquire) ||
                HOT_PARAM(prefetch_max_units) == 0u ||
                req.epoch != self->prefetch_epoch_.load(std::memory_order_acquire)) {
                self->residency_.prefetch_cancelled.fetch_add(1u, std::memory_order_relaxed);
                break;
            }
            if (self->swap_readers_.load(std::memory_order_acquire) != 0u ||
                self->emergency_reclaim_waiters_.load(std::memory_order_acquire) != 0u ||
                self->fault_active_.load(std::memory_order_acquire) != 0u) {
                self->residency_.prefetch_preempted.fetch_add(1u, std::memory_order_relaxed);
                if (req.priority == 0u && k < req.unit_count) {
                    (void)self->EnqueuePrefetchUnits(
                        req.unit_begin + k, static_cast<size_t>(req.unit_count - k), 0u, req.epoch);
                }
                break;
            }
            const bool have_dm_k = platform::GetCachedDmStats(&dm_free, nullptr, &dm_total);
            if (!can_spend(have_dm_k)) {
                self->residency_.prefetch_preempted.fetch_add(1u, std::memory_order_relaxed);
                break;
            }
            const size_t step = self->PrefetchUnitRun(
                req.unit_begin + k, static_cast<size_t>(req.unit_count - k), req.epoch, reserve_only);
            k += (step > 0u) ? step : 1u;
        }
    }
    return nullptr;
}


int GuestMemory::RegisterCleanRoFd(int src_fd, uint64_t generation, const char* src_path) {
    if (src_fd < 0) return -1;
    const uint32_t cur = clean_ro_fd_count_.load(std::memory_order_acquire);
    for (uint32_t i = 0; i < cur && i < kMaxCleanRoFds; ++i) {
        if (clean_ro_fds_[i].src_fd == src_fd && clean_ro_fds_[i].generation == generation) return static_cast<int>(i);
    }
    pthread_mutex_lock(&clean_ro_fd_mtx_);
    const uint32_t n = clean_ro_fd_count_.load(std::memory_order_relaxed);
    for (uint32_t i = 0; i < n && i < kMaxCleanRoFds; ++i) {
        if (clean_ro_fds_[i].src_fd == src_fd && clean_ro_fds_[i].generation == generation) {
            pthread_mutex_unlock(&clean_ro_fd_mtx_);
            return static_cast<int>(i);
        }
    }
    if (n >= kMaxCleanRoFds) {
        pthread_mutex_unlock(&clean_ro_fd_mtx_);
        return -1;
    }
    int dfd = dup(src_fd);
    if (dfd < 0) {
        const int dup_err = errno;
        if (src_path && src_path[0]) {
            dfd = ::open(src_path, O_RDONLY);
        }
        static std::atomic<uint32_t> s_dup_log{0};
        if (s_dup_log.fetch_add(1u, std::memory_order_relaxed) < 4u) {
            platform::Log("memory: clean_ro dup(fd=%d) failed errno=%d -> open(%s)=%d",
                          src_fd, dup_err, (src_path && src_path[0]) ? src_path : "<null>", dfd);
        }
        if (dfd < 0) {
            pthread_mutex_unlock(&clean_ro_fd_mtx_);
            return -1;
        }
    }
    (void)fcntl(dfd, F_SETFD, FD_CLOEXEC);
    clean_ro_fds_[n].dup_fd = dfd;
    clean_ro_fds_[n].src_fd = src_fd;
    clean_ro_fds_[n].generation = generation;
    clean_ro_fd_count_.store(n + 1u, std::memory_order_release);
    pthread_mutex_unlock(&clean_ro_fd_mtx_);
    return static_cast<int>(n);
}

void GuestMemory::NoteCleanRoRead(uint64_t guest_va, size_t bytes, int src_fd, uint64_t generation,
                                  uint64_t src_off, const uint8_t* data, const char* src_path) {
    const size_t inner = guest_va & (kUnitSize - 1u);
    if (!initialized_ || !clean_ro_ || !data || !bytes || bytes > kUnitSize - inner) return;
    if (src_fd < 0 || !generation || src_off > (1ull << 56) - kUnitSize || !PrivateIoSource(data, bytes)) {
        NoteUntrackedRead(bytes, false);
        return;
    }
    LazyRangeSnap lr{};
    const uint64_t page = guest_va - inner;
    if (!FindLazyRangeForVa(page, kUnitSize, &lr)) {
        residency_.ro_unavailable.fetch_add(1, std::memory_order_relaxed);
        residency_.ro_no_lazy.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    const size_t u = lr.first_unit + static_cast<size_t>((page - lr.va) >> kUnitShift);
    if (u >= kTotalUnits) return;
    const int slot = RegisterCleanRoFd(src_fd, generation, src_path);
    if (slot < 0) {
        residency_.ro_unavailable.fetch_add(1, std::memory_order_relaxed);
        residency_.ro_bad_fd.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    const uint64_t tag = (static_cast<uint64_t>(slot + 1) << 56) | src_off;
    PageCodec::Digest128 h{};
    if (bytes == kUnitSize) {
        h = PageCodec::Hash128(data);
    } else {
        if (!clean_ro_fragments_) return;
        auto& frag = clean_ro_fragments_[u % kFragmentSlots];
        if (frag.busy.test_and_set(std::memory_order_acquire)) {
            residency_.ro_gaps.fetch_add(1, std::memory_order_relaxed);
            return;
        }
        const auto serial = frag.writes.load(std::memory_order_acquire);
        if (!inner) {
            frag.unit = u;
            frag.tag = tag;
            frag.next = 0;
            frag.digest.Reset();
        } else if (frag.unit != u || frag.tag != tag || frag.next != inner || serial != frag.last_write + 1) {
            if (frag.unit == u) frag.unit = kTotalUnits;
            frag.busy.clear(std::memory_order_release);
            residency_.ro_gaps.fetch_add(1, std::memory_order_relaxed);
            return;
        }
        frag.Append(data, bytes);
        frag.last_write = serial;
        const bool complete = frag.next == kUnitSize;
        if (complete) {
            h = frag.digest.Finish();
            frag.unit = kTotalUnits;
        }
        frag.busy.clear(std::memory_order_release);
        if (!complete) return;
    }
    const uint64_t w = LockUnit(u);
    if (static_cast<UnitState>(w & kStateMask) == UnitState::Warm &&
        (!pin_count_ || pin_count_[u].load(std::memory_order_relaxed) <= 1u)) {
        clean_ro_[u] = {tag, h.lo, h.hi};
        SetUnitCleanRo(u, true);
        (bytes == kUnitSize ? residency_.ro_full : residency_.ro_split).fetch_add(1, std::memory_order_relaxed);
    } else {
        residency_.ro_unavailable.fetch_add(1, std::memory_order_relaxed);
        residency_.ro_bad_state.fetch_add(1, std::memory_order_relaxed);
    }
    UnlockUnit(u, w);
}

bool GuestMemory::ReadCleanRo(uint16_t fd_slot, uint64_t file_off, uint8_t* dst, size_t size, bool lazy) {
    if (!dst || size == 0u) return false;
    const uint32_t cnt = clean_ro_fd_count_.load(std::memory_order_acquire);
    if (fd_slot >= cnt || fd_slot >= kMaxCleanRoFds) {
        residency_.errors.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    const int fd = clean_ro_fds_[fd_slot].dup_fd;
    if (fd < 0) {
        residency_.errors.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    const uint64_t t0 = platform::NowNs();
    size_t done = 0;
    while (done < size) {
        const ssize_t r = pread(fd, dst + done, size - done, static_cast<off_t>(file_off + done));
        if (r > 0) {
            done += static_cast<size_t>(r);
        } else if (r < 0 && errno == EINTR) {
            continue;
        } else {
            break;
        }
    }
    const uint64_t dt = platform::NowNs() - t0;
    residency_.clean_ro_reads.fetch_add(1, std::memory_order_relaxed);
    residency_.clean_ro_read_ns.fetch_add(dt, std::memory_order_relaxed);
    if (!lazy) UpdateMax(residency_.max_read_ns, dt);
    if (done != size) {
        residency_.errors.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    return true;
}

bool GuestMemory::VerifyCleanRoUnit(size_t unit_index, const uint8_t* data) {
    if (clean_ro_ == nullptr || unit_index >= kTotalUnits || data == nullptr) return true;
    const CleanRoMeta meta = clean_ro_[unit_index];
    if (meta.tag_off == 0ull) return true;
    const PageCodec::Digest128 h = PageCodec::Hash128(data);
    if (h.lo != meta.hash_lo || h.hi != meta.hash_hi) {
        residency_.errors.fetch_add(1u, std::memory_order_relaxed);
        return false;
    }
    return true;
}


void GuestMemory::SyncMemoryAccount() const {
    const uint64_t raw_dm_units =
        static_cast<uint64_t>(dm_blocks_live_.load(std::memory_order_relaxed)) * kDmBlockUnits +
        standalone_units_.load(std::memory_order_relaxed);
    const uint64_t rel_subs = dm_released_subunits_.load(std::memory_order_relaxed);
    const uint64_t total_dm_units = (raw_dm_units > rel_subs) ? (raw_dm_units - rel_subs) : 0ull;
    const uint64_t free_subs = dm_free_subunits_.load(std::memory_order_relaxed);
    const uint64_t sh = stock_head_.load(std::memory_order_relaxed);
    const uint64_t st = stock_tail_.load(std::memory_order_relaxed);
    const uint64_t stock_cnt = (st >= sh && (st - sh) <= kStockCapacity) ? (st - sh) : 0ull;
    const uint64_t pool_free_bytes = (free_subs + stock_cnt) * kUnitSize;
    const uint64_t total_dm_bytes = total_dm_units * kUnitSize;
    const uint64_t guest_warm_bytes =
        (total_dm_bytes > pool_free_bytes) ? (total_dm_bytes - pool_free_bytes) : 0ull;
    platform::MemoryAccount::SetPoolBytes(platform::MemPool::GuestWarm, guest_warm_bytes);
    platform::MemoryAccount::SetPoolBytes(platform::MemPool::GuestPoolFree, pool_free_bytes);
    platform::MemoryAccount::SetPoolBytes(
        platform::MemPool::FlexPack, flex_slab_bytes_.load(std::memory_order_relaxed) +
            (swap_cache_ ? SwapCache::kBytes : 0u));
}

void GuestMemory::CoolUploadedTextureFastmem(const uint8_t* fastmem_ptr, size_t len) {
    constexpr size_t kMinTexUnitBytes = (kUnitSize * 3u) / 4u; // >= 48 KiB of a 64 KiB unit
    if (fastmem_ptr == nullptr || fastmem_base_ == nullptr || len < kMinTexUnitBytes) return;
    const uintptr_t base_addr = reinterpret_cast<uintptr_t>(fastmem_base_);
    const uintptr_t ptr_addr = reinterpret_cast<uintptr_t>(fastmem_ptr);
    if (ptr_addr < base_addr || ptr_addr >= base_addr + kFastmemSize) return;
    const uint64_t gva = static_cast<uint64_t>(ptr_addr - base_addr);
    LazyRangeSnap lr{};
    if (!FindLazyRangeForVa(gva, len, &lr) || lr.size < kUnitSize) return;

    const uint64_t end_gva = gva + len;
    const size_t u0 = lr.first_unit + static_cast<size_t>((gva - lr.va) >> kUnitShift);
    const size_t u1 = lr.first_unit + static_cast<size_t>(((end_gva - 1ull) - lr.va) >> kUnitShift);
    if (u1 >= kTotalUnits) return;

    const uint64_t t_now = platform::NowNs();
    const uint32_t now_sec = static_cast<uint32_t>(
        (t_now > launch_ns_ ? (t_now - launch_ns_) : 0ull) / 1'000'000'000ull) + 1u;

    // Mark every 64 KiB unit where >= 48 KiB is uploaded GPU texture data so unaligned
    // 64-96 KiB ASTC/BCn textures cool without spilling half-CPU-data mixed units. Release
    // one-shot NoteHostIo park/swap delays (never reused I/O buffers or previously swapped pages).
    for (size_t u = u0; u <= u1; ++u) {
        const uint64_t unit_gva = lr.va + static_cast<uint64_t>(u - lr.first_unit) * kUnitSize;
        const uint64_t seg_lo = (gva > unit_gva) ? gva : unit_gva;
        const uint64_t seg_hi = (end_gva < unit_gva + kUnitSize) ? end_gva : (unit_gva + kUnitSize);
        if (seg_hi <= seg_lo || (seg_hi - seg_lo) < kMinTexUnitBytes) continue;
        if (IsUnitPinned(u)) continue;
        SetUnitTexCold(u, true);
        if ((history_[u].last_io_sec & 0x80000000u) == 0u) {
            const uint32_t ps = park_sec_[u].load(std::memory_order_relaxed);
            if (ps != UINT32_MAX && ps > now_sec) {
                park_sec_[u].store(now_sec, std::memory_order_relaxed);
            }
            if (history_[u].last_swap_sec == 0u) {
                const uint32_t ns = history_[u].no_swap_until.load(std::memory_order_relaxed);
                if (ns > now_sec + 30u) {
                    history_[u].no_swap_until.store(now_sec + 30u, std::memory_order_relaxed);
                }
            }
        }
    }
}

// Caller owns every unit in this batch. No page may become Parked until both
// canonical views are inaccessible. If the second reservation fails, keep the
// physical page live and repair the backing, retrying on the next fault if needed.
bool GuestMemory::ReserveUnitViews(size_t first, size_t count, uint64_t* words, uint8_t* fastmem) {
    void* backing = backing_base_ + first * kUnitSize;
    const bool mapped = std::any_of(words, words + count, [](uint64_t word) {
        return (word & kMissingBackingBit) == 0;
    });
    if (mapped && sceKernelReserveVirtualRange(&backing, count * kUnitSize, PS5_KERNEL_MAP_FIXED, kUnitSize) != 0)
        return false;
    void* fast = fastmem;
    if (!fast || sceKernelReserveVirtualRange(&fast, count * kUnitSize, PS5_KERNEL_MAP_FIXED, kUnitSize) == 0)
        return true;
    for (size_t k = 0; k < count; ++k) {
        if (words[k] & kMissingBackingBit) continue;
        const int64_t phys = static_cast<int64_t>(words[k] >> kPhysShift) << kUnitShift;
        void* p = backing_base_ + (first + k) * kUnitSize;
        if (sceKernelMapDirectMemory(&p, kUnitSize,
                                     PS5_KERNEL_PROT_CPU_READ | PS5_KERNEL_PROT_CPU_WRITE |
                                     PS5_KERNEL_PROT_GPU_READ | PS5_KERNEL_PROT_GPU_WRITE,
                                     PS5_KERNEL_MAP_FIXED, phys, kUnitSize) != 0)
            words[k] |= kMissingBackingBit;
    }
    return false;
}

void GuestMemory::BeginSceneTransitionReclaim() {
    if (!initialized_ || park_sec_ == nullptr) return;
    CancelPendingPrefetch();
    std::vector<LazyRangeSnap> ranges(kMaxLazyRanges);
    const size_t range_cnt = SnapshotLazyRanges(ranges.data());
    const uint64_t now_ns = platform::NowNs();
    const uint32_t trans_sec = static_cast<uint32_t>(
        (now_ns > launch_ns_ ? (now_ns - launch_ns_) : 0ull) / 1'000'000'000ull) + 1u;
    size_t expired_cd = 0;
    size_t batch_parked = 0;
    // Preserve recent streaming buffers, including writes concurrent with this
    // traversal. A transition may still compress older buffers in RAM.
    auto recent_io = [&](size_t u) {
        const uint32_t stamp = history_[u].last_io_sec;
        const uint32_t sec = stamp & 0x7fffffffu;
        return sec && sec + ((stamp >> 31) ? 30u : 2u) >= trans_sec;
    };
    for (size_t ri = 0; ri < range_cnt && backing_base_ != nullptr && fastmem_base_ != nullptr; ++ri) {
        const uint64_t lva = ranges[ri].va;
        const size_t lfirst = ranges[ri].first_unit;
        const size_t lcount = ranges[ri].count;
        if (lcount == 0 || lfirst + lcount > kTotalUnits) continue;
        size_t rel = 0;
        while (rel < lcount) {
            bool slice_ready = false;
            for (int io_wait = 0; io_wait < 200 && !stop_stock_.load(std::memory_order_acquire); ++io_wait) {
                pthread_mutex_lock(&park_io_mtx_);
                packer_parking_.store(1u, std::memory_order_seq_cst);
                if (!host_io_active_.load(std::memory_order_seq_cst)) {
                    slice_ready = true;
                    break;
                }
                packer_parking_.store(0u, std::memory_order_release);
                pthread_mutex_unlock(&park_io_mtx_);
                usleep(500);
            }
            if (!slice_ready) break;
            const size_t slice_end = (lcount - rel > 512u) ? (rel + 512u) : lcount;
            while (rel < slice_end) {
                const size_t u0 = lfirst + rel;
                if (IsUnitPinned(u0) || park_sec_[u0] == UINT32_MAX) {
                    ++rel;
                    continue;
                }
                uint64_t lw0 = 0;
                if (!TryLockUnit(u0, lw0)) { ++rel; continue; }
                const auto st0 = static_cast<UnitState>(lw0 & kStateMask);
                if (IsUnitPinned(u0) || park_sec_[u0] == UINT32_MAX || recent_io(u0)) {
                    UnlockUnit(u0, lw0);
                    ++rel;
                    continue;
                }
                if (st0 != UnitState::Warm) {
                    if (st0 == UnitState::Parked) {
                        if (park_sec_[u0] != trans_sec) {
                            if (park_sec_[u0] > trans_sec) ++expired_cd;
                            park_sec_[u0] = trans_sec;
                        }
                    } else if (park_sec_[u0] > trans_sec) {
                        park_sec_[u0] = trans_sec;
                        ++expired_cd;
                    }
                    UnlockUnit(u0, lw0);
                    ++rel;
                    continue;
                }
                uint64_t run_words[128];
                run_words[0] = lw0;
                size_t run = 1u;
                while (run < 128u && rel + run < slice_end) {
                    const size_t uk = u0 + run;
                    if (IsUnitPinned(uk) || park_sec_[uk] == UINT32_MAX) break;
                    uint64_t wk = 0;
                    if (!TryLockUnit(uk, wk)) break;
                    if (static_cast<UnitState>(wk & kStateMask) != UnitState::Warm ||
                        IsUnitPinned(uk) || park_sec_[uk] == UINT32_MAX || recent_io(uk)) {
                        UnlockUnit(uk, wk);
                        break;
                    }
                    run_words[run++] = wk;
                }
                const bool parked = ReserveUnitViews(u0, run, run_words, fastmem_base_ + lva + rel * kUnitSize);
                for (size_t k = 0; k < run; ++k) {
                    if (parked) {
                        if (park_sec_[u0 + k] > trans_sec) ++expired_cd;
                        park_sec_[u0 + k] = trans_sec;
                        SetUnitIncompressible(u0 + k, false);
                        const uint64_t pw = (run_words[k] & ~kStateMask) | static_cast<uint64_t>(UnitState::Parked);
                        UnlockUnit(u0 + k, pw);
                        ++batch_parked;
                    } else {
                        UnlockUnit(u0 + k, run_words[k]);
                    }
                }
                rel += run;
            }
            packer_parking_.store(0u, std::memory_order_release);
            pthread_mutex_unlock(&park_io_mtx_);
        }
    }
    transition_start_sec_.store(trans_sec, std::memory_order_release);
    transition_reset_cursor_.store(1u, std::memory_order_release);
    transition_pass_done_.store(0u, std::memory_order_release);
    scene_transition_reclaim_.store(1u, std::memory_order_release);
    int64_t sphys = -1;
    while (PopStockUnit(&sphys)) {
        FreePhys64K(sphys);
    }
    if (pack_thread_running_ && packer_mode_.load(std::memory_order_acquire) != 2u) {
        ArmBurstWork(/*is_transition=*/true, /*is_ext_dm=*/false, /*force_new=*/true);
        transition_reset_cursor_.store(0u, std::memory_order_release);
        WakeBurstHelpers();
    }
    platform::Log("memory: scene-transition reclaim armed (batch-parked %zu units = %.0f MiB, expired %zu cooldowns, epoch=%u)",
                  batch_parked, static_cast<double>(batch_parked) / 16.0, expired_cd, trans_sec);
}

void GuestMemory::EndSceneTransitionReclaim() {
    if (scene_transition_reclaim_.load(std::memory_order_acquire) != 0u) {
        for (int w = 0; w < 80 &&
                        transition_pass_done_.load(std::memory_order_acquire) == 0u &&
                        pack_thread_running_ &&
                        packer_mode_.load(std::memory_order_acquire) != 2u &&
                        !stop_stock_.load(std::memory_order_acquire); ++w) {
            usleep(1000);
        }
        transition_pass_done_.store(1u, std::memory_order_release);
        DrainBurstWorkers();
        if (dm_free_subunits_.load(std::memory_order_relaxed) >= 32u) {
            (void)CompactNearlyEmptyDmBlocks(256u, true, true);
        }
        uint64_t end_dm_free = UINT64_MAX;
        const bool fat_or_tight =
            (platform::GetCachedDmStats(&end_dm_free) && end_dm_free < (2048ull << 20)) ||
            dm_blocks_live_.load(std::memory_order_relaxed) >= 1280u;
        const size_t keep_subs = fat_or_tight ? 64u : 256u;
        if (dm_free_subunits_.load(std::memory_order_relaxed) > keep_subs) {
            (void)ReleaseTrappedDmSubunits(8192u, keep_subs);
        }
    }
    if (scene_transition_reclaim_.exchange(0u, std::memory_order_acq_rel) != 0u) {
        DrainBurstWorkers();
        const uint64_t end_ns = platform::NowNs();
        const uint32_t end_sec = static_cast<uint32_t>(
            (end_ns > launch_ns_ ? (end_ns - launch_ns_) : 0ull) / 1'000'000'000ull) + 1u;
        transition_end_sec_.store(end_sec, std::memory_order_release);
#ifndef MARIACHII_HOST_BUILD
        ps5_heap_trim();
#endif
        struct ps5_memory_stats ms {};
        if (ps5_memory_query(&ms)) {
            platform::UpdateCachedDmStats(ms.total_bytes, ms.free_bytes, ms.largest_bytes);
            platform::Log("memory: scene-transition reclaim completed | dm_free=%llu MiB largest=%llu MiB blocks=%u(pool=%u MiB) packed=%llu(%.0f MiB RAM, swap=%llu)",
                          static_cast<unsigned long long>(ms.free_bytes >> 20),
                          static_cast<unsigned long long>(ms.largest_bytes >> 20),
                          dm_blocks_live_.load(std::memory_order_relaxed),
                          dm_free_subunits_.load(std::memory_order_relaxed) / 16u,
                          static_cast<unsigned long long>(packed_units_.load(std::memory_order_relaxed)),
                          static_cast<double>(packed_bytes_.load(std::memory_order_relaxed)) / (1024.0 * 1024.0),
                          static_cast<unsigned long long>(packed_swap_units_.load(std::memory_order_relaxed)));
        }
    }
}

bool GuestMemory::ReclaimForExternalDm(size_t min_free_bytes, size_t min_largest_bytes) {
    if (!initialized_ || stop_stock_.load(std::memory_order_acquire)) return false;
    struct ps5_memory_stats ms {};
    bool have_ms = ps5_memory_query(&ms);
    if (have_ms) {
        platform::UpdateCachedDmStats(ms.total_bytes, ms.free_bytes, ms.largest_bytes);
        if (ms.free_bytes >= min_free_bytes && ms.largest_bytes >= min_largest_bytes) {
            return true;
        }
    }
    const uint64_t initial_free = have_ms ? ms.free_bytes : 0ull;
    const uint64_t initial_largest = have_ms ? ms.largest_bytes : 0ull;
    struct ExtGuard {
        GuestMemory* self;
        explicit ExtGuard(GuestMemory* s) : self(s) { self->BeginExternalDmWait(); }
        ~ExtGuard() {
            self->EndExternalDmWait();
            if (!self->IsBurstEligible()) {
                self->DrainBurstWorkers();
            }
        }
    } guard(this);
    {
        // Immediately return pre-allocated zero stock units above the minimal rescue floor
        // so Mesa heap_pw / Vulkan allocations get instant DM relief without waiting on PackWorkerLoop.
        const size_t keep_stock = (have_ms && ms.free_bytes < (256ull << 20)) ? 0u : kStockChunkUnits;
        int64_t sphys = -1;
        while (StockCount() > keep_stock && PopStockUnit(&sphys)) {
            FreePhys64K(sphys);
        }
    }
    if (!pack_thread_running_) {
        int64_t sphys = -1;
        while (PopStockUnit(&sphys)) {
            FreePhys64K(sphys);
        }
        (void)CompactNearlyEmptyDmBlocks(32u, false, true);
        (void)ReleaseTrappedDmSubunits(8192u, 0u);
        have_ms = ps5_memory_query(&ms);
        if (have_ms) {
            platform::UpdateCachedDmStats(ms.total_bytes, ms.free_bytes, ms.largest_bytes);
        }
        return have_ms && ((ms.free_bytes >= min_free_bytes && ms.largest_bytes >= min_largest_bytes) ||
                           ms.largest_bytes >= min_largest_bytes ||
                           ms.free_bytes > initial_free);
    }
    if (packer_mode_.load(std::memory_order_acquire) != 2u) {
        ArmBurstWork(/*is_transition=*/false, /*is_ext_dm=*/true);
        WakeBurstHelpers();
    }
    const uint64_t start_ns = platform::NowNs();
    uint64_t progress_ns = start_ns;
    constexpr uint64_t kStallWaitNs = 100'000'000ull;
    constexpr uint64_t kMaxWaitNs = 600'000'000ull;
    uint64_t last_free = initial_free;
    uint64_t last_largest = initial_largest;
    uint64_t last_packed = total_packed_units_.load(std::memory_order_relaxed);
    uint64_t last_compacted = compacted_blocks_.load(std::memory_order_relaxed);
    bool met = false;
    while (!stop_stock_.load(std::memory_order_acquire)) {
        usleep(1000);
        const uint64_t now_ns = platform::NowNs();
        have_ms = ps5_memory_query(&ms);
        if (have_ms) {
            platform::UpdateCachedDmStats(ms.total_bytes, ms.free_bytes, ms.largest_bytes);
            if (ms.free_bytes >= min_free_bytes && ms.largest_bytes >= min_largest_bytes) {
                met = true;
                break;
            }
            const uint64_t cur_packed = total_packed_units_.load(std::memory_order_relaxed);
            const uint64_t cur_compacted = compacted_blocks_.load(std::memory_order_relaxed);
            if (ms.free_bytes > last_free || ms.largest_bytes > last_largest ||
                cur_packed != last_packed || cur_compacted != last_compacted) {
                if (ms.free_bytes > last_free) last_free = ms.free_bytes;
                if (ms.largest_bytes > last_largest) last_largest = ms.largest_bytes;
                last_packed = cur_packed;
                last_compacted = cur_compacted;
                progress_ns = now_ns;
            }
        }
        if (now_ns - progress_ns >= kStallWaitNs || now_ns - start_ns >= kMaxWaitNs) break;
    }
    const bool ok = met || (have_ms && (ms.largest_bytes >= min_largest_bytes || ms.free_bytes > initial_free));
    const double dt_ms = static_cast<double>(platform::NowNs() - start_ns) / 1'000'000.0;
    platform::Log("memory: ext_reclaim req_free=%zuMiB req_largest=%zuMiB init_free=%lluMiB init_largest=%lluMiB -> free=%lluMiB largest=%lluMiB dt_ms=%.1f ok=%d",
                  min_free_bytes >> 20, min_largest_bytes >> 20,
                  static_cast<unsigned long long>(initial_free >> 20),
                  static_cast<unsigned long long>(initial_largest >> 20),
                  static_cast<unsigned long long>(have_ms ? (ms.free_bytes >> 20) : 0ull),
                  static_cast<unsigned long long>(have_ms ? (ms.largest_bytes >> 20) : 0ull),
                  dt_ms, ok ? 1 : 0);
    return ok;
}

#ifndef MARIACHII_PUBLIC_BUILD
GuestMemory::ColdInventory GuestMemory::CountColdUnits(uint32_t now_sec) const {
    ColdInventory result{};
    // Advisory sample only. Never lock a unit or use these numbers to
    // retire storage. Actual packing rechecks ownership and the snapshot.
    for (size_t u = 0; u < kTotalUnits; ++u) {
        const auto w = unit_table_[u].load(std::memory_order_relaxed);
        const auto state = static_cast<UnitState>(w & kStateMask);
        if (state == UnitState::Warm) ++result.mapped;
        if (state == UnitState::Packed && (w & kReserveRamBit)) ++result.reserve_live;
        if (state != UnitState::Parked) continue;
        ++result.parked;
        if ((w & (kBusyBit | kSnapshotBit)) || IsUnitPinned(u) ||
            now_sec < history_[u].no_swap_until.load(std::memory_order_relaxed)) {
            ++result.protected_units;
            continue;
        }
        if (IsUnitCleanRo(u)) ++result.file_hints;
        if (!ColdReserve::Eligible(now_sec, park_sec_[u].load(std::memory_order_relaxed), 0)) {
            ++result.too_recent;
            continue;
        }
        if (IsUnitIncompressible(u) ||
            (large_payload_bits_[u >> 6].load(std::memory_order_relaxed) & (1ull << (u & 63))))
            ++result.poor_fit;
        else
            ++result.candidates;
    }
    return result;
}
#endif

void GuestMemory::LogResidency() {
    const auto& r = residency_;
    auto count = [](const std::atomic<uint64_t>& v) {
        return static_cast<unsigned long long>(v.load(std::memory_order_relaxed));
    };
    auto ms = [&](const std::atomic<uint64_t>& v) { return static_cast<double>(count(v)) / 1e6; };
    uint64_t payload = 0, holes = 0;
    uint32_t fragmented = 0;
    size_t slab_cnt_snap = 0;
    if (mutexes_ready_) pthread_mutex_lock(&flex_alloc_mtx_);
    for (const auto& sl : flex_slabs_) {
        payload += sl.pool.PayloadBytes();
        holes += sl.pool.FreeBytes();
        fragmented += sl.pool.Fragmented();
    }
    slab_cnt_snap = flex_slab_count_;
    if (mutexes_ready_) pthread_mutex_unlock(&flex_alloc_mtx_);
    const uint64_t metadata = slab_cnt_snap * PackedSlab::kMetadata;
    const uint64_t allocated = slab_cnt_snap * kFlexPackSlabBytes;
    platform::Log("memory: file backing full=%llu split=%llu no_source_kib=%llu gaps=%llu unavailable=%llu(nl=%llu fd=%llu st=%llu sb=%llu) changed=%llu",
                  count(r.ro_full), count(r.ro_split), count(r.ro_no_source) >> 10, count(r.ro_gaps),
                  count(r.ro_unavailable), count(r.ro_no_lazy), count(r.ro_bad_fd), count(r.ro_bad_state), count(r.ro_stage_busy),
                  count(r.ro_changed));
    platform::Log("memory: packed slabs=%zu KiB payload=%zu rounding=%zu metadata=%zu holes=%zu fragmented=%u gathered=%llu",
                  allocated >> 10, payload >> 10, (allocated - payload - holes - metadata) >> 10,
                  metadata >> 10, holes >> 10, fragmented, count(r.gathered));
    platform::Log("memory: idle reserve packed=%llu restored_on_demand=%llu relocated=%llu empty_dm_released_mib=%llu | "
                  "ksm hits=%llu saved_kib=%llu coll=%llu burst=%llu",
                  count(r.reserve_units), count(r.reserve_faults), count(r.ram_relocated), count(r.ram_returned) >> 20,
                  count(r.ksm_hits), count(r.ksm_saved_bytes) >> 10, count(r.ksm_collisions), count(r.burst_packed_units));
    platform::Log("memory: pressure cumulative shortages=%llu emergency_packed=%llu emergency_spills=%llu "
                  "released64k=%llu remap_errors=%llu | standalone64k=%u flex_slabs=%llu MiB "
                  "reused=%llu image_spills=%llu backoffs=%llu",
                  count(r.shortages), count(r.emergency_packed), count(r.emergency_spills),
                  count(r.released), count(r.partial_remap_failures), standalone_units_.load(std::memory_order_relaxed),
                  count(flex_slab_bytes_) >> 20, count(r.reused_blocks), count(r.image_spills),
                  count(r.storage_backoffs));
    platform::Log("memory: residency cumulative ms fault=%.2f n=%llu max=%.2f pin=%.2f n=%llu bypass=%llu "
                  "lock=%.2f alloc=%.2f map=%.2f zstd=%.2f compact=%.2f lazy=%.2f lazy_lock=%.2f lazy_zstd=%.2f",
                  ms(r.fault_ns), count(r.faults), ms(r.max_fault_ns), ms(r.pin_ns), count(r.pins),
                  count(r.overwritten), ms(r.lock_ns), ms(r.alloc_ns), ms(r.map_ns), ms(r.unpack_ns),
                  ms(r.compact_ns), ms(r.lazy_ns), ms(r.lazy_lock_ns), ms(r.lazy_unpack_ns));
    platform::Log("memory: swap cumulative ms demand=%.2f n=%llu max=%.2f lazy_subset=%.2f n=%llu "
                  "write=%.2f n=%llu max=%.2f coalesced=%llu hit=%llu prefetch=%.2f pages=%llu used=%llu "
                  "warmed=%llu useful=%llu wasted=%llu enq=%llu coal=%llu canc=%llu preempt=%llu throt=%llu "
                  "refault=%llu cancelled=%llu errors=%llu cache=%u MiB | clean_ro discard=%llu read=%llu (%.2f ms)",
                  ms(r.read_ns), count(r.reads), ms(r.max_read_ns), ms(r.lazy_read_ns), count(r.lazy_reads),
                  ms(r.write_ns), count(r.writes), ms(r.max_write_ns), count(r.coalesced), count(r.hits),
                  ms(r.prefetch_ns), count(r.prefetched), count(r.prefetch_hits),
                  count(r.prefetch_warmed), count(r.prefetch_useful), count(r.prefetch_wasted),
                  count(r.prefetch_enqueued), count(r.prefetch_coalesced), count(r.prefetch_cancelled),
                  count(r.prefetch_preempted), count(r.prefetch_throttled),
                  count(r.refaults),
                  count(r.cancelled), count(r.errors), swap_cache_ ? static_cast<unsigned>(SwapCache::kBytes >> 20) : 0u,
                  count(r.clean_ro_discards), count(r.clean_ro_reads), ms(r.clean_ro_read_ns));
}


} // namespace mariachii::memory
