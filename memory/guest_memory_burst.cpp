// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only


#include "guest_memory_internal.h"
#include "scene_residency.h"
#include "platform/hot_config.h"
#include "platform/ps5/log.h"

#include <ps5platform/heap.h>
#include <ps5platform/kernel.h>
#include <ps5platform/memory.h>

#define ZSTD_STATIC_LINKING_ONLY
#include <zstd.h>

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <immintrin.h>
#include <sys/mman.h>
#include <unistd.h>

namespace mariachii::memory {

bool GuestMemory::IsBurstEligible() const {
    if (packer_mode_.load(std::memory_order_acquire) == 2u) return false;
    if (stop_stock_.load(std::memory_order_acquire)) return false;
    if (state_transfer_.load(std::memory_order_acquire) != 0u) return false;
    const bool trans_active =
        (scene_transition_reclaim_.load(std::memory_order_acquire) != 0u) &&
        (transition_pass_done_.load(std::memory_order_acquire) == 0u);
    const bool ext_active = (external_dm_waiters_.load(std::memory_order_acquire) != 0u);
    return trans_active || ext_active;
}

void GuestMemory::ArmBurstWork(bool is_transition, bool is_ext_dm, bool force_new) {
    if (!mutexes_ready_ || burst_work_ == nullptr) return;
    if (packer_mode_.load(std::memory_order_acquire) == 2u ||
        stop_stock_.load(std::memory_order_acquire)) {
        return;
    }
    if (state_transfer_.load(std::memory_order_acquire) != 0u) return;
    const uint32_t cur_trans_sec = transition_start_sec_.load(std::memory_order_acquire);
    const uint8_t want_mode = is_ext_dm ? 2u : (is_transition ? 1u : 0u);
    if (want_mode == 0u) return;

    pthread_mutex_lock(&burst_mtx_);
    const uint32_t tot = burst_work_->total_chunks.load(std::memory_order_acquire);
    const uint32_t nxt = burst_work_->next_chunk.load(std::memory_order_acquire);
    const bool same_trans = (want_mode == 1u && burst_work_->mode == 1u &&
                             burst_work_->trans_sec == cur_trans_sec);
    const bool same_ext = (want_mode == 2u && burst_work_->mode == 2u);
    if (!force_new && tot > 0u && nxt < tot && (same_trans || same_ext)) {
        pthread_mutex_unlock(&burst_mtx_);
        return;
    }
    burst_work_arming_.store(1u, std::memory_order_seq_cst);
    burst_work_->epoch.fetch_add(1u, std::memory_order_acq_rel);
    pthread_mutex_unlock(&burst_mtx_);

    DrainBurstWorkers(100u);

    pthread_mutex_lock(&burst_mtx_);
    burst_work_arming_.store(1u, std::memory_order_seq_cst);
    burst_work_->epoch.fetch_add(1u, std::memory_order_acq_rel);
    while (burst_work_readers_.load(std::memory_order_seq_cst) != 0u) {
        const struct timespec ts{0, 10000};
        nanosleep(&ts, nullptr);
    }
    const size_t rcnt = SnapshotLazyRanges(burst_work_->ranges);
    if (rcnt > 1u) {
        std::sort(burst_work_->ranges, burst_work_->ranges + rcnt,
                  [](const LazyRangeSnap& a, const LazyRangeSnap& b) {
                      return (a.count != b.count) ? (a.count > b.count) : (a.slot < b.slot);
                  });
    }
    burst_work_->range_count = static_cast<uint32_t>(rcnt);
    burst_work_->range_chunk_prefix[0] = 0u;
    uint32_t sum_chunks = 0u;
    for (size_t i = 0u; i < rcnt; ++i) {
        const uint32_t chunks = static_cast<uint32_t>(
            (burst_work_->ranges[i].count + kBurstChunkUnits - 1u) / kBurstChunkUnits);
        sum_chunks += chunks;
        burst_work_->range_chunk_prefix[i + 1u] = sum_chunks;
    }
    burst_work_->total_chunks.store(sum_chunks, std::memory_order_release);
    burst_work_->next_chunk.store(0u, std::memory_order_release);
    burst_work_->trans_sec = cur_trans_sec;
    burst_work_->pack_age = 0u;
    burst_work_->mode = want_mode;
    burst_work_->epoch.fetch_add(1u, std::memory_order_release);
    burst_work_arming_.store(0u, std::memory_order_release);
    pthread_cond_broadcast(&burst_cond_);
    pthread_mutex_unlock(&burst_mtx_);
}

void GuestMemory::WakeBurstHelpers() {
    if (!mutexes_ready_) return;
    if (!stop_stock_.load(std::memory_order_acquire) && !IsBurstEligible()) return;
    pthread_mutex_lock(&burst_mtx_);
    pthread_cond_broadcast(&burst_cond_);
    pthread_mutex_unlock(&burst_mtx_);
}

void GuestMemory::DrainBurstWorkers(uint32_t max_wait_ms) {
    const uint32_t max_rounds = max_wait_ms * 10u;
    for (uint32_t r = 0u; r < max_rounds && burst_active_workers_.load(std::memory_order_acquire) != 0u; ++r) {
        const struct timespec ts{0, 100000};
        nanosleep(&ts, nullptr);
    }
}

void* GuestMemory::BurstWorkerEntry(void* arg) {
    auto* a = static_cast<BurstWorkerArg*>(arg);
#ifndef MARIACHII_HOST_BUILD
    (void)scePthreadSetaffinity(pthread_self(), (1ull << 12) | (1ull << 9) | (1ull << 7) | (1ull << 3));
    (void)scePthreadSetprio(pthread_self(), 710);
#endif
    char name[24]{};
    std::snprintf(name, sizeof(name), "guest-burst-%u", a->helper_idx);
    platform::StallWatchdog::SetCurrentThreadName(name);
    a->self->BurstWorkerLoop(a->helper_idx);
    return nullptr;
}

void GuestMemory::BurstWorkerLoop(uint32_t /*helper_idx*/) {
    auto alloc_aligned_4k = [](size_t sz) -> uint8_t* {
        void* p = nullptr;
        return (posix_memalign(&p, 4096u, sz) == 0) ? static_cast<uint8_t*>(p) : nullptr;
    };
    const size_t comp_cap = std::max<size_t>(ZSTD_compressBound(kUnitSize), PageCodec::kEncodeScratchBytes);
    PageCodec::EncoderContext enc_ctx;
    PageCodec::DecoderContext dec_ctx;
    auto* comp_tmp = static_cast<uint8_t*>(std::malloc(comp_cap));
    auto* gather_tmp = static_cast<uint8_t*>(std::malloc(kUnitSize));
    auto* snapshot = alloc_aligned_4k(kUnitSize);
    auto* verify_buf = alloc_aligned_4k(kUnitSize);
    constexpr size_t kSwapBatchMax = 8u;
    auto* swap_batch_buf = alloc_aligned_4k(kSwapBatchMax * kUnitSize);
    auto* comp_swap_buf = alloc_aligned_4k(kSwapBatchMax * kUnitSize);
    const bool ready = enc_ctx.Init() && dec_ctx.Init() && comp_tmp != nullptr && gather_tmp != nullptr &&
                       snapshot != nullptr && verify_buf != nullptr && swap_batch_buf != nullptr &&
                       comp_swap_buf != nullptr;

    while (!stop_stock_.load(std::memory_order_acquire)) {
        pthread_mutex_lock(&burst_mtx_);
        while (!stop_stock_.load(std::memory_order_acquire) &&
               (!ready || !IsBurstEligible() || burst_work_ == nullptr ||
                burst_work_->total_chunks.load(std::memory_order_acquire) == 0u ||
                burst_work_->next_chunk.load(std::memory_order_acquire) >=
                    burst_work_->total_chunks.load(std::memory_order_acquire))) {
            pthread_cond_wait(&burst_cond_, &burst_mtx_);
        }
        if (stop_stock_.load(std::memory_order_acquire)) {
            pthread_mutex_unlock(&burst_mtx_);
            break;
        }
        const uint64_t my_epoch = burst_work_->epoch.load(std::memory_order_acquire);
        burst_active_workers_.fetch_add(1u, std::memory_order_acq_rel);
        pthread_mutex_unlock(&burst_mtx_);

        if (burst_work_arming_.load(std::memory_order_acquire) == 0u) {
            burst_work_readers_.fetch_add(1u, std::memory_order_seq_cst);
            if (burst_work_arming_.load(std::memory_order_seq_cst) == 0u) {
                uint64_t dummy_packed = 0u;
                uint64_t dummy_comp = 0u;
                RunBurstChunks(my_epoch, /*is_helper=*/true, enc_ctx, dec_ctx, comp_tmp, comp_cap,
                               gather_tmp, snapshot, verify_buf, swap_batch_buf, comp_swap_buf,
                               dummy_packed, dummy_comp);
            }
            burst_work_readers_.fetch_sub(1u, std::memory_order_acq_rel);
        }
        burst_active_workers_.fetch_sub(1u, std::memory_order_acq_rel);
#ifndef MARIACHII_HOST_BUILD
        (void)scePthreadSetprio(pthread_self(), 710);
#endif
    }

    std::free(comp_swap_buf);
    std::free(swap_batch_buf);
    std::free(verify_buf);
    std::free(snapshot);
    std::free(gather_tmp);
    std::free(comp_tmp);
    enc_ctx.Shutdown();
}

void GuestMemory::RunBurstChunks(uint64_t my_epoch, bool is_helper,
                                 PageCodec::EncoderContext& enc_ctx,
                                 PageCodec::DecoderContext& dec_ctx,
                                 uint8_t* comp_tmp, size_t comp_cap,
                                 uint8_t* gather_tmp, uint8_t* snapshot, uint8_t* verify_buf,
                                 uint8_t* swap_batch_buf, uint8_t* comp_swap_buf,
                                 uint64_t& out_pass_packed, uint64_t& out_pass_comp_packed) {
    if (burst_work_ == nullptr || burst_work_->range_count == 0u) return;
    constexpr uint64_t mib = 1ull << 20;
    constexpr size_t kSwapBatchMax = 8u;
    constexpr size_t kCompSwapItemCap = 128u;
    constexpr uint64_t kMaxPackedRamBytes = 3072ull * 1024 * 1024;
    constexpr uint32_t kMaxFlexBlock = PackedSlab::kMaxPayload;

    const uint32_t tot_chunks = burst_work_->total_chunks.load(std::memory_order_acquire);
    const uint32_t rcnt = burst_work_->range_count;
    const uint32_t trans_sec = burst_work_->trans_sec;
    const bool cur_transition = (burst_work_->mode == 1u);
    const uint32_t init_ext = external_dm_waiters_.load(std::memory_order_acquire);
#ifndef MARIACHII_HOST_BUILD
    (void)scePthreadSetprio(pthread_self(), (init_ext != 0u) ? 590 : 600);
#else
    (void)init_ext;
#endif

    struct ps5_memory_stats ms {};
    bool have_ms = platform::GetCachedDmStats(&ms.free_bytes, &ms.largest_bytes, &ms.total_bytes);
    if (!have_ms) {
        have_ms = ps5_memory_query(&ms);
        if (have_ms) platform::UpdateCachedDmStats(ms.total_bytes, ms.free_bytes, ms.largest_bytes);
    }
    size_t flex_avail = 0u;
    (void)sceKernelAvailableFlexibleMemorySize(&flex_avail);
    uint64_t flex_hole_bytes = 0ull;
    auto refresh_flex_holes = [&]() {
        uint64_t holes = 0ull;
        if (mutexes_ready_) pthread_mutex_lock(&flex_alloc_mtx_);
        for (size_t fi = 0u; fi < kMaxFlexPackSlabs; ++fi) {
            const auto& sl = flex_slabs_[fi];
            if (!sl.pool.Base()) continue;
            if (sl.dm_phys < 0 && sl.dm_sub_count == 0u) holes += sl.pool.FreeBytes();
        }
        if (mutexes_ready_) pthread_mutex_unlock(&flex_alloc_mtx_);
        flex_hole_bytes = holes;
    };
    refresh_flex_holes();

    uint64_t cur_now_ns = platform::NowNs();
    uint32_t cur_now_sec = static_cast<uint32_t>(
        (cur_now_ns > launch_ns_ ? (cur_now_ns - launch_ns_) : 0ull) / 1'000'000'000ull) + 1u;

    auto epoch_aborted = [&]() -> bool {
        return burst_work_arming_.load(std::memory_order_acquire) != 0u ||
               burst_work_->epoch.load(std::memory_order_acquire) != my_epoch ||
               stop_stock_.load(std::memory_order_acquire) ||
               !IsBurstEligible();
    };
    auto unit_swap_protected = [&](size_t uid) -> bool {
        if (history_[uid].no_swap_until.load(std::memory_order_relaxed) <= cur_now_sec) return false;
        if (external_dm_waiters_.load(std::memory_order_relaxed) != 0u &&
            have_ms && ms.free_bytes < (128ull * mib)) {
            const uint32_t ts = history_[uid].touch_sec.load(std::memory_order_relaxed);
            return ts > trans_sec && cur_now_sec < ts + 20u;
        }
        if (external_dm_waiters_.load(std::memory_order_relaxed) != 0u) return false;
        return true;
    };

    struct PendingSwap {
        size_t u = 0;
        uint64_t w = 0;
        int64_t phys = -1;
        uint32_t ps = 0;
        bool incompressible = false;
    };
    PendingSwap pending_swaps[kSwapBatchMax]{};
    size_t pending_cnt = 0u;
    struct PendingCompSwap {
        size_t u = 0;
        uint64_t w = 0;
        int64_t phys = -1;
        uint32_t ps = 0;
        uint8_t blk_idx = 0;
        uint32_t off = 0;
        uint32_t len = 0;
        PageCodec::Tier tier = PageCodec::Tier::Zstd;
    };
    PendingCompSwap pending_comp[kCompSwapItemCap]{};
    size_t pending_comp_cnt = 0u;
    size_t comp_stream_off = 0u;
    const size_t eff_swap_batch = kSwapBatchMax;
    const size_t eff_comp_stream_cap = eff_swap_batch * kUnitSize;

    auto charge_swap_budget = [&](uint32_t blocks, uint32_t limit) -> bool {
        const uint64_t t = platform::NowNs();
        uint64_t win = swap_budget_window_ns_.load(std::memory_order_relaxed);
        if (t >= win + 16'000'000ull) {
            if (swap_budget_window_ns_.compare_exchange_weak(win, t, std::memory_order_acq_rel)) {
                swap_budget_spent_.store(0u, std::memory_order_release);
            }
        }
        uint32_t cur = swap_budget_spent_.load(std::memory_order_relaxed);
        while (cur + blocks <= limit) {
            if (swap_budget_spent_.compare_exchange_weak(cur, cur + blocks, std::memory_order_acq_rel)) {
                return true;
            }
        }
        return false;
    };

    auto flush_swap_batch = [&]() {
        if (pending_cnt == 0u) return;
        const size_t n = pending_cnt;
        pending_cnt = 0u;
        const bool abort_all = epoch_aborted();
        uint16_t blks[kSwapBatchMax]{};
        bool write_ok[kSwapBatchMax]{};
        for (size_t k = 0; k < n; ++k) blks[k] = kFlexSlabMalloc;
        if (!abort_all) {
            const uint16_t run_blk = AllocSwapRun(n);
            if (run_blk != kFlexSlabMalloc) {
                size_t run_units[kSwapBatchMax]{};
                for (size_t k = 0; k < n; ++k) {
                    blks[k] = static_cast<uint16_t>(run_blk + k);
                    run_units[k] = pending_swaps[k].u;
                }
                if (residency_.writes.load(std::memory_order_relaxed) >= kSpeculativeWriteLimit)
                    residency_.image_spills.fetch_add(n, std::memory_order_relaxed);
                if (WriteSwapRun(run_blk, run_units, n, swap_batch_buf)) {
                    for (size_t k = 0; k < n; ++k) write_ok[k] = true;
                    uncomp_writes_total_.fetch_add(n, std::memory_order_relaxed);
                    if (cur_transition) trans_uncomp_writes_.fetch_add(static_cast<uint32_t>(n), std::memory_order_relaxed);
                } else {
                    for (size_t k = 0; k < n; ++k) {
                        FreeSwapBlock(blks[k]);
                        blks[k] = kFlexSlabMalloc;
                    }
                }
            } else {
                for (size_t k = 0; k < n; ++k) {
                    const uint16_t sb = AllocSwapBlock();
                    if (sb == kFlexSlabMalloc) break;
                    if (WriteSwap(sb, pending_swaps[k].u, swap_batch_buf + k * kUnitSize)) {
                        blks[k] = sb;
                        write_ok[k] = true;
                        uncomp_writes_total_.fetch_add(1, std::memory_order_relaxed);
                    } else {
                        FreeSwapBlock(sb);
                    }
                }
            }
        }
        for (size_t k = 0; k < n; ++k) {
            const auto& p = pending_swaps[k];
            uint64_t exp = p.w | kSnapshotBit;
            const bool acq = unit_table_[p.u].compare_exchange_strong(
                exp, p.w | kBusyBit, std::memory_order_acquire, std::memory_order_relaxed);
            if (!acq || !write_ok[k] || IsUnitPinned(p.u) || park_sec_[p.u] != p.ps || epoch_aborted() ||
                unit_swap_protected(p.u)) {
                if (acq) {
                    if (!write_ok[k] && !abort_all) park_sec_[p.u] = cur_now_sec + 90u;
                    SetUnitIncompressible(p.u, p.incompressible);
                    UnlockUnit(p.u, p.w);
                }
                if (blks[k] != kFlexSlabMalloc) FreeSwapBlock(blks[k]);
                residency_.cancelled.fetch_add(1, std::memory_order_relaxed);
                continue;
            }
            const uint32_t sidx = AllocPackedSlot();
            if (sidx == UINT32_MAX) {
                SetUnitIncompressible(p.u, p.incompressible);
                UnlockUnit(p.u, p.w);
                FreeSwapBlock(blks[k]);
                continue;
            }
            SetUnitIncompressible(p.u, p.incompressible);
            packed_slots_[sidx].data = nullptr;
            packed_slots_[sidx].slab_idx = blks[k];
            packed_slots_[sidx].size = kSwapSizeMarker;
            packed_slots_[sidx].idle_reserve = false;
            (void)InitSlotMetaRef1(sidx);
            packed_slots_[sidx].state.store(1u, std::memory_order_release);
            park_sec_[p.u] = 0u;
            SetUnitTexCold(p.u, false);
            const uint64_t pw = (static_cast<uint64_t>(sidx) << kPhysShift) |
                                static_cast<uint64_t>(UnitState::Packed);
            packed_units_.fetch_add(1, std::memory_order_relaxed);
            total_packed_units_.fetch_add(1, std::memory_order_relaxed);
            packed_swap_units_.fetch_add(1, std::memory_order_relaxed);
            live_uncomp_swap_units_.fetch_add(1, std::memory_order_relaxed);
            UnlockUnit(p.u, pw);
            FreePhys64K(p.phys);
            ++out_pass_packed;
            if (is_helper) residency_.burst_packed_units.fetch_add(1, std::memory_order_relaxed);
        }
    };

    auto flush_comp_swap_batch = [&]() {
        if (pending_comp_cnt == 0u || comp_stream_off == 0u) {
            pending_comp_cnt = 0u;
            comp_stream_off = 0u;
            return;
        }
        const size_t nblks = (comp_stream_off + kUnitSize - 1u) >> kUnitShift;
        const size_t padded_bytes = nblks * kUnitSize;
        if (comp_stream_off < padded_bytes) {
            std::memset(comp_swap_buf + comp_stream_off, 0, padded_bytes - comp_stream_off);
        }
        const size_t nitems = pending_comp_cnt;
        pending_comp_cnt = 0u;
        comp_stream_off = 0u;
        const bool abort_all = epoch_aborted();
        uint16_t run_blk = kFlexSlabMalloc;
        bool write_ok = false;
        uint16_t blk_items[kSwapBatchMax]{};
        for (size_t k = 0; k < nitems; ++k) {
            const auto& p = pending_comp[k];
            ++blk_items[p.blk_idx];
            if (p.off + p.len > kUnitSize) ++blk_items[p.blk_idx + 1u];
        }
        if (!abort_all) {
            run_blk = AllocSwapRun(nblks, blk_items);
            if (run_blk != kFlexSlabMalloc) {
                size_t comp_units[kSwapBatchMax]{};
                for (size_t b = 0; b < nblks; ++b) comp_units[b] = kSwapCompUnitSentinel;
                if (residency_.writes.load(std::memory_order_relaxed) >= kSpeculativeWriteLimit)
                    residency_.image_spills.fetch_add(nblks, std::memory_order_relaxed);
                if (WriteSwapRun(run_blk, comp_units, nblks, comp_swap_buf)) {
                    write_ok = true;
                    (void)charge_swap_budget(static_cast<uint32_t>(nblks), 64u);
                } else {
                    for (size_t b = 0; b < nblks; ++b) {
                        for (uint16_t r = 0; r < blk_items[b]; ++r) {
                            FreeSwapBlock(static_cast<uint16_t>(run_blk + b));
                        }
                    }
                    run_blk = kFlexSlabMalloc;
                }
            }
        }
        for (size_t k = 0; k < nitems; ++k) {
            const auto& p = pending_comp[k];
            const uint32_t sz_word = MakeSwapCompSize(p.off, p.len);
            const uint16_t blk = write_ok ? static_cast<uint16_t>(run_blk + p.blk_idx) : kFlexSlabMalloc;
            uint64_t exp = p.w | kSnapshotBit;
            const bool acq = unit_table_[p.u].compare_exchange_strong(
                exp, p.w | kBusyBit, std::memory_order_acquire, std::memory_order_relaxed);
            if (!acq || !write_ok || IsUnitPinned(p.u) || park_sec_[p.u] != p.ps || epoch_aborted() ||
                unit_swap_protected(p.u)) {
                if (acq) {
                    if (!write_ok && !abort_all) park_sec_[p.u] = cur_now_sec + 90u;
                    SetUnitIncompressible(p.u, false);
                    UnlockUnit(p.u, p.w);
                }
                if (write_ok && blk != kFlexSlabMalloc) FreeSwapSlot(blk, sz_word);
                residency_.cancelled.fetch_add(1, std::memory_order_relaxed);
                continue;
            }
            const uint32_t sidx = AllocPackedSlot();
            if (sidx == UINT32_MAX) {
                SetUnitIncompressible(p.u, false);
                UnlockUnit(p.u, p.w);
                FreeSwapSlot(blk, sz_word);
                continue;
            }
            SetUnitIncompressible(p.u, false);
            packed_slots_[sidx].data = nullptr;
            packed_slots_[sidx].slab_idx = blk;
            packed_slots_[sidx].size = sz_word;
            packed_slots_[sidx].idle_reserve = false;
            (void)InitSlotMetaRef1(sidx);
            packed_slots_[sidx].state.store(1u, std::memory_order_release);
            park_sec_[p.u] = 0u;
            SetUnitTexCold(p.u, false);
            const uint64_t pw = (static_cast<uint64_t>(sidx) << kPhysShift) |
                                static_cast<uint64_t>(UnitState::Packed);
            packed_units_.fetch_add(1, std::memory_order_relaxed);
            total_packed_units_.fetch_add(1, std::memory_order_relaxed);
            packed_swap_units_.fetch_add(1, std::memory_order_relaxed);
            residency_.codec_tier_counts[static_cast<size_t>(p.tier)].fetch_add(1u, std::memory_order_relaxed);
            UnlockUnit(p.u, pw);
            FreePhys64K(p.phys);
            ++out_pass_packed;
            ++out_pass_comp_packed;
            if (is_helper) residency_.burst_packed_units.fetch_add(1, std::memory_order_relaxed);
        }
    };

    size_t attempts = 0u;
    uint64_t last_poll_ns = 0u;
    while (!epoch_aborted()) {
        const uint32_t cid = burst_work_->next_chunk.fetch_add(1u, std::memory_order_acq_rel);
        if (cid >= tot_chunks) break;
        const uint32_t* p_it = std::upper_bound(
            burst_work_->range_chunk_prefix, burst_work_->range_chunk_prefix + rcnt + 1u, cid);
        const size_t ri = static_cast<size_t>(p_it - burst_work_->range_chunk_prefix) - 1u;
        if (ri >= rcnt) break;
        const LazyRangeSnap& r = burst_work_->ranges[ri];
        const uint32_t local_c = cid - burst_work_->range_chunk_prefix[ri];
        const size_t rel_begin = static_cast<size_t>(local_c) * kBurstChunkUnits;
        const size_t rel_end = std::min(r.count, rel_begin + kBurstChunkUnits);

        for (size_t rel = rel_begin; rel < rel_end && !epoch_aborted(); ++rel) {
            const size_t u = r.first_unit + rel;
#if defined(__x86_64__) || defined(_M_X64)
            if (rel + 1u < rel_end) {
                const uint64_t nw = unit_table_[u + 1u].load(std::memory_order_relaxed);
                if (static_cast<UnitState>(nw & kStateMask) == UnitState::Parked) {
                    const uint8_t* npv = PhysViewPtr(static_cast<int64_t>(nw >> kPhysShift) << kUnitShift);
                    if (npv != nullptr) {
                        _mm_prefetch(reinterpret_cast<const char*>(npv), _MM_HINT_NTA);
                        _mm_prefetch(reinterpret_cast<const char*>(npv + 64u), _MM_HINT_NTA);
                    }
                }
            }
#endif
            if ((attempts++ & 63u) == 0u) {
                cur_now_ns = platform::NowNs();
                if (last_poll_ns == 0u || cur_now_ns >= last_poll_ns + 5'000'000ull) {
                    last_poll_ns = cur_now_ns;
                    cur_now_sec = static_cast<uint32_t>(
                        (cur_now_ns > launch_ns_ ? (cur_now_ns - launch_ns_) : 0ull) / 1'000'000'000ull) + 1u;
                    (void)sceKernelAvailableFlexibleMemorySize(&flex_avail);
                    refresh_flex_holes();
                    if (ps5_memory_query(&ms)) {
                        have_ms = true;
                        platform::UpdateCachedDmStats(ms.total_bytes, ms.free_bytes, ms.largest_bytes);
                    }
                }
            }

            const uint64_t w_peek = unit_table_[u].load(std::memory_order_relaxed);
            if (static_cast<UnitState>(w_peek & kStateMask) != UnitState::Parked) continue;
            const uint32_t ps = park_sec_[u].load(std::memory_order_relaxed);
            if (IsUnitPinned(u) || ps == 0u || ps == UINT32_MAX) continue;
            if (cur_transition && external_dm_waiters_.load(std::memory_order_relaxed) == 0u && ps > trans_sec) {
                continue;
            }

            const bool ext_wait_now = external_dm_waiters_.load(std::memory_order_relaxed) != 0u;
            const bool cur_emerg = ext_wait_now || (emergency_reclaim_waiters_.load(std::memory_order_relaxed) != 0u);
            const bool swap_ready = swap_preallocated_.load(std::memory_order_relaxed);
            const bool large_fat_or_pro = have_ms && ms.total_bytes >= (6144ull * mib);
            const uint32_t old_scene_live_thresh =
                (large_fat_or_pro && ms.free_bytes < (2560ull * mib)) ? 1280u : 2304u;
            const uint64_t flex_headroom_bytes =
                ((flex_avail > 224ull * mib) ? (flex_avail - 224ull * mib) : 0ull) + flex_hole_bytes;

            auto can_spill = [&](bool reuse, bool for_compressed = false) {
                if (!swap_ready && !cur_emerg) return false;
                const bool old_scene = cur_transition && ps <= trans_sec &&
                    dm_blocks_live_.load(std::memory_order_relaxed) >= old_scene_live_thresh;
                if (cur_transition && !ext_wait_now && !old_scene) return false;
                if (unit_swap_protected(u)) return false;
                const bool tight = have_ms && ms.free_bytes < 256u * mib;
                if (!for_compressed && !ext_wait_now && !tight && have_ms && ms.free_bytes >= (512ull << 20)) {
                    const uint64_t total_w = residency_.writes.load(std::memory_order_relaxed);
                    const uint64_t total_w_cap = (large_fat_or_pro && ms.free_bytes < (1408ull << 20)) ? 64000u : 28500u;
                    if (old_scene) {
                        uint32_t ep = trans_uncomp_epoch_.load(std::memory_order_relaxed);
                        if (ep != trans_sec) {
                            if (trans_uncomp_epoch_.compare_exchange_strong(ep, trans_sec, std::memory_order_acq_rel)) {
                                trans_uncomp_writes_.store(0u, std::memory_order_release);
                            }
                        }
                        if (ms.free_bytes >= (3072ull << 20) ||
                            trans_uncomp_writes_.load(std::memory_order_relaxed) >= 500u ||
                            uncomp_writes_total_.load(std::memory_order_relaxed) >= 3000u ||
                            total_w >= total_w_cap) {
                            return false;
                        }
                    } else {
                        const uint64_t live_uncomp = live_uncomp_swap_units_.load(std::memory_order_relaxed);
                        const uint64_t uncomp_cap = (large_fat_or_pro && ms.free_bytes < (1408ull << 20)) ? 20000u : 1500u;
                        const uint64_t uncomp_total_cap =
                            (large_fat_or_pro && ms.free_bytes < (1408ull << 20)) ? 24000u : 6000u;
                        if (live_uncomp >= uncomp_cap ||
                            uncomp_writes_total_.load(std::memory_order_relaxed) >= uncomp_total_cap ||
                            total_w >= total_w_cap) {
                            return false;
                        }
                    }
                }
                if (reuse) {
                    if (!swap_cache_) return false;
                    const auto block = swap_cache_->by_owner[u % SwapCache::kLines];
                    const auto& candidate = swap_cache_->retired[block % SwapCache::kLines];
                    return candidate.block == block && (candidate.tag & SwapCache::kOwnerMask) == u + 1;
                }
                const uint64_t t = platform::NowNs();
                const unsigned limit = swap_ready ? (old_scene ? 64u : 32u) : 8u;
                const uint64_t cur_win = swap_budget_window_ns_.load(std::memory_order_relaxed);
                const bool win_ok = (t >= cur_win + 16'000'000ull) ||
                                    (swap_budget_spent_.load(std::memory_order_relaxed) < limit);
                return win_ok && BackgroundWriteAllowed(t, have_ms ? ms.free_bytes : 0ull, cur_transition, false);
            };

            const bool known_incomp = IsUnitIncompressible(u);
            const bool is_texcold = IsUnitTexCold(u);
            const bool is_clean_ro_hint = (clean_ro_ != nullptr) && IsUnitCleanRo(u);
            const bool clean_ro_no_swap_ok =
                ext_wait_now || is_texcold || cur_emerg || cur_transition ||
                (history_[u].no_swap_until.load(std::memory_order_relaxed) <= cur_now_sec);
            const bool can_clean_ro = is_clean_ro_hint && clean_ro_no_swap_ok;
            const bool want_comp_swap = swap_ready && can_spill(false, true);
            const bool unit_swap_blocked = unit_swap_protected(u);
            const bool ext_fast_dm_ram = ext_wait_now && have_ms && ms.free_bytes >= (128ull * mib);
            const uint64_t dm_cur_limit =
                ext_wait_now ? (ext_fast_dm_ram ? (128ull * mib) : 0ull)
                             : (!swap_ready ? (192ull * mib) : (cur_transition ? (48ull * mib) : (16ull * mib)));
            const uint64_t packed_dm = packed_dm_bytes_.load(std::memory_order_relaxed);
            const bool can_ram_now =
                (flex_avail >= 228ull * mib) || (flex_hole_bytes >= 2ull * mib) ||
                ((!ext_wait_now || ext_fast_dm_ram) && packed_dm < dm_cur_limit);
            if (!can_clean_ro) {
                if (known_incomp) {
                    if (!can_spill(true) && !can_spill(false)) continue;
                } else if (!can_ram_now && !want_comp_swap && !can_spill(true) && !can_spill(false)) {
                    const int64_t peek_phys = static_cast<int64_t>(w_peek >> kPhysShift) << kUnitShift;
                    const uint8_t* pv = PhysViewPtr(peek_phys);
                    bool maybe_zero = false;
                    if (pv != nullptr) {
                        uint64_t q0 = 1, q1 = 1;
                        std::memcpy(&q0, pv, sizeof(q0));
                        std::memcpy(&q1, pv + (kUnitSize / 2u), sizeof(q1));
                        maybe_zero = (q0 == 0ull && q1 == 0ull);
                    }
                    if (!maybe_zero) continue;
                }
            }

            uint64_t w = 0;
            if (!TryLockForPack(u, w)) continue;
            if (static_cast<UnitState>(w & kStateMask) != UnitState::Parked ||
                IsUnitPinned(u) || park_sec_[u] != ps || epoch_aborted()) {
                UnlockUnit(u, w);
                continue;
            }
            const int64_t phys = static_cast<int64_t>(w >> kPhysShift) << kUnitShift;
            const uint8_t* src_page = PhysViewPtr(phys);
            void* priv_map = nullptr;
            if (src_page == nullptr) {
                if (sceKernelMapDirectMemory(&priv_map, kUnitSize, PS5_KERNEL_PROT_CPU_READ,
                                             0, phys, kUnitSize) != 0 || priv_map == nullptr) {
                    UnlockUnit(u, w);
                    continue;
                }
                src_page = static_cast<const uint8_t*>(priv_map);
            }
            CopyColdSourceToSnapshot(snapshot, src_page);
            const CleanRoMeta ro_meta =
                (clean_ro_ != nullptr && is_clean_ro_hint && clean_ro_no_swap_ok) ? clean_ro_[u] : CleanRoMeta{};
            if (priv_map != nullptr) {
                sceKernelMunmap(priv_map, kUnitSize);
            }

            unit_table_[u].store(w | kSnapshotBit, std::memory_order_release);
            bool incompressible = known_incomp;
            uint32_t comp_sz = 0u;
            uint8_t* dst_buf = nullptr;
            uint16_t dst_slab = kFlexSlabMalloc;
            bool got_dst = false;
            bool tried_swap = false;
            bool clear_stale_ro = false;
            PageCodec::Tier encoded_tier = PageCodec::Tier::Incompressible;
            PageCodec::Digest128 ksm_hash{};
            bool have_ksm_hash = false;

            if (IsAllZero64K(snapshot)) {
                incompressible = false;
                comp_sz = 0u;
                got_dst = true;
                encoded_tier = PageCodec::Tier::Zero;
            } else {
                if (ro_meta.tag_off != 0ull) {
                    const PageCodec::Digest128 sh = PageCodec::Hash128(snapshot);
                    if (sh.lo == ro_meta.hash_lo && sh.hi == ro_meta.hash_hi) {
                        incompressible = false;
                        comp_sz = kCleanRoMarker;
                        dst_slab = static_cast<uint16_t>((ro_meta.tag_off >> 56) - 1u);
                        dst_buf = reinterpret_cast<uint8_t*>(
                            static_cast<uintptr_t>(ro_meta.tag_off & 0x00FFFFFFFFFFFFFFull));
                        got_dst = true;
                    } else {
                        residency_.ro_changed.fetch_add(1, std::memory_order_relaxed);
                        clear_stale_ro = true;
                    }
                }
                const bool ram_budget_ok =
                    !got_dst && !known_incomp &&
                    (packed_bytes_.load(std::memory_order_relaxed) < kMaxPackedRamBytes);
                if (ram_budget_ok && (can_ram_now || want_comp_swap)) {
                    const PageCodec::EntropySample sample = PageCodec::EstimateEntropy(snapshot);
                    if (sample.high_entropy) {
                        incompressible = true;
                        encoded_tier = PageCodec::Tier::Incompressible;
                        residency_.codec_tier_counts[0].fetch_add(1u, std::memory_order_relaxed);
                    } else {
                        const uint64_t direct_flex_thresh =
                            (have_ms && ms.free_bytes < (2304ull * mib)) ? (160ull * mib) : (96ull * mib);
                        const bool prefer_swap_early =
                            want_comp_swap && !unit_swap_blocked &&
                            ((large_fat_or_pro && (flex_avail < (256ull * mib) || ms.free_bytes < (1792ull * mib))) ||
                             flex_headroom_bytes < direct_flex_thresh);
                        if (can_ram_now && !prefer_swap_early) {
                            ksm_hash = PageCodec::Hash128(snapshot);
                            have_ksm_hash = true;
                            uint32_t ksm_slot = UINT32_MAX;
                            uint32_t ksm_sz = 0u;
                            if (TryAttachKsmSlot(ksm_hash, snapshot, dec_ctx, gather_tmp, verify_buf,
                                                 ksm_slot, ksm_sz)) {
                                uint64_t exp = w | kSnapshotBit;
                                const bool acq = unit_table_[u].compare_exchange_strong(
                                    exp, w | kBusyBit, std::memory_order_acquire, std::memory_order_relaxed);
                                if (!acq || IsUnitPinned(u) || park_sec_[u] != ps || epoch_aborted()) {
                                    if (acq) UnlockUnit(u, w);
                                    ReleasePackedSlotRef(ksm_slot);
                                    residency_.cancelled.fetch_add(1, std::memory_order_relaxed);
                                    continue;
                                }
                                SetUnitIncompressible(u, false);
                                park_sec_[u] = 0u;
                                SetUnitTexCold(u, false);
                                const uint64_t packed_w = (static_cast<uint64_t>(ksm_slot) << kPhysShift) |
                                                          static_cast<uint64_t>(UnitState::Packed);
                                packed_units_.fetch_add(1, std::memory_order_relaxed);
                                total_packed_units_.fetch_add(1, std::memory_order_relaxed);
                                residency_.ksm_hits.fetch_add(1, std::memory_order_relaxed);
                                residency_.ksm_saved_bytes.fetch_add(ksm_sz, std::memory_order_relaxed);
                                UnlockUnit(u, packed_w);
                                FreePhys64K(phys);
                                ++out_pass_packed;
                                if (is_helper) residency_.burst_packed_units.fetch_add(1, std::memory_order_relaxed);
                                continue;
                            }
                        }

                        const PageCodec::Mode codec_mode =
                            (ext_wait_now || cur_emerg)
                                ? PageCodec::Mode::FastLatency
                                : ((cur_transition || want_comp_swap)
                                       ? PageCodec::Mode::MaxRatio
                                       : PageCodec::Mode::Balanced);
                        const PageCodec::EncodeResult enc = PageCodec::EncodePage(
                            snapshot, comp_tmp, comp_cap, enc_ctx, codec_mode, kMaxFlexBlock);
                        encoded_tier = enc.tier;
                        if (enc.tier == PageCodec::Tier::Zero) {
                            incompressible = false;
                            comp_sz = 0u;
                            got_dst = true;
                        } else if (enc.tier == PageCodec::Tier::Incompressible) {
                            incompressible = true;
                            residency_.codec_tier_counts[0].fetch_add(1u, std::memory_order_relaxed);
                        } else if (enc.encoded_size > 0u && enc.encoded_size <= kMaxFlexBlock) {
                            incompressible = false;
                            const uint32_t zsz = enc.encoded_size;
                            const uint32_t dm_max_zsz = ext_wait_now ? 24576u : 45056u;
                            const bool dm_cap_ok =
                                (!ext_wait_now || ext_fast_dm_ram) &&
                                (packed_dm_bytes_.load(std::memory_order_relaxed) < dm_cur_limit) &&
                                (!swap_ready || zsz <= dm_max_zsz);
                            const bool allow_burst = dm_cap_ok && (zsz <= kMaxFlexBlock);
                            const uint64_t cur_w = residency_.writes.load(std::memory_order_relaxed);
                            const uint32_t swap_max_zsz =
                                (cur_emerg || cur_transition || (have_ms && ms.free_bytes < (1536ull << 20)) ||
                                 cur_w >= 15000u)
                                    ? kMaxFlexBlock
                                    : 40960u;
                            const bool high_roi_comp_swap = want_comp_swap && (zsz <= swap_max_zsz);
                            const bool prefer_direct_comp_swap =
                                !(ext_fast_dm_ram && allow_burst) &&
                                high_roi_comp_swap && !unit_swap_blocked &&
                                ((large_fat_or_pro && (flex_avail < (256ull * mib) || ms.free_bytes < (1792ull * mib))) ||
                                 flex_headroom_bytes < direct_flex_thresh);
                            dst_buf = prefer_direct_comp_swap
                                          ? nullptr
                                          : FlexPackAlloc(u, comp_tmp, zsz, &dst_slab, &flex_avail,
                                                          allow_burst ? SlabGrowth::Regular : SlabGrowth::FlexOnly);
                            if (dst_buf != nullptr) {
                                comp_sz = zsz;
                                got_dst = true;
                            } else if (high_roi_comp_swap && !epoch_aborted() &&
                                       unit_table_[u].load(std::memory_order_acquire) == (w | kSnapshotBit)) {
                                const uint32_t aligned = (zsz + 15u) & ~15u;
                                if (comp_stream_off + aligned > eff_comp_stream_cap ||
                                    pending_comp_cnt >= kCompSwapItemCap) {
                                    flush_comp_swap_batch();
                                }
                                const uint8_t blk_idx = static_cast<uint8_t>(comp_stream_off >> kUnitShift);
                                const uint32_t off = static_cast<uint32_t>(comp_stream_off & (kUnitSize - 1u));
                                uint8_t* cdst = comp_swap_buf + comp_stream_off;
                                if (zsz >= 512u) PageCodec::StreamCopyCold(cdst, comp_tmp, zsz);
                                else std::memcpy(cdst, comp_tmp, zsz);
                                if (aligned > zsz) std::memset(cdst + zsz, 0, aligned - zsz);
                                pending_comp[pending_comp_cnt++] = {u, w, phys, ps, blk_idx, off, zsz, encoded_tier};
                                comp_stream_off += aligned;
                                if (pending_comp_cnt >= kCompSwapItemCap) {
                                    flush_comp_swap_batch();
                                }
                                continue;
                            }
                        }
                    }
                }
                if (!got_dst && !epoch_aborted() &&
                    unit_table_[u].load(std::memory_order_acquire) == (w | kSnapshotBit)) {
                    const uint16_t reuse = can_spill(true) ? TryReuseSwap(u, snapshot) : kFlexSlabMalloc;
                    if (reuse != kFlexSlabMalloc) {
                        comp_sz = kSwapSizeMarker;
                        dst_slab = reuse;
                        got_dst = true;
                    } else if ((incompressible || !swap_ready || cur_emerg || cur_transition) && can_spill(false)) {
                        if (swap_ready && !cur_emerg) {
                            if (pending_cnt >= eff_swap_batch) {
                                flush_swap_batch();
                            }
                            if (charge_swap_budget(1u, 64u)) {
                                PageCodec::StreamCopyCold(swap_batch_buf + pending_cnt * kUnitSize, snapshot, kUnitSize);
                                pending_swaps[pending_cnt++] = {u, w, phys, ps, incompressible};
                                if (pending_cnt >= eff_swap_batch) {
                                    flush_swap_batch();
                                }
                                continue;
                            }
                        }
                        if (charge_swap_budget(1u, 64u)) {
                            const uint16_t swap_blk = AllocSwapBlock();
                            if (swap_blk != kFlexSlabMalloc) {
                                tried_swap = true;
                                if (WriteSwap(swap_blk, u, snapshot)) {
                                    uncomp_writes_total_.fetch_add(1, std::memory_order_relaxed);
                                    comp_sz = kSwapSizeMarker;
                                    dst_slab = swap_blk;
                                    got_dst = true;
                                } else {
                                    FreeSwapBlock(swap_blk);
                                }
                            }
                        }
                    }
                }
            }

            uint64_t expected = w | kSnapshotBit;
            const bool acquired = unit_table_[u].compare_exchange_strong(
                expected, w | kBusyBit, std::memory_order_acquire, std::memory_order_relaxed);
            if (!acquired || IsUnitPinned(u) || park_sec_[u] != ps || epoch_aborted() ||
                ((comp_sz == kSwapSizeMarker || comp_sz == kCleanRoMarker) && unit_swap_protected(u))) {
                if (acquired) {
                    if (clear_stale_ro && clean_ro_ != nullptr) {
                        clean_ro_[u].tag_off = 0ull;
                        SetUnitCleanRo(u, false);
                    }
                    UnlockUnit(u, w);
                }
                if (comp_sz == kSwapSizeMarker) FreeSwapBlock(dst_slab);
                if (dst_buf && comp_sz != kCleanRoMarker) FlexPackFree(dst_buf, dst_slab, comp_sz);
                residency_.cancelled.fetch_add(1, std::memory_order_relaxed);
                continue;
            }
            if (clear_stale_ro && clean_ro_ != nullptr) {
                clean_ro_[u].tag_off = 0ull;
                SetUnitCleanRo(u, false);
            }
            SetUnitIncompressible(u, incompressible);
            if (!got_dst) {
                if (tried_swap) park_sec_[u] = cur_now_sec + 90u;
                UnlockUnit(u, w);
                continue;
            }
            const uint32_t slot_idx = AllocPackedSlot();
            if (slot_idx == UINT32_MAX) {
                UnlockUnit(u, w);
                if (comp_sz == kSwapSizeMarker) FreeSwapBlock(dst_slab);
                if (dst_buf && comp_sz != kCleanRoMarker) FlexPackFree(dst_buf, dst_slab, comp_sz);
                break;
            }
            packed_slots_[slot_idx].data = dst_buf;
            packed_slots_[slot_idx].slab_idx = dst_slab;
            packed_slots_[slot_idx].size = comp_sz;
            packed_slots_[slot_idx].idle_reserve = false;
            const uint32_t cur_gen = InitSlotMetaRef1(slot_idx);
            packed_slots_[slot_idx].state.store(1u, std::memory_order_release);

            park_sec_[u] = 0u;
            SetUnitTexCold(u, false);
            const uint64_t packed_w = (static_cast<uint64_t>(slot_idx) << kPhysShift) |
                                      static_cast<uint64_t>(UnitState::Packed);
            packed_units_.fetch_add(1, std::memory_order_relaxed);
            total_packed_units_.fetch_add(1, std::memory_order_relaxed);
            if (comp_sz == 0u) {
                packed_zero_units_.fetch_add(1, std::memory_order_relaxed);
                residency_.codec_tier_counts[static_cast<size_t>(PageCodec::Tier::Zero)].fetch_add(
                    1u, std::memory_order_relaxed);
            } else if (comp_sz == kCleanRoMarker) {
                packed_clean_ro_units_.fetch_add(1, std::memory_order_relaxed);
                residency_.clean_ro_discards.fetch_add(1, std::memory_order_relaxed);
            } else if (comp_sz == kSwapSizeMarker) {
                packed_swap_units_.fetch_add(1, std::memory_order_relaxed);
                live_uncomp_swap_units_.fetch_add(1, std::memory_order_relaxed);
            } else {
                packed_bytes_.fetch_add(comp_sz, std::memory_order_relaxed);
                residency_.codec_tier_counts[static_cast<size_t>(encoded_tier)].fetch_add(
                    1u, std::memory_order_relaxed);
                ++out_pass_comp_packed;
            }
            UnlockUnit(u, packed_w);
            FreePhys64K(phys);
            if (have_ksm_hash && dst_buf != nullptr && comp_sz > 0u && comp_sz != kCleanRoMarker &&
                !IsAnySwapSize(comp_sz)) {
                InsertKsmSlot(ksm_hash, slot_idx, cur_gen, comp_sz);
            }
            ++out_pass_packed;
            if (is_helper) residency_.burst_packed_units.fetch_add(1, std::memory_order_relaxed);
        }
    }
    flush_swap_batch();
    flush_comp_swap_batch();
}


} // namespace mariachii::memory
