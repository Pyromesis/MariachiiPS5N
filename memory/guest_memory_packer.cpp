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

void* GuestMemory::PackWorkerEntry(void* arg) {
    scePthreadSetaffinity(pthread_self(), 1ull << 12); // Isolated non-SMT CPU 12 (0 interference with Guest Cores 0-5 CPUs 0..11; yields to gpu_thread prio 384)
    scePthreadSetprio(pthread_self(), 710);
    platform::StallWatchdog::SetCurrentThreadName("guest-packer");
    static_cast<GuestMemory*>(arg)->PackWorkerLoop();
    return nullptr;
}


void GuestMemory::PackWorkerLoop() {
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
    constexpr size_t kSwapBatchMax = 8u; // 512 KiB sequential NVMe writes
    auto* swap_batch_buf = alloc_aligned_4k(kSwapBatchMax * kUnitSize);
    auto* comp_swap_buf = alloc_aligned_4k(kSwapBatchMax * kUnitSize);
    if (!enc_ctx.Init() || !dec_ctx.Init() || comp_tmp == nullptr || gather_tmp == nullptr ||
        snapshot == nullptr || verify_buf == nullptr || swap_batch_buf == nullptr || comp_swap_buf == nullptr) {
        std::free(comp_swap_buf);
        std::free(swap_batch_buf);
        std::free(verify_buf);
        std::free(snapshot);
        std::free(gather_tmp);
        std::free(comp_tmp);
        enc_ctx.Shutdown();
        return;
    }

    std::vector<size_t> park_cursors(kMaxLazyRanges, 0);
    std::vector<size_t> pack_cursors(kMaxLazyRanges, 0);
    std::vector<LazyRangeSnap> ranges(kMaxLazyRanges);
    size_t cached_range_cnt = 0;
    uint64_t cached_ranges_gen = 0;
    struct ps5_memory_stats cached_ms {};
    bool cached_have_ms = false;
    uint64_t last_ms_query_ns = 0;
    size_t range_rr = 0;
    size_t same_range_streak = 0;
    size_t idle_ranges_swept = 0;
    uint32_t last_log_sec = 0;
    uint32_t last_residency_log = 0;
    uint64_t budget_start = 0;
    uint32_t budget_spent = 0;
    uint64_t uncomp_writes = 0;
    uint32_t trans_uncomp_epoch = 0;
    uint32_t trans_uncomp_writes = 0;
    uint32_t comp_idle_streak = 0;
    // Scope pressure history to this worker so a soft restart never inherits another guest's backoff.
    ColdReserve reserve;
    uint64_t next_slab_compaction = 0;
    uint32_t gov_sec = 0u;
    uint64_t gov_refaults = 0u;
    uint64_t gov_unpacks = 0u;
    uint64_t gov_reads = 0u;
    uint32_t cold_maint_extra_age = 0u;
    uint32_t swap_backoff_until = 0u;
    uint32_t cold_maint_backoff_until = 0u;
    bool retry_emergency = false;
    InitSwapFile();
    constexpr size_t kPreallocChunkBytes = 4u * 1024u * 1024u;
    uint8_t* prealloc_zeros = nullptr;
    while (!stop_stock_.load(std::memory_order_acquire)) {
        // A checkpoint can borrow the packer's allocator only between passes.
        if (state_transfer_.load(std::memory_order_acquire)) {
            DrainBurstWorkers();
            unsigned draining = 1;
            state_transfer_.compare_exchange_strong(draining, 2, std::memory_order_acq_rel);
            while (state_transfer_.load(std::memory_order_acquire) == 2 &&
                   !stop_stock_.load(std::memory_order_acquire)) usleep(2000);
            continue;
        }
        // Incrementally finish one-time cold_swap.bin extent allocation without ever blocking PackWorkerLoop.
        if (swap_prealloc_blocks_.load(std::memory_order_relaxed) < kPreallocSwapBlocks &&
            emergency_reclaim_waiters_.load(std::memory_order_relaxed) == 0u &&
            external_dm_waiters_.load(std::memory_order_relaxed) == 0u &&
            host_io_active_.load(std::memory_order_acquire) == 0u) {
            if (!prealloc_zeros) {
                prealloc_zeros = alloc_aligned_4k(kPreallocChunkBytes);
                if (prealloc_zeros) std::memset(prealloc_zeros, 0, kPreallocChunkBytes);
            }
            if (prealloc_zeros) {
                GrowSwapPreallocStep(prealloc_zeros, kPreallocChunkBytes);
            }
        } else if (prealloc_zeros && swap_prealloc_blocks_.load(std::memory_order_relaxed) >= kPreallocSwapBlocks) {
            std::free(prealloc_zeros);
            prealloc_zeros = nullptr;
        }
        ReapPackedSlots();

        const uint64_t cur_gen = lazy_ranges_gen_.load(std::memory_order_acquire);
        if (cur_gen != cached_ranges_gen || cached_range_cnt == 0u) {
            cached_range_cnt = SnapshotLazyRanges(ranges.data());
            cached_ranges_gen = cur_gen;
            if (cached_range_cnt > 1u) {
                std::sort(ranges.begin(), ranges.begin() + static_cast<ptrdiff_t>(cached_range_cnt),
                          [](const LazyRangeSnap& a, const LazyRangeSnap& b) {
                              return (a.count != b.count) ? (a.count > b.count) : (a.slot < b.slot);
                          });
            }
        }
        const size_t range_cnt = cached_range_cnt;
        if (range_cnt == 0u) {
            usleep(2000);
            continue;
        }
        if (external_dm_waiters_.load(std::memory_order_acquire) != 0u &&
            ranges[range_rr % range_cnt].count < 4096u && ranges[0].count >= 4096u) {
            range_rr = 0u;
            same_range_streak = 0u;
        }
        const LazyRangeSnap& cur_r = ranges[range_rr % range_cnt];
        const uint64_t lva = cur_r.va;
        const size_t lfirst = cur_r.first_unit;
        const size_t lcount = cur_r.count;
        size_t& park_cursor = park_cursors[cur_r.slot];
        size_t& pack_cursor = pack_cursors[cur_r.slot];
        if (lcount == 0 || lfirst + lcount > kTotalUnits) {
            ++range_rr;
            same_range_streak = 0u;
            usleep(2000);
            continue;
        }

        const uint64_t now_ns = platform::NowNs();
#ifndef MARIACHII_PUBLIC_BUILD
        const uint32_t want_ballast_mib = HOT_PARAM(sim_dm_ballast_mib);
        if (want_ballast_mib != SimDmBallastMiB()) {
            (void)SyncSimDmBallast(want_ballast_mib);
            cached_have_ms = false;
        }
#endif
        const bool need_fresh_ms =
            !cached_have_ms || cur_r.count >= 256u ||
            (now_ns >= last_ms_query_ns + 20'000'000ull) ||
            emergency_reclaim_waiters_.load(std::memory_order_relaxed) != 0u ||
            external_dm_waiters_.load(std::memory_order_relaxed) != 0u;
        if (need_fresh_ms) {
            cached_have_ms = ps5_memory_query(&cached_ms);
            last_ms_query_ns = now_ns;
            SyncMemoryAccount();
            if (cached_have_ms) {
                platform::UpdateCachedDmStats(cached_ms.total_bytes, cached_ms.free_bytes, cached_ms.largest_bytes);
            }
        }
        struct ps5_memory_stats ms = cached_ms;
        const bool have_ms = cached_have_ms;
        const uint32_t elapsed_sec = static_cast<uint32_t>(
            (now_ns > launch_ns_ ? (now_ns - launch_ns_) : 0ull) / 1'000'000'000ull);
        const uint32_t now_sec = elapsed_sec + 1u; // Keep 0 reserved for "not parked"
        if (now_sec >= last_residency_log + 10u) {
            last_residency_log = now_sec;
#ifndef MARIACHII_PUBLIC_BUILD
            if (have_ms) {
                const auto inv = CountColdUnits(now_sec);
                platform::Log("memory: idle 64k elapsed_s=%u sim_mib=%u free_kib=%llu largest_kib=%llu "
                              "target_mib=%u mapped=%u parked=%u protected=%u young=%u poor_fit=%u "
                              "candidates=%u file_hints=%u reserve_live=%u all_packed_dm_kib=%llu",
                              elapsed_sec, SimDmBallastMiB(), static_cast<unsigned long long>(ms.free_bytes >> 10),
                              static_cast<unsigned long long>(ms.largest_bytes >> 10),
                              static_cast<unsigned>(ColdReserve::kTarget >> 20), inv.mapped, inv.parked,
                              inv.protected_units, inv.too_recent, inv.poor_fit, inv.candidates,
                              inv.file_hints, inv.reserve_live, static_cast<unsigned long long>(PackedDmBytes() >> 10));
            }
#endif
            LogResidency();
        }
        const uint32_t pmode = packer_mode_.load(std::memory_order_acquire);
        if (pmode == 2u) {
            usleep(500000);
            continue;
        }
        const bool aggressive_pack = (pmode == 1u);
        const bool transition = (scene_transition_reclaim_.load(std::memory_order_acquire) != 0u);
        const bool gameplay = !transition && !aggressive_pack && (elapsed_sec >= 85u ||
            (have_ms && SceneResidency::Early(steady_rendering_.load(std::memory_order_relaxed),
                                             ms.free_bytes, ms.largest_bytes, HOT_PARAM(scene_residency))));
        constexpr uint64_t mib = 1ull << 20;
        constexpr uint64_t kColdMaintWater = 6144ull * mib;    // 6.0 GiB boot/load headroom target
        constexpr uint64_t kCleanRoWater = 6656ull * mib;      // 6.5 GiB boot/load Clean-RO target
        if (now_sec < gov_sec) {
            gov_sec = now_sec;
            gov_refaults = residency_.refaults.load(std::memory_order_relaxed);
            gov_unpacks = unpack_faults_.load(std::memory_order_relaxed);
            gov_reads = residency_.reads.load(std::memory_order_relaxed);
            cold_maint_extra_age = 0u;
            swap_backoff_until = 0u;
            cold_maint_backoff_until = 0u;
        } else if (now_sec >= gov_sec + 10u) {
            const uint64_t cur_ref = residency_.refaults.load(std::memory_order_relaxed);
            const uint64_t cur_unp = unpack_faults_.load(std::memory_order_relaxed);
            const uint64_t cur_rds = residency_.reads.load(std::memory_order_relaxed);
            const uint64_t delta_ref = (cur_ref >= gov_refaults) ? (cur_ref - gov_refaults) : 0u;
            const uint64_t delta_unp = (cur_unp >= gov_unpacks) ? (cur_unp - gov_unpacks) : 0u;
            const uint64_t delta_rds = (cur_rds >= gov_reads) ? (cur_rds - gov_reads) : 0u;
            gov_sec = now_sec;
            gov_refaults = cur_ref;
            gov_unpacks = cur_unp;
            gov_reads = cur_rds;
            const bool below_low_dm = have_ms &&
                ms.free_bytes < ((ms.total_bytes >= 6144ull * mib ? 1792ull : 1536ull) * mib);
            const bool below_reclaim_target = have_ms && ms.total_bytes >= (6144ull * mib) &&
                                              ms.free_bytes < (1408ull * mib);
            if (below_reclaim_target) {
                cold_maint_extra_age = std::min<uint32_t>(4u, cold_maint_extra_age);
                swap_backoff_until = 0u;
                cold_maint_backoff_until = 0u;
            } else if (delta_ref > 8u || (!below_low_dm && (delta_unp > 32u || delta_rds > 8u))) {
                cold_maint_extra_age = std::min<uint32_t>(below_low_dm ? 10u : 40u, cold_maint_extra_age + 15u);
                swap_backoff_until = now_sec + (below_low_dm ? 8u : 30u);
                cold_maint_backoff_until = now_sec + (below_low_dm ? 8u : 30u);
            } else if (delta_ref > 4u || (!below_low_dm && (delta_unp > 12u || delta_rds > 3u))) {
                cold_maint_extra_age = std::min<uint32_t>(below_low_dm ? 8u : 25u, cold_maint_extra_age + 5u);
                if (swap_backoff_until < now_sec + 8u) swap_backoff_until = now_sec + 8u;
            } else if (delta_ref == 0u && (below_low_dm || (delta_unp == 0u && delta_rds == 0u)) && cold_maint_extra_age > 0u) {
                cold_maint_extra_age = (cold_maint_extra_age >= 5u) ? (cold_maint_extra_age - 5u) : 0u;
            }
        }
        const bool large_dm = have_ms && ms.total_bytes >= (6144ull * mib);
        const bool steady_active = steady_rendering_.load(std::memory_order_relaxed);
        const uint64_t eff_cold_maint_water = gameplay ? kGameplayColdWater : kColdMaintWater;
        const uint64_t eff_clean_ro_water = gameplay ? kGameplayColdExitWater : kCleanRoWater;
        const bool gameplay_cold_needed = UpdateGameplayColdBand(ms.free_bytes, gameplay);
        const uint64_t park_water = (transition ? 5120u : gameplay ? 320u : aggressive_pack ? 4096u : (large_dm && !steady_active ? 4096u : 2304u)) * mib;
        const uint64_t pack_water = (transition ? 4096u : gameplay ? 320u : aggressive_pack ? 2048u : (large_dm && !steady_active ? 3584u : 1792u)) * mib;
        const uint64_t high_water = (transition ? 4352u : gameplay ? 320u : aggressive_pack ? 2304u : (large_dm && !steady_active ? 4096u : 2048u)) * mib;
        const bool upper_dm_full = (dm_lower_blocks_live_.load(std::memory_order_relaxed) > 16u);
        const bool low_contig = (ms.largest_bytes < 24ull * 1024 * 1024);
        const uint32_t pool_free_subs_init = dm_free_subunits_.load(std::memory_order_relaxed);
        uint32_t pool_free_subs = pool_free_subs_init;
        const uint32_t waiters = emergency_reclaim_waiters_.load(std::memory_order_acquire);
        const uint32_t ext_waiters = external_dm_waiters_.load(std::memory_order_acquire);
        const bool emerg = (waiters != 0u) || (ext_waiters != 0u);
        if (emerg && ext_waiters == 0u && pool_free_subs >= waiters) {
            usleep(250);
            continue;
        }
        size_t flex_avail_pre = 0;
        (void)sceKernelAvailableFlexibleMemorySize(&flex_avail_pre);
        bool reuse_dm = false;
        auto calc_flex_holes = [&]() -> uint64_t {
            uint64_t holes = 0ull;
            reuse_dm = false;
            if (mutexes_ready_) pthread_mutex_lock(&flex_alloc_mtx_);
            for (size_t fi = 0; fi < kMaxFlexPackSlabs; ++fi) {
                const auto& sl = flex_slabs_[fi];
                if (!sl.pool.Base()) continue;
                if (sl.dm_phys < 0 && sl.dm_sub_count == 0u) {
                    holes += sl.pool.FreeBytes();
                } else if (sl.pool.FreeBytes() >= ColdReserve::kMaxPayload) {
                    reuse_dm = true;
                }
            }
            if (mutexes_ready_) pthread_mutex_unlock(&flex_alloc_mtx_);
            return holes;
        };
        uint64_t flex_hole_bytes = calc_flex_holes();
        const uint64_t flex_free_above_floor = (flex_avail_pre > 224ull * mib) ? (flex_avail_pre - 224ull * mib) : 0ull;
        uint64_t flex_headroom_bytes = flex_free_above_floor + flex_hole_bytes;
        const bool boot_flex_precool =
            have_ms && !emerg && !transition && !gameplay && elapsed_sec >= 15u &&
            dm_blocks_live_.load(std::memory_order_relaxed) >= 1792u &&
            flex_avail_pre >= 256ull * mib;
        const bool boot_ram_precool =
            have_ms && !emerg && !transition && !gameplay && !steady_active &&
            large_dm && elapsed_sec >= 18u && ms.free_bytes < (4096ull * mib);
        const bool gameplay_ram_precool =
            have_ms && !emerg && !transition && gameplay && large_dm &&
            ms.free_bytes < (1536ull * mib);
        const uint64_t write_count = residency_.writes.load(std::memory_order_relaxed);
        const uint64_t last_read = last_swap_read_ns_.load(std::memory_order_relaxed);
        const bool idle = reserve.Update(have_ms && gameplay, ms.free_bytes, now_ns,
                                         unpack_faults_.load(std::memory_order_relaxed),
                                         residency_.reserve_faults.load(std::memory_order_relaxed)) &&
            !emerg && elapsed_sec >= 8u &&
            now_ns >= last_read && now_ns - last_read >= ColdReserve::kQuietNs &&
            !swap_readers_.load(std::memory_order_acquire) &&
            !host_io_active_.load(std::memory_order_acquire);
        const bool returning = have_ms && gameplay && !emerg &&
                               ms.free_bytes >= std::max<uint64_t>(park_water, 1664ull * mib) &&
                               reserve.Returning(now_ns);
        const bool writes_quiet =
            !swap_readers_.load(std::memory_order_acquire) &&
            (ext_waiters != 0u || now_ns >= write_after_ns_.load(std::memory_order_relaxed)) &&
            (last_read == 0u || now_ns < last_read || now_ns - last_read >= 25'000'000ull);
        const bool below_reclaim_floor = large_dm && ms.free_bytes < (1408ull * mib) && write_count < 64000u && writes_quiet;
        const bool storage_capped = gameplay && !below_reclaim_floor &&
                                    (returning || ms.free_bytes >= kGameplaySwapCapWater ||
                                     ColdReserve::StorageCapped(ms.free_bytes, write_count));
        const bool regroup = returning && ms.free_bytes < kGameplayColdExitWater &&
                             packed_dm_bytes_.load(std::memory_order_relaxed);
        int regroup_delay_ms = 3;
        if (regroup || (idle && now_ns >= next_slab_compaction && packed_dm_bytes_.load(std::memory_order_relaxed))) {
            const auto before = packed_dm_bytes_.load(std::memory_order_relaxed);
            const size_t moved = CompactPackedDm(gather_tmp, ranges.data(), range_cnt, ColdReserve::kBatch, regroup);
            const auto after = packed_dm_bytes_.load(std::memory_order_relaxed);
            residency_.ram_relocated.fetch_add(moved, std::memory_order_relaxed);
            if (after < before) {
                residency_.ram_returned.fetch_add(before - after, std::memory_order_relaxed);
                regroup_delay_ms = 1;
            }
            next_slab_compaction = now_ns + (moved ? 50'000'000ull : ColdReserve::kQuietNs);
        }
        const auto held_slabs = packed_dm_bytes_.load(std::memory_order_relaxed);
        const auto slab_budget = ColdReserve::SlabBudget(ms.free_bytes);
        const bool recover_holes = idle && storage_capped && held_slabs &&
            held_slabs + 2 * kFlexPackSlabBytes >= slab_budget && pool_free_subs > kDmBlockUnits;
        const bool reserve_only = idle && storage_capped &&
            (flex_headroom_bytes >= 2ull * mib || reuse_dm || held_slabs < slab_budget || recover_holes);
        const bool normal_maint =
            have_ms && !emerg && !transition && !storage_capped && elapsed_sec >= 8u &&
            (now_sec >= cold_maint_backoff_until || (large_dm && ms.free_bytes < (1536ull * mib)) || ext_waiters != 0u) &&
            (gameplay ? gameplay_cold_needed : (ms.free_bytes < kCleanRoWater || boot_flex_precool || boot_ram_precool));
        const bool cold_maint = normal_maint || reserve_only;
        const uint64_t flex_rot_thresh = (ms.free_bytes < eff_clean_ro_water) ? (96ull * mib) : (80ull * mib);
        const bool urgent_flex_reclaim =
            large_dm &&
            swap_preallocated_.load(std::memory_order_relaxed) &&
            (flex_avail_pre < 192ull * mib) &&
            (flex_slab_bytes_.load(std::memory_order_relaxed) > 0u);
        const bool host_io_quiet_or_bypass =
            (host_io_active_.load(std::memory_order_acquire) == 0u) ||
            (!reserve_only && ((large_dm && ms.free_bytes < (1792ull * mib)) || urgent_flex_reclaim || ext_waiters != 0u));
        const bool swap_backoff_bypass =
            (now_sec >= swap_backoff_until) || (large_dm && ms.free_bytes < (1536ull * mib)) || ext_waiters != 0u;
        const bool need_flex_rotate =
            urgent_flex_reclaim ||
            (have_ms && !emerg && !transition &&
             swap_preallocated_.load(std::memory_order_relaxed) &&
             ms.free_bytes < eff_cold_maint_water &&
             flex_headroom_bytes < flex_rot_thresh &&
             swap_backoff_bypass &&
             host_io_quiet_or_bypass);
        const uint64_t pdm_drain_floor =
            gameplay_ram_precool ? ((ms.free_bytes < (1344ull * mib)) ? (256ull * mib) : (320ull * mib)) : 0ull;
        const bool need_dm_drain =
            urgent_flex_reclaim ||
            (have_ms && (!emerg || ext_waiters != 0u) && !transition && !reserve_only && !returning &&
             BackgroundWriteAllowed(now_ns, ms.free_bytes, false, gameplay) &&
             swap_preallocated_.load(std::memory_order_relaxed) &&
             (packed_dm_bytes_.load(std::memory_order_relaxed) > pdm_drain_floor || need_flex_rotate) &&
             swap_backoff_bypass &&
             host_io_quiet_or_bypass);
        const bool texcold_flex_only = false;
        const bool frag_danger = (ms.largest_bytes < 16ull * 1024 * 1024 && ms.free_bytes < 768ull * 1024 * 1024);
        const bool tight_dm_or_frag =
            ext_waiters != 0u || (large_dm && (ms.free_bytes < (1536ull * mib) || ms.largest_bytes < (32ull * mib)));
        const uint32_t cold_compact_at = reserve_only ? 512u : 128u;
        const bool fat_gameplay_frag =
            have_ms && ms.total_bytes >= (6144ull * mib) &&
            (ms.free_bytes < (1792ull * mib) || ms.largest_bytes < (64ull * mib)) &&
            pool_free_subs >= 128u;
        const bool pool_bloated = recover_holes || (pool_free_subs >= 2048u) ||
                                  (pool_free_subs >= 1024u && (ms.free_bytes < 512ull * 1024 * 1024 || ms.largest_bytes < 32ull * 1024 * 1024)) ||
                                  (upper_dm_full && pool_free_subs >= 512u) ||
                                  (emerg && pool_free_subs >= (ext_waiters != 0u ? 1u : 512u)) ||
                                  (tight_dm_or_frag && pool_free_subs >= 16u) ||
                                  (frag_danger && pool_free_subs >= 128u) ||
                                  fat_gameplay_frag ||
                                  (cold_maint && pool_free_subs >= cold_compact_at) ||
                                  (transition && pool_free_subs >= 64u);
        if (!emerg) retry_emergency = false;
        if (!have_ms || (!emerg && !transition && !cold_maint && !need_dm_drain &&
            (elapsed_sec < 8u || (ms.free_bytes >= park_water && !pool_bloated && !frag_danger)))) {
            range_rr = 0u;
            same_range_streak = 0u;
            idle_ranges_swept = 0u;
            const int idle_ms = (large_dm && ms.free_bytes < (1536ull * mib))
                                    ? 1
                                    : ((large_dm && ms.free_bytes < (1792ull * mib))
                                           ? 4
                                           : (regroup ? regroup_delay_ms : 50));
            for (int sl = 0; sl < idle_ms && !stop_stock_.load(std::memory_order_acquire) &&
                             emergency_reclaim_waiters_.load(std::memory_order_acquire) == 0u &&
                             external_dm_waiters_.load(std::memory_order_acquire) == 0u &&
                             scene_transition_reclaim_.load(std::memory_order_acquire) == 0u; ++sl) {
                usleep(1000);
            }
            continue;
        }
        const uint64_t urgent_water = (gameplay ? 224u : 448u) * mib;
        const bool urgent = emerg || transition || ms.free_bytes < urgent_water;
        const bool critical = emerg || transition || ms.free_bytes < 128u * mib ||
                              (ms.free_bytes < 256u * mib && ms.largest_bytes < 8u * mib);
        const bool force_cold =
            ((ext_waiters != 0u) && (!steady_active || ms.free_bytes < (384ull * mib))) ||
            (emerg && retry_emergency);
        if (!emerg && !transition && !critical && !(large_dm && ms.free_bytes < (1792ull * mib)) &&
            !(large_dm && flex_avail_pre < (192ull * mib)) && host_io_active_.load(std::memory_order_acquire) != 0u) {
            usleep(2000);
            continue;
        }
        if (ext_waiters != 0u || ((emerg || transition || ms.free_bytes < 224ull * 1024 * 1024) && pool_free_subs >= 256u)) {
            int64_t sphys = -1;
            while (PopStockUnit(&sphys)) {
                FreePhys64K(sphys);
            }
            pool_free_subs = dm_free_subunits_.load(std::memory_order_relaxed);
        }
        const int base_pack_prio = emerg ? 590 : (transition ? 600 : (critical ? 610 : (urgent ? 660 : 720)));
        scePthreadSetprio(pthread_self(), base_pack_prio);
        uint64_t pass_parked = 0;
        uint64_t pass_packed = 0;
        uint64_t pass_comp_packed = 0;
        uint64_t pass_compacted = 0;
        const auto keep_warm = [&] {
            const auto reserve_mib = SceneResidency::ParkReserve(
                steady_rendering_.load(std::memory_order_relaxed), ms.largest_bytes,
                HOT_PARAM(scene_residency), HOT_PARAM(dm_park_under_mib));
            return KeepActiveMappings(gameplay, emerg, ms.free_bytes, ms.largest_bytes, reserve_mib);
        };

        const uint64_t min_flex_compact_holes = (flex_avail_pre < (192ull * mib)) ? (4ull * mib) : (16ull * mib);
        if (have_ms && flex_hole_bytes >= min_flex_compact_holes && flex_avail_pre < (224ull * mib) &&
            packed_bytes_.load(std::memory_order_relaxed) > 0u && !stop_stock_.load(std::memory_order_acquire)) {
            const size_t moved_flex = CompactPackedDm(
                gather_tmp, ranges.data(), range_cnt, ColdReserve::kBatch, /*returning=*/false, /*compact_flex=*/true);
            if (moved_flex > 0u) {
                residency_.ram_relocated.fetch_add(moved_flex, std::memory_order_relaxed);
                (void)sceKernelAvailableFlexibleMemorySize(&flex_avail_pre);
                flex_hole_bytes = calc_flex_holes();
                flex_headroom_bytes =
                    ((flex_avail_pre > 224ull * mib) ? (flex_avail_pre - 224ull * mib) : 0ull) + flex_hole_bytes;
            }
        }

        if (need_dm_drain && (urgent_flex_reclaim || !keep_warm()) && !stop_stock_.load(std::memory_order_acquire)) {
            const uint64_t dm_now_ns = platform::NowNs();
            const uint64_t dm_last_rd = last_swap_read_ns_.load(std::memory_order_relaxed);
            const uint64_t pdm_cur = packed_dm_bytes_.load(std::memory_order_relaxed);
            const bool reads_quiet = (dm_last_rd == 0u || dm_now_ns < dm_last_rd ||
                                      dm_now_ns - dm_last_rd >= 50'000'000ull);
            const bool allow_drain_now =
                (urgent_flex_reclaim && residency_.writes.load(std::memory_order_relaxed) < kSpeculativeWriteLimit) ||
                ((reads_quiet || flex_headroom_bytes < (64ull * mib) || pdm_cur > (64ull * mib) ||
                  ms.free_bytes < (1024ull * mib)) &&
                 BackgroundWriteAllowed(dm_now_ns, ms.free_bytes, false, gameplay));
            if (allow_drain_now && (pdm_cur > 0u || need_flex_rotate)) {
                const size_t drained = DrainPackedDmToSwapStep(
                    &dec_ctx, gather_tmp, comp_tmp, comp_swap_buf, kSwapBatchMax,
                    ranges.data(), range_cnt, now_sec, ms.free_bytes,
                    urgent_flex_reclaim ? 32u : (need_flex_rotate ? 8u : 4u),
                    urgent_flex_reclaim ? 512u : ((pdm_cur > (48ull * mib) || flex_headroom_bytes < (80ull * mib)) ? 192u : 64u),
                    !urgent_flex_reclaim,
                    need_flex_rotate,
                    gameplay,
                    urgent_flex_reclaim);
                pass_packed += drained;
                if (drained > 0u) {
                    (void)sceKernelAvailableFlexibleMemorySize(&flex_avail_pre);
                    flex_hole_bytes = calc_flex_holes();
                    flex_headroom_bytes =
                        ((flex_avail_pre > 224ull * mib) ? (flex_avail_pre - 224ull * mib) : 0ull) + flex_hole_bytes;
                    if (ps5_memory_query(&ms)) {
                        platform::UpdateCachedDmStats(ms.total_bytes, ms.free_bytes, ms.largest_bytes);
                    }
                }
            }
        }

        if (pool_bloated || ext_waiters != 0u) {
            const uint32_t tight_compact_max = (pool_free_subs >= 1024u) ? 64u : 32u;
            const uint32_t fat_compact_max = (ms.largest_bytes < (32ull * mib) || ms.free_bytes < (1536ull * mib)) ? 32u : 16u;
            const uint32_t compact_max = (ext_waiters != 0u) ? 64u
                                               : (emerg ? ((pool_free_subs >= 1024u) ? 64u : 32u)
                                               : (transition ? 384u
                                               : (critical ? ((pool_free_subs >= 4096u) ? 128u : ((pool_free_subs >= 1024u) ? 64u : 32u))
                                                           : (tight_dm_or_frag ? tight_compact_max
                                                           : (urgent ? ((pool_free_subs >= 4096u) ? 64u : 32u)
                                                                     : (fat_gameplay_frag ? fat_compact_max
                                                                                          : (pool_free_subs >= 4096u ? 16u : 4u)))))));
            pass_compacted = CompactNearlyEmptyDmBlocks(
                reserve_only ? 16u : compact_max,
                !reserve_only && (ext_waiters != 0u || critical || (urgent && pool_free_subs >= 1024u) || upper_dm_full || low_contig || tight_dm_or_frag) &&
                    (emerg || transition || tight_dm_or_frag || host_io_active_.load(std::memory_order_acquire) == 0u),
                critical || tight_dm_or_frag);
            if (pass_compacted > 0u && ps5_memory_query(&ms)) {
                platform::UpdateCachedDmStats(ms.total_bytes, ms.free_bytes, ms.largest_bytes);
            }
            const size_t keep = (ext_waiters != 0u) ? 0u
                                : tight_dm_or_frag ? 0u
                                : emerg ? 64u : recover_holes ? kDmBlockUnits
                                : (frag_danger || cold_maint || fat_gameplay_frag) ? 128u : 512u;
            if (!transition && (ext_waiters != 0u || emerg || tight_dm_or_frag || frag_danger || cold_maint || fat_gameplay_frag || ms.free_bytes < 768ull * 1024 * 1024) &&
                dm_free_subunits_.load(std::memory_order_relaxed) > keep) {
                const size_t limit = (ext_waiters != 0u || emerg || tight_dm_or_frag) ? 8192u : recover_holes ? ColdReserve::kBatch
                                                        : (critical || frag_danger || fat_gameplay_frag) ? 4096u : 1024u;
                const size_t rel_s = ReleaseTrappedDmSubunits(limit, keep);
                if (rel_s > 0u && ps5_memory_query(&ms)) {
                    platform::UpdateCachedDmStats(ms.total_bytes, ms.free_bytes, ms.largest_bytes);
                }
            }
        }
        if (!emerg && ((!cold_maint && !need_dm_drain) || (!pool_bloated && !reserve_only && keep_warm())) &&
            (!transition || transition_pass_done_.load(std::memory_order_relaxed) != 0u) &&
            ms.free_bytes >= park_water) {
            if (pass_compacted > 0u && now_sec >= last_log_sec + 5u) {
                last_log_sec = now_sec;
                platform::Log("memory: zstd1_packer | dm_free=%llu MiB largest=%llu MiB blocks=%u(pool=%u MiB, comp=%llu) | packed=%llu units (%.0f MiB -> %.0f MiB RAM, zero=%llu swap=%llu) | unpacks=%llu",
                              static_cast<unsigned long long>(ms.free_bytes >> 20),
                              static_cast<unsigned long long>(ms.largest_bytes >> 20),
                              dm_blocks_live_.load(std::memory_order_relaxed),
                              dm_free_subunits_.load(std::memory_order_relaxed) / 16u,
                              static_cast<unsigned long long>(compacted_blocks_.load(std::memory_order_relaxed)),
                              static_cast<unsigned long long>(packed_units_.load(std::memory_order_relaxed)),
                              static_cast<double>(packed_units_.load(std::memory_order_relaxed)) / 16.0,
                              static_cast<double>(packed_bytes_.load(std::memory_order_relaxed)) / (1024.0 * 1024.0),
                              static_cast<unsigned long long>(packed_zero_units_.load(std::memory_order_relaxed)),
                              static_cast<unsigned long long>(packed_swap_units_.load(std::memory_order_relaxed)),
                              static_cast<unsigned long long>(unpack_faults_.load(std::memory_order_relaxed)));
            }
            for (int sl = 0; sl < (regroup ? regroup_delay_ms : 60) && !stop_stock_.load(std::memory_order_acquire) &&
                             emergency_reclaim_waiters_.load(std::memory_order_acquire) == 0u &&
                             external_dm_waiters_.load(std::memory_order_acquire) == 0u &&
                             (scene_transition_reclaim_.load(std::memory_order_acquire) == 0u ||
                              transition_pass_done_.load(std::memory_order_relaxed) != 0u); ++sl) {
                usleep(1000);
            }
            continue;
        }

        // Pass 1: Park Warm lazy-heap units below park_water in batched 8 MiB runs.
        const bool instant_reclaim = (ext_waiters != 0u) || (large_dm && ms.free_bytes < (1536ull * mib));
        const bool low_load_reclaim = !gameplay ? (boot_ram_precool || ms.free_bytes < (2560ull * mib))
                                                : (large_dm ? (ms.free_bytes < (1792ull * mib)) : (ms.free_bytes < (1280ull * mib)));
        const size_t max_park_chunks = (ext_waiters != 0u) ? 64u
                                             : ((reserve_only || keep_warm()) ? 0u
                                             : (instant_reclaim ? 32u
                                             : (emerg ? (force_cold ? 1u : 8u)
                                             : (transition ? ((ms.free_bytes < 512ull * 1024 * 1024) ? 16u : 0u)
                                                           : (critical ? 16u
                                                                       : (boot_ram_precool ? 48u
                                                                       : (urgent || low_load_reclaim ? 12u : 4u)))))));
        const size_t park_start_rel = (park_cursor >= lcount) ? 0u : park_cursor;
        size_t park_scanned = 0;
        size_t park_chunks = 0;
        while (park_chunks < max_park_chunks && park_scanned < lcount && !stop_stock_.load(std::memory_order_acquire) &&
               ((large_dm && ms.free_bytes < (1792ull * mib)) || ext_waiters != 0u || host_io_active_.load(std::memory_order_acquire) == 0u)) {
            pthread_mutex_lock(&park_io_mtx_);
            packer_parking_.store(1u, std::memory_order_seq_cst);
            if (!(large_dm && ms.free_bytes < (1792ull * mib)) && ext_waiters == 0u &&
                host_io_active_.load(std::memory_order_seq_cst) != 0u) {
                packer_parking_.store(0u, std::memory_order_release);
                pthread_mutex_unlock(&park_io_mtx_);
                break;
            }
            if (park_cursor >= lcount) park_cursor = 0;
            const size_t rel0 = park_cursor;
            const size_t cap_run = (!instant_reclaim && !emerg && !transition && !critical && cold_maint)
                                       ? (boot_ram_precool ? 64u : 16u)
                                       : 128u;
            const size_t max_run = (lcount - rel0 < cap_run) ? (lcount - rel0) : cap_run;
            park_cursor += max_run;
            park_scanned += max_run;

            size_t run_start = 0;
            bool parked_any = false;
            auto park_blocked_by_cd = [&](size_t uid) -> bool {
                if (IsUnitPinned(uid) || park_sec_[uid] == UINT32_MAX) return true;
                if (texcold_flex_only && !IsUnitTexCold(uid)) return true;
                return !force_cold && park_sec_[uid] > now_sec;
            };
            while (run_start < max_run) {
                const size_t u0 = lfirst + rel0 + run_start;
                if (park_blocked_by_cd(u0)) {
                    ++run_start;
                    continue;
                }
                const uint64_t w0 = unit_table_[u0].load(std::memory_order_relaxed);
                if (static_cast<UnitState>(w0 & kStateMask) != UnitState::Warm) {
                    ++run_start;
                    continue;
                }
                const bool bump_prio = (base_pack_prio > 599);
                if (bump_prio) {
                    scePthreadSetaffinity(pthread_self(), (1ull << 12) | (1ull << 5));
                    scePthreadSetprio(pthread_self(), 599);
                }
                uint64_t lw0 = 0;
                if (!TryLockUnit(u0, lw0)) {
                    if (bump_prio) {
                        scePthreadSetprio(pthread_self(), base_pack_prio);
                        scePthreadSetaffinity(pthread_self(), 1ull << 12);
                    }
                    ++run_start;
                    continue;
                }
                if (static_cast<UnitState>(lw0 & kStateMask) != UnitState::Warm ||
                    park_blocked_by_cd(u0)) {
                    UnlockUnit(u0, lw0);
                    if (bump_prio) {
                        scePthreadSetprio(pthread_self(), base_pack_prio);
                        scePthreadSetaffinity(pthread_self(), 1ull << 12);
                    }
                    ++run_start;
                    continue;
                }
                uint64_t run_words[128];
                run_words[0] = lw0;
                size_t run = 1;
                while (run < cap_run && run_start + run < max_run) {
                    const size_t uk = u0 + run;
                    if (park_blocked_by_cd(uk)) break;
                    uint64_t wk = 0;
                    if (!TryLockUnit(uk, wk)) break;
                    if (static_cast<UnitState>(wk & kStateMask) != UnitState::Warm ||
                        park_blocked_by_cd(uk)) {
                        UnlockUnit(uk, wk);
                        break;
                    }
                    run_words[run++] = wk;
                }
                const bool parked = ReserveUnitViews(u0, run, run_words, fastmem_base_ + lva + (rel0 + run_start) * kUnitSize);
                for (size_t k = 0; k < run; ++k) {
                    if (parked) {
                        park_sec_[u0 + k] = now_sec;
                        RecordPrefetchWasted(u0 + k);
                        SetUnitIncompressible(u0 + k, false);
                        const uint64_t pw = (run_words[k] & ~kStateMask) | static_cast<uint64_t>(UnitState::Parked);
                        UnlockUnit(u0 + k, pw);
                        ++pass_parked;
                        parked_any = true;
                    } else {
                        UnlockUnit(u0 + k, run_words[k]);
                    }
                }
                if (bump_prio) {
                    scePthreadSetprio(pthread_self(), base_pack_prio);
                    scePthreadSetaffinity(pthread_self(), 1ull << 12);
                }
                run_start += run;
            }
            packer_parking_.store(0u, std::memory_order_release);
            pthread_mutex_unlock(&park_io_mtx_);
            if (parked_any) {
                ++park_chunks;
                if (!instant_reclaim && !emerg && !transition &&
                    emergency_reclaim_waiters_.load(std::memory_order_relaxed) == 0u) {
                    const bool fast_cold = cold_maint && ms.free_bytes < eff_clean_ro_water;
                    usleep(critical ? 1500 : (fast_cold ? 1500 : (urgent ? 2500 : 6000)));
                }
            }
        }

        // Pass 2: Burst-parallel (during transition / external-DM) or steady single-packer Pass 2.
        const uint32_t trans_sec = transition_start_sec_.load(std::memory_order_acquire);
        bool cur_emerg = emerg;
        const bool cur_transition = transition;
        size_t scanned_total = 0;
        size_t attempts = 0;
        size_t max_attempts = 0;
        size_t flex_avail = 0;
        (void)sceKernelAvailableFlexibleMemorySize(&flex_avail);
        auto transition_changed = [&] {
            return (scene_transition_reclaim_.load(std::memory_order_acquire) != 0) != cur_transition ||
                   (cur_transition && (transition_start_sec_.load(std::memory_order_acquire) != trans_sec ||
                                       transition_reset_cursor_.load(std::memory_order_acquire) != 0u));
        };

        if (IsBurstEligible()) {
            bool should_arm = (ext_waiters != 0u);
            if (cur_transition && transition_reset_cursor_.exchange(0u, std::memory_order_acq_rel) != 0u) {
                for (size_t& pc : pack_cursors) pc = 0;
                should_arm = true;
            } else if (ext_waiters != 0u && pass_parked > 0u) {
                pack_cursor = park_start_rel;
            }
            if (should_arm || burst_work_ == nullptr || burst_work_->total_chunks.load(std::memory_order_acquire) == 0u) {
                ArmBurstWork(cur_transition, ext_waiters != 0u, should_arm && cur_transition);
                WakeBurstHelpers();
            }
            if (burst_work_ != nullptr &&
                burst_work_arming_.load(std::memory_order_acquire) == 0u) {
                burst_work_readers_.fetch_add(1u, std::memory_order_seq_cst);
                if (burst_work_arming_.load(std::memory_order_seq_cst) == 0u &&
                    burst_work_->next_chunk.load(std::memory_order_acquire) <
                        burst_work_->total_chunks.load(std::memory_order_acquire)) {
                    const uint64_t my_epoch = burst_work_->epoch.load(std::memory_order_acquire);
                    RunBurstChunks(my_epoch, /*is_helper=*/false, enc_ctx, dec_ctx, comp_tmp, comp_cap,
                                   gather_tmp, snapshot, verify_buf, swap_batch_buf, comp_swap_buf,
                                   pass_packed, pass_comp_packed);
                }
                burst_work_readers_.fetch_sub(1u, std::memory_order_acq_rel);
            }
            DrainBurstWorkers();
            scePthreadSetprio(pthread_self(), base_pack_prio);
            scanned_total = lcount;
        } else {
        if (transition && transition_reset_cursor_.exchange(0u, std::memory_order_acq_rel) != 0u) {
            for (size_t& pc : pack_cursors) pc = 0;
        } else if (ext_waiters != 0u && pass_parked > 0u) {
            pack_cursor = park_start_rel;
        }
        const bool pure_boot_precool = boot_flex_precool && !boot_ram_precool && ms.free_bytes >= eff_cold_maint_water;
        const bool zero_age_reclaim = (ext_waiters != 0u) || emerg ||
                                      (large_dm && ms.free_bytes < (256ull * mib)) ||
                                      (large_dm && !steady_active && ms.free_bytes < (512ull * mib));
        const uint32_t cold_maint_gen_age =
            zero_age_reclaim
                ? 0u
                : ((large_dm && ms.free_bytes < (512ull * mib))
                       ? 2u
                       : ((large_dm && ms.free_bytes < (1024ull * mib))
                              ? 3u
                              : ((large_dm && ms.free_bytes < (1792ull * mib))
                                     ? 5u
                                     : (boot_ram_precool
                                            ? 5u
                                            : (((gameplay && !low_load_reclaim) ? 24u : (low_load_reclaim ? 6u : (pure_boot_precool ? 25u : 10u))) + cold_maint_extra_age)))));
        const uint32_t pack_age = (emerg || transition || zero_age_reclaim) ? 0u : (critical ? 1u : (cold_maint ? cold_maint_gen_age : (gameplay ? 50u : (urgent ? 8u : 15u))));
        max_attempts = (ext_waiters != 0u) ? 32768u : reserve_only ? ColdReserve::kBatch : transition ? 32768u : (emerg ? 4096u : (critical ? 2048u : (urgent ? 1024u : (cold_maint ? ((gameplay && !low_load_reclaim) ? 4096u : ((ms.free_bytes < eff_clean_ro_water) ? 8192u : 4096u)) : 384u))));
        const size_t pace_mask = (cold_maint && ms.free_bytes < eff_clean_ro_water) ? 255u : ((urgent || cold_maint) ? 127u : 7u);
        uint32_t cur_now_sec = now_sec;
        size_t last_query_attempts = 0;
        struct PendingSwap {
            size_t u = 0;
            uint64_t w = 0;
            int64_t phys = -1;
            uint32_t ps = 0;
            bool incompressible = false;
        };
        PendingSwap pending_swaps[kSwapBatchMax]{};
        size_t pending_cnt = 0u;
        constexpr size_t kCompSwapItemCap = 128u;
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
        const uint64_t pass2_writes = residency_.writes.load(std::memory_order_relaxed);
        const bool cur_high_writes = pass2_writes >= 20000u;
        const bool fat_recovery_pace = large_dm && ms.free_bytes < (1408ull * mib) && pass2_writes < 64000u;
        const size_t eff_swap_batch =
            (!cur_emerg && !cur_transition && cur_high_writes)
                ? ((pass2_writes >= 30500u && !fat_recovery_pace) ? 2u : 4u)
                : kSwapBatchMax;
        const size_t eff_comp_stream_cap = eff_swap_batch * kUnitSize;
        auto unit_swap_protected = [&](size_t uid) -> bool {
            if (history_[uid].no_swap_until.load(std::memory_order_relaxed) <= cur_now_sec) return false;
            if (external_dm_waiters_.load(std::memory_order_relaxed) != 0u &&
                ms.free_bytes < (128ull * mib)) {
                const uint32_t ts = history_[uid].touch_sec.load(std::memory_order_relaxed);
                return ts > trans_sec && cur_now_sec < ts + 20u;
            }
            if (force_cold) return false;
            return true;
        };
        auto flush_swap_batch = [&]() {
            if (pending_cnt == 0u) return;
            const size_t n = pending_cnt;
            pending_cnt = 0u;
            const bool abort_all = transition_changed() || stop_stock_.load(std::memory_order_acquire);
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
                    if (!cur_emerg && residency_.writes.load(std::memory_order_relaxed) >= kSpeculativeWriteLimit)
                        residency_.image_spills.fetch_add(n, std::memory_order_relaxed);
                    if (WriteSwapRun(run_blk, run_units, n, swap_batch_buf)) {
                        for (size_t k = 0; k < n; ++k) write_ok[k] = true;
                        uncomp_writes += n;
                        uncomp_writes_total_.fetch_add(n, std::memory_order_relaxed);
                        if (cur_transition) trans_uncomp_writes += static_cast<uint32_t>(n);
                        if (!cur_emerg && n >= eff_swap_batch) {
                            const uint64_t cur_tw = residency_.writes.load(std::memory_order_relaxed);
                            const unsigned pace_us = cur_transition ? 2000u
                                                   : (cur_tw >= 30500u ? (fat_recovery_pace ? 2500u : 6000u)
                                                   : (cur_tw >= 16384u ? 4000u : 2000u));
                            usleep(pace_us);
                        }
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
                        if (!cur_emerg && residency_.writes.load(std::memory_order_relaxed) >= kSpeculativeWriteLimit)
                            residency_.image_spills.fetch_add(1, std::memory_order_relaxed);
                        if (WriteSwap(sb, pending_swaps[k].u, swap_batch_buf + k * kUnitSize)) {
                            blks[k] = sb;
                            write_ok[k] = true;
                            ++uncomp_writes;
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
                if (!acq || !write_ok[k] || IsUnitPinned(p.u) || park_sec_[p.u] != p.ps || transition_changed() ||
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
                ++pass_packed;
                if (cur_emerg) {
                    residency_.emergency_packed.fetch_add(1, std::memory_order_relaxed);
                    residency_.emergency_spills.fetch_add(1, std::memory_order_relaxed);
                }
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
            const bool abort_all = transition_changed() || stop_stock_.load(std::memory_order_acquire);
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
                    if (!cur_emerg && residency_.writes.load(std::memory_order_relaxed) >= kSpeculativeWriteLimit)
                        residency_.image_spills.fetch_add(nblks, std::memory_order_relaxed);
                    if (WriteSwapRun(run_blk, comp_units, nblks, comp_swap_buf)) {
                        write_ok = true;
                        budget_spent += static_cast<uint32_t>(nblks);
                        if (!cur_emerg && !cur_transition && nblks >= eff_swap_batch) {
                            const uint64_t cur_tw = residency_.writes.load(std::memory_order_relaxed);
                            usleep(cur_tw >= 30500u ? (fat_recovery_pace ? 2500u : 6000u) : (cur_tw >= 16384u ? 4000u : 2000u));
                        }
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
                if (!acq || !write_ok || IsUnitPinned(p.u) || park_sec_[p.u] != p.ps || transition_changed() ||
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
                ++pass_packed;
                ++pass_comp_packed;
            }
        };
        if (cur_emerg || cur_transition || ms.free_bytes < pack_water || cold_maint)
        for (size_t scanned = 0; scanned < lcount && attempts < max_attempts && !stop_stock_.load(std::memory_order_acquire); ++scanned) {
            if ((scanned & 255u) == 0u && transition_changed()) break;
            if ((scanned & 63u) == 0u && IsBurstEligible()) break;
            if (reserve_only && (scanned & 63u) == 0u &&
                (unpack_faults_.load(std::memory_order_relaxed) != reserve.last_faults ||
                 swap_readers_.load(std::memory_order_acquire) ||
                 emergency_reclaim_waiters_.load(std::memory_order_acquire) ||
                 external_dm_waiters_.load(std::memory_order_acquire))) break;
            if (cur_emerg && external_dm_waiters_.load(std::memory_order_acquire) == 0u &&
                dm_free_subunits_.load(std::memory_order_relaxed) >=
                    emergency_reclaim_waiters_.load(std::memory_order_acquire)) break;
            if (!cur_emerg && !cur_transition && !critical &&
                !(ms.total_bytes >= (6144ull * mib) && (ms.free_bytes < (1792ull * mib) || flex_avail < (192ull * mib))) &&
                host_io_active_.load(std::memory_order_acquire) != 0u) break;
            scanned_total = scanned + 1u;
            if (attempts >= last_query_attempts + (cur_transition ? 256u : 64u)) {
                last_query_attempts = attempts;
                if (!cur_emerg && (emergency_reclaim_waiters_.load(std::memory_order_acquire) > 0u ||
                                   external_dm_waiters_.load(std::memory_order_acquire) > 0u)) {
                    cur_emerg = true;
                    scePthreadSetprio(pthread_self(), 590);
                }
                if (!cur_transition && scene_transition_reclaim_.load(std::memory_order_acquire) != 0u) {
                    break;
                }
                const uint64_t t_now = platform::NowNs();
                cur_now_sec = static_cast<uint32_t>(
                    (t_now > launch_ns_ ? (t_now - launch_ns_) : 0ull) / 1'000'000'000ull) + 1u;
                (void)sceKernelAvailableFlexibleMemorySize(&flex_avail);
                flex_hole_bytes = calc_flex_holes();
                flex_headroom_bytes =
                    ((flex_avail > 224ull * mib) ? (flex_avail - 224ull * mib) : 0ull) + flex_hole_bytes;
                if (ps5_memory_query(&ms)) {
                    platform::UpdateCachedDmStats(ms.total_bytes, ms.free_bytes, ms.largest_bytes);
                    if (!cur_emerg && !cur_transition && !cold_maint && ms.free_bytes >= high_water) {
                        break;
                    }
                    if (cold_maint && !cur_emerg && ms.free_bytes >= eff_clean_ro_water &&
                        flex_avail < 240ull * mib) {
                        break;
                    }
                }
            }
            if (pack_cursor >= lcount) pack_cursor = 0;
            const size_t u = lfirst + pack_cursor++;
#if defined(__x86_64__) || defined(_M_X64)
            if (pack_cursor < lcount) {
                const uint64_t nw = unit_table_[lfirst + pack_cursor].load(std::memory_order_relaxed);
                if (static_cast<UnitState>(nw & kStateMask) == UnitState::Parked) {
                    const uint8_t* npv = PhysViewPtr(static_cast<int64_t>(nw >> kPhysShift) << kUnitShift);
                    if (npv != nullptr) {
                        _mm_prefetch(reinterpret_cast<const char*>(npv), _MM_HINT_NTA);
                        _mm_prefetch(reinterpret_cast<const char*>(npv + 64u), _MM_HINT_NTA);
                    }
                }
            }
#endif
            const bool is_texcold = IsUnitTexCold(u);
            const uint64_t w_peek = unit_table_[u].load(std::memory_order_relaxed);
            if (static_cast<UnitState>(w_peek & kStateMask) != UnitState::Parked) continue;
            const uint32_t ps = park_sec_[u];
            const bool large_fat_or_pro = have_ms && ms.total_bytes >= (6144ull * mib);
            const uint32_t scene_live_thresh =
                (large_fat_or_pro && ms.free_bytes < (2560ull * mib)) ? 1280u : 2048u;
            const uint32_t old_scene_live_thresh =
                (large_fat_or_pro && ms.free_bytes < (2560ull * mib)) ? 1280u : 2304u;
            const bool stale_prev_scene =
                !cur_transition && !cur_emerg && trans_sec != 0u && ps != 0u && ps <= trans_sec &&
                cur_now_sec >= trans_sec + 4u &&
                dm_blocks_live_.load(std::memory_order_relaxed) >= scene_live_thresh;
            const uint32_t cur_pack_age =
                (cur_emerg || cur_transition) ? 0u
                : (stale_prev_scene ? 4u : (is_texcold ? (flex_avail >= 228ull * mib ? 2u : 4u) : pack_age));
            if (IsUnitPinned(u) || ps == 0u || ps == UINT32_MAX || cur_now_sec < ps + cur_pack_age) continue;
            if (cur_transition && !cur_emerg && ps > trans_sec) continue;
            if (reserve_only && !ColdReserve::Eligible(
                    cur_now_sec, ps, history_[u].no_swap_until.load(std::memory_order_relaxed))) continue;
            if (reserve_only && flex_headroom_bytes < 2ull * mib && IsolatedParkedPage(w_peek)) continue;

            const bool swap_ready = swap_preallocated_.load(std::memory_order_relaxed);
            auto can_spill = [&](bool reuse, bool for_compressed = false) {
                if (reserve_only) return false;
                if ((texcold_flex_only || (!swap_ready && cold_maint && ms.free_bytes >= urgent_water)) && !cur_emerg)
                    return false;
                const bool pass2_large_dm = have_ms && ms.total_bytes >= (6144ull * mib);
                const bool pass2_ext_wait = external_dm_waiters_.load(std::memory_order_relaxed) != 0u;
                const bool pass2_zero_age = pass2_ext_wait || cur_emerg ||
                                            (pass2_large_dm && !steady_rendering_.load(std::memory_order_relaxed) &&
                                             ms.free_bytes < (512ull * mib));
                const bool pass2_instant = pass2_ext_wait || (pass2_large_dm && ms.free_bytes < (1536ull * mib));
                if (!cur_emerg && !cur_transition && !stale_prev_scene && !pass2_instant &&
                    cur_now_sec < swap_backoff_until && ms.free_bytes >= urgent_water)
                    return false;
                const bool tex = IsUnitTexCold(u);
                const bool old_scene = cur_transition && ps <= trans_sec &&
                    dm_blocks_live_.load(std::memory_order_relaxed) >= old_scene_live_thresh;
                if (cur_emerg) {
                    if (pass2_ext_wait) {
                    } else {
                        return force_cold && emergency_reclaim_waiters_.load(std::memory_order_acquire);
                    }
                }
                if (cur_transition && !old_scene) return false;
                if (unit_swap_protected(u)) return false;
                const bool tight = ms.free_bytes < 256 * mib;
                if (!for_compressed && !pass2_ext_wait && !tight && ms.free_bytes >= (512ull << 20)) {
                    const uint64_t total_w = residency_.writes.load(std::memory_order_relaxed);
                    const uint64_t total_w_cap = (pass2_large_dm && ms.free_bytes < (1408ull << 20)) ? 64000u : 28500u;
                    if (old_scene) {
                        if (trans_uncomp_epoch != trans_sec) {
                            trans_uncomp_epoch = trans_sec;
                            trans_uncomp_writes = 0u;
                        }
                        if (ms.free_bytes >= (3072ull << 20) || trans_uncomp_writes >= 500u ||
                            uncomp_writes >= 3000u || total_w >= total_w_cap) {
                            return false;
                        }
                    } else {
                        const uint64_t live_uncomp = live_uncomp_swap_units_.load(std::memory_order_relaxed);
                        const uint64_t uncomp_cap =
                            (pass2_large_dm && ms.free_bytes < (1408ull << 20))
                                ? 20000u
                                : ((elapsed_sec >= 115u && comp_idle_streak >= 3u &&
                                    ms.free_bytes < (5888ull << 20) && total_w < 28500u)
                                       ? 6000u
                                       : 1500u);
                        if (live_uncomp >= uncomp_cap || uncomp_writes >= ((pass2_large_dm && ms.free_bytes < (1408ull << 20)) ? 24000u : 6000u) || total_w >= total_w_cap) {
                            return false;
                        }
                    }
                }
                const bool comfortable_gameplay_dm =
                    gameplay && !cur_emerg && !cur_transition && !stale_prev_scene &&
                    !tex && pass2_large_dm && ms.free_bytes >= (1792ull * mib) &&
                    ms.largest_bytes >= (64ull * mib);
                const uint32_t base_age = comfortable_gameplay_dm
                                              ? (for_compressed ? 36u : 45u)
                                              : (pass2_zero_age
                                                     ? 0u
                                                     : ((pass2_large_dm && ms.free_bytes < (1792ull << 20))
                                                            ? (for_compressed ? 5u : 8u)
                                                            : (for_compressed ? (ms.free_bytes < (2560ull << 20) ? 8u : 16u) : 28u)));
                const bool fast_stale_comp = stale_prev_scene && for_compressed;
                const uint32_t eff_extra_age =
                    (pass2_zero_age || pass2_instant) ? 0u
                    : ((pass2_large_dm && ms.free_bytes < (1792ull << 20)) ? std::min<uint32_t>(cold_maint_extra_age, 2u) : cold_maint_extra_age);
                const uint32_t age = old_scene ? 2u
                                               : (fast_stale_comp ? 4u
                                                                  : (tex ? (pass2_zero_age ? 0u : ((pass2_large_dm && ms.free_bytes < (1792ull << 20)) ? (for_compressed ? 4u : 6u) : (for_compressed ? 24u : 36u)))
                                                                         : ((tight || pass2_zero_age) ? 0u : (base_age + eff_extra_age))));
                if (cur_now_sec < ps + age) return false;
                if (reuse) {
                    if (!swap_cache_) return false;
                    const auto block = swap_cache_->by_owner[u % SwapCache::kLines];
                    const auto& candidate = swap_cache_->retired[block % SwapCache::kLines];
                    return candidate.block == block && (candidate.tag & SwapCache::kOwnerMask) == u + 1;
                }
                const uint64_t t = platform::NowNs();
                if (t - budget_start >= 16'000'000ull) {
                    budget_start = t;
                    budget_spent = 0;
                }
                const unsigned base_limit =
                    swap_ready ? (old_scene ? 64u : (fast_stale_comp ? 48u : ((tight || tex) ? 32u : 24u)))
                               : (old_scene ? 8u : (fast_stale_comp ? 6u : (tight ? 4u : 2u)));
                const unsigned limit =
                    (!cur_emerg && residency_.writes.load(std::memory_order_relaxed) >= 30500u &&
                     !fat_recovery_pace && base_limit > 8u)
                        ? 8u
                        : base_limit;
                return budget_spent < limit && !keep_warm() &&
                       BackgroundWriteAllowed(t, ms.free_bytes, cur_transition, gameplay);
            };
            const bool known_incomp = IsUnitIncompressible(u);
            const bool is_clean_ro_hint = (clean_ro_ != nullptr) && IsUnitCleanRo(u);
            const uint32_t clean_ro_age = is_texcold ? 2u : 4u;
            const bool clean_ro_no_swap_ok =
                force_cold || is_texcold || cur_emerg || cur_transition ||
                (history_[u].no_swap_until.load(std::memory_order_relaxed) <= cur_now_sec);
            const bool can_clean_ro =
                is_clean_ro_hint && clean_ro_no_swap_ok &&
                (cur_emerg || cur_transition || cur_now_sec >= ps + clean_ro_age);
            const uint64_t cur_t_ns = platform::NowNs();
            const uint64_t last_rd_ns = last_swap_read_ns_.load(std::memory_order_relaxed);
            const bool swap_active_reads = (last_rd_ns != 0u && cur_t_ns >= last_rd_ns &&
                                            cur_t_ns - last_rd_ns < 250'000'000ull);
            const bool ext_comp_allow =
                external_dm_waiters_.load(std::memory_order_relaxed) != 0u;
            const bool want_comp_swap =
                swap_ready && (!cur_emerg || ext_comp_allow) && can_spill(false, true);
            const bool unit_swap_blocked = unit_swap_protected(u);
            const bool ext_wait_now = external_dm_waiters_.load(std::memory_order_relaxed) != 0u;
            const bool ext_fast_dm_ram = ext_wait_now && ms.free_bytes >= (128ull * mib);
            const bool dm_burst_mode = !swap_ready || cur_emerg || cur_transition || swap_active_reads;
            const bool write_budget_left =
                residency_.writes.load(std::memory_order_relaxed) < 30200u;
            const uint64_t boot_dm_cap = boot_ram_precool
                                             ? std::min<uint64_t>(384ull * mib, ColdReserve::SlabBudget(ms.free_bytes))
                                             : 0ull;
            const uint64_t gameplay_dm_cap = gameplay_ram_precool ? (448ull * mib) : 0ull;
            const uint64_t dm_cur_limit =
                ext_wait_now ? (ext_fast_dm_ram ? (128ull * mib) : 0ull)
                : (!swap_ready ? (192ull * mib)
                : cur_emerg ? (16ull * mib)
                : cur_transition ? (48ull * mib)
                : (boot_dm_cap > 0ull) ? boot_dm_cap
                : (gameplay_dm_cap > 0ull) ? gameplay_dm_cap
                : (dm_burst_mode && !unit_swap_blocked && write_budget_left) ? (16ull * mib)
                : 0ull);
            const uint64_t packed_dm = packed_dm_bytes_.load(std::memory_order_relaxed);
            const uint64_t page_bit = 1ull << (u & 63u);
            if (reserve_only && (large_payload_bits_[u >> 6].load(std::memory_order_relaxed) & page_bit)) continue;
            const bool slab_room = reserve_only && (reuse_dm || packed_dm < ColdReserve::SlabBudget(ms.free_bytes));
            const bool can_ram_now =
                (flex_avail >= 228ull * mib) || (flex_hole_bytes >= 2ull * mib) || slab_room ||
                (!reserve_only && (!ext_wait_now || ext_fast_dm_ram) && packed_dm < dm_cur_limit);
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
            ++attempts;
            if (!instant_reclaim && !urgent && !critical && !cur_emerg && !cur_transition && (attempts & pace_mask) == 0u) {
                usleep(1000);
            }

            uint64_t w = 0;
            if (!TryLockForPack(u, w)) continue;
            if (static_cast<UnitState>(w & kStateMask) != UnitState::Parked ||
                IsUnitPinned(u) || park_sec_[u] != ps || transition_changed()) {
                UnlockUnit(u, w);
                continue;
            }
            const int64_t phys = static_cast<int64_t>(w >> kPhysShift) << kUnitShift;
            const uint8_t* src_page = PhysViewPtr(phys);
            bool used_pack_staging = false;
            if (src_page == nullptr) {
                void* sva = pack_staging_;
                if (sceKernelMapDirectMemory(&sva, kUnitSize, PS5_KERNEL_PROT_CPU_READ,
                                             PS5_KERNEL_MAP_FIXED, phys, kUnitSize) != 0) {
                    UnlockUnit(u, w);
                    continue;
                }
                src_page = pack_staging_;
                used_pack_staging = true;
            }
            CopyColdSourceToSnapshot(snapshot, src_page);
            const CleanRoMeta ro_meta =
                (clean_ro_ != nullptr && is_clean_ro_hint && clean_ro_no_swap_ok) ? clean_ro_[u] : CleanRoMeta{};
            if (used_pack_staging) {
                void* unmap_va = pack_staging_;
                sceKernelReserveVirtualRange(&unmap_va, kUnitSize, PS5_KERNEL_MAP_FIXED, kUnitSize);
            }
            unit_table_[u].store(w | kSnapshotBit, std::memory_order_release);
            bool incompressible = known_incomp;
            uint32_t comp_sz = 0;
            uint8_t* dst_buf = nullptr;
            uint16_t dst_slab = kFlexSlabMalloc;
            bool got_dst = false;
            bool tried_swap = false;
            bool clear_stale_ro = false;
            bool large_payload = false;
            bool reserve_full = false;
            PageCodec::Tier encoded_tier = PageCodec::Tier::Incompressible;
            PageCodec::Digest128 ksm_hash{};
            bool have_ksm_hash = false;
            constexpr uint64_t kMaxPackedRamBytes = 3072ull * 1024 * 1024;
            constexpr uint32_t kMaxFlexBlock = PackedSlab::kMaxPayload;
            if (IsAllZero64K(snapshot)) {
                incompressible = false;
                comp_sz = 0;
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
                if (reserve_only && ram_budget_ok && can_ram_now) {
                    static_assert(IdlePage::kLimit + IdlePage::kMaskBytes <= kUnitSize);
                    const uint32_t size = IdlePage::Store(snapshot, comp_tmp, comp_tmp + IdlePage::kLimit);
                    large_payload = !size;
                    if (size) {
                        dst_buf = FlexPackAlloc(u, comp_tmp, size, &dst_slab, &flex_avail,
                                                slab_room ? SlabGrowth::Reserve : SlabGrowth::FlexOnly);
                        reserve_full = dst_buf == nullptr;
                        if (dst_buf) {
                            comp_sz = size;
                            got_dst = true;
                        }
                    }
                } else if (!reserve_only && ram_budget_ok && (can_ram_now || want_comp_swap)) {
                    const PageCodec::EntropySample sample = PageCodec::EstimateEntropy(snapshot);
                    if (sample.high_entropy) {
                        incompressible = true;
                        encoded_tier = PageCodec::Tier::Incompressible;
                        residency_.codec_tier_counts[0].fetch_add(1u, std::memory_order_relaxed);
                    } else {
                        const uint64_t direct_flex_thresh =
                            (ms.free_bytes < eff_clean_ro_water) ? (160ull * mib) : (96ull * mib);
                        const bool ksm_prefer_swap =
                            want_comp_swap && !unit_swap_blocked &&
                            (stale_prev_scene ||
                             (large_fat_or_pro && (flex_avail < (256ull * mib) || ms.free_bytes < (1792ull * mib))) ||
                             flex_headroom_bytes < direct_flex_thresh);
                        if (can_ram_now && !ksm_prefer_swap) {
                            ksm_hash = PageCodec::Hash128(snapshot);
                            have_ksm_hash = true;
                            uint32_t ksm_slot = UINT32_MAX;
                            uint32_t ksm_sz = 0u;
                            if (TryAttachKsmSlot(ksm_hash, snapshot, dec_ctx, gather_tmp, verify_buf,
                                                 ksm_slot, ksm_sz)) {
                                uint64_t exp = w | kSnapshotBit;
                                const bool acq = unit_table_[u].compare_exchange_strong(
                                    exp, w | kBusyBit, std::memory_order_acquire, std::memory_order_relaxed);
                                if (!acq || IsUnitPinned(u) || park_sec_[u] != ps || transition_changed()) {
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
                                ++pass_packed;
                                continue;
                            }
                        }
                        const PageCodec::Mode codec_mode =
                            (ext_wait_now || cur_emerg)
                                ? PageCodec::Mode::FastLatency
                                : ((cur_transition || stale_prev_scene || want_comp_swap || cold_maint)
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
                            const uint32_t dm_max_zsz =
                                ext_wait_now ? 24576u
                                             : (dm_burst_mode ? 45056u
                                                              : (boot_ram_precool ? 40960u
                                                                                  : (gameplay_ram_precool ? 24576u : 20480u)));
                            const bool dm_cap_ok =
                                (!ext_wait_now || ext_fast_dm_ram) &&
                                (packed_dm_bytes_.load(std::memory_order_relaxed) < dm_cur_limit) &&
                                (!swap_ready || zsz <= dm_max_zsz);
                            const uint32_t cold_dm_max =
                                (!swap_ready || ms.free_bytes < 3584ull * mib) ? 45056u : 36864u;
                            const bool allow_burst =
                                !texcold_flex_only && dm_cap_ok &&
                                (zsz <= kMaxFlexBlock &&
                                 (cur_emerg || cur_transition ||
                                  (boot_ram_precool && zsz <= dm_max_zsz) ||
                                  (gameplay_ram_precool && zsz <= dm_max_zsz) ||
                                  (cold_maint && ms.free_bytes < eff_cold_maint_water && zsz <= cold_dm_max) ||
                                  (ms.free_bytes < high_water &&
                                   (ms.free_bytes >= 512ull * 1024 * 1024 || zsz <= 32768u))));
                            const uint64_t cur_w = residency_.writes.load(std::memory_order_relaxed);
                            const uint32_t swap_max_zsz =
                                (cur_emerg || cur_transition || ms.free_bytes < (1536ull << 20) ||
                                 cur_w >= 15000u || comp_idle_streak >= 2u)
                                    ? kMaxFlexBlock
                                    : 40960u;
                            const bool high_roi_comp_swap = want_comp_swap && (zsz <= swap_max_zsz);
                            const bool prefer_direct_comp_swap =
                                !(ext_fast_dm_ram && allow_burst) &&
                                !(boot_ram_precool && allow_burst && ms.free_bytes >= (1792ull * mib)) &&
                                !(gameplay_ram_precool && allow_burst) &&
                                high_roi_comp_swap && !unit_swap_blocked &&
                                (stale_prev_scene ||
                                 (large_fat_or_pro && (flex_avail < (256ull * mib) || ms.free_bytes < (1792ull * mib))) ||
                                 flex_headroom_bytes < direct_flex_thresh);
                            dst_buf = prefer_direct_comp_swap
                                          ? nullptr
                                          : FlexPackAlloc(u, comp_tmp, zsz, &dst_slab, &flex_avail,
                                                          allow_burst ? SlabGrowth::Regular : SlabGrowth::FlexOnly);
                            if (dst_buf != nullptr) {
                                comp_sz = zsz;
                                got_dst = true;
                            } else if (high_roi_comp_swap && !transition_changed() &&
                                       unit_table_[u].load(std::memory_order_acquire) == (w | kSnapshotBit)) {
                                const uint32_t aligned = (zsz + 15u) & ~15u;
                                if (comp_stream_off + aligned > eff_comp_stream_cap || pending_comp_cnt >= kCompSwapItemCap) {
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
                if (!got_dst && !transition_changed() &&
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
                            PageCodec::StreamCopyCold(swap_batch_buf + pending_cnt * kUnitSize, snapshot, kUnitSize);
                            pending_swaps[pending_cnt++] = {u, w, phys, ps, incompressible};
                            ++budget_spent;
                            if (pending_cnt >= eff_swap_batch) {
                                flush_swap_batch();
                            }
                            continue;
                        }
                        const uint16_t swap_blk = AllocSwapBlock();
                        if (swap_blk != kFlexSlabMalloc) {
                            ++budget_spent;
                            tried_swap = true;
                            if (!cur_emerg && residency_.writes.load(std::memory_order_relaxed) >= kSpeculativeWriteLimit)
                                residency_.image_spills.fetch_add(1, std::memory_order_relaxed);
                            if (WriteSwap(swap_blk, u, snapshot)) {
                                ++uncomp_writes;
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

            uint64_t expected = w | kSnapshotBit;
            const bool acquired = unit_table_[u].compare_exchange_strong(
                expected, w | kBusyBit, std::memory_order_acquire, std::memory_order_relaxed);
            if (!acquired || IsUnitPinned(u) || park_sec_[u] != ps || transition_changed() ||
                ((comp_sz == kSwapSizeMarker || comp_sz == kCleanRoMarker) &&
                 unit_swap_protected(u))) {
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
                if (large_payload)
                    large_payload_bits_[u >> 6].fetch_or(page_bit, std::memory_order_relaxed);
                if (tried_swap) park_sec_[u] = cur_now_sec + 90u;
                UnlockUnit(u, w);
                if (reserve_full) break;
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
            packed_slots_[slot_idx].idle_reserve = reserve_only;
            const uint32_t cur_gen = InitSlotMetaRef1(slot_idx);
            packed_slots_[slot_idx].state.store(1u, std::memory_order_release);

            park_sec_[u] = 0u;
            SetUnitTexCold(u, false);
            const uint64_t packed_w = (static_cast<uint64_t>(slot_idx) << kPhysShift) |
                                      (reserve_only ? kReserveRamBit : 0u) |
                                      static_cast<uint64_t>(UnitState::Packed);
            packed_units_.fetch_add(1, std::memory_order_relaxed);
            total_packed_units_.fetch_add(1, std::memory_order_relaxed);
            if (comp_sz == 0) {
                packed_zero_units_.fetch_add(1, std::memory_order_relaxed);
                if (!reserve_only) {
                    residency_.codec_tier_counts[static_cast<size_t>(PageCodec::Tier::Zero)].fetch_add(
                        1u, std::memory_order_relaxed);
                }
            } else if (comp_sz == kCleanRoMarker) {
                packed_clean_ro_units_.fetch_add(1, std::memory_order_relaxed);
                residency_.clean_ro_discards.fetch_add(1, std::memory_order_relaxed);
            } else if (comp_sz == kSwapSizeMarker) {
                packed_swap_units_.fetch_add(1, std::memory_order_relaxed);
                live_uncomp_swap_units_.fetch_add(1, std::memory_order_relaxed);
            } else {
                packed_bytes_.fetch_add(comp_sz, std::memory_order_relaxed);
                if (!reserve_only) {
                    residency_.codec_tier_counts[static_cast<size_t>(encoded_tier)].fetch_add(
                        1u, std::memory_order_relaxed);
                }
                ++pass_comp_packed;
            }
            UnlockUnit(u, packed_w);
            FreePhys64K(phys);
            if (have_ksm_hash && dst_buf != nullptr && comp_sz > 0u && comp_sz != kCleanRoMarker &&
                !IsAnySwapSize(comp_sz) && !reserve_only) {
                InsertKsmSlot(ksm_hash, slot_idx, cur_gen, comp_sz);
            }
            ++pass_packed;
            if (reserve_only) residency_.reserve_units.fetch_add(1, std::memory_order_relaxed);
            if (cur_emerg) {
                residency_.emergency_packed.fetch_add(1, std::memory_order_relaxed);
                if (comp_sz == kSwapSizeMarker) residency_.emergency_spills.fetch_add(1, std::memory_order_relaxed);
                if ((pass_packed & 7u) == 0) usleep(250);
            }
            if (cur_transition && (pass_packed & 255u) == 0u &&
                dm_free_subunits_.load(std::memory_order_relaxed) >= 128u) {
                pass_compacted += CompactNearlyEmptyDmBlocks(16u, true, true);
            }
        }
        flush_swap_batch();
        flush_comp_swap_batch();
        if (normal_maint && !cur_emerg && !cur_transition && lcount >= 16384u && elapsed_sec >= 55u) {
            if (pass_comp_packed >= 128u) {
                comp_idle_streak = 0u;
            } else if (scanned_total >= lcount || attempts >= max_attempts) {
                if (comp_idle_streak < 12u) ++comp_idle_streak;
            }
        }

        if (!reserve_only) {
            const uint64_t dm_now_ns = platform::NowNs();
            const uint64_t dm_last_rd = last_swap_read_ns_.load(std::memory_order_relaxed);
            const uint64_t pdm_cur = packed_dm_bytes_.load(std::memory_order_relaxed);
            (void)sceKernelAvailableFlexibleMemorySize(&flex_avail);
            const bool reads_quiet = (dm_last_rd == 0u || dm_now_ns < dm_last_rd ||
                                      dm_now_ns - dm_last_rd >= 50'000'000ull);
            const bool sec_urgent_flex =
                large_dm && !transition_changed() &&
                swap_preallocated_.load(std::memory_order_relaxed) &&
                (flex_avail < 192ull * mib) &&
                (flex_slab_bytes_.load(std::memory_order_relaxed) > 0u);
            const bool sec_ext_wait = external_dm_waiters_.load(std::memory_order_acquire) != 0u;
            const bool sec_ext_drain = sec_ext_wait && (ms.free_bytes < (128ull * mib) || pdm_cur > (128ull * mib));
            const bool sec_io_ok =
                (host_io_active_.load(std::memory_order_acquire) == 0u) ||
                (large_dm && ms.free_bytes < (1792ull * mib)) || sec_urgent_flex || sec_ext_drain;
            const bool do_flex = sec_urgent_flex ||
                                 (ms.free_bytes < eff_cold_maint_water &&
                                  flex_headroom_bytes < (80ull * mib));
            const bool allow_drain_now =
                (sec_urgent_flex && residency_.writes.load(std::memory_order_relaxed) < kSpeculativeWriteLimit) ||
                ((sec_ext_drain || reads_quiet || flex_headroom_bytes < (64ull * mib) || pdm_cur > (32ull * mib) ||
                  ms.free_bytes < (1024ull * mib)) &&
                 BackgroundWriteAllowed(dm_now_ns, ms.free_bytes, false, gameplay));
            const uint64_t sec_pdm_floor =
                (gameplay_ram_precool && !sec_urgent_flex && !sec_ext_drain)
                    ? ((ms.free_bytes < (1344ull * mib)) ? (256ull * mib) : (320ull * mib))
                    : 0ull;
            if (allow_drain_now && (sec_urgent_flex || sec_ext_drain || !keep_warm()) && !stop_stock_.load(std::memory_order_acquire) &&
                !transition_changed() &&
                swap_preallocated_.load(std::memory_order_relaxed) &&
                (pdm_cur > sec_pdm_floor || do_flex) &&
                (sec_urgent_flex || (sec_ext_drain && pdm_cur > 0u) ||
                 (!cur_emerg && !cur_transition && cur_now_sec >= swap_backoff_until &&
                  emergency_reclaim_waiters_.load(std::memory_order_acquire) == 0u &&
                  !sec_ext_wait)) &&
                sec_io_ok) {
                const size_t drained = DrainPackedDmToSwapStep(
                    &dec_ctx, gather_tmp, comp_tmp, comp_swap_buf, kSwapBatchMax,
                    ranges.data(), range_cnt, cur_now_sec, ms.free_bytes,
                    sec_urgent_flex ? 32u : (sec_ext_wait ? 16u : (do_flex ? 8u : 4u)),
                    (sec_urgent_flex || sec_ext_wait) ? 512u : ((pdm_cur > (48ull * mib) || flex_headroom_bytes < (80ull * mib)) ? 192u : 64u),
                    !(sec_urgent_flex || sec_ext_wait),
                    do_flex,
                    gameplay,
                    sec_urgent_flex);
                pass_packed += drained;
            }
        }
        } // end steady Pass 2

        const bool cur_ext_wait = external_dm_waiters_.load(std::memory_order_acquire) != 0u;
        retry_emergency = cur_emerg && pass_packed == 0 &&
                          (emergency_reclaim_waiters_.load(std::memory_order_acquire) != 0u || cur_ext_wait);
        if (transition_changed()) continue;

        const bool batch_done = reserve_only && scanned_total >= lcount && attempts < max_attempts;
        const bool pass2_tight_dm =
            cur_ext_wait || (large_dm && (ms.free_bytes < (1536ull * mib) || ms.largest_bytes < (32ull * mib)));
        const bool fat_parked_compact =
            have_ms && ms.total_bytes >= (6144ull * mib) &&
            (boot_ram_precool || ms.free_bytes < (1792ull * mib) || ms.largest_bytes < (64ull * mib)) &&
            dm_free_subunits_.load(std::memory_order_relaxed) >= (pass2_tight_dm ? 16u : 128u);
        const uint32_t fat_pass2_compact =
            (pass2_tight_dm || ms.largest_bytes < (32ull * mib) || ms.free_bytes < (1536ull * mib)) ? 32u : 16u;
        const size_t fat_pass2_keep = pass2_tight_dm ? 0u : ((ms.free_bytes < (1408ull * mib)) ? 64u : 128u);
        if (cur_ext_wait) {
            for (int cpass = 0; cpass < 4 && dm_free_subunits_.load(std::memory_order_relaxed) >= kDmBlockUnits &&
                                !stop_stock_.load(std::memory_order_acquire); ++cpass) {
                const size_t crel = CompactNearlyEmptyDmBlocks(256u, !reserve_only, true);
                pass_compacted += crel;
                if (ps5_memory_query(&ms)) {
                    platform::UpdateCachedDmStats(ms.total_bytes, ms.free_bytes, ms.largest_bytes);
                }
                if (crel == 0u || ms.largest_bytes >= (16ull * mib)) break;
            }
        } else if (((!reserve_only && pass_packed >= 16u) || batch_done || cur_transition || fat_parked_compact || pass2_tight_dm) &&
                   (cur_transition || critical || cur_emerg || cold_maint || fat_parked_compact || pass2_tight_dm) &&
                   dm_free_subunits_.load(std::memory_order_relaxed) >= (pass2_tight_dm ? 1u : (cur_transition ? 32u : ((cold_maint || fat_parked_compact) ? 128u : 512u)))) {
            const bool allow_warm_compact =
                cur_transition || cur_emerg || critical || pass2_tight_dm || ms.free_bytes < 512ull * mib ||
                ms.largest_bytes < 24ull * mib;
            pass_compacted += CompactNearlyEmptyDmBlocks(
                cur_transition ? 256u : ((fat_parked_compact || pass2_tight_dm) ? fat_pass2_compact : (cold_maint ? 8u : 64u)),
                !reserve_only && allow_warm_compact && (cur_transition || cur_emerg || pass2_tight_dm || host_io_active_.load(std::memory_order_acquire) == 0u),
                cur_transition || critical || cur_emerg || pass2_tight_dm);
        }
        const bool large_fat_dm = have_ms && ms.total_bytes >= (6144ull * mib);
        const bool trans_heavy_pool =
            cur_transition &&
            dm_blocks_live_.load(std::memory_order_relaxed) >= (large_fat_dm ? 1280u : 2304u) &&
            ms.free_bytes < 3328ull * 1024 * 1024;
        if (((!cur_transition && (cur_ext_wait || cur_emerg || critical || (cold_maint && (!reserve_only || batch_done)) ||
                                   fat_parked_compact || pass2_tight_dm || ms.free_bytes < 768ull * 1024 * 1024)) ||
             trans_heavy_pool) &&
            dm_free_subunits_.load(std::memory_order_relaxed) > ((cur_ext_wait || pass2_tight_dm) ? 0u : (cur_emerg ? 64u : (fat_parked_compact ? fat_pass2_keep : ((trans_heavy_pool || cold_maint) ? 128u : 512u))))) {
            (void)ReleaseTrappedDmSubunits(
                (cur_ext_wait || cur_emerg || trans_heavy_pool || pass2_tight_dm) ? 8192u : 4096u,
                (cur_ext_wait || pass2_tight_dm) ? 0u : (cur_emerg ? 64u : (fat_parked_compact ? fat_pass2_keep : ((trans_heavy_pool || cold_maint) ? 128u : 512u))));
        }
        if (transition && transition_reset_cursor_.load(std::memory_order_acquire) == 0u &&
            (scanned_total >= lcount || (pass_packed == 0u && pass_compacted == 0u))) {
            transition_pass_done_.store(1u, std::memory_order_release);
            if (pass_packed == 0u && pass_compacted == 0u) {
                for (int sl = 0; sl < 20 && !stop_stock_.load(std::memory_order_acquire) &&
                                 emergency_reclaim_waiters_.load(std::memory_order_acquire) == 0u &&
                                 external_dm_waiters_.load(std::memory_order_acquire) == 0u &&
                                 scene_transition_reclaim_.load(std::memory_order_acquire) != 0u; ++sl) {
                    usleep(1000);
                }
            }
        }

        if (urgent && (!emerg || !retry_emergency)) ps5_heap_trim();
        if (retry_emergency) usleep(250);
        if (((pass_packed > 0 || pass_parked > 0 || pass_compacted > 0) && now_sec >= last_log_sec + 5u) ||
            now_sec >= last_log_sec + 10u) {
            last_log_sec = now_sec;
            ps5_heap_trim();
            if (ps5_memory_query(&ms)) {
                cached_ms = ms;
                cached_have_ms = true;
                last_ms_query_ns = platform::NowNs();
                platform::UpdateCachedDmStats(ms.total_bytes, ms.free_bytes, ms.largest_bytes);
            }
            (void)sceKernelAvailableFlexibleMemorySize(&flex_avail);
            struct ps5_heap_stats hs {};
            ps5_heap_stats(&hs);
            platform::Log("memory: zstd1_packer | dm_free=%llu MiB largest=%llu MiB flex=%zu MiB heap=%zu/%zu MiB blocks=%u(pool=%u MiB, comp=%llu) | packed=%llu units (%.0f MiB -> %.0f MiB RAM, dm=%llu MiB, zero=%llu ro=%llu swap=%llu uw=%llu) | unpacks=%llu",
                          static_cast<unsigned long long>(ms.free_bytes >> 20),
                          static_cast<unsigned long long>(ms.largest_bytes >> 20),
                          flex_avail >> 20,
                          hs.in_use_bytes >> 20,
                          hs.mapped_bytes >> 20,
                          dm_blocks_live_.load(std::memory_order_relaxed),
                          dm_free_subunits_.load(std::memory_order_relaxed) / 16u,
                          static_cast<unsigned long long>(compacted_blocks_.load(std::memory_order_relaxed)),
                          static_cast<unsigned long long>(packed_units_.load(std::memory_order_relaxed)),
                          static_cast<double>(packed_units_.load(std::memory_order_relaxed)) / 16.0,
                          static_cast<double>(packed_bytes_.load(std::memory_order_relaxed)) / (1024.0 * 1024.0),
                          static_cast<unsigned long long>(packed_dm_bytes_.load(std::memory_order_relaxed) >> 20),
                          static_cast<unsigned long long>(packed_zero_units_.load(std::memory_order_relaxed)),
                          static_cast<unsigned long long>(packed_clean_ro_units_.load(std::memory_order_relaxed)),
                          static_cast<unsigned long long>(packed_swap_units_.load(std::memory_order_relaxed)),
                          static_cast<unsigned long long>(uncomp_writes),
                          static_cast<unsigned long long>(unpack_faults_.load(std::memory_order_relaxed)));
        }
        if (pass_parked > 0u || pass_packed > 0u || pass_compacted > 0u ||
            (cur_ext_wait && cur_r.count >= 4096u)) {
            idle_ranges_swept = 0u;
            const size_t max_streak = (cur_r.count >= 16384u) ? 64u : ((cur_r.count >= 4096u) ? 16u : 1u);
            if (same_range_streak + 1u < max_streak) {
                ++same_range_streak;
            } else {
                ++range_rr;
                same_range_streak = 0u;
            }
            if (cur_r.count < 256u && pass_parked + pass_packed < 64u) {
                usleep(1000);
                continue;
            }
        } else {
            ++range_rr;
            same_range_streak = 0u;
            ++idle_ranges_swept;
            if (idle_ranges_swept < range_cnt) {
                if ((idle_ranges_swept & 15u) == 0u) usleep(500);
                continue;
            }
            idle_ranges_swept = 0u;
        }
        const bool fat_reclaim_nap = large_dm && ms.free_bytes < (1536ull * mib);
        const int sleep_ticks = (emerg || transition) ? 0
                              : (critical ? 2
                              : (urgent ? 3
                              : (cold_maint ? ((pass_parked > 0u || pass_packed > 0u || pass_compacted > 0u || fat_reclaim_nap) ? 2 : 30)
                                            : (fat_reclaim_nap ? 2 : 16))));
        for (int sl = 0; sl < sleep_ticks && !stop_stock_.load(std::memory_order_acquire) &&
                         emergency_reclaim_waiters_.load(std::memory_order_acquire) == 0u &&
                         external_dm_waiters_.load(std::memory_order_acquire) == 0u &&
                         scene_transition_reclaim_.load(std::memory_order_acquire) == 0u; ++sl) {
            usleep(5000);
        }
    }
    std::free(prealloc_zeros);
    std::free(comp_swap_buf);
    std::free(swap_batch_buf);
    std::free(verify_buf);
    std::free(gather_tmp);
    std::free(comp_tmp);
    std::free(snapshot);
    enc_ctx.Shutdown();
}


} // namespace mariachii::memory
