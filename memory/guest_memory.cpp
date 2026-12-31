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
#include <fcntl.h>
#include <immintrin.h>
#include <new>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace mariachii::memory {

// ----------------------------------------------------------------- GuestMemory


GuestMemory::~GuestMemory() {
    Shutdown();
}

// Initial reservations are hints. Fixed mappings may replace pages only inside
// these reservations, never inside RADV's 32-bit or general device VA windows.
static constexpr bool SafeGuestWindow(uintptr_t start, size_t size) {
    return start && size <= UINTPTR_MAX - start &&
           (start + size <= 0x200000000ull || start >= 0x300000000ull) &&
           (start + size <= 0x4000000000ull || start >= 0x8000000000ull);
}
static_assert(!SafeGuestWindow(0x200000000ull - kUnitSize, 2 * kUnitSize));
static_assert(!SafeGuestWindow(0x8000000000ull - kUnitSize, kUnitSize));
static_assert(SafeGuestWindow(0x8000000000ull, kUnitSize));

static int32_t ReserveGuestWindow(void** address, size_t bytes, size_t alignment) {
    int32_t rc = -1;
    for (unsigned attempt = 0; attempt < 2; ++attempt) {
        void* candidate = attempt ? nullptr : *address;
        rc = sceKernelReserveVirtualRange(&candidate, bytes, 0, alignment);
        if (rc) continue;
        const uintptr_t base = reinterpret_cast<uintptr_t>(candidate);
        if (SafeGuestWindow(base, bytes) && base % alignment == 0) {
            *address = candidate;
            return 0;
        }
        if (candidate) sceKernelMunmap(candidate, bytes);
        rc = -1;
    }
    *address = nullptr;
    return rc;
}

bool GuestMemory::Init() {
    if (initialized_) {
        return true;
    }

    {
        pthread_mutexattr_t mattr;
        pthread_mutexattr_init(&mattr);
        pthread_mutexattr_setprotocol(&mattr, PTHREAD_PRIO_INHERIT);
        if (pthread_mutex_init(&park_io_mtx_, &mattr) != 0) {
            pthread_mutex_init(&park_io_mtx_, nullptr);
        }
        pthread_mutexattr_destroy(&mattr);
    }

    unit_table_ = new (std::nothrow) std::atomic<uint64_t>[kTotalUnits];
    park_sec_ = new (std::nothrow) std::atomic<uint32_t>[kTotalUnits]{};
    history_ = new (std::nothrow) AccessHistory[kTotalUnits]{};
    pin_count_ = new (std::nothrow) std::atomic<uint16_t>[kTotalUnits];
    packed_slots_ = new (std::nothrow) PackedSlot[kMaxPackedSlots];
    slot_meta_ = new (std::nothrow) std::atomic<uint64_t>[kMaxPackedSlots]{};
    {
        void* kt = mmap(nullptr, kKsmBuckets * sizeof(KsmBucket), PROT_READ | PROT_WRITE,
                        MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (kt != MAP_FAILED && kt != nullptr) {
            ksm_table_ = static_cast<KsmBucket*>(kt);
            for (size_t b = 0; b < kKsmBuckets; ++b) {
                ::new (&ksm_table_[b]) KsmBucket();
            }
        } else {
            ksm_table_ = nullptr;
        }
    }
    burst_work_ = new (std::nothrow) BurstWork{};
    for (auto& sh : slab_ksm_shared_) sh.store(false, std::memory_order_relaxed);
    for (auto& bits : retired_packed_bits_) bits.store(0, std::memory_order_relaxed);
    dm_blocks_ = new (std::nothrow) DmBlock[kMaxDmBlocks]{};
    dm_owner_unit_ = new (std::nothrow) std::atomic<uint32_t>[kMaxDmBlocks * kDmBlockUnits];
    {
        void* crm = mmap(nullptr, kTotalUnits * sizeof(CleanRoMeta), PROT_READ | PROT_WRITE,
                         MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        clean_ro_ = (crm != MAP_FAILED && crm != nullptr) ? static_cast<CleanRoMeta*>(crm) : nullptr;
    }
    if (clean_ro_) clean_ro_fragments_ = new (std::nothrow) CleanRoFragment[kFragmentSlots];
    for (auto& slot : clean_ro_fds_) slot = {};
    clean_ro_fd_count_.store(0u, std::memory_order_relaxed);
    for (size_t i = 0; i < kUnitBitWords; ++i) clean_ro_bits_[i].store(0ull, std::memory_order_relaxed);
    packed_clean_ro_units_.store(0u, std::memory_order_relaxed);
    std::memset(dm_has_free_bits_, 0, sizeof(dm_has_free_bits_));
    std::memset(dm_has_released_bits_, 0, sizeof(dm_has_released_bits_));
    std::memset(swap_block_used_, 0, sizeof(swap_block_used_));
    std::memset(swap_block_refcnt_, 0, sizeof(swap_block_refcnt_));
    last_swap_read_ns_.store(0u, std::memory_order_relaxed);
    swap_preallocated_.store(false, std::memory_order_relaxed);
    swap_prealloc_blocks_.store(0u, std::memory_order_relaxed);
    standalone_units_.store(0u, std::memory_order_relaxed);
    flex_slab_bytes_.store(0u, std::memory_order_relaxed);
    packed_dm_bytes_.store(0u, std::memory_order_relaxed);
    dm_blocks_live_.store(0u, std::memory_order_relaxed);
    dm_lower_blocks_live_.store(0u, std::memory_order_relaxed);
    dm_free_subunits_.store(0u, std::memory_order_relaxed);
    compacted_blocks_.store(0u, std::memory_order_relaxed);
    total_packed_units_.store(0u, std::memory_order_relaxed);
    if (unit_table_ == nullptr || park_sec_ == nullptr || history_ == nullptr || pin_count_ == nullptr ||
        packed_slots_ == nullptr || slot_meta_ == nullptr || ksm_table_ == nullptr || burst_work_ == nullptr ||
        dm_blocks_ == nullptr || dm_owner_unit_ == nullptr) {
        platform::Log("memory: failed to allocate unit/packer tables");
        Shutdown();
        return false;
    }
    for (size_t i = 0; i < kTotalUnits; ++i) {
        unit_table_[i].store(0, std::memory_order_relaxed);
        pin_count_[i].store(0u, std::memory_order_relaxed);
    }
    for (size_t i = 0; i < kMaxDmBlocks * kDmBlockUnits; ++i) {
        dm_owner_unit_[i].store(kDmOwnerNone, std::memory_order_relaxed);
    }

    for (size_t i = 0; i < kStockCapacity; ++i) {
        stock_ring_[i].seq.store(i, std::memory_order_relaxed);
        stock_ring_[i].phys = -1;
    }
    stock_head_.store(0, std::memory_order_relaxed);
    stock_tail_.store(0, std::memory_order_relaxed);

    constexpr uintptr_t backing_va = 0x8200000000ull;
    constexpr uintptr_t dm_view_va = backing_va + kGuestDramSize;
    constexpr uintptr_t fastmem_va = 0xa000000000ull;
    static_assert(dm_view_va % kDmBlockSize == 0 && dm_view_va + kDmViewBytes <= fastmem_va);
    void* backing_hint = reinterpret_cast<void*>(backing_va);
    int32_t rc = ReserveGuestWindow(&backing_hint, kGuestDramSize, kUnitSize);
    if (rc != 0 || backing_hint == nullptr) {
        platform::Log("memory: sceKernelReserveVirtualRange(%zu GiB backing) failed: 0x%x", kGuestDramSize >> 30, rc);
        Shutdown();
        return false;
    }
    backing_base_ = static_cast<uint8_t*>(backing_hint);

    // Reserve 16 GiB 2 MiB-aligned physical Direct Memory CPU view window above backing_base_
    // so PackWorkerLoop, DmBlock compaction, and Parked texture uploads read/copy physical units
    // directly without per-64 KiB sceKernelMapDirectMemory / ReserveVirtualRange TLB shootdowns.
    void* dm_view_hint = reinterpret_cast<void*>(dm_view_va);
    rc = ReserveGuestWindow(&dm_view_hint, kDmViewBytes, kDmBlockSize);
    if (rc == 0 && dm_view_hint != nullptr) {
        dm_phys_view_base_ = static_cast<uint8_t*>(dm_view_hint);
    } else {
        platform::Log("memory: warning: 16 GiB dm_phys_view reserve failed (0x%x); using staging fallback", rc);
        dm_phys_view_base_ = nullptr;
    }

    void* fastmem_hint = reinterpret_cast<void*>(fastmem_va);
    rc = ReserveGuestWindow(&fastmem_hint, kFastmemSize, kUnitSize);
    if (rc != 0 || fastmem_hint == nullptr) {
        platform::Log("memory: sceKernelReserveVirtualRange(256 GiB fastmem) failed: 0x%x", rc);
        Shutdown();
        return false;
    }
    fastmem_base_ = static_cast<uint8_t*>(fastmem_hint);

    // Reserve 4 MiB staging window for the zero-unit stock helper above RADV_PS5_REGION_BASE (0x40..0x80 GiB)
    void* staging_hint = reinterpret_cast<void*>(0x8100000000ull);
    rc = ReserveGuestWindow(&staging_hint, kStockChunkUnits * kUnitSize, kUnitSize);
    if (rc != 0 || staging_hint == nullptr) {
        platform::Log("memory: sceKernelReserveVirtualRange(4 MiB staging) failed: 0x%x", rc);
        Shutdown();
        return false;
    }
    staging_base_ = static_cast<uint8_t*>(staging_hint);

    // Reserve 64 KiB private staging window for the cold-unit zstd packer above RADV
    void* pack_hint = reinterpret_cast<void*>(0x8101000000ull);
    rc = ReserveGuestWindow(&pack_hint, kUnitSize, kUnitSize);
    if (rc != 0 || pack_hint == nullptr) {
        platform::Log("memory: sceKernelReserveVirtualRange(64 KiB pack staging) failed: 0x%x", rc);
        Shutdown();
        return false;
    }
    pack_staging_ = static_cast<uint8_t*>(pack_hint);

    // Reserve private source and destination staging windows for 2 MiB DmBlock defragmentation/compaction
    void* compact_hint = reinterpret_cast<void*>(0x8101010000ull);
    rc = ReserveGuestWindow(&compact_hint, 2 * kUnitSize, kUnitSize);
    if (rc != 0 || compact_hint == nullptr) {
        platform::Log("memory: sceKernelReserveVirtualRange(128 KiB compact staging) failed: 0x%x", rc);
        Shutdown();
        return false;
    }
    compact_staging_ = static_cast<uint8_t*>(compact_hint);

    // Reserve third 64 KiB private staging window for zero-fault Parked reads (ReadFastmemNoUnpack)
    void* read_hint = reinterpret_cast<void*>(0x8101030000ull);
    rc = ReserveGuestWindow(&read_hint, kUnitSize, kUnitSize);
    if (rc == 0 && read_hint != nullptr) {
        read_staging_ = static_cast<uint8_t*>(read_hint);
    }
    platform::RegisterGuestRangeReader(
        [](const uint8_t* ptr, size_t len, uint8_t* dst, size_t cap,
           platform::GuestParallelForFn pfor, void* pctx, void* rctx) -> const uint8_t* {
            return static_cast<GuestMemory*>(rctx)->ReadFastmemNoUnpack(ptr, len, dst, cap, pfor, pctx);
        },
        this);
    platform::RegisterGuestColdHint(
        [](const uint8_t* ptr, size_t len, void* rctx) {
            static_cast<GuestMemory*>(rctx)->CoolUploadedTextureFastmem(ptr, len);
        },
        this);
    platform::RegisterGuestPrefetchHint(
        [](const uint8_t* ptr, size_t len, uint8_t priority, void* rctx) {
            (void)static_cast<GuestMemory*>(rctx)->PrefetchFastmemRange(ptr, len, priority);
        },
        this);
    platform::RegisterGuestGpuActiveHook(
        [](uint64_t cpu_va, size_t bytes, void* rctx) {
            static_cast<GuestMemory*>(rctx)->MarkGpuActiveUnits(cpu_va, bytes);
        },
        this);
    platform::RegisterExternalDmReclaimHook(
        [](size_t min_free_bytes, size_t min_largest_bytes, void* rctx) {
            return static_cast<GuestMemory*>(rctx)->ReclaimForExternalDm(min_free_bytes, min_largest_bytes);
        },
        this);
    for (size_t i = 0; i < kUnitBitWords; ++i) {
        incompressible_bits_[i].store(0ull, std::memory_order_relaxed);
        large_payload_bits_[i].store(0ull, std::memory_order_relaxed);
        tex_cold_bits_[i].store(0ull, std::memory_order_relaxed);
        prefetched_bits_[i].store(0ull, std::memory_order_relaxed);
    }
    for (auto& w : prefetch_inflight_bits_) w.store(0ull, std::memory_order_relaxed);
    for (auto& s : stride_ring_) s.store(0ull, std::memory_order_relaxed);
    for (auto& s : reserve_history_) s.store(0, std::memory_order_relaxed);
    stride_ring_write_.store(0u, std::memory_order_relaxed);
    stride_ring_pending_.store(0u, std::memory_order_relaxed);
    last_fault_unit_.store(UINT64_MAX, std::memory_order_relaxed);
    last_prefetch_read_.store(UINT64_MAX, std::memory_order_relaxed);
    stride_streak_.store(0u, std::memory_order_relaxed);
    fault_active_.store(0u, std::memory_order_relaxed);
    gameplay_cold_active_.store(false, std::memory_order_relaxed);
    steady_rendering_.store(false, std::memory_order_relaxed);
    prefetch_enabled_.store(true, std::memory_order_release);
    prefetch_q_count_ = 0u;
    prefetch_epoch_.store(1ull, std::memory_order_release);
    prefetch_wake_pending_.store(0u, std::memory_order_release);
    prefetch_waiting_demand_.store(0u, std::memory_order_release);
    {
        pthread_mutexattr_t mattr{};
        pthread_mutexattr_init(&mattr);
        pthread_mutexattr_setprotocol(&mattr, PTHREAD_PRIO_INHERIT);
        auto init_pi_mtx = [&](pthread_mutex_t& mtx) {
            if (pthread_mutex_init(&mtx, &mattr) != 0) {
                pthread_mutex_init(&mtx, nullptr);
            }
        };
        init_pi_mtx(prefetch_mtx_);
        init_pi_mtx(read_staging_mtx_);
        init_pi_mtx(clean_ro_fd_mtx_);
        init_pi_mtx(flex_alloc_mtx_);
        init_pi_mtx(swap_alloc_mtx_);
        init_pi_mtx(burst_mtx_);
        pthread_cond_init(&burst_cond_, nullptr);
        mutexes_ready_ = true;
#ifndef MARIACHII_PUBLIC_BUILD
        init_pi_mtx(sim_dm_ballast_mtx_);
#endif
        pthread_mutexattr_destroy(&mattr);
        if (sem_init(&prefetch_sem_, 0, 0) == 0) {
            prefetch_sem_ready_.store(true, std::memory_order_release);
        }
    }
    scene_transition_reclaim_.store(0u, std::memory_order_relaxed);
    transition_start_sec_.store(0u, std::memory_order_relaxed);
    transition_reset_cursor_.store(0u, std::memory_order_relaxed);

    // Install SIGSEGV handler for touch-on-demand backing & re-warming (with alt-stack so host stack overflow captures .mcrash)
    if (!detail::InstallFaultSignals(this)) {
        platform::Log("memory: sigaction(SIGSEGV) failed");
        Shutdown();
        return false;
    }

    // Optional bounded read cache. It uses flexible memory, never the shared Direct
    // Memory pool, and starts only if the packer's emergency reserve remains intact.
    size_t avail = 0;
    (void)sceKernelAvailableFlexibleMemorySize(&avail);
    if (avail >= (96ull << 20) + SwapCache::kBytes) {
        swap_cache_ = new (std::nothrow) SwapCache;
        if (swap_cache_) {
            void* p = mmap(nullptr, SwapCache::kBytes, PROT_READ | PROT_WRITE,
                           MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            if (p == MAP_FAILED || !p) {
                delete swap_cache_;
                swap_cache_ = nullptr;
            } else {
                swap_cache_->data = static_cast<uint8_t*>(p);
            }
        }
    }

    // Launch zero-unit stock helper thread + background zstd-1 cold-unit packer thread
    launch_ns_ = platform::NowNs();
    stop_stock_.store(false, std::memory_order_relaxed);
    stock_refill_boosted_.store(false, std::memory_order_relaxed);
    if (pthread_create(&stock_thread_, nullptr, StockWorkerEntry, this) == 0) {
        stock_thread_running_ = true;
    } else {
        platform::Log("memory: warning: failed to create stock helper thread (will use fallback)");
    }
    burst_active_workers_.store(0u, std::memory_order_relaxed);
    burst_work_arming_.store(0u, std::memory_order_relaxed);
    burst_work_readers_.store(0u, std::memory_order_relaxed);
    uncomp_writes_total_.store(0ull, std::memory_order_relaxed);
    swap_budget_window_ns_.store(0ull, std::memory_order_relaxed);
    swap_budget_spent_.store(0u, std::memory_order_relaxed);
    trans_uncomp_epoch_.store(0u, std::memory_order_relaxed);
    trans_uncomp_writes_.store(0u, std::memory_order_relaxed);
    for (uint32_t bi = 0u; bi < kBurstHelperCount; ++bi) {
        burst_args_[bi] = {this, bi};
        if (pthread_create(&burst_threads_[bi], nullptr, BurstWorkerEntry, &burst_args_[bi]) == 0) {
            burst_threads_running_[bi] = true;
        }
    }
    if (pthread_create(&pack_thread_, nullptr, PackWorkerEntry, this) == 0) {
        pack_thread_running_ = true;
    }

    if (pthread_create(&prefetch_thread_, nullptr, PrefetchEntry, this) == 0) {
        prefetch_thread_running_ = true;
    }

    // Give stock helper a brief moment to pre-populate the first chunk
    usleep(5000);

    initialized_ = true;
#ifndef MARIACHII_PUBLIC_BUILD
    const uint32_t init_ballast = HOT_PARAM(sim_dm_ballast_mib);
    if (init_ballast > 0u) {
        (void)SyncSimDmBallast(init_ballast);
    }
#endif
    platform::Log("memory: init OK | backing=%p (%zu GiB) | fastmem=%p (%zu GiB) | dm_view=%p (%zu GiB) | "
                  "staging=%p (%zu MiB) | zstd1_packer=%s",
                  backing_base_, kGuestDramSize >> 30, fastmem_base_, kFastmemSize >> 30,
                  dm_phys_view_base_, dm_phys_view_base_ ? kDmViewBytes >> 30 : 0,
                  staging_base_, kStockChunkUnits * kUnitSize >> 20, pack_thread_running_ ? "on" : "off");
    return true;
}

void GuestMemory::Shutdown() {
    stop_stock_.store(true, std::memory_order_release);
    SignalPrefetch();
    if (mutexes_ready_) {
        pthread_mutex_lock(&burst_mtx_);
        pthread_cond_broadcast(&burst_cond_);
        pthread_mutex_unlock(&burst_mtx_);
    }
    for (size_t bi = 0u; bi < kBurstHelperCount; ++bi) {
        if (burst_threads_running_[bi]) {
            pthread_join(burst_threads_[bi], nullptr);
            burst_threads_running_[bi] = false;
        }
    }
    if (pack_thread_running_) {
        pthread_join(pack_thread_, nullptr);
        pack_thread_running_ = false;
    }
    if (stock_thread_running_) {
        pthread_join(stock_thread_, nullptr);
        stock_thread_running_ = false;
    }
    if (prefetch_thread_running_) {
        pthread_join(prefetch_thread_, nullptr);
        prefetch_thread_running_ = false;
    }
    if (prefetch_sem_ready_.exchange(false, std::memory_order_acq_rel)) {
        (void)sem_destroy(&prefetch_sem_);
    }

#ifndef MARIACHII_PUBLIC_BUILD
    (void)SyncSimDmBallast(0u);
#endif

    if (initialized_) LogResidency();
    detail::UninstallFaultSignals();
    platform::RegisterGuestRangeReader(nullptr, nullptr);
    platform::RegisterGuestColdHint(nullptr, nullptr);
    platform::RegisterGuestPrefetchHint(nullptr, nullptr);
    platform::RegisterGuestGpuActiveHook(nullptr, nullptr);
    platform::RegisterExternalDmReclaimHook(nullptr, nullptr);
    platform::MemoryAccount::SetPoolBytes(platform::MemPool::GuestWarm, 0ull);
    platform::MemoryAccount::SetPoolBytes(platform::MemPool::GuestPoolFree, 0ull);
    platform::MemoryAccount::SetPoolBytes(platform::MemPool::PackedDm, 0ull);
    platform::MemoryAccount::SetPoolBytes(platform::MemPool::FlexPack, 0ull);

    if (read_staging_ != nullptr) {
        sceKernelMunmap(read_staging_, kUnitSize);
        read_staging_ = nullptr;
    }
    if (compact_staging_ != nullptr) {
        sceKernelMunmap(compact_staging_, 2 * kUnitSize);
        compact_staging_ = nullptr;
    }
    if (pack_staging_ != nullptr) {
        sceKernelMunmap(pack_staging_, kUnitSize);
        pack_staging_ = nullptr;
    }
    if (swap_cache_) {
        munmap(swap_cache_->data, SwapCache::kBytes);
        delete swap_cache_;
        swap_cache_ = nullptr;
    }
    if (swap_fd_ >= 0) {
        close(swap_fd_);
        swap_fd_ = -1;
    }
    swap_preallocated_.store(false, std::memory_order_relaxed);
    swap_prealloc_blocks_.store(0u, std::memory_order_relaxed);
    std::memset(swap_block_used_, 0, sizeof(swap_block_used_));
    std::memset(swap_block_refcnt_, 0, sizeof(swap_block_refcnt_));
    last_swap_read_ns_.store(0u, std::memory_order_relaxed);
    if (staging_base_ != nullptr) {
        sceKernelMunmap(staging_base_, kStockChunkUnits * kUnitSize);
        staging_base_ = nullptr;
    }
    if (fastmem_base_ != nullptr) {
        sceKernelMunmap(fastmem_base_, kFastmemSize);
        fastmem_base_ = nullptr;
    }
    if (backing_base_ != nullptr) {
        sceKernelMunmap(backing_base_, kGuestDramSize);
        backing_base_ = nullptr;
    }
    if (dm_phys_view_base_ != nullptr) {
        sceKernelMunmap(dm_phys_view_base_, kDmViewBytes);
        dm_phys_view_base_ = nullptr;
    }

    if (unit_table_ != nullptr) {
        for (size_t i = 0; i < kTotalUnits; ++i) {
            const uint64_t w = unit_table_[i].load(std::memory_order_relaxed);
            const auto st = static_cast<UnitState>(w & kStateMask);
            if (st == UnitState::Warm || st == UnitState::Parked) {
                const int64_t phys = static_cast<int64_t>(w >> kPhysShift) << kUnitShift;
                const size_t idx = static_cast<size_t>(phys >> kDmBlockShift);
                const uint32_t sub = static_cast<uint32_t>((phys >> kUnitShift) & (kDmBlockUnits - 1u));
                if (dm_blocks_ == nullptr || idx >= kMaxDmBlocks || dm_blocks_[idx].active == 0u ||
                    ((dm_blocks_[idx].released_mask >> sub) & 1u) != 0u) {
                    sceKernelReleaseDirectMemory(phys, kUnitSize);
                }
            }
        }
    }
    int64_t rem_phys = 0;
    while (PopStockUnit(&rem_phys)) {
        const size_t idx = static_cast<size_t>(rem_phys >> kDmBlockShift);
        const uint32_t sub = static_cast<uint32_t>((rem_phys >> kUnitShift) & (kDmBlockUnits - 1u));
        if (dm_blocks_ == nullptr || idx >= kMaxDmBlocks || dm_blocks_[idx].active == 0u ||
            ((dm_blocks_[idx].released_mask >> sub) & 1u) != 0u) {
            sceKernelReleaseDirectMemory(rem_phys, kUnitSize);
        }
    }
    scene_transition_reclaim_.store(0u, std::memory_order_relaxed);
    transition_start_sec_.store(0u, std::memory_order_relaxed);
    transition_reset_cursor_.store(0u, std::memory_order_relaxed);
    if (packed_slots_ != nullptr) {
        for (size_t i = 0; i < kMaxPackedSlots; ++i) {
            if (packed_slots_[i].size != kCleanRoMarker &&
                packed_slots_[i].data != nullptr && packed_slots_[i].slab_idx == kFlexSlabMalloc) {
                std::free(packed_slots_[i].data);
            }
            packed_slots_[i].data = nullptr;
            packed_slots_[i].slab_idx = kFlexSlabMalloc;
        }
        delete[] packed_slots_;
        packed_slots_ = nullptr;
    }
    const uint32_t ro_cnt = clean_ro_fd_count_.exchange(0u, std::memory_order_acq_rel);
    for (uint32_t i = 0; i < ro_cnt && i < kMaxCleanRoFds; ++i) {
        if (clean_ro_fds_[i].dup_fd >= 0) close(clean_ro_fds_[i].dup_fd);
        clean_ro_fds_[i] = {};
    }
    delete[] clean_ro_fragments_;
    clean_ro_fragments_ = nullptr;
    if (clean_ro_ != nullptr) {
        munmap(clean_ro_, kTotalUnits * sizeof(CleanRoMeta));
        clean_ro_ = nullptr;
    }
    for (size_t i = 0; i < kUnitBitWords; ++i) clean_ro_bits_[i].store(0ull, std::memory_order_relaxed);
    packed_clean_ro_units_.store(0u, std::memory_order_relaxed);
    // Piecewise slabs own standalone kernel allocations, never pool subunits.
    for (size_t i = 0; i < kMaxFlexPackSlabs; ++i) {
        if (flex_slabs_[i].pool.Base() != nullptr) {
            munmap(flex_slabs_[i].pool.Base(), kFlexPackSlabBytes);
            if (flex_slabs_[i].dm_phys >= 0) {
                sceKernelReleaseDirectMemory(flex_slabs_[i].dm_phys, kFlexPackSlabBytes);
            } else if (flex_slabs_[i].dm_sub_count > 0u) {
                for (uint8_t k = 0; k < flex_slabs_[i].dm_sub_count; ++k) {
                    sceKernelReleaseDirectMemory(flex_slabs_[i].dm_sub_phys[k], kUnitSize);
                }
            }
            flex_slabs_[i] = {};
        }
    }
    flex_slab_count_ = 0;
    packed_dm_bytes_.store(0u, std::memory_order_relaxed);
    platform::MemoryAccount::SetPoolBytes(platform::MemPool::PackedDm, 0ull);
    if (dm_blocks_ != nullptr) {
        for (size_t i = 0; i < kMaxDmBlocks; ++i) {
            if (dm_blocks_[i].active != 0u) {
                dm_blocks_[i].view_mapped.store(0u, std::memory_order_relaxed);
                const uint32_t owned = ~dm_blocks_[i].released_mask;
                if (owned == 0xFFFFFFFFu) {
                    sceKernelReleaseDirectMemory(static_cast<int64_t>(i) << kDmBlockShift, kDmBlockSize);
                } else {
                    uint32_t m = owned;
                    while (m != 0u) {
                        const uint32_t s0 = static_cast<uint32_t>(__builtin_ctz(m));
                        uint32_t run = 1u;
                        while (s0 + run < kDmBlockUnits && ((m >> (s0 + run)) & 1u) != 0u) ++run;
                        const uint32_t rmask = (run >= 32u) ? 0xFFFFFFFFu : (((1u << run) - 1u) << s0);
                        m &= ~rmask;
                        sceKernelReleaseDirectMemory(
                            (static_cast<int64_t>(i) << kDmBlockShift) +
                                static_cast<int64_t>(s0) * static_cast<int64_t>(kUnitSize),
                            static_cast<size_t>(run) * kUnitSize);
                    }
                }
                dm_blocks_[i].active = 0u;
                dm_blocks_[i].free_mask = 0u;
                dm_blocks_[i].released_mask = 0u;
            }
        }
        std::memset(dm_has_free_bits_, 0, sizeof(dm_has_free_bits_));
        std::memset(dm_has_released_bits_, 0, sizeof(dm_has_released_bits_));
        delete[] dm_blocks_;
        dm_blocks_ = nullptr;
    }
    dm_released_subunits_.store(0u, std::memory_order_relaxed);
    delete[] dm_owner_unit_;
    dm_owner_unit_ = nullptr;
    burst_work_arming_.store(0u, std::memory_order_relaxed);
    burst_work_readers_.store(0u, std::memory_order_relaxed);
    delete burst_work_;
    burst_work_ = nullptr;
    if (ksm_table_ != nullptr) {
        munmap(ksm_table_, kKsmBuckets * sizeof(KsmBucket));
        ksm_table_ = nullptr;
    }
    delete[] slot_meta_;
    slot_meta_ = nullptr;
    for (auto& sh : slab_ksm_shared_) sh.store(false, std::memory_order_relaxed);
    delete[] pin_count_;
    pin_count_ = nullptr;
    delete[] history_;
    history_ = nullptr;
    delete[] park_sec_;
    park_sec_ = nullptr;
    delete[] unit_table_;
    unit_table_ = nullptr;
    if (mutexes_ready_) {
        pthread_cond_destroy(&burst_cond_);
        pthread_mutex_destroy(&burst_mtx_);
        pthread_mutex_destroy(&swap_alloc_mtx_);
        pthread_mutex_destroy(&flex_alloc_mtx_);
        mutexes_ready_ = false;
    }
    initialized_ = false;
}

uint64_t GuestMemory::LockUnit(size_t unit_index) {
    auto& slot = unit_table_[unit_index];
    uint32_t spins = 0u;
    for (;;) {
        uint64_t w = slot.load(std::memory_order_relaxed);
        if ((w & kBusyBit) == 0 &&
            slot.compare_exchange_weak(w, w | kBusyBit, std::memory_order_acquire,
                                       std::memory_order_relaxed)) {
            return w;
        }
        if (++spins < 256u) {
            _mm_pause();
        } else {
            // Async-signal-safe yield prevents SCHED_FIFO spinlock deadlock on PS5.
            platform::ScopedSignalSafeStallNote stall_note(platform::StallWaitKind::UnitLockSpin, unit_index);
            const struct timespec ts { 0, 50000 };
            nanosleep(&ts, nullptr);
            spins = 0u;
        }
    }
}

bool GuestMemory::TryLockUnit(size_t unit_index, uint64_t& word) {
    auto& slot = unit_table_[unit_index];
    word = slot.load(std::memory_order_relaxed);
    return !(word & kBusyBit) && slot.compare_exchange_strong(
        word, word | kBusyBit, std::memory_order_acquire, std::memory_order_relaxed);
}

bool GuestMemory::TryLockForPack(size_t unit_index, uint64_t& word) {
    auto& slot = unit_table_[unit_index];
    word = slot.load(std::memory_order_relaxed);
    if ((word & (kBusyBit | kSnapshotBit)) != 0ull) {
        return false;
    }
    return slot.compare_exchange_strong(
        word, word | kBusyBit, std::memory_order_acquire, std::memory_order_relaxed);
}

void GuestMemory::UnlockUnit(size_t unit_index, uint64_t new_word) {
    unit_table_[unit_index].store(new_word & ~(kBusyBit | kSnapshotBit), std::memory_order_release);
}

size_t GuestMemory::PopStockRun(size_t limit, int64_t& first_phys) {
    uint64_t head = stock_head_.load(std::memory_order_relaxed);
    size_t n = 0;
    int64_t start = 0;
    for (; n < limit; ++n) {
        const StockSlot& slot = stock_ring_[(head + n) & (kStockCapacity - 1)];
        if (slot.seq.load(std::memory_order_acquire) != head + n + 1) break;
        const int64_t phys = slot.phys.load(std::memory_order_relaxed);
        if (n == 0) {
            if (phys < 0 || static_cast<uint64_t>(phys) >= kDmViewBytes ||
                (phys & (kUnitSize - 1))) return 0;
            start = phys;
            limit = std::min(limit, kDmBlockUnits - ((phys >> kUnitShift) & (kDmBlockUnits - 1)));
        } else if (phys != start + static_cast<int64_t>(n * kUnitSize)) {
            break;
        }
    }
    // A competing consumer may already have recycled any of the observed slots.
    // Only an unchanged monotonic head validates the observed sequence numbers.
    if (n < 2 || !stock_head_.compare_exchange_strong(head, head + n, std::memory_order_relaxed)) return 0;
    for (size_t i = 0; i < n; ++i)
        stock_ring_[(head + i) & (kStockCapacity - 1)].seq.store(head + i + kStockCapacity,
                                                                std::memory_order_release);
    first_phys = start;
    return n;
}

bool GuestMemory::PopStockUnit(int64_t* out_phys) {
    uint64_t head = stock_head_.load(std::memory_order_relaxed);
    for (;;) {
        StockSlot& slot = stock_ring_[head & (kStockCapacity - 1)];
        const uint64_t seq = slot.seq.load(std::memory_order_acquire);
        const int64_t diff = static_cast<int64_t>(seq) - static_cast<int64_t>(head + 1);
        if (diff == 0) {
            if (stock_head_.compare_exchange_weak(head, head + 1, std::memory_order_relaxed)) {
                *out_phys = slot.phys.load(std::memory_order_relaxed);
                slot.seq.store(head + kStockCapacity, std::memory_order_release);
                return true;
            }
        } else if (diff < 0) {
            return false; // empty
        } else {
            head = stock_head_.load(std::memory_order_relaxed);
        }
    }
}

void* GuestMemory::StockWorkerEntry(void* arg) {
    // Span solo CPU 12 + odd helper CPUs {11,9,7,3} (zero overlap with Display CPU 5 or
    // Guest Even CPUs {0,2,4,6,8,10}) so long cold shader compiles on CPU 12 never starve
    // guest-stock while it holds dm_refill_busy_.
    (void)scePthreadSetaffinity(pthread_self(),
                                (1ull << 12) | (1ull << 11) | (1ull << 9) | (1ull << 7) | (1ull << 3));
    (void)scePthreadSetprio(pthread_self(), 650);
    platform::StallWatchdog::SetCurrentThreadName("guest-stock");
    static_cast<GuestMemory*>(arg)->StockWorkerLoop();
    return nullptr;
}

size_t GuestMemory::AllocPhys64KBatch(int64_t* out_phys, size_t max_count, bool allow_64k_fallback,
                                      int32_t* out_last_rc) {
    if (max_count == 0 || dm_blocks_ == nullptr) return 0;
    size_t got = 0;

    // Fast path: reuse cached 64 KiB sub-units inside existing 2 MiB DmBlocks (zero kernel syscalls!).
    // Scanning high-to-low prefers upper physical blocks (>= kGpuDmReserve) so any lower blocks drain first.
    if (dm_free_subunits_.load(std::memory_order_relaxed) != 0u) {
        LockDmBlocks();
        for (int w = static_cast<int>(kMaxDmBlocks / 64) - 1; w >= 0 && got < max_count; --w) {
            uint64_t bits = dm_has_free_bits_[w];
            while (bits != 0 && got < max_count) {
                const uint32_t b = 63u - static_cast<uint32_t>(__builtin_clzll(bits));
                const size_t idx = static_cast<size_t>(w) * 64u + b;
                uint32_t fm = dm_blocks_[idx].free_mask;
                while (fm != 0 && got < max_count) {
                    const uint32_t sub = static_cast<uint32_t>(__builtin_ctz(fm));
                    fm &= fm - 1u;
                    out_phys[got++] = (static_cast<int64_t>(idx) << kDmBlockShift) +
                                      (static_cast<int64_t>(sub) << kUnitShift);
                }
                dm_blocks_[idx].free_mask = fm;
                if (fm == 0u) {
                    dm_has_free_bits_[w] &= ~(1ull << b);
                }
                bits &= ~(1ull << b);
            }
        }
        if (got > 0) {
            dm_free_subunits_.fetch_sub(static_cast<uint32_t>(got), std::memory_order_relaxed);
        }
        UnlockDmBlocks();
        if (got > 0) {
            if (out_last_rc) *out_last_rc = 0;
            return got;
        }
    }

    // A released range temporarily disappears from released_mask during kernel
    // reacquisition. A competing 64 KiB fallback must not acquire one of those holes
    // without restoring its physical view. Cached subunits above remain concurrent.
    if (dm_refill_busy_.test_and_set(std::memory_order_acquire)) {
        if (out_last_rc) *out_last_rc = EAGAIN;
        return 0;
    }
    struct RefillGuard {
        std::atomic_flag& busy;
        ~RefillGuard() { busy.clear(std::memory_order_release); }
    } refill{dm_refill_busy_};
    auto remap = [&](size_t idx, int64_t start, size_t bytes, uint32_t mask) {
        void* va = dm_phys_view_base_ + static_cast<size_t>(start);
        if (sceKernelMapDirectMemory(&va, bytes, PS5_KERNEL_PROT_CPU_READ | PS5_KERNEL_PROT_CPU_WRITE,
                                     PS5_KERNEL_MAP_FIXED, start, kUnitSize) != 0) {
            dm_blocks_[idx].missing_views.fetch_or(mask, std::memory_order_relaxed);
            residency_.partial_remap_failures.fetch_add(1, std::memory_order_relaxed);
        } else {
            dm_blocks_[idx].missing_views.fetch_and(~mask, std::memory_order_relaxed);
        }
    };

    // Second path: reclaim previously released 64 KiB sub-units inside anchored DmBlocks before
    // consuming clean 2 MiB contiguous extents that RADV / TextureCache need for >= 2 MiB BOs.
    // Fault-path fallbacks cap attempts to 2 blocks so dm_refill_busy_ is never held for 20-38 ms.
    if (dm_released_subunits_.load(std::memory_order_relaxed) != 0u) {
        const uint32_t max_reclaim_attempts = allow_64k_fallback ? 2u : 8u;
        for (uint32_t attempt = 0u; attempt < max_reclaim_attempts && got == 0u; ++attempt) {
            size_t r_idx = kMaxDmBlocks;
            uint32_t rel_all = 0u;
            bool view_active = false;
            LockDmBlocks();
            for (int w = static_cast<int>(kMaxDmBlocks / 64) - 1; w >= 0; --w) {
                uint64_t rbits = dm_has_released_bits_[w];
                if (rbits == 0ull) continue;
                const uint32_t b = 63u - static_cast<uint32_t>(__builtin_clzll(rbits));
                const size_t idx = static_cast<size_t>(w) * 64u + b;
                dm_has_released_bits_[w] &= ~(1ull << b);
                const uint32_t rel = (dm_blocks_[idx].active != 0u) ? dm_blocks_[idx].released_mask : 0u;
                if (rel == 0u) {
                    continue;
                }
                rel_all = rel;
                dm_blocks_[idx].released_mask = 0u;
                dm_released_subunits_.fetch_sub(
                    static_cast<uint32_t>(__builtin_popcount(rel_all)), std::memory_order_relaxed);
                view_active = (dm_blocks_[idx].view_mapped.load(std::memory_order_relaxed) != 0u);
                r_idx = idx;
                break;
            }
            UnlockDmBlocks();
            if (r_idx >= kMaxDmBlocks) break;

            uint32_t reclaimed_mask = 0u;
            uint32_t m = rel_all;
            while (m != 0u) {
                const uint32_t s0 = static_cast<uint32_t>(__builtin_ctz(m));
                uint32_t run = 1u;
                while (s0 + run < kDmBlockUnits && ((m >> (s0 + run)) & 1u) != 0u) ++run;
                const uint32_t rmask = (run >= 32u) ? 0xFFFFFFFFu : (((1u << run) - 1u) << s0);
                m &= ~rmask;

                const int64_t run_phys = (static_cast<int64_t>(r_idx) << kDmBlockShift) +
                                         static_cast<int64_t>(s0) * static_cast<int64_t>(kUnitSize);
                const size_t run_bytes = static_cast<size_t>(run) * kUnitSize;
                int64_t got_phys = -1;
                if (sceKernelAllocateDirectMemory(run_phys, run_phys + static_cast<int64_t>(run_bytes),
                                                  run_bytes, kUnitSize, PS5_KERNEL_DIRECT_TYPE_CPU, &got_phys) == 0 &&
                    got_phys == run_phys) {
                    if (view_active && dm_phys_view_base_ != nullptr) {
                        remap(r_idx, run_phys, run_bytes, rmask);
                    }
                    reclaimed_mask |= rmask;
                } else {
                    for (uint32_t k = 0u; k < run; ++k) {
                        const int64_t p1 = run_phys + static_cast<int64_t>(k) * static_cast<int64_t>(kUnitSize);
                        int64_t gp1 = -1;
                        if (sceKernelAllocateDirectMemory(p1, p1 + static_cast<int64_t>(kUnitSize),
                                                          kUnitSize, kUnitSize, PS5_KERNEL_DIRECT_TYPE_CPU, &gp1) == 0 &&
                            gp1 == p1) {
                            if (view_active && dm_phys_view_base_ != nullptr) {
                                remap(r_idx, p1, kUnitSize, 1u << (s0 + k));
                            }
                            reclaimed_mask |= (1u << (s0 + k));
                        }
                    }
                }
            }

            uint32_t taken_mask = 0u;
            uint32_t rem_reclaimed = reclaimed_mask;
            while (rem_reclaimed != 0u && got < max_count) {
                const uint32_t sub = static_cast<uint32_t>(__builtin_ctz(rem_reclaimed));
                rem_reclaimed &= rem_reclaimed - 1u;
                taken_mask |= (1u << sub);
                out_phys[got++] = (static_cast<int64_t>(r_idx) << kDmBlockShift) +
                                  (static_cast<int64_t>(sub) << kUnitShift);
            }
            const uint32_t leftover_free = reclaimed_mask & ~taken_mask;
            const uint32_t still_released = rel_all & ~reclaimed_mask;
            bool unmap_retired_view = false;
            LockDmBlocks();
            if (still_released != 0u) {
                dm_blocks_[r_idx].released_mask |= still_released;
                dm_released_subunits_.fetch_add(
                    static_cast<uint32_t>(__builtin_popcount(still_released)), std::memory_order_relaxed);
            }
            if (leftover_free != 0u) {
                dm_blocks_[r_idx].free_mask |= leftover_free;
                dm_has_free_bits_[r_idx >> 6] |= (1ull << (r_idx & 63u));
                dm_free_subunits_.fetch_add(
                    static_cast<uint32_t>(__builtin_popcount(leftover_free)), std::memory_order_relaxed);
            }
            if (taken_mask == 0u && dm_blocks_[r_idx].free_mask == 0u &&
                dm_blocks_[r_idx].released_mask == 0xFFFFFFFFu) {
                unmap_retired_view = (dm_blocks_[r_idx].view_mapped.exchange(0u, std::memory_order_acq_rel) != 0u);
                dm_blocks_[r_idx].active = 0u;
                dm_blocks_[r_idx].released_mask = 0u;
                dm_has_released_bits_[r_idx >> 6] &= ~(1ull << (r_idx & 63u));
                dm_blocks_live_.fetch_sub(1u, std::memory_order_relaxed);
                if (r_idx < (5632u / 2u)) {
                    dm_lower_blocks_live_.fetch_sub(1u, std::memory_order_relaxed);
                }
                dm_released_subunits_.fetch_sub(kDmBlockUnits, std::memory_order_relaxed);
            }
            UnlockDmBlocks();
            if (unmap_retired_view && dm_phys_view_base_ != nullptr) {
                void* vva = dm_phys_view_base_ + (r_idx << kDmBlockShift);
                sceKernelReserveVirtualRange(&vva, kDmBlockSize, PS5_KERNEL_MAP_FIXED, kUnitSize);
            }
            if (got > 0u) {
                SyncMemoryAccount();
                if (out_last_rc) *out_last_rc = 0;
                return got;
            }
        }
    }

    // Slow path: allocate one clean 2 MiB-aligned contiguous block from Direct Memory (preferring >= 5.5 GiB
    // so the lower 5.5 GiB stays 100% contiguous for RADV Vulkan, TextureCache slabs, RTs, and ps5_heap_malloc).
    const int64_t dm_size = sceKernelGetDirectMemorySize();
    constexpr int64_t kGpuDmReserve = 5632ll * 1024 * 1024;
    int64_t phys = 0;
    int32_t rc = (dm_size > kGpuDmReserve)
                     ? sceKernelAllocateDirectMemory(kGpuDmReserve, dm_size, kDmBlockSize, kDmBlockSize,
                                                     PS5_KERNEL_DIRECT_TYPE_CPU, &phys)
                     : -1;
    if (rc != 0) {
        rc = sceKernelAllocateDirectMemory(0, dm_size, kDmBlockSize, kDmBlockSize,
                                           PS5_KERNEL_DIRECT_TYPE_CPU, &phys);
    }
    if (rc == 0) {
        const size_t idx = static_cast<size_t>(phys >> kDmBlockShift);
        const size_t take = (max_count < kDmBlockUnits) ? max_count : kDmBlockUnits;
        for (size_t k = 0; k < take; ++k) {
            out_phys[k] = phys + static_cast<int64_t>(k) * static_cast<int64_t>(kUnitSize);
        }
        if (idx < kMaxDmBlocks) {
            bool view_ok = false;
            if (dm_phys_view_base_ != nullptr) {
                void* vva = dm_phys_view_base_ + (idx << kDmBlockShift);
                int32_t vrc = sceKernelMapDirectMemory(
                    &vva, kDmBlockSize,
                    PS5_KERNEL_PROT_CPU_READ | PS5_KERNEL_PROT_CPU_WRITE,
                    PS5_KERNEL_MAP_FIXED, phys, kDmBlockSize);
                if (vrc != 0) {
                    vva = dm_phys_view_base_ + (idx << kDmBlockShift);
                    vrc = sceKernelMapDirectMemory(
                        &vva, kDmBlockSize,
                        PS5_KERNEL_PROT_CPU_READ | PS5_KERNEL_PROT_CPU_WRITE,
                        PS5_KERNEL_MAP_FIXED, phys, kUnitSize);
                }
                view_ok = (vrc == 0);
            }
            const uint32_t rem_mask = (take >= kDmBlockUnits) ? 0u : (~((1u << take) - 1u));
            LockDmBlocks();
            dm_blocks_[idx].active = 1u;
            dm_blocks_[idx].missing_views.store(0, std::memory_order_relaxed);
            dm_blocks_[idx].view_mapped.store(view_ok ? 1u : 0u, std::memory_order_release);
            dm_blocks_[idx].free_mask = rem_mask;
            dm_blocks_[idx].released_mask = 0u;
            dm_has_released_bits_[idx >> 6] &= ~(1ull << (idx & 63u));
            if (rem_mask != 0u) {
                dm_has_free_bits_[idx >> 6] |= (1ull << (idx & 63u));
                dm_free_subunits_.fetch_add(static_cast<uint32_t>(kDmBlockUnits - take), std::memory_order_relaxed);
            }
            dm_blocks_live_.fetch_add(1u, std::memory_order_relaxed);
            if (idx < static_cast<size_t>(kGpuDmReserve >> kDmBlockShift)) {
                dm_lower_blocks_live_.fetch_add(1u, std::memory_order_relaxed);
            }
            UnlockDmBlocks();
            SyncMemoryAccount();
        } else {
            standalone_units_.fetch_add(static_cast<uint32_t>(take), std::memory_order_relaxed);
            if (take < kDmBlockUnits)
                sceKernelReleaseDirectMemory(phys + static_cast<int64_t>(take) * static_cast<int64_t>(kUnitSize),
                                             (kDmBlockUnits - take) * kUnitSize);
        }
        if (out_last_rc) *out_last_rc = 0;
        return take;
    }

    if (allow_64k_fallback) {
        int32_t rc64 = (dm_size > kGpuDmReserve)
                           ? sceKernelAllocateDirectMemory(kGpuDmReserve, dm_size, kUnitSize, kUnitSize,
                                                           PS5_KERNEL_DIRECT_TYPE_CPU, &phys)
                           : -1;
        if (rc64 != 0) {
            rc64 = sceKernelAllocateDirectMemory(0, dm_size, kUnitSize, kUnitSize,
                                                 PS5_KERNEL_DIRECT_TYPE_CPU, &phys);
        }
        if (rc64 == 0) {
            const size_t idx64 = static_cast<size_t>(phys >> kDmBlockShift);
            const uint32_t sub64 = static_cast<uint32_t>((phys >> kUnitShift) & (kDmBlockUnits - 1u));
            const uint32_t bit64 = 1u << sub64;
            bool remap_view64 = false;
            LockDmBlocks();
            if (dm_blocks_ != nullptr && idx64 < kMaxDmBlocks && dm_blocks_[idx64].active != 0u &&
                (dm_blocks_[idx64].released_mask & bit64) != 0u) {
                dm_blocks_[idx64].released_mask &= ~bit64;
                if (dm_blocks_[idx64].released_mask == 0u) {
                    dm_has_released_bits_[idx64 >> 6] &= ~(1ull << (idx64 & 63u));
                }
                dm_released_subunits_.fetch_sub(1u, std::memory_order_relaxed);
                remap_view64 = (dm_blocks_[idx64].view_mapped.load(std::memory_order_relaxed) != 0u);
            } else {
                standalone_units_.fetch_add(1, std::memory_order_relaxed);
            }
            UnlockDmBlocks();
            if (remap_view64 && dm_phys_view_base_ != nullptr) {
                remap(idx64, phys, kUnitSize, bit64);
            }
            out_phys[0] = phys;
            if (out_last_rc) *out_last_rc = 0;
            return 1;
        }
        rc = rc64;
    }
    if (out_last_rc) *out_last_rc = rc;
    return 0;
}

void GuestMemory::FreePhys64K(int64_t phys) {
    const size_t idx = static_cast<size_t>(phys >> kDmBlockShift);
    const uint32_t sub = static_cast<uint32_t>((phys >> kUnitShift) & (kDmBlockUnits - 1u));
    bool release_block = false;
    bool release_2m_view = false;
    bool release_64k = false;
    uint32_t to_release_mask = 0u;
    LockDmBlocks();
    if (dm_blocks_ != nullptr && idx < kMaxDmBlocks && dm_blocks_[idx].active != 0u) {
        const uint32_t bit = 1u << sub;
        if ((dm_blocks_[idx].released_mask & bit) != 0u) {
            release_64k = true;
        } else {
            if (dm_owner_unit_ != nullptr) {
                dm_owner_unit_[idx * kDmBlockUnits + sub].store(kDmOwnerNone, std::memory_order_relaxed);
            }
            if ((dm_blocks_[idx].free_mask & bit) == 0u) {
                const uint32_t prev_fm = dm_blocks_[idx].free_mask;
                const uint32_t nfm = prev_fm | bit;
                const uint32_t rel = dm_blocks_[idx].released_mask;
                if ((nfm | rel) == 0xFFFFFFFFu) {
                    release_2m_view = (dm_blocks_[idx].view_mapped.exchange(0u, std::memory_order_acq_rel) != 0u);
                    dm_blocks_[idx].active = 0u;
                    dm_blocks_[idx].free_mask = 0u;
                    dm_blocks_[idx].released_mask = 0u;
                    dm_has_free_bits_[idx >> 6] &= ~(1ull << (idx & 63u));
                    dm_has_released_bits_[idx >> 6] &= ~(1ull << (idx & 63u));
                    dm_blocks_live_.fetch_sub(1u, std::memory_order_relaxed);
                    if (idx < (5632u / 2u)) {
                        dm_lower_blocks_live_.fetch_sub(1u, std::memory_order_relaxed);
                    }
                    const uint32_t prev_cnt = static_cast<uint32_t>(__builtin_popcount(prev_fm));
                    if (prev_cnt > 0u) {
                        dm_free_subunits_.fetch_sub(prev_cnt, std::memory_order_relaxed);
                    }
                    const uint32_t rel_cnt = static_cast<uint32_t>(__builtin_popcount(rel));
                    if (rel_cnt > 0u) {
                        dm_released_subunits_.fetch_sub(rel_cnt, std::memory_order_relaxed);
                    }
                    to_release_mask = nfm;
                    release_block = true;
                } else {
                    dm_blocks_[idx].free_mask = nfm;
                    dm_has_free_bits_[idx >> 6] |= (1ull << (idx & 63u));
                    dm_free_subunits_.fetch_add(1u, std::memory_order_relaxed);
                }
            }
        }
    } else {
        release_64k = true;
    }
    UnlockDmBlocks();
    if (release_block) {
        if (release_2m_view && dm_phys_view_base_ != nullptr) {
            void* vva = dm_phys_view_base_ + (idx << kDmBlockShift);
            sceKernelReserveVirtualRange(&vva, kDmBlockSize, PS5_KERNEL_MAP_FIXED, kUnitSize);
        }
        if (to_release_mask == 0xFFFFFFFFu) {
            sceKernelReleaseDirectMemory(static_cast<int64_t>(idx) << kDmBlockShift, kDmBlockSize);
        } else {
            uint32_t m = to_release_mask;
            while (m != 0u) {
                const uint32_t s0 = static_cast<uint32_t>(__builtin_ctz(m));
                uint32_t run = 1u;
                while (s0 + run < kDmBlockUnits && ((m >> (s0 + run)) & 1u) != 0u) ++run;
                const uint32_t rmask = (run >= 32u) ? 0xFFFFFFFFu : (((1u << run) - 1u) << s0);
                m &= ~rmask;
                sceKernelReleaseDirectMemory(
                    (static_cast<int64_t>(idx) << kDmBlockShift) +
                        static_cast<int64_t>(s0) * static_cast<int64_t>(kUnitSize),
                    static_cast<size_t>(run) * kUnitSize);
            }
        }
        SyncMemoryAccount();
    } else if (release_64k) {
        standalone_units_.fetch_sub(1, std::memory_order_relaxed);
        sceKernelReleaseDirectMemory(phys, kUnitSize);
    }
}

size_t GuestMemory::ReleaseTrappedDmSubunits(size_t max_subunits, size_t keep_pool_subunits) {
    if (dm_blocks_ == nullptr || max_subunits == 0u) return 0u;
    size_t released_subs = 0u;
    static constexpr uint32_t kMinTierFree[2] = {4u, 1u};
    for (uint32_t tier = 0u; tier < 2u && released_subs < max_subunits &&
                             !stop_stock_.load(std::memory_order_acquire); ++tier) {
        const uint32_t min_fc = kMinTierFree[tier];
        for (size_t w = 0; w < kMaxDmBlocks / 64 && released_subs < max_subunits &&
                           !stop_stock_.load(std::memory_order_acquire); ++w) {
            if (dm_free_subunits_.load(std::memory_order_relaxed) <= keep_pool_subunits) {
                if (released_subs > 0u) SyncMemoryAccount();
                return released_subs;
            }
            LockDmBlocks();
            uint64_t bits = dm_has_free_bits_[w];
            UnlockDmBlocks();
            while (bits != 0u && released_subs < max_subunits &&
                   !stop_stock_.load(std::memory_order_acquire)) {
                if (dm_free_subunits_.load(std::memory_order_relaxed) <= keep_pool_subunits) {
                    if (released_subs > 0u) SyncMemoryAccount();
                    return released_subs;
                }
                const uint32_t b = static_cast<uint32_t>(__builtin_ctzll(bits));
                bits &= bits - 1ull;
                const size_t idx = w * 64u + b;
                uint32_t take_mask = 0u;
                bool view_active = false;
                bool retired_whole = false;
                LockDmBlocks();
                const uint32_t cur_pool = dm_free_subunits_.load(std::memory_order_relaxed);
                if (cur_pool > keep_pool_subunits && dm_blocks_[idx].active != 0u) {
                    const uint32_t fm = dm_blocks_[idx].free_mask;
                    const uint32_t fc = static_cast<uint32_t>(__builtin_popcount(fm));
                    if (fc >= min_fc) {
                        take_mask = fm;
                        const uint32_t rel = dm_blocks_[idx].released_mask;
                        if ((fm | rel) == 0xFFFFFFFFu) {
                            view_active = (dm_blocks_[idx].view_mapped.exchange(0u, std::memory_order_acq_rel) != 0u);
                            dm_blocks_[idx].active = 0u;
                            dm_blocks_[idx].free_mask = 0u;
                            dm_blocks_[idx].released_mask = 0u;
                            dm_has_free_bits_[idx >> 6] &= ~(1ull << (idx & 63u));
                            dm_has_released_bits_[idx >> 6] &= ~(1ull << (idx & 63u));
                            dm_blocks_live_.fetch_sub(1u, std::memory_order_relaxed);
                            if (idx < (5632u / 2u)) {
                                dm_lower_blocks_live_.fetch_sub(1u, std::memory_order_relaxed);
                            }
                            dm_free_subunits_.fetch_sub(fc, std::memory_order_relaxed);
                            const uint32_t rel_cnt = static_cast<uint32_t>(__builtin_popcount(rel));
                            if (rel_cnt > 0u) {
                                dm_released_subunits_.fetch_sub(rel_cnt, std::memory_order_relaxed);
                            }
                            retired_whole = true;
                        } else {
                            view_active = (dm_blocks_[idx].view_mapped.load(std::memory_order_relaxed) != 0u);
                            dm_blocks_[idx].free_mask = 0u;
                            dm_blocks_[idx].released_mask = rel | fm;
                            dm_has_free_bits_[idx >> 6] &= ~(1ull << (idx & 63u));
                            dm_free_subunits_.fetch_sub(fc, std::memory_order_relaxed);
                            dm_released_subunits_.fetch_add(fc, std::memory_order_relaxed);
                        }
                        residency_.released.fetch_add(fc, std::memory_order_relaxed);
                        released_subs += fc;
                    }
                }
                UnlockDmBlocks();
                if (take_mask == 0u) continue;
                if (retired_whole && view_active && dm_phys_view_base_ != nullptr) {
                    void* vva = dm_phys_view_base_ + (idx << kDmBlockShift);
                    sceKernelReserveVirtualRange(&vva, kDmBlockSize, PS5_KERNEL_MAP_FIXED, kUnitSize);
                }
                uint32_t m = take_mask;
                while (m != 0u) {
                    const uint32_t s0 = static_cast<uint32_t>(__builtin_ctz(m));
                    uint32_t run = 1u;
                    while (s0 + run < kDmBlockUnits && ((m >> (s0 + run)) & 1u) != 0u) ++run;
                    const uint32_t rmask = (run >= 32u) ? 0xFFFFFFFFu : (((1u << run) - 1u) << s0);
                    m &= ~rmask;
                    if (!retired_whole && view_active && dm_phys_view_base_ != nullptr) {
                        void* vva = dm_phys_view_base_ + (idx << kDmBlockShift) + static_cast<size_t>(s0) * kUnitSize;
                        sceKernelReserveVirtualRange(&vva, static_cast<size_t>(run) * kUnitSize,
                                                     PS5_KERNEL_MAP_FIXED, kUnitSize);
                    }
                    sceKernelReleaseDirectMemory(
                        (static_cast<int64_t>(idx) << kDmBlockShift) +
                            static_cast<int64_t>(s0) * static_cast<int64_t>(kUnitSize),
                        static_cast<size_t>(run) * kUnitSize);
                }
                if (!retired_whole) {
                    LockDmBlocks();
                    if (dm_blocks_[idx].active != 0u && dm_blocks_[idx].released_mask != 0u) {
                        dm_has_released_bits_[idx >> 6] |= (1ull << (idx & 63u));
                    }
                    UnlockDmBlocks();
                }
            }
        }
    }
    if (released_subs > 0u) SyncMemoryAccount();
    return released_subs;
}

// Resolve the expensive reverse-owner and lazy-range hints once per compaction
// pass, outside the spinlock shared with guest faults. Stale ranks are harmless:
// only free_mask under the lock can convey ownership of a destination.
void GuestMemory::RankDenseDestinations() {
    auto& plan = compact_plan_;
    std::memset(plan.head, 0, sizeof(plan.head));
    std::memset(plan.used, 0, sizeof(plan.used));
    LazyRangeSnap range{};
    for (size_t w = 0; w < kMaxDmBlocks / 64; ++w) {
        uint32_t masks[64];
        LockDmBlocks();
        const uint64_t bits = dm_has_free_bits_[w];
        for (uint64_t left = bits; left; left &= left - 1) {
            const unsigned bit = __builtin_ctzll(left);
            const auto& blk = dm_blocks_[64 * w + bit];
            masks[bit] = blk.free_mask | blk.released_mask;
        }
        UnlockDmBlocks();
        for (uint64_t left = bits; left; left &= left - 1) {
            const unsigned bit = __builtin_ctzll(left);
            const size_t idx = 64 * w + bit;
            bool anchored = false;
            for (uint32_t live = ~masks[bit]; live; live &= live - 1) {
                const uint32_t u = dm_owner_unit_[idx * kDmBlockUnits + __builtin_ctz(live)]
                                       .load(std::memory_order_relaxed);
                if (u >= kTotalUnits || IsUnitPinned(u) || park_sec_[u] == UINT32_MAX ||
                    ((u < range.first_unit || u - range.first_unit >= range.count) &&
                     !FindLazyRangeForUnit(u, &range))) {
                    anchored = true;
                    break;
                }
            }
            // Upper physical memory first, then pinned blocks and the tightest fit.
            const unsigned group = (idx < CompactPlan::kUpper ? 2u : 0u) + !anchored;
            auto& head = plan.head[group][__builtin_popcount(masks[bit])];
            plan.next[idx] = head;
            head = static_cast<uint16_t>(idx + 1u);
        }
    }
    plan.built = true;
}

bool GuestMemory::AllocDenseSubunit(int64_t* out_phys, size_t exclude_idx, uint32_t src_free_bits) {
    auto& plan = compact_plan_;
    if (!plan.built) RankDenseDestinations();
    for (unsigned group = 0; group < 4u; ++group) {
        const bool escape_low = exclude_idx < CompactPlan::kUpper && group < 2u;
        const bool anchored = (group & 1u) == 0u;
        for (unsigned count = 1; count <= kDmBlockUnits; ++count) {
            auto* link = &plan.head[group][count];
            while (*link) {
                const size_t idx = *link - 1u;
                if (idx == exclude_idx) {
                    *link = plan.next[idx];
                    continue;
                }
                LockDmBlocks();
                auto& dst = dm_blocks_[idx];
                const uint32_t fm = dst.free_mask;
                if (!dst.active || !fm) {
                    UnlockDmBlocks();
                    *link = plan.next[idx];
                    continue;
                }
                const uint32_t holes = __builtin_popcount(fm | dst.released_mask);
                if (!escape_low && !anchored &&
                    (holes > src_free_bits || (holes == src_free_bits && idx < exclude_idx))) {
                    UnlockDmBlocks();
                    link = &plan.next[idx];
                    continue;
                }
                const unsigned sub = __builtin_ctz(fm);
                dst.free_mask = fm & (fm - 1u);
                if (!dst.free_mask) {
                    dm_has_free_bits_[idx >> 6] &= ~(1ull << (idx & 63u));
                    *link = plan.next[idx];
                }
                dm_free_subunits_.fetch_sub(1u, std::memory_order_relaxed);
                UnlockDmBlocks();
                plan.used[idx >> 6] |= 1ull << (idx & 63u);
                *out_phys = (static_cast<int64_t>(idx) << kDmBlockShift) +
                            (static_cast<int64_t>(sub) << kUnitShift);
                return true;
            }
        }
    }
    return false;
}

size_t GuestMemory::CompactNearlyEmptyDmBlocks(uint32_t max_blocks, bool urgent, bool critical) {
    if (dm_blocks_ == nullptr || dm_owner_unit_ == nullptr ||
        compact_staging_ == nullptr || max_blocks == 0u) {
        return 0u;
    }
    // Step down all the way to 1 free sub-unit during scene transitions or heavy pool bloat
    // (e.g. 3,600+ DmBlocks holding 1..3 free sub-units each = 600-700 MiB trapped Direct Memory!),
    // scanning sparsest blocks first (>=12 free -> 4..11 free -> 1..3 free) to minimize copies.
    const uint32_t free_subs = dm_free_subunits_.load(std::memory_order_relaxed);
    if (free_subs < kDmBlockUnits) {
        return 0u;
    }
    // The transition owner may also request compaction. Never wait for it or share
    // a staging mapping with the packer while compressing a different unit.
    if (compact_busy_.test_and_set(std::memory_order_acquire)) return 0;
    struct Finish {
        GuestMemory* owner;
        uint64_t started;
        ~Finish() {
            owner->residency_.compact_ns.fetch_add(platform::NowNs() - started, std::memory_order_relaxed);
            owner->compact_busy_.clear(std::memory_order_release);
        }
    } finish{this, platform::NowNs()};
    const bool transition = (scene_transition_reclaim_.load(std::memory_order_relaxed) != 0u);
    const uint64_t comp_now_ns = platform::NowNs();
    const uint32_t comp_now_sec = static_cast<uint32_t>(
        (comp_now_ns > launch_ns_ ? (comp_now_ns - launch_ns_) : 0ull) / 1'000'000'000ull) + 1u;
    const uint32_t min_free_bits =
        ((transition && free_subs >= kDmBlockUnits) ||
         (critical && free_subs >= (external_dm_waiters_.load(std::memory_order_relaxed) != 0u ? 64u : 512u)) ||
         (urgent && free_subs >= 2048u) || (free_subs >= 6144u)) ? 1u
        : ((critical && free_subs >= 256u) ? 4u
        : ((urgent && free_subs >= 1024u) ? 4u
        : ((urgent || free_subs >= 3072u) ? 8u : 16u)));
    compact_plan_.built = false;
    size_t released = 0u;

    static constexpr uint32_t kTierBounds[3][2] = {
        {12u, kDmBlockUnits - 1u},
        {4u, 11u},
        {1u, 3u},
    };
    for (uint32_t tier = 0u; tier < 3u && released < max_blocks &&
                             !stop_stock_.load(std::memory_order_acquire); ++tier) {
        const uint32_t tier_hi = kTierBounds[tier][1];
        if (min_free_bits > tier_hi) continue;
        const uint32_t tier_lo = (min_free_bits > kTierBounds[tier][0]) ? min_free_bits : kTierBounds[tier][0];

    // Scan low-to-high physical address so lower DmBlocks closest to GPU Direct Memory drain first.
    for (size_t w = 0; w < kMaxDmBlocks / 64 && released < max_blocks &&
                       !stop_stock_.load(std::memory_order_acquire); ++w) {
        uint64_t bits = 0u;
        LockDmBlocks();
        // A kernel release may leave zero locally free units and just one
        // relocatable page. Evacuate that page without reclaiming OS-owned holes.
        bits = dm_has_free_bits_[w] | dm_has_released_bits_[w];
        UnlockDmBlocks();
        while (bits != 0u && released < max_blocks && !stop_stock_.load(std::memory_order_acquire)) {
            const uint32_t b = static_cast<uint32_t>(__builtin_ctzll(bits));
            bits &= bits - 1ull;
            if (compact_plan_.built && (compact_plan_.used[w] & (1ull << b))) continue;
            const size_t idx = w * 64u + b;

            uint32_t fm = 0u;
            uint32_t rel = 0u;
            uint8_t active = 0u;
            LockDmBlocks();
            active = dm_blocks_[idx].active;
            fm = dm_blocks_[idx].free_mask;
            rel = dm_blocks_[idx].released_mask;
            UnlockDmBlocks();
            if (active == 0u) continue;
            const uint32_t nonlive_mask = fm | rel;
            const uint32_t free_cnt = static_cast<uint32_t>(__builtin_popcount(nonlive_mask));
            if (free_cnt < tier_lo || free_cnt > tier_hi || free_cnt >= kDmBlockUnits) continue;

            // Pre-verify every remaining live sub-unit in this 2 MiB block is a relocatable,
            // non-pinned lazy unit before doing any copy work.
            uint32_t live_subs[kDmBlockUnits]{};
            uint32_t live_units[kDmBlockUnits]{};
            uint32_t live_cnt = 0u;
            bool block_relocatable = true;
            uint32_t live_mask = ~nonlive_mask;
            while (live_mask != 0u) {
                const uint32_t sub = static_cast<uint32_t>(__builtin_ctz(live_mask));
                live_mask &= live_mask - 1u;
                const uint32_t u = dm_owner_unit_[idx * kDmBlockUnits + sub].load(std::memory_order_relaxed);
                if (u == kDmOwnerNone || !FindLazyRangeForUnit(u, nullptr) || IsUnitPinned(u) ||
                    park_sec_[u] == UINT32_MAX) {
                    block_relocatable = false;
                    break;
                }
                const uint64_t wp = unit_table_[u].load(std::memory_order_relaxed);
                if ((wp & kBusyBit) != 0ull) {
                    block_relocatable = false;
                    break;
                }
                const auto st = static_cast<UnitState>(wp & kStateMask);
                const int64_t exp_phys = (static_cast<int64_t>(idx) << kDmBlockShift) +
                                         (static_cast<int64_t>(sub) << kUnitShift);
                const int64_t cur_phys = static_cast<int64_t>(wp >> kPhysShift) << kUnitShift;
                const bool allow_warm = urgent;
                const bool protected_hot = !critical && history_ != nullptr &&
                                           history_[u].no_swap_until.load(std::memory_order_relaxed) > comp_now_sec;
                if (protected_hot ||
                    (st != UnitState::Parked && !(allow_warm && st == UnitState::Warm)) || cur_phys != exp_phys) {
                    block_relocatable = false;
                    break;
                }
                live_subs[live_cnt] = sub;
                live_units[live_cnt] = u;
                ++live_cnt;
            }
            if (!block_relocatable || live_cnt == 0u) continue;
            const uint32_t cur_free_subs = dm_free_subunits_.load(std::memory_order_relaxed);
            const uint32_t self_fm_cnt = static_cast<uint32_t>(__builtin_popcount(fm));
            if (cur_free_subs < self_fm_cnt + live_cnt) {
                if (cur_free_subs < kDmBlockUnits) return released;
                continue;
            }

            bool all_moved = true;
            for (uint32_t k = 0; k < live_cnt && !stop_stock_.load(std::memory_order_acquire); ++k) {
                const uint32_t sub = live_subs[k];
                const size_t u = live_units[k];
                const int64_t old_phys = (static_cast<int64_t>(idx) << kDmBlockShift) +
                                         (static_cast<int64_t>(sub) << kUnitShift);
                int64_t new_phys = -1;
                if (!AllocDenseSubunit(&new_phys, idx, free_cnt)) {
                    all_moved = false;
                    break;
                }

                // Fast peek to choose lock order: Parked needs only LockUnit; Warm needs park_io_mtx_ first.
                const uint64_t peek_w = unit_table_[u].load(std::memory_order_acquire);
                const auto peek_st = static_cast<UnitState>(peek_w & kStateMask);
                bool need_io_mtx = (peek_st == UnitState::Warm);
                if (need_io_mtx) {
                    pthread_mutex_lock(&park_io_mtx_);
                    packer_parking_.store(1u, std::memory_order_seq_cst);
                    if (external_dm_waiters_.load(std::memory_order_relaxed) == 0u &&
                        host_io_active_.load(std::memory_order_seq_cst) != 0u) {
                        packer_parking_.store(0u, std::memory_order_release);
                        pthread_mutex_unlock(&park_io_mtx_);
                        FreePhys64K(new_phys);
                        all_moved = false;
                        break;
                    }
                }
                uint64_t uw = 0;
                if (!TryLockUnit(u, uw)) {
                    if (need_io_mtx) {
                        packer_parking_.store(0u, std::memory_order_release);
                        pthread_mutex_unlock(&park_io_mtx_);
                    }
                    FreePhys64K(new_phys);
                    all_moved = false;
                    break;
                }
                const auto st = static_cast<UnitState>(uw & kStateMask);
                const int64_t cur_phys = static_cast<int64_t>(uw >> kPhysShift) << kUnitShift;
                bool moved = false;
                const bool protected_hot_lk = !critical && history_ != nullptr &&
                                              history_[u].no_swap_until.load(std::memory_order_relaxed) > comp_now_sec;
                // Re-verify the lazy range after acquiring the unit lock so concurrent
                // unmap/remap cannot leave us remapping a stale fastmem VA.
                LazyRangeSnap lr{};
                bool can_reloc = !protected_hot_lk &&
                                 (st == UnitState::Parked || (urgent && need_io_mtx && st == UnitState::Warm)) &&
                                 cur_phys == old_phys && !IsUnitPinned(u) && park_sec_[u] != UINT32_MAX &&
                                 fastmem_base_ != nullptr && FindLazyRangeForUnit(u, &lr);
                uint64_t fastmem_gva = 0ull;
                if (can_reloc) {
                    const uint64_t unit_off = static_cast<uint64_t>(u - lr.first_unit) * kUnitSize;
                    if ((lr.va & (kUnitSize - 1u)) != 0ull || lr.va > kFastmemSize - kUnitSize ||
                        unit_off > (kFastmemSize - kUnitSize) - lr.va) {
                        can_reloc = false;
                    } else {
                        fastmem_gva = lr.va + unit_off;
                    }
                }
                if (can_reloc) {
                    void* bva = backing_base_ + u * kUnitSize;
                    void* fva = fastmem_base_ + fastmem_gva;
                    const bool unmapped_warm = st == UnitState::Warm &&
                                               ReserveUnitViews(u, 1, &uw, fastmem_base_ + fastmem_gva);
                    if (st == UnitState::Parked || unmapped_warm) {
                        const uint8_t* src_view = PhysViewPtr(old_phys);
                        uint8_t* dst_view = PhysViewPtr(new_phys);
                        bool copy_ok = false;
                        int32_t m1 = -1;
                        if (src_view != nullptr && dst_view != nullptr) {
                            PageCodec::StreamCopyCold(dst_view, src_view, kUnitSize);
                            copy_ok = true;
                        } else {
                            void* sva = compact_staging_ + kUnitSize;
                            void* dva = compact_staging_;
                            m1 = sceKernelMapDirectMemory(&sva, kUnitSize, PS5_KERNEL_PROT_CPU_READ,
                                                          PS5_KERNEL_MAP_FIXED, old_phys, kUnitSize);
                            const int32_t m2 = (m1 == 0)
                                                   ? sceKernelMapDirectMemory(
                                                         &dva, kUnitSize,
                                                         PS5_KERNEL_PROT_CPU_READ | PS5_KERNEL_PROT_CPU_WRITE,
                                                         PS5_KERNEL_MAP_FIXED, new_phys, kUnitSize)
                                                   : -1;
                            if (m1 == 0 && m2 == 0) {
                                std::memcpy(compact_staging_, compact_staging_ + kUnitSize, kUnitSize);
                                void* us = compact_staging_ + kUnitSize;
                                void* ud = compact_staging_;
                                sceKernelReserveVirtualRange(&us, kUnitSize, PS5_KERNEL_MAP_FIXED, kUnitSize);
                                sceKernelReserveVirtualRange(&ud, kUnitSize, PS5_KERNEL_MAP_FIXED, kUnitSize);
                                copy_ok = true;
                            }
                        }
                        if (m1 == 0 && !copy_ok) {
                            void* us = compact_staging_ + kUnitSize;
                            sceKernelReserveVirtualRange(&us, kUnitSize, PS5_KERNEL_MAP_FIXED, kUnitSize);
                        }
                        // Commit the copy once, including on a partial remap. A fault
                        // repairs a missing alias on the same physical page. Rolling
                        // back after publishing either alias could lose a CPU write.
                        const auto dest = copy_ok ? new_phys : old_phys;
                        uint64_t new_word = (static_cast<uint64_t>(dest >> kUnitShift) << kPhysShift) |
                                            static_cast<uint64_t>(st);
                        if (unmapped_warm) {
                            if ((uw & kMissingBackingBit) ||
                                sceKernelMapDirectMemory(&bva, kUnitSize,
                                    PS5_KERNEL_PROT_CPU_READ | PS5_KERNEL_PROT_CPU_WRITE |
                                    PS5_KERNEL_PROT_GPU_READ | PS5_KERNEL_PROT_GPU_WRITE,
                                    PS5_KERNEL_MAP_FIXED, dest, kUnitSize) != 0) {
                                new_word |= kMissingBackingBit;
                            }
                            if (sceKernelMapDirectMemory(&fva, kUnitSize,
                                    PS5_KERNEL_PROT_CPU_READ | PS5_KERNEL_PROT_CPU_WRITE,
                                    PS5_KERNEL_MAP_FIXED, dest, kUnitSize) != 0) {
                                new_word |= kMissingFastmemBit;
                            }
                        }
                        if (copy_ok) {
                            const auto sub = static_cast<size_t>(new_phys >> kUnitShift);
                            if (sub < kMaxDmBlocks * kDmBlockUnits)
                                dm_owner_unit_[sub].store(static_cast<uint32_t>(u), std::memory_order_relaxed);
                            moved = true;
                        }
                        UnlockUnit(u, new_word);
                    } else {
                        UnlockUnit(u, uw);
                    }
                } else {
                    UnlockUnit(u, uw);
                }

                if (need_io_mtx) {
                    packer_parking_.store(0u, std::memory_order_release);
                    pthread_mutex_unlock(&park_io_mtx_);
                }
                if (moved) {
                    FreePhys64K(old_phys);
                    if (!transition && !critical && (k & 3u) == 3u) usleep(1000);
                } else {
                    FreePhys64K(new_phys);
                    all_moved = false;
                    break;
                }
            }

            if (all_moved) {
                LockDmBlocks();
                const bool freed_2m = (dm_blocks_[idx].active == 0u);
                UnlockDmBlocks();
                if (freed_2m) {
                    ++released;
                    compacted_blocks_.fetch_add(1u, std::memory_order_relaxed);
                    if (!transition && !critical) usleep(urgent ? 400 : 2000);
                }
            }
        }
    }
    }
    return released;
}

void GuestMemory::StockWorkerLoop() {
    while (!stop_stock_.load(std::memory_order_acquire)) {
        if (stock_refill_boosted_.exchange(false, std::memory_order_acq_rel)) {
            (void)scePthreadSetprio(pthread_self(), 650);
        }
        const bool in_trans = (scene_transition_reclaim_.load(std::memory_order_acquire) != 0u);
        const uint64_t tail = stock_tail_.load(std::memory_order_relaxed);
        const uint64_t head = stock_head_.load(std::memory_order_acquire);
        const uint64_t queued = tail - head;
        uint64_t dm_free_hint = 0ull;
        const bool have_dm_hint = platform::GetCachedDmStats(&dm_free_hint);
        if (in_trans && (!have_dm_hint || dm_free_hint < (2048ull << 20) || queued >= 64u)) {
            usleep(2000);
            continue;
        }
        if (have_dm_hint && dm_free_hint < 192ull * 1024 * 1024) {
            usleep(2000);
            continue;
        }
        const uint64_t target_cap =
            (in_trans
                 ? 64u
                 : ((have_dm_hint && dm_free_hint < 256ull * 1024 * 1024)
                        ? (kStockChunkUnits / 2u)
                        : ((have_dm_hint && dm_free_hint < 512ull * 1024 * 1024) ? kStockChunkUnits : kStockCapacity)));
        if (queued >= target_cap || queued + kStockChunkUnits > kStockCapacity) {
            usleep(1000);
            continue;
        }

        int64_t raw_phys[kStockChunkUnits];
        size_t raw_got = 0;
        const size_t replenish = std::min<size_t>(kStockChunkUnits, target_cap - queued);
        // Under pressure refill in half-chunks, without waiting for the last unit to fault.
        if (replenish < kStockChunkUnits / 2) {
            usleep(1000);
            continue;
        }
        while (raw_got < replenish) {
            const size_t n = AllocPhys64KBatch(raw_phys + raw_got, replenish - raw_got, false);
            if (stock_refill_boosted_.exchange(false, std::memory_order_acq_rel)) {
                (void)scePthreadSetprio(pthread_self(), 650);
            }
            if (n == 0) break;
            raw_got += n;
        }
        size_t got = 0, staged_end = 0;
        const size_t run_cap = HOT_PARAM(warm_run_units);
        while (got < raw_got) {
            const int64_t first = raw_phys[got];
            size_t n = 1;
            const size_t in_block = (first >> kUnitShift) & (kDmBlockUnits - 1);
            while (n < run_cap && got + n < raw_got && in_block + n < kDmBlockUnits &&
                   raw_phys[got + n] == first + static_cast<int64_t>(n * kUnitSize)) ++n;
            // Stock owns these subunits until publication. Touch the same private
            // alias used for subsequent restores, without remapping it twice.
            if (auto* view = PhysViewPtr(first)) {
                size_t covered = 1;
                while (covered < n && PhysViewPtr(raw_phys[got + covered])) ++covered;
                std::memset(view, 0, covered * kUnitSize);
                got += covered;
                continue;
            }
            void* va = staging_base_ + got * kUnitSize;
            auto map = [&](size_t count) {
                va = staging_base_ + got * kUnitSize;
                return sceKernelMapDirectMemory(&va, count * kUnitSize,
                                                PS5_KERNEL_PROT_CPU_READ | PS5_KERNEL_PROT_CPU_WRITE,
                                                PS5_KERNEL_MAP_FIXED, first, kUnitSize) == 0;
            };
            if (n > 1 && !map(n)) n = 1;
            if (n == 1 && !map(1)) {
                for (size_t j = got; j < raw_got; ++j) FreePhys64K(raw_phys[j]);
                break;
            }
            std::memset(va, 0, n * kUnitSize);
            got += n;
            staged_end = got;
        }
        if (got == 0) {
            usleep(5000);
            continue;
        }
        if (staged_end) {
            void* park_va = staging_base_;
            sceKernelReserveVirtualRange(&park_va, staged_end * kUnitSize, PS5_KERNEL_MAP_FIXED, kUnitSize);
        }

        uint64_t cur_tail = tail;
        for (size_t i = 0; i < got; ++i) {
            StockSlot& slot = stock_ring_[cur_tail & (kStockCapacity - 1)];
            uint32_t spins = 0u;
            while (slot.seq.load(std::memory_order_acquire) != cur_tail) {
                if (stop_stock_.load(std::memory_order_acquire)) {
                    for (size_t j = i; j < got; ++j) {
                        FreePhys64K(raw_phys[j]);
                    }
                    return;
                }
                if (++spins < 256u) {
                    _mm_pause();
                } else {
                    usleep(50);
                    spins = 0u;
                }
            }
            slot.phys.store(raw_phys[i], std::memory_order_relaxed);
            slot.seq.store(cur_tail + 1, std::memory_order_release);
            ++cur_tail;
        }
        stock_tail_.store(cur_tail, std::memory_order_release);
    }
}


// Inspect a stable CPU view without faulting a second alias into the process.
// The debug worker must never block on a paused guest holding a unit lock.
template<class F>
bool GuestMemory::WithDebugUnit(size_t u, F access) const {
    if (GetUnitState(u) != UnitState::Warm) return false;
    auto* self = const_cast<GuestMemory*>(this);
    uint64_t word = 0;
    if (!self->TryLockUnit(u, word)) return false;
    uint8_t* view = nullptr;
    if (static_cast<UnitState>(word & kStateMask) == UnitState::Warm) {
        view = (word & kMissingBackingBit)
            ? PhysViewPtr(static_cast<int64_t>(word >> kPhysShift) << kUnitShift)
            : backing_base_ + u * kUnitSize;
        if (view) access(view);
    }
    self->UnlockUnit(u, word);
    return view != nullptr;
}

size_t GuestMemory::DebugPeek(uint64_t guest_va, uint8_t* out, size_t len) const {
    size_t done = 0;
    while (done < len) {
        const uint64_t va = guest_va + done;
        LazyRangeSnap lr{};
        if (FindLazyRangeForVa(va, 1u, &lr)) {
            const size_t u = lr.first_unit + static_cast<size_t>((va - lr.va) >> kUnitShift);
            const size_t in_unit = static_cast<size_t>(va & (kUnitSize - 1));
            const size_t n = (len - done < kUnitSize - in_unit) ? (len - done) : (kUnitSize - in_unit);
            if (!WithDebugUnit(u, [&](const uint8_t* p) { std::memcpy(out + done, p + in_unit, n); })) break;
            done += n;
            continue;
        }
#ifndef MARIACHII_HOST_BUILD
        if (fastmem_base_ == nullptr || va >= kFastmemSize) break;
        void* seg_start = nullptr;
        void* seg_end = nullptr;
        uint32_t prot = 0;
        const uintptr_t ptr = reinterpret_cast<uintptr_t>(fastmem_base_ + va);
        if (sceKernelQueryMemoryProtection(reinterpret_cast<void*>(ptr), &seg_start, &seg_end, &prot) != 0 ||
            (prot & PS5_KERNEL_PROT_CPU_READ) == 0u || reinterpret_cast<uintptr_t>(seg_end) <= ptr) {
            break;
        }
        const size_t seg_rem = static_cast<size_t>(reinterpret_cast<uintptr_t>(seg_end) - ptr);
        const size_t n = (len - done < seg_rem) ? (len - done) : seg_rem;
        std::memcpy(out + done, fastmem_base_ + va, n);
        done += n;
#else
        break;
#endif
    }
    return done;
}

size_t GuestMemory::DebugPoke(uint64_t guest_va, const uint8_t* src, size_t len) {
    size_t done = 0;
    while (done < len) {
        const uint64_t va = guest_va + done;
        LazyRangeSnap lr{};
        if (!FindLazyRangeForVa(va, 1u, &lr)) break;
        const size_t u = lr.first_unit + static_cast<size_t>((va - lr.va) >> kUnitShift);
        const size_t in_unit = static_cast<size_t>(va & (kUnitSize - 1));
        const size_t n = (len - done < kUnitSize - in_unit) ? (len - done) : (kUnitSize - in_unit);
        if (!WithDebugUnit(u, [&](uint8_t* p) {
            std::memcpy(p + in_unit, src + done, n);
            if (clean_ro_ != nullptr) clean_ro_[u].tag_off = 0ull;
            SetUnitCleanRo(u, false);
            SetUnitIncompressible(u, false);
        })) break;
        done += n;
    }
    return done;
}

size_t GuestMemory::DebugScanF32(float lo, float hi, float ratio1, float ratio2, uint64_t* out_vas, size_t max_hits) const {
    std::vector<LazyRangeSnap> ranges(kMaxLazyRanges);
    const size_t range_cnt = SnapshotLazyRanges(ranges.data());
    size_t hits = 0;
    for (size_t ri = 0; ri < range_cnt && hits < max_hits; ++ri) {
        const uint64_t lva = ranges[ri].va;
        const uint64_t lsz = ranges[ri].size;
        const size_t first = ranges[ri].first_unit;
        for (uint64_t off = 0; off < lsz && hits < max_hits; off += kUnitSize) {
            const size_t u = first + static_cast<size_t>(off >> kUnitShift);
            if (u >= kTotalUnits) break;
            WithDebugUnit(u, [&](const uint8_t* p) {
                for (size_t i = 0; i < kUnitSize && hits < max_hits; i += 4) {
                    float f;
                    std::memcpy(&f, p + i, 4);
                    if (!(f >= lo && f <= hi)) continue;
                    if (ratio1 > 0.0f && i + 12 <= kUnitSize) { // optional: the next two floats are f * ratio1, f * ratio2 (0.5%)
                        float g[2];
                        std::memcpy(g, p + i + 4, 8);
                        if (!(std::fabs(g[0] - f * ratio1) <= f * 0.005f && std::fabs(g[1] - f * ratio2) <= f * 0.005f)) continue;
                    }
                    out_vas[hits++] = lva + off + i;
                }
            });
        }
    }
    return hits;
}

UnitState GuestMemory::GetUnitState(size_t unit_index) const {
    if (unit_index >= kTotalUnits) {
        return UnitState::Unbacked;
    }
    return static_cast<UnitState>(unit_table_[unit_index].load(std::memory_order_acquire) & kStateMask);
}

int64_t GuestMemory::GetUnitPhysical(size_t unit_index) const {
    if (unit_index >= kTotalUnits) {
        return -1;
    }
    const uint64_t w = unit_table_[unit_index].load(std::memory_order_acquire);
    const auto st = static_cast<UnitState>(w & kStateMask);
    if (st != UnitState::Warm && st != UnitState::Parked) {
        return -1;
    }
    return static_cast<int64_t>(w >> kPhysShift) << kUnitShift;
}

FaultStats GuestMemory::GetFaultStats() const {
    FaultStats s{};
    s.backing_faults = backing_faults_.load(std::memory_order_relaxed);
    s.rewarm_faults = rewarm_faults_.load(std::memory_order_relaxed);
    s.unpack_faults = unpack_faults_.load(std::memory_order_relaxed);
    s.packed_units = packed_units_.load(std::memory_order_relaxed);
    s.packed_zero_units = packed_zero_units_.load(std::memory_order_relaxed);
    s.packed_swap_units = packed_swap_units_.load(std::memory_order_relaxed);
    s.packed_clean_ro_units = packed_clean_ro_units_.load(std::memory_order_relaxed);
    s.packed_bytes = packed_bytes_.load(std::memory_order_relaxed);
    s.compacted_blocks = compacted_blocks_.load(std::memory_order_relaxed);
    s.dm_free_subunits = dm_free_subunits_.load(std::memory_order_relaxed);
    s.stock_hits = stock_hits_.load(std::memory_order_relaxed);
    s.stock_misses = stock_misses_.load(std::memory_order_relaxed);
    s.total_fault_ns = total_fault_ns_.load(std::memory_order_relaxed);
    s.max_fault_ns = max_fault_ns_.load(std::memory_order_relaxed);
    s.signal_ns = residency_.fault_ns.load(std::memory_order_relaxed);
    s.pin_ns = residency_.pin_ns.load(std::memory_order_relaxed);
    s.lazy_ns = residency_.lazy_ns.load(std::memory_order_relaxed);
    s.swap_ns = residency_.read_ns.load(std::memory_order_relaxed);
    s.lazy_swap_ns = residency_.lazy_read_ns.load(std::memory_order_relaxed);
    s.writes_ns = residency_.write_ns.load(std::memory_order_relaxed);
    s.lock_ns = residency_.lock_ns.load(std::memory_order_relaxed) +
                residency_.lazy_lock_ns.load(std::memory_order_relaxed);
    s.map_ns = residency_.map_ns.load(std::memory_order_relaxed);
    s.alloc_ns = residency_.alloc_ns.load(std::memory_order_relaxed);
    s.decomp_ns = residency_.unpack_ns.load(std::memory_order_relaxed) +
                  residency_.lazy_unpack_ns.load(std::memory_order_relaxed);
    s.swap_reads = residency_.reads.load(std::memory_order_relaxed);
    s.swap_writes = residency_.writes.load(std::memory_order_relaxed);
    s.lazy_reads = residency_.lazy_reads.load(std::memory_order_relaxed);
    s.prefetch_warmed = residency_.prefetch_warmed.load(std::memory_order_relaxed);
    s.prefetch_useful = residency_.prefetch_useful.load(std::memory_order_relaxed);
    s.prefetch_wasted = residency_.prefetch_wasted.load(std::memory_order_relaxed);
    s.prefetch_enqueued = residency_.prefetch_enqueued.load(std::memory_order_relaxed);
    s.prefetch_coalesced = residency_.prefetch_coalesced.load(std::memory_order_relaxed);
    s.prefetch_cancelled = residency_.prefetch_cancelled.load(std::memory_order_relaxed);
    s.prefetch_preempted = residency_.prefetch_preempted.load(std::memory_order_relaxed);
    s.prefetch_throttled = residency_.prefetch_throttled.load(std::memory_order_relaxed);
    s.ksm_hits = residency_.ksm_hits.load(std::memory_order_relaxed);
    s.ksm_saved_bytes = residency_.ksm_saved_bytes.load(std::memory_order_relaxed);
    s.ksm_collisions = residency_.ksm_collisions.load(std::memory_order_relaxed);
    s.burst_packed_units = residency_.burst_packed_units.load(std::memory_order_relaxed);
    return s;
}

ResidencyStats GuestMemory::GetResidency() const {
    ResidencyStats s{};
    s.packed_units = packed_units_.load(std::memory_order_relaxed);
    s.packed_zero_units = packed_zero_units_.load(std::memory_order_relaxed);
    s.packed_swap_units = packed_swap_units_.load(std::memory_order_relaxed);
    s.packed_clean_ro_units = packed_clean_ro_units_.load(std::memory_order_relaxed);
    s.packed_bytes = packed_bytes_.load(std::memory_order_relaxed);
    s.packed_dm_bytes = packed_dm_bytes_.load(std::memory_order_relaxed);
    s.ksm_hits = residency_.ksm_hits.load(std::memory_order_relaxed);
    s.ksm_saved_bytes = residency_.ksm_saved_bytes.load(std::memory_order_relaxed);
    s.ksm_collisions = residency_.ksm_collisions.load(std::memory_order_relaxed);
    s.burst_packed_units = residency_.burst_packed_units.load(std::memory_order_relaxed);
    s.clean_ro_discards = residency_.clean_ro_discards.load(std::memory_order_relaxed);
    s.clean_ro_reads = residency_.clean_ro_reads.load(std::memory_order_relaxed);
    s.errors = residency_.errors.load(std::memory_order_relaxed);
    for (size_t i = 0u; i < 7u; ++i) {
        s.codec_tier_counts[i] = residency_.codec_tier_counts[i].load(std::memory_order_relaxed);
    }
    return s;
}

uint32_t GuestMemory::GetPackedSlotMetaRefCountForTest(size_t slot_idx) const {
    if (slot_meta_ == nullptr || slot_idx >= kMaxPackedSlots) return 0u;
    return static_cast<uint32_t>(slot_meta_[slot_idx].load(std::memory_order_acquire) & kSlotMetaRefMask);
}

uint32_t GuestMemory::GetPackedSlotMetaGenForTest(size_t slot_idx) const {
    if (slot_meta_ == nullptr || slot_idx >= kMaxPackedSlots) return 0u;
    return static_cast<uint32_t>(slot_meta_[slot_idx].load(std::memory_order_acquire) >> kSlotMetaGenShift);
}

bool GuestMemory::IsPackedSlotFrozenForTest(size_t slot_idx) const {
    if (slot_meta_ == nullptr || slot_idx >= kMaxPackedSlots) return false;
    return (slot_meta_[slot_idx].load(std::memory_order_acquire) & kSlotMetaFrozenBit) != 0ull;
}

bool GuestMemory::IsSlabKsmSharedForTest(size_t slab_idx) const {
    if (slab_idx >= kMaxFlexPackSlabs) return false;
    return slab_ksm_shared_[slab_idx].load(std::memory_order_acquire);
}

void GuestMemory::ResetFaultStats() {
    backing_faults_.store(0, std::memory_order_relaxed);
    rewarm_faults_.store(0, std::memory_order_relaxed);
    stock_hits_.store(0, std::memory_order_relaxed);
    stock_misses_.store(0, std::memory_order_relaxed);
    total_fault_ns_.store(0, std::memory_order_relaxed);
    max_fault_ns_.store(0, std::memory_order_relaxed);
}

size_t GuestMemory::SnapshotLazyRanges(LazyRangeSnap* out) const {
    size_t n = 0;
    const size_t hi = std::min(lazy_range_hi_.load(std::memory_order_acquire), kMaxLazyRanges);
    for (size_t i = 0; i < hi; ++i) {
        const uint64_t sz = lazy_ranges_[i].size.load(std::memory_order_acquire);
        if (sz == 0ull) continue;
        const uint64_t va = lazy_ranges_[i].va.load(std::memory_order_relaxed);
        const size_t first = lazy_ranges_[i].first_unit.load(std::memory_order_relaxed);
        const size_t count = static_cast<size_t>(sz >> kUnitShift);
        if (count == 0u || first + count > kTotalUnits) continue;
        out[n++] = {va, sz, first, count, i};
    }
    return n;
}

bool GuestMemory::FindLazyRangeForVa(uint64_t gva, size_t len, LazyRangeSnap* out) const {
    const size_t hi = std::min(lazy_range_hi_.load(std::memory_order_acquire), kMaxLazyRanges);
    for (size_t i = 0; i < hi; ++i) {
        const uint64_t sz = lazy_ranges_[i].size.load(std::memory_order_acquire);
        if (sz == 0ull) continue;
        const uint64_t va = lazy_ranges_[i].va.load(std::memory_order_relaxed);
        if (gva >= va && len <= sz && gva - va <= sz - len) {
            const size_t first = lazy_ranges_[i].first_unit.load(std::memory_order_relaxed);
            const size_t count = static_cast<size_t>(sz >> kUnitShift);
            if (count > 0u && first + count <= kTotalUnits) {
                if (out) *out = {va, sz, first, count, i};
                return true;
            }
        }
    }
    return false;
}

bool GuestMemory::FindLazyRangeForUnit(size_t u, LazyRangeSnap* out) const {
    const size_t hi = std::min(lazy_range_hi_.load(std::memory_order_acquire), kMaxLazyRanges);
    for (size_t i = 0; i < hi; ++i) {
        const uint64_t sz = lazy_ranges_[i].size.load(std::memory_order_acquire);
        if (sz == 0ull) continue;
        const size_t first = lazy_ranges_[i].first_unit.load(std::memory_order_relaxed);
        const size_t count = static_cast<size_t>(sz >> kUnitShift);
        if (u >= first && u < first + count && first + count <= kTotalUnits) {
            const uint64_t va = lazy_ranges_[i].va.load(std::memory_order_relaxed);
            if (out) *out = {va, sz, first, count, i};
            return true;
        }
    }
    return false;
}

void GuestMemory::SetLazyFastmemRange(uint64_t guest_va, uint64_t size, size_t first_backing_unit) {
    if ((guest_va & (kUnitSize - 1)) || size > kFastmemSize || guest_va > kFastmemSize - size ||
        first_backing_unit > kTotalUnits || size > (kTotalUnits - first_backing_unit) * kUnitSize) return;
    lazy_ranges_[0].first_unit.store(first_backing_unit, std::memory_order_relaxed);
    lazy_ranges_[0].va.store(guest_va, std::memory_order_relaxed);
    lazy_ranges_[0].size.store(size, std::memory_order_release);
    lazy_ranges_gen_.fetch_add(1u, std::memory_order_release);
}

bool GuestMemory::AddLazyFastmemRange(uint64_t guest_va, uint64_t size, size_t first_backing_unit) {
    if (size == 0ull || (guest_va & (kUnitSize - 1)) != 0ull || (size & (kUnitSize - 1)) != 0ull ||
        size > kFastmemSize || guest_va > kFastmemSize - size ||
        first_backing_unit > kTotalUnits || size > (kTotalUnits - first_backing_unit) * kUnitSize) {
        return false;
    }
    const size_t hi = std::min(lazy_range_hi_.load(std::memory_order_acquire), kMaxLazyRanges);
    // Forward-coalesce contiguous VA + backing-unit appends in place (lock-free reader safe:
    // va & first_unit stay fixed while size grows with release ordering).
    for (size_t i = 1; i < hi; ++i) {
        const uint64_t lsz = lazy_ranges_[i].size.load(std::memory_order_acquire);
        if (lsz == 0ull) continue;
        const uint64_t lva = lazy_ranges_[i].va.load(std::memory_order_relaxed);
        const size_t lfirst = lazy_ranges_[i].first_unit.load(std::memory_order_relaxed);
        const size_t lcnt = static_cast<size_t>(lsz >> kUnitShift);
        const size_t add_cnt = static_cast<size_t>(size >> kUnitShift);
        if (lva + lsz == guest_va && lfirst + lcnt == first_backing_unit &&
            size <= kFastmemSize - (lva + lsz) && lfirst + lcnt + add_cnt <= kTotalUnits) {
            lazy_ranges_[i].size.store(lsz + size, std::memory_order_release);
            lazy_ranges_gen_.fetch_add(1u, std::memory_order_release);
            return true;
        }
    }
    for (size_t i = 1; i < kMaxLazyRanges; ++i) {
        if (lazy_ranges_[i].size.load(std::memory_order_acquire) == 0ull) {
            lazy_ranges_[i].first_unit.store(first_backing_unit, std::memory_order_relaxed);
            lazy_ranges_[i].va.store(guest_va, std::memory_order_relaxed);
            lazy_ranges_[i].size.store(size, std::memory_order_release);
            if (i + 1u > hi) {
                lazy_range_hi_.store(i + 1u, std::memory_order_release);
            }
            lazy_ranges_gen_.fetch_add(1u, std::memory_order_release);
            return true;
        }
    }
    return false;
}

void GuestMemory::ReleaseLazyUnits(size_t first_unit, size_t count) {
    if (!initialized_ || unit_table_ == nullptr || count == 0u || first_unit >= kTotalUnits) return;
    const size_t end_u = std::min(first_unit + count, kTotalUnits);
    for (size_t u = first_unit; u < end_u; ++u) {
        const uint64_t peek = unit_table_[u].load(std::memory_order_acquire);
        if (static_cast<UnitState>(peek & kStateMask) == UnitState::Unbacked &&
            (peek & (kBusyBit | kSnapshotBit)) == 0ull) {
            if (park_sec_ != nullptr) park_sec_[u] = 0u;
            SetUnitIncompressible(u, false);
            SetUnitTexCold(u, false);
            if (clean_ro_ != nullptr) clean_ro_[u].tag_off = 0ull;
            SetUnitCleanRo(u, false);
            continue;
        }
        const uint64_t w = LockUnit(u);
        const auto st = static_cast<UnitState>(w & kStateMask);
        if (clean_ro_ != nullptr) clean_ro_[u].tag_off = 0ull;
        SetUnitCleanRo(u, false);
        if (st == UnitState::Warm) {
            const int64_t phys = static_cast<int64_t>(w >> kPhysShift) << kUnitShift;
            if (backing_base_ != nullptr && (w & kMissingBackingBit) == 0ull) {
                void* bva = backing_base_ + u * kUnitSize;
                (void)sceKernelReserveVirtualRange(&bva, kUnitSize, PS5_KERNEL_MAP_FIXED, kUnitSize);
            }
            if (park_sec_ != nullptr) park_sec_[u] = 0u;
            SetUnitIncompressible(u, false);
            SetUnitTexCold(u, false);
            UnlockUnit(u, static_cast<uint64_t>(UnitState::Unbacked));
            FreePhys64K(phys);
        } else if (st == UnitState::Parked) {
            const int64_t phys = static_cast<int64_t>(w >> kPhysShift) << kUnitShift;
            if (park_sec_ != nullptr) park_sec_[u] = 0u;
            SetUnitIncompressible(u, false);
            SetUnitTexCold(u, false);
            UnlockUnit(u, static_cast<uint64_t>(UnitState::Unbacked));
            FreePhys64K(phys);
        } else if (st == UnitState::Packed) {
            const uint32_t slot = static_cast<uint32_t>(w >> kPhysShift);
            if (slot < kMaxPackedSlots) {
                packed_units_.fetch_sub(1, std::memory_order_relaxed);
                ReleasePackedSlotRef(slot);
            }
            if (park_sec_ != nullptr) park_sec_[u] = 0u;
            SetUnitIncompressible(u, false);
            SetUnitTexCold(u, false);
            UnlockUnit(u, static_cast<uint64_t>(UnitState::Unbacked));
        } else {
            if (park_sec_ != nullptr) park_sec_[u] = 0u;
            SetUnitIncompressible(u, false);
            SetUnitTexCold(u, false);
            UnlockUnit(u, static_cast<uint64_t>(UnitState::Unbacked));
        }
    }
}

bool GuestMemory::RemoveLazyFastmemSubrange(uint64_t guest_va, uint64_t size,
                                            size_t* out_released_first, size_t* out_released_count) {
    if (out_released_first) *out_released_first = 0;
    if (out_released_count) *out_released_count = 0;
    if (size == 0ull || (guest_va & (kUnitSize - 1)) != 0ull || (size & (kUnitSize - 1)) != 0ull) {
        return false;
    }
    const uint64_t unmap_end = guest_va + size;
    if (unmap_end < guest_va) return false;
    for (size_t i = 1; i < kMaxLazyRanges; ++i) {
        const uint64_t lsz = lazy_ranges_[i].size.load(std::memory_order_acquire);
        if (lsz == 0ull) continue;
        const uint64_t lva = lazy_ranges_[i].va.load(std::memory_order_relaxed);
        const uint64_t lend = lva + lsz;
        if (guest_va < lva || unmap_end > lend) continue;
        const size_t lfirst = lazy_ranges_[i].first_unit.load(std::memory_order_relaxed);
        const size_t rel_first = lfirst + static_cast<size_t>((guest_va - lva) >> kUnitShift);
        const size_t rel_count = static_cast<size_t>(size >> kUnitShift);
        if (guest_va == lva && unmap_end == lend) {
            lazy_ranges_[i].size.store(0ull, std::memory_order_release);
        } else if (unmap_end == lend) {
            lazy_ranges_[i].size.store(guest_va - lva, std::memory_order_release);
        } else if (guest_va == lva) {
            lazy_ranges_[i].size.store(0ull, std::memory_order_release);
            lazy_ranges_[i].va.store(unmap_end, std::memory_order_relaxed);
            lazy_ranges_[i].first_unit.store(rel_first + rel_count, std::memory_order_relaxed);
            lazy_ranges_[i].size.store(lend - unmap_end, std::memory_order_release);
        } else {
            // Interior split: shrink left in place and add right half to a free slot.
            const uint64_t right_va = unmap_end;
            const uint64_t right_sz = lend - unmap_end;
            const size_t right_first = rel_first + rel_count;
            if (!AddLazyFastmemRange(right_va, right_sz, right_first)) {
                return false;
            }
            lazy_ranges_[i].size.store(guest_va - lva, std::memory_order_release);
        }
        lazy_ranges_gen_.fetch_add(1u, std::memory_order_release);
        CancelPendingPrefetch();
        (void)ReserveFastmemRange(guest_va, static_cast<size_t>(size));
        ReleaseLazyUnits(rel_first, rel_count);
        if (out_released_first) *out_released_first = rel_first;
        if (out_released_count) *out_released_count = rel_count;
        return true;
    }
    return false;
}


} // namespace mariachii::memory
