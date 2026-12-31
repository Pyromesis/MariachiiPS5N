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
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace mariachii::memory {

uint32_t GuestMemory::AllocPackedSlot() {
    if (packed_slots_ == nullptr) return UINT32_MAX;
    for (uint32_t tries = 0u; tries < 512u; ++tries) {
        const uint32_t cand = packed_cursor_.fetch_add(1u, std::memory_order_relaxed) & (kMaxPackedSlots - 1u);
        uint8_t expected = 0u;
        if (packed_slots_[cand].state.load(std::memory_order_relaxed) == 0u &&
            packed_slots_[cand].state.compare_exchange_strong(
                expected, 3u, std::memory_order_acquire, std::memory_order_relaxed)) {
            return cand;
        }
    }
    return UINT32_MAX;
}

void GuestMemory::AbortPackedSlotClaim(uint32_t slot_idx) {
    if (packed_slots_ == nullptr || slot_idx >= kMaxPackedSlots) return;
    auto& ps = packed_slots_[slot_idx];
    ps.data = nullptr;
    ps.slab_idx = kFlexSlabMalloc;
    ps.size = 0u;
    ps.idle_reserve = false;
    ps.state.store(0u, std::memory_order_release);
}

uint32_t GuestMemory::InitSlotMetaRef1(uint32_t slot_idx) {
    if (slot_meta_ == nullptr || slot_idx >= kMaxPackedSlots) return 0u;
    const uint64_t prev = slot_meta_[slot_idx].load(std::memory_order_relaxed);
    const uint32_t cur_gen = static_cast<uint32_t>(prev >> kSlotMetaGenShift);
    slot_meta_[slot_idx].store((uint64_t{cur_gen} << kSlotMetaGenShift) | 1ull, std::memory_order_release);
    return cur_gen;
}

void GuestMemory::ReleasePackedSlotRef(size_t slot_idx) {
    if (packed_slots_ == nullptr || slot_idx >= kMaxPackedSlots) return;
    PackedSlot& ps = packed_slots_[slot_idx];
    bool retire_now = false;
    if (slot_meta_ != nullptr) {
        const uint64_t meta = slot_meta_[slot_idx].load(std::memory_order_acquire);
        if ((meta & kSlotMetaRefMask) == 0u) {
            retire_now = true;
        } else {
            const uint64_t prev = slot_meta_[slot_idx].fetch_sub(1ull, std::memory_order_acq_rel);
            if ((prev & kSlotMetaRefMask) == 1u) {
                retire_now = true;
            }
        }
    } else {
        retire_now = true;
    }
    if (retire_now && ps.state.load(std::memory_order_acquire) == 1u) {
        const uint32_t csz = ps.size;
        if (csz == 0u) {
            packed_zero_units_.fetch_sub(1, std::memory_order_relaxed);
        } else if (csz == kCleanRoMarker) {
            packed_clean_ro_units_.fetch_sub(1, std::memory_order_relaxed);
        } else if (IsAnySwapSize(csz)) {
            packed_swap_units_.fetch_sub(1, std::memory_order_relaxed);
            if (csz == kSwapSizeMarker) {
                const uint64_t prev_lu = live_uncomp_swap_units_.load(std::memory_order_relaxed);
                if (prev_lu > 0u) live_uncomp_swap_units_.fetch_sub(1, std::memory_order_relaxed);
            }
        } else {
            packed_bytes_.fetch_sub(csz, std::memory_order_relaxed);
        }
        RetirePackedSlot(ps);
    }
}

bool GuestMemory::TryAttachKsmSlot(const PageCodec::Digest128& h, const uint8_t* snapshot,
                                     PageCodec::DecoderContext& dctx, uint8_t* gather_tmp, uint8_t* verify_buf,
                                     uint32_t& out_slot, uint32_t& out_payload_size) {
    if (ksm_table_ == nullptr || slot_meta_ == nullptr || packed_slots_ == nullptr ||
        !snapshot || !gather_tmp || !verify_buf) {
        return false;
    }
    KsmBucket& bucket = ksm_table_[static_cast<size_t>(h.lo & (kKsmBuckets - 1u))];
    uint32_t spins = 0u;
    while (bucket.lock.exchange(1u, std::memory_order_acquire) != 0u) {
        if (++spins < 256u) {
            _mm_pause();
        } else {
            const struct timespec ts{0, 10000};
            nanosleep(&ts, nullptr);
            spins = 0u;
        }
    }

    uint32_t cand_slot = UINT32_MAX;
    uint32_t cand_sz = 0u;
    bool cand_idle = false;
    for (size_t w = 0u; w < 4u; ++w) {
        KsmBucketEntry& way = bucket.ways[w];
        if (way.slot_idx >= kMaxPackedSlots) continue;
        if (way.hash_lo != h.lo || way.hash_hi != h.hi) continue;
        const auto& ps = packed_slots_[way.slot_idx];
        if (ps.state.load(std::memory_order_acquire) != 1u) {
            way = {};
            continue;
        }
        uint64_t meta = slot_meta_[way.slot_idx].load(std::memory_order_acquire);
        bool attached = false;
        uint32_t obs_gen = 0u;
        uint64_t obs_ref = 0ull;
        for (;;) {
            obs_gen = static_cast<uint32_t>(meta >> kSlotMetaGenShift);
            obs_ref = meta & kSlotMetaRefMask;
            if (obs_gen != way.slot_gen || (meta & kSlotMetaFrozenBit) != 0ull ||
                obs_ref == 0ull || obs_ref >= kSlotMetaRefMask) {
                break;
            }
            if (slot_meta_[way.slot_idx].compare_exchange_weak(
                    meta, meta + 1ull, std::memory_order_acq_rel, std::memory_order_acquire)) {
                attached = true;
                break;
            }
        }
        if (!attached) {
            if (obs_gen != way.slot_gen || obs_ref == 0ull) {
                way = {};
            }
            continue;
        }
        const uint32_t live_sz = ps.size;
        const uint16_t live_slab = ps.slab_idx;
        const bool live_idle = ps.idle_reserve;
        if (ps.state.load(std::memory_order_acquire) != 1u ||
            live_sz == 0u || live_sz > PackedSlab::kMaxPayload || live_idle) {
            const uint32_t bad_slot = way.slot_idx;
            way = {};
            bucket.lock.store(0u, std::memory_order_release);
            ReleasePackedSlotRef(bad_slot);
            return false;
        }
        if (live_slab < kMaxFlexPackSlabs) {
            slab_ksm_shared_[live_slab].store(true, std::memory_order_release);
        }
        cand_slot = way.slot_idx;
        cand_sz = live_sz;
        cand_idle = ps.idle_reserve;
        break;
    }
    bucket.lock.store(0u, std::memory_order_release);

    if (cand_slot >= kMaxPackedSlots) {
        return false;
    }

    const uint8_t* src_c = PackedSource(packed_slots_[cand_slot], gather_tmp, kUnitSize);
    bool decoded = false;
    if (src_c != nullptr) {
        if (cand_idle) {
            decoded = false;
        } else if (PageCodec::HasValidMagic(src_c, cand_sz)) {
            decoded = PageCodec::DecodePage(src_c, cand_sz, verify_buf, kUnitSize, &dctx);
        } else {
            decoded = (dctx.ZstdDecompress(verify_buf, kUnitSize, src_c, cand_sz) == kUnitSize);
        }
    }
    if (decoded && std::memcmp(verify_buf, snapshot, kUnitSize) == 0) {
        out_slot = cand_slot;
        out_payload_size = cand_sz;
        return true;
    }
    residency_.ksm_collisions.fetch_add(1u, std::memory_order_relaxed);
    ReleasePackedSlotRef(cand_slot);
    return false;
}

void GuestMemory::InsertKsmSlot(const PageCodec::Digest128& h, uint32_t slot_idx, uint32_t slot_gen,
                                uint32_t payload_size) {
    if (ksm_table_ == nullptr || slot_meta_ == nullptr || packed_slots_ == nullptr ||
        slot_idx >= kMaxPackedSlots || payload_size == 0u || payload_size > PackedSlab::kMaxPayload) {
        return;
    }
    KsmBucket& bucket = ksm_table_[static_cast<size_t>(h.lo & (kKsmBuckets - 1u))];
    uint32_t spins = 0u;
    while (bucket.lock.exchange(1u, std::memory_order_acquire) != 0u) {
        if (++spins < 256u) {
            _mm_pause();
        } else {
            const struct timespec ts{0, 10000};
            nanosleep(&ts, nullptr);
            spins = 0u;
        }
    }
    if (packed_slots_[slot_idx].state.load(std::memory_order_acquire) == 1u) {
        size_t target = 4u;
        for (size_t w = 0u; w < 4u; ++w) {
            const auto& cur = bucket.ways[w];
            if (cur.slot_idx >= kMaxPackedSlots ||
                packed_slots_[cur.slot_idx].state.load(std::memory_order_relaxed) != 1u ||
                static_cast<uint32_t>(slot_meta_[cur.slot_idx].load(std::memory_order_relaxed) >> kSlotMetaGenShift) != cur.slot_gen) {
                target = w;
                break;
            }
            if (cur.hash_lo == h.lo && cur.hash_hi == h.hi) {
                target = w;
                break;
            }
        }
        if (target >= 4u) {
            target = (bucket.victim_rr++) & 3u;
        }
        bucket.ways[target] = {h.lo, h.hi, slot_idx, slot_gen, payload_size, 0u};
    }
    bucket.lock.store(0u, std::memory_order_release);
}

uint8_t* GuestMemory::FlexPackAlloc(size_t unit, const uint8_t* src, uint32_t bytes, uint16_t* out_slab_idx,
                                    size_t* flex_avail_inout, SlabGrowth growth) {
    if (mutexes_ready_) pthread_mutex_lock(&flex_alloc_mtx_);
    uint8_t* res = FlexPackAllocLocked(unit, src, bytes, out_slab_idx, flex_avail_inout, growth);
    if (mutexes_ready_) pthread_mutex_unlock(&flex_alloc_mtx_);
    return res;
}

uint8_t* GuestMemory::FlexPackAllocLocked(size_t unit, const uint8_t* src, uint32_t bytes, uint16_t* out_slab_idx,
                                          size_t* flex_avail_inout, SlabGrowth growth) {
    if (!src || !bytes || bytes > PackedSlab::kMaxPayload) return nullptr;
    const bool allow_dm_overflow = growth != SlabGrowth::FlexOnly;
    size_t free_slot = kMaxFlexPackSlabs;
    size_t best = kMaxFlexPackSlabs;
    // Fill existing Flex holes before Direct Memory. Within each pool use the
    // fullest slab that fits, allowing sparse DM slabs to drain and be released.
    for (size_t i = 0; i < kMaxFlexPackSlabs; ++i) {
        const auto& sl = flex_slabs_[i];
        if (!sl.pool.Base()) {
            if (free_slot == kMaxFlexPackSlabs) free_slot = i;
            continue;
        }
        if (sl.pool.FreeBytes() < bytes) continue;
        const bool is_dm_slab = sl.dm_phys >= 0 || sl.dm_sub_count;
        if (!allow_dm_overflow && is_dm_slab) continue;
        if (best != kMaxFlexPackSlabs) {
            const auto& cur = flex_slabs_[best];
            const bool cur_dm = cur.dm_phys >= 0 || cur.dm_sub_count;
            if (is_dm_slab != cur_dm ? is_dm_slab : sl.pool.FreeBytes() >= cur.pool.FreeBytes()) continue;
        }
        best = i;
    }
    if (best != kMaxFlexPackSlabs) {
        *out_slab_idx = static_cast<uint16_t>(best);
        return flex_slabs_[best].pool.Store(src, bytes, unit);
    }
    if (free_slot >= kMaxFlexPackSlabs) return nullptr;
    size_t avail = 0;
    (void)sceKernelAvailableFlexibleMemorySize(&avail);
    if (flex_avail_inout) *flex_avail_inout = avail;
    // Preserve 224 MiB of PS5 Flexible Memory for PS5_Mesa / async ACO shader compilation and
    // ps5_heap / romfs / libc++ allocations, and cap speculative Flex slabs to 64 MiB on >= 6 GiB
    // profiles (and FlexOnly growth) so load-time DM spikes never trigger std::bad_alloc.
    constexpr size_t kMinFlexHeadroom = 224ull * 1024 * 1024;
    constexpr size_t kLargeDmMaxFlexSlabs = 64ull * 1024 * 1024;
    uint64_t alloc_cached_total = 0ull;
    const bool flex_large_dm =
        platform::GetCachedDmStats(nullptr, nullptr, &alloc_cached_total) &&
        alloc_cached_total >= (6144ull << 20);
    const bool flex_slab_cap_ok =
        (allow_dm_overflow && !flex_large_dm) ||
        (flex_slab_bytes_.load(std::memory_order_relaxed) + kFlexPackSlabBytes <= kLargeDmMaxFlexSlabs);
    void* slab = nullptr;
    int64_t dm_phys = -1;
    int64_t dm_subs[kDmBlockUnits]{};
    uint8_t dm_sub_cnt = 0;
    if (flex_slab_cap_ok && avail >= kMinFlexHeadroom + kFlexPackSlabBytes) {
        void* fslab = mmap(nullptr, kFlexPackSlabBytes, PROT_READ | PROT_WRITE,
                           MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (fslab != MAP_FAILED && fslab != nullptr) {
            slab = fslab;
            if (flex_avail_inout) {
                *flex_avail_inout = (avail > kFlexPackSlabBytes) ? (avail - kFlexPackSlabBytes) : 0;
            }
        }
    }
    if (slab == nullptr && allow_dm_overflow) {
        if (growth == SlabGrowth::Reserve) {
            // The worker's sampled free count can lag both this pass and
            // concurrent GPU allocations. Recheck only at slab boundaries.
            uint64_t free_bytes = 0;
            if (!platform::MemoryAccount::QueryImageHeadroom(free_bytes) ||
                packed_dm_bytes_.load(std::memory_order_relaxed) >= ColdReserve::SlabBudget(free_bytes))
                return nullptr;
        }
        const int64_t dm_size = sceKernelGetDirectMemorySize();
        constexpr int64_t kGpuDmReserve = 5632ll * 1024 * 1024;
        auto try_alloc_2m_dm = [&](int64_t* out_p) -> bool {
            int64_t p = -1;
            int32_t rc = (dm_size > kGpuDmReserve)
                             ? sceKernelAllocateDirectMemory(kGpuDmReserve, dm_size, kFlexPackSlabBytes,
                                                             kFlexPackSlabBytes, PS5_KERNEL_DIRECT_TYPE_CPU, &p)
                             : -1;
            if (rc != 0) {
                rc = sceKernelAllocateDirectMemory(0, dm_size, kFlexPackSlabBytes, kFlexPackSlabBytes,
                                                   PS5_KERNEL_DIRECT_TYPE_CPU, &p);
            }
            if (rc == 0 && p >= 0) {
                *out_p = p;
                return true;
            }
            return false;
        };
        int64_t phys = -1;
        (void)try_alloc_2m_dm(&phys);
        if (phys >= 0) {
            void* va = nullptr;
            if (sceKernelMapDirectMemory(&va, kFlexPackSlabBytes,
                                         PS5_KERNEL_PROT_CPU_READ | PS5_KERNEL_PROT_CPU_WRITE,
                                         0, phys, kFlexPackSlabBytes) == 0 && va != nullptr) {
                slab = va;
                dm_phys = phys;
            } else {
                sceKernelReleaseDirectMemory(phys, kFlexPackSlabBytes);
            }
        }
        // Standalone kernel 64 KiB page fallback: allocates directly from sceKernelAllocateDirectMemory
        // WITHOUT touching dm_blocks_ / AllocPhys64KBatch (so DmBlocks are never pinned with kDmOwnerNone!).
        // Only allow 64k fallback for Regular (8:1 net DM gain), never for optional Reserve growth.
        if (slab == nullptr && growth == SlabGrowth::Regular) {
            size_t got_subs = 0;
            while (got_subs < kDmBlockUnits) {
                int64_t sp = -1;
                int32_t src64 = (dm_size > kGpuDmReserve)
                                    ? sceKernelAllocateDirectMemory(kGpuDmReserve, dm_size, kUnitSize, kUnitSize,
                                                                    PS5_KERNEL_DIRECT_TYPE_CPU, &sp)
                                    : -1;
                if (src64 != 0) {
                    src64 = sceKernelAllocateDirectMemory(0, dm_size, kUnitSize, kUnitSize,
                                                          PS5_KERNEL_DIRECT_TYPE_CPU, &sp);
                }
                if (src64 != 0 || sp < 0) break;
                dm_subs[got_subs++] = sp;
            }
            if (got_subs == kDmBlockUnits) {
                void* rva = nullptr;
                if (sceKernelReserveVirtualRange(&rva, kFlexPackSlabBytes, 0, kUnitSize) == 0 && rva != nullptr) {
                    auto* base_va = static_cast<uint8_t*>(rva);
                    bool map_ok = true;
                    for (size_t k = 0; k < kDmBlockUnits; ++k) {
                        void* pva = base_va + k * kUnitSize;
                        if (sceKernelMapDirectMemory(&pva, kUnitSize,
                                                     PS5_KERNEL_PROT_CPU_READ | PS5_KERNEL_PROT_CPU_WRITE,
                                                     PS5_KERNEL_MAP_FIXED, dm_subs[k], kUnitSize) != 0) {
                            map_ok = false;
                            break;
                        }
                    }
                    if (map_ok) {
                        slab = base_va;
                        dm_sub_cnt = static_cast<uint8_t>(kDmBlockUnits);
                    } else {
                        munmap(base_va, kFlexPackSlabBytes);
                        for (size_t k = 0; k < kDmBlockUnits; ++k) sceKernelReleaseDirectMemory(dm_subs[k], kUnitSize);
                    }
                } else {
                    for (size_t k = 0; k < kDmBlockUnits; ++k) sceKernelReleaseDirectMemory(dm_subs[k], kUnitSize);
                }
            } else {
                for (size_t k = 0; k < got_subs; ++k) sceKernelReleaseDirectMemory(dm_subs[k], kUnitSize);
            }
        }
    }
    if (slab == nullptr) return nullptr;
    auto& sl = flex_slabs_[free_slot];
    sl.pool.Init(static_cast<uint8_t*>(slab));
    sl.dm_phys = dm_phys;
    sl.dm_sub_count = dm_sub_cnt;
    const uint64_t now_t = platform::NowNs();
    sl.created_sec = static_cast<uint32_t>(
        (now_t > launch_ns_ ? (now_t - launch_ns_) : 0ull) / 1'000'000'000ull) + 1u;
    if (dm_phys >= 0 || dm_sub_cnt) {
        packed_dm_bytes_.fetch_add(kFlexPackSlabBytes, std::memory_order_relaxed);
        platform::MemoryAccount::AddPoolBytes(platform::MemPool::PackedDm, kFlexPackSlabBytes);
    } else {
        flex_slab_bytes_.fetch_add(kFlexPackSlabBytes, std::memory_order_relaxed);
    }
    for (uint8_t k = 0; k < dm_sub_cnt; ++k) sl.dm_sub_phys[k] = dm_subs[k];
    ++flex_slab_count_;
    *out_slab_idx = static_cast<uint16_t>(free_slot);
    return sl.pool.Store(src, bytes, unit);
}

const uint8_t* GuestMemory::PackedSource(const PackedSlot& slot, uint8_t* scratch, size_t cap) {
    if (slot.slab_idx == kFlexSlabMalloc) return slot.size <= cap ? slot.data : nullptr;
    if (slot.slab_idx >= kMaxFlexPackSlabs) return nullptr;
    const auto* p = flex_slabs_[slot.slab_idx].pool.Read(slot.data, slot.size, scratch, cap);
    if (p == scratch) residency_.gathered.fetch_add(1, std::memory_order_relaxed);
    return p;
}

// A fault can retire a slot but must never unmap storage in the signal
// handler. The packer is the sole consumer and never reuses an unretired slot.
void GuestMemory::RetirePackedSlot(PackedSlot& slot) {
    const size_t index = static_cast<size_t>(&slot - packed_slots_);
    slot.state.store(2u, std::memory_order_release);
    retired_packed_bits_[index >> 6].fetch_or(1ull << (index & 63), std::memory_order_release);
}

void GuestMemory::ReapPackedSlots() {
    for (size_t group = 0; group < kMaxPackedSlots / 64; ++group) {
        auto& bits = retired_packed_bits_[group];
        if (!bits.load(std::memory_order_relaxed)) continue;
        uint64_t retired = bits.exchange(0, std::memory_order_acquire);
        while (retired) {
            const size_t idx = group * 64 + __builtin_ctzll(retired);
            auto& ps = packed_slots_[idx];
            retired &= retired - 1;
            if (ps.state.load(std::memory_order_acquire) != 2u) continue;
            if (IsAnySwapSize(ps.size)) FreeSwapSlot(ps.slab_idx, ps.size);
            else if (ps.size != kCleanRoMarker && ps.data) FlexPackFree(ps.data, ps.slab_idx, ps.size);
            if (slot_meta_ != nullptr) {
                const uint64_t prev = slot_meta_[idx].load(std::memory_order_relaxed);
                const uint32_t next_gen = static_cast<uint32_t>((prev >> kSlotMetaGenShift) + 1u);
                slot_meta_[idx].store(uint64_t{next_gen} << kSlotMetaGenShift, std::memory_order_release);
            }
            ps.data = nullptr;
            ps.slab_idx = kFlexSlabMalloc;
            ps.size = 0;
            ps.idle_reserve = false;
            ps.state.store(0u, std::memory_order_release);
        }
    }
}

void GuestMemory::FlexPackFree(uint8_t* ptr, uint16_t slab_idx, uint32_t bytes) {
    if (!ptr) return;
    if (slab_idx == kFlexSlabMalloc) {
        std::free(ptr);
        return;
    }
    if (mutexes_ready_) pthread_mutex_lock(&flex_alloc_mtx_);
    FlexPackFreeLocked(ptr, slab_idx, bytes);
    if (mutexes_ready_) pthread_mutex_unlock(&flex_alloc_mtx_);
}

void GuestMemory::FlexPackFreeLocked(uint8_t* ptr, uint16_t slab_idx, uint32_t bytes) {
    if (!ptr) return;
    if (slab_idx == kFlexSlabMalloc) {
        std::free(ptr);
        return;
    }
    if (slab_idx >= kMaxFlexPackSlabs || !flex_slabs_[slab_idx].pool.Release(ptr, bytes)) {
        residency_.errors.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    auto& sl = flex_slabs_[slab_idx];
    if (!sl.pool.Empty()) return;
    slab_ksm_shared_[slab_idx].store(false, std::memory_order_release);
    const bool direct = sl.dm_phys >= 0 || sl.dm_sub_count;
    if (!direct && flex_slab_count_ == 1) return;
    munmap(sl.pool.Base(), kFlexPackSlabBytes);
    if (sl.dm_phys >= 0) {
        sceKernelReleaseDirectMemory(sl.dm_phys, kFlexPackSlabBytes);
    } else {
        for (uint8_t k = 0; k < sl.dm_sub_count; ++k)
            sceKernelReleaseDirectMemory(sl.dm_sub_phys[k], kUnitSize);
    }
    if (direct) {
        const uint64_t prev = packed_dm_bytes_.load(std::memory_order_relaxed);
        if (prev >= kFlexPackSlabBytes) {
            packed_dm_bytes_.fetch_sub(kFlexPackSlabBytes, std::memory_order_relaxed);
        } else {
            packed_dm_bytes_.store(0u, std::memory_order_relaxed);
        }
        platform::MemoryAccount::AddPoolBytes(platform::MemPool::PackedDm, -static_cast<int64_t>(kFlexPackSlabBytes));
    } else {
        flex_slab_bytes_.fetch_sub(kFlexPackSlabBytes, std::memory_order_relaxed);
    }
    sl = {};
    --flex_slab_count_;
}


bool GuestMemory::ReadSwap(uint16_t block, size_t offset, uint8_t* dst, size_t size, bool lazy) {
    swap_readers_.fetch_add(1u, std::memory_order_acq_rel);
    const bool ok = ReadSwapRun(block, offset, dst, size, lazy);
    if (swap_readers_.fetch_sub(1u, std::memory_order_acq_rel) == 1u) {
        NotifyDemandQuiet();
    }
    if (!ok) residency_.errors.fetch_add(1, std::memory_order_relaxed);
    return ok;
}

bool GuestMemory::ReadSwapCompressed(uint16_t block, uint32_t offset, uint8_t* dst, uint32_t comp_len, bool lazy) {
    if (comp_len == 0u || comp_len > PackedSlab::kMaxPayload || offset >= kUnitSize) return false;
    if (offset + comp_len <= kUnitSize) {
        return ReadSwap(block, offset, dst, comp_len, lazy);
    }
    if (static_cast<size_t>(block) + 1u >= kMaxSwapBlocks) return false;
    const uint32_t first = static_cast<uint32_t>(kUnitSize) - offset;
    const uint32_t second = comp_len - first;
    return ReadSwap(block, offset, dst, first, lazy) &&
           ReadSwap(static_cast<uint16_t>(block + 1u), 0u, dst + first, second, lazy);
}

bool GuestMemory::ReadSwapRun(uint16_t block, size_t offset, uint8_t* dst, size_t size, bool lazy) {
    const bool background = !dst;
    auto* cache = swap_cache_;
    uint64_t tags[SwapCache::kRun]{};
    size_t n = 1;
    size_t buf = SwapCache::kBuffers;
    uint8_t* scratch = nullptr;
    if (cache) {
        tags[0] = cache->tags[block].load(std::memory_order_acquire);
        if (!tags[0]) return false;
        const size_t idx = block % SwapCache::kLines;
        auto& line = cache->lines[idx];
        if (!line.busy.test_and_set(std::memory_order_acquire)) {
            const bool hit = line.tag == tags[0];
            if (hit && !background) {
                std::memcpy(dst, cache->data + idx * kUnitSize + offset, size);
                residency_.hits.fetch_add(1, std::memory_order_relaxed);
                if (line.speculative) {
                    line.speculative = false;
                    residency_.prefetch_hits.fetch_add(1, std::memory_order_relaxed);
                }
            }
            line.busy.clear(std::memory_order_release);
            if (hit) return true;
        }
        // Never wait for a busy cache line or bounce buffer in a fault handler
        // unless O_DIRECT requires a 64 KiB-aligned buffer (brief bounded spin).
        const uint32_t max_tries = (swap_o_direct_ && !background) ? 64u : 1u;
        for (uint32_t tr = 0u; tr < max_tries && !scratch; ++tr) {
            for (size_t i = 0; i < SwapCache::kBuffers; ++i) {
                if (!cache->buffers[i].test_and_set(std::memory_order_acquire)) {
                    buf = i;
                    scratch = cache->data + (SwapCache::kLines + i * SwapCache::kRun) * kUnitSize;
                    break;
                }
            }
            if (!scratch && tr + 1u < max_tries) _mm_pause();
        }
        // Only read ahead within a contiguous guest AND physical run (or same compressed batch run ID).
        // The owning unit lock keeps the requested block valid, while neighbors are validated by tag.
        const uint64_t owner = tags[0] & SwapCache::kOwnerMask;
        const bool is_comp_run = (owner & SwapCache::kCompOwnerBit) != 0ull && owner != SwapCache::kCompOwner;
        if (scratch && (is_comp_run || (owner & SwapCache::kCompOwnerBit) == 0ull)) {
            while (n < SwapCache::kRun && block + n < kMaxSwapBlocks) {
                tags[n] = cache->tags[block + n].load(std::memory_order_acquire);
                const uint64_t next_owner = tags[n] & SwapCache::kOwnerMask;
                if (is_comp_run ? (next_owner != owner) : (next_owner != owner + n)) break;
                ++n;
            }
        }
        if (!background && (is_comp_run || (owner & SwapCache::kCompOwnerBit) == 0ull) &&
            n == SwapCache::kRun && block + n < kMaxSwapBlocks) {
            const uint64_t pref_owner = cache->tags[block + n].load(std::memory_order_acquire) & SwapCache::kOwnerMask;
            if (is_comp_run ? (pref_owner == owner) : (pref_owner == owner + n)) {
                cache->pending.store(static_cast<uint32_t>(block + n + 1), std::memory_order_release);
                SignalPrefetch();
            }
        }
    }
    if (background && !scratch) return false;
    const uint64_t start = platform::NowNs();
    if (!background) {
        last_swap_read_ns_.store(start, std::memory_order_relaxed);
    }
    const off_t base = static_cast<off_t>(block) * kUnitSize + (scratch ? 0 : offset);
    uint8_t* target = scratch ? scratch : dst;
    const size_t bytes = scratch ? n * kUnitSize : size;
    size_t done = 0;
    while (swap_fd_ >= 0 && done < bytes) {
        const ssize_t got = pread(swap_fd_, target + done, bytes - done, base + done);
        if (got > 0) done += static_cast<size_t>(got);
        else if (got < 0 && errno == EINTR) continue;
        else break;
    }
    const uint64_t end = platform::NowNs();
    const uint64_t dt = end - start;
    if (dt >= 10'000'000ull) NoteStorageLatency(end, dt);
    if (background) {
        residency_.prefetch_ns.fetch_add(dt, std::memory_order_relaxed);
    } else {
        residency_.reads.fetch_add(1, std::memory_order_relaxed);
        residency_.read_ns.fetch_add(dt, std::memory_order_relaxed);
        if (lazy) {
            residency_.lazy_reads.fetch_add(1, std::memory_order_relaxed);
            residency_.lazy_read_ns.fetch_add(dt, std::memory_order_relaxed);
        }
        UpdateMax(residency_.max_read_ns, dt);
    }
    if (!scratch) return done == size;
    const size_t complete = done / kUnitSize;
    if (complete && !background) {
        std::memcpy(dst, scratch + offset, size);
        residency_.coalesced.fetch_add(complete - 1, std::memory_order_relaxed);
    }
    for (size_t i = 0; i < complete; ++i) {
        const size_t idx = (block + i) % SwapCache::kLines;
        auto& line = cache->lines[idx];
        if (line.busy.test_and_set(std::memory_order_acquire)) continue;
        if (cache->tags[block + i].load(std::memory_order_acquire) == tags[i] && line.tag != tags[i]) {
            std::memcpy(cache->data + idx * kUnitSize, scratch + i * kUnitSize, kUnitSize);
            line.tag = tags[i];
            line.speculative = background;
            if (background) residency_.prefetched.fetch_add(1, std::memory_order_relaxed);
        }
        line.busy.clear(std::memory_order_release);
    }
    cache->buffers[buf].clear(std::memory_order_release);
    return complete > 0;
}

void GuestMemory::NoteStorageLatency(uint64_t end_ns, uint64_t duration_ns) {
    if (duration_ns < 10'000'000ull) return;
    const uint64_t delay = duration_ns >= 100'000'000ull ? 1'000'000'000ull :
                           duration_ns >= 40'000'000ull ? 250'000'000ull : 40'000'000ull;
    UpdateMax(write_after_ns_, end_ns + delay);
    residency_.storage_backoffs.fetch_add(1, std::memory_order_relaxed);
}

bool GuestMemory::BackgroundWriteAllowed(uint64_t now_ns, uint64_t free_bytes,
                                         bool transition, bool gameplay) const {
    const bool ext_wait = external_dm_waiters_.load(std::memory_order_relaxed) != 0u;
    uint64_t cached_total = 0ull;
    const bool large_dm_profile =
        platform::GetCachedDmStats(nullptr, nullptr, &cached_total) && cached_total >= (6144ull << 20);
    // The SDK documents a finite fast-write burst shared across the whole title.
    // Count all attempts including cancelled snapshots; do not replenish per scene.
    if ((!ext_wait && now_ns < write_after_ns_.load(std::memory_order_relaxed)) ||
        (!ext_wait && swap_readers_.load(std::memory_order_acquire)) ||
        (!ext_wait && !(large_dm_profile && free_bytes < (1792ull << 20)) &&
         host_io_active_.load(std::memory_order_acquire) != 0u))
        return false;
    // Pause background swap writes briefly after a demand swap read so UFS vnode-lock
    // writeback never collides with active streaming read bursts (25 ms avoids starving Flex rotation).
    const uint64_t last_rd = last_swap_read_ns_.load(std::memory_order_relaxed);
    if (!ext_wait && last_rd != 0u && now_ns >= last_rd && now_ns - last_rd < 25'000'000ull)
        return false;
    if (residency_.writes.load(std::memory_order_relaxed) >= kSpeculativeWriteLimit) {
        const uint64_t denied = platform::MemoryAccount::LastImageDenialNs();
        return free_bytes < (112ull << 20) && denied && now_ns >= denied && now_ns - denied < 250'000'000ull;
    }
    // PS5 UFS fast-write burst stays <= 12 ms/batch up to ~32,000 x 64 KiB (2.0 GiB); crossing
    // 32,000 writes triggers 448 ms FreeBSD UFS bwillwrite() flushes and 208 ms demand read stalls.
    // Pause speculative writes at 30,500 while DM Free >= 1408 MiB, and allow gentle paced writes
    // up to 64,000 below 1408 MiB on Fat/Slim/Pro (>= 6 GiB DM) when swap reads are quiet (>= 25 ms).
    const uint64_t wcount = residency_.writes.load(std::memory_order_relaxed);
    const bool writes_quiet =
        !swap_readers_.load(std::memory_order_acquire) &&
        (last_rd == 0u || now_ns < last_rd || now_ns - last_rd >= 25'000'000ull);
    const bool storage_bypass_low =
        large_dm_profile && free_bytes < (1024ull << 20) && wcount < 64000u && writes_quiet;
    if (!ext_wait && !transition && !storage_bypass_low &&
        ColdReserve::StorageCapped(free_bytes, wcount)) {
        return false;
    }
    if (ext_wait) return true;
    // Storage writes use the lower pressure threshold even during memory-only reclamation.
    if (gameplay && !transition) {
        const uint64_t gameplay_low =
            swap_preallocated_.load(std::memory_order_acquire) ? (kGameplaySwapCapWater >> 20) : 224u;
        return free_bytes < (gameplay_low << 20);
    }
    const uint64_t low = swap_preallocated_.load(std::memory_order_acquire)
                             ? 6144u
                             : (transition ? 1536u : 224u);
    return free_bytes < (low << 20);
}


uint16_t GuestMemory::TryReuseSwap(size_t u, const uint8_t* src) {
    if (mutexes_ready_) pthread_mutex_lock(&swap_alloc_mtx_);
    const uint16_t res = TryReuseSwapLocked(u, src);
    if (mutexes_ready_) pthread_mutex_unlock(&swap_alloc_mtx_);
    return res;
}

uint16_t GuestMemory::TryReuseSwapLocked(size_t u, const uint8_t* src) {
    auto* cache = swap_cache_;
    if (!cache) return kFlexSlabMalloc;
    const uint16_t block = cache->by_owner[u % SwapCache::kLines];
    const size_t idx = block % SwapCache::kLines;
    auto& candidate = cache->retired[idx];
    const uint64_t bit = 1ull << (block & 63u);
    if (candidate.block != block || (candidate.tag & SwapCache::kOwnerMask) != u + 1 ||
        (swap_block_used_[block >> 6] & bit)) return kFlexSlabMalloc;
    auto& line = cache->lines[idx];
    if (line.busy.test_and_set(std::memory_order_acquire)) return kFlexSlabMalloc;
    bool exact = line.tag == candidate.tag;
    for (size_t i = 0; exact && i < kUnitSize; i += 16) {
        const auto a = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
        const auto b = _mm_loadu_si128(reinterpret_cast<const __m128i*>(cache->data + idx * kUnitSize + i));
        exact = _mm_movemask_epi8(_mm_cmpeq_epi8(a, b)) == 0xffff;
    }
    line.busy.clear(std::memory_order_release);
    if (!exact) {
        candidate.tag = 0;
        return kFlexSlabMalloc;
    }
    swap_block_used_[block >> 6] |= bit;
    swap_block_refcnt_[block] = 1u;
    cache->tags[block].store(candidate.tag, std::memory_order_release);
    candidate.tag = 0;
    residency_.reused_blocks.fetch_add(1, std::memory_order_relaxed);
    return block;
}

void GuestMemory::InitSwapFile() {
#ifdef MARIACHII_HOST_BUILD
    if (swap_fd_ < 0) {
        swap_fd_ = memfd_create("mariachii_cold_swap", 0);
    }
    if (swap_fd_ >= 0) {
        swap_prealloc_blocks_.store(kPreallocSwapBlocks, std::memory_order_release);
        swap_preallocated_.store(true, std::memory_order_release);
    }
#else
    const uint64_t t0 = platform::NowNs();
    if (swap_fd_ < 0) {
        // Keep cold_swap.bin persistent across launches (never O_TRUNC) so UFS extents stay
        // preallocated and buffered pread/pwrite keeps demand swap latency <= 4 ms via FreeBSD cache.
        swap_fd_ = open("/data/mariachii/cold_swap.bin", O_RDWR | O_CREAT, 0600);
        swap_o_direct_ = false;
        if (swap_fd_ < 0) return;
    }
    struct stat st {};
    size_t existing_blocks = 0u;
    if (fstat(swap_fd_, &st) == 0 && st.st_size > 0) {
        existing_blocks = std::min<size_t>(static_cast<size_t>(static_cast<uint64_t>(st.st_size) >> kUnitShift),
                                           kPreallocSwapBlocks);
    }
    swap_prealloc_blocks_.store(existing_blocks, std::memory_order_release);
    if (existing_blocks >= 4096u) { // >= 256 MiB already preallocated on disk
        swap_preallocated_.store(true, std::memory_order_release);
    }
    platform::Log("memory: cold_swap.bin opened (%.0f/%.0f MiB preallocated, o_direct=%d in %.2f ms)",
                  static_cast<double>(existing_blocks) / 16.0,
                  static_cast<double>(kPreallocSwapBlocks) / 16.0,
                  swap_o_direct_ ? 1 : 0,
                  static_cast<double>(platform::NowNs() - t0) / 1e6);
#endif
}

void GuestMemory::GrowSwapPreallocStep(uint8_t* zero_chunk, size_t chunk_bytes) {
#ifdef MARIACHII_HOST_BUILD
    (void)zero_chunk;
    (void)chunk_bytes;
#else
    if (swap_fd_ < 0 || !zero_chunk || chunk_bytes < kUnitSize) return;
    const size_t cur_blocks = swap_prealloc_blocks_.load(std::memory_order_relaxed);
    if (cur_blocks >= kPreallocSwapBlocks) return;
    if (host_io_active_.load(std::memory_order_acquire) != 0u ||
        swap_readers_.load(std::memory_order_acquire) != 0u) return;
    const uint64_t off = static_cast<uint64_t>(cur_blocks) * kUnitSize;
    const uint64_t rem = static_cast<uint64_t>(kPreallocSwapBlocks - cur_blocks) * kUnitSize;
    const size_t want = static_cast<size_t>(std::min<uint64_t>(chunk_bytes, rem));
    size_t done = 0;
    while (done < want) {
        const ssize_t wr = pwrite(swap_fd_, zero_chunk + done, want - done, static_cast<off_t>(off + done));
        if (wr > 0) done += static_cast<size_t>(wr);
        else if (wr < 0 && errno == EINTR) continue;
        else break;
    }
    const size_t added_blocks = done >> kUnitShift;
    if (added_blocks > 0u) {
        const size_t next_blocks = cur_blocks + added_blocks;
        swap_prealloc_blocks_.store(next_blocks, std::memory_order_release);
        if (next_blocks >= 4096u && !swap_preallocated_.load(std::memory_order_relaxed)) {
            swap_preallocated_.store(true, std::memory_order_release);
        }
        if (next_blocks >= kPreallocSwapBlocks) {
            platform::Log("memory: cold_swap.bin prealloc complete (%.0f MiB)",
                          static_cast<double>(next_blocks) / 16.0);
        }
    }
#endif
}

bool GuestMemory::WriteSwap(uint16_t block, size_t u, const uint8_t* src) {
    const uint64_t start = platform::NowNs();
    if (swap_cache_ || swap_fd_ < 0) {
        if (mutexes_ready_) pthread_mutex_lock(&swap_alloc_mtx_);
        if (swap_cache_) swap_cache_->retired[block % SwapCache::kLines].tag = 0;
        if (swap_fd_ < 0) {
#ifdef MARIACHII_HOST_BUILD
            swap_fd_ = memfd_create("mariachii_cold_swap", 0);
#else
            swap_fd_ = open("/data/mariachii/cold_swap.bin", O_RDWR | O_CREAT, 0600);
#endif
        }
        if (mutexes_ready_) pthread_mutex_unlock(&swap_alloc_mtx_);
    }
    const off_t off = static_cast<off_t>(block) * kUnitSize;
    size_t written = 0;
    while (swap_fd_ >= 0 && written < kUnitSize) {
        const ssize_t wr = pwrite(swap_fd_, src + written, kUnitSize - written, off + written);
        if (wr > 0) written += static_cast<size_t>(wr);
        else if (wr < 0 && errno == EINTR) continue;
        else break;
    }
    const uint64_t end = platform::NowNs();
    const uint64_t dt = end - start;
    if (dt >= 24'000'000ull) NoteStorageLatency(end, dt);
    residency_.writes.fetch_add(1, std::memory_order_relaxed);
    residency_.write_ns.fetch_add(dt, std::memory_order_relaxed);
    UpdateMax(residency_.max_write_ns, dt);
    if (written != kUnitSize) {
        residency_.errors.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    if (swap_cache_) {
        const uint64_t owner = (u == kSwapCompUnitSentinel) ? SwapCache::kCompOwner : (u + 1u);
        const uint64_t gen = swap_cache_->generation.fetch_add(1u, std::memory_order_relaxed) + 1u;
        const uint64_t tag = (gen << 20) | owner;
        swap_cache_->tags[block].store(tag, std::memory_order_release);
    }
    return true;
}

bool GuestMemory::WriteSwapRun(uint16_t start_block, const size_t* units, size_t count, const uint8_t* src) {
    if (count == 0u || !units || !src) return false;
    if (count == 1u) return WriteSwap(start_block, units[0], src);
    const uint64_t start = platform::NowNs();
    if (swap_cache_ || swap_fd_ < 0) {
        if (mutexes_ready_) pthread_mutex_lock(&swap_alloc_mtx_);
        if (swap_cache_) {
            for (size_t i = 0; i < count; ++i) {
                swap_cache_->retired[(start_block + i) % SwapCache::kLines].tag = 0;
            }
        }
        if (swap_fd_ < 0) {
#ifdef MARIACHII_HOST_BUILD
            swap_fd_ = memfd_create("mariachii_cold_swap", 0);
#else
            swap_fd_ = open("/data/mariachii/cold_swap.bin", O_RDWR | O_CREAT, 0600);
#endif
        }
        if (mutexes_ready_) pthread_mutex_unlock(&swap_alloc_mtx_);
    }
    const off_t off = static_cast<off_t>(start_block) * kUnitSize;
    const size_t total_bytes = count * kUnitSize;
    size_t written = 0;
    while (swap_fd_ >= 0 && written < total_bytes) {
        const ssize_t wr = pwrite(swap_fd_, src + written, total_bytes - written, off + written);
        if (wr > 0) written += static_cast<size_t>(wr);
        else if (wr < 0 && errno == EINTR) continue;
        else break;
    }
    const uint64_t end = platform::NowNs();
    const uint64_t dt = end - start;
    // Only back off on genuine multi-page storage stalls (>= 40 ms total or >= 20 ms/page).
    const uint64_t eff_dt = (dt >= 40'000'000ull) ? dt : (dt / count);
    NoteStorageLatency(end, eff_dt);
    residency_.writes.fetch_add(count, std::memory_order_relaxed);
    residency_.write_ns.fetch_add(dt, std::memory_order_relaxed);
    UpdateMax(residency_.max_write_ns, dt);
    if (written != total_bytes) {
        residency_.errors.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    if (swap_cache_) {
        uint64_t comp_owner = SwapCache::kCompOwner;
        if (units[0] == kSwapCompUnitSentinel) {
            uint32_t rid = (swap_cache_->comp_run_id.fetch_add(1u, std::memory_order_relaxed) + 1u) & 0x7FFFFu;
            if (rid == 0u || rid == 0x7FFFFu) rid = 1u;
            comp_owner = SwapCache::kCompOwnerBit | static_cast<uint64_t>(rid);
        }
        for (size_t i = 0; i < count; ++i) {
            const uint64_t owner = (units[i] == kSwapCompUnitSentinel) ? comp_owner : (units[i] + 1u);
            const uint64_t gen = swap_cache_->generation.fetch_add(1u, std::memory_order_relaxed) + 1u;
            const uint64_t tag = (gen << 20) | owner;
            swap_cache_->tags[start_block + i].store(tag, std::memory_order_release);
        }
    }
    return true;
}

uint16_t GuestMemory::AllocSwapBlock() {
    if (mutexes_ready_) pthread_mutex_lock(&swap_alloc_mtx_);
    const uint16_t blk = AllocSwapBlockLocked();
    if (mutexes_ready_) pthread_mutex_unlock(&swap_alloc_mtx_);
    return blk;
}

uint16_t GuestMemory::AllocSwapBlockLocked() {
    const size_t prealloc_blks = swap_prealloc_blocks_.load(std::memory_order_relaxed);
    const size_t limit_blks =
        (swap_preallocated_.load(std::memory_order_relaxed) && prealloc_blks > 0u) ? prealloc_blks : kMaxSwapBlocks;
    const size_t max_words = (limit_blks + 63u) / 64u;
    for (size_t w = 0; w < max_words; ++w) {
        const uint64_t inv = ~swap_block_used_[w];
        if (inv != 0ull) {
            const uint32_t b = static_cast<uint32_t>(__builtin_ctzll(inv));
            const size_t idx = w * 64u + b;
            if (idx >= limit_blks) return kFlexSlabMalloc;
            swap_block_used_[w] |= (1ull << b);
            swap_block_refcnt_[idx] = 1u;
            return static_cast<uint16_t>(idx);
        }
    }
    return kFlexSlabMalloc;
}

uint16_t GuestMemory::AllocSwapRun(size_t count, const uint16_t* init_refcnts) {
    if (mutexes_ready_) pthread_mutex_lock(&swap_alloc_mtx_);
    const uint16_t blk = AllocSwapRunLocked(count, init_refcnts);
    if (mutexes_ready_) pthread_mutex_unlock(&swap_alloc_mtx_);
    return blk;
}

uint16_t GuestMemory::AllocSwapRunLocked(size_t count, const uint16_t* init_refcnts) {
    if (count == 0u) return kFlexSlabMalloc;
    if (count == 1u) {
        const uint16_t blk = AllocSwapBlockLocked();
        if (blk != kFlexSlabMalloc && init_refcnts != nullptr) {
            swap_block_refcnt_[blk] = init_refcnts[0];
        }
        return blk;
    }
    const size_t prealloc_blks = swap_prealloc_blocks_.load(std::memory_order_relaxed);
    const size_t limit_blks =
        (swap_preallocated_.load(std::memory_order_relaxed) && prealloc_blks > 0u) ? prealloc_blks : kMaxSwapBlocks;
    if (count > limit_blks) return kFlexSlabMalloc;
    const size_t max_words = (limit_blks + 63u) / 64u;
    size_t run_start = 0u;
    size_t run_len = 0u;
    for (size_t w = 0; w < max_words; ++w) {
        const uint64_t word = swap_block_used_[w];
        if (word == 0ull) {
            if (run_len == 0u) run_start = w * 64u;
            const size_t avail = std::min<size_t>(64u, limit_blks - w * 64u);
            run_len += avail;
            if (run_len >= count) break;
            continue;
        }
        if (word == ~0ull) {
            run_len = 0u;
            continue;
        }
        const size_t bit_limit = std::min<size_t>(64u, limit_blks - w * 64u);
        for (size_t b = 0; b < bit_limit; ++b) {
            if (((word >> b) & 1ull) == 0ull) {
                if (run_len == 0u) run_start = w * 64u + b;
                if (++run_len >= count) break;
            } else {
                run_len = 0u;
            }
        }
        if (run_len >= count) break;
    }
    if (run_len < count || run_start + count > limit_blks) return kFlexSlabMalloc;
    for (size_t i = 0; i < count; ++i) {
        const size_t idx = run_start + i;
        swap_block_used_[idx >> 6] |= (1ull << (idx & 63u));
        swap_block_refcnt_[idx] = (init_refcnts != nullptr) ? init_refcnts[i] : 1u;
    }
    return static_cast<uint16_t>(run_start);
}

void GuestMemory::FreeSwapBlock(uint16_t blk) {
    if (mutexes_ready_) pthread_mutex_lock(&swap_alloc_mtx_);
    FreeSwapBlockLocked(blk);
    if (mutexes_ready_) pthread_mutex_unlock(&swap_alloc_mtx_);
}

void GuestMemory::FreeSwapBlockLocked(uint16_t blk) {
    if (blk < kMaxSwapBlocks) {
        if (swap_block_refcnt_[blk] > 1u) {
            --swap_block_refcnt_[blk];
            return;
        }
        swap_block_refcnt_[blk] = 0u;
        if (swap_cache_) {
            const uint64_t tag = swap_cache_->tags[blk].exchange(0, std::memory_order_acq_rel);
            if (tag) {
                const uint64_t owner = tag & SwapCache::kOwnerMask;
                if (owner != 0u && (owner & SwapCache::kCompOwnerBit) == 0ull) {
                    swap_cache_->retired[blk % SwapCache::kLines] = {tag, blk};
                    swap_cache_->by_owner[(owner - 1u) % SwapCache::kLines] = blk;
                }
            }
        }
        swap_block_used_[blk >> 6] &= ~(1ull << (blk & 63u));
    }
}

void GuestMemory::FreeSwapSlot(uint16_t blk, uint32_t size_word) {
    if (mutexes_ready_) pthread_mutex_lock(&swap_alloc_mtx_);
    FreeSwapSlotLocked(blk, size_word);
    if (mutexes_ready_) pthread_mutex_unlock(&swap_alloc_mtx_);
}

void GuestMemory::FreeSwapSlotLocked(uint16_t blk, uint32_t size_word) {
    FreeSwapBlockLocked(blk);
    if (IsSwapCompSize(size_word)) {
        const uint32_t off = SwapCompOffset(size_word);
        const uint32_t clen = SwapCompLen(size_word);
        if (off + clen > kUnitSize && static_cast<size_t>(blk) + 1u < kMaxSwapBlocks) {
            FreeSwapBlockLocked(static_cast<uint16_t>(blk + 1u));
        }
    }
}


// Only the packer allocates or reclaims these chains. Readers hold their
// unit lock and retire a slot without releasing the bytes themselves.
size_t GuestMemory::CompactPackedDm(uint8_t* scratch, const LazyRangeSnap* ranges, size_t count, size_t limit,
                                    bool returning, bool compact_flex) {
    if (!scratch || !ranges || !count || !limit) return 0;
    if (!compact_flex && !packed_dm_bytes_.load(std::memory_order_relaxed)) return 0;
    if (compact_flex && !flex_slab_bytes_.load(std::memory_order_relaxed)) return 0;
    constexpr uint32_t capacity = PackedSlab::kCapacity * PackedSlab::kChunk;
    size_t from = kMaxFlexPackSlabs, to = kMaxFlexPackSlabs;
    uint32_t space = returning ? capacity / 2 : capacity / 8;
    constexpr uint32_t tail = PackedSlab::kMaxPayload - PackedSlab::kChunk;
    uint64_t room = 0;
    bool to_direct = true;
    uint32_t needed = 0;
    if (mutexes_ready_) pthread_mutex_lock(&flex_alloc_mtx_);
    for (size_t i = 0; i < kMaxFlexPackSlabs; ++i) {
        const auto& sl = flex_slabs_[i];
        const bool is_dm_slab = sl.dm_phys >= 0 || sl.dm_sub_count;
        if (!sl.pool.Base() || sl.pool.Empty()) continue;
        if (compact_flex ? is_dm_slab : !is_dm_slab) continue;
        if (sl.pool.FreeBytes() >= space) {
            from = i;
            space = sl.pool.FreeBytes();
        }
    }
    if (from != kMaxFlexPackSlabs) {
        needed = capacity - space;
        for (size_t i = 0; i < kMaxFlexPackSlabs; ++i) {
            const auto& sl = flex_slabs_[i];
            if (i == from || !sl.pool.Base()) continue;
            const bool direct = sl.dm_phys >= 0 || sl.dm_sub_count;
            if (compact_flex && direct) continue;
            if (direct && sl.pool.Empty()) continue;
            const uint32_t free = sl.pool.FreeBytes();
            if (free > tail) room += free - tail;
            if (free < needed || (direct && !to_direct)) continue;
            if (to != kMaxFlexPackSlabs && direct == to_direct &&
                free >= flex_slabs_[to].pool.FreeBytes()) continue;
            to = i;
            to_direct = direct;
        }
    }
    if (mutexes_ready_) pthread_mutex_unlock(&flex_alloc_mtx_);
    if (from == kMaxFlexPackSlabs) return 0;
    if (to == kMaxFlexPackSlabs && room < needed) return 0;
    size_t cursor = 0;
    auto select_destination_locked = [&](uint32_t size) {
        if (to != kMaxFlexPackSlabs && flex_slabs_[to].pool.Base() &&
            flex_slabs_[to].pool.FreeBytes() >= size) return true;
        const size_t max_scans = compact_flex ? kMaxFlexPackSlabs : (2 * kMaxFlexPackSlabs);
        while (cursor < max_scans) {
            const bool want_direct = cursor >= kMaxFlexPackSlabs;
            const size_t i = cursor++ % kMaxFlexPackSlabs;
            const auto& sl = flex_slabs_[i];
            if (i == from || !sl.pool.Base() || sl.pool.FreeBytes() < size) continue;
            const bool direct = sl.dm_phys >= 0 || sl.dm_sub_count;
            if (direct != want_direct || (direct && sl.pool.Empty())) continue;
            to = i;
            return true;
        }
        return false;
    };
    const auto busy = [&] {
        return (!compact_flex && host_io_active_.load(std::memory_order_acquire)) ||
               (!returning && fault_active_.load(std::memory_order_relaxed)) ||
               swap_readers_.load(std::memory_order_acquire) ||
               emergency_reclaim_waiters_.load(std::memory_order_acquire) ||
               external_dm_waiters_.load(std::memory_order_acquire) ||
               (!compact_flex && scene_transition_reclaim_.load(std::memory_order_acquire));
    };
    size_t moved = 0;
    for (size_t i = 0; i < count; ++i) {
        const auto& r = ranges[i];
        if (r.first_unit >= kTotalUnits || r.count > kTotalUnits - r.first_unit) continue;
        for (size_t n = 0; n < r.count; ++n) {
            const size_t u = r.first_unit + n;
            const size_t offset = u % PackedSlab::kGroupUnits;
            if (!n || !offset) {
                if (busy()) return moved;
                const bool from_ksm_shared = slab_ksm_shared_[from].load(std::memory_order_acquire);
                if (!from_ksm_shared) {
                    if (mutexes_ready_) pthread_mutex_lock(&flex_alloc_mtx_);
                    const bool from_alive = (flex_slabs_[from].pool.Base() != nullptr);
                    const bool may_contain = from_alive && flex_slabs_[from].pool.MayContain(u);
                    if (mutexes_ready_) pthread_mutex_unlock(&flex_alloc_mtx_);
                    if (!from_alive) return moved;
                    if (!may_contain) {
                        n += PackedSlab::kGroupUnits - 1 - offset;
                        continue;
                    }
                }
            }
            const uint64_t w = unit_table_[u].load(std::memory_order_acquire);
            const size_t slot = w >> kPhysShift;
            if ((w & (kStateMask | kBusyBit | kSnapshotBit)) != static_cast<uint64_t>(UnitState::Packed) ||
                slot >= kMaxPackedSlots) continue;
            auto& ps = packed_slots_[slot];
            if (ps.slab_idx != from || !ps.size || ps.size > PackedSlab::kMaxPayload ||
                ps.state.load(std::memory_order_acquire) != 1 || IsUnitPinned(u)) continue;
            if (busy()) return moved;

            bool frozen_ok = false;
            uint64_t freeze_expected = 0ull;
            uint64_t freeze_val = 0ull;
            if (slot_meta_ != nullptr) {
                const uint64_t m = slot_meta_[slot].load(std::memory_order_acquire);
                const uint64_t ref = m & kSlotMetaRefMask;
                if (((m & kSlotMetaFrozenBit) == 0ull && ref <= 1ull) ||
                    ((m & kSlotMetaFrozenBit) != 0ull && ref == 0ull)) {
                    freeze_expected = m & ~kSlotMetaFrozenBit;
                    freeze_val = m | kSlotMetaFrozenBit;
                    uint64_t fexp = m;
                    frozen_ok = slot_meta_[slot].compare_exchange_strong(
                        fexp, freeze_val,
                        std::memory_order_acq_rel, std::memory_order_acquire);
                }
            } else {
                frozen_ok = true;
            }
            if (!frozen_ok) continue;

            auto unfreeze_slot = [&]() {
                if (slot_meta_ != nullptr) {
                    uint64_t exp = freeze_val;
                    (void)slot_meta_[slot].compare_exchange_strong(
                        exp, freeze_expected, std::memory_order_acq_rel, std::memory_order_acquire);
                }
            };
            const uint32_t ps_size = ps.size;
            if (ps.state.load(std::memory_order_acquire) != 1 || ps.slab_idx != from ||
                ps_size == 0u || ps_size > PackedSlab::kMaxPayload) {
                unfreeze_slot();
                continue;
            }
            // Read outside flex_alloc_mtx_ & unit lock; slot is frozen & pinned.
            const auto* src_p = PackedSource(ps, scratch, kUnitSize);
            if (!src_p) {
                unfreeze_slot();
                return moved;
            }
            uint8_t* copy = nullptr;
            uint16_t dest_slab_idx = kFlexSlabMalloc;
            if (mutexes_ready_) pthread_mutex_lock(&flex_alloc_mtx_);
            const bool have_dest = !busy() && select_destination_locked(ps_size);
            if (have_dest) {
                dest_slab_idx = static_cast<uint16_t>(to);
                copy = flex_slabs_[to].pool.Store(src_p, ps_size, u);
            }
            if (mutexes_ready_) pthread_mutex_unlock(&flex_alloc_mtx_);
            if (!copy) {
                unfreeze_slot();
                return moved;
            }
            uint64_t expected = w;
            if (!unit_table_[u].compare_exchange_strong(expected, w | kBusyBit,
                                                        std::memory_order_acquire, std::memory_order_relaxed)) {
                if (mutexes_ready_) pthread_mutex_lock(&flex_alloc_mtx_);
                if (flex_slabs_[dest_slab_idx].pool.Base()) {
                    flex_slabs_[dest_slab_idx].pool.Release(copy, ps_size);
                }
                if (mutexes_ready_) pthread_mutex_unlock(&flex_alloc_mtx_);
                unfreeze_slot();
                continue;
            }
            if (IsUnitPinned(u) || ps.state.load(std::memory_order_relaxed) != 1) {
                UnlockUnit(u, w);
                if (mutexes_ready_) pthread_mutex_lock(&flex_alloc_mtx_);
                if (flex_slabs_[dest_slab_idx].pool.Base()) {
                    flex_slabs_[dest_slab_idx].pool.Release(copy, ps_size);
                }
                if (mutexes_ready_) pthread_mutex_unlock(&flex_alloc_mtx_);
                unfreeze_slot();
                continue;
            }
            auto* old = ps.data;
            ps.data = copy;
            ps.slab_idx = dest_slab_idx;
            UnlockUnit(u, w);
            unfreeze_slot();
            if (mutexes_ready_) pthread_mutex_lock(&flex_alloc_mtx_);
            FlexPackFreeLocked(old, static_cast<uint16_t>(from), ps_size);
            const bool from_empty = !flex_slabs_[from].pool.Base();
            if (mutexes_ready_) pthread_mutex_unlock(&flex_alloc_mtx_);
            ++moved;
            if (from_empty || moved == limit) return moved;
        }
    }
    return moved;
}

size_t GuestMemory::DrainPackedDmToSwapStep(void* dctx_ptr, uint8_t* gather_tmp, uint8_t* comp_tmp,
                                            uint8_t* swap_batch_buf, size_t max_batch,
                                            const LazyRangeSnap* ranges, size_t range_cnt,
                                            uint32_t cur_now_sec, uint64_t dm_free_bytes,
                                            size_t max_slabs, size_t max_units, bool pace_sleep,
                                            bool allow_flex_rotate, bool gameplay,
                                            bool urgent_flex) {
    (void)dctx_ptr;
    if (!gather_tmp || !comp_tmp || !swap_batch_buf || !ranges || range_cnt == 0u ||
        max_batch == 0u || max_slabs == 0u || max_units == 0u ||
        !swap_preallocated_.load(std::memory_order_relaxed)) {
        return 0u;
    }
    // slab_kind: 0 = skip, 1 = Direct Memory slab (always drained first),
    // 2 = old Flexible Memory slab (rotated to compressed swap when Flex headroom is low
    //     so swap-protected pages can compress into zero-DM Flex RAM instead of staying uncompressed,
    //     or drained urgently after 2s whenever flex drops below 112 MiB).
    const bool start_bg_allowed = BackgroundWriteAllowed(platform::NowNs(), dm_free_bytes, false, gameplay);
    const bool flex_bypass_budget =
        urgent_flex && (residency_.writes.load(std::memory_order_relaxed) < kSpeculativeWriteLimit);
    size_t cur_flex_avail = 0u;
    (void)sceKernelAvailableFlexibleMemorySize(&cur_flex_avail);
    const bool urgent_flex_force =
        urgent_flex &&
        (cur_flex_avail < (128ull << 20) || flex_slab_bytes_.load(std::memory_order_relaxed) >= (48ull << 20));
    const bool oom_low_dm =
        (external_dm_waiters_.load(std::memory_order_relaxed) != 0u) && dm_free_bytes < (128ull << 20);
    const uint32_t drain_tr_sec = transition_start_sec_.load(std::memory_order_relaxed);
    auto swap_protected_unit = [&](size_t uid) -> bool {
        if (history_[uid].no_swap_until.load(std::memory_order_relaxed) <= cur_now_sec) return false;
        if (!oom_low_dm) return true;
        const uint32_t ts = history_[uid].touch_sec.load(std::memory_order_relaxed);
        return ts > drain_tr_sec && cur_now_sec < ts + 20u;
    };
    uint8_t slab_kind[kMaxFlexPackSlabs]{};
    uint32_t slab_created_sec[kMaxFlexPackSlabs]{};
    bool any_cand_slab = false;
    if (mutexes_ready_) pthread_mutex_lock(&flex_alloc_mtx_);
    for (size_t i = 0; i < kMaxFlexPackSlabs; ++i) {
        const auto& sl = flex_slabs_[i];
        if (!sl.pool.Base()) continue;
        slab_created_sec[i] = sl.created_sec;
        const bool is_dm = (sl.dm_phys >= 0 || sl.dm_sub_count > 0u);
        if (is_dm) {
            if (start_bg_allowed) {
                slab_kind[i] = 1u;
                any_cand_slab = true;
            }
        } else if (allow_flex_rotate &&
                   (flex_bypass_budget ||
                    (start_bg_allowed &&
                     sl.created_sec + ((dm_free_bytes < (gameplay ? kGameplayColdWater : (5120ull << 20))) ? 15u : 20u) <= cur_now_sec))) {
            slab_kind[i] = 2u;
            any_cand_slab = true;
        }
    }
    if (mutexes_ready_) pthread_mutex_unlock(&flex_alloc_mtx_);
    if (!any_cand_slab) return 0u;

    // Fast read-only pre-scan: identify slabs that actually have swap-eligible payloads and
    // prioritize completely unblockable slabs (blocked_cnt == 0) so they empty 100% and return
    // contiguous 2 MiB Direct/Flex Memory blocks immediately instead of stalling on pinned slabs.
    uint32_t slab_elig_bytes[kMaxFlexPackSlabs]{};
    uint32_t slab_blocked_cnt[kMaxFlexPackSlabs]{};
    for (size_t ri = 0; ri < range_cnt; ++ri) {
        const auto& r = ranges[ri];
        if (r.count == 0u || r.first_unit + r.count > kTotalUnits) continue;
        for (size_t rel = 0; rel < r.count; ++rel) {
            const size_t u = r.first_unit + rel;
            const uint64_t wp = unit_table_[u].load(std::memory_order_relaxed);
            if (static_cast<UnitState>(wp & kStateMask) != UnitState::Packed) continue;
            const uint32_t sidx = static_cast<uint32_t>(wp >> kPhysShift);
            if (sidx >= kMaxPackedSlots) continue;
            const uint16_t si = packed_slots_[sidx].slab_idx;
            const uint32_t csz = packed_slots_[sidx].size;
            if (csz == 0u || IsAnySwapSize(csz) || csz > PackedSlab::kMaxPayload ||
                si >= kMaxFlexPackSlabs || slab_kind[si] == 0u) continue;
            const bool bypass_no_swap = urgent_flex_force && (slab_kind[si] == 2u);
            if (IsUnitPinned(u) || (!bypass_no_swap && swap_protected_unit(u))) {
                ++slab_blocked_cnt[si];
            } else {
                slab_elig_bytes[si] += csz;
            }
        }
    }
    struct DmSlabCand {
        uint16_t idx;
        uint8_t kind;
        uint32_t blocked;
        uint32_t created_sec;
        uint32_t elig_bytes;
    };
    DmSlabCand cands[kMaxFlexPackSlabs]{};
    size_t cand_cnt = 0u;
    for (size_t i = 0; i < kMaxFlexPackSlabs; ++i) {
        if (slab_kind[i] == 0u || slab_elig_bytes[i] == 0u) continue;
        cands[cand_cnt++] = {
            static_cast<uint16_t>(i), slab_kind[i], slab_blocked_cnt[i],
            slab_created_sec[i], slab_elig_bytes[i]
        };
    }
    if (cand_cnt == 0u) return 0u;
    std::sort(cands, cands + cand_cnt, [urgent_flex](const DmSlabCand& a, const DmSlabCand& b) {
        if (a.kind != b.kind) {
            // Under urgent Flex pressure, drain Flex slabs (2) before tiny/pinned DM slabs (1);
            // otherwise always drain Direct Memory slabs (1) first.
            return urgent_flex ? (a.kind > b.kind) : (a.kind < b.kind);
        }
        const bool a_clean = (a.blocked == 0u);
        const bool b_clean = (b.blocked == 0u);
        if (a_clean != b_clean) return a_clean;
        if (a.kind == 2u && a.created_sec != b.created_sec) return a.created_sec < b.created_sec; // Oldest Flex LRU first
        if (a.elig_bytes != b.elig_bytes) return a.elig_bytes < b.elig_bytes;
        return a.idx < b.idx;
    });
    uint8_t target_slab[kMaxFlexPackSlabs]{};
    // Focus strictly on cands[0].kind unless urgent_flex needs both Flex slabs and any DM slabs
    // cleared without a tiny DM slab blocking all Flex slabs from draining.
    const uint8_t focus_kind = cands[0].kind;
    size_t picked = 0u;
    for (size_t i = 0; i < cand_cnt && picked < max_slabs; ++i) {
        if (!urgent_flex && cands[i].kind != focus_kind) break;
        target_slab[cands[i].idx] = 1u;
        ++picked;
    }

    constexpr size_t kDrainBlkCap = 8u;
    constexpr size_t kDrainItemCap = 128u;
    const size_t bcap = (max_batch < kDrainBlkCap) ? max_batch : kDrainBlkCap;
    struct DrainItem {
        size_t u = 0;
        uint64_t w = 0;
        uint32_t sidx = 0;
        uint8_t* old_ptr = nullptr;
        uint16_t old_slab = kFlexSlabMalloc;
        uint32_t old_sz = 0;
        uint8_t blk_idx = 0;
        uint32_t off = 0;
        bool is_flex = false;
        uint64_t freeze_expected = 0ull;
        uint64_t freeze_val = 0ull;
    };
    const bool high_writes = residency_.writes.load(std::memory_order_relaxed) >= 20000u;
    const size_t eff_bcap = (pace_sleep && high_writes && bcap > 4u) ? 4u : bcap;
    const size_t stream_cap = eff_bcap * kUnitSize;
    const size_t max_blocks_step = eff_bcap;
    DrainItem items[kDrainItemCap]{};
    size_t item_cnt = 0u;
    size_t stream_off = 0u;
    size_t drained = 0u;
    size_t blocks_flushed = 0u;

    uint64_t drain_total_dm = 0ull;
    const bool drain_large_dm =
        platform::GetCachedDmStats(nullptr, nullptr, &drain_total_dm) && drain_total_dm >= (6144ull << 20);
    auto interrupted = [&]() -> bool {
        return stop_stock_.load(std::memory_order_acquire) ||
               (!urgent_flex && emergency_reclaim_waiters_.load(std::memory_order_acquire) != 0u) ||
               (!urgent_flex && external_dm_waiters_.load(std::memory_order_acquire) != 0u) ||
               (!urgent_flex && scene_transition_reclaim_.load(std::memory_order_acquire) != 0u) ||
               (!urgent_flex && !(drain_large_dm && dm_free_bytes < (1792ull << 20)) &&
                host_io_active_.load(std::memory_order_acquire) != 0u);
    };

    auto flush_batch = [&]() {
        if (item_cnt == 0u || stream_off == 0u) {
            item_cnt = 0u;
            stream_off = 0u;
            return;
        }
        const size_t nblks = (stream_off + kUnitSize - 1u) >> kUnitShift;
        const size_t padded_bytes = nblks * kUnitSize;
        if (stream_off < padded_bytes) {
            std::memset(swap_batch_buf + stream_off, 0, padded_bytes - stream_off);
        }
        const size_t nitems = item_cnt;
        item_cnt = 0u;
        stream_off = 0u;
        const bool abort_all = interrupted();
        uint16_t run_blk = kFlexSlabMalloc;
        bool write_ok = false;
        uint16_t blk_items[kDrainBlkCap]{};
        for (size_t k = 0; k < nitems; ++k) {
            const auto& it = items[k];
            ++blk_items[it.blk_idx];
            if (it.off + it.old_sz > kUnitSize) ++blk_items[it.blk_idx + 1u];
        }
        if (!abort_all) {
            run_blk = AllocSwapRun(nblks, blk_items);
            if (run_blk != kFlexSlabMalloc) {
                size_t comp_units[kDrainBlkCap]{};
                for (size_t b = 0; b < nblks; ++b) comp_units[b] = kSwapCompUnitSentinel;
                if (WriteSwapRun(run_blk, comp_units, nblks, swap_batch_buf)) {
                    write_ok = true;
                    blocks_flushed += nblks;
                    if (pace_sleep && (nblks >= eff_bcap || (high_writes && nblks >= 2u))) {
                        const bool sustained = residency_.writes.load(std::memory_order_relaxed) >= 16384u;
                        usleep(sustained ? 8000 : 4000);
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
            const auto& it = items[k];
            const uint32_t sz_word = MakeSwapCompSize(it.off, it.old_sz);
            const uint16_t blk = write_ok ? static_cast<uint16_t>(run_blk + it.blk_idx) : kFlexSlabMalloc;
            uint64_t exp = it.w | kSnapshotBit;
            const bool acq = unit_table_[it.u].compare_exchange_strong(
                exp, it.w | kBusyBit, std::memory_order_acquire, std::memory_order_relaxed);
            const bool bypass_no_swap = urgent_flex_force && it.is_flex;
            if (!acq || !write_ok || IsUnitPinned(it.u) ||
                packed_slots_[it.sidx].state.load(std::memory_order_acquire) != 1u ||
                (!bypass_no_swap && swap_protected_unit(it.u)) ||
                scene_transition_reclaim_.load(std::memory_order_acquire) != 0u) {
                if (acq) UnlockUnit(it.u, it.w);
                if (slot_meta_ != nullptr) {
                    uint64_t fexp = it.freeze_val;
                    (void)slot_meta_[it.sidx].compare_exchange_strong(
                        fexp, it.freeze_expected, std::memory_order_acq_rel, std::memory_order_acquire);
                }
                if (write_ok && blk != kFlexSlabMalloc) FreeSwapSlot(blk, sz_word);
                residency_.cancelled.fetch_add(1, std::memory_order_relaxed);
                continue;
            }
            // Publish swap-backed payload; keep kSlotMetaFrozenBit set until ReapPackedSlots() advances gen.
            packed_slots_[it.sidx].data = nullptr;
            packed_slots_[it.sidx].slab_idx = blk;
            packed_slots_[it.sidx].size = sz_word;
            packed_bytes_.fetch_sub(it.old_sz, std::memory_order_relaxed);
            packed_swap_units_.fetch_add(1, std::memory_order_relaxed);
            UnlockUnit(it.u, it.w & ~kReserveRamBit);
            FlexPackFree(it.old_ptr, it.old_slab, it.old_sz);
            ++drained;
        }
    };

    bool stop_scan = false;
    for (size_t ri = 0; ri < range_cnt && !stop_scan; ++ri) {
        const auto& r = ranges[ri];
        if (r.count == 0u || r.first_unit + r.count > kTotalUnits) continue;
        for (size_t rel = 0; rel < r.count; ++rel) {
            if ((rel & 255u) == 0u && interrupted()) {
                stop_scan = true;
                break;
            }
            if (drained + item_cnt >= max_units || (pace_sleep && blocks_flushed >= max_blocks_step)) {
                stop_scan = true;
                break;
            }
            const size_t u = r.first_unit + rel;
            const uint64_t wp = unit_table_[u].load(std::memory_order_relaxed);
            if (static_cast<UnitState>(wp & kStateMask) != UnitState::Packed) continue;
            const uint32_t sidx = static_cast<uint32_t>(wp >> kPhysShift);
            if (sidx >= kMaxPackedSlots) continue;
            const uint16_t si = packed_slots_[sidx].slab_idx;
            const uint32_t csz = packed_slots_[sidx].size;
            if (csz == 0u || IsAnySwapSize(csz) || csz > PackedSlab::kMaxPayload ||
                si >= kMaxFlexPackSlabs || !target_slab[si]) continue;
            const bool is_flex_slab = (slab_kind[si] == 2u);
            const bool bypass_no_swap = urgent_flex_force && is_flex_slab;
            if (IsUnitPinned(u) || (!bypass_no_swap && swap_protected_unit(u))) continue;
            if (!(urgent_flex && is_flex_slab && residency_.writes.load(std::memory_order_relaxed) < kSpeculativeWriteLimit) &&
                !BackgroundWriteAllowed(platform::NowNs(), dm_free_bytes, false, gameplay)) {
                if (is_flex_slab) continue;
                stop_scan = true;
                break;
            }
            uint64_t w = 0;
            if (!TryLockUnit(u, w)) continue;
            if (static_cast<UnitState>(w & kStateMask) != UnitState::Packed ||
                static_cast<uint32_t>(w >> kPhysShift) != sidx ||
                packed_slots_[sidx].state.load(std::memory_order_acquire) != 1u ||
                packed_slots_[sidx].slab_idx != si ||
                packed_slots_[sidx].size != csz ||
                IsUnitPinned(u) ||
                (!bypass_no_swap && swap_protected_unit(u))) {
                UnlockUnit(u, w);
                continue;
            }
            bool frozen_ok = false;
            uint64_t freeze_expected = 0ull;
            uint64_t freeze_val = 0ull;
            if (slot_meta_ != nullptr) {
                const uint64_t m = slot_meta_[sidx].load(std::memory_order_acquire);
                const uint64_t ref = m & kSlotMetaRefMask;
                if (((m & kSlotMetaFrozenBit) == 0ull && ref <= 1ull) ||
                    ((m & kSlotMetaFrozenBit) != 0ull && ref == 0ull)) {
                    freeze_expected = m & ~kSlotMetaFrozenBit;
                    freeze_val = m | kSlotMetaFrozenBit;
                    uint64_t fexp = m;
                    frozen_ok = slot_meta_[sidx].compare_exchange_strong(
                        fexp, freeze_val,
                        std::memory_order_acq_rel, std::memory_order_acquire);
                }
            } else {
                frozen_ok = true;
            }
            if (!frozen_ok) {
                UnlockUnit(u, w);
                continue;
            }
            auto unfreeze_cur = [&]() {
                if (slot_meta_ != nullptr) {
                    uint64_t fexp = freeze_val;
                    (void)slot_meta_[sidx].compare_exchange_strong(
                        fexp, freeze_expected, std::memory_order_acq_rel, std::memory_order_acquire);
                }
            };
            uint8_t* old_ptr = packed_slots_[sidx].data;
            const uint8_t* csrc = PackedSource(packed_slots_[sidx], gather_tmp, kUnitSize);
            if (!csrc || csz > PackedSlab::kMaxPayload) {
                UnlockUnit(u, w);
                unfreeze_cur();
                continue;
            }
            std::memcpy(comp_tmp, csrc, csz);
            unit_table_[u].store(w | kSnapshotBit, std::memory_order_release);

            // Continuous stream-packing across the contiguous 512 KiB run (99%+ density,
            // allowing items to cleanly span across adjacent 64 KiB swap blocks).
            const uint32_t aligned = (csz + 15u) & ~15u;
            if (stream_off + aligned > stream_cap || item_cnt >= kDrainItemCap) {
                flush_batch();
                if (pace_sleep && blocks_flushed >= max_blocks_step) {
                    uint64_t exp = w | kSnapshotBit;
                    if (unit_table_[u].compare_exchange_strong(exp, w | kBusyBit,
                                                               std::memory_order_acquire,
                                                               std::memory_order_relaxed)) {
                        UnlockUnit(u, w);
                    }
                    unfreeze_cur();
                    stop_scan = true;
                    break;
                }
            }
            const uint8_t blk_idx = static_cast<uint8_t>(stream_off >> kUnitShift);
            const uint32_t off = static_cast<uint32_t>(stream_off & (kUnitSize - 1u));
            uint8_t* dst = swap_batch_buf + stream_off;
            if (csz >= 512u) PageCodec::StreamCopyCold(dst, comp_tmp, csz);
            else std::memcpy(dst, comp_tmp, csz);
            if (aligned > csz) std::memset(dst + csz, 0, aligned - csz);
            items[item_cnt++] = {u, w, sidx, old_ptr, si, csz, blk_idx, off, is_flex_slab, freeze_expected, freeze_val};
            stream_off += aligned;
            if (item_cnt >= kDrainItemCap) {
                flush_batch();
                if (pace_sleep && blocks_flushed >= max_blocks_step) {
                    stop_scan = true;
                    break;
                }
            }
        }
    }
    flush_batch();
    return drained;
}

bool GuestMemory::IsolatedParkedPage(uint64_t word) const {
    // A single hole in an otherwise active block is likely to stay in
    // the allocation pool. Avoid spending a DM slab for that hole. The
    // reverse map is advisory only. No mapping is changed using this hint.
    const size_t sub = word >> kPhysShift;
    if (sub >= kMaxDmBlocks * kDmBlockUnits) return false;
    const size_t first = sub & ~(kDmBlockUnits - 1u);
    for (size_t i = first; i < first + kDmBlockUnits; ++i) {
        if (i == sub) continue;
        const uint32_t owner = dm_owner_unit_[i].load(std::memory_order_relaxed);
        if (owner >= kTotalUnits) return false;
        const uint64_t peer = unit_table_[owner].load(std::memory_order_relaxed);
        if (static_cast<UnitState>(peer & kStateMask) != UnitState::Warm) return false;
    }
    return true;
}


} // namespace mariachii::memory
