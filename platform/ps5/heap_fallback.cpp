// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

// PS5 large-allocation resilience wrappers:
// 1. Cap Mesa RADV's linear_context_with_opts min_buffer_size to 2 MiB chained slabs so multi-MB
//    compute SPIR-V shaders (300k-1M+ IDs) never demand a single 42-144 MiB contiguous slab.
// 2. Fall back to piecewise Direct Memory mapped into one contiguous virtual range when
//    ps5_heap_* cannot satisfy a >= 256 KiB allocation due to physical DM fragmentation.

#include "platform/memory_account.h"
#include "platform/ps5/log.h"

#include <ps5platform/heap.h>
#include <ps5platform/kernel.h>
#include <ps5platform/memory.h>

#include <atomic>
#include <cstdint>
#include <cstring>
#include <immintrin.h>
#include <sys/mman.h>
#include <time.h>

namespace {

constexpr int64_t kFlexAnonMarker = -2;

constexpr size_t kOsPageSize = 16384u; // 16 KiB PS5 OS / mmap page size
constexpr size_t kPageSize = 65536u; // 64 KiB Direct Memory unit
constexpr size_t kMinPiecewiseBytes = 256u * 1024u;
constexpr size_t kDirectBypassBytes = 512u * 1024u; // Route >= 512 KiB allocs outside dlmalloc mspaces (prevents 32 MiB threshold segment pinning)
constexpr size_t kMaxPiecewiseBytes = 1024ull * 1024u * 1024u;
constexpr size_t kMaxPwSlots = 8192u;
constexpr size_t kPwHashCap = 16384u;
constexpr size_t kPwHashMask = kPwHashCap - 1u;
static_assert((kPwHashCap & kPwHashMask) == 0u, "kPwHashCap must be a power of 2");
static_assert(kMaxPwSlots <= kPwHashCap / 2u, "Keep hash load factor <= 50%");
constexpr int64_t kGpuDmReserve = 5632ll * 1024 * 1024;
constexpr unsigned kMaxRadvLinearSlab = 2u * 1024u * 1024u;

struct DmPiece {
    int64_t phys;
    size_t len;
};

struct PwHeader {
    int64_t hdr_phys;
    size_t payload_bytes;
    uint32_t count;
    uint32_t pad;
    DmPiece pieces[(kPageSize - 32u) / sizeof(DmPiece)];
};
static_assert(sizeof(PwHeader) <= kPageSize);
constexpr uint32_t kMaxPieces = static_cast<uint32_t>(sizeof(PwHeader::pieces) / sizeof(DmPiece));

struct PwSlot {
    void* user_ptr = nullptr;
    size_t usable_bytes = 0;
    int64_t single_phys = -1; // >= 0: single-chunk DM, -1: piecewise DM header, -2: flex anon mmap
};

std::atomic<uint32_t> g_pw_lock{0};
std::atomic<uint32_t> g_pw_active{0};
std::atomic<uint32_t> g_pw_dm_active{0};
std::atomic<uint32_t> g_pw_flex_active{0};
std::atomic<uint32_t> g_pw_log_count{0};
std::atomic<uintptr_t> g_pw_dm_min_addr{UINTPTR_MAX};
std::atomic<uintptr_t> g_pw_dm_max_addr{0};
std::atomic<uintptr_t> g_pw_flex_min_addr{UINTPTR_MAX};
std::atomic<uintptr_t> g_pw_flex_max_addr{0};
std::atomic<uintptr_t> g_pw_hint{0x9000000000ull}; // unused 64 GiB gap between backing (0x82..0x88G) and fastmem (0xa0G)
uint32_t g_pw_reserved = 0u;
PwSlot g_pw_table[kPwHashCap]{};

inline size_t MixPtrHash(uintptr_t page_idx) {
    uint64_t x = static_cast<uint64_t>(page_idx);
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ull;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebull;
    x ^= x >> 31;
    return static_cast<size_t>(x) & kPwHashMask;
}

inline size_t HashPwPtr(const void* ptr) {
    return MixPtrHash(reinterpret_cast<uintptr_t>(ptr) >> 14);
}

void LockPw() {
    uint32_t spins = 0u;
    while (g_pw_lock.exchange(1u, std::memory_order_acquire) != 0u) {
        if (++spins < 256u) {
            _mm_pause();
        } else {
            const struct timespec ts { 0, 50000 };
            nanosleep(&ts, nullptr);
            spins = 0u;
        }
    }
}

void UnlockPw() { g_pw_lock.store(0u, std::memory_order_release); }

void PublishPwSlot(void* user_ptr, size_t usable_bytes, int64_t single_phys, bool is_flex) {
    const uintptr_t addr = reinterpret_cast<uintptr_t>(user_ptr);
    LockPw();
    if (g_pw_reserved > 0u) --g_pw_reserved;
    size_t idx = HashPwPtr(user_ptr);
    while (g_pw_table[idx].user_ptr != nullptr) {
        idx = (idx + 1u) & kPwHashMask;
    }
    g_pw_table[idx] = PwSlot{user_ptr, usable_bytes, single_phys};
    if (is_flex) {
        if (addr < g_pw_flex_min_addr.load(std::memory_order_relaxed)) {
            g_pw_flex_min_addr.store(addr, std::memory_order_release);
        }
        if (addr > g_pw_flex_max_addr.load(std::memory_order_relaxed)) {
            g_pw_flex_max_addr.store(addr, std::memory_order_release);
        }
        g_pw_flex_active.fetch_add(1u, std::memory_order_release);
    } else {
        if (addr < g_pw_dm_min_addr.load(std::memory_order_relaxed)) {
            g_pw_dm_min_addr.store(addr, std::memory_order_release);
        }
        if (addr > g_pw_dm_max_addr.load(std::memory_order_relaxed)) {
            g_pw_dm_max_addr.store(addr, std::memory_order_release);
        }
        g_pw_dm_active.fetch_add(1u, std::memory_order_release);
    }
    g_pw_active.fetch_add(1u, std::memory_order_release);
    UnlockPw();
}

bool AllocDmChunk(int64_t dm_size, size_t len, bool upper_only, int64_t* out_phys) {
    int64_t phys = -1;
    if (upper_only) {
        if (dm_size <= kGpuDmReserve) return false;
        if (sceKernelAllocateDirectMemory(kGpuDmReserve, dm_size, len, kPageSize,
                                          PS5_KERNEL_DIRECT_TYPE_CPU, &phys) == 0 &&
            phys >= 0) {
            *out_phys = phys;
            return true;
        }
        return false;
    }
    if (sceKernelAllocateDirectMemory(0, dm_size, len, kPageSize,
                                      PS5_KERNEL_DIRECT_TYPE_CPU, &phys) == 0 &&
        phys >= 0) {
        *out_phys = phys;
        return true;
    }
    return false;
}

void* PwAlloc(size_t bytes, bool zero, bool allow_small = false, size_t min_align = kOsPageSize) {
    if (bytes == 0u || bytes > kMaxPiecewiseBytes) return nullptr;
    if (!allow_small && bytes < kMinPiecewiseBytes) return nullptr;
    size_t req_align = kOsPageSize;
    if (min_align > kOsPageSize) {
        if (min_align > kPageSize) return nullptr;
        while (req_align < min_align) req_align <<= 1u;
    }
    const bool small_oom = (bytes < kMinPiecewiseBytes);
    const size_t align_unit = small_oom ? kOsPageSize : kPageSize;
    const size_t payload_bytes = (bytes + (align_unit - 1u)) & ~(align_unit - 1u);
    if (payload_bytes < bytes) return nullptr;
    const size_t total_bytes = kPageSize + payload_bytes;
    if (total_bytes < payload_bytes) return nullptr;

    // Reserve capacity up front so we never allocate DM if the hash table is at its 50% cap.
    bool reserved = false;
    LockPw();
    if (static_cast<size_t>(g_pw_active.load(std::memory_order_relaxed)) + g_pw_reserved < kMaxPwSlots) {
        ++g_pw_reserved;
        reserved = true;
    }
    UnlockPw();
    if (!reserved) return nullptr;

    auto release_placeholder = [&]() {
        LockPw();
        if (g_pw_reserved > 0u) --g_pw_reserved;
        UnlockPw();
    };

    auto alloc_va_in_pw_range = [&](size_t map_bytes) -> void* {
        void* rva = reinterpret_cast<void*>(g_pw_hint.load(std::memory_order_relaxed));
        if (sceKernelReserveVirtualRange(&rva, map_bytes, 0, kPageSize) != 0 || rva == nullptr) {
            rva = nullptr;
            if (sceKernelReserveVirtualRange(&rva, map_bytes, 0, kPageSize) != 0 || rva == nullptr) {
                return nullptr;
            }
        } else {
            const uintptr_t next_h = reinterpret_cast<uintptr_t>(rva) + map_bytes;
            if (next_h >= 0x9000000000ull && next_h < 0x9f00000000ull) {
                g_pw_hint.store(next_h, std::memory_order_relaxed);
            } else {
                g_pw_hint.store(0x9000000000ull, std::memory_order_relaxed);
            }
        }
        return rva;
    };

    // Fast single-contiguous path for direct bypass (>= 512 KiB) and unfragmented DM:
    // zero 64 KiB header overhead, 1 DM alloc + 1 map, immediately unmapped & released on free().
    // For small emergency OOM fallbacks (< 256 KiB), skip fragmented DM first and serve directly
    // from anonymous flexible memory (16 KiB granularity) to avoid draining DM or failing on 1 MiB fragments.
    const int64_t dm_size = sceKernelGetDirectMemorySize();
    if (!small_oom) {
        int64_t single_phys = -1;
        if (AllocDmChunk(dm_size, payload_bytes, true, &single_phys) ||
            AllocDmChunk(dm_size, payload_bytes, false, &single_phys)) {
            void* sva = alloc_va_in_pw_range(payload_bytes);
            if (sva != nullptr) {
                void* mva = sva;
                if (sceKernelMapDirectMemory(&mva, payload_bytes,
                                             PS5_KERNEL_PROT_CPU_READ | PS5_KERNEL_PROT_CPU_WRITE,
                                             PS5_KERNEL_MAP_FIXED, single_phys, kPageSize) == 0) {
                    if (zero) std::memset(sva, 0, payload_bytes);
                    PublishPwSlot(sva, payload_bytes, single_phys, /*is_flex=*/false);
                    mariachii::platform::MemoryAccount::AddPoolBytes(
                        mariachii::platform::MemPool::HeapPw, static_cast<int64_t>(payload_bytes));
                    return sva;
                }
                sceKernelMunmap(sva, payload_bytes);
            }
            sceKernelReleaseDirectMemory(single_phys, payload_bytes);
        }
    }

    auto alloc_flex_anon = [&]() -> void* {
        // MAP_ANONYMOUS pages are already zero-filled and tracked via kFlexAnonMarker in PwSlot,
        // eliminating the 64 KiB dummy PwHeader page.
        if (req_align <= kOsPageSize) {
            void* fva = mmap(nullptr, payload_bytes, PROT_READ | PROT_WRITE,
                             MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            if (fva == MAP_FAILED || fva == nullptr) {
                return nullptr;
            }
            PublishPwSlot(fva, payload_bytes, kFlexAnonMarker, /*is_flex=*/true);
            return fva;
        }
        // Over-allocate and trim leading/trailing 16 KiB pages when alignment > 16 KiB
        // (e.g., memalign(32K/64K, ...)), preserving 16 KiB payload_bytes granularity.
        const size_t pad = req_align - kOsPageSize;
        if (pad > SIZE_MAX - payload_bytes) {
            return nullptr;
        }
        const size_t map_bytes = payload_bytes + pad;
        void* raw = mmap(nullptr, map_bytes, PROT_READ | PROT_WRITE,
                         MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (raw == MAP_FAILED || raw == nullptr) {
            return nullptr;
        }
        const uintptr_t base = reinterpret_cast<uintptr_t>(raw);
        const uintptr_t aligned = (base + (req_align - 1u)) & ~(req_align - 1u);
        if (aligned < base || aligned - base > pad) {
            (void)munmap(raw, map_bytes);
            return nullptr;
        }
        const size_t lead = static_cast<size_t>(aligned - base);
        const size_t trail = pad - lead;
        if (lead > 0u) (void)munmap(raw, lead);
        if (trail > 0u) (void)munmap(reinterpret_cast<void*>(aligned + payload_bytes), trail);
        void* fva = reinterpret_cast<void*>(aligned);
        PublishPwSlot(fva, payload_bytes, kFlexAnonMarker, /*is_flex=*/true);
        return fva;
    };

    if (small_oom) {
        void* fuser = alloc_flex_anon();
        if (fuser != nullptr) return fuser;
        // Flex pool exhausted too; fall through to 64 KiB DM single-chunk fallback if possible.
        const size_t dm_payload = (bytes + (kPageSize - 1u)) & ~(kPageSize - 1u);
        int64_t single_phys = -1;
        if (AllocDmChunk(dm_size, dm_payload, true, &single_phys) ||
            AllocDmChunk(dm_size, dm_payload, false, &single_phys)) {
            void* sva = alloc_va_in_pw_range(dm_payload);
            if (sva != nullptr) {
                void* mva = sva;
                if (sceKernelMapDirectMemory(&mva, dm_payload,
                                             PS5_KERNEL_PROT_CPU_READ | PS5_KERNEL_PROT_CPU_WRITE,
                                             PS5_KERNEL_MAP_FIXED, single_phys, kPageSize) == 0) {
                    if (zero) std::memset(sva, 0, dm_payload);
                    PublishPwSlot(sva, dm_payload, single_phys, /*is_flex=*/false);
                    mariachii::platform::MemoryAccount::AddPoolBytes(
                        mariachii::platform::MemPool::HeapPw, static_cast<int64_t>(dm_payload));
                    return sva;
                }
                sceKernelMunmap(sva, dm_payload);
            }
            sceKernelReleaseDirectMemory(single_phys, dm_payload);
        }
        release_placeholder();
        return nullptr;
    }

    int64_t hdr_phys = -1;
    if (!AllocDmChunk(dm_size, kPageSize, true, &hdr_phys) &&
        !AllocDmChunk(dm_size, kPageSize, false, &hdr_phys)) {
        void* fuser = alloc_flex_anon();
        if (fuser == nullptr) release_placeholder();
        return fuser;
    }

    void* va = alloc_va_in_pw_range(total_bytes);
    if (va == nullptr) {
        sceKernelReleaseDirectMemory(hdr_phys, kPageSize);
        release_placeholder();
        return nullptr;
    }

    void* hdr_va = va;
    if (sceKernelMapDirectMemory(&hdr_va, kPageSize,
                                 PS5_KERNEL_PROT_CPU_READ | PS5_KERNEL_PROT_CPU_WRITE,
                                 PS5_KERNEL_MAP_FIXED, hdr_phys, kPageSize) != 0) {
        sceKernelMunmap(va, total_bytes);
        sceKernelReleaseDirectMemory(hdr_phys, kPageSize);
        release_placeholder();
        return nullptr;
    }

    auto* hdr = static_cast<PwHeader*>(hdr_va);
    hdr->hdr_phys = hdr_phys;
    hdr->payload_bytes = payload_bytes;
    hdr->count = 0u;
    hdr->pad = 0u;

    static constexpr size_t kChunkSizes[] = {
        8u * 1024u * 1024u,
        4u * 1024u * 1024u,
        2u * 1024u * 1024u,
        1u * 1024u * 1024u,
        512u * 1024u,
        256u * 1024u,
        64u * 1024u,
    };
    size_t max_upper_idx = 0u;
    size_t max_any_idx = 0u;
    auto* base_u8 = static_cast<uint8_t*>(va);
    size_t off = 0u;
    bool ok = true;
    while (off < payload_bytes) {
        if (hdr->count >= kMaxPieces) {
            ok = false;
            break;
        }
        const size_t rem = payload_bytes - off;
        int64_t cphys = -1;
        size_t clen = 0u;
        // Prefer >= 2 MiB upper CPU DM, then >= 2 MiB anywhere, then sub-2 MiB upper, then anywhere.
        for (size_t i = max_upper_idx; i < 3u; ++i) {
            if (kChunkSizes[i] > rem) continue;
            if (AllocDmChunk(dm_size, kChunkSizes[i], true, &cphys)) {
                clen = kChunkSizes[i];
                break;
            }
            max_upper_idx = i + 1u;
        }
        if (clen == 0u) {
            for (size_t i = max_any_idx; i < 3u; ++i) {
                if (kChunkSizes[i] > rem) continue;
                if (AllocDmChunk(dm_size, kChunkSizes[i], false, &cphys)) {
                    clen = kChunkSizes[i];
                    break;
                }
                max_any_idx = i + 1u;
            }
        }
        if (clen == 0u) {
            for (size_t i = (max_upper_idx > 3u ? max_upper_idx : 3u); i < sizeof(kChunkSizes) / sizeof(size_t); ++i) {
                if (kChunkSizes[i] > rem) continue;
                if (AllocDmChunk(dm_size, kChunkSizes[i], true, &cphys)) {
                    clen = kChunkSizes[i];
                    break;
                }
                max_upper_idx = i + 1u;
            }
        }
        if (clen == 0u) {
            for (size_t i = (max_any_idx > 3u ? max_any_idx : 3u); i < sizeof(kChunkSizes) / sizeof(size_t); ++i) {
                if (kChunkSizes[i] > rem) continue;
                if (AllocDmChunk(dm_size, kChunkSizes[i], false, &cphys)) {
                    clen = kChunkSizes[i];
                    break;
                }
                max_any_idx = i + 1u;
            }
        }
        if (clen == 0u) {
            ok = false;
            break;
        }
        void* pva = base_u8 + kPageSize + off;
        if (sceKernelMapDirectMemory(&pva, clen,
                                     PS5_KERNEL_PROT_CPU_READ | PS5_KERNEL_PROT_CPU_WRITE,
                                     PS5_KERNEL_MAP_FIXED, cphys, kPageSize) != 0) {
            sceKernelReleaseDirectMemory(cphys, clen);
            ok = false;
            break;
        }
        hdr->pieces[hdr->count++] = {cphys, clen};
        off += clen;
    }

    if (!ok) {
        const uint32_t cnt = hdr->count;
        sceKernelMunmap(base_u8 + kPageSize, payload_bytes);
        for (uint32_t i = 0; i < cnt; ++i) {
            sceKernelReleaseDirectMemory(hdr->pieces[i].phys, hdr->pieces[i].len);
        }
        sceKernelMunmap(va, kPageSize);
        sceKernelReleaseDirectMemory(hdr_phys, kPageSize);
        void* fuser = alloc_flex_anon();
        if (fuser == nullptr) release_placeholder();
        return fuser;
    }

    void* user_ptr = base_u8 + kPageSize;
    if (zero) {
        std::memset(user_ptr, 0, payload_bytes);
    }
    const uint32_t piece_cnt = hdr->count;

    PublishPwSlot(user_ptr, payload_bytes, -1, /*is_flex=*/false);
    mariachii::platform::MemoryAccount::AddPoolBytes(
        mariachii::platform::MemPool::HeapPw, static_cast<int64_t>(total_bytes));

    if (g_pw_log_count.fetch_add(1u, std::memory_order_relaxed) < 16u) {
        struct ps5_memory_stats ms {};
        const bool have_ms = ps5_memory_query(&ms);
        mariachii::platform::Log(
            "heap_pw: alloc %.2f MiB in %u pieces (dm_free=%llu MiB largest=%llu MiB)",
            static_cast<double>(payload_bytes) / (1024.0 * 1024.0), piece_cnt,
            have_ms ? static_cast<unsigned long long>(ms.free_bytes >> 20) : 0ull,
            have_ms ? static_cast<unsigned long long>(ms.largest_bytes >> 20) : 0ull);
    }
    return user_ptr;
}

inline bool MightBePwPtr(const void* ptr) {
    if (ptr == nullptr) return false;
    const uintptr_t u = reinterpret_cast<uintptr_t>(ptr);
    // Direct Memory fallback pointers are 64 KiB-aligned, whereas anonymous mmap
    // flexible-memory fallbacks are aligned to PS5's 16 KiB OS page size.
    if ((u & (kOsPageSize - 1u)) != 0u) return false;
    if (g_pw_active.load(std::memory_order_acquire) == 0u) return false;
    if ((u & (kPageSize - 1u)) == 0u &&
        g_pw_dm_active.load(std::memory_order_acquire) != 0u &&
        u >= g_pw_dm_min_addr.load(std::memory_order_acquire) &&
        u <= g_pw_dm_max_addr.load(std::memory_order_acquire)) {
        return true;
    }
    return g_pw_flex_active.load(std::memory_order_acquire) != 0u &&
           u >= g_pw_flex_min_addr.load(std::memory_order_acquire) &&
           u <= g_pw_flex_max_addr.load(std::memory_order_acquire);
}

bool PwLookup(const void* ptr, size_t* out_usable) {
    if (!MightBePwPtr(ptr)) return false;
    bool found = false;
    LockPw();
    size_t idx = HashPwPtr(ptr);
    while (g_pw_table[idx].user_ptr != nullptr) {
        if (g_pw_table[idx].user_ptr == ptr) {
            if (out_usable != nullptr) *out_usable = g_pw_table[idx].usable_bytes;
            found = true;
            break;
        }
        idx = (idx + 1u) & kPwHashMask;
    }
    UnlockPw();
    return found;
}

bool PwFree(void* ptr) {
    if (!MightBePwPtr(ptr)) return false;
    size_t payload_bytes = 0u;
    int64_t single_phys = -1;
    LockPw();
    size_t idx = HashPwPtr(ptr);
    while (g_pw_table[idx].user_ptr != nullptr) {
        if (g_pw_table[idx].user_ptr == ptr) {
            payload_bytes = g_pw_table[idx].usable_bytes;
            single_phys = g_pw_table[idx].single_phys;

            // Tombstone-free backward-shift deletion to preserve O(1) probe chains.
            size_t hole = idx;
            size_t scan = (hole + 1u) & kPwHashMask;
            while (g_pw_table[scan].user_ptr != nullptr) {
                const size_t home = HashPwPtr(g_pw_table[scan].user_ptr);
                if (((hole - home) & kPwHashMask) < ((scan - home) & kPwHashMask)) {
                    g_pw_table[hole] = g_pw_table[scan];
                    hole = scan;
                }
                scan = (scan + 1u) & kPwHashMask;
            }
            g_pw_table[hole] = PwSlot{};

            if (single_phys == kFlexAnonMarker) {
                if (g_pw_flex_active.fetch_sub(1u, std::memory_order_acq_rel) == 1u) {
                    g_pw_flex_min_addr.store(UINTPTR_MAX, std::memory_order_release);
                    g_pw_flex_max_addr.store(0u, std::memory_order_release);
                }
            } else {
                if (g_pw_dm_active.fetch_sub(1u, std::memory_order_acq_rel) == 1u) {
                    g_pw_dm_min_addr.store(UINTPTR_MAX, std::memory_order_release);
                    g_pw_dm_max_addr.store(0u, std::memory_order_release);
                }
            }
            g_pw_active.fetch_sub(1u, std::memory_order_acq_rel);
            break;
        }
        idx = (idx + 1u) & kPwHashMask;
    }
    UnlockPw();
    if (payload_bytes == 0u) return false;

    if (single_phys == kFlexAnonMarker) {
        munmap(ptr, payload_bytes);
        return true;
    }
    if (single_phys >= 0) {
        sceKernelMunmap(ptr, payload_bytes);
        sceKernelReleaseDirectMemory(single_phys, payload_bytes);
        mariachii::platform::MemoryAccount::AddPoolBytes(
            mariachii::platform::MemPool::HeapPw, -static_cast<int64_t>(payload_bytes));
        return true;
    }

    auto* hdr_u8 = static_cast<uint8_t*>(ptr) - kPageSize;
    auto* hdr = reinterpret_cast<PwHeader*>(hdr_u8);
    const int64_t hdr_phys = hdr->hdr_phys;
    const uint32_t cnt = hdr->count;
    // Unmap payload first while header page stays readable, release payload DM, then unmap/release header.
    sceKernelMunmap(ptr, payload_bytes);
    for (uint32_t i = 0; i < cnt; ++i) {
        sceKernelReleaseDirectMemory(hdr->pieces[i].phys, hdr->pieces[i].len);
    }
    sceKernelMunmap(hdr_u8, kPageSize);
    sceKernelReleaseDirectMemory(hdr_phys, kPageSize);
    mariachii::platform::MemoryAccount::AddPoolBytes(
        mariachii::platform::MemPool::HeapPw, -static_cast<int64_t>(kPageSize + payload_bytes));
    return true;
}

struct RadvLinearOpts {
    unsigned min_buffer_size;
};

} // namespace

extern "C" {

void* __real_linear_context_with_opts(void* ralloc_ctx, const RadvLinearOpts* opts);
void* __wrap_linear_context_with_opts(void* ralloc_ctx, const RadvLinearOpts* opts) {
    if (opts != nullptr && opts->min_buffer_size > kMaxRadvLinearSlab) {
        const RadvLinearOpts capped{kMaxRadvLinearSlab};
        return __real_linear_context_with_opts(ralloc_ctx, &capped);
    }
    return __real_linear_context_with_opts(ralloc_ctx, opts);
}

void* __real_ps5_heap_malloc(size_t bytes);
void* __real_ps5_heap_calloc(size_t count, size_t bytes);
void* __real_ps5_heap_memalign(size_t alignment, size_t bytes);
void* __real_ps5_heap_realloc(void* pointer, size_t bytes);
void __real_ps5_heap_free(void* pointer);
size_t __real_ps5_heap_usable_size(const void* pointer);
bool __real_ps5_heap_owns(const void* pointer);

void* __wrap_ps5_heap_malloc(size_t bytes) {
    if (bytes >= kDirectBypassBytes && bytes <= kMaxPiecewiseBytes) {
        void* dp = PwAlloc(bytes, false);
        if (dp != nullptr) return dp;
    }
    void* p = __real_ps5_heap_malloc(bytes);
    if (p != nullptr || bytes == 0u) return p;
    ps5_heap_trim();
    p = __real_ps5_heap_malloc(bytes);
    if (p != nullptr) return p;
    return PwAlloc(bytes, false, /*allow_small=*/true);
}

void* __wrap_ps5_heap_calloc(size_t count, size_t bytes) {
    if (count > 0u && bytes > 0u && count <= SIZE_MAX / bytes) {
        const size_t total = count * bytes;
        if (total >= kDirectBypassBytes && total <= kMaxPiecewiseBytes) {
            void* dp = PwAlloc(total, true);
            if (dp != nullptr) return dp;
        }
    }
    void* p = __real_ps5_heap_calloc(count, bytes);
    if (p != nullptr || count == 0u || bytes == 0u) return p;
    if (count > SIZE_MAX / bytes) return nullptr;
    const size_t total = count * bytes;
    ps5_heap_trim();
    p = __real_ps5_heap_calloc(count, bytes);
    if (p != nullptr) return p;
    return PwAlloc(total, true, /*allow_small=*/true);
}

void* __wrap_ps5_heap_memalign(size_t alignment, size_t bytes) {
    if (bytes >= kDirectBypassBytes && bytes <= kMaxPiecewiseBytes && alignment <= kPageSize) {
        void* dp = PwAlloc(bytes, false, /*allow_small=*/false, alignment);
        if (dp != nullptr) return dp;
    }
    void* p = __real_ps5_heap_memalign(alignment, bytes);
    if (p != nullptr || bytes == 0u || alignment > kPageSize) return p;
    ps5_heap_trim();
    p = __real_ps5_heap_memalign(alignment, bytes);
    if (p != nullptr) return p;
    return PwAlloc(bytes, false, /*allow_small=*/true, alignment);
}

void* __wrap_ps5_heap_realloc(void* pointer, size_t bytes) {
    if (pointer == nullptr) return __wrap_ps5_heap_malloc(bytes);
    size_t old_pw_sz = 0u;
    if (PwLookup(pointer, &old_pw_sz)) {
        if (bytes == 0u) {
            PwFree(pointer);
            return nullptr;
        }
        if (bytes <= old_pw_sz && (bytes >= old_pw_sz / 2u || bytes >= kDirectBypassBytes / 2u)) {
            return pointer;
        }
        void* np = __wrap_ps5_heap_malloc(bytes);
        if (np == nullptr) return nullptr;
        const size_t copy_n = (old_pw_sz < bytes) ? old_pw_sz : bytes;
        if (copy_n > 0u) std::memcpy(np, pointer, copy_n);
        PwFree(pointer);
        return np;
    }
    if (bytes >= kDirectBypassBytes && bytes <= kMaxPiecewiseBytes && __real_ps5_heap_owns(pointer)) {
        const size_t old_sz = __real_ps5_heap_usable_size(pointer);
        void* np = PwAlloc(bytes, false);
        if (np != nullptr) {
            const size_t copy_n = (old_sz < bytes) ? old_sz : bytes;
            if (copy_n > 0u) std::memcpy(np, pointer, copy_n);
            __real_ps5_heap_free(pointer);
            return np;
        }
    }
    void* p = __real_ps5_heap_realloc(pointer, bytes);
    if (p != nullptr || bytes == 0u) return p;
    ps5_heap_trim();
    p = __real_ps5_heap_realloc(pointer, bytes);
    if (p != nullptr) return p;
    if (!__real_ps5_heap_owns(pointer)) return nullptr;
    const size_t old_sz = __real_ps5_heap_usable_size(pointer);
    void* np = PwAlloc(bytes, false, /*allow_small=*/true);
    if (np == nullptr) return nullptr;
    const size_t copy_n = (old_sz < bytes) ? old_sz : bytes;
    if (copy_n > 0u) std::memcpy(np, pointer, copy_n);
    __real_ps5_heap_free(pointer);
    return np;
}

void __wrap_ps5_heap_free(void* pointer) {
    if (PwFree(pointer)) return;
    __real_ps5_heap_free(pointer);
}

size_t __wrap_ps5_heap_usable_size(const void* pointer) {
    size_t usable = 0u;
    if (PwLookup(pointer, &usable)) return usable;
    return __real_ps5_heap_usable_size(pointer);
}

bool __wrap_ps5_heap_owns(const void* pointer) {
    if (PwLookup(pointer, nullptr)) return true;
    return __real_ps5_heap_owns(pointer);
}

} // extern "C"
