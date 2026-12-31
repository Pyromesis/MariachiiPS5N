// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only


#pragma once

#include "memory/guest_memory.h"
#include "memory/idle_page.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <immintrin.h>
#include <pthread.h>

extern "C" int sceKernelUsleep(uint32_t microseconds);
extern "C" int scePthreadSetprio(pthread_t thread, int prio);
extern "C" int scePthreadSetaffinity(pthread_t thread, uint64_t mask);

namespace mariachii::memory {

inline void UpdateMax(std::atomic<uint64_t>& target, uint64_t val) {
    uint64_t cur = target.load(std::memory_order_relaxed);
    while (val > cur && !target.compare_exchange_weak(cur, val, std::memory_order_relaxed)) {
    }
}


// Async-signal-safe static PageCodec::DecoderContext scratch pool for SIGSEGV unpacking
// (zero malloc/free inside signal handler!).
// Slot kPrefetchScratchSlot is reserved exclusively for low-priority background prefetch (prio 725)
// so it can never cause priority inversion or starve SIGSEGV/demand fault handlers on slots 0..kFaultScratchSlots-1.
constexpr size_t kFaultScratchSlots = 8u;
constexpr size_t kPrefetchScratchSlot = kFaultScratchSlots;
struct FaultDecompScratch {
    std::atomic<bool> busy{false};
    PageCodec::DecoderContext codec_ctx{};
    alignas(64) uint8_t gathered[PackedSlab::kMaxPayload];

    // The format follows the slot through slab compaction and emergency
    // spill. Swap is session-private and never used to identify a codec.
    size_t Restore(bool idle, void* dst, const uint8_t* source, uint32_t bytes) {
        static_assert(IdlePage::kBytes == kUnitSize);
        static_assert(PageCodec::kPageSize == kUnitSize);
        if (!source || bytes == 0u) return 0;
        if (idle) {
            // Even fragmented or spilled data fits below the scratch tail.
            static_assert(IdlePage::kLimit + IdlePage::kMaskBytes <= sizeof(gathered));
            return IdlePage::Load(source, bytes, static_cast<uint8_t*>(dst), gathered + IdlePage::kLimit)
                ? kUnitSize : 0;
        }
        if (PageCodec::HasValidMagic(source, bytes)) {
            return PageCodec::DecodePage(source, bytes, static_cast<uint8_t*>(dst), kUnitSize, &codec_ctx)
                ? kUnitSize : 0;
        }
        return codec_ctx.ZstdDecompress(dst, kUnitSize, source, bytes);
    }
};


namespace detail {

bool InstallFaultSignals(GuestMemory* mem);
void UninstallFaultSignals();

} // namespace detail

FaultDecompScratch* ClaimDecompScratch(bool is_prefetch = false);

inline bool IsAllZero64K(const uint8_t* ptr) {
    const auto* w = reinterpret_cast<const uint64_t*>(ptr);
    for (size_t i = 0; i < kUnitSize / 8; ++i) {
        if (w[i] != 0ull) return false;
    }
    return true;
}

inline void CopyColdSourceToSnapshot(uint8_t* dst, const uint8_t* src) {
#if defined(__x86_64__) || defined(_M_X64)
    for (size_t off = 0u; off < kUnitSize; off += 256u) {
        if (off + 512u < kUnitSize) {
            _mm_prefetch(reinterpret_cast<const char*>(src + off + 512u), _MM_HINT_NTA);
            _mm_prefetch(reinterpret_cast<const char*>(src + off + 576u), _MM_HINT_NTA);
            _mm_prefetch(reinterpret_cast<const char*>(src + off + 640u), _MM_HINT_NTA);
            _mm_prefetch(reinterpret_cast<const char*>(src + off + 704u), _MM_HINT_NTA);
        }
        std::memcpy(dst + off, src + off, 256u);
    }
#else
    std::memcpy(dst, src, kUnitSize);
#endif
}


// Bounded, best-effort coverage. Collisions discard evidence, never guest bytes.
// Only incomplete reads use the carry buffer. No guest pointer survives the call.
struct GuestMemory::CleanRoFragment {
    std::atomic_flag busy = ATOMIC_FLAG_INIT;
    std::atomic<uint64_t> writes{0};
    uint64_t last_write = 0, tag = 0;
    size_t unit = kTotalUnits, next = 0;
    PageCodec::Digest128Stream digest{};

    void Append(const uint8_t* data, size_t n) {
        next += n;
        digest.Update(data, n);
    }
};


// A disk block is immutable until its owning packed slot is retired. Speculative reads
// never take unit locks. The generation tags prevent reuse of a retired block from
// publishing stale data even when an adjacent pread overlaps a later pwrite.
struct GuestMemory::SwapCache {
    static constexpr size_t kLines = 256;
    static constexpr size_t kRun = 8;
    static constexpr size_t kBuffers = 4;
    static constexpr size_t kBytes = (kLines + kRun * kBuffers) * kUnitSize;
    static constexpr uint64_t kOwnerMask = (1ull << 20) - 1;
    static constexpr uint64_t kCompOwnerBit = 1ull << 19;
    static constexpr uint64_t kCompOwner = kOwnerMask;
    static_assert(kTotalUnits < kCompOwnerBit);
    struct Line {
        std::atomic_flag busy = ATOMIC_FLAG_INIT;
        uint64_t tag = 0;
        bool speculative = false;
    };
    Line lines[kLines]{};
    std::atomic_flag buffers[kBuffers]{};
    std::atomic<uint64_t> tags[kMaxSwapBlocks]{};
    // Packer-only hints. Never retain a block in the free bitmap. Any intervening
    // write attempt, including a short write, invalidates the previous identity.
    struct Retired { uint64_t tag = 0; uint16_t block = 0; };
    Retired retired[kLines]{};
    uint16_t by_owner[kLines]{};
    std::atomic<uint32_t> pending{0}; // latest hint only, block index + 1
    std::atomic<uint64_t> generation{0};
    std::atomic<uint32_t> comp_run_id{0};
    uint8_t* data = nullptr;
};


} // namespace mariachii::memory
