// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include <cstddef>
#include <cstdint>
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#else
#include <atomic>
#endif

namespace mariachii::platform {

// Flushes every 64-byte cache line overlapping [ptr, ptr + bytes) and orders stores with mfence.
// Safe no-op when ptr == nullptr or bytes == 0. Zero thread_local usage.
inline void FlushCacheRange(const void* ptr, size_t bytes) noexcept {
    if (ptr == nullptr || bytes == 0u) return;
#if defined(__x86_64__) || defined(_M_X64)
    constexpr uintptr_t kCacheLineBytes = 64u;
    constexpr uintptr_t kCacheLineMask = kCacheLineBytes - 1u;
    const uintptr_t start = reinterpret_cast<uintptr_t>(ptr);
    const uintptr_t first_line = start & ~kCacheLineMask;
    const uintptr_t last_byte =
        (bytes - 1u <= UINTPTR_MAX - start) ? (start + (bytes - 1u)) : UINTPTR_MAX;
    const uintptr_t last_line = last_byte & ~kCacheLineMask;
    for (uintptr_t addr = first_line;; addr += kCacheLineBytes) {
#ifdef __CLFLUSHOPT__
        _mm_clflushopt(reinterpret_cast<void*>(addr));
#else
        _mm_clflush(reinterpret_cast<void*>(addr));
#endif
        if (addr == last_line) break;
    }
    _mm_mfence();
#else
    std::atomic_thread_fence(std::memory_order_seq_cst);
#endif
}

// Verifies AVX2 memcmp correctness across alignments/sizes and reports throughput.
bool FastMemSelfCheck();

} // namespace mariachii::platform
