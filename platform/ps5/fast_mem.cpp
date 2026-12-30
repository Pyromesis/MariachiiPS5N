// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "fast_mem.h"
#include "log.h"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <immintrin.h>

extern "C" {

__attribute__((visibility("hidden")))
int mariachii_avx2_memcmp(const void* lhs, const void* rhs, size_t n) {
    const auto* a = static_cast<const uint8_t*>(lhs);
    const auto* b = static_cast<const uint8_t*>(rhs);
    if (n == 0 || a == b) {
        return 0;
    }

    size_t i = 0;
    if (n >= 32) {
        if (n >= 128) {
            for (; i + 128 <= n; i += 128) {
                const __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i));
                const __m256i b0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i));
                const __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i + 32));
                const __m256i b1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i + 32));
                const __m256i a2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i + 64));
                const __m256i b2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i + 64));
                const __m256i a3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i + 96));
                const __m256i b3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i + 96));
                const __m256i c0 = _mm256_cmpeq_epi8(a0, b0);
                const __m256i c1 = _mm256_cmpeq_epi8(a1, b1);
                const __m256i c2 = _mm256_cmpeq_epi8(a2, b2);
                const __m256i c3 = _mm256_cmpeq_epi8(a3, b3);
                const __m256i all_eq =
                    _mm256_and_si256(_mm256_and_si256(c0, c1), _mm256_and_si256(c2, c3));
                if (static_cast<uint32_t>(_mm256_movemask_epi8(all_eq)) != 0xffffffffu) {
                    uint32_t eq = static_cast<uint32_t>(_mm256_movemask_epi8(c0));
                    if (eq != 0xffffffffu) {
                        const unsigned diff = static_cast<unsigned>(__builtin_ctz(~eq));
                        return static_cast<int>(a[i + diff]) - static_cast<int>(b[i + diff]);
                    }
                    eq = static_cast<uint32_t>(_mm256_movemask_epi8(c1));
                    if (eq != 0xffffffffu) {
                        const unsigned diff = static_cast<unsigned>(__builtin_ctz(~eq));
                        return static_cast<int>(a[i + 32 + diff]) - static_cast<int>(b[i + 32 + diff]);
                    }
                    eq = static_cast<uint32_t>(_mm256_movemask_epi8(c2));
                    if (eq != 0xffffffffu) {
                        const unsigned diff = static_cast<unsigned>(__builtin_ctz(~eq));
                        return static_cast<int>(a[i + 64 + diff]) - static_cast<int>(b[i + 64 + diff]);
                    }
                    eq = static_cast<uint32_t>(_mm256_movemask_epi8(c3));
                    const unsigned diff = static_cast<unsigned>(__builtin_ctz(~eq));
                    return static_cast<int>(a[i + 96 + diff]) - static_cast<int>(b[i + 96 + diff]);
                }
            }
        }
        for (; i + 32 <= n; i += 32) {
            const __m256i va = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i));
            const __m256i vb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i));
            const uint32_t eq = static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpeq_epi8(va, vb)));
            if (eq != 0xffffffffu) {
                const unsigned diff = static_cast<unsigned>(__builtin_ctz(~eq));
                return static_cast<int>(a[i + diff]) - static_cast<int>(b[i + diff]);
            }
        }
        if (i < n) {
            const size_t tail = n - 32;
            const __m256i va = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + tail));
            const __m256i vb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + tail));
            const uint32_t eq = static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpeq_epi8(va, vb)));
            if (eq != 0xffffffffu) {
                const unsigned diff = static_cast<unsigned>(__builtin_ctz(~eq));
                return static_cast<int>(a[tail + diff]) - static_cast<int>(b[tail + diff]);
            }
        }
        return 0;
    }

    if (n >= 16) {
        const __m128i va = _mm_loadu_si128(reinterpret_cast<const __m128i*>(a));
        const __m128i vb = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b));
        const uint32_t eq = static_cast<uint32_t>(_mm_movemask_epi8(_mm_cmpeq_epi8(va, vb))) & 0xffffu;
        if (eq != 0xffffu) {
            const unsigned diff = static_cast<unsigned>(__builtin_ctz(~eq));
            return static_cast<int>(a[diff]) - static_cast<int>(b[diff]);
        }
        if (n > 16) {
            const size_t tail = n - 16;
            const __m128i vat = _mm_loadu_si128(reinterpret_cast<const __m128i*>(a + tail));
            const __m128i vbt = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + tail));
            const uint32_t eqt = static_cast<uint32_t>(_mm_movemask_epi8(_mm_cmpeq_epi8(vat, vbt))) & 0xffffu;
            if (eqt != 0xffffu) {
                const unsigned diff = static_cast<unsigned>(__builtin_ctz(~eqt));
                return static_cast<int>(a[tail + diff]) - static_cast<int>(b[tail + diff]);
            }
        }
        return 0;
    }

    for (; i + 8 <= n; i += 8) {
        uint64_t va, vb;
        std::memcpy(&va, a + i, 8);
        std::memcpy(&vb, b + i, 8);
        if (va != vb) {
            const unsigned diff = static_cast<unsigned>(__builtin_ctzll(va ^ vb)) >> 3;
            return static_cast<int>(a[i + diff]) - static_cast<int>(b[i + diff]);
        }
    }
    for (; i < n; ++i) {
        if (a[i] != b[i]) {
            return static_cast<int>(a[i]) - static_cast<int>(b[i]);
        }
    }
    return 0;
}

__asm__(
    ".globl memcmp\n"
    ".hidden memcmp\n"
    ".set memcmp, mariachii_avx2_memcmp\n"
    ".globl bcmp\n"
    ".hidden bcmp\n"
    ".set bcmp, mariachii_avx2_memcmp\n");

} // extern "C"

namespace mariachii::platform {

bool FastMemSelfCheck() {
    alignas(64) static uint8_t buf_a[4096];
    alignas(64) static uint8_t buf_b[4096];
    for (size_t i = 0; i < sizeof(buf_a); ++i) {
        buf_a[i] = static_cast<uint8_t>((i * 73u + 19u) & 0xffu);
        buf_b[i] = buf_a[i];
    }

    bool ok = true;
    // Test FlushCacheRange across null, zero, single-line, and cross-cache-line unaligned ranges
    FlushCacheRange(nullptr, 0);
    FlushCacheRange(buf_a, 0);
    FlushCacheRange(buf_a + 1, 63);
    FlushCacheRange(buf_a + 63, 2);
    FlushCacheRange(buf_a + 13, 256);

    // Test sizes across scalar (<16), SSE2 (16..31), AVX2 (32..127), and 4x32B AVX2 (>=128)
    constexpr size_t kSizes[] = {
        0, 1, 7, 8, 15,
        16, 17, 23, 24, 31,
        32, 33, 63, 64, 65, 95, 96, 127,
        128, 129, 160, 255, 256, 257, 511, 4096};
    for (size_t sz : kSizes) {
        if (mariachii_avx2_memcmp(buf_a, buf_b, sz) != 0) ok = false;
        if (sz > 0) {
            const size_t positions[] = {0u, sz / 2u, sz - 1u};
            for (size_t pos : positions) {
                buf_b[pos] ^= 1u;
                const int expected = static_cast<int>(buf_a[pos]) - static_cast<int>(buf_b[pos]);
                const int got = mariachii_avx2_memcmp(buf_a, buf_b, sz);
                if (got != expected) ok = false;
                buf_b[pos] = buf_a[pos];
            }
        }
    }

    // Unaligned pointer offsets across all tiers + unsigned >0x7F ordering
    for (size_t off_a = 1; off_a <= 3; ++off_a) {
        for (size_t off_b = 1; off_b <= 5; off_b += 2) {
            std::memcpy(buf_b + off_b, buf_a + off_a, 270);
            for (size_t sz : {16u, 31u, 32u, 65u, 128u, 193u, 260u}) {
                if (mariachii_avx2_memcmp(buf_a + off_a, buf_b + off_b, sz) != 0) ok = false;
                const size_t pos = sz - 1u;
                const uint8_t orig_a = buf_a[off_a + pos];
                const uint8_t orig_b = buf_b[off_b + pos];
                buf_a[off_a + pos] = 0x80u;
                buf_b[off_b + pos] = 0x7Fu;
                if (mariachii_avx2_memcmp(buf_a + off_a, buf_b + off_b, sz) <= 0) ok = false;
                buf_a[off_a + pos] = 0x7Fu;
                buf_b[off_b + pos] = 0x80u;
                if (mariachii_avx2_memcmp(buf_a + off_a, buf_b + off_b, sz) >= 0) ok = false;
                buf_a[off_a + pos] = 0xFFu;
                buf_b[off_b + pos] = 0x01u;
                if (mariachii_avx2_memcmp(buf_a + off_a, buf_b + off_b, sz) <= 0) ok = false;
                buf_a[off_a + pos] = orig_a;
                buf_b[off_b + pos] = orig_b;
            }
            std::memcpy(buf_b, buf_a, sizeof(buf_a));
        }
    }

    // Throughput benchmark on 4 KiB
    constexpr int kIters = 100'000;
    volatile int sink = 0;
    const uint64_t t0 = NowNs();
    for (int i = 0; i < kIters; ++i) {
        sink = sink + mariachii_avx2_memcmp(buf_a, buf_b, 4096);
    }
    const uint64_t t1 = NowNs();
    if (sink != 0) ok = false;
    const double gbps = (static_cast<double>(kIters) * 4096.0) / static_cast<double>(t1 - t0);
    Log("fast_mem: %s | 4 KiB AVX2 memcmp = %.2f GB/s (%.1f ns/4KiB)",
        ok ? "PASS" : "FAIL", gbps, static_cast<double>(t1 - t0) / kIters);
    return ok;
}

} // namespace mariachii::platform
