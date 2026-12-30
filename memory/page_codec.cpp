// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "memory/page_codec.h"

#define ZSTD_STATIC_LINKING_ONLY
#include <zstd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdlib>
#include <cstring>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#ifdef __AVX2__
#define MPC_TARGET_AVX2
#else
#define MPC_TARGET_AVX2 __attribute__((target("avx2,popcnt,sse4.2")))
#endif
#ifdef __SSE4_2__
#define MPC_TARGET_SSE42
#else
#define MPC_TARGET_SSE42 __attribute__((target("sse4.2")))
#endif
#endif

namespace mariachii::memory {

namespace {

inline bool CpuHasAvx2() {
#if defined(__AVX2__)
    return true;
#elif defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    static std::atomic<uint8_t> cached{0};
    uint8_t v = cached.load(std::memory_order_relaxed);
    if (v == 0) {
        __builtin_cpu_init();
        v = (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("popcnt") &&
             __builtin_cpu_supports("sse4.2"))
                ? 2u
                : 1u;
        cached.store(v, std::memory_order_relaxed);
    }
    return v == 2u;
#else
    return false;
#endif
}

inline bool CpuHasSse42() {
#if defined(__SSE4_2__)
    return true;
#elif defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    static std::atomic<uint8_t> cached{0};
    uint8_t v = cached.load(std::memory_order_relaxed);
    if (v == 0) {
        __builtin_cpu_init();
        v = __builtin_cpu_supports("sse4.2") ? 2u : 1u;
        cached.store(v, std::memory_order_relaxed);
    }
    return v == 2u;
#else
    return false;
#endif
}

inline uint32_t ReadU32LE(const uint8_t* p) {
    uint32_t v;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

inline uint64_t ReadU64LE(const uint8_t* p) {
    uint64_t v;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

inline void WriteU16LE(uint8_t* p, uint16_t v) {
    std::memcpy(p, &v, sizeof(v));
}

inline void WriteU32LE(uint8_t* p, uint32_t v) {
    std::memcpy(p, &v, sizeof(v));
}

inline void WriteU64LE(uint8_t* p, uint64_t v) {
    std::memcpy(p, &v, sizeof(v));
}

inline uint32_t Popcnt64Scalar(uint64_t x) {
#if defined(__GNUC__) || defined(__clang__)
    return static_cast<uint32_t>(__builtin_popcountll(x));
#else
    x -= (x >> 1) & 0x5555555555555555ull;
    x = (x & 0x3333333333333333ull) + ((x >> 2) & 0x3333333333333333ull);
    x = (x + (x >> 4)) & 0x0F0F0F0F0F0F0F0Full;
    return static_cast<uint32_t>((x * 0x0101010101010101ull) >> 56);
#endif
}

inline uint32_t Ctz64Scalar(uint64_t x) {
#if defined(__GNUC__) || defined(__clang__)
    return static_cast<uint32_t>(__builtin_ctzll(x));
#else
    uint32_t n = 0;
    while ((x & 1ull) == 0ull) {
        x >>= 1;
        ++n;
    }
    return n;
#endif
}

// ============================================================================
// CRC32C (Castagnoli 0x82F63B78) — Scalar + SSE4.2
// ============================================================================

constexpr std::array<uint32_t, 256> kCrc32cTable = [] {
    std::array<uint32_t, 256> t{};
    for (uint32_t i = 0; i < 256u; ++i) {
        uint32_t c = i;
        for (int b = 0; b < 8; ++b) {
            c = (c & 1u) ? ((c >> 1) ^ 0x82F63B78u) : (c >> 1);
        }
        t[i] = c;
    }
    return t;
}();

uint32_t Crc32cScalar(uint32_t crc, const uint8_t* data, size_t len) {
    for (size_t i = 0; i < len; ++i) {
        crc = (crc >> 8) ^ kCrc32cTable[(crc ^ data[i]) & 0xFFu];
    }
    return crc;
}

#if defined(__x86_64__) || defined(_M_X64)
MPC_TARGET_SSE42 uint32_t Crc32cSse42(uint32_t crc, const uint8_t* data, size_t len) {
    uint64_t c = crc;
    size_t i = 0;
    while (i + 8u <= len) {
        c = _mm_crc32_u64(c, ReadU64LE(data + i));
        i += 8u;
    }
    crc = static_cast<uint32_t>(c);
    while (i < len) {
        crc = _mm_crc32_u8(crc, data[i]);
        ++i;
    }
    return crc;
}
#endif

uint32_t Crc32cUpdate(uint32_t crc, const uint8_t* data, size_t len, bool force_scalar) {
#if defined(__x86_64__) || defined(_M_X64)
    if (!force_scalar && CpuHasSse42()) {
        return Crc32cSse42(crc, data, len);
    }
#else
    (void)force_scalar;
#endif
    return Crc32cScalar(crc, data, len);
}

uint32_t ComputeHeaderAndPayloadCrc(const uint8_t* buf, size_t payload_size, bool force_scalar) {
    uint32_t crc = Crc32cUpdate(0xFFFFFFFFu, buf, 12u, force_scalar);
    if (payload_size > 0u) {
        crc = Crc32cUpdate(crc, buf + sizeof(PageCodec::Header), payload_size, force_scalar);
    }
    return crc ^ 0xFFFFFFFFu;
}

// ============================================================================
// Digest128Stream — Scalar + AVX2 (bit-exact)
// ============================================================================

inline void DigestStep32Scalar(uint64_t& s0, uint64_t& s1, uint64_t& s2, uint64_t& s3, const uint8_t* p) {
    const uint64_t v0 = ReadU64LE(p);
    const uint64_t v1 = ReadU64LE(p + 8u);
    const uint64_t v2 = ReadU64LE(p + 16u);
    const uint64_t v3 = ReadU64LE(p + 24u);
    s0 = (s0 ^ v0) * 0x9e3779b185ebca87ull;
    s0 ^= s0 >> 31;
    s1 = (s1 ^ v1) * 0xc2b2ae3d27d4eb4full;
    s1 ^= s1 >> 29;
    s2 = (s2 ^ v2) * 0x165667b19e3779f9ull;
    s2 ^= s2 >> 32;
    s3 = (s3 ^ v3) * 0x85ebca77c2b2ae63ull;
    s3 ^= s3 >> 27;
}

#if defined(__x86_64__) || defined(_M_X64)
MPC_TARGET_AVX2 void DigestBlocks32Avx2(uint64_t& s0, uint64_t& s1, uint64_t& s2, uint64_t& s3,
                                         const uint8_t* ptr, size_t block_bytes) {
    const __m256i mult = _mm256_set_epi64x(
        static_cast<long long>(0x85ebca77c2b2ae63ull),
        static_cast<long long>(0x165667b19e3779f9ull),
        static_cast<long long>(0xc2b2ae3d27d4eb4full),
        static_cast<long long>(0x9e3779b185ebca87ull));
    const __m256i mult_hi = _mm256_srli_epi64(mult, 32);
    const __m256i shifts = _mm256_set_epi64x(27, 32, 29, 31);

    __m256i s = _mm256_set_epi64x(
        static_cast<long long>(s3),
        static_cast<long long>(s2),
        static_cast<long long>(s1),
        static_cast<long long>(s0));

    for (size_t i = 0; i < block_bytes; i += 32u) {
        if ((i & 32u) == 0u && i + 192u < block_bytes) {
            _mm_prefetch(reinterpret_cast<const char*>(ptr + i + 192u), _MM_HINT_NTA);
        }
        const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr + i));
        const __m256i x = _mm256_xor_si256(s, v);
        const __m256i lo = _mm256_mul_epu32(x, mult);
        const __m256i x_hi = _mm256_srli_epi64(x, 32);
        const __m256i t1 = _mm256_mul_epu32(x_hi, mult);
        const __m256i t2 = _mm256_mul_epu32(x, mult_hi);
        const __m256i hi = _mm256_slli_epi64(_mm256_add_epi64(t1, t2), 32);
        const __m256i prod = _mm256_add_epi64(lo, hi);
        s = _mm256_xor_si256(prod, _mm256_srlv_epi64(prod, shifts));
    }

    alignas(32) uint64_t out[4];
    _mm256_store_si256(reinterpret_cast<__m256i*>(out), s);
    s0 = out[0];
    s1 = out[1];
    s2 = out[2];
    s3 = out[3];
}
#endif

// ============================================================================
// Shuffle4 / Unshuffle4 / Shuffle8 / Unshuffle8 — Scalar + AVX2
// ============================================================================

void Shuffle4Scalar(const uint8_t* src, uint8_t* dst) {
    constexpr size_t kElems = PageCodec::kPageSize / 4u;
    uint8_t* p0 = dst;
    uint8_t* p1 = dst + kElems;
    uint8_t* p2 = dst + kElems * 2u;
    uint8_t* p3 = dst + kElems * 3u;
    for (size_t i = 0; i < kElems; ++i) {
        const size_t off = i * 4u;
        p0[i] = src[off + 0u];
        p1[i] = src[off + 1u];
        p2[i] = src[off + 2u];
        p3[i] = src[off + 3u];
    }
}

void Unshuffle4Scalar(const uint8_t* src, uint8_t* dst) {
    constexpr size_t kElems = PageCodec::kPageSize / 4u;
    const uint8_t* p0 = src;
    const uint8_t* p1 = src + kElems;
    const uint8_t* p2 = src + kElems * 2u;
    const uint8_t* p3 = src + kElems * 3u;
    for (size_t i = 0; i < kElems; ++i) {
        const size_t off = i * 4u;
        dst[off + 0u] = p0[i];
        dst[off + 1u] = p1[i];
        dst[off + 2u] = p2[i];
        dst[off + 3u] = p3[i];
    }
}

void Shuffle8Scalar(const uint8_t* src, uint8_t* dst) {
    constexpr size_t kElems = PageCodec::kPageSize / 8u;
    uint8_t* p0 = dst;
    uint8_t* p1 = dst + kElems;
    uint8_t* p2 = dst + kElems * 2u;
    uint8_t* p3 = dst + kElems * 3u;
    uint8_t* p4 = dst + kElems * 4u;
    uint8_t* p5 = dst + kElems * 5u;
    uint8_t* p6 = dst + kElems * 6u;
    uint8_t* p7 = dst + kElems * 7u;
    for (size_t i = 0; i < kElems; ++i) {
        const size_t off = i * 8u;
        p0[i] = src[off + 0u];
        p1[i] = src[off + 1u];
        p2[i] = src[off + 2u];
        p3[i] = src[off + 3u];
        p4[i] = src[off + 4u];
        p5[i] = src[off + 5u];
        p6[i] = src[off + 6u];
        p7[i] = src[off + 7u];
    }
}

void Unshuffle8Scalar(const uint8_t* src, uint8_t* dst) {
    constexpr size_t kElems = PageCodec::kPageSize / 8u;
    const uint8_t* p0 = src;
    const uint8_t* p1 = src + kElems;
    const uint8_t* p2 = src + kElems * 2u;
    const uint8_t* p3 = src + kElems * 3u;
    const uint8_t* p4 = src + kElems * 4u;
    const uint8_t* p5 = src + kElems * 5u;
    const uint8_t* p6 = src + kElems * 6u;
    const uint8_t* p7 = src + kElems * 7u;
    for (size_t i = 0; i < kElems; ++i) {
        const size_t off = i * 8u;
        dst[off + 0u] = p0[i];
        dst[off + 1u] = p1[i];
        dst[off + 2u] = p2[i];
        dst[off + 3u] = p3[i];
        dst[off + 4u] = p4[i];
        dst[off + 5u] = p5[i];
        dst[off + 6u] = p6[i];
        dst[off + 7u] = p7[i];
    }
}

#if defined(__x86_64__) || defined(_M_X64)
MPC_TARGET_AVX2 void Shuffle4Avx2(const uint8_t* src, uint8_t* dst) {
    constexpr size_t kElems = PageCodec::kPageSize / 4u;
    const __m256i shuf = _mm256_set_epi8(
        15, 11, 7, 3, 14, 10, 6, 2, 13, 9, 5, 1, 12, 8, 4, 0,
        15, 11, 7, 3, 14, 10, 6, 2, 13, 9, 5, 1, 12, 8, 4, 0);

    uint8_t* p0 = dst;
    uint8_t* p1 = dst + kElems;
    uint8_t* p2 = dst + kElems * 2u;
    uint8_t* p3 = dst + kElems * 3u;

    for (size_t k = 0; k < kElems; k += 16u) {
        if (k + 48u < kElems) {
            _mm_prefetch(reinterpret_cast<const char*>(src + (k + 48u) * 4u), _MM_HINT_NTA);
        }
        const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + k * 4u));
        const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + k * 4u + 32u));
        const __m256i t0 = _mm256_shuffle_epi8(v0, shuf);
        const __m256i t1 = _mm256_shuffle_epi8(v1, shuf);
        const __m256i u0 = _mm256_unpacklo_epi32(t0, t1);
        const __m256i u1 = _mm256_unpackhi_epi32(t0, t1);
        const __m256i lo = _mm256_permute2x128_si256(u0, u1, 0x20);
        const __m256i hi = _mm256_permute2x128_si256(u0, u1, 0x31);
        const __m256i r02 = _mm256_unpacklo_epi32(lo, hi);
        const __m256i r13 = _mm256_unpackhi_epi32(lo, hi);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(p0 + k), _mm256_castsi256_si128(r02));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(p2 + k), _mm256_extracti128_si256(r02, 1));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(p1 + k), _mm256_castsi256_si128(r13));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(p3 + k), _mm256_extracti128_si256(r13, 1));
    }
}

MPC_TARGET_AVX2 void Unshuffle4Avx2(const uint8_t* src, uint8_t* dst) {
    constexpr size_t kElems = PageCodec::kPageSize / 4u;
    const uint8_t* p0 = src;
    const uint8_t* p1 = src + kElems;
    const uint8_t* p2 = src + kElems * 2u;
    const uint8_t* p3 = src + kElems * 3u;

    for (size_t k = 0; k < kElems; k += 32u) {
        if ((k & 32u) == 0u && k + 192u < kElems) {
            _mm_prefetch(reinterpret_cast<const char*>(p0 + k + 192u), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(p1 + k + 192u), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(p2 + k + 192u), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(p3 + k + 192u), _MM_HINT_T0);
        }
        const __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0 + k));
        const __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1 + k));
        const __m256i a2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p2 + k));
        const __m256i a3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p3 + k));

        const __m256i w0 = _mm256_unpacklo_epi8(a0, a1);
        const __m256i w1 = _mm256_unpackhi_epi8(a0, a1);
        const __m256i w2 = _mm256_unpacklo_epi8(a2, a3);
        const __m256i w3 = _mm256_unpackhi_epi8(a2, a3);

        const __m256i d0 = _mm256_unpacklo_epi16(w0, w2);
        const __m256i d1 = _mm256_unpackhi_epi16(w0, w2);
        const __m256i d2 = _mm256_unpacklo_epi16(w1, w3);
        const __m256i d3 = _mm256_unpackhi_epi16(w1, w3);

        const __m256i out0 = _mm256_permute2x128_si256(d0, d1, 0x20);
        const __m256i out1 = _mm256_permute2x128_si256(d2, d3, 0x20);
        const __m256i out2 = _mm256_permute2x128_si256(d0, d1, 0x31);
        const __m256i out3 = _mm256_permute2x128_si256(d2, d3, 0x31);

        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + k * 4u + 0u), out0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + k * 4u + 32u), out1);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + k * 4u + 64u), out2);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + k * 4u + 96u), out3);
    }
}

MPC_TARGET_AVX2 void Shuffle8Avx2(const uint8_t* src, uint8_t* dst) {
    constexpr size_t kElems = PageCodec::kPageSize / 8u;
    const __m256i shuf = _mm256_set_epi8(
        15, 7, 14, 6, 13, 5, 12, 4, 11, 3, 10, 2, 9, 1, 8, 0,
        15, 7, 14, 6, 13, 5, 12, 4, 11, 3, 10, 2, 9, 1, 8, 0);

    uint8_t* p0 = dst;
    uint8_t* p1 = dst + kElems;
    uint8_t* p2 = dst + kElems * 2u;
    uint8_t* p3 = dst + kElems * 3u;
    uint8_t* p4 = dst + kElems * 4u;
    uint8_t* p5 = dst + kElems * 5u;
    uint8_t* p6 = dst + kElems * 6u;
    uint8_t* p7 = dst + kElems * 7u;

    for (size_t k = 0; k < kElems; k += 8u) {
        if (k + 24u < kElems) {
            _mm_prefetch(reinterpret_cast<const char*>(src + (k + 24u) * 8u), _MM_HINT_NTA);
        }
        const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + k * 8u));
        const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + k * 8u + 32u));
        const __m256i t0 = _mm256_shuffle_epi8(v0, shuf);
        const __m256i t1 = _mm256_shuffle_epi8(v1, shuf);
        const __m256i u0 = _mm256_unpacklo_epi16(t0, t1);
        const __m256i u1 = _mm256_unpackhi_epi16(t0, t1);
        const __m256i lo = _mm256_permute2x128_si256(u0, u1, 0x20);
        const __m256i hi = _mm256_permute2x128_si256(u0, u1, 0x31);
        const __m256i r0 = _mm256_unpacklo_epi16(lo, hi);
        const __m256i r1 = _mm256_unpackhi_epi16(lo, hi);

        const __m128i r0_lo = _mm256_castsi256_si128(r0);
        const __m128i r0_hi = _mm256_extracti128_si256(r0, 1);
        const __m128i r1_lo = _mm256_castsi256_si128(r1);
        const __m128i r1_hi = _mm256_extracti128_si256(r1, 1);

        _mm_storel_epi64(reinterpret_cast<__m128i*>(p0 + k), r0_lo);
        WriteU64LE(p1 + k, static_cast<uint64_t>(_mm_extract_epi64(r0_lo, 1)));
        _mm_storel_epi64(reinterpret_cast<__m128i*>(p2 + k), r1_lo);
        WriteU64LE(p3 + k, static_cast<uint64_t>(_mm_extract_epi64(r1_lo, 1)));
        _mm_storel_epi64(reinterpret_cast<__m128i*>(p4 + k), r0_hi);
        WriteU64LE(p5 + k, static_cast<uint64_t>(_mm_extract_epi64(r0_hi, 1)));
        _mm_storel_epi64(reinterpret_cast<__m128i*>(p6 + k), r1_hi);
        WriteU64LE(p7 + k, static_cast<uint64_t>(_mm_extract_epi64(r1_hi, 1)));
    }
}

MPC_TARGET_AVX2 void Unshuffle8Avx2(const uint8_t* src, uint8_t* dst) {
    constexpr size_t kElems = PageCodec::kPageSize / 8u;
    const uint8_t* p0 = src;
    const uint8_t* p1 = src + kElems;
    const uint8_t* p2 = src + kElems * 2u;
    const uint8_t* p3 = src + kElems * 3u;
    const uint8_t* p4 = src + kElems * 4u;
    const uint8_t* p5 = src + kElems * 5u;
    const uint8_t* p6 = src + kElems * 6u;
    const uint8_t* p7 = src + kElems * 7u;

    for (size_t k = 0; k < kElems; k += 32u) {
        if ((k & 32u) == 0u && k + 192u < kElems) {
            _mm_prefetch(reinterpret_cast<const char*>(p0 + k + 192u), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(p1 + k + 192u), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(p2 + k + 192u), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(p3 + k + 192u), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(p4 + k + 192u), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(p5 + k + 192u), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(p6 + k + 192u), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(p7 + k + 192u), _MM_HINT_T0);
        }
        const __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0 + k));
        const __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1 + k));
        const __m256i a2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p2 + k));
        const __m256i a3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p3 + k));
        const __m256i a4 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p4 + k));
        const __m256i a5 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p5 + k));
        const __m256i a6 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p6 + k));
        const __m256i a7 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p7 + k));

        const __m256i b01_lo = _mm256_unpacklo_epi8(a0, a1);
        const __m256i b01_hi = _mm256_unpackhi_epi8(a0, a1);
        const __m256i b23_lo = _mm256_unpacklo_epi8(a2, a3);
        const __m256i b23_hi = _mm256_unpackhi_epi8(a2, a3);
        const __m256i b45_lo = _mm256_unpacklo_epi8(a4, a5);
        const __m256i b45_hi = _mm256_unpackhi_epi8(a4, a5);
        const __m256i b67_lo = _mm256_unpacklo_epi8(a6, a7);
        const __m256i b67_hi = _mm256_unpackhi_epi8(a6, a7);

        const __m256i w03_0 = _mm256_unpacklo_epi16(b01_lo, b23_lo);
        const __m256i w03_1 = _mm256_unpackhi_epi16(b01_lo, b23_lo);
        const __m256i w03_2 = _mm256_unpacklo_epi16(b01_hi, b23_hi);
        const __m256i w03_3 = _mm256_unpackhi_epi16(b01_hi, b23_hi);

        const __m256i w47_0 = _mm256_unpacklo_epi16(b45_lo, b67_lo);
        const __m256i w47_1 = _mm256_unpackhi_epi16(b45_lo, b67_lo);
        const __m256i w47_2 = _mm256_unpacklo_epi16(b45_hi, b67_hi);
        const __m256i w47_3 = _mm256_unpackhi_epi16(b45_hi, b67_hi);

        const __m256i q0_lo = _mm256_unpacklo_epi32(w03_0, w47_0);
        const __m256i q0_hi = _mm256_unpackhi_epi32(w03_0, w47_0);
        const __m256i q1_lo = _mm256_unpacklo_epi32(w03_1, w47_1);
        const __m256i q1_hi = _mm256_unpackhi_epi32(w03_1, w47_1);
        const __m256i q2_lo = _mm256_unpacklo_epi32(w03_2, w47_2);
        const __m256i q2_hi = _mm256_unpackhi_epi32(w03_2, w47_2);
        const __m256i q3_lo = _mm256_unpacklo_epi32(w03_3, w47_3);
        const __m256i q3_hi = _mm256_unpackhi_epi32(w03_3, w47_3);

        uint8_t* out = dst + k * 8u;
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + 0u), _mm256_permute2x128_si256(q0_lo, q0_hi, 0x20));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + 32u), _mm256_permute2x128_si256(q1_lo, q1_hi, 0x20));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + 64u), _mm256_permute2x128_si256(q2_lo, q2_hi, 0x20));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + 96u), _mm256_permute2x128_si256(q3_lo, q3_hi, 0x20));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + 128u), _mm256_permute2x128_si256(q0_lo, q0_hi, 0x31));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + 160u), _mm256_permute2x128_si256(q1_lo, q1_hi, 0x31));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + 192u), _mm256_permute2x128_si256(q2_lo, q2_hi, 0x31));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + 224u), _mm256_permute2x128_si256(q3_lo, q3_hi, 0x31));
    }
}
#endif

// ============================================================================
// Innovation 1: Entropy Pre-Check — Scalar + AVX2
// ============================================================================

inline void RecordSampleLine4Hist(const uint8_t* line, uint16_t h0[256], uint16_t h1[256],
                                  uint16_t h2[256], uint16_t h3[256]) {
    for (size_t i = 0; i < 64u; i += 8u) {
        const uint64_t w = ReadU64LE(line + i);
        ++h0[static_cast<uint8_t>(w)];
        ++h1[static_cast<uint8_t>(w >> 8)];
        ++h2[static_cast<uint8_t>(w >> 16)];
        ++h3[static_cast<uint8_t>(w >> 24)];
        ++h0[static_cast<uint8_t>(w >> 32)];
        ++h1[static_cast<uint8_t>(w >> 40)];
        ++h2[static_cast<uint8_t>(w >> 48)];
        ++h3[static_cast<uint8_t>(w >> 56)];
    }
}

PageCodec::EntropySample EstimateEntropyScalar(const uint8_t* page) {
    PageCodec::EntropySample out{};
    uint16_t h0[256]{};
    uint16_t h1[256]{};
    uint16_t h2[256]{};
    uint16_t h3[256]{};
    uint16_t seen_hi16[33]{};
    uint16_t first_hi16 = 0;
    std::memcpy(&first_hi16, page + 6u, sizeof(first_hi16));
    seen_hi16[0] = first_hi16;
    uint32_t unique_hi16 = 1u;
    uint32_t adj_match_hits = 0;

    for (size_t c = 0; c < 16u; ++c) {
        const uint8_t* line = page + c * 4096u;
        uint32_t prev = ReadU32LE(line);
        for (size_t j = 1; j < 16u; ++j) {
            const uint32_t cur = ReadU32LE(line + j * 4u);
            const uint32_t diff = cur - prev;
            if (diff <= 4096u || diff >= 0xFFFFF000u) {
                ++adj_match_hits;
            }
            prev = cur;
        }
        RecordSampleLine4Hist(line, h0, h1, h2, h3);
        if (unique_hi16 <= 32u) {
            for (size_t i = 0; i < 64u; i += 8u) {
                uint16_t hi16;
                std::memcpy(&hi16, line + i + 6u, sizeof(hi16));
                bool found = false;
                for (uint32_t k = 0; k < unique_hi16; ++k) {
                    if (seen_hi16[k] == hi16) {
                        found = true;
                        break;
                    }
                }
                if (!found) {
                    if (unique_hi16 == 32u) {
                        unique_hi16 = 33u;
                        break;
                    }
                    seen_hi16[unique_hi16++] = hi16;
                }
            }
        }
    }

    uint32_t unique = 0;
    uint32_t sum_sq = 0;
    uint32_t u0 = 0;
    uint32_t u1 = 0;
    uint32_t u2 = 0;
    uint32_t u3 = 0;
    for (size_t b = 0; b < 256u; ++b) {
        const uint32_t c0 = h0[b];
        const uint32_t c1 = h1[b];
        const uint32_t c2 = h2[b];
        const uint32_t c3 = h3[b];
        const uint32_t h = c0 + c1 + c2 + c3;
        u0 += (c0 != 0u) ? 1u : 0u;
        u1 += (c1 != 0u) ? 1u : 0u;
        u2 += (c2 != 0u) ? 1u : 0u;
        u3 += (c3 != 0u) ? 1u : 0u;
        unique += (h != 0u) ? 1u : 0u;
        sum_sq += h * h;
    }

    out.unique_bytes = static_cast<uint16_t>(unique);
    out.sum_sq = sum_sq;
    out.try_shuffle4 = (u3 < 64u) || ((u2 + u3) < ((u0 + u1) * 6u) / 10u);
    out.try_shuffle8 = (unique_hi16 <= 32u);
    out.high_entropy = (unique >= 238u) && (sum_sq <= 6400u) &&
                       !out.try_shuffle4 && !out.try_shuffle8 && (adj_match_hits < 4u);
    return out;
}

#if defined(__x86_64__) || defined(_M_X64)
MPC_TARGET_AVX2 inline uint32_t HsumU16Avx2(__m256i v) {
    const __m256i zero = _mm256_setzero_si256();
    const __m256i s = _mm256_sad_epu8(v, zero);
    const __m128i lo = _mm256_castsi256_si128(s);
    const __m128i hi = _mm256_extracti128_si256(s, 1);
    const __m128i sum = _mm_add_epi64(lo, hi);
    return static_cast<uint32_t>(_mm_cvtsi128_si64(sum) + _mm_extract_epi64(sum, 1));
}

MPC_TARGET_AVX2 __attribute__((always_inline)) inline PageCodec::EntropySample EstimateEntropyAvx2Impl(
    const uint8_t* page) {
    PageCodec::EntropySample out{};
    alignas(32) uint16_t h[4][256]{};
    uint16_t ht_hi16[64];
    uint64_t valid_mask = 0;
    uint32_t unique_hi16 = 0;
    uint32_t adj_match_hits = 0;

    const __m256i v_4096 = _mm256_set1_epi32(4096);
    const __m256i v_bias = _mm256_set1_epi32(static_cast<int>(0x80000000u));
    const __m256i v_limit = _mm256_set1_epi32(static_cast<int>(0x80000000u + 8193u));

    for (size_t c = 0; c < 16u; ++c) {
        if (c + 2u < 16u) {
            _mm_prefetch(reinterpret_cast<const char*>(page + (c + 2u) * 4096u), _MM_HINT_NTA);
        }
        const uint8_t* line = page + c * 4096u;
        const __m256i prev0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(line));
        const __m256i cur0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(line + 4u));
        const __m256i prev1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(line + 28u));
        const __m256i cur1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(line + 32u));

        const __m256i sum0 = _mm256_add_epi32(_mm256_sub_epi32(cur0, prev0), v_4096);
        const __m256i sum1 = _mm256_add_epi32(_mm256_sub_epi32(cur1, prev1), v_4096);
        const __m256i cmp0 = _mm256_cmpgt_epi32(v_limit, _mm256_xor_si256(sum0, v_bias));
        const __m256i cmp1 = _mm256_cmpgt_epi32(v_limit, _mm256_xor_si256(sum1, v_bias));
        const uint32_t m0 = static_cast<uint32_t>(_mm256_movemask_ps(_mm256_castsi256_ps(cmp0)));
        const uint32_t m1 = static_cast<uint32_t>(_mm256_movemask_ps(_mm256_castsi256_ps(cmp1))) >> 1;
        adj_match_hits += static_cast<uint32_t>(__builtin_popcount(m0) + __builtin_popcount(m1));

        RecordSampleLine4Hist(line, h[0], h[1], h[2], h[3]);
        if (unique_hi16 <= 32u) {
            for (size_t i = 0; i < 64u; i += 8u) {
                uint16_t hi16;
                std::memcpy(&hi16, line + i + 6u, sizeof(hi16));
                uint32_t slot = ((static_cast<uint32_t>(hi16) * 40503u) >> 10) & 63u;
                bool found = false;
                while ((valid_mask >> slot) & 1ull) {
                    if (ht_hi16[slot] == hi16) {
                        found = true;
                        break;
                    }
                    slot = (slot + 1u) & 63u;
                }
                if (!found) {
                    if (unique_hi16 == 32u) {
                        unique_hi16 = 33u;
                        break;
                    }
                    valid_mask |= (1ull << slot);
                    ht_hi16[slot] = hi16;
                    ++unique_hi16;
                }
            }
        }
    }

    const __m256i zero = _mm256_setzero_si256();
    __m256i acc_sq = _mm256_setzero_si256();
    __m256i cnt_all = _mm256_setzero_si256();
    __m256i cnt_0 = _mm256_setzero_si256();
    __m256i cnt_1 = _mm256_setzero_si256();
    __m256i cnt_2 = _mm256_setzero_si256();
    __m256i cnt_3 = _mm256_setzero_si256();
    for (size_t b = 0; b < 256u; b += 16u) {
        const __m256i v0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(h[0] + b));
        const __m256i v1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(h[1] + b));
        const __m256i v2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(h[2] + b));
        const __m256i v3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(h[3] + b));
        const __m256i vh = _mm256_add_epi16(_mm256_add_epi16(v0, v1), _mm256_add_epi16(v2, v3));
        acc_sq = _mm256_add_epi32(acc_sq, _mm256_madd_epi16(vh, vh));
        cnt_all = _mm256_sub_epi16(cnt_all, _mm256_cmpgt_epi16(vh, zero));
        cnt_0 = _mm256_sub_epi16(cnt_0, _mm256_cmpgt_epi16(v0, zero));
        cnt_1 = _mm256_sub_epi16(cnt_1, _mm256_cmpgt_epi16(v1, zero));
        cnt_2 = _mm256_sub_epi16(cnt_2, _mm256_cmpgt_epi16(v2, zero));
        cnt_3 = _mm256_sub_epi16(cnt_3, _mm256_cmpgt_epi16(v3, zero));
    }

    const __m128i s_lo = _mm256_castsi256_si128(acc_sq);
    const __m128i s_hi = _mm256_extracti128_si256(acc_sq, 1);
    __m128i s128 = _mm_add_epi32(s_lo, s_hi);
    s128 = _mm_add_epi32(s128, _mm_srli_si128(s128, 8));
    s128 = _mm_add_epi32(s128, _mm_srli_si128(s128, 4));
    const uint32_t sum_sq = static_cast<uint32_t>(_mm_cvtsi128_si32(s128));

    const uint32_t unique = HsumU16Avx2(cnt_all);
    const uint32_t u0 = HsumU16Avx2(cnt_0);
    const uint32_t u1 = HsumU16Avx2(cnt_1);
    const uint32_t u2 = HsumU16Avx2(cnt_2);
    const uint32_t u3 = HsumU16Avx2(cnt_3);

    out.unique_bytes = static_cast<uint16_t>(unique);
    out.sum_sq = sum_sq;
    out.try_shuffle4 = (u3 < 64u) || ((u2 + u3) < ((u0 + u1) * 6u) / 10u);
    out.try_shuffle8 = (unique_hi16 <= 32u);
    out.high_entropy = (unique >= 238u) && (sum_sq <= 6400u) &&
                       !out.try_shuffle4 && !out.try_shuffle8 && (adj_match_hits < 4u);
    return out;
}

MPC_TARGET_AVX2 PageCodec::EntropySample EstimateEntropyAvx2(const uint8_t* page) {
    return EstimateEntropyAvx2Impl(page);
}
#endif

// ============================================================================
// Stamp Header + CRC32C
// ============================================================================

inline PageCodec::EncodeResult StampEncoded(uint8_t* dst, PageCodec::Tier tier, uint8_t flags,
                                            uint32_t payload_size, bool force_scalar) {
    PageCodec::Header hdr{};
    hdr.magic = PageCodec::kMagic;
    hdr.version = PageCodec::kVersion;
    hdr.tier = static_cast<uint8_t>(tier);
    hdr.flags = flags;
    hdr.reserved = 0u;
    hdr.payload_size = payload_size;
    std::memcpy(dst, &hdr, 12u);
    hdr.crc32c = ComputeHeaderAndPayloadCrc(dst, payload_size, force_scalar);
    std::memcpy(dst + 12u, &hdr.crc32c, sizeof(hdr.crc32c));
    return {tier, flags, static_cast<uint32_t>(sizeof(PageCodec::Header) + payload_size)};
}

// ============================================================================
// Innovation 2: Tier-0 Scan / Encode / Decode — Scalar + AVX2
// ============================================================================

PageCodec::EncodeResult TryEncodeTier0Scalar(const uint8_t* src_page, uint8_t* dst,
                                             size_t effective_max, size_t sparse_limit,
                                             bool force_scalar) {
    const uint64_t ref64 = ReadU64LE(src_page);
    bool all_eq64 = true;
    uint64_t nz_mask[16]{};
    uint32_t nz_lines = 0;

    for (size_t g = 0; g < 16u; ++g) {
        uint64_t mask = 0;
        for (size_t b = 0; b < 64u; ++b) {
            const uint8_t* line = src_page + (g * 64u + b) * 64u;
            uint64_t or_acc = 0;
            for (size_t k = 0; k < 64u; k += 8u) {
                const uint64_t w = ReadU64LE(line + k);
                or_acc |= w;
                if (w != ref64) {
                    all_eq64 = false;
                }
            }
            if (or_acc != 0ull) {
                mask |= (1ull << b);
            }
        }
        nz_mask[g] = mask;
        nz_lines += Popcnt64Scalar(mask);
    }

    if (all_eq64) {
        if (ref64 == 0ull) {
            if (sizeof(PageCodec::Header) > effective_max) return {};
            return StampEncoded(dst, PageCodec::Tier::Zero, PageCodec::kFlagNone, 0u, force_scalar);
        }
        const uint32_t lo32 = static_cast<uint32_t>(ref64);
        const uint32_t hi32 = static_cast<uint32_t>(ref64 >> 32);
        if (lo32 == hi32) {
            if (sizeof(PageCodec::Header) + 4u > effective_max) return {};
            WriteU32LE(dst + sizeof(PageCodec::Header), lo32);
            return StampEncoded(dst, PageCodec::Tier::Uniform32, PageCodec::kFlagNone, 4u, force_scalar);
        }
        if (sizeof(PageCodec::Header) + 8u > effective_max) return {};
        WriteU64LE(dst + sizeof(PageCodec::Header), ref64);
        return StampEncoded(dst, PageCodec::Tier::Uniform64, PageCodec::kFlagNone, 8u, force_scalar);
    }

    if (nz_lines <= sparse_limit) {
        const size_t payload_size = PageCodec::kSparseMaskBytes + nz_lines * PageCodec::kSparseLineBytes;
        if (sizeof(PageCodec::Header) + payload_size <= effective_max) {
            uint8_t* payload = dst + sizeof(PageCodec::Header);
            for (size_t g = 0; g < 16u; ++g) {
                WriteU64LE(payload + g * 8u, nz_mask[g]);
            }
            uint8_t* out = payload + PageCodec::kSparseMaskBytes;
            for (size_t g = 0; g < 16u; ++g) {
                uint64_t m = nz_mask[g];
                while (m != 0ull) {
                    const uint32_t b = Ctz64Scalar(m);
                    m &= (m - 1ull);
                    std::memcpy(out, src_page + (g * 64u + b) * 64u, 64u);
                    out += 64u;
                }
            }
            return StampEncoded(dst, PageCodec::Tier::Sparse64B, PageCodec::kFlagNone,
                                static_cast<uint32_t>(payload_size), force_scalar);
        }
    }
    return {};
}

#if defined(__x86_64__) || defined(_M_X64)
MPC_TARGET_AVX2 PageCodec::EncodeResult TryEncodeTier0Avx2(const uint8_t* src_page, uint8_t* dst,
                                                            size_t effective_max, size_t sparse_limit,
                                                            bool force_scalar) {
    const uint64_t ref64 = ReadU64LE(src_page);
    const __m256i v_ref = _mm256_set1_epi64x(static_cast<long long>(ref64));
    __m256i eq_acc = _mm256_set1_epi32(-1);
    uint64_t nz_mask[16]{};
    uint32_t nz_lines = 0;

    for (size_t g = 0; g < 16u; ++g) {
        uint64_t mask = 0;
        const uint8_t* grp = src_page + g * 4096u;
        for (size_t b = 0; b < 64u; ++b) {
            const uint8_t* line = grp + b * 64u;
            const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(line));
            const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(line + 32u));
            const __m256i eq0 = _mm256_cmpeq_epi64(v0, v_ref);
            const __m256i eq1 = _mm256_cmpeq_epi64(v1, v_ref);
            eq_acc = _mm256_and_si256(eq_acc, _mm256_and_si256(eq0, eq1));
            const __m256i vor = _mm256_or_si256(v0, v1);
            if (!_mm256_testz_si256(vor, vor)) {
                mask |= (1ull << b);
            }
        }
        nz_mask[g] = mask;
        nz_lines += static_cast<uint32_t>(__builtin_popcountll(mask));
    }

    const bool all_eq64 = (_mm256_movemask_epi8(eq_acc) == -1);
    if (all_eq64) {
        if (ref64 == 0ull) {
            if (sizeof(PageCodec::Header) > effective_max) return {};
            return StampEncoded(dst, PageCodec::Tier::Zero, PageCodec::kFlagNone, 0u, force_scalar);
        }
        const uint32_t lo32 = static_cast<uint32_t>(ref64);
        const uint32_t hi32 = static_cast<uint32_t>(ref64 >> 32);
        if (lo32 == hi32) {
            if (sizeof(PageCodec::Header) + 4u > effective_max) return {};
            WriteU32LE(dst + sizeof(PageCodec::Header), lo32);
            return StampEncoded(dst, PageCodec::Tier::Uniform32, PageCodec::kFlagNone, 4u, force_scalar);
        }
        if (sizeof(PageCodec::Header) + 8u > effective_max) return {};
        WriteU64LE(dst + sizeof(PageCodec::Header), ref64);
        return StampEncoded(dst, PageCodec::Tier::Uniform64, PageCodec::kFlagNone, 8u, force_scalar);
    }

    if (nz_lines <= sparse_limit) {
        const size_t payload_size = PageCodec::kSparseMaskBytes + nz_lines * PageCodec::kSparseLineBytes;
        if (sizeof(PageCodec::Header) + payload_size <= effective_max) {
            uint8_t* payload = dst + sizeof(PageCodec::Header);
            for (size_t g = 0; g < 16u; ++g) {
                WriteU64LE(payload + g * 8u, nz_mask[g]);
            }
            uint8_t* out = payload + PageCodec::kSparseMaskBytes;
            for (size_t g = 0; g < 16u; ++g) {
                uint64_t m = nz_mask[g];
                const uint8_t* grp = src_page + g * 4096u;
                while (m != 0ull) {
                    const uint32_t b = static_cast<uint32_t>(__builtin_ctzll(m));
                    m &= (m - 1ull);
                    const uint8_t* line = grp + b * 64u;
                    const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(line));
                    const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(line + 32u));
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(out), v0);
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + 32u), v1);
                    out += 64u;
                }
            }
            return StampEncoded(dst, PageCodec::Tier::Sparse64B, PageCodec::kFlagNone,
                                static_cast<uint32_t>(payload_size), force_scalar);
        }
    }
    return {};
}

MPC_TARGET_AVX2 void Fill64K32Avx2(uint8_t* dst, uint32_t val) {
    const __m256i v = _mm256_set1_epi32(static_cast<int>(val));
    for (size_t i = 0; i < PageCodec::kPageSize; i += 128u) {
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), v);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 32u), v);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 64u), v);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 96u), v);
    }
}

MPC_TARGET_AVX2 void Fill64K64Avx2(uint8_t* dst, uint64_t val) {
    const __m256i v = _mm256_set1_epi64x(static_cast<long long>(val));
    for (size_t i = 0; i < PageCodec::kPageSize; i += 128u) {
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), v);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 32u), v);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 64u), v);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 96u), v);
    }
}

MPC_TARGET_AVX2 bool DecodeSparse64BAvx2(const uint8_t* payload, uint32_t payload_size, uint8_t* dst_page) {
    uint64_t nz_mask[16];
    uint32_t nz_lines = 0;
    for (size_t g = 0; g < 16u; ++g) {
        nz_mask[g] = ReadU64LE(payload + g * 8u);
        nz_lines += static_cast<uint32_t>(__builtin_popcountll(nz_mask[g]));
    }
    if (payload_size != PageCodec::kSparseMaskBytes + nz_lines * PageCodec::kSparseLineBytes) {
        return false;
    }
    Fill64K64Avx2(dst_page, 0ull);
    const uint8_t* in = payload + PageCodec::kSparseMaskBytes;
    const uint8_t* const in_end = payload + payload_size;
    for (size_t g = 0; g < 16u; ++g) {
        uint64_t m = nz_mask[g];
        uint8_t* grp = dst_page + g * 4096u;
        while (m != 0ull) {
            const uint32_t b = static_cast<uint32_t>(__builtin_ctzll(m));
            m &= (m - 1ull);
            if (in + 192u < in_end) {
                _mm_prefetch(reinterpret_cast<const char*>(in + 192u), _MM_HINT_T0);
            }
            const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(in));
            const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(in + 32u));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(grp + b * 64u), v0);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(grp + b * 64u + 32u), v1);
            in += 64u;
        }
    }
    return true;
}
#endif

void Fill64K32Scalar(uint8_t* dst, uint32_t val) {
    const uint64_t v64 = (static_cast<uint64_t>(val) << 32) | val;
    for (size_t i = 0; i < PageCodec::kPageSize; i += 8u) {
        WriteU64LE(dst + i, v64);
    }
}

void Fill64K64Scalar(uint8_t* dst, uint64_t val) {
    for (size_t i = 0; i < PageCodec::kPageSize; i += 8u) {
        WriteU64LE(dst + i, val);
    }
}

bool DecodeSparse64BScalar(const uint8_t* payload, uint32_t payload_size, uint8_t* dst_page) {
    uint64_t nz_mask[16];
    uint32_t nz_lines = 0;
    for (size_t g = 0; g < 16u; ++g) {
        nz_mask[g] = ReadU64LE(payload + g * 8u);
        nz_lines += Popcnt64Scalar(nz_mask[g]);
    }
    if (payload_size != PageCodec::kSparseMaskBytes + nz_lines * PageCodec::kSparseLineBytes) {
        return false;
    }
    std::memset(dst_page, 0, PageCodec::kPageSize);
    const uint8_t* in = payload + PageCodec::kSparseMaskBytes;
    for (size_t g = 0; g < 16u; ++g) {
        uint64_t m = nz_mask[g];
        uint8_t* grp = dst_page + g * 4096u;
        while (m != 0ull) {
            const uint32_t b = Ctz64Scalar(m);
            m &= (m - 1ull);
            std::memcpy(grp + b * 64u, in, 64u);
            in += 64u;
        }
    }
    return true;
}

// ============================================================================
// Innovation 4: Clean-Room LZ4 Block Codec (Zero Heap Allocs, Signal-Safe Decode)
// ============================================================================

inline size_t Lz4LengthBytes(size_t extra) {
    return (extra >= 15u) ? (1u + (extra - 15u) / 255u) : 0u;
}

inline uint8_t* WriteLz4Length(uint8_t* op, size_t extra) {
    size_t rem = extra - 15u;
    while (rem >= 255u) {
        *op++ = 255u;
        rem -= 255u;
    }
    *op++ = static_cast<uint8_t>(rem);
    return op;
}

inline uint32_t Lz4Hash4(uint32_t v) {
    return (v * 2654435761u) >> 20;
}

size_t Lz4CompressBlock(const uint8_t* src, size_t src_len, uint8_t* dst, size_t dst_cap, uint16_t* hash_table) {
    if (!src || !dst || !hash_table || src_len < 13u || src_len > 65536u || dst_cap == 0u) {
        return 0u;
    }
    std::memset(hash_table, 0, 4096u * sizeof(uint16_t));

    const uint8_t* const iend = src + src_len;
    const uint8_t* const mflimit = iend - 12u;
    const uint8_t* const matchlimit = iend - 5u;
    uint8_t* op = dst;
    uint8_t* const oend = dst + dst_cap;

    const uint8_t* ip = src;
    const uint8_t* anchor = src;
    hash_table[Lz4Hash4(ReadU32LE(ip))] = 0u;
    ++ip;

    for (;;) {
        const uint8_t* match = nullptr;
        uint32_t step = 1u;
        uint32_t search_match_nb = 1u << 6;

        for (;;) {
            if (ip >= mflimit) {
                goto emit_last_literals;
            }
            const uint32_t h = Lz4Hash4(ReadU32LE(ip));
            const uint16_t ref_off = hash_table[h];
            hash_table[h] = static_cast<uint16_t>(ip - src);
            match = src + ref_off;
            if (match < ip && static_cast<size_t>(ip - match) <= 65535u &&
                ReadU32LE(match) == ReadU32LE(ip)) {
                break;
            }
            ip += step;
            step = search_match_nb++ >> 6;
        }

        while (ip > anchor && match > src && ip[-1] == match[-1]) {
            --ip;
            --match;
        }

        const size_t lit_len = static_cast<size_t>(ip - anchor);
        const size_t lit_extra_bytes = Lz4LengthBytes(lit_len);
        if (static_cast<size_t>(oend - op) < 1u + lit_extra_bytes + lit_len + 2u) {
            return 0u;
        }
        uint8_t* token = op++;
        if (lit_len >= 15u) {
            *token = static_cast<uint8_t>(15u << 4);
            op = WriteLz4Length(op, lit_len);
        } else {
            *token = static_cast<uint8_t>(lit_len << 4);
        }
        if (lit_len > 0u) {
            if (lit_len <= 16u && static_cast<size_t>(oend - op) >= 16u &&
                static_cast<size_t>(iend - anchor) >= 16u) {
                std::memcpy(op, anchor, 16u);
                op += lit_len;
            } else {
                std::memcpy(op, anchor, lit_len);
                op += lit_len;
            }
        }

        for (;;) {
            const uint16_t offset = static_cast<uint16_t>(ip - match);
            if (static_cast<size_t>(oend - op) < 2u) {
                return 0u;
            }
            WriteU16LE(op, offset);
            op += 2u;

            const uint8_t* const match_start = ip;
            ip += 4u;
            match += 4u;
            while (ip + 8u <= matchlimit) {
                const uint64_t diff = ReadU64LE(ip) ^ ReadU64LE(match);
                if (diff != 0ull) {
                    const uint32_t adv = Ctz64Scalar(diff) >> 3;
                    ip += adv;
                    match += adv;
                    break;
                }
                ip += 8u;
                match += 8u;
            }
            while (ip < matchlimit && *ip == *match) {
                ++ip;
                ++match;
            }

            const size_t match_len_minus4 = static_cast<size_t>(ip - match_start) - 4u;
            const size_t match_extra_bytes = Lz4LengthBytes(match_len_minus4);
            if (static_cast<size_t>(oend - op) < match_extra_bytes) {
                return 0u;
            }
            if (match_len_minus4 >= 15u) {
                *token |= 15u;
                op = WriteLz4Length(op, match_len_minus4);
            } else {
                *token |= static_cast<uint8_t>(match_len_minus4);
            }

            anchor = ip;
            if (ip >= mflimit) {
                goto emit_last_literals;
            }

            hash_table[Lz4Hash4(ReadU32LE(ip - 2u))] = static_cast<uint16_t>((ip - 2u) - src);
            const uint32_t h = Lz4Hash4(ReadU32LE(ip));
            const uint16_t ref_off = hash_table[h];
            hash_table[h] = static_cast<uint16_t>(ip - src);
            match = src + ref_off;
            if (match < ip && static_cast<size_t>(ip - match) <= 65535u &&
                ReadU32LE(match) == ReadU32LE(ip)) {
                if (op >= oend) {
                    return 0u;
                }
                token = op++;
                *token = 0u;
                continue;
            }
            ++ip;
            break;
        }
    }

emit_last_literals:
    {
        const size_t last_run = static_cast<size_t>(iend - anchor);
        const size_t last_extra = Lz4LengthBytes(last_run);
        if (static_cast<size_t>(oend - op) < 1u + last_extra + last_run) {
            return 0u;
        }
        if (last_run >= 15u) {
            *op++ = static_cast<uint8_t>(15u << 4);
            op = WriteLz4Length(op, last_run);
        } else {
            *op++ = static_cast<uint8_t>(last_run << 4);
        }
        if (last_run > 0u) {
            size_t rem = last_run;
            while (rem >= 8u) {
                std::memcpy(op, anchor, 8u);
                op += 8u;
                anchor += 8u;
                rem -= 8u;
            }
            while (rem > 0u) {
                *op++ = *anchor++;
                --rem;
            }
        }
        return static_cast<size_t>(op - dst);
    }
}

bool Lz4DecompressBlock(const uint8_t* src, size_t src_len, uint8_t* dst, size_t dst_len) {
    if (!src || !dst || src_len == 0u || dst_len == 0u) {
        return false;
    }
    const uint8_t* ip = src;
    const uint8_t* const iend = src + src_len;
    uint8_t* op = dst;
    uint8_t* const oend = dst + dst_len;

    for (;;) {
        if (ip >= iend) {
            return false;
        }
        const uint8_t token = *ip++;
        size_t lit_len = token >> 4;
        if (lit_len == 15u) {
            for (;;) {
                if (ip >= iend) {
                    return false;
                }
                const uint8_t s = *ip++;
                if (lit_len > static_cast<size_t>(oend - op)) {
                    return false;
                }
                lit_len += s;
                if (s != 255u) {
                    break;
                }
            }
        }
        if (lit_len > static_cast<size_t>(iend - ip) ||
            lit_len > static_cast<size_t>(oend - op)) {
            return false;
        }
        if (lit_len <= 16u && static_cast<size_t>(iend - ip) >= 16u &&
            static_cast<size_t>(oend - op) >= 16u) {
            std::memcpy(op, ip, 16u);
            ip += lit_len;
            op += lit_len;
        } else if (lit_len > 0u) {
            while (lit_len >= 16u && static_cast<size_t>(iend - ip) >= 16u &&
                   static_cast<size_t>(oend - op) >= 16u) {
                std::memcpy(op, ip, 16u);
                ip += 16u;
                op += 16u;
                lit_len -= 16u;
            }
            if (lit_len <= 16u && static_cast<size_t>(iend - ip) >= 16u &&
                static_cast<size_t>(oend - op) >= 16u) {
                std::memcpy(op, ip, 16u);
                ip += lit_len;
                op += lit_len;
            } else {
                while (lit_len >= 8u) {
                    std::memcpy(op, ip, 8u);
                    ip += 8u;
                    op += 8u;
                    lit_len -= 8u;
                }
                while (lit_len > 0u) {
                    *op++ = *ip++;
                    --lit_len;
                }
            }
        }
        if (ip == iend) {
            return op == oend;
        }
        if (static_cast<size_t>(iend - ip) < 2u) {
            return false;
        }
        const uint16_t offset = static_cast<uint16_t>(ip[0]) | (static_cast<uint16_t>(ip[1]) << 8);
        ip += 2u;
        if (offset == 0u || static_cast<size_t>(offset) > static_cast<size_t>(op - dst)) {
            return false;
        }

        size_t match_len = (token & 0x0Fu) + 4u;
        if ((token & 0x0Fu) == 15u) {
            for (;;) {
                if (ip >= iend) {
                    return false;
                }
                const uint8_t s = *ip++;
                if (match_len > static_cast<size_t>(oend - op)) {
                    return false;
                }
                match_len += s;
                if (s != 255u) {
                    break;
                }
            }
        }
        if (match_len > static_cast<size_t>(oend - op)) {
            return false;
        }
        const uint8_t* match = op - offset;
        if (offset >= 16u && static_cast<size_t>(oend - op) >= 16u) {
            if (match_len <= 16u) {
                std::memcpy(op, match, 16u);
                op += match_len;
            } else {
                do {
                    std::memcpy(op, match, 16u);
                    op += 16u;
                    match += 16u;
                    match_len -= 16u;
                } while (match_len >= 16u && static_cast<size_t>(oend - op) >= 16u);
                if (match_len > 0u) {
                    if (match_len <= 16u && static_cast<size_t>(oend - op) >= 16u) {
                        std::memcpy(op, match, 16u);
                        op += match_len;
                    } else {
                        while (match_len >= 8u) {
                            std::memcpy(op, match, 8u);
                            op += 8u;
                            match += 8u;
                            match_len -= 8u;
                        }
                        while (match_len > 0u) {
                            *op++ = *match++;
                            --match_len;
                        }
                    }
                }
            }
        } else if (offset == 8u && match_len >= 16u && static_cast<size_t>(oend - op) >= 16u) {
            const uint64_t v = ReadU64LE(match);
            do {
                WriteU64LE(op, v);
                WriteU64LE(op + 8u, v);
                op += 16u;
                match_len -= 16u;
            } while (match_len >= 16u && static_cast<size_t>(oend - op) >= 16u);
            while (match_len >= 8u) {
                WriteU64LE(op, v);
                op += 8u;
                match_len -= 8u;
            }
            while (match_len > 0u) {
                *op++ = *match++;
                --match_len;
            }
        } else if (offset >= 8u) {
            while (match_len >= 8u) {
                std::memcpy(op, match, 8u);
                op += 8u;
                match += 8u;
                match_len -= 8u;
            }
            while (match_len > 0u) {
                *op++ = *match++;
                --match_len;
            }
        } else if (offset == 1u) {
            const uint8_t b = *match;
            if (match_len >= 16u && static_cast<size_t>(oend - op) >= 16u) {
                const uint64_t v = static_cast<uint64_t>(b) * 0x0101010101010101ull;
                do {
                    WriteU64LE(op, v);
                    WriteU64LE(op + 8u, v);
                    op += 16u;
                    match_len -= 16u;
                } while (match_len >= 16u && static_cast<size_t>(oend - op) >= 16u);
            }
            while (match_len > 0u) {
                *op++ = b;
                --match_len;
            }
        } else if (offset == 4u && match_len >= 16u && static_cast<size_t>(oend - op) >= 16u) {
            const uint32_t w = ReadU32LE(match);
            const uint64_t v = (static_cast<uint64_t>(w) << 32) | w;
            do {
                WriteU64LE(op, v);
                WriteU64LE(op + 8u, v);
                op += 16u;
                match_len -= 16u;
            } while (match_len >= 16u && static_cast<size_t>(oend - op) >= 16u);
            while (match_len > 0u) {
                *op++ = *match++;
                --match_len;
            }
        } else if (offset == 2u && match_len >= 16u && static_cast<size_t>(oend - op) >= 16u) {
            uint16_t h = 0;
            std::memcpy(&h, match, sizeof(h));
            const uint64_t v = static_cast<uint64_t>(h) * 0x0001000100010001ull;
            do {
                WriteU64LE(op, v);
                WriteU64LE(op + 8u, v);
                op += 16u;
                match_len -= 16u;
            } while (match_len >= 16u && static_cast<size_t>(oend - op) >= 16u);
            while (match_len > 0u) {
                *op++ = *match++;
                --match_len;
            }
        } else {
            for (size_t i = 0; i < match_len; ++i) {
                op[i] = match[i];
            }
            op += match_len;
        }
    }
}

size_t CompressZstd1(PageCodec::EncoderContext& ctx, const uint8_t* src, uint8_t* dst, size_t dst_cap) {
    ZSTD_CCtx* cctx = static_cast<ZSTD_CCtx*>(ctx.ZstdCCtxRaw());
    if (!cctx || dst_cap == 0u) {
        return 0u;
    }
    const size_t rc = ZSTD_compressCCtx(cctx, dst, dst_cap, src, PageCodec::kPageSize, 1);
    if (ZSTD_isError(rc) || rc == 0u || rc > dst_cap) {
        return 0u;
    }
    return rc;
}

#if defined(__x86_64__) || defined(_M_X64)
MPC_TARGET_AVX2 void StreamCopyColdAvx2(void* dst, const void* src, size_t bytes) {
    uint8_t* d = static_cast<uint8_t*>(dst);
    const uint8_t* s = static_cast<const uint8_t*>(src);
    const uintptr_t misalign = reinterpret_cast<uintptr_t>(d) & 31u;
    if (misalign != 0u) {
        const size_t head = 32u - misalign;
        std::memcpy(d, s, head);
        d += head;
        s += head;
        bytes -= head;
    }
    const uint8_t* const s_end = s + bytes;
    while (bytes >= 128u) {
        if (s + 256u < s_end) {
            _mm_prefetch(reinterpret_cast<const char*>(s + 256u), _MM_HINT_NTA);
            if (s + 320u < s_end) {
                _mm_prefetch(reinterpret_cast<const char*>(s + 320u), _MM_HINT_NTA);
            }
        }
        const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s));
        const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s + 32u));
        const __m256i v2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s + 64u));
        const __m256i v3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s + 96u));
        _mm256_stream_si256(reinterpret_cast<__m256i*>(d), v0);
        _mm256_stream_si256(reinterpret_cast<__m256i*>(d + 32u), v1);
        _mm256_stream_si256(reinterpret_cast<__m256i*>(d + 64u), v2);
        _mm256_stream_si256(reinterpret_cast<__m256i*>(d + 96u), v3);
        d += 128u;
        s += 128u;
        bytes -= 128u;
    }
    while (bytes >= 32u) {
        const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s));
        _mm256_stream_si256(reinterpret_cast<__m256i*>(d), v);
        d += 32u;
        s += 32u;
        bytes -= 32u;
    }
    if (bytes > 0u) {
        std::memcpy(d, s, bytes);
    }
    _mm_sfence();
}
#endif

} // namespace

// ============================================================================
// Digest128Stream
// ============================================================================

void PageCodec::Digest128Stream::Reset() {
    s0 = 0x9e3779b97f4a7c15ull;
    s1 = 0xbf58476d1ce4e5b9ull;
    s2 = 0x94d049bb133111ebull;
    s3 = 0xd6e8feb86659fd93ull;
    total_bytes = 0;
    std::memset(tail, 0, sizeof(tail));
    tail_len = 0;
}

void PageCodec::Digest128Stream::Update(const uint8_t* data, size_t len, bool force_scalar) {
    if (!data || len == 0u) {
        return;
    }
    total_bytes += len;
    if (tail_len > 0u) {
        const size_t take = std::min(len, sizeof(tail) - tail_len);
        std::memcpy(tail + tail_len, data, take);
        tail_len += take;
        data += take;
        len -= take;
        if (tail_len == sizeof(tail)) {
            DigestStep32Scalar(s0, s1, s2, s3, tail);
            tail_len = 0;
        }
    }
    const size_t block_bytes = len & ~size_t(31u);
    if (block_bytes > 0u) {
#if defined(__x86_64__) || defined(_M_X64)
        if (!force_scalar && CpuHasAvx2()) {
            DigestBlocks32Avx2(s0, s1, s2, s3, data, block_bytes);
        } else {
            for (size_t i = 0; i < block_bytes; i += 32u) {
                DigestStep32Scalar(s0, s1, s2, s3, data + i);
            }
        }
#else
        (void)force_scalar;
        for (size_t i = 0; i < block_bytes; i += 32u) {
            DigestStep32Scalar(s0, s1, s2, s3, data + i);
        }
#endif
        data += block_bytes;
        len -= block_bytes;
    }
    if (len > 0u) {
        std::memcpy(tail, data, len);
        tail_len = len;
    }
}

PageCodec::Digest128 PageCodec::Digest128Stream::Finish() const {
    uint64_t ls0 = s0;
    uint64_t ls1 = s1;
    uint64_t ls2 = s2;
    uint64_t ls3 = s3;
    if (tail_len > 0u) {
        uint8_t pad[32]{};
        std::memcpy(pad, tail, tail_len);
        DigestStep32Scalar(ls0, ls1, ls2, ls3, pad);
    }
    uint64_t lo = (ls0 ^ (ls2 * 0x94d049bb133111ebull) ^ total_bytes) + 0x9e3779b97f4a7c15ull;
    lo = (lo ^ (lo >> 30)) * 0xbf58476d1ce4e5b9ull;
    lo = (lo ^ (lo >> 27)) * 0x94d049bb133111ebull;
    lo ^= lo >> 31;
    uint64_t hi = (ls1 ^ (ls3 * 0xbf58476d1ce4e5b9ull) ^ (total_bytes * 0x9e3779b97f4a7c15ull)) +
                  0xd6e8feb86659fd93ull;
    hi = (hi ^ (hi >> 30)) * 0x94d049bb133111ebull;
    hi = (hi ^ (hi >> 27)) * 0xbf58476d1ce4e5b9ull;
    hi ^= hi >> 31;
    return {lo, hi};
}

PageCodec::Digest128 PageCodec::Hash128(const uint8_t* page, bool force_scalar) {
    if (!page) {
        return {};
    }
    Digest128Stream s;
    s.Update(page, kPageSize, force_scalar);
    return s.Finish();
}

void PageCodec::StreamCopyCold(void* dst, const void* src, size_t bytes, bool force_scalar) {
    if (!dst || !src || bytes == 0u) {
        return;
    }
#if defined(__x86_64__) || defined(_M_X64)
    if (!force_scalar && bytes >= 512u && CpuHasAvx2()) {
        StreamCopyColdAvx2(dst, src, bytes);
        return;
    }
#else
    (void)force_scalar;
#endif
    std::memcpy(dst, src, bytes);
}

// ============================================================================
// EncoderContext / DecoderContext
// ============================================================================

PageCodec::EncoderContext::~EncoderContext() {
    Shutdown();
}

bool PageCodec::EncoderContext::Init() {
    if (initialized_) {
        return true;
    }
    const size_t sz = ZSTD_estimateCCtxSize(1);
    if (sz == 0u) {
        return false;
    }
    void* buf = nullptr;
    if (posix_memalign(&buf, 64u, sz) != 0 || !buf) {
        return false;
    }
    ZSTD_CCtx* zc = ZSTD_initStaticCCtx(buf, sz);
    if (!zc) {
        std::free(buf);
        return false;
    }
    cctx_buf_ = buf;
    cctx_ = zc;
    initialized_ = true;
    return true;
}

void PageCodec::EncoderContext::Shutdown() {
    if (cctx_buf_) {
        std::free(cctx_buf_);
        cctx_buf_ = nullptr;
    }
    cctx_ = nullptr;
    initialized_ = false;
}

bool PageCodec::EncoderContext::IsInitialized() const {
    return initialized_ && cctx_ != nullptr;
}

bool PageCodec::DecoderContext::Init() {
    if (dctx_) {
        return true;
    }
    const size_t est = ZSTD_estimateDCtxSize();
    if (est > kZstdDctxWorkspaceBytes) {
        return false;
    }
    dctx_ = ZSTD_initStaticDCtx(zstd_workspace, sizeof(zstd_workspace));
    return dctx_ != nullptr;
}

size_t PageCodec::DecoderContext::ZstdDecompress(void* dst, size_t dst_cap, const void* src, size_t src_len) {
    if (!dctx_ || !dst || !src || src_len == 0u) {
        return 0u;
    }
    const size_t rc = ZSTD_decompressDCtx(static_cast<ZSTD_DCtx*>(dctx_), dst, dst_cap, src, src_len);
    return ZSTD_isError(rc) ? 0u : rc;
}

// ============================================================================
// Public Shuffle / Entropy / Header / Encode / Decode
// ============================================================================

void PageCodec::Shuffle4(const uint8_t* src, uint8_t* dst, bool force_scalar) {
    if (!src || !dst) return;
#if defined(__x86_64__) || defined(_M_X64)
    if (!force_scalar && CpuHasAvx2()) {
        Shuffle4Avx2(src, dst);
        return;
    }
#else
    (void)force_scalar;
#endif
    Shuffle4Scalar(src, dst);
}

void PageCodec::Unshuffle4(const uint8_t* src, uint8_t* dst, bool force_scalar) {
    if (!src || !dst) return;
#if defined(__x86_64__) || defined(_M_X64)
    if (!force_scalar && CpuHasAvx2()) {
        Unshuffle4Avx2(src, dst);
        return;
    }
#else
    (void)force_scalar;
#endif
    Unshuffle4Scalar(src, dst);
}

void PageCodec::Shuffle8(const uint8_t* src, uint8_t* dst, bool force_scalar) {
    if (!src || !dst) return;
#if defined(__x86_64__) || defined(_M_X64)
    if (!force_scalar && CpuHasAvx2()) {
        Shuffle8Avx2(src, dst);
        return;
    }
#else
    (void)force_scalar;
#endif
    Shuffle8Scalar(src, dst);
}

void PageCodec::Unshuffle8(const uint8_t* src, uint8_t* dst, bool force_scalar) {
    if (!src || !dst) return;
#if defined(__x86_64__) || defined(_M_X64)
    if (!force_scalar && CpuHasAvx2()) {
        Unshuffle8Avx2(src, dst);
        return;
    }
#else
    (void)force_scalar;
#endif
    Unshuffle8Scalar(src, dst);
}

PageCodec::EntropySample PageCodec::EstimateEntropy(const uint8_t* page, bool force_scalar) {
    if (!page) {
        return {};
    }
#if defined(__x86_64__) || defined(_M_X64)
    if (!force_scalar && CpuHasAvx2()) {
        return EstimateEntropyAvx2(page);
    }
#else
    (void)force_scalar;
#endif
    return EstimateEntropyScalar(page);
}

bool PageCodec::HasValidMagic(const uint8_t* src, size_t src_len) {
    if (!src || src_len < sizeof(Header)) {
        return false;
    }
    return ReadU32LE(src) == kMagic;
}

bool PageCodec::VerifyHeaderAndPayload(const uint8_t* src, size_t src_len, Header* out_hdr, bool force_scalar) {
    if (!src || src_len < sizeof(Header)) {
        return false;
    }
    Header hdr{};
    std::memcpy(&hdr, src, sizeof(Header));
    if (hdr.magic != kMagic || hdr.version != kVersion || hdr.reserved != 0u) {
        return false;
    }
    if (hdr.tier < static_cast<uint8_t>(Tier::Zero) || hdr.tier > static_cast<uint8_t>(Tier::Zstd)) {
        return false;
    }
    if ((hdr.flags & ~(kFlagShuffled4 | kFlagShuffled8)) != 0u) {
        return false;
    }
    if ((hdr.flags & (kFlagShuffled4 | kFlagShuffled8)) == (kFlagShuffled4 | kFlagShuffled8)) {
        return false;
    }
    if (hdr.tier <= static_cast<uint8_t>(Tier::Sparse64B) && hdr.flags != 0u) {
        return false;
    }
    if (hdr.payload_size != src_len - sizeof(Header)) {
        return false;
    }
    switch (static_cast<Tier>(hdr.tier)) {
        case Tier::Zero:
            if (hdr.payload_size != 0u) return false;
            break;
        case Tier::Uniform32:
            if (hdr.payload_size != 4u) return false;
            break;
        case Tier::Uniform64:
            if (hdr.payload_size != 8u) return false;
            break;
        case Tier::Sparse64B:
            if (hdr.payload_size < kSparseMaskBytes ||
                hdr.payload_size > kSparseMaskBytes + kSparseNumLines * kSparseLineBytes ||
                ((hdr.payload_size - kSparseMaskBytes) % kSparseLineBytes) != 0u) {
                return false;
            }
            break;
        case Tier::Lz4:
        case Tier::Zstd:
            if (hdr.payload_size == 0u || hdr.payload_size > kEncodeScratchBytes) {
                return false;
            }
            break;
        default:
            return false;
    }
    if (ComputeHeaderAndPayloadCrc(src, hdr.payload_size, force_scalar) != hdr.crc32c) {
        return false;
    }
    if (out_hdr) {
        *out_hdr = hdr;
    }
    return true;
}

#if defined(__x86_64__) || defined(_M_X64)
MPC_TARGET_AVX2 PageCodec::EncodeResult EncodePageAvx2(const uint8_t* src_page, uint8_t* dst,
                                                         size_t effective_max, size_t max_payload,
                                                         PageCodec::EncoderContext& ctx,
                                                         PageCodec::Mode mode) {
    const PageCodec::EntropySample sample = EstimateEntropyAvx2Impl(src_page);
    if (sample.high_entropy) {
        return {};
    }

    const size_t sparse_limit =
        (mode == PageCodec::Mode::FastLatency) ? PageCodec::kSparseFastMaxLines : PageCodec::kSparseBalancedMaxLines;
    const PageCodec::EncodeResult tier0 =
        TryEncodeTier0Avx2(src_page, dst, effective_max, sparse_limit, false);
    if (tier0.tier != PageCodec::Tier::Incompressible) {
        return tier0;
    }

    PageCodec::Tier best_tier = PageCodec::Tier::Incompressible;
    uint8_t best_flags = PageCodec::kFlagNone;
    size_t best_sz = 0;

    auto commit_candidate = [&](PageCodec::Tier t, uint8_t fl, size_t sz) {
        std::memcpy(dst + sizeof(PageCodec::Header), ctx.work_scratch, sz);
        best_tier = t;
        best_flags = fl;
        best_sz = sz;
    };

    uint8_t chosen_shuffle = PageCodec::kFlagNone;
    if (sample.try_shuffle8 && !sample.try_shuffle4) {
        chosen_shuffle = PageCodec::kFlagShuffled8;
    } else if (sample.try_shuffle4 && !sample.try_shuffle8) {
        chosen_shuffle = PageCodec::kFlagShuffled4;
    } else if (sample.try_shuffle8 && sample.try_shuffle4) {
        chosen_shuffle = (sample.sum_sq >= 40000u || sample.unique_bytes < 180u)
                             ? PageCodec::kFlagShuffled8
                             : PageCodec::kFlagShuffled4;
    }

    if (mode == PageCodec::Mode::FastLatency) {
        const size_t lz4_sz =
            Lz4CompressBlock(src_page, PageCodec::kPageSize, ctx.work_scratch, max_payload, ctx.lz4_hash);
        if (lz4_sz > 0u) {
            commit_candidate(PageCodec::Tier::Lz4, PageCodec::kFlagNone, lz4_sz);
        }
        if (chosen_shuffle != PageCodec::kFlagNone && (lz4_sz == 0u || lz4_sz > 16384u)) {
            if (chosen_shuffle == PageCodec::kFlagShuffled4) {
                Shuffle4Avx2(src_page, ctx.shuffle_scratch);
            } else {
                Shuffle8Avx2(src_page, ctx.shuffle_scratch);
            }
            const size_t sz = Lz4CompressBlock(ctx.shuffle_scratch, PageCodec::kPageSize, ctx.work_scratch,
                                               max_payload, ctx.lz4_hash);
            if (sz > 0u && (best_sz == 0u || sz + 64u <= lz4_sz)) {
                commit_candidate(PageCodec::Tier::Lz4, chosen_shuffle, sz);
            }
        }
    } else if (mode == PageCodec::Mode::Balanced) {
        const size_t lz4_sz =
            Lz4CompressBlock(src_page, PageCodec::kPageSize, ctx.work_scratch, max_payload, ctx.lz4_hash);
        if (lz4_sz > 0u) {
            if (lz4_sz <= 24576u && chosen_shuffle == PageCodec::kFlagNone) {
                std::memcpy(dst + sizeof(PageCodec::Header), ctx.work_scratch, lz4_sz);
                return StampEncoded(dst, PageCodec::Tier::Lz4, PageCodec::kFlagNone,
                                    static_cast<uint32_t>(lz4_sz), false);
            }
            commit_candidate(PageCodec::Tier::Lz4, PageCodec::kFlagNone, lz4_sz);
        }
        if (lz4_sz == 0u || lz4_sz > 16384u) {
            const size_t zstd_sz = CompressZstd1(ctx, src_page, ctx.work_scratch, max_payload);
            if (zstd_sz > 0u && (best_sz == 0u || zstd_sz + 512u < best_sz)) {
                commit_candidate(PageCodec::Tier::Zstd, PageCodec::kFlagNone, zstd_sz);
            }
        }

        const size_t unshuf_sz = best_sz;
        if (chosen_shuffle != PageCodec::kFlagNone && (best_sz == 0u || best_sz > 16384u)) {
            if (chosen_shuffle == PageCodec::kFlagShuffled4) {
                Shuffle4Avx2(src_page, ctx.shuffle_scratch);
            } else {
                Shuffle8Avx2(src_page, ctx.shuffle_scratch);
            }
            const size_t slz4 = Lz4CompressBlock(ctx.shuffle_scratch, PageCodec::kPageSize, ctx.work_scratch,
                                                 max_payload, ctx.lz4_hash);
            if (slz4 > 0u && (best_sz == 0u || slz4 + 64u <= unshuf_sz)) {
                commit_candidate(PageCodec::Tier::Lz4, chosen_shuffle, slz4);
            }
            const bool shuffled_lz4_helped = (slz4 > 0u) && (lz4_sz == 0u || slz4 + 256u <= lz4_sz);
            if (shuffled_lz4_helped) {
                const size_t szstd = CompressZstd1(ctx, ctx.shuffle_scratch, ctx.work_scratch, max_payload);
                if (szstd > 0u) {
                    const bool lz4_preferred = (slz4 > 0u && slz4 <= szstd + 512u);
                    if (!lz4_preferred) {
                        const size_t margin = (best_tier == PageCodec::Tier::Lz4) ? 512u : 0u;
                        const bool accept = (best_sz == 0u) ||
                                            (best_flags == PageCodec::kFlagNone && szstd + 64u <= unshuf_sz) ||
                                            (best_flags != PageCodec::kFlagNone && szstd + margin < best_sz);
                        if (accept) {
                            commit_candidate(PageCodec::Tier::Zstd, chosen_shuffle, szstd);
                        }
                    }
                }
            }
        }
    } else {
        // Mode::MaxRatio: Tier-0 -> Zstd-1 (plus single selected shuffle if flagged), LZ4 fallback if Zstd-1 doesn't fit.
        const size_t zstd_sz = CompressZstd1(ctx, src_page, ctx.work_scratch, max_payload);
        if (zstd_sz > 0u) {
            commit_candidate(PageCodec::Tier::Zstd, PageCodec::kFlagNone, zstd_sz);
        }
        const size_t unshuf_sz = best_sz;
        if (chosen_shuffle != PageCodec::kFlagNone) {
            if (chosen_shuffle == PageCodec::kFlagShuffled4) {
                Shuffle4Avx2(src_page, ctx.shuffle_scratch);
            } else {
                Shuffle8Avx2(src_page, ctx.shuffle_scratch);
            }
            const size_t sz = CompressZstd1(ctx, ctx.shuffle_scratch, ctx.work_scratch, max_payload);
            if (sz > 0u && (best_sz == 0u || sz + 64u <= unshuf_sz)) {
                commit_candidate(PageCodec::Tier::Zstd, chosen_shuffle, sz);
            }
        }
        if (best_sz == 0u) {
            const size_t lz4_sz =
                Lz4CompressBlock(src_page, PageCodec::kPageSize, ctx.work_scratch, max_payload, ctx.lz4_hash);
            if (lz4_sz > 0u) {
                commit_candidate(PageCodec::Tier::Lz4, PageCodec::kFlagNone, lz4_sz);
            }
            const size_t unshuf_lz4_sz = best_sz;
            if (chosen_shuffle != PageCodec::kFlagNone) {
                if (chosen_shuffle == PageCodec::kFlagShuffled4) {
                    Shuffle4Avx2(src_page, ctx.shuffle_scratch);
                } else {
                    Shuffle8Avx2(src_page, ctx.shuffle_scratch);
                }
                const size_t sz = Lz4CompressBlock(ctx.shuffle_scratch, PageCodec::kPageSize, ctx.work_scratch,
                                                   max_payload, ctx.lz4_hash);
                if (sz > 0u && (best_sz == 0u || sz + 64u <= unshuf_lz4_sz)) {
                    commit_candidate(PageCodec::Tier::Lz4, chosen_shuffle, sz);
                }
            }
        }
    }

    if (best_tier == PageCodec::Tier::Incompressible || best_sz == 0u ||
        sizeof(PageCodec::Header) + best_sz > effective_max) {
        return {};
    }
    return StampEncoded(dst, best_tier, best_flags, static_cast<uint32_t>(best_sz), false);
}
#endif

PageCodec::EncodeResult PageCodec::EncodePage(const uint8_t* src_page, uint8_t* dst, size_t dst_cap,
                                              EncoderContext& ctx, Mode mode, size_t max_accept_bytes,
                                              bool force_scalar) {
    if (!src_page || !dst || dst_cap < sizeof(Header) || max_accept_bytes < sizeof(Header)) {
        return {};
    }
    const size_t effective_max = std::min(dst_cap, max_accept_bytes);
    const size_t max_payload = std::min(effective_max - sizeof(Header), sizeof(ctx.work_scratch));
    if (max_payload == 0u) {
        // Still allow Tier::Zero (0-byte payload) when effective_max == sizeof(Header)
        const EntropySample sample = EstimateEntropy(src_page, force_scalar);
        if (!sample.high_entropy) {
            return TryEncodeTier0Scalar(src_page, dst, effective_max, 0u, force_scalar);
        }
        return {};
    }

#if defined(__x86_64__) || defined(_M_X64)
    if (!force_scalar && CpuHasAvx2()) {
        return EncodePageAvx2(src_page, dst, effective_max, max_payload, ctx, mode);
    }
#endif

    const EntropySample sample = EstimateEntropy(src_page, force_scalar);
    if (sample.high_entropy) {
        return {};
    }

    const size_t sparse_limit = (mode == Mode::FastLatency) ? kSparseFastMaxLines : kSparseBalancedMaxLines;
    const EncodeResult tier0 = TryEncodeTier0Scalar(src_page, dst, effective_max, sparse_limit, force_scalar);
    if (tier0.tier != Tier::Incompressible) {
        return tier0;
    }

    Tier best_tier = Tier::Incompressible;
    uint8_t best_flags = kFlagNone;
    size_t best_sz = 0;

    auto commit_candidate = [&](Tier t, uint8_t fl, size_t sz) {
        std::memcpy(dst + sizeof(Header), ctx.work_scratch, sz);
        best_tier = t;
        best_flags = fl;
        best_sz = sz;
    };

    uint8_t chosen_shuffle = kFlagNone;
    if (sample.try_shuffle8 && !sample.try_shuffle4) {
        chosen_shuffle = kFlagShuffled8;
    } else if (sample.try_shuffle4 && !sample.try_shuffle8) {
        chosen_shuffle = kFlagShuffled4;
    } else if (sample.try_shuffle8 && sample.try_shuffle4) {
        chosen_shuffle = (sample.sum_sq >= 40000u || sample.unique_bytes < 180u) ? kFlagShuffled8 : kFlagShuffled4;
    }

    if (mode == Mode::FastLatency) {
        const size_t lz4_sz = Lz4CompressBlock(src_page, kPageSize, ctx.work_scratch, max_payload, ctx.lz4_hash);
        if (lz4_sz > 0u) {
            commit_candidate(Tier::Lz4, kFlagNone, lz4_sz);
        }
        if (chosen_shuffle != kFlagNone && (lz4_sz == 0u || lz4_sz > 16384u)) {
            if (chosen_shuffle == kFlagShuffled4) {
                Shuffle4(src_page, ctx.shuffle_scratch, force_scalar);
            } else {
                Shuffle8(src_page, ctx.shuffle_scratch, force_scalar);
            }
            const size_t sz = Lz4CompressBlock(ctx.shuffle_scratch, kPageSize, ctx.work_scratch, max_payload,
                                               ctx.lz4_hash);
            if (sz > 0u && (best_sz == 0u || sz + 64u <= lz4_sz)) {
                commit_candidate(Tier::Lz4, chosen_shuffle, sz);
            }
        }
    } else if (mode == Mode::Balanced) {
        const size_t lz4_sz = Lz4CompressBlock(src_page, kPageSize, ctx.work_scratch, max_payload, ctx.lz4_hash);
        if (lz4_sz > 0u) {
            if (lz4_sz <= 24576u && chosen_shuffle == kFlagNone) {
                std::memcpy(dst + sizeof(Header), ctx.work_scratch, lz4_sz);
                return StampEncoded(dst, Tier::Lz4, kFlagNone, static_cast<uint32_t>(lz4_sz), force_scalar);
            }
            commit_candidate(Tier::Lz4, kFlagNone, lz4_sz);
        }
        if (lz4_sz == 0u || lz4_sz > 16384u) {
            const size_t zstd_sz = CompressZstd1(ctx, src_page, ctx.work_scratch, max_payload);
            if (zstd_sz > 0u && (best_sz == 0u || zstd_sz + 512u < best_sz)) {
                commit_candidate(Tier::Zstd, kFlagNone, zstd_sz);
            }
        }

        const size_t unshuf_sz = best_sz;
        if (chosen_shuffle != kFlagNone && (best_sz == 0u || best_sz > 16384u)) {
            if (chosen_shuffle == kFlagShuffled4) {
                Shuffle4(src_page, ctx.shuffle_scratch, force_scalar);
            } else {
                Shuffle8(src_page, ctx.shuffle_scratch, force_scalar);
            }
            const size_t slz4 = Lz4CompressBlock(ctx.shuffle_scratch, kPageSize, ctx.work_scratch, max_payload,
                                                 ctx.lz4_hash);
            if (slz4 > 0u && (best_sz == 0u || slz4 + 64u <= unshuf_sz)) {
                commit_candidate(Tier::Lz4, chosen_shuffle, slz4);
            }
            const bool shuffled_lz4_helped = (slz4 > 0u) && (lz4_sz == 0u || slz4 + 256u <= lz4_sz);
            if (shuffled_lz4_helped) {
                const size_t szstd = CompressZstd1(ctx, ctx.shuffle_scratch, ctx.work_scratch, max_payload);
                if (szstd > 0u) {
                    const bool lz4_preferred = (slz4 > 0u && slz4 <= szstd + 512u);
                    if (!lz4_preferred) {
                        const size_t margin = (best_tier == Tier::Lz4) ? 512u : 0u;
                        const bool accept = (best_sz == 0u) ||
                                            (best_flags == kFlagNone && szstd + 64u <= unshuf_sz) ||
                                            (best_flags != kFlagNone && szstd + margin < best_sz);
                        if (accept) {
                            commit_candidate(Tier::Zstd, chosen_shuffle, szstd);
                        }
                    }
                }
            }
        }
    } else {
        // Mode::MaxRatio: Tier-0 -> Zstd-1 (plus single selected shuffle if flagged), LZ4 fallback if Zstd-1 doesn't fit.
        const size_t zstd_sz = CompressZstd1(ctx, src_page, ctx.work_scratch, max_payload);
        if (zstd_sz > 0u) {
            commit_candidate(Tier::Zstd, kFlagNone, zstd_sz);
        }
        const size_t unshuf_sz = best_sz;
        if (chosen_shuffle != kFlagNone) {
            if (chosen_shuffle == kFlagShuffled4) {
                Shuffle4(src_page, ctx.shuffle_scratch, force_scalar);
            } else {
                Shuffle8(src_page, ctx.shuffle_scratch, force_scalar);
            }
            const size_t sz = CompressZstd1(ctx, ctx.shuffle_scratch, ctx.work_scratch, max_payload);
            if (sz > 0u && (best_sz == 0u || sz + 64u <= unshuf_sz)) {
                commit_candidate(Tier::Zstd, chosen_shuffle, sz);
            }
        }
        if (best_sz == 0u) {
            const size_t lz4_sz = Lz4CompressBlock(src_page, kPageSize, ctx.work_scratch, max_payload, ctx.lz4_hash);
            if (lz4_sz > 0u) {
                commit_candidate(Tier::Lz4, kFlagNone, lz4_sz);
            }
            const size_t unshuf_lz4_sz = best_sz;
            if (chosen_shuffle != kFlagNone) {
                if (chosen_shuffle == kFlagShuffled4) {
                    Shuffle4(src_page, ctx.shuffle_scratch, force_scalar);
                } else {
                    Shuffle8(src_page, ctx.shuffle_scratch, force_scalar);
                }
                const size_t sz = Lz4CompressBlock(ctx.shuffle_scratch, kPageSize, ctx.work_scratch, max_payload,
                                                   ctx.lz4_hash);
                if (sz > 0u && (best_sz == 0u || sz + 64u <= unshuf_lz4_sz)) {
                    commit_candidate(Tier::Lz4, chosen_shuffle, sz);
                }
            }
        }
    }

    if (best_tier == Tier::Incompressible || best_sz == 0u || sizeof(Header) + best_sz > effective_max) {
        return {};
    }
    return StampEncoded(dst, best_tier, best_flags, static_cast<uint32_t>(best_sz), force_scalar);
}

bool PageCodec::DecodePage(const uint8_t* src, size_t src_len, uint8_t* dst_page, size_t dst_cap,
                           DecoderContext* ctx, bool force_scalar) {
    if (!dst_page || dst_cap < kPageSize) {
        return false;
    }
    Header hdr{};
    if (!VerifyHeaderAndPayload(src, src_len, &hdr, force_scalar)) {
        return false;
    }
    const uint8_t* payload = src + sizeof(Header);
    const Tier tier = static_cast<Tier>(hdr.tier);

    switch (tier) {
        case Tier::Zero: {
#if defined(__x86_64__) || defined(_M_X64)
            if (!force_scalar && CpuHasAvx2()) {
                Fill64K64Avx2(dst_page, 0ull);
                return true;
            }
#endif
            std::memset(dst_page, 0, kPageSize);
            return true;
        }
        case Tier::Uniform32: {
            const uint32_t val = ReadU32LE(payload);
#if defined(__x86_64__) || defined(_M_X64)
            if (!force_scalar && CpuHasAvx2()) {
                Fill64K32Avx2(dst_page, val);
                return true;
            }
#endif
            Fill64K32Scalar(dst_page, val);
            return true;
        }
        case Tier::Uniform64: {
            const uint64_t val = ReadU64LE(payload);
#if defined(__x86_64__) || defined(_M_X64)
            if (!force_scalar && CpuHasAvx2()) {
                Fill64K64Avx2(dst_page, val);
                return true;
            }
#endif
            Fill64K64Scalar(dst_page, val);
            return true;
        }
        case Tier::Sparse64B: {
#if defined(__x86_64__) || defined(_M_X64)
            if (!force_scalar && CpuHasAvx2()) {
                return DecodeSparse64BAvx2(payload, hdr.payload_size, dst_page);
            }
#endif
            return DecodeSparse64BScalar(payload, hdr.payload_size, dst_page);
        }
        case Tier::Lz4: {
            if (hdr.flags != kFlagNone) {
                if (!ctx) {
                    return false;
                }
                if (!Lz4DecompressBlock(payload, hdr.payload_size, ctx->unshuffle_scratch, kPageSize)) {
                    return false;
                }
                if (hdr.flags == kFlagShuffled4) {
                    Unshuffle4(ctx->unshuffle_scratch, dst_page, force_scalar);
                    return true;
                }
                if (hdr.flags == kFlagShuffled8) {
                    Unshuffle8(ctx->unshuffle_scratch, dst_page, force_scalar);
                    return true;
                }
                return false;
            }
            return Lz4DecompressBlock(payload, hdr.payload_size, dst_page, kPageSize);
        }
        case Tier::Zstd: {
            if (!ctx || !ctx->IsInitialized()) {
                return false;
            }
            uint8_t* target = (hdr.flags != kFlagNone) ? ctx->unshuffle_scratch : dst_page;
            if (ctx->ZstdDecompress(target, kPageSize, payload, hdr.payload_size) != kPageSize) {
                return false;
            }
            if (hdr.flags == kFlagNone) {
                return true;
            }
            if (hdr.flags == kFlagShuffled4) {
                Unshuffle4(ctx->unshuffle_scratch, dst_page, force_scalar);
                return true;
            }
            if (hdr.flags == kFlagShuffled8) {
                Unshuffle8(ctx->unshuffle_scratch, dst_page, force_scalar);
                return true;
            }
            return false;
        }
        default:
            return false;
    }
}

} // namespace mariachii::memory
