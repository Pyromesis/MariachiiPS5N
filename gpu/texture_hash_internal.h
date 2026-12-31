// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include <cstdint>
#include <cstddef>
#include <cstring>
#include <algorithm>

namespace mariachii::gpu::texture_internal {

struct StreamHash64 {
    uint64_t h0 = 0x9e3779b97f4a7c15ull;
    uint64_t h1 = 0xbf58476d1ce4e5b9ull;
    uint64_t h2 = 0x94d049bb133111ebull;
    uint64_t h3 = 0xff51afd7ed558ccdull;
    uint64_t total = 0;
    uint8_t tail[32]{};
    uint32_t tail_len = 0;

    static inline uint64_t Mix(uint64_t a, uint64_t b) {
        a ^= b * 0xbf58476d1ce4e5b9ull;
        a = (a << 31) | (a >> 33);
        return a * 0x94d049bb133111ebull;
    }
    inline void Mix32(const uint8_t* ptr) {
        uint64_t w0, w1, w2, w3;
        std::memcpy(&w0, ptr, 8);
        std::memcpy(&w1, ptr + 8u, 8);
        std::memcpy(&w2, ptr + 16u, 8);
        std::memcpy(&w3, ptr + 24u, 8);
        h0 = Mix(h0, w0);
        h1 = Mix(h1, w1);
        h2 = Mix(h2, w2);
        h3 = Mix(h3, w3);
    }
    void Update(const uint8_t* p, size_t n) {
        if (!p || n == 0u) return;
        total += n;
        size_t i = 0;
        if (tail_len > 0u) {
            const size_t need = 32u - tail_len;
            const size_t take = (n < need) ? n : need;
            std::memcpy(tail + tail_len, p, take);
            tail_len += static_cast<uint32_t>(take);
            i += take;
            if (tail_len == 32u) {
                Mix32(tail);
                tail_len = 0u;
            }
        }
        while (i + 32u <= n) {
            Mix32(p + i);
            i += 32u;
        }
        if (i < n) {
            const size_t rem = n - i;
            std::memcpy(tail, p + i, rem);
            tail_len = static_cast<uint32_t>(rem);
        }
    }
    uint64_t Final() const {
        uint64_t r = Mix(Mix(h0, h1), Mix(h2, h3));
        size_t i = 0;
        while (i + 8u <= tail_len) {
            uint64_t w = 0;
            std::memcpy(&w, tail + i, 8);
            r = Mix(r, w);
            i += 8u;
        }
        if (i < tail_len) {
            const uint32_t rem = tail_len - static_cast<uint32_t>(i);
            uint64_t w = 0;
            std::memcpy(&w, tail + i, rem);
            r = Mix(r, w ^ (static_cast<uint64_t>(rem) << 56));
        }
        r = Mix(r, total);
        r ^= r >> 33;
        r *= 0xff51afd7ed558ccdull;
        r ^= r >> 33;
        return r;
    }
};
// Fast 3x64B probe (start, aligned middle, end) for demoted static block-linear BC/ASTC textures.
inline uint64_t ComputeFastProbeHash64(const uint8_t* ptr, size_t len) {
    if (!ptr || len == 0u) return 0ull;
    StreamHash64 sh{};
    if (len <= 192u) {
        sh.Update(ptr, len);
    } else {
        const size_t mid = (len / 2u) & ~size_t(63u);
        sh.Update(ptr, 64u);
        sh.Update(ptr + mid, 64u);
        sh.Update(ptr + (len - 64u), 64u);
    }
    const uint64_t h = sh.Final();
    return (h != 0ull) ? h : 1ull;
}

} // namespace mariachii::gpu::texture_internal
