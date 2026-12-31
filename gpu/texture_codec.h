// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include <cstdint>
#include <span>

namespace mariachii::gpu::codec {

struct AstcFootprint {
    uint32_t x;
    uint32_t y;
    constexpr bool Valid() const {
        switch (x) {
        case 4:  return y == 4;
        case 5:  return y == 4 || y == 5;
        case 6:  return y == 5 || y == 6;
        case 8:  return y == 5 || y == 6 || y == 8;
        case 10: return y == 5 || y == 6 || y == 8 || y == 10;
        case 12: return y == 10 || y == 12;
        default: return false;
        }
    }
};

// One tightly packed, row-major LDR slice. The output stores encoded sRGB
// when requested. Sampling performs the transfer function exactly once.
// Invalid block syntax produces opaque magenta. Invalid image bounds reject
// the request before any write. Source and destination must be disjoint.
[[nodiscard]] bool DecodeAstc(std::span<const uint8_t> source, AstcFootprint footprint,
                              uint32_t width, uint32_t height, bool srgb,
                              std::span<uint8_t> rgba);

// Linear sampling precision in UNORM16 storage, including the exact 1.0 endpoint.
[[nodiscard]] bool DecodeAstc16(std::span<const uint8_t> source, AstcFootprint footprint,
                                uint32_t width, uint32_t height, std::span<uint8_t> rgba16);

struct Target {
    bool bc3, wide;
};

// Keep single-page images at source precision within a bounded expansion.
// Large arrays, volumes and sparse allocations retain their normal footprint.
constexpr Target Storage(AstcFootprint fp, uint32_t w, uint32_t h, uint32_t layers, bool srgb) {
    if (!w || !h || !layers || !fp.Valid()) return {};
    const bool direct = uint64_t{w} * h <= 65536u / layers &&
                        (1u + (w-1)/fp.x) * (1u + (h-1)/fp.y) <= 1024u / layers;
    return {!direct && w >= 64u && h >= 64u, direct && !srgb};
}

// Edge texels repeat into incomplete blocks. Output is little-endian BC3.
[[nodiscard]] bool EncodeBc3(std::span<const uint8_t> rgba, uint32_t width, uint32_t height,
                             std::span<uint8_t> blocks);

} // namespace mariachii::gpu::codec
