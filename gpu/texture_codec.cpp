// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "gpu/texture_codec.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstring>

namespace mariachii::gpu::codec {
namespace {

// Independent scalar reference and upload fallback. Khronos Data Format
// Specification 1.4, ASTC. All arithmetic before the RGBA store is integer.
struct Bits {
    uint32_t v[5]{};

    uint32_t Read(unsigned cursor, unsigned width) const {
        const unsigned index = cursor / 32;
        const uint64_t lane = v[index] | (uint64_t{v[index + 1]} << 32);
        return static_cast<uint32_t>(lane >> (cursor & 31)) & ((1u << width) - 1);
    }
    Bits Reverse() const {
        Bits other;
        for (unsigned i = 0; i < 4; ++i) {
            uint32_t w = __builtin_bswap32(v[3 - i]);
            w = ((w & 0x55555555) << 1) | ((w >> 1) & 0x55555555);
            w = ((w & 0x33333333) << 2) | ((w >> 2) & 0x33333333);
            other.v[i] = ((w & 0x0f0f0f0f) << 4) | ((w >> 4) & 0x0f0f0f0f);
        }
        return other;
    }
};

// The color and weight alphabets have the same ordering. Index 0 represents
// two levels. Every third index increases the mantissa by a bit.
struct Alphabet {
    unsigned bits, radix;

    constexpr explicit Alphabet(unsigned level)
        : bits(1 + (level + 1) / 3), radix(1) {
        if (level > 0 && level % 3 != 2) {
            radix = level % 3 == 1 ? 3 : 5;
            bits = level / 3 - (radix == 5 ? 1 : 0);
        }
    }
    constexpr unsigned Size(unsigned count) const {
        return count * bits + (radix == 3 ? (count * 8 + 4) / 5 :
                               radix == 5 ? (count * 7 + 2) / 3 : 0);
    }
};

constexpr unsigned TritGroup(unsigned code) {
    const bool both = (code & 28) == 28;
    const unsigned head = both ? ((code >> 3) & 28) | (code & 3) : code & 31;
    const unsigned high = code >> 5;
    const unsigned tail = both ? 10 : (high & 3) == 3 ? 8 + (high >> 2) :
                          (high & 3) + ((high >> 2) << 2);
    const unsigned a = head & 3, b = (head >> 2) & 3, c = head >> 4;
    const unsigned low = a == 3 ? std::min(b, 2u) + 4 * c + 32 :
                         b == 3 ? a + 40 : a + 4 * b + 16 * c;
    return low | (tail << 6);
}
constexpr unsigned QuintGroup(unsigned code) {
    const unsigned a = code & 7, b = (code >> 3) & 3, c = code >> 5;
    if (a < 5) return a | (b << 3) | (c << 6);
    if (a == 5) return b | (4u << 3) | (c << 6);
    if (c == 0) return 36 | ((a & 1 ? 4 : b) << 6);
    const unsigned low = 2 * (3 - c) + (a & 1);
    return (low == 5 ? b + 32 : low + 8 * b) | (4u << 6);
}

// Unquantization coefficients are indexed by the number of raw bits.
// The low bit reflects the value around the midpoint of the destination range.
template<bool Color>
constexpr unsigned Expand(Alphabet alphabet, unsigned m, unsigned digit) {
    constexpr unsigned width = Color ? 8 : 6;
    constexpr unsigned mask = (1u << width) - 1;
    const unsigned n = alphabet.bits;
    if (alphabet.radix == 1) {
        const unsigned repeated = (m * 0xffffu) / ((1u << n) - 1);
        return repeated >> (16 - width);
    }
    if (n == 0) return (mask * digit + (alphabet.radix >> 1)) / (alphabet.radix - 1);
    unsigned repeated = 0, scale = 0;
    const unsigned suffix = m >> 1;
    if constexpr (Color) {
        if (alphabet.radix == 3) {
            constexpr unsigned factors[] = {0, 204, 93, 44, 22, 11, 5};
            scale = factors[n];
            repeated = n == 2 ? 278 * suffix : n == 3 ? 133 * suffix :
                       n == 4 ? 65 * suffix : n == 5 ? 32 * suffix + (suffix >> 2) :
                       16 * suffix + (suffix >> 4);
        } else {
            constexpr unsigned factors[] = {0, 113, 54, 26, 13, 6};
            scale = factors[n];
            repeated = n == 2 ? 268 * suffix : n == 3 ? 130 * suffix + (suffix >> 1) :
                       n == 4 ? 64 * suffix + (suffix >> 1) : 32 * suffix + (suffix >> 3);
        }
    } else if (alphabet.radix == 3) {
        constexpr unsigned factors[] = {0, 50, 23, 11};
        scale = factors[n];
        repeated = (n == 2 ? 69 : 33) * suffix;
    } else {
        scale = n == 1 ? 28 : 13;
        repeated = 66 * suffix;
    }
    const unsigned invert = 0u - (m & 1);
    return (((scale * digit + repeated) ^ invert) >> 2 & (mask >> 1)) | ((m & 1) << (width - 1));
}

template<bool Color>
void Unpack(const Bits& data, unsigned offset, unsigned count, Alphabet alphabet, uint8_t* out) {
    const bool trits = alphabet.radix == 3;
    const unsigned group = trits ? 5 : alphabet.radix == 5 ? 3 : 1;
    const unsigned digit_bits = trits ? 2 : 3;
    const unsigned n = alphabet.bits;
    const unsigned parts[] = {trits ? 2u : 3u, 2, trits ? 1u : 2u, 2, 1};
    while (count) {
        const unsigned used = std::min(group, count);
        unsigned packed = 0, cursor = 0;
        uint32_t raw[5]{};
        for (unsigned i = 0; i < used; ++i) {
            if (n) raw[i] = data.Read(offset, n);
            offset += n;
            if (group > 1) {
                packed |= data.Read(offset, parts[i]) << cursor;
                cursor += parts[i];
                offset += parts[i];
            }
        }
        const unsigned digits = trits ? TritGroup(packed) : QuintGroup(packed);
        for (unsigned i = 0; i < used; ++i) {
            const unsigned digit = (digits >> (i * digit_bits)) & ((1u << digit_bits) - 1);
            unsigned v = Expand<Color>(alphabet, raw[i], digit);
            if constexpr (!Color) v += (v > 32);
            *out++ = static_cast<uint8_t>(v);
        }
        count -= used;
    }
}

struct Grid {
    unsigned width, height, planes, level;
};
bool DecodeMode(unsigned mode, AstcFootprint footprint, Grid& grid) {
    const unsigned a = (mode >> 5) & 3, b = (mode >> 7) & 3;
    const unsigned selector = (mode >> 2) & 3;
    unsigned range = ((mode >> 4) & 1) + 2 * (mode & 3);
    unsigned high = (mode >> 9) & 1;
    grid.planes = 1 + (mode >> 10);
    if (mode & 3) {
        switch (selector) {
        case 0: grid.width = 4 + b; grid.height = 2 + a; break;
        case 1: grid.width = 8 + b; grid.height = 2 + a; break;
        case 2: grid.width = 2 + a; grid.height = 8 + b; break;
        default:
            grid.width = b >= 2 ? b : 2 + a;
            grid.height = b >= 2 ? 2 + a : 6 + b;
            break;
        }
    } else {
        if (selector == 0) return false;
        range += 2 * selector;
        switch (b) {
        case 0: grid.width = 12; grid.height = 2 + a; break;
        case 1: grid.width = 2 + a; grid.height = 12; break;
        case 2:
            grid.width = 6 + a;
            grid.height = 6 + (mode >> 9);
            high = 0;
            grid.planes = 1;
            break;
        default:
            if (a >= 2) return false;
            grid.width = a ? 10 : 6;
            grid.height = a ? 6 : 10;
            break;
        }
    }
    grid.level = range - 2 + high * 6;
    return grid.width <= footprint.x && grid.height <= footprint.y;
}

using Rgba = std::array<int, 4>;
struct Ramp {
    Rgba a, b;
};
constexpr Rgba kError{255, 0, 255, 255};
Ramp MakeRamp(unsigned mode, const uint8_t* v) {
    if (mode == 0) return {{v[0], v[0], v[0], 255}, {v[1], v[1], v[1], 255}};
    if (mode == 1) {
        const int low = (v[0] >> 2) + (v[1] & 192);
        const int high = std::min(255, low + (v[1] & 63));
        return {{low, low, low, 255}, {high, high, high, 255}};
    }
    if (mode == 6 || mode == 10) {
        const int scale = v[3];
        return {{v[0]*scale >> 8, v[1]*scale >> 8, v[2]*scale >> 8, mode == 10 ? v[4] : 255},
                {v[0], v[1], v[2], mode == 10 ? v[5] : 255}};
    }
    if (mode != 4 && mode != 5 && mode != 8 && mode != 9 && mode != 12 && mode != 13)
        return {kError, kError};
    Ramp ramp{};
    int difference = 0;
    for (unsigned k = 0; k < 4; ++k) {
        if (k == 3 && mode / 4 == 2) {
            ramp.a[3] = ramp.b[3] = 255;
            continue;
        }
        const unsigned i = mode < 6 ? (k == 3 ? 2u : 0u) : 2 * k;
        int a = v[i], b = v[i + 1];
        if (mode & 1) {
            a = (a >> 1) | (b & 128);
            b = a + (((b >> 1) & 63) ^ 32) - 32;
        }
        if (k < 3) difference += b - a;
        ramp.a[k] = a;
        ramp.b[k] = b;
    }
    if (mode >= 8 && difference < 0) {
        std::swap(ramp.a, ramp.b);
        for (unsigned k = 0; k < 2; ++k) {
            ramp.a[k] = (ramp.a[k] + ramp.a[2]) >> 1;
            ramp.b[k] = (ramp.b[k] + ramp.b[2]) >> 1;
        }
    }
    for (int& x : ramp.b) x = std::clamp(x, 0, 255);
    for (int& x : ramp.a) x = std::clamp(x, 0, 255);
    return ramp;
}

struct Layout {
    unsigned dx[4], dy[4], bias[4];
    void Initialize(unsigned seed, unsigned count, bool small) {
        const unsigned key = seed + 1024 * (count - 1);
        uint32_t h = key ^ (key >> 15);
        h *= (1u - 131072u) * 129u * 17u;
        h ^= h >> 5;
        h *= 65537;
        h ^= h >> 7;
        h ^= h >> 3;
        h ^= h << 6;
        h ^= h >> 17;
        const unsigned p = (key & 2) ? 4 : 5, q = count == 3 ? 6 : 5;
        for (unsigned i = 0; i < count; ++i) {
            const unsigned a = (h >> (8 * i)) & 15, b = (h >> (8 * i + 4)) & 15;
            dx[i] = ((a * a) >> ((key & 1) ? p : q)) << small;
            dy[i] = ((b * b) >> ((key & 1) ? q : p)) << small;
            bias[i] = h >> (14 - 4 * i);
        }
    }
    unsigned Select(unsigned count, unsigned x, unsigned y) const {
        unsigned best = 0, highest = 0;
        for (unsigned i = 0; i < count; ++i) {
            const unsigned score = (bias[i] + x * dx[i] + y * dy[i]) & 63;
            if (score > highest) {
                highest = score;
                best = i;
            }
        }
        return best;
    }
};

struct Block {
    Grid grid{};
    uint8_t weights[64]{};
    Ramp endpoints[4]{};
    Layout layout{};
    unsigned count = 0;
    unsigned plane_component = 4;
    Rgba fill{65535, 0, 65535, 65535};

    bool Decode(const Bits& data, AstcFootprint footprint) {
        const unsigned mode = data.Read(0, 11);
        if ((mode & 511) == 508) {
            const unsigned s0 = data.Read(12, 13), s1 = data.Read(25, 13);
            const unsigned t0 = data.Read(38, 13), t1 = data.Read(51, 13);
            const bool unbounded = (s0 & t0 & s1 & t1) == 8191;
            if (data.Read(9, 3) == 6 && (unbounded || (s0 < s1 && t0 < t1))) {
                for (unsigned k = 0; k < 4; ++k) fill[k] = int(data.Read(64 + 16 * k, 16));
            }
            return false;
        }
        if (!DecodeMode(mode, footprint, grid)) return false;
        const unsigned n = grid.width * grid.height * grid.planes;
        const Alphabet weight(grid.level);
        const unsigned bits = weight.Size(n);
        count = data.Read(11, 2) + 1;
        if (n > 64 || bits < 24 || bits > 96 || (count == 4 && grid.planes == 2)) return false;

        unsigned end = 128 - bits;
        const unsigned begin = count == 1 ? 17 : 29;
        unsigned formats[4]{};
        const unsigned selector = data.Read(23, 2);
        if (count == 1 || selector == 0) {
            std::fill_n(formats, count, data.Read(begin - 4, 4));
        } else {
            const unsigned extra = 3 * count - 4;
            end -= extra;
            const unsigned table = data.Read(25, 4) | (data.Read(end, extra) << 4);
            for (unsigned p = 0; p < count; ++p) {
                const unsigned family = selector - 1 + ((table >> p) & 1);
                formats[p] = 4 * family + ((table >> (count + 2 * p)) & 3);
            }
        }
        if (grid.planes == 2) {
            end -= 2;
            plane_component = data.Read(end, 2);
        }
        unsigned values = 0;
        for (unsigned p = 0; p < count; ++p) values += 2 + 2 * (formats[p] >> 2);
        if (values > 18 || end < begin + Alphabet(4).Size(values)) return false;
        unsigned level = 20;
        while (Alphabet(level).Size(values) > end - begin) --level;
        uint8_t colors[18]{};
        Unpack<true>(data, begin, values, Alphabet(level), colors);
        unsigned next = 0;
        for (unsigned p = 0; p < count; ++p) {
            endpoints[p] = MakeRamp(formats[p], colors + next);
            next += 2 + 2 * (formats[p] >> 2);
        }
        Unpack<false>(data.Reverse(), 0, n, weight, weights);
        if (count > 1) layout.Initialize(data.Read(13, 10), count, footprint.x * footprint.y < 31);
        return true;
    }

    unsigned Infill(unsigned s, unsigned t, unsigned plane) const {
        const unsigned col = s >> 4, row = t >> 4;
        const unsigned i = (row * grid.width + col) * grid.planes + plane;
        const unsigned dx = (col + 1 < grid.width) ? grid.planes : 0;
        const unsigned dy = (row + 1 < grid.height) ? grid.width * grid.planes : 0;
        const unsigned x = s & 15, y = t & 15, xy = (x * y + 8) / 16;
        const unsigned sum = weights[i] * (16 + xy - x - y) + weights[i + dx] * (x - xy) +
                             weights[i + dy] * (y - xy) + weights[i + dx + dy] * xy;
        return (sum + 8) >> 4;
    }
};

} // namespace

template<bool Wide>
static bool DecodeSlice(std::span<const uint8_t> source, AstcFootprint footprint, uint32_t width,
                        uint32_t height, bool srgb, std::span<uint8_t> rgba) {
    constexpr size_t bytes = Wide ? 8 : 4;
    auto write = [](uint8_t* out, unsigned k, int lane) {
        if constexpr (Wide) {
            const unsigned channel = static_cast<unsigned>(lane);
            const unsigned shift = std::max(11u, unsigned(std::bit_width(channel))) - 11;
            const uint16_t v = uint16_t(channel == 65535 ? channel : (channel >> shift) << shift);
            std::memcpy(out + 2*k, &v, 2);
        } else {
            out[k] = static_cast<uint8_t>(lane >> 8);
        }
    };
    static_assert(std::endian::native == std::endian::little);
    if (!width || !height || !footprint.Valid() || uint64_t{width} * height > rgba.size() / bytes)
        return false;
    const unsigned bx = footprint.x, by = footprint.y;
    const size_t cols = 1 + (width - 1) / bx, rows = 1 + (height - 1) / by;
    if (cols > source.size() / 16 / rows) return false;
    const unsigned sx = (1024 + bx / 2) / (bx - 1);
    const unsigned sy = (1024 + by / 2) / (by - 1);
    for (size_t r = 0; r < rows; ++r) {
        for (size_t c = 0; c < cols; ++c) {
            Bits data{};
            std::memcpy(data.v, source.data() + 16 * (r * cols + c), 16);
            Block block{};
            const bool ramp = block.Decode(data, footprint);
            const unsigned nx = std::min(bx, width - static_cast<unsigned>(bx * c));
            const unsigned ny = std::min(by, height - static_cast<unsigned>(by * r));
            for (unsigned y = 0; y < ny; ++y) {
                auto* out = rgba.data() + bytes * ((by * r + y) * width + bx * c);
                for (unsigned x = 0; x < nx; ++x, out += bytes) {
                    if (!ramp) {
                        for (unsigned k = 0; k < 4; ++k) write(out, k, block.fill[k]);
                        continue;
                    }
                    const auto& grid = block.grid;
                    const unsigned s = (sx * x * (grid.width - 1) + 32) >> 6;
                    const unsigned t = (sy * y * (grid.height - 1) + 32) >> 6;
                    const unsigned w0 = block.Infill(s, t, 0);
                    const unsigned w1 = grid.planes == 2 ? block.Infill(s, t, 1) : w0;
                    const auto& ep = block.endpoints[block.count == 1 ? 0 : block.layout.Select(block.count, x, y)];
                    for (unsigned k = 0; k < 4; ++k) {
                        const int w = static_cast<int>((k == block.plane_component) ? w1 : w0);
                        const int sum = ep.a[k] * (64 - w) + ep.b[k] * w;
                        const int wide = srgb ? sum * 256 + 8192 : sum * 257;
                        write(out, k, (wide + 32) >> 6);
                    }
                }
            }
        }
    }
    return true;
}

bool DecodeAstc(std::span<const uint8_t> source, AstcFootprint footprint, uint32_t width,
                uint32_t height, bool srgb, std::span<uint8_t> rgba) {
    return DecodeSlice<false>(source, footprint, width, height, srgb, rgba);
}

bool DecodeAstc16(std::span<const uint8_t> source, AstcFootprint footprint, uint32_t width,
                  uint32_t height, std::span<uint8_t> rgba16) {
    return DecodeSlice<true>(source, footprint, width, height, false, rgba16);
}

namespace {
struct Vec3f {
    float r = 0.0f;
    float g = 0.0f;
    float b = 0.0f;
};

constexpr Vec3f operator+(Vec3f a, Vec3f b) { return {a.r + b.r, a.g + b.g, a.b + b.b}; }
constexpr Vec3f operator-(Vec3f a, Vec3f b) { return {a.r - b.r, a.g - b.g, a.b - b.b}; }
constexpr Vec3f operator*(Vec3f a, Vec3f b) { return {a.r * b.r, a.g * b.g, a.b * b.b}; }
constexpr Vec3f operator*(Vec3f a, float s) { return {a.r * s, a.g * s, a.b * s}; }
constexpr Vec3f operator*(float s, Vec3f a) { return {s * a.r, s * a.g, s * a.b}; }
constexpr Vec3f operator/(Vec3f a, float s) { return {a.r / s, a.g / s, a.b / s}; }
constexpr float Dot(Vec3f a, Vec3f b) { return a.r * b.r + a.g * b.g + a.b * b.b; }

Vec3f Steps565(Vec3f e) {
    auto clamp255 = [](float v) { return std::clamp(v, 0.0f, 255.0f); };
    return {
        std::floor(clamp255(e.r) * 31.0f / 255.0f + 0.5f),
        std::floor(clamp255(e.g) * 63.0f / 255.0f + 0.5f),
        std::floor(clamp255(e.b) * 31.0f / 255.0f + 0.5f),
    };
}

Vec3f Widen565(Vec3f s) {
    return {
        s.r * 8.0f + std::floor(s.r * 0.25f),
        s.g * 4.0f + std::floor(s.g * (1.0f / 16.0f)),
        s.b * 8.0f + std::floor(s.b * 0.25f),
    };
}

struct BcFit {
    Vec3f s0;
    Vec3f s1;
    uint32_t places = 0u;
    float error = 0.0f;
};

BcFit PlaceBlock(const Vec3f (&px)[16], Vec3f s0, Vec3f s1) {
    BcFit f{s0, s1, 0u, 0.0f};
    const Vec3f a = Widen565(s0);
    const Vec3f d = Widen565(s1) - a;
    const float l = Dot(d, d);
    const Vec3f along = d * (l > 0.0f ? 3.0f / l : 0.0f);
    const Vec3f third = d / 3.0f;
    for (int i = 0; i < 16; ++i) {
        const Vec3f r = px[i] - a;
        const float k = std::clamp(std::floor(Dot(r, along) + 0.5f), 0.0f, 3.0f);
        const Vec3f e = r - third * k;
        f.error += Dot(e, e);
        f.places |= static_cast<uint32_t>(k) << (2 * i);
    }
    return f;
}

void EncodeTile(const Rgba (&tile)[16], uint8_t* block) {
    Vec3f px[16];
    Vec3f mean{};
    int lo_a = 255, hi_a = 0;
    for (unsigned i = 0; i < 16; ++i) {
        px[i] = {static_cast<float>(tile[i][0]), static_cast<float>(tile[i][1]), static_cast<float>(tile[i][2])};
        mean = mean + px[i];
        lo_a = std::min(lo_a, tile[i][3]);
        hi_a = std::max(hi_a, tile[i][3]);
    }
    mean = mean / 16.0f;

    // Principal axis of the block's RGB covariance via 4 power-iteration steps
    // (mirrors gpu/shaders/bc_encoder.comp EncodeColor4).
    Vec3f diagonal{};
    Vec3f other{};
    for (int i = 0; i < 16; ++i) {
        const Vec3f d = px[i] - mean;
        diagonal = diagonal + d * d;
        other = other + Vec3f{d.r * d.g, d.g * d.b, d.b * d.r};
    }
    const Vec3f r0{diagonal.r, other.r, other.b};
    const Vec3f r1{other.r, diagonal.g, other.g};
    const Vec3f r2{other.b, other.g, diagonal.b};
    Vec3f axis = (diagonal.g >= diagonal.r && diagonal.g >= diagonal.b) ? r1 :
                 (diagonal.r >= diagonal.b) ? r0 : r2;
    for (int i = 0; i < 4; ++i) {
        const Vec3f n{Dot(r0, axis), Dot(r1, axis), Dot(r2, axis)};
        const float m = std::max(std::fabs(n.r), std::max(std::fabs(n.g), std::fabs(n.b)));
        if (m > 1e-6f) axis = n / m;
    }

    BcFit best;
    {
        constexpr Vec3f top{31.0f, 63.0f, 31.0f};
        const Vec3f at{mean.r * 31.0f / 255.0f, mean.g * 63.0f / 255.0f, mean.b * 31.0f / 255.0f};
        const Vec3f below{std::floor(at.r), std::floor(at.g), std::floor(at.b)};
        const Vec3f third{
            std::floor((at.r - below.r) * 3.0f + 0.5f),
            std::floor((at.g - below.g) * 3.0f + 0.5f),
            std::floor((at.b - below.b) * 3.0f + 0.5f),
        };
        const Vec3f s0{
            std::min(below.r + (third.r >= 2.0f ? 1.0f : 0.0f), top.r),
            std::min(below.g + (third.g >= 2.0f ? 1.0f : 0.0f), top.g),
            std::min(below.b + (third.b >= 2.0f ? 1.0f : 0.0f), top.b),
        };
        const Vec3f s1{
            std::min(below.r + (third.r == 1.0f ? 1.0f : 0.0f) + (third.r == 3.0f ? 1.0f : 0.0f), top.r),
            std::min(below.g + (third.g == 1.0f ? 1.0f : 0.0f) + (third.g == 3.0f ? 1.0f : 0.0f), top.g),
            std::min(below.b + (third.b == 1.0f ? 1.0f : 0.0f) + (third.b == 3.0f ? 1.0f : 0.0f), top.b),
        };
        best = PlaceBlock(px, s0, s1);
    }

    const float l = Dot(axis, axis);
    if (l > 1e-9f) {
        float t0 = 1e30f;
        float t1 = -1e30f;
        for (int i = 0; i < 16; ++i) {
            const float t = Dot(px[i] - mean, axis) / l;
            t0 = std::min(t0, t);
            t1 = std::max(t1, t);
        }
        BcFit now = PlaceBlock(px, Steps565(mean + axis * t1), Steps565(mean + axis * t0));
        for (int r = 0; r < 3; ++r) {
            const bool closer = now.error < best.error;
            if (closer) best = now;
            if (r > 0 && !closer) break;
            float aa = 0.0f, ab = 0.0f, bb = 0.0f;
            Vec3f ax{}, bx{};
            for (int i = 0; i < 16; ++i) {
                const float b = static_cast<float>((now.places >> (2 * i)) & 3u) / 3.0f;
                const float a = 1.0f - b;
                aa += a * a;
                ab += a * b;
                bb += b * b;
                ax = ax + a * px[i];
                bx = bx + b * px[i];
            }
            const float det = aa * bb - ab * ab;
            if (std::fabs(det) < 1e-4f) break;
            now = PlaceBlock(px, Steps565((bb * ax - ab * bx) / det), Steps565((aa * bx - ab * ax) / det));
        }
        if (now.error < best.error) best = now;
    }

    uint32_t q0 = (static_cast<uint32_t>(best.s0.r) << 11) | (static_cast<uint32_t>(best.s0.g) << 5) |
                  static_cast<uint32_t>(best.s0.b);
    uint32_t q1 = (static_cast<uint32_t>(best.s1.r) << 11) | (static_cast<uint32_t>(best.s1.g) << 5) |
                  static_cast<uint32_t>(best.s1.b);
    uint32_t color_idx = 0u;
    if (q0 != q1) {
        uint32_t p = best.places;
        if (q0 < q1) {
            std::swap(q0, q1);
            p = ~p;
        }
        const uint32_t lo = p & 0x55555555u;
        const uint32_t hi = (p >> 1) & 0x55555555u;
        color_idx = ((lo ^ hi) << 1) | hi;
    }
    const uint64_t colors = static_cast<uint64_t>(q0 | (q1 << 16)) | (static_cast<uint64_t>(color_idx) << 32);

    uint64_t alpha = static_cast<uint64_t>(hi_a | (lo_a << 8));
    const int span = hi_a - lo_a;
    for (unsigned i = 0; i != 16; ++i) {
        const int step = ((hi_a - tile[i][3]) * 7 + span / 2) / std::max(1, span);
        const uint64_t a = step == 0 ? 0u : step == 7 ? 1u : static_cast<unsigned>(step + 1);
        alpha |= a << (16 + 3 * i);
    }
    std::memcpy(block, &alpha, 8);
    std::memcpy(block + 8, &colors, 8);
}
} // namespace

bool EncodeBc3(std::span<const uint8_t> rgba, uint32_t width, uint32_t height,
               std::span<uint8_t> blocks) {
    if (!width || !height || uint64_t{width} * height > rgba.size()/4) return false;
    const size_t columns = 1u + (width-1u)/4u, rows = 1u + (height-1u)/4u;
    if (columns > blocks.size()/16/rows) return false;
    for (size_t y = 0; y < rows; ++y) {
        for (size_t x = 0; x < columns; ++x) {
            Rgba tile[16];
            for (size_t i = 0; i < 16; ++i) {
                const size_t s = std::min<size_t>(4*x + i%4, width-1);
                const size_t t = std::min<size_t>(4*y + i/4, height-1);
                const uint8_t* src = rgba.data() + 4*(t*width + s);
                tile[i] = {src[0], src[1], src[2], src[3]};
            }
            EncodeTile(tile, blocks.data() + 16*(y*columns + x));
        }
    }
    return true;
}

} // namespace mariachii::gpu::codec
