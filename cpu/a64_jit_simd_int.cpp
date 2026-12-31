// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only


#include "cpu/a64_jit_internal.h"

namespace mariachii::cpu {
using namespace a64_jit_internal;

namespace a64_jit_internal {

void MariachiiSimd3SameInt(CpuState* st, uint32_t insn) {
    const bool is_q = ((insn >> 30) & 1u) != 0;
    const bool is_u = ((insn >> 29) & 1u) != 0;
    const bool is_scalar = ((insn >> 28) & 1u) != 0;
    const uint32_t sz = (insn >> 22) & 3u;
    const uint32_t rm = (insn >> 16) & 31u;
    const uint32_t opc = (insn >> 11) & 0x1Fu;
    const uint32_t rn = (insn >> 5) & 31u;
    const uint32_t rd = insn & 31u;
    uint8_t a[16], b[16], d[16];
    std::memcpy(a, &st->v[rn], 16);
    std::memcpy(b, &st->v[rm], 16);
    std::memcpy(d, &st->v[rd], 16);
    const int esize = 1 << sz;
    const int nbytes = is_scalar ? esize : (is_q ? 16 : 8);
    const int lanes = is_scalar ? 1 : (nbytes / esize);
    const uint64_t emask = (esize == 8) ? ~0ull : ((1ull << (esize * 8)) - 1ull);
    const int bits = esize * 8;
    uint8_t out[16]{};
    bool saturated = false;
    if (!is_scalar && (opc == 0x14u || opc == 0x15u || (opc == 0x17u && !is_u))) {
        const int half = lanes / 2;
        for (int i = 0; i < lanes; ++i) {
            const uint8_t* src = (i < half) ? a : b;
            const int pair_idx = (i < half) ? (i * 2) : ((i - half) * 2);
            uint64_t ua = 0, ub = 0;
            std::memcpy(&ua, src + pair_idx * esize, static_cast<size_t>(esize));
            std::memcpy(&ub, src + (pair_idx + 1) * esize, static_cast<size_t>(esize));
            const int64_t sa = static_cast<int64_t>(ua << (64 - bits)) >> (64 - bits);
            const int64_t sb = static_cast<int64_t>(ub << (64 - bits)) >> (64 - bits);
            uint64_t r = 0;
            if (opc == 0x17u) r = ua + ub; // ADDP
            else if (opc == 0x14u) r = is_u ? (ua > ub ? ua : ub) : static_cast<uint64_t>(sa > sb ? sa : sb); // UMAXP/SMAXP
            else r = is_u ? (ua < ub ? ua : ub) : static_cast<uint64_t>(sa < sb ? sa : sb); // UMINP/SMINP
            r &= emask;
            std::memcpy(out + i * esize, &r, static_cast<size_t>(esize));
        }
        std::memcpy(&st->v[rd], out, 16);
        return;
    }
    for (int i = 0; i < lanes; ++i) {
        uint64_t ua = 0, ub = 0, ud = 0;
        std::memcpy(&ua, a + i * esize, static_cast<size_t>(esize));
        std::memcpy(&ub, b + i * esize, static_cast<size_t>(esize));
        std::memcpy(&ud, d + i * esize, static_cast<size_t>(esize));
        const int64_t sa = static_cast<int64_t>(ua << (64 - bits)) >> (64 - bits);
        const int64_t sb = static_cast<int64_t>(ub << (64 - bits)) >> (64 - bits);
        uint64_t r = 0;
        switch (opc) {
        case 0x00u: { // SHADD / UHADD
            if (is_u) r = static_cast<uint64_t>((static_cast<__uint128_t>(ua) + ub) >> 1);
            else r = static_cast<uint64_t>((static_cast<__int128_t>(sa) + sb) >> 1);
            break;
        }
        case 0x01u: { // SQADD / UQADD
            if (is_u) {
                const __uint128_t s = static_cast<__uint128_t>(ua) + ub;
                if (s > emask) { r = emask; saturated = true; }
                else r = static_cast<uint64_t>(s);
            } else {
                const __int128_t s = static_cast<__int128_t>(sa) + sb;
                const __int128_t smax = (static_cast<__int128_t>(1) << (bits - 1)) - 1;
                const __int128_t smin = -(static_cast<__int128_t>(1) << (bits - 1));
                if (s > smax) { r = static_cast<uint64_t>(smax); saturated = true; }
                else if (s < smin) { r = static_cast<uint64_t>(smin); saturated = true; }
                else r = static_cast<uint64_t>(s);
            }
            break;
        }
        case 0x02u: { // SRHADD / URHADD
            if (is_u) r = static_cast<uint64_t>((static_cast<__uint128_t>(ua) + ub + 1) >> 1);
            else r = static_cast<uint64_t>((static_cast<__int128_t>(sa) + sb + 1) >> 1);
            break;
        }
        case 0x04u: { // SHSUB / UHSUB
            if (is_u) r = static_cast<uint64_t>((static_cast<__int128_t>(ua) - static_cast<__int128_t>(ub)) >> 1);
            else r = static_cast<uint64_t>((static_cast<__int128_t>(sa) - sb) >> 1);
            break;
        }
        case 0x05u: { // SQSUB / UQSUB
            if (is_u) {
                if (ua < ub) { r = 0ull; saturated = true; }
                else r = ua - ub;
            } else {
                const __int128_t s = static_cast<__int128_t>(sa) - sb;
                const __int128_t smax = (static_cast<__int128_t>(1) << (bits - 1)) - 1;
                const __int128_t smin = -(static_cast<__int128_t>(1) << (bits - 1));
                if (s > smax) { r = static_cast<uint64_t>(smax); saturated = true; }
                else if (s < smin) { r = static_cast<uint64_t>(smin); saturated = true; }
                else r = static_cast<uint64_t>(s);
            }
            break;
        }
        case 0x06u: r = (is_u ? (ua > ub) : (sa > sb)) ? emask : 0ull; break;   // CMGT / CMHI
        case 0x07u: r = (is_u ? (ua >= ub) : (sa >= sb)) ? emask : 0ull; break; // CMGE / CMHS
        case 0x0Eu: { // SABD / UABD
            if (is_u) r = (ua >= ub) ? (ua - ub) : (ub - ua);
            else {
                const __int128_t diff = static_cast<__int128_t>(sa) - sb;
                r = static_cast<uint64_t>(diff < 0 ? -diff : diff);
            }
            break;
        }
        case 0x0Fu: { // SABA / UABA
            uint64_t ad = 0;
            if (is_u) ad = (ua >= ub) ? (ua - ub) : (ub - ua);
            else {
                const __int128_t diff = static_cast<__int128_t>(sa) - sb;
                ad = static_cast<uint64_t>(diff < 0 ? -diff : diff);
            }
            r = ud + ad;
            break;
        }
        case 0x11u: r = (is_u ? (ua == ub) : ((ua & ub) != 0)) ? emask : 0ull; break; // CMEQ / CMTST
        case 0x0Cu: r = is_u ? (ua > ub ? ua : ub) : static_cast<uint64_t>(sa > sb ? sa : sb); break; // UMAX/SMAX
        case 0x0Du: r = is_u ? (ua < ub ? ua : ub) : static_cast<uint64_t>(sa < sb ? sa : sb); break; // UMIN/SMIN
        case 0x10u: r = is_u ? (ua - ub) : (ua + ub); break;                    // SUB / ADD
        case 0x13u: // MUL (U=0) / PMUL (U=1, sz=0: 8-bit GF(2) polynomial multiply)
            if (is_u) {
                uint64_t pr = 0;
                for (int bit = 0; bit < bits; ++bit) {
                    if ((ub >> bit) & 1ull) pr ^= (ua << bit);
                }
                r = pr;
            } else {
                r = ua * ub;
            }
            break;
        case 0x12u: r = is_u ? (ud - ua * ub) : (ud + ua * ub); break;          // MLS / MLA
        case 0x08u: // SSHL / USHL
        case 0x09u: // SQSHL / UQSHL
        case 0x0Au: // SRSHL / URSHL
        case 0x0Bu: { // SQRSHL / UQRSHL
            const int sh = static_cast<int8_t>(ub & 0xFFu);
            const bool rounding = (opc == 0x0Au || opc == 0x0Bu);
            const bool saturating = (opc == 0x09u || opc == 0x0Bu);
            if (sh >= 0) {
                if (!saturating) {
                    r = (sh >= bits) ? 0ull : (ua << sh);
                } else if (is_u) {
                    if (ua == 0ull) {
                        r = 0ull;
                    } else if (sh >= bits) {
                        r = emask;
                        saturated = true;
                    } else {
                        const __uint128_t val = static_cast<__uint128_t>(ua) << sh;
                        if (val > emask) { r = emask; saturated = true; }
                        else r = static_cast<uint64_t>(val);
                    }
                } else {
                    const __int128_t smax = (static_cast<__int128_t>(1) << (bits - 1)) - 1;
                    const __int128_t smin = -(static_cast<__int128_t>(1) << (bits - 1));
                    if (sa == 0) {
                        r = 0ull;
                    } else if (sh >= bits) {
                        r = static_cast<uint64_t>(sa > 0 ? smax : smin);
                        saturated = true;
                    } else {
                        const __int128_t val = static_cast<__int128_t>(
                            static_cast<__uint128_t>(static_cast<__int128_t>(sa)) << sh);
                        if (val > smax) { r = static_cast<uint64_t>(smax); saturated = true; }
                        else if (val < smin) { r = static_cast<uint64_t>(smin); saturated = true; }
                        else r = static_cast<uint64_t>(val);
                    }
                }
            } else {
                const int rsh = -sh;
                if (is_u) {
                    if (rsh < bits) {
                        const __uint128_t round = rounding ? (static_cast<__uint128_t>(1) << (rsh - 1)) : 0;
                        r = static_cast<uint64_t>((static_cast<__uint128_t>(ua) + round) >> rsh);
                    } else if (rsh == bits && rounding) {
                        r = (ua >> (bits - 1)) & 1ull;
                    } else {
                        r = 0ull;
                    }
                } else {
                    if (rsh < bits) {
                        const __int128_t round = rounding ? (static_cast<__int128_t>(1) << (rsh - 1)) : 0;
                        r = static_cast<uint64_t>((static_cast<__int128_t>(sa) + round) >> rsh);
                    } else {
                        r = rounding ? 0ull : static_cast<uint64_t>(sa < 0 ? -1ll : 0ll);
                    }
                }
            }
            break;
        }
        case 0x16u: { // SQDMULH (U=0) / SQRDMULH (U=1), sz=1 (16-bit) or sz=2 (32-bit)
            const __int128_t round = is_u ? (static_cast<__int128_t>(1) << (bits - 1)) : 0;
            const __int128_t prod = (static_cast<__int128_t>(sa) * sb * 2 + round) >> bits;
            const __int128_t smax = (static_cast<__int128_t>(1) << (bits - 1)) - 1;
            const __int128_t smin = -(static_cast<__int128_t>(1) << (bits - 1));
            if (prod > smax) { r = static_cast<uint64_t>(smax); saturated = true; }
            else if (prod < smin) { r = static_cast<uint64_t>(smin); saturated = true; }
            else r = static_cast<uint64_t>(prod);
            break;
        }
        default: break;
        }
        r &= emask;
        std::memcpy(out + i * esize, &r, static_cast<size_t>(esize));
    }
    if (saturated) st->fpsr |= fp_exact::kFpsrQc;
    std::memcpy(&st->v[rd], out, 16);
}


void MariachiiSimdDotProd(CpuState* st, uint32_t insn) {
    const bool q = ((insn >> 30) & 1u) != 0;
    const bool is_u = ((insn >> 29) & 1u) != 0;
    const bool by_elem = ((insn >> 24) & 1u) != 0;
    const uint32_t rm = (insn >> 16) & 31u;
    const uint32_t rn = (insn >> 5) & 31u;
    const uint32_t rd = insn & 31u;
    const uint32_t idx = (((insn >> 11) & 1u) << 1) | ((insn >> 21) & 1u);
    uint8_t src_n[16], src_m[16];
    uint32_t dst[4]{}, out[4]{};
    std::memcpy(src_n, &st->v[rn], 16);
    std::memcpy(src_m, &st->v[rm], 16);
    std::memcpy(dst, &st->v[rd], 16);
    const uint32_t lanes = q ? 4u : 2u;
    for (uint32_t i = 0; i < lanes; ++i) {
        uint32_t acc = dst[i];
        const uint32_t m_base = by_elem ? (idx * 4u) : (i * 4u);
        for (uint32_t k = 0; k < 4u; ++k) {
            if (is_u) {
                acc += static_cast<uint32_t>(src_n[i * 4u + k]) *
                       static_cast<uint32_t>(src_m[m_base + k]);
            } else {
                const int32_t a = static_cast<int8_t>(src_n[i * 4u + k]);
                const int32_t b = static_cast<int8_t>(src_m[m_base + k]);
                acc += static_cast<uint32_t>(a * b);
            }
        }
        out[i] = acc;
    }
    std::memcpy(&st->v[rd], out, 16);
}


void MariachiiSimd3Diff(CpuState* st, uint32_t insn) {
    const bool q = ((insn >> 30) & 1u) != 0;
    const bool is_u = ((insn >> 29) & 1u) != 0;
    const uint32_t sz = (insn >> 22) & 3u;
    const uint32_t rm = (insn >> 16) & 31u;
    const uint32_t opc = (insn >> 12) & 0xFu;
    const uint32_t rn = (insn >> 5) & 31u;
    const uint32_t rd = insn & 31u;
    if (sz == 3u && opc == 0xEu && !is_u) {
        uint64_t a = 0, b = 0;
        std::memcpy(&a, reinterpret_cast<const uint8_t*>(&st->v[rn]) + (q ? 8 : 0), 8);
        std::memcpy(&b, reinterpret_cast<const uint8_t*>(&st->v[rm]) + (q ? 8 : 0), 8);
        unsigned __int128 acc = 0;
        const unsigned __int128 wa = a;
        for (int bit = 0; bit < 64; ++bit) {
            if ((b >> bit) & 1ull) acc ^= (wa << bit);
        }
        std::memcpy(&st->v[rd], &acc, 16);
        return;
    }
    if (sz > 2u) return;

    uint8_t s1[16], s2[16], d[16];
    std::memcpy(s1, &st->v[rn], 16);
    std::memcpy(s2, &st->v[rm], 16);
    std::memcpy(d, &st->v[rd], 16);

    const int esize = 1 << sz;
    const int dsize = esize * 2;
    const int lanes = 8 / esize;
    const int part_off = q ? 8 : 0;

    auto read_narrow = [&](const uint8_t* p, int idx) -> uint64_t {
        if (esize == 1) {
            return is_u ? static_cast<uint64_t>(p[part_off + idx])
                        : static_cast<uint64_t>(static_cast<int64_t>(static_cast<int8_t>(p[part_off + idx])));
        } else if (esize == 2) {
            uint16_t v = 0; std::memcpy(&v, p + part_off + idx * 2, 2);
            return is_u ? static_cast<uint64_t>(v)
                        : static_cast<uint64_t>(static_cast<int64_t>(static_cast<int16_t>(v)));
        } else {
            uint32_t v = 0; std::memcpy(&v, p + part_off + idx * 4, 4);
            return is_u ? static_cast<uint64_t>(v)
                        : static_cast<uint64_t>(static_cast<int64_t>(static_cast<int32_t>(v)));
        }
    };
    auto read_wide = [&](const uint8_t* p, int idx) -> uint64_t {
        if (dsize == 2) {
            uint16_t v = 0; std::memcpy(&v, p + idx * 2, 2);
            return is_u ? static_cast<uint64_t>(v)
                        : static_cast<uint64_t>(static_cast<int64_t>(static_cast<int16_t>(v)));
        } else if (dsize == 4) {
            uint32_t v = 0; std::memcpy(&v, p + idx * 4, 4);
            return is_u ? static_cast<uint64_t>(v)
                        : static_cast<uint64_t>(static_cast<int64_t>(static_cast<int32_t>(v)));
        } else {
            uint64_t v = 0; std::memcpy(&v, p + idx * 8, 8);
            return v;
        }
    };
    auto write_wide = [&](uint8_t* p, int idx, uint64_t v) {
        if (dsize == 2) { uint16_t w = static_cast<uint16_t>(v); std::memcpy(p + idx * 2, &w, 2); }
        else if (dsize == 4) { uint32_t w = static_cast<uint32_t>(v); std::memcpy(p + idx * 4, &w, 4); }
        else { std::memcpy(p + idx * 8, &v, 8); }
    };

    if (opc == 0x4u || opc == 0x6u) {
        const bool is_sub = (opc == 0x6u);
        uint8_t out[16]{};
        if (q) std::memcpy(out, d, 8);
        const uint64_t rnd = is_u ? (1ull << (esize * 8 - 1)) : 0ull;
        for (int i = 0; i < lanes; ++i) {
            const uint64_t a = read_wide(s1, i);
            const uint64_t b = read_wide(s2, i);
            const uint64_t r = (is_sub ? (a - b) : (a + b)) + rnd;
            const uint64_t hi = r >> (esize * 8);
            if (esize == 1) out[part_off + i] = static_cast<uint8_t>(hi);
            else if (esize == 2) { uint16_t w = static_cast<uint16_t>(hi); std::memcpy(out + part_off + i * 2, &w, 2); }
            else { uint32_t w = static_cast<uint32_t>(hi); std::memcpy(out + part_off + i * 4, &w, 4); }
        }
        std::memcpy(&st->v[rd], out, 16);
        return;
    }

    uint8_t out[16]{};
    bool saturated = false;
    for (int i = 0; i < lanes; ++i) {
        uint64_t r = 0;
        switch (opc) {
        case 0x0u: r = read_narrow(s1, i) + read_narrow(s2, i); break;
        case 0x1u: r = read_wide(s1, i) + read_narrow(s2, i); break;
        case 0x2u: r = read_narrow(s1, i) - read_narrow(s2, i); break;
        case 0x3u: r = read_wide(s1, i) - read_narrow(s2, i); break;
        case 0x5u: {
            const uint64_t a = read_narrow(s1, i), b = read_narrow(s2, i);
            const uint64_t diff = is_u ? (a >= b ? a - b : b - a)
                                       : static_cast<uint64_t>(static_cast<int64_t>(a) >= static_cast<int64_t>(b)
                                                                   ? (static_cast<int64_t>(a) - static_cast<int64_t>(b))
                                                                   : (static_cast<int64_t>(b) - static_cast<int64_t>(a)));
            r = read_wide(d, i) + diff;
            break;
        }
        case 0x7u: {
            const uint64_t a = read_narrow(s1, i), b = read_narrow(s2, i);
            r = is_u ? (a >= b ? a - b : b - a)
                     : static_cast<uint64_t>(static_cast<int64_t>(a) >= static_cast<int64_t>(b)
                                                 ? (static_cast<int64_t>(a) - static_cast<int64_t>(b))
                                                 : (static_cast<int64_t>(b) - static_cast<int64_t>(a)));
            break;
        }
        case 0x8u: r = read_wide(d, i) + read_narrow(s1, i) * read_narrow(s2, i); break;
        case 0x9u: case 0xBu: case 0xDu: { // SQDMLAL / SQDMLSL / SQDMULL
            const __int128 dp = static_cast<__int128>(2) *
                                static_cast<int64_t>(read_narrow(s1, i)) *
                                static_cast<int64_t>(read_narrow(s2, i));
            const __int128 acc = static_cast<int64_t>(read_wide(d, i));
            if (dsize == 4) {
                int32_t prod = 0;
                if (dp > INT32_MAX) { prod = INT32_MAX; saturated = true; }
                else if (dp < INT32_MIN) { prod = INT32_MIN; saturated = true; }
                else prod = static_cast<int32_t>(dp);
                const __int128 val = (opc == 0xDu) ? static_cast<__int128>(prod)
                                                   : ((opc == 0x9u) ? (acc + prod) : (acc - prod));
                int32_t cl = 0;
                if (val > INT32_MAX) { cl = INT32_MAX; saturated = true; }
                else if (val < INT32_MIN) { cl = INT32_MIN; saturated = true; }
                else cl = static_cast<int32_t>(val);
                r = static_cast<uint32_t>(cl);
            } else {
                int64_t prod = 0;
                if (dp > INT64_MAX) { prod = INT64_MAX; saturated = true; }
                else if (dp < INT64_MIN) { prod = INT64_MIN; saturated = true; }
                else prod = static_cast<int64_t>(dp);
                const __int128 val = (opc == 0xDu) ? static_cast<__int128>(prod)
                                                   : ((opc == 0x9u) ? (acc + prod) : (acc - prod));
                int64_t cl = 0;
                if (val > INT64_MAX) { cl = INT64_MAX; saturated = true; }
                else if (val < INT64_MIN) { cl = INT64_MIN; saturated = true; }
                else cl = static_cast<int64_t>(val);
                r = static_cast<uint64_t>(cl);
            }
            break;
        }
        case 0xAu: r = read_wide(d, i) - read_narrow(s1, i) * read_narrow(s2, i); break;
        case 0xCu: r = read_narrow(s1, i) * read_narrow(s2, i); break;
        case 0xEu: {
            const uint8_t a8 = s1[part_off + i];
            const uint8_t b8 = s2[part_off + i];
            uint16_t res = 0;
            for (int bit = 0; bit < 8; ++bit) {
                if ((b8 >> bit) & 1u) res ^= static_cast<uint16_t>(static_cast<uint16_t>(a8) << bit);
            }
            r = res;
            break;
        }
        default: r = 0; break;
        }
        write_wide(out, i, r);
    }
    if (saturated) st->fpsr |= fp_exact::kFpsrQc;
    std::memcpy(&st->v[rd], out, 16);
}


// AdvSIMD 3-Same FEAT_RDM: SQRDMLAH (bit11=0) / SQRDMLSH (bit11=1), vector (4H/8H/2S/4S) + scalar (H/S)
extern "C" void MariachiiSimd3SameRdm(CpuState* st, uint32_t insn) {
    const bool q = ((insn >> 30) & 1u) != 0;
    const bool is_scalar = ((insn >> 28) & 1u) != 0;
    const uint32_t sz = (insn >> 22) & 3u;
    const uint32_t rm = (insn >> 16) & 31u;
    const bool is_sub = ((insn >> 11) & 1u) != 0;
    const uint32_t rn = (insn >> 5) & 31u;
    const uint32_t rd = insn & 31u;
    uint8_t out[16]{};
    bool saturated = false;
    if (sz == 1u) {
        const int n = is_scalar ? 1 : (q ? 8 : 4);
        int16_t a[8]{}, b[8]{}, d[8]{}, r[8]{};
        std::memcpy(a, &st->v[rn], 16);
        std::memcpy(b, &st->v[rm], 16);
        std::memcpy(d, &st->v[rd], 16);
        for (int i = 0; i < n; ++i) {
            const int64_t prod = 2ll * static_cast<int64_t>(a[i]) * static_cast<int64_t>(b[i]);
            const int64_t acc = (static_cast<int64_t>(d[i]) << 16) + (is_sub ? -prod : prod) + (1ll << 15);
            const int64_t v = acc >> 16;
            if (v > 32767) { r[i] = 32767; saturated = true; }
            else if (v < -32768) { r[i] = -32768; saturated = true; }
            else r[i] = static_cast<int16_t>(v);
        }
        std::memcpy(out, r, static_cast<size_t>(n * 2));
    } else if (sz == 2u) {
        const int n = is_scalar ? 1 : (q ? 4 : 2);
        int32_t a[4]{}, b[4]{}, d[4]{}, r[4]{};
        std::memcpy(a, &st->v[rn], 16);
        std::memcpy(b, &st->v[rm], 16);
        std::memcpy(d, &st->v[rd], 16);
        for (int i = 0; i < n; ++i) {
            const __int128 prod = static_cast<__int128>(2) * static_cast<__int128>(a[i]) * static_cast<__int128>(b[i]);
            const __int128 acc = (static_cast<__int128>(d[i]) << 32) + (is_sub ? -prod : prod) + (static_cast<__int128>(1) << 31);
            const __int128 v = acc >> 32;
            if (v > INT32_MAX) { r[i] = INT32_MAX; saturated = true; }
            else if (v < INT32_MIN) { r[i] = INT32_MIN; saturated = true; }
            else r[i] = static_cast<int32_t>(v);
        }
        std::memcpy(out, r, static_cast<size_t>(n * 4));
    }
    if (saturated) st->fpsr |= fp_exact::kFpsrQc;
    std::memcpy(&st->v[rd], out, 16);
}


void MariachiiSimd2RegMiscInt(CpuState* st, uint32_t insn) {
    const bool q = ((insn >> 30) & 1u) != 0;
    const bool is_u = ((insn >> 29) & 1u) != 0;
    const uint32_t sz = (insn >> 22) & 3u;
    const uint32_t opc = (insn >> 12) & 0x1Fu;
    const uint32_t rn = (insn >> 5) & 31u;
    const uint32_t rd = insn & 31u;
    uint8_t src[16], dst[16]{};
    std::memcpy(src, &st->v[rn], 16);
    if (opc == 0x06u) std::memcpy(dst, &st->v[rd], q ? 16u : 8u);

    const int esize = 1 << sz;
    const int total = q ? 16 : 8;
    const int lanes = total / esize;

    auto read_lane = [&](const uint8_t* p, int idx) -> uint64_t {
        uint64_t v = 0;
        std::memcpy(&v, p + idx * esize, static_cast<size_t>(esize));
        return v;
    };
    auto sign_ext = [&](uint64_t v) -> int64_t {
        if (esize == 1) return static_cast<int8_t>(v);
        if (esize == 2) return static_cast<int16_t>(v);
        if (esize == 4) return static_cast<int32_t>(v);
        return static_cast<int64_t>(v);
    };
    auto write_lane = [&](uint8_t* p, int idx, uint64_t v) {
        std::memcpy(p + idx * esize, &v, static_cast<size_t>(esize));
    };

    if ((opc == 0x02u || opc == 0x06u) && sz <= 2u) {
        const int dsize = esize * 2;
        const int dlanes = total / dsize;
        for (int i = 0; i < dlanes; ++i) {
            uint64_t a = read_lane(src, i * 2), b = read_lane(src, i * 2 + 1);
            uint64_t sum = is_u ? (a + b) : static_cast<uint64_t>(sign_ext(a) + sign_ext(b));
            if (opc == 0x06u) {
                uint64_t prev = 0;
                std::memcpy(&prev, dst + i * dsize, static_cast<size_t>(dsize));
                sum += prev;
            }
            std::memcpy(dst + i * dsize, &sum, static_cast<size_t>(dsize));
        }
        std::memcpy(&st->v[rd], dst, 16);
        return;
    }

    bool saturated = false;
    for (int i = 0; i < lanes; ++i) {
        const uint64_t uv = read_lane(src, i);
        const int64_t sv = sign_ext(uv);
        uint64_t r = 0;
        if (opc == 0x08u) {
            r = (is_u ? (sv >= 0) : (sv > 0)) ? ~0ull : 0ull;
        } else if (opc == 0x09u) {
            r = (is_u ? (sv <= 0) : (sv == 0)) ? ~0ull : 0ull;
        } else if (opc == 0x0Au && !is_u) {
            r = (sv < 0) ? ~0ull : 0ull;
        } else if (opc == 0x0Bu) {
            r = is_u ? static_cast<uint64_t>(-sv) : static_cast<uint64_t>(sv < 0 ? -sv : sv);
        } else if (opc == 0x04u) {
            const int bits = esize * 8;
            if (is_u) {
                r = (uv == 0) ? static_cast<uint64_t>(bits)
                              : static_cast<uint64_t>(__builtin_clzll(uv) - (64 - bits));
            } else {
                const uint64_t sign_bit = (uv >> (bits - 1)) & 1ull;
                int cnt = 0;
                for (int b = bits - 2; b >= 0; --b) {
                    if (((uv >> b) & 1ull) == sign_bit) ++cnt;
                    else break;
                }
                r = static_cast<uint64_t>(cnt);
            }
        } else if (opc == 0x07u) { // SQABS (U=0) / SQNEG (U=1)
            const int bits = esize * 8;
            const int64_t smin = (bits == 64) ? INT64_MIN : -(1ll << (bits - 1));
            const int64_t smax = (bits == 64) ? INT64_MAX : ((1ll << (bits - 1)) - 1ll);
            if (sv == smin) { r = static_cast<uint64_t>(smax); saturated = true; }
            else if (!is_u) r = static_cast<uint64_t>(sv < 0 ? -sv : sv);
            else r = static_cast<uint64_t>(-sv);
        }
        write_lane(dst, i, r);
    }
    if (saturated) st->fpsr |= fp_exact::kFpsrQc;
    std::memcpy(&st->v[rd], dst, 16);
}


// Each adjacent input pair occupies one output lane. Extend the halves
// independently to avoid saturation or cross-lane carry.
void EmitPairwiseLong(CodegenCtx& cx, uint32_t rd, uint32_t rn, uint32_t sz,
                      bool is_u, bool accumulate, bool q) {
    auto& e = cx.e;
    cx.EmitLoadV128(XMM0, rn);
    if (sz == 2) {
        e.Pshufd(XMM1, XMM0, 0xdd);
        e.Pshufd(XMM0, XMM0, 0x88);
        if (is_u) { e.Pmovzxdq(XMM0, XMM0); e.Pmovzxdq(XMM1, XMM1); }
        else { e.Pmovsxdq(XMM0, XMM0); e.Pmovsxdq(XMM1, XMM1); }
    } else {
        e.Movdqa(XMM1, XMM0);
        if (!sz) {
            e.Psllw(XMM0, 8);
            if (is_u) { e.Psrlw(XMM0, 8); e.Psrlw(XMM1, 8); }
            else { e.Psraw(XMM0, 8); e.Psraw(XMM1, 8); }
        } else {
            e.Pslld(XMM0, 16);
            if (is_u) { e.Psrld(XMM0, 16); e.Psrld(XMM1, 16); }
            else { e.Psrad(XMM0, 16); e.Psrad(XMM1, 16); }
        }
    }
    auto add = [&] {
        if (!sz) e.Paddw(XMM0, XMM1);
        else if (sz == 1) e.Paddd(XMM0, XMM1);
        else e.Paddq(XMM0, XMM1);
    };
    add();
    if (accumulate) {
        cx.EmitLoadV128(XMM1, rd);
        add();
    }
    cx.EmitStoreV128(rd, XMM0);
    if (!q) cx.EmitZeroVHi64(rd);
}


// Inline 16-bit SQDMULH / SQRDMULH (XMM0 = a, XMM1 = b) with exact FPSR.QC saturation.
void EmitQdMulH16(CodegenCtx& cx, bool is_round, bool is_q, uint32_t rd) {
    auto& e = cx.e;
    if (is_round) {
        // PMULHRSW(a, b) == 0x8000 iff a == -32768 && b == -32768.
        e.Pmulhrsw(XMM0, XMM1);
        e.Pcmpeqw(XMM2, XMM2);
        e.Psllw(XMM2, 15);
        e.Pcmpeqw(XMM2, XMM0);
        e.Paddw(XMM0, XMM2); // wraps 0x8000 -> 0x7FFF only on saturated lanes
        e.Pmovmskb(RAX, XMM2);
        if (!is_q) e.AndImm32(RAX, 0xFF, false);
        e.Test(RAX, RAX, false);
        const size_t j_nosat = e.JccRel8Placeholder(CC_E);
        e.OrMemImm32(R14, kOffFpsr, fp_exact::kFpsrQc);
        e.PatchRel8(j_nosat, e.Size());
        cx.EmitStoreV128(rd, XMM0);
    } else {
        e.Pcmpeqw(XMM5, XMM5);
        e.Psllw(XMM5, 15);
        e.Movdqa(XMM2, XMM0);
        e.Pcmpeqw(XMM2, XMM5);
        e.Movdqa(XMM3, XMM1);
        e.Pcmpeqw(XMM3, XMM5);
        e.Pand(XMM2, XMM3);
        e.Pmovsxwd(XMM3, XMM0);
        e.Pmovsxwd(XMM4, XMM1);
        e.Pmulld(XMM3, XMM4);
        e.Psrad(XMM3, 15);
        if (is_q) {
            e.Pshufd(XMM0, XMM0, 0xEE);
            e.Pshufd(XMM1, XMM1, 0xEE);
            e.Pmovsxwd(XMM0, XMM0);
            e.Pmovsxwd(XMM1, XMM1);
            e.Pmulld(XMM0, XMM1);
            e.Psrad(XMM0, 15);
        } else {
            e.Pxor(XMM0, XMM0);
        }
        e.Packssdw(XMM3, XMM0);
        e.Pmovmskb(RAX, XMM2);
        if (!is_q) e.AndImm32(RAX, 0xFF, false);
        e.Test(RAX, RAX, false);
        const size_t j_nosat = e.JccRel8Placeholder(CC_E);
        e.OrMemImm32(R14, kOffFpsr, fp_exact::kFpsrQc);
        e.PatchRel8(j_nosat, e.Size());
        cx.EmitStoreV128(rd, XMM3);
    }
    if (!is_q) cx.EmitZeroVHi64(rd);
}


} // namespace a64_jit_internal

InsnEmitStatus A64Jit::TryEmitSimdIntEarlyInsn(InsnEmitCtx& ictx) {
    MARIACHII_UNPACK_INSN_EMIT_CTX(ictx);
        // 28f. AdvSIMD Modified Immediate: MOVI / MVNI / ORR / BIC / FMOV (imm)
        // [31]=0, [30]=Q, [29]=op, [28:19]=0111100000, [11:10]=01
        if ((insn & 0x9FF80C00u) == 0x0F000400u) {
            const bool is_q = ((insn >> 30) & 1u) != 0;
            const uint32_t op = (insn >> 29) & 1u;
            const uint32_t abc = (insn >> 16) & 7u;
            const uint32_t cmode = (insn >> 12) & 0xFu;
            const uint32_t defgh = (insn >> 5) & 0x1Fu;
            const uint32_t rd = insn & 31u;
            const uint32_t imm8 = (abc << 5) | defgh;
            const uint64_t imm64 = AdvSimdExpandImm(op, cmode, imm8);

            const bool is_orr = (op == 0 && (cmode == 1 || cmode == 3 || cmode == 5 || cmode == 7 || cmode == 9 || cmode == 11));
            const bool is_bic = (op == 1 && (cmode == 1 || cmode == 3 || cmode == 5 || cmode == 7 || cmode == 9 || cmode == 11));
            const bool is_mvni = (op == 1 && !is_bic && cmode < 14);
            const uint64_t val = is_mvni ? ~imm64 : imm64;

            if (is_orr || is_bic) {
                const Xmm xd_in = cx.ReadVRef128(rd, XMM1);
                const Xmm xd_out = (cx.IsPinnedV(rd) && is_q) ? cx.PinnedV(rd) : XMM0;
                e.MovImm64(RAX, val);
                e.MovGprToXmm(XMM2, RAX, true);
                if (is_q) e.Punpcklqdq(XMM2, XMM2);
                if (is_orr) e.Vpor(xd_out, xd_in, XMM2);
                else e.Vpandn(xd_out, XMM2, xd_in);
                if (!is_q) {
                    if (cx.IsPinnedV(rd)) e.MovqXmm(cx.PinnedV(rd), XMM0);
                    else { e.MovqXmm(XMM0, XMM0); e.MovdquStore(R14, kOffVMem(rd), XMM0); }
                } else if (!cx.IsPinnedV(rd)) {
                    e.MovdquStore(R14, kOffVMem(rd), XMM0);
                }
            } else if (val == 0ull) {
                if (cx.IsPinnedV(rd)) {
                    e.Pxor(cx.PinnedV(rd), cx.PinnedV(rd));
                } else {
                    e.Pxor(XMM0, XMM0);
                    e.MovdquStore(R14, kOffVMem(rd), XMM0);
                }
            } else if (is_q) {
                const Xmm xd = (cx.IsPinnedV(rd)) ? cx.PinnedV(rd) : XMM0;
                e.MovImm64(RAX, val);
                e.MovGprToXmm(xd, RAX, true);
                e.Punpcklqdq(xd, xd);
                if (!cx.IsPinnedV(rd)) e.MovdquStore(R14, kOffVMem(rd), XMM0);
            } else {
                e.MovImm64(RAX, val);
                cx.EmitStoreGprToV64ZeroHi(rd, RAX);
            }
            return InsnEmitStatus::Continue;
        }

        // 28g. AdvSIMD Bitwise 3-Same: AND/BIC/ORR(MOV)/ORN/EOR/BSL/BIT/BIF (0x0E201C00)
        if ((insn & 0x9F20FC00u) == 0x0E201C00u) {
            const bool is_q = ((insn >> 30) & 1u) != 0;
            const uint32_t u_bit = (insn >> 29) & 1u;
            const uint32_t sz = (insn >> 22) & 3u;
            const uint32_t rm = (insn >> 16) & 31u;
            const uint32_t rn = (insn >> 5) & 31u;
            const uint32_t rd = insn & 31u;
            const uint32_t op = (u_bit << 2) | sz; // 0=AND,1=BIC,2=ORR,3=ORN,4=EOR,5=BSL,6=BIT,7=BIF
            if (op == 2 && rn == rm) { // MOV Vd.16B/8B, Vn.16B/8B
                if (is_q) {
                    if (cx.IsPinnedV(rd) && cx.IsPinnedV(rn)) {
                        e.Movdqa(cx.PinnedV(rd), cx.PinnedV(rn));
                    } else if (cx.IsPinnedV(rd)) {
                        e.MovdquLoad(cx.PinnedV(rd), R14, kOffVMem(rn));
                    } else if (cx.IsPinnedV(rn)) {
                        e.MovdquStore(R14, kOffVMem(rd), cx.PinnedV(rn));
                    } else {
                        e.MovdquLoad(XMM0, R14, kOffVMem(rn));
                        e.MovdquStore(R14, kOffVMem(rd), XMM0);
                    }
                } else {
                    const Xmm xd = (cx.IsPinnedV(rd)) ? cx.PinnedV(rd) : XMM0;
                    cx.EmitLoadVd(xd, rn);
                    if (!cx.IsPinnedV(rd)) e.MovdquStore(R14, kOffVMem(rd), XMM0);
                }
                return InsnEmitStatus::Continue;
            }
            const Xmm xn = cx.ReadVRef128(rn, XMM1);
            const Xmm xm = cx.ReadVRef128(rm, XMM2);
            const Xmm xd_out = (cx.IsPinnedV(rd) && is_q) ? cx.PinnedV(rd) : XMM0;
            switch (op) {
            case 0: e.Vpand(xd_out, xn, xm); break;             // AND: Rn & Rm
            case 1: e.Vpandn(xd_out, xm, xn); break;            // BIC: (~Rm) & Rn
            case 2: e.Vpor(xd_out, xn, xm); break;              // ORR: Rn | Rm
            case 3:                                             // ORN: Rn | ~Rm
                e.Pcmpeqd(XMM0, XMM0);
                e.Vpandn(XMM0, xm, XMM0);
                e.Vpor(xd_out, xn, XMM0);
                break;
            case 4: e.Vpxor(xd_out, xn, xm); break;             // EOR: Rn ^ Rm
            case 5: {                                           // BSL: Rm ^ (Rd & (Rn ^ Rm))
                const Xmm xd_in = cx.ReadVRef128(rd, XMM3);
                e.Vpxor(XMM0, xn, xm);
                e.Vpand(XMM0, XMM0, xd_in);
                e.Vpxor(xd_out, XMM0, xm);
                break;
            }
            case 6: {                                           // BIT: Rd ^ (Rm & (Rn ^ Rd))
                const Xmm xd_in = cx.ReadVRef128(rd, XMM3);
                e.Vpxor(XMM0, xn, xd_in);
                e.Vpand(XMM0, XMM0, xm);
                e.Vpxor(xd_out, XMM0, xd_in);
                break;
            }
            case 7: {                                           // BIF: Rd ^ ((~Rm) & (Rn ^ Rd))
                const Xmm xd_in = cx.ReadVRef128(rd, XMM3);
                e.Vpxor(XMM0, xn, xd_in);
                e.Vpandn(XMM0, xm, XMM0);
                e.Vpxor(xd_out, XMM0, xd_in);
                break;
            }
            default: break;
            }
            if (!is_q) {
                if (cx.IsPinnedV(rd)) e.MovqXmm(cx.PinnedV(rd), XMM0);
                else { e.MovqXmm(XMM0, XMM0); e.MovdquStore(R14, kOffVMem(rd), XMM0); }
            } else if (!cx.IsPinnedV(rd)) {
                e.MovdquStore(R14, kOffVMem(rd), XMM0);
            }
            return InsnEmitStatus::Continue;
        }

        // 28h. AdvSIMD Copy: DUP (general), INS (general), UMOV, SMOV, DUP (element)
        // [31]=0, [30]=Q, [29]=op, [28:21]=01110000, [15]=0, [10]=1
        if ((insn & 0x9FE08400u) == 0x0E000400u) {
            const bool is_q = ((insn >> 30) & 1u) != 0;
            const uint32_t op = (insn >> 29) & 1u;
            const uint32_t imm5 = (insn >> 16) & 0x1Fu;
            const uint32_t imm4 = (insn >> 11) & 0xFu;
            const uint32_t rn = (insn >> 5) & 31u;
            const uint32_t rd = insn & 31u;
            if (imm5 != 0) {
                const uint32_t tz = static_cast<uint32_t>(__builtin_ctz(imm5)); // 0=B, 1=H, 2=S, 3=D
                const uint32_t idx = imm5 >> (tz + 1);
                const int32_t byte_off = static_cast<int32_t>(idx << tz);
                if (op == 0 && imm4 == 1) { // DUP Vd.T, Rn (general)
                    const Xmm xd = (cx.IsPinnedV(rd)) ? cx.PinnedV(rd) : XMM0;
                    if (tz == 2) {
                        const Reg rsrc = cx.ReadGuestRegRef(rn, RAX, false);
                        e.MovGprToXmm(xd, rsrc, false);
                        if (is_q) {
                            e.Pshufd(xd, xd, 0x00);
                        } else {
                            e.Pshufd(XMM0, xd, 0x00);
                            e.MovqXmm(xd, XMM0);
                        }
                        if (!cx.IsPinnedV(rd)) e.MovdquStore(R14, kOffVMem(rd), XMM0);
                        return InsnEmitStatus::Continue;
                    }
                    if (tz == 3) {
                        const Reg rsrc = cx.ReadGuestRegRef(rn, RAX, true);
                        e.MovGprToXmm(xd, rsrc, true);
                        if (is_q) e.Punpcklqdq(xd, xd);
                        if (!cx.IsPinnedV(rd)) e.MovdquStore(R14, kOffVMem(rd), XMM0);
                        return InsnEmitStatus::Continue;
                    }
                    cx.LoadGuestReg(RAX, rn, false);
                    if (tz == 0) { e.Movzx8To32(RAX, RAX); e.MovImm64(RCX, 0x0101010101010101ull); e.Imul(RAX, RCX, true); }
                    else { e.Movzx16To32(RAX, RAX); e.MovImm64(RCX, 0x0001000100010001ull); e.Imul(RAX, RCX, true); }
                    e.MovGprToXmm(xd, RAX, true);
                    if (is_q) e.Punpcklqdq(xd, xd);
                    if (!cx.IsPinnedV(rd)) e.MovdquStore(R14, kOffVMem(rd), XMM0);
                    return InsnEmitStatus::Continue;
                }
                if (op == 0 && imm4 == 3) { // INS Vd.T[idx], Rn (general)
                    if (tz == 2 || tz == 3) {
                        const Reg rsrc = cx.ReadGuestRegRef(rn, RAX, tz == 3);
                        const Xmm xd = (cx.IsPinnedV(rd)) ? cx.PinnedV(rd) : (e.MovdquLoad(XMM0, R14, kOffVMem(rd)), XMM0);
                        if (tz == 2) e.Pinsrd(xd, rsrc, static_cast<uint8_t>(idx));
                        else e.Pinsrq(xd, rsrc, static_cast<uint8_t>(idx));
                        if (!cx.IsPinnedV(rd)) e.MovdquStore(R14, kOffVMem(rd), XMM0);
                        return InsnEmitStatus::Continue;
                    }
                    cx.EmitFlushOneV(rd);
                    cx.LoadGuestReg(RAX, rn, false);
                    const int32_t qoff = (byte_off & 8);
                    const uint8_t bit_shift = static_cast<uint8_t>((byte_off & 7) * 8);
                    const uint64_t mask = (tz == 0 ? 0xFFull : 0xFFFFull) << bit_shift;
                    if (tz == 0) e.Movzx8To32(RAX, RAX); else e.Movzx16To32(RAX, RAX);
                    if (bit_shift != 0) e.ShlImm(RAX, bit_shift, true);
                    e.Load64(RCX, R14, kOffVMem(rd) + qoff);
                    e.MovImm64(RDX, ~mask);
                    e.And(RCX, RDX, true);
                    e.Or(RCX, RAX, true);
                    e.Store64(R14, kOffVMem(rd) + qoff, RCX);
                    cx.EmitReloadOneV(rd);
                    return InsnEmitStatus::Continue;
                }
                if (op == 0 && (imm4 == 7 || imm4 == 5)) { // UMOV (7) / SMOV (5)
                    const bool is_signed = (imm4 == 5);
                    const bool is64_dst = is_q;
                    if (rd == 31u) return InsnEmitStatus::Continue;
                    if (!is_signed && (tz == 2 || tz == 3)) {
                        const Xmm xn = cx.ReadVRef128(rn, XMM0);
                        Reg pinned_d{};
                        if (cx.GetPinnedReg(rd, false, &pinned_d)) {
                            if (tz == 2) e.Pextrd(pinned_d, xn, static_cast<uint8_t>(idx));
                            else e.Pextrq(pinned_d, xn, static_cast<uint8_t>(idx));
                        } else {
                            if (tz == 2) e.Pextrd(RAX, xn, static_cast<uint8_t>(idx));
                            else e.Pextrq(RAX, xn, static_cast<uint8_t>(idx));
                            e.Store64(R14, kOffX(rd), RAX);
                        }
                        return InsnEmitStatus::Continue;
                    }
                    cx.EmitFlushOneV(rn);
                    if (tz == 3) {
                        e.Load64(RAX, R14, kOffVMem(rn) + byte_off);
                    } else if (tz == 2) {
                        e.Load32(RAX, R14, kOffVMem(rn) + byte_off);
                        if (is_signed && is64_dst) e.Movsx32To64(RAX, RAX);
                    } else {
                        const int32_t qoff = (byte_off & 8);
                        const uint8_t bit_shift = static_cast<uint8_t>((byte_off & 7) * 8);
                        e.Load64(RAX, R14, kOffVMem(rn) + qoff);
                        if (bit_shift != 0) e.ShrImm(RAX, bit_shift, true);
                        if (tz == 0) { if (is_signed) e.Movsx8To64(RAX, RAX); else e.Movzx8To32(RAX, RAX); }
                        else { if (is_signed) e.Movsx16To64(RAX, RAX); else e.Movzx16To32(RAX, RAX); }
                    }
                    cx.StoreGuestReg(rd, RAX, is64_dst);
                    return InsnEmitStatus::Continue;
                }
                if (op == 0 && imm4 == 0) { // DUP Vd.T, Vn.T[idx] (element)
                    if (tz == 2 || tz == 3) {
                        const Xmm xn = cx.ReadVRef128(rn, XMM1);
                        const Xmm xd = (cx.IsPinnedV(rd)) ? cx.PinnedV(rd) : XMM0;
                        const uint8_t shuf = (tz == 2)
                                                 ? static_cast<uint8_t>((idx & 3u) * 0x55u)
                                                 : ((idx & 1u) ? 0xEEu : 0x44u);
                        if (is_q) {
                            e.Pshufd(xd, xn, shuf);
                        } else {
                            e.Pshufd(XMM0, xn, shuf);
                            e.MovqXmm(xd, XMM0);
                        }
                        if (!cx.IsPinnedV(rd)) e.MovdquStore(R14, kOffVMem(rd), XMM0);
                        return InsnEmitStatus::Continue;
                    }
                    cx.EmitFlushOneV(rn);
                    const int32_t qoff = (byte_off & 8);
                    const uint8_t bit_shift = static_cast<uint8_t>((byte_off & 7) * 8);
                    e.Load64(RAX, R14, kOffVMem(rn) + qoff);
                    if (bit_shift != 0) e.ShrImm(RAX, bit_shift, true);
                    if (tz == 0) { e.Movzx8To32(RAX, RAX); e.MovImm64(RCX, 0x0101010101010101ull); e.Imul(RAX, RCX, true); }
                    else { e.Movzx16To32(RAX, RAX); e.MovImm64(RCX, 0x0001000100010001ull); e.Imul(RAX, RCX, true); }
                    const Xmm xd = (cx.IsPinnedV(rd)) ? cx.PinnedV(rd) : XMM0;
                    e.MovGprToXmm(xd, RAX, true);
                    if (is_q) e.Punpcklqdq(xd, xd);
                    if (!cx.IsPinnedV(rd)) e.MovdquStore(R14, kOffVMem(rd), XMM0);
                    return InsnEmitStatus::Continue;
                }
                if (op == 1 && is_q) { // INS Vd.T[dst_idx], Vn.T[src_idx]
                    const uint32_t src_idx = imm4 >> tz;
                    if (tz == 2 || tz == 3) {
                        const Xmm xn = cx.ReadVRef128(rn, XMM1);
                        const Xmm xd = (cx.IsPinnedV(rd)) ? cx.PinnedV(rd) : (e.MovdquLoad(XMM0, R14, kOffVMem(rd)), XMM0);
                        if (tz == 2) {
                            e.Vinsertps(xd, xd, xn, static_cast<uint8_t>(((src_idx & 3u) << 6) | ((idx & 3u) << 4)));
                        } else if ((idx & 1u) == 0u) {
                            e.Vshufps(xd, xn, xd, (src_idx & 1u) ? 0xEEu : 0xE4u);
                        } else if ((src_idx & 1u) == 0u) {
                            e.Vpunpcklqdq(xd, xd, xn);
                        } else {
                            e.Vshufps(xd, xd, xn, 0xE4u);
                        }
                        if (!cx.IsPinnedV(rd)) e.MovdquStore(R14, kOffVMem(rd), XMM0);
                        return InsnEmitStatus::Continue;
                    }
                    cx.EmitFlushOneV(rn);
                    if (rd != rn) cx.EmitFlushOneV(rd);
                    const int32_t src_byte_off = static_cast<int32_t>(src_idx << tz);
                    const int32_t src_qoff = (src_byte_off & 8);
                    const uint8_t src_shift = static_cast<uint8_t>((src_byte_off & 7) * 8);
                    e.Load64(RAX, R14, kOffVMem(rn) + src_qoff);
                    if (src_shift != 0) e.ShrImm(RAX, src_shift, true);
                    const int32_t dst_qoff = (byte_off & 8);
                    const uint8_t dst_shift = static_cast<uint8_t>((byte_off & 7) * 8);
                    const uint64_t mask = (tz == 0 ? 0xFFull : 0xFFFFull) << dst_shift;
                    if (tz == 0) e.Movzx8To32(RAX, RAX); else e.Movzx16To32(RAX, RAX);
                    if (dst_shift != 0) e.ShlImm(RAX, dst_shift, true);
                    e.Load64(RCX, R14, kOffVMem(rd) + dst_qoff);
                    e.MovImm64(RDX, ~mask);
                    e.And(RCX, RDX, true);
                    e.Or(RCX, RAX, true);
                    e.Store64(R14, kOffVMem(rd) + dst_qoff, RCX);
                    cx.EmitReloadOneV(rd);
                    return InsnEmitStatus::Continue;
                }
            }
        }
    return InsnEmitStatus::NotHandled;
}

InsnEmitStatus A64Jit::TryEmitSimdIntMidInsn(InsnEmitCtx& ictx) {
    MARIACHII_UNPACK_INSN_EMIT_CTX(ictx);
        // 28l. AdvSIMD 3-Same Integer ADD / SUB (8B/16B/4H/8H/2S/4S/2D) via native SSE2
        if ((insn & 0x9F20FC00u) == 0x0E208400u) {
            const bool is_q = ((insn >> 30) & 1u) != 0;
            const bool is_sub = ((insn >> 29) & 1u) != 0;
            const uint32_t sz = (insn >> 22) & 3u;
            const uint32_t rm = (insn >> 16) & 31u;
            const uint32_t rn = (insn >> 5) & 31u;
            const uint32_t rd = insn & 31u;
            if (is_q || sz < 3u) {
                cx.EmitLoadV128(XMM0, rn);
                cx.EmitLoadV128(XMM1, rm);
                if (sz == 0) { if (is_sub) e.Psubb(XMM0, XMM1); else e.Paddb(XMM0, XMM1); }
                else if (sz == 1) { if (is_sub) e.Psubw(XMM0, XMM1); else e.Paddw(XMM0, XMM1); }
                else if (sz == 2) { if (is_sub) e.Psubd(XMM0, XMM1); else e.Paddd(XMM0, XMM1); }
                else { if (is_sub) e.Psubq(XMM0, XMM1); else e.Paddq(XMM0, XMM1); }
                cx.EmitStoreV128(rd, XMM0);
                if (!is_q) { cx.EmitZeroVHi64(rd); }
                return InsnEmitStatus::Continue;
            }
        }


        // 28m. AdvSIMD Permute: ZIP1/ZIP2/UZP1/UZP2/TRN1/TRN2 (bit 29 == 0; EXT has bit 29 == 1)
        if ((insn & 0xBF208C00u) == 0x0E000800u) {
            const bool is_q = ((insn >> 30) & 1u) != 0;
            const uint32_t sz = (insn >> 22) & 3u;
            const uint32_t rm = (insn >> 16) & 31u;
            const uint32_t opc = (insn >> 12) & 7u; // 1=UZP1, 2=TRN1, 3=ZIP1, 5=UZP2, 6=TRN2, 7=ZIP2
            const uint32_t rn = (insn >> 5) & 31u;
            const uint32_t rd = insn & 31u;
            if (sz == 3 && is_q && (opc == 1 || opc == 2 || opc == 3 || opc == 5 || opc == 6 || opc == 7)) {
                const Xmm xn = cx.ReadVRef128(rn, XMM1);
                const Xmm xm = cx.ReadVRef128(rm, XMM2);
                const Xmm xd = (cx.IsPinnedV(rd)) ? cx.PinnedV(rd) : XMM0;
                if (opc < 5) e.Vpunpcklqdq(xd, xn, xm);
                else e.Vpunpckhqdq(xd, xn, xm);
                if (!cx.IsPinnedV(rd)) e.MovdquStore(R14, kOffVMem(rd), XMM0);
                return InsnEmitStatus::Continue;
            }
            if (sz == 2 && (opc == 1 || opc == 2 || opc == 3 || opc == 5 || opc == 6 || opc == 7)) {
                const Xmm xn = cx.ReadVRef128(rn, XMM1);
                const Xmm xm = cx.ReadVRef128(rm, XMM2);
                const Xmm xd = (cx.IsPinnedV(rd)) ? cx.PinnedV(rd) : XMM0;
                if (!is_q) {
                    e.Vpunpckldq(XMM0, xn, xm);
                    if (opc >= 5) e.Pshufd(XMM0, XMM0, 0xEE);
                    e.MovqXmm(xd, XMM0);
                } else if (opc == 3) { // ZIP1 4S: [rn0, rm0, rn1, rm1]
                    e.Vpunpckldq(xd, xn, xm);
                } else if (opc == 7) { // ZIP2 4S: [rn2, rm2, rn3, rm3]
                    e.Vpunpckhdq(xd, xn, xm);
                } else if (opc == 1) { // UZP1 4S: [rn0, rn2, rm0, rm2]
                    e.Vshufps(xd, xn, xm, 0x88);
                } else if (opc == 5) { // UZP2 4S: [rn1, rn3, rm1, rm3]
                    e.Vshufps(xd, xn, xm, 0xDD);
                } else if (opc == 2) { // TRN1 4S: [rn0, rm0, rn2, rm2]
                    e.Vshufps(XMM0, xn, xm, 0x88);
                    e.Pshufd(xd, XMM0, 0xD8);
                } else { // TRN2 4S: [rn1, rm1, rn3, rm3]
                    e.Vshufps(XMM0, xn, xm, 0xDD);
                    e.Pshufd(xd, XMM0, 0xD8);
                }
                if (!cx.IsPinnedV(rd)) e.MovdquStore(R14, kOffVMem(rd), XMM0);
                return InsnEmitStatus::Continue;
            }
            if (sz < 2 && (opc == 1 || opc == 2 || opc == 3 || opc == 5 || opc == 6 || opc == 7)) {
                cx.EmitLoadV128(XMM0, rn);
                cx.EmitLoadV128(XMM1, rm);
                if (opc == 3u) { // ZIP1
                    if (sz == 0u) e.Punpcklbw(XMM0, XMM1);
                    else e.Punpcklwd(XMM0, XMM1);
                    cx.EmitStoreV128(rd, XMM0);
                    if (!is_q) cx.EmitZeroVHi64(rd);
                } else if (opc == 7u) { // ZIP2
                    if (is_q) {
                        if (sz == 0u) e.Punpckhbw(XMM0, XMM1);
                        else e.Punpckhwd(XMM0, XMM1);
                    } else {
                        e.Psrldq(XMM0, 4);
                        e.Psrldq(XMM1, 4);
                        if (sz == 0u) e.Punpcklbw(XMM0, XMM1);
                        else e.Punpcklwd(XMM0, XMM1);
                    }
                    cx.EmitStoreV128(rd, XMM0);
                    if (!is_q) cx.EmitZeroVHi64(rd);
                } else { // UZP1(1) / UZP2(5) / TRN1(2) / TRN2(6)
                    uint8_t ma[16], mb[16];
                    std::memset(ma, 0x80, 16);
                    std::memset(mb, 0x80, 16);
                    const int esize = 1 << sz;
                    const int total = is_q ? 16 : 8;
                    const int half = (total / esize) / 2;
                    if (opc == 1u || opc == 5u) {
                        const int part = (opc == 5u) ? 1 : 0;
                        for (int i = 0; i < half; ++i) {
                            for (int b = 0; b < esize; ++b) {
                                ma[i * esize + b] = static_cast<uint8_t>((i * 2 + part) * esize + b);
                                mb[(half + i) * esize + b] = static_cast<uint8_t>((i * 2 + part) * esize + b);
                            }
                        }
                    } else {
                        const int part = (opc == 6u) ? 1 : 0;
                        for (int i = 0; i < half; ++i) {
                            for (int b = 0; b < esize; ++b) {
                                ma[(i * 2) * esize + b] = static_cast<uint8_t>((i * 2 + part) * esize + b);
                                mb[(i * 2 + 1) * esize + b] = static_cast<uint8_t>((i * 2 + part) * esize + b);
                            }
                        }
                    }
                    uint64_t alo = 0, ahi = 0, blo = 0, bhi = 0;
                    std::memcpy(&alo, ma, 8); std::memcpy(&ahi, ma + 8, 8);
                    std::memcpy(&blo, mb, 8); std::memcpy(&bhi, mb + 8, 8);
                    EmitLoadConst128(e, XMM2, XMM4, alo, ahi);
                    EmitLoadConst128(e, XMM3, XMM4, blo, bhi);
                    e.Pshufb(XMM0, XMM2);
                    e.Pshufb(XMM1, XMM3);
                    e.Por(XMM0, XMM1);
                    cx.EmitStoreV128(rd, XMM0);
                }
                return InsnEmitStatus::Continue;
            }
        }
    return InsnEmitStatus::NotHandled;
}

InsnEmitStatus A64Jit::TryEmitSimdIntLateInsn(InsnEmitCtx& ictx) {
    MARIACHII_UNPACK_INSN_EMIT_CTX(ictx);
        // 28q. AdvSIMD 3-Same Integer catch-all (vector + scalar: CMGT/CMHI/CMGE/CMHS/CMEQ/CMTST/SMAX/UMAX/SMIN/UMIN/MUL/MLA/MLS/SSHL/USHL/SQSHL/UQSHL/SRSHL/URSHL/SQRSHL/UQRSHL/SQDMULH/SQRDMULH/ADD/SUB/ADDP/SMAXP/UMAXP/SMINP/UMINP)
        if ((insn & 0x9F200400u) == 0x0E200400u || (insn & 0xDF200400u) == 0x5E200400u) {
            const bool is_scalar = ((insn >> 28) & 1u) != 0;
            const uint32_t opc = (insn >> 11) & 0x1Fu;
            const bool is_u_3s = ((insn >> 29) & 1u) != 0;
            const uint32_t sz_3s = (insn >> 22) & 3u;
            const bool is_pairwise = !is_scalar &&
                (((opc == 0x14u || opc == 0x15u) && sz_3s <= 2u) || (opc == 0x17u && !is_u_3s));
            const bool is_qdmulh = (opc == 0x16u && (sz_3s == 1u || sz_3s == 2u));
            if (opc == 0x00u || opc == 0x01u || opc == 0x02u || opc == 0x04u || opc == 0x05u ||
                opc == 0x06u || opc == 0x07u || opc == 0x08u || opc == 0x09u || opc == 0x0Au ||
                opc == 0x0Bu || opc == 0x0Cu || opc == 0x0Du || opc == 0x0Eu || opc == 0x0Fu ||
                opc == 0x10u || opc == 0x11u || opc == 0x12u || opc == 0x13u ||
                is_pairwise || is_qdmulh) {
                const bool is_q = ((insn >> 30) & 1u) != 0;
                const bool is_u = ((insn >> 29) & 1u) != 0;
                const uint32_t sz = (insn >> 22) & 3u;
                const uint32_t rm = (insn >> 16) & 31u;
                const uint32_t rn = (insn >> 5) & 31u;
                const uint32_t rd = insn & 31u;
                bool handled = false;
                if (is_scalar) {
                    // Fall through directly to MariachiiSimd3SameInt (exact scalar lane + upper-bit zeroing)
                } else if (opc == 0x11u && is_u && (sz <= 2u || is_q)) { // CMEQ
                    cx.EmitLoadV128(XMM0, rn);
                    cx.EmitLoadV128(XMM1, rm);
                    if (sz == 0) e.Pcmpeqb(XMM0, XMM1);
                    else if (sz == 1) e.Pcmpeqw(XMM0, XMM1);
                    else if (sz == 2) e.Pcmpeqd(XMM0, XMM1);
                    else e.Pcmpeqq(XMM0, XMM1);
                    cx.EmitStoreV128(rd, XMM0);
                    handled = true;
                } else if (opc == 0x11u && !is_u && (sz <= 2u || is_q)) { // CMTST ((a & b) != 0)
                    cx.EmitLoadV128(XMM0, rn);
                    cx.EmitLoadV128(XMM1, rm);
                    e.Pand(XMM0, XMM1);
                    e.Pxor(XMM1, XMM1);
                    if (sz == 0) e.Pcmpeqb(XMM0, XMM1);
                    else if (sz == 1) e.Pcmpeqw(XMM0, XMM1);
                    else if (sz == 2) e.Pcmpeqd(XMM0, XMM1);
                    else e.Pcmpeqq(XMM0, XMM1);
                    e.Pcmpeqd(XMM2, XMM2);
                    e.Pxor(XMM0, XMM2);
                    cx.EmitStoreV128(rd, XMM0);
                    handled = true;
                } else if (opc == 0x06u && !is_u && sz <= 2u) { // CMGT signed
                    cx.EmitLoadV128(XMM0, rn);
                    cx.EmitLoadV128(XMM1, rm);
                    if (sz == 0) e.Pcmpgtb(XMM0, XMM1);
                    else if (sz == 1) e.Pcmpgtw(XMM0, XMM1);
                    else e.Pcmpgtd(XMM0, XMM1);
                    cx.EmitStoreV128(rd, XMM0);
                    handled = true;
                } else if (opc == 0x06u && is_u && sz <= 2u) { // CMHI unsigned (a > b == max_u(a,b) != b)
                    cx.EmitLoadV128(XMM0, rn);
                    cx.EmitLoadV128(XMM1, rm);
                    if (sz == 0) { e.Pmaxub(XMM0, XMM1); e.Pcmpeqb(XMM0, XMM1); }
                    else if (sz == 1) { e.Pmaxuw(XMM0, XMM1); e.Pcmpeqw(XMM0, XMM1); }
                    else { e.Pmaxud(XMM0, XMM1); e.Pcmpeqd(XMM0, XMM1); }
                    e.Pcmpeqd(XMM2, XMM2);
                    e.Pxor(XMM0, XMM2);
                    cx.EmitStoreV128(rd, XMM0);
                    handled = true;
                } else if (opc == 0x07u && !is_u && sz <= 2u) { // CMGE signed
                    cx.EmitLoadV128(XMM0, rn);
                    cx.EmitLoadV128(XMM1, rm);
                    cx.EmitLoadV128(XMM2, rn);
                    if (sz == 0) { e.Pcmpgtb(XMM0, XMM1); e.Pcmpeqb(XMM2, XMM1); }
                    else if (sz == 1) { e.Pcmpgtw(XMM0, XMM1); e.Pcmpeqw(XMM2, XMM1); }
                    else { e.Pcmpgtd(XMM0, XMM1); e.Pcmpeqd(XMM2, XMM1); }
                    e.Por(XMM0, XMM2);
                    cx.EmitStoreV128(rd, XMM0);
                    handled = true;
                } else if (opc == 0x07u && is_u && sz <= 2u) { // CMHS unsigned (a >= b == max_u(a,b) == a)
                    cx.EmitLoadV128(XMM0, rn);
                    cx.EmitLoadV128(XMM1, rm);
                    cx.EmitLoadV128(XMM2, rn);
                    if (sz == 0) { e.Pmaxub(XMM0, XMM1); e.Pcmpeqb(XMM0, XMM2); }
                    else if (sz == 1) { e.Pmaxuw(XMM0, XMM1); e.Pcmpeqw(XMM0, XMM2); }
                    else { e.Pmaxud(XMM0, XMM1); e.Pcmpeqd(XMM0, XMM2); }
                    cx.EmitStoreV128(rd, XMM0);
                    handled = true;
                } else if (opc == 0x13u && !is_u && (sz == 1u || sz == 2u)) { // MUL H/S
                    cx.EmitLoadV128(XMM0, rn);
                    cx.EmitLoadV128(XMM1, rm);
                    if (sz == 1u) e.Pmullw(XMM0, XMM1); else e.Pmulld(XMM0, XMM1);
                    cx.EmitStoreV128(rd, XMM0);
                    handled = true;
                } else if (opc == 0x12u && (sz == 1u || sz == 2u)) { // MLA/MLS H/S
                    cx.EmitLoadV128(XMM0, rn);
                    cx.EmitLoadV128(XMM1, rm);
                    cx.EmitLoadV128(XMM2, rd);
                    if (sz == 1u) {
                        e.Pmullw(XMM0, XMM1);
                        if (is_u) e.Psubw(XMM2, XMM0); else e.Paddw(XMM2, XMM0);
                    } else {
                        e.Pmulld(XMM0, XMM1);
                        if (is_u) e.Psubd(XMM2, XMM0); else e.Paddd(XMM2, XMM0);
                    }
                    cx.EmitStoreV128(rd, XMM2);
                    handled = true;
                } else if (opc == 0x08u && sz == 2u) { // USHL / SSHL 4S / 2S via AVX2 variable shifts
                    cx.EmitLoadV128(XMM0, rn);
                    cx.EmitLoadV128(XMM1, rm);
                    e.Pslld(XMM1, 24);
                    e.Psrad(XMM1, 24); // sign-extend low byte of each 32-bit lane -> [-128, 127]
                    e.Vpsllvd(XMM2, XMM0, XMM1); // valid for s >= 0; auto-zero for s < 0 (uint32(s) >= 32)
                    e.Pxor(XMM3, XMM3);
                    e.Psubd(XMM3, XMM1); // -s
                    if (is_u) {
                        e.Vpsrlvd(XMM4, XMM0, XMM3); // valid for s <= 0; auto-zero for s > 0
                        e.Por(XMM2, XMM4);
                    } else {
                        e.Vpsravd(XMM4, XMM0, XMM3); // arithmetic right shift for s < 0
                        e.Psrad(XMM1, 31);           // mask = 0xFFFFFFFF where s < 0, else 0
                        e.Pxor(XMM4, XMM2);
                        e.Pand(XMM4, XMM1);
                        e.Pxor(XMM2, XMM4);
                    }
                    cx.EmitStoreV128(rd, XMM2);
                    handled = true;
                } else if ((opc == 0x00u || opc == 0x02u || opc == 0x04u) && sz <= 2u) {
                    // SHADD/UHADD (0x00), SRHADD/URHADD (0x02), SHSUB/UHSUB (0x04) for B/H/S.
                    cx.EmitLoadV128(XMM0, rn);
                    cx.EmitLoadV128(XMM1, rm);
                    auto splat32 = [&](Xmm dst, uint32_t v) {
                        e.MovImm32(RAX, v);
                        e.MovGprToXmm(dst, RAX, false);
                        e.Pshufd(dst, dst, 0);
                    };
                    if (sz <= 1u) {
                        if (opc == 0x02u && is_u) { // URHADD
                            if (sz == 0u) e.Pavgb(XMM0, XMM1);
                            else e.Pavgw(XMM0, XMM1);
                        } else if (opc == 0x00u && is_u) { // UHADD: ~PAVG(~a, ~b)
                            e.Pcmpeqd(XMM2, XMM2);
                            e.Pxor(XMM0, XMM2);
                            e.Pxor(XMM1, XMM2);
                            if (sz == 0u) e.Pavgb(XMM0, XMM1);
                            else e.Pavgw(XMM0, XMM1);
                            e.Pxor(XMM0, XMM2);
                        } else if (opc == 0x00u && !is_u) { // SHADD
                            if (sz == 1u) { // (a & b) + ((a ^ b) >>_s 1)
                                e.Movdqa(XMM2, XMM0);
                                e.Pand(XMM0, XMM1);
                                e.Pxor(XMM2, XMM1);
                                e.Psraw(XMM2, 1);
                                e.Paddw(XMM0, XMM2);
                            } else { // PAVGB(a ^ 0x7F, b ^ 0x7F) ^ 0x7F
                                splat32(XMM2, 0x7F7F7F7Fu);
                                e.Pxor(XMM0, XMM2);
                                e.Pxor(XMM1, XMM2);
                                e.Pavgb(XMM0, XMM1);
                                e.Pxor(XMM0, XMM2);
                            }
                        } else if (opc == 0x02u && !is_u) { // SRHADD: PAVG(a ^ SIGN, b ^ SIGN) ^ SIGN
                            if (sz == 0u) splat32(XMM2, 0x80808080u);
                            else { e.Pcmpeqd(XMM2, XMM2); e.Psllw(XMM2, 15); }
                            e.Pxor(XMM0, XMM2);
                            e.Pxor(XMM1, XMM2);
                            if (sz == 0u) e.Pavgb(XMM0, XMM1);
                            else e.Pavgw(XMM0, XMM1);
                            e.Pxor(XMM0, XMM2);
                        } else if (opc == 0x04u && is_u) { // UHSUB: PAVG(a, ~b) ^ SIGN
                            e.Pcmpeqd(XMM2, XMM2);
                            e.Pxor(XMM1, XMM2);
                            if (sz == 0u) {
                                e.Pavgb(XMM0, XMM1);
                                splat32(XMM2, 0x80808080u);
                            } else {
                                e.Pavgw(XMM0, XMM1);
                                e.Psllw(XMM2, 15);
                            }
                            e.Pxor(XMM0, XMM2);
                        } else { // SHSUB: PAVG(a ^ SIGN, b ^ (SIGN-1)) ^ SIGN
                            if (sz == 0u) {
                                splat32(XMM2, 0x80808080u);
                                splat32(XMM3, 0x7F7F7F7Fu);
                            } else {
                                e.Pcmpeqd(XMM2, XMM2); e.Psllw(XMM2, 15);
                                e.Pcmpeqd(XMM3, XMM3); e.Psrlw(XMM3, 1);
                            }
                            e.Pxor(XMM0, XMM2);
                            e.Pxor(XMM1, XMM3);
                            if (sz == 0u) e.Pavgb(XMM0, XMM1);
                            else e.Pavgw(XMM0, XMM1);
                            e.Pxor(XMM0, XMM2);
                        }
                    } else { // sz == 2 (2S/4S)
                        if (opc == 0x04u) {
                            e.Pcmpeqd(XMM3, XMM3);
                            e.Pxor(XMM1, XMM3);
                        }
                        e.Movdqa(XMM2, XMM0);
                        if (opc == 0x00u) e.Pand(XMM0, XMM1);
                        else e.Por(XMM0, XMM1);
                        e.Pxor(XMM2, XMM1);
                        if (is_u) e.Psrld(XMM2, 1);
                        else e.Psrad(XMM2, 1);
                        if (opc == 0x00u) e.Paddd(XMM0, XMM2);
                        else e.Psubd(XMM0, XMM2);
                        if (opc == 0x04u && is_u) {
                            e.Pcmpeqd(XMM3, XMM3);
                            e.Pslld(XMM3, 31);
                            e.Pxor(XMM0, XMM3);
                        }
                    }
                    cx.EmitStoreV128(rd, XMM0);
                    handled = true;
                } else if ((opc == 0x01u || opc == 0x05u) && (sz == 0u || sz == 1u)) { // UQADD/SQADD/UQSUB/SQSUB B/H (+ exact FPSR.QC)
                    cx.EmitLoadV128(XMM0, rn);
                    cx.EmitLoadV128(XMM1, rm);
                    e.Movdqa(XMM2, XMM0);
                    if (opc == 0x01u) {
                        if (sz == 0u) {
                            if (is_u) e.Paddusb(XMM0, XMM1); else e.Paddsb(XMM0, XMM1);
                            e.Paddb(XMM2, XMM1);
                            e.Pcmpeqb(XMM2, XMM0);
                        } else {
                            if (is_u) e.Paddusw(XMM0, XMM1); else e.Paddsw(XMM0, XMM1);
                            e.Paddw(XMM2, XMM1);
                            e.Pcmpeqw(XMM2, XMM0);
                        }
                    } else {
                        if (sz == 0u) {
                            if (is_u) e.Psubusb(XMM0, XMM1); else e.Psubsb(XMM0, XMM1);
                            e.Psubb(XMM2, XMM1);
                            e.Pcmpeqb(XMM2, XMM0);
                        } else {
                            if (is_u) e.Psubusw(XMM0, XMM1); else e.Psubsw(XMM0, XMM1);
                            e.Psubw(XMM2, XMM1);
                            e.Pcmpeqw(XMM2, XMM0);
                        }
                    }
                    e.Pmovmskb(RAX, XMM2);
                    if (!is_q) {
                        e.AndImm32(RAX, 0xFF, false);
                        e.CmpImm32(RAX, 0xFF, false);
                    } else {
                        e.CmpImm32(RAX, 0xFFFF, false);
                    }
                    const size_t j_nosat = e.JccRel8Placeholder(CC_E);
                    e.OrMemImm32(R14, kOffFpsr, fp_exact::kFpsrQc);
                    e.PatchRel8(j_nosat, e.Size());
                    cx.EmitStoreV128(rd, XMM0);
                    handled = true;
                } else if ((opc == 0x0Eu || opc == 0x0Fu) && sz <= 2u) { // UABD/SABD/UABA/SABA B/H/S: max - min avoids signed overflow
                    cx.EmitLoadV128(XMM0, rn);
                    cx.EmitLoadV128(XMM1, rm);
                    e.Movdqa(XMM2, XMM0);
                    if (sz == 0u) {
                        if (is_u) { e.Pmaxub(XMM0, XMM1); e.Pminub(XMM2, XMM1); }
                        else { e.Pmaxsb(XMM0, XMM1); e.Pminsb(XMM2, XMM1); }
                        e.Psubb(XMM0, XMM2);
                    } else if (sz == 1u) {
                        if (is_u) { e.Pmaxuw(XMM0, XMM1); e.Pminuw(XMM2, XMM1); }
                        else { e.Pmaxsw(XMM0, XMM1); e.Pminsw(XMM2, XMM1); }
                        e.Psubw(XMM0, XMM2);
                    } else {
                        if (is_u) { e.Pmaxud(XMM0, XMM1); e.Pminud(XMM2, XMM1); }
                        else { e.Pmaxsd(XMM0, XMM1); e.Pminsd(XMM2, XMM1); }
                        e.Psubd(XMM0, XMM2);
                    }
                    if (opc == 0x0Fu) {
                        cx.EmitLoadV128(XMM3, rd);
                        if (sz == 0u) e.Paddb(XMM0, XMM3);
                        else if (sz == 1u) e.Paddw(XMM0, XMM3);
                        else e.Paddd(XMM0, XMM3);
                    }
                    cx.EmitStoreV128(rd, XMM0);
                    handled = true;
                } else if ((opc == 0x0Cu || opc == 0x0Du) && sz <= 2u) { // SMAX/UMAX/SMIN/UMIN
                    cx.EmitLoadV128(XMM0, rn);
                    cx.EmitLoadV128(XMM1, rm);
                    if (opc == 0x0Cu) {
                        if (sz == 0) { if (is_u) e.Pmaxub(XMM0, XMM1); else e.Pmaxsb(XMM0, XMM1); }
                        else if (sz == 1) { if (is_u) e.Pmaxuw(XMM0, XMM1); else e.Pmaxsw(XMM0, XMM1); }
                        else { if (is_u) e.Pmaxud(XMM0, XMM1); else e.Pmaxsd(XMM0, XMM1); }
                    } else {
                        if (sz == 0) { if (is_u) e.Pminub(XMM0, XMM1); else e.Pminsb(XMM0, XMM1); }
                        else if (sz == 1) { if (is_u) e.Pminuw(XMM0, XMM1); else e.Pminsw(XMM0, XMM1); }
                        else { if (is_u) e.Pminud(XMM0, XMM1); else e.Pminsd(XMM0, XMM1); }
                    }
                    cx.EmitStoreV128(rd, XMM0);
                    handled = true;
                } else if (opc == 0x16u && sz == 1u) { // SQDMULH / SQRDMULH 4H/8H
                    cx.EmitLoadV128(XMM0, rn);
                    cx.EmitLoadV128(XMM1, rm);
                    EmitQdMulH16(cx, is_u, is_q, rd);
                    return InsnEmitStatus::Continue;
                } else if (opc == 0x17u && !is_u && (sz <= 2u || is_q)) { // ADDP B/H/S/D
                    cx.EmitLoadV128(XMM0, rn);
                    cx.EmitLoadV128(XMM1, rm);
                    if (sz == 0u) {
                        if (is_q) {
                            EmitLoadConst128(e, XMM4, XMM5, 0x0E0C0A0806040200ull, 0x8080808080808080ull);
                            EmitLoadConst128(e, XMM5, XMM2, 0x0F0D0B0907050301ull, 0x8080808080808080ull);
                            e.Movdqa(XMM2, XMM0); e.Pshufb(XMM2, XMM4);
                            e.Movdqa(XMM3, XMM1); e.Pshufb(XMM3, XMM4);
                            e.Punpcklqdq(XMM2, XMM3);
                            e.Pshufb(XMM0, XMM5);
                            e.Pshufb(XMM1, XMM5);
                            e.Punpcklqdq(XMM0, XMM1);
                            e.Paddb(XMM0, XMM2);
                        } else {
                            e.Punpcklqdq(XMM0, XMM1);
                            EmitLoadConst128(e, XMM4, XMM5, 0x0E0C0A0806040200ull, 0x8080808080808080ull);
                            EmitLoadConst128(e, XMM5, XMM2, 0x0F0D0B0907050301ull, 0x8080808080808080ull);
                            e.Movdqa(XMM2, XMM0); e.Pshufb(XMM2, XMM4);
                            e.Pshufb(XMM0, XMM5);
                            e.Paddb(XMM0, XMM2);
                        }
                    } else if (sz == 1u) {
                        if (is_q) e.Phaddw(XMM0, XMM1);
                        else { e.Punpcklqdq(XMM0, XMM1); e.Phaddw(XMM0, XMM0); }
                    } else if (sz == 2u) {
                        if (is_q) e.Phaddd(XMM0, XMM1);
                        else { e.Punpcklqdq(XMM0, XMM1); e.Phaddd(XMM0, XMM0); }
                    } else {
                        e.Movdqa(XMM2, XMM0);
                        e.Punpcklqdq(XMM0, XMM1);
                        e.Punpckhqdq(XMM2, XMM1);
                        e.Paddq(XMM0, XMM2);
                    }
                    cx.EmitStoreV128(rd, XMM0);
                    handled = true;
                } else if ((opc == 0x14u || opc == 0x15u) && sz <= 2u) { // SMAXP/UMAXP/SMINP/UMINP B/H/S
                    cx.EmitLoadV128(XMM0, rn);
                    cx.EmitLoadV128(XMM1, rm);
                    if (sz <= 1u) {
                        const uint64_t ev = (sz == 0u) ? 0x0E0C0A0806040200ull : 0x0D0C090805040100ull;
                        const uint64_t od = (sz == 0u) ? 0x0F0D0B0907050301ull : 0x0F0E0B0A07060302ull;
                        if (is_q) {
                            EmitLoadConst128(e, XMM4, XMM5, ev, 0x8080808080808080ull);
                            EmitLoadConst128(e, XMM5, XMM2, od, 0x8080808080808080ull);
                            e.Movdqa(XMM2, XMM0); e.Pshufb(XMM2, XMM4);
                            e.Movdqa(XMM3, XMM1); e.Pshufb(XMM3, XMM4);
                            e.Punpcklqdq(XMM2, XMM3);
                            e.Pshufb(XMM0, XMM5);
                            e.Pshufb(XMM1, XMM5);
                            e.Punpcklqdq(XMM0, XMM1);
                            e.Movdqa(XMM1, XMM0);
                            e.Movdqa(XMM0, XMM2);
                        } else {
                            e.Punpcklqdq(XMM0, XMM1);
                            EmitLoadConst128(e, XMM4, XMM5, ev, 0x8080808080808080ull);
                            EmitLoadConst128(e, XMM5, XMM2, od, 0x8080808080808080ull);
                            e.Movdqa(XMM2, XMM0); e.Pshufb(XMM2, XMM4);
                            e.Pshufb(XMM0, XMM5);
                            e.Movdqa(XMM1, XMM0);
                            e.Movdqa(XMM0, XMM2);
                        }
                    } else {
                        if (is_q) {
                            e.Movdqa(XMM2, XMM0); e.Shufps(XMM2, XMM1, 0x88);
                            e.Shufps(XMM0, XMM1, 0xDD);
                            e.Movdqa(XMM1, XMM0);
                            e.Movdqa(XMM0, XMM2);
                        } else {
                            e.Punpcklqdq(XMM0, XMM1);
                            e.Pshufd(XMM1, XMM0, 0x0D);
                            e.Pshufd(XMM0, XMM0, 0x08);
                        }
                    }
                    if (opc == 0x14u) {
                        if (sz == 0u) { if (is_u) e.Pmaxub(XMM0, XMM1); else e.Pmaxsb(XMM0, XMM1); }
                        else if (sz == 1u) { if (is_u) e.Pmaxuw(XMM0, XMM1); else e.Pmaxsw(XMM0, XMM1); }
                        else { if (is_u) e.Pmaxud(XMM0, XMM1); else e.Pmaxsd(XMM0, XMM1); }
                    } else {
                        if (sz == 0u) { if (is_u) e.Pminub(XMM0, XMM1); else e.Pminsb(XMM0, XMM1); }
                        else if (sz == 1u) { if (is_u) e.Pminuw(XMM0, XMM1); else e.Pminsw(XMM0, XMM1); }
                        else { if (is_u) e.Pminud(XMM0, XMM1); else e.Pminsd(XMM0, XMM1); }
                    }
                    cx.EmitStoreV128(rd, XMM0);
                    handled = true;
                }
                if (handled) {
                    if (!is_q) { cx.EmitZeroVHi64(rd); }
                    return InsnEmitStatus::Continue;
                }
                cx.EmitHelperCall(reinterpret_cast<uint64_t>(&MariachiiSimd3SameInt), [&]() {
                    EmitStateArg(e);
                    e.MovImm32(RSI, insn);
                }, CodegenCtx::HelperReturnPolicy::KeepRax);
                return InsnEmitStatus::Continue;
            }
        }

        // 28q2. AdvSIMD Dot Product: SDOT / UDOT (vector 0x0E809400 and by-element 0x0F80E000)
        if ((insn & 0x9FE0FC00u) == 0x0E809400u || (insn & 0x9FC0F400u) == 0x0F80E000u) {
            cx.EmitHelperCall(reinterpret_cast<uint64_t>(&MariachiiSimdDotProd), [&]() {
                EmitStateArg(e);
                e.MovImm32(RSI, insn);
            }, CodegenCtx::HelperReturnPolicy::KeepRax);
            return InsnEmitStatus::Continue;
        }
    return InsnEmitStatus::NotHandled;
}

InsnEmitStatus A64Jit::TryEmitSimdIntRdmInsn(InsnEmitCtx& ictx) {
    MARIACHII_UNPACK_INSN_EMIT_CTX(ictx);
        // 28q5. AdvSIMD 3-Same FEAT_RDM: SQRDMLAH / SQRDMLSH (4H/8H/2S/4S vector + H/S scalar)
        if (((insn & 0xBF20F400u) == 0x2E008400u || (insn & 0xFF20F400u) == 0x7E008400u) &&
            ((((insn >> 22) & 3u) == 1u) || (((insn >> 22) & 3u) == 2u))) {
            cx.EmitHelperCall(reinterpret_cast<uint64_t>(&MariachiiSimd3SameRdm), [&]() {
                EmitStateArg(e);
                e.MovImm32(RSI, insn);
            }, CodegenCtx::HelperReturnPolicy::KeepRax);
            return InsnEmitStatus::Continue;
        }
    return InsnEmitStatus::NotHandled;
}

} // namespace mariachii::cpu
