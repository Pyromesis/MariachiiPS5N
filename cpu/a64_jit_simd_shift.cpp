// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only


#include "cpu/a64_jit_internal.h"

namespace mariachii::cpu {
using namespace a64_jit_internal;

namespace a64_jit_internal {

// AdvSIMD Narrow/Widen 2-Reg Misc: XTN/XTN2 (0x12 U=0), SQXTUN (0x12 U=1), SQXTN/UQXTN (0x14), FCVTN/FCVTXN (0x16), FCVTL (0x17)
extern "C" void MariachiiSimdNarrowWiden(CpuState* st, uint32_t insn) {
    const bool is_scalar = ((insn >> 28) & 1u) != 0;
    const bool q = !is_scalar && (((insn >> 30) & 1u) != 0);
    const bool u = ((insn >> 29) & 1u) != 0;
    const uint32_t size = (insn >> 22) & 3u;
    const uint32_t opc = (insn >> 12) & 0x1Fu;
    const uint32_t rn = (insn >> 5) & 31u;
    const uint32_t rd = insn & 31u;

    uint8_t out[16]{};
    if (q) std::memcpy(out, &st->v[rd], 16); // *2 variants preserve lower 64 bits
    const uint8_t* src = reinterpret_cast<const uint8_t*>(&st->v[rn]);
    uint8_t* dst = out + (q ? 8 : 0);

    if (opc == 0x12u || opc == 0x14u) { // XTN / SQXTUN / SQXTN / UQXTN
        if (size > 2u) return;
        const int dst_bytes = 1 << size;
        const int src_bytes = dst_bytes * 2;
        const int lanes = is_scalar ? 1 : (8 / dst_bytes);
        const int src_bits = src_bytes * 8;
        const int dst_bits = dst_bytes * 8;
        bool saturated = false;
        for (int i = 0; i < lanes; ++i) {
            uint64_t uv = 0;
            std::memcpy(&uv, src + i * src_bytes, static_cast<size_t>(src_bytes));
            uint64_t r = uv;
            if (opc == 0x12u && u) { // SQXTUN: signed -> unsigned saturate
                const int64_t sv = static_cast<int64_t>(uv << (64 - src_bits)) >> (64 - src_bits);
                const uint64_t umax = (1ull << dst_bits) - 1ull;
                if (sv < 0) { r = 0ull; saturated = true; }
                else if (static_cast<uint64_t>(sv) > umax) { r = umax; saturated = true; }
                else r = static_cast<uint64_t>(sv);
            } else if (opc == 0x14u && !u) { // SQXTN: signed -> signed saturate
                const int64_t sv = static_cast<int64_t>(uv << (64 - src_bits)) >> (64 - src_bits);
                const int64_t smin = -(1ll << (dst_bits - 1));
                const int64_t smax = (1ll << (dst_bits - 1)) - 1ll;
                if (sv < smin) { r = static_cast<uint64_t>(smin); saturated = true; }
                else if (sv > smax) { r = static_cast<uint64_t>(smax); saturated = true; }
                else r = static_cast<uint64_t>(sv);
            } else if (opc == 0x14u && u) { // UQXTN: unsigned -> unsigned saturate
                const uint64_t umax = (1ull << dst_bits) - 1ull;
                if (uv > umax) { r = umax; saturated = true; }
                else r = uv;
            }
            std::memcpy(dst + i * dst_bytes, &r, static_cast<size_t>(dst_bytes));
        }
        if (saturated) st->fpsr |= fp_exact::kFpsrQc;
    } else if (opc == 0x16u || opc == 0x17u) {
        fp_exact::ScopedHostFpGuard guard(st);
        const uint32_t fpcr = st->fpcr;
        uint32_t& fpsr = st->fpsr;
        if (opc == 0x16u && !u && size == 0u) { // FCVTN / FCVTN2 (4S -> 4H)
            uint32_t a[4]{};
            std::memcpy(a, src, 16);
            uint16_t r[4] = {
                fp_exact::FpCvtSToH(a[0], fpcr, fpsr), fp_exact::FpCvtSToH(a[1], fpcr, fpsr),
                fp_exact::FpCvtSToH(a[2], fpcr, fpsr), fp_exact::FpCvtSToH(a[3], fpcr, fpsr)};
            std::memcpy(dst, r, 8);
        } else if (opc == 0x17u && !u && size == 0u) { // FCVTL / FCVTL2 (4H -> 4S)
            uint16_t a[4]{};
            std::memcpy(a, src + (q ? 8 : 0), 8);
            uint32_t r[4] = {
                fp_exact::FpCvtHToS(a[0], fpcr, fpsr), fp_exact::FpCvtHToS(a[1], fpcr, fpsr),
                fp_exact::FpCvtHToS(a[2], fpcr, fpsr), fp_exact::FpCvtHToS(a[3], fpcr, fpsr)};
            std::memcpy(out, r, 16);
        } else if (opc == 0x16u && !u && size == 1u) { // FCVTN / FCVTN2 (2D -> 2S)
            uint64_t a[2]{};
            std::memcpy(a, src, 16);
            uint32_t r[2] = {fp_exact::FpCvtDToS(a[0], fpcr, fpsr), fp_exact::FpCvtDToS(a[1], fpcr, fpsr)};
            std::memcpy(dst, r, 8);
        } else if (opc == 0x16u && u && size == 1u) { // FCVTXN / FCVTXN2 (2D -> 2S / D -> S, round-to-odd)
            if (is_scalar) {
                uint64_t a = 0;
                std::memcpy(&a, src, 8);
                const uint32_t r = fp_exact::FpCvtDToSRoundOdd(a, fpcr, fpsr);
                std::memcpy(out, &r, 4);
            } else {
                uint64_t a[2]{};
                std::memcpy(a, src, 16);
                uint32_t r[2] = {fp_exact::FpCvtDToSRoundOdd(a[0], fpcr, fpsr), fp_exact::FpCvtDToSRoundOdd(a[1], fpcr, fpsr)};
                std::memcpy(dst, r, 8);
            }
        } else if (opc == 0x17u && !u && size == 1u) { // FCVTL / FCVTL2 (2S -> 2D)
            uint32_t a[2]{};
            std::memcpy(a, src + (q ? 8 : 0), 8);
            uint64_t r[2] = {fp_exact::FpCvtSToD(a[0], fpcr, fpsr), fp_exact::FpCvtSToD(a[1], fpcr, fpsr)};
            std::memcpy(out, r, 16);
        }
    }
    std::memcpy(&st->v[rd], out, 16);
}


// AdvSIMD Scalar DUP (element): 0101 1110 000 imm5 000001 Rn Rd
extern "C" void MariachiiSimdScalarDup(CpuState* st, uint32_t insn) {
    const uint32_t imm5 = (insn >> 16) & 0x1Fu;
    const uint32_t rn = (insn >> 5) & 31u;
    const uint32_t rd = insn & 31u;
    size_t esize = 0, idx = 0;
    if (imm5 & 1u) { esize = 1; idx = imm5 >> 1; }
    else if (imm5 & 2u) { esize = 2; idx = imm5 >> 2; }
    else if (imm5 & 4u) { esize = 4; idx = imm5 >> 3; }
    else if (imm5 & 8u) { esize = 8; idx = imm5 >> 4; }
    else return;
    uint8_t out[16]{};
    const uint8_t* src = reinterpret_cast<const uint8_t*>(&st->v[rn]);
    std::memcpy(out, src + idx * esize, esize);
    std::memcpy(&st->v[rd], out, 16);
}


// AdvSIMD EXT (extract vector from pair of vectors: 8B / 16B)
extern "C" void MariachiiSimdExt(CpuState* st, uint32_t insn) {
    const bool q = ((insn >> 30) & 1u) != 0;
    const uint32_t rm = (insn >> 16) & 31u;
    const uint32_t imm4 = (insn >> 11) & 0xFu;
    const uint32_t rn = (insn >> 5) & 31u;
    const uint32_t rd = insn & 31u;
    const size_t nbytes = q ? 16u : 8u;
    const size_t pos = imm4 & (nbytes - 1u);
    uint8_t cat[32]{};
    std::memcpy(cat, &st->v[rn], nbytes);
    std::memcpy(cat + nbytes, &st->v[rm], nbytes);
    uint8_t out[16]{};
    std::memcpy(out, cat + pos, nbytes);
    std::memcpy(&st->v[rd], out, 16);
}


// AdvSIMD SSHLL / USHLL / SSHLL2 / USHLL2 (including SXTL / UXTL when shift == 0) + 2-reg misc SHLL/SHLL2
extern "C" void MariachiiSimdShll(CpuState* st, uint32_t insn) {
    const bool q = ((insn >> 30) & 1u) != 0;
    const uint32_t rn = (insn >> 5) & 31u;
    const uint32_t rd = insn & 31u;
    if ((insn & 0xBF3FFC00u) == 0x2E213800u) {
        const uint32_t sz = (insn >> 22) & 3u;
        if (sz > 2u) return;
        const int esize = 1 << sz;
        const int dsize = esize * 2;
        const int count = 8 / esize;
        const uint8_t* src = reinterpret_cast<const uint8_t*>(&st->v[rn]) + (q ? 8 : 0);
        uint8_t out[16]{};
        for (int i = 0; i < count; ++i) {
            uint64_t v = 0;
            std::memcpy(&v, src + i * esize, static_cast<size_t>(esize));
            v <<= (esize * 8);
            std::memcpy(out + i * dsize, &v, static_cast<size_t>(dsize));
        }
        std::memcpy(&st->v[rd], out, 16);
        return;
    }
    const bool is_u = ((insn >> 29) & 1u) != 0;
    const uint32_t immh = (insn >> 19) & 0xFu;
    const uint32_t immb = (insn >> 16) & 0x7u;
    int esize = 0;
    if (immh & 4u) esize = 4;
    else if (immh & 2u) esize = 2;
    else if (immh & 1u) esize = 1;
    else return;
    const int src_bits = esize * 8;
    const int dst_bytes = esize * 2;
    const int shift = static_cast<int>((immh << 3) | immb) - src_bits;
    const int lanes = 8 / esize;
    const uint8_t* src = reinterpret_cast<const uint8_t*>(&st->v[rn]) + (q ? 8 : 0);
    uint8_t out[16]{};
    const uint64_t dmask = (dst_bytes == 8) ? ~0ull : ((1ull << (dst_bytes * 8)) - 1ull);
    for (int i = 0; i < lanes; ++i) {
        uint64_t u = 0;
        std::memcpy(&u, src + i * esize, static_cast<size_t>(esize));
        uint64_t res = 0;
        if (is_u) {
            res = (u << shift) & dmask;
        } else {
            const int64_t s = static_cast<int64_t>(u << (64 - src_bits)) >> (64 - src_bits);
            res = (static_cast<uint64_t>(s) << shift) & dmask;
        }
        std::memcpy(out + i * dst_bytes, &res, static_cast<size_t>(dst_bytes));
    }
    std::memcpy(&st->v[rd], out, 16);
}


void MariachiiSimdRev(CpuState* st, uint32_t insn) {
    const bool is_q = ((insn >> 30) & 1u) != 0;
    const bool is_u = ((insn >> 29) & 1u) != 0;
    const uint32_t sz = (insn >> 22) & 3u;
    const uint32_t opc = (insn >> 12) & 0x1Fu;
    const uint32_t rn = (insn >> 5) & 31u;
    const uint32_t rd = insn & 31u;
    uint8_t src[16];
    uint8_t dst[16]{};
    std::memcpy(src, &st->v[rn], 16);
    const int n = is_q ? 16 : 8;
    if (opc == 0x05u && is_u) {
        for (int i = 0; i < n; ++i) {
            if (sz == 0) {
                dst[i] = static_cast<uint8_t>(~src[i]);
            } else {
                uint8_t b = src[i], r = 0;
                for (int k = 0; k < 8; ++k) r = static_cast<uint8_t>((r << 1) | ((b >> k) & 1u));
                dst[i] = r;
            }
        }
    } else {
        const int cont = (opc == 1u) ? 2 : (is_u ? 4 : 8);
        const int elem = 1 << sz;
        for (int c = 0; c < n; c += cont) {
            for (int e = 0; e < cont; e += elem) {
                const int rev_e = cont - elem - e;
                for (int b = 0; b < elem; ++b) {
                    dst[c + e + b] = src[c + rev_e + b];
                }
            }
        }
    }
    std::memcpy(&st->v[rd], dst, 16);
}

void MariachiiSimdCnt(CpuState* st, uint32_t insn) {
    const bool is_q = ((insn >> 30) & 1u) != 0;
    const uint32_t rn = (insn >> 5) & 31u;
    const uint32_t rd = insn & 31u;
    uint8_t src[16];
    uint8_t dst[16]{};
    std::memcpy(src, &st->v[rn], 16);
    const int n = is_q ? 16 : 8;
    for (int i = 0; i < n; ++i) {
        dst[i] = static_cast<uint8_t>(__builtin_popcount(src[i]));
    }
    std::memcpy(&st->v[rd], dst, 16);
}


void MariachiiSimdAcrossLanes(CpuState* st, uint32_t insn) {
    const bool is_q = ((insn >> 30) & 1u) != 0;
    const bool is_u = ((insn >> 29) & 1u) != 0;
    const uint32_t sz = (insn >> 22) & 3u;
    const uint32_t opc = (insn >> 12) & 0x1Fu;
    const uint32_t rn = (insn >> 5) & 31u;
    const uint32_t rd = insn & 31u;
    uint8_t src[16];
    std::memcpy(src, &st->v[rn], 16);
    const int bytes = is_q ? 16 : 8;
    const int esize = 1 << sz;
    const int lanes = bytes / esize;
    uint64_t acc = 0;
    if (opc == 0x03u || opc == 0x1Bu) {
        int64_t ssum = 0;
        uint64_t usum = 0;
        for (int i = 0; i < lanes; ++i) {
            if (sz == 0) {
                if (is_u) usum += src[i];
                else ssum += static_cast<int8_t>(src[i]);
            } else if (sz == 1) {
                uint16_t v = 0; std::memcpy(&v, src + i * 2, 2);
                if (is_u) usum += v;
                else ssum += static_cast<int16_t>(v);
            } else if (sz == 2) {
                uint32_t v = 0; std::memcpy(&v, src + i * 4, 4);
                if (is_u) usum += v;
                else ssum += static_cast<int32_t>(v);
            }
        }
        acc = is_u ? usum : static_cast<uint64_t>(ssum);
        if (opc == 0x1Bu) {
            if (sz == 0) acc &= 0xFFull;
            else if (sz == 1) acc &= 0xFFFFull;
            else if (sz == 2) acc &= 0xFFFFFFFFull;
        } else {
            if (sz == 0) acc &= 0xFFFFull;
            else if (sz == 1) acc &= 0xFFFFFFFFull;
        }
    } else if (opc == 0x0Au || opc == 0x1Au) {
        const bool is_min = (opc == 0x1Au);
        for (int i = 0; i < lanes; ++i) {
            uint64_t uv = 0;
            int64_t sv = 0;
            if (sz == 0) { uv = src[i]; sv = static_cast<int8_t>(src[i]); }
            else if (sz == 1) { uint16_t v = 0; std::memcpy(&v, src + i * 2, 2); uv = v; sv = static_cast<int16_t>(v); }
            else if (sz == 2) { uint32_t v = 0; std::memcpy(&v, src + i * 4, 4); uv = v; sv = static_cast<int32_t>(v); }
            if (i == 0) {
                acc = is_u ? uv : static_cast<uint64_t>(sv);
            } else if (is_u) {
                if (is_min ? (uv < acc) : (uv > acc)) acc = uv;
            } else {
                const int64_t cur = static_cast<int64_t>(acc);
                if (is_min ? (sv < cur) : (sv > cur)) acc = static_cast<uint64_t>(sv);
            }
        }
        if (sz == 0) acc &= 0xFFull;
        else if (sz == 1) acc &= 0xFFFFull;
        else if (sz == 2) acc &= 0xFFFFFFFFull;
    } else if (opc == 0x0Cu || opc == 0x0Fu) { // FMAXNMV/FMINNMV / FMAXV/FMINV
        fp_exact::ScopedHostFpGuard guard(st);
        const uint32_t fpcr = st->fpcr;
        uint32_t& fpsr = st->fpsr;
        const bool is_min = (sz & 2u) != 0;
        const bool is_nm = (opc == 0x0Cu);
        if (is_u) {
            uint32_t f[4]{};
            std::memcpy(f, src, 16);
            const uint32_t l0 = fp_exact::FpMaxMin<uint32_t>(f[0], f[1], !is_min, is_nm, fpcr, fpsr);
            const uint32_t l1 = fp_exact::FpMaxMin<uint32_t>(f[2], f[3], !is_min, is_nm, fpcr, fpsr);
            acc = fp_exact::FpMaxMin<uint32_t>(l0, l1, !is_min, is_nm, fpcr, fpsr);
        } else {
            uint16_t h[8]{};
            std::memcpy(h, src, is_q ? 16 : 8);
            const uint16_t lo = fp_exact::FpMaxMin<uint16_t>(
                fp_exact::FpMaxMin<uint16_t>(h[0], h[1], !is_min, is_nm, fpcr, fpsr),
                fp_exact::FpMaxMin<uint16_t>(h[2], h[3], !is_min, is_nm, fpcr, fpsr),
                !is_min, is_nm, fpcr, fpsr);
            uint16_t res = lo;
            if (is_q) {
                const uint16_t hi = fp_exact::FpMaxMin<uint16_t>(
                    fp_exact::FpMaxMin<uint16_t>(h[4], h[5], !is_min, is_nm, fpcr, fpsr),
                    fp_exact::FpMaxMin<uint16_t>(h[6], h[7], !is_min, is_nm, fpcr, fpsr),
                    !is_min, is_nm, fpcr, fpsr);
                res = fp_exact::FpMaxMin<uint16_t>(lo, hi, !is_min, is_nm, fpcr, fpsr);
            }
            acc = static_cast<uint64_t>(res);
        }
    }
    uint64_t dst[2] = {acc, 0ull};
    std::memcpy(&st->v[rd], dst, 16);
}

[[maybe_unused]] void MariachiiSimdPermuteBH(CpuState* st, uint32_t insn) {
    const bool is_q = ((insn >> 30) & 1u) != 0;
    const uint32_t sz = (insn >> 22) & 3u;
    const uint32_t rm = (insn >> 16) & 31u;
    const uint32_t opc = (insn >> 12) & 7u;
    const uint32_t rn = (insn >> 5) & 31u;
    const uint32_t rd = insn & 31u;
    const int esize = 1 << sz;
    const int total = is_q ? 16 : 8;
    const int lanes = total / esize;
    uint8_t a[16], b[16], out[16]{};
    std::memcpy(a, &st->v[rn], 16);
    std::memcpy(b, &st->v[rm], 16);
    auto copy_lane = [&](int d_idx, const uint8_t* src, int s_idx) {
        std::memcpy(out + d_idx * esize, src + s_idx * esize, static_cast<size_t>(esize));
    };
    const int half = lanes / 2;
    if (opc == 3u || opc == 7u) {
        const int base = (opc == 7u) ? half : 0;
        for (int i = 0; i < half; ++i) {
            copy_lane(i * 2, a, base + i);
            copy_lane(i * 2 + 1, b, base + i);
        }
    } else if (opc == 1u || opc == 5u) {
        const int part = (opc == 5u) ? 1 : 0;
        for (int i = 0; i < half; ++i) {
            copy_lane(i, a, i * 2 + part);
            copy_lane(half + i, b, i * 2 + part);
        }
    } else if (opc == 2u || opc == 6u) {
        const int part = (opc == 6u) ? 1 : 0;
        for (int i = 0; i < half; ++i) {
            copy_lane(i * 2, a, i * 2 + part);
            copy_lane(i * 2 + 1, b, i * 2 + part);
        }
    }
    std::memcpy(&st->v[rd], out, 16);
}


void MariachiiSimdShiftImm(CpuState* st, uint32_t insn) {
    const bool is_scalar = ((insn >> 28) & 1u) != 0;
    const bool q = !is_scalar && (((insn >> 30) & 1u) != 0);
    const bool is_u = ((insn >> 29) & 1u) != 0;
    const uint32_t immh = (insn >> 19) & 0xFu;
    const uint32_t immb = (insn >> 16) & 0x7u;
    const uint32_t opc = (insn >> 11) & 0x1Fu;
    const uint32_t rn = (insn >> 5) & 31u;
    const uint32_t rd = insn & 31u;
    if (immh == 0) return;

    int esize = 1;
    if (immh & 8u) esize = 8;
    else if (immh & 4u) esize = 4;
    else if (immh & 2u) esize = 2;
    else esize = 1;
    const int bits = esize * 8;
    const uint32_t immhb = (immh << 3) | immb;
    const int lshift = static_cast<int>(immhb) - bits;
    const int rshift = (bits * 2) - static_cast<int>(immhb);

    uint8_t src[16], dst[16]{};
    std::memcpy(src, &st->v[rn], 16);
    if (opc == 0x02u || opc == 0x06u || opc == 0x08u || (opc == 0x0Au && is_u)) {
        std::memcpy(dst, &st->v[rd], is_scalar ? static_cast<size_t>(esize) : 16u);
    }
    const int total = q ? 16 : 8;
    const int lanes = is_scalar ? 1 : (total / esize);
    const uint64_t emask = (bits == 64) ? ~0ull : ((1ull << bits) - 1ull);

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

    if (opc >= 0x10u && opc <= 0x13u && esize <= 4) {
        const int dsize = esize * 2;
        const int dbits = dsize * 8;
        const int nbits = esize * 8;
        const int dlanes = is_scalar ? 1 : (8 / esize);
        const int part_off = q ? 8 : 0;
        if (q) std::memcpy(dst, &st->v[rd], 8);
        const bool is_round = (opc & 1u) != 0;
        const uint64_t rnd = (is_round && rshift > 0) ? (1ull << (rshift - 1)) : 0ull;
        const int64_t smin = -(1ll << (nbits - 1));
        const int64_t smax = (1ll << (nbits - 1)) - 1ll;
        const uint64_t umax = (1ull << nbits) - 1ull;
        bool saturated = false;
        for (int i = 0; i < dlanes; ++i) {
            uint64_t uv = 0;
            std::memcpy(&uv, src + i * dsize, static_cast<size_t>(dsize));
            const int64_t sv = (dbits == 64) ? static_cast<int64_t>(uv)
                                             : (static_cast<int64_t>(uv << (64 - dbits)) >> (64 - dbits));
            uint64_t r = 0;
            if (!is_u && (opc == 0x10u || opc == 0x11u)) {
                const unsigned __int128 sum = static_cast<unsigned __int128>(uv) + rnd;
                r = static_cast<uint64_t>(sum >> rshift);
            } else if (!is_u && (opc == 0x12u || opc == 0x13u)) { // SQSHRN / SQRSHRN
                const __int128 qv = (static_cast<__int128>(sv) + static_cast<__int128>(rnd)) >> rshift;
                if (qv < smin) { r = static_cast<uint64_t>(smin); saturated = true; }
                else if (qv > smax) { r = static_cast<uint64_t>(smax); saturated = true; }
                else r = static_cast<uint64_t>(static_cast<int64_t>(qv));
            } else if (is_u && (opc == 0x10u || opc == 0x11u)) { // SQSHRUN / SQRSHRUN
                const __int128 qv = (static_cast<__int128>(sv) + static_cast<__int128>(rnd)) >> rshift;
                if (qv < 0) { r = 0ull; saturated = true; }
                else if (qv > static_cast<__int128>(umax)) { r = umax; saturated = true; }
                else r = static_cast<uint64_t>(qv);
            } else { // UQSHRN / UQRSHRN
                const unsigned __int128 qv = (static_cast<unsigned __int128>(uv) + rnd) >> rshift;
                if (qv > umax) { r = umax; saturated = true; }
                else r = static_cast<uint64_t>(qv);
            }
            std::memcpy(dst + part_off + i * esize, &r, static_cast<size_t>(esize));
        }
        if (saturated) st->fpsr |= fp_exact::kFpsrQc;
        std::memcpy(&st->v[rd], dst, 16);
        return;
    }

    if ((opc == 0x1Cu || opc == 0x1Fu) && (esize == 2 || esize == 4 || esize == 8)) { // SCVTF/UCVTF, FCVTZS/FCVTZU fixed
        fp_exact::ScopedHostFpGuard guard(st);
        const uint32_t fpcr = st->fpcr;
        uint32_t& fpsr = st->fpsr;
        for (int i = 0; i < lanes; ++i) {
            if (opc == 0x1Cu) {
                const uint64_t uv = read_lane(src, i);
                if (esize == 2) { const uint16_t h = fp_exact::IntToFp<uint16_t>(uv, 16, rshift, is_u, fpcr, fpsr); std::memcpy(dst + i * 2, &h, 2); }
                else if (esize == 4) { const uint32_t s = fp_exact::IntToFp<uint32_t>(uv, 32, rshift, is_u, fpcr, fpsr); std::memcpy(dst + i * 4, &s, 4); }
                else { const uint64_t d = fp_exact::IntToFp<uint64_t>(uv, 64, rshift, is_u, fpcr, fpsr); std::memcpy(dst + i * 8, &d, 8); }
            } else {
                uint64_t r = 0;
                if (esize == 2) { uint16_t h = 0; std::memcpy(&h, src + i * 2, 2); r = fp_exact::FpToFixed<uint16_t>(h, 3, rshift, is_u, 16, fpcr, fpsr); }
                else if (esize == 4) { uint32_t s = 0; std::memcpy(&s, src + i * 4, 4); r = fp_exact::FpToFixed<uint32_t>(s, 3, rshift, is_u, 32, fpcr, fpsr); }
                else { uint64_t d = 0; std::memcpy(&d, src + i * 8, 8); r = fp_exact::FpToFixed<uint64_t>(d, 3, rshift, is_u, 64, fpcr, fpsr); }
                write_lane(dst, i, r);
            }
        }
        std::memcpy(&st->v[rd], dst, 16);
        return;
    }

    bool saturated = false;
    for (int i = 0; i < lanes; ++i) {
        const uint64_t uv = read_lane(src, i);
        const int64_t sv = sign_ext(uv);
        uint64_t r = 0;
        switch (opc) {
        case 0x00u:
            r = is_u ? (rshift >= 64 ? 0ull : (uv >> rshift))
                     : static_cast<uint64_t>(rshift >= 64 ? (sv >> 63) : (sv >> rshift));
            break;
        case 0x02u:
            r = read_lane(dst, i) +
                (is_u ? (rshift >= 64 ? 0ull : (uv >> rshift))
                      : static_cast<uint64_t>(rshift >= 64 ? (sv >> 63) : (sv >> rshift)));
            break;
        case 0x04u: {
            const unsigned __int128 rnd = (rshift > 0 && rshift <= 64) ? (static_cast<unsigned __int128>(1) << (rshift - 1)) : 0;
            r = is_u ? static_cast<uint64_t>((static_cast<unsigned __int128>(uv) + rnd) >> rshift)
                     : static_cast<uint64_t>((static_cast<__int128>(sv) + static_cast<__int128>(rnd)) >> rshift);
            break;
        }
        case 0x06u: {
            const unsigned __int128 rnd = (rshift > 0 && rshift <= 64) ? (static_cast<unsigned __int128>(1) << (rshift - 1)) : 0;
            const uint64_t sh = is_u ? static_cast<uint64_t>((static_cast<unsigned __int128>(uv) + rnd) >> rshift)
                                     : static_cast<uint64_t>((static_cast<__int128>(sv) + static_cast<__int128>(rnd)) >> rshift);
            r = read_lane(dst, i) + sh;
            break;
        }
        case 0x08u: {
            const uint64_t mask = (rshift >= bits) ? 0ull : (emask >> rshift);
            r = (rshift >= bits) ? read_lane(dst, i) : ((read_lane(dst, i) & ~mask) | ((uv >> rshift) & mask));
            break;
        }
        case 0x0Au:
            if (!is_u) {
                r = (lshift >= 64) ? 0ull : ((uv << lshift) & emask);
            } else {
                const uint64_t mask = (lshift >= bits) ? 0ull : ((emask << lshift) & emask);
                r = (read_lane(dst, i) & ~mask) | ((uv << lshift) & mask);
            }
            break;
        case 0x0Cu: { // SQSHLU
            if (sv < 0) {
                r = 0ull;
                saturated = true;
            } else {
                const unsigned __int128 sh = static_cast<unsigned __int128>(static_cast<uint64_t>(sv)) << lshift;
                if (sh > emask) { r = emask; saturated = true; }
                else r = static_cast<uint64_t>(sh);
            }
            break;
        }
        case 0x0Eu: { // SQSHL / UQSHL
            if (is_u) {
                const unsigned __int128 sh = static_cast<unsigned __int128>(uv) << lshift;
                if (sh > emask) { r = emask; saturated = true; }
                else r = static_cast<uint64_t>(sh);
            } else {
                const __int128 sh = static_cast<__int128>(sv) << lshift;
                const int64_t smin = (bits == 64) ? INT64_MIN : -(1ll << (bits - 1));
                const int64_t smax = (bits == 64) ? INT64_MAX : ((1ll << (bits - 1)) - 1ll);
                if (sh < smin) { r = static_cast<uint64_t>(smin); saturated = true; }
                else if (sh > smax) { r = static_cast<uint64_t>(smax); saturated = true; }
                else r = static_cast<uint64_t>(static_cast<int64_t>(sh));
            }
            break;
        }
        default:
            r = (lshift >= 0 && lshift < 64) ? ((uv << lshift) & emask) : 0ull;
            break;
        }
        write_lane(dst, i, r);
    }
    if (saturated) st->fpsr |= fp_exact::kFpsrQc;
    if (is_scalar) std::memset(dst + esize, 0, static_cast<size_t>(16 - esize));
    else if (!q) std::memset(dst + 8, 0, 8);
    std::memcpy(&st->v[rd], dst, 16);
}


void MariachiiSimdTbl(CpuState* st, uint32_t insn) {
    const bool q = ((insn >> 30) & 1u) != 0;
    const uint32_t rm = (insn >> 16) & 31u;
    const uint32_t len = ((insn >> 13) & 3u) + 1u; // 1..4 table registers
    const bool is_tbx = ((insn >> 12) & 1u) != 0;
    const uint32_t rn = (insn >> 5) & 31u;
    const uint32_t rd = insn & 31u;

    uint8_t table[64];
    for (uint32_t r = 0; r < len; ++r) {
        std::memcpy(table + r * 16, &st->v[(rn + r) & 31u], 16);
    }
    uint8_t idx[16], dst[16]{};
    std::memcpy(idx, &st->v[rm], 16);
    if (is_tbx) std::memcpy(dst, &st->v[rd], 16);
    const int n = q ? 16 : 8;
    const uint32_t tlen = len * 16u;
    for (int i = 0; i < n; ++i) {
        if (idx[i] < tlen) dst[i] = table[idx[i]];
        else if (!is_tbx) dst[i] = 0;
    }
    if (!q) std::memset(dst + 8, 0, 8);
    std::memcpy(&st->v[rd], dst, 16);
}


void EmitNarrow(CodegenCtx& cx, uint32_t rd, uint32_t rn, unsigned size, bool high,
                unsigned shift, bool round) {
    auto& e = cx.e;
    const unsigned bytes = 1u << size;
    cx.EmitLoadV128(XMM0, rn);
    if (round) {
        // The discarded carry is beyond the retained bits even at the
        // largest legal shift, so a wrapping lane addition is exact.
        uint64_t value = 1ull << (shift - 1);
        if (size == 0) value |= value << 16;
        if (size <= 1) value |= value << 32;
        e.MovImm64(RAX, value);
        e.MovGprToXmm(XMM1, RAX);
        e.Punpcklqdq(XMM1, XMM1);
        if (size == 0) e.Paddw(XMM0, XMM1);
        if (size == 1) e.Paddd(XMM0, XMM1);
        if (size == 2) e.Paddq(XMM0, XMM1);
    }
    if (const auto bits = static_cast<uint8_t>(shift & 7u)) {
        if (size == 0) e.Psrlw(XMM0, bits);
        if (size == 1) e.Psrld(XMM0, bits);
        if (size == 2) e.Psrlq(XMM0, bits);
    }
    uint64_t mask = 0;
    for (unsigned i = 0; i < 8; ++i)
        mask |= static_cast<uint64_t>(i + (i / bytes) * bytes + (shift >> 3)) << (8 * i);
    EmitLoadConst128(e, XMM2, XMM3, mask, 0x8080808080808080ull);
    e.Pshufb(XMM0, XMM2);
    if (high) {
        cx.EmitLoadV128(XMM1, rd);
        e.Punpcklqdq(XMM1, XMM0);
        cx.EmitStoreV128(rd, XMM1);
    } else {
        cx.EmitStoreV128(rd, XMM0);
    }
}

// Inline SQXTUN/SQXTUN2 (signed -> unsigned saturate) and SQXTN/SQXTN2 (signed -> signed saturate)
// for 8H->8B/16B (size=0) and 4S->4H/8H (size=1) with exact FPSR.QC saturation detection.
void EmitSatNarrow(CodegenCtx& cx, uint32_t rd, uint32_t rn, uint32_t size,
                   bool is_unsigned_dst, bool high) {
    auto& e = cx.e;
    cx.EmitLoadV128(XMM0, rn);
    e.Movdqa(XMM2, XMM0);
    e.Pxor(XMM1, XMM1);
    if (is_unsigned_dst) {
        if (size == 0u) { e.Packuswb(XMM0, XMM1); e.Pmovzxbw(XMM3, XMM0); e.Pcmpeqw(XMM3, XMM2); }
        else { e.Packusdw(XMM0, XMM1); e.Pmovzxwd(XMM3, XMM0); e.Pcmpeqd(XMM3, XMM2); }
    } else {
        if (size == 0u) { e.Packsswb(XMM0, XMM1); e.Pmovsxbw(XMM3, XMM0); e.Pcmpeqw(XMM3, XMM2); }
        else { e.Packssdw(XMM0, XMM1); e.Pmovsxwd(XMM3, XMM0); e.Pcmpeqd(XMM3, XMM2); }
    }
    e.Pmovmskb(RAX, XMM3);
    e.CmpImm32(RAX, 0xFFFF, false);
    const size_t j_nosat = e.JccRel8Placeholder(CC_E);
    e.OrMemImm32(R14, kOffFpsr, fp_exact::kFpsrQc);
    e.PatchRel8(j_nosat, e.Size());
    if (high) {
        if (cx.IsPinnedV(rd)) {
            e.Punpcklqdq(cx.PinnedV(rd), XMM0);
        } else {
            cx.EmitLoadV128(XMM1, rd);
            e.Punpcklqdq(XMM1, XMM0);
            cx.EmitStoreV128(rd, XMM1);
        }
    } else {
        cx.EmitStoreV128(rd, XMM0);
    }
}


void EmitTableLookup(CodegenCtx& cx, uint32_t rd, uint32_t rn, uint32_t rm,
                     uint32_t len, bool keep, bool q) {
    auto& e = cx.e;
    auto splat = [&](Xmm dst, uint32_t byte) {
        e.MovImm32(RAX, byte * 0x01010101u);
        e.MovGprToXmm(dst, RAX, false);
        e.Pshufd(dst, dst, 0);
    };
    cx.EmitLoadV128(XMM1, rm);
    splat(XMM2, 0x70u);
    if (keep) {
        // Preserve only out-of-range destination bytes for TBX.
        splat(XMM0, len * 16);
        e.Pmaxub(XMM0, XMM1);
        e.Pcmpeqb(XMM0, XMM1);
        cx.EmitLoadV128(XMM3, rd);
        e.Pand(XMM0, XMM3);
    }
    if (len > 1) splat(XMM5, 16);
    for (uint32_t i = 0; i < len; ++i) {
        // Wrap previous indices high. The saturating addition then maps
        // only indices in this 16-byte table to nonzero PSHUFB lanes.
        if (i) e.Psubb(XMM1, XMM5);
        const Xmm table = i || keep ? XMM3 : XMM0;
        cx.EmitLoadV128(table, (rn + i) & 31u);
        e.Movdqa(XMM4, XMM1);
        e.Paddusb(XMM4, XMM2);
        e.Pshufb(table, XMM4);
        if (table != XMM0) e.Por(XMM0, table);
    }
    cx.EmitStoreV128(rd, XMM0);
    if (!q) cx.EmitZeroVHi64(rd);
}


} // namespace a64_jit_internal

InsnEmitStatus A64Jit::TryEmitSimdShiftPermInsn(InsnEmitCtx& ictx) {
    MARIACHII_UNPACK_INSN_EMIT_CTX(ictx);
        // 28o. AdvSIMD CNT (8B/16B), REV64/REV32/REV16/NOT/RBIT, and Across-Lanes
        if ((insn & 0xBFFFFC00u) == 0x0E205800u ||
            ((insn & 0x9F3E0C00u) == 0x0E200800u &&
             ((((insn >> 12) & 0x1Fu) == 0x00u) ||
              (((insn >> 12) & 0x1Fu) == 0x01u && ((insn >> 29) & 1u) == 0u) ||
              (((insn >> 12) & 0x1Fu) == 0x05u && ((insn >> 29) & 1u) == 1u && ((insn >> 22) & 3u) <= 1u))) ||
            ((insn & 0x9F3E0C00u) == 0x0E300800u &&
             (((insn >> 12) & 0x1Fu) == 0x03u || ((insn >> 12) & 0x1Fu) == 0x1Bu ||
              ((insn >> 12) & 0x1Fu) == 0x0Au || ((insn >> 12) & 0x1Fu) == 0x1Au ||
              ((insn >> 12) & 0x1Fu) == 0x0Cu || ((insn >> 12) & 0x1Fu) == 0x0Fu))) {
            const bool is_cnt = (insn & 0xBFFFFC00u) == 0x0E205800u;
            const bool is_rev_not = !is_cnt && ((insn & 0x9F3E0C00u) == 0x0E200800u);
            const bool is_q = ((insn >> 30) & 1u) != 0;
            const bool is_u = ((insn >> 29) & 1u) != 0;
            const uint32_t sz = (insn >> 22) & 3u;
            const uint32_t opc = (insn >> 12) & 0x1Fu;
            const uint32_t rn = (insn >> 5) & 31u;
            const uint32_t rd = insn & 31u;
            if (is_rev_not && !(opc == 0x05u && is_u && sz == 1u)) {
                cx.EmitLoadV128(XMM0, rn);
                if (opc == 0x05u && is_u && sz == 0u) { // NOT
                    e.Pcmpeqd(XMM1, XMM1);
                    e.Pxor(XMM0, XMM1);
                    cx.EmitStoreV128(rd, XMM0);
                    if (!is_q) cx.EmitZeroVHi64(rd);
                } else if (opc == 0x00u && !is_u && sz == 2u) { // REV64 .4S / .2S
                    e.Pshufd(XMM0, XMM0, 0xB1);
                    cx.EmitStoreV128(rd, XMM0);
                    if (!is_q) cx.EmitZeroVHi64(rd);
                } else {
                    uint8_t m[16];
                    std::memset(m, 0x80, 16);
                    const int n = is_q ? 16 : 8;
                    const int cont = (opc == 1u) ? 2 : (is_u ? 4 : 8);
                    const int elem = 1 << sz;
                    for (int c = 0; c < n; c += cont) {
                        for (int ei = 0; ei < cont; ei += elem) {
                            const int rev_e = cont - elem - ei;
                            for (int b = 0; b < elem; ++b) {
                                m[c + ei + b] = static_cast<uint8_t>(c + rev_e + b);
                            }
                        }
                    }
                    uint64_t mlo = 0, mhi = 0;
                    std::memcpy(&mlo, m, 8); std::memcpy(&mhi, m + 8, 8);
                    EmitLoadConst128(e, XMM1, XMM2, mlo, mhi);
                    e.Pshufb(XMM0, XMM1);
                    cx.EmitStoreV128(rd, XMM0);
                }
                return InsnEmitStatus::Continue;
            }
            if (!is_cnt && !is_rev_not && is_q && sz == 2u && !is_u && opc == 0x1Bu) { // ADDV Sd, Vn.4S
                cx.EmitLoadV128(XMM0, rn);
                e.Pshufd(XMM1, XMM0, 0x4E);
                e.Paddd(XMM0, XMM1);
                e.Pshufd(XMM1, XMM0, 0xB1);
                e.Paddd(XMM0, XMM1);
                e.MovXmmToGpr(RAX, XMM0, false);
                cx.EmitStoreGprToV64ZeroHi(rd, RAX);
                return InsnEmitStatus::Continue;
            }
            if (!is_cnt && !is_rev_not && is_q && sz == 2u && (opc == 0x0Au || opc == 0x1Au)) { // SMAXV/UMAXV/SMINV/UMINV 4S
                cx.EmitLoadV128(XMM0, rn);
                e.Pshufd(XMM1, XMM0, 0x4E);
                if (opc == 0x0Au) { if (is_u) e.Pmaxud(XMM0, XMM1); else e.Pmaxsd(XMM0, XMM1); }
                else { if (is_u) e.Pminud(XMM0, XMM1); else e.Pminsd(XMM0, XMM1); }
                e.Pshufd(XMM1, XMM0, 0xB1);
                if (opc == 0x0Au) { if (is_u) e.Pmaxud(XMM0, XMM1); else e.Pmaxsd(XMM0, XMM1); }
                else { if (is_u) e.Pminud(XMM0, XMM1); else e.Pminsd(XMM0, XMM1); }
                e.MovXmmToGpr(RAX, XMM0, false);
                cx.EmitStoreGprToV64ZeroHi(rd, RAX);
                return InsnEmitStatus::Continue;
            }
            if (!exact_fp && !is_cnt && !is_rev_not && is_q && is_u && (opc == 0x0Cu || opc == 0x0Fu)) { // FMAXV/FMINV/FMAXNMV/FMINNMV 4S (U=1; U=0 is FP16 4H/8H)
                const bool is_min = (sz & 2u) != 0;
                const bool is_nm = (opc == 0x0Cu);
                cx.EmitLoadV128(XMM0, rn);
                e.Pshufd(XMM1, XMM0, 0xB1); // [e1, e0, e3, e2] -> lane0=op(e0,e1), lane2=op(e2,e3)
                EmitVectorFpMinMax4S(e, !is_min, is_nm);
                e.Pshufd(XMM1, XMM0, 0x4E); // lane0=op(e2,e3)
                EmitVectorFpMinMax4S(e, !is_min, is_nm);
                e.MovXmmToGpr(RAX, XMM0, false);
                cx.EmitStoreGprToV64ZeroHi(rd, RAX);
                return InsnEmitStatus::Continue;
            }
            if (is_cnt) { // CNT Vd.8B / Vd.16B (nibble popcount LUT via pshufb)
                cx.EmitLoadV128(XMM0, rn);
                if (!is_q) e.MovqXmm(XMM0, XMM0); // zero upper 64 bits so upper popcounts stay 0
                EmitLoadConst128(e, XMM1, XMM4, 0x0302020102010100ull, 0x0403030203020201ull);
                EmitLoadConst128(e, XMM2, XMM4, 0x0F0F0F0F0F0F0F0Full, 0x0F0F0F0F0F0F0F0Full);
                e.Movdqa(XMM3, XMM0);
                e.Pand(XMM3, XMM2);   // low nibbles
                e.Psrlw(XMM0, 4);
                e.Pand(XMM0, XMM2);   // high nibbles
                e.Movdqa(XMM4, XMM1);
                e.Pshufb(XMM4, XMM3);
                e.Pshufb(XMM1, XMM0);
                e.Paddb(XMM4, XMM1);
                cx.EmitStoreV128(rd, XMM4);
                return InsnEmitStatus::Continue;
            }
            const uint64_t fn = is_cnt
                                    ? reinterpret_cast<uint64_t>(&MariachiiSimdCnt)
                                    : (is_rev_not
                                           ? reinterpret_cast<uint64_t>(&MariachiiSimdRev)
                                           : reinterpret_cast<uint64_t>(&MariachiiSimdAcrossLanes));
            cx.EmitFlushPinnedV();
            e.Push(RDI);
            e.Push(RSI);
            e.Push(R11);
            EmitStateArg(e);
            e.MovImm32(RSI, insn);
            e.MovImm64(RAX, fn);
            e.CallReg(RAX);
            e.Pop(R11);
            e.Pop(RSI);
            e.Pop(RDI);
            cx.EmitReloadPinnedV();
            return InsnEmitStatus::Continue;
        }

        // 28t. AdvSIMD EXT (0 Q 101110 00 0 Rm 0 imm4 0 Rn Rd) -> native SSSE3 PALIGNR (16B) or GPR shift/or (8B)
        if ((insn & 0xBFE08400u) == 0x2E000000u) {
            const bool is_q = ((insn >> 30) & 1u) != 0;
            const uint32_t rm = (insn >> 16) & 31u;
            const uint32_t imm4 = (insn >> 11) & 0xFu;
            const uint32_t rn = (insn >> 5) & 31u;
            const uint32_t rd = insn & 31u;
            if (is_q) {
                cx.EmitLoadV128(XMM0, rm);
                cx.EmitLoadV128(XMM1, rn);
                e.Palignr(XMM0, XMM1, static_cast<uint8_t>(imm4));
                cx.EmitStoreV128(rd, XMM0);
            } else {
                const uint32_t pos = imm4 & 7u;
                cx.EmitLoadV64ToGpr(RAX, rn);
                if (pos != 0) {
                    cx.EmitLoadV64ToGpr(RCX, rm);
                    e.ShrImm(RAX, static_cast<uint8_t>(pos * 8u), true);
                    e.ShlImm(RCX, static_cast<uint8_t>((8u - pos) * 8u), true);
                    e.Or(RAX, RCX, true);
                }
                cx.EmitStoreGprToV64ZeroHi(rd, RAX);
            }
            return InsnEmitStatus::Continue;
        }

        // 28s. AdvSIMD SSHLL / USHLL / SSHLL2 / USHLL2 (SXTL / UXTL) + 2-reg misc SHLL/SHLL2
        if (((insn & 0x9F80FC00u) == 0x0F00A400u && ((insn >> 19) & 0x7u) != 0) ||
            (insn & 0xBF3FFC00u) == 0x2E213800u) {
            const bool is_q = ((insn >> 30) & 1u) != 0;
            const uint32_t rn = (insn >> 5) & 31u;
            const uint32_t rd = insn & 31u;
            bool is_u = true;
            int esize = 0;
            uint8_t shift = 0;
            if ((insn & 0xBF3FFC00u) == 0x2E213800u) {
                const uint32_t sz = (insn >> 22) & 3u;
                if (sz <= 2u) {
                    esize = 1 << sz;
                    shift = static_cast<uint8_t>(esize * 8);
                }
            } else {
                is_u = ((insn >> 29) & 1u) != 0;
                const uint32_t immh = (insn >> 19) & 0xFu;
                const uint32_t immb = (insn >> 16) & 0x7u;
                if (immh & 4u) esize = 4;
                else if (immh & 2u) esize = 2;
                else if (immh & 1u) esize = 1;
                if (esize > 0) {
                    shift = static_cast<uint8_t>(((immh << 3) | immb) - static_cast<uint32_t>(esize * 8));
                }
            }
            if (esize > 0) {
                cx.EmitLoadV128(XMM0, rn);
                if (is_q) e.Psrldq(XMM0, 8);
                if (esize == 1) {
                    if (is_u) e.Pmovzxbw(XMM0, XMM0);
                    else e.Pmovsxbw(XMM0, XMM0);
                    if (shift != 0u) e.Psllw(XMM0, shift);
                } else if (esize == 2) {
                    if (is_u) e.Pmovzxwd(XMM0, XMM0);
                    else e.Pmovsxwd(XMM0, XMM0);
                    if (shift != 0u) e.Pslld(XMM0, shift);
                } else {
                    if (is_u) e.Pmovzxdq(XMM0, XMM0);
                    else e.Pmovsxdq(XMM0, XMM0);
                    if (shift != 0u) e.Psllq(XMM0, shift);
                }
                cx.EmitStoreV128(rd, XMM0);
                return InsnEmitStatus::Continue;
            }
            cx.EmitHelperCall(reinterpret_cast<uint64_t>(&MariachiiSimdShll), [&]() {
                EmitStateArg(e);
                e.MovImm32(RSI, insn);
            }, CodegenCtx::HelperReturnPolicy::KeepRax);
            return InsnEmitStatus::Continue;
        }

        // 28s2. AdvSIMD Vector & Scalar Shift by Immediate (SHL/SSHR/USHR/SRSHR/URSHR/SSRA/USRA/SLI/SRI/SHRN/fixed-CVT)
        if (((insn & 0x9F800400u) == 0x0F000400u || (insn & 0xDF800400u) == 0x5F000400u) &&
            ((insn >> 19) & 0xFu) != 0) {
            const bool is_scalar = ((insn >> 28) & 1u) != 0;
            const bool is_q = !is_scalar && (((insn >> 30) & 1u) != 0);
            const bool is_u = ((insn >> 29) & 1u) != 0;
            const uint32_t immh = (insn >> 19) & 0xFu;
            const uint32_t immb = (insn >> 16) & 0x7u;
            const uint32_t opc = (insn >> 11) & 0x1Fu;
            const uint32_t rn = (insn >> 5) & 31u;
            const uint32_t rd = insn & 31u;
            const uint32_t immhb = (immh << 3) | immb;
            if (!is_scalar && !is_u && immh < 8u && (opc == 0x10u || opc == 0x11u) &&
                HOT_PARAM(jit_vector_fast)) {
                const unsigned sz = immh >= 4 ? 2 : immh >= 2 ? 1 : 0;
                EmitNarrow(cx, rd, rn, sz, is_q, (16u << sz) - immhb, opc == 0x11u);
                return InsnEmitStatus::Continue;
            }
            if (!is_scalar && immh >= 1u && immh <= 3u &&
                ((opc == 0x12u || opc == 0x13u) || (is_u && (opc == 0x10u || opc == 0x11u)))) {
                // SQSHRN/SQRSHRN (!U, 0x12/0x13), SQSHRUN/SQRSHRUN (U, 0x10/0x11), UQSHRN/UQRSHRN (U, 0x12/0x13)
                const uint32_t sz = (immh >= 2u) ? 1u : 0u; // 0: 8H->8B/16B, 1: 4S->4H/8H
                const uint8_t rsh = static_cast<uint8_t>((16u << sz) - immhb);
                const bool is_round = (opc & 1u) != 0u;
                const bool src_unsigned = is_u && (opc >= 0x12u);
                const bool dst_unsigned = is_u;
                cx.EmitLoadV128(XMM0, rn);
                if (is_round) {
                    e.Movdqa(XMM1, XMM0);
                    if (rsh > 1u) {
                        if (sz == 0u) e.Psrlw(XMM1, static_cast<uint8_t>(rsh - 1u));
                        else e.Psrld(XMM1, static_cast<uint8_t>(rsh - 1u));
                    }
                    e.MovImm32(RAX, sz == 0u ? 0x00010001u : 0x00000001u);
                    e.MovGprToXmm(XMM3, RAX, false);
                    e.Pshufd(XMM3, XMM3, 0);
                    e.Pand(XMM1, XMM3);
                }
                if (sz == 0u) {
                    if (src_unsigned) e.Psrlw(XMM0, rsh);
                    else e.Psraw(XMM0, rsh);
                    if (is_round) e.Paddw(XMM0, XMM1);
                } else {
                    if (src_unsigned) e.Psrld(XMM0, rsh);
                    else e.Psrad(XMM0, rsh);
                    if (is_round) e.Paddd(XMM0, XMM1);
                }
                e.Movdqa(XMM2, XMM0);
                if (src_unsigned) {
                    e.MovImm32(RAX, sz == 0u ? 0x00FF00FFu : 0x0000FFFFu);
                    e.MovGprToXmm(XMM3, RAX, false);
                    e.Pshufd(XMM3, XMM3, 0);
                    if (sz == 0u) { e.Pminuw(XMM0, XMM3); e.Pcmpeqw(XMM2, XMM0); }
                    else { e.Pminud(XMM0, XMM3); e.Pcmpeqd(XMM2, XMM0); }
                    e.Pxor(XMM1, XMM1);
                    if (sz == 0u) e.Packuswb(XMM0, XMM1);
                    else e.Packusdw(XMM0, XMM1);
                    e.Pmovmskb(RAX, XMM2);
                } else {
                    e.Pxor(XMM1, XMM1);
                    if (dst_unsigned) {
                        if (sz == 0u) { e.Packuswb(XMM0, XMM1); e.Pmovzxbw(XMM3, XMM0); e.Pcmpeqw(XMM3, XMM2); }
                        else { e.Packusdw(XMM0, XMM1); e.Pmovzxwd(XMM3, XMM0); e.Pcmpeqd(XMM3, XMM2); }
                    } else {
                        if (sz == 0u) { e.Packsswb(XMM0, XMM1); e.Pmovsxbw(XMM3, XMM0); e.Pcmpeqw(XMM3, XMM2); }
                        else { e.Packssdw(XMM0, XMM1); e.Pmovsxwd(XMM3, XMM0); e.Pcmpeqd(XMM3, XMM2); }
                    }
                    e.Pmovmskb(RAX, XMM3);
                }
                e.CmpImm32(RAX, 0xFFFF, false);
                const size_t j_nosat = e.JccRel8Placeholder(CC_E);
                e.OrMemImm32(R14, kOffFpsr, fp_exact::kFpsrQc);
                e.PatchRel8(j_nosat, e.Size());
                if (is_q) {
                    cx.EmitLoadV128(XMM1, rd);
                    e.Punpcklqdq(XMM1, XMM0);
                    cx.EmitStoreV128(rd, XMM1);
                } else {
                    cx.EmitStoreV128(rd, XMM0);
                }
                return InsnEmitStatus::Continue;
            }
            // Native SSE2 fast-path for SHL (!is_u, opc=0x0A), USHR (is_u, opc=0x00), SSHR (!is_u, opc=0x00) on H/S/D,
            // plus 8-bit SHL/USHR, USRA/SSRA (opc=0x02, B/H/S), and URSHR/SRSHR (opc=0x04, B/H/S).
            int esize = 0;
            if (immh & 8u) esize = 8;
            else if (immh & 4u) esize = 4;
            else if (immh & 2u) esize = 2;
            else if (immh & 1u) esize = 1;
            if ((!is_scalar || esize == 8) && esize >= 2 &&
                ((opc == 0x0Au && !is_u) || (opc == 0x00u && (is_u || esize <= 4)))) {
                const uint8_t lsh = static_cast<uint8_t>(immhb - static_cast<uint32_t>(esize * 8));
                const uint8_t rsh = static_cast<uint8_t>(static_cast<uint32_t>(esize * 16) - immhb);
                cx.EmitLoadV128(XMM0, rn);
                if (opc == 0x0Au) { // SHL
                    if (esize == 2) e.Psllw(XMM0, lsh);
                    else if (esize == 4) e.Pslld(XMM0, lsh);
                    else e.Psllq(XMM0, lsh);
                } else if (is_u) { // USHR
                    if (esize == 2) e.Psrlw(XMM0, rsh);
                    else if (esize == 4) e.Psrld(XMM0, rsh);
                    else e.Psrlq(XMM0, rsh);
                } else { // SSHR (H/S)
                    if (esize == 2) e.Psraw(XMM0, rsh);
                    else e.Psrad(XMM0, rsh);
                }
                cx.EmitStoreV128(rd, XMM0);
                if (!is_q) { cx.EmitZeroVHi64(rd); }
                return InsnEmitStatus::Continue;
            }
            if (!is_scalar && esize >= 1 && esize <= 4 &&
                ((esize == 1 && ((opc == 0x0Au && !is_u) || opc == 0x00u)) ||
                 opc == 0x02u || opc == 0x04u || opc == 0x06u)) {
                const uint8_t lsh = static_cast<uint8_t>(immhb - static_cast<uint32_t>(esize * 8));
                const uint8_t rsh = static_cast<uint8_t>(static_cast<uint32_t>(esize * 16) - immhb);
                auto splat_byte = [&](Xmm dst, uint8_t b) {
                    e.MovImm32(RAX, static_cast<uint32_t>(b) * 0x01010101u);
                    e.MovGprToXmm(dst, RAX, false);
                    e.Pshufd(dst, dst, 0);
                };
                auto emit_shr_vec = [&](Xmm dst, int esz, uint8_t sh, bool is_unsigned) {
                    if (esz == 1) {
                        if (is_unsigned) {
                            if (sh >= 8u) e.Pxor(dst, dst);
                            else {
                                e.Psrlw(dst, sh);
                                splat_byte(XMM3, static_cast<uint8_t>(0xFFu >> sh));
                                e.Pand(dst, XMM3);
                            }
                        } else {
                            // Arithmetic right shift of packed int8 via int16 shifts (clamps count >= 8 to 7).
                            const uint8_t eff = (sh >= 8u) ? 7u : sh;
                            e.Movdqa(XMM2, dst);
                            e.Psllw(XMM2, 8);
                            e.Psraw(XMM2, static_cast<uint8_t>(8u + eff));
                            e.MovImm32(RAX, 0x00FF00FFu);
                            e.MovGprToXmm(XMM3, RAX, false);
                            e.Pshufd(XMM3, XMM3, 0);
                            e.Pand(XMM2, XMM3);
                            e.Psraw(dst, static_cast<uint8_t>(8u + eff));
                            e.Psllw(dst, 8);
                            e.Por(dst, XMM2);
                        }
                    } else if (esz == 2) {
                        if (is_unsigned) {
                            if (sh >= 16u) e.Pxor(dst, dst);
                            else e.Psrlw(dst, sh);
                        } else {
                            e.Psraw(dst, sh);
                        }
                    } else {
                        if (is_unsigned) {
                            if (sh >= 32u) e.Pxor(dst, dst);
                            else e.Psrld(dst, sh);
                        } else {
                            e.Psrad(dst, sh);
                        }
                    }
                };
                cx.EmitLoadV128(XMM0, rn);
                if (opc == 0x0Au) { // 8-bit SHL
                    if (lsh > 0u) {
                        e.Psllw(XMM0, lsh);
                        splat_byte(XMM1, static_cast<uint8_t>(0xFFu << lsh));
                        e.Pand(XMM0, XMM1);
                    }
                    cx.EmitStoreV128(rd, XMM0);
                } else if (opc == 0x00u) { // 8-bit USHR / SSHR
                    emit_shr_vec(XMM0, 1, rsh, is_u);
                    cx.EmitStoreV128(rd, XMM0);
                } else if (opc == 0x02u) { // USRA / SSRA (B/H/S)
                    emit_shr_vec(XMM0, esize, rsh, is_u);
                    cx.EmitLoadV128(XMM1, rd);
                    if (esize == 1) e.Paddb(XMM1, XMM0);
                    else if (esize == 2) e.Paddw(XMM1, XMM0);
                    else e.Paddd(XMM1, XMM0);
                    cx.EmitStoreV128(rd, XMM1);
                } else { // URSHR / SRSHR (0x04) & URSRA / SRSRA (0x06) (B/H/S)
                    e.Movdqa(XMM1, XMM0);
                    if (rsh > 1u) {
                        if (esize == 1) e.Psrlw(XMM1, static_cast<uint8_t>(rsh - 1u));
                        else if (esize == 2) e.Psrlw(XMM1, static_cast<uint8_t>(rsh - 1u));
                        else e.Psrld(XMM1, static_cast<uint8_t>(rsh - 1u));
                    }
                    const uint32_t one_pat = (esize == 1) ? 0x01010101u : (esize == 2 ? 0x00010001u : 0x00000001u);
                    e.MovImm32(RAX, one_pat);
                    e.MovGprToXmm(XMM3, RAX, false);
                    e.Pshufd(XMM3, XMM3, 0);
                    e.Pand(XMM1, XMM3);
                    emit_shr_vec(XMM0, esize, rsh, is_u);
                    if (esize == 1) e.Paddb(XMM0, XMM1);
                    else if (esize == 2) e.Paddw(XMM0, XMM1);
                    else e.Paddd(XMM0, XMM1);
                    if (opc == 0x06u) {
                        cx.EmitLoadV128(XMM2, rd);
                        if (esize == 1) e.Paddb(XMM0, XMM2);
                        else if (esize == 2) e.Paddw(XMM0, XMM2);
                        else e.Paddd(XMM0, XMM2);
                    }
                    cx.EmitStoreV128(rd, XMM0);
                }
                if (!is_q) { cx.EmitZeroVHi64(rd); }
                return InsnEmitStatus::Continue;
            }
            if (!is_scalar && esize >= 1 && is_u && (opc == 0x0Au || opc == 0x08u)) { // SLI (0x0A) / SRI (0x08) B/H/S/D
                const uint32_t bits = static_cast<uint32_t>(esize * 8);
                const uint8_t lsh = static_cast<uint8_t>(immhb - bits);
                const uint8_t rsh = static_cast<uint8_t>(bits * 2u - immhb);
                auto splat_u32 = [&](Xmm dst, uint32_t pat) {
                    e.MovImm32(RAX, pat);
                    e.MovGprToXmm(dst, RAX, false);
                    e.Pshufd(dst, dst, 0);
                };
                if (opc == 0x0Au) { // SLI
                    cx.EmitLoadV128(XMM0, rn);
                    if (lsh > 0u) {
                        if (esize == 1) {
                            e.Psllw(XMM0, lsh);
                            splat_u32(XMM1, static_cast<uint32_t>(static_cast<uint8_t>(0xFFu << lsh)) * 0x01010101u);
                            e.Pand(XMM0, XMM1);
                        } else if (esize == 2) {
                            e.Psllw(XMM0, lsh);
                        } else if (esize == 4) {
                            e.Pslld(XMM0, lsh);
                        } else {
                            e.Psllq(XMM0, lsh);
                        }
                        cx.EmitLoadV128(XMM2, rd);
                        if (esize == 1) {
                            splat_u32(XMM1, ((1u << lsh) - 1u) * 0x01010101u);
                        } else if (esize == 2) {
                            splat_u32(XMM1, ((1u << lsh) - 1u) * 0x00010001u);
                        } else if (esize == 4) {
                            splat_u32(XMM1, (1u << lsh) - 1u);
                        } else {
                            const uint64_t km = (1ull << lsh) - 1ull;
                            EmitLoadConst128(e, XMM1, XMM3, km, km);
                        }
                        e.Pand(XMM2, XMM1);
                        e.Por(XMM0, XMM2);
                    }
                    cx.EmitStoreV128(rd, XMM0);
                } else { // SRI
                    if (rsh >= bits) {
                        if (!is_q) cx.EmitZeroVHi64(rd);
                    } else {
                        cx.EmitLoadV128(XMM0, rn);
                        if (esize == 1) {
                            e.Psrlw(XMM0, rsh);
                            splat_u32(XMM1, (0xFFu >> rsh) * 0x01010101u);
                            e.Pand(XMM0, XMM1);
                            splat_u32(XMM1, (~(0xFFu >> rsh) & 0xFFu) * 0x01010101u);
                        } else if (esize == 2) {
                            e.Psrlw(XMM0, rsh);
                            splat_u32(XMM1, (~(0xFFFFu >> rsh) & 0xFFFFu) * 0x00010001u);
                        } else if (esize == 4) {
                            e.Psrld(XMM0, rsh);
                            splat_u32(XMM1, ~(0xFFFFFFFFu >> rsh));
                        } else {
                            e.Psrlq(XMM0, rsh);
                            const uint64_t km = ~(~0ull >> rsh);
                            EmitLoadConst128(e, XMM1, XMM3, km, km);
                        }
                        cx.EmitLoadV128(XMM2, rd);
                        e.Pand(XMM2, XMM1);
                        e.Por(XMM0, XMM2);
                        cx.EmitStoreV128(rd, XMM0);
                    }
                }
                if (!is_q) cx.EmitZeroVHi64(rd);
                return InsnEmitStatus::Continue;
            }
            cx.EmitHelperCall(reinterpret_cast<uint64_t>(&MariachiiSimdShiftImm), [&]() {
                EmitStateArg(e);
                e.MovImm32(RSI, insn);
            }, CodegenCtx::HelperReturnPolicy::KeepRax);
            return InsnEmitStatus::Continue;
        }

        // 28s3. AdvSIMD Table Lookup (TBL / TBX): 0 Q 001110 000 Rm 0 len op 00 Rn Rd
        if ((insn & 0xBFE08C00u) == 0x0E000000u) {
            const bool is_q = ((insn >> 30) & 1u) != 0;
            const uint32_t rm = (insn >> 16) & 31u;
            const uint32_t len = ((insn >> 13) & 3u) + 1u;
            const bool is_tbx = ((insn >> 12) & 1u) != 0;
            const uint32_t rn = (insn >> 5) & 31u;
            const uint32_t rd = insn & 31u;
            if (((len == 1u || len == 2u) && !is_tbx) || HOT_PARAM(jit_vector_fast)) {
                EmitTableLookup(cx, rd, rn, rm, len, is_tbx, is_q);
                return InsnEmitStatus::Continue;
            }
            cx.EmitHelperCall(reinterpret_cast<uint64_t>(&MariachiiSimdTbl), [&]() {
                EmitStateArg(e);
                e.MovImm32(RSI, insn);
            }, CodegenCtx::HelperReturnPolicy::KeepRax);
            return InsnEmitStatus::Continue;
        }

        // 28y. AdvSIMD Narrow/Widen 2-Reg Misc: XTN/XTN2, SQXTUN, SQXTN/UQXTN, FCVTN, FCVTL
        if ((insn & 0x9F3E0C00u) == 0x0E200800u) {
            const uint32_t opc = (insn >> 12) & 0x1Fu;
            if (opc == 0x12u || opc == 0x14u || opc == 0x16u || opc == 0x17u) {
                const bool is_q = ((insn >> 30) & 1u) != 0;
                const bool is_u = ((insn >> 29) & 1u) != 0;
                const uint32_t size = (insn >> 22) & 3u;
                const uint32_t rn = (insn >> 5) & 31u;
                const uint32_t rd = insn & 31u;
                if (opc == 0x12u && !is_u && size <= 2u) { // XTN / XTN2
                    EmitNarrow(cx, rd, rn, size, is_q);
                    return InsnEmitStatus::Continue;
                }
                if (((opc == 0x12u && is_u) || (opc == 0x14u && !is_u)) && size <= 1u) { // SQXTUN / SQXTN (8H/4S)
                    EmitSatNarrow(cx, rd, rn, size, is_u, is_q);
                    return InsnEmitStatus::Continue;
                }
                if (opc == 0x14u && is_u && size <= 1u) { // UQXTN / UQXTN2 (8H->8B/16B, 4S->4H/8H)
                    cx.EmitLoadV128(XMM0, rn);
                    e.Movdqa(XMM2, XMM0);
                    e.MovImm32(RAX, size == 0u ? 0x00FF00FFu : 0x0000FFFFu);
                    e.MovGprToXmm(XMM3, RAX, false);
                    e.Pshufd(XMM3, XMM3, 0);
                    if (size == 0u) { e.Pminuw(XMM0, XMM3); e.Pcmpeqw(XMM2, XMM0); }
                    else { e.Pminud(XMM0, XMM3); e.Pcmpeqd(XMM2, XMM0); }
                    e.Pxor(XMM1, XMM1);
                    if (size == 0u) e.Packuswb(XMM0, XMM1);
                    else e.Packusdw(XMM0, XMM1);
                    e.Pmovmskb(RAX, XMM2);
                    e.CmpImm32(RAX, 0xFFFF, false);
                    const size_t j_nosat = e.JccRel8Placeholder(CC_E);
                    e.OrMemImm32(R14, kOffFpsr, fp_exact::kFpsrQc);
                    e.PatchRel8(j_nosat, e.Size());
                    if (is_q) {
                        cx.EmitLoadV128(XMM1, rd);
                        e.Punpcklqdq(XMM1, XMM0);
                        cx.EmitStoreV128(rd, XMM1);
                    } else {
                        cx.EmitStoreV128(rd, XMM0);
                    }
                    return InsnEmitStatus::Continue;
                }
                cx.EmitHelperCall(reinterpret_cast<uint64_t>(&MariachiiSimdNarrowWiden), [&]() {
                    EmitStateArg(e);
                    e.MovImm32(RSI, insn);
                }, CodegenCtx::HelperReturnPolicy::KeepRax);
                return InsnEmitStatus::Continue;
            }
        }

        // 28z. AdvSIMD Three Different (SADDL/UADDL/SADDW/UADDW/SSUBL/USUBL/SSUBW/USUBW/SMULL/UMULL/SMLAL/UMLAL/SQDMULL/SQDMLAL/SQDMLSL/PMULL/ADDHN)
        if ((insn & 0x9F200C00u) == 0x0E200000u &&
            (((insn >> 22) & 3u) != 3u ||
             ((((insn >> 12) & 0xFu) == 0xEu) && (((insn >> 29) & 1u) == 0u)))) {
            const bool is_q = ((insn >> 30) & 1u) != 0;
            const bool is_u = ((insn >> 29) & 1u) != 0;
            const uint32_t sz = (insn >> 22) & 3u; // 0=B->H, 1=H->S, 2=S->D
            const uint32_t rm = (insn >> 16) & 31u;
            const uint32_t opc = (insn >> 12) & 0xFu;
            const uint32_t rn = (insn >> 5) & 31u;
            const uint32_t rd = insn & 31u;
            if (opc == 0x0u || opc == 0x1u || opc == 0x2u || opc == 0x3u ||
                opc == 0x4u || opc == 0x6u ||
                ((opc == 0x5u || opc == 0x7u) && sz <= 1u) ||
                opc == 0x8u || opc == 0xAu || opc == 0xCu) {
                auto emit_widen = [&](Xmm dst, uint32_t vreg) {
                    cx.EmitLoadV128(dst, vreg);
                    if (is_q) e.Psrldq(dst, 8);
                    if (sz == 0u) { if (is_u) e.Pmovzxbw(dst, dst); else e.Pmovsxbw(dst, dst); }
                    else if (sz == 1u) { if (is_u) e.Pmovzxwd(dst, dst); else e.Pmovsxwd(dst, dst); }
                    else { if (is_u) e.Pmovzxdq(dst, dst); else e.Pmovsxdq(dst, dst); }
                };
                auto emit_add_wide = [&](Xmm d, Xmm s) {
                    if (sz == 0u) e.Paddw(d, s);
                    else if (sz == 1u) e.Paddd(d, s);
                    else e.Paddq(d, s);
                };
                auto emit_sub_wide = [&](Xmm d, Xmm s) {
                    if (sz == 0u) e.Psubw(d, s);
                    else if (sz == 1u) e.Psubd(d, s);
                    else e.Psubq(d, s);
                };
                if (opc == 0x0u || opc == 0x2u) { // ADDL / SUBL
                    emit_widen(XMM0, rn);
                    emit_widen(XMM1, rm);
                    if (opc == 0x0u) emit_add_wide(XMM0, XMM1); else emit_sub_wide(XMM0, XMM1);
                    cx.EmitStoreV128(rd, XMM0);
                    return InsnEmitStatus::Continue;
                }
                if (opc == 0x1u || opc == 0x3u) { // ADDW / SUBW
                    cx.EmitLoadV128(XMM0, rn);
                    emit_widen(XMM1, rm);
                    if (opc == 0x1u) emit_add_wide(XMM0, XMM1); else emit_sub_wide(XMM0, XMM1);
                    cx.EmitStoreV128(rd, XMM0);
                    return InsnEmitStatus::Continue;
                }
                if (opc == 0x4u || opc == 0x6u) { // ADDHN/RADDHN (0x4), SUBHN/RSUBHN (0x6)
                    cx.EmitLoadV128(XMM0, rn);
                    cx.EmitLoadV128(XMM1, rm);
                    if (opc == 0x4u) emit_add_wide(XMM0, XMM1);
                    else emit_sub_wide(XMM0, XMM1);
                    if (is_u) {
                        if (sz == 0u) {
                            e.MovImm32(RAX, 0x00800080u);
                            e.MovGprToXmm(XMM2, RAX, false);
                            e.Pshufd(XMM2, XMM2, 0);
                            e.Paddw(XMM0, XMM2);
                        } else if (sz == 1u) {
                            e.MovImm32(RAX, 0x00008000u);
                            e.MovGprToXmm(XMM2, RAX, false);
                            e.Pshufd(XMM2, XMM2, 0);
                            e.Paddd(XMM0, XMM2);
                        } else {
                            EmitLoadConst128(e, XMM2, XMM3, 0x0000000080000000ull, 0x0000000080000000ull);
                            e.Paddq(XMM0, XMM2);
                        }
                    }
                    if (sz == 0u) {
                        e.Psrlw(XMM0, 8);
                        EmitLoadConst128(e, XMM2, XMM3, 0x0E0C0A0806040200ull, 0x8080808080808080ull);
                        e.Pshufb(XMM0, XMM2);
                    } else if (sz == 1u) {
                        e.Psrld(XMM0, 16);
                        EmitLoadConst128(e, XMM2, XMM3, 0x0D0C090805040100ull, 0x8080808080808080ull);
                        e.Pshufb(XMM0, XMM2);
                    } else {
                        e.Psrlq(XMM0, 32);
                        e.Pshufd(XMM0, XMM0, 0x08);
                        e.MovqXmm(XMM0, XMM0);
                    }
                    if (is_q) {
                        cx.EmitLoadV128(XMM1, rd);
                        e.Punpcklqdq(XMM1, XMM0);
                        cx.EmitStoreV128(rd, XMM1);
                    } else {
                        cx.EmitStoreV128(rd, XMM0);
                    }
                    return InsnEmitStatus::Continue;
                }
                if ((opc == 0x5u || opc == 0x7u) && sz <= 1u) { // SABAL/UABAL (0x5), SABDL/UABDL (0x7)
                    emit_widen(XMM0, rn);
                    emit_widen(XMM1, rm);
                    emit_sub_wide(XMM0, XMM1);
                    if (sz == 0u) e.Pabsw(XMM0, XMM0);
                    else e.Pabsd(XMM0, XMM0);
                    if (opc == 0x5u) {
                        cx.EmitLoadV128(XMM2, rd);
                        emit_add_wide(XMM2, XMM0);
                        cx.EmitStoreV128(rd, XMM2);
                    } else {
                        cx.EmitStoreV128(rd, XMM0);
                    }
                    return InsnEmitStatus::Continue;
                }
                // MULL (0xC) / MLAL (0x8) / MLSL (0xA)
                emit_widen(XMM0, rn);
                emit_widen(XMM1, rm);
                if (sz == 0u) e.Pmullw(XMM0, XMM1);
                else if (sz == 1u) e.Pmulld(XMM0, XMM1);
                else { if (is_u) e.Pmuludq(XMM0, XMM1); else e.Pmuldq(XMM0, XMM1); }
                if (opc == 0x8u) {
                    cx.EmitLoadV128(XMM2, rd);
                    emit_add_wide(XMM2, XMM0);
                    cx.EmitStoreV128(rd, XMM2);
                } else if (opc == 0xAu) {
                    cx.EmitLoadV128(XMM2, rd);
                    emit_sub_wide(XMM2, XMM0);
                    cx.EmitStoreV128(rd, XMM2);
                } else {
                    cx.EmitStoreV128(rd, XMM0);
                }
                return InsnEmitStatus::Continue;
            }
            cx.EmitHelperCall(reinterpret_cast<uint64_t>(&MariachiiSimd3Diff), [&]() {
                EmitStateArg(e);
                e.MovImm32(RSI, insn);
            }, CodegenCtx::HelperReturnPolicy::KeepRax);
            return InsnEmitStatus::Continue;
        }

        // 28x. AdvSIMD Scalar DUP (element): 0101 1110 000 imm5 000001 Rn Rd
        if ((insn & 0xFFE0FC00u) == 0x5E000400u) {
            const uint32_t imm5 = (insn >> 16) & 0x1Fu;
            const uint32_t rn = (insn >> 5) & 31u;
            const uint32_t rd = insn & 31u;
            if (imm5 & 4u) { // Sd = Vn.S[idx]
                const uint32_t lane = (imm5 >> 3) & 3u;
                const Xmm xd = (cx.IsPinnedV(rd)) ? cx.PinnedV(rd) : XMM0;
                if (cx.IsPinnedV(rn)) {
                    e.Vinsertps(xd, cx.PinnedV(rn), cx.PinnedV(rn), static_cast<uint8_t>((lane << 6) | 0x0Eu));
                } else {
                    e.MovssLoad(xd, R14, kOffVMem(rn) + static_cast<int32_t>(lane * 4u));
                }
                if (!cx.IsPinnedV(rd)) e.MovdquStore(R14, kOffVMem(rd), XMM0);
                return InsnEmitStatus::Continue;
            }
            if (imm5 & 8u) { // Dd = Vn.D[idx]
                const uint32_t idx = (imm5 >> 4) & 1u;
                const Xmm xd = (cx.IsPinnedV(rd)) ? cx.PinnedV(rd) : XMM0;
                if (cx.IsPinnedV(rn)) {
                    if (idx == 0u) {
                        e.MovqXmm(xd, cx.PinnedV(rn));
                    } else {
                        e.Pshufd(XMM0, cx.PinnedV(rn), 0xEE);
                        e.MovqXmm(xd, XMM0);
                    }
                } else {
                    e.MovsdLoad(xd, R14, kOffVMem(rn) + static_cast<int32_t>(idx * 8u));
                }
                if (!cx.IsPinnedV(rd)) e.MovdquStore(R14, kOffVMem(rd), XMM0);
                return InsnEmitStatus::Continue;
            }
            cx.EmitHelperCall(reinterpret_cast<uint64_t>(&MariachiiSimdScalarDup), [&]() {
                EmitStateArg(e);
                e.MovImm32(RSI, insn);
            }, CodegenCtx::HelperReturnPolicy::KeepRax);
            return InsnEmitStatus::Continue;
        }
    return InsnEmitStatus::NotHandled;
}

} // namespace mariachii::cpu
