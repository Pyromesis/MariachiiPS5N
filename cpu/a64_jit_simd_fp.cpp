// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only


#include "cpu/a64_jit_internal.h"

namespace mariachii::cpu {
using namespace a64_jit_internal;

namespace a64_jit_internal {

// AdvSIMD 2-reg misc decode: FCVT{N,M,A,P,Z}{S,U} rounding mode, or -1.
inline int ArmSimdFcvtMode(uint32_t opc, bool sz_hi) {
    if (opc == 0x1Au) return sz_hi ? 1 : 0;
    if (opc == 0x1Bu) return sz_hi ? 3 : 2;
    if (opc == 0x1Cu && !sz_hi) return 4;
    return -1;
}
// FRINT{N(0),P(1),M(2),Z(3),A(4),I(5),X(6)} rounding mode, or -1.
inline int ArmSimdFrintMode(uint32_t opc, bool u, bool sz_hi) {
    if (opc == 0x18u && !u) return sz_hi ? 1 : 0;
    if (opc == 0x19u && !u) return sz_hi ? 3 : 2;
    if (opc == 0x18u && u && !sz_hi) return 4;
    if (opc == 0x19u && u) return sz_hi ? 5 : 6; // sz_hi=1: FRINTI, sz_hi=0: FRINTX
    return -1;
}


// AdvSIMD 3-Same FP catch-all (FADD/FSUB/FMUL/FMULX/FDIV/FMLA/FMLS/FADDP/FMAX/FMIN/FMAXP/FMINP/FMAXNMP/FMINNMP/FCM*/FABD for 2S/4S/2D + scalar)
extern "C" void MariachiiSimd3SameFp(CpuState* st, uint32_t insn) {
    fp_exact::ScopedHostFpGuard guard(st);
    const bool q = ((insn >> 30) & 1u) != 0;
    const bool u = ((insn >> 29) & 1u) != 0;
    const bool is_d = ((insn >> 22) & 1u) != 0;
    const bool sz_hi = ((insn >> 23) & 1u) != 0;
    const uint32_t rm = (insn >> 16) & 31u;
    const uint32_t opc = (insn >> 11) & 0x1Fu;
    const uint32_t rn = (insn >> 5) & 31u;
    const uint32_t rd = insn & 31u;
    const bool is_scalar = ((insn >> 28) & 1u) != 0;
    const uint32_t fpcr = st->fpcr;
    uint32_t& fpsr = st->fpsr;

    uint8_t out[16]{};
    if (!is_d) {
        const int n = is_scalar ? 1 : (q ? 4 : 2);
        uint32_t a[4]{}, b[4]{}, d[4]{}, r[4]{};
        std::memcpy(a, &st->v[rn], 16);
        std::memcpy(b, &st->v[rm], 16);
        std::memcpy(d, &st->v[rd], 16);
        for (int i = 0; i < n; ++i) {
            if (opc == 0x1Au && !u && !sz_hi) r[i] = fp_exact::FpAdd<uint32_t>(a[i], b[i], fpcr, fpsr);
            else if (opc == 0x1Au && !u && sz_hi) r[i] = fp_exact::FpSub<uint32_t>(a[i], b[i], fpcr, fpsr);
            else if (opc == 0x1Au && u && !sz_hi) {
                const int p = i * 2;
                const uint32_t x = (p < n) ? a[p] : b[p - n];
                const uint32_t y = (p + 1 < n) ? a[p + 1] : b[p + 1 - n];
                r[i] = fp_exact::FpAdd<uint32_t>(x, y, fpcr, fpsr);
            } else if (opc == 0x1Bu && u && !sz_hi) r[i] = fp_exact::FpMul<uint32_t>(a[i], b[i], fpcr, fpsr);
            else if (opc == 0x1Bu && !u && !sz_hi) r[i] = fp_exact::FpMulX<uint32_t>(a[i], b[i], fpcr, fpsr);
            else if (opc == 0x1Fu && u && !sz_hi) r[i] = fp_exact::FpDiv<uint32_t>(a[i], b[i], fpcr, fpsr);
            else if (opc == 0x1Fu && !u && !sz_hi) r[i] = fp_exact::FpRecps<uint32_t>(a[i], b[i], fpcr, fpsr);
            else if (opc == 0x1Fu && !u && sz_hi) r[i] = fp_exact::FpRsqrts<uint32_t>(a[i], b[i], fpcr, fpsr);
            else if (opc == 0x19u && !u && !sz_hi) r[i] = fp_exact::FpMulAdd<uint32_t>(d[i], a[i], b[i], fpcr, fpsr);
            else if (opc == 0x19u && !u && sz_hi) r[i] = fp_exact::FpMulAdd<uint32_t>(d[i], a[i] ^ 0x80000000u, b[i], fpcr, fpsr);
            else if (opc == 0x1Eu && !u && !sz_hi) r[i] = fp_exact::FpMaxMin<uint32_t>(a[i], b[i], true, false, fpcr, fpsr);
            else if (opc == 0x1Eu && !u && sz_hi) r[i] = fp_exact::FpMaxMin<uint32_t>(a[i], b[i], false, false, fpcr, fpsr);
            else if (opc == 0x18u && !u && !sz_hi) r[i] = fp_exact::FpMaxMin<uint32_t>(a[i], b[i], true, true, fpcr, fpsr);
            else if (opc == 0x18u && !u && sz_hi) r[i] = fp_exact::FpMaxMin<uint32_t>(a[i], b[i], false, true, fpcr, fpsr);
            else if (opc == 0x18u && u && !sz_hi) {
                const int p = i * 2;
                r[i] = fp_exact::FpMaxMin<uint32_t>((p < n) ? a[p] : b[p - n], (p + 1 < n) ? a[p + 1] : b[p + 1 - n], true, true, fpcr, fpsr);
            } else if (opc == 0x18u && u && sz_hi) {
                const int p = i * 2;
                r[i] = fp_exact::FpMaxMin<uint32_t>((p < n) ? a[p] : b[p - n], (p + 1 < n) ? a[p + 1] : b[p + 1 - n], false, true, fpcr, fpsr);
            } else if (opc == 0x1Eu && u && !sz_hi) {
                const int p = i * 2;
                r[i] = fp_exact::FpMaxMin<uint32_t>((p < n) ? a[p] : b[p - n], (p + 1 < n) ? a[p + 1] : b[p + 1 - n], true, false, fpcr, fpsr);
            } else if (opc == 0x1Eu && u && sz_hi) {
                const int p = i * 2;
                r[i] = fp_exact::FpMaxMin<uint32_t>((p < n) ? a[p] : b[p - n], (p + 1 < n) ? a[p + 1] : b[p + 1 - n], false, false, fpcr, fpsr);
            } else if (opc == 0x1Au && u && sz_hi) r[i] = fp_exact::FpAbd<uint32_t>(a[i], b[i], fpcr, fpsr);
            else if (opc == 0x1Cu && !u && !sz_hi) r[i] = fp_exact::FpCompareCond<uint32_t>(a[i], b[i], 0, fpcr, fpsr) ? ~0u : 0u;
            else if (opc == 0x1Cu && u && !sz_hi)  r[i] = fp_exact::FpCompareCond<uint32_t>(a[i], b[i], 1, fpcr, fpsr) ? ~0u : 0u;
            else if (opc == 0x1Cu && u && sz_hi)   r[i] = fp_exact::FpCompareCond<uint32_t>(a[i], b[i], 2, fpcr, fpsr) ? ~0u : 0u;
            else if (opc == 0x1Du && u && !sz_hi)  r[i] = fp_exact::FpCompareCond<uint32_t>(a[i], b[i], 3, fpcr, fpsr) ? ~0u : 0u;
            else if (opc == 0x1Du && u && sz_hi)   r[i] = fp_exact::FpCompareCond<uint32_t>(a[i], b[i], 4, fpcr, fpsr) ? ~0u : 0u;
        }
        std::memcpy(out, r, static_cast<size_t>(n * 4));
    } else if (q || is_scalar) {
        const int n = is_scalar ? 1 : 2;
        uint64_t a[2]{}, b[2]{}, d[2]{}, r[2]{};
        std::memcpy(a, &st->v[rn], 16);
        std::memcpy(b, &st->v[rm], 16);
        std::memcpy(d, &st->v[rd], 16);
        for (int i = 0; i < n; ++i) {
            if (opc == 0x1Au && !u && !sz_hi) r[i] = fp_exact::FpAdd<uint64_t>(a[i], b[i], fpcr, fpsr);
            else if (opc == 0x1Au && !u && sz_hi) r[i] = fp_exact::FpSub<uint64_t>(a[i], b[i], fpcr, fpsr);
            else if (opc == 0x1Au && u && !sz_hi) r[i] = (i == 0) ? fp_exact::FpAdd<uint64_t>(a[0], a[1], fpcr, fpsr) : fp_exact::FpAdd<uint64_t>(b[0], b[1], fpcr, fpsr);
            else if (opc == 0x1Bu && u && !sz_hi) r[i] = fp_exact::FpMul<uint64_t>(a[i], b[i], fpcr, fpsr);
            else if (opc == 0x1Bu && !u && !sz_hi) r[i] = fp_exact::FpMulX<uint64_t>(a[i], b[i], fpcr, fpsr);
            else if (opc == 0x1Fu && u && !sz_hi) r[i] = fp_exact::FpDiv<uint64_t>(a[i], b[i], fpcr, fpsr);
            else if (opc == 0x1Fu && !u && !sz_hi) r[i] = fp_exact::FpRecps<uint64_t>(a[i], b[i], fpcr, fpsr);
            else if (opc == 0x1Fu && !u && sz_hi) r[i] = fp_exact::FpRsqrts<uint64_t>(a[i], b[i], fpcr, fpsr);
            else if (opc == 0x19u && !u && !sz_hi) r[i] = fp_exact::FpMulAdd<uint64_t>(d[i], a[i], b[i], fpcr, fpsr);
            else if (opc == 0x19u && !u && sz_hi) r[i] = fp_exact::FpMulAdd<uint64_t>(d[i], a[i] ^ 0x8000000000000000ull, b[i], fpcr, fpsr);
            else if (opc == 0x1Eu && !u && !sz_hi) r[i] = fp_exact::FpMaxMin<uint64_t>(a[i], b[i], true, false, fpcr, fpsr);
            else if (opc == 0x1Eu && !u && sz_hi) r[i] = fp_exact::FpMaxMin<uint64_t>(a[i], b[i], false, false, fpcr, fpsr);
            else if (opc == 0x1Eu && u && !sz_hi) r[i] = (i == 0) ? fp_exact::FpMaxMin<uint64_t>(a[0], a[1], true, false, fpcr, fpsr) : fp_exact::FpMaxMin<uint64_t>(b[0], b[1], true, false, fpcr, fpsr);
            else if (opc == 0x1Eu && u && sz_hi) r[i] = (i == 0) ? fp_exact::FpMaxMin<uint64_t>(a[0], a[1], false, false, fpcr, fpsr) : fp_exact::FpMaxMin<uint64_t>(b[0], b[1], false, false, fpcr, fpsr);
            else if (opc == 0x18u && !u && !sz_hi) r[i] = fp_exact::FpMaxMin<uint64_t>(a[i], b[i], true, true, fpcr, fpsr);
            else if (opc == 0x18u && !u && sz_hi) r[i] = fp_exact::FpMaxMin<uint64_t>(a[i], b[i], false, true, fpcr, fpsr);
            else if (opc == 0x18u && u && !sz_hi) r[i] = (i == 0) ? fp_exact::FpMaxMin<uint64_t>(a[0], a[1], true, true, fpcr, fpsr) : fp_exact::FpMaxMin<uint64_t>(b[0], b[1], true, true, fpcr, fpsr);
            else if (opc == 0x18u && u && sz_hi) r[i] = (i == 0) ? fp_exact::FpMaxMin<uint64_t>(a[0], a[1], false, true, fpcr, fpsr) : fp_exact::FpMaxMin<uint64_t>(b[0], b[1], false, true, fpcr, fpsr);
            else if (opc == 0x1Au && u && sz_hi) r[i] = fp_exact::FpAbd<uint64_t>(a[i], b[i], fpcr, fpsr);
            else if (opc == 0x1Cu && !u && !sz_hi) r[i] = fp_exact::FpCompareCond<uint64_t>(a[i], b[i], 0, fpcr, fpsr) ? ~0ull : 0ull;
            else if (opc == 0x1Cu && u && !sz_hi)  r[i] = fp_exact::FpCompareCond<uint64_t>(a[i], b[i], 1, fpcr, fpsr) ? ~0ull : 0ull;
            else if (opc == 0x1Cu && u && sz_hi)   r[i] = fp_exact::FpCompareCond<uint64_t>(a[i], b[i], 2, fpcr, fpsr) ? ~0ull : 0ull;
            else if (opc == 0x1Du && u && !sz_hi)  r[i] = fp_exact::FpCompareCond<uint64_t>(a[i], b[i], 3, fpcr, fpsr) ? ~0ull : 0ull;
            else if (opc == 0x1Du && u && sz_hi)   r[i] = fp_exact::FpCompareCond<uint64_t>(a[i], b[i], 4, fpcr, fpsr) ? ~0ull : 0ull;
        }
        std::memcpy(out, r, static_cast<size_t>(n * 8));
    }
    std::memcpy(&st->v[rd], out, 16);
}


// AdvSIMD 2-Reg Misc FP catch-all (FABS/FNEG/FSQRT/FRECPE/FRSQRTE/FRECPX/SCVTF/UCVTF/FCVT*/FRINT*/FCM* #0)
extern "C" void MariachiiSimd2RegMiscFp(CpuState* st, uint32_t insn) {
    fp_exact::ScopedHostFpGuard guard(st);
    const bool q = ((insn >> 30) & 1u) != 0;
    const bool u = ((insn >> 29) & 1u) != 0;
    const bool sz_hi = ((insn >> 23) & 1u) != 0;
    const bool is_d = ((insn >> 22) & 1u) != 0;
    const uint32_t opc = (insn >> 12) & 0x1Fu;
    const uint32_t rn = (insn >> 5) & 31u;
    const uint32_t rd = insn & 31u;
    const bool is_scalar = ((insn >> 28) & 1u) != 0;
    const uint32_t fpcr = st->fpcr;
    uint32_t& fpsr = st->fpsr;

    uint8_t out[16]{};
    if (!is_d) {
        const int n = is_scalar ? 1 : (q ? 4 : 2);
        uint32_t a[4]{}, r[4]{};
        std::memcpy(a, &st->v[rn], 16);
        for (int i = 0; i < n; ++i) {
            if (opc == 0x0Fu && !u && sz_hi) r[i] = a[i] & 0x7FFFFFFFu;
            else if (opc == 0x0Fu && u && sz_hi) r[i] = a[i] ^ 0x80000000u;
            else if (opc == 0x1Fu && u && sz_hi) r[i] = fp_exact::FpSqrt<uint32_t>(a[i], fpcr, fpsr);
            else if (opc == 0x1Fu && !u && sz_hi) r[i] = fp_exact::FpRecpx<uint32_t>(a[i], fpcr, fpsr);
            else if (opc == 0x1Du && !u && sz_hi) r[i] = fp_exact::FpRecpe<uint32_t>(a[i], fpcr, fpsr);
            else if (opc == 0x1Du && u && sz_hi) r[i] = fp_exact::FpRsqrte<uint32_t>(a[i], fpcr, fpsr);
            else if (opc == 0x1Du && !sz_hi) r[i] = fp_exact::IntToFp<uint32_t>(a[i], 32, 0, u, fpcr, fpsr);
            else if (ArmSimdFcvtMode(opc, sz_hi) >= 0) r[i] = static_cast<uint32_t>(fp_exact::FpToFixed<uint32_t>(a[i], ArmSimdFcvtMode(opc, sz_hi), 0, u, 32, fpcr, fpsr));
            else if (ArmSimdFrintMode(opc, u, sz_hi) >= 0) r[i] = fp_exact::FpRoundInt<uint32_t>(a[i], ArmSimdFrintMode(opc, u, sz_hi), fpcr, fpsr);
            else if (opc == 0x0Cu && !u && sz_hi) r[i] = fp_exact::FpCompareCond<uint32_t>(a[i], 0u, 2, fpcr, fpsr) ? ~0u : 0u;
            else if (opc == 0x0Cu && u && sz_hi)  r[i] = fp_exact::FpCompareCond<uint32_t>(a[i], 0u, 1, fpcr, fpsr) ? ~0u : 0u;
            else if (opc == 0x0Du && !u && sz_hi) r[i] = fp_exact::FpCompareCond<uint32_t>(a[i], 0u, 0, fpcr, fpsr) ? ~0u : 0u;
            else if (opc == 0x0Du && u && sz_hi)  r[i] = fp_exact::FpCompareCond<uint32_t>(a[i], 0u, 5, fpcr, fpsr) ? ~0u : 0u;
            else if (opc == 0x0Eu && !u && sz_hi) r[i] = fp_exact::FpCompareCond<uint32_t>(a[i], 0u, 6, fpcr, fpsr) ? ~0u : 0u;
        }
        std::memcpy(out, r, static_cast<size_t>(n * 4));
    } else if (is_scalar || q) {
        const int n = is_scalar ? 1 : 2;
        uint64_t a[2]{}, r[2]{};
        std::memcpy(a, &st->v[rn], 16);
        for (int i = 0; i < n; ++i) {
            if (opc == 0x0Fu && !u && sz_hi) r[i] = a[i] & 0x7FFFFFFFFFFFFFFFull;
            else if (opc == 0x0Fu && u && sz_hi) r[i] = a[i] ^ 0x8000000000000000ull;
            else if (opc == 0x1Fu && u && sz_hi) r[i] = fp_exact::FpSqrt<uint64_t>(a[i], fpcr, fpsr);
            else if (opc == 0x1Fu && !u && sz_hi) r[i] = fp_exact::FpRecpx<uint64_t>(a[i], fpcr, fpsr);
            else if (opc == 0x1Du && !u && sz_hi) r[i] = fp_exact::FpRecpe<uint64_t>(a[i], fpcr, fpsr);
            else if (opc == 0x1Du && u && sz_hi) r[i] = fp_exact::FpRsqrte<uint64_t>(a[i], fpcr, fpsr);
            else if (opc == 0x1Du && !sz_hi) r[i] = fp_exact::IntToFp<uint64_t>(a[i], 64, 0, u, fpcr, fpsr);
            else if (ArmSimdFcvtMode(opc, sz_hi) >= 0) r[i] = fp_exact::FpToFixed<uint64_t>(a[i], ArmSimdFcvtMode(opc, sz_hi), 0, u, 64, fpcr, fpsr);
            else if (ArmSimdFrintMode(opc, u, sz_hi) >= 0) r[i] = fp_exact::FpRoundInt<uint64_t>(a[i], ArmSimdFrintMode(opc, u, sz_hi), fpcr, fpsr);
            else if (opc == 0x0Cu && !u && sz_hi) r[i] = fp_exact::FpCompareCond<uint64_t>(a[i], 0ull, 2, fpcr, fpsr) ? ~0ull : 0ull;
            else if (opc == 0x0Cu && u && sz_hi)  r[i] = fp_exact::FpCompareCond<uint64_t>(a[i], 0ull, 1, fpcr, fpsr) ? ~0ull : 0ull;
            else if (opc == 0x0Du && !u && sz_hi) r[i] = fp_exact::FpCompareCond<uint64_t>(a[i], 0ull, 0, fpcr, fpsr) ? ~0ull : 0ull;
            else if (opc == 0x0Du && u && sz_hi)  r[i] = fp_exact::FpCompareCond<uint64_t>(a[i], 0ull, 5, fpcr, fpsr) ? ~0ull : 0ull;
            else if (opc == 0x0Eu && !u && sz_hi) r[i] = fp_exact::FpCompareCond<uint64_t>(a[i], 0ull, 6, fpcr, fpsr) ? ~0ull : 0ull;
        }
        std::memcpy(out, r, static_cast<size_t>(n * 8));
    }
    std::memcpy(&st->v[rd], out, 16);
}


// AdvSIMD Vector & Scalar x Indexed Element (FMUL/FMULX/FMLA/FMLS/MUL/MLA/MLS/SMULL/UMULL/SMLAL/UMLAL/SMLSL/UMLSL/SQDMULL/SQDMLAL/SQDMLSL/SQDMULH/SQRDMULH/SQRDMLAH/SQRDMLSH)
extern "C" void MariachiiSimdByElem(CpuState* st, uint32_t insn) {
    const bool q = ((insn >> 30) & 1u) != 0;
    const bool u = ((insn >> 29) & 1u) != 0;
    const bool is_scalar = ((insn >> 28) & 1u) != 0;
    const uint32_t size = (insn >> 22) & 3u;
    const uint32_t L = (insn >> 21) & 1u;
    const uint32_t M = (insn >> 20) & 1u;
    const uint32_t rm_low = (insn >> 16) & 0xFu;
    const uint32_t opc = (insn >> 12) & 0xFu;
    const uint32_t H = (insn >> 11) & 1u;
    const uint32_t rn = (insn >> 5) & 31u;
    const uint32_t rd = insn & 31u;

    const bool is_fp = (opc == 0x1u || opc == 0x5u || opc == 0x9u);
    const bool is_widen = (opc == 0x2u || opc == 0x3u || opc == 0x6u || opc == 0x7u || opc == 0xAu || opc == 0xBu);
    const bool is_qdmulh = (opc == 0xCu || opc == 0xDu || opc == 0xFu);
    bool saturated = false;
    auto sat_s16 = [&](int64_t v) -> int16_t {
        if (v > 32767) { saturated = true; return 32767; }
        if (v < -32768) { saturated = true; return -32768; }
        return static_cast<int16_t>(v);
    };
    auto sat_s32 = [&](__int128 v) -> int32_t {
        if (v > INT32_MAX) { saturated = true; return INT32_MAX; }
        if (v < INT32_MIN) { saturated = true; return INT32_MIN; }
        return static_cast<int32_t>(v);
    };
    auto sat_s64 = [&](__int128 v) -> int64_t {
        if (v > INT64_MAX) { saturated = true; return INT64_MAX; }
        if (v < INT64_MIN) { saturated = true; return INT64_MIN; }
        return static_cast<int64_t>(v);
    };

    uint8_t out[16]{};
    if (is_fp) {
        fp_exact::ScopedHostFpGuard guard(st);
        const uint32_t fpcr = st->fpcr;
        uint32_t& fpsr = st->fpsr;
        if (size == 0u) { // H / 4H / 8H (ARMv8.2-FP16)
            const uint32_t rm = rm_low;
            const uint32_t idx = (H << 2) | (L << 1) | M;
            const int n = is_scalar ? 1 : (q ? 8 : 4);
            uint16_t a[8]{}, b[8]{}, d[8]{}, r[8]{};
            std::memcpy(a, &st->v[rn], 16);
            std::memcpy(b, &st->v[rm], 16);
            std::memcpy(d, &st->v[rd], 16);
            const uint16_t s = b[idx & 7u];
            for (int i = 0; i < n; ++i) {
                if (opc == 0x9u && !u) r[i] = fp_exact::FpMul<uint16_t>(a[i], s, fpcr, fpsr);
                else if (opc == 0x9u && u) r[i] = fp_exact::FpMulX<uint16_t>(a[i], s, fpcr, fpsr);
                else if (opc == 0x1u && !u) r[i] = fp_exact::FpMulAdd<uint16_t>(d[i], a[i], s, fpcr, fpsr);
                else if (opc == 0x5u && !u) r[i] = fp_exact::FpMulAdd<uint16_t>(d[i], static_cast<uint16_t>(a[i] ^ 0x8000u), s, fpcr, fpsr);
            }
            std::memcpy(out, r, static_cast<size_t>(n * 2));
        } else if (size == 2u) { // S / 2S / 4S
            const uint32_t rm = (M << 4) | rm_low;
            const uint32_t idx = (H << 1) | L;
            const int n = is_scalar ? 1 : (q ? 4 : 2);
            uint32_t a[4]{}, b[4]{}, d[4]{}, r[4]{};
            std::memcpy(a, &st->v[rn], 16);
            std::memcpy(b, &st->v[rm], 16);
            std::memcpy(d, &st->v[rd], 16);
            const uint32_t s = b[idx & 3u];
            for (int i = 0; i < n; ++i) {
                if (opc == 0x9u && !u) r[i] = fp_exact::FpMul<uint32_t>(a[i], s, fpcr, fpsr);
                else if (opc == 0x9u && u) r[i] = fp_exact::FpMulX<uint32_t>(a[i], s, fpcr, fpsr);
                else if (opc == 0x1u && !u) r[i] = fp_exact::FpMulAdd<uint32_t>(d[i], a[i], s, fpcr, fpsr);
                else if (opc == 0x5u && !u) r[i] = fp_exact::FpMulAdd<uint32_t>(d[i], a[i] ^ 0x80000000u, s, fpcr, fpsr);
            }
            std::memcpy(out, r, static_cast<size_t>(n * 4));
        } else if (size == 3u && q) { // D / 2D
            const uint32_t rm = (M << 4) | rm_low;
            const uint32_t idx = H;
            const int n = is_scalar ? 1 : 2;
            uint64_t a[2]{}, b[2]{}, d[2]{}, r[2]{};
            std::memcpy(a, &st->v[rn], 16);
            std::memcpy(b, &st->v[rm], 16);
            std::memcpy(d, &st->v[rd], 16);
            const uint64_t s = b[idx & 1u];
            for (int i = 0; i < n; ++i) {
                if (opc == 0x9u && !u) r[i] = fp_exact::FpMul<uint64_t>(a[i], s, fpcr, fpsr);
                else if (opc == 0x9u && u) r[i] = fp_exact::FpMulX<uint64_t>(a[i], s, fpcr, fpsr);
                else if (opc == 0x1u && !u) r[i] = fp_exact::FpMulAdd<uint64_t>(d[i], a[i], s, fpcr, fpsr);
                else if (opc == 0x5u && !u) r[i] = fp_exact::FpMulAdd<uint64_t>(d[i], a[i] ^ 0x8000000000000000ull, s, fpcr, fpsr);
            }
            std::memcpy(out, r, static_cast<size_t>(n * 8));
        }
        std::memcpy(&st->v[rd], out, 16);
        return;
    }

    if (is_widen && size == 1u) { // 4H -> 4S (or scalar H -> S)
        const uint32_t rm = rm_low;
        const uint32_t idx = (H << 2) | (L << 1) | M;
        const int n = is_scalar ? 1 : 4;
        const uint8_t* src_n = reinterpret_cast<const uint8_t*>(&st->v[rn]) + ((!is_scalar && q) ? 8 : 0);
        uint16_t a[4]{}, b[8]{};
        uint32_t d[4]{}, r[4]{};
        std::memcpy(a, src_n, 8);
        std::memcpy(b, &st->v[rm], 16);
        std::memcpy(d, &st->v[rd], 16);
        const uint16_t sb = b[idx & 7u];
        for (int i = 0; i < n; ++i) {
            if (opc == 0xAu || opc == 0x2u || opc == 0x6u) {
                const uint32_t prod = u ? (static_cast<uint32_t>(a[i]) * static_cast<uint32_t>(sb))
                                        : static_cast<uint32_t>(static_cast<int32_t>(static_cast<int16_t>(a[i])) *
                                                                static_cast<int32_t>(static_cast<int16_t>(sb)));
                if (opc == 0xAu) r[i] = prod;
                else if (opc == 0x2u) r[i] = d[i] + prod;
                else r[i] = d[i] - prod;
            } else { // SQDMULL / SQDMLAL / SQDMLSL (ARM two-step saturation: sat(2*a*b), then sat(acc +/- prod))
                const __int128 dp = static_cast<__int128>(2) *
                                    static_cast<int32_t>(static_cast<int16_t>(a[i])) *
                                    static_cast<int32_t>(static_cast<int16_t>(sb));
                const int32_t prod = sat_s32(dp);
                const __int128 acc = static_cast<int32_t>(d[i]);
                if (opc == 0xBu) r[i] = static_cast<uint32_t>(prod);
                else if (opc == 0x3u) r[i] = static_cast<uint32_t>(sat_s32(acc + prod));
                else r[i] = static_cast<uint32_t>(sat_s32(acc - prod));
            }
        }
        std::memcpy(out, r, static_cast<size_t>(n * 4));
    } else if (is_widen && size == 2u) { // 2S -> 2D (or scalar S -> D)
        const uint32_t rm = (M << 4) | rm_low;
        const uint32_t idx = (H << 1) | L;
        const int n = is_scalar ? 1 : 2;
        const uint8_t* src_n = reinterpret_cast<const uint8_t*>(&st->v[rn]) + ((!is_scalar && q) ? 8 : 0);
        uint32_t a[2]{}, b[4]{};
        uint64_t d[2]{}, r[2]{};
        std::memcpy(a, src_n, 8);
        std::memcpy(b, &st->v[rm], 16);
        std::memcpy(d, &st->v[rd], 16);
        const uint32_t sb = b[idx & 3u];
        for (int i = 0; i < n; ++i) {
            if (opc == 0xAu || opc == 0x2u || opc == 0x6u) {
                const uint64_t prod = u ? (static_cast<uint64_t>(a[i]) * static_cast<uint64_t>(sb))
                                        : static_cast<uint64_t>(static_cast<int64_t>(static_cast<int32_t>(a[i])) *
                                                                static_cast<int64_t>(static_cast<int32_t>(sb)));
                if (opc == 0xAu) r[i] = prod;
                else if (opc == 0x2u) r[i] = d[i] + prod;
                else r[i] = d[i] - prod;
            } else {
                const __int128 dp = static_cast<__int128>(2) *
                                    static_cast<int64_t>(static_cast<int32_t>(a[i])) *
                                    static_cast<int64_t>(static_cast<int32_t>(sb));
                const int64_t prod = sat_s64(dp);
                const __int128 acc = static_cast<int64_t>(d[i]);
                if (opc == 0xBu) r[i] = static_cast<uint64_t>(prod);
                else if (opc == 0x3u) r[i] = static_cast<uint64_t>(sat_s64(acc + prod));
                else r[i] = static_cast<uint64_t>(sat_s64(acc - prod));
            }
        }
        std::memcpy(out, r, static_cast<size_t>(n * 8));
    } else if (is_qdmulh && size == 1u) { // H / 4H / 8H SQDMULH/SQRDMULH/SQRDMLAH/SQRDMLSH
        const uint32_t rm = rm_low;
        const uint32_t idx = (H << 2) | (L << 1) | M;
        const int n = is_scalar ? 1 : (q ? 8 : 4);
        int16_t a[8]{}, b[8]{}, d[8]{}, r[8]{};
        std::memcpy(a, &st->v[rn], 16);
        std::memcpy(b, &st->v[rm], 16);
        std::memcpy(d, &st->v[rd], 16);
        const int64_t sb = b[idx & 7u];
        for (int i = 0; i < n; ++i) {
            const int64_t prod = 2ll * static_cast<int64_t>(a[i]) * sb;
            if (opc == 0xCu && !u) r[i] = sat_s16(prod >> 16);
            else if (opc == 0xDu && !u) r[i] = sat_s16((prod + (1ll << 15)) >> 16);
            else if (opc == 0xDu && u) r[i] = sat_s16(((static_cast<int64_t>(d[i]) << 16) + prod + (1ll << 15)) >> 16);
            else if (opc == 0xFu && u) r[i] = sat_s16(((static_cast<int64_t>(d[i]) << 16) - prod + (1ll << 15)) >> 16);
        }
        std::memcpy(out, r, static_cast<size_t>(n * 2));
    } else if (is_qdmulh && size == 2u) { // S / 2S / 4S SQDMULH/SQRDMULH/SQRDMLAH/SQRDMLSH
        const uint32_t rm = (M << 4) | rm_low;
        const uint32_t idx = (H << 1) | L;
        const int n = is_scalar ? 1 : (q ? 4 : 2);
        int32_t a[4]{}, b[4]{}, d[4]{}, r[4]{};
        std::memcpy(a, &st->v[rn], 16);
        std::memcpy(b, &st->v[rm], 16);
        std::memcpy(d, &st->v[rd], 16);
        const __int128 sb = b[idx & 3u];
        for (int i = 0; i < n; ++i) {
            const __int128 prod = static_cast<__int128>(2) * static_cast<__int128>(a[i]) * sb;
            if (opc == 0xCu && !u) r[i] = sat_s32(prod >> 32);
            else if (opc == 0xDu && !u) r[i] = sat_s32((prod + (static_cast<__int128>(1) << 31)) >> 32);
            else if (opc == 0xDu && u) r[i] = sat_s32(((static_cast<__int128>(d[i]) << 32) + prod + (static_cast<__int128>(1) << 31)) >> 32);
            else if (opc == 0xFu && u) r[i] = sat_s32(((static_cast<__int128>(d[i]) << 32) - prod + (static_cast<__int128>(1) << 31)) >> 32);
        }
        std::memcpy(out, r, static_cast<size_t>(n * 4));
    } else if (!is_fp && size == 2u) { // 2S / 4S integer MUL/MLA/MLS
        const uint32_t rm = (M << 4) | rm_low;
        const uint32_t idx = (H << 1) | L;
        const int n = q ? 4 : 2;
        uint32_t a[4]{}, b[4]{}, d[4]{}, r[4]{};
        std::memcpy(a, &st->v[rn], 16);
        std::memcpy(b, &st->v[rm], 16);
        std::memcpy(d, &st->v[rd], 16);
        const uint32_t s = b[idx & 3u];
        for (int i = 0; i < n; ++i) {
            if (opc == 0x8u) r[i] = a[i] * s;
            else if (opc == 0x0u) r[i] = d[i] + a[i] * s;
            else if (opc == 0x4u) r[i] = d[i] - a[i] * s;
        }
        std::memcpy(out, r, static_cast<size_t>(n * 4));
    } else if (!is_fp && size == 1u) { // 4H / 8H integer MUL/MLA/MLS
        const uint32_t rm = rm_low;
        const uint32_t idx = (H << 2) | (L << 1) | M;
        const int n = q ? 8 : 4;
        uint16_t a[8]{}, b[8]{}, d[8]{}, r[8]{};
        std::memcpy(a, &st->v[rn], 16);
        std::memcpy(b, &st->v[rm], 16);
        std::memcpy(d, &st->v[rd], 16);
        const uint16_t s = b[idx & 7u];
        for (int i = 0; i < n; ++i) {
            if (opc == 0x8u) r[i] = static_cast<uint16_t>(a[i] * s);
            else if (opc == 0x0u) r[i] = static_cast<uint16_t>(d[i] + a[i] * s);
            else if (opc == 0x4u) r[i] = static_cast<uint16_t>(d[i] - a[i] * s);
        }
        std::memcpy(out, r, static_cast<size_t>(n * 2));
    }
    if (saturated) st->fpsr |= fp_exact::kFpsrQc;
    std::memcpy(&st->v[rd], out, 16);
}


void MariachiiSimdScalarPairwise(CpuState* st, uint32_t insn) {
    const bool is_u = ((insn >> 29) & 1u) != 0;
    const uint32_t sz = (insn >> 22) & 3u;
    const uint32_t opc = (insn >> 12) & 0x1Fu;
    const uint32_t rn = (insn >> 5) & 31u;
    const uint32_t rd = insn & 31u;
    uint8_t src[16];
    std::memcpy(src, &st->v[rn], 16);
    uint64_t out = 0;
    if (!is_u && sz == 3u && opc == 0x1Bu) { // ADDP Dd, Vn.2D
        uint64_t a = 0, b = 0;
        std::memcpy(&a, src, 8);
        std::memcpy(&b, src + 8, 8);
        out = a + b;
    } else if (is_u) {
        fp_exact::ScopedHostFpGuard guard(st);
        const uint32_t fpcr = st->fpcr;
        uint32_t& fpsr = st->fpsr;
        const bool is_d = (sz & 1u) != 0;
        const bool is_min = (sz & 2u) != 0;
        if (!is_d) {
            uint32_t a = 0, b = 0, r = 0;
            std::memcpy(&a, src, 4);
            std::memcpy(&b, src + 4, 4);
            if (opc == 0x0Du) r = fp_exact::FpAdd<uint32_t>(a, b, fpcr, fpsr);
            else if (opc == 0x0Fu) r = fp_exact::FpMaxMin<uint32_t>(a, b, !is_min, false, fpcr, fpsr);
            else if (opc == 0x0Cu) r = fp_exact::FpMaxMin<uint32_t>(a, b, !is_min, true, fpcr, fpsr);
            out = r;
        } else {
            uint64_t a = 0, b = 0, r = 0;
            std::memcpy(&a, src, 8);
            std::memcpy(&b, src + 8, 8);
            if (opc == 0x0Du) r = fp_exact::FpAdd<uint64_t>(a, b, fpcr, fpsr);
            else if (opc == 0x0Fu) r = fp_exact::FpMaxMin<uint64_t>(a, b, !is_min, false, fpcr, fpsr);
            else if (opc == 0x0Cu) r = fp_exact::FpMaxMin<uint64_t>(a, b, !is_min, true, fpcr, fpsr);
            out = r;
        }
    }
    st->v[rd][0] = out;
    st->v[rd][1] = 0;
}


// AdvSIMD 3-Same FP16 (4H / 8H vector + H scalar)
extern "C" void MariachiiSimd3SameFp16(CpuState* st, uint32_t insn) {
    fp_exact::ScopedHostFpGuard guard(st);
    const uint32_t fpcr = st->fpcr;
    uint32_t& fpsr = st->fpsr;
    const bool q = ((insn >> 30) & 1u) != 0;
    const bool u = ((insn >> 29) & 1u) != 0;
    const bool is_scalar = ((insn >> 28) & 1u) != 0;
    const bool sz_hi = ((insn >> 23) & 1u) != 0;
    const uint32_t rm = (insn >> 16) & 31u;
    const uint32_t opc = ((insn >> 11) & 0x7u) + 0x18u;
    const uint32_t rn = (insn >> 5) & 31u;
    const uint32_t rd = insn & 31u;
    const int n = is_scalar ? 1 : (q ? 8 : 4);
    uint16_t ha[8]{}, hb[8]{}, hd[8]{}, hr[8]{};
    std::memcpy(ha, &st->v[rn], 16);
    std::memcpy(hb, &st->v[rm], 16);
    std::memcpy(hd, &st->v[rd], 16);
    for (int i = 0; i < n; ++i) {
        if (opc == 0x1Au && !u && !sz_hi) hr[i] = fp_exact::FpAdd<uint16_t>(ha[i], hb[i], fpcr, fpsr);
        else if (opc == 0x1Au && !u && sz_hi) hr[i] = fp_exact::FpSub<uint16_t>(ha[i], hb[i], fpcr, fpsr);
        else if (opc == 0x1Au && u && !sz_hi) {
            const int p = i * 2;
            hr[i] = fp_exact::FpAdd<uint16_t>((p < n) ? ha[p] : hb[p - n], (p + 1 < n) ? ha[p + 1] : hb[p + 1 - n], fpcr, fpsr);
        } else if (opc == 0x1Bu && u && !sz_hi) hr[i] = fp_exact::FpMul<uint16_t>(ha[i], hb[i], fpcr, fpsr);
        else if (opc == 0x1Bu && !u && !sz_hi) hr[i] = fp_exact::FpMulX<uint16_t>(ha[i], hb[i], fpcr, fpsr);
        else if (opc == 0x1Fu && u && !sz_hi) hr[i] = fp_exact::FpDiv<uint16_t>(ha[i], hb[i], fpcr, fpsr);
        else if (opc == 0x1Fu && !u && !sz_hi) hr[i] = fp_exact::FpRecps<uint16_t>(ha[i], hb[i], fpcr, fpsr);
        else if (opc == 0x1Fu && !u && sz_hi) hr[i] = fp_exact::FpRsqrts<uint16_t>(ha[i], hb[i], fpcr, fpsr);
        else if (opc == 0x19u && !u && !sz_hi) hr[i] = fp_exact::FpMulAdd<uint16_t>(hd[i], ha[i], hb[i], fpcr, fpsr);
        else if (opc == 0x19u && !u && sz_hi) hr[i] = fp_exact::FpMulAdd<uint16_t>(hd[i], static_cast<uint16_t>(ha[i] ^ 0x8000u), hb[i], fpcr, fpsr);
        else if (opc == 0x1Eu && !u && !sz_hi) hr[i] = fp_exact::FpMaxMin<uint16_t>(ha[i], hb[i], true, false, fpcr, fpsr);
        else if (opc == 0x1Eu && !u && sz_hi) hr[i] = fp_exact::FpMaxMin<uint16_t>(ha[i], hb[i], false, false, fpcr, fpsr);
        else if (opc == 0x18u && !u && !sz_hi) hr[i] = fp_exact::FpMaxMin<uint16_t>(ha[i], hb[i], true, true, fpcr, fpsr);
        else if (opc == 0x18u && !u && sz_hi) hr[i] = fp_exact::FpMaxMin<uint16_t>(ha[i], hb[i], false, true, fpcr, fpsr);
        else if (opc == 0x18u && u && !sz_hi) {
            const int p = i * 2;
            hr[i] = fp_exact::FpMaxMin<uint16_t>((p < n) ? ha[p] : hb[p - n], (p + 1 < n) ? ha[p + 1] : hb[p + 1 - n], true, true, fpcr, fpsr);
        } else if (opc == 0x18u && u && sz_hi) {
            const int p = i * 2;
            hr[i] = fp_exact::FpMaxMin<uint16_t>((p < n) ? ha[p] : hb[p - n], (p + 1 < n) ? ha[p + 1] : hb[p + 1 - n], false, true, fpcr, fpsr);
        } else if (opc == 0x1Eu && u && !sz_hi) {
            const int p = i * 2;
            hr[i] = fp_exact::FpMaxMin<uint16_t>((p < n) ? ha[p] : hb[p - n], (p + 1 < n) ? ha[p + 1] : hb[p + 1 - n], true, false, fpcr, fpsr);
        } else if (opc == 0x1Eu && u && sz_hi) {
            const int p = i * 2;
            hr[i] = fp_exact::FpMaxMin<uint16_t>((p < n) ? ha[p] : hb[p - n], (p + 1 < n) ? ha[p + 1] : hb[p + 1 - n], false, false, fpcr, fpsr);
        } else if (opc == 0x1Au && u && sz_hi) hr[i] = fp_exact::FpAbd<uint16_t>(ha[i], hb[i], fpcr, fpsr);
        else if (opc == 0x1Cu && !u && !sz_hi) hr[i] = fp_exact::FpCompareCond<uint16_t>(ha[i], hb[i], 0, fpcr, fpsr) ? 0xFFFFu : 0u;
        else if (opc == 0x1Cu && u && !sz_hi)  hr[i] = fp_exact::FpCompareCond<uint16_t>(ha[i], hb[i], 1, fpcr, fpsr) ? 0xFFFFu : 0u;
        else if (opc == 0x1Cu && u && sz_hi)   hr[i] = fp_exact::FpCompareCond<uint16_t>(ha[i], hb[i], 2, fpcr, fpsr) ? 0xFFFFu : 0u;
        else if (opc == 0x1Du && u && !sz_hi)  hr[i] = fp_exact::FpCompareCond<uint16_t>(ha[i], hb[i], 3, fpcr, fpsr) ? 0xFFFFu : 0u;
        else if (opc == 0x1Du && u && sz_hi)   hr[i] = fp_exact::FpCompareCond<uint16_t>(ha[i], hb[i], 4, fpcr, fpsr) ? 0xFFFFu : 0u;
    }
    uint8_t out[16]{};
    std::memcpy(out, hr, static_cast<size_t>(n * 2));
    std::memcpy(&st->v[rd], out, 16);
}

// AdvSIMD 2-Reg Misc FP16 (4H / 8H vector + H scalar)
extern "C" void MariachiiSimd2RegMiscFp16(CpuState* st, uint32_t insn) {
    fp_exact::ScopedHostFpGuard guard(st);
    const uint32_t fpcr = st->fpcr;
    uint32_t& fpsr = st->fpsr;
    const bool q = ((insn >> 30) & 1u) != 0;
    const bool u = ((insn >> 29) & 1u) != 0;
    const bool is_scalar = ((insn >> 28) & 1u) != 0;
    const bool sz_hi = ((insn >> 23) & 1u) != 0;
    const uint32_t opc = (insn >> 12) & 0x1Fu;
    const uint32_t rn = (insn >> 5) & 31u;
    const uint32_t rd = insn & 31u;
    const int n = is_scalar ? 1 : (q ? 8 : 4);
    uint16_t ha[8]{}, hr[8]{};
    std::memcpy(ha, &st->v[rn], 16);
    for (int i = 0; i < n; ++i) {
        if (opc == 0x0Fu && !u && sz_hi) hr[i] = static_cast<uint16_t>(ha[i] & 0x7FFFu);
        else if (opc == 0x0Fu && u && sz_hi) hr[i] = static_cast<uint16_t>(ha[i] ^ 0x8000u);
        else if (opc == 0x1Fu && u && sz_hi) hr[i] = fp_exact::FpSqrt<uint16_t>(ha[i], fpcr, fpsr);
        else if (opc == 0x1Fu && !u && sz_hi) hr[i] = fp_exact::FpRecpx<uint16_t>(ha[i], fpcr, fpsr);
        else if (opc == 0x1Du && !u && sz_hi) hr[i] = fp_exact::FpRecpe<uint16_t>(ha[i], fpcr, fpsr);
        else if (opc == 0x1Du && u && sz_hi) hr[i] = fp_exact::FpRsqrte<uint16_t>(ha[i], fpcr, fpsr);
        else if (opc == 0x1Du && !sz_hi) hr[i] = fp_exact::IntToFp<uint16_t>(ha[i], 16, 0, u, fpcr, fpsr);
        else if (ArmSimdFcvtMode(opc, sz_hi) >= 0) hr[i] = static_cast<uint16_t>(fp_exact::FpToFixed<uint16_t>(ha[i], ArmSimdFcvtMode(opc, sz_hi), 0, u, 16, fpcr, fpsr));
        else if (ArmSimdFrintMode(opc, u, sz_hi) >= 0) hr[i] = fp_exact::FpRoundInt<uint16_t>(ha[i], ArmSimdFrintMode(opc, u, sz_hi), fpcr, fpsr);
        else if (opc == 0x0Cu && !u && sz_hi) hr[i] = fp_exact::FpCompareCond<uint16_t>(ha[i], 0u, 2, fpcr, fpsr) ? 0xFFFFu : 0u;
        else if (opc == 0x0Cu && u && sz_hi)  hr[i] = fp_exact::FpCompareCond<uint16_t>(ha[i], 0u, 1, fpcr, fpsr) ? 0xFFFFu : 0u;
        else if (opc == 0x0Du && !u && sz_hi) hr[i] = fp_exact::FpCompareCond<uint16_t>(ha[i], 0u, 0, fpcr, fpsr) ? 0xFFFFu : 0u;
        else if (opc == 0x0Du && u && sz_hi)  hr[i] = fp_exact::FpCompareCond<uint16_t>(ha[i], 0u, 5, fpcr, fpsr) ? 0xFFFFu : 0u;
        else if (opc == 0x0Eu && !u && sz_hi) hr[i] = fp_exact::FpCompareCond<uint16_t>(ha[i], 0u, 6, fpcr, fpsr) ? 0xFFFFu : 0u;
    }
    uint8_t out[16]{};
    std::memcpy(out, hr, static_cast<size_t>(n * 2));
    std::memcpy(&st->v[rd], out, 16);
}


} // namespace a64_jit_internal

InsnEmitStatus A64Jit::TryEmitSimdFpFastInsn(InsnEmitCtx& ictx) {
    MARIACHII_UNPACK_INSN_EMIT_CTX(ictx);
        // 28. NEON 2S/4S/2D FP: FADD / FSUB / FMUL / FDIV / FMLA / FMLS / FMAX / FMIN / FMAXNM / FMINNM / FADDP(4S) / FCMEQ / FCMGE / FCMGT
        if (!exact_fp && (insn & 0x9F200400u) == 0x0E200400u) {
            const bool is_q = ((insn >> 30) & 1u) != 0;
            const uint32_t rm = (insn >> 16) & 31u;
            const uint32_t rn = (insn >> 5) & 31u;
            const uint32_t rd = insn & 31u;
            const uint32_t op_key = insn & 0xBFE0FC00u;

            bool handled = true;
            if ((op_key == 0x0E20CC00u || op_key == 0x0EA0CC00u) && is_q) {
                const Xmm xn = cx.ReadVRef128(rn, XMM0);
                const Xmm xm = cx.ReadVRef128(rm, XMM1);
                const Xmm xd = (cx.IsPinnedV(rd)) ? cx.PinnedV(rd) : (cx.EmitLoadV128(XMM2, rd), XMM2);
                if (op_key == 0x0E20CC00u) e.Vfmadd231ps(xd, xn, xm);
                else e.Vfnmadd231ps(xd, xn, xm);
                if (!cx.IsPinnedV(rd)) e.MovdquStore(R14, kOffVMem(rd), xd);
                return InsnEmitStatus::Continue;
            }
            if ((op_key == 0x0E20D400u || op_key == 0x0EA0D400u ||
                 op_key == 0x2E20DC00u || op_key == 0x2E20FC00u) && is_q) {
                const Xmm xn = cx.ReadVRef128(rn, XMM0);
                const Xmm xm = cx.ReadVRef128(rm, XMM1);
                const Xmm xd = (cx.IsPinnedV(rd)) ? cx.PinnedV(rd) : XMM0;
                if (op_key == 0x0E20D400u) e.Vaddps(xd, xn, xm);
                else if (op_key == 0x0EA0D400u) e.Vsubps(xd, xn, xm);
                else if (op_key == 0x2E20DC00u) e.Vmulps(xd, xn, xm);
                else e.Vdivps(xd, xn, xm);
                if (!cx.IsPinnedV(rd)) e.MovdquStore(R14, kOffVMem(rd), xd);
                return InsnEmitStatus::Continue;
            }
            if (op_key == 0x0E20D400u || op_key == 0x0EA0D400u || op_key == 0x2E20DC00u ||
                op_key == 0x2E20FC00u || op_key == 0x0E20CC00u || op_key == 0x0EA0CC00u ||
                op_key == 0x0E20F400u || op_key == 0x0EA0F400u || op_key == 0x0E20C400u ||
                op_key == 0x0EA0C400u || op_key == 0x2E20D400u ||
                op_key == 0x0E20E400u || op_key == 0x2E20E400u || op_key == 0x2EA0E400u ||
                op_key == 0x0E20FC00u || op_key == 0x0EA0FC00u || op_key == 0x2EA0D400u) {
                cx.EmitLoadV128(XMM0, rn);
                cx.EmitLoadV128(XMM1, rm);
                if (op_key == 0x0E20D400u) { e.Addps(XMM0, XMM1); cx.EmitStoreV128(rd, XMM0); }
                else if (op_key == 0x0EA0D400u) { e.Subps(XMM0, XMM1); cx.EmitStoreV128(rd, XMM0); }
                else if (op_key == 0x2E20DC00u) { e.Mulps(XMM0, XMM1); cx.EmitStoreV128(rd, XMM0); }
                else if (op_key == 0x2E20FC00u) { e.Divps(XMM0, XMM1); cx.EmitStoreV128(rd, XMM0); }
                else if (op_key == 0x0E20CC00u) {
                    cx.EmitLoadV128(XMM2, rd);
                    e.Vfmadd231ps(XMM2, XMM0, XMM1);
                    cx.EmitStoreV128(rd, XMM2);
                } else if (op_key == 0x0EA0CC00u) {
                    cx.EmitLoadV128(XMM2, rd);
                    e.Vfnmadd231ps(XMM2, XMM0, XMM1);
                    cx.EmitStoreV128(rd, XMM2);
                } else if (op_key == 0x0E20F400u || op_key == 0x0E20C400u) { // FMAX / FMAXNM
                    EmitVectorFpMinMax4S(e, true, op_key == 0x0E20C400u); cx.EmitStoreV128(rd, XMM0);
                } else if (op_key == 0x0EA0F400u || op_key == 0x0EA0C400u) { // FMIN / FMINNM
                    EmitVectorFpMinMax4S(e, false, op_key == 0x0EA0C400u); cx.EmitStoreV128(rd, XMM0);
                } else if (op_key == 0x2E20D400u) { // FADDP 4S/2S
                    e.Haddps(XMM0, XMM1);
                    if (!is_q) e.Shufps(XMM0, XMM0, 0x08);
                    cx.EmitStoreV128(rd, XMM0);
                } else if (op_key == 0x0E20E400u) { // FCMEQ
                    e.Cmpps(XMM0, XMM1, 0); cx.EmitStoreV128(rd, XMM0);
                } else if (op_key == 0x2E20E400u) { // FCMGE (rm <= rn)
                    e.Cmpps(XMM1, XMM0, 2); cx.EmitStoreV128(rd, XMM1);
                } else if (op_key == 0x2EA0E400u) { // FCMGT (rm < rn)
                    e.Cmpps(XMM1, XMM0, 1); cx.EmitStoreV128(rd, XMM1);
                } else if (op_key == 0x0E20FC00u || op_key == 0x0EA0FC00u) { // FRECPS / FRSQRTS
                    if (op_key == 0x0E20FC00u) { // FRECPS: 2.0f - a * b
                        e.MovImm32(RAX, 0x40000000u);
                        e.MovGprToXmm(XMM2, RAX, false);
                        e.Shufps(XMM2, XMM2, 0x00);
                        e.Vfnmadd231ps(XMM2, XMM0, XMM1);
                    } else { // FRSQRTS: (3.0f - a * b) * 0.5f
                        e.MovImm32(RAX, 0x40400000u);
                        e.MovGprToXmm(XMM2, RAX, false);
                        e.Shufps(XMM2, XMM2, 0x00);
                        e.Vfnmadd231ps(XMM2, XMM0, XMM1);
                        e.MovImm32(RAX, 0x3F000000u);
                        e.MovGprToXmm(XMM3, RAX, false);
                        e.Shufps(XMM3, XMM3, 0x00);
                        e.Mulps(XMM2, XMM3);
                    }
                    // Guard 0*inf / inf*0 and FRSQRTS intermediate overflow (x - x is NaN for both NaN and +/-inf).
                    e.Movdqa(XMM3, XMM2);
                    e.Subps(XMM3, XMM2);
                    e.Cmpps(XMM3, XMM3, 3); // UNORD: all-1s in any NaN or +/-inf lane
                    e.Movmskps(RAX, XMM3);
                    if (!is_q) e.AndImm32(RAX, 3, false);
                    e.Test(RAX, RAX, false);
                    const size_t j_slow = e.JccRel32Placeholder(CC_NE);
                    cx.EmitStoreV128(rd, XMM2);
                    const size_t j_done = e.JmpRel32Placeholder();
                    e.PatchRel32(j_slow, e.Size());
                    cx.EmitHelperCall(reinterpret_cast<uint64_t>(&MariachiiSimd3SameFp), [&]() {
                        EmitStateArg(e); e.MovImm32(RSI, insn);
                    }, CodegenCtx::HelperReturnPolicy::KeepRax);
                    e.PatchRel32(j_done, e.Size());
                } else { // FABD: |a - b|
                    e.Subps(XMM0, XMM1);
                    e.MovImm32(RAX, 0x7FFFFFFFu);
                    e.MovGprToXmm(XMM2, RAX, false);
                    e.Shufps(XMM2, XMM2, 0x00);
                    e.Andps(XMM0, XMM2);
                    cx.EmitStoreV128(rd, XMM0);
                }
                if (!is_q) {
                    cx.EmitZeroVHi64(rd);
                }
            } else if (is_q && (op_key == 0x0E60D400u || op_key == 0x0EE0D400u ||
                                op_key == 0x2E60DC00u || op_key == 0x2E60FC00u ||
                                op_key == 0x0E60CC00u || op_key == 0x0EE0CC00u)) {
                const Xmm xn = cx.ReadVRef128(rn, XMM0);
                const Xmm xm = cx.ReadVRef128(rm, XMM1);
                if (op_key == 0x0E60CC00u || op_key == 0x0EE0CC00u) {
                    const Xmm xd = (cx.IsPinnedV(rd)) ? cx.PinnedV(rd) : (cx.EmitLoadV128(XMM2, rd), XMM2);
                    if (op_key == 0x0E60CC00u) e.Vfmadd231pd(xd, xn, xm);
                    else e.Vfnmadd231pd(xd, xn, xm);
                    if (!cx.IsPinnedV(rd)) e.MovdquStore(R14, kOffVMem(rd), xd);
                } else {
                    const Xmm xd = (cx.IsPinnedV(rd)) ? cx.PinnedV(rd) : XMM0;
                    if (op_key == 0x0E60D400u) e.Vaddpd(xd, xn, xm);
                    else if (op_key == 0x0EE0D400u) e.Vsubpd(xd, xn, xm);
                    else if (op_key == 0x2E60DC00u) e.Vmulpd(xd, xn, xm);
                    else e.Vdivpd(xd, xn, xm);
                    if (!cx.IsPinnedV(rd)) e.MovdquStore(R14, kOffVMem(rd), xd);
                }
            } else {
                handled = false;
            }
            if (handled) return InsnEmitStatus::Continue;
        }
    return InsnEmitStatus::NotHandled;
}

InsnEmitStatus A64Jit::TryEmitSimdFp2RegInsn(InsnEmitCtx& ictx) {
    MARIACHII_UNPACK_INSN_EMIT_CTX(ictx);
        // 28k. AdvSIMD 2-reg misc: FNEG, FABS, NOT(MVN), NEG (S/D), SCVTF/FCVTZS (S/D)
        if ((insn & 0x9F3E0C00u) == 0x0E200800u) {
            const bool is_q = ((insn >> 30) & 1u) != 0;
            const uint32_t u_bit = (insn >> 29) & 1u;
            const uint32_t sz = (insn >> 22) & 3u;
            const uint32_t opc = (insn >> 12) & 0x1Fu;
            const uint32_t rn = (insn >> 5) & 31u;
            const uint32_t rd = insn & 31u;
            if (opc == 0x0F && (sz & 2u) != 0) { // FABS (U=0) / FNEG (U=1), sz=2(S) or 3(D)
                const bool is_d = (sz == 3);
                const Xmm xn = cx.ReadVRef128(rn, XMM1);
                const Xmm xd_out = (cx.IsPinnedV(rd) && is_q) ? cx.PinnedV(rd) : XMM0;
                e.Pcmpeqd(XMM2, XMM2);
                if (u_bit == 1) {
                    if (is_d) e.Psllq(XMM2, 63);
                    else e.Pslld(XMM2, 31);
                    e.Vpxor(xd_out, xn, XMM2);
                } else {
                    if (is_d) e.Psrlq(XMM2, 1);
                    else e.Psrld(XMM2, 1);
                    e.Vpand(xd_out, xn, XMM2);
                }
                if (!is_q) {
                    if (cx.IsPinnedV(rd)) e.MovqXmm(cx.PinnedV(rd), XMM0);
                    else { e.MovqXmm(XMM0, XMM0); e.MovdquStore(R14, kOffVMem(rd), XMM0); }
                } else if (!cx.IsPinnedV(rd)) {
                    e.MovdquStore(R14, kOffVMem(rd), XMM0);
                }
                return InsnEmitStatus::Continue;
            }
            if (opc == 0x05 && u_bit == 1 && sz == 0) { // NOT / MVN
                const Xmm xn = cx.ReadVRef128(rn, XMM1);
                const Xmm xd_out = (cx.IsPinnedV(rd) && is_q) ? cx.PinnedV(rd) : XMM0;
                e.Pcmpeqd(XMM2, XMM2);
                e.Vpxor(xd_out, xn, XMM2);
                if (!is_q) {
                    if (cx.IsPinnedV(rd)) e.MovqXmm(cx.PinnedV(rd), XMM0);
                    else { e.MovqXmm(XMM0, XMM0); e.MovdquStore(R14, kOffVMem(rd), XMM0); }
                } else if (!cx.IsPinnedV(rd)) {
                    e.MovdquStore(R14, kOffVMem(rd), XMM0);
                }
                return InsnEmitStatus::Continue;
            }
            if (opc == 0x0B && u_bit == 1 && sz >= 2) { // NEG (2S/4S/2D)
                const Xmm xn = cx.ReadVRef128(rn, XMM1);
                const Xmm xd_out = (cx.IsPinnedV(rd) && is_q) ? cx.PinnedV(rd) : XMM0;
                e.Pxor(XMM2, XMM2);
                if (sz == 3) e.Vpsubq(xd_out, XMM2, xn);
                else e.Vpsubd(xd_out, XMM2, xn);
                if (!is_q) {
                    if (cx.IsPinnedV(rd)) e.MovqXmm(cx.PinnedV(rd), XMM0);
                    else { e.MovqXmm(XMM0, XMM0); e.MovdquStore(R14, kOffVMem(rd), XMM0); }
                } else if (!cx.IsPinnedV(rd)) {
                    e.MovdquStore(R14, kOffVMem(rd), XMM0);
                }
                return InsnEmitStatus::Continue;
            }
            if (!exact_fp && opc == 0x1F && u_bit == 1 && (sz == 2 || (sz == 3 && is_q))) { // FSQRT (2S/4S/2D)
                cx.EmitLoadV128(XMM0, rn);
                if (sz == 3) e.Sqrtpd(XMM0, XMM0);
                else e.Sqrtps(XMM0, XMM0);
                cx.EmitStoreV128(rd, XMM0);
                if (!is_q) { cx.EmitZeroVHi64(rd); }
                return InsnEmitStatus::Continue;
            }
            if (!exact_fp && ((opc == 0x1D && (sz & 2u) == 0 && u_bit == 0) ||
                (opc == 0x1B && (sz & 2u) != 0 && u_bit == 0 && (sz & 1u) == 0))) { // SCVTF (2S/4S/2D) / FCVTZS (2S/4S)
                const bool is_d = (sz & 1u) != 0;
                if (!is_d) {
                    cx.EmitLoadV128(XMM0, rn);
                    if (opc == 0x1D) {
                        e.Cvtdq2ps(XMM0, XMM0);
                        cx.EmitStoreV128(rd, XMM0);
                        if (!is_q) { cx.EmitZeroVHi64(rd); }
                    } else {
                        // FCVTZS 2S/4S: x86 CVTTPS2DQ produces 0x80000000 on NaN/overflow; fall back for exact ARM saturation.
                        e.Cvttps2dq(XMM0, XMM0);
                        e.MovImm32(RAX, 0x80000000u);
                        e.MovGprToXmm(XMM1, RAX, false);
                        e.Shufps(XMM1, XMM1, 0x00);
                        e.Pcmpeqd(XMM1, XMM0);
                        e.Movmskps(RAX, XMM1);
                        if (!is_q) e.AndImm32(RAX, 3, false);
                        e.Test(RAX, RAX, false);
                        const size_t j_slow = e.JccRel32Placeholder(CC_NE);
                        cx.EmitStoreV128(rd, XMM0);
                        if (!is_q) { cx.EmitZeroVHi64(rd); }
                        const size_t j_done = e.JmpRel32Placeholder();
                        e.PatchRel32(j_slow, e.Size());
                        cx.EmitHelperCall(reinterpret_cast<uint64_t>(&MariachiiSimd2RegMiscFp), [&]() {
                            EmitStateArg(e); e.MovImm32(RSI, insn);
                        }, CodegenCtx::HelperReturnPolicy::KeepRax);
                        e.PatchRel32(j_done, e.Size());
                    }
                    return InsnEmitStatus::Continue;
                }
                // SCVTF 2D (FCVTZS 2D falls through to Section 28v for exact saturating 64-bit conversion)
                cx.EmitFlushOneV(rn);
                const int lanes = is_q ? 2 : 1;
                for (int l = 0; l < lanes; ++l) {
                    const int32_t off = l * 8;
                    e.Load64(RAX, R14, kOffVMem(rn) + off);
                    e.Cvtsi2sd(XMM0, RAX, true);
                    e.MovXmmToGpr(RAX, XMM0, true);
                    e.Store64(R14, kOffVMem(rd) + off, RAX);
                }
                if (!is_q) { e.StoreImm32(R14, kOffVMem(rd) + 8, 0); e.StoreImm32(R14, kOffVMem(rd) + 12, 0); }
                cx.EmitReloadOneV(rd);
                return InsnEmitStatus::Continue;
            }
        }
    return InsnEmitStatus::NotHandled;
}

InsnEmitStatus A64Jit::TryEmitSimdFpScalarInsn(InsnEmitCtx& ictx) {
    MARIACHII_UNPACK_INSN_EMIT_CTX(ictx);
        // 28n. AdvSIMD Scalar 2-reg misc: SCVTF / UCVTF / FCVTZS / FCVTZU / NEG (0x5E200800 / 0x7E200800)
        if ((insn & 0xDF3E0C00u) == 0x5E200800u) {
            const uint32_t u_bit = (insn >> 29) & 1u;
            const uint32_t sz = (insn >> 22) & 3u;
            const uint32_t opc = (insn >> 12) & 0x1Fu;
            const uint32_t rn = (insn >> 5) & 31u;
            const uint32_t rd = insn & 31u;
            if (!exact_fp && opc == 0x1D && (sz & 2u) == 0) {
                // SCVTF (U=0, opc=0x1D), UCVTF (U=1, opc=0x1D)
                const bool is_d = (sz & 1u) != 0;
                if (is_d) cx.EmitLoadV64ToGpr(RAX, rn);
                else cx.EmitLoadV32ToGpr(RAX, rn);
                e.Xorps(XMM0, XMM0);
                if (is_d && u_bit == 1u) { // Exact IEEE-754 UCVTF Dd, Dn (sticky rounding for >= 2^63)
                    e.Test(RAX, RAX, true);
                    const size_t j_big = e.JccRel32Placeholder(CC_S);
                    e.Cvtsi2sd(XMM0, RAX, true);
                    const size_t j_done = e.JmpRel32Placeholder();
                    e.PatchRel32(j_big, e.Size());
                    e.Mov(RCX, RAX, true);
                    e.ShrImm(RAX, 1, true);
                    e.AndImm32(RCX, 1, false);
                    e.Or(RAX, RCX, true);
                    e.Cvtsi2sd(XMM0, RAX, true);
                    e.Addsd(XMM0, XMM0);
                    e.PatchRel32(j_done, e.Size());
                } else {
                    const bool use64 = is_d || (u_bit == 1u);
                    if (is_d) e.Cvtsi2sd(XMM0, RAX, use64);
                    else e.Cvtsi2ss(XMM0, RAX, use64);
                }
                e.MovXmmToGpr(RAX, XMM0, is_d);
                cx.EmitStoreGprToV64ZeroHi(rd, RAX);
                return InsnEmitStatus::Continue;
            }
            if (!exact_fp && opc == 0x1B && (sz & 2u) != 0 && !(u_bit == 1u && (sz & 1u) != 0)) {
                // Fast FCVTZS (Sd/Dd) and FCVTZU (Sd) with exact saturation/NaN fallback; FCVTZU Dd falls through below.
                const bool is_d = (sz & 1u) != 0;
                if (is_d) cx.EmitLoadVd(XMM0, rn);
                else cx.EmitLoadVs(XMM0, rn);
                size_t j_slow = 0;
                if (u_bit == 0u) {
                    if (is_d) {
                        e.Cvttsd2si(RAX, XMM0, true);
                        e.MovImm64(RCX, 0x8000000000000000ull);
                        e.Cmp(RAX, RCX, true);
                    } else {
                        e.Cvttss2si(RAX, XMM0, false);
                        e.CmpImm32(RAX, static_cast<int32_t>(0x80000000u), false);
                    }
                    j_slow = e.JccRel32Placeholder(CC_E);
                } else {
                    e.Cvttss2si(RAX, XMM0, true);
                    e.Mov(RCX, RAX, true);
                    e.ShrImm(RCX, 32, true);
                    e.Test(RCX, RCX, true);
                    j_slow = e.JccRel32Placeholder(CC_NE);
                }
                cx.EmitStoreGprToV64ZeroHi(rd, RAX);
                const size_t j_done = e.JmpRel32Placeholder();
                e.PatchRel32(j_slow, e.Size());
                cx.EmitHelperCall(reinterpret_cast<uint64_t>(&MariachiiSimd2RegMiscFp), [&]() {
                    EmitStateArg(e); e.MovImm32(RSI, insn);
                }, CodegenCtx::HelperReturnPolicy::KeepRax);
                e.PatchRel32(j_done, e.Size());
                return InsnEmitStatus::Continue;
            }
            if ((opc == 0x16u && u_bit == 1u && sz == 1u) ||
                (((opc == 0x12u && u_bit == 1u) || opc == 0x14u) && sz <= 2u)) {
                // Scalar FCVTXN (Sd, Dn) and scalar saturating narrow (SQXTUN / SQXTN / UQXTN)
                cx.EmitHelperCall(reinterpret_cast<uint64_t>(&MariachiiSimdNarrowWiden), [&]() {
                    EmitStateArg(e); e.MovImm32(RSI, insn);
                }, CodegenCtx::HelperReturnPolicy::KeepRax);
                return InsnEmitStatus::Continue;
            }
            if (opc == 0x0B && u_bit == 1 && sz == 3) { // NEG Dd, Dn
                cx.EmitLoadV64ToGpr(RAX, rn);
                e.Neg(RAX, true);
                cx.EmitStoreGprToV64ZeroHi(rd, RAX);
                return InsnEmitStatus::Continue;
            }
            const bool sz_hi = (sz & 2u) != 0;
            if (ArmSimdFcvtMode(opc, sz_hi) >= 0 ||
                (!sz_hi && opc == 0x1Du) ||
                (sz_hi && (opc == 0x0Cu || opc == 0x0Du || (opc == 0x0Eu && !u_bit) ||
                           opc == 0x1Du || (opc == 0x1Fu && !u_bit)))) {
                // Scalar FCVT{N,M,A,P,Z}{S,U}, FRECPE, FRSQRTE, FRECPX, FCM{GT,GE,EQ,LE,LT} #0
                cx.EmitHelperCall(reinterpret_cast<uint64_t>(&MariachiiSimd2RegMiscFp), [&]() {
                    EmitStateArg(e);
                    e.MovImm32(RSI, insn);
                }, CodegenCtx::HelperReturnPolicy::KeepRax);
                return InsnEmitStatus::Continue;
            }
        }

        // 28n2. AdvSIMD Scalar Pairwise: ADDP / FADDP / FMAXP / FMINP / FMAXNMP / FMINNMP (0x5E300800 / 0x7E300800)
        if ((insn & 0xDF3E0C00u) == 0x5E300800u) {
            const uint32_t u_bit = (insn >> 29) & 1u;
            const uint32_t sz = (insn >> 22) & 3u;
            const uint32_t opc = (insn >> 12) & 0x1Fu;
            const uint32_t rn = (insn >> 5) & 31u;
            const uint32_t rd = insn & 31u;
            if (!u_bit && sz == 3u && opc == 0x1Bu) { // ADDP Dd, Vn.2D
                cx.EmitLoadV128(XMM0, rn);
                e.Movdqa(XMM1, XMM0);
                e.Psrldq(XMM1, 8);
                e.Paddq(XMM0, XMM1);
                e.MovqXmm(XMM0, XMM0);
                cx.EmitStoreV128(rd, XMM0);
                return InsnEmitStatus::Continue;
            }
            if (u_bit && (opc == 0x0Du || opc == 0x0Fu || opc == 0x0Cu)) {
                const bool is_d = (sz & 1u) != 0;
                const bool is_min = (sz & 2u) != 0;
                if (!exact_fp && !is_d) {
                    cx.EmitLoadV128(XMM0, rn);
                    e.Movdqa(XMM1, XMM0);
                    e.Shufps(XMM1, XMM1, 0x55);
                    if (opc == 0x0Du) {
                        e.Addss(XMM0, XMM1);
                    } else {
                        EmitVectorFpMinMax4S(e, !is_min, opc == 0x0Cu);
                    }
                    e.MovXmmToGpr(RAX, XMM0, false);
                    cx.EmitStoreGprToV64ZeroHi(rd, RAX);
                    return InsnEmitStatus::Continue;
                }
                if (!exact_fp && opc == 0x0Du) { // FADDP Dd, Vn.2D
                    cx.EmitLoadV128(XMM0, rn);
                    e.Movdqa(XMM1, XMM0);
                    e.Psrldq(XMM1, 8);
                    e.Addsd(XMM0, XMM1);
                    e.MovqXmm(XMM0, XMM0);
                    cx.EmitStoreV128(rd, XMM0);
                    return InsnEmitStatus::Continue;
                }
                cx.EmitHelperCall(reinterpret_cast<uint64_t>(&MariachiiSimdScalarPairwise), [&]() {
                    EmitStateArg(e);
                    e.MovImm32(RSI, insn);
                }, CodegenCtx::HelperReturnPolicy::KeepRax);
                return InsnEmitStatus::Continue;
            }
        }
    return InsnEmitStatus::NotHandled;
}

InsnEmitStatus A64Jit::TryEmitSimdFpGeneralInsn(InsnEmitCtx& ictx) {
    MARIACHII_UNPACK_INSN_EMIT_CTX(ictx);
        // 28w. AdvSIMD Vector & Scalar x Indexed Element (FMUL/FMLA/FMLS/MUL/MLA/MLS/SMULL/UMULL/SMLAL/UMLAL/SMLSL/UMLSL/SQDMULL/SQDMULH/SQRDMULH/SQRDMLAH/SQRDMLSH)
        if ((insn & 0x9F000400u) == 0x0F000000u || (insn & 0xDF000400u) == 0x5F000000u) {
            const uint32_t opc = (insn >> 12) & 0xFu;
            if (opc != 0xEu) {
                const bool q = ((insn >> 30) & 1u) != 0;
                const bool u = ((insn >> 29) & 1u) != 0;
                const bool is_scalar = ((insn >> 28) & 1u) != 0;
                const uint32_t size = (insn >> 22) & 3u;
                const uint32_t L = (insn >> 21) & 1u;
                const uint32_t M = (insn >> 20) & 1u;
                const uint32_t rm_low = (insn >> 16) & 0xFu;
                const uint32_t H = (insn >> 11) & 1u;
                const uint32_t rn = (insn >> 5) & 31u;
                const uint32_t rd = insn & 31u;
                const bool is_fp = (opc == 0x1u || opc == 0x5u || opc == 0x9u);

                if (!exact_fp && is_fp && !u && size == 2u && (opc == 0x9u || opc == 0x1u || opc == 0x5u)) {
                    const uint32_t rm = (M << 4) | rm_low;
                    const uint32_t eidx = (H << 1) | L;
                    if (is_scalar) {
                        const Xmm xn = cx.ReadVsRef(rn, XMM0);
                        Xmm xm = XMM1;
                        if (cx.IsPinnedV(rm)) {
                            if (eidx == 0u) xm = cx.PinnedV(rm);
                            else e.Pshufd(XMM1, cx.PinnedV(rm), static_cast<uint8_t>(eidx * 0x55u));
                        } else {
                            e.MovssLoad(XMM1, R14, kOffVMem(rm) + static_cast<int32_t>(eidx * 4u));
                        }
                        if (opc == 0x9u) {
                            e.Vmulss(XMM0, xn, xm);
                            const Xmm xd = (cx.IsPinnedV(rd)) ? cx.PinnedV(rd) : XMM0;
                            e.Vinsertps(xd, XMM0, XMM0, 0x0E);
                            if (!cx.IsPinnedV(rd)) e.MovdquStore(R14, kOffVMem(rd), XMM0);
                        } else {
                            const bool direct_d = (cx.IsPinnedV(rd) && rd != rn && (xm != cx.PinnedV(rd)));
                            const Xmm xd = direct_d ? cx.PinnedV(rd) : XMM2;
                            cx.EmitLoadVs(xd, rd);
                            if (opc == 0x1u) e.Vfmadd231ss(xd, xn, xm);
                            else e.Vfnmadd231ss(xd, xn, xm);
                            if (!direct_d) cx.EmitStoreV128(rd, XMM2);
                        }
                    } else {
                        const Xmm xn = cx.ReadVRef128(rn, XMM0);
                        if (cx.IsPinnedV(rm)) {
                            e.Pshufd(XMM1, cx.PinnedV(rm), static_cast<uint8_t>(eidx * 0x55u));
                        } else {
                            e.VbroadcastssLoad(XMM1, R14, kOffVMem(rm) + static_cast<int32_t>(eidx * 4u));
                        }
                        if (q) {
                            if (opc == 0x9u) {
                                const Xmm xd = (cx.IsPinnedV(rd)) ? cx.PinnedV(rd) : XMM0;
                                e.Vmulps(xd, xn, XMM1);
                                if (!cx.IsPinnedV(rd)) e.MovdquStore(R14, kOffVMem(rd), xd);
                            } else {
                                const Xmm xd = (cx.IsPinnedV(rd)) ? cx.PinnedV(rd) : (cx.EmitLoadV128(XMM2, rd), XMM2);
                                if (opc == 0x1u) e.Vfmadd231ps(xd, xn, XMM1);
                                else e.Vfnmadd231ps(xd, xn, XMM1);
                                if (!cx.IsPinnedV(rd)) e.MovdquStore(R14, kOffVMem(rd), xd);
                            }
                        } else {
                            Xmm res = XMM0;
                            if (opc == 0x9u) {
                                e.Vmulps(XMM0, xn, XMM1);
                            } else {
                                cx.EmitLoadV128(XMM2, rd);
                                if (opc == 0x1u) e.Vfmadd231ps(XMM2, xn, XMM1);
                                else e.Vfnmadd231ps(XMM2, xn, XMM1);
                                res = XMM2;
                            }
                            if (cx.IsPinnedV(rd)) {
                                e.MovqXmm(cx.PinnedV(rd), res);
                            } else {
                                e.MovqXmm(XMM0, res);
                                e.MovdquStore(R14, kOffVMem(rd), XMM0);
                            }
                        }
                    }
                    return InsnEmitStatus::Continue;
                }
                if (!exact_fp && is_fp && !u && size == 3u && q && (opc == 0x9u || opc == 0x1u || opc == 0x5u)) {
                    const uint32_t rm = (M << 4) | rm_low;
                    if (is_scalar) {
                        const Xmm xn = cx.ReadVdRef(rn, XMM0);
                        Xmm xm = XMM1;
                        if (cx.IsPinnedV(rm)) {
                            if (H == 0u) xm = cx.PinnedV(rm);
                            else e.Pshufd(XMM1, cx.PinnedV(rm), 0xEE);
                        } else {
                            e.MovsdLoad(XMM1, R14, kOffVMem(rm) + static_cast<int32_t>(H * 8u));
                        }
                        if (opc == 0x9u) {
                            e.Vmulsd(XMM0, xn, xm);
                            const Xmm xd = (cx.IsPinnedV(rd)) ? cx.PinnedV(rd) : XMM0;
                            e.MovqXmm(xd, XMM0);
                            if (!cx.IsPinnedV(rd)) e.MovdquStore(R14, kOffVMem(rd), XMM0);
                        } else {
                            const bool direct_d = (cx.IsPinnedV(rd) && rd != rn && (xm != cx.PinnedV(rd)));
                            const Xmm xd = direct_d ? cx.PinnedV(rd) : XMM2;
                            cx.EmitLoadVd(xd, rd);
                            if (opc == 0x1u) e.Vfmadd231sd(xd, xn, xm);
                            else e.Vfnmadd231sd(xd, xn, xm);
                            if (!direct_d) cx.EmitStoreV128(rd, XMM2);
                        }
                    } else {
                        const Xmm xn = cx.ReadVRef128(rn, XMM0);
                        if (cx.IsPinnedV(rm)) {
                            e.Pshufd(XMM1, cx.PinnedV(rm), H ? 0xEEu : 0x44u);
                        } else {
                            e.MovddupLoad(XMM1, R14, kOffVMem(rm) + static_cast<int32_t>(H * 8u));
                        }
                        if (opc == 0x9u) {
                            const Xmm xd = (cx.IsPinnedV(rd)) ? cx.PinnedV(rd) : XMM0;
                            e.Vmulpd(xd, xn, XMM1);
                            if (!cx.IsPinnedV(rd)) e.MovdquStore(R14, kOffVMem(rd), XMM0);
                        } else {
                            const Xmm xd = (cx.IsPinnedV(rd)) ? cx.PinnedV(rd) : (cx.EmitLoadV128(XMM2, rd), XMM2);
                            if (opc == 0x1u) e.Vfmadd231pd(xd, xn, XMM1);
                            else e.Vfnmadd231pd(xd, xn, XMM1);
                            if (!cx.IsPinnedV(rd)) e.MovdquStore(R14, kOffVMem(rd), XMM2);
                        }
                    }
                    return InsnEmitStatus::Continue;
                }
                if (!is_fp && !is_scalar && !u && (size == 1u || size == 2u) &&
                    (opc == 0x8u || opc == 0x0u || opc == 0x4u)) { // Integer MUL / MLA / MLS by element (4H/8H/2S/4S)
                    if (size == 1u) {
                        const uint32_t rm = rm_low;
                        const uint32_t eidx = (H << 2) | (L << 1) | M;
                        cx.EmitLoadV128(XMM1, rm);
                        if (eidx < 4u) {
                            e.Pshuflw(XMM1, XMM1, static_cast<uint8_t>(eidx * 0x55u));
                            e.Pshufd(XMM1, XMM1, 0x00u);
                        } else {
                            e.Pshufhw(XMM1, XMM1, static_cast<uint8_t>((eidx - 4u) * 0x55u));
                            e.Pshufd(XMM1, XMM1, 0xAAu);
                        }
                        cx.EmitLoadV128(XMM0, rn);
                        e.Pmullw(XMM0, XMM1);
                        if (opc == 0x8u) {
                            cx.EmitStoreV128(rd, XMM0);
                        } else {
                            cx.EmitLoadV128(XMM2, rd);
                            if (opc == 0x0u) e.Paddw(XMM2, XMM0);
                            else e.Psubw(XMM2, XMM0);
                            cx.EmitStoreV128(rd, XMM2);
                        }
                    } else {
                        const uint32_t rm = (M << 4) | rm_low;
                        const uint32_t eidx = (H << 1) | L;
                        cx.EmitLoadV128(XMM1, rm);
                        e.Pshufd(XMM1, XMM1, static_cast<uint8_t>(eidx * 0x55u));
                        cx.EmitLoadV128(XMM0, rn);
                        e.Pmulld(XMM0, XMM1);
                        if (opc == 0x8u) {
                            cx.EmitStoreV128(rd, XMM0);
                        } else {
                            cx.EmitLoadV128(XMM2, rd);
                            if (opc == 0x0u) e.Paddd(XMM2, XMM0);
                            else e.Psubd(XMM2, XMM0);
                            cx.EmitStoreV128(rd, XMM2);
                        }
                    }
                    if (!q) cx.EmitZeroVHi64(rd);
                    return InsnEmitStatus::Continue;
                }
                if (!is_fp && !is_scalar && (size == 1u || size == 2u) &&
                    (opc == 0xAu || opc == 0x2u || opc == 0x6u)) { // Widening SMULL/UMULL/SMLAL/UMLAL/SMLSL/UMLSL by element
                    if (size == 1u) { // 4H -> 4S (Q=1 selects high 64 bits of Rn)
                        const uint32_t rm = rm_low;
                        const uint32_t eidx = (H << 2) | (L << 1) | M;
                        cx.EmitLoadV128(XMM0, rn);
                        if (q) e.Pshufd(XMM0, XMM0, 0xEEu);
                        if (u) e.Pmovzxwd(XMM0, XMM0);
                        else e.Pmovsxwd(XMM0, XMM0);
                        cx.EmitLoadV128(XMM1, rm);
                        if (eidx < 4u) {
                            e.Pshuflw(XMM1, XMM1, static_cast<uint8_t>(eidx * 0x55u));
                        } else {
                            e.Pshufhw(XMM1, XMM1, static_cast<uint8_t>((eidx - 4u) * 0x55u));
                            e.Pshufd(XMM1, XMM1, 0xAAu);
                        }
                        if (u) e.Pmovzxwd(XMM1, XMM1);
                        else e.Pmovsxwd(XMM1, XMM1);
                        e.Pmulld(XMM0, XMM1);
                        if (opc == 0xAu) {
                            cx.EmitStoreV128(rd, XMM0);
                        } else {
                            cx.EmitLoadV128(XMM2, rd);
                            if (opc == 0x2u) e.Paddd(XMM2, XMM0);
                            else e.Psubd(XMM2, XMM0);
                            cx.EmitStoreV128(rd, XMM2);
                        }
                    } else { // 2S -> 2D (Q=1 selects high 64 bits of Rn)
                        const uint32_t rm = (M << 4) | rm_low;
                        const uint32_t eidx = (H << 1) | L;
                        cx.EmitLoadV128(XMM0, rn);
                        if (q) e.Pshufd(XMM0, XMM0, 0xEEu);
                        e.Pshufd(XMM0, XMM0, 0x50u); // [a0, a0, a1, a1]
                        cx.EmitLoadV128(XMM1, rm);
                        e.Pshufd(XMM1, XMM1, static_cast<uint8_t>(eidx * 0x55u));
                        if (u) e.Pmuludq(XMM0, XMM1);
                        else e.Pmuldq(XMM0, XMM1);
                        if (opc == 0xAu) {
                            cx.EmitStoreV128(rd, XMM0);
                        } else {
                            cx.EmitLoadV128(XMM2, rd);
                            if (opc == 0x2u) e.Paddq(XMM2, XMM0);
                            else e.Psubq(XMM2, XMM0);
                            cx.EmitStoreV128(rd, XMM2);
                        }
                    }
                    return InsnEmitStatus::Continue;
                }
                if (!is_fp && !is_scalar && !u && size == 1u && (opc == 0xCu || opc == 0xDu)) { // SQDMULH / SQRDMULH by element (4H/8H)
                    const uint32_t rm = rm_low;
                    const uint32_t eidx = (H << 2) | (L << 1) | M;
                    cx.EmitLoadV128(XMM1, rm);
                    if (eidx < 4u) {
                        e.Pshuflw(XMM1, XMM1, static_cast<uint8_t>(eidx * 0x55u));
                        e.Pshufd(XMM1, XMM1, 0x00u);
                    } else {
                        e.Pshufhw(XMM1, XMM1, static_cast<uint8_t>((eidx - 4u) * 0x55u));
                        e.Pshufd(XMM1, XMM1, 0xAAu);
                    }
                    cx.EmitLoadV128(XMM0, rn);
                    EmitQdMulH16(cx, opc == 0xDu, q, rd);
                    return InsnEmitStatus::Continue;
                }
                cx.EmitHelperCall(reinterpret_cast<uint64_t>(&MariachiiSimdByElem), [&]() {
                    EmitStateArg(e);
                    e.MovImm32(RSI, insn);
                }, CodegenCtx::HelperReturnPolicy::KeepRax);
                return InsnEmitStatus::Continue;
            }
        }

        // 28v. AdvSIMD 2-Reg Misc FP catch-all (FABS/FNEG/FSQRT/FRECPE/FRSQRTE/SCVTF/UCVTF/FCVT*/FRINT*/FCM* #0)
        if ((insn & 0x9F3E0C00u) == 0x0E200800u) {
            const uint32_t opc = (insn >> 12) & 0x1Fu;
            if ((opc >= 0x0Cu && opc <= 0x0Fu) || (opc >= 0x18u && opc <= 0x1Fu)) {
                const bool is_q = ((insn >> 30) & 1u) != 0;
                const bool is_u = ((insn >> 29) & 1u) != 0;
                const bool sz_hi = ((insn >> 23) & 1u) != 0;
                const bool is_d = ((insn >> 22) & 1u) != 0;
                const uint32_t rn = (insn >> 5) & 31u;
                const uint32_t rd = insn & 31u;
                if (!exact_fp && !is_d && !sz_hi && opc == 0x1Du) { // SCVTF (!u) / UCVTF (u) 4S / 2S
                    cx.EmitLoadV128(XMM0, rn);
                    if (!is_u) {
                        e.Cvtdq2ps(XMM0, XMM0);
                    } else {
                        // Exact IEEE-754 u32->f32: lo16 + 65536.0f * hi16 (both halves exact in f32, single rounding)
                        e.Movdqa(XMM1, XMM0);
                        e.Psrld(XMM1, 16);
                        e.Pslld(XMM0, 16);
                        e.Psrld(XMM0, 16);
                        e.Cvtdq2ps(XMM0, XMM0);
                        e.Cvtdq2ps(XMM1, XMM1);
                        e.MovImm32(RAX, 0x47800000u); // 65536.0f
                        e.MovGprToXmm(XMM2, RAX, false);
                        e.Shufps(XMM2, XMM2, 0x00);
                        e.Vfmadd231ps(XMM0, XMM1, XMM2);
                    }
                    cx.EmitStoreV128(rd, XMM0);
                    if (!is_q) { cx.EmitZeroVHi64(rd); }
                    return InsnEmitStatus::Continue;
                }
                if (sz_hi && (opc == 0x0Fu || (!exact_fp && opc == 0x1Fu && is_u)) && (!is_d || is_q)) { // FABS / FNEG / FSQRT 4S/2S/2D
                    cx.EmitLoadV128(XMM0, rn);
                    if (opc == 0x1Fu) {
                        if (is_d) e.Sqrtpd(XMM0, XMM0);
                        else e.Sqrtps(XMM0, XMM0);
                    } else if (!is_d) {
                        e.MovImm32(RAX, is_u ? 0x80000000u : 0x7FFFFFFFu);
                        e.MovGprToXmm(XMM1, RAX, false);
                        e.Shufps(XMM1, XMM1, 0x00);
                        if (is_u) e.Xorps(XMM0, XMM1);
                        else e.Andps(XMM0, XMM1);
                    } else {
                        const uint64_t m64 = is_u ? 0x8000000000000000ull : 0x7FFFFFFFFFFFFFFFull;
                        EmitLoadConst128(e, XMM1, XMM2, m64, m64);
                        if (is_u) e.Pxor(XMM0, XMM1);
                        else e.Pand(XMM0, XMM1);
                    }
                    cx.EmitStoreV128(rd, XMM0);
                    if (!is_q) { cx.EmitZeroVHi64(rd); }
                    return InsnEmitStatus::Continue;
                }
                if (!exact_fp && !is_d && sz_hi &&
                    (opc == 0x0Cu || opc == 0x0Du || (opc == 0x0Eu && !is_u))) {
                    cx.EmitLoadV128(XMM0, rn);
                    if (opc == 0x0Cu && !is_u) { // FCMGT #0 (0 < a)
                        e.Xorps(XMM1, XMM1); e.Cmpps(XMM1, XMM0, 1); cx.EmitStoreV128(rd, XMM1);
                    } else if (opc == 0x0Cu && is_u) { // FCMGE #0 (0 <= a)
                        e.Xorps(XMM1, XMM1); e.Cmpps(XMM1, XMM0, 2); cx.EmitStoreV128(rd, XMM1);
                    } else if (opc == 0x0Du && !is_u) { // FCMEQ #0 (a == 0)
                        e.Xorps(XMM1, XMM1); e.Cmpps(XMM0, XMM1, 0); cx.EmitStoreV128(rd, XMM0);
                    } else if (opc == 0x0Du && is_u) { // FCMLE #0 (a <= 0)
                        e.Xorps(XMM1, XMM1); e.Cmpps(XMM0, XMM1, 2); cx.EmitStoreV128(rd, XMM0);
                    } else { // FCMLT #0 (a < 0)
                        e.Xorps(XMM1, XMM1); e.Cmpps(XMM0, XMM1, 1); cx.EmitStoreV128(rd, XMM0);
                    }
                    if (!is_q) { cx.EmitZeroVHi64(rd); }
                    return InsnEmitStatus::Continue;
                }
                if (!exact_fp) {
                    const int rmode = ArmSimdFrintMode(opc, is_u, sz_hi);
                    if (rmode >= 0 && rmode != 4 && (!is_d || is_q)) {
                        static constexpr uint8_t kSseRmode[7] = {0x08, 0x0A, 0x09, 0x0B, 0x08, 0x0C, 0x04};
                        cx.EmitLoadV128(XMM0, rn);
                        if (is_d) e.Roundpd(XMM0, XMM0, kSseRmode[rmode]);
                        else e.Roundps(XMM0, XMM0, kSseRmode[rmode]);
                        cx.EmitStoreV128(rd, XMM0);
                        if (!is_q) { cx.EmitZeroVHi64(rd); }
                        return InsnEmitStatus::Continue;
                    }
                }
                cx.EmitHelperCall(reinterpret_cast<uint64_t>(&MariachiiSimd2RegMiscFp), [&]() {
                    EmitStateArg(e);
                    e.MovImm32(RSI, insn);
                }, CodegenCtx::HelperReturnPolicy::KeepRax);
                return InsnEmitStatus::Continue;
            }
            if (opc == 0x02u || opc == 0x04u || opc == 0x06u || opc == 0x07u ||
                opc == 0x08u || opc == 0x09u || opc == 0x0Au || opc == 0x0Bu) {
                const bool is_q = ((insn >> 30) & 1u) != 0;
                const bool is_u = ((insn >> 29) & 1u) != 0;
                const uint32_t sz = (insn >> 22) & 3u;
                const uint32_t rn = (insn >> 5) & 31u;
                const uint32_t rd = insn & 31u;
                if (sz <= 2u && (opc == 0x02u || opc == 0x06u) && HOT_PARAM(jit_vector_fast)) {
                    EmitPairwiseLong(cx, rd, rn, sz, is_u, opc == 0x06u, is_q);
                    return InsnEmitStatus::Continue;
                }
                if (sz <= 2u && (opc == 0x08u || opc == 0x09u || (opc == 0x0Au && !is_u) || opc == 0x0Bu)) {
                    cx.EmitLoadV128(XMM0, rn);
                    if (opc == 0x0Bu && !is_u) { // ABS
                        if (sz == 0) e.Pabsb(XMM0, XMM0);
                        else if (sz == 1) e.Pabsw(XMM0, XMM0);
                        else e.Pabsd(XMM0, XMM0);
                        cx.EmitStoreV128(rd, XMM0);
                    } else if (opc == 0x0Bu && is_u) { // NEG
                        e.Pxor(XMM1, XMM1);
                        if (sz == 0) e.Psubb(XMM1, XMM0);
                        else if (sz == 1) e.Psubw(XMM1, XMM0);
                        else e.Psubd(XMM1, XMM0);
                        cx.EmitStoreV128(rd, XMM1);
                    } else if (opc == 0x08u && !is_u) { // CMGT #0
                        e.Pxor(XMM1, XMM1);
                        if (sz == 0) e.Pcmpgtb(XMM0, XMM1);
                        else if (sz == 1) e.Pcmpgtw(XMM0, XMM1);
                        else e.Pcmpgtd(XMM0, XMM1);
                        cx.EmitStoreV128(rd, XMM0);
                    } else if (opc == 0x08u && is_u) { // CMGE #0 (a >= 0 == !(0 > a))
                        e.Pxor(XMM1, XMM1);
                        if (sz == 0) e.Pcmpgtb(XMM1, XMM0);
                        else if (sz == 1) e.Pcmpgtw(XMM1, XMM0);
                        else e.Pcmpgtd(XMM1, XMM0);
                        e.Pcmpeqd(XMM2, XMM2);
                        e.Pxor(XMM1, XMM2);
                        cx.EmitStoreV128(rd, XMM1);
                    } else if (opc == 0x09u && !is_u) { // CMEQ #0
                        e.Pxor(XMM1, XMM1);
                        if (sz == 0) e.Pcmpeqb(XMM0, XMM1);
                        else if (sz == 1) e.Pcmpeqw(XMM0, XMM1);
                        else e.Pcmpeqd(XMM0, XMM1);
                        cx.EmitStoreV128(rd, XMM0);
                    } else if (opc == 0x09u && is_u) { // CMLE #0 (a <= 0 == !(a > 0))
                        e.Pxor(XMM1, XMM1);
                        if (sz == 0) e.Pcmpgtb(XMM0, XMM1);
                        else if (sz == 1) e.Pcmpgtw(XMM0, XMM1);
                        else e.Pcmpgtd(XMM0, XMM1);
                        e.Pcmpeqd(XMM2, XMM2);
                        e.Pxor(XMM0, XMM2);
                        cx.EmitStoreV128(rd, XMM0);
                    } else { // CMLT #0 (0 > a)
                        e.Pxor(XMM1, XMM1);
                        if (sz == 0) e.Pcmpgtb(XMM1, XMM0);
                        else if (sz == 1) e.Pcmpgtw(XMM1, XMM0);
                        else e.Pcmpgtd(XMM1, XMM0);
                        cx.EmitStoreV128(rd, XMM1);
                    }
                    if (!is_q) { cx.EmitZeroVHi64(rd); }
                    return InsnEmitStatus::Continue;
                }
                cx.EmitHelperCall(reinterpret_cast<uint64_t>(&MariachiiSimd2RegMiscInt), [&]() {
                    EmitStateArg(e);
                    e.MovImm32(RSI, insn);
                }, CodegenCtx::HelperReturnPolicy::KeepRax);
                return InsnEmitStatus::Continue;
            }
        }

        // 28u. AdvSIMD 3-Same FP catch-all (vector + scalar: FADDP/FMAX/FMIN/FMLS/FCM*/FABD/2D)
        if ((insn & 0x9F200400u) == 0x0E200400u || (insn & 0xDF200400u) == 0x5E200400u) {
            const uint32_t opc = (insn >> 11) & 0x1Fu;
            if (opc >= 0x18u && opc <= 0x1Fu) {
                const bool is_scalar = ((insn >> 28) & 1u) != 0;
                const bool is_u = ((insn >> 29) & 1u) != 0;
                const bool sz_hi = ((insn >> 23) & 1u) != 0;
                const bool is_d = ((insn >> 22) & 1u) != 0;
                const uint32_t rm = (insn >> 16) & 31u;
                const uint32_t rn = (insn >> 5) & 31u;
                const uint32_t rd = insn & 31u;
                if (!exact_fp && !is_scalar && !is_d) {
                    const bool is_q = ((insn >> 30) & 1u) != 0;
                    if (opc == 0x1Au && is_u && !sz_hi) { // FADDP 4S / 2S
                        cx.EmitLoadV128(XMM0, rn);
                        cx.EmitLoadV128(XMM1, rm);
                        if (is_q) {
                            e.Haddps(XMM0, XMM1);
                        } else {
                            e.Punpcklqdq(XMM0, XMM1);
                            e.Haddps(XMM0, XMM0);
                        }
                        cx.EmitStoreV128(rd, XMM0);
                        if (!is_q) cx.EmitZeroVHi64(rd);
                        return InsnEmitStatus::Continue;
                    }
                    if ((opc == 0x1Eu || opc == 0x18u) && !is_u) { // FMAX / FMIN / FMAXNM / FMINNM 4S / 2S
                        cx.EmitLoadV128(XMM0, rn);
                        cx.EmitLoadV128(XMM1, rm);
                        EmitVectorFpMinMax4S(e, !sz_hi, opc == 0x18u);
                        cx.EmitStoreV128(rd, XMM0);
                        if (!is_q) cx.EmitZeroVHi64(rd);
                        return InsnEmitStatus::Continue;
                    }
                    if (opc == 0x1Eu && is_u) { // FMAXP / FMINP 4S / 2S
                        cx.EmitLoadV128(XMM0, rn);
                        cx.EmitLoadV128(XMM1, rm);
                        if (is_q) {
                            e.Movdqa(XMM2, XMM0);
                            e.Shufps(XMM2, XMM1, 0x88); // [a0, a2, b0, b2]
                            e.Shufps(XMM0, XMM1, 0xDD); // [a1, a3, b1, b3]
                            e.Movdqa(XMM1, XMM0);
                            e.Movdqa(XMM0, XMM2);
                        } else {
                            e.Punpcklqdq(XMM0, XMM1); // [a0, a1, b0, b1]
                            e.Movdqa(XMM1, XMM0);
                            e.Shufps(XMM0, XMM0, 0x88); // [a0, b0, ...]
                            e.Shufps(XMM1, XMM1, 0xDD); // [a1, b1, ...]
                        }
                        EmitVectorFpMinMax4S(e, !sz_hi, false);
                        cx.EmitStoreV128(rd, XMM0);
                        if (!is_q) cx.EmitZeroVHi64(rd);
                        return InsnEmitStatus::Continue;
                    }
                    if (opc == 0x1Au && is_u && sz_hi) { // FABD 4S / 2S
                        cx.EmitLoadV128(XMM0, rn);
                        cx.EmitLoadV128(XMM1, rm);
                        e.Subps(XMM0, XMM1);
                        e.MovImm32(RAX, 0x7FFFFFFFu);
                        e.MovGprToXmm(XMM2, RAX, false);
                        e.Shufps(XMM2, XMM2, 0x00);
                        e.Andps(XMM0, XMM2);
                        cx.EmitStoreV128(rd, XMM0);
                        if (!is_q) cx.EmitZeroVHi64(rd);
                        return InsnEmitStatus::Continue;
                    }
                    if (opc == 0x1Fu && !is_u) { // vector FRECPS (!sz_hi) / FRSQRTS (sz_hi) 4S / 2S
                        cx.EmitLoadV128(XMM0, rn);
                        cx.EmitLoadV128(XMM1, rm);
                        if (!is_q) {
                            e.MovqXmm(XMM0, XMM0);
                            e.MovqXmm(XMM1, XMM1);
                        }
                        if (!sz_hi) {
                            e.MovImm32(RAX, 0x40000000u); // 2.0f
                            e.MovGprToXmm(XMM2, RAX, false);
                            e.Shufps(XMM2, XMM2, 0x00);
                            e.Vfnmadd231ps(XMM2, XMM0, XMM1);
                        } else {
                            e.MovImm32(RAX, 0x40400000u); // 3.0f
                            e.MovGprToXmm(XMM2, RAX, false);
                            e.Shufps(XMM2, XMM2, 0x00);
                            e.Vfnmadd231ps(XMM2, XMM0, XMM1);
                            e.MovImm32(RAX, 0x3F000000u); // 0.5f
                            e.MovGprToXmm(XMM3, RAX, false);
                            e.Shufps(XMM3, XMM3, 0x00);
                            e.Mulps(XMM2, XMM3);
                        }
                        e.Movdqa(XMM3, XMM2);
                        e.Subps(XMM3, XMM2);
                        e.Cmpps(XMM3, XMM3, 3); // UNORD (NaN or +/-inf lanes -> 0xFFFFFFFF)
                        e.Movmskps(RAX, XMM3);
                        e.Test(RAX, RAX, false);
                        const size_t j_slow = e.JccRel32Placeholder(CC_NE);
                        if (!is_q) e.MovqXmm(XMM2, XMM2);
                        cx.EmitStoreV128(rd, XMM2);
                        const size_t j_done = e.JmpRel32Placeholder();
                        e.PatchRel32(j_slow, e.Size());
                        cx.EmitHelperCall(reinterpret_cast<uint64_t>(&MariachiiSimd3SameFp), [&]() {
                            EmitStateArg(e); e.MovImm32(RSI, insn);
                        }, CodegenCtx::HelperReturnPolicy::KeepRax);
                        e.PatchRel32(j_done, e.Size());
                        return InsnEmitStatus::Continue;
                    }
                    if (opc == 0x1Cu && (!is_u ? !sz_hi : true)) { // FCMEQ / FCMGE / FCMGT 4S / 2S
                        cx.EmitLoadV128(XMM0, rn);
                        cx.EmitLoadV128(XMM1, rm);
                        if (!is_u) { e.Cmpps(XMM0, XMM1, 0); cx.EmitStoreV128(rd, XMM0); }
                        else if (!sz_hi) { e.Cmpps(XMM1, XMM0, 2); cx.EmitStoreV128(rd, XMM1); }
                        else { e.Cmpps(XMM1, XMM0, 1); cx.EmitStoreV128(rd, XMM1); }
                        if (!is_q) cx.EmitZeroVHi64(rd);
                        return InsnEmitStatus::Continue;
                    }
                }
                if (!exact_fp && is_scalar && !is_d &&
                    ((opc == 0x1Fu && !is_u) || (opc == 0x1Au && is_u && sz_hi) ||
                     (opc == 0x1Cu && (!is_u ? !sz_hi : true)))) {
                    cx.EmitLoadVs(XMM0, rn);
                    cx.EmitLoadVs(XMM1, rm);
                    if (opc == 0x1Fu) { // scalar FRECPS (!sz_hi) / FRSQRTS (sz_hi)
                        if (!sz_hi) {
                            e.MovImm32(RAX, 0x40000000u);
                            e.MovGprToXmm(XMM2, RAX, false);
                            e.Vfnmadd231ss(XMM2, XMM0, XMM1);
                        } else {
                            e.MovImm32(RAX, 0x40400000u);
                            e.MovGprToXmm(XMM2, RAX, false);
                            e.Vfnmadd231ss(XMM2, XMM0, XMM1);
                            e.MovImm32(RAX, 0x3F000000u);
                            e.MovGprToXmm(XMM3, RAX, false);
                            e.Mulss(XMM2, XMM3);
                        }
                        e.Movdqa(XMM3, XMM2);
                        e.Subss(XMM3, XMM2);
                        e.Ucomiss(XMM3, XMM3); // PF=1 for both NaN and +/-inf
                        const size_t j_slow = e.JccRel32Placeholder(CC_P);
                        cx.EmitStoreV128(rd, XMM2);
                        const size_t j_done = e.JmpRel32Placeholder();
                        e.PatchRel32(j_slow, e.Size());
                        cx.EmitHelperCall(reinterpret_cast<uint64_t>(&MariachiiSimd3SameFp), [&]() {
                            EmitStateArg(e); e.MovImm32(RSI, insn);
                        }, CodegenCtx::HelperReturnPolicy::KeepRax);
                        e.PatchRel32(j_done, e.Size());
                    } else if (opc == 0x1Au) { // scalar FABD
                        e.Subss(XMM0, XMM1);
                        e.MovImm32(RAX, 0x7FFFFFFFu);
                        e.MovGprToXmm(XMM2, RAX, false);
                        e.Andps(XMM0, XMM2);
                        cx.EmitStoreV128(rd, XMM0);
                    } else { // scalar FCMEQ / FCMGE / FCMGT
                        if (!is_u) { e.Cmpps(XMM0, XMM1, 0); e.MovXmmToGpr(RAX, XMM0, false); }
                        else if (!sz_hi) { e.Cmpps(XMM1, XMM0, 2); e.MovXmmToGpr(RAX, XMM1, false); }
                        else { e.Cmpps(XMM1, XMM0, 1); e.MovXmmToGpr(RAX, XMM1, false); }
                        cx.EmitStoreGprToV64ZeroHi(rd, RAX);
                    }
                    return InsnEmitStatus::Continue;
                }
                cx.EmitHelperCall(reinterpret_cast<uint64_t>(&MariachiiSimd3SameFp), [&]() {
                    EmitStateArg(e);
                    e.MovImm32(RSI, insn);
                }, CodegenCtx::HelperReturnPolicy::KeepRax);
                return InsnEmitStatus::Continue;
            }
        }
    return InsnEmitStatus::NotHandled;
}

InsnEmitStatus A64Jit::TryEmitSimdFp16Insn(InsnEmitCtx& ictx) {
    MARIACHII_UNPACK_INSN_EMIT_CTX(ictx);
        // 28q3. AdvSIMD 3-Same FP16 (4H/8H vector + H scalar, FEAT_FP16)
        if (((insn & 0x9F600400u) == 0x0E400400u || (insn & 0xDF600400u) == 0x5E400400u) &&
            (((insn >> 11) & 0x1Fu) <= 0x07u)) {
            cx.EmitHelperCall(reinterpret_cast<uint64_t>(&MariachiiSimd3SameFp16), [&]() {
                EmitStateArg(e);
                e.MovImm32(RSI, insn);
            }, CodegenCtx::HelperReturnPolicy::KeepRax);
            return InsnEmitStatus::Continue;
        }

        // 28q4. AdvSIMD 2-Reg Misc FP16 (4H/8H vector + H scalar, FEAT_FP16 including FRECPX H)
        if ((insn & 0x9F7E0C00u) == 0x0E780800u || (insn & 0xDF7E0C00u) == 0x5E780800u) {
            cx.EmitHelperCall(reinterpret_cast<uint64_t>(&MariachiiSimd2RegMiscFp16), [&]() {
                EmitStateArg(e);
                e.MovImm32(RSI, insn);
            }, CodegenCtx::HelperReturnPolicy::KeepRax);
            return InsnEmitStatus::Continue;
        }
    return InsnEmitStatus::NotHandled;
}

} // namespace mariachii::cpu
