// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only


#include "cpu/a64_jit_internal.h"

namespace mariachii::cpu {
using namespace a64_jit_internal;

namespace a64_jit_internal {

extern "C" uint32_t MariachiiReadFpsr(CpuState* st, A64Jit* jit) {
    // Only mark FPSR-exact observation when MRS FPSR executes under a non-default FPCR
    // (FZ/DN/RMode != 0). Standard C/C++ runtime fegetenv() reads FPSR once at boot with
    // FPCR==0 before setting FPCR.FZ=1; treating that boot read as an exact-FPSR inspection
    // would permanently disable native SSE/AVX + BorrowScope for the entire session.
    const uint32_t fpcr_nondef =
        st->fpcr & (fp_exact::kFpcrFz | fp_exact::kFpcrDn | fp_exact::kFpcrRModeMask);
    if (jit != nullptr && fpcr_nondef != 0u) {
        if (!jit->FpsrObserved()) {
            jit->NoteFpsrObserved();
            platform::Log("a64_jit: MRS FPSR first observed | fpcr=0x%x pc=0x%llx lr=0x%llx",
                          st->fpcr, static_cast<unsigned long long>(st->pc),
                          static_cast<unsigned long long>(st->x[30]));
        }
        if ((st->fpcr & (fp_exact::kFpcrFz | fp_exact::kFpcrDn)) != 0u && jit->EnableFpcrExactMode()) {
            platform::Log("a64_jit: EnableFpcrExactMode triggered on MRS FPSR | fpcr=0x%x pc=0x%llx lr=0x%llx",
                          st->fpcr, static_cast<unsigned long long>(st->pc),
                          static_cast<unsigned long long>(st->x[30]));
        }
    }
    fp_exact::FoldLiveMxcsrToState(st);
    _mm_setcsr(st->guest_mxcsr);
    return st->fpsr;
}

extern "C" void MariachiiWriteFpsr(CpuState* st, uint64_t val) {
    st->fpsr = static_cast<uint32_t>(val) & fp_exact::kFpsrWriteMask;
    _mm_setcsr(st->guest_mxcsr);
}

extern "C" uint32_t MariachiiWriteFpcr(CpuState* st, uint64_t val, A64Jit* jit) {
    fp_exact::FoldLiveMxcsrToState(st);
    const uint32_t nv = static_cast<uint32_t>(val) & fp_exact::kFpcrWriteMask;
    st->fpcr = nv;
    st->guest_mxcsr = fp_exact::FpcrToMxcsr(nv);
    _mm_setcsr(st->guest_mxcsr);
    if (jit != nullptr && (nv & (fp_exact::kFpcrFz | fp_exact::kFpcrDn)) != 0u) {
        if (jit->EnableFpcrExactMode()) {
            platform::Log("a64_jit: EnableFpcrExactMode triggered | fpcr=0x%x pc=0x%llx lr=0x%llx fpsr_obs=%d",
                          nv, static_cast<unsigned long long>(st->pc),
                          static_cast<unsigned long long>(st->x[30]),
                          jit->FpsrObserved() ? 1 : 0);
            return 1u;
        }
    }
    return 0u;
}

// UCVTF from a 64-bit register: CVTSI2SS/SD is signed only. Returns the result's bit pattern.
extern "C" [[maybe_unused]] uint64_t MariachiiU64ToFp(uint64_t x, uint32_t is_d) {
    uint64_t out = 0;
    if (is_d != 0u) {
        const double d = static_cast<double>(x);
        std::memcpy(&out, &d, 8);
    } else {
        const float f = static_cast<float>(x);
        std::memcpy(&out, &f, 4);
    }
    return out;
}

// Scalar FRINTA: exact ARMv8-A ties-away with FPCR/FPSR support.
extern "C" [[maybe_unused]] void MariachiiScalarFrinta(CpuState* st, uint32_t insn) {
    fp_exact::ScopedHostFpGuard guard(st);
    const uint32_t rn = (insn >> 5) & 31u, rd = insn & 31u;
    uint64_t out = 0;
    if (((insn >> 22) & 1u) != 0) {
        uint64_t d = 0;
        std::memcpy(&d, &st->v[rn][0], 8);
        out = fp_exact::FpRoundInt<uint64_t>(d, 4, st->fpcr, st->fpsr);
    } else {
        uint32_t f = 0;
        std::memcpy(&f, &st->v[rn][0], 4);
        out = fp_exact::FpRoundInt<uint32_t>(f, 4, st->fpcr, st->fpsr);
    }
    st->v[rd][0] = out;
    st->v[rd][1] = 0;
}


extern "C" uint64_t MariachiiFpFixedToInt(CpuState* st, uint32_t insn) {
    fp_exact::ScopedHostFpGuard guard(st);
    const bool is64 = (insn >> 31) != 0;
    const uint32_t ftype = (insn >> 22) & 3u;
    const uint32_t opc = (insn >> 16) & 7u;
    const uint32_t scale = (insn >> 10) & 63u;
    const uint32_t rn = (insn >> 5) & 31u;
    const int fbits = 64 - static_cast<int>(scale);
    const int bits_out = is64 ? 64 : 32;
    const bool is_u = (opc == 1u);
    if (ftype == 1u) {
        uint64_t d = 0; std::memcpy(&d, &st->v[rn], 8);
        return fp_exact::FpToFixed<uint64_t>(d, 3, fbits, is_u, bits_out, st->fpcr, st->fpsr);
    }
    if (ftype == 3u) {
        uint16_t h = 0; std::memcpy(&h, &st->v[rn], 2);
        return fp_exact::FpToFixed<uint16_t>(h, 3, fbits, is_u, bits_out, st->fpcr, st->fpsr);
    }
    uint32_t s = 0; std::memcpy(&s, &st->v[rn], 4);
    return fp_exact::FpToFixed<uint32_t>(s, 3, fbits, is_u, bits_out, st->fpcr, st->fpsr);
}

void MariachiiFpFixedCvt(CpuState* st, uint32_t insn) {
    const bool is64 = (insn >> 31) != 0;
    const uint32_t ftype = (insn >> 22) & 3u;
    const uint32_t rmode = (insn >> 19) & 3u;
    const uint32_t opc = (insn >> 16) & 7u;
    const uint32_t scale = (insn >> 10) & 63u;
    const uint32_t rn = (insn >> 5) & 31u;
    const uint32_t rd = insn & 31u;
    const int fbits = 64 - static_cast<int>(scale);
    if (rmode == 3u && (opc == 0u || opc == 1u)) { // FCVTZS / FCVTZU
        const uint64_t res = MariachiiFpFixedToInt(st, insn);
        if (rd != 31u) st->x[rd] = res;
    } else if (rmode == 0u && (opc == 2u || opc == 3u)) { // SCVTF / UCVTF
        fp_exact::ScopedHostFpGuard guard(st);
        const uint64_t raw = (rn == 31u) ? 0ull : st->x[rn];
        const int bits_in = is64 ? 64 : 32;
        const bool is_u = (opc == 3u);
        uint64_t dst[2] = {0ull, 0ull};
        if (ftype == 1u) dst[0] = fp_exact::IntToFp<uint64_t>(raw, bits_in, fbits, is_u, st->fpcr, st->fpsr);
        else if (ftype == 3u) dst[0] = fp_exact::IntToFp<uint16_t>(raw, bits_in, fbits, is_u, st->fpcr, st->fpsr);
        else dst[0] = fp_exact::IntToFp<uint32_t>(raw, bits_in, fbits, is_u, st->fpcr, st->fpsr);
        std::memcpy(&st->v[rd], dst, 16);
    }
}


uint64_t MariachiiScalarFpToInt(CpuState* st, uint32_t insn) {
#ifdef MARIACHII_JIT_TEST_HOOKS
    test_fp_to_int_calls.fetch_add(1, std::memory_order_relaxed);
#endif
    fp_exact::ScopedHostFpGuard guard(st);
    const bool sf = ((insn >> 31) & 1u) != 0;
    const uint32_t ftype = (insn >> 22) & 3u;
    const uint32_t rmode_op = (insn >> 16) & 0x1Fu;
    const uint32_t rn = (insn >> 5) & 31u;
    int mode = 3;
    switch (rmode_op >> 1) {
    case 0x0u: mode = 0; break; // N
    case 0x2u: mode = 4; break; // A
    case 0x4u: mode = 1; break; // P
    case 0x8u: mode = 2; break; // M
    default:   mode = 3; break; // Z
    }
    const bool is_u = (rmode_op & 1u) != 0;
    const int bits_out = sf ? 64 : 32;
    if (ftype == 1u) {
        uint64_t d = 0; std::memcpy(&d, &st->v[rn], 8);
        return fp_exact::FpToFixed<uint64_t>(d, mode, 0, is_u, bits_out, st->fpcr, st->fpsr);
    }
    if (ftype == 3u) {
        uint16_t h = 0; std::memcpy(&h, &st->v[rn], 2);
        return fp_exact::FpToFixed<uint16_t>(h, mode, 0, is_u, bits_out, st->fpcr, st->fpsr);
    }
    uint32_t s = 0; std::memcpy(&s, &st->v[rn], 4);
    return fp_exact::FpToFixed<uint32_t>(s, mode, 0, is_u, bits_out, st->fpcr, st->fpsr);
}

static bool EvalA64CondHost(uint32_t nzcv, uint32_t cond) {
    const bool n = ((nzcv >> 31) & 1u) != 0;
    const bool z = ((nzcv >> 30) & 1u) != 0;
    const bool c = ((nzcv >> 29) & 1u) != 0;
    const bool v = ((nzcv >> 28) & 1u) != 0;
    bool res = false;
    switch (cond >> 1) {
    case 0: res = z; break;
    case 1: res = c; break;
    case 2: res = n; break;
    case 3: res = v; break;
    case 4: res = c && !z; break;
    case 5: res = (n == v); break;
    case 6: res = !z && (n == v); break;
    default: res = true; break;
    }
    return ((cond & 1u) != 0 && (cond >> 1) != 7u) ? !res : res;
}

// Exact ARMv8-A scalar S/D FP instruction dispatcher (used in exact_fp mode)
extern "C" void MariachiiExactScalarFp(CpuState* st, uint32_t insn) {
    fp_exact::ScopedHostFpGuard guard(st);
    const uint32_t fpcr = st->fpcr;
    uint32_t& fpsr = st->fpsr;
    const uint32_t ftype = (insn >> 22) & 3u;
    const bool is_d = (ftype == 1u);
    const uint32_t rn = (insn >> 5) & 31u;
    const uint32_t rd = insn & 31u;
    auto read_s = [&](uint32_t r) -> uint32_t { uint32_t v = 0; std::memcpy(&v, &st->v[r], 4); return v; };
    auto read_d = [&](uint32_t r) -> uint64_t { uint64_t v = 0; std::memcpy(&v, &st->v[r], 8); return v; };
    auto write_s = [&](uint32_t r, uint32_t v) { st->v[r][0] = v; st->v[r][1] = 0; };
    auto write_d = [&](uint32_t r, uint64_t v) { st->v[r][0] = v; st->v[r][1] = 0; };

    // 3-source FMA: FMADD/FMSUB/FNMADD/FNMSUB (0x1F000000..0x1F600000)
    if ((insn & 0xFF800000u) == 0x1F000000u) {
        const bool o1 = ((insn >> 21) & 1u) != 0;
        const bool o0 = ((insn >> 15) & 1u) != 0;
        const uint32_t rm = (insn >> 16) & 31u;
        const uint32_t ra = (insn >> 10) & 31u;
        if (is_d) {
            uint64_t a = read_d(ra), n = read_d(rn), m = read_d(rm);
            if (o1) a ^= 0x8000000000000000ull;
            if (o1 != o0) n ^= 0x8000000000000000ull;
            write_d(rd, fp_exact::FpMulAdd<uint64_t>(a, n, m, fpcr, fpsr));
        } else {
            uint32_t a = read_s(ra), n = read_s(rn), m = read_s(rm);
            if (o1) a ^= 0x80000000u;
            if (o1 != o0) n ^= 0x80000000u;
            write_s(rd, fp_exact::FpMulAdd<uint32_t>(a, n, m, fpcr, fpsr));
        }
        return;
    }

    // 2-source S/D: FMUL/FDIV/FADD/FSUB/FMAX/FMIN/FMAXNM/FMINNM/FNMUL
    if ((insn & 0xFF200C00u) == 0x1E200800u && ftype <= 1u) {
        const uint32_t op = (insn >> 12) & 0xFu;
        const uint32_t rm = (insn >> 16) & 31u;
        if (is_d) {
            const uint64_t a = read_d(rn), b = read_d(rm);
            uint64_t r = 0;
            switch (op) {
            case 0u: r = fp_exact::FpMul<uint64_t>(a, b, fpcr, fpsr); break;
            case 1u: r = fp_exact::FpDiv<uint64_t>(a, b, fpcr, fpsr); break;
            case 2u: r = fp_exact::FpAdd<uint64_t>(a, b, fpcr, fpsr); break;
            case 3u: r = fp_exact::FpSub<uint64_t>(a, b, fpcr, fpsr); break;
            case 4u: r = fp_exact::FpMaxMin<uint64_t>(a, b, true, false, fpcr, fpsr); break;
            case 5u: r = fp_exact::FpMaxMin<uint64_t>(a, b, false, false, fpcr, fpsr); break;
            case 6u: r = fp_exact::FpMaxMin<uint64_t>(a, b, true, true, fpcr, fpsr); break;
            case 7u: r = fp_exact::FpMaxMin<uint64_t>(a, b, false, true, fpcr, fpsr); break;
            case 8u: { // FNMUL
                uint64_t af = fp_exact::FlushInput(a, fpcr, fpsr);
                uint64_t bf = fp_exact::FlushInput(b, fpcr, fpsr);
                if (!fp_exact::ProcessNaNs2(af, bf, fpcr, fpsr, r)) {
                    r = fp_exact::FpMul<uint64_t>(af ^ 0x8000000000000000ull, bf, fpcr, fpsr);
                }
                break;
            }
            default: break;
            }
            write_d(rd, r);
        } else {
            const uint32_t a = read_s(rn), b = read_s(rm);
            uint32_t r = 0;
            switch (op) {
            case 0u: r = fp_exact::FpMul<uint32_t>(a, b, fpcr, fpsr); break;
            case 1u: r = fp_exact::FpDiv<uint32_t>(a, b, fpcr, fpsr); break;
            case 2u: r = fp_exact::FpAdd<uint32_t>(a, b, fpcr, fpsr); break;
            case 3u: r = fp_exact::FpSub<uint32_t>(a, b, fpcr, fpsr); break;
            case 4u: r = fp_exact::FpMaxMin<uint32_t>(a, b, true, false, fpcr, fpsr); break;
            case 5u: r = fp_exact::FpMaxMin<uint32_t>(a, b, false, false, fpcr, fpsr); break;
            case 6u: r = fp_exact::FpMaxMin<uint32_t>(a, b, true, true, fpcr, fpsr); break;
            case 7u: r = fp_exact::FpMaxMin<uint32_t>(a, b, false, true, fpcr, fpsr); break;
            case 8u: {
                uint32_t af = fp_exact::FlushInput(a, fpcr, fpsr);
                uint32_t bf = fp_exact::FlushInput(b, fpcr, fpsr);
                if (!fp_exact::ProcessNaNs2(af, bf, fpcr, fpsr, r)) {
                    r = fp_exact::FpMul<uint32_t>(af ^ 0x80000000u, bf, fpcr, fpsr);
                }
                break;
            }
            default: break;
            }
            write_s(rd, r);
        }
        return;
    }

    // 1-source S/D: FSQRT(3), FCVT(4/5), FRINT*(8..15)
    if ((insn & 0xFF207C00u) == 0x1E204000u && ftype <= 1u) {
        const uint32_t opc = (insn >> 15) & 0x3Fu;
        if (opc == 3u) {
            if (is_d) write_d(rd, fp_exact::FpSqrt<uint64_t>(read_d(rn), fpcr, fpsr));
            else write_s(rd, fp_exact::FpSqrt<uint32_t>(read_s(rn), fpcr, fpsr));
        } else if (opc == 5u && !is_d) { // FCVT Dd, Sn
            write_d(rd, fp_exact::FpCvtSToD(read_s(rn), fpcr, fpsr));
        } else if (opc == 4u && is_d) { // FCVT Sd, Dn
            write_s(rd, fp_exact::FpCvtDToS(read_d(rn), fpcr, fpsr));
        } else if (opc >= 8u && opc <= 15u) {
            int mode = 0;
            switch (opc) {
            case 8u: mode = 0; break;  // N
            case 9u: mode = 1; break;  // P
            case 10u: mode = 2; break; // M
            case 11u: mode = 3; break; // Z
            case 12u: mode = 4; break; // A
            case 14u: mode = 6; break; // X (FPCR + IXC)
            case 15u: mode = 5; break; // I (FPCR)
            default: break;
            }
            if (is_d) write_d(rd, fp_exact::FpRoundInt<uint64_t>(read_d(rn), mode, fpcr, fpsr));
            else write_s(rd, fp_exact::FpRoundInt<uint32_t>(read_s(rn), mode, fpcr, fpsr));
        }
        return;
    }

    // FCMP / FCMPE / FCCMP / FCCMPE S/D
    if (((insn & 0xFF20FC07u) == 0x1E202000u || (insn & 0xFF200C00u) == 0x1E200400u) && ftype <= 1u) {
        const bool is_ccmp = (insn & 0xFF200C00u) == 0x1E200400u;
        const bool is_e = ((insn >> 4) & 1u) != 0;
        if (is_ccmp) {
            const uint32_t cond = (insn >> 12) & 15u;
            if (!EvalA64CondHost(GuestFlags(st->jit_flags), cond)) {
                st->jit_flags = PackJitFlags((insn & 15u) << 28);
                return;
            }
        }
        const bool cmp_zero = !is_ccmp && (((insn >> 3) & 1u) != 0);
        const uint32_t rm = (insn >> 16) & 31u;
        uint32_t nzcv = 0;
        if (is_d) nzcv = fp_exact::FpCompareNzcv<uint64_t>(read_d(rn), cmp_zero ? 0ull : read_d(rm), is_e, fpcr, fpsr);
        else nzcv = fp_exact::FpCompareNzcv<uint32_t>(read_s(rn), cmp_zero ? 0u : read_s(rm), is_e, fpcr, fpsr);
        st->jit_flags = PackJitFlags(nzcv);
        return;
    }

    // SCVTF / UCVTF Sd/Dd, Wn/Xn
    if ((insn & 0x7F20FC00u) == 0x1E200000u && ftype <= 1u) {
        const bool sf = ((insn >> 31) & 1u) != 0;
        const uint32_t rmode_op = (insn >> 16) & 0x1Fu;
        const uint64_t raw = (rn == 31u) ? 0ull : st->x[rn];
        const bool is_u = (rmode_op == 0x03u);
        const int bits_in = sf ? 64 : 32;
        if (is_d) write_d(rd, fp_exact::IntToFp<uint64_t>(raw, bits_in, 0, is_u, fpcr, fpsr));
        else write_s(rd, fp_exact::IntToFp<uint32_t>(raw, bits_in, 0, is_u, fpcr, fpsr));
        return;
    }
}

// Scalar FP16 helper: FCVT (H<->S/D), 1-source H (FMOV/FABS/FNEG/FSQRT/FRINT*),
// 2-source H (FMUL/FDIV/FADD/FSUB/FMAX/FMIN/FMAXNM/FMINNM/FNMUL),
// 3-source H (FMADD/FMSUB/FNMADD/FNMSUB), FCMP/FCMPE/FCCMP/FCCMPE H, SCVTF/UCVTF H.
extern "C" void MariachiiScalarFp16(CpuState* st, uint32_t insn) {
    fp_exact::ScopedHostFpGuard guard(st);
    const uint32_t fpcr = st->fpcr;
    uint32_t& fpsr = st->fpsr;
    const uint32_t ftype = (insn >> 22) & 3u;
    const uint32_t rn = (insn >> 5) & 31u;
    const uint32_t rd = insn & 31u;
    auto read_h = [&](uint32_t r) -> uint16_t { uint16_t h = 0; std::memcpy(&h, &st->v[r], 2); return h; };
    auto write_h = [&](uint32_t r, uint16_t h) { st->v[r][0] = static_cast<uint64_t>(h); st->v[r][1] = 0; };

    // 3-source FP16: FMADD / FMSUB / FNMADD / FNMSUB (0x1FC00000)
    if ((insn & 0xFFC00000u) == 0x1FC00000u) {
        const bool o1 = ((insn >> 21) & 1u) != 0;
        const bool o0 = ((insn >> 15) & 1u) != 0;
        const uint32_t rm = (insn >> 16) & 31u;
        const uint32_t ra = (insn >> 10) & 31u;
        uint16_t a = read_h(ra), n = read_h(rn), m = read_h(rm);
        if (o1) a ^= 0x8000u;
        if (o1 != o0) n ^= 0x8000u;
        write_h(rd, fp_exact::FpMulAdd<uint16_t>(a, n, m, fpcr, fpsr));
        return;
    }

    // 1-source FP: FCVT (H<->S/D) and H unary ops (0x1E204000)
    if ((insn & 0xFF207C00u) == 0x1E204000u) {
        const uint32_t opc = (insn >> 15) & 0x3Fu;
        if (opc == 7u && ftype == 0u) { // FCVT Hd, Sn
            uint32_t s = 0; std::memcpy(&s, &st->v[rn], 4);
            write_h(rd, fp_exact::FpCvtSToH(s, fpcr, fpsr));
            return;
        }
        if (opc == 7u && ftype == 1u) { // FCVT Hd, Dn
            uint64_t d = 0; std::memcpy(&d, &st->v[rn], 8);
            write_h(rd, fp_exact::FpCvtDToH(d, fpcr, fpsr));
            return;
        }
        if (opc == 4u && ftype == 3u) { // FCVT Sd, Hn
            st->v[rd][0] = fp_exact::FpCvtHToS(read_h(rn), fpcr, fpsr);
            st->v[rd][1] = 0;
            return;
        }
        if (opc == 5u && ftype == 3u) { // FCVT Dd, Hn
            st->v[rd][0] = fp_exact::FpCvtHToD(read_h(rn), fpcr, fpsr);
            st->v[rd][1] = 0;
            return;
        }
        if (ftype == 3u) {
            const uint16_t h = read_h(rn);
            if (opc == 0u) { write_h(rd, h); return; }
            if (opc == 1u) { write_h(rd, static_cast<uint16_t>(h & 0x7FFFu)); return; }
            if (opc == 2u) { write_h(rd, static_cast<uint16_t>(h ^ 0x8000u)); return; }
            if (opc == 3u) { write_h(rd, fp_exact::FpSqrt<uint16_t>(h, fpcr, fpsr)); return; }
            int mode = 0;
            switch (opc) {
            case 8u: mode = 0; break;
            case 9u: mode = 1; break;
            case 10u: mode = 2; break;
            case 11u: mode = 3; break;
            case 12u: mode = 4; break;
            case 14u: mode = 6; break; // FRINTX
            case 15u: mode = 5; break; // FRINTI
            default: write_h(rd, h); return;
            }
            write_h(rd, fp_exact::FpRoundInt<uint16_t>(h, mode, fpcr, fpsr));
            return;
        }
    }

    // 2-source FP16: FMUL/FDIV/FADD/FSUB/FMAX/FMIN/FMAXNM/FMINNM/FNMUL (0x1EE00800)
    if ((insn & 0xFF200C00u) == 0x1E200800u && ftype == 3u) {
        const uint32_t op = (insn >> 12) & 0xFu;
        const uint32_t rm = (insn >> 16) & 31u;
        const uint16_t a = read_h(rn), b = read_h(rm);
        uint16_t r = 0;
        switch (op) {
        case 0u: r = fp_exact::FpMul<uint16_t>(a, b, fpcr, fpsr); break;
        case 1u: r = fp_exact::FpDiv<uint16_t>(a, b, fpcr, fpsr); break;
        case 2u: r = fp_exact::FpAdd<uint16_t>(a, b, fpcr, fpsr); break;
        case 3u: r = fp_exact::FpSub<uint16_t>(a, b, fpcr, fpsr); break;
        case 4u: r = fp_exact::FpMaxMin<uint16_t>(a, b, true, false, fpcr, fpsr); break;
        case 5u: r = fp_exact::FpMaxMin<uint16_t>(a, b, false, false, fpcr, fpsr); break;
        case 6u: r = fp_exact::FpMaxMin<uint16_t>(a, b, true, true, fpcr, fpsr); break;
        case 7u: r = fp_exact::FpMaxMin<uint16_t>(a, b, false, true, fpcr, fpsr); break;
        case 8u: {
            uint16_t af = fp_exact::FlushInput(a, fpcr, fpsr);
            uint16_t bf = fp_exact::FlushInput(b, fpcr, fpsr);
            if (!fp_exact::ProcessNaNs2(af, bf, fpcr, fpsr, r)) {
                r = fp_exact::FpMul<uint16_t>(static_cast<uint16_t>(af ^ 0x8000u), bf, fpcr, fpsr);
            }
            break;
        }
        default: break;
        }
        write_h(rd, r);
        return;
    }

    // FCMP/FCMPE H (0x1EE02000) / FCCMP/FCCMPE H (0x1EE00400)
    if (((insn & 0xFF20FC07u) == 0x1E202000u || (insn & 0xFF200C00u) == 0x1E200400u) && ftype == 3u) {
        const bool is_ccmp = (insn & 0xFF200C00u) == 0x1E200400u;
        const bool is_e = ((insn >> 4) & 1u) != 0;
        if (is_ccmp) {
            const uint32_t cond = (insn >> 12) & 15u;
            if (!EvalA64CondHost(GuestFlags(st->jit_flags), cond)) {
                st->jit_flags = PackJitFlags((insn & 15u) << 28);
                return;
            }
        }
        const bool cmp_zero = !is_ccmp && (((insn >> 3) & 1u) != 0);
        const uint32_t rm = (insn >> 16) & 31u;
        const uint16_t a = read_h(rn);
        const uint16_t b = cmp_zero ? 0u : read_h(rm);
        st->jit_flags = PackJitFlags(fp_exact::FpCompareNzcv<uint16_t>(a, b, is_e, fpcr, fpsr));
        return;
    }

    // SCVTF / UCVTF Hd, Wn/Xn (0x1EE20000 / 0x1EE30000 / 0x9EE20000 / 0x9EE30000)
    if ((insn & 0x7F20FC00u) == 0x1E200000u && ftype == 3u) {
        const bool sf = ((insn >> 31) & 1u) != 0;
        const uint32_t rmode_op = (insn >> 16) & 0x1Fu;
        const uint64_t raw = (rn == 31u) ? 0ull : st->x[rn];
        const bool is_u = (rmode_op == 0x03u);
        write_h(rd, fp_exact::IntToFp<uint16_t>(raw, sf ? 64 : 32, 0, is_u, fpcr, fpsr));
        return;
    }
}


} // namespace a64_jit_internal

InsnEmitStatus A64Jit::TryEmitFpScalarInsn(InsnEmitCtx& ictx) {
    MARIACHII_UNPACK_INSN_EMIT_CTX(ictx);
        // 28a. Scalar FP S/D/H: FMUL/FDIV/FADD/FSUB/FMAX/FMIN/FMAXNM/FMINNM/FNMUL (0x1E200800 / 0x1E600800 / 0x1EE00800)
        if ((insn & 0xFF200C00u) == 0x1E200800u) {
            const uint32_t ftype = (insn >> 22) & 3u;
            const uint32_t op = (insn >> 12) & 0xFu;
            if (ftype == 3u && op <= 8u) {
                cx.EmitHelperCall(reinterpret_cast<uint64_t>(&MariachiiScalarFp16), [&]() {
                    EmitStateArg(e); e.MovImm32(RSI, insn);
                }, CodegenCtx::HelperReturnPolicy::KeepRax);
                return InsnEmitStatus::Continue;
            }
            const bool is_d = (ftype == 1u);
            const uint32_t rm = (insn >> 16) & 31u;
            const uint32_t rn = (insn >> 5) & 31u;
            const uint32_t rd = insn & 31u;
            if (ftype <= 1u && op <= 8) { // 0=FMUL,1=FDIV,2=FADD,3=FSUB,4=FMAX,5=FMIN,6=FMAXNM,7=FMINNM,8=FNMUL
                if (exact_fp) {
                    cx.EmitHelperCall(reinterpret_cast<uint64_t>(&MariachiiExactScalarFp), [&]() {
                        EmitStateArg(e); e.MovImm32(RSI, insn);
                    }, CodegenCtx::HelperReturnPolicy::KeepRax);
                    return InsnEmitStatus::Continue;
                }
                if (op <= 3) {
                    if (is_d) {
                        const Xmm xn = cx.ReadVdRef(rn, XMM0);
                        const Xmm xm = cx.ReadVdRef(rm, XMM1);
                        if (op == 0) e.Vmulsd(XMM0, xn, xm);
                        else if (op == 1) e.Vdivsd(XMM0, xn, xm);
                        else if (op == 2) e.Vaddsd(XMM0, xn, xm);
                        else e.Vsubsd(XMM0, xn, xm);
                        if (cx.IsPinnedV(rd)) {
                            e.MovqXmm(cx.PinnedV(rd), XMM0);
                        } else {
                            e.MovqXmm(XMM0, XMM0);
                            e.MovdquStore(R14, kOffVMem(rd), XMM0);
                        }
                    } else {
                        const Xmm xn = cx.ReadVsRef(rn, XMM0);
                        const Xmm xm = cx.ReadVsRef(rm, XMM1);
                        if (op == 0) e.Vmulss(XMM0, xn, xm);
                        else if (op == 1) e.Vdivss(XMM0, xn, xm);
                        else if (op == 2) e.Vaddss(XMM0, xn, xm);
                        else e.Vsubss(XMM0, xn, xm);
                        const Xmm xd = (cx.IsPinnedV(rd)) ? cx.PinnedV(rd) : XMM0;
                        e.Vinsertps(xd, XMM0, XMM0, 0x0E);
                        if (!cx.IsPinnedV(rd)) e.MovdquStore(R14, kOffVMem(rd), XMM0);
                    }
                    return InsnEmitStatus::Continue;
                }
                if (is_d) {
                    if (op == 8) {
                        const Xmm xn = cx.ReadVdRef(rn, XMM0);
                        const Xmm xm = cx.ReadVdRef(rm, XMM1);
                        e.Vmulsd(XMM0, xn, xm);
                    } else {
                        cx.EmitLoadVd(XMM0, rn);
                        cx.EmitLoadVd(XMM1, rm);
                        EmitScalarFpMinMax(e, true, op == 4 || op == 6, op >= 6);
                    }
                } else {
                    if (op == 8) {
                        const Xmm xn = cx.ReadVsRef(rn, XMM0);
                        const Xmm xm = cx.ReadVsRef(rm, XMM1);
                        e.Vmulss(XMM0, xn, xm);
                    } else {
                        cx.EmitLoadVs(XMM0, rn);
                        cx.EmitLoadVs(XMM1, rm);
                        EmitScalarFpMinMax(e, false, op == 4 || op == 6, op >= 6);
                    }
                }
                if (op == 8) {
                    e.MovXmmToGpr(RAX, XMM0, is_d);
                    e.MovImm64(RCX, is_d ? 0x8000000000000000ull : 0x80000000ull);
                    e.Xor(RAX, RCX, is_d);
                    cx.EmitStoreGprToV64ZeroHi(rd, RAX);
                } else {
                    cx.EmitStoreV128(rd, XMM0);
                }
                return InsnEmitStatus::Continue;
            }
        }

        // 28a2. Scalar FP 3-source: FMADD / FMSUB / FNMADD / FNMSUB (S/D: 0x1F000000..0x1F600000, H: 0x1FC00000)
        if ((insn & 0xFFC00000u) == 0x1FC00000u) {
            cx.EmitHelperCall(reinterpret_cast<uint64_t>(&MariachiiScalarFp16), [&]() {
                EmitStateArg(e); e.MovImm32(RSI, insn);
            }, CodegenCtx::HelperReturnPolicy::KeepRax);
            return InsnEmitStatus::Continue;
        }
        if ((insn & 0xFF800000u) == 0x1F000000u) {
            if (exact_fp) {
                cx.EmitHelperCall(reinterpret_cast<uint64_t>(&MariachiiExactScalarFp), [&]() {
                    EmitStateArg(e); e.MovImm32(RSI, insn);
                }, CodegenCtx::HelperReturnPolicy::KeepRax);
                return InsnEmitStatus::Continue;
            }
            const bool is_d = ((insn >> 22) & 1u) != 0;
            const bool o1 = ((insn >> 21) & 1u) != 0;
            const bool o0 = ((insn >> 15) & 1u) != 0;
            const uint32_t rm = (insn >> 16) & 31u;
            const uint32_t ra = (insn >> 10) & 31u;
            const uint32_t rn = (insn >> 5) & 31u;
            const uint32_t rd = insn & 31u;
            const bool direct_d = (cx.IsPinnedV(rd) && rd != rn && rd != rm);
            const Xmm xa = direct_d ? cx.PinnedV(rd) : XMM2;
            if (is_d) {
                const Xmm xn = cx.ReadVdRef(rn, XMM0);
                const Xmm xm = cx.ReadVdRef(rm, XMM1);
                cx.EmitLoadVd(xa, ra);
                if (!o1 && !o0) e.Vfmadd231sd(xa, xn, xm);
                else if (!o1 && o0) e.Vfnmadd231sd(xa, xn, xm);
                else if (o1 && !o0) e.Vfnmsub231sd(xa, xn, xm);
                else e.Vfmsub231sd(xa, xn, xm);
            } else {
                const Xmm xn = cx.ReadVsRef(rn, XMM0);
                const Xmm xm = cx.ReadVsRef(rm, XMM1);
                cx.EmitLoadVs(xa, ra);
                if (!o1 && !o0) e.Vfmadd231ss(xa, xn, xm);
                else if (!o1 && o0) e.Vfnmadd231ss(xa, xn, xm);
                else if (o1 && !o0) e.Vfnmsub231ss(xa, xn, xm);
                else e.Vfmsub231ss(xa, xn, xm);
            }
            if (!direct_d) cx.EmitStoreV128(rd, XMM2);
            return InsnEmitStatus::Continue;
        }

        // 28b. Scalar FP: SCVTF/UCVTF (GPR -> S/D/H), FCVT* (S/D/H -> GPR), FMOV (GPR <-> S/D/H/D[1])
        if ((insn & 0x7F20FC00u) == 0x1E200000u) {
            const bool sf = ((insn >> 31) & 1u) != 0;
            const uint32_t ftype = (insn >> 22) & 3u;
            const bool is_d = (ftype == 1u);
            const uint32_t rmode_op = (insn >> 16) & 0x1Fu;
            const uint32_t rn = (insn >> 5) & 31u;
            const uint32_t rd = insn & 31u;
            if (ftype == 2u && sf && (rmode_op == 0x0Eu || rmode_op == 0x0Fu)) {
                // FMOV Xd, Vn.D[1] (0x0E) / FMOV Vd.D[1], Xn (0x0F)
                if (rmode_op == 0x0Eu) {
                    if (rd != 31u) {
                        const Xmm xs = cx.ReadVRef128(rn, XMM0);
                        e.Pextrq(RAX, xs, 1);
                        cx.StoreGuestReg(rd, RAX, true);
                    }
                } else {
                    cx.LoadGuestReg(RAX, rn, true);
                    const Xmm xd = (cx.IsPinnedV(rd)) ? cx.PinnedV(rd) : (e.MovdquLoad(XMM0, R14, kOffVMem(rd)), XMM0);
                    e.Pinsrq(xd, RAX, 1);
                    if (!cx.IsPinnedV(rd)) e.MovdquStore(R14, kOffVMem(rd), XMM0);
                }
                return InsnEmitStatus::Continue;
            }
            if (ftype == 3u) {
                if (rmode_op == 0x07u) { // FMOV Hd, Wn/Xn
                    cx.LoadGuestReg(RAX, rn, sf);
                    e.Movzx16To32(RAX, RAX);
                    cx.EmitStoreGprToV64ZeroHi(rd, RAX);
                    return InsnEmitStatus::Continue;
                }
                if (rmode_op == 0x06u) { // FMOV Wd/Xd, Hn
                    if (rd != 31u) {
                        cx.EmitLoadV32ToGpr(RAX, rn);
                        e.Movzx16To32(RAX, RAX);
                        cx.StoreGuestReg(rd, RAX, sf);
                    }
                    return InsnEmitStatus::Continue;
                }
                if (rmode_op == 0x02u || rmode_op == 0x03u) { // SCVTF / UCVTF Hd, Wn/Xn
                    if (rn != 31u) {
                        cx.LoadGuestReg(RAX, rn, true);
                        e.Store64(R14, kOffX(rn), RAX);
                    }
                    cx.EmitHelperCall(reinterpret_cast<uint64_t>(&MariachiiScalarFp16), [&]() {
                        EmitStateArg(e); e.MovImm32(RSI, insn);
                    }, CodegenCtx::HelperReturnPolicy::KeepRax);
                    return InsnEmitStatus::Continue;
                }
                if (rmode_op == 0x00u || rmode_op == 0x01u || rmode_op == 0x04u || rmode_op == 0x05u ||
                    rmode_op == 0x08u || rmode_op == 0x09u || rmode_op == 0x10u || rmode_op == 0x11u ||
                    rmode_op == 0x18u || rmode_op == 0x19u) {
                    cx.EmitHelperCall(reinterpret_cast<uint64_t>(&MariachiiScalarFpToInt), [&]() {
                        EmitStateArg(e); e.MovImm32(RSI, insn);
                    }, CodegenCtx::HelperReturnPolicy::KeepRax);
                    cx.StoreGuestReg(rd, RAX, sf);
                    return InsnEmitStatus::Continue;
                }
            }
            if (ftype <= 1u && (rmode_op == 0x02 || rmode_op == 0x03)) { // SCVTF (2) / UCVTF (3)
                if (exact_fp) {
                    if (rn != 31u) {
                        cx.LoadGuestReg(RAX, rn, true);
                        e.Store64(R14, kOffX(rn), RAX);
                    }
                    cx.EmitHelperCall(reinterpret_cast<uint64_t>(&MariachiiExactScalarFp), [&]() {
                        EmitStateArg(e); e.MovImm32(RSI, insn);
                    }, CodegenCtx::HelperReturnPolicy::KeepRax);
                    return InsnEmitStatus::Continue;
                }
                cx.LoadGuestReg(RAX, rn, sf);
                if (rmode_op == 0x03 && sf) { // Exact IEEE-754 UCVTF S/D, Xn (bit-exact sticky rounding for >= 2^63)
                    e.Xorps(XMM0, XMM0);
                    e.Test(RAX, RAX, true);
                    const size_t j_big = e.JccRel32Placeholder(CC_S);
                    if (is_d) e.Cvtsi2sd(XMM0, RAX, true);
                    else e.Cvtsi2ss(XMM0, RAX, true);
                    const size_t j_done = e.JmpRel32Placeholder();
                    e.PatchRel32(j_big, e.Size());
                    e.Mov(RCX, RAX, true);
                    e.ShrImm(RAX, 1, true);
                    e.AndImm32(RCX, 1, false);
                    e.Or(RAX, RCX, true);
                    if (is_d) { e.Cvtsi2sd(XMM0, RAX, true); e.Addsd(XMM0, XMM0); }
                    else { e.Cvtsi2ss(XMM0, RAX, true); e.Addss(XMM0, XMM0); }
                    e.PatchRel32(j_done, e.Size());
                    cx.EmitStoreV128(rd, XMM0);
                    return InsnEmitStatus::Continue;
                }
                e.Xorps(XMM0, XMM0);
                if (rmode_op == 0x03 && !sf) {
                    // 32-bit unsigned -> zero-extended in RAX, convert as 64-bit signed!
                    if (is_d) e.Cvtsi2sd(XMM0, RAX, true);
                    else e.Cvtsi2ss(XMM0, RAX, true);
                } else {
                    if (is_d) e.Cvtsi2sd(XMM0, RAX, sf);
                    else e.Cvtsi2ss(XMM0, RAX, sf);
                }
                cx.EmitStoreV128(rd, XMM0);
                return InsnEmitStatus::Continue;
            }
            if (!exact_fp && ftype <= 1u && (rmode_op == 0x00 || rmode_op == 0x04 || rmode_op == 0x08 || rmode_op == 0x10 || rmode_op == 0x18 ||
                (!sf && (rmode_op == 0x01 || rmode_op == 0x05 || rmode_op == 0x09 || rmode_op == 0x11 || rmode_op == 0x19)))) {
                // Fast native FCVT{N,A,P,M,Z}{S,U} (S/D -> W/X signed, or S/D -> W unsigned) with exact overflow/NaN fallback
                if (is_d) cx.EmitLoadVd(XMM0, rn);
                else cx.EmitLoadVs(XMM0, rn);
                const uint32_t rmode = rmode_op >> 1;
                if (rmode == 0x0u) { // N (ties to even)
                    if (is_d) e.Roundsd(XMM0, XMM0, 0x8); else e.Roundss(XMM0, XMM0, 0x8);
                } else if (rmode == 0x4u) { // P (+inf / ceil)
                    if (is_d) e.Roundsd(XMM0, XMM0, 0xA); else e.Roundss(XMM0, XMM0, 0xA);
                } else if (rmode == 0x8u) { // M (-inf / floor)
                    if (is_d) e.Roundsd(XMM0, XMM0, 0x9); else e.Roundss(XMM0, XMM0, 0x9);
                } else if (rmode == 0x2u) { // A (ties away from zero: trunc(x + copysign(nextafter(0.5, 0), x)))
                    if (is_d) {
                        e.MovImm64(RAX, 0x8000000000000000ull);
                        e.MovGprToXmm(XMM1, RAX, true);
                        e.Pand(XMM1, XMM0);
                        e.MovImm64(RAX, 0x3FDFFFFFFFFFFFFFull);
                        e.MovGprToXmm(XMM2, RAX, true);
                        e.Por(XMM1, XMM2);
                        e.Addsd(XMM0, XMM1);
                        e.Roundsd(XMM0, XMM0, 0xB);
                    } else {
                        e.MovImm32(RAX, 0x80000000u);
                        e.MovGprToXmm(XMM1, RAX, false);
                        e.Pand(XMM1, XMM0);
                        e.MovImm32(RAX, 0x3EFFFFFFu);
                        e.MovGprToXmm(XMM2, RAX, false);
                        e.Por(XMM1, XMM2);
                        e.Addss(XMM0, XMM1);
                        e.Roundss(XMM0, XMM0, 0xB);
                    }
                }
                if ((rmode_op & 1u) == 0u) { // Signed W/X
                    if (is_d) e.Cvttsd2si(RAX, XMM0, sf);
                    else e.Cvttss2si(RAX, XMM0, sf);
                    if (sf) {
                        e.MovImm64(RCX, 0x8000000000000000ull);
                        e.Cmp(RAX, RCX, true);
                    } else {
                        e.CmpImm32(RAX, static_cast<int32_t>(0x80000000u), false);
                    }
                    const size_t j_ok = e.JccRel32Placeholder(CC_NE);
                    cx.EmitHelperCall(reinterpret_cast<uint64_t>(&MariachiiScalarFpToInt), [&]() {
                        EmitStateArg(e); e.MovImm32(RSI, insn);
                    }, CodegenCtx::HelperReturnPolicy::KeepRax);
                    e.PatchRel32(j_ok, e.Size());
                    cx.StoreGuestReg(rd, RAX, sf);
                    return InsnEmitStatus::Continue;
                } else { // Unsigned W
                    if (is_d) e.Cvttsd2si(RAX, XMM0, true);
                    else e.Cvttss2si(RAX, XMM0, true);
                    e.Mov(RCX, RAX, true);
                    e.ShrImm(RCX, 32, true);
                    e.Test(RCX, RCX, true);
                    const size_t j_ok = e.JccRel32Placeholder(CC_E);
                    cx.EmitHelperCall(reinterpret_cast<uint64_t>(&MariachiiScalarFpToInt), [&]() {
                        EmitStateArg(e); e.MovImm32(RSI, insn);
                    }, CodegenCtx::HelperReturnPolicy::KeepRax);
                    e.PatchRel32(j_ok, e.Size());
                    cx.StoreGuestReg(rd, RAX, false);
                    return InsnEmitStatus::Continue;
                }
            }
            if (ftype <= 1u && (rmode_op == 0x00 || rmode_op == 0x01 || rmode_op == 0x04 || rmode_op == 0x05 ||
                rmode_op == 0x08 || rmode_op == 0x09 || rmode_op == 0x10 || rmode_op == 0x11 ||
                rmode_op == 0x18 || rmode_op == 0x19)) {
                cx.EmitHelperCall(reinterpret_cast<uint64_t>(&MariachiiScalarFpToInt), [&]() {
                    EmitStateArg(e);
                    e.MovImm32(RSI, insn);
                }, CodegenCtx::HelperReturnPolicy::KeepRax);
                cx.StoreGuestReg(rd, RAX, sf);
                return InsnEmitStatus::Continue;
            }
            if (ftype <= 1u && rmode_op == 0x07) { // FMOV S/D, W/X
                const Reg rsrc = cx.ReadGuestRegRef(rn, RAX, is_d);
                if (cx.IsPinnedV(rd)) {
                    e.MovGprToXmm(cx.PinnedV(rd), rsrc, is_d); // MOVD/MOVQ zeroes upper 96/64 bits!
                } else {
                    if (!is_d && rsrc != RAX) {
                        e.Mov(RAX, rsrc, false);
                        e.Store64(R14, kOffVMem(rd), RAX);
                    } else {
                        e.Store64(R14, kOffVMem(rd), rsrc);
                    }
                    e.StoreImm32(R14, kOffVMem(rd) + 8, 0);
                    e.StoreImm32(R14, kOffVMem(rd) + 12, 0);
                }
                return InsnEmitStatus::Continue;
            }
            if (ftype <= 1u && rmode_op == 0x06) { // FMOV W/X, S/D
                if (rd == 31u) return InsnEmitStatus::Continue;
                Reg pinned_d{};
                if (cx.IsPinnedV(rn) && cx.GetPinnedReg(rd, false, &pinned_d)) {
                    e.MovXmmToGpr(pinned_d, cx.PinnedV(rn), is_d);
                } else {
                    if (is_d) cx.EmitLoadV64ToGpr(RAX, rn);
                    else cx.EmitLoadV32ToGpr(RAX, rn);
                    cx.StoreGuestReg(rd, RAX, is_d);
                }
                return InsnEmitStatus::Continue;
            }
        }

        // 28c. Scalar FP: FCMP S/D/H (reg & zero) -> sets ARMv8 NZCV
        if ((insn & 0xFF20FC07u) == 0x1E202000u) {
            const uint32_t ftype = (insn >> 22) & 3u;
            if (ftype == 3u) {
                cx.EmitHelperCall(reinterpret_cast<uint64_t>(&MariachiiScalarFp16), [&]() {
                    EmitStateArg(e); e.MovImm32(RSI, insn);
                }, CodegenCtx::HelperReturnPolicy::KeepRax);
                return InsnEmitStatus::Continue;
            }
            if (ftype <= 1u) {
            if (exact_fp) {
                cx.EmitHelperCall(reinterpret_cast<uint64_t>(&MariachiiExactScalarFp), [&]() {
                    EmitStateArg(e); e.MovImm32(RSI, insn);
                }, CodegenCtx::HelperReturnPolicy::KeepRax);
                return InsnEmitStatus::Continue;
            }
            const bool is_d = (ftype == 1u);
            const bool is_e = ((insn >> 4) & 1u) != 0;
            const bool cmp_zero = ((insn >> 3) & 1u) != 0;
            const uint32_t rm = (insn >> 16) & 31u;
            const uint32_t rn = (insn >> 5) & 31u;
            if (is_d) {
                const Xmm lhs = cx.ReadVdRef(rn, XMM0);
                if (cmp_zero) { e.Xorps(XMM1, XMM1); if (is_e) e.Comisd(lhs, XMM1); else e.Ucomisd(lhs, XMM1); }
                else { const Xmm rhs = cx.ReadVdRef(rm, XMM1); if (is_e) e.Comisd(lhs, rhs); else e.Ucomisd(lhs, rhs); }
            } else {
                const Xmm lhs = cx.ReadVsRef(rn, XMM0);
                if (cmp_zero) { e.Xorps(XMM1, XMM1); if (is_e) e.Comiss(lhs, XMM1); else e.Ucomiss(lhs, XMM1); }
                else { const Xmm rhs = cx.ReadVsRef(rm, XMM1); if (is_e) e.Comiss(lhs, rhs); else e.Ucomiss(lhs, rhs); }
            }
            // Map x86 UCOMIS flags (ZF, CF, PF) -> ARMv8 NZCV:
            //   Equal (ZF=1, PF=0):       Z=1, C=1 (0x60000000)
            //   Less  (CF=1, ZF=0, PF=0): N=1      (0x80000000)
            //   Greater (CF=0, ZF=0):     C=1      (0x20000000)
            //   Unordered (PF=1):         C=1, V=1 (0x30000000)
            e.MovImm32(RAX, PackJitFlags(0x20000000u)); // default: Greater (C=1)
            e.MovImm32(R8, PackJitFlags(0x80000000u));  // Less (N=1)
            e.Cmovcc(CC_B, RAX, R8, false);
            e.MovImm32(RCX, PackJitFlags(0x60000000u));  // Equal (Z=1, C=1)
            e.Cmovcc(CC_E, RAX, RCX, false);
            e.MovImm32(R10, PackJitFlags(0x30000000u)); // Unordered (C=1, V=1)
            e.Cmovcc(CC_P, RAX, R10, false);
            e.Store32(R14, kOffJitFlags, RAX);
            return InsnEmitStatus::Continue;
            }
        }

        // 28c2. Scalar FP: FCCMP / FCCMPE S/D/H (0x1E200400 / 0x1E600400 / 0x1EE00400)
        if ((insn & 0xFF200C00u) == 0x1E200400u) {
            const uint32_t ftype = (insn >> 22) & 3u;
            if (ftype == 3u) {
                cx.EmitHelperCall(reinterpret_cast<uint64_t>(&MariachiiScalarFp16), [&]() {
                    EmitStateArg(e); e.MovImm32(RSI, insn);
                }, CodegenCtx::HelperReturnPolicy::KeepRax);
                return InsnEmitStatus::Continue;
            }
            if (ftype <= 1u) {
            if (exact_fp) {
                cx.EmitHelperCall(reinterpret_cast<uint64_t>(&MariachiiExactScalarFp), [&]() {
                    EmitStateArg(e); e.MovImm32(RSI, insn);
                }, CodegenCtx::HelperReturnPolicy::KeepRax);
                return InsnEmitStatus::Continue;
            }
            const bool is_d = (ftype == 1u);
            const bool is_e = ((insn >> 4) & 1u) != 0;
            const uint32_t rm = (insn >> 16) & 31u;
            const uint32_t cond = (insn >> 12) & 15u;
            const uint32_t rn = (insn >> 5) & 31u;
            const uint32_t nzcv_imm = insn & 15u;
            const auto cc = EmitCondition(e, cond);
            const size_t use_imm = e.JccRel32Placeholder(static_cast<Cc>(cc ^ 1u));
            if (is_d) {
                cx.EmitLoadVd(XMM0, rn);
                cx.EmitLoadVd(XMM1, rm);
                if (is_e) e.Comisd(XMM0, XMM1); else e.Ucomisd(XMM0, XMM1);
            } else {
                cx.EmitLoadVs(XMM0, rn);
                cx.EmitLoadVs(XMM1, rm);
                if (is_e) e.Comiss(XMM0, XMM1); else e.Ucomiss(XMM0, XMM1);
            }
            e.MovImm32(RAX, PackJitFlags(0x20000000u));
            e.MovImm32(R8, PackJitFlags(0x80000000u));
            e.Cmovcc(CC_B, RAX, R8, false);
            e.MovImm32(RCX, PackJitFlags(0x60000000u));
            e.Cmovcc(CC_E, RAX, RCX, false);
            e.MovImm32(R10, PackJitFlags(0x30000000u));
            e.Cmovcc(CC_P, RAX, R10, false);
            e.Store32(R14, kOffJitFlags, RAX);
            const size_t done = e.JmpRel32Placeholder();
            e.PatchRel32(use_imm, e.Size());
            e.StoreImm32(R14, kOffJitFlags, PackJitFlags(nzcv_imm << 28));
            e.PatchRel32(done, e.Size());
            return InsnEmitStatus::Continue;
            }
        }

        // 28d. Scalar FP Immediate: FMOV Sd/Dd/Hd, #imm (0x1E201000 / 0x1E601000 / 0x1EE01000)
        if ((insn & 0xFF201FE0u) == 0x1E201000u && ((insn >> 22) & 3u) != 2u) {
            const uint32_t ftype = (insn >> 22) & 3u;
            const uint32_t imm8 = (insn >> 13) & 0xFFu;
            const uint32_t rd = insn & 31u;
            const uint64_t val = (ftype == 1u) ? VfpExpandImm64(imm8)
                                               : (ftype == 3u ? static_cast<uint64_t>(VfpExpandImm16(imm8))
                                                              : static_cast<uint64_t>(VfpExpandImm32(imm8)));
            e.MovImm64(RAX, val);
            cx.EmitStoreGprToV64ZeroHi(rd, RAX);
            return InsnEmitStatus::Continue;
        }

        // 28e. Scalar FP 1-source: FMOV (reg), FABS, FNEG, FSQRT, FCVT (S<->D<->H), FRINT* (0x1E204000) & FCSEL (0x1E200C00)
        if ((insn & 0xFF207C00u) == 0x1E204000u) {
            const uint32_t ftype = (insn >> 22) & 3u;
            const uint32_t opc = (insn >> 15) & 0x3Fu;
            const uint32_t rn = (insn >> 5) & 31u;
            const uint32_t rd = insn & 31u;
            if ((ftype <= 1u && opc == 7u) ||
                (ftype == 3u && (opc <= 5u || (opc >= 8u && opc <= 15u)))) {
                // FCVT H<->S/D and all scalar FP16 1-source ops (FMOV/FABS/FNEG/FSQRT/FRINT*)
                cx.EmitHelperCall(reinterpret_cast<uint64_t>(&MariachiiScalarFp16), [&]() {
                    EmitStateArg(e); e.MovImm32(RSI, insn);
                }, CodegenCtx::HelperReturnPolicy::KeepRax);
                return InsnEmitStatus::Continue;
            }
            const bool is_d = (ftype == 1u);
            if (ftype <= 1u && (opc == 3 || (opc == 5 && !is_d) || (opc == 4 && is_d) || (opc >= 8 && opc <= 15))) {
                if (exact_fp) {
                    cx.EmitHelperCall(reinterpret_cast<uint64_t>(&MariachiiExactScalarFp), [&]() {
                        EmitStateArg(e); e.MovImm32(RSI, insn);
                    }, CodegenCtx::HelperReturnPolicy::KeepRax);
                    return InsnEmitStatus::Continue;
                }
                if (opc == 3) { // FSQRT
                    if (is_d) { cx.EmitLoadVd(XMM0, rn); e.Sqrtsd(XMM0, XMM0); }
                    else { cx.EmitLoadVs(XMM0, rn); e.Sqrtss(XMM0, XMM0); }
                } else if (opc == 5 && !is_d) { // FCVT Dd, Sn
                    e.Xorps(XMM0, XMM0);
                    cx.EmitLoadVs(XMM1, rn);
                    e.Cvtss2sd(XMM0, XMM1);
                } else if (opc == 4 && is_d) { // FCVT Sd, Dn
                    e.Xorps(XMM0, XMM0);
                    cx.EmitLoadVd(XMM1, rn);
                    e.Cvtsd2ss(XMM0, XMM1);
                } else if (opc == 12) { // FRINTA (ties away): trunc(x + copysign(nextafter(0.5, 0), x))
                    if (is_d) {
                        cx.EmitLoadVd(XMM0, rn);
                        e.MovImm64(RAX, 0x8000000000000000ull);
                        e.MovGprToXmm(XMM1, RAX, true);
                        e.Pand(XMM1, XMM0);
                        e.MovImm64(RAX, 0x3FDFFFFFFFFFFFFFull);
                        e.MovGprToXmm(XMM2, RAX, true);
                        e.Por(XMM1, XMM2);
                        e.Addsd(XMM0, XMM1);
                        e.Roundsd(XMM0, XMM0, 0x0B);
                    } else {
                        cx.EmitLoadVs(XMM0, rn);
                        e.MovImm32(RAX, 0x80000000u);
                        e.MovGprToXmm(XMM1, RAX, false);
                        e.Andps(XMM1, XMM0);
                        e.MovImm32(RAX, 0x3EFFFFFFu);
                        e.MovGprToXmm(XMM2, RAX, false);
                        e.Por(XMM1, XMM2);
                        e.Addss(XMM0, XMM1);
                        e.Roundss(XMM0, XMM0, 0x0B);
                    }
                } else { // FRINTN(8)/P(9)/M(10)/Z(11)/X(14)/I(15)
                    uint8_t mode = 0x08;
                    if (opc == 9) mode = 0x0A;
                    else if (opc == 10) mode = 0x09;
                    else if (opc == 11) mode = 0x0B;
                    else if (opc == 14) mode = 0x04; // FRINTX: current MXCSR rounding + raise PE
                    else if (opc == 15) mode = 0x0C; // FRINTI: current MXCSR rounding, suppress PE
                    if (is_d) { cx.EmitLoadVd(XMM0, rn); e.Roundsd(XMM0, XMM0, mode); }
                    else { cx.EmitLoadVs(XMM0, rn); e.Roundss(XMM0, XMM0, mode); }
                }
                cx.EmitStoreV128(rd, XMM0);
                return InsnEmitStatus::Continue;
            }
            if (ftype <= 1u && opc <= 2) {
                if (opc == 0) {
                    const Xmm xd = (cx.IsPinnedV(rd)) ? cx.PinnedV(rd) : XMM0;
                    if (is_d) cx.EmitLoadVd(xd, rn);
                    else cx.EmitLoadVs(xd, rn);
                    if (!cx.IsPinnedV(rd)) e.MovdquStore(R14, kOffVMem(rd), XMM0);
                    return InsnEmitStatus::Continue;
                }
                const Xmm xn = is_d ? cx.ReadVdRef(rn, XMM1) : cx.ReadVsRef(rn, XMM1);
                e.Pcmpeqd(XMM2, XMM2);
                if (opc == 1) {
                    if (is_d) e.Psrlq(XMM2, 1);
                    else e.Psrld(XMM2, 1);
                    e.Vpand(XMM0, xn, XMM2);
                } else {
                    if (is_d) e.Psllq(XMM2, 63);
                    else e.Pslld(XMM2, 31);
                    e.Vpxor(XMM0, xn, XMM2);
                }
                const Xmm xd = (cx.IsPinnedV(rd)) ? cx.PinnedV(rd) : XMM0;
                if (is_d) e.MovqXmm(xd, XMM0);
                else e.Vinsertps(xd, XMM0, XMM0, 0x0E);
                if (!cx.IsPinnedV(rd)) e.MovdquStore(R14, kOffVMem(rd), XMM0);
                return InsnEmitStatus::Continue;
            }
        }
        if ((insn & 0xFF200C00u) == 0x1E200C00u && ((insn >> 22) & 3u) != 2u) { // FCSEL Sd/Dd/Hd, Sn/Dn/Hn, Sm/Dm/Hm, cond
            const uint32_t ftype = (insn >> 22) & 3u;
            const bool is_d = (ftype == 1u);
            const uint32_t rm = (insn >> 16) & 31u;
            const uint32_t cond = (insn >> 12) & 15u;
            const uint32_t rn = (insn >> 5) & 31u;
            const uint32_t rd = insn & 31u;
            if (is_d) { cx.EmitLoadV64ToGpr(R8, rn); cx.EmitLoadV64ToGpr(R10, rm); }
            else {
                cx.EmitLoadV32ToGpr(R8, rn);
                cx.EmitLoadV32ToGpr(R10, rm);
                if (ftype == 3u) { e.Movzx16To32(R8, R8); e.Movzx16To32(R10, R10); }
            }
            e.Cmovcc(EmitCondition(e, cond), R10, R8, is_d);
            cx.EmitStoreGprToV64ZeroHi(rd, R10);
            return InsnEmitStatus::Continue;
        }

        // 28p. FP <-> Fixed-Point Convert: SCVTF / UCVTF / FCVTZS / FCVTZU (fixed-point)
        if ((insn & 0x5F200000u) == 0x1E000000u) {
            const uint32_t ftype = (insn >> 22) & 3u;
            const uint32_t rmode = (insn >> 19) & 3u;
            const uint32_t opc = (insn >> 16) & 7u;
            const uint32_t scale = (insn >> 10) & 63u;
            const bool is64 = (insn >> 31) != 0;
            if ((ftype == 0u || ftype == 1u || ftype == 3u) && (is64 || scale >= 32u) &&
                ((rmode == 3u && (opc == 0u || opc == 1u)) || (rmode == 0u && (opc == 2u || opc == 3u)))) {
                const bool is_d = (ftype == 1u);
                const uint32_t rn = (insn >> 5) & 31u;
                const uint32_t rd = insn & 31u;
                const int fbits = 64 - static_cast<int>(scale);
                const double mult = std::ldexp(1.0, fbits);
                if (!exact_fp && ftype <= 1u && rmode == 0u && (opc == 2u || (opc == 3u && !is64))) { // SCVTF (32/64) or UCVTF (32)
                    cx.LoadGuestReg(RAX, rn, is64);
                    e.Xorps(XMM0, XMM0);
                    e.Cvtsi2sd(XMM0, RAX, is64 || opc == 3u);
                    const double inv = std::ldexp(1.0, -fbits);
                    uint64_t inv_bits = 0;
                    std::memcpy(&inv_bits, &inv, 8);
                    e.MovImm64(RAX, inv_bits);
                    e.MovGprToXmm(XMM1, RAX, true);
                    e.Mulsd(XMM0, XMM1);
                    if (!is_d) {
                        e.Xorps(XMM1, XMM1);
                        e.Cvtsd2ss(XMM1, XMM0);
                        cx.EmitStoreV128(rd, XMM1);
                    } else {
                        cx.EmitStoreV128(rd, XMM0);
                    }
                    return InsnEmitStatus::Continue;
                }
                if (!exact_fp && ftype <= 1u && rmode == 3u && (opc == 0u || (opc == 1u && !is64))) { // FCVTZS (32/64) or FCVTZU (32)
                    if (is_d) {
                        cx.EmitLoadVd(XMM0, rn);
                    } else {
                        e.Xorps(XMM0, XMM0);
                        cx.EmitLoadVs(XMM1, rn);
                        e.Cvtss2sd(XMM0, XMM1);
                    }
                    uint64_t mult_bits = 0;
                    std::memcpy(&mult_bits, &mult, 8);
                    e.MovImm64(RAX, mult_bits);
                    e.MovGprToXmm(XMM1, RAX, true);
                    e.Mulsd(XMM0, XMM1);
                    if (opc == 0u) {
                        e.Cvttsd2si(RAX, XMM0, is64);
                        if (is64) {
                            e.MovImm64(RCX, 0x8000000000000000ull);
                            e.Cmp(RAX, RCX, true);
                        } else {
                            e.CmpImm32(RAX, static_cast<int32_t>(0x80000000u), false);
                        }
                        const size_t j_ok = e.JccRel32Placeholder(CC_NE);
                        cx.EmitFlushPinnedV();
                        e.Push(RDI); e.Push(RSI); e.Push(R11);
                        EmitStateArg(e); e.MovImm32(RSI, insn);
                        e.MovImm64(RAX, reinterpret_cast<uint64_t>(&MariachiiFpFixedToInt));
                        e.CallReg(RAX);
                        e.Pop(R11); e.Pop(RSI); e.Pop(RDI);
                        cx.EmitReloadPinnedV();
                        e.PatchRel32(j_ok, e.Size());
                        cx.StoreGuestReg(rd, RAX, is64);
                    } else {
                        e.Cvttsd2si(RAX, XMM0, true);
                        e.Mov(RCX, RAX, true);
                        e.ShrImm(RCX, 32, true);
                        e.Test(RCX, RCX, true);
                        const size_t j_ok = e.JccRel32Placeholder(CC_E);
                        cx.EmitHelperCall(reinterpret_cast<uint64_t>(&MariachiiFpFixedToInt), [&]() {
                            EmitStateArg(e); e.MovImm32(RSI, insn);
                        }, CodegenCtx::HelperReturnPolicy::KeepRax);
                        e.PatchRel32(j_ok, e.Size());
                        cx.StoreGuestReg(rd, RAX, false);
                    }
                    return InsnEmitStatus::Continue;
                }
                // Sync pinned GPRs if read/written by helper (64-bit unsigned fixed-point)
                if (rmode == 0u && rn != 31u) {
                    cx.LoadGuestReg(RAX, rn, true);
                    e.Store64(R14, kOffX(rn), RAX);
                }
                cx.EmitHelperCall(reinterpret_cast<uint64_t>(&MariachiiFpFixedCvt), [&]() {
                    EmitStateArg(e);
                    e.MovImm32(RSI, insn);
                }, CodegenCtx::HelperReturnPolicy::KeepRax);
                if (rmode == 3u && rd != 31u) {
                    e.Load64(RAX, R14, kOffX(rd));
                    cx.StoreGuestReg(rd, RAX, is64);
                }
                return InsnEmitStatus::Continue;
            }
        }
    return InsnEmitStatus::NotHandled;
}

InsnEmitStatus A64Jit::TryEmitFpSimdInsn(InsnEmitCtx& ictx) {
    MARIACHII_UNPACK_INSN_EMIT_CTX(ictx);
        // 28-T2. Tier-2 256-bit AVX2/FMA3 paired AdvSIMD execution + legacy SSE barrier
        if (is_tier2 && !exact_fp && HOT_PARAM(jit_vector_fast) != 0u) {
            if (TryEmitPairedVectorOp(cx, guest_code, idx, count, is_branch_target, exact_fp)) {
                ++idx;
                return InsnEmitStatus::Continue;
            }
        }
        if (cx.HasLiveYmm() && (((insn >> 25) & 7u) == 7u || ((insn >> 25) & 7u) == 6u ||
                                ((insn >> 24) & 0xFu) == 0xFu || ((insn >> 24) & 0xFu) == 0xEu)) {
            cx.FlushAllYmmAndZeroUpper();
        }

    if (const auto st = TryEmitFpScalarInsn(ictx); st != InsnEmitStatus::NotHandled) return st;
    if (const auto st = TryEmitSimdFpFastInsn(ictx); st != InsnEmitStatus::NotHandled) return st;
    if (const auto st = TryEmitSimdIntEarlyInsn(ictx); st != InsnEmitStatus::NotHandled) return st;
    if (const auto st = TryEmitSimdLdStFastInsn(ictx); st != InsnEmitStatus::NotHandled) return st;
    if (const auto st = TryEmitSimdFp2RegInsn(ictx); st != InsnEmitStatus::NotHandled) return st;
    if (const auto st = TryEmitSimdIntMidInsn(ictx); st != InsnEmitStatus::NotHandled) return st;
    if (const auto st = TryEmitSimdFpScalarInsn(ictx); st != InsnEmitStatus::NotHandled) return st;
    if (const auto st = TryEmitSimdShiftPermInsn(ictx); st != InsnEmitStatus::NotHandled) return st;
    if (const auto st = TryEmitSimdFpGeneralInsn(ictx); st != InsnEmitStatus::NotHandled) return st;
    if (const auto st = TryEmitSimdIntLateInsn(ictx); st != InsnEmitStatus::NotHandled) return st;
    if (const auto st = TryEmitSimdFp16Insn(ictx); st != InsnEmitStatus::NotHandled) return st;
    if (const auto st = TryEmitSimdIntRdmInsn(ictx); st != InsnEmitStatus::NotHandled) return st;
    if (const auto st = TryEmitSimdLdStMultiCryptoInsn(ictx); st != InsnEmitStatus::NotHandled) return st;
    return InsnEmitStatus::NotHandled;
}

} // namespace mariachii::cpu
