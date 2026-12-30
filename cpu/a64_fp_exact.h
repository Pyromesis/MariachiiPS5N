// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include "cpu/cpu_state.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <x86intrin.h>

namespace mariachii::cpu::fp_exact {

// ARMv8-A EL0 FPCR / FPSR bit definitions (Cortex-A78C)
inline constexpr uint32_t kFpcrFz16      = 1u << 19; // Flush-to-zero for FP16 arithmetic
inline constexpr uint32_t kFpcrRModeMask = 3u << 22; // 0=RN, 1=RP (+Inf), 2=RM (-Inf), 3=RZ
inline constexpr uint32_t kFpcrFz        = 1u << 24; // Flush-to-zero for FP32/FP64
inline constexpr uint32_t kFpcrDn        = 1u << 25; // Default NaN
inline constexpr uint32_t kFpcrAhp       = 1u << 26; // Alternative half-precision
inline constexpr uint32_t kFpcrWriteMask = 0x07C80000u;

inline constexpr uint32_t kFpsrIoc       = 1u << 0;  // Invalid Operation
inline constexpr uint32_t kFpsrDzc       = 1u << 1;  // Divide by Zero
inline constexpr uint32_t kFpsrOfc       = 1u << 2;  // Overflow
inline constexpr uint32_t kFpsrUfc       = 1u << 3;  // Underflow
inline constexpr uint32_t kFpsrIxc       = 1u << 4;  // Inexact
inline constexpr uint32_t kFpsrIdc       = 1u << 7;  // Input Denormal (flushed)
inline constexpr uint32_t kFpsrQc        = 1u << 27; // Cumulative saturation
inline constexpr uint32_t kFpsrWriteMask = 0x0800009Fu;

inline constexpr uint32_t kMxcsrMaskAll  = 0x1F80u;  // All 6 SSE exceptions masked, RN, FTZ=0, DAZ=0
inline constexpr uint32_t kMxcsrRcRn     = 0x0000u;
inline constexpr uint32_t kMxcsrRcRm     = 0x2000u;
inline constexpr uint32_t kMxcsrRcRp     = 0x4000u;
inline constexpr uint32_t kMxcsrRcRz     = 0x6000u;
inline constexpr uint32_t kMxcsrFtzDaz   = 0x8040u;

inline uint32_t FpcrRMode(uint32_t fpcr) { return (fpcr >> 22) & 3u; }

inline uint32_t FpcrToMxcsrNoFz(uint32_t fpcr) {
    static constexpr uint32_t kRcMap[4] = {kMxcsrRcRn, kMxcsrRcRp, kMxcsrRcRm, kMxcsrRcRz};
    return kMxcsrMaskAll | kRcMap[FpcrRMode(fpcr)];
}

inline uint32_t FpcrToMxcsr(uint32_t fpcr) {
    uint32_t m = FpcrToMxcsrNoFz(fpcr);
    if ((fpcr & kFpcrFz) != 0u) m |= kMxcsrFtzDaz;
    return m;
}

inline uint32_t FoldMxcsrFlagsToFpsr(uint32_t mxcsr) {
    uint32_t f = 0u;
    if ((mxcsr & 0x01u) != 0u) f |= kFpsrIoc;
    if ((mxcsr & 0x04u) != 0u) f |= kFpsrDzc;
    if ((mxcsr & 0x08u) != 0u) f |= kFpsrOfc;
    if ((mxcsr & 0x10u) != 0u) f |= kFpsrUfc;
    if ((mxcsr & 0x20u) != 0u) f |= kFpsrIxc;
    return f;
}

inline void FoldLiveMxcsrToState(CpuState* st) {
    const uint32_t m = _mm_getcsr();
    st->fpsr |= FoldMxcsrFlagsToFpsr(m);
}

// RAII guard for every C++ FP helper invoked from JIT code:
// folds pending hardware MXCSR sticky bits into CpuState::fpsr, resets MXCSR to clean RN/no-FTZ
// for host C++ safety, and restores guest_mxcsr (sticky=0) on return to JIT.
struct ScopedHostFpGuard {
    CpuState* st;
    explicit ScopedHostFpGuard(CpuState* s) : st(s) {
        FoldLiveMxcsrToState(st);
        _mm_setcsr(kMxcsrMaskAll);
        asm volatile("" ::: "memory");
    }
    ~ScopedHostFpGuard() {
        asm volatile("" ::: "memory");
        _mm_setcsr(st->guest_mxcsr);
    }
    ScopedHostFpGuard(const ScopedHostFpGuard&) = delete;
    ScopedHostFpGuard& operator=(const ScopedHostFpGuard&) = delete;
};

// Format traits for IEEE-754 F16, F32, F64
template <typename U> struct Traits;

template <> struct Traits<uint16_t> {
    using Bits = uint16_t;
    static constexpr int kBits = 16;
    static constexpr int kExpBits = 5;
    static constexpr int kFracBits = 10;
    static constexpr int kBias = 15;
    static constexpr uint16_t kSignMask   = 0x8000u;
    static constexpr uint16_t kExpMask    = 0x7C00u;
    static constexpr uint16_t kFracMask   = 0x03FFu;
    static constexpr uint16_t kQuietBit   = 0x0200u;
    static constexpr uint16_t kDefaultNaN = 0x7E00u;
    static constexpr uint16_t kMinNormal  = 0x0400u;
    static constexpr uint16_t kMaxFinite  = 0x7BFFu;
    static constexpr uint16_t kInf        = 0x7C00u;
    static constexpr uint16_t kTwo        = 0x4000u;
    static constexpr uint16_t kOnePoint5  = 0x3E00u;
    static bool UseFz(uint32_t fpcr) { return (fpcr & kFpcrFz16) != 0u; }
};

template <> struct Traits<uint32_t> {
    using Bits = uint32_t;
    using Float = float;
    static constexpr int kBits = 32;
    static constexpr int kExpBits = 8;
    static constexpr int kFracBits = 23;
    static constexpr int kBias = 127;
    static constexpr uint32_t kSignMask   = 0x80000000u;
    static constexpr uint32_t kExpMask    = 0x7F800000u;
    static constexpr uint32_t kFracMask   = 0x007FFFFFu;
    static constexpr uint32_t kQuietBit   = 0x00400000u;
    static constexpr uint32_t kDefaultNaN = 0x7FC00000u;
    static constexpr uint32_t kMinNormal  = 0x00800000u;
    static constexpr uint32_t kMaxFinite  = 0x7F7FFFFFu;
    static constexpr uint32_t kInf        = 0x7F800000u;
    static constexpr uint32_t kTwo        = 0x40000000u;
    static constexpr uint32_t kOnePoint5  = 0x3FC00000u;
    static bool UseFz(uint32_t fpcr) { return (fpcr & kFpcrFz) != 0u; }
};

template <> struct Traits<uint64_t> {
    using Bits = uint64_t;
    using Float = double;
    static constexpr int kBits = 64;
    static constexpr int kExpBits = 11;
    static constexpr int kFracBits = 52;
    static constexpr int kBias = 1023;
    static constexpr uint64_t kSignMask   = 0x8000000000000000ull;
    static constexpr uint64_t kExpMask    = 0x7FF0000000000000ull;
    static constexpr uint64_t kFracMask   = 0x000FFFFFFFFFFFFFull;
    static constexpr uint64_t kQuietBit   = 0x0008000000000000ull;
    static constexpr uint64_t kDefaultNaN = 0x7FF8000000000000ull;
    static constexpr uint64_t kMinNormal  = 0x0010000000000000ull;
    static constexpr uint64_t kMaxFinite  = 0x7FEFFFFFFFFFFFFFull;
    static constexpr uint64_t kInf        = 0x7FF0000000000000ull;
    static constexpr uint64_t kTwo        = 0x4000000000000000ull;
    static constexpr uint64_t kOnePoint5  = 0x3FF8000000000000ull;
    static bool UseFz(uint32_t fpcr) { return (fpcr & kFpcrFz) != 0u; }
};

template <typename U> inline bool IsNaN(U u) {
    return (u & Traits<U>::kExpMask) == Traits<U>::kExpMask && (u & Traits<U>::kFracMask) != 0;
}
template <typename U> inline bool IsSNaN(U u) {
    return IsNaN(u) && (u & Traits<U>::kQuietBit) == 0;
}
template <typename U> inline bool IsQNaN(U u) {
    return IsNaN(u) && (u & Traits<U>::kQuietBit) != 0;
}
template <typename U> inline bool IsInf(U u) {
    return (u & Traits<U>::kExpMask) == Traits<U>::kExpMask && (u & Traits<U>::kFracMask) == 0;
}
template <typename U> inline bool IsZero(U u) {
    return (u & ~Traits<U>::kSignMask) == 0;
}
template <typename U> inline bool IsSubnormal(U u) {
    return (u & Traits<U>::kExpMask) == 0 && (u & Traits<U>::kFracMask) != 0;
}

template <typename U> inline U FlushInput(U u, uint32_t fpcr, uint32_t& fpsr, bool force_no_fz = false) {
    if (!force_no_fz && Traits<U>::UseFz(fpcr) && IsSubnormal(u)) {
        // Per ARMv8.2-FP16 (FPUnpackBase): FPCR.FZ16 flushes FP16 subnormal inputs WITHOUT setting FPSR.IDC.
        if constexpr (sizeof(U) != 2) fpsr |= kFpsrIdc;
        return static_cast<U>(u & Traits<U>::kSignMask);
    }
    return u;
}

template <typename U> inline U ProcessNaN(U u, uint32_t fpcr, uint32_t& fpsr) {
    if (IsSNaN(u)) fpsr |= kFpsrIoc;
    if ((fpcr & kFpcrDn) != 0u) return Traits<U>::kDefaultNaN;
    return static_cast<U>(u | Traits<U>::kQuietBit);
}

template <typename U> inline bool ProcessNaNs2(U a, U b, uint32_t fpcr, uint32_t& fpsr, U& out) {
    if (IsSNaN(a)) { out = ProcessNaN(a, fpcr, fpsr); return true; }
    if (IsSNaN(b)) { out = ProcessNaN(b, fpcr, fpsr); return true; }
    if (IsQNaN(a)) { out = ProcessNaN(a, fpcr, fpsr); return true; }
    if (IsQNaN(b)) { out = ProcessNaN(b, fpcr, fpsr); return true; }
    return false;
}

// ARMv8-A FPMulAdd NaN priority: addend `a`, then `n`, then `m`; sNaN before qNaN.
// Special ARMv8-A rule: 0 * Inf + qNaN still raises IOC and returns DefaultNaN (even when DN=0)!
template <typename U> inline bool ProcessNaNsFma(U a, U n, U m, uint32_t fpcr, uint32_t& fpsr, U& out) {
    if (IsSNaN(a)) { out = ProcessNaN(a, fpcr, fpsr); return true; }
    if (IsSNaN(n)) { out = ProcessNaN(n, fpcr, fpsr); return true; }
    if (IsSNaN(m)) { out = ProcessNaN(m, fpcr, fpsr); return true; }
    if ((IsZero(n) && IsInf(m)) || (IsInf(n) && IsZero(m))) {
        fpsr |= kFpsrIoc;
        out = Traits<U>::kDefaultNaN;
        return true;
    }
    if (IsQNaN(a)) { out = ProcessNaN(a, fpcr, fpsr); return true; }
    if (IsQNaN(n)) { out = ProcessNaN(n, fpcr, fpsr); return true; }
    if (IsQNaN(m)) { out = ProcessNaN(m, fpcr, fpsr); return true; }
    return false;
}

template <typename U> inline U OverflowResult(U sign, uint32_t fpcr) {
    const uint32_t rm = FpcrRMode(fpcr);
    const bool neg = (sign != 0);
    const bool to_inf = (rm == 0u) || (rm == 1u && !neg) || (rm == 2u && neg);
    return static_cast<U>(sign | (to_inf ? Traits<U>::kInf : Traits<U>::kMaxFinite));
}

inline uint32_t F32ToBits(float f) { uint32_t u = 0; std::memcpy(&u, &f, 4); return u; }
inline float BitsToF32(uint32_t u) { float f = 0.0f; std::memcpy(&f, &u, 4); return f; }
inline uint64_t F64ToBits(double d) { uint64_t u = 0; std::memcpy(&u, &d, 8); return u; }
inline double BitsToF64(uint64_t u) { double d = 0.0; std::memcpy(&d, &u, 8); return d; }

// Compiler-barriered hardware SSE/FMA single-op executors under an explicit MXCSR.
// Using inline assembly guarantees GCC/Clang -O2/-O3 never hoists FP ops across ldmxcsr/stmxcsr.
enum class HwOp : uint8_t { Add, Sub, Mul, Div, Sqrt, Fma };

__attribute__((target("fma"))) inline uint32_t HwExecF32(HwOp op, uint32_t ua, uint32_t ub, uint32_t uc,
                                                         uint32_t mxcsr, uint32_t& out_mxcsr) {
    float a = BitsToF32(ua), b = BitsToF32(ub), c = BitsToF32(uc);
    _mm_setcsr(mxcsr);
    switch (op) {
    case HwOp::Add:  asm volatile("addss %1, %0" : "+x"(a) : "x"(b) : "memory"); break;
    case HwOp::Sub:  asm volatile("subss %1, %0" : "+x"(a) : "x"(b) : "memory"); break;
    case HwOp::Mul:  asm volatile("mulss %1, %0" : "+x"(a) : "x"(b) : "memory"); break;
    case HwOp::Div:  asm volatile("divss %1, %0" : "+x"(a) : "x"(b) : "memory"); break;
    case HwOp::Sqrt: asm volatile("sqrtss %1, %0" : "=x"(a) : "x"(a) : "memory"); break;
    case HwOp::Fma:  asm volatile("vfmadd213ss %2, %1, %0" : "+x"(a) : "x"(b), "x"(c) : "memory"); break;
    }
    out_mxcsr = _mm_getcsr();
    _mm_setcsr(kMxcsrMaskAll);
    return F32ToBits(a);
}

__attribute__((target("fma"))) inline uint64_t HwExecF64(HwOp op, uint64_t ua, uint64_t ub, uint64_t uc,
                                                         uint32_t mxcsr, uint32_t& out_mxcsr) {
    double a = BitsToF64(ua), b = BitsToF64(ub), c = BitsToF64(uc);
    _mm_setcsr(mxcsr);
    switch (op) {
    case HwOp::Add:  asm volatile("addsd %1, %0" : "+x"(a) : "x"(b) : "memory"); break;
    case HwOp::Sub:  asm volatile("subsd %1, %0" : "+x"(a) : "x"(b) : "memory"); break;
    case HwOp::Mul:  asm volatile("mulsd %1, %0" : "+x"(a) : "x"(b) : "memory"); break;
    case HwOp::Div:  asm volatile("divsd %1, %0" : "+x"(a) : "x"(b) : "memory"); break;
    case HwOp::Sqrt: asm volatile("sqrtsd %1, %0" : "=x"(a) : "x"(a) : "memory"); break;
    case HwOp::Fma:  asm volatile("vfmadd213sd %2, %1, %0" : "+x"(a) : "x"(b), "x"(c) : "memory"); break;
    }
    out_mxcsr = _mm_getcsr();
    _mm_setcsr(kMxcsrMaskAll);
    return F64ToBits(a);
}

inline uint32_t HwExec(HwOp op, uint32_t a, uint32_t b, uint32_t c, uint32_t mxcsr, uint32_t& m) {
    return HwExecF32(op, a, b, c, mxcsr, m);
}
inline uint64_t HwExec(HwOp op, uint64_t a, uint64_t b, uint64_t c, uint32_t mxcsr, uint32_t& m) {
    return HwExecF64(op, a, b, c, mxcsr, m);
}

// Exact F16 <-> F64 lossless unpack (no flags, no FZ)
inline double F16BitsToExactDouble(uint16_t h) {
    const uint64_t sign = static_cast<uint64_t>(h & 0x8000u) << 48;
    const uint64_t exp = (h >> 10) & 0x1Fu;
    uint64_t frac = h & 0x3FFu;
    uint64_t out = 0;
    if (exp == 0u) {
        if (frac == 0u) {
            out = sign;
        } else {
            int32_t e = -14;
            while ((frac & 0x400u) == 0u) { frac <<= 1; --e; }
            frac &= 0x3FFu;
            out = sign | (static_cast<uint64_t>(e + 1023) << 52) | (frac << 42);
        }
    } else if (exp == 31u) {
        out = (frac == 0u) ? (sign | 0x7FF0000000000000ull) : (sign | 0x7FF8000000000000ull | (frac << 42));
    } else {
        out = sign | ((exp + 1008ull) << 52) | (frac << 42);
    }
    return BitsToF64(out);
}

// Exact IEEE-754 + ARMv8-A rounding of a finite/Inf double (+ optional tiny residual sign in {-1,0,+1})
// into F16, with exact before-rounding tinyness, RMode, FZ16 (when enabled), OFC, UFC, IXC.
inline uint16_t RoundDoubleToF16(double val, int extra_sign, uint32_t fpcr, uint32_t& fpsr, bool use_fz16) {
    const uint64_t bits = F64ToBits(val);
    const uint16_t sign = static_cast<uint16_t>((bits >> 48) & 0x8000u);
    const bool neg = (sign != 0u);
    const int32_t d_exp = static_cast<int32_t>((bits >> 52) & 0x7FFu);
    const uint64_t d_frac = bits & ((1ull << 52) - 1ull);
    const uint32_t rm = FpcrRMode(fpcr);

    if (d_exp == 0x7FF) {
        if (d_frac == 0ull) return static_cast<uint16_t>(sign | 0x7C00u);
        return Traits<uint16_t>::kDefaultNaN;
    }
    if (d_exp == 0 && d_frac == 0ull) {
        if (extra_sign == 0) return sign;
        // Exact value was non-zero tiny residual (e.g., 0 + tiny subnormal residual)
        const uint16_t rsign = (extra_sign < 0) ? 0x8000u : 0x0000u;
        if (use_fz16) {
            fpsr |= kFpsrUfc;
            return rsign;
        }
        fpsr |= kFpsrUfc | kFpsrIxc;
        const bool bump = (rm == 1u && rsign == 0u) || (rm == 2u && rsign != 0u);
        return static_cast<uint16_t>(rsign | (bump ? 1u : 0u));
    }

    // Represent exact value magnitude as: sig * 2^(e - 52) + tiny_delta,
    // where tiny_delta has sign `mag_dir` in {-1, 0, +1} relative to magnitude.
    int32_t e = 0;
    uint64_t sig = 0;
    if (d_exp == 0) {
        e = -1022;
        sig = d_frac;
        while ((sig & (1ull << 52)) == 0ull) { sig <<= 1; --e; }
    } else {
        e = d_exp - 1023;
        sig = (1ull << 52) | d_frac;
    }
    const int mag_dir = (extra_sign == 0) ? 0 : ((neg ? -extra_sign : extra_sign));

    auto should_round_up = [&](uint32_t mant, uint64_t rem, uint64_t half, bool inexact) -> bool {
        if (!inexact) return false;
        switch (rm) {
        case 0u: // RN (ties to even)
            if (rem > half) return true;
            if (rem < half) return false;
            if (mag_dir > 0) return true;
            if (mag_dir < 0) return false;
            return (mant & 1u) != 0u;
        case 1u: return !neg; // RP (+Inf)
        case 2u: return neg;  // RM (-Inf)
        default: return false; // RZ
        }
    };

    if (e < -14) {
        // Strictly tiny BEFORE rounding!
        // Edge case: val == 2^-14 is impossible since e < -14, UNLESS val is max < 2^-14 and mag_dir > 0
        // which still has |exact| < 2^-14 (since double ULP at e=-15 is 2^-67 << 2^-24).
        if (use_fz16) {
            fpsr |= kFpsrUfc;
            return sign;
        }
        const int32_t shift = (-14 - e) + 42; // >= 43
        uint32_t mant = 0;
        uint64_t rem = 0;
        uint64_t half = 1ull << 62;
        bool inexact = false;
        if (shift <= 53) {
            const uint32_t sh = static_cast<uint32_t>(shift);
            mant = static_cast<uint32_t>(sig >> sh);
            const uint64_t mask = (1ull << sh) - 1ull;
            rem = sig & mask;
            half = 1ull << (sh - 1u);
            if (rem == 0ull && mag_dir < 0) {
                // True magnitude is slightly LESS than mant * 2^-24
                --mant;
                rem = mask;
                inexact = true;
            } else {
                inexact = (rem != 0ull) || (mag_dir != 0);
            }
        } else {
            // shift >= 54 (e <= -26): strictly < 0.5 * 2^-24
            mant = 0u;
            rem = 1ull;
            half = 2ull;
            inexact = true;
        }
        if (should_round_up(mant, rem, half, inexact)) ++mant;
        if (inexact) fpsr |= kFpsrUfc | kFpsrIxc;
        return static_cast<uint16_t>(sign | mant);
    }

    if (e > 15) {
        fpsr |= kFpsrOfc | kFpsrIxc;
        return OverflowResult<uint16_t>(sign, fpcr);
    }

    // Normal F16: -14 <= e <= 15
    uint32_t mant = static_cast<uint32_t>(sig >> 42); // [1024, 2047]
    uint64_t rem = sig & ((1ull << 42) - 1ull);
    constexpr uint64_t kHalf = 1ull << 41;
    bool inexact = false;
    if (rem == 0ull && mag_dir < 0) {
        if (mant == 0x400u) {
            // Just below 2^e!
            if (e == -14) {
                // Exact value is strictly < 2^-14 -> TINY BEFORE ROUNDING!
                if (use_fz16) {
                    fpsr |= kFpsrUfc;
                    return sign;
                }
                // Subnormal 0x03FF + almost 1 ULP
                uint32_t smant = 0x3FFu;
                if (should_round_up(smant, 3ull, 2ull, true)) ++smant;
                fpsr |= kFpsrUfc | kFpsrIxc;
                return static_cast<uint16_t>(sign | smant);
            }
            --e;
            mant = 0x7FFu;
            rem = (1ull << 42) - 1ull;
            inexact = true;
        } else {
            --mant;
            rem = (1ull << 42) - 1ull;
            inexact = true;
        }
    } else {
        inexact = (rem != 0ull) || (mag_dir != 0);
    }
    if (should_round_up(mant, rem, kHalf, inexact)) {
        ++mant;
        if (mant == 0x800u) {
            mant = 0x400u;
            ++e;
            if (e > 15) {
                fpsr |= kFpsrOfc | kFpsrIxc;
                return OverflowResult<uint16_t>(sign, fpcr);
            }
        }
    }
    if (inexact) fpsr |= kFpsrIxc;
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(e + 15) << 10) | (mant & 0x3FFu));
}

// Hardware-assisted exact F32 / F64 arithmetic (Add, Sub, Mul, Div, Sqrt, Fma)
template <typename U>
inline U FpArithCore(HwOp op, U ua, U ub, U uc, uint32_t fpcr, uint32_t& fpsr) {
    // 1. Flush subnormal inputs (sets IDC even if another operand is NaN, per ARMv8-A FPUnpack)
    ua = FlushInput(ua, fpcr, fpsr);
    if (op != HwOp::Sqrt) ub = FlushInput(ub, fpcr, fpsr);
    if (op == HwOp::Fma) uc = FlushInput(uc, fpcr, fpsr);

    // 2. ARMv8-A NaN handling
    U nan_out = 0;
    if (op == HwOp::Sqrt) {
        if (IsNaN(ua)) return ProcessNaN(ua, fpcr, fpsr);
    } else if (op == HwOp::Fma) {
        // Caller passes (ua=n, ub=m, uc=a) -> ARMv8-A priority is (a, n, m)
        if (ProcessNaNsFma(uc, ua, ub, fpcr, fpsr, nan_out)) return nan_out;
    } else {
        if (ProcessNaNs2(ua, ub, fpcr, fpsr, nan_out)) return nan_out;
    }

    // 3. Execute in hardware SSE/FMA with exact RMode and FTZ=0/DAZ=0
    uint32_t m = 0;
    const U res = HwExec(op, ua, ub, uc, FpcrToMxcsrNoFz(fpcr), m);

    // 4. Generated NaN (0/0, Inf-Inf, 0*Inf, sqrt(-x)): ARMv8-A always returns +DefaultNaN + IOC
    if (IsNaN(res)) {
        fpsr |= kFpsrIoc;
        return Traits<U>::kDefaultNaN;
    }

    // 5. Before-rounding tinyness & FZ output handling
    const U abs_res = static_cast<U>(res & ~Traits<U>::kSignMask);
    const bool fz = Traits<U>::UseFz(fpcr);
    if (abs_res < Traits<U>::kMinNormal && abs_res != 0) {
        // Subnormal result -> guaranteed tiny before rounding
        if (fz) {
            fpsr |= kFpsrUfc;
            return static_cast<U>(res & Traits<U>::kSignMask);
        }
        fpsr |= FoldMxcsrFlagsToFpsr(m);
        if ((m & 0x20u) != 0u) fpsr |= kFpsrUfc;
        return res;
    }
    if (abs_res == 0 && (m & 0x10u) != 0u) {
        // Underflowed all the way to +/-0.0
        if (fz) {
            fpsr |= kFpsrUfc;
            return res;
        }
        fpsr |= kFpsrUfc | kFpsrIxc;
        return res;
    }
    if (abs_res == Traits<U>::kMinNormal && (m & 0x20u) != 0u) {
        // Rounded to min_normal and inexact: check before-rounding tinyness via RZ!
        uint32_t m_rz = 0;
        const U rz = HwExec(op, ua, ub, uc, kMxcsrMaskAll | kMxcsrRcRz, m_rz);
        if ((rz & ~Traits<U>::kSignMask) < Traits<U>::kMinNormal) {
            if (fz) {
                fpsr |= kFpsrUfc;
                return static_cast<U>(rz & Traits<U>::kSignMask);
            }
            fpsr |= kFpsrUfc | kFpsrIxc;
            return res;
        }
    }

    fpsr |= FoldMxcsrFlagsToFpsr(m);
    return res;
}

// Exact F16 arithmetic (Add, Sub, Mul, Div, Sqrt, Fma)
inline uint16_t Fp16ArithCore(HwOp op, uint16_t ha, uint16_t hb, uint16_t hc, uint32_t fpcr, uint32_t& fpsr) {
    ha = FlushInput(ha, fpcr, fpsr);
    if (op != HwOp::Sqrt) hb = FlushInput(hb, fpcr, fpsr);
    if (op == HwOp::Fma) hc = FlushInput(hc, fpcr, fpsr);

    uint16_t nan_out = 0;
    if (op == HwOp::Sqrt) {
        if (IsNaN(ha)) return ProcessNaN(ha, fpcr, fpsr);
    } else if (op == HwOp::Fma) {
        if (ProcessNaNsFma(hc, ha, hb, fpcr, fpsr, nan_out)) return nan_out;
    } else {
        if (ProcessNaNs2(ha, hb, fpcr, fpsr, nan_out)) return nan_out;
    }

    const double a = F16BitsToExactDouble(ha);
    const double b = (op != HwOp::Sqrt) ? F16BitsToExactDouble(hb) : 0.0;
    const double c = (op == HwOp::Fma) ? F16BitsToExactDouble(hc) : 0.0;
    const uint32_t rm = FpcrRMode(fpcr);
    const bool fz16 = Traits<uint16_t>::UseFz(fpcr);

    if (op == HwOp::Fma) {
        // Inf handling for FMA: prod = a*b, sum = prod + c
        const double prod = a * b;
        if (std::isnan(prod)) { fpsr |= kFpsrIoc; return Traits<uint16_t>::kDefaultNaN; }
        if (std::isinf(prod) || std::isinf(c)) {
            const double s = prod + c;
            if (std::isnan(s)) { fpsr |= kFpsrIoc; return Traits<uint16_t>::kDefaultNaN; }
            return static_cast<uint16_t>((std::signbit(s) ? 0x8000u : 0x0000u) | 0x7C00u);
        }
        // Exact TwoSum of exact 22-bit `prod` and exact 11-bit `c` in IEEE-754 double!
        uint32_t m_ign = 0;
        const uint64_t hi_bits = HwExecF64(HwOp::Add, F64ToBits(prod), F64ToBits(c), 0ull,
                                           FpcrToMxcsrNoFz(fpcr), m_ign);
        const double hi = BitsToF64(hi_bits);
        if (hi == 0.0) {
            // Only possible when prod == -c exactly (since |prod| and |c| can't both underflow double)
            return static_cast<uint16_t>(std::signbit(hi) ? 0x8000u : 0x0000u);
        }
        // Compute exact Dekker/Knuth TwoSum error `lo` under RN
        const double hi_rn = prod + c;
        const double v = hi_rn - prod;
        const double lo = (prod - (hi_rn - v)) + (c - v);
        const int extra_sign = (lo > 0.0) ? 1 : ((lo < 0.0) ? -1 : 0);
        return RoundDoubleToF16(hi_rn, extra_sign, fpcr, fpsr, fz16);
    }

    if (op == HwOp::Add || op == HwOp::Sub) {
        // Exact in double (max exponent span 50 < 53)! Only zero sign depends on RMode.
        uint32_t m = 0;
        const uint64_t res_bits = HwExecF64(op, F64ToBits(a), F64ToBits(b), 0ull, FpcrToMxcsrNoFz(fpcr), m);
        const double res = BitsToF64(res_bits);
        if (std::isnan(res)) { fpsr |= kFpsrIoc; return Traits<uint16_t>::kDefaultNaN; }
        return RoundDoubleToF16(res, 0, fpcr, fpsr, fz16);
    }

    if (op == HwOp::Mul) {
        // Product of two 11-bit significands is <= 22 bits: 100% exact in double!
        const double res = a * b;
        if (std::isnan(res)) { fpsr |= kFpsrIoc; return Traits<uint16_t>::kDefaultNaN; }
        return RoundDoubleToF16(res, 0, fpcr, fpsr, fz16);
    }

    if (op == HwOp::Div) {
        if (IsZero(hb) && !IsInf(ha) && !IsZero(ha)) {
            fpsr |= kFpsrDzc;
            return static_cast<uint16_t>(((ha ^ hb) & 0x8000u) | 0x7C00u);
        }
        uint32_t m = 0;
        // Execute in RZ so any inexact double quotient is strictly closer to zero -> mag_dir = +1!
        const uint64_t q_bits = HwExecF64(HwOp::Div, F64ToBits(a), F64ToBits(b), 0ull,
                                          kMxcsrMaskAll | kMxcsrRcRz, m);
        const double q = BitsToF64(q_bits);
        if (std::isnan(q)) { fpsr |= kFpsrIoc; return Traits<uint16_t>::kDefaultNaN; }
        int extra_sign = 0;
        if ((m & 0x20u) != 0u) extra_sign = std::signbit(q) ? -1 : 1;
        (void)rm;
        return RoundDoubleToF16(q, extra_sign, fpcr, fpsr, fz16);
    }

    // Sqrt
    if (a < 0.0) { fpsr |= kFpsrIoc; return Traits<uint16_t>::kDefaultNaN; }
    if (IsZero(ha) || IsInf(ha)) return ha;
    uint32_t m = 0;
    const uint64_t s_bits = HwExecF64(HwOp::Sqrt, F64ToBits(a), 0ull, 0ull, kMxcsrMaskAll | kMxcsrRcRz, m);
    const double s = BitsToF64(s_bits);
    const int extra_sign = ((m & 0x20u) != 0u) ? 1 : 0;
    return RoundDoubleToF16(s, extra_sign, fpcr, fpsr, fz16);
}

// Unified template entry points for F16 / F32 / F64
template <typename U> inline U FpAdd(U a, U b, uint32_t fpcr, uint32_t& fpsr) {
    if constexpr (sizeof(U) == 2) return Fp16ArithCore(HwOp::Add, a, b, 0, fpcr, fpsr);
    else return FpArithCore<U>(HwOp::Add, a, b, 0, fpcr, fpsr);
}
template <typename U> inline U FpSub(U a, U b, uint32_t fpcr, uint32_t& fpsr) {
    if constexpr (sizeof(U) == 2) return Fp16ArithCore(HwOp::Sub, a, b, 0, fpcr, fpsr);
    else return FpArithCore<U>(HwOp::Sub, a, b, 0, fpcr, fpsr);
}
template <typename U> inline U FpMul(U a, U b, uint32_t fpcr, uint32_t& fpsr) {
    if constexpr (sizeof(U) == 2) return Fp16ArithCore(HwOp::Mul, a, b, 0, fpcr, fpsr);
    else return FpArithCore<U>(HwOp::Mul, a, b, 0, fpcr, fpsr);
}
template <typename U> inline U FpDiv(U a, U b, uint32_t fpcr, uint32_t& fpsr) {
    if constexpr (sizeof(U) == 2) return Fp16ArithCore(HwOp::Div, a, b, 0, fpcr, fpsr);
    else return FpArithCore<U>(HwOp::Div, a, b, 0, fpcr, fpsr);
}
template <typename U> inline U FpSqrt(U a, uint32_t fpcr, uint32_t& fpsr) {
    if constexpr (sizeof(U) == 2) return Fp16ArithCore(HwOp::Sqrt, a, 0, 0, fpcr, fpsr);
    else return FpArithCore<U>(HwOp::Sqrt, a, 0, 0, fpcr, fpsr);
}
template <typename U> inline U FpMulAdd(U a, U n, U m, uint32_t fpcr, uint32_t& fpsr) {
    // Computes a + n * m
    if constexpr (sizeof(U) == 2) return Fp16ArithCore(HwOp::Fma, n, m, a, fpcr, fpsr);
    else return FpArithCore<U>(HwOp::Fma, n, m, a, fpcr, fpsr);
}
template <typename U> inline U FpAbd(U a, U b, uint32_t fpcr, uint32_t& fpsr) {
    const U r = FpSub<U>(a, b, fpcr, fpsr);
    return static_cast<U>(r & ~Traits<U>::kSignMask);
}
template <typename U> inline U FpMulX(U a, U b, uint32_t fpcr, uint32_t& fpsr) {
    a = FlushInput(a, fpcr, fpsr);
    b = FlushInput(b, fpcr, fpsr);
    U nan_out = 0;
    if (ProcessNaNs2(a, b, fpcr, fpsr, nan_out)) return nan_out;
    if ((IsZero(a) && IsInf(b)) || (IsInf(a) && IsZero(b))) {
        const U sign = static_cast<U>((a ^ b) & Traits<U>::kSignMask);
        return static_cast<U>(sign | Traits<U>::kTwo);
    }
    return FpMul<U>(a, b, fpcr, fpsr);
}
template <typename U> inline U FpRecps(U a, U b, uint32_t fpcr, uint32_t& fpsr) {
    // Per ARMv8-A FPRecipStepFused: op1 = FPNeg(op1) happens BEFORE ProcessNaNs!
    a = static_cast<U>(FlushInput(a, fpcr, fpsr) ^ Traits<U>::kSignMask);
    b = FlushInput(b, fpcr, fpsr);
    U nan_out = 0;
    if (ProcessNaNs2(a, b, fpcr, fpsr, nan_out)) return nan_out;
    if ((IsZero(a) && IsInf(b)) || (IsInf(a) && IsZero(b))) return Traits<U>::kTwo;
    return FpMulAdd<U>(Traits<U>::kTwo, a, b, fpcr, fpsr);
}
template <typename U> inline U FpRsqrts(U a, U b, uint32_t fpcr, uint32_t& fpsr) {
    // Per ARMv8-A FPRSqrtStepFused: op1 = FPNeg(op1) happens BEFORE ProcessNaNs!
    a = static_cast<U>(FlushInput(a, fpcr, fpsr) ^ Traits<U>::kSignMask);
    b = FlushInput(b, fpcr, fpsr);
    U nan_out = 0;
    if (ProcessNaNs2(a, b, fpcr, fpsr, nan_out)) return nan_out;
    if ((IsZero(a) && IsInf(b)) || (IsInf(a) && IsZero(b))) return Traits<U>::kOnePoint5;
    if constexpr (sizeof(U) == 2) {
        const double da = F16BitsToExactDouble(a);
        const double db = F16BitsToExactDouble(b);
        const double prod = da * db;
        if (std::isinf(prod)) {
            return static_cast<uint16_t>((std::signbit(prod) ? 0x8000u : 0x0000u) | 0x7C00u);
        }
        const double hi = prod + 3.0;
        const double v = hi - prod;
        const double lo = (prod - (hi - v)) + (3.0 - v);
        if (hi == 0.0 && lo == 0.0) {
            return static_cast<uint16_t>((FpcrRMode(fpcr) == 2u) ? 0x8000u : 0x0000u);
        }
        const int extra = (lo > 0.0) ? 1 : ((lo < 0.0) ? -1 : 0);
        return RoundDoubleToF16(hi * 0.5, extra, fpcr, fpsr, Traits<uint16_t>::UseFz(fpcr));
    } else if constexpr (sizeof(U) == 4) {
        // Compute (3.0 + double(a)*double(b)) * 0.5 (a is already negated!) in double with exact TwoSum, then round to F32!
        const double da = static_cast<double>(BitsToF32(a));
        const double db = static_cast<double>(BitsToF32(b));
        const double prod = da * db; // 24*24=48 bits <= 53: 100% EXACT!
        if (std::isinf(prod)) {
            return static_cast<uint32_t>((std::signbit(prod) ? 0x80000000u : 0u) | 0x7F800000u);
        }
        const double hi = prod + 3.0;
        const double v = hi - prod;
        const double lo = (prod - (hi - v)) + (3.0 - v);
        if (hi == 0.0 && lo == 0.0) {
            return (FpcrRMode(fpcr) == 2u) ? 0x80000000u : 0x00000000u;
        }
        // Scale by 0.5 (exact exponent decrement, never underflows double since F32 min^2 = 2^-298 > 2^-1022!)
        const double h = hi * 0.5;
        const double l = lo * 0.5;
        const uint64_t hb = F64ToBits(h);
        uint64_t adj = hb;
        if (l != 0.0 && h != 0.0) {
            const bool h_neg = std::signbit(h);
            const bool same_sign = (l < 0.0) == h_neg;
            if ((hb & 1ull) == 0ull) {
                adj = same_sign ? (hb + 1ull) : (hb - 1ull);
            } else if (!same_sign && (hb & ((1ull << 29) - 1ull)) == 0ull) {
                adj = hb - 1ull;
            }
        }
        uint32_t m = 0;
        const double dv = BitsToF64(adj);
        float f = 0.0f;
        _mm_setcsr(FpcrToMxcsrNoFz(fpcr));
        asm volatile("cvtsd2ss %1, %0" : "=x"(f) : "x"(dv) : "memory");
        m = _mm_getcsr();
        _mm_setcsr(kMxcsrMaskAll);
        const uint32_t res = F32ToBits(f);
        if (l != 0.0 && (m & 0x20u) == 0u) m |= 0x20u;
        const double min_norm = static_cast<double>(BitsToF32(0x00800000u));
        const bool tiny_before = (std::fabs(h) < min_norm) ||
            (std::fabs(h) == min_norm && l != 0.0 && ((l < 0.0) != (h < 0.0)));
        if (tiny_before && (h != 0.0 || l != 0.0)) {
            if (Traits<uint32_t>::UseFz(fpcr)) { fpsr |= kFpsrUfc; return res & 0x80000000u; }
            if ((m & 0x20u) != 0u) fpsr |= kFpsrUfc | kFpsrIxc;
            return res;
        }
        fpsr |= FoldMxcsrFlagsToFpsr(m);
        return res;
    } else {
        // F64: (3.0 + a*b) * 0.5 (a is already negated!). Scale the larger-magnitude factor by 0.5 to prevent false overflow.
        const double da = BitsToF64(a), db = BitsToF64(b);
        if (std::isinf(da) || std::isinf(db)) {
            const uint64_t sign = (a ^ b) & Traits<uint64_t>::kSignMask;
            return sign | Traits<uint64_t>::kInf;
        }
        const int ea = static_cast<int>((a >> 52) & 0x7FFu) - 1023;
        const int eb = static_cast<int>((b >> 52) & 0x7FFu) - 1023;
        if (ea + eb >= 1022) {
            const uint64_t na = (ea >= eb) ? F64ToBits(da * 0.5) : a;
            const uint64_t nb = (ea >= eb) ? b : F64ToBits(db * 0.5);
            return FpMulAdd<uint64_t>(Traits<uint64_t>::kOnePoint5, na, nb, fpcr, fpsr);
        }
        if (ea > -1021) {
            return FpMulAdd<uint64_t>(Traits<uint64_t>::kOnePoint5, F64ToBits(da * 0.5), b, fpcr, fpsr);
        }
        if (eb > -1021) {
            return FpMulAdd<uint64_t>(Traits<uint64_t>::kOnePoint5, a, F64ToBits(db * 0.5), fpcr, fpsr);
        }
        // Both |a| and |b| <= 2^-1021, so |a*b| <= 2^-2042 << 0.5 ULP of 1.5!
        // Use a NORMAL tiny value (2^-100) so FZ=1 never flushes it to 0 or sets spurious IDC.
        const uint64_t sign_prod = (a ^ b) & Traits<uint64_t>::kSignMask;
        const uint64_t tiny = (IsZero(a) || IsZero(b)) ? sign_prod : (sign_prod | 0x39B0000000000000ull);
        return FpAdd<uint64_t>(Traits<uint64_t>::kOnePoint5, tiny, fpcr, fpsr);
    }
}

// Exact ARMv8-A FMAX / FMIN / FMAXNM / FMINNM
template <typename U>
inline U FpMaxMin(U a, U b, bool is_max, bool is_nm, uint32_t fpcr, uint32_t& fpsr) {
    a = FlushInput(a, fpcr, fpsr);
    b = FlushInput(b, fpcr, fpsr);
    if (IsSNaN(a)) return ProcessNaN(a, fpcr, fpsr);
    if (IsSNaN(b)) return ProcessNaN(b, fpcr, fpsr);
    if (is_nm) {
        if (IsQNaN(a) && !IsNaN(b)) return b;
        if (IsQNaN(b) && !IsNaN(a)) return a;
    }
    if (IsQNaN(a)) return ProcessNaN(a, fpcr, fpsr);
    if (IsQNaN(b)) return ProcessNaN(b, fpcr, fpsr);
    if (IsZero(a) && IsZero(b)) {
        return is_max ? static_cast<U>(a & b) : static_cast<U>(a | b);
    }
    double da = 0.0, db = 0.0;
    if constexpr (sizeof(U) == 2) { da = F16BitsToExactDouble(a); db = F16BitsToExactDouble(b); }
    else if constexpr (sizeof(U) == 4) { da = static_cast<double>(BitsToF32(a)); db = static_cast<double>(BitsToF32(b)); }
    else { da = BitsToF64(a); db = BitsToF64(b); }
    return is_max ? (da > db ? a : b) : (da < db ? a : b);
}

// Exact ARMv8-A FPCompare -> NZCV bits [31:28]
template <typename U>
inline uint32_t FpCompareNzcv(U a, U b, bool signal_all_nans, uint32_t fpcr, uint32_t& fpsr) {
    a = FlushInput(a, fpcr, fpsr);
    b = FlushInput(b, fpcr, fpsr);
    if (IsNaN(a) || IsNaN(b)) {
        if (signal_all_nans || IsSNaN(a) || IsSNaN(b)) fpsr |= kFpsrIoc;
        return 0x30000000u; // C=1, V=1
    }
    double da = 0.0, db = 0.0;
    if constexpr (sizeof(U) == 2) { da = F16BitsToExactDouble(a); db = F16BitsToExactDouble(b); }
    else if constexpr (sizeof(U) == 4) { da = static_cast<double>(BitsToF32(a)); db = static_cast<double>(BitsToF32(b)); }
    else { da = BitsToF64(a); db = BitsToF64(b); }
    if (da == db) return 0x60000000u; // Z=1, C=1
    if (da < db)  return 0x80000000u; // N=1
    return 0x20000000u;               // C=1
}

// Exact ARMv8-A vector/scalar FCM* (kind: 0=EQ, 1=GE, 2=GT, 3=ACGE, 4=ACGT, 5=LE, 6=LT)
template <typename U>
inline bool FpCompareCond(U a, U b, int kind, uint32_t fpcr, uint32_t& fpsr) {
    a = FlushInput(a, fpcr, fpsr);
    b = FlushInput(b, fpcr, fpsr);
    const bool sig_all = (kind != 0);
    if (IsNaN(a) || IsNaN(b)) {
        if (sig_all || IsSNaN(a) || IsSNaN(b)) fpsr |= kFpsrIoc;
        return false;
    }
    if (kind == 3 || kind == 4) {
        a = static_cast<U>(a & ~Traits<U>::kSignMask);
        b = static_cast<U>(b & ~Traits<U>::kSignMask);
    }
    double da = 0.0, db = 0.0;
    if constexpr (sizeof(U) == 2) { da = F16BitsToExactDouble(a); db = F16BitsToExactDouble(b); }
    else if constexpr (sizeof(U) == 4) { da = static_cast<double>(BitsToF32(a)); db = static_cast<double>(BitsToF32(b)); }
    else { da = BitsToF64(a); db = BitsToF64(b); }
    switch (kind) {
    case 0: return da == db;
    case 1: case 3: return da >= db;
    case 2: case 4: return da > db;
    case 5: return da <= db;
    case 6: return da < db;
    default: return false;
    }
}

// Exact ARMv8-A FPRoundInt (mode: 0=N, 1=P, 2=M, 3=Z, 4=A, 5=I(FPCR), 6=X(FPCR+IXC))
template <typename U>
inline U FpRoundInt(U a, int mode, uint32_t fpcr, uint32_t& fpsr) {
    a = FlushInput(a, fpcr, fpsr);
    if (IsNaN(a)) return ProcessNaN(a, fpcr, fpsr);
    if (IsInf(a) || IsZero(a)) return a;
    const bool raise_ixc = (mode == 6);
    const int eff = (mode == 5 || mode == 6) ? static_cast<int>(FpcrRMode(fpcr)) : mode;
    double d = 0.0;
    if constexpr (sizeof(U) == 2) d = F16BitsToExactDouble(a);
    else if constexpr (sizeof(U) == 4) d = static_cast<double>(BitsToF32(a));
    else d = BitsToF64(a);
    double r = d;
    switch (eff) {
    case 0: r = std::nearbyint(d); break; // MXCSR is guaranteed kMxcsrMaskAll (RN) here!
    case 1: r = std::ceil(d); break;
    case 2: r = std::floor(d); break;
    case 3: r = std::trunc(d); break;
    case 4: r = std::round(d); break;
    default: r = std::nearbyint(d); break;
    }
    if (raise_ixc && r != d) fpsr |= kFpsrIxc;
    if (r == 0.0) return static_cast<U>(a & Traits<U>::kSignMask);
    if constexpr (sizeof(U) == 2) {
        uint32_t dummy = 0;
        return RoundDoubleToF16(r, 0, 0u, dummy, false); // integer result of F16 is always exact in F16
    } else if constexpr (sizeof(U) == 4) {
        return F32ToBits(static_cast<float>(r));
    } else {
        return F64ToBits(r);
    }
}

// Exact ARMv8-A FPToFixed / FCVT{N,P,M,Z,A}{S,U} (bits_out: 16, 32, or 64)
template <typename U>
inline uint64_t FpToFixed(U a, int mode, int fbits, bool is_unsigned, int bits_out, uint32_t fpcr, uint32_t& fpsr) {
    a = FlushInput(a, fpcr, fpsr);
    if (IsNaN(a)) {
        fpsr |= kFpsrIoc;
        return 0ull;
    }
    double d = 0.0;
    if constexpr (sizeof(U) == 2) d = F16BitsToExactDouble(a);
    else if constexpr (sizeof(U) == 4) d = static_cast<double>(BitsToF32(a));
    else d = BitsToF64(a);
    if (fbits != 0) d = std::ldexp(d, fbits);

    auto sat_hi = [&]() -> uint64_t {
        fpsr |= kFpsrIoc;
        if (is_unsigned) return (bits_out == 64) ? ~0ull : ((1ull << bits_out) - 1ull);
        return (bits_out == 64) ? 0x7FFFFFFFFFFFFFFFull : ((1ull << (bits_out - 1)) - 1ull);
    };
    auto sat_lo = [&]() -> uint64_t {
        fpsr |= kFpsrIoc;
        if (is_unsigned) return 0ull;
        return (bits_out == 64) ? 0x8000000000000000ull : (1ull << (bits_out - 1));
    };

    if (std::isinf(d)) return std::signbit(d) ? sat_lo() : sat_hi();
    double r = d;
    switch (mode) {
    case 0: r = std::nearbyint(d); break;
    case 1: r = std::ceil(d); break;
    case 2: r = std::floor(d); break;
    case 3: r = std::trunc(d); break;
    case 4: r = std::round(d); break;
    default: r = std::trunc(d); break;
    }
    if (is_unsigned) {
        if (r < 0.0) return sat_lo();
        const double lim = (bits_out == 64) ? 18446744073709551616.0 : std::ldexp(1.0, bits_out);
        if (r >= lim) return sat_hi();
        if (r != d) fpsr |= kFpsrIxc;
        return static_cast<uint64_t>(r);
    } else {
        const double lim = (bits_out == 64) ? 9223372036854775808.0 : std::ldexp(1.0, bits_out - 1);
        if (r >= lim) return sat_hi();
        if (r < -lim) return sat_lo();
        if (r != d) fpsr |= kFpsrIxc;
        const int64_t iv = static_cast<int64_t>(r);
        if (bits_out == 64) return static_cast<uint64_t>(iv);
        if (bits_out == 32) return static_cast<uint64_t>(static_cast<uint32_t>(static_cast<int32_t>(iv)));
        return static_cast<uint64_t>(static_cast<uint16_t>(static_cast<int16_t>(iv)));
    }
}

// Exact ARMv8-A FixedToFP / SCVTF / UCVTF
template <typename U>
inline U IntToFp(uint64_t raw, int bits_in, int fbits, bool is_unsigned, uint32_t fpcr, uint32_t& fpsr) {
    const uint64_t mask = (bits_in == 64) ? ~0ull : ((1ull << bits_in) - 1ull);
    const uint64_t uval = raw & mask;
    const int64_t sval = (bits_in == 64) ? static_cast<int64_t>(uval)
                                         : (static_cast<int64_t>(uval << (64 - bits_in)) >> (64 - bits_in));
    if (uval == 0ull) return 0;

    if constexpr (sizeof(U) == 2) {
        // Exact integer magnitude + residual for 64-bit integers -> double + extra_sign -> RoundDoubleToF16
        double d = 0.0;
        int extra = 0;
        if (bits_in <= 32) {
            d = is_unsigned ? static_cast<double>(uval) : static_cast<double>(sval);
        } else {
            // Convert 64-bit int under RZ to double so any lost low bits give exact mag_dir = +1!
            const bool neg = !is_unsigned && (sval < 0);
            const uint64_t mag = neg ? static_cast<uint64_t>(-static_cast<__int128>(sval)) : uval;
            // Shift mag into 53-bit significand + sticky
            const int lz = __builtin_clzll(mag);
            const int exp = 63 - lz;
            uint64_t sig = 0;
            bool sticky = false;
            if (exp <= 52) {
                sig = mag << (52 - exp);
            } else {
                const int sh = exp - 52;
                sig = mag >> sh;
                sticky = (mag & ((1ull << sh) - 1ull)) != 0ull;
            }
            const uint64_t db = (neg ? Traits<uint64_t>::kSignMask : 0ull) |
                                (static_cast<uint64_t>(exp + 1023) << 52) | (sig & Traits<uint64_t>::kFracMask);
            d = BitsToF64(db);
            if (sticky) extra = neg ? -1 : 1;
        }
        if (fbits != 0) d = std::ldexp(d, -fbits);
        return RoundDoubleToF16(d, extra, fpcr, fpsr, Traits<uint16_t>::UseFz(fpcr));
    } else if constexpr (sizeof(U) == 4) {
        // Exact integer -> F32 via hardware cvtsi2ss (or exact 64-bit sticky shift for u64 / fbits)
        if (fbits == 0) {
            uint32_t m = 0;
            float f = 0.0f;
            _mm_setcsr(FpcrToMxcsrNoFz(fpcr));
            if (!is_unsigned) {
                if (bits_in == 64) {
                    asm volatile("cvtsi2ssq %1, %0" : "=x"(f) : "r"(sval) : "memory");
                } else {
                    int32_t s32 = static_cast<int32_t>(sval);
                    asm volatile("cvtsi2ssl %1, %0" : "=x"(f) : "r"(s32) : "memory");
                }
            } else if (bits_in <= 32) {
                int64_t s64 = static_cast<int64_t>(uval);
                asm volatile("cvtsi2ssq %1, %0" : "=x"(f) : "r"(s64) : "memory");
            } else if ((uval & (1ull << 63)) == 0ull) {
                int64_t s64 = static_cast<int64_t>(uval);
                asm volatile("cvtsi2ssq %1, %0" : "=x"(f) : "r"(s64) : "memory");
            } else {
                int64_t half_s = static_cast<int64_t>((uval >> 1) | (uval & 1ull));
                asm volatile("cvtsi2ssq %1, %0\n\taddss %0, %0" : "=x"(f) : "r"(half_s) : "memory");
            }
            m = _mm_getcsr();
            _mm_setcsr(kMxcsrMaskAll);
            fpsr |= FoldMxcsrFlagsToFpsr(m);
            return F32ToBits(f);
        }
        // Fixed-point (fbits > 0): convert int -> F32 then scale by 2^-fbits (exact power of 2, never double-rounds unless underflow!)
        // For F32 with fbits <= 64, min non-zero magnitude is 2^-64 >> 2^-126 (NEVER subnormal in F32!).
        const uint32_t f_int = IntToFp<uint32_t>(raw, bits_in, 0, is_unsigned, fpcr, fpsr);
        return FpMul<uint32_t>(f_int, F32ToBits(std::ldexp(1.0f, -fbits)), fpcr, fpsr);
    } else {
        if (fbits == 0) {
            uint32_t m = 0;
            double d = 0.0;
            _mm_setcsr(FpcrToMxcsrNoFz(fpcr));
            if (!is_unsigned) {
                if (bits_in == 64) {
                    asm volatile("cvtsi2sdq %1, %0" : "=x"(d) : "r"(sval) : "memory");
                } else {
                    int32_t s32 = static_cast<int32_t>(sval);
                    asm volatile("cvtsi2sdl %1, %0" : "=x"(d) : "r"(s32) : "memory");
                }
            } else if (bits_in <= 32) {
                int64_t s64 = static_cast<int64_t>(uval);
                asm volatile("cvtsi2sdq %1, %0" : "=x"(d) : "r"(s64) : "memory");
            } else if ((uval & (1ull << 63)) == 0ull) {
                int64_t s64 = static_cast<int64_t>(uval);
                asm volatile("cvtsi2sdq %1, %0" : "=x"(d) : "r"(s64) : "memory");
            } else {
                int64_t half_s = static_cast<int64_t>((uval >> 1) | (uval & 1ull));
                asm volatile("cvtsi2sdq %1, %0\n\taddsd %0, %0" : "=x"(d) : "r"(half_s) : "memory");
            }
            m = _mm_getcsr();
            _mm_setcsr(kMxcsrMaskAll);
            fpsr |= FoldMxcsrFlagsToFpsr(m);
            return F64ToBits(d);
        }
        const uint64_t d_int = IntToFp<uint64_t>(raw, bits_in, 0, is_unsigned, fpcr, fpsr);
        return FpMul<uint64_t>(d_int, F64ToBits(std::ldexp(1.0, -fbits)), fpcr, fpsr);
    }
}

// Exact ARMv8-A FCVT between H / S / D (note: FCVT ignores FZ16 per ARMv8.2-FP16 spec, only uses FZ on S/D!)
inline uint32_t FpCvtHToS(uint16_t h, uint32_t fpcr, uint32_t& fpsr) {
    if (IsNaN(h)) {
        if (IsSNaN(h)) fpsr |= kFpsrIoc;
        if ((fpcr & kFpcrDn) != 0u) return Traits<uint32_t>::kDefaultNaN;
        const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
        const uint32_t frac = static_cast<uint32_t>(h & 0x03FFu) << 13;
        return sign | 0x7FC00000u | frac;
    }
    return F32ToBits(static_cast<float>(F16BitsToExactDouble(h)));
}

inline uint64_t FpCvtHToD(uint16_t h, uint32_t fpcr, uint32_t& fpsr) {
    if (IsNaN(h)) {
        if (IsSNaN(h)) fpsr |= kFpsrIoc;
        if ((fpcr & kFpcrDn) != 0u) return Traits<uint64_t>::kDefaultNaN;
        const uint64_t sign = static_cast<uint64_t>(h & 0x8000u) << 48;
        const uint64_t frac = static_cast<uint64_t>(h & 0x03FFu) << 42;
        return sign | 0x7FF8000000000000ull | frac;
    }
    return F64ToBits(F16BitsToExactDouble(h));
}

inline uint16_t FpCvtSToH(uint32_t s, uint32_t fpcr, uint32_t& fpsr) {
    s = FlushInput(s, fpcr, fpsr); // Uses FZ (not FZ16!)
    if (IsNaN(s)) {
        if (IsSNaN(s)) fpsr |= kFpsrIoc;
        if ((fpcr & kFpcrDn) != 0u) return Traits<uint16_t>::kDefaultNaN;
        const uint16_t sign = static_cast<uint16_t>((s >> 16) & 0x8000u);
        return static_cast<uint16_t>(sign | 0x7E00u | static_cast<uint16_t>((s >> 13) & 0x3FFu));
    }
    return RoundDoubleToF16(static_cast<double>(BitsToF32(s)), 0, fpcr, fpsr, /*use_fz16=*/false);
}

inline uint16_t FpCvtDToH(uint64_t d, uint32_t fpcr, uint32_t& fpsr) {
    d = FlushInput(d, fpcr, fpsr); // Uses FZ (not FZ16!)
    if (IsNaN(d)) {
        if (IsSNaN(d)) fpsr |= kFpsrIoc;
        if ((fpcr & kFpcrDn) != 0u) return Traits<uint16_t>::kDefaultNaN;
        const uint16_t sign = static_cast<uint16_t>((d >> 48) & 0x8000u);
        return static_cast<uint16_t>(sign | 0x7E00u | static_cast<uint16_t>((d >> 42) & 0x3FFu));
    }
    return RoundDoubleToF16(BitsToF64(d), 0, fpcr, fpsr, /*use_fz16=*/false);
}

inline uint64_t FpCvtSToD(uint32_t s, uint32_t fpcr, uint32_t& fpsr) {
    s = FlushInput(s, fpcr, fpsr);
    if (IsNaN(s)) {
        if (IsSNaN(s)) fpsr |= kFpsrIoc;
        if ((fpcr & kFpcrDn) != 0u) return Traits<uint64_t>::kDefaultNaN;
        const uint64_t sign = static_cast<uint64_t>(s & 0x80000000u) << 32;
        const uint64_t frac = static_cast<uint64_t>(s & 0x007FFFFFu) << 29;
        return sign | 0x7FF8000000000000ull | frac;
    }
    return F64ToBits(static_cast<double>(BitsToF32(s)));
}

inline uint32_t FpCvtDToS(uint64_t d, uint32_t fpcr, uint32_t& fpsr) {
    d = FlushInput(d, fpcr, fpsr);
    if (IsNaN(d)) {
        if (IsSNaN(d)) fpsr |= kFpsrIoc;
        if ((fpcr & kFpcrDn) != 0u) return Traits<uint32_t>::kDefaultNaN;
        const uint32_t sign = static_cast<uint32_t>((d >> 32) & 0x80000000u);
        const uint32_t frac = static_cast<uint32_t>((d >> 29) & 0x007FFFFFu);
        return sign | 0x7FC00000u | frac;
    }
    const double dv = BitsToF64(d);
    if (IsZero(d) || IsInf(d)) {
        return static_cast<uint32_t>((d >> 32) & 0x80000000u) | (IsInf(d) ? 0x7F800000u : 0u);
    }
    const bool fz = Traits<uint32_t>::UseFz(fpcr);
    const bool tiny_before = (std::fabs(dv) < static_cast<double>(BitsToF32(0x00800000u)));
    if (tiny_before && fz) {
        fpsr |= kFpsrUfc;
        return static_cast<uint32_t>((d >> 32) & 0x80000000u);
    }
    uint32_t m = 0;
    float f = 0.0f;
    _mm_setcsr(FpcrToMxcsrNoFz(fpcr));
    asm volatile("cvtsd2ss %1, %0" : "=x"(f) : "x"(dv) : "memory");
    m = _mm_getcsr();
    _mm_setcsr(kMxcsrMaskAll);
    const uint32_t res = F32ToBits(f);
    fpsr |= FoldMxcsrFlagsToFpsr(m);
    if (tiny_before && (m & 0x20u) != 0u) fpsr |= kFpsrUfc;
    return res;
}

inline uint32_t FpCvtDToSRoundOdd(uint64_t d, uint32_t fpcr, uint32_t& fpsr) {
    d = FlushInput(d, fpcr, fpsr);
    if (IsNaN(d)) {
        if (IsSNaN(d)) fpsr |= kFpsrIoc;
        if ((fpcr & kFpcrDn) != 0u) return Traits<uint32_t>::kDefaultNaN;
        const uint32_t sign = static_cast<uint32_t>((d >> 32) & 0x80000000u);
        const uint32_t frac = static_cast<uint32_t>((d >> 29) & 0x007FFFFFu);
        return sign | 0x7FC00000u | frac;
    }
    if (IsZero(d) || IsInf(d)) {
        return static_cast<uint32_t>((d >> 32) & 0x80000000u) | (IsInf(d) ? 0x7F800000u : 0u);
    }
    const double dv = BitsToF64(d);
    const uint32_t sign = static_cast<uint32_t>((d >> 32) & 0x80000000u);
    const bool tiny_before = (std::fabs(dv) < static_cast<double>(BitsToF32(0x00800000u)));
    if (tiny_before && Traits<uint32_t>::UseFz(fpcr)) {
        fpsr |= kFpsrUfc;
        return sign;
    }
    const float f = static_cast<float>(dv);
    if (static_cast<double>(f) == dv) return F32ToBits(f);
    fpsr |= kFpsrIxc;
    if (tiny_before) fpsr |= kFpsrUfc;
    uint32_t u = F32ToBits(f);
    if (std::isinf(f)) {
        fpsr |= kFpsrOfc;
        return sign | 0x7F7FFFFFu;
    }
    if (f == 0.0f) return sign | 0x00000001u;
    if ((u & 1u) == 0u) {
        u = (std::fabs(static_cast<double>(f)) > std::fabs(dv)) ? (u - 1u) : (u + 1u);
    }
    return u;
}

// Exact ARMv8-A FRECPE / FRSQRTE / FRECPX with full FPCR & FPSR support
template <typename U>
inline U FpRecpe(U u, uint32_t fpcr, uint32_t& fpsr) {
    u = FlushInput(u, fpcr, fpsr);
    if (IsNaN(u)) return ProcessNaN(u, fpcr, fpsr);
    constexpr int eb = Traits<U>::kExpBits;
    constexpr int fb = Traits<U>::kFracBits;
    constexpr uint64_t emax = (1ull << eb) - 1ull;
    constexpr int bias = Traits<U>::kBias;
    constexpr uint64_t fmask = (1ull << fb) - 1ull;
    const U sign = static_cast<U>(u & Traits<U>::kSignMask);
    const uint64_t exp = (static_cast<uint64_t>(u) >> fb) & emax;
    uint64_t frac = static_cast<uint64_t>(u) & fmask;
    if (exp == emax) return sign; // +/-Inf -> +/-0
    if (exp == 0ull && frac == 0ull) {
        fpsr |= kFpsrDzc;
        return static_cast<U>(sign | Traits<U>::kInf);
    }
    int e = 0;
    if (exp == 0ull) {
        e = 1 - bias;
        while ((frac & (1ull << fb)) == 0ull) { frac <<= 1; --e; }
        frac &= fmask;
    } else {
        e = static_cast<int>(exp) - bias;
    }
    const uint32_t a = 256u + static_cast<uint32_t>(frac >> (fb - 8));
    const uint32_t b = (1u << 19) / (a * 2u + 1u);
    const uint64_t est = static_cast<uint64_t>((b + 1u) >> 1);
    const int out_e = bias - 1 - e;
    if (out_e >= static_cast<int>(emax)) {
        fpsr |= kFpsrOfc | kFpsrIxc;
        return OverflowResult<U>(sign, fpcr);
    }
    if (out_e <= 0) {
        if (Traits<U>::UseFz(fpcr)) {
            fpsr |= kFpsrUfc;
            return sign;
        }
        if (out_e == 0) return static_cast<U>(sign | static_cast<U>(est << (fb - 9)));
        if (out_e == -1) return static_cast<U>(sign | static_cast<U>(est << (fb - 10)));
        fpsr |= kFpsrUfc | kFpsrIxc;
        return sign;
    }
    return static_cast<U>(sign | static_cast<U>(static_cast<uint64_t>(out_e) << fb) |
                          static_cast<U>((est & 0xFFull) << (fb - 8)));
}

template <typename U>
inline U FpRsqrte(U u, uint32_t fpcr, uint32_t& fpsr) {
    u = FlushInput(u, fpcr, fpsr);
    if (IsNaN(u)) return ProcessNaN(u, fpcr, fpsr);
    constexpr int eb = Traits<U>::kExpBits;
    constexpr int fb = Traits<U>::kFracBits;
    constexpr uint64_t emax = (1ull << eb) - 1ull;
    constexpr int bias = Traits<U>::kBias;
    constexpr uint64_t fmask = (1ull << fb) - 1ull;
    const U sign = static_cast<U>(u & Traits<U>::kSignMask);
    const uint64_t exp = (static_cast<uint64_t>(u) >> fb) & emax;
    uint64_t frac = static_cast<uint64_t>(u) & fmask;
    if (exp == 0ull && frac == 0ull) {
        fpsr |= kFpsrDzc;
        return static_cast<U>(sign | Traits<U>::kInf);
    }
    if (sign != 0) {
        fpsr |= kFpsrIoc;
        return Traits<U>::kDefaultNaN;
    }
    if (exp == emax) return 0; // +Inf -> +0
    int e = 0;
    if (exp == 0ull) {
        e = 1 - bias;
        while ((frac & (1ull << fb)) == 0ull) { frac <<= 1; --e; }
        frac &= fmask;
    } else {
        e = static_cast<int>(exp) - bias;
    }
    uint32_t a = 0;
    int out_e = 0;
    if ((e & 1) == 0) {
        a = 128u + static_cast<uint32_t>(frac >> (fb - 7));
        out_e = bias - 1 - (e >> 1);
    } else {
        a = 256u + static_cast<uint32_t>(frac >> (fb - 8));
        out_e = bias - ((e + 1) >> 1);
    }
    const uint64_t a2 = (a < 256u) ? (uint64_t{a} * 2ull + 1ull) : (uint64_t{a | 1u} * 2ull);
    uint64_t b = static_cast<uint64_t>(std::sqrt(static_cast<double>((1ull << 28) - 1ull) / static_cast<double>(a2)));
    while (a2 * (b + 1ull) * (b + 1ull) < (1ull << 28)) ++b;
    while (a2 * b * b >= (1ull << 28)) --b;
    const uint64_t r = (b + 1ull) >> 1;
    return static_cast<U>((static_cast<uint64_t>(out_e) << fb) | ((r & 0xFFull) << (fb - 8)));
}

template <typename U>
inline U FpRecpx(U u, uint32_t fpcr, uint32_t& fpsr) {
    u = FlushInput(u, fpcr, fpsr);
    if (IsNaN(u)) return ProcessNaN(u, fpcr, fpsr);
    constexpr int eb = Traits<U>::kExpBits;
    constexpr int fb = Traits<U>::kFracBits;
    constexpr uint64_t emax = (1ull << eb) - 1ull;
    const U sign = static_cast<U>(u & Traits<U>::kSignMask);
    const uint64_t exp = (static_cast<uint64_t>(u) >> fb) & emax;
    if (exp == emax) return sign; // +/-Inf -> +/-0
    const uint64_t new_exp = (exp == 0ull) ? (emax - 1ull) : (emax - exp);
    return static_cast<U>(sign | static_cast<U>(new_exp << fb));
}

} // namespace mariachii::cpu::fp_exact
