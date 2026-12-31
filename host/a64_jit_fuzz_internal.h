// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only


#pragma once

#include "cpu/a64_fp_exact.h"
#include "cpu/a64_jit.h"
#include "cpu/cpu_state.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <sys/mman.h>
#include <vector>


namespace mariachii::a64_fuzz {

using mariachii::cpu::A64Jit;
using mariachii::cpu::CpuState;
using mariachii::cpu::HaltReason;
namespace fp_exact = mariachii::cpu::fp_exact;

constexpr uint64_t kGuestBase = 0x10000000ull;
constexpr uint64_t kMemBase = kGuestBase + 0x00100000ull;
constexpr size_t kMemBytes = 4096u;
constexpr uint64_t kMemMid = kMemBase + 2048ull;
constexpr uint64_t kCodeBase = kGuestBase + 0x00200000ull;
constexpr uint64_t kCodeLimit = kGuestBase + 0x00F00000ull;
constexpr uint32_t kSvcEnd = 0xD4000001u; // svc #0

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed ? seed : 0x9E3779B97F4A7C15ull) {}
    uint64_t Next64() {
        uint64_t z = (s += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }
    uint32_t Next32() { return static_cast<uint32_t>(Next64()); }
    uint32_t Range(uint32_t n) { return n ? (Next32() % n) : 0u; }
    bool Coin() { return (Next64() & 1ull) != 0ull; }
};

// Nasty integer, shift, and floating-point edge-case pools.
constexpr uint64_t kEdgeInt64[] = {
    0ull, 1ull, 2ull, 3ull, 7ull, 15ull, 31ull, 32ull, 33ull, 63ull, 64ull, 65ull,
    0x7FFFFFFFull, 0x80000000ull, 0xFFFFFFFFull, 0x100000000ull,
    0x7FFFFFFFFFFFFFFFull, 0x8000000000000000ull, 0xFFFFFFFFFFFFFFFFull,
    0xFFFFFFFFFFFFFFFEull, 0xFFFFFFFF80000000ull, 0xFFFFFFFF7FFFFFFFull,
    0x0000000100000000ull, 0xDEADBEEF00000000ull, 0xDEADBEEF7FFFFFFFull,
    0xDEADBEEF80000000ull, 0xDEADBEEFFFFFFFFFull, 0x0123456789ABCDEFull,
    0x5555555555555555ull, 0xAAAAAAAAAAAAAAAAull, 0x00FF00FF00FF00FFull,
    0x8000000180000001ull,
};

constexpr uint16_t kEdgeF16[] = {
    0x0000u, // +0.0
    0x8000u, // -0.0
    0x0001u, // smallest +subnormal
    0x8001u, // smallest -subnormal
    0x0200u, // 2^-15 (+subnormal)
    0x8200u, // -2^-15
    0x03FFu, // largest +subnormal
    0x83FFu, // largest -subnormal
    0x0400u, // min +normal (2^-14)
    0x8400u, // min -normal
    0x3800u, // +0.5
    0xB800u, // -0.5
    0x3BFFu, // 1.0 - 2^-11 (tinyness test with 0x0400)
    0x3C00u, // +1.0
    0xBC00u, // -1.0
    0x3E00u, // +1.5
    0xBE00u, // -1.5
    0x4000u, // +2.0
    0x4100u, // +2.5
    0xC100u, // -2.5
    0x7BFFu, // +65504 (max finite)
    0xFBFFu, // -65504
    0x7C00u, // +Inf
    0xFC00u, // -Inf
    0x7E00u, // +qNaN (default)
    0x7E05u, // +qNaN payload
    0xFE01u, // -qNaN payload
    0x7D01u, // +sNaN payload
    0xFD00u, // -sNaN payload
};

constexpr uint32_t kEdgeF32[] = {
    0x00000000u, // +0.0
    0x80000000u, // -0.0
    0x3F800000u, // +1.0
    0xBF800000u, // -1.0
    0x3F7FFFFFu, // 1.0 - 2^-24 (before-rounding tinyness with FLT_MIN)
    0xBF7FFFFFu, // -(1.0 - 2^-24)
    0x3F000000u, // +0.5
    0xBF000000u, // -0.5
    0x3FC00000u, // +1.5
    0xBFC00000u, // -1.5
    0x40200000u, // +2.5
    0xC0200000u, // -2.5
    0x00000001u, // smallest +subnormal
    0x80000001u, // smallest -subnormal
    0x007FFFFFu, // largest +subnormal
    0x00800000u, // smallest +normal (FLT_MIN)
    0x7F7FFFFFu, // FLT_MAX
    0xFF7FFFFFu, // -FLT_MAX
    0x7F800000u, // +Inf
    0xFF800000u, // -Inf
    0x7FC00000u, // +qNaN
    0xFFC00001u, // -qNaN payload
    0x7FA00001u, // +sNaN payload
    0xFFA00000u, // -sNaN payload
    0x4F000000u, // 2^31
    0xCF000000u, // -2^31
    0x4F800000u, // 2^32
    0x5F000000u, // 2^63
    0xDF000000u, // -2^63
};

constexpr uint64_t kEdgeF64[] = {
    0x0000000000000000ull, // +0.0
    0x8000000000000000ull, // -0.0
    0x3FF0000000000000ull, // +1.0
    0xBFF0000000000000ull, // -1.0
    0x3FEFFFFFFFFFFFFFull, // 1.0 - 2^-53 (before-rounding tinyness with DBL_MIN)
    0xBFEFFFFFFFFFFFFFull, // -(1.0 - 2^-53)
    0x3FE0000000000000ull, // +0.5
    0xBFE0000000000000ull, // -0.5
    0x3FF8000000000000ull, // +1.5
    0xBFF8000000000000ull, // -1.5
    0x4004000000000000ull, // +2.5
    0xC004000000000000ull, // -2.5
    0x0000000000000001ull, // +subnormal
    0x8000000000000001ull, // -subnormal
    0x0010000000000000ull, // smallest +normal (DBL_MIN)
    0x7FEFFFFFFFFFFFFFull, // DBL_MAX
    0xFFEFFFFFFFFFFFFFull, // -DBL_MAX
    0x7FF0000000000000ull, // +Inf
    0xFFF0000000000000ull, // -Inf
    0x7FF8000000000000ull, // +qNaN
    0xFFF8000000000005ull, // -qNaN payload
    0x7FF4000000000001ull, // +sNaN payload
    0xFFF4000000000000ull, // -sNaN payload
    0x41E0000000000000ull, // 2^31
    0xC1E0000000000000ull, // -2^31
    0x43E0000000000000ull, // 2^63
    0xC3E0000000000000ull, // -2^63
    0x43F0000000000000ull, // 2^64
};

// Mix of pinned (X0..X3, X8, X19, X29) and unpinned (X4..X7, X9..X15, X20..X27, X30) regs.
// Reserve X28 as the fixed guest memory base pointer (kMemMid) so memory ops are always in-bounds!
constexpr uint32_t kBaseReg = 28u;
constexpr uint32_t kGprPool[] = {
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 19, 20, 21, 22, 27, 29, 30
};
// Mix of pinned (V0..V9) and unpinned (V10..V31) SIMD/FP regs.
constexpr uint32_t kVecPool[] = {
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 15, 16, 20, 25, 31
};

inline uint32_t PickGpr(Rng& rng, bool allow_xzr = false) {
    if (allow_xzr && rng.Range(10) == 0) return 31u;
    return kGprPool[rng.Range(static_cast<uint32_t>(std::size(kGprPool)))];
}

inline uint32_t PickNonBaseNonLrGpr(Rng& rng) {
    for (;;) {
        const uint32_t r = PickGpr(rng, false);
        if (r != kBaseReg && r != 30u) return r;
    }
}

inline uint32_t PickVec(Rng& rng) {
    return kVecPool[rng.Range(static_cast<uint32_t>(std::size(kVecPool)))];
}

inline uint32_t PickFpcr(Rng& rng) {
    const uint32_t rmode = rng.Range(4u) << 22;
    const uint32_t fz = rng.Coin() ? fp_exact::kFpcrFz : 0u;
    const uint32_t dn = rng.Coin() ? fp_exact::kFpcrDn : 0u;
    const uint32_t fz16 = rng.Coin() ? fp_exact::kFpcrFz16 : 0u;
    return rmode | fz | dn | fz16;
}

// ---------- Clean-Room ARMv8-A Reference Oracle ----------

struct RefState {
    uint64_t x[31]{};
    uint64_t sp = 0;
    uint32_t nzcv = 0;
    uint32_t fpcr = 0;
    uint32_t fpsr = 0;
    uint64_t v[32][2]{};
    uint64_t excl_addr = 0;
    uint64_t excl_val = 0;
    uint64_t excl_val_hi = 0;
    bool excl_valid = false;
    uint8_t mem[kMemBytes]{};

    uint64_t ReadX(uint32_t r) const { return (r == 31u) ? 0ull : x[r]; }
    uint64_t ReadXOrSp(uint32_t r) const { return (r == 31u) ? sp : x[r]; }
    void WriteX(uint32_t r, uint64_t val, bool is64) {
        if (r == 31u) return;
        x[r] = is64 ? val : static_cast<uint32_t>(val);
    }
    void WriteXOrSp(uint32_t r, uint64_t val, bool is64) {
        const uint64_t masked = is64 ? val : static_cast<uint32_t>(val);
        if (r == 31u) sp = masked;
        else x[r] = masked;
    }
};

inline int64_t SExt(uint64_t v, unsigned bits) {
    const unsigned sh = 64u - bits;
    return static_cast<int64_t>(v << sh) >> sh;
}

inline uint64_t MaskBits(unsigned bits) {
    return (bits >= 64u) ? ~0ull : ((1ull << bits) - 1ull);
}

inline uint64_t RorN(uint64_t v, unsigned rot, unsigned width) {
    rot &= (width - 1u);
    v &= MaskBits(width);
    if (rot == 0u) return v;
    return ((v >> rot) | (v << (width - rot))) & MaskBits(width);
}

inline bool EvalCond(uint32_t nzcv, uint32_t cond) {
    const bool n = (nzcv >> 31) & 1u;
    const bool z = (nzcv >> 30) & 1u;
    const bool c = (nzcv >> 29) & 1u;
    const bool v = (nzcv >> 28) & 1u;
    bool res = false;
    switch (cond >> 1) {
    case 0: res = z; break;
    case 1: res = c; break;
    case 2: res = n; break;
    case 3: res = v; break;
    case 4: res = c && !z; break;
    case 5: res = (n == v); break;
    case 6: res = (n == v) && !z; break;
    case 7: res = true; break;
    }
    if ((cond & 1u) && (cond != 15u)) res = !res;
    return res;
}

inline uint64_t AddWithCarry(uint64_t a, uint64_t b, uint32_t carry_in, bool is64, uint32_t& out_nzcv) {
    const unsigned w = is64 ? 64u : 32u;
    const uint64_t mask = MaskBits(w);
    const uint64_t ua = a & mask;
    const uint64_t ub = b & mask;
    const unsigned __int128 ures = static_cast<unsigned __int128>(ua) + ub + carry_in;
    const __int128 sres = static_cast<__int128>(SExt(ua, w)) + SExt(ub, w) + carry_in;
    const uint64_t res = static_cast<uint64_t>(ures) & mask;
    const uint32_t n = static_cast<uint32_t>((res >> (w - 1u)) & 1u);
    const uint32_t z = (res == 0ull) ? 1u : 0u;
    const uint32_t c = (static_cast<unsigned __int128>(res) != ures) ? 1u : 0u;
    const uint32_t v = (static_cast<__int128>(SExt(res, w)) != sres) ? 1u : 0u;
    out_nzcv = (n << 31) | (z << 30) | (c << 29) | (v << 28);
    return res;
}

inline uint64_t ShiftReg(uint64_t v, uint32_t stype, uint32_t amt, bool is64) {
    const unsigned w = is64 ? 64u : 32u;
    v &= MaskBits(w);
    if (amt == 0u) return v;
    if (amt >= w) {
        if (stype == 2u) return ((v >> (w - 1u)) & 1u) ? MaskBits(w) : 0ull;
        if (stype == 3u) return RorN(v, amt, w);
        return 0ull;
    }
    switch (stype) {
    case 0: return (v << amt) & MaskBits(w);
    case 1: return v >> amt;
    case 2: return static_cast<uint64_t>(SExt(v, w) >> amt) & MaskBits(w);
    default: return RorN(v, amt, w);
    }
}

inline uint64_t ExtendReg(uint64_t v, uint32_t opt, uint32_t sh, bool is64) {
    uint64_t ext = 0;
    switch (opt) {
    case 0: ext = static_cast<uint8_t>(v); break;
    case 1: ext = static_cast<uint16_t>(v); break;
    case 2: ext = static_cast<uint32_t>(v); break;
    case 3: ext = v; break;
    case 4: ext = static_cast<uint64_t>(static_cast<int64_t>(static_cast<int8_t>(v))); break;
    case 5: ext = static_cast<uint64_t>(static_cast<int64_t>(static_cast<int16_t>(v))); break;
    case 6: ext = static_cast<uint64_t>(static_cast<int64_t>(static_cast<int32_t>(v))); break;
    default: ext = v; break;
    }
    const uint64_t shifted = ext << sh;
    return is64 ? shifted : static_cast<uint32_t>(shifted);
}

inline bool DecodeBitMasks(uint32_t n, uint32_t imms, uint32_t immr, bool is64,
                           uint64_t& wmask, uint64_t& tmask) {
    const uint32_t comb = (n << 6) | ((~imms) & 0x3Fu);
    if (comb == 0u) return false;
    const uint32_t len = 31u - static_cast<uint32_t>(__builtin_clz(comb));
    if (len < 1u) return false;
    const uint32_t esize = 1u << len;
    if (!is64 && esize > 32u) return false;
    const uint32_t levels = esize - 1u;
    const uint32_t s = imms & levels;
    const uint32_t r = immr & levels;
    const uint32_t diff = (s - r) & levels;
    const uint64_t welem = MaskBits(s + 1u);
    const uint64_t telem = MaskBits(diff + 1u);
    const uint64_t wrot = RorN(welem, r, esize);
    const unsigned reg_w = is64 ? 64u : 32u;
    wmask = 0;
    tmask = 0;
    for (unsigned pos = 0; pos < reg_w; pos += esize) {
        wmask |= (wrot << pos);
        tmask |= (telem << pos);
    }
    return true;
}

template <typename T>
inline T BitsTo(uint64_t u) {
    T out{};
    std::memcpy(&out, &u, sizeof(T));
    return out;
}
template <typename T>
inline uint64_t ToBits(T v) {
    uint64_t u = 0;
    std::memcpy(&u, &v, sizeof(T));
    return u;
}

inline uint16_t CanonF16(uint16_t u) {
    return fp_exact::IsNaN(u) ? 0x7E00u : u;
}
inline uint32_t CanonF32(uint32_t u) {
    float f = BitsTo<float>(u);
    return std::isnan(f) ? 0x7FC00000u : u;
}
inline uint64_t CanonF64(uint64_t u) {
    double d = BitsTo<double>(u);
    return std::isnan(d) ? 0x7FF8000000000000ull : u;
}

inline uint32_t ArmFMinMaxBits32(uint32_t ua, uint32_t ub, bool is_max, bool is_nm) {
    auto is_nan = [](uint32_t u) { return (u & 0x7FFFFFFFu) > 0x7F800000u; };
    auto is_snan = [&](uint32_t u) { return is_nan(u) && ((u & 0x00400000u) == 0u); };
    const bool na = is_nan(ua), nb = is_nan(ub);
    if (na || nb) {
        if (is_nm) {
            if (is_snan(ua)) return ua | 0x00400000u;
            if (is_snan(ub)) return ub | 0x00400000u;
            if (na && nb) return ua;
            return na ? ub : ua;
        }
        if (is_snan(ua)) return ua | 0x00400000u;
        if (is_snan(ub)) return ub | 0x00400000u;
        return na ? ua : ub;
    }
    const float a = BitsTo<float>(ua), b = BitsTo<float>(ub);
    if (a == 0.0f && b == 0.0f) {
        const bool sa = (ua >> 31) != 0u, sb = (ub >> 31) != 0u;
        return is_max ? ((!sa || !sb) ? 0x00000000u : 0x80000000u)
                      : ((sa || sb) ? 0x80000000u : 0x00000000u);
    }
    return is_max ? (a > b ? ua : ub) : (a < b ? ua : ub);
}

inline uint64_t ArmFMinMaxBits64(uint64_t ua, uint64_t ub, bool is_max, bool is_nm) {
    auto is_nan = [](uint64_t u) { return (u & 0x7FFFFFFFFFFFFFFFull) > 0x7FF0000000000000ull; };
    auto is_snan = [&](uint64_t u) { return is_nan(u) && ((u & 0x0008000000000000ull) == 0ull); };
    const bool na = is_nan(ua), nb = is_nan(ub);
    if (na || nb) {
        if (is_nm) {
            if (is_snan(ua)) return ua | 0x0008000000000000ull;
            if (is_snan(ub)) return ub | 0x0008000000000000ull;
            if (na && nb) return ua;
            return na ? ub : ua;
        }
        if (is_snan(ua)) return ua | 0x0008000000000000ull;
        if (is_snan(ub)) return ub | 0x0008000000000000ull;
        return na ? ua : ub;
    }
    const double a = BitsTo<double>(ua), b = BitsTo<double>(ub);
    if (a == 0.0 && b == 0.0) {
        const bool sa = (ua >> 63) != 0u, sb = (ub >> 63) != 0u;
        return is_max ? ((!sa || !sb) ? 0x0000000000000000ull : 0x8000000000000000ull)
                      : ((sa || sb) ? 0x8000000000000000ull : 0x0000000000000000ull);
    }
    return is_max ? (a > b ? ua : ub) : (a < b ? ua : ub);
}

inline double ArmRound(double v, int mode) {
    switch (mode) {
    case 0: return std::nearbyint(v); // N: ties to even
    case 1: return std::ceil(v);      // P: +inf
    case 2: return std::floor(v);     // M: -inf
    case 3: return std::trunc(v);     // Z: zero
    default: return std::round(v);    // A: ties away
    }
}

inline uint64_t ArmFToInt(double v, int mode, bool is_u, bool is64) {
    if (std::isnan(v)) return 0ull;
    const double r = ArmRound(v, mode);
    if (is_u) {
        if (r <= 0.0) return 0ull;
        const double lim = is64 ? 18446744073709551616.0 : 4294967296.0;
        if (r >= lim) return is64 ? ~0ull : 0xFFFFFFFFull;
        return static_cast<uint64_t>(r);
    }
    const double lim = is64 ? 9223372036854775808.0 : 2147483648.0;
    if (r >= lim) return is64 ? 0x7FFFFFFFFFFFFFFFull : 0x7FFFFFFFull;
    if (r < -lim) return is64 ? 0x8000000000000000ull : 0x80000000ull;
    const int64_t i = static_cast<int64_t>(r);
    return is64 ? static_cast<uint64_t>(i) : static_cast<uint64_t>(static_cast<uint32_t>(static_cast<int32_t>(i)));
}

inline int ArmSimdFcvtMode(uint32_t opc, bool sz_hi) {
    if (opc == 0x1Au) return sz_hi ? 1 : 0;
    if (opc == 0x1Bu) return sz_hi ? 3 : 2;
    if (opc == 0x1Cu && !sz_hi) return 4;
    return -1;
}

inline int ArmSimdFrintMode(uint32_t opc, bool u, bool sz_hi) {
    if (opc == 0x18u && !u) return sz_hi ? 1 : 0;
    if (opc == 0x19u && !u) return sz_hi ? 3 : 2;
    if (opc == 0x18u && u && !sz_hi) return 4;
    if (opc == 0x19u && u) return sz_hi ? 5 : 6; // sz_hi=1: FRINTI, sz_hi=0: FRINTX
    return -1;
}

inline bool MemRead(const RefState& st, uint64_t addr, void* dst, size_t n) {
    if (addr < kMemBase || addr + n > kMemBase + kMemBytes || addr + n < addr) return false;
    std::memcpy(dst, st.mem + (addr - kMemBase), n);
    return true;
}
inline bool MemWrite(RefState& st, uint64_t addr, const void* src, size_t n) {
    if (addr < kMemBase || addr + n > kMemBase + kMemBytes || addr + n < addr) return false;
    std::memcpy(st.mem + (addr - kMemBase), src, n);
    return true;
}

// Steps ONE instruction in the clean-room ARMv8-A oracle.
// Returns relative PC advance in instruction words (normally 1; branch target delta on taken branch;
// ok=false if unsupported or out-of-bounds).
struct StepResult {
    bool ok = false;
    int32_t pc_delta_insns = 1;
    // nan_out_kind (Fast mode only): 0=none, 1=S, 2=D, 3=VS, 4=VD, 5=H, 6=VH
    uint8_t nan_out_kind = 0;
    uint32_t v_rd = 32u;      // destination V reg written (32 = none)
    uint32_t v_rd2 = 32u;     // second destination V reg (LDP)
    uint32_t v_copy_src = 32u; // if FMOV/FABS/FNEG/FCSEL copied a V reg, propagate NaN taint
    bool copy_is_d = false;
    bool reads_d_regs = false;
    uint32_t d_read_mask = 0u;     // bitmask of V regs read as 64-bit D float
    uint32_t raw_v_read_mask = 0u; // bitmask of V regs read as raw bytes/int (non-FP)
};


enum class FamilyFilter {
    All, Alu, Bitfield, MulDiv, Cond, Mem, Atomic, Fp, Neon, Fusion, Fp16, Branch
};


StepResult StepOracle(RefState& st, uint32_t insn, uint64_t cur_pc, uint64_t code_va,
                      size_t seq_len, bool exact_fp);

uint32_t GenAlu(Rng& rng);
uint32_t GenBitfield(Rng& rng);
uint32_t GenMulDiv(Rng& rng);
uint32_t GenCond(Rng& rng);
uint32_t GenMem(Rng& rng, std::vector<uint32_t>& seq);
void GenAtomicSeq(Rng& rng, std::vector<uint32_t>& seq);
uint32_t GenFp(Rng& rng, bool exact_fp);
uint32_t GenFp16(Rng& rng);
uint32_t GenNeon(Rng& rng);
void GenFusionSeq(Rng& rng, std::vector<uint32_t>& seq, bool exact_fp);
uint32_t EncodeAdr(uint32_t rd, int32_t byte_off);
uint32_t GenCalleeSafeAlu(Rng& rng, uint32_t forbid_reg);
void GenBranch(Rng& rng, std::vector<uint32_t>& seq);
void InitEdgeState(Rng& rng, RefState& st, bool exact_fp, FamilyFilter fam);

} // namespace mariachii::a64_fuzz
