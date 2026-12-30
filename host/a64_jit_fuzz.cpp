// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

// Deterministic host A64 -> x86-64 differential JIT fuzzer (`mariachii-a64-fuzz`).
// Generates random single- and multi-instruction ARMv8-A sequences across ALU, bitfield,
// multiply/divide, conditional/fused-branch, indirect-branch, memory (aligned/unaligned/
// pre/post/pair), exclusive/LSE atomics, scalar FP/FMA/FP16/convert, and NEON AdvSIMD
// families, executes them through Mariachii's A64Jit (in both Fast and FPCR-Exact modes,
// with and without dirty-page tracking, across bounded multi-slice runs), compares full
// architectural state (X0..X30, SP, NZCV, FPCR, FPSR, V0..V31, and 4 KiB guest memory)
// against an independent clean-room ARMv8-A oracle, and auto-shrinks any failure.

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

namespace {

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

uint32_t PickGpr(Rng& rng, bool allow_xzr = false) {
    if (allow_xzr && rng.Range(10) == 0) return 31u;
    return kGprPool[rng.Range(static_cast<uint32_t>(std::size(kGprPool)))];
}

uint32_t PickNonBaseNonLrGpr(Rng& rng) {
    for (;;) {
        const uint32_t r = PickGpr(rng, false);
        if (r != kBaseReg && r != 30u) return r;
    }
}

uint32_t PickVec(Rng& rng) {
    return kVecPool[rng.Range(static_cast<uint32_t>(std::size(kVecPool)))];
}

uint32_t PickFpcr(Rng& rng) {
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

StepResult StepOracle(RefState& st, uint32_t insn, uint64_t cur_pc, uint64_t code_va,
                      size_t seq_len, bool exact_fp) {
    StepResult sr{};
    sr.ok = true;
    sr.pc_delta_insns = 1;

    // 0. System Hints / CLREX / MRS / MSR (FPCR, FPSR, NZCV, CTR_EL0)
    if ((insn & 0xFFFFF01Fu) == 0xD503301Fu) {
        const uint32_t opc = (insn >> 5) & 7u;
        if (opc == 2u) { // CLREX
            st.excl_valid = false;
            return sr;
        }
        if (opc == 4u || opc == 5u || opc == 6u) { // DSB / DMB / ISB
            return sr;
        }
    }
    if ((insn & 0xFFF00000u) == 0xD5300000u) { // MRS
        const uint32_t rt = insn & 31u;
        const uint32_t sysreg = (insn >> 5) & 0xFFFFu;
        if (sysreg == 0xDA10u) { st.WriteX(rt, st.nzcv, true); return sr; }
        if (sysreg == 0xDA20u) { st.WriteX(rt, st.fpcr, true); return sr; }
        if (sysreg == 0xDA21u) { st.WriteX(rt, st.fpsr, true); return sr; }
        if (sysreg == 0xD801u) { st.WriteX(rt, 0x9444C004ull, true); return sr; }
        sr.ok = false;
        return sr;
    }
    if ((insn & 0xFFF00000u) == 0xD5100000u) { // MSR
        const uint32_t rt = insn & 31u;
        const uint32_t sysreg = (insn >> 5) & 0xFFFFu;
        if (sysreg == 0xDA10u) {
            st.nzcv = static_cast<uint32_t>(st.ReadX(rt)) & 0xF0000000u;
            return sr;
        }
        if (sysreg == 0xDA20u) {
            st.fpcr = static_cast<uint32_t>(st.ReadX(rt)) & fp_exact::kFpcrWriteMask;
            return sr;
        }
        if (sysreg == 0xDA21u) {
            st.fpsr = static_cast<uint32_t>(st.ReadX(rt)) & fp_exact::kFpsrWriteMask;
            return sr;
        }
        sr.ok = false;
        return sr;
    }

    // 1. Branches (B.cond, CBZ/CBNZ, TBZ/TBNZ, B, BL, BR, BLR, RET) & ADR/ADRP
    if ((insn & 0xFF000010u) == 0x54000000u) { // B.cond
        const uint32_t cond = insn & 0xFu;
        const int32_t imm19 = static_cast<int32_t>(SExt((insn >> 5) & 0x7FFFFu, 19));
        sr.pc_delta_insns = EvalCond(st.nzcv, cond) ? imm19 : 1;
        return sr;
    }
    if ((insn & 0x7E000000u) == 0x34000000u) { // CBZ / CBNZ
        const bool is64 = (insn >> 31) != 0u;
        const bool is_nz = ((insn >> 24) & 1u) != 0u;
        const uint32_t rt = insn & 31u;
        const int32_t imm19 = static_cast<int32_t>(SExt((insn >> 5) & 0x7FFFFu, 19));
        const uint64_t val = is64 ? st.ReadX(rt) : static_cast<uint32_t>(st.ReadX(rt));
        sr.pc_delta_insns = ((val != 0ull) == is_nz) ? imm19 : 1;
        return sr;
    }
    if ((insn & 0x7E000000u) == 0x36000000u) { // TBZ / TBNZ
        const uint32_t bit = (((insn >> 31) & 1u) << 5) | ((insn >> 19) & 31u);
        const bool is_nz = ((insn >> 24) & 1u) != 0u;
        const uint32_t rt = insn & 31u;
        const int32_t imm14 = static_cast<int32_t>(SExt((insn >> 5) & 0x3FFFu, 14));
        const bool set = ((st.ReadX(rt) >> bit) & 1ull) != 0ull;
        sr.pc_delta_insns = (set == is_nz) ? imm14 : 1;
        return sr;
    }
    if ((insn & 0x7C000000u) == 0x14000000u) { // B / BL
        const bool is_bl = (insn >> 31) != 0u;
        if (is_bl) st.WriteX(30u, cur_pc + 4ull, true);
        sr.pc_delta_insns = static_cast<int32_t>(SExt(insn & 0x03FFFFFFu, 26));
        return sr;
    }
    if ((insn & 0xFFFFFC1Fu) == 0xD61F0000u || (insn & 0xFFFFFC1Fu) == 0xD63F0000u ||
        (insn & 0xFFFFFC1Fu) == 0xD65F0000u) { // BR / BLR / RET
        const bool is_blr = (insn & 0xFFFFFC1Fu) == 0xD63F0000u;
        const uint32_t rn = (insn >> 5) & 31u;
        const uint64_t target_pc = st.ReadX(rn);
        const uint64_t end_va = code_va + static_cast<uint64_t>(seq_len) * 4ull;
        if ((target_pc & 3ull) != 0ull || target_pc < code_va || target_pc > end_va) {
            sr.ok = false;
            return sr;
        }
        if (is_blr) st.WriteX(30u, cur_pc + 4ull, true);
        sr.pc_delta_insns = static_cast<int32_t>(
            (static_cast<int64_t>(target_pc) - static_cast<int64_t>(cur_pc)) / 4);
        return sr;
    }
    if ((insn & 0x1F000000u) == 0x10000000u) { // ADR / ADRP
        const bool is_adrp = (insn >> 31) != 0u;
        const uint32_t rd = insn & 31u;
        const uint64_t imm21 = (((insn >> 5) & 0x7FFFFu) << 2) | ((insn >> 29) & 3u);
        int64_t off = SExt(imm21, 21);
        uint64_t base = cur_pc;
        if (is_adrp) {
            base &= ~0xFFFull;
            off <<= 12;
        }
        st.WriteX(rd, base + static_cast<uint64_t>(off), true);
        return sr;
    }

    // 2. Add/Sub Immediate (0x11000000)
    if ((insn & 0x1F800000u) == 0x11000000u) {
        const bool is64 = (insn >> 31) != 0u;
        const bool sub = ((insn >> 30) & 1u) != 0u;
        const bool setf = ((insn >> 29) & 1u) != 0u;
        const uint32_t sh = ((insn >> 22) & 1u) ? 12u : 0u;
        const uint64_t imm = static_cast<uint64_t>((insn >> 10) & 0xFFFu) << sh;
        const uint32_t rn = (insn >> 5) & 31u;
        const uint32_t rd = insn & 31u;
        const uint64_t op1 = st.ReadXOrSp(rn);
        const uint64_t op2 = sub ? ~imm : imm;
        uint32_t nzcv = 0;
        const uint64_t res = AddWithCarry(op1, op2, sub ? 1u : 0u, is64, nzcv);
        if (setf) {
            st.nzcv = nzcv;
            st.WriteX(rd, res, is64);
        } else {
            st.WriteXOrSp(rd, res, is64);
        }
        return sr;
    }

    // 3. Logical Immediate (0x12000000)
    if ((insn & 0x1F800000u) == 0x12000000u) {
        const bool is64 = (insn >> 31) != 0u;
        const uint32_t opc = (insn >> 29) & 3u;
        const uint32_t n = (insn >> 22) & 1u;
        const uint32_t immr = (insn >> 16) & 0x3Fu;
        const uint32_t imms = (insn >> 10) & 0x3Fu;
        const uint32_t rn = (insn >> 5) & 31u;
        const uint32_t rd = insn & 31u;
        uint64_t wmask = 0, tmask = 0;
        if (!DecodeBitMasks(n, imms, immr, is64, wmask, tmask)) { sr.ok = false; return sr; }
        const uint64_t op1 = st.ReadX(rn) & (is64 ? ~0ull : 0xFFFFFFFFull);
        uint64_t res = 0;
        if (opc == 0u || opc == 3u) res = op1 & wmask;
        else if (opc == 1u) res = op1 | wmask;
        else res = op1 ^ wmask;
        if (opc == 3u) {
            const unsigned w = is64 ? 64u : 32u;
            st.nzcv = (static_cast<uint32_t>((res >> (w - 1u)) & 1u) << 31) | ((res == 0ull ? 1u : 0u) << 30);
            st.WriteX(rd, res, is64);
        } else {
            st.WriteXOrSp(rd, res, is64);
        }
        return sr;
    }

    // 4. Move Wide Immediate (MOVN/MOVZ/MOVK: 0x12800000)
    if ((insn & 0x1F800000u) == 0x12800000u) {
        const bool is64 = (insn >> 31) != 0u;
        const uint32_t opc = (insn >> 29) & 3u;
        const uint32_t hw = (insn >> 21) & 3u;
        const uint64_t imm16 = (insn >> 5) & 0xFFFFu;
        const uint32_t rd = insn & 31u;
        const uint32_t pos = hw * 16u;
        uint64_t res = 0;
        if (opc == 0u) res = ~(imm16 << pos);
        else if (opc == 2u) res = (imm16 << pos);
        else if (opc == 3u) res = (st.ReadX(rd) & ~(0xFFFFull << pos)) | (imm16 << pos);
        else { sr.ok = false; return sr; }
        st.WriteX(rd, res, is64);
        return sr;
    }

    // 5. Bitfield (SBFM/BFM/UBFM: 0x13000000)
    if ((insn & 0x1F800000u) == 0x13000000u) {
        const bool is64 = (insn >> 31) != 0u;
        const uint32_t opc = (insn >> 29) & 3u;
        const uint32_t n = (insn >> 22) & 1u;
        const uint32_t immr = (insn >> 16) & 0x3Fu;
        const uint32_t imms = (insn >> 10) & 0x3Fu;
        const uint32_t rn = (insn >> 5) & 31u;
        const uint32_t rd = insn & 31u;
        if (opc > 2u || n != (is64 ? 1u : 0u)) { sr.ok = false; return sr; }
        uint64_t wmask = 0, tmask = 0;
        if (!DecodeBitMasks(n, imms, immr, is64, wmask, tmask)) { sr.ok = false; return sr; }
        const unsigned w = is64 ? 64u : 32u;
        const uint64_t src = st.ReadX(rn) & MaskBits(w);
        const uint64_t dst = (opc == 1u) ? (st.ReadX(rd) & MaskBits(w)) : 0ull;
        const uint64_t bot = (dst & ~wmask) | (RorN(src, immr, w) & wmask);
        const uint64_t top = (opc == 1u) ? dst : ((opc == 0u && ((src >> imms) & 1ull)) ? MaskBits(w) : 0ull);
        const uint64_t res = (top & ~tmask) | (bot & tmask);
        st.WriteX(rd, res, is64);
        return sr;
    }

    // 6. Extract (EXTR: 0x13800000)
    if ((insn & 0x1FA00000u) == 0x13800000u) {
        const bool is64 = (insn >> 31) != 0u;
        const uint32_t rm = (insn >> 16) & 31u;
        const uint32_t imms = (insn >> 10) & 0x3Fu;
        const uint32_t rn = (insn >> 5) & 31u;
        const uint32_t rd = insn & 31u;
        const unsigned w = is64 ? 64u : 32u;
        const uint64_t lo = st.ReadX(rm) & MaskBits(w);
        const uint64_t hi = st.ReadX(rn) & MaskBits(w);
        const uint64_t res = (imms == 0u) ? lo : (((lo >> imms) | (hi << (w - imms))) & MaskBits(w));
        st.WriteX(rd, res, is64);
        return sr;
    }

    // 7. Logical Shifted Register (0x0A000000)
    if ((insn & 0x1F000000u) == 0x0A000000u) {
        const bool is64 = (insn >> 31) != 0u;
        const uint32_t opc = (insn >> 29) & 3u;
        const uint32_t stype = (insn >> 22) & 3u;
        const bool inv = ((insn >> 21) & 1u) != 0u;
        const uint32_t rm = (insn >> 16) & 31u;
        const uint32_t imm6 = (insn >> 10) & 0x3Fu;
        const uint32_t rn = (insn >> 5) & 31u;
        const uint32_t rd = insn & 31u;
        const unsigned w = is64 ? 64u : 32u;
        const uint64_t op1 = st.ReadX(rn) & MaskBits(w);
        uint64_t op2 = ShiftReg(st.ReadX(rm), stype, imm6, is64);
        if (inv) op2 = (~op2) & MaskBits(w);
        uint64_t res = 0;
        if (opc == 0u || opc == 3u) res = op1 & op2;
        else if (opc == 1u) res = op1 | op2;
        else res = op1 ^ op2;
        if (opc == 3u) {
            st.nzcv = (static_cast<uint32_t>((res >> (w - 1u)) & 1u) << 31) | ((res == 0ull ? 1u : 0u) << 30);
        }
        st.WriteX(rd, res, is64);
        return sr;
    }

    // 8. Add/Sub Shifted Register (0x0B000000, bit21==0) & Extended Register (bit21==1)
    if ((insn & 0x1F000000u) == 0x0B000000u) {
        const bool is64 = (insn >> 31) != 0u;
        const bool sub = ((insn >> 30) & 1u) != 0u;
        const bool setf = ((insn >> 29) & 1u) != 0u;
        const bool is_ext = ((insn >> 21) & 1u) != 0u;
        const uint32_t rm = (insn >> 16) & 31u;
        const uint32_t rn = (insn >> 5) & 31u;
        const uint32_t rd = insn & 31u;
        uint64_t op1 = is_ext ? st.ReadXOrSp(rn) : st.ReadX(rn);
        uint64_t op2 = 0;
        if (is_ext) {
            const uint32_t opt = (insn >> 13) & 7u;
            const uint32_t imm3 = (insn >> 10) & 7u;
            op2 = ExtendReg(st.ReadX(rm), opt, imm3, is64);
        } else {
            const uint32_t stype = (insn >> 22) & 3u;
            const uint32_t imm6 = (insn >> 10) & 0x3Fu;
            op2 = ShiftReg(st.ReadX(rm), stype, imm6, is64);
        }
        if (sub) op2 = ~op2;
        uint32_t nzcv = 0;
        const uint64_t res = AddWithCarry(op1, op2, sub ? 1u : 0u, is64, nzcv);
        if (setf) {
            st.nzcv = nzcv;
            st.WriteX(rd, res, is64);
        } else if (is_ext) {
            st.WriteXOrSp(rd, res, is64);
        } else {
            st.WriteX(rd, res, is64);
        }
        return sr;
    }

    // 9. ADC/ADCS/SBC/SBCS (0x1A000000)
    if ((insn & 0x1FE0FC00u) == 0x1A000000u) {
        const bool is64 = (insn >> 31) != 0u;
        const bool sub = ((insn >> 30) & 1u) != 0u;
        const bool setf = ((insn >> 29) & 1u) != 0u;
        const uint32_t rm = (insn >> 16) & 31u;
        const uint32_t rn = (insn >> 5) & 31u;
        const uint32_t rd = insn & 31u;
        const uint32_t carry = (st.nzcv >> 29) & 1u;
        const uint64_t op1 = st.ReadX(rn);
        const uint64_t op2 = sub ? ~st.ReadX(rm) : st.ReadX(rm);
        uint32_t nzcv = 0;
        const uint64_t res = AddWithCarry(op1, op2, carry, is64, nzcv);
        if (setf) st.nzcv = nzcv;
        st.WriteX(rd, res, is64);
        return sr;
    }

    // 10. CCMP / CCMN (reg & imm: 0x3A400000)
    if ((insn & 0x1FE00410u) == 0x1A400000u && ((insn >> 29) & 1u) == 1u) {
        const bool is64 = (insn >> 31) != 0u;
        const bool sub = ((insn >> 30) & 1u) != 0u;
        const bool is_imm = ((insn >> 11) & 1u) != 0u;
        const uint32_t rm_or_imm = (insn >> 16) & 31u;
        const uint32_t cond = (insn >> 12) & 15u;
        const uint32_t rn = (insn >> 5) & 31u;
        const uint32_t nzcv_imm = insn & 15u;
        if (EvalCond(st.nzcv, cond)) {
            const uint64_t op1 = st.ReadX(rn);
            const uint64_t rhs = is_imm ? static_cast<uint64_t>(rm_or_imm) : st.ReadX(rm_or_imm);
            uint32_t nzcv = 0;
            (void)AddWithCarry(op1, sub ? ~rhs : rhs, sub ? 1u : 0u, is64, nzcv);
            st.nzcv = nzcv;
        } else {
            st.nzcv = nzcv_imm << 28;
        }
        return sr;
    }

    // 11. Conditional Select (CSEL/CSINC/CSINV/CSNEG: 0x1A800000)
    if ((insn & 0x1FE00800u) == 0x1A800000u && ((insn >> 29) & 1u) == 0u) {
        const bool is64 = (insn >> 31) != 0u;
        const bool inv = ((insn >> 30) & 1u) != 0u;
        const uint32_t rm = (insn >> 16) & 31u;
        const uint32_t cond = (insn >> 12) & 15u;
        const bool inc = ((insn >> 10) & 1u) != 0u;
        const uint32_t rn = (insn >> 5) & 31u;
        const uint32_t rd = insn & 31u;
        uint64_t res = 0;
        if (EvalCond(st.nzcv, cond)) {
            res = st.ReadX(rn);
        } else {
            res = st.ReadX(rm);
            if (inv) res = ~res;
            if (inc) res = res + 1ull;
        }
        st.WriteX(rd, res, is64);
        return sr;
    }

    // 12. Data-Processing 2-source (UDIV/SDIV/LSLV/LSRV/ASRV/RORV: 0x1AC00000)
    if ((insn & 0x5FE00000u) == 0x1AC00000u) {
        const bool is64 = (insn >> 31) != 0u;
        const uint32_t rm = (insn >> 16) & 31u;
        const uint32_t op2 = (insn >> 10) & 0x3Fu;
        const uint32_t rn = (insn >> 5) & 31u;
        const uint32_t rd = insn & 31u;
        const unsigned w = is64 ? 64u : 32u;
        const uint64_t a = st.ReadX(rn) & MaskBits(w);
        const uint64_t b = st.ReadX(rm) & MaskBits(w);
        uint64_t res = 0;
        if (op2 == 2u) {
            res = (b == 0ull) ? 0ull : (a / b);
        } else if (op2 == 3u) {
            const int64_t sa = SExt(a, w), sb = SExt(b, w);
            if (sb == 0) res = 0ull;
            else if (is64 && sa == INT64_MIN && sb == -1) res = static_cast<uint64_t>(INT64_MIN);
            else if (!is64 && sa == INT32_MIN && sb == -1) res = static_cast<uint32_t>(INT32_MIN);
            else res = static_cast<uint64_t>(sa / sb);
        } else if (op2 >= 8u && op2 <= 11u) {
            const uint32_t sh = static_cast<uint32_t>(b) & (w - 1u);
            res = ShiftReg(a, op2 - 8u, sh, is64);
        } else {
            sr.ok = false;
            return sr;
        }
        st.WriteX(rd, res, is64);
        return sr;
    }

    // 13. Data-Processing 1-source (RBIT/REV16/REV32/REV/CLZ/CLS: 0x5AC00000)
    if ((insn & 0x5FE00000u) == 0x5AC00000u) {
        const bool is64 = (insn >> 31) != 0u;
        const uint32_t op = (insn >> 10) & 0x3Fu;
        const uint32_t rn = (insn >> 5) & 31u;
        const uint32_t rd = insn & 31u;
        const unsigned w = is64 ? 64u : 32u;
        const uint64_t a = st.ReadX(rn) & MaskBits(w);
        uint64_t res = 0;
        if (op == 0u) {
            for (unsigned i = 0; i < w; ++i)
                if ((a >> i) & 1ull) res |= (1ull << (w - 1u - i));
        } else if (op == 1u) {
            for (unsigned i = 0; i < w; i += 16u) {
                const uint64_t b0 = (a >> i) & 0xFFu;
                const uint64_t b1 = (a >> (i + 8u)) & 0xFFu;
                res |= (b0 << (i + 8u)) | (b1 << i);
            }
        } else if (op == 2u) {
            for (unsigned i = 0; i < w; i += 32u) {
                uint32_t v32 = static_cast<uint32_t>(a >> i);
                v32 = __builtin_bswap32(v32);
                res |= static_cast<uint64_t>(v32) << i;
            }
        } else if (op == 3u && is64) {
            res = __builtin_bswap64(a);
        } else if (op == 4u) {
            res = (a == 0ull) ? w : (is64 ? static_cast<uint64_t>(__builtin_clzll(a))
                                          : static_cast<uint64_t>(__builtin_clz(static_cast<uint32_t>(a))));
        } else if (op == 5u) {
            const uint64_t sign = (a >> (w - 1u)) & 1ull;
            uint32_t cnt = 0;
            for (int bit = static_cast<int>(w) - 2; bit >= 0; --bit) {
                if (((a >> bit) & 1ull) == sign) ++cnt;
                else break;
            }
            res = cnt;
        } else {
            sr.ok = false;
            return sr;
        }
        st.WriteX(rd, res, is64);
        return sr;
    }

    // 14. Data-Processing 3-source (MADD/MSUB/SMADDL/SMSUBL/UMADDL/UMSUBL/SMULH/UMULH: 0x1B000000)
    if ((insn & 0x1F000000u) == 0x1B000000u) {
        const bool is64 = (insn >> 31) != 0u;
        const uint32_t op31 = (insn >> 21) & 7u;
        const uint32_t rm = (insn >> 16) & 31u;
        const bool o0 = ((insn >> 15) & 1u) != 0u;
        const uint32_t ra = (insn >> 10) & 31u;
        const uint32_t rn = (insn >> 5) & 31u;
        const uint32_t rd = insn & 31u;
        if (op31 == 0u) {
            const uint64_t prod = st.ReadX(rn) * st.ReadX(rm);
            const uint64_t res = o0 ? (st.ReadX(ra) - prod) : (st.ReadX(ra) + prod);
            st.WriteX(rd, res, is64);
            return sr;
        }
        if (is64 && op31 == 1u) {
            const int64_t prod = static_cast<int64_t>(static_cast<int32_t>(st.ReadX(rn))) *
                                 static_cast<int64_t>(static_cast<int32_t>(st.ReadX(rm)));
            const uint64_t res = o0 ? (st.ReadX(ra) - static_cast<uint64_t>(prod))
                                    : (st.ReadX(ra) + static_cast<uint64_t>(prod));
            st.WriteX(rd, res, true);
            return sr;
        }
        if (is64 && op31 == 5u) {
            const uint64_t prod = static_cast<uint64_t>(static_cast<uint32_t>(st.ReadX(rn))) *
                                  static_cast<uint64_t>(static_cast<uint32_t>(st.ReadX(rm)));
            const uint64_t res = o0 ? (st.ReadX(ra) - prod) : (st.ReadX(ra) + prod);
            st.WriteX(rd, res, true);
            return sr;
        }
        if (is64 && op31 == 2u && !o0) {
            const __int128 prod = static_cast<__int128>(static_cast<int64_t>(st.ReadX(rn))) *
                                  static_cast<__int128>(static_cast<int64_t>(st.ReadX(rm)));
            st.WriteX(rd, static_cast<uint64_t>(prod >> 64), true);
            return sr;
        }
        if (is64 && op31 == 6u && !o0) {
            const unsigned __int128 prod = static_cast<unsigned __int128>(st.ReadX(rn)) *
                                           static_cast<unsigned __int128>(st.ReadX(rm));
            st.WriteX(rd, static_cast<uint64_t>(prod >> 64), true);
            return sr;
        }
        sr.ok = false;
        return sr;
    }

    // 15. Load/Store Pair (LDP/STP/LDPSW: 0x28000000)
    if ((insn & 0x3A000000u) == 0x28000000u) {
        const uint32_t opc = (insn >> 30) & 3u;
        const bool is_vec = ((insn >> 26) & 1u) != 0u;
        const uint32_t mode = (insn >> 23) & 3u;
        const bool is_load = ((insn >> 22) & 1u) != 0u;
        const int64_t imm7 = SExt((insn >> 15) & 0x7Fu, 7);
        const uint32_t rt2 = (insn >> 10) & 31u;
        const uint32_t rn = (insn >> 5) & 31u;
        const uint32_t rt = insn & 31u;
        const uint32_t elem_sz = is_vec ? (4u << opc) : ((opc == 2u) ? 8u : 4u);
        const int64_t off = imm7 * static_cast<int64_t>(elem_sz);
        const uint64_t base = st.ReadXOrSp(rn);
        const uint64_t addr = (mode == 1u) ? base : (base + static_cast<uint64_t>(off));
        if (is_load) {
            if (is_vec) {
                uint8_t b0[16]{}, b1[16]{};
                if (!MemRead(st, addr, b0, elem_sz) || !MemRead(st, addr + elem_sz, b1, elem_sz)) { sr.ok = false; return sr; }
                std::memset(st.v[rt], 0, 16);
                std::memcpy(st.v[rt], b0, elem_sz);
                std::memset(st.v[rt2], 0, 16);
                std::memcpy(st.v[rt2], b1, elem_sz);
                sr.v_rd = rt;
                sr.v_rd2 = rt2;
            } else {
                uint64_t v0 = 0, v1 = 0;
                if (!MemRead(st, addr, &v0, elem_sz) || !MemRead(st, addr + elem_sz, &v1, elem_sz)) { sr.ok = false; return sr; }
                if (opc == 1u) {
                    v0 = static_cast<uint64_t>(static_cast<int64_t>(static_cast<int32_t>(v0)));
                    v1 = static_cast<uint64_t>(static_cast<int64_t>(static_cast<int32_t>(v1)));
                    st.WriteX(rt, v0, true);
                    st.WriteX(rt2, v1, true);
                } else {
                    st.WriteX(rt, v0, opc == 2u);
                    st.WriteX(rt2, v1, opc == 2u);
                }
            }
        } else {
            if (is_vec) {
                sr.raw_v_read_mask = (1u << rt) | (1u << rt2);
                if (!MemWrite(st, addr, st.v[rt], elem_sz) || !MemWrite(st, addr + elem_sz, st.v[rt2], elem_sz)) { sr.ok = false; return sr; }
            } else {
                const uint64_t v0 = st.ReadX(rt), v1 = st.ReadX(rt2);
                if (!MemWrite(st, addr, &v0, elem_sz) || !MemWrite(st, addr + elem_sz, &v1, elem_sz)) { sr.ok = false; return sr; }
            }
        }
        if (mode == 1u || mode == 3u) st.WriteXOrSp(rn, base + static_cast<uint64_t>(off), true);
        return sr;
    }

    // 16. Single Load/Store (unsigned imm, unscaled, pre/post, reg-offset)
    if ((insn & 0x3B000000u) == 0x39000000u || (insn & 0x3B200000u) == 0x38000000u ||
        (insn & 0x3B200C00u) == 0x38200800u) {
        const uint32_t size = (insn >> 30) & 3u;
        const bool is_vec = ((insn >> 26) & 1u) != 0u;
        const uint32_t opc = (insn >> 22) & 3u;
        const uint32_t rn = (insn >> 5) & 31u;
        const uint32_t rt = insn & 31u;
        const uint32_t scale = (is_vec && (opc >= 2u)) ? 4u : size;
        const uint32_t nbytes = 1u << scale;
        const uint64_t base = st.ReadXOrSp(rn);
        uint64_t addr = base;
        bool wb = false;
        int64_t wb_off = 0;

        if ((insn & 0x3B000000u) == 0x39000000u) {
            addr = base + (static_cast<uint64_t>((insn >> 10) & 0xFFFu) << scale);
        } else if ((insn & 0x3B200C00u) == 0x38200800u) {
            const uint32_t rm = (insn >> 16) & 31u;
            const uint32_t opt = (insn >> 13) & 7u;
            const uint32_t s = (insn >> 12) & 1u;
            addr = base + ExtendReg(st.ReadX(rm), opt, s ? scale : 0u, true);
        } else {
            const uint32_t ty = (insn >> 10) & 3u;
            const int64_t imm9 = SExt((insn >> 12) & 0x1FFu, 9);
            if (ty == 0u) addr = base + static_cast<uint64_t>(imm9);
            else if (ty == 1u) { addr = base; wb = true; wb_off = imm9; }
            else if (ty == 3u) { addr = base + static_cast<uint64_t>(imm9); wb = true; wb_off = imm9; }
            else { sr.ok = false; return sr; }
        }

        const bool is_store = is_vec ? ((opc & 1u) == 0u) : (opc == 0u);
        if (is_store) {
            if (is_vec) {
                sr.raw_v_read_mask = (1u << rt);
                if (!MemWrite(st, addr, st.v[rt], nbytes)) { sr.ok = false; return sr; }
            } else {
                const uint64_t v = st.ReadX(rt);
                if (!MemWrite(st, addr, &v, nbytes)) { sr.ok = false; return sr; }
            }
        } else {
            if (is_vec) {
                uint8_t tmp[16]{};
                if (!MemRead(st, addr, tmp, nbytes)) { sr.ok = false; return sr; }
                std::memset(st.v[rt], 0, 16);
                std::memcpy(st.v[rt], tmp, nbytes);
                sr.v_rd = rt;
            } else {
                uint64_t v = 0;
                if (!MemRead(st, addr, &v, nbytes)) { sr.ok = false; return sr; }
                if (opc == 1u) {
                    st.WriteX(rt, v, size == 3u);
                } else {
                    const uint64_t sext = static_cast<uint64_t>(SExt(v, nbytes * 8u));
                    st.WriteX(rt, sext, opc == 2u);
                }
            }
        }
        if (wb) st.WriteXOrSp(rn, base + static_cast<uint64_t>(wb_off), true);
        return sr;
    }

    // 17. Exclusive Load/Store (LDXR/STXR/LDAXR/STLXR + LDXP/STXP/LDAXP/STLXP) & LSE CAS
    if ((insn & 0x3F000000u) == 0x08000000u) {
        const uint32_t size = (insn >> 30) & 3u;
        const uint32_t nbytes = 1u << size;
        const uint32_t rn = (insn >> 5) & 31u;
        const uint32_t rt = insn & 31u;
        const uint64_t addr = st.ReadXOrSp(rn);

        if ((insn & 0xBFFF0000u) == 0x887F0000u) {
            const bool is64 = ((insn >> 30) & 1u) != 0u;
            const uint32_t elem = is64 ? 8u : 4u;
            const uint32_t rt2 = (insn >> 10) & 31u;
            uint64_t lo = 0, hi = 0;
            if (!MemRead(st, addr, &lo, elem) || !MemRead(st, addr + elem, &hi, elem)) { sr.ok = false; return sr; }
            const uint64_t mask = MaskBits(elem * 8u);
            lo &= mask;
            hi &= mask;
            st.excl_addr = addr;
            st.excl_val = lo;
            st.excl_val_hi = hi;
            st.excl_valid = true;
            st.WriteX(rt, lo, is64);
            st.WriteX(rt2, hi, is64);
            return sr;
        }
        if ((insn & 0xBFE00000u) == 0x88200000u) {
            const bool is64 = ((insn >> 30) & 1u) != 0u;
            const uint32_t elem = is64 ? 8u : 4u;
            const uint32_t rs = (insn >> 16) & 31u;
            const uint32_t rt2 = (insn >> 10) & 31u;
            uint64_t cur_lo = 0, cur_hi = 0;
            if (!MemRead(st, addr, &cur_lo, elem) || !MemRead(st, addr + elem, &cur_hi, elem)) { sr.ok = false; return sr; }
            const uint64_t mask = MaskBits(elem * 8u);
            const bool ok = st.excl_valid && (st.excl_addr == addr) &&
                            ((cur_lo & mask) == (st.excl_val & mask)) &&
                            ((cur_hi & mask) == (st.excl_val_hi & mask));
            st.excl_valid = false;
            if (ok) {
                const uint64_t vlo = st.ReadX(rt) & mask;
                const uint64_t vhi = st.ReadX(rt2) & mask;
                if (!MemWrite(st, addr, &vlo, elem) || !MemWrite(st, addr + elem, &vhi, elem)) { sr.ok = false; return sr; }
                st.WriteX(rs, 0ull, false);
            } else {
                st.WriteX(rs, 1ull, false);
            }
            return sr;
        }
        if ((insn & 0x3FA07C00u) == 0x08A07C00u) {
            const uint32_t rs = (insn >> 16) & 31u;
            uint64_t oldv = 0;
            if (!MemRead(st, addr, &oldv, nbytes)) { sr.ok = false; return sr; }
            const uint64_t mask = MaskBits(nbytes * 8u);
            const uint64_t expv = st.ReadX(rs) & mask;
            const uint64_t newv = st.ReadX(rt) & mask;
            if ((oldv & mask) == expv) {
                if (!MemWrite(st, addr, &newv, nbytes)) { sr.ok = false; return sr; }
            }
            st.WriteX(rs, oldv & mask, size == 3u);
            return sr;
        }
        if (((insn >> 23) & 1u) == 0u && ((insn >> 21) & 1u) == 0u) {
            const bool is_load = ((insn >> 22) & 1u) != 0u;
            if (is_load) {
                uint64_t v = 0;
                if (!MemRead(st, addr, &v, nbytes)) { sr.ok = false; return sr; }
                const uint64_t masked = v & MaskBits(nbytes * 8u);
                st.excl_addr = addr;
                st.excl_val = masked;
                st.excl_valid = true;
                st.WriteX(rt, masked, size == 3u);
                return sr;
            } else {
                const uint32_t rs = (insn >> 16) & 31u;
                uint64_t cur = 0;
                if (!MemRead(st, addr, &cur, nbytes)) { sr.ok = false; return sr; }
                const uint64_t mask = MaskBits(nbytes * 8u);
                const bool ok = st.excl_valid && (st.excl_addr == addr) && ((cur & mask) == (st.excl_val & mask));
                st.excl_valid = false;
                if (ok) {
                    const uint64_t v = st.ReadX(rt) & mask;
                    if (!MemWrite(st, addr, &v, nbytes)) { sr.ok = false; return sr; }
                    st.WriteX(rs, 0ull, false);
                } else {
                    st.WriteX(rs, 1ull, false);
                }
                return sr;
            }
        }
    }

    // 18. LSE Atomics (LDADD/LDCLR/LDEOR/LDSET/SMAX/SMIN/UMAX/UMIN/SWP)
    if ((insn & 0x3B200C00u) == 0x38200000u) {
        const uint32_t size = (insn >> 30) & 3u;
        const uint32_t nbytes = 1u << size;
        const uint32_t bits = nbytes * 8u;
        const uint64_t mask = MaskBits(bits);
        const uint32_t rs = (insn >> 16) & 31u;
        const uint32_t opc = (insn >> 12) & 15u;
        const uint32_t rn = (insn >> 5) & 31u;
        const uint32_t rt = insn & 31u;
        const uint64_t addr = st.ReadXOrSp(rn);
        uint64_t oldv = 0;
        if (!MemRead(st, addr, &oldv, nbytes)) { sr.ok = false; return sr; }
        oldv &= mask;
        const uint64_t arg = st.ReadX(rs) & mask;
        uint64_t newv = oldv;
        switch (opc) {
        case 0: newv = (oldv + arg) & mask; break;
        case 1: newv = oldv & (~arg & mask); break;
        case 2: newv = oldv ^ arg; break;
        case 3: newv = oldv | arg; break;
        case 4: newv = (SExt(oldv, bits) > SExt(arg, bits)) ? oldv : arg; break;
        case 5: newv = (SExt(oldv, bits) < SExt(arg, bits)) ? oldv : arg; break;
        case 6: newv = (oldv > arg) ? oldv : arg; break;
        case 7: newv = (oldv < arg) ? oldv : arg; break;
        case 8: newv = arg; break;
        default: sr.ok = false; return sr;
        }
        if (!MemWrite(st, addr, &newv, nbytes)) { sr.ok = false; return sr; }
        st.WriteX(rt, oldv, size == 3u);
        return sr;
    }

    // 19. Scalar FP (S/D/H: Data-Processing 1/2/3-source, Convert, Compare, FCCMP, FCSEL)
    if ((insn & 0x5E000000u) == 0x1E000000u) {
        const uint32_t ftype = (insn >> 22) & 3u;
        const bool is_d = (ftype == 1u);
        const bool is_h = (ftype == 3u);
        const uint32_t rm = (insn >> 16) & 31u;
        const uint32_t rn = (insn >> 5) & 31u;
        const uint32_t rd = insn & 31u;

        // 19a. FP 3-source FMA (FMADD/FMSUB/FNMADD/FNMSUB: S/D 0x1F000000, H 0x1FC00000)
        if ((insn & 0xFF000000u) == 0x1F000000u && (ftype <= 1u || is_h)) {
            const bool o1 = ((insn >> 21) & 1u) != 0u;
            const bool o0 = ((insn >> 15) & 1u) != 0u;
            const uint32_t ra = (insn >> 10) & 31u;
            sr.v_rd = rd;
            if (is_h) {
                uint16_t a = static_cast<uint16_t>(st.v[ra][0]);
                uint16_t n = static_cast<uint16_t>(st.v[rn][0]);
                uint16_t m = static_cast<uint16_t>(st.v[rm][0]);
                if (o1) a ^= 0x8000u;
                if (o1 != o0) n ^= 0x8000u;
                st.v[rd][0] = fp_exact::FpMulAdd<uint16_t>(a, n, m, st.fpcr, st.fpsr);
                st.v[rd][1] = 0ull;
                sr.nan_out_kind = 5u;
            } else if (!is_d) {
                if (exact_fp) {
                    uint32_t a = static_cast<uint32_t>(st.v[ra][0]);
                    uint32_t n = static_cast<uint32_t>(st.v[rn][0]);
                    uint32_t m = static_cast<uint32_t>(st.v[rm][0]);
                    if (o1) a ^= 0x80000000u;
                    if (o1 != o0) n ^= 0x80000000u;
                    st.v[rd][0] = fp_exact::FpMulAdd<uint32_t>(a, n, m, st.fpcr, st.fpsr);
                } else {
                    float a = BitsTo<float>(st.v[ra][0]);
                    float n = BitsTo<float>(st.v[rn][0]);
                    float m = BitsTo<float>(st.v[rm][0]);
                    if (o1) a = -a;
                    if (o1 != o0) n = -n;
                    st.v[rd][0] = ToBits(std::fma(n, m, a));
                }
                st.v[rd][1] = 0ull;
                sr.nan_out_kind = 1u;
            } else {
                sr.reads_d_regs = true;
                sr.d_read_mask = (1u << ra) | (1u << rn) | (1u << rm);
                if (exact_fp) {
                    uint64_t a = st.v[ra][0];
                    uint64_t n = st.v[rn][0];
                    uint64_t m = st.v[rm][0];
                    if (o1) a ^= 0x8000000000000000ull;
                    if (o1 != o0) n ^= 0x8000000000000000ull;
                    st.v[rd][0] = fp_exact::FpMulAdd<uint64_t>(a, n, m, st.fpcr, st.fpsr);
                } else {
                    double a = BitsTo<double>(st.v[ra][0]);
                    double n = BitsTo<double>(st.v[rn][0]);
                    double m = BitsTo<double>(st.v[rm][0]);
                    if (o1) a = -a;
                    if (o1 != o0) n = -n;
                    st.v[rd][0] = ToBits(std::fma(n, m, a));
                }
                st.v[rd][1] = 0ull;
                sr.nan_out_kind = 2u;
            }
            return sr;
        }

        // 19b. Scalar FP 2-source (FMUL/FDIV/FADD/FSUB/FMAX/FMIN/FMAXNM/FMINNM/FNMUL)
        if ((insn & 0xFF200C00u) == 0x1E200800u && (ftype <= 1u || is_h)) {
            const uint32_t op = (insn >> 12) & 15u;
            if (op > 8u) { sr.ok = false; return sr; }
            sr.v_rd = rd;
            if (is_h) {
                const uint16_t a = static_cast<uint16_t>(st.v[rn][0]);
                const uint16_t b = static_cast<uint16_t>(st.v[rm][0]);
                uint16_t r = 0;
                switch (op) {
                case 0: r = fp_exact::FpMul<uint16_t>(a, b, st.fpcr, st.fpsr); break;
                case 1: r = fp_exact::FpDiv<uint16_t>(a, b, st.fpcr, st.fpsr); break;
                case 2: r = fp_exact::FpAdd<uint16_t>(a, b, st.fpcr, st.fpsr); break;
                case 3: r = fp_exact::FpSub<uint16_t>(a, b, st.fpcr, st.fpsr); break;
                case 4: r = fp_exact::FpMaxMin<uint16_t>(a, b, true, false, st.fpcr, st.fpsr); break;
                case 5: r = fp_exact::FpMaxMin<uint16_t>(a, b, false, false, st.fpcr, st.fpsr); break;
                case 6: r = fp_exact::FpMaxMin<uint16_t>(a, b, true, true, st.fpcr, st.fpsr); break;
                case 7: r = fp_exact::FpMaxMin<uint16_t>(a, b, false, true, st.fpcr, st.fpsr); break;
                case 8: {
                    uint16_t af = fp_exact::FlushInput(a, st.fpcr, st.fpsr);
                    uint16_t bf = fp_exact::FlushInput(b, st.fpcr, st.fpsr);
                    if (!fp_exact::ProcessNaNs2(af, bf, st.fpcr, st.fpsr, r)) {
                        r = fp_exact::FpMul<uint16_t>(static_cast<uint16_t>(af ^ 0x8000u), bf, st.fpcr, st.fpsr);
                    }
                    break;
                }
                }
                st.v[rd][0] = r;
                st.v[rd][1] = 0ull;
                sr.nan_out_kind = 5u;
            } else if (!is_d) {
                if (exact_fp) {
                    const uint32_t a = static_cast<uint32_t>(st.v[rn][0]);
                    const uint32_t b = static_cast<uint32_t>(st.v[rm][0]);
                    uint32_t r = 0;
                    switch (op) {
                    case 0: r = fp_exact::FpMul<uint32_t>(a, b, st.fpcr, st.fpsr); break;
                    case 1: r = fp_exact::FpDiv<uint32_t>(a, b, st.fpcr, st.fpsr); break;
                    case 2: r = fp_exact::FpAdd<uint32_t>(a, b, st.fpcr, st.fpsr); break;
                    case 3: r = fp_exact::FpSub<uint32_t>(a, b, st.fpcr, st.fpsr); break;
                    case 4: r = fp_exact::FpMaxMin<uint32_t>(a, b, true, false, st.fpcr, st.fpsr); break;
                    case 5: r = fp_exact::FpMaxMin<uint32_t>(a, b, false, false, st.fpcr, st.fpsr); break;
                    case 6: r = fp_exact::FpMaxMin<uint32_t>(a, b, true, true, st.fpcr, st.fpsr); break;
                    case 7: r = fp_exact::FpMaxMin<uint32_t>(a, b, false, true, st.fpcr, st.fpsr); break;
                    case 8: {
                        uint32_t af = fp_exact::FlushInput(a, st.fpcr, st.fpsr);
                        uint32_t bf = fp_exact::FlushInput(b, st.fpcr, st.fpsr);
                        if (!fp_exact::ProcessNaNs2(af, bf, st.fpcr, st.fpsr, r)) {
                            r = fp_exact::FpMul<uint32_t>(af ^ 0x80000000u, bf, st.fpcr, st.fpsr);
                        }
                        break;
                    }
                    }
                    st.v[rd][0] = r;
                } else {
                    float a = BitsTo<float>(st.v[rn][0]);
                    float b = BitsTo<float>(st.v[rm][0]);
                    float r = 0.0f;
                    switch (op) {
                    case 0: r = a * b; break;
                    case 1: r = a / b; break;
                    case 2: r = a + b; break;
                    case 3: r = a - b; break;
                    case 4: r = BitsTo<float>(ArmFMinMaxBits32(static_cast<uint32_t>(st.v[rn][0]), static_cast<uint32_t>(st.v[rm][0]), true, false)); break;
                    case 5: r = BitsTo<float>(ArmFMinMaxBits32(static_cast<uint32_t>(st.v[rn][0]), static_cast<uint32_t>(st.v[rm][0]), false, false)); break;
                    case 6: r = BitsTo<float>(ArmFMinMaxBits32(static_cast<uint32_t>(st.v[rn][0]), static_cast<uint32_t>(st.v[rm][0]), true, true)); break;
                    case 7: r = BitsTo<float>(ArmFMinMaxBits32(static_cast<uint32_t>(st.v[rn][0]), static_cast<uint32_t>(st.v[rm][0]), false, true)); break;
                    case 8: r = -(a * b); break;
                    }
                    st.v[rd][0] = ToBits(r);
                }
                st.v[rd][1] = 0ull;
                sr.nan_out_kind = 1u;
            } else {
                sr.reads_d_regs = true;
                sr.d_read_mask = (1u << rn) | (1u << rm);
                if (exact_fp) {
                    const uint64_t a = st.v[rn][0];
                    const uint64_t b = st.v[rm][0];
                    uint64_t r = 0;
                    switch (op) {
                    case 0: r = fp_exact::FpMul<uint64_t>(a, b, st.fpcr, st.fpsr); break;
                    case 1: r = fp_exact::FpDiv<uint64_t>(a, b, st.fpcr, st.fpsr); break;
                    case 2: r = fp_exact::FpAdd<uint64_t>(a, b, st.fpcr, st.fpsr); break;
                    case 3: r = fp_exact::FpSub<uint64_t>(a, b, st.fpcr, st.fpsr); break;
                    case 4: r = fp_exact::FpMaxMin<uint64_t>(a, b, true, false, st.fpcr, st.fpsr); break;
                    case 5: r = fp_exact::FpMaxMin<uint64_t>(a, b, false, false, st.fpcr, st.fpsr); break;
                    case 6: r = fp_exact::FpMaxMin<uint64_t>(a, b, true, true, st.fpcr, st.fpsr); break;
                    case 7: r = fp_exact::FpMaxMin<uint64_t>(a, b, false, true, st.fpcr, st.fpsr); break;
                    case 8: {
                        uint64_t af = fp_exact::FlushInput(a, st.fpcr, st.fpsr);
                        uint64_t bf = fp_exact::FlushInput(b, st.fpcr, st.fpsr);
                        if (!fp_exact::ProcessNaNs2(af, bf, st.fpcr, st.fpsr, r)) {
                            r = fp_exact::FpMul<uint64_t>(af ^ 0x8000000000000000ull, bf, st.fpcr, st.fpsr);
                        }
                        break;
                    }
                    }
                    st.v[rd][0] = r;
                } else {
                    double a = BitsTo<double>(st.v[rn][0]);
                    double b = BitsTo<double>(st.v[rm][0]);
                    double r = 0.0;
                    switch (op) {
                    case 0: r = a * b; break;
                    case 1: r = a / b; break;
                    case 2: r = a + b; break;
                    case 3: r = a - b; break;
                    case 4: r = BitsTo<double>(ArmFMinMaxBits64(st.v[rn][0], st.v[rm][0], true, false)); break;
                    case 5: r = BitsTo<double>(ArmFMinMaxBits64(st.v[rn][0], st.v[rm][0], false, false)); break;
                    case 6: r = BitsTo<double>(ArmFMinMaxBits64(st.v[rn][0], st.v[rm][0], true, true)); break;
                    case 7: r = BitsTo<double>(ArmFMinMaxBits64(st.v[rn][0], st.v[rm][0], false, true)); break;
                    case 8: r = -(a * b); break;
                    }
                    st.v[rd][0] = ToBits(r);
                }
                st.v[rd][1] = 0ull;
                sr.nan_out_kind = 2u;
            }
            return sr;
        }

        // 19c. Scalar FP 1-source (FMOV/FABS/FNEG/FSQRT/FCVT/FRINT*)
        if ((insn & 0xFF207C00u) == 0x1E204000u && (ftype <= 1u || is_h)) {
            const uint32_t op = (insn >> 15) & 0x3Fu;
            sr.v_rd = rd;
            if (ftype <= 1u && op == 7u) { // FCVT Hd, Sn/Dn
                if (is_d) {
                    sr.reads_d_regs = true;
                    sr.d_read_mask = (1u << rn);
                    st.v[rd][0] = fp_exact::FpCvtDToH(st.v[rn][0], st.fpcr, st.fpsr);
                } else {
                    st.v[rd][0] = fp_exact::FpCvtSToH(static_cast<uint32_t>(st.v[rn][0]), st.fpcr, st.fpsr);
                }
                st.v[rd][1] = 0ull;
                sr.nan_out_kind = 5u;
                return sr;
            }
            if (is_h) {
                const uint16_t h = static_cast<uint16_t>(st.v[rn][0]);
                if (op == 0u) { st.v[rd][0] = h; st.v[rd][1] = 0ull; sr.v_copy_src = rn; sr.copy_is_d = false; return sr; }
                if (op == 1u) { st.v[rd][0] = h & 0x7FFFu; st.v[rd][1] = 0ull; sr.v_copy_src = rn; sr.copy_is_d = false; return sr; }
                if (op == 2u) { st.v[rd][0] = h ^ 0x8000u; st.v[rd][1] = 0ull; sr.v_copy_src = rn; sr.copy_is_d = false; return sr; }
                if (op == 3u) { st.v[rd][0] = fp_exact::FpSqrt<uint16_t>(h, st.fpcr, st.fpsr); st.v[rd][1] = 0ull; sr.nan_out_kind = 5u; return sr; }
                if (op == 4u) { st.v[rd][0] = fp_exact::FpCvtHToS(h, st.fpcr, st.fpsr); st.v[rd][1] = 0ull; sr.nan_out_kind = 1u; return sr; }
                if (op == 5u) { st.v[rd][0] = fp_exact::FpCvtHToD(h, st.fpcr, st.fpsr); st.v[rd][1] = 0ull; sr.nan_out_kind = 2u; return sr; }
                if ((op >= 8u && op <= 12u) || op == 14u || op == 15u) {
                    const int mode = (op == 14u) ? 6 : ((op == 15u) ? 5 : static_cast<int>(op - 8u));
                    st.v[rd][0] = fp_exact::FpRoundInt<uint16_t>(h, mode, st.fpcr, st.fpsr);
                    st.v[rd][1] = 0ull;
                    sr.nan_out_kind = 5u;
                    return sr;
                }
                sr.ok = false;
                return sr;
            }
            if (!is_d) {
                uint32_t u = static_cast<uint32_t>(st.v[rn][0]);
                if (op == 0u) { st.v[rd][0] = u; st.v[rd][1] = 0ull; sr.v_copy_src = rn; sr.copy_is_d = false; return sr; }
                if (op == 1u) { st.v[rd][0] = u & 0x7FFFFFFFu; st.v[rd][1] = 0ull; sr.v_copy_src = rn; sr.copy_is_d = false; return sr; }
                if (op == 2u) { st.v[rd][0] = u ^ 0x80000000u; st.v[rd][1] = 0ull; sr.v_copy_src = rn; sr.copy_is_d = false; return sr; }
                if (op == 3u) {
                    st.v[rd][0] = exact_fp ? fp_exact::FpSqrt<uint32_t>(u, st.fpcr, st.fpsr) : ToBits(std::sqrt(BitsTo<float>(u)));
                    st.v[rd][1] = 0ull; sr.nan_out_kind = 1u; return sr;
                }
                if (op == 5u) {
                    st.v[rd][0] = exact_fp ? fp_exact::FpCvtSToD(u, st.fpcr, st.fpsr) : ToBits(static_cast<double>(BitsTo<float>(u)));
                    st.v[rd][1] = 0ull; sr.nan_out_kind = 2u; return sr;
                }
                if ((op >= 8u && op <= 12u) || op == 14u || op == 15u) {
                    const int mode = (op == 14u) ? 6 : ((op == 15u) ? 5 : static_cast<int>(op - 8u));
                    if (exact_fp) {
                        st.v[rd][0] = fp_exact::FpRoundInt<uint32_t>(u, mode, st.fpcr, st.fpsr);
                    } else {
                        const int rmode = (op >= 14u) ? 0 : static_cast<int>(op - 8u);
                        float r = static_cast<float>(ArmRound(static_cast<double>(BitsTo<float>(u)), rmode));
                        st.v[rd][0] = ToBits(r);
                    }
                    st.v[rd][1] = 0ull;
                    sr.nan_out_kind = 1u;
                    return sr;
                }
            } else {
                sr.reads_d_regs = true;
                sr.d_read_mask = (1u << rn);
                uint64_t u = st.v[rn][0];
                if (op == 0u) { st.v[rd][0] = u; st.v[rd][1] = 0ull; sr.v_copy_src = rn; sr.copy_is_d = true; return sr; }
                if (op == 1u) { st.v[rd][0] = u & 0x7FFFFFFFFFFFFFFFull; st.v[rd][1] = 0ull; sr.v_copy_src = rn; sr.copy_is_d = true; return sr; }
                if (op == 2u) { st.v[rd][0] = u ^ 0x8000000000000000ull; st.v[rd][1] = 0ull; sr.v_copy_src = rn; sr.copy_is_d = true; return sr; }
                if (op == 3u) {
                    st.v[rd][0] = exact_fp ? fp_exact::FpSqrt<uint64_t>(u, st.fpcr, st.fpsr) : ToBits(std::sqrt(BitsTo<double>(u)));
                    st.v[rd][1] = 0ull; sr.nan_out_kind = 2u; return sr;
                }
                if (op == 4u) {
                    st.v[rd][0] = exact_fp ? fp_exact::FpCvtDToS(u, st.fpcr, st.fpsr) : ToBits(static_cast<float>(BitsTo<double>(u)));
                    st.v[rd][1] = 0ull; sr.nan_out_kind = 1u; return sr;
                }
                if ((op >= 8u && op <= 12u) || op == 14u || op == 15u) {
                    const int mode = (op == 14u) ? 6 : ((op == 15u) ? 5 : static_cast<int>(op - 8u));
                    if (exact_fp) {
                        st.v[rd][0] = fp_exact::FpRoundInt<uint64_t>(u, mode, st.fpcr, st.fpsr);
                    } else {
                        const int rmode = (op >= 14u) ? 0 : static_cast<int>(op - 8u);
                        st.v[rd][0] = ToBits(ArmRound(BitsTo<double>(u), rmode));
                    }
                    st.v[rd][1] = 0ull;
                    sr.nan_out_kind = 2u;
                    return sr;
                }
            }
            sr.ok = false;
            return sr;
        }

        // 19d. FCMP/FCMPE (0x1E202000) & FCCMP/FCCMPE (0x1E200400) & FCSEL (0x1E200C00)
        if ((insn & 0xFF20FC07u) == 0x1E202000u && (ftype <= 1u || is_h)) {
            const bool is_e = ((insn >> 4) & 1u) != 0u;
            const bool is_zero = ((insn >> 3) & 1u) != 0u;
            if (is_h) {
                const uint16_t a = static_cast<uint16_t>(st.v[rn][0]);
                const uint16_t b = is_zero ? 0u : static_cast<uint16_t>(st.v[rm][0]);
                st.nzcv = fp_exact::FpCompareNzcv<uint16_t>(a, b, is_e, st.fpcr, st.fpsr);
                return sr;
            }
            if (is_d) { sr.reads_d_regs = true; sr.d_read_mask = (1u << rn) | (is_zero ? 0u : (1u << rm)); }
            if (exact_fp) {
                if (is_d) st.nzcv = fp_exact::FpCompareNzcv<uint64_t>(st.v[rn][0], is_zero ? 0ull : st.v[rm][0], is_e, st.fpcr, st.fpsr);
                else st.nzcv = fp_exact::FpCompareNzcv<uint32_t>(static_cast<uint32_t>(st.v[rn][0]), is_zero ? 0u : static_cast<uint32_t>(st.v[rm][0]), is_e, st.fpcr, st.fpsr);
            } else {
                double a = is_d ? BitsTo<double>(st.v[rn][0]) : static_cast<double>(BitsTo<float>(st.v[rn][0]));
                double b = is_zero ? 0.0 : (is_d ? BitsTo<double>(st.v[rm][0]) : static_cast<double>(BitsTo<float>(st.v[rm][0])));
                if (std::isnan(a) || std::isnan(b)) st.nzcv = 0x30000000u;
                else if (a == b) st.nzcv = 0x60000000u;
                else if (a < b) st.nzcv = 0x80000000u;
                else st.nzcv = 0x20000000u;
            }
            return sr;
        }
        if ((insn & 0xFF200C00u) == 0x1E200400u && (ftype <= 1u || is_h)) {
            const bool is_e = ((insn >> 4) & 1u) != 0u;
            const uint32_t cond = (insn >> 12) & 15u;
            const uint32_t nzcv_imm = insn & 15u;
            if (EvalCond(st.nzcv, cond)) {
                if (is_h) {
                    st.nzcv = fp_exact::FpCompareNzcv<uint16_t>(
                        static_cast<uint16_t>(st.v[rn][0]), static_cast<uint16_t>(st.v[rm][0]), is_e, st.fpcr, st.fpsr);
                    return sr;
                }
                if (is_d) { sr.reads_d_regs = true; sr.d_read_mask = (1u << rn) | (1u << rm); }
                if (exact_fp) {
                    if (is_d) st.nzcv = fp_exact::FpCompareNzcv<uint64_t>(st.v[rn][0], st.v[rm][0], is_e, st.fpcr, st.fpsr);
                    else st.nzcv = fp_exact::FpCompareNzcv<uint32_t>(static_cast<uint32_t>(st.v[rn][0]), static_cast<uint32_t>(st.v[rm][0]), is_e, st.fpcr, st.fpsr);
                } else {
                    double a = is_d ? BitsTo<double>(st.v[rn][0]) : static_cast<double>(BitsTo<float>(st.v[rn][0]));
                    double b = is_d ? BitsTo<double>(st.v[rm][0]) : static_cast<double>(BitsTo<float>(st.v[rm][0]));
                    if (std::isnan(a) || std::isnan(b)) st.nzcv = 0x30000000u;
                    else if (a == b) st.nzcv = 0x60000000u;
                    else if (a < b) st.nzcv = 0x80000000u;
                    else st.nzcv = 0x20000000u;
                }
            } else {
                st.nzcv = nzcv_imm << 28;
            }
            return sr;
        }
        if ((insn & 0xFF200C00u) == 0x1E200C00u && (ftype <= 1u || is_h)) {
            const uint32_t cond = (insn >> 12) & 15u;
            const uint32_t src = EvalCond(st.nzcv, cond) ? rn : rm;
            st.v[rd][0] = is_d ? st.v[src][0]
                               : (is_h ? static_cast<uint16_t>(st.v[src][0]) : static_cast<uint32_t>(st.v[src][0]));
            st.v[rd][1] = 0ull;
            sr.v_rd = rd;
            sr.v_copy_src = src;
            sr.copy_is_d = is_d;
            return sr;
        }

        // 19e. Int <-> FP Conversions & FMOV GPR<->FP (0x1E200000)
        if ((insn & 0x7F20FC00u) == 0x1E200000u && (ftype <= 1u || is_h)) {
            const bool is64 = (insn >> 31) != 0u;
            const uint32_t rmode = (insn >> 19) & 3u;
            const uint32_t op = (insn >> 16) & 7u;
            if (is_h && rmode == 0u && op == 7u) { // FMOV Hd, Wn/Xn
                st.v[rd][0] = static_cast<uint16_t>(st.ReadX(rn));
                st.v[rd][1] = 0ull;
                sr.v_rd = rd;
                return sr;
            }
            if (is_h && rmode == 0u && op == 6u) { // FMOV Wd/Xd, Hn
                sr.raw_v_read_mask = (1u << rn);
                st.WriteX(rd, static_cast<uint16_t>(st.v[rn][0]), is64);
                return sr;
            }
            if (rmode == 0u && (op == 2u || op == 3u)) { // SCVTF / UCVTF
                const uint64_t iv = st.ReadX(rn);
                const bool is_u = (op == 3u);
                const int bits_in = is64 ? 64 : 32;
                sr.v_rd = rd;
                if (is_h) {
                    st.v[rd][0] = fp_exact::IntToFp<uint16_t>(iv, bits_in, 0, is_u, st.fpcr, st.fpsr);
                } else if (!is_d) {
                    if (exact_fp) {
                        st.v[rd][0] = fp_exact::IntToFp<uint32_t>(iv, bits_in, 0, is_u, st.fpcr, st.fpsr);
                    } else {
                        float r = (!is_u)
                                      ? (is64 ? static_cast<float>(static_cast<int64_t>(iv))
                                              : static_cast<float>(static_cast<int32_t>(iv)))
                                      : (is64 ? static_cast<float>(iv)
                                              : static_cast<float>(static_cast<uint32_t>(iv)));
                        st.v[rd][0] = ToBits(r);
                    }
                } else {
                    if (exact_fp) {
                        st.v[rd][0] = fp_exact::IntToFp<uint64_t>(iv, bits_in, 0, is_u, st.fpcr, st.fpsr);
                    } else {
                        double r = (!is_u)
                                       ? (is64 ? static_cast<double>(static_cast<int64_t>(iv))
                                               : static_cast<double>(static_cast<int32_t>(iv)))
                                       : (is64 ? static_cast<double>(iv)
                                               : static_cast<double>(static_cast<uint32_t>(iv)));
                        st.v[rd][0] = ToBits(r);
                    }
                }
                st.v[rd][1] = 0ull;
                return sr;
            }
            if (op == 0u || op == 1u || (rmode == 0u && (op == 4u || op == 5u))) {
                const int mode = (op >= 4u) ? 4 : static_cast<int>(rmode);
                const bool is_u = (op & 1u) != 0u;
                const int bits_out = is64 ? 64 : 32;
                if (is_h) {
                    st.WriteX(rd, fp_exact::FpToFixed<uint16_t>(static_cast<uint16_t>(st.v[rn][0]), mode, 0, is_u, bits_out, st.fpcr, st.fpsr), is64);
                    return sr;
                }
                if (is_d) { sr.reads_d_regs = true; sr.d_read_mask = (1u << rn); }
                if (exact_fp) {
                    const uint64_t iv = is_d ? fp_exact::FpToFixed<uint64_t>(st.v[rn][0], mode, 0, is_u, bits_out, st.fpcr, st.fpsr)
                                             : fp_exact::FpToFixed<uint32_t>(static_cast<uint32_t>(st.v[rn][0]), mode, 0, is_u, bits_out, st.fpcr, st.fpsr);
                    st.WriteX(rd, iv, is64);
                } else {
                    const double dv = is_d ? BitsTo<double>(st.v[rn][0]) : static_cast<double>(BitsTo<float>(st.v[rn][0]));
                    st.WriteX(rd, ArmFToInt(dv, mode, is_u, is64), is64);
                }
                return sr;
            }
        }
    }

    // 20a. NEON AdvSIMD 3-Same FP16 (4H/8H vector + H scalar: FEAT_FP16)
    if (((insn & 0x9F600400u) == 0x0E400400u || (insn & 0xDF600400u) == 0x5E400400u) &&
        (((insn >> 11) & 0x1Fu) <= 0x07u)) {
        const bool q = ((insn >> 30) & 1u) != 0u;
        const bool u = ((insn >> 29) & 1u) != 0u;
        const bool is_scalar = ((insn >> 28) & 1u) != 0u;
        const bool sz_hi = ((insn >> 23) & 1u) != 0u;
        const uint32_t rm = (insn >> 16) & 31u;
        const uint32_t opc = ((insn >> 11) & 0x7u) + 0x18u;
        const uint32_t rn = (insn >> 5) & 31u;
        const uint32_t rd = insn & 31u;
        const int n = is_scalar ? 1 : (q ? 8 : 4);
        uint16_t ha[8]{}, hb[8]{}, hd[8]{}, hr[8]{};
        std::memcpy(ha, st.v[rn], 16);
        std::memcpy(hb, st.v[rm], 16);
        std::memcpy(hd, st.v[rd], 16);
        bool is_cmp = false;
        for (int i = 0; i < n; ++i) {
            if (opc == 0x1Au && !u && !sz_hi) hr[i] = fp_exact::FpAdd<uint16_t>(ha[i], hb[i], st.fpcr, st.fpsr);
            else if (opc == 0x1Au && !u && sz_hi) hr[i] = fp_exact::FpSub<uint16_t>(ha[i], hb[i], st.fpcr, st.fpsr);
            else if (opc == 0x1Au && u && !sz_hi) {
                const int p = i * 2;
                hr[i] = fp_exact::FpAdd<uint16_t>((p < n) ? ha[p] : hb[p - n], (p + 1 < n) ? ha[p + 1] : hb[p + 1 - n], st.fpcr, st.fpsr);
            } else if (opc == 0x1Bu && u && !sz_hi) hr[i] = fp_exact::FpMul<uint16_t>(ha[i], hb[i], st.fpcr, st.fpsr);
            else if (opc == 0x1Bu && !u && !sz_hi) hr[i] = fp_exact::FpMulX<uint16_t>(ha[i], hb[i], st.fpcr, st.fpsr);
            else if (opc == 0x1Fu && u && !sz_hi) hr[i] = fp_exact::FpDiv<uint16_t>(ha[i], hb[i], st.fpcr, st.fpsr);
            else if (opc == 0x1Fu && !u && !sz_hi) hr[i] = fp_exact::FpRecps<uint16_t>(ha[i], hb[i], st.fpcr, st.fpsr);
            else if (opc == 0x1Fu && !u && sz_hi) hr[i] = fp_exact::FpRsqrts<uint16_t>(ha[i], hb[i], st.fpcr, st.fpsr);
            else if (opc == 0x19u && !u && !sz_hi) hr[i] = fp_exact::FpMulAdd<uint16_t>(hd[i], ha[i], hb[i], st.fpcr, st.fpsr);
            else if (opc == 0x19u && !u && sz_hi) hr[i] = fp_exact::FpMulAdd<uint16_t>(hd[i], static_cast<uint16_t>(ha[i] ^ 0x8000u), hb[i], st.fpcr, st.fpsr);
            else if (opc == 0x1Eu && !u && !sz_hi) hr[i] = fp_exact::FpMaxMin<uint16_t>(ha[i], hb[i], true, false, st.fpcr, st.fpsr);
            else if (opc == 0x1Eu && !u && sz_hi) hr[i] = fp_exact::FpMaxMin<uint16_t>(ha[i], hb[i], false, false, st.fpcr, st.fpsr);
            else if (opc == 0x18u && !u && !sz_hi) hr[i] = fp_exact::FpMaxMin<uint16_t>(ha[i], hb[i], true, true, st.fpcr, st.fpsr);
            else if (opc == 0x18u && !u && sz_hi) hr[i] = fp_exact::FpMaxMin<uint16_t>(ha[i], hb[i], false, true, st.fpcr, st.fpsr);
            else if (opc == 0x18u && u && !sz_hi) {
                const int p = i * 2;
                hr[i] = fp_exact::FpMaxMin<uint16_t>((p < n) ? ha[p] : hb[p - n], (p + 1 < n) ? ha[p + 1] : hb[p + 1 - n], true, true, st.fpcr, st.fpsr);
            } else if (opc == 0x18u && u && sz_hi) {
                const int p = i * 2;
                hr[i] = fp_exact::FpMaxMin<uint16_t>((p < n) ? ha[p] : hb[p - n], (p + 1 < n) ? ha[p + 1] : hb[p + 1 - n], false, true, st.fpcr, st.fpsr);
            } else if (opc == 0x1Eu && u && !sz_hi) {
                const int p = i * 2;
                hr[i] = fp_exact::FpMaxMin<uint16_t>((p < n) ? ha[p] : hb[p - n], (p + 1 < n) ? ha[p + 1] : hb[p + 1 - n], true, false, st.fpcr, st.fpsr);
            } else if (opc == 0x1Eu && u && sz_hi) {
                const int p = i * 2;
                hr[i] = fp_exact::FpMaxMin<uint16_t>((p < n) ? ha[p] : hb[p - n], (p + 1 < n) ? ha[p + 1] : hb[p + 1 - n], false, false, st.fpcr, st.fpsr);
            } else if (opc == 0x1Au && u && sz_hi) hr[i] = fp_exact::FpAbd<uint16_t>(ha[i], hb[i], st.fpcr, st.fpsr);
            else if (opc == 0x1Cu && !u && !sz_hi) { is_cmp = true; hr[i] = fp_exact::FpCompareCond<uint16_t>(ha[i], hb[i], 0, st.fpcr, st.fpsr) ? 0xFFFFu : 0u; }
            else if (opc == 0x1Cu && u && !sz_hi)  { is_cmp = true; hr[i] = fp_exact::FpCompareCond<uint16_t>(ha[i], hb[i], 1, st.fpcr, st.fpsr) ? 0xFFFFu : 0u; }
            else if (opc == 0x1Cu && u && sz_hi)   { is_cmp = true; hr[i] = fp_exact::FpCompareCond<uint16_t>(ha[i], hb[i], 2, st.fpcr, st.fpsr) ? 0xFFFFu : 0u; }
            else if (opc == 0x1Du && u && !sz_hi)  { is_cmp = true; hr[i] = fp_exact::FpCompareCond<uint16_t>(ha[i], hb[i], 3, st.fpcr, st.fpsr) ? 0xFFFFu : 0u; }
            else if (opc == 0x1Du && u && sz_hi)   { is_cmp = true; hr[i] = fp_exact::FpCompareCond<uint16_t>(ha[i], hb[i], 4, st.fpcr, st.fpsr) ? 0xFFFFu : 0u; }
            else { sr.ok = false; return sr; }
        }
        std::memset(st.v[rd], 0, 16);
        std::memcpy(st.v[rd], hr, static_cast<size_t>(n * 2));
        sr.v_rd = rd;
        if (!is_cmp) sr.nan_out_kind = is_scalar ? 5u : 6u;
        return sr;
    }

    // 20b. NEON AdvSIMD 2-Reg Misc FP16 (4H/8H vector + H scalar: FEAT_FP16)
    if ((insn & 0x9F7E0C00u) == 0x0E780800u || (insn & 0xDF7E0C00u) == 0x5E780800u) {
        const bool q = ((insn >> 30) & 1u) != 0u;
        const bool u = ((insn >> 29) & 1u) != 0u;
        const bool is_scalar = ((insn >> 28) & 1u) != 0u;
        const bool sz_hi = ((insn >> 23) & 1u) != 0u;
        const uint32_t opc = (insn >> 12) & 0x1Fu;
        const uint32_t rn = (insn >> 5) & 31u;
        const uint32_t rd = insn & 31u;
        const int n = is_scalar ? 1 : (q ? 8 : 4);
        uint16_t ha[8]{}, hr[8]{};
        std::memcpy(ha, st.v[rn], 16);
        bool is_int_out = false;
        if (opc == 0x1Du && !sz_hi) sr.raw_v_read_mask = (1u << rn);
        for (int i = 0; i < n; ++i) {
            if (opc == 0x0Fu && !u && sz_hi) hr[i] = static_cast<uint16_t>(ha[i] & 0x7FFFu);
            else if (opc == 0x0Fu && u && sz_hi) hr[i] = static_cast<uint16_t>(ha[i] ^ 0x8000u);
            else if (opc == 0x1Fu && u && sz_hi) hr[i] = fp_exact::FpSqrt<uint16_t>(ha[i], st.fpcr, st.fpsr);
            else if (opc == 0x1Fu && !u && sz_hi) hr[i] = fp_exact::FpRecpx<uint16_t>(ha[i], st.fpcr, st.fpsr);
            else if (opc == 0x1Du && !u && sz_hi) hr[i] = fp_exact::FpRecpe<uint16_t>(ha[i], st.fpcr, st.fpsr);
            else if (opc == 0x1Du && u && sz_hi) hr[i] = fp_exact::FpRsqrte<uint16_t>(ha[i], st.fpcr, st.fpsr);
            else if (opc == 0x1Du && !sz_hi) hr[i] = fp_exact::IntToFp<uint16_t>(ha[i], 16, 0, u, st.fpcr, st.fpsr);
            else if (ArmSimdFcvtMode(opc, sz_hi) >= 0) {
                is_int_out = true;
                hr[i] = static_cast<uint16_t>(fp_exact::FpToFixed<uint16_t>(ha[i], ArmSimdFcvtMode(opc, sz_hi), 0, u, 16, st.fpcr, st.fpsr));
            } else if (ArmSimdFrintMode(opc, u, sz_hi) >= 0) {
                hr[i] = fp_exact::FpRoundInt<uint16_t>(ha[i], ArmSimdFrintMode(opc, u, sz_hi), st.fpcr, st.fpsr);
            } else if (opc == 0x0Cu && !u && sz_hi) { is_int_out = true; hr[i] = fp_exact::FpCompareCond<uint16_t>(ha[i], 0u, 2, st.fpcr, st.fpsr) ? 0xFFFFu : 0u; }
            else if (opc == 0x0Cu && u && sz_hi)  { is_int_out = true; hr[i] = fp_exact::FpCompareCond<uint16_t>(ha[i], 0u, 1, st.fpcr, st.fpsr) ? 0xFFFFu : 0u; }
            else if (opc == 0x0Du && !u && sz_hi) { is_int_out = true; hr[i] = fp_exact::FpCompareCond<uint16_t>(ha[i], 0u, 0, st.fpcr, st.fpsr) ? 0xFFFFu : 0u; }
            else if (opc == 0x0Du && u && sz_hi)  { is_int_out = true; hr[i] = fp_exact::FpCompareCond<uint16_t>(ha[i], 0u, 5, st.fpcr, st.fpsr) ? 0xFFFFu : 0u; }
            else if (opc == 0x0Eu && !u && sz_hi) { is_int_out = true; hr[i] = fp_exact::FpCompareCond<uint16_t>(ha[i], 0u, 6, st.fpcr, st.fpsr) ? 0xFFFFu : 0u; }
            else { sr.ok = false; return sr; }
        }
        std::memset(st.v[rd], 0, 16);
        std::memcpy(st.v[rd], hr, static_cast<size_t>(n * 2));
        sr.v_rd = rd;
        if (!is_int_out) sr.nan_out_kind = is_scalar ? 5u : 6u;
        return sr;
    }

    // 20. NEON AdvSIMD 3-same (int/logic/FP)
    if ((insn & 0x9F200400u) == 0x0E200400u) {
        const bool q = ((insn >> 30) & 1u) != 0u;
        const bool u = ((insn >> 29) & 1u) != 0u;
        const uint32_t sz = (insn >> 22) & 3u;
        const uint32_t rm = (insn >> 16) & 31u;
        const uint32_t opc = (insn >> 11) & 0x1Fu;
        const uint32_t rn = (insn >> 5) & 31u;
        const uint32_t rd = insn & 31u;
        const uint32_t total_b = q ? 16u : 8u;
        uint8_t a[16], b[16], d[16], out[16]{};
        std::memcpy(a, st.v[rn], 16);
        std::memcpy(b, st.v[rm], 16);
        std::memcpy(d, st.v[rd], 16);

        // Bitwise ops (opc == 3)
        if (opc == 3u) {
            sr.raw_v_read_mask = (1u << rn) | (1u << rm) | ((u && sz != 0u) ? (1u << rd) : 0u);
            for (uint32_t i = 0; i < total_b; ++i) {
                if (!u && sz == 0u) out[i] = a[i] & b[i];
                else if (!u && sz == 1u) out[i] = a[i] & ~b[i];
                else if (!u && sz == 2u) out[i] = a[i] | b[i];
                else if (!u && sz == 3u) out[i] = a[i] | ~b[i];
                else if (u && sz == 0u) out[i] = a[i] ^ b[i];
                else if (u && sz == 1u) out[i] = (d[i] & a[i]) | (~d[i] & b[i]);
                else if (u && sz == 2u) out[i] = (b[i] & a[i]) | (~b[i] & d[i]);
                else out[i] = (~b[i] & a[i]) | (b[i] & d[i]);
            }
            std::memcpy(st.v[rd], out, 16);
            sr.v_rd = rd;
            return sr;
        }
        // Integer 3-same (incl. SQADD/UQADD/SQSUB/UQSUB/SQSHL/UQSHL/SQRSHL/UQRSHL/SQDMULH/SQRDMULH + FPSR.QC)
        if (opc == 0x10u || opc == 0x13u || opc == 0x12u || opc == 0x06u || opc == 0x07u ||
            opc == 0x11u || opc == 0x0Cu || opc == 0x0Du || opc == 0x01u || opc == 0x05u ||
            opc == 0x0Eu || opc == 0x08u || opc == 0x09u || opc == 0x0Au || opc == 0x0Bu ||
            opc == 0x16u) {
            if (sz == 3u && !q) { sr.ok = false; return sr; }
            if (opc == 0x16u && sz != 1u && sz != 2u) { sr.ok = false; return sr; }
            sr.raw_v_read_mask = (1u << rn) | (1u << rm) | ((opc == 0x12u) ? (1u << rd) : 0u);
            const uint32_t esz = 1u << sz;
            const uint32_t bits = esz * 8u;
            const uint64_t mask = MaskBits(bits);
            const __int128 smin = -(static_cast<__int128>(1) << (bits - 1u));
            const __int128 smax = (static_cast<__int128>(1) << (bits - 1u)) - 1;
            const uint32_t n = total_b / esz;
            bool saturated = false;
            for (uint32_t i = 0; i < n; ++i) {
                uint64_t ua = 0, ub = 0, ud = 0;
                std::memcpy(&ua, a + i * esz, esz);
                std::memcpy(&ub, b + i * esz, esz);
                std::memcpy(&ud, d + i * esz, esz);
                const int64_t sa = SExt(ua, bits), sb = SExt(ub, bits);
                uint64_t res = 0;
                if (opc == 0x10u) res = u ? (ua - ub) : (ua + ub);
                else if (opc == 0x13u && !u) res = ua * ub;
                else if (opc == 0x12u) res = u ? (ud - ua * ub) : (ud + ua * ub);
                else if (opc == 0x06u) res = (u ? (ua > ub) : (sa > sb)) ? mask : 0ull;
                else if (opc == 0x07u) res = (u ? (ua >= ub) : (sa >= sb)) ? mask : 0ull;
                else if (opc == 0x11u && u) res = (ua == ub) ? mask : 0ull;
                else if (opc == 0x0Cu) res = u ? std::max(ua, ub) : static_cast<uint64_t>(std::max(sa, sb));
                else if (opc == 0x0Du) res = u ? std::min(ua, ub) : static_cast<uint64_t>(std::min(sa, sb));
                else if (opc == 0x01u) { // SQADD / UQADD
                    if (u) {
                        if (ua > mask - ub) { res = mask; saturated = true; }
                        else res = ua + ub;
                    } else {
                        const __int128 s = static_cast<__int128>(sa) + sb;
                        if (s > smax) { res = static_cast<uint64_t>(smax); saturated = true; }
                        else if (s < smin) { res = static_cast<uint64_t>(smin); saturated = true; }
                        else res = static_cast<uint64_t>(s);
                    }
                } else if (opc == 0x05u) { // SQSUB / UQSUB
                    if (u) {
                        if (ua < ub) { res = 0ull; saturated = true; }
                        else res = ua - ub;
                    } else {
                        const __int128 s = static_cast<__int128>(sa) - sb;
                        if (s > smax) { res = static_cast<uint64_t>(smax); saturated = true; }
                        else if (s < smin) { res = static_cast<uint64_t>(smin); saturated = true; }
                        else res = static_cast<uint64_t>(s);
                    }
                } else if (opc == 0x0Eu) {
                    res = u ? (ua >= ub ? ua - ub : ub - ua)
                            : static_cast<uint64_t>(std::abs(static_cast<__int128>(sa) - sb));
                } else if (opc == 0x08u || opc == 0x09u || opc == 0x0Au || opc == 0x0Bu) {
                    const int sh = static_cast<int8_t>(ub & 0xFFu);
                    const bool rounding = (opc == 0x0Au || opc == 0x0Bu);
                    const bool saturating = (opc == 0x09u || opc == 0x0Bu);
                    if (sh >= 0) {
                        if (!saturating) {
                            res = (static_cast<uint32_t>(sh) >= bits) ? 0ull : ((ua << sh) & mask);
                        } else if (u) {
                            if (ua == 0ull) {
                                res = 0ull;
                            } else if (static_cast<uint32_t>(sh) >= bits) {
                                res = mask;
                                saturated = true;
                            } else {
                                const unsigned __int128 val = static_cast<unsigned __int128>(ua) << sh;
                                if (val > mask) { res = mask; saturated = true; }
                                else res = static_cast<uint64_t>(val);
                            }
                        } else {
                            if (sa == 0) {
                                res = 0ull;
                            } else if (static_cast<uint32_t>(sh) >= bits) {
                                res = static_cast<uint64_t>(sa > 0 ? smax : smin);
                                saturated = true;
                            } else {
                                const __int128 val = static_cast<__int128>(
                                    static_cast<unsigned __int128>(static_cast<__int128>(sa)) << sh);
                                if (val > smax) { res = static_cast<uint64_t>(smax); saturated = true; }
                                else if (val < smin) { res = static_cast<uint64_t>(smin); saturated = true; }
                                else res = static_cast<uint64_t>(val);
                            }
                        }
                    } else {
                        const uint32_t rsh = static_cast<uint32_t>(-sh);
                        if (u) {
                            if (rsh < bits) {
                                const unsigned __int128 round = rounding ? (static_cast<unsigned __int128>(1) << (rsh - 1u)) : 0;
                                res = static_cast<uint64_t>((static_cast<unsigned __int128>(ua) + round) >> rsh);
                            } else if (rsh == bits && rounding) {
                                res = (ua >> (bits - 1u)) & 1ull;
                            } else {
                                res = 0ull;
                            }
                        } else {
                            if (rsh < bits) {
                                const __int128 round = rounding ? (static_cast<__int128>(1) << (rsh - 1u)) : 0;
                                res = static_cast<uint64_t>((static_cast<__int128>(sa) + round) >> rsh);
                            } else {
                                res = rounding ? 0ull : static_cast<uint64_t>(sa < 0 ? -1ll : 0ll);
                            }
                        }
                    }
                } else if (opc == 0x16u) { // SQDMULH / SQRDMULH
                    const __int128 round = u ? (static_cast<__int128>(1) << (bits - 1u)) : 0;
                    const __int128 prod = (static_cast<__int128>(sa) * sb * 2 + round) >> bits;
                    if (prod > smax) { res = static_cast<uint64_t>(smax); saturated = true; }
                    else if (prod < smin) { res = static_cast<uint64_t>(smin); saturated = true; }
                    else res = static_cast<uint64_t>(prod);
                } else {
                    sr.ok = false;
                    return sr;
                }
                res &= mask;
                std::memcpy(out + i * esz, &res, esz);
            }
            if (saturated) st.fpsr |= fp_exact::kFpsrQc;
            std::memcpy(st.v[rd], out, 16);
            sr.v_rd = rd;
            return sr;
        }
        // Vector FP 3-same (FADD/FSUB/FMUL/FMLA/FMLS/FDIV/FMAX/FMIN/FMAXNM/FMINNM/FCMEQ/FCMGT/FCMGE)
        const bool is_d = (sz & 1u) != 0u;
        const bool fp_hi = (sz & 2u) != 0u;
        if (is_d && !q) { sr.ok = false; return sr; }
        const uint32_t lanes = is_d ? 2u : (q ? 4u : 2u);
        if (opc == 0x1Au || opc == 0x1Bu || opc == 0x19u || opc == 0x1Fu || opc == 0x1Eu || opc == 0x18u || opc == 0x1Cu) {
            if (is_d) {
                sr.reads_d_regs = true;
                sr.d_read_mask = (1u << rn) | (1u << rm) | ((opc == 0x19u) ? (1u << rd) : 0u);
            }
            bool is_cmp = false;
            for (uint32_t i = 0; i < lanes; ++i) {
                if (!is_d) {
                    uint32_t ua32 = 0, ub32 = 0, ud32 = 0;
                    std::memcpy(&ua32, a + i * 4, 4);
                    std::memcpy(&ub32, b + i * 4, 4);
                    std::memcpy(&ud32, d + i * 4, 4);
                    uint32_t bits_out = 0;
                    if (exact_fp) {
                        if (opc == 0x1Au && !u) bits_out = fp_hi ? fp_exact::FpSub<uint32_t>(ua32, ub32, st.fpcr, st.fpsr) : fp_exact::FpAdd<uint32_t>(ua32, ub32, st.fpcr, st.fpsr);
                        else if (opc == 0x1Bu && u && !fp_hi) bits_out = fp_exact::FpMul<uint32_t>(ua32, ub32, st.fpcr, st.fpsr);
                        else if (opc == 0x19u && !u) bits_out = fp_exact::FpMulAdd<uint32_t>(ud32, fp_hi ? (ua32 ^ 0x80000000u) : ua32, ub32, st.fpcr, st.fpsr);
                        else if (opc == 0x1Fu && u && !fp_hi) bits_out = fp_exact::FpDiv<uint32_t>(ua32, ub32, st.fpcr, st.fpsr);
                        else if (opc == 0x1Eu && !u) bits_out = fp_exact::FpMaxMin<uint32_t>(ua32, ub32, !fp_hi, false, st.fpcr, st.fpsr);
                        else if (opc == 0x18u && !u) bits_out = fp_exact::FpMaxMin<uint32_t>(ua32, ub32, !fp_hi, true, st.fpcr, st.fpsr);
                        else if (opc == 0x1Cu && !u && !fp_hi) { is_cmp = true; bits_out = fp_exact::FpCompareCond<uint32_t>(ua32, ub32, 0, st.fpcr, st.fpsr) ? ~0u : 0u; }
                        else if (opc == 0x1Cu && u) { is_cmp = true; bits_out = fp_exact::FpCompareCond<uint32_t>(ua32, ub32, fp_hi ? 2 : 1, st.fpcr, st.fpsr) ? ~0u : 0u; }
                        else { sr.ok = false; return sr; }
                    } else {
                        float fa = BitsTo<float>(ua32), fb = BitsTo<float>(ub32), fd = BitsTo<float>(ud32);
                        float fr = 0.0f;
                        uint32_t cr = 0;
                        bool raw_bits_out = false;
                        if (opc == 0x1Au && !u) fr = fp_hi ? (fa - fb) : (fa + fb);
                        else if (opc == 0x1Bu && u && !fp_hi) fr = fa * fb;
                        else if (opc == 0x19u && !u) fr = fp_hi ? std::fma(-fa, fb, fd) : std::fma(fa, fb, fd);
                        else if (opc == 0x1Fu && u && !fp_hi) fr = fa / fb;
                        else if (opc == 0x1Eu && !u) { cr = ArmFMinMaxBits32(ua32, ub32, !fp_hi, false); raw_bits_out = true; }
                        else if (opc == 0x18u && !u) { cr = ArmFMinMaxBits32(ua32, ub32, !fp_hi, true); raw_bits_out = true; }
                        else if (opc == 0x1Cu && !u && !fp_hi) { is_cmp = true; cr = (fa == fb) ? ~0u : 0u; }
                        else if (opc == 0x1Cu && u) { is_cmp = true; cr = (fp_hi ? (fa > fb) : (fa >= fb)) ? ~0u : 0u; }
                        else { sr.ok = false; return sr; }
                        bits_out = (is_cmp || raw_bits_out) ? cr : static_cast<uint32_t>(ToBits(fr));
                    }
                    std::memcpy(out + i * 4, &bits_out, 4);
                } else {
                    uint64_t ua64 = 0, ub64 = 0, ud64 = 0;
                    std::memcpy(&ua64, a + i * 8, 8);
                    std::memcpy(&ub64, b + i * 8, 8);
                    std::memcpy(&ud64, d + i * 8, 8);
                    uint64_t bits_out = 0;
                    if (exact_fp) {
                        if (opc == 0x1Au && !u) bits_out = fp_hi ? fp_exact::FpSub<uint64_t>(ua64, ub64, st.fpcr, st.fpsr) : fp_exact::FpAdd<uint64_t>(ua64, ub64, st.fpcr, st.fpsr);
                        else if (opc == 0x1Bu && u && !fp_hi) bits_out = fp_exact::FpMul<uint64_t>(ua64, ub64, st.fpcr, st.fpsr);
                        else if (opc == 0x19u && !u) bits_out = fp_exact::FpMulAdd<uint64_t>(ud64, fp_hi ? (ua64 ^ 0x8000000000000000ull) : ua64, ub64, st.fpcr, st.fpsr);
                        else if (opc == 0x1Fu && u && !fp_hi) bits_out = fp_exact::FpDiv<uint64_t>(ua64, ub64, st.fpcr, st.fpsr);
                        else if (opc == 0x1Eu && !u) bits_out = fp_exact::FpMaxMin<uint64_t>(ua64, ub64, !fp_hi, false, st.fpcr, st.fpsr);
                        else if (opc == 0x18u && !u) bits_out = fp_exact::FpMaxMin<uint64_t>(ua64, ub64, !fp_hi, true, st.fpcr, st.fpsr);
                        else if (opc == 0x1Cu && !u && !fp_hi) { is_cmp = true; bits_out = fp_exact::FpCompareCond<uint64_t>(ua64, ub64, 0, st.fpcr, st.fpsr) ? ~0ull : 0ull; }
                        else if (opc == 0x1Cu && u) { is_cmp = true; bits_out = fp_exact::FpCompareCond<uint64_t>(ua64, ub64, fp_hi ? 2 : 1, st.fpcr, st.fpsr) ? ~0ull : 0ull; }
                        else { sr.ok = false; return sr; }
                    } else {
                        double fa = BitsTo<double>(ua64), fb = BitsTo<double>(ub64), fd = BitsTo<double>(ud64);
                        double fr = 0.0;
                        uint64_t cr = 0;
                        bool raw_bits_out = false;
                        if (opc == 0x1Au && !u) fr = fp_hi ? (fa - fb) : (fa + fb);
                        else if (opc == 0x1Bu && u && !fp_hi) fr = fa * fb;
                        else if (opc == 0x19u && !u) fr = fp_hi ? std::fma(-fa, fb, fd) : std::fma(fa, fb, fd);
                        else if (opc == 0x1Fu && u && !fp_hi) fr = fa / fb;
                        else if (opc == 0x1Eu && !u) { cr = ArmFMinMaxBits64(ua64, ub64, !fp_hi, false); raw_bits_out = true; }
                        else if (opc == 0x18u && !u) { cr = ArmFMinMaxBits64(ua64, ub64, !fp_hi, true); raw_bits_out = true; }
                        else if (opc == 0x1Cu && !u && !fp_hi) { is_cmp = true; cr = (fa == fb) ? ~0ull : 0ull; }
                        else if (opc == 0x1Cu && u) { is_cmp = true; cr = (fp_hi ? (fa > fb) : (fa >= fb)) ? ~0ull : 0ull; }
                        else { sr.ok = false; return sr; }
                        bits_out = (is_cmp || raw_bits_out) ? cr : ToBits(fr);
                    }
                    std::memcpy(out + i * 8, &bits_out, 8);
                }
            }
            std::memcpy(st.v[rd], out, 16);
            sr.v_rd = rd;
            if (!is_cmp) sr.nan_out_kind = is_d ? 4u : 3u;
            return sr;
        }
    }

    // 21. NEON Permute (UZP1/TRN1/ZIP1/UZP2/TRN2/ZIP2: 0x0E000800) & EXT (0x2E000000)
    if ((insn & 0xBF208C00u) == 0x0E000800u) {
        const bool q = ((insn >> 30) & 1u) != 0u;
        const uint32_t sz = (insn >> 22) & 3u;
        const uint32_t rm = (insn >> 16) & 31u;
        const uint32_t opc = (insn >> 12) & 7u;
        const uint32_t rn = (insn >> 5) & 31u;
        const uint32_t rd = insn & 31u;
        if (sz == 3u && !q) { sr.ok = false; return sr; }
        const uint32_t esz = 1u << sz;
        const uint32_t n = (q ? 16u : 8u) / esz;
        uint8_t a[16], b[16], out[16]{};
        std::memcpy(a, st.v[rn], 16);
        std::memcpy(b, st.v[rm], 16);
        auto get = [&](uint32_t idx, bool from_b) { return (from_b ? b : a) + idx * esz; };
        if (opc == 1u || opc == 5u) {
            const uint32_t part = (opc == 5u) ? 1u : 0u;
            for (uint32_t i = 0; i < n; ++i) {
                const uint32_t src_i = 2u * i + part;
                const uint8_t* p = (src_i < n) ? get(src_i, false) : get(src_i - n, true);
                std::memcpy(out + i * esz, p, esz);
            }
        } else if (opc == 2u || opc == 6u) {
            const uint32_t part = (opc == 6u) ? 1u : 0u;
            for (uint32_t i = 0; i < n / 2u; ++i) {
                std::memcpy(out + (2u * i) * esz, get(2u * i + part, false), esz);
                std::memcpy(out + (2u * i + 1u) * esz, get(2u * i + part, true), esz);
            }
        } else if (opc == 3u || opc == 7u) {
            const uint32_t base = (opc == 7u) ? (n / 2u) : 0u;
            for (uint32_t i = 0; i < n / 2u; ++i) {
                std::memcpy(out + (2u * i) * esz, get(base + i, false), esz);
                std::memcpy(out + (2u * i + 1u) * esz, get(base + i, true), esz);
            }
        } else {
            sr.ok = false;
            return sr;
        }
        std::memcpy(st.v[rd], out, 16);
        sr.raw_v_read_mask = (1u << rn) | (1u << rm);
        sr.v_rd = rd;
        return sr;
    }
    if ((insn & 0xBFE08400u) == 0x2E000000u) {
        const bool q = ((insn >> 30) & 1u) != 0u;
        const uint32_t rm = (insn >> 16) & 31u;
        const uint32_t imm4 = (insn >> 11) & 15u;
        const uint32_t rn = (insn >> 5) & 31u;
        const uint32_t rd = insn & 31u;
        const uint32_t n = q ? 16u : 8u;
        if (imm4 >= n) { sr.ok = false; return sr; }
        uint8_t cat[32]{}, out[16]{};
        std::memcpy(cat, st.v[rn], n);
        std::memcpy(cat + n, st.v[rm], n);
        std::memcpy(out, cat + imm4, n);
        std::memcpy(st.v[rd], out, 16);
        sr.raw_v_read_mask = (1u << rn) | (1u << rm);
        sr.v_rd = rd;
        return sr;
    }

    // 22. NEON 2-reg misc (REV16/REV32/REV64/CNT/NOT/ABS/NEG/FABS/FNEG/FSQRT/SCVTF/UCVTF/FCVTZS/FCVTZU/XTN/SQXTUN/SQXTN/UQXTN)
    if ((insn & 0x9F3E0C00u) == 0x0E200800u) {
        const bool q = ((insn >> 30) & 1u) != 0u;
        const bool u = ((insn >> 29) & 1u) != 0u;
        const uint32_t sz = (insn >> 22) & 3u;
        const uint32_t opc = (insn >> 12) & 0x1Fu;
        const uint32_t rn = (insn >> 5) & 31u;
        const uint32_t rd = insn & 31u;
        const uint32_t total_b = q ? 16u : 8u;
        uint8_t a[16], out[16]{};
        std::memcpy(a, st.v[rn], 16);
        if ((opc == 0x00u && sz <= 2u && !(u && sz == 2u)) ||
            (opc == 0x01u && !u && sz == 0u)) { // REV64 / REV32 / REV16
            const uint32_t cont = (opc == 1u) ? 2u : (u ? 4u : 8u);
            const uint32_t elem = 1u << sz;
            for (uint32_t c = 0; c < total_b; c += cont) {
                for (uint32_t ei = 0; ei < cont; ei += elem) {
                    const uint32_t rev_e = cont - elem - ei;
                    for (uint32_t b = 0; b < elem; ++b) {
                        out[c + ei + b] = a[c + rev_e + b];
                    }
                }
            }
            std::memcpy(st.v[rd], out, 16);
            sr.raw_v_read_mask = (1u << rn);
            sr.v_rd = rd;
            return sr;
        }
        if (opc == 5u && sz == 0u) {
            for (uint32_t i = 0; i < total_b; ++i)
                out[i] = u ? static_cast<uint8_t>(~a[i]) : static_cast<uint8_t>(__builtin_popcount(a[i]));
            std::memcpy(st.v[rd], out, 16);
            sr.raw_v_read_mask = (1u << rn);
            sr.v_rd = rd;
            return sr;
        }
        if (opc == 0x0Bu) {
            if (sz == 3u && !q) { sr.ok = false; return sr; }
            const uint32_t esz = 1u << sz;
            const uint32_t bits = esz * 8u;
            for (uint32_t i = 0; i < total_b / esz; ++i) {
                uint64_t uv = 0;
                std::memcpy(&uv, a + i * esz, esz);
                const int64_t sv = SExt(uv, bits);
                const uint64_t r = (u ? static_cast<uint64_t>(-sv) : static_cast<uint64_t>(sv < 0 ? -sv : sv)) & MaskBits(bits);
                std::memcpy(out + i * esz, &r, esz);
            }
            std::memcpy(st.v[rd], out, 16);
            sr.raw_v_read_mask = (1u << rn);
            sr.v_rd = rd;
            return sr;
        }
        if (opc == 0x0Fu && (sz == 2u || sz == 3u)) {
            const bool is_d = (sz == 3u);
            if (is_d && !q) { sr.ok = false; return sr; }
            const uint32_t esz = is_d ? 8u : 4u;
            for (uint32_t i = 0; i < total_b / esz; ++i) {
                if (!is_d) {
                    uint32_t v32 = 0;
                    std::memcpy(&v32, a + i * 4, 4);
                    v32 = u ? (v32 ^ 0x80000000u) : (v32 & 0x7FFFFFFFu);
                    std::memcpy(out + i * 4, &v32, 4);
                } else {
                    uint64_t v64 = 0;
                    std::memcpy(&v64, a + i * 8, 8);
                    v64 = u ? (v64 ^ 0x8000000000000000ull) : (v64 & 0x7FFFFFFFFFFFFFFFull);
                    std::memcpy(out + i * 8, &v64, 8);
                }
            }
            std::memcpy(st.v[rd], out, 16);
            sr.v_rd = rd;
            sr.v_copy_src = rn;
            sr.copy_is_d = is_d;
            return sr;
        }
        if (opc == 0x1Fu && u && (sz == 2u || sz == 3u)) {
            const bool is_d = (sz == 3u);
            if (is_d && !q) { sr.ok = false; return sr; }
            const uint32_t esz = is_d ? 8u : 4u;
            for (uint32_t i = 0; i < total_b / esz; ++i) {
                if (!is_d) {
                    uint32_t v32 = 0; std::memcpy(&v32, a + i * 4, 4);
                    uint32_t r = exact_fp ? fp_exact::FpSqrt<uint32_t>(v32, st.fpcr, st.fpsr)
                                          : static_cast<uint32_t>(ToBits(std::sqrt(BitsTo<float>(v32))));
                    std::memcpy(out + i * 4, &r, 4);
                } else {
                    uint64_t v64 = 0; std::memcpy(&v64, a + i * 8, 8);
                    uint64_t r = exact_fp ? fp_exact::FpSqrt<uint64_t>(v64, st.fpcr, st.fpsr)
                                          : ToBits(std::sqrt(BitsTo<double>(v64)));
                    std::memcpy(out + i * 8, &r, 8);
                }
            }
            std::memcpy(st.v[rd], out, 16);
            if (is_d) { sr.reads_d_regs = true; sr.d_read_mask = (1u << rn); }
            sr.v_rd = rd;
            sr.nan_out_kind = is_d ? 4u : 3u;
            return sr;
        }
        if (opc == 0x1Du && (sz == 0u || sz == 1u)) {
            const bool is_d = (sz == 1u);
            if (is_d && !q) { sr.ok = false; return sr; }
            sr.raw_v_read_mask = (1u << rn);
            const uint32_t esz = is_d ? 8u : 4u;
            for (uint32_t i = 0; i < total_b / esz; ++i) {
                if (!is_d) {
                    uint32_t v32 = 0; std::memcpy(&v32, a + i * 4, 4);
                    uint32_t r = exact_fp ? fp_exact::IntToFp<uint32_t>(v32, 32, 0, u, st.fpcr, st.fpsr)
                                          : static_cast<uint32_t>(ToBits(u ? static_cast<float>(v32) : static_cast<float>(static_cast<int32_t>(v32))));
                    std::memcpy(out + i * 4, &r, 4);
                } else {
                    uint64_t v64 = 0; std::memcpy(&v64, a + i * 8, 8);
                    uint64_t r = exact_fp ? fp_exact::IntToFp<uint64_t>(v64, 64, 0, u, st.fpcr, st.fpsr)
                                          : ToBits(u ? static_cast<double>(v64) : static_cast<double>(static_cast<int64_t>(v64)));
                    std::memcpy(out + i * 8, &r, 8);
                }
            }
            std::memcpy(st.v[rd], out, 16);
            sr.v_rd = rd;
            return sr;
        }
        if (opc == 0x1Bu && (sz == 2u || sz == 3u)) {
            const bool is_d = (sz == 3u);
            if (is_d && !q) { sr.ok = false; return sr; }
            if (is_d) { sr.reads_d_regs = true; sr.d_read_mask = (1u << rn); }
            const uint32_t esz = is_d ? 8u : 4u;
            for (uint32_t i = 0; i < total_b / esz; ++i) {
                if (!is_d) {
                    uint32_t v32 = 0; std::memcpy(&v32, a + i * 4, 4);
                    uint32_t r = exact_fp ? static_cast<uint32_t>(fp_exact::FpToFixed<uint32_t>(v32, 3, 0, u, 32, st.fpcr, st.fpsr))
                                          : static_cast<uint32_t>(ArmFToInt(static_cast<double>(BitsTo<float>(v32)), 3, u, false));
                    std::memcpy(out + i * 4, &r, 4);
                } else {
                    uint64_t v64 = 0; std::memcpy(&v64, a + i * 8, 8);
                    uint64_t r = exact_fp ? fp_exact::FpToFixed<uint64_t>(v64, 3, 0, u, 64, st.fpcr, st.fpsr)
                                          : ArmFToInt(BitsTo<double>(v64), 3, u, true);
                    std::memcpy(out + i * 8, &r, 8);
                }
            }
            std::memcpy(st.v[rd], out, 16);
            sr.v_rd = rd;
            return sr;
        }
        if ((opc == 0x12u || opc == 0x14u) && sz <= 2u) { // XTN/SQXTUN/SQXTN/UQXTN (and *2 when Q=1) + FPSR.QC
            const uint32_t dst_esz = 1u << sz;
            const uint32_t src_esz = dst_esz * 2u;
            const uint32_t dst_bits = dst_esz * 8u;
            const uint32_t src_bits = src_esz * 8u;
            const uint64_t dst_mask = MaskBits(dst_bits);
            const int64_t smin = -(1ll << (dst_bits - 1u));
            const int64_t smax = (1ll << (dst_bits - 1u)) - 1ll;
            const uint32_t lanes = 8u / dst_esz;
            uint8_t dst_full[16]{};
            if (q) std::memcpy(dst_full, st.v[rd], 8);
            const uint32_t base_off = q ? 8u : 0u;
            bool saturated = false;
            for (uint32_t i = 0; i < lanes; ++i) {
                uint64_t uv = 0;
                std::memcpy(&uv, a + i * src_esz, src_esz);
                const int64_t sv = SExt(uv, src_bits);
                uint64_t r = 0;
                if (opc == 0x12u && !u) { // XTN
                    r = uv & dst_mask;
                } else if (opc == 0x12u && u) { // SQXTUN
                    if (sv < 0) { r = 0ull; saturated = true; }
                    else if (static_cast<uint64_t>(sv) > dst_mask) { r = dst_mask; saturated = true; }
                    else r = static_cast<uint64_t>(sv);
                } else if (opc == 0x14u && !u) { // SQXTN
                    if (sv < smin) { r = static_cast<uint64_t>(smin) & dst_mask; saturated = true; }
                    else if (sv > smax) { r = static_cast<uint64_t>(smax) & dst_mask; saturated = true; }
                    else r = static_cast<uint64_t>(sv) & dst_mask;
                } else { // UQXTN
                    if (uv > dst_mask) { r = dst_mask; saturated = true; }
                    else r = uv;
                }
                std::memcpy(dst_full + base_off + i * dst_esz, &r, dst_esz);
            }
            if (saturated) st.fpsr |= fp_exact::kFpsrQc;
            std::memcpy(st.v[rd], dst_full, 16);
            sr.raw_v_read_mask = (1u << rn) | (q ? (1u << rd) : 0u);
            sr.v_rd = rd;
            return sr;
        }
    }

    // 22b. NEON AdvSIMD Modified Immediate (MOVI/MVNI/ORR/BIC/FMOV imm)
    if ((insn & 0x9FF80C00u) == 0x0F000400u) {
        const bool q = ((insn >> 30) & 1u) != 0u;
        const uint32_t op = (insn >> 29) & 1u;
        const uint32_t abc = (insn >> 16) & 7u;
        const uint32_t cmode = (insn >> 12) & 0xFu;
        const uint32_t defgh = (insn >> 5) & 0x1Fu;
        const uint32_t rd = insn & 31u;
        const uint32_t imm8 = (abc << 5) | defgh;
        auto expand_imm = [](uint32_t op_v, uint32_t cm, uint32_t i8) -> uint64_t {
            uint64_t v = 0;
            if ((cm & 0x9u) == 0u || (cm & 0x9u) == 1u) {
                const uint32_t sh = (cm & 6u) * 4u;
                const uint32_t w = i8 << sh;
                v = (static_cast<uint64_t>(w) << 32) | w;
            } else if ((cm & 0xCu) == 8u) {
                const uint32_t sh = (cm & 2u) ? 8u : 0u;
                const uint64_t h = static_cast<uint64_t>(i8) << sh;
                v = h | (h << 16) | (h << 32) | (h << 48);
            } else if ((cm & 0xEu) == 12u) {
                const uint32_t sh = (cm & 1u) ? 16u : 8u;
                const uint32_t w = (i8 << sh) | ((1u << sh) - 1u);
                v = (static_cast<uint64_t>(w) << 32) | w;
            } else if (cm == 14u) {
                if (op_v == 0u) {
                    const uint64_t b = i8;
                    v = b * 0x0101010101010101ull;
                } else {
                    for (unsigned k = 0; k < 8u; ++k)
                        if ((i8 >> k) & 1u) v |= (0xFFull << (k * 8u));
                }
            } else if (cm == 15u) {
                const uint64_t sign = (i8 >> 7) & 1u;
                const uint64_t not_b = ((i8 >> 6) & 1u) ^ 1u;
                const uint64_t b = (i8 >> 6) & 1u;
                const uint64_t cdefgh = i8 & 0x3Fu;
                if (op_v == 0u) {
                    const uint32_t rep = b ? 0x1Fu : 0u;
                    const uint32_t w = static_cast<uint32_t>((sign << 31) | (not_b << 30) | (rep << 25) | (cdefgh << 19));
                    v = (static_cast<uint64_t>(w) << 32) | w;
                } else {
                    const uint64_t rep = b ? 0xFFull : 0ull;
                    v = (sign << 63) | (not_b << 62) | (rep << 54) | (cdefgh << 48);
                }
            }
            return v;
        };
        const uint64_t imm64 = expand_imm(op, cmode, imm8);
        const bool is_orr = (op == 0u && (cmode == 1u || cmode == 3u || cmode == 5u || cmode == 7u || cmode == 9u || cmode == 11u));
        const bool is_bic = (op == 1u && (cmode == 1u || cmode == 3u || cmode == 5u || cmode == 7u || cmode == 9u || cmode == 11u));
        const bool is_mvni = (op == 1u && !is_bic && cmode < 14u);
        const uint64_t val = is_mvni ? ~imm64 : imm64;
        if (is_orr || is_bic) {
            sr.raw_v_read_mask = (1u << rd);
            st.v[rd][0] = is_orr ? (st.v[rd][0] | val) : (st.v[rd][0] & ~val);
            st.v[rd][1] = q ? (is_orr ? (st.v[rd][1] | val) : (st.v[rd][1] & ~val)) : 0ull;
        } else {
            st.v[rd][0] = val;
            st.v[rd][1] = q ? val : 0ull;
        }
        sr.v_rd = rd;
        return sr;
    }

    // 22c. NEON AdvSIMD Three Different (ADDL/SUBL/ADDW/SUBW/MULL/MLAL/MLSL/ADDHN/SUBHN)
    if ((insn & 0x9F200C00u) == 0x0E200000u) {
        const bool q = ((insn >> 30) & 1u) != 0u;
        const bool u = ((insn >> 29) & 1u) != 0u;
        const uint32_t sz = (insn >> 22) & 3u;
        const uint32_t rm = (insn >> 16) & 31u;
        const uint32_t opc = (insn >> 12) & 0xFu;
        const uint32_t rn = (insn >> 5) & 31u;
        const uint32_t rd = insn & 31u;
        if (sz <= 2u && (opc == 0u || opc == 1u || opc == 2u || opc == 3u ||
                         opc == 4u || opc == 6u || opc == 8u || opc == 10u || opc == 12u)) {
            sr.raw_v_read_mask = (1u << rn) | (1u << rm) | ((opc == 4u || opc == 6u || opc == 8u || opc == 10u) ? (1u << rd) : 0u);
            const uint32_t esz = 1u << sz;
            const uint32_t wesz = esz * 2u;
            const uint32_t bits = esz * 8u;
            const uint32_t wbits = wesz * 8u;
            const uint64_t wmask = MaskBits(wbits);
            const uint32_t lanes = 8u / esz;
            uint8_t a[16], b[16], d[16], out[16]{};
            std::memcpy(a, st.v[rn], 16);
            std::memcpy(b, st.v[rm], 16);
            std::memcpy(d, st.v[rd], 16);
            if (opc == 4u || opc == 6u) {
                if (q) std::memcpy(out, d, 8);
                const uint32_t dst_off = q ? 8u : 0u;
                const uint64_t round_c = u ? (1ull << (bits - 1u)) : 0ull;
                for (uint32_t i = 0; i < lanes; ++i) {
                    uint64_t wa = 0, wb = 0;
                    std::memcpy(&wa, a + i * wesz, wesz);
                    std::memcpy(&wb, b + i * wesz, wesz);
                    const uint64_t res = (opc == 4u) ? ((wa + wb + round_c) >> bits)
                                                     : ((wa - wb + round_c) >> bits);
                    const uint64_t masked = res & MaskBits(bits);
                    std::memcpy(out + dst_off + i * esz, &masked, esz);
                }
            } else {
                const uint32_t src_off = q ? 8u : 0u;
                for (uint32_t i = 0; i < lanes; ++i) {
                    uint64_t ua = 0, ub = 0, ud = 0;
                    if (opc == 1u || opc == 3u) {
                        std::memcpy(&ua, a + i * wesz, wesz);
                    } else {
                        std::memcpy(&ua, a + src_off + i * esz, esz);
                        if (!u) ua = static_cast<uint64_t>(SExt(ua, bits));
                    }
                    std::memcpy(&ub, b + src_off + i * esz, esz);
                    if (!u) ub = static_cast<uint64_t>(SExt(ub, bits));
                    std::memcpy(&ud, d + i * wesz, wesz);
                    uint64_t r = 0;
                    if (opc == 0u || opc == 1u) r = (ua + ub) & wmask;
                    else if (opc == 2u || opc == 3u) r = (ua - ub) & wmask;
                    else if (opc == 12u) r = (ua * ub) & wmask;
                    else if (opc == 8u) r = (ud + ua * ub) & wmask;
                    else r = (ud - ua * ub) & wmask;
                    std::memcpy(out + i * wesz, &r, wesz);
                }
            }
            std::memcpy(st.v[rd], out, 16);
            sr.v_rd = rd;
            return sr;
        }
    }

    // 23. NEON AdvSIMD Copy (DUP general/element, INS general/element, UMOV, SMOV)
    if ((insn & 0x9FE08400u) == 0x0E000400u) {
        const bool q = ((insn >> 30) & 1u) != 0u;
        const uint32_t op = (insn >> 29) & 1u;
        const uint32_t imm5 = (insn >> 16) & 0x1Fu;
        const uint32_t imm4 = (insn >> 11) & 0xFu;
        const uint32_t rn = (insn >> 5) & 31u;
        const uint32_t rd = insn & 31u;
        if (imm5 == 0u) { sr.ok = false; return sr; }
        const uint32_t tz = static_cast<uint32_t>(__builtin_ctz(imm5));
        if (tz > 3u) { sr.ok = false; return sr; }
        const uint32_t esz = 1u << tz;
        const uint32_t idx = imm5 >> (tz + 1u);
        const uint32_t total_b = q ? 16u : 8u;
        uint8_t src_v[16], dst_v[16];
        std::memcpy(src_v, st.v[rn], 16);
        std::memcpy(dst_v, st.v[rd], 16);
        if (op == 0u && imm4 == 0u) {
            if (idx * esz >= 16u || (tz == 3u && !q)) { sr.ok = false; return sr; }
            sr.raw_v_read_mask = (1u << rn);
            uint8_t out[16]{};
            for (uint32_t off = 0; off < total_b; off += esz) std::memcpy(out + off, src_v + idx * esz, esz);
            std::memcpy(st.v[rd], out, 16);
            sr.v_rd = rd;
            return sr;
        }
        if (op == 0u && imm4 == 1u) {
            if (tz == 3u && !q) { sr.ok = false; return sr; }
            const uint64_t val = st.ReadX(rn);
            uint8_t out[16]{};
            for (uint32_t off = 0; off < total_b; off += esz) std::memcpy(out + off, &val, esz);
            std::memcpy(st.v[rd], out, 16);
            sr.v_rd = rd;
            return sr;
        }
        if (op == 0u && imm4 == 3u && q) {
            if (idx * esz >= 16u) { sr.ok = false; return sr; }
            sr.raw_v_read_mask = (1u << rd);
            const uint64_t val = st.ReadX(rn);
            std::memcpy(dst_v + idx * esz, &val, esz);
            std::memcpy(st.v[rd], dst_v, 16);
            sr.v_rd = rd;
            return sr;
        }
        if (op == 0u && (imm4 == 5u || imm4 == 7u)) {
            if (idx * esz >= 16u) { sr.ok = false; return sr; }
            sr.raw_v_read_mask = (1u << rn);
            uint64_t v = 0;
            std::memcpy(&v, src_v + idx * esz, esz);
            if (imm4 == 5u) v = static_cast<uint64_t>(SExt(v, esz * 8u));
            st.WriteX(rd, v, q);
            return sr;
        }
        if (op == 1u && q) {
            const uint32_t src_idx = imm4 >> tz;
            if (idx * esz >= 16u || src_idx * esz >= 16u) { sr.ok = false; return sr; }
            sr.raw_v_read_mask = (1u << rn) | (1u << rd);
            std::memcpy(dst_v + idx * esz, src_v + src_idx * esz, esz);
            std::memcpy(st.v[rd], dst_v, 16);
            sr.v_rd = rd;
            return sr;
        }
    }

    // 24. NEON AdvSIMD Shift by Immediate (SHL/SSHR/USHR/SSRA/USRA/SRSHR/URSHR)
    if ((insn & 0x9F800400u) == 0x0F000400u) {
        const bool q = ((insn >> 30) & 1u) != 0u;
        const bool u = ((insn >> 29) & 1u) != 0u;
        const uint32_t immh = (insn >> 19) & 0xFu;
        const uint32_t immb = (insn >> 16) & 7u;
        const uint32_t opc = (insn >> 11) & 0x1Fu;
        const uint32_t rn = (insn >> 5) & 31u;
        const uint32_t rd = insn & 31u;
        if (immh != 0u && (opc == 0x0Au || opc == 0x00u || opc == 0x02u || opc == 0x04u)) {
            const uint32_t sz = 31u - static_cast<uint32_t>(__builtin_clz(immh));
            if (sz == 3u && !q) { sr.ok = false; return sr; }
            const uint32_t esz = 1u << sz;
            const uint32_t bits = esz * 8u;
            const uint64_t mask = MaskBits(bits);
            const uint32_t imm7 = (immh << 3) | immb;
            const uint32_t shl = imm7 - bits;
            const uint32_t shr = (bits * 2u) - imm7;
            const uint32_t n = (q ? 16u : 8u) / esz;
            uint8_t a[16], d[16], out[16]{};
            std::memcpy(a, st.v[rn], 16);
            std::memcpy(d, st.v[rd], 16);
            for (uint32_t i = 0; i < n; ++i) {
                uint64_t ua = 0, ud = 0;
                std::memcpy(&ua, a + i * esz, esz);
                std::memcpy(&ud, d + i * esz, esz);
                const int64_t sa = SExt(ua, bits);
                uint64_t r = 0;
                if (opc == 0x0Au && !u) {
                    r = (ua << shl) & mask;
                } else if (opc == 0x00u) {
                    if (u) r = (shr >= bits) ? 0ull : (ua >> shr);
                    else r = (shr >= bits) ? (sa < 0 ? mask : 0ull) : (static_cast<uint64_t>(sa >> shr) & mask);
                } else if (opc == 0x02u) {
                    uint64_t shv = u ? ((shr >= bits) ? 0ull : (ua >> shr))
                                     : ((shr >= bits) ? (sa < 0 ? mask : 0ull) : (static_cast<uint64_t>(sa >> shr) & mask));
                    r = (ud + shv) & mask;
                } else if (opc == 0x04u) {
                    if (u) {
                        const unsigned __int128 num = static_cast<unsigned __int128>(ua) + (static_cast<unsigned __int128>(1) << (shr - 1u));
                        r = static_cast<uint64_t>(num >> shr) & mask;
                    } else {
                        const __int128 num = static_cast<__int128>(sa) + (static_cast<__int128>(1) << (shr - 1u));
                        r = static_cast<uint64_t>(num >> shr) & mask;
                    }
                } else {
                    sr.ok = false;
                    return sr;
                }
                std::memcpy(out + i * esz, &r, esz);
            }
            std::memcpy(st.v[rd], out, 16);
            sr.raw_v_read_mask = (1u << rn) | ((opc == 0x02u) ? (1u << rd) : 0u);
            sr.v_rd = rd;
            return sr;
        }
    }

    // 25. NEON AdvSIMD Vector x Indexed Element (FMUL/FMLA/FMLS, MUL/MLA/MLS)
    if ((insn & 0x9F000400u) == 0x0F000000u) {
        const bool q = ((insn >> 30) & 1u) != 0u;
        const bool u = ((insn >> 29) & 1u) != 0u;
        const uint32_t sz = (insn >> 22) & 3u;
        const uint32_t L = (insn >> 21) & 1u;
        const uint32_t M = (insn >> 20) & 1u;
        const uint32_t rm_low = (insn >> 16) & 0xFu;
        const uint32_t opc = (insn >> 12) & 0xFu;
        const uint32_t H = (insn >> 11) & 1u;
        const uint32_t rn = (insn >> 5) & 31u;
        const uint32_t rd = insn & 31u;
        uint8_t a[16], d[16], out[16]{};
        std::memcpy(a, st.v[rn], 16);
        std::memcpy(d, st.v[rd], 16);
        if (!u && (opc == 0x9u || opc == 0x1u || opc == 0x5u) && (sz == 2u || (sz == 3u && q))) {
            const bool is_d = (sz == 3u);
            const uint32_t rm = (M << 4) | rm_low;
            const uint32_t eidx = is_d ? H : ((H << 1) | L);
            if (is_d) {
                sr.reads_d_regs = true;
                sr.d_read_mask = (1u << rn) | (1u << rm) | ((opc != 0x9u) ? (1u << rd) : 0u);
            }
            uint8_t b[16];
            std::memcpy(b, st.v[rm], 16);
            const uint32_t lanes = is_d ? 2u : (q ? 4u : 2u);
            for (uint32_t i = 0; i < lanes; ++i) {
                if (!is_d) {
                    uint32_t ua = 0, ub = 0, ud = 0, r = 0;
                    std::memcpy(&ua, a + i * 4, 4);
                    std::memcpy(&ub, b + eidx * 4, 4);
                    std::memcpy(&ud, d + i * 4, 4);
                    if (exact_fp) {
                        r = (opc == 0x9u) ? fp_exact::FpMul<uint32_t>(ua, ub, st.fpcr, st.fpsr)
                                          : fp_exact::FpMulAdd<uint32_t>(ud, (opc == 0x1u) ? ua : (ua ^ 0x80000000u), ub, st.fpcr, st.fpsr);
                    } else {
                        float fa = BitsTo<float>(ua), fb = BitsTo<float>(ub), fd = BitsTo<float>(ud);
                        float fr = (opc == 0x9u) ? (fa * fb) : (opc == 0x1u ? std::fma(fa, fb, fd) : std::fma(-fa, fb, fd));
                        r = static_cast<uint32_t>(ToBits(fr));
                    }
                    std::memcpy(out + i * 4, &r, 4);
                } else {
                    uint64_t ua = 0, ub = 0, ud = 0, r = 0;
                    std::memcpy(&ua, a + i * 8, 8);
                    std::memcpy(&ub, b + eidx * 8, 8);
                    std::memcpy(&ud, d + i * 8, 8);
                    if (exact_fp) {
                        r = (opc == 0x9u) ? fp_exact::FpMul<uint64_t>(ua, ub, st.fpcr, st.fpsr)
                                          : fp_exact::FpMulAdd<uint64_t>(ud, (opc == 0x1u) ? ua : (ua ^ 0x8000000000000000ull), ub, st.fpcr, st.fpsr);
                    } else {
                        double fa = BitsTo<double>(ua), fb = BitsTo<double>(ub), fd = BitsTo<double>(ud);
                        double fr = (opc == 0x9u) ? (fa * fb) : (opc == 0x1u ? std::fma(fa, fb, fd) : std::fma(-fa, fb, fd));
                        r = ToBits(fr);
                    }
                    std::memcpy(out + i * 8, &r, 8);
                }
            }
            std::memcpy(st.v[rd], out, 16);
            sr.v_rd = rd;
            sr.nan_out_kind = is_d ? 4u : 3u;
            return sr;
        }
        if (((!u && opc == 0x8u) || (u && (opc == 0x0u || opc == 0x4u))) && (sz == 1u || sz == 2u)) {
            const uint32_t esz = 1u << sz;
            const uint64_t mask = MaskBits(esz * 8u);
            const uint32_t rm = (sz == 1u) ? rm_low : ((M << 4) | rm_low);
            const uint32_t eidx = (sz == 1u) ? ((H << 2) | (L << 1) | M) : ((H << 1) | L);
            uint8_t b[16];
            std::memcpy(b, st.v[rm], 16);
            uint64_t eb = 0;
            std::memcpy(&eb, b + eidx * esz, esz);
            const uint32_t lanes = (q ? 16u : 8u) / esz;
            for (uint32_t i = 0; i < lanes; ++i) {
                uint64_t ea = 0, ed = 0;
                std::memcpy(&ea, a + i * esz, esz);
                std::memcpy(&ed, d + i * esz, esz);
                uint64_t r = 0;
                if (!u && opc == 0x8u) r = (ea * eb) & mask;
                else if (opc == 0x0u) r = (ed + ea * eb) & mask;
                else r = (ed - ea * eb) & mask;
                std::memcpy(out + i * esz, &r, esz);
            }
            std::memcpy(st.v[rd], out, 16);
            sr.raw_v_read_mask = (1u << rn) | (1u << rm) | (u ? (1u << rd) : 0u);
            sr.v_rd = rd;
            return sr;
        }
    }

    sr.ok = false;
    return sr;
}

// ---------- Instruction Generators ----------

uint32_t GenAlu(Rng& rng) {
    const uint32_t is64 = rng.Coin() ? (1u << 31) : 0u;
    const uint32_t rd = PickGpr(rng, true);
    const uint32_t rn = PickGpr(rng, true);
    const uint32_t rm = PickGpr(rng, true);
    switch (rng.Range(8)) {
    case 0: {
        const uint32_t sub = rng.Coin() ? (1u << 30) : 0u;
        const uint32_t setf = rng.Coin() ? (1u << 29) : 0u;
        const uint32_t sh = rng.Coin() ? (1u << 22) : 0u;
        const uint32_t imm12 = rng.Range(4096);
        const uint32_t safe_rd = setf ? rd : PickGpr(rng, false);
        const uint32_t safe_rn = (rn == 31u) ? PickGpr(rng, false) : rn;
        return is64 | sub | setf | 0x11000000u | sh | (imm12 << 10) | (safe_rn << 5) | safe_rd;
    }
    case 1: {
        const uint32_t sub = rng.Coin() ? (1u << 30) : 0u;
        const uint32_t setf = rng.Coin() ? (1u << 29) : 0u;
        const uint32_t stype = rng.Range(3);
        const uint32_t imm6 = rng.Range(is64 ? 64u : 32u);
        return is64 | sub | setf | 0x0B000000u | (stype << 22) | (rm << 16) | (imm6 << 10) | (rn << 5) | rd;
    }
    case 2: {
        const uint32_t sub = rng.Coin() ? (1u << 30) : 0u;
        const uint32_t setf = rng.Coin() ? (1u << 29) : 0u;
        const uint32_t opt = rng.Range(8);
        const uint32_t imm3 = rng.Range(5);
        const uint32_t safe_rd = setf ? rd : PickGpr(rng, false);
        const uint32_t safe_rn = (rn == 31u) ? PickGpr(rng, false) : rn;
        return is64 | sub | setf | 0x0B200000u | (rm << 16) | (opt << 13) | (imm3 << 10) | (safe_rn << 5) | safe_rd;
    }
    case 3: {
        const uint32_t sub = rng.Coin() ? (1u << 30) : 0u;
        const uint32_t setf = rng.Coin() ? (1u << 29) : 0u;
        return is64 | sub | setf | 0x1A000000u | (rm << 16) | (rn << 5) | rd;
    }
    case 4: {
        const uint32_t opc = rng.Range(4);
        const uint32_t stype = rng.Range(4);
        const uint32_t inv = rng.Coin() ? (1u << 21) : 0u;
        const uint32_t imm6 = rng.Range(is64 ? 64u : 32u);
        return is64 | (opc << 29) | 0x0A000000u | (stype << 22) | inv | (rm << 16) | (imm6 << 10) | (rn << 5) | rd;
    }
    case 5: {
        constexpr uint32_t kOpcs[3] = {0u, 2u, 3u};
        const uint32_t opc = kOpcs[rng.Range(3)];
        const uint32_t hw = rng.Range(is64 ? 4u : 2u);
        const uint32_t imm16 = rng.Range(65536);
        return is64 | (opc << 29) | 0x12800000u | (hw << 21) | (imm16 << 5) | rd;
    }
    case 6: {
        const bool b64 = (is64 != 0u);
        const uint32_t opc = rng.Range(4);
        const uint32_t len = 1u + rng.Range(b64 ? 6u : 5u);
        const uint32_t esize = 1u << len;
        const uint32_t s = rng.Range(esize - 1u);
        const uint32_t r = rng.Range(esize);
        const uint32_t n = (esize == 64u) ? 1u : 0u;
        const uint32_t imms = ((~((esize << 1) - 1u)) & 0x3Fu) | s;
        const uint32_t safe_rd = (opc == 3u) ? rd : PickGpr(rng, false);
        return is64 | (opc << 29) | 0x12000000u | (n << 22) | (r << 16) | (imms << 10) | (rn << 5) | safe_rd;
    }
    default: {
        const uint32_t op = is64 ? rng.Range(6) : (rng.Range(5) == 3 ? 4u : rng.Range(6));
        const uint32_t safe_op = (!is64 && op == 3u) ? 2u : op;
        return is64 | 0x5AC00000u | (safe_op << 10) | (rn << 5) | rd;
    }
    }
}

uint32_t GenBitfield(Rng& rng) {
    const bool b64 = rng.Coin();
    const uint32_t is64 = b64 ? (1u << 31) : 0u;
    const uint32_t rd = PickGpr(rng, true);
    const uint32_t rn = PickGpr(rng, true);
    const uint32_t rm = PickGpr(rng, true);
    switch (rng.Range(4)) {
    case 0:
    case 1: {
        const uint32_t opc = rng.Range(3);
        const uint32_t n = b64 ? (1u << 22) : 0u;
        const uint32_t w = b64 ? 64u : 32u;
        const uint32_t immr = rng.Range(w);
        const uint32_t imms = rng.Range(w);
        return is64 | (opc << 29) | 0x13000000u | n | (immr << 16) | (imms << 10) | (rn << 5) | rd;
    }
    case 2: {
        const uint32_t n = b64 ? (1u << 22) : 0u;
        const uint32_t imms = rng.Range(b64 ? 64u : 32u);
        const uint32_t rm2 = rng.Coin() ? rn : rm;
        return is64 | 0x13800000u | n | (rm2 << 16) | (imms << 10) | (rn << 5) | rd;
    }
    default: {
        const uint32_t op2 = 8u + rng.Range(4);
        return is64 | 0x1AC00000u | (rm << 16) | (op2 << 10) | (rn << 5) | rd;
    }
    }
}

uint32_t GenMulDiv(Rng& rng) {
    const bool b64 = rng.Coin();
    const uint32_t is64 = b64 ? (1u << 31) : 0u;
    const uint32_t rd = PickGpr(rng, true);
    const uint32_t rn = PickGpr(rng, true);
    const uint32_t rm = PickGpr(rng, true);
    const uint32_t ra = PickGpr(rng, true);
    switch (rng.Range(6)) {
    case 0: return is64 | 0x1B000000u | (rm << 16) | (rng.Coin() ? (1u << 15) : 0u) | (ra << 10) | (rn << 5) | rd;
    case 1: return 0x9B200000u | (rm << 16) | (rng.Coin() ? (1u << 15) : 0u) | (ra << 10) | (rn << 5) | rd;
    case 2: return 0x9BA00000u | (rm << 16) | (rng.Coin() ? (1u << 15) : 0u) | (ra << 10) | (rn << 5) | rd;
    case 3: return 0x9B407C00u | (rm << 16) | (rn << 5) | rd;
    case 4: return 0x9BC07C00u | (rm << 16) | (rn << 5) | rd;
    default: return is64 | 0x1AC00800u | (rm << 16) | (rng.Coin() ? (1u << 10) : 0u) | (rn << 5) | rd;
    }
}

uint32_t GenCond(Rng& rng) {
    const uint32_t is64 = rng.Coin() ? (1u << 31) : 0u;
    const uint32_t rd = PickGpr(rng, true);
    const uint32_t rn = PickGpr(rng, true);
    const uint32_t rm = PickGpr(rng, true);
    const uint32_t cond = rng.Range(16);
    if (rng.Range(3) == 0) {
        const uint32_t sub = rng.Coin() ? (1u << 30) : 0u;
        const uint32_t is_imm = rng.Coin() ? (1u << 11) : 0u;
        const uint32_t rhs = is_imm ? rng.Range(32) : rm;
        const uint32_t nzcv = rng.Range(16);
        return is64 | sub | 0x3A400000u | (rhs << 16) | (cond << 12) | is_imm | (rn << 5) | nzcv;
    }
    const uint32_t inv = rng.Coin() ? (1u << 30) : 0u;
    const uint32_t inc = rng.Coin() ? (1u << 10) : 0u;
    return is64 | inv | 0x1A800000u | (rm << 16) | (cond << 12) | inc | (rn << 5) | rd;
}

uint32_t GenMem(Rng& rng, std::vector<uint32_t>& seq) {
    const bool do_wb = rng.Range(4) == 0;
    uint32_t base_r = kBaseReg;
    if (do_wb) {
        base_r = PickGpr(rng, false);
        const uint32_t off = rng.Range(512);
        seq.push_back(0x91000000u | (off << 10) | (kBaseReg << 5) | base_r);
    }
    const uint32_t kind = rng.Range(5);
    if (kind == 0) {
        const bool is_vec = rng.Range(3) == 0;
        const uint32_t opc = rng.Range(3);
        const bool is_load = (opc == 1u && !is_vec) ? true : rng.Coin();
        uint32_t rt = is_vec ? PickVec(rng) : PickGpr(rng, !is_load);
        uint32_t rt2 = is_vec ? PickVec(rng) : PickGpr(rng, !is_load);
        if (is_load && rt == rt2) rt2 = (rt + 1u) % 28u;
        if (do_wb && !is_vec && (rt == base_r || rt2 == base_r)) {
            rt = (base_r + 1u) % 27u;
            rt2 = (base_r + 2u) % 27u;
        }
        const uint32_t mode = do_wb ? (rng.Coin() ? 1u : 3u) : 2u;
        const int32_t imm7 = static_cast<int32_t>(rng.Range(31)) - 15;
        return (opc << 30) | 0x28000000u | (is_vec ? (1u << 26) : 0u) | (mode << 23) |
               (is_load ? (1u << 22) : 0u) | ((static_cast<uint32_t>(imm7) & 0x7Fu) << 15) |
               (rt2 << 10) | (base_r << 5) | rt;
    }
    if (kind == 1) {
        const bool is_vec = rng.Range(3) == 0;
        const uint32_t size = rng.Range(4);
        uint32_t opc = 0;
        if (is_vec) {
            opc = (size == 0u && rng.Coin()) ? (rng.Coin() ? 2u : 3u) : (rng.Coin() ? 0u : 1u);
        } else {
            const uint32_t choices = (size == 3u) ? 2u : ((size == 2u) ? 3u : 4u);
            opc = rng.Range(choices);
        }
        const bool is_load = is_vec ? ((opc & 1u) != 0u) : (opc != 0u);
        uint32_t rt = is_vec ? PickVec(rng) : PickGpr(rng, !is_load);
        if (do_wb && !is_vec && rt == base_r) rt = (base_r + 1u) % 27u;
        const uint32_t ty = do_wb ? (rng.Coin() ? 1u : 3u) : 0u;
        constexpr int32_t kUnalign[] = {-17, -7, -3, -1, 0, 1, 2, 3, 5, 7, 13, 31, -64, 64};
        const int32_t imm9 = rng.Coin() ? kUnalign[rng.Range(static_cast<uint32_t>(std::size(kUnalign)))]
                                        : (static_cast<int32_t>(rng.Range(255)) - 128);
        return (size << 30) | 0x38000000u | (is_vec ? (1u << 26) : 0u) | (opc << 22) |
               ((static_cast<uint32_t>(imm9) & 0x1FFu) << 12) | (ty << 10) | (base_r << 5) | rt;
    }
    if (kind == 2) {
        uint32_t idx_r = PickGpr(rng, false);
        if (idx_r == base_r) idx_r = (base_r + 1u) % 27u;
        const int32_t idx_v = static_cast<int32_t>(rng.Range(64)) - 32;
        if (idx_v >= 0) seq.push_back(0xD2800000u | (static_cast<uint32_t>(idx_v) << 5) | idx_r);
        else seq.push_back(0x92800000u | (static_cast<uint32_t>(~idx_v) << 5) | idx_r);
        const uint32_t size = rng.Range(4);
        const uint32_t choices = (size == 3u) ? 2u : ((size == 2u) ? 3u : 4u);
        const uint32_t opc = rng.Range(choices);
        const uint32_t rt = PickGpr(rng, opc == 0u);
        const uint32_t opts[3] = {3u, 6u, 7u};
        const uint32_t opt = (idx_v < 0) ? (rng.Coin() ? 6u : 7u) : opts[rng.Range(3)];
        const uint32_t s = rng.Coin() ? (1u << 12) : 0u;
        return (size << 30) | 0x38200800u | (opc << 22) | (idx_r << 16) | (opt << 13) | s | (base_r << 5) | rt;
    }
    const bool is_vec = (kind == 4);
    const uint32_t size = rng.Range(4);
    uint32_t opc = 0;
    if (is_vec) opc = (size == 0u && rng.Coin()) ? (rng.Coin() ? 2u : 3u) : (rng.Coin() ? 0u : 1u);
    else opc = rng.Range((size == 3u) ? 2u : ((size == 2u) ? 3u : 4u));
    const uint32_t rt = is_vec ? PickVec(rng) : PickGpr(rng, opc == 0u);
    const uint32_t imm12 = rng.Range(64);
    return (size << 30) | 0x39000000u | (is_vec ? (1u << 26) : 0u) | (opc << 22) | (imm12 << 10) | (base_r << 5) | rt;
}

void GenAtomicSeq(Rng& rng, std::vector<uint32_t>& seq) {
    // Prepare aligned address in [kMemBase + 256, kMemBase + 3584]
    const uint32_t base_r = PickGpr(rng, false);
    const uint32_t aligned_off = rng.Range(120) * 16u;
    seq.push_back(0x91000000u | (aligned_off << 10) | (kBaseReg << 5) | base_r);
    const uint32_t size = rng.Range(4); // 8, 16, 32, 64-bit (matched size for LDXR/STXR!)
    const uint32_t mode = rng.Range(4);
    if (mode == 0) { // LDXR/LDAXR + [optional CLREX / STR at addr / STR at addr+8] + STXR/STLXR
        uint32_t rt = PickGpr(rng, false);
        if (rt == base_r) rt = (base_r + 1u) % 27u;
        uint32_t rs = PickGpr(rng, false);
        if (rs == base_r || rs == rt) rs = (rt + 1u) % 27u;
        if (rs == base_r) rs = (rs + 1u) % 27u;
        uint32_t tmp = (rs + 1u) % 27u;
        while (tmp == base_r || tmp == rt || tmp == rs) tmp = (tmp + 1u) % 27u;

        const uint32_t acq = rng.Coin() ? (1u << 15) : 0u;
        const uint32_t rel = rng.Coin() ? (1u << 15) : 0u;
        seq.push_back((size << 30) | 0x085F7C00u | acq | (base_r << 5) | rt); // LDXR/LDAXR (size)
        seq.push_back(0x91000400u | (rt << 5) | rt); // add rt, rt, #1
        const uint32_t mon_case = rng.Range(4);
        if (mon_case == 1u) {
            // CLREX clears excl_valid -> STXR must fail (rs = 1)
            seq.push_back(0xD503305Fu);
        } else if (mon_case == 2u) {
            // Unmonitored STR at exact addr with distinct value -> STXR fails via exact-address CAS monitor
            seq.push_back(0x91000800u | (rt << 5) | tmp); // add tmp, rt, #2 (distinct from excl_val)
            seq.push_back((size << 30) | 0x39000000u | (base_r << 5) | tmp); // STR tmp, [base_r, #0]
        } else if (mon_case == 3u) {
            // Unmonitored STR at addr + 8 -> must NOT clobber STXR at addr!
            const uint32_t imm12_plus8 = 8u >> size;
            seq.push_back((size << 30) | 0x39000000u | (imm12_plus8 << 10) | (base_r << 5) | tmp);
        }
        seq.push_back((size << 30) | 0x08007C00u | rel | (rs << 16) | (base_r << 5) | rt); // STXR/STLXR (same size!)
    } else if (mode == 1) { // LSE CAS / CASA / CASL / CASAL (including Rt == XZR, Rs == XZR, Rt == Rs)
        uint32_t rs = PickGpr(rng, true);
        uint32_t rt = PickGpr(rng, true);
        if (rs == base_r) rs = (base_r + 1u) % 27u;
        if (rt == base_r) rt = (base_r + 2u) % 27u;
        if (rng.Range(4) == 0u) rt = 31u; // Rt == XZR
        else if (rng.Range(4) == 0u && rs != 31u) rt = rs; // Rt == Rs
        if (rs != 31u && rng.Coin()) {
            seq.push_back((size << 30) | 0x39400000u | (base_r << 5) | rs);
        }
        const uint32_t l_bit = rng.Coin() ? (1u << 22) : 0u;
        const uint32_t o0_bit = rng.Coin() ? (1u << 15) : 0u;
        seq.push_back((size << 30) | 0x08A07C00u | l_bit | o0_bit | (rs << 16) | (base_r << 5) | rt);
    } else if (mode == 2) { // LSE LDADD..SWP (including Rt == XZR and Rt == Rs)
        const uint32_t opc = rng.Range(9);
        const uint32_t ar = rng.Range(4) << 22;
        uint32_t rs = PickGpr(rng, false);
        if (rs == base_r) rs = (base_r + 1u) % 27u;
        uint32_t rt = PickGpr(rng, true);
        if (rt == base_r) rt = (base_r + 2u) % 27u;
        const uint32_t alias_mode = rng.Range(4);
        if (alias_mode == 0u) rt = 31u; // STADD / SWP XZR
        else if (alias_mode == 1u) rt = rs; // Rt == Rs
        seq.push_back((size << 30) | 0x38200000u | ar | (rs << 16) | (opc << 12) | (base_r << 5) | rt);
    } else { // LDXP/LDAXP + [optional CLREX / STR] + STXP/STLXP
        const uint32_t sz64 = rng.Coin() ? (1u << 30) : 0u;
        uint32_t rt = PickGpr(rng, false);
        if (rt == base_r) rt = (base_r + 1u) % 27u;
        uint32_t rt2 = (rt + 1u) % 27u;
        if (rt2 == base_r) rt2 = (rt2 + 1u) % 27u;
        uint32_t rs = (rt2 + 1u) % 27u;
        if (rs == base_r || rs == rt || rs == rt2) rs = (rs + 1u) % 27u;
        uint32_t tmp = (rs + 1u) % 27u;
        while (tmp == base_r || tmp == rt || tmp == rt2 || tmp == rs) tmp = (tmp + 1u) % 27u;
        const uint32_t acq = rng.Coin() ? (1u << 15) : 0u;
        const uint32_t rel = rng.Coin() ? (1u << 15) : 0u;
        seq.push_back(0x887F0000u | sz64 | acq | (rt2 << 10) | (base_r << 5) | rt);
        seq.push_back(0x91000400u | (rt << 5) | rt);
        seq.push_back(0x91000800u | (rt2 << 5) | rt2);
        const uint32_t clob_mode = rng.Range(4);
        if (clob_mode == 1u) {
            seq.push_back(0xD503305Fu); // CLREX
        } else if (clob_mode == 2u) {
            const uint32_t str_sz = sz64 ? 3u : 2u;
            const uint32_t clob_imm = rng.Coin() ? 1u : 0u;
            seq.push_back(0x91000C00u | (rt << 5) | tmp);
            seq.push_back((str_sz << 30) | 0x39000000u | (clob_imm << 10) | (base_r << 5) | tmp);
        }
        seq.push_back(0x88200000u | sz64 | (rs << 16) | rel | (rt2 << 10) | (base_r << 5) | rt);
    }
}

uint32_t GenFp(Rng& rng, bool exact_fp) {
    const uint32_t ftype = rng.Coin() ? 1u : 0u;
    const uint32_t rd = PickVec(rng);
    const uint32_t rn = PickVec(rng);
    const uint32_t rm = PickVec(rng);
    const uint32_t ra = PickVec(rng);
    switch (rng.Range(7)) {
    case 0: {
        const uint32_t op = rng.Range(9);
        return 0x1E200800u | (ftype << 22) | (rm << 16) | (op << 12) | (rn << 5) | rd;
    }
    case 1: {
        const uint32_t o1 = rng.Coin() ? (1u << 21) : 0u;
        const uint32_t o0 = rng.Coin() ? (1u << 15) : 0u;
        return 0x1F000000u | (ftype << 22) | o1 | (rm << 16) | o0 | (ra << 10) | (rn << 5) | rd;
    }
    case 2: {
        constexpr uint32_t kOps[] = {0, 1, 2, 3, 8, 9, 10, 11, 12, 14, 15};
        const uint32_t op = rng.Range(10) == 0 ? (ftype ? 4u : 5u) : kOps[rng.Range(static_cast<uint32_t>(std::size(kOps)))];
        return 0x1E204000u | (ftype << 22) | (op << 15) | (rn << 5) | rd;
    }
    case 3: {
        const uint32_t is_e = (exact_fp && rng.Coin()) ? 0x10u : 0u;
        return 0x1E202000u | (ftype << 22) | (rm << 16) | (rn << 5) | is_e | (rng.Coin() ? 8u : 0u);
    }
    case 4: {
        const uint32_t is_e = (exact_fp && rng.Coin()) ? 0x10u : 0u;
        return 0x1E200400u | (ftype << 22) | (rm << 16) | (rng.Range(16) << 12) | (rn << 5) | is_e | rng.Range(16);
    }
    case 5:
        return 0x1E200C00u | (ftype << 22) | (rm << 16) | (rng.Range(16) << 12) | (rn << 5) | rd;
    default: {
        const uint32_t is64 = rng.Coin() ? (1u << 31) : 0u;
        if (rng.Coin()) {
            const uint32_t op = rng.Coin() ? 2u : 3u;
            const uint32_t grn = PickGpr(rng, true);
            return is64 | 0x1E200000u | (ftype << 22) | (op << 16) | (grn << 5) | rd;
        } else {
            const uint32_t grd = PickGpr(rng, true);
            const uint32_t mode = rng.Range(5);
            const uint32_t rmode = (mode < 4u) ? mode : 0u;
            const uint32_t op = ((mode == 4u) ? 4u : 0u) | (rng.Coin() ? 1u : 0u);
            return is64 | 0x1E200000u | (ftype << 22) | (rmode << 19) | (op << 16) | (rn << 5) | grd;
        }
    }
    }
}

uint32_t GenFp16(Rng& rng) {
    const uint32_t rd = PickVec(rng);
    const uint32_t rn = PickVec(rng);
    const uint32_t rm = PickVec(rng);
    const uint32_t ra = PickVec(rng);
    switch (rng.Range(7)) {
    case 0: { // Scalar 2-source H (FMUL/FDIV/FADD/FSUB/FMAX/FMIN/FMAXNM/FMINNM/FNMUL)
        const uint32_t op = rng.Range(9);
        return 0x1EE00800u | (rm << 16) | (op << 12) | (rn << 5) | rd;
    }
    case 1: { // Scalar 3-source FMA H (FMADD/FMSUB/FNMADD/FNMSUB)
        const uint32_t o1 = rng.Coin() ? (1u << 21) : 0u;
        const uint32_t o0 = rng.Coin() ? (1u << 15) : 0u;
        return 0x1FC00000u | o1 | (rm << 16) | o0 | (ra << 10) | (rn << 5) | rd;
    }
    case 2: { // Scalar 1-source H (FMOV/FABS/FNEG/FSQRT/FRINT*) + FCVT H<->S/D
        if (rng.Range(3) == 0u) { // FCVT H<->S/D
            switch (rng.Range(4)) {
            case 0: return 0x1E23C000u | (rn << 5) | rd; // FCVT Hd, Sn
            case 1: return 0x1E63C000u | (rn << 5) | rd; // FCVT Hd, Dn
            case 2: return 0x1EE24000u | (rn << 5) | rd; // FCVT Sd, Hn
            default: return 0x1EE2C000u | (rn << 5) | rd; // FCVT Dd, Hn
            }
        }
        constexpr uint32_t kOps[] = {0, 1, 2, 3, 8, 9, 10, 11, 12, 14, 15};
        const uint32_t op = kOps[rng.Range(static_cast<uint32_t>(std::size(kOps)))];
        return 0x1EE04000u | (op << 15) | (rn << 5) | rd;
    }
    case 3: { // FCMP/FCMPE/FCCMP/FCCMPE H
        const uint32_t is_e = rng.Coin() ? 0x10u : 0u;
        if (rng.Coin()) {
            return 0x1EE02000u | (rm << 16) | (rn << 5) | is_e | (rng.Coin() ? 8u : 0u);
        }
        return 0x1EE00400u | (rm << 16) | (rng.Range(16) << 12) | (rn << 5) | is_e | rng.Range(16);
    }
    case 4: { // SCVTF/UCVTF/FCVT* H + FMOV H<->W/X
        const uint32_t is64 = rng.Coin() ? (1u << 31) : 0u;
        const uint32_t sub = rng.Range(4);
        if (sub == 0u) { // SCVTF / UCVTF Hd, Wn/Xn
            const uint32_t op = rng.Coin() ? 2u : 3u;
            const uint32_t grn = PickGpr(rng, true);
            return is64 | 0x1EE00000u | (op << 16) | (grn << 5) | rd;
        }
        if (sub == 1u) { // FCVT* Wd/Xd, Hn
            const uint32_t grd = PickGpr(rng, true);
            const uint32_t mode = rng.Range(5);
            const uint32_t rmode = (mode < 4u) ? mode : 0u;
            const uint32_t op = ((mode == 4u) ? 4u : 0u) | (rng.Coin() ? 1u : 0u);
            return is64 | 0x1EE00000u | (rmode << 19) | (op << 16) | (rn << 5) | grd;
        }
        if (sub == 2u) { // FMOV Hd, Wn/Xn
            const uint32_t grn = PickGpr(rng, true);
            return is64 | 0x1EE70000u | (grn << 5) | rd;
        }
        const uint32_t grd = PickGpr(rng, true);
        return is64 | 0x1EE60000u | (rn << 5) | grd;
    }
    case 5: { // AdvSIMD 3-Same FP16 (4H/8H vector + H scalar)
        const uint32_t q = rng.Coin() ? (1u << 30) : 0u;
        struct Fp16ThreeSameDesc { uint32_t u; uint32_t sz_hi; uint32_t low_opc; bool vec_only; };
        constexpr Fp16ThreeSameDesc kOps[] = {
            {0u, 0u, 2u, false}, // FADD
            {0u, 1u, 2u, false}, // FSUB
            {1u, 0u, 2u, true},  // FADDP
            {1u, 1u, 2u, false}, // FABD
            {1u, 0u, 3u, false}, // FMUL
            {0u, 0u, 3u, false}, // FMULX
            {1u, 0u, 7u, false}, // FDIV
            {0u, 0u, 7u, false}, // FRECPS
            {0u, 1u, 7u, false}, // FRSQRTS
            {0u, 0u, 1u, false}, // FMLA
            {0u, 1u, 1u, false}, // FMLS
            {0u, 0u, 6u, false}, // FMAX
            {0u, 1u, 6u, false}, // FMIN
            {1u, 0u, 6u, true},  // FMAXP
            {1u, 1u, 6u, true},  // FMINP
            {0u, 0u, 0u, false}, // FMAXNM
            {0u, 1u, 0u, false}, // FMINNM
            {1u, 0u, 0u, true},  // FMAXNMP
            {1u, 1u, 0u, true},  // FMINNMP
            {0u, 0u, 4u, false}, // FCMEQ
            {1u, 0u, 4u, false}, // FCMGE
            {1u, 1u, 4u, false}, // FCMGT
            {1u, 0u, 5u, false}, // FACGE
            {1u, 1u, 5u, false}, // FACGT
        };
        const auto& d = kOps[rng.Range(static_cast<uint32_t>(std::size(kOps)))];
        const bool is_scalar = (!d.vec_only && rng.Range(5) == 0u);
        const uint32_t base = is_scalar ? 0x5E400400u : (q | 0x0E400400u);
        return base | (d.u << 29) | (d.sz_hi << 23) | (rm << 16) | (d.low_opc << 11) | (rn << 5) | rd;
    }
    default: { // AdvSIMD 2-Reg Misc FP16 (4H/8H vector + H scalar)
        const uint32_t q = rng.Coin() ? (1u << 30) : 0u;
        struct Fp16MiscDesc { uint32_t u; uint32_t sz_hi; uint32_t opc; bool scalar_only; };
        constexpr Fp16MiscDesc kOps[] = {
            {0u, 1u, 0x0Fu, false}, // FABS
            {1u, 1u, 0x0Fu, false}, // FNEG
            {1u, 1u, 0x1Fu, false}, // FSQRT
            {0u, 1u, 0x1Fu, true},  // FRECPX
            {0u, 1u, 0x1Du, false}, // FRECPE
            {1u, 1u, 0x1Du, false}, // FRSQRTE
            {0u, 0u, 0x1Du, false}, // SCVTF
            {1u, 0u, 0x1Du, false}, // UCVTF
            {0u, 0u, 0x1Au, false}, // FCVTNS
            {1u, 0u, 0x1Au, false}, // FCVTNU
            {0u, 1u, 0x1Au, false}, // FCVTPS
            {1u, 1u, 0x1Au, false}, // FCVTPU
            {0u, 0u, 0x1Bu, false}, // FCVTMS
            {1u, 0u, 0x1Bu, false}, // FCVTMU
            {0u, 1u, 0x1Bu, false}, // FCVTZS
            {1u, 1u, 0x1Bu, false}, // FCVTZU
            {0u, 0u, 0x1Cu, false}, // FCVTAS
            {1u, 0u, 0x1Cu, false}, // FCVTAU
            {0u, 0u, 0x18u, false}, // FRINTN
            {0u, 1u, 0x18u, false}, // FRINTP
            {0u, 0u, 0x19u, false}, // FRINTM
            {0u, 1u, 0x19u, false}, // FRINTZ
            {1u, 0u, 0x18u, false}, // FRINTA
            {1u, 1u, 0x19u, false}, // FRINTI
            {1u, 0u, 0x19u, false}, // FRINTX
            {0u, 1u, 0x0Cu, false}, // FCMGT #0
            {1u, 1u, 0x0Cu, false}, // FCMGE #0
            {0u, 1u, 0x0Du, false}, // FCMEQ #0
            {1u, 1u, 0x0Du, false}, // FCMLE #0
            {0u, 1u, 0x0Eu, false}, // FCMLT #0
        };
        const auto& d = kOps[rng.Range(static_cast<uint32_t>(std::size(kOps)))];
        const bool is_scalar = d.scalar_only || (rng.Range(5) == 0u);
        const uint32_t base = is_scalar ? 0x5E780800u : (q | 0x0E780800u);
        return base | (d.u << 29) | (d.sz_hi << 23) | (d.opc << 12) | (rn << 5) | rd;
    }
    }
}

uint32_t GenNeon(Rng& rng) {
    const uint32_t q = rng.Coin() ? (1u << 30) : 0u;
    const uint32_t rd = PickVec(rng);
    const uint32_t rn = PickVec(rng);
    const uint32_t rm = PickVec(rng);
    switch (rng.Range(13)) {
    case 0: {
        const uint32_t u = rng.Coin() ? (1u << 29) : 0u;
        const uint32_t sz = rng.Range(4);
        return q | u | 0x0E201C00u | (sz << 22) | (rm << 16) | (rn << 5) | rd;
    }
    case 1: { // Integer 3-same (includes saturating SQADD/UQADD/SQSUB/UQSUB/SQSHL/UQSHL/SQRSHL/UQRSHL/SQDMULH/SQRDMULH)
        constexpr uint32_t kOpcs[] = {
            0x10u, 0x13u, 0x12u, 0x06u, 0x07u, 0x11u, 0x0Cu, 0x0Du,
            0x01u, 0x05u, 0x0Eu, 0x08u, 0x09u, 0x0Au, 0x0Bu, 0x16u
        };
        const uint32_t opc = kOpcs[rng.Range(static_cast<uint32_t>(std::size(kOpcs)))];
        uint32_t u = rng.Coin() ? (1u << 29) : 0u;
        if (opc == 0x13u) u = 0u;
        if (opc == 0x11u) u = (1u << 29);
        uint32_t sz = 0;
        if (opc == 0x16u) {
            sz = rng.Coin() ? 1u : 2u;
        } else {
            const bool allows_64 = (opc == 0x10u || opc == 0x06u || opc == 0x07u || opc == 0x11u ||
                                    opc == 0x01u || opc == 0x05u || opc == 0x08u || opc == 0x09u ||
                                    opc == 0x0Au || opc == 0x0Bu);
            sz = rng.Range((allows_64 && q) ? 4u : 3u);
        }
        return q | u | 0x0E200400u | (sz << 22) | (rm << 16) | (opc << 11) | (rn << 5) | rd;
    }
    case 2: {
        const uint32_t is_d = (q && rng.Coin()) ? 1u : 0u;
        const uint32_t choice = rng.Range(11);
        uint32_t u = 0, fp_hi = 0, opc = 0x1Au;
        switch (choice) {
        case 0: opc = 0x1Au; break;
        case 1: opc = 0x1Au; fp_hi = 2u; break;
        case 2: opc = 0x1Bu; u = 1u << 29; break;
        case 3: opc = 0x19u; break;
        case 4: opc = 0x19u; fp_hi = 2u; break;
        case 5: opc = 0x1Fu; u = 1u << 29; break;
        case 6: opc = 0x1Eu; break;
        case 7: opc = 0x1Eu; fp_hi = 2u; break;
        case 8: opc = 0x18u; fp_hi = rng.Coin() ? 2u : 0u; break;
        case 9: opc = 0x1Cu; break;
        default: opc = 0x1Cu; u = 1u << 29; fp_hi = rng.Coin() ? 2u : 0u; break;
        }
        return q | u | 0x0E200400u | ((fp_hi | is_d) << 22) | (rm << 16) | (opc << 11) | (rn << 5) | rd;
    }
    case 3: {
        constexpr uint32_t kOpcs[] = {1u, 2u, 3u, 5u, 6u, 7u};
        const uint32_t opc = kOpcs[rng.Range(6)];
        const uint32_t sz = rng.Range(q ? 4u : 3u);
        return q | 0x0E000800u | (sz << 22) | (rm << 16) | (opc << 12) | (rn << 5) | rd;
    }
    case 4: {
        const uint32_t imm4 = rng.Range(q ? 16u : 8u);
        return q | 0x2E000000u | (rm << 16) | (imm4 << 11) | (rn << 5) | rd;
    }
    case 5: {
        const uint32_t sub = rng.Range(6);
        if (sub == 0) {
            const uint32_t tz = rng.Range(q ? 4u : 3u);
            const uint32_t idx = rng.Range(16u >> tz);
            const uint32_t imm5 = (idx << (tz + 1u)) | (1u << tz);
            return q | 0x0E000400u | (imm5 << 16) | (rn << 5) | rd;
        }
        if (sub == 1) {
            const uint32_t tz = rng.Range(q ? 4u : 3u);
            const uint32_t imm5 = 1u << tz;
            const uint32_t grn = PickGpr(rng, true);
            return q | 0x0E000C00u | (imm5 << 16) | (grn << 5) | rd;
        }
        if (sub == 2) {
            const uint32_t tz = rng.Range(4);
            const uint32_t idx = rng.Range(16u >> tz);
            const uint32_t imm5 = (idx << (tz + 1u)) | (1u << tz);
            const uint32_t grn = PickGpr(rng, true);
            return 0x4E001C00u | (imm5 << 16) | (grn << 5) | rd;
        }
        if (sub == 3) {
            const uint32_t tz = rng.Range(4);
            const uint32_t dst_idx = rng.Range(16u >> tz);
            const uint32_t src_idx = rng.Range(16u >> tz);
            const uint32_t imm5 = (dst_idx << (tz + 1u)) | (1u << tz);
            const uint32_t imm4 = src_idx << tz;
            return 0x6E000400u | (imm5 << 16) | (imm4 << 11) | (rn << 5) | rd;
        }
        const bool is_s = (sub == 4);
        const uint32_t tz = is_s ? rng.Range(q ? 3u : 2u) : (q ? 3u : rng.Range(3u));
        const uint32_t idx = rng.Range(16u >> tz);
        const uint32_t imm5 = (idx << (tz + 1u)) | (1u << tz);
        const uint32_t grd = PickGpr(rng, true);
        return q | 0x0E000400u | (imm5 << 16) | ((is_s ? 5u : 7u) << 11) | (rn << 5) | grd;
    }
    case 6: {
        const uint32_t sz = rng.Range(q ? 4u : 3u);
        const uint32_t bits = 8u << sz;
        const uint32_t kind = rng.Range(4);
        uint32_t u = 0, opc = 0x0Au, imm7 = 0;
        if (kind == 0) {
            imm7 = bits + rng.Range(bits);
        } else {
            u = rng.Coin() ? (1u << 29) : 0u;
            opc = (kind == 1) ? 0x00u : ((kind == 2) ? 0x02u : 0x04u);
            const uint32_t shr = 1u + rng.Range(bits);
            imm7 = (bits * 2u) - shr;
        }
        return q | u | 0x0F000400u | (imm7 << 16) | (opc << 11) | (rn << 5) | rd;
    }
    case 7: { // Narrowing XTN/XTN2, SQXTUN/SQXTUN2, SQXTN/SQXTN2, UQXTN/UQXTN2
        const uint32_t sz = rng.Range(3);
        const uint32_t opc = rng.Coin() ? 0x12u : 0x14u;
        const uint32_t u = rng.Coin() ? (1u << 29) : 0u;
        return q | u | 0x0E210800u | (sz << 22) | (opc << 12) | (rn << 5) | rd;
    }
    case 8: {
        if (rng.Coin()) {
            const bool is_d = q && rng.Coin();
            const uint32_t sz = is_d ? 3u : 2u;
            constexpr uint32_t kFpOpcs[3] = {0x9u, 0x1u, 0x5u};
            const uint32_t opc = kFpOpcs[rng.Range(3)];
            const uint32_t eidx = is_d ? rng.Range(2) : rng.Range(4);
            const uint32_t L = is_d ? 0u : (eidx & 1u);
            const uint32_t H = is_d ? eidx : ((eidx >> 1) & 1u);
            const uint32_t rm_v = PickVec(rng);
            return q | 0x0F000000u | (sz << 22) | (L << 21) | ((rm_v >> 4) << 20) |
                   ((rm_v & 0xFu) << 16) | (opc << 12) | (H << 11) | (rn << 5) | rd;
        } else {
            const uint32_t sz = rng.Coin() ? 2u : 1u;
            const uint32_t kind = rng.Range(3);
            const uint32_t u = (kind == 0) ? 0u : (1u << 29);
            const uint32_t opc = (kind == 0) ? 0x8u : ((kind == 1) ? 0x0u : 0x4u);
            const uint32_t rm_v = (sz == 1u) ? rng.Range(16) : PickVec(rng);
            const uint32_t eidx = (sz == 1u) ? rng.Range(8) : rng.Range(4);
            const uint32_t M = (sz == 1u) ? (eidx & 1u) : (rm_v >> 4);
            const uint32_t L = (sz == 1u) ? ((eidx >> 1) & 1u) : (eidx & 1u);
            const uint32_t H = (sz == 1u) ? ((eidx >> 2) & 1u) : ((eidx >> 1) & 1u);
            return q | u | 0x0F000000u | (sz << 22) | (L << 21) | (M << 20) |
                   ((rm_v & 0xFu) << 16) | (opc << 12) | (H << 11) | (rn << 5) | rd;
        }
    }
    case 9: {
        const uint32_t op = rng.Coin() ? 1u : 0u;
        constexpr uint32_t kCmodes[] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15};
        uint32_t cmode = kCmodes[rng.Range(16)];
        if (op == 1u && cmode == 15u && !q) cmode = 14u;
        const uint32_t imm8 = rng.Range(256);
        const uint32_t abc = (imm8 >> 5) & 7u;
        const uint32_t defgh = imm8 & 0x1Fu;
        return q | (op << 29) | 0x0F000400u | (abc << 16) | (cmode << 12) | (defgh << 5) | rd;
    }
    case 10: { // Widening/Narrowing Three Different (ADDL/ADDL2/SUBL/SUBL2/MULL/MULL2/ADDW/SUBW/MLAL/MLSL/ADDHN/SUBHN)
        constexpr uint32_t kOpcs[] = {0u, 1u, 2u, 3u, 4u, 6u, 8u, 10u, 12u};
        const uint32_t opc = kOpcs[rng.Range(static_cast<uint32_t>(std::size(kOpcs)))];
        const uint32_t u = rng.Coin() ? (1u << 29) : 0u;
        const uint32_t sz = rng.Range(3);
        return q | u | 0x0E200000u | (sz << 22) | (rm << 16) | (opc << 12) | (rn << 5) | rd;
    }
    case 11: { // REV16 / REV32 / REV64
        const uint32_t rkind = rng.Range(3);
        if (rkind == 0u) return q | 0x0E200800u | (rng.Range(3) << 22) | (rn << 5) | rd; // REV64
        if (rkind == 1u) return q | (1u << 29) | 0x0E200800u | (rng.Range(2) << 22) | (rn << 5) | rd; // REV32
        return q | 0x0E201800u | (rn << 5) | rd; // REV16
    }
    default: {
        const uint32_t c = rng.Range(6);
        if (c == 0) return q | (rng.Coin() ? (1u << 29) : 0u) | 0x0E205800u | (rn << 5) | rd;
        if (c == 1) return q | (rng.Coin() ? (1u << 29) : 0u) | 0x0E20B800u | (rng.Range(q ? 4u : 3u) << 22) | (rn << 5) | rd;
        const uint32_t is_d = (q && rng.Coin()) ? 1u : 0u;
        if (c == 2) return q | (rng.Coin() ? (1u << 29) : 0u) | 0x0E20F800u | ((2u | is_d) << 22) | (rn << 5) | rd;
        if (c == 3) return q | (1u << 29) | 0x0E21F800u | ((2u | is_d) << 22) | (rn << 5) | rd;
        if (c == 4) return q | (rng.Coin() ? (1u << 29) : 0u) | 0x0E21D800u | (is_d << 22) | (rn << 5) | rd;
        return q | (rng.Coin() ? (1u << 29) : 0u) | 0x0E21B800u | ((2u | is_d) << 22) | (rn << 5) | rd;
    }
    }
}

void GenFusionSeq(Rng& rng, std::vector<uint32_t>& seq, bool exact_fp) {
    // Emit fused compare/test + B.cond / CBZ / TBZ (skipping 1..2 ALU insns), OR CMP + CSEL/CSINC/CSINV/CSNEG!
    const uint32_t is64 = rng.Coin() ? (1u << 31) : 0u;
    const uint32_t rn = PickGpr(rng, false);
    const uint32_t rm = PickGpr(rng, false);
    const uint32_t kind = rng.Range(7);
    const int32_t skip = static_cast<int32_t>(2u + rng.Range(2u)); // jumps over 1 or 2 ALU insns
    if (kind == 0) { // CMP/CMN imm + B.cond
        const uint32_t sub = rng.Coin() ? (1u << 30) : 0u;
        const uint32_t imm12 = rng.Coin() ? (rng.Range(32)) : (rng.Range(4096));
        seq.push_back(is64 | sub | (1u << 29) | 0x11000000u | (imm12 << 10) | (rn << 5) | 31u);
        seq.push_back(0x54000000u | ((static_cast<uint32_t>(skip) & 0x7FFFFu) << 5) | rng.Range(16));
    } else if (kind == 1) { // CMP/CMN reg + B.cond
        const uint32_t sub = rng.Coin() ? (1u << 30) : 0u;
        seq.push_back(is64 | sub | (1u << 29) | 0x0B000000u | (rm << 16) | (rn << 5) | 31u);
        seq.push_back(0x54000000u | ((static_cast<uint32_t>(skip) & 0x7FFFFu) << 5) | rng.Range(16));
    } else if (kind == 2) { // TST reg/imm + B.EQ/B.NE
        if (rng.Coin()) { // TST Xn, Xm
            seq.push_back(is64 | 0x6A00001Fu | (rm << 16) | (rn << 5));
        } else { // TST Xn, #imm
            const bool b64 = (is64 != 0u);
            const uint32_t len = 1u + rng.Range(b64 ? 6u : 5u);
            const uint32_t esize = 1u << len;
            const uint32_t s = rng.Range(esize - 1u);
            const uint32_t r = rng.Range(esize);
            const uint32_t n = (esize == 64u) ? 1u : 0u;
            const uint32_t imms = ((~((esize << 1) - 1u)) & 0x3Fu) | s;
            seq.push_back(is64 | 0x7200001Fu | (n << 22) | (r << 16) | (imms << 10) | (rn << 5));
        }
        seq.push_back(0x54000000u | ((static_cast<uint32_t>(skip) & 0x7FFFFu) << 5) | (rng.Coin() ? 0u : 1u));
    } else if (kind == 3) { // FCMP / FCMPE + B.{GT,GE,LT,LE,MI,LS,HI,PL}
        const uint32_t ftype = rng.Coin() ? 1u : 0u;
        const uint32_t vn = PickVec(rng);
        const uint32_t vm = PickVec(rng);
        const uint32_t is_e = (exact_fp && rng.Coin()) ? 0x10u : 0u;
        const uint32_t cmp_zero = rng.Coin() ? 8u : 0u;
        seq.push_back(0x1E202000u | (ftype << 22) | (vm << 16) | (vn << 5) | is_e | cmp_zero);
        constexpr uint32_t kFpConds[] = {0x4u, 0x5u, 0x8u, 0x9u, 0xAu, 0xBu, 0xCu, 0xDu};
        const uint32_t cond = kFpConds[rng.Range(static_cast<uint32_t>(std::size(kFpConds)))];
        seq.push_back(0x54000000u | ((static_cast<uint32_t>(skip) & 0x7FFFFu) << 5) | cond);
    } else if (kind == 4) { // CMP reg/imm + CSEL/CSINC/CSINV/CSNEG (no branch skip needed!)
        if (rng.Coin()) {
            const uint32_t imm12 = rng.Range(4096);
            const uint32_t sh = rng.Coin() ? (1u << 22) : 0u;
            seq.push_back(is64 | 0x7100001Fu | sh | (imm12 << 10) | (rn << 5));
        } else {
            seq.push_back(is64 | 0x6B00001Fu | (rm << 16) | (rn << 5));
        }
        const uint32_t sel64 = rng.Coin() ? (1u << 31) : 0u;
        const uint32_t inv = rng.Coin() ? (1u << 30) : 0u;
        const uint32_t inc = rng.Coin() ? (1u << 10) : 0u;
        const uint32_t cond = rng.Range(16);
        const uint32_t srn = PickGpr(rng, true);
        const uint32_t srm = PickGpr(rng, true);
        const uint32_t srd = PickGpr(rng, true);
        seq.push_back(sel64 | inv | 0x1A800000u | (srm << 16) | (cond << 12) | inc | (srn << 5) | srd);
        return;
    } else if (kind == 5) { // CBZ / CBNZ
        seq.push_back(is64 | 0x34000000u | (rng.Coin() ? (1u << 24) : 0u) |
                      ((static_cast<uint32_t>(skip) & 0x7FFFFu) << 5) | rn);
    } else { // TBZ / TBNZ
        const uint32_t bit = rng.Range(64);
        seq.push_back(((bit >> 5) << 31) | 0x36000000u | (rng.Coin() ? (1u << 24) : 0u) |
                      ((bit & 31u) << 19) | ((static_cast<uint32_t>(skip) & 0x3FFFu) << 5) | rn);
    }
    for (int32_t k = 0; k < skip - 1; ++k) {
        seq.push_back(GenAlu(rng));
    }
}

uint32_t EncodeAdr(uint32_t rd, int32_t byte_off) {
    const uint32_t u = static_cast<uint32_t>(byte_off) & 0x1FFFFFu;
    const uint32_t immlo = u & 3u;
    const uint32_t immhi = (u >> 2) & 0x7FFFFu;
    return 0x10000000u | (immlo << 29) | (immhi << 5) | rd;
}

uint32_t GenCalleeSafeAlu(Rng& rng, uint32_t forbid_reg) {
    uint32_t w = GenAlu(rng);
    uint32_t rd = w & 31u;
    if (rd == 30u || rd == kBaseReg || rd == forbid_reg) {
        uint32_t safe = PickNonBaseNonLrGpr(rng);
        while (safe == forbid_reg) safe = PickNonBaseNonLrGpr(rng);
        w = (w & ~31u) | safe;
    }
    return w;
}

void GenBranch(Rng& rng, std::vector<uint32_t>& seq) {
    // Self-contained indirect & call/ret gadgets:
    //  0: ADR Xn, +skip -> BR Xn -> [1..2 poison insns]
    //  1: ADR Xn, +callee -> BLR Xn -> B +after -> [callee body] -> RET X30
    //  2: ADR Xn, +callee -> BLR Xn -> BLR Xn -> B +after -> [callee body] -> RET X30 (icache miss->hit + HW RAS)
    //  3: BL +callee -> B +after -> [callee body] -> RET X30
    const uint32_t kind = rng.Range(4);
    const uint32_t xn = PickNonBaseNonLrGpr(rng);
    if (kind == 0u) {
        const uint32_t npoison = 1u + rng.Range(2);
        seq.push_back(EncodeAdr(xn, static_cast<int32_t>(2u + npoison) * 4));
        seq.push_back(0xD61F0000u | (xn << 5)); // BR Xn
        for (uint32_t i = 0; i < npoison; ++i) {
            seq.push_back(GenAlu(rng));
        }
        return;
    }
    const uint32_t body_len = 1u + rng.Range(3);
    if (kind == 1u) {
        seq.push_back(EncodeAdr(xn, 3 * 4));       // ADR Xn, callee
        seq.push_back(0xD63F0000u | (xn << 5));    // BLR Xn
        seq.push_back(0x14000000u | (body_len + 2u)); // B after_callee
        for (uint32_t i = 0; i < body_len; ++i) seq.push_back(GenCalleeSafeAlu(rng, xn));
        seq.push_back(0xD65F03C0u);                // RET X30
        return;
    }
    if (kind == 2u) {
        seq.push_back(EncodeAdr(xn, 4 * 4));       // ADR Xn, callee
        seq.push_back(0xD63F0000u | (xn << 5));    // BLR Xn (icache miss)
        seq.push_back(0xD63F0000u | (xn << 5));    // BLR Xn (icache hit)
        seq.push_back(0x14000000u | (body_len + 2u)); // B after_callee
        for (uint32_t i = 0; i < body_len; ++i) seq.push_back(GenCalleeSafeAlu(rng, xn));
        seq.push_back(0xD65F03C0u);                // RET X30
        return;
    }
    seq.push_back(0x94000000u | 2u);               // BL callee
    seq.push_back(0x14000000u | (body_len + 2u));  // B after_callee
    for (uint32_t i = 0; i < body_len; ++i) seq.push_back(GenCalleeSafeAlu(rng, 31u));
    seq.push_back(0xD65F03C0u);                    // RET X30
}

enum class FamilyFilter {
    All, Alu, Bitfield, MulDiv, Cond, Mem, Atomic, Fp, Neon, Fusion, Fp16, Branch
};

void InitEdgeState(Rng& rng, RefState& st, bool exact_fp, FamilyFilter fam) {
    for (uint32_t i = 0; i < 31u; ++i) {
        uint64_t val = (rng.Range(3) != 0)
                           ? kEdgeInt64[rng.Range(static_cast<uint32_t>(std::size(kEdgeInt64)))]
                           : rng.Next64();
        // Keep uninitialized GPRs outside the JIT code VA window so stray branches never hit guest code.
        if (val >= kCodeBase && val < kCodeLimit) val ^= 0x8000000000000000ull;
        st.x[i] = val;
    }
    st.x[kBaseReg] = kMemMid;
    st.sp = kMemBase + 0x700ull;
    st.nzcv = rng.Range(16) << 28;
    st.fpcr = exact_fp ? PickFpcr(rng) : 0u;
    if (exact_fp) {
        st.fpsr = rng.Coin() ? 0u : (rng.Next32() & fp_exact::kFpsrWriteMask);
    } else {
        st.fpsr = rng.Coin() ? 0u : fp_exact::kFpsrQc;
    }

    for (uint32_t i = 0; i < 32u; ++i) {
        uint32_t mode = rng.Range(5);
        if (fam == FamilyFilter::Fp16 && rng.Range(4) != 0) mode = 4u;
        if (mode == 0u) { // F32 lanes
            uint32_t f[4];
            for (int k = 0; k < 4; ++k) f[k] = kEdgeF32[rng.Range(static_cast<uint32_t>(std::size(kEdgeF32)))];
            std::memcpy(st.v[i], f, 16);
        } else if (mode == 1u) { // F64 lanes
            st.v[i][0] = kEdgeF64[rng.Range(static_cast<uint32_t>(std::size(kEdgeF64)))];
            st.v[i][1] = kEdgeF64[rng.Range(static_cast<uint32_t>(std::size(kEdgeF64)))];
        } else if (mode == 2u) { // Edge integer lanes
            st.v[i][0] = kEdgeInt64[rng.Range(static_cast<uint32_t>(std::size(kEdgeInt64)))];
            st.v[i][1] = kEdgeInt64[rng.Range(static_cast<uint32_t>(std::size(kEdgeInt64)))];
        } else if (mode == 4u) { // F16 lanes
            uint16_t h[8];
            for (int k = 0; k < 8; ++k) h[k] = kEdgeF16[rng.Range(static_cast<uint32_t>(std::size(kEdgeF16)))];
            std::memcpy(st.v[i], h, 16);
        } else {
            st.v[i][0] = rng.Next64();
            st.v[i][1] = rng.Next64();
        }
    }
    st.excl_valid = false;
    for (size_t off = 0; off < kMemBytes; off += 8u) {
        const uint64_t val = (rng.Range(3) != 0)
                                 ? kEdgeInt64[rng.Range(static_cast<uint32_t>(std::size(kEdgeInt64)))]
                                 : rng.Next64();
        std::memcpy(st.mem + off, &val, 8u);
    }
}

struct FuzzRunner {
    uint8_t* map = nullptr;
    uint8_t* fastmem = nullptr;
    std::vector<uint8_t> dirty_pages;
    A64Jit jit;
    uint64_t next_pc = kCodeBase;
    bool exact_fp = false;

    bool Init(bool enable_dirty, bool enable_exact_fp) {
        exact_fp = enable_exact_fp;
        map = static_cast<uint8_t*>(
            ::mmap(nullptr, 16u << 20, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
        if (map == MAP_FAILED) return false;
        fastmem = map - kGuestBase;
        if (!jit.Init(fastmem, 16u << 20)) return false;
        if (enable_dirty) {
            dirty_pages.assign(mariachii::cpu::kDirtyPageEntries, 0u);
            jit.SetDirtyPageTable(dirty_pages.data());
        }
        if (exact_fp) {
            jit.NoteFpsrObserved();
            jit.EnableFpcrExactMode();
        }
        return true;
    }

    ~FuzzRunner() {
        jit.Shutdown();
        if (map && map != MAP_FAILED) ::munmap(map, 16u << 20);
    }

    struct Diff {
        bool mismatch = false;
        bool reached_jit = false;
        bool fully_compared = false;
        char msg[256]{};
    };

    struct Counters {
        uint64_t generated = 0;
        uint64_t reached_jit = 0;
        uint64_t fully_compared = 0;
        uint64_t skipped_nan_raw = 0;
        uint64_t skipped_nan_d = 0;
        uint64_t skipped_oracle_reject = 0;
        uint64_t skipped_oracle_oob = 0;
        uint64_t skipped_oracle_loop = 0;
        uint64_t mismatched = 0;
    };

    Diff RunAndCompare(const std::vector<uint32_t>& seq, const RefState& init_st,
                       Counters* counters = nullptr, bool inject_neg_control = false) {
        Diff diff{};
        if (counters) ++counters->generated;
        // Allocate code VA upfront so StepOracle gets exact cur_pc / code_va for ADR/BL/BR/BLR/RET!
        const size_t nwords = seq.size() + 1u;
        if (next_pc + nwords * 4u + 128u >= kCodeLimit) {
            jit.InvalidateCache(2u);
            next_pc = kCodeBase;
        }
        const uint64_t code_va = next_pc;

        // 1. Run oracle (tracking per-reg NaN taint in Fast mode only; Exact mode checks bit-exact NaNs)
        RefState ref = init_st;
        uint8_t nan_taint[32]{}; // Fast mode: 0=clean, 1=S, 2=D, 3=VS, 4=VD, 5=H, 6=VH
        size_t pc_i = 0;
        uint32_t steps = 0;
        while (pc_i < seq.size() && steps < 128u) {
            const uint64_t cur_pc = code_va + static_cast<uint64_t>(pc_i) * 4ull;
            const StepResult sr = StepOracle(ref, seq[pc_i], cur_pc, code_va, seq.size(), exact_fp);
            if (!sr.ok) {
                std::snprintf(diff.msg, sizeof(diff.msg), "oracle rejected insn[%zu]=0x%08x", pc_i, seq[pc_i]);
                diff.mismatch = true;
                if (counters) { ++counters->skipped_oracle_reject; ++counters->mismatched; }
                return diff;
            }
            if (!exact_fp) {
                if (sr.raw_v_read_mask != 0u) {
                    for (uint32_t r = 0; r < 32u; ++r) {
                        if (((sr.raw_v_read_mask >> r) & 1u) && nan_taint[r] != 0u) {
                            if (counters) ++counters->skipped_nan_raw;
                            return diff;
                        }
                    }
                }
                if (sr.reads_d_regs) {
                    for (uint32_t r = 0; r < 32u; ++r) {
                        if (((sr.d_read_mask >> r) & 1u) &&
                            (nan_taint[r] == 1u || nan_taint[r] == 3u || nan_taint[r] == 5u || nan_taint[r] == 6u)) {
                            if (counters) ++counters->skipped_nan_d;
                            return diff;
                        }
                    }
                }
                if (sr.v_rd2 < 32u) nan_taint[sr.v_rd2] = 0u;
                if (sr.v_rd < 32u) {
                    if (sr.v_copy_src < 32u) {
                        const uint8_t staint = nan_taint[sr.v_copy_src];
                        if (sr.copy_is_d && (staint == 1u || staint == 3u || staint == 5u || staint == 6u)) {
                            nan_taint[sr.v_rd] = 1u;
                        } else {
                            nan_taint[sr.v_rd] = staint;
                        }
                    } else if (sr.nan_out_kind != 0u) {
                        bool is_nan_out = false;
                        if (sr.nan_out_kind == 1u) {
                            is_nan_out = std::isnan(BitsTo<float>(ref.v[sr.v_rd][0]));
                        } else if (sr.nan_out_kind == 2u) {
                            is_nan_out = std::isnan(BitsTo<double>(ref.v[sr.v_rd][0]));
                        } else if (sr.nan_out_kind == 3u) {
                            const uint32_t* f = reinterpret_cast<const uint32_t*>(ref.v[sr.v_rd]);
                            for (int k = 0; k < 4; ++k) if (std::isnan(BitsTo<float>(f[k]))) is_nan_out = true;
                        } else if (sr.nan_out_kind == 4u) {
                            is_nan_out = std::isnan(BitsTo<double>(ref.v[sr.v_rd][0])) ||
                                         std::isnan(BitsTo<double>(ref.v[sr.v_rd][1]));
                        } else if (sr.nan_out_kind == 5u) {
                            is_nan_out = fp_exact::IsNaN(static_cast<uint16_t>(ref.v[sr.v_rd][0]));
                        } else {
                            const uint16_t* h = reinterpret_cast<const uint16_t*>(ref.v[sr.v_rd]);
                            for (int k = 0; k < 8; ++k) if (fp_exact::IsNaN(h[k])) is_nan_out = true;
                        }
                        nan_taint[sr.v_rd] = is_nan_out ? sr.nan_out_kind : 0u;
                    } else {
                        nan_taint[sr.v_rd] = 0u;
                    }
                }
            }
            const int64_t next_i = static_cast<int64_t>(pc_i) + sr.pc_delta_insns;
            if (next_i < 0 || next_i > static_cast<int64_t>(seq.size())) {
                std::snprintf(diff.msg, sizeof(diff.msg), "oracle branch out-of-bounds %lld",
                              static_cast<long long>(next_i));
                diff.mismatch = true;
                if (counters) { ++counters->skipped_oracle_oob; ++counters->mismatched; }
                return diff;
            }
            pc_i = static_cast<size_t>(next_i);
            ++steps;
        }
        if (pc_i != seq.size()) {
            std::snprintf(diff.msg, sizeof(diff.msg), "oracle loop limit at pc_i=%zu", pc_i);
            diff.mismatch = true;
            if (counters) { ++counters->skipped_oracle_loop; ++counters->mismatched; }
            return diff;
        }

        // 2. Emit sequence + SVC #0 into guest fastmem and run A64Jit (bounded multi-slice)
        std::memcpy(fastmem + code_va, seq.data(), seq.size() * 4u);
        std::memcpy(fastmem + code_va + seq.size() * 4u, &kSvcEnd, 4u);
        next_pc += (nwords * 4u + 63u) & ~63ull;

        std::memcpy(fastmem + kMemBase, init_st.mem, kMemBytes);

        CpuState cst{};
        jit.InitState(cst, 0u, code_va, init_st.sp);
        std::memcpy(cst.x, init_st.x, sizeof(cst.x));
        cst.nzcv = init_st.nzcv;
        cst.fpcr = init_st.fpcr;
        cst.fpsr = init_st.fpsr;
        cst.guest_mxcsr = fp_exact::FpcrToMxcsr(init_st.fpcr);
        std::memcpy(cst.v, init_st.v, sizeof(cst.v));

        diff.reached_jit = true;
        if (counters) ++counters->reached_jit;
        HaltReason hr = HaltReason::None;
        for (uint32_t slice = 0; slice < 32u; ++slice) {
            hr = jit.RunUntilHalt(cst);
            if (hr == HaltReason::Svc) break;
            if (hr == HaltReason::SliceDone || hr == HaltReason::UncompiledBranch) continue;
            break;
        }
        if (hr != HaltReason::Svc) {
            std::snprintf(diff.msg, sizeof(diff.msg), "JIT halt=%u (expected Svc) at pc=0x%llx",
                          static_cast<unsigned>(hr), static_cast<unsigned long long>(cst.pc));
            diff.mismatch = true;
            if (counters) ++counters->mismatched;
            return diff;
        }
        if (inject_neg_control) {
            cst.x[0] ^= 1ull;
        }

        // 3. Compare full architectural state
        for (uint32_t i = 0; i < 31u; ++i) {
            if (cst.x[i] != ref.x[i]) {
                std::snprintf(diff.msg, sizeof(diff.msg), "X%u got=0x%016llx want=0x%016llx",
                              i, static_cast<unsigned long long>(cst.x[i]), static_cast<unsigned long long>(ref.x[i]));
                diff.mismatch = true;
                if (counters) ++counters->mismatched;
                return diff;
            }
        }
        if (cst.sp != ref.sp) {
            std::snprintf(diff.msg, sizeof(diff.msg), "SP got=0x%016llx want=0x%016llx",
                          static_cast<unsigned long long>(cst.sp), static_cast<unsigned long long>(ref.sp));
            diff.mismatch = true;
            if (counters) ++counters->mismatched;
            return diff;
        }
        if (cst.nzcv != ref.nzcv) {
            std::snprintf(diff.msg, sizeof(diff.msg), "NZCV got=0x%08x want=0x%08x", cst.nzcv, ref.nzcv);
            diff.mismatch = true;
            if (counters) ++counters->mismatched;
            return diff;
        }
        if ((cst.fpcr & fp_exact::kFpcrWriteMask) != (ref.fpcr & fp_exact::kFpcrWriteMask)) {
            std::snprintf(diff.msg, sizeof(diff.msg), "FPCR got=0x%08x want=0x%08x", cst.fpcr, ref.fpcr);
            diff.mismatch = true;
            if (counters) ++counters->mismatched;
            return diff;
        }
        const uint32_t fpsr_mask = exact_fp ? fp_exact::kFpsrWriteMask : fp_exact::kFpsrQc;
        if ((cst.fpsr & fpsr_mask) != (ref.fpsr & fpsr_mask)) {
            std::snprintf(diff.msg, sizeof(diff.msg), "FPSR got=0x%08x want=0x%08x (mask=0x%08x)",
                          cst.fpsr & fpsr_mask, ref.fpsr & fpsr_mask, fpsr_mask);
            diff.mismatch = true;
            if (counters) ++counters->mismatched;
            return diff;
        }
        for (uint32_t i = 0; i < 32u; ++i) {
            uint64_t g0 = cst.v[i][0], g1 = cst.v[i][1];
            uint64_t w0 = ref.v[i][0], w1 = ref.v[i][1];
            if (!exact_fp) {
                if (nan_taint[i] == 1u) {
                    g0 = (g0 & 0xFFFFFFFF00000000ull) | CanonF32(static_cast<uint32_t>(g0));
                    w0 = (w0 & 0xFFFFFFFF00000000ull) | CanonF32(static_cast<uint32_t>(w0));
                } else if (nan_taint[i] == 2u) {
                    g0 = CanonF64(g0);
                    w0 = CanonF64(w0);
                } else if (nan_taint[i] == 3u) {
                    auto cf2 = [](uint64_t x) {
                        return static_cast<uint64_t>(CanonF32(static_cast<uint32_t>(x))) |
                               (static_cast<uint64_t>(CanonF32(static_cast<uint32_t>(x >> 32))) << 32);
                    };
                    g0 = cf2(g0); g1 = cf2(g1); w0 = cf2(w0); w1 = cf2(w1);
                } else if (nan_taint[i] == 4u) {
                    g0 = CanonF64(g0); g1 = CanonF64(g1); w0 = CanonF64(w0); w1 = CanonF64(w1);
                } else if (nan_taint[i] == 5u) {
                    g0 = (g0 & 0xFFFFFFFFFFFF0000ull) | CanonF16(static_cast<uint16_t>(g0));
                    w0 = (w0 & 0xFFFFFFFFFFFF0000ull) | CanonF16(static_cast<uint16_t>(w0));
                } else if (nan_taint[i] == 6u) {
                    auto cf4 = [](uint64_t x) {
                        uint64_t out = 0;
                        for (int k = 0; k < 4; ++k) {
                            const uint16_t h = CanonF16(static_cast<uint16_t>(x >> (k * 16)));
                            out |= static_cast<uint64_t>(h) << (k * 16);
                        }
                        return out;
                    };
                    g0 = cf4(g0); g1 = cf4(g1); w0 = cf4(w0); w1 = cf4(w1);
                }
            }
            if (g0 != w0 || g1 != w1) {
                std::snprintf(diff.msg, sizeof(diff.msg),
                              "V%u got=[%016llx %016llx] want=[%016llx %016llx]",
                              i, static_cast<unsigned long long>(cst.v[i][0]), static_cast<unsigned long long>(cst.v[i][1]),
                              static_cast<unsigned long long>(ref.v[i][0]), static_cast<unsigned long long>(ref.v[i][1]));
                diff.mismatch = true;
                if (counters) ++counters->mismatched;
                return diff;
            }
        }
        const uint8_t* jmem = fastmem + kMemBase;
        for (size_t off = 0; off < kMemBytes; ++off) {
            if (jmem[off] != ref.mem[off]) {
                std::snprintf(diff.msg, sizeof(diff.msg),
                              "MEM[+0x%zx] got=0x%02x want=0x%02x", off, jmem[off], ref.mem[off]);
                diff.mismatch = true;
                if (counters) ++counters->mismatched;
                return diff;
            }
        }
        diff.fully_compared = true;
        if (counters) ++counters->fully_compared;
        return diff;
    }

    std::vector<uint32_t> Shrink(const std::vector<uint32_t>& seq, const RefState& init_st) {
        std::vector<uint32_t> cur = seq;
        bool improved = true;
        while (improved && cur.size() > 1u) {
            improved = false;
            // Try removing single instructions, then multi-instruction gadgets (e.g. ADR+BR/BLR+callee+RET).
            for (size_t span = 1u; span <= std::min<size_t>(6u, cur.size() - 1u); ++span) {
                for (size_t i = 0; i + span <= cur.size(); ++i) {
                    std::vector<uint32_t> cand;
                    cand.reserve(cur.size() - span);
                    for (size_t j = 0; j < cur.size(); ++j) {
                        if (j < i || j >= i + span) cand.push_back(cur[j]);
                    }
                    const Diff d = RunAndCompare(cand, init_st);
                    if (d.mismatch && std::strstr(d.msg, "oracle ") == nullptr) {
                        cur = std::move(cand);
                        improved = true;
                        break;
                    }
                }
                if (improved) break;
            }
        }
        return cur;
    }
};

FamilyFilter ParseFamily(const char* s) {
    if (std::strcmp(s, "alu") == 0) return FamilyFilter::Alu;
    if (std::strcmp(s, "bitfield") == 0) return FamilyFilter::Bitfield;
    if (std::strcmp(s, "muldiv") == 0) return FamilyFilter::MulDiv;
    if (std::strcmp(s, "cond") == 0) return FamilyFilter::Cond;
    if (std::strcmp(s, "mem") == 0) return FamilyFilter::Mem;
    if (std::strcmp(s, "atomic") == 0) return FamilyFilter::Atomic;
    if (std::strcmp(s, "fp") == 0) return FamilyFilter::Fp;
    if (std::strcmp(s, "neon") == 0) return FamilyFilter::Neon;
    if (std::strcmp(s, "fusion") == 0) return FamilyFilter::Fusion;
    if (std::strcmp(s, "fp16") == 0) return FamilyFilter::Fp16;
    if (std::strcmp(s, "branch") == 0) return FamilyFilter::Branch;
    return FamilyFilter::All;
}

void EmitFpSysregOp(Rng& rng, std::vector<uint32_t>& seq, bool allow_fpcr_write) {
    if (allow_fpcr_write && rng.Range(3) != 0u) {
        const uint32_t tmp = PickNonBaseNonLrGpr(rng);
        const uint32_t fpcr_val = PickFpcr(rng);
        const uint32_t imm16 = (fpcr_val >> 16) & 0xFFFFu;
        seq.push_back(0xD2A00000u | (imm16 << 5) | tmp); // MOVZ Xtmp, #imm16, LSL #16
        seq.push_back(0xD51B4400u | tmp);                // MSR FPCR, Xtmp
        return;
    }
    if (rng.Coin()) {
        seq.push_back(0xD51B443Fu); // MSR FPSR, XZR
    } else {
        const uint32_t rd = PickNonBaseNonLrGpr(rng);
        seq.push_back((rng.Coin() ? 0xD53B4420u : 0xD53B4400u) | rd); // MRS Xrd, FPSR / FPCR
    }
}

void GenSequence(Rng& rng, FamilyFilter fam, uint32_t max_len, bool exact_fp, std::vector<uint32_t>& seq) {
    seq.clear();
    const uint32_t target = 1u + rng.Range(max_len);
    while (seq.size() < target) {
        if (exact_fp && rng.Range(8) == 0u &&
            (fam == FamilyFilter::All || fam == FamilyFilter::Fp || fam == FamilyFilter::Fp16)) {
            EmitFpSysregOp(rng, seq, true);
            continue;
        }
        if (fam == FamilyFilter::Neon && rng.Range(8) == 0u) {
            // Reset FPSR.QC mid-sequence via MSR FPSR, XZR to test sticky + reset behavior.
            seq.push_back(0xD51B443Fu);
            continue;
        }
        const uint32_t pick = (fam == FamilyFilter::All) ? rng.Range(11) : (static_cast<uint32_t>(fam) - 1u);
        switch (pick) {
        case 0: seq.push_back(GenAlu(rng)); break;
        case 1: seq.push_back(GenBitfield(rng)); break;
        case 2: seq.push_back(GenMulDiv(rng)); break;
        case 3: seq.push_back(GenCond(rng)); break;
        case 4: seq.push_back(GenMem(rng, seq)); break;
        case 5: GenAtomicSeq(rng, seq); break;
        case 6: seq.push_back(GenFp(rng, exact_fp)); break;
        case 7: seq.push_back(GenNeon(rng)); break;
        case 8: GenFusionSeq(rng, seq, exact_fp); break;
        case 9: seq.push_back(GenFp16(rng)); break;
        default: GenBranch(rng, seq); break;
        }
    }
}

} // namespace

int main(int argc, char** argv) {
    uint64_t seed = 0x2026A64F1770BEEFull;
    uint32_t iters = 2500u;
    uint32_t max_len = 8u;
    bool do_shrink = true;
    bool dirty_mode = true;
    bool fpcr_mode = false;
    bool stress_mode = false;
    bool neg_control = false;
    FamilyFilter fam = FamilyFilter::All;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--seed") == 0 && i + 1 < argc) {
            seed = std::strtoull(argv[++i], nullptr, 0);
        } else if (std::strcmp(argv[i], "--iters") == 0 && i + 1 < argc) {
            iters = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 0));
        } else if (std::strcmp(argv[i], "--max-len") == 0 && i + 1 < argc) {
            max_len = std::max<uint32_t>(1u, static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 0)));
        } else if (std::strcmp(argv[i], "--shrink") == 0) {
            do_shrink = true;
        } else if (std::strcmp(argv[i], "--no-shrink") == 0) {
            do_shrink = false;
        } else if (std::strcmp(argv[i], "--no-dirty") == 0) {
            dirty_mode = false;
        } else if (std::strcmp(argv[i], "--fpcr") == 0) {
            fpcr_mode = true;
        } else if (std::strcmp(argv[i], "--negative-control") == 0) {
            neg_control = true;
        } else if (std::strcmp(argv[i], "--stress") == 0) {
            stress_mode = true;
            fpcr_mode = true;
            iters = 20000u;
            max_len = 12u;
        } else if (std::strcmp(argv[i], "--family") == 0 && i + 1 < argc) {
            fam = ParseFamily(argv[++i]);
        }
    }

    if (neg_control) {
        FuzzRunner runner;
        if (!runner.Init(false, false)) {
            std::fprintf(stderr, "a64_jit_fuzz: Init failed\n");
            return 2;
        }
        RefState init_st{};
        init_st.sp = kMemBase + 0x1000u;
        init_st.x[0] = 0x12345678ull;
        const std::vector<uint32_t> seq = {0x91000400u}; // ADD X0, X0, #1
        FuzzRunner::Counters c{};
        const auto d = runner.RunAndCompare(seq, init_st, &c, /*inject_neg_control=*/true);
        if (d.mismatch && c.mismatched == 1u && c.reached_jit == 1u && c.fully_compared == 0u) {
            std::printf("a64_jit_fuzz: NEGATIVE_CONTROL PASS (caught injected 1-bit mismatch: %s)\n", d.msg);
            return 0;
        }
        std::fprintf(stderr, "a64_jit_fuzz: NEGATIVE_CONTROL FAIL (mismatch=%d mismatched=%llu reached=%llu)\n",
                     d.mismatch ? 1 : 0, static_cast<unsigned long long>(c.mismatched),
                     static_cast<unsigned long long>(c.reached_jit));
        return 1;
    }

    Rng rng(seed);
    uint64_t total_insns = 0;
    uint32_t failures = 0;
    FuzzRunner::Counters total_c{};

    struct CaseGroup {
        bool use_exact_fp;
        uint32_t unique_cases;
        std::vector<bool> dirty_variants;
    };
    std::vector<CaseGroup> groups;
    if (stress_mode) {
        // Replay identical generated cases across dirty=0/1 for each FP mode.
        const uint32_t per_mode = std::max<uint32_t>(1u, iters / (dirty_mode ? 4u : 2u));
        const std::vector<bool> dv = dirty_mode ? std::vector<bool>{false, true} : std::vector<bool>{false};
        groups.push_back({false, per_mode, dv});
        groups.push_back({true, per_mode, dv});
    } else {
        const std::vector<bool> dv = dirty_mode ? std::vector<bool>{false, true} : std::vector<bool>{false};
        const uint32_t uniq = std::max<uint32_t>(1u, dirty_mode ? (iters / 2u + (iters & 1u)) : iters);
        groups.push_back({fpcr_mode, uniq, dv});
    }

    uint64_t unique_cases_total = 0;
    uint64_t total_runs = 0;
    for (const auto& grp : groups) {
        std::vector<std::unique_ptr<FuzzRunner>> runners;
        runners.reserve(grp.dirty_variants.size());
        for (bool use_dirty : grp.dirty_variants) {
            auto r = std::make_unique<FuzzRunner>();
            if (!r->Init(use_dirty, grp.use_exact_fp)) {
                std::fprintf(stderr, "a64_jit_fuzz: Init failed\n");
                return 2;
            }
            runners.push_back(std::move(r));
        }
        std::vector<uint32_t> seq;
        for (uint32_t it = 0; it < grp.unique_cases; ++it) {
            RefState init_st{};
            InitEdgeState(rng, init_st, grp.use_exact_fp, fam);
            GenSequence(rng, fam, max_len, grp.use_exact_fp, seq);
            ++unique_cases_total;
            for (size_t ri = 0; ri < runners.size(); ++ri) {
                total_insns += seq.size();
                ++total_runs;
                const auto d = runners[ri]->RunAndCompare(seq, init_st, &total_c);
                if (d.mismatch) {
                    ++failures;
                    std::vector<uint32_t> min_seq = do_shrink ? runners[ri]->Shrink(seq, init_st) : seq;
                    const auto md = runners[ri]->RunAndCompare(min_seq, init_st);
                    std::printf("FAIL case=%u dirty=%d exact_fp=%d seed=0x%llx | %s\n",
                                it, grp.dirty_variants[ri] ? 1 : 0, grp.use_exact_fp ? 1 : 0,
                                static_cast<unsigned long long>(seed), md.msg);
                    std::printf("  minimal sequence (%zu insns):", min_seq.size());
                    for (uint32_t w : min_seq) std::printf(" 0x%08x", w);
                    std::printf("\n");
                    std::printf("  init: nzcv=0x%08x fpcr=0x%08x fpsr=0x%08x sp=0x%llx x0=0x%llx x1=0x%llx x2=0x%llx x3=0x%llx x8=0x%llx x19=0x%llx\n",
                                init_st.nzcv, init_st.fpcr, init_st.fpsr,
                                static_cast<unsigned long long>(init_st.sp),
                                static_cast<unsigned long long>(init_st.x[0]), static_cast<unsigned long long>(init_st.x[1]),
                                static_cast<unsigned long long>(init_st.x[2]), static_cast<unsigned long long>(init_st.x[3]),
                                static_cast<unsigned long long>(init_st.x[8]), static_cast<unsigned long long>(init_st.x[19]));
                    if (failures >= 10u) break;
                }
            }
            if (failures >= 10u) break;
        }
        if (failures >= 10u) break;
    }

    const uint64_t skipped_total = total_c.skipped_nan_raw + total_c.skipped_nan_d +
                                   total_c.skipped_oracle_reject + total_c.skipped_oracle_oob +
                                   total_c.skipped_oracle_loop;
    if (failures == 0u) {
        std::printf("a64_jit_fuzz: PASS | seed=0x%llx unique=%llu runs=%llu total_insns=%llu groups=%zu fpcr=%d "
                    "generated=%llu reached_jit=%llu fully_compared=%llu skipped=%llu "
                    "(nan_raw=%llu nan_d=%llu ora_rej=%llu ora_oob=%llu ora_loop=%llu) mismatched=%llu\n",
                    static_cast<unsigned long long>(seed),
                    static_cast<unsigned long long>(unique_cases_total),
                    static_cast<unsigned long long>(total_runs),
                    static_cast<unsigned long long>(total_insns),
                    groups.size(), fpcr_mode ? 1 : 0,
                    static_cast<unsigned long long>(total_c.generated),
                    static_cast<unsigned long long>(total_c.reached_jit),
                    static_cast<unsigned long long>(total_c.fully_compared),
                    static_cast<unsigned long long>(skipped_total),
                    static_cast<unsigned long long>(total_c.skipped_nan_raw),
                    static_cast<unsigned long long>(total_c.skipped_nan_d),
                    static_cast<unsigned long long>(total_c.skipped_oracle_reject),
                    static_cast<unsigned long long>(total_c.skipped_oracle_oob),
                    static_cast<unsigned long long>(total_c.skipped_oracle_loop),
                    static_cast<unsigned long long>(total_c.mismatched));
        return 0;
    }
    std::printf("a64_jit_fuzz: FAILED (%u failures across %llu runs / %llu insns | reached=%llu compared=%llu skipped=%llu)\n",
                failures, static_cast<unsigned long long>(total_runs), static_cast<unsigned long long>(total_insns),
                static_cast<unsigned long long>(total_c.reached_jit),
                static_cast<unsigned long long>(total_c.fully_compared),
                static_cast<unsigned long long>(skipped_total));
    return 1;
}
