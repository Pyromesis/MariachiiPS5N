// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only


#pragma once

#include "cpu/a64_jit.h"
#include "cpu/x64_emitter.h"
#include "gpu/ssbo_read_watch.h"
#include "platform/hot_config.h"
#include "shader/compiler_interface.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <sys/mman.h>
#include <thread>
#include <vector>


namespace mariachii::cpu {
extern std::atomic<uint64_t> test_gpr_borrow_scopes, test_vector_borrows, test_fp_to_int_calls;
}

namespace mariachii::a64_jit_test {

using mariachii::cpu::A64Jit;
using mariachii::cpu::CpuState;
using mariachii::cpu::HaltReason;

constexpr uint64_t kGuestBase = 0x10000000ull;
constexpr uint32_t kEnd = 0xD4000001u; // svc #0: halts the run without the JIT's bad-PC report

struct Harness {
    uint8_t* map = nullptr;
    uint8_t* fastmem = nullptr;
    A64Jit jit;
    // Keep generated blocks separate from fixed test PCs and data buffers.
    uint64_t next_pc = kGuestBase + (6u << 20);
    uint32_t failures = 0, checks = 0;

    bool Init() {
        map = static_cast<uint8_t*>(mmap(nullptr, 16u << 20, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
        if (map == MAP_FAILED) return false;
        fastmem = map - kGuestBase; // guest VA kGuestBase.. lands in the mapping
        return jit.Init(fastmem, 8u << 20);
    }
    // Runs `code` followed by SVC (plus optional literal words placed right after it).
    void Run(std::initializer_list<uint32_t> code, CpuState& st, std::initializer_list<uint32_t> literals = {}) {
        std::vector<uint32_t> prog(code);
        prog.push_back(kEnd);
        prog.insert(prog.end(), literals);
        std::memcpy(fastmem + next_pc, prog.data(), prog.size() * 4u);
        const uint64_t x[31] = {st.x[0], st.x[1], st.x[2], st.x[3]};
        uint64_t v[32][2];
        std::memcpy(v, st.v, sizeof(v));
        jit.InitState(st, 0, next_pc, kGuestBase + (8u << 20));
        std::memcpy(st.x, x, 4 * sizeof(uint64_t));
        std::memcpy(st.v, v, sizeof(v));
        const HaltReason halt = jit.RunUntilHalt(st);
        if (halt != HaltReason::Svc) Fail("halt", static_cast<uint64_t>(halt), static_cast<uint64_t>(HaltReason::Svc), *code.begin());
        next_pc += (prog.size() * 4u + 63u) & ~63ull;
    }
    void Fail(const char* what, uint64_t got, uint64_t want, uint32_t insn) {
        if (++failures <= 40u) std::printf("  a64_jit FAIL %-10s insn=0x%08x got=0x%016llx want=0x%016llx\n", what, insn,
                                           static_cast<unsigned long long>(got), static_cast<unsigned long long>(want));
    }
    void Expect(const char* what, uint64_t got, uint64_t want, uint32_t insn) {
        ++checks;
        if (got != want) Fail(what, got, want, insn);
    }
};

template <typename F, typename U> U Bits(F f) { U u; std::memcpy(&u, &f, sizeof(u)); return u; }
inline uint64_t FBits(float f) { return Bits<float, uint32_t>(f); }
inline uint64_t DBits(double d) { return Bits<double, uint64_t>(d); }
// NaN payloads differ between host SSE and A64 propagation rules; any NaN matches any NaN.
inline uint64_t CanonF(uint64_t b) { float f; uint32_t u = static_cast<uint32_t>(b); std::memcpy(&f, &u, 4); return std::isnan(f) ? 0x7FC00000u : u; }
inline uint64_t CanonD(uint64_t b) { double d; std::memcpy(&d, &b, 8); return std::isnan(d) ? 0x7FF8000000000000ull : b; }

inline double RoundMode(double v, int mode) { // 0 N (ties even), 1 P, 2 M, 3 Z, 4 A (ties away)
    switch (mode) {
    case 1: return std::ceil(v);
    case 2: return std::floor(v);
    case 3: return std::trunc(v);
    case 4: return std::round(v);
    default: return std::nearbyint(v);
    }
}
inline uint64_t ToInt(double v, int mode, bool is_unsigned, bool is64) { // A64 FPToFixed: NaN -> 0, saturating
    if (std::isnan(v)) return 0;
    const double r = RoundMode(v, mode);
    if (is_unsigned) {
        if (r <= 0.0) return 0;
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

const double kVals[] = {0.0, -0.0, 0.5, -0.5, 1.5, -1.5, 2.5, -2.5, 3.7, -3.7, 0.49999997, 1e10, -1e10, 3e9, 1e20, -1e20,
                        2147483647.0, -2147483648.0, std::numeric_limits<double>::infinity(),
                        -std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()};


void RunA64JitFpSimdRegressionTests(Harness& h);
uint32_t RunA64JitTier2Tests(Harness& h);

} // namespace mariachii::a64_jit_test
