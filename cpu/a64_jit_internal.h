// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include "cpu/a64_jit.h"
#include "cpu/a64_fp_exact.h"
#include "cpu/x64_emitter.h"
#include "kernel/deadline_sched.h"
#include "platform/hot_config.h"
#include "platform/hot_loader.h"
#include "platform/mcrash.h"
#include "platform/ps5/clock.h"
#include "platform/ps5/log.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <new>
#include <sys/mman.h>
#include <unistd.h>
#include <vector>
#include <x86intrin.h>

namespace mariachii::cpu {

struct PcTraceEntry {
    uint64_t ns;
    uint64_t pc;
    uint64_t tls;
    uint64_t x8;
    uint64_t val;
};
extern PcTraceEntry g_pc_trace[64];
extern std::atomic<uint64_t> g_pc_trace_idx;
#ifdef MARIACHII_JIT_TEST_HOOKS
extern std::atomic<uint64_t> test_gpr_borrow_scopes, test_vector_borrows, test_fp_to_int_calls;
#endif



namespace a64_jit_internal {

// Use the result of LAHF and SETO in the JIT, with x86 subtraction's
// borrow convention. Architectural NZCV is materialized only at boundaries.
constexpr uint32_t PackJitFlags(uint32_t nzcv) {
    return (((nzcv >> 28) * 0x1081u) & 0xc101u) ^ 0x300u;
}
constexpr uint32_t GuestFlags(uint32_t native) {
    return (((native & 0xc101u) * 0x10210000u) & 0xf0000000u) ^ 0x20000000u;
}
static_assert([] {
    for (uint32_t i = 0; i < 16; ++i)
        if (GuestFlags(PackJitFlags(i << 28)) != (i << 28)) return false;
    return true;
}());

inline bool IsFastStubSvc(uint32_t svc_num) {
    constexpr uint64_t kMask =
        (1ull << 0x0bu) | // SleepThread (yield when ns<=0 && !waiters && !preempt)
        (1ull << 0x0cu) | // GetThreadPriority
        (1ull << 0x0eu) | // GetThreadCoreMask
        (1ull << 0x11u) | // SignalEvent
        (1ull << 0x12u) | // ClearEvent
        (1ull << 0x17u) | // ResetSignal
        (1ull << 0x18u) | // WaitSynchronization (ready or timeout==0)
        (1ull << 0x19u) | // CancelSynchronization
        (1ull << 0x1au) | // ArbitrateLock (uncontended / short spin)
        (1ull << 0x1bu) | // ArbitrateUnlock
        (1ull << 0x1du) | // SignalProcessWideKey
        (1ull << 0x25u) | // GetThreadId
        (1ull << 0x29u) | // GetInfo
        (1ull << 0x34u) | // WaitForAddress (non-blocking / short spin)
        (1ull << 0x35u) | // SignalToAddress
        (1ull << 0x36u);  // SynchronizePreemptionState (when !waiters && !preempt)
    return svc_num < 64u && ((kMask >> svc_num) & 1ull) != 0ull;
}

// Shared FP/SIMD runtime helper declarations (defined in a64_jit_fp_simd.cpp).
extern "C" uint32_t MariachiiReadFpsr(CpuState* st, A64Jit* jit);
extern "C" void MariachiiWriteFpsr(CpuState* st, uint64_t val);
extern "C" uint32_t MariachiiWriteFpcr(CpuState* st, uint64_t val, A64Jit* jit);

// Forward-declare CodegenCtx for BorrowScope-safe NEON emitter helpers.
struct CodegenCtx;

// Shared narrow/table-lookup emitter helpers (defined in a64_jit_fp_simd.cpp).
void EmitNarrow(CodegenCtx& cx, uint32_t rd, uint32_t rn, unsigned size, bool high,
                unsigned shift = 0, bool round = false);
void EmitSatNarrow(CodegenCtx& cx, uint32_t rd, uint32_t rn, uint32_t size,
                   bool is_unsigned_dst, bool high);
void EmitPairwiseLong(CodegenCtx& cx, uint32_t rd, uint32_t rn, uint32_t sz,
                      bool is_u, bool accumulate, bool q);
void EmitTableLookup(CodegenCtx& cx, uint32_t rd, uint32_t rn, uint32_t rm,
                     uint32_t len, bool keep, bool q);
void EmitQdMulH16(CodegenCtx& cx, bool is_round, bool is_q, uint32_t rd);
extern "C" void MariachiiSimdNarrowWiden(CpuState* st, uint32_t insn);
void MariachiiSimd2RegMiscInt(CpuState* st, uint32_t insn);
void MariachiiSimd3Diff(CpuState* st, uint32_t insn);

constexpr int32_t kOffX(uint32_t rn) { return static_cast<int32_t>(offsetof(CpuState, x) + rn * 8) - kJitStateBias; }
static_assert(kOffX(4) >= -128 && kOffX(30) <= 127);

inline void EmitStateArg(X64Emitter& e) {
    e.Lea(RDI, R14, -kJitStateBias, true);
}

constexpr int32_t kOffSp = static_cast<int32_t>(offsetof(CpuState, sp)) - kJitStateBias;
constexpr int32_t kOffPc = static_cast<int32_t>(offsetof(CpuState, pc)) - kJitStateBias;
constexpr int32_t kOffNzcv = static_cast<int32_t>(offsetof(CpuState, nzcv)) - kJitStateBias;
constexpr int32_t kOffJitFlags = static_cast<int32_t>(offsetof(CpuState, jit_flags)) - kJitStateBias;
constexpr int32_t kOffHalt = static_cast<int32_t>(offsetof(CpuState, halt_reason)) - kJitStateBias;
constexpr int32_t kOffSvc = static_cast<int32_t>(offsetof(CpuState, svc_num)) - kJitStateBias;
constexpr int32_t kOffCoreId = static_cast<int32_t>(offsetof(CpuState, core_id)) - kJitStateBias;
constexpr int32_t kOffTpidr = static_cast<int32_t>(offsetof(CpuState, tpidr_el0)) - kJitStateBias;
constexpr int32_t kOffTpidrro = static_cast<int32_t>(offsetof(CpuState, tpidrro_el0)) - kJitStateBias;
constexpr int32_t kOffFastmem = static_cast<int32_t>(offsetof(CpuState, fastmem_base)) - kJitStateBias;
constexpr int32_t kOffCntMul = static_cast<int32_t>(offsetof(CpuState, cntpct_mul)) - kJitStateBias;
constexpr int32_t kOffCntBase = static_cast<int32_t>(offsetof(CpuState, cntpct_base)) - kJitStateBias;
constexpr int32_t kOffExclAddr = static_cast<int32_t>(offsetof(CpuState, excl_addr)) - kJitStateBias;
constexpr int32_t kOffExclVal = static_cast<int32_t>(offsetof(CpuState, excl_val)) - kJitStateBias;
constexpr int32_t kOffExclValid = static_cast<int32_t>(offsetof(CpuState, excl_valid)) - kJitStateBias;
constexpr int32_t kOffPreemptPtr = static_cast<int32_t>(offsetof(CpuState, preempt_ptr)) - kJitStateBias;
constexpr int32_t kOffDirtyPages = static_cast<int32_t>(offsetof(CpuState, dirty_pages)) - kJitStateBias;
constexpr int32_t kOffDirtyPagesPtr = static_cast<int32_t>(offsetof(CpuState, dirty_pages_ptr)) - kJitStateBias;
constexpr int32_t kOffWaitersPtr = static_cast<int32_t>(offsetof(CpuState, waiters_ptr)) - kJitStateBias;
constexpr int32_t kOffReadWatchTable = static_cast<int32_t>(offsetof(CpuState, read_watch_table)) - kJitStateBias;
constexpr int32_t kOffReadWatchFn = static_cast<int32_t>(offsetof(CpuState, read_watch_fn)) - kJitStateBias;
constexpr int32_t kOffReadWatchCtx = static_cast<int32_t>(offsetof(CpuState, read_watch_ctx)) - kJitStateBias;
constexpr int32_t kOffFpcr = static_cast<int32_t>(offsetof(CpuState, fpcr)) - kJitStateBias;
constexpr int32_t kOffFpsr = static_cast<int32_t>(offsetof(CpuState, fpsr)) - kJitStateBias;
constexpr int32_t kOffGuestMxcsr = static_cast<int32_t>(offsetof(CpuState, guest_mxcsr)) - kJitStateBias;
constexpr int32_t kOffHostMxcsr = static_cast<int32_t>(offsetof(CpuState, host_mxcsr)) - kJitStateBias;

// Folds live hardware MXCSR sticky bits [IE(0), ZE(2), OE(3), UE(4), PE(5)] into CpuState::fpsr [0..4].
// Uses a 16-byte stack scratch slot (maintaining 16B alignment). Clobbers t1, t2, and host EFLAGS.
inline void EmitFoldMxcsrToFpsr(X64Emitter& e, Reg t1, Reg t2) {
    e.SubImm32(RSP, 16, true);
    e.Stmxcsr(RSP, 0);
    e.Load32(t1, RSP, 0);
    e.AddImm32(RSP, 16, true);
    e.Mov(t2, t1, false);
    e.AndImm32(t2, 1, false);      // IE (bit 0) -> IOC (bit 0)
    e.ShrImm(t1, 1, false);
    e.AndImm32(t1, 0x1E, false);   // ZE..PE (bits 2..5) -> DZC..IXC (bits 1..4)
    e.Or(t1, t2, false);
    e.OrMemReg32(R14, kOffFpsr, t1);
}
extern std::atomic<uint32_t> g_zero_preempt;
constexpr int32_t kOffVMem(uint32_t vn) { return static_cast<int32_t>(offsetof(CpuState, v) + vn * 16) - kJitStateBias; }

struct ColdStub {
    enum Kind : uint8_t {
        PreemptPc, PreemptReg, ChainPc, FlatLookupOnly, DynJump, DynCall,
        JmpRcx, RetMiss, RetMismatch, DirtyCross, ReadWatch, Tier2Promote, BorrowExit
    };
    Kind kind;
    size_t patch_off = 0;
    uint64_t pc = 0;
    bool check_preempt = false;
    size_t resume_off = 0;
    size_t target_idx = 0;
    int32_t borrow_scope = -1;
    uint32_t slot = 0;
};

// Marks 4 KiB page(s) touched by guest store [addr_reg + disp .. +span_bytes-1] in CpuState::dirty_pages.
// Preserves addr_reg, all pinned guest registers, and all XMM registers; clobbers only t1, t2, and host EFLAGS.
inline void EmitMarkDirtyPage(X64Emitter& e, uint8_t track_dirty, Reg addr_reg, int32_t disp,
                              uint32_t span_bytes, Reg t1 = R8, Reg t2 = R10,
                              std::vector<ColdStub>* cold_stubs = nullptr) {
    if (track_dirty == 0u) return;
    auto load_dp_table = [&]() {
        if (track_dirty >= 2u) {
            e.Load64(t2, R14, kOffDirtyPagesPtr);
            e.Load64(t2, t2, 0);
        } else {
            e.Load64(t2, R14, kOffDirtyPages);
        }
    };
    if (disp != 0) e.Lea(t1, addr_reg, disp, true);
    else e.Mov(t1, addr_reg, true);
    if (span_bytes > 1u && span_bytes <= kDirtyPageSize) {
        // Zero-RFO fast path: cmp byte [t2+t1], 1 keeps dirty_pages cache lines in Shared (S) state
        // across all 6 Zen 2 cores after the first store to a 16 KiB page this frame!
        e.Mov(t2, t1, false);
        e.ShrImm(t1, kDirtyPageShift, true);
        e.AndImm32(t1, static_cast<uint32_t>(kDirtyPageMask), false);
        e.AndImm32(t2, kDirtyPageSize - 1u, false);
        e.CmpImm32(t2, static_cast<int32_t>(kDirtyPageSize - span_bytes), false);
        load_dp_table();
        if (cold_stubs != nullptr && t1 == R8 && t2 == R10) {
            const size_t j_cross = e.JccRel32Placeholder(CC_A);
            e.CmpMem8IndexedImm(t2, t1, 0, 1);
            const size_t j_done = e.JccRel8Placeholder(CC_E);
            e.StoreImm8Indexed(t2, t1, 0, 1);
            e.PatchRel8(j_done, e.Size());
            cold_stubs->push_back({ColdStub::DirtyCross, j_cross, 0, false, e.Size()});
        } else {
            const size_t j_cross = e.JccRel8Placeholder(CC_A);
            e.CmpMem8IndexedImm(t2, t1, 0, 1);
            const size_t j_done = e.JccRel8Placeholder(CC_E);
            e.StoreImm8Indexed(t2, t1, 0, 1);
            const size_t j_done2 = e.JmpRel8Placeholder();
            e.PatchRel8(j_cross, e.Size());
            e.StoreImm8Indexed(t2, t1, 0, 1);
            e.AddImm32(t1, 1, false);
            e.AndImm32(t1, static_cast<uint32_t>(kDirtyPageMask), false);
            e.StoreImm8Indexed(t2, t1, 0, 1);
            e.PatchRel8(j_done, e.Size());
            e.PatchRel8(j_done2, e.Size());
        }
    } else {
        e.ShrImm(t1, kDirtyPageShift, true);
        e.AndImm32(t1, static_cast<uint32_t>(kDirtyPageMask), false);
        load_dp_table();
        if (span_bytes <= 1u) {
            e.CmpMem8IndexedImm(t2, t1, 0, 1);
            const size_t j_done = e.JccRel8Placeholder(CC_E);
            e.StoreImm8Indexed(t2, t1, 0, 1);
            e.PatchRel8(j_done, e.Size());
        } else {
            e.StoreImm8Indexed(t2, t1, 0, 1);
            e.Lea(t1, addr_reg, disp + static_cast<int32_t>(span_bytes - 1u), true);
            e.ShrImm(t1, kDirtyPageShift, true);
            e.AndImm32(t1, static_cast<uint32_t>(kDirtyPageMask), false);
            e.StoreImm8Indexed(t2, t1, 0, 1);
        }
    }
}

// 10 hot A64 SIMD/FP registers v0..v9 pinned into Zen 2 XMM8..XMM15 (v0..v7) + XMM6..XMM7 (v8..v9)
// across all blocks (leaving XMM0..XMM5 as scratch). All 10 are caller-saved on System V / PS5 ABI.
constexpr uint32_t kNumPinnedV = 10u;
inline Xmm PinnedV(uint32_t vn) { return (vn < 8u) ? static_cast<Xmm>(8u + vn) : static_cast<Xmm>(vn - 2u); }
inline void EmitLoadV128(X64Emitter& e, Xmm dst, uint32_t vn) {
    if (vn < kNumPinnedV) e.Movdqa(dst, PinnedV(vn));
    else e.MovdquLoad(dst, R14, kOffVMem(vn));
}
inline void EmitStoreV128(X64Emitter& e, uint32_t vd, Xmm src) {
    if (vd < kNumPinnedV) e.Movdqa(PinnedV(vd), src);
    else e.MovdquStore(R14, kOffVMem(vd), src);
}
inline void EmitZeroVHi64(X64Emitter& e, uint32_t vd) {
    if (vd < kNumPinnedV) {
        e.MovqXmm(PinnedV(vd), PinnedV(vd));
    } else {
        e.StoreImm32(R14, kOffVMem(vd) + 8, 0);
        e.StoreImm32(R14, kOffVMem(vd) + 12, 0);
    }
}
inline void EmitFlushPinnedV(X64Emitter& e) {
    for (uint32_t v = 0; v < kNumPinnedV; ++v) e.MovdquStore(R14, kOffVMem(v), PinnedV(v));
    e.Store64(R14, kOffX(19), R9);
}
inline void EmitReloadPinnedV(X64Emitter& e) {
    for (uint32_t v = 0; v < kNumPinnedV; ++v) e.MovdquLoad(PinnedV(v), R14, kOffVMem(v));
    e.Load64(R9, R14, kOffX(19));
}
constexpr int32_t kOffTrampolineRsp = static_cast<int32_t>(offsetof(CpuState, trampoline_rsp)) - kJitStateBias;
constexpr int32_t kOffRspLimit = static_cast<int32_t>(offsetof(CpuState, rsb_guest)) - kJitStateBias; // trampoline_rsp - 512
constexpr int32_t kHwRsbMaxBytes = 512; // 32 nested BL/BLR calls * 16 B (matches Zen 2 32-entry HW RAS)
constexpr int32_t kOffIcacheGuest = static_cast<int32_t>(offsetof(CpuState, icache)) - kJitStateBias;
constexpr int32_t kOffIcacheHost = kOffIcacheGuest + 8;

// BEGIN exclusive-8-16 (byte/halfword LDXR/LDAXR + STXR/STLXR; tested standalone under x86-64)
// In: RCX = guest address. Out: RAX = loaded value, zero-extended. Arms the exclusive monitor.
inline void EmitLoadExclusiveNarrow(X64Emitter& e, uint32_t size) {
    if (size == 0) e.LoadIndexed8Zx(RAX, R15, RCX, 0);
    else e.LoadIndexed16Zx(RAX, R15, RCX, 0);
    e.Store64(R14, kOffExclAddr, RCX);
    e.Store64(R14, kOffExclVal, RAX);
    e.StoreImm32(R14, kOffExclValid, 1);
}
// In: RCX = guest address, RDX = value (low 8/16 bits stored). Out: R8 = 0 stored, 1 failed.
// Same rule as the 32/64-bit path: fails if the monitor was cleared, else a locked compare-exchange
// against the value LDXR saw. Always disarms the monitor.
inline void EmitStoreExclusiveNarrow(X64Emitter& e, uint32_t size, uint8_t track_dirty = 0u) {
    e.Load32(R8, R14, kOffExclValid);
    e.Test(R8, R8, false);
    const size_t j_invalid = e.JccRel32Placeholder(CC_E);
    e.Load64(R8, R14, kOffExclAddr);
    e.Cmp(R8, RCX, true);
    const size_t j_addr_mismatch = e.JccRel32Placeholder(CC_NE);
    e.Load64(RAX, R14, kOffExclVal);
    if (size == 0) e.LockCmpxchgIndexed8(R15, RCX, RDX);
    else e.LockCmpxchgIndexed16(R15, RCX, RDX);
    e.Setcc(CC_NE, R8);
    e.Movzx8To32(R8, R8);
    EmitMarkDirtyPage(e, track_dirty, RCX, 0, 1u << size, RAX, R10);
    const size_t j_done = e.JmpRel32Placeholder();
    e.PatchRel32(j_invalid, e.Size());
    e.PatchRel32(j_addr_mismatch, e.Size());
    e.MovImm32(R8, 1);
    e.PatchRel32(j_done, e.Size());
    e.StoreImm32(R14, kOffExclValid, 0);
}
// END exclusive-8-16

// 8 hot A64 guest registers pinned into Zen 2 host registers across all blocks:
//   X0 -> RBX, X1 -> RBP, X2 -> R12, X3 -> R13, X8 -> R11, X19 -> R9, SP -> RSI, X29(FP) -> RDI
//   R14 = biased CpuState base, R15 = fastmem_base
//   Scratch: RAX, RCX, RDX, R8, R10
inline bool GetPinnedReg(uint32_t rn, bool sp_mode, Reg* out) {
    if (rn == 0) { *out = RBX; return true; }
    if (rn == 1) { *out = RBP; return true; }
    if (rn == 2) { *out = R12; return true; }
    if (rn == 3) { *out = R13; return true; }
    if (rn == 8) { *out = R11; return true; }
    if (rn == 19) { *out = R9; return true; }
    if (rn == 29) { *out = RDI; return true; }
    if (rn == 31 && sp_mode) { *out = RSI; return true; }
    return false;
}

// BEGIN scalar-fp-minmax (tested as x86-64 against arm64 hardware results)
// XMM0 = Vn, XMM1 = Vm (scalar in lane 0, upper lanes zero) -> XMM0 = A64 FMAX/FMIN/FMAXNM/FMINNM.
// Fast path (ordered, not equal) is ucomis + two untaken branches + max/min. Equal values take the
// AND/OR of the bit patterns so +0/-0 come out as A64 has them. NaNs go through add, which returns
// the first NaN operand quieted. Known gap: with a quiet NaN in Vn and a signaling NaN in Vm, A64
// returns the quieted Vm and this returns Vn; FMAXNM/FMINNM treat a signaling NaN like a quiet one.
inline void EmitScalarFpMinMax(X64Emitter& e, bool is_d, bool is_max, bool is_nm) {
    if (is_d) e.Ucomisd(XMM0, XMM1); else e.Ucomiss(XMM0, XMM1);
    const size_t j_nan = e.JccRel32Placeholder(CC_P);
    const size_t j_ne = e.JccRel32Placeholder(CC_NE);
    if (is_max) e.Pand(XMM0, XMM1); else e.Por(XMM0, XMM1);
    const size_t j_done0 = e.JmpRel32Placeholder();
    e.PatchRel32(j_ne, e.Size());
    if (is_d) { if (is_max) e.Maxsd(XMM0, XMM1); else e.Minsd(XMM0, XMM1); }
    else { if (is_max) e.Maxss(XMM0, XMM1); else e.Minss(XMM0, XMM1); }
    const size_t j_done1 = e.JmpRel32Placeholder();
    e.PatchRel32(j_nan, e.Size());
    size_t j_done2 = 0, j_done3 = 0;
    if (is_nm) {
        if (is_d) e.Ucomisd(XMM0, XMM0); else e.Ucomiss(XMM0, XMM0);
        const size_t j_a_nan = e.JccRel32Placeholder(CC_P);
        // Vn is a number, Vm is NaN: keep Vn only when Vm is qNaN (sNaN propagates quieted per ARMv8-A).
        e.MovXmmToGpr(RAX, XMM1, is_d);
        if (is_d) { e.ShrImm(RAX, 51, true); e.TestImm32(RAX, 1, false); }
        else { e.TestImm32(RAX, 0x00400000, false); }
        j_done2 = e.JccRel32Placeholder(CC_NE);
        const size_t j_b_snan = e.JmpRel32Placeholder();
        e.PatchRel32(j_a_nan, e.Size());
        if (is_d) e.Ucomisd(XMM1, XMM1); else e.Ucomiss(XMM1, XMM1);
        const size_t j_both = e.JccRel32Placeholder(CC_P);
        // Vn is NaN, Vm is a number: return Vm only when Vn is qNaN (sNaN propagates quieted per ARMv8-A).
        e.MovXmmToGpr(RAX, XMM0, is_d);
        if (is_d) { e.ShrImm(RAX, 51, true); e.TestImm32(RAX, 1, false); }
        else { e.TestImm32(RAX, 0x00400000, false); }
        const size_t j_a_snan = e.JccRel32Placeholder(CC_E);
        e.Xorps(XMM0, XMM0);
        e.Por(XMM0, XMM1);
        j_done3 = e.JmpRel32Placeholder();
        e.PatchRel32(j_b_snan, e.Size());
        e.PatchRel32(j_a_snan, e.Size());
        e.PatchRel32(j_both, e.Size());
    }
    if (is_d) e.Addsd(XMM0, XMM1); else e.Addss(XMM0, XMM1);
    e.PatchRel32(j_done0, e.Size());
    e.PatchRel32(j_done1, e.Size());
    if (is_nm) { e.PatchRel32(j_done2, e.Size()); e.PatchRel32(j_done3, e.Size()); }
}
// END scalar-fp-minmax

inline int64_t SignExtend(uint64_t val, unsigned bits) {
    const unsigned shift = 64 - bits;
    return static_cast<int64_t>(val << shift) >> shift;
}

// ARMv8 DecodeBitMasks for logical immediate instructions (AND/ORR/EOR/ANDS imm)
inline bool DecodeBitMask(bool is64, uint32_t n, uint32_t imms, uint32_t immr, uint64_t* out_mask) {
    const uint32_t combined = (n << 6) | (~imms & 0x3Fu);
    if (combined == 0) return false;
    const unsigned len = 31u - static_cast<unsigned>(__builtin_clz(combined));
    if (len < 1 || (!is64 && len >= 6)) return false;

    const uint32_t levels = (1u << len) - 1u;
    const uint32_t s = imms & levels;
    const uint32_t r = immr & levels;
    if (s == levels) return false;

    const unsigned esize = 1u << len;
    const uint64_t welem = (s + 1 == 64) ? ~0ull : ((1ull << (s + 1)) - 1ull);
    // Rotate right `welem` by `r` within `esize` bits
    uint64_t rotated = welem;
    if (r != 0) {
        const uint64_t emask = (esize == 64) ? ~0ull : ((1ull << esize) - 1ull);
        rotated = ((welem >> r) | (welem << (esize - r))) & emask;
    }
    // Replicate `rotated` across 64 bits
    uint64_t result = 0;
    for (unsigned pos = 0; pos < 64; pos += esize) {
        result |= rotated << pos;
    }
    if (!is64) result &= 0xffffffffull;
    *out_mask = result;
    return true;
}

// LAHF, SETO and MOV leave EFLAGS intact, so a following branch or
// conditional move can consume the original CMP directly.
inline void SaveCompareFlags(X64Emitter& e) {
    e.Lahf();
    e.Setcc(CC_O, RAX);
    e.Store32(R14, kOffJitFlags, RAX);
}

inline void CaptureFlags(X64Emitter& e, bool is_sub) {
    e.Mov(RDX, RAX);
    // ADD returns carry, AND clears carry and overflow. Both need !CF.
    if (!is_sub) e.Cmc();
    SaveCompareFlags(e);
    e.Mov(RAX, RDX);
}

inline void ReadNzcv(X64Emitter& e) {
    e.Load32(RAX, R14, kOffJitFlags);
    e.AndImm32(RAX, 0xc101, false);
    e.ImulImm32(RAX, RAX, 0x10210000);
    e.AndImm32(RAX, static_cast<int32_t>(0xf0000000u), false);
    e.XorImm32(RAX, 1u << 29, false);
}

inline void WriteNzcv(X64Emitter& e) {
    e.ShrImm(RAX, 28, false);
    e.ImulImm32(RAX, RAX, 0x1081);
    e.AndImm32(RAX, 0xc101, false);
    e.XorImm32(RAX, 0x300, false);
    e.Store32(R14, kOffJitFlags, RAX);
}

// Maps A64 condition code directly to x86_64 Jcc after native SUB/CMP (exact 1:1!)
inline bool A64CondToX64AfterSub(uint32_t cond, Cc* out_cc) {
    switch (cond) {
    case 0x0: *out_cc = CC_E;  return true; // EQ
    case 0x1: *out_cc = CC_NE; return true; // NE
    case 0x2: *out_cc = CC_AE; return true; // CS/HS (A64 C==1 == x86 CF==0)
    case 0x3: *out_cc = CC_B;  return true; // CC/LO (A64 C==0 == x86 CF==1)
    case 0x4: *out_cc = CC_S;  return true; // MI
    case 0x5: *out_cc = CC_NS; return true; // PL
    case 0x6: *out_cc = CC_O;  return true; // VS
    case 0x7: *out_cc = CC_NO; return true; // VC
    case 0x8: *out_cc = CC_A;  return true; // HI (CF==0 && ZF==0)
    case 0x9: *out_cc = CC_BE; return true; // LS (CF==1 || ZF==1)
    case 0xA: *out_cc = CC_GE; return true; // GE
    case 0xB: *out_cc = CC_L;  return true; // LT
    case 0xC: *out_cc = CC_G;  return true; // GT
    case 0xD: *out_cc = CC_LE; return true; // LE
    default: return false;
    }
}

// Returns true ONLY when ARMv8 NZCV is provably clobbered before any instruction can read it.
inline bool AreFlagsDeadAt(const uint32_t* code, size_t count, size_t start_idx) {
    size_t idx = start_idx;
    uint32_t steps = 0u;
    uint32_t b_hops = 0u;
    size_t hop_seen[2]{SIZE_MAX, SIZE_MAX};
    while (idx < count && steps < 16u) {
        const uint32_t w = code[idx];
        ++steps;
        // Flag readers -> NOT dead
        if ((w & 0xFF000010u) == 0x54000000u) return false; // B.cond
        if ((w & 0x1FE00800u) == 0x1A800000u) return false; // CSEL/CSINC/CSINV/CSNEG
        if ((w & 0x3FE00400u) == 0x3A400000u) return false; // CCMN/CCMP
        if ((w & 0x1FE0FC00u) == 0x1A000000u) return false; // ADC/ADCS/SBC/SBCS
        if ((w & 0xFF200C00u) == 0x1E200C00u) return false; // FCSEL
        if ((w & 0xFF200C00u) == 0x1E200400u) return false; // FCCMP/FCCMPE
        if ((w & 0xFFF00000u) == 0xD5300000u) return false; // MRS
        // Unconditional intra-region B: follow up to 2 hops so loops like
        // `fcmp; b.ge; fcmp; b.ls; fcvtzs; b loop_top` prove flags dead and fuse FCMP+B.cond.
        if ((w & 0xFC000000u) == 0x14000000u) {
            if (b_hops >= 2u) return false;
            const int32_t imm26 = static_cast<int32_t>(w << 6) >> 6;
            const int64_t next = static_cast<int64_t>(idx) + static_cast<int64_t>(imm26);
            if (next < 0 || static_cast<size_t>(next) >= count) return false;
            const size_t nidx = static_cast<size_t>(next);
            if (nidx == start_idx || nidx == hop_seen[0] || nidx == hop_seen[1]) return false;
            hop_seen[b_hops++] = nidx;
            idx = nidx;
            continue;
        }
        // Conditional/indirect branches out of linear path -> conservative false
        if ((w & 0x7E000000u) == 0x34000000u) return false; // CBZ/CBNZ
        if ((w & 0x7E000000u) == 0x36000000u) return false; // TBZ/TBNZ
        if ((w & 0xFFFFFC1Fu) == 0xD61F0000u || (w & 0xFFFFFB1Fu) == 0xD61F081Fu ||
            (w & 0xFFFFFB00u) == 0xD71F0800u) return false; // BR/BRAA*
        // The guest can observe NZCV across an ABI boundary even if its
        // calling convention permits the callee to clobber those flags.
        if ((w & 0xFC000000u) == 0x94000000u || (w & 0xFE000000u) == 0xD6000000u ||
            (w & 0xFF000000u) == 0xD4000000u) return false; // BL, register branches, exceptions
        // Flag clobberers -> provably DEAD
        if ((w & 0x3F000000u) == 0x31000000u) return true;  // ADDS/SUBS imm
        if ((w & 0x3F200000u) == 0x2B000000u) return true;  // ADDS/SUBS shifted reg
        if ((w & 0x3FE00000u) == 0x2B200000u) return true;  // ADDS/SUBS extended reg
        if ((w & 0x7F800000u) == 0x72000000u) return true;  // ANDS imm
        if ((w & 0x7F800000u) == 0x6A000000u) return true;  // ANDS/BICS shifted reg
        if ((w & 0xFF20FC07u) == 0x1E202000u) return true;  // FCMP
        ++idx;
    }
    return false;
}

// BEGIN exclusive-pairs (LDXP/LDAXP + STXP/STLXP; tested standalone under x86-64)
constexpr int32_t kOffExclValHi = static_cast<int32_t>(offsetof(CpuState, excl_val_hi)) - kJitStateBias;
// In: RCX = guest address. Out: RAX = first register's value, RDX = second's. Arms the monitor
// (32-bit pair: one 64-bit value in excl_val; 64-bit pair: excl_val + excl_val_hi).
inline void EmitLoadExclusivePair(X64Emitter& e, bool is64) {
    e.LoadIndexed64(RAX, R15, RCX, 0);
    if (is64) {
        e.LoadIndexed64(RDX, R15, RCX, 8);
        e.Store64(R14, kOffExclValHi, RDX);
    } else {
        e.Mov(RDX, RAX);
        e.ShrImm(RDX, 32);
    }
    e.Store64(R14, kOffExclAddr, RCX);
    e.Store64(R14, kOffExclVal, RAX);
    e.StoreImm32(R14, kOffExclValid, 1);
}
// In: R8 = guest address, R10 = low 64 bits to store, RCX = high 64 bits (64-bit pair only; for a
// 32-bit pair R10 already holds both words). Out: R8 = 0 stored, 1 failed. Same monitor rule as STXR.
// cmpxchg16b needs RCX:RBX, and RBX holds guest X0, so RBX is saved on the host stack around it.
inline void EmitStoreExclusivePair(X64Emitter& e, bool is64, uint8_t track_dirty = 0u) {
    e.Load32(RAX, R14, kOffExclValid);
    e.Test(RAX, RAX, false);
    const size_t j_invalid = e.JccRel32Placeholder(CC_E);
    e.Load64(RAX, R14, kOffExclAddr);
    e.Cmp(RAX, R8, true);
    const size_t j_addr_mismatch = e.JccRel32Placeholder(CC_NE);
    e.Load64(RAX, R14, kOffExclVal);
    if (is64) {
        e.Load64(RDX, R14, kOffExclValHi);
        e.Push(RBX);
        e.Mov(RBX, R10);
        e.LockCmpxchg16bIndexed(R15, R8);
        e.Pop(RBX);
    } else {
        e.LockCmpxchgIndexed(R15, R8, R10, true);
    }
    e.Setcc(CC_NE, R10);
    e.Movzx8To32(R10, R10);
    EmitMarkDirtyPage(e, track_dirty, R8, 0, is64 ? 16u : 8u, RAX, RDX);
    e.Mov(R8, R10, false);
    const size_t j_done = e.JmpRel32Placeholder();
    e.PatchRel32(j_invalid, e.Size());
    e.PatchRel32(j_addr_mismatch, e.Size());
    e.MovImm32(R8, 1);
    e.PatchRel32(j_done, e.Size());
    e.StoreImm32(R14, kOffExclValid, 0);
}
// END exclusive-pairs

// Simple predicates read AH or AL directly. For signed comparisons,
// AL is exactly 0 or 1. Adding 127 restores OF, then SAHF restores SF/ZF.
inline Cc EmitCondition(X64Emitter& e, uint32_t cond) {
    if (cond < 10u) {
        constexpr uint8_t masks[] = {0x40, 0x01, 0x80, 0x01, 0x41};
        e.TestMem8Imm(R14, kOffJitFlags + (cond / 2u == 3u ? 0 : 1), masks[cond >> 1]);
        const bool inverted = cond / 2u == 1u || cond / 2u == 4u;
        return ((cond & 1u) != 0u) != inverted ? CC_E : CC_NE;
    }
    if (cond < 14u) {
        e.Load32(RAX, R14, kOffJitFlags);
        e.AddAlImm8(127);
        e.Sahf();
        constexpr Cc codes[] = {CC_GE, CC_L, CC_G, CC_LE};
        return codes[cond - 10];
    }
    e.Xor(RAX, RAX, false);
    return CC_E;
}

inline void EmitExit(X64Emitter& e, uint64_t next_pc, HaltReason reason, uint32_t svc_num = 0) {
    e.MovImm64(RAX, next_pc);
    e.Store64(R14, kOffPc, RAX);
    e.StoreImm32(R14, kOffHalt, static_cast<uint32_t>(reason));
    if (reason == HaltReason::Svc) {
        e.StoreImm32(R14, kOffSvc, svc_num);
    }
    e.Load64(RSP, R14, kOffTrampolineRsp);
    e.Ret();
}

inline void EmitDynamicExit(X64Emitter& e, Reg pc_reg, HaltReason reason) {
    e.Store64(R14, kOffPc, pc_reg);
    e.StoreImm32(R14, kOffHalt, static_cast<uint32_t>(reason));
    e.Load64(RSP, R14, kOffTrampolineRsp);
    e.Ret();
}

struct LocalBranchPatch {
    uint32_t target_idx = 0;
    int32_t* rw_disp = nullptr;
    const uint8_t* rx_next_rip = nullptr;
};

// Keep each branch's PC and patch site local. Only the immutable tail
// following the PC load can be shared, within the current code epoch.
inline bool JumpToTail(X64Emitter& e, const uint8_t* rx, const uint8_t*& tail) {
    if (e.Overflowed()) return true;
    if (tail) {
        const intptr_t rel = reinterpret_cast<intptr_t>(tail) -
                             (reinterpret_cast<intptr_t>(rx + e.Size()) + 5);
        if (rel >= INT32_MIN && rel <= INT32_MAX) {
            e.JmpRel32Imm(static_cast<int32_t>(rel));
            return true;
        }
    }
    tail = rx + e.Size();
    return false;
}

inline void EmitFlatLookupFallback(X64Emitter& e, const uint8_t* rx, const uint8_t*& tail,
                            const uint32_t* flat_table, uint64_t rx_base,
                            uint64_t flat_base, size_t flat_entries, uint64_t target_pc) {
    if (!flat_table || target_pc < flat_base || ((target_pc - flat_base) >> 2) >= flat_entries ||
        ((target_pc - flat_base) & 3u)) {
        EmitExit(e, target_pc, HaltReason::UncompiledBranch);
        return;
    }
    // Each four-byte guest instruction has one four-byte host offset.
    // RAX remains the exact guest PC on a miss. Only RAX/RCX are scratch.
    e.MovImm64(RAX, target_pc);
    if (JumpToTail(e, rx, tail)) return;
    e.MovImm64(RCX, reinterpret_cast<uint64_t>(flat_table) - flat_base);
    e.LoadIndexed32(RCX, RCX, RAX);
    e.Test(RCX, RCX, false);
    const size_t j_miss = e.JccRel32Placeholder(CC_E);
    e.MovImm64(RAX, rx_base);
    e.Add(RAX, RCX, true);
    e.JmpReg(RAX);
    e.PatchRel32(j_miss, e.Size());
    EmitDynamicExit(e, RAX, HaltReason::UncompiledBranch);
}

inline void EmitFastChainExit(X64Emitter& e, uint8_t* slice_rw, const uint8_t* slice_rx, const uint8_t*& lookup,
                       const uint32_t* flat_table, uint64_t rx_base, uint64_t flat_base, size_t flat_entries,
                       uint64_t target_pc, std::vector<LocalBranchPatch>* out_patches = nullptr,
                       std::vector<ColdStub>* out_cold = nullptr,
                       std::vector<LocalBranchPatch>* out_tier1_sites = nullptr) {
    if (flat_table != nullptr && target_pc >= flat_base) {
        const uint64_t idx = (target_pc - flat_base) >> 2;
        if (idx < flat_entries) {
            if (const uint32_t off = __atomic_load_n(&flat_table[idx], __ATOMIC_ACQUIRE);
                off != 0u && slice_rx != nullptr) {
                if (out_tier1_sites != nullptr && slice_rw != nullptr) {
                    while (!e.Overflowed() && ((reinterpret_cast<uintptr_t>(slice_rw + e.Size()) + 1u) & 3u) != 0u) {
                        e.Emit8(0x90);
                    }
                }
                const intptr_t existing = static_cast<intptr_t>(rx_base + off);
                const size_t disp_off = e.Size() + 1u;
                const intptr_t next_rip = reinterpret_cast<intptr_t>(slice_rx) + static_cast<intptr_t>(disp_off) + 4;
                const int64_t rel = existing - next_rip;
                if (rel >= INT32_MIN && rel <= INT32_MAX) {
                    e.JmpRel32Imm(static_cast<int32_t>(rel));
                    if (out_tier1_sites != nullptr && slice_rw != nullptr) {
                        out_tier1_sites->push_back({static_cast<uint32_t>(idx),
                                                    reinterpret_cast<int32_t*>(slice_rw + disp_off),
                                                    slice_rx + disp_off + 4u});
                    }
                    return;
                }
            }
            // Emit a 4-byte-aligned-disp JMP placeholder so GetOrCompile atomically back-patches
            // rel32 into a direct 0-cycle JMP rel32 as soon as target_pc is compiled!
            if (out_patches != nullptr && slice_rw != nullptr && slice_rx != nullptr) {
                while (!e.Overflowed() && ((reinterpret_cast<uintptr_t>(slice_rw + e.Size()) + 1u) & 3u) != 0u) {
                    e.Emit8(0x90);
                }
                const size_t disp_off = e.JmpRel32Placeholder();
                out_patches->push_back({static_cast<uint32_t>(idx),
                                        reinterpret_cast<int32_t*>(slice_rw + disp_off),
                                        slice_rx + disp_off + 4u});
                if (out_cold != nullptr) {
                    out_cold->push_back({ColdStub::FlatLookupOnly, disp_off, target_pc, false});
                    return;
                }
            }
            EmitFlatLookupFallback(e, slice_rx, lookup, flat_table, rx_base, flat_base, flat_entries, target_pc);
            return;
        }
    }
    EmitExit(e, target_pc, HaltReason::UncompiledBranch);
}

inline void EmitFastChainCall(X64Emitter& e, uint8_t* slice_rw, const uint8_t* slice_rx,
                       const uint32_t* flat_table, uint64_t rx_base, uint64_t flat_base, size_t flat_entries,
                       uint64_t target_pc, std::vector<LocalBranchPatch>* out_patches,
                       std::vector<ColdStub>* out_cold,
                       std::vector<LocalBranchPatch>* out_tier1_sites = nullptr) {
    if (flat_table != nullptr && target_pc >= flat_base) {
        const uint64_t idx = (target_pc - flat_base) >> 2;
        if (idx < flat_entries) {
            if (const uint32_t off = __atomic_load_n(&flat_table[idx], __ATOMIC_ACQUIRE);
                off != 0u && slice_rx != nullptr) {
                if (out_tier1_sites != nullptr && slice_rw != nullptr) {
                    while (!e.Overflowed() && ((reinterpret_cast<uintptr_t>(slice_rw + e.Size()) + 1u) & 3u) != 0u) {
                        e.Emit8(0x90);
                    }
                }
                const intptr_t existing = static_cast<intptr_t>(rx_base + off);
                const size_t disp_off = e.Size() + 1u;
                const intptr_t next_rip = reinterpret_cast<intptr_t>(slice_rx) + static_cast<intptr_t>(disp_off) + 4;
                const int64_t rel = existing - next_rip;
                if (rel >= INT32_MIN && rel <= INT32_MAX) {
                    e.CallRel32Imm(static_cast<int32_t>(rel));
                    if (out_tier1_sites != nullptr && slice_rw != nullptr) {
                        out_tier1_sites->push_back({static_cast<uint32_t>(idx),
                                                    reinterpret_cast<int32_t*>(slice_rw + disp_off),
                                                    slice_rx + disp_off + 4u});
                    }
                    return;
                }
            }
            if (out_patches != nullptr && slice_rw != nullptr && slice_rx != nullptr) {
                while (!e.Overflowed() && ((reinterpret_cast<uintptr_t>(slice_rw + e.Size()) + 1u) & 3u) != 0u) {
                    e.Emit8(0x90);
                }
                const size_t disp_off = e.CallRel32Placeholder();
                out_patches->push_back({static_cast<uint32_t>(idx),
                                        reinterpret_cast<int32_t*>(slice_rw + disp_off),
                                        slice_rx + disp_off + 4u});
                if (out_cold != nullptr) {
                    out_cold->push_back({ColdStub::FlatLookupOnly, disp_off, target_pc, false, 0});
                    return;
                }
            }
        }
    }
    const size_t disp_off = e.CallRel32Placeholder();
    out_cold->push_back({ColdStub::FlatLookupOnly, disp_off, target_pc, false, 0});
}

inline void EmitFastChainDynamicExit(X64Emitter& e, const uint32_t* flat_table, uint64_t rx_base,
                              uint64_t flat_base, size_t flat_entries,
                              Reg pc_reg, std::vector<ColdStub>* out_cold = nullptr) {
    if (flat_table != nullptr) {
        if (pc_reg != R10) e.Mov(R10, pc_reg, true);
        if (out_cold != nullptr) {
            // Fast 2-way set-associative L1D-resident XOR-hashed indirect jump cache (512 sets x 2 ways in 64B cacheline).
            e.Mov(RAX, R10, true);
            e.ShrImm(RAX, 2, true);
            e.Mov(RCX, RAX, true);
            e.ShrImm(RCX, 9, true);
            e.Xor(RAX, RCX, false);
            e.AndImm32(RAX, static_cast<int32_t>(CpuState::kIcacheEntries - 2u), false);
            e.ShlImm(RAX, 4, true);
            e.LoadIndexed64(RCX, R14, RAX, kOffIcacheGuest);
            e.Cmp(RCX, R10, true);
            out_cold->push_back({ColdStub::DynJump, e.JccRel32Placeholder(CC_NE), 0, false});
            e.LoadIndexed64(RCX, R14, RAX, kOffIcacheHost);
            e.JmpReg(RCX);
            return;
        }
        if (pc_reg != RAX) e.Mov(RAX, pc_reg, true);
        e.SubImm32(RAX, static_cast<int32_t>(flat_base), true);
        e.ShrImm(RAX, 2, true);
        e.CmpImm32(RAX, static_cast<int32_t>(flat_entries), true);
        const size_t j_miss1 = e.JccRel32Placeholder(CC_AE);
        e.ShlImm(RAX, 2, true);
        e.MovImm64(RCX, reinterpret_cast<uint64_t>(flat_table));
        e.LoadIndexed32(RAX, RCX, RAX, 0);
        e.Test(RAX, RAX, false);
        const size_t j_miss2 = e.JccRel32Placeholder(CC_E);
        e.MovImm64(RCX, rx_base);
        e.Add(RAX, RCX, true);
        e.JmpReg(RAX);
        const size_t miss_off = e.Size();
        e.PatchRel32(j_miss1, miss_off);
        e.PatchRel32(j_miss2, miss_off);
        EmitDynamicExit(e, R10, HaltReason::UncompiledBranch);
        return;
    }
    EmitDynamicExit(e, pc_reg, HaltReason::UncompiledBranch);
}

// Applies A64 extend option (UXTB=0, UXTH=1, UXTW=2, UXTX=3, SXTB=4, SXTH=5, SXTW=6, SXTX=7)
inline void ApplyExtend(X64Emitter& e, Reg dst, uint32_t option, uint8_t shift, bool is64) {
    switch (option) {
    case 0: e.Movzx8To32(dst, dst); break;
    case 1: e.Movzx16To32(dst, dst); break;
    case 2: e.Mov(dst, dst, false); break;
    case 3: break;
    case 4: e.Movsx8To64(dst, dst); break;
    case 5: e.Movsx16To64(dst, dst); break;
    case 6: e.Movsx32To64(dst, dst); break;
    case 7: break;
    default: break;
    }
    if (shift != 0) e.ShlImm(dst, shift, is64);
}

inline uint16_t VfpExpandImm16(uint32_t imm8) {
    const uint32_t sign = (imm8 >> 7) & 1u;
    const uint32_t exp_b = (imm8 >> 6) & 1u;
    const uint32_t exp_lo = (imm8 >> 4) & 3u;
    const uint32_t mant = imm8 & 0xFu;
    const uint32_t exp = ((exp_b ^ 1u) << 4) | (exp_b ? 0x0Cu : 0x00u) | exp_lo;
    return static_cast<uint16_t>((sign << 15) | (exp << 10) | (mant << 6));
}

inline uint32_t VfpExpandImm32(uint32_t imm8) {
    const uint32_t sign = (imm8 >> 7) & 1u;
    const uint32_t exp_b = (imm8 >> 6) & 1u;
    const uint32_t exp_lo = (imm8 >> 4) & 3u;
    const uint32_t mant = imm8 & 0xFu;
    const uint32_t exp = ((exp_b ^ 1u) << 7) | (exp_b ? 0x7Cu : 0x00u) | exp_lo;
    return (sign << 31) | (exp << 23) | (mant << 19);
}

inline uint64_t VfpExpandImm64(uint32_t imm8) {
    const uint64_t sign = (imm8 >> 7) & 1u;
    const uint64_t exp_b = (imm8 >> 6) & 1u;
    const uint64_t exp_lo = (imm8 >> 4) & 3u;
    const uint64_t mant = imm8 & 0xFu;
    const uint64_t exp = ((exp_b ^ 1u) << 10) | (exp_b ? 0x3FCull : 0x000ull) | exp_lo;
    return (sign << 63) | (exp << 52) | (mant << 48);
}

inline uint64_t AdvSimdExpandImm(uint32_t op, uint32_t cmode, uint32_t imm8) {
    uint64_t imm64 = 0;
    const uint32_t cm_hi = (cmode >> 1) & 7u;
    if (cm_hi <= 3) {
        const uint64_t w = static_cast<uint64_t>(imm8) << (cm_hi * 8);
        imm64 = w | (w << 32);
    } else if (cm_hi == 4 || cm_hi == 5) {
        const uint64_t h = static_cast<uint64_t>(imm8) << ((cm_hi - 4) * 8);
        imm64 = h | (h << 16) | (h << 32) | (h << 48);
    } else if (cm_hi == 6) {
        const uint64_t w = (cmode & 1u)
                               ? ((static_cast<uint64_t>(imm8) << 16) | 0xFFFFull)
                               : ((static_cast<uint64_t>(imm8) << 8) | 0xFFull);
        imm64 = w | (w << 32);
    } else {
        if ((cmode & 1u) == 0 && op == 0) {
            imm64 = static_cast<uint64_t>(imm8) * 0x0101010101010101ull;
        } else if ((cmode & 1u) == 0 && op == 1) {
            for (int b = 0; b < 8; ++b) {
                if ((imm8 >> b) & 1u) imm64 |= (0xFFull << (b * 8));
            }
        } else if ((cmode & 1u) == 1 && op == 0) {
            const uint64_t f = VfpExpandImm32(imm8);
            imm64 = f | (f << 32);
        } else {
            imm64 = VfpExpandImm64(imm8);
        }
    }
    return imm64;
}

extern "C" uint32_t MariachiiCrc32(uint32_t crc, uint64_t val, uint32_t sz_and_c);

inline const uint32_t* GetCrc32IeeeTable() {
    alignas(64) static uint32_t table[256];
    static bool inited = false;
    if (!inited) {
        for (uint32_t i = 0; i < 256u; ++i) {
            uint32_t c = i;
            for (int b = 0; b < 8; ++b) c = (c & 1u) ? ((c >> 1) ^ 0xEDB88320u) : (c >> 1);
            table[i] = c;
        }
        inited = true;
    }
    return table;
}

inline void EmitLoadConst128(X64Emitter& e, Xmm dst, Xmm tmp, uint64_t lo, uint64_t hi) {
    e.MovImm64(RAX, lo);
    e.MovGprToXmm(dst, RAX, true);
    e.MovImm64(RAX, hi);
    e.MovGprToXmm(tmp, RAX, true);
    e.Punpcklqdq(dst, tmp);
}

// XTN and the non-saturating shift-narrow instructions share the final
// deinterleave. A byte-aligned shift can be folded into the shuffle.


inline void EmitVectorFpMinMax4S(X64Emitter& e, bool is_max, bool is_nm) {
    auto copy = [&](Xmm d, Xmm s) { e.Xorps(d, d); e.Por(d, s); };
    if (is_nm) {
        copy(XMM2, XMM0); e.Cmpps(XMM2, XMM2, 3);  // Na: Vn is NaN
        copy(XMM3, XMM1); e.Cmpps(XMM3, XMM3, 3);  // Nb: Vm is NaN
        // ARMv8-A FMAXNM/FMINNM ignores only qNaN (bit 22 == 1); sNaN propagates quieted.
        copy(XMM4, XMM0); e.Pslld(XMM4, 9); e.Psrad(XMM4, 31); e.Pand(XMM4, XMM2); // Qa: Vn is qNaN
        copy(XMM5, XMM1); e.Pslld(XMM5, 9); e.Psrad(XMM5, 31); e.Pand(XMM5, XMM3); // Qb: Vm is qNaN
        e.Pandn(XMM3, XMM4);                       // (~Nb) & Qa: Vn is qNaN and Vm is a number
        e.Pandn(XMM2, XMM5);                       // (~Na) & Qb: Vm is qNaN and Vn is a number
        copy(XMM5, XMM0); e.Pxor(XMM5, XMM1);      // Vn ^ Vm
        copy(XMM4, XMM5); e.Pand(XMM4, XMM3);
        e.Pxor(XMM0, XMM4);                        // Vn := Vm where Vn is qNaN and Vm is number
        e.Pand(XMM5, XMM2);
        e.Pxor(XMM1, XMM5);                        // Vm := Vn where Vm is qNaN and Vn is number
    }
    copy(XMM2, XMM0); e.Cmpps(XMM2, XMM1, 0);      // E: ordered and equal (+0 == -0)
    copy(XMM3, XMM0);
    if (is_max) e.Maxps(XMM3, XMM1); else e.Minps(XMM3, XMM1);  // M
    copy(XMM4, XMM0);
    if (is_max) e.Pand(XMM4, XMM1); else e.Por(XMM4, XMM1);     // Z
    e.Pxor(XMM4, XMM3); e.Pand(XMM4, XMM2); e.Pxor(XMM3, XMM4); // M := Z on equal lanes
    copy(XMM2, XMM0); e.Cmpps(XMM2, XMM1, 3);      // U: unordered
    e.Addps(XMM0, XMM1);                           // Q (only kept on U lanes)
    e.Pxor(XMM0, XMM3); e.Pand(XMM0, XMM2); e.Pxor(XMM0, XMM3); // result = U ? Q : M
}
// END vector-fp-minmax


inline bool ReusableLeaf(const uint32_t* words, size_t body) {
    if (body > 8 || words[body] != 0xd65f03c0u) return false;
    for (size_t i = 0; i < body; ++i) {
        const uint32_t w = words[i];
        if ((w & 31u) == 30u) return false;
        if (w == 0xd503201fu || (w & ~31u) == 0xd53bd040u || (w & ~31u) == 0xd53bd060u ||
            (w & 0x1f000000u) == 0x10000000u || // ADR, ADRP
            (w & 0x3f800000u) == 0x11000000u || // ADD, SUB immediate
            (w & 0x3f200000u) == 0x0b000000u || // ADD, SUB shifted
            ((w & 0x1f000000u) == 0x0a000000u && (w & 0x60000000u) != 0x60000000u) ||
            (w & 0x7f800000u) == 0x52800000u || // MOVZ
            (w & 0x7f800000u) == 0x72800000u || // MOVK
            (w & 0x3fc00000u) == 0x39400000u)   // unsigned immediate LDR
            continue;
        return false;
    }
    return true;
}



inline void* PromoteFromLoopThunk(A64Jit* jit, uint32_t core_id, uint64_t entry_pc, uint64_t loop_pc, uint32_t slot) {
    return jit->PromoteFromLoop(core_id, entry_pc, loop_pc, slot);
}

struct LoopBorrowBinding {
    Reg host_reg{};
    uint8_t orig_guest = 0;
    uint8_t new_guest = 0;
};

struct LoopVBorrowBinding {
    Xmm host_xmm{};
    uint8_t orig_v = 0;
    uint8_t new_v = 0;
};

struct BorrowScope {
    size_t hdr_idx = 0;
    size_t tail_idx = 0;
    size_t preheader_off = 0;
    size_t loop_off = 0;
    std::vector<LoopBorrowBinding> gpr;
    std::vector<LoopVBorrowBinding> vreg;
    Reg gpr_map[32]{};
    bool is_gpr_pinned[32]{};
    Xmm v_map[32]{};
    bool is_v_pinned[32]{};

    void InitMaps() {
        for (uint32_t r = 0; r < 32u; ++r) {
            Reg p{};
            is_gpr_pinned[r] = ::mariachii::cpu::a64_jit_internal::GetPinnedReg(r, false, &p);
            gpr_map[r] = p;
        }
        for (uint32_t v = 0; v < 32u; ++v) {
            is_v_pinned[v] = (v < kNumPinnedV);
            v_map[v] = (v < kNumPinnedV) ? ::mariachii::cpu::a64_jit_internal::PinnedV(v) : XMM0;
        }
        for (const auto& b : gpr) {
            is_gpr_pinned[b.orig_guest] = false;
            is_gpr_pinned[b.new_guest] = true;
            gpr_map[b.new_guest] = b.host_reg;
        }
        for (const auto& vb : vreg) {
            is_v_pinned[vb.orig_v] = false;
            is_v_pinned[vb.new_v] = true;
            v_map[vb.new_v] = vb.host_xmm;
        }
    }
};

struct CodegenCtx {
    X64Emitter& e;
    const BorrowScope* active_scope = nullptr;

    struct YmmSlot {
        bool valid = false;
        bool dirty = false;
        uint8_t v_lo = 0;
        uint8_t v_hi = 0;
        uint32_t age = 0;
    };
    YmmSlot ymm[3]{}; // YMM3, YMM4, YMM5 (YMM0..YMM2 scratch; YMM6..YMM15 hold pinned V0..V9!)
    uint32_t ymm_age = 0;
    bool ymm_dirty_upper = false;

    bool IsPinnedVNoFlush(uint32_t vn) const {
        return active_scope ? active_scope->is_v_pinned[vn] : (vn < kNumPinnedV);
    }
    Xmm PinnedVNoFlush(uint32_t vn) const {
        return active_scope ? active_scope->v_map[vn] : ::mariachii::cpu::a64_jit_internal::PinnedV(vn);
    }

    bool HasLiveYmm() const {
        return ymm_dirty_upper || ymm[0].valid || ymm[1].valid || ymm[2].valid;
    }

    void FlushYmmSlot(int s) {
        YmmSlot& sl = ymm[s];
        if (!sl.valid) return;
        const Xmm yreg = static_cast<Xmm>(3 + s);
        if (sl.dirty) {
            if (IsPinnedVNoFlush(sl.v_lo)) {
                e.Vmovdqa(PinnedVNoFlush(sl.v_lo), yreg);
            } else {
                e.VmovdquStore(R14, kOffVMem(sl.v_lo), yreg);
            }
            if (IsPinnedVNoFlush(sl.v_hi)) {
                e.Vextracti128(PinnedVNoFlush(sl.v_hi), yreg, 1);
            } else {
                e.Vextracti128(XMM2, yreg, 1);
                e.VmovdquStore(R14, kOffVMem(sl.v_hi), XMM2);
            }
        }
        sl.valid = false;
        sl.dirty = false;
    }

    void FlushVIfPaired(uint32_t vn) {
        for (int s = 0; s < 3; ++s) {
            if (ymm[s].valid && (ymm[s].v_lo == vn || ymm[s].v_hi == vn)) {
                FlushYmmSlot(s);
            }
        }
    }

    void FlushAllYmmAndZeroUpper() {
        for (int s = 0; s < 3; ++s) {
            if (ymm[s].valid) FlushYmmSlot(s);
        }
        if (ymm_dirty_upper) {
            e.Vzeroupper();
            ymm_dirty_upper = false;
        }
    }

    int AllocYmmSlot(int avoid_a = -1, int avoid_b = -1) {
        for (int s = 0; s < 3; ++s) {
            if (!ymm[s].valid && (3 + s) != avoid_a && (3 + s) != avoid_b) return s;
        }
        int best = -1;
        uint32_t best_age = UINT32_MAX;
        for (int s = 0; s < 3; ++s) {
            if ((3 + s) == avoid_a || (3 + s) == avoid_b) continue;
            if (!ymm[s].dirty && ymm[s].age < best_age) {
                best = s;
                best_age = ymm[s].age;
            }
        }
        if (best < 0) {
            for (int s = 0; s < 3; ++s) {
                if ((3 + s) == avoid_a || (3 + s) == avoid_b) continue;
                if (ymm[s].age < best_age) {
                    best = s;
                    best_age = ymm[s].age;
                }
            }
        }
        FlushYmmSlot(best);
        return best;
    }

    Xmm AcquireYmmReadPair(uint32_t v0, uint32_t v1, Xmm scratch_ymm, int avoid_a = -1, int avoid_b = -1) {
        if (v0 != v1) {
            for (int s = 0; s < 3; ++s) {
                if (ymm[s].valid && ymm[s].v_lo == v0 && ymm[s].v_hi == v1) {
                    ymm[s].age = ++ymm_age;
                    return static_cast<Xmm>(3 + s);
                }
            }
        }
        FlushVIfPaired(v0);
        if (v1 != v0) FlushVIfPaired(v1);
        ymm_dirty_upper = true;
        if (v0 == v1) {
            Xmm x0 = IsPinnedVNoFlush(v0) ? PinnedVNoFlush(v0)
                                          : (e.VmovdquLoad(scratch_ymm, R14, kOffVMem(v0)), scratch_ymm);
            e.Vinserti128(scratch_ymm, x0, x0, 1);
            return scratch_ymm;
        }
        const int s = AllocYmmSlot(avoid_a, avoid_b);
        const Xmm yreg = static_cast<Xmm>(3 + s);
        if (IsPinnedVNoFlush(v0)) e.Vmovdqa(yreg, PinnedVNoFlush(v0));
        else e.VmovdquLoad(yreg, R14, kOffVMem(v0));
        const Xmm x1 = IsPinnedVNoFlush(v1) ? PinnedVNoFlush(v1)
                                            : (e.VmovdquLoad(XMM2, R14, kOffVMem(v1)), XMM2);
        e.Vinserti128(yreg, yreg, x1, 1);
        ymm[s] = {true, false, static_cast<uint8_t>(v0), static_cast<uint8_t>(v1), ++ymm_age};
        return yreg;
    }

    Xmm AcquireYmmWritePair(uint32_t rd0, uint32_t rd1, bool is_rmw, int avoid_a = -1, int avoid_b = -1) {
        if (is_rmw) {
            const Xmm yd = AcquireYmmReadPair(rd0, rd1, XMM0, avoid_a, avoid_b);
            const int s = static_cast<int>(yd) - 3;
            ymm[s].dirty = true;
            ymm[s].age = ++ymm_age;
            return yd;
        }
        int match = -1;
        for (int s = 0; s < 3; ++s) {
            if (ymm[s].valid && ymm[s].v_lo == rd0 && ymm[s].v_hi == rd1) {
                match = s;
            } else if (ymm[s].valid && (ymm[s].v_lo == rd0 || ymm[s].v_hi == rd0 ||
                                        ymm[s].v_lo == rd1 || ymm[s].v_hi == rd1)) {
                FlushYmmSlot(s);
            }
        }
        const int s = (match >= 0) ? match : AllocYmmSlot(avoid_a, avoid_b);
        ymm_dirty_upper = true;
        ymm[s] = {true, true, static_cast<uint8_t>(rd0), static_cast<uint8_t>(rd1), ++ymm_age};
        return static_cast<Xmm>(3 + s);
    }

    int FindYmmPair(uint32_t v0, uint32_t v1) const {
        for (int s = 0; s < 3; ++s) {
            if (ymm[s].valid && ymm[s].v_lo == v0 && ymm[s].v_hi == v1) return s;
        }
        return -1;
    }

    bool IsPinnedV(uint32_t vn) {
        FlushVIfPaired(vn);
        return IsPinnedVNoFlush(vn);
    }
    Xmm PinnedV(uint32_t vn) {
        FlushVIfPaired(vn);
        return PinnedVNoFlush(vn);
    }

    bool GetPinnedReg(uint32_t rn, bool sp_mode, Reg* out) const {
        if (rn == 31u) {
            if (sp_mode) { *out = RSI; return true; }
            return false;
        }
        if (active_scope != nullptr) {
            if (active_scope->is_gpr_pinned[rn]) {
                *out = active_scope->gpr_map[rn];
                return true;
            }
            return false;
        }
        return ::mariachii::cpu::a64_jit_internal::GetPinnedReg(rn, sp_mode, out);
    }

    void LoadGuestReg(Reg dst, uint32_t rn, bool is64, bool sp_mode = false) {
        Reg pinned{};
        if (GetPinnedReg(rn, sp_mode, &pinned)) {
            e.Mov(dst, pinned, is64);
            return;
        }
        if (rn == 31u) {
            e.Xor(dst, dst, false);
            return;
        }
        if (e.ForwardGpr(rn, dst, is64)) return;
        if (is64) {
            e.Load64(dst, R14, kOffX(rn));
            e.RememberGpr(rn, dst);
        } else {
            e.Load32(dst, R14, kOffX(rn));
        }
    }

    Reg ReadGuestRegRef(uint32_t rn, Reg scratch, bool is64, bool sp_mode = false) {
        Reg pinned{};
        if (GetPinnedReg(rn, sp_mode, &pinned)) return pinned;
        LoadGuestReg(scratch, rn, is64, sp_mode);
        return scratch;
    }

    void StoreGuestReg(uint32_t rd, Reg src, bool is64, bool sp_mode = false) {
        Reg pinned{};
        if (GetPinnedReg(rd, sp_mode, &pinned)) {
            if (is64) {
                if (pinned != src) e.Mov(pinned, src, true);
            } else {
                e.Mov(pinned, src, false);
            }
            return;
        }
        if (rd == 31u) return;
        if (!is64) {
            const bool is_scratch = (src == RAX || src == RCX || src == RDX || src == R8 || src == R10);
            const Reg tmp = is_scratch ? src : RAX;
            e.Mov(tmp, src, false);
            src = tmp;
        }
        e.StoreGpr(rd, src, kOffX(rd));
    }

    void EmitLoadV128(Xmm dst, uint32_t vn) {
        if (IsPinnedV(vn)) e.Movdqa(dst, PinnedV(vn));
        else e.MovdquLoad(dst, R14, kOffVMem(vn));
    }
    void EmitStoreV128(uint32_t vd, Xmm src) {
        if (IsPinnedV(vd)) e.Movdqa(PinnedV(vd), src);
        else e.MovdquStore(R14, kOffVMem(vd), src);
    }
    void EmitFastLoadV128(uint32_t rt, Reg base, Reg idx, int32_t disp) {
        if (IsPinnedV(rt)) {
            e.MovdquLoadIndexed(PinnedV(rt), base, idx, disp);
        } else {
            e.MovdquLoadIndexed(XMM0, base, idx, disp);
            e.MovdquStore(R14, kOffVMem(rt), XMM0);
        }
    }
    void EmitFastStoreV128(Reg base, Reg idx, int32_t disp, uint32_t rt, uint8_t track_dirty = 0u) {
        if (IsPinnedV(rt)) {
            e.MovdquStoreIndexed(base, idx, disp, PinnedV(rt));
        } else {
            e.MovdquLoad(XMM0, R14, kOffVMem(rt));
            e.MovdquStoreIndexed(base, idx, disp, XMM0);
        }
        if (track_dirty != 0u && base == R15) EmitMarkDirtyPage(e, track_dirty, idx, disp, 16u);
    }
    void EmitFastLoadVs(uint32_t rt, Reg base, Reg idx, int32_t disp) {
        if (IsPinnedV(rt)) {
            e.MovssLoadIndexed(PinnedV(rt), base, idx, disp);
        } else {
            e.MovssLoadIndexed(XMM0, base, idx, disp);
            e.MovdquStore(R14, kOffVMem(rt), XMM0);
        }
    }
    void EmitFastLoadVd(uint32_t rt, Reg base, Reg idx, int32_t disp) {
        if (IsPinnedV(rt)) {
            e.MovsdLoadIndexed(PinnedV(rt), base, idx, disp);
        } else {
            e.MovsdLoadIndexed(XMM0, base, idx, disp);
            e.MovdquStore(R14, kOffVMem(rt), XMM0);
        }
    }
    void EmitFastStoreVs(Reg base, Reg idx, int32_t disp, uint32_t rt, uint8_t track_dirty = 0u) {
        if (IsPinnedV(rt)) {
            e.MovssStoreIndexed(base, idx, disp, PinnedV(rt));
        } else {
            e.MovssLoad(XMM0, R14, kOffVMem(rt));
            e.MovssStoreIndexed(base, idx, disp, XMM0);
        }
        if (track_dirty != 0u && base == R15) EmitMarkDirtyPage(e, track_dirty, idx, disp, 4u);
    }
    void EmitFastStoreVd(Reg base, Reg idx, int32_t disp, uint32_t rt, uint8_t track_dirty = 0u) {
        if (IsPinnedV(rt)) {
            e.MovsdStoreIndexed(base, idx, disp, PinnedV(rt));
        } else {
            e.MovsdLoad(XMM0, R14, kOffVMem(rt));
            e.MovsdStoreIndexed(base, idx, disp, XMM0);
        }
        if (track_dirty != 0u && base == R15) EmitMarkDirtyPage(e, track_dirty, idx, disp, 8u);
    }
    Xmm ReadVRef128(uint32_t vn, Xmm scratch) {
        if (IsPinnedV(vn)) return PinnedV(vn);
        e.MovdquLoad(scratch, R14, kOffVMem(vn));
        return scratch;
    }
    Xmm ReadVsRef(uint32_t vn, Xmm scratch) {
        if (IsPinnedV(vn)) return PinnedV(vn);
        e.MovssLoad(scratch, R14, kOffVMem(vn));
        return scratch;
    }
    Xmm ReadVdRef(uint32_t vn, Xmm scratch) {
        if (IsPinnedV(vn)) return PinnedV(vn);
        e.MovsdLoad(scratch, R14, kOffVMem(vn));
        return scratch;
    }
    void EmitLoadVs(Xmm dst, uint32_t vn) {
        if (IsPinnedV(vn)) e.Vinsertps(dst, PinnedV(vn), PinnedV(vn), 0x0E);
        else e.MovssLoad(dst, R14, kOffVMem(vn));
    }
    void EmitLoadVd(Xmm dst, uint32_t vn) {
        if (IsPinnedV(vn)) e.MovqXmm(dst, PinnedV(vn));
        else e.MovsdLoad(dst, R14, kOffVMem(vn));
    }
    void EmitLoadV64ToGpr(Reg dst, uint32_t vn) {
        if (IsPinnedV(vn)) e.MovXmmToGpr(dst, PinnedV(vn), true);
        else e.Load64(dst, R14, kOffVMem(vn));
    }
    void EmitLoadV32ToGpr(Reg dst, uint32_t vn) {
        if (IsPinnedV(vn)) e.MovXmmToGpr(dst, PinnedV(vn), false);
        else e.Load32(dst, R14, kOffVMem(vn));
    }
    void EmitStoreGprToV64ZeroHi(uint32_t vd, Reg src) {
        if (IsPinnedV(vd)) {
            e.MovGprToXmm(PinnedV(vd), src, true);
        } else {
            e.Store64(R14, kOffVMem(vd), src);
            e.StoreImm32(R14, kOffVMem(vd) + 8, 0);
            e.StoreImm32(R14, kOffVMem(vd) + 12, 0);
        }
    }
    void EmitZeroVHi64(uint32_t vd) {
        if (IsPinnedV(vd)) {
            const Xmm pv = PinnedV(vd);
            e.MovqXmm(pv, pv);
        } else {
            e.StoreImm32(R14, kOffVMem(vd) + 8, 0);
            e.StoreImm32(R14, kOffVMem(vd) + 12, 0);
        }
    }
    void EmitFlushOneV(uint32_t vn) {
        if (IsPinnedV(vn)) e.MovdquStore(R14, kOffVMem(vn), PinnedV(vn));
    }
    void EmitReloadOneV(uint32_t vn) {
        if (IsPinnedV(vn)) e.MovdquLoad(PinnedV(vn), R14, kOffVMem(vn));
    }
    void EmitFlushPinnedV() {
        if (active_scope != nullptr) {
            EmitUnborrow(*active_scope);
        } else {
            FlushAllYmmAndZeroUpper();
        }
        for (uint32_t v = 0; v < kNumPinnedV; ++v) e.MovdquStore(R14, kOffVMem(v), ::mariachii::cpu::a64_jit_internal::PinnedV(v));
        e.Store64(R14, kOffX(19), R9);
    }
    void EmitReloadPinnedV() {
        for (uint32_t v = 0; v < kNumPinnedV; ++v) e.MovdquLoad(::mariachii::cpu::a64_jit_internal::PinnedV(v), R14, kOffVMem(v));
        e.Load64(R9, R14, kOffX(19));
        if (active_scope != nullptr) {
            EmitBorrow(*active_scope);
        }
    }

    void EmitBorrow(const BorrowScope& sc) {
        FlushAllYmmAndZeroUpper();
        for (const auto& b : sc.gpr) {
            e.Store64(R14, kOffX(b.orig_guest), b.host_reg);
            e.Load64(b.host_reg, R14, kOffX(b.new_guest));
        }
        for (const auto& vb : sc.vreg) {
            e.MovdquStore(R14, kOffVMem(vb.orig_v), vb.host_xmm);
            e.MovdquLoad(vb.host_xmm, R14, kOffVMem(vb.new_v));
        }
        e.ForgetGpr();
    }

    void EmitUnborrow(const BorrowScope& sc) {
        FlushAllYmmAndZeroUpper();
        for (const auto& vb : sc.vreg) {
            e.MovdquStore(R14, kOffVMem(vb.new_v), vb.host_xmm);
            e.MovdquLoad(vb.host_xmm, R14, kOffVMem(vb.orig_v));
        }
        for (const auto& b : sc.gpr) {
            e.Store64(R14, kOffX(b.new_guest), b.host_reg);
            e.Load64(b.host_reg, R14, kOffX(b.orig_guest));
        }
        e.ForgetGpr();
    }

    enum class HelperReturnPolicy : uint8_t {
        Void = 0,
        Gpr64ToGuestReg = 1,
        Gpr32ToGuestReg = 2,
        KeepRax = 3,
    };
    enum class HelperNzcvPolicy : uint8_t {
        Preserve = 0,
        Clobber = 1,
    };
    enum class HelperVectorPolicy : uint8_t {
        FlushAndReloadAll = 0,
        KeepUnflushed = 1,
    };

    // Canonical BorrowScope-safe runtime helper call emitter.
    // Guarantees exact spill -> 16B-aligned caller-save -> arg setup -> call ->
    // restore -> reload -> return-value ordering across active BorrowScopes.
    template <class SetupArgs>
    void EmitHelperCall(uint64_t fn_addr, SetupArgs&& setup_args,
                        HelperReturnPolicy ret_policy = HelperReturnPolicy::Void,
                        uint32_t ret_reg = 31u,
                        HelperNzcvPolicy nzcv_policy = HelperNzcvPolicy::Preserve,
                        HelperVectorPolicy vec_policy = HelperVectorPolicy::FlushAndReloadAll) {
        if (vec_policy == HelperVectorPolicy::FlushAndReloadAll) {
            EmitFlushPinnedV();
        }
        e.Push(RDI);
        e.Push(RSI);
        if (nzcv_policy == HelperNzcvPolicy::Preserve) {
            e.Push(R11);
        } else {
            e.SubImm32(RSP, 8, true); // preserve 16B stack alignment before CallReg
        }
        setup_args();
        e.MovImm64(RAX, fn_addr);
        e.CallReg(RAX);
        if (nzcv_policy == HelperNzcvPolicy::Preserve) {
            e.Pop(R11);
        } else {
            e.AddImm32(RSP, 8, true);
        }
        e.Pop(RSI);
        e.Pop(RDI);
        if (vec_policy == HelperVectorPolicy::FlushAndReloadAll) {
            EmitReloadPinnedV();
        }
        if (ret_policy == HelperReturnPolicy::Gpr64ToGuestReg) {
            StoreGuestReg(ret_reg, RAX, true);
        } else if (ret_policy == HelperReturnPolicy::Gpr32ToGuestReg) {
            StoreGuestReg(ret_reg, RAX, false);
        }
    }
};



inline bool IsUnconditionalControlFlow(uint32_t insn) {
    if ((insn & 0xFC000000u) == 0x14000000u) return true; // B
    if ((insn & 0xFFFFFC1Fu) == 0xD65F0000u || (insn & 0xFFFFFBFFu) == 0xD65F0BFFu) return true; // RET*
    if ((insn & 0xFFFFFC1Fu) == 0xD61F0000u || (insn & 0xFFFFFB1Fu) == 0xD61F081Fu ||
        (insn & 0xFFFFFB00u) == 0xD71F0800u) return true; // BR*
    return false;
}

inline void NoteGpr(uint32_t r, uint32_t* mask, uint16_t* freq) {
    if (r < 31u) {
        *mask |= (1u << r);
        if (freq && freq[r] < 65000u) ++freq[r];
    }
}
inline void NoteVreg(uint32_t v, uint32_t* mask, uint16_t* freq) {
    if (v < 32u) {
        *mask |= (1u << v);
        if (freq && freq[v] < 65000u) ++freq[v];
    }
}


struct PredEdge {
    size_t from_idx = 0;
    bool is_branch = false;
};

struct Tier2RegionPlan {
    std::vector<BorrowScope> scopes;
    std::vector<int32_t> scope_start_at;
    std::vector<int32_t> scope_of;
    std::vector<std::vector<PredEdge>> in_preds;
    std::vector<uint8_t> has_call_entry;
};

inline bool GetDirectBranchTarget(const uint32_t* code, size_t count, size_t i,
                                  int64_t* out_tidx, bool* out_falls_through) {
    const uint32_t w = code[i];
    *out_tidx = -1;
    *out_falls_through = true;
    (void)count;
    if ((w & 0xFC000000u) == 0x14000000u) {
        *out_tidx = static_cast<int64_t>(i) + SignExtend(w & 0x03FFFFFFu, 26);
        *out_falls_through = false;
        return true;
    }
    if ((w & 0xFF000010u) == 0x54000000u || (w & 0x7E000000u) == 0x34000000u) {
        *out_tidx = static_cast<int64_t>(i) + SignExtend((w >> 5) & 0x7FFFFu, 19);
        return true;
    }
    if ((w & 0x7E000000u) == 0x36000000u) {
        *out_tidx = static_cast<int64_t>(i) + SignExtend((w >> 5) & 0x3FFFu, 14);
        return true;
    }
    if (IsUnconditionalControlFlow(w) || (w & 0xFFE0001Fu) == 0xD4200000u) {
        *out_falls_through = false;
    }
    return false;
}



// Tier-2 planner & vector-pair helpers (defined in a64_jit_tier2.cpp).
bool IsCleanBorrowInsn(uint32_t insn, bool exact_fp, bool vector_fast,
                       uint32_t* gpr_mask, uint32_t* v_mask,
                       uint16_t* gpr_freq, uint16_t* v_freq);
Tier2RegionPlan AnalyzeTier2Region(const uint32_t* code, size_t count, bool exact_fp, bool vector_fast);
bool TryEmitPairedVectorOp(CodegenCtx& cx, const uint32_t* code, size_t idx, size_t count,
                           const uint8_t* is_branch_target, bool exact_fp);
bool LookaheadUsesVectorPair(const uint32_t* code, size_t start_idx, size_t count,
                             const uint8_t* is_branch_target, uint32_t v0, uint32_t v1);

enum class InsnEmitStatus : uint8_t {
    NotHandled = 0,
    Continue = 1,
};

struct Fixup {
    size_t patch_off = 0;
    size_t target_idx = 0;
    size_t src_idx = 0;
    int32_t src_scope = -1;
};

struct InsnEmitCtx {
    A64Jit* jit;
    CodegenCtx& cx;
    X64Emitter& e;
    JitSlice& slice;
    const uint32_t* guest_code;
    size_t count;
    size_t& idx;
    uint64_t entry_pc;
    uint64_t pc;
    uint32_t insn;
    bool is_tier2;
    bool exact_fp;
    bool region_reads_fpsr_after_fpcr;
    int32_t& active_scope_idx;
    bool& terminal;
    uint8_t track_dirty;
    bool track_read_watch;
    bool compact_marks;
    const uint8_t* is_branch_target;
    const uint8_t* dirty_skip;
    const int32_t* dirty_coal_disp;
    const uint32_t* dirty_coal_span;
    std::vector<ColdStub>& cold_stubs;
    std::vector<Fixup>& fixups;
    std::vector<LocalBranchPatch>& local_patches;
    std::vector<LocalBranchPatch>* tier1_sites_ptr;
    size_t& cur_branch_src_idx;
    std::vector<size_t>& insn_x64_off;
    A64Jit::SharedExits& exits;
    std::vector<X64Emitter::GprCopySnapshot>& fallthrough_gpr;
    std::vector<X64Emitter::GprCopySnapshot>& branch_gpr;
    std::vector<uint8_t>& has_fallthrough_gpr;
    std::vector<uint8_t>& has_branch_gpr;
    bool use_leaves;
    size_t& leaf_length;
    unsigned& spliced;
    uint8_t* fastmem_base;
    const uint32_t* flat_table;
    size_t flat_table_entries;
    const uint8_t* jit_rx_base;
    const void* const* dirty_stubs_row;
    void (*emit_dirty_fn)(void*, size_t, Reg, int32_t, uint32_t, uint32_t);
    void (*emit_rw_fn)(void*, Reg, int32_t, uint32_t);
    bool (*flags_dead_fn)(void*, int64_t, uint64_t);
    void (*cond_br_fn)(void*, Cc, int64_t, int64_t, uint64_t);
    void (*safepoint_reg_fn)(void*);
    void (*branch_tgt_fn)(void*, size_t, int64_t, uint64_t, bool);
    void* lambda_env;
};

} // namespace a64_jit_internal
} // namespace mariachii::cpu

#define MARIACHII_UNPACK_INSN_EMIT_CTX(ictx) \
    auto& cx = ictx.cx; \
    auto& e = ictx.e; \
    auto& slice = ictx.slice; \
    const auto* guest_code = ictx.guest_code; \
    const size_t count = ictx.count; \
    size_t& idx = ictx.idx; \
    const uint64_t entry_pc = ictx.entry_pc; \
    const uint64_t pc = ictx.pc; \
    const uint32_t insn = ictx.insn; \
    const bool is_tier2 = ictx.is_tier2; \
    const bool exact_fp = ictx.exact_fp; \
    const bool region_reads_fpsr_after_fpcr = ictx.region_reads_fpsr_after_fpcr; \
    int32_t& active_scope_idx = ictx.active_scope_idx; \
    bool& terminal = ictx.terminal; \
    const uint8_t track_dirty = ictx.track_dirty; \
    const uint8_t* is_branch_target = ictx.is_branch_target; \
    auto& cold_stubs = ictx.cold_stubs; \
    auto& fixups = ictx.fixups; \
    auto& local_patches = ictx.local_patches; \
    auto* tier1_sites_ptr = ictx.tier1_sites_ptr; \
    auto& branch_gpr = ictx.branch_gpr; \
    auto& has_branch_gpr = ictx.has_branch_gpr; \
    const bool use_leaves = ictx.use_leaves; \
    size_t& leaf_length = ictx.leaf_length; \
    unsigned& spliced = ictx.spliced; \
    auto emit_dirty_for_insn = [&](size_t ii, Reg addr_r, int32_t disp, uint32_t span, uint32_t rn_reg) { \
        ictx.emit_dirty_fn(ictx.lambda_env, ii, addr_r, disp, span, rn_reg); \
    }; \
    auto emit_read_watch = [&](Reg addr_r, int32_t disp, uint32_t rn_reg) { \
        ictx.emit_rw_fn(ictx.lambda_env, addr_r, disp, rn_reg); \
    }; \
    auto are_flags_dead_at_target = [&](int64_t tidx, uint64_t target_pc) -> bool { \
        return ictx.flags_dead_fn(ictx.lambda_env, tidx, target_pc); \
    }; \
    auto emit_cond_branch = [&](Cc cc, int64_t rel_insns, int64_t tidx, uint64_t target_pc) { \
        ictx.cond_br_fn(ictx.lambda_env, cc, rel_insns, tidx, target_pc); \
    }; \
    auto emit_safepoint_reg = [&]() { ictx.safepoint_reg_fn(ictx.lambda_env); }; \
    auto emit_branch_target = [&](size_t cur_idx, int64_t rel_insns, uint64_t target_pc, bool is_call = false) { \
        ictx.branch_tgt_fn(ictx.lambda_env, cur_idx, rel_insns, target_pc, is_call); \
    }; \
    (void)cx; (void)e; (void)slice; (void)guest_code; (void)count; (void)idx; \
    (void)entry_pc; (void)pc; (void)insn; (void)is_tier2; (void)exact_fp; \
    (void)region_reads_fpsr_after_fpcr; (void)active_scope_idx; (void)terminal; \
    (void)track_dirty; (void)is_branch_target; (void)cold_stubs; (void)fixups; \
    (void)local_patches; (void)tier1_sites_ptr; (void)branch_gpr; (void)has_branch_gpr; \
    (void)use_leaves; (void)leaf_length; (void)spliced; (void)emit_dirty_for_insn; \
    (void)emit_read_watch; (void)are_flags_dead_at_target; (void)emit_cond_branch; \
    (void)emit_safepoint_reg; (void)emit_branch_target;
