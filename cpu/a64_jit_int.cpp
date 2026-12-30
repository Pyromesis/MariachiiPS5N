// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "cpu/a64_jit_internal.h"

namespace mariachii::cpu {
using namespace a64_jit_internal;

InsnEmitStatus A64Jit::TryEmitIntInsn(InsnEmitCtx& ictx) {
    auto& cx = ictx.cx;
    auto& e = ictx.e;
    auto& slice = ictx.slice;
    const auto* guest_code = ictx.guest_code;
    const size_t count = ictx.count;
    size_t& idx = ictx.idx;
    const uint64_t entry_pc = ictx.entry_pc;
    const uint64_t pc = ictx.pc;
    const uint32_t insn = ictx.insn;
    const bool is_tier2 = ictx.is_tier2;
    const bool exact_fp = ictx.exact_fp;
    const bool region_reads_fpsr_after_fpcr = ictx.region_reads_fpsr_after_fpcr;
    int32_t& active_scope_idx = ictx.active_scope_idx;
    bool& terminal = ictx.terminal;
    const uint8_t track_dirty = ictx.track_dirty;
    const uint8_t* is_branch_target = ictx.is_branch_target;
    auto& cold_stubs = ictx.cold_stubs;
    auto& fixups = ictx.fixups;
    auto& local_patches = ictx.local_patches;
    auto* tier1_sites_ptr = ictx.tier1_sites_ptr;
    size_t& cur_branch_src_idx = ictx.cur_branch_src_idx;
    auto& insn_x64_off = ictx.insn_x64_off;
    auto& exits = ictx.exits;
    auto& branch_gpr = ictx.branch_gpr;
    auto& has_branch_gpr = ictx.has_branch_gpr;
    const bool use_leaves = ictx.use_leaves;
    size_t& leaf_length = ictx.leaf_length;
    unsigned& spliced = ictx.spliced;
    auto leaf_index = [](uint64_t p) { return ((p >> 2) ^ (p >> 14)) & (kLeafCount - 1u); };
    auto emit_dirty_for_insn = [&](size_t ii, Reg addr_r, int32_t disp, uint32_t span, uint32_t rn_reg) {
        ictx.emit_dirty_fn(ictx.lambda_env, ii, addr_r, disp, span, rn_reg);
    };
    auto emit_read_watch = [&](Reg addr_r, int32_t disp, uint32_t rn_reg) {
        ictx.emit_rw_fn(ictx.lambda_env, addr_r, disp, rn_reg);
    };
    auto are_flags_dead_at_target = [&](int64_t tidx, uint64_t target_pc) -> bool {
        return ictx.flags_dead_fn(ictx.lambda_env, tidx, target_pc);
    };
    auto emit_cond_branch = [&](Cc cc, int64_t rel_insns, int64_t tidx, uint64_t target_pc) {
        ictx.cond_br_fn(ictx.lambda_env, cc, rel_insns, tidx, target_pc);
    };
    auto emit_safepoint_reg = [&]() { ictx.safepoint_reg_fn(ictx.lambda_env); };
    auto emit_branch_target = [&](size_t cur_idx, int64_t rel_insns, uint64_t target_pc, bool is_call = false) {
        ictx.branch_tgt_fn(ictx.lambda_env, cur_idx, rel_insns, target_pc, is_call);
    };
    (void)cx; (void)e; (void)slice; (void)guest_code; (void)count; (void)idx;
    (void)entry_pc; (void)pc; (void)insn; (void)is_tier2; (void)exact_fp;
    (void)region_reads_fpsr_after_fpcr; (void)active_scope_idx; (void)terminal;
    (void)track_dirty; (void)is_branch_target; (void)cold_stubs; (void)fixups;
    (void)local_patches; (void)tier1_sites_ptr; (void)branch_gpr; (void)has_branch_gpr;
    (void)use_leaves; (void)leaf_length; (void)spliced; (void)emit_dirty_for_insn;
    (void)emit_read_watch; (void)are_flags_dead_at_target; (void)emit_cond_branch;
    (void)emit_safepoint_reg; (void)emit_branch_target;
        // 1. HINT space (NOP / YIELD / WFE / WFI / SEV / SEVL / BTI / PACIASP / AUTIASP / XPACLRI) & Barriers
        if ((insn & 0xFFFFF01Fu) == 0xD503201Fu) {
            if (insn == 0xD503203Fu || insn == 0xD503205Fu || insn == 0xD503207Fu) {
                cx.FlushAllYmmAndZeroUpper();
                e.Pause();
                // Spin-wait hint (YIELD / WFE / WFI): if another thread is waiting on this guest core,
                // exit with SliceDone so CoreSched can hand off the core (prevents same-core spinlock livelock).
                e.Load64(RAX, R14, kOffWaitersPtr);
                e.Test(RAX, RAX, true);
                const size_t j_no_waiters = e.JccRel32Placeholder(CC_E);
                e.Load32(RAX, RAX, 0);
                e.Test(RAX, RAX, false);
                cold_stubs.push_back({ColdStub::PreemptPc, e.JccRel32Placeholder(CC_NE), pc + 4, false, 0});
                e.PatchRel32(j_no_waiters, e.Size());
            }
            return InsnEmitStatus::Continue;
        }
        // DMB / DSB / ISB / CLREX (x86-64 TSO satisfies LD/ST barriers and ISB; only full SY/ISH needs MFENCE)
        if ((insn & 0xFFFFF01Fu) == 0xD503301Fu) {
            const uint32_t opc = (insn >> 5) & 7u;
            const uint32_t crm = (insn >> 8) & 0xFu;
            if (opc == 2u) { // CLREX
                e.StoreImm32(R14, kOffExclValid, 0);
            } else if ((opc == 4u || opc == 5u) && (crm & 3u) == 3u) {
                e.Mfence();
            }
            return InsnEmitStatus::Continue;
        }
        // ARMv8.3 PACIA/PACIB/PACDA/PACDB/AUTIA/AUTIB/AUTDA/AUTDB/PAC*Z*/AUT*Z*/XPACI/XPACD (pass-through)
        if ((insn & 0xFFFF8000u) == 0xDAC10000u) {
            return InsnEmitStatus::Continue;
        }
        // ARMv8.3 PACGA (pass-through: xor operands)
        if ((insn & 0xFFE0FC00u) == 0x9AC03000u) {
            const uint32_t rm = (insn >> 16) & 31u;
            const uint32_t rn = (insn >> 5) & 31u;
            const uint32_t rd = insn & 31u;
            cx.LoadGuestReg(RAX, rn, true);
            cx.LoadGuestReg(RDX, rm, true);
            e.Xor(RAX, RDX, true);
            cx.StoreGuestReg(rd, RAX, true);
            return InsnEmitStatus::Continue;
        }
        // PRFM (prefetch memory - unsigned offset, literal, unscaled, reg-offset) -> NOP
        if ((insn & 0xFFC00000u) == 0xF9800000u || (insn & 0xFF000000u) == 0xD8000000u ||
            (insn & 0xFFE00C00u) == 0xF8800000u || (insn & 0xFFE00C00u) == 0xF8A00800u) {
            return InsnEmitStatus::Continue;
        }

        // 2. SVC #imm16 / BRK #imm16 (inline pure read-only SVCs 0x10 GetCurrentProcessorNumber & 0x1e GetSystemTick)
        if ((insn & 0xFFE0001Fu) == 0xD4000001u) {
            cx.FlushAllYmmAndZeroUpper();
            const uint32_t svc_num = (insn >> 5) & 0xFFFFu;
            if (svc_num == 0x10u) {
                e.Load32(RBX, R14, kOffCoreId); // X0 is pinned to RBX; 32-bit load zero-extends
                return InsnEmitStatus::Continue;
            }
            if (svc_num == 0x1eu) {
                e.Rdtsc();
                e.ShlImm(RDX, 32, true);
                e.Or(RAX, RDX, true);
                e.Load64(RCX, R14, kOffCntBase);
                e.Sub(RAX, RCX, true);
                e.Load64(RCX, R14, kOffCntMul);
                e.MulRax(RCX, true);
                e.ShrImm(RAX, 32, true);
                e.ShlImm(RDX, 32, true);
                e.Or(RAX, RDX, true);
                cx.StoreGuestReg(0u, RAX, true);
                return InsnEmitStatus::Continue;
            }
            if (fast_svc_stub_ != nullptr && fast_svc_fn_.load(std::memory_order_acquire) != nullptr &&
                IsFastStubSvc(svc_num)) {
                const uint64_t next_pc = pc + 4;
                if (next_pc <= 0xFFFFFFFFull) e.MovImm32(RAX, static_cast<uint32_t>(next_pc));
                else e.MovImm64(RAX, next_pc);
                e.Store64(R14, kOffPc, RAX);
                e.MovImm32(RCX, svc_num);
                const intptr_t next_rip =
                    reinterpret_cast<intptr_t>(slice.rx) + static_cast<intptr_t>(e.Size()) + 5;
                const int64_t rel = reinterpret_cast<intptr_t>(fast_svc_stub_) - next_rip;
                if (rel >= INT32_MIN && rel <= INT32_MAX) {
                    e.CallRel32Imm(static_cast<int32_t>(rel));
                    return InsnEmitStatus::Continue;
                }
            }
            EmitExit(e, pc + 4, HaltReason::Svc, svc_num);
            terminal = idx + 1 == count;
            return InsnEmitStatus::Continue;
        }
        if ((insn & 0xFFE0001Fu) == 0xD4200000u) {
            cx.FlushAllYmmAndZeroUpper();
            EmitExit(e, pc, HaltReason::Brk);
            terminal = idx + 1 == count;
            return InsnEmitStatus::Continue;
        }

        // 3. MRS / MSR
        if ((insn & 0xFFF00000u) == 0xD5300000u) {
            const uint32_t rt = insn & 31u;
            const uint32_t sysreg = (insn >> 5) & 0xFFFFu;
            if (sysreg == 0xDF02u || sysreg == 0xDF01u) { // CNTVCT_EL0 / CNTPCT_EL0
                e.Rdtsc();
                e.ShlImm(RDX, 32, true);
                e.Or(RAX, RDX, true);
                e.Load64(RCX, R14, kOffCntBase);
                e.Sub(RAX, RCX, true);
                e.Load64(RCX, R14, kOffCntMul);
                e.MulRax(RCX, true);
                e.ShrImm(RAX, 32, true);
                e.ShlImm(RDX, 32, true);
                e.Or(RAX, RDX, true);
                cx.StoreGuestReg(rt, RAX, true);
                return InsnEmitStatus::Continue;
            }
            if (sysreg == 0xDF00u) { e.MovImm64(RAX, guest_counter_hz_); cx.StoreGuestReg(rt, RAX, true); return InsnEmitStatus::Continue; }
            if (sysreg == 0xDE82u) { e.Load64(RAX, R14, kOffTpidr); cx.StoreGuestReg(rt, RAX, true); return InsnEmitStatus::Continue; }
            if (sysreg == 0xDE83u) { e.Load64(RAX, R14, kOffTpidrro); cx.StoreGuestReg(rt, RAX, true); return InsnEmitStatus::Continue; }
            if (sysreg == 0xDA10u) { // NZCV (bits [31:28], upper bits zero)
                ReadNzcv(e);
                cx.StoreGuestReg(rt, RAX, true);
                return InsnEmitStatus::Continue;
            }
            if (sysreg == 0xDA20u) { // MRS FPCR
                e.Load32(RAX, R14, kOffFpcr);
                cx.StoreGuestReg(rt, RAX, true);
                return InsnEmitStatus::Continue;
            }
            if (sysreg == 0xDA21u) { // MRS FPSR
                cx.EmitHelperCall(reinterpret_cast<uint64_t>(&MariachiiReadFpsr), [&]() {
                    EmitStateArg(e);
                    e.MovImm64(RSI, reinterpret_cast<uint64_t>(ictx.jit));
                }, CodegenCtx::HelperReturnPolicy::KeepRax);
                cx.StoreGuestReg(rt, RAX, true);
                return InsnEmitStatus::Continue;
            }
            if (sysreg == 0xD801u) { e.MovImm64(RAX, 0x9444C004ull); cx.StoreGuestReg(rt, RAX, true); return InsnEmitStatus::Continue; } // CTR_EL0 (Cortex-A78C)
            if (sysreg == 0xD807u) { e.MovImm64(RAX, 4ull); cx.StoreGuestReg(rt, RAX, true); return InsnEmitStatus::Continue; } // DCZID_EL0 (64B)
            if (sysreg == 0xDCE8u) { // PMCCNTR_EL0
                e.Rdtsc();
                e.ShlImm(RDX, 32, true);
                e.Or(RAX, RDX, true);
                cx.StoreGuestReg(rt, RAX, true);
                return InsnEmitStatus::Continue;
            }
            if (sysreg >= 0xDCE0u && sysreg <= 0xDCFFu) { // PMCR/PMCEID0/PMCEID1/PMEVCNTR EL0
                e.Xor(RAX, RAX, false);
                cx.StoreGuestReg(rt, RAX, true);
                return InsnEmitStatus::Continue;
            }
        }
        if ((insn & 0xFFF00000u) == 0xD5100000u) {
            const uint32_t rt = insn & 31u;
            const uint32_t sysreg = (insn >> 5) & 0xFFFFu;
            if (sysreg == 0xDE82u) {
                const Reg src = cx.ReadGuestRegRef(rt, RAX, true);
                e.Store64(R14, kOffTpidr, src);
                return InsnEmitStatus::Continue;
            }
            if (sysreg == 0xDA10u) { // MSR NZCV, Xt
                cx.LoadGuestReg(RAX, rt, false);
                WriteNzcv(e);
                return InsnEmitStatus::Continue;
            }
            if (sysreg == 0xDA20u) { // MSR FPCR, Xt
                cx.LoadGuestReg(RAX, rt, true);
                cx.EmitHelperCall(reinterpret_cast<uint64_t>(&MariachiiWriteFpcr), [&]() {
                    EmitStateArg(e);
                    e.Mov(RSI, RAX, true);
                    const bool arm_exact = region_reads_fpsr_after_fpcr || fpsr_observed_.load(std::memory_order_acquire);
                    e.MovImm64(RDX, arm_exact ? reinterpret_cast<uint64_t>(ictx.jit) : 0ull);
                }, CodegenCtx::HelperReturnPolicy::KeepRax);
                e.Test(RAX, RAX, false);
                const size_t j_no_reclaim = e.JccRel32Placeholder(CC_E);
                EmitExit(e, pc + 4, HaltReason::SliceDone);
                e.PatchRel32(j_no_reclaim, e.Size());
                return InsnEmitStatus::Continue;
            }
            if (sysreg == 0xDA21u) { // MSR FPSR, Xt
                cx.LoadGuestReg(RAX, rt, true);
                cx.EmitHelperCall(reinterpret_cast<uint64_t>(&MariachiiWriteFpsr), [&]() {
                    EmitStateArg(e);
                    e.Mov(RSI, RAX, true);
                }, CodegenCtx::HelperReturnPolicy::KeepRax);
                return InsnEmitStatus::Continue;
            }
            if (sysreg >= 0xDCE0u && sysreg <= 0xDCFFu) { // PMU EL0 control/counter writes -> NOP
                return InsnEmitStatus::Continue;
            }
        }
        // 3b. SYS cache ops: DC ZVA (zero 64 bytes) & DC/IC clean/invalidate -> NOP
        if ((insn & 0xFFFFFFE0u) == 0xD50B7420u) { // DC ZVA, Xt
            const uint32_t rt = insn & 31u;
            cx.LoadGuestReg(RCX, rt, true);
            e.MovImm64(RAX, ~63ull);
            e.And(RCX, RAX, true);
            e.Xor(RAX, RAX, false);
            for (int off = 0; off < 64; off += 8) {
                e.StoreIndexed64(R15, RCX, off, RAX);
            }
            EmitMarkDirtyPage(e, track_dirty, RCX, 0, 64u);
            return InsnEmitStatus::Continue;
        }
        if ((insn & 0xFFF8F000u) == 0xD5087000u) { // DC CVAU/CIVAC/CVAC, IC IVAU -> NOP
            return InsnEmitStatus::Continue;
        }

        // 4. Fused CMP / TST / FCMP + B.cond (direct native Jcc with provable dead-NZCV elision, in & out of region!)
        if (idx + 1 < count && !is_branch_target[idx + 1] &&
            (guest_code[idx + 1] & 0xFF000010u) == 0x54000000u) {
            cur_branch_src_idx = idx + 1u;
            const uint32_t next_insn = guest_code[idx + 1];
            const uint32_t cond = next_insn & 0xFu;
            const int64_t rel = SignExtend((next_insn >> 5) & 0x7FFFFu, 19);
            const int64_t tidx = static_cast<int64_t>(idx + 1) + rel;
            const uint64_t target_pc = pc + 4 + static_cast<uint64_t>(rel * 4);
            const bool flags_dead =
                AreFlagsDeadAt(guest_code, count, idx + 2) &&
                are_flags_dead_at_target(tidx, target_pc);
            Cc xcc{};
            if (A64CondToX64AfterSub(cond, &xcc)) {
                // Keep a loop counter update and its branch on the same set of
                // host flags. MOV, LAHF and SETO preserve the branch condition.
                const bool alu_imm = (insn & 0x3f800000u) == 0x31000000u;
                const bool alu_reg = (insn & 0x3fe0fc00u) == 0x2b000000u;
                const uint32_t rd = insn & 31u;
                if ((alu_imm || alu_reg) && rd != 31u) {
                    const bool is64 = (insn >> 31) != 0;
                    const bool sub = (insn & (1u << 30)) != 0;
                    const uint32_t rn = (insn >> 5) & 31u;
                    Reg dst = RAX;
                    if (rn != rd || !cx.GetPinnedReg(rd, false, &dst))
                        cx.LoadGuestReg(dst, rn, is64, alu_imm);
                    if (alu_imm) {
                        const int32_t imm = static_cast<int32_t>(((insn >> 10) & 4095u)
                                                                << ((insn & (1u << 22)) ? 12 : 0));
                        if (sub) e.SubImm32(dst, imm, is64);
                        else e.AddImm32(dst, imm, is64);
                    } else {
                        const Reg rhs = cx.ReadGuestRegRef((insn >> 16) & 31u, RCX, is64);
                        if (sub) e.Sub(dst, rhs, is64);
                        else e.Add(dst, rhs, is64);
                    }
                    cx.StoreGuestReg(rd, dst, true);
                    if (!sub) e.Cmc();
                    if (!flags_dead) SaveCompareFlags(e);
                    emit_cond_branch(xcc, rel, tidx, target_pc);
                    insn_x64_off[++idx] = e.Size();
                    return InsnEmitStatus::Continue;
                }
                const bool is_cmp_reg = ((insn & 0x7FE0001Fu) == 0x6B00001Fu); // SUBS XZR, Rn, Rm (shift 0)
                const bool is_cmp_imm = ((insn & 0x7F00001Fu) == 0x7100001Fu); // SUBS XZR, Rn, #imm
                if (is_cmp_reg || is_cmp_imm) {
                    const bool is64 = (insn >> 31) != 0;
                    const uint32_t rn = (insn >> 5) & 31u;
                    bool matched = false;
                    if (is_cmp_reg) {
                        const uint32_t rm = (insn >> 16) & 31u;
                        const uint8_t imm6 = static_cast<uint8_t>((insn >> 10) & 63u);
                        if (imm6 == 0) {
                            const Reg lhs = cx.ReadGuestRegRef(rn, RAX, is64);
                            const Reg rhs = cx.ReadGuestRegRef(rm, RCX, is64);
                            e.Cmp(lhs, rhs, is64);
                            matched = true;
                        }
                    } else {
                        const uint32_t sh = (insn >> 22) & 1u;
                        const int32_t imm = static_cast<int32_t>(((insn >> 10) & 0xFFFu) << (sh ? 12 : 0));
                        const Reg lhs = cx.ReadGuestRegRef(rn, RAX, is64, true);
                        e.CmpImm32(lhs, imm, is64);
                        matched = true;
                    }
                    if (matched) {
                        if (!flags_dead) SaveCompareFlags(e);
                        emit_cond_branch(xcc, rel, tidx, target_pc);
                        insn_x64_off[idx + 1] = e.Size();
                        ++idx; // consumed B.cond!
                        return InsnEmitStatus::Continue;
                    }
                }
            }
            // Fused TST (ANDS XZR, Rn, Rm/#imm) + B.EQ/B.NE when flags are dead
            if (flags_dead && (cond == 0x0u || cond == 0x1u)) {
                const bool is_tst_reg = ((insn & 0x7FE0001Fu) == 0x6A00001Fu) && (((insn >> 10) & 63u) == 0u);
                const bool is_tst_imm = ((insn & 0x7F80001Fu) == 0x7200001Fu);
                if (is_tst_reg) {
                    const bool is64 = (insn >> 31) != 0;
                    const Reg lhs = cx.ReadGuestRegRef((insn >> 5) & 31u, RAX, is64);
                    const Reg rhs = cx.ReadGuestRegRef((insn >> 16) & 31u, RCX, is64);
                    e.Test(lhs, rhs, is64);
                    emit_cond_branch(cond == 0x0u ? CC_E : CC_NE, rel, tidx, target_pc);
                    insn_x64_off[idx + 1] = e.Size();
                    ++idx;
                    return InsnEmitStatus::Continue;
                }
                if (is_tst_imm) {
                    const bool is64 = (insn >> 31) != 0;
                    uint64_t mask = 0;
                    if (DecodeBitMask(is64, (insn >> 22) & 1u, (insn >> 10) & 63u, (insn >> 16) & 63u, &mask)) {
                        const Reg lhs = cx.ReadGuestRegRef((insn >> 5) & 31u, RAX, is64);
                        e.MovImm64(RCX, mask);
                        e.Test(lhs, RCX, is64);
                        emit_cond_branch(cond == 0x0u ? CC_E : CC_NE, rel, tidx, target_pc);
                        insn_x64_off[idx + 1] = e.Size();
                        ++idx;
                        return InsnEmitStatus::Continue;
                    }
                }
            }
            // Fused FCMP + B.cond (ordering conditions with exact NaN semantics) when flags are dead
            if (!exact_fp && flags_dead && (insn & 0xFF20FC07u) == 0x1E202000u &&
                (((insn >> 22) & 3u) <= 1u) &&
                (cond == 0x4u || cond == 0x5u || cond == 0x8u || cond == 0x9u ||
                 cond == 0xAu || cond == 0xBu || cond == 0xCu || cond == 0xDu)) {
                const bool is_d = ((insn >> 22) & 1u) != 0;
                const bool is_e = ((insn >> 4) & 1u) != 0;
                const bool cmp_zero = ((insn >> 3) & 1u) != 0;
                const uint32_t rm = (insn >> 16) & 31u;
                const uint32_t rn = (insn >> 5) & 31u;
                const bool swap = (cond == 0x4u || cond == 0x5u || cond == 0x8u || cond == 0x9u);
                if (is_d) {
                    cx.EmitLoadVd(XMM0, rn);
                    if (cmp_zero) e.Xorps(XMM1, XMM1);
                    else cx.EmitLoadVd(XMM1, rm);
                    if (swap) { if (is_e) e.Comisd(XMM1, XMM0); else e.Ucomisd(XMM1, XMM0); }
                    else { if (is_e) e.Comisd(XMM0, XMM1); else e.Ucomisd(XMM0, XMM1); }
                } else {
                    cx.EmitLoadVs(XMM0, rn);
                    if (cmp_zero) e.Xorps(XMM1, XMM1);
                    else cx.EmitLoadVs(XMM1, rm);
                    if (swap) { if (is_e) e.Comiss(XMM1, XMM0); else e.Ucomiss(XMM1, XMM0); }
                    else { if (is_e) e.Comiss(XMM0, XMM1); else e.Ucomiss(XMM0, XMM1); }
                }
                Cc fcc = CC_A;
                switch (cond) {
                case 0xCu: fcc = CC_A;  break; // GT (ordered >)
                case 0xAu: fcc = CC_AE; break; // GE (ordered >=)
                case 0xBu: fcc = CC_B;  break; // LT (< or NaN)
                case 0xDu: fcc = CC_BE; break; // LE (<= or NaN)
                case 0x4u: fcc = CC_A;  break; // MI (swapped: ordered <)
                case 0x9u: fcc = CC_AE; break; // LS (swapped: ordered <=)
                case 0x8u: fcc = CC_B;  break; // HI (swapped: > or NaN)
                case 0x5u: fcc = CC_BE; break; // PL (swapped: >= or NaN)
                default: break;
                }
                emit_cond_branch(fcc, rel, tidx, target_pc);
                insn_x64_off[idx + 1] = e.Size();
                ++idx;
                return InsnEmitStatus::Continue;
            }
        }

        // 4b. Fused CMP (SUBS XZR, Rn, Rm/#imm) + CSEL/CSINC/CSINV/CSNEG
        if (idx + 1 < count && !is_branch_target[idx + 1] &&
            (guest_code[idx + 1] & 0x1FE00800u) == 0x1A800000u) {
            const uint32_t next_insn = guest_code[idx + 1];
            const uint32_t cond = (next_insn >> 12) & 15u;
            Cc xcc{};
            const bool is_cmp_reg = ((insn & 0x7FE0001Fu) == 0x6B00001Fu) && (((insn >> 10) & 63u) == 0u);
            const bool is_cmp_imm = ((insn & 0x7F00001Fu) == 0x7100001Fu);
            if ((is_cmp_reg || is_cmp_imm) && A64CondToX64AfterSub(cond, &xcc)) {
                const bool cmp64 = (insn >> 31) != 0;
                const bool sel64 = (next_insn >> 31) != 0;
                const bool is_inv = ((next_insn >> 30) & 1u) != 0;
                const bool is_inc = ((next_insn >> 10) & 1u) != 0;
                const uint32_t sel_rm = (next_insn >> 16) & 31u;
                const uint32_t sel_rn = (next_insn >> 5) & 31u;
                const uint32_t sel_rd = next_insn & 31u;
                cx.LoadGuestReg(R8, sel_rn, sel64);
                cx.LoadGuestReg(R10, sel_rm, sel64);
                if (is_inv && is_inc) e.Neg(R10, sel64);
                else if (is_inv) e.Not(R10, sel64);
                else if (is_inc) e.AddImm32(R10, 1, sel64);
                if (is_cmp_reg) {
                    const Reg lhs = cx.ReadGuestRegRef((insn >> 5) & 31u, RAX, cmp64);
                    const Reg rhs = cx.ReadGuestRegRef((insn >> 16) & 31u, RCX, cmp64);
                    e.Cmp(lhs, rhs, cmp64);
                } else {
                    const uint32_t sh = (insn >> 22) & 1u;
                    const int32_t imm = static_cast<int32_t>(((insn >> 10) & 0xFFFu) << (sh ? 12 : 0));
                    const Reg lhs = cx.ReadGuestRegRef((insn >> 5) & 31u, RAX, cmp64, true);
                    e.CmpImm32(lhs, imm, cmp64);
                }
                if (!AreFlagsDeadAt(guest_code, count, idx + 2)) SaveCompareFlags(e);
                e.Cmovcc(xcc, R10, R8, sel64);
                cx.StoreGuestReg(sel_rd, R10, sel64);
                insn_x64_off[idx + 1] = e.Size();
                ++idx;
                return InsnEmitStatus::Continue;
            }
        }


        // 5. Unconditional B / BL (Hardware Zen 2 CALL/RET RAS pairing!)
        if ((insn & 0x7C000000u) == 0x14000000u) {
            const bool is_bl = (insn >> 31) != 0;
            const int64_t rel = SignExtend(insn & 0x03FFFFFFu, 26);
            const uint64_t target_pc = pc + static_cast<uint64_t>(rel * 4);
            if (is_bl) {
                cx.FlushAllYmmAndZeroUpper();
                e.MovImm64(RAX, pc + 4);
                e.Store64(R14, kOffX(30), RAX);
                // A cold or evicted callee still takes the regular direct
                // call. Never probe an unexecuted target's guest mapping.
                if (use_leaves && spliced < 8u) {
                    const Leaf& leaf = leaves_[leaf_index(target_pc)];
                    if (leaf.source && leaf.pc == target_pc) {
                        e.ForgetGpr();
                        for (uint32_t n = 0; n < leaf.bytes; ++n) e.Emit8(leaf.source[n]);
                        ++spliced;
                        return InsnEmitStatus::Continue;
                    }
                }
                if (idx + 1 == count || guest_code[idx + 1] != 0x00000000u) {
                    // Push expected guest return PC + native CALL (16B aligned, paired with RET 8!)
                    // Falls straight through into idx+1 (or chains to pc+4 at region tail) with 0-cycle HW RAS!
                    e.CmpMem64(RSP, R14, kOffRspLimit);
                    cold_stubs.push_back({ColdStub::ChainPc, e.JccRel32Placeholder(CC_BE), target_pc, false, 0});
                    e.Push(RAX);
                    const int64_t tidx = static_cast<int64_t>(idx) + rel;
                    if (tidx >= 0 && tidx < static_cast<int64_t>(count)) {
                        fixups.push_back({e.CallRel32Placeholder(), static_cast<size_t>(tidx), cur_branch_src_idx, active_scope_idx});
                    } else {
                        EmitFastChainCall(e, slice.rw, slice.rx, flat_table_,
                                          reinterpret_cast<uint64_t>(jit_mem_.RxBase()), kFlatTableBase, flat_table_entries_,
                                          target_pc, &local_patches, &cold_stubs, tier1_sites_ptr);
                    }
                    if (idx + 1 == count) {
                        EmitFastChainExit(e, slice.rw, slice.rx, exits.flat_lookup, flat_table_,
                                          reinterpret_cast<uint64_t>(jit_mem_.RxBase()), kFlatTableBase, flat_table_entries_,
                                          pc + 4, &local_patches, &cold_stubs, tier1_sites_ptr);
                        terminal = true;
                    }
                    return InsnEmitStatus::Continue;
                }
            }
            emit_branch_target(idx, rel, target_pc, is_bl);
            terminal = idx + 1 == count;
            return InsnEmitStatus::Continue;
        }

        // 6. RET / BR / BLR + ARMv8.3 PAC RETAA/RETAB/BRAA*/BLRAA* (Hardware Zen 2 RAS!)
        if ((insn & 0xFFFFFC1Fu) == 0xD65F0000u || (insn & 0xFFFFFC1Fu) == 0xD61F0000u ||
            (insn & 0xFFFFFC1Fu) == 0xD63F0000u || (insn & 0xFFFFFBFFu) == 0xD65F0BFFu ||
            (insn & 0xFFFFFB1Fu) == 0xD61F081Fu || (insn & 0xFFFFFB00u) == 0xD71F0800u ||
            (insn & 0xFFFFFB1Fu) == 0xD63F081Fu || (insn & 0xFFFFFB00u) == 0xD73F0800u) {
            const bool is_pac_ret = (insn & 0xFFFFFBFFu) == 0xD65F0BFFu;
            const bool is_ret = (insn & 0xFFFFFC1Fu) == 0xD65F0000u || is_pac_ret;
            const uint32_t rn = is_pac_ret ? 30u : ((insn >> 5) & 31u);
            const bool is_blr = (insn & 0xFFFFFC1Fu) == 0xD63F0000u ||
                                (insn & 0xFFFFFB1Fu) == 0xD63F081Fu ||
                                (insn & 0xFFFFFB00u) == 0xD73F0800u;
            if (use_leaves && idx + 1 == count && e.Size() <= 80 && cold_stubs.empty() &&
                fixups.empty() && local_patches.empty() && ReusableLeaf(guest_code, idx))
                leaf_length = e.Size();
            cx.FlushAllYmmAndZeroUpper();
            cx.LoadGuestReg(R10, rn, true);
            if (is_blr) {
                e.MovImm64(RAX, pc + 4);
                e.Store64(R14, kOffX(30), RAX);
                if ((idx + 1 == count || guest_code[idx + 1] != 0x00000000u) && flat_table_ != nullptr) {
                    // 2-way L1D XOR-hashed icache lookup -> hardware CALL RCX so virtual method returns hit Zen 2 HW RAS!
                    e.Mov(RDX, R10, true);
                    e.ShrImm(RDX, 2, true);
                    e.Mov(RCX, RDX, true);
                    e.ShrImm(RCX, 9, true);
                    e.Xor(RDX, RCX, false);
                    e.AndImm32(RDX, static_cast<int32_t>(CpuState::kIcacheEntries - 2u), false);
                    e.ShlImm(RDX, 4, true);
                    e.LoadIndexed64(RCX, R14, RDX, kOffIcacheGuest);
                    e.Cmp(RCX, R10, true);
                    const size_t j_ic_miss = e.JccRel32Placeholder(CC_NE);
                    e.LoadIndexed64(RCX, R14, RDX, kOffIcacheHost);
                    const size_t do_call_off = e.Size();
                    cold_stubs.push_back({ColdStub::DynCall, j_ic_miss, 0, false, do_call_off});
                    e.CmpMem64(RSP, R14, kOffRspLimit);
                    cold_stubs.push_back({ColdStub::JmpRcx, e.JccRel32Placeholder(CC_BE), 0, false, 0});
                    e.Push(RAX);
                    e.CallReg(RCX);
                    if (idx + 1 == count) {
                        EmitFastChainExit(e, slice.rw, slice.rx, exits.flat_lookup, flat_table_,
                                          reinterpret_cast<uint64_t>(jit_mem_.RxBase()), kFlatTableBase, flat_table_entries_,
                                          pc + 4, &local_patches, &cold_stubs, tier1_sites_ptr);
                        terminal = true;
                    }
                } else {
                    EmitFastChainDynamicExit(e, flat_table_, reinterpret_cast<uint64_t>(jit_mem_.RxBase()),
                                             kFlatTableBase, flat_table_entries_, R10, &cold_stubs);
                }
            } else if (is_ret) {
                terminal = idx + 1 == count;
                // 0-cycle Hardware Zen 2 RAS return: validate top frame [RSP+8] == X30, then RET 8!
                e.CmpMem64(RSP, R14, kOffTrampolineRsp);
                cold_stubs.push_back({ColdStub::RetMiss, e.JccRel32Placeholder(CC_AE), 0, false, 0});
                e.CmpMem64(R10, RSP, 8);
                cold_stubs.push_back({ColdStub::RetMismatch, e.JccRel32Placeholder(CC_NE), 0, false, 0});
                e.RetImm16(8);
            } else {
                terminal = idx + 1 == count;
                // 1-uop RIP-relative safepoint at indirect BR (per-core check + exit in cold tail).
                emit_safepoint_reg();
                EmitFastChainDynamicExit(e, flat_table_, reinterpret_cast<uint64_t>(jit_mem_.RxBase()),
                                         kFlatTableBase, flat_table_entries_, R10, &cold_stubs);
            }
            return InsnEmitStatus::Continue;
        }
        // 6b. ARMv8.3 PAC LDRAA / LDRAB (0xF8200400 / 0xF8A00400)
        if ((insn & 0xFF200400u) == 0xF8200400u) {
            const uint32_t s_bit = (insn >> 22) & 1u;
            const uint32_t imm9 = (insn >> 12) & 0x1FFu;
            const bool wback = ((insn >> 11) & 1u) != 0;
            const uint32_t rn = (insn >> 5) & 31u;
            const uint32_t rt = insn & 31u;
            const int32_t off = static_cast<int32_t>(SignExtend((s_bit << 9) | imm9, 10) * 8);
            cx.LoadGuestReg(RCX, rn, true, true);
            if (wback) {
                e.AddImm32(RCX, off, true);
                cx.StoreGuestReg(rn, RCX, true, true);
                e.LoadIndexed64(RAX, R15, RCX, 0);
            } else {
                e.LoadIndexed64(RAX, R15, RCX, off);
            }
            cx.StoreGuestReg(rt, RAX, true);
            return InsnEmitStatus::Continue;
        }

        // 7. B.cond (direct Jcc in-region or single Jcc to cold tail out-of-region)
        if ((insn & 0xFF000010u) == 0x54000000u) {
            const uint32_t cond = insn & 0xFu;
            const int64_t rel = SignExtend((insn >> 5) & 0x7FFFFu, 19);
            const int64_t tidx = static_cast<int64_t>(idx) + rel;
            const uint64_t target_pc = pc + static_cast<uint64_t>(rel * 4);
            emit_cond_branch(EmitCondition(e, cond), rel, tidx, target_pc);
            return InsnEmitStatus::Continue;
        }

        // 8. CBZ / CBNZ (direct TEST on pinned reg + single Jcc!)
        if ((insn & 0x7E000000u) == 0x34000000u) {
            const bool is64 = (insn >> 31) != 0;
            const bool is_nz = ((insn >> 24) & 1u) != 0;
            const uint32_t rt = insn & 31u;
            const int64_t rel = SignExtend((insn >> 5) & 0x7FFFFu, 19);
            const int64_t tidx = static_cast<int64_t>(idx) + rel;
            const uint64_t target_pc = pc + static_cast<uint64_t>(rel * 4);
            const Reg r = cx.ReadGuestRegRef(rt, RAX, is64);
            e.Test(r, r, is64);
            emit_cond_branch(is_nz ? CC_NE : CC_E, rel, tidx, target_pc);
            return InsnEmitStatus::Continue;
        }

        // 9. TBZ / TBNZ (single TEST imm32 for bits 0..31 + single Jcc!)
        if ((insn & 0x7E000000u) == 0x36000000u) {
            const bool is_nz = ((insn >> 24) & 1u) != 0;
            const uint32_t bit = (((insn >> 31) & 1u) << 5) | ((insn >> 19) & 31u);
            const uint32_t rt = insn & 31u;
            const int64_t rel = SignExtend((insn >> 5) & 0x3FFFu, 14);
            const int64_t tidx = static_cast<int64_t>(idx) + rel;
            const uint64_t target_pc = pc + static_cast<uint64_t>(rel * 4);
            if (bit <= 31u) {
                const Reg r = cx.ReadGuestRegRef(rt, RAX, false);
                e.TestImm32(r, static_cast<int32_t>(1u << bit), false);
            } else {
                cx.LoadGuestReg(RAX, rt, true);
                e.ShrImm(RAX, static_cast<uint8_t>(bit), true);
                e.TestImm32(RAX, 1, false);
            }
            emit_cond_branch(is_nz ? CC_NE : CC_E, rel, tidx, target_pc);
            return InsnEmitStatus::Continue;
        }

        // 10. ADR / ADRP (with ADRP+ADD and ADRP+LDR peephole fusion!)
        if ((insn & 0x1F000000u) == 0x10000000u) {
            const bool is_adrp = (insn >> 31) != 0;
            const uint32_t rd = insn & 31u;
            const uint64_t imm21 = (((insn >> 5) & 0x7FFFFu) << 2) | ((insn >> 29) & 3u);
            int64_t off = SignExtend(imm21, 21);
            uint64_t base = pc;
            if (is_adrp) {
                base &= ~0xFFFull;
                off <<= 12;
            }
            const uint64_t addr = base + static_cast<uint64_t>(off);
            if (is_adrp && rd != 31u && idx + 1 < count && !is_branch_target[idx + 1]) {
                const uint32_t next = guest_code[idx + 1];
                // Fuse ADRP Xd, page + ADD Xd, Xd, #imm12
                if ((next & 0xFF800000u) == 0x91000000u &&
                    ((next >> 5) & 31u) == rd && (next & 31u) == rd) {
                    const uint32_t sh = (next >> 22) & 1u;
                    const uint64_t imm = static_cast<uint64_t>((next >> 10) & 0xFFFu) << (sh ? 12 : 0);
                    Reg pinned{};
                    if (cx.GetPinnedReg(rd, false, &pinned)) {
                        e.MovImm64(pinned, addr + imm);
                    } else {
                        e.MovImm64(RAX, addr + imm);
                        cx.StoreGuestReg(rd, RAX, true);
                    }
                    insn_x64_off[idx + 1] = e.Size();
                    ++idx;
                    return InsnEmitStatus::Continue;
                }
                // Fuse ADRP Xd, page + LDR Xd/Wd, [Xd, #uimm12*scale] (global load overwriting Xd)
                if (((next & 0xFFC00000u) == 0xF9400000u || (next & 0xFFC00000u) == 0xB9400000u) &&
                    ((next >> 5) & 31u) == rd && (next & 31u) == rd) {
                    const bool ldr64 = (next & 0x40000000u) != 0;
                    const uint64_t uoff = static_cast<uint64_t>((next >> 10) & 0xFFFu) * (ldr64 ? 8ull : 4ull);
                    e.MovImm64(RCX, addr + uoff);
                    Reg pinned{};
                    if (cx.GetPinnedReg(rd, false, &pinned)) {
                        if (ldr64) e.LoadIndexed64(pinned, R15, RCX, 0);
                        else e.LoadIndexed32(pinned, R15, RCX, 0);
                    } else {
                        if (ldr64) e.LoadIndexed64(RAX, R15, RCX, 0);
                        else e.LoadIndexed32(RAX, R15, RCX, 0);
                        cx.StoreGuestReg(rd, RAX, ldr64);
                    }
                    insn_x64_off[idx + 1] = e.Size();
                    ++idx;
                    return InsnEmitStatus::Continue;
                }
            }
            Reg pinned{};
            if (cx.GetPinnedReg(rd, false, &pinned)) {
                e.MovImm64(pinned, addr);
            } else {
                e.MovImm64(RAX, addr);
                cx.StoreGuestReg(rd, RAX, true);
            }
            return InsnEmitStatus::Continue;
        }

        // 11. MOVZ / MOVN / MOVK
        if ((insn & 0x1F800000u) == 0x12800000u) {
            const bool is64 = (insn >> 31) != 0;
            const uint32_t opc = (insn >> 29) & 3u;
            const uint32_t hw = (insn >> 21) & 3u;
            const uint64_t imm16 = (insn >> 5) & 0xFFFFu;
            const uint32_t rd = insn & 31u;
            const uint64_t shifted = imm16 << (hw * 16);
            Reg dst = RAX;
            Reg pinned{};
            const bool is_pinned = cx.GetPinnedReg(rd, false, &pinned);
            if (is_pinned) dst = pinned;

            if (opc == 2) {
                e.MovImm64(dst, shifted);
            } else if (opc == 0) {
                e.MovImm64(dst, is64 ? ~shifted : static_cast<uint32_t>(~shifted));
            } else if (opc == 3) {
                if (!is_pinned) cx.LoadGuestReg(dst, rd, is64);
                e.MovImm64(RCX, ~(0xFFFFull << (hw * 16)));
                e.And(dst, RCX, is64);
                e.MovImm64(RCX, shifted);
                e.Or(dst, RCX, is64);
            }
            if (!is_pinned) cx.StoreGuestReg(rd, dst, is64);
            return InsnEmitStatus::Continue;
        }

        // 12. Logical immediate: AND/ORR/EOR/ANDS (0x12000000)
        if ((insn & 0x1F800000u) == 0x12000000u) {
            const bool is64 = (insn >> 31) != 0;
            const uint32_t opc = (insn >> 29) & 3u;
            const uint32_t n = (insn >> 22) & 1u;
            const uint32_t immr = (insn >> 16) & 63u;
            const uint32_t imms = (insn >> 10) & 63u;
            const uint32_t rn = (insn >> 5) & 31u;
            const uint32_t rd = insn & 31u;
            uint64_t mask = 0;
            if (DecodeBitMask(is64, n, imms, immr, &mask)) {
                const bool imm32_ok = !is64 ||
                    (static_cast<int64_t>(mask) >= INT32_MIN && static_cast<int64_t>(mask) <= INT32_MAX);
                Reg dst_pin{};
                if (opc != 3 && imm32_ok && cx.GetPinnedReg(rd, true, &dst_pin)) {
                    if (!(rd == rn && rd != 31u)) cx.LoadGuestReg(dst_pin, rn, is64);
                    const int32_t imm32 = static_cast<int32_t>(static_cast<uint32_t>(mask));
                    if (opc == 0) e.AndImm32(dst_pin, imm32, is64);
                    else if (opc == 1) e.OrImm32(dst_pin, imm32, is64);
                    else e.XorImm32(dst_pin, imm32, is64);
                    return InsnEmitStatus::Continue;
                }
                cx.LoadGuestReg(RAX, rn, is64);
                if (imm32_ok) {
                    const int32_t imm32 = static_cast<int32_t>(static_cast<uint32_t>(mask));
                    if (opc == 0 || opc == 3) e.AndImm32(RAX, imm32, is64);
                    else if (opc == 1) e.OrImm32(RAX, imm32, is64);
                    else e.XorImm32(RAX, imm32, is64);
                } else {
                    e.MovImm64(RCX, mask);
                    if (opc == 0 || opc == 3) e.And(RAX, RCX, is64);
                    else if (opc == 1) e.Or(RAX, RCX, is64);
                    else e.Xor(RAX, RCX, is64);
                }
                if (opc == 3) CaptureFlags(e, false);
                // The native 32-bit logical operation already zeroed the upper half.
                cx.StoreGuestReg(rd, RAX, true, opc != 3);
                return InsnEmitStatus::Continue;
            }
        }

        // 13. ADD / ADDS / SUB / SUBS (immediate) — direct in-place on pinned regs!
        if ((insn & 0x1F000000u) == 0x11000000u) {
            const bool is64 = (insn >> 31) != 0;
            const bool is_sub = ((insn >> 30) & 1u) != 0;
            const bool sets_flags = ((insn >> 29) & 1u) != 0;
            const uint32_t sh = (insn >> 22) & 1u;
            const int32_t imm = static_cast<int32_t>(((insn >> 10) & 0xFFFu) << (sh ? 12 : 0));
            const uint32_t rn = (insn >> 5) & 31u;
            const uint32_t rd = insn & 31u;

            Reg dst_pin{};
            if (!sets_flags) {
                if (cx.GetPinnedReg(rd, true, &dst_pin)) {
                    if (rd == rn) {
                        if (imm != 0) {
                            if (is_sub) e.SubImm32(dst_pin, imm, is64);
                            else e.AddImm32(dst_pin, imm, is64);
                        } else if (!is64) {
                            e.Mov(dst_pin, dst_pin, false);
                        }
                    } else {
                        const Reg src = cx.ReadGuestRegRef(rn, dst_pin, is64, true);
                        if (imm != 0) e.Lea(dst_pin, src, is_sub ? -imm : imm, is64);
                        else if (dst_pin != src || !is64) e.Mov(dst_pin, src, is64);
                    }
                    return InsnEmitStatus::Continue;
                }
                // Keep the result available to the next address calculation.
                // Memory RMW followed by a dependent address load serializes both.
                const Reg src = cx.ReadGuestRegRef(rn, RAX, is64, true);
                if (imm) e.Lea(RAX, src, is_sub ? -imm : imm, is64);
                else e.Mov(RAX, src, is64);
                cx.StoreGuestReg(rd, RAX, true, true);
                return InsnEmitStatus::Continue;
            }
            cx.LoadGuestReg(RAX, rn, is64, true);
            if (is_sub) e.SubImm32(RAX, imm, is64);
            else e.AddImm32(RAX, imm, is64);
            CaptureFlags(e, is_sub);
            cx.StoreGuestReg(rd, RAX, true);
            return InsnEmitStatus::Continue;
        }

        // 14. ADD / ADDS / SUB / SUBS (shifted register) — direct in-place on pinned regs!
        if ((insn & 0x1F200000u) == 0x0B000000u) {
            const bool is64 = (insn >> 31) != 0;
            const bool is_sub = ((insn >> 30) & 1u) != 0;
            const bool sets_flags = ((insn >> 29) & 1u) != 0;
            const uint32_t shift_type = (insn >> 22) & 3u;
            const uint32_t rm = (insn >> 16) & 31u;
            const uint8_t imm6 = static_cast<uint8_t>((insn >> 10) & 63u);
            const uint32_t rn = (insn >> 5) & 31u;
            const uint32_t rd = insn & 31u;

            Reg dst_pin{};
            const bool direct = !sets_flags && cx.GetPinnedReg(rd, false, &dst_pin);
            if (!sets_flags && !is_sub && shift_type == 0 && imm6 <= 3u && rn != 31u && rm != 31u) {
                const Reg r1 = cx.ReadGuestRegRef(rn, RAX, is64);
                const Reg r2 = cx.ReadGuestRegRef(rm, RCX, is64);
                e.LeaIndexedScale(direct ? dst_pin : RAX, r1, r2, imm6, 0, is64);
                if (!direct) cx.StoreGuestReg(rd, RAX, true);
                return InsnEmitStatus::Continue;
            }
            if (direct) {
                if (rd == rn && imm6 == 0) {
                    const Reg rhs = cx.ReadGuestRegRef(rm, RCX, is64);
                    if (is_sub) e.Sub(dst_pin, rhs, is64);
                    else e.Add(dst_pin, rhs, is64);
                    return InsnEmitStatus::Continue;
                }
                if (is_sub && imm6 == 0 && rd != rm) {
                    cx.LoadGuestReg(dst_pin, rn, is64);
                    e.Sub(dst_pin, cx.ReadGuestRegRef(rm, RCX, is64), is64);
                    return InsnEmitStatus::Continue;
                }
            }

            cx.LoadGuestReg(RAX, rn, is64);
            cx.LoadGuestReg(RCX, rm, is64);
            if (imm6 != 0) {
                if (shift_type == 0) e.ShlImm(RCX, imm6, is64);
                else if (shift_type == 1) e.ShrImm(RCX, imm6, is64);
                else if (shift_type == 2) e.SarImm(RCX, imm6, is64);
                else e.RorImm(RCX, imm6, is64);
            }
            if (is_sub) e.Sub(RAX, RCX, is64);
            else e.Add(RAX, RCX, is64);
            if (sets_flags) CaptureFlags(e, is_sub);
            cx.StoreGuestReg(rd, RAX, true);
            return InsnEmitStatus::Continue;
        }

        // 15. ADD / ADDS / SUB / SUBS (extended register: 0x0B200000)
        if ((insn & 0x1FE00000u) == 0x0B200000u) {
            const bool is64 = (insn >> 31) != 0;
            const bool is_sub = ((insn >> 30) & 1u) != 0;
            const bool sets_flags = ((insn >> 29) & 1u) != 0;
            const uint32_t rm = (insn >> 16) & 31u;
            const uint32_t option = (insn >> 13) & 7u;
            const uint8_t shift = static_cast<uint8_t>((insn >> 10) & 7u);
            const uint32_t rn = (insn >> 5) & 31u;
            const uint32_t rd = insn & 31u;

            cx.LoadGuestReg(RAX, rn, is64, true);
            cx.LoadGuestReg(RCX, rm, is64);
            ApplyExtend(e, RCX, option, shift, is64);
            if (is_sub) e.Sub(RAX, RCX, is64);
            else e.Add(RAX, RCX, is64);
            if (sets_flags) CaptureFlags(e, is_sub);
            cx.StoreGuestReg(rd, RAX, true, !sets_flags);
            return InsnEmitStatus::Continue;
        }

        // 16. Logical shifted register: AND/BIC/ORR/ORN/EOR/EON/ANDS/BICS
        if ((insn & 0x1F000000u) == 0x0A000000u) {
            const bool is64 = (insn >> 31) != 0;
            const uint32_t opc = (insn >> 29) & 3u;
            const uint32_t shift_type = (insn >> 22) & 3u;
            const bool invert = ((insn >> 21) & 1u) != 0;
            const uint32_t rm = (insn >> 16) & 31u;
            const uint8_t imm6 = static_cast<uint8_t>((insn >> 10) & 63u);
            const uint32_t rn = (insn >> 5) & 31u;
            const uint32_t rd = insn & 31u;

            // Fast path for MOV Rd, Rm (ORR Rd, XZR, Rm)
            if (opc == 1 && !invert && imm6 == 0 && rn == 31) {
                const Reg src = cx.ReadGuestRegRef(rm, RAX, is64);
                cx.StoreGuestReg(rd, src, is64);
                return InsnEmitStatus::Continue;
            }
            Reg dst_pin{};
            if (opc != 3 && !invert && imm6 == 0 && rd == rn && cx.GetPinnedReg(rd, false, &dst_pin)) {
                const Reg rhs = cx.ReadGuestRegRef(rm, RCX, is64);
                if (opc == 0) e.And(dst_pin, rhs, is64);
                else if (opc == 1) e.Or(dst_pin, rhs, is64);
                else e.Xor(dst_pin, rhs, is64);
                return InsnEmitStatus::Continue;
            }

            cx.LoadGuestReg(RAX, rn, is64);
            cx.LoadGuestReg(RCX, rm, is64);
            if (imm6 != 0) {
                if (shift_type == 0) e.ShlImm(RCX, imm6, is64);
                else if (shift_type == 1) e.ShrImm(RCX, imm6, is64);
                else if (shift_type == 2) e.SarImm(RCX, imm6, is64);
                else e.RorImm(RCX, imm6, is64);
            }
            if (invert) e.Not(RCX, is64);
            if (opc == 0 || opc == 3) e.And(RAX, RCX, is64);
            else if (opc == 1) e.Or(RAX, RCX, is64);
            else e.Xor(RAX, RCX, is64);
            if (opc == 3) CaptureFlags(e, false);
            cx.StoreGuestReg(rd, RAX, true);
            return InsnEmitStatus::Continue;
        }

        // 17. MADD / MSUB / MUL
        if ((insn & 0x7FE00000u) == 0x1B000000u) {
            const bool is64 = (insn >> 31) != 0;
            const bool is_sub = ((insn >> 15) & 1u) != 0;
            const uint32_t rm = (insn >> 16) & 31u;
            const uint32_t ra = (insn >> 10) & 31u;
            const uint32_t rn = (insn >> 5) & 31u;
            const uint32_t rd = insn & 31u;

            Reg mul_pin{};
            if (ra == 31 && !is_sub && cx.GetPinnedReg(rd, false, &mul_pin)) {
                if (rd == rn) {
                    e.Imul(mul_pin, cx.ReadGuestRegRef(rm, RCX, is64), is64);
                } else if (rd == rm) {
                    e.Imul(mul_pin, cx.ReadGuestRegRef(rn, RCX, is64), is64);
                } else {
                    cx.LoadGuestReg(mul_pin, rn, is64);
                    e.Imul(mul_pin, cx.ReadGuestRegRef(rm, RCX, is64), is64);
                }
                return InsnEmitStatus::Continue;
            }
            cx.LoadGuestReg(RAX, rn, is64);
            e.Imul(RAX, cx.ReadGuestRegRef(rm, RCX, is64), is64);
            if (ra != 31) {
                cx.LoadGuestReg(RDX, ra, is64);
                if (is_sub) {
                    e.Sub(RDX, RAX, is64);
                    e.Mov(RAX, RDX, is64);
                } else {
                    e.Add(RAX, RDX, is64);
                }
            } else if (is_sub) {
                e.Neg(RAX, is64);
            }
            cx.StoreGuestReg(rd, RAX, is64);
            return InsnEmitStatus::Continue;
        }

        // 17b. UMULH (0x9BC07C00) / UMADDL (0x9BA00000) / SMADDL (0x9B200000)
        if ((insn & 0xFFE0FC00u) == 0x9BC07C00u) { // UMULH Xd, Xn, Xm -> high 64 bits in RDX
            const uint32_t rm = (insn >> 16) & 31u;
            const uint32_t rn = (insn >> 5) & 31u;
            const uint32_t rd = insn & 31u;
            cx.LoadGuestReg(RAX, rn, true);
            cx.LoadGuestReg(RCX, rm, true);
            e.MulRax(RCX, true); // RDX:RAX = RAX * RCX
            cx.StoreGuestReg(rd, RDX, true);
            return InsnEmitStatus::Continue;
        }
        if ((insn & 0xFF600000u) == 0x9B200000u) { // SMADDL/SMSUBL (bit23=0) & UMADDL/UMSUBL (bit23=1)
            const bool is_unsigned = ((insn >> 23) & 1u) != 0;
            const bool is_sub = ((insn >> 15) & 1u) != 0;
            const uint32_t rm = (insn >> 16) & 31u;
            const uint32_t ra = (insn >> 10) & 31u;
            const uint32_t rn = (insn >> 5) & 31u;
            const uint32_t rd = insn & 31u;
            cx.LoadGuestReg(RAX, rn, false);
            cx.LoadGuestReg(RCX, rm, false);
            if (!is_unsigned) {
                e.Movsx32To64(RAX, RAX);
                e.Movsx32To64(RCX, RCX);
            }
            e.Imul(RAX, RCX, true);
            if (ra != 31) {
                cx.LoadGuestReg(RDX, ra, true);
                if (is_sub) { e.Sub(RDX, RAX, true); e.Mov(RAX, RDX, true); }
                else { e.Add(RAX, RDX, true); }
            } else if (is_sub) {
                e.Neg(RAX, true);
            }
            cx.StoreGuestReg(rd, RAX, true);
            return InsnEmitStatus::Continue;
        }
        // 17c. SMULH / UMULH (64x64 -> upper 64 bits)
        if ((insn & 0xFF60FC00u) == 0x9B407C00u) {
            const bool is_unsigned = ((insn >> 23) & 1u) != 0;
            const uint32_t rm = (insn >> 16) & 31u;
            const uint32_t rn = (insn >> 5) & 31u;
            const uint32_t rd = insn & 31u;
            cx.LoadGuestReg(RAX, rn, true);
            cx.LoadGuestReg(RCX, rm, true);
            if (is_unsigned) e.MulRax(RCX, true);
            else e.ImulRax(RCX, true);
            cx.StoreGuestReg(rd, RDX, true);
            return InsnEmitStatus::Continue;
        }

        // 17d. EXTR / ROR (immediate): 0x13800000 / 0x93C00000
        if ((insn & 0x7FA00000u) == 0x13800000u) {
            const bool is64 = (insn >> 31) != 0;
            const uint32_t rm = (insn >> 16) & 31u;
            const uint8_t imms = static_cast<uint8_t>((insn >> 10) & 63u);
            const uint32_t rn = (insn >> 5) & 31u;
            const uint32_t rd = insn & 31u;
            if (imms == 0) {
                cx.LoadGuestReg(RAX, rm, is64);
            } else {
                cx.LoadGuestReg(RAX, rm, is64);
                e.ShrImm(RAX, imms, is64);
                cx.LoadGuestReg(RCX, rn, is64);
                e.ShlImm(RCX, static_cast<uint8_t>((is64 ? 64u : 32u) - imms), is64);
                e.Or(RAX, RCX, is64);
            }
            cx.StoreGuestReg(rd, RAX, is64);
            return InsnEmitStatus::Continue;
        }

        // 18. Data processing 2-source (UDIV/SDIV/LSLV/LSRV/ASRV/RORV)
        if ((insn & 0x5FE00000u) == 0x1AC00000u) {
            const bool is64 = (insn >> 31) != 0;
            const uint32_t rm = (insn >> 16) & 31u;
            const uint32_t op2 = (insn >> 10) & 63u;
            const uint32_t rn = (insn >> 5) & 31u;
            const uint32_t rd = insn & 31u;

            cx.LoadGuestReg(RAX, rn, is64);
            cx.LoadGuestReg(RCX, rm, is64);
            if (op2 == 2 || op2 == 3) {
                e.Test(RCX, RCX, is64);
                const size_t nonzero = e.JccRel32Placeholder(CC_NE);
                e.Xor(RAX, RAX, false);
                const size_t done = e.JmpRel32Placeholder();
                e.PatchRel32(nonzero, e.Size());
                if (op2 == 2) {
                    e.Xor(RDX, RDX, false);
                    e.DivRax(RCX, is64);
                } else {
                    // x / -1 == -x; avoids x86 #DE on INT_MIN / -1 (ARM returns INT_MIN).
                    e.CmpImm32(RCX, -1, is64);
                    const size_t not_m1 = e.JccRel32Placeholder(CC_NE);
                    e.Neg(RAX, is64);
                    const size_t done_neg = e.JmpRel32Placeholder();
                    e.PatchRel32(not_m1, e.Size());
                    if (is64) e.Cqo();
                    else e.Cdq();
                    e.IdivRax(RCX, is64);
                    e.PatchRel32(done_neg, e.Size());
                }
                e.PatchRel32(done, e.Size());
                cx.StoreGuestReg(rd, RAX, is64);
                return InsnEmitStatus::Continue;
            }
            if (op2 == 8) { e.ShlCl(RAX, is64); cx.StoreGuestReg(rd, RAX, is64); return InsnEmitStatus::Continue; }
            if (op2 == 9) { e.ShrCl(RAX, is64); cx.StoreGuestReg(rd, RAX, is64); return InsnEmitStatus::Continue; }
            if (op2 >= 16 && op2 <= 23) { // CRC32B/H/W/X (16..19) & CRC32CB/CH/CW/CX (20..23)
                const uint32_t sz_and_c = op2 - 16u;
                const uint32_t sz = sz_and_c & 3u;
                const bool is_c = (sz_and_c & 4u) != 0u;
                const uint32_t nbytes = 1u << sz;
                cx.LoadGuestReg(RAX, rn, false);
                cx.LoadGuestReg(RCX, rm, sz == 3u);
                if (is_c) {
                    // Hardware SSE4.2 CRC32C (Castagnoli poly 0x82F63B78)
                    e.Crc32(RAX, RCX, nbytes);
                    e.Mov(RAX, RAX, false);
                } else {
                    // Inline Sarwate IEEE 802.3 CRC32 table lookup (zero XMM flush, zero C++ call)
                    e.MovImm64(R8, reinterpret_cast<uint64_t>(GetCrc32IeeeTable()));
                    for (uint32_t b = 0; b < nbytes; ++b) {
                        e.Mov(RDX, RCX, false);
                        e.Xor(RDX, RAX, false);
                        e.AndImm32(RDX, 0xFF, false);
                        e.ShlImm(RDX, 2, false);
                        e.ShrImm(RAX, 8, false);
                        e.LoadIndexed32(RDX, R8, RDX, 0);
                        e.Xor(RAX, RDX, false);
                        if (b + 1u < nbytes) {
                            e.ShrImm(RCX, 8, sz == 3u);
                        }
                    }
                }
                cx.StoreGuestReg(rd, RAX, false);
                return InsnEmitStatus::Continue;
            }
            if (op2 == 10) { e.SarCl(RAX, is64); cx.StoreGuestReg(rd, RAX, is64); return InsnEmitStatus::Continue; }
            if (op2 == 11) { e.RorCl(RAX, is64); cx.StoreGuestReg(rd, RAX, is64); return InsnEmitStatus::Continue; }
        }

        // 19. Data processing 1-source: RBIT / REV16 / REV32 / REV / CLZ / CLS (0x5AC00000)
        if ((insn & 0x5FFF0000u) == 0x5AC00000u) {
            const bool is64 = (insn >> 31) != 0;
            const uint32_t opc = (insn >> 10) & 63u;
            const uint32_t rn = (insn >> 5) & 31u;
            const uint32_t rd = insn & 31u;
            if (opc == 0) { // RBIT
                cx.LoadGuestReg(RAX, rn, is64);
                e.Bswap(RAX, is64);
                // Swap 4-bit nibbles, 2-bit pairs, 1-bit pairs within each byte
                const uint64_t masks[3] = {
                    0x0F0F0F0F0F0F0F0Full, 0x3333333333333333ull, 0x5555555555555555ull};
                const uint8_t shifts[3] = {4, 2, 1};
                for (int s = 0; s < 3; ++s) {
                    e.MovImm64(R8, is64 ? masks[s] : (masks[s] & 0xFFFFFFFFull));
                    e.Mov(RDX, RAX, is64);
                    e.And(RDX, R8, is64);
                    e.ShlImm(RDX, shifts[s], is64);
                    e.ShrImm(RAX, shifts[s], is64);
                    e.And(RAX, R8, is64);
                    e.Or(RAX, RDX, is64);
                }
                cx.StoreGuestReg(rd, RAX, is64);
                return InsnEmitStatus::Continue;
            }
            if (opc == 1) { // REV16
                cx.LoadGuestReg(RAX, rn, is64);
                e.MovImm64(R8, is64 ? 0x00FF00FF00FF00FFull : 0x00FF00FFull);
                e.Mov(RDX, RAX, is64);
                e.And(RDX, R8, is64);
                e.ShlImm(RDX, 8, is64);
                e.ShrImm(RAX, 8, is64);
                e.And(RAX, R8, is64);
                e.Or(RAX, RDX, is64);
                cx.StoreGuestReg(rd, RAX, is64);
                return InsnEmitStatus::Continue;
            }
            if (opc == 2 || opc == 3) { // REV32 / REV
                cx.LoadGuestReg(RAX, rn, is64);
                if (opc == 2 && is64) {
                    e.Bswap(RAX, true);
                    e.Mov(RDX, RAX, true);
                    e.ShrImm(RAX, 32, true);
                    e.ShlImm(RDX, 32, true);
                    e.Or(RAX, RDX, true);
                } else {
                    e.Bswap(RAX, opc == 3 && is64);
                }
                cx.StoreGuestReg(rd, RAX, is64);
                return InsnEmitStatus::Continue;
            }
            if (opc == 4) { // CLZ
                const Reg src = cx.ReadGuestRegRef(rn, RAX, is64);
                e.Lzcnt(RCX, src, is64);
                cx.StoreGuestReg(rd, RCX, is64);
                return InsnEmitStatus::Continue;
            }
            if (opc == 5) { // CLS
                cx.LoadGuestReg(RAX, rn, is64);
                e.Mov(RDX, RAX, is64);
                e.SarImm(RDX, is64 ? 63 : 31, is64);
                e.Xor(RAX, RDX, is64);
                e.Lzcnt(RCX, RAX, is64);
                e.SubImm32(RCX, 1, is64);
                cx.StoreGuestReg(rd, RCX, is64);
                return InsnEmitStatus::Continue;
            }
        }

        // 20. UBFM / SBFM
        if ((insn & 0x1F800000u) == 0x13000000u) {
            const bool is64 = (insn >> 31) != 0;
            const uint32_t opc = (insn >> 29) & 3u;
            const uint32_t immr = (insn >> 16) & 63u;
            const uint32_t imms = (insn >> 10) & 63u;
            const uint32_t rn = (insn >> 5) & 31u;
            const uint32_t rd = insn & 31u;
            const uint32_t width = is64 ? 64u : 32u;

            if (opc == 0 || opc == 2) {
                Reg dst_pin{};
                const bool has_pin = (rd != 31u) && cx.GetPinnedReg(rd, false, &dst_pin);
                if (opc == 2 && immr == 0 && (imms == 7 || imms == 15)) {
                    const Reg src = cx.ReadGuestRegRef(rn, RAX, false);
                    const Reg dst = has_pin ? dst_pin : RAX;
                    if (imms == 7) e.Movzx8To32(dst, src);
                    else e.Movzx16To32(dst, src);
                    if (!has_pin) cx.StoreGuestReg(rd, RAX, false);
                    return InsnEmitStatus::Continue;
                }
                if (opc == 0 && immr == 0 && is64 && (imms == 7 || imms == 15 || imms == 31)) {
                    const Reg src = cx.ReadGuestRegRef(rn, RAX, false);
                    const Reg dst = has_pin ? dst_pin : RAX;
                    if (imms == 7) e.Movsx8To64(dst, src);
                    else if (imms == 15) e.Movsx16To64(dst, src);
                    else e.Movsx32To64(dst, src);
                    if (!has_pin) cx.StoreGuestReg(rd, RAX, true);
                    return InsnEmitStatus::Continue;
                }
                if (has_pin && rd == rn && (imms == width - 1 || imms + 1 == immr)) {
                    if (imms == width - 1) {
                        if (opc == 0) e.SarImm(dst_pin, static_cast<uint8_t>(immr), is64);
                        else e.ShrImm(dst_pin, static_cast<uint8_t>(immr), is64);
                    } else {
                        e.ShlImm(dst_pin, static_cast<uint8_t>(width - immr), is64);
                    }
                    return InsnEmitStatus::Continue;
                }
                cx.LoadGuestReg(RAX, rn, is64);
                if (imms == width - 1) {
                    if (opc == 0) e.SarImm(RAX, static_cast<uint8_t>(immr), is64);
                    else e.ShrImm(RAX, static_cast<uint8_t>(immr), is64);
                } else if (imms + 1 == immr) {
                    e.ShlImm(RAX, static_cast<uint8_t>(width - immr), is64);
                } else if (immr == 0) {
                    const uint8_t shift = static_cast<uint8_t>(width - 1 - imms);
                    e.ShlImm(RAX, shift, is64);
                    if (opc == 0) e.SarImm(RAX, shift, is64);
                    else e.ShrImm(RAX, shift, is64);
                } else if (imms >= immr) {
                    const uint8_t lsh = static_cast<uint8_t>(width - 1 - imms);
                    const uint8_t rsh = static_cast<uint8_t>(lsh + immr);
                    e.ShlImm(RAX, lsh, is64);
                    if (opc == 0) e.SarImm(RAX, rsh, is64);
                    else e.ShrImm(RAX, rsh, is64);
                } else {
                    // General UBFIZ / SBFIZ (imms < immr): low (imms+1) bits shifted left by (width-immr)
                    const uint8_t lsb = static_cast<uint8_t>(width - immr);
                    const uint8_t bits = static_cast<uint8_t>(imms + 1);
                    if (opc == 0) {
                        // SBFIZ: sign-extend low `bits` bits, then shift left by `lsb`
                        const uint8_t lsh = static_cast<uint8_t>(width - bits);
                        e.ShlImm(RAX, lsh, is64);
                        e.SarImm(RAX, static_cast<uint8_t>(lsh - lsb), is64);
                    } else {
                        const uint64_t mask = (bits == 64) ? ~0ull : ((1ull << bits) - 1ull);
                        e.MovImm64(RCX, mask);
                        e.And(RAX, RCX, is64);
                        e.ShlImm(RAX, lsb, is64);
                    }
                }
                cx.StoreGuestReg(rd, RAX, is64);
                return InsnEmitStatus::Continue;
            } else if (opc == 1) { // BFM (BFI / BFXIL)
                cx.LoadGuestReg(RAX, rn, is64);
                cx.LoadGuestReg(RDX, rd, is64);
                if (imms >= immr) { // BFXIL: insert Rn[imms:immr] into Rd[bits-1:0]
                    const uint32_t bits = imms - immr + 1;
                    const uint64_t mask = (bits == 64) ? ~0ull : ((1ull << bits) - 1ull);
                    if (immr > 0) e.ShrImm(RAX, static_cast<uint8_t>(immr), is64);
                    e.MovImm64(RCX, mask);
                    e.And(RAX, RCX, is64);
                    e.MovImm64(RCX, is64 ? ~mask : static_cast<uint32_t>(~mask));
                    e.And(RDX, RCX, is64);
                    e.Or(RDX, RAX, is64);
                } else { // BFI: insert Rn[imms:0] into Rd[lsb+bits-1:lsb]
                    const uint32_t lsb = width - immr;
                    const uint32_t bits = imms + 1;
                    const uint64_t raw_mask = (bits == 64) ? ~0ull : ((1ull << bits) - 1ull);
                    const uint64_t shifted_mask = raw_mask << lsb;
                    e.MovImm64(RCX, raw_mask);
                    e.And(RAX, RCX, is64);
                    e.ShlImm(RAX, static_cast<uint8_t>(lsb), is64);
                    e.MovImm64(RCX, is64 ? ~shifted_mask : static_cast<uint32_t>(~shifted_mask));
                    e.And(RDX, RCX, is64);
                    e.Or(RDX, RAX, is64);
                }
                cx.StoreGuestReg(rd, RDX, is64);
                return InsnEmitStatus::Continue;
            }
        }

        // 21. CSEL / CSINC / CSINV / CSNEG
        if ((insn & 0x1FE00800u) == 0x1A800000u) {
            const bool is64 = (insn >> 31) != 0;
            const bool is_inv = ((insn >> 30) & 1u) != 0;
            const bool is_inc = ((insn >> 10) & 1u) != 0;
            const uint32_t rm = (insn >> 16) & 31u;
            const uint32_t cond = (insn >> 12) & 15u;
            const uint32_t rn = (insn >> 5) & 31u;
            const uint32_t rd = insn & 31u;

            cx.LoadGuestReg(R8, rn, is64);
            cx.LoadGuestReg(R10, rm, is64);
            if (is_inv && is_inc) e.Neg(R10, is64);
            else if (is_inv) e.Not(R10, is64);
            else if (is_inc) e.AddImm32(R10, 1, is64);
            e.Cmovcc(EmitCondition(e, cond), R10, R8, is64);
            cx.StoreGuestReg(rd, R10, is64);
            return InsnEmitStatus::Continue;
        }

        // 21b. CCMP / CCMN (register & immediate: 0x1A400000 / 0x1A400800)
        if ((insn & 0x1FE00410u) == 0x1A400000u && ((insn >> 29) & 1u) == 1u) {
            const bool is64 = (insn >> 31) != 0;
            const bool is_sub = ((insn >> 30) & 1u) != 0; // 1=CCMP, 0=CCMN
            const bool is_imm = ((insn >> 11) & 1u) != 0;
            const uint32_t rm_or_imm5 = (insn >> 16) & 31u;
            const uint32_t cond = (insn >> 12) & 15u;
            const uint32_t rn = (insn >> 5) & 31u;
            const uint32_t nzcv_imm = insn & 15u;

            const auto cc = EmitCondition(e, cond);
            const size_t use_imm = e.JccRel32Placeholder(static_cast<Cc>(cc ^ 1u));
            cx.LoadGuestReg(RAX, rn, is64);
            if (is_imm) {
                if (is_sub) e.SubImm32(RAX, static_cast<int32_t>(rm_or_imm5), is64);
                else e.AddImm32(RAX, static_cast<int32_t>(rm_or_imm5), is64);
            } else {
                cx.LoadGuestReg(RCX, rm_or_imm5, is64);
                if (is_sub) e.Sub(RAX, RCX, is64);
                else e.Add(RAX, RCX, is64);
            }
            CaptureFlags(e, is_sub);
            const size_t done = e.JmpRel32Placeholder();
            e.PatchRel32(use_imm, e.Size());
            e.StoreImm32(R14, kOffJitFlags, PackJitFlags(nzcv_imm << 28));
            e.PatchRel32(done, e.Size());
            return InsnEmitStatus::Continue;
        }


        // 28s. ADC / ADCS / SBC / SBCS
        if ((insn & 0x1FE0FC00u) == 0x1A000000u) {
            const uint32_t rm = (insn >> 16) & 31u;
            const uint32_t rn = (insn >> 5) & 31u;
            const uint32_t rd = insn & 31u;
            const bool is64 = (insn >> 31) != 0;
            const bool sub = (insn & (1u << 30)) != 0;
            cx.LoadGuestReg(RAX, rn, is64);
            const Reg rhs = cx.ReadGuestRegRef(rm, RCX, is64);
            // CF holds the borrow bit, so only ADC needs it inverted.
            e.Load32(RDX, R14, kOffJitFlags);
            e.ShrImm(RDX, 9, false);
            if (sub) e.Sbb(RAX, rhs, is64);
            else { e.Cmc(); e.Adc(RAX, rhs, is64); }
            if (insn & (1u << 29)) CaptureFlags(e, sub);
            cx.StoreGuestReg(rd, RAX, is64);
            return InsnEmitStatus::Continue;
        }

    return InsnEmitStatus::NotHandled;
}

} // namespace mariachii::cpu
