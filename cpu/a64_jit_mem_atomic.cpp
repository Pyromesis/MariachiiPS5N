// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "cpu/a64_jit_internal.h"

namespace mariachii::cpu {
using namespace a64_jit_internal;

InsnEmitStatus A64Jit::TryEmitMemAtomicInsn(InsnEmitCtx& ictx) {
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
    const uint8_t* dirty_skip = ictx.dirty_skip;
    auto& cold_stubs = ictx.cold_stubs;
    auto& fixups = ictx.fixups;
    auto& local_patches = ictx.local_patches;
    auto* tier1_sites_ptr = ictx.tier1_sites_ptr;
    auto& branch_gpr = ictx.branch_gpr;
    auto& has_branch_gpr = ictx.has_branch_gpr;
    const bool use_leaves = ictx.use_leaves;
    size_t& leaf_length = ictx.leaf_length;
    unsigned& spliced = ictx.spliced;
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
    (void)track_dirty; (void)is_branch_target; (void)dirty_skip; (void)cold_stubs; (void)fixups;
    (void)local_patches; (void)tier1_sites_ptr; (void)branch_gpr; (void)has_branch_gpr;
    (void)use_leaves; (void)leaf_length; (void)spliced; (void)emit_dirty_for_insn;
    (void)emit_read_watch; (void)are_flags_dead_at_target; (void)emit_cond_branch;
    (void)emit_safepoint_reg; (void)emit_branch_target;
        // 22. LDR literal (PC-relative 32/64-bit / LDRSW)
        if ((insn & 0x3B000000u) == 0x18000000u) {
            const uint32_t opc = (insn >> 30) & 3u;
            const int64_t rel = SignExtend((insn >> 5) & 0x7FFFFu, 19);
            const uint64_t target_va = pc + static_cast<uint64_t>(rel * 4);
            const uint32_t rt = insn & 31u;
            e.MovImm64(RCX, target_va);
            if (((insn >> 26) & 1u) != 0) {
                // SIMD&FP literal: opc 0/1/2 = S/D/Q into Vt, upper bits zeroed (was decoded as the GPR form).
                if (opc == 2) {
                    e.MovdquLoadIndexed(XMM0, R15, RCX, 0);
                    cx.EmitStoreV128(rt, XMM0);
                    return InsnEmitStatus::Continue;
                } else if (opc < 2) {
                    if (opc == 1) e.LoadIndexed64(RAX, R15, RCX, 0);
                    else e.LoadIndexed32(RAX, R15, RCX, 0);
                    cx.EmitStoreGprToV64ZeroHi(rt, RAX);
                    return InsnEmitStatus::Continue;
                }
            } else if (opc == 0) {
                e.LoadIndexed32(RAX, R15, RCX, 0);
                cx.StoreGuestReg(rt, RAX, false);
                return InsnEmitStatus::Continue;
            } else if (opc == 1) {
                e.LoadIndexed64(RAX, R15, RCX, 0);
                cx.StoreGuestReg(rt, RAX, true);
                return InsnEmitStatus::Continue;
            } else if (opc == 2) {
                e.LoadIndexed32Sx64(RAX, R15, RCX, 0);
                cx.StoreGuestReg(rt, RAX, true);
                return InsnEmitStatus::Continue;
            }
        }

        // 23-T2. Tier-2 256-bit AVX2 coalesced LDP Q / STP Q
        if (is_tier2 && !exact_fp && HOT_PARAM(jit_vector_fast) != 0u &&
            (insn & 0x3A000000u) == 0x28000000u) {
            const uint32_t opc = (insn >> 30) & 3u;
            const bool is_vec = ((insn >> 26) & 1u) != 0u;
            const uint32_t mode = (insn >> 23) & 3u;
            const bool is_load = ((insn >> 22) & 1u) != 0u;
            const int32_t imm7 = static_cast<int32_t>(SignExtend((insn >> 15) & 0x7Fu, 7));
            const uint32_t rt2 = (insn >> 10) & 31u;
            const uint32_t rn = (insn >> 5) & 31u;
            const uint32_t rt = insn & 31u;
            if (is_vec && opc == 2u && (mode <= 3u)) {
                const int32_t off = imm7 * 16;
                const int ys_existing = (!is_load) ? cx.FindYmmPair(rt, rt2) : -1;
                const bool use_256_load = is_load && rt != rt2 &&
                    LookaheadUsesVectorPair(guest_code, idx + 1u, count, is_branch_target, rt, rt2);
                const bool use_256_store = (!is_load && ys_existing >= 0);
                if (use_256_load || use_256_store) {
                    Reg base_r = RCX;
                    if (mode == 0u || mode == 2u) {
                        base_r = cx.ReadGuestRegRef(rn, RCX, true, true);
                    } else {
                        cx.LoadGuestReg(RCX, rn, true, true);
                        if (mode == 3u) {
                            e.AddImm32(RCX, off, true);
                            cx.StoreGuestReg(rn, RCX, true, true);
                        }
                    }
                    const int32_t disp0 = (mode == 0u || mode == 2u) ? off : 0;
                    if (use_256_load) {
                        emit_read_watch(base_r, disp0, rn);
                        emit_read_watch(base_r, disp0 + 16, rn);
                        cx.FlushVIfPaired(rt);
                        cx.FlushVIfPaired(rt2);
                        const int s = cx.AllocYmmSlot();
                        const Xmm yreg = static_cast<Xmm>(3 + s);
                        e.VmovdquLoadIndexed256(yreg, R15, base_r, disp0);
                        cx.ymm[s] = {true, true, static_cast<uint8_t>(rt), static_cast<uint8_t>(rt2), ++cx.ymm_age};
                        cx.ymm_dirty_upper = true;
                    } else {
                        const Xmm yreg = static_cast<Xmm>(3 + ys_existing);
                        cx.ymm[ys_existing].age = ++cx.ymm_age;
                        cx.ymm_dirty_upper = true;
                        e.VmovdquStoreIndexed256(R15, base_r, disp0, yreg);
                        emit_dirty_for_insn(idx, base_r, disp0, 32u, rn);
                    }
                    if (mode == 1u) {
                        e.AddImm32(RCX, off, true);
                        cx.StoreGuestReg(rn, RCX, true, true);
                    }
                    return InsnEmitStatus::Continue;
                }
            }
        }

        // 23. LDP / STP (32/64-bit & 128-bit Q-reg)
        if ((insn & 0x3A000000u) == 0x28000000u) {
            const uint32_t opc = (insn >> 30) & 3u;
            const bool is_vec = ((insn >> 26) & 1u) != 0;
            const uint32_t mode = (insn >> 23) & 3u;
            const bool is_load = ((insn >> 22) & 1u) != 0;
            const int32_t imm7 = static_cast<int32_t>(SignExtend((insn >> 15) & 0x7Fu, 7));
            const uint32_t rt2 = (insn >> 10) & 31u;
            const uint32_t rn = (insn >> 5) & 31u;
            const uint32_t rt = insn & 31u;

            if (!is_vec && (opc == 0 || opc == 2 || (opc == 1 && is_load))) {
                const bool is64 = (opc == 2);
                const bool is_sw = (opc == 1);
                const int32_t elem = is64 ? 8 : 4;
                const int32_t off = imm7 * elem;

                const bool no_wb = (mode == 0 || mode == 2);
                const Reg base_r = no_wb ? cx.ReadGuestRegRef(rn, RCX, true, true) : RCX;
                if (!no_wb) cx.LoadGuestReg(RCX, rn, true, true);
                if (mode == 3) {
                    e.AddImm32(RCX, off, true);
                    cx.StoreGuestReg(rn, RCX, true, true);
                }
                const int32_t disp0 = no_wb ? off : 0;
                if (is_load) {
                    emit_read_watch(base_r, disp0, rn);
                    Reg p0{}, p1{};
                    const bool d0 = (rt != 31u) && cx.GetPinnedReg(rt, false, &p0) && p0 != base_r;
                    const Reg dst0 = d0 ? p0 : RAX;
                    const bool d1 = (rt2 != 31u) && cx.GetPinnedReg(rt2, false, &p1) && p1 != base_r && p1 != dst0;
                    const Reg dst1 = d1 ? p1 : RDX;
                    if (is64) {
                        e.LoadIndexed64(dst0, R15, base_r, disp0);
                        e.LoadIndexed64(dst1, R15, base_r, disp0 + 8);
                    } else if (is_sw) {
                        e.LoadIndexed32Sx64(dst0, R15, base_r, disp0);
                        e.LoadIndexed32Sx64(dst1, R15, base_r, disp0 + 4);
                    } else {
                        e.LoadIndexed32(dst0, R15, base_r, disp0);
                        e.LoadIndexed32(dst1, R15, base_r, disp0 + 4);
                    }
                    if (!d0) cx.StoreGuestReg(rt, RAX, true);
                    if (!d1) cx.StoreGuestReg(rt2, RDX, true);
                } else {
                    const Reg v0 = cx.ReadGuestRegRef(rt, RAX, is64);
                    const Reg v1 = cx.ReadGuestRegRef(rt2, RDX, is64);
                    if (is64) {
                        e.StoreIndexed64(R15, base_r, disp0, v0);
                        e.StoreIndexed64(R15, base_r, disp0 + 8, v1);
                    } else {
                        e.StoreIndexed32(R15, base_r, disp0, v0);
                        e.StoreIndexed32(R15, base_r, disp0 + 4, v1);
                    }
                    emit_dirty_for_insn(idx, base_r, disp0, is64 ? 16u : 8u, rn);
                }
                if (mode == 1) {
                    e.AddImm32(RCX, off, true);
                    cx.StoreGuestReg(rn, RCX, true, true);
                }
                return InsnEmitStatus::Continue;
            } else if (is_vec && (opc == 0 || opc == 1 || opc == 2)) { // 32/64/128-bit S/D/Q LDP/STP
                const int32_t elem = (opc == 0) ? 4 : (opc == 1 ? 8 : 16);
                const int32_t off = imm7 * elem;
                Reg base_r = RCX;
                if (mode == 0 || mode == 2) {
                    base_r = cx.ReadGuestRegRef(rn, RCX, true, true);
                } else {
                    cx.LoadGuestReg(RCX, rn, true, true);
                    if (mode == 3) {
                        e.AddImm32(RCX, off, true);
                        cx.StoreGuestReg(rn, RCX, true, true);
                    }
                }
                const int32_t disp0 = (mode == 0 || mode == 2) ? off : 0;
                if (opc == 2) {
                    if (is_load) {
                        emit_read_watch(base_r, disp0, rn);
                        cx.EmitFastLoadV128(rt, R15, base_r, disp0);
                        cx.EmitFastLoadV128(rt2, R15, base_r, disp0 + 16);
                    } else {
                        cx.EmitFastStoreV128(R15, base_r, disp0, rt);
                        cx.EmitFastStoreV128(R15, base_r, disp0 + 16, rt2);
                        emit_dirty_for_insn(idx, base_r, disp0, 32u, rn);
                    }
                } else if (opc == 1) { // 64-bit D-reg
                    if (is_load) {
                        emit_read_watch(base_r, disp0, rn);
                        cx.EmitFastLoadVd(rt, R15, base_r, disp0);
                        cx.EmitFastLoadVd(rt2, R15, base_r, disp0 + 8);
                    } else {
                        cx.EmitFastStoreVd(R15, base_r, disp0, rt);
                        cx.EmitFastStoreVd(R15, base_r, disp0 + 8, rt2);
                        emit_dirty_for_insn(idx, base_r, disp0, 16u, rn);
                    }
                } else { // 32-bit S-reg
                    if (is_load) {
                        emit_read_watch(base_r, disp0, rn);
                        cx.EmitFastLoadVs(rt, R15, base_r, disp0);
                        cx.EmitFastLoadVs(rt2, R15, base_r, disp0 + 4);
                    } else {
                        cx.EmitFastStoreVs(R15, base_r, disp0, rt);
                        cx.EmitFastStoreVs(R15, base_r, disp0 + 4, rt2);
                        emit_dirty_for_insn(idx, base_r, disp0, 8u, rn);
                    }
                }
                if (mode == 1) {
                    e.AddImm32(RCX, off, true);
                    cx.StoreGuestReg(rn, RCX, true, true);
                }
                return InsnEmitStatus::Continue;
            }
        }

        // 24-T2. Tier-2 adjacent STR/LDR W (64-bit) & Q (256-bit AVX2) coalescing
        if (is_tier2 && idx + 1u < count && !is_branch_target[idx + 1u] &&
            (insn & 0x3B000000u) == 0x39000000u &&
            (guest_code[idx + 1u] & 0x3B000000u) == 0x39000000u) {
            const uint32_t w1 = guest_code[idx + 1u];
            const uint32_t sz0 = (insn >> 30) & 3u, sz1 = (w1 >> 30) & 3u;
            const bool v0 = ((insn >> 26) & 1u) != 0u, v1 = ((w1 >> 26) & 1u) != 0u;
            const uint32_t o0 = (insn >> 22) & 3u, o1 = (w1 >> 22) & 3u;
            const uint32_t i0 = (insn >> 10) & 0xFFFu, i1 = (w1 >> 10) & 0xFFFu;
            const uint32_t rn0 = (insn >> 5) & 31u, rn1 = (w1 >> 5) & 31u;
            const uint32_t rt0 = insn & 31u, rt1 = w1 & 31u;
            if (rn0 == rn1 && !v0 && !v1 && sz0 == 2u && sz1 == 2u && o0 == o1 &&
                static_cast<int32_t>(i1 << 2) == static_cast<int32_t>(i0 << 2) + 4) {
                const int32_t d0 = static_cast<int32_t>(i0 << 2);
                const Reg base_idx = cx.ReadGuestRegRef(rn0, RCX, true, true);
                if (o0 == 0u) { // STR Wt0, [Xn, #d]; STR Wt1, [Xn, #d+4] -> single 64-bit store!
                    cx.LoadGuestReg(RAX, rt0, false);
                    cx.LoadGuestReg(RDX, rt1, false);
                    e.ShlImm(RDX, 32, true);
                    e.Or(RAX, RDX, true);
                    e.StoreIndexed64(R15, base_idx, d0, RAX);
                    if (dirty_skip[idx + 1u]) {
                        emit_dirty_for_insn(idx, base_idx, d0, 8u, rn0);
                    } else {
                        emit_dirty_for_insn(idx + 1u, base_idx, d0, 8u, rn0);
                    }
                    ++idx;
                    return InsnEmitStatus::Continue;
                }
                if (o0 == 1u && rt0 != rn0 && rt0 != rt1 && rt0 != 31u && rt1 != 31u) {
                    emit_read_watch(base_idx, d0, rn0);
                    emit_read_watch(base_idx, d0 + 4, rn0);
                    e.LoadIndexed64(RAX, R15, base_idx, d0);
                    e.Mov(RDX, RAX, true);
                    e.ShrImm(RDX, 32, true);
                    cx.StoreGuestReg(rt0, RAX, false);
                    cx.StoreGuestReg(rt1, RDX, false);
                    ++idx;
                    return InsnEmitStatus::Continue;
                }
            }
            if (rn0 == rn1 && v0 && v1 && sz0 == 0u && sz1 == 0u && o0 == o1 && (o0 == 2u || o0 == 3u) &&
                !exact_fp && HOT_PARAM(jit_vector_fast) != 0u &&
                static_cast<int32_t>(i1 << 4) == static_cast<int32_t>(i0 << 4) + 16) {
                const int32_t d0 = static_cast<int32_t>(i0 << 4);
                const int ys_existing = (o0 == 2u) ? cx.FindYmmPair(rt0, rt1) : -1;
                const bool use_256_ld = (o0 == 3u && rt0 != rt1 &&
                    LookaheadUsesVectorPair(guest_code, idx + 2u, count, is_branch_target, rt0, rt1));
                const bool use_256_st = (o0 == 2u && ys_existing >= 0);
                if (use_256_ld || use_256_st) {
                    const Reg base_idx = cx.ReadGuestRegRef(rn0, RCX, true, true);
                    if (use_256_ld) {
                        emit_read_watch(base_idx, d0, rn0);
                        emit_read_watch(base_idx, d0 + 16, rn0);
                        cx.FlushVIfPaired(rt0);
                        cx.FlushVIfPaired(rt1);
                        const int s = cx.AllocYmmSlot();
                        e.VmovdquLoadIndexed256(static_cast<Xmm>(3 + s), R15, base_idx, d0);
                        cx.ymm[s] = {true, true, static_cast<uint8_t>(rt0), static_cast<uint8_t>(rt1), ++cx.ymm_age};
                        cx.ymm_dirty_upper = true;
                    } else {
                        const Xmm yreg = static_cast<Xmm>(3 + ys_existing);
                        cx.ymm[ys_existing].age = ++cx.ymm_age;
                        cx.ymm_dirty_upper = true;
                        e.VmovdquStoreIndexed256(R15, base_idx, d0, yreg);
                        if (dirty_skip[idx + 1u]) {
                            emit_dirty_for_insn(idx, base_idx, d0, 32u, rn0);
                        } else {
                            emit_dirty_for_insn(idx + 1u, base_idx, d0, 32u, rn0);
                        }
                    }
                    ++idx;
                    return InsnEmitStatus::Continue;
                }
            }
        }

        // 24. LDR / STR (unsigned offset: GPR 8/16/32/64 & SIMD Q 128-bit)
        if ((insn & 0x3B000000u) == 0x39000000u) {
            const uint32_t size = (insn >> 30) & 3u;
            const bool is_vec = ((insn >> 26) & 1u) != 0;
            const uint32_t opc = (insn >> 22) & 3u;
            const uint32_t imm12 = (insn >> 10) & 0xFFFu;
            const uint32_t rn = (insn >> 5) & 31u;
            const uint32_t rt = insn & 31u;

            const Reg base_idx = cx.ReadGuestRegRef(rn, RCX, true, true);
            if (!is_vec) {
                const int32_t disp = static_cast<int32_t>(imm12 << size);
                if (opc == 0) { // STR
                    const Reg val = cx.ReadGuestRegRef(rt, RAX, size == 3);
                    if (size == 3) e.StoreIndexed64(R15, base_idx, disp, val);
                    else if (size == 2) e.StoreIndexed32(R15, base_idx, disp, val);
                    else if (size == 1) e.StoreIndexed16(R15, base_idx, disp, val);
                    else e.StoreIndexed8(R15, base_idx, disp, val);
                    emit_dirty_for_insn(idx, base_idx, disp, 1u << size, rn);
                    return InsnEmitStatus::Continue;
                } else if (opc == 1) { // LDR (unsigned) — load directly into pinned dst when possible
                    emit_read_watch(base_idx, disp, rn);
                    Reg dst = RAX;
                    Reg pinned{};
                    const bool direct = (rt != 31u) && cx.GetPinnedReg(rt, false, &pinned);
                    if (direct) dst = pinned;
                    if (size == 3) e.LoadIndexed64(dst, R15, base_idx, disp);
                    else if (size == 2) e.LoadIndexed32(dst, R15, base_idx, disp);
                    else if (size == 1) e.LoadIndexed16Zx(dst, R15, base_idx, disp);
                    else e.LoadIndexed8Zx(dst, R15, base_idx, disp);
                    if (!direct) cx.StoreGuestReg(rt, RAX, true);
                    return InsnEmitStatus::Continue;
                } else if (opc == 2 || opc == 3) { // LDRSW / LDRSH / LDRSB
                    emit_read_watch(base_idx, disp, rn);
                    const bool is64_dst = (opc == 2);
                    Reg dst = RAX;
                    Reg pinned{};
                    const bool direct = is64_dst && (rt != 31u) && cx.GetPinnedReg(rt, false, &pinned);
                    if (direct) dst = pinned;
                    if (size == 2) e.LoadIndexed32Sx64(dst, R15, base_idx, disp);
                    else if (size == 1) e.LoadIndexed16Sx64(dst, R15, base_idx, disp);
                    else if (size == 0) e.LoadIndexed8Sx64(dst, R15, base_idx, disp);
                    if (!direct) cx.StoreGuestReg(rt, RAX, is64_dst);
                    return InsnEmitStatus::Continue;
                }
            } else if (size == 0 && (opc == 2 || opc == 3)) {
                const int32_t disp = static_cast<int32_t>(imm12 << 4);
                if (opc == 3) {
                    emit_read_watch(base_idx, disp, rn);
                    cx.EmitFastLoadV128(rt, R15, base_idx, disp);
                } else {
                    cx.EmitFastStoreV128(R15, base_idx, disp, rt, false);
                    emit_dirty_for_insn(idx, base_idx, disp, 16u, rn);
                }
                return InsnEmitStatus::Continue;
            } else if (opc == 0 || opc == 1) {
                // Scalar FP/SIMD LDR/STR B (8-bit) / H (16-bit) / S (32-bit) / D (64-bit)
                const int32_t disp = static_cast<int32_t>(imm12 << size);
                if (opc == 1) {
                    emit_read_watch(base_idx, disp, rn);
                    if (size == 3) { cx.EmitFastLoadVd(rt, R15, base_idx, disp); }
                    else if (size == 2) { cx.EmitFastLoadVs(rt, R15, base_idx, disp); }
                    else {
                        if (size == 1) e.LoadIndexed16Zx(RAX, R15, base_idx, disp);
                        else e.LoadIndexed8Zx(RAX, R15, base_idx, disp);
                        cx.EmitStoreGprToV64ZeroHi(rt, RAX);
                    }
                } else {
                    if (size == 3) {
                        cx.EmitFastStoreVd(R15, base_idx, disp, rt, false);
                        emit_dirty_for_insn(idx, base_idx, disp, 8u, rn);
                    } else if (size == 2) {
                        cx.EmitFastStoreVs(R15, base_idx, disp, rt, false);
                        emit_dirty_for_insn(idx, base_idx, disp, 4u, rn);
                    } else if (size == 1) {
                        cx.EmitLoadV32ToGpr(RAX, rt);
                        e.StoreIndexed16(R15, base_idx, disp, RAX);
                        emit_dirty_for_insn(idx, base_idx, disp, 2u, rn);
                    } else {
                        cx.EmitLoadV32ToGpr(RAX, rt);
                        e.StoreIndexed8(R15, base_idx, disp, RAX);
                        emit_dirty_for_insn(idx, base_idx, disp, 1u, rn);
                    }
                }
                return InsnEmitStatus::Continue;
            }
        }

        // 25. LDUR / STUR / LDR / STR pre-index & post-index (0x38000000, bit 21 == 0)
        if ((insn & 0x3B200000u) == 0x38000000u) {
            const uint32_t size = (insn >> 30) & 3u;
            const bool is_vec = ((insn >> 26) & 1u) != 0;
            const uint32_t opc = (insn >> 22) & 3u;
            const int32_t imm9 = static_cast<int32_t>(SignExtend((insn >> 12) & 0x1FFu, 9));
            const uint32_t mode = (insn >> 10) & 3u; // 0=unscaled, 1=post, 3=pre
            const uint32_t rn = (insn >> 5) & 31u;
            const uint32_t rt = insn & 31u;

            if (!is_vec && (mode == 0 || mode == 1 || mode == 3)) {
                const Reg base_r = (mode == 0) ? cx.ReadGuestRegRef(rn, RCX, true, true) : RCX;
                if (mode != 0) cx.LoadGuestReg(RCX, rn, true, true);
                if (mode == 3) {
                    e.AddImm32(RCX, imm9, true);
                    cx.StoreGuestReg(rn, RCX, true, true);
                }
                const int32_t disp = (mode == 0) ? imm9 : 0;
                if (opc == 0) {
                    const Reg val = cx.ReadGuestRegRef(rt, RAX, size == 3);
                    if (size == 3) e.StoreIndexed64(R15, base_r, disp, val);
                    else if (size == 2) e.StoreIndexed32(R15, base_r, disp, val);
                    else if (size == 1) e.StoreIndexed16(R15, base_r, disp, val);
                    else e.StoreIndexed8(R15, base_r, disp, val);
                    emit_dirty_for_insn(idx, base_r, disp, 1u << size, rn);
                } else if (opc == 1) {
                    emit_read_watch(base_r, disp, rn);
                    Reg dst = RAX, pinned{};
                    const bool direct = (rt != 31u) && cx.GetPinnedReg(rt, false, &pinned);
                    if (direct) dst = pinned;
                    if (size == 3) e.LoadIndexed64(dst, R15, base_r, disp);
                    else if (size == 2) e.LoadIndexed32(dst, R15, base_r, disp);
                    else if (size == 1) e.LoadIndexed16Zx(dst, R15, base_r, disp);
                    else e.LoadIndexed8Zx(dst, R15, base_r, disp);
                    if (!direct) cx.StoreGuestReg(rt, RAX, true);
                } else {
                    emit_read_watch(base_r, disp, rn);
                    const bool is64_dst = (opc == 2);
                    Reg dst = RAX, pinned{};
                    const bool direct = is64_dst && (rt != 31u) && cx.GetPinnedReg(rt, false, &pinned);
                    if (direct) dst = pinned;
                    if (size == 2) e.LoadIndexed32Sx64(dst, R15, base_r, disp);
                    else if (size == 1) e.LoadIndexed16Sx64(dst, R15, base_r, disp);
                    else e.LoadIndexed8Sx64(dst, R15, base_r, disp);
                    if (!direct) cx.StoreGuestReg(rt, RAX, is64_dst);
                }
                if (mode == 1) {
                    e.AddImm32(RCX, imm9, true);
                    cx.StoreGuestReg(rn, RCX, true, true);
                }
                return InsnEmitStatus::Continue;
            } else if (is_vec && (mode == 0 || mode == 1 || mode == 3)) {
                const bool is_q = (size == 0 && (opc == 2 || opc == 3));
                const bool is_bhsd = (opc == 0 || opc == 1);
                if (is_q || is_bhsd) {
                    const Reg base_r = (mode == 0) ? cx.ReadGuestRegRef(rn, RCX, true, true) : RCX;
                    if (mode != 0) cx.LoadGuestReg(RCX, rn, true, true);
                    if (mode == 3) {
                        e.AddImm32(RCX, imm9, true);
                        cx.StoreGuestReg(rn, RCX, true, true);
                    }
                    const int32_t disp = (mode == 0) ? imm9 : 0;
                    if (is_q) {
                        if (opc == 3) {
                            emit_read_watch(base_r, disp, rn);
                            cx.EmitFastLoadV128(rt, R15, base_r, disp);
                        } else {
                            cx.EmitFastStoreV128(R15, base_r, disp, rt, false);
                            emit_dirty_for_insn(idx, base_r, disp, 16u, rn);
                        }
                    } else if (opc == 1) {
                        emit_read_watch(base_r, disp, rn);
                        if (size == 3) cx.EmitFastLoadVd(rt, R15, base_r, disp);
                        else if (size == 2) cx.EmitFastLoadVs(rt, R15, base_r, disp);
                        else {
                            if (size == 1) e.LoadIndexed16Zx(RAX, R15, base_r, disp);
                            else e.LoadIndexed8Zx(RAX, R15, base_r, disp);
                            cx.EmitStoreGprToV64ZeroHi(rt, RAX);
                        }
                    } else {
                        if (size == 3) cx.EmitFastStoreVd(R15, base_r, disp, rt, false);
                        else if (size == 2) cx.EmitFastStoreVs(R15, base_r, disp, rt, false);
                        else if (size == 1) {
                            cx.EmitLoadV32ToGpr(RAX, rt);
                            e.StoreIndexed16(R15, base_r, disp, RAX);
                        } else {
                            cx.EmitLoadV32ToGpr(RAX, rt);
                            e.StoreIndexed8(R15, base_r, disp, RAX);
                        }
                        emit_dirty_for_insn(idx, base_r, disp, 1u << size, rn);
                    }
                    if (mode == 1) {
                        e.AddImm32(RCX, imm9, true);
                        cx.StoreGuestReg(rn, RCX, true, true);
                    }
                    return InsnEmitStatus::Continue;
                }
            }
        }


        // 26. LDR / STR register offset ([Xn, Xm/Wm, extend/LSL]: 0x38200800)
        if ((insn & 0x3B200C00u) == 0x38200800u) {
            const uint32_t size = (insn >> 30) & 3u;
            const bool is_vec = ((insn >> 26) & 1u) != 0;
            const uint32_t opc = (insn >> 22) & 3u;
            const uint32_t rm = (insn >> 16) & 31u;
            const uint32_t option = (insn >> 13) & 7u;
            const bool scale = ((insn >> 12) & 1u) != 0;
            const uint32_t rn = (insn >> 5) & 31u;
            const uint32_t rt = insn & 31u;

            if (!is_vec) {
                if (option == 3u) {
                    const Reg r1 = cx.ReadGuestRegRef(rn, RCX, true, true);
                    const Reg r2 = cx.ReadGuestRegRef(rm, RDX, true);
                    e.LeaIndexedScale(RCX, r1, r2, scale ? static_cast<uint8_t>(size) : 0u, 0, true);
                } else {
                    cx.LoadGuestReg(RCX, rn, true, true);
                    cx.LoadGuestReg(RDX, rm, true);
                    ApplyExtend(e, RDX, option, scale ? static_cast<uint8_t>(size) : 0, true);
                    e.Add(RCX, RDX, true);
                }
                if (opc == 0) {
                    const Reg val = cx.ReadGuestRegRef(rt, RAX, size == 3);
                    if (size == 3) e.StoreIndexed64(R15, RCX, 0, val);
                    else if (size == 2) e.StoreIndexed32(R15, RCX, 0, val);
                    else if (size == 1) e.StoreIndexed16(R15, RCX, 0, val);
                    else e.StoreIndexed8(R15, RCX, 0, val);
                    if (rn != 31u) EmitMarkDirtyPage(e, track_dirty, RCX, 0, 1u << size);
                } else if (opc == 1) {
                    emit_read_watch(RCX, 0, rn);
                    Reg dst = RAX, pinned{};
                    const bool direct = (rt != 31u) && cx.GetPinnedReg(rt, false, &pinned);
                    if (direct) dst = pinned;
                    if (size == 3) e.LoadIndexed64(dst, R15, RCX, 0);
                    else if (size == 2) e.LoadIndexed32(dst, R15, RCX, 0);
                    else if (size == 1) e.LoadIndexed16Zx(dst, R15, RCX, 0);
                    else e.LoadIndexed8Zx(dst, R15, RCX, 0);
                    if (!direct) cx.StoreGuestReg(rt, RAX, true);
                } else {
                    emit_read_watch(RCX, 0, rn);
                    const bool is64_dst = (opc == 2);
                    Reg dst = RAX, pinned{};
                    const bool direct = is64_dst && (rt != 31u) && cx.GetPinnedReg(rt, false, &pinned);
                    if (direct) dst = pinned;
                    if (size == 2) e.LoadIndexed32Sx64(dst, R15, RCX, 0);
                    else if (size == 1) e.LoadIndexed16Sx64(dst, R15, RCX, 0);
                    else e.LoadIndexed8Sx64(dst, R15, RCX, 0);
                    if (!direct) cx.StoreGuestReg(rt, RAX, is64_dst);
                }
                return InsnEmitStatus::Continue;
            } else {
                const bool is_load = (opc & 1u) != 0;
                const bool is_q = (size == 0 && (opc >> 1) == 1);
                const uint8_t shift_amt = scale ? (is_q ? 4 : static_cast<uint8_t>(size)) : 0;
                if (option == 3u && shift_amt <= 3u) {
                    const Reg r1 = cx.ReadGuestRegRef(rn, RCX, true, true);
                    const Reg r2 = cx.ReadGuestRegRef(rm, RDX, true);
                    e.LeaIndexedScale(RCX, r1, r2, shift_amt, 0, true);
                } else if (option == 3u && shift_amt == 4u) {
                    const Reg r1 = cx.ReadGuestRegRef(rn, RCX, true, true);
                    cx.LoadGuestReg(RDX, rm, true);
                    e.ShlImm(RDX, 4, true);
                    e.LeaIndexedScale(RCX, r1, RDX, 0, 0, true);
                } else {
                    cx.LoadGuestReg(RCX, rn, true, true);
                    cx.LoadGuestReg(RDX, rm, true);
                    ApplyExtend(e, RDX, option, shift_amt, true);
                    e.Add(RCX, RDX, true);
                }
                if (is_load) emit_read_watch(RCX, 0, rn);
                if (is_q) {
                    if (is_load) cx.EmitFastLoadV128(rt, R15, RCX, 0);
                    else cx.EmitFastStoreV128(R15, RCX, 0, rt, (rn != 31u) ? track_dirty : 0u);
                } else if (size == 3) {
                    if (is_load) {
                        cx.EmitFastLoadVd(rt, R15, RCX, 0);
                    } else {
                        cx.EmitFastStoreVd(R15, RCX, 0, rt, false);
                        if (rn != 31u) EmitMarkDirtyPage(e, track_dirty, RCX, 0, 8u);
                    }
                } else if (size == 2) {
                    if (is_load) {
                        cx.EmitFastLoadVs(rt, R15, RCX, 0);
                    } else {
                        cx.EmitFastStoreVs(R15, RCX, 0, rt, false);
                        if (rn != 31u) EmitMarkDirtyPage(e, track_dirty, RCX, 0, 4u);
                    }
                } else if (size == 1) {
                    if (is_load) {
                        e.LoadIndexed16Zx(RAX, R15, RCX, 0);
                        cx.EmitStoreGprToV64ZeroHi(rt, RAX);
                    } else {
                        cx.EmitLoadV32ToGpr(RAX, rt);
                        e.StoreIndexed16(R15, RCX, 0, RAX);
                        if (rn != 31u) EmitMarkDirtyPage(e, track_dirty, RCX, 0, 2u);
                    }
                } else {
                    if (is_load) {
                        e.LoadIndexed8Zx(RAX, R15, RCX, 0);
                        cx.EmitStoreGprToV64ZeroHi(rt, RAX);
                    } else {
                        cx.EmitLoadV32ToGpr(RAX, rt);
                        e.StoreIndexed8(R15, RCX, 0, RAX);
                        if (rn != 31u) EmitMarkDirtyPage(e, track_dirty, RCX, 0, 1u);
                    }
                }
                return InsnEmitStatus::Continue;
            }
        }

        // 27a. Load-Acquire / Store-Release: LDAR/LDARB/LDARH, STLR/STLRB/STLRH, LDAPR/LDAPRB/LDAPRH, LDAPUR/STLUR
        if ((insn & 0x3FFFFC00u) == 0x08DFFC00u || (insn & 0x3FFFFC00u) == 0x38BFC000u) {
            const uint32_t size = (insn >> 30) & 3u;
            const uint32_t rn = (insn >> 5) & 31u;
            const uint32_t rt = insn & 31u;
            cx.LoadGuestReg(RCX, rn, true, true);
            emit_read_watch(RCX, 0, rn);
            if (size == 3) e.LoadIndexed64(RAX, R15, RCX, 0);
            else if (size == 2) e.LoadIndexed32(RAX, R15, RCX, 0);
            else if (size == 1) e.LoadIndexed16Zx(RAX, R15, RCX, 0);
            else e.LoadIndexed8Zx(RAX, R15, RCX, 0);
            cx.StoreGuestReg(rt, RAX, true);
            return InsnEmitStatus::Continue;
        }
        if ((insn & 0x3FFFFC00u) == 0x089FFC00u) {
            const uint32_t size = (insn >> 30) & 3u;
            const uint32_t rn = (insn >> 5) & 31u;
            const uint32_t rt = insn & 31u;
            cx.LoadGuestReg(RCX, rn, true, true);
            cx.LoadGuestReg(RAX, rt, size == 3);
            if (size == 3) e.StoreIndexed64(R15, RCX, 0, RAX);
            else if (size == 2) e.StoreIndexed32(R15, RCX, 0, RAX);
            else if (size == 1) e.StoreIndexed16(R15, RCX, 0, RAX);
            else e.StoreIndexed8(R15, RCX, 0, RAX);
            if (rn != 31u) EmitMarkDirtyPage(e, track_dirty, RCX, 0, 1u << size);
            e.Mfence();
            return InsnEmitStatus::Continue;
        }
        if ((insn & 0x3F200C00u) == 0x19000000u) { // LDAPUR* / STLUR*
            const uint32_t size = (insn >> 30) & 3u;
            const uint32_t opc = (insn >> 22) & 3u;
            const int32_t imm9 = static_cast<int32_t>(SignExtend((insn >> 12) & 0x1FFu, 9));
            const uint32_t rn = (insn >> 5) & 31u;
            const uint32_t rt = insn & 31u;
            cx.LoadGuestReg(RCX, rn, true, true);
            if (opc == 0) {
                cx.LoadGuestReg(RAX, rt, size == 3);
                if (size == 3) e.StoreIndexed64(R15, RCX, imm9, RAX);
                else if (size == 2) e.StoreIndexed32(R15, RCX, imm9, RAX);
                else if (size == 1) e.StoreIndexed16(R15, RCX, imm9, RAX);
                else e.StoreIndexed8(R15, RCX, imm9, RAX);
                if (rn != 31u) EmitMarkDirtyPage(e, track_dirty, RCX, imm9, 1u << size);
                e.Mfence();
            } else if (opc == 1) {
                emit_read_watch(RCX, imm9, rn);
                if (size == 3) e.LoadIndexed64(RAX, R15, RCX, imm9);
                else if (size == 2) e.LoadIndexed32(RAX, R15, RCX, imm9);
                else if (size == 1) e.LoadIndexed16Zx(RAX, R15, RCX, imm9);
                else e.LoadIndexed8Zx(RAX, R15, RCX, imm9);
                cx.StoreGuestReg(rt, RAX, true);
            } else {
                emit_read_watch(RCX, imm9, rn);
                const bool is64_dst = (opc == 2);
                if (size == 2) e.LoadIndexed32Sx64(RAX, R15, RCX, imm9);
                else if (size == 1) e.LoadIndexed16Sx64(RAX, R15, RCX, imm9);
                else e.LoadIndexed8Sx64(RAX, R15, RCX, imm9);
                cx.StoreGuestReg(rt, RAX, is64_dst);
            }
            return InsnEmitStatus::Continue;
        }

        // 27-. LDXRB / LDAXRB / LDXRH / LDAXRH and STXRB / STLXRB / STXRH / STLXRH. These used to fall
        //      through to "unhandled insn" and halt the thread. Bit 23 is checked, so LDAR*/STLR* and
        //      LDLAR*/STLLR* (decoded in 27a) never land here.
        if ((insn & 0x3FFF0000u) == 0x085F0000u && ((insn >> 30) < 2)) {
            const uint32_t rn = (insn >> 5) & 31u;
            const uint32_t rt = insn & 31u;
            cx.LoadGuestReg(RCX, rn, true, true);
            emit_read_watch(RCX, 0, rn);
            EmitLoadExclusiveNarrow(e, insn >> 30);
            cx.StoreGuestReg(rt, RAX, false);
            return InsnEmitStatus::Continue;
        }
        if ((insn & 0x3FE00000u) == 0x08000000u && ((insn >> 30) < 2)) {
            const uint32_t rs = (insn >> 16) & 31u;
            const uint32_t rn = (insn >> 5) & 31u;
            const uint32_t rt = insn & 31u;
            cx.LoadGuestReg(RCX, rn, true, true);
            cx.LoadGuestReg(RDX, rt, false);
            EmitStoreExclusiveNarrow(e, insn >> 30, track_dirty);
            cx.StoreGuestReg(rs, R8, false);
            return InsnEmitStatus::Continue;
        }

        // 27. LDXR / LDAXR / STXR / STLXR
        if ((insn & 0x3F7F0000u) == 0x085F0000u && ((insn >> 30) >= 2)) {
            const bool is64 = ((insn >> 30) & 3u) == 3u;
            const uint32_t rn = (insn >> 5) & 31u;
            const uint32_t rt = insn & 31u;
            cx.LoadGuestReg(RCX, rn, true, true);
            emit_read_watch(RCX, 0, rn);
            if (is64) e.LoadIndexed64(RAX, R15, RCX, 0);
            else e.LoadIndexed32(RAX, R15, RCX, 0);
            e.Store64(R14, kOffExclAddr, RCX);
            e.Store64(R14, kOffExclVal, RAX);
            e.StoreImm32(R14, kOffExclValid, 1);
            cx.StoreGuestReg(rt, RAX, is64);
            return InsnEmitStatus::Continue;
        }
        if ((insn & 0x3FE00000u) == 0x08000000u && ((insn >> 30) >= 2)) {
            const bool is64 = ((insn >> 30) & 3u) == 3u;
            const uint32_t rs = (insn >> 16) & 31u;
            const uint32_t rn = (insn >> 5) & 31u;
            const uint32_t rt = insn & 31u;
            cx.LoadGuestReg(RCX, rn, true, true);
            cx.LoadGuestReg(RDX, rt, is64);
            e.Load32(R8, R14, kOffExclValid);
            e.Test(R8, R8, false);
            const size_t j_invalid = e.JccRel32Placeholder(CC_E);
            e.Load64(R8, R14, kOffExclAddr);
            e.Cmp(R8, RCX, true);
            const size_t j_addr_mismatch = e.JccRel32Placeholder(CC_NE);
            e.Load64(RAX, R14, kOffExclVal);
            e.LockCmpxchgIndexed(R15, RCX, RDX, is64);
            e.Setcc(CC_NE, R8);
            e.Movzx8To32(R8, R8);
            EmitMarkDirtyPage(e, track_dirty, RCX, 0, is64 ? 8u : 4u, RAX, R10);
            const size_t j_done = e.JmpRel32Placeholder();
            e.PatchRel32(j_invalid, e.Size());
            e.PatchRel32(j_addr_mismatch, e.Size());
            e.MovImm32(R8, 1);
            e.PatchRel32(j_done, e.Size());
            e.StoreImm32(R14, kOffExclValid, 0);
            cx.StoreGuestReg(rs, R8, false);
            return InsnEmitStatus::Continue;
        }

        // 27p. LDXP / LDAXP and STXP / STLXP (32- and 64-bit register pairs). These used to fall through to
        //      "unhandled insn" and halt the thread.
        if ((insn & 0xBFFF0000u) == 0x887F0000u) {
            const bool is64 = ((insn >> 30) & 1u) != 0;
            const uint32_t rt2 = (insn >> 10) & 31u;
            const uint32_t rn = (insn >> 5) & 31u;
            const uint32_t rt = insn & 31u;
            cx.LoadGuestReg(RCX, rn, true, true);
            EmitLoadExclusivePair(e, is64);
            cx.StoreGuestReg(rt2, RDX, is64); // second register first: a 32-bit StoreGuestReg may rewrite its source
            cx.StoreGuestReg(rt, RAX, is64);
            return InsnEmitStatus::Continue;
        }
        if ((insn & 0xBFE00000u) == 0x88200000u) {
            const bool is64 = ((insn >> 30) & 1u) != 0;
            const uint32_t rs = (insn >> 16) & 31u;
            const uint32_t rt2 = (insn >> 10) & 31u;
            const uint32_t rn = (insn >> 5) & 31u;
            const uint32_t rt = insn & 31u;
            cx.LoadGuestReg(R8, rn, true, true);
            if (is64) {
                cx.LoadGuestReg(R10, rt, true);
                cx.LoadGuestReg(RCX, rt2, true);
            } else {
                cx.LoadGuestReg(R10, rt, false);
                cx.LoadGuestReg(RCX, rt2, false);
                e.ShlImm(RCX, 32);
                e.Or(R10, RCX);
            }
            EmitStoreExclusivePair(e, is64, track_dirty);
            cx.StoreGuestReg(rs, R8, false);
            return InsnEmitStatus::Continue;
        }

        // 27b. ARMv8.1 LSE Atomics: LDADD/LDCLR/LDEOR/LDSET/LDSMAX/LDSMIN/LDUMAX/LDUMIN/SWP (8/16/32/64) & CAS/CASAL
        if ((insn & 0x3F200C00u) == 0x38200000u) {
            const uint32_t opc = (insn >> 12) & 0xFu;
            if (opc <= 8u) {
                const uint32_t sz = (insn >> 30) & 3u;
                const bool is64 = (sz == 3u);
                const uint32_t rs = (insn >> 16) & 31u;
                const uint32_t rn = (insn >> 5) & 31u;
                const uint32_t rt = insn & 31u;
                cx.LoadGuestReg(RCX, rn, true, true);
                cx.LoadGuestReg(R8, rs, is64);
                if (opc == 1) e.Not(R8, is64); // LDCLR: old & ~rs
                if (sz == 3) e.LoadIndexed64(RAX, R15, RCX, 0);
                else if (sz == 2) e.LoadIndexed32(RAX, R15, RCX, 0);
                else if (sz == 1) e.LoadIndexed16Zx(RAX, R15, RCX, 0);
                else e.LoadIndexed8Zx(RAX, R15, RCX, 0);
                const size_t retry = e.Size();
                if (opc == 8) {
                    e.Mov(RDX, R8, is64); // SWP
                } else if (opc <= 3) {
                    e.Mov(RDX, RAX, is64);
                    if (opc == 0) e.Add(RDX, R8, is64);      // LDADD
                    else if (opc == 1) e.And(RDX, R8, is64); // LDCLR
                    else if (opc == 2) e.Xor(RDX, R8, is64); // LDEOR
                    else e.Or(RDX, R8, is64);                // LDSET
                } else {
                    // LDSMAX (4), LDSMIN (5), LDUMAX (6), LDUMIN (7)
                    const bool is_signed = (opc == 4u || opc == 5u);
                    const Cc pick_rs = (opc == 4u) ? CC_L : (opc == 5u) ? CC_G : (opc == 6u) ? CC_B : CC_A;
                    if (sz == 0) {
                        if (is_signed) {
                            e.Movsx8To64(RDX, RAX);
                            e.Movsx8To64(R10, R8);
                        } else {
                            e.Movzx8To32(RDX, RAX);
                            e.Movzx8To32(R10, R8);
                        }
                        e.Cmp(RDX, R10, is_signed);
                        e.Cmovcc(pick_rs, RDX, R10, is_signed);
                    } else if (sz == 1) {
                        if (is_signed) {
                            e.Movsx16To64(RDX, RAX);
                            e.Movsx16To64(R10, R8);
                        } else {
                            e.Movzx16To32(RDX, RAX);
                            e.Movzx16To32(R10, R8);
                        }
                        e.Cmp(RDX, R10, is_signed);
                        e.Cmovcc(pick_rs, RDX, R10, is_signed);
                    } else {
                        e.Mov(RDX, RAX, is64);
                        e.Cmp(RAX, R8, is64);
                        e.Cmovcc(pick_rs, RDX, R8, is64);
                    }
                }
                if (sz == 0) e.LockCmpxchgIndexed8(R15, RCX, RDX);
                else if (sz == 1) e.LockCmpxchgIndexed16(R15, RCX, RDX);
                else e.LockCmpxchgIndexed(R15, RCX, RDX, is64);
                const size_t j_retry = e.JccRel32Placeholder(CC_NE);
                e.PatchRel32(j_retry, retry);
                if (sz == 0) e.Movzx8To32(RAX, RAX);
                else if (sz == 1) e.Movzx16To32(RAX, RAX);
                cx.StoreGuestReg(rt, RAX, is64);
                EmitMarkDirtyPage(e, track_dirty, RCX, 0, 1u << sz);
                return InsnEmitStatus::Continue;
            }
        }
        // CAS(B/H/W/X)(A)(L): [31:30]=size(0=8,1=16,2=32,3=64), [29:23]=0010001, [21]=1, [14:10]=11111
        if ((insn & 0x3FA07C00u) == 0x08A07C00u) {
            const uint32_t sz = (insn >> 30) & 3u;
            const bool is64 = (sz == 3u);
            const uint32_t rs = (insn >> 16) & 31u;
            const uint32_t rn = (insn >> 5) & 31u;
            const uint32_t rt = insn & 31u;
            cx.LoadGuestReg(RCX, rn, true, true);
            cx.LoadGuestReg(RAX, rs, is64);
            cx.LoadGuestReg(RDX, rt, is64);
            if (sz == 0) {
                e.LockCmpxchgIndexed8(R15, RCX, RDX);
                e.Movzx8To32(RAX, RAX);
            } else if (sz == 1) {
                e.LockCmpxchgIndexed16(R15, RCX, RDX);
                e.Movzx16To32(RAX, RAX);
            } else {
                e.LockCmpxchgIndexed(R15, RCX, RDX, is64);
            }
            cx.StoreGuestReg(rs, RAX, is64);
            if (track_dirty != 0u) {
                // LockCmpxchg sets ZF=1 iff memory was written; StoreGuestReg/Movzx preserve ZF.
                const size_t j_nodirty = e.JccRel32Placeholder(CC_NE);
                EmitMarkDirtyPage(e, track_dirty, RCX, 0, 1u << sz);
                e.PatchRel32(j_nodirty, e.Size());
            }
            return InsnEmitStatus::Continue;
        }
        // CASP(A)(L) (32-bit / 64-bit pair): [31]=0, [30]=sz(0=32-bit pair, 1=64-bit pair),
        // [29:23]=0010000, [21]=1, [14:10]=11111
        if ((insn & 0xBFA07C00u) == 0x08207C00u) {
            const bool is64 = ((insn >> 30) & 1u) != 0;
            const uint32_t rs = (insn >> 16) & 31u;
            const uint32_t rs2 = (rs + 1u) & 31u;
            const uint32_t rn = (insn >> 5) & 31u;
            const uint32_t rt = insn & 31u;
            const uint32_t rt2 = (rt + 1u) & 31u;
            cx.LoadGuestReg(R8, rn, true, true);
            if (is64) {
                cx.LoadGuestReg(RAX, rs, true);
                cx.LoadGuestReg(RDX, rs2, true);
                cx.LoadGuestReg(R10, rt, true);
                cx.LoadGuestReg(RCX, rt2, true);
                e.Push(RBX);
                e.Mov(RBX, R10, true);
                e.LockCmpxchg16bIndexed(R15, R8);
                e.Pop(RBX);
                cx.StoreGuestReg(rs, RAX, true);
                cx.StoreGuestReg(rs2, RDX, true);
            } else {
                cx.LoadGuestReg(RAX, rs, false);
                cx.LoadGuestReg(RCX, rs2, false);
                e.ShlImm(RCX, 32, true);
                e.Or(RAX, RCX, true);
                cx.LoadGuestReg(RDX, rt, false);
                cx.LoadGuestReg(RCX, rt2, false);
                e.ShlImm(RCX, 32, true);
                e.Or(RDX, RCX, true);
                e.LockCmpxchgIndexed(R15, R8, RDX, true);
                e.Mov(RDX, RAX, true);
                e.ShrImm(RDX, 32, true);
                cx.StoreGuestReg(rs, RAX, false);
                cx.StoreGuestReg(rs2, RDX, false);
            }
            EmitMarkDirtyPage(e, track_dirty, R8, 0, is64 ? 16u : 8u, RAX, RDX);
            return InsnEmitStatus::Continue;
        }


    return InsnEmitStatus::NotHandled;
}

} // namespace mariachii::cpu
