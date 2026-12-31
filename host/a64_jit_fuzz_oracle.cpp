// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only


#include "a64_jit_fuzz_internal.h"

namespace mariachii::a64_fuzz {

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


} // namespace mariachii::a64_fuzz
