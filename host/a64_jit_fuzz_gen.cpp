// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only


#include "a64_jit_fuzz_internal.h"

namespace mariachii::a64_fuzz {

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


} // namespace mariachii::a64_fuzz
