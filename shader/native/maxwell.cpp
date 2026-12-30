// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "shader/native/maxwell.h"

#include "shader/descriptor_plan.h"
#include "shader/native/module.h"

#include <algorithm>
#include <array>
#include <bit>
#include <bitset>
#include <cstdio>
#include <cstring>
#include <limits>
#include <span>
#include <unordered_map>
#include <vector>

namespace mariachii::shader::native {
namespace {

using Builtin = spv::BuiltIn;
using Dim = spv::Dim;
using ImageOp = spv::ImageOperandsMask;

// -----------------------------------------------------------------------------
// SM53 (64-bit Maxwell) instruction decoder & stream layout
// -----------------------------------------------------------------------------
struct Insn53 {
    uint64_t raw = 0;

    template <unsigned pos, unsigned length>
    constexpr uint32_t U() const {
        static_assert(length > 0 && length <= 32 && pos + length <= 64);
        if constexpr (length == 32) return static_cast<uint32_t>(raw >> pos);
        return static_cast<uint32_t>((raw >> pos) & ((1ull << length) - 1ull));
    }
    template <unsigned pos, unsigned length>
    constexpr int32_t I() const {
        const uint32_t v = U<pos, length>();
        if constexpr (length == 32) return static_cast<int32_t>(v);
        const uint32_t shift = 32u - length;
        return static_cast<int32_t>(v << shift) >> shift;
    }
    template <unsigned pos>
    constexpr bool Bit() const {
        return ((raw >> pos) & 1ull) != 0;
    }

    uint32_t Guard() const { return U<16, 4>(); }
    uint32_t D() const { return U<0, 8>(); }
    uint32_t A() const { return U<8, 8>(); }
    uint32_t Reg20() const { return U<20, 8>(); }
    uint32_t Reg39() const { return U<39, 8>(); }
    uint32_t CbufBank() const { return U<34, 5>(); }
    uint32_t CbufOffset() const { return U<20, 14>() * 4u; }
    uint32_t FlowTest() const { return U<0, 5>(); }
    bool BranchAlways() const { return Guard() == 7u && FlowTest() == 15u; }
    bool BranchNever() const { return Guard() == 15u || FlowTest() == 0u; }
};

enum class Op53 : uint16_t {
    Invalid,
    NOP,
    // Control flow
    BRA, BRX, JMP, JMX, CAL, JCAL, PRET, RET, EXIT, PEXIT, KIL,
    SSY, SYNC, PBK, BRK, PCNT, CONT, PLONGJMP, LONGJMP, BPT,
    // Move / select / system / pred
    MOV_reg, MOV_cbuf, MOV_imm, MOV32I,
    SEL_reg, SEL_cbuf, SEL_imm,
    S2R, CS2R, P2R_imm, P2R_reg, P2R_cbuf, R2P_reg, R2P_cbuf, R2P_imm,
    PSET, PSETP, CSET, CSETP,
    // Float32
    FADD_reg, FADD_cbuf, FADD_imm, FADD32I,
    FMUL_reg, FMUL_cbuf, FMUL_imm, FMUL32I,
    FFMA_reg, FFMA_rc, FFMA_cr, FFMA_imm, FFMA32I,
    FMNMX_reg, FMNMX_cbuf, FMNMX_imm,
    FSET_reg, FSET_cbuf, FSET_imm,
    FSETP_reg, FSETP_cbuf, FSETP_imm,
    FCMP_reg, FCMP_rc, FCMP_cr, FCMP_imm,
    MUFU, RRO_reg, RRO_cbuf, RRO_imm, FSWZADD,
    // Float16x2
    HADD2_reg, HADD2_cbuf, HADD2_imm, HADD2_32I,
    HMUL2_reg, HMUL2_cbuf, HMUL2_imm, HMUL2_32I,
    HFMA2_reg, HFMA2_rc, HFMA2_cr, HFMA2_imm, HFMA2_32I,
    HSET2_reg, HSET2_cbuf, HSET2_imm,
    HSETP2_reg, HSETP2_cbuf, HSETP2_imm,
    // Float64
    DADD_reg, DADD_cbuf, DADD_imm,
    DMUL_reg, DMUL_cbuf, DMUL_imm,
    DFMA_reg, DFMA_rc, DFMA_cr, DFMA_imm,
    DMNMX_reg, DMNMX_cbuf, DMNMX_imm,
    DSET_reg, DSET_cbuf, DSET_imm,
    DSETP_reg, DSETP_cbuf, DSETP_imm,
    // Conversions
    F2F_reg, F2F_cbuf, F2F_imm,
    F2I_reg, F2I_cbuf, F2I_imm,
    I2F_reg, I2F_cbuf, I2F_imm,
    I2I_reg, I2I_cbuf, I2I_imm,
    // Integer / logic / shift / bitfield / video
    IADD_reg, IADD_cbuf, IADD_imm, IADD32I,
    IADD3_reg, IADD3_cbuf, IADD3_imm,
    ISCADD_reg, ISCADD_cbuf, ISCADD_imm, ISCADD32I,
    XMAD_reg, XMAD_rc, XMAD_cr, XMAD_imm,
    IMNMX_reg, IMNMX_cbuf, IMNMX_imm,
    ISET_reg, ISET_cbuf, ISET_imm,
    ISETP_reg, ISETP_cbuf, ISETP_imm,
    ICMP_reg, ICMP_rc, ICMP_cr, ICMP_imm,
    LEA_lo_reg, LEA_lo_cbuf, LEA_lo_imm, LEA_hi_reg, LEA_hi_cbuf,
    LOP_reg, LOP_cbuf, LOP_imm, LOP32I,
    LOP3_reg, LOP3_cbuf, LOP3_imm,
    SHL_reg, SHL_cbuf, SHL_imm,
    SHR_reg, SHR_cbuf, SHR_imm,
    SHF_l_reg, SHF_l_imm, SHF_r_reg, SHF_r_imm,
    BFE_reg, BFE_cbuf, BFE_imm,
    BFI_reg, BFI_rc, BFI_cr, BFI_imm,
    FLO_reg, FLO_cbuf, FLO_imm,
    POPC_reg, POPC_cbuf, POPC_imm,
    PRMT_reg, PRMT_rc, PRMT_cr, PRMT_imm,
    VMAD, VMNMX, VSETP,
    // Attributes / GS / Fragment
    AL2P, ALD, AST, IPA, ISBERD, OUT_reg, OUT_cbuf, OUT_imm, PIXLD,
    // Memory / Atomics
    LDC, LDG, STG, LDL, STL, LDS, STS,
    ATOM, ATOM_cas, ATOMS, ATOMS_cas, RED,
    // Texture / Surface
    TEX, TEX_b, TEXS, TLD, TLD_b, TLDS, TLD4, TLD4_b, TLD4S,
    TXD, TXD_b, TXQ, TXQ_b, TMML, TMML_b,
    SULD, SUST, SUATOM, SURED,
    // Warp / Barriers
    SHFL, VOTE, VOTE_vtg, BAR, MEMBAR, DEPBAR, RAM, SAM,
};

struct Pattern53 {
    uint64_t mask;
    uint64_t value;
    Op53 op;
};

consteval Pattern53 Pat(Op53 op, const char* bits) {
    uint64_t mask = 0, value = 0, bit = 1ull << 63;
    for (size_t i = 0; bits[i] != '\0'; ++i) {
        if (bits[i] == '0') {
            mask |= bit;
            bit >>= 1;
        } else if (bits[i] == '1') {
            mask |= bit;
            value |= bit;
            bit >>= 1;
        } else if (bits[i] == '-') {
            bit >>= 1;
        }
    }
    return {mask, value, op};
}

constexpr Pattern53 kOpTable[] = {
    Pat(Op53::AL2P, "1110 1111 1010 0---"),
    Pat(Op53::ALD, "1110 1111 1101 1---"),
    Pat(Op53::AST, "1110 1111 1111 0---"),
    Pat(Op53::BAR, "1111 0000 1010 1---"),
    Pat(Op53::BFE_cbuf, "0100 1100 0000 0---"),
    Pat(Op53::BFE_reg, "0101 1100 0000 0---"),
    Pat(Op53::BFI_cr, "0100 1011 1111 0---"),
    Pat(Op53::BFI_rc, "0101 0011 1111 0---"),
    Pat(Op53::BFI_reg, "0101 1011 1111 0---"),
    Pat(Op53::CS2R, "0101 0000 1100 1---"),
    Pat(Op53::CSET, "0101 0000 1001 1---"),
    Pat(Op53::CSETP, "0101 0000 1010 0---"),
    Pat(Op53::DADD_cbuf, "0100 1100 0111 0---"),
    Pat(Op53::DADD_reg, "0101 1100 0111 0---"),
    Pat(Op53::DEPBAR, "1111 0000 1111 0---"),
    Pat(Op53::DMNMX_cbuf, "0100 1100 0101 0---"),
    Pat(Op53::DMNMX_reg, "0101 1100 0101 0---"),
    Pat(Op53::DMUL_cbuf, "0100 1100 1000 0---"),
    Pat(Op53::DMUL_reg, "0101 1100 1000 0---"),
    Pat(Op53::F2F_cbuf, "0100 1100 1010 1---"),
    Pat(Op53::F2F_reg, "0101 1100 1010 1---"),
    Pat(Op53::F2I_cbuf, "0100 1100 1011 0---"),
    Pat(Op53::F2I_reg, "0101 1100 1011 0---"),
    Pat(Op53::FADD_cbuf, "0100 1100 0101 1---"),
    Pat(Op53::FADD_reg, "0101 1100 0101 1---"),
    Pat(Op53::FLO_cbuf, "0100 1100 0011 0---"),
    Pat(Op53::FLO_reg, "0101 1100 0011 0---"),
    Pat(Op53::FMNMX_cbuf, "0100 1100 0110 0---"),
    Pat(Op53::FMNMX_reg, "0101 1100 0110 0---"),
    Pat(Op53::FMUL_cbuf, "0100 1100 0110 1---"),
    Pat(Op53::FMUL_reg, "0101 1100 0110 1---"),
    Pat(Op53::FSWZADD, "0101 0000 1111 1---"),
    Pat(Op53::HADD2_reg, "0101 1101 0001 0---"),
    Pat(Op53::HFMA2_reg, "0101 1101 0000 0---"),
    Pat(Op53::HMUL2_reg, "0101 1101 0000 1---"),
    Pat(Op53::HSET2_reg, "0101 1101 0001 1---"),
    Pat(Op53::HSETP2_reg, "0101 1101 0010 0---"),
    Pat(Op53::I2F_cbuf, "0100 1100 1011 1---"),
    Pat(Op53::I2F_reg, "0101 1100 1011 1---"),
    Pat(Op53::I2I_cbuf, "0100 1100 1110 0---"),
    Pat(Op53::I2I_reg, "0101 1100 1110 0---"),
    Pat(Op53::IADD_cbuf, "0100 1100 0001 0---"),
    Pat(Op53::IADD_reg, "0101 1100 0001 0---"),
    Pat(Op53::IMNMX_cbuf, "0100 1100 0010 0---"),
    Pat(Op53::IMNMX_reg, "0101 1100 0010 0---"),
    Pat(Op53::ISBERD, "1110 1111 1101 0---"),
    Pat(Op53::ISCADD_cbuf, "0100 1100 0001 1---"),
    Pat(Op53::ISCADD_reg, "0101 1100 0001 1---"),
    Pat(Op53::LDC, "1110 1111 1001 0---"),
    Pat(Op53::LDG, "1110 1110 1101 0---"),
    Pat(Op53::LDL, "1110 1111 0100 0---"),
    Pat(Op53::LDS, "1110 1111 0100 1---"),
    Pat(Op53::LEA_hi_reg, "0101 1011 1101 1---"),
    Pat(Op53::LEA_lo_reg, "0101 1011 1101 0---"),
    Pat(Op53::LOP3_reg, "0101 1011 1110 0---"),
    Pat(Op53::LOP_cbuf, "0100 1100 0100 0---"),
    Pat(Op53::LOP_reg, "0101 1100 0100 0---"),
    Pat(Op53::MEMBAR, "1110 1111 1001 1---"),
    Pat(Op53::MOV_cbuf, "0100 1100 1001 1---"),
    Pat(Op53::MOV_reg, "0101 1100 1001 1---"),
    Pat(Op53::MUFU, "0101 0000 1000 0---"),
    Pat(Op53::NOP, "0101 0000 1011 0---"),
    Pat(Op53::OUT_cbuf, "1110 1011 1110 0---"),
    Pat(Op53::OUT_reg, "1111 1011 1110 0---"),
    Pat(Op53::P2R_cbuf, "0100 1100 1110 1---"),
    Pat(Op53::P2R_imm, "0011 1000 1110 1---"),
    Pat(Op53::P2R_reg, "0101 1100 1110 1---"),
    Pat(Op53::PIXLD, "1110 1111 1110 1---"),
    Pat(Op53::POPC_cbuf, "0100 1100 0000 1---"),
    Pat(Op53::POPC_reg, "0101 1100 0000 1---"),
    Pat(Op53::PSET, "0101 0000 1000 1---"),
    Pat(Op53::PSETP, "0101 0000 1001 0---"),
    Pat(Op53::R2P_cbuf, "0100 1100 1111 0---"),
    Pat(Op53::R2P_reg, "0101 1100 1111 0---"),
    Pat(Op53::RED, "1110 1011 1111 1---"),
    Pat(Op53::RRO_cbuf, "0100 1100 1001 0---"),
    Pat(Op53::RRO_reg, "0101 1100 1001 0---"),
    Pat(Op53::S2R, "1111 0000 1100 1---"),
    Pat(Op53::SEL_cbuf, "0100 1100 1010 0---"),
    Pat(Op53::SEL_reg, "0101 1100 1010 0---"),
    Pat(Op53::SHFL, "1110 1111 0001 0---"),
    Pat(Op53::SHF_l_reg, "0101 1011 1111 1---"),
    Pat(Op53::SHF_r_reg, "0101 1100 1111 1---"),
    Pat(Op53::SHL_cbuf, "0100 1100 0100 1---"),
    Pat(Op53::SHL_reg, "0101 1100 0100 1---"),
    Pat(Op53::SHR_cbuf, "0100 1100 0010 1---"),
    Pat(Op53::SHR_reg, "0101 1100 0010 1---"),
    Pat(Op53::STG, "1110 1110 1101 1---"),
    Pat(Op53::STL, "1110 1111 0101 0---"),
    Pat(Op53::STS, "1110 1111 0101 1---"),
    Pat(Op53::SYNC, "1111 0000 1111 1---"),
    Pat(Op53::TMML, "1101 1111 0101 1---"),
    Pat(Op53::TMML_b, "1101 1111 0110 0---"),
    Pat(Op53::TXQ, "1101 1111 0100 1---"),
    Pat(Op53::TXQ_b, "1101 1111 0101 0---"),
    Pat(Op53::VOTE, "0101 0000 1101 1---"),
    Pat(Op53::VOTE_vtg, "0101 0000 1110 0---"),
    Pat(Op53::VSETP, "0101 0000 1111 0---"),
    Pat(Op53::ATOM_cas, "1110 1110 1111 ----"),
    Pat(Op53::BFE_imm, "0011 100- 0000 0---"),
    Pat(Op53::BFI_imm, "0011 011- 1111 0---"),
    Pat(Op53::BPT, "1110 0011 1010 ----"),
    Pat(Op53::BRA, "1110 0010 0100 ----"),
    Pat(Op53::BRK, "1110 0011 0100 ----"),
    Pat(Op53::BRX, "1110 0010 0101 ----"),
    Pat(Op53::CAL, "1110 0010 0110 ----"),
    Pat(Op53::CONT, "1110 0011 0101 ----"),
    Pat(Op53::DADD_imm, "0011 100- 0111 0---"),
    Pat(Op53::DFMA_cr, "0100 1011 0111 ----"),
    Pat(Op53::DFMA_rc, "0101 0011 0111 ----"),
    Pat(Op53::DFMA_reg, "0101 1011 0111 ----"),
    Pat(Op53::DMNMX_imm, "0011 100- 0101 0---"),
    Pat(Op53::DMUL_imm, "0011 100- 1000 0---"),
    Pat(Op53::DSETP_cbuf, "0100 1011 1000 ----"),
    Pat(Op53::DSETP_reg, "0101 1011 1000 ----"),
    Pat(Op53::EXIT, "1110 0011 0000 ----"),
    Pat(Op53::F2F_imm, "0011 100- 1010 1---"),
    Pat(Op53::F2I_imm, "0011 100- 1011 0---"),
    Pat(Op53::FADD_imm, "0011 100- 0101 1---"),
    Pat(Op53::FCMP_cr, "0100 1011 1010 ----"),
    Pat(Op53::FCMP_rc, "0101 0011 1010 ----"),
    Pat(Op53::FCMP_reg, "0101 1011 1010 ----"),
    Pat(Op53::FLO_imm, "0011 100- 0011 0---"),
    Pat(Op53::FMNMX_imm, "0011 100- 0110 0---"),
    Pat(Op53::FMUL_imm, "0011 100- 0110 1---"),
    Pat(Op53::FSETP_cbuf, "0100 1011 1011 ----"),
    Pat(Op53::FSETP_reg, "0101 1011 1011 ----"),
    Pat(Op53::I2F_imm, "0011 100- 1011 1---"),
    Pat(Op53::I2I_imm, "0011 100- 1110 0---"),
    Pat(Op53::IADD3_cbuf, "0100 1100 1100 ----"),
    Pat(Op53::IADD3_reg, "0101 1100 1100 ----"),
    Pat(Op53::IADD_imm, "0011 100- 0001 0---"),
    Pat(Op53::ICMP_cr, "0100 1011 0100 ----"),
    Pat(Op53::ICMP_rc, "0101 0011 0100 ----"),
    Pat(Op53::ICMP_reg, "0101 1011 0100 ----"),
    Pat(Op53::IMNMX_imm, "0011 100- 0010 0---"),
    Pat(Op53::ISCADD_imm, "0011 100- 0001 1---"),
    Pat(Op53::ISETP_cbuf, "0100 1011 0110 ----"),
    Pat(Op53::ISETP_reg, "0101 1011 0110 ----"),
    Pat(Op53::ISET_cbuf, "0100 1011 0101 ----"),
    Pat(Op53::ISET_reg, "0101 1011 0101 ----"),
    Pat(Op53::JCAL, "1110 0010 0010 ----"),
    Pat(Op53::JMP, "1110 0010 0001 ----"),
    Pat(Op53::JMX, "1110 0010 0000 ----"),
    Pat(Op53::KIL, "1110 0011 0011 ----"),
    Pat(Op53::LEA_lo_cbuf, "0100 1011 1101 ----"),
    Pat(Op53::LEA_lo_imm, "0011 011- 1101 0---"),
    Pat(Op53::LONGJMP, "1110 0011 0001 ----"),
    Pat(Op53::LOP_imm, "0011 100- 0100 0---"),
    Pat(Op53::MOV32I, "0000 0001 0000 ----"),
    Pat(Op53::MOV_imm, "0011 100- 1001 1---"),
    Pat(Op53::OUT_imm, "1111 011- 1110 0---"),
    Pat(Op53::PBK, "1110 0010 1010 ----"),
    Pat(Op53::PCNT, "1110 0010 1011 ----"),
    Pat(Op53::PEXIT, "1110 0010 0011 ----"),
    Pat(Op53::PLONGJMP, "1110 0010 1000 ----"),
    Pat(Op53::POPC_imm, "0011 100- 0000 1---"),
    Pat(Op53::PRET, "1110 0010 0111 ----"),
    Pat(Op53::PRMT_cr, "0100 1011 1100 ----"),
    Pat(Op53::PRMT_rc, "0101 0011 1100 ----"),
    Pat(Op53::PRMT_reg, "0101 1011 1100 ----"),
    Pat(Op53::R2P_imm, "0011 100- 1111 0---"),
    Pat(Op53::RAM, "1110 0011 1000 ----"),
    Pat(Op53::RET, "1110 0011 0010 ----"),
    Pat(Op53::RRO_imm, "0011 100- 1001 0---"),
    Pat(Op53::SAM, "1110 0011 0111 ----"),
    Pat(Op53::SEL_imm, "0011 100- 1010 0---"),
    Pat(Op53::SHF_l_imm, "0011 011- 1111 1---"),
    Pat(Op53::SHF_r_imm, "0011 100- 1111 1---"),
    Pat(Op53::SHL_imm, "0011 100- 0100 1---"),
    Pat(Op53::SHR_imm, "0011 100- 0010 1---"),
    Pat(Op53::SSY, "1110 0010 1001 ----"),
    Pat(Op53::DFMA_imm, "0011 011- 0111 ----"),
    Pat(Op53::DSETP_imm, "0011 011- 1000 ----"),
    Pat(Op53::FCMP_imm, "0011 011- 1010 ----"),
    Pat(Op53::FSETP_imm, "0011 011- 1011 ----"),
    Pat(Op53::IADD3_imm, "0011 100- 1100 ----"),
    Pat(Op53::ICMP_imm, "0011 011- 0100 ----"),
    Pat(Op53::ISETP_imm, "0011 011- 0110 ----"),
    Pat(Op53::ISET_imm, "0011 011- 0101 ----"),
    Pat(Op53::PRMT_imm, "0011 011- 1100 ----"),
    Pat(Op53::SULD, "1110 1011 000- ----"),
    Pat(Op53::SURED, "1110 1011 010- ----"),
    Pat(Op53::SUST, "1110 1011 001- ----"),
    Pat(Op53::TEX_b, "1101 1110 10-- ----"),
    Pat(Op53::TLD4_b, "1101 1110 11-- ----"),
    Pat(Op53::TXD, "1101 1110 00-- ----"),
    Pat(Op53::TXD_b, "1101 1110 01-- ----"),
    Pat(Op53::XMAD_reg, "0101 1011 00-- ----"),
    Pat(Op53::DSET_cbuf, "0100 1001 0--- ----"),
    Pat(Op53::DSET_reg, "0101 1001 0--- ----"),
    Pat(Op53::FFMA_cr, "0100 1001 1--- ----"),
    Pat(Op53::FFMA_rc, "0101 0001 1--- ----"),
    Pat(Op53::FFMA_reg, "0101 1001 1--- ----"),
    Pat(Op53::SUATOM, "1110 1010 0--- ----"),
    Pat(Op53::XMAD_imm, "0011 011- 00-- ----"),
    Pat(Op53::XMAD_rc, "0101 0001 0--- ----"),
    Pat(Op53::ATOM, "1110 1101 ---- ----"),
    Pat(Op53::ATOMS, "1110 1100 ---- ----"),
    Pat(Op53::ATOMS_cas, "1110 1110 ---- ----"),
    Pat(Op53::DSET_imm, "0011 001- 0--- ----"),
    Pat(Op53::FFMA_imm, "0011 001- 1--- ----"),
    Pat(Op53::FMUL32I, "0001 1110 ---- ----"),
    Pat(Op53::FSET_cbuf, "0100 1000 ---- ----"),
    Pat(Op53::FSET_reg, "0101 1000 ---- ----"),
    Pat(Op53::HADD2_cbuf, "0111 101- 1--- ----"),
    Pat(Op53::HADD2_imm, "0111 101- 0--- ----"),
    Pat(Op53::HMUL2_cbuf, "0111 100- 1--- ----"),
    Pat(Op53::HMUL2_imm, "0111 100- 0--- ----"),
    Pat(Op53::HSET2_cbuf, "0111 110- 1--- ----"),
    Pat(Op53::HSET2_imm, "0111 110- 0--- ----"),
    Pat(Op53::HSETP2_cbuf, "0111 111- 1--- ----"),
    Pat(Op53::HSETP2_imm, "0111 111- 0--- ----"),
    Pat(Op53::IADD32I, "0001 110- ---- ----"),
    Pat(Op53::LOP3_cbuf, "0000 001- ---- ----"),
    Pat(Op53::XMAD_cr, "0100 111- ---- ----"),
    Pat(Op53::FADD32I, "0000 10-- ---- ----"),
    Pat(Op53::FFMA32I, "0000 11-- ---- ----"),
    Pat(Op53::FSET_imm, "0011 000- ---- ----"),
    Pat(Op53::HADD2_32I, "0010 110- ---- ----"),
    Pat(Op53::HFMA2_32I, "0010 100- ---- ----"),
    Pat(Op53::HMUL2_32I, "0010 101- ---- ----"),
    Pat(Op53::IPA, "1110 0000 ---- ----"),
    Pat(Op53::HFMA2_cr, "0111 0--- 1--- ----"),
    Pat(Op53::HFMA2_imm, "0111 0--- 0--- ----"),
    Pat(Op53::HFMA2_rc, "0110 0--- 1--- ----"),
    Pat(Op53::ISCADD32I, "0001 01-- ---- ----"),
    Pat(Op53::LEA_hi_cbuf, "0001 10-- ---- ----"),
    Pat(Op53::LOP32I, "0000 01-- ---- ----"),
    Pat(Op53::LOP3_imm, "0011 11-- ---- ----"),
    Pat(Op53::TEXS, "1101 -00- ---- ----"),
    Pat(Op53::TLD4, "1100 10-- ---- ----"),
    Pat(Op53::TLDS, "1101 -01- ---- ----"),
    Pat(Op53::TEX, "1100 0--- ---- ----"),
    Pat(Op53::TLD, "1101 1100 ---- ----"),
    Pat(Op53::TLD_b, "1101 1101 ---- ----"),
    Pat(Op53::TLD4S, "1101 1111 -0-- ----"),
    Pat(Op53::VMAD, "0101 1111 ---- ----"),
    Pat(Op53::VMNMX, "0011 101- ---- ----"),
};

Op53 Decode53(uint64_t raw) {
    for (const auto& p : kOpTable) {
        if ((raw & p.mask) == p.value) return p.op;
    }
    return Op53::Invalid;
}

constexpr uint32_t AlignPc53(uint32_t pc) {
    return (pc & 31u) == 0u ? pc + 8u : pc;
}

constexpr uint32_t StepPc53(uint32_t pc) {
    const uint32_t nxt = pc + 8u;
    return (nxt & 31u) == 0u ? nxt + 8u : nxt;
}

struct Value {
    static constexpr uint32_t None = UINT32_MAX;
    Id id = 0;
    uint32_t source = None;
    uint32_t secondary = None;
    Id condition = 0;
    constexpr bool Tagged() const { return source != None; }
    constexpr uint32_t Bank() const { return source >> 16; }
    constexpr uint32_t Offset() const { return source & 65535u; }
};

struct Resource {
    DescriptorBindingSpec spec{};
    Id var = 0, type = 0, wide_alias = 0, u16_alias = 0, u8_alias = 0;
    unsigned table_index = UINT32_MAX;
    bool is_read = false;
    bool is_atomic = false;
};

struct RegState {
    std::array<Value, 256> r{};
    std::array<Id, 8> p{};
    Id z = 0, s = 0, c = 0, o = 0;
};

enum class TokenKind : uint8_t { Ssy, Pbk, Pcnt, Pexit, Plongjmp, Pret };

struct CfgNode {
    enum class Kind : uint8_t {
        Fall,
        Branch,
        Jump,
        IndexedBranch,
        Exit,
        CondExit,
        Call,
        Ret,
    };
    uint32_t pc = 0;
    uint64_t raw = 0;
    Op53 op = Op53::Invalid;
    Kind kind = Kind::Fall;
    uint32_t target_pc = 0;
    uint32_t target_idx = UINT32_MAX;
    bool reachable = false;
};

// -----------------------------------------------------------------------------
// Clean-room SM53 -> SPIR-V 1.5 Translator
// -----------------------------------------------------------------------------
class MaxwellTranslator {
public:
    MaxwellTranslator(const CompileInput& input, const StageLink& link)
        : input_(input), link_(link), m(std::max<size_t>(input.program.size / 8u, 16u)) {
        bindings.reserve(16);
        guard = m.True;
        zero = K(0);
        one = K(1);
        regs.z = regs.s = regs.c = regs.o = m.False;
    }

    Switch2SpirvOutput RunGraphics();
    Switch2SpirvOutput RunCompute();

private:
    const CompileInput& input_;
    StageLink link_;
    Module m;
    Switch2SpirvOutput out;

    const uint8_t* code_ = nullptr;
    uint32_t code_size_ = 0;

    std::vector<CfgNode> nodes_;
    std::unordered_map<uint32_t, uint32_t> pc_to_idx_;
    struct SwitchInfo {
        uint32_t base_pc = 0;
        uint32_t stop_pc = 0;
        uint32_t stop_idx = UINT32_MAX;
        bool bounded = false;
        bool exits_only = false;
        std::vector<uint32_t> arm_pcs;
        std::vector<uint32_t> arm_idxs;
    };
    std::unordered_map<uint32_t, SwitchInfo> switches_;
    std::vector<uint32_t> latches_;
    std::vector<uint32_t> postdom_;
    std::vector<RegState> saved_;

    struct LoopContext { uint32_t end = 0; Id leave = 0; };
    struct ExitPath { Id label = 0; uint32_t target_idx = 0; RegState state; };
    LoopContext enclosing_{};
    std::vector<ExitPath> exits_;

    std::vector<Resource> bindings;
    struct Indirection { uint32_t parent; uint32_t offset; Id value; };
    std::vector<Indirection> indirect;
    static constexpr uint32_t Indirect = 0x80000000u;
    static constexpr uint32_t Table = 0x40000000u, Packed = 0x20000000u;
    static constexpr uint32_t Choice = 0x10000000u;
    static constexpr unsigned MaxArms = 64u;
    struct ChoiceNode { Id condition; uint32_t yes, no; };
    std::vector<ChoiceNode> base_choices;
    unsigned path_count = 0;

    struct ConstantRange { Id load; unsigned bank, end; uint32_t key; };
    struct DescriptorWord { Id load, low, high, extra, upper; uint32_t offset; };
    std::vector<DescriptorWord> descriptor_words;
    std::vector<ConstantRange> constant_ranges;
    struct LoadedWord { Id label, value; unsigned key; };
    std::array<LoadedWord, 128> uniform_words{};
    std::array<Id, 18> uniforms{};
    std::array<Id, 256> builtins{};
    struct HeapArray { Id type, var; };
    std::array<HeapArray, 21> heap{};

    struct {
        std::array<uint32_t, 20> header{};
        std::array<Id, 32> attributes{};
        std::array<Id, 128> interpolants{}, varying_out{};
        std::array<Id, 8> colors{};
        std::array<bool, 128> centroid{};
        struct Numerator { Id id, interpolated; bool centroid; };
        std::vector<Numerator> numerators;
        std::vector<std::pair<Id, bool>> inv_w, w;
        Id position = 0, frag_coord = 0, facing = 0, point = 0, point_coord = 0;
        Id depth = 0, samples = 0, layer = 0, viewport = 0, clips = 0;
        Id primitive = 0, layer_in = 0, helper = 0;
        Id position_in = 0, viewport_mask = 0, passthrough_layer = 0, passthrough_viewport = 0;
        Id tess_inner = 0, tess_outer = 0, tess_coord = 0, sample_id = 0, sample_mask = 0;
        std::array<Id, 120> patch_in{}, patch_out{};
        unsigned input_vertices = 0;
        bool passthrough = false;
        uint32_t clip_count = 0;
    } io;

    RegState regs{};
    struct Complement { Id source, result, label; };
    std::array<Complement, 8> complements{};
    Insn53 ins{};
    Op53 op_ = Op53::Invalid;
    uint32_t pc = 0;
    Id guard = 0, guard_key = 0, shared = 0, shared64 = 0, local = 0, zero = 0, one = 0;
    bool wide_shared = false;
    bool terminated = false;

    ProgramStage Stage() const { return input_.program.stage; }
    bool Failed() const { return out.error[0] != '\0'; }
    void Reject(const char* why) {
        if (!Failed()) {
            std::snprintf(out.error, sizeof(out.error), "maxwell: %s [op=%u @ +%x]",
                          why, unsigned(op_), pc);
        }
    }

    unsigned StageMask(ProgramStage stage) const {
        switch (stage) {
        case ProgramStage::Vertex:
        case ProgramStage::VertexA: return 1u;
        case ProgramStage::Fragment: return 2u;
        case ProgramStage::Geometry: return 8u;
        case ProgramStage::TessControl: return 16u;
        case ProgramStage::TessEvaluation: return 32u;
        default: return 4u;
        }
    }
    uint32_t TexCbufBank() const {
        return (input_.env && input_.env->has_tex_cb_slot) ? input_.env->tex_cb_slot : 2u;
    }

    // Helpers
    Id K(uint32_t v) { return m.Constant(v); }
    Id Inv(Id a) { return m.Unary(Op::OpLogicalNot, a); }
    Id Plus(Id a, Id b) { return m.Binary(Op::OpIAdd, a, b); }
    Id Minus(Id a, Id b) { return m.Binary(Op::OpISub, a, b); }
    Id Times(Id a, Id b) { return m.Binary(Op::OpIMul, a, b); }
    Id And(Id a, Id b) { return m.Binary(Op::OpBitwiseAnd, a, b); }
    Id Or(Id a, Id b) { return m.Binary(Op::OpBitwiseOr, a, b); }
    Id Xor(Id a, Id b) { return m.Binary(Op::OpBitwiseXor, a, b); }
    Id Shl(Id a, Id b) { return m.Binary(Op::OpShiftLeftLogical, a, b); }
    Id Shr(Id a, Id b) { return m.Binary(Op::OpShiftRightLogical, a, b); }
    Id Not(Id a) { return m.Unary(Op::OpNot, a); }
    Id Neg(Id a) { return Minus(zero, a); }
    Id ToU(Id a) { return m.Cast(m.U32, a); }
    Id ToI(Id a) { return m.Cast(m.S32, a); }
    Id ToF(Id a) { return m.Cast(m.F32, a); }
    Id Test(Id a) { return m.Compare(Op::OpINotEqual, a, zero); }
    Id Flag(Id a) { return m.Select(a, one, zero); }
    Id Pair(Id lo, Id hi) {
        return m.Cast(m.U64(), m.Expr(m.Vector(m.U32, 2), Op::OpCompositeConstruct, lo, hi));
    }
    Id Half(Id pair, uint32_t side) {
        return m.Extract(m.U32, m.Cast(m.Vector(m.U32, 2), pair), side);
    }
    Id VectorOf(Id type, const Id* values, unsigned n) {
        switch (n) {
        case 1: return values[0];
        case 2: return m.Expr(m.Vector(type, 2), Op::OpCompositeConstruct, values[0], values[1]);
        case 3: return m.Expr(m.Vector(type, 3), Op::OpCompositeConstruct, values[0], values[1], values[2]);
        case 4: return m.Expr(m.Vector(type, 4), Op::OpCompositeConstruct, values[0], values[1], values[2], values[3]);
        default: Reject("vector length"); return zero;
        }
    }

    // Registers & provenance
    Value Read(unsigned reg) {
        if (reg >= 255u) return {zero};
        auto v = regs.r[reg];
        if (v.condition && v.condition != guard_key) {
            if (v.condition == (guard_key ^ 0x80000000u)) return {v.id};
            if (v.Tagged() && v.secondary == Value::None) v.condition = 0;
            else return {v.id};
        }
        return v.id ? v : Value{zero};
    }

    uint32_t SelectBase(Id pred, Value a, Value b) {
        if (pred == m.True || a.source == b.source || b.id == zero || !b.id) return a.source;
        if (pred == m.False || a.id == zero || !a.id) return b.source;
        if (!a.Tagged() || !b.Tagged()) return Value::None;
        if ((a.source & Choice) && base_choices[a.source & ~Choice].condition == pred)
            a.source = base_choices[a.source & ~Choice].yes;
        if ((b.source & Choice) && base_choices[b.source & ~Choice].condition == pred)
            b.source = base_choices[b.source & ~Choice].no;
        if (a.source == b.source) return a.source;
        const uint32_t id = Choice | uint32_t(base_choices.size());
        base_choices.push_back({pred, a.source, b.source});
        return id;
    }

    void Write(unsigned reg, Value v) {
        if (reg >= 255u || guard == m.False) return;
        v.id = ToU(v.id);
        auto& slot = regs.r[reg];
        if (guard != m.True) {
            if (slot.Tagged() && v.Tagged() && slot.secondary == v.secondary &&
                (!slot.condition || slot.condition == (guard_key ^ 0x80000000u))) {
                v.source = SelectBase(guard, v, slot);
                v.condition = 0;
            } else if (!slot.id || slot.source != v.source || slot.secondary != v.secondary || slot.condition) {
                v.condition = guard_key;
            }
            v.id = m.Select(guard, v.id, slot.id ? slot.id : zero);
        }
        slot = v;
    }
    void Dest(Value v) { Write(ins.D(), v); }
    void Dest(Id id) { Dest(Value{id}); }

    Id Predicate(unsigned field) {
        const unsigned reg = field & 7u;
        Id value = reg == 7u ? m.True : regs.p[reg];
        if (!value) value = m.False;
        if (!(field & 8u)) return value;
        auto& entry = complements[reg];
        if (entry.source != value || entry.label != m.current) {
            entry = {value, Inv(value), m.current};
        }
        return entry.result;
    }
    void SetPred(unsigned reg, Id value) {
        if (reg >= 7u) return;
        auto& slot = regs.p[reg];
        slot = m.Select(guard, value, slot ? slot : m.False);
    }
    void SetCC(Id z, Id s, Id c, Id o) {
        regs.z = m.Select(guard, z, regs.z);
        regs.s = m.Select(guard, s, regs.s);
        regs.c = m.Select(guard, c, regs.c);
        regs.o = m.Select(guard, o, regs.o);
    }
    Id Combine(Id result, unsigned fn, Id rhs) {
        switch (fn) {
        case 0: return m.Binary(Op::OpLogicalAnd, result, rhs);
        case 1: return m.Binary(Op::OpLogicalOr, result, rhs);
        case 2: return m.Compare(Op::OpLogicalNotEqual, result, rhs);
        default: Reject("predicate combine"); return m.False;
        }
    }
    Id PredOp(Id val, unsigned op) {
        switch (op) {
        case 0: return m.False;
        case 1: return m.True;
        case 2: return m.Compare(Op::OpIEqual, val, zero);
        default: return Test(val);
        }
    }
    Id EvalFlowTest(unsigned test) {
        const Id z = regs.z ? regs.z : m.False;
        const Id s = regs.s ? regs.s : m.False;
        const Id c = regs.c ? regs.c : m.False;
        const Id o = regs.o ? regs.o : m.False;
        switch (test) {
        case 0: return m.False;                                                   // F
        case 1: return Combine(Combine(s, 0, Inv(z)), 2, o);                      // LT
        case 2: return Combine(Inv(s), 0, z);                                     // EQ
        case 3: return Combine(s, 2, Combine(z, 1, o));                           // LE
        case 4: return Combine(Combine(Inv(s), 2, o), 0, Inv(z));                 // GT
        case 5: return Inv(z);                                                    // NE
        case 6: return Inv(Combine(s, 2, o));                                     // GE
        case 7: return Combine(Inv(s), 1, Inv(z));                                // NUM
        case 8: return Combine(s, 1, z);                                          // NaN -> Wait: s && z!
        case 9: return Combine(s, 2, o);                                          // LTU
        case 10: return z;                                                        // EQU
        case 11: return Combine(Combine(s, 2, o), 1, z);                          // LEU
        case 12: return Combine(Inv(s), 2, Combine(z, 1, o));                     // GTU
        case 13: return Combine(s, 1, Inv(z));                                    // NEU
        case 14: return Combine(Combine(Inv(s), 1, z), 2, o);                     // GEU
        case 15: return m.True;                                                   // T
        case 16: return Inv(o);                                                   // OFF
        case 17: return Inv(c);                                                   // LO
        case 18: return Inv(s);                                                   // SFF
        case 19: return Combine(z, 1, Inv(c));                                    // LS
        case 20: return Combine(c, 0, Inv(z));                                    // HI
        case 21: return s;                                                        // SFT
        case 22: return c;                                                        // HS
        case 23: return o;                                                        // OFT
        case 28: return m.False;                                                  // FCSM_TR
        case 30: return Combine(s, 1, z);                                         // RLE
        case 31: return Combine(Inv(s), 0, Inv(z));                               // RGT
        default: Reject("flow test"); return m.False;
        }
    }

    // Wait: fix FlowTest case 8 (NaN = S && Z)! Let's keep a clean override wrapper below.
    Id EvalFlowTestExact(unsigned test) {
        if (test == 8u) {
            const Id z = regs.z ? regs.z : m.False;
            const Id s = regs.s ? regs.s : m.False;
            return Combine(s, 0, z);
        }
        return EvalFlowTest(test);
    }

    // Constant & immediate extraction
    Value Ubo(unsigned bank, unsigned offset, Id relative = 0);
    Value PackedCbuf();
    uint32_t Imm20Bits() const {
        const uint32_t v = ins.U<20, 19>();
        return ins.Bit<56>() ? static_cast<uint32_t>(-static_cast<int32_t>(1u << 19) + static_cast<int32_t>(v)) : v;
    }
    Id Imm20U() { return K(Imm20Bits()); }
    Id Imm20F() { return m.Real(std::bit_cast<float>((ins.Bit<56>() ? 0x80000000u : 0u) | (ins.U<20, 19>() << 12))); }
    Id Imm20D() {
        const uint64_t bits = (ins.Bit<56>() ? (1ull << 63) : 0ull) | (uint64_t(ins.U<20, 19>()) << 44);
        return m.Bits64(m.F64(), bits);
    }
    Id Imm32U() { return K(ins.U<20, 32>()); }
    Id Imm32F() { return m.Real(std::bit_cast<float>(ins.U<20, 32>())); }

    // CFG & Structurization
    bool BuildCfg();
    void Plan();
    Id BranchTest(const CfgNode& node);
    void Join(Id lhs, const RegState& a, Id rhs, const RegState& b, Id use_right = 0);
    bool EarlierArm(uint32_t at, uint32_t first, unsigned depth);
    uint32_t Selection(uint32_t at, uint32_t target, uint32_t end, unsigned depth);
    uint32_t IndexedBranch(uint32_t at, uint32_t end, unsigned depth);
    void Loop(uint32_t first, uint32_t last, unsigned depth);
    void Escape(uint32_t target_idx, const CfgNode& node);
    uint32_t Common(uint32_t x, uint32_t y) const;
    uint32_t CollectExits(size_t start, uint32_t end, unsigned depth);
    void ExitArms(Id address, std::span<const uint32_t> targets, uint32_t stop, unsigned depth);
    void Call(uint32_t at, unsigned depth);
    void Region(uint32_t first, uint32_t end, unsigned depth, bool loop_body = false);
    void Return(Id condition);
    void Epilogue();
    void Step(const CfgNode& node);

    // Resources & Memory
    Id StateId(Builtin kind, int component = -1);
    Id SystemRegister(unsigned index);
    Id GraphicsRegister(unsigned index);
    Id StorageWord(uint32_t key, Id address, bool written, int32_t relative, unsigned elem_bytes = 4,
                   bool is_atomic = false);
    bool has_device_barrier = false;
    uint32_t local_bytes_ = 0;
    Id Scratch(Storage space);
    Id RebaseLocalByte(Id byte, Id& in_bounds);
    Id ScratchWord(Storage space, Id var, Id byte, bool wide = false);
    uint32_t PackedBase(uint32_t source);
    uint32_t ConstantBase(Id index, unsigned bank, unsigned offset);
    Id SingleLiteral(Id id);
    uint32_t HandleProgram(Id target, uint32_t& anchor);
    void FinishResources();

    // Float / Half / Double / Int helpers
    Id Flush(Id v);
    Id ClampUnit(Id v);
    Id AbsNegF32(Id f, bool abs, bool neg) {
        if (!abs && !neg) return f;
        // On Fragment stage, emit native SPIR-V FAbs/OpFNegate so ACO folds them into
        // free RDNA operand modifiers (preserving vertex position bit-exactness and compute NaN semantics).
        if (Stage() == ProgramStage::Fragment) {
            if (m.Known(f)) {
                uint32_t imm = m.Bits(f);
                if (abs) imm &= 0x7fffffffu;
                if (neg) imm ^= 0x80000000u;
                return m.Literal(m.F32, imm);
            }
            const bool was_flushed = (m.Flushed(f) == f);
            if (abs) {
                f = m.Ext(m.F32, GLSLstd450FAbs, f);
                if (was_flushed) m.MarkFlushed(f, f);
            }
            if (neg) f = m.Unary(Op::OpFNegate, f);
            return f;
        }
        if (abs) f = ToF(And(ToU(f), K(0x7fffffffu)));
        if (neg) f = ToF(Xor(ToU(f), K(0x80000000u)));
        return f;
    }
    Id AbsNegF64(Id d, bool abs, bool neg) {
        const Id bits = m.Cast(m.U64(), d);
        const Id lo = Half(bits, 0);
        Id hi = Half(bits, 1);
        if (abs) hi = And(hi, K(0x7fffffffu));
        if (neg) hi = Xor(hi, K(0x80000000u));
        return m.Cast(m.F64(), Pair(lo, hi));
    }
    Id Ordered(Id a, Id b, unsigned cmp);
    Id HalfWord(Id bits, bool high);
    Id PackHalf(Id low, Id high, unsigned round);
    Id RoundIntegral(Id v, unsigned round);
    Id Directed(Id exact, unsigned round, Id tail = 0);
    Id DirectedSum(Id lhs, Id rhs, unsigned round);
    Id FromInteger(Id bits, bool sign, unsigned round);
    Id ToInteger(Id v, bool sign, unsigned width, unsigned round, bool nan_zero);

    // Stage I/O
    Id Varying(unsigned component, bool output, bool centroid = false, bool flat = false,
               unsigned qualifier_override = UINT32_MAX);
    Id AttributeWord(unsigned offset, Id vertex);
    Id ReadVertex(unsigned offset, Id vertex);
    void ExportWord(unsigned offset, Id bits);
    Id FragmentInput(unsigned addr, bool centroid, bool flat, Id* raw_out = nullptr);
    void ExportFragment();
    void ExportPosition();
    void GeometryModes();
    void PassThrough();
    void TessModes();
    void PatchAccess(unsigned offset, Id vertex, bool store, bool patch, bool output, unsigned index);
    void Feedback();
    void Discard();

    // Images & Textures
    Id HeapLookup(Id handle, Dim dim, bool array, bool ms, bool depth);
    Id BufferScalar(Value key);
    Id ImageHandle(Value descriptor, Dim dim, bool array, bool ms, bool storage, bool write,
                   bool depth = false, bool atomic = false, Id sampled_type = 0);

    // Instruction translators
    void ExecLdc();
    void ExecMemory(bool store, Storage space);
    void ExecAtom(bool work, bool cas, bool reduction);
    void ExecAldAst(bool store);
    void ExecIpa();
    void ExecIsberd();
    void ExecOut(Id stream);
    void ExecPixld();
    void ExecTexs();
    void ExecTlds();
    void ExecTld4s();
    void ExecTex(bool bindless);
    void ExecTld(bool bindless);
    void ExecTld4(bool bindless);
    void ExecTxd(bool bindless);
    void ExecTxq(bool bindless);
    void ExecTmml(bool bindless);
    void ExecSurface(bool store);
    void ExecSurfaceAtomic(bool reduction);
    void ExecFadd(Id src_b, bool sat, bool cc, bool ftz, unsigned round, bool abs_a, bool neg_a, bool abs_b, bool neg_b);
    void ExecFmul(Id src_b, unsigned fmz, unsigned round, unsigned scale, bool sat, bool cc, bool neg_b);
    void ExecFfma(Id src_b, Id src_c, bool neg_a, bool neg_b, bool neg_c, bool sat, bool cc, unsigned fmz, unsigned round);
    void ExecFmnmx(Id src_b);
    void ExecFset(Id src_b);
    void ExecFsetp(Id src_b);
    void ExecFcmp(Id src_a_bits, Id operand_f);
    void ExecMufu();
    void ExecFswzadd();
    void ExecHadd2(unsigned merge, bool ftz, bool sat, bool abs_a, bool neg_a, unsigned swiz_a,
                   bool abs_b, bool neg_b, unsigned swiz_b, Id src_b);
    void ExecHmul2(unsigned merge, bool sat, bool abs_a, bool neg_a, unsigned swiz_a,
                   bool abs_b, bool neg_b, unsigned swiz_b, Id src_b, unsigned prec);
    void ExecHfma2(unsigned merge, unsigned swiz_a, bool neg_b, bool neg_c, unsigned swiz_b,
                   unsigned swiz_c, Id src_b, Id src_c, bool sat, unsigned prec);
    void ExecHset2(Id src_b, bool bf, bool ftz, bool neg_b, bool abs_b, unsigned cmp, unsigned swiz_b);
    void ExecHsetp2(Id src_b, bool neg_b, bool abs_b, unsigned swiz_b, unsigned cmp, bool h_and);
    void ExecDadd(Id src_b);
    void ExecDmul(Id src_b);
    void ExecDfma(Id src_b, Id src_c);
    void ExecDmnmx(Id src_b);
    void ExecDset(Id src_b);
    void ExecDsetp(Id src_b);
    void ExecF2f(Id src_a, unsigned src_fmt, unsigned dst_fmt, bool abs, bool neg, bool ftz, bool sat, unsigned round_op);
    void ExecF2i(Id src_a, unsigned src_fmt);
    void ExecI2f(Id src, bool is64);
    void ExecI2i(Id src_a);
    void ExecIadd(Value op_b, bool neg_a, bool po, bool sat, bool x, bool cc);
    void ExecIadd3(Id op_a, Value op_b, Value op_c, unsigned shift);
    void ExecIscadd(Value op_b, bool cc, bool neg_a, bool neg_b, unsigned scale);
    void ExecXmad(Value src_b, Value src_c, unsigned sel_mode, bool half_b, bool psl, bool mrg, bool x);
    void ExecImnmx(Id op_b);
    void ExecIset(Id src_b);
    void ExecIsetp(Id op_b);
    void ExecIcmp(Id src_a, Id operand);
    void ExecLeaLo(Value base);
    void ExecLeaHi(Value base, Id off_hi, unsigned scale, bool neg, bool x);
    void ExecLop(Id op_b, bool x, bool cc, bool inv_a, bool inv_b, unsigned bit_op, int pred_op, unsigned dest_pred);
    void ExecLop3(Id op_b, Id op_c, unsigned lut, int pred_op, unsigned dest_pred);
    void ExecShl(Id shift);
    void ExecShr(Id shift);
    void ExecShf(Id shift, Id hi, bool right);
    void ExecBfe(Id src);
    void ExecBfi(Id src_a, Id base);
    void ExecFlo(Id src);
    void ExecPrmt(Id selector, Id src_c);
    void ExecShfl();
    void ExecVote();
    void ExecBar();
    void ExecMembar();
    void ExecVmad();
    void ExecVmnmx();
    void ExecVsetp();
};

// -----------------------------------------------------------------------------
// Constant buffer & handle tracking
// -----------------------------------------------------------------------------
Value MaxwellTranslator::Ubo(unsigned bank, unsigned offset, Id relative) {
    if ((Stage() == ProgramStage::Vertex || Stage() == ProgramStage::VertexA) &&
        input_.env && input_.env->has_hle_draw_params && (!relative || m.Known(relative))) {
        const uint32_t eff = (relative ? (offset + m.Bits(relative)) & 65535u : offset) & ~3u;
        if (bank == input_.env->hle_cb_bank) {
            if (input_.env->hle_bv_off != UINT32_MAX && eff == (input_.env->hle_bv_off & ~3u))
                return {StateId(Builtin::BaseVertex)};
            if (input_.env->hle_bi_off != UINT32_MAX && eff == (input_.env->hle_bi_off & ~3u))
                return {StateId(Builtin::BaseInstance)};
        }
    }
    if (bank >= uniforms.size() || offset >= 65536u) {
        Reject("constant range");
        return {zero};
    }
    auto& var = uniforms[bank];
    if (!var) {
        var = m.Variable(Storage::Uniform, m.Buffer(m.Vector(m.U32, 4), 4096, 16));
        Resource u{};
        u.var = var;
        u.spec.cbuf_index = bank;
        bindings.push_back(u);
    }
    const bool dynamic = relative && !m.Known(relative);
    if (!dynamic && relative) offset = (offset + m.Bits(relative)) & 65535u;

    const unsigned key = (bank << 16) | (offset & ~3u);
    auto& cached = uniform_words[((key >> 2) ^ (bank * 37u)) % uniform_words.size()];
    if (!dynamic && cached.value && cached.label == m.current && cached.key == key)
        return {cached.value, key};
    Id vector = K(offset >> 4), lane = K((offset >> 2) & 3u);
    if (dynamic) {
        const auto pos = And(Plus(K(offset), relative), K(65535u));
        vector = Shr(pos, K(4));
        lane = And(Shr(pos, K(2)), K(3));
    }
    const Id ptr = m.Access(Storage::Uniform, m.U32, var, zero, vector, lane);
    const Id load = m.Expr(m.U32, Op::OpLoad, ptr);
    constant_ranges.push_back({load, bank, dynamic ? 65536u : (offset & ~15u) + 16u,
                               dynamic ? Value::None : key});
    if (!dynamic) cached = {m.current, load, key};
    return {load, dynamic ? Value::None : key};
}

Value MaxwellTranslator::PackedCbuf() {
    const unsigned bank = ins.CbufBank();
    const unsigned off = ins.CbufOffset();
    const bool unaligned = (off & 4u) != 0;
    const Id lo = unaligned ? zero : Ubo(bank, off).id;
    const Id hi = Ubo(bank, (off & ~7u) | 4u).id;
    return {Pair(lo, hi)};
}

// -----------------------------------------------------------------------------
// CFG Construction & Structurization
// -----------------------------------------------------------------------------
bool MaxwellTranslator::BuildCfg() {
    if (code_size_ < 16u) {
        Reject("empty code");
        return false;
    }
    using Stack = std::vector<std::pair<TokenKind, uint32_t>>;
    struct Work { uint32_t pc; Stack stack; };

    std::unordered_map<uint32_t, CfgNode> node_map;
    std::vector<Work> work;
    work.push_back({8u, {}});

    while (!work.empty()) {
        auto [cur_pc, stk] = std::move(work.back());
        work.pop_back();
        cur_pc = AlignPc53(cur_pc);
        if (node_map.find(cur_pc) != node_map.end()) continue;
        if (cur_pc + 8u > code_size_) {
            pc = cur_pc;
            Reject("branch out of bounds");
            return false;
        }
        uint64_t raw = 0;
        std::memcpy(&raw, code_ + cur_pc, 8);
        const Insn53 in{raw};
        const Op53 decoded = Decode53(raw);
        if (decoded == Op53::Invalid) {
            pc = cur_pc;
            op_ = decoded;
            Reject("unknown SM53 instruction");
            return false;
        }
        CfgNode node{};
        node.pc = cur_pc;
        node.raw = raw;
        node.op = decoded;
        node.reachable = true;

        const uint32_t next_pc = StepPc53(cur_pc);
        auto rel_target = [&]() {
            return AlignPc53(static_cast<uint32_t>(int32_t(cur_pc + 8u) + in.I<20, 24>()));
        };
        auto abs_target = [&]() { return AlignPc53(in.U<20, 32>()); };
        auto pop_token = [&](TokenKind kind, uint32_t& tgt, Stack& out_stk) -> bool {
            for (size_t i = stk.size(); i-- > 0;) {
                if (stk[i].first == kind) {
                    tgt = stk[i].second;
                    out_stk = stk;
                    out_stk.erase(out_stk.begin() + ptrdiff_t(i), out_stk.end());
                    return true;
                }
            }
            return false;
        };

        switch (decoded) {
        case Op53::SSY:
        case Op53::PBK:
        case Op53::PCNT:
        case Op53::PEXIT:
        case Op53::PLONGJMP:
        case Op53::PRET: {
            const TokenKind tk =
                decoded == Op53::SSY ? TokenKind::Ssy :
                decoded == Op53::PBK ? TokenKind::Pbk :
                decoded == Op53::PCNT ? TokenKind::Pcnt :
                decoded == Op53::PEXIT ? TokenKind::Pexit :
                decoded == Op53::PLONGJMP ? TokenKind::Plongjmp : TokenKind::Pret;
            Stack nstk = stk;
            nstk.push_back({tk, rel_target()});
            node.kind = CfgNode::Kind::Fall;
            node.target_pc = next_pc;
            work.push_back({next_pc, std::move(nstk)});
            break;
        }
        case Op53::SYNC:
        case Op53::BRK:
        case Op53::CONT:
        case Op53::LONGJMP: {
            const TokenKind tk =
                decoded == Op53::SYNC ? TokenKind::Ssy :
                decoded == Op53::BRK ? TokenKind::Pbk :
                decoded == Op53::CONT ? TokenKind::Pcnt : TokenKind::Plongjmp;
            if (in.BranchNever()) {
                node.kind = CfgNode::Kind::Fall;
                node.target_pc = next_pc;
                work.push_back({next_pc, stk});
                break;
            }
            uint32_t tgt = 0;
            Stack nstk;
            if (!pop_token(tk, tgt, nstk)) {
                pc = cur_pc;
                Reject("missing reconvergence token");
                return false;
            }
            node.target_pc = tgt;
            if (in.BranchAlways()) {
                node.kind = CfgNode::Kind::Jump;
                work.push_back({tgt, std::move(nstk)});
            } else {
                node.kind = CfgNode::Kind::Branch;
                work.push_back({tgt, std::move(nstk)});
                work.push_back({next_pc, stk});
            }
            break;
        }
        case Op53::BRA:
        case Op53::JMP: {
            if (in.Bit<5>()) {
                pc = cur_pc;
                Reject("cbuf branch target");
                return false;
            }
            if (in.BranchNever()) {
                node.kind = CfgNode::Kind::Fall;
                node.target_pc = next_pc;
                work.push_back({next_pc, stk});
                break;
            }
            const uint32_t tgt = (decoded == Op53::JMP) ? abs_target() : rel_target();
            node.target_pc = tgt;
            if (in.BranchAlways()) {
                node.kind = CfgNode::Kind::Jump;
                work.push_back({tgt, stk});
            } else {
                node.kind = CfgNode::Kind::Branch;
                work.push_back({tgt, stk});
                work.push_back({next_pc, stk});
            }
            break;
        }
        case Op53::EXIT: {
            if (in.BranchNever()) {
                node.kind = CfgNode::Kind::Fall;
                node.target_pc = next_pc;
                work.push_back({next_pc, stk});
                break;
            }
            uint32_t tgt = 0;
            Stack nstk;
            if (pop_token(TokenKind::Pexit, tgt, nstk)) {
                node.target_pc = tgt;
                if (in.BranchAlways()) {
                    node.kind = CfgNode::Kind::Jump;
                    work.push_back({tgt, std::move(nstk)});
                } else {
                    node.kind = CfgNode::Kind::Branch;
                    work.push_back({tgt, std::move(nstk)});
                    work.push_back({next_pc, stk});
                }
                break;
            }
            if (in.BranchAlways()) {
                node.kind = CfgNode::Kind::Exit;
            } else {
                node.kind = CfgNode::Kind::CondExit;
                work.push_back({next_pc, stk});
            }
            break;
        }
        case Op53::BRX: {
            if (in.Bit<5>()) {
                pc = cur_pc;
                Reject("cbuf branch target");
                return false;
            }
            if (in.BranchNever()) {
                node.kind = CfgNode::Kind::Fall;
                node.target_pc = next_pc;
                work.push_back({next_pc, stk});
                break;
            }
            if (!in.BranchAlways()) {
                pc = cur_pc;
                Reject("conditional BRX");
                return false;
            }
            SwitchInfo sw{};
            sw.base_pc = static_cast<uint32_t>(int32_t(cur_pc + 8u) + in.I<20, 24>());
            auto add_arm = [&](uint32_t target) {
                target = AlignPc53(target);
                if (target <= cur_pc || target >= code_size_) return;
                if (sw.bounded && target > sw.stop_pc) return;
                if (std::find(sw.arm_pcs.begin(), sw.arm_pcs.end(), target) == sw.arm_pcs.end()) {
                    sw.arm_pcs.push_back(target);
                }
            };

            // Track innermost enclosing PBK/SSY token as potential reconvergence point.
            TokenKind stop_tok = TokenKind::Pbk;
            Stack stop_stk;
            bool have_tok = false;
            uint32_t tok_pc = 0;
            for (size_t i = stk.size(); i-- > 0;) {
                if (stk[i].first == TokenKind::Pbk || stk[i].first == TokenKind::Ssy) {
                    const uint32_t cand = AlignPc53(stk[i].second);
                    if (cand > cur_pc && cand <= code_size_) {
                        // Verify a matching BRK/SYNC actually appears within (cur_pc, cand).
                        const Op53 close_op = (stk[i].first == TokenKind::Pbk) ? Op53::BRK : Op53::SYNC;
                        bool saw_close = false;
                        for (uint32_t sp = next_pc; sp < cand && sp + 8u <= code_size_; sp = StepPc53(sp)) {
                            uint64_t sr = 0;
                            std::memcpy(&sr, code_ + sp, 8);
                            const Op53 sop = Decode53(sr);
                            if (sop == Op53::SSY || sop == Op53::PBK) {
                                const Insn53 sin{sr};
                                const uint32_t safter = AlignPc53(static_cast<uint32_t>(int32_t(sp + 8u) + sin.I<20, 24>()));
                                if (safter > sp && safter < cand) { sp = safter - 8u; continue; }
                            }
                            if (sop == close_op && Insn53{sr}.BranchAlways()) {
                                saw_close = true;
                                break;
                            }
                        }
                        if (saw_close) {
                            have_tok = true;
                            tok_pc = cand;
                            stop_tok = stk[i].first;
                            stop_stk = stk;
                            stop_stk.erase(stop_stk.begin() + ptrdiff_t(i), stop_stk.end());
                            break;
                        }
                    }
                }
            }
            if (have_tok) {
                sw.bounded = true;
                sw.stop_pc = tok_pc;
            }
            add_arm(next_pc);

            // Inspect optional compiler c[bank] jump table from preceding IMNMX/SHL/LDC pattern.
            uint32_t table_max_pc = 0;
            if (input_.env != nullptr) {
                const uint32_t brx_reg = in.A();
                const auto prev_pc = [&](uint32_t p) -> uint32_t {
                    if (p <= 8u) return 0u;
                    uint32_t q = p - 8u;
                    if ((q & 31u) == 0u) q = (q >= 8u) ? (q - 8u) : 0u;
                    return q;
                };
                uint32_t walk = prev_pc(cur_pc);
                bool found_ldc = false, found_shl = false, found_imnmx = false;
                uint32_t ldc_reg = 0, shl_reg = 0, cbank = 0, coff = 0, num_entries = 0;
                for (unsigned steps = 0; walk >= 8u && steps < 24u; ++steps, walk = prev_pc(walk)) {
                    uint64_t wr = 0;
                    std::memcpy(&wr, code_ + walk, 8);
                    const Insn53 win{wr};
                    const Op53 wop = Decode53(wr);
                    if (!found_ldc) {
                        if (wop == Op53::LDC && win.D() == brx_reg && win.U<48, 3>() == 4u && win.U<44, 2>() == 0u) {
                            cbank = win.U<36, 5>();
                            coff = static_cast<uint32_t>(win.I<20, 16>());
                            ldc_reg = win.A();
                            found_ldc = true;
                        }
                    } else if (!found_shl) {
                        if (wop == Op53::SHL_imm && win.D() == ldc_reg) {
                            shl_reg = win.A();
                            found_shl = true;
                        }
                    } else if (!found_imnmx) {
                        if (wop == Op53::IMNMX_imm && win.D() == shl_reg && !win.Bit<56>()) {
                            num_entries = win.U<20, 19>() + 1u;
                            found_imnmx = true;
                            break;
                        }
                    }
                }
                if (found_imnmx && cbank < 18u && num_entries > 0u && num_entries <= MaxArms) {
                    const unsigned env_stage = Stage() == ProgramStage::Fragment ? 1u :
                                               Stage() == ProgramStage::Geometry ? 2u :
                                               Stage() == ProgramStage::TessControl ? 3u :
                                               Stage() == ProgramStage::TessEvaluation ? 4u : 0u;
                    const uint8_t* cb_ptr = input_.env->cbuf_ptrs[env_stage][cbank];
                    const uint32_t cb_sz = input_.env->cbuf_sizes[env_stage][cbank];
                    if (cb_ptr != nullptr) {
                        for (uint32_t ei = 0; ei < num_entries; ++ei) {
                            const uint64_t eo = uint64_t(coff) + uint64_t(ei) * 4u;
                            if (eo + 4u > cb_sz) break;
                            uint32_t ent = 0;
                            std::memcpy(&ent, cb_ptr + eo, 4);
                            const uint32_t tgt = AlignPc53(sw.base_pc + ent);
                            if (tgt > cur_pc && tgt < code_size_) {
                                table_max_pc = std::max(table_max_pc, tgt);
                                if (!sw.bounded || tgt < sw.stop_pc) add_arm(tgt);
                            }
                        }
                    }
                }
            }

            // Scan structured arm separators within (cur_pc, stop_pc) (or up to exit/BRA).
            const uint32_t scan_end = sw.bounded ? sw.stop_pc : code_size_;
            uint32_t extent = next_pc;
            for (uint32_t sp = next_pc; sp < scan_end && sp + 8u <= code_size_; ) {
                uint64_t sr = 0;
                std::memcpy(&sr, code_ + sp, 8);
                const Insn53 sin{sr};
                const Op53 sop = Decode53(sr);
                const uint32_t snext = StepPc53(sp);
                if (sop == Op53::SSY || sop == Op53::PBK) {
                    const uint32_t safter = AlignPc53(static_cast<uint32_t>(int32_t(sp + 8u) + sin.I<20, 24>()));
                    if (safter > sp && safter < scan_end) {
                        sp = safter;
                        continue;
                    }
                }
                if (sop == Op53::EXIT && sin.BranchAlways()) {
                    sw.exits_only = true;
                    if (sw.bounded && snext < sw.stop_pc) add_arm(snext);
                    else if (!sw.bounded && snext <= table_max_pc) add_arm(snext);
                    else if (!sw.bounded) break;
                    sp = snext;
                    continue;
                }
                if ((sop == Op53::BRK && stop_tok == TokenKind::Pbk && have_tok && sin.BranchAlways()) ||
                    (sop == Op53::SYNC && stop_tok == TokenKind::Ssy && have_tok && sin.BranchAlways())) {
                    if (snext < sw.stop_pc) add_arm(snext);
                    sp = snext;
                    continue;
                }
                if (sop == Op53::BRA || sop == Op53::JMP) {
                    const uint32_t to = (sop == Op53::JMP)
                        ? AlignPc53(sin.U<20, 32>())
                        : AlignPc53(static_cast<uint32_t>(int32_t(sp + 8u) + sin.I<20, 24>()));
                    if (!sw.bounded && to > sp && to < code_size_) extent = std::max(extent, to);
                    if (!sw.bounded && sop == Op53::BRA && sin.BranchAlways() && to >= extent && to > table_max_pc && to <= code_size_) {
                        sw.bounded = true;
                        sw.stop_pc = to;
                        stop_stk = stk;
                        if (snext < sw.stop_pc) add_arm(snext);
                        break;
                    }
                    if (sw.bounded && to == sw.stop_pc && snext < sw.stop_pc) {
                        add_arm(snext);
                    }
                }
                sp = snext;
            }
            if (!sw.bounded && !sw.exits_only) {
                pc = cur_pc;
                Reject("open jump table");
                return false;
            }
            if (sw.arm_pcs.size() > MaxArms) {
                pc = cur_pc;
                Reject("indexed branch fanout");
                return false;
            }
            std::sort(sw.arm_pcs.begin(), sw.arm_pcs.end());
            node.kind = CfgNode::Kind::IndexedBranch;
            node.target_pc = sw.bounded ? sw.stop_pc : 0u;
            for (const uint32_t ap : sw.arm_pcs) {
                work.push_back({ap, stk});
            }
            if (sw.bounded && sw.stop_pc < code_size_) {
                work.push_back({sw.stop_pc, stop_stk});
            }
            switches_[cur_pc] = std::move(sw);
            break;
        }
        case Op53::CAL:
        case Op53::JCAL: {
            const uint32_t tgt = (decoded == Op53::JCAL) ? abs_target() : rel_target();
            node.kind = CfgNode::Kind::Call;
            node.target_pc = tgt;
            work.push_back({tgt, {}});
            work.push_back({next_pc, stk});
            break;
        }
        case Op53::RET:
            node.kind = CfgNode::Kind::Ret;
            if (!in.BranchAlways()) work.push_back({next_pc, stk});
            break;
        default:
            node.kind = CfgNode::Kind::Fall;
            node.target_pc = next_pc;
            work.push_back({next_pc, stk});
            break;
        }
        node_map.emplace(cur_pc, node);
    }

    uint32_t max_pc = 8u;
    for (const auto& kv : node_map) max_pc = std::max(max_pc, kv.first);
    const uint32_t end_pc = StepPc53(max_pc);

    nodes_.clear();
    pc_to_idx_.clear();
    for (uint32_t p = 8u; p < end_pc; p = StepPc53(p)) {
        const uint32_t idx = uint32_t(nodes_.size());
        pc_to_idx_[p] = idx;
        auto it = node_map.find(p);
        if (it != node_map.end()) {
            nodes_.push_back(it->second);
        } else {
            nodes_.push_back({p, 0, Op53::NOP, CfgNode::Kind::Fall, StepPc53(p), UINT32_MAX, false});
        }
    }
    pc_to_idx_[end_pc] = uint32_t(nodes_.size());

    for (auto& n : nodes_) {
        if (!n.reachable) continue;
        if (n.op == Op53::ATOMS || n.op == Op53::ATOMS_cas) {
            const Insn53 in{n.raw};
            wide_shared |= in.U<28, 2>() == 2u;
        }
        if (n.kind == CfgNode::Kind::IndexedBranch) {
            auto sit = switches_.find(n.pc);
            if (sit == switches_.end()) {
                pc = n.pc;
                Reject("missing switch info");
                return false;
            }
            auto& sw = sit->second;
            if (sw.bounded) {
                auto it = pc_to_idx_.find(sw.stop_pc);
                if (it == pc_to_idx_.end()) {
                    pc = n.pc;
                    Reject("unresolved switch merge");
                    return false;
                }
                sw.stop_idx = it->second;
                n.target_idx = sw.stop_idx;
            } else {
                sw.stop_idx = uint32_t(nodes_.size());
                n.target_idx = sw.stop_idx;
            }
            sw.arm_idxs.clear();
            sw.arm_idxs.reserve(sw.arm_pcs.size());
            for (const uint32_t ap : sw.arm_pcs) {
                auto ait = pc_to_idx_.find(ap);
                if (ait == pc_to_idx_.end()) {
                    pc = n.pc;
                    Reject("unresolved switch arm");
                    return false;
                }
                sw.arm_idxs.push_back(ait->second);
            }
        } else if (n.kind == CfgNode::Kind::Branch || n.kind == CfgNode::Kind::Jump ||
            n.kind == CfgNode::Kind::Call) {
            auto it = pc_to_idx_.find(n.target_pc);
            if (it == pc_to_idx_.end()) {
                pc = n.pc;
                Reject("unresolved branch target");
                return false;
            }
            n.target_idx = it->second;
        }
    }
    return true;
}

void MaxwellTranslator::Plan() {
    const uint32_t n = uint32_t(nodes_.size());
    latches_.assign(n, 0u);
    bool has_edges = false;
    for (uint32_t i = 0; i < n; ++i) {
        const auto& nd = nodes_[i];
        if (!nd.reachable) continue;
        if (nd.kind == CfgNode::Kind::Branch || nd.kind == CfgNode::Kind::Jump) {
            has_edges = true;
            if (nd.target_idx <= i) {
                latches_[nd.target_idx] = std::max(latches_[nd.target_idx], i);
            }
        } else if (nd.kind == CfgNode::Kind::IndexedBranch) {
            has_edges = true;
        }
    }
    if (!has_edges) return;

    postdom_.assign(n + 1u, n);
    uint32_t steps = n * 8u + 64u;
    for (uint32_t i = n; i-- > 0;) {
        const auto& nd = nodes_[i];
        uint32_t lhs = i + 1u;
        if (nd.reachable && nd.kind == CfgNode::Kind::IndexedBranch) {
            auto sit = switches_.find(nd.pc);
            if (sit != switches_.end() && sit->second.bounded && sit->second.stop_idx > i) {
                lhs = sit->second.stop_idx;
            }
        } else if (nd.reachable && (nd.kind == CfgNode::Kind::Branch || nd.kind == CfgNode::Kind::Jump)) {
            uint32_t rhs = nd.target_idx;
            if (rhs > i) {
                if (nd.kind == CfgNode::Kind::Jump) lhs = rhs;
                while (lhs != rhs) {
                    if (!steps-- || std::min(lhs, rhs) >= postdom_.size()) {
                        Reject("branch graph size");
                        return;
                    }
                    if (lhs < rhs) lhs = postdom_[lhs];
                    else rhs = postdom_[rhs];
                }
            }
        }
        postdom_[i] = lhs;
    }
}

Id MaxwellTranslator::BranchTest(const CfgNode& node) {
    const Insn53 in{node.raw};
    if (in.BranchAlways()) return m.True;
    if (in.BranchNever()) return m.False;
    return Combine(Predicate(in.Guard()), 0, EvalFlowTestExact(in.FlowTest()));
}

void MaxwellTranslator::Join(Id lhs, const RegState& a, Id rhs, const RegState& b, Id use_right) {
    auto merge = [&](Id type, Id x, Id y, Id initial) {
        if (x == y) return x;
        if (!x) x = initial;
        if (!y) y = initial;
        return x == y ? x : m.Expr(type, Op::OpPhi, x, lhs, y, rhs);
    };
    bool lift_overflow = false;
    const auto lift = [&](auto&& self, uint32_t source, bool right, unsigned depth) -> uint32_t {
        if (source == Value::None || !(source & Choice)) return source;
        if (depth >= 31u) { lift_overflow = true; return Value::None; }
        const auto choice = base_choices[source & ~Choice];
        const auto yes = self(self, choice.yes, right, depth + 1);
        const auto no = self(self, choice.no, right, depth + 1);
        if (lift_overflow) return Value::None;
        const Id cond = right ? merge(m.Bool, m.False, choice.condition, m.False)
                              : merge(m.Bool, choice.condition, m.False, m.False);
        return SelectBase(cond, {one, yes}, {one, no});
    };
    for (size_t i = 0; i < regs.r.size(); ++i) {
        auto x = a.r[i], y = b.r[i];
        const auto id = merge(m.U32, x.id, y.id, zero);
        if (x.source == y.source && x.condition == y.condition && x.secondary == y.secondary) {
            regs.r[i] = {id, x.source, x.secondary, x.condition};
        } else if (use_right && x.secondary == Value::None && y.secondary == Value::None &&
                   !(x.source & Indirect) && !(y.source & Indirect)) {
            lift_overflow = false;
            x.source = lift(lift, x.source, false, 0);
            y.source = lift_overflow ? Value::None : lift(lift, y.source, true, 0);
            regs.r[i] = lift_overflow ? Value{id} : Value{id, SelectBase(use_right, y, x)};
        } else {
            regs.r[i] = {id};
        }
    }
    for (size_t i = 0; i < regs.p.size(); ++i)
        regs.p[i] = merge(m.Bool, a.p[i], b.p[i], m.False);
    regs.z = merge(m.Bool, a.z, b.z, m.False);
    regs.s = merge(m.Bool, a.s, b.s, m.False);
    regs.c = merge(m.Bool, a.c, b.c, m.False);
    regs.o = merge(m.Bool, a.o, b.o, m.False);
}

void MaxwellTranslator::Return(Id condition) {
    if (condition == m.False) return;
    if (condition == m.True) {
        terminated = true;
        Epilogue();
        m.Emit(Op::OpReturn);
        return;
    }
    const Id yes = m.Fresh(), resume = m.Fresh();
    m.Emit(Op::OpSelectionMerge, resume, spv::SelectionControlMask::MaskNone);
    m.Emit(Op::OpBranchConditional, condition, yes, resume);
    m.Emit(Op::OpLabel, yes);
    Epilogue();
    m.Emit(Op::OpReturn);
    m.Emit(Op::OpLabel, resume);
}

void MaxwellTranslator::Escape(uint32_t target_idx, const CfgNode& node) {
    const Id cond = BranchTest(node);
    if (cond == m.False) return;
    exits_.push_back({m.current, target_idx, regs});
    if (cond == m.True) {
        m.Emit(Op::OpBranch, enclosing_.leave);
        terminated = true;
        return;
    }
    const Id next = m.Fresh();
    m.Emit(Op::OpSelectionMerge, next, spv::SelectionControlMask::MaskNone);
    m.Emit(Op::OpBranchConditional, cond, enclosing_.leave, next);
    m.Emit(Op::OpLabel, next);
}

uint32_t MaxwellTranslator::Common(uint32_t x, uint32_t y) const {
    while (x != y) {
        auto& lower = x < y ? x : y;
        if (lower >= postdom_.size() || postdom_[lower] <= lower) return UINT32_MAX;
        lower = postdom_[lower];
    }
    return x;
}

uint32_t MaxwellTranslator::CollectExits(size_t start, uint32_t end, unsigned depth) {
    const auto count = exits_.size() - start;
    if (count > MaxArms) { Reject("loop exit count"); return end; }
    const auto paths = std::span(exits_).subspan(start);
    Id pairs[MaxArms * 2]{};
    uint32_t targets[MaxArms]{};
    uint32_t join = end;
    size_t unique = 0;
    for (size_t i = 0; i < count; ++i) {
        pairs[2 * i + 1] = paths[i].label;
        const auto dest = paths[i].target_idx;
        if (std::find(targets, targets + unique, dest) == targets + unique) targets[unique++] = dest;
        join = Common(join, dest);
        if (join > nodes_.size()) { Reject("loop exit convergence"); return end; }
    }
    const auto merge = [&](Id type, Id initial, auto extract) {
        bool diff = false;
        for (size_t i = 0; i < count; ++i) {
            const Id id = extract(paths[i]);
            pairs[2 * i] = id ? id : initial;
            diff |= pairs[2 * i] != pairs[0];
        }
        return diff ? m.Phi(type, std::span(pairs, count * 2)) : pairs[0];
    };
    for (size_t r = 0; r < regs.r.size(); ++r) {
        const Value first = paths[0].state.r[r];
        bool same = true, set = false;
        const Id id = merge(m.U32, zero, [&](const ExitPath& p) {
            const Value v = p.state.r[r];
            same &= first.source == v.source && first.secondary == v.secondary && first.condition == v.condition;
            set |= v.id != 0;
            return v.id;
        });
        regs.r[r] = same ? first : Value{};
        regs.r[r].id = set ? id : 0;
    }
    for (size_t p = 0; p < regs.p.size(); ++p)
        regs.p[p] = merge(m.Bool, m.False, [&](const ExitPath& ep) { return ep.state.p[p]; });
    regs.z = merge(m.Bool, m.False, [](const ExitPath& ep) { return ep.state.z; });
    regs.s = merge(m.Bool, m.False, [](const ExitPath& ep) { return ep.state.s; });
    regs.c = merge(m.Bool, m.False, [](const ExitPath& ep) { return ep.state.c; });
    regs.o = merge(m.Bool, m.False, [](const ExitPath& ep) { return ep.state.o; });
    const Id address = merge(m.U32, zero, [&](const ExitPath& ep) { return K(ep.target_idx); });
    if (enclosing_.leave) join = std::min(join, enclosing_.end);
    exits_.resize(start);
    if (unique > 1u) ExitArms(address, std::span(targets, unique), join, depth + 1u);
    return join;
}

void MaxwellTranslator::ExitArms(Id address, std::span<const uint32_t> targets,
                                 uint32_t stop, unsigned depth) {
    const auto arm = [&] {
        if (enclosing_.leave && targets.front() > enclosing_.end) {
            exits_.push_back({m.current, targets.front(), regs});
            m.Emit(Op::OpBranch, enclosing_.leave);
            terminated = true;
        } else {
            Region(targets.front(), stop, depth + 1u);
        }
    };
    if (targets.size() == 1u) {
        arm();
        return;
    }
    const auto match = m.Compare(Op::OpIEqual, address, K(targets.front()));
    const Id lhs = m.Fresh(), rhs = m.Fresh(), join = m.Fresh();
    const auto index = saved_.size();
    saved_.push_back(regs);
    m.Emit(Op::OpSelectionMerge, join, spv::SelectionControlMask::MaskNone);
    m.Emit(Op::OpBranchConditional, match, lhs, rhs);
    m.Emit(Op::OpLabel, lhs);
    arm();
    if (Failed()) return;
    const Id l_exit = terminated ? 0 : m.current;
    if (l_exit) m.Emit(Op::OpBranch, join);
    std::swap(saved_[index], regs);
    terminated = false;
    m.Emit(Op::OpLabel, rhs);
    ExitArms(address, targets.subspan(1), stop, depth + 1u);
    if (Failed()) return;
    const Id r_exit = terminated ? 0 : m.current;
    if (r_exit) m.Emit(Op::OpBranch, join);
    m.Emit(Op::OpLabel, join);
    if (l_exit && r_exit) Join(l_exit, saved_[index], r_exit, regs);
    else if (l_exit) regs = saved_[index];
    else if (!r_exit) m.Emit(Op::OpUnreachable);
    terminated = !l_exit && !r_exit;
    saved_.pop_back();
}

uint32_t MaxwellTranslator::Selection(uint32_t at, uint32_t target, uint32_t end, unsigned depth) {
    const Id test = BranchTest(nodes_[at]);
    if (test == m.True) return target;
    if (test == m.False || target == at + 1u) return at + 1u;
    if (postdom_.empty() || at >= postdom_.size()) { Reject("unknown join"); return end; }
    uint32_t stop = postdom_[at];
    if (stop > end && enclosing_.leave && end == enclosing_.end) stop = end;
    if (stop > end || stop < target) { Reject("nonlocal selection"); return end; }
    const Id rhs = m.Fresh(), lhs = m.Fresh(), join = m.Fresh();
    const size_t index = saved_.size();
    saved_.push_back(regs);
    m.Emit(Op::OpSelectionMerge, join, spv::SelectionControlMask::MaskNone);
    m.Emit(Op::OpBranchConditional, test, rhs, lhs);
    m.Emit(Op::OpLabel, lhs);
    Region(at + 1u, stop, depth + 1u);
    if (Failed()) return end;
    const Id l_exit = terminated ? 0 : m.current;
    if (l_exit) m.Emit(Op::OpBranch, join);
    std::swap(saved_[index], regs);
    terminated = false;
    m.Emit(Op::OpLabel, rhs);
    if (stop > target) Region(target, stop, depth + 1u);
    if (Failed()) return end;
    const Id r_exit = terminated ? 0 : m.current;
    if (r_exit) m.Emit(Op::OpBranch, join);
    m.Emit(Op::OpLabel, join);
    if (l_exit && r_exit) Join(l_exit, saved_[index], r_exit, regs, test);
    else if (l_exit) regs = saved_[index];
    else if (!r_exit) m.Emit(Op::OpUnreachable);
    terminated = !l_exit && !r_exit;
    saved_.pop_back();
    return stop;
}

uint32_t MaxwellTranslator::IndexedBranch(uint32_t at, uint32_t end, unsigned depth) {
    const auto& nd = nodes_[at];
    auto sit = switches_.find(nd.pc);
    if (sit == switches_.end()) {
        Reject("missing switch info");
        return end;
    }
    const auto& sw = sit->second;
    const uint32_t stop_idx = sw.bounded ? sw.stop_idx : end;
    if (stop_idx > end) {
        Reject("nonlocal switch merge");
        return end;
    }
    const Id raw_dst = sw.base_pc ? Plus(K(sw.base_pc), Read(ins.A()).id) : Read(ins.A()).id;
    const Id is_sched = m.Compare(Op::OpIEqual, And(raw_dst, K(31u)), zero);
    const Id dst_pc = m.Select(is_sched, Plus(raw_dst, K(8u)), raw_dst);

    std::array<Id, MaxArms * 2> cases{};
    std::array<uint32_t, MaxArms> case_idxs{};
    unsigned used = 0;
    auto add_case = [&](uint32_t target_pc, uint32_t target_idx) {
        for (unsigned j = 0; j < used; j += 2) {
            if (cases[j] == target_pc) return;
        }
        if (used == cases.size()) {
            Reject("indexed branch fanout");
            return;
        }
        cases[used] = target_pc;
        cases[used + 1] = m.Fresh();
        case_idxs[used / 2] = target_idx;
        used += 2;
    };
    for (size_t i = 0; i < sw.arm_pcs.size(); ++i) {
        add_case(sw.arm_pcs[i], sw.arm_idxs[i]);
    }
    if (sw.bounded && sw.stop_pc != 0u) {
        add_case(sw.stop_pc, stop_idx);
    }
    if (Failed() || used == 0u) return end;

    const Id merge = m.Fresh(), unknown = m.Fresh();
    const size_t saved_base = saved_.size();
    saved_.push_back(regs);
    m.Emit(Op::OpSelectionMerge, merge, spv::SelectionControlMask::MaskNone);
    m.Switch(dst_pc, unknown, std::span(cases).first(used));
    m.Emit(Op::OpLabel, unknown);
    m.Emit(Op::OpUnreachable);

    std::array<Id, MaxArms> labels{};
    unsigned tails = 0;
    for (unsigned i = 0; i < used; i += 2) {
        const uint32_t arm_idx = case_idxs[i / 2];
        regs = saved_[saved_base];
        terminated = false;
        m.Emit(Op::OpLabel, cases[i + 1]);
        if (arm_idx < stop_idx) {
            Region(arm_idx, stop_idx, depth + 1u);
        }
        if (Failed()) return end;
        if (terminated) continue;
        labels[tails++] = m.current;
        saved_.push_back(regs);
        m.Emit(Op::OpBranch, merge);
    }
    m.Emit(Op::OpLabel, merge);
    const size_t start = exits_.size();
    for (unsigned i = 0; i < tails; ++i) {
        exits_.push_back({labels[i], stop_idx, saved_[saved_base + 1u + i]});
    }
    saved_.resize(saved_base);
    terminated = (tails == 0u);
    if (terminated) m.Emit(Op::OpUnreachable);
    else CollectExits(start, stop_idx, depth);
    return stop_idx;
}

bool MaxwellTranslator::EarlierArm(uint32_t at, uint32_t first, unsigned depth) {
    if (first == at || latches_.empty() || latches_[first] != at) return false;
    bool leaves = false;
    for (uint32_t i = first; i < at; ++i) {
        const auto& nd = nodes_[i];
        if (!nd.reachable) continue;
        if (nd.kind != CfgNode::Kind::Branch && nd.kind != CfgNode::Kind::Jump) continue;
        if (nd.target_idx <= i || nd.target_idx > at + 1u) return false;
        if (nd.target_idx == at + 1u && nd.kind == CfgNode::Kind::Jump) {
            leaves = true;
            break;
        }
        return false;
    }
    if (!leaves) return false;
    const Id test = BranchTest(nodes_[at]);
    if (test == m.False) return true;
    const Id start = m.Fresh(), merge = m.Fresh(), before = m.current;
    const auto index = saved_.size();
    saved_.push_back(regs);
    m.Emit(Op::OpSelectionMerge, merge, spv::SelectionControlMask::MaskNone);
    m.Emit(Op::OpBranchConditional, test, start, merge);
    m.Emit(Op::OpLabel, start);
    Region(first, at + 1u, depth + 1u, true);
    if (Failed()) return false;
    const Id tail = m.current;
    if (!terminated) m.Emit(Op::OpBranch, merge);
    m.Emit(Op::OpLabel, merge);
    if (terminated) regs = saved_[index];
    else Join(before, saved_[index], tail, regs);
    saved_.pop_back();
    terminated = false;
    return true;
}

void MaxwellTranslator::Loop(uint32_t first, uint32_t last, unsigned depth) {
    std::bitset<256> mask;
    for (uint32_t i = first; i < last; ++i) {
        const auto& nd = nodes_[i];
        if (!nd.reachable) continue;
        if (nd.kind == CfgNode::Kind::Branch || nd.kind == CfgNode::Kind::Jump) {
            if (nd.target_idx < first) mask.set();
            continue;
        }
        if (nd.kind == CfgNode::Kind::Call) { mask.set(); continue; }
        const Insn53 in{nd.raw};
        const uint32_t d = in.D();
        if (d < 255u) {
            mask.set(d);
            if (nd.op == Op53::LDG || nd.op == Op53::LDL || nd.op == Op53::LDS ||
                nd.op == Op53::ALD || nd.op == Op53::LDC || nd.op == Op53::DADD_reg ||
                nd.op == Op53::DADD_cbuf || nd.op == Op53::DADD_imm ||
                nd.op == Op53::DMUL_reg || nd.op == Op53::DMUL_cbuf || nd.op == Op53::DMUL_imm ||
                nd.op == Op53::DFMA_reg || nd.op == Op53::DFMA_rc || nd.op == Op53::DFMA_cr || nd.op == Op53::DFMA_imm ||
                nd.op == Op53::DMNMX_reg || nd.op == Op53::DMNMX_cbuf || nd.op == Op53::DMNMX_imm ||
                nd.op == Op53::F2F_reg || nd.op == Op53::F2F_cbuf || nd.op == Op53::F2F_imm ||
                nd.op == Op53::F2I_reg || nd.op == Op53::F2I_cbuf ||
                nd.op == Op53::I2F_reg || nd.op == Op53::I2F_cbuf || nd.op == Op53::I2F_imm ||
                nd.op == Op53::ATOM || nd.op == Op53::ATOMS ||
                nd.op == Op53::TEX || nd.op == Op53::TEX_b || nd.op == Op53::TEXS ||
                nd.op == Op53::TLD || nd.op == Op53::TLD_b || nd.op == Op53::TLDS ||
                nd.op == Op53::TLD4 || nd.op == Op53::TLD4_b || nd.op == Op53::TLD4S ||
                nd.op == Op53::TXD || nd.op == Op53::TXD_b ||
                nd.op == Op53::TXQ || nd.op == Op53::TXQ_b ||
                nd.op == Op53::TMML || nd.op == Op53::TMML_b || nd.op == Op53::SULD) {
                for (unsigned j = 1; j < 4u && d + j < 255u; ++j) mask.set(d + j);
            }
        }
        if (nd.op == Op53::TEXS || nd.op == Op53::TLDS || nd.op == Op53::TLD4S) {
            const uint32_t db = in.U<28, 8>();
            if (db < 255u) {
                mask.set(db);
                if (db + 1u < 255u) mask.set(db + 1u);
            }
        }
    }
    const Id prev = m.current, loop = m.Fresh(), latch = m.Fresh(), leave = m.Fresh(), body = m.Fresh();
    m.Emit(Op::OpBranch, loop);
    m.Emit(Op::OpLabel, loop);
    for (unsigned i = 0; i < 255u; ++i) {
        if (!mask[i]) continue;
        auto& r = regs.r[i];
        r.id = m.LoopPhi(m.U32, r.id ? r.id : zero, prev, zero, latch);
    }
    for (auto& p : regs.p) p = m.LoopPhi(m.Bool, p ? p : m.False, prev, m.False, latch);
    regs.z = m.LoopPhi(m.Bool, regs.z, prev, m.False, latch);
    regs.s = m.LoopPhi(m.Bool, regs.s, prev, m.False, latch);
    regs.c = m.LoopPhi(m.Bool, regs.c, prev, m.False, latch);
    regs.o = m.LoopPhi(m.Bool, regs.o, prev, m.False, latch);

    const auto index = saved_.size();
    saved_.push_back(regs);
    m.Emit(Op::OpLoopMerge, leave, latch, spv::LoopControlMask::MaskNone);
    m.Emit(Op::OpBranch, body);
    m.Emit(Op::OpLabel, body);
    const auto outer = enclosing_;
    const auto first_exit = exits_.size();
    enclosing_ = {last, leave};
    Region(first, last, depth + 1u, true);
    enclosing_ = outer;
    if (Failed()) return;
    if (terminated) { Reject("control leaves loop"); return; }
    const auto& latch_node = nodes_[last];
    pc = latch_node.pc;
    op_ = latch_node.op;
    ins.raw = latch_node.raw;
    ++out.native_insns;
    const Id again = BranchTest(latch_node);
    if (exits_.size() != first_exit) exits_.push_back({m.current, last + 1u, regs});
    m.Emit(Op::OpBranchConditional, again, latch, leave);
    const auto& header = saved_[index];
    for (unsigned i = 0; i < 255u; ++i) {
        if (mask[i]) m.ClosePhi(header.r[i].id, regs.r[i].id);
        else if (regs.r[i].id != header.r[i].id) { Reject("untracked loop output"); return; }
    }
    for (unsigned i = 0; i < regs.p.size(); ++i) m.ClosePhi(header.p[i], regs.p[i]);
    m.ClosePhi(header.z, regs.z);
    m.ClosePhi(header.s, regs.s);
    m.ClosePhi(header.c, regs.c);
    m.ClosePhi(header.o, regs.o);
    saved_.pop_back();
    m.Emit(Op::OpLabel, latch);
    m.Emit(Op::OpBranch, loop);
    m.Emit(Op::OpLabel, leave);
    if (exits_.size() != first_exit) {
        const uint32_t join_idx = CollectExits(first_exit, last + 1u, depth);
        pc = join_idx; // used by Region to advance to join_idx
    } else {
        pc = last + 1u;
        if (again == m.True) {
            m.Emit(Op::OpUnreachable);
            terminated = true;
        }
    }
}

void MaxwellTranslator::Call(uint32_t at, unsigned depth) {
    const uint32_t target = nodes_[at].target_idx;
    if (target <= at || target >= nodes_.size()) {
        Reject("invalid call target");
        return;
    }
    for (uint32_t i = target; i < uint32_t(nodes_.size()); ++i) {
        if (!nodes_[i].reachable || nodes_[i].kind != CfgNode::Kind::Ret) continue;
        const auto caller = enclosing_;
        enclosing_ = {};
        Region(target, i, depth + 1u);
        enclosing_ = caller;
        if (Failed()) return;
        if (!Insn53{nodes_[i].raw}.BranchAlways()) { Reject("conditional return"); return; }
        ++out.native_insns;
        return;
    }
    Reject("unterminated call");
}

void MaxwellTranslator::Region(uint32_t first, uint32_t end, unsigned depth, bool loop_body) {
    if (depth > 128u) { Reject("control flow depth"); return; }
    for (uint32_t idx = first; idx < end && !Failed() && !terminated;) {
        const auto last = latches_.empty() ? 0u : latches_[idx];
        if (last && !(loop_body && idx == first)) {
            if (last >= end) { Reject("crossing loop"); return; }
            Loop(idx, last, depth);
            idx = pc;
            if (idx > end) { Reject("enclosing loop join"); return; }
            continue;
        }
        const auto& nd = nodes_[idx];
        if (!nd.reachable) {
            ++idx;
            continue;
        }
        pc = nd.pc;
        op_ = nd.op;
        ins.raw = nd.raw;
        ++out.native_insns;
        if (m.IdBound() >= 0x1fffff || m.CodeSize() >= (1u << 24)) {
            Reject("module size");
            return;
        }
        if (nd.kind == CfgNode::Kind::Branch || nd.kind == CfgNode::Kind::Jump) {
            const uint32_t target = nd.target_idx;
            if (enclosing_.leave && target > enclosing_.end) {
                Escape(target, nd);
                ++idx;
                continue;
            }
            if (target < idx && EarlierArm(idx, target, depth)) {
                ++idx;
                continue;
            }
            if (target < idx || target > end || target == idx) {
                Reject("nonlocal branch");
                return;
            }
            idx = Selection(idx, target, end, depth);
            continue;
        }
        if (nd.kind == CfgNode::Kind::IndexedBranch) {
            idx = IndexedBranch(idx, end, depth);
            continue;
        }
        if (nd.kind == CfgNode::Kind::Call) {
            Call(idx, depth);
            ++idx;
            continue;
        }
        Step(nd);
        ++idx;
    }
}

// -----------------------------------------------------------------------------
// Stage I/O, System Registers, Memory & Resources
// -----------------------------------------------------------------------------
Id MaxwellTranslator::StateId(Builtin kind, int component) {
    if (kind == Builtin::BaseInstance || kind == Builtin::BaseVertex || kind == Builtin::DrawIndex) {
        m.Require(Capability::DrawParameters);
    }
    const auto slot = kind == Builtin::BaseVertex ? 253u
                    : kind == Builtin::BaseInstance ? 254u
                    : kind == Builtin::DrawIndex ? 255u
                    : Word(kind);
    if (slot >= builtins.size()) { Reject("built-in index"); return zero; }
    const Id type = component < 0 ? m.U32 : m.Vector(m.U32, 3);
    auto& var = builtins[slot];
    if (!var) {
        var = m.Builtin(kind, type);
        if (Stage() == ProgramStage::Fragment) m.Decorate(var, Decoration::Flat);
    }
    const Id value = m.Expr(type, Op::OpLoad, var);
    return component < 0 ? value : m.Extract(m.U32, value, unsigned(component));
}

Id MaxwellTranslator::GraphicsRegister(unsigned index) {
    if (io.input_vertices && index == 0x1d) return K(io.input_vertices << 16);
    if ((Stage() == ProgramStage::Geometry || Stage() == ProgramStage::TessControl) && index == 0x11)
        return StateId(Builtin::InvocationId);
    if (Stage() == ProgramStage::Fragment) {
        if (index == 0x13) {
            if (!io.helper) io.helper = m.Builtin(Builtin::HelperInvocation, m.Bool);
            return m.Select(m.Expr(m.Bool, Op::OpLoad, io.helper), K(UINT32_MAX), zero);
        }
        if (index == 0x12) {
            return m.Real((input_.env && input_.env->y_negate) ? -1.0f : 1.0f);
        }
    }
    if (Stage() == ProgramStage::Vertex && (index == 0x1e || index == 0x1f)) {
        return K(0x3f800000u);
    }
    if (index == 0x1c) return zero; // SR_AFFINITY
    Reject("graphics system register");
    return zero;
}

Id MaxwellTranslator::SystemRegister(unsigned index) {
    if (index == 255u) return zero;
    if (index >= 0x21 && index <= 0x23) return StateId(Builtin::LocalInvocationId, int(index) - 0x21);
    if (index >= 0x25 && index <= 0x27) return StateId(Builtin::WorkgroupId, int(index) - 0x25);
    if (index == 0x20) {
        return Or(StateId(Builtin::LocalInvocationId, 0),
                  Or(Shl(StateId(Builtin::LocalInvocationId, 1), K(16)),
                     Shl(StateId(Builtin::LocalInvocationId, 2), K(26))));
    }
    if (index == 0 || (index >= 0x38 && index <= 0x3c)) {
        m.Require(Capability::GroupNonUniform);
        const Id lane = And(StateId(Builtin::SubgroupLocalInvocationId), K(31));
        const Id bit = Shl(one, lane);
        switch (index) {
        case 0x38: return bit;
        case 0x39: return Minus(bit, one);
        case 0x3a: return Or(bit, Minus(bit, one));
        case 0x3b: return Not(Or(bit, Minus(bit, one)));
        case 0x3c: return Neg(bit);
        default: return lane;
        }
    }
    if (Stage() != ProgramStage::Compute) return GraphicsRegister(index);
    Reject("system register");
    return zero;
}

Id MaxwellTranslator::StorageWord(uint32_t key, Id address, bool written, int32_t relative, unsigned elem_bytes,
                                  bool is_atomic) {
    if (key & Choice) { Reject("ambiguous storage base"); return zero; }
    const Indirection* link = (key & Indirect) && key != Value::None ? &indirect[key & ~Indirect] : nullptr;
    const bool table = !link && (key & Table);
    const bool packed = !link && (key & Packed);
    const uint32_t step = table ? kBindlessCbufTableIndirectOffset :
                          packed ? kBindlessCbufIndirectOffset : link ? link->offset : UINT32_MAX;
    const Value tag{0, link ? link->parent : key & ~(Table | Packed)};
    const uint32_t bank = tag.Bank(), offset = tag.Offset();
    const uint32_t location = table ? kBindlessCbufSelfTableOffset : offset;
    if (bank >= uniforms.size() || offset > 65528u || (offset & 3u)) {
        Reject("storage base");
        return zero;
    }
    Resource* buf = nullptr;
    for (auto& res : bindings) {
        if (res.spec.type == 1u && res.spec.cbuf_index == bank && res.spec.cbuf_offset == location &&
            res.spec.indirect_offset == step) {
            buf = &res;
            break;
        }
    }
    if (!buf) {
        const Id block = m.Buffer(m.U32, 0, 4);
        buf = &bindings.emplace_back();
        buf->spec.type = 1u;
        buf->spec.cbuf_index = bank;
        buf->spec.cbuf_offset = location;
        if (table) { Reject("storage table unsupported"); return zero; }
        buf->spec.indirect_offset = step;
        buf->var = m.Variable(Storage::StorageBuffer, block);
        ++out.ssbo_count;
    }
    if (elem_bytes == 8u && !buf->wide_alias) {
        buf->wide_alias = m.Variable(Storage::StorageBuffer, m.Buffer(m.U64(), 0, 8));
    } else if (elem_bytes == 2u && !buf->u16_alias) {
        buf->u16_alias = m.Variable(Storage::StorageBuffer, m.Buffer(m.U16(), 0, 2));
    } else if (elem_bytes == 1u && !buf->u8_alias) {
        buf->u8_alias = m.Variable(Storage::StorageBuffer, m.Buffer(m.U8(), 0, 1));
    }
    const Id var = elem_bytes == 8u ? buf->wide_alias
                 : elem_bytes == 2u ? buf->u16_alias
                 : elem_bytes == 1u ? buf->u8_alias : buf->var;
    const Id elem_ty = elem_bytes == 8u ? m.U64()
                     : elem_bytes == 2u ? m.U16()
                     : elem_bytes == 1u ? m.U8() : m.U32;
    if (written) buf->spec.is_written = true;
    else buf->is_read = true;
    if (is_atomic) {
        buf->is_atomic = true;
        buf->spec.is_written = true;
    }
    if (relative >= 0) {
        buf->spec.sec_shift_left = std::max(buf->spec.sec_shift_left,
                                            uint32_t(relative) + (elem_bytes == 8u ? 8u : 4u));
    }
    Id base;
    if (packed) base = Shl(Ubo(bank, offset).id, K(4));
    else base = And(link ? link->value : Ubo(bank, offset).id, K(~15u));
    const Id diff = Minus(address, base);
    const Id index = elem_bytes == 1u ? diff
                   : Shr(diff, K(elem_bytes == 2u ? 1u : (elem_bytes == 8u ? 3u : 2u)));
    return m.Access(Storage::StorageBuffer, elem_ty, var, zero, index);
}

Id MaxwellTranslator::Scratch(Storage space) {
    const bool work = space == Storage::Workgroup;
    auto& var = work ? shared : local;
    if (!var) {
        const auto* env = input_.env;
        const uint32_t bytes = work ? (env ? env->shared_mem_size : 0xc000u) :
                                      (Stage() == ProgramStage::Compute ? (env ? env->local_mem_size : 0u) :
                                       ((io.header[1] & 0xffffffu) + (io.header[2] & 0xffffffu)));
        if (!bytes || bytes > (work ? 102400u : 524288u)) { Reject("memory bounds"); return zero; }
        if (work && wide_shared) {
            m.Extension("SPV_KHR_workgroup_memory_explicit_layout");
            m.Require(Capability::WorkgroupMemoryExplicitLayoutKHR);
            var = m.Variable(space, m.Buffer(m.U32, (bytes + 3u) / 4u, 4u));
            shared64 = m.Variable(space, m.Buffer(m.U64(), (bytes + 7u) / 8u, 8u));
            m.Decorate(var, Decoration::Aliased);
            m.Decorate(shared64, Decoration::Aliased);
        } else {
            const uint32_t words = (bytes + 3u) / 4u;
            var = m.Variable(space, m.Array(m.U32, words));
            if (!work) local_bytes_ = words * 4u;
        }
    }
    return var;
}

Id MaxwellTranslator::RebaseLocalByte(Id byte, Id& in_bounds) {
    constexpr uint32_t kLocalWindowTop = 0x01000000u;
    if (!local_bytes_) {
        in_bounds = m.False;
        return zero;
    }
    const uint32_t high_base = kLocalWindowTop - local_bytes_;
    if (m.Known(byte)) {
        uint32_t b = m.Bits(byte);
        if (b >= high_base && b < kLocalWindowTop) b -= high_base;
        if (b < local_bytes_) {
            in_bounds = m.True;
            return K(b);
        }
        in_bounds = m.False;
        return zero;
    }
    const Id ge_hi = m.Compare(Op::OpUGreaterThanEqual, byte, K(high_base));
    const Id lt_top = m.Compare(Op::OpULessThan, byte, K(kLocalWindowTop));
    const Id is_hi = m.Expr(m.Bool, Op::OpLogicalAnd, ge_hi, lt_top);
    const Id eff = m.Select(is_hi, Minus(byte, K(high_base)), byte);
    in_bounds = m.Compare(Op::OpULessThan, eff, K(local_bytes_));
    return m.Select(in_bounds, eff, zero);
}

Id MaxwellTranslator::ScratchWord(Storage space, Id var, Id byte, bool wide) {
    if (wide_shared && space == Storage::Workgroup)
        return m.Access(space, wide ? m.U64() : m.U32, wide ? shared64 : var, zero, Shr(byte, K(wide ? 3 : 2)));
    return m.Access(space, m.U32, var, Shr(byte, K(2)));
}

namespace {
struct Indices {
    std::array<uint32_t, 16> data{};
    unsigned used = 0;
    bool Insert(uint32_t x) {
        if (std::find(data.begin(), data.begin() + used, x) != data.begin() + used) return true;
        if (used == data.size()) return false;
        data[used++] = x;
        return true;
    }
};

bool Enumerate(const Module& m, Id v, Indices& out, unsigned depth, unsigned& left) {
    if (depth >= 48u || !left || m.Open(v)) return false;
    --left;
    if (m.Known(v)) return out.Insert(m.Bits(v));
    const auto args = m.Inputs(v);
    const auto op = m.Operation(v);
    if (op == Op::OpPhi) {
        std::array<Id, 128> work{};
        work[0] = v;
        unsigned used = 1;
        for (unsigned j = 0; j < used; ++j) {
            const auto edges = m.Inputs(work[j]);
            for (size_t k = 0; k < edges.size(); k += 2u) {
                const Id edge = edges[k];
                if (m.Open(edge)) return false;
                if (m.Operation(edge) != Op::OpPhi) {
                    if (!Enumerate(m, edge, out, depth + 1u, left)) return false;
                } else if (std::find(work.begin(), work.begin() + used, edge) == work.begin() + used) {
                    if (used == work.size()) return false;
                    work[used++] = edge;
                }
            }
        }
        return out.used > 0;
    }
    if (op == Op::OpSelect) {
        const auto yes = m.IfTrue(args[1], args[0]);
        const auto no = m.Operation(args[0]) == Op::OpLogicalNot
                            ? m.IfTrue(args[2], m.Inputs(args[0])[0])
                            : args[2];
        return Enumerate(m, yes, out, depth + 1u, left) && Enumerate(m, no, out, depth + 1u, left);
    }
    if (op == Op::OpShiftRightLogical && m.Known(args[1]) && m.Bits(args[1]) < 32u &&
        m.Operation(args[0]) == Op::OpBitwiseAnd) {
        const auto mask = m.Inputs(args[0]);
        for (const auto word : mask) {
            if (!m.Known(word)) continue;
            const auto upper = m.Bits(word) >> m.Bits(args[1]);
            if (upper >= out.data.size()) return false;
            for (unsigned i = 0; i <= upper; ++i)
                if ((i & upper) == i && !out.Insert(i)) return false;
            return true;
        }
    }
    if (op != Op::OpIAdd && op != Op::OpISub && op != Op::OpIMul && op != Op::OpShiftLeftLogical)
        return false;
    Indices a, b;
    if (!Enumerate(m, args[0], a, depth + 1u, left) || !Enumerate(m, args[1], b, depth + 1u, left))
        return false;
    for (unsigned i = 0; i < a.used; ++i) {
        for (unsigned j = 0; j < b.used; ++j) {
            const auto x = a.data[i], y = b.data[j];
            if (op == Op::OpShiftLeftLogical && y >= 32u) return false;
            if (!out.Insert(op == Op::OpIAdd ? x + y : op == Op::OpISub ? x - y :
                            op == Op::OpIMul ? x * y : x << y))
                return false;
        }
    }
    return true;
}
} // namespace

Id MaxwellTranslator::SingleLiteral(Id id) {
    if (m.Known(id)) return id;
    Indices values;
    unsigned left = 256u;
    if (Enumerate(m, id, values, 0, left) && values.used == 1u) return K(values.data[0]);
    return id;
}

uint32_t MaxwellTranslator::PackedBase(uint32_t source) {
    if (source == Value::None || (source & Indirect)) return Value::None;
    if (!(source & Choice)) return source | Packed;
    const auto branch = base_choices[source & ~Choice];
    const auto yes = PackedBase(branch.yes), no = PackedBase(branch.no);
    if (yes == Value::None || no == Value::None) return Value::None;
    return SelectBase(branch.condition, {one, yes}, {one, no});
}

uint32_t MaxwellTranslator::ConstantBase(Id index, unsigned bank, unsigned offset) {
    Indices values;
    unsigned left = 256u;
    const auto key = [&](uint32_t delta) { return (bank << 16) | ((offset + delta) & 65535u); };
    if (!Enumerate(m, m.IfTrue(index, guard), values, 0, left) || !values.used)
        return Table | (bank << 16);
    for (unsigned j = 0; j < values.used; ++j)
        if ((key(values.data[j]) & 3u) || (key(values.data[j]) & 65535u) > 65528u)
            return Table | (bank << 16);
    uint32_t selected = key(values.data[0]);
    for (unsigned i = 1; i < values.used; ++i) {
        const auto cond = m.Compare(Op::OpIEqual, index, K(values.data[i]));
        selected = SelectBase(cond, {index, key(values.data[i])}, {index, selected});
    }
    return selected;
}

uint32_t MaxwellTranslator::HandleProgram(Id target, uint32_t& anchor) {
    using H = descriptor::HandleOp;
    using descriptor::kPlanTag;
    using descriptor::kNodes;
    std::vector<uint32_t> plan;
    plan.reserve(33);
    plan.push_back(kPlanTag);
    std::array<Id, kNodes + 1> seen{};
    bool valid = true;
    unsigned budget = kNodes * 4u;
    auto emit = [&](H op, uint32_t a = 0, uint32_t b = 0, uint32_t data = 0, uint32_t c = 0) -> uint32_t {
        const uint32_t code = Word(op) | (a << 8) | (b << 16) | (c << 24);
        for (uint32_t i = 1; i < plan.size(); i += 2)
            if (plan[i] == code && plan[i + 1] == data) return i / 2u + 1u;
        if (plan.size() >= 2u * kNodes + 1u) { valid = false; return 0; }
        plan.push_back(code);
        plan.push_back(data);
        return Word(plan.size() / 2u);
    };
    auto build = [&](auto&& self, Id v, unsigned depth) -> uint32_t {
        if (!valid || !v || depth > 64u || !budget--) { valid = false; return 0; }
        if (v == m.False) return 0;
        if (v == m.True) return emit(H::Literal, 0, 0, 1u);
        if (m.Known(v)) {
            if (!m.Bits(v)) return 0;
            return emit(H::Literal, 0, 0, m.Bits(v));
        }
        for (uint32_t i = 1; i <= plan.size() / 2u; ++i) if (seen[i] == v) return i;
        const auto rec = [&](Id x) { return self(self, x, depth + 1u); };
        auto node = [&]() -> uint32_t {
            for (auto i = descriptor_words.rbegin(); i != descriptor_words.rend(); ++i) {
                if (v != i->load) continue;
                const auto a = rec(i->low), b = rec(i->high);
                const auto c = rec(i->extra), d = rec(i->upper);
                const auto left = (a || b) ? emit(H::Pair, a, b) : 0;
                const auto right = (c || d) ? emit(H::Pair, c, d) : 0;
                return emit(H::Guest, left, right, i->offset);
            }
            const auto args = m.Inputs(v);
            const auto width = m.Type(v) == m.U32 || m.Type(v) == m.S32 ? 32u : 64u;
            const auto binary = [&](H op) {
                const auto a = rec(args[0]), b = rec(args[1]);
                return emit(op, a, b, width);
            };
            switch (m.Operation(v)) {
            case Op::OpLoad:
                for (auto it = constant_ranges.rbegin(); it != constant_ranges.rend(); ++it) {
                    if (it->load != v || it->key == Value::None) continue;
                    if (anchor == Value::None) anchor = it->key;
                    return emit(H::Uniform, 0, 0, it->key);
                }
                break;
            case Op::OpBitcast: return rec(args[0]);
            case Op::OpUConvert: return emit(H::Low, rec(args[0]));
            case Op::OpSConvert: return emit(width == 32 ? H::Low : H::Extend, rec(args[0]));
            case Op::OpCompositeConstruct:
                if (args.size() == 2) return binary(H::Pair);
                break;
            case Op::OpCompositeExtract:
                if (args[1] <= 1) return emit(args[1] ? H::High : H::Low, rec(args[0]));
                break;
            case Op::OpGroupNonUniformBroadcastFirst: return rec(args[1]);
            case Op::OpIAdd: return binary(H::Add);
            case Op::OpISub: return binary(H::Sub);
            case Op::OpIMul: return binary(H::Mul);
            case Op::OpBitwiseAnd: case Op::OpLogicalAnd: return binary(H::And);
            case Op::OpBitwiseOr: case Op::OpLogicalOr: return binary(H::Or);
            case Op::OpBitwiseXor: case Op::OpLogicalNotEqual: return binary(H::Xor);
            case Op::OpShiftLeftLogical: return binary(H::Shl);
            case Op::OpShiftRightLogical: return binary(H::Shr);
            case Op::OpULessThan: return binary(H::Less);
            case Op::OpIEqual: return binary(H::Equal);
            case Op::OpSelect: {
                const auto test = rec(args[0]), x = rec(args[1]), y = rec(args[2]);
                return emit(H::Select, test, x, width, y);
            }
            case Op::OpPhi: {
                std::array<Id, kNodes> work{};
                work[0] = v;
                unsigned count = 1;
                uint32_t value = UINT32_MAX;
                for (unsigned j = 0; j < count; ++j) {
                    if (m.Open(work[j])) { valid = false; return 0; }
                    const auto pairs = m.Inputs(work[j]);
                    for (size_t p = 0; p < pairs.size(); p += 2) {
                        const Id x = pairs[p];
                        if (m.Operation(x) != Op::OpPhi) {
                            const auto result = rec(x);
                            if (value != UINT32_MAX && value != result) { valid = false; return 0; }
                            value = result;
                        } else if (std::find(work.begin(), work.begin() + count, x) == work.begin() + count) {
                            if (count == work.size()) { valid = false; return 0; }
                            work[count++] = x;
                        }
                    }
                }
                if (value == UINT32_MAX) { valid = false; return 0; }
                return value;
            }
            default: break;
            }
            valid = false;
            return 0;
        };
        const auto ref = node();
        seen[ref] = v;
        return ref;
    };
    const auto result = build(build, target, 0);
    if (!valid || !result || anchor == Value::None) return UINT32_MAX;
    if (result != plan.size() / 2u) {
        if (plan.size() >= 2u * kNodes + 1u) return UINT32_MAX;
        plan.push_back(Word(H::Low) | (result << 8));
        plan.push_back(0);
    }
    for (uint32_t i = 0; i < out.handle_programs.size(); ++i)
        if (out.handle_programs[i] == plan) return i;
    out.handle_programs.push_back(std::move(plan));
    return Word(out.handle_programs.size() - 1u);
}

void MaxwellTranslator::FinishResources() {
    if (bindings.size() > 256u) { Reject("descriptor capacity"); return; }
    for (auto& res : bindings) {
        auto& b = res.spec;
        if (b.handle_program == UINT32_MAX) continue;
        uint32_t anchor = Value::None;
        b.handle_program = HandleProgram(b.handle_program, anchor);
        if (b.handle_program == UINT32_MAX) { Reject("nonuniform image address"); return; }
        b.cbuf_index = anchor >> 16;
        b.cbuf_offset = anchor & 65535u;
    }
    m.Prune();
    for (auto x : constant_ranges) {
        if (!m.Live(x.load)) continue;
        auto& n = out.cbuf_used_sizes[x.bank];
        n = std::max(n, x.end);
    }
    std::erase_if(bindings, [&](Resource& res) {
        if (res.var && !m.Live(res.var)) { m.DropVariable(res.var); res.var = 0; }
        if (res.wide_alias && !m.Live(res.wide_alias)) { m.DropVariable(res.wide_alias); res.wide_alias = 0; }
        if (res.u16_alias && !m.Live(res.u16_alias)) { m.DropVariable(res.u16_alias); res.u16_alias = 0; }
        if (res.u8_alias && !m.Live(res.u8_alias)) { m.DropVariable(res.u8_alias); res.u8_alias = 0; }
        return !res.var && !res.wide_alias && !res.u16_alias && !res.u8_alias;
    });
    out.ssbo_count = 0;
    std::sort(bindings.begin(), bindings.end(), [](const auto& a, const auto& b) {
        constexpr unsigned priority[]{0, 1, 4, 5, 2, 3};
        if (a.spec.type != b.spec.type) return priority[a.spec.type] < priority[b.spec.type];
        if (a.table_index != b.table_index) return a.table_index < b.table_index;
        if (a.spec.cbuf_index != b.spec.cbuf_index) return a.spec.cbuf_index < b.spec.cbuf_index;
        if (a.spec.indirect_offset != b.spec.indirect_offset)
            return a.spec.indirect_offset < b.spec.indirect_offset;
        return a.spec.cbuf_offset < b.spec.cbuf_offset;
    });
    out.bindings.reserve(bindings.size());
    for (auto& res : bindings) {
        auto& b = res.spec;
        b.binding = link_.first_binding + Word(out.bindings.size());
        b.stage_mask = StageMask(Stage());
        if (res.var) m.Binding(res.var, link_.set, b.binding);
        if (res.wide_alias) m.Binding(res.wide_alias, link_.set, b.binding);
        if (res.u16_alias) m.Binding(res.u16_alias, link_.set, b.binding);
        if (res.u8_alias) m.Binding(res.u8_alias, link_.set, b.binding);
        if (b.type == 1u) {
            const Id vars[4]{res.var, res.wide_alias, res.u16_alias, res.u8_alias};
            unsigned live_cnt = 0;
            for (Id v : vars) if (v) ++live_cnt;
            for (unsigned vi = 0; vi < 4; ++vi) {
                const Id v = vars[vi];
                if (!v) continue;
                if (live_cnt >= 2u) m.Decorate(v, Decoration::Aliased);
                if (!b.is_written) {
                    m.Decorate(v, Decoration::NonWritable);
                } else if (has_device_barrier || (res.is_atomic && vi < 2u)) {
                    m.Decorate(v, Decoration::Coherent);
                }
            }
        }
        out.cbuf_mask |= 1u << b.cbuf_index;
        if (b.handle_program != UINT32_MAX) {
            if (!descriptor::ScanPlan(out.handle_programs[b.handle_program], &out.cbuf_mask,
                                      &out.cbuf_used_sizes[0], nullptr)) {
                Reject("corrupt descriptor recipe");
                return;
            }
        } else if (b.type != 0u) {
            auto& n = out.cbuf_used_sizes[b.cbuf_index];
            if (IsBindlessCbufTableBinding(b) && b.cbuf_offset == kBindlessCbufSelfTableOffset)
                n = 65536u;
            else
                n = std::max(n, b.cbuf_offset + DescriptorBindingCbufSpanBytes(b));
        }
        if (b.has_secondary) {
            out.cbuf_mask |= 1u << b.sec_cbuf_index;
            auto& n = out.cbuf_used_sizes[b.sec_cbuf_index];
            n = std::max(n, b.sec_cbuf_offset + 4u);
        }
        if (b.type == 2u) ++out.texture_count;
        if (b.type == 3u) ++out.image_count;
        if (b.type == 1u) {
            ++out.ssbo_count;
            if (b.indirect_offset == UINT32_MAX) {
                out.mapped_ssbo_slots.push_back({uint16_t(b.cbuf_index), b.cbuf_offset, b.indirect_offset});
                out.mapped_ssbo_keys.push_back((uint64_t(b.cbuf_index) << 32) | b.cbuf_offset);
            }
        }
        out.bindings.push_back(b);
    }
    if (Stage() == ProgramStage::Compute) MarkBareComputeSsboBindings(out.bindings);
}

// -----------------------------------------------------------------------------
// Graphics Inputs / Outputs / Geometry / Tessellation / Fragment
// -----------------------------------------------------------------------------
Id MaxwellTranslator::Varying(unsigned component, bool output, bool centroid, bool flat,
                               unsigned qualifier_override) {
    if (component >= 128u) { Reject("varying offset"); return zero; }
    Id& var = output ? io.varying_out[component] : io.interpolants[component];
    if (!var) {
        const auto sc = output ? Storage::Output : Storage::Input;
        var = m.Variable(sc, m.F32);
        if (output) m.InitialStore(var, m.Real((component & 3u) == 3u ? 1.0f : 0.0f));
        m.Decorate(var, Decoration::Location, component / 4u);
        m.Decorate(var, Decoration::Component, component % 4u);
        const auto qualifier = qualifier_override != UINT32_MAX
            ? qualifier_override
            : ((link_.interpolation[component / 16u] >> ((component % 16u) * 2u)) & 3u);
        if (flat || qualifier == 1u) m.Decorate(var, Decoration::Flat);
        else {
            if (qualifier == 3u) m.Decorate(var, Decoration::NoPerspective);
            if (centroid && !output) io.centroid[component] = true;
        }
    }
    return var;
}

Id MaxwellTranslator::ReadVertex(unsigned offset, Id vertex) {
    const Id valid = m.Compare(Op::OpULessThan, vertex, K(io.input_vertices));
    const Id idx = m.Select(valid, vertex, zero);
    Id addr;
    if (offset >= 0x70u && offset < 0x80u) {
        if (!io.position_in)
            io.position_in = m.Builtin(Builtin::Position, m.Array(m.Vector(m.F32, 4), io.input_vertices));
        addr = m.Access(Storage::Input, m.F32, io.position_in, idx, K((offset - 0x70u) / 4u));
    } else if (offset >= 0x80u && offset < 0x280u) {
        auto& var = io.interpolants[(offset - 0x80u) / 4u];
        if (!var) {
            var = m.Variable(Storage::Input, m.Array(m.F32, io.input_vertices));
            m.Decorate(var, Decoration::Location, (offset - 0x80u) / 16u);
            m.Decorate(var, Decoration::Component, (offset / 4u) % 4u);
        }
        addr = m.Access(Storage::Input, m.F32, var, idx);
    } else if (offset == 0x60u) {
        return StateId(Builtin::PrimitiveId);
    } else {
        Reject("primitive vertex input");
        return zero;
    }
    return m.Select(valid, ToU(m.Expr(m.F32, Op::OpLoad, addr)), zero);
}

Id MaxwellTranslator::AttributeWord(unsigned offset, Id vertex) {
    if (Stage() == ProgramStage::Geometry) return ReadVertex(offset, vertex);
    if (Stage() != ProgramStage::Vertex && Stage() != ProgramStage::VertexA) {
        Reject("vertex source stage");
        return zero;
    }
    if (offset == 0x2f8u) {
        m.Require(Capability::DrawParameters);
        return Minus(StateId(Builtin::InstanceIndex), StateId(Builtin::BaseInstance));
    }
    if (offset == 0x2fcu) return StateId(Builtin::VertexIndex);
    if (offset < 0x80u || offset >= 0x280u) { Reject("vertex input"); return zero; }
    const auto location = (offset - 0x80u) / 16u, component = (offset / 4u) % 4u;
    const auto* env = input_.env;
    const auto field = env && env->has_vtx_attribs ? env->vtx_attrib_regs[location] : 0u;
    const auto kind = (field >> 27) & 7u;
    const auto base = kind == 3u ? m.S32 : kind == 4u ? m.U32 : m.F32;
    const auto type = m.Vector(base, 4);
    auto& var = io.attributes[location];
    if (!var) {
        var = m.Variable(Storage::Input, type);
        m.Decorate(var, Decoration::Location, location);
    }
    return ToU(m.Extract(base, m.Expr(type, Op::OpLoad, var), component));
}

void MaxwellTranslator::ExportWord(unsigned offset, Id bits) {
    Id addr = 0;
    Id type = m.F32;
    if (offset >= 0x70u && offset < 0x80u) {
        if (!io.position) {
            io.position = m.Builtin(Builtin::Position, m.Vector(m.F32, 4), Storage::Output);
            m.InitialStore(io.position, m.DefaultPosition());
        }
        addr = m.Access(Storage::Output, m.F32, io.position, K((offset - 0x70u) / 4u));
    } else if (offset >= 0x80u && offset < 0x280u) {
        addr = Varying((offset - 0x80u) / 4u, true);
    } else if (offset == 0x6cu) {
        if (!io.point) io.point = m.Builtin(Builtin::PointSize, m.F32, Storage::Output);
        addr = io.point;
    } else if (offset == 0x64u || offset == 0x68u) {
        const bool layer = offset == 0x64u;
        auto& var = layer ? io.layer : io.viewport;
        type = m.S32;
        if (!var) {
            if (Stage() != ProgramStage::Geometry)
                m.Require(layer ? Capability::ShaderLayer : Capability::ShaderViewportIndex);
            else
                m.Require(layer ? Capability::Geometry : Capability::MultiViewport);
            var = m.Builtin(layer ? Builtin::Layer : Builtin::ViewportIndex, type, Storage::Output);
        }
        if (io.passthrough) {
            auto& saved_var = layer ? io.passthrough_layer : io.passthrough_viewport;
            if (!saved_var) saved_var = m.Variable(Storage::Function, m.S32);
            m.Emit(Op::OpStore, saved_var, m.Cast(type, bits));
        }
        addr = var;
    } else if (offset >= 0x2c0u && offset < 0x2e0u) {
        const auto index = (offset - 0x2c0u) / 4u;
        if (!io.clips) {
            m.Require(Capability::ClipDistance);
            io.clip_count = std::bit_width((io.header[18] & 255u) | (1u << index));
            io.clips = m.Builtin(Builtin::ClipDistance, m.Array(m.F32, io.clip_count), Storage::Output);
        }
        if (index >= io.clip_count) { Reject("clip distance extent"); return; }
        addr = m.Access(Storage::Output, m.F32, io.clips, K(index));
    } else if (offset == 0x3a0u && io.passthrough) {
        m.Emit(Op::OpStore, io.viewport_mask, bits);
        return;
    } else if (offset == 0x5cu) {
        return;
    } else {
        unsigned leg_vec = 0, leg_comp = 0;
        if (DecodeLegacyVarying(offset, leg_vec, leg_comp)) {
            int8_t loc = link_.legacy_map ? (*link_.legacy_map)[leg_vec] : -1;
            if (loc < 0) {
                uint32_t used = 0u;
                const auto* hbytes = reinterpret_cast<const uint8_t*>(io.header.data());
                for (unsigned l = 0; l < 32u; ++l) {
                    const uint8_t nib = (hbytes[54u + (l >> 1)] >> ((l & 1u) * 4u)) & 0xFu;
                    const uint8_t imap = (link_.interpolation[l >> 2] >> ((l & 3u) * 8u)) & 0xFFu;
                    if (nib != 0u || imap != 0u || io.varying_out[l * 4u] || io.varying_out[l * 4u + 1u] ||
                        io.varying_out[l * 4u + 2u] || io.varying_out[l * 4u + 3u]) {
                        used |= (1u << l);
                    }
                }
                if (link_.legacy_map) {
                    for (int8_t mapped : *link_.legacy_map) {
                        if (mapped >= 0 && mapped < 32) used |= (1u << static_cast<unsigned>(mapped));
                    }
                }
                for (int l = 0; l < 32; ++l) {
                    if ((used & (1u << static_cast<unsigned>(l))) == 0u) {
                        loc = static_cast<int8_t>(l);
                        break;
                    }
                }
                if (loc < 0) { Reject("legacy varying overflow"); return; }
                if (link_.legacy_map) (*link_.legacy_map)[leg_vec] = loc;
            }
            const unsigned qual = (link_.legacy_interp[leg_vec] >> (leg_comp * 2u)) & 3u;
            addr = Varying(static_cast<unsigned>(loc) * 4u + leg_comp, true, false, false, qual);
        } else {
            char msg[48];
            std::snprintf(msg, sizeof(msg), "vertex export off=0x%x", offset);
            Reject(msg);
            return;
        }
    }
    m.Emit(Op::OpStore, addr, m.Cast(type, bits));
}

void MaxwellTranslator::TessModes() {
    m.Require(Capability::Tessellation);
    const auto* env = input_.env;
    if (Stage() == ProgramStage::TessControl) {
        out.invocations = io.header[2] >> 24;
        io.input_vertices = env && env->patch_vertices ? env->patch_vertices : out.invocations;
        if (!out.invocations || out.invocations > 32u || io.input_vertices > 32u) {
            Reject("patch control points");
            return;
        }
        m.Execution(Mode::OutputVertices, out.invocations);
        return;
    }
    io.input_vertices = link_.control_vertices;
    if (!io.input_vertices) io.input_vertices = env && env->patch_vertices ? env->patch_vertices : 3u;
    if (io.input_vertices > 32u) { Reject("patch evaluation points"); return; }
    const auto params = env ? env->tess_params : 0x301u;
    switch (params & 3u) {
    case 0: m.Execution(Mode::Isolines); break;
    case 1: m.Execution(Mode::Triangles); break;
    case 2: m.Execution(Mode::Quads); break;
    default: Reject("tessellation domain"); return;
    }
    switch ((params >> 4) & 3u) {
    case 0: m.Execution(Mode::SpacingEqual); break;
    case 1: m.Execution(Mode::SpacingFractionalOdd); break;
    case 2: m.Execution(Mode::SpacingFractionalEven); break;
    default: Reject("tessellation spacing"); return;
    }
    const unsigned primitive = (params >> 8) & 3u;
    m.Execution(primitive == 2u ? Mode::VertexOrderCw : Mode::VertexOrderCcw);
    if (!primitive) m.Execution(Mode::PointMode);
}

void MaxwellTranslator::PatchAccess(unsigned offset, Id vertex, bool store, bool patch,
                                    bool output, unsigned index) {
    const auto sc = output ? Storage::Output : Storage::Input;
    Id ptr = 0;
    Id valid_out = 0;
    if (patch && offset < 24u) {
        const bool outer = offset < 16u;
        auto& var = outer ? io.tess_outer : io.tess_inner;
        if (!var) {
            var = m.Builtin(outer ? Builtin::TessLevelOuter : Builtin::TessLevelInner,
                            m.Array(m.F32, outer ? 4u : 2u), sc);
            m.Decorate(var, Decoration::Patch);
        }
        ptr = m.Access(sc, m.F32, var, K((offset % 16u) / 4u));
    } else if (patch && offset >= 32u && offset < 512u) {
        const unsigned slot = (offset - 32u) / 4u;
        auto& var = output ? io.patch_out[slot] : io.patch_in[slot];
        if (!var) {
            var = m.Variable(sc, m.F32);
            m.Decorate(var, Decoration::Patch);
            m.Decorate(var, Decoration::Location, slot / 4u);
            m.Decorate(var, Decoration::Component, slot % 4u);
        }
        ptr = var;
    } else if (patch) {
        Reject("patch attribute");
        return;
    } else if (!store && (offset == 0x2f0u || offset == 0x2f4u)) {
        if (Stage() != ProgramStage::TessEvaluation) { Reject("tessellation coordinates"); return; }
        if (!io.tess_coord) io.tess_coord = m.Builtin(Builtin::TessCoord, m.Vector(m.F32, 3));
        ptr = m.Access(Storage::Input, m.F32, io.tess_coord, K((offset - 0x2f0u) / 4u));
    } else if (!output) {
        Write(ins.D() + index, {ReadVertex(offset, vertex)});
        return;
    } else if (Stage() != ProgramStage::TessControl) {
        Reject("patch output stage");
        return;
    } else if (offset >= 0x70u && offset < 0x80u) {
        if (!io.position)
            io.position = m.Builtin(Builtin::Position, m.Array(m.Vector(m.F32, 4), out.invocations), sc);
        Id out_vertex = 0;
        if (store) {
            // Hardware AST in TCS always writes the current invocation's output vertex (vertex reg is RZ).
            out_vertex = StateId(Builtin::InvocationId);
        } else {
            valid_out = m.Compare(Op::OpULessThan, vertex, K(out.invocations));
            out_vertex = m.Select(valid_out, vertex, zero);
        }
        ptr = m.Access(sc, m.F32, io.position, out_vertex, K((offset - 0x70u) / 4u));
    } else if (offset >= 0x80u && offset < 0x280u) {
        auto& var = io.varying_out[(offset - 0x80u) / 4u];
        if (!var) {
            var = m.Variable(sc, m.Array(m.F32, out.invocations));
            m.Decorate(var, Decoration::Location, (offset - 0x80u) / 16u);
            m.Decorate(var, Decoration::Component, (offset / 4u) % 4u);
        }
        Id out_vertex = 0;
        if (store) {
            // Hardware AST in TCS always writes the current invocation's output vertex (vertex reg is RZ).
            out_vertex = StateId(Builtin::InvocationId);
        } else {
            valid_out = m.Compare(Op::OpULessThan, vertex, K(out.invocations));
            out_vertex = m.Select(valid_out, vertex, zero);
        }
        ptr = m.Access(sc, m.F32, var, out_vertex);
    } else {
        Reject("patch control output");
        return;
    }
    if (store) m.Emit(Op::OpStore, ptr, ToF(Read(ins.U<0, 8>() + index).id));
    else {
        Id val = ToU(m.Expr(m.F32, Op::OpLoad, ptr));
        if (valid_out) val = m.Select(valid_out, val, zero);
        Write(ins.D() + index, {val});
    }
}

void MaxwellTranslator::GeometryModes() {
    m.Require(Capability::Geometry);
    const auto* env = input_.env;
    unsigned topology = env ? env->topology : 4u;
    if (link_.has_tessellation && env) {
        topology = !(env->tess_params & 0x300u) ? 0u : !(env->tess_params & 3u) ? 1u : 4u;
    }
    Mode passthrough = Mode::OutputTriangleStrip;
    switch (topology) {
    case 0:
        io.input_vertices = 1;
        m.Execution(Mode::InputPoints);
        passthrough = Mode::OutputPoints;
        break;
    case 1: case 2: case 3:
        io.input_vertices = 2;
        m.Execution(Mode::InputLines);
        passthrough = Mode::OutputLineStrip;
        break;
    case 10: case 11:
        io.input_vertices = 4;
        m.Execution(Mode::InputLinesAdjacency);
        passthrough = Mode::OutputLineStrip;
        break;
    case 12: case 13:
        io.input_vertices = 6;
        m.Execution(Mode::InputTrianglesAdjacency);
        break;
    default:
        io.input_vertices = 3;
        m.Execution(Mode::Triangles);
        break;
    }
    io.passthrough = (io.header[0] & (1u << 24)) != 0;
    const auto invocations = io.header[2] >> 24;
    const auto count = io.passthrough ? io.input_vertices : (io.header[4] & 4095u);
    if (!invocations || invocations > 32u || !count || count > 1024u) {
        Reject("geometry limits");
        return;
    }
    m.Execution(Mode::Invocations, invocations);
    m.Execution(Mode::OutputVertices, count);
    if (io.passthrough) {
        m.Execution(passthrough);
        io.viewport_mask = m.Variable(Storage::Function, m.U32);
        m.Emit(Op::OpStore, io.viewport_mask, one);
        return;
    }
    switch ((io.header[3] >> 24) & 15u) {
    case 1: m.Execution(Mode::OutputPoints); break;
    case 6: m.Execution(Mode::OutputLineStrip); break;
    case 7: m.Execution(Mode::OutputTriangleStrip); break;
    default: Reject("geometry output type"); break;
    }
}

void MaxwellTranslator::PassThrough() {
    const Id mask = m.Expr(m.U32, Op::OpLoad, io.viewport_mask);
    const auto emit = m.Fresh(), merge = m.Fresh();
    const Id visible = Test(And(mask, one));
    m.Emit(Op::OpSelectionMerge, merge, spv::SelectionControlMask::MaskNone);
    m.Emit(Op::OpBranchConditional, visible, emit, merge);
    m.Emit(Op::OpLabel, emit);
    const auto first = io.input_vertices == 4u ? 1u : 0u;
    const auto step = io.input_vertices == 6u ? 2u : 1u;
    for (unsigned v = first; v < io.input_vertices - first; v += step) {
        auto forward = [&](unsigned address) { ExportWord(address, ReadVertex(address, K(v))); };
        for (unsigned i = 0; i < 4u; ++i) forward(0x70u + i * 4u);
        for (unsigned i = 0; i < 128u; ++i)
            if ((link_.interpolation[i / 16u] >> (2u * (i % 16u))) & 3u) forward(0x80u + i * 4u);
        if (io.passthrough_layer && io.layer)
            m.Emit(Op::OpStore, io.layer, m.Expr(m.S32, Op::OpLoad, io.passthrough_layer));
        if (io.passthrough_viewport && io.viewport)
            m.Emit(Op::OpStore, io.viewport, m.Expr(m.S32, Op::OpLoad, io.passthrough_viewport));
        ExportPosition();
        m.Emit(Op::OpEmitVertex);
    }
    m.Emit(Op::OpEndPrimitive);
    m.Emit(Op::OpBranch, merge);
    m.Emit(Op::OpLabel, merge);
}

Id MaxwellTranslator::FragmentInput(unsigned addr, bool centroid, bool flat, Id* raw_out) {
    const auto coord = [&](unsigned index) {
        const auto type = m.Vector(m.F32, 4);
        if (!io.frag_coord) io.frag_coord = m.Builtin(Builtin::FragCoord, type);
        return m.Extract(m.F32, m.Expr(type, Op::OpLoad, io.frag_coord), index);
    };
    auto finish = [&](Id ret) {
        if (raw_out) *raw_out = ret;
        return ret;
    };
    if (addr >= 0x70u && addr < 0x80u) {
        const Id value = coord((addr - 0x70u) / 4u);
        if (addr == 0x7cu) io.inv_w.emplace_back(value, centroid);
        return finish(value);
    }
    if (addr == 0x3fcu) {
        if (!io.facing) io.facing = m.Builtin(Builtin::FrontFacing, m.Bool);
        return finish(ToF(m.Select(m.Expr(m.Bool, Op::OpLoad, io.facing), K(UINT32_MAX), zero)));
    }
    if (addr == 0x2e0u || addr == 0x2e4u) {
        const auto type = m.Vector(m.F32, 2);
        if (!io.point_coord) io.point_coord = m.Builtin(Builtin::PointCoord, type);
        return finish(m.Extract(m.F32, m.Expr(type, Op::OpLoad, io.point_coord), (addr - 0x2e0u) / 4u));
    }
    if (addr == 0x60u && link_.primitive_id_location != UINT32_MAX) {
        if (!io.primitive) {
            io.primitive = m.Variable(Storage::Input, m.U32);
            m.Decorate(io.primitive, Decoration::Location, link_.primitive_id_location);
            m.Decorate(io.primitive, Decoration::Flat);
        }
        return finish(ToF(m.Expr(m.U32, Op::OpLoad, io.primitive)));
    }
    if (addr == 0x60u || addr == 0x64u) {
        Id& var = addr == 0x60u ? io.primitive : io.layer_in;
        if (!var) {
            m.Require(Capability::Geometry);
            var = m.Builtin(addr == 0x60u ? Builtin::PrimitiveId : Builtin::Layer, m.S32);
            m.Decorate(var, Decoration::Flat);
        }
        return finish(ToF(m.Expr(m.S32, Op::OpLoad, var)));
    }
    unsigned slot = 0;
    unsigned qualifier = 0;
    if (addr >= 0x80u && addr < 0x280u) {
        slot = (addr - 0x80u) / 4u;
        qualifier = (link_.interpolation[slot / 16u] >> ((slot % 16u) * 2u)) & 3u;
    } else {
        unsigned leg_vec = 0, leg_comp = 0;
        if (!DecodeLegacyVarying(addr, leg_vec, leg_comp)) {
            Reject("fragment input");
            return finish(m.Real(0.0f));
        }
        const int8_t loc = link_.legacy_map ? (*link_.legacy_map)[leg_vec] : -1;
        if (loc < 0) return finish(m.Real(leg_comp == 3u ? 1.0f : 0.0f));
        slot = static_cast<unsigned>(loc) * 4u + leg_comp;
        qualifier = (link_.legacy_interp[leg_vec] >> (leg_comp * 2u)) & 3u;
    }
    if (link_.producer && !((*link_.producer)[slot / 32u] & (1u << (slot % 32u))))
        return finish(m.Real((slot & 3u) == 3u ? 1.0f : 0.0f));
    const bool prim_flat = ((link_.flat_mask[slot / 32u] >> (slot % 32u)) & 1u) != 0;
    const Id var = Varying(slot, false, centroid, flat || prim_flat, qualifier);
    const Id value = m.Expr(m.F32, Op::OpLoad, var);
    if (raw_out) *raw_out = value;
    if (qualifier == 2u && !flat) {
        const Id numerator = m.Precise(m.Binary(Op::OpFMul, value, coord(3)));
        io.numerators.push_back({numerator, value, centroid});
        return numerator;
    }
    return value;
}

void MaxwellTranslator::ExportFragment() {
    const auto color_map = io.header[18];
    const auto flags = io.header[19];
    unsigned reg = 0;
    for (unsigned i = 0; i < 8u; ++i) {
        const auto mask = (color_map >> (i * 4u)) & 15u;
        if (!mask) continue;
        auto& var = io.colors[i];
        if (!var) {
            var = m.Variable(Storage::Output, m.Vector(m.F32, 4));
            m.Decorate(var, Decoration::Location, i);
        }
        Id channels[4];
        for (unsigned j = 0; j < 4u; ++j)
            channels[j] = (mask & (1u << j)) ? ToF(Read(reg + j).id) : m.Real(j == 3u ? 1.0f : 0.0f);
        m.Emit(Op::OpStore, var, VectorOf(m.F32, channels, 4));
        reg += 4u;
    }
    if (flags & 1u) {
        if (!io.samples) io.samples = m.Builtin(Builtin::SampleMask, m.Array(m.S32, 1), Storage::Output);
        m.Emit(Op::OpStore, m.Access(Storage::Output, m.S32, io.samples, zero), ToI(Read(reg).id));
    }
    if (flags & 2u) {
        if (!io.depth) {
            io.depth = m.Builtin(Builtin::FragDepth, m.F32, Storage::Output);
            m.Execution(Mode::DepthReplacing);
        }
        m.Emit(Op::OpStore, io.depth, ToF(Read(reg + 1u).id));
    }
}

void MaxwellTranslator::ExportPosition() {
    if (!link_.raster_source || !io.position) return;
    const auto* env = input_.env;
    const auto load = [&](unsigned i) {
        return m.Expr(m.F32, Op::OpLoad, m.Access(Storage::Output, m.F32, io.position, K(i)));
    };
    const auto store = [&](unsigned i, Id x) {
        m.Emit(Op::OpStore, m.Access(Storage::Output, m.F32, io.position, K(i)), x);
    };
    if (env && env->y_negate) store(1, m.Unary(Op::OpFNegate, load(1)));
    if (!env || !env->depth_zero_to_one) {
        const Id sum = m.Binary(Op::OpFAdd, load(2), load(3));
        store(2, m.Binary(Op::OpFMul, sum, m.Real(0.5f)));
    }
}

void MaxwellTranslator::Feedback() {
    const auto& env = *input_.env;
    m.Require(Capability::TransformFeedback);
    m.Execution(Mode::Xfb);
    std::array<bool, 256> used{};
    for (unsigned b = 0; b < 4u; ++b) {
        auto count = env.xfb_varying_count[b];
        if (!count) continue;
        const auto stride = env.xfb_stride[b];
        if (count > 128u || stride < count * 4u || (stride % 4u) || env.xfb_stream[b]) {
            Reject("transform feedback layout");
            return;
        }
        auto attribute = [&](unsigned j) { return (env.xfb_layout[b][j / 4u] >> (8u * (j % 4u))) & 255u; };
        for (unsigned i = 0; i < count; ++i) {
            const auto a = attribute(i);
            if (a == 0xffu) continue;
            Id var = 0;
            unsigned width = 1u;
            if (a >= 32u && a < 160u) var = io.varying_out[a - 32u];
            else if (a == 28u) { var = io.position; width = 4u; }
            else if (a == 27u) var = io.point;
            else if (a == 25u) var = io.layer;
            else if (a == 26u) var = io.viewport;
            if (!var || i + width > count || used[a]) { Reject("transform feedback varying"); return; }
            for (unsigned j = 0; j < width; ++j) {
                if (attribute(i + j) != a + j) { Reject("transform feedback swizzle"); return; }
                used[a + j] = true;
            }
            m.Decorate(var, Decoration::XfbBuffer, b);
            m.Decorate(var, Decoration::XfbStride, stride);
            m.Decorate(var, Decoration::Offset, 4u * i);
            i += width - 1u;
        }
    }
}

void MaxwellTranslator::Epilogue() {
    if (Stage() == ProgramStage::Fragment) ExportFragment();
    if (Stage() == ProgramStage::Vertex || Stage() == ProgramStage::VertexA ||
        Stage() == ProgramStage::TessEvaluation) {
        ExportPosition();
    }
    if (io.passthrough) PassThrough();
}

void MaxwellTranslator::Discard() {
    if (Stage() != ProgramStage::Fragment) { Reject("discard stage"); return; }
    const Id test = Combine(guard, 0, EvalFlowTestExact(ins.FlowTest()));
    if (test == m.False) return;
    m.Extension("SPV_EXT_demote_to_helper_invocation");
    m.Require(Capability::DemoteToHelperInvocationEXT);
    if (test == m.True) {
        m.Emit(Op::OpDemoteToHelperInvocationEXT);
        return;
    }
    const Id yes = m.Fresh(), merge = m.Fresh();
    m.Emit(Op::OpSelectionMerge, merge, spv::SelectionControlMask::MaskNone);
    m.Emit(Op::OpBranchConditional, test, yes, merge);
    m.Emit(Op::OpLabel, yes);
    m.Emit(Op::OpDemoteToHelperInvocationEXT);
    m.Emit(Op::OpBranch, merge);
    m.Emit(Op::OpLabel, merge);
}

// -----------------------------------------------------------------------------
// Float / Half / Double / Conversion Helpers
// -----------------------------------------------------------------------------
Id MaxwellTranslator::Flush(Id v) {
    if (m.Flushed(v) == v) return v;
    const Id bits = ToU(v);
    if (const Id cached = m.Flushed(bits)) return ToF(cached);
    const Id tiny = m.Compare(Op::OpULessThan, And(bits, K(0x7fffffffu)), K(0x00800000u));
    const Id result = m.Select(tiny, And(bits, K(0x80000000u)), bits);
    m.MarkFlushed(bits, result);
    return ToF(result);
}

Id MaxwellTranslator::ClampUnit(Id v) {
    const auto nan = m.Expr(m.Bool, Op::OpIsNan, v);
    const Id z = m.Real(0.0f);
    return m.Select(nan, z, m.Ext(m.F32, GLSLstd450FClamp, v, z, m.Real(1.0f)));
}

Id MaxwellTranslator::Ordered(Id a, Id b, unsigned cmp) {
    switch (cmp) {
    case 0: return m.False;
    case 7: return Inv(Ordered(a, b, 8u));
    case 8: return Combine(m.Expr(m.Bool, Op::OpIsNan, a), 1, m.Expr(m.Bool, Op::OpIsNan, b));
    case 15: return m.True;
    default: break;
    }
    if (m.Known(b) && !(m.Bits(b) & 0x7fffffffu) && m.Type(a) == m.F32) {
        const Id bits = ToU(a);
        const Id mag = And(bits, K(0x7fffffffu));
        const Id neg = m.Compare(Op::OpSLessThan, ToI(bits), ToI(zero));
        const Id nan = m.Compare(Op::OpUGreaterThan, mag, K(0x7f800000u));
        const Id nz = Test(mag);
        Id answer;
        switch (cmp & 7u) {
        case 1: answer = Combine(neg, 0, nz); break;
        case 2: answer = Inv(nz); break;
        case 3: answer = Combine(neg, 1, Inv(nz)); break;
        case 4: answer = Combine(Inv(neg), 0, nz); break;
        case 5: answer = nz; break;
        default: answer = Inv(Combine(neg, 0, nz)); break;
        }
        return m.Select(nan, (cmp & 8u) ? m.True : m.False, answer);
    }
    constexpr Op ops[2][6]{
        {Op::OpFOrdLessThan, Op::OpFOrdEqual, Op::OpFOrdLessThanEqual,
         Op::OpFOrdGreaterThan, Op::OpFOrdNotEqual, Op::OpFOrdGreaterThanEqual},
        {Op::OpFUnordLessThan, Op::OpFUnordEqual, Op::OpFUnordLessThanEqual,
         Op::OpFUnordGreaterThan, Op::OpFUnordNotEqual, Op::OpFUnordGreaterThanEqual}
    };
    return m.Compare(ops[cmp >> 3][(cmp & 7u) - 1u], a, b);
}

Id MaxwellTranslator::HalfWord(Id bits, bool high) {
    const auto halves = m.Cast(m.Vector(m.F16(), 2), bits);
    return m.Expr(m.F32, Op::OpFConvert, m.Extract(m.F16(), halves, high ? 1u : 0u));
}

Id MaxwellTranslator::PackHalf(Id low, Id high, unsigned round) {
    if (!round) {
        const auto pair = m.Expr(m.Vector(m.F32, 2), Op::OpCompositeConstruct, low, high);
        return ToU(m.Expr(m.Vector(m.F16(), 2), Op::OpFConvert, pair));
    }
    auto encode = [&](Id value) {
        const Id bits = ToU(value);
        const Id mag = And(bits, K(0x7fffffffu));
        const Id sign = And(Shr(bits, K(16)), K(0x8000u));
        const Id normal = m.Compare(Op::OpUGreaterThanEqual, mag, K(0x38800000u));
        const Id biased = Minus(Shr(mag, K(13)), K(112u << 10));
        const Id exponent = Shr(mag, K(23));
        const Id shift = m.Ext(m.U32, GLSLstd450UMin, Minus(K(126), exponent), K(24));
        const Id mantissa = Or(And(mag, K(0x7fffffu)), K(0x800000u));
        const Id denorm = Shr(mantissa, shift);
        Id magnitude = m.Ext(m.U32, GLSLstd450UMin, m.Select(normal, biased, denorm), K(0x7bffu));
        if (round != 3u) {
            const Id lost = And(m.Select(normal, mag, mantissa),
                                m.Select(normal, K(8191), Minus(Shl(one, shift), one)));
            const Id beyond = m.Compare(Op::OpUGreaterThan, mag, K(0x477fe000u));
            const Id up = round == 1u ? Test(sign) : Inv(Test(sign));
            const Id inexact = Combine(beyond, 1, Combine(Test(mag), 0, Test(lost)));
            magnitude = Plus(magnitude, Flag(Combine(up, 0, inexact)));
        }
        const Id inf = K(0x7f800000u);
        const Id result = Or(sign, m.Select(m.Compare(Op::OpIEqual, mag, inf), K(0x7c00u), magnitude));
        return m.Select(m.Compare(Op::OpUGreaterThan, mag, inf), K(0x7fffu), result);
    };
    return Or(encode(low), Shl(encode(high), K(16)));
}

Id MaxwellTranslator::RoundIntegral(Id v, unsigned round) {
    constexpr GLSLstd450 ops[]{GLSLstd450RoundEven, GLSLstd450Floor, GLSLstd450Ceil, GLSLstd450Trunc};
    return m.Ext(m.F32, ops[round & 3u], v);
}

Id MaxwellTranslator::Directed(Id exact, unsigned round, Id tail) {
    const Id value = m.Precise(m.Expr(m.F32, Op::OpFConvert, exact));
    if (!round) return value;
    const Id back = m.Precise(m.Expr(m.F64(), Op::OpFConvert, value));
    const Id negative = m.Compare(Op::OpSLessThan, ToI(value), ToI(zero));
    Id high = m.Compare(Op::OpFOrdGreaterThan, back, exact);
    Id low = m.Compare(Op::OpFOrdLessThan, back, exact);
    if (tail) {
        const Id tie = m.Compare(Op::OpFOrdEqual, back, exact);
        const Id z = m.Bits64(m.F64(), 0);
        high = m.Select(tie, m.Compare(Op::OpFOrdLessThan, tail, z), high);
        low = m.Select(tie, m.Compare(Op::OpFOrdGreaterThan, tail, z), low);
    }
    const Id step = m.Select(negative, K(UINT32_MAX), one);
    const Id adjustment = round == 1u ? m.Select(high, Neg(step), zero) :
                          round == 2u ? m.Select(low, step, zero) :
                          m.Select(m.Select(negative, low, high), K(UINT32_MAX), zero);
    return ToF(Plus(ToU(value), adjustment));
}

Id MaxwellTranslator::DirectedSum(Id lhs, Id rhs, unsigned round) {
    const auto diff = [&](Id x, Id y) { return m.Precise(m.Binary(Op::OpFSub, x, y)); };
    const Id sum = m.Precise(m.Binary(Op::OpFAdd, lhs, rhs));
    const Id b = diff(sum, lhs);
    const Id a = diff(sum, b);
    const Id tail = m.Precise(m.Binary(Op::OpFAdd, diff(lhs, a), diff(rhs, b)));
    const Id rounded = Directed(sum, round, tail);
    if (round != 1u) return rounded;
    const Id z = m.Bits64(m.F64(), 0);
    const Id both = Or(ToU(m.Expr(m.F32, Op::OpFConvert, lhs)), ToU(m.Expr(m.F32, Op::OpFConvert, rhs)));
    const Id signed_zero = And(both, K(0x80000000u));
    return m.Select(m.Compare(Op::OpFOrdEqual, sum, z), ToF(signed_zero), rounded);
}

Id MaxwellTranslator::FromInteger(Id bits, bool sign, unsigned round) {
    if (round) {
        const auto mag = sign ? ToU(m.Ext(m.S32, GLSLstd450SAbs, ToI(bits))) : bits;
        const auto msb = ToU(m.Ext(m.S32, GLSLstd450FindUMsb, mag));
        const auto shift = ToU(m.Ext(m.S32, GLSLstd450SMax, ToI(Minus(msb, K(23))), ToI(zero)));
        const auto clean = And(mag, Shl(K(UINT32_MAX), shift));
        const auto sign_bit = sign ? And(bits, K(0x80000000u)) : zero;
        Id result = ToU(m.Expr(m.F32, Op::OpConvertUToF, clean));
        if (round != 3u) {
            const auto away = round == 1u ? Test(sign_bit) : Inv(Test(sign_bit));
            result = Plus(result, Flag(Combine(away, 0, m.Compare(Op::OpINotEqual, mag, clean))));
        }
        return ToF(Or(result, sign_bit));
    }
    return sign ? m.Expr(m.F32, Op::OpConvertSToF, ToI(bits)) : m.Expr(m.F32, Op::OpConvertUToF, bits);
}

Id MaxwellTranslator::ToInteger(Id v, bool sign, unsigned width, unsigned round, bool nan_zero) {
    const Id value = RoundIntegral(v, round);
    const auto top = width - unsigned(sign);
    const auto limit = uint64_t(1) << top;
    const auto lo = sign ? uint32_t(0 - limit) : 0u;
    const auto hi = uint32_t(limit - 1u);
    const Id low = m.Compare(Op::OpFOrdLessThanEqual, value, m.Real(sign ? -float(limit) : 0.0f));
    const Id high = m.Compare(Op::OpFOrdGreaterThanEqual, value, m.Real(float(limit)));
    const Id nan = m.Expr(m.Bool, Op::OpIsNan, value);
    const Id safe = m.Select(Combine(Combine(low, 1, high), 1, nan), m.Real(0.0f), value);
    const Id raw = sign ? ToU(m.Expr(m.S32, Op::OpConvertFToS, safe)) : m.Expr(m.U32, Op::OpConvertFToU, safe);
    return m.Select(nan, K(nan_zero ? 0u : (1u << (width - 1u))),
                    m.Select(low, K(lo), m.Select(high, K(hi), raw)));
}

// -----------------------------------------------------------------------------
// Images, Textures & Surfaces
// -----------------------------------------------------------------------------
Id MaxwellTranslator::HeapLookup(Id handle, Dim dim, bool array, bool ms, bool depth) {
    if (dim == Dim::Dim1D || dim == Dim::Buffer || (array && dim != Dim::Dim2D && dim != Dim::Cube)) {
        Reject("heap texture dimension");
        return zero;
    }
    if (dim == Dim::Cube && array) m.Require(Capability::SampledCubeArray);
    const unsigned slot = dim == Dim::Cube ? (array ? 5u : 2u) : dim == Dim::Dim3D ? 3u : array ? 1u : 0u;
    m.Require(Capability::ShaderNonUniform);
    m.Require(Capability::SampledImageArrayNonUniformIndexing);
    out.uses_bindless_tic_heap = true;
    auto load = [&](unsigned binding, Id type, Id index) {
        const unsigned img_idx = (binding == 5u) ? 4u : binding;
        const auto view = binding == 4u ? 20u : img_idx + 5u * unsigned(ms) + 10u * unsigned(depth);
        auto& entry = heap[view];
        if (!entry.var) {
            entry.type = type;
            const auto count = binding == 4u ? input_.abi.tsc_slots : input_.abi.tic_slots;
            entry.var = m.Variable(Storage::UniformConstant, m.Array(type, count));
            m.Binding(entry.var, input_.abi.heap_set, binding);
        } else if (entry.type != type) {
            Reject("mixed views on one descriptor array");
            return zero;
        }
        const Id ptr = m.Access(Storage::UniformConstant, type, entry.var, index);
        const Id v = m.Expr(type, Op::OpLoad, ptr);
        m.Decorate(ptr, Decoration::NonUniform);
        m.Decorate(v, Decoration::NonUniform);
        return v;
    };
    const auto type = m.Image(dim, array, ms, false, depth);
    const Id tic = And(handle, K(0xfffffu));
    const Id valid = m.Compare(Op::OpULessThan, tic, K(input_.abi.tic_slots));
    const Id image = load(slot, type, m.Select(valid, tic, zero));
    const Id sampler_type = heap[20].type ? heap[20].type : m.Declare(Op::OpTypeSampler);
    const Id sampler = load(4u, sampler_type, Shr(handle, K(20)));
    const Id combined = m.Expr(m.CombinedSampler(type), Op::OpSampledImage, image, sampler);
    m.Decorate(combined, Decoration::NonUniform);
    return combined;
}

Id MaxwellTranslator::BufferScalar(Value key) {
    const auto* env = input_.env;
    if (!key.Tagged() || !env || !env->tic_pool_gpu_va || !env->translate_va || !env->fastmem_base)
        return m.F32;
    const unsigned bank = key.Bank(), offset = key.Offset();
    const unsigned stage = Stage() == ProgramStage::Fragment ? 1u :
                           Stage() == ProgramStage::Geometry ? 2u :
                           Stage() == ProgramStage::TessControl ? 3u :
                           Stage() == ProgramStage::TessEvaluation ? 4u : 0u;
    if (bank >= 18u || !env->cbuf_ptrs[stage][bank] || offset + 4u > env->cbuf_sizes[stage][bank])
        return m.F32;
    uint32_t handle = 0;
    std::memcpy(&handle, env->cbuf_ptrs[stage][bank] + offset, 4);
    const uint64_t gpu = env->tic_pool_gpu_va + uint64_t(handle & 0xfffffu) * 32u;
    if (gpu < env->tic_pool_gpu_va) return m.F32;
    const auto addr = env->translate_va(gpu, env->translate_user);
    if (addr < 0x100000ull || addr > 0x4000000000ull - 4u) return m.F32;
    uint32_t format = 0;
    std::memcpy(&format, env->fastmem_base + addr, 4);
    uint32_t comp = (format >> 7) & 7u;
    for (uint32_t ch = 0u; ch < 4u; ++ch) {
        const uint32_t src = (format >> (19u + ch * 3u)) & 7u;
        if (src >= 2u && src <= 5u) {
            comp = (format >> (7u + (src - 2u) * 3u)) & 7u;
            break;
        }
    }
    switch (comp) {
    case 3: return m.S32;
    case 4: return m.U32;
    default: return m.F32;
    }
}

namespace {
uint8_t ResourceType(Dim dim, bool array) {
    switch (dim) {
    case Dim::Dim1D: return array ? 1u : 0u;
    case Dim::Dim2D: return array ? 3u : 2u;
    case Dim::Dim3D: return 4u;
    case Dim::Cube: return array ? 6u : 5u;
    default: return 0u;
    }
}
} // namespace

Id MaxwellTranslator::ImageHandle(Value descriptor, Dim dim, bool array, bool ms, bool storage,
                                    bool write, bool depth, bool atomic, Id sampled_type) {
    uint32_t program = UINT32_MAX;
    if (descriptor.id && (!descriptor.Tagged() || descriptor.Bank() >= uniforms.size())) {
        if (!storage && dim != Dim::Dim1D && dim != Dim::Buffer)
            return HeapLookup(descriptor.id, dim, array, ms, depth);
        program = descriptor.id;
        descriptor.source = 0;
    }
    if (!descriptor.Tagged() || descriptor.Bank() >= uniforms.size() || descriptor.Offset() > 65532u) {
        Reject("dynamic image descriptor");
        return zero;
    }
    const bool buffer = dim == Dim::Buffer;
    if (buffer) m.Require(storage ? Capability::ImageBuffer : Capability::SampledBuffer);
    if (dim == Dim::Dim1D) m.Require(storage ? Capability::Image1D : Capability::Sampled1D);
    if (dim == Dim::Cube && array) m.Require(Capability::SampledCubeArray);
    if (storage && !atomic)
        m.Require(write ? Capability::StorageImageWriteWithoutFormat : Capability::StorageImageReadWithoutFormat);
    const auto image = m.Image(dim, array, ms, storage, depth, atomic, sampled_type);
    const auto type = (storage || buffer) ? image : m.CombinedSampler(image);
    const auto kind = (buffer ? 4u : 2u) + unsigned(storage);
    auto found = std::find_if(bindings.begin(), bindings.end(), [&](const Resource& e) {
        return e.spec.type == kind && e.spec.handle_program == program &&
               e.spec.cbuf_index == descriptor.Bank() &&
               e.spec.cbuf_offset == descriptor.Offset() && e.type == type;
    });
    if (found == bindings.end()) {
        auto& r = bindings.emplace_back();
        r.var = m.Variable(Storage::UniformConstant, type);
        r.type = type;
        auto& b = r.spec;
        b.type = kind;
        b.handle_program = program;
        b.cbuf_index = descriptor.Bank();
        b.cbuf_offset = descriptor.Offset();
        b.size_shift = buffer ? 0u : 3u;
        if (atomic) {
            b.img_format = 5u; // R32_UINT
            m.Decorate(r.var, Decoration::Coherent);
        }
        if (!storage) {
            b.tex_type = buffer ? unsigned(sampled_type && sampled_type != m.F32) : ResourceType(dim, array);
        }
        found = bindings.end() - 1;
    }
    found->spec.is_written |= storage && (write || buffer);
    found->spec.is_read |= storage && (!write || atomic) && !buffer;
    if (atomic) return found->var;
    return m.Expr(type, Op::OpLoad, found->var);
}

// -----------------------------------------------------------------------------
// Instruction Translators
// -----------------------------------------------------------------------------
void MaxwellTranslator::ExecLdc() {
    const unsigned bank = ins.U<36, 5>();
    const int32_t offset = ins.I<20, 16>();
    const unsigned mode = ins.U<44, 2>();
    const unsigned size = ins.U<48, 3>();
    if (bank >= 18u || (mode != 0u && mode != 2u) || size > 5u) {
        Reject("constant load mode");
        return;
    }
    const Id reg = Read(ins.A()).id;
    const Id addr = Plus(reg, K(uint32_t(offset)));
    auto load_word = [&](Id idx, Id off) -> Value {
        if (m.Known(idx)) return Ubo(m.Bits(idx), 0, off);
        const Id join = m.Fresh(), fallback = m.Fresh();
        Id cases[36]{}, pairs[38]{};
        for (unsigned i = 0; i < 18u; ++i) {
            cases[2 * i] = i;
            cases[2 * i + 1] = m.Fresh();
        }
        m.Emit(Op::OpSelectionMerge, join, spv::SelectionControlMask::MaskNone);
        m.Switch(idx, fallback, cases);
        for (unsigned i = 0; i < 18u; ++i) {
            pairs[2 * i + 1] = cases[2 * i + 1];
            m.Emit(Op::OpLabel, pairs[2 * i + 1]);
            pairs[2 * i] = Ubo(i, 0, off).id;
            m.Emit(Op::OpBranch, join);
        }
        m.Emit(Op::OpLabel, fallback);
        pairs[36] = zero;
        pairs[37] = fallback;
        m.Emit(Op::OpBranch, join);
        m.Emit(Op::OpLabel, join);
        return {m.Phi(m.U32, pairs)};
    };
    const unsigned n = (size == 5u) ? 2u : 1u;
    for (unsigned j = 0; j < n; ++j) {
        const Id eff_addr = j ? Plus(addr, K(j * 4u)) : addr;
        Value v;
        if (mode == 2u) {
            const Id slot = Plus(K(bank), Shr(eff_addr, K(16)));
            const Id pos = And(eff_addr, K(65535u));
            v = load_word(slot, pos);
        } else {
            v = Ubo(bank, 0, eff_addr);
            if (!j && size == 5u && !m.Known(eff_addr)) {
                v.source = ConstantBase(eff_addr, bank, 0);
            }
        }
        if (size < 4u) {
            const Id pos = Shl(And(eff_addr, K(size >= 2u ? 2u : 3u)), K(3));
            v = {m.Expr(m.U32, (size & 1u) ? Op::OpBitFieldSExtract : Op::OpBitFieldUExtract,
                        v.id, pos, K(size >= 2u ? 16u : 8u))};
        }
        Write(ins.D() + j, v);
    }
}

void MaxwellTranslator::ExecMemory(bool store, Storage space) {
    const bool global = space == Storage::StorageBuffer;
    const bool work = space == Storage::Workgroup;
    const unsigned size = ins.U<48, 3>();
    if (size > 7u || (store && size > 6u)) { Reject("memory size"); return; }
    // Maxwell encoding 7 (U128) is 128 bits (4 x 32-bit words), matching encoding 6.
    const unsigned count = (size >= 6u) ? 4u : (size == 5u ? 2u : 1u);
    if (global && ins.Bit<45>() && (ins.A() & 1u) && ins.A() != 255u) {
        Reject("unaligned 64-bit address reg");
        return;
    }
    const Value a = Read(ins.A());
    if (global && !a.Tagged()) { Reject("unresolved global address"); return; }
    const int32_t disp = (ins.A() == 255u) ? int32_t(ins.U<20, 24>()) : ins.I<20, 24>();
    const Id addr = Plus(a.id, K(uint32_t(disp)));
    const uint32_t source = a.source;

    auto run_path = [&](auto&& self, Id active_guard, uint32_t src_key) -> void {
        if (global && (src_key & Choice)) {
            if (++path_count > 32u) { Reject("descriptor choice depth"); return; }
            const auto ch = base_choices[src_key & ~Choice];
            self(self, Combine(active_guard, 0, ch.condition), ch.yes);
            if (Failed()) return;
            self(self, Combine(active_guard, 0, Inv(ch.condition)), ch.no);
            return;
        }
        const Id base = global ? 0 : Scratch(space);
        if (Failed()) return;
        const bool cond = active_guard != m.True;
        Id fallback[4]{};
        if (cond && !store) {
            for (unsigned i = 0; i < count; ++i) fallback[i] = Read(ins.D() + i).id;
        }
        const Id take = cond ? m.Fresh() : 0, skip = cond ? m.Fresh() : 0, join = cond ? m.Fresh() : 0;
        if (cond) {
            m.Emit(Op::OpSelectionMerge, join, spv::SelectionControlMask::MaskNone);
            m.Emit(Op::OpBranchConditional, active_guard, take, skip);
            m.Emit(Op::OpLabel, take);
        }
        std::array<Value, 4> results{};
        for (unsigned i = 0; i < count; ++i) {
            const Id raw_byte = i ? Plus(addr, K(i * 4u)) : addr;
            Id in_bounds = m.True;
            const Id byte = (space == Storage::Function) ? RebaseLocalByte(raw_byte, in_bounds) : raw_byte;
            if (space == Storage::Function && in_bounds == m.False) {
                if (!store) results[i] = {zero};
                continue;
            }
            const unsigned elem_bytes = (global && store && size < 4u) ? (size >= 2u ? 2u : 1u) : 4u;
            const Id ptr = global ? StorageWord(src_key, byte, store, disp + int32_t(i * 4u), elem_bytes)
                                  : ScratchWord(space, base, byte);
            if (Failed()) return;
            if (store) {
                const Id word = Read(ins.D() + i).id;
                const bool guard_local = (space == Storage::Function && in_bounds != m.True);
                const Id ltake = guard_local ? m.Fresh() : 0;
                const Id lskip = guard_local ? m.Fresh() : 0;
                if (guard_local) {
                    m.Emit(Op::OpSelectionMerge, lskip, spv::SelectionControlMask::MaskNone);
                    m.Emit(Op::OpBranchConditional, in_bounds, ltake, lskip);
                    m.Emit(Op::OpLabel, ltake);
                }
                if (size < 4u) {
                    if (global) {
                        const Id narrow = m.Expr(elem_bytes == 2u ? m.U16() : m.U8(), Op::OpUConvert, ToU(word));
                        m.Emit(Op::OpStore, ptr, narrow);
                    } else {
                        const Id pos = Shl(And(byte, K(size >= 2u ? 2u : 3u)), K(3));
                        const Id width = K(size >= 2u ? 16u : 8u);
                        if (space == Storage::Function) {
                            const Id orig = m.Expr(m.U32, Op::OpLoad, ptr);
                            m.Emit(Op::OpStore, ptr, m.Expr(m.U32, Op::OpBitFieldInsert, orig, word, pos, width));
                        } else {
                            const auto scope = K(work ? 2u : 1u);
                            const auto acq = K(work ? 0x102u : 0x42u);
                            const auto rel = K(work ? 0x108u : 0x48u);
                            const Id start = m.Effect(m.U32, Op::OpAtomicLoad, ptr, scope, acq);
                            const Id pre = m.current, lp = m.Fresh(), done = m.Fresh(), lt = m.Fresh(), up = m.Fresh();
                            m.Emit(Op::OpBranch, lp);
                            m.Emit(Op::OpLabel, lp);
                            const Id old = m.Expr(m.U32, Op::OpPhi, start, pre, zero, lt);
                            m.Emit(Op::OpLoopMerge, done, lt, spv::LoopControlMask::MaskNone);
                            m.Emit(Op::OpBranch, up);
                            m.Emit(Op::OpLabel, up);
                            const Id ins_val = m.Expr(m.U32, Op::OpBitFieldInsert, old, word, pos, width);
                            const Id obs = m.Effect(m.U32, Op::OpAtomicCompareExchange, ptr, scope, rel, acq, ins_val, old);
                            m.Emit(Op::OpBranchConditional, m.Compare(Op::OpIEqual, obs, old), done, lt);
                            m.Emit(Op::OpLabel, lt);
                            m.Emit(Op::OpBranch, lp);
                            m.ClosePhi(old, obs);
                            m.Emit(Op::OpLabel, done);
                        }
                    }
                } else {
                    m.Emit(Op::OpStore, ptr, word);
                }
                if (guard_local) {
                    m.Emit(Op::OpBranch, lskip);
                    m.Emit(Op::OpLabel, lskip);
                }
            } else {
                Id v = m.Expr(m.U32, Op::OpLoad, ptr);
                if (size < 4u) {
                    const Id pos = Shl(And(byte, K(size >= 2u ? 2u : 3u)), K(3));
                    v = m.Expr(m.U32, (size & 1u) ? Op::OpBitFieldSExtract : Op::OpBitFieldUExtract,
                               v, pos, K(size >= 2u ? 16u : 8u));
                }
                if (space == Storage::Function && in_bounds != m.True) {
                    v = m.Select(in_bounds, v, zero);
                }
                results[i] = {v};
            }
        }
        if (cond) {
            const Id take_tail = m.current;
            m.Emit(Op::OpBranch, join);
            m.Emit(Op::OpLabel, skip);
            m.Emit(Op::OpBranch, join);
            m.Emit(Op::OpLabel, join);
            if (!store) {
                for (unsigned i = 0; i < count; ++i)
                    results[i].id = m.Expr(m.U32, Op::OpPhi, results[i].id, take_tail, fallback[i], skip);
            }
        }
        if (global && !store && size >= 4u) {
            const Id low = Read(ins.A()).id;
            const Id high = (ins.Bit<45>() && ins.A() < 254u) ? Read(ins.A() + 1u).id : zero;
            for (unsigned j = 0; j < count; ++j)
                descriptor_words.push_back({results[j].id, low, high, zero, zero, uint32_t(disp) + j * 4u});
        }
        if (global && !store && count >= 2u && !(src_key & (Indirect | Table | Packed)) && disp >= 0) {
            for (unsigned i = 0; i < count; i += 2u) {
                results[i].source = Indirect | uint32_t(indirect.size());
                indirect.push_back({src_key, uint32_t(disp) + i * 4u, results[i].id});
            }
        }
        if (!store) {
            const Id saved_guard = guard;
            guard = m.True;
            for (unsigned i = 0; i < count; ++i) {
                auto& result = results[i];
                if (saved_guard != m.True) {
                    const auto prior = Read(ins.D() + i);
                    if (prior.Tagged() && result.Tagged()) result.source = SelectBase(saved_guard, result, prior);
                    else if (prior.Tagged() && !result.Tagged()) {
                        result.source = prior.source;
                        result.condition = guard_key ^ 0x80000000u;
                    }
                }
                Write(ins.D() + i, result);
            }
            guard = saved_guard;
        }
    };
    path_count = 0;
    run_path(run_path, guard, source);
}

void MaxwellTranslator::ExecAtom(bool work, bool cas, bool reduction) {
    const unsigned kind = work ? ins.U<28, 2>() : (reduction ? ins.U<20, 3>() : ins.U<49, 3>());
    const unsigned fn = cas ? 8u : (work ? ins.U<52, 4>() : (reduction ? ins.U<23, 3>() : ins.U<52, 4>()));
    const bool wide = work ? (kind == 2u) : (kind == 2u || kind == 5u);
    const bool sign = (kind == 1u || kind == 5u);
    if ((!work && kind == 3u) || (!work && kind == 4u) || (wide && (fn == 3u || fn == 4u)) || (!cas && fn > 8u)) {
        Reject("atomic format");
        return;
    }
    const Value addr = Read(ins.A());
    if (!work && !addr.Tagged()) { Reject("unresolved atomic address"); return; }
    const int32_t disp = work ? (ins.I<30, 22>() << 2) : ((ins.A() == 255u) ? int32_t(ins.U<28, 20>()) : ins.I<28, 20>());
    const Id byte = Plus(addr.id, K(uint32_t(disp)));
    const Id block = work ? Scratch(Storage::Workgroup) : 0;
    if (Failed()) return;
    const Id active = m.current;
    Id join = 0;
    if (guard != m.True) {
        const Id enter = m.Fresh();
        join = m.Fresh();
        m.Emit(Op::OpSelectionMerge, join, spv::SelectionControlMask::MaskNone);
        m.Emit(Op::OpBranchConditional, guard, enter, join);
        m.Emit(Op::OpLabel, enter);
    }
    const Id scope = K(work ? 2u : 1u);
    const Id sem = K(work ? 0x108u : 0x48u);
    const Id type = wide ? m.U64() : m.U32;
    if (wide) m.Require(Capability::Int64Atomics);
    const auto read_op = [&](unsigned reg) {
        const Id lo = Read(reg).id;
        return wide ? Pair(lo, Read(reg + 1u).id) : lo;
    };
    const Id arg = read_op(reduction ? ins.D() : ins.Reg20());
    const Id repl = cas ? read_op(ins.Reg20() == 254u ? 255u : ins.Reg20() + 1u) : zero;
    unsigned choices = 0;
    const auto apply = [&](auto&& self, uint32_t key) -> Id {
        if (!work && (key & Choice)) {
            if (++choices > 32u) { Reject("atomic choice depth"); return zero; }
            const auto node = base_choices[key & ~Choice];
            const Id l = m.Fresh(), r = m.Fresh(), mg = m.Fresh();
            m.Emit(Op::OpSelectionMerge, mg, spv::SelectionControlMask::MaskNone);
            m.Emit(Op::OpBranchConditional, node.condition, l, r);
            m.Emit(Op::OpLabel, l);
            const Id x = self(self, node.yes), a_lbl = m.current;
            if (Failed()) return zero;
            m.Emit(Op::OpBranch, mg);
            m.Emit(Op::OpLabel, r);
            const Id y = self(self, node.no), b_lbl = m.current;
            if (Failed()) return zero;
            m.Emit(Op::OpBranch, mg);
            m.Emit(Op::OpLabel, mg);
            return reduction ? zero : m.Expr(type, Op::OpPhi, x, a_lbl, y, b_lbl);
        }
        const Id ptr = work ? ScratchWord(Storage::Workgroup, block, byte, wide)
                            : StorageWord(key, byte, true, disp, wide ? 8u : 4u, true);
        if (Failed()) return zero;
        if (cas) {
            return m.Effect(type, Op::OpAtomicCompareExchange, ptr, scope, sem,
                            K(work ? 0x102u : 0x42u), repl, arg);
        }
        if (fn == 3u || fn == 4u) {
            const Id acq = K(work ? 0x102u : 0x42u);
            const Id start = m.Effect(m.U32, Op::OpAtomicLoad, ptr, scope, acq);
            const Id pre = m.current, lp = m.Fresh(), dn = m.Fresh(), lt = m.Fresh(), up = m.Fresh();
            m.Emit(Op::OpBranch, lp);
            m.Emit(Op::OpLabel, lp);
            const Id old = m.Expr(m.U32, Op::OpPhi, start, pre, zero, lt);
            m.Emit(Op::OpLoopMerge, dn, lt, spv::LoopControlMask::MaskNone);
            m.Emit(Op::OpBranch, up);
            m.Emit(Op::OpLabel, up);
            Id next;
            if (fn == 3u) next = m.Select(m.Compare(Op::OpUGreaterThanEqual, old, arg), zero, Plus(old, one));
            else {
                const Id rst = Combine(Inv(Test(old)), 1, m.Compare(Op::OpUGreaterThan, old, arg));
                next = m.Select(rst, arg, Minus(old, one));
            }
            const Id obs = m.Effect(m.U32, Op::OpAtomicCompareExchange, ptr, scope, sem, acq, next, old);
            m.Emit(Op::OpBranchConditional, m.Compare(Op::OpIEqual, obs, old), dn, lt);
            m.Emit(Op::OpLabel, lt);
            m.Emit(Op::OpBranch, lp);
            m.ClosePhi(old, obs);
            m.Emit(Op::OpLabel, dn);
            return old;
        }
        const Op ops[]{Op::OpAtomicIAdd, sign ? Op::OpAtomicSMin : Op::OpAtomicUMin,
                       sign ? Op::OpAtomicSMax : Op::OpAtomicUMax, Op::OpNop, Op::OpNop,
                       Op::OpAtomicAnd, Op::OpAtomicOr, Op::OpAtomicXor, Op::OpAtomicExchange};
        return m.Effect(type, ops[fn], ptr, scope, sem, arg);
    };
    const Id res = apply(apply, addr.source);
    if (Failed() || (reduction && !join)) return;
    Id lo = wide ? Half(res, 0) : res;
    Id hi = wide ? Half(res, 1) : zero;
    if (join) {
        const Id tail = m.current;
        m.Emit(Op::OpBranch, join);
        m.Emit(Op::OpLabel, join);
        if (!reduction) {
            lo = m.Expr(m.U32, Op::OpPhi, lo, tail, Read(ins.D()).id, active);
            if (wide) hi = m.Expr(m.U32, Op::OpPhi, hi, tail, Read(ins.D() + 1u).id, active);
        }
        guard = m.True;
    }
    if (reduction) return;
    Dest(lo);
    if (wide) Write(ins.D() + 1u, {hi});
}

void MaxwellTranslator::ExecAldAst(bool store) {
    const bool tess = Stage() == ProgramStage::TessControl || Stage() == ProgramStage::TessEvaluation;
    if (!tess && Stage() != ProgramStage::Vertex && Stage() != ProgramStage::VertexA &&
        Stage() != ProgramStage::Geometry) {
        Reject("attribute stage");
        return;
    }
    const unsigned offset = ins.U<20, 10>();
    const bool patch = ins.Bit<31>();
    const bool output = !store && ins.Bit<32>();
    if ((offset & 3u) || (!tess && (patch || output))) {
        Reject("attribute mode");
        return;
    }
    const unsigned n = ins.U<47, 2>() + 1u;
    const Id vertex = Read(ins.Reg39()).id;
    const Id idx_reg = ins.A();
    const Id active = guard;
    Id merge = 0;
    if (store && active != m.True) {
        const Id label = m.Fresh();
        merge = m.Fresh();
        m.Emit(Op::OpSelectionMerge, merge, spv::SelectionControlMask::MaskNone);
        m.Emit(Op::OpBranchConditional, active, label, merge);
        m.Emit(Op::OpLabel, label);
    }
    if (idx_reg == 255u) {
        for (unsigned j = 0; j < n; ++j) {
            if (tess && (!store || Stage() == ProgramStage::TessControl)) {
                PatchAccess(offset + 4u * j, vertex, store, patch, store || output, j);
            } else if (store) {
                ExportWord(offset + 4u * j, Read(ins.D() + j).id);
            } else {
                Write(ins.D() + j, {AttributeWord(offset + 4u * j, vertex)});
            }
        }
    } else {
        if (patch || (tess && store)) { Reject("indexed patch access"); return; }
        const Id base_off = Read(idx_reg).id;
        for (unsigned j = 0; j < n; ++j) {
            const Id eff = j ? Plus(base_off, K(j * 4u)) : base_off;
            if (m.Known(eff)) {
                const uint32_t addr = m.Bits(eff);
                if (store) ExportWord(addr, Read(ins.D() + j).id);
                else Write(ins.D() + j, {AttributeWord(addr, vertex)});
            } else if (!store && (Stage() == ProgramStage::Vertex || Stage() == ProgramStage::VertexA)) {
                // Dynamic vertex input indexing via AL2P (e.g. skinning attributes).
                Id val = zero;
                bool any = false;
                const auto* hdr_bytes = reinterpret_cast<const uint8_t*>(io.header.data());
                for (unsigned g = 0; g < 32u; ++g) {
                    const uint8_t mask4 = uint8_t((hdr_bytes[24 + (g >> 1)] >> ((g & 1u) * 4u)) & 0xfu);
                    if (!mask4) continue;
                    for (unsigned c = 0; c < 4u; ++c) {
                        if (!(mask4 & (1u << c))) continue;
                        const unsigned slot_off = 0x80u + g * 16u + c * 4u;
                        val = m.Select(m.Compare(Op::OpIEqual, eff, K(slot_off)),
                                       AttributeWord(slot_off, vertex), val);
                        any = true;
                    }
                }
                if (!any) {
                    for (unsigned g = 0; g < 16u; ++g) {
                        if (input_.env && input_.env->has_vtx_attribs && (input_.env->vtx_attrib_regs[g] & 0x40u))
                            continue;
                        for (unsigned c = 0; c < 4u; ++c) {
                            const unsigned slot_off = 0x80u + g * 16u + c * 4u;
                            val = m.Select(m.Compare(Op::OpIEqual, eff, K(slot_off)),
                                           AttributeWord(slot_off, vertex), val);
                        }
                    }
                }
                Write(ins.D() + j, {val});
            } else {
                Reject("indexed attribute");
                return;
            }
        }
    }
    if (merge) {
        m.Emit(Op::OpBranch, merge);
        m.Emit(Op::OpLabel, merge);
    }
}

void MaxwellTranslator::ExecIpa() {
    if (Stage() != ProgramStage::Fragment) { Reject("IPA stage"); return; }
    const unsigned sample_mode = ins.U<52, 2>();
    const unsigned interp_mode = ins.U<54, 2>();
    if (sample_mode > 1u || interp_mode > 2u) { Reject("IPA mode"); return; }
    const bool centroid = sample_mode == 1u;
    const bool flat = interp_mode == 2u;
    const bool indexed = ins.Bit<38>() && ins.A() != 255u;
    const unsigned addr = ins.U<30, 8>() * 4u;

    auto fetch = [&](unsigned off, Id* raw = nullptr) { return FragmentInput(off, centroid, flat, raw); };
    Id value;
    if (!indexed) {
        value = fetch(addr);
    } else {
        const Id idx = Read(ins.A()).id;
        if (m.Known(idx)) {
            value = fetch(m.Bits(idx));
        } else {
            value = m.Real(0.0f);
            Id raw_value = m.Real(0.0f);
            bool found = false;
            for (unsigned slot = 0; slot < 128u; ++slot) {
                if (!((link_.interpolation[slot / 16u] >> (2u * (slot % 16u))) & 3u)) continue;
                const unsigned next = 0x80u + slot * 4u;
                Id raw_next = 0;
                const Id pass_next = fetch(next, &raw_next);
                const Id hit = m.Compare(Op::OpIEqual, idx, K(next));
                value = m.Select(hit, pass_next, value);
                raw_value = m.Select(hit, raw_next, raw_value);
                found = true;
            }
            if (!found) { Reject("indirect IPA map"); return; }
            io.numerators.push_back({value, raw_value, centroid});
        }
    }
    if (interp_mode == 1u) {
        const Id mul = ToF(Read(ins.Reg20()).id);
        bool folded = false;
        for (auto [w, cen] : io.w) {
            if (w != mul) continue;
            for (auto term : io.numerators) {
                if (term.id == value && term.centroid == cen) {
                    value = term.interpolated;
                    folded = true;
                    break;
                }
            }
            if (folded) break;
        }
        if (!folded) value = m.Precise(m.Binary(Op::OpFMul, value, mul));
    }
    if (ins.Bit<51>()) value = ClampUnit(value);
    Dest(ToU(value));
}

void MaxwellTranslator::ExecIsberd() {
    if (ins.Bit<32>()) { Reject("ISBERD.O"); return; }
    const unsigned mode = ins.U<33, 2>();
    if (mode != 0u) {
        unsigned idx_val = ins.U<24, 8>();
        if (ins.A() != 255u) { Reject("ISBERD dynamic mode"); return; }
        if (mode == 2u) Dest(AttributeWord(idx_val, zero));
        else if (mode == 3u) Dest(AttributeWord(idx_val, zero));
        else Reject("ISBERD patch");
        return;
    }
    if (ins.Bit<31>()) {
        m.Require(Capability::GroupNonUniform);
        Dest(Plus(Read(ins.A()).id, StateId(Builtin::SubgroupLocalInvocationId)));
    } else {
        Dest(Read(ins.A()));
    }
}

void MaxwellTranslator::ExecOut(Id stream) {
    if (Stage() != ProgramStage::Geometry) { Reject("OUT stage"); return; }
    if (stream != zero && !(m.Known(stream) && (m.Bits(stream) & 3u) == 0u)) {
        Reject("geometry stream");
        return;
    }
    const bool do_emit = ins.Bit<39>();
    const bool do_cut = ins.Bit<40>();
    Id join = 0;
    if (guard != m.True) {
        const Id lbl = m.Fresh();
        join = m.Fresh();
        m.Emit(Op::OpSelectionMerge, join, spv::SelectionControlMask::MaskNone);
        m.Emit(Op::OpBranchConditional, guard, lbl, join);
        m.Emit(Op::OpLabel, lbl);
    }
    if (do_emit) {
        ExportPosition();
        m.Emit(Op::OpEmitVertex);
    }
    if (do_cut) m.Emit(Op::OpEndPrimitive);
    if (join) {
        m.Emit(Op::OpBranch, join);
        m.Emit(Op::OpLabel, join);
    }
    Dest(zero);
}

void MaxwellTranslator::ExecPixld() {
    if (Stage() != ProgramStage::Fragment || ins.U<45, 3>() != 7u) { Reject("PIXLD mode"); return; }
    const unsigned mode = ins.U<31, 3>();
    if (mode == 5u) {
        m.Require(Capability::SampleRateShading);
        if (!io.sample_id) {
            io.sample_id = m.Builtin(Builtin::SampleId, m.S32);
            m.Decorate(io.sample_id, Decoration::Flat);
        }
        Dest(ToU(m.Expr(m.S32, Op::OpLoad, io.sample_id)));
    } else {
        Reject("PIXLD selector");
    }
}

void MaxwellTranslator::ExecTexs() {
    const bool f32 = ins.Bit<59>();
    const unsigned enc = ins.U<53, 4>();
    const unsigned swiz = ins.U<50, 3>();
    const unsigned ra = ins.A(), rb = ins.Reg20(), da = ins.D(), db = ins.U<28, 8>();
    const uint32_t cbuf_off = ins.U<36, 13>() * 4u;
    const Value handle{0, (TexCbufBank() << 16) | cbuf_off};

    static constexpr unsigned kRgLut[8]{1, 2, 4, 8, 3, 9, 10, 12};
    static constexpr unsigned kRgbaLut[5]{7, 11, 13, 14, 15};
    const unsigned mask = (db == 255u) ? (swiz < 8u ? kRgLut[swiz] : 0u) : (swiz < 5u ? kRgbaLut[swiz] : 0u);
    if (!mask) { Reject("TEXS swizzle"); return; }

    Dim dim = Dim::Dim2D;
    bool array = false, depth = false, implicit = false, has_lod = false;
    Id coords = 0, lod = m.Real(0.0f), dref = 0;
    auto array_layer = [&]() {
        return m.Expr(m.F32, Op::OpConvertUToF, And(Read(ra).id, K(0xffffu)));
    };
    auto vec2 = [&](unsigned r0, unsigned r1) {
        const Id v[]{ToF(Read(r0).id), ToF(Read(r1).id)};
        return VectorOf(m.F32, v, 2);
    };
    auto vec3 = [&](unsigned r0, unsigned r1, unsigned r2) {
        const Id v[]{ToF(Read(r0).id), ToF(Read(r1).id), ToF(Read(r2).id)};
        return VectorOf(m.F32, v, 3);
    };
    switch (enc) {
    case 0: dim = Dim::Dim1D; coords = ToF(Read(ra).id); has_lod = true; break;
    case 1: dim = Dim::Dim2D; coords = vec2(ra, rb); implicit = true; break;
    case 2: dim = Dim::Dim2D; coords = vec2(ra, rb); has_lod = true; break;
    case 3: dim = Dim::Dim2D; coords = vec2(ra, ra + 1u); lod = ToF(Read(rb).id); has_lod = true; break;
    case 4: dim = Dim::Dim2D; depth = true; coords = vec2(ra, ra + 1u); dref = ToF(Read(rb).id); implicit = true; break;
    case 5: dim = Dim::Dim2D; depth = true; coords = vec2(ra, ra + 1u); lod = ToF(Read(rb).id); dref = ToF(Read(rb + 1u).id); has_lod = true; break;
    case 6: dim = Dim::Dim2D; depth = true; coords = vec2(ra, ra + 1u); dref = ToF(Read(rb).id); has_lod = true; break;
    case 7: { dim = Dim::Dim2D; array = true; const Id v[]{ToF(Read(ra + 1u).id), ToF(Read(rb).id), array_layer()}; coords = VectorOf(m.F32, v, 3); implicit = true; break; }
    case 8: { dim = Dim::Dim2D; array = true; const Id v[]{ToF(Read(ra + 1u).id), ToF(Read(rb).id), array_layer()}; coords = VectorOf(m.F32, v, 3); has_lod = true; break; }
    case 9: { dim = Dim::Dim2D; array = true; depth = true; const Id v[]{ToF(Read(ra + 1u).id), ToF(Read(rb).id), array_layer()}; coords = VectorOf(m.F32, v, 3); dref = ToF(Read(rb + 1u).id); has_lod = true; break; }
    case 10: dim = Dim::Dim3D; coords = vec3(ra, ra + 1u, rb); implicit = true; break;
    case 11: dim = Dim::Dim3D; coords = vec3(ra, ra + 1u, rb); has_lod = true; break;
    case 12: dim = Dim::Cube; coords = vec3(ra, ra + 1u, rb); implicit = true; break;
    case 13: dim = Dim::Cube; coords = vec3(ra, ra + 1u, rb); lod = ToF(Read(rb + 1u).id); has_lod = true; break;
    default: Reject("TEXS encoding"); return;
    }
    const bool use_implicit = implicit && (Stage() == ProgramStage::Fragment);
    const Id sampled = ImageHandle(handle, dim, array, false, false, false, depth);
    if (Failed()) return;
    const Id vec4 = m.Vector(m.F32, 4);
    Id res_vals[4]{};
    if (depth) {
        const Id s = use_implicit ? m.Expr(m.F32, Op::OpImageSampleDrefImplicitLod, sampled, coords, dref)
                                  : m.ImageExpr(m.F32, Op::OpImageSampleDrefExplicitLod, 3, sampled, coords, dref, Word(ImageOp::Lod), has_lod ? lod : m.Real(0.0f));
        res_vals[0] = res_vals[1] = res_vals[2] = ToU(s);
        res_vals[3] = K(0x3f800000u);
    } else {
        const Id s = use_implicit ? m.Expr(vec4, Op::OpImageSampleImplicitLod, sampled, coords)
                                  : m.ImageExpr(vec4, Op::OpImageSampleExplicitLod, 2, sampled, coords, Word(ImageOp::Lod), has_lod ? lod : m.Real(0.0f));
        for (unsigned c = 0; c < 4u; ++c) res_vals[c] = ToU(m.Extract(m.F32, s, c));
    }
    if (!f32) {
        Id packed[4]{zero, zero, zero, zero};
        unsigned used = 0;
        for (unsigned c = 0; c < 4u; ++c) if (mask & (1u << c)) packed[used++] = res_vals[c];
        Write(da, {PackHalf(ToF(packed[0]), ToF(packed[1]), 0)});
        if (used > 2u) Write(db, {PackHalf(ToF(packed[2]), ToF(packed[3]), 0)});
    } else {
        unsigned slot = 0;
        for (unsigned c = 0; c < 4u; ++c) {
            if (!(mask & (1u << c))) continue;
            const unsigned dst = (slot < 2u) ? (da + slot) : (db + slot - 2u);
            Write(dst, {res_vals[c]});
            ++slot;
        }
    }
}

void MaxwellTranslator::ExecTlds() {
    const bool f32 = ins.Bit<59>();
    const unsigned enc = ins.U<53, 4>();
    const unsigned swiz = ins.U<50, 3>();
    const unsigned ra = ins.A(), rb = ins.Reg20(), da = ins.D(), db = ins.U<28, 8>();
    const Value handle{0, (TexCbufBank() << 16) | (ins.U<36, 13>() * 4u)};
    static constexpr unsigned kRgLut[8]{1, 2, 4, 8, 3, 9, 10, 12};
    static constexpr unsigned kRgbaLut[5]{7, 11, 13, 14, 15};
    const unsigned mask = (db == 255u) ? (swiz < 8u ? kRgLut[swiz] : 0u) : (swiz < 5u ? kRgbaLut[swiz] : 0u);
    if (!mask) { Reject("TLDS swizzle"); return; }

    Dim dim = Dim::Dim2D;
    bool array = false, multi = false, has_off = false, linear = false;
    Id coords = 0, lod = zero, ms_idx = zero, off_reg = 0;
    switch (enc) {
    case 0: dim = Dim::Buffer; linear = true; coords = Read(ra).id; break; // 1D LZ -> linear buffer or 1D
    case 1: dim = Dim::Dim1D; coords = Read(ra).id; lod = Read(rb).id; break;
    case 2: { dim = Dim::Dim2D; const Id v[]{Read(ra).id, Read(rb).id}; coords = VectorOf(m.U32, v, 2); break; }
    case 4: { dim = Dim::Dim2D; const Id v[]{Read(ra).id, Read(ra + 1u).id}; coords = VectorOf(m.U32, v, 2); has_off = true; off_reg = Read(rb).id; break; }
    case 5: { dim = Dim::Dim2D; const Id v[]{Read(ra).id, Read(ra + 1u).id}; coords = VectorOf(m.U32, v, 2); lod = Read(rb).id; break; }
    case 6: { dim = Dim::Dim2D; multi = true; const Id v[]{Read(ra).id, Read(ra + 1u).id}; coords = VectorOf(m.U32, v, 2); ms_idx = Read(rb).id; break; }
    case 7: { dim = Dim::Dim3D; const Id v[]{Read(ra).id, Read(ra + 1u).id, Read(rb).id}; coords = VectorOf(m.U32, v, 3); break; }
    case 8: { dim = Dim::Dim2D; array = true; const Id v[]{Read(rb).id, Read(rb + 1u).id, And(Read(ra).id, K(0xffffu))}; coords = VectorOf(m.U32, v, 3); break; }
    case 12: { dim = Dim::Dim2D; array = false; const Id v[]{Read(ra).id, Read(ra + 1u).id}; coords = VectorOf(m.U32, v, 2); lod = Read(rb).id; has_off = true; off_reg = Read(rb + 1u).id; break; }
    default: Reject("TLDS encoding"); return;
    }
    const Id scalar = linear ? BufferScalar(handle) : m.F32;
    const Id sampled = ImageHandle(handle, dim, array, multi, false, false, false, false, scalar);
    if (Failed()) return;
    const Id image = linear ? sampled : m.Expr(m.Image(dim, array, multi, false), Op::OpImage, sampled);
    Id offset = 0;
    if (has_off) {
        const Id packed = SingleLiteral(m.IfTrue(off_reg, guard));
        if (!m.Known(packed)) { Reject("dynamic TLDS offset"); return; }
        const Id v[]{m.Literal(m.S32, uint32_t(int32_t(m.Bits(packed) << 28) >> 28)),
                     m.Literal(m.S32, uint32_t(int32_t((m.Bits(packed) >> 4) << 28) >> 28))};
        offset = m.SignedVector(v, 2);
    }
    const Id vec4 = m.Vector(scalar, 4);
    const Id res = linear ? m.Expr(vec4, Op::OpImageFetch, image, coords)
                          : (offset ? m.ImageExpr(vec4, Op::OpImageFetch, 2, image, coords,
                                                  Word(multi ? ImageOp::Sample : ImageOp::Lod) | Word(ImageOp::ConstOffset),
                                                  multi ? ms_idx : lod, offset)
                                    : m.ImageExpr(vec4, Op::OpImageFetch, 2, image, coords,
                                                  Word(multi ? ImageOp::Sample : ImageOp::Lod),
                                                  multi ? ms_idx : lod));
    Id res_vals[4]{};
    for (unsigned c = 0; c < 4u; ++c) res_vals[c] = ToU(m.Extract(scalar, res, c));
    if (!f32) {
        Id packed[4]{zero, zero, zero, zero};
        unsigned used = 0;
        for (unsigned c = 0; c < 4u; ++c) if (mask & (1u << c)) packed[used++] = res_vals[c];
        Write(da, {PackHalf(ToF(packed[0]), ToF(packed[1]), 0)});
        if (used > 2u) Write(db, {PackHalf(ToF(packed[2]), ToF(packed[3]), 0)});
    } else {
        unsigned slot = 0;
        for (unsigned c = 0; c < 4u; ++c) {
            if (!(mask & (1u << c))) continue;
            Write((slot < 2u) ? (da + slot) : (db + slot - 2u), {res_vals[c]});
            ++slot;
        }
    }
}

void MaxwellTranslator::ExecTld4s() {
    const bool f16 = ins.Bit<55>();
    const unsigned comp = ins.U<52, 2>();
    const bool aoffi = ins.Bit<51>();
    const bool dc = ins.Bit<50>();
    const unsigned ra = ins.A(), rb = ins.Reg20(), da = ins.D(), db = ins.U<28, 8>();
    const Value handle{0, (TexCbufBank() << 16) | (ins.U<36, 13>() * 4u)};
    const Id sampled = ImageHandle(handle, Dim::Dim2D, false, false, false, false, dc);
    if (Failed()) return;
    Id coords = 0, offset = 0, dref = 0;
    unsigned off_r = rb;
    if (aoffi || dc) {
        const Id v[]{ToF(Read(ra).id), ToF(Read(ra + 1u).id)};
        coords = VectorOf(m.F32, v, 2);
        if (aoffi) {
            const Id packed = SingleLiteral(m.IfTrue(Read(off_r++).id, guard));
            if (!m.Known(packed)) { Reject("dynamic TLD4S offset"); return; }
            const Id ov[]{m.Literal(m.S32, uint32_t(int32_t(m.Bits(packed) << 26) >> 26)),
                          m.Literal(m.S32, uint32_t(int32_t((m.Bits(packed) >> 8) << 26) >> 26))};
            offset = m.SignedVector(ov, 2);
        }
        if (dc) dref = ToF(Read(off_r).id);
    } else {
        const Id v[]{ToF(Read(ra).id), ToF(Read(rb).id)};
        coords = VectorOf(m.F32, v, 2);
    }
    const Id vec4 = m.Vector(m.F32, 4);
    const Op op = dc ? Op::OpImageDrefGather : Op::OpImageGather;
    const Id target = dc ? dref : K(comp);
    const Id res = offset ? m.ImageExpr(vec4, op, 3, sampled, coords, target, Word(ImageOp::ConstOffset), offset)
                          : m.Expr(vec4, op, sampled, coords, target);
    Id vals[4]{};
    for (unsigned c = 0; c < 4u; ++c) vals[c] = ToU(m.Extract(m.F32, res, c));
    if (f16) {
        Write(da, {PackHalf(ToF(vals[0]), ToF(vals[1]), 0)});
        Write(db, {PackHalf(ToF(vals[2]), ToF(vals[3]), 0)});
    } else {
        Write(da, {vals[0]});
        Write(da + 1u, {vals[1]});
        Write(db, {vals[2]});
        Write(db + 1u, {vals[3]});
    }
}

void MaxwellTranslator::ExecTex(bool bindless) {
    if (ins.U<51, 3>() != 7u) { Reject("sparse TEX"); return; }
    const bool aoffi = bindless ? ins.Bit<36>() : ins.Bit<54>();
    const unsigned blod = bindless ? ins.U<37, 3>() : ins.U<55, 3>();
    const bool lc = bindless ? ins.Bit<40>() : ins.Bit<58>();
    if (lc || blod == 4u || blod == 5u) { Reject("TEX lod mode"); return; }
    const bool dc = ins.Bit<50>();
    const unsigned type = ins.U<28, 3>(), mask = ins.U<31, 4>();
    if (type == 5u) { Reject("3D array TEX"); return; }
    constexpr Dim dims[]{Dim::Dim1D, Dim::Dim1D, Dim::Dim2D, Dim::Dim2D, Dim::Dim3D, Dim::Dim3D, Dim::Cube, Dim::Cube};
    constexpr bool arrs[]{false, true, false, true, false, true, false, true};
    constexpr unsigned counts[]{1, 1, 2, 2, 3, 3, 3, 3};
    const Dim dim = dims[type];
    const bool array = arrs[type];
    const unsigned count = counts[type];
    const unsigned cr = ins.A();
    Id cv[4]{};
    for (unsigned i = 0; i < count; ++i) cv[i] = ToF(Read(cr + i + unsigned(array)).id);
    if (array) cv[count] = m.Expr(m.F32, Op::OpConvertUToF, And(Read(cr).id, K(0xffffu)));
    const Id coords = VectorOf(m.F32, cv, count + unsigned(array));

    unsigned mr = ins.Reg20();
    const Value handle = bindless ? Read(mr++) : Value{0, (TexCbufBank() << 16) | (ins.U<36, 13>() * 4u)};
    const bool explicit_lod = (blod == 1u || blod == 3u || blod == 7u);
    const bool bias = (blod == 2u || blod == 6u);
    const Id lod = (blod >= 2u) ? ToF(Read(mr++).id) : m.Real(0.0f);
    Id offset = 0;
    if (aoffi) {
        if (dim == Dim::Cube) { Reject("cube offset"); return; }
        const Id packed = SingleLiteral(m.IfTrue(Read(mr++).id, guard));
        if (!m.Known(packed)) { Reject("dynamic TEX offset"); return; }
        Id ov[3]{};
        for (unsigned i = 0; i < count; ++i)
            ov[i] = m.Literal(m.S32, uint32_t(int32_t((m.Bits(packed) >> (4u * i)) << 28) >> 28));
        offset = m.SignedVector(ov, count);
    }
    const Id dref = dc ? ToF(Read(mr++).id) : 0;
    const Id sampled = ImageHandle(handle, dim, array, false, false, false, dc);
    if (Failed()) return;

    const bool implicit = (Stage() == ProgramStage::Fragment) && !explicit_lod;
    const Id vec4 = m.Vector(m.F32, 4);
    auto sample = [&](Id res_ty, Op op, auto... args) {
        constexpr unsigned m_idx = unsigned(sizeof...(args));
        if (implicit && !bias) {
            return offset ? m.ImageExpr(res_ty, op, m_idx, args..., Word(ImageOp::ConstOffset), offset)
                          : m.Expr(res_ty, op, args...);
        }
        const uint32_t flag = implicit ? Word(ImageOp::Bias) : Word(ImageOp::Lod);
        const Id detail = (bias && !implicit) ? m.Real(0.0f) : lod;
        return offset ? m.ImageExpr(res_ty, op, m_idx, args..., flag | Word(ImageOp::ConstOffset), detail, offset)
                      : m.ImageExpr(res_ty, op, m_idx, args..., flag, detail);
    };
    unsigned dst = ins.D();
    if (dc) {
        const Op op = implicit ? Op::OpImageSampleDrefImplicitLod : Op::OpImageSampleDrefExplicitLod;
        const Id s = sample(m.F32, op, sampled, coords, dref);
        for (unsigned c = 0; c < 4u; ++c) {
            if (!(mask & (1u << c))) continue;
            Write(dst++, {c < 3u ? ToU(s) : K(0x3f800000u)});
        }
    } else {
        const Op op = implicit ? Op::OpImageSampleImplicitLod : Op::OpImageSampleExplicitLod;
        const Id s = sample(vec4, op, sampled, coords);
        for (unsigned c = 0; c < 4u; ++c) {
            if (!(mask & (1u << c))) continue;
            Write(dst++, {ToU(m.Extract(m.F32, s, c))});
        }
    }
}

void MaxwellTranslator::ExecTld(bool bindless) {
    if (ins.U<51, 3>() != 7u || ins.Bit<54>()) { Reject("TLD mode"); return; }
    const bool lod_en = ins.Bit<55>(), ms = ins.Bit<50>(), aoffi = ins.Bit<35>();
    const unsigned type = ins.U<28, 3>(), mask = ins.U<31, 4>();
    if (type == 5u || (ms && type != 2u)) { Reject("TLD shape"); return; }
    constexpr Dim dims[]{Dim::Dim1D, Dim::Dim1D, Dim::Dim2D, Dim::Dim2D, Dim::Dim3D, Dim::Dim3D, Dim::Cube, Dim::Cube};
    constexpr bool arrs[]{false, true, false, true, false, true, false, true};
    constexpr unsigned counts[]{1, 1, 2, 2, 3, 3, 3, 3};
    const bool linear = (type == 0u && !lod_en && !aoffi && !ms);
    const Dim dim = linear ? Dim::Buffer : dims[type];
    const bool array = arrs[type];
    const unsigned count = counts[type];
    const unsigned cr = ins.A();
    Id cv[4]{};
    for (unsigned i = 0; i < count; ++i) cv[i] = Read(cr + i + unsigned(array)).id;
    if (array) cv[count] = And(Read(cr).id, K(0xffffu));
    const Id coords = VectorOf(m.U32, cv, count + unsigned(array));
    unsigned mr = ins.Reg20();
    const Value handle = bindless ? Read(mr++) : Value{0, (TexCbufBank() << 16) | (ins.U<36, 13>() * 4u)};
    const Id lod = lod_en ? Read(mr++).id : zero;
    Id offset = 0;
    if (aoffi) {
        if (dim == Dim::Cube) { Reject("cube TLD offset"); return; }
        const Id packed = SingleLiteral(m.IfTrue(Read(mr++).id, guard));
        if (!m.Known(packed)) { Reject("dynamic TLD offset"); return; }
        Id ov[3]{};
        for (unsigned i = 0; i < count; ++i)
            ov[i] = m.Literal(m.S32, uint32_t(int32_t((m.Bits(packed) >> (4u * i)) << 28) >> 28));
        offset = m.SignedVector(ov, count);
    }
    const Id ms_idx = ms ? Read(mr++).id : zero;
    const Id scalar = linear ? BufferScalar(handle) : m.F32;
    const Id sampled = ImageHandle(handle, dim, array, ms, false, false, false, false, scalar);
    if (Failed()) return;
    const Id image = linear ? sampled : m.Expr(m.Image(dim, array, ms, false), Op::OpImage, sampled);
    const Id vec4 = m.Vector(scalar, 4);
    const Id res = linear ? m.Expr(vec4, Op::OpImageFetch, image, coords)
                          : (offset ? m.ImageExpr(vec4, Op::OpImageFetch, 2, image, coords,
                                                  Word(ms ? ImageOp::Sample : ImageOp::Lod) | Word(ImageOp::ConstOffset),
                                                  ms ? ms_idx : lod, offset)
                                    : m.ImageExpr(vec4, Op::OpImageFetch, 2, image, coords,
                                                  Word(ms ? ImageOp::Sample : ImageOp::Lod),
                                                  ms ? ms_idx : lod));
    unsigned dst = ins.D();
    for (unsigned c = 0; c < 4u; ++c) {
        if (!(mask & (1u << c))) continue;
        Write(dst++, {ToU(m.Extract(scalar, res, c))});
    }
}

void MaxwellTranslator::ExecTld4(bool bindless) {
    if (ins.U<51, 3>() != 7u) { Reject("sparse TLD4"); return; }
    const unsigned comp = bindless ? ins.U<38, 2>() : ins.U<56, 2>();
    const unsigned off_mode = bindless ? ins.U<36, 2>() : ins.U<54, 2>();
    if (off_mode > 2u) { Reject("TLD4 offset mode"); return; }
    const bool dc = ins.Bit<50>();
    const unsigned type = ins.U<28, 3>(), mask = ins.U<31, 4>();
    if (type == 5u) { Reject("3D array TLD4"); return; }
    constexpr Dim dims[]{Dim::Dim1D, Dim::Dim1D, Dim::Dim2D, Dim::Dim2D, Dim::Dim3D, Dim::Dim3D, Dim::Cube, Dim::Cube};
    constexpr bool arrs[]{false, true, false, true, false, true, false, true};
    constexpr unsigned counts[]{1, 1, 2, 2, 3, 3, 3, 3};
    const Dim dim = dims[type];
    const bool array = arrs[type];
    const unsigned count = counts[type];
    const unsigned cr = ins.A();
    Id cv[4]{};
    for (unsigned i = 0; i < count; ++i) cv[i] = ToF(Read(cr + i + unsigned(array)).id);
    if (array) cv[count] = m.Expr(m.F32, Op::OpConvertUToF, And(Read(cr).id, K(0xffffu)));
    const Id coords = VectorOf(m.F32, cv, count + unsigned(array));
    unsigned mr = ins.Reg20();
    const Value handle = bindless ? Read(mr++) : Value{0, (TexCbufBank() << 16) | (ins.U<36, 13>() * 4u)};
    Id offset = 0;
    if (off_mode == 1u) {
        if (dim == Dim::Cube) { Reject("cube TLD4 offset"); return; }
        const Id packed = SingleLiteral(m.IfTrue(Read(mr++).id, guard));
        if (!m.Known(packed)) { Reject("dynamic TLD4 offset"); return; }
        Id ov[3]{};
        for (unsigned i = 0; i < count; ++i)
            ov[i] = m.Literal(m.S32, uint32_t(int32_t((m.Bits(packed) >> (8u * i)) << 26) >> 26));
        offset = m.SignedVector(ov, count);
    } else if (off_mode == 2u) {
        if (dim != Dim::Dim2D) { Reject("PTP gather shape"); return; }
        Id offsets[4]{};
        for (unsigned pair = 0; pair < 2u; ++pair) {
            const Id packed = m.IfTrue(Read(mr++).id, guard);
            if (!m.Known(packed)) { Reject("dynamic PTP gather"); return; }
            for (unsigned lane = 0; lane < 2u; ++lane) {
                const uint32_t w = m.Bits(packed) >> (16u * lane);
                const Id xy[]{m.Literal(m.S32, uint32_t(int32_t(int8_t(w)))),
                              m.Literal(m.S32, uint32_t(int32_t(int8_t(w >> 8))))};
                offsets[2u * pair + lane] = m.SignedVector(xy, 2);
            }
        }
        offset = m.GatherPattern(offsets);
    }
    const Id dref = dc ? ToF(Read(mr++).id) : 0;
    const Id sampled = ImageHandle(handle, dim, array, false, false, false, dc);
    if (Failed()) return;
    if (offset) m.Require(Capability::ImageGatherExtended);
    const Op op = dc ? Op::OpImageDrefGather : Op::OpImageGather;
    const Id target = dc ? dref : K(comp);
    const uint32_t flag = Word(off_mode == 2u ? ImageOp::ConstOffsets : ImageOp::ConstOffset);
    const Id res = offset ? m.ImageExpr(m.Vector(m.F32, 4), op, 3, sampled, coords, target, flag, offset)
                          : m.Expr(m.Vector(m.F32, 4), op, sampled, coords, target);
    unsigned dst = ins.D();
    for (unsigned c = 0; c < 4u; ++c) {
        if (!(mask & (1u << c))) continue;
        Write(dst++, {ToU(m.Extract(m.F32, res, c))});
    }
}

void MaxwellTranslator::ExecTxd(bool bindless) {
    if (ins.U<51, 3>() != 7u || ins.Bit<50>()) { Reject("TXD mode"); return; }
    const bool aoffi = ins.Bit<35>();
    const unsigned type = ins.U<28, 3>(), mask = ins.U<31, 4>();
    if (type > 3u) { Reject("TXD shape"); return; }
    const Dim dim = (type < 2u) ? Dim::Dim1D : Dim::Dim2D;
    const bool array = (type == 1u || type == 3u);
    const unsigned count = (type < 2u) ? 1u : 2u;
    unsigned base = ins.A();
    const Value handle = bindless ? Read(base++) : Value{0, (TexCbufBank() << 16) | (ins.U<36, 13>() * 4u)};
    Id cv[3]{};
    for (unsigned i = 0; i < count; ++i) cv[i] = ToF(Read(base + i).id);
    const unsigned last_reg = base + count;
    if (array) cv[count] = m.Expr(m.F32, Op::OpConvertUToF, And(Read(last_reg).id, K(0xffffu)));
    const Id coords = VectorOf(m.F32, cv, count + unsigned(array));

    const unsigned dr = ins.Reg20();
    Id dx[2]{}, dy[2]{};
    for (unsigned i = 0; i < count; ++i) {
        dx[i] = ToF(Read(dr + i).id);
        dy[i] = ToF(Read(dr + count + i).id);
    }
    const Id vx = VectorOf(m.F32, dx, count), vy = VectorOf(m.F32, dy, count);
    Id offset = 0;
    if (aoffi) {
        const Id packed = SingleLiteral(m.IfTrue(Read(last_reg).id, guard));
        if (!m.Known(packed)) { Reject("dynamic TXD offset"); return; }
        Id ov[2]{};
        for (unsigned i = 0; i < count; ++i)
            ov[i] = m.Literal(m.S32, uint32_t(int32_t((m.Bits(packed) >> (16u + 4u * i)) << 28) >> 28));
        offset = m.SignedVector(ov, count);
    }
    const Id sampled = ImageHandle(handle, dim, array, false, false, false, false);
    if (Failed()) return;
    const Id vec4 = m.Vector(m.F32, 4);
    const Id res = offset ? m.ImageExpr(vec4, Op::OpImageSampleExplicitLod, 2, sampled, coords,
                                        Word(ImageOp::Grad) | Word(ImageOp::ConstOffset), vx, vy, offset)
                          : m.ImageExpr(vec4, Op::OpImageSampleExplicitLod, 2, sampled, coords,
                                        Word(ImageOp::Grad), vx, vy);
    unsigned dst = ins.D();
    for (unsigned c = 0; c < 4u; ++c) {
        if (!(mask & (1u << c))) continue;
        Write(dst++, {ToU(m.Extract(m.F32, res, c))});
    }
}

void MaxwellTranslator::ExecTxq(bool bindless) {
    if (ins.U<22, 3>() != 1u) { Reject("TXQ mode"); return; }
    m.Require(Capability::ImageQuery);
    unsigned sr = ins.A();
    const Value handle = bindless ? Read(sr++) : Value{0, (TexCbufBank() << 16) | (ins.U<36, 13>() * 4u)};
    const Id sampled = ImageHandle(handle, Dim::Dim2D, false, false, false, false, false);
    if (Failed()) return;
    const Id image = m.Expr(m.Image(Dim::Dim2D, false, false, false), Op::OpImage, sampled);
    const Id size = m.Expr(m.Vector(m.U32, 2), Op::OpImageQuerySizeLod, image, Read(sr).id);
    const Id vals[]{m.Extract(m.U32, size, 0), m.Extract(m.U32, size, 1), one,
                    m.Expr(m.U32, Op::OpImageQueryLevels, image)};
    const unsigned mask = ins.U<31, 4>();
    unsigned dst = ins.D();
    for (unsigned c = 0; c < 4u; ++c) {
        if (!(mask & (1u << c))) continue;
        Write(dst++, {vals[c]});
    }
}

void MaxwellTranslator::ExecTmml(bool bindless) {
    if (Stage() != ProgramStage::Fragment || (ins.U<31, 4>() & 0xcu)) { Reject("TMML mode"); return; }
    m.Require(Capability::ImageQuery);
    const unsigned type = ins.U<28, 3>(), mask = ins.U<31, 4>();
    if (type == 5u) { Reject("3D array TMML"); return; }
    constexpr Dim dims[]{Dim::Dim1D, Dim::Dim1D, Dim::Dim2D, Dim::Dim2D, Dim::Dim3D, Dim::Dim3D, Dim::Cube, Dim::Cube};
    constexpr bool arrs[]{false, true, false, true, false, true, false, true};
    constexpr unsigned counts[]{1, 1, 2, 2, 3, 3, 3, 3};
    const bool array = arrs[type];
    const unsigned count = counts[type];
    Id cv[3]{};
    for (unsigned i = 0; i < count; ++i) cv[i] = ToF(Read(ins.A() + i + unsigned(array)).id);
    const Value handle = bindless ? Read(ins.Reg20()) : Value{0, (TexCbufBank() << 16) | (ins.U<36, 13>() * 4u)};
    const Id sampled = ImageHandle(handle, dims[type], array, false, false, false, false);
    if (Failed()) return;
    const Id levels = m.Expr(m.Vector(m.F32, 2), Op::OpImageQueryLod, sampled, VectorOf(m.F32, cv, count));
    auto fixed = [&](unsigned i) {
        const Id scaled = m.Binary(Op::OpFMul, m.Extract(m.F32, levels, i), m.Real(256.0f));
        return And(ToU(m.Expr(m.S32, Op::OpConvertFToS, m.Ext(m.F32, GLSLstd450RoundEven, scaled))), K(65535u));
    };
    const Id vals[]{fixed(1), fixed(0), zero, zero};
    unsigned dst = ins.D();
    for (unsigned c = 0; c < 4u; ++c) {
        if (!(mask & (1u << c))) continue;
        Write(dst++, {vals[c]});
    }
}

void MaxwellTranslator::ExecSurface(bool store) {
    const bool is_bound = ins.Bit<51>();
    const bool is_typed = ins.Bit<52>();
    const bool ba = is_typed && ins.Bit<23>();
    const unsigned dim_idx = ins.U<33, 3>();
    if (dim_idx > 5u || ins.U<49, 2>() != 0u) { Reject("surface mode"); return; }
    constexpr Dim dims[]{Dim::Dim1D, Dim::Buffer, Dim::Dim1D, Dim::Dim2D, Dim::Dim2D, Dim::Dim3D};
    constexpr unsigned lens[]{1, 1, 2, 2, 3, 3};
    constexpr bool arrs[]{false, false, true, false, true, false};
    const Value handle = is_bound ? Value{0, (TexCbufBank() << 16) | (ins.U<36, 13>() * 4u)} : Read(ins.Reg39());
    const Id image = ImageHandle(handle, dims[dim_idx], arrs[dim_idx], false, true, store, false, ba);
    if (Failed()) return;

    Id cv[3]{};
    for (unsigned i = 0; i < lens[dim_idx]; ++i) cv[i] = Read(ins.A() + i).id;
    if (ba) cv[0] = Shr(cv[0], K(2));
    const Id coords = VectorOf(m.U32, cv, lens[dim_idx]);

    unsigned mask = 0;
    if (is_typed) {
        const unsigned sz = ins.U<20, 3>();
        if (sz > 6u) { Reject("surface typed size"); return; }
        const unsigned nr = sz == 5u ? 2u : sz == 6u ? 4u : 1u;
        mask = (1u << nr) - 1u;
    } else {
        static constexpr unsigned kMask[16]{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15};
        mask = kMask[ins.U<20, 4>()];
        if (!mask) { Reject("surface swizzle"); return; }
    }
    const Id active = m.current;
    Id block = 0, join = 0;
    if (guard != m.True) {
        block = m.Fresh();
        join = m.Fresh();
        m.Emit(Op::OpSelectionMerge, join, spv::SelectionControlMask::MaskNone);
        m.Emit(Op::OpBranchConditional, guard, block, join);
        m.Emit(Op::OpLabel, block);
    }
    // ImageHandle(..., atomic=true) returns the UniformConstant pointer (for OpImageTexelPointer),
    // whereas OpImageRead/OpImageWrite require an OpLoad'd OpTypeImage value.
    const Id img_val = ba
        ? m.Expr(m.Image(dims[dim_idx], arrs[dim_idx], false, true, false, true), Op::OpLoad, image)
        : image;
    Id v[4]{};
    if (store) {
        if (ba) {
            const unsigned nr = std::popcount(mask);
            for (unsigned k = 0; k < nr; ++k) {
                Id c_k = coords;
                if (k != 0u) {
                    Id cv_k[3]{Plus(cv[0], K(k)), cv[1], cv[2]};
                    c_k = VectorOf(m.U32, cv_k, lens[dim_idx]);
                }
                const Id ch[]{Read(ins.D() + k).id, zero, zero, zero};
                m.Emit(Op::OpImageWrite, img_val, c_k, VectorOf(m.U32, ch, 4));
            }
        } else {
            unsigned src = 0;
            for (unsigned c = 0; c < 4u; ++c)
                v[c] = (mask & (1u << c)) ? ToF(Read(ins.D() + src++).id) : m.Real(0.0f);
            m.Emit(Op::OpImageWrite, img_val, coords, VectorOf(m.F32, v, 4));
        }
    } else {
        if (ba) {
            const unsigned nr = std::popcount(mask);
            for (unsigned k = 0; k < nr; ++k) {
                Id c_k = coords;
                if (k != 0u) {
                    Id cv_k[3]{Plus(cv[0], K(k)), cv[1], cv[2]};
                    c_k = VectorOf(m.U32, cv_k, lens[dim_idx]);
                }
                const Id res = m.Expr(m.Vector(m.U32, 4), Op::OpImageRead, img_val, c_k);
                v[k] = m.Extract(m.U32, res, 0);
            }
        } else {
            const Id res = m.Expr(m.Vector(m.F32, 4), Op::OpImageRead, img_val, coords);
            unsigned dst = 0;
            for (unsigned c = 0; c < 4u; ++c)
                if (mask & (1u << c)) v[dst++] = ToU(m.Extract(m.F32, res, c));
        }
    }
    if (join) {
        const Id block_tail = m.current;
        m.Emit(Op::OpBranch, join);
        m.Emit(Op::OpLabel, join);
        if (!store) {
            const unsigned cnt = std::popcount(mask);
            for (unsigned c = 0; c < cnt; ++c)
                v[c] = m.Expr(m.U32, Op::OpPhi, v[c], block_tail, Read(ins.D() + c).id, active);
        }
        guard = m.True;
    }
    if (!store) {
        const unsigned cnt = std::popcount(mask);
        for (unsigned c = 0; c < cnt; ++c) Write(ins.D() + c, {v[c]});
    }
}

void MaxwellTranslator::ExecSurfaceAtomic(bool reduction) {
    const bool is_bound = reduction ? ins.Bit<51>() : !ins.Bit<54>();
    const unsigned op = reduction ? ins.U<24, 3>() : ins.U<29, 4>();
    const unsigned dim_idx = ins.U<33, 3>();
    const unsigned sz = reduction ? ins.U<20, 3>() : ins.U<51, 3>();
    if (dim_idx > 5u || (sz != 0u && sz != 1u && sz != 6u) || op > 8u) {
        Reject("surface atomic mode");
        return;
    }
    constexpr Dim dims[]{Dim::Dim1D, Dim::Buffer, Dim::Dim1D, Dim::Dim2D, Dim::Dim2D, Dim::Dim3D};
    constexpr unsigned lens[]{1, 1, 2, 2, 3, 3};
    constexpr bool arrs[]{false, false, true, false, true, false};
    const Value handle = is_bound ? Value{0, (TexCbufBank() << 16) | (ins.U<36, 13>() * 4u)} : Read(ins.Reg39());
    const Id image = ImageHandle(handle, dims[dim_idx], arrs[dim_idx], false, true, true, false, true);
    if (Failed()) return;
    Id cv[3]{};
    for (unsigned i = 0; i < lens[dim_idx]; ++i) cv[i] = Read(ins.A() + i).id;
    const Id coords = VectorOf(m.U32, cv, lens[dim_idx]);
    const Id active = m.current;
    Id block = 0, join = 0;
    if (guard != m.True) {
        block = m.Fresh();
        join = m.Fresh();
        m.Emit(Op::OpSelectionMerge, join, spv::SelectionControlMask::MaskNone);
        m.Emit(Op::OpBranchConditional, guard, block, join);
        m.Emit(Op::OpLabel, block);
    }
    const bool sign = (sz == 1u);
    constexpr Op ops[]{Op::OpAtomicIAdd, Op::OpAtomicUMin, Op::OpAtomicUMax, Op::OpNop, Op::OpNop,
                       Op::OpAtomicAnd, Op::OpAtomicOr, Op::OpAtomicXor, Op::OpAtomicExchange};
    Op spv_op = ops[op];
    if (sign && op == 1u) spv_op = Op::OpAtomicSMin;
    if (sign && op == 2u) spv_op = Op::OpAtomicSMax;
    if (spv_op == Op::OpNop) { Reject("surface atomic op"); return; }
    const Id ptr = m.Expr(m.Pointer(Storage::Image, m.U32), Op::OpImageTexelPointer, image, coords, zero);
    const Id arg = Read(reduction ? ins.D() : ins.Reg20()).id;
    Id old = m.Effect(m.U32, spv_op, ptr, one, K(0x808u), arg);
    if (join) {
        const Id block_tail = m.current;
        m.Emit(Op::OpBranch, join);
        m.Emit(Op::OpLabel, join);
        if (!reduction) old = m.Expr(m.U32, Op::OpPhi, Read(ins.D()).id, active, old, block_tail);
        guard = m.True;
    }
    if (!reduction) Dest(old);
}

// -----------------------------------------------------------------------------
// Float32 / Half16x2 / Float64 / Conversion Translators
// -----------------------------------------------------------------------------
void MaxwellTranslator::ExecFadd(Id src_b, bool sat, bool cc, bool ftz, unsigned round,
                                 bool abs_a, bool neg_a, bool abs_b, bool neg_b) {
    if (cc) { Reject("FADD CC"); return; }
    Id a = AbsNegF32(ToF(Read(ins.A()).id), abs_a, neg_a);
    Id b = AbsNegF32(src_b, abs_b, neg_b);
    if (ftz) { a = Flush(a); b = Flush(b); }
    Id res = round ? DirectedSum(m.Precise(m.Expr(m.F64(), Op::OpFConvert, a)),
                                 m.Precise(m.Expr(m.F64(), Op::OpFConvert, b)), round)
                   : m.Precise(m.Binary(Op::OpFAdd, a, b));
    if (ftz) res = Flush(res);
    if (sat) res = ClampUnit(res);
    Dest(ToU(res));
}

void MaxwellTranslator::ExecFmul(Id src_b, unsigned fmz, unsigned round, unsigned scale,
                                 bool sat, bool cc, bool neg_b) {
    if (cc || fmz == 3u || scale == 7u) { Reject("FMUL mode"); return; }
    static constexpr float kScales[]{1.0f, 0.5f, 0.25f, 0.125f, 8.0f, 4.0f, 2.0f};
    const bool ftz = fmz != 0u;
    Id a = ToF(Read(ins.A()).id), b = AbsNegF32(src_b, false, neg_b);
    if (ftz) { a = Flush(a); b = Flush(b); }
    if (scale == 0u && (round == 0u || round == 3u) && !io.w.empty() && !io.numerators.empty()) {
        const Id xa = ToF(Read(ins.A()).id), xb = AbsNegF32(src_b, false, neg_b);
        for (auto [w, cen] : io.w) {
            if (xa != w && xb != w) continue;
            for (auto term : io.numerators) {
                if (term.id != (xa == w ? xb : xa) || term.centroid != cen) continue;
                Id res = ftz ? Flush(term.interpolated) : term.interpolated;
                if (sat) res = ClampUnit(res);
                Dest(ToU(res));
                return;
            }
        }
    }
    if (scale) a = m.Precise(m.Binary(Op::OpFMul, a, m.Real(kScales[scale])));
    if (fmz == 2u) {
        const auto tiny = [&](Id v) { return m.Compare(Op::OpULessThan, And(ToU(v), K(0x7fffffffu)), K(0x00800000u)); };
        const Id az = Combine(tiny(a), 1, tiny(b));
        a = m.Select(az, m.Real(0.0f), a);
        b = m.Select(az, m.Real(0.0f), b);
    }
    Id res = round ? Directed(m.Precise(m.Binary(Op::OpFMul, m.Precise(m.Expr(m.F64(), Op::OpFConvert, a)),
                                                 m.Precise(m.Expr(m.F64(), Op::OpFConvert, b)))), round)
                   : m.Precise(m.Binary(Op::OpFMul, a, b));
    if (ftz) res = Flush(res);
    if (sat) res = ClampUnit(res);
    Dest(ToU(res));
}

void MaxwellTranslator::ExecFfma(Id src_b, Id src_c, bool neg_a, bool neg_b, bool neg_c,
                                 bool sat, bool cc, unsigned fmz, unsigned round) {
    if (cc || fmz == 3u) { Reject("FFMA mode"); return; }
    const bool ftz = fmz != 0u;
    Id a = AbsNegF32(ToF(Read(ins.A()).id), false, neg_a);
    Id b = AbsNegF32(src_b, false, neg_b);
    Id c = AbsNegF32(src_c, false, neg_c);
    if (ftz) { a = Flush(a); b = Flush(b); c = Flush(c); }
    if (fmz == 2u) {
        const auto tiny = [&](Id v) { return m.Compare(Op::OpULessThan, And(ToU(v), K(0x7fffffffu)), K(0x00800000u)); };
        const Id az = Combine(tiny(a), 1, tiny(b));
        a = m.Select(az, m.Real(0.0f), a);
        b = m.Select(az, m.Real(0.0f), b);
    }
    Id res = round ? DirectedSum(m.Precise(m.Binary(Op::OpFMul, m.Precise(m.Expr(m.F64(), Op::OpFConvert, a)),
                                                    m.Precise(m.Expr(m.F64(), Op::OpFConvert, b)))),
                                 m.Precise(m.Expr(m.F64(), Op::OpFConvert, c)), round)
                   : m.Precise(m.Ext(m.F32, GLSLstd450Fma, a, b, c));
    if (ftz) res = Flush(res);
    if (sat) res = ClampUnit(res);
    Dest(ToU(res));
}

void MaxwellTranslator::ExecFmnmx(Id src_b) {
    if (ins.Bit<47>()) { Reject("FMNMX CC"); return; }
    Id a = AbsNegF32(ToF(Read(ins.A()).id), ins.Bit<46>(), ins.Bit<48>());
    Id b = AbsNegF32(src_b, ins.Bit<49>(), ins.Bit<45>());
    if (ins.Bit<44>()) { a = Flush(a); b = Flush(b); }
    const Id pred = Predicate(ins.U<39, 4>());
    const Id lo = pred == m.False ? a : m.Ext(m.F32, GLSLstd450NMin, a, b);
    const Id hi = pred == m.True ? b : m.Ext(m.F32, GLSLstd450NMax, a, b);
    Dest(ToU(m.Select(pred, lo, hi)));
}

void MaxwellTranslator::ExecFset(Id src_b) {
    Id a = AbsNegF32(ToF(Read(ins.A()).id), ins.Bit<54>(), ins.Bit<43>());
    Id b = AbsNegF32(src_b, ins.Bit<44>(), ins.Bit<53>());
    if (ins.Bit<55>()) { a = Flush(a); b = Flush(b); }
    const Id cmp = Ordered(a, b, ins.U<48, 4>());
    const Id test = Combine(cmp, ins.U<45, 2>(), Predicate(ins.U<39, 4>()));
    const Id res = m.Select(test, K(ins.Bit<52>() ? 0x3f800000u : UINT32_MAX), zero);
    Dest(res);
    if (ins.Bit<47>()) {
        const Id iz = m.Compare(Op::OpIEqual, res, zero);
        SetCC(iz, ins.Bit<52>() ? m.False : Inv(iz), m.False, m.False);
    }
}

void MaxwellTranslator::ExecFsetp(Id src_b) {
    Id a = AbsNegF32(ToF(Read(ins.A()).id), ins.Bit<7>(), ins.Bit<43>());
    Id b = AbsNegF32(src_b, ins.Bit<44>(), ins.Bit<6>());
    if (ins.Bit<47>()) { a = Flush(a); b = Flush(b); }
    const Id cmp = Ordered(a, b, ins.U<48, 4>());
    const Id rhs = Predicate(ins.U<39, 4>());
    const unsigned bop = ins.U<45, 2>();
    SetPred(ins.U<3, 3>(), Combine(cmp, bop, rhs));
    SetPred(ins.U<0, 3>(), Combine(Inv(cmp), bop, rhs));
}

void MaxwellTranslator::ExecFcmp(Id src_a_bits, Id operand_f) {
    Id op = operand_f;
    if (ins.Bit<47>()) op = Flush(op);
    const Id cmp = Ordered(op, m.Real(0.0f), ins.U<48, 4>());
    Dest(m.Select(cmp, Read(ins.A()).id, src_a_bits));
}

void MaxwellTranslator::ExecMufu() {
    Id v = AbsNegF32(ToF(Read(ins.A()).id), ins.Bit<46>(), ins.Bit<48>());
    Id y;
    switch (ins.U<20, 4>()) {
    case 0: y = m.Ext(m.F32, GLSLstd450Cos, v); break;
    case 1: y = m.Ext(m.F32, GLSLstd450Sin, v); break;
    case 2: y = m.Ext(m.F32, GLSLstd450Exp2, v); break;
    case 3: y = m.Ext(m.F32, GLSLstd450Log2, v); break;
    case 4:
        y = m.Binary(Op::OpFDiv, m.Real(1.0f), v);
        for (auto [key, cen] : io.inv_w) if (key == v) io.w.emplace_back(y, cen);
        break;
    case 5: y = m.Ext(m.F32, GLSLstd450InverseSqrt, v); break;
    case 8: y = m.Ext(m.F32, GLSLstd450Sqrt, v); break;
    default: Reject("MUFU op"); return;
    }
    if (ins.Bit<50>()) y = ClampUnit(y);
    Dest(ToU(y));
}

void MaxwellTranslator::ExecFswzadd() {
    if (ins.Bit<47>()) { Reject("FSWZADD CC"); return; }
    m.Require(Capability::GroupNonUniform);
    const Id lane = And(StateId(Builtin::SubgroupLocalInvocationId), K(3));
    const Id mode = And(Shr(K(ins.U<28, 8>()), Shl(lane, one)), K(3));
    // 0: -a + -b, 1: +a + -b, 2: -a + +b, 3: 0 + -b
    Id a = ToF(Read(ins.A()).id), b = ToF(Read(ins.Reg20()).id);
    if (ins.Bit<44>()) { a = Flush(a); b = Flush(b); }
    const Id neg_a = m.Compare(Op::OpIEqual, And(mode, one), zero); // modes 0, 2 negate a; 3 zeroes a
    const Id zero_a = m.Compare(Op::OpIEqual, mode, K(3));
    const Id neg_b = m.Compare(Op::OpINotEqual, mode, K(2));       // modes 0, 1, 3 negate b
    const Id ma = m.Select(zero_a, m.Real(0.0f), m.Select(neg_a, m.Unary(Op::OpFNegate, a), a));
    const Id mb = m.Select(neg_b, m.Unary(Op::OpFNegate, b), b);
    Id sum = m.Precise(m.Binary(Op::OpFAdd, ma, mb));
    if (ins.Bit<44>()) sum = Flush(sum);
    Dest(ToU(sum));
}

namespace {
uint32_t HalfImm32(Insn53 ins) {
    return (ins.U<20, 9>() << 6) | (ins.Bit<29>() ? 0x8000u : 0u) |
           (ins.U<30, 9>() << 22) | (ins.Bit<56>() ? 0x80000000u : 0u);
}
} // namespace

void MaxwellTranslator::ExecHadd2(unsigned merge, bool ftz, bool sat, bool abs_a, bool neg_a,
                                  unsigned swiz_a, bool abs_b, bool neg_b, unsigned swiz_b, Id src_b) {
    auto extract = [&](Id bits, unsigned swiz) -> std::pair<Id, Id> {
        if (swiz == 1u) { const Id f = ToF(bits); return {f, f}; }
        if (swiz == 2u) { const Id f = HalfWord(bits, false); return {f, f}; }
        if (swiz == 3u) { const Id f = HalfWord(bits, true); return {f, f}; }
        return {HalfWord(bits, false), HalfWord(bits, true)};
    };
    auto [la, ra] = extract(Read(ins.A()).id, swiz_a);
    auto [lb, rb] = extract(src_b, swiz_b);
    la = AbsNegF32(la, abs_a, neg_a); ra = AbsNegF32(ra, abs_a, neg_a);
    lb = AbsNegF32(lb, abs_b, neg_b); rb = AbsNegF32(rb, abs_b, neg_b);
    if (ftz) { la = Flush(la); ra = Flush(ra); lb = Flush(lb); rb = Flush(rb); }
    Id l = m.Precise(m.Binary(Op::OpFAdd, la, lb));
    Id r = m.Precise(m.Binary(Op::OpFAdd, ra, rb));
    if (ftz) { l = Flush(l); r = Flush(r); }
    if (sat) { l = ClampUnit(l); r = ClampUnit(r); }
    if (merge == 1u) { Dest(ToU(l)); return; }
    const Id packed = PackHalf(l, r, 0);
    if (merge == 0u) Dest(packed);
    else if (merge == 2u) Dest(Or(And(Read(ins.D()).id, K(0xffff0000u)), And(packed, K(0xffffu))));
    else Dest(Or(And(Read(ins.D()).id, K(0xffffu)), And(packed, K(0xffff0000u))));
}

void MaxwellTranslator::ExecHmul2(unsigned merge, bool sat, bool abs_a, bool neg_a, unsigned swiz_a,
                                  bool abs_b, bool neg_b, unsigned swiz_b, Id src_b, unsigned prec) {
    auto extract = [&](Id bits, unsigned swiz) -> std::pair<Id, Id> {
        if (swiz == 1u) { const Id f = ToF(bits); return {f, f}; }
        if (swiz == 2u) { const Id f = HalfWord(bits, false); return {f, f}; }
        if (swiz == 3u) { const Id f = HalfWord(bits, true); return {f, f}; }
        return {HalfWord(bits, false), HalfWord(bits, true)};
    };
    auto [la, ra] = extract(Read(ins.A()).id, swiz_a);
    auto [lb, rb] = extract(src_b, swiz_b);
    la = AbsNegF32(la, abs_a, neg_a); ra = AbsNegF32(ra, abs_a, neg_a);
    lb = AbsNegF32(lb, abs_b, neg_b); rb = AbsNegF32(rb, abs_b, neg_b);
    const bool ftz = prec != 0u;
    if (ftz) { la = Flush(la); ra = Flush(ra); lb = Flush(lb); rb = Flush(rb); }
    auto mul = [&](Id x, Id y) {
        if (prec == 2u && !sat) {
            const Id z = Combine(m.Compare(Op::OpFOrdEqual, x, m.Real(0.0f)), 1,
                                 m.Compare(Op::OpFOrdEqual, y, m.Real(0.0f)));
            return m.Select(z, m.Real(0.0f), m.Precise(m.Binary(Op::OpFMul, x, y)));
        }
        return m.Precise(m.Binary(Op::OpFMul, x, y));
    };
    Id l = mul(la, lb), r = mul(ra, rb);
    if (ftz) { l = Flush(l); r = Flush(r); }
    if (sat) { l = ClampUnit(l); r = ClampUnit(r); }
    if (merge == 1u) { Dest(ToU(l)); return; }
    const Id packed = PackHalf(l, r, 0);
    if (merge == 0u) Dest(packed);
    else if (merge == 2u) Dest(Or(And(Read(ins.D()).id, K(0xffff0000u)), And(packed, K(0xffffu))));
    else Dest(Or(And(Read(ins.D()).id, K(0xffffu)), And(packed, K(0xffff0000u))));
}

void MaxwellTranslator::ExecHfma2(unsigned merge, unsigned swiz_a, bool neg_b, bool neg_c,
                                  unsigned swiz_b, unsigned swiz_c, Id src_b, Id src_c, bool sat, unsigned prec) {
    auto extract = [&](Id bits, unsigned swiz) -> std::pair<Id, Id> {
        if (swiz == 1u) { const Id f = ToF(bits); return {f, f}; }
        if (swiz == 2u) { const Id f = HalfWord(bits, false); return {f, f}; }
        if (swiz == 3u) { const Id f = HalfWord(bits, true); return {f, f}; }
        return {HalfWord(bits, false), HalfWord(bits, true)};
    };
    auto [la, ra] = extract(Read(ins.A()).id, swiz_a);
    auto [lb, rb] = extract(src_b, swiz_b);
    auto [lc, rc] = extract(src_c, swiz_c);
    lb = AbsNegF32(lb, false, neg_b); rb = AbsNegF32(rb, false, neg_b);
    lc = AbsNegF32(lc, false, neg_c); rc = AbsNegF32(rc, false, neg_c);
    const bool ftz = prec != 0u;
    if (ftz) { la = Flush(la); ra = Flush(ra); lb = Flush(lb); rb = Flush(rb); lc = Flush(lc); rc = Flush(rc); }
    auto fma = [&](Id x, Id y, Id z) {
        if (prec == 2u && !sat) {
            const Id az = Combine(m.Compare(Op::OpFOrdEqual, x, m.Real(0.0f)), 1,
                                  m.Compare(Op::OpFOrdEqual, y, m.Real(0.0f)));
            return m.Select(az, z, m.Precise(m.Ext(m.F32, GLSLstd450Fma, x, y, z)));
        }
        return m.Precise(m.Ext(m.F32, GLSLstd450Fma, x, y, z));
    };
    Id l = fma(la, lb, lc), r = fma(ra, rb, rc);
    if (ftz) { l = Flush(l); r = Flush(r); }
    if (sat) { l = ClampUnit(l); r = ClampUnit(r); }
    if (merge == 1u) { Dest(ToU(l)); return; }
    const Id packed = PackHalf(l, r, 0);
    if (merge == 0u) Dest(packed);
    else if (merge == 2u) Dest(Or(And(Read(ins.D()).id, K(0xffff0000u)), And(packed, K(0xffffu))));
    else Dest(Or(And(Read(ins.D()).id, K(0xffffu)), And(packed, K(0xffff0000u))));
}

void MaxwellTranslator::ExecHset2(Id src_b, bool bf, bool ftz, bool neg_b, bool abs_b,
                                  unsigned cmp, unsigned swiz_b) {
    auto extract = [&](Id bits, unsigned swiz) -> std::pair<Id, Id> {
        if (swiz == 1u) { const Id f = ToF(bits); return {f, f}; }
        if (swiz == 2u) { const Id f = HalfWord(bits, false); return {f, f}; }
        if (swiz == 3u) { const Id f = HalfWord(bits, true); return {f, f}; }
        return {HalfWord(bits, false), HalfWord(bits, true)};
    };
    auto [la, ra] = extract(Read(ins.A()).id, ins.U<47, 2>());
    auto [lb, rb] = extract(src_b, swiz_b);
    la = AbsNegF32(la, ins.Bit<44>(), ins.Bit<43>()); ra = AbsNegF32(ra, ins.Bit<44>(), ins.Bit<43>());
    lb = AbsNegF32(lb, abs_b, neg_b); rb = AbsNegF32(rb, abs_b, neg_b);
    if (ftz) { la = Flush(la); ra = Flush(ra); lb = Flush(lb); rb = Flush(rb); }
    const Id pred = Predicate(ins.U<39, 4>());
    const unsigned bop = ins.U<45, 2>();
    const Id tl = Combine(Ordered(la, lb, cmp), bop, pred);
    const Id tr = Combine(Ordered(ra, rb, cmp), bop, pred);
    const uint32_t tv = bf ? 0x3c00u : 0xffffu;
    Dest(Or(m.Select(tl, K(tv), zero), m.Select(tr, K(tv << 16), zero)));
}

void MaxwellTranslator::ExecHsetp2(Id src_b, bool neg_b, bool abs_b, unsigned swiz_b,
                                   unsigned cmp, bool h_and) {
    auto extract = [&](Id bits, unsigned swiz) -> std::pair<Id, Id> {
        if (swiz == 1u) { const Id f = ToF(bits); return {f, f}; }
        if (swiz == 2u) { const Id f = HalfWord(bits, false); return {f, f}; }
        if (swiz == 3u) { const Id f = HalfWord(bits, true); return {f, f}; }
        return {HalfWord(bits, false), HalfWord(bits, true)};
    };
    auto [la, ra] = extract(Read(ins.A()).id, ins.U<47, 2>());
    auto [lb, rb] = extract(src_b, swiz_b);
    la = AbsNegF32(la, ins.Bit<44>(), ins.Bit<43>()); ra = AbsNegF32(ra, ins.Bit<44>(), ins.Bit<43>());
    lb = AbsNegF32(lb, abs_b, neg_b); rb = AbsNegF32(rb, abs_b, neg_b);
    if (ins.Bit<6>()) { la = Flush(la); ra = Flush(ra); lb = Flush(lb); rb = Flush(rb); }
    const Id pred = Predicate(ins.U<39, 4>());
    const unsigned bop = ins.U<45, 2>();
    const Id tl = Combine(Ordered(la, lb, cmp), bop, pred);
    const Id tr = Combine(Ordered(ra, rb, cmp), bop, pred);
    if (h_and) {
        const Id r = Combine(tl, 0, tr);
        SetPred(ins.U<3, 3>(), r);
        SetPred(ins.U<0, 3>(), Inv(r));
    } else {
        SetPred(ins.U<3, 3>(), tl);
        SetPred(ins.U<0, 3>(), tr);
    }
}

void MaxwellTranslator::ExecDadd(Id src_b) {
    if (ins.Bit<47>() || ins.U<39, 2>()) { Reject("DADD mode"); return; }
    const Id a = AbsNegF64(m.Cast(m.F64(), Pair(Read(ins.A()).id, Read(ins.A() + 1u).id)), ins.Bit<46>(), ins.Bit<48>());
    const Id b = AbsNegF64(src_b, ins.Bit<49>(), ins.Bit<45>());
    const Id bits = m.Cast(m.U64(), m.Precise(m.Binary(Op::OpFAdd, a, b)));
    Dest(Half(bits, 0));
    Write(ins.D() + 1u, {Half(bits, 1)});
}

void MaxwellTranslator::ExecDmul(Id src_b) {
    if (ins.Bit<47>() || ins.U<39, 2>()) { Reject("DMUL mode"); return; }
    const Id a = AbsNegF64(m.Cast(m.F64(), Pair(Read(ins.A()).id, Read(ins.A() + 1u).id)), ins.Bit<46>(), ins.Bit<48>());
    const Id b = AbsNegF64(src_b, ins.Bit<49>(), ins.Bit<45>());
    const Id bits = m.Cast(m.U64(), m.Precise(m.Binary(Op::OpFMul, a, b)));
    Dest(Half(bits, 0));
    Write(ins.D() + 1u, {Half(bits, 1)});
}

void MaxwellTranslator::ExecDfma(Id src_b, Id src_c) {
    if (ins.Bit<47>() || ins.U<51, 2>()) { Reject("DFMA mode"); return; }
    const Id a = m.Cast(m.F64(), Pair(Read(ins.A()).id, Read(ins.A() + 1u).id));
    const Id b = AbsNegF64(src_b, false, ins.Bit<48>());
    const Id c = AbsNegF64(src_c, false, ins.Bit<49>());
    const Id bits = m.Cast(m.U64(), m.Precise(m.Ext(m.F64(), GLSLstd450Fma, a, b, c)));
    Dest(Half(bits, 0));
    Write(ins.D() + 1u, {Half(bits, 1)});
}

void MaxwellTranslator::ExecDmnmx(Id src_b) {
    if (ins.Bit<47>()) { Reject("DMNMX CC"); return; }
    const Id a = AbsNegF64(m.Cast(m.F64(), Pair(Read(ins.A()).id, Read(ins.A() + 1u).id)), ins.Bit<46>(), ins.Bit<48>());
    const Id b = AbsNegF64(src_b, ins.Bit<49>(), ins.Bit<45>());
    const Id pred = Predicate(ins.U<39, 4>());
    const Id lo = m.Ext(m.F64(), GLSLstd450NMin, a, b);
    const Id hi = m.Ext(m.F64(), GLSLstd450NMax, a, b);
    const Id bits = m.Cast(m.U64(), m.Select(pred, lo, hi));
    Dest(Half(bits, 0));
    Write(ins.D() + 1u, {Half(bits, 1)});
}

void MaxwellTranslator::ExecDset(Id src_b) {
    const Id a = AbsNegF64(m.Cast(m.F64(), Pair(Read(ins.A()).id, Read(ins.A() + 1u).id)), ins.Bit<54>(), ins.Bit<43>());
    const Id b = AbsNegF64(src_b, ins.Bit<44>(), ins.Bit<53>());
    const Id cmp = Ordered(a, b, ins.U<48, 4>());
    const Id test = Combine(cmp, ins.U<45, 2>(), Predicate(ins.U<39, 4>()));
    const Id res = m.Select(test, K(ins.Bit<52>() ? 0x3f800000u : UINT32_MAX), zero);
    Dest(res);
    if (ins.Bit<47>()) {
        const Id iz = m.Compare(Op::OpIEqual, res, zero);
        SetCC(iz, ins.Bit<52>() ? m.False : Inv(iz), m.False, m.False);
    }
}

void MaxwellTranslator::ExecDsetp(Id src_b) {
    const Id a = AbsNegF64(m.Cast(m.F64(), Pair(Read(ins.A()).id, Read(ins.A() + 1u).id)), ins.Bit<7>(), ins.Bit<43>());
    const Id b = AbsNegF64(src_b, ins.Bit<44>(), ins.Bit<6>());
    const Id cmp = Ordered(a, b, ins.U<48, 4>());
    const Id rhs = Predicate(ins.U<39, 4>());
    const unsigned bop = ins.U<45, 2>();
    SetPred(ins.U<3, 3>(), Combine(cmp, bop, rhs));
    SetPred(ins.U<0, 3>(), Combine(Inv(cmp), bop, rhs));
}

void MaxwellTranslator::ExecF2f(Id src_a, unsigned src_fmt, unsigned dst_fmt,
                                bool abs, bool neg, bool ftz, bool sat, unsigned round_op) {
    if (ins.Bit<47>() || src_fmt == 0u || dst_fmt == 0u) { Reject("F2F mode"); return; }
    Id v = (src_fmt == 3u) ? AbsNegF64(src_a, abs, neg) : AbsNegF32(src_a, abs, neg);
    if (ftz && src_fmt != 3u && dst_fmt != 3u) v = Flush(v);
    if (src_fmt == 3u && dst_fmt == 2u) {
        Id res = Directed(v, round_op & 3u);
        if (ftz) res = Flush(res);
        if (sat) res = ClampUnit(res);
        Dest(ToU(res));
        return;
    }
    if (src_fmt != 3u && dst_fmt == 3u) {
        const Id d = m.Expr(m.F64(), Op::OpFConvert, v);
        const Id bits = m.Cast(m.U64(), d);
        Dest(Half(bits, 0));
        Write(ins.D() + 1u, {Half(bits, 1)});
        return;
    }
    if (src_fmt == dst_fmt && (round_op & 8u)) {
        if (src_fmt == 3u) {
            constexpr GLSLstd450 ops[]{GLSLstd450RoundEven, GLSLstd450Floor, GLSLstd450Ceil, GLSLstd450Trunc};
            const Id bits = m.Cast(m.U64(), m.Ext(m.F64(), ops[round_op & 3u], v));
            Dest(Half(bits, 0));
            Write(ins.D() + 1u, {Half(bits, 1)});
            return;
        }
        v = RoundIntegral(v, round_op & 3u);
    } else if (src_fmt == dst_fmt && src_fmt == 3u) {
        const Id bits = m.Cast(m.U64(), m.Binary(Op::OpFAdd, v, m.Bits64(m.F64(), 0)));
        Dest(Half(bits, 0));
        Write(ins.D() + 1u, {Half(bits, 1)});
        return;
    }
    if (sat) v = ClampUnit(v);
    if (dst_fmt == 1u) Dest(PackHalf(v, m.Real(0.0f), round_op & 3u));
    else Dest(ToU(v));
}

void MaxwellTranslator::ExecF2i(Id src_a, unsigned src_fmt) {
    if (ins.Bit<47>() || src_fmt == 0u) { Reject("F2I mode"); return; }
    const unsigned dst_fmt = ins.U<8, 2>();
    const unsigned width = 8u << dst_fmt;
    const bool sign = ins.Bit<12>();
    const unsigned round = ins.U<39, 2>();
    const bool ftz = ins.Bit<44>();
    const bool abs = ins.Bit<45>();
    const bool neg = ins.Bit<49>();
    if (src_fmt == 3u) {
        const Id d = AbsNegF64(src_a, abs, neg);
        constexpr GLSLstd450 ops[]{GLSLstd450RoundEven, GLSLstd450Floor, GLSLstd450Ceil, GLSLstd450Trunc};
        const Id rounded = m.Ext(m.F64(), ops[round], d);
        const Id f32 = m.Expr(m.F32, Op::OpFConvert, rounded);
        if (width == 64u) {
            const Id nan = m.Expr(m.Bool, Op::OpIsNan, rounded);
            const Id u64 = m.U64();
            const Id low = Ordered(rounded, m.Bits64(m.F64(), sign ? 0xc3e0000000000000ull : 0ull), 3u);
            const Id high = Ordered(rounded, m.Bits64(m.F64(), sign ? 0x43e0000000000000ull : 0x43f0000000000000ull), 6u);
            const Id safe = m.Select(Combine(Combine(low, 1, high), 1, nan), m.Bits64(m.F64(), 0), rounded);
            const Id raw = sign ? m.Cast(u64, m.Expr(m.S64(), Op::OpConvertFToS, safe))
                                : m.Expr(u64, Op::OpConvertFToU, safe);
            const uint64_t top = 1ull << 63;
            const Id clipped = m.Select(low, m.Bits64(u64, sign ? top : 0ull),
                                        m.Select(high, m.Bits64(u64, sign ? top - 1ull : UINT64_MAX), raw));
            const Id res = m.Select(nan, m.Bits64(u64, 0ull), clipped);
            Dest(Half(res, 0));
            Write(ins.D() + 1u, {Half(res, 1)});
        } else {
            Dest(ToInteger(f32, sign, width, 3u, false));
        }
        return;
    }
    Id f = AbsNegF32(src_a, abs, neg);
    if (ftz && src_fmt == 2u && width < 64u) f = Flush(f);
    if (width == 64u) {
        const Id rounded = RoundIntegral(f, round);
        const Id nan = m.Expr(m.Bool, Op::OpIsNan, rounded);
        const float limit = sign ? 0x1p63f : 0x1p64f;
        const Id low = Ordered(rounded, m.Real(sign ? -limit : 0.0f), 3u);
        const Id high = Ordered(rounded, m.Real(limit), 6u);
        const Id safe = m.Select(Combine(Combine(low, 1, high), 1, nan), m.Real(0.0f), rounded);
        const Id u64 = m.U64();
        const Id raw = sign ? m.Cast(u64, m.Expr(m.S64(), Op::OpConvertFToS, safe))
                            : m.Expr(u64, Op::OpConvertFToU, safe);
        const uint64_t top = 1ull << 63;
        const Id clipped = m.Select(low, m.Bits64(u64, sign ? top : 0ull),
                                    m.Select(high, m.Bits64(u64, sign ? top - 1ull : UINT64_MAX), raw));
        const Id res = m.Select(nan, m.Bits64(u64, sign ? top : 0ull), clipped);
        Dest(Half(res, 0));
        Write(ins.D() + 1u, {Half(res, 1)});
        return;
    }
    const bool nan_zero = (width == 32u && input_.env && input_.env->f2i_nan_indefinite) ? false : true;
    Dest(ToInteger(f, sign, width, round, nan_zero));
}

void MaxwellTranslator::ExecI2f(Id src, bool is64) {
    if (ins.Bit<47>()) { Reject("I2F CC"); return; }
    const unsigned float_fmt = ins.U<8, 2>(), int_fmt = ins.U<10, 2>();
    const bool sign = ins.Bit<13>(), neg = ins.Bit<45>(), abs = ins.Bit<49>();
    const unsigned round = ins.U<39, 2>(), sel = ins.U<41, 2>();
    if (float_fmt == 0u || (is64 && float_fmt == 3u)) { Reject("I2F format"); return; }
    if (is64) {
        const Id lo = Half(src, 0), hi = Half(src, 1);
        Id res;
        if (!round) {
            res = sign ? m.Expr(m.F32, Op::OpConvertSToF, m.Cast(m.S64(), src))
                       : m.Expr(m.F32, Op::OpConvertUToF, src);
        } else {
            const Id upper = sign ? m.Expr(m.F64(), Op::OpConvertSToF, ToI(hi))
                                  : m.Expr(m.F64(), Op::OpConvertUToF, hi);
            const Id shifted = m.Binary(Op::OpFMul, upper, m.Bits64(m.F64(), uint64_t(1055u) << 52));
            res = DirectedSum(shifted, m.Expr(m.F64(), Op::OpConvertUToF, lo), round);
        }
        if (neg) res = m.Unary(Op::OpFNegate, res);
        Dest(float_fmt == 1u ? PackHalf(res, m.Real(0.0f), round) : ToU(res));
        return;
    }
    const unsigned bits = 8u << int_fmt;
    Id w = src;
    if (bits < 32u) {
        w = m.Expr(m.U32, sign ? Op::OpBitFieldSExtract : Op::OpBitFieldUExtract, w, K(sel * 8u), K(bits));
    }
    if (abs && sign) w = ToU(m.Ext(m.S32, GLSLstd450SAbs, ToI(w)));
    Id f = FromInteger(w, sign, round);
    if (neg) f = m.Unary(Op::OpFNegate, f);
    if (float_fmt == 1u) Dest(PackHalf(f, m.Real(0.0f), round));
    else if (float_fmt == 2u) Dest(ToU(f));
    else {
        const Id d = m.Cast(m.U64(), m.Expr(m.F64(), Op::OpFConvert, f));
        Dest(Half(d, 0));
        Write(ins.D() + 1u, {Half(d, 1)});
    }
}

void MaxwellTranslator::ExecI2i(Id src_a) {
    const unsigned dst_fmt = ins.U<8, 2>(), src_fmt = ins.U<10, 2>();
    const bool dst_sign = ins.Bit<12>(), src_sign = ins.Bit<13>();
    const unsigned sel = ins.U<41, 3>();
    if (dst_fmt > 2u || src_fmt > 2u) { Reject("I2I 64-bit"); return; }
    const unsigned sbits = 8u << src_fmt, dbits = 8u << dst_fmt;
    Id v = (sbits < 32u) ? m.Expr(m.U32, src_sign ? Op::OpBitFieldSExtract : Op::OpBitFieldUExtract,
                                  src_a, K(sel * 8u), K(sbits))
                         : src_a;
    if (ins.Bit<49>()) v = ToU(m.Ext(m.S32, GLSLstd450SAbs, ToI(v)));
    if (ins.Bit<45>()) v = Neg(v);
    Id res;
    if (ins.Bit<50>()) {
        const uint32_t dmin = (dst_sign && src_sign) ? (dbits == 8u ? 0xffffff80u : dbits == 16u ? 0xffff8000u : 0x80000000u) : 0u;
        const uint32_t dmax = dst_sign ? (dbits == 8u ? 0x7fu : dbits == 16u ? 0x7fffu : 0x7fffffffu)
                                       : (dbits == 8u ? 0xffu : dbits == 16u ? 0xffffu : 0xffffffffu);
        if (!dst_sign && src_sign) v = ToU(m.Ext(m.S32, GLSLstd450SMax, ToI(v), ToI(zero)));
        res = (dst_sign && src_sign)
                  ? ToU(m.Ext(m.S32, GLSLstd450SClamp, ToI(v), ToI(K(dmin)), ToI(K(dmax))))
                  : m.Ext(m.U32, GLSLstd450UClamp, v, K(dmin), K(dmax));
    } else {
        res = (dbits < 32u) ? m.Expr(m.U32, Op::OpBitFieldUExtract, v, zero, K(dbits)) : v;
    }
    Dest(res);
    if (ins.Bit<47>()) {
        SetCC(m.Compare(Op::OpIEqual, res, zero), m.Compare(Op::OpSLessThan, ToI(res), ToI(zero)), m.False, m.False);
    }
}

// -----------------------------------------------------------------------------
// Integer / Logic / Shift / Bitfield / Video / Warp Translators
// -----------------------------------------------------------------------------
void MaxwellTranslator::ExecIadd(Value op_b, bool neg_a, bool po, bool sat, bool x, bool cc) {
    if (sat) { Reject("IADD SAT"); return; }
    const Value a = Read(ins.A());
    const Id va = neg_a ? Neg(a.id) : a.id;
    const Id vb = op_b.id;
    const Id carry_in = x ? Flag(regs.c ? regs.c : m.False) : (po ? one : zero);
    const Id sum1 = Plus(va, vb);
    const Id sum = Plus(sum1, carry_in);
    if (cc) {
        const Id z = m.Compare(Op::OpIEqual, sum, zero);
        const Id s = m.Compare(Op::OpSLessThan, ToI(sum), ToI(zero));
        const Id c1 = m.Compare(Op::OpULessThan, sum1, va);
        const Id c2 = m.Compare(Op::OpULessThan, sum, sum1);
        const Id c = Combine(c1, 1, c2);
        const Id o = m.Compare(Op::OpSLessThan, ToI(And(Xor(va, sum), Xor(vb, sum))), ToI(zero));
        SetCC(z, s, c, o);
    }
    uint32_t src = Value::None;
    if (!neg_a) {
        if (op_b.Tagged() && !a.Tagged()) src = op_b.source;
        else if (a.Tagged() && !op_b.Tagged()) src = a.source;
        else if (op_b.Tagged()) src = op_b.source;
    } else if (op_b.Tagged()) {
        src = op_b.source;
    }
    Dest({sum, src});
}

void MaxwellTranslator::ExecIadd3(Id op_a, Value op_b, Value op_c, unsigned shift) {
    const bool cc = ins.Bit<47>(), x = ins.Bit<48>();
    if (x && shift == 1u) { Reject("IADD3 X+RS"); return; }
    const Id va = ins.Bit<51>() ? Neg(op_a) : op_a;
    const Id vb = ins.Bit<50>() ? Neg(op_b.id) : op_b.id;
    const Id vc = ins.Bit<49>() ? Neg(op_c.id) : op_c.id;
    Id lhs1 = Plus(va, vb);
    if (x) lhs1 = Plus(lhs1, Flag(regs.c ? regs.c : m.False));
    Id lhs2 = lhs1;
    if (shift == 1u) {
        const Id carry = m.Compare(Op::OpULessThan, lhs1, va);
        lhs2 = Plus(Shr(lhs1, K(16)), m.Select(carry, K(0x10000u), zero));
    } else if (shift == 2u) {
        lhs2 = Shl(lhs1, K(16));
    }
    const Id sum = Plus(lhs2, vc);
    if (cc) {
        const Id z = m.Compare(Op::OpIEqual, sum, zero);
        const Id s = m.Compare(Op::OpSLessThan, ToI(sum), ToI(zero));
        const Id c = m.Compare(Op::OpULessThan, sum, lhs2);
        const Id o1 = m.Compare(Op::OpULessThan, lhs1, va);
        const Id o2 = m.Compare(Op::OpSLessThan, ToI(And(Xor(lhs2, sum), Xor(vc, sum))), ToI(zero));
        SetCC(z, s, c, Combine(o1, 1, o2));
    }
    const uint32_t src = (!ins.Bit<50>() && op_b.Tagged()) ? op_b.source
                       : (!ins.Bit<49>() && op_c.Tagged()) ? op_c.source : Value::None;
    Dest({sum, src});
}

void MaxwellTranslator::ExecIscadd(Value op_b, bool cc, bool neg_a, bool neg_b, unsigned scale) {
    const Value a = Read(ins.A());
    const bool po = neg_a && neg_b;
    Id va = a.id, vb = op_b.id;
    if (po) {
        vb = Plus(vb, one);
    } else {
        if (neg_a) va = Neg(va);
        if (neg_b) vb = Neg(vb);
    }
    const Id scaled = scale ? Shl(va, K(scale)) : va;
    const Id sum = Plus(scaled, vb);
    if (cc) {
        const Id z = m.Compare(Op::OpIEqual, sum, zero);
        const Id s = m.Compare(Op::OpSLessThan, ToI(sum), ToI(zero));
        const Id c = m.Compare(Op::OpULessThan, sum, scaled);
        const Id o = m.Compare(Op::OpSLessThan, ToI(And(Xor(scaled, sum), Xor(vb, sum))), ToI(zero));
        SetCC(z, s, c, o);
    }
    uint32_t src = Value::None;
    if (!neg_b && op_b.Tagged()) src = op_b.source;
    else if (!neg_a && scale == 0u && a.Tagged()) src = a.source;
    Dest({sum, src});
}

void MaxwellTranslator::ExecXmad(Value src_b, Value src_c, unsigned sel_mode, bool half_b,
                                 bool psl, bool mrg, bool x) {
    if (x || ins.Bit<47>() || sel_mode == 3u || sel_mode > 4u) { Reject("XMAD mode"); return; }
    const Value va = Read(ins.A());
    auto half = [&](Id w, bool hi, bool sign) {
        return m.Expr(m.U32, sign ? Op::OpBitFieldSExtract : Op::OpBitFieldUExtract,
                      w, K(hi ? 16u : 0u), K(16));
    };
    const Id op_a = half(va.id, ins.Bit<53>(), ins.Bit<48>());
    const Id op_b = half(src_b.id, half_b, ins.Bit<49>());
    Id prod = Times(op_a, op_b);
    if (psl) prod = Shl(prod, K(16));
    Id op_c = src_c.id;
    if (sel_mode == 1u) op_c = half(src_c.id, false, false);
    else if (sel_mode == 2u) op_c = half(src_c.id, true, false);
    else if (sel_mode == 4u) op_c = Plus(Shl(src_b.id, K(16)), src_c.id);
    Id res = Plus(prod, op_c);
    if (mrg) {
        res = m.Expr(m.U32, Op::OpBitFieldInsert, res, half(src_b.id, false, false), K(16), K(16));
    }
    uint32_t src = Value::None;
    if (sel_mode == 0u && src_c.Tagged()) src = src_c.source;
    else if (!psl && !mrg && !ins.Bit<53>() && !half_b) {
        if (m.Known(op_a) && m.Bits(op_a) == 1u && src_b.Tagged()) src = src_b.source;
        else if (m.Known(op_b) && m.Bits(op_b) == 1u && va.Tagged()) src = va.source;
    }
    Dest({res, src});
}

void MaxwellTranslator::ExecImnmx(Id op_b) {
    if (ins.Bit<47>() || ins.U<43, 2>()) { Reject("IMNMX mode"); return; }
    const bool sign = ins.Bit<48>();
    const Id pred = Predicate(ins.U<39, 4>());
    const Id a = Read(ins.A()).id;
    const Id lo = m.Ext(sign ? m.S32 : m.U32, sign ? GLSLstd450SMin : GLSLstd450UMin,
                        sign ? ToI(a) : a, sign ? ToI(op_b) : op_b);
    const Id hi = m.Ext(sign ? m.S32 : m.U32, sign ? GLSLstd450SMax : GLSLstd450UMax,
                        sign ? ToI(a) : a, sign ? ToI(op_b) : op_b);
    Dest(ToU(m.Select(pred, lo, hi)));
}

static Id IntCmp(Module& m, Id a, Id b, unsigned cmp, bool sign, Id zero) {
    const Id eq = m.Compare(Op::OpIEqual, a, b);
    const Id lt = sign ? m.Compare(Op::OpSLessThan, m.Cast(m.S32, a), m.Cast(m.S32, b))
                       : m.Compare(Op::OpULessThan, a, b);
    const Id gt = sign ? m.Compare(Op::OpSGreaterThan, m.Cast(m.S32, a), m.Cast(m.S32, b))
                       : m.Compare(Op::OpUGreaterThan, a, b);
    (void)zero;
    switch (cmp & 7u) {
    case 0: return m.False;
    case 1: return lt;
    case 2: return eq;
    case 3: return m.Unary(Op::OpLogicalNot, gt);
    case 4: return gt;
    case 5: return m.Unary(Op::OpLogicalNot, eq);
    case 6: return m.Unary(Op::OpLogicalNot, lt);
    default: return m.True;
    }
}

void MaxwellTranslator::ExecIset(Id src_b) {
    if (ins.Bit<43>() && ins.Bit<47>()) { Reject("ISET.CC+X"); return; }
    const Id a = Read(ins.A()).id;
    const bool sign = ins.Bit<48>();
    Id cmp = IntCmp(m, a, src_b, ins.U<49, 3>(), sign, zero);
    if (ins.Bit<43>()) {
        // Extended compare uses prior C and Z flags
        const Id cin = Flag(regs.c ? regs.c : m.False);
        const Id zf = regs.z ? regs.z : m.False;
        const Id inter = Plus(Plus(a, Not(src_b)), cin);
        const Id flip = sign ? m.False : m.Compare(Op::OpLogicalNotEqual,
                                                   m.Compare(Op::OpSLessThan, ToI(a), ToI(zero)),
                                                   m.Compare(Op::OpSLessThan, ToI(src_b), ToI(zero)));
        const Id iz = m.Compare(Op::OpIEqual, inter, zero);
        const Id lt0 = m.Compare(Op::OpSLessThan, ToI(inter), ToI(zero));
        const Id ge0 = m.Compare(Op::OpSGreaterThanEqual, ToI(inter), ToI(zero));
        const Id gt0 = m.Compare(Op::OpSGreaterThan, ToI(inter), ToI(zero));
        const Id le0 = m.Compare(Op::OpSLessThanEqual, ToI(inter), ToI(zero));
        switch (ins.U<49, 3>()) {
        case 0: cmp = m.False; break;
        case 1: cmp = m.Select(flip, ge0, lt0); break;
        case 2: cmp = Combine(iz, 0, zf); break;
        case 3: cmp = Combine(m.Select(flip, ge0, lt0), 1, Combine(iz, 0, zf)); break;
        case 4: cmp = Combine(m.Select(flip, le0, gt0), 1, Combine(iz, 0, Inv(zf))); break;
        case 5: cmp = Combine(Inv(iz), 1, Combine(iz, 0, Inv(zf))); break;
        case 6: cmp = Combine(m.Select(flip, lt0, ge0), 1, Combine(iz, 0, zf)); break;
        default: cmp = m.True; break;
        }
    }
    const Id test = Combine(cmp, ins.U<45, 2>(), Predicate(ins.U<39, 4>()));
    const Id res = m.Select(test, K(ins.Bit<44>() ? 0x3f800000u : UINT32_MAX), zero);
    Dest(res);
    if (ins.Bit<47>()) {
        const Id iz = m.Compare(Op::OpIEqual, res, zero);
        SetCC(iz, ins.Bit<44>() ? m.False : Inv(iz), m.False, m.False);
    }
}

void MaxwellTranslator::ExecIsetp(Id op_b) {
    const Id a = Read(ins.A()).id;
    const bool sign = ins.Bit<48>();
    Id cmp = IntCmp(m, a, op_b, ins.U<49, 3>(), sign, zero);
    if (ins.Bit<43>()) {
        const Id cin = Flag(regs.c ? regs.c : m.False);
        const Id zf = regs.z ? regs.z : m.False;
        const Id inter = Plus(Plus(a, Not(op_b)), cin);
        const Id flip = sign ? m.False : m.Compare(Op::OpLogicalNotEqual,
                                                   m.Compare(Op::OpSLessThan, ToI(a), ToI(zero)),
                                                   m.Compare(Op::OpSLessThan, ToI(op_b), ToI(zero)));
        const Id iz = m.Compare(Op::OpIEqual, inter, zero);
        const Id lt0 = m.Compare(Op::OpSLessThan, ToI(inter), ToI(zero));
        const Id ge0 = m.Compare(Op::OpSGreaterThanEqual, ToI(inter), ToI(zero));
        const Id gt0 = m.Compare(Op::OpSGreaterThan, ToI(inter), ToI(zero));
        const Id le0 = m.Compare(Op::OpSLessThanEqual, ToI(inter), ToI(zero));
        switch (ins.U<49, 3>()) {
        case 0: cmp = m.False; break;
        case 1: cmp = m.Select(flip, ge0, lt0); break;
        case 2: cmp = Combine(iz, 0, zf); break;
        case 3: cmp = Combine(m.Select(flip, ge0, lt0), 1, Combine(iz, 0, zf)); break;
        case 4: cmp = Combine(m.Select(flip, le0, gt0), 1, Combine(iz, 0, Inv(zf))); break;
        case 5: cmp = Combine(Inv(iz), 1, Combine(iz, 0, Inv(zf))); break;
        case 6: cmp = Combine(m.Select(flip, lt0, ge0), 1, Combine(iz, 0, zf)); break;
        default: cmp = m.True; break;
        }
    }
    const Id rhs = Predicate(ins.U<39, 4>());
    const unsigned bop = ins.U<45, 2>();
    SetPred(ins.U<3, 3>(), Combine(cmp, bop, rhs));
    SetPred(ins.U<0, 3>(), Combine(Inv(cmp), bop, rhs));
}

void MaxwellTranslator::ExecIcmp(Id src_a, Id operand) {
    const Id cmp = IntCmp(m, operand, zero, ins.U<49, 3>(), ins.Bit<48>(), zero);
    Dest(m.Select(cmp, Read(ins.A()).id, src_a));
}

void MaxwellTranslator::ExecLeaLo(Value base) {
    if (ins.Bit<46>() || ins.Bit<47>() || ins.U<48, 3>() != 7u) { Reject("LEA.LO mode"); return; }
    const Value a = Read(ins.A());
    const unsigned scale = ins.U<39, 5>();
    Id off = ins.Bit<45>() ? Neg(a.id) : a.id;
    if (scale) off = Shl(off, K(scale));
    const uint32_t src = base.Tagged() ? base.source : (!ins.Bit<45>() && !scale && a.Tagged() ? a.source : Value::None);
    Dest({Plus(base.id, off), src});
}

void MaxwellTranslator::ExecLeaHi(Value base, Id off_hi, unsigned scale, bool neg, bool x) {
    if (x || ins.Bit<47>() || ins.U<48, 3>() != 7u) { Reject("LEA.HI mode"); return; }
    Id off = Pair(Read(ins.A()).id, off_hi);
    if (neg) off = Neg(off);
    const Id shifted = Half(Shr(off, K(32u - scale)), 0);
    Dest({Plus(base.id, shifted), base.source});
}

void MaxwellTranslator::ExecLop(Id op_b, bool x, bool cc, bool inv_a, bool inv_b,
                                unsigned bit_op, int pred_op, unsigned dest_pred) {
    if (x) { Reject("LOP X"); return; }
    const Value va = Read(ins.A());
    const Id a = inv_a ? Not(va.id) : va.id;
    const Id b = inv_b ? Not(op_b) : op_b;
    Id res;
    switch (bit_op) {
    case 0: res = And(a, b); break;
    case 1: res = Or(a, b); break;
    case 2: res = Xor(a, b); break;
    default: res = b; break;
    }
    if (pred_op >= 0) SetPred(dest_pred, PredOp(res, unsigned(pred_op)));
    if (cc) {
        SetCC(m.Compare(Op::OpIEqual, res, zero), m.Compare(Op::OpSLessThan, ToI(res), ToI(zero)),
              m.False, m.False);
    }
    Dest({res, (res == va.id) ? va.source : Value::None});
}

void MaxwellTranslator::ExecLop3(Id op_b, Id op_c, unsigned lut, int pred_op, unsigned dest_pred) {
    if (ins.Bit<47>()) { Reject("LOP3 CC"); return; }
    const Value va = Read(ins.A());
    const Id a = va.id, b = op_b, c = op_c;
    auto pair2 = [&](unsigned table) -> Id {
        switch (table) {
        case 0: return zero;
        case 1: return Not(Or(b, c));
        case 2: return And(Not(b), c);
        case 3: return Not(b);
        case 4: return And(b, Not(c));
        case 5: return Not(c);
        case 6: return Xor(b, c);
        case 7: return Not(And(b, c));
        case 8: return And(b, c);
        case 9: return Not(Xor(b, c));
        case 10: return c;
        case 11: return Or(Not(b), c);
        case 12: return b;
        case 13: return Or(b, Not(c));
        case 14: return Or(b, c);
        default: return K(UINT32_MAX);
        }
    };
    const Id lo = pair2(lut & 15u), hi = pair2(lut >> 4);
    const Id res = (lo == hi) ? lo : Xor(lo, And(a, Xor(lo, hi)));
    if (pred_op >= 0) SetPred(dest_pred, PredOp(res, unsigned(pred_op)));
    Dest({res, (res == va.id) ? va.source : Value::None});
}

void MaxwellTranslator::ExecShl(Id shift) {
    if (ins.Bit<43>() || ins.Bit<47>()) { Reject("SHL mode"); return; }
    const Value va = Read(ins.A());
    Id res;
    if (ins.Bit<39>()) {
        res = Shl(va.id, And(shift, K(31)));
    } else if (m.Known(shift)) {
        const uint32_t n = m.Bits(shift);
        res = n < 32u ? (n ? Shl(va.id, K(n)) : va.id) : zero;
        if (n == 4u && va.Tagged() && !(va.source & Indirect)) {
            Dest({res, PackedBase(va.source)});
            return;
        }
    } else {
        res = m.Select(m.Compare(Op::OpULessThan, shift, K(32)), Shl(va.id, shift), zero);
    }
    Dest(res);
}

void MaxwellTranslator::ExecShr(Id shift) {
    if (ins.Bit<43>() || ins.Bit<47>()) { Reject("SHR mode"); return; }
    Id base = Read(ins.A()).id;
    if (ins.Bit<40>()) base = m.Unary(Op::OpBitReverse, base);
    const bool wrap = ins.Bit<39>(), sign = ins.Bit<48>();
    const Id eff = wrap ? And(shift, K(31)) : shift;
    Id res = sign ? ToU(m.Binary(Op::OpShiftRightArithmetic, ToI(base), eff)) : Shr(base, eff);
    if (!wrap) {
        const Id fill = sign ? ToU(m.Binary(Op::OpShiftRightArithmetic, ToI(base), K(31))) : zero;
        res = m.Select(m.Compare(Op::OpULessThan, shift, K(32)), res, fill);
    }
    Dest(res);
}

void MaxwellTranslator::ExecShf(Id shift, Id hi, bool right) {
    const unsigned max_sh = ins.U<37, 2>();
    if (ins.Bit<47>() || ins.U<48, 2>() || max_sh == 1u) { Reject("SHF mode"); return; }
    const bool wrap = ins.Bit<50>(), wide = max_sh >= 2u, sign = max_sh == 3u;
    const Id lo = Read(ins.A()).id;
    const Id eff = wrap ? And(shift, K(wide ? 63u : 31u))
                        : m.Ext(m.U32, GLSLstd450UMin, shift, K(wide ? 63u : 32u));
    const Id bits = Pair(lo, hi);
    const Id shifted = right ? (sign ? m.Cast(m.U64(), m.Binary(Op::OpShiftRightArithmetic, m.Cast(m.S64(), bits), eff))
                                     : Shr(bits, eff))
                             : Shl(bits, eff);
    Dest(Half(shifted, right ? 0u : 1u));
}

void MaxwellTranslator::ExecBfe(Id src) {
    const Id off = m.Expr(m.U32, Op::OpBitFieldUExtract, src, zero, K(8));
    const Id cnt = m.Expr(m.U32, Op::OpBitFieldUExtract, src, K(8), K(8));
    const Id zc = m.Compare(Op::OpIEqual, cnt, zero);
    const Id rep = m.Compare(Op::OpUGreaterThanEqual, off, K(32));
    const Id safe_off = m.Select(rep, K(32), off);
    const Id rem = Minus(K(32), safe_off);
    const Id safe_cnt = m.Select(m.Compare(Op::OpUGreaterThan, cnt, rem), rem, cnt);
    Id base = Read(ins.A()).id;
    if (ins.Bit<40>()) base = m.Unary(Op::OpBitReverse, base);
    const bool sign = ins.Bit<48>();
    Id res = m.Expr(m.U32, sign ? Op::OpBitFieldSExtract : Op::OpBitFieldUExtract, base, safe_off, safe_cnt);
    if (sign) {
        const Id fill = m.Select(m.Compare(Op::OpSLessThan, ToI(base), ToI(zero)), K(UINT32_MAX), zero);
        res = m.Select(rep, fill, res);
    }
    res = m.Select(zc, zero, res);
    Dest(res);
    if (ins.Bit<47>()) {
        SetCC(m.Compare(Op::OpIEqual, res, zero), m.Compare(Op::OpSLessThan, ToI(res), ToI(zero)),
              m.False, m.False);
    }
}

void MaxwellTranslator::ExecBfi(Id src_a, Id base) {
    const Id off = m.Expr(m.U32, Op::OpBitFieldUExtract, src_a, zero, K(8));
    const Id cnt = m.Expr(m.U32, Op::OpBitFieldUExtract, src_a, K(8), K(8));
    const Id over = m.Compare(Op::OpUGreaterThanEqual, off, K(32));
    const Id rem = Minus(K(32), off);
    const Id safe_cnt = m.Select(m.Compare(Op::OpUGreaterThan, cnt, rem), rem, cnt);
    const Id raw = m.Expr(m.U32, Op::OpBitFieldInsert, base, Read(ins.A()).id, off, safe_cnt);
    const Id res = m.Select(over, base, raw);
    Dest(res);
    if (ins.Bit<47>()) {
        SetCC(m.Compare(Op::OpIEqual, res, zero), m.Compare(Op::OpSLessThan, ToI(res), ToI(zero)),
              m.False, m.False);
    }
}

void MaxwellTranslator::ExecFlo(Id src) {
    if (ins.Bit<47>()) { Reject("FLO CC"); return; }
    const Id v = ins.Bit<40>() ? Not(src) : src;
    Id res = ToU(m.Ext(m.S32, ins.Bit<48>() ? GLSLstd450FindSMsb : GLSLstd450FindUMsb,
                       ins.Bit<48>() ? ToI(v) : v));
    if (ins.Bit<41>()) {
        const Id nf = m.Compare(Op::OpIEqual, res, K(UINT32_MAX));
        res = m.Select(nf, res, Xor(res, K(31)));
    }
    Dest(res);
}

void MaxwellTranslator::ExecPrmt(Id selector, Id src_c) {
    if (ins.U<48, 3>()) { Reject("PRMT mode"); return; }
    const Id a = Read(ins.A()).id;
    Id res = zero;
    for (unsigned b = 0; b < 4u; ++b) {
        const Id nib = m.Expr(m.U32, Op::OpBitFieldUExtract, selector, K(b * 4u), K(4));
        const Id idx = And(nib, K(7));
        const Id src = m.Select(m.Compare(Op::OpULessThan, idx, K(4)), a, src_c);
        const Id off = Shl(And(idx, K(3)), K(3));
        const Id val = m.Expr(m.U32, Op::OpBitFieldUExtract, src, off, K(8));
        const Id sgn = m.Expr(m.U32, Op::OpBitFieldSExtract, src, Plus(off, K(7)), one);
        const Id rep = Test(And(nib, K(8)));
        res = m.Expr(m.U32, Op::OpBitFieldInsert, res, m.Select(rep, sgn, val), K(b * 8u), K(8));
    }
    Dest(res);
}

void MaxwellTranslator::ExecShfl() {
    if (guard != m.True) {
        const auto index = saved_.size();
        saved_.push_back(regs);
        const Id active = m.Fresh(), skip = m.current, join = m.Fresh();
        m.Emit(Op::OpSelectionMerge, join, spv::SelectionControlMask::MaskNone);
        m.Emit(Op::OpBranchConditional, guard, active, join);
        m.Emit(Op::OpLabel, active);
        guard = m.True;
        ExecShfl();
        const Id tail = m.current;
        m.Emit(Op::OpBranch, join);
        m.Emit(Op::OpLabel, join);
        Join(skip, saved_[index], tail, regs);
        saved_.pop_back();
        return;
    }
    m.Require(Capability::GroupNonUniform);
    const Id scope = K(Word(spv::Scope::Subgroup));
    const bool a_imm = ins.Bit<28>(), b_imm = ins.Bit<29>();
    const uint32_t imm_a = ins.U<20, 5>(), imm_b = ins.U<34, 13>();
    const unsigned mode = ins.U<30, 2>(), pred_dst = ins.U<48, 3>();
    const Id val = Read(ins.A()).id;
    if (Stage() == ProgramStage::Fragment && a_imm && b_imm && imm_b == ((28u << 8) | 3u)) {
        if (mode == 0u && imm_a <= 3u) {
            m.Require(Capability::GroupNonUniformQuad);
            Dest(m.Expr(m.U32, Op::OpGroupNonUniformQuadBroadcast, scope, val, K(imm_a)));
            SetPred(pred_dst, m.True);
            return;
        }
        if (mode == 3u && imm_a >= 1u && imm_a <= 3u) {
            m.Require(Capability::GroupNonUniformQuad);
            Dest(m.Expr(m.U32, Op::OpGroupNonUniformQuadSwap, scope, val, K(imm_a - 1u)));
            SetPred(pred_dst, m.True);
            return;
        }
    }
    m.Require(Capability::GroupNonUniformShuffle);
    const Id lane = SystemRegister(0);
    const Id right = a_imm ? K(imm_a) : And(Read(ins.Reg20()).id, K(31));
    const Id ctrl = b_imm ? K(imm_b) : Read(ins.Reg39()).id;
    const Id seg = And(Shr(ctrl, K(8)), K(31));
    const Id base = And(lane, seg);
    const Id limit = Or(base, And(And(ctrl, K(31)), Not(seg)));
    const Id target = mode == 0u ? Or(base, And(right, Not(seg))) :
                      mode == 1u ? Minus(lane, right) :
                      mode == 2u ? Plus(lane, right) : Xor(lane, right);
    const Id valid = mode == 1u ? Combine(m.Compare(Op::OpUGreaterThanEqual, lane, right), 0,
                                          m.Compare(Op::OpUGreaterThanEqual, target, limit))
                                : m.Compare(Op::OpULessThanEqual, target, limit);
    SetPred(pred_dst, valid);
    Dest(m.Expr(m.U32, Op::OpGroupNonUniformShuffle, scope, val, m.Select(valid, target, lane)));
}

void MaxwellTranslator::ExecVote() {
    if (guard != m.True) {
        const auto index = saved_.size();
        saved_.push_back(regs);
        const Id active = m.Fresh(), skip = m.current, join = m.Fresh();
        m.Emit(Op::OpSelectionMerge, join, spv::SelectionControlMask::MaskNone);
        m.Emit(Op::OpBranchConditional, guard, active, join);
        m.Emit(Op::OpLabel, active);
        guard = m.True;
        ExecVote();
        const Id tail = m.current;
        m.Emit(Op::OpBranch, join);
        m.Emit(Op::OpLabel, join);
        Join(skip, saved_[index], tail, regs);
        saved_.pop_back();
        return;
    }
    m.Require(Capability::GroupNonUniform);
    m.Require(Capability::GroupNonUniformBallot);
    m.Require(Capability::GroupNonUniformVote);
    const Id scope = K(Word(spv::Scope::Subgroup));
    const Id p = Predicate(ins.U<39, 4>());
    const Id ballot = m.Extract(m.U32, m.Expr(m.Vector(m.U32, 4), Op::OpGroupNonUniformBallot, scope, p), 0);
    Dest(ballot);
    const unsigned fn = ins.U<48, 2>();
    if (fn > 2u) { Reject("VOTE op"); return; }
    constexpr Op ops[]{Op::OpGroupNonUniformAll, Op::OpGroupNonUniformAny, Op::OpGroupNonUniformAllEqual};
    SetPred(ins.U<45, 3>(), m.Expr(m.Bool, ops[fn], scope, p));
}

void MaxwellTranslator::ExecBar() {
    if (guard != m.True || (ins.raw & 0x0000009b00000000ull) != 0x0000008000000000ull ||
        !ins.Bit<43>() || !ins.Bit<44>() || ins.U<8, 8>() || ins.U<20, 12>()) {
        Reject("BAR mode");
        return;
    }
    m.Emit(Op::OpControlBarrier, K(2), K(2), K(0x108u));
}

void MaxwellTranslator::ExecMembar() {
    const unsigned scope = ins.U<8, 2>();
    const bool wg_scope_ok = (Stage() == ProgramStage::Compute || Stage() == ProgramStage::TessControl);
    const bool use_dev = (scope != 0u) || !wg_scope_ok;
    if (use_dev) has_device_barrier = true;
    m.Emit(Op::OpMemoryBarrier, K(use_dev ? 1u : 2u), K(use_dev ? (wg_scope_ok ? 0x948u : 0x848u) : 0x108u));
}

static Id ExtractVideo(Module& m, Id val, unsigned width, unsigned sel, bool sign, Id k_u32) {
    (void)k_u32;
    if (width == 2u) return val;
    const unsigned bits = (width == 1u) ? 16u : 8u;
    return m.Expr(m.U32, sign ? Op::OpBitFieldSExtract : Op::OpBitFieldUExtract,
                  val, m.Constant(sel * bits), m.Constant(bits));
}

void MaxwellTranslator::ExecVmad() {
    if (ins.Bit<47>() || ins.Bit<55>() || ins.U<51, 2>() || ins.Bit<53>() || ins.Bit<54>()) {
        Reject("VMAD mode");
        return;
    }
    const bool b_reg = ins.Bit<50>();
    const Id sa = Read(ins.A()).id;
    const Id sb = b_reg ? Read(ins.Reg20()).id : K(ins.U<20, 16>());
    const Id sc = Read(ins.Reg39()).id;
    const Id oa = ExtractVideo(m, sa, ins.U<37, 2>(), ins.U<36, 2>(), ins.Bit<48>(), m.U32);
    const Id ob = ExtractVideo(m, sb, b_reg ? ins.U<29, 2>() : 1u, b_reg ? ins.U<28, 2>() : 0u,
                               ins.Bit<49>(), m.U32);
    Dest(Plus(Times(oa, ob), sc));
}

void MaxwellTranslator::ExecVmnmx() {
    if (ins.Bit<47>() || ins.Bit<55>()) {
        Reject("VMNMX mode");
        return;
    }
    const unsigned op = ins.U<51, 3>();
    if (op != 4u && op != 5u && op != 6u) {
        Reject("VMNMX op");
        return;
    }
    const auto extract = [&](Id val, unsigned width, unsigned sel, bool is_signed) -> Id {
        if (width == 3u) return val;
        const unsigned bits = (width == 2u) ? 16u : 8u;
        const unsigned shift = sel * bits;
        if (shift >= 32u) return zero;
        return m.Expr(m.U32, is_signed ? Op::OpBitFieldSExtract : Op::OpBitFieldUExtract,
                      val, m.Constant(shift), m.Constant(bits));
    };
    const bool b_reg = ins.Bit<50>();
    const bool a_sign = ins.Bit<48>();
    const bool b_sign = ins.Bit<49>();
    const bool dst_sign = ins.Bit<54>();
    const bool take_max = ins.Bit<56>();
    const Id sa = Read(ins.A()).id;
    const Id sb = b_reg ? Read(ins.Reg20()).id : K(ins.U<20, 16>());
    const Id sc = Read(ins.Reg39()).id;
    const Id oa = extract(sa, ins.U<37, 2>(), ins.U<36, 2>(), a_sign);
    const Id ob = extract(sb, b_reg ? ins.U<29, 2>() : 2u, b_reg ? ins.U<28, 2>() : 0u, b_sign);
    const Id cmp1 = m.Compare(take_max ? (b_sign ? Op::OpSGreaterThan : Op::OpUGreaterThan)
                                       : (b_sign ? Op::OpSLessThan : Op::OpULessThan),
                              oa, ob);
    const Id lhs = m.Select(cmp1, oa, ob);
    if (op == 4u) {
        Dest(Plus(lhs, sc));
        return;
    }
    const bool op2_max = (op == 6u);
    const Id cmp2 = m.Compare(op2_max ? (dst_sign ? Op::OpSGreaterThan : Op::OpUGreaterThan)
                                      : (dst_sign ? Op::OpSLessThan : Op::OpULessThan),
                              lhs, sc);
    Dest(m.Select(cmp2, lhs, sc));
}

void MaxwellTranslator::ExecVsetp() {
    const bool b_reg = ins.Bit<50>();
    const Id sa = Read(ins.A()).id;
    const Id sb = b_reg ? Read(ins.Reg20()).id : K(ins.U<20, 16>());
    const Id oa = ExtractVideo(m, sa, ins.U<37, 2>(), ins.U<36, 2>(), ins.Bit<48>(), m.U32);
    const Id ob = ExtractVideo(m, sb, b_reg ? ins.U<29, 2>() : 1u, b_reg ? ins.U<28, 2>() : 0u,
                               ins.Bit<49>(), m.U32);
    const unsigned vcmp = ins.U<43, 5>();
    unsigned cmp = 0u;
    if (vcmp <= 3u) cmp = vcmp;
    else if (vcmp >= 16u && vcmp <= 19u) cmp = vcmp - 12u;
    else { Reject("VSETP compare"); return; }
    const Id res = IntCmp(m, oa, ob, cmp, ins.Bit<49>(), zero);
    const Id rhs = Predicate(ins.U<39, 4>());
    const unsigned bop = ins.U<45, 2>();
    SetPred(ins.U<3, 3>(), Combine(res, bop, rhs));
    SetPred(ins.U<0, 3>(), Combine(Inv(res), bop, rhs));
}

void MaxwellTranslator::Step(const CfgNode& node) {
    if (node.kind == CfgNode::Kind::Exit) {
        Return(m.True);
        return;
    }
    if (node.kind == CfgNode::Kind::CondExit) {
        Return(BranchTest(node));
        return;
    }
    guard = Predicate(ins.Guard());
    guard_key = (ins.Guard() & 8u) ? (Predicate(ins.Guard() & 7u) | 0x80000000u) : guard;
    if (guard == m.False) return;

    switch (op_) {
    case Op53::NOP:
    case Op53::DEPBAR:
    case Op53::SSY:
    case Op53::PBK:
    case Op53::PCNT:
    case Op53::PEXIT:
    case Op53::PLONGJMP:
    case Op53::PRET:
    case Op53::RAM:
    case Op53::SAM:
        break;
    case Op53::KIL: Discard(); break;

    case Op53::MOV_reg: Dest(Read(ins.Reg20())); break;
    case Op53::MOV_cbuf: Dest(Ubo(ins.CbufBank(), ins.CbufOffset())); break;
    case Op53::MOV_imm: Dest(Imm20U()); break;
    case Op53::MOV32I: Dest(Imm32U()); break;

    case Op53::SEL_reg: { const auto a = Read(ins.A()), b = Read(ins.Reg20()); const Id p = Predicate(ins.U<39, 4>()); Dest({m.Select(p, a.id, b.id), SelectBase(p, a, b)}); break; }
    case Op53::SEL_cbuf: { const auto a = Read(ins.A()), b = Ubo(ins.CbufBank(), ins.CbufOffset()); const Id p = Predicate(ins.U<39, 4>()); Dest({m.Select(p, a.id, b.id), SelectBase(p, a, b)}); break; }
    case Op53::SEL_imm: { const auto a = Read(ins.A()); const Value b{Imm20U()}; const Id p = Predicate(ins.U<39, 4>()); Dest({m.Select(p, a.id, b.id), SelectBase(p, a, b)}); break; }

    case Op53::S2R: Dest(SystemRegister(ins.Reg20())); break;
    case Op53::P2R_imm: {
        const uint32_t mask = Imm20Bits();
        const bool pr = !ins.Bit<40>();
        const unsigned count = pr ? 7u : 4u, off = ins.U<41, 2>() * 8u;
        Id val = And(Read(ins.A()).id, K(~(mask << off)));
        for (unsigned i = 0; i < count; ++i) {
            if (!(mask & (1u << i))) continue;
            const Id b = pr ? Predicate(i) : (i == 0 ? regs.z : i == 1 ? regs.s : i == 2 ? regs.c : regs.o);
            val = Or(val, m.Select(b, K(1u << (i + off)), zero));
        }
        Dest(val);
        break;
    }
    case Op53::R2P_reg:
    case Op53::R2P_cbuf:
    case Op53::R2P_imm: {
        const Id mask = (op_ == Op53::R2P_reg) ? Read(ins.Reg20()).id :
                          (op_ == Op53::R2P_cbuf) ? Ubo(ins.CbufBank(), ins.CbufOffset()).id : Imm20U();
        const Id src = Read(ins.A()).id;
        const bool pr = !ins.Bit<40>();
        const unsigned count = pr ? 7u : 4u, off = ins.U<41, 2>() * 8u;
        for (unsigned i = 0; i < count; ++i) {
            const Id bit = Test(And(src, K(1u << (off + i))));
            const Id en = Test(And(mask, K(1u << i)));
            if (pr) SetPred(i, m.Select(en, bit, Predicate(i)));
            else {
                Id& fl = (i == 0) ? regs.z : (i == 1) ? regs.s : (i == 2) ? regs.c : regs.o;
                fl = m.Select(guard, m.Select(en, bit, fl), fl);
            }
        }
        break;
    }
    case Op53::PSET: {
        const Id r1 = Combine(Predicate(ins.U<12, 4>()), ins.U<24, 2>(), Predicate(ins.U<29, 4>()));
        const Id r2 = Combine(r1, ins.U<45, 2>(), Predicate(ins.U<39, 4>()));
        const Id res = m.Select(r2, K(ins.Bit<44>() ? 0x3f800000u : UINT32_MAX), zero);
        Dest(res);
        if (ins.Bit<47>()) {
            const Id iz = m.Compare(Op::OpIEqual, res, zero);
            SetCC(iz, ins.Bit<44>() ? m.False : Inv(iz), m.False, m.False);
        }
        break;
    }
    case Op53::PSETP: {
        const Id pa = Predicate(ins.U<12, 4>()), pb = Predicate(ins.U<29, 4>()), pc_p = Predicate(ins.U<39, 4>());
        const unsigned b1 = ins.U<24, 2>(), b2 = ins.U<45, 2>();
        SetPred(ins.U<3, 3>(), Combine(Combine(pa, b1, pb), b2, pc_p));
        SetPred(ins.U<0, 3>(), Combine(Combine(Inv(pa), b1, pb), b2, pc_p));
        break;
    }
    case Op53::CSET: {
        const Id res = m.Select(Combine(EvalFlowTestExact(ins.U<8, 5>()), ins.U<45, 2>(), Predicate(ins.U<39, 4>())),
                                K(ins.Bit<44>() ? 0x3f800000u : UINT32_MAX), zero);
        Dest(res);
        if (ins.Bit<47>()) {
            const Id iz = m.Compare(Op::OpIEqual, res, zero);
            SetCC(iz, ins.Bit<44>() ? m.False : Inv(iz), m.False, m.False);
        }
        break;
    }
    case Op53::CSETP: {
        const Id cc_t = EvalFlowTestExact(ins.U<8, 5>());
        const Id rhs = Predicate(ins.U<39, 4>());
        const unsigned bop = ins.U<45, 2>();
        SetPred(ins.U<3, 3>(), Combine(cc_t, bop, rhs));
        SetPred(ins.U<0, 3>(), Combine(Inv(cc_t), bop, rhs));
        break;
    }

    // Float32
    case Op53::FADD_reg: ExecFadd(ToF(Read(ins.Reg20()).id), ins.Bit<50>(), ins.Bit<47>(), ins.Bit<44>(), ins.U<39, 2>(), ins.Bit<46>(), ins.Bit<48>(), ins.Bit<49>(), ins.Bit<45>()); break;
    case Op53::FADD_cbuf: ExecFadd(ToF(Ubo(ins.CbufBank(), ins.CbufOffset()).id), ins.Bit<50>(), ins.Bit<47>(), ins.Bit<44>(), ins.U<39, 2>(), ins.Bit<46>(), ins.Bit<48>(), ins.Bit<49>(), ins.Bit<45>()); break;
    case Op53::FADD_imm: ExecFadd(Imm20F(), ins.Bit<50>(), ins.Bit<47>(), ins.Bit<44>(), ins.U<39, 2>(), ins.Bit<46>(), ins.Bit<48>(), ins.Bit<49>(), ins.Bit<45>()); break;
    case Op53::FADD32I: ExecFadd(Imm32F(), false, ins.Bit<52>(), ins.Bit<55>(), 0u, ins.Bit<54>(), ins.Bit<56>(), ins.Bit<57>(), ins.Bit<53>()); break;

    case Op53::FMUL_reg: ExecFmul(ToF(Read(ins.Reg20()).id), ins.U<44, 2>(), ins.U<39, 2>(), ins.U<41, 3>(), ins.Bit<50>(), ins.Bit<47>(), ins.Bit<48>()); break;
    case Op53::FMUL_cbuf: ExecFmul(ToF(Ubo(ins.CbufBank(), ins.CbufOffset()).id), ins.U<44, 2>(), ins.U<39, 2>(), ins.U<41, 3>(), ins.Bit<50>(), ins.Bit<47>(), ins.Bit<48>()); break;
    case Op53::FMUL_imm: ExecFmul(Imm20F(), ins.U<44, 2>(), ins.U<39, 2>(), ins.U<41, 3>(), ins.Bit<50>(), ins.Bit<47>(), ins.Bit<48>()); break;
    case Op53::FMUL32I: ExecFmul(Imm32F(), ins.U<53, 2>(), 0u, 0u, ins.Bit<55>(), ins.Bit<52>(), false); break;

    case Op53::FFMA_reg: ExecFfma(ToF(Read(ins.Reg20()).id), ToF(Read(ins.Reg39()).id), false, ins.Bit<48>(), ins.Bit<49>(), ins.Bit<50>(), ins.Bit<47>(), ins.U<53, 2>(), ins.U<51, 2>()); break;
    case Op53::FFMA_rc: ExecFfma(ToF(Read(ins.Reg39()).id), ToF(Ubo(ins.CbufBank(), ins.CbufOffset()).id), false, ins.Bit<48>(), ins.Bit<49>(), ins.Bit<50>(), ins.Bit<47>(), ins.U<53, 2>(), ins.U<51, 2>()); break;
    case Op53::FFMA_cr: ExecFfma(ToF(Ubo(ins.CbufBank(), ins.CbufOffset()).id), ToF(Read(ins.Reg39()).id), false, ins.Bit<48>(), ins.Bit<49>(), ins.Bit<50>(), ins.Bit<47>(), ins.U<53, 2>(), ins.U<51, 2>()); break;
    case Op53::FFMA_imm: ExecFfma(Imm20F(), ToF(Read(ins.Reg39()).id), false, ins.Bit<48>(), ins.Bit<49>(), ins.Bit<50>(), ins.Bit<47>(), ins.U<53, 2>(), ins.U<51, 2>()); break;
    case Op53::FFMA32I: ExecFfma(Imm32F(), ToF(Read(ins.D()).id), ins.Bit<56>(), false, ins.Bit<57>(), ins.Bit<55>(), ins.Bit<52>(), ins.U<53, 2>(), 0u); break;

    case Op53::FMNMX_reg: ExecFmnmx(ToF(Read(ins.Reg20()).id)); break;
    case Op53::FMNMX_cbuf: ExecFmnmx(ToF(Ubo(ins.CbufBank(), ins.CbufOffset()).id)); break;
    case Op53::FMNMX_imm: ExecFmnmx(Imm20F()); break;

    case Op53::FSET_reg: ExecFset(ToF(Read(ins.Reg20()).id)); break;
    case Op53::FSET_cbuf: ExecFset(ToF(Ubo(ins.CbufBank(), ins.CbufOffset()).id)); break;
    case Op53::FSET_imm: ExecFset(Imm20F()); break;

    case Op53::FSETP_reg: ExecFsetp(ToF(Read(ins.Reg20()).id)); break;
    case Op53::FSETP_cbuf: ExecFsetp(ToF(Ubo(ins.CbufBank(), ins.CbufOffset()).id)); break;
    case Op53::FSETP_imm: ExecFsetp(Imm20F()); break;

    case Op53::FCMP_reg: ExecFcmp(Read(ins.Reg20()).id, ToF(Read(ins.Reg39()).id)); break;
    case Op53::FCMP_rc: ExecFcmp(Read(ins.Reg39()).id, ToF(Ubo(ins.CbufBank(), ins.CbufOffset()).id)); break;
    case Op53::FCMP_cr: ExecFcmp(Ubo(ins.CbufBank(), ins.CbufOffset()).id, ToF(Read(ins.Reg39()).id)); break;
    case Op53::FCMP_imm: ExecFcmp(ToU(Imm20F()), ToF(Read(ins.Reg39()).id)); break;

    case Op53::MUFU: ExecMufu(); break;
    case Op53::RRO_reg: Dest(ToU(AbsNegF32(ToF(Read(ins.Reg20()).id), ins.Bit<49>(), ins.Bit<45>()))); break;
    case Op53::RRO_cbuf: Dest(ToU(AbsNegF32(ToF(Ubo(ins.CbufBank(), ins.CbufOffset()).id), ins.Bit<49>(), ins.Bit<45>()))); break;
    case Op53::FSWZADD: ExecFswzadd(); break;

    // Half16x2
    case Op53::HADD2_reg: ExecHadd2(ins.U<49, 2>(), ins.Bit<39>(), ins.Bit<32>(), ins.Bit<44>(), ins.Bit<43>(), ins.U<47, 2>(), ins.Bit<30>(), ins.Bit<31>(), ins.U<28, 2>(), Read(ins.Reg20()).id); break;
    case Op53::HADD2_cbuf: ExecHadd2(ins.U<49, 2>(), ins.Bit<39>(), ins.Bit<52>(), ins.Bit<44>(), ins.Bit<43>(), ins.U<47, 2>(), ins.Bit<54>(), ins.Bit<56>(), 1u, Ubo(ins.CbufBank(), ins.CbufOffset()).id); break;
    case Op53::HADD2_imm: ExecHadd2(ins.U<49, 2>(), ins.Bit<39>(), ins.Bit<52>(), ins.Bit<44>(), ins.Bit<43>(), ins.U<47, 2>(), false, false, 0u, K(HalfImm32(ins))); break;
    case Op53::HADD2_32I: ExecHadd2(0u, ins.Bit<55>(), ins.Bit<52>(), false, ins.Bit<56>(), ins.U<53, 2>(), false, false, 0u, Imm32U()); break;

    case Op53::HMUL2_reg: ExecHmul2(ins.U<49, 2>(), ins.Bit<32>(), ins.Bit<44>(), false, ins.U<47, 2>(), ins.Bit<30>(), ins.Bit<31>(), ins.U<28, 2>(), Read(ins.Reg20()).id, ins.U<39, 2>()); break;
    case Op53::HMUL2_cbuf: ExecHmul2(ins.U<49, 2>(), ins.Bit<52>(), ins.Bit<44>(), ins.Bit<43>(), ins.U<47, 2>(), ins.Bit<54>(), false, 1u, Ubo(ins.CbufBank(), ins.CbufOffset()).id, ins.U<39, 2>()); break;
    case Op53::HMUL2_imm: ExecHmul2(ins.U<49, 2>(), ins.Bit<52>(), ins.Bit<44>(), ins.Bit<43>(), ins.U<47, 2>(), false, false, 0u, K(HalfImm32(ins)), ins.U<39, 2>()); break;
    case Op53::HMUL2_32I: ExecHmul2(0u, ins.Bit<52>(), false, false, ins.U<53, 2>(), false, false, 0u, Imm32U(), ins.U<55, 2>()); break;

    case Op53::HFMA2_reg: ExecHfma2(ins.U<49, 2>(), ins.U<47, 2>(), ins.Bit<31>(), ins.Bit<30>(), ins.U<28, 2>(), ins.U<35, 2>(), Read(ins.Reg20()).id, Read(ins.Reg39()).id, ins.Bit<32>(), ins.U<37, 2>()); break;
    case Op53::HFMA2_rc: ExecHfma2(ins.U<49, 2>(), ins.U<47, 2>(), ins.Bit<56>(), ins.Bit<51>(), ins.U<53, 2>(), 1u, Read(ins.Reg39()).id, Ubo(ins.CbufBank(), ins.CbufOffset()).id, ins.Bit<52>(), ins.U<57, 2>()); break;
    case Op53::HFMA2_cr: ExecHfma2(ins.U<49, 2>(), ins.U<47, 2>(), ins.Bit<56>(), ins.Bit<51>(), 1u, ins.U<53, 2>(), Ubo(ins.CbufBank(), ins.CbufOffset()).id, Read(ins.Reg39()).id, ins.Bit<52>(), ins.U<57, 2>()); break;
    case Op53::HFMA2_imm: ExecHfma2(ins.U<49, 2>(), ins.U<47, 2>(), false, ins.Bit<51>(), 0u, ins.U<53, 2>(), K(HalfImm32(ins)), Read(ins.Reg39()).id, ins.Bit<52>(), ins.U<57, 2>()); break;
    case Op53::HFMA2_32I: ExecHfma2(0u, ins.U<53, 2>(), false, ins.Bit<52>(), 0u, 0u, Imm32U(), Read(ins.D()).id, false, ins.U<55, 2>()); break;

    case Op53::HSET2_reg: ExecHset2(Read(ins.Reg20()).id, ins.Bit<49>(), ins.Bit<50>(), ins.Bit<31>(), ins.Bit<30>(), ins.U<35, 4>(), ins.U<28, 2>()); break;
    case Op53::HSET2_cbuf: ExecHset2(Ubo(ins.CbufBank(), ins.CbufOffset()).id, ins.Bit<53>(), ins.Bit<54>(), ins.Bit<56>(), false, ins.U<49, 4>(), 1u); break;
    case Op53::HSET2_imm: ExecHset2(K(HalfImm32(ins)), ins.Bit<53>(), ins.Bit<54>(), false, false, ins.U<49, 4>(), 0u); break;

    case Op53::HSETP2_reg: ExecHsetp2(Read(ins.Reg20()).id, ins.Bit<31>(), ins.Bit<30>(), ins.U<28, 2>(), ins.U<35, 4>(), ins.Bit<49>()); break;
    case Op53::HSETP2_cbuf: ExecHsetp2(Ubo(ins.CbufBank(), ins.CbufOffset()).id, ins.Bit<56>(), ins.Bit<54>(), 1u, ins.U<49, 4>(), ins.Bit<53>()); break;
    case Op53::HSETP2_imm: ExecHsetp2(K(HalfImm32(ins)), false, false, 0u, ins.U<49, 4>(), ins.Bit<53>()); break;

    // Double
    case Op53::DADD_reg: ExecDadd(m.Cast(m.F64(), Pair(Read(ins.Reg20()).id, Read(ins.Reg20() + 1u).id))); break;
    case Op53::DADD_cbuf: ExecDadd(m.Cast(m.F64(), PackedCbuf().id)); break;
    case Op53::DADD_imm: ExecDadd(Imm20D()); break;
    case Op53::DMUL_reg: ExecDmul(m.Cast(m.F64(), Pair(Read(ins.Reg20()).id, Read(ins.Reg20() + 1u).id))); break;
    case Op53::DMUL_cbuf: ExecDmul(m.Cast(m.F64(), PackedCbuf().id)); break;
    case Op53::DMUL_imm: ExecDmul(Imm20D()); break;
    case Op53::DFMA_reg: ExecDfma(m.Cast(m.F64(), Pair(Read(ins.Reg20()).id, Read(ins.Reg20() + 1u).id)), m.Cast(m.F64(), Pair(Read(ins.Reg39()).id, Read(ins.Reg39() + 1u).id))); break;
    case Op53::DFMA_rc: ExecDfma(m.Cast(m.F64(), Pair(Read(ins.Reg39()).id, Read(ins.Reg39() + 1u).id)), m.Cast(m.F64(), PackedCbuf().id)); break;
    case Op53::DFMA_cr: ExecDfma(m.Cast(m.F64(), PackedCbuf().id), m.Cast(m.F64(), Pair(Read(ins.Reg39()).id, Read(ins.Reg39() + 1u).id))); break;
    case Op53::DFMA_imm: ExecDfma(Imm20D(), m.Cast(m.F64(), Pair(Read(ins.Reg39()).id, Read(ins.Reg39() + 1u).id))); break;
    case Op53::DMNMX_reg: ExecDmnmx(m.Cast(m.F64(), Pair(Read(ins.Reg20()).id, Read(ins.Reg20() + 1u).id))); break;
    case Op53::DMNMX_cbuf: ExecDmnmx(m.Cast(m.F64(), PackedCbuf().id)); break;
    case Op53::DMNMX_imm: ExecDmnmx(Imm20D()); break;
    case Op53::DSET_reg: ExecDset(m.Cast(m.F64(), Pair(Read(ins.Reg20()).id, Read(ins.Reg20() + 1u).id))); break;
    case Op53::DSET_cbuf: ExecDset(m.Cast(m.F64(), PackedCbuf().id)); break;
    case Op53::DSET_imm: ExecDset(Imm20D()); break;
    case Op53::DSETP_reg: ExecDsetp(m.Cast(m.F64(), Pair(Read(ins.Reg20()).id, Read(ins.Reg20() + 1u).id))); break;
    case Op53::DSETP_cbuf: ExecDsetp(m.Cast(m.F64(), PackedCbuf().id)); break;
    case Op53::DSETP_imm: ExecDsetp(Imm20D()); break;

    // Conversions
    case Op53::F2F_reg:
    case Op53::F2F_cbuf:
    case Op53::F2F_imm: {
        const unsigned sf = ins.U<10, 2>(), df = ins.U<8, 2>();
        Id sa = 0;
        if (op_ == Op53::F2F_reg) {
            sa = sf == 1u ? HalfWord(Read(ins.Reg20()).id, ins.Bit<41>()) :
                 sf == 3u ? m.Cast(m.F64(), Pair(Read(ins.Reg20()).id, Read(ins.Reg20() + 1u).id)) :
                            ToF(Read(ins.Reg20()).id);
        } else if (op_ == Op53::F2F_cbuf) {
            sa = sf == 1u ? HalfWord(Ubo(ins.CbufBank(), ins.CbufOffset()).id, ins.Bit<41>()) :
                 sf == 3u ? m.Cast(m.F64(), PackedCbuf().id) :
                            ToF(Ubo(ins.CbufBank(), ins.CbufOffset()).id);
        } else {
            sa = sf == 1u ? HalfWord(K((ins.U<20, 16>() << 16) | ins.U<20, 16>()), !ins.Bit<41>()) :
                 sf == 3u ? Imm20D() : Imm20F();
        }
        ExecF2f(sa, sf, df, ins.Bit<49>(), ins.Bit<45>(), ins.Bit<44>(), ins.Bit<50>(), ins.U<39, 4>());
        break;
    }
    case Op53::F2I_reg: {
        const unsigned sf = ins.U<10, 2>();
        const Id sa = sf == 1u ? HalfWord(Read(ins.Reg20()).id, ins.Bit<41>()) :
                      sf == 3u ? m.Cast(m.F64(), Pair(Read(ins.Reg20()).id, Read(ins.Reg20() + 1u).id)) :
                                 ToF(Read(ins.Reg20()).id);
        ExecF2i(sa, sf);
        break;
    }
    case Op53::F2I_cbuf: {
        const unsigned sf = ins.U<10, 2>();
        const Id sa = sf == 1u ? HalfWord(Ubo(ins.CbufBank(), ins.CbufOffset()).id, ins.Bit<41>()) :
                      sf == 3u ? m.Cast(m.F64(), PackedCbuf().id) :
                                 ToF(Ubo(ins.CbufBank(), ins.CbufOffset()).id);
        ExecF2i(sa, sf);
        break;
    }
    case Op53::I2F_reg: {
        const bool is64 = ins.U<10, 2>() == 3u;
        ExecI2f(is64 ? Pair(Read(ins.Reg20()).id, Read(ins.Reg20() + 1u).id) : Read(ins.Reg20()).id, is64);
        break;
    }
    case Op53::I2F_cbuf: {
        const bool is64 = ins.U<10, 2>() == 3u;
        ExecI2f(is64 ? PackedCbuf().id : Ubo(ins.CbufBank(), ins.CbufOffset()).id, is64);
        break;
    }
    case Op53::I2F_imm: {
        const bool is64 = ins.U<10, 2>() == 3u;
        ExecI2f(is64 ? Pair(zero, Imm20U()) : Imm20U(), is64);
        break;
    }
    case Op53::I2I_reg: ExecI2i(Read(ins.Reg20()).id); break;
    case Op53::I2I_cbuf: ExecI2i(Ubo(ins.CbufBank(), ins.CbufOffset()).id); break;
    case Op53::I2I_imm: ExecI2i(Imm20U()); break;

    // Integer / Logic / Shift / Bitfield / Video
    case Op53::IADD_reg: { const bool po = ins.U<48, 2>() == 3u; Value b = Read(ins.Reg20()); if (!po && ins.Bit<48>()) b = {Neg(b.id)}; ExecIadd(b, ins.Bit<49>(), po, ins.Bit<50>(), ins.Bit<43>(), ins.Bit<47>()); break; }
    case Op53::IADD_cbuf: { const bool po = ins.U<48, 2>() == 3u; Value b = Ubo(ins.CbufBank(), ins.CbufOffset()); if (!po && ins.Bit<48>()) b = {Neg(b.id)}; ExecIadd(b, ins.Bit<49>(), po, ins.Bit<50>(), ins.Bit<43>(), ins.Bit<47>()); break; }
    case Op53::IADD_imm: { const bool po = ins.U<48, 2>() == 3u; Value b{Imm20U()}; if (!po && ins.Bit<48>()) b = {Neg(b.id)}; ExecIadd(b, ins.Bit<49>(), po, ins.Bit<50>(), ins.Bit<43>(), ins.Bit<47>()); break; }
    case Op53::IADD32I: { const bool po = ins.U<55, 2>() == 3u; ExecIadd({Imm32U()}, !po && ins.Bit<56>(), po, ins.Bit<54>(), ins.Bit<53>(), ins.Bit<52>()); break; }

    case Op53::IADD3_reg: {
        auto half = [&](Id v, unsigned h) -> Id {
            if (h == 1u) return m.Expr(m.U32, Op::OpBitFieldUExtract, v, zero, K(16));
            if (h == 2u) return m.Expr(m.U32, Op::OpBitFieldUExtract, v, K(16), K(16));
            return v;
        };
        const unsigned ha = ins.U<35, 2>(), hb = ins.U<33, 2>(), hc = ins.U<31, 2>();
        const Value b = Read(ins.Reg20()), c = Read(ins.Reg39());
        ExecIadd3(half(Read(ins.A()).id, ha), {half(b.id, hb), hb ? Value::None : b.source},
                  {half(c.id, hc), hc ? Value::None : c.source}, ins.U<37, 2>());
        break;
    }
    case Op53::IADD3_cbuf: ExecIadd3(Read(ins.A()).id, Ubo(ins.CbufBank(), ins.CbufOffset()), Read(ins.Reg39()), 0u); break;
    case Op53::IADD3_imm: ExecIadd3(Read(ins.A()).id, {Imm20U()}, Read(ins.Reg39()), 0u); break;

    case Op53::ISCADD_reg: ExecIscadd(Read(ins.Reg20()), ins.Bit<47>(), ins.Bit<49>(), ins.Bit<48>(), ins.U<39, 5>()); break;
    case Op53::ISCADD_cbuf: ExecIscadd(Ubo(ins.CbufBank(), ins.CbufOffset()), ins.Bit<47>(), ins.Bit<49>(), ins.Bit<48>(), ins.U<39, 5>()); break;
    case Op53::ISCADD_imm: ExecIscadd({Imm20U()}, ins.Bit<47>(), ins.Bit<49>(), ins.Bit<48>(), ins.U<39, 5>()); break;
    case Op53::ISCADD32I: ExecIscadd({Imm32U()}, ins.Bit<52>(), false, false, ins.U<53, 5>()); break;

    case Op53::XMAD_reg: ExecXmad(Read(ins.Reg20()), Read(ins.Reg39()), ins.U<50, 3>(), ins.Bit<35>(), ins.Bit<36>(), ins.Bit<37>(), ins.Bit<38>()); break;
    case Op53::XMAD_rc: ExecXmad(Read(ins.Reg39()), Ubo(ins.CbufBank(), ins.CbufOffset()), ins.U<50, 2>(), ins.Bit<52>(), false, false, ins.Bit<54>()); break;
    case Op53::XMAD_cr: ExecXmad(Ubo(ins.CbufBank(), ins.CbufOffset()), Read(ins.Reg39()), ins.U<50, 2>(), ins.Bit<52>(), ins.Bit<55>(), ins.Bit<56>(), ins.Bit<54>()); break;
    case Op53::XMAD_imm: ExecXmad({K(ins.U<20, 16>())}, Read(ins.Reg39()), ins.U<50, 3>(), false, ins.Bit<36>(), ins.Bit<37>(), ins.Bit<38>()); break;

    case Op53::IMNMX_reg: ExecImnmx(Read(ins.Reg20()).id); break;
    case Op53::IMNMX_cbuf: ExecImnmx(Ubo(ins.CbufBank(), ins.CbufOffset()).id); break;
    case Op53::IMNMX_imm: ExecImnmx(Imm20U()); break;

    case Op53::ISET_reg: ExecIset(Read(ins.Reg20()).id); break;
    case Op53::ISET_cbuf: ExecIset(Ubo(ins.CbufBank(), ins.CbufOffset()).id); break;
    case Op53::ISET_imm: ExecIset(Imm20U()); break;

    case Op53::ISETP_reg: ExecIsetp(Read(ins.Reg20()).id); break;
    case Op53::ISETP_cbuf: ExecIsetp(Ubo(ins.CbufBank(), ins.CbufOffset()).id); break;
    case Op53::ISETP_imm: ExecIsetp(Imm20U()); break;

    case Op53::ICMP_reg: ExecIcmp(Read(ins.Reg20()).id, Read(ins.Reg39()).id); break;
    case Op53::ICMP_rc: ExecIcmp(Read(ins.Reg39()).id, Ubo(ins.CbufBank(), ins.CbufOffset()).id); break;
    case Op53::ICMP_cr: ExecIcmp(Ubo(ins.CbufBank(), ins.CbufOffset()).id, Read(ins.Reg39()).id); break;
    case Op53::ICMP_imm: ExecIcmp(Imm20U(), Read(ins.Reg39()).id); break;

    case Op53::LEA_lo_reg: ExecLeaLo(Read(ins.Reg20())); break;
    case Op53::LEA_lo_cbuf: ExecLeaLo(Ubo(ins.CbufBank(), ins.CbufOffset())); break;
    case Op53::LEA_lo_imm: ExecLeaLo({Imm20U()}); break;
    case Op53::LEA_hi_reg: ExecLeaHi(Read(ins.Reg20()), Read(ins.Reg39()).id, ins.U<28, 5>(), ins.Bit<37>(), ins.Bit<38>()); break;
    case Op53::LEA_hi_cbuf: ExecLeaHi(Ubo(ins.CbufBank(), ins.CbufOffset()), Read(ins.Reg39()).id, ins.U<51, 5>(), ins.Bit<56>(), ins.Bit<57>()); break;

    case Op53::LOP_reg: ExecLop(Read(ins.Reg20()).id, ins.Bit<43>(), ins.Bit<47>(), ins.Bit<39>(), ins.Bit<40>(), ins.U<41, 2>(), int(ins.U<44, 2>()), ins.U<48, 3>()); break;
    case Op53::LOP_cbuf: ExecLop(Ubo(ins.CbufBank(), ins.CbufOffset()).id, ins.Bit<43>(), ins.Bit<47>(), ins.Bit<39>(), ins.Bit<40>(), ins.U<41, 2>(), int(ins.U<44, 2>()), ins.U<48, 3>()); break;
    case Op53::LOP_imm: ExecLop(Imm20U(), ins.Bit<43>(), ins.Bit<47>(), ins.Bit<39>(), ins.Bit<40>(), ins.U<41, 2>(), int(ins.U<44, 2>()), ins.U<48, 3>()); break;
    case Op53::LOP32I: ExecLop(Imm32U(), ins.Bit<57>(), ins.Bit<52>(), ins.Bit<55>(), ins.Bit<56>(), ins.U<53, 2>(), -1, 7u); break;

    case Op53::LOP3_reg: ExecLop3(Read(ins.Reg20()).id, Read(ins.Reg39()).id, ins.U<28, 8>(), int(ins.U<36, 2>()), ins.U<48, 3>()); break;
    case Op53::LOP3_cbuf: ExecLop3(Ubo(ins.CbufBank(), ins.CbufOffset()).id, Read(ins.Reg39()).id, ins.U<48, 8>(), -1, 7u); break;
    case Op53::LOP3_imm: ExecLop3(Imm20U(), Read(ins.Reg39()).id, ins.U<48, 8>(), -1, 7u); break;

    case Op53::SHL_reg: ExecShl(Read(ins.Reg20()).id); break;
    case Op53::SHL_cbuf: ExecShl(Ubo(ins.CbufBank(), ins.CbufOffset()).id); break;
    case Op53::SHL_imm: ExecShl(Imm20U()); break;

    case Op53::SHR_reg: ExecShr(Read(ins.Reg20()).id); break;
    case Op53::SHR_cbuf: ExecShr(Ubo(ins.CbufBank(), ins.CbufOffset()).id); break;
    case Op53::SHR_imm: ExecShr(Imm20U()); break;

    case Op53::SHF_l_reg: ExecShf(Read(ins.Reg20()).id, Read(ins.Reg39()).id, false); break;
    case Op53::SHF_l_imm: ExecShf(Imm20U(), Read(ins.Reg39()).id, false); break;
    case Op53::SHF_r_reg: ExecShf(Read(ins.Reg20()).id, Read(ins.Reg39()).id, true); break;
    case Op53::SHF_r_imm: ExecShf(Imm20U(), Read(ins.Reg39()).id, true); break;

    case Op53::BFE_reg: ExecBfe(Read(ins.Reg20()).id); break;
    case Op53::BFE_cbuf: ExecBfe(Ubo(ins.CbufBank(), ins.CbufOffset()).id); break;
    case Op53::BFE_imm: ExecBfe(Imm20U()); break;

    case Op53::BFI_reg: ExecBfi(Read(ins.Reg20()).id, Read(ins.Reg39()).id); break;
    case Op53::BFI_rc: ExecBfi(Read(ins.Reg39()).id, Ubo(ins.CbufBank(), ins.CbufOffset()).id); break;
    case Op53::BFI_cr: ExecBfi(Ubo(ins.CbufBank(), ins.CbufOffset()).id, Read(ins.Reg39()).id); break;
    case Op53::BFI_imm: ExecBfi(Imm20U(), Read(ins.Reg39()).id); break;

    case Op53::FLO_reg: ExecFlo(Read(ins.Reg20()).id); break;
    case Op53::FLO_cbuf: ExecFlo(Ubo(ins.CbufBank(), ins.CbufOffset()).id); break;
    case Op53::FLO_imm: ExecFlo(Imm20U()); break;

    case Op53::POPC_reg: { const Id s = Read(ins.Reg20()).id; Dest(m.Unary(Op::OpBitCount, ins.Bit<40>() ? Not(s) : s)); break; }
    case Op53::POPC_cbuf: { const Id s = Ubo(ins.CbufBank(), ins.CbufOffset()).id; Dest(m.Unary(Op::OpBitCount, ins.Bit<40>() ? Not(s) : s)); break; }
    case Op53::POPC_imm: { const Id s = Imm20U(); Dest(m.Unary(Op::OpBitCount, ins.Bit<40>() ? Not(s) : s)); break; }

    case Op53::PRMT_reg: ExecPrmt(Read(ins.Reg20()).id, Read(ins.Reg39()).id); break;
    case Op53::PRMT_rc: ExecPrmt(Read(ins.Reg39()).id, Ubo(ins.CbufBank(), ins.CbufOffset()).id); break;
    case Op53::PRMT_cr: ExecPrmt(Ubo(ins.CbufBank(), ins.CbufOffset()).id, Read(ins.Reg39()).id); break;
    case Op53::PRMT_imm: ExecPrmt(Imm20U(), Read(ins.Reg39()).id); break;

    case Op53::VMAD: ExecVmad(); break;
    case Op53::VMNMX: ExecVmnmx(); break;
    case Op53::VSETP: ExecVsetp(); break;

    // Attributes / GS / Fragment
    case Op53::AL2P:
        if (ins.U<47, 2>() != 0u) Reject("AL2P size");
        else Dest(Plus(Read(ins.A()).id, K(uint32_t(ins.I<20, 11>()))));
        break;
    case Op53::ALD: ExecAldAst(false); break;
    case Op53::AST: ExecAldAst(true); break;
    case Op53::IPA: ExecIpa(); break;
    case Op53::ISBERD: ExecIsberd(); break;
    case Op53::OUT_reg: ExecOut(Read(ins.Reg20()).id); break;
    case Op53::OUT_cbuf: ExecOut(Ubo(ins.CbufBank(), ins.CbufOffset()).id); break;
    case Op53::OUT_imm: ExecOut(Imm20U()); break;
    case Op53::PIXLD: ExecPixld(); break;

    // Memory / Atomics
    case Op53::LDC: ExecLdc(); break;
    case Op53::LDG: ExecMemory(false, Storage::StorageBuffer); break;
    case Op53::STG: ExecMemory(true, Storage::StorageBuffer); break;
    case Op53::LDL: ExecMemory(false, Storage::Function); break;
    case Op53::STL: ExecMemory(true, Storage::Function); break;
    case Op53::LDS: ExecMemory(false, Storage::Workgroup); break;
    case Op53::STS: ExecMemory(true, Storage::Workgroup); break;
    case Op53::ATOM: ExecAtom(false, false, false); break;
    case Op53::ATOM_cas: ExecAtom(false, true, false); break;
    case Op53::ATOMS: ExecAtom(true, false, false); break;
    case Op53::ATOMS_cas: ExecAtom(true, true, false); break;
    case Op53::RED: ExecAtom(false, false, true); break;

    // Texture / Surface
    case Op53::TEXS: ExecTexs(); break;
    case Op53::TLDS: ExecTlds(); break;
    case Op53::TLD4S: ExecTld4s(); break;
    case Op53::TEX: ExecTex(false); break;
    case Op53::TEX_b: ExecTex(true); break;
    case Op53::TLD: ExecTld(false); break;
    case Op53::TLD_b: ExecTld(true); break;
    case Op53::TLD4: ExecTld4(false); break;
    case Op53::TLD4_b: ExecTld4(true); break;
    case Op53::TXD: ExecTxd(false); break;
    case Op53::TXD_b: ExecTxd(true); break;
    case Op53::TXQ: ExecTxq(false); break;
    case Op53::TXQ_b: ExecTxq(true); break;
    case Op53::TMML: ExecTmml(false); break;
    case Op53::TMML_b: ExecTmml(true); break;
    case Op53::SULD: ExecSurface(false); break;
    case Op53::SUST: ExecSurface(true); break;
    case Op53::SUATOM: ExecSurfaceAtomic(false); break;
    case Op53::SURED: ExecSurfaceAtomic(true); break;

    // Warp / Barriers
    case Op53::SHFL: ExecShfl(); break;
    case Op53::VOTE: ExecVote(); break;
    case Op53::VOTE_vtg: break;
    case Op53::BAR: ExecBar(); break;
    case Op53::MEMBAR: ExecMembar(); break;

    default:
        Reject("unimplemented SM53 instruction");
        break;
    }
}

Switch2SpirvOutput MaxwellTranslator::RunGraphics() {
    auto view = input_.program;
    if (!view.Valid() || view.isa != ProgramIsa::Maxwell || !input_.abi.Compatible()) {
        Reject("graphics source or layout");
        return std::move(out);
    }
    std::memcpy(io.header.data(), view.bytes, 80);
    code_ = view.bytes + 80;
    code_size_ = Word(std::min<size_t>(view.size - 80u, 1u << 20));

    Model model;
    switch (Stage()) {
    case ProgramStage::Fragment:
        model = Model::Fragment;
        m.Execution(Mode::OriginUpperLeft);
        std::copy_n(io.header.begin() + 6, 8, link_.interpolation.begin());
        break;
    case ProgramStage::Vertex:
    case ProgramStage::VertexA:
        model = Model::Vertex;
        break;
    case ProgramStage::Geometry:
        model = Model::Geometry;
        GeometryModes();
        break;
    case ProgramStage::TessControl:
        model = Model::TessellationControl;
        TessModes();
        break;
    case ProgramStage::TessEvaluation:
        model = Model::TessellationEvaluation;
        TessModes();
        break;
    default:
        Reject("graphics stage");
        return std::move(out);
    }
    if (model == Model::Vertex && link_.raster_source && input_.env && !input_.env->topology) {
        const float size = input_.env->point_size;
        io.point = m.Builtin(Builtin::PointSize, m.F32, Storage::Output);
        m.InitialStore(io.point, m.Real(size > 0.0f ? size : 1.0f));
    }

    if (!Failed() && BuildCfg()) {
        Plan();
        if (!Failed()) Region(0, Word(nodes_.size()), 0);
        if (!Failed() && !terminated) Reject("incomplete graphics control flow");
    }
    if (!Failed() && link_.raster_source && Stage() != ProgramStage::Fragment &&
        input_.env && input_.env->has_xfb) {
        Feedback();
    }
    if (model == Model::Fragment) {
        for (unsigned i = 0; i < io.centroid.size(); ++i) {
            if (io.centroid[i]) {
                m.Decorate(io.interpolants[i], io.sample_id ? Decoration::Sample : Decoration::Centroid);
            }
        }
    }
    if (!Failed()) FinishResources();
    if (!Failed()) {
        if (link_.producer && link_.raster_source && Stage() != ProgramStage::Fragment) {
            link_.producer->fill(0);
            for (unsigned i = 0; i < io.varying_out.size(); ++i)
                if (io.varying_out[i]) (*link_.producer)[i / 32u] |= 1u << (i % 32u);
        }
        out.spirv = m.Assemble(model);
        out.ok = true;
    }
    return std::move(out);
}

Switch2SpirvOutput MaxwellTranslator::RunCompute() {
    const auto& view = input_.program;
    if (!view.Valid() || view.isa != ProgramIsa::Maxwell ||
        view.stage != ProgramStage::Compute || !input_.abi.Compatible()) {
        Reject("compute source or layout");
        return std::move(out);
    }
    constexpr uint32_t fallback[]{64u, 1u, 1u};
    const auto* wg = input_.env ? input_.env->workgroup_size : fallback;
    uint32_t lanes = 1u;
    for (unsigned i = 0; i < 3u; ++i) {
        if (!wg[i] || wg[i] > 1024u / lanes) {
            Reject("invalid local size");
            return std::move(out);
        }
        lanes *= wg[i];
    }
    m.Execution(Mode::LocalSize, wg[0], wg[1], wg[2]);
    code_ = view.bytes;
    code_size_ = Word(std::min<size_t>(view.size, 1u << 20));

    if (BuildCfg()) {
        Plan();
        if (!Failed()) Region(0, Word(nodes_.size()), 0);
        if (!Failed() && !terminated) Reject("incomplete compute control flow");
    }
    if (!Failed()) FinishResources();
    if (!Failed()) {
        out.spirv = m.Assemble(Model::GLCompute);
        out.ok = true;
    }
    return std::move(out);
}

} // namespace

Switch2SpirvOutput CompileMaxwellStage(const CompileInput& source, const StageLink& link) {
    return MaxwellTranslator(source, link).RunGraphics();
}

Switch2SpirvOutput CompileMaxwellCompute(const CompileInput& source) {
    return MaxwellTranslator(source, {}).RunCompute();
}

} // namespace mariachii::shader::native
