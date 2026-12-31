// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only


#pragma once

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

namespace mariachii::shader::native::maxwell_detail {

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

struct SpillTag {
    uint8_t space = 0; // 1 = Storage::Function (STL/LDL), 2 = Storage::Workgroup (STS/LDS)
    Id base = 0;
    int32_t offset = 0;
    uint32_t source = Value::None;
};

struct RegState {
    static constexpr size_t kMaxSpillTags = 32;
    std::array<Value, 256> r{};
    std::array<Id, 8> p{};
    Id z = 0, s = 0, c = 0, o = 0;
    std::array<SpillTag, kMaxSpillTags> spills{};
    uint8_t spill_count = 0;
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

    static uint8_t SpillSpaceId(Storage space) {
        if (space == Storage::Function) return 1u;
        if (space == Storage::Workgroup) return 2u;
        return 0u;
    }

    void ClearSpillSpace(uint8_t sp) {
        uint8_t out_n = 0;
        for (uint8_t i = 0; i < regs.spill_count; ++i) {
            if (regs.spills[i].space != sp) regs.spills[out_n++] = regs.spills[i];
        }
        regs.spill_count = out_n;
    }

    void RecordSpillTag(uint8_t sp, Id base, int32_t offset, const Value& val, Id active_guard, bool narrow) {
        if (!sp || active_guard == m.False) return;
        const int32_t slot_off = narrow ? (offset & ~3) : offset;
        // Any write via a different base SSA value may alias existing slots in the same space.
        uint8_t out_n = 0;
        int match = -1;
        for (uint8_t i = 0; i < regs.spill_count; ++i) {
            const auto& e = regs.spills[i];
            if (e.space == sp && e.base != base) continue;
            if (e.space == sp && e.base == base && e.offset == slot_off) {
                match = static_cast<int>(out_n);
            }
            regs.spills[out_n++] = e;
        }
        regs.spill_count = out_n;
        const bool can_tag = !narrow && val.Tagged() && val.secondary == Value::None && !val.condition;
        uint32_t next_src = Value::None;
        if (active_guard == m.True) {
            next_src = can_tag ? val.source : Value::None;
        } else if (match >= 0 && can_tag) {
            next_src = SelectBase(active_guard, val, {one, regs.spills[match].source});
        }
        if (next_src != Value::None) {
            if (match >= 0) {
                regs.spills[match].source = next_src;
            } else {
                if (regs.spill_count == RegState::kMaxSpillTags) {
                    for (uint8_t i = 1; i < RegState::kMaxSpillTags; ++i) regs.spills[i - 1] = regs.spills[i];
                    --regs.spill_count;
                }
                regs.spills[regs.spill_count++] = {sp, base, slot_off, next_src};
            }
        } else if (match >= 0) {
            regs.spills[match] = regs.spills[--regs.spill_count];
        }
    }

    uint32_t LookupSpillTag(uint8_t sp, Id base, int32_t offset) const {
        if (!sp) return Value::None;
        for (uint8_t i = 0; i < regs.spill_count; ++i) {
            const auto& e = regs.spills[i];
            if (e.space == sp && e.base == base && e.offset == offset) return e.source;
        }
        return Value::None;
    }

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


} // namespace mariachii::shader::native::maxwell_detail
