// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "shader/native/program.h"
#include "shader/native/maxwell.h"
#include "shader/native/translate.h"

#include <algorithm>
#include <cstdio>

namespace mariachii::shader::native {

Translation::Translation(const CompileInput& source)
    : input_(source), m(source.program.size/16) {
    bindings.reserve(16);
    guard = m.True;
    zero = K(0);
    one = K(1);
}

void Translation::Reject(const char* why) {
    if (!Failed()) {
#ifndef MARIACHII_PUBLIC_BUILD
        std::snprintf(out.error, sizeof(out.error), "native: %s [%03x @ +%x w=%08x:%08x:%08x:%08x]",
                      why, ins.Opcode(), pc, ins.words[0], ins.words[1], ins.words[2], ins.words[3]);
#else
        std::snprintf(out.error,sizeof(out.error),"native: %s [%03x @ +%x]",why,ins.Opcode(),pc);
#endif
    }
}

Value Translation::Read(unsigned reg, bool u) {
    if (reg >= (u ? 63u : 255u)) return {zero};
    auto v = regs.r[(u ? 256 : 0)+reg];
    bool guard_implied_cond = false;
    if (v.condition && v.condition != guard_key) {
        if (v.condition == (guard_key ^ 0x80000000u)) return {v.id};
        const bool cond_neg = (v.condition & 0x80000000u) != 0u;
        const Id cond_id = v.condition & 0x7fffffffu;
        if (guard != m.True && cond_id != 0u &&
            GuardContradicts(m, guard, cond_id, !cond_neg)) {
            v.condition = 0;
            guard_implied_cond = true;
        } else if (v.Tagged() && v.secondary == Value::None) {
            // Preserve a unique base across predicate phis. The selected SSA
            // value still carries the exact inactive-lane bits.
            v.condition = 0;
        } else {
            return {v.id};
        }
    }
    if (guard != m.True && v.Tagged() && (v.source & Choice) != 0u) {
        for (int step = 0; step < 8 && (v.source & Choice) != 0u; ++step) {
            const uint32_t ci = v.source & ~Choice;
            if (ci >= base_choices.size()) break;
            const auto& ch = base_choices[ci];
            if (GuardContradicts(m, guard, ch.condition, true)) {
                v.source = ch.yes;
                guard_implied_cond = true;
            } else if (GuardContradicts(m, guard, ch.condition, false)) {
                v.source = ch.no;
                guard_implied_cond = true;
            } else {
                break;
            }
        }
    }
    if (guard_implied_cond && guard != m.True && v.id != 0u) {
        for (int step = 0; step < 8 && m.Operation(v.id) == Op::OpSelect; ++step) {
            const auto in = m.Inputs(v.id);
            if (in.size() != 3) break;
            if (GuardContradicts(m, guard, in[0], true)) v.id = in[1];
            else if (GuardContradicts(m, guard, in[0], false)) v.id = in[2];
            else break;
        }
    }
    return v.id ? v : Value{zero};
}

uint32_t Translation::SelectBase(Id pred, Value a, Value b) {
    if (pred == m.True || a.source == b.source || b.id == zero || !b.id) return a.source;
    if (pred == m.False || a.id == zero || !a.id) return b.source;
    if (!a.Tagged() || !b.Tagged()) return Value::None;
    // A selectable address may be an operand to several subsequent adds.
    // Keep the decision attached to the base, independent of the byte index.
    if ((a.source & Choice) && base_choices[a.source&~Choice].condition == pred)
        a.source = base_choices[a.source&~Choice].yes;
    if ((b.source & Choice) && base_choices[b.source&~Choice].condition == pred)
        b.source = base_choices[b.source&~Choice].no;
    if (a.source == b.source) return a.source;
    const uint32_t id = Choice | Word(base_choices.size());
    base_choices.push_back({pred,a.source,b.source});
    return id;
}

void Translation::Write(unsigned reg, Value v, bool u) {
    if (reg >= (u ? 63u : 255u) || guard == m.False) return;
    auto& slot = regs.r[(u ? 256 : 0)+reg];
    if (guard != m.True) {
        const bool exact_pair = (!slot.condition || slot.condition == (guard_key ^ 0x80000000u));
        auto is_leaf_ptr = [&](uint32_t src) {
            return src != Value::None && !(src & (Choice | CbufTablePtr)) &&
                   ((src & Indirect) != 0u || PointerRank(src) >= 5u);
        };
        auto same_table_pair = [&](uint32_t a, uint32_t b) {
            auto chk = [&](uint32_t tbl, uint32_t ind) {
                return (tbl & CbufTablePtr) != 0u && !(tbl & (Choice | Indirect | Table | Packed | FixedVa)) &&
                       (ind & Indirect) != 0u &&
                       (ind & ~Indirect) < indirect.size() &&
                       indirect[ind & ~Indirect].parent == (tbl & ~CbufTablePtr);
            };
            return chk(a, b) || chk(b, a);
        };
        const bool uniform_cross = u && slot.condition != guard_key;
        if (slot.Tagged() && v.Tagged() && slot.secondary == v.secondary &&
            (exact_pair || (uniform_cross && ((is_leaf_ptr(slot.source) && is_leaf_ptr(v.source)) ||
                                              same_table_pair(slot.source, v.source))))) {
            v.source = SelectBase(guard,v,slot);
            v.condition = 0;
        } else if (!v.Tagged() && v.id == zero && slot.Tagged() && slot.secondary == Value::None &&
                   (exact_pair || (uniform_cross && is_leaf_ptr(slot.source)))) {
            v.source = slot.source;
            v.condition = guard_key ^ 0x80000000u;
        } else if (!slot.id || slot.source != v.source || slot.secondary != v.secondary || slot.condition)
            v.condition = guard_key;
        v.id = m.Select(guard,v.id,slot.id ? slot.id : zero);
    }
    slot = v;
}

Id Translation::Predicate(unsigned field, bool u) {
    const unsigned reg = field & 7;
    Id value = reg == 7 ? m.True : regs.p[(u ? 8 : 0)+reg];
    if (!value) value = m.False;
    if (!(field & 8)) return value;
    auto& entry = complements[(u ? 8 : 0)+reg];
    if (entry.source != value || entry.label != m.current) entry = {value,Inv(value),m.current};
    return entry.result;
}

void Translation::SetPredicate(unsigned reg, Id value) {
    if (reg >= 7) return;
    auto& slot = regs.p[(uniform ? 8 : 0)+reg];
    slot = m.Select(guard,value,slot ? slot : m.False);
}

Id Translation::Combine(Id result, unsigned fn, Id rhs) {
    switch (fn) {
    case 0: return m.Binary(Op::OpLogicalAnd,result,rhs);
    case 1: return m.Binary(Op::OpLogicalOr,result,rhs);
    case 2: return m.Compare(Op::OpLogicalNotEqual,result,rhs);
    default: Reject("predicate combine"); return m.False;
    }
}

Id Translation::Pair(Id lo, Id hi) {
    return m.Cast(m.U64(),m.Expr(m.Vector(m.U32,2),Op::OpCompositeConstruct,lo,hi));
}

Id Translation::Half(Id pair, uint32_t side) {
    return m.Extract(m.U32,m.Cast(m.Vector(m.U32,2),pair),side);
}

Value Translation::Flexible() {
    switch (ins.Form()) {
    case 1: return Read(ins.B(),uniform);
    case 2:
    case 4: return {K(ins.words[1])};
    case 3:
    case 5:
        if (ins.Bit<91>()) return ConstantDescriptor(Read(ins.U<32,6>(),true),ins.Offset(),zero);
        return Ubo(ins.Bank(),ins.Offset());
    case 6:
    case 7: return Read(ins.U<32,6>(),true);
    default: Reject("operand encoding"); return {zero};
    }
}

Value Translation::B() { return ins.Reversed() ? Read(ins.C(),uniform) : Flexible(); }
Value Translation::C() { return ins.Reversed() ? Flexible() : Read(ins.C(),uniform); }
Value Translation::Source(unsigned op) { return op == 0 ? A() : op == 1 ? B() : C(); }

bool Translation::Abs(unsigned op) const {
    if (op == 0) return ins.Bit<73>();
    if ((op == 1) == ins.Reversed()) return ins.Bit<74>();
    return ins.Form() != 2 && ins.Form() != 4 && ins.Bit<62>();
}
bool Translation::Negative(unsigned op) const {
    if (op == 0) return ins.Bit<72>();
    if ((op == 1) == ins.Reversed()) return ins.Bit<75>();
    return ins.Form() != 2 && ins.Form() != 4 && ins.Bit<63>();
}
Value Translation::Integer(unsigned op, bool invert) {
    const auto src = Source(op);
    if (!Negative(op)) return src;
    return {invert ? Not(src.id) : Neg(src.id)};
}

Id Translation::Floating(unsigned op) {
    Id bits = Source(op).id;
    const bool do_abs = Abs(op);
    const bool do_neg = Negative(op);
    // On Fragment stage, emit native SPIR-V FAbs/OpFNegate so ACO folds them into
    // free RDNA operand modifiers (preserving vertex position bit-exactness and compute NaN semantics).
    if (Stage() == ProgramStage::Fragment && (do_abs || do_neg)) {
        if (m.Known(bits)) {
            uint32_t imm = m.Bits(bits);
            if (do_abs) imm &= 0x7fffffffu;
            if (do_neg) imm ^= 0x80000000u;
            return m.Literal(m.F32, imm);
        }
        Id f = ToF(bits);
        const bool was_flushed = (m.Flushed(bits) == bits || m.Flushed(f) == f);
        if (do_abs) {
            f = m.Ext(m.F32, GLSLstd450FAbs, f);
            if (was_flushed) m.MarkFlushed(f, f);
        }
        if (do_neg) f = m.Unary(Op::OpFNegate, f);
        return f;
    }
    if (do_abs) bits = And(bits,K(0x7fffffffu));
    if (do_neg) bits = Xor(bits,K(0x80000000u));
    return ToF(bits);
}

void Translation::Return(Id condition) {
    if (condition == m.False) return;
    if (condition == m.True) {
        terminated = true;
        Epilogue();
        m.Emit(Op::OpReturn);
        return;
    }
    const Id yes = m.Fresh(), resume = m.Fresh();
    m.DomPush(m.current);
    const size_t arm_mark = m.DomMark();
    m.Emit(Op::OpSelectionMerge,resume,spv::SelectionControlMask::MaskNone);
    m.Emit(Op::OpBranchConditional,condition,yes,resume);
    m.Emit(Op::OpLabel,yes);
    m.DomPush(yes);
    Epilogue();
    m.Emit(Op::OpReturn);
    m.DomPop(arm_mark);
    m.Emit(Op::OpLabel,resume);
    m.DomPush(resume);
}

void Translation::Step() {
    const unsigned alu = ins.Alu(), op = ins.Opcode();
    uniform = (alu == 0x90 || alu == 0x91 || alu == 0x92 || alu == 0x99 ||
               alu == 0x8c || alu == 0xa4 || alu == 0xa5 || alu == 0x87 ||
               op == 0xab9 || op == 0xabb || op == 0x9c3 || op == 0xc82 || op == 0x882 || op == 0x883 ||
               alu == 0x96 || alu == 0x9b || alu == 0x9a || (alu >= 0xbd && alu <= 0xbf) ||
               op == 0x89c || op == 0x886);
    guard = Predicate(ins.Guard(),uniform);
    guard_key = ins.Guard() & 8 ? Predicate(ins.Guard() & 7,uniform) | 0x80000000u : guard;
    if (guard == m.False) return;
    // Conservatively reset SUST.STRONG.CTA barrier coalescing across any memory/atomic/barrier/
    // texture/warp/matrix/exit opcode; only pure ALU, constant loads, NOPs, and pure SUST writes preserve it.
    switch (op) {
    case 0x593: case 0x394: case 0x59f: case 0x3a0:
    case 0x99a: case 0xb99: case 0xb97: case 0x998:
    case 0xf97: case 0xf99:
    case 0x83b: case 0x23a: case 0x23c:
    case 0xb60: case 0xf60: case 0x361:
    case 0xb66: case 0xf66: case 0x367:
    case 0xb63: case 0xf63: case 0x364:
    case 0xb69: case 0xf69: case 0x36a:
    case 0xb6c: case 0xf6c: case 0x36d:
    case 0xb6f: case 0xf6f: case 0x370:
    case 0x822: case 0x923: case 0x927:
    case 0x34e: case 0x357: case 0x957: case 0x324: case 0x924:
    case 0x95b: case 0x94d:
    case 0x806: case 0x886: case 0x3c2: case 0x3c4:
    case 0x389: case 0x589: case 0x989: case 0xf89: case 0x3a1:
    case 0x948: case 0x348:
    case 0x981: case 0x381: case 0x980: case 0x380:
    case 0x986: case 0x386: case 0x985: case 0x385:
    case 0x984: case 0x384: case 0x988: case 0x388:
    case 0x983: case 0x383: case 0x987: case 0x387:
    case 0x9a8: case 0x3a8: case 0x3a9: case 0x98e:
    case 0xf8c: case 0x98c: case 0x38c: case 0x38d:
    case 0xfae: case 0x9af: case 0xb1d: case 0x98f: case 0x9ab: case 0x992:
        sust_cta_clean_block_ = 0;
        break;
    default:
        break;
    }
    switch (op) {
    case 0x593: case 0x394: case 0x59f: case 0x3a0:
    case 0xb9d: case 0x99e: case 0x99a: case 0xb99:
    case 0xb97: case 0xb9b: case 0x998: case 0x99c:
    case 0xf97: case 0xf99: case 0xf9b: case 0xf9d: Surface(); break;
    case 0x83b: case 0x23a: case 0x23c: Matrix(); break;
    case 0xb60: case 0xf60: case 0x361:
    case 0xb66: case 0xf66: case 0x367:
    case 0xb63: case 0xf63: case 0x364:
    case 0xb69: case 0xf69: case 0x36a:
    case 0xb6c: case 0xf6c: case 0x36d:
    case 0xb6f: case 0xf6f: case 0x370: Texture(); break;
    case 0x822: QuadAdd(); break;
    case 0x923:
        if (Stage() == ProgramStage::Task || Stage() == ProgramStage::Mesh) Isbe();
        else GeometryInstruction();
        break;
    case 0x927:
        if (Stage() == ProgramStage::Task || Stage() == ProgramStage::Mesh) Isbe();
        else Reject("stage buffer write");
        break;
    case 0x34e: case 0x357: case 0x957:
    case 0x324: case 0x924: GeometryInstruction(); break;
    case 0x925: PixelInfo(); break;
    case 0x321: case 0x322: Attribute(op == 0x322); break;
    case 0x326: case 0x526: Interpolate(); break;
    case 0x3ad: LoadTram(); break;
    case 0x80d: ClipStatus(); break;
    case 0x883: {
        Id packed=Read(ins.A(),true).id;
        const unsigned offset=ins.U<76,2>()*8;
        const unsigned mask=ins.B();
        packed=And(packed,K(~(mask<<offset)));
        for (unsigned i=0;i<8;++i) if (mask&(1u<<i))
            packed=Or(packed,Shl(Flag(Predicate(i,true)),K(offset+i)));
        Dest(packed);
        break;
    }
    case 0x95b: Discard(); break;
    case 0x95c:
        if (ins.words[1] != 4u || ins.words[2] != 0x00300000u) Reject("trap mode");
        break;
    case 0x95d: // NANOSLEEP scheduling backoff hint (no-op in SPIR-V).
    case 0x918: case 0xf55: case 0xf56: break;
    case 0x355:
        // Clearing a reconvergence token is implicit in structured exits.
        if (ins.D() != 255 || !ins.Bit<84>()) Reject("barrier token read");
        break;
    case 0x91a: // DEPBAR waits for the issue scoreboard. SSA preserves register dependencies.
        if (ins.words[2] || (ins.words[1] & ~0xffffu)) Reject("extended dependency barrier");
        break;
    case 0x81c:
    case 0x89c: PredicateLogic(); break;
    case 0x806: case 0x886: case 0x3c2: case 0x3c4:
    case 0x389: case 0x589: case 0x989: case 0xf89: case 0x3a1:
    case 0x948: case 0x348: Warp(); break;
    case 0x94d:
        if (ins.Bit<84>()) { Reject("conditional exit mode"); return; }
        Return(Combine(guard,0,Predicate(ins.U<87,4>())));
        break;
    case 0x919:
    case 0x9c3:
    case 0x805:
        Dest(SystemRegister(ins.U<72,8>()));
        if (op == 0x805 && ins.Bit<80>()) {
            if (ins.U<72,8>() != 255) Reject("wide system register");
            Write(ins.D()+1,{zero});
        }
        break;
    case 0x882:
    case 0xc82:
        Dest(Flexible());
        break;
    case 0xabb:
    case 0xab9:
    case 0xb82:
    case 0x582: LoadConstant(); break;
    case 0x981:
    case 0x381:
    case 0x980:
    case 0x380: Memory(false,Storage::StorageBuffer); break;
    case 0x986:
    case 0x386:
    case 0x985:
    case 0x385: Memory(true,Storage::StorageBuffer); break;
    case 0x984:
    case 0x384: Memory(false,Storage::Workgroup); break;
    case 0x988:
    case 0x388: Memory(true,Storage::Workgroup); break;
    case 0x983:
    case 0x383: Memory(false,Storage::Function); break;
    case 0x987:
    case 0x387: Memory(true,Storage::Function); break;
    case 0x9a8: case 0x3a8: case 0x3a9: case 0x98e:
    case 0xf8c: case 0x98c: case 0x38c: case 0x38d: Atomic(); break;
    case 0xfae: CopyShared(); break;
    case 0x9af: // A synchronous copy has no pending DMA to commit.
        m.Emit(Op::OpMemoryBarrier,K(2),K(0x108)); break;
    case 0xb1d:
        if (guard != m.True || ins.words[1] || (ins.words[2] & ~0x10000u)) Reject("named or conditional barrier");
        else m.Emit(Op::OpControlBarrier,K(2),K(2),K(0x948));
        break;
    case 0x98f: { // Cache maintenance is a visibility operation, never a workgroup rendezvous.
        const unsigned fn = ins.U<87,4>();
        if (fn > 8) { Reject("cache operation"); return; }
        if (fn >= 2) { has_device_barrier = true; m.Emit(Op::OpMemoryBarrier,one,K(0x848)); }
        break;
    }
    // ERRBAR drains asynchronous errors. SPIR-V has no asynchronous
    // fault channel, but keep memory effects ordered at the drain.
    case 0x9ab:
    case 0x992: {
        has_device_barrier = true;
        const bool wg_scope_ok = Stage() == ProgramStage::Compute || Stage() == ProgramStage::Task ||
                                 Stage() == ProgramStage::Mesh || Stage() == ProgramStage::TessControl;
        m.Emit(Op::OpMemoryBarrier, K(1), K(wg_scope_ok ? 0x948u : 0x848u));
        break;
    }
    case 0x343:
        Reject("indirect call");
        break;
    default: Alu(); break;
    }
}

Switch2SpirvOutput Translation::Run() {
    const auto& view = input_.program;
    if (!view.Valid() || view.isa != ProgramIsa::Sm86 || view.stage != ProgramStage::Compute ||
        view.size % sizeof(Instruction) || !input_.abi.Compatible()) {
        Reject("compute source or layout");
        return std::move(out);
    }
    constexpr uint32_t fallback[]{64,1,1};
    const auto* wg = input_.env ? input_.env->workgroup_size : fallback;
    uint32_t lanes = 1;
    for (unsigned i = 0; i < 3; ++i) {
        if (!wg[i] || wg[i] > 1024u/lanes) {
            Reject("invalid local size");
            return std::move(out);
        }
        lanes *= wg[i];
    }
    m.Execution(Mode::LocalSize,wg[0],wg[1],wg[2]);
    const Fetch fetch(view);
    const auto end = Word(std::min<size_t>(view.size,1u << 20));
    Plan(fetch,end);
    if (!Failed()) Region(fetch,0,function_limit,0);
    if (!Failed() && !terminated) Reject("incomplete control flow");
    if (!Failed()) {
        for (unsigned i = 0; i < 4; ++i) if (matrix_kernels[i]) MatrixFunction((i & 1u) != 0u, (i & 2u) != 0u);
        FinishResources();
    }
    if (!Failed()) {
        out.spirv = m.Assemble(Model::GLCompute);
        out.ok = true;
    }
    return std::move(out);
}

Switch2SpirvOutput CompileComputeProgram(const CompileInput& input) {
    if (input.program.isa == ProgramIsa::Maxwell) {
        return CompileMaxwellCompute(input);
    }
    return Translation(input).Run();
}

} // namespace mariachii::shader::native
