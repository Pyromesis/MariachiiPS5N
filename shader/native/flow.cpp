// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "shader/native/translate.h"
#include "shader/spirv_cache.h"

#include <algorithm>
#include <bitset>

namespace mariachii::shader::native {
namespace {

bool IsBranch(const Instruction& op) { return op.Opcode() == 0x947 || op.Opcode() == 0x547; }

uint32_t Destination(uint32_t at, const Instruction& op) {
    if ((op.Opcode() == 0x947 || op.Opcode() == 0x945) &&
        op.U<64,18>() != (op.Bit<63>() ? 0x3ffffu : 0u)) return UINT32_MAX;
    return at + 16 + (op.words[1] & ~3u);
}

} // namespace

Id Translation::BranchTest() {
    if (ins.Opcode() == 0x547) return Combine(Predicate(ins.Guard()),0,Predicate(ins.U<24,4>(),true));
    return Combine(Predicate(ins.Guard()),0,Predicate(ins.U<87,4>()));
}

void Translation::Plan(const Fetch& fetch, uint32_t end) {
    // Recover natural loops before lowering their first instruction. Stop
    // at a terminal exit once all forward branch destinations are behind it.
    uint32_t limit = 0;
    bool has_edges = false, indexed = false;
    uint32_t fp32_ftz_ops = 0u, fp32_non_ftz_ops = 0u;
    bool force_no_hw_ftz = false;
    for (pc = 0; pc < end; pc += 16) {
        if (!fetch.Get(pc,ins)) { Reject("unreadable program"); return; }
        auto note_wide_cbuf = [&](unsigned bank, unsigned off) {
            ResolveBank(bank, off);
            if (bank >= uniforms.size() || off >= 65536u) return;
            const uint32_t key = (bank << 16) | (off & ~3u);
            if (std::find(wide_cbuf_bases_.begin(), wide_cbuf_bases_.end(), key) == wide_cbuf_bases_.end())
                wide_cbuf_bases_.push_back(key);
        };
        const uint32_t op = ins.Opcode();
        const uint32_t alu = ins.Alu();
        const uint32_t form = ins.Form();
        auto is_special_op = [](uint32_t opc) -> bool {
            switch (opc) {
            case 0x593: case 0x394: case 0x59f: case 0x3a0: case 0xb9d: case 0x99e: case 0x99a: case 0xb99:
            case 0xb97: case 0xb9b: case 0x998: case 0x99c:
            case 0xf97: case 0xf99: case 0xf9b: case 0xf9d:
            case 0x83b: case 0x23a: case 0x23c:
            case 0xb60: case 0xf60: case 0x361: case 0xb66: case 0xf66: case 0x367:
            case 0xb63: case 0xf63: case 0x364: case 0xb69: case 0xf69: case 0x36a:
            case 0xb6c: case 0xf6c: case 0x36d: case 0xb6f: case 0xf6f: case 0x370:
            case 0x822: case 0x923: case 0x927: case 0x34e: case 0x357: case 0x957:
            case 0x324: case 0x924: case 0x925: case 0x321: case 0x322: case 0x326: case 0x526: case 0x3ad:
            case 0x80d: case 0x883: case 0x95b: case 0x95c: case 0x95d: case 0x918: case 0x355: case 0x91a:
            case 0x81c: case 0x89c: case 0x806: case 0x886: case 0x3c2: case 0x3c4:
            case 0x389: case 0x589: case 0x989: case 0xf89: case 0x3a1: case 0x948: case 0x348: case 0x94d:
            case 0xf55: case 0xf56:
            case 0x919: case 0x9c3: case 0x805: case 0x882: case 0xc82:
            case 0xabb: case 0xab9: case 0xb82: case 0x582:
            case 0x981: case 0x381: case 0x986: case 0x386:
            case 0x980: case 0x380: case 0x985: case 0x385:
            case 0x984: case 0x384: case 0x988: case 0x388:
            case 0x983: case 0x383: case 0x987: case 0x387:
            case 0x9a8: case 0x3a8: case 0x3a9: case 0x98e:
            case 0xf8c: case 0x98c: case 0x38c: case 0x38d:
            case 0xfae: case 0x9af: case 0xb1d: case 0x98f: case 0x9ab: case 0x992:
            case 0x947: case 0x547: case 0x944: case 0x945: case 0x942: case 0x941:
            case 0x949: case 0x958: case 0x950:
                return true;
            default:
                return false;
            }
        };
        if (op == 0x822u) {
            if (ins.Bit<80>()) ++fp32_ftz_ops;
            else ++fp32_non_ftz_ops;
        } else if (!is_special_op(op)) {
            switch (alu) {
            case 0x008u: // FSEL is a bitwise select, unaffected by FP32 FTZ.
                if (ins.Bit<80>()) ++fp32_ftz_ops;
                break;
            case 0x009u: // Non-FTZ FMNMX is lowered bit-exactly via integer magnitude under hw_ftz_f32_.
            case 0x00au: // Non-FTZ FSET/FSETP are lowered bit-exactly via canonicalized integer compare under hw_ftz_f32_.
            case 0x00bu:
                if (ins.Bit<80>()) ++fp32_ftz_ops;
                break;
            case 0x020u: case 0x023u: case 0x110u:
                // Directed-rounding FMUL/FFMA (rnd != 0) are lowered bit-exactly via FP64
                // Directed/DirectedSum regardless of hw_ftz_f32_; only non-FTZ RTE (rnd == 0)
                // needs FP64 emulation under hw_ftz_f32_.
                if (ins.Bit<80>()) ++fp32_ftz_ops;
                else if (ins.U<78,2>() == 0u) ++fp32_non_ftz_ops;
                break;
            case 0x021u:
                // Non-FTZ FADD.SAT Rd, RZ, Rb (form=1, ra=255, sat=1, rnd=0, no abs/neg on A) is lowered
                // bit-exactly via integer clamp to [0, 1] under hw_ftz_f32_; directed-rounding FADD
                // (rnd != 0) is already lowered bit-exactly via FP64 DirectedSum.
                if (ins.Bit<80>()) {
                    ++fp32_ftz_ops;
                } else if (ins.U<78,2>() == 0u &&
                           !(form == 1u && ins.A() == 255u && ins.Bit<77>() &&
                             !ins.Bit<72>() && !ins.Bit<73>())) {
                    ++fp32_non_ftz_ops;
                }
                break;
            case 0x104u:
                // Non-FTZ F2F.F32.F32 emits zero FP ALU ops (bitwise abs/neg only); FTZ uses integer flush.
                if (ins.U<84,2>() == 2u && ins.U<75,2>() == 2u && ins.Bit<80>()) ++fp32_ftz_ops;
                break;
            case 0x105u: case 0x107u: case 0x111u:
                // Non-FTZ floor/ceil are lowered bit-exactly with integer subnormal checks under hw_ftz_f32_.
                if (ins.U<84,2>() == 2u && ins.Bit<80>()) ++fp32_ftz_ops;
                break;
            case 0x033u: case 0x034u: case 0x040u:
                // Paired compare/min/max preserve subnormals via exact integer lowering under hw_ftz_f32_.
                if (ins.Bit<80>() &&
                    (ins.U<74,2>() == 1u ||
                     (!(form == 2u || form == 4u) && ins.U<60,2>() == 1u))) {
                    ++fp32_ftz_ops;
                }
                break;
            case 0x030u: case 0x031u: case 0x032u: {
                // Only F32 inputs (swz == 1) can carry FP32 subnormals; FP16 inputs never produce FP32 subnormals.
                const bool has_f32_in =
                    ins.U<74,2>() == 1u ||
                    (!(form == 2u || form == 4u) && ins.U<60,2>() == 1u) ||
                    (alu == 0x031u && ins.U<81,2>() == 1u);
                if (has_f32_in) {
                    if (ins.Bit<80>()) ++fp32_ftz_ops;
                    else ++fp32_non_ftz_ops;
                }
                break;
            }
            default: break;
            }
        }
        if ((op == 0xabb || op == 0xab9 || op == 0xb82 || op == 0x582) && ins.U<73,3>() == 5u) {
            const bool indirect_bank = ins.Bit<91>() && op != 0xabb;
            const uint32_t mode = (op == 0xab9 || op == 0xabb) ? 0u : ins.U<78,2>();
            if (!indirect_bank && mode == 0u) note_wide_cbuf(ins.Bank(), ins.Offset());
        } else if ((alu == 0x010u || alu == 0x090u) && (form == 3u || form == 5u) &&
                   ins.Bit<74>() && !ins.Bit<91>()) {
            unsigned bank = ins.Bank(), off = ins.Offset();
            ResolveBank(bank, off);
            if ((off & ~3u) >= 4u) note_wide_cbuf(bank, (off & ~3u) - 4u);
        } else if ((alu == 0x025u || alu == 0x0a5u || alu == 0x027u) && form == 3u && !ins.Bit<91>()) {
            note_wide_cbuf(ins.Bank(), ins.Offset());
        }
        if (ins.Opcode() == 0x38c || ins.Opcode() == 0x38d || ins.Opcode() == 0x98c)
            wide_shared |= ins.U<73,3>() == 2 || ins.U<73,3>() == 5;
        if ((ins.Opcode() == 0x94d || ins.Opcode() == 0x950) &&
            !indexed && ins.BranchAlways() && pc >= limit) {
            end = pc+16;
            break;
        }
        if (indexed && pc > limit &&
            ins.words[0] == 0u && ins.words[1] == 0u &&
            ins.words[2] == 0u && ins.words[3] == 0u) {
            end = pc;
            break;
        }
        if (ins.Opcode() == 0x944) {
            const auto dst = Destination(pc,ins);
            if ((dst&15) || dst >= end || dst <= pc) { Reject("call target"); return; }
            limit = std::max(limit,dst);
            continue;
        }
        if (ins.Opcode() == 0x949 || ins.Opcode() == 0x958) indexed = has_edges = true;
        if (!IsBranch(ins)) continue;
        has_edges = true;
        const auto next = Destination(pc,ins);
        // A terminal self-branch pads the end of callable regions. A
        // reachable self-branch still fails the completeness check.
        if (next == pc && ins.Opcode()==0x947 && ins.BranchAlways() && pc>limit) {
            end=pc;
            break;
        }
        if ((next&15) || next >= end || next == pc) { Reject("branch target"); return; }
        if (next > pc) {
            limit = std::max(limit,next);
            continue;
        }
        if (latches.empty()) latches.resize(end/16);
        latches[next/16] = pc;
        if (ins.Opcode() == 0x947 && ins.BranchAlways() && pc >= limit) { end = pc+16; break; }
    }
    function_limit = end;
    const auto fc = native_cache::GetHostFloatControls();
    hw_ftz_f32_ = fc.fp32_denorm_flush && fc.fp16_independent_of_fp32 &&
                  !force_no_hw_ftz && fp32_ftz_ops > 0u &&
                  (fp32_non_ftz_ops == 0u ||
                   (fp32_non_ftz_ops <= 64u && fp32_ftz_ops >= 4u * fp32_non_ftz_ops) ||
                   (fp32_ftz_ops >= 16u * fp32_non_ftz_ops));
    if (!has_edges) return;

    // Removing loop latches leaves a forward graph. The first common
    // ancestor of both successors is the earliest legal selection merge.
    postdom.resize(end/16);
    uint32_t steps = end*8;
    for (uint32_t index = end/16; index--;) {
        Instruction op;
        if (!fetch.Get(index*16,op)) { Reject("branch graph"); return; }
        uint32_t lhs = index+1;
        if (IsBranch(op)) {
            auto rhs = Destination(index*16,op)/16;
            if (rhs > index) {
                if (op.Opcode() == 0x947 && op.BranchAlways()) lhs = rhs;
                while (lhs != rhs) {
                    if (!steps-- || std::min(lhs,rhs) >= postdom.size()) { Reject("branch graph size"); return; }
                    if (lhs < rhs) lhs = postdom[lhs];
                    else rhs = postdom[rhs];
                }
            }
        }
        postdom[index] = lhs;
    }
}

// BRX and BRXU add a signed constant to the selected offset. A jump table
// may map several entries to one arm, or directly to the reconvergence PC.
// Preserve the runtime table load instead of specializing to one upload.
uint32_t Translation::IndexedBranch(const Fetch& fetch, uint32_t at, uint32_t end, unsigned depth) {
    if (!ins.BranchAlways() || ins.U<64,18>() != (ins.Bit<63>() ? 0x3ffffu : 0u)) {
        Reject("indexed branch mode"); return end;
    }
    const uint32_t base = Destination(at,ins);
    guard_key = guard = m.True;
    const Id key = Read(ins.A(),ins.Opcode() == 0x958).id;
    uint32_t stop = end;
    std::array<Id,MaxArms*2> cases{};
    unsigned used = 0;
    const auto add = [&](uint32_t target) {
        for (unsigned j=0; j<used; j+=2) if (cases[j] == target-base) return;
        if (used == cases.size()) { Reject("indexed branch fanout"); return; }
        cases[used++] = target-base;
        cases[used++] = m.Fresh();
    };
    add(at+16);
    // A jump table can contain complete selections or loops. Only a
    // top-level jump to the convergence point separates sibling arms.
    bool bounded=false, exits_only=false;
    for (uint32_t pos=at; pos; ) {
        pos-=16;
        Instruction op;
        if (!fetch.Get(pos,op)) { Reject("indexed branch header"); return end; }
        if (op.Opcode()!=0x945) continue;
        const auto raw_dest = Destination(pos, op);
        if (raw_dest == UINT32_MAX || (raw_dest & 15u) != 0u) continue;
        Instruction sync_prev{};
        const uint32_t dest = (raw_dest >= 16u && fetch.Get(raw_dest - 16u, sync_prev) &&
                               sync_prev.Opcode() == 0x941 && sync_prev.D() == op.D())
                                  ? (raw_dest - 16u)
                                  : raw_dest;
        if (dest>at && dest<=end) { stop=dest; bounded=true; break; }
    }
    uint32_t extent=at+16;
    for (uint32_t pos=at+16; pos<stop && !Failed(); pos+=16) {
        Instruction op;
        if (!fetch.Get(pos,op)) { Reject("indexed branch extent"); return end; }
        if (op.Opcode()==0x945) {
            const auto after=Destination(pos,op);
            if (after>pos && after<=stop) { pos=after-16; continue; }
        }
        if (op.Opcode()==0x94d && op.BranchAlways()) {
            exits_only=true;
            if (pos+16<stop) add(pos+16);
            continue;
        }
        if (!IsBranch(op)) continue;
        const uint32_t to = Destination(pos,op);
        // A local forward jump can merely skip the alternate arm of a
        // preceding IF. Don't truncate a table before that IF's join.
        if (!bounded && to>pos) extent=std::max(extent,to);
        if (!bounded && op.Opcode()==0x947 && op.BranchAlways() && to>=extent && to<=end) {
            bounded=true;
            stop=to;
        }
        if (bounded && to==stop && pos+16<stop) add(pos+16);
    }
    if (!bounded && !exits_only) { Reject("open jump table"); return end; }
    if (bounded) add(stop);
    if (Failed()) return end;
    const Id merge = m.Fresh(), unknown = m.Fresh();
    const size_t saved_base = saved.size();
    saved.push_back(regs);
    const size_t dom_mark = m.DomMark();
    m.DomPush(m.current);
    m.Emit(Op::OpSelectionMerge,merge,spv::SelectionControlMask::MaskNone);
    m.Switch(key,unknown,std::span(cases).first(used));
    m.Emit(Op::OpLabel,unknown);
    m.Emit(Op::OpUnreachable);
    std::array<Id,MaxArms> labels{};
    unsigned tails = 0;
    for (unsigned i=0; i<used; i+=2) {
        const uint32_t pos = base+cases[i];
        if (pos <= at || pos > stop) { m.DomPop(dom_mark); Reject("indexed branch range"); return end; }
        regs = saved[saved_base];
        terminated = false;
        const size_t arm_mark = m.DomMark();
        m.Emit(Op::OpLabel,cases[i+1]);
        m.DomPush(cases[i+1]);
        Region(fetch,pos,stop,depth+1);
        m.DomPop(arm_mark);
        if (Failed()) { m.DomPop(dom_mark); return end; }
        if (terminated) continue;
        labels[tails++] = m.current;
        saved.push_back(regs);
        m.Emit(Op::OpBranch,merge);
    }
    m.Emit(Op::OpLabel,merge);
    m.DomPush(merge);
    const size_t start = exits.size();
    for (unsigned i=0; i<tails; ++i) exits.push_back({labels[i],stop,saved[saved_base+1+i]});
    saved.resize(saved_base);
    terminated = tails == 0;
    if (terminated) m.Emit(Op::OpUnreachable);
    else CollectExits(fetch,start,stop,depth);
    return stop;
}

void Translation::Call(const Fetch& fetch, uint32_t at, unsigned depth) {
    const auto target = Destination(at,ins);
    if (!ins.BranchAlways() || target <= at || target >= function_limit) {
        Reject("conditional or recursive call"); return;
    }
    for (uint32_t i = target; i < function_limit; i += 16) {
        Instruction ret;
        if (!fetch.Get(i,ret)) break;
        if (ret.Opcode() != 0x950) continue;
        const auto caller = enclosing;
        enclosing = {};
        Region(fetch,target,i,depth+1);
        enclosing = caller;
        if (Failed()) return;
        ++out.native_insns;
        guard_key = guard = m.True;
        const auto link = Read(ret.A()).id;
        if (!ret.BranchAlways() || !m.Known(link) || Destination(i,ret)+m.Bits(link) != at+16)
            Reject("unproven return target");
        return;
    }
    Reject("unterminated call");
}

void Translation::Join(Id lhs, const Registers& a, Id rhs, const Registers& b, Id use_right) {
    auto merge = [&](Id type, Id x, Id y, Id initial) {
        if (x == y) return x;
        if (!x) x = initial;
        if (!y) y = initial;
        return x == y ? x : m.Expr(type,Op::OpPhi,x,lhs,y,rhs);
    };
    // A descriptor tree can contain a selector defined only in one arm.
    // Lift it through the same join as its address. The enclosing choice
    // excludes this subtree on the opposite edge. If a non-pointer register
    // accumulates a deeper choice tree across a large switch/chain, drop its
    // descriptor tag cleanly instead of failing the shader (actual pointer
    // loads still fail closed if their address tag is lost).
    bool lift_overflow = false;
    const auto lift=[&](auto&& self,uint32_t source,bool right,unsigned depth)->uint32_t {
        if (source==Value::None || !(source&Choice)) return source;
        if (depth>=31) { lift_overflow = true; return Value::None; }
        const auto choice=base_choices[source&~Choice];
        const auto yes=self(self,choice.yes,right,depth+1);
        const auto no=self(self,choice.no,right,depth+1);
        if (lift_overflow) return Value::None;
        const Id condition=right ? merge(m.Bool,m.False,choice.condition,m.False) :
                                   merge(m.Bool,choice.condition,m.False,m.False);
        return SelectBase(condition,{one,yes},{one,no});
    };
    for (size_t i = 0; i < regs.r.size(); ++i) {
        auto x = a.r[i], y = b.r[i];
        const auto id = merge(m.U32,x.id,y.id,zero);
        const Id xi = x.id ? x.id : zero;
        const Id yi = y.id ? y.id : zero;
        if (use_right && id != xi && id != yi && m.Operation(id) == Op::OpPhi) {
            select_phis_.push_back({id, use_right, rhs, lhs});
        }
        auto is_flushed = [&](Id v) {
            return m.Flushed(v) == v ||
                   (m.Known(v) && ((m.Bits(v) & 0x7fffffffu) == 0u || (m.Bits(v) & 0x7fffffffu) >= 0x00800000u));
        };
        if (id != xi && id != yi && is_flushed(xi) && is_flushed(yi)) m.MarkFlushed(id, id);
        if (x.source == y.source && x.condition == y.condition && x.secondary == y.secondary)
            regs.r[i] = {id,x.source,x.secondary,x.condition};
        else if (use_right && x.secondary==Value::None && y.secondary==Value::None &&
                 !(x.source&Indirect) && !(y.source&Indirect)) {
            lift_overflow = false;
            x.source=lift(lift,x.source,false,0);
            y.source=lift_overflow ? Value::None : lift(lift,y.source,true,0);
            regs.r[i] = lift_overflow ? Value{id} : Value{id,SelectBase(use_right,y,x)};
        }
        else regs.r[i] = {id};
    }
    for (size_t i = 0; i < regs.p.size(); ++i)
        regs.p[i] = merge(m.Bool,a.p[i],b.p[i],m.False);
}

// The two paths can both end in EXIT. A path that leaves the function
// contributes no values to the surviving path's phis.
uint32_t Translation::Selection(const Fetch& fetch, uint32_t at, uint32_t target, uint32_t end,
                                unsigned depth) {
    const Id test = BranchTest();
    if (test == m.True) return target;
    if (test == m.False || target == at+16) return at+16;
    if (postdom.empty() || at/16 >= postdom.size()) { Reject("unknown join"); return end; }
    uint32_t stop = postdom[at/16]*16;
    if (stop > end && enclosing.leave && end == enclosing.end) stop = end;
    // Inside a flattened single-iteration wrapper whose break target is `enclosing.end + 16`,
    // early exits targeting `stop` become `Escape()` breaks; if every other branch in `[at, target)`
    // stays forward within `[at, target]`, then `target` is the exact local post-dominator.
    if (enclosing.leave && stop == enclosing.end + 16u && target <= end && target < stop && at + 16u < target) {
        bool local_join = true;
        for (uint32_t i = at + 16u; i < target; i += 16u) {
            Instruction op;
            if (!fetch.Get(i, op)) { local_join = false; break; }
            if (!latches.empty() && latches[i / 16u] != 0u) { local_join = false; break; }
            if (op.Opcode() == 0x949 || op.Opcode() == 0x958 || op.Opcode() == 0x944) {
                local_join = false;
                break;
            }
            if (IsBranch(op)) {
                const uint32_t dst = Destination(i, op);
                if (dst <= i || (dst > target && dst != stop)) { local_join = false; break; }
            }
        }
        if (local_join) stop = target;
    }
    if (stop > end || stop < target) { Reject("nonlocal selection"); return end; }
    // Flatten long chains of conditional early-exits targeting the same join `stop` into a
    // single-iteration OpLoopMerge wrapper so SPIR-V nesting depth stays O(1) instead of O(N).
    if (at + 16u < stop && (stop == target || !enclosing.leave)) {
        unsigned same_target_count = 0;
        bool safe_flat = true;
        for (uint32_t i = at; i < stop; i += 16u) {
            Instruction op;
            if (!fetch.Get(i, op)) { safe_flat = false; break; }
            if (!latches.empty() && latches[i / 16u] != 0u) {
                safe_flat = false;
                break;
            }
            if (op.Opcode() == 0x949 || op.Opcode() == 0x958 || op.Opcode() == 0x944) {
                safe_flat = false;
                break;
            }
            if (IsBranch(op)) {
                const uint32_t dst = Destination(i, op);
                if (dst > stop || dst < i) { safe_flat = false; break; }
                if (dst == stop) ++same_target_count;
            }
        }
        const bool flat_eq = (stop == target && safe_flat && depth >= 64u && same_target_count >= 2u);
        const bool flat_gt = (stop > target && safe_flat && !enclosing.leave && same_target_count >= 16u);
        if (flat_eq || flat_gt) {
            const Id prev = m.current, loop_hdr = m.Fresh(), body = m.Fresh();
            const Id cont = m.Fresh(), leave = m.Fresh();
            m.DomPush(prev);
            m.Emit(Op::OpBranch, loop_hdr);
            m.Emit(Op::OpLabel, loop_hdr);
            m.DomPush(loop_hdr);
            const size_t body_mark = m.DomMark();
            m.Emit(Op::OpLoopMerge, leave, cont, spv::LoopControlMask::MaskNone);
            m.Emit(Op::OpBranch, body);
            m.Emit(Op::OpLabel, body);
            m.DomPush(body);
            const auto outer = enclosing;
            const size_t first_exit = exits.size();
            enclosing = {stop - 16u, leave};
            if (flat_eq) {
                const Id next = m.Fresh();
                exits.push_back({m.current, stop, regs});
                m.Emit(Op::OpSelectionMerge, next, spv::SelectionControlMask::MaskNone);
                m.Emit(Op::OpBranchConditional, test, leave, next);
                m.Emit(Op::OpLabel, next);
                m.DomPush(next);
                Region(fetch, at + 16u, stop, depth + 1u, false);
            } else {
                Region(fetch, at, stop, depth + 1u, false);
            }
            enclosing = outer;
            if (Failed()) { m.DomPop(body_mark); return end; }
            if (!terminated) {
                exits.push_back({m.current, stop, regs});
                m.Emit(Op::OpBranchConditional, m.False, cont, leave);
            }
            m.DomPop(body_mark);
            m.Emit(Op::OpLabel, cont);
            m.Emit(Op::OpBranch, loop_hdr);
            m.Emit(Op::OpLabel, leave);
            m.DomPush(leave);
            const size_t count = exits.size() - first_exit;
            if (count == 0u) {
                m.Emit(Op::OpUnreachable);
                terminated = true;
            } else {
                const auto paths = std::span(exits).subspan(first_exit);
                std::vector<Id> pairs(count * 2u);
                for (size_t i = 0; i < count; ++i) pairs[2u * i + 1u] = paths[i].label;
                auto merge = [&](Id type, Id initial, auto extract) {
                    bool different = false;
                    for (size_t i = 0; i < count; ++i) {
                        const Id id = extract(paths[i]);
                        pairs[2u * i] = id ? id : initial;
                        different |= pairs[2u * i] != pairs[0];
                    }
                    return different ? m.Phi(type, pairs) : pairs[0];
                };
                auto is_flushed = [&](Id v) {
                    return m.Flushed(v) == v ||
                           (m.Known(v) && ((m.Bits(v) & 0x7fffffffu) == 0u || (m.Bits(v) & 0x7fffffffu) >= 0x00800000u));
                };
                for (size_t r = 0; r < regs.r.size(); ++r) {
                    const Value first = paths[0].state.r[r];
                    bool same = true, set = false, all_flushed = true;
                    const Id id = merge(m.U32, zero, [&](const ExitPath& path) {
                        const Value v = path.state.r[r];
                        same &= first.source == v.source && first.secondary == v.secondary &&
                                first.condition == v.condition;
                        set |= v.id != 0;
                        all_flushed &= is_flushed(v.id ? v.id : zero);
                        return v.id;
                    });
                    regs.r[r] = same ? first : Value{};
                    regs.r[r].id = set ? id : 0;
                    if (set && all_flushed && id && m.Operation(id) == Op::OpPhi) m.MarkFlushed(id, id);
                }
                for (size_t p = 0; p < regs.p.size(); ++p) {
                    regs.p[p] = merge(m.Bool, m.False, [&](const ExitPath& path) {
                        return path.state.p[p];
                    });
                }
                terminated = false;
            }
            exits.resize(first_exit);
            return stop;
        }
    }
    const Id rhs = m.Fresh(), lhs = m.Fresh(), join = m.Fresh();
    const size_t index = saved.size();
    saved.push_back(regs);
    m.DomPush(m.current);
    const size_t arm_mark = m.DomMark();
    m.Emit(Op::OpSelectionMerge,join,spv::SelectionControlMask::MaskNone);
    m.Emit(Op::OpBranchConditional,test,rhs,lhs);
    m.Emit(Op::OpLabel,lhs);
    m.DomPush(lhs);
    Region(fetch,at+16,stop,depth+1);
    m.DomPop(arm_mark);
    if (Failed()) return end;
    const Id l_exit = terminated ? 0 : m.current;
    if (l_exit) m.Emit(Op::OpBranch,join);
    std::swap(saved[index],regs);
    terminated = false;
    m.Emit(Op::OpLabel,rhs);
    m.DomPush(rhs);
    if (stop > target) Region(fetch,target,stop,depth+1);
    m.DomPop(arm_mark);
    if (Failed()) return end;
    const Id r_exit = terminated ? 0 : m.current;
    if (r_exit) m.Emit(Op::OpBranch,join);
    m.Emit(Op::OpLabel,join);
    m.DomPush(join);
    if (l_exit && r_exit) Join(l_exit,saved[index],r_exit,regs,test);
    else if (l_exit) regs = saved[index];
    else if (!r_exit) m.Emit(Op::OpUnreachable);
    terminated = !l_exit && !r_exit;
    saved.pop_back();
    return stop;
}

void Translation::Loop(const Fetch& fetch, uint32_t first, uint32_t last, unsigned depth) {
    // Bound phi candidates to register groups touched by the body. This is
    // an overestimate by design. Unused loop parameters die in SSA pruning.
    std::bitset<320> mask;
    for (uint32_t i = first; i < last; i += 16) {
        Instruction op;
        if (!fetch.Get(i,op)) { Reject("unreadable loop"); return; }
        if (IsBranch(op)) {
            if (Destination(i,op) < first) mask.set(); // cold arm outside the lexical loop
            continue;
        }
        if (op.Opcode() == 0x944) mask.set(); // The callee shares the register file.
        if (op.Alu() >= 0x160 && op.Alu() <= 0x170) {
            for (unsigned j = 0; j < 2; ++j) if (op.C()+j < 255) mask.set(op.C()+j);
        }
        // Most ALU instructions write one word. Inventing a phi on a
        // constant neighbour loses immediate offsets after the loop.
        const bool scalar=op.Alu()==0x20 || op.Alu()==0x21 || op.Alu()==0x23 ||
                          op.Alu()==0xb || op.Alu()==0x10 || op.Alu()==0x12;
        for (unsigned j = 0; j < (scalar ? 1u : 4u); ++j) {
            if (op.D()+j < 255) mask.set(op.D()+j);
            if ((op.D() & 63u)+j < 63) mask.set(256+(op.D()&63u)+j);
        }
    }
    const Id prev = m.current, loop = m.Fresh(), latch = m.Fresh(), leave = m.Fresh(), body = m.Fresh();
    m.DomPush(prev);
    m.Emit(Op::OpBranch,loop);
    m.Emit(Op::OpLabel,loop);
    m.DomPush(loop);
    for (unsigned i = 0; i < regs.r.size(); ++i) {
        if (!mask[i]) continue;
        auto& r = regs.r[i];
        r.id = m.LoopPhi(m.U32,r.id ? r.id : zero,prev,zero,latch);
    }
    for (auto& p : regs.p) p = m.LoopPhi(m.Bool,p ? p : m.False,prev,m.False,latch);
    const auto index = saved.size();
    saved.push_back(regs);
    const size_t body_mark = m.DomMark();
    m.Emit(Op::OpLoopMerge,leave,latch,spv::LoopControlMask::MaskNone);
    m.Emit(Op::OpBranch,body);
    m.Emit(Op::OpLabel,body);
    m.DomPush(body);
    Instruction early, back;
    const bool split_latch = last >= first+16 && fetch.Get(last-16,early) &&
        early.Opcode() == 0x944 && Destination(last-16,early) == last+16 &&
        fetch.Get(last,back) && back.Opcode() == 0x947 && back.BranchAlways();
    const auto outer = enclosing;
    const auto first_exit = exits.size();
    enclosing = {split_latch ? last-16 : last,leave};
    Region(fetch,first,enclosing.end,depth+1,true);
    enclosing = outer;
    if (Failed()) { m.DomPop(body_mark); return; }
    if (terminated || !fetch.Get(last,ins)) { m.DomPop(body_mark); Reject("control leaves loop"); return; }
    pc = last;
    ++out.native_insns;
    Id again = BranchTest();
    if (split_latch) {
        ++out.native_insns;
        ins = early;
        again = Inv(BranchTest());
    }
    if (exits.size() != first_exit) exits.push_back({m.current,last+16,regs});
    m.Emit(Op::OpBranchConditional,again,latch,leave);
    m.DomPop(body_mark);
    const auto& header = saved[index];
    for (unsigned i = 0; i < regs.r.size(); ++i) {
        if (mask[i]) m.ClosePhi(header.r[i].id,regs.r[i].id);
        else if (regs.r[i].id != header.r[i].id) { Reject("untracked loop output"); return; }
    }
    for (unsigned i = 0; i < regs.p.size(); ++i) m.ClosePhi(header.p[i],regs.p[i]);
    saved.pop_back();
    m.Emit(Op::OpLabel,latch);
    m.Emit(Op::OpBranch,loop);
    m.Emit(Op::OpLabel,leave);
    m.DomPush(leave);
    if (exits.size() != first_exit) pc = CollectExits(fetch,first_exit,last+16,depth)-16;
    else if (again == m.True) {
        m.Emit(Op::OpUnreachable);
        terminated = true;
    }
}

// A branch to a lower address need not be a loop. Code layout may put
// a cold block immediately before its sender. Prove its successors leave
// at the fallthrough before emitting it as a selection arm.
bool Translation::EarlierArm(const Fetch& fetch, uint32_t at, uint32_t first, unsigned depth) {
    if (first == at || latches.empty() || latches[first/16] != at) return false;
    bool leaves = false;
    for (uint32_t i = first; i < at; i += 16) {
        Instruction op;
        if (!fetch.Get(i,op)) return false;
        if (!IsBranch(op)) continue;
        const auto to = Destination(i,op);
        if (to <= i || to > at+16) return false;
        if (to == at+16 && op.Opcode() == 0x947 && op.BranchAlways()) {
            leaves = true;
            break;
        }
        return false;
    }
    if (!leaves) return false;
    const Id test = BranchTest();
    if (test == m.False) return true;
    const auto start = m.Fresh(), merge = m.Fresh(), before = m.current;
    const auto index = saved.size();
    saved.push_back(regs);
    m.DomPush(before);
    const size_t arm_mark = m.DomMark();
    m.Emit(Op::OpSelectionMerge,merge,spv::SelectionControlMask::MaskNone);
    m.Emit(Op::OpBranchConditional,test,start,merge);
    m.Emit(Op::OpLabel,start);
    m.DomPush(start);
    Region(fetch,first,at+16,depth+1,true);
    m.DomPop(arm_mark);
    if (Failed()) return false;
    const auto tail = m.current;
    if (!terminated) m.Emit(Op::OpBranch,merge);
    m.Emit(Op::OpLabel,merge);
    m.DomPush(merge);
    if (terminated) regs = saved[index];
    else Join(before,saved[index],tail,regs);
    saved.pop_back();
    terminated = false;
    return true;
}

void Translation::Region(const Fetch& fetch, uint32_t first, uint32_t end, unsigned depth, bool loop_body) {
    if (depth > 128) { Reject("control flow depth"); return; }
    for (uint32_t pos = first; pos < end && !Failed() && !terminated;) {
        pc = pos;
        if (!fetch.Get(pc,ins)) { Reject("unreadable instruction"); return; }
        if (m.IdBound() >= 0x1fffff || m.CodeSize() >= (1u << 24)) { Reject("module size"); return; }
        const auto last = latches.empty() ? 0 : latches[pos/16];
        if (last && !(loop_body && pos == first)) {
            if (last >= end) { Reject("crossing loop"); return; }
            Loop(fetch,pos,last,depth);
            pos = pc+16;
            if (pos > end) { Reject("enclosing loop join"); return; }
            continue;
        }
        ++out.native_insns;
        if (IsBranch(ins)) {
            const auto target = Destination(pc,ins);
            if (enclosing.leave && target > enclosing.end) {
                Escape(target);
                pos += 16;
                continue;
            }
            if (target < pc && EarlierArm(fetch,pc,target,depth)) {
                pos += 16;
                continue;
            }
            if (target < pc || target > end || target == pc) { Reject("nonlocal branch"); return; }
            pos = Selection(fetch,pc,target,end,depth);
            continue;
        }
        if (ins.Opcode() == 0x949 || ins.Opcode() == 0x958) {
            pos = IndexedBranch(fetch,pos,end,depth);
            continue;
        }
        if (ins.Opcode() == 0x944) {
            Call(fetch,pos,depth);
        } else if (ins.Opcode() == 0x945) {
            // SM86 Independent Thread Scheduling BSSY: strictly fall-through
            // convergence-barrier setup (emits 0 SPIR-V instructions; structured
            // SPIR-V OpSelectionMerge/OpLoopMerge governs reconvergence).
            const auto target = Destination(pos, ins);
            if (ins.D() >= 16u || ins.Bit<84>() || (ins.words[1] & 3u) != 0u ||
                target == UINT32_MAX || (target & 15u) != 0u || target > function_limit) {
                Reject("reconvergence target"); return;
            }
        } else if (ins.Opcode() == 0x942) {
            // SM86 ITS BREAK only removes lanes from barrier register B#; the
            // branch instruction performs the actual control-flow transfer.
            if (ins.D() >= 16u || ins.Bit<84>()) {
                Reject("unstructured reconvergence break"); return;
            }
        } else if (ins.Opcode() == 0x941) {
            if (ins.D() >= 16u || ins.Bit<84>()) { Reject("predicated reconvergence"); return; }
            guard = m.True;
            Warp();
        } else Step();
        pos += 16;
    }
}

} // namespace mariachii::shader::native
