// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "shader/native/translate.h"
#include "shader/descriptor_plan.h"

namespace mariachii::shader::native {

// Recover a dispatch-uniform resource handle by walking only the SSA slice
// used as the descriptor. Thread IDs, unresolved branches and cycles fail
// closed. Dynamic sampled-image handles use the GPU heap instead.
uint32_t Translation::HandleProgram(Id target, uint32_t& anchor) {
    using H = descriptor::HandleOp;
    using descriptor::kPlanTag;
    using descriptor::kNodes;
    std::vector<uint32_t> plan;
    plan.reserve(33);
    plan.push_back(kPlanTag);
    std::array<Id,kNodes+1> seen{};
    bool valid = true;
    unsigned budget = kNodes*4;
    auto emit = [&](H op, uint32_t a=0, uint32_t b=0, uint32_t data=0, uint32_t c=0) -> uint32_t {
        const uint32_t code = Word(op) | (a<<8) | (b<<16) | (c<<24);
        for (uint32_t i=1; i<plan.size(); i+=2)
            if (plan[i]==code && plan[i+1]==data) return i/2+1;
        if (plan.size() >= 2*kNodes+1) { valid=false; return 0; }
        plan.push_back(code);
        plan.push_back(data);
        return Word(plan.size()/2);
    };
    auto build = [&](auto&& self, Id v, unsigned depth) -> uint32_t {
        if (!valid || !v || depth>64 || !budget--) { valid=false; return 0; }
        if (v == m.False) return 0;
        if (v == m.True) return emit(H::Literal,0,0,1u);
        if (m.Known(v)) {
            if (!m.Bits(v)) return 0;
            return emit(H::Literal,0,0,m.Bits(v));
        }
        for (uint32_t i=1; i<=plan.size()/2; ++i) if (seen[i]==v) return i;
        const auto rec = [&](Id x) { return self(self,x,depth+1); };
        auto node = [&]() -> uint32_t {
            for (auto i=descriptor_words.rbegin(); i!=descriptor_words.rend(); ++i) {
                if (v!=i->load) continue;
                const auto a = rec(i->low), b = rec(i->high);
                const auto c = rec(i->extra), d = rec(i->upper);
                const auto left = (a||b) ? emit(H::Pair,a,b) : 0;
                const auto right = (c||d) ? emit(H::Pair,c,d) : 0;
                return emit(H::Guest,left,right,i->offset);
            }
            const auto args = m.Inputs(v);
            const auto width = m.Type(v)==m.U32 || m.Type(v)==m.S32 ? 32u : 64u;
            const auto binary = [&](H op) {
                const auto a=rec(args[0]), b=rec(args[1]);
                return emit(op,a,b,width);
            };
            switch (m.Operation(v)) {
            case Op::OpLoad:
                for (auto it=constant_ranges.rbegin(); it!=constant_ranges.rend(); ++it) {
                    if (it->load!=v || it->key==Value::None) continue;
                    if (anchor==Value::None) anchor=it->key;
                    return emit(H::Uniform,0,0,it->key);
                }
                break;
            case Op::OpBitcast: case Op::OpCopyObject: return rec(args[0]);
            case Op::OpUConvert: return emit(H::Low,rec(args[0]));
            case Op::OpSConvert: return emit(width==32 ? H::Low : H::Extend,rec(args[0]));
            case Op::OpCompositeConstruct:
                if (args.size()==2) return binary(H::Pair);
                break;
            case Op::OpCompositeExtract:
                if (args[1]<=1) return emit(args[1] ? H::High : H::Low,rec(args[0]));
                break;
            case Op::OpGroupNonUniformBroadcastFirst:
            case Op::OpGroupNonUniformShuffle:
                return args.size() >= 2 ? rec(args[1]) : (valid = false, 0u);
            case Op::OpIAdd: return binary(H::Add);
            case Op::OpISub: return binary(H::Sub);
            case Op::OpIMul: return binary(H::Mul);
            case Op::OpBitwiseAnd: case Op::OpLogicalAnd: return binary(H::And);
            case Op::OpBitwiseOr: case Op::OpLogicalOr: return binary(H::Or);
            case Op::OpBitwiseXor: case Op::OpLogicalNotEqual: return binary(H::Xor);
            case Op::OpShiftLeftLogical: return binary(H::Shl);
            case Op::OpShiftRightLogical: return binary(H::Shr);
            case Op::OpLogicalNot: return emit(H::Equal,rec(args[0]),0,32u);
            case Op::OpULessThan: return binary(H::Less);
            case Op::OpUGreaterThan: return emit(H::Less,rec(args[1]),rec(args[0]),width);
            case Op::OpULessThanEqual:
                return emit(H::Equal,emit(H::Less,rec(args[1]),rec(args[0]),width),0,32u);
            case Op::OpUGreaterThanEqual:
                return emit(H::Equal,emit(H::Less,rec(args[0]),rec(args[1]),width),0,32u);
            case Op::OpSLessThan: {
                const auto sign = emit(H::Literal,0,0,0x80000000u);
                return emit(H::Less,emit(H::Xor,rec(args[0]),sign,32u),
                            emit(H::Xor,rec(args[1]),sign,32u),32u);
            }
            case Op::OpSGreaterThan: {
                const auto sign = emit(H::Literal,0,0,0x80000000u);
                return emit(H::Less,emit(H::Xor,rec(args[1]),sign,32u),
                            emit(H::Xor,rec(args[0]),sign,32u),32u);
            }
            case Op::OpSLessThanEqual: {
                const auto sign = emit(H::Literal,0,0,0x80000000u);
                const auto gt = emit(H::Less,emit(H::Xor,rec(args[1]),sign,32u),
                                     emit(H::Xor,rec(args[0]),sign,32u),32u);
                return emit(H::Equal,gt,0,32u);
            }
            case Op::OpSGreaterThanEqual: {
                const auto sign = emit(H::Literal,0,0,0x80000000u);
                const auto lt = emit(H::Less,emit(H::Xor,rec(args[0]),sign,32u),
                                     emit(H::Xor,rec(args[1]),sign,32u),32u);
                return emit(H::Equal,lt,0,32u);
            }
            case Op::OpIEqual: case Op::OpLogicalEqual: return binary(H::Equal);
            case Op::OpINotEqual:
                return emit(H::Equal,emit(H::Equal,rec(args[0]),rec(args[1]),width),0,32u);
            case Op::OpSelect: {
                const auto test=rec(args[0]), x=rec(args[1]), y=rec(args[2]);
                return emit(H::Select,test,x,width,y);
            }
            case Op::OpPhi: {
                if (m.Open(v)) { valid=false; return 0; }
                for (auto it = select_phis_.rbegin(); it != select_phis_.rend(); ++it) {
                    if (it->phi == v) {
                        const auto pairs = m.Inputs(v);
                        if (pairs.size() == 4) {
                            Id v_true = 0, v_false = 0;
                            if (pairs[1] == it->rhs_lbl && pairs[3] == it->lhs_lbl) {
                                v_true = pairs[0];
                                v_false = pairs[2];
                            } else if (pairs[3] == it->rhs_lbl && pairs[1] == it->lhs_lbl) {
                                v_true = pairs[2];
                                v_false = pairs[0];
                            }
                            if (v_true && v_false) {
                                const auto xt = rec(v_true);
                                if (!valid) return 0;
                                const auto xf = rec(v_false);
                                if (!valid) return 0;
                                if (xt == xf) return xt;
                                const auto cond = rec(it->cond);
                                return emit(H::Select, cond, xt, width, xf);
                            }
                        }
                        break;
                    }
                }
                // Ignore loop back edges only after proving that all
                // incoming values outside this phi set are equivalent.
                std::array<Id,kNodes> work;
                work[0]=v;
                unsigned count=1;
                uint32_t value=UINT32_MAX;
                for (unsigned j=0; j<count; ++j) {
                    if (m.Open(work[j])) { valid=false; return 0; }
                    const auto pairs = m.Inputs(work[j]);
                    for (size_t p=0; p<pairs.size(); p+=2) {
                        const Id x=pairs[p];
                        if (m.Operation(x)!=Op::OpPhi) {
                            const auto result=rec(x);
                            if (value!=UINT32_MAX && value!=result) { valid=false; return 0; }
                            value=result;
                        } else if (std::find(work.begin(),work.begin()+count,x)==work.begin()+count) {
                            if (count==work.size()) { valid=false; return 0; }
                            work[count++]=x;
                        }
                    }
                }
                if (value==UINT32_MAX) { valid=false; return 0; }
                return value;
            }
            default: break;
            }
            valid=false;
            return 0;
        };
        const auto ref = node();
        seen[ref]=v;
        return ref;
    };
    const auto result=build(build,target,0);
    if (!valid || !result || anchor==Value::None) return UINT32_MAX;
    if (result != plan.size()/2) {
        // The evaluator returns the last node, even after subexpression folding.
        if (plan.size() >= 2*kNodes+1) return UINT32_MAX;
        plan.push_back(Word(H::Low) | (result<<8));
        plan.push_back(0);
    }
    for (uint32_t i=0; i<out.handle_programs.size(); ++i) if (out.handle_programs[i]==plan) return i;
    out.handle_programs.push_back(std::move(plan));
    return Word(out.handle_programs.size()-1);
}

} // namespace mariachii::shader::native
