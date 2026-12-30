// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "shader/native/translate.h"

#include <algorithm>
#include <cstring>
#include <utility>

namespace mariachii::shader::native {

void Translation::IntCompare() {
    const bool sign = ins.Bit<73>();
    const unsigned cmp = ins.U<76,3>();
    const Id a = A().id, b = B().id;
    const auto eq = m.Compare(Op::OpIEqual,a,b);
    const auto lt = sign ? m.Compare(Op::OpSLessThan,ToI(a),ToI(b)) : m.Compare(Op::OpULessThan,a,b);
    const auto gt = sign ? m.Compare(Op::OpSGreaterThan,ToI(a),ToI(b)) : m.Compare(Op::OpUGreaterThan,a,b);
    const Id choices[]{m.False,lt,eq,Inv(gt),gt,Inv(eq),Inv(lt),m.True};
    const Id test = ins.Bit<72>() ? m.Select(eq,Predicate(ins.U<68,4>(),uniform),choices[cmp]) : choices[cmp];
    const Id condition = Predicate(ins.U<87,4>(),uniform);
    const auto combine = ins.U<74,2>();
    SetPredicate(ins.U<81,3>(),Combine(test,combine,condition));
    SetPredicate(ins.U<84,3>(),Combine(Inv(test),combine,condition));
}

unsigned Translation::PointerRank(uint32_t source, unsigned depth) const {
    if (source == Value::None || depth >= 16) return 0;
    if (source & Choice) {
        const auto& branch = base_choices[source & ~Choice];
        const unsigned r_yes = PointerRank(branch.yes, depth + 1);
        const unsigned r_no = PointerRank(branch.no, depth + 1);
        const unsigned hi = std::max(r_yes, r_no);
        if (r_yes >= 2u && r_no >= 2u && hi <= 5u) return 6u;
        return hi;
    }
    if (source & Indirect) {
        const uint32_t idx = source & ~(Indirect | Packed);
        if (idx < indirect.size() && indirect[idx].tentative) return 1u;
        return (source & Packed) ? 7u : 8u;
    }
    if (source & FixedVa) return 8u;
    if (source & Table) return 1u;
    if (source & Packed) return 1u;
    if (source & CbufTablePtr) return 0u;
    const uint32_t bank = source >> 16;
    const uint32_t offset = source & 65535u;
    for (const auto& res : bindings) {
        if (res.spec.type == 1 && res.spec.cbuf_index == bank &&
            res.spec.cbuf_offset == offset && res.spec.indirect_offset == UINT32_MAX) {
            return 5u;
        }
    }
    if (std::find(wide_cbuf_bases_.begin(), wide_cbuf_bases_.end(), source) != wide_cbuf_bases_.end())
        return 5u;
    return (offset & 7u) == 0u ? 3u : 2u;
}

void Translation::Add3() {
    const bool extended = ins.Bit<74>();
    const Value raw_a = Source(0), raw_b = Source(1), raw_c = Source(2);
    const bool neg_a = Negative(0), neg_b = Negative(1), neg_c = Negative(2);
    const auto apply_mod = [&](const Value& v, bool neg) -> Value {
        if (!neg) return v;
        return {extended ? Not(v.id) : Neg(v.id)};
    };
    const Value a = apply_mod(raw_a, neg_a);
    const Value b = apply_mod(raw_b, neg_b);
    const Value c = apply_mod(raw_c, neg_c);
    const Id c0 = extended ? Predicate(ins.U<87,4>(),uniform) : m.False;
    const Id c1 = extended ? Predicate(ins.U<77,4>(),uniform) : m.False;
    const unsigned p0 = ins.U<81,3>(), p1 = ins.U<84,3>();
    Id total;
    if (p0 == 7u && p1 == 7u) {
        const Id first = Plus(Plus(a.id,b.id),Flag(c0));
        total = Plus(Plus(first,c.id),Flag(c1));
    } else {
        // SM86 IADD3: each negated input contributes u64(~x) + 1 = u64(u32(-x)) + (x == 0 ? 2^32 : 0).
        // Carry outputs are overflow[0] = (sum64 >= 2^32) and overflow[1] = (sum64 >= 2*2^32).
        Id carry_cnt = (!extended && neg_a) ? Flag(m.Compare(Op::OpIEqual,raw_a.id,zero)) : zero;
        const Id s1 = Plus(a.id,b.id);
        carry_cnt = Plus(carry_cnt,Flag(m.Compare(Op::OpULessThan,s1,a.id)));
        Id cur = s1;
        if (extended) {
            const Id s1c = Plus(s1,Flag(c0));
            carry_cnt = Plus(carry_cnt,Flag(m.Compare(Op::OpULessThan,s1c,s1)));
            cur = s1c;
        } else if (neg_b) {
            carry_cnt = Plus(carry_cnt,Flag(m.Compare(Op::OpIEqual,raw_b.id,zero)));
        }
        const Id s2 = Plus(cur,c.id);
        carry_cnt = Plus(carry_cnt,Flag(m.Compare(Op::OpULessThan,s2,cur)));
        total = s2;
        if (extended) {
            const Id s2c = Plus(s2,Flag(c1));
            carry_cnt = Plus(carry_cnt,Flag(m.Compare(Op::OpULessThan,s2c,s2)));
            total = s2c;
        } else if (neg_c) {
            carry_cnt = Plus(carry_cnt,Flag(m.Compare(Op::OpIEqual,raw_c.id,zero)));
        }
        if (p0 != 7u) SetPredicate(p0,m.Compare(Op::OpUGreaterThanEqual,carry_cnt,one));
        if (p1 != 7u) SetPredicate(p1,m.Compare(Op::OpUGreaterThanEqual,carry_cnt,K(2)));
    }
    const unsigned ra = a.Tagged() ? PointerRank(a.source) : 0u;
    const unsigned rb = b.Tagged() ? PointerRank(b.source) : 0u;
    const unsigned rc = c.Tagged() ? PointerRank(c.source) : 0u;
    auto is_parent_rel = [&](uint32_t ind_src, uint32_t other_src) {
        if (ind_src == Value::None || other_src == Value::None) return false;
        if (!(ind_src & Indirect) || (ind_src & (Choice | FixedVa | Packed | Table | CbufTablePtr))) return false;
        if (other_src & (Indirect | Choice | Table | Packed | CbufTablePtr)) return false;
        const uint32_t idx = ind_src & ~Indirect;
        return idx < indirect.size() && indirect[idx].parent == other_src;
    };
    const unsigned eff_ra = (is_parent_rel(a.source, b.source) || is_parent_rel(a.source, c.source)) ? 0u : ra;
    const unsigned eff_rb = (is_parent_rel(b.source, a.source) || is_parent_rel(b.source, c.source)) ? 0u : rb;
    const unsigned eff_rc = (is_parent_rel(c.source, a.source) || is_parent_rel(c.source, b.source)) ? 0u : rc;
    uint32_t src = Value::None;
    if (!extended && a.id == zero && b.id == zero) src = c.source;
    else if (!extended && a.id == zero && c.id == zero) src = b.source;
    else if (!extended && b.id == zero && c.id == zero) src = a.source;
    else if (eff_ra > 0u || eff_rb > 0u || eff_rc > 0u)
        src = (eff_ra >= eff_rb && eff_ra >= eff_rc) ? a.source : (eff_rb >= eff_rc) ? b.source : c.source;
    Dest({total,extended ? Value::None : src});
}

void Translation::Lea() {
    const bool x = ins.Bit<74>();
    const auto a = A();
    const Value raw_b = Source(1);
    const bool neg_term = ins.Bit<72>(), neg_b = Negative(1);
    const Value b = neg_b ? Value{x ? Not(raw_b.id) : Neg(raw_b.id)} : raw_b;
    const unsigned shift = ins.U<75,5>();
    Id raw_term = a.id;
    if (ins.Bit<80>()) {
        const Id next = C().id;
        raw_term = shift ? Or(Shr(raw_term,K(32-shift)),Shl(next,K(shift))) : next;
    } else if (shift) raw_term = Shl(raw_term,K(shift));
    const Id term = neg_term ? (x ? Not(raw_term) : Neg(raw_term)) : raw_term;
    const Id carry = x ? Predicate(ins.U<87,4>(),uniform) : m.False;
    const Id sum = Plus(Plus(term,b.id),Flag(carry));
    const auto pred = ins.U<81,3>();
    if (pred != 7) {
        Id ovf = m.Compare(Op::OpULessThan,sum,term);
        if (x) {
            ovf = Combine(ovf,1,Combine(carry,0,m.Compare(Op::OpIEqual,sum,term)));
        } else {
            if (neg_term) ovf = Combine(ovf,1,m.Compare(Op::OpIEqual,raw_term,zero));
            if (neg_b) ovf = Combine(ovf,1,m.Compare(Op::OpIEqual,raw_b.id,zero));
        }
        SetPredicate(pred,ovf);
    }
    uint32_t src = (b.Tagged() && PointerRank(b.source) > 0u) ? b.source : Value::None;
    if (!x && !ins.Bit<80>() && !ins.Bit<72>() && a.Tagged()) {
        const unsigned rb = b.Tagged() ? PointerRank(b.source) : 0u;
        if (shift == 0u) {
            const unsigned ra = PointerRank(a.source);
            if (ra > rb) src = a.source;
        } else if (shift == 4u && !(a.source & Indirect)) {
            const uint32_t packed = PackedBase(a.source);
            if (packed != Value::None && PointerRank(packed) > rb) src = packed;
        }
    }
    Dest({sum,src});
}

void Translation::Mad() {
    const bool wide = (ins.Alu() & 0x7f) == 0x25;
    const bool high = (ins.Alu() & 0x7f) == 0x27;
    const bool sign = ins.Bit<73>(), x = ins.Bit<74>();
    const auto a = A(), b = B();
    const Value raw_c = Source(2);
    const bool neg_c = Negative(2);
    const Value c = neg_c ? Value{x ? Not(raw_c.id) : Neg(raw_c.id)} : raw_c;
    const Id carry = x ? Flag(Predicate(ins.U<87,4>(),uniform)) : zero;
    const auto p = ins.U<81,3>();
    // Multiplication by one often carries a pointer through a wide
    // address calculation. Retain its origin even if the additive bias
    // also came from a constant word.
    const unsigned ra = a.Tagged() ? PointerRank(a.source) : 0u;
    const unsigned rb = b.Tagged() ? PointerRank(b.source) : 0u;
    const unsigned rc = c.Tagged() ? PointerRank(c.source) : 0u;
    const bool pure_move = (a.id == zero || b.id == zero) && !x && !high;
    auto base = pure_move ? c.source :
                (a.id == one && rb > 0u && (!rc || rb >= rc)) ? b.source :
                (b.id == one && ra > 0u && (!rc || ra >= rc)) ? a.source :
                (rc > 0u ? c.source : Value::None);
    if (!high && b.id==K(16) && a.Tagged() && !(a.source & Indirect)) {
        const uint32_t packed = PackedBase(a.source);
        if (packed != Value::None && PointerRank(packed) > rc) base = packed;
    }
    if (!wide && !high && p == 7) {
        Dest({Plus(Plus(Times(a.id,b.id),c.id),carry),base});
        return;
    }
    const auto widen = [&](Id id) {
        return sign ? m.Expr(m.S64(),Op::OpSConvert,ToI(id))
                    : m.Expr(m.U64(),Op::OpUConvert,id);
    };
    const auto product = m.Cast(m.U64(),Times(widen(a.id),widen(b.id)));
    Id hi = zero;
    if (wide || high) {
        if (!ins.Reversed()) hi = ins.C() == 255 ? zero : Read(ins.C()+1,uniform).id;
        else if (ins.Form() == 3) hi = Ubo(ins.Bank(),ins.Offset()+4).id;
        else if (ins.Form() == 7) hi = Read(ins.U<32,6>()+1,true).id;
        else if (sign) hi = m.Binary(Op::OpShiftRightArithmetic,c.id,K(31));
        if (neg_c) { Reject("negated wide addend"); return; }
    }
    if (wide && base == Value::None && m.Known(c.id) && m.Known(hi)) {
        const uint64_t va = uint64_t(m.Bits(c.id)) | (uint64_t(m.Bits(hi)) << 32);
        if (va >= 0x100000ull && (va >> 32) < 0x100u) base = FixedVaBase(va);
    }
    const bool zero_addend = (c.id == zero && hi == zero);
    const bool zero_carry = (carry == zero);
    Id term = 0;
    Id sum = product;
    if (!zero_addend) {
        term = Pair(c.id,hi);
        sum = Plus(sum,term);
    }
    if (!zero_carry) {
        sum = Plus(sum,m.Expr(m.U64(),Op::OpUConvert,carry));
    }
    if (p != 7) {
        Id flag = m.False;
        if (!zero_addend || !zero_carry || (!x && neg_c)) {
            if (wide || high) {
                if (!term) term = Pair(c.id,hi);
                flag = Combine(m.Compare(Op::OpULessThan,sum,term),1,
                               Combine(Test(carry),0,m.Compare(Op::OpIEqual,sum,term)));
            } else {
                const Id sum_lo = Half(sum,0);
                flag = m.Compare(Op::OpULessThan,sum_lo,c.id);
                if (x) flag = Combine(flag,1,Combine(Test(carry),0,m.Compare(Op::OpIEqual,sum_lo,c.id)));
                else if (neg_c) flag = Combine(flag,1,m.Compare(Op::OpIEqual,raw_c.id,zero));
            }
        }
        SetPredicate(p,flag);
    }
    if (high) {
        Dest(Half(sum,1));
        return;
    }
    Dest({Half(sum,0),base});
    if (wide) Write(ins.D()+1,{Half(sum,1)},uniform);
}

void Translation::Shift() {
    const bool right = ins.Bit<76>(), high = ins.Bit<80>(), wrap = ins.Bit<75>();
    const auto mode = ins.U<73,2>();
    const bool sign = (mode & 1) == 0;
    const bool wide = mode < 2;
    const Id lo = A().id, amount = B().id, hi = C().id;
    if (right && high && !sign && m.Known(amount)) {
        const unsigned n=m.Bits(amount)&(wrap ? (wide ? 63u : 31u) : UINT32_MAX);
        Dest(n<32 ? (n ? Shr(hi,K(n)) : hi) : zero);
        return;
    }
    if (!right && !high && m.Known(amount)) {
        const uint32_t n = m.Bits(amount) & (wrap ? (wide ? 63u : 31u) : UINT32_MAX);
        const auto value = n < 32 ? (n ? Shl(lo,K(n)) : lo) : zero;
        const auto src = A();
        if (n == 4 && src.Tagged() && !(src.source & Indirect))
            Dest({value,PackedBase(src.source)});
        else if (n == 0 && src.Tagged())
            Dest(src);
        else Dest(value);
        return;
    }
    if (!wide) {
        if (right) {
            if (high) {
                if (m.Known(amount)) {
                    const uint32_t n = m.Bits(amount) & (wrap ? 31u : UINT32_MAX);
                    if (n == 0) Dest(hi);
                    else if (n >= 32) Dest(sign ? m.Binary(Op::OpShiftRightArithmetic, hi, K(31)) : zero);
                    else Dest(sign ? m.Binary(Op::OpShiftRightArithmetic, hi, K(n)) : Shr(hi, K(n)));
                    return;
                }
                const Id sh32 = And(amount, K(31));
                const Id base = sign ? m.Binary(Op::OpShiftRightArithmetic, hi, sh32) : Shr(hi, sh32);
                if (wrap) {
                    Dest(base);
                } else {
                    const Id over = m.Compare(Op::OpUGreaterThanEqual, amount, K(32));
                    const Id fill = sign ? m.Binary(Op::OpShiftRightArithmetic, hi, K(31)) : zero;
                    Dest(m.Select(over, fill, base));
                }
                return;
            }
            // SM86 SHF.R.{U32,S32} (.LO): funnels the 64-bit pair {hi, lo} right by `amount`
            // (clamped to 32 or wrapped mod 32) and returns the low 32 bits.
            if (m.Known(amount)) {
                const uint32_t n = m.Bits(amount) & (wrap ? 31u : UINT32_MAX);
                if (n == 0) Dest(lo);
                else if (n >= 32) Dest(hi);
                else Dest(Or(Shr(lo, K(n)), Shl(hi, K(32u - n))));
                return;
            }
            const Id sh32 = And(amount, K(31));
            const Id inv = Minus(K(31), sh32);
            const Id base = Or(Shr(lo, sh32), Shl(Shl(hi, one), inv));
            if (wrap) Dest(base);
            else Dest(m.Select(m.Compare(Op::OpUGreaterThanEqual, amount, K(32)), hi, base));
            return;
        }
        if (!high) {
            const Id sh32 = And(amount, K(31));
            const Id base = Shl(lo, sh32);
            if (wrap) Dest(base);
            else Dest(m.Select(m.Compare(Op::OpUGreaterThanEqual, amount, K(32)), zero, base));
            return;
        }
        if (m.Known(amount)) {
            const uint32_t n = m.Bits(amount) & (wrap ? 31u : UINT32_MAX);
            if (n == 0) Dest(hi);
            else if (n >= 32) Dest(lo);
            else Dest(Or(Shl(hi, K(n)), Shr(lo, K(32u - n))));
            return;
        }
        const Id sh32 = And(amount, K(31));
        const Id inv = Minus(K(31), sh32);
        const Id base = Or(Shl(hi, sh32), Shr(Shr(lo, one), inv));
        if (wrap) Dest(base);
        else Dest(m.Select(m.Compare(Op::OpUGreaterThanEqual, amount, K(32)), lo, base));
        return;
    }
    const Id width = K(wide ? 64 : 32);
    const Id sh = wrap ? And(amount,K(wide ? 63 : 31)) :
                         m.Ext(m.U32,GLSLstd450UMin,amount,K(wide ? 63 : 32));
    auto bits = Pair(lo,hi);
    if (!wide && right && !high) {
        const Id upper = sign ? m.Binary(Op::OpShiftRightArithmetic,lo,K(31)) : zero;
        bits = Pair(lo,upper);
    }
    const Id shifted = right ? (sign ? m.Binary(Op::OpShiftRightArithmetic,m.Cast(m.S64(),bits),sh) :
                                Shr(bits,sh)) : Shl(bits,sh);
    Id value = Half(shifted,high ? 1 : 0);
    if (!wrap && wide) {
        const auto over = m.Compare(Op::OpUGreaterThanEqual,amount,width);
        const auto fill = right && sign ? m.Binary(Op::OpShiftRightArithmetic,hi,K(31)) : zero;
        value = m.Select(over,fill,value);
    }
    Dest(value);
}

void Translation::Logic() {
    const auto lut = ins.U<72,8>();
    const Value va = A(), vb = B(), vc = C();
    const Id a = va.id, b = vb.id, c = vc.id;
    auto pair = [&](unsigned table, Id x, Id y) {
        switch (table) {
        case 0: return zero;
        case 1: return Not(Or(x,y));
        case 2: return And(Not(x),y);
        case 3: return Not(x);
        case 4: return And(x,Not(y));
        case 5: return Not(y);
        case 6: return Xor(x,y);
        case 7: return Not(And(x,y));
        case 8: return And(x,y);
        case 9: return Not(Xor(x,y));
        case 10: return y;
        case 11: return Or(Not(x),y);
        case 12: return x;
        case 13: return Or(x,Not(y));
        case 14: return Or(x,y);
        default: return K(UINT32_MAX);
        }
    };
    Id result;
    if (((lut ^ (lut>>1)) & 0x55u) == 0) {
        result = pair((lut&1) | ((lut>>1)&2) | ((lut>>2)&4) | ((lut>>3)&8),a,b);
    } else {
        const Id lo = pair(lut&15,b,c), hi = pair(lut>>4,b,c);
        result = lo == hi ? lo : Xor(lo,And(a,Xor(lo,hi)));
    }
    if (ins.U<81,3>() != 7)
        SetPredicate(ins.U<81,3>(),Combine(Test(result),ins.Bit<80>() ? 0 : 1,Predicate(ins.U<87,4>(),uniform)));
    constexpr uint32_t kNonCbufTag = Indirect | Table | Packed | Choice | FixedVa | CbufTablePtr;
    if (lut == 0xfc && va.Tagged() && vb.Tagged() &&
        va.secondary == Value::None && vb.secondary == Value::None &&
        ((va.source | vb.source) & kNonCbufTag) == 0u) {
        auto tic = va, tsc = vb;
        auto read_cb = [&](Value v, uint32_t& out_word) -> bool {
            const auto* env = input_.env;
            if (!env) return false;
            unsigned bank = v.Bank(), offset = v.Offset();
            ResolveBank(bank, offset);
            const unsigned stage = Stage() == ProgramStage::Fragment ? 1u :
                                   Stage() == ProgramStage::Geometry ||
                                   (Stage() == ProgramStage::Mesh && io.link.mesh && io.link.mesh->has_task) ? 2u :
                                   Stage() == ProgramStage::TessControl ? 3u :
                                   Stage() == ProgramStage::TessEvaluation ? 4u : 0u;
            if (bank >= 18 || !env->cbuf_ptrs[stage][bank] ||
                offset + 4 > env->cbuf_sizes[stage][bank]) return false;
            std::memcpy(&out_word, env->cbuf_ptrs[stage][bank] + offset, 4);
            return true;
        };
        auto is_shifted_tsc = [&](Id id) {
            if (m.Operation(id) == Op::OpShiftLeftLogical) {
                const auto args = m.Inputs(id);
                return args.size() >= 2 && m.Known(args[1]) && m.Bits(args[1]) >= 20u;
            }
            if (m.Operation(id) == Op::OpBitwiseAnd) {
                const auto args = m.Inputs(id);
                for (Id arg : args) if (m.Known(arg) && (m.Bits(arg) & 0xfffffu) == 0u && m.Bits(arg) != 0u) return true;
            }
            return false;
        };
        bool swap_order = false;
        uint32_t wa = 0, wb = 0;
        if (is_shifted_tsc(va.id) && !is_shifted_tsc(vb.id)) {
            swap_order = true;
        } else if (!is_shifted_tsc(va.id) && is_shifted_tsc(vb.id)) {
            swap_order = false;
        } else if (read_cb(va, wa) && read_cb(vb, wb)) {
            const bool a_has_tic = (wa & 0xfffffu) != 0u, a_has_tsc = (wa >> 20) != 0u;
            const bool b_has_tic = (wb & 0xfffffu) != 0u, b_has_tsc = (wb >> 20) != 0u;
            if ((!a_has_tic && b_has_tic) || (a_has_tsc && !b_has_tsc && !(a_has_tic && !b_has_tic)))
                swap_order = true;
        } else if (va.Bank() > vb.Bank() || (va.Bank() == vb.Bank() && va.Offset() > vb.Offset())) {
            swap_order = true;
        }
        if (swap_order) std::swap(tic, tsc);
        Dest({result,tic.source,tsc.source});
    } else if (result == va.id) Dest(va);
    else if (result == vb.id) Dest(vb);
    else if (result == vc.id) Dest(vc);
    else {
        uint32_t preserved = Value::None;
        auto is_align_mask = [&](auto& self, Id id, int depth) -> bool {
            if (!id || depth > 4) return false;
            if (m.Known(id)) return (m.Bits(id) & 0xffff0000u) == 0xffff0000u;
            if (m.Operation(id) == Op::OpSelect) {
                const auto in = m.Inputs(id);
                if (in.size() == 3)
                    return self(self, in[1], depth + 1) || self(self, in[2], depth + 1);
            }
            return false;
        };
        if (lut == 0xc0 || lut == 0xa0 || lut == 0x88) {
            const Value& x1 = (lut == 0x88) ? vb : va;
            const Value& x2 = (lut == 0xc0) ? vb : vc;
            if (x1.Tagged() && !x2.Tagged() && is_align_mask(is_align_mask, x2.id, 0)) preserved = x1.source;
            else if (x2.Tagged() && !x1.Tagged() && is_align_mask(is_align_mask, x1.id, 0)) preserved = x2.source;
        } else if (lut == 0xfc || lut == 0xfa || lut == 0xee) {
            const Value& x1 = (lut == 0xee) ? vb : va;
            const Value& x2 = (lut == 0xfc) ? vb : vc;
            if (x1.Tagged() && !x2.Tagged() && x1.secondary == Value::None) preserved = x1.source;
            else if (x2.Tagged() && !x1.Tagged() && x2.secondary == Value::None) preserved = x2.source;
        }
        Dest({result, preserved});
    }
}

void Translation::Alu() {
    switch (ins.Alu()) {
    case 0x002: {
        const unsigned mask = ins.U<72,4>();
        if (mask == 15u) {
            Dest(Flexible());
        } else if (mask != 0u) {
            uint32_t bitmask = 0u;
            for (unsigned i = 0; i < 4u; ++i) {
                if (mask & (1u << i)) bitmask |= (0xffu << (i * 8u));
            }
            const Id prev = Read(ins.D()).id;
            const Id src = Flexible().id;
            Dest(Or(And(prev, K(~bitmask)), And(src, K(bitmask))));
        }
        break;
    }
    case 0x007: case 0x087: {
        const auto a = A(), b = B();
        const auto pred = Predicate(ins.U<87,4>(),uniform);
        Dest({m.Select(pred,a.id,b.id),SelectBase(pred,a,b)});
        break;
    }
    case 0x003: case 0x004: {
        const unsigned shift = 8*ins.U<76,2>();
        const auto mask = B().id;
        if (ins.Alu() == 3) {
            Id bits = zero;
            for (unsigned i = 0; i < 8; ++i)
                bits = Or(bits,m.Select(Predicate(i),K(1u<<i),zero));
            const Id field = Shl(And(mask,K(255)),K(shift));
            Dest(Or(And(A().id,Not(field)),And(Shl(bits,K(shift)),field)));
        } else {
            const Id raw_a = A().id;
            const Id value = Shr(raw_a, K(shift));
            auto bit_is_zero = [&](auto& self, Id x, unsigned bit, int depth) -> bool {
                if (!x || depth > 12) return false;
                const uint32_t bmask = 1u << bit;
                if (m.Known(x)) return (m.Bits(x) & bmask) == 0u;
                const Op op = m.Operation(x);
                const auto in = m.Inputs(x);
                if (op == Op::OpBitwiseAnd && in.size() == 2) {
                    if (m.Known(in[0]) && (m.Bits(in[0]) & bmask) == 0u) return true;
                    if (m.Known(in[1]) && (m.Bits(in[1]) & bmask) == 0u) return true;
                    return self(self, in[0], bit, depth + 1) || self(self, in[1], bit, depth + 1);
                }
                if (op == Op::OpBitwiseOr && in.size() == 2) {
                    return self(self, in[0], bit, depth + 1) && self(self, in[1], bit, depth + 1);
                }
                if (op == Op::OpShiftLeftLogical && in.size() == 2 && m.Known(in[1])) {
                    const uint32_t s = m.Bits(in[1]);
                    return s >= 32u || bit < s || self(self, in[0], bit - s, depth + 1);
                }
                if (op == Op::OpSelect && in.size() == 3) {
                    return self(self, in[1], bit, depth + 1) && self(self, in[2], bit, depth + 1);
                }
                return false;
            };
            auto extract_p2r_bit = [&](auto& self, Id x, unsigned bit, int depth) -> Id {
                if (!x || bit >= 32u || depth > 12) return 0;
                const uint32_t bmask = 1u << bit;
                const Op op = m.Operation(x);
                const auto in = m.Inputs(x);
                if (op == Op::OpBitwiseOr && in.size() == 2) {
                    if (bit_is_zero(bit_is_zero, in[1], bit, 0))
                        return self(self, in[0], bit, depth + 1);
                    if (bit_is_zero(bit_is_zero, in[0], bit, 0))
                        return self(self, in[1], bit, depth + 1);
                    return 0;
                }
                if (op == Op::OpBitwiseAnd && in.size() == 2) {
                    if (m.Known(in[1]) && (m.Bits(in[1]) & bmask) != 0u)
                        return self(self, in[0], bit, depth + 1);
                    if (m.Known(in[0]) && (m.Bits(in[0]) & bmask) != 0u)
                        return self(self, in[1], bit, depth + 1);
                    return 0;
                }
                if (op == Op::OpShiftLeftLogical && in.size() == 2 && m.Known(in[1])) {
                    const uint32_t s = m.Bits(in[1]);
                    return (s <= bit) ? self(self, in[0], bit - s, depth + 1) : 0;
                }
                if (op == Op::OpSelect && in.size() == 3 && m.Known(in[1]) && m.Known(in[2])) {
                    const bool t1 = (m.Bits(in[1]) & bmask) != 0u;
                    const bool t2 = (m.Bits(in[2]) & bmask) != 0u;
                    if (t1 && !t2) return in[0];
                    if (!t1 && t2) return Inv(in[0]);
                }
                return 0;
            };
            for (unsigned i = 0; i < 7; ++i) {
                const Id bit = K(1u<<i);
                const Id recovered = extract_p2r_bit(extract_p2r_bit, raw_a, shift + i, 0);
                const Id bit_pred = recovered ? recovered : Test(And(value, bit));
                if (m.Known(mask)) {
                    if (m.Bits(mask) & (1u << i)) SetPredicate(i, bit_pred);
                } else {
                    SetPredicate(i, m.Select(Test(And(mask, bit)), bit_pred, Predicate(i)));
                }
            }
        }
        break;
    }
    case 0x008: {
        Id a = Floating(0), b = Floating(1);
        if (ins.Bit<80>()) {
            auto sw_flush = [&](Id v) -> Id {
                if (!hw_ftz_f32_) return Flush(v);
                if (m.Flushed(v) == v) return v;
                const Id bits = ToU(v);
                const Id tiny = m.Compare(Op::OpULessThan,And(bits,K(0x7fffffff)),K(0x00800000));
                return ToF(m.Select(tiny,And(bits,K(0x80000000u)),bits));
            };
            a = sw_flush(a);
            b = sw_flush(b);
        }
        Dest(ToU(m.Select(Predicate(ins.U<87,4>()),a,b)));
        break;
    }
    case 0x00c: case 0x08c: IntCompare(); break;
    case 0x010: case 0x090: Add3(); break;
    case 0x011: case 0x091: Lea(); break;
    case 0x012: case 0x092: Logic(); break;
    case 0x013: {
        // Use sign * x (mod 2^32) so every int32_t including INT_MIN is exact
        // while avoiding SAbs/select-negate patterns that hang on Ampere drivers.
        const Id u = B().id;
        const Id sign = m.Select(m.Compare(Op::OpSLessThan,ToI(u),ToI(zero)),K(UINT32_MAX),one);
        Dest(Times(sign,u));
        break;
    }
    case 0x016: case 0x096: Permute(); break;
    case 0x01a: case 0x09a: {
        const Id count = ins.Bit<75>() ? And(B().id,K(31)) : m.Ext(m.U32,GLSLstd450UMin,B().id,K(32));
        Dest(m.Expr(m.U32,ins.Bit<73>() ? Op::OpBitFieldSExtract : Op::OpBitFieldUExtract,A().id,zero,count));
        break;
    }
    case 0x01b: case 0x09b: {
        const bool wrap = ins.Bit<75>();
        const Id width = wrap ? And(B().id,K(31)) : m.Ext(m.U32,GLSLstd450UMin,B().id,K(32));
        const Id mask = m.Expr(m.U32,Op::OpBitFieldUExtract,K(UINT32_MAX),zero,width);
        const Id pos = A().id;
        const Id shifted = Shl(mask,And(pos,K(31)));
        Dest(wrap ? shifted : m.Select(m.Compare(Op::OpULessThan,pos,K(32)),shifted,zero));
        break;
    }
    case 0x017: {
        const bool sign = ins.Bit<73>();
        Id x = A().id, y = B().id;
        if (sign) { x = ToI(x); y = ToI(y); }
        const Id below = m.Compare(sign ? Op::OpSLessThan : Op::OpULessThan,x,y);
        const Id pick = m.Compare(Op::OpLogicalEqual,Predicate(ins.U<87,4>(),uniform),below);
        Dest(ToU(m.Select(pick,x,y)));
        break;
    }
    case 0x019: case 0x099: Shift(); break;
    case 0x026: {
        const Id a = A().id, b = B().id;
        Id sum = C().id;
        const bool sign_a = ins.Bit<73>();
        const bool sign_b = ins.Bit<74>();
        if (ins.Bit<76>()) {
            // SM86 IDP.2A.{LO,HI}: two 16-bit elements of A * two 8-bit elements of B
            // (.LO = B[15:0] bytes 0..1, .HI = B[31:16] bytes 2..3) + C.
            const unsigned b_base = ins.Bit<77>() ? 16u : 0u;
            for (unsigned i = 0; i < 2; ++i) {
                const Id ea = m.Expr(m.U32, sign_a ? Op::OpBitFieldSExtract : Op::OpBitFieldUExtract,
                                     a, K(16u * i), K(16u));
                const Id eb = m.Expr(m.U32, sign_b ? Op::OpBitFieldSExtract : Op::OpBitFieldUExtract,
                                     b, K(b_base + 8u * i), K(8u));
                sum = Plus(sum, Times(ea, eb));
            }
        } else {
            // SM86 IDP.4A: four 8-bit elements of A * four 8-bit elements of B + C.
            for (unsigned i = 0; i < 4; ++i) {
                const Id pos = K(8u * i);
                const auto byte = [&](Id x, bool sign) {
                    return m.Expr(m.U32, sign ? Op::OpBitFieldSExtract : Op::OpBitFieldUExtract, x, pos, K(8u));
                };
                sum = Plus(sum, Times(byte(a, sign_a), byte(b, sign_b)));
            }
        }
        Dest(sum);
        break;
    }
    case 0x024: case 0x0a4: case 0x025: case 0x0a5: case 0x027: Mad(); break;
    case 0x100: case 0x0bd: {
        const auto x = Integer(1,true).id;
        const auto v = ins.Bit<73>() ? m.Ext(m.S32,GLSLstd450FindSMsb,ToI(x)) :
                                        m.Ext(m.S32,GLSLstd450FindUMsb,x);
        const auto valid = m.Compare(Op::OpINotEqual,ToU(v),K(UINT32_MAX));
        SetPredicate(ins.U<81,3>(),valid);
        Dest(ins.Bit<74>() ? m.Select(valid,Minus(K(31),ToU(v)),K(UINT32_MAX)) : ToU(v));
        break;
    }
    case 0x028: case 0x029: case 0x02b: case 0x110: DoubleFloat(); break;
    case 0x030: case 0x031: case 0x032: case 0x033: case 0x034: case 0x040: PairedFloat(); break;
    case 0x101: case 0x0be: Dest(m.Unary(Op::OpBitReverse,B().id)); break;
    case 0x109: case 0x0bf: Dest(m.Unary(Op::OpBitCount,Integer(1,true).id)); break;
    case 0x009: case 0x00a: case 0x00b: case 0x020: case 0x021: case 0x023: case 0x108:
        Float(); break;
    case 0x045: case 0x104: case 0x105: case 0x106: case 0x107: case 0x03e:
    case 0x043: case 0x111: case 0x112: Convert(); break;
    default: Reject("instruction"); break;
    }
}

} // namespace mariachii::shader::native
