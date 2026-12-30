// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "shader/native/translate.h"

namespace mariachii::shader::native {

void Translation::PairedFloat() {
    const unsigned op = ins.Alu();
    const bool compare = op == 0x033 || op == 0x034;
    if ((compare && ins.Bit<65>()) || (!compare && op != 0x040 && ins.Bit<85>())) {
        Reject("alternate narrow arithmetic"); return;
    }
    if (op == 0x040 && (ins.Bit<81>() || ins.Bit<82>() || ins.Bit<85>())) {
        Reject("special narrow min/max"); return;
    }
    const auto lane = [&](unsigned n, bool high) {
        const bool src0 = n == 0;
        const bool src2 = !src0 && ((n == 1) == ins.Reversed());
        const bool immediate = !src0 && !src2 && (ins.Form() == 4 || ins.Form() == 2);
        const auto swz = src0 ? ins.U<74,2>() : src2 ? ins.U<81,2>() :
                         immediate ? 0u : ins.U<60,2>();
        const auto bits = Source(n).id;
        const bool h0_nh1 = (op == 0x031) && n == 1 && ins.Bit<86>();
        const bool take_high = h0_nh1 ? !high : (swz == 3 || (!swz && high));
        Id value = swz == 1 ? ToF(bits) : HalfWord(bits,take_high);
        if (h0_nh1 && !high) value = m.Unary(Op::OpFNegate,value);
        const bool abs = src0 ? ins.Bit<73>() : src2 ? ins.Bit<83>() : (!immediate && ins.Bit<62>());
        const bool neg = src0 ? ins.Bit<72>() : src2 ? ins.Bit<84>() : (!immediate && ins.Bit<63>());
        if (abs) value = m.Ext(m.F32,GLSLstd450FAbs,value);
        if (neg) value = m.Unary(Op::OpFNegate,value);
        if (ins.Bit<80>()) {
            const Id tiny = m.Compare(Op::OpULessThan,And(ToU(value),K(0x7fffffff)),
                                      K(swz == 1 ? 0x00800000 : 0x38800000));
            value = ToF(m.Select(tiny,And(ToU(value),K(0x80000000)),ToU(value)));
        }
        return value;
    };
    const bool scalar = !compare && ins.Bit<78>();
    const bool fma = op == 0x031;
    const auto pred = Predicate(ins.U<87,4>());
    const unsigned b_idx = !fma && ins.Reversed() ? 2u : 1u;
    const auto op_swz = [&](unsigned n) -> unsigned {
        const bool src0 = n == 0;
        const bool src2 = !src0 && ((n == 1) == ins.Reversed());
        const bool immediate = !src0 && !src2 && (ins.Form() == 4 || ins.Form() == 2);
        return src0 ? ins.U<74,2>() : src2 ? ins.U<81,2>() : immediate ? 0u : ins.U<60,2>();
    };
    const bool native_v2h = !compare && !scalar && !ins.Bit<80>() &&
                            !((fma || op == 0x032) && ins.Bit<76>()) &&
                            !(fma && ins.Bit<86>()) &&
                            op_swz(0) != 1u && op_swz(b_idx) != 1u && (!fma || op_swz(2) != 1u);
    if (native_v2h) {
        uses_f16 = true;
        const Id v2h = m.Vector(m.F16(),2);
        const auto vec = [&](unsigned n) -> Id {
            const bool src0 = n == 0;
            const bool src2 = !src0 && ((n == 1) == ins.Reversed());
            const bool immediate = !src0 && !src2 && (ins.Form() == 4 || ins.Form() == 2);
            const unsigned swz = op_swz(n);
            Id v = m.Cast(v2h,Source(n).id);
            if (swz == 2u) v = m.Shuffle2(v2h,v,v,0u,0u);
            else if (swz == 3u) v = m.Shuffle2(v2h,v,v,1u,1u);
            const bool abs = src0 ? ins.Bit<73>() : src2 ? ins.Bit<83>() : (!immediate && ins.Bit<62>());
            const bool neg = src0 ? ins.Bit<72>() : src2 ? ins.Bit<84>() : (!immediate && ins.Bit<63>());
            if (abs) v = m.Ext(v2h,GLSLstd450FAbs,v);
            if (neg) v = m.Unary(Op::OpFNegate,v);
            return v;
        };
        const Id a = vec(0), b = vec(b_idx);
        Id x;
        if (op == 0x040) {
            const Id lo = pred == m.False ? a : m.Ext(v2h,GLSLstd450NMin,a,b);
            const Id hi = pred == m.True ? b : m.Ext(v2h,GLSLstd450NMax,a,b);
            x = m.Select(pred,lo,hi);
        } else if (fma) {
            x = m.Precise(m.Ext(v2h,GLSLstd450Fma,a,b,vec(2)));
        } else {
            x = m.Precise(m.Binary(op == 0x030 ? Op::OpFAdd : Op::OpFMul,a,b));
        }
        if (ins.Bit<77>()) {
            const Id h0 = m.HalfVec2(0x0000u,0x0000u);
            const Id h1 = m.HalfVec2(0x3c00u,0x3c00u);
            const Id nan = m.Expr(m.Vector(m.Bool,2),Op::OpIsNan,x);
            x = m.Select(nan,h0,m.Ext(v2h,GLSLstd450FClamp,x,h0,h1));
        }
        if (ins.Bit<79>()) {
            const Id h0 = m.HalfVec2(0x0000u,0x0000u);
            const Id lt0 = m.Expr(m.Vector(m.Bool,2),Op::OpFOrdLessThan,x,h0);
            x = m.Select(pred,m.Select(lt0,h0,x),x);
        }
        Dest(ToU(x));
        return;
    }
    Id pair[2]{};
    const bool exact_sub = !ins.Bit<80>() && hw_ftz_f32_;
    for (unsigned i = 0; i < (scalar ? 1u : 2u); ++i) {
        Id a = lane(0,i != 0);
        Id b = lane(!fma && ins.Reversed() ? 2 : 1,i != 0);
        if (compare) {
            pair[i] = Ordered(a,b,ins.U<76,4>(),/*preserve_subnormal=*/!ins.Bit<80>());
            continue;
        }
        if ((fma || op == 0x032) && ins.Bit<76>()) {
            const Id any_zero = Combine(Ordered(a,m.Real(0),2),1,Ordered(b,m.Real(0),2));
            a = m.Select(any_zero,m.Real(0),a);
            b = m.Select(any_zero,m.Real(0),b);
        }
        Id x;
        if (op == 0x040) {
            if (exact_sub) {
                const Id ab = ToU(a), bb = ToU(b);
                auto order_key = [&](Id u) {
                    return m.Select(m.Compare(Op::OpSLessThan,ToI(u),ToI(zero)),Not(u),Or(u,K(0x80000000u)));
                };
                const Id a_nan = m.Compare(Op::OpUGreaterThan,And(ab,K(0x7fffffffu)),K(0x7f800000u));
                const Id b_nan = m.Compare(Op::OpUGreaterThan,And(bb,K(0x7fffffffu)),K(0x7f800000u));
                const Id a_lt_b = m.Compare(Op::OpULessThan,order_key(ab),order_key(bb));
                const Id lo = m.Select(a_lt_b,ab,bb);
                const Id hi = m.Select(a_lt_b,bb,ab);
                const Id ord = m.Select(pred,lo,hi);
                x = ToF(m.Select(a_nan,bb,m.Select(b_nan,ab,ord)));
            } else {
                x = m.Select(pred,m.Ext(m.F32,GLSLstd450NMin,a,b),m.Ext(m.F32,GLSLstd450NMax,a,b));
            }
        } else if (!scalar && ins.U<74,2>() != 1 && (ins.Form() == 2 || ins.Form() == 4 ||
                   ins.U<60,2>() != 1) && (!fma || ins.U<81,2>() != 1)) {
            const auto half = [&](Id v) { return m.Expr(m.F16(),Op::OpFConvert,v); };
            const Id h0 = half(a), h1 = half(b);
            const Id h = fma ? m.Ext(m.F16(),GLSLstd450Fma,h0,h1,half(lane(2,i != 0))) :
                              m.Binary(op == 0x030 ? Op::OpFAdd : Op::OpFMul,h0,h1);
            x = m.Expr(m.F32,Op::OpFConvert,m.Precise(h));
        } else if (exact_sub) {
            const Id a64 = F32BitsToF64Exact(ToU(a));
            const Id b64 = F32BitsToF64Exact(ToU(b));
            const Id r64 = fma ? m.Precise(m.Ext(m.F64(),GLSLstd450Fma,a64,b64,
                                                 F32BitsToF64Exact(ToU(lane(2,i != 0)))))
                               : m.Precise(m.Binary(op == 0x030 ? Op::OpFAdd : Op::OpFMul,a64,b64));
            x = ToF(F64ToF32BitsExact(r64));
        } else if (fma) x = m.Precise(m.Ext(m.F32,GLSLstd450Fma,a,b,lane(2,i != 0)));
        else x = m.Precise(m.Binary(op == 0x030 ? Op::OpFAdd : Op::OpFMul,a,b));
        if (ins.Bit<77>()) {
            if (exact_sub) {
                const Id xb = ToU(x);
                const Id clamped = m.Ext(m.U32,GLSLstd450UMin,xb,K(0x3f800000u));
                x = ToF(m.Select(m.Compare(Op::OpUGreaterThan,xb,K(0x7f800000u)),zero,clamped));
            } else {
                x = ClampUnit(x);
            }
        }
        if (ins.Bit<79>()) {
            const Id clamped = m.Select(Ordered(x,m.Real(0),1,/*preserve_subnormal=*/!ins.Bit<80>()),m.Real(0),x);
            x = m.Select(pred,clamped,x);
        }
        pair[i] = x;
    }
    if (compare) {
        const auto fn = ins.U<69,2>();
        if (op == 0x033) {
            const unsigned mask = ins.Bit<71>() ? 0x3c00 : 0xffff;
            const Id a = m.Select(Combine(pair[0],fn,pred),K(mask),zero);
            const Id b = m.Select(Combine(pair[1],fn,pred),K(mask<<16),zero);
            Dest(Or(a,b));
        } else {
            if (ins.Bit<71>()) {
                pair[0] = Combine(pair[0],0,pair[1]);
                pair[1] = Inv(pair[0]);
            }
            SetPredicate(ins.U<81,3>(),Combine(pair[0],fn,pred));
            SetPredicate(ins.U<84,3>(),Combine(pair[1],fn,pred));
        }
    } else if (scalar) Dest(ToU(ins.Bit<80>() ? Flush(pair[0]) : pair[0]));
    else {
        Id packed = PackHalf(pair[0],pair[1],0);
        if (ins.Bit<80>()) {
            const auto mask = [&](unsigned n) {
                return m.Select(Test(And(packed,K(0x7c00u<<n))),K(0xffffu<<n),K(0x8000u<<n));
            };
            packed = And(packed,Or(mask(0),mask(16)));
        }
        Dest(packed);
    }
}

} // namespace mariachii::shader::native
