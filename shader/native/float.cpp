// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "shader/native/translate.h"

#include <cmath>

namespace mariachii::shader::native {

Id Translation::Flush(Id v) {
    if (hw_ftz_f32_) return v;
    // Keep the original sign, even when a subnormal becomes zero.
    if (m.Flushed(v) == v) return v;
    if (m.Known(v)) {
        const uint32_t bits = m.Bits(v);
        const uint32_t mag = bits & 0x7fffffffu;
        return (mag == 0u || mag >= 0x00800000u) ? v : m.Literal(m.F32, bits & 0x80000000u);
    }
    const Id bits = ToU(v);
    if (const Id cached = m.Flushed(bits)) return ToF(cached);
    const Id tiny = m.Compare(Op::OpULessThan,And(bits,K(0x7fffffff)),K(0x00800000));
    const Id result = m.Select(tiny,And(bits,K(0x80000000u)),bits);
    m.MarkFlushed(bits,result);
    return ToF(result);
}

Id Translation::ClampUnit(Id v) {
    const auto nan = m.Expr(m.Bool,Op::OpIsNan,v);
    const Id z = m.Real(0);
    const Id res = m.Select(nan,z,m.Ext(m.F32,GLSLstd450FClamp,v,z,m.Real(1)));
    if (m.Flushed(v) == v) m.MarkFlushed(res,res);
    return res;
}

// Pure-integer IEEE-754 F32 -> F64 bit-unpack: never flushes FP32 subnormals even under
// DenormFlushToZero 32 (where RDNA2 v_cvt_f64_f32 would flush subnormal inputs to zero).
Id Translation::F32BitsToF64Exact(Id bits) {
    const Id sign_hi = And(bits, K(0x80000000u));
    const Id mag = And(bits, K(0x7fffffffu));
    const Id exp32 = Shr(mag, K(23));
    const Id mant32 = And(mag, K(0x7fffffu));
    const Id is_zero = m.Compare(Op::OpIEqual, mag, zero);
    const Id is_spec = m.Compare(Op::OpIEqual, exp32, K(255u));
    const Id is_sub = Combine(m.Compare(Op::OpIEqual, exp32, zero), 0, Test(mant32));

    const Id hi_norm = Or(sign_hi, Or(Shl(Plus(exp32, K(896u)), K(20)), Shr(mant32, K(3))));
    const Id lo_norm = Shl(mant32, K(29));

    const Id raw_msb = ToU(m.Ext(m.S32, GLSLstd450FindUMsb, mant32));
    const Id msb = m.Ext(m.U32, GLSLstd450UMin, raw_msb, K(22u));
    const Id exp64_sub = Plus(K(874u), msb);
    const Id norm_mant = And(Shl(mant32, Minus(K(23u), msb)), K(0x7fffffu));
    const Id hi_sub = Or(sign_hi, Or(Shl(exp64_sub, K(20)), Shr(norm_mant, K(3))));
    const Id lo_sub = Shl(norm_mant, K(29));

    const Id is_nan = Test(mant32);
    const Id nan_mant = Or(mant32, K(0x400000u));
    const Id hi_spec = Or(sign_hi, Or(K(0x7ff00000u), m.Select(is_nan, Shr(nan_mant, K(3)), zero)));
    const Id lo_spec = m.Select(is_nan, Shl(nan_mant, K(29)), zero);

    const Id hi = m.Select(is_zero, sign_hi,
                           m.Select(is_spec, hi_spec, m.Select(is_sub, hi_sub, hi_norm)));
    const Id lo = m.Select(is_zero, zero,
                           m.Select(is_spec, lo_spec, m.Select(is_sub, lo_sub, lo_norm)));
    return m.Cast(m.F64(), Pair(lo, hi));
}

// Pure-integer IEEE-754 F64 -> F32 RN (round-to-nearest-even) bit-pack: preserves FP32
// subnormal outputs even under DenormFlushToZero 32 (where v_cvt_f32_f64 would flush to zero).
Id Translation::F64ToF32BitsExact(Id val) {
    const Id bits64 = m.Cast(m.U64(), val);
    const Id lo = Half(bits64, 0);
    const Id hi = Half(bits64, 1);
    const Id sign = And(hi, K(0x80000000u));
    const Id hi_mag = And(hi, K(0x7fffffffu));
    const Id exp64 = Shr(hi_mag, K(20));
    const Id frac_hi = And(hi, K(0xfffffu));
    const Id is_zero = Combine(m.Compare(Op::OpIEqual, hi_mag, zero), 0, m.Compare(Op::OpIEqual, lo, zero));
    const Id is_spec = m.Compare(Op::OpIEqual, exp64, K(0x7ffu));
    const Id is_nan = Combine(is_spec, 0, Combine(Test(frac_hi), 1, Test(lo)));
    const Id is_over = m.Compare(Op::OpUGreaterThanEqual, exp64, K(1151u));
    const Id is_sub = m.Compare(Op::OpULessThanEqual, exp64, K(896u));
    const Id is_under = m.Compare(Op::OpULessThan, exp64, K(873u));

    // Normal F32 range: exp64 in [897, 1150].
    const Id exp32 = Minus(exp64, K(896u));
    const Id mant23 = Or(Shl(frac_hi, K(3)), Shr(lo, K(29)));
    const Id norm_base = Or(Shl(exp32, K(23)), mant23);
    const Id norm_lsb = Test(And(mant23, one));
    const Id norm_rb = Test(And(lo, K(0x10000000u)));
    const Id norm_sb = Test(And(lo, K(0x0fffffffu)));
    const Id norm_inc = Combine(norm_rb, 0, Combine(norm_sb, 1, norm_lsb));
    const Id norm_mag = Plus(norm_base, Flag(norm_inc));

    // Subnormal F32 range: exp64 in [873, 896], s = 896 - exp64 in [0, 23].
    const Id sig_hi = Or(K(0x00100000u), frac_hi);
    const Id sig23 = Or(Shl(sig_hi, K(2)), Shr(lo, K(30)));
    const Id rem30 = And(lo, K(0x3fffffffu));
    const Id raw_s = Minus(K(896u), exp64);
    const Id is_s0 = m.Compare(Op::OpIEqual, exp64, K(896u));
    const Id s_cl = m.Ext(m.U32, GLSLstd450UMin, raw_s, K(23u));
    const Id s_m1 = m.Ext(m.U32, GLSLstd450UMin, Minus(s_cl, one), K(22u));
    const Id q_nz = Shr(sig23, s_cl);
    const Id rb_nz = Test(And(Shr(sig23, s_m1), one));
    const Id low_mask = Minus(Shl(one, s_m1), one);
    const Id sb_nz = Combine(Test(And(sig23, low_mask)), 1, Test(rem30));
    const Id rb_s0 = Test(And(rem30, K(0x20000000u)));
    const Id sb_s0 = Test(And(rem30, K(0x1fffffffu)));
    const Id q = m.Select(is_s0, sig23, q_nz);
    const Id sub_rb = m.Select(is_s0, rb_s0, rb_nz);
    const Id sub_sb = m.Select(is_s0, sb_s0, sb_nz);
    const Id sub_lsb = Test(And(q, one));
    const Id sub_inc = Combine(sub_rb, 0, Combine(sub_sb, 1, sub_lsb));
    const Id sub_mag = m.Select(is_under, zero, Plus(q, Flag(sub_inc)));

    const Id inf_bits = Or(sign, K(0x7f800000u));
    const Id spec_bits = m.Select(is_nan, K(0x7fc00000u), inf_bits);
    return m.Select(is_zero, sign,
                    m.Select(is_spec, spec_bits,
                             m.Select(is_over, inf_bits,
                                      m.Select(is_sub, Or(sign, sub_mag), Or(sign, norm_mag)))));
}

Id Translation::Ordered(Id a, Id b, unsigned cmp, bool preserve_subnormal) {
    const bool exact_int_cmp = preserve_subnormal && hw_ftz_f32_;
    auto is_nan_u = [&](Id u) {
        return m.Compare(Op::OpUGreaterThan,And(u,K(0x7fffffffu)),K(0x7f800000u));
    };
    switch (cmp) {
    case 0: return m.False;
    case 7: return Inv(Ordered(a,b,8,preserve_subnormal));
    case 8:
        if (exact_int_cmp && m.Type(a) == m.F32 && m.Type(b) == m.F32) {
            return Combine(is_nan_u(ToU(a)),1,is_nan_u(ToU(b)));
        }
        return Combine(m.Expr(m.Bool,Op::OpIsNan,a),1,m.Expr(m.Bool,Op::OpIsNan,b));
    case 15: return m.True;
    default: break;
    }
    // Some drivers lower floating comparisons to flush-to-zero even when
    // arithmetic preserves denormals. The IEEE magnitudes compare exactly.
    if ((!hw_ftz_f32_ || preserve_subnormal) && m.Known(b) && !(m.Bits(b) & 0x7fffffffu) && m.Type(a) == m.F32) {
        const Id bits = ToU(a);
        const Id mag = And(bits,K(0x7fffffffu));
        const Id neg = m.Compare(Op::OpSLessThan,ToI(bits),ToI(zero));
        const Id nan = m.Compare(Op::OpUGreaterThan,mag,K(0x7f800000));
        const Id nz = Test(mag);
        Id answer;
        switch (cmp & 7) {
        case 1: answer = Combine(neg,0,nz); break;
        case 2: answer = Inv(nz); break;
        case 3: answer = Combine(neg,1,Inv(nz)); break;
        case 4: answer = Combine(Inv(neg),0,nz); break;
        case 5: answer = nz; break;
        default: answer = Inv(Combine(neg,0,nz)); break;
        }
        return m.Select(nan,cmp & 8 ? m.True : m.False,answer);
    }
    // Under hardware FP32 DenormFlushToZero, lower non-FTZ FSET/FSETP bit-exactly
    // via integer sign-magnitude ordering with -0.0 canonicalized to +0.0.
    if (exact_int_cmp && m.Type(a) == m.F32 && m.Type(b) == m.F32) {
        const Id ab = ToU(a), bb = ToU(b);
        const Id am = And(ab,K(0x7fffffffu)), bm = And(bb,K(0x7fffffffu));
        const Id any_nan = Combine(m.Compare(Op::OpUGreaterThan,am,K(0x7f800000u)),1,
                                   m.Compare(Op::OpUGreaterThan,bm,K(0x7f800000u)));
        auto order_key = [&](Id u, Id mag) {
            const Id canon = m.Select(m.Compare(Op::OpIEqual,mag,zero),zero,u);
            return m.Select(m.Compare(Op::OpSLessThan,ToI(canon),ToI(zero)),
                            Not(canon),Or(canon,K(0x80000000u)));
        };
        const Id ka = order_key(ab,am), kb = order_key(bb,bm);
        constexpr Op iops[6]{
            Op::OpULessThan,Op::OpIEqual,Op::OpULessThanEqual,
            Op::OpUGreaterThan,Op::OpINotEqual,Op::OpUGreaterThanEqual
        };
        const Id ic = m.Compare(iops[(cmp & 7u) - 1u],ka,kb);
        return (cmp & 8u) ? Combine(any_nan,1,ic) : Combine(Inv(any_nan),0,ic);
    }
    constexpr Op ops[2][6]{
        {Op::OpFOrdLessThan,Op::OpFOrdEqual,Op::OpFOrdLessThanEqual,
         Op::OpFOrdGreaterThan,Op::OpFOrdNotEqual,Op::OpFOrdGreaterThanEqual},
        {Op::OpFUnordLessThan,Op::OpFUnordEqual,Op::OpFUnordLessThanEqual,
         Op::OpFUnordGreaterThan,Op::OpFUnordNotEqual,Op::OpFUnordGreaterThanEqual}
    };
    return m.Compare(ops[cmp>>3][(cmp&7)-1],a,b);
}

Id Translation::HalfWord(Id bits, bool high) {
    uses_f16 = true;
    const uint32_t slot = ((bits * 2654435761u) ^ (high ? 1u : 0u)) & 63u;
    if (!m.InHelperFunction()) {
        const auto& c = half_word_cache_[slot];
        if (c.bits == bits && c.high == high && m.Dominates(c.label)) return c.result;
    }
    const auto halves = m.Cast(m.Vector(m.F16(),2),bits);
    const Id res = m.Expr(m.F32,Op::OpFConvert,m.Extract(m.F16(),halves,high ? 1 : 0));
    // Every finite FP16 value is 0 or >= 2^-24 >> 2^-126, so OpFConvert(F16->F32) never produces an FP32 subnormal.
    m.MarkFlushed(res,res);
    if (!m.InHelperFunction()) half_word_cache_[slot] = {m.current, bits, res, high};
    return res;
}

Id Translation::PackHalf(Id low, Id high, unsigned round, bool low_only) {
    if (!round) {
        uses_f16 = true;
        const Id v2f = m.Vector(m.F32, 2);
        const Id v2b = m.Vector(m.Bool, 2);
        const Id raw = m.Expr(v2f, Op::OpCompositeConstruct, low, low_only ? m.Real(0.0f) : high);
        const Id lo_lim = m.Real(-65504.0f);
        const Id hi_lim = m.Real(65504.0f);
        const Id v_lo = m.Expr(v2f, Op::OpCompositeConstruct, lo_lim, lo_lim);
        const Id v_hi = m.Expr(v2f, Op::OpCompositeConstruct, hi_lim, hi_lim);
        const Id clamped = m.Ext(v2f, GLSLstd450FClamp, raw, v_lo, v_hi);
        const Id is_special = m.Expr(v2b, Op::OpLogicalOr,
                                     m.Expr(v2b, Op::OpIsInf, raw),
                                     m.Expr(v2b, Op::OpIsNan, raw));
        const Id pair = m.Expr(v2f, Op::OpSelect, is_special, raw, clamped);
        return ToU(m.Expr(m.Vector(m.F16(), 2), Op::OpFConvert, pair));
    }
    // Work on the original bits. In particular, a finite binary32 value
    // outside the half range can round to either 65504 or infinity.
    auto encode = [&](Id value) {
        const Id bits = ToU(value);
        const Id mag = And(bits,K(0x7fffffffu));
        const Id sign = And(Shr(bits,K(16)),K(0x8000));
        const Id normal = m.Compare(Op::OpUGreaterThanEqual,mag,K(0x38800000));
        const Id biased = Minus(Shr(mag,K(13)),K(112u<<10));
        const Id exponent = Shr(mag,K(23));
        const Id shift = m.Ext(m.U32,GLSLstd450UMin,Minus(K(126),exponent),K(24));
        const Id mantissa = Or(And(mag,K(0x7fffff)),K(0x800000));
        const Id denorm = Shr(mantissa,shift);
        Id magnitude = m.Ext(m.U32,GLSLstd450UMin,m.Select(normal,biased,denorm),K(0x7bff));
        if (round != 3) {
            const Id lost = And(m.Select(normal,mag,mantissa),
                                m.Select(normal,K(8191),Minus(Shl(one,shift),one)));
            const Id beyond = m.Compare(Op::OpUGreaterThan,mag,K(0x477fe000));
            const Id up = round == 1 ? Test(sign) : Inv(Test(sign));
            const Id inexact = Combine(beyond,1,Combine(Test(mag),0,Test(lost)));
            magnitude = Plus(magnitude,Flag(Combine(up,0,inexact)));
        }
        const Id inf = K(0x7f800000);
        const Id result = Or(sign,m.Select(m.Compare(Op::OpIEqual,mag,inf),K(0x7c00),magnitude));
        return m.Select(m.Compare(Op::OpUGreaterThan,mag,inf),K(0x7fff),result);
    };
    const Id lo = encode(low);
    if (low_only) return lo;
    return Or(lo,Shl(encode(high),K(16)));
}

Id Translation::RoundIntegral(Id v, unsigned round, bool preserve_subnormal) {
    constexpr GLSLstd450 ops[]{GLSLstd450RoundEven,GLSLstd450Floor,GLSLstd450Ceil,GLSLstd450Trunc};
    Id res = m.Ext(m.F32,ops[round],v);
    if (preserve_subnormal && hw_ftz_f32_ && (round == 1u || round == 2u)) {
        const Id bits = ToU(v);
        if (round == 1u) {
            const Id neg_sub = m.Compare(Op::OpULessThan,Minus(bits,K(0x80000001u)),K(0x007fffffu));
            res = m.Select(neg_sub,m.Real(-1.0f),res);
        } else {
            const Id pos_sub = m.Compare(Op::OpULessThan,Minus(bits,one),K(0x007fffffu));
            res = m.Select(pos_sub,m.Real(1.0f),res);
        }
    }
    return res;
}

// Only for directed round modes. A binary32 product fits in 48 significant
// bits. Round once, then step one representable value if we overshot.
Id Translation::Directed(Id exact, unsigned round, Id tail, bool preserve_subnormal) {
    const bool exact_sub = preserve_subnormal && hw_ftz_f32_;
    const Id value = exact_sub ? ToF(F64ToF32BitsExact(exact)) : m.Precise(m.Expr(m.F32,Op::OpFConvert,exact));
    if (!round) return value;
    const Id back = exact_sub ? F32BitsToF64Exact(ToU(value)) : m.Precise(m.Expr(m.F64(),Op::OpFConvert,value));
    const Id negative = m.Compare(Op::OpSLessThan,ToI(value),ToI(zero));
    Id high = m.Compare(Op::OpFOrdGreaterThan,back,exact);
    Id low = m.Compare(Op::OpFOrdLessThan,back,exact);
    if (tail) {
        const Id tie = m.Compare(Op::OpFOrdEqual,back,exact);
        const Id z = m.Bits64(m.F64(),0);
        high = m.Select(tie,m.Compare(Op::OpFOrdLessThan,tail,z),high);
        low = m.Select(tie,m.Compare(Op::OpFOrdGreaterThan,tail,z),low);
    }
    const Id step = m.Select(negative,K(UINT32_MAX),one);
    const Id adjustment = round == 1 ? m.Select(high,Neg(step),zero) :
                          round == 2 ? m.Select(low,step,zero) :
                          m.Select(m.Select(negative,low,high),K(UINT32_MAX),zero);
    const Id bits = ToU(value);
    const Id is_zero = m.Compare(Op::OpIEqual,And(bits,K(0x7fffffffu)),zero);
    const Id cross = m.Select(negative,one,K(0x80000001u));
    const Id wrapped = Combine(is_zero,0,m.Compare(Op::OpIEqual,adjustment,K(UINT32_MAX)));
    return ToF(m.Select(wrapped,round == 3 ? bits : cross,Plus(bits,adjustment)));
}

// TwoSum retains the low addend even when the exponent gap exceeds 53.
Id Translation::DirectedSum(Id lhs, Id rhs, unsigned round, bool preserve_subnormal) {
    const auto diff = [&](Id x, Id y) { return m.Precise(m.Binary(Op::OpFSub,x,y)); };
    const Id sum = m.Precise(m.Binary(Op::OpFAdd,lhs,rhs));
    const Id b = diff(sum,lhs);
    const Id a = diff(sum,b);
    const Id tail = m.Precise(m.Binary(Op::OpFAdd,diff(lhs,a),diff(rhs,b)));
    const Id rounded = Directed(sum,round,tail,preserve_subnormal);
    if (round != 1) return rounded;
    // Exact cancellation rounds to -0 under round-down, except +0 plus +0.
    const Id z = m.Bits64(m.F64(),0);
    const Id both = Or(Half(m.Cast(m.U64(),lhs),1),Half(m.Cast(m.U64(),rhs),1));
    const Id signed_zero = And(both,K(0x80000000u));
    return m.Select(m.Compare(Op::OpFOrdEqual,sum,z),ToF(signed_zero),rounded);
}

Id Translation::FromInteger(Id bits, bool sign, unsigned round) {
    if (round) {
        // Drop only the bits below the last representable integer. Directed
        // rounding can carry out of bit 31, so apply that step in FP encoding.
        const auto mag = sign ? ToU(m.Ext(m.S32,GLSLstd450SAbs,ToI(bits))) : bits;
        const auto msb = ToU(m.Ext(m.S32,GLSLstd450FindUMsb,mag));
        const auto shift = ToU(m.Ext(m.S32,GLSLstd450SMax,ToI(Minus(msb,K(23))),ToI(zero)));
        const auto clean = And(mag,Shl(K(UINT32_MAX),shift));
        const auto sign_bit = sign ? And(bits,K(0x80000000)) : zero;
        Id result = ToU(m.Expr(m.F32,Op::OpConvertUToF,clean));
        if (round != 3) {
            const auto away = round == 1 ? Test(sign_bit) : Inv(Test(sign_bit));
            result = Plus(result,Flag(Combine(away,0,m.Compare(Op::OpINotEqual,mag,clean))));
        }
        const Id out = ToF(Or(result,sign_bit));
        m.MarkFlushed(out,out);
        return out;
    }
    const Id out = sign ? m.Expr(m.F32,Op::OpConvertSToF,ToI(bits)) : m.Expr(m.F32,Op::OpConvertUToF,bits);
    m.MarkFlushed(out,out);
    return out;
}

Id Translation::ToInteger(Id v, bool sign, unsigned width, unsigned round, bool nan_zero,
                          bool preserve_subnormal) {
    const Id value = RoundIntegral(v,round,preserve_subnormal);
    const auto top = width - unsigned(sign);
    const auto limit = uint64_t(1) << top;
    const auto lo = sign ? uint32_t(0-limit) : 0u;
    const auto hi = uint32_t(limit-1);
    const Id low = m.Compare(Op::OpFOrdLessThanEqual,value,m.Real(sign ? -float(limit) : 0.0f));
    const Id high = m.Compare(Op::OpFOrdGreaterThanEqual,value,m.Real(float(limit)));
    const Id nan = m.Expr(m.Bool,Op::OpIsNan,value);
    // Keep undefined and out-of-range values out of OpConvertFTo*.
    const Id safe = m.Select(Combine(Combine(low,1,high),1,nan),m.Real(0),value);
    const Id raw = sign ? ToU(m.Expr(m.S32,Op::OpConvertFToS,safe)) : m.Expr(m.U32,Op::OpConvertFToU,safe);
    return m.Select(nan,K(nan_zero ? 0u : 1u << (width-1)),m.Select(low,K(lo),m.Select(high,K(hi),raw)));
}

void Translation::DoubleFloat() {
    const unsigned op=ins.Alu(), round=ins.U<78,2>();
    auto pair=[&](unsigned n) {
        const bool flex=n && ((n==2)==ins.Reversed());
        Id low=Source(n).id, high=zero;
        if (!flex || ins.Form()==1) {
            const auto slot=n==0 ? ins.A() : flex ? ins.B() : ins.C();
            high=Read(slot+1).id;
        } else if (ins.Form()==2 || ins.Form()==4) {
            high=low;
            low=zero;
        } else if (ins.Form()==3 || ins.Form()==5) {
            high=ins.Bit<91>() ? ConstantDescriptor(Read(ins.U<32,6>(),true),ins.Offset()+4,zero).id :
                                 Ubo(ins.Bank(),ins.Offset()+4).id;
        } else high=Read(ins.U<32,6>()+1,true).id;
        if (Abs(n)) high=And(high,K(0x7fffffffu));
        if (Negative(n)) high=Xor(high,K(0x80000000));
        return m.Cast(m.F64(),Pair(low,high));
    };
    Id result;
    if (op==0x110) {
        const unsigned src=ins.U<84,2>(), dst=ins.U<75,2>();
        if (src==3 && dst==2) {
            if (!ins.Bit<80>() && hw_ftz_f32_ && round==0) {
                Dest(F64ToF32BitsExact(pair(1)));
                return;
            }
            Id rounded=Directed(pair(1),round,0,!ins.Bit<80>());
            if (ins.Bit<80>()) rounded=Flush(rounded);
            Dest(ToU(rounded));
            return;
        }
        if (src!=2 || dst!=3) { Reject("wide conversion"); return; }
        const Id v=Floating(1);
        if (!ins.Bit<80>() && hw_ftz_f32_) {
            result=F32BitsToF64Exact(ToU(v));
        } else {
            result=m.Expr(m.F64(),Op::OpFConvert,ins.Bit<80>() ? Flush(v) : v);
        }
    } else {
        if (round) { Reject("wide arithmetic rounding"); return; }
        const Id a=pair(0), b=pair(1);
        result=m.Precise(op==0x02b ? m.Ext(m.F64(),GLSLstd450Fma,a,b,pair(2)) :
                          m.Binary(op==0x028 ? Op::OpFMul : Op::OpFAdd,a,b));
    }
    const auto bits=m.Cast(m.U64(),result);
    Dest(Half(bits,0));
    Write(ins.D()+1,{Half(bits,1)});
}

void Translation::Convert() {
    const auto op = ins.Alu();
    if (op == 0x043) {
        const auto kind = ins.U<76,2>();
        const auto mode = ins.U<78,2>();
        if (kind > 1 || (mode != 0 && mode != 3)) { Reject("byte pair conversion"); return; }
        const auto byte = [&](Id bits) {
            Id x = ToF(bits);
            if (ins.Bit<75>()) x = m.Ext(m.F32,GLSLstd450NMax,x,m.Real(0));
            return And(ToInteger(x,kind == 1,8,mode,ins.Bit<74>()),K(255));
        };
        const Id pair = Or(Shl(byte(A().id),K(8)),byte(B().id));
        Dest(Or(pair,Shl(C().id,K(16))));
        return;
    }
    if (op == 0x03e) {
        if (ins.U<74,4>()) { Reject("alternate pair format"); return; }
        const unsigned round = ins.U<79,2>();
        const Id low = Floating(1);
        if (ins.Bit<78>()) {
            const Id u = PackHalf(low,m.Real(0),round,/*low_only=*/true);
            const Id old = C().id;
            Dest(Or(And(u,K(65535)),ins.Bit<72>() ? And(old,K(0xffff0000)) : Shl(old,K(16))));
        } else {
            Dest(PackHalf(low,Floating(0),round));
        }
        return;
    }
    const auto src = 8u << ins.U<84,2>(), dst = 8u << ins.U<75,2>(), round = ins.U<78,2>();
    if (op == 0x112 && src == 64 && dst == 32 && ins.Form() == 1) {
        if ((ins.B() & 1) && ins.B() != 255) { Reject("unaligned integer pair"); return; }
        const Id lo = Read(ins.B()).id, hi = Read(ins.B()+1).id;
        const Id bits = Pair(lo,hi);
        const bool sign = ins.Bit<74>();
        if (!round) {
            const Id result = sign ? m.Expr(m.F32,Op::OpConvertSToF,m.Cast(m.S64(),bits)) :
                                     m.Expr(m.F32,Op::OpConvertUToF,bits);
            Dest(ToU(result));
        } else {
            // Both limbs are exact as binary64. Retain their low-order
            // addition error when selecting a directed binary32 rounding.
            const Id upper = sign ? m.Expr(m.F64(),Op::OpConvertSToF,ToI(hi)) :
                                    m.Expr(m.F64(),Op::OpConvertUToF,hi);
            const Id shifted = m.Binary(Op::OpFMul,upper,m.Bits64(m.F64(),uint64_t(1055)<<52));
            Dest(ToU(DirectedSum(shifted,m.Expr(m.F64(),Op::OpConvertUToF,lo),round)));
        }
        return;
    }
    if (src == 64 || (dst == 64 && op != 0x111)) { Reject("wide conversion"); return; }
    if (op == 0x106 || op == 0x045) {
        const bool sign = ins.Bit<74>();
        Id word = B().id;
        if (src < 32) {
            const unsigned byte = (ins.Form() == 2 || ins.Form() == 4) ? 0 : ins.U<60,2>();
            word = m.Expr(m.U32,sign ? Op::OpBitFieldSExtract : Op::OpBitFieldUExtract,word,
                          K((byte*src)&31u),K(src));
        }
        const Id f = FromInteger(word,sign,round);
        if (dst == 32) Dest(ToU(f));
        else if (dst == 16) Dest(PackHalf(f,m.Real(0),round));
        else Reject("integer conversion format");
        return;
    }
    Id f;
    if (src == 32) f = Floating(1);
    else if (src == 16) {
        f = HalfWord(B().id,ins.Bit<60>());
        if (Abs(1)) f = m.Ext(m.F32,GLSLstd450FAbs,f);
        if (Negative(1)) f = m.Unary(Op::OpFNegate,f);
    } else { Reject("floating conversion format"); return; }
    const bool preserve_sub = !ins.Bit<80>() && src == 32;
    if (ins.Bit<80>()) {
        if (hw_ftz_f32_ && op == 0x104 && src == 32 && dst == 32) {
            const Id bits = ToU(f);
            const Id tiny = m.Compare(Op::OpULessThan,And(bits,K(0x7fffffff)),K(0x00800000));
            f = ToF(m.Select(tiny,And(bits,K(0x80000000u)),bits));
        } else {
            f = Flush(f);
        }
    }
    if (op == 0x111 && dst == 64) {
        const bool sign = ins.Bit<72>();
        const auto value = RoundIntegral(f,round,preserve_sub);
        const auto nan = m.Expr(m.Bool,Op::OpIsNan,value);
        const auto limit = sign ? 0x1p63f : 0x1p64f;
        const auto low = Ordered(value,m.Real(sign ? -limit : 0.0f),3);
        const auto high = Ordered(value,m.Real(limit),6);
        const auto safe = m.Select(Combine(Combine(low,1,high),1,nan),m.Real(0),value);
        const auto u64 = m.U64();
        const auto raw = sign ? m.Cast(u64,m.Expr(m.S64(),Op::OpConvertFToS,safe)) :
                                m.Expr(u64,Op::OpConvertFToU,safe);
        const auto top = uint64_t{1} << 63;
        const auto clipped = m.Select(low,m.Bits64(u64,sign ? top : 0),
                                      m.Select(high,m.Bits64(u64,sign ? top-1 : UINT64_MAX),raw));
        const auto pair = m.Select(nan,m.Bits64(u64,ins.Bit<77>() ? 0 : top),clipped);
        Dest(Half(pair,0));
        Write(ins.D()+1,{Half(pair,1)});
        return;
    }
    if (op == 0x105) {
        Dest(ToInteger(f,ins.Bit<72>(),dst,round,ins.Bit<77>(),preserve_sub));
        return;
    }
    if (op == 0x107) f = RoundIntegral(f,round,preserve_sub);
    if (dst == 32) Dest(ToU(f));
    else if (dst == 16) Dest(PackHalf(f,m.Real(0),op == 0x107 ? 0 : round));
    else Reject("float output format");
}

void Translation::Float() {
    const unsigned op = ins.Alu();
    if (op == 0x108) {
        const bool narrow = ins.Bit<73>();
        Id v = narrow ? HalfWord(B().id,ins.Bit<60>()) : Floating(1);
        if (narrow && Abs(1)) v = m.Ext(m.F32,GLSLstd450FAbs,v);
        if (narrow && Negative(1)) v = m.Unary(Op::OpFNegate,v);
        Id y;
        switch (ins.U<74,6>()) {
        case 0:
        case 1: {
            if (!narrow) {
                const auto rad = m.Binary(Op::OpFMul,v,m.Real(6.283185307179586f));
                y = m.Ext(m.F32,ins.Bit<74>() ? GLSLstd450Sin : GLSLstd450Cos,rad);
                break;
            }
            // MUFU takes cycles. Fold before converting to radians to preserve
            // signed zeros at quadrant boundaries, even for large inputs.
            const bool sine = ins.Bit<74>();
            const auto cycle = m.Ext(m.F32,GLSLstd450Fract,m.Ext(m.F32,GLSLstd450FAbs,v));
            const auto half = Ordered(cycle,m.Real(0.5f),6);
            const auto base = m.Select(half,m.Binary(Op::OpFSub,cycle,m.Real(0.5f)),cycle);
            const auto right = Ordered(base,m.Real(0.25f),6);
            const auto angle = m.Select(right,m.Binary(Op::OpFSub,m.Real(0.5f),base),base);
            const auto sign = Xor(m.Select(half,K(0x80000000u),zero),
                                  sine ? And(ToU(v),K(0x80000000u)) : m.Select(right,K(0x80000000u),zero));
            const auto rad = m.Precise(m.Binary(Op::OpFMul,angle,m.Real(6.283185307179586f)));
            // Keep the reduced angle above the truncation boundary when the
            // host converts the rounded radians back to fractional cycles.
            const auto biased = ToF(Plus(ToU(rad),K(1)));
            const auto curve = m.Ext(m.F32,sine ? GLSLstd450Sin : GLSLstd450Cos,biased);
            const auto end = m.Select(right,m.Real(sine ? 1 : 0),m.Real(sine ? 0 : 1));
            const auto edge = Combine(Ordered(angle,m.Real(0),2),1,Ordered(angle,m.Real(0.25f),2));
            const auto finite = m.Compare(Op::OpULessThan,And(ToU(v),K(0x7fffffffu)),K(0x7f800000u));
            y = ToF(m.Select(finite,Xor(ToU(m.Select(edge,end,curve)),sign),K(0x7fffffffu)));
            break;
        }
        case 2: y = m.Ext(m.F32,GLSLstd450Exp2,v); break;
        case 3: y = m.Ext(m.F32,GLSLstd450Log2,v); break;
        case 4: {
            // SM86 MUFU.RCP flushes FP32 subnormal inputs to signed zero (producing +/-Inf).
            const Id rcp_in = narrow ? v : Flush(v);
            y = m.Binary(Op::OpFDiv,m.Real(1),rcp_in);
            for (auto [key,centroid]:io.inv_w)
                if (key==v) io.w.emplace_back(y,centroid);
            break;
        }
        case 5: y = m.Ext(m.F32,GLSLstd450InverseSqrt,v); break;
        case 8: y = m.Ext(m.F32,GLSLstd450Sqrt,v); break;
        case 9: {
            // Fast, overflow-free Exp2 lowering of SM86 MUFU.TANH:
            // tanh(x) = sign(x) * (1 - exp2(-2*log2(e)*|x|)) / (1 + exp2(-2*log2(e)*|x|)),
            // with |x| < 1e-3 returning x directly to avoid cancellation and preserve +/-0.0.
            // Handles +/-Inf (-> +/-1.0) and NaN (-> NaN) without Mesa's slow 2x-exp preserve_nan path.
            const Id ax = m.Ext(m.F32, GLSLstd450FAbs, v);
            const Id neg = m.Binary(Op::OpFMul, ax, m.Real(-2.8853900817779268f));
            const Id e = m.Ext(m.F32, GLSLstd450Exp2, neg);
            const Id num = m.Binary(Op::OpFSub, m.Real(1.0f), e);
            const Id den = m.Binary(Op::OpFAdd, m.Real(1.0f), e);
            const Id mag = m.Binary(Op::OpFDiv, num, den);
            const Id signed_mag = ToF(Or(And(ToU(v), K(0x80000000u)), And(ToU(mag), K(0x7fffffffu))));
            const Id tiny = m.Compare(Op::OpFOrdLessThan, ax, m.Real(0.001f));
            y = m.Select(tiny, v, signed_mag);
            break;
        }
        default: Reject("special function"); return;
        }
        if (narrow) {
            // Half-width special functions truncate their mantissa. An
            // out-of-range exponent still encodes infinity, preserving sign.
            const Id raw = ToU(y);
            const Id overflow = m.Compare(Op::OpFOrdGreaterThanEqual,
                                          m.Ext(m.F32,GLSLstd450FAbs,y),m.Real(65536));
            const Id inf = Or(K(0x7c00),And(Shr(raw,K(16)),K(0x8000)));
            Dest(m.Select(overflow,inf,PackHalf(y,m.Real(0),3,/*low_only=*/true)));
        } else Dest(ToU(y));
        return;
    }
    const bool ftz = ins.Bit<80>();
    // Bit-exact non-FTZ FADD.SAT Rd, RZ, Rb under hw_ftz_f32_: maps [+0..+Inf] (including
    // +subnormal) to min(xb, 1.0f) and maps all negatives, -0.0, and +/-NaN (xb > 0x7f800000u) to +0.0f.
    if (op == 0x021u && !ftz && hw_ftz_f32_ && ins.Form() == 1u && ins.A() == 255u &&
        ins.Bit<77>() && ins.U<78,2>() == 0u && !ins.Bit<72>() && !ins.Bit<73>()) {
        Id xb = Source(ins.Reversed() ? 2u : 1u).id;
        const unsigned b_op = ins.Reversed() ? 2u : 1u;
        if (Abs(b_op)) xb = And(xb, K(0x7fffffffu));
        if (Negative(b_op)) xb = Xor(xb, K(0x80000000u));
        const Id clamped = m.Ext(m.U32, GLSLstd450UMin, xb, K(0x3f800000u));
        Dest(m.Select(m.Compare(Op::OpUGreaterThan, xb, K(0x7f800000u)), zero, clamped));
        return;
    }
    const auto get = [&](unsigned n) {
        Id f = Floating(n);
        return ftz ? Flush(f) : f;
    };
    Id a = get(0), b = get(op == 0x021 && ins.Reversed() ? 2 : 1);
    if (op == 0x00a || op == 0x00b) {
        const auto result = Ordered(a,b,ins.U<76,4>(),/*preserve_subnormal=*/!ftz);
        const Id lhs = Predicate(ins.U<87,4>());
        const auto fn = ins.U<74,2>();
        const Id first = Combine(result,fn,lhs);
        if (op == 0x00a) Dest(m.Select(first,K(0x3f800000),zero));
        else {
            SetPredicate(ins.U<81,3>(),first);
            SetPredicate(ins.U<84,3>(),Combine(Inv(result),fn,lhs));
        }
        return;
    }
    if (op == 0x009) {
        if (ins.Bit<82>()) { Reject("xor-sign min/max"); return; }
        const auto pred = Predicate(ins.U<87,4>());
        if (!ftz && hw_ftz_f32_) {
            const Id ab = ToU(a), bb = ToU(b);
            auto order_key = [&](Id u) {
                return m.Select(m.Compare(Op::OpSLessThan,ToI(u),ToI(zero)),Not(u),Or(u,K(0x80000000u)));
            };
            const Id a_nan = m.Compare(Op::OpUGreaterThan,And(ab,K(0x7fffffffu)),K(0x7f800000u));
            const Id b_nan = m.Compare(Op::OpUGreaterThan,And(bb,K(0x7fffffffu)),K(0x7f800000u));
            const Id a_lt_b = m.Compare(Op::OpULessThan,order_key(ab),order_key(bb));
            const Id lo = pred == m.False ? ab : m.Select(a_lt_b,ab,bb);
            const Id hi = pred == m.True ? bb : m.Select(a_lt_b,bb,ab);
            const Id ord = m.Select(pred,lo,hi);
            const Id chosen = ins.Bit<81>()
                                  ? m.Select(Combine(a_nan,1,b_nan),K(0x7fffffffu),ord)
                                  : m.Select(a_nan,bb,m.Select(b_nan,ab,ord));
            Dest(chosen);
            return;
        }
        const auto lo = pred == m.False ? a : m.Ext(m.F32,GLSLstd450NMin,a,b);
        const auto hi = pred == m.True ? b : m.Ext(m.F32,GLSLstd450NMax,a,b);
        const auto chosen = ToU(m.Select(pred,lo,hi));
        if (m.Flushed(a) == a && m.Flushed(b) == b) m.MarkFlushed(chosen,chosen);
        Dest(ins.Bit<81>() ? m.Select(Ordered(a,b,8),K(0x7fffffffu),chosen) : chosen);
        return;
    }
    const auto round = ins.U<78,2>();
    const bool mul = op == 0x020;
    const auto scale = mul ? ins.U<84,3>() : 4;
    const bool fma = op == 0x023;
    const Id c = fma ? get(2) : 0;
    const bool fmz = (fma || mul) && ins.Bit<76>();
    // Vulkan already interpolates smooth inputs after perspective
    // correction. Recognize the matching IPA / RCP / MUL dataflow to
    // avoid rounding the numerator and the reciprocal a second time.
    if (mul && (round==0 || round==3) && scale==4 && !io.w.empty() && !io.numerators.empty()) {
        const Id x=Floating(0), y=Floating(1);
        for (auto [w,centroid]:io.w) {
            if (x!=w && y!=w) continue;
            for (auto term:io.numerators) {
                if (term.id!=(x==w ? y : x) || term.centroid!=centroid) continue;
                Id result=ftz ? Flush(term.interpolated) : term.interpolated;
                if (ins.Bit<77>()) result=ClampUnit(result);
                Dest(ToU(result));
                return;
            }
        }
    }
    if (fmz) {
        const auto is_tiny = [&](Id value) {
            return hw_ftz_f32_
                       ? m.Compare(Op::OpFOrdEqual,value,m.Real(0))
                       : m.Compare(Op::OpULessThan,And(ToU(value),K(0x7fffffffu)),K(0x00800000u));
        };
        const auto any_zero = Combine(is_tiny(a),1,is_tiny(b));
        a = m.Select(any_zero,m.Real(0),a);
        b = m.Select(any_zero,m.Real(0),b);
    }
    if (!ftz && hw_ftz_f32_ && round == 0u) {
        Id a64 = F32BitsToF64Exact(ToU(a));
        const Id b64 = F32BitsToF64Exact(ToU(b));
        if (scale != 4) {
            const auto factor = m.Bits64(m.F64(), uint64_t(1023u + scale - 4u) << 52);
            a64 = m.Precise(m.Binary(Op::OpFMul, a64, factor));
        }
        const Id r64 = fma ? m.Precise(m.Ext(m.F64(), GLSLstd450Fma, a64, b64, F32BitsToF64Exact(ToU(c))))
                           : m.Precise(m.Binary(mul ? Op::OpFMul : Op::OpFAdd, a64, b64));
        Id out_bits = F64ToF32BitsExact(r64);
        if (ins.Bit<77>()) {
            const Id clamped = m.Ext(m.U32, GLSLstd450UMin, out_bits, K(0x3f800000u));
            out_bits = m.Select(m.Compare(Op::OpUGreaterThan, out_bits, K(0x7f800000u)), zero, clamped);
        }
        Dest(out_bits);
        return;
    }
    Id result;
    if (fma && !round) {
        result = m.Precise(m.Ext(m.F32,GLSLstd450Fma,a,b,c));
    } else if (round || scale != 4) {
        const bool exact_sub = !ftz && hw_ftz_f32_;
        const auto wide = [&](Id x) {
            return exact_sub ? F32BitsToF64Exact(ToU(x)) : m.Precise(m.Expr(m.F64(),Op::OpFConvert,x));
        };
        Id x = wide(a);
        if (scale != 4) {
            const auto factor = m.Bits64(m.F64(),uint64_t(1023u+scale-4u)<<52);
            x = m.Precise(m.Binary(Op::OpFMul,x,factor));
        }
        if (mul || fma) {
            const Id exact = m.Precise(m.Binary(Op::OpFMul,x,wide(b)));
            result = fma ? DirectedSum(exact,wide(c),round,exact_sub) : Directed(exact,round,0,exact_sub);
        } else result = DirectedSum(x,wide(b),round,exact_sub);
    } else result = m.Precise(m.Binary(mul ? Op::OpFMul : Op::OpFAdd,a,b));
    if (ftz) result = Flush(result);
    if (ins.Bit<77>()) result = ClampUnit(result);
    Dest(ToU(result));
}

} // namespace mariachii::shader::native
