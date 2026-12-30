// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "shader/native/translate.h"

namespace mariachii::shader::native {

Id Translation::Shuffle(Id value, Id lane) {
    m.Require(Capability::GroupNonUniformShuffle);
    return m.Expr(m.U32,Op::OpGroupNonUniformShuffle,K(3),value,lane);
}

// PTX m8n8 fragments place one row across each group of four threads.
// Shared addresses for matrix n come from lanes 8*n through 8*n+7.
void Translation::Matrix() {
    if (guard != m.True) { Reject("partial matrix group"); return; }
    const unsigned op = ins.Opcode();
    m.Require(Capability::GroupNonUniform);
    if (!m.Dominates(mat_lane_cache_.label)) {
        auto& lc = mat_lane_cache_;
        lc = {};
        lc.label = m.current;
        lc.lane = StateId(spv::BuiltIn::SubgroupLocalInvocationId);
        lc.group = Shr(lc.lane,K(2));
        lc.member = And(lc.lane,K(3));
        lc.partition = And(lc.lane,K(~31u));
        lc.local_group = And(lc.group,K(7));
        lc.row = Shl(lc.member,one);
        lc.word = Shr(lc.local_group,one);
        lc.shift = Shl(And(lc.local_group,one),K(4));
        lc.movm_src = Or(lc.partition,Or(Shl(lc.row,K(2)),lc.word));
        lc.movm_src4 = Or(lc.movm_src,K(4));
    }
    const auto& lc = mat_lane_cache_;
    if (op == 0x23c) {
        if (ins.words[2] & ~0x8ffu || ins.words[1] >> 8) { Reject("matrix arithmetic mode"); return; }
        const bool wide = ins.Bit<75>();
        out.uses_hmma = true;
        auto fragment = [&](unsigned start, unsigned n) {
            Id v[4]{};
            for (unsigned i = 0; i < n; ++i) v[i] = Read(start + i).id;
            return VectorOf(m.U32, v, n);
        };
        const Id a = fragment(ins.A(), wide ? 4u : 2u);
        const Id b = fragment(ins.B(), wide ? 2u : 1u);
        const Id c0 = Read(ins.C()).id, c1 = Read(ins.C() + 1u).id;
        const bool c_is_zero = m.Known(c0) && m.Bits(c0) == 0u && m.Known(c1) && m.Bits(c1) == 0u;
        const unsigned kidx = (wide ? 2u : 0u) + (c_is_zero ? 1u : 0u);
        if (!matrix_kernels[kidx]) matrix_kernels[kidx] = m.Fresh();
        Id result = 0u;
        if (c_is_zero) {
            result = m.Expr(m.Vector(m.U32, 2), Op::OpFunctionCall, matrix_kernels[kidx],
                            lc.lane, a, b);
        } else {
            const Id cv[2]{c0, c1};
            result = m.Expr(m.Vector(m.U32, 2), Op::OpFunctionCall, matrix_kernels[kidx],
                            lc.lane, a, b, VectorOf(m.U32, cv, 2));
        }
        for (unsigned i = 0; i < 2; ++i)
            Write(ins.D()+i,{m.Extract(m.U32,result,i)});
        return;
    }
    // A transpose collects the same column from two consecutive source rows.
    const auto pack = [&](Id x, Id y) {
        return Or(And(Shr(x,lc.shift),K(65535)),Shl(Shr(y,lc.shift),K(16)));
    };
    if (op == 0x23a) {
        if (ins.words[1] || ins.words[2]) { Reject("matrix permutation mode"); return; }
        const Id value = A().id;
        const Id x = Shuffle(value,lc.movm_src);
        const Id y = Shuffle(value,lc.movm_src4);
        Dest(pack(x,y));
        return;
    }
    const unsigned units = ins.U<72,2>();
    if (units > 2 || ins.words[2] & ~0x08004300u) { Reject("matrix load shape"); return; }
    const Id scratch = Scratch(Storage::Workgroup);
    if (Failed()) return;
    Id addr = Plus(A().id,K(uint32_t(ins.I<40,24>())));
    if (ins.Bit<91>()) addr = Plus(addr,Read(ins.B()&63,true).id);
    for (unsigned n = 0; n < (1u<<units); ++n) {
        const Id base = Or(lc.partition,K(n*8));
        auto load = [&](Id r, Id column) {
            const Id bytes = Shuffle(addr,Or(base,r));
            const Id index = Plus(Shr(bytes,K(2)),column);
            return m.Expr(m.U32,Op::OpLoad,ScratchWord(Storage::Workgroup,scratch,Shl(index,K(2))));
        };
        Id result;
        if (!ins.Bit<78>()) result = load(lc.local_group,lc.member);
        else {
            const Id x = load(lc.row,lc.word);
            const Id y = load(Or(lc.row,one),lc.word);
            result = pack(x,y);
        }
        Write(ins.D()+n,{result});
    }
}

// Shared K=8 / K=16 packed-FP16 (v2f16 -> RDNA2 v_pk_fma_f16 at 2x rate)
// DontUnroll loop taking raw lane/A/B[/C] fragments with zero call-site VGPR hoarding.
void Translation::MatrixFunction(bool zero_c, bool wide) {
    m.EnterHelperFunction();
    const Id u2 = m.Vector(m.U32, 2);
    const Id ta = wide ? m.Vector(m.U32, 4) : u2;
    const Id tb = wide ? u2 : m.U32;
    const Id f16 = m.F16(), h2 = m.Vector(f16, 2);
    const Id signature = zero_c
        ? m.Declare(Op::OpTypeFunction, u2, m.U32, ta, tb)
        : m.Declare(Op::OpTypeFunction, u2, m.U32, ta, tb, u2);
    const unsigned kidx = (wide ? 2u : 0u) + (zero_c ? 1u : 0u);
    m.Emit(Op::OpFunctionEnd);
    m.Emit(Op::OpFunction, u2, matrix_kernels[kidx], spv::FunctionControlMask::DontInline, signature);
    const auto arg = [&](Id type) {
        const Id id = m.Fresh(type);
        m.Emit(Op::OpFunctionParameter, type, id);
        return id;
    };
    const Id lane = arg(m.U32), a = arg(ta), b = arg(tb);
    const Id c = zero_c ? 0u : arg(u2);
    const Id entry = m.Fresh(), header = m.Fresh(), body = m.Fresh(), latch = m.Fresh(), end = m.Fresh();
    m.Emit(Op::OpLabel, entry);
    const auto item = [&](Id v, unsigned n) { return m.Extract(m.U32, v, n); };
    const auto to_h2 = [&](Id u) { return m.Cast(h2, u); };
    const auto hitem = [&](Id v, unsigned n) { return m.Extract(f16, v, n); };
    const Id h2_zero = to_h2(K(0u));
    const Id hz = hitem(h2_zero, 0);
    const auto pair_zero = [&](Id h) { return m.Expr(h2, Op::OpCompositeConstruct, h, hz); };
    Id init00 = h2_zero, init01 = h2_zero, init10 = h2_zero, init11 = h2_zero;
    if (!zero_c) {
        const Id c0 = to_h2(item(c, 0)), c1 = to_h2(item(c, 1));
        init00 = pair_zero(hitem(c0, 0));
        init01 = pair_zero(hitem(c0, 1));
        init10 = pair_zero(hitem(c1, 0));
        init11 = pair_zero(hitem(c1, 1));
    }
    const Id arow = And(lane, K(~3u));
    const Id bcol = Or(And(lane, K(~31u)), Shl(And(lane, K(3)), K(3)));
    m.Emit(Op::OpBranch, header);
    m.Emit(Op::OpLabel, header);
    const Id i = m.Expr(m.U32, Op::OpPhi, zero, entry, zero, latch);
    const Id p00 = m.Expr(h2, Op::OpPhi, init00, entry, init00, latch);
    const Id p01 = m.Expr(h2, Op::OpPhi, init01, entry, init01, latch);
    const Id p10 = m.Expr(h2, Op::OpPhi, init10, entry, init10, latch);
    const Id p11 = m.Expr(h2, Op::OpPhi, init11, entry, init11, latch);
    m.Emit(Op::OpLoopMerge, end, latch, spv::LoopControlMask::DontUnroll);
    m.Emit(Op::OpBranch, body);
    m.Emit(Op::OpLabel, body);
    const Id lower = m.Compare(Op::OpULessThan, i, K(4));
    const Id x = wide ? m.Select(lower, item(a, 0), item(a, 2)) : item(a, 0);
    const Id y = wide ? m.Select(lower, item(a, 1), item(a, 3)) : item(a, 1);
    const Id z = wide ? m.Select(lower, item(b, 0), item(b, 1)) : b;
    const Id k_pair = And(i, K(3));
    const Id src_a = Or(arow, k_pair), src_b = Or(bcol, k_pair);
    const Id t = to_h2(Shuffle(x, src_a));
    const Id bt = to_h2(Shuffle(y, src_a));
    const Id l = to_h2(Shuffle(z, src_b));
    const Id r = to_h2(Shuffle(z, Or(src_b, K(4))));
    const Id u00 = m.Ext(h2, GLSLstd450Fma, t, l, p00);
    const Id u01 = m.Ext(h2, GLSLstd450Fma, t, r, p01);
    const Id u10 = m.Ext(h2, GLSLstd450Fma, bt, l, p10);
    const Id u11 = m.Ext(h2, GLSLstd450Fma, bt, r, p11);
    const Id next = Plus(i, one);
    m.ClosePhi(i, next);
    m.ClosePhi(p00, u00);
    m.ClosePhi(p01, u01);
    m.ClosePhi(p10, u10);
    m.ClosePhi(p11, u11);
    m.Emit(Op::OpBranch, latch);
    m.Emit(Op::OpLabel, latch);
    m.Emit(Op::OpBranchConditional, m.Compare(Op::OpULessThan, next, K(wide ? 8u : 4u)), header, end);
    m.Emit(Op::OpLabel, end);
    const Id lo0 = m.Expr(h2, Op::OpVectorShuffle, u00, u01, 0u, 2u);
    const Id hi0 = m.Expr(h2, Op::OpVectorShuffle, u00, u01, 1u, 3u);
    const Id r0 = m.Expr(h2, Op::OpFAdd, lo0, hi0);
    const Id lo1 = m.Expr(h2, Op::OpVectorShuffle, u10, u11, 0u, 2u);
    const Id hi1 = m.Expr(h2, Op::OpVectorShuffle, u10, u11, 1u, 3u);
    const Id r1 = m.Expr(h2, Op::OpFAdd, lo1, hi1);
    m.Emit(Op::OpReturnValue, m.Expr(u2, Op::OpCompositeConstruct, m.Cast(m.U32, r0), m.Cast(m.U32, r1)));
}

} // namespace mariachii::shader::native
