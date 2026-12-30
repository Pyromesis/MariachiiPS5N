// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "shader/native/translate.h"

namespace mariachii::shader::native {

// Compare the whole 32-bit word when the device operation has no exact
// Vulkan counterpart. A plain load/merge/store loses adjacent lane writes.
Id Translation::UpdateWord(Id ptr, Storage space, Id operand, unsigned op, Id shift, Id width) {
    const bool work = space == Storage::Workgroup;
    const auto scope = K(work ? 2 : 1);
    const auto acquire = K(work ? 0x102 : 0x42);
    const auto acq_rel = K(work ? 0x108 : 0x48);
    const Id start = m.Effect(m.U32,Op::OpAtomicLoad,ptr,scope,acquire);
    const Id pre = m.current, loop = m.Fresh(), done = m.Fresh(), latch = m.Fresh(), update = m.Fresh();
    m.Emit(Op::OpBranch,loop);
    m.Emit(Op::OpLabel,loop);
    const Id old = m.Expr(m.U32,Op::OpPhi,start,pre,zero,latch);
    m.Emit(Op::OpLoopMerge,done,latch,spv::LoopControlMask::MaskNone);
    m.Emit(Op::OpBranch,update);
    m.Emit(Op::OpLabel,update);
    Id next;
    if (width) next = m.Expr(m.U32,Op::OpBitFieldInsert,old,operand,shift,width);
    else if (op == 3) next = m.Select(m.Compare(Op::OpUGreaterThanEqual,old,operand),zero,Plus(old,one));
    else if (op == 4) {
        const Id reset = Combine(Inv(Test(old)),1,m.Compare(Op::OpUGreaterThan,old,operand));
        next = m.Select(reset,operand,Minus(old,one));
    } else {
        const auto a = work ? ToF(old) : Flush(ToF(old));
        const auto b = work ? ToF(operand) : Flush(ToF(operand));
        const auto sum = m.Precise(m.Binary(Op::OpFAdd,a,b));
        next = ToU(work ? sum : Flush(sum));
    }
    const auto observed = m.Effect(m.U32,Op::OpAtomicCompareExchange,ptr,scope,acq_rel,acquire,next,old);
    m.Emit(Op::OpBranchConditional,m.Compare(Op::OpIEqual,observed,old),done,latch);
    m.Emit(Op::OpLabel,latch);
    m.Emit(Op::OpBranch,loop);
    m.ClosePhi(old,observed);
    m.Emit(Op::OpLabel,done);
    return old;
}

void Translation::Atomic() {
    const auto op = ins.Opcode();
    const bool pop_inc = op == 0xf8c && ins.U<87,4>() == 10 && ins.D() == 255;
    if (op == 0xf8c && !pop_inc) { Reject("shared collective"); return; }
    const bool work = pop_inc || op == 0x38c || op == 0x38d || op == 0x98c;
    const bool reduction = op == 0x98e;
    const bool cmp = op == 0x38d || op == 0x3a9;
    const auto kind = ins.U<73,3>();
    const auto fn = pop_inc ? 0u : reduction ? ins.U<87,3>() : ins.U<87,4>();
    const bool sign = kind == 1 || kind == 5;
    const bool wide = kind == 2 || kind == 5;
    if (kind == 4 || kind >= 6 || (kind == 3 && fn) ||
        (wide && (fn == 3 || fn == 4)) || (!cmp && fn > 8)) {
        Reject("atomic format"); return;
    }
    if (!work && !reduction && ins.U<81,3>() != 7) { Reject("atomic status"); return; }
    const auto addr = A();
    const auto extra = ins.Bit<91>() ? Read(ins.U<64,6>(),true) : Value{zero};
    const bool pair = !work && ins.Bit<91>() && (reduction ? ins.Bit<90>() : ins.Bit<70>()) &&
                      addr.Tagged() && ins.A() != 255;
    uint32_t source = !pair && ins.Bit<72>() && extra.Tagged() ? extra.source : addr.source;
    if (!work && source == Value::None) {
        if (ins.Bit<91>() && ins.U<64,6>() < 62u) {
            const Value u_lo = Read(ins.U<64,6>(), true);
            const Value u_hi = Read(ins.U<64,6>() + 1u, true);
            if (m.Known(u_lo.id) && m.Known(u_hi.id)) {
                const uint64_t va = uint64_t(m.Bits(u_lo.id)) | (uint64_t(m.Bits(u_hi.id)) << 32);
                if (va >= 0x100000ull && (va >> 32) < 0x100u) source = FixedVaBase(va);
            }
        }
        if (source == Value::None && ins.A() < 254u) {
            const Value g_hi = Read(ins.A() + 1u);
            if (m.Known(addr.id) && m.Known(g_hi.id)) {
                const uint64_t va = uint64_t(m.Bits(addr.id)) | (uint64_t(m.Bits(g_hi.id)) << 32);
                if (va >= 0x100000ull && (va >> 32) < 0x100u) source = FixedVaBase(va);
            }
        }
    }
    if (!work && source == Value::None) { Reject("unresolved atomic address"); return; }
    const auto displacement = ins.I<40,24>();
    const auto stride = work ? ins.U<78,2>() : 0;
    const Id low = stride ? Shl(addr.id,K(stride+1)) : addr.id;
    const Id byte = Plus(Plus(low,pair ? zero : extra.id),K(uint32_t(displacement)));
    const auto block = work ? Scratch(Storage::Workgroup) : 0;
    if (Failed()) return;
    const auto active = m.current;
    Id join = 0;
    if (guard != m.True) {
        const Id enter = m.Fresh();
        join = m.Fresh();
        m.Emit(Op::OpSelectionMerge,join,spv::SelectionControlMask::MaskNone);
        m.Emit(Op::OpBranchConditional,guard,enter,join);
        m.Emit(Op::OpLabel,enter);
    }
    const auto scope = K(work ? 2 : 1);
    const auto sem = K(work ? 0x108 : 0x48);
    const auto type = wide ? m.U64() : m.U32;
    if (wide) m.Require(Capability::Int64Atomics);
    const auto read = [&](unsigned index) {
        const Id lo = Read(index).id;
        return wide ? Pair(lo,Read(index+1).id) : lo;
    };
    // One increment per active invocation sums to the population at each
    // shared address. This lowering is only used with a discarded old value.
    const auto arg = pop_inc ? one : read(ins.B());
    const auto replacement = cmp ? read(ins.C()) : zero;
    unsigned choices = 0;
    const auto apply = [&](auto&& self, uint32_t key) -> Id {
        if (!work && (key & Choice)) {
            if (++choices>32) { Reject("atomic selection depth"); return zero; }
            const auto node=base_choices[key&~Choice];
            const auto left=m.Fresh(), right=m.Fresh(), merge=m.Fresh();
            m.Emit(Op::OpSelectionMerge,merge,spv::SelectionControlMask::MaskNone);
            m.Emit(Op::OpBranchConditional,node.condition,left,right);
            m.Emit(Op::OpLabel,left);
            const auto x=self(self,node.yes), a=m.current;
            if (Failed()) return zero;
            m.Emit(Op::OpBranch,merge);
            m.Emit(Op::OpLabel,right);
            const auto y=self(self,node.no), b=m.current;
            if (Failed()) return zero;
            m.Emit(Op::OpBranch,merge);
            m.Emit(Op::OpLabel,merge);
            return reduction ? zero : m.Expr(type,Op::OpPhi,x,a,y,b);
        }
        const Id ptr = work ? ScratchWord(Storage::Workgroup,block,byte,wide) :
                              StorageWord(key,byte,true,displacement,wide ? 8u : 4u,true);
        if (Failed()) return zero;
        if (cmp) return m.Effect(type,Op::OpAtomicCompareExchange,ptr,scope,sem,
                                 K(work ? 0x102 : 0x42),replacement,arg);
        if (kind == 3 || fn == 3 || fn == 4)
            return UpdateWord(ptr,work ? Storage::Workgroup : Storage::StorageBuffer,arg,fn);
        const Op ops[]{Op::OpAtomicIAdd,sign ? Op::OpAtomicSMin : Op::OpAtomicUMin,
                       sign ? Op::OpAtomicSMax : Op::OpAtomicUMax,Op::OpNop,Op::OpNop,
                       Op::OpAtomicAnd,Op::OpAtomicOr,Op::OpAtomicXor,Op::OpAtomicExchange};
        return m.Effect(type,ops[fn],ptr,scope,sem,arg);
    };
    const Id result=apply(apply,source);
    if (Failed() || (reduction && !join)) return;
    Id lo = wide ? Half(result,0) : result;
    Id hi = wide ? Half(result,1) : zero;
    if (join) {
        const Id tail = m.current;
        m.Emit(Op::OpBranch,join);
        m.Emit(Op::OpLabel,join);
        if (!reduction) {
            lo = m.Expr(m.U32,Op::OpPhi,lo,tail,Read(ins.D()).id,active);
            if (wide) hi = m.Expr(m.U32,Op::OpPhi,hi,tail,Read(ins.D()+1).id,active);
        }
        guard = m.True;
    }
    if (reduction) return;
    Dest(lo);
    if (wide) Write(ins.D()+1,{hi});
}

} // namespace mariachii::shader::native
