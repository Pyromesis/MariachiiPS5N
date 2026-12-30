// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "shader/native/translate.h"

namespace mariachii::shader::native {

void Translation::PredicateLogic() {
    const Id x = Predicate(ins.U<87,4>(),uniform);
    const Id y = Predicate(ins.U<77,4>(),uniform);
    const Id z = Predicate(ins.U<68,4>(),uniform || ins.Bit<67>());
    const auto eval = [&](unsigned lut) {
        auto bit = [&](unsigned i) { return lut & (1u << i) ? m.True : m.False; };
        auto pair = [&](unsigned i) { return m.Select(z,bit(i+1),bit(i)); };
        return m.Select(x,m.Select(y,pair(6),pair(4)),m.Select(y,pair(2),pair(0)));
    };
    SetPredicate(ins.U<81,3>(),eval(ins.U<64,3>() | (ins.U<72,5>() << 3)));
    SetPredicate(ins.U<84,3>(),eval(ins.D()));
}

void Translation::Permute() {
    const auto a = A().id, b = B().id, c = C().id;
    const auto mode = ins.U<72,3>();
    if (mode == 7) { Reject("permutation mode"); return; }
    Id result = zero;
    for (unsigned i = 0; i != 4; ++i) {
        Id n = And(b,K(3));
        switch (mode) {
        case 0: n = And(Shr(b,K(4*i)),K(15)); break;
        case 1: n = Plus(n,K(i)); break;
        case 2: n = And(Minus(n,K(i)),K(7)); break;
        case 3: break;
        case 4: n = m.Ext(m.U32,GLSLstd450UMax,n,K(i)); break;
        case 5: n = m.Ext(m.U32,GLSLstd450UMin,n,K(i)); break;
        case 6: n = Plus(And(n,K(2)),K(i&1)); break;
        default: return;
        }
        const Id word = m.Select(Test(And(n,K(4))),c,a);
        const auto octet = Shr(word,Shl(And(n,K(3)),K(3)));
        const Id data = And(octet,K(255));
        const Id sign = m.Select(Test(And(octet,K(128))),K(255),zero);
        result = Or(result,Shl(m.Select(Test(And(n,K(8))),sign,data),K(8*i)));
    }
    Dest(result);
}

void Translation::Warp() {
    // A predicate changes participation in votes and shuffles. A select
    // after a full-wave operation would still include the inactive lanes.
    if (guard != m.True) {
        const auto index = saved.size();
        saved.push_back(regs);
        const Id active = m.Fresh(), skip = m.current, join = m.Fresh();
        m.DomPush(skip);
        const size_t arm_mark = m.DomMark();
        m.Emit(Op::OpSelectionMerge,join,spv::SelectionControlMask::MaskNone);
        m.Emit(Op::OpBranchConditional,guard,active,join);
        m.Emit(Op::OpLabel,active);
        m.DomPush(active);
        const auto selected = guard;
        guard = m.True;
        Warp();
        m.DomPop(arm_mark);
        const Id tail = m.current;
        m.Emit(Op::OpBranch,join);
        m.Emit(Op::OpLabel,join);
        m.DomPush(join);
        const bool transfer = ins.Opcode() == 0x3c2 && ins.D() < 63;
        const unsigned reg = 256+(ins.D()&63);
        const auto moved = regs.r[reg];
        Join(skip,saved[index],tail,regs,selected);
        if (transfer && moved.Tagged()) {
            const auto prior = saved[index].r[reg];
            auto& merged = regs.r[reg];
            if (prior.Tagged() && (!prior.condition || prior.condition == (guard_key ^ 0x80000000u))) {
                merged.source = SelectBase(selected,moved,prior);
                merged.condition = 0;
            } else {
                merged.source = moved.source;
                merged.condition = guard_key;
            }
        }
        saved.pop_back();
        return;
    }
    const auto single_warp_compute = [&]() {
        if (Stage() != ProgramStage::Compute || !input_.env) return false;
        const auto* wg = input_.env->workgroup_size;
        return wg[0] && wg[1] && wg[2] && wg[0] <= 32u && wg[1] <= 32u && wg[2] <= 32u &&
               wg[0] * wg[1] * wg[2] <= 32u;
    };
    if (ins.Opcode() == 0x941) {
        if (single_warp_compute()) {
            bool has_smem = (shared != 0), has_bar = false;
            const Fetch fetch(input_.program);
            const uint32_t limit = function_limit
                                       ? function_limit
                                       : Word(std::min<size_t>(input_.program.size, 1u << 20));
            for (uint32_t off = 0; off < limit; off += 16) {
                Instruction op;
                if (!fetch.Get(off, op)) break;
                const uint32_t opc = op.Opcode();
                if (opc == 0x384 || opc == 0x984 || opc == 0x388 || opc == 0x988 || opc == 0xfae) has_smem = true;
                if (opc == 0xb1d) { has_bar = true; break; }
            }
            if (has_smem && !has_bar) {
                m.Emit(Op::OpMemoryBarrier, K(Word(spv::Scope::Workgroup)), K(0x108));
            }
        }
        return;
    }
    if (ins.Opcode() == 0x948 || ins.Opcode() == 0x348) {
        if (ins.Opcode() == 0x948 && ins.words[1] != UINT32_MAX) { Reject("masked subgroup sync"); return; }
        if (single_warp_compute()) {
            m.Emit(Op::OpMemoryBarrier, K(Word(spv::Scope::Workgroup)), K(0x108));
        } else if (Stage() == ProgramStage::Fragment) {
            m.Require(Capability::GroupNonUniform);
            const auto scope = K(Word(spv::Scope::Subgroup));
            // Fragment shaders have no WorkgroupMemory; pure read-only fragment shaders using
            // WARPSYNC 0xffffffff for branch reconvergence after divergent TEX need only execution
            // convergence (MemorySemantics=None), avoiding heavy RDNA2 memory-barrier stalls.
            bool has_mem_wr = false;
            const Fetch fetch(input_.program);
            const uint32_t limit = function_limit
                                       ? function_limit
                                       : Word(std::min<size_t>(input_.program.size, 1u << 20));
            for (uint32_t off = 0; off < limit; off += 16) {
                Instruction op;
                if (!fetch.Get(off, op)) break;
                const uint32_t opc = op.Opcode();
                if (opc == 0x386 || opc == 0x986 || opc == 0x385 || opc == 0x985 ||
                    opc == 0x38c || opc == 0x98c ||
                    opc == 0x38d || opc == 0x98d || opc == 0x3a8 || opc == 0x9a8 ||
                    opc == 0x593 || opc == 0x394 || opc == 0x59f || opc == 0x3a0 ||
                    opc == 0xb9b || opc == 0x99c || opc == 0xb9d || opc == 0x99e ||
                    opc == 0xf9b || opc == 0xf9d) {
                    has_mem_wr = true;
                    break;
                }
            }
            m.Emit(Op::OpControlBarrier, scope, scope, K(has_mem_wr ? 0x848u : 0u));
        } else {
            m.Require(Capability::GroupNonUniform);
            const auto scope = K(Word(spv::Scope::Subgroup));
            m.Emit(Op::OpControlBarrier, scope, scope, K(0x948));
        }
        return;
    }
    m.Require(Capability::GroupNonUniform);
    const auto scope = K(Word(spv::Scope::Subgroup));
    const Id host_lane = StateId(spv::BuiltIn::SubgroupLocalInvocationId);
    auto active_ballot_vec = [&]() -> Id {
        m.Require(Capability::GroupNonUniformBallot);
        if (warp_ballot_label_ != m.current) {
            warp_ballot_label_ = m.current;
            warp_active_ballot_ = m.Expr(m.Vector(m.U32,4),Op::OpGroupNonUniformBallot,scope,m.True);
            warp_first_lane_ = 0;
        }
        return warp_active_ballot_;
    };
    auto ballot = [&](Id p) {
        m.Require(Capability::GroupNonUniformBallot);
        const Id words = (p == m.True)
                             ? active_ballot_vec()
                             : m.Expr(m.Vector(m.U32,4),Op::OpGroupNonUniformBallot,scope,p);
        return m.Select(Test(And(host_lane,K(32))),
                        m.Extract(m.U32,words,1),
                        m.Extract(m.U32,words,0));
    };
    auto cached_first_lane = [&]() -> Id {
        if (warp_ballot_label_ == m.current && warp_first_lane_) return warp_first_lane_;
        const Id active = ballot(m.True);
        const Id first = m.Cast(m.U32,m.Ext(m.S32,GLSLstd450FindILsb,active));
        warp_first_lane_ = Or(And(host_lane,K(~31u)),And(first,K(31)));
        return warp_first_lane_;
    };
    switch (ins.Opcode()) {
    case 0x3c2: {
        m.Require(Capability::GroupNonUniformShuffle);
        auto v = A();
        v.id = m.Expr(m.U32,Op::OpGroupNonUniformShuffle,scope,v.id,cached_first_lane());
        if (ins.U<81,3>() != 7) { Reject("uniform transfer predicate"); return; }
        Write(ins.D(),v,true);
        break;
    }
    case 0x3c4: {
        m.Require(Capability::GroupNonUniformShuffle);
        m.Require(Capability::GroupNonUniformBallot);
        const auto mode = ins.U<78,3>();
        if (mode > 5) { Reject("subgroup reduction"); return; }
        const bool sign = mode >= 4 && ins.Bit<73>();
        const Id type = sign ? m.S32 : m.U32;
        Id acc = sign ? ToI(A().id) : A().id;
        const Id active_ballot = active_ballot_vec();
        for (unsigned step = 1; step <= 16; step <<= 1) {
            const Id peer = Xor(host_lane,K(step));
            const Id peer_active = m.Expr(m.Bool,Op::OpGroupNonUniformBallotBitExtract,scope,active_ballot,peer);
            const Id safe_peer = m.Select(peer_active,peer,host_lane);
            const Id other = m.Expr(type,Op::OpGroupNonUniformShuffle,scope,acc,safe_peer);
            Id combined = zero;
            switch (mode) {
            case 0: combined = m.Binary(Op::OpBitwiseAnd,acc,other); break;
            case 1: combined = m.Binary(Op::OpBitwiseOr,acc,other); break;
            case 2: combined = m.Binary(Op::OpBitwiseXor,acc,other); break;
            case 3: combined = m.Binary(Op::OpIAdd,acc,other); break;
            case 4: combined = m.Ext(type,sign ? GLSLstd450SMin : GLSLstd450UMin,acc,other); break;
            default: combined = m.Ext(type,sign ? GLSLstd450SMax : GLSLstd450UMax,acc,other); break;
            }
            acc = m.Select(peer_active,combined,acc);
        }
        Write(ins.D(),{ToU(acc)},true);
        break;
    }
    case 0x806:
    case 0x886: {
        const bool ur = ins.Opcode() == 0x886;
        const Id p = Predicate(ins.U<87,4>());
        const Id mask = ballot(p);
        Write(ins.D(),{mask},ur);
        const auto fn = ins.U<72,2>();
        if (fn == 3) { Reject("vote mode"); return; }
        Id pred;
        if (fn == 0) pred = m.Compare(Op::OpIEqual,ballot(Inv(p)),zero);
        else if (fn == 1) pred = Test(mask);
        else pred = Combine(m.Compare(Op::OpIEqual,mask,zero),1,
                            m.Compare(Op::OpIEqual,ballot(Inv(p)),zero));
        SetPredicate(ins.U<81,3>(),pred);
        break;
    }
    case 0x3a1: {
        const bool wide = ins.Bit<73>();
        const Id words[]{A().id,Read(ins.A()+1).id};
        Id mask = ballot(m.True);
        if (ins.Bit<79>()) {
            for (unsigned j = 0; j < (wide ? 2u : 1u); ++j) {
                for (unsigned bit = 0; bit < 32; ++bit) {
                    const Id test = Test(And(words[j],K(1u<<bit)));
                    const Id votes = ballot(test);
                    mask = And(mask,m.Select(test,votes,Not(votes)));
                }
            }
        } else {
            m.Require(Capability::GroupNonUniformShuffle);
            const Id first = m.Cast(m.U32,m.Ext(m.S32,GLSLstd450FindILsb,mask));
            const Id first_lane = Or(And(host_lane,K(~31u)),And(first,K(31)));
            auto same = [&](Id x) {
                const Id head = m.Expr(m.U32,Op::OpGroupNonUniformShuffle,scope,x,first_lane);
                return m.Compare(Op::OpIEqual,ballot(m.Compare(Op::OpINotEqual,x,head)),zero);
            };
            const auto ok = wide ? Combine(same(words[0]),0,same(words[1])) : same(words[0]);
            SetPredicate(ins.U<81,3>(),ok);
            mask = m.Select(ok,mask,zero);
        }
        Dest(mask);
        break;
    }
    default: {
        m.Require(Capability::GroupNonUniformShuffle);
        m.Require(Capability::GroupNonUniformBallot);
        const Id lane = And(host_lane,K(31));
        const auto right = ins.Opcode() == 0xf89 || ins.Opcode() == 0x989 ? K(ins.U<53,5>()) :
                           And(Read(ins.B()).id,K(31));
        const auto control = ins.Opcode() == 0xf89 || ins.Opcode() == 0x589 ? K(ins.U<40,13>()) :
                             Read(ins.C()).id;
        const auto segment = And(Shr(control,K(8)),K(31));
        const auto base = And(lane,segment);
        const auto limit = Or(base,And(And(control,K(31)),Not(segment)));
        const auto kind = ins.U<58,2>();
        const auto target = kind == 0 ? Or(base,And(right,Not(segment))) :
                            kind == 1 ? Minus(lane,right) : kind == 2 ? Plus(lane,right) : Xor(lane,right);
        const auto valid = kind == 1 ? Combine(m.Compare(Op::OpUGreaterThanEqual,lane,right),0,
                                               m.Compare(Op::OpUGreaterThanEqual,target,limit)) :
                                       m.Compare(Op::OpULessThanEqual,target,limit);
        SetPredicate(ins.U<81,3>(),valid);
        const Id host_target = Or(And(host_lane,K(~31u)),And(target,K(31)));
        const Id active_ballot = active_ballot_vec();
        const Id target_active = m.Expr(m.Bool,Op::OpGroupNonUniformBallotBitExtract,scope,active_ballot,host_target);
        const Id safe_target = m.Select(Combine(valid,0,target_active),host_target,host_lane);
        const Value src = A();
        const Id src_val = src.id;
        const Id shuffled = m.Expr(m.U32,Op::OpGroupNonUniformShuffle,scope,src_val,safe_target);
        Dest({m.Select(valid,m.Select(target_active,shuffled,zero),src_val),
              src.Tagged() ? src.source : Value::None});
        break;
    }
    }
}

} // namespace mariachii::shader::native
