// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "shader/native/translate.h"

#include <algorithm>

namespace mariachii::shader::native {

// Keep each predecessor's register file until the loop merge. Executing
// post-loop work on a break edge would lose reconvergence with the latch.
void Translation::Escape(uint32_t target) {
    const Id condition = BranchTest();
    if (condition == m.False) return;
    exits.push_back({m.current,target,regs});
    if (condition == m.True) {
        m.Emit(Op::OpBranch,enclosing.leave);
        terminated = true;
        return;
    }
    const auto next = m.Fresh();
    m.Emit(Op::OpSelectionMerge,next,spv::SelectionControlMask::MaskNone);
    m.Emit(Op::OpBranchConditional,condition,enclosing.leave,next);
    m.Emit(Op::OpLabel,next);
    m.DomPush(next);
}

uint32_t Translation::Common(uint32_t x, uint32_t y) const {
    while (x != y) {
        auto& lower = x < y ? x : y;
        if (lower/16 >= postdom.size() || postdom[lower/16] <= lower/16)
            return UINT32_MAX;
        lower = postdom[lower/16]*16;
    }
    return x;
}

uint32_t Translation::CollectExits(const Fetch& fetch, size_t start, uint32_t end, unsigned depth) {
    const auto count = exits.size()-start;
    if (count > MaxArms) { Reject("loop exit count"); return end; }
    const auto paths = std::span(exits).subspan(start);
    Id pairs[MaxArms*2]{};
    uint32_t targets[MaxArms]{};
    uint32_t join = end;
    size_t unique = 0;
    for (size_t i = 0; i < count; ++i) {
        pairs[2*i+1] = paths[i].label;
        const auto dest = paths[i].target;
        if (std::find(targets,targets+unique,dest) == targets+unique) targets[unique++] = dest;
        join = Common(join,dest);
        if (join > function_limit) { Reject("loop exit convergence"); return end; }
    }
    const auto merge = [&](Id type, Id initial, auto extract) {
        bool different = false;
        for (size_t i = 0; i < count; ++i) {
            const Id id = extract(paths[i]);
            pairs[2*i] = id ? id : initial;
            different |= pairs[2*i] != pairs[0];
        }
        return different ? m.Phi(type,std::span(pairs,count*2)) : pairs[0];
    };
    for (size_t r = 0; r < regs.r.size(); ++r) {
        const Value first = paths[0].state.r[r];
        bool same = true;
        bool set = false;
        const Id id = merge(m.U32,zero,[&](const ExitPath& path) {
            const Value v = path.state.r[r];
            same &= first.source == v.source && first.secondary == v.secondary && first.condition == v.condition;
            set |= v.id != 0;
            return v.id;
        });
        regs.r[r] = same ? first : Value{};
        regs.r[r].id = set ? id : 0;
    }
    for (size_t p = 0; p < regs.p.size(); ++p)
        regs.p[p] = merge(m.Bool,m.False,[&](const ExitPath& path) { return path.state.p[p]; });
    const Id address = merge(m.U32,zero,[&](const ExitPath& path) { return K(path.target); });
    // An inner break may leave both loops. Never duplicate the enclosing
    // latch as post-loop code when the two destinations meet further on.
    if (enclosing.leave) join = std::min(join,enclosing.end);
    exits.resize(start);
    if (unique > 1) ExitArms(fetch,address,std::span(targets,unique),join,depth+1);
    return join;
}

void Translation::ExitArms(const Fetch& fetch, Id address, std::span<const uint32_t> targets,
                           uint32_t stop, unsigned depth) {
    const auto arm = [&] {
        if (enclosing.leave && targets.front() > enclosing.end) {
            exits.push_back({m.current,targets.front(),regs});
            m.Emit(Op::OpBranch,enclosing.leave);
            terminated = true;
        } else Region(fetch,targets.front(),stop,depth+1);
    };
    if (targets.size() == 1) {
        arm();
        return;
    }
    const auto match = m.Compare(Op::OpIEqual,address,K(targets.front()));
    const Id lhs = m.Fresh(), rhs = m.Fresh(), join = m.Fresh();
    const auto index = saved.size();
    saved.push_back(regs);
    m.DomPush(m.current);
    const size_t arm_mark = m.DomMark();
    m.Emit(Op::OpSelectionMerge,join,spv::SelectionControlMask::MaskNone);
    m.Emit(Op::OpBranchConditional,match,lhs,rhs);
    m.Emit(Op::OpLabel,lhs);
    m.DomPush(lhs);
    arm();
    m.DomPop(arm_mark);
    if (Failed()) return;
    const Id l_exit = terminated ? 0 : m.current;
    if (l_exit) m.Emit(Op::OpBranch,join);
    std::swap(saved[index],regs);
    terminated = false;
    m.Emit(Op::OpLabel,rhs);
    m.DomPush(rhs);
    ExitArms(fetch,address,targets.subspan(1),stop,depth+1);
    m.DomPop(arm_mark);
    if (Failed()) return;
    const Id r_exit = terminated ? 0 : m.current;
    if (r_exit) m.Emit(Op::OpBranch,join);
    m.Emit(Op::OpLabel,join);
    m.DomPush(join);
    if (l_exit && r_exit) Join(l_exit,saved[index],r_exit,regs);
    else if (l_exit) regs = saved[index];
    else if (!r_exit) m.Emit(Op::OpUnreachable);
    terminated = !l_exit && !r_exit;
    saved.pop_back();
}

} // namespace mariachii::shader::native
