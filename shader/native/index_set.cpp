// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "shader/native/translate.h"

#include <algorithm>

namespace mariachii::shader::native {
namespace {

struct Indices {
    std::array<uint32_t,32> data;
    unsigned used = 0;
    bool Insert(uint32_t x) {
        if (std::find(data.begin(),data.begin()+used,x) != data.begin()+used) return true;
        if (used == data.size()) return false;
        data[used++] = x;
        return true;
    }
};

bool BoundRange(const Module& m, Id v, uint32_t& lo, uint32_t& hi, unsigned depth) {
    if (depth >= 16 || m.Open(v)) return false;
    if (m.Known(v)) { lo = hi = m.Bits(v); return true; }
    const auto args = m.Inputs(v);
    const auto op = m.Operation(v);
    if (op == Op::OpBitwiseAnd) {
        for (size_t i = 0; i < 2; ++i) {
            if (!m.Known(args[i])) continue;
            const uint32_t mask = m.Bits(args[i]);
            uint32_t alo = 0, ahi = mask;
            if (BoundRange(m, args[1 - i], alo, ahi, depth + 1)) ahi = std::min(ahi, mask);
            lo = 0;
            hi = std::min(mask, ahi);
            return true;
        }
        return false;
    }
    if (op == Op::OpIAdd) {
        uint32_t al = 0, ah = 0, bl = 0, bh = 0;
        if (!BoundRange(m, args[0], al, ah, depth + 1) ||
            !BoundRange(m, args[1], bl, bh, depth + 1)) return false;
        if (uint64_t(ah) + uint64_t(bh) > 0xffffffffull) return false;
        lo = al + bl; hi = ah + bh;
        return true;
    }
    if (op == Op::OpISub) {
        uint32_t al = 0, ah = 0, bl = 0, bh = 0;
        if (!BoundRange(m, args[0], al, ah, depth + 1) ||
            !BoundRange(m, args[1], bl, bh, depth + 1) || al < bh) return false;
        lo = al - bh; hi = ah - bl;
        return true;
    }
    if (op == Op::OpShiftRightLogical && m.Known(args[1]) && m.Bits(args[1]) < 32) {
        uint32_t al = 0, ah = 0;
        if (!BoundRange(m, args[0], al, ah, depth + 1)) return false;
        const uint32_t s = m.Bits(args[1]);
        lo = al >> s; hi = ah >> s;
        return true;
    }
    if (op == Op::OpShiftLeftLogical && m.Known(args[1]) && m.Bits(args[1]) < 32) {
        uint32_t al = 0, ah = 0;
        if (!BoundRange(m, args[0], al, ah, depth + 1)) return false;
        const uint32_t s = m.Bits(args[1]);
        if ((uint64_t(ah) << s) > 0xffffffffull) return false;
        lo = al << s; hi = ah << s;
        return true;
    }
    if (op == Op::OpSelect) {
        uint32_t tl = 0, th = 0, fl = 0, fh = 0;
        if (!BoundRange(m, args[1], tl, th, depth + 1) ||
            !BoundRange(m, args[2], fl, fh, depth + 1)) return false;
        lo = std::min(tl, fl); hi = std::max(th, fh);
        return true;
    }
    return false;
}

// Enumerate only provably bounded choices. Over-approximating a correlated
// pair of inputs is safe because the shader still tests the actual index.
bool Enumerate(const Module& m, Id v, Indices& out, unsigned depth, unsigned& left) {
    if (depth >= 48 || !left || m.Open(v)) return false;
    --left;
    if (m.Known(v)) return out.Insert(m.Bits(v));
    const auto args = m.Inputs(v);
    const auto op = m.Operation(v);
    if (op == Op::OpPhi) {
        // Loop-invariant values can pass through a cycle of header and
        // selection phis. Follow each once and bound *all* external inputs.
        std::array<Id,128> work;
        work[0] = v;
        unsigned used = 1;
        for (unsigned j=0; j<used; ++j) {
            const auto edges = m.Inputs(work[j]);
            for (size_t k=0; k<edges.size(); k+=2) {
                const Id edge = edges[k];
                if (m.Open(edge)) return false;
                if (m.Operation(edge)!=Op::OpPhi) {
                    if (!Enumerate(m,edge,out,depth+1,left)) return false;
                } else if (std::find(work.begin(),work.begin()+used,edge)==work.begin()+used) {
                    if (used==work.size()) return false;
                    work[used++]=edge;
                }
            }
        }
        return out.used>0;
    }
    if (op == Op::OpSelect) {
        const auto yes = m.IfTrue(args[1],args[0]);
        const auto no = m.Operation(args[0])==Op::OpLogicalNot ?
                        m.IfTrue(args[2],m.Inputs(args[0])[0]) : args[2];
        return Enumerate(m,yes,out,depth+1,left) && Enumerate(m,no,out,depth+1,left);
    }
    if (op==Op::OpShiftRightLogical && m.Known(args[1]) && m.Bits(args[1])<32) {
        const uint32_t s = m.Bits(args[1]);
        if (m.Operation(args[0])==Op::OpBitwiseAnd) {
            const auto mask=m.Inputs(args[0]);
            for (const auto word:mask) {
                if (!m.Known(word)) continue;
                const auto upper=m.Bits(word)>>s;
                if (upper>=out.data.size()) return false;
                for (unsigned i=0;i<=upper;++i) if ((i&upper)==i && !out.Insert(i)) return false;
                return true;
            }
        }
        uint32_t lo = 0, hi = 0;
        if (BoundRange(m, args[0], lo, hi, 0)) {
            const uint32_t rlo = lo >> s, rhi = hi >> s;
            if (rhi >= rlo && (rhi - rlo) < out.data.size()) {
                for (uint32_t i = rlo; i <= rhi; ++i)
                    if (!out.Insert(i)) return false;
                return true;
            }
        }
    }
    if (op!=Op::OpIAdd && op!=Op::OpISub && op!=Op::OpIMul && op!=Op::OpShiftLeftLogical)
        return false;
    Indices a,b;
    if (!Enumerate(m,args[0],a,depth+1,left) || !Enumerate(m,args[1],b,depth+1,left)) return false;
    for (unsigned i=0; i<a.used; ++i) for (unsigned j=0; j<b.used; ++j) {
        const auto x=a.data[i], y=b.data[j];
        if (op==Op::OpShiftLeftLogical && y>=32) return false;
        if (!out.Insert(op==Op::OpIAdd ? x+y : op==Op::OpISub ? x-y :
                        op==Op::OpIMul ? x*y : x<<y)) return false;
    }
    return true;
}

} // namespace

Id Translation::SingleLiteral(Id id) {
    if (m.Known(id)) return id;
    Indices values;
    unsigned left=256;
    if (Enumerate(m,id,values,0,left) && values.used==1) return K(values.data[0]);
    return id;
}

uint32_t Translation::PackedBase(uint32_t source) {
    if (source==Value::None || (source&(Indirect|FixedVa))) return Value::None;
    if (!(source&Choice)) return (source & CbufTablePtr) ? (source | Table) : (source | Packed);
    const auto branch=base_choices[source&~Choice];
    const auto yes=PackedBase(branch.yes), no=PackedBase(branch.no);
    if (yes==Value::None || no==Value::None) return Value::None;
    return SelectBase(branch.condition,{one,yes},{one,no});
}

uint32_t Translation::ConstantBase(Id index, unsigned bank, unsigned offset) {
    Indices values;
    unsigned left = 256;
    const auto key = [&](uint32_t delta) { return (bank<<16) | ((offset+delta)&65535); };
    if (!Enumerate(m,m.IfTrue(index,guard),values,0,left) || !values.used) return Table | (bank<<16);
    for (unsigned j=0; j<values.used; ++j)
        if ((key(values.data[j])&3) || (key(values.data[j])&65535)>65528) return Table | (bank<<16);
    uint32_t selected = key(values.data[0]);
    for (unsigned i=1; i<values.used; ++i) {
        const auto cond = m.Compare(Op::OpIEqual,index,K(values.data[i]));
        selected = SelectBase(cond,{index,key(values.data[i])},{index,selected});
    }
    return selected;
}

} // namespace mariachii::shader::native
