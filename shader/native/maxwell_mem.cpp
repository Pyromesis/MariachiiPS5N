// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only


#include "shader/native/maxwell_internal.h"

namespace mariachii::shader::native::maxwell_detail {

// -----------------------------------------------------------------------------
// Stage I/O, System Registers, Memory & Resources
// -----------------------------------------------------------------------------
Id MaxwellTranslator::StateId(Builtin kind, int component) {
    if (kind == Builtin::BaseInstance || kind == Builtin::BaseVertex || kind == Builtin::DrawIndex) {
        m.Require(Capability::DrawParameters);
    }
    const auto slot = kind == Builtin::BaseVertex ? 253u
                    : kind == Builtin::BaseInstance ? 254u
                    : kind == Builtin::DrawIndex ? 255u
                    : Word(kind);
    if (slot >= builtins.size()) { Reject("built-in index"); return zero; }
    const Id type = component < 0 ? m.U32 : m.Vector(m.U32, 3);
    auto& var = builtins[slot];
    if (!var) {
        var = m.Builtin(kind, type);
        if (Stage() == ProgramStage::Fragment) m.Decorate(var, Decoration::Flat);
    }
    const Id value = m.Expr(type, Op::OpLoad, var);
    return component < 0 ? value : m.Extract(m.U32, value, unsigned(component));
}

Id MaxwellTranslator::GraphicsRegister(unsigned index) {
    if (io.input_vertices && index == 0x1d) return K(io.input_vertices << 16);
    if ((Stage() == ProgramStage::Geometry || Stage() == ProgramStage::TessControl) && index == 0x11)
        return StateId(Builtin::InvocationId);
    if (Stage() == ProgramStage::Fragment) {
        if (index == 0x13) {
            if (!io.helper) io.helper = m.Builtin(Builtin::HelperInvocation, m.Bool);
            return m.Select(m.Expr(m.Bool, Op::OpLoad, io.helper), K(UINT32_MAX), zero);
        }
        if (index == 0x12) {
            return m.Real((input_.env && input_.env->y_negate) ? -1.0f : 1.0f);
        }
    }
    if (Stage() == ProgramStage::Vertex && (index == 0x1e || index == 0x1f)) {
        return K(0x3f800000u);
    }
    if (index == 0x1c) return zero; // SR_AFFINITY
    Reject("graphics system register");
    return zero;
}

Id MaxwellTranslator::SystemRegister(unsigned index) {
    if (index == 255u) return zero;
    if (index >= 0x21 && index <= 0x23) return StateId(Builtin::LocalInvocationId, int(index) - 0x21);
    if (index >= 0x25 && index <= 0x27) return StateId(Builtin::WorkgroupId, int(index) - 0x25);
    if (index == 0x20) {
        return Or(StateId(Builtin::LocalInvocationId, 0),
                  Or(Shl(StateId(Builtin::LocalInvocationId, 1), K(16)),
                     Shl(StateId(Builtin::LocalInvocationId, 2), K(26))));
    }
    if (index == 0 || (index >= 0x38 && index <= 0x3c)) {
        m.Require(Capability::GroupNonUniform);
        const Id lane = And(StateId(Builtin::SubgroupLocalInvocationId), K(31));
        const Id bit = Shl(one, lane);
        switch (index) {
        case 0x38: return bit;
        case 0x39: return Minus(bit, one);
        case 0x3a: return Or(bit, Minus(bit, one));
        case 0x3b: return Not(Or(bit, Minus(bit, one)));
        case 0x3c: return Neg(bit);
        default: return lane;
        }
    }
    if (Stage() != ProgramStage::Compute) return GraphicsRegister(index);
    Reject("system register");
    return zero;
}

Id MaxwellTranslator::StorageWord(uint32_t key, Id address, bool written, int32_t relative, unsigned elem_bytes,
                                  bool is_atomic) {
    if (key & Choice) { Reject("ambiguous storage base"); return zero; }
    const Indirection* link = (key & Indirect) && key != Value::None ? &indirect[key & ~Indirect] : nullptr;
    const bool table = !link && (key & Table);
    const bool packed = !link && (key & Packed);
    const uint32_t step = table ? kBindlessCbufTableIndirectOffset :
                          packed ? kBindlessCbufIndirectOffset : link ? link->offset : UINT32_MAX;
    const Value tag{0, link ? link->parent : key & ~(Table | Packed)};
    const uint32_t bank = tag.Bank(), offset = tag.Offset();
    const uint32_t location = table ? kBindlessCbufSelfTableOffset : offset;
    if (bank >= uniforms.size() || offset > 65528u || (offset & 3u)) {
        Reject("storage base");
        return zero;
    }
    Resource* buf = nullptr;
    for (auto& res : bindings) {
        if (res.spec.type == 1u && res.spec.cbuf_index == bank && res.spec.cbuf_offset == location &&
            res.spec.indirect_offset == step) {
            buf = &res;
            break;
        }
    }
    if (!buf) {
        const Id block = m.Buffer(m.U32, 0, 4);
        buf = &bindings.emplace_back();
        buf->spec.type = 1u;
        buf->spec.cbuf_index = bank;
        buf->spec.cbuf_offset = location;
        if (table) { Reject("storage table unsupported"); return zero; }
        buf->spec.indirect_offset = step;
        buf->var = m.Variable(Storage::StorageBuffer, block);
        ++out.ssbo_count;
    }
    if (elem_bytes == 8u && !buf->wide_alias) {
        buf->wide_alias = m.Variable(Storage::StorageBuffer, m.Buffer(m.U64(), 0, 8));
    } else if (elem_bytes == 2u && !buf->u16_alias) {
        buf->u16_alias = m.Variable(Storage::StorageBuffer, m.Buffer(m.U16(), 0, 2));
    } else if (elem_bytes == 1u && !buf->u8_alias) {
        buf->u8_alias = m.Variable(Storage::StorageBuffer, m.Buffer(m.U8(), 0, 1));
    }
    const Id var = elem_bytes == 8u ? buf->wide_alias
                 : elem_bytes == 2u ? buf->u16_alias
                 : elem_bytes == 1u ? buf->u8_alias : buf->var;
    const Id elem_ty = elem_bytes == 8u ? m.U64()
                     : elem_bytes == 2u ? m.U16()
                     : elem_bytes == 1u ? m.U8() : m.U32;
    if (written) buf->spec.is_written = true;
    else buf->is_read = true;
    if (is_atomic) {
        buf->is_atomic = true;
        buf->spec.is_written = true;
    }
    if (relative >= 0) {
        buf->spec.sec_shift_left = std::max(buf->spec.sec_shift_left,
                                            uint32_t(relative) + (elem_bytes == 8u ? 8u : 4u));
    }
    Id base;
    if (packed) base = Shl(Ubo(bank, offset).id, K(4));
    else base = And(link ? link->value : Ubo(bank, offset).id, K(~15u));
    const Id diff = Minus(address, base);
    const Id index = elem_bytes == 1u ? diff
                   : Shr(diff, K(elem_bytes == 2u ? 1u : (elem_bytes == 8u ? 3u : 2u)));
    return m.Access(Storage::StorageBuffer, elem_ty, var, zero, index);
}

Id MaxwellTranslator::Scratch(Storage space) {
    const bool work = space == Storage::Workgroup;
    auto& var = work ? shared : local;
    if (!var) {
        const auto* env = input_.env;
        const uint32_t bytes = work ? (env ? env->shared_mem_size : 0xc000u) :
                                      (Stage() == ProgramStage::Compute ? (env ? env->local_mem_size : 0u) :
                                       ((io.header[1] & 0xffffffu) + (io.header[2] & 0xffffffu)));
        if (!bytes || bytes > (work ? 102400u : 524288u)) { Reject("memory bounds"); return zero; }
        if (work && wide_shared) {
            m.Extension("SPV_KHR_workgroup_memory_explicit_layout");
            m.Require(Capability::WorkgroupMemoryExplicitLayoutKHR);
            var = m.Variable(space, m.Buffer(m.U32, (bytes + 3u) / 4u, 4u));
            shared64 = m.Variable(space, m.Buffer(m.U64(), (bytes + 7u) / 8u, 8u));
            m.Decorate(var, Decoration::Aliased);
            m.Decorate(shared64, Decoration::Aliased);
        } else {
            const uint32_t words = (bytes + 3u) / 4u;
            var = m.Variable(space, m.Array(m.U32, words));
            if (!work) local_bytes_ = words * 4u;
        }
    }
    return var;
}

Id MaxwellTranslator::RebaseLocalByte(Id byte, Id& in_bounds) {
    constexpr uint32_t kLocalWindowTop = 0x01000000u;
    if (!local_bytes_) {
        in_bounds = m.False;
        return zero;
    }
    const uint32_t high_base = kLocalWindowTop - local_bytes_;
    if (m.Known(byte)) {
        uint32_t b = m.Bits(byte);
        if (b >= high_base && b < kLocalWindowTop) b -= high_base;
        if (b < local_bytes_) {
            in_bounds = m.True;
            return K(b);
        }
        in_bounds = m.False;
        return zero;
    }
    const Id ge_hi = m.Compare(Op::OpUGreaterThanEqual, byte, K(high_base));
    const Id lt_top = m.Compare(Op::OpULessThan, byte, K(kLocalWindowTop));
    const Id is_hi = m.Expr(m.Bool, Op::OpLogicalAnd, ge_hi, lt_top);
    const Id eff = m.Select(is_hi, Minus(byte, K(high_base)), byte);
    in_bounds = m.Compare(Op::OpULessThan, eff, K(local_bytes_));
    return m.Select(in_bounds, eff, zero);
}

Id MaxwellTranslator::ScratchWord(Storage space, Id var, Id byte, bool wide) {
    if (wide_shared && space == Storage::Workgroup)
        return m.Access(space, wide ? m.U64() : m.U32, wide ? shared64 : var, zero, Shr(byte, K(wide ? 3 : 2)));
    return m.Access(space, m.U32, var, Shr(byte, K(2)));
}

namespace {
struct Indices {
    std::array<uint32_t, 16> data{};
    unsigned used = 0;
    bool Insert(uint32_t x) {
        if (std::find(data.begin(), data.begin() + used, x) != data.begin() + used) return true;
        if (used == data.size()) return false;
        data[used++] = x;
        return true;
    }
};

bool Enumerate(const Module& m, Id v, Indices& out, unsigned depth, unsigned& left) {
    if (depth >= 48u || !left || m.Open(v)) return false;
    --left;
    if (m.Known(v)) return out.Insert(m.Bits(v));
    const auto args = m.Inputs(v);
    const auto op = m.Operation(v);
    if (op == Op::OpPhi) {
        std::array<Id, 128> work{};
        work[0] = v;
        unsigned used = 1;
        for (unsigned j = 0; j < used; ++j) {
            const auto edges = m.Inputs(work[j]);
            for (size_t k = 0; k < edges.size(); k += 2u) {
                const Id edge = edges[k];
                if (m.Open(edge)) return false;
                if (m.Operation(edge) != Op::OpPhi) {
                    if (!Enumerate(m, edge, out, depth + 1u, left)) return false;
                } else if (std::find(work.begin(), work.begin() + used, edge) == work.begin() + used) {
                    if (used == work.size()) return false;
                    work[used++] = edge;
                }
            }
        }
        return out.used > 0;
    }
    if (op == Op::OpSelect) {
        const auto yes = m.IfTrue(args[1], args[0]);
        const auto no = m.Operation(args[0]) == Op::OpLogicalNot
                            ? m.IfTrue(args[2], m.Inputs(args[0])[0])
                            : args[2];
        return Enumerate(m, yes, out, depth + 1u, left) && Enumerate(m, no, out, depth + 1u, left);
    }
    if (op == Op::OpShiftRightLogical && m.Known(args[1]) && m.Bits(args[1]) < 32u &&
        m.Operation(args[0]) == Op::OpBitwiseAnd) {
        const auto mask = m.Inputs(args[0]);
        for (const auto word : mask) {
            if (!m.Known(word)) continue;
            const auto upper = m.Bits(word) >> m.Bits(args[1]);
            if (upper >= out.data.size()) return false;
            for (unsigned i = 0; i <= upper; ++i)
                if ((i & upper) == i && !out.Insert(i)) return false;
            return true;
        }
    }
    if (op != Op::OpIAdd && op != Op::OpISub && op != Op::OpIMul && op != Op::OpShiftLeftLogical)
        return false;
    Indices a, b;
    if (!Enumerate(m, args[0], a, depth + 1u, left) || !Enumerate(m, args[1], b, depth + 1u, left))
        return false;
    for (unsigned i = 0; i < a.used; ++i) {
        for (unsigned j = 0; j < b.used; ++j) {
            const auto x = a.data[i], y = b.data[j];
            if (op == Op::OpShiftLeftLogical && y >= 32u) return false;
            if (!out.Insert(op == Op::OpIAdd ? x + y : op == Op::OpISub ? x - y :
                            op == Op::OpIMul ? x * y : x << y))
                return false;
        }
    }
    return true;
}
} // namespace

Id MaxwellTranslator::SingleLiteral(Id id) {
    if (m.Known(id)) return id;
    Indices values;
    unsigned left = 256u;
    if (Enumerate(m, id, values, 0, left) && values.used == 1u) return K(values.data[0]);
    return id;
}

uint32_t MaxwellTranslator::PackedBase(uint32_t source) {
    if (source == Value::None || (source & Indirect)) return Value::None;
    if (!(source & Choice)) return source | Packed;
    const auto branch = base_choices[source & ~Choice];
    const auto yes = PackedBase(branch.yes), no = PackedBase(branch.no);
    if (yes == Value::None || no == Value::None) return Value::None;
    return SelectBase(branch.condition, {one, yes}, {one, no});
}

uint32_t MaxwellTranslator::ConstantBase(Id index, unsigned bank, unsigned offset) {
    Indices values;
    unsigned left = 256u;
    const auto key = [&](uint32_t delta) { return (bank << 16) | ((offset + delta) & 65535u); };
    if (!Enumerate(m, m.IfTrue(index, guard), values, 0, left) || !values.used)
        return Table | (bank << 16);
    for (unsigned j = 0; j < values.used; ++j)
        if ((key(values.data[j]) & 3u) || (key(values.data[j]) & 65535u) > 65528u)
            return Table | (bank << 16);
    uint32_t selected = key(values.data[0]);
    for (unsigned i = 1; i < values.used; ++i) {
        const auto cond = m.Compare(Op::OpIEqual, index, K(values.data[i]));
        selected = SelectBase(cond, {index, key(values.data[i])}, {index, selected});
    }
    return selected;
}

uint32_t MaxwellTranslator::HandleProgram(Id target, uint32_t& anchor) {
    using H = descriptor::HandleOp;
    using descriptor::kPlanTag;
    using descriptor::kNodes;
    std::vector<uint32_t> plan;
    plan.reserve(33);
    plan.push_back(kPlanTag);
    std::array<Id, kNodes + 1> seen{};
    bool valid = true;
    unsigned budget = kNodes * 4u;
    auto emit = [&](H op, uint32_t a = 0, uint32_t b = 0, uint32_t data = 0, uint32_t c = 0) -> uint32_t {
        const uint32_t code = Word(op) | (a << 8) | (b << 16) | (c << 24);
        for (uint32_t i = 1; i < plan.size(); i += 2)
            if (plan[i] == code && plan[i + 1] == data) return i / 2u + 1u;
        if (plan.size() >= 2u * kNodes + 1u) { valid = false; return 0; }
        plan.push_back(code);
        plan.push_back(data);
        return Word(plan.size() / 2u);
    };
    auto build = [&](auto&& self, Id v, unsigned depth) -> uint32_t {
        if (!valid || !v || depth > 64u || !budget--) { valid = false; return 0; }
        if (v == m.False) return 0;
        if (v == m.True) return emit(H::Literal, 0, 0, 1u);
        if (m.Known(v)) {
            if (!m.Bits(v)) return 0;
            return emit(H::Literal, 0, 0, m.Bits(v));
        }
        for (uint32_t i = 1; i <= plan.size() / 2u; ++i) if (seen[i] == v) return i;
        const auto rec = [&](Id x) { return self(self, x, depth + 1u); };
        auto node = [&]() -> uint32_t {
            for (auto i = descriptor_words.rbegin(); i != descriptor_words.rend(); ++i) {
                if (v != i->load) continue;
                const auto a = rec(i->low), b = rec(i->high);
                const auto c = rec(i->extra), d = rec(i->upper);
                const auto left = (a || b) ? emit(H::Pair, a, b) : 0;
                const auto right = (c || d) ? emit(H::Pair, c, d) : 0;
                return emit(H::Guest, left, right, i->offset);
            }
            const auto args = m.Inputs(v);
            const auto width = m.Type(v) == m.U32 || m.Type(v) == m.S32 ? 32u : 64u;
            const auto binary = [&](H op) {
                const auto a = rec(args[0]), b = rec(args[1]);
                return emit(op, a, b, width);
            };
            switch (m.Operation(v)) {
            case Op::OpLoad:
                for (auto it = constant_ranges.rbegin(); it != constant_ranges.rend(); ++it) {
                    if (it->load != v || it->key == Value::None) continue;
                    if (anchor == Value::None) anchor = it->key;
                    return emit(H::Uniform, 0, 0, it->key);
                }
                break;
            case Op::OpBitcast: return rec(args[0]);
            case Op::OpUConvert: return emit(H::Low, rec(args[0]));
            case Op::OpSConvert: return emit(width == 32 ? H::Low : H::Extend, rec(args[0]));
            case Op::OpCompositeConstruct:
                if (args.size() == 2) return binary(H::Pair);
                break;
            case Op::OpCompositeExtract:
                if (args[1] <= 1) return emit(args[1] ? H::High : H::Low, rec(args[0]));
                break;
            case Op::OpGroupNonUniformBroadcastFirst: return rec(args[1]);
            case Op::OpIAdd: return binary(H::Add);
            case Op::OpISub: return binary(H::Sub);
            case Op::OpIMul: return binary(H::Mul);
            case Op::OpBitwiseAnd: case Op::OpLogicalAnd: return binary(H::And);
            case Op::OpBitwiseOr: case Op::OpLogicalOr: return binary(H::Or);
            case Op::OpBitwiseXor: case Op::OpLogicalNotEqual: return binary(H::Xor);
            case Op::OpShiftLeftLogical: return binary(H::Shl);
            case Op::OpShiftRightLogical: return binary(H::Shr);
            case Op::OpULessThan: return binary(H::Less);
            case Op::OpIEqual: return binary(H::Equal);
            case Op::OpSelect: {
                const auto test = rec(args[0]), x = rec(args[1]), y = rec(args[2]);
                return emit(H::Select, test, x, width, y);
            }
            case Op::OpPhi: {
                std::array<Id, kNodes> work{};
                work[0] = v;
                unsigned count = 1;
                uint32_t value = UINT32_MAX;
                for (unsigned j = 0; j < count; ++j) {
                    if (m.Open(work[j])) { valid = false; return 0; }
                    const auto pairs = m.Inputs(work[j]);
                    for (size_t p = 0; p < pairs.size(); p += 2) {
                        const Id x = pairs[p];
                        if (m.Operation(x) != Op::OpPhi) {
                            const auto result = rec(x);
                            if (value != UINT32_MAX && value != result) { valid = false; return 0; }
                            value = result;
                        } else if (std::find(work.begin(), work.begin() + count, x) == work.begin() + count) {
                            if (count == work.size()) { valid = false; return 0; }
                            work[count++] = x;
                        }
                    }
                }
                if (value == UINT32_MAX) { valid = false; return 0; }
                return value;
            }
            default: break;
            }
            valid = false;
            return 0;
        };
        const auto ref = node();
        seen[ref] = v;
        return ref;
    };
    const auto result = build(build, target, 0);
    if (!valid || !result || anchor == Value::None) return UINT32_MAX;
    if (result != plan.size() / 2u) {
        if (plan.size() >= 2u * kNodes + 1u) return UINT32_MAX;
        plan.push_back(Word(H::Low) | (result << 8));
        plan.push_back(0);
    }
    for (uint32_t i = 0; i < out.handle_programs.size(); ++i)
        if (out.handle_programs[i] == plan) return i;
    out.handle_programs.push_back(std::move(plan));
    return Word(out.handle_programs.size() - 1u);
}

void MaxwellTranslator::FinishResources() {
    if (bindings.size() > 256u) { Reject("descriptor capacity"); return; }
    for (auto& res : bindings) {
        auto& b = res.spec;
        if (b.handle_program == UINT32_MAX) continue;
        uint32_t anchor = Value::None;
        b.handle_program = HandleProgram(b.handle_program, anchor);
        if (b.handle_program == UINT32_MAX) { Reject("nonuniform image address"); return; }
        b.cbuf_index = anchor >> 16;
        b.cbuf_offset = anchor & 65535u;
    }
    m.Prune();
    for (auto x : constant_ranges) {
        if (!m.Live(x.load)) continue;
        auto& n = out.cbuf_used_sizes[x.bank];
        n = std::max(n, x.end);
    }
    std::erase_if(bindings, [&](Resource& res) {
        if (res.var && !m.Live(res.var)) { m.DropVariable(res.var); res.var = 0; }
        if (res.wide_alias && !m.Live(res.wide_alias)) { m.DropVariable(res.wide_alias); res.wide_alias = 0; }
        if (res.u16_alias && !m.Live(res.u16_alias)) { m.DropVariable(res.u16_alias); res.u16_alias = 0; }
        if (res.u8_alias && !m.Live(res.u8_alias)) { m.DropVariable(res.u8_alias); res.u8_alias = 0; }
        return !res.var && !res.wide_alias && !res.u16_alias && !res.u8_alias;
    });
    out.ssbo_count = 0;
    std::sort(bindings.begin(), bindings.end(), [](const auto& a, const auto& b) {
        constexpr unsigned priority[]{0, 1, 4, 5, 2, 3};
        if (a.spec.type != b.spec.type) return priority[a.spec.type] < priority[b.spec.type];
        if (a.table_index != b.table_index) return a.table_index < b.table_index;
        if (a.spec.cbuf_index != b.spec.cbuf_index) return a.spec.cbuf_index < b.spec.cbuf_index;
        if (a.spec.indirect_offset != b.spec.indirect_offset)
            return a.spec.indirect_offset < b.spec.indirect_offset;
        return a.spec.cbuf_offset < b.spec.cbuf_offset;
    });
    out.bindings.reserve(bindings.size());
    for (auto& res : bindings) {
        auto& b = res.spec;
        b.binding = link_.first_binding + Word(out.bindings.size());
        b.stage_mask = StageMask(Stage());
        if (res.var) m.Binding(res.var, link_.set, b.binding);
        if (res.wide_alias) m.Binding(res.wide_alias, link_.set, b.binding);
        if (res.u16_alias) m.Binding(res.u16_alias, link_.set, b.binding);
        if (res.u8_alias) m.Binding(res.u8_alias, link_.set, b.binding);
        if (b.type == 1u) {
            const Id vars[4]{res.var, res.wide_alias, res.u16_alias, res.u8_alias};
            unsigned live_cnt = 0;
            for (Id v : vars) if (v) ++live_cnt;
            for (unsigned vi = 0; vi < 4; ++vi) {
                const Id v = vars[vi];
                if (!v) continue;
                if (live_cnt >= 2u) m.Decorate(v, Decoration::Aliased);
                if (!b.is_written) {
                    m.Decorate(v, Decoration::NonWritable);
                } else if (has_device_barrier || (res.is_atomic && vi < 2u)) {
                    m.Decorate(v, Decoration::Coherent);
                }
            }
        }
        out.cbuf_mask |= 1u << b.cbuf_index;
        if (b.handle_program != UINT32_MAX) {
            if (!descriptor::ScanPlan(out.handle_programs[b.handle_program], &out.cbuf_mask,
                                      &out.cbuf_used_sizes[0], nullptr)) {
                Reject("corrupt descriptor recipe");
                return;
            }
        } else if (b.type != 0u) {
            auto& n = out.cbuf_used_sizes[b.cbuf_index];
            if (IsBindlessCbufTableBinding(b) && b.cbuf_offset == kBindlessCbufSelfTableOffset)
                n = 65536u;
            else
                n = std::max(n, b.cbuf_offset + DescriptorBindingCbufSpanBytes(b));
        }
        if (b.has_secondary) {
            out.cbuf_mask |= 1u << b.sec_cbuf_index;
            auto& n = out.cbuf_used_sizes[b.sec_cbuf_index];
            n = std::max(n, b.sec_cbuf_offset + 4u);
        }
        if (b.type == 2u) ++out.texture_count;
        if (b.type == 3u) ++out.image_count;
        if (b.type == 1u) {
            ++out.ssbo_count;
            if (b.indirect_offset == UINT32_MAX) {
                out.mapped_ssbo_slots.push_back({uint16_t(b.cbuf_index), b.cbuf_offset, b.indirect_offset});
                out.mapped_ssbo_keys.push_back((uint64_t(b.cbuf_index) << 32) | b.cbuf_offset);
            }
        }
        out.bindings.push_back(b);
    }
    if (Stage() == ProgramStage::Compute) MarkBareComputeSsboBindings(out.bindings);
}

// -----------------------------------------------------------------------------
// Graphics Inputs / Outputs / Geometry / Tessellation / Fragment
// -----------------------------------------------------------------------------
Id MaxwellTranslator::Varying(unsigned component, bool output, bool centroid, bool flat,
                               unsigned qualifier_override) {
    if (component >= 128u) { Reject("varying offset"); return zero; }
    Id& var = output ? io.varying_out[component] : io.interpolants[component];
    if (!var) {
        const auto sc = output ? Storage::Output : Storage::Input;
        var = m.Variable(sc, m.F32);
        if (output) m.InitialStore(var, m.Real((component & 3u) == 3u ? 1.0f : 0.0f));
        m.Decorate(var, Decoration::Location, component / 4u);
        m.Decorate(var, Decoration::Component, component % 4u);
        const auto qualifier = qualifier_override != UINT32_MAX
            ? qualifier_override
            : ((link_.interpolation[component / 16u] >> ((component % 16u) * 2u)) & 3u);
        if (flat || qualifier == 1u) m.Decorate(var, Decoration::Flat);
        else {
            if (qualifier == 3u) m.Decorate(var, Decoration::NoPerspective);
            if (centroid && !output) io.centroid[component] = true;
        }
    }
    return var;
}

Id MaxwellTranslator::ReadVertex(unsigned offset, Id vertex) {
    const Id valid = m.Compare(Op::OpULessThan, vertex, K(io.input_vertices));
    const Id idx = m.Select(valid, vertex, zero);
    Id addr;
    if (offset >= 0x70u && offset < 0x80u) {
        if (!io.position_in)
            io.position_in = m.Builtin(Builtin::Position, m.Array(m.Vector(m.F32, 4), io.input_vertices));
        addr = m.Access(Storage::Input, m.F32, io.position_in, idx, K((offset - 0x70u) / 4u));
    } else if (offset >= 0x80u && offset < 0x280u) {
        auto& var = io.interpolants[(offset - 0x80u) / 4u];
        if (!var) {
            var = m.Variable(Storage::Input, m.Array(m.F32, io.input_vertices));
            m.Decorate(var, Decoration::Location, (offset - 0x80u) / 16u);
            m.Decorate(var, Decoration::Component, (offset / 4u) % 4u);
        }
        addr = m.Access(Storage::Input, m.F32, var, idx);
    } else if (offset == 0x60u) {
        return StateId(Builtin::PrimitiveId);
    } else {
        Reject("primitive vertex input");
        return zero;
    }
    return m.Select(valid, ToU(m.Expr(m.F32, Op::OpLoad, addr)), zero);
}

Id MaxwellTranslator::AttributeWord(unsigned offset, Id vertex) {
    if (Stage() == ProgramStage::Geometry) return ReadVertex(offset, vertex);
    if (Stage() != ProgramStage::Vertex && Stage() != ProgramStage::VertexA) {
        Reject("vertex source stage");
        return zero;
    }
    if (offset == 0x2f8u) {
        m.Require(Capability::DrawParameters);
        return Minus(StateId(Builtin::InstanceIndex), StateId(Builtin::BaseInstance));
    }
    if (offset == 0x2fcu) return StateId(Builtin::VertexIndex);
    if (offset < 0x80u || offset >= 0x280u) { Reject("vertex input"); return zero; }
    const auto location = (offset - 0x80u) / 16u, component = (offset / 4u) % 4u;
    const auto* env = input_.env;
    const auto field = env && env->has_vtx_attribs ? env->vtx_attrib_regs[location] : 0u;
    const auto kind = (field >> 27) & 7u;
    const auto base = kind == 3u ? m.S32 : kind == 4u ? m.U32 : m.F32;
    const auto type = m.Vector(base, 4);
    auto& var = io.attributes[location];
    if (!var) {
        var = m.Variable(Storage::Input, type);
        m.Decorate(var, Decoration::Location, location);
    }
    return ToU(m.Extract(base, m.Expr(type, Op::OpLoad, var), component));
}

void MaxwellTranslator::ExportWord(unsigned offset, Id bits) {
    Id addr = 0;
    Id type = m.F32;
    if (offset >= 0x70u && offset < 0x80u) {
        if (!io.position) {
            io.position = m.Builtin(Builtin::Position, m.Vector(m.F32, 4), Storage::Output);
            m.InitialStore(io.position, m.DefaultPosition());
        }
        addr = m.Access(Storage::Output, m.F32, io.position, K((offset - 0x70u) / 4u));
    } else if (offset >= 0x80u && offset < 0x280u) {
        addr = Varying((offset - 0x80u) / 4u, true);
    } else if (offset == 0x6cu) {
        if (!io.point) io.point = m.Builtin(Builtin::PointSize, m.F32, Storage::Output);
        addr = io.point;
    } else if (offset == 0x64u || offset == 0x68u) {
        const bool layer = offset == 0x64u;
        auto& var = layer ? io.layer : io.viewport;
        type = m.S32;
        if (!var) {
            if (Stage() != ProgramStage::Geometry)
                m.Require(layer ? Capability::ShaderLayer : Capability::ShaderViewportIndex);
            else
                m.Require(layer ? Capability::Geometry : Capability::MultiViewport);
            var = m.Builtin(layer ? Builtin::Layer : Builtin::ViewportIndex, type, Storage::Output);
        }
        if (io.passthrough) {
            auto& saved_var = layer ? io.passthrough_layer : io.passthrough_viewport;
            if (!saved_var) saved_var = m.Variable(Storage::Function, m.S32);
            m.Emit(Op::OpStore, saved_var, m.Cast(type, bits));
        }
        addr = var;
    } else if (offset >= 0x2c0u && offset < 0x2e0u) {
        const auto index = (offset - 0x2c0u) / 4u;
        if (!io.clips) {
            m.Require(Capability::ClipDistance);
            io.clip_count = std::bit_width((io.header[18] & 255u) | (1u << index));
            io.clips = m.Builtin(Builtin::ClipDistance, m.Array(m.F32, io.clip_count), Storage::Output);
        }
        if (index >= io.clip_count) { Reject("clip distance extent"); return; }
        addr = m.Access(Storage::Output, m.F32, io.clips, K(index));
    } else if (offset == 0x3a0u && io.passthrough) {
        m.Emit(Op::OpStore, io.viewport_mask, bits);
        return;
    } else if (offset == 0x5cu) {
        return;
    } else {
        unsigned leg_vec = 0, leg_comp = 0;
        if (DecodeLegacyVarying(offset, leg_vec, leg_comp)) {
            int8_t loc = link_.legacy_map ? (*link_.legacy_map)[leg_vec] : -1;
            if (loc < 0) {
                uint32_t used = 0u;
                const auto* hbytes = reinterpret_cast<const uint8_t*>(io.header.data());
                for (unsigned l = 0; l < 32u; ++l) {
                    const uint8_t nib = (hbytes[54u + (l >> 1)] >> ((l & 1u) * 4u)) & 0xFu;
                    const uint8_t imap = (link_.interpolation[l >> 2] >> ((l & 3u) * 8u)) & 0xFFu;
                    if (nib != 0u || imap != 0u || io.varying_out[l * 4u] || io.varying_out[l * 4u + 1u] ||
                        io.varying_out[l * 4u + 2u] || io.varying_out[l * 4u + 3u]) {
                        used |= (1u << l);
                    }
                }
                if (link_.legacy_map) {
                    for (int8_t mapped : *link_.legacy_map) {
                        if (mapped >= 0 && mapped < 32) used |= (1u << static_cast<unsigned>(mapped));
                    }
                }
                for (int l = 0; l < 32; ++l) {
                    if ((used & (1u << static_cast<unsigned>(l))) == 0u) {
                        loc = static_cast<int8_t>(l);
                        break;
                    }
                }
                if (loc < 0) { Reject("legacy varying overflow"); return; }
                if (link_.legacy_map) (*link_.legacy_map)[leg_vec] = loc;
            }
            const unsigned qual = (link_.legacy_interp[leg_vec] >> (leg_comp * 2u)) & 3u;
            addr = Varying(static_cast<unsigned>(loc) * 4u + leg_comp, true, false, false, qual);
        } else {
            char msg[48];
            std::snprintf(msg, sizeof(msg), "vertex export off=0x%x", offset);
            Reject(msg);
            return;
        }
    }
    m.Emit(Op::OpStore, addr, m.Cast(type, bits));
}

void MaxwellTranslator::TessModes() {
    m.Require(Capability::Tessellation);
    const auto* env = input_.env;
    if (Stage() == ProgramStage::TessControl) {
        out.invocations = io.header[2] >> 24;
        io.input_vertices = env && env->patch_vertices ? env->patch_vertices : out.invocations;
        if (!out.invocations || out.invocations > 32u || io.input_vertices > 32u) {
            Reject("patch control points");
            return;
        }
        m.Execution(Mode::OutputVertices, out.invocations);
        return;
    }
    io.input_vertices = link_.control_vertices;
    if (!io.input_vertices) io.input_vertices = env && env->patch_vertices ? env->patch_vertices : 3u;
    if (io.input_vertices > 32u) { Reject("patch evaluation points"); return; }
    const auto params = env ? env->tess_params : 0x301u;
    switch (params & 3u) {
    case 0: m.Execution(Mode::Isolines); break;
    case 1: m.Execution(Mode::Triangles); break;
    case 2: m.Execution(Mode::Quads); break;
    default: Reject("tessellation domain"); return;
    }
    switch ((params >> 4) & 3u) {
    case 0: m.Execution(Mode::SpacingEqual); break;
    case 1: m.Execution(Mode::SpacingFractionalOdd); break;
    case 2: m.Execution(Mode::SpacingFractionalEven); break;
    default: Reject("tessellation spacing"); return;
    }
    const unsigned primitive = (params >> 8) & 3u;
    m.Execution(primitive == 2u ? Mode::VertexOrderCw : Mode::VertexOrderCcw);
    if (!primitive) m.Execution(Mode::PointMode);
}

void MaxwellTranslator::PatchAccess(unsigned offset, Id vertex, bool store, bool patch,
                                    bool output, unsigned index) {
    const auto sc = output ? Storage::Output : Storage::Input;
    Id ptr = 0;
    Id valid_out = 0;
    if (patch && offset < 24u) {
        const bool outer = offset < 16u;
        auto& var = outer ? io.tess_outer : io.tess_inner;
        if (!var) {
            var = m.Builtin(outer ? Builtin::TessLevelOuter : Builtin::TessLevelInner,
                            m.Array(m.F32, outer ? 4u : 2u), sc);
            m.Decorate(var, Decoration::Patch);
        }
        ptr = m.Access(sc, m.F32, var, K((offset % 16u) / 4u));
    } else if (patch && offset >= 32u && offset < 512u) {
        const unsigned slot = (offset - 32u) / 4u;
        auto& var = output ? io.patch_out[slot] : io.patch_in[slot];
        if (!var) {
            var = m.Variable(sc, m.F32);
            m.Decorate(var, Decoration::Patch);
            m.Decorate(var, Decoration::Location, slot / 4u);
            m.Decorate(var, Decoration::Component, slot % 4u);
        }
        ptr = var;
    } else if (patch) {
        Reject("patch attribute");
        return;
    } else if (!store && (offset == 0x2f0u || offset == 0x2f4u)) {
        if (Stage() != ProgramStage::TessEvaluation) { Reject("tessellation coordinates"); return; }
        if (!io.tess_coord) io.tess_coord = m.Builtin(Builtin::TessCoord, m.Vector(m.F32, 3));
        ptr = m.Access(Storage::Input, m.F32, io.tess_coord, K((offset - 0x2f0u) / 4u));
    } else if (!output) {
        Write(ins.D() + index, {ReadVertex(offset, vertex)});
        return;
    } else if (Stage() != ProgramStage::TessControl) {
        Reject("patch output stage");
        return;
    } else if (offset >= 0x70u && offset < 0x80u) {
        if (!io.position)
            io.position = m.Builtin(Builtin::Position, m.Array(m.Vector(m.F32, 4), out.invocations), sc);
        Id out_vertex = 0;
        if (store) {
            // Hardware AST in TCS always writes the current invocation's output vertex (vertex reg is RZ).
            out_vertex = StateId(Builtin::InvocationId);
        } else {
            valid_out = m.Compare(Op::OpULessThan, vertex, K(out.invocations));
            out_vertex = m.Select(valid_out, vertex, zero);
        }
        ptr = m.Access(sc, m.F32, io.position, out_vertex, K((offset - 0x70u) / 4u));
    } else if (offset >= 0x80u && offset < 0x280u) {
        auto& var = io.varying_out[(offset - 0x80u) / 4u];
        if (!var) {
            var = m.Variable(sc, m.Array(m.F32, out.invocations));
            m.Decorate(var, Decoration::Location, (offset - 0x80u) / 16u);
            m.Decorate(var, Decoration::Component, (offset / 4u) % 4u);
        }
        Id out_vertex = 0;
        if (store) {
            // Hardware AST in TCS always writes the current invocation's output vertex (vertex reg is RZ).
            out_vertex = StateId(Builtin::InvocationId);
        } else {
            valid_out = m.Compare(Op::OpULessThan, vertex, K(out.invocations));
            out_vertex = m.Select(valid_out, vertex, zero);
        }
        ptr = m.Access(sc, m.F32, var, out_vertex);
    } else {
        Reject("patch control output");
        return;
    }
    if (store) m.Emit(Op::OpStore, ptr, ToF(Read(ins.U<0, 8>() + index).id));
    else {
        Id val = ToU(m.Expr(m.F32, Op::OpLoad, ptr));
        if (valid_out) val = m.Select(valid_out, val, zero);
        Write(ins.D() + index, {val});
    }
}

void MaxwellTranslator::GeometryModes() {
    m.Require(Capability::Geometry);
    const auto* env = input_.env;
    unsigned topology = env ? env->topology : 4u;
    if (link_.has_tessellation && env) {
        topology = !(env->tess_params & 0x300u) ? 0u : !(env->tess_params & 3u) ? 1u : 4u;
    }
    Mode passthrough = Mode::OutputTriangleStrip;
    switch (topology) {
    case 0:
        io.input_vertices = 1;
        m.Execution(Mode::InputPoints);
        passthrough = Mode::OutputPoints;
        break;
    case 1: case 2: case 3:
        io.input_vertices = 2;
        m.Execution(Mode::InputLines);
        passthrough = Mode::OutputLineStrip;
        break;
    case 10: case 11:
        io.input_vertices = 4;
        m.Execution(Mode::InputLinesAdjacency);
        passthrough = Mode::OutputLineStrip;
        break;
    case 12: case 13:
        io.input_vertices = 6;
        m.Execution(Mode::InputTrianglesAdjacency);
        break;
    default:
        io.input_vertices = 3;
        m.Execution(Mode::Triangles);
        break;
    }
    io.passthrough = (io.header[0] & (1u << 24)) != 0;
    const auto invocations = io.header[2] >> 24;
    const auto count = io.passthrough ? io.input_vertices : (io.header[4] & 4095u);
    if (!invocations || invocations > 32u || !count || count > 1024u) {
        Reject("geometry limits");
        return;
    }
    m.Execution(Mode::Invocations, invocations);
    m.Execution(Mode::OutputVertices, count);
    if (io.passthrough) {
        m.Execution(passthrough);
        io.viewport_mask = m.Variable(Storage::Function, m.U32);
        m.Emit(Op::OpStore, io.viewport_mask, one);
        return;
    }
    switch ((io.header[3] >> 24) & 15u) {
    case 1: m.Execution(Mode::OutputPoints); break;
    case 6: m.Execution(Mode::OutputLineStrip); break;
    case 7: m.Execution(Mode::OutputTriangleStrip); break;
    default: Reject("geometry output type"); break;
    }
}

void MaxwellTranslator::PassThrough() {
    const Id mask = m.Expr(m.U32, Op::OpLoad, io.viewport_mask);
    const auto emit = m.Fresh(), merge = m.Fresh();
    const Id visible = Test(And(mask, one));
    m.Emit(Op::OpSelectionMerge, merge, spv::SelectionControlMask::MaskNone);
    m.Emit(Op::OpBranchConditional, visible, emit, merge);
    m.Emit(Op::OpLabel, emit);
    const auto first = io.input_vertices == 4u ? 1u : 0u;
    const auto step = io.input_vertices == 6u ? 2u : 1u;
    for (unsigned v = first; v < io.input_vertices - first; v += step) {
        auto forward = [&](unsigned address) { ExportWord(address, ReadVertex(address, K(v))); };
        for (unsigned i = 0; i < 4u; ++i) forward(0x70u + i * 4u);
        for (unsigned i = 0; i < 128u; ++i)
            if ((link_.interpolation[i / 16u] >> (2u * (i % 16u))) & 3u) forward(0x80u + i * 4u);
        if (io.passthrough_layer && io.layer)
            m.Emit(Op::OpStore, io.layer, m.Expr(m.S32, Op::OpLoad, io.passthrough_layer));
        if (io.passthrough_viewport && io.viewport)
            m.Emit(Op::OpStore, io.viewport, m.Expr(m.S32, Op::OpLoad, io.passthrough_viewport));
        ExportPosition();
        m.Emit(Op::OpEmitVertex);
    }
    m.Emit(Op::OpEndPrimitive);
    m.Emit(Op::OpBranch, merge);
    m.Emit(Op::OpLabel, merge);
}

Id MaxwellTranslator::FragmentInput(unsigned addr, bool centroid, bool flat, Id* raw_out) {
    const auto coord = [&](unsigned index) {
        const auto type = m.Vector(m.F32, 4);
        if (!io.frag_coord) io.frag_coord = m.Builtin(Builtin::FragCoord, type);
        return m.Extract(m.F32, m.Expr(type, Op::OpLoad, io.frag_coord), index);
    };
    auto finish = [&](Id ret) {
        if (raw_out) *raw_out = ret;
        return ret;
    };
    if (addr >= 0x70u && addr < 0x80u) {
        const Id value = coord((addr - 0x70u) / 4u);
        if (addr == 0x7cu) io.inv_w.emplace_back(value, centroid);
        return finish(value);
    }
    if (addr == 0x3fcu) {
        if (!io.facing) io.facing = m.Builtin(Builtin::FrontFacing, m.Bool);
        return finish(ToF(m.Select(m.Expr(m.Bool, Op::OpLoad, io.facing), K(UINT32_MAX), zero)));
    }
    if (addr == 0x2e0u || addr == 0x2e4u) {
        const auto type = m.Vector(m.F32, 2);
        if (!io.point_coord) io.point_coord = m.Builtin(Builtin::PointCoord, type);
        return finish(m.Extract(m.F32, m.Expr(type, Op::OpLoad, io.point_coord), (addr - 0x2e0u) / 4u));
    }
    if (addr == 0x60u && link_.primitive_id_location != UINT32_MAX) {
        if (!io.primitive) {
            io.primitive = m.Variable(Storage::Input, m.U32);
            m.Decorate(io.primitive, Decoration::Location, link_.primitive_id_location);
            m.Decorate(io.primitive, Decoration::Flat);
        }
        return finish(ToF(m.Expr(m.U32, Op::OpLoad, io.primitive)));
    }
    if (addr == 0x60u || addr == 0x64u) {
        Id& var = addr == 0x60u ? io.primitive : io.layer_in;
        if (!var) {
            m.Require(Capability::Geometry);
            var = m.Builtin(addr == 0x60u ? Builtin::PrimitiveId : Builtin::Layer, m.S32);
            m.Decorate(var, Decoration::Flat);
        }
        return finish(ToF(m.Expr(m.S32, Op::OpLoad, var)));
    }
    unsigned slot = 0;
    unsigned qualifier = 0;
    if (addr >= 0x80u && addr < 0x280u) {
        slot = (addr - 0x80u) / 4u;
        qualifier = (link_.interpolation[slot / 16u] >> ((slot % 16u) * 2u)) & 3u;
    } else {
        unsigned leg_vec = 0, leg_comp = 0;
        if (!DecodeLegacyVarying(addr, leg_vec, leg_comp)) {
            Reject("fragment input");
            return finish(m.Real(0.0f));
        }
        const int8_t loc = link_.legacy_map ? (*link_.legacy_map)[leg_vec] : -1;
        if (loc < 0) return finish(m.Real(leg_comp == 3u ? 1.0f : 0.0f));
        slot = static_cast<unsigned>(loc) * 4u + leg_comp;
        qualifier = (link_.legacy_interp[leg_vec] >> (leg_comp * 2u)) & 3u;
    }
    if (link_.producer && !((*link_.producer)[slot / 32u] & (1u << (slot % 32u))))
        return finish(m.Real((slot & 3u) == 3u ? 1.0f : 0.0f));
    const bool prim_flat = ((link_.flat_mask[slot / 32u] >> (slot % 32u)) & 1u) != 0;
    const Id var = Varying(slot, false, centroid, flat || prim_flat, qualifier);
    const Id value = m.Expr(m.F32, Op::OpLoad, var);
    if (raw_out) *raw_out = value;
    if (qualifier == 2u && !flat) {
        const Id numerator = m.Precise(m.Binary(Op::OpFMul, value, coord(3)));
        io.numerators.push_back({numerator, value, centroid});
        return numerator;
    }
    return value;
}

void MaxwellTranslator::ExportFragment() {
    const auto color_map = io.header[18];
    const auto flags = io.header[19];
    unsigned reg = 0;
    for (unsigned i = 0; i < 8u; ++i) {
        const auto mask = (color_map >> (i * 4u)) & 15u;
        if (!mask) continue;
        auto& var = io.colors[i];
        if (!var) {
            var = m.Variable(Storage::Output, m.Vector(m.F32, 4));
            m.Decorate(var, Decoration::Location, i);
        }
        Id channels[4];
        for (unsigned j = 0; j < 4u; ++j)
            channels[j] = (mask & (1u << j)) ? ToF(Read(reg + j).id) : m.Real(j == 3u ? 1.0f : 0.0f);
        m.Emit(Op::OpStore, var, VectorOf(m.F32, channels, 4));
        reg += 4u;
    }
    if (flags & 1u) {
        if (!io.samples) io.samples = m.Builtin(Builtin::SampleMask, m.Array(m.S32, 1), Storage::Output);
        m.Emit(Op::OpStore, m.Access(Storage::Output, m.S32, io.samples, zero), ToI(Read(reg).id));
    }
    if (flags & 2u) {
        if (!io.depth) {
            io.depth = m.Builtin(Builtin::FragDepth, m.F32, Storage::Output);
            m.Execution(Mode::DepthReplacing);
        }
        m.Emit(Op::OpStore, io.depth, ToF(Read(reg + 1u).id));
    }
}

void MaxwellTranslator::ExportPosition() {
    if (!link_.raster_source || !io.position) return;
    const auto* env = input_.env;
    const auto load = [&](unsigned i) {
        return m.Expr(m.F32, Op::OpLoad, m.Access(Storage::Output, m.F32, io.position, K(i)));
    };
    const auto store = [&](unsigned i, Id x) {
        m.Emit(Op::OpStore, m.Access(Storage::Output, m.F32, io.position, K(i)), x);
    };
    if (env && env->y_negate) store(1, m.Unary(Op::OpFNegate, load(1)));
    if (!env || !env->depth_zero_to_one) {
        const Id sum = m.Binary(Op::OpFAdd, load(2), load(3));
        store(2, m.Binary(Op::OpFMul, sum, m.Real(0.5f)));
    }
}

void MaxwellTranslator::Feedback() {
    const auto& env = *input_.env;
    m.Require(Capability::TransformFeedback);
    m.Execution(Mode::Xfb);
    std::array<bool, 256> used{};
    for (unsigned b = 0; b < 4u; ++b) {
        auto count = env.xfb_varying_count[b];
        if (!count) continue;
        const auto stride = env.xfb_stride[b];
        if (count > 128u || stride < count * 4u || (stride % 4u) || env.xfb_stream[b]) {
            Reject("transform feedback layout");
            return;
        }
        auto attribute = [&](unsigned j) { return (env.xfb_layout[b][j / 4u] >> (8u * (j % 4u))) & 255u; };
        for (unsigned i = 0; i < count; ++i) {
            const auto a = attribute(i);
            if (a == 0xffu) continue;
            Id var = 0;
            unsigned width = 1u;
            if (a >= 32u && a < 160u) var = io.varying_out[a - 32u];
            else if (a == 28u) { var = io.position; width = 4u; }
            else if (a == 27u) var = io.point;
            else if (a == 25u) var = io.layer;
            else if (a == 26u) var = io.viewport;
            if (!var || i + width > count || used[a]) { Reject("transform feedback varying"); return; }
            for (unsigned j = 0; j < width; ++j) {
                if (attribute(i + j) != a + j) { Reject("transform feedback swizzle"); return; }
                used[a + j] = true;
            }
            m.Decorate(var, Decoration::XfbBuffer, b);
            m.Decorate(var, Decoration::XfbStride, stride);
            m.Decorate(var, Decoration::Offset, 4u * i);
            i += width - 1u;
        }
    }
}

void MaxwellTranslator::Epilogue() {
    if (Stage() == ProgramStage::Fragment) ExportFragment();
    if (Stage() == ProgramStage::Vertex || Stage() == ProgramStage::VertexA ||
        Stage() == ProgramStage::TessEvaluation) {
        ExportPosition();
    }
    if (io.passthrough) PassThrough();
}

void MaxwellTranslator::Discard() {
    if (Stage() != ProgramStage::Fragment) { Reject("discard stage"); return; }
    const Id test = Combine(guard, 0, EvalFlowTestExact(ins.FlowTest()));
    if (test == m.False) return;
    m.Extension("SPV_EXT_demote_to_helper_invocation");
    m.Require(Capability::DemoteToHelperInvocationEXT);
    if (test == m.True) {
        m.Emit(Op::OpDemoteToHelperInvocationEXT);
        return;
    }
    const Id yes = m.Fresh(), merge = m.Fresh();
    m.Emit(Op::OpSelectionMerge, merge, spv::SelectionControlMask::MaskNone);
    m.Emit(Op::OpBranchConditional, test, yes, merge);
    m.Emit(Op::OpLabel, yes);
    m.Emit(Op::OpDemoteToHelperInvocationEXT);
    m.Emit(Op::OpBranch, merge);
    m.Emit(Op::OpLabel, merge);
}


// -----------------------------------------------------------------------------
// Images, Textures & Surfaces
// -----------------------------------------------------------------------------
Id MaxwellTranslator::HeapLookup(Id handle, Dim dim, bool array, bool ms, bool depth) {
    if (dim == Dim::Dim1D || dim == Dim::Buffer || (array && dim != Dim::Dim2D && dim != Dim::Cube)) {
        Reject("heap texture dimension");
        return zero;
    }
    if (dim == Dim::Cube && array) m.Require(Capability::SampledCubeArray);
    const unsigned slot = dim == Dim::Cube ? (array ? 5u : 2u) : dim == Dim::Dim3D ? 3u : array ? 1u : 0u;
    m.Require(Capability::ShaderNonUniform);
    m.Require(Capability::SampledImageArrayNonUniformIndexing);
    out.uses_bindless_tic_heap = true;
    auto load = [&](unsigned binding, Id type, Id index) {
        const unsigned img_idx = (binding == 5u) ? 4u : binding;
        const auto view = binding == 4u ? 20u : img_idx + 5u * unsigned(ms) + 10u * unsigned(depth);
        auto& entry = heap[view];
        if (!entry.var) {
            entry.type = type;
            const auto count = binding == 4u ? input_.abi.tsc_slots : input_.abi.tic_slots;
            entry.var = m.Variable(Storage::UniformConstant, m.Array(type, count));
            m.Binding(entry.var, input_.abi.heap_set, binding);
        } else if (entry.type != type) {
            Reject("mixed views on one descriptor array");
            return zero;
        }
        const Id ptr = m.Access(Storage::UniformConstant, type, entry.var, index);
        const Id v = m.Expr(type, Op::OpLoad, ptr);
        m.Decorate(ptr, Decoration::NonUniform);
        m.Decorate(v, Decoration::NonUniform);
        return v;
    };
    const auto type = m.Image(dim, array, ms, false, depth);
    const Id tic = And(handle, K(0xfffffu));
    const Id valid = m.Compare(Op::OpULessThan, tic, K(input_.abi.tic_slots));
    const Id image = load(slot, type, m.Select(valid, tic, zero));
    const Id sampler_type = heap[20].type ? heap[20].type : m.Declare(Op::OpTypeSampler);
    const Id sampler = load(4u, sampler_type, Shr(handle, K(20)));
    const Id combined = m.Expr(m.CombinedSampler(type), Op::OpSampledImage, image, sampler);
    m.Decorate(combined, Decoration::NonUniform);
    return combined;
}

Id MaxwellTranslator::BufferScalar(Value key) {
    const auto* env = input_.env;
    if (!key.Tagged() || !env || !env->tic_pool_gpu_va || !env->translate_va || !env->fastmem_base)
        return m.F32;
    const unsigned bank = key.Bank(), offset = key.Offset();
    const unsigned stage = Stage() == ProgramStage::Fragment ? 1u :
                           Stage() == ProgramStage::Geometry ? 2u :
                           Stage() == ProgramStage::TessControl ? 3u :
                           Stage() == ProgramStage::TessEvaluation ? 4u : 0u;
    if (bank >= 18u || !env->cbuf_ptrs[stage][bank] || offset + 4u > env->cbuf_sizes[stage][bank])
        return m.F32;
    uint32_t handle = 0;
    std::memcpy(&handle, env->cbuf_ptrs[stage][bank] + offset, 4);
    const uint64_t gpu = env->tic_pool_gpu_va + uint64_t(handle & 0xfffffu) * 32u;
    if (gpu < env->tic_pool_gpu_va) return m.F32;
    const auto addr = env->translate_va(gpu, env->translate_user);
    if (addr < 0x100000ull || addr > 0x4000000000ull - 4u) return m.F32;
    uint32_t format = 0;
    std::memcpy(&format, env->fastmem_base + addr, 4);
    uint32_t comp = (format >> 7) & 7u;
    for (uint32_t ch = 0u; ch < 4u; ++ch) {
        const uint32_t src = (format >> (19u + ch * 3u)) & 7u;
        if (src >= 2u && src <= 5u) {
            comp = (format >> (7u + (src - 2u) * 3u)) & 7u;
            break;
        }
    }
    switch (comp) {
    case 3: return m.S32;
    case 4: return m.U32;
    default: return m.F32;
    }
}

namespace {
uint8_t ResourceType(Dim dim, bool array) {
    switch (dim) {
    case Dim::Dim1D: return array ? 1u : 0u;
    case Dim::Dim2D: return array ? 3u : 2u;
    case Dim::Dim3D: return 4u;
    case Dim::Cube: return array ? 6u : 5u;
    default: return 0u;
    }
}
} // namespace

Id MaxwellTranslator::ImageHandle(Value descriptor, Dim dim, bool array, bool ms, bool storage,
                                    bool write, bool depth, bool atomic, Id sampled_type) {
    uint32_t program = UINT32_MAX;
    if (descriptor.id && (!descriptor.Tagged() || descriptor.Bank() >= uniforms.size())) {
        if (!storage && dim != Dim::Dim1D && dim != Dim::Buffer)
            return HeapLookup(descriptor.id, dim, array, ms, depth);
        program = descriptor.id;
        descriptor.source = 0;
    }
    if (!descriptor.Tagged() || descriptor.Bank() >= uniforms.size() || descriptor.Offset() > 65532u) {
        Reject("dynamic image descriptor");
        return zero;
    }
    const bool buffer = dim == Dim::Buffer;
    if (buffer) m.Require(storage ? Capability::ImageBuffer : Capability::SampledBuffer);
    if (dim == Dim::Dim1D) m.Require(storage ? Capability::Image1D : Capability::Sampled1D);
    if (dim == Dim::Cube && array) m.Require(Capability::SampledCubeArray);
    if (storage && !atomic)
        m.Require(write ? Capability::StorageImageWriteWithoutFormat : Capability::StorageImageReadWithoutFormat);
    const auto image = m.Image(dim, array, ms, storage, depth, atomic, sampled_type);
    const auto type = (storage || buffer) ? image : m.CombinedSampler(image);
    const auto kind = (buffer ? 4u : 2u) + unsigned(storage);
    auto found = std::find_if(bindings.begin(), bindings.end(), [&](const Resource& e) {
        return e.spec.type == kind && e.spec.handle_program == program &&
               e.spec.cbuf_index == descriptor.Bank() &&
               e.spec.cbuf_offset == descriptor.Offset() && e.type == type;
    });
    if (found == bindings.end()) {
        auto& r = bindings.emplace_back();
        r.var = m.Variable(Storage::UniformConstant, type);
        r.type = type;
        auto& b = r.spec;
        b.type = kind;
        b.handle_program = program;
        b.cbuf_index = descriptor.Bank();
        b.cbuf_offset = descriptor.Offset();
        b.size_shift = buffer ? 0u : 3u;
        if (atomic) {
            b.img_format = 5u; // R32_UINT
            m.Decorate(r.var, Decoration::Coherent);
        }
        if (!storage) {
            b.tex_type = buffer ? unsigned(sampled_type && sampled_type != m.F32) : ResourceType(dim, array);
        }
        found = bindings.end() - 1;
    }
    found->spec.is_written |= storage && (write || buffer);
    found->spec.is_read |= storage && (!write || atomic) && !buffer;
    if (atomic) return found->var;
    return m.Expr(type, Op::OpLoad, found->var);
}

// -----------------------------------------------------------------------------
// Instruction Translators
// -----------------------------------------------------------------------------
void MaxwellTranslator::ExecLdc() {
    const unsigned bank = ins.U<36, 5>();
    const int32_t offset = ins.I<20, 16>();
    const unsigned mode = ins.U<44, 2>();
    const unsigned size = ins.U<48, 3>();
    if (bank >= 18u || (mode != 0u && mode != 2u) || size > 5u) {
        Reject("constant load mode");
        return;
    }
    const Id reg = Read(ins.A()).id;
    const Id addr = Plus(reg, K(uint32_t(offset)));
    auto load_word = [&](Id idx, Id off) -> Value {
        if (m.Known(idx)) return Ubo(m.Bits(idx), 0, off);
        const Id join = m.Fresh(), fallback = m.Fresh();
        Id cases[36]{}, pairs[38]{};
        for (unsigned i = 0; i < 18u; ++i) {
            cases[2 * i] = i;
            cases[2 * i + 1] = m.Fresh();
        }
        m.Emit(Op::OpSelectionMerge, join, spv::SelectionControlMask::MaskNone);
        m.Switch(idx, fallback, cases);
        for (unsigned i = 0; i < 18u; ++i) {
            pairs[2 * i + 1] = cases[2 * i + 1];
            m.Emit(Op::OpLabel, pairs[2 * i + 1]);
            pairs[2 * i] = Ubo(i, 0, off).id;
            m.Emit(Op::OpBranch, join);
        }
        m.Emit(Op::OpLabel, fallback);
        pairs[36] = zero;
        pairs[37] = fallback;
        m.Emit(Op::OpBranch, join);
        m.Emit(Op::OpLabel, join);
        return {m.Phi(m.U32, pairs)};
    };
    const unsigned n = (size == 5u) ? 2u : 1u;
    for (unsigned j = 0; j < n; ++j) {
        const Id eff_addr = j ? Plus(addr, K(j * 4u)) : addr;
        Value v;
        if (mode == 2u) {
            const Id slot = Plus(K(bank), Shr(eff_addr, K(16)));
            const Id pos = And(eff_addr, K(65535u));
            v = load_word(slot, pos);
        } else {
            v = Ubo(bank, 0, eff_addr);
            if (!j && size == 5u && !m.Known(eff_addr)) {
                v.source = ConstantBase(eff_addr, bank, 0);
            }
        }
        if (size < 4u) {
            const Id pos = Shl(And(eff_addr, K(size >= 2u ? 2u : 3u)), K(3));
            v = {m.Expr(m.U32, (size & 1u) ? Op::OpBitFieldSExtract : Op::OpBitFieldUExtract,
                        v.id, pos, K(size >= 2u ? 16u : 8u))};
        }
        Write(ins.D() + j, v);
    }
}

void MaxwellTranslator::ExecMemory(bool store, Storage space) {
    const bool global = space == Storage::StorageBuffer;
    const bool work = space == Storage::Workgroup;
    const unsigned size = ins.U<48, 3>();
    if (size > 7u || (store && size > 6u)) { Reject("memory size"); return; }
    // Maxwell encoding 7 (U128) is 128 bits (4 x 32-bit words), matching encoding 6.
    const unsigned count = (size >= 6u) ? 4u : (size == 5u ? 2u : 1u);
    if (global && ins.Bit<45>() && (ins.A() & 1u) && ins.A() != 255u) {
        Reject("unaligned 64-bit address reg");
        return;
    }
    const Value a = Read(ins.A());
    if (global && !a.Tagged()) { Reject("unresolved global address"); return; }
    const int32_t disp = (ins.A() == 255u) ? int32_t(ins.U<20, 24>()) : ins.I<20, 24>();
    const Id addr = Plus(a.id, K(uint32_t(disp)));
    const uint32_t source = a.source;

    auto run_path = [&](auto&& self, Id active_guard, uint32_t src_key) -> void {
        if (global && (src_key & Choice)) {
            if (++path_count > 32u) { Reject("descriptor choice depth"); return; }
            const auto ch = base_choices[src_key & ~Choice];
            self(self, Combine(active_guard, 0, ch.condition), ch.yes);
            if (Failed()) return;
            self(self, Combine(active_guard, 0, Inv(ch.condition)), ch.no);
            return;
        }
        const Id base = global ? 0 : Scratch(space);
        if (Failed()) return;
        const bool cond = active_guard != m.True;
        Id fallback[4]{};
        if (cond && !store) {
            for (unsigned i = 0; i < count; ++i) fallback[i] = Read(ins.D() + i).id;
        }
        const Id take = cond ? m.Fresh() : 0, skip = cond ? m.Fresh() : 0, join = cond ? m.Fresh() : 0;
        if (cond) {
            m.Emit(Op::OpSelectionMerge, join, spv::SelectionControlMask::MaskNone);
            m.Emit(Op::OpBranchConditional, active_guard, take, skip);
            m.Emit(Op::OpLabel, take);
        }
        std::array<Value, 4> results{};
        for (unsigned i = 0; i < count; ++i) {
            const Id raw_byte = i ? Plus(addr, K(i * 4u)) : addr;
            Id in_bounds = m.True;
            const Id byte = (space == Storage::Function) ? RebaseLocalByte(raw_byte, in_bounds) : raw_byte;
            if (space == Storage::Function && in_bounds == m.False) {
                if (!store) results[i] = {zero};
                continue;
            }
            const unsigned elem_bytes = (global && store && size < 4u) ? (size >= 2u ? 2u : 1u) : 4u;
            const Id ptr = global ? StorageWord(src_key, byte, store, disp + int32_t(i * 4u), elem_bytes)
                                  : ScratchWord(space, base, byte);
            if (Failed()) return;
            if (store) {
                const Value word_val = Read(ins.D() + i);
                const Id word = word_val.id;
                const bool guard_local = (space == Storage::Function && in_bounds != m.True);
                const Id ltake = guard_local ? m.Fresh() : 0;
                const Id lskip = guard_local ? m.Fresh() : 0;
                if (guard_local) {
                    m.Emit(Op::OpSelectionMerge, lskip, spv::SelectionControlMask::MaskNone);
                    m.Emit(Op::OpBranchConditional, in_bounds, ltake, lskip);
                    m.Emit(Op::OpLabel, ltake);
                }
                if (size < 4u) {
                    if (global) {
                        const Id narrow = m.Expr(elem_bytes == 2u ? m.U16() : m.U8(), Op::OpUConvert, ToU(word));
                        m.Emit(Op::OpStore, ptr, narrow);
                    } else {
                        const Id pos = Shl(And(byte, K(size >= 2u ? 2u : 3u)), K(3));
                        const Id width = K(size >= 2u ? 16u : 8u);
                        if (space == Storage::Function) {
                            const Id orig = m.Expr(m.U32, Op::OpLoad, ptr);
                            m.Emit(Op::OpStore, ptr, m.Expr(m.U32, Op::OpBitFieldInsert, orig, word, pos, width));
                        } else {
                            const auto scope = K(work ? 2u : 1u);
                            const auto acq = K(work ? 0x102u : 0x42u);
                            const auto rel = K(work ? 0x108u : 0x48u);
                            const Id start = m.Effect(m.U32, Op::OpAtomicLoad, ptr, scope, acq);
                            const Id pre = m.current, lp = m.Fresh(), done = m.Fresh(), lt = m.Fresh(), up = m.Fresh();
                            m.Emit(Op::OpBranch, lp);
                            m.Emit(Op::OpLabel, lp);
                            const Id old = m.Expr(m.U32, Op::OpPhi, start, pre, zero, lt);
                            m.Emit(Op::OpLoopMerge, done, lt, spv::LoopControlMask::MaskNone);
                            m.Emit(Op::OpBranch, up);
                            m.Emit(Op::OpLabel, up);
                            const Id ins_val = m.Expr(m.U32, Op::OpBitFieldInsert, old, word, pos, width);
                            const Id obs = m.Effect(m.U32, Op::OpAtomicCompareExchange, ptr, scope, rel, acq, ins_val, old);
                            m.Emit(Op::OpBranchConditional, m.Compare(Op::OpIEqual, obs, old), done, lt);
                            m.Emit(Op::OpLabel, lt);
                            m.Emit(Op::OpBranch, lp);
                            m.ClosePhi(old, obs);
                            m.Emit(Op::OpLabel, done);
                        }
                    }
                } else {
                    m.Emit(Op::OpStore, ptr, word);
                }
                if (guard_local) {
                    m.Emit(Op::OpBranch, lskip);
                    m.Emit(Op::OpLabel, lskip);
                }
                if (!global) {
                    RecordSpillTag(SpillSpaceId(space), a.id, disp + int32_t(i * 4u), word_val, active_guard, size < 4u);
                }
            } else {
                Id v = m.Expr(m.U32, Op::OpLoad, ptr);
                if (size < 4u) {
                    const Id pos = Shl(And(byte, K(size >= 2u ? 2u : 3u)), K(3));
                    v = m.Expr(m.U32, (size & 1u) ? Op::OpBitFieldSExtract : Op::OpBitFieldUExtract,
                               v, pos, K(size >= 2u ? 16u : 8u));
                }
                if (space == Storage::Function && in_bounds != m.True) {
                    v = m.Select(in_bounds, v, zero);
                }
                const uint32_t spill_src =
                    (!global && size >= 4u) ? LookupSpillTag(SpillSpaceId(space), a.id, disp + int32_t(i * 4u))
                                            : Value::None;
                results[i] = {v, spill_src};
            }
        }
        if (cond) {
            const Id take_tail = m.current;
            m.Emit(Op::OpBranch, join);
            m.Emit(Op::OpLabel, skip);
            m.Emit(Op::OpBranch, join);
            m.Emit(Op::OpLabel, join);
            if (!store) {
                for (unsigned i = 0; i < count; ++i)
                    results[i].id = m.Expr(m.U32, Op::OpPhi, results[i].id, take_tail, fallback[i], skip);
            }
        }
        if (global && !store && size >= 4u) {
            const Id low = Read(ins.A()).id;
            const Id high = (ins.Bit<45>() && ins.A() < 254u) ? Read(ins.A() + 1u).id : zero;
            for (unsigned j = 0; j < count; ++j)
                descriptor_words.push_back({results[j].id, low, high, zero, zero, uint32_t(disp) + j * 4u});
        }
        if (global && !store && count >= 2u && !(src_key & (Indirect | Table | Packed)) && disp >= 0) {
            for (unsigned i = 0; i < count; i += 2u) {
                results[i].source = Indirect | uint32_t(indirect.size());
                indirect.push_back({src_key, uint32_t(disp) + i * 4u, results[i].id});
            }
        }
        if (!store) {
            const Id saved_guard = guard;
            guard = m.True;
            for (unsigned i = 0; i < count; ++i) {
                auto& result = results[i];
                if (saved_guard != m.True) {
                    const auto prior = Read(ins.D() + i);
                    if (prior.Tagged() && result.Tagged()) result.source = SelectBase(saved_guard, result, prior);
                    else if (prior.Tagged() && !result.Tagged()) {
                        result.source = prior.source;
                        result.condition = guard_key ^ 0x80000000u;
                    }
                }
                Write(ins.D() + i, result);
            }
            guard = saved_guard;
        }
    };
    path_count = 0;
    run_path(run_path, guard, source);
}

void MaxwellTranslator::ExecAtom(bool work, bool cas, bool reduction) {
    if (work) ClearSpillSpace(2u);
    const unsigned kind = work ? ins.U<28, 2>() : (reduction ? ins.U<20, 3>() : ins.U<49, 3>());
    const unsigned fn = cas ? 8u : (work ? ins.U<52, 4>() : (reduction ? ins.U<23, 3>() : ins.U<52, 4>()));
    const bool wide = work ? (kind == 2u) : (kind == 2u || kind == 5u);
    const bool sign = (kind == 1u || kind == 5u);
    if ((!work && kind == 3u) || (!work && kind == 4u) || (wide && (fn == 3u || fn == 4u)) || (!cas && fn > 8u)) {
        Reject("atomic format");
        return;
    }
    const Value addr = Read(ins.A());
    if (!work && !addr.Tagged()) { Reject("unresolved atomic address"); return; }
    const int32_t disp = work ? (ins.I<30, 22>() << 2) : ((ins.A() == 255u) ? int32_t(ins.U<28, 20>()) : ins.I<28, 20>());
    const Id byte = Plus(addr.id, K(uint32_t(disp)));
    const Id block = work ? Scratch(Storage::Workgroup) : 0;
    if (Failed()) return;
    const Id active = m.current;
    Id join = 0;
    if (guard != m.True) {
        const Id enter = m.Fresh();
        join = m.Fresh();
        m.Emit(Op::OpSelectionMerge, join, spv::SelectionControlMask::MaskNone);
        m.Emit(Op::OpBranchConditional, guard, enter, join);
        m.Emit(Op::OpLabel, enter);
    }
    const Id scope = K(work ? 2u : 1u);
    const Id sem = K(work ? 0x108u : 0x48u);
    const Id type = wide ? m.U64() : m.U32;
    if (wide) m.Require(Capability::Int64Atomics);
    const auto read_op = [&](unsigned reg) {
        const Id lo = Read(reg).id;
        return wide ? Pair(lo, Read(reg + 1u).id) : lo;
    };
    const Id arg = read_op(reduction ? ins.D() : ins.Reg20());
    const Id repl = cas ? read_op(ins.Reg20() == 254u ? 255u : ins.Reg20() + 1u) : zero;
    unsigned choices = 0;
    const auto apply = [&](auto&& self, uint32_t key) -> Id {
        if (!work && (key & Choice)) {
            if (++choices > 32u) { Reject("atomic choice depth"); return zero; }
            const auto node = base_choices[key & ~Choice];
            const Id l = m.Fresh(), r = m.Fresh(), mg = m.Fresh();
            m.Emit(Op::OpSelectionMerge, mg, spv::SelectionControlMask::MaskNone);
            m.Emit(Op::OpBranchConditional, node.condition, l, r);
            m.Emit(Op::OpLabel, l);
            const Id x = self(self, node.yes), a_lbl = m.current;
            if (Failed()) return zero;
            m.Emit(Op::OpBranch, mg);
            m.Emit(Op::OpLabel, r);
            const Id y = self(self, node.no), b_lbl = m.current;
            if (Failed()) return zero;
            m.Emit(Op::OpBranch, mg);
            m.Emit(Op::OpLabel, mg);
            return reduction ? zero : m.Expr(type, Op::OpPhi, x, a_lbl, y, b_lbl);
        }
        const Id ptr = work ? ScratchWord(Storage::Workgroup, block, byte, wide)
                            : StorageWord(key, byte, true, disp, wide ? 8u : 4u, true);
        if (Failed()) return zero;
        if (cas) {
            return m.Effect(type, Op::OpAtomicCompareExchange, ptr, scope, sem,
                            K(work ? 0x102u : 0x42u), repl, arg);
        }
        if (fn == 3u || fn == 4u) {
            const Id acq = K(work ? 0x102u : 0x42u);
            const Id start = m.Effect(m.U32, Op::OpAtomicLoad, ptr, scope, acq);
            const Id pre = m.current, lp = m.Fresh(), dn = m.Fresh(), lt = m.Fresh(), up = m.Fresh();
            m.Emit(Op::OpBranch, lp);
            m.Emit(Op::OpLabel, lp);
            const Id old = m.Expr(m.U32, Op::OpPhi, start, pre, zero, lt);
            m.Emit(Op::OpLoopMerge, dn, lt, spv::LoopControlMask::MaskNone);
            m.Emit(Op::OpBranch, up);
            m.Emit(Op::OpLabel, up);
            Id next;
            if (fn == 3u) next = m.Select(m.Compare(Op::OpUGreaterThanEqual, old, arg), zero, Plus(old, one));
            else {
                const Id rst = Combine(Inv(Test(old)), 1, m.Compare(Op::OpUGreaterThan, old, arg));
                next = m.Select(rst, arg, Minus(old, one));
            }
            const Id obs = m.Effect(m.U32, Op::OpAtomicCompareExchange, ptr, scope, sem, acq, next, old);
            m.Emit(Op::OpBranchConditional, m.Compare(Op::OpIEqual, obs, old), dn, lt);
            m.Emit(Op::OpLabel, lt);
            m.Emit(Op::OpBranch, lp);
            m.ClosePhi(old, obs);
            m.Emit(Op::OpLabel, dn);
            return old;
        }
        const Op ops[]{Op::OpAtomicIAdd, sign ? Op::OpAtomicSMin : Op::OpAtomicUMin,
                       sign ? Op::OpAtomicSMax : Op::OpAtomicUMax, Op::OpNop, Op::OpNop,
                       Op::OpAtomicAnd, Op::OpAtomicOr, Op::OpAtomicXor, Op::OpAtomicExchange};
        return m.Effect(type, ops[fn], ptr, scope, sem, arg);
    };
    const Id res = apply(apply, addr.source);
    if (Failed() || (reduction && !join)) return;
    Id lo = wide ? Half(res, 0) : res;
    Id hi = wide ? Half(res, 1) : zero;
    if (join) {
        const Id tail = m.current;
        m.Emit(Op::OpBranch, join);
        m.Emit(Op::OpLabel, join);
        if (!reduction) {
            lo = m.Expr(m.U32, Op::OpPhi, lo, tail, Read(ins.D()).id, active);
            if (wide) hi = m.Expr(m.U32, Op::OpPhi, hi, tail, Read(ins.D() + 1u).id, active);
        }
        guard = m.True;
    }
    if (reduction) return;
    Dest(lo);
    if (wide) Write(ins.D() + 1u, {hi});
}

void MaxwellTranslator::ExecAldAst(bool store) {
    const bool tess = Stage() == ProgramStage::TessControl || Stage() == ProgramStage::TessEvaluation;
    if (!tess && Stage() != ProgramStage::Vertex && Stage() != ProgramStage::VertexA &&
        Stage() != ProgramStage::Geometry) {
        Reject("attribute stage");
        return;
    }
    const unsigned offset = ins.U<20, 10>();
    const bool patch = ins.Bit<31>();
    const bool output = !store && ins.Bit<32>();
    if ((offset & 3u) || (!tess && (patch || output))) {
        Reject("attribute mode");
        return;
    }
    const unsigned n = ins.U<47, 2>() + 1u;
    const Id vertex = Read(ins.Reg39()).id;
    const Id idx_reg = ins.A();
    const Id active = guard;
    Id merge = 0;
    if (store && active != m.True) {
        const Id label = m.Fresh();
        merge = m.Fresh();
        m.Emit(Op::OpSelectionMerge, merge, spv::SelectionControlMask::MaskNone);
        m.Emit(Op::OpBranchConditional, active, label, merge);
        m.Emit(Op::OpLabel, label);
    }
    if (idx_reg == 255u) {
        for (unsigned j = 0; j < n; ++j) {
            if (tess && (!store || Stage() == ProgramStage::TessControl)) {
                PatchAccess(offset + 4u * j, vertex, store, patch, store || output, j);
            } else if (store) {
                ExportWord(offset + 4u * j, Read(ins.D() + j).id);
            } else {
                Write(ins.D() + j, {AttributeWord(offset + 4u * j, vertex)});
            }
        }
    } else {
        if (patch || (tess && store)) { Reject("indexed patch access"); return; }
        const Id base_off = Read(idx_reg).id;
        for (unsigned j = 0; j < n; ++j) {
            const Id eff = j ? Plus(base_off, K(j * 4u)) : base_off;
            if (m.Known(eff)) {
                const uint32_t addr = m.Bits(eff);
                if (store) ExportWord(addr, Read(ins.D() + j).id);
                else Write(ins.D() + j, {AttributeWord(addr, vertex)});
            } else if (!store && (Stage() == ProgramStage::Vertex || Stage() == ProgramStage::VertexA)) {
                // Dynamic vertex input indexing via AL2P (e.g. skinning attributes).
                Id val = zero;
                bool any = false;
                const auto* hdr_bytes = reinterpret_cast<const uint8_t*>(io.header.data());
                for (unsigned g = 0; g < 32u; ++g) {
                    const uint8_t mask4 = uint8_t((hdr_bytes[24 + (g >> 1)] >> ((g & 1u) * 4u)) & 0xfu);
                    if (!mask4) continue;
                    for (unsigned c = 0; c < 4u; ++c) {
                        if (!(mask4 & (1u << c))) continue;
                        const unsigned slot_off = 0x80u + g * 16u + c * 4u;
                        val = m.Select(m.Compare(Op::OpIEqual, eff, K(slot_off)),
                                       AttributeWord(slot_off, vertex), val);
                        any = true;
                    }
                }
                if (!any) {
                    for (unsigned g = 0; g < 16u; ++g) {
                        if (input_.env && input_.env->has_vtx_attribs && (input_.env->vtx_attrib_regs[g] & 0x40u))
                            continue;
                        for (unsigned c = 0; c < 4u; ++c) {
                            const unsigned slot_off = 0x80u + g * 16u + c * 4u;
                            val = m.Select(m.Compare(Op::OpIEqual, eff, K(slot_off)),
                                           AttributeWord(slot_off, vertex), val);
                        }
                    }
                }
                Write(ins.D() + j, {val});
            } else {
                Reject("indexed attribute");
                return;
            }
        }
    }
    if (merge) {
        m.Emit(Op::OpBranch, merge);
        m.Emit(Op::OpLabel, merge);
    }
}

void MaxwellTranslator::ExecIpa() {
    if (Stage() != ProgramStage::Fragment) { Reject("IPA stage"); return; }
    const unsigned sample_mode = ins.U<52, 2>();
    const unsigned interp_mode = ins.U<54, 2>();
    if (sample_mode > 1u || interp_mode > 2u) { Reject("IPA mode"); return; }
    const bool centroid = sample_mode == 1u;
    const bool flat = interp_mode == 2u;
    const bool indexed = ins.Bit<38>() && ins.A() != 255u;
    const unsigned addr = ins.U<30, 8>() * 4u;

    auto fetch = [&](unsigned off, Id* raw = nullptr) { return FragmentInput(off, centroid, flat, raw); };
    Id value;
    if (!indexed) {
        value = fetch(addr);
    } else {
        const Id idx = Read(ins.A()).id;
        if (m.Known(idx)) {
            value = fetch(m.Bits(idx));
        } else {
            value = m.Real(0.0f);
            Id raw_value = m.Real(0.0f);
            bool found = false;
            for (unsigned slot = 0; slot < 128u; ++slot) {
                if (!((link_.interpolation[slot / 16u] >> (2u * (slot % 16u))) & 3u)) continue;
                const unsigned next = 0x80u + slot * 4u;
                Id raw_next = 0;
                const Id pass_next = fetch(next, &raw_next);
                const Id hit = m.Compare(Op::OpIEqual, idx, K(next));
                value = m.Select(hit, pass_next, value);
                raw_value = m.Select(hit, raw_next, raw_value);
                found = true;
            }
            if (!found) { Reject("indirect IPA map"); return; }
            io.numerators.push_back({value, raw_value, centroid});
        }
    }
    if (interp_mode == 1u) {
        const Id mul = ToF(Read(ins.Reg20()).id);
        bool folded = false;
        for (auto [w, cen] : io.w) {
            if (w != mul) continue;
            for (auto term : io.numerators) {
                if (term.id == value && term.centroid == cen) {
                    value = term.interpolated;
                    folded = true;
                    break;
                }
            }
            if (folded) break;
        }
        if (!folded) value = m.Precise(m.Binary(Op::OpFMul, value, mul));
    }
    if (ins.Bit<51>()) value = ClampUnit(value);
    Dest(ToU(value));
}

void MaxwellTranslator::ExecIsberd() {
    if (ins.Bit<32>()) { Reject("ISBERD.O"); return; }
    const unsigned mode = ins.U<33, 2>();
    if (mode != 0u) {
        unsigned idx_val = ins.U<24, 8>();
        if (ins.A() != 255u) { Reject("ISBERD dynamic mode"); return; }
        if (mode == 2u) Dest(AttributeWord(idx_val, zero));
        else if (mode == 3u) Dest(AttributeWord(idx_val, zero));
        else Reject("ISBERD patch");
        return;
    }
    if (ins.Bit<31>()) {
        m.Require(Capability::GroupNonUniform);
        Dest(Plus(Read(ins.A()).id, StateId(Builtin::SubgroupLocalInvocationId)));
    } else {
        Dest(Read(ins.A()));
    }
}

void MaxwellTranslator::ExecOut(Id stream) {
    if (Stage() != ProgramStage::Geometry) { Reject("OUT stage"); return; }
    if (stream != zero && !(m.Known(stream) && (m.Bits(stream) & 3u) == 0u)) {
        Reject("geometry stream");
        return;
    }
    const bool do_emit = ins.Bit<39>();
    const bool do_cut = ins.Bit<40>();
    Id join = 0;
    if (guard != m.True) {
        const Id lbl = m.Fresh();
        join = m.Fresh();
        m.Emit(Op::OpSelectionMerge, join, spv::SelectionControlMask::MaskNone);
        m.Emit(Op::OpBranchConditional, guard, lbl, join);
        m.Emit(Op::OpLabel, lbl);
    }
    if (do_emit) {
        ExportPosition();
        m.Emit(Op::OpEmitVertex);
    }
    if (do_cut) m.Emit(Op::OpEndPrimitive);
    if (join) {
        m.Emit(Op::OpBranch, join);
        m.Emit(Op::OpLabel, join);
    }
    Dest(zero);
}

void MaxwellTranslator::ExecPixld() {
    if (Stage() != ProgramStage::Fragment || ins.U<45, 3>() != 7u) { Reject("PIXLD mode"); return; }
    const unsigned mode = ins.U<31, 3>();
    if (mode == 5u) {
        m.Require(Capability::SampleRateShading);
        if (!io.sample_id) {
            io.sample_id = m.Builtin(Builtin::SampleId, m.S32);
            m.Decorate(io.sample_id, Decoration::Flat);
        }
        Dest(ToU(m.Expr(m.S32, Op::OpLoad, io.sample_id)));
    } else {
        Reject("PIXLD selector");
    }
}

void MaxwellTranslator::ExecTexs() {
    const bool f32 = ins.Bit<59>();
    const unsigned enc = ins.U<53, 4>();
    const unsigned swiz = ins.U<50, 3>();
    const unsigned ra = ins.A(), rb = ins.Reg20(), da = ins.D(), db = ins.U<28, 8>();
    const uint32_t cbuf_off = ins.U<36, 13>() * 4u;
    const Value handle{0, (TexCbufBank() << 16) | cbuf_off};

    static constexpr unsigned kRgLut[8]{1, 2, 4, 8, 3, 9, 10, 12};
    static constexpr unsigned kRgbaLut[5]{7, 11, 13, 14, 15};
    const unsigned mask = (db == 255u) ? (swiz < 8u ? kRgLut[swiz] : 0u) : (swiz < 5u ? kRgbaLut[swiz] : 0u);
    if (!mask) { Reject("TEXS swizzle"); return; }

    Dim dim = Dim::Dim2D;
    bool array = false, depth = false, implicit = false, has_lod = false;
    Id coords = 0, lod = m.Real(0.0f), dref = 0;
    auto array_layer = [&]() {
        return m.Expr(m.F32, Op::OpConvertUToF, And(Read(ra).id, K(0xffffu)));
    };
    auto vec2 = [&](unsigned r0, unsigned r1) {
        const Id v[]{ToF(Read(r0).id), ToF(Read(r1).id)};
        return VectorOf(m.F32, v, 2);
    };
    auto vec3 = [&](unsigned r0, unsigned r1, unsigned r2) {
        const Id v[]{ToF(Read(r0).id), ToF(Read(r1).id), ToF(Read(r2).id)};
        return VectorOf(m.F32, v, 3);
    };
    switch (enc) {
    case 0: dim = Dim::Dim1D; coords = ToF(Read(ra).id); has_lod = true; break;
    case 1: dim = Dim::Dim2D; coords = vec2(ra, rb); implicit = true; break;
    case 2: dim = Dim::Dim2D; coords = vec2(ra, rb); has_lod = true; break;
    case 3: dim = Dim::Dim2D; coords = vec2(ra, ra + 1u); lod = ToF(Read(rb).id); has_lod = true; break;
    case 4: dim = Dim::Dim2D; depth = true; coords = vec2(ra, ra + 1u); dref = ToF(Read(rb).id); implicit = true; break;
    case 5: dim = Dim::Dim2D; depth = true; coords = vec2(ra, ra + 1u); lod = ToF(Read(rb).id); dref = ToF(Read(rb + 1u).id); has_lod = true; break;
    case 6: dim = Dim::Dim2D; depth = true; coords = vec2(ra, ra + 1u); dref = ToF(Read(rb).id); has_lod = true; break;
    case 7: { dim = Dim::Dim2D; array = true; const Id v[]{ToF(Read(ra + 1u).id), ToF(Read(rb).id), array_layer()}; coords = VectorOf(m.F32, v, 3); implicit = true; break; }
    case 8: { dim = Dim::Dim2D; array = true; const Id v[]{ToF(Read(ra + 1u).id), ToF(Read(rb).id), array_layer()}; coords = VectorOf(m.F32, v, 3); has_lod = true; break; }
    case 9: { dim = Dim::Dim2D; array = true; depth = true; const Id v[]{ToF(Read(ra + 1u).id), ToF(Read(rb).id), array_layer()}; coords = VectorOf(m.F32, v, 3); dref = ToF(Read(rb + 1u).id); has_lod = true; break; }
    case 10: dim = Dim::Dim3D; coords = vec3(ra, ra + 1u, rb); implicit = true; break;
    case 11: dim = Dim::Dim3D; coords = vec3(ra, ra + 1u, rb); has_lod = true; break;
    case 12: dim = Dim::Cube; coords = vec3(ra, ra + 1u, rb); implicit = true; break;
    case 13: dim = Dim::Cube; coords = vec3(ra, ra + 1u, rb); lod = ToF(Read(rb + 1u).id); has_lod = true; break;
    default: Reject("TEXS encoding"); return;
    }
    const bool use_implicit = implicit && (Stage() == ProgramStage::Fragment);
    const Id sampled = ImageHandle(handle, dim, array, false, false, false, depth);
    if (Failed()) return;
    const Id vec4 = m.Vector(m.F32, 4);
    Id res_vals[4]{};
    if (depth) {
        const Id s = use_implicit ? m.Expr(m.F32, Op::OpImageSampleDrefImplicitLod, sampled, coords, dref)
                                  : m.ImageExpr(m.F32, Op::OpImageSampleDrefExplicitLod, 3, sampled, coords, dref, Word(ImageOp::Lod), has_lod ? lod : m.Real(0.0f));
        res_vals[0] = res_vals[1] = res_vals[2] = ToU(s);
        res_vals[3] = K(0x3f800000u);
    } else {
        const Id s = use_implicit ? m.Expr(vec4, Op::OpImageSampleImplicitLod, sampled, coords)
                                  : m.ImageExpr(vec4, Op::OpImageSampleExplicitLod, 2, sampled, coords, Word(ImageOp::Lod), has_lod ? lod : m.Real(0.0f));
        for (unsigned c = 0; c < 4u; ++c) res_vals[c] = ToU(m.Extract(m.F32, s, c));
    }
    if (!f32) {
        Id packed[4]{zero, zero, zero, zero};
        unsigned used = 0;
        for (unsigned c = 0; c < 4u; ++c) if (mask & (1u << c)) packed[used++] = res_vals[c];
        Write(da, {PackHalf(ToF(packed[0]), ToF(packed[1]), 0)});
        if (used > 2u) Write(db, {PackHalf(ToF(packed[2]), ToF(packed[3]), 0)});
    } else {
        unsigned slot = 0;
        for (unsigned c = 0; c < 4u; ++c) {
            if (!(mask & (1u << c))) continue;
            const unsigned dst = (slot < 2u) ? (da + slot) : (db + slot - 2u);
            Write(dst, {res_vals[c]});
            ++slot;
        }
    }
}

void MaxwellTranslator::ExecTlds() {
    const bool f32 = ins.Bit<59>();
    const unsigned enc = ins.U<53, 4>();
    const unsigned swiz = ins.U<50, 3>();
    const unsigned ra = ins.A(), rb = ins.Reg20(), da = ins.D(), db = ins.U<28, 8>();
    const Value handle{0, (TexCbufBank() << 16) | (ins.U<36, 13>() * 4u)};
    static constexpr unsigned kRgLut[8]{1, 2, 4, 8, 3, 9, 10, 12};
    static constexpr unsigned kRgbaLut[5]{7, 11, 13, 14, 15};
    const unsigned mask = (db == 255u) ? (swiz < 8u ? kRgLut[swiz] : 0u) : (swiz < 5u ? kRgbaLut[swiz] : 0u);
    if (!mask) { Reject("TLDS swizzle"); return; }

    Dim dim = Dim::Dim2D;
    bool array = false, multi = false, has_off = false, linear = false;
    Id coords = 0, lod = zero, ms_idx = zero, off_reg = 0;
    switch (enc) {
    case 0: dim = Dim::Buffer; linear = true; coords = Read(ra).id; break; // 1D LZ -> linear buffer or 1D
    case 1: dim = Dim::Dim1D; coords = Read(ra).id; lod = Read(rb).id; break;
    case 2: { dim = Dim::Dim2D; const Id v[]{Read(ra).id, Read(rb).id}; coords = VectorOf(m.U32, v, 2); break; }
    case 4: { dim = Dim::Dim2D; const Id v[]{Read(ra).id, Read(ra + 1u).id}; coords = VectorOf(m.U32, v, 2); has_off = true; off_reg = Read(rb).id; break; }
    case 5: { dim = Dim::Dim2D; const Id v[]{Read(ra).id, Read(ra + 1u).id}; coords = VectorOf(m.U32, v, 2); lod = Read(rb).id; break; }
    case 6: { dim = Dim::Dim2D; multi = true; const Id v[]{Read(ra).id, Read(ra + 1u).id}; coords = VectorOf(m.U32, v, 2); ms_idx = Read(rb).id; break; }
    case 7: { dim = Dim::Dim3D; const Id v[]{Read(ra).id, Read(ra + 1u).id, Read(rb).id}; coords = VectorOf(m.U32, v, 3); break; }
    case 8: { dim = Dim::Dim2D; array = true; const Id v[]{Read(rb).id, Read(rb + 1u).id, And(Read(ra).id, K(0xffffu))}; coords = VectorOf(m.U32, v, 3); break; }
    case 12: { dim = Dim::Dim2D; array = false; const Id v[]{Read(ra).id, Read(ra + 1u).id}; coords = VectorOf(m.U32, v, 2); lod = Read(rb).id; has_off = true; off_reg = Read(rb + 1u).id; break; }
    default: Reject("TLDS encoding"); return;
    }
    const Id scalar = linear ? BufferScalar(handle) : m.F32;
    const Id sampled = ImageHandle(handle, dim, array, multi, false, false, false, false, scalar);
    if (Failed()) return;
    const Id image = linear ? sampled : m.Expr(m.Image(dim, array, multi, false), Op::OpImage, sampled);
    Id offset = 0;
    if (has_off) {
        const Id packed = SingleLiteral(m.IfTrue(off_reg, guard));
        if (m.Known(packed)) {
            const Id v[]{m.Literal(m.S32, uint32_t(int32_t(m.Bits(packed) << 28) >> 28)),
                         m.Literal(m.S32, uint32_t(int32_t((m.Bits(packed) >> 4) << 28) >> 28))};
            offset = m.SignedVector(v, 2);
        } else {
            const Id v[]{
                Plus(m.Extract(m.U32, coords, 0), m.Expr(m.U32, Op::OpBitFieldSExtract, packed, zero, K(4u))),
                Plus(m.Extract(m.U32, coords, 1), m.Expr(m.U32, Op::OpBitFieldSExtract, packed, K(4u), K(4u)))
            };
            coords = VectorOf(m.U32, v, 2);
        }
    }
    const Id vec4 = m.Vector(scalar, 4);
    const Id res = linear ? m.Expr(vec4, Op::OpImageFetch, image, coords)
                          : (offset ? m.ImageExpr(vec4, Op::OpImageFetch, 2, image, coords,
                                                  Word(multi ? ImageOp::Sample : ImageOp::Lod) | Word(ImageOp::ConstOffset),
                                                  multi ? ms_idx : lod, offset)
                                    : m.ImageExpr(vec4, Op::OpImageFetch, 2, image, coords,
                                                  Word(multi ? ImageOp::Sample : ImageOp::Lod),
                                                  multi ? ms_idx : lod));
    Id res_vals[4]{};
    for (unsigned c = 0; c < 4u; ++c) res_vals[c] = ToU(m.Extract(scalar, res, c));
    if (!f32) {
        Id packed[4]{zero, zero, zero, zero};
        unsigned used = 0;
        for (unsigned c = 0; c < 4u; ++c) if (mask & (1u << c)) packed[used++] = res_vals[c];
        Write(da, {PackHalf(ToF(packed[0]), ToF(packed[1]), 0)});
        if (used > 2u) Write(db, {PackHalf(ToF(packed[2]), ToF(packed[3]), 0)});
    } else {
        unsigned slot = 0;
        for (unsigned c = 0; c < 4u; ++c) {
            if (!(mask & (1u << c))) continue;
            Write((slot < 2u) ? (da + slot) : (db + slot - 2u), {res_vals[c]});
            ++slot;
        }
    }
}

void MaxwellTranslator::ExecTld4s() {
    const bool f16 = ins.Bit<55>();
    const unsigned comp = ins.U<52, 2>();
    const bool aoffi = ins.Bit<51>();
    const bool dc = ins.Bit<50>();
    const unsigned ra = ins.A(), rb = ins.Reg20(), da = ins.D(), db = ins.U<28, 8>();
    const Value handle{0, (TexCbufBank() << 16) | (ins.U<36, 13>() * 4u)};
    const Id sampled = ImageHandle(handle, Dim::Dim2D, false, false, false, false, dc);
    if (Failed()) return;
    Id coords = 0, offset = 0, dref = 0;
    bool dyn_offset = false;
    unsigned off_r = rb;
    if (aoffi || dc) {
        const Id v[]{ToF(Read(ra).id), ToF(Read(ra + 1u).id)};
        coords = VectorOf(m.F32, v, 2);
        if (aoffi) {
            const Id packed = SingleLiteral(m.IfTrue(Read(off_r++).id, guard));
            if (m.Known(packed)) {
                const Id ov[]{m.Literal(m.S32, uint32_t(int32_t(m.Bits(packed) << 26) >> 26)),
                              m.Literal(m.S32, uint32_t(int32_t((m.Bits(packed) >> 8) << 26) >> 26))};
                offset = m.SignedVector(ov, 2);
            } else {
                const Id ov[]{ToI(m.Expr(m.U32, Op::OpBitFieldSExtract, packed, zero, K(6u))),
                              ToI(m.Expr(m.U32, Op::OpBitFieldSExtract, packed, K(8u), K(6u)))};
                offset = VectorOf(m.S32, ov, 2);
                dyn_offset = true;
            }
        }
        if (dc) dref = ToF(Read(off_r).id);
    } else {
        const Id v[]{ToF(Read(ra).id), ToF(Read(rb).id)};
        coords = VectorOf(m.F32, v, 2);
    }
    const Id vec4 = m.Vector(m.F32, 4);
    const Op op = dc ? Op::OpImageDrefGather : Op::OpImageGather;
    const Id target = dc ? dref : K(comp);
    if (offset) m.Require(Capability::ImageGatherExtended);
    const uint32_t oflag = Word(dyn_offset ? ImageOp::Offset : ImageOp::ConstOffset);
    const Id res = offset ? m.ImageExpr(vec4, op, 3, sampled, coords, target, oflag, offset)
                          : m.Expr(vec4, op, sampled, coords, target);
    Id vals[4]{};
    for (unsigned c = 0; c < 4u; ++c) vals[c] = ToU(m.Extract(m.F32, res, c));
    if (f16) {
        Write(da, {PackHalf(ToF(vals[0]), ToF(vals[1]), 0)});
        Write(db, {PackHalf(ToF(vals[2]), ToF(vals[3]), 0)});
    } else {
        Write(da, {vals[0]});
        Write(da + 1u, {vals[1]});
        Write(db, {vals[2]});
        Write(db + 1u, {vals[3]});
    }
}

void MaxwellTranslator::ExecTex(bool bindless) {
    if (ins.U<51, 3>() != 7u) { Reject("sparse TEX"); return; }
    const bool aoffi = bindless ? ins.Bit<36>() : ins.Bit<54>();
    const unsigned blod = bindless ? ins.U<37, 3>() : ins.U<55, 3>();
    const bool lc = bindless ? ins.Bit<40>() : ins.Bit<58>();
    if (lc || blod == 4u || blod == 5u) { Reject("TEX lod mode"); return; }
    const bool dc = ins.Bit<50>();
    const unsigned type = ins.U<28, 3>(), mask = ins.U<31, 4>();
    if (type == 5u) { Reject("3D array TEX"); return; }
    constexpr Dim dims[]{Dim::Dim1D, Dim::Dim1D, Dim::Dim2D, Dim::Dim2D, Dim::Dim3D, Dim::Dim3D, Dim::Cube, Dim::Cube};
    constexpr bool arrs[]{false, true, false, true, false, true, false, true};
    constexpr unsigned counts[]{1, 1, 2, 2, 3, 3, 3, 3};
    const Dim dim = dims[type];
    const bool array = arrs[type];
    const unsigned count = counts[type];
    const unsigned cr = ins.A();
    Id cv[4]{};
    for (unsigned i = 0; i < count; ++i) cv[i] = ToF(Read(cr + i + unsigned(array)).id);
    if (array) cv[count] = m.Expr(m.F32, Op::OpConvertUToF, And(Read(cr).id, K(0xffffu)));
    const Id coords = VectorOf(m.F32, cv, count + unsigned(array));

    unsigned mr = ins.Reg20();
    const Value handle = bindless ? Read(mr++) : Value{0, (TexCbufBank() << 16) | (ins.U<36, 13>() * 4u)};
    const bool explicit_lod = (blod == 1u || blod == 3u || blod == 7u);
    const bool bias = (blod == 2u || blod == 6u);
    const Id lod = (blod >= 2u) ? ToF(Read(mr++).id) : m.Real(0.0f);
    Id offset = 0;
    Id dyn_aoffi = 0;
    if (aoffi) {
        if (dim == Dim::Cube) { Reject("cube offset"); return; }
        const Id packed = SingleLiteral(m.IfTrue(Read(mr++).id, guard));
        if (m.Known(packed)) {
            Id ov[3]{};
            for (unsigned i = 0; i < count; ++i)
                ov[i] = m.Literal(m.S32, uint32_t(int32_t((m.Bits(packed) >> (4u * i)) << 28) >> 28));
            offset = m.SignedVector(ov, count);
        } else {
            dyn_aoffi = packed;
        }
    }
    const Id dref = dc ? ToF(Read(mr++).id) : 0;
    const Id sampled = ImageHandle(handle, dim, array, false, false, false, dc);
    if (Failed()) return;

    const bool implicit = (Stage() == ProgramStage::Fragment) && !explicit_lod;
    Id sample_coords = coords;
    if (dyn_aoffi) {
        // Vulkan SPIR-V forbids runtime ImageOp::Offset on OpImageSample*; shift normalized
        // spatial coordinates by signed 4-bit texel offset / mip level extent instead.
        m.Require(Capability::ImageQuery);
        const Id img = m.Expr(m.Image(dim, array, false, false, dc), Op::OpImage, sampled);
        Id lod_u = zero;
        if (explicit_lod && blod != 1u) {
            const Id lvls = m.Expr(m.U32, Op::OpImageQueryLevels, img);
            const Id max_lvl = Minus(m.Ext(m.U32, GLSLstd450UMax, lvls, one), one);
            const Id fl = m.Ext(m.F32, GLSLstd450FMax, m.Ext(m.F32, GLSLstd450Floor, lod), m.Real(0.0f));
            lod_u = m.Ext(m.U32, GLSLstd450UMin, m.Expr(m.U32, Op::OpConvertFToU, fl), max_lvl);
        } else if (implicit) {
            const Id qlod = m.Expr(m.Vector(m.F32, 2), Op::OpImageQueryLod, sampled, VectorOf(m.F32, cv, count));
            const Id mip_f = bias ? m.Binary(Op::OpFAdd, m.Extract(m.F32, qlod, 1), lod)
                                  : m.Extract(m.F32, qlod, 0);
            const Id lvls = m.Expr(m.U32, Op::OpImageQueryLevels, img);
            const Id max_lvl = Minus(m.Ext(m.U32, GLSLstd450UMax, lvls, one), one);
            const Id fl = m.Ext(m.F32, GLSLstd450FMax, m.Ext(m.F32, GLSLstd450Floor, mip_f), m.Real(0.0f));
            lod_u = m.Ext(m.U32, GLSLstd450UMin, m.Expr(m.U32, Op::OpConvertFToU, fl), max_lvl);
        }
        const unsigned qcomps = count + unsigned(array);
        const Id qtype = (qcomps == 1u) ? m.U32 : m.Vector(m.U32, qcomps);
        const Id qsize = m.Expr(qtype, Op::OpImageQuerySizeLod, img, lod_u);
        Id scv[4]{cv[0], cv[1], cv[2], cv[3]};
        for (unsigned i = 0; i < count; ++i) {
            const Id soff = ToI(m.Expr(m.U32, Op::OpBitFieldSExtract, dyn_aoffi, K(4u * i), K(4u)));
            const Id foff = m.Expr(m.F32, Op::OpConvertSToF, soff);
            const Id dim_u = (qcomps == 1u) ? qsize : m.Extract(m.U32, qsize, i);
            const Id dim_f = m.Ext(m.F32, GLSLstd450FMax, m.Expr(m.F32, Op::OpConvertUToF, dim_u), m.Real(1.0f));
            scv[i] = m.Binary(Op::OpFAdd, scv[i], m.Binary(Op::OpFDiv, foff, dim_f));
        }
        sample_coords = VectorOf(m.F32, scv, count + unsigned(array));
    }
    const Id vec4 = m.Vector(m.F32, 4);
    auto sample = [&](Id res_ty, Op op, auto... args) {
        constexpr unsigned m_idx = unsigned(sizeof...(args));
        if (implicit && !bias) {
            return offset ? m.ImageExpr(res_ty, op, m_idx, args..., Word(ImageOp::ConstOffset), offset)
                          : m.Expr(res_ty, op, args...);
        }
        const uint32_t flag = implicit ? Word(ImageOp::Bias) : Word(ImageOp::Lod);
        const Id detail = (bias && !implicit) ? m.Real(0.0f) : lod;
        return offset ? m.ImageExpr(res_ty, op, m_idx, args..., flag | Word(ImageOp::ConstOffset), detail, offset)
                      : m.ImageExpr(res_ty, op, m_idx, args..., flag, detail);
    };
    unsigned dst = ins.D();
    if (dc) {
        const Op op = implicit ? Op::OpImageSampleDrefImplicitLod : Op::OpImageSampleDrefExplicitLod;
        const Id s = sample(m.F32, op, sampled, sample_coords, dref);
        for (unsigned c = 0; c < 4u; ++c) {
            if (!(mask & (1u << c))) continue;
            Write(dst++, {c < 3u ? ToU(s) : K(0x3f800000u)});
        }
    } else {
        const Op op = implicit ? Op::OpImageSampleImplicitLod : Op::OpImageSampleExplicitLod;
        const Id s = sample(vec4, op, sampled, sample_coords);
        for (unsigned c = 0; c < 4u; ++c) {
            if (!(mask & (1u << c))) continue;
            Write(dst++, {ToU(m.Extract(m.F32, s, c))});
        }
    }
}

void MaxwellTranslator::ExecTld(bool bindless) {
    if (ins.U<51, 3>() != 7u || ins.Bit<54>()) { Reject("TLD mode"); return; }
    const bool lod_en = ins.Bit<55>(), ms = ins.Bit<50>(), aoffi = ins.Bit<35>();
    const unsigned type = ins.U<28, 3>(), mask = ins.U<31, 4>();
    if (type == 5u || (ms && type != 2u)) { Reject("TLD shape"); return; }
    constexpr Dim dims[]{Dim::Dim1D, Dim::Dim1D, Dim::Dim2D, Dim::Dim2D, Dim::Dim3D, Dim::Dim3D, Dim::Cube, Dim::Cube};
    constexpr bool arrs[]{false, true, false, true, false, true, false, true};
    constexpr unsigned counts[]{1, 1, 2, 2, 3, 3, 3, 3};
    const bool linear = (type == 0u && !lod_en && !aoffi && !ms);
    const Dim dim = linear ? Dim::Buffer : dims[type];
    const bool array = arrs[type];
    const unsigned count = counts[type];
    const unsigned cr = ins.A();
    Id cv[4]{};
    for (unsigned i = 0; i < count; ++i) cv[i] = Read(cr + i + unsigned(array)).id;
    if (array) cv[count] = And(Read(cr).id, K(0xffffu));
    const Id coords = VectorOf(m.U32, cv, count + unsigned(array));
    unsigned mr = ins.Reg20();
    const Value handle = bindless ? Read(mr++) : Value{0, (TexCbufBank() << 16) | (ins.U<36, 13>() * 4u)};
    const Id lod = lod_en ? Read(mr++).id : zero;
    Id offset = 0;
    Id fetch_coords = coords;
    if (aoffi) {
        if (dim == Dim::Cube) { Reject("cube TLD offset"); return; }
        const Id packed = SingleLiteral(m.IfTrue(Read(mr++).id, guard));
        if (m.Known(packed)) {
            Id ov[3]{};
            for (unsigned i = 0; i < count; ++i)
                ov[i] = m.Literal(m.S32, uint32_t(int32_t((m.Bits(packed) >> (4u * i)) << 28) >> 28));
            offset = m.SignedVector(ov, count);
        } else {
            Id fcv[4]{cv[0], cv[1], cv[2], cv[3]};
            for (unsigned i = 0; i < count; ++i)
                fcv[i] = Plus(fcv[i], m.Expr(m.U32, Op::OpBitFieldSExtract, packed, K(4u * i), K(4u)));
            fetch_coords = VectorOf(m.U32, fcv, count + unsigned(array));
        }
    }
    const Id ms_idx = ms ? Read(mr++).id : zero;
    const Id scalar = linear ? BufferScalar(handle) : m.F32;
    const Id sampled = ImageHandle(handle, dim, array, ms, false, false, false, false, scalar);
    if (Failed()) return;
    const Id image = linear ? sampled : m.Expr(m.Image(dim, array, ms, false), Op::OpImage, sampled);
    const Id vec4 = m.Vector(scalar, 4);
    const Id res = linear ? m.Expr(vec4, Op::OpImageFetch, image, fetch_coords)
                          : (offset ? m.ImageExpr(vec4, Op::OpImageFetch, 2, image, fetch_coords,
                                                  Word(ms ? ImageOp::Sample : ImageOp::Lod) | Word(ImageOp::ConstOffset),
                                                  ms ? ms_idx : lod, offset)
                                    : m.ImageExpr(vec4, Op::OpImageFetch, 2, image, fetch_coords,
                                                  Word(ms ? ImageOp::Sample : ImageOp::Lod),
                                                  ms ? ms_idx : lod));
    unsigned dst = ins.D();
    for (unsigned c = 0; c < 4u; ++c) {
        if (!(mask & (1u << c))) continue;
        Write(dst++, {ToU(m.Extract(scalar, res, c))});
    }
}

void MaxwellTranslator::ExecTld4(bool bindless) {
    if (ins.U<51, 3>() != 7u) { Reject("sparse TLD4"); return; }
    const unsigned comp = bindless ? ins.U<38, 2>() : ins.U<56, 2>();
    const unsigned off_mode = bindless ? ins.U<36, 2>() : ins.U<54, 2>();
    if (off_mode > 2u) { Reject("TLD4 offset mode"); return; }
    const bool dc = ins.Bit<50>();
    const unsigned type = ins.U<28, 3>(), mask = ins.U<31, 4>();
    if (type == 5u) { Reject("3D array TLD4"); return; }
    constexpr Dim dims[]{Dim::Dim1D, Dim::Dim1D, Dim::Dim2D, Dim::Dim2D, Dim::Dim3D, Dim::Dim3D, Dim::Cube, Dim::Cube};
    constexpr bool arrs[]{false, true, false, true, false, true, false, true};
    constexpr unsigned counts[]{1, 1, 2, 2, 3, 3, 3, 3};
    const Dim dim = dims[type];
    const bool array = arrs[type];
    const unsigned count = counts[type];
    const unsigned cr = ins.A();
    Id cv[4]{};
    for (unsigned i = 0; i < count; ++i) cv[i] = ToF(Read(cr + i + unsigned(array)).id);
    if (array) cv[count] = m.Expr(m.F32, Op::OpConvertUToF, And(Read(cr).id, K(0xffffu)));
    const Id coords = VectorOf(m.F32, cv, count + unsigned(array));
    unsigned mr = ins.Reg20();
    const Value handle = bindless ? Read(mr++) : Value{0, (TexCbufBank() << 16) | (ins.U<36, 13>() * 4u)};
    Id offset = 0;
    bool dyn_offset = false;
    if (off_mode == 1u) {
        if (dim == Dim::Cube) { Reject("cube TLD4 offset"); return; }
        const Id packed = SingleLiteral(m.IfTrue(Read(mr++).id, guard));
        if (m.Known(packed)) {
            Id ov[3]{};
            for (unsigned i = 0; i < count; ++i)
                ov[i] = m.Literal(m.S32, uint32_t(int32_t((m.Bits(packed) >> (8u * i)) << 26) >> 26));
            offset = m.SignedVector(ov, count);
        } else {
            Id ov[3]{};
            for (unsigned i = 0; i < count; ++i)
                ov[i] = ToI(m.Expr(m.U32, Op::OpBitFieldSExtract, packed, K(8u * i), K(6u)));
            offset = VectorOf(m.S32, ov, count);
            dyn_offset = true;
        }
    } else if (off_mode == 2u) {
        if (dim != Dim::Dim2D) { Reject("PTP gather shape"); return; }
        Id offsets[4]{};
        for (unsigned pair = 0; pair < 2u; ++pair) {
            const Id packed = m.IfTrue(Read(mr++).id, guard);
            if (!m.Known(packed)) { Reject("dynamic PTP gather"); return; }
            for (unsigned lane = 0; lane < 2u; ++lane) {
                const uint32_t w = m.Bits(packed) >> (16u * lane);
                const Id xy[]{m.Literal(m.S32, uint32_t(int32_t(int8_t(w)))),
                              m.Literal(m.S32, uint32_t(int32_t(int8_t(w >> 8))))};
                offsets[2u * pair + lane] = m.SignedVector(xy, 2);
            }
        }
        offset = m.GatherPattern(offsets);
    }
    const Id dref = dc ? ToF(Read(mr++).id) : 0;
    const Id sampled = ImageHandle(handle, dim, array, false, false, false, dc);
    if (Failed()) return;
    if (offset) m.Require(Capability::ImageGatherExtended);
    const Op op = dc ? Op::OpImageDrefGather : Op::OpImageGather;
    const Id target = dc ? dref : K(comp);
    const uint32_t flag = Word(off_mode == 2u ? ImageOp::ConstOffsets
                                              : (dyn_offset ? ImageOp::Offset : ImageOp::ConstOffset));
    const Id res = offset ? m.ImageExpr(m.Vector(m.F32, 4), op, 3, sampled, coords, target, flag, offset)
                          : m.Expr(m.Vector(m.F32, 4), op, sampled, coords, target);
    unsigned dst = ins.D();
    for (unsigned c = 0; c < 4u; ++c) {
        if (!(mask & (1u << c))) continue;
        Write(dst++, {ToU(m.Extract(m.F32, res, c))});
    }
}

void MaxwellTranslator::ExecTxd(bool bindless) {
    if (ins.U<51, 3>() != 7u || ins.Bit<50>()) { Reject("TXD mode"); return; }
    const bool aoffi = ins.Bit<35>();
    const unsigned type = ins.U<28, 3>(), mask = ins.U<31, 4>();
    if (type > 3u) { Reject("TXD shape"); return; }
    const Dim dim = (type < 2u) ? Dim::Dim1D : Dim::Dim2D;
    const bool array = (type == 1u || type == 3u);
    const unsigned count = (type < 2u) ? 1u : 2u;
    unsigned base = ins.A();
    const Value handle = bindless ? Read(base++) : Value{0, (TexCbufBank() << 16) | (ins.U<36, 13>() * 4u)};
    Id cv[3]{};
    for (unsigned i = 0; i < count; ++i) cv[i] = ToF(Read(base + i).id);
    const unsigned last_reg = base + count;
    if (array) cv[count] = m.Expr(m.F32, Op::OpConvertUToF, And(Read(last_reg).id, K(0xffffu)));
    const Id coords = VectorOf(m.F32, cv, count + unsigned(array));

    const unsigned dr = ins.Reg20();
    Id dx[2]{}, dy[2]{};
    for (unsigned i = 0; i < count; ++i) {
        dx[i] = ToF(Read(dr + i).id);
        dy[i] = ToF(Read(dr + count + i).id);
    }
    const Id vx = VectorOf(m.F32, dx, count), vy = VectorOf(m.F32, dy, count);
    Id offset = 0;
    Id dyn_aoffi = 0;
    if (aoffi) {
        const Id packed = SingleLiteral(m.IfTrue(Read(last_reg).id, guard));
        if (m.Known(packed)) {
            Id ov[2]{};
            for (unsigned i = 0; i < count; ++i)
                ov[i] = m.Literal(m.S32, uint32_t(int32_t((m.Bits(packed) >> (16u + 4u * i)) << 28) >> 28));
            offset = m.SignedVector(ov, count);
        } else {
            dyn_aoffi = packed;
        }
    }
    const Id sampled = ImageHandle(handle, dim, array, false, false, false, false);
    if (Failed()) return;
    Id sample_coords = coords;
    if (dyn_aoffi) {
        m.Require(Capability::ImageQuery);
        const Id img = m.Expr(m.Image(dim, array, false, false, false), Op::OpImage, sampled);
        const unsigned qcomps = count + unsigned(array);
        const Id qtype = (qcomps == 1u) ? m.U32 : m.Vector(m.U32, qcomps);
        const Id qsize = m.Expr(qtype, Op::OpImageQuerySizeLod, img, zero);
        Id scv[3]{cv[0], cv[1], cv[2]};
        for (unsigned i = 0; i < count; ++i) {
            const Id soff = ToI(m.Expr(m.U32, Op::OpBitFieldSExtract, dyn_aoffi, K(16u + 4u * i), K(4u)));
            const Id foff = m.Expr(m.F32, Op::OpConvertSToF, soff);
            const Id dim_u = (qcomps == 1u) ? qsize : m.Extract(m.U32, qsize, i);
            const Id dim_f = m.Ext(m.F32, GLSLstd450FMax, m.Expr(m.F32, Op::OpConvertUToF, dim_u), m.Real(1.0f));
            scv[i] = m.Binary(Op::OpFAdd, scv[i], m.Binary(Op::OpFDiv, foff, dim_f));
        }
        sample_coords = VectorOf(m.F32, scv, count + unsigned(array));
    }
    const Id vec4 = m.Vector(m.F32, 4);
    const Id res = offset ? m.ImageExpr(vec4, Op::OpImageSampleExplicitLod, 2, sampled, sample_coords,
                                        Word(ImageOp::Grad) | Word(ImageOp::ConstOffset), vx, vy, offset)
                          : m.ImageExpr(vec4, Op::OpImageSampleExplicitLod, 2, sampled, sample_coords,
                                        Word(ImageOp::Grad), vx, vy);
    unsigned dst = ins.D();
    for (unsigned c = 0; c < 4u; ++c) {
        if (!(mask & (1u << c))) continue;
        Write(dst++, {ToU(m.Extract(m.F32, res, c))});
    }
}

void MaxwellTranslator::ExecTxq(bool bindless) {
    if (ins.U<22, 3>() != 1u) { Reject("TXQ mode"); return; }
    m.Require(Capability::ImageQuery);
    unsigned sr = ins.A();
    const Value handle = bindless ? Read(sr++) : Value{0, (TexCbufBank() << 16) | (ins.U<36, 13>() * 4u)};
    const Id sampled = ImageHandle(handle, Dim::Dim2D, false, false, false, false, false);
    if (Failed()) return;
    const Id image = m.Expr(m.Image(Dim::Dim2D, false, false, false), Op::OpImage, sampled);
    const Id size = m.Expr(m.Vector(m.U32, 2), Op::OpImageQuerySizeLod, image, Read(sr).id);
    const Id vals[]{m.Extract(m.U32, size, 0), m.Extract(m.U32, size, 1), one,
                    m.Expr(m.U32, Op::OpImageQueryLevels, image)};
    const unsigned mask = ins.U<31, 4>();
    unsigned dst = ins.D();
    for (unsigned c = 0; c < 4u; ++c) {
        if (!(mask & (1u << c))) continue;
        Write(dst++, {vals[c]});
    }
}

void MaxwellTranslator::ExecTmml(bool bindless) {
    if (Stage() != ProgramStage::Fragment || (ins.U<31, 4>() & 0xcu)) { Reject("TMML mode"); return; }
    m.Require(Capability::ImageQuery);
    const unsigned type = ins.U<28, 3>(), mask = ins.U<31, 4>();
    if (type == 5u) { Reject("3D array TMML"); return; }
    constexpr Dim dims[]{Dim::Dim1D, Dim::Dim1D, Dim::Dim2D, Dim::Dim2D, Dim::Dim3D, Dim::Dim3D, Dim::Cube, Dim::Cube};
    constexpr bool arrs[]{false, true, false, true, false, true, false, true};
    constexpr unsigned counts[]{1, 1, 2, 2, 3, 3, 3, 3};
    const bool array = arrs[type];
    const unsigned count = counts[type];
    Id cv[3]{};
    for (unsigned i = 0; i < count; ++i) cv[i] = ToF(Read(ins.A() + i + unsigned(array)).id);
    const Value handle = bindless ? Read(ins.Reg20()) : Value{0, (TexCbufBank() << 16) | (ins.U<36, 13>() * 4u)};
    const Id sampled = ImageHandle(handle, dims[type], array, false, false, false, false);
    if (Failed()) return;
    const Id levels = m.Expr(m.Vector(m.F32, 2), Op::OpImageQueryLod, sampled, VectorOf(m.F32, cv, count));
    auto fixed = [&](unsigned i) {
        const Id scaled = m.Binary(Op::OpFMul, m.Extract(m.F32, levels, i), m.Real(256.0f));
        return And(ToU(m.Expr(m.S32, Op::OpConvertFToS, m.Ext(m.F32, GLSLstd450RoundEven, scaled))), K(65535u));
    };
    const Id vals[]{fixed(1), fixed(0), zero, zero};
    unsigned dst = ins.D();
    for (unsigned c = 0; c < 4u; ++c) {
        if (!(mask & (1u << c))) continue;
        Write(dst++, {vals[c]});
    }
}

void MaxwellTranslator::ExecSurface(bool store) {
    const bool is_bound = ins.Bit<51>();
    const bool is_typed = ins.Bit<52>();
    const bool ba = is_typed && ins.Bit<23>();
    const unsigned dim_idx = ins.U<33, 3>();
    if (dim_idx > 5u || ins.U<49, 2>() != 0u) { Reject("surface mode"); return; }
    constexpr Dim dims[]{Dim::Dim1D, Dim::Buffer, Dim::Dim1D, Dim::Dim2D, Dim::Dim2D, Dim::Dim3D};
    constexpr unsigned lens[]{1, 1, 2, 2, 3, 3};
    constexpr bool arrs[]{false, false, true, false, true, false};
    const Value handle = is_bound ? Value{0, (TexCbufBank() << 16) | (ins.U<36, 13>() * 4u)} : Read(ins.Reg39());
    const Id image = ImageHandle(handle, dims[dim_idx], arrs[dim_idx], false, true, store, false, ba);
    if (Failed()) return;

    Id cv[3]{};
    for (unsigned i = 0; i < lens[dim_idx]; ++i) cv[i] = Read(ins.A() + i).id;
    if (ba) cv[0] = Shr(cv[0], K(2));
    const Id coords = VectorOf(m.U32, cv, lens[dim_idx]);

    unsigned mask = 0;
    if (is_typed) {
        const unsigned sz = ins.U<20, 3>();
        if (sz > 6u) { Reject("surface typed size"); return; }
        const unsigned nr = sz == 5u ? 2u : sz == 6u ? 4u : 1u;
        mask = (1u << nr) - 1u;
    } else {
        static constexpr unsigned kMask[16]{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15};
        mask = kMask[ins.U<20, 4>()];
        if (!mask) { Reject("surface swizzle"); return; }
    }
    const Id active = m.current;
    Id block = 0, join = 0;
    if (guard != m.True) {
        block = m.Fresh();
        join = m.Fresh();
        m.Emit(Op::OpSelectionMerge, join, spv::SelectionControlMask::MaskNone);
        m.Emit(Op::OpBranchConditional, guard, block, join);
        m.Emit(Op::OpLabel, block);
    }
    // ImageHandle(..., atomic=true) returns the UniformConstant pointer (for OpImageTexelPointer),
    // whereas OpImageRead/OpImageWrite require an OpLoad'd OpTypeImage value.
    const Id img_val = ba
        ? m.Expr(m.Image(dims[dim_idx], arrs[dim_idx], false, true, false, true), Op::OpLoad, image)
        : image;
    Id v[4]{};
    if (store) {
        if (ba) {
            const unsigned nr = std::popcount(mask);
            for (unsigned k = 0; k < nr; ++k) {
                Id c_k = coords;
                if (k != 0u) {
                    Id cv_k[3]{Plus(cv[0], K(k)), cv[1], cv[2]};
                    c_k = VectorOf(m.U32, cv_k, lens[dim_idx]);
                }
                const Id ch[]{Read(ins.D() + k).id, zero, zero, zero};
                m.Emit(Op::OpImageWrite, img_val, c_k, VectorOf(m.U32, ch, 4));
            }
        } else {
            unsigned src = 0;
            for (unsigned c = 0; c < 4u; ++c)
                v[c] = (mask & (1u << c)) ? ToF(Read(ins.D() + src++).id) : m.Real(0.0f);
            m.Emit(Op::OpImageWrite, img_val, coords, VectorOf(m.F32, v, 4));
        }
    } else {
        if (ba) {
            const unsigned nr = std::popcount(mask);
            for (unsigned k = 0; k < nr; ++k) {
                Id c_k = coords;
                if (k != 0u) {
                    Id cv_k[3]{Plus(cv[0], K(k)), cv[1], cv[2]};
                    c_k = VectorOf(m.U32, cv_k, lens[dim_idx]);
                }
                const Id res = m.Expr(m.Vector(m.U32, 4), Op::OpImageRead, img_val, c_k);
                v[k] = m.Extract(m.U32, res, 0);
            }
        } else {
            const Id res = m.Expr(m.Vector(m.F32, 4), Op::OpImageRead, img_val, coords);
            unsigned dst = 0;
            for (unsigned c = 0; c < 4u; ++c)
                if (mask & (1u << c)) v[dst++] = ToU(m.Extract(m.F32, res, c));
        }
    }
    if (join) {
        const Id block_tail = m.current;
        m.Emit(Op::OpBranch, join);
        m.Emit(Op::OpLabel, join);
        if (!store) {
            const unsigned cnt = std::popcount(mask);
            for (unsigned c = 0; c < cnt; ++c)
                v[c] = m.Expr(m.U32, Op::OpPhi, v[c], block_tail, Read(ins.D() + c).id, active);
        }
        guard = m.True;
    }
    if (!store) {
        const unsigned cnt = std::popcount(mask);
        for (unsigned c = 0; c < cnt; ++c) Write(ins.D() + c, {v[c]});
    }
}

void MaxwellTranslator::ExecSurfaceAtomic(bool reduction) {
    const bool is_bound = reduction ? ins.Bit<51>() : !ins.Bit<54>();
    const unsigned op = reduction ? ins.U<24, 3>() : ins.U<29, 4>();
    const unsigned dim_idx = ins.U<33, 3>();
    const unsigned sz = reduction ? ins.U<20, 3>() : ins.U<51, 3>();
    if (dim_idx > 5u || (sz != 0u && sz != 1u && sz != 6u) || op > 8u) {
        Reject("surface atomic mode");
        return;
    }
    constexpr Dim dims[]{Dim::Dim1D, Dim::Buffer, Dim::Dim1D, Dim::Dim2D, Dim::Dim2D, Dim::Dim3D};
    constexpr unsigned lens[]{1, 1, 2, 2, 3, 3};
    constexpr bool arrs[]{false, false, true, false, true, false};
    const Value handle = is_bound ? Value{0, (TexCbufBank() << 16) | (ins.U<36, 13>() * 4u)} : Read(ins.Reg39());
    const Id image = ImageHandle(handle, dims[dim_idx], arrs[dim_idx], false, true, true, false, true);
    if (Failed()) return;
    Id cv[3]{};
    for (unsigned i = 0; i < lens[dim_idx]; ++i) cv[i] = Read(ins.A() + i).id;
    const Id coords = VectorOf(m.U32, cv, lens[dim_idx]);
    const Id active = m.current;
    Id block = 0, join = 0;
    if (guard != m.True) {
        block = m.Fresh();
        join = m.Fresh();
        m.Emit(Op::OpSelectionMerge, join, spv::SelectionControlMask::MaskNone);
        m.Emit(Op::OpBranchConditional, guard, block, join);
        m.Emit(Op::OpLabel, block);
    }
    const bool sign = (sz == 1u);
    constexpr Op ops[]{Op::OpAtomicIAdd, Op::OpAtomicUMin, Op::OpAtomicUMax, Op::OpNop, Op::OpNop,
                       Op::OpAtomicAnd, Op::OpAtomicOr, Op::OpAtomicXor, Op::OpAtomicExchange};
    Op spv_op = ops[op];
    if (sign && op == 1u) spv_op = Op::OpAtomicSMin;
    if (sign && op == 2u) spv_op = Op::OpAtomicSMax;
    if (spv_op == Op::OpNop) { Reject("surface atomic op"); return; }
    const Id ptr = m.Expr(m.Pointer(Storage::Image, m.U32), Op::OpImageTexelPointer, image, coords, zero);
    const Id arg = Read(reduction ? ins.D() : ins.Reg20()).id;
    Id old = m.Effect(m.U32, spv_op, ptr, one, K(0x808u), arg);
    if (join) {
        const Id block_tail = m.current;
        m.Emit(Op::OpBranch, join);
        m.Emit(Op::OpLabel, join);
        if (!reduction) old = m.Expr(m.U32, Op::OpPhi, Read(ins.D()).id, active, old, block_tail);
        guard = m.True;
    }
    if (!reduction) Dest(old);
}


} // namespace mariachii::shader::native::maxwell_detail
