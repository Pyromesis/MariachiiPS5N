// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "shader/native/translate.h"

#include <algorithm>
#include <cstring>

namespace mariachii::shader::native {
namespace {

using Dim = spv::Dim;
using ImageOp = spv::ImageOperandsMask;

uint8_t ResourceType(Dim dim, bool array) {
    switch (dim) {
    case Dim::Dim1D: return array ? 1 : 0;
    case Dim::Dim2D: return array ? 3 : 2;
    case Dim::Dim3D: return 4;
    case Dim::Cube: return array ? 6 : 5;
    default: return 0;
    }
}

} // namespace

bool GuardContradicts(const Module& m, Id guard, Id test, bool test_neg) {
    struct Lit {
        Id id;
        bool neg;
    };
    Lit lits[64]{};
    unsigned count = 0;
    auto ballot_pred = [&](Id x) -> Id {
        if (!x) return 0;
        const Op op = m.Operation(x);
        const auto in = m.Inputs(x);
        Id cand = 0;
        if (op == Op::OpSelect && in.size() == 3) {
            auto ext_ballot = [&](Id e) -> Id {
                if (m.Operation(e) != Op::OpCompositeExtract) return 0;
                const auto ein = m.Inputs(e);
                if (ein.empty() || m.Operation(ein[0]) != Op::OpGroupNonUniformBallot) return 0;
                const auto bin = m.Inputs(ein[0]);
                return bin.size() >= 2 ? bin[1] : 0;
            };
            const Id p1 = ext_ballot(in[1]);
            const Id p2 = ext_ballot(in[2]);
            if (p1 && p1 == p2) cand = p1;
        } else if (op == Op::OpCompositeExtract && !in.empty() &&
                   m.Operation(in[0]) == Op::OpGroupNonUniformBallot) {
            const auto bin = m.Inputs(in[0]);
            if (bin.size() >= 2) cand = bin[1];
        } else if (op == Op::OpGroupNonUniformAny && in.size() >= 2) {
            cand = in[1];
        }
        return cand;
    };
    auto push = [&](auto& self, Id id, bool neg, int depth) -> bool {
        if (!id || depth > 16) return true;
        while (m.Operation(id) == Op::OpLogicalNot) {
            const auto in = m.Inputs(id);
            if (in.empty()) break;
            neg = !neg;
            id = in[0];
        }
        if (id == m.True) return !neg;
        if (id == m.False) return neg;
        const Op op = m.Operation(id);
        const auto in = m.Inputs(id);
        if (!neg && op == Op::OpLogicalAnd && in.size() == 2)
            return self(self, in[0], false, depth + 1) && self(self, in[1], false, depth + 1);
        if (neg && op == Op::OpLogicalOr && in.size() == 2)
            return self(self, in[0], true, depth + 1) && self(self, in[1], true, depth + 1);
        if (op == Op::OpSelect && in.size() == 3) {
            if (!neg && in[2] == m.False)
                return self(self, in[0], false, depth + 1) && self(self, in[1], false, depth + 1);
            if (!neg && in[1] == m.False)
                return self(self, in[0], true, depth + 1) && self(self, in[2], false, depth + 1);
            if (neg && in[1] == m.True)
                return self(self, in[0], true, depth + 1) && self(self, in[2], true, depth + 1);
            if (neg && in[2] == m.True)
                return self(self, in[0], false, depth + 1) && self(self, in[1], true, depth + 1);
        }
        // VOTEU.ANY(p) == false (ballot(p) == 0) implies !p for every active lane.
        if (in.size() == 2 && ((neg && op == Op::OpINotEqual) || (!neg && op == Op::OpIEqual))) {
            Id mask = 0;
            if (m.Known(in[1]) && m.Bits(in[1]) == 0u) mask = in[0];
            else if (m.Known(in[0]) && m.Bits(in[0]) == 0u) mask = in[1];
            if (const Id bp = ballot_pred(mask)) {
                if (!self(self, bp, true, depth + 1)) return false;
            }
        } else if (neg && op == Op::OpGroupNonUniformAny && in.size() >= 2) {
            if (!self(self, in[1], true, depth + 1)) return false;
        }
        for (unsigned i = 0; i < count; ++i) {
            if (lits[i].id == id) return lits[i].neg == neg;
        }
        if (count < 64) lits[count++] = {id, neg};
        return true;
    };
    return !push(push, guard, false, 0) || !push(push, test, test_neg, 0);
}

Id Translation::VectorOf(Id type, const Id* v, unsigned n) {
    switch (n) {
    case 1: return v[0];
    case 2: return m.Expr(m.Vector(type,2),Op::OpCompositeConstruct,v[0],v[1]);
    case 3: return m.Expr(m.Vector(type,3),Op::OpCompositeConstruct,v[0],v[1],v[2]);
    case 4: return m.Expr(m.Vector(type,4),Op::OpCompositeConstruct,v[0],v[1],v[2],v[3]);
    default: Reject("vector length"); return zero;
    }
}

// The pipeline reserves five typed sampled-image arrays (bindings 0..3, 5)
// and a sampler array (binding 4) in set two. Keep the two indices separate
// all the way to the load.
Id Translation::HeapLookup(Id handle, Dim dim, bool array, bool ms, bool depth) {
    if (dim == Dim::Dim1D || dim == Dim::Buffer || (array && dim != Dim::Dim2D && dim != Dim::Cube)) {
        Reject("heap texture dimension"); return zero;
    }
    if (dim == Dim::Cube && array) m.Require(Capability::SampledCubeArray);
    const unsigned slot = dim == Dim::Cube ? (array ? 5u : 2u) : dim == Dim::Dim3D ? 3u : array ? 1u : 0u;
    m.Require(Capability::ShaderNonUniform);
    m.Require(Capability::SampledImageArrayNonUniformIndexing);
    out.uses_bindless_tic_heap = true;
    auto load = [&](unsigned binding, Id type, Id index) {
        // Sampled depth and color views can share a descriptor set slot.
        // The SPIR-V variables still need distinct image types.
        const unsigned img_idx = (binding == 5u) ? 4u : binding;
        const auto view = binding == 4u ? 20u : img_idx + 5u * unsigned(ms) + 10u * unsigned(depth);
        auto& entry = heap[view];
        if (!entry.var) {
            entry.type = type;
            const auto count = binding == 4 ? input_.abi.tsc_slots : input_.abi.tic_slots;
            entry.var = m.Variable(Storage::UniformConstant,m.Array(type,count));
            m.Binding(entry.var,input_.abi.heap_set,binding);
        } else if (entry.type != type) {
            Reject("mixed views on one descriptor array"); return zero;
        }
        const Id ptr = m.Access(Storage::UniformConstant,type,entry.var,index);
        const Id v = m.Expr(type,Op::OpLoad,ptr);
        m.Decorate(ptr,Decoration::NonUniform);
        m.Decorate(v,Decoration::NonUniform);
        return v;
    };
    const auto type = m.Image(dim,array,ms,false,depth);
    // Truncating the TIC to the heap width can alias a live texture.
    // The full twenty-bit ID must be in range before accessing the array.
    const Id tic=And(handle,K(0xfffffu));
    const Id valid=m.Compare(Op::OpULessThan,tic,K(input_.abi.tic_slots));
    const Id image = load(slot,type,m.Select(valid,tic,zero));
    const Id sampler_type = heap[20].type ? heap[20].type : m.Declare(Op::OpTypeSampler);
    const Id sampler = load(4,sampler_type,Shr(handle,K(20)));
    const Id combined = m.Expr(m.CombinedSampler(type),Op::OpSampledImage,image,sampler);
    m.Decorate(combined,Decoration::NonUniform);
    return combined;
}

// The same scalar TLD encoding addresses normalized, floating and
// integer views. Narrow integer texels need a typed fetch for sign/zero
// extension. Reinterpreting a floating result loses this information.
bool Translation::ReadTic(Value key, uint32_t* out0, uint32_t* out4,
                          uint32_t* out2, uint32_t* out5, uint32_t* out7) const {
    const auto* env = input_.env;
    if (!key.Tagged() || !env) return false;
    unsigned bank = key.Bank(), offset = key.Offset();
    ResolveBank(bank, offset);
    const unsigned stage = Stage() == ProgramStage::Fragment ? 1u :
                           Stage() == ProgramStage::Geometry ||
                           (Stage() == ProgramStage::Mesh && io.link.mesh && io.link.mesh->has_task) ? 2u :
                           Stage() == ProgramStage::TessControl ? 3u :
                           Stage() == ProgramStage::TessEvaluation ? 4u : 0u;
    if (bank >= 18 || !env->cbuf_ptrs[stage][bank] ||
        offset + 4 > env->cbuf_sizes[stage][bank]) return false;
    uint32_t handle = 0;
    std::memcpy(&handle, env->cbuf_ptrs[stage][bank] + offset, 4);
    const uint32_t tic_idx = handle & 0xfffffu;
    if (tic_idx == 0u) return false;
    const uint8_t* entry = nullptr;
    if (env->tic_pool_gpu_va && env->translate_va && env->fastmem_base) {
        const uint64_t gpu = env->tic_pool_gpu_va + uint64_t(tic_idx) * 32u;
        if (gpu >= env->tic_pool_gpu_va) {
            const auto addr = env->translate_va(gpu, env->translate_user);
            if (addr >= 0x100000ull && addr <= 0x4000000000ull - 32u)
                entry = env->fastmem_base + addr;
        }
    }
    if (!entry && env->tic_pool_ptr && tic_idx < 65536u)
        entry = env->tic_pool_ptr + size_t(tic_idx) * 32u;
    if (!entry) return false;
    if (out0) std::memcpy(out0, entry, 4);
    if (out2) std::memcpy(out2, entry + 8u, 4);
    if (out4) std::memcpy(out4, entry + 16u, 4);
    if (out5) std::memcpy(out5, entry + 20u, 4);
    if (out7) std::memcpy(out7, entry + 28u, 4);
    return true;
}

Id Translation::BufferScalar(Value key) {
    uint32_t format = 0;
    if (!ReadTic(key, &format, nullptr)) return m.F32;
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

void Translation::UnwrapGuardedHandle(Value& descriptor) const {
    auto normalize = [](uint32_t& key) {
        if (key == Value::None) return;
        unsigned bank = key >> 16, offset = key & 65535;
        ResolveBank(bank, offset);
        key = bank * 65536 + offset;
    };
    if (!descriptor.id || (descriptor.Tagged() && descriptor.Bank() < uniforms.size()) || guard == m.True) {
        return;
    }
    Id cur = descriptor.id;
    for (int step = 0; step < 16; ++step) {
        const Op op = m.Operation(cur);
        if (op == Op::OpSelect) {
            const auto in = m.Inputs(cur);
            if (in.size() != 3) break;
            if (GuardContradicts(m, guard, in[0], true)) cur = in[1];
            else if (GuardContradicts(m, guard, in[0], false)) cur = in[2];
            else break;
        } else if (op == Op::OpGroupNonUniformBroadcastFirst || op == Op::OpGroupNonUniformShuffle) {
            const auto in = m.Inputs(cur);
            if (in.size() < 2) break;
            cur = in[1];
        } else if (op == Op::OpPhi) {
            Id next = 0;
            for (auto it = select_phis_.rbegin(); it != select_phis_.rend(); ++it) {
                if (it->phi != cur) continue;
                const auto pairs = m.Inputs(cur);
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
                        if (GuardContradicts(m, guard, it->cond, true)) next = v_true;
                        else if (GuardContradicts(m, guard, it->cond, false)) next = v_false;
                    }
                }
                break;
            }
            if (!next) break;
            cur = next;
        } else {
            break;
        }
    }
    if (cur != descriptor.id) {
        descriptor.id = cur;
        auto find_const_key = [&](Id id) -> uint32_t {
            for (auto it = constant_ranges.rbegin(); it != constant_ranges.rend(); ++it) {
                if (it->load == id && it->key != Value::None) return it->key;
            }
            return Value::None;
        };
        const uint32_t direct = find_const_key(cur);
        if (direct != Value::None) {
            descriptor.source = direct;
            normalize(descriptor.source);
        } else if (m.Operation(cur) == Op::OpBitwiseOr) {
            const auto in = m.Inputs(cur);
            if (in.size() == 2) {
                const uint32_t k0 = find_const_key(in[0]);
                const uint32_t k1 = find_const_key(in[1]);
                if (k0 != Value::None && k1 != Value::None) {
                    descriptor.source = k0;
                    descriptor.secondary = k1;
                    normalize(descriptor.source);
                    normalize(descriptor.secondary);
                }
            }
        }
    }
}

Id Translation::ImageHandle(Value descriptor, Dim dim, bool array, bool ms, bool storage,
                            bool write, bool depth, bool atomic, Id sampled_type, bool raw) {
    auto normalize=[](uint32_t& key) {
        if (key==Value::None) return;
        unsigned bank=key>>16, offset=key&65535;
        ResolveBank(bank,offset);
        key=bank*65536+offset;
    };
    normalize(descriptor.source);
    normalize(descriptor.secondary);
    UnwrapGuardedHandle(descriptor);
    if (!storage && !enclosing.leave && descriptor.id && descriptor.Tagged() &&
        descriptor.Bank() < uniforms.size() && descriptor.secondary == Value::None) {
        const Op dop = m.Operation(descriptor.id);
        if (dop == Op::OpIAdd || dop == Op::OpISub || dop == Op::OpIMul) {
            const size_t saved_plans = out.handle_programs.size();
            uint32_t anchor = Value::None;
            if (HandleProgram(descriptor.id, anchor) != UINT32_MAX) {
                if (out.handle_programs.size() > saved_plans) out.handle_programs.pop_back();
                descriptor.source = Value::None;
            }
        }
    }
    uint32_t program = UINT32_MAX;
    if (descriptor.id && (!descriptor.Tagged() || descriptor.Bank() >= uniforms.size())) {
        if (!storage && dim != Dim::Dim1D && dim != Dim::Buffer) {
            const size_t saved_plans = out.handle_programs.size();
            uint32_t anchor = Value::None;
            if (HandleProgram(descriptor.id,anchor) != UINT32_MAX) {
                if (out.handle_programs.size() > saved_plans) out.handle_programs.pop_back();
            } else {
                return HeapLookup(descriptor.id,dim,array,ms,depth);
            }
        }
        // Loop-carried values are only complete after closing every latch.
        program = descriptor.id;
        descriptor.source = 0;
    }
    if (!descriptor.Tagged() || descriptor.Bank() >= uniforms.size() || descriptor.Offset() > 65532) {
        Reject("dynamic image descriptor"); return zero;
    }
    const Value secondary{0,descriptor.secondary};
    if (secondary.Tagged() && secondary.Bank() >= uniforms.size()) {
        Reject("indirect sampler"); return zero;
    }
    const bool buffer = dim == Dim::Buffer;
    if (buffer) m.Require(storage ? Capability::ImageBuffer : Capability::SampledBuffer);
    if (dim == Dim::Dim1D) m.Require(storage ? Capability::Image1D : Capability::Sampled1D);
    if (dim == Dim::Cube && array) m.Require(Capability::SampledCubeArray);
    if (storage && !(atomic || raw))
        m.Require(write ? Capability::StorageImageWriteWithoutFormat : Capability::StorageImageReadWithoutFormat);
    const auto image = m.Image(dim,array,ms,storage,depth,atomic || raw,sampled_type);
    const auto type = storage || buffer ? image : m.CombinedSampler(image);
    const auto kind = (buffer ? 4u : 2u) + unsigned(storage);
    auto found = std::find_if(bindings.begin(),bindings.end(),[&](const Resource& e) {
        return e.spec.type == kind && e.spec.handle_program == program &&
               e.spec.cbuf_index == descriptor.Bank() &&
               e.spec.cbuf_offset == descriptor.Offset() && e.type == type &&
               e.spec.has_secondary == secondary.Tagged() && (!secondary.Tagged() ||
               (e.spec.sec_cbuf_index == secondary.Bank() && e.spec.sec_cbuf_offset == secondary.Offset()));
    });
    if (found == bindings.end()) {
        auto& r = bindings.emplace_back();
        r.var = m.Variable(Storage::UniformConstant,type);
        r.type = type;
        auto& b = r.spec;
        b.type = kind;
        b.handle_program = program;
        b.cbuf_index = descriptor.Bank();
        b.cbuf_offset = descriptor.Offset();
        b.size_shift = buffer ? 0 : 3;
        if (secondary.Tagged()) {
            b.has_secondary = true;
            b.sec_cbuf_index = secondary.Bank();
            b.sec_cbuf_offset = secondary.Offset();
        }
        if (atomic) b.img_format = (sampled_type != 0 && sampled_type == m.U64()) ? 8 : 5; // R64_UINT / R32_UINT
        else if (raw) b.img_format = 5; // R32_UINT
        if (!storage) b.tex_type = buffer ? unsigned(sampled_type && sampled_type!=m.F32) : ResourceType(dim,array);
        found = bindings.end()-1;
    }
    found->is_atomic |= atomic;
    found->spec.is_written |= storage && (write || buffer);
    found->spec.is_read |= storage && (!write || atomic) && !buffer;
    if (atomic || raw) return found->var;
    return m.Expr(type,Op::OpLoad,found->var);
}

void Translation::Surface() {
    const bool reduce = ins.Opcode() == 0x59f || ins.Opcode() == 0x3a0;
    const bool atomic = reduce || ins.Opcode() == 0x593 || ins.Opcode() == 0x394;
    const bool raw = ins.Opcode() == 0xb9d || ins.Opcode() == 0x99e ||
                     ins.Opcode() == 0x99a || ins.Opcode() == 0xb99 ||
                     ins.Opcode() == 0xf9d || ins.Opcode() == 0xf99;
    if (raw && ins.U<73,3>() != 4) { Reject("untyped surface width"); return; }
    const bool write = atomic || ins.Opcode() == 0xb9d || ins.Opcode() == 0x99e ||
                       ins.Opcode() == 0xb9b || ins.Opcode() == 0x99c ||
                       ins.Opcode() == 0xf9d || ins.Opcode() == 0xf9b;
    const auto dim = ins.U<61,3>();
    if (dim > 5) { Reject("surface dimension"); return; }
    constexpr Dim dimensions[]{Dim::Dim1D,Dim::Buffer,Dim::Dim1D,Dim::Dim2D,Dim::Dim2D,Dim::Dim3D};
    constexpr unsigned lengths[]{1,1,2,2,3,3};
    const auto key = (ins.Form() == 5 || (atomic && ins.Form() == 2))
                         ? Value{0,(ins.Bank()<<16) | (ins.U<40,14>()<<2)}
                         : (ins.Form() == 7 ? Read(ins.U<40,6>(),true) : Read(ins.C()));
    uint32_t raw_tic0 = 0;
    unsigned raw_fmt = 0, raw_ct = 0;
    bool raw_view = raw;
    Id raw_sampled = 0;
    if (raw && dimensions[dim] != Dim::Buffer && ReadTic(key, &raw_tic0, nullptr)) {
        raw_fmt = raw_tic0 & 0x7fu;
        raw_ct = (raw_tic0 >> 7) & 7u;
        const bool is_float_norm = raw_ct == 1u || raw_ct == 2u || raw_ct == 7u;
        const bool is_int = raw_ct == 3u || raw_ct == 4u;
        const bool known_typed =
            (raw_fmt == 0x1Bu && (is_float_norm || is_int)) ||
            (raw_fmt == 0x1Du && (is_float_norm || is_int)) ||
            (raw_fmt == 0x18u && (raw_ct == 1u || raw_ct == 2u)) ||
            (raw_fmt == 0x0Cu && (raw_ct == 1u || raw_ct == 2u || raw_ct == 7u)) ||
            (raw_fmt == 0x08u && (raw_ct == 1u || raw_ct == 2u)) ||
            (raw_fmt == 0x0Fu && (raw_ct == 3u || raw_ct == 7u));
        if (known_typed) {
            raw_view = false;
            raw_sampled = raw_ct == 3u ? m.S32 : raw_ct == 4u ? m.U32 : m.F32;
        }
    }
    const auto mask = ins.U<72,4>();
    const unsigned akind = ins.U<73,3>();
    const bool a_sign = atomic && (akind == 1u || akind == 5u);
    const bool a_wide = atomic && (akind == 2u || akind == 5u);
    if (atomic && (ins.Bit<72>() || (akind != 0u && akind != 1u && akind != 2u && akind != 5u))) {
        Reject("surface atomic data type");
        return;
    }
    if (!atomic && !raw && mask != 1 && mask != 3 && mask != 15) { Reject("surface channels"); return; }
    const Id fmt_sampled = (!atomic && !raw) ? BufferScalar(key) : 0u;
    const Id img_sampled = a_wide ? m.U64() : (raw ? raw_sampled : fmt_sampled);
    const auto image = ImageHandle(key,dimensions[dim],dim == 2 || dim == 4,false,true,write,false,atomic,img_sampled,raw_view);
    if (Failed()) return;
    Id v[4]{};
    for (unsigned i = 0; i < lengths[dim]; ++i) v[i] = Read(ins.A()+i).id;
    // Binary surface ops encode X in bytes when bit 72 (.BA) is set, and in
    // texel elements when bit 72 is clear (.EA).
    const unsigned raw_shift_x =
        raw_view ? 2u :
        raw_fmt == 0x1Du ? 0u :
        (raw_fmt == 0x1Bu || raw_fmt == 0x18u) ? 1u : 2u;
    if (raw && ins.Bit<72>()) v[0] = Shr(v[0],K(raw_shift_x));
    const auto coord = VectorOf(m.U32,v,lengths[dim]);
    const auto active = m.current;
    Id block = 0, join = 0;
    const size_t dom_mark = m.DomMark();
    if (guard != m.True) {
        block = m.Fresh(); join = m.Fresh();
        m.Emit(Op::OpSelectionMerge,join,spv::SelectionControlMask::MaskNone);
        m.Emit(Op::OpBranchConditional,guard,block,join);
        m.Emit(Op::OpLabel,block);
        m.DomPush(block);
    }
    if (atomic) {
        const Op ops[]{Op::OpAtomicIAdd,
                       a_sign ? Op::OpAtomicSMin : Op::OpAtomicUMin,
                       a_sign ? Op::OpAtomicSMax : Op::OpAtomicUMax,
                       Op::OpNop, Op::OpNop,
                       Op::OpAtomicAnd, Op::OpAtomicOr, Op::OpAtomicXor, Op::OpAtomicExchange};
        const unsigned fn = ins.U<87,4>();
        if (fn >= 9 || ops[fn] == Op::OpNop) { Reject("surface atomic operation"); return; }
        if (a_wide) {
            const Id u64_ty = m.U64();
            const Id arg_lo = m.Expr(u64_ty, Op::OpUConvert, ToU(Read(ins.B()).id));
            const Id arg_hi = m.Expr(u64_ty, Op::OpUConvert, ToU(Read(ins.B() + 1u).id));
            const Id arg64 = m.Expr(u64_ty, Op::OpBitwiseOr, arg_lo,
                                    m.Expr(u64_ty, Op::OpShiftLeftLogical, arg_hi, m.Bits64Const(32ull)));
            const Id ptr = m.Expr(m.Pointer(Storage::Image, u64_ty), Op::OpImageTexelPointer, image, coord, zero);
            const Id old64 = m.Effect(u64_ty, ops[fn], ptr, one, K(0x808), arg64);
            Id lo = m.Expr(m.U32, Op::OpUConvert, old64);
            Id hi = m.Expr(m.U32, Op::OpUConvert,
                           m.Expr(u64_ty, Op::OpShiftRightLogical, old64, m.Bits64Const(32ull)));
            if (join) {
                m.DomPop(dom_mark);
                m.Emit(Op::OpBranch, join);
                m.Emit(Op::OpLabel, join);
                if (!reduce) {
                    lo = m.Expr(m.U32, Op::OpPhi, Read(ins.D()).id, active, lo, block);
                    hi = m.Expr(m.U32, Op::OpPhi, Read(ins.D() + 1u).id, active, hi, block);
                }
                guard = m.True;
            }
            if (!reduce) {
                Write(ins.D(), {lo});
                Write(ins.D() + 1u, {hi});
            }
            return;
        }
        const Id ptr = m.Expr(m.Pointer(Storage::Image,m.U32),Op::OpImageTexelPointer,image,coord,zero);
        Id old = m.Effect(m.U32,ops[fn],ptr,one,K(0x808),Read(ins.B()).id);
        if (join) {
            m.DomPop(dom_mark);
            m.Emit(Op::OpBranch,join);
            m.Emit(Op::OpLabel,join);
            if (!reduce) old = m.Expr(m.U32,Op::OpPhi,Read(ins.D()).id,active,old,block);
            guard = m.True;
        }
        if (!reduce) Dest(old);
        return;
    }
    // SM86 SUST/SULD order field (bits 77..80): 5=.STRONG.CTA (Workgroup scope),
    // 7=.STRONG.GPU and 10=.STRONG.SYS (Device scope). Only GPU/SYS scopes require
    // Device barriers and cross-workgroup Coherent SSBO decoration.
    const unsigned order = ins.U<77,4>();
    const bool dev_strong = (order == 7u || order == 10u);
    const bool strong = (order == 5u) || dev_strong;
    const bool wg_scope_ok = (Stage() == ProgramStage::Compute || Stage() == ProgramStage::Task ||
                              Stage() == ProgramStage::Mesh || Stage() == ProgramStage::TessControl);
    const Id bar_scope = (dev_strong || !wg_scope_ok) ? one : K(2);
    const Id bar_sem = K(wg_scope_ok ? 0x948u : 0x848u);
    if (strong) {
        const bool pure_cta_store = write && !dev_strong && wg_scope_ok && guard == m.True;
        if (pure_cta_store) {
            if (sust_cta_clean_block_ != m.current) {
                m.Emit(Op::OpMemoryBarrier,bar_scope,bar_sem);
                sust_cta_clean_block_ = m.current;
            }
        } else {
            sust_cta_clean_block_ = 0;
            if (dev_strong || !wg_scope_ok) has_device_barrier = true;
            m.Emit(Op::OpMemoryBarrier,bar_scope,bar_sem);
        }
    } else if (!write) {
        sust_cta_clean_block_ = 0;
    }
    const unsigned eff_mask = raw ? 1u : mask;
    if (raw_view && write) {
        const auto type = m.Image(dimensions[dim],dim == 2 || dim == 4,false,true,false,true);
        const auto raw_image = m.Expr(type,Op::OpLoad,image);
        const Id channels[]{Read(ins.B()).id,zero,zero,zero};
        m.Emit(Op::OpImageWrite,raw_image,coord,VectorOf(m.U32,channels,4));
    } else if (raw_view && !write) {
        if (ins.U<81,3>() != 7) { Reject("sparse surface load"); return; }
        const auto type = m.Image(dimensions[dim],dim == 2 || dim == 4,false,true,false,true);
        const auto raw_image = m.Expr(type,Op::OpLoad,image);
        const Id value = m.Expr(m.Vector(m.U32,4),Op::OpImageRead,raw_image,coord);
        v[0] = m.Extract(m.U32,value,0);
    } else if (raw && !write) {
        if (ins.U<81,3>() != 7) { Reject("sparse surface load"); return; }
        auto read_at = [&](unsigned dx) {
            Id c = coord;
            if (dx != 0) {
                Id cv[4]{Plus(v[0],K(dx)),v[1],v[2],v[3]};
                c = VectorOf(m.U32,cv,lengths[dim]);
            }
            return m.Expr(m.Vector(raw_sampled,4),Op::OpImageRead,image,c);
        };
        if (raw_fmt == 0x1Bu) { // R16: 2 texels per 32-bit word
            const Id t0 = read_at(0), t1 = read_at(1);
            if (raw_ct == 3u || raw_ct == 4u) {
                const Id lo = And(ToU(m.Extract(raw_sampled,t0,0)),K(0xffffu));
                const Id hi = Shl(And(ToU(m.Extract(raw_sampled,t1,0)),K(0xffffu)),K(16u));
                v[0] = Or(lo,hi);
            } else {
                const GLSLstd450 pack_op = raw_ct == 2u ? GLSLstd450PackUnorm2x16 :
                                           raw_ct == 1u ? GLSLstd450PackSnorm2x16 : GLSLstd450PackHalf2x16;
                const Id p[2]{m.Extract(m.F32,t0,0),m.Extract(m.F32,t1,0)};
                v[0] = m.Ext(m.U32,pack_op,VectorOf(m.F32,p,2));
            }
        } else if (raw_fmt == 0x1Du) { // R8: 4 texels per 32-bit word
            Id t[4];
            for (unsigned k = 0; k < 4; ++k) t[k] = read_at(k);
            if (raw_ct == 3u || raw_ct == 4u) {
                Id acc = zero;
                for (unsigned k = 0; k < 4; ++k) {
                    const Id b = And(ToU(m.Extract(raw_sampled,t[k],0)),K(0xffu));
                    acc = Or(acc,k ? Shl(b,K(k*8u)) : b);
                }
                v[0] = acc;
            } else {
                const GLSLstd450 pack_op = raw_ct == 2u ? GLSLstd450PackUnorm4x8 : GLSLstd450PackSnorm4x8;
                const Id q[4]{m.Extract(m.F32,t[0],0),m.Extract(m.F32,t[1],0),
                              m.Extract(m.F32,t[2],0),m.Extract(m.F32,t[3],0)};
                v[0] = m.Ext(m.U32,pack_op,VectorOf(m.F32,q,4));
            }
        } else if (raw_fmt == 0x18u) { // R8G8: 2 texels per 32-bit word
            const Id t0 = read_at(0), t1 = read_at(1);
            const GLSLstd450 pack_op = raw_ct == 2u ? GLSLstd450PackUnorm4x8 : GLSLstd450PackSnorm4x8;
            const Id q[4]{m.Extract(m.F32,t0,0),m.Extract(m.F32,t0,1),
                          m.Extract(m.F32,t1,0),m.Extract(m.F32,t1,1)};
            v[0] = m.Ext(m.U32,pack_op,VectorOf(m.F32,q,4));
        } else if (raw_fmt == 0x0Cu) { // R16G16: 1 texel
            const Id t0 = read_at(0);
            const GLSLstd450 pack_op = raw_ct == 2u ? GLSLstd450PackUnorm2x16 :
                                       raw_ct == 1u ? GLSLstd450PackSnorm2x16 : GLSLstd450PackHalf2x16;
            const Id p[2]{m.Extract(m.F32,t0,0),m.Extract(m.F32,t0,1)};
            v[0] = m.Ext(m.U32,pack_op,VectorOf(m.F32,p,2));
        } else if (raw_fmt == 0x08u) { // R8G8B8A8: 1 texel
            const Id t0 = read_at(0);
            const GLSLstd450 pack_op = raw_ct == 2u ? GLSLstd450PackUnorm4x8 : GLSLstd450PackSnorm4x8;
            v[0] = m.Ext(m.U32,pack_op,t0);
        } else { // R32_SFLOAT / R32_SINT: 1 texel
            const Id t0 = read_at(0);
            v[0] = ToU(m.Extract(raw_sampled,t0,0));
        }
    } else if (raw) {
        const Id bits = Read(ins.B()).id;
        auto emit_at = [&](unsigned dx, const Id* ch) {
            Id c = coord;
            if (dx != 0) {
                Id cv[4]{Plus(v[0],K(dx)),v[1],v[2],v[3]};
                c = VectorOf(m.U32,cv,lengths[dim]);
            }
            m.Emit(Op::OpImageWrite,image,c,VectorOf(raw_sampled,ch,4));
        };
        const Id fzero = m.Real(0.0f), fone = m.Real(1.0f);
        const Id izero = raw_ct == 3u ? m.Literal(m.S32,0u) : zero;
        if (raw_fmt == 0x1Bu) { // R16: 2 texels per 32-bit store
            if (raw_ct == 3u || raw_ct == 4u) {
                const Op ext = raw_ct == 3u ? Op::OpBitFieldSExtract : Op::OpBitFieldUExtract;
                for (unsigned k = 0; k < 2; ++k) {
                    const Id s = m.Expr(raw_sampled,ext,bits,K(k*16u),K(16u));
                    const Id ch[]{s,izero,izero,izero};
                    emit_at(k,ch);
                }
            } else {
                const GLSLstd450 unpack_op = raw_ct == 2u ? GLSLstd450UnpackUnorm2x16 :
                                             raw_ct == 1u ? GLSLstd450UnpackSnorm2x16 : GLSLstd450UnpackHalf2x16;
                const Id pair = m.Ext(m.Vector(m.F32,2),unpack_op,bits);
                for (unsigned k = 0; k < 2; ++k) {
                    const Id ch[]{m.Extract(m.F32,pair,k),fzero,fzero,fzero};
                    emit_at(k,ch);
                }
            }
        } else if (raw_fmt == 0x1Du) { // R8: 4 texels per 32-bit store
            if (raw_ct == 3u || raw_ct == 4u) {
                const Op ext = raw_ct == 3u ? Op::OpBitFieldSExtract : Op::OpBitFieldUExtract;
                for (unsigned k = 0; k < 4; ++k) {
                    const Id s = m.Expr(raw_sampled,ext,bits,K(k*8u),K(8u));
                    const Id ch[]{s,izero,izero,izero};
                    emit_at(k,ch);
                }
            } else {
                const GLSLstd450 unpack_op = raw_ct == 2u ? GLSLstd450UnpackUnorm4x8 : GLSLstd450UnpackSnorm4x8;
                const Id quad = m.Ext(m.Vector(m.F32,4),unpack_op,bits);
                for (unsigned k = 0; k < 4; ++k) {
                    const Id ch[]{m.Extract(m.F32,quad,k),fzero,fzero,fzero};
                    emit_at(k,ch);
                }
            }
        } else if (raw_fmt == 0x18u) { // R8G8: 2 texels per 32-bit store
            const GLSLstd450 unpack_op = raw_ct == 2u ? GLSLstd450UnpackUnorm4x8 : GLSLstd450UnpackSnorm4x8;
            const Id quad = m.Ext(m.Vector(m.F32,4),unpack_op,bits);
            for (unsigned k = 0; k < 2; ++k) {
                const Id ch[]{m.Extract(m.F32,quad,k*2u),m.Extract(m.F32,quad,k*2u+1u),fzero,fone};
                emit_at(k,ch);
            }
        } else if (raw_fmt == 0x0Cu) { // R16G16: 1 texel
            const GLSLstd450 unpack_op = raw_ct == 2u ? GLSLstd450UnpackUnorm2x16 :
                                         raw_ct == 1u ? GLSLstd450UnpackSnorm2x16 : GLSLstd450UnpackHalf2x16;
            const Id pair = m.Ext(m.Vector(m.F32,2),unpack_op,bits);
            const Id ch[]{m.Extract(m.F32,pair,0),m.Extract(m.F32,pair,1),fzero,fone};
            emit_at(0,ch);
        } else if (raw_fmt == 0x08u) { // R8G8B8A8: 1 texel
            const GLSLstd450 unpack_op = raw_ct == 2u ? GLSLstd450UnpackUnorm4x8 : GLSLstd450UnpackSnorm4x8;
            const Id quad = m.Ext(m.Vector(m.F32,4),unpack_op,bits);
            m.Emit(Op::OpImageWrite,image,coord,quad);
        } else { // R32_SFLOAT / R32_SINT: 1 texel
            const Id val = m.Cast(raw_sampled,bits);
            const Id ch[]{val,raw_ct == 3u ? izero : fzero,raw_ct == 3u ? izero : fzero,raw_ct == 3u ? izero : fzero};
            emit_at(0,ch);
        }
    } else if (write) {
        const Id s_ty = fmt_sampled ? fmt_sampled : m.F32;
        const Id z_val = (s_ty == m.U32) ? zero : (s_ty == m.S32 ? m.Literal(m.S32, 0u) : m.Real(0.0f));
        const Id one_val = (s_ty == m.U32) ? one : (s_ty == m.S32 ? m.Literal(m.S32, 1u) : m.Real(1.0f));
        for (unsigned i = 0; i < 4; ++i)
            v[i] = mask & (1u<<i) ? m.Cast(s_ty, Read(ins.B()+i).id) : (i == 3 ? one_val : z_val);
        m.Emit(Op::OpImageWrite,image,coord,VectorOf(s_ty,v,4));
    } else {
        if (ins.U<81,3>() != 7) { Reject("sparse surface load"); return; }
        const Id s_ty = fmt_sampled ? fmt_sampled : m.F32;
        const Id value = m.Expr(m.Vector(s_ty,4),Op::OpImageRead,image,coord);
        for (unsigned i = 0; i < 4; ++i) if (mask & (1u<<i))
            v[i] = ToU(m.Extract(s_ty,value,i));
    }
    if (strong) m.Emit(Op::OpMemoryBarrier,bar_scope,bar_sem);
    if (join) {
        m.DomPop(dom_mark);
        m.Emit(Op::OpBranch,join);
        m.Emit(Op::OpLabel,join);
        if (!write) for (unsigned i = 0; i < 4; ++i) if (eff_mask & (1u<<i))
            v[i] = m.Expr(m.U32,Op::OpPhi,Read(ins.D()+i).id,active,v[i],block);
        guard = m.True;
    }
    if (!write) for (unsigned i = 0; i < 4; ++i) if (eff_mask & (1u<<i)) Write(ins.D()+i,{v[i]});
}

void Translation::Texture() {
    const bool query = ins.Alu() == 0x16f || ins.Opcode() == 0x370;
    const bool tmml = ins.Alu() == 0x169 || ins.Opcode() == 0x36a;
    const bool grad = ins.Alu() == 0x16c || ins.Opcode() == 0x36d;
    const bool fetch = ins.Alu() == 0x166 || ins.Opcode() == 0x367;
    const bool gather = ins.Alu() == 0x163 || ins.Opcode() == 0x364;
    const unsigned shape = query ? 1 : ins.U<61,3>();
    bool array = !query && shape >= 4;
    bool multi = fetch && ins.Bit<78>();
    const bool depth = !fetch && !query && ins.Bit<78>();
    constexpr Dim dims[]{Dim::Dim1D,Dim::Dim2D,Dim::Dim3D,Dim::Cube};
    // Unnormalized, level-zero scalar fetches address a linear texel
    // buffer only when the TIC declares TextureType::Buffer (6); OneD (0)
    // must remain Dim::Dim1D.
    const bool linear_candidate=fetch && !shape && ins.U<87,3>()==1 && !ins.Bit<76>();
    if (!query && (shape == 6 || (multi && dims[shape&3] != Dim::Dim2D) || (fetch && dims[shape&3] == Dim::Cube))) {
        Reject("sample dimension"); return;
    }
    if (!query && !tmml && ins.U<81,3>() != 7) { Reject("sparse sampling"); return; }
    const auto count = (shape&3) == 0 ? 1u : (shape&3) == 1 ? 2u : 3u;
    const auto components = count+unsigned(array);
    // Scalar texture instructions balance at most four words between the
    // two register groups. An array coordinate can spill ahead of an offset.
    const auto lod = ins.U<87,3>();
    const bool per_pixel = gather && ins.Bit<77>();
    const unsigned tail = unsigned(ins.Form() == 1) + unsigned(multi) + unsigned(depth) +
                          (per_pixel ? 2u : unsigned(ins.Bit<76>())) +
                          unsigned(!gather && (lod == 3 || lod == 2));
    const auto split = ins.Bit<60>() ? std::min(components,(components+tail+1)/2) : components;
    unsigned first = ins.A();
    // With balanced source groups, trailing coordinates occupy the
    // beginning of the second group, ahead of the descriptor and LOD.
    unsigned other=ins.B()+components-split;
    Value handle;
    if (ins.Form() == 5) handle = {0,(ins.Bank()<<16) | (ins.U<40,14>()<<2)};
    else if (ins.Form() == 7) handle = Read(ins.U<40,6>(),true);
    else if (grad || query) handle = Read(first++);
    else handle = Read(other++);
    UnwrapGuardedHandle(handle);
    uint32_t tic2 = 0, tic4 = 0, tic5 = 0, tic7 = 0;
    const bool have_tic = ReadTic(handle, nullptr, &tic4, &tic2, &tic5, &tic7);
    const bool linear = linear_candidate && have_tic && (((tic4 >> 23) & 0xfu) == 6u);
    Dim dim = linear ? Dim::Buffer : dims[shape&3];
    if (query && have_tic) {
        switch ((tic4 >> 23) & 0xfu) {
        case 0: dim = Dim::Dim1D; array = false; break;
        case 1:
        case 7: dim = Dim::Dim2D; array = false; break;
        case 2: dim = Dim::Dim3D; array = false; break;
        case 3: dim = Dim::Cube; array = false; break;
        case 4: dim = Dim::Dim1D; array = true; break;
        case 5: dim = Dim::Dim2D; array = true; break;
        case 6: dim = Dim::Buffer; array = false; break;
        case 8: dim = Dim::Cube; array = true; break;
        default: break;
        }
        multi = (dim == Dim::Dim2D) && (((tic7 >> 8) & 0xfu) != 0u);
    }
    const uint32_t tic_type = (tic4 >> 23) & 0xfu;
    const bool is_2d = tic_type == 1u || tic_type == 7u;
    const bool unnormalized = !fetch && !query && is_2d && !array && !multi &&
                              have_tic && (((tic2 >> 21) & 7u) != 0u) && ((tic5 >> 31) == 0u);
    const Id scalar = (linear || fetch || (query && dim == Dim::Buffer)) ? BufferScalar(handle) : m.F32;
    const auto sampled = ImageHandle(handle,dim,array,multi,false,false,depth,false,scalar);
    if (Failed()) return;
    const auto image = (linear || (query && dim == Dim::Buffer)) ? sampled : fetch || query ?
                       m.Expr(m.Image(dim,array,multi,false,false,false,scalar),Op::OpImage,sampled) : 0;
    const auto mask = ins.U<72,4>();
    auto store = [&](const Id values[4]) {
        // A half-precision result packs enabled channels in pairs, with
        // one word at each destination. The registers need not be adjacent.
        if (!query && !tmml && ins.Bit<79>()) {
            Id packed[4]{zero,zero,zero,zero};
            unsigned used=0;
            for (unsigned i=0;i<4;++i) if (mask&(1u<<i)) packed[used++]=values[i];
            for (unsigned i=0;i<used;i+=2) {
                const Id pair=PackHalf(ToF(packed[i]),ToF(packed[i+1]),0);
                Write(i ? ins.C() : ins.D(),{pair});
            }
            return;
        }
        unsigned slot = 0;
        for (unsigned i = 0; i < 4; ++i) {
            if (!(mask & (1u<<i))) continue;
            const unsigned dst = slot < 2 ? ins.D()+slot : ins.C()+slot-2;
            Write(dst,{values[i]});
            ++slot;
        }
    };
    if (query) {
        if (ins.U<62,2>()) { Reject("texture query type"); return; }
        m.Require(Capability::ImageQuery);
        const bool is_buf = (dim == Dim::Buffer);
        const bool no_lod = is_buf || multi;
        const unsigned qlen = (dim == Dim::Dim3D || (array && (dim == Dim::Dim2D || dim == Dim::Cube))) ? 3u :
                              (dim == Dim::Dim1D && !array) || is_buf ? 1u : 2u;
        const Id qtype = qlen == 1u ? m.U32 : m.Vector(m.U32, qlen);
        const Id size = no_lod ? m.Expr(qtype, Op::OpImageQuerySize, image)
                               : m.Expr(qtype, Op::OpImageQuerySizeLod, image, Read(first).id);
        const Id levels = no_lod ? one : m.Expr(m.U32, Op::OpImageQueryLevels, image);
        const Id x = qlen == 1u ? size : m.Extract(m.U32, size, 0);
        const Id y = qlen >= 2u ? m.Extract(m.U32, size, 1) : zero;
        const Id z = qlen == 3u ? m.Extract(m.U32, size, 2) : zero;
        const Id values[4]{x, y, z, levels};
        store(values);
        return;
    }
    auto coord_reg = [&](unsigned i) {
        return Read(i < split ? first+i : ins.B()+i-split).id;
    };
    Id coords[4]{};
    for (unsigned j = 0; j < count; ++j) {
        const Id v = coord_reg(j+unsigned(array && !grad));
        coords[j] = fetch ? v : ToF(v);
    }
    Id norm_scale[3]{};
    if (unnormalized) {
        m.Require(Capability::ImageQuery);
        const Id tex_img = m.Expr(m.Image(dim, array, multi, false, depth), Op::OpImage, sampled);
        const unsigned qlen = count + unsigned(array);
        const Id qtype = qlen == 1u ? m.U32 : m.Vector(m.U32, qlen);
        const Id qsize = m.Expr(qtype, Op::OpImageQuerySizeLod, tex_img, zero);
        for (unsigned j = 0; j < count; ++j) {
            const Id dim_u = qlen == 1u ? qsize : m.Extract(m.U32, qsize, j);
            const Id dim_f = m.Expr(m.F32, Op::OpConvertUToF, dim_u);
            norm_scale[j] = m.Binary(Op::OpFDiv, m.Real(1.0f), dim_f);
            coords[j] = m.Binary(Op::OpFMul, coords[j], norm_scale[j]);
        }
    }
    if (array) {
        const Id layer = And(coord_reg(grad ? count : 0),K(65535));
        coords[count] = fetch ? layer : m.Expr(m.F32,Op::OpConvertUToF,layer);
    }
    auto coord = VectorOf(fetch ? m.U32 : m.F32,coords,components);
    const auto type = m.Vector(m.F32,4);
    if (tmml) {
        if (Stage()!=ProgramStage::Fragment) { Reject("lod query stage"); return; }
        m.Require(Capability::ImageQuery);
        const Id uv=VectorOf(m.F32,coords,count);
        const Id levels=m.Expr(m.Vector(m.F32,2),Op::OpImageQueryLod,sampled,uv);
        auto fixed=[&](unsigned i) {
            const Id scaled=m.Binary(Op::OpFMul,m.Extract(m.F32,levels,i),m.Real(256));
            return And(m.Expr(m.U32,Op::OpConvertFToS,m.Ext(m.F32,GLSLstd450RoundEven,scaled)),K(65535));
        };
        // TMML returns relative then clamped LOD in 8.8 fixed point.
        const Id values[]{fixed(1),fixed(0),zero,zero};
        store(values);
        return;
    }
    const bool bias = !gather && lod == 2;
    const Id level = !gather && (lod == 3 || bias) ? Read(other++).id : zero;
    if (!gather && (lod>3 || (bias && fetch))) { Reject("sample lod mode"); return; }
    Id offset = 0;
    bool dyn_gather_offset = false;
    Id dyn_aoffi = 0;
    if (per_pixel) {
        if (dim != Dim::Dim2D) { Reject("per-pixel gather shape"); return; }
        Id offsets[4]{};
        for (unsigned pair = 0; pair < 2; ++pair) {
            const Id packed = m.IfTrue(Read(other++).id,guard);
            if (!m.Known(packed)) { Reject("dynamic gather pattern"); return; }
            for (unsigned lane = 0; lane < 2; ++lane) {
                const auto word = m.Bits(packed) >> (16 * lane);
                Id xy[2]{};
                for (unsigned j = 0; j < 2; ++j)
                    xy[j] = m.Literal(m.S32,uint32_t(int32_t(int8_t(word >> (8*j)))));
                offsets[2*pair+lane] = m.SignedVector(xy,2);
            }
        }
        offset = m.GatherPattern(offsets);
    } else if (ins.Bit<76>()) {
        const Id packed = SingleLiteral(grad ? Shr(Read(first+count).id,K(16)) :
                                               m.IfTrue(Read(other++).id,guard));
        if (dim == Dim::Cube) { Reject("cube offset"); return; }
        if (fetch && !m.Known(packed)) {
            for (unsigned i = 0; i < count; ++i)
                coords[i] = Plus(coords[i],m.Expr(m.U32,Op::OpBitFieldSExtract,packed,K(4*i),K(4)));
            coord = VectorOf(m.U32,coords,components);
        } else if (m.Known(packed)) {
            const unsigned step = gather ? 8 : 4;
            const unsigned bits = gather ? 6 : 4;
            Id v[3]{};
            for (unsigned i = 0; i < count; ++i) {
                const auto shifted = (m.Bits(packed) >> (i*step)) << (32-bits);
                v[i] = m.Literal(m.S32,uint32_t(int32_t(shifted) >> (32-bits)));
            }
            offset = m.SignedVector(v,count);
        } else if (gather) {
            Id v[3]{};
            for (unsigned i = 0; i < count; ++i)
                v[i] = ToI(m.Expr(m.U32,Op::OpBitFieldSExtract,packed,K(8*i),K(6)));
            offset = VectorOf(m.S32,v,count);
            dyn_gather_offset = true;
        } else {
            dyn_aoffi = packed;
        }
    }
    const auto mask_op = Word(multi ? ImageOp::Sample : ImageOp::Lod);
    const auto extra = Word(per_pixel ? ImageOp::ConstOffsets
                                      : (dyn_gather_offset ? ImageOp::Offset : ImageOp::ConstOffset));
    const Id compare = depth ? ToF(Read(other++).id) : 0;
    if (dyn_aoffi) {
        // Vulkan SPIR-V forbids runtime ImageOp::Offset on OpImageSample*; shift normalized
        // spatial coordinates by signed 4-bit texel offset / mip level extent instead.
        m.Require(Capability::ImageQuery);
        const Id tex_img = m.Expr(m.Image(dim, array, false, false, depth), Op::OpImage, sampled);
        const bool implicit = !grad && Stage() == ProgramStage::Fragment && (lod == 0 || bias);
        Id lod_u = zero;
        if (!grad && !implicit && lod == 3) {
            const Id lvls = m.Expr(m.U32, Op::OpImageQueryLevels, tex_img);
            const Id max_lvl = Minus(m.Ext(m.U32, GLSLstd450UMax, lvls, one), one);
            const Id fl = m.Ext(m.F32, GLSLstd450FMax, m.Ext(m.F32, GLSLstd450Floor, ToF(level)), m.Real(0.0f));
            lod_u = m.Ext(m.U32, GLSLstd450UMin, m.Expr(m.U32, Op::OpConvertFToU, fl), max_lvl);
        } else if (implicit) {
            const Id qlod = m.Expr(m.Vector(m.F32, 2), Op::OpImageQueryLod, sampled, VectorOf(m.F32, coords, count));
            const Id mip_f = bias ? m.Binary(Op::OpFAdd, m.Extract(m.F32, qlod, 1), ToF(level))
                                  : m.Extract(m.F32, qlod, 0);
            const Id lvls = m.Expr(m.U32, Op::OpImageQueryLevels, tex_img);
            const Id max_lvl = Minus(m.Ext(m.U32, GLSLstd450UMax, lvls, one), one);
            const Id fl = m.Ext(m.F32, GLSLstd450FMax, m.Ext(m.F32, GLSLstd450Floor, mip_f), m.Real(0.0f));
            lod_u = m.Ext(m.U32, GLSLstd450UMin, m.Expr(m.U32, Op::OpConvertFToU, fl), max_lvl);
        }
        const unsigned qlen = count + unsigned(array);
        const Id qtype = qlen == 1u ? m.U32 : m.Vector(m.U32, qlen);
        const Id qsize = m.Expr(qtype, Op::OpImageQuerySizeLod, tex_img, lod_u);
        for (unsigned i = 0; i < count; ++i) {
            const Id soff = ToI(m.Expr(m.U32, Op::OpBitFieldSExtract, dyn_aoffi, K(4 * i), K(4)));
            const Id foff = m.Expr(m.F32, Op::OpConvertSToF, soff);
            const Id dim_u = qlen == 1u ? qsize : m.Extract(m.U32, qsize, i);
            const Id dim_f = m.Ext(m.F32, GLSLstd450FMax, m.Expr(m.F32, Op::OpConvertUToF, dim_u), m.Real(1.0f));
            coords[i] = m.Binary(Op::OpFAdd, coords[i], m.Binary(Op::OpFDiv, foff, dim_f));
        }
        coord = VectorOf(m.F32, coords, components);
    }
    Id result;
    const auto fetch_type = m.Vector(scalar,4);
    if (linear) {
        result=m.Expr(fetch_type,Op::OpImageFetch,image,coord);
    } else if (fetch) {
        const auto index = multi ? Read(other).id : level;
        result = offset ? m.ImageExpr(fetch_type,Op::OpImageFetch,2,image,coord,mask_op|extra,index,offset) :
                          m.ImageExpr(fetch_type,Op::OpImageFetch,2,image,coord,mask_op,index);
    } else if (gather) {
        if (dim != Dim::Dim2D && dim != Dim::Cube) { Reject("gather shape"); return; }
        if (dim == Dim::Dim2D) {
            // Nudge 2D gather coordinates by 1/512 texel so boundary rounding matches Maxwell.
            m.Require(Capability::ImageQuery);
            const unsigned dims_count = array ? 3u : 2u;
            const Id tex = m.Expr(m.Image(dim,array,false,false,depth),Op::OpImage,sampled);
            const Id size = m.Expr(m.Vector(m.U32,dims_count),Op::OpImageQuerySizeLod,tex,zero);
            const Id fsize = m.Expr(m.Vector(m.F32,dims_count),Op::OpConvertUToF,size);
            const Id nudge_val = m.Real(0x1p-9f);
            const Id nudge_elems[3]{nudge_val,nudge_val,m.Real(0.0f)};
            const Id nudge = VectorOf(m.F32,nudge_elems,dims_count);
            coord = m.Binary(Op::OpFAdd,coord,m.Binary(Op::OpFDiv,nudge,fsize));
        }
        const auto op = depth ? Op::OpImageDrefGather : Op::OpImageGather;
        const Id target = depth ? compare : K(ins.U<87,2>());
        if (offset) m.Require(Capability::ImageGatherExtended);
        result = offset ? m.ImageExpr(type,op,3,sampled,coord,target,extra,offset) :
                          m.Expr(type,op,sampled,coord,target);
    } else if (grad) {
        Id dx[3]{}, dy[3]{};
        for (unsigned i=0; i<count; ++i) {
            dx[i]=ToF(Read(other++).id);
            dy[i]=ToF(Read(other++).id);
            if (unnormalized) {
                dx[i]=m.Binary(Op::OpFMul,dx[i],norm_scale[i]);
                dy[i]=m.Binary(Op::OpFMul,dy[i],norm_scale[i]);
            }
        }
        const Id x=VectorOf(m.F32,dx,count), y=VectorOf(m.F32,dy,count);
        constexpr auto op=Op::OpImageSampleExplicitLod;
        const auto flag=Word(ImageOp::Grad);
        result = offset ? m.ImageExpr(type,op,2,sampled,coord,flag|extra,x,y,offset) :
                          m.ImageExpr(type,op,2,sampled,coord,flag,x,y);
    } else {
        const bool implicit = Stage()==ProgramStage::Fragment && (lod==0 || bias);
        const auto sample=[&](Id target, Op op, auto... args) {
            constexpr auto mask_index = unsigned(sizeof...(args));
            if (implicit && !bias) {
                if (!offset) return m.Expr(target,op,args...);
                return m.ImageExpr(target,op,mask_index,args...,extra,offset);
            }
            const auto flag=implicit ? Word(ImageOp::Bias) : Word(ImageOp::Lod);
            const auto detail=ToF(bias && !implicit ? zero : level);
            return offset ? m.ImageExpr(target,op,mask_index,args...,flag|extra,detail,offset) :
                            m.ImageExpr(target,op,mask_index,args...,flag,detail);
        };
        if (depth) {
            const auto op = implicit ? Op::OpImageSampleDrefImplicitLod : Op::OpImageSampleDrefExplicitLod;
            result = sample(m.F32,op,sampled,coord,compare);
            const Id values[]{ToU(result),zero,zero,K(0x3f800000)};
            store(values);
            return;
        }
        const auto op=implicit ? Op::OpImageSampleImplicitLod : Op::OpImageSampleExplicitLod;
        result=sample(type,op,sampled,coord);
    }
    Id values[4]{};
    for (unsigned i = 0; i < 4; ++i) if (mask & (1u<<i))
        values[i] = ToU(m.Extract(scalar,result,i));
    store(values);
}

} // namespace mariachii::shader::native
