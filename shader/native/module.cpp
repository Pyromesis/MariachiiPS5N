// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "shader/native/module.h"

#include <algorithm>
#include <cstring>
#include <limits>

namespace mariachii::shader::native {

void Stream::String(Op op, const char* name) {
    const size_t length = std::strlen(name)+1;
    const auto index = words.size();
    words.resize(index+1+(length+3)/4);
    words[index] = Word(op) | (Word(words.size()-index) << 16);
    std::memcpy(words.data()+index+1, name, length);
}

Module::Module(size_t instruction_hint) {
    const size_t n = std::min<size_t>(instruction_hint, 4096);
    values_.reserve(128 + n*6);
    code_.words.reserve(256 + n*28);
    types_.words.reserve(128 + n);
    symbols_.resize(128);
    Fresh(); // zero is reserved
    Require(Capability::Shader);
    glsl_ = Fresh();
    imports_.Add(Op::OpExtInstImport, glsl_, 0x4c534c47u, 0x6474732eu, 0x3035342eu, 0);
    Void = Declare(Op::OpTypeVoid);
    Bool = Declare(Op::OpTypeBool);
    U32 = Declare(Op::OpTypeInt,32,0);
    S32 = Declare(Op::OpTypeInt,32,1);
    F32 = Declare(Op::OpTypeFloat,32);
    True = Fresh(Bool);
    False = Fresh(Bool);
    types_.Add(Op::OpConstantTrue,Bool,True);
    types_.Add(Op::OpConstantFalse,Bool,False);
    values_[True].bits = 1;
    values_[True].literal = values_[False].literal = true;
    signature_ = Declare(Op::OpTypeFunction,Void);
    Main = Fresh();
    current = Entry = Fresh();
}

Id Module::Fresh(Id type) {
    auto id = Word(values_.size());
    values_.push_back({type,0,UINT32_MAX,0,false,false});
    return id;
}

uint32_t Module::Key::Hash() const {
    uint32_t v = std::rotl(first * 0x9e3779b1u, 17) ^ (second*0x85ebca6bu);
    v ^= (type*0x27d4eb2du) ^ opcode;
    v ^= v >> 16;
    v *= 0x7feb352du;
    return v ^ (v >> 13);
}

Id& Module::Intern(Key key) {
    auto index = [&](const Key& k) {
        const size_t mask = symbols_.size()-1;
        size_t pos = k.Hash() & mask;
        while (symbols_[pos].id && !(symbols_[pos].key == k)) pos = (pos+1) & mask;
        return pos;
    };
    if ((occupied_+1)*3 >= symbols_.size()*2) {
        auto old = std::move(symbols_);
        symbols_.assign(old.size()*2, {});
        for (const auto& e : old) if (e.id) symbols_[index(e.key)] = e;
    }
    auto& slot = symbols_[index(key)];
    if (!slot.id) { slot.key = key; ++occupied_; }
    return slot.id;
}

void Module::Require(Capability c) {
    if (std::find(requested_.begin(), requested_.end(),c) != requested_.end()) return;
    requested_.push_back(c);
    capabilities_.Add(Op::OpCapability,c);
}

void Module::Extension(const char* name) {
    for (auto* s : extensions_requested_) if (std::strcmp(s,name) == 0) return;
    extensions_requested_.push_back(name);
    extensions_.String(Op::OpExtension,name);
}

Id Module::U64() {
    if (!u64_) { Require(Capability::Int64); u64_ = Declare(Op::OpTypeInt,64,0); }
    return u64_;
}

Id Module::S64() {
    if (!i64_) { Require(Capability::Int64); i64_ = Declare(Op::OpTypeInt,64,1); }
    return i64_;
}

Id Module::F64() {
    if (!f64_) { Require(Capability::Float64); f64_ = Declare(Op::OpTypeFloat,64); }
    return f64_;
}

Id Module::F16() {
    if (!f16_) { Require(Capability::Float16); f16_ = Declare(Op::OpTypeFloat,16); }
    return f16_;
}

Id Module::U16() {
    if (!u16_) {
        Require(Capability::Int16);
        Require(Capability::StorageBuffer16BitAccess);
        u16_ = Declare(Op::OpTypeInt,16,0);
    }
    return u16_;
}

Id Module::U8() {
    if (!u8_) {
        Require(Capability::Int8);
        Require(Capability::StorageBuffer8BitAccess);
        u8_ = Declare(Op::OpTypeInt,8,0);
    }
    return u8_;
}

void Module::EnablePhysicalStorageBuffer() {
    if (!physical_storage_buffer_) {
        physical_storage_buffer_ = true;
        Require(Capability::PhysicalStorageBufferAddresses);
        (void)U64();
    }
}

Id Module::PhysicalBufferPtr(Id elem_ty, bool coherent) {
    EnablePhysicalStorageBuffer();
    auto& block = Intern({elem_ty, coherent ? 1u : 0u, Word(Storage::PhysicalStorageBuffer), Word(Op::OpTypeStruct)});
    if (!block) {
        block = Declare(Op::OpTypeStruct, elem_ty);
        Decorate(block, Decoration::Block);
        Member(block, 0, Decoration::Offset, 0);
        if (coherent) Member(block, 0, Decoration::Coherent);
    }
    return Pointer(Storage::PhysicalStorageBuffer, block);
}

Id Module::PhysicalLoad(Id elem_ty, Id ptr, uint32_t align_bytes) {
    const Id elem_ptr_ty = Pointer(Storage::PhysicalStorageBuffer, elem_ty);
    const Id elem_ptr = Expr(elem_ptr_ty, Op::OpAccessChain, ptr, Constant(0u));
    const Id dst = Fresh(elem_ty);
    Emit(Op::OpLoad, elem_ty, dst, elem_ptr, Word(spv::MemoryAccessMask::Aligned), align_bytes);
    return dst;
}

void Module::PhysicalStore(Id elem_ty, Id ptr, Id value, uint32_t align_bytes) {
    const Id elem_ptr_ty = Pointer(Storage::PhysicalStorageBuffer, elem_ty);
    const Id elem_ptr = Expr(elem_ptr_ty, Op::OpAccessChain, ptr, Constant(0u));
    Emit(Op::OpStore, elem_ptr, value, Word(spv::MemoryAccessMask::Aligned), align_bytes);
}

Id Module::PhysicalAtomicLoad(Id ptr, Id scope, Id semantics) {
    const Id elem_ptr_ty = Pointer(Storage::PhysicalStorageBuffer, U32);
    const Id elem_ptr = Expr(elem_ptr_ty, Op::OpAccessChain, ptr, Constant(0u));
    return Effect(U32, Op::OpAtomicLoad, elem_ptr, scope, semantics);
}

void Module::PhysicalAtomicStore(Id ptr, Id value, Id scope, Id semantics) {
    const Id elem_ptr_ty = Pointer(Storage::PhysicalStorageBuffer, U32);
    const Id elem_ptr = Expr(elem_ptr_ty, Op::OpAccessChain, ptr, Constant(0u));
    Emit(Op::OpAtomicStore, elem_ptr, scope, semantics, value);
}

Id Module::Vector(Id type, uint32_t count) {
    if (count == 1) return type;
    auto& id = Intern({type,count,0,Word(Op::OpTypeVector)});
    if (!id) id = Declare(Op::OpTypeVector,type,count);
    return id;
}

Id Module::Pointer(Storage sc, Id element) {
    auto& id = Intern({element,Word(sc),0,Word(Op::OpTypePointer)});
    if (!id) id = Declare(Op::OpTypePointer,sc,element);
    return id;
}

Id Module::Array(Id element, uint32_t count) {
    const Id length = count ? Constant(count) : 0;
    auto& id = Intern({element,count,0,Word(Op::OpTypeArray)});
    if (!id) id = length ? Declare(Op::OpTypeArray,element,length)
                         : Declare(Op::OpTypeRuntimeArray,element);
    return id;
}

Id Module::Buffer(Id element, uint32_t count, uint32_t stride) {
    const auto length = count ? Constant(count) : 0;
    auto& block = Intern({element,count,stride,Word(Op::OpTypeStruct)});
    if (!block) {
        const Id array = length ? Declare(Op::OpTypeArray,element,length)
                                : Declare(Op::OpTypeRuntimeArray,element);
        Decorate(array,Decoration::ArrayStride,stride);
        block = Declare(Op::OpTypeStruct,array);
        Decorate(block,Decoration::Block);
        Member(block,0,Decoration::Offset,0);
    }
    return block;
}

Id Module::GatherPattern(const Id* offsets) {
    const auto type = Array(Vector(S32,2),4);
    const auto id = Fresh(type);
    types_.Add(Op::OpConstantComposite,type,id,offsets[0],offsets[1],offsets[2],offsets[3]);
    return id;
}

Id Module::SignedVector(const Id* elements, unsigned n) {
    if (n == 1) return elements[0];
    const Id type = Vector(S32,n);
    auto& id = Intern({elements[0],elements[1],n == 2 ? 0 : elements[2],Word(Op::OpConstantComposite)});
    if (!id) {
        id = Fresh(type);
        if (n == 2) types_.Add(Op::OpConstantComposite,type,id,elements[0],elements[1]);
        else types_.Add(Op::OpConstantComposite,type,id,elements[0],elements[1],elements[2]);
    }
    return id;
}

Id Module::Image(spv::Dim dim, bool array, bool ms, bool storage, bool depth, bool atomic, Id sampled_type) {
    const bool atomic64 = atomic && sampled_type != 0 && sampled_type == u64_;
    const unsigned flags = unsigned(array) | unsigned(ms)<<1 | unsigned(storage)<<2 | unsigned(depth)<<3 |
                           unsigned(atomic)<<4 | unsigned(atomic64)<<5;
    const Id sample = atomic ? (atomic64 ? U64() : U32) : sampled_type ? sampled_type : F32;
    if (atomic64) {
        Require(Capability::Int64Atomics);
        Require(Capability::Int64ImageEXT);
        Extension("SPV_EXT_shader_image_int64");
    }
    auto& id = Intern({sample,Word(dim),flags,Word(Op::OpTypeImage)});
    if (!id) id = Declare(Op::OpTypeImage,sample,dim,Word(depth),Word(array),Word(ms),
                          storage ? 2 : 1,
                          atomic ? (atomic64 ? spv::ImageFormat::R64ui : spv::ImageFormat::R32ui)
                                 : spv::ImageFormat::Unknown);
    return id;
}

Id Module::CombinedSampler(Id image) {
    auto& id = Intern({image,0,0,Word(Op::OpTypeSampledImage)});
    if (!id) id = Declare(Op::OpTypeSampledImage,image);
    return id;
}

void Module::DropVariable(Id var) {
    auto& words = globals_.words;
    for (size_t pos = 0; pos < words.size(); pos += words[pos]>>16) {
        if (words[pos+2] != var) continue;
        const auto first = words.begin()+pos;
        words.erase(first,first+(words[pos]>>16));
        std::erase(interface_,var);
        break;
    }
    auto& ann = annotations_.words;
    for (size_t pos = 0; pos < ann.size();) {
        const size_t len = ann[pos] >> 16;
        if (len >= 2u && (ann[pos] & 0xFFFFu) == Word(Op::OpDecorate) && ann[pos+1] == var) {
            ann.erase(ann.begin()+pos,ann.begin()+pos+len);
        } else {
            pos += len;
        }
    }
}

Id Module::Variable(Storage sc, Id base) {
    const auto ptr = Pointer(sc,base);
    const auto id = Fresh(ptr);
    if (sc == Storage::Function) {
        locals_.Add(Op::OpVariable,ptr,id,sc);
    } else {
        globals_.Add(Op::OpVariable,ptr,id,sc);
        interface_.push_back(id);
    }
    return id;
}

Id Module::Builtin(spv::BuiltIn kind, Id base, Storage sc) {
    const auto var = Variable(sc,base);
    Decorate(var,Decoration::BuiltIn,Word(kind));
    return var;
}

void Module::Binding(Id var, uint32_t set, uint32_t binding) {
    Decorate(var,Decoration::DescriptorSet,set);
    Decorate(var,Decoration::Binding,binding);
}

Id Module::Constant(uint32_t v) { return Literal(U32,v); }

Id Module::Literal(Id type, uint32_t bits) {
    if (type == Bool) return bits ? True : False;
    auto& id = Intern({type,bits,0,Word(Op::OpConstant)});
    if (!id) {
        id = Fresh(type);
        values_[id].literal = true;
        values_[id].bits = bits;
        types_.Add(Op::OpConstant,type,id,bits);
    }
    return id;
}

Id Module::Bits64(Id type, uint64_t bits) {
    auto& id = Intern({type,uint32_t(bits),uint32_t(bits>>32),Word(Op::OpConstant)});
    if (!id) {
        id = Fresh(type);
        types_.Add(Op::OpConstant,type,id,uint32_t(bits),uint32_t(bits>>32));
    }
    return id;
}

Id Module::HalfLiteral(uint16_t bits) {
    const Id h = F16();
    auto& id = Intern({h,bits,0,Word(Op::OpConstant)});
    if (!id) {
        id = Fresh(h);
        types_.Add(Op::OpConstant,h,id,uint32_t(bits));
    }
    return id;
}

Id Module::HalfVec2(uint16_t lo, uint16_t hi) {
    const Id v2 = Vector(F16(),2);
    const Id a = HalfLiteral(lo), b = HalfLiteral(hi);
    auto& id = Intern({v2,a,b,Word(Op::OpConstantComposite)});
    if (!id) {
        id = Fresh(v2);
        types_.Add(Op::OpConstantComposite,v2,id,a,b);
    }
    return id;
}

Id Module::Shuffle2(Id type, Id a, Id b, uint32_t c0, uint32_t c1) {
    const Id id = Expr(type,Op::OpVectorShuffle,a,b,c0,c1);
    values_[id].input_mask = 0x3u;
    return id;
}

Id Module::Precise(Id id) {
    precise_.push_back(id);
    return id;
}

Id Module::Extract(Id type, Id composite, uint32_t component) {
    const Id id = Expr(type,Op::OpCompositeExtract,composite,component);
    values_[id].input_mask = 1;
    return id;
}

Id Module::Cast(Id type, Id v) {
    if (Type(v) == type) return v;
    if (Known(v) && (type == U32 || type == S32 || type == F32)) return Literal(type,Bits(v));
    if (Known(v) && f16_ && type == Vector(f16_,2)) {
        const uint32_t bits = Bits(v);
        return HalfVec2(uint16_t(bits & 0xffffu), uint16_t(bits >> 16));
    }
    const auto pos = values_[v].position;
    if (pos != UINT32_MAX && (code_.words[pos] & 65535) == Word(Op::OpBitcast)) {
        const Id src = code_.words[pos+3];
        if (Type(src) == type) return src;
    }
    const uint32_t slot = ((v * 2654435761u) ^ (type * 37u)) & 127u;
    const auto& c = cast_cache_[slot];
    if (c.src == v && c.type == type && Dominates(c.label)) return c.result;
    const Id result = Expr(type,Op::OpBitcast,v);
    if (Flushed(v) == v) MarkFlushed(result,result);
    cast_cache_[slot] = {current, type, v, result};
    return result;
}

Id Module::IfTrue(Id result, Id condition) const {
    if (condition == True) return result;
    const auto pos = values_[result].position;
    if (pos == UINT32_MAX || (code_.words[pos] & 65535u) != Word(Op::OpSelect)) return result;
    const auto key = [&](Id test) {
        const auto i = values_[test].position;
        if (i != UINT32_MAX && (code_.words[i]&65535u) == Word(Op::OpLogicalNot))
            return code_.words[i+3] ^ 0x80000000u;
        return test;
    };
    const auto difference = key(code_.words[pos+3]) ^ key(condition);
    if (!difference) return code_.words[pos+4];
    if (difference == 0x80000000u) return code_.words[pos+5];
    return result;
}

Id Module::Select(Id condition, Id yes, Id no) {
    if (yes == no || condition == True) return yes;
    if (condition == False) return no;
    if (yes == True && no == False) return condition;
    const Id result = Expr(Type(yes),Op::OpSelect,condition,yes,no);
    if (Flushed(yes) == yes && Flushed(no) == no) MarkFlushed(result,result);
    return result;
}

Id Module::Unary(Op op, Id a) {
    if (Known(a)) {
        switch (op) {
        case Op::OpLogicalNot: return a == True ? False : True;
        case Op::OpNot: return Literal(Type(a),~Bits(a));
        case Op::OpSNegate: return Literal(Type(a),0u-Bits(a));
        case Op::OpFNegate: return Literal(Type(a),Bits(a)^0x80000000u);
        default: break;
        }
    }
    const Id result = Expr(Type(a),op,a);
    if (op == Op::OpFNegate && Flushed(a) == a) MarkFlushed(result,result);
    return result;
}

Id Module::Binary(Op op, Id a, Id b) {
    const Id type = Type(a);
    if (Known(a) && Known(b)) {
        const uint32_t x = Bits(a), y = Bits(b);
        switch (op) {
        case Op::OpIAdd: return Literal(type,x+y);
        case Op::OpISub: return Literal(type,x-y);
        case Op::OpIMul: return Literal(type,x*y);
        case Op::OpBitwiseAnd: return Literal(type,x&y);
        case Op::OpBitwiseOr: return Literal(type,x|y);
        case Op::OpBitwiseXor: return Literal(type,x^y);
        case Op::OpShiftLeftLogical: if (y < 32) return Literal(type,x<<y); break;
        case Op::OpShiftRightLogical: if (y < 32) return Literal(type,x>>y); break;
        case Op::OpShiftRightArithmetic: if (y < 32) return Literal(type,uint32_t(int32_t(x)>>y)); break;
        default: break;
        }
    }
    switch (op) {
    case Op::OpLogicalAnd:
        if (a == False || b == False) return False;
        if (a == True) return b;
        if (b == True || a == b) return a;
        break;
    case Op::OpLogicalOr:
        if (a == True || b == True) return True;
        if (a == False) return b;
        if (b == False || a == b) return a;
        break;
    case Op::OpIAdd:
    case Op::OpBitwiseOr:
    case Op::OpBitwiseXor:
        if (Known(a) && Bits(a) == 0) return b;
        if (Known(b) && Bits(b) == 0) return a;
        break;
    case Op::OpISub:
        if (Known(b) && Bits(b) == 0) return a;
        break;
    case Op::OpIMul:
        if (Known(a) && Bits(a) <= 1) return Bits(a) ? b : a;
        if (Known(b) && Bits(b) <= 1) return Bits(b) ? a : b;
        break;
    case Op::OpBitwiseAnd:
        if (Known(a) && Bits(a) == UINT32_MAX) return b;
        if (Known(b) && Bits(b) == UINT32_MAX) return a;
        if (a == b) return a;
        break;
    default: break;
    }
    const Id result = Expr(type,op,a,b);
    if (Known(b) && Flushed(a) == a &&
        ((op == Op::OpBitwiseAnd && Bits(b) == 0x7fffffffu) ||
         (op == Op::OpBitwiseXor && Bits(b) == 0x80000000u))) {
        MarkFlushed(result,result);
    }
    return result;
}

Id Module::Compare(Op op, Id a, Id b) {
    if (Known(a) && Known(b)) {
        const uint32_t x = Bits(a), y = Bits(b);
        switch (op) {
        case Op::OpLogicalEqual:
        case Op::OpIEqual: return Literal(Bool,x == y);
        case Op::OpLogicalNotEqual:
        case Op::OpINotEqual: return Literal(Bool,x != y);
        case Op::OpULessThan: return Literal(Bool,x < y);
        case Op::OpSLessThan: return Literal(Bool,int32_t(x) < int32_t(y));
        case Op::OpUGreaterThan: return Literal(Bool,x > y);
        case Op::OpSGreaterThan: return Literal(Bool,int32_t(x) > int32_t(y));
        default: break;
        }
    }
    return Expr(Bool,op,a,b);
}

Id Module::Phi(Id type, std::span<const Id> pairs) {
    const auto id = Fresh(type);
    const auto start = code_.words.size();
    values_[id].position = Word(start);
    values_[id].input_mask = uint16_t((1u << std::min<size_t>(pairs.size(),16))-1);
    code_.Add(Op::OpPhi,type,id);
    code_.Extend(start,pairs);
    return id;
}

void Module::ClosePhi(Id phi, Id from_latch) {
    code_.words[values_[phi].position+5] = from_latch;
    values_[phi].open = false;
    back_edges_.push_back(phi);
}

// Straight-line values are in topological order. A loop-carried value can
// reach a later definition. Visit those edges once with a sparse worklist.
void Module::Prune() {
    auto visit=[&](const Definition& def,auto accept) {
        unsigned mask=def.input_mask;
        const auto start=def.position;
        while (mask) {
            accept(code_.words[start+3+std::countr_zero(mask)]);
            mask &= mask-1;
        }
        if ((code_.words[start]&65535u)==Word(Op::OpPhi)) {
            const auto length=code_.words[start] >> 16;
            for (unsigned i=19;i<length;i+=2) accept(code_.words[start+i]);
        }
    };
    for (size_t i = values_.size(); i-- > 1;) {
        const auto& def = values_[i];
        if (!def.live || def.position == UINT32_MAX) continue;
        visit(def,[&](Id input) { Keep(input); });
    }
    if (!back_edges_.empty()) {
        Words todo;
        for (Id phi : back_edges_) {
            if (!values_[phi].live) continue;
            todo.push_back(code_.words[values_[phi].position+5]);
        }
        // A latch can use a different phi whose input was dead on the first
        // sweep. Seed the worklist with every live latch and follow cycles.
        std::vector<uint8_t> done(values_.size());
        while (!todo.empty()) {
            const Id id = todo.back();
            todo.pop_back();
            if (done[id]) continue;
            done[id] = 1;
            auto& def = values_[id];
            def.live = true;
            if (def.position == UINT32_MAX) continue;
            visit(def,[&](Id input) { todo.push_back(input); });
        }
    }
    size_t dst = 0, pos = 0;
    auto& w = code_.words;
    for (const auto& def : values_) {
        if (def.position == UINT32_MAX || def.live) continue;
        const auto count = def.position-pos;
        if (dst != pos && count) std::memmove(w.data()+dst,w.data()+pos,count*4);
        dst += count;
        pos = def.position+(w[def.position] >> 16);
    }
    if (pos != dst && pos < w.size()) std::memmove(w.data()+dst,w.data()+pos,(w.size()-pos)*4);
    w.resize(dst+w.size()-pos);
    for (const auto& h : hoisted_ubos_) {
        if (values_[h.load].live) {
            Keep(h.ptr);
            Keep(h.var);
        }
    }
    for (Id id : precise_) if (values_[id].live) Decorate(id,Decoration::NoContraction);
}

Words Module::Assemble(Model model) {
    Stream result;
    result.words.reserve(64 + interface_.size()+capabilities_.words.size()+extensions_.words.size()+
        modes_.words.size()+annotations_.words.size()+types_.words.size()+globals_.words.size()+
        locals_.words.size()+preamble_.words.size()+hoisted_ubos_.size()*11+code_.words.size());
    result.words = {0x07230203,0x00010500,0,Word(values_.size()),0};
    result.Append(capabilities_.words);
    result.Append(extensions_.words);
    result.Append(imports_.words);
    result.Add(Op::OpMemoryModel,
               physical_storage_buffer_ ? spv::AddressingModel::PhysicalStorageBuffer64
                                        : spv::AddressingModel::Logical,
               spv::MemoryModel::GLSL450);
    const size_t pos = result.words.size();
    result.Add(Op::OpEntryPoint,model,Main,0x6e69616du,0u);
    result.Extend(pos,interface_);
    result.Append(modes_.words);
    result.Append(annotations_.words);
    result.Append(types_.words);
    result.Append(globals_.words);
    result.Add(Op::OpFunction,Void,Main,spv::FunctionControlMask::MaskNone,signature_);
    result.Add(Op::OpLabel,Entry);
    result.Append(locals_.words);
    result.Append(preamble_.words);
    for (const auto& h : hoisted_ubos_) {
        if (!values_[h.load].live) continue;
        result.Add(Op::OpAccessChain, h.ptr_ty, h.ptr, h.var, h.zero, h.vec, h.lane);
        result.Add(Op::OpLoad, U32, h.load, h.ptr);
    }
    result.Append(code_.words);
    result.Add(Op::OpFunctionEnd);
    return std::move(result.words);
}

} // namespace mariachii::shader::native
