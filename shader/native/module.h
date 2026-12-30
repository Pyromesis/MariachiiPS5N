// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include <spirv/unified1/spirv.hpp11>
#include <spirv/unified1/GLSL.std.450.h>

#include <array>
#include <bit>
#include <cstdint>
#include <span>
#include <vector>

namespace mariachii::shader::native {

using Id = uint32_t;
using Words = std::vector<uint32_t>;
using Op = spv::Op;
using Storage = spv::StorageClass;
using Decoration = spv::Decoration;
using Capability = spv::Capability;
using Model = spv::ExecutionModel;
using Mode = spv::ExecutionMode;

template <class T>
constexpr uint32_t Word(T v) { return static_cast<uint32_t>(v); }

// One word arena per SPIR-V logical section. References are word offsets or
// SSA IDs, so adding a definition never invalidates another definition.
struct Stream {
    Words words;

    template<class... T>
    void Add(Op op, T... data) {
        const auto start = words.size();
        words.resize(start + 1 + sizeof...(T));
        auto* dst = words.data() + start;
        *dst++ = Word(op) | uint32_t(1+sizeof...(T)) << 16;
        ((*dst++ = Word(data)), ...);
    }

    void Append(std::span<const uint32_t> data) {
        words.insert(words.end(), data.begin(), data.end());
    }
    void Extend(size_t start, std::span<const uint32_t> data) {
        Append(data);
        words[start] += Word(data.size()) << 16;
    }
    void String(Op op, const char* name);
};

class Module {
public:
    explicit Module(size_t instruction_hint);
    Module(const Module&) = delete;
    Module& operator=(const Module&) = delete;

    Id Void{}, Bool{}, U32{}, S32{}, F32{}, True{}, False{}, Main{}, Entry{}, current{};
    Id U64();
    Id S64();
    Id F64();
    Id F16();
    Id U16();
    Id U8();
    void EnablePhysicalStorageBuffer();
    Id PhysicalBufferPtr(Id elem_ty, bool coherent = false);
    Id PhysicalLoad(Id elem_ty, Id ptr, uint32_t align_bytes);
    void PhysicalStore(Id elem_ty, Id ptr, Id value, uint32_t align_bytes);
    Id PhysicalAtomicLoad(Id ptr, Id scope, Id semantics);
    void PhysicalAtomicStore(Id ptr, Id value, Id scope, Id semantics);
    Id Bits64Const(uint64_t bits) { return Bits64(U64(), bits); }
    bool HasF64() const { return f64_ != 0; }
    Id PreambleLoad(Id type, Id var) {
        const Id id = Fresh(type);
        preamble_.Add(Op::OpLoad,type,id,var);
        Keep(var);
        return id;
    }
    Id HoistUboLoad(Id var, Id zero_const, Id vec_const, Id lane_const) {
        const Id ptr_ty = Pointer(Storage::Uniform, U32);
        const Id ptr = Fresh(ptr_ty);
        const Id load = Fresh(U32);
        values_[load].hoisted_load = true;
        hoisted_ubos_.push_back({ptr_ty, ptr, load, var, zero_const, vec_const, lane_const});
        return load;
    }
    Id Vector(Id type, unsigned count);
    Id Array(Id type, uint32_t count);
    Id Pointer(Storage sc, Id element);
    Id Buffer(Id element, uint32_t count, uint32_t stride);
    Id Variable(Storage sc, Id base);
    void InitialStore(Id variable, Id constant) {
        preamble_.Add(Op::OpStore,variable,constant);
    }
    Id DefaultPosition() {
        const Id type=Vector(F32,4), id=Fresh(type);
        const Id z=Real(0), w=Real(1);
        types_.Add(Op::OpConstantComposite,type,id,z,z,z,w);
        return id;
    }
    Id Builtin(spv::BuiltIn kind, Id base, Storage sc = Storage::Input);
    Id Constant(uint32_t v);
    Id Image(spv::Dim dim, bool array, bool ms, bool storage, bool depth = false, bool atomic = false, Id sampled_type = 0);
    Id GatherPattern(const Id* offsets);
    Id SignedVector(const Id* elements, unsigned n);
    Id CombinedSampler(Id image);
    void Prune();
    // A self-reference proves absence of subnormals everywhere. A computed
    // equivalent may only be reused where its defining block dominates.
    Id Flushed(Id id) const {
        const auto& v = values_[id];
        return v.flushed == id || Dominates(v.flush_label) ? v.flushed : 0;
    }
    void MarkFlushed(Id original, Id result) {
        values_[original].flushed = result;
        values_[original].flush_label = current;
        values_[result].flushed = result;
    }
    bool Dominates(Id label) const {
        if (!label) return false;
        if (label == current) return true;
        if (!in_helper_fn_ && label == Entry) return true;
        for (size_t i = dom_.size(); i--;) if (dom_[i] == label) return true;
        return false;
    }
    bool InHelperFunction() const { return in_helper_fn_; }
    void EnterHelperFunction() {
        in_helper_fn_ = true;
        dom_.clear();
        cast_cache_ = {};
    }
    size_t DomMark() const { return dom_.size(); }
    void DomPush(Id label) { if (label && label != Entry && (dom_.empty() || dom_.back() != label)) dom_.push_back(label); }
    void DomPop(size_t mark) { if (dom_.size() > mark) dom_.resize(mark); }
    bool Live(Id id) const { return values_[id].live; }
    void DropVariable(Id var);
    Id Literal(Id type, uint32_t lo);
    Id Bits64(Id type, uint64_t value);
    Id HalfLiteral(uint16_t bits);
    Id HalfVec2(uint16_t lo, uint16_t hi);
    Id Shuffle2(Id type, Id a, Id b, uint32_t c0, uint32_t c1);
    Id Real(float v) { return Literal(F32, std::bit_cast<uint32_t>(v)); }
    Op Operation(Id id) const {
        const auto& def = values_[id];
        if (def.position != UINT32_MAX) return Op(code_.words[def.position] & 65535u);
        return def.hoisted_load ? Op::OpLoad : Op::OpNop;
    }
    std::span<const Id> Inputs(Id id) const {
        const auto pos = values_[id].position;
        if (pos == UINT32_MAX) return {};
        return {code_.words.data()+pos+3,(code_.words[pos]>>16)-3u};
    }
    Id Type(Id v) const { return values_[v].type; }
    bool Known(Id v) const { return values_[v].literal; }
    uint32_t Bits(Id v) const { return values_[v].bits; }
    Id Fresh(Id type = 0);
    void Require(Capability c);
    void Extension(const char* name);
    void Binding(Id var, uint32_t set, uint32_t binding);
    void Decorate(Id target, Decoration kind) { annotations_.Add(Op::OpDecorate,target,kind); }
    void Decorate(Id target, Decoration kind, uint32_t arg) {
        annotations_.Add(Op::OpDecorate,target,kind,arg);
    }
    template<class... Args>
    void Member(Id target, unsigned member, Decoration kind, Args... args) {
        annotations_.Add(Op::OpMemberDecorate,target,member,kind,args...);
    }
    template<class... Args>
    void Execution(Mode mode, Args... args) {
        modes_.Add(Op::OpExecutionMode, Main, mode, args...);
    }
    template<class... Args>
    Id Declare(Op op, Args... args) {
        const auto id = Fresh();
        types_.Add(op,id,args...);
        return id;
    }

    // Pure instructions only. Unless explicitly marked otherwise, every
    // operand is another SSA ID. Record the live operands for reverse pruning.
    template<class... Args>
    Id Expr(Id type, Op op, Args... args) {
        const auto id = Fresh(type);
        values_[id].position = Word(code_.words.size());
        values_[id].input_mask = uint16_t((1u << sizeof...(Args))-1);
        code_.Add(op, type, id, args...);
        return id;
    }
    template<class... Args>
    Id ImageExpr(Id type, Op op, unsigned mask_index, Args... inputs) {
        const Id id = Expr(type,op,inputs...);
        values_[id].input_mask &= uint16_t(~(1u << mask_index));
        return id;
    }
    template<class... Args>
    Id Ext(Id type, GLSLstd450 ext, Args... inputs) {
        const Id id = Expr(type, Op::OpExtInst, glsl_, ext, inputs...);
        values_[id].input_mask &= 0xfffcu;
        return id;
    }
    template<class... Args>
    void Emit(Op op, Args... inputs) {
        if constexpr (sizeof...(inputs) == 1) {
            if (op == Op::OpLabel) current = (Word(inputs),...);
        }
        code_.Add(op,inputs...);
        (Keep(Word(inputs)),...);
    }
    template<class... Args>
    Id Effect(Id type, Op op, Args... inputs) {
        const auto dst = Fresh(type);
        Emit(op,type,dst,inputs...);
        return dst;
    }
    template<class... Args>
    Id Access(Storage space, Id element, Id var, Args... indexes) {
        return Expr(Pointer(space,element),Op::OpAccessChain,var,indexes...);
    }
    Id Extract(Id type, Id composite, uint32_t component);
    Id Cast(Id type, Id v);
    Id IfTrue(Id result, Id condition) const;
    Id Select(Id condition, Id yes, Id no);
    Id Unary(Op op, Id a);
    Id Binary(Op op, Id a, Id b);
    Id Compare(Op op, Id a, Id b);
    Id Precise(Id result);
    void Switch(Id key, Id fallback, std::span<const Id> cases) {
        const auto start = code_.words.size();
        Emit(Op::OpSwitch,key,fallback);
        code_.Extend(start,cases);
    }
    Id Phi(Id type, std::span<const Id> pairs);
    Id LoopPhi(Id type, Id initial, Id before, Id next, Id latch) {
        const auto id = Expr(type,Op::OpPhi,initial,before,next,latch);
        values_[id].open = true;
        return id;
    }
    bool Open(Id v) const { return values_[v].open; }
    void ClosePhi(Id phi, Id from_latch);
    void Keep(Id id) { if (id < values_.size()) values_[id].live = true; }
    Words Assemble(Model model);
    size_t IdBound() const { return values_.size(); }
    size_t CodeSize() const { return code_.words.size(); }
    std::span<const uint32_t> CodeWords() const { return code_.words; }

private:
    struct Definition {
        Id type;
        uint32_t bits, position;
        uint16_t input_mask;
        bool literal, live, open=false, hoisted_load=false;
        Id flushed = 0, flush_label = 0;
    };
    struct Key {
        Id type, first, second;
        uint32_t opcode;
        bool operator==(const Key&) const = default;
        uint32_t Hash() const;
    };
    struct EntrySlot { Key key; Id id; };
    std::vector<Definition> values_;
    std::vector<EntrySlot> symbols_;
    size_t occupied_ = 0;
    Id& Intern(Key key);
    Stream capabilities_, extensions_, imports_, modes_, annotations_, types_, globals_, locals_, preamble_, code_;
    Words interface_;
    Words precise_, back_edges_;
    std::vector<Capability> requested_;
    std::vector<const char*> extensions_requested_;
    Words dom_;
    bool in_helper_fn_ = false;
    bool physical_storage_buffer_ = false;
    struct CastCacheEntry { Id label, type, src, result; };
    std::array<CastCacheEntry, 128> cast_cache_{};
    struct HoistedUbo { Id ptr_ty, ptr, load, var, zero, vec, lane; };
    std::vector<HoistedUbo> hoisted_ubos_;
    Id glsl_{}, signature_{}, i64_{}, u64_{}, f64_{}, f16_{}, u16_{}, u8_{};
};

} // namespace mariachii::shader::native
