// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include "shader/native/encoding.h"
#include "shader/native/module.h"
#include "shader/native/graphics.h"

namespace mariachii::shader::native {

// Track a live address back to the exact word that supplied its base.
// A stored pointer and a scalar with the same runtime bits are distinct.
struct Value {
    static constexpr uint32_t None = UINT32_MAX;
    Id id = 0;
    uint32_t source = None;
    uint32_t secondary = None;
    Id condition = 0;
    constexpr bool Tagged() const { return source != None; }
    constexpr uint32_t Bank() const { return source >> 16; }
    constexpr uint32_t Offset() const { return source & 65535; }
};

struct Resource {
    DescriptorBindingSpec spec{};
    Id var = 0, type = 0, wide_alias = 0, u16_alias = 0, u8_alias = 0;
    unsigned table_index = UINT32_MAX;
    uint32_t fallback_indirect_offset = UINT32_MAX;
    bool is_read = false;
    bool is_atomic = false;
    bool is_coherent = false;
};

struct Registers {
    std::array<Value, 256+64> r{};
    std::array<Id, 16> p{};
};

class Translation {
public:
    explicit Translation(const CompileInput& source);
    Switch2SpirvOutput Run();
    Switch2SpirvOutput Raster(const StageLink& link);
    Switch2SpirvOutput TranslateMesh(const StageLink& link);

private:
    const CompileInput& input_;
    ProgramStage Stage() const { return input_.program.stage; }
    struct RasterData {
        StageLink link;
        std::array<uint32_t,32> header{};
        std::array<Id,32> attributes{};
        std::array<Id,128> interpolants{}, varying_out{};
        std::array<Id,8> colors{};
        std::array<bool,128> centroid{};
        struct Numerator { Id id, interpolated; bool centroid; };
        std::vector<Numerator> numerators;
        std::vector<std::pair<Id,bool>> inv_w, w;
        Id position = 0, frag_coord = 0, facing = 0, point = 0, point_coord = 0, bary_coord = 0;
        Id depth = 0, samples = 0, layer = 0, viewport = 0, clips = 0;
        Id primitive = 0, layer_in = 0, helper = 0;
        Id position_in = 0, viewport_mask = 0;
        Id tess_inner = 0, tess_outer = 0, tess_coord = 0, sample_id = 0, sample_mask = 0;
        Id task_payload = 0, task_payload_buf = 0;
        Id mesh_attributes = 0, mesh_map = 0, mesh_primitive_count = 0;
        Id mesh_output_buf = 0, mesh_offsets_buf = 0, mesh_args_buf = 0, mesh_group_index = 0;
        bool split_epilogue = false;
        std::array<Id,120> patch_in{},patch_out{};
        std::array<Id,128> per_vertex_slot{};
        unsigned input_vertices = 0;
        bool passthrough = false;
        uint32_t clip_count = 0;
        unsigned StageMask(ProgramStage stage) const {
            switch (stage) {
            case ProgramStage::Vertex: case ProgramStage::VertexA: return 1;
            case ProgramStage::Task: return 1;
            case ProgramStage::Fragment: return 2;
            case ProgramStage::Geometry: return 8;
            case ProgramStage::Mesh: return (link.mesh && link.mesh->has_task) ? 8 : 1;
            case ProgramStage::TessControl: return 16;
            case ProgramStage::TessEvaluation: return 32;
            default: return 4;
            }
        }
    } io;
    void Isbe();
    void MeshPrologue();
    void TaskEpilogue();
    void MeshEpilogue();
    void PixelInfo();
    void Feedback();
    void TessModes();
    void PatchAccess(unsigned offset,Id vertex,bool store,bool patch,bool output,unsigned index);
    void GeometryModes();
    void GeometryInstruction();
    void PassThrough();
    Id ReadVertex(unsigned offset,Id vertex);
    void Attribute(bool store);
    Id AttributeWord(unsigned offset, Id vertex);
    void ExportWord(unsigned offset, Id bits);
    void Interpolate();
    void LoadTram();
    Id PerVertexInput(unsigned addr, unsigned vertex);
    Id FragmentInput(unsigned addr, bool centroid, bool flat);
    void ExportFragment();
    void ExportPosition();
    void Epilogue();
    void Discard();
    Id PushWord(unsigned i);
    Id Varying(unsigned component, bool output, bool centroid = false, bool flat = false,
               unsigned qualifier_override = UINT32_MAX);
    Id GraphicsRegister(unsigned index);
    Module m;
    Switch2SpirvOutput out;
    std::vector<Resource> bindings;
    struct Indirection {
        uint32_t parent, offset;
        Id value;
        bool tentative = false;
        Id addr_id = 0;
        uint32_t fallback_offset = UINT32_MAX;
    };
    std::vector<Indirection> indirect;
    static constexpr uint32_t Indirect = 0x80000000;
    static constexpr uint32_t Table = 0x40000000, Packed = 0x20000000;
    static constexpr uint32_t Choice = 0x10000000, PtrList = 0x08000000;
    static constexpr uint32_t FixedVa = 0x04000000;
    static constexpr uint32_t CbufTablePtr = 0x02000000;
    std::vector<uint64_t> fixed_vas_;
    uint32_t FixedVaBase(uint64_t va);
    std::vector<uint32_t> stride16_table_parents_;
    std::vector<uint32_t> bda_table_parents_;
    uint32_t BdaTableParentOf(uint32_t source, Id cond_guard = 0, unsigned depth = 0) const;
    bool TryEmitBdaTableLoad(uint32_t tbl_parent, Id lo_b, Id hi_b, Id offset32, int32_t imm24,
                             unsigned kind, Id allowed);
    Id bda_span_table_var_ = 0;
    Id EnsureBdaSpanTableBinding();
    Id EmitGvaToBda(Id addr64, uint32_t access_bytes);
    bool TryEmitBdaSpanTableAccess(bool store, unsigned kind, Id allowed, bool descriptor_pair);
    struct PtrListCandidate { uint32_t source; Id loaded_id; };
    std::vector<PtrListCandidate> ptr_lists_;
    struct PtrListFillTracker {
        bool disqualified = false;
        uint32_t source = Value::None;
        uint32_t word_mask = 0;
        std::array<uint32_t,16> words{};
    } ptr_list_fill_;
    bool HandlePtrListStore(uint32_t index, Id addr, unsigned kind);
    struct ChoiceNode { Id condition; uint32_t yes, no; };
    std::vector<ChoiceNode> base_choices;
    uint32_t SelectBase(Id pred, Value a, Value b);
    unsigned path_count = 0;
    void MemoryPath(bool store, Storage space, Id addr, Id allowed, uint32_t source, bool direct,
                    uint32_t direct_delta = 0, bool has_direct_delta = false);
    void EmitMemoryChoice(bool store, Storage space, Id addr, Id cond_guard, uint32_t source,
                          bool direct, uint32_t direct_delta, bool has_direct_delta, unsigned count,
                          std::array<Value,4>& results);
    void EmitMemoryLeaf(bool store, Storage space, Id addr, uint32_t source, bool direct,
                        uint32_t direct_delta, bool has_direct_delta, unsigned count,
                        std::array<Value,4>& results);
    Id table_push{};
    unsigned table_count = 0;
    struct ConstantRange { Id load; unsigned bank, end; uint32_t key; };
    struct DynUboLoad { Id load; uint32_t bank, offset; Id relative; };
    std::vector<DynUboLoad> dyn_ubo_loads_;
    void DetectBatchTransfer();
    struct DescriptorWord { Id load, low, high, extra, upper; uint32_t offset; };
    std::vector<DescriptorWord> descriptor_words;
    uint32_t HandleProgram(Id id, uint32_t& anchor);
    std::vector<ConstantRange> constant_ranges;
    struct LoadedWord { Id label, value; unsigned key; };
    std::array<LoadedWord,512> uniform_words{};
    std::array<Id,18> uniforms{};
    std::array<Id,256> builtins{};
    std::array<Id,256> builtin_loads_{};
    Id warp_ballot_label_{}, warp_active_ballot_{}, warp_first_lane_{};
    Registers regs{};
    Instruction ins{};
    uint32_t pc = 0;
    Id guard{}, guard_key{}, shared{}, local{}, zero{}, one{};
    struct Complement { Id source, result, label; };
    std::array<Complement,16> complements{};
    bool uniform = false, terminated = false, uses_f16 = false, hw_ftz_f32_ = false, has_device_barrier = false;
    bool Failed() const { return out.error[0]; }
    void Reject(const char* why);
    Id K(uint32_t v) { return m.Constant(v); }
    Id Inv(Id a) { return m.Unary(Op::OpLogicalNot,a); }
    Id Plus(Id a, Id b) { return m.Binary(Op::OpIAdd,a,b); }
    Id Minus(Id a, Id b) { return m.Binary(Op::OpISub,a,b); }
    Id Times(Id a, Id b) { return m.Binary(Op::OpIMul,a,b); }
    Id And(Id a, Id b) { return m.Binary(Op::OpBitwiseAnd,a,b); }
    Id Or(Id a, Id b) { return m.Binary(Op::OpBitwiseOr,a,b); }
    Id Xor(Id a, Id b) { return m.Binary(Op::OpBitwiseXor,a,b); }
    Id Shl(Id a, Id b) { return m.Binary(Op::OpShiftLeftLogical,a,b); }
    Id Shr(Id a, Id b) { return m.Binary(Op::OpShiftRightLogical,a,b); }
    Id Not(Id a) { return m.Unary(Op::OpNot,a); }
    Id Neg(Id a) { return Minus(zero,a); }
    Id ToU(Id a) { return m.Cast(m.U32,a); }
    Id ToI(Id a) { return m.Cast(m.S32,a); }
    Id ToF(Id a) { return m.Cast(m.F32,a); }
    Id Test(Id a) { return m.Compare(Op::OpINotEqual,a,zero); }
    Id Flag(Id a) { return m.Select(a,one,zero); }
    Id Pair(Id lo, Id hi);
    Id Half(Id pair, uint32_t side);

    Value Read(unsigned reg, bool u = false);
    void Write(unsigned reg, Value val, bool u = false);
    void Dest(Value v) { Write(ins.D(),v,uniform); }
    void Dest(Id id) { Dest(Value{id}); }
    Id Predicate(unsigned field, bool u = false);
    void SetPredicate(unsigned reg, Id id);
    Id Combine(Id result, unsigned fn, Id rhs);
    Value A() { return Read(ins.A(),uniform); }
    Value B();
    Value C();
    Value Flexible();
    Value Source(unsigned operand);
    Value Integer(unsigned operand, bool invert = false);
    Id Floating(unsigned operand);
    bool Abs(unsigned operand) const;
    bool Negative(unsigned operand) const;
    Value Ubo(unsigned bank, unsigned offset, Id relative = 0, bool hoist = true);
    Id SystemRegister(unsigned index);
    Id StateId(spv::BuiltIn kind, int component = -1);
    uint32_t ConstantBase(Id index, unsigned bank, unsigned offset);
    void LoadConstant();
    struct HeapArray { Id type, var; };
    std::array<HeapArray,21> heap{};
    Id HeapLookup(Id handle, spv::Dim dim, bool array, bool ms, bool depth);
    void UnwrapGuardedHandle(Value& descriptor) const;
    Id ImageHandle(Value descriptor, spv::Dim dimension, bool array, bool ms,
                   bool storage, bool write, bool depth = false, bool atomic = false,
                   Id sampled_type = 0, bool raw = false);
    Id BufferScalar(Value descriptor);
    bool ReadTic(Value descriptor, uint32_t* out0, uint32_t* out4,
                 uint32_t* out2 = nullptr, uint32_t* out5 = nullptr,
                 uint32_t* out7 = nullptr) const;
    Id VectorOf(Id type, const Id* values, unsigned n);
    void Surface();
    void Texture();
    static constexpr unsigned MaxArms=64;
    void QuadAdd();
    void ClipStatus();
    void DoubleFloat();
    Value ConstantDescriptor(Value handle, unsigned offset, Id relative);
    Value Segmented(unsigned bank,unsigned offset,Id index);
    static void ResolveBank(unsigned& bank, unsigned& offset);
    void FinishResources();
    void CopyShared();
    void Memory(bool store, Storage space);
    bool wide_shared = false;
    Id shared64{};
    uint32_t local_bytes_ = 0;
    Id Scratch(Storage space);
    Id RebaseLocalByte(Id byte, Id& in_bounds);
    Id ScratchWord(Storage space, Id var, Id byte, bool wide = false);
    void Atomic();
    Id UpdateWord(Id ptr, Storage space, Id operand, unsigned op, Id shift = 0, Id width = 0);
    Id StorageWord(uint32_t key, Id address, bool written, int32_t relative, unsigned elem_bytes = 4,
                   bool is_atomic = false, bool is_coherent = false);
    void Alu();
    void IntCompare();
    void Add3();
    void Mad();
    void Lea();
    void Shift();
    Id SingleLiteral(Id id);
    uint32_t PackedBase(uint32_t base);
    unsigned PointerRank(uint32_t source, unsigned depth = 0) const;
    void Logic();
    void PredicateLogic();
    void Permute();
    void Warp();
    void PairedFloat();
    Id Flush(Id v);
    Id ClampUnit(Id v);
    Id F32BitsToF64Exact(Id bits);
    Id F64ToF32BitsExact(Id val);
    Id Ordered(Id a, Id b, unsigned compare, bool preserve_subnormal = false);
    Id HalfWord(Id bits, bool high);
    Id PackHalf(Id low, Id high, unsigned round, bool low_only = false);
    Id RoundIntegral(Id v, unsigned round, bool preserve_subnormal = false);
    Id Directed(Id exact, unsigned round, Id tail = 0, bool preserve_subnormal = false);
    Id DirectedSum(Id lhs, Id rhs, unsigned round, bool preserve_subnormal = false);
    Id FromInteger(Id v, bool sign, unsigned round);
    Id ToInteger(Id v, bool sign, unsigned width, unsigned round, bool nan_zero,
                 bool preserve_subnormal = false);
    struct HalfWordCacheEntry { Id label, bits, result; bool high; };
    std::array<HalfWordCacheEntry, 64> half_word_cache_{};
    struct SelectPhi { Id phi, cond, rhs_lbl, lhs_lbl; };
    std::vector<SelectPhi> select_phis_;
    struct MatLaneCache {
        Id label = 0, lane = 0, group = 0, member = 0, partition = 0, local_group = 0;
        Id row = 0, word = 0, shift = 0, movm_src = 0, movm_src4 = 0;
    } mat_lane_cache_{};
    Id matrix_kernels[4]{};
    Id sust_cta_clean_block_ = 0;
    void Matrix();
    void MatrixFunction(bool zero_c, bool wide = false);
    Id Shuffle(Id value, Id lane);
    void Float();
    void Convert();
    std::vector<uint32_t> latches, postdom;
    std::vector<uint32_t> wide_cbuf_bases_;
    uint32_t function_limit = 0;
    std::vector<Registers> saved;
    void Plan(const Fetch& fetch, uint32_t end);
    bool EarlierArm(const Fetch& fetch, uint32_t at, uint32_t first, unsigned depth);
    void Region(const Fetch& fetch, uint32_t first, uint32_t end, unsigned depth, bool loop_body = false);
    uint32_t IndexedBranch(const Fetch& fetch, uint32_t at, uint32_t end, unsigned depth);
    void Call(const Fetch& fetch, uint32_t at, unsigned depth);
    struct LoopContext { uint32_t end; Id leave; };
    struct ExitPath { Id label; uint32_t target; Registers state; };
    LoopContext enclosing{};
    std::vector<ExitPath> exits;
    void Escape(uint32_t target);
    uint32_t CollectExits(const Fetch& fetch, size_t first, uint32_t end, unsigned depth);
    void ExitArms(const Fetch& fetch, Id address, std::span<const uint32_t> targets,
                  uint32_t stop, unsigned depth);
    uint32_t Common(uint32_t x, uint32_t y) const;
    void Loop(const Fetch& fetch, uint32_t first, uint32_t last, unsigned depth);
    uint32_t Selection(const Fetch& fetch, uint32_t at, uint32_t target, uint32_t end, unsigned depth);
    Id BranchTest();
    void Join(Id lhs, const Registers& a, Id rhs, const Registers& b, Id use_right=0);
    void Step();
    void Return(Id condition);
};

bool GuardContradicts(const Module& m, Id guard, Id test, bool test_neg);

} // namespace mariachii::shader::native
