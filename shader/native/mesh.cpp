// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "shader/native/translate.h"
#include "gpu/mesh_dist_atomic_spv.h"

#include <algorithm>
#include <cstdio>
#include <cstring>

namespace mariachii::shader::native {
namespace {

using Builtin = spv::BuiltIn;

constexpr uint32_t kPlaceholderOutputBinding = 0x7F000000u;

enum AttrId : uint32_t {
    AttrPrimitiveId = 24u,
    AttrLayer = 25u,
    AttrViewportIndex = 26u,
    AttrPointSize = 27u,
    AttrPositionX = 28u,
    AttrPositionY = 29u,
    AttrPositionZ = 30u,
    AttrPositionW = 31u,
    AttrGeneric0X = 32u,
};

constexpr bool IsGenericAttr(uint32_t attr) noexcept {
    return attr >= AttrGeneric0X && attr < AttrGeneric0X + 128u;
}
constexpr uint32_t GenericIndexOf(uint32_t attr) noexcept {
    return (attr - AttrGeneric0X) >> 2;
}
constexpr uint32_t GenericElementOf(uint32_t attr) noexcept {
    return (attr - AttrGeneric0X) & 3u;
}

bool ParseMeshLines(const uint8_t* sph80, std::vector<uint32_t>& lines, char* err, size_t err_sz) {
    if (!sph80) return true;
    const uint16_t omap_sc = uint16_t(sph80[72]) | (uint16_t(sph80[73]) << 8);
    if ((omap_sc & 0xF7FFu) != 0u) {
        std::snprintf(err, err_sz, "native: mesh outputs past generic attributes");
        return false;
    }
    const uint8_t omap_sb = sph80[53];
    for (uint32_t bit = 0; bit < 8u; ++bit) {
        if ((omap_sb & (1u << bit)) != 0u) lines.push_back(AttrPrimitiveId + bit);
    }
    for (uint32_t g = 0; g < 32u; ++g) {
        const uint8_t nib = uint8_t((sph80[54 + (g >> 1)] >> ((g & 1u) * 4u)) & 0xFu);
        for (uint32_t e = 0; e < 4u; ++e) {
            if ((nib & (1u << e)) != 0u) lines.push_back(AttrGeneric0X + g * 4u + e);
        }
    }
    return true;
}

void PatchPlaceholderBindings(Words& spv, uint32_t output_binding) {
    if (spv.size() < 6u) return;
    size_t i = 5u;
    while (i < spv.size()) {
        const uint32_t wc = spv[i] >> 16;
        const uint32_t op = spv[i] & 0xFFFFu;
        if (wc == 0u || i + wc > spv.size() || op == 54u /*OpFunction*/) break;
        if (op == 71u /*OpDecorate*/ && wc == 4u && spv[i + 2u] == 33u /*Binding*/) {
            const uint32_t b = spv[i + 3u];
            if (b >= kPlaceholderOutputBinding && b < kPlaceholderOutputBinding + 4u) {
                spv[i + 3u] = output_binding + (b - kPlaceholderOutputBinding);
            }
        }
        i += wc;
    }
}

void WrapEntryPointWithEpilogue(Words& spv, Id main_id, Id epilogue_fn, Id void_id) {
    if (spv.size() < 6u || !epilogue_fn) return;
    uint32_t bound = spv[3];
    const Id wrapper_id = bound++;
    const Id wrapper_entry = bound++;
    const Id call1 = bound++;
    const Id call2 = bound++;
    spv[3] = bound;

    size_t insert_at = spv.size();
    Id sig_id = 0;
    size_t i = 5u;
    while (i < spv.size()) {
        const uint32_t wc = spv[i] >> 16;
        const uint32_t op = spv[i] & 0xFFFFu;
        if (wc == 0u || i + wc > spv.size()) break;
        if (op == 15u /*OpEntryPoint*/ && wc >= 4u && spv[i + 2u] == main_id) {
            spv[i + 2u] = wrapper_id;
        } else if (op == 16u /*OpExecutionMode*/ && wc >= 3u && spv[i + 1u] == main_id) {
            spv[i + 1u] = wrapper_id;
        } else if (op == 54u /*OpFunction*/ && wc == 5u) {
            if (spv[i + 2u] == main_id) {
                sig_id = spv[i + 4u];
                insert_at = i;
            } else if (spv[i + 2u] == epilogue_fn && sig_id) {
                spv[i + 4u] = sig_id;
                break;
            }
        }
        i += wc;
    }
    if (!sig_id || insert_at >= spv.size()) return;
    const uint32_t wrapper[] = {
        (5u << 16) | 54u, void_id, wrapper_id, 0u, sig_id,
        (2u << 16) | 248u, wrapper_entry,
        (4u << 16) | 57u, void_id, call1, main_id,
        (4u << 16) | 57u, void_id, call2, epilogue_fn,
        (1u << 16) | 253u,
        (1u << 16) | 56u,
    };
    spv.insert(spv.begin() + ptrdiff_t(insert_at), std::begin(wrapper), std::end(wrapper));
}

Words EmitMeshEmulationVertex(const MeshStageInfo& mesh, uint32_t output_binding,
                              uint32_t args_binding, bool convert_depth,
                              float point_size, uint32_t prim_id_loc) {
    Module m(64);
    const Id zero = m.Constant(0u);
    const Id one_f = m.Real(1.0f);
    const Id zero_f = m.Real(0.0f);
    const uint32_t corners = mesh.topology == 0u ? 1u : mesh.topology == 1u ? 2u : 3u;

    const Id block = m.Buffer(m.U32, 0, 4);
    m.Member(block, 0, Decoration::NonWritable);
    const Id out_buf = m.Variable(Storage::StorageBuffer, block);
    m.Binding(out_buf, 0, output_binding);
    Id args_buf = 0;
    if (args_binding != UINT32_MAX) {
        args_buf = m.Variable(Storage::StorageBuffer, block);
        m.Binding(args_buf, 0, args_binding);
    }

    const Id vertex_index = m.Builtin(Builtin::VertexIndex, m.S32, Storage::Input);
    const Id vec4 = m.Vector(m.F32, 4);
    const Id position = m.Builtin(Builtin::Position, vec4, Storage::Output);
    Id point_out = 0;
    if (corners == 1u) {
        point_out = m.Builtin(Builtin::PointSize, m.F32, Storage::Output);
    }
    m.Require(Capability::ClipDistance);
    const Id clip_dist = m.Builtin(Builtin::ClipDistance, m.Array(m.F32, 1), Storage::Output);

    std::array<Id, 32> generics{};
    auto ensure_generic = [&](uint32_t g) {
        if (!generics[g]) {
            generics[g] = m.Variable(Storage::Output, vec4);
            m.Decorate(generics[g], Decoration::Location, g);
        }
    };
    for (uint32_t attr : mesh.vertex_lines) {
        if (IsGenericAttr(attr)) ensure_generic(GenericIndexOf(attr));
    }

    std::vector<Id> prim_targets(mesh.primitive_lines.size(), 0);
    Id layer_var = 0, viewport_var = 0, prim_id_var = 0;
    for (size_t i = 0; i < mesh.primitive_lines.size(); ++i) {
        const uint32_t attr = mesh.primitive_lines[i];
        if (IsGenericAttr(attr)) {
            ensure_generic(GenericIndexOf(attr));
        } else if (attr == AttrLayer) {
            if (!layer_var) {
                m.Require(Capability::ShaderLayer);
                layer_var = m.Builtin(Builtin::Layer, m.S32, Storage::Output);
            }
            prim_targets[i] = layer_var;
        } else if (attr == AttrViewportIndex) {
            if (!viewport_var) {
                m.Require(Capability::ShaderViewportIndex);
                viewport_var = m.Builtin(Builtin::ViewportIndex, m.S32, Storage::Output);
            }
            prim_targets[i] = viewport_var;
        } else if (attr == AttrPrimitiveId && prim_id_loc != UINT32_MAX) {
            if (!prim_id_var) {
                prim_id_var = m.Variable(Storage::Output, m.U32);
                m.Decorate(prim_id_var, Decoration::Location, prim_id_loc);
            }
            prim_targets[i] = prim_id_var;
        }
    }

    const Id default_vec4 = m.DefaultPosition();
    const Id draw_vertex = m.Cast(m.U32, m.Expr(m.S32, Op::OpLoad, vertex_index));
    const Id slot = m.Binary(Op::OpUDiv, draw_vertex, m.Constant(corners));
    const Id corner = m.Binary(Op::OpUMod, draw_vertex, m.Constant(corners));
    const Id max_prims = m.Constant(std::max(mesh.max_primitives, 1u));
    const Id wg = m.Binary(Op::OpUDiv, slot, max_prims);
    const Id prim = m.Binary(Op::OpUMod, slot, max_prims);
    Id block_base = m.Binary(Op::OpIMul, wg, m.Constant(mesh.block_words));
    if (args_buf) {
        const Id args_base = m.Expr(m.U32, Op::OpLoad,
                                    m.Access(Storage::StorageBuffer, m.U32, args_buf, zero, m.Constant(8u)));
        block_base = m.Binary(Op::OpIAdd, block_base, args_base);
    }
    const uint32_t vlines = uint32_t(mesh.vertex_lines.size());
    const uint32_t plines = uint32_t(mesh.primitive_lines.size());
    const uint32_t vwords = mesh.max_vertices * vlines;
    const Id idx_word = m.Binary(
        Op::OpIAdd, m.Binary(Op::OpIAdd, block_base, m.Constant(vwords)),
        m.Binary(Op::OpIAdd, m.Binary(Op::OpIMul, prim, m.Constant(corners)), corner));
    auto load_out = [&](Id word_idx) {
        return m.Expr(m.U32, Op::OpLoad, m.Access(Storage::StorageBuffer, m.U32, out_buf, zero, word_idx));
    };
    const Id idx = load_out(idx_word);
    const Id unused = m.Compare(Op::OpIEqual, idx, m.Constant(0xFFFFFFFFu));
    const Id two_f = m.Real(2.0f);
    const Id outside = m.Expr(vec4, Op::OpCompositeConstruct, two_f, two_f, zero_f, one_f);

    const Id dead_lbl = m.Fresh(), live_lbl = m.Fresh(), merge_lbl = m.Fresh();
    m.Emit(Op::OpSelectionMerge, merge_lbl, spv::SelectionControlMask::MaskNone);
    m.Emit(Op::OpBranchConditional, unused, dead_lbl, live_lbl);

    // Dead-primitive early-skip: clip pre-raster without touching vertex/primitive SSBO words.
    m.Emit(Op::OpLabel, dead_lbl);
    m.Emit(Op::OpStore, position, outside);
    m.Emit(Op::OpStore, m.Access(Storage::Output, m.F32, clip_dist, zero), m.Real(-1.0f));
    if (point_out) m.Emit(Op::OpStore, point_out, one_f);
    for (uint32_t line = 0; line < plines; ++line) {
        const uint32_t attr = mesh.primitive_lines[line];
        if (!IsGenericAttr(attr) && prim_targets[line]) {
            m.Emit(Op::OpStore, prim_targets[line], (attr == AttrPrimitiveId) ? zero : m.Cast(m.S32, zero));
        }
    }
    m.Emit(Op::OpBranch, merge_lbl);

    // Live-primitive path: load vertex & primitive attributes and emit clip_dist[0] = +1.0.
    m.Emit(Op::OpLabel, live_lbl);
    const Id vertex = m.Ext(m.U32, GLSLstd450UMin, idx, m.Constant(std::max(mesh.max_vertices, 1u) - 1u));
    const Id vertex_base = m.Binary(Op::OpIAdd, block_base, m.Binary(Op::OpIMul, vertex, m.Constant(vlines)));

    m.Emit(Op::OpStore, position, default_vec4);
    if (point_out) {
        m.Emit(Op::OpStore, point_out, m.Real(point_size));
    }
    for (Id g : generics) {
        if (g) m.Emit(Op::OpStore, g, default_vec4);
    }

    Id pos_z = 0, pos_w = 0;
    for (uint32_t line = 0; line < vlines; ++line) {
        const uint32_t attr = mesh.vertex_lines[line];
        const Id val = m.Cast(m.F32, load_out(m.Binary(Op::OpIAdd, vertex_base, m.Constant(line))));
        if (attr >= AttrPositionX && attr <= AttrPositionW) {
            const uint32_t elem = attr - AttrPositionX;
            m.Emit(Op::OpStore, m.Access(Storage::Output, m.F32, position, m.Constant(elem)), val);
            if (elem == 2u) pos_z = val;
            else if (elem == 3u) pos_w = val;
        } else if (IsGenericAttr(attr)) {
            m.Emit(Op::OpStore,
                   m.Access(Storage::Output, m.F32, generics[GenericIndexOf(attr)],
                            m.Constant(GenericElementOf(attr))),
                   val);
        } else if (attr == AttrPointSize && point_out) {
            m.Emit(Op::OpStore, point_out, val);
        }
    }

    const Id prim_base = m.Binary(
        Op::OpIAdd, m.Binary(Op::OpIAdd, block_base, m.Constant(vwords + mesh.max_primitives * corners)),
        m.Binary(Op::OpIMul, prim, m.Constant(plines)));
    for (uint32_t line = 0; line < plines; ++line) {
        const uint32_t attr = mesh.primitive_lines[line];
        const bool is_gen = IsGenericAttr(attr);
        if (!is_gen && !prim_targets[line]) continue;
        const Id word = load_out(m.Binary(Op::OpIAdd, prim_base, m.Constant(line)));
        if (is_gen) {
            m.Emit(Op::OpStore,
                   m.Access(Storage::Output, m.F32, generics[GenericIndexOf(attr)],
                            m.Constant(GenericElementOf(attr))),
                   m.Cast(m.F32, word));
        } else {
            const Id out_val = (attr == AttrPrimitiveId) ? word : m.Cast(m.S32, word);
            m.Emit(Op::OpStore, prim_targets[line], out_val);
        }
    }

    if (convert_depth && pos_z && pos_w) {
        const Id z = m.Binary(Op::OpFMul, m.Binary(Op::OpFAdd, pos_z, pos_w), m.Real(0.5f));
        m.Emit(Op::OpStore, m.Access(Storage::Output, m.F32, position, m.Constant(2u)), z);
    }
    m.Emit(Op::OpStore, m.Access(Storage::Output, m.F32, clip_dist, zero), one_f);
    m.Emit(Op::OpBranch, merge_lbl);

    m.Emit(Op::OpLabel, merge_lbl);
    m.Emit(Op::OpReturn);
    m.Prune();
    return m.Assemble(Model::Vertex);
}

} // namespace

void Translation::Isbe() {
    const auto* mesh = io.link.mesh;
    if (!mesh) { Reject("missing mesh layout"); return; }
    const bool write = ins.Opcode() == 0x927;
    const uint32_t region = ins.U<76, 2>();
    const bool is_32 = ins.Bit<75>();
    const bool output = ins.Bit<79>();
    const bool output_read = !write && output && is_32;
    if ((ins.words[2] & ~0xf800u) != 0u || (region != 0u && region != 3u) ||
        (write != output && !output_read) || (!write && region != 3u) ||
        (!write && ins.D() == 255u)) {
        Reject("stage buffer access mode");
        return;
    }
    if (write && region == 3u && !is_32) {
        Reject("u8 stage buffer attribute write");
        return;
    }
    const Id addr = Plus(Read(ins.A()).id, K(ins.U<40, 24>()));
    auto clamp = [&](Id idx, uint32_t limit) {
        return m.Ext(m.U32, GLSLstd450UMin, idx, K(std::max(limit, 1u) - 1u));
    };
    if (!write) {
        if (!output) {
            if (Stage() == ProgramStage::Task) {
                Dest(StateId(Builtin::WorkgroupId, 0));
                return;
            }
            const Id word_idx = clamp(Shr(addr, K(2)), mesh->payload_words);
            const Id payload_word = m.Expr(m.U32, Op::OpLoad,
                                           m.Access(Storage::Workgroup, m.U32, io.task_payload, word_idx));
            const Id wg = mesh->has_task ? m.Expr(m.U32, Op::OpLoad, io.mesh_group_index)
                                         : StateId(Builtin::WorkgroupId, 0);
            Dest(m.Select(m.Compare(Op::OpIEqual, addr, zero), wg, payload_word));
            return;
        }
        const Id word_idx = Shr(addr, K(2));
        const Id arr = Stage() == ProgramStage::Task ? io.task_payload : io.mesh_attributes;
        const uint32_t lim = Stage() == ProgramStage::Task ? mesh->payload_words : mesh->attribute_words;
        Dest(m.Expr(m.U32, Op::OpLoad, m.Access(Storage::Workgroup, m.U32, arr, clamp(word_idx, lim))));
        return;
    }
    const Id val = Read(ins.B()).id;
    Id merge = 0;
    if (guard != m.True) {
        const Id take = m.Fresh();
        merge = m.Fresh();
        m.Emit(Op::OpSelectionMerge, merge, spv::SelectionControlMask::MaskNone);
        m.Emit(Op::OpBranchConditional, guard, take, merge);
        m.Emit(Op::OpLabel, take);
    }
    if (region == 3u) {
        const Id word_idx = Shr(addr, K(2));
        const Id arr = Stage() == ProgramStage::Task ? io.task_payload : io.mesh_attributes;
        const uint32_t lim = Stage() == ProgramStage::Task ? mesh->payload_words : mesh->attribute_words;
        m.Emit(Op::OpStore, m.Access(Storage::Workgroup, m.U32, arr, clamp(word_idx, lim)), val);
    } else if (is_32) {
        // SM86 ISBEWR.O.32 writes 4 descending big-endian bytes ending at `addr`:
        // addr == 3 stores mesh_primitive_count; addr >= 4 writes bytes [addr-3 .. addr]
        // with val[31:24] at addr-3 .. val[7:0] at addr into LDS-compacted little-endian mesh_map.
        const uint32_t map_words = (std::max(mesh->map_bytes, 1u) + 3u) / 4u;
        auto emit_aligned_map32 = [&](Id a) {
            const Id b0 = Shl(And(val, K(0xffu)), K(24));
            const Id b1 = Shl(And(val, K(0xff00u)), K(8));
            const Id b2 = And(Shr(val, K(8)), K(0xff00u));
            const Id b3 = Shr(val, K(24));
            const Id swapped = Or(Or(b0, b1), Or(b2, b3));
            const Id word_idx = clamp(Shr(a, K(2)), map_words);
            m.Emit(Op::OpStore, m.Access(Storage::Workgroup, m.U32, io.mesh_map, word_idx), swapped);
        };
        auto emit_unaligned_map32 = [&](Id a) {
            const Id base = Minus(m.Ext(m.U32, GLSLstd450UMax, a, K(3u)), K(3u));
            for (uint32_t k = 0u; k < 4u; ++k) {
                const Id byte_idx = clamp(Plus(base, K(k)), mesh->map_bytes);
                const Id word_idx = Shr(byte_idx, K(2));
                const Id shift = Shl(And(byte_idx, K(3u)), K(3));
                const Id ptr = m.Access(Storage::Workgroup, m.U32, io.mesh_map, word_idx);
                const Id lane = And(Shr(val, K(24u - 8u * k)), K(0xffu));
                m.Effect(m.U32, Op::OpAtomicAnd, ptr, K(2), zero, Not(Shl(K(0xffu), shift)));
                m.Effect(m.U32, Op::OpAtomicOr, ptr, K(2), zero, Shl(lane, shift));
            }
        };
        if (m.Known(addr)) {
            const uint32_t a_imm = m.Bits(addr);
            if (a_imm == 3u) {
                m.Emit(Op::OpStore, io.mesh_primitive_count, val);
            } else if (a_imm >= 4u && (a_imm & 3u) == 3u) {
                emit_aligned_map32(addr);
            } else if (a_imm >= 4u) {
                emit_unaligned_map32(addr);
            }
        } else {
            const Id is_cnt = m.Compare(Op::OpIEqual, addr, K(3u));
            const Id cnt_lbl = m.Fresh(), map_lbl = m.Fresh(), done_lbl = m.Fresh();
            m.Emit(Op::OpSelectionMerge, done_lbl, spv::SelectionControlMask::MaskNone);
            m.Emit(Op::OpBranchConditional, is_cnt, cnt_lbl, map_lbl);
            m.Emit(Op::OpLabel, cnt_lbl);
            m.Emit(Op::OpStore, io.mesh_primitive_count, val);
            m.Emit(Op::OpBranch, done_lbl);
            m.Emit(Op::OpLabel, map_lbl);
            const Id is_aligned = m.Compare(Op::OpIEqual, And(addr, K(3u)), K(3u));
            const Id fast_lbl = m.Fresh(), slow_lbl = m.Fresh(), map_done = m.Fresh();
            m.Emit(Op::OpSelectionMerge, map_done, spv::SelectionControlMask::MaskNone);
            m.Emit(Op::OpBranchConditional, is_aligned, fast_lbl, slow_lbl);
            m.Emit(Op::OpLabel, fast_lbl);
            emit_aligned_map32(addr);
            m.Emit(Op::OpBranch, map_done);
            m.Emit(Op::OpLabel, slow_lbl);
            emit_unaligned_map32(addr);
            m.Emit(Op::OpBranch, map_done);
            m.Emit(Op::OpLabel, map_done);
            m.Emit(Op::OpBranch, done_lbl);
            m.Emit(Op::OpLabel, done_lbl);
        }
    } else {
        // 4x LDS-compacted byte index map (4 bytes per u32): disjoint 8-bit lane atomics commute.
        const Id byte_idx = clamp(addr, mesh->map_bytes);
        const Id word_idx = Shr(byte_idx, K(2));
        const Id shift = Shl(And(byte_idx, K(3u)), K(3));
        const Id ptr = m.Access(Storage::Workgroup, m.U32, io.mesh_map, word_idx);
        m.Effect(m.U32, Op::OpAtomicAnd, ptr, K(2), zero, Not(Shl(K(0xffu), shift)));
        m.Effect(m.U32, Op::OpAtomicOr, ptr, K(2), zero, Shl(And(val, K(0xffu)), shift));
    }
    if (merge) {
        m.Emit(Op::OpBranch, merge);
        m.Emit(Op::OpLabel, merge);
    }
}

void Translation::MeshPrologue() {
    const auto& mesh = *io.link.mesh;
    if (Stage() == ProgramStage::Task) {
        m.Emit(Op::OpStore, m.Access(Storage::Workgroup, m.U32, io.task_payload, one), zero);
        m.Emit(Op::OpControlBarrier, K(2), K(2), K(0x108));
        return;
    }
    m.Emit(Op::OpStore, io.mesh_primitive_count, zero);
    const Id invocation = StateId(Builtin::LocalInvocationId, 0);
    const uint32_t step = std::max(mesh.threads, 1u);
    auto for_each = [&](uint32_t count, auto&& write_fn) {
        for (uint32_t first = 0; first < count; first += step) {
            const Id idx = Plus(invocation, K(first));
            if (first + step > count) {
                const Id cond = m.Compare(Op::OpULessThan, idx, K(count));
                const Id then_lbl = m.Fresh(), merge_lbl = m.Fresh();
                m.Emit(Op::OpSelectionMerge, merge_lbl, spv::SelectionControlMask::MaskNone);
                m.Emit(Op::OpBranchConditional, cond, then_lbl, merge_lbl);
                m.Emit(Op::OpLabel, then_lbl);
                write_fn(idx);
                m.Emit(Op::OpBranch, merge_lbl);
                m.Emit(Op::OpLabel, merge_lbl);
            } else {
                write_fn(idx);
            }
        }
    };

    Id task_block = zero;
    const uint32_t stride = std::max(mesh.payload_stride, 1u);
    if (mesh.has_task) {
        const Id global = StateId(Builtin::WorkgroupId, 0);
        const Id tasks = m.Expr(m.U32, Op::OpLoad,
                                m.Access(Storage::StorageBuffer, m.U32, io.mesh_args_buf, zero, K(9)));
        const Id last_task = Minus(m.Ext(m.U32, GLSLstd450UMax, tasks, one), one);
        const Id pre = m.current, hdr = m.Fresh(), body = m.Fresh(), latch = m.Fresh(), end = m.Fresh();
        m.Emit(Op::OpBranch, hdr);
        m.Emit(Op::OpLabel, hdr);
        const Id task = m.LoopPhi(m.U32, zero, pre, zero, latch);
        const Id rem = m.LoopPhi(m.U32, tasks, pre, zero, latch);
        const Id more = m.Compare(Op::OpUGreaterThan, rem, one);
        m.Emit(Op::OpLoopMerge, end, latch, spv::LoopControlMask::MaskNone);
        m.Emit(Op::OpBranchConditional, more, body, end);
        m.Emit(Op::OpLabel, body);
        const Id half = Shr(rem, one);
        const Id room = Minus(last_task, task);
        const Id mid = Plus(task, m.Ext(m.U32, GLSLstd450UMin, half, room));
        const Id first_g = m.Expr(m.U32, Op::OpLoad,
                                  m.Access(Storage::StorageBuffer, m.U32, io.mesh_offsets_buf, zero, mid));
        const Id next_task = m.Select(m.Compare(Op::OpULessThanEqual, first_g, global), mid, task);
        const Id next_rem = Minus(rem, half);
        m.ClosePhi(task, next_task);
        m.ClosePhi(rem, next_rem);
        m.Emit(Op::OpBranch, latch);
        m.Emit(Op::OpLabel, latch);
        m.Emit(Op::OpBranch, hdr);
        m.Emit(Op::OpLabel, end);

        const Id first_group = m.Expr(m.U32, Op::OpLoad,
                                      m.Access(Storage::StorageBuffer, m.U32, io.mesh_offsets_buf, zero, task));
        m.Emit(Op::OpStore, io.mesh_group_index, Minus(global, first_group));
        task_block = Times(task, K(stride));
    }

    for_each(mesh.payload_words, [&](Id word) {
        Id value = zero;
        if (mesh.has_task) {
            const Id clamped = m.Ext(m.U32, GLSLstd450UMin, word, K(stride - 1u));
            const Id loaded = m.Expr(m.U32, Op::OpLoad,
                                     m.Access(Storage::StorageBuffer, m.U32, io.task_payload_buf, zero,
                                              Plus(task_block, clamped)));
            value = m.Select(m.Compare(Op::OpULessThan, word, K(stride)), loaded, zero);
        }
        m.Emit(Op::OpStore, m.Access(Storage::Workgroup, m.U32, io.task_payload, word), value);
    });

    const uint32_t vlines = uint32_t(mesh.vertex_lines.size());
    const Id nan = K(0x7fc00000u);
    for (uint32_t line = 0; line < vlines; ++line) {
        const uint32_t attr = mesh.vertex_lines[line];
        if (attr < AttrPositionX || attr > AttrPositionW) continue;
        for_each(mesh.max_vertices, [&](Id vertex) {
            const Id group = Shr(vertex, K(5));
            const Id slot = And(vertex, K(31u));
            const Id index = Plus(Times(group, K(vlines * 32u)), Plus(slot, K(line * 32u)));
            m.Emit(Op::OpStore, m.Access(Storage::Workgroup, m.U32, io.mesh_attributes, index), nan);
        });
    }
    m.Emit(Op::OpControlBarrier, K(2), K(2), K(0x108));
}

void Translation::TaskEpilogue() {
    const auto& mesh = *io.link.mesh;
    m.Emit(Op::OpControlBarrier, K(2), K(2), K(0x108));
    const uint32_t stride = std::max(mesh.payload_stride, 2u);
    const uint32_t words = std::min(mesh.payload_words, stride);
    const Id block = Times(StateId(Builtin::WorkgroupId, 0), K(stride));
    const Id invocation = StateId(Builtin::LocalInvocationId, 0);
    const uint32_t threads = std::max(mesh.threads, 1u);
    for (uint32_t first = 0; first < words; first += threads) {
        const Id word = Plus(invocation, K(first));
        auto copy = [&] {
            const Id v = m.Expr(m.U32, Op::OpLoad,
                                m.Access(Storage::Workgroup, m.U32, io.task_payload, word));
            m.Emit(Op::OpStore,
                   m.Access(Storage::StorageBuffer, m.U32, io.task_payload_buf, zero, Plus(block, word)),
                   v);
        };
        if (first + threads > words) {
            const Id cond = m.Compare(Op::OpULessThan, word, K(words));
            const Id then_lbl = m.Fresh(), merge_lbl = m.Fresh();
            m.Emit(Op::OpSelectionMerge, merge_lbl, spv::SelectionControlMask::MaskNone);
            m.Emit(Op::OpBranchConditional, cond, then_lbl, merge_lbl);
            m.Emit(Op::OpLabel, then_lbl);
            copy();
            m.Emit(Op::OpBranch, merge_lbl);
            m.Emit(Op::OpLabel, merge_lbl);
        } else {
            copy();
        }
    }
}

void Translation::MeshEpilogue() {
    const auto& mesh = *io.link.mesh;
    m.Emit(Op::OpControlBarrier, K(2), K(2), K(0x108));
    const uint32_t vlines = uint32_t(mesh.vertex_lines.size());
    const uint32_t vwords = mesh.max_vertices * vlines;
    const Id workgroup = StateId(Builtin::WorkgroupId, 0);
    Id block = Times(workgroup, K(mesh.block_words));
    if (mesh.has_task) {
        const Id args_base = m.Expr(m.U32, Op::OpLoad,
                                    m.Access(Storage::StorageBuffer, m.U32, io.mesh_args_buf, zero, K(8)));
        block = Plus(block, args_base);
    }
    const Id count = m.Ext(m.U32, GLSLstd450UMin, m.Expr(m.U32, Op::OpLoad, io.mesh_primitive_count),
                           K(mesh.max_primitives));
    const Id invocation = StateId(Builtin::LocalInvocationId, 0);
    const uint32_t threads = std::max(mesh.threads, 1u);

    auto for_each = [&](uint32_t total, auto&& fn) {
        for (uint32_t first = 0; first < total; first += threads) {
            const Id idx = Plus(invocation, K(first));
            if (first + threads > total) {
                const Id cond = m.Compare(Op::OpULessThan, idx, K(total));
                const Id then_lbl = m.Fresh(), merge_lbl = m.Fresh();
                m.Emit(Op::OpSelectionMerge, merge_lbl, spv::SelectionControlMask::MaskNone);
                m.Emit(Op::OpBranchConditional, cond, then_lbl, merge_lbl);
                m.Emit(Op::OpLabel, then_lbl);
                fn(idx);
                m.Emit(Op::OpBranch, merge_lbl);
                m.Emit(Op::OpLabel, merge_lbl);
            } else {
                fn(idx);
            }
        }
    };

    // Skip the entire vertex attribute LDS->VRAM copy when the meshlet emitted 0 primitives.
    {
        const Id has_prims = m.Compare(Op::OpINotEqual, count, zero);
        const Id vtx_then = m.Fresh(), vtx_merge = m.Fresh();
        m.Emit(Op::OpSelectionMerge, vtx_merge, spv::SelectionControlMask::MaskNone);
        m.Emit(Op::OpBranchConditional, has_prims, vtx_then, vtx_merge);
        m.Emit(Op::OpLabel, vtx_then);
        for_each(mesh.max_vertices, [&](Id vertex) {
            const Id group = Shr(vertex, K(5));
            const Id slot = And(vertex, K(31u));
            const Id src = Plus(Times(group, K(vlines * 32u)), slot);
            const Id dst = Plus(block, Times(vertex, K(vlines)));
            for (uint32_t line = 0; line < vlines; ++line) {
                const Id word = m.Expr(m.U32, Op::OpLoad,
                                       m.Access(Storage::Workgroup, m.U32, io.mesh_attributes,
                                                Plus(src, K(line * 32u))));
                m.Emit(Op::OpStore,
                       m.Access(Storage::StorageBuffer, m.U32, io.mesh_output_buf, zero, Plus(dst, K(line))),
                       word);
            }
        });
        m.Emit(Op::OpBranch, vtx_merge);
        m.Emit(Op::OpLabel, vtx_merge);
    }

    const uint32_t corners = mesh.topology == 0u ? 1u : mesh.topology == 1u ? 2u : 3u;
    const uint32_t plines = uint32_t(mesh.primitive_lines.size());
    const Id unused_vtx = K(0xFFFFFFFFu);
    const Id max_vtx = K(mesh.max_vertices);
    const Id index_base = Plus(block, K(vwords));
    const Id prim_line_base = Plus(index_base, K(mesh.max_primitives * corners));
    for_each(mesh.max_primitives, [&](Id primitive) {
        Id used = m.Compare(Op::OpULessThan, primitive, count);
        const Id offset = Times(primitive, K(corners));
        const Id byte = Plus(offset, K(4));
        const Id dst = Plus(index_base, offset);
        std::array<Id, 3> indices{};
        for (uint32_t elem = 0; elem < corners; ++elem) {
            const Id map_idx = m.Ext(m.U32, GLSLstd450UMin, Plus(byte, K(elem)),
                                     K(std::max(mesh.map_bytes, 1u) - 1u));
            const Id map_word = m.Expr(m.U32, Op::OpLoad,
                                       m.Access(Storage::Workgroup, m.U32, io.mesh_map, Shr(map_idx, K(2))));
            indices[elem] = And(Shr(map_word, Shl(And(map_idx, K(3u)), K(3))), K(0xffu));
            used = Combine(used, 0, m.Compare(Op::OpULessThan, indices[elem], max_vtx));
        }
        for (uint32_t elem = 0; elem < corners; ++elem) {
            m.Emit(Op::OpStore,
                   m.Access(Storage::StorageBuffer, m.U32, io.mesh_output_buf, zero, Plus(dst, K(elem))),
                   m.Select(used, indices[elem], unused_vtx));
        }
        if (plines == 0u) return;
        const Id pl_then = m.Fresh(), pl_merge = m.Fresh();
        m.Emit(Op::OpSelectionMerge, pl_merge, spv::SelectionControlMask::MaskNone);
        m.Emit(Op::OpBranchConditional, used, pl_then, pl_merge);
        m.Emit(Op::OpLabel, pl_then);
        const Id group = Shr(primitive, K(5));
        const Id slot = And(primitive, K(31u));
        const Id src = Plus(Times(group, K(plines * 32u)), Plus(slot, K(mesh.primitive_base)));
        const Id ldst = Plus(prim_line_base, Times(primitive, K(plines)));
        for (uint32_t line = 0; line < plines; ++line) {
            const Id word = m.Expr(m.U32, Op::OpLoad,
                                   m.Access(Storage::Workgroup, m.U32, io.mesh_attributes,
                                            Plus(src, K(line * 32u))));
            m.Emit(Op::OpStore,
                   m.Access(Storage::StorageBuffer, m.U32, io.mesh_output_buf, zero, Plus(ldst, K(line))),
                   word);
        }
        m.Emit(Op::OpBranch, pl_merge);
        m.Emit(Op::OpLabel, pl_merge);
    });
}

Switch2SpirvOutput Translation::TranslateMesh(const StageLink& link) {
    auto view = input_.program;
    if (!view.Valid() || view.isa != ProgramIsa::Sm86 || view.size % 16 ||
        !input_.abi.Compatible() || !link.mesh ||
        (Stage() != ProgramStage::Task && Stage() != ProgramStage::Mesh)) {
        Reject("mesh stage or layout");
        return std::move(out);
    }
    io.link = link;
    const auto& mesh = *link.mesh;
    std::memcpy(io.header.data(), view.bytes, view.HeaderSize());
    view.bytes += view.HeaderSize();
    view.size -= view.HeaderSize();

    m.Execution(Mode::LocalSize, std::max(mesh.threads, 1u), 1u, 1u);

    const Id ssbo_block = m.Buffer(m.U32, 0, 4);
    if (Stage() == ProgramStage::Task) {
        io.task_payload = m.Variable(Storage::Workgroup, m.Array(m.U32, std::max(mesh.payload_words, 1u)));
        io.task_payload_buf = m.Variable(Storage::StorageBuffer, ssbo_block);
    } else {
        io.task_payload = m.Variable(Storage::Workgroup, m.Array(m.U32, std::max(mesh.payload_words, 1u)));
        io.mesh_attributes = m.Variable(Storage::Workgroup, m.Array(m.U32, std::max(mesh.attribute_words, 1u)));
        const uint32_t map_words = (std::max(mesh.map_bytes, 1u) + 3u) / 4u;
        io.mesh_map = m.Variable(Storage::Workgroup, m.Array(m.U32, map_words));
        io.mesh_primitive_count = m.Variable(Storage::Workgroup, m.U32);
        io.mesh_output_buf = m.Variable(Storage::StorageBuffer, ssbo_block);
        if (mesh.has_task) {
            io.task_payload_buf = m.Variable(Storage::StorageBuffer, ssbo_block);
            io.mesh_offsets_buf = m.Variable(Storage::StorageBuffer, ssbo_block);
            io.mesh_args_buf = m.Variable(Storage::StorageBuffer, ssbo_block);
            io.mesh_group_index = m.Variable(Storage::Private, m.U32);
        }
    }

    const Fetch fetch(view);
    const uint32_t end = Word(std::min<size_t>(view.size, 1u << 20));
    Plan(fetch, end);
    if (Failed()) return std::move(out);

    uint32_t exit_count = 0;
    bool conditional_exit = false;
    for (uint32_t p = 0; p < function_limit; p += 16) {
        Instruction op;
        if (!fetch.Get(p, op)) break;
        if (op.Opcode() == 0x94d) {
            ++exit_count;
            if (!op.BranchAlways() || p + 16 != function_limit) conditional_exit = true;
        }
    }
    io.split_epilogue = (exit_count != 1u || conditional_exit);

    MeshPrologue();
    Region(fetch, 0, function_limit, 0);
    if (!Failed() && !terminated) Reject("incomplete mesh control flow");

    Id epilogue_fn = 0;
    if (!Failed() && io.split_epilogue) {
        m.EnterHelperFunction();
        builtin_loads_.fill(0);
        uniform_words = {};
        warp_ballot_label_ = 0;
        m.Emit(Op::OpFunctionEnd);
        epilogue_fn = m.Fresh();
        m.Emit(Op::OpFunction, m.Void, epilogue_fn, 0, 0u);
        m.Emit(Op::OpLabel, m.Fresh());
        guard = m.True;
        if (Stage() == ProgramStage::Task) TaskEpilogue();
        else MeshEpilogue();
        m.Emit(Op::OpReturn);
    }
    if (!Failed()) {
        for (unsigned i = 0; i < 4; ++i) if (matrix_kernels[i]) MatrixFunction((i & 1u) != 0u, (i & 2u) != 0u);
        FinishResources();
    }
    if (!Failed()) {
        if (Stage() == ProgramStage::Task) {
            const uint32_t payload_b = link.split_descriptor_sets
                                           ? Word(out.bindings.size())
                                           : (link.output_binding + 1u);
            m.Binding(io.task_payload_buf, 0, payload_b);
        } else {
            const uint32_t base_b = link.split_descriptor_sets
                                        ? Word(out.bindings.size())
                                        : link.output_binding;
            m.Binding(io.mesh_output_buf, 0, base_b + 0u);
            if (mesh.has_task) {
                m.Binding(io.task_payload_buf, 0, base_b + 1u);
                m.Binding(io.mesh_offsets_buf, 0, base_b + 2u);
                m.Binding(io.mesh_args_buf, 0, base_b + 3u);
            }
        }
        out.spirv = m.Assemble(Model::GLCompute);
        if (io.split_epilogue) WrapEntryPointWithEpilogue(out.spirv, m.Main, epilogue_fn, m.Void);
        out.ok = true;
    }
    return std::move(out);
}

Switch2MeshSpirvBundle LinkMesh(const ProgramView& task, const ProgramView& mesh,
                                const ProgramView& fragment, const ShaderEnvContext& env) {
    Switch2MeshSpirvBundle bundle{};
    bundle.f2i_nan_indefinite = env.f2i_nan_indefinite;
    const bool has_task = task.bytes != nullptr;
    bundle.has_task = has_task;

    if ((has_task && !task.Valid()) || !mesh.Valid() || !fragment.Valid()) {
        std::snprintf(bundle.error, sizeof(bundle.error), "native: incomplete mesh stages");
        return bundle;
    }

    const uint32_t reg_a = env.mesh_regs[0], reg_b = env.mesh_regs[1], reg_init = env.mesh_regs[2];
    const uint32_t lines = std::max((reg_init >> 12) & 0x1ffu, (reg_init >> 22) & 0x1ffu);
    const uint32_t payload_words = has_task ? (std::max(lines, 1u) * 32u) : 1u;
    const uint32_t payload_stride = std::max(payload_words, 2u);

    MeshStageInfo mesh_info{};
    mesh_info.has_task = has_task;
    mesh_info.topology = reg_a & 0xfu;
    mesh_info.max_vertices = (reg_a >> 4) & 0x1ffu;
    mesh_info.max_primitives = (reg_a >> 13) & 0x3ffu;
    mesh_info.payload_words = payload_words;
    mesh_info.payload_stride = payload_stride;

    if (!ParseMeshLines(mesh.bytes, mesh_info.vertex_lines, bundle.error, sizeof(bundle.error)) ||
        !ParseMeshLines(env.mesh_prim_hdr_ptr, mesh_info.primitive_lines, bundle.error, sizeof(bundle.error))) {
        return bundle;
    }
    if ((mesh_info.topology != 0u && mesh_info.topology != 1u && mesh_info.topology != 4u) ||
        mesh_info.vertex_lines.empty() || mesh_info.max_vertices == 0u || mesh_info.max_primitives == 0u) {
        std::snprintf(bundle.error, sizeof(bundle.error), "ineligible mesh topo=%u v=%u p=%u vl=%zu",
                      mesh_info.topology, mesh_info.max_vertices, mesh_info.max_primitives,
                      mesh_info.vertex_lines.size());
        return bundle;
    }

    const uint32_t corners = mesh_info.topology == 0u ? 1u : mesh_info.topology == 1u ? 2u : 3u;
    const uint32_t vlines = uint32_t(mesh_info.vertex_lines.size());
    const uint32_t plines = uint32_t(mesh_info.primitive_lines.size());
    mesh_info.block_words = mesh_info.max_vertices * vlines + mesh_info.max_primitives * (corners + plines);
    mesh_info.primitive_base = ((mesh_info.max_vertices + 31u) / 32u) * vlines * 32u;
    mesh_info.attribute_words = std::max(
        mesh_info.primitive_base + ((mesh_info.max_primitives + 31u) / 32u) * plines * 32u, 1u);
    mesh_info.map_bytes = 4u + corners * mesh_info.max_primitives;

    const bool split_sets = env.split_descriptor_sets;
    bundle.split_descriptor_sets = split_sets;

    uint32_t cur_binding = 0;
    uint32_t table_offset = 0;
    auto append_stage_bindings = [&](const Switch2SpirvOutput& st_out) {
        const uint32_t hp_base = uint32_t(bundle.handle_programs.size());
        for (auto b : st_out.bindings) {
            if (b.handle_program != UINT32_MAX) b.handle_program += hp_base;
            if (IsBindlessCbufTableBinding(b)) ++table_offset;
            bundle.bindings.push_back(b);
        }
        bundle.handle_programs.insert(bundle.handle_programs.end(),
                                      st_out.handle_programs.begin(), st_out.handle_programs.end());
    };

    if (has_task) {
        MeshStageInfo task_info = mesh_info;
        task_info.threads = std::max(reg_init & 0x3fu, 1u);
        StageLink tlink{};
        tlink.first_binding = 0;
        tlink.set = 0;
        tlink.table_offset = table_offset;
        tlink.mesh = &task_info;
        tlink.output_binding = kPlaceholderOutputBinding;
        tlink.split_descriptor_sets = split_sets;
        auto tout = Translation({task, env.abi, &env}).TranslateMesh(tlink);
        if (!tout.ok) {
            std::snprintf(bundle.error, sizeof(bundle.error), "TASK: %.110s", tout.error);
            return bundle;
        }
        bundle.task_cs_spirv = std::move(tout.spirv);
        bundle.dist_cs_spirv.assign(std::begin(kMeshDistAtomicSpv), std::end(kMeshDistAtomicSpv));
        std::copy_n(tout.cbuf_used_sizes, 18, bundle.cbuf_sizes[0]);
        bundle.uses_render_area |= tout.uses_render_area;
        bundle.uses_rescaling |= tout.uses_rescaling;
        bundle.uses_bindless_tic_heap |= tout.uses_bindless_tic_heap;
        if (!split_sets) cur_binding += uint32_t(tout.bindings.size());
        append_stage_bindings(tout);
    }

    const uint32_t mesh_cbuf_st = has_task ? 2u : 0u;
    {
        mesh_info.threads = std::max((reg_b >> 20) & 0x3fu, 1u);
        StageLink mlink{};
        mlink.first_binding = split_sets ? 0u : cur_binding;
        mlink.set = 0;
        mlink.table_offset = table_offset;
        mlink.mesh = &mesh_info;
        mlink.output_binding = kPlaceholderOutputBinding;
        mlink.split_descriptor_sets = split_sets;
        auto mout = Translation({mesh, env.abi, &env}).TranslateMesh(mlink);
        if (!mout.ok) {
            std::snprintf(bundle.error, sizeof(bundle.error), "MESH: %.110s", mout.error);
            return bundle;
        }
        bundle.mesh_cs_spirv = std::move(mout.spirv);
        std::copy_n(mout.cbuf_used_sizes, 18, bundle.cbuf_sizes[mesh_cbuf_st]);
        bundle.uses_render_area |= mout.uses_render_area;
        bundle.uses_rescaling |= mout.uses_rescaling;
        bundle.uses_bindless_tic_heap |= mout.uses_bindless_tic_heap;
        if (split_sets) bundle.output_binding = uint32_t(mout.bindings.size());
        else cur_binding += uint32_t(mout.bindings.size());
        append_stage_bindings(mout);
    }

    ExportMap producer{};
    ExportMap flat_mask{};
    std::array<bool, 32> used_generics{};
    bool writes_prim_id = false;
    for (uint32_t attr : mesh_info.vertex_lines) {
        if (IsGenericAttr(attr)) {
            const uint32_t slot = attr - AttrGeneric0X;
            producer[slot / 32u] |= 1u << (slot % 32u);
            used_generics[GenericIndexOf(attr)] = true;
        }
    }
    for (uint32_t attr : mesh_info.primitive_lines) {
        if (IsGenericAttr(attr)) {
            const uint32_t slot = attr - AttrGeneric0X;
            producer[slot / 32u] |= 1u << (slot % 32u);
            flat_mask[slot / 32u] |= 1u << (slot % 32u);
            used_generics[GenericIndexOf(attr)] = true;
        } else if (attr == AttrPrimitiveId) {
            writes_prim_id = true;
        }
    }

    uint32_t prim_id_loc = UINT32_MAX;
    const bool fs_loads_pid = (fragment.bytes[23] & 1u) != 0u;
    if (writes_prim_id && fs_loads_pid) {
        uint32_t fs_imap[8]{};
        std::memcpy(fs_imap, fragment.bytes + 24, sizeof(fs_imap));
        for (uint32_t idx = 0; idx < 32u; ++idx) {
            const bool fs_reads_idx = ((fs_imap[idx / 4u] >> ((idx % 4u) * 8u)) & 0xFFu) != 0u;
            if (!used_generics[idx] && !fs_reads_idx) {
                prim_id_loc = idx;
                break;
            }
        }
    }

    {
        StageLink flink{};
        flink.producer = &producer;
        flink.flat_mask = flat_mask;
        flink.primitive_id_location = prim_id_loc;
        flink.first_binding = split_sets ? 0u : cur_binding;
        flink.set = split_sets ? 1u : 0u;
        flink.table_offset = table_offset;
        flink.raster_source = false;
        flink.has_fragment = true;
        std::memcpy(flink.interpolation.data(), fragment.bytes + 24, 32);
        std::memcpy(&bundle.frag_color_mask, fragment.bytes + 72, 4);
        auto fout = CompileStage({fragment, env.abi, &env}, flink);
        if (!fout.ok) {
            std::snprintf(bundle.error, sizeof(bundle.error), "FS: %.110s", fout.error);
            return bundle;
        }
        bundle.fs_spirv = std::move(fout.spirv);
        std::copy_n(fout.cbuf_used_sizes, 18, bundle.cbuf_sizes[1]);
        bundle.uses_render_area |= fout.uses_render_area;
        bundle.uses_rescaling |= fout.uses_rescaling;
        bundle.uses_bindless_tic_heap |= fout.uses_bindless_tic_heap;
        if (!split_sets) cur_binding += uint32_t(fout.bindings.size());
        append_stage_bindings(fout);
    }

    if (!split_sets) {
        bundle.output_binding = cur_binding;
        if (has_task) PatchPlaceholderBindings(bundle.task_cs_spirv, bundle.output_binding);
        PatchPlaceholderBindings(bundle.mesh_cs_spirv, bundle.output_binding);
    }

    const uint32_t vs_out_binding = split_sets ? 0u : bundle.output_binding;
    const uint32_t vs_args_binding = has_task ? (split_sets ? 1u : bundle.output_binding + 3u) : UINT32_MAX;
    const float point_size = env.point_size > 0.0f ? env.point_size : 1.0f;
    bundle.emul_vs_spirv = EmitMeshEmulationVertex(
        mesh_info, vs_out_binding, vs_args_binding, !env.depth_zero_to_one, point_size, prim_id_loc);

    bundle.block_words = mesh_info.block_words;
    bundle.max_primitives = mesh_info.max_primitives;
    bundle.primitive_vertices = corners;
    bundle.topology = mesh_info.topology;
    bundle.payload_stride = has_task ? payload_stride : 2u;
    bundle.ok = !bundle.mesh_cs_spirv.empty() && !bundle.emul_vs_spirv.empty() && !bundle.fs_spirv.empty() &&
                (!has_task || (!bundle.task_cs_spirv.empty() && !bundle.dist_cs_spirv.empty()));
    return bundle;
}

} // namespace mariachii::shader::native
