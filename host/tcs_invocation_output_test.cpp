// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

// Regression test verifying that per-vertex TCS output stores (AST without .P)
// index output arrays by BuiltIn InvocationId rather than the instruction's
// vertex operand (which NVIDIA hardware encodes as RZ=0), while preserving
// explicit vertex indexing (with bounds clamping) for TCS output reads (ALD.O).

#include "shader/native/encoding.h"
#include "shader/native/graphics.h"

#include <spirv-tools/libspirv.hpp>
#include <spirv/unified1/spirv.hpp11>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

using mariachii::shader::CompileInput;
using mariachii::shader::ProgramIsa;
using mariachii::shader::ProgramStage;
using mariachii::shader::ProgramView;
using mariachii::shader::ShaderEnvContext;
using mariachii::shader::native::CompileStage;
using mariachii::shader::native::GraphicsSources;
using mariachii::shader::native::Instruction;
using mariachii::shader::native::LinkGraphics;
using mariachii::shader::native::StageLink;

namespace {

bool ValidateSpirv(const std::vector<uint32_t>& words, std::string* err_out) {
    spvtools::SpirvTools tools(SPV_ENV_VULKAN_1_3);
    std::string err;
    tools.SetMessageConsumer([&](spv_message_level_t, const char*, const spv_position_t&, const char* msg) {
        if (!err.empty()) err += '\n';
        err += msg;
    });
    const bool ok = tools.Validate(words);
    if (err_out) *err_out = err;
    return ok;
}

struct TcsSpirvAudit {
    uint32_t invocation_id_var = 0;
    std::unordered_set<uint32_t> invocation_id_loads;
    std::unordered_set<uint32_t> output_per_vertex_vars;
    std::unordered_set<uint32_t> output_patch_vars;
    uint32_t per_vertex_stores_using_inv_id = 0;
    uint32_t per_vertex_stores_not_using_inv_id = 0;
    uint32_t per_vertex_output_loads = 0;
    uint32_t per_vertex_output_loads_not_inv_id = 0;
    uint32_t patch_stores = 0;
};

bool AuditTcsSpirv(const std::vector<uint32_t>& spv, TcsSpirvAudit* out) {
    if (spv.size() < 5u || spv[0] != spv::MagicNumber) return false;
    TcsSpirvAudit a{};
    std::unordered_set<uint32_t> patch_decorated;
    std::unordered_map<uint32_t, uint32_t> builtin_decorated;
    std::unordered_map<uint32_t, std::pair<uint32_t, uint32_t>> access_chain_base_idx0;

    // Pass 1: collect decorations and Output variables.
    for (size_t i = 5u; i < spv.size();) {
        const uint32_t wc = spv[i] >> 16;
        const uint32_t op = spv[i] & 0xFFFFu;
        if (wc == 0u || i + wc > spv.size()) return false;
        if (op == uint32_t(spv::Op::OpDecorate) && wc >= 3u) {
            const uint32_t target = spv[i + 1u];
            const uint32_t dec = spv[i + 2u];
            if (dec == uint32_t(spv::Decoration::Patch)) {
                patch_decorated.insert(target);
            } else if (dec == uint32_t(spv::Decoration::BuiltIn) && wc >= 4u) {
                builtin_decorated[target] = spv[i + 3u];
                if (spv[i + 3u] == uint32_t(spv::BuiltIn::InvocationId)) {
                    a.invocation_id_var = target;
                }
            }
        }
        i += wc;
    }

    for (size_t i = 5u; i < spv.size();) {
        const uint32_t wc = spv[i] >> 16;
        const uint32_t op = spv[i] & 0xFFFFu;
        if (op == uint32_t(spv::Op::OpVariable) && wc >= 4u) {
            const uint32_t id = spv[i + 2u];
            const uint32_t sc = spv[i + 3u];
            if (sc == uint32_t(spv::StorageClass::Output)) {
                if (patch_decorated.count(id)) a.output_patch_vars.insert(id);
                else a.output_per_vertex_vars.insert(id);
            }
        }
        i += wc;
    }

    // Pass 2: track InvocationId loads, AccessChains, Stores, and Loads from per-vertex Output vars.
    for (size_t i = 5u; i < spv.size();) {
        const uint32_t wc = spv[i] >> 16;
        const uint32_t op = spv[i] & 0xFFFFu;
        if (op == uint32_t(spv::Op::OpLoad) && wc >= 4u) {
            const uint32_t res = spv[i + 2u];
            const uint32_t ptr = spv[i + 3u];
            if (a.invocation_id_var != 0u && ptr == a.invocation_id_var) {
                a.invocation_id_loads.insert(res);
            }
            auto it = access_chain_base_idx0.find(ptr);
            if (it != access_chain_base_idx0.end() && a.output_per_vertex_vars.count(it->second.first)) {
                ++a.per_vertex_output_loads;
                if (!a.invocation_id_loads.count(it->second.second)) {
                    ++a.per_vertex_output_loads_not_inv_id;
                }
            }
        } else if (op == uint32_t(spv::Op::OpAccessChain) && wc >= 5u) {
            const uint32_t res = spv[i + 2u];
            const uint32_t base = spv[i + 3u];
            const uint32_t idx0 = spv[i + 4u];
            access_chain_base_idx0[res] = {base, idx0};
        } else if (op == uint32_t(spv::Op::OpStore) && wc >= 3u) {
            const uint32_t ptr = spv[i + 1u];
            auto it = access_chain_base_idx0.find(ptr);
            if (it != access_chain_base_idx0.end()) {
                const uint32_t base = it->second.first;
                const uint32_t idx0 = it->second.second;
                if (a.output_per_vertex_vars.count(base)) {
                    if (a.invocation_id_loads.count(idx0)) ++a.per_vertex_stores_using_inv_id;
                    else ++a.per_vertex_stores_not_using_inv_id;
                } else if (a.output_patch_vars.count(base)) {
                    ++a.patch_stores;
                }
            } else if (a.output_patch_vars.count(ptr)) {
                ++a.patch_stores;
            }
        }
        i += wc;
    }

    *out = a;
    return true;
}

// SM86 helpers (128-bit instructions)
constexpr Instruction Sm86S2R(uint32_t dst, uint32_t sr) {
    return Instruction{{0x7919u | (dst << 16), 0u, (sr << 8), 0x000e2200u}};
}

constexpr Instruction Sm86MovImm(uint32_t dst, uint32_t imm) {
    return Instruction{{0x7802u | (dst << 16), imm, 0x00000f00u, 0x000fe200u}};
}

constexpr Instruction Sm86Ald(uint32_t dst, uint32_t vtx_reg, uint32_t offset, uint32_t count,
                              bool patch = false, bool output = false) {
    const uint32_t w0 = 0x7321u | (dst << 16) | (255u << 24);
    const uint32_t w1 = vtx_reg | ((offset & 0x3FFu) << 8);
    const uint32_t w2 = ((count - 1u) << 10) | (patch ? (1u << 12) : 0u) | (output ? (1u << 15) : 0u);
    return Instruction{{w0, w1, w2, 0x000fe200u}};
}

constexpr Instruction Sm86Ast(uint32_t src, uint32_t vtx_reg, uint32_t offset, uint32_t count,
                              bool patch = false) {
    const uint32_t w0 = 0x7322u | (255u << 24);
    const uint32_t w1 = src | ((offset & 0x3FFu) << 8);
    const uint32_t w2 = vtx_reg | ((count - 1u) << 10) | (patch ? (1u << 12) : 0u);
    return Instruction{{w0, w1, w2, 0x000fe200u}};
}

constexpr Instruction Sm86Exit() {
    return Instruction{{0x0000794du, 0u, 0x03800000u, 0x000fea00u}};
}

std::vector<uint8_t> BuildSm86Program(uint32_t tcs_out_verts, const std::vector<Instruction>& insns) {
    std::vector<uint8_t> bytes(128u + insns.size() * 16u, 0u);
    const uint32_t hdr2 = tcs_out_verts << 24;
    std::memcpy(bytes.data() + 8u, &hdr2, 4u);
    if (!insns.empty()) {
        std::memcpy(bytes.data() + 128u, insns.data(), insns.size() * 16u);
    }
    return bytes;
}

// SM53 Maxwell helpers (64-bit instructions packed 3 per 32-byte control-word bundle)
constexpr uint64_t Sm53PredTrue = 7ull << 16;

constexpr uint64_t Sm53S2R(uint32_t dst, uint32_t sr) {
    return (0xF0C8ull << 48) | Sm53PredTrue | uint64_t(dst) | (uint64_t(sr) << 20);
}

constexpr uint64_t Sm53Ald(uint32_t dst, uint32_t vtx_reg, uint32_t offset, uint32_t count,
                           bool patch = false, bool output = false) {
    return (0xEFD8ull << 48) | Sm53PredTrue | uint64_t(dst) | (255ull << 8) |
           (uint64_t(offset & 0x3FFu) << 20) | (uint64_t(patch ? 1u : 0u) << 31) |
           (uint64_t(output ? 1u : 0u) << 32) | (uint64_t(vtx_reg) << 39) |
           (uint64_t(count - 1u) << 47);
}

constexpr uint64_t Sm53Ast(uint32_t src, uint32_t vtx_reg, uint32_t offset, uint32_t count,
                           bool patch = false) {
    return (0xEFF0ull << 48) | Sm53PredTrue | uint64_t(src) | (255ull << 8) |
           (uint64_t(offset & 0x3FFu) << 20) | (uint64_t(patch ? 1u : 0u) << 31) |
           (uint64_t(vtx_reg) << 39) | (uint64_t(count - 1u) << 47);
}

constexpr uint64_t Sm53Exit() {
    return (0xE300ull << 48) | Sm53PredTrue | 0xFull;
}

std::vector<uint8_t> BuildSm53Program(uint32_t tcs_out_verts, const std::vector<uint64_t>& insns) {
    std::vector<uint64_t> words;
    for (size_t i = 0; i < insns.size(); ++i) {
        if ((words.size() & 3u) == 0u) words.push_back(0ull); // Maxwell 64-bit scheduling word
        words.push_back(insns[i]);
    }
    while ((words.size() & 3u) != 0u) words.push_back(Sm53Exit());
    std::vector<uint8_t> bytes(80u + words.size() * 8u, 0u);
    const uint32_t hdr2 = tcs_out_verts << 24;
    std::memcpy(bytes.data() + 8u, &hdr2, 4u);
    std::memcpy(bytes.data() + 80u, words.data(), words.size() * 8u);
    return bytes;
}

bool TestSm86TcsAstInvocationId() {
    const auto bytes = BuildSm86Program(3u, {
        Sm86S2R(0u, 0x11u),                       // R0 = gl_InvocationID
        Sm86MovImm(1u, 2u),                       // R1 = 2 (explicit vertex index for ALD.O)
        Sm86Ald(4u, 0u, 0x70u, 4u),               // R4..R7 = in[R0].Position
        Sm86Ald(8u, 0u, 0x80u, 4u),               // R8..R11 = in[R0].Generic0
        Sm86Ast(4u, 255u, 0x70u, 4u, false),      // out[InvocationId].Position = R4..R7 (vtx reg = RZ!)
        Sm86Ast(8u, 255u, 0x80u, 4u, false),      // out[InvocationId].Generic0 = R8..R11 (vtx reg = RZ!)
        Sm86Ald(12u, 1u, 0x80u, 1u, false, true), // R12 = ALD.O out[R1].Generic0.x (explicit vertex!)
        Sm86Ast(12u, 255u, 0x00u, 1u, true),      // gl_TessLevelOuter[0] = R12
        Sm86Exit(),
    });
    ShaderEnvContext env{};
    env.patch_vertices = 3u;
    env.tess_params = (3u << 8) | (1u << 4) | 1u;
    CompileInput ci{};
    ci.program = {bytes.data(), bytes.size(), 0x200000ull, ProgramIsa::Sm86, ProgramStage::TessControl};
    ci.env = &env;
    const auto out = CompileStage(ci, StageLink{});
    if (!out.ok) {
        std::fprintf(stderr, "FAIL SM86 TCS compile: %s\n", out.error);
        return false;
    }
    std::string verr;
    if (!ValidateSpirv(out.spirv, &verr)) {
        std::fprintf(stderr, "FAIL SM86 TCS spirv-val: %s\n", verr.c_str());
        return false;
    }
    TcsSpirvAudit audit{};
    if (!AuditTcsSpirv(out.spirv, &audit)) {
        std::fprintf(stderr, "FAIL SM86 TCS SPIR-V audit parse\n");
        return false;
    }
    if (audit.invocation_id_var == 0u || audit.per_vertex_stores_using_inv_id != 8u ||
        audit.per_vertex_stores_not_using_inv_id != 0u || audit.per_vertex_output_loads != 1u ||
        audit.per_vertex_output_loads_not_inv_id != 1u || audit.patch_stores != 1u) {
        std::fprintf(stderr,
                     "FAIL SM86 TCS audit: inv_var=%u inv_stores=%u non_inv_stores=%u out_loads=%u "
                     "non_inv_loads=%u patch_stores=%u\n",
                     audit.invocation_id_var, audit.per_vertex_stores_using_inv_id,
                     audit.per_vertex_stores_not_using_inv_id, audit.per_vertex_output_loads,
                     audit.per_vertex_output_loads_not_inv_id, audit.patch_stores);
        return false;
    }
    return true;
}

bool TestSm53TcsAstInvocationId() {
    const auto bytes = BuildSm53Program(3u, {
        Sm53S2R(0u, 0x11u),                  // R0 = gl_InvocationID
        Sm53Ald(4u, 0u, 0x70u, 4u),          // R4..R7 = in[R0].Position
        Sm53Ald(8u, 0u, 0x80u, 4u),          // R8..R11 = in[R0].Generic0
        Sm53Ast(4u, 255u, 0x70u, 4u, false), // out[InvocationId].Position = R4..R7 (vtx reg = RZ!)
        Sm53Ast(8u, 255u, 0x80u, 4u, false), // out[InvocationId].Generic0 = R8..R11 (vtx reg = RZ!)
        Sm53Ast(4u, 255u, 0x00u, 1u, true),  // gl_TessLevelOuter[0] = R4
        Sm53Exit(),
    });
    ShaderEnvContext env{};
    env.is_maxwell_sass = true;
    env.patch_vertices = 3u;
    env.tess_params = (3u << 8) | (1u << 4) | 1u;
    CompileInput ci{};
    ci.program = {bytes.data(), bytes.size(), 0x300000ull, ProgramIsa::Maxwell, ProgramStage::TessControl};
    ci.env = &env;
    const auto out = CompileStage(ci, StageLink{});
    if (!out.ok) {
        std::fprintf(stderr, "FAIL SM53 TCS compile: %s\n", out.error);
        return false;
    }
    std::string verr;
    if (!ValidateSpirv(out.spirv, &verr)) {
        std::fprintf(stderr, "FAIL SM53 TCS spirv-val: %s\n", verr.c_str());
        return false;
    }
    TcsSpirvAudit audit{};
    if (!AuditTcsSpirv(out.spirv, &audit)) {
        std::fprintf(stderr, "FAIL SM53 TCS SPIR-V audit parse\n");
        return false;
    }
    if (audit.invocation_id_var == 0u || audit.per_vertex_stores_using_inv_id != 8u ||
        audit.per_vertex_stores_not_using_inv_id != 0u || audit.patch_stores != 1u) {
        std::fprintf(stderr,
                     "FAIL SM53 TCS audit: inv_var=%u inv_stores=%u non_inv_stores=%u patch_stores=%u\n",
                     audit.invocation_id_var, audit.per_vertex_stores_using_inv_id,
                     audit.per_vertex_stores_not_using_inv_id, audit.patch_stores);
        return false;
    }
    return true;
}

bool TestSm86LinkedTessPipeline() {
    // VS exports Generic0.xyzw
    const auto vs_bytes = BuildSm86Program(0u, {
        Sm86MovImm(4u, 0x3F800000u),
        Sm86Ast(4u, 255u, 0x80u, 1u, false),
        Sm86Exit(),
    });
    // TCS forwards in[gl_InvocationID].Generic0.x -> out[gl_InvocationID].Generic0.x and writes TessLevels.
    const auto tcs_bytes = BuildSm86Program(3u, {
        Sm86S2R(0u, 0x11u),
        Sm86Ald(4u, 0u, 0x80u, 1u),
        Sm86Ast(4u, 255u, 0x80u, 1u, false),
        Sm86MovImm(5u, 0x40000000u),
        Sm86Ast(5u, 255u, 0x00u, 1u, true),
        Sm86Ast(5u, 255u, 0x04u, 1u, true),
        Sm86Ast(5u, 255u, 0x08u, 1u, true),
        Sm86Ast(5u, 255u, 0x10u, 1u, true),
        Sm86Exit(),
    });
    // TES reads in[0], in[1], in[2] and exports Position.
    const auto tes_bytes = BuildSm86Program(0u, {
        Sm86MovImm(0u, 0u),
        Sm86MovImm(1u, 1u),
        Sm86MovImm(2u, 2u),
        Sm86Ald(4u, 0u, 0x80u, 1u),
        Sm86Ald(5u, 1u, 0x80u, 1u),
        Sm86Ald(6u, 2u, 0x80u, 1u),
        Sm86MovImm(7u, 0x3F800000u),
        Sm86Ast(4u, 255u, 0x70u, 4u, false),
        Sm86Exit(),
    });
    // Minimal FS writing RT0 color.
    auto fs_bytes = BuildSm86Program(0u, {
        Sm86MovImm(0u, 0x3F800000u),
        Sm86MovImm(1u, 0x3F800000u),
        Sm86MovImm(2u, 0x3F800000u),
        Sm86MovImm(3u, 0x3F800000u),
        Sm86Exit(),
    });
    const uint32_t color_map = 0xFu;
    std::memcpy(fs_bytes.data() + 72u, &color_map, 4u);

    ShaderEnvContext env{};
    env.patch_vertices = 3u;
    env.tess_params = (3u << 8) | (1u << 4) | 1u; // Triangles, FracOdd, CCW
    GraphicsSources srcs{};
    srcs.vertex = {vs_bytes.data(), vs_bytes.size(), 0x100000ull, ProgramIsa::Sm86, ProgramStage::Vertex};
    srcs.control = {tcs_bytes.data(), tcs_bytes.size(), 0x110000ull, ProgramIsa::Sm86, ProgramStage::TessControl};
    srcs.evaluation = {tes_bytes.data(), tes_bytes.size(), 0x120000ull, ProgramIsa::Sm86, ProgramStage::TessEvaluation};
    srcs.fragment = {fs_bytes.data(), fs_bytes.size(), 0x130000ull, ProgramIsa::Sm86, ProgramStage::Fragment};
    const auto pair = LinkGraphics(srcs, env);
    if (!pair.ok) {
        std::fprintf(stderr, "FAIL LinkGraphics tess pipeline: %s\n", pair.error);
        return false;
    }
    for (const auto& [label, spv] : {std::pair{"VS", &pair.vs_spirv}, std::pair{"TCS", &pair.tcs_spirv},
                                     std::pair{"TES", &pair.tes_spirv}, std::pair{"FS", &pair.fs_spirv}}) {
        std::string verr;
        if (spv->empty() || !ValidateSpirv(*spv, &verr)) {
            std::fprintf(stderr, "FAIL LinkGraphics %s spirv-val: %s\n", label, verr.c_str());
            return false;
        }
    }
    TcsSpirvAudit audit{};
    if (!AuditTcsSpirv(pair.tcs_spirv, &audit) ||
        audit.per_vertex_stores_using_inv_id != 1u ||
        audit.per_vertex_stores_not_using_inv_id != 0u ||
        audit.patch_stores != 4u) {
        std::fprintf(stderr, "FAIL LinkGraphics TCS audit: inv_stores=%u non_inv_stores=%u patch=%u\n",
                     audit.per_vertex_stores_using_inv_id, audit.per_vertex_stores_not_using_inv_id,
                     audit.patch_stores);
        return false;
    }
    return true;
}

} // namespace

int main() {
    if (!TestSm86TcsAstInvocationId()) return 1;
    if (!TestSm53TcsAstInvocationId()) return 2;
    if (!TestSm86LinkedTessPipeline()) return 3;
    std::printf("PASS mariachii-tcs-invocation-output\n");
    return 0;
}
