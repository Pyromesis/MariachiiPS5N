// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include "shader/compiler_interface.h"

#include <array>
#include <vector>

namespace mariachii::shader::native {

struct GraphicsSources {
    ProgramView vertex,control,evaluation,geometry,fragment;
};
ProgramView Mapped(const uint8_t* memory,uint64_t cpu,uint64_t gpu,ProgramStage stage,
                   const ShaderEnvContext* env);
Switch2GraphicsSpirvPair LinkGraphics(const GraphicsSources& source,const ShaderEnvContext& env);
Switch2MeshSpirvBundle LinkMesh(const ProgramView& task,const ProgramView& mesh,
                                const ProgramView& fragment,const ShaderEnvContext& env);

struct MeshStageInfo {
    bool has_task = false;
    uint32_t topology = 4;
    uint32_t max_vertices = 0;
    uint32_t max_primitives = 0;
    uint32_t payload_words = 64;
    uint32_t payload_stride = 2;
    uint32_t threads = 1;
    uint32_t block_words = 0;
    uint32_t primitive_base = 0;
    uint32_t attribute_words = 1;
    uint32_t map_bytes = 4;
    std::vector<uint32_t> vertex_lines;
    std::vector<uint32_t> primitive_lines;
};

using ExportMap = std::array<uint32_t,4>;
// Maps legacy fixed-function varyings (Color[0..3]=0..3, Fog=4, FixedFncTexture[0..9]=5..14)
// to unused Vulkan generic varying locations [0..31], or -1 if unused.
using LegacyVaryingMap = std::array<int8_t,15>;

inline bool DecodeLegacyVarying(unsigned offset, unsigned& leg_vec, unsigned& comp) {
    if (offset >= 0x280u && offset < 0x2c0u) {
        leg_vec = (offset - 0x280u) / 16u;
        comp = (offset / 4u) & 3u;
        return true;
    }
    if (offset == 0x2e8u) {
        leg_vec = 4u;
        comp = 0u;
        return true;
    }
    if (offset >= 0x300u && offset < 0x3a0u) {
        leg_vec = 5u + (offset - 0x300u) / 16u;
        comp = (offset / 4u) & 3u;
        return true;
    }
    return false;
}

struct StageLink {
    ExportMap* producer = nullptr;
    LegacyVaryingMap* legacy_map = nullptr;
    uint32_t first_binding = 0;
    uint32_t set = 0;
    uint32_t table_offset = 0;
    uint32_t control_vertices = 0;
    bool raster_source = true;
    bool has_fragment = false;
    bool has_geometry = false;
    bool has_tessellation = false;
    // Generic varying interpolation in the fragment consumer. Two bits
    // per word, four words per location, four locations per map word.
    std::array<uint32_t,8> interpolation{};
    // Legacy fixed-function varying interpolation (Color[0..3]=0..3, Fog=4,
    // FixedFncTexture[0..9]=5..14), 4x2-bit PixelImap per vector from FS SPH.
    std::array<uint8_t,15> legacy_interp{};
    ExportMap flat_mask{};
    uint32_t primitive_id_location = UINT32_MAX;
    const MeshStageInfo* mesh = nullptr;
    uint32_t output_binding = 0;
    bool split_descriptor_sets = false;
};

Switch2SpirvOutput CompileStage(const CompileInput& source, const StageLink& link = {});

} // namespace mariachii::shader::native
