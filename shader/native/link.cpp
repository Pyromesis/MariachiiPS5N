// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "shader/native/graphics.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <iterator>

namespace mariachii::shader::native {

ProgramView Mapped(const uint8_t* memory, uint64_t cpu, uint64_t gpu, ProgramStage stage,
                   const ShaderEnvContext* env) {
    if (!memory || cpu<0x100000ull || cpu>=0x4000000000ull) return {};
    const bool old=env && env->is_maxwell_sass;
    const auto bytes=std::min<size_t>(1u<<20,0x4000000000ull-cpu);
    return {memory+cpu,bytes,gpu,old ? ProgramIsa::Maxwell : ProgramIsa::Sm86,stage};
}

Switch2GraphicsSpirvPair LinkGraphics(const GraphicsSources& source,const ShaderEnvContext& env) {
    Switch2GraphicsSpirvPair pair;
    pair.f2i_nan_indefinite=env.f2i_nan_indefinite;
    StageLink info;
    ExportMap producer{};
    LegacyVaryingMap legacy_map{};
    legacy_map.fill(-1);
    info.producer=&producer;
    info.legacy_map=&legacy_map;
    info.has_fragment=source.fragment.bytes!=nullptr;
    info.has_geometry=source.geometry.bytes!=nullptr;
    info.has_tessellation=source.control.bytes!=nullptr;
    if (!source.vertex.Valid() || info.has_tessellation!=(source.evaluation.bytes!=nullptr) ||
        (info.has_fragment && !source.fragment.Valid())) {
        std::snprintf(pair.error,sizeof(pair.error),"native: incomplete graphics stages");
        return pair;
    }
    pair.xfb_raster_discard=env.has_xfb && env.xfb_raster_discard;
    pair.xfb_layout_hash=env.has_xfb ? env.xfb_layout_hash : 0;
    pair.split_descriptor_sets=env.split_descriptor_sets && !info.has_geometry && !info.has_tessellation;
    pair.frag_color_mask=0;
    if (info.has_fragment) {
        const auto* h=source.fragment.bytes;
        std::memcpy(info.interpolation.data(),h+24,32);
        info.legacy_interp[0]=h[56];
        info.legacy_interp[1]=h[57];
        info.legacy_interp[2]=h[56];
        info.legacy_interp[3]=h[57];
        info.legacy_interp[4]=((h[59]>>2)&1u) ? 2u : 0u;
        std::memcpy(info.legacy_interp.data()+5,h+60,10);
        std::memcpy(&pair.frag_color_mask,h+72,4);
    }
    auto compile=[&](ProgramView view,auto& words,auto& mask,auto& sizes,bool last) {
        if (!view.bytes) return true;
        const bool split=pair.split_descriptor_sets && view.stage==ProgramStage::Fragment;
        info.first_binding=split ? 0 : uint32_t(pair.bindings.size());
        info.set=split ? 1 : 0;
        info.raster_source=last;
        auto out=CompileStage({view,env.abi,&env},info);
        if (!out.ok) {
            std::snprintf(pair.error,sizeof(pair.error),"stage %u %.111s",unsigned(view.stage),out.error);
            return false;
        }
        words=std::move(out.spirv);
        mask=out.cbuf_mask;
        std::copy_n(out.cbuf_used_sizes,18,sizes);
        if (view.stage==ProgramStage::Vertex && out.ptr_list_fill.valid)
            pair.ptr_list_fill=out.ptr_list_fill;
        if (view.stage==ProgramStage::TessControl) {
            pair.tcs_invocations=out.invocations;
            info.control_vertices=out.invocations;
        }
        pair.uses_bindless_tic_heap |= out.uses_bindless_tic_heap;
        pair.uses_render_area |= out.uses_render_area;
        pair.uses_rescaling |= out.uses_rescaling;
        for (auto b : out.bindings) {
            if (b.handle_program!=UINT32_MAX) b.handle_program+=uint32_t(pair.handle_programs.size());
            if (IsBindlessCbufTableBinding(b)) ++info.table_offset;
            pair.bindings.push_back(b);
        }
        pair.handle_programs.insert(pair.handle_programs.end(),
            std::make_move_iterator(out.handle_programs.begin()),
            std::make_move_iterator(out.handle_programs.end()));
        return true;
    };
    pair.ok=compile(source.vertex,pair.vs_spirv,pair.vs_cbuf_mask,pair.vs_cbuf_sizes,
                    !info.has_tessellation && !info.has_geometry) &&
            compile(source.control,pair.tcs_spirv,pair.tcs_cbuf_mask,pair.tcs_cbuf_sizes,false) &&
            compile(source.evaluation,pair.tes_spirv,pair.tes_cbuf_mask,pair.tes_cbuf_sizes,!info.has_geometry) &&
            compile(source.geometry,pair.gs_spirv,pair.gs_cbuf_mask,pair.gs_cbuf_sizes,true) &&
            compile(source.fragment,pair.fs_spirv,pair.fs_cbuf_mask,pair.fs_cbuf_sizes,false);
    return pair;
}

} // namespace mariachii::shader::native
