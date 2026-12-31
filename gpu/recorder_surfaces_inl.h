// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include "gpu/parallel_recorder.h"

namespace mariachii::gpu {

inline bool ParallelRecorder::IsFeedbackOscCsVa(uint64_t cs_va, uint32_t sz) const {
    if (cs_va == 0ull) return false;
    for (uint32_t i = 0u; i < feedback_osc_cs_cnt_; ++i) {
        if (feedback_osc_cs_vas_[i] == cs_va && (sz == 0u || feedback_osc_cs_sz_[i] == sz)) return true;
    }
    return false;
}

inline bool ParallelRecorder::RevokeFeedbackOscCsVa(uint64_t cs_va, uint32_t sz) {
    if (cs_va == 0ull) return false;
    for (uint32_t i = 0u; i < feedback_osc_cs_cnt_; ++i) {
        if (feedback_osc_cs_vas_[i] == cs_va && (sz == 0u || feedback_osc_cs_sz_[i] == sz)) {
            --feedback_osc_cs_cnt_;
            feedback_osc_cs_vas_[i] = feedback_osc_cs_vas_[feedback_osc_cs_cnt_];
            feedback_osc_cs_sz_[i] = feedback_osc_cs_sz_[feedback_osc_cs_cnt_];
            return true;
        }
    }
    return false;
}

inline bool ParallelRecorder::IsFallbackTexturePtr(const CachedTexture* t) const noexcept {
    return t == nullptr || t == fallback_tex_ || t == neutral_fog_tex_ || t == neutral_chroma_tex_ ||
           t->view == VK_NULL_HANDLE;
}

inline VkImageView ParallelRecorder::FallbackViewForTexType(uint8_t tex_type, const CachedTexture* tex) const noexcept {
    const CachedTexture* base = (tex != nullptr && tex->view != VK_NULL_HANDLE) ? tex : fallback_tex_;
    switch (tex_type) {
    case 0u: return (dummy_1d_view_ != VK_NULL_HANDLE) ? dummy_1d_view_ : (base ? base->view : VK_NULL_HANDLE);
    case 1u: return (dummy_1d_array_view_ != VK_NULL_HANDLE) ? dummy_1d_array_view_ : (base ? base->view : VK_NULL_HANDLE);
    case 3u: return (base && base->view_2d_array != VK_NULL_HANDLE) ? base->view_2d_array : (base ? base->view : VK_NULL_HANDLE);
    case 4u: return (bindless_dummy_3d_view_ != VK_NULL_HANDLE) ? bindless_dummy_3d_view_ : (base ? base->view : VK_NULL_HANDLE);
    case 5u: return (bindless_dummy_cube_view_ != VK_NULL_HANDLE) ? bindless_dummy_cube_view_ : (base ? base->view : VK_NULL_HANDLE);
    case 6u: return (bindless_dummy_cube_array_view_ != VK_NULL_HANDLE) ? bindless_dummy_cube_array_view_ : (base ? base->view : VK_NULL_HANDLE);
    default: return base ? base->view : VK_NULL_HANDLE;
    }
}

inline void ParallelRecorder::BloomInsert(uint64_t bloom[kSurfBloomWords], uint64_t va) {
    const uint32_t h1 = static_cast<uint32_t>(((va >> 12) ^ (va >> 24)) & 32767u);
    const uint32_t h2 = static_cast<uint32_t>(((va >> 8) * 2654435761ull) >> 17) & 32767u;
    bloom[h1 >> 6] |= (1ull << (h1 & 63u));
    bloom[h2 >> 6] |= (1ull << (h2 & 63u));
}

inline bool ParallelRecorder::BloomMayContain(const uint64_t bloom[kSurfBloomWords], uint64_t va) {
    const uint32_t h1 = static_cast<uint32_t>(((va >> 12) ^ (va >> 24)) & 32767u);
    if (((bloom[h1 >> 6] >> (h1 & 63u)) & 1ull) == 0ull) return false;
    const uint32_t h2 = static_cast<uint32_t>(((va >> 8) * 2654435761ull) >> 17) & 32767u;
    return ((bloom[h2 >> 6] >> (h2 & 63u)) & 1ull) != 0ull;
}

inline VkImage ParallelRecorder::ViewOwner(const SurfaceMatch& m) const {
    if (m.kind == SurfaceKind::Rt && m.slot < kMaxRtSlots) return rt_pool_[m.slot].image;
    if (m.kind == SurfaceKind::Depth && m.slot < depth_pool_active_) return depth_pool_[m.slot].image;
    if (m.kind == SurfaceKind::Vol && m.slot < vol_pool_active_) return vol_pool_[m.slot].image;
    return VK_NULL_HANDLE;
}

inline void ParallelRecorder::RebuildImageRegistry() {
    ++image_registry_revision_;
    image_registry_.Clear();
    image_registry_.Reserve(rt_live_count_ + depth_pool_active_ + vol_pool_active_);
    for (uint32_t li = 0u; li < rt_live_count_; ++li) {
        const uint32_t s = rt_live_slots_[li];
        const auto& r = rt_pool_[s];
        if (r.rt_va != 0 && r.view != VK_NULL_HANDLE) {
            const uint64_t eff_rf = (r.scheduled_render_frame > r.last_render_frame)
                                        ? r.scheduled_render_frame : r.last_render_frame;
            image_registry_.AddRt(static_cast<uint16_t>(s), r.rt_va, r.width, r.height,
                                  r.vk_fmt, r.is_srgb, r.last_used_frame,
                                  r.view_unorm != VK_NULL_HANDLE,
                                  r.view_e5b9g9r9 != VK_NULL_HANDLE,
                                  r.view_r32_uint != VK_NULL_HANDLE,
                                  tegra::RtVkFormatSupportsStorage(
                                      (r.is_srgb && r.view_unorm != VK_NULL_HANDLE)
                                          ? tegra::SrgbToUnormAlias(r.vk_fmt)
                                          : r.vk_fmt) ||
                                      (r.view_rgba_storage != VK_NULL_HANDLE),
                                  eff_rf, r.rt_cpu_va,
                                  r.view_rgba_storage != VK_NULL_HANDLE,
                                  r.view_srgb != VK_NULL_HANDLE,
                                  r.view_r64_uint != VK_NULL_HANDLE);
        }
    }
    for (uint32_t ds = 0u; ds < depth_pool_active_; ++ds) {
        const auto& d = depth_pool_[ds];
        if (d.zeta_va != 0 && d.view != VK_NULL_HANDLE) {
            const uint64_t eff_df = (d.scheduled_render_frame > d.last_render_frame)
                                        ? d.scheduled_render_frame : d.last_render_frame;
            image_registry_.AddDepth(static_cast<uint16_t>(ds), d.zeta_va, d.width, d.height,
                                     d.layers, d.mip_levels, d.layer_stride, d.mip_offsets,
                                     d.vk_fmt, d.last_used_frame, d.view_array != VK_NULL_HANDLE, eff_df);
        }
    }
    vol_cube_slots_.clear();
    for (uint32_t vs = 0u; vs < vol_pool_active_; ++vs) {
        const auto& v = vol_pool_[vs];
        if (v.gpu_va != 0 && v.image != VK_NULL_HANDLE) {
            if (v.cube_face_mip_table != nullptr && (v.tex_type == 3u || v.tex_type == 8u)) {
                vol_cube_slots_.push_back(vs);
            }
            uint8_t mmask = 0u;
            for (uint32_t m = 0u; m < 8u && m < v.mip_levels; ++m) {
                if (v.mip_views[m] != VK_NULL_HANDLE) mmask |= static_cast<uint8_t>(1u << m);
            }
            image_registry_.AddVol(static_cast<uint16_t>(vs), v.gpu_va, v.width, v.height,
                                   v.depth, v.array_layers, v.mip_levels, v.tex_type,
                                   v.layer_stride, v.face_bytes, v.format, v.last_used_frame,
                                   v.cube_view != VK_NULL_HANDLE,
                                   v.cube_array_view != VK_NULL_HANDLE, mmask,
                                   (v.mip_levels > 1u && v.cube_offsets[1] != 0u) ? v.cube_offsets : nullptr,
                                   v.cpu_va, v.is_4bpp_mutable, v.last_write_frame);
        }
    }
    image_registry_.Finalize();
}

inline const CachedTexture* ParallelRecorder::ResolveRegistryMatch(const SurfaceMatch& m, uint64_t cur_frame) {
    if (!m.matched) return nullptr;
    if (m.kind == SurfaceKind::Vol && m.slot < vol_pool_active_) {
        auto& v = vol_pool_[m.slot];
        if (v.image == VK_NULL_HANDLE) return nullptr;
        if (__atomic_load_n(&v.last_used_frame, __ATOMIC_RELAXED) != cur_frame) {
            __atomic_store_n(&v.last_used_frame, cur_frame, __ATOMIC_RELAXED);
        }
        if (m.view == SurfaceViewVariant::CubeArray && v.cube_array_view != VK_NULL_HANDLE) return &v.cube_array_tex;
        if (m.view == SurfaceViewVariant::Cube && v.cube_view != VK_NULL_HANDLE) return &v.cube_tex;
        if (m.view == SurfaceViewVariant::VolMip && m.sub_mip < 8u && v.mip_views[m.sub_mip] != VK_NULL_HANDLE) {
            return &v.mip_tex[m.sub_mip];
        }
        return &v.tex;
    }
    if (m.kind == SurfaceKind::Rt && m.slot < kMaxRtSlots) {
        auto& r = rt_pool_[m.slot];
        if (r.image == VK_NULL_HANDLE) return nullptr;
        if (__atomic_load_n(&r.last_used_frame, __ATOMIC_RELAXED) != cur_frame) {
            __atomic_store_n(&r.last_used_frame, cur_frame, __ATOMIC_RELAXED);
        }
        if (__atomic_load_n(&r.last_sampled_frame, __ATOMIC_RELAXED) != cur_frame) {
            __atomic_store_n(&r.last_sampled_frame, cur_frame, __ATOMIC_RELAXED);
        }
        if (m.view == SurfaceViewVariant::R32Uint && r.view_r32_uint != VK_NULL_HANDLE) return &r.tex_r32_uint;
        if (m.view == SurfaceViewVariant::R64Uint && r.view_r64_uint != VK_NULL_HANDLE) return &r.tex_r64_uint;
        if (m.view == SurfaceViewVariant::Rgba8Storage && r.view_rgba_storage != VK_NULL_HANDLE) return &r.tex_rgba_storage;
        if (m.view == SurfaceViewVariant::Srgb && r.view_srgb != VK_NULL_HANDLE) return &r.tex_srgb;
        if (m.view == SurfaceViewVariant::E5B9G9R9 && r.view_e5b9g9r9 != VK_NULL_HANDLE) return &r.tex_e5b9g9r9;
        if (m.view == SurfaceViewVariant::Unorm && r.view_unorm != VK_NULL_HANDLE) return &r.tex_unorm;
        return &r.tex;
    }
    if (m.kind == SurfaceKind::Depth && m.slot < depth_pool_active_) {
        auto& d = depth_pool_[m.slot];
        if (d.image == VK_NULL_HANDLE) return nullptr;
        if (__atomic_load_n(&d.last_used_frame, __ATOMIC_RELAXED) != cur_frame) {
            __atomic_store_n(&d.last_used_frame, cur_frame, __ATOMIC_RELAXED);
        }
        if (m.view == SurfaceViewVariant::DepthArray && d.view_array != VK_NULL_HANDLE) return &d.tex_array;
        return &d.tex;
    }
    return nullptr;
}

inline uint64_t ParallelRecorder::HashComputePipeKey(uint64_t cs_va, uint64_t wg_key, uint32_t shared_mem) {
    uint64_t ch = (cs_va >> 4) ^ (wg_key * 0x9e3779b97f4a7c15ull) ^ shared_mem;
    ch ^= ch >> 33;
    ch *= 0xff51afd7ed558ccdull;
    ch ^= ch >> 33;
    return ch;
}

} // namespace mariachii::gpu
