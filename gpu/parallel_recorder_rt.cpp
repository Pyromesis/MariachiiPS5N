// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "gpu/parallel_recorder_internal.h"
#include "gpu/parallel_recorder_rt_internal.h"
#include "gpu/recorder_surfaces_inl.h"
#include "gpu/recorder_jobs_inl.h"
#include "gpu/attachment.hpp"
#include "gpu/attachment_plan.h"
#include "gpu/depth_reservation.h"
#include "gpu/tegra_swizzle.h"
#include "platform/memory_account.h"
#include "platform/ps5/log.h"

#include <algorithm>
#include <cstring>
#ifndef MARIACHII_HOST_BUILD
#include <immintrin.h>
#endif

namespace mariachii::gpu {

namespace rt_internal {

uint32_t g_constructing_rt_slot = UINT32_MAX;
uint32_t g_constructing_dp_slot = UINT32_MAX;

DedicatedMemAccount& GlobalDedicatedMemAccount() {
    static DedicatedMemAccount inst{};
    return inst;
}

} // namespace rt_internal

using namespace rt_internal;

VkFormat ParallelRecorder::ResolvePassRtFormat(const PassBatch& pass, uint32_t rt_idx, bool is_swapchain) const {
    // Only a presented pass that draws straight into the output takes the output format.
    if (is_swapchain && !BlitsPresent()) {
        return rt_format_;
    }
    const uint32_t r = (rt_idx < 8u) ? rt_idx : 0u;
    const uint8_t raw = pass.rt_fmts[r];
    if (raw != 0u) {
        VkFormat vf = tegra::RenderTargetFormatToVk(raw);
        if ((pass.rt_unorm8_mask & (1u << r)) != 0u && tegra::IsVkFormatSrgb(vf)) {
            const VkFormat alias = tegra::SrgbToUnormAlias(vf);
            if (alias != VK_FORMAT_UNDEFINED) return alias;
        }
        return vf;
    }
    if (is_swapchain) return rt_format_;
    if ((pass.rt_srgb_mask & (1u << r)) != 0u) return VK_FORMAT_R8G8B8A8_SRGB;
    if ((pass.rt_unorm8_mask & (1u << r)) != 0u) return VK_FORMAT_R8G8B8A8_UNORM;
    return VK_FORMAT_R16G16B16A16_SFLOAT;
}

void ParallelRecorder::SyncRtArenaMemoryAccount() const {
    uint64_t used_b = 0;
    uint64_t free_b = 0;
    for (uint32_t a = 0; a < rt_arena_count_; ++a) {
        if (rt_arenas_[a].mem != VK_NULL_HANDLE) {
            used_b += rt_arenas_[a].alloc.UsedBytes();
            free_b += rt_arenas_[a].alloc.FreeBytes();
        }
    }
    platform::MemoryAccount::SetPoolBytes(platform::MemPool::RtArenasUsed, used_b);
    platform::MemoryAccount::SetPoolBytes(platform::MemPool::RtArenasFree, free_b);
}

void ParallelRecorder::FreeRtMemory(VkDeviceMemory mem, int32_t arena_id,
                                    uint64_t arena_off, uint64_t arena_sz) {
    if (arena_id >= 0) {
        if (static_cast<uint32_t>(arena_id) >= rt_arena_count_) {
            return;
        }
        auto& ar = rt_arenas_[static_cast<uint32_t>(arena_id)];
        if (ar.mem == VK_NULL_HANDLE) {
            return;
        }
        ar.alloc.Free(arena_off, arena_sz);
        if (arena_sz >= 64ull * 1024 * 1024 && ar.large_count > 0u) {
            --ar.large_count;
        }
        // Mark newly emptied overflow arenas (Arena[2..N-1]) with empty_since_frame so
        // ReapQuiescentRtArenaImages frees them after a hysteresis window (or immediately
        // under Fat/Slim DM pressure < 1536 MiB), preventing rapid alloc/free churn without
        // starving guest residency on 10.8 GiB Fat/Slim.
        if (ctx_ && ctx_->device && arena_id >= 2 &&
            ar.mem != VK_NULL_HANDLE && ar.alloc.UsedBytes() == 0ull && ar.large_count == 0u) {
            const uint64_t cf = gpu_submit_seq_ + 1ull;
            if (ar.empty_since_frame == 0ull) ar.empty_since_frame = cf;
            uint64_t dm_free_bytes = 0;
            const bool have_dm = platform::MemoryAccount::QueryImageHeadroom(dm_free_bytes) ||
                                 platform::GetCachedDmStats(&dm_free_bytes);
            const bool urgent_dm = have_dm && dm_free_bytes < (1536ull << 20);
            if (urgent_dm) {
                ctx_->FreeMemory(ctx_->device, ar.mem, nullptr);
                ar.mem = VK_NULL_HANDLE;
                ar.mem_type = UINT32_MAX;
                ar.alloc.Init(0);
                ar.empty_since_frame = 0ull;
                while (rt_arena_count_ > 2u && rt_arenas_[rt_arena_count_ - 1u].mem == VK_NULL_HANDLE) {
                    --rt_arena_count_;
                }
            }
        }
        SyncRtArenaMemoryAccount();
        return;
    }
    if (mem != VK_NULL_HANDLE && ctx_ && ctx_->device) {
        GlobalDedicatedMemAccount().RemoveDepth(mem);
        ctx_->FreeMemory(ctx_->device, mem, nullptr);
    }
}

void ParallelRecorder::DestroySwizzledViewTable(SwizzledViewTable*& tbl) {
    if (tbl == nullptr) return;
    if (ctx_ && ctx_->device) {
        const uint32_t sc = (tbl->count < kMaxSwizzledViews) ? tbl->count : kMaxSwizzledViews;
        for (uint32_t k = 0; k < sc; ++k) {
            if (tbl->entries[k].view) ctx_->DestroyImageView(ctx_->device, tbl->entries[k].view, nullptr);
        }
    }
    delete tbl;
    tbl = nullptr;
}

void ParallelRecorder::DestroyVolSubSliceTable(VolSubSliceTable*& tbl) {
    if (tbl == nullptr) return;
    if (ctx_ && ctx_->device) {
        for (auto& e : tbl->entries) {
            if (e.view) ctx_->DestroyImageView(ctx_->device, e.view, nullptr);
        }
    }
    delete tbl;
    tbl = nullptr;
}

const CachedTexture* ParallelRecorder::GetOrCreateVolSubSliceView(
    VolSlot& vl, uint32_t layer, uint32_t base_mip, uint32_t mip_count, bool as_2d_array) {
    if (!ctx_ || !ctx_->device || vl.image == VK_NULL_HANDLE) return nullptr;
    if (layer >= vl.array_layers || base_mip >= vl.mip_levels) return nullptr;
    const uint32_t max_m = vl.mip_levels - base_mip;
    const uint32_t use_mc = (mip_count == 0u || mip_count > max_m) ? max_m : mip_count;
    const uint32_t key = (layer & 0xFFFu) | ((base_mip & 0xFu) << 12) |
                         ((use_mc & 0xFu) << 16) | ((as_2d_array ? 1u : 0u) << 20);
    if (vl.sub_slice_table != nullptr) {
        for (const auto& e : vl.sub_slice_table->entries) {
            if (e.key == key) return &e.tex;
        }
    } else {
        vl.sub_slice_table = new VolSubSliceTable{};
    }
    VkImageViewCreateInfo ivci{};
    ivci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    ivci.image = vl.image;
    ivci.viewType = as_2d_array ? VK_IMAGE_VIEW_TYPE_2D_ARRAY : VK_IMAGE_VIEW_TYPE_2D;
    ivci.format = vl.format;
    ivci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, base_mip, use_mc, layer, 1u};
    VkImageView v = VK_NULL_HANDLE;
    if (ctx_->CreateImageView(ctx_->device, &ivci, nullptr, &v) != VK_SUCCESS || v == VK_NULL_HANDLE) {
        return nullptr;
    }
    SwizzledViewEntry entry{};
    entry.key = key;
    entry.view = v;
    entry.tex = {};
    entry.tex.gpu_va = vl.gpu_va + static_cast<uint64_t>(layer) * vl.layer_stride;
    entry.tex.width = (vl.width >> base_mip) > 0u ? (vl.width >> base_mip) : 1u;
    entry.tex.height = (vl.height >> base_mip) > 0u ? (vl.height >> base_mip) : 1u;
    entry.tex.image = vl.image;
    entry.tex.memory = vl.mem;
    entry.tex.view = v;
    vl.sub_slice_table->entries.push_back(entry);
    return &vl.sub_slice_table->entries.back().tex;
}

void ParallelRecorder::DestroyRetiredRt(RetiredRtImg& rr) {
    if (!ctx_ || !ctx_->device) return;
    DestroySwizzledViewTable(rr.swiz_table);
    if (rr.extra_view5) ctx_->DestroyImageView(ctx_->device, rr.extra_view5, nullptr);
    if (rr.extra_view4) ctx_->DestroyImageView(ctx_->device, rr.extra_view4, nullptr);
    if (rr.extra_view3) ctx_->DestroyImageView(ctx_->device, rr.extra_view3, nullptr);
    if (rr.extra_view2) ctx_->DestroyImageView(ctx_->device, rr.extra_view2, nullptr);
    if (rr.extra_view1) ctx_->DestroyImageView(ctx_->device, rr.extra_view1, nullptr);
    if (rr.view_unorm) ctx_->DestroyImageView(ctx_->device, rr.view_unorm, nullptr);
    if (rr.view) ctx_->DestroyImageView(ctx_->device, rr.view, nullptr);
    if (rr.image) ctx_->DestroyImage(ctx_->device, rr.image, nullptr);
    FreeRtMemory(rr.mem, rr.arena_id, rr.arena_off, rr.arena_sz);
}

void ParallelRecorder::DestroyRetiredDepth(RetiredDepthImg& rd) {
    if (!ctx_ || !ctx_->device) return;
    DestroySwizzledViewTable(rd.swiz_table);
    for (uint32_t l = 0; l < 8u; ++l) {
        if (rd.layer_views[l]) ctx_->DestroyImageView(ctx_->device, rd.layer_views[l], nullptr);
    }
    for (VkImageView v : rd.layer_mip_views) {
        if (v) ctx_->DestroyImageView(ctx_->device, v, nullptr);
    }
    if (rd.att_view) ctx_->DestroyImageView(ctx_->device, rd.att_view, nullptr);
    if (rd.view_array && rd.view_array != rd.view) ctx_->DestroyImageView(ctx_->device, rd.view_array, nullptr);
    if (rd.view) ctx_->DestroyImageView(ctx_->device, rd.view, nullptr);
    if (rd.image) ctx_->DestroyImage(ctx_->device, rd.image, nullptr);
    FreeRtMemory(rd.mem, rd.arena_id, rd.arena_off, rd.arena_sz);
}

void ParallelRecorder::DestroyRetiredVol(RetiredVolImg& rv) {
    if (!ctx_ || !ctx_->device) return;
    DestroySwizzledViewTable(rv.swiz_table);
    DestroyVolSubSliceTable(rv.sub_slice_table);
    delete rv.cube_face_mip_table;
    rv.cube_face_mip_table = nullptr;
    for (uint32_t m = 0; m < 8u; ++m) {
        if (rv.mip_views[m]) ctx_->DestroyImageView(ctx_->device, rv.mip_views[m], nullptr);
        if (rv.mip_views_hi[m]) ctx_->DestroyImageView(ctx_->device, rv.mip_views_hi[m], nullptr);
    }
    for (uint32_t l = 0; l < 64u; ++l) {
        if (rv.layer_views[l]) ctx_->DestroyImageView(ctx_->device, rv.layer_views[l], nullptr);
    }
    for (uint32_t l = 0; l < 24u; ++l) {
        for (uint32_t m = 0; m < 8u; ++m) {
            if (rv.cube_face_mip_views[l][m]) {
                ctx_->DestroyImageView(ctx_->device, rv.cube_face_mip_views[l][m], nullptr);
            }
        }
    }
    if (rv.layered_view) ctx_->DestroyImageView(ctx_->device, rv.layered_view, nullptr);
    if (rv.cube_array_view) ctx_->DestroyImageView(ctx_->device, rv.cube_array_view, nullptr);
    if (rv.cube_view) ctx_->DestroyImageView(ctx_->device, rv.cube_view, nullptr);
    if (rv.view) ctx_->DestroyImageView(ctx_->device, rv.view, nullptr);
    if (rv.image) ctx_->DestroyImage(ctx_->device, rv.image, nullptr);
    if (rv.mem) {
        GlobalDedicatedMemAccount().RemoveVol(rv.mem);
        ctx_->FreeMemory(ctx_->device, rv.mem, nullptr);
    }
}

void ParallelRecorder::DestroyRtSlotImmediate(uint32_t s) {
    if (!ctx_ || !ctx_->device || s >= kAllocatedRtSlots) return;
    auto& sl = rt_pool_[s];
    if (sl.view || sl.image || sl.mem) {
        if (++rt_struct_epoch_ == 0ull) rt_struct_epoch_ = 1ull;
    }
    DestroySwizzledViewTable(sl.swiz_table);
    if (sl.view_srgb) ctx_->DestroyImageView(ctx_->device, sl.view_srgb, nullptr);
    if (sl.view_rgba_storage) ctx_->DestroyImageView(ctx_->device, sl.view_rgba_storage, nullptr);
    if (sl.view_r64_uint) ctx_->DestroyImageView(ctx_->device, sl.view_r64_uint, nullptr);
    if (sl.view_r32_uint) ctx_->DestroyImageView(ctx_->device, sl.view_r32_uint, nullptr);
    if (sl.view_e5b9g9r9) ctx_->DestroyImageView(ctx_->device, sl.view_e5b9g9r9, nullptr);
    if (sl.view_unorm) ctx_->DestroyImageView(ctx_->device, sl.view_unorm, nullptr);
    if (sl.view) ctx_->DestroyImageView(ctx_->device, sl.view, nullptr);
    if (sl.image) ctx_->DestroyImage(ctx_->device, sl.image, nullptr);
    FreeRtMemory(sl.mem, sl.arena_id, sl.arena_off, sl.arena_sz);
    sl = {};
}

void ParallelRecorder::RetireRtSlot(uint32_t s, uint64_t retire_frame) {
    if (s >= kAllocatedRtSlots) return;
    auto& sl = rt_pool_[s];
    if (sl.view || sl.image || sl.mem) {
        if (s >= 1u && s < kMaxRtSlots - 11u && sl.rt_va != 0ull) {
            if (++rt_struct_epoch_ == 0ull) rt_struct_epoch_ = 1ull;
        }
        RetiredRtImg rr{};
        rr.view = sl.view;
        rr.view_unorm = sl.view_unorm;
        rr.image = sl.image;
        rr.mem = sl.mem;
        rr.retire_frame = retire_frame;
        rr.extra_view1 = sl.view_e5b9g9r9;
        rr.extra_view2 = sl.view_r32_uint;
        rr.extra_view3 = sl.view_rgba_storage;
        rr.extra_view4 = sl.view_srgb;
        rr.extra_view5 = sl.view_r64_uint;
        rr.width = sl.width;
        rr.height = sl.height;
        rr.vk_fmt = sl.vk_fmt;
        rr.samples = sl.samples;
        rr.is_srgb = sl.is_srgb;
        rr.has_storage = (sl.samples <= 1u) && (tegra::RtVkFormatSupportsStorage(
            (sl.is_srgb && sl.view_unorm != VK_NULL_HANDLE) ? tegra::SrgbToUnormAlias(sl.vk_fmt) : sl.vk_fmt) ||
            sl.view_rgba_storage != VK_NULL_HANDLE);
        rr.arena_id = sl.arena_id;
        rr.arena_off = sl.arena_off;
        rr.arena_sz = sl.arena_sz;
        rr.swiz_table = sl.swiz_table;
        sl.swiz_table = nullptr;
        retired_rts_.push_back(rr);
        if (++desc_cache_epoch_ == 0) desc_cache_epoch_ = 1;
    } else {
        DestroySwizzledViewTable(sl.swiz_table);
    }
    sl = {};
}

void ParallelRecorder::ReapQuiescentRtArenaImages(uint64_t cur_rt_frame) {
    if (!ctx_ || !ctx_->device) return;
    uint64_t dm_free_bytes = 0;
    const bool have_dm = platform::GetCachedDmStats(&dm_free_bytes);
    const bool fat_slim_mode =
        (frame_hot_cfg_.sim_dm_ballast_mib > 0u) || (have_dm && dm_free_bytes < (1536ull << 20));
    const bool dm_tight = fat_slim_mode || (have_dm && dm_free_bytes < (2048ull << 20));
    const uint64_t ded_grace = dm_tight ? 3ull : 8ull;
    bool changed = false;
    bool retired_any = false;
    uint64_t live_arena_bytes = 0ull;
    for (uint32_t a = 0u; a < rt_arena_count_; ++a) {
        if (rt_arenas_[a].mem != VK_NULL_HANDLE) live_arena_bytes += rt_arenas_[a].alloc.TotalSize();
    }
    const bool pressure_reap =
        ((fat_slim_mode || (have_dm && dm_free_bytes < (2048ull << 20))) &&
         live_arena_bytes > (512ull << 20) && (cur_rt_frame % 16ull) == 0ull);
    const bool slot_pressure =
        ((rt_arena_count_ >= 16u || rt_pool_active_ >= 1024u) && (cur_rt_frame % 16ull) == 0ull);
    if (pressure_reap || slot_pressure) {
        const uint64_t large_rt_age = 24ull;
        const uint64_t small_age = 60ull;
        const uint64_t boot_small_age = 120ull;
        for (uint32_t rs = 1u; rs < rt_pool_active_; ++rs) {
            if (rs == g_constructing_rt_slot) continue;
            if (rt_pool_[rs].image != VK_NULL_HANDLE && rt_pool_[rs].arena_id >= 0) {
                const bool is_large = (rt_pool_[rs].width > 256u || rt_pool_[rs].height > 256u);
                if (is_large) {
                    if (rt_pool_[rs].CanReclaim(cur_rt_frame, large_rt_age)) {
                        RetireRtSlot(rs, cur_rt_frame);
                        changed = true;
                        retired_any = true;
                    }
                } else if (rt_pool_[rs].CanReclaim(cur_rt_frame,
                                                   rt_pool_[rs].arena_id >= 2 ? small_age : boot_small_age) ||
                           (slot_pressure && rt_pool_active_ >= 1024u &&
                            rt_pool_[rs].last_sampled_frame == 0ull &&
                            rt_pool_[rs].render_frame_count <= 2u &&
                            cur_rt_frame > rt_pool_[rs].last_render_frame + 600ull &&
                            cur_rt_frame > rt_pool_[rs].last_used_frame + 600ull)) {
                    RetireRtSlot(rs, cur_rt_frame);
                    changed = true;
                    retired_any = true;
                }
            }
        }
        while (rt_pool_active_ > 1u &&
               rt_pool_[rt_pool_active_ - 1u].image == VK_NULL_HANDLE &&
               rt_pool_[rt_pool_active_ - 1u].rt_va == 0ull) {
            --rt_pool_active_;
        }
        for (uint32_t ds = 0u; ds < depth_pool_active_; ++ds) {
            if (ds == g_constructing_dp_slot) continue;
            const auto& dl = depth_pool_[ds];
            if (dl.image != VK_NULL_HANDLE) {
                const bool is_static_shadow =
                    (dl.mip_levels > 1u || !dl.layer_mip_views.empty() ||
                     (dl.vk_fmt == VK_FORMAT_D16_UNORM && (dl.layers > 1u || dl.layer_stride > 0ull)));
                const uint64_t age = is_static_shadow
                    ? 120ull
                    : ((dl.arena_id < 0 && dl.arena_sz >= (64ull << 20)) ? 30ull : 60ull);
                if (dl.last_used_frame + age < cur_rt_frame) {
                    RetireDepthSlot(ds, cur_rt_frame);
                    changed = true;
                    retired_any = true;
                }
            }
        }
        const uint64_t aux_age = 24ull;
        for (uint32_t bs = 0u; bs < kMaxBcReinterpSlots; ++bs) {
            auto& bc = bc_reinterp_pool_[bs];
            if (bc.image != VK_NULL_HANDLE && bc.arena_id >= 0 &&
                bc.last_used_frame + aux_age < cur_rt_frame) {
                RetiredRtImg rr{};
                rr.view = bc.view;
                rr.image = bc.image;
                rr.mem = bc.mem;
                rr.retire_frame = cur_rt_frame;
                rr.arena_id = bc.arena_id;
                rr.arena_off = bc.arena_off;
                rr.arena_sz = bc.arena_sz;
                retired_rts_.push_back(rr);
                bc = {};
                changed = true;
                retired_any = true;
            }
        }
        for (uint32_t cs = 0u; cs < kMaxRtCropSlots; ++cs) {
            auto& cr = rt_crop_pool_[cs];
            if (cr.image != VK_NULL_HANDLE && cr.arena_id >= 0 &&
                cr.last_used_frame + aux_age < cur_rt_frame) {
                RetiredRtImg rr{};
                rr.view = cr.view;
                rr.image = cr.image;
                rr.mem = cr.mem;
                rr.retire_frame = cur_rt_frame;
                rr.arena_id = cr.arena_id;
                rr.arena_off = cr.arena_off;
                rr.arena_sz = cr.arena_sz;
                retired_rts_.push_back(rr);
                cr = {};
                changed = true;
                retired_any = true;
            }
        }
        if (retired_any) {
            if (++desc_cache_epoch_ == 0u) desc_cache_epoch_ = 1u;
            if (++rt_struct_epoch_ == 0ull) rt_struct_epoch_ = 1ull;
        }
    }
    if (!retired_rts_.empty()) {
        size_t w = 0;
        for (size_t i = 0; i < retired_rts_.size(); ++i) {
            auto& rr = retired_rts_[i];
            const uint64_t grace = (rr.arena_id >= 0) ? 3ull : ded_grace;
            if (rr.retire_frame + grace <= cur_rt_frame) {
                DestroyRetiredRt(rr);
                changed = true;
            } else {
                retired_rts_[w++] = rr;
            }
        }
        retired_rts_.resize(w);
    }
    if (!retired_depths_.empty()) {
        size_t w = 0;
        for (size_t i = 0; i < retired_depths_.size(); ++i) {
            auto& rd = retired_depths_[i];
            const uint64_t grace = (rd.arena_id >= 0) ? 3ull : ded_grace;
            if (rd.retire_frame + grace <= cur_rt_frame) {
                DestroyRetiredDepth(rd);
                changed = true;
            } else {
                if (w != i) retired_depths_[w] = std::move(rd);
                ++w;
            }
        }
        retired_depths_.resize(w);
    }
    if (!retired_vols_.empty()) {
        size_t w = 0;
        for (size_t i = 0; i < retired_vols_.size(); ++i) {
            auto& rv = retired_vols_[i];
            if (rv.retire_frame + ded_grace <= cur_rt_frame) {
                DestroyRetiredVol(rv);
                changed = true;
            } else {
                retired_vols_[w++] = rv;
            }
        }
        retired_vols_.resize(w);
    }
    if (changed) {
        if (++desc_cache_epoch_ == 0) desc_cache_epoch_ = 1;
    }
    // Release overflow arenas [2..N-1] that stayed completely empty across the hysteresis window.
    const uint64_t hold_frames =
        (have_dm && dm_free_bytes < (1024ull << 20))
            ? 0ull
            : ((have_dm && dm_free_bytes < (2048ull << 20))
                   ? 4ull
                   : ((have_dm && dm_free_bytes < (2560ull << 20)) ? 30ull : 120ull));
    bool freed_arena = false;
    for (uint32_t a = 2u; a < rt_arena_count_; ++a) {
        auto& ar = rt_arenas_[a];
        if (ar.mem != VK_NULL_HANDLE && ar.alloc.UsedBytes() == 0ull && ar.large_count == 0u) {
            if (ar.empty_since_frame == 0ull) ar.empty_since_frame = cur_rt_frame;
            if (cur_rt_frame >= ar.empty_since_frame + hold_frames) {
                ctx_->FreeMemory(ctx_->device, ar.mem, nullptr);
                ar.mem = VK_NULL_HANDLE;
                ar.mem_type = UINT32_MAX;
                ar.alloc.Init(0);
                ar.empty_since_frame = 0ull;
                freed_arena = true;
            }
        }
    }
    if (freed_arena) {
        while (rt_arena_count_ > 2u && rt_arenas_[rt_arena_count_ - 1u].mem == VK_NULL_HANDLE) {
            --rt_arena_count_;
        }
        SyncRtArenaMemoryAccount();
    }
}

bool ParallelRecorder::AllocRtMemory(uint64_t size, uint64_t align, uint32_t mem_type,
                                     VkDeviceMemory* out_mem, int32_t* out_arena_id,
                                     uint64_t* out_arena_off, uint64_t* out_arena_sz,
                                     bool persistent_hint) {
    if (!ctx_ || !ctx_->device || size == 0) return false;
    const uint64_t eff_align = (align > 65536ull) ? align : 65536ull;
    const uint64_t eff_size = (size + 65535ull) & ~65535ull;
    if (eff_size > kRtArenaBytes) return false;
    const bool jumbo_rt = (eff_size >= 64ull * 1024 * 1024);
    const bool large_rt = (eff_size >= 32ull * 1024 * 1024);
    constexpr uint64_t kJumboTopReserve = AttachmentReserve::kSpan;
    auto lend_reserve = [&](uint32_t keep) {
        // Never allow persistent compact/atlas candidates into Arena[0..1]'s top 84 MiB
        // jumbo reserve, otherwise jumbo 4096x4096 shadow atlases cannot reclaim it and OOM.
        if (jumbo_rt || persistent_hint) return false;
        AttachmentReserve reserve;
        for (uint32_t a = 0; a < AttachmentReserve::kCount && a < rt_arena_count_; ++a) {
            auto& ar = rt_arenas_[a];
            if (ar.mem && ar.mem_type == mem_type && !ar.large_count) reserve.pools[a] = &ar.alloc;
        }
        uint64_t off = 0;
        const int a = reserve.TryAllocate(eff_size, eff_align, keep, off);
        if (a < 0) return false;
        *out_mem = rt_arenas_[a].mem;
        *out_arena_id = a;
        *out_arena_off = off;
        *out_arena_sz = eff_size;
        SyncRtArenaMemoryAccount();
        return true;
    };
    // Keep the top of the boot arenas available for large atlases in the
    // normal path. Only actual demand under pressure may borrow these spans.
    auto small_ceil_for = [&](uint32_t a) -> uint64_t {
        const uint64_t arena_tot = (a < rt_arena_count_) ? rt_arenas_[a].alloc.TotalSize() : 0ull;
        if (a <= 1u && arena_tot >= 128ull * 1024 * 1024 && rt_arenas_[a].large_count == 0u) {
            return arena_tot - kJumboTopReserve;
        }
        return arena_tot;
    };
    auto try_existing = [&]() -> bool {
        auto try_arena_top = [&](uint32_t a) -> bool {
            if (a >= rt_arena_count_ || rt_arenas_[a].mem == VK_NULL_HANDLE || rt_arenas_[a].mem_type != mem_type) {
                return false;
            }
            uint64_t off = 0;
            if (rt_arenas_[a].alloc.AllocTop(eff_size, eff_align, &off)) {
                rt_arenas_[a].empty_since_frame = 0ull;
                if (jumbo_rt) ++rt_arenas_[a].large_count;
                *out_mem = rt_arenas_[a].mem;
                *out_arena_id = static_cast<int32_t>(a);
                *out_arena_off = off;
                *out_arena_sz = eff_size;
                SyncRtArenaMemoryAccount();
                return true;
            }
            return false;
        };
        auto try_arena_below = [&](uint32_t a, uint64_t ceil_a) -> bool {
            if (a >= rt_arena_count_ || rt_arenas_[a].mem == VK_NULL_HANDLE || rt_arenas_[a].mem_type != mem_type) {
                return false;
            }
            const uint64_t arena_tot = rt_arenas_[a].alloc.TotalSize();
            if (arena_tot == 0ull) return false;
            uint64_t off = 0;
            const bool ok = (ceil_a < arena_tot)
                                ? rt_arenas_[a].alloc.AllocBelow(eff_size, eff_align, ceil_a, &off)
                                : rt_arenas_[a].alloc.Alloc(eff_size, eff_align, &off);
            if (ok) {
                rt_arenas_[a].empty_since_frame = 0ull;
                *out_mem = rt_arenas_[a].mem;
                *out_arena_id = static_cast<int32_t>(a);
                *out_arena_off = off;
                *out_arena_sz = eff_size;
                SyncRtArenaMemoryAccount();
                return true;
            }
            return false;
        };
        // Fill permanent pools first for small / persistent compact RTs so they never pin
        // overflow arenas; route large (>2 MiB) transient non-persistent RTs to overflow
        // arenas first so Arena[0..1]'s bottom 88 MiB stays open for persistent atlases.
        const bool prefer_ovf_first = (!jumbo_rt && !large_rt && !persistent_hint && eff_size > (2ull << 20));
        if (jumbo_rt) {
            if (try_arena_top(1u) || try_arena_top(0u)) return true;
        } else {
            if (large_rt) {
                for (uint32_t a = 0; a < 2u && a < rt_arena_count_; ++a) {
                    if (small_ceil_for(a) == rt_arenas_[a].alloc.TotalSize() && try_arena_top(a)) return true;
                }
            }
            if (!prefer_ovf_first) {
                for (uint32_t a = 0; a < 2u && a < rt_arena_count_; ++a) {
                    if (try_arena_below(a, small_ceil_for(a))) return true;
                }
                if (!persistent_hint && eff_size <= (4ull << 20) && lend_reserve(1)) return true;
            }
        }
        AttachmentPlacement choice;
        for (uint32_t a = 2; a < rt_arena_count_; ++a) {
            const auto& ar = rt_arenas_[a];
            if (ar.mem && ar.mem_type == mem_type)
                choice.Consider(static_cast<int>(a), ar.alloc, eff_size, eff_align, large_rt);
        }
        if (choice.arena < 0) {
            if (prefer_ovf_first) {
                for (uint32_t a = 0; a < 2u && a < rt_arena_count_; ++a) {
                    if (try_arena_below(a, small_ceil_for(a))) return true;
                }
            }
            return false;
        }
        auto& ar = rt_arenas_[choice.arena];
        if (!ar.alloc.ReserveAt(choice.offset, eff_size)) return false;
        ar.empty_since_frame = 0;
        if (jumbo_rt) ++ar.large_count;
        *out_mem = ar.mem;
        *out_arena_id = choice.arena;
        *out_arena_off = choice.offset;
        *out_arena_sz = eff_size;
        SyncRtArenaMemoryAccount();
        return true;
    };

    if (try_existing()) return true;

    // Reclaim any GPU-quiescent (+3 frames, > kFramesInFlight=2) retired arena images with zero stalls.
    const uint64_t cf = gpu_submit_seq_ + 1ull;
    ReapQuiescentRtArenaImages(cf);
    if (try_existing()) return true;

    // Borrow the unused top 84 MiB of Arena[0] / Arena[2] (keeping 1 intact 84 MiB jumbo reserve
    // in Arena[1]) BEFORE spawning 64-128 MiB overflow arenas [3..N-1], avoiding +168 MiB of
    // stranded boot-arena headroom.
    if (lend_reserve(1)) return true;

    // Retire genuinely GPU-quiescent stale large transient RTs (>0.4s) and depths (>0.27s; or >4 frames
    // for competing >=64 MiB jumbo shadow atlases) back into RtMemoryArena while strictly protecting
    // <=256x256 baked LUT/GI/shadow RTs & D16 shadow arrays.
    auto retire_stale_arena_slots = [&](uint64_t rt_age, uint64_t dp_age, uint64_t jumbo_dp_age,
                                        bool retire_overflow_small = false) -> bool {
        bool any = false;
        for (uint32_t rs = 1u; rs < rt_pool_active_; ++rs) {
            if (rt_pool_[rs].image != VK_NULL_HANDLE && rt_pool_[rs].arena_id >= 0) {
                const bool is_large = (rt_pool_[rs].width > 256u || rt_pool_[rs].height > 256u);
                if (is_large) {
                    if (rt_pool_[rs].CanReclaim(cf, rt_age)) {
                        RetireRtSlot(rs, rt_pool_[rs].last_used_frame);
                        any = true;
                    }
                } else if (retire_overflow_small && rt_pool_[rs].arena_id >= 2) {
                    const uint64_t sm_age = (rt_arena_count_ >= 20u) ? 16ull : 30ull;
                    if (rt_pool_[rs].CanReclaim(cf, sm_age)) {
                        RetireRtSlot(rs, rt_pool_[rs].last_used_frame);
                        any = true;
                    }
                }
            }
        }
        for (uint32_t ds = 0u; ds < depth_pool_active_; ++ds) {
            const auto& dl = depth_pool_[ds];
            if (dl.image != VK_NULL_HANDLE && dl.arena_id >= 0) {
                const bool is_static_shadow =
                    (dl.mip_levels > 1u || !dl.layer_mip_views.empty() ||
                     (dl.vk_fmt == VK_FORMAT_D16_UNORM && (dl.layers > 1u || dl.layer_stride > 0ull)));
                const uint64_t base_age = (dl.arena_sz >= 64ull * 1024 * 1024) ? jumbo_dp_age : dp_age;
                const uint64_t age = is_static_shadow ? std::max<uint64_t>(base_age, 90ull) : base_age;
                if (dl.last_used_frame + age < cf) {
                    RetireDepthSlot(ds, dl.last_used_frame);
                    any = true;
                }
            }
        }
        const uint64_t aux_age = (rt_age < 3ull) ? 3ull : rt_age;
        for (uint32_t bs = 0u; bs < kMaxBcReinterpSlots; ++bs) {
            auto& bc = bc_reinterp_pool_[bs];
            if (bc.image != VK_NULL_HANDLE && bc.arena_id >= 0 &&
                bc.last_used_frame + aux_age < cf) {
                RetiredRtImg rr{};
                rr.view = bc.view;
                rr.image = bc.image;
                rr.mem = bc.mem;
                rr.retire_frame = bc.last_used_frame;
                rr.arena_id = bc.arena_id;
                rr.arena_off = bc.arena_off;
                rr.arena_sz = bc.arena_sz;
                retired_rts_.push_back(rr);
                bc = {};
                any = true;
            }
        }
        for (uint32_t cs = 0u; cs < kMaxRtCropSlots; ++cs) {
            auto& cr = rt_crop_pool_[cs];
            if (cr.image != VK_NULL_HANDLE && cr.arena_id >= 0 &&
                cr.last_used_frame + aux_age < cf) {
                RetiredRtImg rr{};
                rr.view = cr.view;
                rr.image = cr.image;
                rr.mem = cr.mem;
                rr.retire_frame = cr.last_used_frame;
                rr.arena_id = cr.arena_id;
                rr.arena_off = cr.arena_off;
                rr.arena_sz = cr.arena_sz;
                retired_rts_.push_back(rr);
                cr = {};
                any = true;
            }
        }
        if (any) {
            if (++desc_cache_epoch_ == 0) desc_cache_epoch_ = 1;
        }
        return any;
    };
    if (retire_stale_arena_slots(24ull, 16ull, jumbo_rt ? 3ull : 16ull)) {
        ReapQuiescentRtArenaImages(cf);
        if (try_existing()) return true;
    }

    auto add_chunk = [&](uint64_t chunk_bytes, uint32_t slot_limit = kRtArenaBudget) -> bool {
        if (chunk_bytes < eff_size) return false;
        uint32_t reuse_idx = UINT32_MAX;
        for (uint32_t a = 2u; a < std::min(rt_arena_count_, slot_limit); ++a) {
            if (rt_arenas_[a].mem == VK_NULL_HANDLE) {
                reuse_idx = a;
                break;
            }
        }
        if (reuse_idx == UINT32_MAX && rt_arena_count_ >= slot_limit) return false;
        VkMemoryAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        ai.allocationSize = chunk_bytes;
        ai.memoryTypeIndex = mem_type;
        VkDeviceMemory mem = VK_NULL_HANDLE;
        const bool extra = rt_arena_count_ >= 2u && chunk_bytes > eff_size;
        if (ctx_->AllocateMemory(ctx_->device, &ai, nullptr, &mem, extra) != VK_SUCCESS || mem == VK_NULL_HANDLE) {
            return false;
        }
        const uint32_t idx = (reuse_idx != UINT32_MAX) ? reuse_idx : rt_arena_count_++;
        rt_arenas_[idx].mem = mem;
        rt_arenas_[idx].mem_type = mem_type;
        rt_arenas_[idx].alloc.Init(chunk_bytes);
        rt_arenas_[idx].large_count = 0;
        rt_arenas_[idx].empty_since_frame = 0ull;
        SyncRtArenaMemoryAccount();
        platform::Log("gpu_rec: RtMemoryArena[%u] reserved %.0f MiB (mt=%u)",
                      idx, static_cast<double>(chunk_bytes) / (1024.0 * 1024.0), mem_type);
        return true;
    };
    auto cur_rt_arena_bytes = [&]() -> uint64_t {
        uint64_t total = 0ull;
        for (uint32_t a = 0u; a < rt_arena_count_; ++a) {
            if (rt_arenas_[a].mem != VK_NULL_HANDLE) total += rt_arenas_[a].alloc.TotalSize();
        }
        return total;
    };

#ifndef MARIACHII_HOST_BUILD
    // Pre-reserve 2x 128 MiB = 256 MiB contiguous Direct Memory at boot while DM is unfragmented
    // (matching FreeRtMemory's 2-arena permanent baseline). Overflow arenas allocate on
    // demand in pressure-sized chunks up to kSoftRtArenaBytes (576 MiB)
    // before forcing stale-slot reuse, and return cleanly to Direct Memory once idle.
    if (rt_arena_count_ == 0) {
        (void)add_chunk(kRtArenaBytes);
        (void)add_chunk(kRtArenaBytes);
        if (try_existing()) return true;
    }
    if (rt_arena_count_ < kMaxRtArenas) {
        tex_cache_.ReapRetired();
        tex_cache_.ReleaseEmptySlabs(false, 16u);
    }
#endif
    uint64_t available = UINT64_MAX, largest = UINT64_MAX;
    (void)platform::GetCachedDmStats(&available, &largest);
    const uint64_t overflow_sz = AttachmentPlacement::Growth(eff_size, kRtArenaBytes, available, largest);
    const uint32_t slots = overflow_sz < kRtArenaBytes / 2 ? kMaxRtArenas : kRtArenaBudget;
    if (rt_arena_count_ >= 16u &&
        retire_stale_arena_slots(24ull, 16ull, 2ull, /*retire_overflow_small=*/true)) {
        ReapQuiescentRtArenaImages(cf);
        if (try_existing()) return true;
    }
    const uint64_t consolidated_sz =
        (rt_arena_count_ >= 16u && overflow_sz < kRtArenaBytes / 2)
            ? std::min<uint64_t>(kRtArenaBytes / 2, std::max<uint64_t>(overflow_sz, 32ull << 20))
            : overflow_sz;
    auto grow = [&](uint64_t budget) {
        const uint64_t live = cur_rt_arena_bytes();
        if (live >= budget || eff_size > budget - live) return false;
        if (consolidated_sz > overflow_sz && consolidated_sz <= budget - live &&
            add_chunk(consolidated_sz, slots)) {
            return try_existing();
        }
        if (overflow_sz <= budget - live && add_chunk(overflow_sz, slots)) return try_existing();
        // A smaller request can succeed even if the driver cannot assemble
        // a whole arena, but never spawn <16 MiB micro-arenas out of the arena budget.
        return overflow_sz != eff_size && eff_size >= (16ull << 20) && add_chunk(eff_size, slots) && try_existing();
    };
    const bool fat_slim_mode = (frame_hot_cfg_.sim_dm_ballast_mib > 0u) || (available < (1536ull << 20));
    const bool fat_slim_pressure = fat_slim_mode || (available < (2560ull << 20));
    const uint64_t pressure_soft_bytes =
        (fat_slim_pressure && kSoftRtArenaBytes > (512ull << 20))
            ? (512ull << 20)
            : kSoftRtArenaBytes;
    if (grow(pressure_soft_bytes)) return true;

    if (lend_reserve(0)) return true;

    if (retire_stale_arena_slots(24ull, 16ull, 2ull, rt_arena_count_ >= 16u)) {
        ReapQuiescentRtArenaImages(cf);
        if (try_existing()) return true;
    }
    if (pressure_soft_bytes < kSoftRtArenaBytes && grow(kSoftRtArenaBytes)) return true;

    // Retire GPU-quiescent (>=16 frames) transient RTs/depths before crossing kSoftRtArenaBytes (576 MiB).
    if (retire_stale_arena_slots(16ull, 16ull, 2ull, fat_slim_pressure)) {
        ReapQuiescentRtArenaImages(cf);
        if (try_existing()) return true;
    }
    // Under Fat/Slim pressure, cap overflow growth at 7 arenas (896 MiB) matching v21
    // while keeping active spikes pooled without thrashing active arena slots.
    const uint64_t hard_budget =
        fat_slim_pressure
            ? (7ull * kRtArenaBytes)
            : (static_cast<uint64_t>(kRtArenaBudget) * kRtArenaBytes);
    if (grow(hard_budget)) return true;
    if (jumbo_rt) {
        // Evict any quiescent RTs/depths that previously spilled into Arena[0..1]'s top 84 MiB
        // jumbo reserve (including stale <=256x256 slots >0.4s old) so 4096x4096 shadow atlases never OOM.
        const uint64_t jumbo_floor = (kRtArenaBytes > kJumboTopReserve) ? (kRtArenaBytes - kJumboTopReserve) : 0ull;
        bool evicted_spill = false;
        for (uint32_t rs = 1u; rs < rt_pool_active_; ++rs) {
            const auto& sl = rt_pool_[rs];
            if (sl.image != VK_NULL_HANDLE && sl.arena_id >= 0 && sl.arena_id <= 1 &&
                sl.arena_off + sl.arena_sz > jumbo_floor) {
                const uint64_t min_age = (sl.width > 256u || sl.height > 256u) ? 2ull : 24ull;
                if (sl.CanReclaim(cf, min_age)) {
                    RetireRtSlot(rs, sl.last_used_frame);
                    evicted_spill = true;
                }
            }
        }
        for (uint32_t ds = 0u; ds < depth_pool_active_; ++ds) {
            const auto& dl = depth_pool_[ds];
            if (dl.image != VK_NULL_HANDLE && dl.arena_id >= 0 && dl.arena_id <= 1 &&
                dl.arena_off + dl.arena_sz > jumbo_floor) {
                const bool is_static_shadow =
                    (dl.mip_levels > 1u || !dl.layer_mip_views.empty() ||
                     (dl.vk_fmt == VK_FORMAT_D16_UNORM && (dl.layers > 1u || dl.layer_stride > 0ull)));
                const uint64_t min_age = is_static_shadow ? 45ull : 2ull;
                if (dl.last_used_frame + min_age < cf) {
                    RetireDepthSlot(ds, dl.last_used_frame);
                    evicted_spill = true;
                }
            }
        }
        if (evicted_spill) {
            ReapQuiescentRtArenaImages(cf);
            if (try_existing()) return true;
        }
    }
    if (lend_reserve(0)) return true;
    return false;
}

bool ParallelRecorder::EnsureRtSlotSize(uint32_t s, uint32_t w, uint32_t h, VkFormat want_fmt, bool allow_pool_evict, uint8_t want_samples) {
    if (s >= kAllocatedRtSlots) return false;
    const uint8_t eff_samples = (want_samples == 2u || want_samples == 4u || want_samples == 8u) ? want_samples : 1u;
    if (w == 0u) w = kRtWidth;
    if (h == 0u) h = kRtHeight;
    const uint32_t hw_max_dim = (ctx_ && ctx_->max_image_dim_2d >= 4096u) ? ctx_->max_image_dim_2d : 4096u;
    const uint32_t max_w = (kMaxRtDimW < hw_max_dim) ? kMaxRtDimW : hw_max_dim;
    const uint32_t max_h = (kMaxRtDimH < hw_max_dim) ? kMaxRtDimH : hw_max_dim;
    if (w > max_w) w = max_w;
    if (h > max_h) h = max_h;
    // Slot zero is the full-size output when a present stays offscreen, even
    // on a console with WSI. The readback and replay both reserve four bytes
    // per pixel. Only guest targets may default to half-float color.
    const VkFormat slot_fmt = s == 0 ? rt_format_ :
        (want_fmt != VK_FORMAT_UNDEFINED ? want_fmt : VK_FORMAT_R16G16B16A16_SFLOAT);
    const bool want_srgb = tegra::IsVkFormatSrgb(slot_fmt);
    const bool want_e5 = (eff_samples == 1u) && (slot_fmt == VK_FORMAT_B10G11R11_UFLOAT_PACK32);
    const bool want_r32 = (eff_samples == 1u) && (slot_fmt == VK_FORMAT_B10G11R11_UFLOAT_PACK32 ||
                           slot_fmt == VK_FORMAT_R8G8B8A8_UNORM ||
                           slot_fmt == VK_FORMAT_R8G8B8A8_SRGB ||
                           slot_fmt == VK_FORMAT_B8G8R8A8_UNORM ||
                           slot_fmt == VK_FORMAT_B8G8R8A8_SRGB ||
                           slot_fmt == VK_FORMAT_A2B10G10R10_UNORM_PACK32 ||
                           slot_fmt == VK_FORMAT_R16G16_SFLOAT ||
                           slot_fmt == VK_FORMAT_R16G16_UNORM ||
                           slot_fmt == VK_FORMAT_R32_SFLOAT);
    auto& sl = rt_pool_[s];
    if (sl.image != VK_NULL_HANDLE && sl.width == w && sl.height == h && sl.samples == eff_samples) {
        if (sl.vk_fmt == slot_fmt) return true;
        if (sl.is_srgb && sl.view_unorm != VK_NULL_HANDLE &&
            tegra::SrgbToUnormAlias(sl.vk_fmt) == slot_fmt) {
            return true;
        }
    }
    if (s >= 1u && s < kMaxRtSlots - 11u) {
        if (++rt_struct_epoch_ == 0ull) rt_struct_epoch_ = 1ull;
    }
    if (sl.image != VK_NULL_HANDLE || sl.mem != VK_NULL_HANDLE) {
        // Defer destruction by 4 frames instead of stalling the whole GPU via DeviceWaitIdle!
        RetiredRtImg rr{};
        rr.view = sl.view;
        rr.view_unorm = sl.view_unorm;
        rr.image = sl.image;
        rr.mem = sl.mem;
        rr.retire_frame = gpu_submit_seq_ + 1ull;
        rr.extra_view1 = sl.view_e5b9g9r9;
        rr.extra_view2 = sl.view_r32_uint;
        rr.extra_view3 = sl.view_rgba_storage;
        rr.extra_view4 = sl.view_srgb;
        rr.extra_view5 = sl.view_r64_uint;
        rr.width = sl.width;
        rr.height = sl.height;
        rr.vk_fmt = sl.vk_fmt;
        rr.samples = sl.samples;
        rr.is_srgb = sl.is_srgb;
        rr.has_storage = (sl.samples <= 1u) && (tegra::RtVkFormatSupportsStorage(
            (sl.is_srgb && sl.view_unorm != VK_NULL_HANDLE) ? tegra::SrgbToUnormAlias(sl.vk_fmt) : sl.vk_fmt) ||
            sl.view_rgba_storage != VK_NULL_HANDLE);
        rr.arena_id = sl.arena_id;
        rr.arena_off = sl.arena_off;
        rr.arena_sz = sl.arena_sz;
        rr.swiz_table = sl.swiz_table;
        sl.swiz_table = nullptr;
        retired_rts_.push_back(rr);
        if (++desc_cache_epoch_ == 0) desc_cache_epoch_ = 1;
    } else {
        DestroySwizzledViewTable(sl.swiz_table);
    }
    sl.view_srgb = VK_NULL_HANDLE;
    sl.view_rgba_storage = VK_NULL_HANDLE;
    sl.view_r64_uint = VK_NULL_HANDLE;
    sl.view_r32_uint = VK_NULL_HANDLE;
    sl.view_e5b9g9r9 = VK_NULL_HANDLE;
    sl.view_unorm = VK_NULL_HANDLE;
    sl.view = VK_NULL_HANDLE;
    sl.image = VK_NULL_HANDLE;
    sl.mem = VK_NULL_HANDLE;
    sl.tex = {};
    sl.tex_unorm = {};
    sl.tex_e5b9g9r9 = {};
    sl.tex_r32_uint = {};
    sl.tex_r64_uint = {};
    sl.tex_rgba_storage = {};
    sl.tex_srgb = {};
    sl.layout = VK_IMAGE_LAYOUT_UNDEFINED;
    sl.ever_rendered = false;
    sl.created_frame = 0;
    sl.render_frame_count = 0;
    sl.width = 0;
    sl.height = 0;
    sl.vk_fmt = VK_FORMAT_R16G16B16A16_SFLOAT;
    sl.samples = 1;
    sl.is_srgb = false;
    sl.arena_id = -1; sl.arena_off = 0; sl.arena_sz = 0;

    // Fast path: recycle an identical GPU-quiescent RT image from retired_rts_ with zero Vulkan allocs
    // (eliminates Direct Memory fragmentation & vkAllocateMemory latency during dynamic-res shifts!).
    const uint64_t cur_rt_frame = gpu_submit_seq_ + 1ull;
    const VkFormat unorm_alias = want_srgb ? tegra::SrgbToUnormAlias(slot_fmt) : VK_FORMAT_UNDEFINED;
    const VkFormat srgb_alias = (!want_srgb && eff_samples == 1u) ? tegra::UnormToSrgbAlias(slot_fmt) : VK_FORMAT_UNDEFINED;
    const VkFormat img_base_fmt = (want_srgb && unorm_alias != VK_FORMAT_UNDEFINED) ? unorm_alias : slot_fmt;
    const bool want_rgba_storage = (eff_samples == 1u) && (img_base_fmt == VK_FORMAT_B8G8R8A8_UNORM);
    const bool want_srgb_alias = (srgb_alias != VK_FORMAT_UNDEFINED);
    const bool want_storage = (eff_samples == 1u) &&
                              (tegra::RtVkFormatSupportsStorage(img_base_fmt) || want_rgba_storage);
    const bool want_r64 = want_storage && ctx_->has_image_atomic_int64 &&
                          (SurfaceFormatBpp(img_base_fmt) == 8u);
    for (size_t ri = 0; ri < retired_rts_.size(); ++ri) {
        auto& rr = retired_rts_[ri];
        if (rr.retire_frame + 3ull <= cur_rt_frame &&
            rr.image != VK_NULL_HANDLE && rr.mem != VK_NULL_HANDLE && rr.view != VK_NULL_HANDLE &&
            rr.width == w && rr.height == h && rr.vk_fmt == slot_fmt && rr.samples == eff_samples &&
            rr.is_srgb == want_srgb && rr.has_storage == want_storage &&
            (!want_srgb || rr.view_unorm != VK_NULL_HANDLE || tegra::SrgbToUnormAlias(slot_fmt) == VK_FORMAT_UNDEFINED) &&
            (!want_e5 || rr.extra_view1 != VK_NULL_HANDLE) &&
            (!want_r32 || rr.extra_view2 != VK_NULL_HANDLE) &&
            (!want_rgba_storage || rr.extra_view3 != VK_NULL_HANDLE) &&
            (!want_srgb_alias || rr.extra_view4 != VK_NULL_HANDLE) &&
            (!want_r64 || rr.extra_view5 != VK_NULL_HANDLE)) {
            sl.image = rr.image;
            sl.mem = rr.mem;
            sl.view = rr.view;
            sl.view_unorm = rr.view_unorm;
            sl.view_e5b9g9r9 = rr.extra_view1;
            sl.view_r32_uint = rr.extra_view2;
            sl.view_rgba_storage = rr.extra_view3;
            sl.view_srgb = rr.extra_view4;
            sl.view_r64_uint = rr.extra_view5;
            sl.arena_id = rr.arena_id;
            sl.arena_off = rr.arena_off;
            sl.arena_sz = rr.arena_sz;
            DestroySwizzledViewTable(rr.swiz_table);
            retired_rts_[ri] = retired_rts_.back();
            retired_rts_.pop_back();
            sl.width = w;
            sl.height = h;
            sl.vk_fmt = slot_fmt;
            sl.samples = eff_samples;
            sl.is_srgb = want_srgb;
            sl.tex = {};
            sl.tex.gpu_va = sl.rt_va; sl.tex.width = w; sl.tex.height = h;
            sl.tex.image = sl.image; sl.tex.memory = sl.mem; sl.tex.view = sl.view;
            if (sl.view_unorm != VK_NULL_HANDLE) {
                sl.tex_unorm = sl.tex;
                sl.tex_unorm.view = sl.view_unorm;
            }
            if (sl.view_e5b9g9r9 != VK_NULL_HANDLE) {
                sl.tex_e5b9g9r9 = sl.tex;
                sl.tex_e5b9g9r9.view = sl.view_e5b9g9r9;
            }
            if (sl.view_r32_uint != VK_NULL_HANDLE) {
                sl.tex_r32_uint = sl.tex;
                sl.tex_r32_uint.view = sl.view_r32_uint;
            }
            if (sl.view_r64_uint != VK_NULL_HANDLE) {
                sl.tex_r64_uint = sl.tex;
                sl.tex_r64_uint.view = sl.view_r64_uint;
            }
            if (sl.view_rgba_storage != VK_NULL_HANDLE) {
                sl.tex_rgba_storage = sl.tex;
                sl.tex_rgba_storage.view = sl.view_rgba_storage;
            }
            if (sl.view_srgb != VK_NULL_HANDLE) {
                sl.tex_srgb = sl.tex;
                sl.tex_srgb.view = sl.view_srgb;
            }
            sl.layout = VK_IMAGE_LAYOUT_UNDEFINED;
            sl.ever_rendered = false;
            sl.created_frame = 0;
            sl.render_frame_count = 0;
            return true;
        }
    }

    VkImageCreateInfo ici{};
    ici.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    // Create sRGB RTs with a UNORM base format + MUTABLE_FORMAT_BIT so sl.view (sRGB) applies
    // hardware Linear->sRGB encoding on render AND CmdBlitImage to the UNORM WSI swapchain
    // preserves the sRGB-encoded bytes without double-linearizing!
    // Also set MUTABLE_FORMAT_BIT on B10G11R11 RTs (E5B9G9R9 view), 32-bit RTs (R32_UINT view),
    // BGRA8 RTs (R8G8B8A8_UNORM compute storage alias), and UNORM RGBA8/BGRA8 RTs (sRGB view alias).
    ici.flags = (want_srgb || want_srgb_alias || want_rgba_storage || want_e5 || want_r32 || want_r64)
                    ? static_cast<VkImageCreateFlags>(VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT)
                    : 0u;
    if ((want_srgb || want_srgb_alias || want_rgba_storage || want_r64) && want_storage) {
        ici.flags |= static_cast<VkImageCreateFlags>(VK_IMAGE_CREATE_EXTENDED_USAGE_BIT);
    }
    ici.imageType = VK_IMAGE_TYPE_2D;
    ici.format = img_base_fmt;
    ici.extent = {w, h, 1};
    ici.mipLevels = 1;
    ici.arrayLayers = 1;
    ici.samples = static_cast<VkSampleCountFlagBits>(eff_samples);
    ici.tiling = VK_IMAGE_TILING_OPTIMAL;
    ici.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                (want_storage ? static_cast<VkImageUsageFlags>(VK_IMAGE_USAGE_STORAGE_BIT) : 0u);
    ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    if (ctx_->CreateImage(ctx_->device, &ici, nullptr, &sl.image) != VK_SUCCESS) {
        if ((ici.usage & VK_IMAGE_USAGE_STORAGE_BIT) != 0u) {
            ici.usage &= ~VK_IMAGE_USAGE_STORAGE_BIT;
            if (ctx_->CreateImage(ctx_->device, &ici, nullptr, &sl.image) != VK_SUCCESS) return false;
        } else {
            return false;
        }
    }
    ConstructingSlotGuard rt_slot_guard(g_constructing_rt_slot, s);
    sl.last_used_frame = gpu_submit_seq_ + 1ull;
    VkMemoryRequirements req{};
    ctx_->GetImageMemoryRequirements(ctx_->device, sl.image, &req);
    const uint32_t mem_type = ctx_->FindMemoryType(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (mem_type == UINT32_MAX) {
        ctx_->DestroyImage(ctx_->device, sl.image, nullptr);
        sl.image = VK_NULL_HANDLE;
        return false;
    }
    VkMemoryAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = mem_type;
    const bool rt_persistent_hint = RtSlot::IsCompactShape(w, h, slot_fmt);
    auto try_alloc_rt_mem = [&]() -> bool {
        if (AllocRtMemory(req.size, req.alignment, mem_type, &sl.mem, &sl.arena_id, &sl.arena_off, &sl.arena_sz,
                          rt_persistent_hint)) {
            return true;
        }
        sl.arena_id = -1; sl.arena_off = 0; sl.arena_sz = 0;
        if (ctx_->AllocateMemory(ctx_->device, &ai, nullptr, &sl.mem) == VK_SUCCESS) {
            GlobalDedicatedMemAccount().AddDepth(sl.mem, req.size);
            return true;
        }
        return false;
    };
    if (!try_alloc_rt_mem()) {
        const uint64_t cf = gpu_submit_seq_ + 1ull;
        auto reap_all_retired_rts = [&]() {
            if (!retired_rts_.empty()) {
                for (auto& rr : retired_rts_) {
                    DestroyRetiredRt(rr);
                }
                retired_rts_.clear();
                if (++desc_cache_epoch_ == 0) desc_cache_epoch_ = 1;
            }
        };
        if (oom_sweep_frame_ != cf) {
            ctx_->LockQueue();
            ctx_->WaitDevice();
            ctx_->UnlockQueue();
            reap_all_retired_rts();
            ReapAllRetiredDepths();
            ReapAllRetiredVols();
            tex_cache_.ReapAllRetired();
            tex_cache_.ReleaseEmptySlabs(false);
        } else {
            // DeviceWaitIdle already ran earlier during this ResolveFrame(cf) before RecordFrame(cf).
            reap_all_retired_rts();
            ReapAllRetiredDepths();
            ReapAllRetiredVols();
        }
        if (!try_alloc_rt_mem()) {
            if (allow_pool_evict && oom_sweep_frame_ != cf) {
                tex_cache_.EvictStale(240u);
                tex_cache_.ReapAllRetired();
                tex_cache_.ReleaseEmptySlabs(false);
            }
            if (!try_alloc_rt_mem() && allow_pool_evict && oom_sweep_frame_ != cf) {
                oom_sweep_frame_ = cf;
                ctx_->LockQueue();
                ctx_->WaitDevice();
                ctx_->UnlockQueue();
                const uint32_t max_rt_evict = (rt_pool_active_ < kMaxRtSlots - 11u) ? rt_pool_active_ : (kMaxRtSlots - 11u);
                for (uint32_t rs = 1u; rs < max_rt_evict; ++rs) {
                    if (rs == s || rt_pool_[rs].image == VK_NULL_HANDLE) continue;
                    if (rt_pool_[rs].CanReclaim(cf, 16ull)) {
                        DestroyRtSlotImmediate(rs);
                    }
                }
                for (uint32_t ds = 0u; ds < depth_pool_active_; ++ds) {
                    const auto& dl = depth_pool_[ds];
                    if (dl.image == VK_NULL_HANDLE) continue;
                    const bool is_static_shadow =
                        (dl.mip_levels > 1u || !dl.layer_mip_views.empty() ||
                         (dl.vk_fmt == VK_FORMAT_D16_UNORM && (dl.layers > 1u || dl.layer_stride > 0ull)));
                    if (dl.last_used_frame + (is_static_shadow ? 90ull : 16ull) < cf) {
                        DestroyDepthSlot(ds);
                    }
                }
                while (depth_pool_active_ > 0u && depth_pool_[depth_pool_active_ - 1u].zeta_va == 0 &&
                       depth_pool_[depth_pool_active_ - 1u].image == VK_NULL_HANDLE) {
                    --depth_pool_active_;
                }
                for (uint32_t vs = 0u; vs < vol_pool_active_; ++vs) {
                    if (vol_pool_[vs].IsTransientLarge() &&
                        vol_pool_[vs].last_used_frame + 16ull < cf) {
                        DestroyVolSlot(vs);
                    }
                }
                while (vol_pool_active_ > 0u && vol_pool_[vol_pool_active_ - 1u].image == VK_NULL_HANDLE) {
                    --vol_pool_active_;
                }
                tex_cache_.EvictStale(90u, /*emergency_lru=*/true);
                tex_cache_.ReapAllRetired();
                tex_cache_.ReleaseEmptySlabs(false);
                if (++desc_cache_epoch_ == 0) desc_cache_epoch_ = 1;
                if (++rt_struct_epoch_ == 0ull) rt_struct_epoch_ = 1ull;
            }
            if (!try_alloc_rt_mem() && rt_oom_hard_frame_ != cf) {
                rt_oom_hard_frame_ = cf;
                ctx_->LockQueue();
                ctx_->WaitDevice();
                ctx_->UnlockQueue();
                reap_all_retired_rts();
                ReapAllRetiredDepths();
                ReapAllRetiredVols();
                if (allow_pool_evict && !try_alloc_rt_mem()) {
                    const uint32_t max_rt_evict = (rt_pool_active_ < kMaxRtSlots - 11u) ? rt_pool_active_ : (kMaxRtSlots - 11u);
                    for (uint32_t rs = 1u; rs < max_rt_evict; ++rs) {
                        if (rs == s || rt_pool_[rs].image == VK_NULL_HANDLE) continue;
                        const bool is_large = (rt_pool_[rs].width > 256u || rt_pool_[rs].height > 256u);
                        const bool slot_evict_ovf =
                            (rt_arena_count_ >= kMaxRtArenas - 2u && rt_pool_[rs].arena_id >= 2 &&
                             rt_pool_[rs].CanReclaim(cf, 60ull));
                        if ((is_large && rt_pool_[rs].CanReclaim(cf, 1ull)) || slot_evict_ovf) {
                            DestroyRtSlotImmediate(rs);
                        }
                    }
                    for (uint32_t ds = 0u; ds < depth_pool_active_; ++ds) {
                        const auto& dl = depth_pool_[ds];
                        if (dl.image == VK_NULL_HANDLE) continue;
                        const bool is_static_shadow =
                            (dl.mip_levels > 1u || !dl.layer_mip_views.empty() ||
                             (dl.vk_fmt == VK_FORMAT_D16_UNORM && (dl.layers > 1u || dl.layer_stride > 0ull)));
                        if (dl.last_used_frame + (is_static_shadow ? 30ull : 1ull) < cf) {
                            DestroyDepthSlot(ds);
                        }
                    }
                    if (++desc_cache_epoch_ == 0) desc_cache_epoch_ = 1;
                }
                if (sl.mem == VK_NULL_HANDLE && !try_alloc_rt_mem()) {
                    tex_cache_.EvictStale(60u, /*emergency_lru=*/true);
                    tex_cache_.ReapAllRetired();
                    tex_cache_.ReleaseEmptySlabs(false);
                }
            }
            if (sl.mem == VK_NULL_HANDLE && !try_alloc_rt_mem()) {
                platform::Log("gpu_rec: EnsureRtSlotSize OOM slot=%u %ux%u fmt=%d req=%.1f MiB "
                              "arenas=%u[%.0f/%u,%.0f/%u,%.0f/%u,%.0f/%u,%.0f/%u,%.0f/%u] ret=%zu/%zu",
                              s, w, h, static_cast<int>(slot_fmt), static_cast<double>(req.size) / (1024.0 * 1024.0),
                              rt_arena_count_,
                              rt_arena_count_ > 0u ? static_cast<double>(rt_arenas_[0].alloc.FreeBytes()) / (1024.0 * 1024.0) : 0.0,
                              rt_arena_count_ > 0u ? rt_arenas_[0].large_count : 0u,
                              rt_arena_count_ > 1u ? static_cast<double>(rt_arenas_[1].alloc.FreeBytes()) / (1024.0 * 1024.0) : 0.0,
                              rt_arena_count_ > 1u ? rt_arenas_[1].large_count : 0u,
                              rt_arena_count_ > 2u ? static_cast<double>(rt_arenas_[2].alloc.FreeBytes()) / (1024.0 * 1024.0) : 0.0,
                              rt_arena_count_ > 2u ? rt_arenas_[2].large_count : 0u,
                              rt_arena_count_ > 3u ? static_cast<double>(rt_arenas_[3].alloc.FreeBytes()) / (1024.0 * 1024.0) : 0.0,
                              rt_arena_count_ > 3u ? rt_arenas_[3].large_count : 0u,
                              rt_arena_count_ > 4u ? static_cast<double>(rt_arenas_[4].alloc.FreeBytes()) / (1024.0 * 1024.0) : 0.0,
                              rt_arena_count_ > 4u ? rt_arenas_[4].large_count : 0u,
                              rt_arena_count_ > 5u ? static_cast<double>(rt_arenas_[5].alloc.FreeBytes()) / (1024.0 * 1024.0) : 0.0,
                              rt_arena_count_ > 5u ? rt_arenas_[5].large_count : 0u,
                              retired_rts_.size(), retired_depths_.size());
                ctx_->DestroyImage(ctx_->device, sl.image, nullptr);
                sl.image = VK_NULL_HANDLE;
                sl.rt_va = 0;
                sl.rt_cpu_va = 0;
                return false;
            }
        }
    }
    if (sl.image == VK_NULL_HANDLE ||
        ctx_->BindImageMemory(ctx_->device, sl.image, sl.mem, sl.arena_id >= 0 ? sl.arena_off : 0ull) != VK_SUCCESS) {
        FreeRtMemory(sl.mem, sl.arena_id, sl.arena_off, sl.arena_sz);
        if (sl.image != VK_NULL_HANDLE) ctx_->DestroyImage(ctx_->device, sl.image, nullptr);
        sl.mem = VK_NULL_HANDLE;
        sl.arena_id = -1; sl.arena_off = 0; sl.arena_sz = 0;
        sl.image = VK_NULL_HANDLE;
        sl.rt_va = 0;
        sl.rt_cpu_va = 0;
        return false;
    }
    VkImageViewUsageCreateInfo srgb_view_usage{};
    srgb_view_usage.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO;
    srgb_view_usage.usage = ici.usage & ~static_cast<VkImageUsageFlags>(VK_IMAGE_USAGE_STORAGE_BIT);
    VkImageViewCreateInfo ivci{};
    ivci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    if (want_srgb && (ici.usage & VK_IMAGE_USAGE_STORAGE_BIT) != 0u) {
        ivci.pNext = &srgb_view_usage;
    }
    ivci.image = sl.image;
    ivci.viewType = VK_IMAGE_VIEW_TYPE_2D;
    ivci.format = slot_fmt;
    ivci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    if (ctx_->CreateImageView(ctx_->device, &ivci, nullptr, &sl.view) != VK_SUCCESS) {
        FreeRtMemory(sl.mem, sl.arena_id, sl.arena_off, sl.arena_sz);
        ctx_->DestroyImage(ctx_->device, sl.image, nullptr);
        sl.mem = VK_NULL_HANDLE;
        sl.arena_id = -1; sl.arena_off = 0; sl.arena_sz = 0;
        sl.image = VK_NULL_HANDLE;
        sl.rt_va = 0;
        sl.rt_cpu_va = 0;
        return false;
    }
    if (want_srgb) {
        VkImageViewCreateInfo uvci = ivci;
        uvci.pNext = nullptr;
        uvci.format = tegra::SrgbToUnormAlias(slot_fmt);
        if (uvci.format != VK_FORMAT_UNDEFINED &&
            ctx_->CreateImageView(ctx_->device, &uvci, nullptr, &sl.view_unorm) == VK_SUCCESS) {
            sl.tex_unorm = {};
            sl.tex_unorm.gpu_va = sl.rt_va; sl.tex_unorm.width = w; sl.tex_unorm.height = h;
            sl.tex_unorm.image = sl.image; sl.tex_unorm.memory = sl.mem; sl.tex_unorm.view = sl.view_unorm;
        }
    }
    if (want_srgb_alias) {
        VkImageViewCreateInfo svci = ivci;
        svci.pNext = ((ici.usage & VK_IMAGE_USAGE_STORAGE_BIT) != 0u)
                         ? static_cast<const void*>(&srgb_view_usage) : nullptr;
        svci.format = srgb_alias;
        if (ctx_->CreateImageView(ctx_->device, &svci, nullptr, &sl.view_srgb) == VK_SUCCESS) {
            sl.tex_srgb = {};
            sl.tex_srgb.gpu_va = sl.rt_va; sl.tex_srgb.width = w; sl.tex_srgb.height = h;
            sl.tex_srgb.image = sl.image; sl.tex_srgb.memory = sl.mem; sl.tex_srgb.view = sl.view_srgb;
        }
    }
    if (want_rgba_storage && (ici.usage & VK_IMAGE_USAGE_STORAGE_BIT) != 0u) {
        VkImageViewUsageCreateInfo rgba_st_usage{};
        rgba_st_usage.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO;
        rgba_st_usage.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT;
        VkImageViewCreateInfo rvci = ivci;
        rvci.pNext = &rgba_st_usage;
        rvci.format = VK_FORMAT_R8G8B8A8_UNORM;
        if (ctx_->CreateImageView(ctx_->device, &rvci, nullptr, &sl.view_rgba_storage) == VK_SUCCESS) {
            sl.tex_rgba_storage = {};
            sl.tex_rgba_storage.gpu_va = sl.rt_va; sl.tex_rgba_storage.width = w; sl.tex_rgba_storage.height = h;
            sl.tex_rgba_storage.image = sl.image; sl.tex_rgba_storage.memory = sl.mem;
            sl.tex_rgba_storage.view = sl.view_rgba_storage;
        }
    }
    if (want_e5) {
        VkImageViewUsageCreateInfo e5_usage{};
        e5_usage.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO;
        e5_usage.usage = VK_IMAGE_USAGE_SAMPLED_BIT;
        VkImageViewCreateInfo e5ci = ivci;
        e5ci.pNext = &e5_usage;
        e5ci.format = VK_FORMAT_E5B9G9R9_UFLOAT_PACK32;
        if (ctx_->CreateImageView(ctx_->device, &e5ci, nullptr, &sl.view_e5b9g9r9) == VK_SUCCESS) {
            sl.tex_e5b9g9r9 = {};
            sl.tex_e5b9g9r9.gpu_va = sl.rt_va; sl.tex_e5b9g9r9.width = w; sl.tex_e5b9g9r9.height = h;
            sl.tex_e5b9g9r9.image = sl.image; sl.tex_e5b9g9r9.memory = sl.mem; sl.tex_e5b9g9r9.view = sl.view_e5b9g9r9;
        }
    }
    if (want_r32) {
        VkImageViewUsageCreateInfo r32_usage{};
        r32_usage.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO;
        r32_usage.usage = VK_IMAGE_USAGE_SAMPLED_BIT |
                          ((ici.usage & VK_IMAGE_USAGE_STORAGE_BIT) ? static_cast<VkImageUsageFlags>(VK_IMAGE_USAGE_STORAGE_BIT) : 0u);
        VkImageViewCreateInfo r32ci = ivci;
        r32ci.pNext = &r32_usage;
        r32ci.format = VK_FORMAT_R32_UINT;
        if (ctx_->CreateImageView(ctx_->device, &r32ci, nullptr, &sl.view_r32_uint) == VK_SUCCESS) {
            sl.tex_r32_uint = {};
            sl.tex_r32_uint.gpu_va = sl.rt_va; sl.tex_r32_uint.width = w; sl.tex_r32_uint.height = h;
            sl.tex_r32_uint.image = sl.image; sl.tex_r32_uint.memory = sl.mem; sl.tex_r32_uint.view = sl.view_r32_uint;
        }
    }
    if (want_r64 && (ici.usage & VK_IMAGE_USAGE_STORAGE_BIT) != 0u) {
        VkImageViewUsageCreateInfo r64_usage{};
        r64_usage.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO;
        r64_usage.usage = VK_IMAGE_USAGE_STORAGE_BIT;
        VkImageViewCreateInfo r64ci = ivci;
        r64ci.pNext = &r64_usage;
        r64ci.format = VK_FORMAT_R64_UINT;
        if (ctx_->CreateImageView(ctx_->device, &r64ci, nullptr, &sl.view_r64_uint) == VK_SUCCESS) {
            sl.tex_r64_uint = {};
            sl.tex_r64_uint.gpu_va = sl.rt_va; sl.tex_r64_uint.width = w; sl.tex_r64_uint.height = h;
            sl.tex_r64_uint.image = sl.image; sl.tex_r64_uint.memory = sl.mem; sl.tex_r64_uint.view = sl.view_r64_uint;
        }
    }
    sl.width = w;
    sl.height = h;
    sl.vk_fmt = slot_fmt;
    sl.samples = eff_samples;
    sl.is_srgb = want_srgb;
    sl.tex = {};
    sl.tex.gpu_va = sl.rt_va; sl.tex.width = w; sl.tex.height = h;
    sl.tex.image = sl.image; sl.tex.memory = sl.mem; sl.tex.view = sl.view;
    sl.layout = VK_IMAGE_LAYOUT_UNDEFINED;
    sl.ever_rendered = false;
    sl.created_frame = 0;
    sl.render_frame_count = 0;
    return true;
}

bool ParallelRecorder::PrepareMipFeedback(const std::vector<PassBatch>& passes,
                                          const std::vector<DrawPacket>& draws) {
    // A sampled view may span the entire mip chain even when the shader only
    // reads the adjacent level. A whole-image transition to COLOR_ATTACHMENT
    // would invalidate that descriptor. Render the new level out of place.
    std::memset(mip_targets_, 0, passes.size() * sizeof(mip_targets_[0]));
    struct Need { VkFormat fmt{}; uint32_t w{}, h{}; };
    Need needs[kMipTargets]{};
    const auto sampled = [&](const PassBatch& pass, VkImage image) {
        const size_t end = std::min(draws.size(), size_t(pass.first_draw) + pass.draw_count);
        for (size_t i = pass.first_draw; i < end; ++i) {
            const auto* pipe = pipe_cache_.FindById(draws[i].pipeline_id);
            if (!pipe) continue;
            uint32_t count = 0;
            const auto* bound = DrawBoundsFor(static_cast<uint32_t>(i), &count);
            if (!bound) continue;
            const auto aliases = [&](uint32_t index) {
                if (index >= count || !bound[index].a) return false;
                const auto* tex = reinterpret_cast<const CachedTexture*>(static_cast<uintptr_t>(bound[index].a));
                return tex->image == image;
            };
            for (uint32_t b = 0; b < pipe->bindings.size() && b < count; ++b) {
                const auto& binding = pipe->bindings[b];
                if (binding.type != 2u) continue;
                if (aliases(b)) return true;
                if (binding.count <= 1u || b >= pipe->binding_array_base.size()) continue;
                const uint32_t base = pipe->binding_array_base[b];
                if (!base) continue;
                for (uint32_t j = 1; j < binding.count; ++j)
                    if (aliases(base + j - 1u)) return true;
            }
        }
        return false;
    };
    uint64_t lo = UINT64_MAX, hi = 0;
    for (uint32_t v = 0; v < vol_pool_active_; ++v) {
        const auto& vl = vol_pool_[v];
        const bool is_cube = (vl.tex_type == 3u || vl.tex_type == 8u);
        if (vl.mip_levels < 2 || !vl.image ||
            (vl.tex_type != 1u && vl.tex_type != 7u && !is_cube)) continue;
        lo = std::min(lo, vl.gpu_va);
        const uint64_t last_mip_off = vl.cube_offsets[std::min(7u, vl.mip_levels - 1u)];
        const uint64_t span = (is_cube && vl.layer_stride != 0ull && vl.array_layers > 1u)
                                  ? static_cast<uint64_t>(vl.array_layers - 1u) * vl.layer_stride + last_mip_off
                                  : last_mip_off;
        hi = std::max(hi, vl.gpu_va + span);
    }
    for (size_t p = 0; lo <= hi && p < passes.size(); ++p) {
        const auto& pass = passes[p];
        if (!pass.draw_count) continue;
        const uint32_t colors = pass.rt_count && pass.rt_count <= 8 ? pass.rt_count : 1;
        uint32_t used = 0;
        for (uint32_t r = 0; r < colors; ++r) {
            const uint64_t va = !r && !pass.rt_vas[0] ? pass.rt_va : pass.rt_vas[r];
            if (va < lo || va > hi) continue;
            const auto target = FindVolumeTarget(va, pass, r);
            if (target.slot < 0 || target.layered) continue;
            const auto& vl = vol_pool_[target.slot];
            const bool is_cube = (vl.tex_type == 3u || vl.tex_type == 8u);
            if ((vl.tex_type != 1u && vl.tex_type != 7u && !is_cube) || vl.mip_levels < 2 || !sampled(pass, vl.image)) continue;
            uint32_t best = kMipTargets, rank = 4;
            for (uint32_t i = 0; i < kMipTargets; ++i) {
                if ((used >> i) & 1u) continue;
                const auto& slot = rt_pool_[kMaxRtSlots + i];
                const auto& need = needs[i];
                if (need.fmt && need.fmt != vl.format) continue;
                const uint32_t score = need.fmt ? 0u : slot.vk_fmt == vl.format ? 1u : !slot.image ? 2u : 3u;
                if (score < rank) { best = i; rank = score; }
            }
            if (best == kMipTargets) return false;
            used |= 1u << best;
            mip_targets_[p][r] = static_cast<uint8_t>(best + 1u);
            auto& need = needs[best];
            need.fmt = vl.format;
            need.w = std::max(need.w, std::max(1u, vl.width >> target.mip));
            need.h = std::max(need.h, std::max(1u, vl.height >> target.mip));
        }
    }
    const uint64_t frame = gpu_submit_seq_ + 1;
    for (uint32_t i = 0; i < kMipTargets; ++i) {
        const auto& need = needs[i];
        const uint32_t index = kMaxRtSlots + i;
        auto& slot = rt_pool_[index];
        if (!need.fmt) {
            if (slot.image && slot.last_used_frame + 60 < frame) RetireRtSlot(index, frame + 4);
            continue;
        }
        if (slot.vk_fmt != need.fmt || slot.width < need.w || slot.height < need.h) {
            if (slot.vk_fmt != need.fmt && slot.image) RetireRtSlot(index, frame + 4);
            if (!EnsureRtSlotSize(index, need.w, need.h, need.fmt, false)) return false;
        }
        slot.last_used_frame = frame;
    }
    return true;
}

void ParallelRecorder::CopyFeedbackMip(VolSlot& chain, uint32_t mip, RtSlot& temp, bool publish, uint32_t layer) {
    // Preserve LOAD, blend and partial render areas by seeding the entire level/face.
    // On return from rendering only this (mip, layer) slice is published to the parent image.
    const VkImageSubresourceRange single{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    constexpr VkAccessFlags writes = VK_ACCESS_MEMORY_WRITE_BIT;
    constexpr VkAccessFlags color = VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
    const auto barrier = [&](bool copying, VkAccessFlags chain_access, VkAccessFlags temp_access,
                             VkPipelineStageFlags src_stages, VkPipelineStageFlags dst_stages) {
        const auto cl = copying ? (publish ? VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL : VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL)
                                : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        const auto tl = copying ? (publish ? VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL : VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL)
                                : VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        const VkImageMemoryBarrier barriers[]{
            {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, writes, chain_access, chain.layout, cl,
             VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, chain.image, chain.FullRange()},
            {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, temp.layout == VK_IMAGE_LAYOUT_UNDEFINED ? 0u : writes,
             temp_access, temp.layout, tl, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, temp.image, single}};
        ctx_->CmdPipelineBarrier(primary_cb_, src_stages, dst_stages, 0, 0, nullptr, 0, nullptr, 2, barriers);
        chain.layout = cl;
        temp.layout = tl;
    };
    barrier(true, publish ? VK_ACCESS_TRANSFER_WRITE_BIT : VK_ACCESS_TRANSFER_READ_BIT,
            publish ? VK_ACCESS_TRANSFER_READ_BIT : VK_ACCESS_TRANSFER_WRITE_BIT,
            VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
    auto region = feedback_slice(chain.width, chain.height, mip, layer, chain.tex_type == 2u, temp.width, temp.height);
    if (publish) {
        std::swap(region.srcSubresource, region.dstSubresource);
        std::swap(region.srcOffset, region.dstOffset);
    }
    ctx_->CmdCopyImage(primary_cb_, publish ? temp.image : chain.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                       publish ? chain.image : temp.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
    if (!publish) {
        barrier(false, VK_ACCESS_SHADER_READ_BIT, color,
                VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT);
    } else {
        const VkImageMemoryBarrier sampled{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
            VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT, chain.layout, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, chain.image, chain.FullRange()};
        ctx_->CmdPipelineBarrier(primary_cb_, VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            0, 0, nullptr, 0, nullptr, 1, &sampled);
        chain.layout = sampled.newLayout;
    }
}

bool ParallelRecorder::CreateRenderTarget() {
    if (rt_format_ != VK_FORMAT_B8G8R8A8_UNORM && rt_format_ != VK_FORMAT_R8G8B8A8_UNORM) {
        platform::Log("gpu_rec: unsupported output format %u for RGBA8 capture", unsigned(rt_format_));
        return false;
    }
    if (!EnsureRtSlotSize(0, kRtWidth, kRtHeight) || rt_pool_[0].vk_fmt != rt_format_) return false;
    if (!EnsureRtSlotSize(kMaxRtSlots - 2u, kRtWidth, kRtHeight)) return false;
    if (!EnsureRtSlotSize(kMaxRtSlots - 1u, kRtWidth, kRtHeight)) return false;
    rt_pool_[0].rt_va = 0;
    rt_pool_active_ = 1u; // Keep slot 0 dedicated to fallback rt_image_/rt_view_; guest RTs start at slot 1
    rt_image_ = rt_pool_[0].image;
    rt_mem_ = rt_pool_[0].mem;
    rt_view_ = rt_pool_[0].view;
    rt_tex_ = rt_pool_[0].tex;
    return true;
}

void ParallelRecorder::PurgeForSceneTransition(const uint8_t* fastmem_base,
                                               uint64_t (*translate_va)(uint64_t gpu_va, void* user),
                                               void* user) {
    if (!initialized_ || !ctx_ || !ctx_->device) return;
    steady_3d_frames_ = 0u;
    DrainCompletedAsyncPipelines(nullptr, AsyncDrainMode::WaitAll);
    DrainCompletedBgAco();
    shader::ClearStageRamCache();
    FlushPendingPresents();
    CompleteSlotFence(0u);
    CompleteSlotFence(1u);
    PurgeSsboPoolForSceneTransition(fastmem_base, translate_va, user);

    uint32_t freed_rt = 0u;
    uint32_t freed_depth = 0u;
    uint32_t freed_vol = 0u;
    if (!retired_rts_.empty()) {
        for (auto& rr : retired_rts_) {
            DestroyRetiredRt(rr);
            ++freed_rt;
        }
        retired_rts_.clear();
    }
    freed_depth += static_cast<uint32_t>(retired_depths_.size());
    ReapAllRetiredDepths();
    freed_vol += static_cast<uint32_t>(retired_vols_.size());
    ReapAllRetiredVols();

    const uint64_t cur_rt_frame = gpu_submit_seq_ + 1ull;
    const uint32_t max_rt_evict = (rt_pool_active_ < kMaxRtSlots - 11u) ? rt_pool_active_ : (kMaxRtSlots - 11u);
    auto destroy_rt_slot = [&](uint32_t rs) {
        DestroyRtSlotImmediate(rs);
        ++freed_rt;
    };
    const bool have_gmmu = (translate_va != nullptr && user != nullptr);
    uint32_t kept_compact = 0u;
    uint64_t kept_compact_bytes = 0ull;
    for (uint32_t rs = 1u; rs < max_rt_evict; ++rs) {
        auto& sl = rt_pool_[rs];
        if (sl.image == VK_NULL_HANDLE) continue;
        if (present_rt_va_ != 0ull && sl.rt_va == present_rt_va_) continue;
        const bool unmapped = (have_gmmu && sl.rt_va >= 0x100000ull &&
                               translate_va(sl.rt_va, user) == 0ull);
        // Protect only genuinely sparse-baked / long-lived GPU results that are still mapped
        // and not stale across an entire prior scene or never sampled. Dynamic per-frame RTs
        // (even <=256x256 or R8_UNORM) are re-rendered whenever active and must not pin arenas.
        const bool dead_across_prev_scene =
            (last_scene_transition_frame_ != 0ull &&
             sl.last_sampled_frame < last_scene_transition_frame_ &&
             sl.last_render_frame < last_scene_transition_frame_);
        const bool never_sampled_stale =
            (sl.render_frame_count > 2u && sl.last_sampled_frame == 0ull &&
             sl.last_render_frame + 300ull < cur_rt_frame);
        if (!unmapped && !dead_across_prev_scene && !never_sampled_stale && sl.CompactGpuResult(cur_rt_frame)) {
            ++kept_compact;
            kept_compact_bytes += (sl.arena_sz > 0ull) ? sl.arena_sz : sl.PayloadBytes();
            continue;
        }
        // Evict ALL quiescent old-map RTs not touched by the loading screen itself (cur - 2 frames,
        // safe because CompleteSlotFence(0/1) already drained all in-flight GPU work) so overflow
        // arenas release back to PS5 Direct Memory even when fire_ui_unmap triggers at 8 frames.
        if (sl.last_used_frame + 2ull < cur_rt_frame) {
            destroy_rt_slot(rs);
        }
    }
    last_scene_transition_frame_ = cur_rt_frame;
    // Also release quiescent on-demand self-sample scratch RTs ([kMaxRtSlots - 11 .. kMaxRtSlots - 3];
    // keep boot fallback slots kMaxRtSlots - 2 and kMaxRtSlots - 1) so mid-gameplay scratch RTs cannot
    // pin 128 MiB overflow rt_arenas_[3..N-1] across scene transitions.
    for (uint32_t rs = kMaxRtSlots - 11u; rs + 2u < kMaxRtSlots; ++rs) {
        auto& sl = rt_pool_[rs];
        if (sl.image != VK_NULL_HANDLE && sl.last_used_frame + 2ull < cur_rt_frame) {
            destroy_rt_slot(rs);
        }
    }
    while (rt_pool_active_ > 1u && rt_pool_[rt_pool_active_ - 1u].rt_va == 0 &&
           rt_pool_[rt_pool_active_ - 1u].image == VK_NULL_HANDLE) {
        --rt_pool_active_;
    }

    for (uint32_t ds = 0u; ds < depth_pool_active_; ++ds) {
        if (depth_pool_[ds].image == VK_NULL_HANDLE) continue;
        if (depth_pool_[ds].last_used_frame + 2ull < cur_rt_frame) {
            DestroyDepthSlot(ds);
            ++freed_depth;
        }
    }
    constexpr uint32_t kScratchDepthSlot = kMaxDepthSlots - 1u;
    if (kScratchDepthSlot >= depth_pool_active_ &&
        depth_pool_[kScratchDepthSlot].image != VK_NULL_HANDLE &&
        depth_pool_[kScratchDepthSlot].last_used_frame + 2ull < cur_rt_frame) {
        DestroyDepthSlot(kScratchDepthSlot);
        ++freed_depth;
    }
    while (depth_pool_active_ > 0u && depth_pool_[depth_pool_active_ - 1u].zeta_va == 0 &&
           depth_pool_[depth_pool_active_ - 1u].image == VK_NULL_HANDLE) {
        --depth_pool_active_;
    }

    for (uint32_t vs = 0u; vs < vol_pool_active_; ++vs) {
        auto& vl = vol_pool_[vs];
        if (vl.image == VK_NULL_HANDLE) continue;
        const bool unmapped = (have_gmmu && vl.gpu_va >= 0x100000ull &&
                               translate_va(vl.gpu_va, user) == 0ull);
        // Evict unmapped volumes and large single-mip transient volumes (IsTransientLarge); preserve
        // mapped pre-baked persistent boot 3D atmosphere/GI LUTs and reflection cubemaps.
        if ((unmapped || vl.IsTransientLarge()) && vl.last_used_frame + 2ull < cur_rt_frame) {
            DestroyVolSlot(vs);
            ++freed_vol;
        }
    }
    while (vol_pool_active_ > 0u && vol_pool_[vol_pool_active_ - 1u].image == VK_NULL_HANDLE) {
        --vol_pool_active_;
    }

    for (uint32_t s = 0u; s < kMaxBcReinterpSlots; ++s) {
        if (bc_reinterp_pool_[s].image != VK_NULL_HANDLE &&
            bc_reinterp_pool_[s].last_used_frame + 2ull < cur_rt_frame) {
            DestroyBcReinterpSlot(s);
        }
    }
    pending_bc_copies_.clear();
    for (uint32_t s = 0u; s < kMaxRtCropSlots; ++s) {
        if (rt_crop_pool_[s].image != VK_NULL_HANDLE &&
            rt_crop_pool_[s].last_used_frame + 2ull < cur_rt_frame) {
            DestroyRtCropSlot(s);
        }
    }
    pending_rt_crop_copies_.clear();

    const uint32_t freed_tex = tex_cache_.PurgeForSceneTransition();

    // All GPU fences (slot 0 and slot 1) are drained above: reclaim idle demand-sparse chunks
    // across staging, descriptor, mesh, UBO, and unused static VB regions so prior-map rings
    // release Direct Memory cleanly on area transitions.
    (void)tex_cache_.TrimIdleStaging(UINT64_MAX, 0ull);
    (void)desc_buf_.TrimIdleChunks(UINT64_MAX, 0ull, 0u);
    (void)mesh_arena_.TrimIdleChunks(UINT64_MAX, 0ull, 0u);
    {
        const size_t ubo_slice = UboSliceSize();
        auto can_reclaim_ubo = [](size_t off, size_t sz, void* u) -> bool {
            const size_t sl = *static_cast<const size_t*>(u);
            for (uint32_t k = 1u; k < kUboSlots; ++k) {
                const size_t base = static_cast<size_t>(k) * sl;
                if (base >= off && base < off + sz) return false;
            }
            return true;
        };
        (void)ubo_ring_.TrimIdleChunks(UINT64_MAX, 0ull, 1u, can_reclaim_ubo, const_cast<size_t*>(&ubo_slice));
        struct VtxReclaimCtx {
            size_t bank_size;
            size_t used0;
            size_t used1;
        } vtx_ctx{
            static_vtx_bank_size_.load(std::memory_order_relaxed),
            static_vtx_bank_used_[0].load(std::memory_order_relaxed),
            static_vtx_bank_used_[1].load(std::memory_order_relaxed),
        };
        auto can_reclaim_vtx = [](size_t off, size_t sz, void* u) -> bool {
            const auto* vc = static_cast<const VtxReclaimCtx*>(u);
            if (vc->bank_size == 0u) return false;
            const size_t end = off + sz;
            if (off >= vc->bank_size * 2u) return true;
            if (off < vc->bank_size && vc->used0 > 0u && off < vc->used0) return false;
            if (end > vc->bank_size && vc->used1 > 0u &&
                off < vc->bank_size + vc->used1 && end > vc->bank_size) {
                return false;
            }
            return true;
        };
        (void)vtx_ring_.TrimIdleChunks(UINT64_MAX, 0ull, 1u, can_reclaim_vtx, &vtx_ctx);
    }

    std::memset(rt_va_bloom_, 0, sizeof(rt_va_bloom_));
    std::memset(vol_va_bloom_, 0, sizeof(vol_va_bloom_));
    std::memset(depth_va_bloom_, 0, sizeof(depth_va_bloom_));
    rt_live_count_ = 0;
    for (uint32_t s = 0; s < rt_pool_active_; ++s) {
        if (rt_pool_[s].rt_va != 0) {
            rt_live_slots_[rt_live_count_++] = static_cast<uint16_t>(s);
            BloomInsert(rt_va_bloom_, rt_pool_[s].rt_va);
        }
    }
    for (uint32_t vs = 0; vs < vol_pool_active_; ++vs) {
        if (vol_pool_[vs].gpu_va != 0) {
            BloomInsert(vol_va_bloom_, vol_pool_[vs].gpu_va);
            if (vol_pool_[vs].tex_type == 8u && vol_pool_[vs].array_layers == 12u) {
                BloomInsert(vol_va_bloom_, vol_pool_[vs].gpu_va + 0x84000ull);
            }
        }
    }
    for (uint32_t ds = 0; ds < depth_pool_active_; ++ds) {
        if (depth_pool_[ds].zeta_va != 0) {
            BloomInsert(depth_va_bloom_, depth_pool_[ds].zeta_va);
        }
    }
    RebuildImageRegistry();
    if (++rt_struct_epoch_ == 0ull) rt_struct_epoch_ = 1ull;
    if (++desc_cache_epoch_ == 0u) desc_cache_epoch_ = 1u;

    // Compact surviving compact RTs out of overflow arenas [2..N-1] (and out of Arena[0..1]'s
    // top 84 MiB jumbo reserve) into Arena[0..1] below jumbo_floor while GPU is 100% idle, so
    // tiny boot-baked atlases never pin 64-128 MiB overflow arenas across scene transitions.
    uint32_t compacted_rts = 0u;
    uint64_t compacted_bytes = 0ull;
    if (ctx_ && ctx_->device && primary_pool_ != VK_NULL_HANDLE &&
        primary_cb_ != VK_NULL_HANDLE && fence_ != VK_NULL_HANDLE && rt_arena_count_ >= 2u) {
        auto boot_small_ceil = [&](uint32_t a) -> uint64_t {
            const uint64_t tot = (a < rt_arena_count_) ? rt_arenas_[a].alloc.TotalSize() : 0ull;
            return (tot >= 128ull * 1024 * 1024 && rt_arenas_[a].large_count == 0u)
                       ? (tot - AttachmentReserve::kSpan)
                       : tot;
        };
        struct RelocItem {
            uint32_t slot;
            VkImage old_image;
            VkImageView old_view;
            VkImageView old_view_unorm;
            VkImageView old_view_e5;
            VkImageView old_view_r32;
            VkImageView old_view_r64;
            VkImageView old_view_rgba_st;
            VkImageView old_view_srgb;
            VkDeviceMemory old_mem;
            int32_t old_arena_id;
            uint64_t old_arena_off;
            uint64_t old_arena_sz;
            VkImageLayout old_layout;
            VkImage new_image;
            VkImageView new_view;
            VkImageView new_view_unorm;
            VkImageView new_view_e5;
            VkImageView new_view_r32;
            VkImageView new_view_r64;
            VkImageView new_view_rgba_st;
            VkImageView new_view_srgb;
            VkDeviceMemory new_mem;
            int32_t new_arena_id;
            uint64_t new_arena_off;
            uint64_t new_arena_sz;
            uint32_t w;
            uint32_t h;
        };
        std::vector<RelocItem> relocs;
        for (uint32_t rs = 1u; rs < rt_pool_active_; ++rs) {
            auto& sl = rt_pool_[rs];
            if (sl.image == VK_NULL_HANDLE || sl.width == 0u || sl.height == 0u) continue;
            if (sl.arena_id < 0) continue;
            const bool in_overflow = (sl.arena_id >= 2);
            const bool in_jumbo_top =
                (sl.arena_id >= 0 && sl.arena_id <= 1 &&
                 sl.arena_off >= boot_small_ceil(static_cast<uint32_t>(sl.arena_id)));
            if (!in_overflow && !in_jumbo_top) continue;
            const VkFormat slot_fmt = sl.vk_fmt;
            const bool want_srgb = sl.is_srgb;
            const bool want_e5 = (sl.view_e5b9g9r9 != VK_NULL_HANDLE);
            const bool want_r32 = (sl.view_r32_uint != VK_NULL_HANDLE);
            const bool want_r64 = (sl.view_r64_uint != VK_NULL_HANDLE);
            const bool want_rgba_st = (sl.view_rgba_storage != VK_NULL_HANDLE);
            const bool want_srgb_al = (sl.view_srgb != VK_NULL_HANDLE);
            const VkFormat unorm_alias = want_srgb ? tegra::SrgbToUnormAlias(slot_fmt) : VK_FORMAT_UNDEFINED;
            const VkFormat srgb_alias = want_srgb_al ? tegra::UnormToSrgbAlias(slot_fmt) : VK_FORMAT_UNDEFINED;
            const VkFormat img_base_fmt = (want_srgb && unorm_alias != VK_FORMAT_UNDEFINED) ? unorm_alias : slot_fmt;
            const bool want_storage = tegra::RtVkFormatSupportsStorage(img_base_fmt) || want_rgba_st;
            VkImageCreateInfo ici{};
            ici.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
            ici.flags = (want_srgb || want_srgb_al || want_rgba_st || want_e5 || want_r32 || want_r64)
                            ? static_cast<VkImageCreateFlags>(VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT)
                            : 0u;
            if ((want_srgb || want_srgb_al || want_rgba_st || want_r64) && want_storage) {
                ici.flags |= static_cast<VkImageCreateFlags>(VK_IMAGE_CREATE_EXTENDED_USAGE_BIT);
            }
            ici.imageType = VK_IMAGE_TYPE_2D;
            ici.format = img_base_fmt;
            ici.extent = {sl.width, sl.height, 1};
            ici.mipLevels = 1;
            ici.arrayLayers = 1;
            ici.samples = VK_SAMPLE_COUNT_1_BIT;
            ici.tiling = VK_IMAGE_TILING_OPTIMAL;
            ici.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                        VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                        (want_storage ? static_cast<VkImageUsageFlags>(VK_IMAGE_USAGE_STORAGE_BIT) : 0u);
            ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            VkImage new_img = VK_NULL_HANDLE;
            if (ctx_->CreateImage(ctx_->device, &ici, nullptr, &new_img) != VK_SUCCESS) {
                if ((ici.usage & VK_IMAGE_USAGE_STORAGE_BIT) != 0u) {
                    ici.usage &= ~VK_IMAGE_USAGE_STORAGE_BIT;
                    if (ctx_->CreateImage(ctx_->device, &ici, nullptr, &new_img) != VK_SUCCESS) continue;
                } else {
                    continue;
                }
            }
            VkMemoryRequirements req{};
            ctx_->GetImageMemoryRequirements(ctx_->device, new_img, &req);
            const uint32_t mem_type = ctx_->FindMemoryType(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
            const uint64_t eff_align = (req.alignment > 65536ull) ? req.alignment : 65536ull;
            const uint64_t eff_size = (req.size + 65535ull) & ~65535ull;
            int32_t new_aid = -1;
            uint64_t new_off = 0ull;
            VkDeviceMemory new_mem = VK_NULL_HANDLE;
            for (uint32_t a = 0u; a < 2u && a < rt_arena_count_; ++a) {
                if (rt_arenas_[a].mem == VK_NULL_HANDLE || rt_arenas_[a].mem_type != mem_type) continue;
                const uint64_t ceil_a = boot_small_ceil(a);
                const uint64_t tot_a = rt_arenas_[a].alloc.TotalSize();
                const bool ok = (ceil_a < tot_a)
                                    ? rt_arenas_[a].alloc.AllocBelow(eff_size, eff_align, ceil_a, &new_off)
                                    : rt_arenas_[a].alloc.Alloc(eff_size, eff_align, &new_off);
                if (ok) {
                    new_aid = static_cast<int32_t>(a);
                    new_mem = rt_arenas_[a].mem;
                    rt_arenas_[a].empty_since_frame = 0ull;
                    break;
                }
            }
            if (new_aid < 0 ||
                ctx_->BindImageMemory(ctx_->device, new_img, new_mem, new_off) != VK_SUCCESS) {
                if (new_aid >= 0) FreeRtMemory(new_mem, new_aid, new_off, eff_size);
                ctx_->DestroyImage(ctx_->device, new_img, nullptr);
                continue;
            }
            VkImageViewUsageCreateInfo srgb_vu{};
            srgb_vu.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO;
            srgb_vu.usage = ici.usage & ~static_cast<VkImageUsageFlags>(VK_IMAGE_USAGE_STORAGE_BIT);
            VkImageViewCreateInfo ivci{};
            ivci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
            if (want_srgb && (ici.usage & VK_IMAGE_USAGE_STORAGE_BIT) != 0u) ivci.pNext = &srgb_vu;
            ivci.image = new_img;
            ivci.viewType = VK_IMAGE_VIEW_TYPE_2D;
            ivci.format = slot_fmt;
            ivci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            VkImageView nv = VK_NULL_HANDLE, nvu = VK_NULL_HANDLE, nve5 = VK_NULL_HANDLE, nvr32 = VK_NULL_HANDLE;
            VkImageView nvr64 = VK_NULL_HANDLE, nvrgst = VK_NULL_HANDLE, nvsrgb = VK_NULL_HANDLE;
            bool views_ok = (ctx_->CreateImageView(ctx_->device, &ivci, nullptr, &nv) == VK_SUCCESS);
            if (views_ok && sl.view_unorm != VK_NULL_HANDLE) {
                VkImageViewCreateInfo uv = ivci;
                uv.pNext = nullptr;
                uv.format = unorm_alias;
                views_ok = (uv.format != VK_FORMAT_UNDEFINED &&
                            ctx_->CreateImageView(ctx_->device, &uv, nullptr, &nvu) == VK_SUCCESS);
            }
            if (views_ok && want_e5) {
                VkImageViewUsageCreateInfo e5_vu{VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO, nullptr,
                                                 VK_IMAGE_USAGE_SAMPLED_BIT};
                VkImageViewCreateInfo ev = ivci;
                ev.pNext = &e5_vu;
                ev.format = VK_FORMAT_E5B9G9R9_UFLOAT_PACK32;
                views_ok = (ctx_->CreateImageView(ctx_->device, &ev, nullptr, &nve5) == VK_SUCCESS);
            }
            if (views_ok && want_r32) {
                VkImageViewUsageCreateInfo r32_vu{
                    VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO, nullptr,
                    VK_IMAGE_USAGE_SAMPLED_BIT |
                        ((ici.usage & VK_IMAGE_USAGE_STORAGE_BIT) ? static_cast<VkImageUsageFlags>(VK_IMAGE_USAGE_STORAGE_BIT) : 0u)};
                VkImageViewCreateInfo rv = ivci;
                rv.pNext = &r32_vu;
                rv.format = VK_FORMAT_R32_UINT;
                views_ok = (ctx_->CreateImageView(ctx_->device, &rv, nullptr, &nvr32) == VK_SUCCESS);
            }
            if (views_ok && want_r64 && (ici.usage & VK_IMAGE_USAGE_STORAGE_BIT) != 0u) {
                VkImageViewUsageCreateInfo r64_vu{VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO, nullptr,
                                                  VK_IMAGE_USAGE_STORAGE_BIT};
                VkImageViewCreateInfo rv64 = ivci;
                rv64.pNext = &r64_vu;
                rv64.format = VK_FORMAT_R64_UINT;
                views_ok = (ctx_->CreateImageView(ctx_->device, &rv64, nullptr, &nvr64) == VK_SUCCESS);
            }
            if (views_ok && want_rgba_st && (ici.usage & VK_IMAGE_USAGE_STORAGE_BIT) != 0u) {
                VkImageViewUsageCreateInfo rst_vu{VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO, nullptr,
                                                  VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT};
                VkImageViewCreateInfo rsv = ivci;
                rsv.pNext = &rst_vu;
                rsv.format = VK_FORMAT_R8G8B8A8_UNORM;
                views_ok = (ctx_->CreateImageView(ctx_->device, &rsv, nullptr, &nvrgst) == VK_SUCCESS);
            }
            if (views_ok && want_srgb_al && srgb_alias != VK_FORMAT_UNDEFINED) {
                VkImageViewCreateInfo sv = ivci;
                sv.pNext = ((ici.usage & VK_IMAGE_USAGE_STORAGE_BIT) != 0u)
                               ? static_cast<const void*>(&srgb_vu) : nullptr;
                sv.format = srgb_alias;
                views_ok = (ctx_->CreateImageView(ctx_->device, &sv, nullptr, &nvsrgb) == VK_SUCCESS);
            }
            if (!views_ok) {
                if (nvsrgb) ctx_->DestroyImageView(ctx_->device, nvsrgb, nullptr);
                if (nvrgst) ctx_->DestroyImageView(ctx_->device, nvrgst, nullptr);
                if (nvr64) ctx_->DestroyImageView(ctx_->device, nvr64, nullptr);
                if (nvr32) ctx_->DestroyImageView(ctx_->device, nvr32, nullptr);
                if (nve5) ctx_->DestroyImageView(ctx_->device, nve5, nullptr);
                if (nvu) ctx_->DestroyImageView(ctx_->device, nvu, nullptr);
                if (nv) ctx_->DestroyImageView(ctx_->device, nv, nullptr);
                FreeRtMemory(new_mem, new_aid, new_off, eff_size);
                ctx_->DestroyImage(ctx_->device, new_img, nullptr);
                continue;
            }
            relocs.push_back({rs, sl.image, sl.view, sl.view_unorm, sl.view_e5b9g9r9, sl.view_r32_uint,
                              sl.view_r64_uint, sl.view_rgba_storage, sl.view_srgb,
                              sl.mem, sl.arena_id, sl.arena_off, sl.arena_sz, sl.layout,
                              new_img, nv, nvu, nve5, nvr32, nvr64, nvrgst, nvsrgb, new_mem, new_aid, new_off, eff_size,
                              sl.width, sl.height});
        }
        if (!relocs.empty()) {
            bool copy_ok = (ctx_->TryBeginOneShot(primary_pool_, primary_cb_) == VK_SUCCESS);
            if (copy_ok) {
                for (const auto& r : relocs) {
                    if (r.old_layout != VK_IMAGE_LAYOUT_UNDEFINED) {
                        VkImageMemoryBarrier pre[2]{};
                        pre[0].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                        pre[0].srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT | VK_ACCESS_MEMORY_READ_BIT;
                        pre[0].dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
                        pre[0].oldLayout = r.old_layout;
                        pre[0].newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
                        pre[0].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                        pre[0].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                        pre[0].image = r.old_image;
                        pre[0].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
                        pre[1].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                        pre[1].srcAccessMask = 0;
                        pre[1].dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                        pre[1].oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
                        pre[1].newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                        pre[1].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                        pre[1].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                        pre[1].image = r.new_image;
                        pre[1].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
                        ctx_->CmdPipelineBarrier(primary_cb_, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                                 VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 2, pre);
                        VkImageCopy cp{};
                        cp.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                        cp.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                        cp.extent = {r.w, r.h, 1};
                        ctx_->CmdCopyImage(primary_cb_, r.old_image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                           r.new_image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &cp);
                        VkImageMemoryBarrier post{};
                        post.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                        post.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                        post.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_READ_BIT |
                                             VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
                        post.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                        post.newLayout = r.old_layout;
                        post.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                        post.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                        post.image = r.new_image;
                        post.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
                        ctx_->CmdPipelineBarrier(primary_cb_, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                                 VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, nullptr, 0, nullptr, 1, &post);
                    }
                }
                copy_ok = (ctx_->EndCommandBuffer(primary_cb_) == VK_SUCCESS);
                if (copy_ok) {
                    ctx_->ResetFence(fence_);
                    VkSubmitInfo si{};
                    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
                    si.commandBufferCount = 1;
                    si.pCommandBuffers = &primary_cb_;
                    ctx_->LockQueue();
                    copy_ok = (ctx_->QueueSubmit(ctx_->graphics_queue, 1, &si, fence_) == VK_SUCCESS);
                    ctx_->UnlockQueue();
                    if (copy_ok) ctx_->WaitFence(fence_);
                }
            }
            for (const auto& r : relocs) {
                if (copy_ok) {
                    auto& sl = rt_pool_[r.slot];
                    DestroySwizzledViewTable(sl.swiz_table);
                    sl.swiz_table = nullptr;
                    sl.image = r.new_image;
                    sl.view = r.new_view;
                    sl.view_unorm = r.new_view_unorm;
                    sl.view_e5b9g9r9 = r.new_view_e5;
                    sl.view_r32_uint = r.new_view_r32;
                    sl.view_r64_uint = r.new_view_r64;
                    sl.view_rgba_storage = r.new_view_rgba_st;
                    sl.view_srgb = r.new_view_srgb;
                    sl.mem = r.new_mem;
                    sl.arena_id = r.new_arena_id;
                    sl.arena_off = r.new_arena_off;
                    sl.arena_sz = r.new_arena_sz;
                    sl.tex.image = sl.image;
                    sl.tex.memory = sl.mem;
                    sl.tex.view = sl.view;
                    if (sl.view_unorm != VK_NULL_HANDLE) {
                        sl.tex_unorm = sl.tex;
                        sl.tex_unorm.view = sl.view_unorm;
                    }
                    if (sl.view_e5b9g9r9 != VK_NULL_HANDLE) {
                        sl.tex_e5b9g9r9 = sl.tex;
                        sl.tex_e5b9g9r9.view = sl.view_e5b9g9r9;
                    }
                    if (sl.view_r32_uint != VK_NULL_HANDLE) {
                        sl.tex_r32_uint = sl.tex;
                        sl.tex_r32_uint.view = sl.view_r32_uint;
                    }
                    if (sl.view_rgba_storage != VK_NULL_HANDLE) {
                        sl.tex_rgba_storage = sl.tex;
                        sl.tex_rgba_storage.view = sl.view_rgba_storage;
                    }
                    if (sl.view_srgb != VK_NULL_HANDLE) {
                        sl.tex_srgb = sl.tex;
                        sl.tex_srgb.view = sl.view_srgb;
                    }
                    if (r.old_view_srgb) ctx_->DestroyImageView(ctx_->device, r.old_view_srgb, nullptr);
                    if (r.old_view_rgba_st) ctx_->DestroyImageView(ctx_->device, r.old_view_rgba_st, nullptr);
                    if (r.old_view_r64) ctx_->DestroyImageView(ctx_->device, r.old_view_r64, nullptr);
                    if (r.old_view_r32) ctx_->DestroyImageView(ctx_->device, r.old_view_r32, nullptr);
                    if (r.old_view_e5) ctx_->DestroyImageView(ctx_->device, r.old_view_e5, nullptr);
                    if (r.old_view_unorm) ctx_->DestroyImageView(ctx_->device, r.old_view_unorm, nullptr);
                    if (r.old_view) ctx_->DestroyImageView(ctx_->device, r.old_view, nullptr);
                    if (r.old_image) ctx_->DestroyImage(ctx_->device, r.old_image, nullptr);
                    FreeRtMemory(r.old_mem, r.old_arena_id, r.old_arena_off, r.old_arena_sz);
                    ++compacted_rts;
                    compacted_bytes += r.new_arena_sz;
                } else {
                    if (r.new_view_srgb) ctx_->DestroyImageView(ctx_->device, r.new_view_srgb, nullptr);
                    if (r.new_view_rgba_st) ctx_->DestroyImageView(ctx_->device, r.new_view_rgba_st, nullptr);
                    if (r.new_view_r64) ctx_->DestroyImageView(ctx_->device, r.new_view_r64, nullptr);
                    if (r.new_view_r32) ctx_->DestroyImageView(ctx_->device, r.new_view_r32, nullptr);
                    if (r.new_view_e5) ctx_->DestroyImageView(ctx_->device, r.new_view_e5, nullptr);
                    if (r.new_view_unorm) ctx_->DestroyImageView(ctx_->device, r.new_view_unorm, nullptr);
                    if (r.new_view) ctx_->DestroyImageView(ctx_->device, r.new_view, nullptr);
                    if (r.new_image) ctx_->DestroyImage(ctx_->device, r.new_image, nullptr);
                    FreeRtMemory(r.new_mem, r.new_arena_id, r.new_arena_off, r.new_arena_sz);
                }
            }
        }
    }

    // GPU fences (0 and 1) are completely drained above: immediately release every empty
    // overflow rt_arena_[2..N-1] back to Direct Memory without waiting for hysteresis.
    bool freed_ovf_arena = false;
    for (uint32_t a = 2u; a < rt_arena_count_; ++a) {
        auto& ar = rt_arenas_[a];
        if (ar.mem != VK_NULL_HANDLE && ar.alloc.UsedBytes() == 0ull && ar.large_count == 0u) {
            ctx_->FreeMemory(ctx_->device, ar.mem, nullptr);
            ar.mem = VK_NULL_HANDLE;
            ar.mem_type = UINT32_MAX;
            ar.alloc.Init(0);
            ar.empty_since_frame = 0ull;
            freed_ovf_arena = true;
        }
    }
    if (freed_ovf_arena) {
        while (rt_arena_count_ > 2u && rt_arenas_[rt_arena_count_ - 1u].mem == VK_NULL_HANDLE) {
            --rt_arena_count_;
        }
        SyncRtArenaMemoryAccount();
    }

    const auto budget = platform::MemoryAccount::QueryDmBudget(0ull);
    platform::Log("gpu_rec: scene-transition purge freed %u tex + %u rt + %u depth + %u vol + ssbo_pool "
                  "(kept_compact=%u/%.1f MiB compacted=%u/%.1f MiB dm_free=%llu MiB largest=%llu MiB arenas=%u rt_act=%u)",
                  freed_tex, freed_rt, freed_depth, freed_vol, kept_compact,
                  static_cast<double>(kept_compact_bytes) / (1024.0 * 1024.0),
                  compacted_rts, static_cast<double>(compacted_bytes) / (1024.0 * 1024.0),
                  static_cast<unsigned long long>(budget.free_bytes / (1024ull * 1024ull)),
                  static_cast<unsigned long long>(budget.largest_free_bytes / (1024ull * 1024ull)),
                  rt_arena_count_, rt_pool_active_);
}

} // namespace mariachii::gpu
