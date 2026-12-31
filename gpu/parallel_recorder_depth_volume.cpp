// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "gpu/parallel_recorder_internal.h"
#include "gpu/parallel_recorder_rt_internal.h"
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

using namespace rt_internal;

VkFormat ParallelRecorder::ResolvePassDepthFormat(const PassBatch& pass) const {
    // Disabled Zeta means there is no depth attachment. An unrelated fallback
    // can be smaller than the active color mip and invalidate the render area.
    if (pass.zeta_va == 0 && pass.HasAnyColorRt()) return VK_FORMAT_UNDEFINED;
    const bool depth_only = (!pass.HasAnyColorRt() && pass.zeta_va != 0);
    if (!depth_only && pass.rt_depth >= 2u) {
        const uint32_t att_cnt = (pass.rt_count >= 1u && pass.rt_count <= 8u) ? pass.rt_count : 1u;
        uint32_t ri_layer_count = 1u;
        for (uint32_t r = 0; r < att_cnt; ++r) {
            const uint64_t rva = (r == 0 && pass.rt_vas[0] == 0) ? pass.rt_va : pass.rt_vas[r];
            const auto vt = FindVolumeTarget(rva, pass, r);
            if (vt.slot >= 0 && vt.layered && vol_pool_[vt.slot].layered_view != VK_NULL_HANDLE) {
                const auto& vl = vol_pool_[vt.slot];
                const uint32_t total_layers = (vl.tex_type == 2u) ? vl.depth : vl.array_layers;
                const uint32_t want_layers = (pass.rt_depth >= 2u && pass.rt_depth <= total_layers)
                                                 ? pass.rt_depth : total_layers;
                if (want_layers > ri_layer_count) ri_layer_count = want_layers;
            }
        }
        if (ri_layer_count > 1u) {
            int dslot = -1;
            if (pass.zeta_va != 0) {
                for (uint32_t ds = 0; ds < depth_pool_active_; ++ds) {
                    if (depth_pool_[ds].zeta_va == pass.zeta_va && depth_pool_[ds].image != VK_NULL_HANDLE) {
                        dslot = static_cast<int>(ds);
                        break;
                    }
                }
            }
            if (dslot < 0 || depth_pool_[dslot].layers < ri_layer_count) {
                return VK_FORMAT_UNDEFINED;
            }
        }
    }
    if (pass.zeta_va < 0x100000ull) return VK_FORMAT_D32_SFLOAT_S8_UINT;
    if (pass.zeta_fmt == 0x13u) return VK_FORMAT_D16_UNORM;
    if (pass.zeta_fmt != 0u) return VK_FORMAT_D32_SFLOAT_S8_UINT;
    const uint32_t pzw = (pass.zeta_width >= 16u ? pass.zeta_width : pass.width);
    const uint32_t pzh = (pass.zeta_height >= 16u ? pass.zeta_height : pass.height);
    for (uint32_t s = 0; s < depth_pool_active_; ++s) {
        const auto& dl = depth_pool_[s];
        if (dl.image != VK_NULL_HANDLE && dl.vk_fmt != VK_FORMAT_D32_SFLOAT_S8_UINT &&
            dl.layer_stride > 0 && pass.zeta_va >= dl.zeta_va &&
            pass.zeta_va < dl.zeta_va + static_cast<uint64_t>(dl.layers) * dl.layer_stride) {
            const uint64_t diff = pass.zeta_va - dl.zeta_va;
            const uint32_t rem = static_cast<uint32_t>(diff % dl.layer_stride);
            for (uint32_t m = 0; m < dl.mip_levels && m < 8u; ++m) {
                const uint32_t mw = (dl.width >> m) > 0u ? (dl.width >> m) : 1u;
                const uint32_t mh = (dl.height >> m) > 0u ? (dl.height >> m) : 1u;
                if ((rem == dl.mip_offsets[m] || (diff == 0ull && m == pass.zeta_mip)) &&
                    pzw == mw && pzh == mh) {
                    return dl.vk_fmt;
                }
            }
        }
    }
    return VK_FORMAT_D32_SFLOAT_S8_UINT;
}

size_t ParallelRecorder::ReapCompletedSparse(bool include_ubo) {
    size_t freed = tex_cache_.ReapCompletedStaging();
    freed += desc_buf_.ReapCompletedChunks();
    freed += mesh_arena_.ReapCompletedChunks();
    freed += vtx_ring_.ReapCompletedChunks();
    freed += ssbo_pool_.ReapCompletedChunks();
    if (include_ubo) freed += ubo_ring_.ReapCompletedChunks();
    return freed;
}

bool ParallelRecorder::EnsureDepthSlot(uint32_t s, uint32_t w, uint32_t h, uint32_t layers,
                                       VkFormat vk_fmt, DepthReservation* reservation, uint8_t want_samples) {
    if (s >= kMaxDepthSlots) return false;
    const uint8_t eff_samples = (want_samples == 2u || want_samples == 4u || want_samples == 8u) ? want_samples : 1u;
    if (w < 16u) w = kDefaultRtDimW;
    if (h < 16u) h = kDefaultRtDimH;
    const uint32_t hw_max_dim = (ctx_ && ctx_->max_image_dim_2d >= 4096u) ? ctx_->max_image_dim_2d : 4096u;
    const uint32_t max_w = (kMaxRtDimW < hw_max_dim) ? kMaxRtDimW : hw_max_dim;
    const uint32_t max_h = (kMaxRtDimH < hw_max_dim) ? kMaxRtDimH : hw_max_dim;
    if (w > max_w) w = max_w;
    if (h > max_h) h = max_h;
    if (layers < 1u) layers = 1u;
    if (layers > 8u) layers = 8u;
    const VkFormat eff_fmt = (vk_fmt == VK_FORMAT_D16_UNORM) ? VK_FORMAT_D16_UNORM : VK_FORMAT_D32_SFLOAT_S8_UINT;
    auto& dl = depth_pool_[s];
    if (dl.image != VK_NULL_HANDLE && dl.vk_fmt == eff_fmt && dl.samples == eff_samples &&
        dl.mip_levels == 1u && dl.width == w && dl.height == h && dl.layers == layers) return true;
    if (dl.image != VK_NULL_HANDLE || dl.mem != VK_NULL_HANDLE) {
        RetiredDepthImg rd{};
        rd.att_view = dl.att_view;
        rd.view = dl.view;
        rd.view_array = dl.view_array;
        for (uint32_t l = 0; l < 8u; ++l) {
            rd.layer_views[l] = dl.layer_views[l];
            dl.layer_views[l] = VK_NULL_HANDLE;
        }
        rd.layer_mip_views = std::move(dl.layer_mip_views);
        dl.layer_mip_views.clear();
        rd.image = dl.image;
        rd.mem = dl.mem;
        rd.retire_frame = gpu_submit_seq_ + 1ull;
        rd.width = dl.width;
        rd.height = dl.height;
        rd.layers = dl.layers;
        rd.mip_levels = dl.mip_levels;
        rd.vk_fmt = dl.vk_fmt;
        rd.samples = dl.samples;
        rd.arena_id = dl.arena_id;
        rd.arena_off = dl.arena_off;
        rd.arena_sz = dl.arena_sz;
        rd.swiz_table = dl.swiz_table;
        dl.swiz_table = nullptr;
        retired_depths_.push_back(std::move(rd));
        if (++desc_cache_epoch_ == 0) desc_cache_epoch_ = 1;
        if (++rt_struct_epoch_ == 0ull) rt_struct_epoch_ = 1ull;
    } else {
        DestroySwizzledViewTable(dl.swiz_table);
    }
    dl.mip_levels = 1u;
    dl.vk_fmt = eff_fmt;
    dl.samples = eff_samples;
    dl.att_view = VK_NULL_HANDLE;
    dl.view_array = VK_NULL_HANDLE;
    dl.view = VK_NULL_HANDLE;
    dl.image = VK_NULL_HANDLE;
    dl.mem = VK_NULL_HANDLE;
    dl.tex = {};
    dl.tex_array = {};
    dl.layout = VK_IMAGE_LAYOUT_UNDEFINED;
    dl.layout_init = false;
    dl.layer_used_mask = 0u;
    dl.ever_layer_used_mask = 0u;
    dl.width = 0;
    dl.height = 0;
    dl.layers = 1;
    dl.arena_id = -1; dl.arena_off = 0; dl.arena_sz = 0;

    // Fast path: recycle an identical GPU-quiescent D32S8 depth image from retired_depths_.
    const uint64_t cur_rt_frame = gpu_submit_seq_ + 1ull;
    for (size_t ri = 0; ri < retired_depths_.size(); ++ri) {
        auto& rd = retired_depths_[ri];
        if (rd.retire_frame + 3ull <= cur_rt_frame &&
            rd.image != VK_NULL_HANDLE && rd.mem != VK_NULL_HANDLE &&
            rd.view != VK_NULL_HANDLE && rd.att_view != VK_NULL_HANDLE &&
            rd.vk_fmt == eff_fmt && rd.samples == eff_samples && rd.mip_levels == 1u &&
            rd.width == w && rd.height == h && rd.layers == layers &&
            rd.layer_mip_views.empty()) {
            dl.image = rd.image;
            dl.mem = rd.mem;
            dl.view = rd.view;
            dl.view_array = rd.view_array;
            dl.att_view = rd.att_view;
            dl.arena_id = rd.arena_id;
            dl.arena_off = rd.arena_off;
            dl.arena_sz = rd.arena_sz;
            for (uint32_t l = 0; l < 8u; ++l) dl.layer_views[l] = rd.layer_views[l];
            DestroySwizzledViewTable(rd.swiz_table);
            if (ri + 1u < retired_depths_.size()) retired_depths_[ri] = std::move(retired_depths_.back());
            retired_depths_.pop_back();
            dl.width = w;
            dl.height = h;
            dl.layers = layers;
            dl.samples = eff_samples;
            dl.tex = {};
            dl.tex.gpu_va = dl.zeta_va; dl.tex.width = w; dl.tex.height = h;
            dl.tex.image = dl.image; dl.tex.memory = dl.mem; dl.tex.view = dl.view;
            dl.tex_array = dl.tex;
            dl.tex_array.view = (dl.view_array != VK_NULL_HANDLE) ? dl.view_array : dl.view;
            dl.layout = VK_IMAGE_LAYOUT_UNDEFINED;
            dl.layout_init = false;
            dl.layer_used_mask = 0u;
            dl.ever_layer_used_mask = 0u;
            return true;
        }
    }

    const bool prepared = (eff_samples == 1u) && reservation &&
        reservation->Take(dl.zeta_va, w, h, layers, eff_fmt, dl.image, dl.mem);
    if (!prepared) {
        const auto info = DepthReservation::Describe(w, h, layers, eff_fmt,
                                                     static_cast<VkSampleCountFlagBits>(eff_samples));
        if (ctx_->CreateImage(ctx_->device, &info, nullptr, &dl.image) != VK_SUCCESS) return false;
    }
    ConstructingSlotGuard dp_slot_guard(g_constructing_dp_slot, s);
    dl.last_used_frame = gpu_submit_seq_ + 1ull;
    VkMemoryRequirements req{};
    ctx_->GetImageMemoryRequirements(ctx_->device, dl.image, &req);
    const uint32_t mt = ctx_->FindMemoryType(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (mt == UINT32_MAX) {
        if (prepared) {
            ctx_->FreeMemory(ctx_->device, dl.mem, nullptr);
            dl.mem = VK_NULL_HANDLE;
        }
        ctx_->DestroyImage(ctx_->device, dl.image, nullptr);
        dl.image = VK_NULL_HANDLE;
        return false;
    }
    VkMemoryAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = mt;
    auto try_alloc_dp_mem = [&]() -> bool {
        if (AllocRtMemory(req.size, req.alignment, mt, &dl.mem, &dl.arena_id, &dl.arena_off, &dl.arena_sz)) {
            return true;
        }
        dl.arena_id = -1; dl.arena_off = 0; dl.arena_sz = 0;
        if (ctx_->AllocateMemory(ctx_->device, &ai, nullptr, &dl.mem) == VK_SUCCESS) {
            GlobalDedicatedMemAccount().AddDepth(dl.mem, req.size);
            return true;
        }
        return false;
    };
    bool allocated = prepared;
    if (prepared) {
        GlobalDedicatedMemAccount().AddDepth(dl.mem, req.size);
    } else {
        allocated = try_alloc_dp_mem();
        if (!allocated && ReapCompletedSparse(false)) allocated = try_alloc_dp_mem();
    }
    if (!allocated) {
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
            ReapCompletedSparse(false);
            reap_all_retired_rts();
            ReapAllRetiredDepths();
            ReapAllRetiredVols();
            tex_cache_.ReapAllRetired();
            tex_cache_.ReleaseEmptySlabs(false);
        } else {
            reap_all_retired_rts();
            ReapAllRetiredDepths();
            ReapAllRetiredVols();
        }
        if (!try_alloc_dp_mem()) {
            if (oom_sweep_frame_ != cf) {
                tex_cache_.EvictStale(240u);
                tex_cache_.ReapAllRetired();
                tex_cache_.ReleaseEmptySlabs(false);
            }
            if (!try_alloc_dp_mem() && oom_sweep_frame_ != cf) {
                oom_sweep_frame_ = cf;
                auto evict_rt_slot_if_old = [&](uint32_t rs, uint64_t age) {
                    if (rt_pool_[rs].image == VK_NULL_HANDLE) return;
                    if (rt_pool_[rs].CanReclaim(cf, age)) {
                        DestroyRtSlotImmediate(rs);
                    }
                };
                const uint32_t max_rt_evict = (rt_pool_active_ < kMaxRtSlots - 11u) ? rt_pool_active_ : (kMaxRtSlots - 11u);
                for (uint32_t rs = 1u; rs < max_rt_evict; ++rs) {
                    evict_rt_slot_if_old(rs, 1ull);
                }
                for (uint32_t rs = kMaxRtSlots - 11u; rs + 2u < kMaxRtSlots; ++rs) {
                    evict_rt_slot_if_old(rs, 1ull);
                }
                for (uint32_t ds = 0u; ds < depth_pool_active_; ++ds) {
                    if (ds == s || depth_pool_[ds].image == VK_NULL_HANDLE) continue;
                    const auto& edl = depth_pool_[ds];
                    const bool is_static_shadow =
                        (edl.mip_levels > 1u || !edl.layer_mip_views.empty() ||
                         (edl.vk_fmt == VK_FORMAT_D16_UNORM && (edl.layers > 1u || edl.layer_stride > 0ull)));
                    if (edl.last_used_frame + (is_static_shadow ? 30ull : 1ull) < cf) {
                        DestroyDepthSlot(ds);
                    }
                }
                while (depth_pool_active_ > 0u && depth_pool_[depth_pool_active_ - 1u].zeta_va == 0 &&
                       depth_pool_[depth_pool_active_ - 1u].image == VK_NULL_HANDLE) {
                    --depth_pool_active_;
                }
                for (uint32_t vs = 0u; vs < vol_pool_active_; ++vs) {
                    if (vol_pool_[vs].IsTransientLarge() &&
                        vol_pool_[vs].last_used_frame + 1ull < cf) {
                        DestroyVolSlot(vs);
                    }
                }
                if (dl.mem == VK_NULL_HANDLE && !try_alloc_dp_mem()) {
                    tex_cache_.EvictStale(60u, /*emergency_lru=*/true);
                    tex_cache_.ReapAllRetired();
                    tex_cache_.ReleaseEmptySlabs(false);
                }
                while (vol_pool_active_ > 0u && vol_pool_[vol_pool_active_ - 1u].image == VK_NULL_HANDLE) {
                    --vol_pool_active_;
                }
                tex_cache_.EvictStale(90u, /*emergency_lru=*/true);
                tex_cache_.ReapAllRetired();
                tex_cache_.ReleaseEmptySlabs(false);
                if (++desc_cache_epoch_ == 0) desc_cache_epoch_ = 1;
            }
            if (!try_alloc_dp_mem() && rt_oom_hard_frame_ != cf) {
                rt_oom_hard_frame_ = cf;
                ctx_->LockQueue();
                ctx_->WaitDevice();
                ctx_->UnlockQueue();
                reap_all_retired_rts();
                ReapAllRetiredDepths();
                ReapAllRetiredVols();
                if (!try_alloc_dp_mem()) {
                    const uint32_t max_rt_evict = (rt_pool_active_ < kMaxRtSlots - 11u) ? rt_pool_active_ : (kMaxRtSlots - 11u);
                    for (uint32_t rs = 1u; rs < max_rt_evict; ++rs) {
                        if (rt_pool_[rs].image == VK_NULL_HANDLE) continue;
                        if ((rt_pool_[rs].width > 256u || rt_pool_[rs].height > 256u) &&
                            rt_pool_[rs].CanReclaim(cf, 1ull)) {
                            DestroyRtSlotImmediate(rs);
                        }
                    }
                    const bool need_jumbo = (req.size >= 64ull * 1024 * 1024);
                    for (uint32_t ds = 0u; ds < depth_pool_active_; ++ds) {
                        if (ds == s || depth_pool_[ds].image == VK_NULL_HANDLE) continue;
                        const auto& edl = depth_pool_[ds];
                        const bool is_static_shadow =
                            (edl.mip_levels > 1u || !edl.layer_mip_views.empty() ||
                             (edl.vk_fmt == VK_FORMAT_D16_UNORM && (edl.layers > 1u || edl.layer_stride > 0ull)));
                        const uint64_t min_age = is_static_shadow ? 30ull : 1ull;
                        if (edl.last_used_frame + min_age < cf ||
                            (need_jumbo && edl.arena_sz >= 64ull * 1024 * 1024 && edl.last_used_frame < cf)) {
                            DestroyDepthSlot(ds);
                        }
                    }
                    if (++desc_cache_epoch_ == 0) desc_cache_epoch_ = 1;
                }
                if (dl.mem == VK_NULL_HANDLE && !try_alloc_dp_mem()) {
                    tex_cache_.EvictStale(60u, /*emergency_lru=*/true);
                    tex_cache_.ReapAllRetired();
                    tex_cache_.ReleaseEmptySlabs(false);
                }
            }
            if (dl.mem == VK_NULL_HANDLE && !try_alloc_dp_mem()) {
                platform::Log("gpu_rec: EnsureDepthSlot OOM slot=%u %ux%ux%u req=%.1f MiB "
                              "arenas=%u[%.0f/%u,%.0f/%u,%.0f/%u,%.0f/%u,%.0f/%u,%.0f/%u] ret=%zu/%zu",
                              s, w, h, layers, static_cast<double>(req.size) / (1024.0 * 1024.0),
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
                if (dl.image != VK_NULL_HANDLE) ctx_->DestroyImage(ctx_->device, dl.image, nullptr);
                dl.image = VK_NULL_HANDLE;
                dl.zeta_va = 0;
                return false;
            }
        }
    }
    if (dl.image == VK_NULL_HANDLE ||
        ctx_->BindImageMemory(ctx_->device, dl.image, dl.mem, dl.arena_id >= 0 ? dl.arena_off : 0ull) != VK_SUCCESS) {
        FreeRtMemory(dl.mem, dl.arena_id, dl.arena_off, dl.arena_sz);
        if (dl.image != VK_NULL_HANDLE) ctx_->DestroyImage(ctx_->device, dl.image, nullptr);
        dl.mem = VK_NULL_HANDLE;
        dl.arena_id = -1; dl.arena_off = 0; dl.arena_sz = 0;
        dl.image = VK_NULL_HANDLE;
        dl.zeta_va = 0;
        return false;
    }

    const VkImageAspectFlags att_asp = (eff_fmt == VK_FORMAT_D16_UNORM)
                                           ? VK_IMAGE_ASPECT_DEPTH_BIT
                                           : (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT);
    VkImageViewCreateInfo ivci{};
    ivci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    ivci.image = dl.image;
    ivci.viewType = (layers > 1u) ? VK_IMAGE_VIEW_TYPE_2D_ARRAY : VK_IMAGE_VIEW_TYPE_2D;
    ivci.format = eff_fmt;
    ivci.subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, layers};
    if (ctx_->CreateImageView(ctx_->device, &ivci, nullptr, &dl.view) != VK_SUCCESS) {
        FreeRtMemory(dl.mem, dl.arena_id, dl.arena_off, dl.arena_sz);
        ctx_->DestroyImage(ctx_->device, dl.image, nullptr);
        dl.mem = VK_NULL_HANDLE;
        dl.arena_id = -1; dl.arena_off = 0; dl.arena_sz = 0;
        dl.image = VK_NULL_HANDLE;
        return false;
    }

    VkImageViewCreateInfo arr_ci = ivci;
    arr_ci.viewType = VK_IMAGE_VIEW_TYPE_2D_ARRAY;
    if (ctx_->CreateImageView(ctx_->device, &arr_ci, nullptr, &dl.view_array) != VK_SUCCESS) {
        dl.view_array = VK_NULL_HANDLE;
    }

    VkImageViewCreateInfo avci = ivci;
    avci.subresourceRange = {att_asp, 0, 1, 0, layers};
    if (ctx_->CreateImageView(ctx_->device, &avci, nullptr, &dl.att_view) != VK_SUCCESS) {
        return false;
    }

    for (uint32_t l = 0; l < layers; ++l) {
        VkImageViewCreateInfo lci{};
        lci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        lci.image = dl.image;
        lci.viewType = VK_IMAGE_VIEW_TYPE_2D;
        lci.format = eff_fmt;
        lci.subresourceRange = {att_asp, 0, 1, l, 1};
        if (ctx_->CreateImageView(ctx_->device, &lci, nullptr, &dl.layer_views[l]) != VK_SUCCESS) return false;
    }
    dl.width = w;
    dl.height = h;
    dl.layers = layers;
    dl.tex = {};
    dl.tex.gpu_va = dl.zeta_va; dl.tex.width = w; dl.tex.height = h;
    dl.tex.image = dl.image; dl.tex.memory = dl.mem; dl.tex.view = dl.view;
    dl.tex_array = dl.tex;
    dl.tex_array.view = (dl.view_array != VK_NULL_HANDLE) ? dl.view_array : dl.view;
    dl.layout = VK_IMAGE_LAYOUT_UNDEFINED;
    dl.layout_init = false;
    dl.layer_used_mask = 0u;
    dl.ever_layer_used_mask = 0u;
    return true;
}

uint32_t ParallelRecorder::AcquireDepthSlot() {
    constexpr uint32_t scratch = kMaxDepthSlots - 1u;
    for (uint32_t s = 0; s < depth_pool_active_; ++s) {
        if (!depth_pool_[s].zeta_va && !depth_pool_[s].image) return s;
    }
    if (depth_pool_active_ < scratch) return depth_pool_active_++;

    // Reclaim only idle transient images. Keep depth arrays and all bindings
    // of this frame intact, including those referenced by earlier draws.
    uint32_t candidate = scratch;
    uint64_t oldest = gpu_submit_seq_ > kFramesInFlight ? gpu_submit_seq_ - kFramesInFlight : 0;
    for (uint32_t s = 0; s < depth_pool_active_; ++s) {
        const auto& d = depth_pool_[s];
        if (d.layers == 1 && d.mip_levels == 1 && d.layer_mip_views.empty() && d.last_used_frame < oldest) {
            candidate = s;
            oldest = d.last_used_frame;
        }
    }
    if (candidate < scratch) RetireDepthSlot(candidate, oldest);
    else platform::Log("gpu_rec: no idle depth slot (active=%u)", depth_pool_active_);
    return candidate;
}

int ParallelRecorder::EnsureGpuDepthArraySlot(uint64_t base_va, uint32_t w, uint32_t h,
                                              uint32_t layers, uint32_t mips,
                                              uint64_t layer_stride, const uint32_t* mip_offs,
                                              VkCommandBuffer init_cb) {
    if (base_va < 0x100000ull || w < 16u || h < 16u || layers < 2u || layers > 256u || mips < 1u || mips > 8u) {
        return -1;
    }
    for (uint32_t s = 0; s < depth_pool_active_; ++s) {
        if (depth_pool_[s].zeta_va == base_va && depth_pool_[s].width == w && depth_pool_[s].height == h &&
            depth_pool_[s].layers == layers && depth_pool_[s].mip_levels == mips &&
            depth_pool_[s].image != VK_NULL_HANDLE) {
            depth_pool_[s].last_used_frame = gpu_submit_seq_ + 1ull;
            return static_cast<int>(s);
        }
    }
    const uint32_t s = AcquireDepthSlot();
    if (s >= kMaxDepthSlots - 1u) return -1;
    return CreateDepthArraySlot(s, base_va, w, h, layers, mips, layer_stride, mip_offs, init_cb);
}

int ParallelRecorder::CreateDepthArraySlot(uint32_t s, uint64_t base_va, uint32_t w, uint32_t h,
                                           uint32_t layers, uint32_t mips, uint64_t layer_stride,
                                           const uint32_t* mip_offs, VkCommandBuffer init_cb) {
    auto& dl = depth_pool_[s];
    if (dl.image != VK_NULL_HANDLE) {
        ctx_->LockQueue();
        ctx_->WaitDevice();
        ctx_->UnlockQueue();
        if (++desc_cache_epoch_ == 0) desc_cache_epoch_ = 1;
        DestroyDepthSlot(s);
    }

    VkImageCreateInfo ici{};
    ici.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ici.imageType = VK_IMAGE_TYPE_2D;
    ici.format = VK_FORMAT_D16_UNORM;
    ici.extent = {w, h, 1u};
    ici.mipLevels = mips;
    ici.arrayLayers = layers;
    ici.samples = VK_SAMPLE_COUNT_1_BIT;
    ici.tiling = VK_IMAGE_TILING_OPTIMAL;
    ici.usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    if (ctx_->CreateImage(ctx_->device, &ici, nullptr, &dl.image) != VK_SUCCESS) return -1;
    ConstructingSlotGuard dp_arr_guard(g_constructing_dp_slot, s);
    dl.last_used_frame = gpu_submit_seq_ + 1ull;

    VkMemoryRequirements req{};
    ctx_->GetImageMemoryRequirements(ctx_->device, dl.image, &req);
    const uint32_t mt = ctx_->FindMemoryType(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (mt == UINT32_MAX) {
        ctx_->DestroyImage(ctx_->device, dl.image, nullptr);
        dl.image = VK_NULL_HANDLE;
        return -1;
    }
    dl.arena_id = -1;
    dl.arena_off = 0ull;
    dl.arena_sz = 0ull;
    if (req.size > kRtArenaBytes ||
        !AllocRtMemory(req.size, req.alignment, mt, &dl.mem, &dl.arena_id, &dl.arena_off, &dl.arena_sz,
                       /*persistent_hint=*/true)) {
        VkMemoryAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        ai.allocationSize = req.size;
        ai.memoryTypeIndex = mt;
        if (ctx_->AllocateMemory(ctx_->device, &ai, nullptr, &dl.mem) != VK_SUCCESS) {
            ctx_->DestroyImage(ctx_->device, dl.image, nullptr);
            dl.image = VK_NULL_HANDLE;
            return -1;
        }
        dl.arena_id = -1;
        GlobalDedicatedMemAccount().AddDepth(dl.mem, req.size);
    }
    if (dl.image == VK_NULL_HANDLE ||
        ctx_->BindImageMemory(ctx_->device, dl.image, dl.mem, dl.arena_id >= 0 ? dl.arena_off : 0ull) != VK_SUCCESS) {
        FreeRtMemory(dl.mem, dl.arena_id, dl.arena_off, dl.arena_sz);
        if (dl.image != VK_NULL_HANDLE) ctx_->DestroyImage(ctx_->device, dl.image, nullptr);
        dl.mem = VK_NULL_HANDLE;
        dl.arena_id = -1;
        dl.arena_off = 0ull;
        dl.arena_sz = 0ull;
        dl.image = VK_NULL_HANDLE;
        return -1;
    }

    VkImageViewCreateInfo ivci{};
    ivci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    ivci.image = dl.image;
    ivci.viewType = VK_IMAGE_VIEW_TYPE_2D_ARRAY;
    ivci.format = VK_FORMAT_D16_UNORM;
    ivci.subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0u, mips, 0u, layers};
    if (ctx_->CreateImageView(ctx_->device, &ivci, nullptr, &dl.view) != VK_SUCCESS) {
        FreeRtMemory(dl.mem, dl.arena_id, dl.arena_off, dl.arena_sz);
        ctx_->DestroyImage(ctx_->device, dl.image, nullptr);
        dl = {};
        return -1;
    }
    dl.view_array = dl.view;
    dl.att_view = VK_NULL_HANDLE;
    dl.zeta_va = base_va;
    dl.layer_stride = layer_stride;
    dl.last_used_frame = gpu_submit_seq_ + 1ull;
    dl.width = w;
    dl.height = h;
    dl.layers = layers;
    dl.mip_levels = mips;
    dl.vk_fmt = VK_FORMAT_D16_UNORM;
    for (uint32_t m = 0; m < mips && m < 8u; ++m) dl.mip_offsets[m] = mip_offs ? mip_offs[m] : 0u;
    dl.layer_mip_views.assign(static_cast<size_t>(layers) * mips, VK_NULL_HANDLE);
    dl.tex = {};
    dl.tex.gpu_va = base_va; dl.tex.width = w; dl.tex.height = h;
    dl.tex.image = dl.image; dl.tex.memory = dl.mem; dl.tex.view = dl.view;
    dl.tex_array = dl.tex;

    // Initialize all layers & mips to 1.0f (unshadowed) so unrendered distant tiles read 1.0f cleanly!
    if (init_cb != VK_NULL_HANDLE && ctx_->CmdClearDepthStencilImage != nullptr) {
        VkImageSubresourceRange rng{VK_IMAGE_ASPECT_DEPTH_BIT, 0u, mips, 0u, layers};
        VkImageMemoryBarrier b0{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
                                0u, VK_ACCESS_TRANSFER_WRITE_BIT,
                                VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, dl.image, rng};
        ctx_->CmdPipelineBarrier(init_cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 0, 0, nullptr, 0, nullptr, 1, &b0);
        VkClearDepthStencilValue clr{1.0f, 0u};
        ctx_->CmdClearDepthStencilImage(init_cb, dl.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &clr, 1, &rng);
        VkImageMemoryBarrier b1{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
                                VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
                                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, dl.image, rng};
        ctx_->CmdPipelineBarrier(init_cb, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 0, 0, nullptr, 0, nullptr, 1, &b1);
        dl.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        dl.layout_init = true;
        dl.ever_layer_used_mask = 0xFFu;
    } else {
        dl.layout = VK_IMAGE_LAYOUT_UNDEFINED;
        dl.layout_init = false;
        dl.ever_layer_used_mask = 0u;
    }
    platform::Log("gpu_rec: alloc GPU D16 depth array slot=%u gpu=0x%llx %ux%ux%u mips=%u stride=0x%llx (%.1f MiB)",
                  s, static_cast<unsigned long long>(base_va), w, h, layers, mips,
                  static_cast<unsigned long long>(layer_stride),
                  static_cast<double>(req.size) / (1024.0 * 1024.0));
    return static_cast<int>(s);
}

VkImageView ParallelRecorder::GetDepthLayerMipView(DepthSlot& dl, uint32_t layer, uint32_t mip) {
    if (dl.image == VK_NULL_HANDLE) return VK_NULL_HANDLE;
    if (layer >= dl.layers) layer = 0u;
    if (mip >= dl.mip_levels) mip = 0u;
    const size_t idx = static_cast<size_t>(layer) * dl.mip_levels + mip;
    if (idx >= dl.layer_mip_views.size()) {
        dl.layer_mip_views.resize(static_cast<size_t>(dl.layers) * dl.mip_levels, VK_NULL_HANDLE);
    }
    if (dl.layer_mip_views[idx] != VK_NULL_HANDLE) return dl.layer_mip_views[idx];
    VkImageViewCreateInfo lci{};
    lci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    lci.image = dl.image;
    lci.viewType = VK_IMAGE_VIEW_TYPE_2D;
    lci.format = dl.vk_fmt;
    const VkImageAspectFlags lm_asp = (dl.vk_fmt == VK_FORMAT_D16_UNORM)
                                          ? static_cast<VkImageAspectFlags>(VK_IMAGE_ASPECT_DEPTH_BIT)
                                          : static_cast<VkImageAspectFlags>(VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT);
    lci.subresourceRange = {lm_asp, mip, 1u, layer, 1u};
    if (ctx_->CreateImageView(ctx_->device, &lci, nullptr, &dl.layer_mip_views[idx]) != VK_SUCCESS) {
        return VK_NULL_HANDLE;
    }
    return dl.layer_mip_views[idx];
}

void ParallelRecorder::ReapAllRetiredDepths() {
    if (!ctx_ || !ctx_->device || retired_depths_.empty()) return;
    for (auto& rd : retired_depths_) {
        DestroyRetiredDepth(rd);
    }
    retired_depths_.clear();
    if (++desc_cache_epoch_ == 0) desc_cache_epoch_ = 1;
}

void ParallelRecorder::ReapAllRetiredVols() {
    if (!ctx_ || !ctx_->device || retired_vols_.empty()) return;
    for (auto& rv : retired_vols_) {
        DestroyRetiredVol(rv);
    }
    retired_vols_.clear();
    if (++desc_cache_epoch_ == 0) desc_cache_epoch_ = 1;
}

void ParallelRecorder::RetireDepthSlot(uint32_t s, uint64_t cur_frame) {
    if (s >= kMaxDepthSlots) return;
    auto& dl = depth_pool_[s];
    if (dl.image != VK_NULL_HANDLE || dl.mem != VK_NULL_HANDLE || dl.view != VK_NULL_HANDLE) {
        RetiredDepthImg rd{};
        rd.att_view = dl.att_view;
        rd.view = dl.view;
        rd.view_array = dl.view_array;
        for (uint32_t l = 0; l < 8u; ++l) {
            rd.layer_views[l] = dl.layer_views[l];
        }
        rd.layer_mip_views = std::move(dl.layer_mip_views);
        rd.image = dl.image;
        rd.mem = dl.mem;
        rd.retire_frame = cur_frame;
        rd.width = dl.width;
        rd.height = dl.height;
        rd.layers = dl.layers;
        rd.mip_levels = dl.mip_levels;
        rd.vk_fmt = dl.vk_fmt;
        rd.samples = dl.samples;
        rd.arena_id = dl.arena_id;
        rd.arena_off = dl.arena_off;
        rd.arena_sz = dl.arena_sz;
        rd.swiz_table = dl.swiz_table;
        dl.swiz_table = nullptr;
        retired_depths_.push_back(std::move(rd));
        if (++desc_cache_epoch_ == 0) desc_cache_epoch_ = 1;
        if (++rt_struct_epoch_ == 0ull) rt_struct_epoch_ = 1ull;
    } else {
        DestroySwizzledViewTable(dl.swiz_table);
    }
    dl = {};
}

void ParallelRecorder::RetireVolSlot(uint32_t s, uint64_t cur_frame) {
    if (s >= kMaxVolSlots) return;
    auto& vs = vol_pool_[s];
    if (vs.image != VK_NULL_HANDLE || vs.mem != VK_NULL_HANDLE || vs.view != VK_NULL_HANDLE) {
        RetiredVolImg rv{};
        rv.view = vs.view;
        rv.cube_view = vs.cube_view;
        rv.cube_array_view = vs.cube_array_view;
        rv.layered_view = vs.layered_view;
        for (uint32_t m = 0; m < 8u; ++m) {
            rv.mip_views[m] = vs.mip_views[m];
            rv.mip_views_hi[m] = vs.mip_views_hi[m];
        }
        for (uint32_t l = 0; l < 64u; ++l) {
            rv.layer_views[l] = vs.layer_views[l];
        }
        for (uint32_t l = 0; l < 24u; ++l) {
            for (uint32_t m = 0; m < 8u; ++m) {
                rv.cube_face_mip_views[l][m] = vs.cube_face_mip_views[l][m];
            }
        }
        rv.image = vs.image;
        rv.mem = vs.mem;
        rv.retire_frame = cur_frame;
        rv.swiz_table = vs.swiz_table;
        vs.swiz_table = nullptr;
        rv.sub_slice_table = vs.sub_slice_table;
        vs.sub_slice_table = nullptr;
        rv.cube_face_mip_table = vs.cube_face_mip_table;
        vs.cube_face_mip_table = nullptr;
        retired_vols_.push_back(rv);
        if (++desc_cache_epoch_ == 0) desc_cache_epoch_ = 1;
        if (++rt_struct_epoch_ == 0ull) rt_struct_epoch_ = 1ull;
    } else {
        DestroySwizzledViewTable(vs.swiz_table);
        DestroyVolSubSliceTable(vs.sub_slice_table);
        delete vs.cube_face_mip_table;
        vs.cube_face_mip_table = nullptr;
    }
    vs = {};
}

void ParallelRecorder::DestroyDepthSlot(uint32_t s) {
    if (!ctx_ || !ctx_->device || s >= kMaxDepthSlots) return;
    auto& dl = depth_pool_[s];
    if (dl.image || dl.view || dl.mem) {
        if (++rt_struct_epoch_ == 0ull) rt_struct_epoch_ = 1ull;
    }
    DestroySwizzledViewTable(dl.swiz_table);
    for (uint32_t l = 0; l < 8u; ++l) {
        if (dl.layer_views[l]) ctx_->DestroyImageView(ctx_->device, dl.layer_views[l], nullptr);
    }
    for (VkImageView v : dl.layer_mip_views) {
        if (v) ctx_->DestroyImageView(ctx_->device, v, nullptr);
    }
    dl.layer_mip_views.clear();
    if (dl.att_view) ctx_->DestroyImageView(ctx_->device, dl.att_view, nullptr);
    if (dl.view_array && dl.view_array != dl.view) {
        ctx_->DestroyImageView(ctx_->device, dl.view_array, nullptr);
    }
    if (dl.view) ctx_->DestroyImageView(ctx_->device, dl.view, nullptr);
    if (dl.image) ctx_->DestroyImage(ctx_->device, dl.image, nullptr);
    FreeRtMemory(dl.mem, dl.arena_id, dl.arena_off, dl.arena_sz);
    dl = {};
}

void ParallelRecorder::DestroyVolSlot(uint32_t s) {
    if (!ctx_ || !ctx_->device || s >= kMaxVolSlots) return;
    auto& vs = vol_pool_[s];
    if (vs.image || vs.view || vs.mem) {
        if (++rt_struct_epoch_ == 0ull) rt_struct_epoch_ = 1ull;
    }
    DestroySwizzledViewTable(vs.swiz_table);
    DestroyVolSubSliceTable(vs.sub_slice_table);
    delete vs.cube_face_mip_table;
    vs.cube_face_mip_table = nullptr;
    for (uint32_t m = 0; m < 8u; ++m) {
        if (vs.mip_views[m]) ctx_->DestroyImageView(ctx_->device, vs.mip_views[m], nullptr);
        if (vs.mip_views_hi[m]) ctx_->DestroyImageView(ctx_->device, vs.mip_views_hi[m], nullptr);
    }
    for (uint32_t l = 0; l < 64u; ++l) {
        if (vs.layer_views[l]) ctx_->DestroyImageView(ctx_->device, vs.layer_views[l], nullptr);
    }
    for (uint32_t l = 0; l < 24u; ++l) {
        for (uint32_t m = 0; m < 8u; ++m) {
            if (vs.cube_face_mip_views[l][m]) {
                ctx_->DestroyImageView(ctx_->device, vs.cube_face_mip_views[l][m], nullptr);
            }
        }
    }
    if (vs.layered_view) ctx_->DestroyImageView(ctx_->device, vs.layered_view, nullptr);
    if (vs.cube_array_view) ctx_->DestroyImageView(ctx_->device, vs.cube_array_view, nullptr);
    if (vs.cube_view) ctx_->DestroyImageView(ctx_->device, vs.cube_view, nullptr);
    if (vs.view) ctx_->DestroyImageView(ctx_->device, vs.view, nullptr);
    if (vs.image) ctx_->DestroyImage(ctx_->device, vs.image, nullptr);
    if (vs.mem) {
        GlobalDedicatedMemAccount().RemoveVol(vs.mem);
        ctx_->FreeMemory(ctx_->device, vs.mem, nullptr);
    }
    vs = {};
}

// Preflight and primary recording must agree on the exact image view.
// A range overlap alone cannot suppress allocation of a 2D attachment.
ParallelRecorder::VolumeTarget ParallelRecorder::FindVolumeTarget(
    uint64_t rva, const PassBatch& pb, uint32_t attachment) const {
    if (!rva) return {};
    VolumeTarget target;
    VolumeTarget best_cube{};
    int best_cube_rank = -1;
    uint64_t best_cube_frame = 0ull;
    const auto w = pb.width, h = pb.height;
    const auto att_cnt = pb.rt_count;
    const auto fmt = ResolvePassRtFormat(pb, attachment, rva == swapchain_rt_va_);
    for (uint32_t vs = 0; vs < vol_pool_active_; ++vs) {
        const auto& vl = vol_pool_[vs];
        if (vl.gpu_va == 0 || vl.image == VK_NULL_HANDLE || vl.format != fmt) continue;
        const bool dim_ok = (vl.width == w && vl.height == h) ||
                            (w >= vl.width && w <= vl.width + 63u && h >= vl.height && h <= vl.height + 7u);
        if (vl.tex_type == 2u && dim_ok) {
            if (vl.layer_stride != 0 && vl.layer_views[0] != VK_NULL_HANDLE && rva >= vl.gpu_va) {
                const uint64_t dz = vl.layer_stride;
                const uint32_t bd = vl.z_block_depth ? vl.z_block_depth : 16u;
                const uint64_t slab = vl.z_slab_stride;
                const uint64_t diff = rva - vl.gpu_va;
                const uint64_t blk_z = (slab > 0) ? (diff / slab) : 0ull;
                const uint64_t rem = (slab > 0) ? (diff % slab) : diff;
                if (blk_z < 8ull && (rem % dz) == 0ull && (rem / dz) < bd) {
                    const uint32_t z = static_cast<uint32_t>(blk_z * bd + (rem / dz));
                    if (z < vl.depth && z < 64u && vl.layer_views[z] != VK_NULL_HANDLE) {
                        target.slot = static_cast<int>(vs);
                        target.layer = z;
                        target.mip = 0u;
                        target.layered = false;
                        return target;
                    }
                }
            }
            if (vl.layered_view != VK_NULL_HANDLE && rva == vl.gpu_va) {
                target.slot = static_cast<int>(vs);
                target.mip = 0u;
                if (pb.rt_base_layer > 0u && pb.rt_base_layer < vl.depth && pb.rt_base_layer < 64u &&
                    vl.layer_views[pb.rt_base_layer] != VK_NULL_HANDLE) {
                    target.layer = pb.rt_base_layer;
                    target.layered = false;
                } else if (pb.rt_depth <= 1u && vl.layer_views[0] != VK_NULL_HANDLE) {
                    target.layer = 0u;
                    target.layered = false;
                } else {
                    target.layer = 0u;
                    target.layered = true;
                }
                return target;
            }
        }
        if (vl.tex_type == 5u && vl.array_layers >= 1u && vl.layer_views[0] != VK_NULL_HANDLE) {
            if (vl.width == w && vl.height == h) {
                if (rva == vl.gpu_va) {
                    target.slot = static_cast<int>(vs);
                    target.mip = 0u;
                    if (pb.rt_depth >= 2u && pb.rt_base_layer == 0u && att_cnt == 1u &&
                        vl.layered_view != VK_NULL_HANDLE) {
                        target.layer = 0u;
                        target.layered = true;
                    } else if (pb.rt_base_layer < vl.array_layers && pb.rt_base_layer < 128u &&
                               (pb.rt_base_layer < 64u ? vl.layer_views[pb.rt_base_layer] != VK_NULL_HANDLE
                                                       : vl.layer_views[0] != VK_NULL_HANDLE)) {
                        target.layer = pb.rt_base_layer;
                    } else {
                        target.layer = 0u;
                    }
                    return target;
                }
                if (vl.layer_stride != 0 && rva > vl.gpu_va) {
                    const uint64_t diff = rva - vl.gpu_va;
                    if ((diff % vl.layer_stride) == 0) {
                        const uint64_t lyr = diff / vl.layer_stride;
                        if (lyr < vl.array_layers && lyr < 128ull &&
                            (lyr < 64ull ? vl.layer_views[lyr] != VK_NULL_HANDLE
                                         : vl.layer_views[0] != VK_NULL_HANDLE)) {
                            target.slot = static_cast<int>(vs);
                            target.layer = static_cast<uint32_t>(lyr);
                            target.mip = 0u;
                            return target;
                        }
                    }
                }
            } else if (vl.mip_levels > 1u && vl.layer_stride != 0 && vl.CubeCovers(rva) &&
                       vl.cube_face_mip_views[0][0] != VK_NULL_HANDLE) {
                const uint64_t rel = rva - vl.gpu_va;
                const uint64_t lyr = rel / vl.layer_stride;
                const uint64_t in_layer = rel % vl.layer_stride;
                if (lyr < vl.array_layers && lyr < 128ull &&
                    (!pb.rt_layer_stride || pb.rt_layer_stride == vl.layer_stride)) {
                    const uint32_t bpp = VkFormatTexelBpp(fmt);
                    const uint32_t nm = std::min(vl.mip_levels, 8u);
                    for (uint32_t m = 1u; m < nm; ++m) {
                        if (in_layer != vl.cube_offsets[m]) continue;
                        const uint32_t mw = std::max(1u, vl.width >> m);
                        const uint32_t mh = std::max(1u, vl.height >> m);
                        const bool has_view = (lyr < 24ull)
                            ? (vl.cube_face_mip_views[lyr][m] != VK_NULL_HANDLE)
                            : (vl.layer_views[0] != VK_NULL_HANDLE);
                        if (GobPaddedDimScore(w, h, mw, mh, bpp) < 256u && has_view) {
                            target.slot = static_cast<int>(vs);
                            target.layer = static_cast<uint32_t>(lyr);
                            target.mip = m;
                            if (lyr == 0u && pb.rt_depth >= 2u && pb.rt_base_layer == 0u &&
                                att_cnt == 1u && vl.mip_views[m] != VK_NULL_HANDLE) {
                                target.layered = true;
                            }
                            return target;
                        }
                    }
                }
            }
        } else if ((vl.tex_type == 1u || vl.tex_type == 7u) && vl.mip_levels > 1u &&
                   vl.mip_views[0] != VK_NULL_HANDLE && rva >= vl.gpu_va) {
            const uint64_t rel = rva - vl.gpu_va;
            const uint32_t bpp = VkFormatTexelBpp(fmt);
            const uint32_t nm = std::min(vl.mip_levels, 8u);
            for (uint32_t m = 0u; m < nm; ++m) {
                if (rel != vl.cube_offsets[m]) continue;
                const uint32_t mw = std::max(1u, vl.width >> m);
                const uint32_t mh = std::max(1u, vl.height >> m);
                if (GobPaddedDimScore(w, h, mw, mh, bpp) < 256u &&
                    vl.mip_views[m] != VK_NULL_HANDLE) {
                    target.slot = static_cast<int>(vs);
                    target.layer = 0u;
                    target.mip = m;
                    return target;
                }
            }
        } else if ((vl.tex_type == 8u || vl.tex_type == 3u) &&
                   vl.cube_face_mip_views[0][0] != VK_NULL_HANDLE) {
            const auto cube_side = CubeSide(w, h, VkFormatTexelBpp(fmt));
            if (pb.rt_depth == 6u && pb.rt_base_layer == 0u && att_cnt == 1u &&
                cube_side != 0u && cube_side == vl.width && cube_side == vl.height &&
                (!pb.rt_layer_stride || !vl.layer_stride || pb.rt_layer_stride == vl.layer_stride) &&
                (rva == vl.gpu_va ||
                 (vl.array_layers == 12u && vl.layer_stride != 0 && rva == vl.gpu_va + 6 * vl.layer_stride))) {
                const int rank = (pb.rt_layer_stride && pb.rt_layer_stride == vl.layer_stride) ? 5 : 4;
                if (rank > best_cube_rank || (rank == best_cube_rank && vl.last_used_frame > best_cube_frame)) {
                    best_cube = {static_cast<int>(vs), (rva == vl.gpu_va) ? 0u : 6u, 0u, true};
                    best_cube_rank = rank;
                    best_cube_frame = vl.last_used_frame;
                }
            } else if (vl.layer_stride != 0 && vl.CubeCovers(rva)) {
                const uint64_t rel = rva - vl.gpu_va;
                const uint64_t lyr = rel / vl.layer_stride;
                const uint64_t in_face = rel % vl.layer_stride;
                if (lyr < vl.array_layers && lyr < 24ull) {
                    const int mip = CubeMip(vl.width, cube_side, in_face, vl.layer_stride, pb.rt_layer_stride,
                                            vl.cube_offsets, std::min(vl.mip_levels, 8u));
                    if (mip >= 0 && vl.cube_face_mip_views[lyr][mip] != VK_NULL_HANDLE) {
                        const bool exact_dim = (mip == 0 && cube_side == vl.width);
                        const bool exact_stride = (pb.rt_layer_stride != 0u && pb.rt_layer_stride == vl.layer_stride);
                        const int rank = (exact_dim ? 2 : 0) + (exact_stride ? 1 : 0);
                        if (rank > best_cube_rank || (rank == best_cube_rank && vl.last_used_frame > best_cube_frame)) {
                            best_cube = {static_cast<int>(vs), static_cast<uint32_t>(lyr), static_cast<uint32_t>(mip), false};
                            best_cube_rank = rank;
                            best_cube_frame = vl.last_used_frame;
                        }
                    }
                }
            }
        }
    }
    return best_cube;
}

int ParallelRecorder::FindOrAllocVolSlot(uint64_t gpu_va, uint32_t w, uint32_t h,
                                         uint32_t depth, uint32_t tex_type, VkFormat fmt,
                                         uint64_t stride, uint32_t req_mips,
                                         uint32_t z_block_depth) {
    if (gpu_va < 0x100000ull || w == 0 || h == 0 || depth == 0) return -1;
    if (w > 4096u || h > 4096u || depth > 512u) return -1;
    const uint64_t cur_vf = gpu_submit_seq_ + 1ull;
    uint32_t free_slot = kMaxVolSlots;
    for (uint32_t s = 0; s < vol_pool_active_; ++s) {
        if (vol_pool_[s].image == VK_NULL_HANDLE) {
            if (free_slot == kMaxVolSlots) free_slot = s;
            continue;
        }
        auto& slot = vol_pool_[s];
        if (slot.gpu_va != gpu_va) continue;
        if (tex_type == 3u || tex_type == 8u || slot.tex_type == 3u || slot.tex_type == 8u) {
            if (slot.tex_type != tex_type || slot.width != w || slot.height != h || slot.depth != depth ||
                (fmt != VK_FORMAT_UNDEFINED && slot.format != fmt) ||
                (req_mips > 1u && slot.mip_levels < req_mips) ||
                (stride && slot.layer_stride && slot.layer_stride != stride)) continue;
        } else if (tex_type == 5u && slot.tex_type == 2u) {
            if (slot.width != w || slot.height != h || slot.depth != depth ||
                (fmt != VK_FORMAT_UNDEFINED && slot.format != fmt)) continue;
        } else if (tex_type == 5u || slot.tex_type == 5u) {
            if (slot.tex_type != tex_type || slot.width != w || slot.height != h || slot.depth != depth ||
                (fmt != VK_FORMAT_UNDEFINED && slot.format != fmt) ||
                (req_mips > 1u && slot.mip_levels < req_mips) ||
                (stride && slot.layer_stride && slot.layer_stride != stride)) continue;
        } else if (tex_type == 1u || tex_type == 7u || slot.tex_type == 1u || slot.tex_type == 7u) {
            if (slot.tex_type != tex_type || slot.width != w || slot.height != h ||
                (fmt != VK_FORMAT_UNDEFINED && slot.format != fmt) ||
                (req_mips > 1u && slot.mip_levels < req_mips)) continue;
        } else {
            if (slot.tex_type != tex_type || slot.width != w || slot.height != h ||
                (fmt != VK_FORMAT_UNDEFINED && slot.format != fmt)) continue;
        }
        if (tex_type == 2u && z_block_depth >= 1u &&
            (slot.z_block_depth == 0u || slot.z_slab_stride == 0ull)) {
            slot.z_block_depth = (z_block_depth > 16u) ? 16u : z_block_depth;
        }
        slot.last_used_frame = cur_vf;
        slot.last_write_frame = cur_vf;
        return static_cast<int>(s);
    }
    uint32_t s = (free_slot < kMaxVolSlots) ? free_slot : vol_pool_active_;
    if (s >= kMaxVolSlots) {
        // Reclaim the oldest idle vol_pool_ slot (> 16 frames unused) instead of failing allocation.
        uint32_t oldest_slot = kMaxVolSlots;
        uint64_t oldest_frame = UINT64_MAX;
        for (uint32_t i = 0u; i < vol_pool_active_; ++i) {
            const auto& slot = vol_pool_[i];
            if (slot.image == VK_NULL_HANDLE) continue;
            if (slot.last_used_frame + 16ull < cur_vf && slot.last_used_frame < oldest_frame) {
                oldest_frame = slot.last_used_frame;
                oldest_slot = i;
            }
        }
        if (oldest_slot >= kMaxVolSlots) return -1;
        RetireVolSlot(oldest_slot, cur_vf);
        s = oldest_slot;
    }
    return CreateVolSlot(s, gpu_va, w, h, depth, tex_type, fmt, req_mips, z_block_depth, stride);
}

int ParallelRecorder::CreateVolSlot(uint32_t s, uint64_t gpu_va, uint32_t w, uint32_t h,
                                   uint32_t depth, uint32_t tex_type, VkFormat fmt, uint32_t req_mips,
                                   uint32_t z_block_depth, uint64_t stride) {
    auto& vs = vol_pool_[s];
    const bool is_3d = (tex_type == 2u);
    const bool is_cube = (tex_type == 3u) && (w == h);
    const bool is_cube_arr = (tex_type == 8u) && (w == h);
    const bool is_2d_arr = (tex_type == 5u);
    const bool is_2d_mip = (tex_type == 1u || tex_type == 7u) && req_mips > 1u;
    const uint32_t arr_layers = is_cube_arr ? (depth * 6u) : (is_cube ? 6u : (is_2d_arr ? depth : 1u));
    const bool is_cube_compat = is_cube || is_cube_arr || (is_2d_arr && (arr_layers >= 6u) && ((arr_layers % 6u) == 0u) && (w == h));
    const VkFormat vol_fmt = (fmt != VK_FORMAT_UNDEFINED) ? fmt : VK_FORMAT_R16G16B16A16_SFLOAT;
    const uint32_t vol_bpp = VkFormatTexelBpp(vol_fmt);
    uint32_t eff_bh = 16u;
    while (eff_bh > 1u && h <= (eff_bh >> 1) * 8u) eff_bh >>= 1;
    uint32_t max_possible = 1u;
    {
        uint32_t dim = w > h ? w : h;
        while (dim > 1u && max_possible < 8u) {
            dim >>= 1;
            ++max_possible;
        }
    }
    uint32_t mip_levels = 1u;
    if (is_cube || is_cube_arr) {
        if (req_mips >= 1u) {
            mip_levels = (req_mips < max_possible) ? req_mips : max_possible;
        } else if (stride > 0ull) {
            TegraMipLevelInfo probe_mi[16]{};
            ComputeTegraMipLayout(w, h, 1u, 1u, 1u, vol_bpp, eff_bh, 1u, 0u, max_possible, false, probe_mi, nullptr);
            uint32_t fit = 1u;
            while (fit < max_possible &&
                   probe_mi[fit].src_offset + probe_mi[fit].src_bytes <= stride) {
                ++fit;
            }
            mip_levels = fit;
        } else if (w >= 16u && h >= 16u) {
            mip_levels = max_possible;
        }
    } else if (is_2d_arr && req_mips > 1u && w <= 2048u && h <= 2048u) {
        mip_levels = (req_mips < max_possible) ? req_mips : max_possible;
    } else if (is_2d_arr && w <= 512u && h <= 512u && w >= 16u && h >= 16u) {
        mip_levels = max_possible;
    } else if (is_2d_mip) {
        mip_levels = (req_mips < max_possible) ? req_mips : max_possible;
    }
    VkImageCreateInfo ici{};
    ici.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    const VkFormat vol_unorm_alias = tegra::SrgbToUnormAlias(vol_fmt);
    const bool vol_is_srgb = (vol_unorm_alias != VK_FORMAT_UNDEFINED && vol_unorm_alias != vol_fmt);
    const bool vol_srgb_storage = !is_3d && vol_is_srgb && tegra::RtVkFormatSupportsStorage(vol_unorm_alias);
    const bool want_vol_storage = tegra::RtVkFormatSupportsStorage(vol_fmt) || vol_srgb_storage;
    ici.format = vol_srgb_storage ? vol_unorm_alias : vol_fmt;
    const bool is_3d_rt_compat = is_3d && (depth <= 64u);
    bool is_4bpp_mutable = !is_3d && Is32BitMutableColorFormat(vol_fmt);
    ici.flags = (is_cube_compat ? static_cast<VkImageCreateFlags>(VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT) : 0u) |
                (is_3d_rt_compat ? static_cast<VkImageCreateFlags>(VK_IMAGE_CREATE_2D_ARRAY_COMPATIBLE_BIT) : 0u) |
                ((is_4bpp_mutable || vol_srgb_storage) ? static_cast<VkImageCreateFlags>(VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT) : 0u) |
                (vol_srgb_storage ? static_cast<VkImageCreateFlags>(VK_IMAGE_CREATE_EXTENDED_USAGE_BIT) : 0u);
    ici.imageType = is_3d ? VK_IMAGE_TYPE_3D : VK_IMAGE_TYPE_2D;
    ici.extent = {w, h, is_3d ? depth : 1u};
    ici.mipLevels = mip_levels;
    ici.arrayLayers = arr_layers;
    ici.samples = VK_SAMPLE_COUNT_1_BIT;
    ici.tiling = VK_IMAGE_TILING_OPTIMAL;
    const bool allow_color_att = (is_3d_rt_compat || is_2d_arr || is_cube || is_cube_arr || is_2d_mip);
    ici.usage = VK_IMAGE_USAGE_SAMPLED_BIT |
                (want_vol_storage ? static_cast<VkImageUsageFlags>(VK_IMAGE_USAGE_STORAGE_BIT) : 0u) |
                VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                (allow_color_att ? static_cast<VkImageUsageFlags>(VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) : 0u);
    ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    VkResult cir = ctx_->CreateImage(ctx_->device, &ici, nullptr, &vs.image);
    if (cir != VK_SUCCESS && is_4bpp_mutable && !vol_srgb_storage) {
        ici.flags &= ~static_cast<VkImageCreateFlags>(VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT);
        is_4bpp_mutable = false;
        cir = ctx_->CreateImage(ctx_->device, &ici, nullptr, &vs.image);
    }
    if (cir != VK_SUCCESS && is_3d_rt_compat) {
        ici.usage &= ~VK_IMAGE_USAGE_STORAGE_BIT;
        cir = ctx_->CreateImage(ctx_->device, &ici, nullptr, &vs.image);
    }
    if (cir != VK_SUCCESS) {
        platform::Log("gpu_rec: vol CreateImage FAILED vr=%d gpu=0x%llx %ux%ux%u type=%u flags=0x%x usage=0x%x",
                      static_cast<int>(cir), static_cast<unsigned long long>(gpu_va),
                      w, h, depth, tex_type, ici.flags, ici.usage);
        return -1;
    }
    VkMemoryRequirements req{};
    ctx_->GetImageMemoryRequirements(ctx_->device, vs.image, &req);
    const uint32_t mt = ctx_->FindMemoryType(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (mt == UINT32_MAX) {
        ctx_->DestroyImage(ctx_->device, vs.image, nullptr);
        vs.image = VK_NULL_HANDLE;
        return -1;
    }
    VkMemoryAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = mt;
    if (ctx_->AllocateMemory(ctx_->device, &ai, nullptr, &vs.mem) != VK_SUCCESS) {
        ctx_->DestroyImage(ctx_->device, vs.image, nullptr);
        vs.image = VK_NULL_HANDLE;
        return -1;
    }
    GlobalDedicatedMemAccount().AddVol(vs.mem, req.size);
    if (ctx_->BindImageMemory(ctx_->device, vs.image, vs.mem, 0) != VK_SUCCESS) {
        ctx_->DestroyImage(ctx_->device, vs.image, nullptr);
        GlobalDedicatedMemAccount().RemoveVol(vs.mem);
        ctx_->FreeMemory(ctx_->device, vs.mem, nullptr);
        vs = {};
        return -1;
    }
    VkImageViewUsageCreateInfo srgb_view_usage{};
    srgb_view_usage.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO;
    srgb_view_usage.usage = ici.usage & ~static_cast<VkImageUsageFlags>(VK_IMAGE_USAGE_STORAGE_BIT);
    VkImageViewCreateInfo ivci{};
    ivci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    if (vol_srgb_storage) ivci.pNext = &srgb_view_usage;
    ivci.image = vs.image;
    ivci.viewType = is_3d ? VK_IMAGE_VIEW_TYPE_3D
                          : ((is_2d_arr || is_cube || is_cube_arr) ? VK_IMAGE_VIEW_TYPE_2D_ARRAY : VK_IMAGE_VIEW_TYPE_2D);
    ivci.format = vol_fmt;
    ivci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, mip_levels, 0, arr_layers};
    if (ctx_->CreateImageView(ctx_->device, &ivci, nullptr, &vs.view) != VK_SUCCESS) {
        GlobalDedicatedMemAccount().RemoveVol(vs.mem);
        ctx_->FreeMemory(ctx_->device, vs.mem, nullptr);
        ctx_->DestroyImage(ctx_->device, vs.image, nullptr);
        vs = {};
        return -1;
    }
    vs.gpu_va = gpu_va;
    vs.cpu_va = 0;
    vs.layer_stride = stride;
    vs.z_block_depth = (is_3d && z_block_depth >= 1u)
                           ? (z_block_depth > 16u ? 16u : z_block_depth)
                           : 0u;
    vs.width = w;
    vs.height = h;
    vs.depth = depth;
    vs.array_layers = arr_layers;
    vs.mip_levels = mip_levels;
    vs.tex_type = tex_type;
    vs.format = vol_fmt;
    vs.is_4bpp_mutable = is_4bpp_mutable;
    vs.supports_storage = (ici.usage & VK_IMAGE_USAGE_STORAGE_BIT) != 0u;
    vs.face_bytes = 0;
    if (is_cube || is_cube_arr || (is_2d_arr && mip_levels > 1u) || is_2d_mip) {
        TegraMipLevelInfo mi[16];
        ComputeTegraMipLayout(w, h, 1u, 1u, 1u, vol_bpp, eff_bh, 1u, 0u, mip_levels, false, mi, nullptr);
        for (uint32_t m = 0; m < mip_levels && m < 8u; ++m) vs.cube_offsets[m] = static_cast<uint32_t>(mi[m].src_offset);
        vs.face_bytes = mi[mip_levels - 1u].src_offset + mi[mip_levels - 1u].src_bytes;
        if (stride > 0ull && vs.face_bytes > stride) vs.face_bytes = stride;
    }
    vs.layout = VK_IMAGE_LAYOUT_UNDEFINED;
    vs.last_used_frame = gpu_submit_seq_ + 1ull;
    vs.last_write_frame = vs.last_used_frame;
    vs.layer_used_mask = 0;
    vs.mip_written_mask = 0;
    vs.ClearEverMipWritten();
    vs.tex = {};
    vs.tex.gpu_va = gpu_va; vs.tex.width = w; vs.tex.height = h;
    vs.tex.image = vs.image; vs.tex.memory = vs.mem; vs.tex.view = vs.view;
    if (allow_color_att && ((is_3d_rt_compat && depth >= 2u) ||
                            ((is_2d_arr || is_cube || is_cube_arr) && arr_layers >= 2u))) {
        VkImageViewCreateInfo layci{};
        layci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        if (vol_srgb_storage) layci.pNext = &srgb_view_usage;
        layci.image = vs.image;
        layci.viewType = VK_IMAGE_VIEW_TYPE_2D_ARRAY;
        layci.format = vol_fmt;
        layci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1u, 0, is_3d ? depth : arr_layers};
        ctx_->CreateImageView(ctx_->device, &layci, nullptr, &vs.layered_view);
    }
    if (allow_color_att && ((is_3d_rt_compat && depth >= 2u) || (is_2d_arr && arr_layers >= 1u))) {
        const uint32_t total_l = is_3d ? depth : arr_layers;
        const uint32_t nl = total_l < 64u ? total_l : 64u;
        for (uint32_t l = 0; l < nl; ++l) {
            VkImageViewCreateInfo lvci{};
            lvci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
            if (vol_srgb_storage) lvci.pNext = &srgb_view_usage;
            lvci.image = vs.image;
            lvci.viewType = VK_IMAGE_VIEW_TYPE_2D;
            lvci.format = vol_fmt;
            lvci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1u, l, 1u};
            ctx_->CreateImageView(ctx_->device, &lvci, nullptr, &vs.layer_views[l]);
        }
    }
    if (allow_color_att && (is_cube || is_cube_arr || (is_2d_arr && mip_levels > 1u))) {
        const uint32_t nl = arr_layers < 24u ? arr_layers : 24u;
        const uint32_t nm = mip_levels < 8u ? mip_levels : 8u;
        vs.cube_face_mip_table = new CubeFaceMipTable{};
        for (uint32_t l = 0; l < nl; ++l) {
            for (uint32_t m = 0; m < nm; ++m) {
                VkImageViewCreateInfo lvci{};
                lvci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
                if (vol_srgb_storage) lvci.pNext = &srgb_view_usage;
                lvci.image = vs.image;
                lvci.viewType = VK_IMAGE_VIEW_TYPE_2D;
                lvci.format = vol_fmt;
                lvci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, m, 1u, l, 1u};
                if (ctx_->CreateImageView(ctx_->device, &lvci, nullptr, &vs.cube_face_mip_views[l][m]) == VK_SUCCESS) {
                    auto& ct = vs.cube_face_mip_table->tex[l][m];
                    ct = {};
                    ct.gpu_va = gpu_va;
                    ct.width = (w >> m) > 0u ? (w >> m) : 1u;
                    ct.height = (h >> m) > 0u ? (h >> m) : 1u;
                    ct.image = vs.image;
                    ct.memory = vs.mem;
                    ct.view = vs.cube_face_mip_views[l][m];
                }
            }
        }
    }
    if (is_cube_compat) {
        if (arr_layers == 6u) {
            VkImageViewCreateInfo cvci = ivci;
            cvci.viewType = VK_IMAGE_VIEW_TYPE_CUBE;
            if (ctx_->CreateImageView(ctx_->device, &cvci, nullptr, &vs.cube_view) == VK_SUCCESS) {
                vs.cube_tex = {};
                vs.cube_tex.gpu_va = gpu_va; vs.cube_tex.width = w; vs.cube_tex.height = h;
                vs.cube_tex.image = vs.image; vs.cube_tex.memory = vs.mem; vs.cube_tex.view = vs.cube_view;
            }
        }
        VkImageViewCreateInfo caci = ivci;
        caci.viewType = VK_IMAGE_VIEW_TYPE_CUBE_ARRAY;
        if (ctx_->CreateImageView(ctx_->device, &caci, nullptr, &vs.cube_array_view) == VK_SUCCESS) {
            vs.cube_array_tex = {};
            vs.cube_array_tex.gpu_va = gpu_va; vs.cube_array_tex.width = w; vs.cube_array_tex.height = h;
            vs.cube_array_tex.image = vs.image; vs.cube_array_tex.memory = vs.mem; vs.cube_array_tex.view = vs.cube_array_view;
        }
    }
    for (uint32_t m = 0; m < mip_levels && m < 8u; ++m) {
        const uint32_t mw = (w >> m) > 0u ? (w >> m) : 1u;
        const uint32_t mh = (h >> m) > 0u ? (h >> m) : 1u;
        VkImageViewCreateInfo mvci = ivci;
        const uint32_t base_cnt = (is_cube_arr && arr_layers == 12u) ? 6u : arr_layers;
        mvci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, m, 1u, 0, base_cnt};
        if (ctx_->CreateImageView(ctx_->device, &mvci, nullptr, &vs.mip_views[m]) == VK_SUCCESS) {
            vs.mip_tex[m] = {};
            vs.mip_tex[m].gpu_va = gpu_va; vs.mip_tex[m].width = mw; vs.mip_tex[m].height = mh;
            vs.mip_tex[m].image = vs.image; vs.mip_tex[m].memory = vs.mem; vs.mip_tex[m].view = vs.mip_views[m];
        }
        if (is_cube || (is_cube_arr && arr_layers == 12u)) {
            VkImageViewCreateInfo mvhi = ivci;
            if (is_cube) mvhi.viewType = VK_IMAGE_VIEW_TYPE_CUBE;
            mvhi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, m, 1u, is_cube ? 0u : 6u, 6u};
            if (ctx_->CreateImageView(ctx_->device, &mvhi, nullptr, &vs.mip_views_hi[m]) == VK_SUCCESS) {
                vs.mip_tex_hi[m] = {};
                vs.mip_tex_hi[m].gpu_va = is_cube ? gpu_va : gpu_va + 0x84000ull;
                vs.mip_tex_hi[m].width = mw;
                vs.mip_tex_hi[m].height = mh;
                if (is_cube) vs.mip_tex_hi[m].view_key = static_cast<uint64_t>(m | (m << 4)) << 44;
                vs.mip_tex_hi[m].image = vs.image; vs.mip_tex_hi[m].memory = vs.mem; vs.mip_tex_hi[m].view = vs.mip_views_hi[m];
            }
        }
    }
    if (s >= vol_pool_active_) vol_pool_active_ = s + 1u;
    platform::Log("gpu_rec: alloc compute volume slot=%u gpu=0x%llx %ux%ux%u(L=%u) mips=%u cube=%d mut4=%d type=%u vkfmt=%d",
                  s, static_cast<unsigned long long>(gpu_va), w, h, depth, arr_layers, mip_levels,
                  is_cube_compat ? 1 : 0, is_4bpp_mutable ? 1 : 0, tex_type, static_cast<int>(ici.format));
    return static_cast<int>(s);
}

const CachedTexture* ParallelRecorder::GetRtSwizzledView(RtSlot& r, SurfaceViewVariant variant,
                                                         uint32_t swizzle_bits, uint32_t tic_fmt,
                                                         bool allow_create, uint64_t override_gpu_va,
                                                         bool want_2d_array) {
    if (r.image == VK_NULL_HANDLE) return nullptr;
    VkFormat view_fmt = r.vk_fmt;
    const CachedTexture* base_tex = &r.tex;
    SurfaceViewVariant eff_var = SurfaceViewVariant::Default;
    if (variant == SurfaceViewVariant::R32Uint && r.view_r32_uint != VK_NULL_HANDLE) {
        view_fmt = VK_FORMAT_R32_UINT;
        base_tex = &r.tex_r32_uint;
        eff_var = SurfaceViewVariant::R32Uint;
    } else if (variant == SurfaceViewVariant::R64Uint && r.view_r64_uint != VK_NULL_HANDLE) {
        return &r.tex_r64_uint;
    } else if (variant == SurfaceViewVariant::E5B9G9R9 && r.view_e5b9g9r9 != VK_NULL_HANDLE) {
        view_fmt = VK_FORMAT_E5B9G9R9_UFLOAT_PACK32;
        base_tex = &r.tex_e5b9g9r9;
        eff_var = SurfaceViewVariant::E5B9G9R9;
    } else if (variant == SurfaceViewVariant::Unorm && r.view_unorm != VK_NULL_HANDLE) {
        const VkFormat alias = tegra::SrgbToUnormAlias(r.vk_fmt);
        view_fmt = (alias != VK_FORMAT_UNDEFINED) ? alias : r.vk_fmt;
        base_tex = &r.tex_unorm;
        eff_var = SurfaceViewVariant::Unorm;
    } else if (variant == SurfaceViewVariant::Srgb && r.view_srgb != VK_NULL_HANDLE) {
        const VkFormat alias = tegra::UnormToSrgbAlias(r.vk_fmt);
        view_fmt = (alias != VK_FORMAT_UNDEFINED) ? alias : r.vk_fmt;
        base_tex = &r.tex_srgb;
        eff_var = SurfaceViewVariant::Srgb;
    } else if (variant == SurfaceViewVariant::Rgba8Storage && r.view_rgba_storage != VK_NULL_HANDLE) {
        view_fmt = VK_FORMAT_R8G8B8A8_UNORM;
        base_tex = &r.tex_rgba_storage;
        eff_var = SurfaceViewVariant::Rgba8Storage;
    }
    const uint32_t norm = tegra::NormalizeTicSwizzleForFormat(swizzle_bits, view_fmt, false, tic_fmt);
    if (!want_2d_array && tegra::IsDefaultTicSwizzle(norm, view_fmt, false)) return base_tex;
    const uint32_t key = norm | (static_cast<uint32_t>(eff_var) << 12) | (want_2d_array ? (1u << 16) : 0u);
    SwizzledViewTable* tbl = __atomic_load_n(&r.swiz_table, __ATOMIC_ACQUIRE);
    if (tbl != nullptr) {
        const uint32_t cnt = __atomic_load_n(&tbl->count, __ATOMIC_ACQUIRE);
        const uint32_t lim = (cnt < kMaxSwizzledViews) ? cnt : kMaxSwizzledViews;
        for (uint32_t i = 0; i < lim; ++i) {
            if (tbl->entries[i].key == key && tbl->entries[i].view != VK_NULL_HANDLE) {
                if (allow_create && override_gpu_va != 0ull) tbl->entries[i].tex.gpu_va = override_gpu_va;
                return &tbl->entries[i].tex;
            }
        }
    }
    if (!allow_create) return nullptr;
    if (!ctx_ || !ctx_->device) return base_tex;
    if (tbl == nullptr) {
        tbl = new SwizzledViewTable{};
        __atomic_store_n(&r.swiz_table, tbl, __ATOMIC_RELEASE);
    }
    const uint32_t cnt = tbl->count;
    if (cnt >= kMaxSwizzledViews) return base_tex;
    VkImageViewUsageCreateInfo usage_ci{};
    usage_ci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO;
    usage_ci.usage = VK_IMAGE_USAGE_SAMPLED_BIT;
    VkImageViewCreateInfo ivci{};
    ivci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    ivci.pNext = &usage_ci;
    ivci.image = r.image;
    ivci.viewType = want_2d_array ? VK_IMAGE_VIEW_TYPE_2D_ARRAY : VK_IMAGE_VIEW_TYPE_2D;
    ivci.format = view_fmt;
    ivci.components = tegra::MapTicSwizzle(norm);
    ivci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u};
    VkImageView view = VK_NULL_HANDLE;
    if (ctx_->CreateImageView(ctx_->device, &ivci, nullptr, &view) != VK_SUCCESS || view == VK_NULL_HANDLE) {
        return base_tex;
    }
    auto& e = tbl->entries[cnt];
    e.key = key;
    e.view = view;
    e.tex = *base_tex;
    if (override_gpu_va != 0ull) e.tex.gpu_va = override_gpu_va;
    e.tex.view = view;
    e.tex.view_2d_array = want_2d_array ? view : VK_NULL_HANDLE;
    e.tex.view_is_2d = !want_2d_array;
    __atomic_store_n(&tbl->count, cnt + 1u, __ATOMIC_RELEASE);
    return &e.tex;
}

const CachedTexture* ParallelRecorder::GetDepthSwizzledView(DepthSlot& d, bool want_array,
                                                            uint32_t swizzle_bits, uint32_t tic_fmt,
                                                            uint32_t comp_type, bool allow_create,
                                                            uint64_t override_gpu_va) {
    if (d.image == VK_NULL_HANDLE) return nullptr;
    const bool use_array = want_array && d.view_array != VK_NULL_HANDLE;
    const CachedTexture* base_tex = use_array ? &d.tex_array : &d.tex;
    // `comp_type` is the component type of the TIC's selected channel (TicSampledCompType(tic[0])):
    // depth is always UNORM(2)/FLOAT(5), while stencil is always UINT(4).
    const bool want_stencil = (d.vk_fmt == VK_FORMAT_D32_SFLOAT_S8_UINT && comp_type == 4u);
    const uint32_t norm = tegra::NormalizeTicSwizzleForFormat(swizzle_bits, d.vk_fmt, true, tic_fmt, want_stencil);
    if (!want_stencil && tegra::IsDefaultTicSwizzle(norm, d.vk_fmt, true)) return base_tex;
    const uint32_t key = norm | (use_array ? (1u << 12) : 0u) | (want_stencil ? (1u << 13) : 0u);
    SwizzledViewTable* tbl = __atomic_load_n(&d.swiz_table, __ATOMIC_ACQUIRE);
    if (tbl != nullptr) {
        const uint32_t cnt = __atomic_load_n(&tbl->count, __ATOMIC_ACQUIRE);
        const uint32_t lim = (cnt < kMaxSwizzledViews) ? cnt : kMaxSwizzledViews;
        for (uint32_t i = 0; i < lim; ++i) {
            if (tbl->entries[i].key == key && tbl->entries[i].view != VK_NULL_HANDLE) {
                if (allow_create && override_gpu_va != 0ull) tbl->entries[i].tex.gpu_va = override_gpu_va;
                return &tbl->entries[i].tex;
            }
        }
    }
    if (!allow_create) return nullptr;
    if (!ctx_ || !ctx_->device) return base_tex;
    if (tbl == nullptr) {
        tbl = new SwizzledViewTable{};
        __atomic_store_n(&d.swiz_table, tbl, __ATOMIC_RELEASE);
    }
    const uint32_t cnt = tbl->count;
    if (cnt >= kMaxSwizzledViews) return base_tex;
    VkImageViewUsageCreateInfo usage_ci{};
    usage_ci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO;
    usage_ci.usage = VK_IMAGE_USAGE_SAMPLED_BIT;
    VkImageViewCreateInfo ivci{};
    ivci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    ivci.pNext = &usage_ci;
    ivci.image = d.image;
    ivci.viewType = (use_array || d.layers > 1u || d.layer_stride > 0ull)
                        ? VK_IMAGE_VIEW_TYPE_2D_ARRAY
                        : VK_IMAGE_VIEW_TYPE_2D;
    ivci.format = d.vk_fmt;
    ivci.components = tegra::MapTicSwizzle(norm);
    ivci.subresourceRange = {want_stencil ? static_cast<VkImageAspectFlags>(VK_IMAGE_ASPECT_STENCIL_BIT)
                                          : static_cast<VkImageAspectFlags>(VK_IMAGE_ASPECT_DEPTH_BIT),
                             0u, d.mip_levels, 0u, d.layers};
    VkImageView view = VK_NULL_HANDLE;
    if (ctx_->CreateImageView(ctx_->device, &ivci, nullptr, &view) != VK_SUCCESS || view == VK_NULL_HANDLE) {
        return base_tex;
    }
    auto& e = tbl->entries[cnt];
    e.key = key;
    e.view = view;
    e.tex = *base_tex;
    if (override_gpu_va != 0ull) e.tex.gpu_va = override_gpu_va;
    e.tex.view = view;
    __atomic_store_n(&tbl->count, cnt + 1u, __ATOMIC_RELEASE);
    return &e.tex;
}

static uint32_t VolAliasFormatTag(VkFormat fmt) {
    switch (fmt) {
    case VK_FORMAT_R32_UINT: return 1u;
    case VK_FORMAT_R32_SINT: return 2u;
    case VK_FORMAT_R32_SFLOAT: return 3u;
    case VK_FORMAT_R8G8B8A8_UNORM: return 4u;
    case VK_FORMAT_R8G8B8A8_SNORM: return 5u;
    case VK_FORMAT_R8G8B8A8_USCALED: return 6u;
    case VK_FORMAT_R8G8B8A8_SSCALED: return 7u;
    case VK_FORMAT_R8G8B8A8_UINT: return 8u;
    case VK_FORMAT_R8G8B8A8_SINT: return 9u;
    case VK_FORMAT_R8G8B8A8_SRGB: return 10u;
    case VK_FORMAT_B8G8R8A8_UNORM: return 11u;
    case VK_FORMAT_B8G8R8A8_SNORM: return 12u;
    case VK_FORMAT_B8G8R8A8_USCALED: return 13u;
    case VK_FORMAT_B8G8R8A8_SSCALED: return 14u;
    case VK_FORMAT_B8G8R8A8_UINT: return 15u;
    case VK_FORMAT_B8G8R8A8_SINT: return 16u;
    case VK_FORMAT_B8G8R8A8_SRGB: return 17u;
    case VK_FORMAT_A8B8G8R8_UNORM_PACK32: return 18u;
    case VK_FORMAT_A8B8G8R8_SNORM_PACK32: return 19u;
    case VK_FORMAT_A8B8G8R8_USCALED_PACK32: return 20u;
    case VK_FORMAT_A8B8G8R8_SSCALED_PACK32: return 21u;
    case VK_FORMAT_A8B8G8R8_UINT_PACK32: return 22u;
    case VK_FORMAT_A8B8G8R8_SINT_PACK32: return 23u;
    case VK_FORMAT_A8B8G8R8_SRGB_PACK32: return 24u;
    case VK_FORMAT_A2R10G10B10_UNORM_PACK32: return 25u;
    case VK_FORMAT_A2R10G10B10_UINT_PACK32: return 26u;
    case VK_FORMAT_A2B10G10R10_UNORM_PACK32: return 27u;
    case VK_FORMAT_A2B10G10R10_SNORM_PACK32: return 28u;
    case VK_FORMAT_A2B10G10R10_UINT_PACK32: return 29u;
    case VK_FORMAT_A2B10G10R10_SINT_PACK32: return 30u;
    case VK_FORMAT_B10G11R11_UFLOAT_PACK32: return 31u;
    case VK_FORMAT_E5B9G9R9_UFLOAT_PACK32: return 32u;
    case VK_FORMAT_R16G16_UNORM: return 33u;
    case VK_FORMAT_R16G16_SNORM: return 34u;
    case VK_FORMAT_R16G16_UINT: return 35u;
    case VK_FORMAT_R16G16_SINT: return 36u;
    case VK_FORMAT_R16G16_SFLOAT: return 37u;
    default: return 0u;
    }
}

const CachedTexture* ParallelRecorder::GetVolSwizzledView(VolSlot& v, SurfaceViewVariant variant,
                                                          uint32_t sub_mip, bool mip_hi,
                                                          uint32_t swizzle_bits, uint32_t tic_fmt,
                                                          bool allow_create, VkFormat alias_fmt,
                                                          uint32_t tic_base_mip, uint32_t tic_mip_count,
                                                          bool for_storage) {
    if (v.image == VK_NULL_HANDLE) return nullptr;
    const bool is_3d = (v.tex_type == 2u);
    const bool is_cube = (v.tex_type == 3u);
    const bool is_cube_arr = (v.tex_type == 8u);
    const bool is_2d_arr = (v.tex_type == 5u);
    const VkImageViewType def_type = is_3d ? VK_IMAGE_VIEW_TYPE_3D
                                           : ((is_2d_arr || is_cube || is_cube_arr) ? VK_IMAGE_VIEW_TYPE_2D_ARRAY
                                                                                    : VK_IMAGE_VIEW_TYPE_2D);
    const CachedTexture* base_tex = &v.tex;
    VkImageViewType view_type = def_type;
    VkImageSubresourceRange sub_range{VK_IMAGE_ASPECT_COLOR_BIT, 0u, v.mip_levels, 0u, v.array_layers};
    SurfaceViewVariant eff_var = SurfaceViewVariant::Default;
    uint32_t eff_mip = 0u;
    bool eff_hi = false;
    if (mip_hi && sub_mip < 8u && v.mip_views_hi[sub_mip] != VK_NULL_HANDLE) {
        base_tex = &v.mip_tex_hi[sub_mip];
        view_type = is_cube ? VK_IMAGE_VIEW_TYPE_CUBE : def_type;
        sub_range = {VK_IMAGE_ASPECT_COLOR_BIT, sub_mip, 1u, is_cube ? 0u : 6u, 6u};
        eff_var = SurfaceViewVariant::VolMip;
        eff_mip = sub_mip;
        eff_hi = true;
    } else if (variant == SurfaceViewVariant::CubeArray && v.cube_array_view != VK_NULL_HANDLE) {
        base_tex = &v.cube_array_tex;
        view_type = VK_IMAGE_VIEW_TYPE_CUBE_ARRAY;
        eff_var = SurfaceViewVariant::CubeArray;
    } else if (variant == SurfaceViewVariant::Cube && v.cube_view != VK_NULL_HANDLE) {
        base_tex = &v.cube_tex;
        view_type = VK_IMAGE_VIEW_TYPE_CUBE;
        sub_range.layerCount = 6u;
        eff_var = SurfaceViewVariant::Cube;
    } else if (variant == SurfaceViewVariant::VolMip && sub_mip < 8u && v.mip_views[sub_mip] != VK_NULL_HANDLE) {
        base_tex = &v.mip_tex[sub_mip];
        const uint32_t base_cnt = (is_cube_arr && v.array_layers == 12u) ? 6u : v.array_layers;
        sub_range = {VK_IMAGE_ASPECT_COLOR_BIT, sub_mip, 1u, 0u, base_cnt};
        eff_var = SurfaceViewVariant::VolMip;
        eff_mip = sub_mip;
    }
    // Honor Tegra TIC [res_min_mip_level .. res_max_mip_level] on multi-mip VolSlot views so
    // explicit-LOD sampling (e.g. Lod 8.0 on a 5-mip cubemap backed by an 8-mip allocation)
    // clamps strictly to the guest TIC's populated mip range instead of reading unwritten mips.
    bool use_mip_subrange = false;
    if (eff_var != SurfaceViewVariant::VolMip && tic_mip_count > 0u && v.mip_levels > 1u) {
        const uint32_t cb = (tic_base_mip < v.mip_levels) ? tic_base_mip : 0u;
        const uint32_t cc = std::min(tic_mip_count, v.mip_levels - cb);
        if (cb != 0u || cc != v.mip_levels) {
            sub_range.baseMipLevel = cb;
            sub_range.levelCount = cc;
            use_mip_subrange = true;
        }
    }
    const bool use_alias = v.is_4bpp_mutable &&
                           alias_fmt != VK_FORMAT_UNDEFINED &&
                           alias_fmt != v.format &&
                           Is32BitMutableColorFormat(v.format) &&
                           Is32BitMutableColorFormat(alias_fmt);
    const VkFormat view_fmt = use_alias ? alias_fmt : v.format;
    const uint32_t norm = for_storage ? ((2u << 0) | (3u << 3) | (4u << 6) | (5u << 9))
                                      : tegra::NormalizeTicSwizzleForFormat(swizzle_bits, view_fmt, false, tic_fmt);
    if (!for_storage && !use_alias && !use_mip_subrange && tegra::IsDefaultTicSwizzle(norm, view_fmt, false)) return base_tex;
    const uint32_t fmt_tag = use_alias ? VolAliasFormatTag(view_fmt) : 0u;
    if (use_alias && fmt_tag == 0u) return base_tex;
    const uint64_t key = static_cast<uint64_t>(norm) |
                         (static_cast<uint64_t>(eff_var) << 12) |
                         ((static_cast<uint64_t>(eff_mip) & 0xFull) << 15) |
                         (eff_hi ? (1ull << 19) : 0ull) |
                         ((static_cast<uint64_t>(fmt_tag) & 0x3Full) << 20) |
                         ((static_cast<uint64_t>(sub_range.baseMipLevel) & 0xFull) << 26) |
                         ((static_cast<uint64_t>(sub_range.levelCount) & 0x1Full) << 30) |
                         (for_storage ? (1ull << 35) : 0ull);
    SwizzledViewTable* tbl = __atomic_load_n(&v.swiz_table, __ATOMIC_ACQUIRE);
    if (tbl != nullptr) {
        const uint32_t cnt = __atomic_load_n(&tbl->count, __ATOMIC_ACQUIRE);
        const uint32_t lim = (cnt < kMaxSwizzledViews) ? cnt : kMaxSwizzledViews;
        for (uint32_t i = 0; i < lim; ++i) {
            if (tbl->entries[i].key == key && tbl->entries[i].view != VK_NULL_HANDLE) {
                return &tbl->entries[i].tex;
            }
        }
    }
    if (!allow_create) return nullptr;
    if (!ctx_ || !ctx_->device) return base_tex;
    if (tbl == nullptr) {
        tbl = new SwizzledViewTable{};
        __atomic_store_n(&v.swiz_table, tbl, __ATOMIC_RELEASE);
    }
    const uint32_t cnt = tbl->count;
    if (cnt >= kMaxSwizzledViews) return base_tex;
    VkImageViewUsageCreateInfo usage_ci{};
    usage_ci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO;
    usage_ci.usage = for_storage ? VK_IMAGE_USAGE_STORAGE_BIT : VK_IMAGE_USAGE_SAMPLED_BIT;
    VkImageViewCreateInfo ivci{};
    ivci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    ivci.pNext = &usage_ci;
    ivci.image = v.image;
    ivci.viewType = view_type;
    ivci.format = view_fmt;
    ivci.components = for_storage
                          ? VkComponentMapping{VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY,
                                               VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY}
                          : tegra::MapTicSwizzle(norm);
    ivci.subresourceRange = sub_range;
    VkImageView view = VK_NULL_HANDLE;
    if (ctx_->CreateImageView(ctx_->device, &ivci, nullptr, &view) != VK_SUCCESS || view == VK_NULL_HANDLE) {
        return base_tex;
    }
    auto& e = tbl->entries[cnt];
    e.key = key;
    e.view = view;
    e.tex = *base_tex;
    e.tex.view = view;
    __atomic_store_n(&tbl->count, cnt + 1u, __ATOMIC_RELEASE);
    return &e.tex;
}

#ifdef MARIACHII_HOST_BUILD
bool ParallelRecorder::TestVolCubeMipSubrangeView(uint64_t gpu_va, uint32_t alloc_mips,
                                                  uint32_t tic_base_mip, uint32_t tic_mip_count,
                                                  VkImageView* out_full_view, VkImageView* out_sub_view) {
    if (out_full_view) *out_full_view = VK_NULL_HANDLE;
    if (out_sub_view) *out_sub_view = VK_NULL_HANDLE;
    if (!ctx_ || !ctx_->device || alloc_mips < 2u || alloc_mips > 8u) return false;
    const uint32_t dim = 1u << (alloc_mips - 1u);
    const int slot = FindOrAllocVolSlot(gpu_va, dim, dim, 6u, 3u, VK_FORMAT_B10G11R11_UFLOAT_PACK32,
                                        0ull, alloc_mips);
    if (slot < 0 || static_cast<uint32_t>(slot) >= kMaxVolSlots) return false;
    auto& v = vol_pool_[slot];
    const uint32_t default_swiz = (2u << 0) | (3u << 3) | (4u << 6) | (5u << 9); // R,G,B,A
    const CachedTexture* full_t = GetVolSwizzledView(
        v, SurfaceViewVariant::Cube, 0u, false, default_swiz, 0x24u, true,
        VK_FORMAT_UNDEFINED, 0u, alloc_mips);
    const CachedTexture* sub_t1 = GetVolSwizzledView(
        v, SurfaceViewVariant::Cube, 0u, false, default_swiz, 0x24u, true,
        VK_FORMAT_UNDEFINED, tic_base_mip, tic_mip_count);
    const CachedTexture* sub_t2 = GetVolSwizzledView(
        v, SurfaceViewVariant::Cube, 0u, false, default_swiz, 0x24u, false,
        VK_FORMAT_UNDEFINED, tic_base_mip, tic_mip_count);
    const bool ok = (full_t != nullptr && full_t->view == v.cube_view &&
                     sub_t1 != nullptr && sub_t1->view != VK_NULL_HANDLE &&
                     sub_t1->view != v.cube_view && sub_t2 == sub_t1);
    if (out_full_view && full_t) *out_full_view = full_t->view;
    if (out_sub_view && sub_t1) *out_sub_view = sub_t1->view;
    return ok;
}
#endif

const CachedTexture* ParallelRecorder::ResolveRegistryMatchSwizzled(const SurfaceMatch& m, uint32_t swizzle_bits,
                                                                    uint32_t tic_fmt, uint32_t comp_type,
                                                                    uint64_t cur_frame, bool allow_create,
                                                                    bool want_2d_array, uint32_t draw_pass,
                                                                    VkFormat want_vk_fmt,
                                                                    uint32_t tic_base_mip, uint32_t tic_mip_count) {
    if (!m.matched) return nullptr;
    if (m.kind == SurfaceKind::Vol && m.slot < vol_pool_active_) {
        auto& v = vol_pool_[m.slot];
        if (v.image == VK_NULL_HANDLE) return nullptr;
        if (__atomic_load_n(&v.last_used_frame, __ATOMIC_RELAXED) != cur_frame) {
            __atomic_store_n(&v.last_used_frame, cur_frame, __ATOMIC_RELAXED);
        }
        return GetVolSwizzledView(v, m.view, m.sub_mip, false, swizzle_bits, tic_fmt, allow_create,
                                  want_vk_fmt, tic_base_mip, tic_mip_count);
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
        const auto* view = GetRtSwizzledView(r, m.view, swizzle_bits, tic_fmt, allow_create, 0ull, want_2d_array);
        if (view) r.first_use.Sample(draw_pass, r.layout);
        return view;
    }
    if (m.kind == SurfaceKind::Depth && m.slot < depth_pool_active_) {
        auto& d = depth_pool_[m.slot];
        if (d.image == VK_NULL_HANDLE) return nullptr;
        if (__atomic_load_n(&d.last_used_frame, __ATOMIC_RELAXED) != cur_frame) {
            __atomic_store_n(&d.last_used_frame, cur_frame, __ATOMIC_RELAXED);
        }
        return GetDepthSwizzledView(d, m.view == SurfaceViewVariant::DepthArray,
                                    swizzle_bits, tic_fmt, comp_type, allow_create);
    }
    return nullptr;
}

// A single-mip cube TIC still names the original image. Graphics may have
// rendered the whole parent or just six faces beginning at the mip offset.
const CachedTexture* ParallelRecorder::ResolveSingleCubeMip(const uint32_t* tic, uint64_t frame, int16_t* out_slot,
                                                            bool allow_create, bool* out_need_serial,
                                                            uint64_t cpu_va_hint) {
    const uint32_t mip = tic[7] & 15u;
    const uint32_t levels = (tic[3] >> 28) + 1u;
    if (mip >= levels || mip != ((tic[7] >> 4) & 15u)) return nullptr;
    const uint32_t swizzle_bits = (tic[0] >> 19) & 0xFFFu;
    SurfaceQuery q{};
    q.gpu_va = (static_cast<uint64_t>(tic[2] & 0xffffu) << 32) | tic[1];
    q.width = (tic[4] & 0xffffu) + 1u;
    q.height = (tic[5] & 0xffffu) + 1u;
    q.tex_type = 3u;
    q.depth = 1u;
    q.tic_fmt = tic[0] & 0x7fu;
    q.srgb = ((tic[4] >> 22) & 1u) != 0;
    q.want_vk_fmt = TicFormatToRtVk(q.tic_fmt, (tic[0] >> 7) & 7u, q.srgb);
    if (q.width != q.height || q.want_vk_fmt == VK_FORMAT_UNDEFINED) return nullptr;
    TegraMipLevelInfo layout[16]{};
    size_t tic_stride = 0;
    ComputeTegraMipLayout(q.width, q.height, 1u, 1u, 1u, SurfaceFormatBpp(q.want_vk_fmt),
                          1u << ((tic[3] >> 3) & 7u), 1u, (tic[3] >> 10) & 7u,
                          levels, false, layout, &tic_stride);
    q.layer_stride = static_cast<uint64_t>(tic_stride);
    q.min_mips = levels;

    auto find = [&](uint32_t level, size_t stride, uint64_t cva_off) -> const CachedTexture* {
        SurfaceMatch sm = image_registry_.Find(q);
        if (!sm.matched && cpu_va_hint >= 0x100000ull && image_registry_.HasAnyCpuVa()) {
            sm = image_registry_.FindByCpuVa(cpu_va_hint + cva_off, q);
        }
        if (!sm.matched || sm.kind != SurfaceKind::Vol || sm.slot >= vol_pool_active_) return nullptr;
        auto& v = vol_pool_[sm.slot];
        if (v.tex_type != 3u || v.format != q.want_vk_fmt || v.width != q.width || v.height != q.height ||
            (stride && v.layer_stride != stride) || level >= 8u || !v.mip_views_hi[level]) return nullptr;
        __atomic_store_n(&v.last_used_frame, frame, __ATOMIC_RELAXED);
        if (out_slot) *out_slot = static_cast<int16_t>(sm.slot);
        const CachedTexture* res = GetVolSwizzledView(v, SurfaceViewVariant::VolMip, level, true,
                                                      swizzle_bits, q.tic_fmt, allow_create);
        if (res == nullptr && out_need_serial != nullptr) *out_need_serial = true;
        return res;
    };
    if (const auto* view = find(mip, 0, 0ull)) return view;
    if (out_need_serial != nullptr && *out_need_serial) return nullptr;
    if (!mip) return nullptr;
    q.gpu_va += layout[mip].src_offset;
    q.width = layout[mip].width;
    q.height = layout[mip].height;
    q.layer_stride = static_cast<uint64_t>(tic_stride);
    q.min_mips = 1u;
    return find(0, tic_stride, layout[mip].src_offset);
}

bool ParallelRecorder::CreateDepthTarget() {
    for (uint32_t s = 0; s < kMaxDepthSlots; ++s) {
        depth_pool_[s] = {};
    }
    return EnsureDefaultDepthSize(kDefaultRtDimW, kDefaultRtDimH);
}

bool ParallelRecorder::EnsureDefaultDepthSize(uint32_t w, uint32_t h) {
    if (w < kDefaultRtDimW) w = kDefaultRtDimW;
    if (h < kDefaultRtDimH) h = kDefaultRtDimH;
    const uint32_t hw_max_dim = (ctx_ && ctx_->max_image_dim_2d >= 4096u) ? ctx_->max_image_dim_2d : 4096u;
    const uint32_t max_w = (kMaxRtDimW < hw_max_dim) ? kMaxRtDimW : hw_max_dim;
    const uint32_t max_h = (kMaxRtDimH < hw_max_dim) ? kMaxRtDimH : hw_max_dim;
    if (w > max_w) w = max_w;
    if (h > max_h) h = max_h;
    if (depth_image_ != VK_NULL_HANDLE && depth_width_ >= w && depth_height_ >= h) {
        return true;
    }
    if (w < depth_width_) w = depth_width_;
    if (h < depth_height_) h = depth_height_;
    if (depth_image_ != VK_NULL_HANDLE) {
        ctx_->LockQueue();
        ctx_->WaitDevice();
        ctx_->UnlockQueue();
        if (depth_view_) ctx_->DestroyImageView(ctx_->device, depth_view_, nullptr);
        if (depth_image_) ctx_->DestroyImage(ctx_->device, depth_image_, nullptr);
        if (depth_mem_) ctx_->FreeMemory(ctx_->device, depth_mem_, nullptr);
        depth_view_ = VK_NULL_HANDLE;
        depth_image_ = VK_NULL_HANDLE;
        depth_mem_ = VK_NULL_HANDLE;
        depth_width_ = 0;
        depth_height_ = 0;
        depth_initialized_layout_ = false;
    }
    VkImageCreateInfo ici{};
    ici.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ici.imageType = VK_IMAGE_TYPE_2D;
    ici.format = VK_FORMAT_D32_SFLOAT_S8_UINT;
    ici.extent = {w, h, 1};
    ici.mipLevels = 1;
    ici.arrayLayers = 1;
    ici.samples = VK_SAMPLE_COUNT_1_BIT;
    ici.tiling = VK_IMAGE_TILING_OPTIMAL;
    ici.usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    if (ctx_->CreateImage(ctx_->device, &ici, nullptr, &depth_image_) != VK_SUCCESS) {
        return false;
    }
    VkMemoryRequirements req{};
    ctx_->GetImageMemoryRequirements(ctx_->device, depth_image_, &req);
    const uint32_t mem_type = ctx_->FindMemoryType(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (mem_type == UINT32_MAX) return false;
    VkMemoryAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = mem_type;
    if (ctx_->AllocateMemory(ctx_->device, &ai, nullptr, &depth_mem_) != VK_SUCCESS) return false;
    if (ctx_->BindImageMemory(ctx_->device, depth_image_, depth_mem_, 0) != VK_SUCCESS) return false;

    VkImageViewCreateInfo ivci{};
    ivci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    ivci.image = depth_image_;
    ivci.viewType = VK_IMAGE_VIEW_TYPE_2D;
    ivci.format = VK_FORMAT_D32_SFLOAT_S8_UINT;
    ivci.subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT, 0, 1, 0, 1};
    depth_initialized_layout_ = false;
    if (ctx_->CreateImageView(ctx_->device, &ivci, nullptr, &depth_view_) != VK_SUCCESS) {
        return false;
    }
    depth_width_ = w;
    depth_height_ = h;
    return true;
}

} // namespace mariachii::gpu
