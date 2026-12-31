// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "gpu/parallel_recorder_internal.h"
#include "gpu/recorder_surfaces_inl.h"
#include "gpu/attachment.hpp"
#include "gpu/attachment_plan.h"
#include "gpu/tegra_swizzle.h"
#include "platform/memory_account.h"
#include "platform/ps5/log.h"

#include <algorithm>
#include <cstring>
#ifndef MARIACHII_HOST_BUILD
#include <immintrin.h>
#endif

namespace mariachii::gpu {

namespace {

inline bool BcTicFormatInfo(uint32_t tic_fmt, uint32_t comp_type, bool srgb,
                            VkFormat* out_vk_fmt, uint32_t* out_bpb) {
    const bool is_snorm = (comp_type == 1u);
    VkFormat fmt = VK_FORMAT_UNDEFINED;
    uint32_t bpb = 0u;
    switch (tic_fmt) {
    case 0x10u: fmt = VK_FORMAT_BC6H_SFLOAT_BLOCK; bpb = 16u; break;
    case 0x11u: fmt = VK_FORMAT_BC6H_UFLOAT_BLOCK; bpb = 16u; break;
    case 0x17u: fmt = srgb ? VK_FORMAT_BC7_SRGB_BLOCK : VK_FORMAT_BC7_UNORM_BLOCK; bpb = 16u; break;
    case 0x24u: fmt = srgb ? VK_FORMAT_BC1_RGBA_SRGB_BLOCK : VK_FORMAT_BC1_RGBA_UNORM_BLOCK; bpb = 8u; break;
    case 0x25u: fmt = srgb ? VK_FORMAT_BC2_SRGB_BLOCK : VK_FORMAT_BC2_UNORM_BLOCK; bpb = 16u; break;
    case 0x26u: fmt = srgb ? VK_FORMAT_BC3_SRGB_BLOCK : VK_FORMAT_BC3_UNORM_BLOCK; bpb = 16u; break;
    case 0x27u: fmt = is_snorm ? VK_FORMAT_BC4_SNORM_BLOCK : VK_FORMAT_BC4_UNORM_BLOCK; bpb = 8u; break;
    case 0x28u: fmt = is_snorm ? VK_FORMAT_BC5_SNORM_BLOCK : VK_FORMAT_BC5_UNORM_BLOCK; bpb = 16u; break;
    default: return false;
    }
    if (out_vk_fmt) *out_vk_fmt = fmt;
    if (out_bpb) *out_bpb = bpb;
    return true;
}

} // namespace

void ParallelRecorder::DestroyBcReinterpSlot(uint32_t s) {
    if (!ctx_ || !ctx_->device || s >= kMaxBcReinterpSlots) return;
    auto& bc = bc_reinterp_pool_[s];
    if (bc.view) ctx_->DestroyImageView(ctx_->device, bc.view, nullptr);
    if (bc.image) ctx_->DestroyImage(ctx_->device, bc.image, nullptr);
    FreeRtMemory(bc.mem, bc.arena_id, bc.arena_off, bc.arena_sz);
    bc = {};
}

bool ParallelRecorder::HasGpuBakedBcCandidate(uint64_t tex_gva, uint32_t width, uint32_t height,
                                              uint32_t tic_fmt, uint32_t tex_type) const {
    if ((tex_type != 1u && tex_type != 7u) || width < 4u || height < 4u || width > 4096u || height > 4096u) {
        return false;
    }
    uint32_t bpb = 0u;
    if (!BcTicFormatInfo(tic_fmt, 2u, false, nullptr, &bpb)) return false;
    if (!BloomMayContain(rt_va_bloom_, tex_gva)) return false;
    const uint32_t bw0 = (width + 3u) >> 2;
    const uint32_t bh0 = (height + 3u) >> 2;
    for (uint32_t li = 0u; li < rt_live_count_; ++li) {
        const uint32_t rs = rt_live_slots_[li];
        const auto& sl = rt_pool_[rs];
        if (sl.image != VK_NULL_HANDLE && sl.ever_rendered && sl.rt_va == tex_gva &&
            sl.width == bw0 && sl.height == bh0 && SurfaceFormatBpp(sl.vk_fmt) == bpb) {
            return true;
        }
    }
    return false;
}

const CachedTexture* ParallelRecorder::TryResolveGpuBakedBcTexture(
    uint64_t tex_gva, uint32_t width, uint32_t height,
    uint32_t tic_fmt, uint32_t comp_type, bool srgb,
    uint32_t swizzle_bits, uint32_t tex_type,
    uint32_t bh_gobs, uint32_t tws, uint32_t max_mip,
    uint64_t cur_frame, uint32_t cur_pass_idx) {
    if (!ctx_ || !ctx_->device || (tex_type != 1u && tex_type != 7u) ||
        width < 4u || height < 4u || width > 4096u || height > 4096u) {
        return nullptr;
    }
    VkFormat bc_fmt = VK_FORMAT_UNDEFINED;
    uint32_t bpb = 0u;
    if (!BcTicFormatInfo(tic_fmt, comp_type, srgb, &bc_fmt, &bpb)) return nullptr;
    if (!BloomMayContain(rt_va_bloom_, tex_gva)) return nullptr;

    auto find_mip_rt = [&](uint64_t va, uint32_t bw, uint32_t bh) -> int {
        int best = -1;
        uint64_t best_rf = 0ull;
        for (uint32_t li = 0u; li < rt_live_count_; ++li) {
            const uint32_t rs = rt_live_slots_[li];
            const auto& sl = rt_pool_[rs];
            if (sl.image != VK_NULL_HANDLE && sl.ever_rendered && sl.rt_va == va &&
                sl.width == bw && sl.height == bh && SurfaceFormatBpp(sl.vk_fmt) == bpb) {
                if (best < 0 || sl.last_render_frame >= best_rf) {
                    best = static_cast<int>(rs);
                    best_rf = sl.last_render_frame;
                }
            }
        }
        return best;
    };

    const uint32_t bw0 = (width + 3u) >> 2;
    const uint32_t bh0 = (height + 3u) >> 2;
    const int mip0_rt = find_mip_rt(tex_gva, bw0, bh0);
    if (mip0_rt < 0) return nullptr;

    uint32_t max_possible = 1u;
    for (uint32_t dim = (width > height ? width : height); dim > 1u; dim >>= 1) ++max_possible;
    uint32_t num_mips = max_mip + 1u;
    if (num_mips > max_possible) num_mips = max_possible;
    if (num_mips > 12u) num_mips = 12u;

    TegraMipLevelInfo tmi[16]{};
    ComputeTegraMipLayout(width, height, 1u, 4u, 4u, bpb, bh_gobs, 1u, tws, num_mips, false, tmi, nullptr);

    const uint32_t norm_swiz = tegra::NormalizeTicSwizzleForFormat(swizzle_bits, bc_fmt, false, tic_fmt);

    int bc_idx = -1;
    int empty_idx = -1;
    int lru_idx = -1;
    uint64_t lru_frame = UINT64_MAX;
    for (uint32_t i = 0u; i < kMaxBcReinterpSlots; ++i) {
        const auto& bc = bc_reinterp_pool_[i];
        if (bc.image != VK_NULL_HANDLE && bc.gpu_va == tex_gva && bc.width == width &&
            bc.height == height && bc.mip_levels == num_mips && bc.vk_fmt == bc_fmt &&
            bc.swizzle_norm == norm_swiz) {
            bc_idx = static_cast<int>(i);
            break;
        }
        if (bc.image == VK_NULL_HANDLE && empty_idx < 0) {
            empty_idx = static_cast<int>(i);
        } else if (bc.image != VK_NULL_HANDLE && bc.last_used_frame + 3ull < cur_frame &&
                   bc.last_used_frame < lru_frame) {
            lru_frame = bc.last_used_frame;
            lru_idx = static_cast<int>(i);
        }
    }

    if (bc_idx < 0) {
        bc_idx = (empty_idx >= 0) ? empty_idx : lru_idx;
        if (bc_idx < 0) return nullptr;
        auto& bc = bc_reinterp_pool_[bc_idx];
        if (bc.image != VK_NULL_HANDLE) {
            RetiredRtImg rr{};
            rr.view = bc.view;
            rr.image = bc.image;
            rr.mem = bc.mem;
            rr.retire_frame = cur_frame;
            rr.width = 0u;
            rr.height = 0u;
            rr.vk_fmt = bc.vk_fmt;
            rr.arena_id = bc.arena_id;
            rr.arena_off = bc.arena_off;
            rr.arena_sz = bc.arena_sz;
            retired_rts_.push_back(rr);
            bc = {};
        }

        VkImageCreateInfo ici{};
        ici.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ici.imageType = VK_IMAGE_TYPE_2D;
        ici.format = bc_fmt;
        ici.extent = {width, height, 1u};
        ici.mipLevels = num_mips;
        ici.arrayLayers = 1u;
        ici.samples = VK_SAMPLE_COUNT_1_BIT;
        ici.tiling = VK_IMAGE_TILING_OPTIMAL;
        ici.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
        ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        if (ctx_->CreateImage(ctx_->device, &ici, nullptr, &bc.image) != VK_SUCCESS ||
            bc.image == VK_NULL_HANDLE) {
            bc = {};
            return nullptr;
        }
        VkMemoryRequirements req{};
        ctx_->GetImageMemoryRequirements(ctx_->device, bc.image, &req);
        const uint32_t mt = ctx_->FindMemoryType(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        if (mt == UINT32_MAX || !AllocRtMemory(req.size, req.alignment, mt, &bc.mem, &bc.arena_id,
                                               &bc.arena_off, &bc.arena_sz) ||
            ctx_->BindImageMemory(ctx_->device, bc.image, bc.mem, bc.arena_off) != VK_SUCCESS) {
            DestroyBcReinterpSlot(static_cast<uint32_t>(bc_idx));
            return nullptr;
        }
        VkImageViewCreateInfo ivci{};
        ivci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        ivci.image = bc.image;
        ivci.viewType = VK_IMAGE_VIEW_TYPE_2D;
        ivci.format = bc_fmt;
        ivci.components = tegra::MapTicSwizzle(norm_swiz);
        ivci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, num_mips, 0u, 1u};
        if (ctx_->CreateImageView(ctx_->device, &ivci, nullptr, &bc.view) != VK_SUCCESS ||
            bc.view == VK_NULL_HANDLE) {
            DestroyBcReinterpSlot(static_cast<uint32_t>(bc_idx));
            return nullptr;
        }
        bc.gpu_va = tex_gva;
        bc.width = width;
        bc.height = height;
        bc.mip_levels = num_mips;
        bc.swizzle_norm = norm_swiz;
        bc.vk_fmt = bc_fmt;
        bc.layout = VK_IMAGE_LAYOUT_UNDEFINED;
        bc.tex = {};
        bc.tex.gpu_va = tex_gva;
        bc.tex.width = width;
        bc.tex.height = height;
        bc.tex.image = bc.image;
        bc.tex.memory = bc.mem;
        bc.tex.view = bc.view;
        bc.tex.view_is_2d = true;
    }

    auto& bc = bc_reinterp_pool_[bc_idx];
    bc.last_used_frame = cur_frame;
    for (uint32_t m = 0u; m < num_mips; ++m) {
        const int rs = (m == 0u) ? mip0_rt : find_mip_rt(tex_gva + tmi[m].src_offset, tmi[m].blocks_w, tmi[m].blocks_h);
        if (rs < 0) continue;
        auto& sl = rt_pool_[rs];
        sl.last_used_frame = cur_frame;
        if (bc.layout == VK_IMAGE_LAYOUT_UNDEFINED || bc.mip_src_render_frame[m] != sl.last_render_frame) {
            const uint32_t bp = (sl.last_render_frame < cur_frame) ? 0u : cur_pass_idx;
            bool dup = false;
            for (auto& pc : pending_bc_copies_) {
                if (pc.bc_slot == static_cast<uint16_t>(bc_idx) && pc.mip == static_cast<uint8_t>(m)) {
                    pc.rt_slot = static_cast<uint16_t>(rs);
                    if (bp < pc.before_pass_index) pc.before_pass_index = bp;
                    dup = true;
                    break;
                }
            }
            if (!dup) {
                pending_bc_copies_.push_back({static_cast<uint16_t>(bc_idx), static_cast<uint16_t>(rs),
                                              static_cast<uint8_t>(m), tmi[m].blocks_w, tmi[m].blocks_h,
                                              bp, false});
            }
            bc.mip_src_render_frame[m] = sl.last_render_frame;
        }
    }
    return &bc.tex;
}

void ParallelRecorder::FlushPendingBcCopies(VkCommandBuffer cb, uint32_t pass_limit) {
    if (pending_bc_copies_.empty() || !ctx_ || !ctx_->CmdCopyImage || !ctx_->CmdPipelineBarrier) return;
    bool any_ready = false;
    for (const auto& pc : pending_bc_copies_) {
        if (!pc.flushed && pc.before_pass_index <= pass_limit) {
            any_ready = true;
            break;
        }
    }
    if (!any_ready) return;

    bool bc_in_dst[kMaxBcReinterpSlots]{};
    bool bc_touched[kMaxBcReinterpSlots]{};
    for (auto& pc : pending_bc_copies_) {
        if (pc.flushed || pc.before_pass_index > pass_limit) continue;
        pc.flushed = true;
        if (pc.bc_slot >= kMaxBcReinterpSlots || pc.rt_slot >= kMaxRtSlots) continue;
        auto& bc = bc_reinterp_pool_[pc.bc_slot];
        auto& sl = rt_pool_[pc.rt_slot];
        if (bc.image == VK_NULL_HANDLE || sl.image == VK_NULL_HANDLE ||
            sl.layout == VK_IMAGE_LAYOUT_UNDEFINED || pc.mip >= bc.mip_levels) {
            continue;
        }
        VkImageMemoryBarrier pre[2]{};
        uint32_t pre_cnt = 0u;
        pre[pre_cnt].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        pre[pre_cnt].srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                                     VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT;
        pre[pre_cnt].dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        pre[pre_cnt].oldLayout = sl.layout;
        pre[pre_cnt].newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        pre[pre_cnt].image = sl.image;
        pre[pre_cnt].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u};
        ++pre_cnt;

        if (!bc_in_dst[pc.bc_slot]) {
            pre[pre_cnt].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
            pre[pre_cnt].srcAccessMask = (bc.layout == VK_IMAGE_LAYOUT_UNDEFINED)
                                             ? static_cast<VkAccessFlags>(0u)
                                             : static_cast<VkAccessFlags>(VK_ACCESS_SHADER_READ_BIT);
            pre[pre_cnt].dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            pre[pre_cnt].oldLayout = bc.layout;
            pre[pre_cnt].newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            pre[pre_cnt].image = bc.image;
            pre[pre_cnt].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, bc.mip_levels, 0u, 1u};
            ++pre_cnt;
            bc_in_dst[pc.bc_slot] = true;
            bc_touched[pc.bc_slot] = true;
        }
        ctx_->CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 0, 0, nullptr, 0, nullptr, pre_cnt, pre);

        VkImageCopy ic{};
        ic.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u};
        ic.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, pc.mip, 0u, 1u};
        ic.extent = {pc.copy_w, pc.copy_h, 1u};
        ctx_->CmdCopyImage(cb, sl.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                           bc.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1u, &ic);

        VkImageMemoryBarrier post_src{};
        post_src.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        post_src.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        post_src.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
        post_src.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        post_src.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        post_src.image = sl.image;
        post_src.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u};
        ctx_->CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_VERTEX_SHADER_BIT |
                                     VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                                 0, 0, nullptr, 0, nullptr, 1u, &post_src);
        sl.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    }

    VkImageMemoryBarrier post_bc[kMaxBcReinterpSlots]{};
    uint32_t post_cnt = 0u;
    for (uint32_t s = 0u; s < kMaxBcReinterpSlots; ++s) {
        if (!bc_touched[s]) continue;
        auto& bc = bc_reinterp_pool_[s];
        post_bc[post_cnt].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        post_bc[post_cnt].srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        post_bc[post_cnt].dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        post_bc[post_cnt].oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        post_bc[post_cnt].newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        post_bc[post_cnt].image = bc.image;
        post_bc[post_cnt].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, bc.mip_levels, 0u, 1u};
        bc.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        ++post_cnt;
    }
    if (post_cnt > 0u) {
        ctx_->CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_VERTEX_SHADER_BIT |
                                     VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 0, 0, nullptr, 0, nullptr, post_cnt, post_bc);
    }
}

void ParallelRecorder::DestroyRtCropSlot(uint32_t s) {
    if (!ctx_ || !ctx_->device || s >= kMaxRtCropSlots) return;
    auto& cr = rt_crop_pool_[s];
    if (cr.view) ctx_->DestroyImageView(ctx_->device, cr.view, nullptr);
    if (cr.image) ctx_->DestroyImage(ctx_->device, cr.image, nullptr);
    FreeRtMemory(cr.mem, cr.arena_id, cr.arena_off, cr.arena_sz);
    cr = {};
}

const CachedTexture* ParallelRecorder::TryResolveRtSubCropTexture(
    uint32_t rt_slot, uint32_t tic_w, uint32_t tic_h,
    SurfaceViewVariant view_var, uint32_t swizzle_bits,
    uint32_t tic_fmt, bool want_array_view,
    uint64_t cur_frame, uint32_t cur_pass_idx,
    const std::vector<PassBatch>* passes) {
    if (!ctx_ || !ctx_->device || rt_slot >= kMaxRtSlots) return nullptr;
    auto& sl = rt_pool_[rt_slot];
    if (sl.image == VK_NULL_HANDLE || tic_w < 16u || tic_h < 16u ||
        tic_w > sl.width || tic_h > sl.height ||
        (tic_w == sl.width && tic_h == sl.height)) {
        return nullptr;
    }
    const VkFormat src_fmt = sl.vk_fmt;
    VkFormat view_fmt = src_fmt;
    if (view_var == SurfaceViewVariant::Unorm && sl.is_srgb) {
        const VkFormat alias = tegra::SrgbToUnormAlias(src_fmt);
        if (alias != VK_FORMAT_UNDEFINED) view_fmt = alias;
    } else if (view_var == SurfaceViewVariant::R32Uint && SurfaceFormatBpp(src_fmt) == 4u) {
        view_fmt = VK_FORMAT_R32_UINT;
    } else if (view_var == SurfaceViewVariant::E5B9G9R9 && src_fmt == VK_FORMAT_B10G11R11_UFLOAT_PACK32) {
        view_fmt = VK_FORMAT_E5B9G9R9_UFLOAT_PACK32;
    }
    const uint32_t norm_swiz = tegra::NormalizeTicSwizzleForFormat(swizzle_bits, view_fmt, false, tic_fmt);

    int cr_idx = -1;
    int empty_idx = -1;
    int lru_idx = -1;
    uint64_t lru_frame = UINT64_MAX;
    for (uint32_t i = 0u; i < kMaxRtCropSlots; ++i) {
        const auto& cr = rt_crop_pool_[i];
        if (cr.image != VK_NULL_HANDLE && cr.gpu_va == sl.rt_va && cr.width == tic_w &&
            cr.height == tic_h && cr.src_vk_fmt == src_fmt && cr.view_vk_fmt == view_fmt &&
            cr.swizzle_norm == norm_swiz && cr.view_is_array == want_array_view) {
            cr_idx = static_cast<int>(i);
            break;
        }
        if (cr.image == VK_NULL_HANDLE && empty_idx < 0) {
            empty_idx = static_cast<int>(i);
        } else if (cr.image != VK_NULL_HANDLE && cr.last_used_frame + 3ull < cur_frame &&
                   cr.last_used_frame < lru_frame) {
            lru_frame = cr.last_used_frame;
            lru_idx = static_cast<int>(i);
        }
    }
    if (cr_idx < 0) {
        cr_idx = (empty_idx >= 0) ? empty_idx : lru_idx;
        if (cr_idx < 0) return nullptr;
        auto& cr = rt_crop_pool_[cr_idx];
        if (cr.image != VK_NULL_HANDLE) {
            RetiredRtImg rr{};
            rr.view = cr.view;
            rr.image = cr.image;
            rr.mem = cr.mem;
            rr.retire_frame = cur_frame;
            rr.width = 0u;
            rr.height = 0u;
            rr.vk_fmt = cr.src_vk_fmt;
            rr.arena_id = cr.arena_id;
            rr.arena_off = cr.arena_off;
            rr.arena_sz = cr.arena_sz;
            retired_rts_.push_back(rr);
            cr = {};
        }
        VkImageCreateInfo ici{};
        ici.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ici.flags = (view_fmt != src_fmt)
                        ? static_cast<VkImageCreateFlags>(VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT)
                        : static_cast<VkImageCreateFlags>(0u);
        ici.imageType = VK_IMAGE_TYPE_2D;
        ici.format = src_fmt;
        ici.extent = {tic_w, tic_h, 1u};
        ici.mipLevels = 1u;
        ici.arrayLayers = 1u;
        ici.samples = VK_SAMPLE_COUNT_1_BIT;
        ici.tiling = VK_IMAGE_TILING_OPTIMAL;
        ici.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
        ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        if (ctx_->CreateImage(ctx_->device, &ici, nullptr, &cr.image) != VK_SUCCESS ||
            cr.image == VK_NULL_HANDLE) {
            cr = {};
            return nullptr;
        }
        VkMemoryRequirements req{};
        ctx_->GetImageMemoryRequirements(ctx_->device, cr.image, &req);
        const uint32_t mt = ctx_->FindMemoryType(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        if (mt == UINT32_MAX || !AllocRtMemory(req.size, req.alignment, mt, &cr.mem, &cr.arena_id,
                                               &cr.arena_off, &cr.arena_sz) ||
            ctx_->BindImageMemory(ctx_->device, cr.image, cr.mem, cr.arena_off) != VK_SUCCESS) {
            DestroyRtCropSlot(static_cast<uint32_t>(cr_idx));
            return nullptr;
        }
        VkImageViewCreateInfo ivci{};
        ivci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        ivci.image = cr.image;
        ivci.viewType = want_array_view ? VK_IMAGE_VIEW_TYPE_2D_ARRAY : VK_IMAGE_VIEW_TYPE_2D;
        ivci.format = view_fmt;
        ivci.components = tegra::MapTicSwizzle(norm_swiz);
        ivci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u};
        if (ctx_->CreateImageView(ctx_->device, &ivci, nullptr, &cr.view) != VK_SUCCESS ||
            cr.view == VK_NULL_HANDLE) {
            DestroyRtCropSlot(static_cast<uint32_t>(cr_idx));
            return nullptr;
        }
        cr.gpu_va = sl.rt_va;
        cr.width = tic_w;
        cr.height = tic_h;
        cr.swizzle_norm = norm_swiz;
        cr.src_vk_fmt = src_fmt;
        cr.view_vk_fmt = view_fmt;
        cr.view_is_array = want_array_view;
        cr.layout = VK_IMAGE_LAYOUT_UNDEFINED;
        cr.tex = {};
        cr.tex.gpu_va = sl.rt_va;
        cr.tex.width = tic_w;
        cr.tex.height = tic_h;
        cr.tex.image = cr.image;
        cr.tex.memory = cr.mem;
        cr.tex.view = cr.view;
        cr.tex.view_is_2d = !want_array_view;
    }

    auto& cr = rt_crop_pool_[cr_idx];
    sl.last_used_frame = cur_frame;
    sl.last_sampled_frame = cur_frame;
    sl.first_use.Sample(cur_pass_idx, sl.layout);
    cr.last_used_frame = cur_frame;
    uint32_t src_write_pass = UINT32_MAX;
    if (passes != nullptr) {
        const size_t limit = (cur_pass_idx < passes->size()) ? static_cast<size_t>(cur_pass_idx) : passes->size();
        for (size_t pi = limit; pi > 0u; --pi) {
            const auto& pb = (*passes)[pi - 1u];
            const uint32_t rcnt = (pb.rt_count >= 1u && pb.rt_count <= 8u) ? pb.rt_count : 1u;
            bool writes_rt = false;
            for (uint32_t r = 0u; r < rcnt; ++r) {
                const uint64_t rva = (r == 0u && pb.rt_vas[0] == 0ull) ? pb.rt_va : pb.rt_vas[r];
                if (rva == sl.rt_va) { writes_rt = true; break; }
            }
            if (writes_rt) {
                src_write_pass = static_cast<uint32_t>(pi - 1u);
                break;
            }
        }
    }
    const bool need_copy =
        (cr.layout == VK_IMAGE_LAYOUT_UNDEFINED) ||
        (cr.copied_frame != cur_frame) ||
        (cr.copied_write_pass != src_write_pass) ||
        (src_write_pass == UINT32_MAX && cr.copied_rt_render_frame != sl.last_render_frame);
    if (need_copy) {
        const uint32_t bp = cur_pass_idx;
        bool dup = false;
        for (auto& pc : pending_rt_crop_copies_) {
            if (pc.crop_slot == static_cast<uint16_t>(cr_idx) && pc.before_pass_index == bp) {
                pc.rt_slot = static_cast<uint16_t>(rt_slot);
                dup = true;
                break;
            }
        }
        if (!dup) {
            pending_rt_crop_copies_.push_back({static_cast<uint16_t>(cr_idx), static_cast<uint16_t>(rt_slot),
                                               tic_w, tic_h, bp, false});
        }
        cr.copied_frame = cur_frame;
        cr.copied_write_pass = src_write_pass;
        cr.copied_rt_render_frame = sl.last_render_frame;
    }
    return &cr.tex;
}

void ParallelRecorder::FlushPendingRtCropCopies(VkCommandBuffer cb, uint32_t pass_limit) {
    if (pending_rt_crop_copies_.empty() || !ctx_ || !ctx_->CmdCopyImage || !ctx_->CmdPipelineBarrier) return;
    bool any_ready = false;
    for (const auto& pc : pending_rt_crop_copies_) {
        if (!pc.flushed && pc.before_pass_index <= pass_limit) {
            any_ready = true;
            break;
        }
    }
    if (!any_ready) return;

    for (auto& pc : pending_rt_crop_copies_) {
        if (pc.flushed || pc.before_pass_index > pass_limit) continue;
        pc.flushed = true;
        if (pc.crop_slot >= kMaxRtCropSlots || pc.rt_slot >= kMaxRtSlots) continue;
        auto& cr = rt_crop_pool_[pc.crop_slot];
        auto& sl = rt_pool_[pc.rt_slot];
        if (cr.image == VK_NULL_HANDLE || sl.image == VK_NULL_HANDLE ||
            pc.copy_w > sl.width || pc.copy_h > sl.height ||
            pc.copy_w > cr.width || pc.copy_h > cr.height) {
            continue;
        }
        if (sl.layout == VK_IMAGE_LAYOUT_UNDEFINED) {
            if (cr.layout == VK_IMAGE_LAYOUT_UNDEFINED) {
                const VkImageSubresourceRange rng{VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u};
                if (ctx_->CmdClearColorImage != nullptr) {
                    VkImageMemoryBarrier to_clr{};
                    to_clr.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                    to_clr.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                    to_clr.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
                    to_clr.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                    to_clr.image = cr.image;
                    to_clr.subresourceRange = rng;
                    ctx_->CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                                             VK_PIPELINE_STAGE_TRANSFER_BIT, 0,
                                             0, nullptr, 0, nullptr, 1u, &to_clr);
                    VkClearColorValue zc{};
                    ctx_->CmdClearColorImage(cb, cr.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &zc, 1u, &rng);
                    VkImageMemoryBarrier to_ro{};
                    to_ro.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                    to_ro.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                    to_ro.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
                    to_ro.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                    to_ro.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                    to_ro.image = cr.image;
                    to_ro.subresourceRange = rng;
                    ctx_->CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                             VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_VERTEX_SHADER_BIT |
                                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                             0, 0, nullptr, 0, nullptr, 1u, &to_ro);
                } else {
                    VkImageMemoryBarrier to_ro{};
                    to_ro.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                    to_ro.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
                    to_ro.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
                    to_ro.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                    to_ro.image = cr.image;
                    to_ro.subresourceRange = rng;
                    ctx_->CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                                             VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_VERTEX_SHADER_BIT |
                                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                             0, 0, nullptr, 0, nullptr, 1u, &to_ro);
                }
                cr.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            }
            continue;
        }
        VkImageMemoryBarrier pre[2]{};
        pre[0].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        pre[0].srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                               VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT;
        pre[0].dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        pre[0].oldLayout = sl.layout;
        pre[0].newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        pre[0].image = sl.image;
        pre[0].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u};

        pre[1].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        pre[1].srcAccessMask = (cr.layout == VK_IMAGE_LAYOUT_UNDEFINED)
                                   ? static_cast<VkAccessFlags>(0u)
                                   : static_cast<VkAccessFlags>(VK_ACCESS_SHADER_READ_BIT);
        pre[1].dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        pre[1].oldLayout = cr.layout;
        pre[1].newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        pre[1].image = cr.image;
        pre[1].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u};
        ctx_->CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 0, 0, nullptr, 0, nullptr, 2u, pre);

        VkImageCopy ic{};
        ic.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u};
        ic.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u};
        ic.extent = {pc.copy_w, pc.copy_h, 1u};
        ctx_->CmdCopyImage(cb, sl.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                           cr.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1u, &ic);

        VkImageMemoryBarrier post[2]{};
        post[0].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        post[0].srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        post[0].dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
        post[0].oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        post[0].newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        post[0].image = sl.image;
        post[0].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u};

        post[1].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        post[1].srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        post[1].dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        post[1].oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        post[1].newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        post[1].image = cr.image;
        post[1].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u};
        ctx_->CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_VERTEX_SHADER_BIT |
                                     VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                                 0, 0, nullptr, 0, nullptr, 2u, post);
        sl.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        cr.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    }
}

} // namespace mariachii::gpu
