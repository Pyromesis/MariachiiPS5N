// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "gpu/parallel_recorder_resolve_state.h"
#include "gpu/parallel_recorder_resolve_internal.h"
#include "gpu/recorder_surfaces_inl.h"
#include "gpu/attachment_plan.h"
#include "gpu/tegra_swizzle.h"
#include "platform/hot_loader.h"
#include "platform/ps5/log.h"
#include "platform/hot_abi.h"

#include <algorithm>
#include <cstring>

namespace mariachii::gpu {

using namespace resolve_internal;

bool ParallelRecorder::PromoteArrayTexture(const ResolveSurface& surface) {
    const auto& [passes, computes, cur_rt_frame, cb_open, s_tic_cache, s_frame_cache_epoch,
                 tic_pool_key, out_slot, tic_key, tslot, tic, tic_fmt, tex_gva,
                 width, height, depth, tex_type, srgb, swizzle_bits] = surface;
    bool matched_rt = false;
    const uint32_t bh_a = 1u << ((tic[3] >> 3) & 7u);
    const uint32_t tws_a = (tic[3] >> 10) & 7u;
    const uint32_t nmip_a = ((tic[3] >> 28) & 0xFu) + 1u;
    const VkFormat tic_vk_fmt = TicFormatToRtVk(tic_fmt, (tic[0] >> 7) & 7u, srgb);
    const uint32_t bpp_a = (tic_vk_fmt != VK_FORMAT_UNDEFINED) ? SurfaceFormatBpp(tic_vk_fmt) : 0u;
    TegraMipLevelInfo tmi_a[16]{};
    size_t tic_stride_a = 0u;
    if (tic_vk_fmt != VK_FORMAT_UNDEFINED && nmip_a >= 1u && nmip_a <= 8u && bpp_a > 0u) {
        ComputeTegraMipLayout(width, height, 1u, 1u, 1u, bpp_a, bh_a, 1u, tws_a, nmip_a, false, tmi_a, &tic_stride_a);
    }
    uint64_t eff_stride = static_cast<uint64_t>(tic_stride_a);
    VkFormat arr_fmt = tic_vk_fmt;
    bool found_arr = false;
    uint64_t hit_layer_lo = 0ull, hit_layer_hi = 0ull;
    auto mark_hit_layer = [&](uint32_t ml) {
        if (ml < 64u) hit_layer_lo |= (1ull << ml);
        else if (ml < 128u) hit_layer_hi |= (1ull << (ml - 64u));
    };
    auto hit_layer_count = [&]() -> int {
        return __builtin_popcountll(hit_layer_lo) + __builtin_popcountll(hit_layer_hi);
    };
    auto match_slice = [&](uint64_t rva, uint32_t rw, uint32_t rh, uint64_t stride,
                           uint32_t* out_lyr, uint32_t* out_mip) -> bool {
        if (stride == 0ull || rva < tex_gva) return false;
        const uint64_t rel = rva - tex_gva;
        const uint64_t lyr = rel / stride;
        if (lyr >= depth) return false;
        const uint64_t in_layer = rel % stride;
        const uint32_t nm = (nmip_a <= 8u) ? nmip_a : 1u;
        for (uint32_t m = 0u; m < nm; ++m) {
            const uint64_t moff = (m == 0u) ? 0ull : static_cast<uint64_t>(tmi_a[m].src_offset);
            if (in_layer != moff) continue;
            const uint32_t mw = std::max(1u, width >> m);
            const uint32_t mh = std::max(1u, height >> m);
            if (GobPaddedDimScore(rw, rh, mw, mh, bpp_a) < 256u) {
                if (out_lyr) *out_lyr = static_cast<uint32_t>(lyr);
                if (out_mip) *out_mip = m;
                return true;
            }
        }
        return false;
    };
    if (tic_vk_fmt != VK_FORMAT_UNDEFINED && nmip_a <= 8u) {
        for (const auto& pb : passes) {
            const uint32_t rcnt = (pb.rt_count >= 1u && pb.rt_count <= 8u) ? pb.rt_count : 1u;
            for (uint32_t r = 0u; r < rcnt; ++r) {
                const uint64_t rva = (r == 0u && pb.rt_vas[0] == 0) ? pb.rt_va : pb.rt_vas[r];
                if (rva < tex_gva) continue;
                const VkFormat rfmt = ResolvePassRtFormat(pb, r, false);
                if (rfmt == VK_FORMAT_UNDEFINED) continue;
                const bool r_srgb = tegra::IsSrgbRtFormat(pb.rt_fmts[r]);
                if (!SurfaceFmtCompatible(rfmt, r_srgb, tic_vk_fmt, tic_fmt, srgb, false, false)) continue;
                uint64_t cand_stride = eff_stride;
                if (rva == tex_gva && pb.width == width && pb.height == height) {
                    if (r == 0u && rcnt >= 2u && pb.rt_vas[1] > rva &&
                        (pb.rt_vas[1] - rva) <= 32ull * 1024 * 1024 &&
                        ResolvePassRtFormat(pb, 1u, false) == rfmt) {
                        const uint64_t d01 = pb.rt_vas[1] - rva;
                        if (cand_stride == 0ull || d01 == cand_stride) cand_stride = d01;
                    }
                    if (cand_stride == 0ull && r == 0u && pb.rt_layer_stride >= 0x1000u) {
                        cand_stride = pb.rt_layer_stride;
                    }
                    if (cand_stride > 0ull) {
                        eff_stride = cand_stride;
                        arr_fmt = rfmt;
                        found_arr = true;
                        break;
                    }
                } else if (cand_stride > 0ull) {
                    uint32_t ml = 0u, mm = 0u;
                    if (match_slice(rva, pb.width, pb.height, cand_stride, &ml, &mm)) {
                        arr_fmt = rfmt;
                        mark_hit_layer(ml);
                        if (hit_layer_count() >= 2) {
                            found_arr = true;
                            break;
                        }
                    }
                }
            }
            if (found_arr) break;
        }
        if (!found_arr && eff_stride > 0ull) {
            const uint64_t cand_end = tex_gva + static_cast<uint64_t>(depth) * eff_stride;
            for (uint32_t rs = 1u; rs < rt_pool_active_; ++rs) {
                const auto& rts = rt_pool_[rs];
                if (rts.image == VK_NULL_HANDLE || rts.rt_va < tex_gva || rts.rt_va >= cand_end) continue;
                if (!SurfaceFmtCompatible(rts.vk_fmt, rts.is_srgb, tic_vk_fmt, tic_fmt, srgb,
                                          rts.view_r32_uint != VK_NULL_HANDLE,
                                          rts.view_e5b9g9r9 != VK_NULL_HANDLE)) continue;
                uint32_t ml = 0u, mm = 0u;
                if (match_slice(rts.rt_va, rts.width, rts.height, eff_stride, &ml, &mm)) {
                    arr_fmt = rts.vk_fmt;
                    mark_hit_layer(ml);
                    if ((ml == 0u && mm == 0u) || hit_layer_count() >= 2) {
                        found_arr = true;
                        break;
                    }
                }
            }
        }
        // Also detect compute-baked single-layer vol_pool_ slices (e.g. per-object contact shadow
        // or decal 2D arrays whose layers were individually written via imageStore at tex_gva + lyr * eff_stride).
        if (!found_arr && eff_stride > 0ull) {
            const uint64_t cand_end = tex_gva + static_cast<uint64_t>(depth) * eff_stride;
            for (uint32_t ovs = 0u; ovs < vol_pool_active_; ++ovs) {
                const auto& ovl = vol_pool_[ovs];
                if (ovl.image == VK_NULL_HANDLE || ovl.gpu_va < tex_gva || ovl.gpu_va >= cand_end) continue;
                if (ovl.tex_type == 2u || ovl.array_layers != 1u) continue;
                if (!SurfaceFmtCompatible(ovl.format, false, tic_vk_fmt, tic_fmt, srgb, false, false)) continue;
                uint32_t ml = 0u, mm = 0u;
                if (match_slice(ovl.gpu_va, ovl.width, ovl.height, eff_stride, &ml, &mm)) {
                    arr_fmt = ovl.format;
                    mark_hit_layer(ml);
                    bool accept = ((ml == 0u && mm == 0u) || ovl.tex_type == 5u || hit_layer_count() >= 2);
                    if (MARIACHII_HOT_HAS_ACTIVE(hot::HotSlot::ResolvePolicy)) {
                        bool hot_ok = false;
                        uint32_t hot_dec = 0u;
                        const uint32_t hflags = hot::kHotResolveFlagFromVol |
                            ((ml == 0u && mm == 0u) ? hot::kHotResolveFlagHitLayer0Mip0 : 0u) |
                            ((ovl.tex_type == 5u) ? hot::kHotResolveFlagVolIsType5 : 0u);
                        (void)hflags;
                        MARIACHII_HOT_CALL_GUARDED(
                            hot::HotSlot::ResolvePolicy, hot::HotResolveOps, hot::HotReaderId::RenderThread,
                            check_2d_array_promo, hot_ok, hot_dec,
                            tex_gva, width, height, depth, nmip_a,
                            static_cast<uint32_t>(arr_fmt),
                            static_cast<uint32_t>(hit_layer_count()), hflags);
                        if (hot_ok && hot_dec == 1u) accept = true;
                        else if (hot_ok && hot_dec == 2u) accept = false;
                    }
                    if (accept) {
                        found_arr = true;
                        break;
                    }
                }
            }
        }
    }
    if (found_arr && eff_stride > 0ull) {
        const int vs = FindOrAllocVolSlot(tex_gva, width, height, depth, 5u, arr_fmt, eff_stride, nmip_a);
        if (vs >= 0) {
            auto& vl = vol_pool_[vs];
            vl.layer_stride = eff_stride;
            if (nmip_a > 1u && tic_stride_a > 0u) {
                const uint32_t nm_copy = std::min({vl.mip_levels, nmip_a, 8u});
                for (uint32_t m = 0u; m < nm_copy; ++m) {
                    vl.cube_offsets[m] = static_cast<uint32_t>(tmi_a[m].src_offset);
                }
                vl.face_bytes = std::min<uint64_t>(
                    eff_stride, tmi_a[nm_copy - 1u].src_offset + tmi_a[nm_copy - 1u].src_bytes);
            } else {
                vl.face_bytes = eff_stride;
            }
            const uint64_t arr_end = tex_gva + static_cast<uint64_t>(depth) * eff_stride;
            auto ensure_vl_dst = [&]() {
                EnsureTextureUpload(cb_open);
                if (vl.layout == VK_IMAGE_LAYOUT_UNDEFINED) {
                    const VkImageSubresourceRange vrng = vl.FullRange();
                    VkImageMemoryBarrier to_dst{};
                    to_dst.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                    to_dst.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                    to_dst.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
                    to_dst.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                    to_dst.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                    to_dst.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                    to_dst.image = vl.image;
                    to_dst.subresourceRange = vrng;
                    ctx_->CmdPipelineBarrier(upload_cb_, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                                             VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &to_dst);
                    if (ctx_->CmdClearColorImage != nullptr) {
                        VkClearColorValue cv{};
                        if (!tegra::IsIntegerVkFormat(vl.format)) {
                            if (MARIACHII_HOT_HAS_ACTIVE(hot::HotSlot::ResolvePolicy)) {
                                bool hot_ok = false, hot_ov = false;
                                float rgba[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                                MARIACHII_HOT_CALL_GUARDED(
                                    hot::HotSlot::ResolvePolicy, hot::HotResolveOps,
                                    hot::HotReaderId::RenderThread, pick_vol_clear_rgba,
                                    hot_ok, hot_ov, tex_gva, vl.width, vl.height,
                                    vl.array_layers, static_cast<uint32_t>(vl.format), rgba);
                                if (hot_ok && hot_ov) {
                                    std::memcpy(cv.float32, rgba, sizeof(rgba));
                                }
                            }
                        }
                        ctx_->CmdClearColorImage(upload_cb_, vl.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &cv, 1, &vrng);
                        VkImageMemoryBarrier post_clr{};
                        post_clr.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                        post_clr.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                        post_clr.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                        post_clr.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                        post_clr.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                        post_clr.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                        post_clr.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                        post_clr.image = vl.image;
                        post_clr.subresourceRange = vrng;
                        ctx_->CmdPipelineBarrier(upload_cb_, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                                 VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &post_clr);
                    }
                    vl.layout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                } else if (vl.layout != VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL) {
                    VkImageMemoryBarrier to_dst{};
                    to_dst.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                    to_dst.srcAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
                                           VK_ACCESS_SHADER_WRITE_BIT;
                    to_dst.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                    to_dst.oldLayout = vl.layout;
                    to_dst.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                    to_dst.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                    to_dst.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                    to_dst.image = vl.image;
                    to_dst.subresourceRange = vl.FullRange();
                    ctx_->CmdPipelineBarrier(upload_cb_, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                             VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &to_dst);
                    vl.layout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                }
            };
            bool migrated_any = false;
            for (uint32_t rs = 1u; rs < rt_pool_active_; ++rs) {
                auto& rts = rt_pool_[rs];
                if (rts.image == VK_NULL_HANDLE || rts.rt_va < tex_gva || rts.rt_va >= arr_end) continue;
                if (!SurfaceFmtCompatible(rts.vk_fmt, rts.is_srgb, arr_fmt, tic_fmt, srgb,
                                          rts.view_r32_uint != VK_NULL_HANDLE,
                                          rts.view_e5b9g9r9 != VK_NULL_HANDLE)) continue;
                uint32_t lyr = 0u, mip = 0u;
                if (!match_slice(rts.rt_va, rts.width, rts.height, eff_stride, &lyr, &mip)) continue;
                if (lyr < vl.array_layers && mip < vl.mip_levels && rts.ever_rendered &&
                    rts.vk_fmt == vl.format && ctx_->CmdCopyImage != nullptr) {
                    ensure_vl_dst();
                    VkImageMemoryBarrier src_b{};
                    src_b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                    src_b.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
                    src_b.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
                    src_b.oldLayout = rts.layout;
                    src_b.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
                    src_b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                    src_b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                    src_b.image = rts.image;
                    src_b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1u, 0, 1u};
                    ctx_->CmdPipelineBarrier(upload_cb_, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                             VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &src_b);
                    const uint32_t mw = std::max(1u, vl.width >> mip);
                    const uint32_t mh = std::max(1u, vl.height >> mip);
                    VkImageCopy ic{};
                    ic.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1u};
                    ic.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, mip, lyr, 1u};
                    ic.extent = {std::min(rts.width, mw), std::min(rts.height, mh), 1u};
                    ctx_->CmdCopyImage(upload_cb_, rts.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                       vl.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &ic);
                    if (mip < 8u && mip < vl.mip_levels) {
                        vl.MarkLayerMipWritten(lyr, mip);
                    }
                    VkImageMemoryBarrier src_ro{};
                    src_ro.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                    src_ro.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
                    src_ro.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
                    src_ro.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
                    src_ro.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                    src_ro.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                    src_ro.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                    src_ro.image = rts.image;
                    src_ro.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1u, 0, 1u};
                    ctx_->CmdPipelineBarrier(upload_cb_, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                             VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                             0, 0, nullptr, 0, nullptr, 1, &src_ro);
                    rts.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                    migrated_any = true;
                }
                if (computes != nullptr && lyr < vl.array_layers && mip < vl.mip_levels) {
                    for (auto& c : *computes) {
                        if (c.pipeline_id == 0u) continue;
                        const auto* ccp = pipe_cache_.FindById(c.pipeline_id);
                        const size_t nb = (ccp != nullptr)
                            ? std::min<size_t>(ccp->bindings.size(), kMaxShaderBindings)
                            : kMaxShaderBindings;
                        for (size_t cbi = 0u; cbi < nb; ++cbi) {
                            if (c.bound_rt_slot[cbi] != static_cast<int16_t>(rs)) continue;
                            const bool is_storage = (ccp != nullptr && cbi < ccp->bindings.size() &&
                                                     ccp->bindings[cbi].type == 3u);
                            const bool as_arr = (ccp != nullptr && cbi < ccp->bindings.size() &&
                                                 ccp->bindings[cbi].tex_type == 3u);
                            const uint32_t mc = is_storage ? 1u : (vl.mip_levels - mip);
                            const CachedTexture* sv =
                                GetOrCreateVolSubSliceView(vl, lyr, mip, mc, as_arr);
                            if (sv != nullptr) {
                                c.bound_rt_slot[cbi] = -1;
                                c.bound_vol_slot[cbi] = static_cast<int16_t>(vs);
                                c.bound_tex[cbi] = sv;
                                if (is_storage && mip < 8u) {
                                    vl.layer_used_mask |= static_cast<uint16_t>(1u << (lyr < 16u ? lyr : 15u));
                                    vl.MarkLayerMipWritten(lyr, mip);
                                }
                            }
                        }
                    }
                }
                rts.rt_va = 0ull;
                rts.rt_cpu_va = 0ull;
                if (++rt_struct_epoch_ == 0ull) rt_struct_epoch_ = 1ull;
                rts.last_used_frame = cur_rt_frame;
            }
            // Migrate all single-layer compute volumes whose VA falls on a layer/mip of this 2D-Array.
            for (uint32_t ovs = 0u; ovs < vol_pool_active_; ++ovs) {
                if (static_cast<int>(ovs) == vs) continue;
                auto& ovl = vol_pool_[ovs];
                if (ovl.image == VK_NULL_HANDLE || ovl.gpu_va < tex_gva || ovl.gpu_va >= arr_end) continue;
                if (ovl.array_layers == 1u && ovl.tex_type != 2u && ovl.format == vl.format &&
                    ctx_->CmdCopyImage != nullptr) {
                    uint32_t lyr = 0u, mip = 0u;
                    if (match_slice(ovl.gpu_va, ovl.width, ovl.height, eff_stride, &lyr, &mip) &&
                        lyr < vl.array_layers && mip < vl.mip_levels) {
                        if (ovl.layout != VK_IMAGE_LAYOUT_UNDEFINED) {
                            ensure_vl_dst();
                            const uint32_t copy_mips = (mip == 0u)
                                ? std::min(ovl.mip_levels, vl.mip_levels)
                                : 1u;
                            VkImageMemoryBarrier src_b{};
                            src_b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                            src_b.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT |
                                                  VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
                                                  VK_ACCESS_SHADER_READ_BIT |
                                                  VK_ACCESS_TRANSFER_WRITE_BIT;
                            src_b.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
                            src_b.oldLayout = ovl.layout;
                            src_b.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
                            src_b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                            src_b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                            src_b.image = ovl.image;
                            src_b.subresourceRange = ovl.FullRange();
                            ctx_->CmdPipelineBarrier(upload_cb_, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                                     VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &src_b);
                            for (uint32_t cm = 0u; cm < copy_mips; ++cm) {
                                const uint32_t dm = mip + cm;
                                const uint32_t sw = std::max(1u, ovl.width >> cm);
                                const uint32_t sh = std::max(1u, ovl.height >> cm);
                                const uint32_t mw = std::max(1u, vl.width >> dm);
                                const uint32_t mh = std::max(1u, vl.height >> dm);
                                VkImageCopy ic{};
                                ic.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, cm, 0u, 1u};
                                ic.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, dm, lyr, 1u};
                                ic.extent = {std::min(sw, mw), std::min(sh, mh), 1u};
                                ctx_->CmdCopyImage(upload_cb_, ovl.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                                   vl.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1u, &ic);
                                if (dm < 8u && dm < vl.mip_levels) {
                                    vl.MarkLayerMipWritten(lyr, dm);
                                }
                            }
                            VkImageMemoryBarrier src_ro{};
                            src_ro.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                            src_ro.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
                            src_ro.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
                            src_ro.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
                            src_ro.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                            src_ro.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                            src_ro.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                            src_ro.image = ovl.image;
                            src_ro.subresourceRange = ovl.FullRange();
                            ctx_->CmdPipelineBarrier(upload_cb_, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                                     VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
                                                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                                     0, 0, nullptr, 0, nullptr, 1, &src_ro);
                            ovl.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                            migrated_any = true;
                        }
                        if (computes != nullptr) {
                            for (auto& c : *computes) {
                                if (c.pipeline_id == 0u) continue;
                                const auto* cp = pipe_cache_.FindById(c.pipeline_id);
                                const size_t nb = (cp != nullptr)
                                    ? std::min<size_t>(cp->bindings.size(), kMaxShaderBindings)
                                    : kMaxShaderBindings;
                                for (size_t bi = 0u; bi < nb; ++bi) {
                                    if (c.bound_vol_slot[bi] != static_cast<int16_t>(ovs)) continue;
                                    uint32_t cm = 0u;
                                    bool is_mip_view = false;
                                    for (uint32_t k = 0u; k < 8u; ++k) {
                                        if (c.bound_tex[bi] == &ovl.mip_tex[k]) {
                                            cm = k;
                                            is_mip_view = true;
                                            break;
                                        }
                                    }
                                    const uint32_t dm = mip + cm;
                                    if (dm >= vl.mip_levels) continue;
                                    const bool is_storage = (cp != nullptr && bi < cp->bindings.size() &&
                                                             cp->bindings[bi].type == 3u);
                                    const bool as_arr = (ovl.tex_type == 5u) ||
                                                        (cp != nullptr && bi < cp->bindings.size() &&
                                                         cp->bindings[bi].tex_type == 3u);
                                    const uint32_t mc = (is_storage || is_mip_view)
                                        ? 1u : (vl.mip_levels - dm);
                                    const CachedTexture* sv =
                                        GetOrCreateVolSubSliceView(vl, lyr, dm, mc, as_arr);
                                    if (sv != nullptr) {
                                        c.bound_vol_slot[bi] = static_cast<int16_t>(vs);
                                        c.bound_tex[bi] = sv;
                                    }
                                }
                            }
                        }
                        // Detach without calling RetireVolSlot mid-frame so any already-bound
                        // descriptor or draw in this frame never dereferences a cleared slot;
                        // the deferred gpu_va == 0 reaper reclaims it safely 4 frames later.
                        ovl.gpu_va = 0ull;
                        ovl.cpu_va = 0ull;
                        ovl.last_used_frame = cur_rt_frame;
                        continue;
                    }
                }
                if (ovl.gpu_va > tex_gva && ovl.width < width) {
                    ovl.gpu_va = 0ull;
                    ovl.cpu_va = 0ull;
                    ovl.last_used_frame = cur_rt_frame;
                }
            }
            if (migrated_any && vl.layout == VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL) {
                VkImageMemoryBarrier to_ro{};
                to_ro.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                to_ro.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                to_ro.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
                to_ro.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                to_ro.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                to_ro.image = vl.image;
                to_ro.subresourceRange = vl.FullRange();
                ctx_->CmdPipelineBarrier(upload_cb_, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                         VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
                                             VK_PIPELINE_STAGE_VERTEX_SHADER_BIT |
                                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                         0, 0, nullptr, 0, nullptr, 1, &to_ro);
                vl.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            }
            const std::pair<uint64_t, uint64_t> arng{tex_gva, arr_end > tex_gva ? (arr_end - tex_gva) : 0ull};
            if (tex_cache_.InvalidateRanges(&arng, 1u) > 0u) {
                if (++desc_cache_epoch_ == 0u) desc_cache_epoch_ = 1u;
            }
            if (++s_frame_cache_epoch == 0u) {
                std::memset(s_tic_cache, 0, sizeof(s_tic_cache));
                s_frame_cache_epoch = 1u;
            }
            BloomInsert(vol_va_bloom_, tex_gva);
            RebuildImageRegistry();
            uint32_t tic_base_mip = 0u, tic_mip_count = 0u;
            DecodeTicMipRange(tic, tex_type, tic_base_mip, tic_mip_count);
            const CachedTexture* vtex = GetVolSwizzledView(
                vl, SurfaceViewVariant::Default, 0u, false, swizzle_bits, tic_fmt, true,
                VK_FORMAT_UNDEFINED, tic_base_mip, tic_mip_count);
            if (vtex == nullptr) vtex = &vl.tex;
            out_slot.a = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(vtex));
            s_tic_cache[tslot] = {tic_pool_key, tic_key, s_frame_cache_epoch, vtex};
            matched_rt = true;
        }
    }
    return matched_rt;
}

bool ParallelRecorder::PromoteMipTexture(const ResolveSurface& surface) {
    const auto& [passes, computes, cur_rt_frame, cb_open, s_tic_cache, s_frame_cache_epoch,
                 tic_pool_key, out_slot, tic_key, tslot, tic, tic_fmt, tex_gva,
                 width, height, depth, tex_type, srgb, swizzle_bits] = surface;
    bool matched_rt = false;
    const uint32_t bh_2 = 1u << ((tic[3] >> 3) & 7u);
    const uint32_t tws_2 = (tic[3] >> 10) & 7u;
    const uint32_t nmip_2 = ((tic[3] >> 28) & 0xFu) + 1u;
    const VkFormat tic_vk_fmt = TicFormatToRtVk(tic_fmt, (tic[0] >> 7) & 7u, srgb);
    const uint32_t bpp_2 = (tic_vk_fmt != VK_FORMAT_UNDEFINED) ? SurfaceFormatBpp(tic_vk_fmt) : 0u;
    TegraMipLevelInfo tmi_2[16]{};
    size_t tic_stride_2 = 0u;
    if (tic_vk_fmt != VK_FORMAT_UNDEFINED && nmip_2 >= 2u && nmip_2 <= 8u && bpp_2 > 0u) {
        ComputeTegraMipLayout(width, height, 1u, 1u, 1u, bpp_2, bh_2, 1u, tws_2, nmip_2, false, tmi_2, &tic_stride_2);
    }
    const uint64_t mip_total_bytes =
        (tic_stride_2 > 0u && nmip_2 >= 2u && nmip_2 <= 8u)
            ? static_cast<uint64_t>(tmi_2[nmip_2 - 1u].src_offset + tmi_2[nmip_2 - 1u].src_bytes)
            : 0ull;
    auto match_2d_mip = [&](uint64_t rva, uint32_t rw, uint32_t rh, uint32_t* out_mip) -> bool {
        if (mip_total_bytes == 0ull || rva < tex_gva) return false;
        const uint64_t rel = rva - tex_gva;
        if (rel >= mip_total_bytes) return false;
        for (uint32_t m = 0u; m < nmip_2 && m < 8u; ++m) {
            if (rel != static_cast<uint64_t>(tmi_2[m].src_offset)) continue;
            const uint32_t mw = std::max(1u, width >> m);
            const uint32_t mh = std::max(1u, height >> m);
            if (GobPaddedDimScore(rw, rh, mw, mh, bpp_2) < 256u) {
                if (out_mip) *out_mip = m;
                return true;
            }
        }
        return false;
    };
    VkFormat mip_fmt = tic_vk_fmt;
    bool found_sub_mip = false;
    if (mip_total_bytes > 0ull) {
        for (const auto& pb : passes) {
            const uint32_t rcnt = (pb.rt_count >= 1u && pb.rt_count <= 8u) ? pb.rt_count : 1u;
            for (uint32_t r = 0u; r < rcnt; ++r) {
                const uint64_t rva = (r == 0u && pb.rt_vas[0] == 0) ? pb.rt_va : pb.rt_vas[r];
                if (rva <= tex_gva || rva >= tex_gva + mip_total_bytes) continue;
                const VkFormat rfmt = ResolvePassRtFormat(pb, r, false);
                if (rfmt == VK_FORMAT_UNDEFINED) continue;
                const bool r_srgb = tegra::IsSrgbRtFormat(pb.rt_fmts[r]);
                if (!SurfaceFmtCompatible(rfmt, r_srgb, tic_vk_fmt, tic_fmt, false, false, false)) continue;
                uint32_t mm = 0u;
                if (match_2d_mip(rva, pb.width, pb.height, &mm) && mm >= 1u) {
                    mip_fmt = rfmt;
                    found_sub_mip = true;
                    break;
                }
            }
            if (found_sub_mip) break;
        }
        if (!found_sub_mip) {
            const uint64_t mip_end = tex_gva + mip_total_bytes;
            for (uint32_t rs = 1u; rs < rt_pool_active_; ++rs) {
                const auto& rts = rt_pool_[rs];
                if (rts.image == VK_NULL_HANDLE || rts.rt_va <= tex_gva || rts.rt_va >= mip_end) continue;
                if (!SurfaceFmtCompatible(rts.vk_fmt, rts.is_srgb, tic_vk_fmt, tic_fmt, false,
                                          rts.view_r32_uint != VK_NULL_HANDLE,
                                          rts.view_e5b9g9r9 != VK_NULL_HANDLE)) continue;
                uint32_t mm = 0u;
                if (match_2d_mip(rts.rt_va, rts.width, rts.height, &mm) && mm >= 1u) {
                    mip_fmt = rts.vk_fmt;
                    found_sub_mip = true;
                    break;
                }
            }
        }
    }
    if (found_sub_mip && mip_total_bytes > 0ull) {
        const int vs = FindOrAllocVolSlot(tex_gva, width, height, 1u, 1u, mip_fmt, tic_stride_2, nmip_2);
        if (vs >= 0) {
            auto& vl = vol_pool_[vs];
            vl.layer_stride = static_cast<uint64_t>(tic_stride_2);
            const uint32_t nm_copy = std::min({vl.mip_levels, nmip_2, 8u});
            for (uint32_t m = 0u; m < nm_copy; ++m) {
                vl.cube_offsets[m] = static_cast<uint32_t>(tmi_2[m].src_offset);
            }
            vl.face_bytes = mip_total_bytes;
            const uint64_t mip_end = tex_gva + mip_total_bytes;
            bool migrated_any = false;
            for (uint32_t rs = 1u; rs < rt_pool_active_; ++rs) {
                auto& rts = rt_pool_[rs];
                if (rts.image == VK_NULL_HANDLE || rts.rt_va < tex_gva || rts.rt_va >= mip_end) continue;
                if (!SurfaceFmtCompatible(rts.vk_fmt, rts.is_srgb, mip_fmt, tic_fmt, false,
                                          rts.view_r32_uint != VK_NULL_HANDLE,
                                          rts.view_e5b9g9r9 != VK_NULL_HANDLE)) continue;
                uint32_t mip = 0u;
                if (!match_2d_mip(rts.rt_va, rts.width, rts.height, &mip)) continue;
                if (mip < vl.mip_levels && rts.ever_rendered &&
                    rts.vk_fmt == vl.format && ctx_->CmdCopyImage != nullptr) {
                    EnsureTextureUpload(cb_open);
                    if (vl.layout == VK_IMAGE_LAYOUT_UNDEFINED) {
                        const VkImageSubresourceRange vrng = vl.FullRange();
                        VkImageMemoryBarrier to_dst{};
                        to_dst.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                        to_dst.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                        to_dst.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
                        to_dst.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                        to_dst.image = vl.image;
                        to_dst.subresourceRange = vrng;
                        ctx_->CmdPipelineBarrier(upload_cb_, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                                                 VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &to_dst);
                        if (ctx_->CmdClearColorImage != nullptr) {
                            VkClearColorValue cv{};
                            ctx_->CmdClearColorImage(upload_cb_, vl.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &cv, 1, &vrng);
                        }
                        vl.layout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                    } else if (vl.layout != VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL) {
                        VkImageMemoryBarrier to_dst{};
                        to_dst.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                        to_dst.srcAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
                        to_dst.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                        to_dst.oldLayout = vl.layout;
                        to_dst.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                        to_dst.image = vl.image;
                        to_dst.subresourceRange = vl.FullRange();
                        ctx_->CmdPipelineBarrier(upload_cb_, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                                 VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &to_dst);
                        vl.layout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                    }
                    VkImageMemoryBarrier src_b{};
                    src_b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                    src_b.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
                    src_b.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
                    src_b.oldLayout = rts.layout;
                    src_b.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
                    src_b.image = rts.image;
                    src_b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1u, 0, 1u};
                    ctx_->CmdPipelineBarrier(upload_cb_, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                             VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &src_b);
                    const uint32_t mw = std::max(1u, vl.width >> mip);
                    const uint32_t mh = std::max(1u, vl.height >> mip);
                    VkImageCopy ic{};
                    ic.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1u};
                    ic.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, mip, 0u, 1u};
                    ic.extent = {std::min(rts.width, mw), std::min(rts.height, mh), 1u};
                    ctx_->CmdCopyImage(upload_cb_, rts.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                       vl.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &ic);
                    if (mip < 8u && mip < vl.mip_levels) {
                        vl.MarkLayerMipWritten(0u, mip);
                    }
                    VkImageMemoryBarrier src_ro{};
                    src_ro.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                    src_ro.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
                    src_ro.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
                    src_ro.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
                    src_ro.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                    src_ro.image = rts.image;
                    src_ro.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1u, 0, 1u};
                    ctx_->CmdPipelineBarrier(upload_cb_, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                             VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                             0, 0, nullptr, 0, nullptr, 1, &src_ro);
                    rts.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                    migrated_any = true;
                }
                rts.rt_va = 0ull;
                rts.rt_cpu_va = 0ull;
                if (++rt_struct_epoch_ == 0ull) rt_struct_epoch_ = 1ull;
                rts.last_used_frame = cur_rt_frame;
            }
            if (migrated_any && vl.layout == VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL) {
                VkImageMemoryBarrier to_ro{};
                to_ro.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                to_ro.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                to_ro.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
                to_ro.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                to_ro.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                to_ro.image = vl.image;
                to_ro.subresourceRange = vl.FullRange();
                ctx_->CmdPipelineBarrier(upload_cb_, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                         VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
                                             VK_PIPELINE_STAGE_VERTEX_SHADER_BIT |
                                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                         0, 0, nullptr, 0, nullptr, 1, &to_ro);
                vl.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            }
            const std::pair<uint64_t, uint64_t> arng{tex_gva, mip_total_bytes};
            if (tex_cache_.InvalidateRanges(&arng, 1u) > 0u) {
                if (++desc_cache_epoch_ == 0u) desc_cache_epoch_ = 1u;
            }
            if (++s_frame_cache_epoch == 0u) {
                std::memset(s_tic_cache, 0, sizeof(s_tic_cache));
                s_frame_cache_epoch = 1u;
            }
            BloomInsert(vol_va_bloom_, tex_gva);
            RebuildImageRegistry();
            uint32_t tic_base_mip = 0u, tic_mip_count = 0u;
            DecodeTicMipRange(tic, tex_type, tic_base_mip, tic_mip_count);
            const CachedTexture* vtex = GetVolSwizzledView(
                vl, SurfaceViewVariant::Default, 0u, false, swizzle_bits, tic_fmt, true,
                VK_FORMAT_UNDEFINED, tic_base_mip, tic_mip_count);
            if (vtex == nullptr) vtex = &vl.tex;
            out_slot.a = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(vtex));
            s_tic_cache[tslot] = {tic_pool_key, tic_key, s_frame_cache_epoch, vtex};
            matched_rt = true;
        }
    }
    return matched_rt;
}

bool ParallelRecorder::PromoteCubeTexture(const ResolveSurface& surface) {
    const auto& [passes, computes, cur_rt_frame, cb_open, s_tic_cache, s_frame_cache_epoch,
                 tic_pool_key, out_slot, tic_key, tslot, tic, tic_fmt, tex_gva,
                 width, height, depth, tex_type, srgb, swizzle_bits] = surface;
    bool matched_rt = false;
    const uint32_t total_faces = (tex_type == 8u) ? (depth * 6u) : 6u;
    const uint32_t bh_g = 1u << ((tic[3] >> 3) & 7u);
    const uint32_t tws_g = (tic[3] >> 10) & 7u;
    const uint32_t nmip_g = ((tic[3] >> 28) & 0xFu) + 1u;
    const VkFormat tic_vk_fmt = TicFormatToRtVk(tic_fmt, (tic[0] >> 7) & 7u, srgb);
    const uint32_t bpp_g = SurfaceFormatBpp(tic_vk_fmt);
    TegraMipLevelInfo tmi[16]{};
    size_t tic_stride = 0u;
    if (bpp_g > 0u) {
        ComputeTegraMipLayout(width, height, 1u, 1u, 1u, bpp_g, bh_g, 1u, tws_g, nmip_g, false, tmi, &tic_stride);
    }
    bool covered_by_existing_cube = false;
    for (uint32_t ovs = 0u; ovs < vol_pool_active_; ++ovs) {
        const auto& ovl = vol_pool_[ovs];
        if (ovl.gpu_va == 0ull || ovl.image == VK_NULL_HANDLE ||
            (ovl.tex_type != 3u && ovl.tex_type != 8u) || ovl.layer_stride == 0ull) continue;
        if (ovl.gpu_va == tex_gva) {
            if (ovl.width == width && ovl.height == height &&
                (ovl.layer_stride == tic_stride || tic_stride == 0u) &&
                (nmip_g <= 1u || ovl.mip_levels >= std::min(nmip_g, 8u))) {
                covered_by_existing_cube = true;
                break;
            }
        } else if (tex_gva > ovl.gpu_va && ovl.CubeCovers(tex_gva)) {
            const uint64_t in_face = (tex_gva - ovl.gpu_va) % ovl.layer_stride;
            const uint32_t nm = std::min(ovl.mip_levels, 8u);
            for (uint32_t m = 0u; m < nm; ++m) {
                if (in_face == ovl.cube_offsets[m] &&
                    std::max(1u, ovl.width >> m) == width &&
                    std::max(1u, ovl.height >> m) == height) {
                    covered_by_existing_cube = true;
                    break;
                }
            }
            if (covered_by_existing_cube) break;
        }
    }
    bool found_cube = false;
    uint64_t eff_stride = tic_stride;
    VkFormat cube_fmt = tic_vk_fmt;
    if (!covered_by_existing_cube) {
        for (const auto& pb : passes) {
            const uint32_t pb_rc = (pb.rt_count >= 1u && pb.rt_count <= 8u) ? pb.rt_count : 1u;
            const VkFormat pb0_fmt = ResolvePassRtFormat(pb, 0u, false);
            if (CubeSide(pb.width, pb.height, SurfaceFormatBpp(pb0_fmt)) != width) continue;
            const uint64_t rva0 = (pb.rt_vas[0] != 0) ? pb.rt_vas[0] : pb.rt_va;
            if (rva0 == tex_gva && pb.rt_count == 6u && pb.rt_vas[1] > rva0 &&
                SurfaceFmtCompatible(pb0_fmt, false, tic_vk_fmt, tic_fmt, false, false, false)) {
                eff_stride = pb.rt_vas[1] - rva0;
                cube_fmt = pb0_fmt;
                found_cube = true;
                break;
            }
            if (tic_stride > 0u) {
                const uint64_t scan_end = tex_gva + static_cast<uint64_t>(total_faces) * tic_stride;
                for (uint32_t r = 0u; r < pb_rc; ++r) {
                    const uint64_t rva_r = (r == 0u && pb.rt_vas[0] == 0ull) ? pb.rt_va : pb.rt_vas[r];
                    if (rva_r < tex_gva || rva_r >= scan_end) continue;
                    if (((rva_r - tex_gva) % tic_stride) != 0ull) continue;
                    const VkFormat r_fmt = (r == 0u) ? pb0_fmt : ResolvePassRtFormat(pb, r, false);
                    if (!SurfaceFmtCompatible(r_fmt, false, tic_vk_fmt, tic_fmt, false, false, false)) continue;
                    eff_stride = static_cast<uint64_t>(tic_stride);
                    cube_fmt = r_fmt;
                    found_cube = true;
                    break;
                }
                if (found_cube) break;
            }
        }
    }
    // Multi-frame rendered cubemaps (e.g. 1 face/frame across a triple-buffered ring) may have
    // all 6 faces already in rt_pool_ when a consumer pass switches to sampling this cubemap.
    if (!covered_by_existing_cube && !found_cube && tic_stride > 0u) {
        const uint64_t cube_end = tex_gva + static_cast<uint64_t>(total_faces) * tic_stride;
        for (uint32_t rs = 1u; rs < rt_pool_active_; ++rs) {
            const auto& rts = rt_pool_[rs];
            if (rts.image == VK_NULL_HANDLE || rts.rt_va < tex_gva || rts.rt_va >= cube_end) continue;
            if (CubeSide(rts.width, rts.height, SurfaceFormatBpp(rts.vk_fmt)) != width) continue;
            if (!SurfaceFmtCompatible(rts.vk_fmt, rts.is_srgb, tic_vk_fmt, tic_fmt, false,
                                      rts.view_r32_uint != VK_NULL_HANDLE,
                                      rts.view_e5b9g9r9 != VK_NULL_HANDLE)) continue;
            if (((rts.rt_va - tex_gva) % tic_stride) == 0ull) {
                eff_stride = static_cast<uint64_t>(tic_stride);
                cube_fmt = rts.vk_fmt;
                found_cube = true;
                break;
            }
        }
    }
    if (found_cube && eff_stride > 0ull) {
        const int vs = FindOrAllocVolSlot(tex_gva, width, height, depth, tex_type, cube_fmt, eff_stride, nmip_g);
        if (vs >= 0) {
            auto& vl = vol_pool_[vs];
            vl.layer_stride = eff_stride;
            if (tic_stride > 0u && nmip_g >= 1u) {
                const uint32_t nm_copy = std::min({vl.mip_levels, nmip_g, 8u});
                for (uint32_t m = 0u; m < nm_copy; ++m) {
                    vl.cube_offsets[m] = static_cast<uint32_t>(tmi[m].src_offset);
                }
                uint64_t fb = tmi[nm_copy - 1u].src_offset + tmi[nm_copy - 1u].src_bytes;
                if (fb > eff_stride) fb = eff_stride;
                vl.face_bytes = fb;
            }
            const uint64_t cube_end = tex_gva + static_cast<uint64_t>(total_faces) * eff_stride;
            // Deactivate any premature smaller sub-mip cubemap slot inside (tex_gva, cube_end)
            // so future mip-chain renders route into this full parent cubemap.
            for (uint32_t ovs = 0u; ovs < vol_pool_active_; ++ovs) {
                if (static_cast<int>(ovs) == vs) continue;
                auto& ovl = vol_pool_[ovs];
                if (ovl.gpu_va > tex_gva && ovl.gpu_va < cube_end &&
                    ovl.width < width && (ovl.tex_type == 3u || ovl.tex_type == 8u)) {
                    ovl.gpu_va = 0ull;
                    ovl.last_used_frame = cur_rt_frame;
                }
            }
            uint32_t migrated_face_mask = 0u;
            bool retired_any = false;
            for (uint32_t rs = 1u; rs < rt_pool_active_; ++rs) {
                auto& rts = rt_pool_[rs];
                if (rts.image == VK_NULL_HANDLE || rts.rt_va < tex_gva || rts.rt_va >= cube_end) continue;
                if (!SurfaceFmtCompatible(rts.vk_fmt, rts.is_srgb, cube_fmt, tic_fmt, false,
                                          rts.view_r32_uint != VK_NULL_HANDLE,
                                          rts.view_e5b9g9r9 != VK_NULL_HANDLE)) continue;
                const uint64_t in_face_rt = (rts.rt_va - tex_gva) % eff_stride;
                const uint32_t rt_side = CubeSide(rts.width, rts.height, SurfaceFormatBpp(rts.vk_fmt));
                if (in_face_rt != 0ull) {
                    // Unlink any unrendered GPU-copy placeholder sub-mip RT inside this promoted cubemap.
                    if (!rts.ever_rendered && vl.mip_levels > 1u) {
                        const uint32_t nm = std::min(vl.mip_levels, 8u);
                        for (uint32_t m = 1u; m < nm; ++m) {
                            if (in_face_rt == vl.cube_offsets[m] &&
                                rt_side == std::max(1u, width >> m)) {
                                rts.rt_va = 0ull;
                                rts.rt_cpu_va = 0ull;
                                if (++rt_struct_epoch_ == 0ull) rt_struct_epoch_ = 1ull;
                                rts.last_used_frame = cur_rt_frame;
                                retired_any = true;
                                break;
                            }
                        }
                    }
                    continue;
                }
                if (rt_side != width) continue;
                const uint32_t face_idx = static_cast<uint32_t>((rts.rt_va - tex_gva) / eff_stride);
                if (face_idx < vl.array_layers && rts.ever_rendered &&
                    rts.vk_fmt == vl.format && ctx_->CmdCopyImage != nullptr) {
                    EnsureTextureUpload(cb_open);
                    if (vl.layout == VK_IMAGE_LAYOUT_UNDEFINED) {
                        const VkImageSubresourceRange vrng = vl.FullRange();
                        VkImageMemoryBarrier to_dst{};
                        to_dst.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                        to_dst.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                        to_dst.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
                        to_dst.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                        to_dst.image = vl.image;
                        to_dst.subresourceRange = vrng;
                        ctx_->CmdPipelineBarrier(upload_cb_, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                                                 VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &to_dst);
                        if (ctx_->CmdClearColorImage != nullptr) {
                            VkClearColorValue cv{};
                            ctx_->CmdClearColorImage(upload_cb_, vl.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &cv, 1, &vrng);
                        }
                        vl.layout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                    } else if (vl.layout != VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL) {
                        VkImageMemoryBarrier to_dst{};
                        to_dst.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                        to_dst.srcAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
                        to_dst.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                        to_dst.oldLayout = vl.layout;
                        to_dst.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                        to_dst.image = vl.image;
                        to_dst.subresourceRange = vl.FullRange();
                        ctx_->CmdPipelineBarrier(upload_cb_, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                                 VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &to_dst);
                        vl.layout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                    }
                    VkImageMemoryBarrier src_b{};
                    src_b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                    src_b.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
                    src_b.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
                    src_b.oldLayout = rts.layout;
                    src_b.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
                    src_b.image = rts.image;
                    src_b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1u, 0, 1u};
                    ctx_->CmdPipelineBarrier(upload_cb_, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                             VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &src_b);
                    VkImageCopy ic{};
                    ic.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1u};
                    ic.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, face_idx, 1u};
                    ic.extent = {vl.width, vl.height, 1u};
                    ctx_->CmdCopyImage(upload_cb_, rts.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                       vl.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &ic);
                    vl.MarkLayerMipWritten(face_idx, 0u);
                    VkImageMemoryBarrier src_ro{};
                    src_ro.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                    src_ro.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
                    src_ro.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
                    src_ro.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
                    src_ro.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                    src_ro.image = rts.image;
                    src_ro.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1u, 0, 1u};
                    ctx_->CmdPipelineBarrier(upload_cb_, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                             VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                             0, 0, nullptr, 0, nullptr, 1, &src_ro);
                    rts.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                    if (face_idx < 32u) migrated_face_mask |= (1u << face_idx);
                }
                // Unlink VA so RebuildImageRegistry() hides this face immediately, while keeping
                // rts.tex valid for any earlier pass in this frame; RetireStaleRtSlots frees it safely.
                rts.rt_va = 0ull;
                rts.rt_cpu_va = 0ull;
                if (++rt_struct_epoch_ == 0ull) rt_struct_epoch_ = 1ull;
                rts.last_used_frame = cur_rt_frame;
                retired_any = true;
            }
            if (migrated_face_mask != 0u && vl.layout == VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL) {
                if (vl.mip_levels > 1u && ctx_->CmdBlitImage != nullptr) {
                    const VkFilter blit_filter = tegra::IsIntegerVkFormat(vl.format) ? VK_FILTER_NEAREST : VK_FILTER_LINEAR;
                    const uint32_t nl = (vl.array_layers < 32u) ? vl.array_layers : 32u;
                    for (uint32_t m = 1u; m < vl.mip_levels; ++m) {
                        const int32_t sw = static_cast<int32_t>((vl.width >> (m - 1u)) > 0u ? (vl.width >> (m - 1u)) : 1u);
                        const int32_t sh = static_cast<int32_t>((vl.height >> (m - 1u)) > 0u ? (vl.height >> (m - 1u)) : 1u);
                        const int32_t dw = static_cast<int32_t>((vl.width >> m) > 0u ? (vl.width >> m) : 1u);
                        const int32_t dh = static_cast<int32_t>((vl.height >> m) > 0u ? (vl.height >> m) : 1u);
                        VkImageMemoryBarrier to_src{};
                        to_src.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                        to_src.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                        to_src.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
                        to_src.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                        to_src.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
                        to_src.image = vl.image;
                        to_src.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, m - 1u, 1u, 0, vl.array_layers};
                        ctx_->CmdPipelineBarrier(upload_cb_, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                                 VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &to_src);
                        uint32_t l = 0u;
                        while (l < nl) {
                            if (((migrated_face_mask >> l) & 1u) == 0u || vl.IsEverLayerMipWritten(l, m)) {
                                ++l;
                                continue;
                            }
                            uint32_t l_end = l + 1u;
                            while (l_end < nl &&
                                   ((migrated_face_mask >> l_end) & 1u) != 0u &&
                                   !vl.IsEverLayerMipWritten(l_end, m)) {
                                ++l_end;
                            }
                            const uint32_t l_cnt = l_end - l;
                            VkImageBlit ib{};
                            ib.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, m - 1u, l, l_cnt};
                            ib.srcOffsets[1] = {sw, sh, 1};
                            ib.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, m, l, l_cnt};
                            ib.dstOffsets[1] = {dw, dh, 1};
                            ctx_->CmdBlitImage(upload_cb_, vl.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                               vl.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &ib, blit_filter);
                            if (m < 8u) {
                                vl.MarkLayerRangeMipWritten(l, l_cnt, m);
                            }
                            l = l_end;
                        }
                    }
                    VkImageMemoryBarrier to_ro[2]{};
                    to_ro[0].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                    to_ro[0].srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
                    to_ro[0].dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
                    to_ro[0].oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
                    to_ro[0].newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                    to_ro[0].image = vl.image;
                    to_ro[0].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, vl.mip_levels - 1u, 0, vl.array_layers};
                    to_ro[1].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                    to_ro[1].srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                    to_ro[1].dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
                    to_ro[1].oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                    to_ro[1].newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                    to_ro[1].image = vl.image;
                    to_ro[1].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, vl.mip_levels - 1u, 1u, 0, vl.array_layers};
                    ctx_->CmdPipelineBarrier(upload_cb_, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                             VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
                                                 VK_PIPELINE_STAGE_VERTEX_SHADER_BIT |
                                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                             0, 0, nullptr, 0, nullptr, 2, to_ro);
                } else {
                    VkImageMemoryBarrier to_ro{};
                    to_ro.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                    to_ro.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                    to_ro.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
                    to_ro.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                    to_ro.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                    to_ro.image = vl.image;
                    to_ro.subresourceRange = vl.FullRange();
                    ctx_->CmdPipelineBarrier(upload_cb_, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                             VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
                                                 VK_PIPELINE_STAGE_VERTEX_SHADER_BIT |
                                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                             0, 0, nullptr, 0, nullptr, 1, &to_ro);
                }
                vl.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            } else if (vl.layout == VK_IMAGE_LAYOUT_UNDEFINED) {
                EnsureTextureUpload(cb_open);
                const VkImageSubresourceRange vrng = vl.FullRange();
                VkImageMemoryBarrier to_dst{};
                to_dst.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                to_dst.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                to_dst.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
                to_dst.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                to_dst.image = vl.image;
                to_dst.subresourceRange = vrng;
                ctx_->CmdPipelineBarrier(upload_cb_, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                                         VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &to_dst);
                if (ctx_->CmdClearColorImage != nullptr) {
                    VkClearColorValue cv{};
                    ctx_->CmdClearColorImage(upload_cb_, vl.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &cv, 1, &vrng);
                }
                VkImageMemoryBarrier to_ro{};
                to_ro.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                to_ro.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                to_ro.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
                to_ro.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                to_ro.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                to_ro.image = vl.image;
                to_ro.subresourceRange = vrng;
                ctx_->CmdPipelineBarrier(upload_cb_, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                         VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
                                             VK_PIPELINE_STAGE_VERTEX_SHADER_BIT |
                                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                         0, 0, nullptr, 0, nullptr, 1, &to_ro);
                vl.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            }
            const std::pair<uint64_t, uint64_t> cube_rng{tex_gva, cube_end > tex_gva ? (cube_end - tex_gva) : 0ull};
            if (tex_cache_.InvalidateRanges(&cube_rng, 1u) > 0u || retired_any) {
                if (++desc_cache_epoch_ == 0u) desc_cache_epoch_ = 1u;
            }
            BloomInsert(vol_va_bloom_, tex_gva);
            RebuildImageRegistry();
            const SurfaceViewVariant cv_var =
                (tex_type == 8u && vl.cube_array_view != VK_NULL_HANDLE)
                    ? SurfaceViewVariant::CubeArray
                    : ((vl.cube_view != VK_NULL_HANDLE)
                           ? SurfaceViewVariant::Cube
                           : SurfaceViewVariant::Default);
            uint32_t tic_base_mip = 0u, tic_mip_count = 0u;
            DecodeTicMipRange(tic, tex_type, tic_base_mip, tic_mip_count);
            const CachedTexture* vtex = GetVolSwizzledView(
                vl, cv_var, 0u, false, swizzle_bits, tic_fmt, true,
                VK_FORMAT_UNDEFINED, tic_base_mip, tic_mip_count);
            if (vtex == nullptr) vtex = &vl.tex;
            out_slot.a = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(vtex));
            s_tic_cache[tslot] = {tic_pool_key, tic_key, s_frame_cache_epoch, vtex};
            matched_rt = true;
        }
    }
    return matched_rt;
}

} // namespace mariachii::gpu
