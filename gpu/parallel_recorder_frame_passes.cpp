// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "gpu/parallel_recorder_frame_record.h"
#include "gpu/recorder_jobs_inl.h"
#include "gpu/attachment.hpp"
#include "gpu/large_pass_split.h"
#include "kernel/cpu_trace.h"
#include "platform/ps5/log.h"
#include "gpu/tegra_swizzle.h"

#include <algorithm>
#include <cstring>

namespace mariachii::gpu {

void ParallelRecorder::RecordGraphicsPasses(FrameRecordState& frame, const FramePassState& graphics) {
    auto& [passes, draws, present_wsi, draw_res, computes] = frame.inputs;
    auto& [do_gpu_prof, gpu_prof_spans, gpu_prof_next_q] = frame.profiling;
    auto& copies = frame.copies;
    const auto& pass_scan_flags = pass_scan_flags_;
    auto find_depth_slot = [&](uint64_t zva, uint32_t w, uint32_t h,
                               VkFormat want_fmt = VK_FORMAT_UNDEFINED,
                               uint8_t want_samples = 1u) -> int {
        if (zva == 0) return -1;
        const uint8_t eff_samples = (want_samples == 2u || want_samples == 4u || want_samples == 8u) ? want_samples : 1u;
        uint32_t zw = w >= 16u ? w : kDefaultRtDimW;
        uint32_t zh = h >= 16u ? h : kDefaultRtDimH;
        if (zw > kMaxRtDimW) zw = kMaxRtDimW;
        if (zh > kMaxRtDimH) zh = kMaxRtDimH;
        int fallback = -1;
        int fmt_fallback = -1;
        const uint32_t b = static_cast<uint32_t>(((zva >> 12) ^ (zva >> 21)) & 255u);
        for (int16_t hs = dp_ht_head_[b]; hs >= 0; hs = dp_ht_next_[static_cast<size_t>(hs)]) {
            const uint32_t s = static_cast<uint32_t>(hs);
            if (depth_pool_[s].zeta_va == zva) {
                const bool fmt_ok = (want_fmt == VK_FORMAT_UNDEFINED || depth_pool_[s].vk_fmt == want_fmt);
                const bool samp_ok = (depth_pool_[s].samples == eff_samples);
                if (depth_pool_[s].width == zw && depth_pool_[s].height == zh && fmt_ok && samp_ok) return static_cast<int>(s);
                if (fmt_ok && samp_ok && fmt_fallback < 0) fmt_fallback = static_cast<int>(s);
                if ((want_fmt == VK_FORMAT_UNDEFINED || fmt_ok) && fallback < 0) fallback = static_cast<int>(s);
            }
        }
        return (fmt_fallback >= 0) ? fmt_fallback : fallback;
    };

    // Stitch all workers' Secondary CBs with per-RT-slot layout transitions & full MRT (RT0..RT7)!
    bool any_mesh_pass_emitted = false;
    for (uint32_t p = 0; p < graphics.num_passes; ++p) {
        EmitFrameComputes(frame, p);
        EmitFrameCopies(copies, p, UINT32_MAX);
        EmitFrameSplices(copies, p, UINT32_MAX);
        FlushPendingBcCopies(primary_cb_, p);
        FlushPendingRtCropCopies(primary_cb_, p);
        EmitFrameFills(copies, p, UINT32_MAX);
        const auto& pass = passes[p];
        const uint32_t att_cnt = (pass.rt_count >= 1u && pass.rt_count <= 8u) ? pass.rt_count : 1u;
        int slots[8]{-1, -1, -1, -1, -1, -1, -1, -1};
        int vol_slots[8]{-1, -1, -1, -1, -1, -1, -1, -1};
        uint32_t vol_layers[8]{};
        uint32_t vol_mips[8]{};
        bool vol_is_layered[8]{};
        for (uint32_t r = 0; r < att_cnt; ++r) {
            const uint64_t rva = (r == 0 && pass.rt_vas[0] == 0) ? pass.rt_va : pass.rt_vas[r];
            if (rva == 0ull) {
                slots[r] = -2;
                continue;
            }
            const auto target = FindVolumeTarget(rva, pass, r);
            if (target.slot >= 0) {
                vol_slots[r] = target.slot;
                vol_layers[r] = target.layer;
                vol_mips[r] = target.mip;
                vol_is_layered[r] = target.layered;
            } else {
                const VkFormat pass_rt_fmt = ResolvePassRtFormat(pass, r, rva == swapchain_rt_va_);
                slots[r] = graphics.index.Find(rva, pass.width, pass.height, pass_rt_fmt, false, pass.msaa_samples);
                if (slots[r] >= 0 && static_cast<uint32_t>(slots[r]) < kMaxRtSlots) {
                    if (rt_pool_[slots[r]].image == VK_NULL_HANDLE) slots[r] = static_cast<int>(kMaxRtSlots - 1u);
                }
            }
        }
        auto is_active_rt_slot = [&](uint32_t s_chk) -> bool {
            const int si = static_cast<int>(s_chk);
            for (uint32_t r = 0u; r < att_cnt; ++r) {
                if (slots[r] == si) return true;
            }
            return false;
        };
        auto is_active_vol_slot = [&](uint32_t vs_chk) -> bool {
            const int vi = static_cast<int>(vs_chk);
            for (uint32_t r = 0u; r < att_cnt; ++r) {
                if (vol_slots[r] == vi) return true;
            }
            return false;
        };
        const int slot = slots[0];
        const PassSampledSlots* const ps_cur =
            (p < pass_sampled_.size()) ? &pass_sampled_[p] : nullptr;
        // Transition dirty 3D/2D-Array/Cube volumes lazily when sampled by this pass
        // (keeping UNDEFINED initial clears and multi-mip cubemap tail auto-blits eager).
        if (frame.vol.count > 0u) {
            uint32_t vkeep = 0u;
            for (uint32_t vi = 0u; vi < frame.vol.count; ++vi) {
                const uint32_t vs = frame.vol.list[vi];
                if (is_active_vol_slot(vs)) {
                    frame.vol.list[vkeep++] = static_cast<uint16_t>(vs);
                    continue;
                }
                const auto& vchk = vol_pool_[vs];
                const bool must_eager_vol =
                    (vchk.image != VK_NULL_HANDLE &&
                     (vchk.layout == VK_IMAGE_LAYOUT_UNDEFINED ||
                      ((vchk.tex_type == 3u || vchk.tex_type == 8u) && vchk.mip_levels > 1u &&
                       vchk.AnyEverMipWritten())));
                if (!must_eager_vol && ps_cur != nullptr && !ps_cur->HasVol(static_cast<uint16_t>(vs))) {
                    frame.vol.list[vkeep++] = static_cast<uint16_t>(vs);
                    continue;
                }
                frame.vol.contains[vs] = 0u;
                if (vol_pool_[vs].image != VK_NULL_HANDLE &&
                    vol_pool_[vs].layout == VK_IMAGE_LAYOUT_UNDEFINED &&
                    ctx_->CmdClearColorImage != nullptr) {
                    auto& vl = vol_pool_[vs];
                    const VkImageSubresourceRange vrng = vl.FullRange();
                    VkImageMemoryBarrier to_clr{};
                    to_clr.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                    to_clr.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                    to_clr.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
                    to_clr.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                    to_clr.image = vl.image;
                    to_clr.subresourceRange = vrng;
                    ctx_->CmdPipelineBarrier(primary_cb_, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                                             VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &to_clr);
                    VkClearColorValue cv{};
                    ctx_->CmdClearColorImage(primary_cb_, vl.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &cv, 1, &vrng);
                    VkImageMemoryBarrier to_ro{};
                    to_ro.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                    to_ro.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                    to_ro.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
                    to_ro.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                    to_ro.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                    to_ro.image = vl.image;
                    to_ro.subresourceRange = vrng;
                    ctx_->CmdPipelineBarrier(primary_cb_, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                             VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
                                                 VK_PIPELINE_STAGE_VERTEX_SHADER_BIT |
                                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                             0, 0, nullptr, 0, nullptr, 1, &to_ro);
                    vl.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                }
                if (vol_pool_[vs].layout == VK_IMAGE_LAYOUT_GENERAL ||
                    vol_pool_[vs].layout == VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL) {
                    auto& vl = vol_pool_[vs];
                    const VkImageLayout orig_lay = vl.layout;
                    const VkAccessFlags orig_src_acc = (orig_lay == VK_IMAGE_LAYOUT_GENERAL)
                                                           ? VK_ACCESS_SHADER_WRITE_BIT
                                                           : VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
                    const VkPipelineStageFlags orig_stage = (orig_lay == VK_IMAGE_LAYOUT_GENERAL)
                                                                ? VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
                                                                : VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
                    // Fill any unwritten cubemap tail mips per face (e.g. mip 2..7 when convolution or multi-frame
                    // updates only write upper mips on some faces) so high-roughness IBL samples never read cleared zeros
                    // and already-written faces are never clobbered.
                    if ((vl.tex_type == 3u || vl.tex_type == 8u) && vl.mip_levels > 1u &&
                        vl.AnyEverMipWritten() && ctx_->CmdBlitImage != nullptr) {
                        const VkFilter blit_filter = tegra::IsIntegerVkFormat(vl.format)
                                                         ? VK_FILTER_NEAREST
                                                         : VK_FILTER_LINEAR;
                        const uint32_t nl = (vl.array_layers < VolSlot::kMaxVolLayerMasks)
                                                ? vl.array_layers
                                                : VolSlot::kMaxVolLayerMasks;
                        for (uint32_t m = 1u; m < vl.mip_levels && m < 8u; ++m) {
                            const int32_t sw = static_cast<int32_t>((vl.width >> (m - 1u)) > 0u ? (vl.width >> (m - 1u)) : 1u);
                            const int32_t sh = static_cast<int32_t>((vl.height >> (m - 1u)) > 0u ? (vl.height >> (m - 1u)) : 1u);
                            const int32_t dw = static_cast<int32_t>((vl.width >> m) > 0u ? (vl.width >> m) : 1u);
                            const int32_t dh = static_cast<int32_t>((vl.height >> m) > 0u ? (vl.height >> m) : 1u);
                            uint32_t l = 0u;
                            while (l < nl) {
                                if (vl.IsEverLayerMipWritten(l, m) || !vl.IsEverLayerMipWritten(l, m - 1u)) {
                                    ++l;
                                    continue;
                                }
                                uint32_t l_end = l + 1u;
                                while (l_end < nl &&
                                       !vl.IsEverLayerMipWritten(l_end, m) &&
                                       vl.IsEverLayerMipWritten(l_end, m - 1u)) {
                                    ++l_end;
                                }
                                const uint32_t l_cnt = l_end - l;
                                VkImageMemoryBarrier pre[2]{};
                                pre[0].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                                pre[0].srcAccessMask = orig_src_acc;
                                pre[0].dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
                                pre[0].oldLayout = orig_lay;
                                pre[0].newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
                                pre[0].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                                pre[0].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                                pre[0].image = vl.image;
                                pre[0].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, m - 1u, 1u, l, l_cnt};
                                pre[1].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                                pre[1].srcAccessMask = orig_src_acc;
                                pre[1].dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                                pre[1].oldLayout = orig_lay;
                                pre[1].newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                                pre[1].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                                pre[1].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                                pre[1].image = vl.image;
                                pre[1].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, m, 1u, l, l_cnt};
                                ctx_->CmdPipelineBarrier(primary_cb_, orig_stage,
                                                         VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 2, pre);
                                VkImageBlit ib{};
                                ib.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, m - 1u, l, l_cnt};
                                ib.srcOffsets[1] = {sw, sh, 1};
                                ib.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, m, l, l_cnt};
                                ib.dstOffsets[1] = {dw, dh, 1};
                                ctx_->CmdBlitImage(primary_cb_, vl.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                                   vl.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &ib, blit_filter);
#ifndef MARIACHII_PUBLIC_BUILD
                                if ((vl.tex_type == 3u || vl.tex_type == 8u) && vl.width == 256u && m >= 2u) {
                                    static uint32_t s_cube_ablit_log = 0u;
                                    if (s_cube_ablit_log < 64u) {
                                        ++s_cube_ablit_log;
                                        platform::Log("cube_wr: [AUTO_BLIT] slot=%u va=0x%llx tt=%u w=%u l=%u..%u m=%u",
                                                      vs, static_cast<unsigned long long>(vl.gpu_va), vl.tex_type,
                                                      vl.width, l, l + l_cnt, m);
                                    }
                                }
#endif
                                VkImageMemoryBarrier post[2]{};
                                post[0].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                                post[0].srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
                                post[0].dstAccessMask = orig_src_acc;
                                post[0].oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
                                post[0].newLayout = orig_lay;
                                post[0].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                                post[0].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                                post[0].image = vl.image;
                                post[0].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, m - 1u, 1u, l, l_cnt};
                                post[1].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                                post[1].srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                                post[1].dstAccessMask = orig_src_acc;
                                post[1].oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                                post[1].newLayout = orig_lay;
                                post[1].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                                post[1].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                                post[1].image = vl.image;
                                post[1].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, m, 1u, l, l_cnt};
                                ctx_->CmdPipelineBarrier(primary_cb_, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                                         orig_stage, 0, 0, nullptr, 0, nullptr, 2, post);
                                vl.MarkLayerRangeMipWritten(l, l_cnt, m);
                                l = l_end;
                            }
                        }
                    }
                    VkImageMemoryBarrier to_samp{};
                    to_samp.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                    to_samp.srcAccessMask = orig_src_acc;
                    to_samp.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
                    to_samp.oldLayout = orig_lay;
                    to_samp.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                    to_samp.image = vl.image;
                    to_samp.subresourceRange = vl.FullRange();
                    ctx_->CmdPipelineBarrier(primary_cb_, orig_stage,
                                             VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
                                                 VK_PIPELINE_STAGE_VERTEX_SHADER_BIT |
                                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                             0, 0, nullptr, 0, nullptr, 1, &to_samp);
                    vl.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                }
            }
            frame.vol.count = vkeep;
        }
        // Transition dirty RT slots lazily when sampled by this pass (batched!).
        if (frame.rt.count > 0u) {
            VkImageMemoryBarrier rt_bars[16]{};
            uint32_t rt_bar_cnt = 0u;
            VkPipelineStageFlags rt_src_st = 0u;
            uint32_t rkeep = 0u;
            for (uint32_t ri_d = 0u; ri_d < frame.rt.count; ++ri_d) {
                const uint32_t s = frame.rt.list[ri_d];
                if (is_active_rt_slot(s) ||
                    (ps_cur != nullptr && !ps_cur->HasRt(static_cast<uint16_t>(s)))) {
                    frame.rt.list[rkeep++] = static_cast<uint16_t>(s);
                    continue;
                }
                frame.rt.contains[s] = 0u;
                if (rt_pool_[s].image != VK_NULL_HANDLE &&
                    (rt_pool_[s].layout == VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL ||
                     rt_pool_[s].layout == VK_IMAGE_LAYOUT_GENERAL ||
                     rt_pool_[s].layout == VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL)) {
                    VkImageMemoryBarrier& to_samp = rt_bars[rt_bar_cnt++];
                    to_samp = {};
                    to_samp.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                    const VkImageLayout old_l = rt_pool_[s].layout;
                    to_samp.srcAccessMask = (old_l == VK_IMAGE_LAYOUT_GENERAL)
                                                ? VK_ACCESS_SHADER_WRITE_BIT
                                                : ((old_l == VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL)
                                                       ? VK_ACCESS_TRANSFER_WRITE_BIT
                                                       : VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT);
                    to_samp.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
                    to_samp.oldLayout = old_l;
                    to_samp.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                    to_samp.image = rt_pool_[s].image;
                    to_samp.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
                    rt_src_st |= (old_l == VK_IMAGE_LAYOUT_GENERAL)
                                     ? VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
                                     : ((old_l == VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL)
                                            ? VK_PIPELINE_STAGE_TRANSFER_BIT
                                            : VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT);
                    rt_pool_[s].layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                    if (rt_bar_cnt == 16u) {
                        ctx_->CmdPipelineBarrier(primary_cb_, rt_src_st,
                                                 VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
                                                     VK_PIPELINE_STAGE_VERTEX_SHADER_BIT |
                                                     VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                                 0, 0, nullptr, 0, nullptr, rt_bar_cnt, rt_bars);
                        rt_bar_cnt = 0u;
                        rt_src_st = 0u;
                    }
                }
            }
            if (rt_bar_cnt > 0u) {
                ctx_->CmdPipelineBarrier(primary_cb_, rt_src_st,
                                         VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
                                             VK_PIPELINE_STAGE_VERTEX_SHADER_BIT |
                                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                         0, 0, nullptr, 0, nullptr, rt_bar_cnt, rt_bars);
            }
            frame.rt.count = rkeep;
        }
        auto initialize_volume = [&](VolSlot& vl) {
            if (vl.layout == VK_IMAGE_LAYOUT_UNDEFINED && ctx_->CmdClearColorImage != nullptr) {
                const VkImageSubresourceRange vrng = vl.FullRange();
                VkImageMemoryBarrier to_clr{};
                to_clr.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                to_clr.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                to_clr.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
                to_clr.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                to_clr.image = vl.image;
                to_clr.subresourceRange = vrng;
                ctx_->CmdPipelineBarrier(primary_cb_, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                                         VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &to_clr);
                VkClearColorValue cv{};
                ctx_->CmdClearColorImage(primary_cb_, vl.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &cv, 1, &vrng);
                vl.layout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            }
        };
        const uint32_t self_split_draw =
            (p < pass_first_self_sample_draw_.size()) ? pass_first_self_sample_draw_[p] : UINT32_MAX;
        bool has_self_split_boundary = false;
        if (self_split_draw > pass.first_draw && self_split_draw < pass.first_draw + pass.draw_count &&
            pass_chunk_len_[p] >= 2u) {
            const uint32_t c0_chk = pass_chunk_first_[p];
            for (uint32_t ci = c0_chk + 1u; ci < c0_chk + pass_chunk_len_[p]; ++ci) {
                if (pass_chunks_[ci].first_draw == self_split_draw) {
                    has_self_split_boundary = true;
                    break;
                }
            }
        }
        const bool mid_pass_self_rt =
            has_self_split_boundary &&
            (pass.self_sample_rt || pass.self_sample_rt_mask != 0u) && ctx_->CmdCopyImage != nullptr;
        auto copy_self_sample_rts = [&](bool mid_pass) {
            const uint8_t eff_mask = static_cast<uint8_t>(pass.self_sample_rt_mask | (pass.self_sample_rt ? 1u : 0u));
            for (uint32_t rti = 0u; rti < att_cnt && rti < 8u; ++rti) {
                if ((eff_mask & (1u << rti)) == 0u) continue;
                const int src_s = slots[rti];
                const int vs = vol_slots[rti];
                if (vs < 0 && (src_s < 0 || static_cast<uint32_t>(src_s) >= kMaxRtSlots ||
                               rt_pool_[src_s].image == VK_NULL_HANDLE)) continue;
                const uint16_t raw_sc = (pass.self_scratch_slots[rti] != 0u)
                                            ? pass.self_scratch_slots[rti]
                                            : pass.self_scratch_slot;
                const uint32_t scratch = (raw_sc >= kMaxRtSlots - 11u && raw_sc <= kMaxRtSlots - 2u)
                                             ? raw_sc
                                             : (kMaxRtSlots - 2u);
                if (rt_pool_[scratch].image == VK_NULL_HANDLE) continue;
                auto& dst = rt_pool_[scratch];
                auto* vol = vs >= 0 ? &vol_pool_[vs] : nullptr;
                if (vol) initialize_volume(*vol);
                const auto image = vol ? vol->image : rt_pool_[src_s].image;
                auto& layout = vol ? vol->layout : rt_pool_[src_s].layout;
                const auto range = vol ? vol->FullRange()
                                       : VkImageSubresourceRange{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
                const auto ic = feedback_slice(vol ? vol->width : rt_pool_[src_s].width,
                                               vol ? vol->height : rt_pool_[src_s].height,
                                               vol_mips[rti], vol_layers[rti], vol && vol->tex_type == 2u,
                                               dst.width, dst.height);
                VkImageMemoryBarrier cb_in[2]{};
                cb_in[0].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                cb_in[0].srcAccessMask = layout == VK_IMAGE_LAYOUT_UNDEFINED
                    ? VkAccessFlags{0}
                    : (mid_pass
                           ? VkAccessFlags{VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_COLOR_ATTACHMENT_READ_BIT}
                           : VkAccessFlags{VK_ACCESS_MEMORY_WRITE_BIT | VK_ACCESS_MEMORY_READ_BIT});
                cb_in[0].dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
                cb_in[0].oldLayout = layout;
                cb_in[0].newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
                cb_in[0].image = image;
                cb_in[0].subresourceRange = range;
                cb_in[1].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                cb_in[1].srcAccessMask = (dst.layout == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL)
                                             ? static_cast<VkAccessFlags>(VK_ACCESS_SHADER_READ_BIT) : 0u;
                cb_in[1].dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                cb_in[1].oldLayout = dst.layout;
                cb_in[1].newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                cb_in[1].image = dst.image;
                cb_in[1].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
                ctx_->CmdPipelineBarrier(primary_cb_,
                                         mid_pass ? (VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT |
                                                     VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT |
                                                     VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
                                                     VK_PIPELINE_STAGE_VERTEX_SHADER_BIT |
                                                     VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT)
                                                  : VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                         VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 2, cb_in);
                ctx_->CmdCopyImage(primary_cb_, image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                   dst.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &ic);
                VkImageMemoryBarrier cb_out[2]{};
                cb_out[0].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                cb_out[0].srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
                cb_out[0].dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_COLOR_ATTACHMENT_READ_BIT;
                cb_out[0].oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
                cb_out[0].newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
                cb_out[0].image = image;
                cb_out[0].subresourceRange = range;
                cb_out[1].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                cb_out[1].srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                cb_out[1].dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
                cb_out[1].oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                cb_out[1].newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                cb_out[1].image = dst.image;
                cb_out[1].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
                ctx_->CmdPipelineBarrier(primary_cb_, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                         mid_pass ? (VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT |
                                                     VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
                                                     VK_PIPELINE_STAGE_VERTEX_SHADER_BIT)
                                                  : (VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT |
                                                     VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT),
                                         0, 0, nullptr, 0, nullptr, 2, cb_out);
                layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
                if (vol) frame.vol.Mark(static_cast<uint32_t>(vs));
                else frame.rt.Mark(static_cast<uint32_t>(src_s));
                dst.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            }
        };
        if (!mid_pass_self_rt && (pass.self_sample_rt || pass.self_sample_rt_mask != 0u) &&
            ctx_->CmdCopyImage != nullptr) {
            copy_self_sample_rts(false);
        }
        VkRenderingAttachmentInfo atts[8]{};
        uint32_t mip_feedback_mask = 0;
        uint32_t max_w = kMaxRtDimW;
        uint32_t max_h = kMaxRtDimH;
        bool any_color_bound = false;
        uint32_t ri_layer_count = 1u;
        for (uint32_t r = 0; r < att_cnt; ++r) {
            const int vs = vol_slots[r];
            if (vs >= 0) {
                auto& vl = vol_pool_[vs];
                vl.last_used_frame = gpu_submit_seq_ + 1ull;
                initialize_volume(vl);
                const uint32_t scratch = mip_targets_[p][r];
                if (scratch) {
                    CopyFeedbackMip(vl, vol_mips[r], rt_pool_[kMaxRtSlots + scratch - 1], false, vol_layers[r]);
                    mip_feedback_mask |= 1u << r;
                } else if (vl.layout != VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL) {
                    VkImageMemoryBarrier to_att{};
                    to_att.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                    to_att.srcAccessMask = (vl.layout == VK_IMAGE_LAYOUT_GENERAL)
                                               ? static_cast<VkAccessFlags>(VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT)
                                               : ((vl.layout == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL)
                                                      ? static_cast<VkAccessFlags>(VK_ACCESS_SHADER_READ_BIT)
                                                      : ((vl.layout == VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL)
                                                             ? static_cast<VkAccessFlags>(VK_ACCESS_TRANSFER_WRITE_BIT) : 0u));
                    to_att.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
                    to_att.oldLayout = vl.layout;
                    to_att.newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
                    to_att.image = vl.image;
                    to_att.subresourceRange = vl.FullRange();
                    ctx_->CmdPipelineBarrier(primary_cb_,
                                             (vl.layout == VK_IMAGE_LAYOUT_GENERAL)
                                                 ? VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
                                                 : ((vl.layout == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL)
                                                        ? (VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
                                                           VK_PIPELINE_STAGE_VERTEX_SHADER_BIT |
                                                           VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT)
                                                        : ((vl.layout == VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL)
                                                               ? VK_PIPELINE_STAGE_TRANSFER_BIT
                                                               : VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT)),
                                             VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, 0,
                                             0, nullptr, 0, nullptr, 1, &to_att);
                    vl.layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
                    frame.vol.Mark(static_cast<uint32_t>(vs));
                } else {
                    VkImageMemoryBarrier to_att{};
                    to_att.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                    to_att.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
                    to_att.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
                    to_att.oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
                    to_att.newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
                    to_att.image = vl.image;
                    to_att.subresourceRange = vl.FullRange();
                    ctx_->CmdPipelineBarrier(primary_cb_, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                                             VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, 0,
                                             0, nullptr, 0, nullptr, 1, &to_att);
                    frame.vol.Mark(static_cast<uint32_t>(vs));
                }
                const uint32_t lyr = vol_layers[r];
                const uint32_t mip = vol_mips[r];
                const uint16_t lbit = static_cast<uint16_t>(1u << (lyr & 15u));
                const bool want_clr = (r == 0) ? pass.clear_on_load : ((pass.rt_clear_mask & (1u << r)) != 0);
                uint32_t written_layers = 1u;
                atts[r].sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
                if (scratch) {
                    atts[r].imageView = rt_pool_[kMaxRtSlots + scratch - 1].view;
                } else if (vol_is_layered[r] && vl.layered_view != VK_NULL_HANDLE) {
                    if (vl.tex_type == 8u && vl.array_layers == 12u && lyr == 6u &&
                        mip < 8u && vl.mip_views_hi[mip] != VK_NULL_HANDLE) {
                        atts[r].imageView = vl.mip_views_hi[mip];
                    } else if ((vl.tex_type == 3u || vl.tex_type == 8u || vl.tex_type == 5u) &&
                               mip < 8u && vl.mip_views[mip] != VK_NULL_HANDLE) {
                        atts[r].imageView = vl.mip_views[mip];
                    } else {
                        atts[r].imageView = vl.layered_view;
                    }
                    const uint32_t total_layers = (vl.tex_type == 2u) ? vl.depth : vl.array_layers;
                    const uint32_t want_layers = (pass.rt_depth >= 2u && pass.rt_depth <= total_layers)
                                                     ? pass.rt_depth : total_layers;
                    written_layers = want_layers;
                    if (want_layers > ri_layer_count) ri_layer_count = want_layers;
                } else {
                    if ((vl.tex_type == 8u || vl.tex_type == 3u || vl.tex_type == 5u) && lyr < 24u && mip < 8u &&
                        vl.cube_face_mip_views[lyr][mip] != VK_NULL_HANDLE) {
                        atts[r].imageView = vl.cube_face_mip_views[lyr][mip];
                    } else if ((vl.tex_type == 1u || vl.tex_type == 7u) && mip < 8u &&
                               vl.mip_views[mip] != VK_NULL_HANDLE) {
                        atts[r].imageView = vl.mip_views[mip];
                    } else if (vl.tex_type == 5u && (lyr >= 64u || mip > 0u)) {
                        const CachedTexture* sv = GetOrCreateVolSubSliceView(vl, lyr, mip, 1u, false);
                        atts[r].imageView = (sv != nullptr) ? sv->view : vl.layer_views[0];
                    } else {
                        atts[r].imageView = vl.layer_views[lyr];
                    }
                }
                atts[r].imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
                atts[r].loadOp = want_clr ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_LOAD;
                atts[r].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
                std::memcpy(atts[r].clearValue.color.float32,
                            ((pass.rt_clear_mask & (1u << r)) != 0u) ? pass.rt_clear_colors[r] : pass.clear_color,
                            sizeof(pass.clear_color));
                vl.layer_used_mask |= lbit;
                if (mip < 8u && mip < vl.mip_levels) {
#ifndef MARIACHII_PUBLIC_BUILD
                    if ((vl.tex_type == 3u || vl.tex_type == 8u) && vl.width == 256u && mip >= 2u) {
                        static uint32_t s_cube_rp_log = 0u;
                        if (s_cube_rp_log < 64u) {
                            ++s_cube_rp_log;
                            platform::Log("cube_wr: [BEGIN_RP] slot=%d va=0x%llx tt=%u w=%u lyr=%u cnt=%u mip=%u layered=%u pass=%u",
                                          vs, static_cast<unsigned long long>(vl.gpu_va), vl.tex_type,
                                          vl.width, lyr, written_layers, mip, vol_is_layered[r] ? 1u : 0u, pass.pass_index);
                        }
                    }
#endif
                    if (vol_is_layered[r]) {
                        vl.MarkLayerRangeMipWritten(lyr, written_layers, mip);
                    } else {
                        vl.MarkLayerMipWritten(lyr, mip);
                    }
                    vl.last_write_frame = gpu_submit_seq_ + 1ull;
                }
                const uint32_t mw = (vl.width >> mip) > 0u ? (vl.width >> mip) : 1u;
                const uint32_t mh = (vl.height >> mip) > 0u ? (vl.height >> mip) : 1u;
                if (mw < max_w) max_w = mw;
                if (mh < max_h) max_h = mh;
                any_color_bound = true;
                continue;
            }
            const int rs = slots[r];
            if (rs == -2) {
                atts[r].sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
                atts[r].imageView = VK_NULL_HANDLE;
                atts[r].imageLayout = VK_IMAGE_LAYOUT_UNDEFINED;
                atts[r].loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
                atts[r].storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
                continue;
            }
            const bool never_rendered = (rs >= 0) && !rt_pool_[rs].ever_rendered;
            const uint64_t rva = (r == 0 && pass.rt_vas[0] == 0) ? pass.rt_va : pass.rt_vas[r];
            const bool want_clr = (r == 0) ? pass.clear_on_load : ((pass.rt_clear_mask & (1u << r)) != 0);
            const auto& pflag = pass_scan_flags[p];
            const bool is_color_ro_rt =
                (rs >= 0 && !want_clr && !never_rendered && pass.clear_rect_count == 0u &&
                 pass.draw_count > 0u && !pass.self_sample_rt &&
                 ((pass.self_sample_rt_mask & (1u << r)) == 0u) &&
                 ((pflag.color_write_mask_or >> (r * 4u)) & 0xFu) == 0u);
            if (rs >= 0) {
                const VkImageLayout old_l = rt_pool_[rs].layout;
                if (!(is_color_ro_rt && old_l == VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL)) {
                    VkImageMemoryBarrier to_att{};
                    to_att.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                    VkPipelineStageFlags src_st = VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
                    if (old_l == VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL) {
                        to_att.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
                        src_st = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
                    } else if (old_l == VK_IMAGE_LAYOUT_GENERAL) {
                        to_att.srcAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
                        src_st = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
                    } else if (old_l == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL) {
                        to_att.srcAccessMask = VK_ACCESS_SHADER_READ_BIT;
                        src_st = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_VERTEX_SHADER_BIT |
                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
                    } else if (old_l == VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL ||
                               old_l == VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL) {
                        to_att.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
                        src_st = VK_PIPELINE_STAGE_TRANSFER_BIT;
                    }
                    to_att.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
                    to_att.oldLayout = old_l;
                    to_att.newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
                    to_att.image = rt_pool_[rs].image;
                    to_att.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
                    ctx_->CmdPipelineBarrier(primary_cb_, src_st, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, 0,
                                             0, nullptr, 0, nullptr, 1, &to_att);
                    rt_pool_[rs].layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
                    frame.rt.Mark(static_cast<uint32_t>(rs));
                }
            }
            atts[r].sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
            if (rs >= 0) {
                atts[r].imageView = (rt_pool_[rs].is_srgb && ((pass.rt_srgb_mask & (1u << r)) == 0u) &&
                                     rt_pool_[rs].view_unorm != VK_NULL_HANDLE)
                                        ? rt_pool_[rs].view_unorm
                                        : rt_pool_[rs].view;
            } else {
                atts[r].imageView = graphics.target_view;
            }
            atts[r].imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            atts[r].loadOp = (want_clr || never_rendered) ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_LOAD;
            atts[r].storeOp = is_color_ro_rt ? VK_ATTACHMENT_STORE_OP_NONE : VK_ATTACHMENT_STORE_OP_STORE;
            if (want_clr) {
                std::memcpy(atts[r].clearValue.color.float32,
                            ((pass.rt_clear_mask & (1u << r)) != 0u) ? pass.rt_clear_colors[r] : pass.clear_color,
                            sizeof(pass.clear_color));
            } else {
                atts[r].clearValue.color.float32[0] = 0.0f;
                atts[r].clearValue.color.float32[1] = 0.0f;
                atts[r].clearValue.color.float32[2] = 0.0f;
                atts[r].clearValue.color.float32[3] = 0.0f;
            }
            if (rs >= 0) {
                if (graphics.s_dump_flag == 1 && (rva == 0x811e2a6000ull || rva == 0x811e04d000ull)) {
                    static uint32_t s_bk_logs = 0;
                    if (s_bk_logs < 8u) {
                        ++s_bk_logs;
                        uint64_t t0 = 0, t0_img = 0;
                        if (pass.draw_count > 0 && pass.first_draw < draws.size()) {
                            uint32_t bk_cnt = 0u;
                            const DrawBoundSlot* bk_db = DrawBoundsFor(pass.first_draw, &bk_cnt);
                            const auto* bk_cp = pipe_cache_.FindById(draws[pass.first_draw].pipeline_id);
                            if (bk_db && bk_cp) {
                                for (size_t bi = 0; bi < 8u && bi < bk_cnt && bi < bk_cp->bindings.size(); ++bi) {
                                    if (bk_cp->bindings[bi].type != 2u) continue;
                                    if (auto* ct = reinterpret_cast<const CachedTexture*>(static_cast<uintptr_t>(bk_db[bi].a))) {
                                        if (ct->gpu_va != 0) { t0 = ct->gpu_va; t0_img = reinterpret_cast<uintptr_t>(ct->image); break; }
                                    }
                                }
                            }
                        }
                        platform::Log("gpu_dbg: BK960 f%llu p[%u] dst=slot%d(0x%llx fmt=%d rt0=0x%x) src=0x%llx(img=0x%llx)",
                                      static_cast<unsigned long long>(wsi_frames_presented_), p, rs,
                                      static_cast<unsigned long long>(rva), static_cast<int>(rt_pool_[rs].vk_fmt), pass.rt0_fmt,
                                      static_cast<unsigned long long>(t0), static_cast<unsigned long long>(t0_img));
                        for (uint32_t q = 0; q < rt_pool_active_; ++q) {
                            if (rt_pool_[q].rt_va == t0 && t0 != 0) {
                                platform::Log("gpu_dbg:   BK960_CAND slot=%u img=0x%llx %ux%u fmt=%d ever=%d rframe=%llu used=%d",
                                              q, static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(rt_pool_[q].image)),
                                              rt_pool_[q].width, rt_pool_[q].height, static_cast<int>(rt_pool_[q].vk_fmt),
                                              rt_pool_[q].ever_rendered ? 1 : 0,
                                              static_cast<unsigned long long>(rt_pool_[q].last_render_frame),
                                              rt_pool_[q].used_this_frame ? 1 : 0);
                            }
                        }
                    }
                }
                rt_pool_[rs].used_this_frame = true;
                if (!is_color_ro_rt) rt_pool_[rs].MarkRendered(gpu_submit_seq_ + 1ull);
                if (rt_pool_[rs].width < max_w) max_w = rt_pool_[rs].width;
                if (rt_pool_[rs].height < max_h) max_h = rt_pool_[rs].height;
                any_color_bound = true;
            } else {
                if (kRtWidth < max_w) max_w = kRtWidth;
                if (kRtHeight < max_h) max_h = kRtHeight;
                any_color_bound = true;
            }
        }
        if (!any_color_bound) {
            max_w = (pass.width > 0u && pass.width <= kMaxRtDimW) ? pass.width : kRtWidth;
            max_h = (pass.height > 0u && pass.height <= kMaxRtDimH) ? pass.height : kRtHeight;
        }

        const auto& pf_cur = pass_scan_flags[p];
        const bool any_draw_writes_depth = pf_cur.any_draw_writes_depth;
        const bool has_equal_depth_cmp = pf_cur.has_equal_depth_cmp;
        const bool pass_tests_depth = pf_cur.tests_depth;
        const bool pass_writes_stencil = pf_cur.writes_stencil;
        const bool pass_tests_stencil = pf_cur.tests_stencil;
        bool pass_writes_depth = pass.clear_depth_on_load || !pass.HasAnyColorRt() || any_draw_writes_depth;
        bool suppress_bogus_dclr = false;
        const bool first_draw_ro_eq =
            (pass.draw_count > 0 && pass.first_draw < draws.size() &&
             (draws[pass.first_draw].draw_flags & 2u) != 0u &&
             (draws[pass.first_draw].draw_flags & 4u) == 0u &&
             (((draws[pass.first_draw].draw_flags >> 4) & 7u) == 2u));
        if (pass.clear_depth_on_load && (first_draw_ro_eq || (pass.draw_count > 0 && !any_draw_writes_depth && has_equal_depth_cmp))) {
            suppress_bogus_dclr = true;
            if (!any_draw_writes_depth) pass_writes_depth = !pass.HasAnyColorRt();
            static uint32_t s_dclr_logs = 0;
            if (s_dclr_logs < 8u) {
                ++s_dclr_logs;
                platform::Log("gpu_rec: suppressed bogus dclr on EQUAL-depth pass p=%u draws=%u any_dw=%d rt0=0x%llx zeta=0x%llx clr_z=%.2f",
                              p, pass.draw_count, any_draw_writes_depth ? 1 : 0,
                              static_cast<unsigned long long>(pass.rt_va),
                              static_cast<unsigned long long>(pass.zeta_va), pass.clear_depth);
            }
        }
        const uint32_t pzw = (pass.zeta_width >= 16u ? pass.zeta_width : pass.width) << pass.zeta_mip;
        const uint32_t pzh = (pass.zeta_height >= 16u ? pass.zeta_height : pass.height) << pass.zeta_mip;
        const VkFormat pass_dfmt = ResolvePassDepthFormat(pass);
        const uint8_t eff_msaa_pass = (pass.msaa_samples == 2u || pass.msaa_samples == 4u ||
                                       pass.msaa_samples == 8u)
                                          ? pass.msaa_samples : 1u;
        const int raw_dslot = find_depth_slot(pass.zeta_va, pzw, pzh, pass_dfmt, eff_msaa_pass);
        // If a pass has a D16_UNORM or MSAA zeta bound (so pipelines/color attachments expect that format or
        // sample count), keep raw_dslot attached in read-only layout rather than falling back to 1x D32S8 depth_view_.
        const bool keep_d16_ro = (raw_dslot >= 0 && depth_pool_[raw_dslot].image != VK_NULL_HANDLE &&
                                  depth_pool_[raw_dslot].vk_fmt == VK_FORMAT_D16_UNORM &&
                                  depth_pool_[raw_dslot].width >= max_w && depth_pool_[raw_dslot].height >= max_h);
        const bool keep_msaa_ro = (eff_msaa_pass > 1u && raw_dslot >= 0 && depth_pool_[raw_dslot].image != VK_NULL_HANDLE &&
                                   depth_pool_[raw_dslot].samples == eff_msaa_pass &&
                                   depth_pool_[raw_dslot].width >= max_w && depth_pool_[raw_dslot].height >= max_h);
        const int dslot = ((pass_writes_depth || pass_tests_depth || pass_writes_stencil || pass_tests_stencil ||
                            keep_d16_ro || keep_msaa_ro) &&
                           raw_dslot >= 0 && depth_pool_[raw_dslot].image != VK_NULL_HANDLE)
                              ? raw_dslot : -1;
        const bool depth_ro_pass = (dslot >= 0 && !pass_writes_depth && !pass_writes_stencil);
        const VkImageLayout want_dlayout = depth_ro_pass
                                               ? VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL
                                               : VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        if (frame.depth.count > 0u) {
            VkImageMemoryBarrier dbars[16]{};
            uint32_t dbar_cnt = 0u;
            uint32_t dkeep = 0u;
            for (uint32_t di_d = 0u; di_d < frame.depth.count; ++di_d) {
                const uint32_t ds = frame.depth.list[di_d];
                if (static_cast<int>(ds) == dslot ||
                    (ps_cur != nullptr && !ps_cur->HasDepth(static_cast<uint16_t>(ds)))) {
                    frame.depth.list[dkeep++] = static_cast<uint16_t>(ds);
                    continue;
                }
                frame.depth.contains[ds] = 0u;
                if (depth_pool_[ds].image != VK_NULL_HANDLE &&
                    depth_pool_[ds].layout == VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL) {
                    const VkImageAspectFlags dasp = (depth_pool_[ds].vk_fmt == VK_FORMAT_D16_UNORM)
                                                        ? VK_IMAGE_ASPECT_DEPTH_BIT
                                                        : (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT);
                    VkImageMemoryBarrier& d_to_samp = dbars[dbar_cnt++];
                    d_to_samp = {};
                    d_to_samp.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                    d_to_samp.srcAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
                    d_to_samp.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
                    d_to_samp.oldLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
                    d_to_samp.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                    d_to_samp.image = depth_pool_[ds].image;
                    d_to_samp.subresourceRange = {dasp, 0, depth_pool_[ds].mip_levels, 0, depth_pool_[ds].layers};
                    depth_pool_[ds].layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                    if (dbar_cnt == 16u) {
                        ctx_->CmdPipelineBarrier(primary_cb_, VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
                                                 VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0,
                                                 0, nullptr, 0, nullptr, dbar_cnt, dbars);
                        dbar_cnt = 0u;
                    }
                }
            }
            if (dbar_cnt > 0u) {
                ctx_->CmdPipelineBarrier(primary_cb_, VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
                                         VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0,
                                         0, nullptr, 0, nullptr, dbar_cnt, dbars);
            }
            frame.depth.count = dkeep;
        }
        if (dslot >= 0) {
            const VkImageAspectFlags dasp = (depth_pool_[dslot].vk_fmt == VK_FORMAT_D16_UNORM)
                                                ? VK_IMAGE_ASPECT_DEPTH_BIT
                                                : (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT);
            const VkImageLayout old_dl = depth_pool_[dslot].layout;
            if (old_dl != want_dlayout) {
                VkImageMemoryBarrier dbar{};
                dbar.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                dbar.srcAccessMask = (old_dl == VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
                                         ? static_cast<VkAccessFlags>(VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT)
                                         : ((old_dl == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL ||
                                             old_dl == VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL)
                                                ? static_cast<VkAccessFlags>(VK_ACCESS_SHADER_READ_BIT) : 0u);
                dbar.dstAccessMask = depth_ro_pass
                                         ? (VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_SHADER_READ_BIT)
                                         : attachment_access(true, true, true);
                dbar.oldLayout = old_dl;
                dbar.newLayout = want_dlayout;
                dbar.image = depth_pool_[dslot].image;
                dbar.subresourceRange = {dasp, 0, depth_pool_[dslot].mip_levels, 0, depth_pool_[dslot].layers};
                const VkPipelineStageFlags src_st =
                    (old_dl == VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
                        ? VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT
                        : ((old_dl == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL ||
                            old_dl == VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL)
                               ? (VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT |
                                  VK_PIPELINE_STAGE_VERTEX_SHADER_BIT)
                               : VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT);
                VkPipelineStageFlags dst_st = VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
                                              VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
                if (depth_ro_pass) dst_st |= VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
                ctx_->CmdPipelineBarrier(primary_cb_, src_st, dst_st, 0, 0, nullptr, 0, nullptr, 1, &dbar);
                depth_pool_[dslot].layout = want_dlayout;
                depth_pool_[dslot].layout_init = true;
                if (want_dlayout == VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL) {
                    frame.depth.MarkWritten(static_cast<uint32_t>(dslot));
                }
            } else if (old_dl == VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL && depth_pool_[dslot].layout_init) {
                VkImageMemoryBarrier dbar{};
                dbar.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                dbar.srcAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
                dbar.dstAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
                dbar.oldLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
                dbar.newLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
                dbar.image = depth_pool_[dslot].image;
                dbar.subresourceRange = {dasp, 0, depth_pool_[dslot].mip_levels, 0, depth_pool_[dslot].layers};
                ctx_->CmdPipelineBarrier(primary_cb_, VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
                                         VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
                                         0, 0, nullptr, 0, nullptr, 1, &dbar);
            }
        }
        const bool mid_pass_self_depth =
            has_self_split_boundary && pass.self_sample_depth && dslot >= 0 && ctx_->CmdCopyImage != nullptr;
        auto copy_self_sample_depth = [&](bool mid_pass) {
            constexpr uint32_t kScratchDepthSlot = kMaxDepthSlots - 1u;
            if (depth_pool_[kScratchDepthSlot].image != VK_NULL_HANDLE &&
                depth_pool_[kScratchDepthSlot].vk_fmt == depth_pool_[dslot].vk_fmt) {
                const VkImageAspectFlags dasp = (depth_pool_[dslot].vk_fmt == VK_FORMAT_D16_UNORM)
                                                    ? VK_IMAGE_ASPECT_DEPTH_BIT
                                                    : (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT);
                const uint32_t src_lyr = (pass.zeta_layer < depth_pool_[dslot].layers) ? pass.zeta_layer : 0u;
                const VkImageLayout target_dl = mid_pass ? depth_pool_[dslot].layout : want_dlayout;
                VkImageMemoryBarrier db_in[2]{};
                db_in[0].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                db_in[0].srcAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT;
                db_in[0].dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
                db_in[0].oldLayout = depth_pool_[dslot].layout;
                db_in[0].newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
                db_in[0].image = depth_pool_[dslot].image;
                db_in[0].subresourceRange = {dasp, 0, depth_pool_[dslot].mip_levels, 0, depth_pool_[dslot].layers};
                db_in[1].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                db_in[1].srcAccessMask = (depth_pool_[kScratchDepthSlot].layout == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL)
                                             ? static_cast<VkAccessFlags>(VK_ACCESS_SHADER_READ_BIT) : 0u;
                db_in[1].dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                db_in[1].oldLayout = depth_pool_[kScratchDepthSlot].layout;
                db_in[1].newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                db_in[1].image = depth_pool_[kScratchDepthSlot].image;
                db_in[1].subresourceRange = {dasp, 0, 1, 0, 1};
                ctx_->CmdPipelineBarrier(primary_cb_,
                                         mid_pass ? (VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT |
                                                     VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
                                                     VK_PIPELINE_STAGE_VERTEX_SHADER_BIT |
                                                     VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT)
                                                  : VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                         VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 2, db_in);
                VkImageCopy dic{};
                dic.srcSubresource = {dasp, 0, src_lyr, 1};
                dic.dstSubresource = {dasp, 0, 0, 1};
                const uint32_t cw = depth_pool_[dslot].width < depth_pool_[kScratchDepthSlot].width
                                        ? depth_pool_[dslot].width : depth_pool_[kScratchDepthSlot].width;
                const uint32_t ch = depth_pool_[dslot].height < depth_pool_[kScratchDepthSlot].height
                                        ? depth_pool_[dslot].height : depth_pool_[kScratchDepthSlot].height;
                dic.extent = {cw > 0 ? cw : 1u, ch > 0 ? ch : 1u, 1u};
                ctx_->CmdCopyImage(primary_cb_, depth_pool_[dslot].image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                   depth_pool_[kScratchDepthSlot].image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &dic);
                VkImageMemoryBarrier db_out[2]{};
                db_out[0].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                db_out[0].srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
                db_out[0].dstAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
                db_out[0].oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
                db_out[0].newLayout = target_dl;
                db_out[0].image = depth_pool_[dslot].image;
                db_out[0].subresourceRange = {dasp, 0, depth_pool_[dslot].mip_levels, 0, depth_pool_[dslot].layers};
                db_out[1].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                db_out[1].srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                db_out[1].dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
                db_out[1].oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                db_out[1].newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                db_out[1].image = depth_pool_[kScratchDepthSlot].image;
                db_out[1].subresourceRange = {dasp, 0, 1, 0, 1};
                ctx_->CmdPipelineBarrier(primary_cb_, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                         VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                                         0, 0, nullptr, 0, nullptr, 2, db_out);
                depth_pool_[dslot].layout = target_dl;
                if (target_dl == VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL) {
                    frame.depth.MarkWritten(static_cast<uint32_t>(dslot));
                }
                depth_pool_[kScratchDepthSlot].layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            }
        };
        if (!mid_pass_self_depth && pass.self_sample_depth && dslot >= 0 && ctx_->CmdCopyImage != nullptr) {
            copy_self_sample_depth(false);
        }
        const bool is_persistent_darray =
            (dslot >= 0 && (depth_pool_[dslot].layers > 8u || depth_pool_[dslot].mip_levels > 1u ||
                            (depth_pool_[dslot].vk_fmt == VK_FORMAT_D16_UNORM &&
                             depth_pool_[dslot].layer_stride > 0ull &&
                             depth_pool_[dslot].layer_views[0] == VK_NULL_HANDLE)));
        const bool depth_has_stencil = (dslot < 0 || depth_pool_[dslot].vk_fmt != VK_FORMAT_D16_UNORM);
        VkRenderingAttachmentInfo datt{};
        datt.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
        if (dslot >= 0) {
            const uint32_t layer_idx = (pass.zeta_layer < depth_pool_[dslot].layers) ? pass.zeta_layer : 0u;
            if (is_persistent_darray) {
                datt.imageView = GetDepthLayerMipView(depth_pool_[dslot], layer_idx, pass.zeta_mip);
            } else if (ri_layer_count > 1u && depth_pool_[dslot].layers >= ri_layer_count) {
                datt.imageView = (depth_pool_[dslot].att_view != VK_NULL_HANDLE)
                                     ? depth_pool_[dslot].att_view
                                     : depth_pool_[dslot].view;
            } else {
                datt.imageView = (depth_pool_[dslot].layer_views[layer_idx] != VK_NULL_HANDLE)
                                     ? depth_pool_[dslot].layer_views[layer_idx]
                                     : depth_pool_[dslot].att_view;
            }
            if (datt.imageView == VK_NULL_HANDLE) {
                datt.imageView = GetDepthLayerMipView(depth_pool_[dslot], layer_idx, pass.zeta_mip);
            }
            if (datt.imageView == VK_NULL_HANDLE) {
                datt.imageView = depth_view_;
            }
        } else {
            datt.imageView = depth_view_;
        }
        datt.imageLayout = (dslot >= 0) ? want_dlayout : VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        const uint32_t layer_idx = (dslot >= 0 && pass.zeta_layer < depth_pool_[dslot].layers)
                                       ? pass.zeta_layer : 0u;
        const uint8_t layer_bit = static_cast<uint8_t>(1u << (layer_idx & 7u));
        const bool depth_never_rendered =
            (dslot >= 0 && !is_persistent_darray)
                ? (!depth_pool_[dslot].layout_init ||
                   (depth_pool_[dslot].ever_layer_used_mask != 0u &&
                    (depth_pool_[dslot].ever_layer_used_mask & layer_bit) == 0u))
                : false;
        const bool suppress_copied_empty_dclr =
            (dslot >= 0 && pass.draw_count == 0 && pass.clear_depth_on_load &&
             ((depth_pool_[dslot].copied_base_depth && layer_idx == 0u && pass.zeta_mip == 0u) ||
              pass.zeta_layer >= depth_pool_[dslot].layers));
        datt.loadOp = (dslot >= 0 && !depth_ro_pass && !suppress_bogus_dclr && !suppress_copied_empty_dclr &&
                       (pass.clear_depth_on_load || depth_never_rendered))
                          ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_LOAD;
        datt.storeOp = (dslot >= 0 && !depth_ro_pass) ? VK_ATTACHMENT_STORE_OP_STORE : VK_ATTACHMENT_STORE_OP_NONE;
        datt.clearValue.depthStencil = {pass.clear_depth, pass.clear_stencil};
        VkRenderingAttachmentInfo satt{};
        satt.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
        satt.imageView = datt.imageView;
        satt.imageLayout = datt.imageLayout;
        satt.loadOp = (dslot >= 0 && !depth_ro_pass && (pass.clear_stencil_on_load || depth_never_rendered))
                          ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_LOAD;
        satt.storeOp = (dslot >= 0 && !depth_ro_pass) ? VK_ATTACHMENT_STORE_OP_STORE : VK_ATTACHMENT_STORE_OP_NONE;
        satt.clearValue.depthStencil = {pass.clear_depth, pass.clear_stencil};
        if (dslot >= 0) {
            if (!is_persistent_darray) {
                depth_pool_[dslot].layer_used_mask |= layer_bit;
                if (!depth_ro_pass) depth_pool_[dslot].ever_layer_used_mask |= layer_bit;
            }
            const uint32_t dmw = (depth_pool_[dslot].width >> pass.zeta_mip) > 0u ? (depth_pool_[dslot].width >> pass.zeta_mip) : 1u;
            const uint32_t dmh = (depth_pool_[dslot].height >> pass.zeta_mip) > 0u ? (depth_pool_[dslot].height >> pass.zeta_mip) : 1u;
            if (!pass.HasAnyColorRt()) {
                if (dmw > max_w) max_w = dmw;
                if (dmh > max_h) max_h = dmh;
            } else {
                if (dmw < max_w) max_w = dmw;
                if (dmh < max_h) max_h = dmh;
            }
        }

        // Dispatch Switch 2 Compute-Mesh Emulation (Task -> Dist -> Mesh) BEFORE vkCmdBeginRendering!
        // Descriptors for all mesh-emul draws are written in parallel by the 4 Stage-2 workers in RecordPassDraws.
        if (pass.has_mesh_draws && graphics.any_mesh_frame && draw_res != nullptr && !mesh_allocs_.empty() &&
            pass.width >= 1u && pass.height >= 1u) {
            RecordMeshPass(frame, p, pass, any_mesh_pass_emitted);
        }

        // Validate GPU-produced index ranges before the pass reads its indirect arguments.
        if (p < pass_ind_job_count_.size() && pass_ind_job_count_[p] > 0u &&
            ind_clamp_pipe_ != VK_NULL_HANDLE && ctx_->CmdPushConstants != nullptr) {
            // Invalidate RDNA2 Compute L0/L1 caches against prior compute culling / DMA transfer writes
            // into ssbo_pool_ (whose earlier barriers targeted DRAW_INDIRECT_BIT rather than COMPUTE_SHADER_BIT).
            VkMemoryBarrier pre_imb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                                    VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                                    VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT};
            ctx_->CmdPipelineBarrier(primary_cb_,
                                     VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT |
                                         VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT,
                                     VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                     0, 1, &pre_imb, 0, nullptr, 0, nullptr);
            const size_t ind_slot_base = static_cast<size_t>(cur_slot_) * kIndClampSlotBytes;
            const uint64_t slot_va = ind_clamp_buf_.GpuBase() + ind_slot_base;
            const uint32_t job_cnt = pass_ind_job_count_[p];
            const IndClampPushConsts ipc{
                slot_va + kIndClampJobsBase + static_cast<uint64_t>(pass_ind_job_first_[p]) * sizeof(IndClampJob),
                slot_va + kIndClampOutBase,
                slot_va,
                job_cnt,
                (ctx_->props.limits.maxComputeWorkGroupCount[0] < 65535u)
                    ? ctx_->props.limits.maxComputeWorkGroupCount[0] : 65535u,
                (ctx_->props.limits.maxComputeWorkGroupCount[1] < 65535u)
                    ? ctx_->props.limits.maxComputeWorkGroupCount[1] : 65535u,
                (ctx_->props.limits.maxComputeWorkGroupCount[2] < 65535u)
                    ? ctx_->props.limits.maxComputeWorkGroupCount[2] : 65535u,
            };
            ctx_->CmdBindPipeline(primary_cb_, VK_PIPELINE_BIND_POINT_COMPUTE, ind_clamp_pipe_);
            ctx_->CmdPushConstants(primary_cb_, ind_clamp_layout_, VK_SHADER_STAGE_COMPUTE_BIT,
                                   0u, sizeof(ipc), &ipc);
            ctx_->CmdDispatch(primary_cb_, (job_cnt + 63u) / 64u, 1u, 1u);
            VkMemoryBarrier imb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                                VK_ACCESS_SHADER_WRITE_BIT,
                                VK_ACCESS_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_SHADER_READ_BIT |
                                    VK_ACCESS_SHADER_WRITE_BIT};
            ctx_->CmdPipelineBarrier(primary_cb_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                     VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT |
                                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                     0, 1, &imb, 0, nullptr, 0, nullptr);
        }

        const bool depth_only =
            (dslot >= 0) &&
            (!pass.HasAnyColorRt() ||
             (pass.draw_count == 0 && pass.clear_depth_on_load &&
              (max_w < ((depth_pool_[dslot].width >> pass.zeta_mip) > 0u ? (depth_pool_[dslot].width >> pass.zeta_mip) : 1u) ||
               max_h < ((depth_pool_[dslot].height >> pass.zeta_mip) > 0u ? (depth_pool_[dslot].height >> pass.zeta_mip) : 1u))));
        if (depth_only) {
            max_w = (depth_pool_[dslot].width >> pass.zeta_mip) > 0u ? (depth_pool_[dslot].width >> pass.zeta_mip) : 1u;
            max_h = (depth_pool_[dslot].height >> pass.zeta_mip) > 0u ? (depth_pool_[dslot].height >> pass.zeta_mip) : 1u;
        }
        const bool full_clear = (pass.draw_count == 0) && (pass.clear_on_load || pass.clear_depth_on_load || pass.rt_clear_mask != 0);
        const uint32_t ra_w = (!full_clear && pass.width > 0 && pass.width <= max_w) ? pass.width : max_w;
        const uint32_t ra_h = (!full_clear && pass.height > 0 && pass.height <= max_h) ? pass.height : max_h;
        VkRenderingInfo ri{};
        ri.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
        ri.flags = VK_RENDERING_CONTENTS_SECONDARY_COMMAND_BUFFERS_BIT;
        ri.renderArea = {{0, 0}, {ra_w, ra_h}};
        ri.layerCount = ri_layer_count;
        ri.colorAttachmentCount = depth_only ? 0u : att_cnt;
        ri.pColorAttachments = depth_only ? nullptr : atts;
        const bool depth_bound = pass_dfmt != VK_FORMAT_UNDEFINED &&
                                 (ri_layer_count == 1u || (dslot >= 0 && depth_pool_[dslot].layers >= ri_layer_count)) &&
                                 (eff_msaa_pass == 1u || (dslot >= 0 && depth_pool_[dslot].samples == eff_msaa_pass));
        ri.pDepthAttachment = depth_bound ? &datt : nullptr;
        ri.pStencilAttachment = (ri.pDepthAttachment != nullptr && depth_has_stencil) ? &satt : nullptr;
#ifdef MARIACHII_HOST_BUILD
        if (test_inline_resolve_.pass_index == p &&
            test_inline_resolve_.resolve_view != VK_NULL_HANDLE &&
            test_inline_resolve_.resolve_mode != VK_RESOLVE_MODE_NONE &&
            !depth_only && att_cnt > 0u) {
            atts[0].resolveMode = test_inline_resolve_.resolve_mode;
            atts[0].resolveImageView = test_inline_resolve_.resolve_view;
            atts[0].resolveImageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            if (test_inline_resolve_.store_op_override != VK_ATTACHMENT_STORE_OP_MAX_ENUM) {
                atts[0].storeOp = test_inline_resolve_.store_op_override;
            }
        }
#endif

        if (graphics.is_bruneton_frame && p >= 33u && p <= 56u) {
            const uint64_t vs0 = (pass.draw_count > 0 && pass.first_draw < draws.size()) ? draws[pass.first_draw].vs_gpu_va : 0ull;
            const uint64_t fs0 = (pass.draw_count > 0 && pass.first_draw < draws.size()) ? draws[pass.first_draw].fs_gpu_va : 0ull;
            const uint32_t pid0 = (pass.draw_count > 0 && pass.first_draw < draws.size()) ? draws[pass.first_draw].pipeline_id : 0u;
            const uint32_t flg0 = (pass.draw_count > 0 && pass.first_draw < draws.size()) ? draws[pass.first_draw].draw_flags : 0u;
            const DrawResources* dr0 = (pass.draw_count > 0 && draw_res && pass.first_draw < draw_res->size()) ? &(*draw_res)[pass.first_draw] : nullptr;
            const DrawRenderState* st0 = dr0 ? &dr0->State() : nullptr;
            platform::Log("gpu_dbg: F118 p[%u] rt=0x%llx %ux%u rcnt=%u draws=%u vs=0x%llx fs=0x%llx pid=%u flg=0x%x bl=0x%x vs0=%d/%d lyr0=%u/%u s0=%d ds=%d vp=(%.0f,%.0f,%.0f,%.0f,%d)",
                          p, static_cast<unsigned long long>((pass.rt_vas[0] != 0) ? pass.rt_vas[0] : pass.rt_va),
                          pass.width, pass.height, att_cnt, pass.draw_count,
                          static_cast<unsigned long long>(vs0), static_cast<unsigned long long>(fs0),
                          pid0, flg0, st0 ? st0->rt_blend[0] : 0u,
                          vol_slots[0], att_cnt > 1u ? vol_slots[1] : -1,
                          vol_layers[0], att_cnt > 1u ? vol_layers[1] : 0u, slots[0], dslot,
                          st0 ? st0->vp_x : 0.0f, st0 ? st0->vp_y : 0.0f, st0 ? st0->vp_w : 0.0f, st0 ? st0->vp_h : 0.0f,
                          (st0 && st0->has_viewport) ? 1 : 0);
            if (dr0 && pid0 != 0 && (p == 35u || p == 36u || p == 37u || p == 53u)) {
                const auto* cp0 = pipe_cache_.FindById(pid0);
                if (cp0) {
                    const auto& d0 = draws[pass.first_draw];
                    platform::Log("gpu_dbg:   F118 p[%u] verts=%u inst=%u topo=%u vbm=0x%x vstrides=(%u,%u)",
                                  p, d0.vertex_count, d0.instance_count, d0.topology,
                                  dr0->vb_valid_mask, st0->vb_stride[0], st0->vb_stride[1]);
                    for (size_t bi = 0; bi < cp0->bindings.size() && bi < 12u; ++bi) {
                        if (cp0->bindings[bi].type == 0u && (p == 35u || p == 36u || p == 37u || p == 53u)) {
                            const uint32_t st_i = shader::StageMaskToCbufStage(cp0->bindings[bi].stage_mask);
                            const uint32_t cb_i = cp0->bindings[bi].cbuf_index;
                            const uint64_t uva = (cb_i < 18u) ? dr0->CbufGpuVa(st_i, cb_i) : 0ull;
                            if (uva >= ubo_ring_.GpuBase() && uva + 32u <= ubo_ring_.GpuBase() + ubo_ring_.Capacity()) {
                                const float* fp = reinterpret_cast<const float*>(ubo_ring_.MappedBase() + (uva - ubo_ring_.GpuBase()));
                                const uint32_t sz_b = dr0->CbufSize(st_i, cb_i);
                                platform::Log("gpu_dbg:   F118 p[%u] UBO st=%u cb=%u gva=0x%llx (sz=%u): [0..7]=(%.4f,%.4f,%.4f,%.4f | %.4f,%.4f,%.4f,%.4f)",
                                              p, st_i, cb_i, static_cast<unsigned long long>(dr0->GuestCbufVa(st_i, cb_i)), sz_b,
                                              fp[0], fp[1], fp[2], fp[3], fp[4], fp[5], fp[6], fp[7]);
                                if (sz_b >= 64u && uva + 64u <= ubo_ring_.GpuBase() + ubo_ring_.Capacity()) {
                                    platform::Log("gpu_dbg:   F118 p[%u] UBO st=%u cb=%u [8..15]=(%.4f,%.4f,%.4f,%.4f | %.4f,%.4f,%.4f,%.4f)",
                                                  p, st_i, cb_i, fp[8], fp[9], fp[10], fp[11], fp[12], fp[13], fp[14], fp[15]);
                                }
                                if (sz_b >= 160u && uva + 160u <= ubo_ring_.GpuBase() + ubo_ring_.Capacity()) {
                                    platform::Log("gpu_dbg:   F118 p[%u] UBO st=%u cb=%u [16..23]=(%.4f,%.4f,%.4f,%.4f | %.4f,%.4f,%.4f,%.4f) [24..35]=(%.4f,%.4f,%.4f,%.4f | %.4f,%.4f,%.4f,%.4f | %.4f,%.4f,%.4f,%.4f)",
                                                  p, st_i, cb_i, fp[16], fp[17], fp[18], fp[19], fp[20], fp[21], fp[22], fp[23],
                                                  fp[24], fp[25], fp[26], fp[27], fp[28], fp[29], fp[30], fp[31],
                                                  fp[32], fp[33], fp[34], fp[35]);
                                }
                            } else {
                                platform::Log("gpu_dbg:   F118 p[%u] UBO st=%u cb=%u MISSING uva=0x%llx gva=0x%llx vmask=0x%x",
                                              p, st_i, cb_i, static_cast<unsigned long long>(uva),
                                              static_cast<unsigned long long>(cb_i < 18u ? dr0->GuestCbufVa(st_i, cb_i) : 0ull),
                                              dr0->CbufValidMask(st_i));
                            }
                            continue;
                        }
                        if (cp0->bindings[bi].type != 2u) continue;
                        uint32_t f118_cnt = 0u;
                        const DrawBoundSlot* f118_db = DrawBoundsFor(pass.first_draw, &f118_cnt);
                        const auto* t = (f118_db && bi < f118_cnt)
                                            ? reinterpret_cast<const CachedTexture*>(static_cast<uintptr_t>(f118_db[bi].a))
                                            : nullptr;
                        platform::Log("gpu_dbg:   F118 p[%u] b[%zu] st=%u cb=%u off=0x%x tex=0x%llx(%ux%u,view=0x%llx,fb=%d)",
                                      p, bi, cp0->bindings[bi].stage_mask, cp0->bindings[bi].cbuf_index, cp0->bindings[bi].cbuf_offset,
                                      t ? static_cast<unsigned long long>(t->gpu_va) : 0ull,
                                      t ? t->width : 0u, t ? t->height : 0u,
                                      t ? static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(t->view)) : 0ull,
                                      (t == nullptr || t == fallback_tex_ || t->view == VK_NULL_HANDLE) ? 1 : 0);
                    }
                }
            }
        }
        if (graphics.do_pass_probes && (p == 70u || p == 72u || p == 73u || p == 78u || p == 89u || p == 93u || p == 29u || p == 49u)) {
            const uint32_t dw0 = (dslot >= 0) ? depth_pool_[dslot].width : 0u;
            const uint32_t dh0 = (dslot >= 0) ? depth_pool_[dslot].height : 0u;
            const uint32_t flg0 = (pass.draw_count > 0 && pass.first_draw < draws.size()) ? draws[pass.first_draw].draw_flags : 0u;
            platform::Log("gpu_dbg: RA f%llu p[%u] att=%u ra=%ux%u pass=%ux%u max=%ux%u s0=%d(%ux%u) s1=%d(%ux%u) ds=%d(%ux%u,ro=%d,lo=%d) flg0=0x%x",
                          static_cast<unsigned long long>(wsi_frames_presented_ + 1ull), p, att_cnt,
                          ra_w, ra_h, pass.width, pass.height, max_w, max_h,
                          slots[0], (slots[0] >= 0 ? rt_pool_[slots[0]].width : 0u), (slots[0] >= 0 ? rt_pool_[slots[0]].height : 0u),
                          (att_cnt > 1u ? slots[1] : -1), (att_cnt > 1u && slots[1] >= 0 ? rt_pool_[slots[1]].width : 0u),
                          (att_cnt > 1u && slots[1] >= 0 ? rt_pool_[slots[1]].height : 0u),
                          dslot, dw0, dh0, depth_ro_pass ? 1 : 0, static_cast<int>(datt.loadOp), flg0);
        }
        const bool prof_rp = do_gpu_prof && (gpu_prof_next_q + 2u <= kGpuProfileQueryCap);
        uint16_t rp_q0 = 0, rp_q1 = 0;
        if (prof_rp) {
            rp_q0 = static_cast<uint16_t>(gpu_prof_next_q++);
            rp_q1 = static_cast<uint16_t>(gpu_prof_next_q++);
            ctx_->CmdWriteTimestamp(primary_cb_, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, query_pool_, rp_q0);
        }
        bool ran_inline_clear = false;
        if (pass.clear_rect_count > 0u && ctx_->CmdClearAttachments != nullptr) {
            VkRenderingInfo ri_clr = ri;
            ri_clr.flags = 0; // Inline primary-CB rendering scope for vkCmdClearAttachments
            VkRenderingAttachmentInfo clr_atts[8]{};
            VkRenderingAttachmentInfo clr_datt = datt;
            VkRenderingAttachmentInfo clr_satt = satt;
            if (pass_chunk_len_[p] > 0u || pass_inline_primary_[p] != 0u) {
                for (uint32_t ai = 0u; ai < att_cnt; ++ai) {
                    clr_atts[ai] = atts[ai];
                    if (clr_atts[ai].resolveMode != VK_RESOLVE_MODE_NONE) {
                        clr_atts[ai].resolveMode = VK_RESOLVE_MODE_NONE;
                        clr_atts[ai].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
                    }
                }
                if (clr_datt.resolveMode != VK_RESOLVE_MODE_NONE) {
                    clr_datt.resolveMode = VK_RESOLVE_MODE_NONE;
                    clr_datt.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
                }
                if (clr_satt.resolveMode != VK_RESOLVE_MODE_NONE) {
                    clr_satt.resolveMode = VK_RESOLVE_MODE_NONE;
                    clr_satt.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
                }
                if (ri_clr.pColorAttachments != nullptr) ri_clr.pColorAttachments = clr_atts;
                if (ri_clr.pDepthAttachment != nullptr) ri_clr.pDepthAttachment = &clr_datt;
                if (ri_clr.pStencilAttachment != nullptr) ri_clr.pStencilAttachment = &clr_satt;
            }
            ctx_->CmdBeginRendering(primary_cb_, &ri_clr);
            for (uint8_t cri = 0u; cri < pass.clear_rect_count && cri < 8u; ++cri) {
                const auto& cr = pass.clear_rects[cri];
                const uint32_t x0 = cr.x0 < ra_w ? cr.x0 : ra_w;
                const uint32_t y0 = cr.y0 < ra_h ? cr.y0 : ra_h;
                const uint32_t x1 = cr.x1 < ra_w ? cr.x1 : ra_w;
                const uint32_t y1 = cr.y1 < ra_h ? cr.y1 : ra_h;
                if (x1 <= x0 || y1 <= y0) continue;
                VkClearAttachment catts[2]{};
                uint32_t catt_cnt = 0u;
                if ((cr.aspect_mask & 1u) != 0u && !depth_only && cr.rt_index < att_cnt &&
                    atts[cr.rt_index].imageView != VK_NULL_HANDLE) {
                    catts[catt_cnt].aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
                    catts[catt_cnt].colorAttachment = cr.rt_index;
                    std::memcpy(catts[catt_cnt].clearValue.color.float32, cr.color, sizeof(cr.color));
                    ++catt_cnt;
                }
                VkImageAspectFlags dz_asp = 0u;
                if ((cr.aspect_mask & 2u) != 0u && ri_clr.pDepthAttachment != nullptr) dz_asp |= VK_IMAGE_ASPECT_DEPTH_BIT;
                if ((cr.aspect_mask & 4u) != 0u && ri_clr.pStencilAttachment != nullptr) dz_asp |= VK_IMAGE_ASPECT_STENCIL_BIT;
                if (dz_asp != 0u) {
                    catts[catt_cnt].aspectMask = dz_asp;
                    catts[catt_cnt].clearValue.depthStencil = {cr.depth, cr.stencil};
                    ++catt_cnt;
                }
                if (catt_cnt > 0u) {
                    VkClearRect crect{};
                    crect.rect = {{static_cast<int32_t>(x0), static_cast<int32_t>(y0)}, {x1 - x0, y1 - y0}};
                    crect.baseArrayLayer = (cr.base_layer < ri_clr.layerCount) ? cr.base_layer : 0u;
                    crect.layerCount = 1u;
                    ctx_->CmdClearAttachments(primary_cb_, catt_cnt, catts, 1u, &crect);
                }
            }
            ctx_->CmdEndRendering(primary_cb_);
            ran_inline_clear = true;
            for (uint32_t ai = 0u; ai < att_cnt; ++ai) atts[ai].loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
            datt.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
            satt.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
            if (pass_chunk_len_[p] > 0u || pass_inline_primary_[p] != 0u) {
                VkMemoryBarrier clr_mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                                       VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
                                           VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                                       VK_ACCESS_COLOR_ATTACHMENT_READ_BIT |
                                           VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
                                           VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
                                           VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT};
                ctx_->CmdPipelineBarrier(primary_cb_,
                                         VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT |
                                             VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
                                         VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT |
                                             VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
                                             VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
                                         0, 1, &clr_mb, 0, nullptr, 0, nullptr);
            }
        }
#ifdef MARIACHII_HOST_BUILD
        // Check the actual pool subresources before another pass can overwrite them.
        // Depth and stencil planes have different transfer footprints.
        auto capture_depth = [&](uint32_t after_draws) {
            if (frame.capture.compare_targets && dslot >= 0 && ri.pDepthAttachment && datt.imageView != depth_view_) {
                const auto& ds = depth_pool_[dslot];
                const uint32_t mip = is_persistent_darray ? pass.zeta_mip : 0u;
                const uint32_t base = ri.layerCount > 1 ? 0u : layer_idx;
                if (!ds.image || ds.samples > 1u || ds.layout == VK_IMAGE_LAYOUT_UNDEFINED || mip >= ds.mip_levels ||
                    base + ri.layerCount > ds.layers || (is_persistent_darray && ri.layerCount > 1)) {
                    all_pass_images_.push_back({});
                } else {
                    const uint32_t w = std::max(1u, ds.width >> mip);
                    const uint32_t h = std::max(1u, ds.height >> mip);
                    const VkImageAspectFlags planes = depth_has_stencil
                        ? VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT : VK_IMAGE_ASPECT_DEPTH_BIT;
                    VkImageMemoryBarrier barrier{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
                        VK_ACCESS_MEMORY_WRITE_BIT | VK_ACCESS_MEMORY_READ_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                        ds.layout, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
                        ds.image, {planes, mip, 1u, base, ri.layerCount}};
                    ctx_->CmdPipelineBarrier(primary_cb_, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                             0, 0, nullptr, 0, nullptr, 1, &barrier);
                    auto copy_plane = [&](uint32_t layer, VkImageAspectFlags aspect, size_t bpp) {
                        const size_t bytes = static_cast<size_t>(w) * h * bpp;
                        if (frame.capture.all_img_cursor + bytes > readback_buf_.Capacity()) {
                            all_pass_images_.push_back({});
                            return;
                        }
                        VkBufferImageCopy copy{};
                        copy.bufferOffset = frame.capture.all_img_cursor;
                        copy.imageSubresource = {aspect, mip, layer, 1u};
                        copy.imageExtent = {w, h, 1u};
                        ctx_->CmdCopyImageToBuffer(primary_cb_, ds.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                                   readback_buf_.Handle(), 1u, &copy);
                        all_pass_images_.push_back({p, 0u, w, h, ds.vk_fmt, false, pass.zeta_va, frame.capture.all_img_cursor,
                                                    bytes, aspect, layer, mip, after_draws});
                        frame.capture.all_img_cursor += (bytes + 15u) & ~size_t{15};
                    };
                    for (uint32_t l = base; l < base + ri.layerCount; ++l) {
                        copy_plane(l, VK_IMAGE_ASPECT_DEPTH_BIT, depth_has_stencil ? 4u : 2u);
                        if (!after_draws && ri.pStencilAttachment) copy_plane(l, VK_IMAGE_ASPECT_STENCIL_BIT, 1u);
                    }
                    std::swap(barrier.oldLayout, barrier.newLayout);
                    std::swap(barrier.srcAccessMask, barrier.dstAccessMask);
                    ctx_->CmdPipelineBarrier(primary_cb_, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                             0, 0, nullptr, 0, nullptr, 1, &barrier);
                }
            }
        };
#endif
        if (!ran_inline_clear || pass_chunk_len_[p] > 0u || pass_inline_primary_[p] != 0u) {
        if (pass_inline_primary_[p] != 0u) {
            VkRenderingInfo ri_inl = ri;
            ri_inl.flags &= ~VK_RENDERING_CONTENTS_SECONDARY_COMMAND_BUFFERS_BIT;
            ctx_->CmdBeginRendering(primary_cb_, &ri_inl);
            if (pass.width >= 1u && pass.height >= 1u && pass.draw_count > 0u) {
                RecordPassDraws(primary_cb_, pass, draws.data() + pass.first_draw,
                                graphics.w0_res_base ? (graphics.w0_res_base + pass.first_draw) : nullptr,
                                pass.draw_count, false, &workers_[0],
                                pass.first_draw, nullptr, 0u);
            }
            ctx_->CmdEndRendering(primary_cb_);
        } else if (pass_chunk_len_[p] == 0u) {
            ctx_->CmdBeginRendering(primary_cb_, &ri);
            ctx_->CmdEndRendering(primary_cb_);
        } else {
            // PS5 RADV AGC submissions cap each unsplittable command-stream unit at
            // RADV_PS5_SUBMIT_MAX_DW (1,048,512 DW), and radv_split_cmd_stream_if_due
            // only splits outside inherited secondary-CB dynamic rendering (due after
            // 262,144 DW, leaving ~782K DW headroom for one pass segment). Splitting
            // before exceeding 512 draws keeps every segment <= 512 draws (>= 1530 DW/draw
            // headroom on top of worst-case carry-in). Every ChunkOccSubSpan begins and
            // ends strictly within its own secondary chunk, so zero occlusion queries span
            // chunk boundaries, and inline MSAA resolves are deferred to the final segment.
            constexpr uint32_t kMaxDrawsPerRenderSeg = 512u;
            const uint32_t c0 = pass_chunk_first_[p];
            const uint32_t cl = pass_chunk_len_[p];
            uint8_t cur_chunk_ro = depth_ro_pass ? 1u : 0u;
            VkResolveModeFlagBits orig_c_res[8]{};
            VkAttachmentStoreOp orig_c_store[8]{};
            bool has_resolve_att =
                (datt.resolveMode != VK_RESOLVE_MODE_NONE || satt.resolveMode != VK_RESOLVE_MODE_NONE);
            for (uint32_t ai = 0u; ai < att_cnt; ++ai) {
                orig_c_res[ai] = atts[ai].resolveMode;
                orig_c_store[ai] = atts[ai].storeOp;
                if (orig_c_res[ai] != VK_RESOLVE_MODE_NONE) has_resolve_att = true;
            }
            const VkResolveModeFlagBits orig_d_res = datt.resolveMode;
            const VkAttachmentStoreOp orig_d_store = datt.storeOp;
            const VkResolveModeFlagBits orig_s_res = satt.resolveMode;
            const VkAttachmentStoreOp orig_s_store = satt.storeOp;
            auto apply_seg_resolve = [&](bool is_final_seg) {
                if (!has_resolve_att) return;
                for (uint32_t ai = 0u; ai < att_cnt; ++ai) {
                    if (orig_c_res[ai] == VK_RESOLVE_MODE_NONE) continue;
                    atts[ai].resolveMode = is_final_seg ? orig_c_res[ai] : VK_RESOLVE_MODE_NONE;
                    atts[ai].storeOp = is_final_seg ? orig_c_store[ai] : VK_ATTACHMENT_STORE_OP_STORE;
                }
                if (orig_d_res != VK_RESOLVE_MODE_NONE) {
                    datt.resolveMode = is_final_seg ? orig_d_res : VK_RESOLVE_MODE_NONE;
                    datt.storeOp = is_final_seg
                                       ? ((cur_chunk_ro != 0u) ? VK_ATTACHMENT_STORE_OP_NONE : orig_d_store)
                                       : VK_ATTACHMENT_STORE_OP_STORE;
                }
                if (orig_s_res != VK_RESOLVE_MODE_NONE) {
                    satt.resolveMode = is_final_seg ? orig_s_res : VK_RESOLVE_MODE_NONE;
                    satt.storeOp = is_final_seg
                                       ? ((cur_chunk_ro != 0u) ? VK_ATTACHMENT_STORE_OP_NONE : orig_s_store)
                                       : VK_ATTACHMENT_STORE_OP_STORE;
                }
            };
            auto set_load_ops_load = [&]() {
                for (uint32_t ai = 0u; ai < att_cnt; ++ai) atts[ai].loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
                datt.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
                satt.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
            };
            const LargePassSplitConfig split_cfg{
                kMaxDrawsPerRenderSeg,
                self_split_draw,
                (mid_pass_self_rt || mid_pass_self_depth),
                dslot >= 0,
                depth_ro_pass,
            };
            uint32_t last_seg_start_ci = c0;
            if (has_resolve_att && cl > 1u) {
                LargePassSplitState sim_st{cur_chunk_ro, 0u, false};
                bool sim_force_split = false;
                for (uint32_t ci = c0; ci < c0 + cl; ++ci) {
                    const LargePassChunkMeta sim_meta{
                        pass_chunks_[ci].first_draw,
                        pass_chunks_[ci].draw_count,
                        pass_chunks_[ci].depth_ro,
                        sim_force_split,
                        false,
                        true,
                    };
                    sim_force_split = false;
                    const LargePassSplitDecision sd =
                        EvaluateLargePassChunk(split_cfg, sim_st, ci == c0, sim_meta);
                    if (sd.need_depth_ro_split) {
                        sim_st.cur_depth_ro = sd.next_depth_ro;
                    }
                    if (ci > c0 && (sd.need_mid_self_copy || sd.need_depth_ro_split ||
                                    sd.need_draw_budget_split || sim_meta.force_split_before)) {
                        last_seg_start_ci = ci;
                        sim_st.draws_in_seg = 0u;
                    }
                    sim_st.rendering_open = true;
                    sim_st.draws_in_seg += sim_meta.draw_count;
#ifdef MARIACHII_HOST_BUILD
                    const auto& sim_ch = pass_chunks_[ci];
                    const uint32_t sim_done = sim_ch.first_draw - pass.first_draw + sim_ch.draw_count;
                    if (frame.capture.compare_targets && ci + 1u < c0 + cl && replay_depth.Contains(p, sim_done)) {
                        sim_force_split = true;
                    }
#endif
                }
            }
            uint32_t draws_since_begin = 0u;
            bool rendering_open = false;
            bool ever_began_rendering = false;
            VkCommandBuffer valid_cbs[64];
            uint32_t valid_cnt = 0;
            auto flush_valid_cbs = [&]() {
                if (valid_cnt > 0u) {
                    ctx_->CmdExecuteCommands(primary_cb_, valid_cnt, valid_cbs);
                    valid_cnt = 0u;
                }
            };
            for (uint32_t ci = c0; ci < c0 + cl; ++ci) {
                uint8_t ready_state = 0u;
                while ((ready_state = pass_chunk_ready_[ci].load(std::memory_order_acquire)) == 0u) {
                    if (graphics.rec_bg_workers == 0u || (graphics.w0_pool_ok && graphics.w0_local_cb < kMaxSecCbsPerWorker)) {
                        const uint32_t claim = next_pass_.fetch_add(1u, std::memory_order_relaxed);
                        if (claim < pass_chunk_count_) {
                            RecordSecondaryChunk(workers_[0], claim, graphics.w0_local_cb, cur_slot_, graphics.w0_pool_ok,
                                                 passes, draws, graphics.w0_res_base);
                            continue;
                        }
                    }
                    cpu_trace::Span wait(cpu_trace::Work::WaitWorker, 5);
                    uint32_t chunk_spins = 0u;
                    do {
                        FrameSpinOrBackoff(chunk_spins, 16384u);
                    } while (pass_chunk_ready_[ci].load(std::memory_order_acquire) == 0u);
                }
                const LargePassSplitState cur_split_st{cur_chunk_ro, draws_since_begin, rendering_open};
                const LargePassChunkMeta cur_chunk_meta{
                    pass_chunks_[ci].first_draw,
                    pass_chunks_[ci].draw_count,
                    pass_chunks_[ci].depth_ro,
                    false,
                    ready_state == 2u,
                    ready_state != 2u && pass_sec_cbs_[ci] != VK_NULL_HANDLE,
                };
                const LargePassSplitDecision exec_split =
                    EvaluateLargePassChunk(split_cfg, cur_split_st, ci == c0, cur_chunk_meta);
                const bool need_mid_self_copy = exec_split.need_mid_self_copy;
                const uint8_t chunk_ro = exec_split.next_depth_ro;
                const bool need_depth_ro_split = exec_split.need_depth_ro_split;
                if (need_mid_self_copy || need_depth_ro_split) {
                    flush_valid_cbs();
                    if (rendering_open) {
                        ctx_->CmdEndRendering(primary_cb_);
                        rendering_open = false;
                        set_load_ops_load();
                    }
                    if (need_mid_self_copy) {
                        if (mid_pass_self_rt) copy_self_sample_rts(true);
                        if (mid_pass_self_depth) copy_self_sample_depth(true);
                        if (dslot >= 0) {
                            datt.imageLayout = depth_pool_[dslot].layout;
                            satt.imageLayout = depth_pool_[dslot].layout;
                        }
                    }
                    if (need_depth_ro_split) {
                        const VkImageAspectFlags dasp = (depth_pool_[dslot].vk_fmt == VK_FORMAT_D16_UNORM)
                                                            ? VK_IMAGE_ASPECT_DEPTH_BIT
                                                            : (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT);
                        const VkImageLayout old_dl = depth_pool_[dslot].layout;
                        const VkImageLayout new_dl = (chunk_ro != 0u)
                                                         ? VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL
                                                         : VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
                        VkImageMemoryBarrier dsplit{};
                        dsplit.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                        dsplit.srcAccessMask = (chunk_ro != 0u)
                                                   ? static_cast<VkAccessFlags>(VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT)
                                                   : static_cast<VkAccessFlags>(VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT);
                        dsplit.dstAccessMask = (chunk_ro != 0u)
                                                   ? static_cast<VkAccessFlags>(VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT)
                                                   : static_cast<VkAccessFlags>(VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT);
                        dsplit.oldLayout = old_dl;
                        dsplit.newLayout = new_dl;
                        dsplit.image = depth_pool_[dslot].image;
                        dsplit.subresourceRange = {dasp, 0, depth_pool_[dslot].mip_levels, 0, depth_pool_[dslot].layers};
                        ctx_->CmdPipelineBarrier(
                            primary_cb_,
                            (chunk_ro != 0u) ? VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT
                                             : (VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT),
                            (chunk_ro != 0u) ? (VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT)
                                             : VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT,
                            0, 0, nullptr, 0, nullptr, 1, &dsplit);
                        depth_pool_[dslot].layout = new_dl;
                        if (new_dl == VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL) {
                            frame.depth.MarkWritten(static_cast<uint32_t>(dslot));
                        }
                        datt.imageLayout = new_dl;
                        datt.storeOp = (chunk_ro != 0u) ? VK_ATTACHMENT_STORE_OP_NONE : VK_ATTACHMENT_STORE_OP_STORE;
                        satt.imageLayout = new_dl;
                        satt.storeOp = (chunk_ro != 0u) ? VK_ATTACHMENT_STORE_OP_NONE : VK_ATTACHMENT_STORE_OP_STORE;
                        cur_chunk_ro = chunk_ro;
                    }
                    draws_since_begin = 0u;
                }
                if (ready_state == 2u) {
                    flush_valid_cbs();
                    if (rendering_open) {
                        ctx_->CmdEndRendering(primary_cb_);
                        rendering_open = false;
                        set_load_ops_load();
                    }
                    const bool inl_is_final = (ci + 1u == c0 + cl);
                    apply_seg_resolve(inl_is_final);
                    VkRenderingInfo ri_inl = ri;
                    ri_inl.flags = 0;
                    ctx_->CmdBeginRendering(primary_cb_, &ri_inl);
                    ever_began_rendering = true;
                    if (pass.width >= 1u && pass.height >= 1u && pass_chunks_[ci].draw_count > 0u) {
                        const uint32_t ocnt = chunk_occ_cnt_[ci];
                        const ChunkOccSubSpan* osp = (ocnt > 0u) ? (chunk_occ_spans_.data() + chunk_occ_first_[ci]) : nullptr;
                        const DrawResources* res_base =
                            (draw_res != nullptr && draw_res->size() == draws.size()) ? draw_res->data() : nullptr;
                        RecordPassDraws(primary_cb_, pass, draws.data() + pass_chunks_[ci].first_draw,
                                        res_base ? (res_base + pass_chunks_[ci].first_draw) : nullptr,
                                        pass_chunks_[ci].draw_count, false, nullptr,
                                        pass_chunks_[ci].first_draw, osp, ocnt);
                        chunk_submitted_[ci] = 1u;
                    }
                    ctx_->CmdEndRendering(primary_cb_);
                    set_load_ops_load();
                    draws_since_begin = 0u;
                    if (!inl_is_final && ci + 1u > last_seg_start_ci) {
                        last_seg_start_ci = ci + 1u;
                    }
                } else if (pass_sec_cbs_[ci] != VK_NULL_HANDLE) {
                    if (exec_split.need_draw_budget_split) {
                        flush_valid_cbs();
                        ctx_->CmdEndRendering(primary_cb_);
                        rendering_open = false;
                        set_load_ops_load();
                        draws_since_begin = 0u;
#ifdef MARIACHII_HOST_BUILD
                        ++last_frame_render_splits_;
#endif
                    }
                    if (!rendering_open) {
                        apply_seg_resolve(ci >= last_seg_start_ci);
                        ctx_->CmdBeginRendering(primary_cb_, &ri);
                        rendering_open = true;
                        ever_began_rendering = true;
                    }
                    if (valid_cnt >= 64u) flush_valid_cbs();
                    valid_cbs[valid_cnt++] = pass_sec_cbs_[ci];
                    draws_since_begin += pass_chunks_[ci].draw_count;
                    chunk_submitted_[ci] = 1u;
                }
#ifdef MARIACHII_HOST_BUILD
                const auto& ch = pass_chunks_[ci];
                const uint32_t done = ch.first_draw - pass.first_draw + ch.draw_count;
                const bool record_color = replay_depth.color && !depth_only && slots[0] >= 0 &&
                                          atts[0].storeOp == VK_ATTACHMENT_STORE_OP_STORE;
                const bool record_depth = !replay_depth.color && dslot >= 0 && ri.pDepthAttachment &&
                                          datt.imageView != depth_view_ && datt.storeOp == VK_ATTACHMENT_STORE_OP_STORE;
                if (frame.capture.compare_targets && replay_depth.Contains(p, done) && (record_color || record_depth)) {
                    flush_valid_cbs();
                    if (rendering_open) {
                        ctx_->CmdEndRendering(primary_cb_);
                        rendering_open = false;
                    }
                    if (record_color) {
                        const auto& rt = rt_pool_[slots[0]];
                        const size_t before = all_pass_images_.size();
                        ScanFrameImage(frame, false, p, 0, pass.rt_vas[0] ? pass.rt_vas[0] : pass.rt_va, 0, 0,
                                          rt.image, rt.layout, rt.vk_fmt, rt.width, rt.height,
                                          1u, 0u, 0u, 1u, 1u, false, slots[0]);
                        if (all_pass_images_.size() == before + 1u && all_pass_images_.back().bytes)
                            all_pass_images_.back().after_draws = done;
                    } else {
                        capture_depth(done);
                    }
                    VkMemoryBarrier reload{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                                           VK_ACCESS_MEMORY_WRITE_BIT, VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT};
                    ctx_->CmdPipelineBarrier(primary_cb_, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                             0, 1, &reload, 0, nullptr, 0, nullptr);
                    set_load_ops_load();
                    draws_since_begin = 0u;
                }
#endif
            }
            flush_valid_cbs();
            if (rendering_open) {
                ctx_->CmdEndRendering(primary_cb_);
            } else if (!ever_began_rendering) {
                apply_seg_resolve(true);
                ctx_->CmdBeginRendering(primary_cb_, &ri);
                ctx_->CmdEndRendering(primary_cb_);
            }
        }
        }
        while (mip_feedback_mask) {
            const uint32_t r = static_cast<uint32_t>(__builtin_ctz(mip_feedback_mask));
            mip_feedback_mask &= mip_feedback_mask - 1u;
            CopyFeedbackMip(vol_pool_[vol_slots[r]], vol_mips[r],
                            rt_pool_[kMaxRtSlots + mip_targets_[p][r] - 1], true, vol_layers[r]);
        }
        if (pass.rt_linear_mask != 0u && !depth_only) {
            for (uint32_t r = 0u; r < att_cnt && r < 8u; ++r) {
                if (((pass.rt_linear_mask >> r) & 1u) == 0u || slots[r] < 0 ||
                    atts[r].storeOp == VK_ATTACHMENT_STORE_OP_NONE) continue;
                auto& lrt = rt_pool_[slots[r]];
                const uint32_t bpp = VkFormatTexelBpp(lrt.vk_fmt);
                const uint32_t row_b = lrt.width * bpp;
                const uint32_t eff_p = (pass.rt_linear_pitch >= row_b &&
                                        (r == 0u || pass.rt_fmts[r] == pass.rt_fmts[0]))
                                           ? static_cast<uint32_t>(pass.rt_linear_pitch)
                                           : row_b;
                if (eff_p > 0u) {
                    lrt.linear_pitch = eff_p;
                    lrt.linear_dirty = true;
                }
            }
        }
        // Track compact/offscreen block-linear color RTs for direct CPU UMA readback (e.g. baked LUTs and probes
        // read via nvnTextureReadTexels / mapped pool pointers after an offscreen sync flush or frame fence).
        // Require pass.draw_count > 0 so clear-only scratch RTs (and aliased GPU-written SSBOs) are never clobbered.
        if (!depth_only && pass.draw_count > 0u && pass.rt_depth <= 1u && !pass.rt_is_volume &&
            pass.rt_base_layer == 0u) {
            const uint32_t raw_bh = (pass.rt_tile_info & 0x08u)
                                        ? (1u << std::min<uint32_t>(pass.rt_tile_info & 0x07u, 4u))
                                        : 16u;
            const bool is_mw_gob = ((pass.rt_tile_info & 0x10u) != 0u);
            const uint64_t cur_f = gpu_submit_seq_ + 1ull;
            auto overlaps_gw_ssbo = [&](uint64_t lo_va, uint64_t hi_va) -> bool {
                if (lo_va < 0x100000ull || hi_va <= lo_va || gpu_written_ranges_.empty()) return false;
                size_t lo = 0u, hi = gpu_written_ranges_.size();
                while (lo < hi) {
                    const size_t mid = (lo + hi) >> 1;
                    if (gpu_written_ranges_[mid].prefix_max_end <= lo_va) lo = mid + 1u;
                    else hi = mid;
                }
                for (size_t idx = lo; idx < gpu_written_ranges_.size(); ++idx) {
                    const auto& r = gpu_written_ranges_[idx];
                    if (r.gva >= hi_va) break;
                    if (lo_va < r.end) return true;
                }
                return false;
            };
            for (uint32_t r = 0u; r < att_cnt && r < 8u; ++r) {
                if (((pass.rt_linear_mask >> r) & 1u) != 0u || slots[r] < 0 || vol_slots[r] >= 0 ||
                    atts[r].storeOp == VK_ATTACHMENT_STORE_OP_NONE) continue;
                auto& brt = rt_pool_[slots[r]];
                if (brt.rt_va < 0x100000ull || brt.width == 0u || brt.height == 0u) continue;
                const uint32_t bpp = VkFormatTexelBpp(brt.vk_fmt);
                if (bpp == 0u) continue;
                uint32_t eff_bh = raw_bh;
                while (eff_bh > 1u && brt.height <= (eff_bh >> 1) * 8u) eff_bh >>= 1;
                const uint64_t lin_bytes = static_cast<uint64_t>(brt.width) * brt.height * bpp;
                const size_t bl_bytes = BlockLinearSize(brt.width, brt.height, bpp, eff_bh);
                const bool eligible = !present_wsi
                                          ? (bl_bytes > 0u && bl_bytes <= 256u * 1024u)
                                          : (lin_bytes <= 16ull * 1024u && bl_bytes > 0u && bl_bytes <= 32u * 1024u &&
                                             brt.last_sampled_frame != cur_f);
                if (eligible &&
                    !overlaps_gw_ssbo(brt.rt_va, brt.rt_va + bl_bytes) &&
                    !overlaps_gw_ssbo(brt.rt_cpu_va, brt.rt_cpu_va + bl_bytes)) {
                    brt.bl_dirty = true;
                    brt.bl_bh_gobs = static_cast<uint8_t>(eff_bh);
                    brt.bl_maxwell_gob = is_mw_gob;
                }
            }
        }
        if (prof_rp) {
            ctx_->CmdWriteTimestamp(primary_cb_, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, query_pool_, rp_q1);
            uint64_t fs0 = (pass.draw_count > 0 && pass.first_draw < draws.size()) ? draws[pass.first_draw].fs_gpu_va : 0ull;
            gpu_prof_spans.push_back({2u, static_cast<uint16_t>(p), rp_q0, rp_q1, pass.draw_count,
                                      ra_w, ra_h, fs0, depth_only ? 1u : 0u, att_cnt, pass.has_mesh_draws ? 1u : 0u});
        }

        {
            const bool pass_wrote_ssbo = pf_cur.wrote_ssbo;
            const bool pass_wrote_xfb = pf_cur.wrote_xfb;
            if (pass_wrote_ssbo) {
                const bool use_xfb_bar = pass_wrote_xfb && ctx_->has_transform_feedback;
                VkMemoryBarrier gmb{};
                gmb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
                gmb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT |
                                    (use_xfb_bar
                                         ? static_cast<VkAccessFlags>(VK_ACCESS_TRANSFORM_FEEDBACK_WRITE_BIT_EXT)
                                         : 0u);
                gmb.dstAccessMask = VK_ACCESS_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_INDEX_READ_BIT |
                                    VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT | VK_ACCESS_SHADER_READ_BIT |
                                    VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_UNIFORM_READ_BIT;
                const VkPipelineStageFlags tess_stages =
                    ctx_->has_tessellation_shader
                        ? (VK_PIPELINE_STAGE_TESSELLATION_CONTROL_SHADER_BIT |
                           VK_PIPELINE_STAGE_TESSELLATION_EVALUATION_SHADER_BIT)
                        : 0u;
                ctx_->CmdPipelineBarrier(
                    primary_cb_,
                    VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | tess_stages |
                        VK_PIPELINE_STAGE_GEOMETRY_SHADER_BIT |
                        VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
                        (use_xfb_bar
                             ? static_cast<VkPipelineStageFlags>(VK_PIPELINE_STAGE_TRANSFORM_FEEDBACK_BIT_EXT)
                             : 0u),
                    VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_VERTEX_INPUT_BIT |
                        VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | tess_stages |
                        VK_PIPELINE_STAGE_GEOMETRY_SHADER_BIT |
                        VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    0, 1, &gmb, 0, nullptr, 0, nullptr);
            }
        }

        if ((frame.capture.do_full_scan || frame.capture.live_pass_image_va != 0) && !depth_only) {
            const uint64_t sh0 = (pass.draw_count > 0 && pass.first_draw < draws.size()) ? draws[pass.first_draw].vs_gpu_va : 0ull;
            const uint64_t sh1 = (pass.draw_count > 0 && pass.first_draw < draws.size()) ? draws[pass.first_draw].fs_gpu_va : 0ull;
            for (uint32_t r = 0; r < att_cnt; ++r) {
                const uint64_t rva = (r == 0 && pass.rt_vas[0] == 0) ? pass.rt_va : pass.rt_vas[r];
                const int vs = vol_slots[r];
                if (vs >= 0) {
                    const auto& vl = vol_pool_[vs];
                    if (frame.capture.do_full_scan && vol_is_layered[r] && vl.tex_type == 3u && vl.array_layers == 6u) {
                        for (uint32_t fl = 0u; fl < 6u; ++fl) {
                            ScanFrameImage(frame, false, p, fl, rva, sh0, sh1, vl.image, vl.layout, vl.format,
                                              vl.width, vl.height, vl.array_layers,
                                              vol_mips[r], fl, vl.mip_levels, vl.array_layers, false);
                        }
                    } else {
                        ScanFrameImage(frame, false, p, r, rva, sh0, sh1, vl.image, vl.layout, vl.format,
                                          vl.width, vl.height, (vl.tex_type == 2u) ? vl.depth : vl.array_layers,
                                          vol_mips[r], vol_layers[r], vl.mip_levels, vl.array_layers, vl.tex_type == 2u);
                    }
                } else if (slots[r] >= 0) {
                    const auto& rt = rt_pool_[slots[r]];
                    if (rt.samples <= 1u) {
                        ScanFrameImage(frame, false, p, r, rva, sh0, sh1, rt.image, rt.layout, rt.vk_fmt,
                                          rt.width, rt.height, 1u, 0u, 0u, 1u, 1u, false, slots[r]);
                    }
                }
            }
        }

#ifdef MARIACHII_HOST_BUILD
        capture_depth(0);
#endif
        // pass_image on a depth target: its depth plane as R32F (D16 targets are skipped).
        if (!frame.capture.image_compute && frame.capture.live_pass_image_va != 0 && dslot >= 0 && pass.zeta_va == frame.capture.live_pass_image_va && frame.capture.live_shot_scale == 0u &&
            !frame.capture.do_file_shot && depth_pool_[dslot].image != VK_NULL_HANDLE && depth_pool_[dslot].samples <= 1u &&
            depth_pool_[dslot].vk_fmt != VK_FORMAT_D16_UNORM &&
            depth_pool_[dslot].layout != VK_IMAGE_LAYOUT_UNDEFINED &&
            static_cast<size_t>(depth_pool_[dslot].width) * depth_pool_[dslot].height <= static_cast<size_t>(kRtWidth) * kRtHeight &&
            (frame.capture.live_pass_image_nth < 0 || frame.capture.pass_image_seen++ == frame.capture.live_pass_image_nth)) {
            auto& ds = depth_pool_[dslot];
            const VkImageSubresourceRange drng{VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT, 0, ds.mip_levels, 0, ds.layers};
            VkImageMemoryBarrier db{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
                                    VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT,
                                    VK_ACCESS_TRANSFER_READ_BIT, ds.layout, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                    VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, ds.image, drng};
            ctx_->CmdPipelineBarrier(primary_cb_, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0,
                                     nullptr, 0, nullptr, 1, &db);
            VkBufferImageCopy whole{};
            whole.imageSubresource = {VK_IMAGE_ASPECT_DEPTH_BIT, 0u, pass.zeta_layer < ds.layers ? pass.zeta_layer : 0u, 1u};
            whole.imageExtent = {ds.width, ds.height, 1u};
            ctx_->CmdCopyImageToBuffer(primary_cb_, ds.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, readback_buf_.Handle(), 1u,
                                       &whole);
            db.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
            db.dstAccessMask = preserve_attachment(VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT);
            db.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
            db.newLayout = ds.layout;
            ctx_->CmdPipelineBarrier(primary_cb_, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0,
                                     nullptr, 0, nullptr, 1, &db);
            frame.capture.pass_image_hdr[0] = 0x3154524Du;
            frame.capture.pass_image_hdr[1] = ds.width;
            frame.capture.pass_image_hdr[2] = ds.height;
            frame.capture.pass_image_hdr[3] = static_cast<uint32_t>(VK_FORMAT_R32_SFLOAT);
        }

        if (graphics.do_pass_probes && dslot >= 0 && depth_pool_[dslot].image != VK_NULL_HANDLE &&
            depth_pool_[dslot].samples <= 1u &&
            graphics.pass_probes.size() < 24u &&
            ((wsi_frames_presented_ == 2550u && (p == 70u || p == 72u || p == 73u)) ||
             (wsi_frames_presented_ == 1200u && (p == 29u || p == 49u)))) {
            const uint32_t poff = static_cast<uint32_t>(graphics.kProbeBufBase + graphics.pass_probes.size() * 64u);
            const uint32_t dw = depth_pool_[dslot].width;
            const uint32_t dh = depth_pool_[dslot].height;
            const VkImageLayout cur_dl = depth_pool_[dslot].layout;
            VkImageMemoryBarrier db1{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
                                     VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT,
                                     VK_ACCESS_TRANSFER_READ_BIT,
                                     cur_dl, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                     VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, depth_pool_[dslot].image,
                                     {VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT, 0, 1, 0, depth_pool_[dslot].layers}};
            ctx_->CmdPipelineBarrier(primary_cb_, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                     VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &db1);
            VkBufferImageCopy bic[2]{};
            bic[0].bufferOffset = poff;
            bic[0].imageSubresource = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 0, 1};
            bic[0].imageOffset = {static_cast<int32_t>(dw / 4u), static_cast<int32_t>(dh / 5u), 0};
            bic[0].imageExtent = {1u, 1u, 1u};
            bic[1].bufferOffset = poff + 16u;
            bic[1].imageSubresource = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 0, 1};
            bic[1].imageOffset = {static_cast<int32_t>((dw * 3u) / 4u), static_cast<int32_t>((dh * 7u) / 10u), 0};
            bic[1].imageExtent = {1u, 1u, 1u};
            ctx_->CmdCopyImageToBuffer(primary_cb_, depth_pool_[dslot].image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                       readback_buf_.Handle(), 2, bic);
            VkImageMemoryBarrier db2{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
                                     VK_ACCESS_TRANSFER_READ_BIT,
                                     VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT,
                                     VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, cur_dl,
                                     VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, depth_pool_[dslot].image,
                                     {VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT, 0, 1, 0, depth_pool_[dslot].layers}};
            ctx_->CmdPipelineBarrier(primary_cb_, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                     VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, nullptr, 0, nullptr, 1, &db2);
            graphics.pass_probes.push_back({p, 999u, depth_pool_[dslot].zeta_va, dw, dh, poff, false});
        }

        if (graphics.do_pass_probes && !depth_only && slot >= 0 && rt_pool_[slot].image != VK_NULL_HANDLE &&
            rt_pool_[slot].samples <= 1u &&
            graphics.pass_probes.size() < 24u) {
            const bool want_p = (wsi_frames_presented_ == 2550u)
                                    ? (pass.rt_va == 0x137a561000ull || pass.rt_va == 0x137a5e2000ull ||
                                       pass.rt_va == 0x1378f65000ull || p == 78u || p == 89u ||
                                       p == 93u || p == 114u || p == 116u)
                                    : ((wsi_frames_presented_ == 700u)
                                           ? (pass.rt_va == 0x8110901000ull || pass.rt_va == 0x8111802000ull ||
                                              pass.rt_va == 0x811e4ff000ull)
                                           : (p == 32u || p == 73u || p == 78u || p == 79u));
            if (want_p && rt_pool_[slot].width >= 16u && rt_pool_[slot].height >= 16u) {
                const uint32_t poff = static_cast<uint32_t>(graphics.kProbeBufBase + graphics.pass_probes.size() * 64u);
                const uint32_t pw = rt_pool_[slot].width;
                const uint32_t ph = rt_pool_[slot].height;
                VkImageMemoryBarrier pb1{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
                                         VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                                         VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                         VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, rt_pool_[slot].image,
                                         {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
                ctx_->CmdPipelineBarrier(primary_cb_, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                                         VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &pb1);
                VkBufferImageCopy bic[2]{};
                bic[0].bufferOffset = poff;
                bic[0].imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                bic[0].imageOffset = {static_cast<int32_t>(pw / 4u), static_cast<int32_t>(ph / 5u), 0};
                bic[0].imageExtent = {1u, 1u, 1u};
                bic[1].bufferOffset = poff + 16u;
                bic[1].imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                bic[1].imageOffset = {static_cast<int32_t>((pw * 3u) / 4u), static_cast<int32_t>((ph * 7u) / 10u), 0};
                bic[1].imageExtent = {1u, 1u, 1u};
                ctx_->CmdCopyImageToBuffer(primary_cb_, rt_pool_[slot].image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                           readback_buf_.Handle(), 2, bic);
                VkImageMemoryBarrier pb2{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
                                         VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
                                         VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                                         VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, rt_pool_[slot].image,
                                         {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
                ctx_->CmdPipelineBarrier(primary_cb_, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                         VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, 0, 0, nullptr, 0, nullptr, 1, &pb2);
                graphics.pass_probes.push_back({p, rt_pool_[slot].is_srgb ? 998u : 0u, pass.rt_va, pw, ph, poff, false});
            }
        }
        if (frame.readback.want_mid_cpu_rb && !frame.readback.mid_cpu_rb_emitted && p == frame.readback.mid_cpu_rb_cut_pass) {
            EmitFrameMidReadback(frame);
        }
    }
}

} // namespace mariachii::gpu
