// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "gpu/parallel_recorder_frame_record.h"
#include "gpu/recorder_surfaces_inl.h"
#include "gpu/recorder_jobs_inl.h"
#include "gpu/attachment.hpp"
#include "platform/ps5/log.h"
#include "gpu/tegra_swizzle.h"

#include <algorithm>
#include <cstring>

namespace mariachii::gpu {

void ParallelRecorder::ScanFrameImage(FrameRecordState& frame, bool is_compute, uint32_t idx, uint32_t sub_idx,
                                      uint64_t surface_va, uint64_t sh0, uint64_t sh1,
                                      VkImage img, VkImageLayout cur_layout, VkFormat fmt,
                                      uint32_t w, uint32_t h, uint32_t d,
                                      uint32_t mip, uint32_t layer, uint32_t total_mips, uint32_t total_layers,
                                      bool is_3d, int32_t pool_slot) {
    if (img == VK_NULL_HANDLE || w == 0 || h == 0) return;
    if (cur_layout == VK_IMAGE_LAYOUT_UNDEFINED) return;
    const uint32_t mw = (w >> mip) > 0u ? (w >> mip) : 1u;
    const uint32_t mh = (h >> mip) > 0u ? (h >> mip) : 1u;
    // Crop before transfer so even a large storage image fits the existing screenshot area.
    const uint32_t copy_w = frame.capture.image_center ? std::min(mw, 1024u) : mw;
    const uint32_t copy_h = frame.capture.image_center ? std::min(mh, 512u) : mh;
    const bool want_img =
        is_compute == frame.capture.image_compute && !is_3d && frame.capture.live_pass_image_va != 0 && surface_va == frame.capture.live_pass_image_va &&
        frame.capture.live_shot_scale == 0u && !frame.capture.do_file_shot &&
        static_cast<size_t>(copy_w) * copy_h * VkFormatTexelBpp(fmt) <= kPassImageBytes &&
        (frame.capture.live_pass_image_nth < 0 || frame.capture.pass_image_seen++ == frame.capture.live_pass_image_nth);
    const size_t img_bytes = static_cast<size_t>(mw) * mh * VkFormatTexelBpp(fmt);
    const bool all_img = !is_3d && frame.capture.live_pass_image_va == UINT64_MAX && frame.capture.live_shot_scale == 0u &&
                         !frame.capture.do_file_shot && frame.capture.all_img_cursor + img_bytes <= readback_buf_.Capacity();
    if (frame.capture.compare_targets && ((!is_3d && !all_img) || frame.capture.scan_buf_cursor + 256u > frame.capture.scan_buf_limit)) {
        // A missing target must never count as a repeatable comparison.
        all_pass_images_.push_back({});
        return;
    }
    if (!frame.capture.do_full_scan && !want_img && !all_img) return;
    if (frame.capture.do_full_scan && frame.capture.scan_buf_cursor + 256u > frame.capture.scan_buf_limit) return;
    const uint32_t md = is_3d ? ((d >> mip) > 0u ? (d >> mip) : 1u) : 1u;
    const VkImageSubresourceRange rng{VK_IMAGE_ASPECT_COLOR_BIT, 0, total_mips > 0 ? total_mips : 1u,
                                      0, is_3d ? VK_REMAINING_ARRAY_LAYERS : (total_layers > 0 ? total_layers : 1u)};
    VkImageMemoryBarrier b1{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
                            VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                                VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                            VK_ACCESS_TRANSFER_READ_BIT,
                            cur_layout, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                            VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, img, rng};
    ctx_->CmdPipelineBarrier(primary_cb_, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                             VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &b1);
    VkBufferImageCopy bics[16]{};
    const uint32_t base_off = frame.capture.scan_buf_cursor;
    if (frame.capture.do_full_scan) {
        for (uint32_t k = 0; k < 16u; ++k) {
            const uint32_t gx = k & 3u;
            const uint32_t gy = (k >> 2) & 3u;
            uint32_t px = ((gx * 2u + 1u) * mw) / 8u;
            static constexpr uint32_t kRowNum[4] = {1u, 6u, 16u, 26u}; // y = 1/32 (top sky!), 6/32, 16/32 (mid), 26/32 (road)
            uint32_t py = (kRowNum[gy] * mh) / 32u;
            uint32_t pz = is_3d ? (((gy * 2u + 1u) * md) / 8u) : 0u;
            if (is_3d && surface_va == 0x8114e0a000ull && md >= 241u) {
                static constexpr uint32_t kFogZ[4] = {16u, 64u, 128u, 240u};
                pz = kFogZ[gy];
                py = ((gx * 2u + 1u) * mh) / 8u;
            }
            if (px >= mw) px = mw - 1u;
            if (py >= mh) py = mh - 1u;
            if (pz >= md) pz = md - 1u;
            bics[k].bufferOffset = base_off + k * 16u;
            bics[k].imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, mip, is_3d ? 0u : layer, 1u};
            bics[k].imageOffset = {static_cast<int32_t>(px), static_cast<int32_t>(py), static_cast<int32_t>(pz)};
            bics[k].imageExtent = {1u, 1u, 1u};
        }
        ctx_->CmdCopyImageToBuffer(primary_cb_, img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                   readback_buf_.Handle(), 16u, bics);
        frame.capture.scan_buf_cursor += 256u;
    }
    if (all_img) {
        VkBufferImageCopy whole{};
        whole.bufferOffset = frame.capture.all_img_cursor;
        whole.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, mip, layer, 1u};
        whole.imageExtent = {mw, mh, 1u};
        ctx_->CmdCopyImageToBuffer(primary_cb_, img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                   readback_buf_.Handle(), 1u, &whole);
        all_pass_images_.push_back({idx, sub_idx, mw, mh, fmt, is_compute, surface_va, frame.capture.all_img_cursor, img_bytes,
                                    VK_IMAGE_ASPECT_COLOR_BIT, layer, mip});
        frame.capture.all_img_cursor += (img_bytes + 15u) & ~static_cast<size_t>(15u);
        if (!frame.capture.compare_targets) frame.capture.pass_image_hdr[0] = 0x3154524Du;
    }
    if (want_img) {
        VkBufferImageCopy whole{};
        whole.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, mip, layer, 1u};
        whole.imageOffset = {static_cast<int32_t>((mw - copy_w) / 2u), static_cast<int32_t>((mh - copy_h) / 2u), 0};
        whole.imageExtent = {copy_w, copy_h, 1u};
        ctx_->CmdCopyImageToBuffer(primary_cb_, img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                   readback_buf_.Handle(), 1u, &whole);
        frame.capture.pass_image_hdr[0] = 0x3154524Du;
        frame.capture.pass_image_hdr[1] = copy_w;
        frame.capture.pass_image_hdr[2] = copy_h;
        frame.capture.pass_image_hdr[3] = static_cast<uint32_t>(fmt);
    }
    // Also capture 480x270 center crops of key 2560x1440 HDR/LDR passes on race frame dumps
    if (frame.capture.do_full_scan && !frame_probes_ && !is_compute && sub_idx == 0u && wsi_frames_presented_ >= 3000ull &&
        mw == 2560u && mh == 1440u && fmt == VK_FORMAT_B10G11R11_UFLOAT_PACK32 &&
        (surface_va == 0x8110901000ull || surface_va == 0x8111802000ull || surface_va == 0x811e4ff000ull) &&
        frame.capture.pass_crops.size() < 7u && frame.capture.scan_buf_cursor + 480u * 270u * 4u <= frame.capture.scan_buf_limit) {
        VkBufferImageCopy cc{};
        cc.bufferOffset = frame.capture.scan_buf_cursor;
        cc.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, mip, layer, 1u};
        cc.imageOffset = {1040, 585, 0};
        cc.imageExtent = {480u, 270u, 1u};
        ctx_->CmdCopyImageToBuffer(primary_cb_, img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                   readback_buf_.Handle(), 1u, &cc);
        frame.capture.pass_crops.push_back({idx, surface_va, fmt, frame.capture.scan_buf_cursor, 480u, 270u});
        frame.capture.scan_buf_cursor += 480u * 270u * 4u;
    }
    VkImageMemoryBarrier b2{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
                            VK_ACCESS_TRANSFER_READ_BIT,
                            attachment_access(false, true, true) | VK_ACCESS_SHADER_WRITE_BIT |
                                VK_ACCESS_SHADER_READ_BIT,
                            VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, cur_layout,
                            VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, img, rng};
    ctx_->CmdPipelineBarrier(primary_cb_, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, nullptr, 0, nullptr, 1, &b2);
    if (frame.capture.do_full_scan) {
        frame.capture.full_scans.push_back({is_compute, idx, sub_idx, surface_va, sh0, sh1, fmt, mw, mh, is_3d ? md : d, base_off, 16u,
                              pool_slot, reinterpret_cast<uint64_t>(img)});
    }
}

void ParallelRecorder::EmitFrameMidReadback(FrameRecordState& frame) {
    if (!frame.readback.want_mid_cpu_rb || frame.readback.mid_cpu_rb_emitted) return;
    if (frame.readback.mid_cpu_rb_cut_cs != UINT32_MAX) {
        slot_mid_rb_max_cs_[cur_slot_] = frame.readback.mid_cpu_rb_cut_cs;
    } else if (frame.dispatch.next_compute_idx > 0u) {
        slot_mid_rb_max_cs_[cur_slot_] = static_cast<uint32_t>(frame.dispatch.next_compute_idx - 1u);
    } else {
        slot_mid_rb_max_cs_[cur_slot_] = UINT32_MAX;
    }
    VkPipelineStageFlags ev_stage =
        (frame.readback.mid_cpu_rb_cut_pass != UINT32_MAX) ? VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT
                                            : VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
    if (HasCpuVisibleSsboReadbacks(cur_slot_)) {
        ev_stage |= VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
    }
    bool occ_barrier_emitted = false;
    if (frame.readback.mid_rb_include_occ && total_occ_qslots_ > 0u && !frame.readback.occ_copied_at_mid_rb) {
        if (EmitOccQueryResultsCopy()) {
            // RADV resolves occlusion queries via a compute shader; include COMPUTE_SHADER_BIT
            // alongside TRANSFER_BIT so CmdSetEvent cannot fire before query results land.
            ev_stage |= VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT;
            occ_barrier_emitted = true;
            frame.readback.occ_copied_at_mid_rb = true;
        }
    }
    if (!occ_barrier_emitted &&
        (frame.readback.mid_cpu_rb_cut_cs != UINT32_MAX || HasCpuVisibleSsboReadbacks(cur_slot_))) {
        const VkMemoryBarrier rb_mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                                    VK_ACCESS_SHADER_WRITE_BIT,
                                    VK_ACCESS_HOST_READ_BIT};
        ctx_->CmdPipelineBarrier(primary_cb_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &rb_mb, 0, nullptr, 0, nullptr);
    }
#ifndef MARIACHII_PUBLIC_BUILD
    if (frame.readback.sim_gpu_scale_pct > 100u && frame.readback.sim_frame_has_gpu_work) {
        const uint8_t cut_kind = (frame.readback.mid_cpu_rb_cut_cs != UINT32_MAX) ? 1u : 2u;
        const double cut_frac = (cut_kind == 1u) ? sim_ballast_cut_frac_cs_ : sim_ballast_cut_frac_pass_;
        frame.readback.sim_pre_copies_emitted = RecordSimGpuBallastFraction(
            primary_cb_, cur_slot_, frame.readback.sim_gpu_scale_pct, cut_frac,
            /*is_pre_cut=*/true, &frame.readback.sim_total_copies_planned, cut_kind);
        if (frame.readback.sim_pre_copies_emitted > 0u) {
            ev_stage |= VK_PIPELINE_STAGE_TRANSFER_BIT;
        }
    }
#endif
    ctx_->CmdSetEvent(primary_cb_, cpu_rb_event_[cur_slot_], ev_stage);
    frame.readback.mid_cpu_rb_emitted = true;
}

void ParallelRecorder::WriteFrameSsbo(FrameRecordState& frame, uint8_t* dst, uint64_t va, uint64_t range) {
    auto& [desc_half_cap_c, desc_slot_off_c, dyn_desc_cursor, p_ubo_dsz, p_ssbo_dsz,
           p_use_inline_ubo, p_inline_ubo_w3, p_use_inline_ssbo, p_inline_ssbo_w3,
           use_pbuf_cache] = frame.descriptors;
    const uint32_t sz = (range > 0ull && range <= 0xFFFFFFFFull) ? static_cast<uint32_t>(range) : 256u;
    if (__builtin_expect(p_use_inline_ssbo && va != 0ull && range <= 0xFFFFFFFCull, 1)) {
        WriteInlineBufDesc(dst, va, sz, p_inline_ssbo_w3);
        return;
    }
    if (use_pbuf_cache && range <= 0xFFFFFFFFull) {
        const size_t bs = static_cast<size_t>((((va >> 8) ^ (va >> 19) ^ sz) + 17u) & (Worker::kBufCacheSize - 1u));
        auto& be = primary_buf_cache_[bs];
        if (be.type == 2u && be.va == va && be.range == sz) {
            if (p_ssbo_dsz == 16u) std::memcpy(dst, be.bytes, 16u);
            else std::memcpy(dst, be.bytes, p_ssbo_dsz);
            return;
        }
        VkDescriptorAddressInfoEXT ai{VK_STRUCTURE_TYPE_DESCRIPTOR_ADDRESS_INFO_EXT, nullptr, va, sz, VK_FORMAT_UNDEFINED};
        VkDescriptorGetInfoEXT gi{};
        gi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT;
        gi.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        gi.data.pStorageBuffer = &ai;
        ctx_->GetDescriptorEXT(ctx_->device, &gi, p_ssbo_dsz, be.bytes);
        be.va = va;
        be.range = sz;
        be.type = 2u;
        if (p_ssbo_dsz == 16u) std::memcpy(dst, be.bytes, 16u);
        else std::memcpy(dst, be.bytes, p_ssbo_dsz);
        return;
    }
    VkDescriptorAddressInfoEXT ai{VK_STRUCTURE_TYPE_DESCRIPTOR_ADDRESS_INFO_EXT, nullptr, va, range > 0ull ? range : 256ull, VK_FORMAT_UNDEFINED};
    VkDescriptorGetInfoEXT gi{};
    gi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT;
    gi.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    gi.data.pStorageBuffer = &ai;
    ctx_->GetDescriptorEXT(ctx_->device, &gi, p_ssbo_dsz, dst);
}

void ParallelRecorder::EmitFrameComputes(FrameRecordState& frame, uint32_t pass_limit) {
    auto& [next_compute_idx, gfx_shader_write_pending_for_cs, cs_bars_emitted, cs_bars_total,
           cs_bars_tracked] = frame.dispatch;
    if (frame.inputs.computes == nullptr || next_compute_idx >= frame.inputs.computes->size()) return;
    auto& copies = frame.copies;
    auto& [desc_half_cap_c, desc_slot_off_c, dyn_desc_cursor, p_ubo_dsz, p_ssbo_dsz,
           p_use_inline_ubo, p_inline_ubo_w3, p_use_inline_ssbo, p_inline_ssbo_w3,
           use_pbuf_cache] = frame.descriptors;
    auto& [do_gpu_prof, gpu_prof_spans, gpu_prof_next_q] = frame.profiling;
    auto write_pbuf_ubo = [&](uint8_t* dst, uint64_t va, uint32_t sz) {
        if (__builtin_expect(p_use_inline_ubo && va != 0ull && sz <= 0xFFFFFFFCu, 1)) {
            WriteInlineBufDesc(dst, va, sz, p_inline_ubo_w3);
            return;
        }
        if (use_pbuf_cache) {
            const size_t bs = static_cast<size_t>(((va >> 8) ^ (va >> 19) ^ sz) & (Worker::kBufCacheSize - 1u));
            auto& be = primary_buf_cache_[bs];
            if (be.type == 1u && be.va == va && be.range == sz) {
                if (p_ubo_dsz == 16u) std::memcpy(dst, be.bytes, 16u);
                else std::memcpy(dst, be.bytes, p_ubo_dsz);
                return;
            }
            VkDescriptorAddressInfoEXT ai{VK_STRUCTURE_TYPE_DESCRIPTOR_ADDRESS_INFO_EXT, nullptr, va, sz, VK_FORMAT_UNDEFINED};
            VkDescriptorGetInfoEXT gi{};
            gi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT;
            gi.type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
            gi.data.pUniformBuffer = &ai;
            ctx_->GetDescriptorEXT(ctx_->device, &gi, p_ubo_dsz, be.bytes);
            be.va = va;
            be.range = sz;
            be.type = 1u;
            if (p_ubo_dsz == 16u) std::memcpy(dst, be.bytes, 16u);
            else std::memcpy(dst, be.bytes, p_ubo_dsz);
            return;
        }
        VkDescriptorAddressInfoEXT ai{VK_STRUCTURE_TYPE_DESCRIPTOR_ADDRESS_INFO_EXT, nullptr, va, sz, VK_FORMAT_UNDEFINED};
        VkDescriptorGetInfoEXT gi{};
        gi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT;
        gi.type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        gi.data.pUniformBuffer = &ai;
        ctx_->GetDescriptorEXT(ctx_->device, &gi, p_ubo_dsz, dst);
    };
    bool desc_bound = false;
    VkPipeline last_cs_pipe = VK_NULL_HANDLE;
    struct CsBufRng { uint64_t lo, hi; };
    struct CsImgRef { const void* tex; int16_t rt, vol; };
    static constexpr uint32_t kMaxPendBufs = 1024u;
    static constexpr uint32_t kMaxPendImgs = 64u;
    CsBufRng pend_w_buf[kMaxPendBufs]{};
    CsBufRng pend_r_buf[kMaxPendBufs]{};
    CsImgRef pend_w_img[kMaxPendImgs]{};
    CsImgRef pend_r_img[kMaxPendImgs]{};
    uint32_t n_w_buf = 0, n_r_buf = 0, n_w_img = 0, n_r_img = 0;
    bool pend_overflow = false;
    bool pend_any = false;
    bool pend_any_buf_wr = false;
    bool pend_ind_wr = false;
    auto add_buf = [&](CsBufRng* arr, uint32_t& cnt, uint64_t lo, uint64_t hi) {
        for (uint32_t k = 0; k < cnt; ++k) {
            if (arr[k].lo == lo && arr[k].hi == hi) return;
        }
        if (cnt < kMaxPendBufs) arr[cnt++] = {lo, hi};
        else pend_overflow = true;
    };
    auto add_img = [&](CsImgRef* arr, uint32_t& cnt, const CsImgRef& ir) {
        for (uint32_t k = 0; k < cnt; ++k) {
            if (arr[k].tex == ir.tex && arr[k].rt == ir.rt && arr[k].vol == ir.vol) return;
        }
        if (cnt < kMaxPendImgs) arr[cnt++] = ir;
        else pend_overflow = true;
    };
    auto clear_pend = [&]() {
        n_w_buf = n_r_buf = n_w_img = n_r_img = 0;
        pend_overflow = false;
        pend_any = false;
        pend_any_buf_wr = false;
    };
    struct PreClampedInd { size_t cs_idx; uint32_t cmd_idx; };
    PreClampedInd pre_clamped[64]{};
    uint32_t pre_clamped_cnt = 0u;
    uint32_t pre_clamped_pos = 0u;
    auto resolve_ind_ioff = [&](uint64_t ind_gva) -> uint64_t {
        if (ind_gva == 0ull || gpu_written_ranges_.empty()) return UINT64_MAX;
        const uint64_t ssbo_base = ssbo_pool_.GpuBase();
        uint64_t best_gva = 0ull;
        uint64_t out_off = UINT64_MAX;
        for (const auto& r : gpu_written_ranges_) {
            if (ind_gva >= r.gva && ind_gva + 12ull <= r.end &&
                r.hva >= ssbo_base && r.gva >= best_gva) {
                best_gva = r.gva;
                out_off = (r.hva - ssbo_base) + (ind_gva - r.gva);
            }
        }
        return out_off;
    };
    auto emit_cs_barrier = [&](VkPipelineStageFlags dst_stages, VkAccessFlags dst_acc) {
        const bool had_buf_wr = (pend_any_buf_wr || n_w_buf > 0u || pend_overflow);
        VkMemoryBarrier mb{};
        mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        mb.srcAccessMask = (had_buf_wr || n_w_img > 0u || pend_ind_wr)
                               ? static_cast<VkAccessFlags>(VK_ACCESS_SHADER_WRITE_BIT)
                               : 0u;
        mb.dstAccessMask = dst_acc;
        ctx_->CmdPipelineBarrier(primary_cb_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, dst_stages,
                                 0, 1, &mb, 0, nullptr, 0, nullptr);
        if ((dst_stages & VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT) != 0u) {
            pend_ind_wr = false;
        } else if (had_buf_wr) {
            pend_ind_wr = true;
        }
        clear_pend();
    };
    auto buf_overlaps = [](const CsBufRng* arr, uint32_t cnt, uint64_t lo, uint64_t hi) -> bool {
        for (uint32_t k = 0; k < cnt; ++k) {
            if (lo < arr[k].hi && arr[k].lo < hi) return true;
        }
        return false;
    };
    auto img_matches = [](const CsImgRef* arr, uint32_t cnt, const void* tex, int16_t rt, int16_t vol) -> bool {
        const VkImage timg = (tex != nullptr) ? static_cast<const CachedTexture*>(tex)->image : VK_NULL_HANDLE;
        for (uint32_t k = 0; k < cnt; ++k) {
            if ((rt >= 0 && arr[k].rt == rt) || (vol >= 0 && arr[k].vol == vol) ||
                (tex != nullptr && (arr[k].tex == tex ||
                                    (timg != VK_NULL_HANDLE && arr[k].tex != nullptr &&
                                     static_cast<const CachedTexture*>(arr[k].tex)->image == timg)))) {
                return true;
            }
        }
        return false;
    };
    while (next_compute_idx < frame.inputs.computes->size() &&
           (*frame.inputs.computes)[next_compute_idx].before_pass_index <= pass_limit) {
        if (frame.readback.want_mid_cpu_rb && !frame.readback.mid_cpu_rb_emitted &&
            static_cast<uint32_t>(next_compute_idx) > frame.readback.mid_cpu_rb_cut_cs) {
            EmitFrameMidReadback(frame);
        }
        const auto& c = (*frame.inputs.computes)[next_compute_idx];
        // EmitFrameCopies / EmitFrameSplices / EmitFrameFills each emit their own
        // pre- and post-barriers only when a GPU transfer actually executes.
        if (EmitFrameCopies(copies, c.before_pass_index, static_cast<uint32_t>(next_compute_idx))) {
            clear_pend();
        }
        EmitFrameSplices(copies, c.before_pass_index, static_cast<uint32_t>(next_compute_idx));
        if (EmitFrameFills(copies, c.before_pass_index, static_cast<uint32_t>(next_compute_idx))) {
            clear_pend();
        }
        FlushPendingBcCopies(primary_cb_, c.before_pass_index);
        FlushPendingRtCropCopies(primary_cb_, c.before_pass_index);
        const size_t ci = next_compute_idx++;
        if (c.hmma_chain_skip) continue;
        if (c.hmma_blit_src_rt >= 0 && c.hmma_blit_dst_rt >= 0 &&
            static_cast<uint32_t>(c.hmma_blit_src_rt) < rt_pool_active_ &&
            static_cast<uint32_t>(c.hmma_blit_dst_rt) < rt_pool_active_ &&
            rt_pool_[c.hmma_blit_src_rt].image != VK_NULL_HANDLE &&
            rt_pool_[c.hmma_blit_dst_rt].image != VK_NULL_HANDLE) {
            auto& sslot = rt_pool_[c.hmma_blit_src_rt];
            auto& dslot = rt_pool_[c.hmma_blit_dst_rt];
            const VkImageSubresourceRange rrng{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            VkImageMemoryBarrier pre[2]{};
            pre[0].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
            pre[0].srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
                                   VK_ACCESS_TRANSFER_WRITE_BIT;
            pre[0].dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
            pre[0].oldLayout = sslot.layout;
            pre[0].newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
            pre[0].image = sslot.image;
            pre[0].subresourceRange = rrng;
            pre[1].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
            pre[1].srcAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                                   VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
            pre[1].dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            pre[1].oldLayout = dslot.layout;
            pre[1].newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            pre[1].image = dslot.image;
            pre[1].subresourceRange = rrng;
            ctx_->CmdPipelineBarrier(primary_cb_, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                     VK_PIPELINE_STAGE_TRANSFER_BIT, 0,
                                     0, nullptr, 0, nullptr, 2, pre);
            VkImageBlit blit{};
            blit.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            blit.srcOffsets[0] = {0, 0, 0};
            blit.srcOffsets[1] = {static_cast<int32_t>(sslot.width), static_cast<int32_t>(sslot.height), 1};
            blit.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            blit.dstOffsets[0] = {0, 0, 0};
            blit.dstOffsets[1] = {static_cast<int32_t>(dslot.width), static_cast<int32_t>(dslot.height), 1};
            ctx_->CmdBlitImage(primary_cb_, sslot.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                               dslot.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                               1, &blit, VK_FILTER_LINEAR);
            VkImageMemoryBarrier post[2]{};
            post[0].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
            post[0].srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
            post[0].dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
            post[0].oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
            post[0].newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            post[0].image = sslot.image;
            post[0].subresourceRange = rrng;
            post[1].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
            post[1].srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            post[1].dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
            post[1].oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            post[1].newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            post[1].image = dslot.image;
            post[1].subresourceRange = rrng;
            ctx_->CmdPipelineBarrier(primary_cb_, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                     VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
                                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT |
                                         VK_PIPELINE_STAGE_VERTEX_SHADER_BIT,
                                     0, 0, nullptr, 0, nullptr, 2, post);
            sslot.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            dslot.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            dslot.used_this_frame = true;
            dslot.MarkRendered(gpu_submit_seq_ + 1ull);
            clear_pend();
            continue;
        }
        if (c.pipeline_id == 0) continue;
        const auto* cp = pipe_cache_.FindById(c.pipeline_id);
        if (cp == nullptr || cp->pipeline == VK_NULL_HANDLE || cp->binding_offsets.size() < cp->bindings.size()) continue;
        if (gfx_shader_write_pending_for_cs) {
            VkMemoryBarrier g2c{};
            g2c.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
            g2c.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
            g2c.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
            ctx_->CmdPipelineBarrier(primary_cb_,
                                     VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                                     VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                     0, 1, &g2c, 0, nullptr, 0, nullptr);
            gfx_shader_write_pending_for_cs = false;
        }
        // Decompress/transition ONLY dirty depth slots actually sampled by this compute dispatch
        // (or all dirty depths if bindless TIC heap is active).
        if (frame.depth.count > 0u) {
            const bool flush_all_depth = cp->uses_bindless_tic_heap;
            uint64_t sampled_dmask[4]{};
            bool any_sampled_d = flush_all_depth;
            if (!flush_all_depth && depth_pool_active_ > 0u) {
                const uintptr_t dp_lo = reinterpret_cast<uintptr_t>(&depth_pool_[0]);
                const uintptr_t dp_hi = reinterpret_cast<uintptr_t>(&depth_pool_[depth_pool_active_]);
                auto check_dtex = [&](const void* tp) {
                    if (tp == nullptr) return;
                    const uintptr_t tv = reinterpret_cast<uintptr_t>(tp);
                    if (tv >= dp_lo && tv < dp_hi) {
                        const uint32_t ds = static_cast<uint32_t>((tv - dp_lo) / sizeof(DepthSlot));
                        if (ds < depth_pool_active_ && ds < 256u && frame.depth.contains[ds] != 0u) {
                            sampled_dmask[ds >> 6] |= (1ull << (ds & 63u));
                            any_sampled_d = true;
                        }
                    }
                };
                for (size_t bi = 0; bi < cp->bindings.size() && bi < kMaxShaderBindings; ++bi) {
                    if (cp->bindings[bi].type != 2u) continue;
                    check_dtex(c.bound_tex[bi]);
                    if (cp->bindings[bi].count > 1u) {
                        uint32_t extra = 0u;
                        if (const auto* elems = FindCsArrayElems(static_cast<uint32_t>(ci), static_cast<uint32_t>(bi), &extra)) {
                            for (uint32_t e = 0u; e < extra; ++e) check_dtex(elems[e].tex);
                        }
                    }
                }
            }
            if (any_sampled_d) {
                VkImageMemoryBarrier dbars[16]{};
                uint32_t dbar_cnt = 0u;
                uint32_t dkeep_c = 0u;
                for (uint32_t di_d = 0u; di_d < frame.depth.count; ++di_d) {
                    const uint32_t ds = frame.depth.list[di_d];
                    if (!flush_all_depth && (ds >= 256u || ((sampled_dmask[ds >> 6] >> (ds & 63u)) & 1ull) == 0ull)) {
                        frame.depth.list[dkeep_c++] = static_cast<uint16_t>(ds);
                        continue;
                    }
                    frame.depth.contains[ds] = 0u;
                    if (depth_pool_[ds].image != VK_NULL_HANDLE &&
                        depth_pool_[ds].layout == VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL) {
                        VkImageMemoryBarrier& dbar = dbars[dbar_cnt++];
                        dbar = {};
                        dbar.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                        dbar.srcAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
                        dbar.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
                        const VkImageAspectFlags dasp_c = (depth_pool_[ds].vk_fmt == VK_FORMAT_D16_UNORM)
                                                              ? VK_IMAGE_ASPECT_DEPTH_BIT
                                                              : (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT);
                        dbar.oldLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
                        dbar.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                        dbar.image = depth_pool_[ds].image;
                        dbar.subresourceRange = {dasp_c, 0, depth_pool_[ds].mip_levels, 0, depth_pool_[ds].layers};
                        depth_pool_[ds].layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                        if (dbar_cnt == 16u) {
                            ctx_->CmdPipelineBarrier(primary_cb_, VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
                                                     VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                                                     0, 0, nullptr, 0, nullptr, dbar_cnt, dbars);
                            dbar_cnt = 0u;
                        }
                    }
                }
                if (dbar_cnt > 0u) {
                    ctx_->CmdPipelineBarrier(primary_cb_, VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
                                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                                             0, 0, nullptr, 0, nullptr, dbar_cnt, dbars);
                }
                frame.depth.count = dkeep_c;
            }
        }
        if (dbg_state_ && dbg_state_->IsShaderRejected(c.code_va, 0ull)) continue;
        const size_t c_need = (cp->desc_set_size > 0u) ? cp->desc_set_size : desc_align_;
        const size_t c_step = AlignUp(c_need, desc_align_);
        if (dyn_desc_cursor + c_step > desc_half_cap_c ||
            !desc_buf_.EnsureRangeCommitted(desc_slot_off_c + dyn_desc_cursor, c_step)) {
            desc_skip_computes_.fetch_add(1, std::memory_order_relaxed);
            continue;
        }
        const size_t d_off = dyn_desc_cursor;
        dyn_desc_cursor += c_step;

        // Transition any bound rt_pool_ or vol_pool_ images to GENERAL (storage) or SHADER_READ_ONLY (sampled).
        // If the same slot is bound as both SampledImage (e.g. OpImageQuerySizeLod) and StorageImage
        // in the same dispatch, keep it in GENERAL throughout so there is no layout ping-pong or mismatch.
        uint64_t cs_storage_vol_mask[6]{}; // up to 384 vol slots
        uint64_t cs_storage_rt_mask[kMaxRtSlots / 64u]{}; // up to kMaxRtSlots rt slots
        for (size_t bi = 0; bi < cp->bindings.size() && bi < kMaxShaderBindings; ++bi) {
            if (cp->bindings[bi].type != 3u) continue;
            const int16_t vs = c.bound_vol_slot[bi];
            if (vs >= 0 && static_cast<uint32_t>(vs) < 384u) cs_storage_vol_mask[vs >> 6] |= (1ull << (vs & 63));
            const int16_t rs = c.bound_rt_slot[bi];
            if (rs >= 0 && static_cast<uint32_t>(rs) < kMaxRtSlots) cs_storage_rt_mask[rs >> 6] |= (1ull << (rs & 63));
            if (cp->bindings[bi].count > 1u) {
                uint32_t extra = 0u;
                if (const auto* elems = FindCsArrayElems(static_cast<uint32_t>(ci), static_cast<uint32_t>(bi), &extra)) {
                    for (uint32_t e = 0u; e < extra; ++e) {
                        const int16_t evs = elems[e].vol_slot;
                        if (evs >= 0 && static_cast<uint32_t>(evs) < 384u) cs_storage_vol_mask[evs >> 6] |= (1ull << (evs & 63));
                        const int16_t ers = elems[e].rt_slot;
                        if (ers >= 0 && static_cast<uint32_t>(ers) < kMaxRtSlots) cs_storage_rt_mask[ers >> 6] |= (1ull << (ers & 63));
                    }
                }
            }
        }
        VkImageMemoryBarrier cs_img_bars[32]{};
        uint32_t cs_img_bar_cnt = 0u;
        VkPipelineStageFlags cs_img_src_stages = 0u;
        auto flush_cs_img_bars = [&]() {
            if (cs_img_bar_cnt == 0u) return;
            ctx_->CmdPipelineBarrier(primary_cb_,
                                     cs_img_src_stages ? cs_img_src_stages : static_cast<VkPipelineStageFlags>(VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT),
                                     VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0,
                                     0, nullptr, 0, nullptr, cs_img_bar_cnt, cs_img_bars);
            cs_img_bar_cnt = 0u;
            cs_img_src_stages = 0u;
        };
        auto push_cs_img_bar = [&](VkImage img, VkImageLayout old_l, VkImageLayout new_l,
                                   const VkImageSubresourceRange& rng) {
            VkPipelineStageFlags src_st = 0u;
            VkAccessFlags src_acc = 0u;
            switch (old_l) {
            case VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL:
                src_st = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
                src_acc = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
                break;
            case VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL:
                src_st = VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
                src_acc = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
                break;
            case VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL:
                src_st = VK_PIPELINE_STAGE_TRANSFER_BIT;
                src_acc = VK_ACCESS_TRANSFER_WRITE_BIT;
                break;
            case VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL:
                src_st = VK_PIPELINE_STAGE_TRANSFER_BIT;
                src_acc = 0u;
                break;
            case VK_IMAGE_LAYOUT_GENERAL:
                src_st = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT |
                         VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
                src_acc = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT |
                          VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
                break;
            case VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL:
                src_st = VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
                src_acc = 0u;
                break;
            case VK_IMAGE_LAYOUT_UNDEFINED:
                src_st = VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
                src_acc = 0u;
                break;
            default:
                src_st = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
                src_acc = VK_ACCESS_MEMORY_WRITE_BIT;
                break;
            }
            VkImageMemoryBarrier& bar = cs_img_bars[cs_img_bar_cnt++];
            bar = {};
            bar.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
            bar.srcAccessMask = src_acc;
            bar.dstAccessMask = (new_l == VK_IMAGE_LAYOUT_GENERAL)
                                    ? (VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT)
                                    : VK_ACCESS_SHADER_READ_BIT;
            bar.oldLayout = old_l;
            bar.newLayout = new_l;
            bar.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            bar.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            bar.image = img;
            bar.subresourceRange = rng;
            cs_img_src_stages |= src_st;
            if (cs_img_bar_cnt == 32u) flush_cs_img_bars();
        };
        auto transition_cs_slots = [&](bool b_is_storage, int16_t vs, int16_t rs) {
            const bool vs_is_storage = b_is_storage ||
                                       (vs >= 0 && static_cast<uint32_t>(vs) < 384u &&
                                        ((cs_storage_vol_mask[vs >> 6] >> (vs & 63)) & 1ull) != 0ull);
            const VkImageLayout want_v = vs_is_storage ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            if (vs >= 0 && static_cast<uint32_t>(vs) < vol_pool_active_ &&
                vol_pool_[vs].image != VK_NULL_HANDLE && vol_pool_[vs].layout != want_v) {
                const VkImageSubresourceRange vrng = vol_pool_[vs].FullRange();
                if (vol_pool_[vs].layout == VK_IMAGE_LAYOUT_UNDEFINED && ctx_->CmdClearColorImage != nullptr) {
                    VkImageMemoryBarrier to_clr{};
                    to_clr.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                    to_clr.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                    to_clr.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
                    to_clr.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                    to_clr.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                    to_clr.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                    to_clr.image = vol_pool_[vs].image;
                    to_clr.subresourceRange = vrng;
                    ctx_->CmdPipelineBarrier(primary_cb_, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                                             VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &to_clr);
                    VkClearColorValue cv{};
                    ctx_->CmdClearColorImage(primary_cb_, vol_pool_[vs].image,
                                             VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &cv, 1, &vrng);
                    vol_pool_[vs].layout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                }
                push_cs_img_bar(vol_pool_[vs].image, vol_pool_[vs].layout, want_v, vrng);
                vol_pool_[vs].layout = want_v;
                if (want_v == VK_IMAGE_LAYOUT_GENERAL) frame.vol.Mark(static_cast<uint32_t>(vs));
            }
            if (rs < 0 || static_cast<uint32_t>(rs) >= rt_pool_active_ || rt_pool_[rs].image == VK_NULL_HANDLE) return;
            const bool rs_is_storage = b_is_storage ||
                                       (static_cast<uint32_t>(rs) < kMaxRtSlots &&
                                        ((cs_storage_rt_mask[rs >> 6] >> (rs & 63)) & 1ull) != 0ull);
            const VkImageLayout want = rs_is_storage ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            if (rt_pool_[rs].layout != want) {
                const VkImageSubresourceRange rrng{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
                if (rt_pool_[rs].layout == VK_IMAGE_LAYOUT_UNDEFINED) {
                    InitializeFrameRt(rt_pool_[rs], true);
                }
                push_cs_img_bar(rt_pool_[rs].image, rt_pool_[rs].layout, want, rrng);
                rt_pool_[rs].layout = want;
                if (want == VK_IMAGE_LAYOUT_GENERAL) {
                    rt_pool_[rs].used_this_frame = true;
                    frame.rt.Mark(static_cast<uint32_t>(rs));
                }
            }
        };
        for (size_t bi = 0; bi < cp->bindings.size() && bi < kMaxShaderBindings; ++bi) {
            const bool b_st = (cp->bindings[bi].type == 3u);
            const bool b_wr = b_st && (cp->bindings[bi].is_written || !cp->bindings[bi].is_read);
            transition_cs_slots(b_st, c.bound_vol_slot[bi], c.bound_rt_slot[bi]);
            if (b_wr && c.bound_rt_slot[bi] >= 0 && static_cast<uint32_t>(c.bound_rt_slot[bi]) < rt_pool_active_) {
                rt_pool_[c.bound_rt_slot[bi]].MarkRendered(gpu_submit_seq_ + 1ull);
            }
            if (cp->bindings[bi].count > 1u && (cp->bindings[bi].type == 2u || cp->bindings[bi].type == 3u)) {
                uint32_t extra = 0u;
                if (const auto* elems = FindCsArrayElems(static_cast<uint32_t>(ci), static_cast<uint32_t>(bi), &extra)) {
                    for (uint32_t e = 0u; e < extra; ++e) {
                        transition_cs_slots(b_st, elems[e].vol_slot, elems[e].rt_slot);
                        if (b_wr && elems[e].rt_slot >= 0 && static_cast<uint32_t>(elems[e].rt_slot) < rt_pool_active_) {
                            rt_pool_[elems[e].rt_slot].MarkRendered(gpu_submit_seq_ + 1ull);
                        }
                    }
                }
            }
        }
        if (__builtin_expect(cp->uses_bindless_tic_heap, 0)) {
            if (frame.rt.count > 0u) {
                uint32_t rkeep_cs = 0u;
                for (uint32_t ri_d = 0u; ri_d < frame.rt.count; ++ri_d) {
                    const uint32_t s = frame.rt.list[ri_d];
                    const bool is_st = (s < kMaxRtSlots && ((cs_storage_rt_mask[s >> 6] >> (s & 63)) & 1ull) != 0ull);
                    if (is_st) {
                        frame.rt.list[rkeep_cs++] = static_cast<uint16_t>(s);
                        continue;
                    }
                    frame.rt.contains[s] = 0u;
                    if (rt_pool_[s].image != VK_NULL_HANDLE &&
                        (rt_pool_[s].layout == VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL ||
                         rt_pool_[s].layout == VK_IMAGE_LAYOUT_GENERAL ||
                         rt_pool_[s].layout == VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL)) {
                        const VkImageSubresourceRange rrng{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
                        push_cs_img_bar(rt_pool_[s].image, rt_pool_[s].layout,
                                        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, rrng);
                        rt_pool_[s].layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                    }
                }
                frame.rt.count = rkeep_cs;
            }
            if (frame.vol.count > 0u) {
                uint32_t vkeep_cs = 0u;
                for (uint32_t vi_d = 0u; vi_d < frame.vol.count; ++vi_d) {
                    const uint32_t vs = frame.vol.list[vi_d];
                    const bool is_st = (vs < 384u && ((cs_storage_vol_mask[vs >> 6] >> (vs & 63)) & 1ull) != 0ull);
                    if (is_st) {
                        frame.vol.list[vkeep_cs++] = static_cast<uint16_t>(vs);
                        continue;
                    }
                    frame.vol.contains[vs] = 0u;
                    if (vol_pool_[vs].image != VK_NULL_HANDLE &&
                        (vol_pool_[vs].layout == VK_IMAGE_LAYOUT_GENERAL ||
                         vol_pool_[vs].layout == VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL)) {
                        push_cs_img_bar(vol_pool_[vs].image, vol_pool_[vs].layout,
                                        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, vol_pool_[vs].FullRange());
                        vol_pool_[vs].layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                    }
                }
                frame.vol.count = vkeep_cs;
            }
        }
        flush_cs_img_bars();

        if (!desc_bound) {
            VkDescriptorBufferBindingInfoEXT dbbi[2]{};
            dbbi[0].sType = VK_STRUCTURE_TYPE_DESCRIPTOR_BUFFER_BINDING_INFO_EXT;
            dbbi[0].address = desc_buf_.GpuBase() + desc_slot_off_c;
            dbbi[0].usage = VK_BUFFER_USAGE_RESOURCE_DESCRIPTOR_BUFFER_BIT_EXT |
                            VK_BUFFER_USAGE_SAMPLER_DESCRIPTOR_BUFFER_BIT_EXT;
            uint32_t dbbi_cnt = 1u;
            if (bindless_heap_ready_ && bindless_desc_buf_.GpuBase() != 0ull) {
                dbbi[1].sType = VK_STRUCTURE_TYPE_DESCRIPTOR_BUFFER_BINDING_INFO_EXT;
                dbbi[1].address = bindless_desc_buf_.GpuBase() + static_cast<size_t>(cur_slot_) * bindless_desc_stride_;
                dbbi[1].usage = VK_BUFFER_USAGE_RESOURCE_DESCRIPTOR_BUFFER_BIT_EXT |
                                VK_BUFFER_USAGE_SAMPLER_DESCRIPTOR_BUFFER_BIT_EXT;
                dbbi_cnt = 2u;
            }
            ctx_->CmdBindDescriptorBuffersEXT(primary_cb_, dbbi_cnt, dbbi);
            desc_bound = true;
        }

        uint8_t* set_ptr = desc_buf_.MappedBase() + desc_slot_off_c + d_off;
        const uint64_t safe_va = DefaultUboVa();
        const size_t cis_dsz_c = ctx_->desc_buf_props.combinedImageSamplerDescriptorSize;
        const size_t sdsz_c = ctx_->desc_buf_props.storageImageDescriptorSize;
        const uint32_t cs_desc_ep = desc_cache_epoch_ ^ (tex_cache_.ViewDestroyEpoch() * 2654435761u);
        auto write_cs_cis = [&](const CachedTexture& t, uint8_t* out_dst, VkSampler smp,
                                bool want_arr_v, bool use_gen_v, uint8_t b_tex_type) {
            const VkImageView iv = IsFallbackTexturePtr(&t)
                                       ? FallbackViewForTexType(b_tex_type, &t)
                                       : ((want_arr_v && t.view_2d_array != VK_NULL_HANDLE) ? t.view_2d_array : t.view);
            const VkSampler eff_s = (smp != VK_NULL_HANDLE) ? smp : tex_cache_.DefaultSampler();
            if (cis_dsz_c <= sizeof(CsCisCacheSlot::bytes)) {
                const uint64_t hk = (reinterpret_cast<uintptr_t>(iv) * 11400714819323198485ull) ^
                                    (reinterpret_cast<uintptr_t>(eff_s) * 14029467366897019727ull) ^
                                    (use_gen_v ? 0x9E3779B97F4A7C15ull : 0ull);
                auto& slot = cs_cis_cache_[(hk >> 55) & 511u];
                if (slot.epoch == cs_desc_ep && slot.view == iv && slot.sampler == eff_s &&
                    slot.is_general == static_cast<uint8_t>(use_gen_v ? 1u : 0u)) {
                    std::memcpy(out_dst, slot.bytes, cis_dsz_c);
                    return;
                }
                VkDescriptorImageInfo dii{};
                dii.sampler = eff_s;
                dii.imageView = iv;
                dii.imageLayout = use_gen_v ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                VkDescriptorGetInfoEXT gi{};
                gi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT;
                gi.type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
                gi.data.pCombinedImageSampler = &dii;
                ctx_->GetDescriptorEXT(ctx_->device, &gi, cis_dsz_c, slot.bytes);
                slot.view = iv;
                slot.sampler = eff_s;
                slot.epoch = cs_desc_ep;
                slot.is_general = static_cast<uint8_t>(use_gen_v ? 1u : 0u);
                std::memcpy(out_dst, slot.bytes, cis_dsz_c);
                return;
            }
            if (use_gen_v || (iv != t.view && (!want_arr_v || iv != t.view_2d_array))) {
                VkDescriptorImageInfo dii{};
                dii.sampler = eff_s;
                dii.imageView = iv;
                dii.imageLayout = use_gen_v ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                VkDescriptorGetInfoEXT gi{};
                gi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT;
                gi.type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
                gi.data.pCombinedImageSampler = &dii;
                ctx_->GetDescriptorEXT(ctx_->device, &gi, cis_dsz_c, out_dst);
            } else {
                tex_cache_.WriteDescriptor(t, out_dst, smp, want_arr_v);
            }
        };
        for (size_t bi = 0; bi < cp->bindings.size(); ++bi) {
            const auto& b = cp->bindings[bi];
            uint8_t* dst = set_ptr + cp->binding_offsets[bi];
            if (b.type == 0u) {
                const uint64_t cb_va = (b.cbuf_index < 8u && c.cbuf_gpu_va[b.cbuf_index] != 0)
                                           ? c.cbuf_gpu_va[b.cbuf_index] : safe_va;
                const uint32_t cb_sz = (b.cbuf_index < 8u && c.cbuf_size[b.cbuf_index] > 0)
                                           ? c.cbuf_size[b.cbuf_index] : 256u;
                write_pbuf_ubo(dst, cb_va, cb_sz);
            } else if (b.type == 1u) {
                const uint64_t sb_va = (bi < kMaxShaderBindings && c.bound_ssbo_va[bi] != 0) ? c.bound_ssbo_va[bi] : safe_va;
                const uint32_t sb_sz = (bi < kMaxShaderBindings && c.bound_ssbo_sz[bi] > 0) ? c.bound_ssbo_sz[bi] : 256u;
                WriteFrameSsbo(frame, dst, sb_va, sb_sz);
            } else if (b.type == 2u) {
                const auto* tex = (bi < kMaxShaderBindings && c.bound_tex[bi])
                                      ? static_cast<const CachedTexture*>(c.bound_tex[bi])
                                      : fallback_tex_;
                if (tex == nullptr || tex->view == VK_NULL_HANDLE) tex = fallback_tex_;
                const VkSampler samp = (bi < kMaxShaderBindings && c.bound_sampler[bi] != 0)
                                           ? reinterpret_cast<VkSampler>(c.bound_sampler[bi])
                                           : VK_NULL_HANDLE;
                if (tex != nullptr && tex->view != VK_NULL_HANDLE) {
                    const int16_t vs_s = (bi < kMaxShaderBindings) ? c.bound_vol_slot[bi] : -1;
                    const int16_t rs_s = (bi < kMaxShaderBindings) ? c.bound_rt_slot[bi] : -1;
                    const bool use_general =
                        (vs_s >= 0 && static_cast<uint32_t>(vs_s) < 384u &&
                         ((cs_storage_vol_mask[vs_s >> 6] >> (vs_s & 63)) & 1ull) != 0ull) ||
                        (rs_s >= 0 && static_cast<uint32_t>(rs_s) < kMaxRtSlots &&
                         ((cs_storage_rt_mask[rs_s >> 6] >> (rs_s & 63)) & 1ull) != 0ull);
                    const bool want_arr = (b.tex_type == 3u);
                    write_cs_cis(*tex, dst, samp, want_arr, use_general, b.tex_type);
                    if (b.count > 1u) {
                        uint32_t extra = 0u;
                        const auto* elems = FindCsArrayElems(static_cast<uint32_t>(ci), static_cast<uint32_t>(bi), &extra);
                        for (uint32_t ai = 1u; ai < b.count; ++ai) {
                            uint8_t* adst = dst + static_cast<size_t>(ai) * cis_dsz_c;
                            const CachedTexture* atex = (elems != nullptr && ai - 1u < extra && elems[ai - 1u].tex != nullptr)
                                                            ? static_cast<const CachedTexture*>(elems[ai - 1u].tex)
                                                            : fallback_tex_;
                            if (atex == nullptr || atex->view == VK_NULL_HANDLE) atex = fallback_tex_;
                            const VkSampler asamp = (elems != nullptr && ai - 1u < extra && elems[ai - 1u].sampler != 0ull)
                                                        ? reinterpret_cast<VkSampler>(elems[ai - 1u].sampler)
                                                        : VK_NULL_HANDLE;
                            const int16_t avs = (elems != nullptr && ai - 1u < extra) ? elems[ai - 1u].vol_slot : -1;
                            const int16_t ars = (elems != nullptr && ai - 1u < extra) ? elems[ai - 1u].rt_slot : -1;
                            const bool a_use_gen =
                                (avs >= 0 && static_cast<uint32_t>(avs) < 384u &&
                                 ((cs_storage_vol_mask[avs >> 6] >> (avs & 63)) & 1ull) != 0ull) ||
                                (ars >= 0 && static_cast<uint32_t>(ars) < kMaxRtSlots &&
                                 ((cs_storage_rt_mask[ars >> 6] >> (ars & 63)) & 1ull) != 0ull);
                            if (atex != nullptr && atex->view != VK_NULL_HANDLE) {
                                write_cs_cis(*atex, adst, asamp, want_arr, a_use_gen, b.tex_type);
                            } else {
                                std::memcpy(adst, dst, cis_dsz_c);
                            }
                        }
                    }
                }
            } else if (b.type == 4u || b.type == 5u) {
                VkDescriptorAddressInfoEXT ai{};
                ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_ADDRESS_INFO_EXT;
                const bool has_tb = (bi < kMaxShaderBindings && c.bound_ssbo_va[bi] != 0);
                ai.address = has_tb ? c.bound_ssbo_va[bi] : safe_va;
                ai.range = (has_tb && c.bound_ssbo_sz[bi] > 0) ? c.bound_ssbo_sz[bi] : 256u;
                const VkFormat tb_fmt = has_tb ? static_cast<VkFormat>(c.bound_sampler[bi]) : VK_FORMAT_UNDEFINED;
                ai.format = (tb_fmt != VK_FORMAT_UNDEFINED) ? tb_fmt : MapImgFormatToVk(b.img_format);
                VkDescriptorGetInfoEXT gi{};
                gi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT;
                gi.type = (b.type == 4u) ? VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER
                                         : VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER;
                if (b.type == 4u) gi.data.pUniformTexelBuffer = &ai;
                else gi.data.pStorageTexelBuffer = &ai;
                const size_t dsz = (b.type == 4u) ? ctx_->desc_buf_props.uniformTexelBufferDescriptorSize
                                                  : ctx_->desc_buf_props.storageTexelBufferDescriptorSize;
                ctx_->GetDescriptorEXT(ctx_->device, &gi, dsz, dst);
            } else if (b.type == 3u) {
                const auto* tex = (bi < kMaxShaderBindings && c.bound_tex[bi])
                                      ? static_cast<const CachedTexture*>(c.bound_tex[bi])
                                      : fallback_tex_;
                if (tex == nullptr || tex->view == VK_NULL_HANDLE) tex = fallback_tex_;
                if (tex != nullptr && tex->view != VK_NULL_HANDLE) {
                    VkDescriptorImageInfo dii{};
                    dii.imageView = tex->view;
                    dii.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
                    VkDescriptorGetInfoEXT gi{};
                    gi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT;
                    gi.type = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
                    gi.data.pStorageImage = &dii;
                    ctx_->GetDescriptorEXT(ctx_->device, &gi, sdsz_c, dst);
                    if (b.count > 1u) {
                        uint32_t extra = 0u;
                        const auto* elems = FindCsArrayElems(static_cast<uint32_t>(ci), static_cast<uint32_t>(bi), &extra);
                        for (uint32_t ai = 1u; ai < b.count; ++ai) {
                            uint8_t* adst = dst + static_cast<size_t>(ai) * sdsz_c;
                            const CachedTexture* atex = (elems != nullptr && ai - 1u < extra && elems[ai - 1u].tex != nullptr)
                                                            ? static_cast<const CachedTexture*>(elems[ai - 1u].tex)
                                                            : fallback_tex_;
                            if (atex == nullptr || atex->view == VK_NULL_HANDLE) atex = fallback_tex_;
                            if (atex != nullptr && atex->view != VK_NULL_HANDLE) {
                                VkDescriptorImageInfo adii{};
                                adii.imageView = atex->view;
                                adii.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
                                VkDescriptorGetInfoEXT agi{};
                                agi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT;
                                agi.type = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
                                agi.data.pStorageImage = &adii;
                                ctx_->GetDescriptorEXT(ctx_->device, &agi, sdsz_c, adst);
                            } else {
                                std::memcpy(adst, dst, sdsz_c);
                            }
                        }
                    }
                }
            }
        }

        if (pend_any || (pend_ind_wr && c.indirect_gpu_va != 0ull)) {
            ++cs_bars_total;
            const bool tracked = ((c.barrier_flags & kCsBarrierTracked) != 0u);
            if (tracked) ++cs_bars_tracked;
            const uint64_t ssbo_lo_va = ssbo_pool_.GpuBase();
            const uint64_t ssbo_hi_va = ssbo_lo_va + ssbo_pool_.Capacity();
            bool cur_has_buf = false;
            if (c.cbuf_mask != 0u && ssbo_lo_va != 0ull) {
                for (uint32_t s = 0; s < 8u; ++s) {
                    if ((c.cbuf_mask & (1u << s)) != 0u &&
                        c.cbuf_gpu_va[s] >= ssbo_lo_va && c.cbuf_gpu_va[s] < ssbo_hi_va) {
                        cur_has_buf = true;
                        break;
                    }
                }
            }
            bool cur_has_img = cp->uses_bindless_tic_heap;
            bool cur_buf_wr = (cp->has_bda_span_table && (cp->has_ssbo_write || cp->has_wr_ssbo));
            bool cur_img_wr = false;
            for (size_t bi = 0; bi < cp->bindings.size() && bi < kMaxShaderBindings; ++bi) {
                const auto& b = cp->bindings[bi];
                if (b.type == 1u || b.type == 4u || b.type == 5u) {
                    cur_has_buf = true;
                    if (b.is_written || b.type == 5u) cur_buf_wr = true;
                } else if (b.type == 2u || b.type == 3u) {
                    cur_has_img = true;
                    if (b.type == 3u && (b.is_written || !b.is_read)) cur_img_wr = true;
                }
            }
            const bool pend_has_buf_w = (pend_any_buf_wr || n_w_buf > 0u);
            const bool pend_has_img_w = (n_w_img > 0u);
            const bool domain_hazard =
                (pend_has_buf_w && cur_has_buf) || (pend_has_img_w && cur_has_img) ||
                (cur_buf_wr && n_r_buf > 0u) || (cur_img_wr && n_r_img > 0u);
            const bool ind_preclamped_now =
                (pre_clamped_pos < pre_clamped_cnt && pre_clamped[pre_clamped_pos].cs_idx == ci);
            const uint64_t cur_ind_ioff_chk =
                (!ind_preclamped_now && c.indirect_gpu_va != 0ull && ctx_->CmdDispatchIndirect != nullptr)
                    ? resolve_ind_ioff(c.indirect_gpu_va)
                    : UINT64_MAX;
            const uint64_t cur_ind_hva_chk =
                (cur_ind_ioff_chk != UINT64_MAX) ? (ssbo_pool_.GpuBase() + cur_ind_ioff_chk) : 0ull;
            const bool ind_buf_hazard =
                (cur_ind_hva_chk != 0ull) &&
                (pend_ind_wr || buf_overlaps(pend_w_buf, n_w_buf, cur_ind_hva_chk, cur_ind_hva_chk + 12ull));
            bool need_cs_bar =
                pend_overflow ||
                ind_buf_hazard ||
                (cp->uses_bindless_tic_heap && pend_has_img_w) ||
                ((cp->has_ssbo_handle_program || cp->bindless_table_count > 0u) &&
                 (pend_has_buf_w || (cur_buf_wr && n_r_buf > 0u))) ||
                (!tracked && (c.barrier_flags & kCsBarrierBefore) != 0u && domain_hazard);
            if (!need_cs_bar && n_w_buf > 0u) {
                for (uint32_t s = 0; s < 8u && !need_cs_bar; ++s) {
                    if ((c.cbuf_mask & (1u << s)) != 0u && c.cbuf_gpu_va[s] != 0) {
                        const uint64_t lo = c.cbuf_gpu_va[s];
                        const uint64_t hi = lo + (c.cbuf_size[s] ? c.cbuf_size[s] : 256u);
                        if (buf_overlaps(pend_w_buf, n_w_buf, lo, hi)) need_cs_bar = true;
                    }
                }
            }
            for (size_t bi = 0; bi < cp->bindings.size() && bi < kMaxShaderBindings && !need_cs_bar; ++bi) {
                const auto& b = cp->bindings[bi];
                if (b.type == 1u || b.type == 4u || b.type == 5u) {
                    const uint64_t va = c.bound_ssbo_va[bi];
                    if (va == 0) continue;
                    const uint64_t hi = va + (c.bound_ssbo_sz[bi] ? c.bound_ssbo_sz[bi] : 256u);
                    const bool wr = b.is_written || b.type == 5u;
                    if (buf_overlaps(pend_w_buf, n_w_buf, va, hi) ||
                        (wr && buf_overlaps(pend_r_buf, n_r_buf, va, hi))) {
                        need_cs_bar = true;
                    }
                } else if (b.type == 2u || b.type == 3u) {
                    const bool wr = (b.type == 3u) && (b.is_written || !b.is_read);
                    const void* tx = c.bound_tex[bi];
                    const int16_t rs = c.bound_rt_slot[bi];
                    const int16_t vs = c.bound_vol_slot[bi];
                    if (img_matches(pend_w_img, n_w_img, tx, rs, vs) ||
                        (wr && img_matches(pend_r_img, n_r_img, tx, rs, vs))) {
                        need_cs_bar = true;
                    }
                    if (!need_cs_bar && b.count > 1u) {
                        uint32_t extra = 0u;
                        if (const auto* elems = FindCsArrayElems(static_cast<uint32_t>(ci), static_cast<uint32_t>(bi), &extra)) {
                            for (uint32_t e = 0u; e < extra && !need_cs_bar; ++e) {
                                if (img_matches(pend_w_img, n_w_img, elems[e].tex, elems[e].rt_slot, elems[e].vol_slot) ||
                                    (wr && img_matches(pend_r_img, n_r_img, elems[e].tex, elems[e].rt_slot, elems[e].vol_slot))) {
                                    need_cs_bar = true;
                                }
                            }
                        }
                    }
                }
            }
            if (need_cs_bar) {
                ++cs_bars_emitted;
                const bool need_ind_stage = ind_buf_hazard || (cur_ind_hva_chk != 0ull) || (c.indirect_gpu_va != 0ull);
                emit_cs_barrier(
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT |
                        (need_ind_stage ? static_cast<VkPipelineStageFlags>(VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT) : 0u),
                    VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                        VK_ACCESS_UNIFORM_READ_BIT |
                        (need_ind_stage ? static_cast<VkAccessFlags>(VK_ACCESS_INDIRECT_COMMAND_READ_BIT) : 0u));
            }
        }

        uint64_t best_ioff = UINT64_MAX;
        VkBuffer ind_cs_buf = ssbo_pool_.Handle();
        VkDeviceSize ind_cs_off = 0;
        const size_t ind_slot_base = static_cast<size_t>(cur_slot_) * kIndClampSlotBytes;
        if (pre_clamped_pos < pre_clamped_cnt && pre_clamped[pre_clamped_pos].cs_idx == ci) {
            best_ioff = 0ull; // sentinel: already clamped in ind_clamp_buf_
            ind_cs_buf = ind_clamp_buf_.Handle();
            ind_cs_off = ind_slot_base + kIndClampOutBase +
                         static_cast<size_t>(pre_clamped[pre_clamped_pos++].cmd_idx) * 32u;
        } else if (c.indirect_gpu_va != 0 && ctx_->CmdDispatchIndirect != nullptr && !gpu_written_ranges_.empty()) {
            const uint64_t ssbo_base = ssbo_pool_.GpuBase();
            best_ioff = resolve_ind_ioff(c.indirect_gpu_va);
            if (best_ioff != UINT64_MAX) {
                ind_cs_off = best_ioff;
                if (ind_clamp_pipe_ != VK_NULL_HANDLE && ind_clamp_buf_.MappedBase() != nullptr &&
                    ctx_->CmdPushConstants != nullptr && ind_clamp_cursor_ < kMaxIndClampCmds &&
                    best_ioff + 12ull <= ssbo_pool_.Capacity()) {
                    auto* jobs_cpu = reinterpret_cast<IndClampJob*>(
                        ind_clamp_buf_.MappedBase() + ind_slot_base + kIndClampJobsBase);
                    const uint32_t first_cmd_idx = ind_clamp_cursor_;
                    const uint32_t cmd_idx0 = ind_clamp_cursor_++;
                    const uint64_t hva0 = ssbo_base + best_ioff;
                    jobs_cpu[cmd_idx0] = {hva0, cmd_idx0 * 8u, UINT32_MAX};
                    uint32_t batch_jobs = 1u;
                    bool any_job_overlaps_pend =
                        pend_overflow || buf_overlaps(pend_w_buf, n_w_buf, hva0, hva0 + 12ull);
                    pre_clamped_cnt = 0u;
                    pre_clamped_pos = 0u;
                    CsBufRng lk_w_buf[64]{};
                    uint32_t lk_n_w = 0u;
                    bool lk_untracked = false;
                    auto record_lk_writes = [&](const ComputeDispatchPacket& dc, const shader::CompiledPipeline* dcp) {
                        if (dcp->has_bda_span_table || dcp->has_ssbo_handle_program || dcp->bindless_table_count > 0u) {
                            lk_untracked = true;
                            return;
                        }
                        bool saw_wr = false;
                        for (size_t bi = 0; bi < dcp->bindings.size() && bi < kMaxShaderBindings; ++bi) {
                            const auto& b = dcp->bindings[bi];
                            if ((b.type == 1u || b.type == 4u || b.type == 5u) && (b.is_written || b.type == 5u)) {
                                const uint64_t va = dc.bound_ssbo_va[bi];
                                if (va == 0ull || lk_n_w >= 64u) {
                                    lk_untracked = true;
                                    return;
                                }
                                const uint64_t hi = va + (dc.bound_ssbo_sz[bi] ? dc.bound_ssbo_sz[bi] : 256u);
                                lk_w_buf[lk_n_w++] = {va, hi};
                                saw_wr = true;
                            }
                        }
                        if ((dcp->has_ssbo_write || dcp->has_wr_ssbo) && !saw_wr) lk_untracked = true;
                    };
                    record_lk_writes(c, cp);
                    const uint32_t next_copy_cs =
                        (copies.gpu_copies != nullptr && copies.next_gpu_copy_idx < copies.gpu_copies->size() &&
                         (*copies.gpu_copies)[copies.next_gpu_copy_idx].before_pass_index <= pass_limit)
                            ? (*copies.gpu_copies)[copies.next_gpu_copy_idx].before_compute_index
                            : UINT32_MAX;
                    const uint32_t next_splice_cs =
                        (copies.next_cb_splice_idx < pending_cb_splices_.size() &&
                         pending_cb_splices_[copies.next_cb_splice_idx].before_pass_index <= pass_limit)
                            ? pending_cb_splices_[copies.next_cb_splice_idx].before_compute_index
                            : UINT32_MAX;
                    const uint32_t stop_cs = std::min(next_copy_cs, next_splice_cs);
                    for (size_t lk = ci + 1u;
                         !lk_untracked && lk < frame.inputs.computes->size() && lk < stop_cs &&
                         (*frame.inputs.computes)[lk].before_pass_index <= pass_limit &&
                         batch_jobs < 64u && ind_clamp_cursor_ < kMaxIndClampCmds;
                         ++lk) {
                        const auto& lc = (*frame.inputs.computes)[lk];
                        if (lc.hmma_chain_skip || lc.hmma_blit_src_rt >= 0 || lc.pipeline_id == 0u) break;
                        if (lc.indirect_gpu_va == 0ull) break;
                        const auto* lcp = pipe_cache_.FindById(lc.pipeline_id);
                        if (lcp == nullptr || lcp->pipeline == VK_NULL_HANDLE) break;
                        const uint64_t lk_ioff = resolve_ind_ioff(lc.indirect_gpu_va);
                        if (lk_ioff == UINT64_MAX || lk_ioff + 12ull > ssbo_pool_.Capacity()) break;
                        const uint64_t lk_hva = ssbo_base + lk_ioff;
                        if (buf_overlaps(lk_w_buf, lk_n_w, lk_hva, lk_hva + 12ull)) break;
                        if (buf_overlaps(pend_w_buf, n_w_buf, lk_hva, lk_hva + 12ull)) {
                            any_job_overlaps_pend = true;
                        }
                        const uint32_t lcmd = ind_clamp_cursor_++;
                        jobs_cpu[lcmd] = {lk_hva, lcmd * 8u, UINT32_MAX};
                        pre_clamped[pre_clamped_cnt++] = {lk, lcmd};
                        ++batch_jobs;
                        record_lk_writes(lc, lcp);
                    }
                    const uint64_t slot_va = ind_clamp_buf_.GpuBase() + ind_slot_base;
                    const IndClampPushConsts ipc{
                        slot_va + kIndClampJobsBase + static_cast<uint64_t>(first_cmd_idx) * sizeof(IndClampJob),
                        slot_va + kIndClampOutBase,
                        slot_va,
                        batch_jobs,
                        (ctx_->props.limits.maxComputeWorkGroupCount[0] < 65535u)
                            ? ctx_->props.limits.maxComputeWorkGroupCount[0] : 65535u,
                        (ctx_->props.limits.maxComputeWorkGroupCount[1] < 65535u)
                            ? ctx_->props.limits.maxComputeWorkGroupCount[1] : 65535u,
                        (ctx_->props.limits.maxComputeWorkGroupCount[2] < 65535u)
                            ? ctx_->props.limits.maxComputeWorkGroupCount[2] : 65535u,
                    };
                    if (pend_any && any_job_overlaps_pend) {
                        const VkBufferMemoryBarrier pre_cbb[2]{
                            {VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER, nullptr,
                             VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                             VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                             VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
                             ssbo_pool_.Handle(), 0u, VK_WHOLE_SIZE},
                            {VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER, nullptr,
                             VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                             VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                             VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
                             ind_clamp_buf_.Handle(), 0u, VK_WHOLE_SIZE},
                        };
                        ctx_->CmdPipelineBarrier(primary_cb_,
                                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                                 0, 0, nullptr, 2, pre_cbb, 0, nullptr);
                        clear_pend();
                    }
                    ctx_->CmdBindPipeline(primary_cb_, VK_PIPELINE_BIND_POINT_COMPUTE, ind_clamp_pipe_);
                    last_cs_pipe = ind_clamp_pipe_;
                    ctx_->CmdPushConstants(primary_cb_, ind_clamp_layout_, VK_SHADER_STAGE_COMPUTE_BIT,
                                           0u, sizeof(ipc), &ipc);
                    ctx_->CmdDispatch(primary_cb_, (batch_jobs + 63u) / 64u, 1u, 1u);
                    const VkBufferMemoryBarrier cbb{
                        VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER, nullptr,
                        VK_ACCESS_SHADER_WRITE_BIT,
                        VK_ACCESS_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_SHADER_READ_BIT |
                            VK_ACCESS_SHADER_WRITE_BIT,
                        VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
                        ind_clamp_buf_.Handle(), 0u, VK_WHOLE_SIZE};
                    ctx_->CmdPipelineBarrier(primary_cb_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                             VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT |
                                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                             0, 0, nullptr, 1, &cbb, 0, nullptr);
                    ind_cs_buf = ind_clamp_buf_.Handle();
                    ind_cs_off = ind_slot_base + kIndClampOutBase + static_cast<size_t>(cmd_idx0) * 32u;
                }
            }
        }

        if (cp->pipeline != last_cs_pipe) {
            ctx_->CmdBindPipeline(primary_cb_, VK_PIPELINE_BIND_POINT_COMPUTE, cp->pipeline);
            last_cs_pipe = cp->pipeline;
        }
        if (cp->uses_rescaling && ctx_->CmdPushConstants != nullptr) {
            const uint32_t rc[6]{0, 0, 0, 0, 0, 0};
            ctx_->CmdPushConstants(primary_cb_, cp->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(rc), rc);
        }
        if (cp->bindless_table_count > 0u && ctx_->CmdPushConstants != nullptr) {
            const size_t bti = static_cast<size_t>(ci) * 2u;
            const uint64_t bt0 = (bti < comp_bindless_table_bases_.size()) ? comp_bindless_table_bases_[bti] : 0ull;
            const uint64_t bt1 = (bti + 1u < comp_bindless_table_bases_.size()) ? comp_bindless_table_bases_[bti + 1u] : 0ull;
            const uint32_t btw[4] = {
                static_cast<uint32_t>(bt0), static_cast<uint32_t>(bt0 >> 32),
                static_cast<uint32_t>(bt1), static_cast<uint32_t>(bt1 >> 32),
            };
            ctx_->CmdPushConstants(primary_cb_, cp->layout, VK_SHADER_STAGE_COMPUTE_BIT, 32u, 16u, btw);
        }
        const uint32_t buf_idx = 0;
        const VkDeviceSize off_dev = d_off;
        ctx_->CmdSetDescriptorBufferOffsetsEXT(primary_cb_, VK_PIPELINE_BIND_POINT_COMPUTE,
                                               cp->layout, 0, 1, &buf_idx, &off_dev);
        if (cp->uses_bindless_tic_heap && bindless_heap_ready_) {
            const uint32_t hbi = 1u;
            const VkDeviceSize hoff = 0u;
            ctx_->CmdSetDescriptorBufferOffsetsEXT(primary_cb_, VK_PIPELINE_BIND_POINT_COMPUTE,
                                                   cp->layout, 2u, 1u, &hbi, &hoff);
        }
        const bool prof_cs = do_gpu_prof && (gpu_prof_next_q + 2u <= kGpuProfileQueryCap);
        uint16_t cs_q0 = 0, cs_q1 = 0;
        if (prof_cs) {
            cs_q0 = static_cast<uint16_t>(gpu_prof_next_q++);
            cs_q1 = static_cast<uint16_t>(gpu_prof_next_q++);
            ctx_->CmdWriteTimestamp(primary_cb_, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, query_pool_, cs_q0);
        }
#ifndef MARIACHII_PUBLIC_BUILD
        const auto probe_visibility = [&] {
            const VkMemoryBarrier visible{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                VK_ACCESS_MEMORY_WRITE_BIT, VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT};
            ctx_->CmdPipelineBarrier(primary_cb_, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                     VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &visible, 0, nullptr, 0, nullptr);
        };
        if (frame_hot_cfg_.probe_compute_sync & 1u) probe_visibility();
#endif
        bool did_ind_cs = false;
        if (best_ioff != UINT64_MAX) {
            ctx_->CmdDispatchIndirect(primary_cb_, ind_cs_buf, ind_cs_off);
            did_ind_cs = true;
        }
        if (!did_ind_cs) {
            ctx_->CmdDispatch(primary_cb_, c.grid[0], c.grid[1], c.grid[2]);
        }
#ifndef MARIACHII_PUBLIC_BUILD
        if (frame_hot_cfg_.probe_compute_sync & 2u) probe_visibility();
#endif
        if (prof_cs) {
            ctx_->CmdWriteTimestamp(primary_cb_, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, query_pool_, cs_q1);
            gpu_prof_spans.push_back({0u, static_cast<uint16_t>(ci), cs_q0, cs_q1, 1u, 0u, 0u,
                                      c.code_va, c.grid[0], c.grid[1], c.grid[2]});
        }
        if (frame.readback.want_mid_cpu_rb && !frame.readback.mid_cpu_rb_emitted && static_cast<uint32_t>(ci) == frame.readback.mid_cpu_rb_cut_cs) {
            EmitFrameMidReadback(frame);
        }

        // Record exact read/write footprint for hazard-driven inter-dispatch barriers (single end-of-batch barrier below)
        pend_any = true;
        const uint64_t rec_ssbo_lo = ssbo_pool_.GpuBase();
        const uint64_t rec_ssbo_hi = rec_ssbo_lo + ssbo_pool_.Capacity();
        if (rec_ssbo_lo != 0ull) {
            for (uint32_t s = 0; s < 8u; ++s) {
                if ((c.cbuf_mask & (1u << s)) != 0u &&
                    c.cbuf_gpu_va[s] >= rec_ssbo_lo && c.cbuf_gpu_va[s] < rec_ssbo_hi) {
                    add_buf(pend_r_buf, n_r_buf, c.cbuf_gpu_va[s],
                            c.cbuf_gpu_va[s] + (c.cbuf_size[s] ? c.cbuf_size[s] : 256u));
                }
            }
        }
        bool tracked_buf_wr = false;
        for (size_t bi = 0; bi < cp->bindings.size() && bi < kMaxShaderBindings; ++bi) {
            const auto& b = cp->bindings[bi];
            if (b.type == 1u || b.type == 4u || b.type == 5u) {
                const uint64_t va = c.bound_ssbo_va[bi];
                const bool wr = b.is_written || b.type == 5u;
                if (va == 0) {
                    if (wr) {
                        pend_any_buf_wr = true;
                        pend_overflow = true;
                    }
                    continue;
                }
                const uint64_t hi = va + (c.bound_ssbo_sz[bi] ? c.bound_ssbo_sz[bi] : 256u);
                if (wr) {
                    pend_any_buf_wr = true;
                    tracked_buf_wr = true;
                    add_buf(pend_w_buf, n_w_buf, va, hi);
                } else {
                    add_buf(pend_r_buf, n_r_buf, va, hi);
                }
            } else if (b.type == 2u || b.type == 3u) {
                const CsImgRef ir{c.bound_tex[bi], c.bound_rt_slot[bi], c.bound_vol_slot[bi]};
                const bool img_wr = (b.type == 3u) && (b.is_written || !b.is_read);
                if (img_wr) {
                    add_img(pend_w_img, n_w_img, ir);
                    const int32_t cs_rts = c.bound_rt_slot[bi];
                    if (cs_rts >= 0 && static_cast<uint32_t>(cs_rts) < rt_pool_active_) {
                        auto& cs_rt = rt_pool_[cs_rts];
                        if (cs_rt.linear_pitch > 0u) {
                            cs_rt.linear_dirty = true;
                        } else if (!frame.inputs.present_wsi && cs_rt.rt_va >= 0x100000ull) {
                            const uint32_t cbpp = VkFormatTexelBpp(cs_rt.vk_fmt);
                            const uint32_t cbh = cs_rt.bl_bh_gobs > 0u ? cs_rt.bl_bh_gobs : 1u;
                            const size_t cbl = (cbpp > 0u) ? BlockLinearSize(cs_rt.width, cs_rt.height, cbpp, cbh) : 0u;
                            if (cbl > 0u && cbl <= 256u * 1024u) {
                                cs_rt.bl_dirty = true;
                            }
                        }
                    }
                } else {
                    add_img(pend_r_img, n_r_img, ir);
                }
                if (b.count > 1u) {
                    uint32_t extra = 0u;
                    if (const auto* elems = FindCsArrayElems(static_cast<uint32_t>(ci), static_cast<uint32_t>(bi), &extra)) {
                        for (uint32_t e = 0u; e < extra; ++e) {
                            if (elems[e].tex == nullptr && elems[e].rt_slot < 0 && elems[e].vol_slot < 0) continue;
                            const CsImgRef eir{elems[e].tex, elems[e].rt_slot, elems[e].vol_slot};
                            if (img_wr) {
                                add_img(pend_w_img, n_w_img, eir);
                                const int32_t ecs_rts = elems[e].rt_slot;
                                if (ecs_rts >= 0 && static_cast<uint32_t>(ecs_rts) < rt_pool_active_) {
                                    auto& ecs_rt = rt_pool_[ecs_rts];
                                    if (ecs_rt.linear_pitch > 0u) {
                                        ecs_rt.linear_dirty = true;
                                    } else if (!frame.inputs.present_wsi && ecs_rt.rt_va >= 0x100000ull) {
                                        const uint32_t cbpp = VkFormatTexelBpp(ecs_rt.vk_fmt);
                                        const uint32_t cbh = ecs_rt.bl_bh_gobs > 0u ? ecs_rt.bl_bh_gobs : 1u;
                                        const size_t cbl = (cbpp > 0u) ? BlockLinearSize(ecs_rt.width, ecs_rt.height, cbpp, cbh) : 0u;
                                        if (cbl > 0u && cbl <= 256u * 1024u) {
                                            ecs_rt.bl_dirty = true;
                                        }
                                    }
                                }
                            } else {
                                add_img(pend_r_img, n_r_img, eir);
                            }
                        }
                    }
                }
            }
        }
        if ((cp->has_ssbo_write || cp->has_wr_ssbo) &&
            (!tracked_buf_wr || cp->has_bda_span_table || cp->has_ssbo_handle_program ||
             cp->bindless_table_count > 0u)) {
            pend_any_buf_wr = true;
            pend_overflow = true;
        }
        if (frame.capture.do_full_scan || frame.capture.live_pass_image_va == UINT64_MAX || frame.capture.image_compute) {
            for (size_t bi = 0; bi < cp->bindings.size() && bi < kMaxShaderBindings; ++bi) {
                const bool is_fog_cs = (c.code_va == 0x1475ff400ull);
                if (cp->bindings[bi].type != 3u && !(is_fog_cs && cp->bindings[bi].type == 2u)) continue;
                const int16_t vs = c.bound_vol_slot[bi];
                if (vs >= 0 && static_cast<uint32_t>(vs) < vol_pool_active_) {
                    const auto& vl = vol_pool_[vs];
                    ScanFrameImage(frame, true, static_cast<uint32_t>(ci), static_cast<uint32_t>(bi),
                                      vl.gpu_va, c.code_va, 0ull, vl.image, vl.layout, vl.format,
                                      vl.width, vl.height, (vl.tex_type == 2u) ? vl.depth : vl.array_layers,
                                      0u, 0u, vl.mip_levels, vl.array_layers, vl.tex_type == 2u);
                }
                const int16_t rs = c.bound_rt_slot[bi];
                if (rs >= 0 && static_cast<uint32_t>(rs) < rt_pool_active_) {
                    const auto& rt = rt_pool_[rs];
                    // A storage view can write integer payloads into a float
                    // allocation. Decode samples exactly as bound for this dispatch.
                    VkFormat format = rt.vk_fmt;
                    const auto* texture = static_cast<const CachedTexture*>(c.bound_tex[bi]);
                    const auto view = texture ? texture->view : VK_NULL_HANDLE;
                    if (view != VK_NULL_HANDLE && view != rt.view) {
                        if (view == rt.view_r32_uint) format = VK_FORMAT_R32_UINT;
                        else if (view == rt.view_r64_uint) format = VK_FORMAT_R64_UINT;
                        else if (view == rt.view_rgba_storage) format = VK_FORMAT_R8G8B8A8_UNORM;
                        else if (view == rt.view_e5b9g9r9) format = VK_FORMAT_E5B9G9R9_UFLOAT_PACK32;
                        else if (view == rt.view_unorm) format = tegra::SrgbToUnormAlias(rt.vk_fmt);
                        if (format == VK_FORMAT_UNDEFINED) format = rt.vk_fmt;
                    }
                    ScanFrameImage(frame, true, static_cast<uint32_t>(ci), static_cast<uint32_t>(bi),
                                      rt.rt_va, c.code_va, 0ull, rt.image, rt.layout, format,
                                      rt.width, rt.height, 1u, 0u, 0u, 1u, 1u, false, rs);
                } else if (is_fog_cs && vs < 0 && c.bound_tex[bi] != nullptr && c.bound_tex[bi] != fallback_tex_) {
                    const auto* t = static_cast<const CachedTexture*>(c.bound_tex[bi]);
                    const uint32_t tf = static_cast<uint32_t>(t->view_key & 0x7Fu);
                    const uint32_t tct = static_cast<uint32_t>((t->view_key >> 7) & 7u);
                    const uint32_t td = static_cast<uint32_t>((t->view_key >> 28) & 0xFFFFu);
                    const uint32_t tt = static_cast<uint32_t>((t->view_key >> 11) & 0xFu);
                    VkFormat tfmt = VK_FORMAT_R8G8B8A8_UNORM;
                    if (tf == 0x1Bu && tct == 2u) tfmt = VK_FORMAT_R16_UNORM;
                    else if (tf == 0x1Bu) tfmt = VK_FORMAT_R16_SFLOAT;
                    else if (tf == 0x03u || tf == 0x26u || tf == 0x2Bu) tfmt = VK_FORMAT_R16G16B16A16_SFLOAT;
                    else if (tf == 0x0Fu) tfmt = VK_FORMAT_R32_SFLOAT;
                    if (t->image != VK_NULL_HANDLE && (tf == 0x1Bu || tf == 0x03u || tf == 0x26u || tf == 0x2Bu || tf == 0x08u)) {
                        ScanFrameImage(frame, true, static_cast<uint32_t>(ci), static_cast<uint32_t>(bi),
                                          t->gpu_va, c.code_va, 0ull, t->image, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                          tfmt, t->width, t->height, td > 0 ? td : 1u, 0u, 0u, 1u,
                                          (tt == 5u && td > 0) ? td : 1u, tt == 2u);
                    }
                }
            }
        }
    }
    if (frame.readback.want_mid_cpu_rb && !frame.readback.mid_cpu_rb_emitted &&
        static_cast<uint32_t>(next_compute_idx) > frame.readback.mid_cpu_rb_cut_cs) {
        EmitFrameMidReadback(frame);
    }
    if (pend_ind_wr || (pend_any && (pend_any_buf_wr || n_w_buf > 0u || n_w_img > 0u || pend_overflow))) {
        bool img_only_tracked_pool = (!pend_ind_wr && !pend_any_buf_wr && n_w_buf == 0u && !pend_overflow && n_w_img > 0u);
        for (uint32_t wi = 0u; img_only_tracked_pool && wi < n_w_img; ++wi) {
            if (pend_w_img[wi].rt < 0 && pend_w_img[wi].vol < 0) img_only_tracked_pool = false;
        }
        if (!img_only_tracked_pool) {
            emit_cs_barrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT |
                                VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT |
                                VK_PIPELINE_STAGE_VERTEX_INPUT_BIT |
                                VK_PIPELINE_STAGE_VERTEX_SHADER_BIT |
                                VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
                                VK_PIPELINE_STAGE_TRANSFER_BIT,
                            VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                                VK_ACCESS_UNIFORM_READ_BIT | VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT |
                                VK_ACCESS_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_INDEX_READ_BIT |
                                VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);
        } else {
            clear_pend();
        }
    }
}

void ParallelRecorder::RecordMeshPass(FrameRecordState& frame, uint32_t p, const PassBatch& pass,
                                      bool& any_mesh_pass_emitted) {
    auto& [counter_stride, counter_slot_base, ind_fb_slot_off] = frame.mesh;
    auto& [do_gpu_prof, gpu_prof_spans, gpu_prof_next_q] = frame.profiling;
    auto& [desc_half_cap_c, desc_slot_off_c, dyn_desc_cursor, p_ubo_dsz, p_ssbo_dsz,
           p_use_inline_ubo, p_inline_ubo_w3, p_use_inline_ssbo, p_inline_ssbo_w3,
           use_pbuf_cache] = frame.descriptors;
    const bool prof_me = do_gpu_prof && (gpu_prof_next_q + 2u <= kGpuProfileQueryCap);
    uint16_t me_q0 = 0, me_q1 = 0;
    if (prof_me) {
        me_q0 = static_cast<uint16_t>(gpu_prof_next_q++);
        me_q1 = static_cast<uint16_t>(gpu_prof_next_q++);
        ctx_->CmdWriteTimestamp(primary_cb_, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, query_pool_, me_q0);
    }
    const uint32_t d0 = pass.first_draw;
    const uint32_t d1 = d0 + pass.draw_count;
    bool mesh_desc_bound = false;
    bool dispatched_any = false;
    uint8_t* desc_cpu_m = desc_buf_.MappedBase() + desc_slot_off_c;
    const uint32_t buf_idx_m = 0u;
    const uint64_t ma_base_gpu = mesh_arena_.GpuBase();
    const bool has_rejected_m = (dbg_state_ != nullptr && dbg_state_->HasRejectedShaders());

    auto write_ssbo_desc = [&](uint8_t* dst, uint64_t addr, uint64_t range) {
        WriteFrameSsbo(frame, dst, addr, range);
    };

    // Synchronize previous pass's vertex reads of mesh_arena_ before this pass reuses mesh_bump / task_arena.
    const size_t pass_counter_off = counter_slot_base + (p % kMeshCountersPerSlot) * counter_stride;
    if (any_mesh_pass_emitted) {
        VkMemoryBarrier pre_rst{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                                VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                                    VK_ACCESS_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT,
                                VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT |
                                    VK_ACCESS_SHADER_WRITE_BIT};
        ctx_->CmdPipelineBarrier(primary_cb_,
                                 VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT |
                                     VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 0, 1, &pre_rst, 0, nullptr, 0, nullptr);
    }
    any_mesh_pass_emitted = true;

    struct BatchedMeshDraw {
        uint32_t di;
        const shader::CompiledPipeline* cp;
        VkDeviceSize off_dev;
        VkDeviceSize prep_off;
        VkDeviceSize dist_off;
        uint32_t prep_pc[2];
        bool is_ind_prep;
    };
    static std::vector<BatchedMeshDraw> s_batch_mesh;
    static std::vector<uint32_t> s_mesh_order;
    s_batch_mesh.clear();
    bool any_prep_pass = false;
    bool any_task_pass = false;
    bool zeroed_skipped_mesh = false;
    const size_t prep_step = AlignUp(
        static_cast<size_t>(mesh_ind_prep_desc_size_ > 0u ? mesh_ind_prep_desc_size_ : desc_align_),
        desc_align_);
    const size_t mb_slot_base = static_cast<size_t>(cur_slot_) * kMeshBatchSlotBytes;
    const bool can_bda_prep =
        (mesh_ind_prep_batch_pipe_ != VK_NULL_HANDLE && mesh_batch_buf_.MappedBase() != nullptr &&
         ctx_->CmdPushConstants != nullptr);
    const bool can_bda_dist =
        (mesh_dist_batch_pipe_ != VK_NULL_HANDLE && mesh_batch_buf_.MappedBase() != nullptr &&
         ctx_->CmdPushConstants != nullptr);
    auto* prep_jobs_cpu = can_bda_prep
        ? reinterpret_cast<MeshPrepJob*>(mesh_batch_buf_.MappedBase() + mb_slot_base + kMeshPrepJobsBase)
        : nullptr;
    auto* dist_jobs_cpu = can_bda_dist
        ? reinterpret_cast<MeshDistJob*>(mesh_batch_buf_.MappedBase() + mb_slot_base + kMeshDistJobsBase)
        : nullptr;
    const uint32_t pass_prep_first = mesh_prep_cursor_;
    const uint32_t pass_dist_first = mesh_dist_cursor_;
    uint32_t pass_prep_bda_cnt = 0u;
    uint32_t pass_dist_bda_cnt = 0u;
    bool any_legacy_prep = false;
    bool any_legacy_dist = false;
    const uint64_t counter_pass_va = mesh_counter_.GpuBase() + pass_counter_off;
    const uint64_t fb_base_va = mesh_counter_.GpuBase() + ind_fb_slot_off;

    uint32_t prev_m_pid = 0u;
    const shader::CompiledPipeline* prev_m_cp = nullptr;
    for (uint32_t di = d0; di < d1 && di < frame.inputs.draws.size() && di < frame.inputs.draw_res->size(); ++di) {
        const auto& d = frame.inputs.draws[di];
        const auto& dr = (*frame.inputs.draw_res)[di];
        const auto& ma = mesh_allocs_[di];
        if (d.pipeline_id == 0 || ma.out_off == UINT64_MAX || ma.groups == 0u) continue;
        auto skip_mesh_draw = [&](bool count_desc_skip) {
            if (count_desc_skip) {
                desc_skip_mesh_.fetch_add(1, std::memory_order_relaxed);
            }
            if (ma.args_off != UINT64_MAX && ctx_->CmdFillBuffer != nullptr) {
                ctx_->CmdFillBuffer(primary_cb_, mesh_arena_.Handle(), ma.args_off, 32u, 0u);
                zeroed_skipped_mesh = true;
            }
        };
        if (__builtin_expect(has_rejected_m, 0) && dbg_state_->IsShaderRejected(d.vs_gpu_va, d.fs_gpu_va)) {
            skip_mesh_draw(false);
            continue;
        }
        const auto* cp = (d.pipeline_id == prev_m_pid) ? prev_m_cp : pipe_cache_.FindById(d.pipeline_id);
        prev_m_pid = d.pipeline_id;
        prev_m_cp = cp;
        if (!cp || !cp->is_mesh_emul || cp->pipeline == VK_NULL_HANDLE ||
            cp->mesh_cs_pipeline == VK_NULL_HANDLE) {
            if (cp != nullptr && cp->is_mesh_emul &&
                (cp->pipeline == VK_NULL_HANDLE || cp->mesh_cs_pipeline == VK_NULL_HANDLE)) {
                shader::RecordAsyncDeferredDraw();
            }
            skip_mesh_draw(false);
            continue;
        }
        const uint32_t d_off = (di < draw_desc_off_.size()) ? draw_desc_off_[di] : d.descriptor_offset;
        const size_t m_need = (cp->desc_set_size > 0u) ? cp->desc_set_size : desc_align_;
        if (d_off == UINT32_MAX || static_cast<size_t>(d_off) + m_need > desc_half_cap_c ||
            (draw_desc_off_.empty() && !desc_buf_.EnsureRangeCommitted(desc_slot_off_c + d_off, m_need))) {
            skip_mesh_draw(true);
            continue;
        }
#ifdef MARIACHII_HOST_BUILD
        // Sample indirect work lists before dispatch. A stable count can hide
        // different entries, especially when the mesh allocation is smaller.
        if (frame.capture.compare_targets && dr.indirect_in_ssbo && dr.host_indirect_off != UINT64_MAX) {
            uint32_t db_m_cnt = 0u;
            const DrawBoundSlot* db_m = DrawBoundsFor(di, &db_m_cnt);
            for (size_t bi = 0; bi < cp->bindings.size(); ++bi) {
                if (cp->bindings[bi].type != 1u) continue;
                if (db_m && bi < db_m_cnt &&
                    db_m[bi].a == ssbo_pool_.GpuBase() + dr.host_indirect_off) {
                    const uint32_t ssz = (db_m[bi].b > 0) ? static_cast<uint32_t>(db_m[bi].b) : 256u;
                    const bool detailed = replay_depth.Contains(p, di - pass.first_draw + 1u);
                    const size_t bytes = detailed ? ssz : sizeof(uint32_t);
                    if (ssz < 4u || db_m[bi].b != ssz || ssz > ssbo_pool_.Capacity() ||
                        dr.host_indirect_off > ssbo_pool_.Capacity() - ssz ||
                        frame.capture.all_img_cursor + bytes > readback_buf_.Capacity()) {
                        all_pass_images_.push_back({});
                    } else {
                        VkMemoryBarrier ready{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                                              VK_ACCESS_MEMORY_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT};
                        ctx_->CmdPipelineBarrier(primary_cb_, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                            VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &ready, 0, nullptr, 0, nullptr);
                        VkBufferCopy region{dr.host_indirect_off, frame.capture.all_img_cursor, bytes};
                        ctx_->CmdCopyBuffer(primary_cb_, ssbo_pool_.Handle(), readback_buf_.Handle(), 1, &region);
                        std::swap(ready.srcAccessMask, ready.dstAccessMask);
                        ctx_->CmdPipelineBarrier(primary_cb_, VK_PIPELINE_STAGE_TRANSFER_BIT,
                            VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &ready, 0, nullptr, 0, nullptr);
                        all_pass_images_.push_back({p, static_cast<uint32_t>(bi), ma.groups, 1u, VK_FORMAT_UNDEFINED,
                            false, dr.indirect_gpu_va, frame.capture.all_img_cursor, bytes, 0u, 0u, 0u, di - pass.first_draw + 1u});
                        frame.capture.all_img_cursor += (bytes + 15ull) & ~size_t{15};
                    }
                }
            }
        }
#endif

        BatchedMeshDraw bm{};
        bm.di = di;
        bm.cp = cp;
        bm.off_dev = d_off;
        bm.prep_off = UINT64_MAX;
        bm.dist_off = UINT64_MAX;
        bm.is_ind_prep = false;

        if (cp->mesh_has_task) {
            const bool need_prep = ma.is_indirect && dr.host_indirect_off != UINT64_MAX;
            const bool use_bda_p = need_prep && can_bda_prep && (mesh_prep_cursor_ < kMeshPrepJobsCap);
            const bool use_bda_d = can_bda_dist && (mesh_dist_cursor_ < kMeshDistJobsCap);
            const size_t dist_raw = (mesh_dist_atomic_pipe_ != VK_NULL_HANDLE)
                                        ? static_cast<size_t>(mesh_dist_atomic_desc_size_)
                                        : (cp->dist_desc_set_size > 0u ? cp->dist_desc_set_size : 256u);
            const size_t dist_step = AlignUp(dist_raw, desc_align_);
            const size_t need_desc = ((need_prep && !use_bda_p) ? prep_step : 0u) + (use_bda_d ? 0u : dist_step);
            if (need_desc > 0u &&
                (dyn_desc_cursor + need_desc > desc_half_cap_c ||
                 !desc_buf_.EnsureRangeCommitted(desc_slot_off_c + dyn_desc_cursor, need_desc))) {
                skip_mesh_draw(true);
                continue;
            }
            if (need_prep) {
                const uint64_t in_va = (dr.indirect_in_ssbo ? ssbo_pool_.GpuBase() : vtx_ring_.GpuBase()) +
                                       dr.host_indirect_off;
                if (use_bda_p) {
                    uint64_t fb_va = 0ull;
                    if (mesh_counter_.Handle() != VK_NULL_HANDLE && dr.indirect_gpu_va != 0ull &&
                        mesh_ind_fb_keys_[cur_slot_].size() < kMeshIndFeedbackMax) {
                        const size_t fb_idx = mesh_ind_fb_keys_[cur_slot_].size();
                        mesh_ind_fb_keys_[cur_slot_].push_back({dr.indirect_gpu_va, true});
                        fb_va = fb_base_va + fb_idx * sizeof(uint32_t);
                    }
                    prep_jobs_cpu[mesh_prep_cursor_++] = {
                        in_va, ma_base_gpu + ma.args_off + 128u, fb_va, ma.groups, 1u};
                    ++pass_prep_bda_cnt;
                } else {
                    uint8_t* pptr = desc_cpu_m + dyn_desc_cursor;
                    write_ssbo_desc(pptr + mesh_ind_prep_off_[0], in_va, 16u);
                    write_ssbo_desc(pptr + mesh_ind_prep_off_[1], ma_base_gpu + ma.args_off + 128u, 128u);
                    bm.prep_off = dyn_desc_cursor;
                    dyn_desc_cursor += prep_step;
                    bm.prep_pc[0] = ma.groups;
                    bm.prep_pc[1] = 1u;
                    any_legacy_prep = true;
                }
                bm.is_ind_prep = true;
                any_prep_pass = true;
            }
            if (use_bda_d) {
                dist_jobs_cpu[mesh_dist_cursor_++] = {
                    ma_base_gpu + ma.payload_off,
                    ma_base_gpu + ma.offsets_off,
                    ma_base_gpu + ma.args_off,
                    counter_pass_va,
                    ma.groups | (need_prep ? 0x80000000u : 0u),
                    cp->mesh_payload_stride,
                    static_cast<uint32_t>(ma.out_sz / 4u),
                    cp->mesh_block_words,
                    cp->mesh_max_primitives * cp->mesh_prim_verts,
                    65535u,
                    0u,
                    0u,
                };
                ++pass_dist_bda_cnt;
            } else {
                uint8_t* dptr = desc_cpu_m + dyn_desc_cursor;
                const VkDeviceSize* doffs = (mesh_dist_atomic_pipe_ != VK_NULL_HANDLE)
                                                ? mesh_dist_atomic_off_
                                                : cp->dist_binding_offsets;
                write_ssbo_desc(dptr + doffs[0], ma_base_gpu + ma.payload_off, ma.payload_sz);
                write_ssbo_desc(dptr + doffs[1], ma_base_gpu + ma.offsets_off, ma.offsets_sz);
                write_ssbo_desc(dptr + doffs[2], ma_base_gpu + ma.args_off, 256u);
                write_ssbo_desc(dptr + doffs[3], counter_pass_va, 4u);
                bm.dist_off = dyn_desc_cursor;
                dyn_desc_cursor += dist_step;
                any_legacy_dist = true;
            }
            any_task_pass = true;
        } else if (ma.is_indirect) {
            if ((mesh_ind_prep_pipe_ == VK_NULL_HANDLE && !can_bda_prep) ||
                dr.host_indirect_off == UINT64_MAX || ctx_->CmdDispatchIndirect == nullptr) {
                skip_mesh_draw(false);
                continue;
            }
            const bool use_bda_p = can_bda_prep && (mesh_prep_cursor_ < kMeshPrepJobsCap);
            if (!use_bda_p &&
                (dyn_desc_cursor + prep_step > desc_half_cap_c ||
                 !desc_buf_.EnsureRangeCommitted(desc_slot_off_c + dyn_desc_cursor, prep_step))) {
                skip_mesh_draw(true);
                continue;
            }
            const uint64_t in_va = (dr.indirect_in_ssbo ? ssbo_pool_.GpuBase() : vtx_ring_.GpuBase()) +
                                   dr.host_indirect_off;
            const uint32_t vpg = cp->mesh_max_primitives * cp->mesh_prim_verts;
            if (use_bda_p) {
                uint64_t fb_va = 0ull;
                if (mesh_counter_.Handle() != VK_NULL_HANDLE && dr.indirect_gpu_va != 0ull &&
                    mesh_ind_fb_keys_[cur_slot_].size() < kMeshIndFeedbackMax) {
                    const size_t fb_idx = mesh_ind_fb_keys_[cur_slot_].size();
                    mesh_ind_fb_keys_[cur_slot_].push_back({dr.indirect_gpu_va, false});
                    fb_va = fb_base_va + fb_idx * sizeof(uint32_t);
                }
                prep_jobs_cpu[mesh_prep_cursor_++] = {
                    in_va, ma_base_gpu + ma.args_off, fb_va, ma.groups, vpg};
                ++pass_prep_bda_cnt;
            } else {
                uint8_t* pptr = desc_cpu_m + dyn_desc_cursor;
                write_ssbo_desc(pptr + mesh_ind_prep_off_[0], in_va, 16u);
                write_ssbo_desc(pptr + mesh_ind_prep_off_[1], ma_base_gpu + ma.args_off, 256u);
                bm.prep_off = dyn_desc_cursor;
                dyn_desc_cursor += prep_step;
                bm.prep_pc[0] = ma.groups;
                bm.prep_pc[1] = vpg;
                any_legacy_prep = true;
            }
            bm.is_ind_prep = true;
            any_prep_pass = true;
        }
        s_batch_mesh.push_back(bm);
    }

    if (!s_batch_mesh.empty()) {
        if (!mesh_desc_bound) {
            VkDescriptorBufferBindingInfoEXT dbbi[2]{};
            dbbi[0].sType = VK_STRUCTURE_TYPE_DESCRIPTOR_BUFFER_BINDING_INFO_EXT;
            dbbi[0].address = desc_buf_.GpuBase() + desc_slot_off_c;
            dbbi[0].usage = VK_BUFFER_USAGE_RESOURCE_DESCRIPTOR_BUFFER_BIT_EXT |
                            VK_BUFFER_USAGE_SAMPLER_DESCRIPTOR_BUFFER_BIT_EXT;
            uint32_t dbbi_cnt = 1u;
            if (bindless_heap_ready_ && bindless_desc_buf_.GpuBase() != 0ull) {
                dbbi[1].sType = VK_STRUCTURE_TYPE_DESCRIPTOR_BUFFER_BINDING_INFO_EXT;
                dbbi[1].address = bindless_desc_buf_.GpuBase() + static_cast<size_t>(cur_slot_) * bindless_desc_stride_;
                dbbi[1].usage = VK_BUFFER_USAGE_RESOURCE_DESCRIPTOR_BUFFER_BIT_EXT |
                                VK_BUFFER_USAGE_SAMPLER_DESCRIPTOR_BUFFER_BIT_EXT;
                dbbi_cnt = 2u;
            }
            ctx_->CmdBindDescriptorBuffersEXT(primary_cb_, dbbi_cnt, dbbi);
            mesh_desc_bound = true;
        }
        auto push_mesh_pc = [&](const shader::CompiledPipeline* cp, VkPipelineLayout playout,
                                VkShaderStageFlags mstages) {
            if (ctx_->CmdPushConstants == nullptr) return;
            if (cp->uses_rescaling) {
                struct { uint32_t w[6]; float down; } rc{{0, 0, 0, 0, 0, 0}, 1.0f};
                ctx_->CmdPushConstants(primary_cb_, playout, mstages, 0, sizeof(rc), &rc);
            }
            if (cp->uses_render_area) {
                const float ra[4] = {
                    static_cast<float>(pass.width > 0 ? pass.width : kRtWidth),
                    static_cast<float>(pass.height > 0 ? pass.height : kRtHeight),
                    0.0f, 0.0f,
                };
                ctx_->CmdPushConstants(primary_cb_, playout, mstages, 0, sizeof(ra), ra);
            }
        };

        // Phase 0: Reset counter only if wrapped past prologue-cleared slots; run batched BDA prep -> 1 barrier
        const bool need_ctr_clear = (any_task_pass && p >= kMeshCountersPerSlot && ctx_->CmdFillBuffer != nullptr);
        if (need_ctr_clear) {
            ctx_->CmdFillBuffer(primary_cb_, mesh_counter_.Handle(), pass_counter_off, 4u, 0u);
        }
        if (pass_prep_bda_cnt > 0u) {
            const MeshBatchPushConsts bpc{
                mesh_batch_buf_.GpuBase() + mb_slot_base + kMeshPrepJobsBase +
                    static_cast<uint64_t>(pass_prep_first) * sizeof(MeshPrepJob),
                pass_prep_bda_cnt, 0u};
            ctx_->CmdBindPipeline(primary_cb_, VK_PIPELINE_BIND_POINT_COMPUTE, mesh_ind_prep_batch_pipe_);
            ctx_->CmdPushConstants(primary_cb_, mesh_batch_layout_, VK_SHADER_STAGE_COMPUTE_BIT,
                                   0u, sizeof(bpc), &bpc);
            ctx_->CmdDispatch(primary_cb_, (pass_prep_bda_cnt + 63u) / 64u, 1u, 1u);
        }
        if (any_legacy_prep) {
            ctx_->CmdBindPipeline(primary_cb_, VK_PIPELINE_BIND_POINT_COMPUTE, mesh_ind_prep_pipe_);
            for (const auto& bm : s_batch_mesh) {
                if (bm.prep_off == UINT64_MAX) continue;
                ctx_->CmdSetDescriptorBufferOffsetsEXT(primary_cb_, VK_PIPELINE_BIND_POINT_COMPUTE,
                                                       mesh_ind_prep_layout_, 0, 1, &buf_idx_m, &bm.prep_off);
                if (ctx_->CmdPushConstants != nullptr) {
                    ctx_->CmdPushConstants(primary_cb_, mesh_ind_prep_layout_, VK_SHADER_STAGE_COMPUTE_BIT,
                                           0, sizeof(bm.prep_pc), bm.prep_pc);
                }
                ctx_->CmdDispatch(primary_cb_, 1u, 1u, 1u);
            }
        }
        if (any_prep_pass || need_ctr_clear) {
            const VkAccessFlags s_acc =
                (need_ctr_clear ? static_cast<VkAccessFlags>(VK_ACCESS_TRANSFER_WRITE_BIT) : 0u) |
                (any_prep_pass ? static_cast<VkAccessFlags>(VK_ACCESS_SHADER_WRITE_BIT) : 0u);
            const VkPipelineStageFlags s_stg =
                (need_ctr_clear ? static_cast<VkPipelineStageFlags>(VK_PIPELINE_STAGE_TRANSFER_BIT) : 0u) |
                (any_prep_pass ? static_cast<VkPipelineStageFlags>(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT) : 0u);
            VkMemoryBarrier mb0{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                                s_acc,
                                VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                                    VK_ACCESS_INDIRECT_COMMAND_READ_BIT |
                                    (any_legacy_prep ? static_cast<VkAccessFlags>(VK_ACCESS_TRANSFER_READ_BIT) : 0u)};
            ctx_->CmdPipelineBarrier(primary_cb_, s_stg,
                                     VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT |
                                         (any_legacy_prep ? static_cast<VkPipelineStageFlags>(VK_PIPELINE_STAGE_TRANSFER_BIT) : 0u),
                                     0, 1, &mb0, 0, nullptr, 0, nullptr);
        }
        if (any_legacy_prep && ctx_->CmdCopyBuffer != nullptr && mesh_counter_.Handle() != VK_NULL_HANDLE) {
            for (const auto& bm : s_batch_mesh) {
                if (bm.prep_off == UINT64_MAX) continue;
                if (mesh_ind_fb_keys_[cur_slot_].size() >= kMeshIndFeedbackMax) break;
                const auto& ma = mesh_allocs_[bm.di];
                const uint64_t ind_va = (frame.inputs.draw_res != nullptr && bm.di < frame.inputs.draw_res->size())
                                            ? (*frame.inputs.draw_res)[bm.di].indirect_gpu_va
                                            : 0ull;
                if (ind_va == 0ull) continue;
                const size_t fb_idx = mesh_ind_fb_keys_[cur_slot_].size();
                mesh_ind_fb_keys_[cur_slot_].push_back({ind_va, bm.cp->mesh_has_task});
                VkBufferCopy cr{};
                cr.srcOffset = ma.args_off + (bm.cp->mesh_has_task ? 128u : 0u) + 12u; // out_words[3] = cnt
                cr.dstOffset = ind_fb_slot_off + fb_idx * sizeof(uint32_t);
                cr.size = sizeof(uint32_t);
                ctx_->CmdCopyBuffer(primary_cb_, mesh_arena_.Handle(), mesh_counter_.Handle(), 1u, &cr);
            }
        }

        // Phase 1: All task_cs dispatches in parallel (sorted by pipeline to minimize binds) -> 1 barrier
        if (any_task_pass) {
            const size_t nbm = s_batch_mesh.size();
            s_mesh_order.resize(nbm);
            bool need_tsort = false;
            VkPipeline first_tp = VK_NULL_HANDLE;
            for (size_t k = 0; k < nbm; ++k) {
                s_mesh_order[k] = static_cast<uint32_t>(k);
                if (s_batch_mesh[k].cp->mesh_has_task) {
                    const VkPipeline tp = s_batch_mesh[k].cp->task_cs_pipeline;
                    if (first_tp == VK_NULL_HANDLE) first_tp = tp;
                    else if (tp != first_tp) need_tsort = true;
                }
            }
            if (need_tsort) {
                std::sort(s_mesh_order.begin(), s_mesh_order.end(), [&](uint32_t a, uint32_t b) {
                    return s_batch_mesh[a].cp->task_cs_pipeline < s_batch_mesh[b].cp->task_cs_pipeline;
                });
            }
            VkPipeline cur_tpipe = VK_NULL_HANDLE;
            for (const uint32_t bi_ord : s_mesh_order) {
                const auto& bm = s_batch_mesh[bi_ord];
                if (!bm.cp->mesh_has_task) continue;
                const auto& ma = mesh_allocs_[bm.di];
                if (bm.cp->task_cs_pipeline != cur_tpipe) {
                    ctx_->CmdBindPipeline(primary_cb_, VK_PIPELINE_BIND_POINT_COMPUTE, bm.cp->task_cs_pipeline);
                    cur_tpipe = bm.cp->task_cs_pipeline;
                    const VkPipelineLayout tlay = bm.cp->uses_split_sets ? bm.cp->task_layout : bm.cp->layout;
                    push_mesh_pc(bm.cp, tlay, bm.cp->uses_split_sets
                                                  ? static_cast<VkShaderStageFlags>(VK_SHADER_STAGE_COMPUTE_BIT)
                                                  : static_cast<VkShaderStageFlags>(VK_SHADER_STAGE_ALL_GRAPHICS | VK_SHADER_STAGE_COMPUTE_BIT));
                }
                const VkPipelineLayout tlay = bm.cp->uses_split_sets ? bm.cp->task_layout : bm.cp->layout;
                const VkDeviceSize toff = bm.off_dev + (bm.cp->uses_split_sets ? bm.cp->mesh_desc_off_task : 0u);
                ctx_->CmdSetDescriptorBufferOffsetsEXT(primary_cb_, VK_PIPELINE_BIND_POINT_COMPUTE,
                                                       tlay, 0, 1, &buf_idx_m, &toff);
                if (bm.cp->uses_bindless_tic_heap && bindless_heap_ready_) {
                    const uint32_t hbi = 1u;
                    const VkDeviceSize hoff = 0u;
                    ctx_->CmdSetDescriptorBufferOffsetsEXT(primary_cb_, VK_PIPELINE_BIND_POINT_COMPUTE,
                                                           tlay, 2u, 1u, &hbi, &hoff);
                }
                if (bm.is_ind_prep) {
                    ctx_->CmdDispatchIndirect(primary_cb_, mesh_arena_.Handle(), ma.args_off + 128u);
                } else {
                    ctx_->CmdDispatch(primary_cb_, ma.groups, 1u, 1u);
                }
            }
            VkMemoryBarrier mb1{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                                VK_ACCESS_SHADER_WRITE_BIT,
                                VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT};
            ctx_->CmdPipelineBarrier(primary_cb_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                     VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb1, 0, nullptr, 0, nullptr);

            // Phase 2: Single BDA batched atomic distribution dispatch (or legacy fallback) -> 1 barrier
            if (pass_dist_bda_cnt > 0u) {
                const MeshBatchPushConsts bpc{
                    mesh_batch_buf_.GpuBase() + mb_slot_base + kMeshDistJobsBase +
                        static_cast<uint64_t>(pass_dist_first) * sizeof(MeshDistJob),
                    pass_dist_bda_cnt, 0u};
                ctx_->CmdBindPipeline(primary_cb_, VK_PIPELINE_BIND_POINT_COMPUTE, mesh_dist_batch_pipe_);
                ctx_->CmdPushConstants(primary_cb_, mesh_batch_layout_, VK_SHADER_STAGE_COMPUTE_BIT,
                                       0u, sizeof(bpc), &bpc);
                ctx_->CmdDispatch(primary_cb_, pass_dist_bda_cnt, 1u, 1u);
            }
            if (any_legacy_dist) {
                const bool use_atomic_dist = (mesh_dist_atomic_pipe_ != VK_NULL_HANDLE);
                if (use_atomic_dist) {
                    ctx_->CmdBindPipeline(primary_cb_, VK_PIPELINE_BIND_POINT_COMPUTE, mesh_dist_atomic_pipe_);
                }
                for (const auto& bm : s_batch_mesh) {
                    if (!bm.cp->mesh_has_task || bm.dist_off == UINT64_MAX) continue;
                    const auto& ma = mesh_allocs_[bm.di];
                    const uint32_t dist_consts[6] = {
                        ma.groups | (bm.is_ind_prep ? 0x80000000u : 0u),
                        bm.cp->mesh_payload_stride,
                        static_cast<uint32_t>(ma.out_sz / 4u),
                        bm.cp->mesh_block_words,
                        bm.cp->mesh_max_primitives * bm.cp->mesh_prim_verts,
                        65535u,
                    };
                    const VkPipelineLayout dlay = use_atomic_dist ? mesh_dist_atomic_layout_ : bm.cp->dist_layout;
                    if (!use_atomic_dist) {
                        ctx_->CmdBindPipeline(primary_cb_, VK_PIPELINE_BIND_POINT_COMPUTE, bm.cp->dist_cs_pipeline);
                    }
                    ctx_->CmdSetDescriptorBufferOffsetsEXT(primary_cb_, VK_PIPELINE_BIND_POINT_COMPUTE,
                                                           dlay, 0, 1, &buf_idx_m, &bm.dist_off);
                    if (ctx_->CmdPushConstants != nullptr) {
                        ctx_->CmdPushConstants(primary_cb_, dlay, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                                               sizeof(dist_consts), dist_consts);
                    }
                    ctx_->CmdDispatch(primary_cb_, 1u, 1u, 1u);
                    if (!use_atomic_dist) {
                        VkMemoryBarrier mbs{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                                            VK_ACCESS_SHADER_WRITE_BIT,
                                            VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT};
                        ctx_->CmdPipelineBarrier(primary_cb_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mbs, 0, nullptr, 0, nullptr);
                    }
                }
            }
            VkMemoryBarrier mb2{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                                VK_ACCESS_SHADER_WRITE_BIT,
                                VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_INDIRECT_COMMAND_READ_BIT};
            ctx_->CmdPipelineBarrier(primary_cb_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                     VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT,
                                     0, 1, &mb2, 0, nullptr, 0, nullptr);
        }

        // Phase 3: All mesh_cs dispatches in parallel (sorted by pipeline) -> 1 barrier (below)
        const size_t nbm3 = s_batch_mesh.size();
        s_mesh_order.resize(nbm3);
        bool need_msort = false;
        const VkPipeline first_mp = s_batch_mesh[0].cp->mesh_cs_pipeline;
        for (size_t k = 0; k < nbm3; ++k) {
            s_mesh_order[k] = static_cast<uint32_t>(k);
            if (s_batch_mesh[k].cp->mesh_cs_pipeline != first_mp) need_msort = true;
        }
        if (need_msort) {
            std::sort(s_mesh_order.begin(), s_mesh_order.end(), [&](uint32_t a, uint32_t b) {
                return s_batch_mesh[a].cp->mesh_cs_pipeline < s_batch_mesh[b].cp->mesh_cs_pipeline;
            });
        }
        VkPipeline cur_mpipe = VK_NULL_HANDLE;
        for (const uint32_t bi_ord : s_mesh_order) {
            const auto& bm = s_batch_mesh[bi_ord];
            const auto& ma = mesh_allocs_[bm.di];
            if (bm.cp->mesh_cs_pipeline != cur_mpipe) {
                ctx_->CmdBindPipeline(primary_cb_, VK_PIPELINE_BIND_POINT_COMPUTE, bm.cp->mesh_cs_pipeline);
                cur_mpipe = bm.cp->mesh_cs_pipeline;
                const VkPipelineLayout mlay = bm.cp->uses_split_sets ? bm.cp->mesh_layout : bm.cp->layout;
                push_mesh_pc(bm.cp, mlay, bm.cp->uses_split_sets
                                              ? static_cast<VkShaderStageFlags>(VK_SHADER_STAGE_COMPUTE_BIT)
                                              : static_cast<VkShaderStageFlags>(VK_SHADER_STAGE_ALL_GRAPHICS | VK_SHADER_STAGE_COMPUTE_BIT));
            }
            const VkPipelineLayout mlay = bm.cp->uses_split_sets ? bm.cp->mesh_layout : bm.cp->layout;
            const VkDeviceSize moff = bm.off_dev + (bm.cp->uses_split_sets ? bm.cp->mesh_desc_off_mesh : 0u);
            ctx_->CmdSetDescriptorBufferOffsetsEXT(primary_cb_, VK_PIPELINE_BIND_POINT_COMPUTE,
                                                   mlay, 0, 1, &buf_idx_m, &moff);
            if (bm.cp->uses_bindless_tic_heap && bindless_heap_ready_) {
                const uint32_t hbi = 1u;
                const VkDeviceSize hoff = 0u;
                ctx_->CmdSetDescriptorBufferOffsetsEXT(primary_cb_, VK_PIPELINE_BIND_POINT_COMPUTE,
                                                       mlay, 2u, 1u, &hbi, &hoff);
            }
            if (bm.cp->mesh_has_task || bm.is_ind_prep) {
                if (ctx_->CmdDispatchIndirect != nullptr) {
                    ctx_->CmdDispatchIndirect(primary_cb_, mesh_arena_.Handle(), ma.args_off);
                }
            } else {
                ctx_->CmdDispatch(primary_cb_, ma.groups, 1u, 1u);
            }
        }
        dispatched_any = true;
    }
    if (dispatched_any || zeroed_skipped_mesh) {
        VkAccessFlags src_acc = 0;
        VkPipelineStageFlags src_stg = 0;
        if (dispatched_any) {
            src_acc |= VK_ACCESS_SHADER_WRITE_BIT;
            src_stg |= VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
        }
        if (zeroed_skipped_mesh) {
            src_acc |= VK_ACCESS_TRANSFER_WRITE_BIT;
            src_stg |= VK_PIPELINE_STAGE_TRANSFER_BIT;
        }
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                           src_acc,
                           VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_INDIRECT_COMMAND_READ_BIT};
        ctx_->CmdPipelineBarrier(primary_cb_, src_stg,
                                 VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT,
                                 0, 1, &mb, 0, nullptr, 0, nullptr);
    }
    if (prof_me) {
        ctx_->CmdWriteTimestamp(primary_cb_, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, query_pool_, me_q1);
        uint64_t mva0 = 0;
        if (d0 < frame.inputs.draws.size()) mva0 = frame.inputs.draws[d0].vs_gpu_va;
        gpu_prof_spans.push_back({1u, static_cast<uint16_t>(p), me_q0, me_q1, pass.draw_count,
                                  pass.width, pass.height, mva0, 0u, 0u, 0u});
    }
}

} // namespace mariachii::gpu
