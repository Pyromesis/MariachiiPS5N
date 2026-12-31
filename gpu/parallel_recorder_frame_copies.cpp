// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "gpu/parallel_recorder_frame_internal.h"
#include "gpu/recorder_buffers_inl.h"
#include "gpu/tegra_swizzle.h"
#include "platform/ps5/log.h"

#include <algorithm>
#include <cstring>

namespace mariachii::gpu {

bool ParallelRecorder::EnqueueImageReadback(VkImage img, VkImageLayout& cur_layout,
                                            VkImageSubresourceRange full_range, VkFormat vk_fmt,
                                            uint32_t layer, bool is_3d,
                                            int32_t sx0, int32_t sy0, uint32_t sw, uint32_t sh,
                                            uint64_t dst_gva, int32_t dst_pitch, int32_t dx0, int32_t dy0,
                                            bool already_transfer_src,
                                            uint8_t bl_bh, bool bl_maxwell_gob,
                                            bool gpu_rb_mark_only,
                                            VkImageAspectFlags copy_aspect,
                                            bool d24_from_f32) {
    if (img == VK_NULL_HANDLE || cur_layout == VK_IMAGE_LAYOUT_UNDEFINED ||
        ctx_->CmdCopyImageToBuffer == nullptr || copy_readback_.Handle() == VK_NULL_HANDLE ||
        dst_gva < 0x100000ull || sw == 0u || sh == 0u) {
        return false;
    }
    const bool is_ds_aspect = (copy_aspect != VK_IMAGE_ASPECT_COLOR_BIT);
    const uint32_t bpp =
        (copy_aspect == VK_IMAGE_ASPECT_STENCIL_BIT)
            ? 1u
            : ((copy_aspect == VK_IMAGE_ASPECT_DEPTH_BIT)
                   ? ((vk_fmt == VK_FORMAT_D16_UNORM) ? 2u : 4u)
                   : VkFormatTexelBpp(vk_fmt));
    if (bpp == 0u) return false;
    const uint32_t rb_row = sw * bpp;
    const int32_t abs_pitch = (dst_pitch == INT32_MIN) ? static_cast<int32_t>(rb_row)
                                                       : (dst_pitch < 0 ? -dst_pitch : dst_pitch);
    const int32_t eff_abs_pitch = (static_cast<uint32_t>(abs_pitch) >= rb_row)
                                      ? abs_pitch
                                      : static_cast<int32_t>(rb_row);
    const int32_t eff_pitch = (dst_pitch < 0) ? -eff_abs_pitch : eff_abs_pitch;
    const int64_t start_off = static_cast<int64_t>(dy0) * static_cast<int64_t>(eff_pitch) +
                              static_cast<int64_t>(dx0) * static_cast<int64_t>(bpp);
    uint64_t start_gva = dst_gva;
    if (start_off >= 0) {
        if (UINT64_MAX - start_gva < static_cast<uint64_t>(start_off)) return false;
        start_gva += static_cast<uint64_t>(start_off);
    } else {
        const uint64_t mag = static_cast<uint64_t>(-(start_off + 1)) + 1ull;
        if (start_gva < mag || start_gva - mag < 0x100000ull) return false;
        start_gva -= mag;
    }
    const uint32_t align_cursor = (copy_readback_cursor_ + 15u) & ~15u;
    const uint32_t rb_bytes = (rb_row * sh + 15u) & ~15u;
    if (align_cursor + rb_bytes > kCopyReadbackSlotBytes) return false;

    const VkImageLayout prev_layout = cur_layout;
    if (!already_transfer_src) {
        VkImageMemoryBarrier pre{};
        pre.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        pre.srcAccessMask = is_ds_aspect
                                ? (VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT |
                                   VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
                                   VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT)
                                : (VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                                   VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT);
        pre.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        pre.oldLayout = prev_layout;
        pre.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        pre.image = img;
        pre.subresourceRange = full_range;
        ctx_->CmdPipelineBarrier(primary_cb_, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                 VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &pre);
    }

    VkBufferImageCopy bic{};
    bic.bufferOffset = static_cast<VkDeviceSize>(cur_slot_) * kCopyReadbackSlotBytes + align_cursor;
    bic.imageSubresource = {copy_aspect, 0u, is_3d ? 0u : layer, 1u};
    bic.imageOffset = {sx0, sy0, is_3d ? static_cast<int32_t>(layer) : 0};
    bic.imageExtent = {sw, sh, 1u};
    ctx_->CmdCopyImageToBuffer(primary_cb_, img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                               copy_readback_.Handle(), 1u, &bic);
    pending_copy_readback_[cur_slot_].push_back(
        {start_gva, eff_pitch, rb_row, sh, static_cast<uint32_t>(bic.bufferOffset),
         static_cast<uint16_t>(sw), static_cast<uint8_t>(bpp), bl_bh,
         static_cast<uint8_t>(bl_maxwell_gob ? 1u : 0u),
         static_cast<uint8_t>(gpu_rb_mark_only ? 1u : 0u),
         static_cast<uint8_t>(d24_from_f32 ? 1u : 0u)});
    copy_readback_cursor_ = align_cursor + rb_bytes;

    if (!already_transfer_src) {
        const VkImageLayout restore_layout =
            is_ds_aspect
                ? ((prev_layout == VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
                       ? VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL
                       : VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL)
                : ((prev_layout == VK_IMAGE_LAYOUT_GENERAL)
                       ? VK_IMAGE_LAYOUT_GENERAL
                       : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        VkImageMemoryBarrier post{};
        post.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        post.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        post.dstAccessMask = is_ds_aspect
                                 ? (VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
                                    VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT |
                                    VK_ACCESS_SHADER_READ_BIT)
                                 : (VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                                    VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT);
        post.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        post.newLayout = restore_layout;
        post.image = img;
        post.subresourceRange = full_range;
        ctx_->CmdPipelineBarrier(primary_cb_, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, nullptr, 0, nullptr, 1, &post);
        cur_layout = restore_layout;
    }
    return true;
}

void ParallelRecorder::EmitFrameSplices(FrameCopyState& copies, uint32_t pass_limit,
                                        uint32_t compute_limit) {
    auto& next_cb_splice_idx = copies.next_cb_splice_idx;
    if (next_cb_splice_idx >= pending_cb_splices_.size() || ctx_->CmdCopyBuffer == nullptr) return;
    const size_t first_idx = next_cb_splice_idx;
    size_t end_idx = first_idx;
    while (end_idx < pending_cb_splices_.size()) {
        const auto& sp = pending_cb_splices_[end_idx];
        if (sp.before_pass_index > pass_limit) break;
        if (sp.before_pass_index == pass_limit && sp.before_compute_index > compute_limit) break;
        ++end_idx;
    }
    if (end_idx == first_idx) return;
    next_cb_splice_idx = end_idx;

    const size_t ubo_cap = ubo_ring_.Capacity();
    const size_t ssbo_cap = ssbo_pool_.Capacity();
    const VkBufferMemoryBarrier pre_bb[2]{
        {VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER, nullptr,
         VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
         VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
         VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
         ubo_ring_.Handle(), 0u, VK_WHOLE_SIZE},
        {VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER, nullptr,
         VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
         VK_ACCESS_TRANSFER_READ_BIT,
         VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
         ssbo_pool_.Handle(), 0u, VK_WHOLE_SIZE},
    };
    ctx_->CmdPipelineBarrier(primary_cb_,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT |
                                 VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_TRANSFER_BIT, 0,
                             0, nullptr, 2, pre_bb, 0, nullptr);
    bool any_base = false;
    for (size_t si = first_idx; si < end_idx; ++si) {
        const auto& sp = pending_cb_splices_[si];
        if (sp.cb_size == 0u || sp.base_ubo_off + sp.cb_size > ubo_cap ||
            sp.splice_ubo_off + sp.cb_size > ubo_cap) {
            continue;
        }
        VkBufferCopy base_cp{sp.base_ubo_off, sp.splice_ubo_off, sp.cb_size};
        ctx_->CmdCopyBuffer(primary_cb_, ubo_ring_.Handle(), ubo_ring_.Handle(), 1, &base_cp);
        any_base = true;
    }
    if (!any_base) return;

    const VkBufferMemoryBarrier mid_bb{
        VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER, nullptr,
        VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
        VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
        ubo_ring_.Handle(), 0u, VK_WHOLE_SIZE};
    ctx_->CmdPipelineBarrier(primary_cb_, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_TRANSFER_BIT, 0,
                             0, nullptr, 1, &mid_bb, 0, nullptr);
    for (size_t si = first_idx; si < end_idx; ++si) {
        const auto& sp = pending_cb_splices_[si];
        if (sp.cb_size == 0u || sp.splice_ubo_off + sp.cb_size > ubo_cap) continue;
        for (uint32_t pi = 0u; pi < sp.piece_count; ++pi) {
            const auto& pc = pending_cb_splice_pieces_[sp.first_piece + pi];
            if (pc.entry_idx >= ssbo_entries_.size() || pc.copy_bytes == 0u) continue;
            const auto& se = ssbo_entries_[pc.entry_idx];
            if (se.host_va[0] == 0ull) continue;
            const uint64_t src_off = se.host_off[0] + pc.src_in_entry_off;
            if (src_off + pc.copy_bytes > ssbo_cap ||
                static_cast<uint64_t>(pc.dst_rel_off) + pc.copy_bytes > sp.cb_size) {
                continue;
            }
            VkBufferCopy ov_cp{src_off, sp.splice_ubo_off + pc.dst_rel_off, pc.copy_bytes};
            ctx_->CmdCopyBuffer(primary_cb_, ssbo_pool_.Handle(), ubo_ring_.Handle(), 1, &ov_cp);
        }
    }
    const VkBufferMemoryBarrier post_bb{
        VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER, nullptr,
        VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_UNIFORM_READ_BIT,
        VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
        ubo_ring_.Handle(), 0u, VK_WHOLE_SIZE};
    ctx_->CmdPipelineBarrier(primary_cb_, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0, 0, nullptr, 1, &post_bb, 0, nullptr);
}

bool ParallelRecorder::EmitFrameCopies(FrameCopyState& copies, uint32_t pass_limit,
                                       uint32_t compute_limit) {
    auto& [gpu_copies, inline_copy_data, do_full_scan, next_gpu_copy_idx,
           gpu_copies_exec_frame, deferred_dma_copy_rbs, next_cb_splice_idx,
           next_ptr_fill_idx] = copies;
    auto find_copy_rt = [&](uint64_t va, uint32_t w, uint32_t h, VkFormat want_fmt,
                            uint64_t cpu_va_hint = 0ull, bool require_rendered = false) -> int {
        if (va < 0x100000ull) return -1;
        int best = -1;
        uint32_t best_score = 0;
        uint64_t best_rf = 0ull;
        bool best_exact = false;
        const uint64_t cur_f = gpu_submit_seq_ + 1ull;
        auto score_slot = [&](uint32_t s) {
            const uint32_t bpp = VkFormatTexelBpp(rt_pool_[s].vk_fmt);
            const uint32_t row_b = rt_pool_[s].width * bpp;
            const uint32_t gob_b = (row_b + 63u) & ~63u;
            const uint32_t gob_px = (bpp > 0u && bpp <= 64u) ? (64u / bpp) : 16u;
            const uint32_t w_gob_px = ((rt_pool_[s].width + gob_px - 1u) / gob_px) * gob_px;
            const uint32_t h_gob_px = (rt_pool_[s].height + 7u) & ~7u;
            const bool dim_exact = (w == 0 || h == 0) ||
                                   ((rt_pool_[s].width == w || (bpp > 0u && w >= row_b && w <= gob_b)) &&
                                    rt_pool_[s].height == h);
            const bool dim_gob = !dim_exact && w > 0u && h > 0u &&
                                 rt_pool_[s].width <= w && w <= w_gob_px &&
                                 rt_pool_[s].height <= h && h <= h_gob_px;
            const bool fmt_ok = (want_fmt != VK_FORMAT_UNDEFINED &&
                                 RtVkFmtCompatible(rt_pool_[s].vk_fmt, rt_pool_[s].is_srgb, want_fmt));
            const bool sched_cur = (rt_pool_[s].scheduled_render_frame == cur_f);
            const uint64_t rf = rt_pool_[s].last_render_frame;
            uint32_t sc = 0u;
            if (fmt_ok) sc += 16u;
            if (require_rendered) {
                // For copy sources, any GOB-compatible dimension match qualifies and recency
                // (last_render_frame / used_this_frame) chooses the live surface over a stale duplicate.
                if (dim_exact || dim_gob) sc += 8u;
                if (rt_pool_[s].used_this_frame) sc += 4u;
                const bool better = (best < 0) ||
                                    (sc > best_score) ||
                                    (sc == best_score && rf > best_rf) ||
                                    (sc == best_score && rf == best_rf && dim_exact && !best_exact);
                if (better) {
                    best = static_cast<int>(s);
                    best_score = sc;
                    best_rf = rf;
                    best_exact = dim_exact;
                }
            } else {
                if (dim_exact) sc += 8u;
                else if (dim_gob) sc += 4u;
                if (rt_pool_[s].used_this_frame || sched_cur) sc += 2u;
                const bool better = (best < 0) || (sc > best_score) ||
                                    (sc == best_score && rf > best_rf);
                if (better) {
                    best = static_cast<int>(s);
                    best_score = sc;
                    best_rf = rf;
                    best_exact = dim_exact;
                }
            }
        };
        for (uint32_t s = 1u; s < rt_pool_active_; ++s) {
            if (rt_pool_[s].rt_va != va || rt_pool_[s].image == VK_NULL_HANDLE) continue;
            if (require_rendered && !rt_pool_[s].ever_rendered && rt_pool_[s].last_render_frame == 0ull) continue;
            score_slot(s);
        }
        if (best < 0 && cpu_va_hint >= 0x100000ull && cpu_va_hint < 0x4000000000ull) {
            for (uint32_t s = 1u; s < rt_pool_active_; ++s) {
                if (rt_pool_[s].rt_cpu_va != cpu_va_hint || rt_pool_[s].image == VK_NULL_HANDLE) continue;
                if (require_rendered && !rt_pool_[s].ever_rendered && rt_pool_[s].last_render_frame == 0ull) continue;
                score_slot(s);
            }
        }
        return best;
    };
    auto find_copy_vol_slice = [&](uint64_t va, uint32_t w, uint32_t h, uint32_t hint_layer,
                                   uint32_t* out_layer, uint64_t cpu_va_hint = 0ull) -> int {
        if (out_layer) *out_layer = 0u;
        if (va < 0x100000ull) return -1;
        int best = -1;
        uint32_t best_layer = 0u;
        uint32_t best_score = 0u;
        auto scan_vol = [&](bool match_cpu_va) {
            for (uint32_t vs = 0u; vs < vol_pool_active_; ++vs) {
                const auto& vl = vol_pool_[vs];
                if (vl.image == VK_NULL_HANDLE || vl.layout == VK_IMAGE_LAYOUT_UNDEFINED || vl.gpu_va == 0ull) continue;
                const uint32_t max_slices = (vl.tex_type == 2u) ? (vl.depth > 0u ? vl.depth : 1u)
                                                                : (vl.array_layers > 0u ? vl.array_layers : 1u);
                const uint32_t bpp = VkFormatTexelBpp(vl.format);
                const uint32_t row_b = vl.width * bpp;
                const uint32_t gob_b = (row_b + 63u) & ~63u;
                const bool dim_ok = (w == 0u || h == 0u) ||
                                    ((vl.width == w || (bpp > 0u && w >= row_b && w <= gob_b)) &&
                                     vl.height == h);
                if (match_cpu_va) {
                    if (vl.cpu_va == cpu_va_hint) {
                        const uint32_t lyr = (hint_layer < max_slices) ? hint_layer : 0u;
                        const uint32_t sc = dim_ok ? 4u : 2u;
                        if (sc > best_score) {
                            best = static_cast<int>(vs);
                            best_layer = lyr;
                            best_score = sc;
                        }
                    }
                    continue;
                }
                if (vl.gpu_va == va) {
                    const uint32_t lyr = (hint_layer < max_slices) ? hint_layer : 0u;
                    const uint32_t sc = dim_ok ? 4u : 2u;
                    if (sc > best_score) {
                        best = static_cast<int>(vs);
                        best_layer = lyr;
                        best_score = sc;
                    }
                } else if (vl.layer_stride > 0ull && va > vl.gpu_va) {
                    const uint64_t rel = va - vl.gpu_va;
                    if ((rel % vl.layer_stride) == 0ull) {
                        const uint64_t lyr = rel / vl.layer_stride;
                        if (lyr < max_slices && dim_ok && 3u > best_score) {
                            best = static_cast<int>(vs);
                            best_layer = static_cast<uint32_t>(lyr);
                            best_score = 3u;
                        }
                    }
                }
            }
        };
        scan_vol(false);
        if (best < 0 && cpu_va_hint >= 0x100000ull && cpu_va_hint < 0x4000000000ull) {
            scan_vol(true);
        }
        if (best >= 0 && out_layer) *out_layer = best_layer;
        return best;
    };
    auto find_copy_ssbo = [&](uint64_t va, uint32_t bytes, size_t* out_off, uint32_t* out_cap,
                              int32_t* out_sei = nullptr) -> bool {
        if (va < 0x100000ull || ssbo_hash_.empty()) return false;
        RefreshAllGwRanges();
        if (all_gw_ranges_.empty() || va < all_gw_min_g_ || va + bytes > all_gw_max_e_ ||
            !AllGwBloomMayContainPoint(va)) {
            return false;
        }
        size_t lo = 0u, hi = all_gw_ranges_.size();
        while (lo < hi) {
            const size_t mid = (lo + hi) >> 1;
            if (all_gw_ranges_[mid].prefix_max_end <= va) lo = mid + 1u;
            else hi = mid;
        }
        const PersistentSsboEntry* best = nullptr;
        int32_t best_idx = -1;
        for (size_t i = lo; i < all_gw_ranges_.size(); ++i) {
            const auto& r = all_gw_ranges_[i];
            if (r.gva > va) break;
            if (va + bytes <= r.end && r.entry_idx < ssbo_entries_.size()) {
                const auto& e = ssbo_entries_[r.entry_idx];
                if (e.gpu_written && (best == nullptr || e.guest_va > best->guest_va)) {
                    best = &e;
                    best_idx = static_cast<int32_t>(r.entry_idx);
                }
            }
        }
        if (best != nullptr) {
            *out_off = best->host_off[0] + static_cast<size_t>(va - best->guest_va);
            *out_cap = best->size;
            if (out_sei != nullptr) *out_sei = best_idx;
            return true;
        }
        return false;
    };
    if (gpu_copies == nullptr || next_gpu_copy_idx >= gpu_copies->size()) return false;
    struct BufBatchRng { uint64_t lo, hi; };
    BufBatchRng batch_wr[16]{};
    uint32_t batch_wr_cnt = 0u;
    bool buf_batch_open = false;
    bool batch_need_host = false;
    bool did_global_bar = false;
    auto ranges_overlap_batch = [&](uint64_t lo, uint64_t hi) -> bool {
        if (hi <= lo) return false;
        for (uint32_t k = 0u; k < batch_wr_cnt; ++k) {
            if (lo < batch_wr[k].hi && batch_wr[k].lo < hi) return true;
        }
        return false;
    };
    auto begin_buf_transfer = [&](uint64_t src_lo, uint64_t src_hi,
                                  uint64_t dst_lo, uint64_t dst_hi, bool need_host_post) {
        if (!buf_batch_open) {
            VkMemoryBarrier pre_mb{
                VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                    VK_ACCESS_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_INDEX_READ_BIT |
                    VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
                    VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT |
                    VK_ACCESS_TRANSFER_WRITE_BIT,
                VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT};
            ctx_->CmdPipelineBarrier(primary_cb_,
                                     VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT |
                                         VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                                     VK_PIPELINE_STAGE_TRANSFER_BIT, 0,
                                     1, &pre_mb, 0, nullptr, 0, nullptr);
            buf_batch_open = true;
            batch_wr_cnt = 0u;
            batch_need_host = false;
        } else if (batch_wr_cnt >= 16u ||
                   ranges_overlap_batch(src_lo, src_hi) ||
                   ranges_overlap_batch(dst_lo, dst_hi)) {
            VkMemoryBarrier mid_mb{
                VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                VK_ACCESS_TRANSFER_WRITE_BIT,
                VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT};
            ctx_->CmdPipelineBarrier(primary_cb_, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                     VK_PIPELINE_STAGE_TRANSFER_BIT, 0,
                                     1, &mid_mb, 0, nullptr, 0, nullptr);
            batch_wr_cnt = 0u;
        }
        if (dst_hi > dst_lo && batch_wr_cnt < 16u) {
            batch_wr[batch_wr_cnt++] = {dst_lo, dst_hi};
        }
        if (need_host_post) batch_need_host = true;
    };
    auto flush_buf_batch = [&]() {
        if (!buf_batch_open) return;
        VkMemoryBarrier post_mb{
            VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
            VK_ACCESS_TRANSFER_WRITE_BIT,
            VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT |
                VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT | VK_ACCESS_INDEX_READ_BIT |
                VK_ACCESS_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_UNIFORM_READ_BIT |
                (batch_need_host ? VkAccessFlags{VK_ACCESS_HOST_READ_BIT} : VkAccessFlags{0})};
        const VkPipelineStageFlags dst_stage =
            VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT |
            VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT |
            (batch_need_host ? VkPipelineStageFlags{VK_PIPELINE_STAGE_HOST_BIT} : VkPipelineStageFlags{0});
        ctx_->CmdPipelineBarrier(primary_cb_, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 dst_stage, 0, 1, &post_mb, 0, nullptr, 0, nullptr);
        buf_batch_open = false;
        batch_wr_cnt = 0u;
        batch_need_host = false;
        did_global_bar = true;
    };
    while (next_gpu_copy_idx < gpu_copies->size()) {
        const auto& gp = (*gpu_copies)[next_gpu_copy_idx];
        if (gp.before_pass_index > pass_limit) break;
        if (gp.before_pass_index == pass_limit && gp.before_compute_index > compute_limit) break;
        const uint32_t cur_copy_idx = next_gpu_copy_idx++;
        const uint64_t src_cva = (cur_copy_idx < gpu_copy_src_cva_.size()) ? gpu_copy_src_cva_[cur_copy_idx] : 0ull;
        const uint64_t dst_cva = (cur_copy_idx < gpu_copy_dst_cva_.size()) ? gpu_copy_dst_cva_[cur_copy_idx] : 0ull;

        if (gp.kind == GpuCopyKind::InlineBufferWrite) {
            if (inline_copy_data != nullptr && gp.copy_bytes > 0u &&
                gp.src_va + gp.copy_bytes <= inline_copy_data->size() &&
                gp.dst_va >= 0x100000ull && (!gpu_written_ranges_.empty() || !ssbo_entries_.empty())) {
                const uint64_t wr_lo = gp.dst_va;
                const uint64_t wr_hi = gp.dst_va + gp.copy_bytes;
                bool did_write = false;
                auto write_ssbo_overlap = [&](uint64_t sgva, uint64_t send, uint64_t shva) {
                    if (shva < ssbo_pool_.GpuBase() || wr_lo >= send || sgva >= wr_hi) return;
                    const uint64_t ov_lo = (wr_lo > sgva) ? wr_lo : sgva;
                    const uint64_t ov_hi = (wr_hi < send) ? wr_hi : send;
                    const size_t ov_len = static_cast<size_t>(ov_hi - ov_lo);
                    const size_t doff = static_cast<size_t>(shva - ssbo_pool_.GpuBase()) +
                                        static_cast<size_t>(ov_lo - sgva);
                    const uint8_t* sp = inline_copy_data->data() + static_cast<size_t>(gp.src_va) +
                                        static_cast<size_t>(ov_lo - wr_lo);
                    begin_buf_transfer(0ull, 0ull, doff, doff + ov_len, false);
                    did_write = true;
                    if (ctx_->CmdUpdateBuffer != nullptr && (doff & 3u) == 0u &&
                        (ov_len & 3u) == 0u && ov_len <= 65536u) {
                        ctx_->CmdUpdateBuffer(primary_cb_, ssbo_pool_.Handle(), doff, ov_len, sp);
                    } else if (ctx_->CmdCopyBuffer != nullptr) {
                        uint64_t stage_va = 0;
                        if (ubo_ring_.PushCopySlot(cur_ubo_slot_, sp, ov_len, 4u, &stage_va)) {
                            const VkDeviceSize soff = stage_va - ubo_ring_.GpuBase();
                            ubo_ring_.FlushCpuRange(static_cast<size_t>(soff), ov_len);
                            VkBufferCopy reg{soff, doff, ov_len};
                            ctx_->CmdCopyBuffer(primary_cb_, ubo_ring_.Handle(), ssbo_pool_.Handle(), 1, &reg);
                        }
                    }
                    static uint32_t s_inline_ssbo_logs = 0;
                    if (s_inline_ssbo_logs < 16u) {
                        ++s_inline_ssbo_logs;
                        uint32_t w0 = 0, w1 = 0;
                        if (ov_len >= 4u) std::memcpy(&w0, sp, 4u);
                        if (ov_len >= 8u) std::memcpy(&w1, sp + 4u, 4u);
                        platform::Log("gpu_copy: InlineBufferWrite gva=0x%llx..+%zu (ssbo=0x%llx sz=%llu) bp=%u bc=%u w0=0x%08x w1=0x%08x",
                                      static_cast<unsigned long long>(ov_lo), ov_len,
                                      static_cast<unsigned long long>(sgva),
                                      static_cast<unsigned long long>(send - sgva),
                                      gp.before_pass_index, gp.before_compute_index, w0, w1);
                    }
                };
                if (!gpu_written_ranges_.empty()) {
                    size_t lo = 0, hi = gpu_written_ranges_.size();
                    while (lo < hi) {
                        const size_t mid = (lo + hi) >> 1;
                        if (gpu_written_ranges_[mid].prefix_max_end <= wr_lo) lo = mid + 1u;
                        else hi = mid;
                    }
                    for (size_t idx = lo; idx < gpu_written_ranges_.size(); ++idx) {
                        const auto& r = gpu_written_ranges_[idx];
                        if (r.gva >= wr_hi) break;
                        write_ssbo_overlap(r.gva, r.end, r.hva);
                    }
                }
                // Also mirror inline GPU semaphore/query reports into read-only SSBOs (e.g.
                // vkCmdCopyQueryPoolResults reading a timestamp query pool written only by ReportSemaphore),
                // using the L1-resident bloom + sorted prefix-max index instead of O(M*N) linear scan.
                RefreshAllRoRanges();
                if (!all_ro_ranges_.empty() && wr_hi > all_ro_min_g_ && wr_lo < all_ro_max_e_ &&
                    AllRoBloomMayOverlap(wr_lo, gp.copy_bytes)) {
                    size_t lo = 0, hi = all_ro_ranges_.size();
                    while (lo < hi) {
                        const size_t mid = (lo + hi) >> 1;
                        if (all_ro_ranges_[mid].prefix_max_end <= wr_lo) lo = mid + 1u;
                        else hi = mid;
                    }
                    for (size_t idx = lo; idx < all_ro_ranges_.size(); ++idx) {
                        const auto& r = all_ro_ranges_[idx];
                        if (r.gva >= wr_hi) break;
                        write_ssbo_overlap(r.gva, r.end, r.hva);
                    }
                }
                if (did_write) {
                    ++gpu_copies_exec_frame;
                }
            }
            continue;
        }

        if (gp.kind == GpuCopyKind::DmaBufferClear) {
            if (ctx_->CmdFillBuffer != nullptr && gp.copy_bytes >= 4u &&
                gp.dst_va >= 0x100000ull && !gpu_written_ranges_.empty()) {
                const uint64_t cl_lo = gp.dst_va;
                const uint64_t cl_hi = gp.dst_va + (gp.copy_bytes & ~3u);
                bool did_fill = false;
                size_t lo = 0, hi = gpu_written_ranges_.size();
                while (lo < hi) {
                    const size_t mid = (lo + hi) >> 1;
                    if (gpu_written_ranges_[mid].prefix_max_end <= cl_lo) lo = mid + 1u;
                    else hi = mid;
                }
                for (size_t idx = lo; idx < gpu_written_ranges_.size(); ++idx) {
                    const auto& r = gpu_written_ranges_[idx];
                    if (r.gva >= cl_hi) break;
                    if (cl_lo >= r.end) continue;
                    if (r.hva < ssbo_pool_.GpuBase()) continue;
                    const uint64_t ov_lo = (cl_lo > r.gva) ? cl_lo : r.gva;
                    const uint64_t ov_hi = (cl_hi < r.end) ? cl_hi : r.end;
                    const uint32_t fill_sz = static_cast<uint32_t>((ov_hi - ov_lo) & ~3ull);
                    if (fill_sz < 4u) continue;
                    const size_t doff = static_cast<size_t>(r.hva - ssbo_pool_.GpuBase()) +
                                        static_cast<size_t>(ov_lo - r.gva);
                    if ((doff & 3u) != 0u) continue;
                    begin_buf_transfer(0ull, 0ull, doff, doff + fill_sz, false);
                    did_fill = true;
                    ctx_->CmdFillBuffer(primary_cb_, ssbo_pool_.Handle(), doff, fill_sz, gp.clear_value);
                }
                if (did_fill) {
                    ++gpu_copies_exec_frame;
                }
            }
            continue;
        }

        if (gp.kind == GpuCopyKind::DmaImageToBuffer) {
            flush_buf_batch();
            uint32_t vol_layer = 0u;
            const int dma_src_rt = find_copy_rt(gp.src_va, gp.src_w, gp.src_h, VK_FORMAT_UNDEFINED, src_cva, true);
            const int dma_src_vs = (dma_src_rt < 0)
                                       ? find_copy_vol_slice(gp.src_va, gp.src_w, gp.src_h, gp.src_layer, &vol_layer, src_cva)
                                       : -1;
            auto run_dma_i2b = [&](VkImage img, VkImageLayout& lay, VkImageSubresourceRange rng,
                                   VkFormat fmt, uint32_t iw, uint32_t ih, uint32_t lyr, bool is_3d) {
                const uint32_t sbpp = VkFormatTexelBpp(fmt);
                if (sbpp == 0u || iw == 0u || ih == 0u) return;
                int32_t sx0 = gp.sx0, sy0 = gp.sy0, sx1 = gp.sx1, sy1 = gp.sy1;
                const uint32_t row_b = iw * sbpp;
                const uint32_t pad_b = (row_b + 511u) & ~511u;
                if (gp.bpp > 0u && gp.bpp < sbpp &&
                    (((static_cast<int64_t>(sx0) * gp.bpp) % sbpp) == 0 &&
                     ((static_cast<int64_t>(sx1) * gp.bpp) % sbpp) == 0) &&
                    ((gp.src_w * gp.bpp >= row_b && gp.src_w * gp.bpp <= pad_b &&
                      ((gp.src_w * gp.bpp) % sbpp) == 0u) ||
                     sx1 > static_cast<int32_t>(iw))) {
                    sx0 = static_cast<int32_t>((static_cast<int64_t>(sx0) * gp.bpp) / sbpp);
                    sx1 = static_cast<int32_t>((static_cast<int64_t>(sx1) * gp.bpp) / sbpp);
                }
                if (sx0 < 0) sx0 = 0;
                if (sy0 < 0) sy0 = 0;
                if (sx1 > static_cast<int32_t>(iw)) sx1 = static_cast<int32_t>(iw);
                if (sy1 > static_cast<int32_t>(ih)) sy1 = static_cast<int32_t>(ih);
                if (sx1 > sx0 && sy1 > sy0) {
                    if (EnqueueImageReadback(img, lay, rng, fmt, lyr, is_3d,
                                               sx0, sy0, static_cast<uint32_t>(sx1 - sx0),
                                               static_cast<uint32_t>(sy1 - sy0),
                                               gp.dst_va, gp.SignedDstPitch(), 0, 0, /*already_transfer_src=*/false)) {
                        ++gpu_copies_exec_frame;
                    }
                }
            };
            if (dma_src_rt >= 0 && rt_pool_[dma_src_rt].layout != VK_IMAGE_LAYOUT_UNDEFINED) {
                auto& sr = rt_pool_[dma_src_rt];
                sr.last_used_frame = gpu_submit_seq_ + 1ull;
                run_dma_i2b(sr.image, sr.layout, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
                            sr.vk_fmt, sr.width, sr.height, 0u, false);
            } else if (dma_src_vs >= 0) {
                auto& sv = vol_pool_[dma_src_vs];
                sv.last_used_frame = gpu_submit_seq_ + 1ull;
                run_dma_i2b(sv.image, sv.layout, sv.FullRange(), sv.format,
                            sv.width, sv.height, vol_layer, sv.tex_type == 2u);
            } else {
                int dma_src_ds = -1;
                uint32_t depth_layer = 0u;
                for (uint32_t ds = 0u; ds < depth_pool_active_; ++ds) {
                    const auto& dl = depth_pool_[ds];
                    if (dl.image == VK_NULL_HANDLE || dl.layout == VK_IMAGE_LAYOUT_UNDEFINED || dl.zeta_va == 0ull) continue;
                    if (dl.zeta_va == gp.src_va) {
                        dma_src_ds = static_cast<int>(ds);
                        depth_layer = (gp.src_layer < dl.layers) ? gp.src_layer : 0u;
                        break;
                    }
                    if (dl.layer_stride > 0ull && gp.src_va > dl.zeta_va) {
                        const uint64_t rel = gp.src_va - dl.zeta_va;
                        if ((rel % dl.layer_stride) == 0ull) {
                            const uint64_t lyr = rel / dl.layer_stride;
                            if (lyr < dl.layers) {
                                dma_src_ds = static_cast<int>(ds);
                                depth_layer = static_cast<uint32_t>(lyr);
                                break;
                            }
                        }
                    }
                }
                if (dma_src_ds >= 0) {
                    auto& dl = depth_pool_[dma_src_ds];
                    dl.last_used_frame = gpu_submit_seq_ + 1ull;
                    const uint32_t eff_dst_w = (gp.dst_w > 0u) ? gp.dst_w : static_cast<uint32_t>(std::max(0, gp.sx1 - gp.sx0));
                    const bool want_stencil =
                        (dl.vk_fmt == VK_FORMAT_D32_SFLOAT_S8_UINT) && (gp.bpp >= 4u) &&
                        (eff_dst_w > 0u) && (gp.dst_pitch >= eff_dst_w) && (gp.dst_pitch < eff_dst_w * 2u);
                    const VkImageAspectFlags copy_aspect =
                        want_stencil ? VK_IMAGE_ASPECT_STENCIL_BIT : VK_IMAGE_ASPECT_DEPTH_BIT;
                    const uint32_t sbpp =
                        want_stencil ? 1u : ((dl.vk_fmt == VK_FORMAT_D16_UNORM) ? 2u : 4u);
                    int32_t sx0 = gp.sx0, sy0 = gp.sy0, sx1 = gp.sx1, sy1 = gp.sy1;
                    if (gp.bpp > 0u && gp.bpp < sbpp &&
                        (((static_cast<int64_t>(sx0) * gp.bpp) % sbpp) == 0 &&
                         ((static_cast<int64_t>(sx1) * gp.bpp) % sbpp) == 0) &&
                        (sx1 > static_cast<int32_t>(dl.width) || gp.src_w >= dl.width * sbpp)) {
                        sx0 = static_cast<int32_t>((static_cast<int64_t>(sx0) * gp.bpp) / sbpp);
                        sx1 = static_cast<int32_t>((static_cast<int64_t>(sx1) * gp.bpp) / sbpp);
                    }
                    if (sx0 < 0) sx0 = 0;
                    if (sy0 < 0) sy0 = 0;
                    if (sx1 > static_cast<int32_t>(dl.width)) sx1 = static_cast<int32_t>(dl.width);
                    if (sy1 > static_cast<int32_t>(dl.height)) sy1 = static_cast<int32_t>(dl.height);
                    const bool is_d24_guest =
                        (dl.guest_zeta_fmt == 0x14u || dl.guest_zeta_fmt == 0x15u ||
                         dl.guest_zeta_fmt == 0x16u || dl.guest_zeta_fmt == 0x18u ||
                         dl.guest_zeta_fmt == 0x1Du);
                    const bool d24_q = (!want_stencil && is_d24_guest && dl.vk_fmt == VK_FORMAT_D32_SFLOAT_S8_UINT);
                    const VkImageAspectFlags full_aspect =
                        (dl.vk_fmt == VK_FORMAT_D16_UNORM)
                            ? VK_IMAGE_ASPECT_DEPTH_BIT
                            : (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT);
                    const VkImageSubresourceRange drng{full_aspect, 0u, dl.mip_levels, 0u, dl.layers};
                    if (sx1 > sx0 && sy1 > sy0) {
                        if (EnqueueImageReadback(dl.image, dl.layout, drng, dl.vk_fmt, depth_layer, false,
                                                   sx0, sy0, static_cast<uint32_t>(sx1 - sx0),
                                                   static_cast<uint32_t>(sy1 - sy0),
                                                   gp.dst_va, gp.SignedDstPitch(), 0, 0,
                                                   /*already_transfer_src=*/false,
                                                   /*bl_bh=*/0u, /*bl_maxwell_gob=*/false,
                                                   /*gpu_rb_mark_only=*/false,
                                                   copy_aspect, d24_q)) {
                            ++gpu_copies_exec_frame;
                        }
                    }
                }
            }
            continue;
        }

        if (gp.kind != GpuCopyKind::DmaBufferCopy) {
            flush_buf_batch();
        }
        const VkFormat sfmt_hint = (gp.src_rt_fmt != 0u) ? tegra::RenderTargetFormatToVk(gp.src_rt_fmt) : VK_FORMAT_UNDEFINED;
        const VkFormat dfmt_hint = (gp.dst_rt_fmt != 0u) ? tegra::RenderTargetFormatToVk(gp.dst_rt_fmt) : VK_FORMAT_UNDEFINED;
        auto find_copy_vol = [&](uint64_t va, uint32_t w, uint32_t h, VkFormat fmt_hint,
                                 uint32_t layer_hint,
                                 int* out_vs, uint32_t* out_lyr, uint32_t* out_mip) -> bool {
            if (va < 0x100000ull) return false;
            auto copy_dim_ok = [&](uint32_t mw, uint32_t mh, VkFormat vfmt) -> bool {
                const uint32_t fbpp = SurfaceFormatBpp(vfmt);
                const bool is_dma = (gp.kind == GpuCopyKind::DmaImageCopy);
                const uint64_t mip_row_bytes = static_cast<uint64_t>(mw) * fbpp;
                const bool w_exact_bytes =
                    (is_dma && gp.bpp > 0u && fbpp > 0u &&
                     static_cast<uint64_t>(w) * gp.bpp == mip_row_bytes);
                const bool w_gob_pad =
                    (fbpp > 0u && mip_row_bytes < 64ull &&
                     ((!is_dma && static_cast<uint64_t>(w) * fbpp == 64ull) ||
                      (is_dma && gp.bpp > 0u && static_cast<uint64_t>(w) * gp.bpp == 64ull)));
                const bool w_ok = (w == 0u || w == mw || w_exact_bytes || w_gob_pad);
                const bool h_ok = (h == 0u || h == mh || (mh < 8u && h == 8u));
                return w_ok && h_ok;
            };
            int best_cube_vs = -1;
            uint32_t best_cube_lyr = 0u, best_cube_mip = 0u;
            int best_cube_rank = -1;
            uint64_t best_cube_frame = 0ull;
            for (uint32_t vs = 0; vs < vol_pool_active_; ++vs) {
                const auto& vl = vol_pool_[vs];
                if (vl.image == VK_NULL_HANDLE) continue;
                if ((vl.tex_type == 3u || vl.tex_type == 8u) && vl.layer_stride != 0 &&
                    vl.CubeCovers(va)) {
                    const uint64_t rel = va - vl.gpu_va;
                    uint64_t lyr = rel / vl.layer_stride;
                    const uint64_t in_face = rel % vl.layer_stride;
                    if (lyr == 0ull && layer_hint > 0u && layer_hint < vl.array_layers) {
                        lyr = layer_hint;
                    }
                    if (lyr < vl.array_layers) {
                        uint32_t mip = UINT32_MAX;
                        if (in_face == 0 && copy_dim_ok(vl.width, vl.height, vl.format)) {
                            mip = 0u;
                        } else if (in_face > 0 && vl.mip_levels > 1u) {
                            for (uint32_t m = 1u; m < vl.mip_levels && m < 8u; ++m) {
                                if (in_face != vl.cube_offsets[m]) continue;
                                const uint32_t mw = (vl.width >> m) > 0u ? (vl.width >> m) : 1u;
                                const uint32_t mh = (vl.height >> m) > 0u ? (vl.height >> m) : 1u;
                                if (copy_dim_ok(mw, mh, vl.format)) {
                                    mip = m;
                                    break;
                                }
                            }
                        }
                        if (mip < vl.mip_levels) {
                            const int fmt_bonus = (fmt_hint != VK_FORMAT_UNDEFINED && vl.format == fmt_hint) ? 1 : 0;
                            const int rank = (mip == 0u ? 2 : 0) + fmt_bonus;
                            if (rank > best_cube_rank ||
                                (rank == best_cube_rank && vl.last_write_frame > best_cube_frame)) {
                                best_cube_vs = static_cast<int>(vs);
                                best_cube_lyr = static_cast<uint32_t>(lyr);
                                best_cube_mip = mip;
                                best_cube_rank = rank;
                                best_cube_frame = vl.last_write_frame;
                            }
                        }
                    }
                } else if (vl.tex_type == 5u && vl.layer_stride != 0 && va >= vl.gpu_va) {
                    const uint64_t diff = va - vl.gpu_va;
                    uint64_t lyr = diff / vl.layer_stride;
                    const uint64_t in_layer = diff % vl.layer_stride;
                    if (lyr == 0ull && layer_hint > 0u && layer_hint < vl.array_layers) {
                        lyr = layer_hint;
                    }
                    if (lyr < vl.array_layers) {
                        if (in_layer == 0ull && copy_dim_ok(vl.width, vl.height, vl.format)) {
                            *out_vs = static_cast<int>(vs);
                            *out_lyr = static_cast<uint32_t>(lyr);
                            *out_mip = 0u;
                            return true;
                        }
                        if (in_layer > 0ull && vl.mip_levels > 1u && vl.CubeCovers(va)) {
                            for (uint32_t m = 1u; m < vl.mip_levels && m < 8u; ++m) {
                                if (in_layer != vl.cube_offsets[m]) continue;
                                const uint32_t mw = (vl.width >> m) > 0u ? (vl.width >> m) : 1u;
                                const uint32_t mh = (vl.height >> m) > 0u ? (vl.height >> m) : 1u;
                                if (copy_dim_ok(mw, mh, vl.format)) {
                                    *out_vs = static_cast<int>(vs);
                                    *out_lyr = static_cast<uint32_t>(lyr);
                                    *out_mip = m;
                                    return true;
                                }
                            }
                        }
                    }
                } else if ((vl.tex_type == 1u || vl.tex_type == 7u) && vl.mip_levels > 1u &&
                           va >= vl.gpu_va &&
                           (fmt_hint == VK_FORMAT_UNDEFINED || vl.format == fmt_hint)) {
                    const uint64_t rel = va - vl.gpu_va;
                    for (uint32_t m = 0u; m < vl.mip_levels && m < 8u; ++m) {
                        if (rel != vl.cube_offsets[m]) continue;
                        const uint32_t mw = (vl.width >> m) > 0u ? (vl.width >> m) : 1u;
                        const uint32_t mh = (vl.height >> m) > 0u ? (vl.height >> m) : 1u;
                        if (copy_dim_ok(mw, mh, vl.format)) {
                            *out_vs = static_cast<int>(vs);
                            *out_lyr = 0u;
                            *out_mip = m;
                            return true;
                        }
                    }
                } else if (vl.tex_type == 2u && vl.layer_stride != 0 && va >= vl.gpu_va &&
                           (w == 0 || (w >= vl.width && w <= vl.width + 63u)) &&
                           (h == 0 || (h >= vl.height && h <= vl.height + 7u))) {
                    const uint64_t dz = vl.layer_stride;
                    const uint32_t bd = vl.z_block_depth ? vl.z_block_depth : 16u;
                    const uint64_t slab = vl.z_slab_stride;
                    const uint64_t diff = va - vl.gpu_va;
                    const uint64_t blk_z = (slab > 0) ? (diff / slab) : 0ull;
                    const uint64_t rem = (slab > 0) ? (diff % slab) : diff;
                    if (blk_z < 8ull && (rem % dz) == 0ull && (rem / dz) < bd) {
                        const uint32_t z = static_cast<uint32_t>(blk_z * bd + (rem / dz));
                        if (z < vl.depth) {
                            *out_vs = static_cast<int>(vs);
                            *out_lyr = z;
                            *out_mip = 0u;
                            return true;
                        }
                    }
                }
            }
            if (best_cube_vs >= 0) {
                *out_vs = best_cube_vs;
                *out_lyr = best_cube_lyr;
                *out_mip = best_cube_mip;
                return true;
            }
            return false;
        };
        // Handle vol_pool_ <-> vol_pool_ GPU copies (cubemap/cube-array/2D-array/3D slice copies via Fermi2D or CopyEngine)
        int src_vs = -1, dst_vs = -1;
        uint32_t src_vlyr = 0, src_vmip = 0, dst_vlyr = 0, dst_vmip = 0;
        const bool has_src_vol = find_copy_vol(gp.src_va, gp.src_w, gp.src_h, sfmt_hint, gp.src_layer, &src_vs, &src_vlyr, &src_vmip);
        bool has_dst_vol = find_copy_vol(gp.dst_va, gp.dst_w, gp.dst_h, dfmt_hint, gp.dst_layer, &dst_vs, &dst_vlyr, &dst_vmip);
        if (gp.dst_linear == 0u && has_src_vol && !has_dst_vol && gp.dst_va >= 0x100000ull) {
            const auto& sv = vol_pool_[src_vs];
            if ((sv.tex_type == 3u || sv.tex_type == 8u) && src_vlyr == 0u && src_vmip == 0u) {
                const int nvs = FindOrAllocVolSlot(gp.dst_va, sv.width, sv.height, 1u, 3u, sv.format,
                                                   sv.layer_stride, sv.mip_levels);
                if (nvs >= 0) {
                    vol_pool_[nvs].layer_stride = sv.layer_stride;
                    dst_vs = nvs;
                    dst_vlyr = 0u;
                    dst_vmip = 0u;
                    has_dst_vol = true;
                }
            } else if (sv.tex_type == 2u && src_vlyr == 0u && src_vmip == 0u) {
                const int nvs = FindOrAllocVolSlot(gp.dst_va, sv.width, sv.height, sv.depth, 2u, sv.format,
                                                   0, 1u, sv.z_block_depth);
                if (nvs >= 0) {
                    vol_pool_[nvs].layer_stride = sv.layer_stride;
                    vol_pool_[nvs].z_block_depth = sv.z_block_depth;
                    vol_pool_[nvs].z_slab_stride = sv.z_slab_stride;
                    dst_vs = nvs;
                    dst_vlyr = 0u;
                    dst_vmip = 0u;
                    has_dst_vol = true;
                }
            }
        }
        if (gp.dst_linear == 0u && has_src_vol && has_dst_vol &&
            !(src_vs == dst_vs && src_vlyr == dst_vlyr && src_vmip == dst_vmip) &&
            vol_pool_[src_vs].layout != VK_IMAGE_LAYOUT_UNDEFINED) {
            auto& sv = vol_pool_[src_vs];
            auto& dv = vol_pool_[dst_vs];
            const uint64_t cur_vf = gpu_submit_seq_ + 1ull;
            sv.last_used_frame = cur_vf;
            dv.last_used_frame = cur_vf;
            dv.last_write_frame = cur_vf;
            const uint32_t sw = (sv.width >> src_vmip) > 0u ? (sv.width >> src_vmip) : 1u;
            const uint32_t sh = (sv.height >> src_vmip) > 0u ? (sv.height >> src_vmip) : 1u;
            const uint32_t dw = (dv.width >> dst_vmip) > 0u ? (dv.width >> dst_vmip) : 1u;
            const uint32_t dh = (dv.height >> dst_vmip) > 0u ? (dv.height >> dst_vmip) : 1u;
            const VkImageLayout src_copy_lay = (src_vs == dst_vs) ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
            const VkImageLayout dst_copy_lay = (src_vs == dst_vs) ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            VkImageMemoryBarrier pre[2]{};
            uint32_t pre_cnt = 0;
            pre[pre_cnt].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
            pre[pre_cnt].srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                                         VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT;
            pre[pre_cnt].dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT | ((src_vs == dst_vs) ? static_cast<VkAccessFlags>(VK_ACCESS_TRANSFER_WRITE_BIT) : 0u);
            pre[pre_cnt].oldLayout = sv.layout;
            pre[pre_cnt].newLayout = src_copy_lay;
            pre[pre_cnt].image = sv.image;
            pre[pre_cnt].subresourceRange = sv.FullRange();
            ++pre_cnt;
            if (src_vs != dst_vs) {
                pre[pre_cnt].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                pre[pre_cnt].srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                                             VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
                pre[pre_cnt].dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                pre[pre_cnt].oldLayout = dv.layout;
                pre[pre_cnt].newLayout = dst_copy_lay;
                pre[pre_cnt].image = dv.image;
                pre[pre_cnt].subresourceRange = dv.FullRange();
                ++pre_cnt;
            }
            flush_buf_batch();
            const bool dst_was_undef = (src_vs != dst_vs && dv.layout == VK_IMAGE_LAYOUT_UNDEFINED);
            ctx_->CmdPipelineBarrier(primary_cb_, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                     VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, pre_cnt, pre);

            const bool src_3d = (sv.tex_type == 2u);
            const bool dst_3d = (dv.tex_type == 2u);
            const bool whole_vol_copy = (gp.kind == GpuCopyKind::DmaBufferCopy &&
                                         !src_3d && !dst_3d && src_vlyr == 0u && src_vmip == 0u &&
                                         dst_vlyr == 0u && dst_vmip == 0u &&
                                         sv.width == dv.width && sv.height == dv.height &&
                                         sv.array_layers == dv.array_layers && sv.format == dv.format &&
                                         sv.layer_stride > 0 &&
                                         gp.copy_bytes >= sv.layer_stride * sv.array_layers);
            if (dst_was_undef && !whole_vol_copy && ctx_->CmdClearColorImage != nullptr) {
                VkClearColorValue zc{};
                VkImageSubresourceRange cr = dv.FullRange();
                ctx_->CmdClearColorImage(primary_cb_, dv.image, dst_copy_lay, &zc, 1, &cr);
                VkImageMemoryBarrier cb_b{};
                cb_b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                cb_b.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                cb_b.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                cb_b.oldLayout = dst_copy_lay;
                cb_b.newLayout = dst_copy_lay;
                cb_b.image = dv.image;
                cb_b.subresourceRange = cr;
                ctx_->CmdPipelineBarrier(primary_cb_, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                         VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &cb_b);
            }
            const bool can_copy = (sw == dw && sh == dh && sv.format == dv.format && ctx_->CmdCopyImage != nullptr);
#ifndef MARIACHII_PUBLIC_BUILD
            if ((dv.tex_type == 3u || dv.tex_type == 8u) && dv.width == 256u && dst_vmip >= 2u) {
                static uint32_t s_cube_copy_log = 0u;
                if (s_cube_copy_log < 64u) {
                    ++s_cube_copy_log;
                    platform::Log("cube_wr: [COPY_VOL] dst_slot=%d va=0x%llx tt=%u w=%u lyr=%u mip=%u src_slot=%d src_va=0x%llx src_mip=%u whole=%u",
                                  dst_vs, static_cast<unsigned long long>(dv.gpu_va), dv.tex_type, dv.width,
                                  dst_vlyr, dst_vmip, src_vs, static_cast<unsigned long long>(sv.gpu_va),
                                  src_vmip, whole_vol_copy ? 1u : 0u);
                }
            }
#endif
            if (whole_vol_copy && ctx_->CmdCopyImage != nullptr) {
                const uint32_t mcnt = (sv.mip_levels < dv.mip_levels) ? sv.mip_levels : dv.mip_levels;
                VkImageCopy ics[12]{};
                uint32_t ic_n = 0;
                for (uint32_t m = 0; m < mcnt && ic_n < 12u; ++m) {
                    const uint32_t mw = (sv.width >> m) > 0u ? (sv.width >> m) : 1u;
                    const uint32_t mh = (sv.height >> m) > 0u ? (sv.height >> m) : 1u;
                    ics[ic_n].srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, m, 0u, sv.array_layers};
                    ics[ic_n].dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, m, 0u, dv.array_layers};
                    ics[ic_n].extent = {mw, mh, 1u};
                    ++ic_n;
                }
                if (ic_n > 0u) {
                    ctx_->CmdCopyImage(primary_cb_, sv.image, src_copy_lay, dv.image, dst_copy_lay, ic_n, ics);
                }
            } else if (can_copy) {
                VkImageCopy ic{};
                ic.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, src_vmip, src_3d ? 0u : src_vlyr, 1u};
                ic.srcOffset = {0, 0, src_3d ? static_cast<int32_t>(src_vlyr) : 0};
                ic.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, dst_vmip, dst_3d ? 0u : dst_vlyr, 1u};
                ic.dstOffset = {0, 0, dst_3d ? static_cast<int32_t>(dst_vlyr) : 0};
                ic.extent = {sw, sh, 1u};
                ctx_->CmdCopyImage(primary_cb_, sv.image, src_copy_lay, dv.image, dst_copy_lay, 1, &ic);
            } else if (ctx_->CmdBlitImage != nullptr) {
                VkImageBlit ib{};
                ib.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, src_vmip, src_3d ? 0u : src_vlyr, 1u};
                ib.srcOffsets[0] = {0, 0, src_3d ? static_cast<int32_t>(src_vlyr) : 0};
                ib.srcOffsets[1] = {static_cast<int32_t>(sw), static_cast<int32_t>(sh), src_3d ? static_cast<int32_t>(src_vlyr + 1u) : 1};
                ib.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, dst_vmip, dst_3d ? 0u : dst_vlyr, 1u};
                ib.dstOffsets[0] = {0, 0, dst_3d ? static_cast<int32_t>(dst_vlyr) : 0};
                ib.dstOffsets[1] = {static_cast<int32_t>(dw), static_cast<int32_t>(dh), dst_3d ? static_cast<int32_t>(dst_vlyr + 1u) : 1};
                ctx_->CmdBlitImage(primary_cb_, sv.image, src_copy_lay, dv.image, dst_copy_lay, 1, &ib,
                                   gp.filter_linear ? VK_FILTER_LINEAR : VK_FILTER_NEAREST);
            }

            VkImageMemoryBarrier post[2]{};
            uint32_t post_cnt = 0;
            post[post_cnt].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
            post[post_cnt].srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT | ((src_vs == dst_vs) ? static_cast<VkAccessFlags>(VK_ACCESS_TRANSFER_WRITE_BIT) : 0u);
            post[post_cnt].dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
            post[post_cnt].oldLayout = src_copy_lay;
            post[post_cnt].newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            post[post_cnt].image = sv.image;
            post[post_cnt].subresourceRange = sv.FullRange();
            ++post_cnt;
            if (src_vs != dst_vs) {
                post[post_cnt].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                post[post_cnt].srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                post[post_cnt].dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_READ_BIT |
                                               VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
                post[post_cnt].oldLayout = dst_copy_lay;
                post[post_cnt].newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                post[post_cnt].image = dv.image;
                post[post_cnt].subresourceRange = dv.FullRange();
                ++post_cnt;
            }
            ctx_->CmdPipelineBarrier(primary_cb_, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                     VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, nullptr, 0, nullptr, post_cnt, post);
            sv.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            dv.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            if (whole_vol_copy && ctx_->CmdCopyImage != nullptr) {
                const uint32_t mcnt = std::min({sv.mip_levels, dv.mip_levels, 8u});
                for (uint32_t m = 0u; m < mcnt; ++m) {
                    dv.MarkAllLayersMipWritten(m);
                }
            } else if (dst_vmip < 8u && dst_vmip < dv.mip_levels) {
                dv.MarkLayerMipWritten(dst_vlyr, dst_vmip);
            }
            ++gpu_copies_exec_frame;
            continue;
        }
        // Depth-to-depth GPU copy (e.g. main 1920x1080 or DRS-scaled 953x536 depth snapshot)
        const uint64_t cur_df_sel = gpu_submit_seq_ + 1ull;
        int src_d = -1, dst_d = -1;
        int best_src_rank = -1;
        uint32_t best_src_diff = UINT32_MAX;
        for (uint32_t ds = 0; ds < depth_pool_active_; ++ds) {
            const auto& dl = depth_pool_[ds];
            if (dl.image == VK_NULL_HANDLE || dl.zeta_va != gp.src_va) continue;
            const bool active_cur = (dl.last_used_frame == cur_df_sel);
            const bool written = (dl.layout != VK_IMAGE_LAYOUT_UNDEFINED && (dl.layer_used_mask != 0u || dl.ever_layer_used_mask != 0u || dl.layout_init));
            const int rank = (active_cur && written) ? 3 : (written ? 2 : (active_cur ? 1 : 0));
            const uint32_t dw = (gp.src_w > 0u) ? ((dl.width > gp.src_w) ? (dl.width - gp.src_w) : (gp.src_w - dl.width)) : 0u;
            const uint32_t dh = (gp.src_h > 0u) ? ((dl.height > gp.src_h) ? (dl.height - gp.src_h) : (gp.src_h - dl.height)) : 0u;
            const uint32_t diff = dw + dh;
            if (src_d < 0 || rank > best_src_rank || (rank == best_src_rank && diff < best_src_diff)) {
                src_d = static_cast<int>(ds);
                best_src_rank = rank;
                best_src_diff = diff;
            }
        }
        int best_dst_rank = -1;
        uint32_t best_dst_diff = UINT32_MAX;
        for (uint32_t ds = 0; ds < depth_pool_active_; ++ds) {
            const auto& dl = depth_pool_[ds];
            if (dl.image == VK_NULL_HANDLE || dl.zeta_va != gp.dst_va) continue;
            const bool active_cur = (dl.last_used_frame == cur_df_sel);
            const bool matches_src =
                (src_d >= 0 && gp.kind == GpuCopyKind::DmaImageCopy &&
                 dl.width == depth_pool_[src_d].width && dl.height == depth_pool_[src_d].height);
            const int rank = (active_cur ? 2 : 0) + (matches_src ? 1 : 0);
            const uint32_t dw = (gp.dst_w > 0u) ? ((dl.width > gp.dst_w) ? (dl.width - gp.dst_w) : (gp.dst_w - dl.width)) : 0u;
            const uint32_t dh = (gp.dst_h > 0u) ? ((dl.height > gp.dst_h) ? (dl.height - gp.dst_h) : (gp.dst_h - dl.height)) : 0u;
            const uint32_t diff = dw + dh;
            if (dst_d < 0 || rank > best_dst_rank || (rank == best_dst_rank && diff < best_dst_diff)) {
                dst_d = static_cast<int>(ds);
                best_dst_rank = rank;
                best_dst_diff = diff;
            }
        }
        if (src_d >= 0 && dst_d >= 0 && src_d != dst_d &&
            depth_pool_[src_d].layout != VK_IMAGE_LAYOUT_UNDEFINED &&
            depth_pool_[src_d].layers >= 1u && depth_pool_[dst_d].layers >= 1u &&
            depth_pool_[src_d].vk_fmt == depth_pool_[dst_d].vk_fmt &&
            (ctx_->CmdCopyImage != nullptr || ctx_->CmdBlitImage != nullptr)) {
            auto& sd = depth_pool_[src_d];
            auto& dd = depth_pool_[dst_d];
            int32_t sx0 = gp.sx0, sy0 = gp.sy0, sx1 = gp.sx1, sy1 = gp.sy1;
            int32_t dx0 = gp.dx0, dy0 = gp.dy0, dx1 = gp.dx1, dy1 = gp.dy1;
            if (gp.kind != GpuCopyKind::Fermi2DBlit || sx1 <= sx0 || sy1 <= sy0 || dx1 <= dx0 || dy1 <= dy0) {
                sx0 = 0; sy0 = 0; sx1 = static_cast<int32_t>(sd.width); sy1 = static_cast<int32_t>(sd.height);
                dx0 = 0; dy0 = 0; dx1 = static_cast<int32_t>(dd.width); dy1 = static_cast<int32_t>(dd.height);
            }
            if (sx0 < 0) sx0 = 0;
            if (sy0 < 0) sy0 = 0;
            if (dx0 < 0) dx0 = 0;
            if (dy0 < 0) dy0 = 0;
            if (sx1 > static_cast<int32_t>(sd.width)) sx1 = static_cast<int32_t>(sd.width);
            if (sy1 > static_cast<int32_t>(sd.height)) sy1 = static_cast<int32_t>(sd.height);
            if (dx1 > static_cast<int32_t>(dd.width)) dx1 = static_cast<int32_t>(dd.width);
            if (dy1 > static_cast<int32_t>(dd.height)) dy1 = static_cast<int32_t>(dd.height);
            const int32_t sw = sx1 - sx0, sh = sy1 - sy0;
            const int32_t dw = dx1 - dx0, dh = dy1 - dy0;
            const bool exact_copy = (sw > 0 && sh > 0 && sw == dw && sh == dh && ctx_->CmdCopyImage != nullptr);
            const bool scaled_blit = (!exact_copy && sw > 0 && sh > 0 && dw > 0 && dh > 0 && ctx_->CmdBlitImage != nullptr);
            if (exact_copy || scaled_blit) {
                const uint64_t cur_df = gpu_submit_seq_ + 1ull;
                sd.last_used_frame = cur_df;
                dd.last_used_frame = cur_df;
                if (sd.guest_zeta_fmt != 0u) dd.guest_zeta_fmt = sd.guest_zeta_fmt;
                const VkImageAspectFlags dasp = (sd.vk_fmt == VK_FORMAT_D16_UNORM)
                                                    ? VK_IMAGE_ASPECT_DEPTH_BIT
                                                    : (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT);
                VkImageMemoryBarrier pre[2]{};
                pre[0].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                pre[0].srcAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT |
                                       VK_ACCESS_SHADER_READ_BIT;
                pre[0].dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
                pre[0].oldLayout = sd.layout;
                pre[0].newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
                pre[0].image = sd.image;
                pre[0].subresourceRange = {dasp, 0, 1, 0, sd.layers};
                pre[1].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                pre[1].srcAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT |
                                       VK_ACCESS_TRANSFER_WRITE_BIT;
                pre[1].dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                pre[1].oldLayout = dd.layout;
                pre[1].newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                pre[1].image = dd.image;
                pre[1].subresourceRange = {dasp, 0, 1, 0, dd.layers};
                ctx_->CmdPipelineBarrier(primary_cb_, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                         VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 2, pre);
                if (exact_copy) {
                    VkImageCopy ic{};
                    ic.srcSubresource = {dasp, 0, 0, 1};
                    ic.srcOffset = {sx0, sy0, 0};
                    ic.dstSubresource = {dasp, 0, 0, 1};
                    ic.dstOffset = {dx0, dy0, 0};
                    ic.extent = {static_cast<uint32_t>(sw), static_cast<uint32_t>(sh), 1u};
                    ctx_->CmdCopyImage(primary_cb_, sd.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                       dd.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &ic);
                } else {
                    VkImageBlit ib{};
                    ib.srcSubresource = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 0, 1};
                    ib.srcOffsets[0] = {sx0, sy0, 0};
                    ib.srcOffsets[1] = {sx1, sy1, 1};
                    ib.dstSubresource = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 0, 1};
                    ib.dstOffsets[0] = {dx0, dy0, 0};
                    ib.dstOffsets[1] = {dx1, dy1, 1};
                    ctx_->CmdBlitImage(primary_cb_, sd.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                       dd.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &ib, VK_FILTER_NEAREST);
                }
                VkImageMemoryBarrier post[2]{};
                post[0].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                post[0].srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
                post[0].dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
                                        VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
                post[0].oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
                post[0].newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                post[0].image = sd.image;
                post[0].subresourceRange = {dasp, 0, 1, 0, sd.layers};
                post[1].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                post[1].srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                post[1].dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
                                        VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
                post[1].oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                post[1].newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                post[1].image = dd.image;
                post[1].subresourceRange = {dasp, 0, 1, 0, dd.layers};
                ctx_->CmdPipelineBarrier(primary_cb_, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                         VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, nullptr, 0, nullptr, 2, post);
                sd.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                dd.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                dd.layout_init = true;
                dd.layer_used_mask |= 1u;
                dd.ever_layer_used_mask |= 1u;
                dd.copied_base_depth = true;
                ++gpu_copies_exec_frame;
                continue;
            }
        }
        const int src_rt = find_copy_rt(gp.src_va, gp.src_w, gp.src_h, sfmt_hint, src_cva, true);
        uint32_t eff_dst_w = gp.dst_w;
        uint32_t eff_dst_h = gp.dst_h;
        if (src_rt >= 0) {
            const auto& sr_dim = rt_pool_[src_rt];
            if (gp.src_w == gp.dst_w && gp.src_h == gp.dst_h &&
                sr_dim.width <= gp.src_w && sr_dim.height <= gp.src_h &&
                (sr_dim.width < gp.src_w || sr_dim.height < gp.src_h) &&
                gp.dx0 == 0 && gp.dy0 == 0 && gp.dx1 > 0 && gp.dy1 > 0 &&
                static_cast<uint32_t>(gp.dx1) == sr_dim.width &&
                static_cast<uint32_t>(gp.dy1) == sr_dim.height) {
                eff_dst_w = sr_dim.width;
                eff_dst_h = sr_dim.height;
            }
        }
        const int dst_rt = find_copy_rt(gp.dst_va, eff_dst_w, eff_dst_h, dfmt_hint, dst_cva);
        static uint32_t s_gc_seen_logs = 0;
        if (do_full_scan && s_gc_seen_logs < 64u) {
            ++s_gc_seen_logs;
            platform::Log("gpu_scan: GPU_COPY_SEEN kind=%u p<%u c<%u src=0x%llx(%ux%u,rt=%d,lay=%d) -> dst=0x%llx(%ux%u,rt=%d) sz=%u",
                          static_cast<uint32_t>(gp.kind), gp.before_pass_index, gp.before_compute_index,
                          static_cast<unsigned long long>(gp.src_va), gp.src_w, gp.src_h, src_rt,
                          src_rt >= 0 ? static_cast<int>(rt_pool_[src_rt].layout) : -1,
                          static_cast<unsigned long long>(gp.dst_va), gp.dst_w, gp.dst_h, dst_rt, gp.copy_bytes);
        }
        if (src_rt >= 0 && dst_rt >= 0 && src_rt != dst_rt &&
            rt_pool_[src_rt].layout != VK_IMAGE_LAYOUT_UNDEFINED) {
            auto& sr = rt_pool_[src_rt];
            auto& dr = rt_pool_[dst_rt];
            dr.cpu_seeded_storage = false;
            dr.cpu_seed_dirty = false;
            int32_t sx0 = gp.sx0, sy0 = gp.sy0, sx1 = gp.sx1, sy1 = gp.sy1;
            int32_t dx0 = gp.dx0, dy0 = gp.dy0, dx1 = gp.dx1, dy1 = gp.dy1;
            if (gp.kind == GpuCopyKind::DmaBufferCopy) {
                sx0 = 0; sy0 = 0; sx1 = static_cast<int32_t>(sr.width); sy1 = static_cast<int32_t>(sr.height);
                dx0 = 0; dy0 = 0; dx1 = static_cast<int32_t>(dr.width); dy1 = static_cast<int32_t>(dr.height);
            } else if (gp.kind == GpuCopyKind::DmaImageCopy) {
                const uint32_t sbpp = VkFormatTexelBpp(sr.vk_fmt);
                const uint32_t dbpp = VkFormatTexelBpp(dr.vk_fmt);
                if (gp.bpp == 1u && sbpp > 1u && gp.src_w == sr.width * sbpp) {
                    sx0 /= static_cast<int32_t>(sbpp);
                    sx1 /= static_cast<int32_t>(sbpp);
                }
                if (gp.bpp == 1u && dbpp > 1u && gp.dst_w == dr.width * dbpp) {
                    dx0 /= static_cast<int32_t>(dbpp);
                    dx1 /= static_cast<int32_t>(dbpp);
                }
            }
            if (sx0 < 0) sx0 = 0;
            if (sy0 < 0) sy0 = 0;
            if (dx0 < 0) dx0 = 0;
            if (dy0 < 0) dy0 = 0;
            if (sx1 > static_cast<int32_t>(sr.width)) sx1 = static_cast<int32_t>(sr.width);
            if (sy1 > static_cast<int32_t>(sr.height)) sy1 = static_cast<int32_t>(sr.height);
            if (dx1 > static_cast<int32_t>(dr.width)) dx1 = static_cast<int32_t>(dr.width);
            if (dy1 > static_cast<int32_t>(dr.height)) dy1 = static_cast<int32_t>(dr.height);
            const int32_t sw = sx1 - sx0, sh = sy1 - sy0;
            const int32_t dw = dx1 - dx0, dh = dy1 - dy0;
            if (sw > 0 && sh > 0 && dw > 0 && dh > 0) {
                VkImageMemoryBarrier pre[2]{};
                pre[0].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                pre[0].srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                                       VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT;
                pre[0].dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
                pre[0].oldLayout = sr.layout;
                pre[0].newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
                pre[0].image = sr.image;
                pre[0].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
                pre[1].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                pre[1].srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                                       VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
                pre[1].dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                pre[1].oldLayout = dr.layout;
                pre[1].newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                pre[1].image = dr.image;
                pre[1].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
                ctx_->CmdPipelineBarrier(primary_cb_, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                         VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 2, pre);

                const bool is_msaa_resolve = (sr.samples > 1u && dr.samples <= 1u && sw == dw && sh == dh &&
                                              sr.vk_fmt == dr.vk_fmt && ctx_->CmdResolveImage != nullptr);
                const bool can_copy = (sr.samples == dr.samples && sw == dw && sh == dh &&
                                       sr.vk_fmt == dr.vk_fmt && ctx_->CmdCopyImage != nullptr);
                if (is_msaa_resolve) {
                    VkImageResolve ir{};
                    ir.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                    ir.srcOffset = {sx0, sy0, 0};
                    ir.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                    ir.dstOffset = {dx0, dy0, 0};
                    ir.extent = {static_cast<uint32_t>(sw), static_cast<uint32_t>(sh), 1u};
                    ctx_->CmdResolveImage(primary_cb_, sr.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                          dr.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &ir);
                } else if (can_copy) {
                    VkImageCopy ic{};
                    ic.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                    ic.srcOffset = {sx0, sy0, 0};
                    ic.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                    ic.dstOffset = {dx0, dy0, 0};
                    ic.extent = {static_cast<uint32_t>(sw), static_cast<uint32_t>(sh), 1u};
                    ctx_->CmdCopyImage(primary_cb_, sr.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                       dr.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &ic);
                } else if (sr.samples <= 1u && dr.samples <= 1u && ctx_->CmdBlitImage != nullptr) {
                    VkImageBlit ib{};
                    ib.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                    ib.srcOffsets[0] = {sx0, sy0, 0};
                    ib.srcOffsets[1] = {sx1, sy1, 1};
                    ib.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                    ib.dstOffsets[0] = {dx0, dy0, 0};
                    ib.dstOffsets[1] = {dx1, dy1, 1};
                    ctx_->CmdBlitImage(primary_cb_, sr.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                       dr.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &ib,
                                       gp.filter_linear ? VK_FILTER_LINEAR : VK_FILTER_NEAREST);
                }
                // A pitch-linear Fermi2D destination is guest buffer memory the CPU reads back (e.g. the 1x1
                // auto-exposure result or baked animation tables), so the copied texels must also land in guest RAM.
                bool dst_rb_from_dr = false;
                if (gp.kind == GpuCopyKind::Fermi2DBlit && gp.dst_linear != 0u && can_copy) {
                    (void)EnqueueImageReadback(sr.image, sr.layout, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
                                                 sr.vk_fmt, 0u, false, sx0, sy0,
                                                 static_cast<uint32_t>(sw), static_cast<uint32_t>(sh),
                                                 gp.dst_va, gp.SignedDstPitch(), dx0, dy0, /*already_transfer_src=*/true);
                } else if (gp.kind == GpuCopyKind::Fermi2DBlit && gp.dst_linear != 0u && !can_copy &&
                           ctx_->CmdBlitImage != nullptr) {
                    VkImageMemoryBarrier to_src{};
                    to_src.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                    to_src.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                    to_src.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
                    to_src.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                    to_src.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
                    to_src.image = dr.image;
                    to_src.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
                    ctx_->CmdPipelineBarrier(primary_cb_, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                             VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &to_src);
                    dst_rb_from_dr = true;
                    (void)EnqueueImageReadback(dr.image, dr.layout, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
                                                 dr.vk_fmt, 0u, false, dx0, dy0,
                                                 static_cast<uint32_t>(dw), static_cast<uint32_t>(dh),
                                                 gp.dst_va, gp.SignedDstPitch(), dx0, dy0, /*already_transfer_src=*/true);
                }

                VkImageMemoryBarrier post[2]{};
                post[0].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                post[0].srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
                post[0].dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
                post[0].oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
                post[0].newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                post[0].image = sr.image;
                post[0].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
                post[1].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                post[1].srcAccessMask = dst_rb_from_dr
                                            ? (VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT)
                                            : VK_ACCESS_TRANSFER_WRITE_BIT;
                post[1].dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_READ_BIT |
                                        VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
                post[1].oldLayout = dst_rb_from_dr
                                        ? VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL
                                        : VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                post[1].newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                post[1].image = dr.image;
                post[1].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
                ctx_->CmdPipelineBarrier(primary_cb_, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                         VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, nullptr, 0, nullptr, 2, post);
                sr.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                dr.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                dr.used_this_frame = true;
                dr.MarkRendered(gpu_submit_seq_ + 1ull);
                ++gpu_copies_exec_frame;
                if (do_full_scan && gpu_copies_exec_frame <= 24u) {
                    platform::Log("gpu_scan: GPU_COPY kind=%u p<%u c<%u src=0x%llx(%ux%u,f%d) -> dst=0x%llx(%ux%u,f%d) rect=(%d,%d-%d,%d)->(%d,%d-%d,%d) %s",
                                  static_cast<uint32_t>(gp.kind), gp.before_pass_index, gp.before_compute_index,
                                  static_cast<unsigned long long>(gp.src_va), sr.width, sr.height, static_cast<int>(sr.vk_fmt),
                                  static_cast<unsigned long long>(gp.dst_va), dr.width, dr.height, static_cast<int>(dr.vk_fmt),
                                  sx0, sy0, sx1, sy1, dx0, dy0, dx1, dy1, can_copy ? "COPY" : "BLIT");
                }
                continue;
            }
        }
        // Fermi2D pitch-linear CPU readback when the destination buffer was never bound as an RT (dst_rt < 0)
        // OR aliases the same physical CPU VA as the source RT (dst_rt == src_rt, e.g. in-place decompression).
        if (src_rt >= 0 && (dst_rt < 0 || dst_rt == src_rt) && gp.kind == GpuCopyKind::Fermi2DBlit &&
            gp.dst_linear != 0u && rt_pool_[src_rt].layout != VK_IMAGE_LAYOUT_UNDEFINED) {
            auto& sr = rt_pool_[src_rt];
            const int32_t sx0 = std::max<int32_t>(0, gp.sx0);
            const int32_t sy0 = std::max<int32_t>(0, gp.sy0);
            const int32_t sx1 = std::min<int32_t>(static_cast<int32_t>(sr.width), gp.sx1);
            const int32_t sy1 = std::min<int32_t>(static_cast<int32_t>(sr.height), gp.sy1);
            const int32_t dx0 = std::max<int32_t>(0, gp.dx0);
            const int32_t dy0 = std::max<int32_t>(0, gp.dy0);
            const int32_t sw = sx1 - sx0, sh = sy1 - sy0;
            const int32_t dw = gp.dx1 - gp.dx0, dh = gp.dy1 - gp.dy0;
            const bool fmt_ok = (dfmt_hint == VK_FORMAT_UNDEFINED) ||
                                RtVkFmtCompatible(sr.vk_fmt, sr.is_srgb, dfmt_hint);
            if (sw > 0 && sh > 0 && sw == dw && sh == dh && fmt_ok) {
                sr.last_used_frame = gpu_submit_seq_ + 1ull;
                if (EnqueueImageReadback(sr.image, sr.layout, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
                                           sr.vk_fmt, 0u, false, sx0, sy0,
                                           static_cast<uint32_t>(sw), static_cast<uint32_t>(sh),
                                           gp.dst_va, gp.SignedDstPitch(), dx0, dy0, /*already_transfer_src=*/false)) {
                    ++gpu_copies_exec_frame;
                    continue;
                }
            }
        }
        // Pitch-to-pitch / linear DmaBufferCopy reading back from a GPU-rendered RT (base or sub-offset) into guest memory,
        // including same-cpu_va alias copies (e.g. compressible VA -> 1:1 CPU alias).
        if (gp.kind == GpuCopyKind::DmaBufferCopy && gp.copy_bytes > 0u &&
            (dst_rt < 0 || dst_rt == src_rt)) {
            size_t tmp_soff = 0;
            uint32_t tmp_scap = 0;
            if (!find_copy_ssbo(gp.src_va, gp.copy_bytes, &tmp_soff, &tmp_scap)) {
                int eff_src_rt = src_rt;
                uint64_t rel_off = 0ull;
                if (eff_src_rt < 0) {
                    for (uint32_t s = 1u; s < rt_pool_active_; ++s) {
                        const auto& cand = rt_pool_[s];
                        if (cand.image == VK_NULL_HANDLE || cand.layout == VK_IMAGE_LAYOUT_UNDEFINED) continue;
                        const uint32_t cbpp = VkFormatTexelBpp(cand.vk_fmt);
                        const uint64_t cbytes = static_cast<uint64_t>(cand.width) * cand.height * cbpp;
                        if (cbpp == 0u || cbytes == 0ull) continue;
                        if (cand.rt_va >= 0x100000ull && gp.src_va > cand.rt_va &&
                            gp.src_va - cand.rt_va < cbytes) {
                            eff_src_rt = static_cast<int>(s);
                            rel_off = gp.src_va - cand.rt_va;
                            break;
                        }
                        if (src_cva >= 0x100000ull && cand.rt_cpu_va >= 0x100000ull &&
                            src_cva > cand.rt_cpu_va && src_cva - cand.rt_cpu_va < cbytes) {
                            eff_src_rt = static_cast<int>(s);
                            rel_off = src_cva - cand.rt_cpu_va;
                            break;
                        }
                    }
                }
                if (eff_src_rt >= 0 && rt_pool_[eff_src_rt].layout != VK_IMAGE_LAYOUT_UNDEFINED) {
                    auto& sr = rt_pool_[eff_src_rt];
                    const uint32_t bpp = VkFormatTexelBpp(sr.vk_fmt);
                    const uint32_t row_bytes = sr.width * bpp;
                    if (bpp > 0u && row_bytes > 0u && sr.width > 0u && sr.height > 0u &&
                        (rel_off % bpp) == 0ull) {
                        const uint32_t sy0 = static_cast<uint32_t>(rel_off / row_bytes);
                        const uint32_t sx0 = static_cast<uint32_t>((rel_off % row_bytes) / bpp);
                        if (sy0 < sr.height && sx0 < sr.width) {
                            const uint32_t rem_w = sr.width - sx0;
                            const uint32_t rem_h = sr.height - sy0;
                            const uint32_t full_rows = (sx0 == 0u) ? (gp.copy_bytes / row_bytes) : 0u;
                            const uint32_t rows = (full_rows > 0u) ? std::min<uint32_t>(full_rows, rem_h) : 1u;
                            const uint32_t sw = (full_rows > 0u)
                                                    ? sr.width
                                                    : std::min<uint32_t>(rem_w, std::max<uint32_t>(1u, gp.copy_bytes / bpp));
                            const int32_t spitch = (gp.dst_pitch != 0u) ? gp.SignedDstPitch()
                                                                        : static_cast<int32_t>(sw * bpp);
                            flush_buf_batch();
                            sr.last_used_frame = gpu_submit_seq_ + 1ull;
                            if (EnqueueImageReadback(sr.image, sr.layout, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
                                                       sr.vk_fmt, 0u, false,
                                                       static_cast<int32_t>(sx0), static_cast<int32_t>(sy0),
                                                       sw, rows, gp.dst_va, spitch, 0, 0,
                                                       /*already_transfer_src=*/false)) {
                                ++gpu_copies_exec_frame;
                                continue;
                            }
                        }
                    }
                }
            }
        }
        // Also support Fermi2D / DmaImageCopy from a vol_pool_ 2D-array/cubemap/3D volume (any slice!)
        // into rt_pool_ AND/OR directly into a pitch-linear CPU readback destination (even when dst_rt < 0)!
        if (src_rt < 0 &&
            (gp.kind == GpuCopyKind::Fermi2DBlit || gp.kind == GpuCopyKind::DmaImageCopy)) {
            uint32_t vol_layer = 0u;
            const int src_vs = find_copy_vol_slice(gp.src_va, gp.src_w, gp.src_h, gp.src_layer, &vol_layer, src_cva);
            if (src_vs >= 0) {
                auto& sv = vol_pool_[src_vs];
                sv.last_used_frame = gpu_submit_seq_ + 1ull;
                const bool is_3d = (sv.tex_type == 2u);
                if (dst_rt >= 0) {
                    auto& dr = rt_pool_[dst_rt];
                    int32_t sx0 = std::max<int32_t>(0, gp.sx0), sy0 = std::max<int32_t>(0, gp.sy0);
                    int32_t sx1 = std::min<int32_t>(static_cast<int32_t>(sv.width), gp.sx1);
                    int32_t sy1 = std::min<int32_t>(static_cast<int32_t>(sv.height), gp.sy1);
                    int32_t dx0 = std::max<int32_t>(0, gp.dx0), dy0 = std::max<int32_t>(0, gp.dy0);
                    int32_t dx1 = std::min<int32_t>(static_cast<int32_t>(dr.width), gp.dx1);
                    int32_t dy1 = std::min<int32_t>(static_cast<int32_t>(dr.height), gp.dy1);
                    if (sx1 <= sx0) { sx0 = 0; sx1 = static_cast<int32_t>(sv.width); }
                    if (sy1 <= sy0) { sy0 = 0; sy1 = static_cast<int32_t>(sv.height); }
                    if (dx1 <= dx0) { dx0 = 0; dx1 = static_cast<int32_t>(dr.width); }
                    if (dy1 <= dy0) { dy0 = 0; dy1 = static_cast<int32_t>(dr.height); }
                    const int32_t sw = sx1 - sx0, sh = sy1 - sy0;
                    const int32_t dw = dx1 - dx0, dh = dy1 - dy0;
                    if (sw > 0 && sh > 0 && dw > 0 && dh > 0) {
                        VkImageMemoryBarrier pre[2]{};
                        pre[0].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                        pre[0].srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                                               VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT;
                        pre[0].dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
                        pre[0].oldLayout = sv.layout;
                        pre[0].newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
                        pre[0].image = sv.image;
                        pre[0].subresourceRange = sv.FullRange();
                        pre[1].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                        pre[1].srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                                               VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
                        pre[1].dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                        pre[1].oldLayout = dr.layout;
                        pre[1].newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                        pre[1].image = dr.image;
                        pre[1].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
                        ctx_->CmdPipelineBarrier(primary_cb_, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                                 VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 2, pre);
                        const bool can_copy = (sw == dw && sh == dh && sv.format == dr.vk_fmt && ctx_->CmdCopyImage != nullptr);
                        if (can_copy) {
                            VkImageCopy ic{};
                            ic.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, is_3d ? 0u : vol_layer, 1};
                            ic.srcOffset = {sx0, sy0, is_3d ? static_cast<int32_t>(vol_layer) : 0};
                            ic.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                            ic.dstOffset = {dx0, dy0, 0};
                            ic.extent = {static_cast<uint32_t>(sw), static_cast<uint32_t>(sh), 1u};
                            ctx_->CmdCopyImage(primary_cb_, sv.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                               dr.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &ic);
                        } else if (ctx_->CmdBlitImage != nullptr) {
                            VkImageBlit ib{};
                            ib.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, is_3d ? 0u : vol_layer, 1};
                            ib.srcOffsets[0] = {sx0, sy0, is_3d ? static_cast<int32_t>(vol_layer) : 0};
                            ib.srcOffsets[1] = {sx1, sy1, (is_3d ? static_cast<int32_t>(vol_layer) : 0) + 1};
                            ib.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                            ib.dstOffsets[0] = {dx0, dy0, 0};
                            ib.dstOffsets[1] = {dx1, dy1, 1};
                            ctx_->CmdBlitImage(primary_cb_, sv.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                               dr.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &ib,
                                               gp.filter_linear ? VK_FILTER_LINEAR : VK_FILTER_NEAREST);
                        }
                        bool dst_rb_from_dr = false;
                        if (gp.kind == GpuCopyKind::Fermi2DBlit && gp.dst_linear != 0u && can_copy) {
                            (void)EnqueueImageReadback(sv.image, sv.layout, sv.FullRange(), sv.format,
                                                         vol_layer, is_3d, sx0, sy0,
                                                         static_cast<uint32_t>(sw), static_cast<uint32_t>(sh),
                                                         gp.dst_va, gp.SignedDstPitch(), dx0, dy0,
                                                         /*already_transfer_src=*/true);
                        } else if (gp.kind == GpuCopyKind::Fermi2DBlit && gp.dst_linear != 0u && !can_copy &&
                                   ctx_->CmdBlitImage != nullptr) {
                            VkImageMemoryBarrier to_src{};
                            to_src.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                            to_src.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                            to_src.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
                            to_src.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                            to_src.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
                            to_src.image = dr.image;
                            to_src.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
                            ctx_->CmdPipelineBarrier(primary_cb_, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                                     VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &to_src);
                            dst_rb_from_dr = true;
                            (void)EnqueueImageReadback(dr.image, dr.layout, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
                                                         dr.vk_fmt, 0u, false, dx0, dy0,
                                                         static_cast<uint32_t>(dw), static_cast<uint32_t>(dh),
                                                         gp.dst_va, gp.SignedDstPitch(), dx0, dy0,
                                                         /*already_transfer_src=*/true);
                        }
                        VkImageMemoryBarrier post[2]{};
                        post[0].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                        post[0].srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
                        post[0].dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
                        post[0].oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
                        post[0].newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                        post[0].image = sv.image;
                        post[0].subresourceRange = sv.FullRange();
                        post[1].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                        post[1].srcAccessMask = dst_rb_from_dr
                                                    ? (VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT)
                                                    : VK_ACCESS_TRANSFER_WRITE_BIT;
                        post[1].dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_READ_BIT |
                                                VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
                        post[1].oldLayout = dst_rb_from_dr
                                                ? VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL
                                                : VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                        post[1].newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                        post[1].image = dr.image;
                        post[1].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
                        ctx_->CmdPipelineBarrier(primary_cb_, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                                 VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, nullptr, 0, nullptr, 2, post);
                        sv.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                        dr.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                        dr.used_this_frame = true;
                        dr.MarkRendered(gpu_submit_seq_ + 1ull);
                        ++gpu_copies_exec_frame;
                        continue;
                    }
                } else if (gp.kind == GpuCopyKind::Fermi2DBlit && gp.dst_linear != 0u) {
                    const int32_t sx0 = std::max<int32_t>(0, gp.sx0);
                    const int32_t sy0 = std::max<int32_t>(0, gp.sy0);
                    const int32_t sx1 = std::min<int32_t>(static_cast<int32_t>(sv.width), gp.sx1);
                    const int32_t sy1 = std::min<int32_t>(static_cast<int32_t>(sv.height), gp.sy1);
                    const int32_t dx0 = std::max<int32_t>(0, gp.dx0);
                    const int32_t dy0 = std::max<int32_t>(0, gp.dy0);
                    const int32_t sw = sx1 - sx0, sh = sy1 - sy0;
                    const int32_t dw = gp.dx1 - gp.dx0, dh = gp.dy1 - gp.dy0;
                    const bool fmt_ok = (dfmt_hint == VK_FORMAT_UNDEFINED) ||
                                        RtVkFmtCompatible(sv.format, false, dfmt_hint);
                    if (sw > 0 && sh > 0 && sw == dw && sh == dh && fmt_ok) {
                        if (EnqueueImageReadback(sv.image, sv.layout, sv.FullRange(), sv.format,
                                                   vol_layer, is_3d, sx0, sy0,
                                                   static_cast<uint32_t>(sw), static_cast<uint32_t>(sh),
                                                   gp.dst_va, gp.SignedDstPitch(), dx0, dy0,
                                                   /*already_transfer_src=*/false)) {
                            ++gpu_copies_exec_frame;
                            continue;
                        }
                    }
                }
            }
        }

        if (gp.kind == GpuCopyKind::DmaBufferCopy && ctx_->CmdCopyBuffer != nullptr && gp.copy_bytes > 0u) {
            size_t soff = 0, doff = 0;
            uint32_t scap = 0, dcap = 0;
            const bool src_gpu = find_copy_ssbo(gp.src_va, gp.copy_bytes, &soff, &scap);
            if (src_gpu) {
                int32_t dst_sei = -1;
                bool dst_gpu = find_copy_ssbo(gp.dst_va, gp.copy_bytes, &doff, &dcap, &dst_sei);
                bool dst_newly_zeroed = false;
                bool dst_was_promoted = false;
                if (!dst_gpu) {
                    FlushDeferredPrevDrain();
                    RefreshAllGwRanges();
                    // Also check non-gpu_written SSBO entries and promote them (only if non-overlapping
                    // with existing GW ranges so split-brain overlapping GW entries are never created).
                    for (size_t sei = 0; sei < ssbo_entries_.size(); ++sei) {
                        auto& se = ssbo_entries_[sei];
                        if (gp.dst_va >= se.guest_va && gp.dst_va + gp.copy_bytes <= se.guest_va + se.size &&
                            se.host_va[0] != 0) {
                            if (!se.gpu_written) {
                                if (OverlapsAllGwRanges(se.guest_va, se.size)) continue;
                                if (se.active_slot != 0u && se.host_va[1] != 0) {
                                    std::memcpy(ssbo_pool_.MappedBase() + se.host_off[0],
                                                ssbo_pool_.MappedBase() + se.host_off[1], se.size);
                                    ssbo_pool_.FlushCpuRange(se.host_off[0], se.size);
                                    se.active_slot = 0u;
                                }
                                se.gpu_written = true;
                                se.in_active_ro = false;
                                se.last_gpu_write_frame = static_cast<uint32_t>(gpu_submit_seq_ + 1ull);
                                se.block_hashes.clear();
                                if (se.UsesLargeShadow()) {
                                    se.EnsureLargeShadowPage(0u, ssbo_pool_.MappedBase() + se.host_off[0]);
                                    if (se.large_shadow) {
                                        se.large_shadow->InitPageHashes(
                                            ssbo_pool_.MappedBase() + se.host_off[0], se.size);
                                    }
                                }
                                gpu_written_ssbo_indices_.push_back(static_cast<uint32_t>(sei));
                                MarkGpuWrittenDirty();
                                dst_was_promoted = true;
                            }
                            doff = se.host_off[0] + static_cast<size_t>(gp.dst_va - se.guest_va);
                            dcap = se.size;
                            dst_sei = static_cast<int32_t>(sei);
                            dst_gpu = true;
                            break;
                        }
                    }
                    if (!dst_gpu && gp.dst_va >= 0x100000ull && gp.copy_bytes <= 32u * 1024u * 1024u &&
                        !OverlapsAllGwRanges(gp.dst_va, gp.copy_bytes) &&
                        (ssbo_entries_.size() - free_ssbo_entry_slots_.size()) * 2u < kSsboCacheBuckets) {
                        void* dcpu = nullptr;
                        uint64_t dhva = 0;
                        size_t doff_alloc = 0;
                        uint32_t dpsz = 0;
                        const uint32_t cf32 = static_cast<uint32_t>(gpu_submit_seq_ + 1ull);
                        if (AllocSsboSlice(gp.copy_bytes, cf32, &dcpu, &dhva, &doff_alloc, &dpsz)) {
                            std::memset(dcpu, 0, gp.copy_bytes);
                            PersistentSsboEntry ne{};
                            ne.guest_va = gp.dst_va;
                            ne.host_va[0] = dhva;
                            ne.host_off[0] = doff_alloc;
                            ne.size = gp.copy_bytes;
                            ne.pool_sz = dpsz;
                            ne.last_used_frame = cf32;
                            ne.last_gpu_write_frame = cf32;
                            ne.gpu_written = true;
                            MarkGpuWrittenDirty();
                            const uint32_t new_sei = AllocSsboEntrySlot(std::move(ne));
                            uint64_t hh = (gp.dst_va >> 4) * 0x9e3779b97f4a7c15ull;
                            hh ^= hh >> 33;
                            size_t sl = static_cast<size_t>(hh) & (kSsboCacheBuckets - 1u);
                            while (ssbo_hash_[sl] >= 0) sl = (sl + 1u) & (kSsboCacheBuckets - 1u);
                            ssbo_hash_[sl] = static_cast<int32_t>(new_sei);
                            gpu_written_ssbo_indices_.push_back(new_sei);
                            doff = ssbo_entries_[new_sei].host_off[0];
                            dcap = gp.copy_bytes;
                            dst_sei = static_cast<int32_t>(new_sei);
                            dst_gpu = true;
                            dst_newly_zeroed = true;
                        }
                    }
                }
                if (dst_gpu && dst_sei >= 0 && static_cast<size_t>(dst_sei) < ssbo_entries_.size()) {
                    ssbo_entries_[static_cast<size_t>(dst_sei)].last_gpu_write_frame =
                        static_cast<uint32_t>(gpu_submit_seq_ + 1ull);
                    begin_buf_transfer(soff, soff + gp.copy_bytes, doff, doff + gp.copy_bytes, true);
                    VkBufferCopy bc{soff, doff, gp.copy_bytes};
                    ctx_->CmdCopyBuffer(primary_cb_, ssbo_pool_.Handle(), ssbo_pool_.Handle(), 1, &bc);
                    // Schedule GPU->CPU readback for DmaBufferCopy destinations (up to 2 MiB).
                    // Force unconditional DMA readback whenever the destination was freshly allocated,
                    // promoted from RO, dormant past PreSyncActiveGpuWrittenSsbos's 16-frame window,
                    // or touched by Guest CPU since the previous drain (so Copy Engine overwrites
                    // stale/recycled guest RAM even when GPU writes equal prior shadow values like 0),
                    // while preserving the GPU 128-bit block-hash skip fast path for clean active targets.
                    if (gp.copy_bytes >= 4u && gp.copy_bytes <= 2097152u) {
                        deferred_dma_copy_rbs.push_back(
                            {dst_sei, gp.dst_va, gp.copy_bytes, dst_newly_zeroed, dst_was_promoted});
                    }
                    ++gpu_copies_exec_frame;
                }
            } else if (!pending_cpu_dma_copies_.empty()) {
                bool did_cpu_dma = false;
                for (const auto& pc : pending_cpu_dma_copies_) {
                    if (pc.copy_idx != cur_copy_idx || pc.copy_bytes == 0u) continue;
                    begin_buf_transfer(0ull, 0ull, pc.dst_ssbo_off, pc.dst_ssbo_off + pc.copy_bytes, false);
                    did_cpu_dma = true;
                    VkBufferCopy bc{pc.src_vtx_off, pc.dst_ssbo_off, pc.copy_bytes};
                    ctx_->CmdCopyBuffer(primary_cb_, vtx_ring_.Handle(), ssbo_pool_.Handle(), 1, &bc);
                }
                if (did_cpu_dma) {
                    ++gpu_copies_exec_frame;
                }
            }
        }
    }
    flush_buf_batch();
    return did_global_bar;
}

bool ParallelRecorder::EmitFrameFills(FrameCopyState& copies, uint32_t pass_limit,
                                      uint32_t cs_limit) {
    auto& next_ptr_fill_idx = copies.next_ptr_fill_idx;
    if (next_ptr_fill_idx >= ptr_list_fills_.size() || ctx_->CmdCopyBuffer == nullptr) return false;
    const auto batch_ready = [&](const PtrListFillBatch& b) {
        return b.pass_index < pass_limit || (b.pass_index == pass_limit && b.before_cs_index <= cs_limit);
    };
    if (!batch_ready(ptr_list_fills_[next_ptr_fill_idx])) return false;
    VkBufferMemoryBarrier pre_pf[2]{
        {VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER, nullptr,
         VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
             VK_ACCESS_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_INDEX_READ_BIT |
             VK_ACCESS_TRANSFER_WRITE_BIT,
         VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
         VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
         ssbo_pool_.Handle(), 0u, VK_WHOLE_SIZE},
        {VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER, nullptr,
         VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
         VK_ACCESS_TRANSFER_READ_BIT,
         VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
         vtx_ring_.Handle(), 0u, VK_WHOLE_SIZE},
    };
    const uint32_t pre_pf_cnt = (vtx_ring_.Handle() != VK_NULL_HANDLE) ? 2u : 1u;
    ctx_->CmdPipelineBarrier(primary_cb_,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT |
                                 VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_TRANSFER_BIT, 0,
                             0, nullptr, pre_pf_cnt, pre_pf, 0, nullptr);
    bool did_fill = false;
    while (next_ptr_fill_idx < ptr_list_fills_.size() && batch_ready(ptr_list_fills_[next_ptr_fill_idx])) {
        const auto& batch = ptr_list_fills_[next_ptr_fill_idx++];
        if (batch.region_count > 0u) {
            const VkBuffer src_buf = batch.src_in_ssbo ? ssbo_pool_.Handle() : vtx_ring_.Handle();
            ctx_->CmdCopyBuffer(primary_cb_, src_buf, ssbo_pool_.Handle(),
                                batch.region_count,
                                ptr_list_copy_regions_.data() + batch.first_region);
            did_fill = true;
        }
    }
    if (did_fill) {
        const VkBufferMemoryBarrier pf_mb{
            VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER, nullptr,
            VK_ACCESS_TRANSFER_WRITE_BIT,
            VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                VK_ACCESS_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_INDEX_READ_BIT |
                VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT | VK_ACCESS_UNIFORM_READ_BIT |
                VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
            VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
            ssbo_pool_.Handle(), 0u, VK_WHOLE_SIZE};
        ctx_->CmdPipelineBarrier(primary_cb_, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT |
                                     VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT, 0,
                                 0, nullptr, 1, &pf_mb, 0, nullptr);
    }
    return did_fill;
}

} // namespace mariachii::gpu
