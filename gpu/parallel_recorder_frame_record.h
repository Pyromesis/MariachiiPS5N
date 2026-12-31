// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include "gpu/parallel_recorder_frame_internal.h"

namespace mariachii::gpu {

// The primary recorder borrows this state until the last interleaved dispatch.
// All backing storage and worker guards stay in RenderFrameParallel.
struct ParallelRecorder::FrameRecordState {
    template <size_t Capacity>
    struct DirtyList {
        uint16_t list[Capacity]{};
        uint32_t count = 0u;
        uint8_t contains[Capacity]{};

        void Mark(uint32_t slot) {
            if (slot < Capacity && !contains[slot]) {
                contains[slot] = 1u;
                list[count++] = static_cast<uint16_t>(slot);
            }
        }
    };

    struct DepthList : DirtyList<kMaxDepthSlots> {
        ParallelRecorder& recorder;
        uint64_t cur_depth_rf;

        void MarkWritten(uint32_t slot) {
            if (slot < kMaxDepthSlots) {
                recorder.depth_pool_[slot].last_render_frame = cur_depth_rf;
                Mark(slot);
            }
        }
    };

    DirtyList<kMaxRtSlots>& rt;
    DirtyList<kMaxVolSlots>& vol;
    DepthList& depth;
    FrameCopyState& copies;

    struct Inputs {
        const std::vector<PassBatch>& passes;
        const std::vector<DrawPacket>& draws;
        bool present_wsi;
        const std::vector<DrawResources>* draw_res;
        const std::vector<ComputeDispatchPacket>* computes;
    } inputs;

    struct Profiling {
        bool do_gpu_prof;
        std::vector<GpuProfSpan>& gpu_prof_spans;
        uint32_t& gpu_prof_next_q;
    } profiling;

    struct Capture {
        uint32_t live_shot_scale;
        uint64_t live_pass_image_va;
        int32_t live_pass_image_nth;
        bool image_center;
        bool image_compute;
        int32_t& pass_image_seen;
#ifdef MARIACHII_HOST_BUILD
        bool compare_targets;
#else
        static constexpr bool compare_targets = false;
#endif
        size_t& all_img_cursor;
        uint32_t (&pass_image_hdr)[4];
        bool do_full_scan;
        bool do_file_shot;
        std::vector<FullScanRec>& full_scans;
        uint32_t& scan_buf_cursor;
        uint32_t scan_buf_limit;
        std::vector<PassCropRec>& pass_crops;
    } capture;

    struct Readback {
        bool want_mid_cpu_rb;
        bool& mid_cpu_rb_emitted;
        bool& occ_copied_at_mid_rb;
        bool mid_rb_include_occ;
        uint32_t mid_cpu_rb_cut_cs;
        uint32_t mid_cpu_rb_cut_pass;
#ifndef MARIACHII_PUBLIC_BUILD
        uint32_t sim_gpu_scale_pct;
        bool sim_frame_has_gpu_work;
        uint32_t& sim_pre_copies_emitted;
        uint32_t& sim_total_copies_planned;
#endif
    } readback;

    struct Descriptors {
        size_t desc_half_cap_c;
        size_t desc_slot_off_c;
        size_t& dyn_desc_cursor;
        size_t p_ubo_dsz;
        size_t p_ssbo_dsz;
        bool p_use_inline_ubo;
        uint32_t p_inline_ubo_w3;
        bool p_use_inline_ssbo;
        uint32_t p_inline_ssbo_w3;
        bool use_pbuf_cache;
    } descriptors;

    struct Dispatch {
        size_t& next_compute_idx;
        bool& gfx_shader_write_pending_for_cs;
        uint32_t& cs_bars_emitted;
        uint32_t& cs_bars_total;
        uint32_t& cs_bars_tracked;
    } dispatch;

    struct Mesh {
        size_t counter_stride;
        size_t counter_slot_base;
        size_t ind_fb_slot_off;
    } mesh;
};

// A history texture can be sampled before the first pass that populates it.
// Recycled backing has no defined pixels. Use the same initial value as a
// first attachment load, or the existing opaque default for compute.
inline void ParallelRecorder::InitializeFrameRt(RtSlot& rt, bool opaque) {
    if (!ctx_->CmdClearColorImage) return;
    VkImageMemoryBarrier clear{};
    clear.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    clear.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    clear.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    clear.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    clear.image = rt.image;
    clear.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    ctx_->CmdPipelineBarrier(primary_cb_, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                             VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &clear);
    VkClearColorValue value{};
    if (opaque && !tegra::IsIntegerVkFormat(rt.vk_fmt)) value.float32[3] = 1.0f;
    ctx_->CmdClearColorImage(primary_cb_, rt.image, clear.newLayout, &value, 1, &clear.subresourceRange);
    rt.layout = clear.newLayout;
}

} // namespace mariachii::gpu
