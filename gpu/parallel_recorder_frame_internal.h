// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include "gpu/parallel_recorder_internal.h"

#include <cstdint>
#include <vector>
#include <immintrin.h>
#ifdef MARIACHII_HOST_BUILD
#include <unistd.h>
#else
extern "C" int sceKernelUsleep(uint32_t);
#endif

namespace mariachii::gpu {

inline void FrameSpinOrBackoff(uint32_t& spins, uint32_t spin_limit = 16384u) noexcept {
    if (spins < spin_limit) {
        _mm_pause();
        ++spins;
    } else if (spins < spin_limit * 8u) {
        sched_yield();
        ++spins;
    } else {
#ifdef MARIACHII_HOST_BUILD
        usleep(50);
#else
        sceKernelUsleep(50);
#endif
    }
}


struct GpuProfSpan {
    uint8_t kind = 0; // 0=CS, 1=MESH_EMUL, 2=GFX_PASS
    uint16_t idx = 0;
    uint16_t q0 = 0;
    uint16_t q1 = 0;
    uint32_t draws = 0;
    uint32_t w = 0;
    uint32_t h = 0;
    uint64_t code_va = 0;
    uint32_t g0 = 0;
    uint32_t g1 = 0;
    uint32_t g2 = 0;
};

struct DeferredDmaCopyRb {
    int32_t dst_sei = -1;
    uint64_t dst_va = 0ull;
    uint32_t copy_bytes = 0u;
    bool dst_newly_zeroed = false;
    bool dst_was_promoted = false;
};

// Non-owning cursors into this frame's ordered command stream. Only the
// primary recorder advances them, including after the final graphics pass.
struct ParallelRecorder::FrameCopyState {
    const std::vector<GpuCopyPacket>* gpu_copies;
    const std::vector<uint8_t>* inline_copy_data;
    bool do_full_scan;
    size_t& next_gpu_copy_idx;
    uint32_t& gpu_copies_exec_frame;
    std::vector<DeferredDmaCopyRb>& deferred_dma_copy_rbs;
    size_t& next_cb_splice_idx;
    size_t next_ptr_fill_idx = 0u;
};

struct FullScanRec {
    bool is_compute = false;
    uint32_t index = 0;       // pass index or compute index
    uint32_t sub_idx = 0;     // RT index or binding index
    uint64_t surface_va = 0;
    uint64_t shader0_va = 0;  // vs or cs
    uint64_t shader1_va = 0;  // fs
    VkFormat fmt = VK_FORMAT_UNDEFINED;
    uint32_t w = 0, h = 0, d = 1;
    uint32_t buf_off = 0;
    uint32_t n_samples = 0;
    int32_t pool_slot = -1;
    uint64_t vk_img = 0;
};

struct PassCropRec {
    uint32_t pass_idx;
    uint64_t surface_va;
    VkFormat fmt;
    uint32_t buf_off;
    uint32_t w;
    uint32_t h;
};

struct PassPixelProbe {
    uint32_t pass_idx = 0;
    uint32_t z_slice = 0;
    uint64_t rt_va = 0;
    uint32_t w = 0;
    uint32_t h = 0;
    uint32_t buf_off = 0;
    bool is_vol = false;
};

// Stack-only snapshot of image layouts captured before recording so an aborted
// swapchain acquire can roll back pool layouts without heap allocation.
struct FrameLayoutSnapshot {
    const VkImageLayout* rt_layouts = nullptr;
    const bool* rt_ever = nullptr;
    uint32_t rt_cnt = 0;
    const VkImageLayout* vol_layouts = nullptr;
    uint32_t vol_cnt = 0;
    const VkImageLayout* depth_layouts = nullptr;
    const bool* depth_init = nullptr;
    const uint8_t* depth_ever = nullptr;
    uint32_t depth_cnt = 0;
};

// Stack-only context passed by reference from RenderFrameParallel to
// FinalizeAndSubmitFrame (zero heap allocation, zero behavior change).
struct FrameSubmitState {
    const std::vector<PassBatch>& passes;
    const std::vector<DrawPacket>& draws;
    platform::VideoOut* present_out;
    bool present_wsi;
    const std::vector<DrawResources>* draw_res;
    const std::vector<ComputeDispatchPacket>* computes;
    const std::vector<GpuCopyPacket>* gpu_copies;
    const std::vector<uint8_t>* inline_copy_data;
    FrameTimings& out;
    uint32_t num_passes;
    uint32_t& s_shot_seq;
    uint32_t shot_request;
    uint32_t live_shot_scale;
    bool live_pass_dump;
    int32_t live_pass_draws;
    uint64_t live_cs_info_va;
    uint64_t live_pass_image_va;
    uint32_t (&pass_image_hdr)[4];
    bool do_gpu_prof;
    std::vector<GpuProfSpan>& gpu_prof_spans;
    uint32_t& gpu_prof_next_q;
    bool do_full_scan;
    bool& pass_dump_delivered;
    bool& do_file_shot;
    bool menu_step;
    bool& offscreen_present;
    bool use_wsi;
    bool blit_wsi_early;
    uint32_t& swap_idx;
    const FrameLayoutSnapshot* layout_snap;
    uint64_t t0;
    uint32_t rec_bg_workers;
    uint64_t frame_seq;
    uint64_t primary_begin_ns;
    bool& mid_cpu_rb_emitted;
    bool& occ_copied_at_mid_rb;
    VkImage& target_image;
    VkImageView& target_view;
    bool do_pixel_verify;
    uint64_t t_wjoin;
    bool blit_wsi;
    uint32_t gpu_copies_exec_frame;
    std::vector<DeferredDmaCopyRb>& deferred_dma_copy_rbs;
    std::vector<FullScanRec>& full_scans;
    std::vector<PassCropRec>& pass_crops;
    size_t desc_slot_off_c;
    size_t dyn_desc_cursor;
    uint32_t cs_bars_emitted;
    uint32_t cs_bars_total;
    uint32_t cs_bars_tracked;
    std::vector<PassPixelProbe>& pass_probes;
    bool sync_wait;
    int early_swap_slot;
    int early_swap_vol_slot;
};

} // namespace mariachii::gpu
