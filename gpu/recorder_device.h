// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include "gpu/recorder_contracts.h"
#include "gpu/recorder_worker.h"
#include "gpu/ubo_ring.h"
#include "gpu/debug_server.h"
#include "gpu/vk_context.h"
#include "gpu/attachment.hpp"
#include <atomic>
#include <memory>

namespace mariachii::gpu::recorder {

class DeviceResources {
protected:
#ifdef MARIACHII_HOST_BUILD
    size_t replay_staging_bytes = 0;
    bool replay_compare_targets = false;
    bool replay_mesh_reserve = false;
    // Optional host presenter. The pixels are borrowed only for the duration of the call.
    using HostPresent = void (*)(void*, const uint32_t*, VkFormat);
    HostPresent host_present = nullptr;
    void* host_present_context = nullptr;
    struct DepthWindow {
        uint32_t pass = UINT32_MAX, first = 0, step = 0, count = 0;
        bool color = false;
        bool Contains(uint32_t p, uint32_t done) const {
            return p == pass && done >= first && step && (done - first) % step == 0 &&
                   (done - first) / step < count;
        }
    } replay_depth;
    struct TestInlineResolve {
        uint32_t pass_index = UINT32_MAX;
        VkImageView resolve_view = VK_NULL_HANDLE;
        VkResolveModeFlagBits resolve_mode = VK_RESOLVE_MODE_NONE;
        VkAttachmentStoreOp store_op_override = VK_ATTACHMENT_STORE_OP_MAX_ENUM;
    } test_inline_resolve_;
    uint32_t last_frame_render_splits_ = 0u;
#endif

    Worker::BufCacheEntry primary_buf_cache_[Worker::kBufCacheSize]{};

    enum class WorkerJobKind : uint32_t {
        RecordPasses = 0,
        CopyCbufsAndRefreshSsbos = 1,
        ResolveTextures = 2,
        CustomFor = 3,
        SnapshotConstants = 4,
        BgRefreshSsbos = 5,
    };

    struct VolumeTarget {
        int slot = -1;
        uint32_t layer = 0, mip = 0;
        bool layered = false;
    };

    VkContext* ctx_ = nullptr;
    VkImage rt_image_ = VK_NULL_HANDLE;
    VkDeviceMemory rt_mem_ = VK_NULL_HANDLE;
    VkImageView rt_view_ = VK_NULL_HANDLE;
    bool rt_initialized_layout_ = false;
    VkImage depth_image_ = VK_NULL_HANDLE;
    VkDeviceMemory depth_mem_ = VK_NULL_HANDLE;
    VkImageView depth_view_ = VK_NULL_HANDLE;
    uint32_t depth_width_ = 0;
    uint32_t depth_height_ = 0;
    bool depth_initialized_layout_ = false;

    VkDescriptorSetLayout desc_layout_ = VK_NULL_HANDLE;
    VkPipelineLayout pipe_layout_ = VK_NULL_HANDLE;
    VkPipeline pipeline_ = VK_NULL_HANDLE;
    VkPipeline color_only_pipeline_ = VK_NULL_HANDLE;
    size_t desc_set_size_ = 0;
    size_t desc_binding0_off_ = 0;
    size_t desc_stride_ = 64;
    size_t desc_align_ = 64;
    // Per-draw packed byte offset inside the current frame's half of desc_buf_ (UINT32_MAX if full).
    std::vector<uint32_t> draw_desc_off_;
    size_t draw_desc_bytes_ = 0;
    // Work skipped because the frame's half of desc_buf_ was full.
    // Counted by the recording threads, reported and reset in BeginFrameSlot.
    std::atomic<uint32_t> desc_skip_draws_{0};
    std::atomic<uint32_t> desc_skip_computes_{0};
    std::atomic<uint32_t> desc_skip_mesh_{0};
    uint32_t desc_skip_frames_ = 0;

    DeviceBumpBuffer ubo_ring_{};
    DeviceBumpBuffer vtx_ring_{};
    DeviceBumpBuffer desc_buf_{};
    DeviceBumpBuffer readback_buf_{};
#if !defined(MARIACHII_PUBLIC_BUILD)
    uint32_t native_id_ = 0;
    uint32_t native_written_ = 0;
    std::unique_ptr<DeviceBumpBuffer> native_buf_;
    std::shared_ptr<DebugControlState::NativeBurst> native_burst_;
#endif
    DeviceBumpBuffer ssbo_pool_{};
    DeviceBumpBuffer mesh_arena_{};
    size_t task_arena_peak_bytes_ = 0;
    size_t task_arena_window_peak_bytes_ = 0;
    uint32_t task_arena_window_frames_ = 0;
    bool seen_any_mesh_draw_ = false;
    DeviceBumpBuffer mesh_counter_{};
    static constexpr size_t kMeshCountersPerSlot = 256;
    static constexpr size_t kMeshIndFeedbackMax = 2048;
    static constexpr size_t kMeshIndFeedbackBytes = kMeshIndFeedbackMax * sizeof(uint32_t);
    struct MeshIndFeedbackKey {
        uint64_t indirect_gpu_va = 0;
        bool is_task = false;
    };
    std::vector<MeshIndFeedbackKey> mesh_ind_fb_keys_[kFramesInFlight];
    std::atomic<size_t> static_vtx_bank_size_{0};
    std::atomic<size_t> static_vtx_bank_used_[2]{{0}, {0}};
    VkDescriptorSetLayout mesh_ind_prep_dlayout_ = VK_NULL_HANDLE;
    VkPipelineLayout mesh_ind_prep_layout_ = VK_NULL_HANDLE;
    VkPipeline mesh_ind_prep_pipe_ = VK_NULL_HANDLE;
    VkDeviceSize mesh_ind_prep_off_[2]{};
    VkDeviceSize mesh_ind_prep_desc_size_ = 64;
    VkDescriptorSetLayout mesh_dist_atomic_dlayout_ = VK_NULL_HANDLE;
    VkPipelineLayout mesh_dist_atomic_layout_ = VK_NULL_HANDLE;
    VkPipeline mesh_dist_atomic_pipe_ = VK_NULL_HANDLE;
    VkDeviceSize mesh_dist_atomic_off_[4]{};
    VkDeviceSize mesh_dist_atomic_desc_size_ = 128;

    struct MeshDrawAlloc {
        uint64_t out_off = UINT64_MAX;
        uint64_t out_sz = 0;
        uint64_t payload_off = UINT64_MAX;
        uint64_t payload_sz = 0;
        uint64_t offsets_off = UINT64_MAX;
        uint64_t offsets_sz = 0;
        uint64_t args_off = UINT64_MAX;
        uint32_t groups = 0;
        bool is_indirect = false;
    };
    std::vector<MeshDrawAlloc> mesh_allocs_;

    static constexpr uint32_t kMeshPrepJobsCap = 16384u;
    static constexpr uint32_t kMeshDistJobsCap = 16384u;
    struct MeshPrepJob {
        uint64_t in_va;
        uint64_t out_va;
        uint64_t fb_va;
        uint32_t max_groups;
        uint32_t verts_per_group;
    };
    struct MeshDistJob {
        uint64_t payload_va;
        uint64_t offsets_va;
        uint64_t args_va;
        uint64_t counter_va;
        uint32_t tasks_flags;
        uint32_t payload_words;
        uint32_t capacity_words;
        uint32_t block_words;
        uint32_t vertices_per_group;
        uint32_t max_groups;
        uint32_t pad0;
        uint32_t pad1;
    };
    struct MeshBatchPushConsts {
        uint64_t jobs_va;
        uint32_t count;
        uint32_t pad;
    };
    static_assert(sizeof(MeshPrepJob) == 32 && sizeof(MeshDistJob) == 64 && sizeof(MeshBatchPushConsts) == 16);
    static constexpr size_t kMeshPrepJobsBase = 0u;
    static constexpr size_t kMeshDistJobsBase = static_cast<size_t>(kMeshPrepJobsCap) * sizeof(MeshPrepJob);
    static constexpr size_t kMeshBatchSlotBytes =
        kMeshDistJobsBase + static_cast<size_t>(kMeshDistJobsCap) * sizeof(MeshDistJob);
    DeviceBumpBuffer mesh_batch_buf_{};
    VkPipelineLayout mesh_batch_layout_ = VK_NULL_HANDLE;
    VkPipeline mesh_ind_prep_batch_pipe_ = VK_NULL_HANDLE;
    VkPipeline mesh_dist_batch_pipe_ = VK_NULL_HANDLE;
    uint32_t mesh_prep_cursor_ = 0u;
    uint32_t mesh_dist_cursor_ = 0u;

    static constexpr size_t kMeshArenaBytes = 256ull * 1024 * 1024; // demand-sparse virtual cap (0 extra DM unless used)
    static constexpr size_t kIndClampSlotBytes = 2ull * 1024 * 1024;
    static constexpr size_t kIndClampJobsBase = 64u;
    static constexpr size_t kIndClampOutBase = 524288u;
    static constexpr uint32_t kMaxIndClampCmds = 32760u;
    struct IndClampJob {
        uint64_t src_va;
        uint32_t dst_word_off;
        uint32_t index_capacity;
    };
    struct IndClampPushConsts {
        uint64_t jobs_va;
        uint64_t out_va;
        uint64_t state_va;
        uint32_t job_count;
        uint32_t limit_x, limit_y, limit_z;
    };
    static_assert(sizeof(IndClampJob) == 16 && sizeof(IndClampPushConsts) == 40);
    static_assert(kIndClampJobsBase + kMaxIndClampCmds * sizeof(IndClampJob) <= kIndClampOutBase);
    static_assert(kIndClampOutBase + kMaxIndClampCmds * 32u <= kIndClampSlotBytes);
    DeviceBumpBuffer ind_clamp_buf_{};
    VkPipelineLayout ind_clamp_layout_ = VK_NULL_HANDLE;
    VkPipeline ind_clamp_pipe_ = VK_NULL_HANDLE;
    struct PassScanFlags {
        uint32_t color_write_mask_or = 0u;
        bool tests_depth = false;
        bool any_draw_writes_depth = false;
        bool has_equal_depth_cmp = false;
        bool tests_stencil = false;
        bool writes_stencil = false;
        bool wrote_ssbo = false;
        bool wrote_xfb = false;
    };
    std::vector<PassScanFlags> pass_scan_flags_;
    std::vector<VkBufferCopy> ssbo_patch_copy_regions_;
    std::vector<uint32_t> ind_draw_off_;
    std::vector<uint32_t> pass_ind_job_first_;
    std::vector<uint32_t> pass_ind_job_count_;
    uint32_t ind_clamp_cursor_ = 0;
    uint32_t ind_clamp_frames_ = 0;
    uint32_t last_ind_clamped_count_ = 0;
};

} // namespace mariachii::gpu::recorder
