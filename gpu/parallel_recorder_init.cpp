// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "platform/ps5/flip_observer.h"
#include "kernel/deadline_sched.h"
#include "kernel/frame_timeline.h"
#include "kernel/cpu_trace.h"
#include "platform/hot_config.h"
#include "platform/hot_loader.h"
#include "gpu/parallel_recorder_internal.h"
#include "gpu/geometry_plan.h"
#include "platform/sigaltstack_guard.h"
#include "gpu/compile_order.h"
#include "platform/memory_account.h"
#include "shader/spirv_cache.h"
#include "shader/vulkan_float_controls.h"
#include "gpu/indirect_governor_spv.h"
#include "gpu/mesh_batch_spv.h"
#include "gpu/mesh_dist_atomic_spv.h"
#include "gpu/ssbo_block_hash_spv.h"
#include "gpu/test_shaders.h"
#include "platform/ps5/log.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <unistd.h>
#ifndef MARIACHII_HOST_BUILD
#include <ps5platform/heap.h>
extern "C" int scePthreadSetaffinity(pthread_t thread, uint64_t mask);
extern "C" int scePthreadSetprio(pthread_t thread, int prio);
#endif

namespace mariachii::gpu {

bool ParallelRecorder::Init(VkContext* ctx, uint64_t program_id) {
    if (initialized_) {
        return true;
    }
    static std::atomic<uint32_t> s_rec_session_gen{0};
    session_gen_ = s_rec_session_gen.fetch_add(1u, std::memory_order_acq_rel) + 1u;
    ctx_ = ctx;
    rt_format_ = ctx_->has_swapchain ? ctx_->swapchain_format : VK_FORMAT_R8G8B8A8_UNORM;
    wsi_frames_presented_ = 0;
    accepted_presents_.store(0, std::memory_order_relaxed);
    SetMenuStep(false);
    gpu_submit_seq_ = 0;
    completed_submit_serial_ = 0;
    sparse_trim_pressure_ = false;
#ifndef MARIACHII_PUBLIC_BUILD
    sparse_pressure_band_ = 0;
#endif
    for (auto& e : primary_buf_cache_) e = {};

    if (!CreateRenderTarget() || !CreateDepthTarget() || !CreatePipeline()) {
        Shutdown();
        return false;
    }
    const bool is_radv = (ctx_->props.vendorID == 0x1002u);
    const uint32_t host_sg =
        (ctx_->has_subgroup_size_control && (ctx_->subgroup_size_stages & VK_SHADER_STAGE_COMPUTE_BIT) != 0u)
            ? 32u
            : ((ctx_->props.vendorID == 0x10DEu) ? 32u : 64u);
    shader::SetHostShaderProfile(host_sg, is_radv,
                                 ctx_->has_subgroup_size_control ? ctx_->subgroup_size_stages : 0u,
                                 ctx_->has_cooperative_hmma_16x8x16,
                                 ctx_->has_cooperative_hmma_16x16x16,
                                 ctx_->has_maximal_reconvergence,
                                 ctx_->props.limits.maxComputeSharedMemorySize);
    shader::SetHostFloatControls(shader::FloatControlsFor(ctx_->vk12_props));
    pipe_cache_.Init(ctx_, pipe_layout_, rt_format_, program_id);
    pipe_cache_.SetBindlessHeapLayouts(empty_set_dsl_, bindless_heap_dsl_);
    sw2_pipes_.Reset();

    // Preserve the full static and dynamic vertex banks. Back touched ranges on demand
    // and retain them for the session so cached offsets always remain resident.
    // Leave one additional 2 MiB page per slot for deferred constants after Stage 1.
    size_t staging_bytes = 128ull << 20;
    size_t readback_bytes = kPassImageBytes + 4ull * 1024 * 1024;
#ifdef MARIACHII_HOST_BUILD
    if (replay_staging_bytes > staging_bytes) staging_bytes = replay_staging_bytes;
    if (replay_compare_targets) readback_bytes += 512ull << 20;
#endif
    // Inline writes and pointer-list updates copy from these rings into SSBOs.
    // Use demand-sparse backing on PS5 RADV so oversized peak rings only commit
    // 2 MiB chunks actually touched and trim idle chunks back to Direct Memory.
    if (!ubo_ring_.Init(ctx_, 288ull * 1024 * 1024,
                        VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                            VK_BUFFER_USAGE_UNIFORM_TEXEL_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_TEXEL_BUFFER_BIT |
                            VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                        /*demand_sparse=*/true) ||
        !vtx_ring_.Init(ctx_, 512ull * 1024 * 1024,
                        VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT |
                            VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT, /*demand_sparse=*/true) ||
        !desc_buf_.Init(ctx_,
#ifdef MARIACHII_HOST_BUILD
                        48ull * 1024 * 1024,
#else
                        (ctx_->has_sparse_buffer ? 128ull : 48ull) * 1024 * 1024,
#endif
                        VK_BUFFER_USAGE_RESOURCE_DESCRIPTOR_BUFFER_BIT_EXT |
                            VK_BUFFER_USAGE_SAMPLER_DESCRIPTOR_BUFFER_BIT_EXT, /*demand_sparse=*/true) ||
        !readback_buf_.Init(ctx_, readback_bytes,
                            VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT) ||
        !ssbo_pool_.Init(ctx_,
#ifdef MARIACHII_HOST_BUILD
                         ([this]() -> size_t {
                             if (const char* env = std::getenv("MARIACHII_SSBO_POOL_MIB")) {
                                 const unsigned long m = std::strtoul(env, nullptr, 10);
                                 if (m >= 256ul && m <= 1536ul) return static_cast<size_t>(m) * 1024 * 1024;
                             }
                             return (!ctx_->shared_dm && ctx_->has_sparse_buffer ? 1024ull : 448ull) * 1024 * 1024;
                         })(),
#else
                         (ctx_->has_sparse_buffer ? 1024ull : 448ull) * 1024 * 1024,
#endif
                         VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT |
                             VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                             VK_BUFFER_USAGE_UNIFORM_TEXEL_BUFFER_BIT |
                             VK_BUFFER_USAGE_STORAGE_TEXEL_BUFFER_BIT |
                             VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT |
                             VK_BUFFER_USAGE_INDEX_BUFFER_BIT |
                             VK_BUFFER_USAGE_VERTEX_BUFFER_BIT |
                             (ctx_->has_transform_feedback
                                  ? static_cast<VkBufferUsageFlags>(VK_BUFFER_USAGE_TRANSFORM_FEEDBACK_BUFFER_BIT_EXT)
                                  : 0u), /*demand_sparse=*/true) ||
        !mesh_counter_.Init(ctx_, MeshCounterSlotBytes() * kFramesInFlight,
                            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT) ||
        !copy_readback_.Init(ctx_, static_cast<size_t>(kCopyReadbackSlotBytes) * kFramesInFlight,
                             VK_BUFFER_USAGE_TRANSFER_DST_BIT) ||
        !occ_readback_buf_.Init(ctx_, static_cast<size_t>(kOccReadbackSlotBytes) * kFramesInFlight,
                                VK_BUFFER_USAGE_TRANSFER_DST_BIT) ||
        !ind_clamp_buf_.Init(ctx_, kIndClampSlotBytes * kFramesInFlight,
                             VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT |
                                 VK_BUFFER_USAGE_TRANSFER_DST_BIT) ||
        !tex_cache_.Init(ctx_, staging_bytes)) {
        Shutdown();
        return false;
    }
    ssbo_hash_buf_.Init(ctx_, kSsboHashSlotBytes * kFramesInFlight,
                        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT);
    mesh_batch_buf_.Init(ctx_, kMeshBatchSlotBytes * kFramesInFlight,
                         VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    for (uint32_t f = 0; f < kFramesInFlight; ++f) {
        ssbo_hash_meta_[f].clear();
        ssbo_hash_job_count_[f] = 0u;
        slot_cpu_rb_first_cs_[f] = UINT32_MAX;
        slot_cpu_rb_last_cs_[f] = 0u;
    }
    // Keep all UBO slices' DefaultUboVa() base 256 B zero headers permanently resident & flushed.
    const size_t ubo_slice = UboSliceSize();
    for (uint32_t k = 0; k < kUboSlots; ++k) {
        const size_t base = static_cast<size_t>(k) * ubo_slice;
        if (ubo_ring_.EnsureRangeCommitted(base, 256u) && ubo_ring_.MappedBase() != nullptr) {
            std::memset(ubo_ring_.MappedBase() + base, 0, 256u);
            ubo_ring_.FlushCpuRangeNoFence(base, 256u);
        }
    }
    ubo_ring_.FlushCpuFence();
    ssbo_alloc_.Init(ssbo_pool_.Capacity());
    retired_ssbo_slices_.clear();
    free_ssbo_entry_slots_.clear();
    ssbo_relocs_.clear();
    tex_cache_.SetParallelFor(
        [](uint32_t count, void (*fn)(uint32_t, uint32_t, uint32_t, void*), void* u, void* pctx) {
            static_cast<ParallelRecorder*>(pctx)->RunParallelFor(count, fn, u);
        },
        this);
    ssbo_entries_.clear();
    ssbo_entries_.reserve(2048);
    ro_ssbo_indices_.clear();
    large_ro_ssbo_indices_.clear();
    gpu_written_ssbo_indices_.clear();
    all_gw_ranges_.clear();
    all_gw_ranges_dirty_ = true;
    bda_gw_base_spans_.clear();
    bda_gw_base_dirty_ = true;
    bda_gw_base_pool_ep_ = 0u;
    bda_gw_base_gen_ = 0ull;
    bda_gw_base_count_ = 0u;
    all_ro_ranges_.clear();
    all_ro_ranges_dirty_ = true;
    active_xfb_ranges_.clear();
    any_xfb_ssbo_ = false;
    deferred_prev_drain_slot_ = UINT32_MAX;
    deferred_prev_drain_cb_ = nullptr;
    deferred_prev_drain_user_ = nullptr;
    deferred_prev_fence_wait_ns_ = 0ull;
    deferred_prev_drain_rb_ns_ = 0ull;
    last_resolve_fence_wait_ns_ = 0ull;
    defer_patch_shadow_commit_ = false;
    ssbo_hash_.assign(kSsboCacheBuckets, -1);
    sw2_compute_pipes_.clear();
    sw2_compute_pipe_hash_.assign(kSw2ComputePipeHashBuckets, -1);
    shader_code_stamps_.clear();
    shader_cpu_spans_.clear();
    shader_gva_spans_.clear();
    shader_exact_gva_spans_.clear();
    shader_gva_min_ = UINT64_MAX;
    shader_gva_max_ = 0ull;
    last_verified_shader_tlb_epoch_ = UINT64_MAX;
    shader_range_dirty_ = false;
    shader_cache_inval_requested_ = false;
    draw_bound_arena_.reserve(262144u); // 4 MiB flat arena up-front (avoids late flex RAM reallocs!)
    draw_bound_off_.reserve(32768u);
    draw_bound_cnt_.reserve(32768u);
    vol_pool_active_ = 0;

    // Double-buffered primary command pools, CBs, query pools, fences, and semaphores
    VkCommandPoolCreateInfo pci{};
    pci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    pci.queueFamilyIndex = ctx_->graphics_queue_family;
    pci.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;

    VkQueryPoolCreateInfo qpci{};
    qpci.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
    qpci.queryType = VK_QUERY_TYPE_TIMESTAMP;
    qpci.queryCount = kGpuProfileQueries;

    VkQueryPoolCreateInfo occ_qpci{};
    occ_qpci.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
    occ_qpci.queryType = VK_QUERY_TYPE_OCCLUSION;
    occ_qpci.queryCount = kMaxOccQueries;

    VkFenceCreateInfo fci{};
    fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;

    VkSemaphoreCreateInfo smci{};
    smci.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;

    for (uint32_t f = 0; f < kFramesInFlight; ++f) {
        if (ctx_->CreateCommandPool(ctx_->device, &pci, nullptr, &primary_pools_[f]) != VK_SUCCESS ||
            ctx_->CreateCommandPool(ctx_->device, &pci, nullptr, &upload_pools_[f]) != VK_SUCCESS) {
            Shutdown();
            return false;
        }
        VkCommandBufferAllocateInfo cbai{};
        cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        cbai.commandPool = primary_pools_[f];
        cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cbai.commandBufferCount = 1;
        VkCommandBufferAllocateInfo ucbai = cbai;
        ucbai.commandPool = upload_pools_[f];
        if (ctx_->AllocateCommandBuffers(ctx_->device, &cbai, &primary_cbs_[f]) != VK_SUCCESS ||
            ctx_->AllocateCommandBuffers(ctx_->device, &ucbai, &upload_cbs_[f]) != VK_SUCCESS ||
            ctx_->CreateQueryPool(ctx_->device, &qpci, nullptr, &query_pools_[f]) != VK_SUCCESS ||
            ctx_->CreateQueryPool(ctx_->device, &occ_qpci, nullptr, &occ_query_pools_[f]) != VK_SUCCESS ||
            ctx_->CreateFence(ctx_->device, &fci, nullptr, &fences_[f]) != VK_SUCCESS ||
            ctx_->CreateSemaphore(ctx_->device, &smci, nullptr, &img_avail_sems_[f]) != VK_SUCCESS) {
            Shutdown();
            return false;
        }
        fence_submitted_[f] = false;
        fence_submit_serial_[f] = 0;
        fence_submit_gen_[f].store(0ull, std::memory_order_relaxed);
        guest_writes_armed_[f] = false;
        cpu_rb_event_armed_[f].store(false, std::memory_order_relaxed);
        slot_has_mid_frame_cpu_rb_[f].store(false, std::memory_order_relaxed);
        slot_occ_ready_at_mid_rb_[f].store(false, std::memory_order_relaxed);
        slot_occ_direct_pool_[f] = false;
        slot_gpu_busy_ns_[f].store(0ull, std::memory_order_relaxed);
        slot_game_gpu_busy_ns_[f].store(0ull, std::memory_order_relaxed);
    }
    feedback_osc_cs_cnt_ = 0u;
    ResetPassiveOverlapState();
    for (uint32_t f = 0; f < kFramesInFlight; ++f) {
        if (ctx_->CreateEvent && ctx_->DestroyEvent && ctx_->GetEventStatus &&
            ctx_->ResetEvent && ctx_->CmdSetEvent) {
            const VkEventCreateInfo info{VK_STRUCTURE_TYPE_EVENT_CREATE_INFO, nullptr, 0};
            if (ctx_->CreateEvent(ctx_->device, &info, nullptr, &guest_writes_event_[f]) != VK_SUCCESS)
                guest_writes_event_[f] = VK_NULL_HANDLE; // Ordinary fence path remains valid.
            if (ctx_->CreateEvent(ctx_->device, &info, nullptr, &cpu_rb_event_[f]) != VK_SUCCESS)
                cpu_rb_event_[f] = VK_NULL_HANDLE;
        }
    }
    for (uint32_t s = 0; s < kMaxSwapImages; ++s) {
        if (ctx_->CreateSemaphore(ctx_->device, &smci, nullptr, &render_done_sems_[s]) != VK_SUCCESS) {
            Shutdown();
            return false;
        }
    }
    cur_slot_ = 0;
    last_gpu_busy_ms_ = 0.0;
    last_known_gpu_busy_ns_.store(0ull, std::memory_order_relaxed);
    last_known_game_gpu_busy_ns_.store(0ull, std::memory_order_relaxed);
    primary_pool_ = primary_pools_[0];
    primary_cb_ = primary_cbs_[0];
    upload_pool_ = upload_pools_[0];
    upload_cb_ = upload_cbs_[0];
    query_pool_ = query_pools_[0];
    occ_query_pool_ = occ_query_pools_[0];
    fence_ = fences_[0];
    img_avail_sem_ = img_avail_sems_[0];
    render_done_sem_ = render_done_sems_[0];

    // Upload a 4x4 white fallback texture once so Switch 2 shader sampler bindings are always valid
    {
        if (ctx_->TryBeginOneShot(primary_pool_, primary_cb_) != VK_SUCCESS) {
            Shutdown();
            return false;
        }
        uint8_t white_tex[64 * 8]{};
        std::memset(white_tex, 0xFF, sizeof(white_tex));
        fallback_tex_ = tex_cache_.UploadBlockLinearRgba8(primary_cb_, 0xFFFF0000ull, white_tex, 4, 4, 1);
        uint8_t fog_tex[64 * 8]{};
        for (size_t i = 3; i < sizeof(fog_tex); i += 4) fog_tex[i] = 0xFFu; // {0, 0, 0, 1.0}
        neutral_fog_tex_ = tex_cache_.UploadBlockLinearRgba8(primary_cb_, 0xFFFF0001ull, fog_tex, 4, 4, 1);
        uint8_t chroma_tex[64 * 8]{};
        for (size_t i = 0; i < sizeof(chroma_tex); i += 4) {
            chroma_tex[i + 0] = 0x80u;
            chroma_tex[i + 1] = 0x80u;
            chroma_tex[i + 2] = 0x80u;
            chroma_tex[i + 3] = 0xFFu; // {0.5, 0.5, 0.5, 1.0}: achromatic in YCoCg & flat normal in BC5
        }
        neutral_chroma_tex_ = tex_cache_.UploadBlockLinearRgba8(primary_cb_, 0xFFFF0002ull, chroma_tex, 4, 4, 1);
        const bool views_ready = tex_cache_.Ensure2dArrayView(fallback_tex_) &&
                                 tex_cache_.Ensure2dArrayView(neutral_fog_tex_) &&
                                 tex_cache_.Ensure2dArrayView(neutral_chroma_tex_);
        auto init_typed_dummy = [&](VkImageType itype, VkImageCreateFlags flags, uint32_t layers,
                                    VkImageViewType vtype, VkImage* out_img, VkDeviceMemory* out_mem,
                                    VkImageView* out_view) -> bool {
            VkImageCreateInfo ici{};
            ici.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
            ici.flags = flags;
            ici.imageType = itype;
            ici.format = VK_FORMAT_R8G8B8A8_UNORM;
            ici.extent = {1u, 1u, 1u};
            ici.mipLevels = 1u;
            ici.arrayLayers = layers;
            ici.samples = VK_SAMPLE_COUNT_1_BIT;
            ici.tiling = VK_IMAGE_TILING_OPTIMAL;
            ici.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
            ici.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
            ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            if (ctx_->CreateImage(ctx_->device, &ici, nullptr, out_img) != VK_SUCCESS) return false;
            VkMemoryRequirements req{};
            ctx_->GetImageMemoryRequirements(ctx_->device, *out_img, &req);
            const uint32_t mt = ctx_->FindMemoryType(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
            if (mt == UINT32_MAX) return false;
            VkMemoryAllocateInfo mai{};
            mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
            mai.allocationSize = req.size;
            mai.memoryTypeIndex = mt;
            if (ctx_->AllocateMemory(ctx_->device, &mai, nullptr, out_mem) != VK_SUCCESS ||
                ctx_->BindImageMemory(ctx_->device, *out_img, *out_mem, 0u) != VK_SUCCESS) {
                return false;
            }
            VkImageViewCreateInfo ivci{};
            ivci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
            ivci.image = *out_img;
            ivci.viewType = vtype;
            ivci.format = VK_FORMAT_R8G8B8A8_UNORM;
            ivci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, layers};
            if (ctx_->CreateImageView(ctx_->device, &ivci, nullptr, out_view) != VK_SUCCESS) return false;
            VkImageMemoryBarrier b0{};
            b0.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
            b0.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            b0.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            b0.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            b0.image = *out_img;
            b0.subresourceRange = ivci.subresourceRange;
            ctx_->CmdPipelineBarrier(primary_cb_, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                     0, 0, nullptr, 0, nullptr, 1, &b0);
            if (ctx_->CmdClearColorImage) {
                VkClearColorValue cv{};
                cv.float32[3] = 1.0f;
                ctx_->CmdClearColorImage(primary_cb_, *out_img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &cv, 1,
                                         &ivci.subresourceRange);
            }
            VkImageMemoryBarrier b1{};
            b1.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
            b1.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            b1.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
            b1.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            b1.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            b1.image = *out_img;
            b1.subresourceRange = ivci.subresourceRange;
            ctx_->CmdPipelineBarrier(primary_cb_, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                     VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_VERTEX_SHADER_BIT |
                                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                     0, 0, nullptr, 0, nullptr, 1, &b1);
            return true;
        };
        bool typed_dummies_ready =
            init_typed_dummy(VK_IMAGE_TYPE_1D, 0u, 1u, VK_IMAGE_VIEW_TYPE_1D,
                             &dummy_1d_img_, &dummy_1d_mem_, &dummy_1d_view_) &&
            init_typed_dummy(VK_IMAGE_TYPE_2D, VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT, 6u, VK_IMAGE_VIEW_TYPE_CUBE,
                             &bindless_dummy_cube_img_, &bindless_dummy_cube_mem_, &bindless_dummy_cube_view_) &&
            init_typed_dummy(VK_IMAGE_TYPE_3D, 0u, 1u, VK_IMAGE_VIEW_TYPE_3D,
                             &bindless_dummy_3d_img_, &bindless_dummy_3d_mem_, &bindless_dummy_3d_view_);
        if (typed_dummies_ready) {
            VkImageViewCreateInfo iv1a{};
            iv1a.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
            iv1a.image = dummy_1d_img_;
            iv1a.viewType = VK_IMAGE_VIEW_TYPE_1D_ARRAY;
            iv1a.format = VK_FORMAT_R8G8B8A8_UNORM;
            iv1a.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u};
            VkImageViewCreateInfo ivca{};
            ivca.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
            ivca.image = bindless_dummy_cube_img_;
            ivca.viewType = VK_IMAGE_VIEW_TYPE_CUBE_ARRAY;
            ivca.format = VK_FORMAT_R8G8B8A8_UNORM;
            ivca.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 6u};
            typed_dummies_ready =
                (ctx_->CreateImageView(ctx_->device, &iv1a, nullptr, &dummy_1d_array_view_) == VK_SUCCESS) &&
                (ctx_->CreateImageView(ctx_->device, &ivca, nullptr, &bindless_dummy_cube_array_view_) == VK_SUCCESS);
        }
        if (ctx_->EndCommandBuffer(primary_cb_) != VK_SUCCESS || !views_ready || !typed_dummies_ready) {
            Shutdown();
            return false;
        }
        ctx_->ResetFence(fence_);
        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &primary_cb_;
        ctx_->LockQueue();
        const VkResult init_qr = ctx_->QueueSubmit(ctx_->graphics_queue, 1, &si, fence_);
        ctx_->UnlockQueue();
        if (init_qr != VK_SUCCESS) {
            Shutdown();
            return false;
        }
        ctx_->WaitFence(fence_, "rec_init");
    }

    // GPU-indirect mesh draw argument prep compute shader (converts {count, first} ->
    // VkDispatchIndirectCommand {min(count, max_g), 1, 1} + VkDrawIndirectCommand {g*vpg, 1, 0, 0})
    if (ctx_->CreateComputePipelines != nullptr && ctx_->GetDescriptorSetLayoutBindingOffsetEXT != nullptr) {
        static constexpr uint32_t kMeshIndPrepSpv[] = {
            0x07230203u, 0x00010500u, 0x0008000bu, 0x00000038u, 0x00000000u, 0x00020011u, 0x00000001u, 0x0006000bu,
            0x00000001u, 0x4c534c47u, 0x6474732eu, 0x3035342eu, 0x00000000u, 0x0003000eu, 0x00000000u, 0x00000001u,
            0x0008000fu, 0x00000005u, 0x00000004u, 0x6e69616du, 0x00000000u, 0x0000000cu, 0x00000016u, 0x0000001eu,
            0x00060010u, 0x00000004u, 0x00000011u, 0x00000001u, 0x00000001u, 0x00000001u, 0x00030003u, 0x00000002u,
            0x000001c2u, 0x00040005u, 0x00000004u, 0x6e69616du, 0x00000000u, 0x00030005u, 0x00000008u, 0x00746e63u,
            0x00040005u, 0x0000000au, 0x72416e49u, 0x00007367u, 0x00060006u, 0x0000000au, 0x00000000u, 0x775f6e69u,
            0x7364726fu, 0x00000000u, 0x00030005u, 0x0000000cu, 0x00000000u, 0x00030005u, 0x00000012u, 0x00000067u,
            0x00030005u, 0x00000014u, 0x00004350u, 0x00060006u, 0x00000014u, 0x00000000u, 0x5f78616du, 0x756f7267u,
            0x00007370u, 0x00070006u, 0x00000014u, 0x00000001u, 0x74726576u, 0x65705f73u, 0x72675f72u, 0x0070756fu,
            0x00030005u, 0x00000016u, 0x00000000u, 0x00040005u, 0x0000001cu, 0x4174754fu, 0x00736772u, 0x00060006u,
            0x0000001cu, 0x00000000u, 0x5f74756fu, 0x64726f77u, 0x00000073u, 0x00030005u, 0x0000001eu, 0x00000000u,
            0x00040047u, 0x00000009u, 0x00000006u, 0x00000004u, 0x00030047u, 0x0000000au, 0x00000002u, 0x00040048u,
            0x0000000au, 0x00000000u, 0x00000018u, 0x00050048u, 0x0000000au, 0x00000000u, 0x00000023u, 0x00000000u,
            0x00030047u, 0x0000000cu, 0x00000018u, 0x00040047u, 0x0000000cu, 0x00000021u, 0x00000000u, 0x00040047u,
            0x0000000cu, 0x00000022u, 0x00000000u, 0x00030047u, 0x00000014u, 0x00000002u, 0x00050048u, 0x00000014u,
            0x00000000u, 0x00000023u, 0x00000000u, 0x00050048u, 0x00000014u, 0x00000001u, 0x00000023u, 0x00000004u,
            0x00040047u, 0x0000001bu, 0x00000006u, 0x00000004u, 0x00030047u, 0x0000001cu, 0x00000002u, 0x00040048u,
            0x0000001cu, 0x00000000u, 0x00000019u, 0x00050048u, 0x0000001cu, 0x00000000u, 0x00000023u, 0x00000000u,
            0x00030047u, 0x0000001eu, 0x00000019u, 0x00040047u, 0x0000001eu, 0x00000021u, 0x00000001u, 0x00040047u,
            0x0000001eu, 0x00000022u, 0x00000000u, 0x00040047u, 0x00000037u, 0x0000000bu, 0x00000019u, 0x00020013u,
            0x00000002u, 0x00030021u, 0x00000003u, 0x00000002u, 0x00040015u, 0x00000006u, 0x00000020u, 0x00000000u,
            0x00040020u, 0x00000007u, 0x00000007u, 0x00000006u, 0x0003001du, 0x00000009u, 0x00000006u, 0x0003001eu,
            0x0000000au, 0x00000009u, 0x00040020u, 0x0000000bu, 0x0000000cu, 0x0000000au, 0x0004003bu, 0x0000000bu,
            0x0000000cu, 0x0000000cu, 0x00040015u, 0x0000000du, 0x00000020u, 0x00000001u, 0x0004002bu, 0x0000000du,
            0x0000000eu, 0x00000000u, 0x00040020u, 0x0000000fu, 0x0000000cu, 0x00000006u, 0x0004001eu, 0x00000014u,
            0x00000006u, 0x00000006u, 0x00040020u, 0x00000015u, 0x00000009u, 0x00000014u, 0x0004003bu, 0x00000015u,
            0x00000016u, 0x00000009u, 0x00040020u, 0x00000017u, 0x00000009u, 0x00000006u, 0x0003001du, 0x0000001bu,
            0x00000006u, 0x0003001eu, 0x0000001cu, 0x0000001bu, 0x00040020u, 0x0000001du, 0x0000000cu, 0x0000001cu,
            0x0004003bu, 0x0000001du, 0x0000001eu, 0x0000000cu, 0x0004002bu, 0x0000000du, 0x00000021u, 0x00000001u,
            0x0004002bu, 0x00000006u, 0x00000022u, 0x00000001u, 0x0004002bu, 0x0000000du, 0x00000024u, 0x00000002u,
            0x0004002bu, 0x0000000du, 0x00000026u, 0x00000003u, 0x0004002bu, 0x0000000du, 0x00000029u, 0x00000004u,
            0x0004002bu, 0x0000000du, 0x0000002fu, 0x00000005u, 0x0004002bu, 0x0000000du, 0x00000031u, 0x00000006u,
            0x0004002bu, 0x00000006u, 0x00000032u, 0x00000000u, 0x0004002bu, 0x0000000du, 0x00000034u, 0x00000007u,
            0x00040017u, 0x00000036u, 0x00000006u, 0x00000003u, 0x0006002cu, 0x00000036u, 0x00000037u, 0x00000022u,
            0x00000022u, 0x00000022u, 0x00050036u, 0x00000002u, 0x00000004u, 0x00000000u, 0x00000003u, 0x000200f8u,
            0x00000005u, 0x0004003bu, 0x00000007u, 0x00000008u, 0x00000007u, 0x0004003bu, 0x00000007u, 0x00000012u,
            0x00000007u, 0x00060041u, 0x0000000fu, 0x00000010u, 0x0000000cu, 0x0000000eu, 0x0000000eu, 0x0004003du,
            0x00000006u, 0x00000011u, 0x00000010u, 0x0003003eu, 0x00000008u, 0x00000011u, 0x0004003du, 0x00000006u,
            0x00000013u, 0x00000008u, 0x00050041u, 0x00000017u, 0x00000018u, 0x00000016u, 0x0000000eu, 0x0004003du,
            0x00000006u, 0x00000019u, 0x00000018u, 0x0007000cu, 0x00000006u, 0x0000001au, 0x00000001u, 0x00000026u,
            0x00000013u, 0x00000019u, 0x0003003eu, 0x00000012u, 0x0000001au, 0x0004003du, 0x00000006u, 0x0000001fu,
            0x00000012u, 0x00060041u, 0x0000000fu, 0x00000020u, 0x0000001eu, 0x0000000eu, 0x0000000eu, 0x0003003eu,
            0x00000020u, 0x0000001fu, 0x00060041u, 0x0000000fu, 0x00000023u, 0x0000001eu, 0x0000000eu, 0x00000021u,
            0x0003003eu, 0x00000023u, 0x00000022u, 0x00060041u, 0x0000000fu, 0x00000025u, 0x0000001eu, 0x0000000eu,
            0x00000024u, 0x0003003eu, 0x00000025u, 0x00000022u, 0x0004003du, 0x00000006u, 0x00000027u, 0x00000008u,
            0x00060041u, 0x0000000fu, 0x00000028u, 0x0000001eu, 0x0000000eu, 0x00000026u, 0x0003003eu, 0x00000028u,
            0x00000027u, 0x0004003du, 0x00000006u, 0x0000002au, 0x00000012u, 0x00050041u, 0x00000017u, 0x0000002bu,
            0x00000016u, 0x00000021u, 0x0004003du, 0x00000006u, 0x0000002cu, 0x0000002bu, 0x00050084u, 0x00000006u,
            0x0000002du, 0x0000002au, 0x0000002cu, 0x00060041u, 0x0000000fu, 0x0000002eu, 0x0000001eu, 0x0000000eu,
            0x00000029u, 0x0003003eu, 0x0000002eu, 0x0000002du, 0x00060041u, 0x0000000fu, 0x00000030u, 0x0000001eu,
            0x0000000eu, 0x0000002fu, 0x0003003eu, 0x00000030u, 0x00000022u, 0x00060041u, 0x0000000fu, 0x00000033u,
            0x0000001eu, 0x0000000eu, 0x00000031u, 0x0003003eu, 0x00000033u, 0x00000032u, 0x00060041u, 0x0000000fu,
            0x00000035u, 0x0000001eu, 0x0000000eu, 0x00000034u, 0x0003003eu, 0x00000035u, 0x00000032u, 0x000100fdu,
            0x00010038u,
        };
        VkDescriptorSetLayoutBinding b[2]{};
        b[0] = {0u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        b[1] = {1u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        VkDescriptorSetLayoutCreateInfo dci{};
        dci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        dci.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT;
        dci.bindingCount = 2u;
        dci.pBindings = b;
        if (ctx_->CreateDescriptorSetLayout(ctx_->device, &dci, nullptr, &mesh_ind_prep_dlayout_) == VK_SUCCESS) {
            ctx_->GetDescriptorSetLayoutBindingOffsetEXT(ctx_->device, mesh_ind_prep_dlayout_, 0u, &mesh_ind_prep_off_[0]);
            ctx_->GetDescriptorSetLayoutBindingOffsetEXT(ctx_->device, mesh_ind_prep_dlayout_, 1u, &mesh_ind_prep_off_[1]);
            VkDeviceSize prep_sz = 0;
            if (ctx_->GetDescriptorSetLayoutSizeEXT) {
                ctx_->GetDescriptorSetLayoutSizeEXT(ctx_->device, mesh_ind_prep_dlayout_, &prep_sz);
            }
            const VkDeviceSize ssbo_sz = (ctx_->desc_buf_props.storageBufferDescriptorSize > 16u)
                                             ? ctx_->desc_buf_props.storageBufferDescriptorSize
                                             : 16u;
            const VkDeviceSize min_prep = mesh_ind_prep_off_[1] + ssbo_sz;
            mesh_ind_prep_desc_size_ = (prep_sz > min_prep) ? prep_sz : min_prep;
            VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0u, 8u};
            VkPipelineLayoutCreateInfo lci{};
            lci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
            lci.setLayoutCount = 1u;
            lci.pSetLayouts = &mesh_ind_prep_dlayout_;
            lci.pushConstantRangeCount = 1u;
            lci.pPushConstantRanges = &pcr;
            if (ctx_->CreatePipelineLayout(ctx_->device, &lci, nullptr, &mesh_ind_prep_layout_) == VK_SUCCESS) {
                VkShaderModuleCreateInfo smci{};
                smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
                smci.codeSize = sizeof(kMeshIndPrepSpv);
                smci.pCode = kMeshIndPrepSpv;
                VkShaderModule sm = VK_NULL_HANDLE;
                if (ctx_->CreateShaderModule(ctx_->device, &smci, nullptr, &sm) == VK_SUCCESS) {
                    VkComputePipelineCreateInfo cpci{};
                    cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
                    cpci.flags = VK_PIPELINE_CREATE_DESCRIPTOR_BUFFER_BIT_EXT;
                    cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
                    cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
                    cpci.stage.module = sm;
                    cpci.stage.pName = "main";
                    cpci.layout = mesh_ind_prep_layout_;
                    (void)ctx_->CreateComputePipelines(ctx_->device, VK_NULL_HANDLE, 1u, &cpci, nullptr, &mesh_ind_prep_pipe_);
                    ctx_->DestroyShaderModule(ctx_->device, sm, nullptr);
                }
            }
        }
    }
    if (ctx_->CreateComputePipelines && ctx_->CreateShaderModule && ctx_->CreatePipelineLayout &&
        ctx_->CreateDescriptorSetLayout && ctx_->GetDescriptorSetLayoutBindingOffsetEXT) {
        VkDescriptorSetLayoutBinding b[4]{};
        for (uint32_t i = 0; i < 4u; ++i) {
            b[i].binding = i;
            b[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            b[i].descriptorCount = 1u;
            b[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        }
        VkDescriptorSetLayoutCreateInfo dci{};
        dci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        dci.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT;
        dci.bindingCount = 4u;
        dci.pBindings = b;
        if (ctx_->CreateDescriptorSetLayout(ctx_->device, &dci, nullptr, &mesh_dist_atomic_dlayout_) == VK_SUCCESS) {
            for (uint32_t i = 0; i < 4u; ++i) {
                ctx_->GetDescriptorSetLayoutBindingOffsetEXT(ctx_->device, mesh_dist_atomic_dlayout_, i,
                                                             &mesh_dist_atomic_off_[i]);
            }
            VkDeviceSize dist_sz = 0;
            if (ctx_->GetDescriptorSetLayoutSizeEXT) {
                ctx_->GetDescriptorSetLayoutSizeEXT(ctx_->device, mesh_dist_atomic_dlayout_, &dist_sz);
            }
            const VkDeviceSize ssbo_sz = (ctx_->desc_buf_props.storageBufferDescriptorSize > 16u)
                                             ? ctx_->desc_buf_props.storageBufferDescriptorSize
                                             : 16u;
            const VkDeviceSize min_dist = mesh_dist_atomic_off_[3] + ssbo_sz;
            mesh_dist_atomic_desc_size_ = (dist_sz > min_dist) ? dist_sz : min_dist;
            VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0u, 24u};
            VkPipelineLayoutCreateInfo lci{};
            lci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
            lci.setLayoutCount = 1u;
            lci.pSetLayouts = &mesh_dist_atomic_dlayout_;
            lci.pushConstantRangeCount = 1u;
            lci.pPushConstantRanges = &pcr;
            if (ctx_->CreatePipelineLayout(ctx_->device, &lci, nullptr, &mesh_dist_atomic_layout_) == VK_SUCCESS) {
                VkShaderModuleCreateInfo smci{};
                smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
                smci.codeSize = sizeof(kMeshDistAtomicSpv);
                smci.pCode = kMeshDistAtomicSpv;
                VkShaderModule sm = VK_NULL_HANDLE;
                if (ctx_->CreateShaderModule(ctx_->device, &smci, nullptr, &sm) == VK_SUCCESS) {
                    VkComputePipelineCreateInfo cpci{};
                    cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
                    cpci.flags = VK_PIPELINE_CREATE_DESCRIPTOR_BUFFER_BIT_EXT;
                    cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
                    cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
                    cpci.stage.module = sm;
                    cpci.stage.pName = "main";
                    cpci.layout = mesh_dist_atomic_layout_;
                    (void)ctx_->CreateComputePipelines(ctx_->device, VK_NULL_HANDLE, 1u, &cpci, nullptr, &mesh_dist_atomic_pipe_);
                    ctx_->DestroyShaderModule(ctx_->device, sm, nullptr);
                }
            }
        }
    }
    pipe_cache_.SetHasSharedMeshDistPipe(mesh_dist_atomic_pipe_ != VK_NULL_HANDLE);
    if (mesh_batch_buf_.MappedBase() != nullptr && mesh_batch_buf_.GpuBase() != 0ull &&
        ctx_->CreateComputePipelines && ctx_->CreateShaderModule && ctx_->CreatePipelineLayout &&
        ctx_->props.limits.maxPushConstantsSize >= sizeof(MeshBatchPushConsts)) {
        VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(MeshBatchPushConsts)};
        VkPipelineLayoutCreateInfo lci{};
        lci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        lci.setLayoutCount = 0u;
        lci.pSetLayouts = nullptr;
        lci.pushConstantRangeCount = 1u;
        lci.pPushConstantRanges = &pcr;
        if (ctx_->CreatePipelineLayout(ctx_->device, &lci, nullptr, &mesh_batch_layout_) == VK_SUCCESS) {
            auto make_batch_pipe = [&](const uint32_t* code, size_t bytes, VkPipeline* out_pipe) {
                VkShaderModuleCreateInfo smci{};
                smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
                smci.codeSize = bytes;
                smci.pCode = code;
                VkShaderModule sm = VK_NULL_HANDLE;
                if (ctx_->CreateShaderModule(ctx_->device, &smci, nullptr, &sm) == VK_SUCCESS) {
                    VkComputePipelineCreateInfo cpci{};
                    cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
                    cpci.flags = VK_PIPELINE_CREATE_DESCRIPTOR_BUFFER_BIT_EXT;
                    cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
                    cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
                    cpci.stage.module = sm;
                    cpci.stage.pName = "main";
                    cpci.layout = mesh_batch_layout_;
                    (void)ctx_->CreateComputePipelines(ctx_->device, VK_NULL_HANDLE, 1u, &cpci, nullptr, out_pipe);
                    ctx_->DestroyShaderModule(ctx_->device, sm, nullptr);
                }
            };
            make_batch_pipe(kMeshIndPrepBatchSpv, sizeof(kMeshIndPrepBatchSpv), &mesh_ind_prep_batch_pipe_);
            make_batch_pipe(kMeshDistBatchSpv, sizeof(kMeshDistBatchSpv), &mesh_dist_batch_pipe_);
        }
    }
    if (ctx_->CreateComputePipelines && ctx_->CreateShaderModule && ctx_->CreatePipelineLayout &&
        ctx_->props.limits.maxPushConstantsSize >= sizeof(IndClampPushConsts)) {
        VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(IndClampPushConsts)};
        VkPipelineLayoutCreateInfo lci{};
        lci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        lci.setLayoutCount = 0u;
        lci.pSetLayouts = nullptr;
        lci.pushConstantRangeCount = 1u;
        lci.pPushConstantRanges = &pcr;
        if (ctx_->CreatePipelineLayout(ctx_->device, &lci, nullptr, &ind_clamp_layout_) == VK_SUCCESS) {
            VkShaderModuleCreateInfo smci{};
            smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
            smci.codeSize = sizeof(kIndClampSpv);
            smci.pCode = kIndClampSpv;
            VkShaderModule sm = VK_NULL_HANDLE;
            if (ctx_->CreateShaderModule(ctx_->device, &smci, nullptr, &sm) == VK_SUCCESS) {
                VkComputePipelineCreateInfo cpci{};
                cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
                cpci.flags = VK_PIPELINE_CREATE_DESCRIPTOR_BUFFER_BIT_EXT;
                cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
                cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
                cpci.stage.module = sm;
                cpci.stage.pName = "main";
                cpci.layout = ind_clamp_layout_;
                (void)ctx_->CreateComputePipelines(ctx_->device, VK_NULL_HANDLE, 1u, &cpci, nullptr, &ind_clamp_pipe_);
                ctx_->DestroyShaderModule(ctx_->device, sm, nullptr);
            }
        }
    }
    if (ssbo_hash_buf_.MappedBase() != nullptr && ssbo_hash_buf_.GpuBase() != 0ull &&
        ctx_->CreateComputePipelines && ctx_->CreateShaderModule && ctx_->CreatePipelineLayout &&
        ctx_->props.limits.maxPushConstantsSize >= sizeof(SsboHashPushConsts)) {
        VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(SsboHashPushConsts)};
        VkPipelineLayoutCreateInfo lci{};
        lci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        lci.setLayoutCount = 0u;
        lci.pSetLayouts = nullptr;
        lci.pushConstantRangeCount = 1u;
        lci.pPushConstantRanges = &pcr;
        if (ctx_->CreatePipelineLayout(ctx_->device, &lci, nullptr, &ssbo_hash_layout_) == VK_SUCCESS) {
            VkShaderModuleCreateInfo smci{};
            smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
            smci.codeSize = sizeof(kSsboBlockHashSpv);
            smci.pCode = kSsboBlockHashSpv;
            VkShaderModule sm = VK_NULL_HANDLE;
            if (ctx_->CreateShaderModule(ctx_->device, &smci, nullptr, &sm) == VK_SUCCESS) {
                VkComputePipelineCreateInfo cpci{};
                cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
                cpci.flags = VK_PIPELINE_CREATE_DESCRIPTOR_BUFFER_BIT_EXT;
                cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
                cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
                cpci.stage.module = sm;
                cpci.stage.pName = "main";
                cpci.layout = ssbo_hash_layout_;
                (void)ctx_->CreateComputePipelines(ctx_->device, VK_NULL_HANDLE, 1u, &cpci, nullptr, &ssbo_hash_pipe_);
                ctx_->DestroyShaderModule(ctx_->device, sm, nullptr);
            }
        }
    }

    // The renderer runs worker 0 inline. Workers 1..3 are persistent.
    job_epoch_.store(0u, std::memory_order_relaxed);
    active_workers_.store(0u, std::memory_order_relaxed);
    stop_workers_.store(false, std::memory_order_relaxed);
    for (uint32_t i = 0; i < kMaxWorkers; ++i) {
        Worker& w = workers_[i];
        w.owner = this;
        w.id = i;
        for (uint32_t f = 0; f < kFramesInFlight; ++f) {
            if (ctx_->CreateCommandPool(ctx_->device, &pci, nullptr, &w.pools[f]) != VK_SUCCESS) {
                Shutdown();
                return false;
            }
            VkCommandBufferAllocateInfo sec_ai{};
            sec_ai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
            sec_ai.commandPool = w.pools[f];
            sec_ai.level = VK_COMMAND_BUFFER_LEVEL_SECONDARY;
            sec_ai.commandBufferCount = kSecCbAllocBatch;
            if (ctx_->AllocateCommandBuffers(ctx_->device, &sec_ai, w.sec_cbs[f]) != VK_SUCCESS) {
                Shutdown();
                return false;
            }
            w.sec_cb_allocated[f] = kSecCbAllocBatch;
        }
        if (i == 0) {
            w.running = false;
            continue;
        }
        pthread_attr_t w_attr{};
        pthread_attr_init(&w_attr);
        pthread_attr_setstacksize(&w_attr, 8u * 1024u * 1024u);
        const int w_rc = pthread_create(&w.thread, &w_attr, WorkerEntry, &w);
        pthread_attr_destroy(&w_attr);
        if (w_rc != 0) {
            Shutdown();
            return false;
        }
#ifndef MARIACHII_HOST_BUILD
        {
            const uint64_t per_worker = sched::WorkerAffinity(i, HOT_PARAM(aff_workers_mask));
            (void)scePthreadSetaffinity(w.thread, per_worker);
            (void)scePthreadSetprio(w.thread, sched::kPrioFrameCritical);
        }
#endif
        w.running = true;
    }

    async_stop_ = false;
    async_has_completed_.store(false, std::memory_order_relaxed);
    async_sync_outstanding_ = 0;
    async_bg_outstanding_ = 0;
    async_outstanding_atomic_.store(0u, std::memory_order_relaxed);
    async_workers_running_ = false;
#ifdef MARIACHII_HOST_BUILD
    if (std::getenv("MARIACHII_TEST_ASYNC")) {
#endif
    pthread_attr_t async_attr{};
    pthread_attr_init(&async_attr);
    pthread_attr_setstacksize(&async_attr, 8u * 1024u * 1024u);
    for (uint32_t i = 0; i < kMaxAsyncCompileThreads; ++i) {
        async_thread_running_[i] = false;
        async_worker_ctx_[i] = {this, i};
        if (pthread_create(&async_threads_[i], &async_attr, AsyncCompileWorkerEntry, &async_worker_ctx_[i]) == 0) {
            async_thread_running_[i] = true;
            async_workers_running_ = true;
        }
    }
    pthread_attr_destroy(&async_attr);
#ifdef MARIACHII_HOST_BUILD
    }
#endif

    steady_3d_frames_ = 0u;
    pso_retire_epoch_ = 0u;
    bg_aco_stop_ = false;
    bg_aco_outstanding_ = 0u;
    bg_aco_outstanding_atomic_.store(0u, std::memory_order_relaxed);
    bg_aco_active_ = 0u;
    bg_aco_tier1_outstanding_ = 0u;
    bg_aco_tier1_active_ = 0u;
    sync_ir_scratch_ = shader::CreateWorkerIrScratch();
    bg_aco_workers_running_ = false;
    for (uint32_t i = 0; i < kMaxBgAcoThreads; ++i) bg_aco_thread_running_[i] = false;
#ifdef MARIACHII_HOST_BUILD
    bg_aco_enabled_ = (std::getenv("MARIACHII_TEST_BG_ACO") != nullptr);
#else
    bg_aco_enabled_ = true;
#endif
    if (bg_aco_enabled_) {
        EnsureBgAcoWorkersStarted();
    }

    initialized_ = true;
    platform::Log("gpu_rec: init OK | RT=%ux%u | desc_set=%zu B (stride=%zu B, cis=%zu ubo=%zu ssbo=%zu) | cached(u=%d v=%d s=%d d=%d) | 4 CCX-1 workers ready",
                  kRtWidth, kRtHeight, desc_set_size_, desc_stride_,
                  ctx_->desc_buf_props.combinedImageSamplerDescriptorSize,
                  ctx_->desc_buf_props.uniformBufferDescriptorSize,
                  ctx_->desc_buf_props.storageBufferDescriptorSize,
                  ubo_ring_.IsCached() ? 1 : 0, vtx_ring_.IsCached() ? 1 : 0,
                  ssbo_pool_.IsCached() ? 1 : 0, desc_buf_.IsCached() ? 1 : 0);
    return true;
}

void ParallelRecorder::BeginFrameSlot(uint32_t slot, uint32_t ubo_slot) {
    if (!initialized_) return;
    cur_ubo_slot_ = (ubo_slot == UINT32_MAX) ? (slot % kUboSlots) : (ubo_slot % kUboSlots);
    {
        const uint32_t sd = desc_skip_draws_.exchange(0, std::memory_order_relaxed);
        const uint32_t sc = desc_skip_computes_.exchange(0, std::memory_order_relaxed);
        const uint32_t sm = desc_skip_mesh_.exchange(0, std::memory_order_relaxed);
        if ((sd | sc | sm) != 0u) {
            ++desc_skip_frames_;
            // First 8 frames that hit it, then every 300th, so a long race doesn't flood the log.
            if (desc_skip_frames_ <= 8u || desc_skip_frames_ % 300u == 0u) {
                const size_t half_mib = (desc_buf_.Capacity() / kFramesInFlight) >> 20;
                platform::Log("gpu: descriptor buffer full (%zu MiB/frame): skipped %u draws, %u computes, %u mesh draws (frame #%u that hit it)",
                              half_mib, sd, sc, sm, desc_skip_frames_);
            }
        }
    }
    cur_slot_ = slot % kFramesInFlight;
    primary_pool_ = primary_pools_[cur_slot_];
    primary_cb_ = primary_cbs_[cur_slot_];
    upload_pool_ = upload_pools_[cur_slot_];
    upload_cb_ = upload_cbs_[cur_slot_];
    has_pending_upload_cb_ = false;
    query_pool_ = query_pools_[cur_slot_];
    occ_query_pool_ = occ_query_pools_[cur_slot_];
    fence_ = fences_[cur_slot_];
    img_avail_sem_ = img_avail_sems_[cur_slot_];
    render_done_sem_ = render_done_sems_[cur_slot_];
    CompleteSlotFence(cur_slot_);
    ++pso_retire_epoch_;
    pipe_cache_.AdvanceRetireEpoch(pso_retire_epoch_);
    {
        std::lock_guard<std::mutex> guard(fence_wait_mtx_[cur_slot_]);
        // Revoke the previous generation before resetting the slot event.
        fence_submit_gen_[cur_slot_].fetch_or(1ull, std::memory_order_release);
        guest_writes_armed_[cur_slot_] = false;
        cpu_rb_event_armed_[cur_slot_].store(false, std::memory_order_release);
        slot_has_mid_frame_cpu_rb_[cur_slot_].store(false, std::memory_order_release);
        slot_occ_ready_at_mid_rb_[cur_slot_].store(false, std::memory_order_release);
    slot_occ_direct_pool_[cur_slot_] = false;
        slot_gpu_busy_ns_[cur_slot_].store(0ull, std::memory_order_relaxed);
        slot_game_gpu_busy_ns_[cur_slot_].store(0ull, std::memory_order_relaxed);
    }
    if (!HasPendingSsboReadbacks(cur_slot_)) ReclaimCompletedSlotMemory(cur_slot_);
    if (ind_clamp_buf_.MappedBase() != nullptr) {
        const size_t ind_slot_base = static_cast<size_t>(cur_slot_) * kIndClampSlotBytes;
        ind_clamp_buf_.InvalidateCpuRange(ind_slot_base, 64u);
        auto* st_w = reinterpret_cast<uint32_t*>(
            ind_clamp_buf_.MappedBase() + ind_slot_base);
        const uint32_t clamped_cnt = st_w[0] + st_w[1];
        last_ind_clamped_count_ = clamped_cnt;
        if (clamped_cnt > 0u) {
            ++ind_clamp_frames_;
            if (ind_clamp_frames_ <= 8u || (ind_clamp_frames_ % 300u) == 0u) {
                platform::Log("gpu_rec: indirect argument overflow indices=%u grids=%u (affected frame #%u)",
                              st_w[0], st_w[1], ind_clamp_frames_);
            }
        }
        st_w[0] = 0u;
        st_w[1] = 0u;
    }
}

bool ParallelRecorder::EnsureMeshArena() {
    if (mesh_arena_.Handle() != VK_NULL_HANDLE) return true;
    if (!ctx_ || !ctx_->device) return false;
    if (!mesh_arena_.Init(ctx_, kMeshArenaBytes,
                          VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT |
                              VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                          /*demand_sparse=*/true, /*gpu_only=*/true)) {
        return false;
    }
    platform::Log("gpu_rec: lazily reserved %.0f MiB sparse mesh_arena",
                  static_cast<double>(kMeshArenaBytes) / (1024.0 * 1024.0));
    return true;
}

bool ParallelRecorder::GuestWritesReady(uint32_t slot, uint64_t generation) {
    if (slot >= kFramesInFlight || !generation) return false;
    std::lock_guard<std::mutex> guard(fence_wait_mtx_[slot]);
    if (SlotFenceGen(slot) != generation || !IsSlotFenceSubmitted(slot) ||
        !guest_writes_armed_[slot]) return false;
    return ctx_->GetEventStatus(ctx_->device, guest_writes_event_[slot]) == VK_EVENT_SET;
}

bool ParallelRecorder::CpuRbEventReady(uint32_t slot) const {
    const uint32_t s = slot & 1u;
    if (!initialized_ || ctx_ == nullptr || ctx_->device == VK_NULL_HANDLE ||
        ctx_->GetEventStatus == nullptr) {
        return false;
    }
    std::lock_guard<std::mutex> guard(fence_wait_mtx_[s]);
    if (cpu_rb_event_[s] == VK_NULL_HANDLE ||
        !cpu_rb_event_armed_[s].load(std::memory_order_acquire)) {
        return false;
    }
    const uint64_t g = fence_submit_gen_[s].load(std::memory_order_acquire);
    if (g == 0ull || (g & 1ull) != 0ull || !IsSlotFenceSubmitted(s)) {
        return false;
    }
    return ctx_->GetEventStatus(ctx_->device, cpu_rb_event_[s]) == VK_EVENT_SET;
}

bool ParallelRecorder::WaitMidFrameCpuRbOrFence(uint32_t slot, uint64_t max_event_wait_ns) {
    const uint32_t s = slot & 1u;
    if (CpuRbEventReady(s) || PollSlotReadbacks(s)) return true;
    if (!HasMidFrameCpuRb(s) || !cpu_rb_event_armed_[s].load(std::memory_order_acquire)) {
        CompleteSlotFence(s);
        return true;
    }
    const uint64_t t0 = platform::NowNs();
#ifdef MARIACHII_HOST_BUILD
    uint32_t spins = 0u;
#endif
    for (;;) {
        if (CpuRbEventReady(s) || PollSlotReadbacks(s)) return true;
        const uint64_t elapsed = platform::NowNs() - t0;
        if (elapsed >= max_event_wait_ns) break;
#ifdef MARIACHII_HOST_BUILD
        if (elapsed < 150'000ull && spins < 64u) {
            for (int k = 0; k < 32; ++k) __builtin_ia32_pause();
            ++spins;
        } else {
            usleep(25);
        }
#else
        // PS5 FreeBSD usleep/sceKernelUsleep quantizes to ~5.0 ms; spin/yield up to 1.5 ms
        // so normal mid-frame GPU readbacks never hit a 5 ms timer cliff.
        if (elapsed < 250'000ull) {
            for (int k = 0; k < 32; ++k) __builtin_ia32_pause();
        } else if (elapsed < 1'500'000ull) {
            sched_yield();
            for (int k = 0; k < 16; ++k) __builtin_ia32_pause();
        } else {
            usleep(25);
        }
#endif
    }
    if (CpuRbEventReady(s) || PollSlotReadbacks(s)) return true;
    CompleteSlotFence(s);
    return true;
}

bool ParallelRecorder::PollSlotReadbacks(uint32_t slot) {
    if (PollSlotFence(slot)) return true;
    return GuestWritesReady(slot, SlotFenceGen(slot));
}

bool ParallelRecorder::PollSlotFence(uint32_t s) {
    if (!initialized_ || s >= kFramesInFlight) return false;
    if (!fence_submitted_[s]) return true;
    const VkResult polled = ctx_->GetFenceStatus(ctx_->device, fences_[s]);
    if (polled == VK_NOT_READY) return false;
    if (polled != VK_SUCCESS) VkContext::StopOnGpuError("GetFenceStatus", polled);
    CompleteSlotFence(s);
    return true;
}

ParallelRecorder::SlotFenceWaitResult ParallelRecorder::WaitSlotFenceHandle(
    uint32_t s, uint64_t expected_gen, uint64_t timeout_ns) {
    if (!initialized_ || s >= kFramesInFlight || expected_gen == 0ull || (expected_gen & 1ull) != 0ull) {
        return SlotFenceWaitResult::StaleOrCompleted;
    }
    std::lock_guard<std::mutex> lk(fence_wait_mtx_[s]);
    if (fences_[s] == VK_NULL_HANDLE || ctx_ == nullptr || ctx_->device == VK_NULL_HANDLE ||
        ctx_->WaitForFences == nullptr) {
        return SlotFenceWaitResult::StaleOrCompleted;
    }
    if (fence_submit_gen_[s].load(std::memory_order_acquire) != expected_gen ||
        !__atomic_load_n(&fence_submitted_[s], __ATOMIC_ACQUIRE)) {
        return SlotFenceWaitResult::StaleOrCompleted;
    }
    if (timeout_ns == 0ull && ctx_->GetFenceStatus != nullptr) {
        const VkResult st = ctx_->GetFenceStatus(ctx_->device, fences_[s]);
        if (st == VK_SUCCESS) return SlotFenceWaitResult::Signaled;
        if (st == VK_NOT_READY) return SlotFenceWaitResult::Timeout;
        VkContext::StopOnGpuError("WaitSlotFenceHandle(GetFenceStatus)", st);
    }
    const uint64_t capped_ns = (timeout_ns < 5'000'000ull) ? timeout_ns : 5'000'000ull;
    const VkResult res = ctx_->WaitForFences(ctx_->device, 1, &fences_[s], VK_TRUE, capped_ns);
    if (res != VK_SUCCESS && res != VK_TIMEOUT) {
        VkContext::StopOnGpuError("WaitSlotFenceHandle", res);
    }
    return (res == VK_SUCCESS) ? SlotFenceWaitResult::Signaled : SlotFenceWaitResult::Timeout;
}

void ParallelRecorder::CompleteSlotFence(uint32_t s) {
    cpu_trace::Span wait(cpu_trace::Work::WaitGpu, s);
    if (!initialized_ || s >= kFramesInFlight || !__atomic_load_n(&fence_submitted_[s], __ATOMIC_ACQUIRE)) return;
    {
        platform::ScopedStallNote note(platform::StallWaitKind::VkFenceWait, s);
        char tag[96];
        std::snprintf(tag, sizeof(tag), "slot_fence s=%u seq=%llu sub=%llu", s,
                      static_cast<unsigned long long>(fence_seq_[s]),
                      static_cast<unsigned long long>(fence_submit_serial_[s]));
        ctx_->WaitFence(fences_[s], tag);
    }
    __atomic_store_n(&fence_submitted_[s], false, __ATOMIC_RELEASE);
    completed_submit_serial_ = std::max(completed_submit_serial_, fence_submit_serial_[s]);
    fence_submit_serial_[s] = 0;
    const uint64_t seq = fence_seq_[s];
    fence_seq_[s] = 0;
    timeline::Set(seq, timeline::FenceNs, platform::NowNs());
    uint64_t ts[2]{0, 0};
    if (ctx_->GetQueryPoolResults(ctx_->device, query_pools_[s], 0, 2, sizeof(ts), ts, sizeof(uint64_t),
                                  VK_QUERY_RESULT_64_BIT) == VK_SUCCESS) {
        const double busy_ns = (ts[1] > ts[0])
                                   ? static_cast<double>(ts[1] - ts[0]) * static_cast<double>(ctx_->timestamp_period_ns)
                                   : 0.0;
        const uint64_t busy_ns_u64 = static_cast<uint64_t>(busy_ns);
        last_gpu_busy_ms_ = busy_ns / 1e6;
        last_known_gpu_busy_ns_.store(busy_ns_u64, std::memory_order_relaxed);
        slot_gpu_busy_ns_[s & 1u].store(busy_ns_u64, std::memory_order_relaxed);
        last_known_game_gpu_busy_ns_.store(busy_ns_u64, std::memory_order_relaxed);
        slot_game_gpu_busy_ns_[s & 1u].store(busy_ns_u64, std::memory_order_relaxed);
        timeline::Set(seq, timeline::GpuStartTicks, ts[0]);
        timeline::Set(seq, timeline::GpuEndTicks, ts[1]);
        timeline::Set(seq, timeline::GpuBusyNs, busy_ns_u64);
#ifndef MARIACHII_PUBLIC_BUILD
        UpdateSimGpuBallastFromSlot(s, ts[0]);
#endif
    }
}

#ifndef MARIACHII_PUBLIC_BUILD
bool ParallelRecorder::EnsureSimGpuBuffer() {
    if (sim_gpu_buf_ != VK_NULL_HANDLE && sim_gpu_mem_ != VK_NULL_HANDLE) return true;
    if (!ctx_ || !ctx_->device) return false;
    VkBufferCreateInfo bci{};
    bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size = kSimGpuBufBytes;
    bci.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (ctx_->CreateBuffer(ctx_->device, &bci, nullptr, &sim_gpu_buf_) != VK_SUCCESS) {
        sim_gpu_buf_ = VK_NULL_HANDLE;
        return false;
    }
    VkMemoryRequirements req{};
    ctx_->GetBufferMemoryRequirements(ctx_->device, sim_gpu_buf_, &req);
    const uint32_t mt = ctx_->FindMemoryType(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (mt == UINT32_MAX) {
        ctx_->DestroyBuffer(ctx_->device, sim_gpu_buf_, nullptr);
        sim_gpu_buf_ = VK_NULL_HANDLE;
        return false;
    }
    VkMemoryAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = mt;
    if (ctx_->AllocateMemory(ctx_->device, &ai, nullptr, &sim_gpu_mem_) != VK_SUCCESS ||
        ctx_->BindBufferMemory(ctx_->device, sim_gpu_buf_, sim_gpu_mem_, 0) != VK_SUCCESS) {
        if (sim_gpu_mem_) ctx_->FreeMemory(ctx_->device, sim_gpu_mem_, nullptr);
        sim_gpu_mem_ = VK_NULL_HANDLE;
        ctx_->DestroyBuffer(ctx_->device, sim_gpu_buf_, nullptr);
        sim_gpu_buf_ = VK_NULL_HANDLE;
        return false;
    }
    sim_gpu_idle_frames_ = 0u;
    platform::Log("gpu_rec: sim_gpu_ballast allocated %.0f MiB DEVICE_LOCAL bandwidth buffer (mt=%u)",
                  static_cast<double>(kSimGpuBufBytes) / (1024.0 * 1024.0), mt);
    return true;
}

void ParallelRecorder::DestroySimGpuBuffer() {
    if (ctx_ && ctx_->device) {
        if (sim_gpu_buf_) ctx_->DestroyBuffer(ctx_->device, sim_gpu_buf_, nullptr);
        if (sim_gpu_mem_) ctx_->FreeMemory(ctx_->device, sim_gpu_mem_, nullptr);
    }
    sim_gpu_buf_ = VK_NULL_HANDLE;
    sim_gpu_mem_ = VK_NULL_HANDLE;
    sim_gpu_next_copies_ = 0u;
    sim_gpu_idle_frames_ = 0u;
    sim_ballast_cut_frac_ = 0.50;
    for (uint32_t f = 0; f < kFramesInFlight; ++f) {
        slot_sim_gpu_copies_[f] = 0u;
        slot_sim_gpu_pre_copies_[f] = 0u;
        slot_sim_gpu_post_copies_[f] = 0u;
        slot_sim_gpu_cut_ts_written_[f] = false;
        slot_sim_gpu_scale_pct_[f] = 100u;
    }
    hot::GlobalHotConfig().RecordSimGpuBallast(0u, 0u, 0u);
}

void ParallelRecorder::RecordSimGpuBallastCopies(VkCommandBuffer cb, uint32_t copies, uint32_t copy_offset,
                                                 uint32_t q_beg, uint32_t q_end, uint32_t slot) {
    // Wait for prior scene work before starting ballast so q_beg - ts[0] isolates true base GPU time.
    const VkMemoryBarrier pre_bar{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                                  VK_ACCESS_MEMORY_WRITE_BIT,
                                  VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT};
    ctx_->CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                             VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &pre_bar, 0, nullptr, 0, nullptr);
    ctx_->CmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, query_pools_[slot], q_beg);

    const VkMemoryBarrier step_bar{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                                   VK_ACCESS_TRANSFER_WRITE_BIT,
                                   VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT};
    for (uint32_t i = 0u; i < copies; ++i) {
        const uint32_t idx = copy_offset + i;
        VkBufferCopy reg{};
        reg.srcOffset = static_cast<VkDeviceSize>(idx & 3u) * kSimGpuChunkBytes;
        reg.dstOffset = static_cast<VkDeviceSize>((idx + 2u) & 3u) * kSimGpuChunkBytes;
        reg.size = kSimGpuChunkBytes;
        ctx_->CmdCopyBuffer(cb, sim_gpu_buf_, sim_gpu_buf_, 1u, &reg);
        if (i + 1u < copies) {
            ctx_->CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                     VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &step_bar, 0, nullptr, 0, nullptr);
        }
    }
    ctx_->CmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, query_pools_[slot], q_end);
}

uint32_t ParallelRecorder::RecordSimGpuBallastFraction(VkCommandBuffer cb, uint32_t slot, uint32_t scale_pct,
                                                       double cut_frac, bool is_pre_cut,
                                                       uint32_t* out_total_copies, uint8_t cut_kind) {
    if (out_total_copies != nullptr) *out_total_copies = 0u;
    if (slot >= kFramesInFlight || !is_pre_cut) return 0u;
    if (scale_pct <= 100u) {
        slot_sim_gpu_copies_[slot] = 0u;
        slot_sim_gpu_pre_copies_[slot] = 0u;
        slot_sim_gpu_post_copies_[slot] = 0u;
        slot_sim_gpu_cut_ts_written_[slot] = false;
        slot_sim_gpu_cut_kind_[slot] = 0u;
        slot_sim_gpu_scale_pct_[slot] = 100u;
        return 0u;
    }
    sim_gpu_idle_frames_ = 0u;
    if (!EnsureSimGpuBuffer() || query_pools_[slot] == VK_NULL_HANDLE) {
        slot_sim_gpu_copies_[slot] = 0u;
        slot_sim_gpu_pre_copies_[slot] = 0u;
        slot_sim_gpu_post_copies_[slot] = 0u;
        slot_sim_gpu_cut_ts_written_[slot] = false;
        slot_sim_gpu_cut_kind_[slot] = 0u;
        slot_sim_gpu_scale_pct_[slot] = 100u;
        return 0u;
    }
    const uint32_t total = (sim_gpu_next_copies_ > 0u) ? sim_gpu_next_copies_ : 16u;
    double frac = cut_frac;
    if (frac < 0.05) frac = 0.05;
    if (frac > 0.85) frac = 0.85;
    uint32_t pre = static_cast<uint32_t>(static_cast<double>(total) * frac + 0.5);
    if (pre > total) pre = total;
    if (out_total_copies != nullptr) *out_total_copies = total;

    ctx_->CmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, query_pools_[slot], kSimGpuTsCut);
    slot_sim_gpu_cut_ts_written_[slot] = true;
    slot_sim_gpu_cut_kind_[slot] = cut_kind;
    slot_sim_gpu_pre_copies_[slot] = pre;
    if (pre > 0u) {
        RecordSimGpuBallastCopies(cb, pre, 0u, kSimGpuTsPreBegin, kSimGpuTsPreEnd, slot);
    }
    return pre;
}

void ParallelRecorder::RecordSimGpuBallastRemainder(VkCommandBuffer cb, uint32_t slot, uint32_t scale_pct,
                                                    uint32_t total_copies, uint32_t post_copies) {
    if (slot >= kFramesInFlight || scale_pct <= 100u ||
        sim_gpu_buf_ == VK_NULL_HANDLE || query_pools_[slot] == VK_NULL_HANDLE) {
        return;
    }
    const uint32_t pre = (total_copies > post_copies) ? (total_copies - post_copies) : 0u;
    RecordSimGpuBallastCopies(cb, post_copies, pre, kSimGpuTsBegin, kSimGpuTsEnd, slot);
    slot_sim_gpu_copies_[slot] = total_copies;
    slot_sim_gpu_post_copies_[slot] = post_copies;
    slot_sim_gpu_scale_pct_[slot] = scale_pct;
}

void ParallelRecorder::RecordSimGpuBallast(VkCommandBuffer cb, uint32_t slot, uint32_t scale_pct) {
    if (slot >= kFramesInFlight) return;
    if (scale_pct <= 100u) {
        slot_sim_gpu_copies_[slot] = 0u;
        slot_sim_gpu_pre_copies_[slot] = 0u;
        slot_sim_gpu_post_copies_[slot] = 0u;
        slot_sim_gpu_cut_ts_written_[slot] = false;
        slot_sim_gpu_scale_pct_[slot] = 100u;
        sim_gpu_next_copies_ = 0u;
        hot::GlobalHotConfig().RecordSimGpuBallast(0u, 0u, 0u);
        if (sim_gpu_buf_ != VK_NULL_HANDLE && ++sim_gpu_idle_frames_ >= kFramesInFlight + 2u) {
            DestroySimGpuBuffer();
        }
        return;
    }
    sim_gpu_idle_frames_ = 0u;
    if (!EnsureSimGpuBuffer() || query_pools_[slot] == VK_NULL_HANDLE) {
        slot_sim_gpu_copies_[slot] = 0u;
        slot_sim_gpu_pre_copies_[slot] = 0u;
        slot_sim_gpu_post_copies_[slot] = 0u;
        slot_sim_gpu_cut_ts_written_[slot] = false;
        slot_sim_gpu_scale_pct_[slot] = 100u;
        return;
    }
    const uint32_t copies = (sim_gpu_next_copies_ > 0u) ? sim_gpu_next_copies_ : 16u;
    slot_sim_gpu_cut_ts_written_[slot] = false;
    slot_sim_gpu_pre_copies_[slot] = 0u;
    slot_sim_gpu_post_copies_[slot] = copies;
    RecordSimGpuBallastCopies(cb, copies, 0u, kSimGpuTsBegin, kSimGpuTsEnd, slot);
    slot_sim_gpu_copies_[slot] = copies;
    slot_sim_gpu_scale_pct_[slot] = scale_pct;
}

void ParallelRecorder::UpdateSimGpuBallastFromSlot(uint32_t slot, uint64_t ts_frame_start) {
    if (slot >= kFramesInFlight) return;
    const uint32_t copies = slot_sim_gpu_copies_[slot];
    const uint32_t pre_copies = slot_sim_gpu_pre_copies_[slot];
    const uint32_t post_copies = slot_sim_gpu_post_copies_[slot];
    const bool cut_written = slot_sim_gpu_cut_ts_written_[slot];
    const uint8_t cut_kind = slot_sim_gpu_cut_kind_[slot];
    const uint32_t scale_pct = slot_sim_gpu_scale_pct_[slot];
    slot_sim_gpu_copies_[slot] = 0u;
    slot_sim_gpu_pre_copies_[slot] = 0u;
    slot_sim_gpu_post_copies_[slot] = 0u;
    slot_sim_gpu_cut_ts_written_[slot] = false;
    slot_sim_gpu_cut_kind_[slot] = 0u;
    slot_sim_gpu_scale_pct_[slot] = 100u;
    if (copies == 0u || scale_pct <= 100u || query_pools_[slot] == VK_NULL_HANDLE) return;

    uint64_t ts_sim[2]{0, 0};
    if (ctx_->GetQueryPoolResults(ctx_->device, query_pools_[slot], kSimGpuTsBegin, 2u,
                                  sizeof(ts_sim), ts_sim, sizeof(uint64_t),
                                  VK_QUERY_RESULT_64_BIT) != VK_SUCCESS) {
        return;
    }
    const double period = static_cast<double>(ctx_->timestamp_period_ns);
    double pre_ns = 0.0;
    if (pre_copies > 0u) {
        uint64_t ts_pre[2]{0, 0};
        if (ctx_->GetQueryPoolResults(ctx_->device, query_pools_[slot], kSimGpuTsPreBegin, 2u,
                                      sizeof(ts_pre), ts_pre, sizeof(uint64_t),
                                      VK_QUERY_RESULT_64_BIT) == VK_SUCCESS &&
            ts_pre[1] > ts_pre[0]) {
            pre_ns = static_cast<double>(ts_pre[1] - ts_pre[0]) * period;
        }
    }
    const double post_ns = (post_copies > 0u && ts_sim[1] > ts_sim[0])
                               ? static_cast<double>(ts_sim[1] - ts_sim[0]) * period
                               : 0.0;
    const double raw_base_ns = (ts_sim[0] > ts_frame_start)
                                   ? static_cast<double>(ts_sim[0] - ts_frame_start) * period
                                   : 0.0;
    const double base_ns = (raw_base_ns > pre_ns) ? (raw_base_ns - pre_ns) : 0.0;
    const double actual_ns = pre_ns + post_ns;
    if (base_ns > 0.0) {
        const uint64_t game_ns = static_cast<uint64_t>(base_ns);
        last_known_game_gpu_busy_ns_.store(game_ns, std::memory_order_relaxed);
        slot_game_gpu_busy_ns_[slot & 1u].store(game_ns, std::memory_order_relaxed);
    }
    if (cut_written && base_ns > 10'000.0) {
        uint64_t ts_cut = 0ull;
        if (ctx_->GetQueryPoolResults(ctx_->device, query_pools_[slot], kSimGpuTsCut, 1u,
                                      sizeof(ts_cut), &ts_cut, sizeof(uint64_t),
                                      VK_QUERY_RESULT_64_BIT) == VK_SUCCESS &&
            ts_cut > ts_frame_start) {
            double raw_frac = (static_cast<double>(ts_cut - ts_frame_start) * period) / base_ns;
            if (raw_frac < 0.05) raw_frac = 0.05;
            if (raw_frac > 0.85) raw_frac = 0.85;
            double& ema = (cut_kind == 1u) ? sim_ballast_cut_frac_cs_
                        : ((cut_kind == 2u) ? sim_ballast_cut_frac_pass_ : sim_ballast_cut_frac_);
            double next_frac = 0.75 * ema + 0.25 * raw_frac;
            if (next_frac < 0.05) next_frac = 0.05;
            if (next_frac > 0.85) next_frac = 0.85;
            ema = next_frac;
            sim_ballast_cut_frac_ = next_frac;
        }
    }
    if (actual_ns > 1'000.0) {
        double per_copy = actual_ns / static_cast<double>(copies);
        if (per_copy < 2'000.0) per_copy = 2'000.0;
        if (per_copy > 2'000'000.0) per_copy = 2'000'000.0;
        sim_gpu_ns_per_copy_ = (sim_gpu_next_copies_ == 0u)
                                   ? per_copy
                                   : (0.75 * sim_gpu_ns_per_copy_ + 0.25 * per_copy);
    }
    const double scale_frac = static_cast<double>(scale_pct - 100u) / 100.0;
    double target_ns = base_ns * scale_frac;
    if (target_ns > 18'000'000.0) target_ns = 18'000'000.0; // Safety ceiling: never hang GPU
    if (base_ns >= 50'000.0) {
        uint32_t next_c = (target_ns > 10'000.0 && sim_gpu_ns_per_copy_ > 1'000.0)
                              ? static_cast<uint32_t>(target_ns / sim_gpu_ns_per_copy_ + 0.5)
                              : 1u;
        if (next_c < 1u) next_c = 1u;
        if (next_c > 512u) next_c = 512u;
        sim_gpu_next_copies_ = next_c;
    }
    hot::GlobalHotConfig().RecordSimGpuBallast(
        copies,
        static_cast<uint32_t>(actual_ns / 1000.0),
        static_cast<uint32_t>(target_ns / 1000.0));
}
#endif

void ParallelRecorder::Shutdown() {
    StopPresentThread();
    StopBgAcoWorkers();
    pthread_mutex_lock(&async_mtx_);
    async_stop_ = true;
    async_jobs_.clear();
    async_bg_jobs_.clear();
    async_sync_outstanding_ = 0;
    async_bg_outstanding_ = 0;
    async_outstanding_atomic_.store(0u, std::memory_order_relaxed);
    async_has_completed_.store(false, std::memory_order_relaxed);
    pthread_cond_broadcast(&async_cv_);
    pthread_cond_broadcast(&async_idle_);
    pthread_mutex_unlock(&async_mtx_);
    for (uint32_t i = 0; i < kMaxAsyncCompileThreads; ++i) {
        if (async_thread_running_[i]) {
            pthread_join(async_threads_[i], nullptr);
            async_thread_running_[i] = false;
        }
    }
    async_workers_running_ = false;
    for (auto& r : async_completed_) {
        if (r.ok) pipe_cache_.DestroyCompiledPipeline(r.cp);
    }
    async_completed_.clear();

    stop_workers_.store(true, std::memory_order_release);
    WakeWorkers();
    for (uint32_t i = 0; i < kMaxWorkers; ++i) {
        if (workers_[i].running) {
            pthread_join(workers_[i].thread, nullptr);
            workers_[i].running = false;
        }
    }
    // Wait before destroying any secondary pool, descriptor or texture still in use.
    WaitAllInFlight();
    FreeStagedSsboDeltas();
    for (uint32_t i = 0; i < kMaxWorkers; ++i) {
        if (ctx_ && ctx_->device) {
            for (uint32_t f = 0; f < kFramesInFlight; ++f) {
                if (workers_[i].pools[f]) {
                    ctx_->DestroyCommandPool(ctx_->device, workers_[i].pools[f], nullptr);
                    workers_[i].pools[f] = VK_NULL_HANDLE;
                }
                workers_[i].sec_cb_allocated[f] = 0;
            }
        }
    }

    ubo_ring_.Shutdown();
    vtx_ring_.Shutdown();
    desc_buf_.Shutdown();
    DestroyBindlessHeap();
    readback_buf_.Shutdown();
#if !defined(MARIACHII_PUBLIC_BUILD)
    RetireNativeBurst();
#endif
    ssbo_pool_.Shutdown();
    if (mesh_ind_prep_pipe_) { ctx_->DestroyPipeline(ctx_->device, mesh_ind_prep_pipe_, nullptr); mesh_ind_prep_pipe_ = VK_NULL_HANDLE; }
    if (mesh_ind_prep_layout_) { ctx_->DestroyPipelineLayout(ctx_->device, mesh_ind_prep_layout_, nullptr); mesh_ind_prep_layout_ = VK_NULL_HANDLE; }
    if (mesh_ind_prep_dlayout_) { ctx_->DestroyDescriptorSetLayout(ctx_->device, mesh_ind_prep_dlayout_, nullptr); mesh_ind_prep_dlayout_ = VK_NULL_HANDLE; }
    if (mesh_dist_atomic_pipe_) { ctx_->DestroyPipeline(ctx_->device, mesh_dist_atomic_pipe_, nullptr); mesh_dist_atomic_pipe_ = VK_NULL_HANDLE; }
    if (mesh_dist_atomic_layout_) { ctx_->DestroyPipelineLayout(ctx_->device, mesh_dist_atomic_layout_, nullptr); mesh_dist_atomic_layout_ = VK_NULL_HANDLE; }
    if (mesh_dist_atomic_dlayout_) { ctx_->DestroyDescriptorSetLayout(ctx_->device, mesh_dist_atomic_dlayout_, nullptr); mesh_dist_atomic_dlayout_ = VK_NULL_HANDLE; }
    if (mesh_ind_prep_batch_pipe_) { ctx_->DestroyPipeline(ctx_->device, mesh_ind_prep_batch_pipe_, nullptr); mesh_ind_prep_batch_pipe_ = VK_NULL_HANDLE; }
    if (mesh_dist_batch_pipe_) { ctx_->DestroyPipeline(ctx_->device, mesh_dist_batch_pipe_, nullptr); mesh_dist_batch_pipe_ = VK_NULL_HANDLE; }
    if (mesh_batch_layout_) { ctx_->DestroyPipelineLayout(ctx_->device, mesh_batch_layout_, nullptr); mesh_batch_layout_ = VK_NULL_HANDLE; }
    mesh_batch_buf_.Shutdown();
    if (ind_clamp_pipe_) { ctx_->DestroyPipeline(ctx_->device, ind_clamp_pipe_, nullptr); ind_clamp_pipe_ = VK_NULL_HANDLE; }
    if (ind_clamp_layout_) { ctx_->DestroyPipelineLayout(ctx_->device, ind_clamp_layout_, nullptr); ind_clamp_layout_ = VK_NULL_HANDLE; }
    ind_clamp_buf_.Shutdown();
    if (ssbo_hash_pipe_) { ctx_->DestroyPipeline(ctx_->device, ssbo_hash_pipe_, nullptr); ssbo_hash_pipe_ = VK_NULL_HANDLE; }
    if (ssbo_hash_layout_) { ctx_->DestroyPipelineLayout(ctx_->device, ssbo_hash_layout_, nullptr); ssbo_hash_layout_ = VK_NULL_HANDLE; }
    ssbo_hash_buf_.Shutdown();
    for (uint32_t f = 0; f < kFramesInFlight; ++f) {
        ssbo_hash_meta_[f].clear();
        ssbo_hash_job_count_[f] = 0u;
        slot_cpu_rb_first_cs_[f] = UINT32_MAX;
        slot_cpu_rb_last_cs_[f] = 0u;
    }
    mesh_arena_.Shutdown();
    mesh_counter_.Shutdown();
    seen_any_mesh_draw_ = false;
    for (uint32_t f = 0; f < kFramesInFlight; ++f) mesh_ind_fb_keys_[f].clear();
    copy_readback_.Shutdown();
    occ_readback_buf_.Shutdown();
    for (uint32_t f = 0; f < kFramesInFlight; ++f) pending_occ_queries_[f].clear();
    ssbo_entries_.clear();
    ssbo_hash_.clear();
    bda_gw_base_spans_.clear();
    bda_gw_base_dirty_ = true;
    bda_gw_base_pool_ep_ = 0u;
    bda_gw_base_gen_ = 0ull;
    bda_gw_base_count_ = 0u;
    retired_ssbo_slices_.clear();
    free_ssbo_entry_slots_.clear();
    ssbo_relocs_.clear();
    ssbo_alloc_.Init(0);
    mem_versions_.Reset();
    next_slot_gen_ = 1;
    for (auto& gen : slot_gen_) gen = 0;
    for (uint32_t f = 0; f < kFramesInFlight; ++f) {
        pending_ssbo_readback_[f].clear();
        pending_ssbo_has_cpu_visible_[f] = false;
        pending_ssbo_has_prev_frame_read_[f] = false;
        pending_ssbo_has_dma_rb_[f] = false;
    }
    tex_cache_.Shutdown();
    fallback_tex_ = nullptr;
    neutral_fog_tex_ = nullptr;
    neutral_chroma_tex_ = nullptr;
    if (ctx_ && ctx_->device) {
        if (dummy_1d_array_view_) ctx_->DestroyImageView(ctx_->device, dummy_1d_array_view_, nullptr);
        if (dummy_1d_view_) ctx_->DestroyImageView(ctx_->device, dummy_1d_view_, nullptr);
        if (dummy_1d_img_) ctx_->DestroyImage(ctx_->device, dummy_1d_img_, nullptr);
        if (dummy_1d_mem_) ctx_->FreeMemory(ctx_->device, dummy_1d_mem_, nullptr);
        if (bindless_dummy_cube_array_view_) ctx_->DestroyImageView(ctx_->device, bindless_dummy_cube_array_view_, nullptr);
        if (bindless_dummy_cube_view_) ctx_->DestroyImageView(ctx_->device, bindless_dummy_cube_view_, nullptr);
        if (bindless_dummy_cube_img_) ctx_->DestroyImage(ctx_->device, bindless_dummy_cube_img_, nullptr);
        if (bindless_dummy_cube_mem_) ctx_->FreeMemory(ctx_->device, bindless_dummy_cube_mem_, nullptr);
        if (bindless_dummy_3d_view_) ctx_->DestroyImageView(ctx_->device, bindless_dummy_3d_view_, nullptr);
        if (bindless_dummy_3d_img_) ctx_->DestroyImage(ctx_->device, bindless_dummy_3d_img_, nullptr);
        if (bindless_dummy_3d_mem_) ctx_->FreeMemory(ctx_->device, bindless_dummy_3d_mem_, nullptr);
    }
    dummy_1d_array_view_ = VK_NULL_HANDLE;
    dummy_1d_view_ = VK_NULL_HANDLE;
    dummy_1d_img_ = VK_NULL_HANDLE;
    dummy_1d_mem_ = VK_NULL_HANDLE;
    bindless_dummy_cube_array_view_ = VK_NULL_HANDLE;
    bindless_dummy_cube_view_ = VK_NULL_HANDLE;
    bindless_dummy_cube_img_ = VK_NULL_HANDLE;
    bindless_dummy_cube_mem_ = VK_NULL_HANDLE;
    bindless_dummy_3d_view_ = VK_NULL_HANDLE;
    bindless_dummy_3d_img_ = VK_NULL_HANDLE;
    bindless_dummy_3d_mem_ = VK_NULL_HANDLE;
    pipe_cache_.Shutdown();

    if (ctx_ && ctx_->device) {
        ctx_->LockQueue();
        ctx_->WaitDevice();
        ctx_->UnlockQueue();
        for (uint32_t s = 0; s < kMaxSwapImages; ++s) {
            if (render_done_sems_[s]) ctx_->DestroySemaphore(ctx_->device, render_done_sems_[s], nullptr);
            render_done_sems_[s] = VK_NULL_HANDLE;
        }
        for (uint32_t f = 0; f < kFramesInFlight; ++f) {
            if (img_avail_sems_[f]) ctx_->DestroySemaphore(ctx_->device, img_avail_sems_[f], nullptr);
            {
                std::lock_guard<std::mutex> flk(fence_wait_mtx_[f]);
                fence_submit_gen_[f].store(0ull, std::memory_order_release);
                __atomic_store_n(&fence_submitted_[f], false, __ATOMIC_RELEASE);
                if (guest_writes_event_[f]) {
                    ctx_->DestroyEvent(ctx_->device, guest_writes_event_[f], nullptr);
                    guest_writes_event_[f] = VK_NULL_HANDLE;
                }
                if (cpu_rb_event_[f]) {
                    ctx_->DestroyEvent(ctx_->device, cpu_rb_event_[f], nullptr);
                    cpu_rb_event_[f] = VK_NULL_HANDLE;
                }
                cpu_rb_event_armed_[f].store(false, std::memory_order_release);
                slot_has_mid_frame_cpu_rb_[f].store(false, std::memory_order_release);
                slot_occ_ready_at_mid_rb_[f].store(false, std::memory_order_release);
                slot_occ_direct_pool_[f] = false;
                slot_gpu_busy_ns_[f].store(0ull, std::memory_order_relaxed);
        slot_game_gpu_busy_ns_[f].store(0ull, std::memory_order_relaxed);
                if (fences_[f]) ctx_->DestroyFence(ctx_->device, fences_[f], nullptr);
                fences_[f] = VK_NULL_HANDLE;
            }
            if (query_pools_[f]) ctx_->DestroyQueryPool(ctx_->device, query_pools_[f], nullptr);
            if (occ_query_pools_[f]) ctx_->DestroyQueryPool(ctx_->device, occ_query_pools_[f], nullptr);
            if (primary_pools_[f]) ctx_->DestroyCommandPool(ctx_->device, primary_pools_[f], nullptr);
            if (upload_pools_[f]) ctx_->DestroyCommandPool(ctx_->device, upload_pools_[f], nullptr);
            img_avail_sems_[f] = VK_NULL_HANDLE;
            query_pools_[f] = VK_NULL_HANDLE;
            occ_query_pools_[f] = VK_NULL_HANDLE;
            primary_pools_[f] = VK_NULL_HANDLE;
            upload_pools_[f] = VK_NULL_HANDLE;
        }
        if (color_only_pipeline_) ctx_->DestroyPipeline(ctx_->device, color_only_pipeline_, nullptr);
        if (pipeline_) ctx_->DestroyPipeline(ctx_->device, pipeline_, nullptr);
        if (pipe_layout_) ctx_->DestroyPipelineLayout(ctx_->device, pipe_layout_, nullptr);
        if (desc_layout_) ctx_->DestroyDescriptorSetLayout(ctx_->device, desc_layout_, nullptr);
        if (bindless_heap_dsl_) {
            ctx_->DestroyDescriptorSetLayout(ctx_->device, bindless_heap_dsl_, nullptr);
            bindless_heap_dsl_ = VK_NULL_HANDLE;
        }
        if (empty_set_dsl_) {
            ctx_->DestroyDescriptorSetLayout(ctx_->device, empty_set_dsl_, nullptr);
            empty_set_dsl_ = VK_NULL_HANDLE;
        }
        if (depth_view_) ctx_->DestroyImageView(ctx_->device, depth_view_, nullptr);
        if (depth_image_) ctx_->DestroyImage(ctx_->device, depth_image_, nullptr);
        if (depth_mem_) ctx_->FreeMemory(ctx_->device, depth_mem_, nullptr);
#ifndef MARIACHII_PUBLIC_BUILD
        DestroySimGpuBuffer();
#endif
        for (auto& rr : retired_rts_) {
            DestroyRetiredRt(rr);
        }
        retired_rts_.clear();
        ReapAllRetiredDepths();
        ReapAllRetiredVols();
        for (uint32_t s = 0; s < kAllocatedRtSlots; ++s) {
            DestroyRtSlotImmediate(s);
        }
        for (uint32_t s = 0; s < kMaxVolSlots; ++s) {
            DestroyVolSlot(s);
        }
        vol_pool_active_ = 0;
        for (uint32_t s = 0; s < kMaxDepthSlots; ++s) {
            DestroyDepthSlot(s);
        }
        for (uint32_t s = 0; s < kMaxBcReinterpSlots; ++s) {
            DestroyBcReinterpSlot(s);
        }
        pending_bc_copies_.clear();
        for (uint32_t s = 0; s < kMaxRtCropSlots; ++s) {
            DestroyRtCropSlot(s);
        }
        pending_rt_crop_copies_.clear();
        for (uint32_t a = 0; a < rt_arena_count_; ++a) {
            if (rt_arenas_[a].mem) {
                ctx_->FreeMemory(ctx_->device, rt_arenas_[a].mem, nullptr);
                rt_arenas_[a].mem = VK_NULL_HANDLE;
            }
            rt_arenas_[a].mem_type = UINT32_MAX;
            rt_arenas_[a].alloc.Init(0);
            rt_arenas_[a].large_count = 0;
        }
        rt_arena_count_ = 0;
        SyncRtArenaMemoryAccount();
    }
    depth_view_ = VK_NULL_HANDLE;
    depth_image_ = VK_NULL_HANDLE;
    depth_mem_ = VK_NULL_HANDLE;
    depth_width_ = 0;
    depth_height_ = 0;
    depth_initialized_layout_ = false;
    render_done_sem_ = VK_NULL_HANDLE;
    img_avail_sem_ = VK_NULL_HANDLE;
    fence_ = VK_NULL_HANDLE;
    query_pool_ = VK_NULL_HANDLE;
    primary_pool_ = VK_NULL_HANDLE;
    primary_cb_ = VK_NULL_HANDLE;
    upload_pool_ = VK_NULL_HANDLE;
    upload_cb_ = VK_NULL_HANDLE;
    pipeline_ = VK_NULL_HANDLE;
    color_only_pipeline_ = VK_NULL_HANDLE;
    pipe_layout_ = VK_NULL_HANDLE;
    desc_layout_ = VK_NULL_HANDLE;
    rt_view_ = VK_NULL_HANDLE;
    rt_image_ = VK_NULL_HANDLE;
    rt_mem_ = VK_NULL_HANDLE;
    rt_pool_active_ = 0;
    last_scene_transition_frame_ = 0;
    swapchain_rt_va_ = 0;
    present_crop_w_ = 0;
    present_crop_h_ = 0;
    present_flip_v_ = false;
    swapchain_drawn_w_ = 0;
    swapchain_drawn_h_ = 0;
    last_logged_present_layout_ = 0;
    last_known_gpu_busy_ns_.store(0ull, std::memory_order_relaxed);
    last_known_game_gpu_busy_ns_.store(0ull, std::memory_order_relaxed);
    initialized_ = false;
}

bool ParallelRecorder::CreatePipeline() {
    VkDescriptorSetLayoutBinding b0{};
    b0.binding = 0;
    b0.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    b0.descriptorCount = 1;
    b0.stageFlags = VK_SHADER_STAGE_VERTEX_BIT;

    VkDescriptorSetLayoutCreateInfo dslci{};
    dslci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dslci.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT;
    dslci.bindingCount = 1;
    dslci.pBindings = &b0;
    if (ctx_->CreateDescriptorSetLayout(ctx_->device, &dslci, nullptr, &desc_layout_) != VK_SUCCESS) {
        return false;
    }

    ctx_->GetDescriptorSetLayoutSizeEXT(ctx_->device, desc_layout_, &desc_set_size_);
    ctx_->GetDescriptorSetLayoutBindingOffsetEXT(ctx_->device, desc_layout_, 0, &desc_binding0_off_);
    const size_t prop_align = static_cast<size_t>(ctx_->desc_buf_props.descriptorBufferOffsetAlignment);
    desc_align_ = (prop_align > 64u) ? prop_align : 64u;
    const size_t min_stride = desc_set_size_ > 4096u ? desc_set_size_ : 4096u;
    desc_stride_ = AlignUp(min_stride, prop_align);
    if (desc_stride_ < 4096u) desc_stride_ = 4096u;

    VkPipelineLayoutCreateInfo plci{};
    plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    plci.setLayoutCount = 1;
    plci.pSetLayouts = &desc_layout_;
    if (ctx_->CreatePipelineLayout(ctx_->device, &plci, nullptr, &pipe_layout_) != VK_SUCCESS) {
        return false;
    }
    (void)CreateBindlessHeapLayouts();

    VkShaderModuleCreateInfo vsci{};
    vsci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    vsci.codeSize = sizeof(kTestVertSpv);
    vsci.pCode = kTestVertSpv;
    VkShaderModule vs_mod = VK_NULL_HANDLE;
    if (ctx_->CreateShaderModule(ctx_->device, &vsci, nullptr, &vs_mod) != VK_SUCCESS) return false;

    VkShaderModuleCreateInfo fsci{};
    fsci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    fsci.codeSize = sizeof(kTestFragSpv);
    fsci.pCode = kTestFragSpv;
    VkShaderModule fs_mod = VK_NULL_HANDLE;
    if (ctx_->CreateShaderModule(ctx_->device, &fsci, nullptr, &fs_mod) != VK_SUCCESS) {
        ctx_->DestroyShaderModule(ctx_->device, vs_mod, nullptr);
        return false;
    }

    VkPipelineShaderStageCreateInfo stages[2]{};
    stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    stages[0].module = vs_mod;
    stages[0].pName = "main";
    stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    stages[1].module = fs_mod;
    stages[1].pName = "main";

    VkPipelineVertexInputStateCreateInfo vi{};
    vi.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
    VkPipelineInputAssemblyStateCreateInfo ia{};
    ia.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
    ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    VkPipelineViewportStateCreateInfo vp{};
    vp.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
    vp.viewportCount = 1;
    vp.scissorCount = 1;
    VkPipelineRasterizationStateCreateInfo rs{};
    rs.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
    rs.polygonMode = VK_POLYGON_MODE_FILL;
    rs.cullMode = VK_CULL_MODE_NONE;
    rs.lineWidth = 1.0f;
    VkPipelineMultisampleStateCreateInfo ms{};
    ms.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
    ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
    VkPipelineColorBlendAttachmentState cba{};
    cba.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                         VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
    VkPipelineColorBlendStateCreateInfo cb{};
    cb.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
    cb.attachmentCount = 1;
    cb.pAttachments = &cba;

    VkDynamicState dyn_states[20] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR,
                                     VK_DYNAMIC_STATE_BLEND_CONSTANTS, VK_DYNAMIC_STATE_DEPTH_BIAS,
                                     VK_DYNAMIC_STATE_STENCIL_COMPARE_MASK,
                                     VK_DYNAMIC_STATE_STENCIL_WRITE_MASK,
                                     VK_DYNAMIC_STATE_STENCIL_REFERENCE};
    uint32_t dyn_cnt = 7u;
    if (ctx_->has_vk13_dyn_state) {
        dyn_states[dyn_cnt++] = VK_DYNAMIC_STATE_CULL_MODE;
        dyn_states[dyn_cnt++] = VK_DYNAMIC_STATE_FRONT_FACE;
        dyn_states[dyn_cnt++] = VK_DYNAMIC_STATE_DEPTH_TEST_ENABLE;
        dyn_states[dyn_cnt++] = VK_DYNAMIC_STATE_DEPTH_WRITE_ENABLE;
        dyn_states[dyn_cnt++] = VK_DYNAMIC_STATE_DEPTH_COMPARE_OP;
        dyn_states[dyn_cnt++] = VK_DYNAMIC_STATE_DEPTH_BIAS_ENABLE;
        dyn_states[dyn_cnt++] = VK_DYNAMIC_STATE_STENCIL_TEST_ENABLE;
        dyn_states[dyn_cnt++] = VK_DYNAMIC_STATE_STENCIL_OP;
        dyn_states[dyn_cnt++] = VK_DYNAMIC_STATE_PRIMITIVE_TOPOLOGY;
        dyn_states[dyn_cnt++] = VK_DYNAMIC_STATE_PRIMITIVE_RESTART_ENABLE;
    }
    VkPipelineDynamicStateCreateInfo dyn{};
    dyn.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
    dyn.dynamicStateCount = dyn_cnt;
    dyn.pDynamicStates = dyn_states;

    VkFormat color_fmt = rt_format_;
    VkPipelineRenderingCreateInfo rend_ci{};
    rend_ci.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
    rend_ci.colorAttachmentCount = 1;
    rend_ci.pColorAttachmentFormats = &color_fmt;
    rend_ci.depthAttachmentFormat = VK_FORMAT_D32_SFLOAT_S8_UINT;
    rend_ci.stencilAttachmentFormat = VK_FORMAT_D32_SFLOAT_S8_UINT;

    VkPipelineDepthStencilStateCreateInfo ds{};
    ds.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
    ds.depthTestEnable = VK_FALSE;
    ds.depthWriteEnable = VK_FALSE;

    VkGraphicsPipelineCreateInfo gpci{};
    gpci.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
    gpci.pNext = &rend_ci;
    gpci.flags = VK_PIPELINE_CREATE_DESCRIPTOR_BUFFER_BIT_EXT;
    gpci.stageCount = 2;
    gpci.pStages = stages;
    gpci.pVertexInputState = &vi;
    gpci.pInputAssemblyState = &ia;
    gpci.pViewportState = &vp;
    gpci.pRasterizationState = &rs;
    gpci.pMultisampleState = &ms;
    gpci.pDepthStencilState = &ds;
    gpci.pColorBlendState = &cb;
    gpci.pDynamicState = &dyn;
    gpci.layout = pipe_layout_;

    VkResult vr = ctx_->CreateGraphicsPipelines(ctx_->device, VK_NULL_HANDLE, 1, &gpci, nullptr, &pipeline_);
    if (vr == VK_SUCCESS) {
        rend_ci.depthAttachmentFormat = VK_FORMAT_UNDEFINED;
        rend_ci.stencilAttachmentFormat = VK_FORMAT_UNDEFINED;
        vr = ctx_->CreateGraphicsPipelines(ctx_->device, VK_NULL_HANDLE, 1, &gpci, nullptr, &color_only_pipeline_);
    }
    ctx_->DestroyShaderModule(ctx_->device, fs_mod, nullptr);
    ctx_->DestroyShaderModule(ctx_->device, vs_mod, nullptr);
    if (vr != VK_SUCCESS) {
        platform::Log("gpu_rec: vkCreateGraphicsPipelines failed: %d", vr);
        return false;
    }
    return true;
}

void ParallelRecorder::EnsurePresentThreadStarted() {
    if (present_thread_running_) return;
    pthread_mutex_lock(&present_mtx_);
    if (!present_thread_running_) {
        present_stop_ = false;
        present_active_ = false;
        if (pthread_create(&present_thread_, nullptr, PresentThreadEntry, this) == 0) {
            present_thread_running_ = true;
        }
    }
    pthread_mutex_unlock(&present_mtx_);
}

void ParallelRecorder::FlushPendingPresents() {
    if (!present_thread_running_) return;
    pthread_mutex_lock(&present_mtx_);
    while (!present_queue_.empty() || present_active_) {
        pthread_cond_wait(&present_space_cv_, &present_mtx_);
    }
    pthread_mutex_unlock(&present_mtx_);
}

void ParallelRecorder::StopPresentThread() {
    if (!present_thread_running_) return;
    pthread_mutex_lock(&present_mtx_);
    present_stop_ = true;
    pthread_cond_broadcast(&present_work_cv_);
    pthread_mutex_unlock(&present_mtx_);
    pthread_join(present_thread_, nullptr);
    pthread_mutex_lock(&present_mtx_);
    present_thread_running_ = false;
    present_active_ = false;
    present_queue_.clear();
    pthread_cond_broadcast(&present_space_cv_);
    pthread_mutex_unlock(&present_mtx_);
}

bool ParallelRecorder::EnqueueAsyncPresent(uint32_t swap_idx, VkSemaphore wait_sem,
                                           uint64_t pace_tick, uint64_t pres_seq, bool guest_picture) {
    EnsurePresentThreadStarted();
    if (!present_thread_running_) return false;
    size_t max_pending =
        (ctx_ != nullptr && ctx_->swapchain_image_count > 1u)
            ? std::min<size_t>(kMaxPendingPresents, static_cast<size_t>(ctx_->swapchain_image_count - 1u))
            : 2u;
    pthread_mutex_lock(&present_mtx_);
    while (!present_stop_ &&
           (present_queue_.size() + (present_active_ ? 1u : 0u)) >= max_pending) {
        pthread_cond_wait(&present_space_cv_, &present_mtx_);
    }
    if (present_stop_) {
        pthread_mutex_unlock(&present_mtx_);
        return false;
    }
    present_queue_.push_back({swap_idx, wait_sem, pace_tick, pres_seq, guest_picture});
    pthread_cond_signal(&present_work_cv_);
    pthread_mutex_unlock(&present_mtx_);
    return true;
}

void* ParallelRecorder::PresentThreadEntry(void* arg) {
    static_cast<ParallelRecorder*>(arg)->PresentThreadLoop();
    return nullptr;
}

void ParallelRecorder::PresentThreadLoop() {
#ifndef MARIACHII_HOST_BUILD
    uint64_t disp_mask = sched::SanitizeAffinityMask(HOT_PARAM(aff_display_mask), sched::kDisplayCpuMask);
    (void)scePthreadSetaffinity(pthread_self(), disp_mask); // Dedicated VSync/WSI core 5
    (void)scePthreadSetprio(pthread_self(), sched::kPrioPresent); // Realtime prio right beside videoout_flip_thread (350)
#endif
    for (;;) {
#ifndef MARIACHII_HOST_BUILD
        const uint64_t want_mask = sched::SanitizeAffinityMask(HOT_PARAM(aff_display_mask), sched::kDisplayCpuMask);
        if (want_mask != disp_mask) {
            disp_mask = want_mask;
            (void)scePthreadSetaffinity(pthread_self(), disp_mask);
        }
#endif
        PendingPresent item{};
        pthread_mutex_lock(&present_mtx_);
        while (!present_stop_ && present_queue_.empty()) {
            pthread_cond_wait(&present_work_cv_, &present_mtx_);
        }
        if (present_queue_.empty() && present_stop_) {
            pthread_mutex_unlock(&present_mtx_);
            break;
        }
        item = present_queue_.front();
        present_queue_.pop_front();
        present_active_ = true;
        pthread_mutex_unlock(&present_mtx_);

        cpu_trace::Span present(cpu_trace::Work::Present);
        if (present_pace_fn_ != nullptr && item.pace_tick != 0) {
            present_pace_fn_(item.pace_tick, present_pace_user_);
        }
        const uint64_t t_qp0 = platform::NowNs();
        VkPresentInfoKHR pi{};
        pi.sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR;
        pi.waitSemaphoreCount = 1;
        pi.pWaitSemaphores = &item.wait_sem;
        pi.swapchainCount = 1;
        pi.pSwapchains = &ctx_->swapchain;
        pi.pImageIndices = &item.swap_idx;
        ctx_->LockQueue();
        platform::ExpectFlip(item.pres_seq, item.swap_idx, item.guest_picture);
        const VkResult result = ctx_->QueuePresentKHR(ctx_->graphics_queue, &pi);
        ctx_->UnlockQueue();
        const bool queued = result == VK_SUCCESS || result == VK_SUBOPTIMAL_KHR;
        if (queued) accepted_presents_.fetch_add(1, std::memory_order_release);
        if (!queued) platform::CancelFlip(item.pres_seq, item.swap_idx);
        timeline::Set(item.pres_seq, timeline::PresentOk, queued);
        const uint64_t t_qp1 = platform::NowNs();
        const double pres_ms = static_cast<double>(t_qp1 - t_qp0) / 1e6;
        if (queued && present_done_fn_ != nullptr) {
            present_done_fn_(item.pres_seq, t_qp1, pres_ms, present_done_user_);
        }

        pthread_mutex_lock(&present_mtx_);
        present_active_ = false;
        pthread_cond_broadcast(&present_space_cv_);
        pthread_mutex_unlock(&present_mtx_);
    }
}

void* ParallelRecorder::AsyncCompileWorkerEntry(void* arg) {
    platform::ScopedSigAltStack sig_alt_stack;
    auto* ctx = static_cast<AsyncWorkerCtx*>(arg);
    ctx->owner->AsyncCompileWorkerLoop(ctx->id);
    return nullptr;
}

void ParallelRecorder::AsyncCompileWorkerLoop(uint32_t worker_id) {
#ifndef MARIACHII_HOST_BUILD
    // Keep all Stage A workers strictly off CPU 5 (display) and off even guest CPUs {0,2,4,6,8,10}.
    // Priority dynamically promotes to kPrioUrgentPromoted (385) on sync/blocking compiles,
    // and stays at kPrioStageABg (610) for background compiles so guest cores (600) are never starved.
    const uint64_t aff = sched::kStageACpuMasks[worker_id % kMaxAsyncCompileThreads];
    int cur_prio = sched::g_deadline_budget.EffectiveStageAPrio(false);
    (void)scePthreadSetaffinity(pthread_self(), aff);
    (void)scePthreadSetprio(pthread_self(), cur_prio);
#else
    (void)worker_id;
#endif
    uint32_t compiled_since_trim = 0;
    bool was_throttled = false;
    auto worker_ir_scratch = shader::CreateWorkerIrScratch();
    for (;;) {
        AsyncCompileJob job{};
        bool from_sync = false;
        pthread_mutex_lock(&async_mtx_);
        for (;;) {
            if (async_stop_) break;
            const bool has_sync = !async_jobs_.empty();
            const bool has_bg = !async_bg_jobs_.empty();
            bool can_take = has_sync || has_bg;
#ifndef MARIACHII_HOST_BUILD
            if (can_take && worker_id > 0u) {
                uint64_t free_dm = 0, largest = 0;
                uint32_t max_active = 1u;
                if (platform::MemoryAccount::QueryImageHeadroom(free_dm, &largest) && largest >= (16ull << 20)) {
                    if (free_dm >= (512ull << 20)) max_active = has_sync ? kMaxAsyncCompileThreads : 4u;
                    else if (free_dm >= (384ull << 20)) max_active = has_sync ? kMaxAsyncCompileThreads : 3u;
                    else if (free_dm >= (256ull << 20)) max_active = has_sync ? 3u : 2u;
                    else if (free_dm >= (160ull << 20)) max_active = 2u;
                }
                if (async_active_compilers_ >= max_active) can_take = false;
            }
#endif
            if (can_take) {
                if (!has_sync && !async_waiting_all_ &&
                    sched::g_deadline_budget.ShouldThrottleBackground(platform::NowNs(), was_throttled)) {
                    was_throttled = true;
                    pthread_mutex_unlock(&async_mtx_);
                    const timespec pause_ts{0, 1'000'000L};
                    nanosleep(&pause_ts, nullptr);
                    pthread_mutex_lock(&async_mtx_);
                    continue;
                }
                was_throttled = false;
                from_sync = has_sync;
                break;
            }
            if (compiled_since_trim >= 4u) {
                compiled_since_trim = 0;
                pthread_mutex_unlock(&async_mtx_);
                shader::ReleaseWorkerIrScratchMemory(worker_ir_scratch.get());
#ifndef MARIACHII_HOST_BUILD
                (void)scePthreadSetprio(pthread_self(), 715);
                ps5_heap_trim();
                (void)scePthreadSetprio(pthread_self(), cur_prio);
#endif
                pthread_mutex_lock(&async_mtx_);
                continue;
            }
            pthread_cond_wait(&async_cv_, &async_mtx_);
        }
        if (async_stop_) {
            pthread_mutex_unlock(&async_mtx_);
            break;
        }
        if (from_sync) {
            job = std::move(async_jobs_.front());
            async_jobs_.pop_front();
        } else {
            job = std::move(async_bg_jobs_.front());
            async_bg_jobs_.pop_front();
        }
        ++async_active_compilers_;
        [[maybe_unused]] const bool urgent = from_sync || async_waiting_all_;
        pthread_mutex_unlock(&async_mtx_);
#ifndef MARIACHII_HOST_BUILD
        {
            const int want_prio = sched::g_deadline_budget.EffectiveStageAPrio(urgent);
            if (want_prio != cur_prio) {
                cur_prio = want_prio;
                (void)scePthreadSetprio(pthread_self(), cur_prio);
            }
        }
#endif
        ++compiled_since_trim;

        CompileQueuedPipeline(job, worker_ir_scratch.get());
    }
}

void ParallelRecorder::CompileQueuedPipeline(const AsyncCompileJob& job, shader::WorkerIrScratch* ir_scratch) {
            shader::ShaderEnvContext env_ctx{};
            env_ctx.fastmem_base = job.fastmem_base;
            env_ctx.translate_va = job.translate_va_ts;
            env_ctx.translate_user = job.user;
            env_ctx.tic_pool_ptr = job.tic_pool_ptr;
            env_ctx.tic_pool_gpu_va = job.tic_pool_gpu_va;
            env_ctx.depth_zero_to_one = ((job.draw_flags >> 10) & 1u) != 0;
            env_ctx.f2i_nan_indefinite = job.f2i_nan_indefinite;
            env_ctx.is_maxwell_sass = job.is_maxwell_sass;
            env_ctx.ir_scratch = ir_scratch;
            env_ctx.split_descriptor_sets = ((job.is_mesh || (job.gs_gpu_va == 0 && job.tcs_gpu_va == 0 && !job.has_xfb)) &&
                                             !job.is_maxwell_sass && ctx_ != nullptr &&
                                             ctx_->has_gpl_fast_link && ctx_->has_vk13_dyn_state &&
                                             ctx_->has_vertex_input_dynamic_state &&
                                             ctx_->has_eds3_blend && ctx_->has_eds3_color_write_mask &&
                                             ctx_->has_eds3_depth_clamp_enable && ctx_->has_eds3_alpha_to_coverage);
            env_ctx.y_negate = ((job.draw_flags >> 31) & 1u) != 0;
            env_ctx.viewport_scale_offset_enabled = job.vp_transform_enabled;
            env_ctx.abi.dynamic_vertex_input = ctx_ && ctx_->has_vertex_input_dynamic_state;
            env_ctx.abi.dynamic_blend = ctx_ && ctx_->has_eds3_color_blend_enable && ctx_->has_eds3_color_blend_equation;
            env_ctx.topology = job.topology;
            env_ctx.point_size = job.point_size;
            env_ctx.tess_params = job.tess_params;
            env_ctx.patch_vertices = job.patch_vertices;
            if (job.has_hle_draw_params) {
                env_ctx.has_hle_draw_params = true;
                env_ctx.hle_cb_bank = job.hle_cb_bank;
                env_ctx.hle_bv_off = job.hle_bv_off;
                env_ctx.hle_bi_off = job.hle_bi_off;
            }
            if (job.has_vtx_attribs) {
                env_ctx.has_vtx_attribs = true;
                std::memcpy(env_ctx.vtx_attrib_regs, job.vtx_attrib_regs, sizeof(env_ctx.vtx_attrib_regs));
            }
            if (job.has_xfb) {
                env_ctx.has_xfb = true;
                env_ctx.xfb_raster_discard = job.xfb_raster_discard;
                env_ctx.xfb_layout_hash = job.xfb_layout_hash;
                std::memcpy(env_ctx.xfb_stream, job.xfb_stream, sizeof(env_ctx.xfb_stream));
                std::memcpy(env_ctx.xfb_varying_count, job.xfb_varying_count, sizeof(env_ctx.xfb_varying_count));
                std::memcpy(env_ctx.xfb_stride, job.xfb_stride, sizeof(env_ctx.xfb_stride));
                std::memcpy(env_ctx.xfb_layout, job.xfb_layout, sizeof(env_ctx.xfb_layout));
            }
            const uint32_t st_lim = (job.tcs_gpu_va != 0ull) ? 5u : 3u;
            for (uint32_t st = 0; st < st_lim; ++st) {
                for (uint32_t cb = 0; cb < 18u; ++cb) {
                    if (job.cbuf_off[st][cb] != UINT32_MAX && job.cbuf_sz[st][cb] > 0u && job.cbuf_blob) {
                        env_ctx.cbuf_ptrs[st][cb] = job.cbuf_blob.get() + job.cbuf_off[st][cb];
                        env_ctx.cbuf_sizes[st][cb] = job.cbuf_sz[st][cb];
                    }
                }
            }
            if (job.is_maxwell_sass) {
                env_ctx.tex_cb_slot = (job.tex_cb_slot != 0u && job.tex_cb_slot < 18u) ? job.tex_cb_slot : 2u;
                env_ctx.has_tex_cb_slot = true;
            } else if (open_source_driver_) {
                env_ctx.is_proprietary_driver = false;
                if (env_ctx.cbuf_ptrs[0][17] != nullptr && job.tex_cb_slot != 2u) {
                    env_ctx.tex_cb_slot = job.tex_cb_slot;
                    env_ctx.has_tex_cb_slot = true;
                }
            }

            AsyncCompileResult res{};
            res.sw2_idx = job.sw2_idx;
            res.fs_gpu_va = job.fs_gpu_va;
            // Shader memory is acquired at pipeline creation. Sleeping once per
            // queued job here can hold the sealed frame for several seconds.
            if (job.is_mesh) {
                env_ctx.mesh_regs[0] = job.mesh_regs[0];
                env_ctx.mesh_regs[1] = job.mesh_regs[1];
                env_ctx.mesh_regs[2] = job.mesh_regs[2];
                if (job.has_mesh_prim_hdr) {
                    env_ctx.mesh_prim_hdr_ptr = job.mesh_prim_hdr;
                }
                res.log_vs_va = job.mesh_gpu_va;
                res.log_gs_va = job.task_gpu_va;
                res.hint_vs_key = job.mesh_gpu_va | 1ull;
                res.hint_gs_key = job.task_gpu_va;
                auto bundle = shader::CompileSwitch2MeshBundleToSpirv(
                    job.fastmem_base, job.task_cpu_va, job.task_gpu_va, job.mesh_cpu_va, job.mesh_gpu_va,
                    job.fs_cpu_va, job.fs_gpu_va, &env_ctx);
                if (bundle.ok) {
                    res.ok = pipe_cache_.ReflectSwitch2MeshPipeline(
                        job.task_gpu_va, job.mesh_gpu_va, job.fs_gpu_va, std::move(bundle), job.draw_flags,
                        job.target_fmt, job.att_cnt, job.cmask_packed, job.att_fmts,
                        job.has_rt_blend ? job.rt_blend : nullptr, job.stencil_st, job.eff_depth_fmt,
                        /*async_tag=*/true, &res.cp, &res.pending_aco, job.msaa_samples);
                    res.pending_aco.is_swapchain = job.is_swapchain;
                    res.has_pending_aco = res.ok;
                    if (!res.ok) {
                        if (dbg_state_) dbg_state_->RecordCompileFail(2u, job.mesh_gpu_va, job.fs_gpu_va, nullptr, "mesh_async_reflect_fail");
                        platform::Log("pipe_cache: Switch2 MESH(ASYNC) Reflect fail task=0x%llx mesh=0x%llx fs=0x%llx att=%u fmt=%u",
                                      static_cast<unsigned long long>(job.task_gpu_va),
                                      static_cast<unsigned long long>(job.mesh_gpu_va),
                                      static_cast<unsigned long long>(job.fs_gpu_va),
                                      job.att_cnt, static_cast<unsigned>(job.target_fmt));
                    }
                } else {
                    if (std::strstr(bundle.error, "bad_alloc") != nullptr) res.retry_transient = true;
                    if (dbg_state_) dbg_state_->RecordCompileFail(2u, job.mesh_gpu_va, job.fs_gpu_va, nullptr, bundle.error);
                    platform::Log("pipe_cache: Switch2 MESH(ASYNC) SPIR-V fail task=0x%llx mesh=0x%llx fs=0x%llx | %s",
                                  static_cast<unsigned long long>(job.task_gpu_va),
                                  static_cast<unsigned long long>(job.mesh_gpu_va),
                                  static_cast<unsigned long long>(job.fs_gpu_va), bundle.error);
                }
            } else {
                res.log_vs_va = job.vs_gpu_va;
                res.tcs_gpu_va = job.tcs_gpu_va;
                res.tes_gpu_va = job.tes_gpu_va;
                res.log_gs_va = job.gs_gpu_va;
                res.hint_vs_key = job.vs_gpu_va;
                res.hint_gs_key = job.gs_gpu_va;
                auto pair = shader::CompileSwitch2GraphicsPairToSpirv(
                    job.fastmem_base, job.vs_cpu_va, job.vs_gpu_va, job.fs_cpu_va, job.fs_gpu_va,
                    &env_ctx, job.gs_cpu_va, job.gs_gpu_va,
                    job.tcs_cpu_va, job.tcs_gpu_va, job.tes_cpu_va, job.tes_gpu_va);
                if (pair.ok) {
                    res.ok = pipe_cache_.ReflectSwitch2Pipeline(
                        job.vs_gpu_va, job.fs_gpu_va, std::move(pair),
                        job.has_vtx_attribs ? job.vtx_attrib_regs : nullptr,
                        job.has_vb_stride ? job.vb_stride : nullptr,
                        job.topology, job.draw_flags, job.target_fmt, job.att_cnt, job.inst_mask,
                        job.cmask_packed, job.att_fmts, job.has_rt_blend ? job.rt_blend : nullptr,
                        job.stencil_st, job.eff_depth_fmt, job.gs_gpu_va, /*async_tag=*/true,
                        &res.cp, &res.pending_aco,
                        job.tcs_gpu_va, job.tes_gpu_va, job.tess_params, job.patch_vertices, job.msaa_samples);
                    res.pending_aco.is_swapchain = job.is_swapchain;
                    res.has_pending_aco = res.ok;
                    if (!res.ok) {
                        if (dbg_state_) dbg_state_->RecordCompileFail(1u, job.vs_gpu_va, job.fs_gpu_va, nullptr, "gfx_async_reflect_fail");
                        platform::Log("pipe_cache: Switch2(ASYNC) Reflect fail vs=0x%llx gs=0x%llx fs=0x%llx att=%u fmt=%u",
                                      static_cast<unsigned long long>(job.vs_gpu_va),
                                      static_cast<unsigned long long>(job.gs_gpu_va),
                                      static_cast<unsigned long long>(job.fs_gpu_va),
                                      job.att_cnt, static_cast<unsigned>(job.target_fmt));
                    }
                } else {
                    if (std::strstr(pair.error, "bad_alloc") != nullptr) res.retry_transient = true;
                    if (dbg_state_) dbg_state_->RecordCompileFail(1u, job.vs_gpu_va, job.fs_gpu_va, nullptr, pair.error);
                    platform::Log("pipe_cache: Switch2(ASYNC) SPIR-V pair fail vs=0x%llx tcs=0x%llx tes=0x%llx gs=0x%llx fs=0x%llx | %s",
                                  static_cast<unsigned long long>(job.vs_gpu_va),
                                  static_cast<unsigned long long>(job.tcs_gpu_va),
                                  static_cast<unsigned long long>(job.tes_gpu_va),
                                  static_cast<unsigned long long>(job.gs_gpu_va),
                                  static_cast<unsigned long long>(job.fs_gpu_va), pair.error);
                }
            }

            pthread_mutex_lock(&async_mtx_);
            if (async_active_compilers_ > 0u) --async_active_compilers_;
            if (async_stop_) {
                pthread_mutex_unlock(&async_mtx_);
                if (res.ok) pipe_cache_.DestroyCompiledPipeline(res.cp);
                return;
            }
            async_completed_.push_back(std::move(res));
            async_has_completed_.store(true, std::memory_order_release);
            if (job.sync_required) {
                if (async_sync_outstanding_ > 0u) --async_sync_outstanding_;
            } else {
                if (async_bg_outstanding_ > 0u) --async_bg_outstanding_;
            }
            async_outstanding_atomic_.store(async_sync_outstanding_ + async_bg_outstanding_, std::memory_order_relaxed);
            if (async_sync_outstanding_ == 0u || (async_sync_outstanding_ + async_bg_outstanding_) == 0u) {
                pthread_cond_broadcast(&async_idle_);
            }
            if (!async_jobs_.empty() || !async_bg_jobs_.empty()) {
                pthread_cond_broadcast(&async_cv_);
            }
            pthread_mutex_unlock(&async_mtx_);
}

size_t ParallelRecorder::DrainCompletedAsyncPipelines(std::vector<AsyncPublishedPipe>* out_published,
                                                      AsyncDrainMode mode) {
    if (!async_workers_running_) return 0;
    if (mode == AsyncDrainMode::PollOnly && !async_has_completed_.load(std::memory_order_acquire)) {
        return 0;
    }
    std::vector<AsyncCompileResult> ready;
    pthread_mutex_lock(&async_mtx_);
    auto need_wait = [&]() -> bool {
        if (async_stop_) return false;
        if (mode == AsyncDrainMode::WaitSync) return async_sync_outstanding_ > 0u;
        if (mode == AsyncDrainMode::WaitAll) return (async_sync_outstanding_ + async_bg_outstanding_) > 0u;
        return false;
    };
    const bool promote_blocking = (mode != AsyncDrainMode::PollOnly) && need_wait();
    // A blocking drain also needs the background queue. The caller may not be
    // able to assist under memory pressure, so at least worker 0 must make progress.
    const bool promote_all = promote_blocking && mode == AsyncDrainMode::WaitAll;
    if (promote_all) {
        ++async_waiting_all_;
        pthread_cond_broadcast(&async_cv_);
    }
    sched::ScopedBlockingCompile blocking_guard(promote_blocking ? &sched::g_deadline_budget : nullptr);
    while (need_wait()) {
        bool assist_sync = !async_jobs_.empty();
        bool assist_bg = !assist_sync && (mode == AsyncDrainMode::WaitAll) && !async_bg_jobs_.empty();
        bool assist = assist_sync || assist_bg;
#ifndef MARIACHII_HOST_BUILD
        uint64_t free_dm = 0, largest = 0;
        if (assist) {
            assist = platform::MemoryAccount::QueryImageHeadroom(free_dm, &largest) &&
                     free_dm >= (256ull << 20);
        }
#endif
        if (!assist) {
            pthread_cond_wait(&async_idle_, &async_mtx_);
            continue;
        }
        AsyncCompileJob job = assist_sync ? std::move(async_jobs_.back()) : std::move(async_bg_jobs_.back());
        if (assist_sync) async_jobs_.pop_back();
        else async_bg_jobs_.pop_back();
        ++async_active_compilers_;
        pthread_mutex_unlock(&async_mtx_);
        CompileQueuedPipeline(job, sync_ir_scratch_.get());
        pthread_mutex_lock(&async_mtx_);
    }
    if (promote_all) --async_waiting_all_;
    if (!async_completed_.empty()) {
        ready.swap(async_completed_);
    }
    async_has_completed_.store(false, std::memory_order_release);
    pthread_mutex_unlock(&async_mtx_);
    // Keep pipeline IDs independent of worker completion order.
    OrderCompileBatch(ready, [](const auto& a, const auto& b) {
        return a.sw2_idx < b.sw2_idx;
    });
    size_t published_cnt = 0;
    for (auto& r : ready) {
        if (!r.ok) {
            // Transient failures retry at the sealed-frame join; other failures back off
            // exponentially instead of permanently poisoning the key at pipeline=0.
            if (r.retry_transient) sw2_pipes_.Retry(r.sw2_idx, wsi_frames_presented_);
            else sw2_pipes_.FailPermanent(r.sw2_idx);
            continue;
        }
        bool is_new = false;
        const auto* cp = pipe_cache_.PublishCompiledPipeline(
            std::move(r.cp), r.log_vs_va, r.log_gs_va, r.fs_gpu_va, /*async_tag=*/true, &is_new,
            r.tcs_gpu_va, r.tes_gpu_va);
        if (cp != nullptr) {
            if (is_new && r.has_pending_aco) {
                r.pending_aco.pipeline_id = cp->pipeline_id;
                pipe_cache_.EnqueuePendingAco(std::move(r.pending_aco));
            }
            sw2_pipes_.Publish(r.sw2_idx, cp->pipeline_id);
            if (out_published != nullptr) {
                out_published->push_back({cp->pipeline_id, r.hint_vs_key, r.hint_gs_key, r.fs_gpu_va});
            }
            ++published_cnt;
        } else {
            sw2_pipes_.Retry(r.sw2_idx, wsi_frames_presented_);
        }
    }
    return published_cnt;
}

void ParallelRecorder::EnsureBgAcoWorkersStarted() {
    if (bg_aco_workers_running_) return;
    pthread_mutex_lock(&bg_aco_mtx_);
    if (!bg_aco_workers_running_) {
        bg_aco_stop_ = false;
        pthread_attr_t attr{};
        pthread_attr_init(&attr);
        pthread_attr_setstacksize(&attr, 8u * 1024u * 1024u);
        for (uint32_t i = 0; i < kMaxBgAcoThreads; ++i) {
            bg_aco_thread_running_[i] = false;
            bg_aco_ctx_[i] = {this, i};
            if (pthread_create(&bg_aco_threads_[i], &attr, BgAcoWorkerEntry, &bg_aco_ctx_[i]) == 0) {
                bg_aco_thread_running_[i] = true;
                bg_aco_workers_running_ = true;
            }
        }
        pthread_attr_destroy(&attr);
    }
    pthread_mutex_unlock(&bg_aco_mtx_);
}

void ParallelRecorder::StopBgAcoWorkers() {
    pthread_mutex_lock(&bg_aco_mtx_);
    bg_aco_stop_ = true;
    bg_aco_jobs_.clear();
    bg_aco_tier1_jobs_.clear();
    pthread_cond_broadcast(&bg_aco_cv_);
    pthread_mutex_unlock(&bg_aco_mtx_);
    for (uint32_t i = 0; i < kMaxBgAcoThreads; ++i) {
        if (bg_aco_thread_running_[i]) {
            pthread_join(bg_aco_threads_[i], nullptr);
            bg_aco_thread_running_[i] = false;
        }
    }
    bg_aco_workers_running_ = false;
    early_aco_required_ = false;
    bg_aco_outstanding_ = 0u;
    bg_aco_outstanding_atomic_.store(0u, std::memory_order_relaxed);
    bg_aco_active_ = 0u;
    bg_aco_tier1_outstanding_ = 0u;
    bg_aco_tier1_active_ = 0u;
    for (auto& item : bg_aco_completed_) {
        if (item.ok) pipe_cache_.DestroyCompiledPipeline(item.built);
    }
    bg_aco_completed_.clear();
}

void ParallelRecorder::EnqueueTier1Upgrade(shader::PipelineCache::PendingAcoJob&& job) {
    if (!bg_aco_workers_running_ || !bg_aco_enabled_ || bg_aco_stop_.load(std::memory_order_relaxed)) {
        job.ReleaseCompiledInputs();
        return;
    }
#ifndef MARIACHII_HOST_BUILD
    uint64_t free_dm = 0, largest = 0;
    if (!platform::MemoryAccount::QueryImageHeadroom(free_dm, &largest) ||
        free_dm < (512ull << 20) || largest < (32ull << 20)) {
        job.ReleaseCompiledInputs();
        return;
    }
#endif
    job.allow_tier0 = false;
    job.is_tier1_upgrade = true;
    pthread_mutex_lock(&bg_aco_mtx_);
    if (!bg_aco_stop_ && bg_aco_tier1_outstanding_ < 64u) {
        bg_aco_tier1_jobs_.push_back(std::move(job));
        ++bg_aco_tier1_outstanding_;
        pthread_cond_broadcast(&bg_aco_cv_);
    } else {
        job.ReleaseCompiledInputs();
    }
    pthread_mutex_unlock(&bg_aco_mtx_);
}

void ParallelRecorder::SetBgAsyncAcoEnabled(bool enabled) {
    bg_aco_enabled_ = enabled;
    if (enabled && initialized_) {
        EnsureBgAcoWorkersStarted();
    }
}

size_t ParallelRecorder::BgAcoPendingCount() const {
    pthread_mutex_lock(&bg_aco_mtx_);
    const size_t n = bg_aco_outstanding_ + bg_aco_completed_.size();
    pthread_mutex_unlock(&bg_aco_mtx_);
    return n;
}

void* ParallelRecorder::BgAcoWorkerEntry(void* arg) {
    platform::ScopedSigAltStack sig_alt_stack;
    auto* ctx = static_cast<AsyncWorkerCtx*>(arg);
    ctx->owner->BgAcoWorkerLoop(ctx->id);
    return nullptr;
}

void ParallelRecorder::BgAcoWorkerLoop(uint32_t worker_id) {
#ifndef MARIACHII_HOST_BUILD
    // Keep background ACO workers strictly off CPU 5 (display) and off even guest CPUs {0,2,4,6,8,10}.
    // Priority stays at kPrioBgAco (620) in steady state and promotes to kPrioUrgentPromoted (385)
    // whenever a frame is blocked waiting on shader compilation.
    const uint64_t aff = sched::kBgAcoCpuMasks[worker_id % kMaxBgAcoThreads];
    int cur_prio = sched::g_deadline_budget.EffectiveBgAcoPrio();
    (void)scePthreadSetaffinity(pthread_self(), aff);
    (void)scePthreadSetprio(pthread_self(), cur_prio);
#else
    (void)worker_id;
#endif
    uint32_t compiled_since_trim = 0u;
    bool was_throttled = false;
    for (;;) {
        shader::PipelineCache::PendingAcoJob job{};
        bool from_tier1 = false;
        pthread_mutex_lock(&bg_aco_mtx_);
        for (;;) {
            if (bg_aco_stop_) break;
            const bool has_main = !bg_aco_jobs_.empty();
            const bool has_t1 = !has_main && !bg_aco_tier1_jobs_.empty() && !early_aco_required_;
            bool can_take = has_main || has_t1;
#ifndef MARIACHII_HOST_BUILD
            if (can_take && worker_id > 0u) {
                uint64_t free_dm = 0, largest = 0;
                uint32_t max_active = 1u;
                if (platform::MemoryAccount::QueryImageHeadroom(free_dm, &largest)) {
                    if (has_t1) {
                        max_active = (free_dm >= (512ull << 20) && largest >= (32ull << 20)) ? 2u : 1u;
                    } else if (free_dm >= (512ull << 20) && largest >= (32ull << 20)) {
                        max_active = kMaxBgAcoThreads;
                    } else if (free_dm >= (320ull << 20) && largest >= (16ull << 20)) {
                        max_active = 2u;
                    }
                }
                if ((bg_aco_active_ + bg_aco_tier1_active_) >= max_active) can_take = false;
            }
#endif
            if (can_take) {
                const bool blocking_now =
                    sched::g_deadline_budget.blocking_compile_active.load(std::memory_order_acquire) != 0u;
                if (has_t1 && (blocking_now ||
                               sched::g_deadline_budget.ShouldThrottleBackground(platform::NowNs(), was_throttled))) {
                    was_throttled = true;
                    pthread_mutex_unlock(&bg_aco_mtx_);
                    const timespec pause_ts{0, 2'000'000L};
                    nanosleep(&pause_ts, nullptr);
                    pthread_mutex_lock(&bg_aco_mtx_);
                    continue;
                }
                if (!has_t1 && !blocking_now && !early_aco_required_ &&
                    sched::g_deadline_budget.ShouldThrottleBackground(platform::NowNs(), was_throttled)) {
                    was_throttled = true;
                    pthread_mutex_unlock(&bg_aco_mtx_);
                    const timespec pause_ts{0, 1'000'000L};
                    nanosleep(&pause_ts, nullptr);
                    pthread_mutex_lock(&bg_aco_mtx_);
                    continue;
                }
                was_throttled = false;
                from_tier1 = has_t1;
                break;
            }
            if (compiled_since_trim >= 4u) {
                compiled_since_trim = 0u;
                pthread_mutex_unlock(&bg_aco_mtx_);
#ifndef MARIACHII_HOST_BUILD
                (void)scePthreadSetprio(pthread_self(), 715);
                ps5_heap_trim();
                (void)scePthreadSetprio(pthread_self(), cur_prio);
#endif
                pthread_mutex_lock(&bg_aco_mtx_);
                continue;
            }
            pthread_cond_wait(&bg_aco_cv_, &bg_aco_mtx_);
        }
        if (bg_aco_stop_) {
            pthread_mutex_unlock(&bg_aco_mtx_);
            break;
        }
        if (from_tier1) {
            job = std::move(bg_aco_tier1_jobs_.front());
            bg_aco_tier1_jobs_.pop_front();
            ++bg_aco_tier1_active_;
        } else {
            job = std::move(bg_aco_jobs_.front());
            bg_aco_jobs_.pop_front();
            ++bg_aco_active_;
        }
#ifndef MARIACHII_HOST_BUILD
        const bool required = !from_tier1 && early_aco_required_;
#endif
        pthread_mutex_unlock(&bg_aco_mtx_);
#ifndef MARIACHII_HOST_BUILD
        {
            const int want_prio = required ? sched::kPrioUrgentPromoted
                                           : sched::g_deadline_budget.EffectiveBgAcoPrio();
            if (want_prio != cur_prio) {
                cur_prio = want_prio;
                (void)scePthreadSetprio(pthread_self(), cur_prio);
            }
        }
#endif
        ++compiled_since_trim;

        shader::CompiledPipeline built{};
        bool toom = false;
        cpu_trace::Span compile(cpu_trace::Work::Compile, worker_id);
        const bool ok = pipe_cache_.CompilePendingAco(job, &built, &toom);
        if (ok) {
            if (!built.is_tier0 || from_tier1) {
                job.ReleaseCompiledInputs();
            }
            if (!from_tier1) shader::RecordAsyncCompletedPso();
        }

        pthread_mutex_lock(&bg_aco_mtx_);
        if (from_tier1) {
            if (bg_aco_tier1_active_ > 0u) --bg_aco_tier1_active_;
            if (bg_aco_tier1_outstanding_ > 0u) --bg_aco_tier1_outstanding_;
        } else {
            if (bg_aco_active_ > 0u) --bg_aco_active_;
            if (bg_aco_outstanding_ > 0u) --bg_aco_outstanding_;
            bg_aco_outstanding_atomic_.store(bg_aco_outstanding_, std::memory_order_relaxed);
        }
        if (bg_aco_stop_) {
            pthread_mutex_unlock(&bg_aco_mtx_);
            if (ok) pipe_cache_.DestroyCompiledPipeline(built);
            return;
        }
        bg_aco_completed_.push_back({std::move(job), std::move(built), ok, toom});
        pthread_cond_broadcast(&bg_aco_cv_);
        pthread_mutex_unlock(&bg_aco_mtx_);
    }
}

void ParallelRecorder::DrainCompletedBgAco() {
    if (!bg_aco_workers_running_) return;
    std::vector<BgAcoCompleted> ready;
    pthread_mutex_lock(&bg_aco_mtx_);
    if (!bg_aco_completed_.empty()) {
        ready.swap(bg_aco_completed_);
    }
    pthread_mutex_unlock(&bg_aco_mtx_);
    for (auto& item : ready) {
        const bool need_t1 = item.ok && item.built.is_tier0 && !item.job.is_tier1_upgrade;
        if (need_t1) {
            shader::PipelineCache::PendingAcoJob upgrade_job = std::move(item.job);
            shader::PipelineCache::PendingAcoJob commit_meta{};
            commit_meta.kind = upgrade_job.kind;
            commit_meta.pipeline_id = upgrade_job.pipeline_id;
            commit_meta.vs_gpu_va = upgrade_job.vs_gpu_va;
            commit_meta.tcs_gpu_va = upgrade_job.tcs_gpu_va;
            commit_meta.tes_gpu_va = upgrade_job.tes_gpu_va;
            commit_meta.gs_gpu_va = upgrade_job.gs_gpu_va;
            commit_meta.fs_gpu_va = upgrade_job.fs_gpu_va;
            commit_meta.async_tag = upgrade_job.async_tag;
            std::memcpy(commit_meta.workgroup, upgrade_job.workgroup, sizeof(commit_meta.workgroup));
            pipe_cache_.CommitPendingAco(std::move(commit_meta), std::move(item.built), true, false);
            EnqueueTier1Upgrade(std::move(upgrade_job));
        } else {
            pipe_cache_.CommitPendingAco(std::move(item.job), std::move(item.built), item.ok, item.transient_oom);
        }
    }
}

uint32_t ParallelRecorder::InvalidateShaderByVa(uint64_t gpu_va, uint32_t* out_gfx_evicted) {
    if (out_gfx_evicted) *out_gfx_evicted = 0u;
    if (!initialized_ || gpu_va == 0ull) return 0u;
    // Drain all in-flight GPU work before destroying Vulkan pipeline objects.
    CompleteSlotFence(0u);
    CompleteSlotFence(1u);
    WaitAllInFlight();
    // Drain Stage A async compilers so no in-flight compile publishes a stale PSO afterwards.
    if (async_workers_running_) {
        (void)DrainCompletedAsyncPipelines(nullptr, AsyncDrainMode::WaitAll);
    }
    // Cancel queued matching bg_aco jobs and wait for any active bg_aco worker before destroying PSOs.
    const bool all = (gpu_va == UINT64_MAX);
    if (bg_aco_workers_running_) {
        pthread_mutex_lock(&bg_aco_mtx_);
        if (!bg_aco_jobs_.empty()) {
            size_t dropped = 0u;
            std::deque<shader::PipelineCache::PendingAcoJob> kept;
            while (!bg_aco_jobs_.empty()) {
                auto j = std::move(bg_aco_jobs_.front());
                bg_aco_jobs_.pop_front();
                const bool match = all || (j.vs_gpu_va == gpu_va) || (j.tcs_gpu_va == gpu_va) ||
                                   (j.tes_gpu_va == gpu_va) || (j.gs_gpu_va == gpu_va) ||
                                   (j.fs_gpu_va == gpu_va);
                if (match) ++dropped;
                else kept.push_back(std::move(j));
            }
            bg_aco_jobs_.swap(kept);
            if (bg_aco_outstanding_ >= dropped) bg_aco_outstanding_ -= static_cast<uint32_t>(dropped);
            else bg_aco_outstanding_ = 0u;
            bg_aco_outstanding_atomic_.store(bg_aco_outstanding_, std::memory_order_release);
        }
        if (!bg_aco_tier1_jobs_.empty()) {
            size_t dropped_t1 = 0u;
            std::deque<shader::PipelineCache::PendingAcoJob> kept_t1;
            while (!bg_aco_tier1_jobs_.empty()) {
                auto j = std::move(bg_aco_tier1_jobs_.front());
                bg_aco_tier1_jobs_.pop_front();
                const bool match = all || (j.vs_gpu_va == gpu_va) || (j.tcs_gpu_va == gpu_va) ||
                                   (j.tes_gpu_va == gpu_va) || (j.gs_gpu_va == gpu_va) ||
                                   (j.fs_gpu_va == gpu_va);
                if (match) ++dropped_t1;
                else kept_t1.push_back(std::move(j));
            }
            bg_aco_tier1_jobs_.swap(kept_t1);
            if (bg_aco_tier1_outstanding_ >= dropped_t1) bg_aco_tier1_outstanding_ -= static_cast<uint32_t>(dropped_t1);
            else bg_aco_tier1_outstanding_ = 0u;
        }
        while ((bg_aco_active_ > 0u || bg_aco_tier1_active_ > 0u) && !bg_aco_stop_)
            pthread_cond_wait(&bg_aco_cv_, &bg_aco_mtx_);
        pthread_mutex_unlock(&bg_aco_mtx_);
        DrainCompletedBgAco();
    }
    pipe_cache_.AdvanceRetireEpoch(UINT64_MAX);
    // Selectively remove only matching L1 entries BEFORE pipe_cache_.InvalidateShaderByVa clears
    // CompiledPipeline stage VAs (covers vs/tcs/tes/gs/fs and mesh/task stored in vs/gs fields).
    uint32_t removed_sw2_gfx = 0u;
    if (all) {
        sw2_pipes_.Reset();
        sw2_compute_pipes_.clear();
        sw2_compute_pipe_hash_.assign(kSw2ComputePipeHashBuckets, -1);
        shader_code_stamps_.clear();
        shader_cpu_spans_.clear();
        shader_gva_spans_.clear();
        shader_exact_gva_spans_.clear();
        shader_gva_min_ = UINT64_MAX;
        shader_gva_max_ = 0ull;
        shader_range_dirty_ = false;
    } else {
        removed_sw2_gfx = sw2_pipes_.RemoveIf([&](const PipelineIndex::Key& key, uint32_t pid) -> bool {
            if (key.vs == gpu_va || key.fs == gpu_va) return true;
            if (pid == 0u) return true;
            const auto* cp = pipe_cache_.FindById(pid);
            if (!cp) return true;
            return cp->vs_gpu_va == gpu_va || cp->tcs_gpu_va == gpu_va ||
                   cp->tes_gpu_va == gpu_va || cp->gs_gpu_va == gpu_va ||
                   cp->fs_gpu_va == gpu_va;
        });
        size_t cs_write = 0u;
        bool cs_removed = false;
        for (size_t i = 0u; i < sw2_compute_pipes_.size(); ++i) {
            if (sw2_compute_pipes_[i].cs_va == gpu_va) {
                cs_removed = true;
            } else {
                if (cs_write != i) sw2_compute_pipes_[cs_write] = std::move(sw2_compute_pipes_[i]);
                ++cs_write;
            }
        }
        if (cs_removed) {
            sw2_compute_pipes_.resize(cs_write);
            size_t cap = kSw2ComputePipeHashBuckets;
            while (sw2_compute_pipes_.size() * 2u >= cap) cap *= 2u;
            sw2_compute_pipe_hash_.assign(cap, -1);
            const size_t mask = cap - 1u;
            for (int32_t ei = 0; ei < static_cast<int32_t>(sw2_compute_pipes_.size()); ++ei) {
                const auto& se = sw2_compute_pipes_[static_cast<size_t>(ei)];
                size_t slot = static_cast<size_t>(HashComputePipeKey(se.cs_va, se.wg_key, se.shared_mem)) & mask;
                while (sw2_compute_pipe_hash_[slot] >= 0) {
                    slot = (slot + 1u) & mask;
                }
                sw2_compute_pipe_hash_[slot] = ei;
            }
        }
        if (shader_code_stamps_.erase(gpu_va) > 0u) {
            shader_exact_gva_spans_.clear();
            for (const auto& kv : shader_code_stamps_) {
                AddExactShaderSpan(shader_exact_gva_spans_, kv.second.gpu_va, kv.second.gpu_va + kv.second.bytes);
            }
        }
    }
    uint32_t pipe_gfx_evicted = 0u;
    const uint32_t evicted = pipe_cache_.InvalidateShaderByVa(gpu_va, &pipe_gfx_evicted);
    if (out_gfx_evicted) {
        *out_gfx_evicted = all ? std::max(pipe_gfx_evicted, 1u) : std::max(pipe_gfx_evicted, removed_sw2_gfx);
    }
    return evicted;
}

namespace {
static uint64_t HashShaderCodeAtVa(const uint8_t* fastmem_base, uint64_t gpu_va, uint64_t first_cpu_va,
                                   ParallelRecorder::TranslateVaFn translate_va, void* user,
                                   uint32_t max_bytes, uint32_t* out_bytes,
                                   bool* out_cpu_contiguous = nullptr,
                                   std::vector<std::pair<uint64_t, uint64_t>>* out_cpu_chunks = nullptr,
                                   SafeReadGuestCpuFn safe_read = nullptr,
                                   void* safe_read_user = nullptr) {
    if (out_bytes) *out_bytes = 0u;
    if (out_cpu_contiguous) *out_cpu_contiguous = true;
    if (!fastmem_base || first_cpu_va < 0x100000ull || first_cpu_va >= 0x4000000000ull || max_bytes == 0u) {
        return 0ull;
    }
    uint64_t h = 0xCBF29CE484222325ull;
    uint32_t done = 0u;
    uint8_t page_buf[4096];
    while (done < max_bytes) {
        const uint64_t gva = gpu_va + done;
        const uint64_t cva = (done == 0u) ? first_cpu_va
                                          : (translate_va ? translate_va(gva, user) : 0ull);
        if (cva < 0x100000ull || cva >= 0x4000000000ull) break;
        if (out_cpu_contiguous && cva != first_cpu_va + done) *out_cpu_contiguous = false;
        const uint32_t pg_rem = static_cast<uint32_t>(0x1000ull - (cva & 0xFFFull));
        const uint32_t chunk = std::min(max_bytes - done, pg_rem);
        if (out_cpu_chunks) {
            out_cpu_chunks->emplace_back(cva & ~0xFFFull, (cva + chunk + 0xFFFull) & ~0xFFFull);
        }
        const uint8_t* p = fastmem_base + cva;
        if (safe_read != nullptr) {
            if (!SafeReadGuestCpuBytes(fastmem_base, cva, page_buf, chunk, safe_read, safe_read_user)) break;
            p = page_buf;
        }
        uint32_t i = 0u;
        while (i + 8u <= chunk) {
            uint64_t w = 0ull;
            std::memcpy(&w, p + i, 8u);
            h ^= w;
            h *= 0x100000001B3ull;
            i += 8u;
        }
        while (i < chunk) {
            h ^= static_cast<uint64_t>(p[i]);
            h *= 0x100000001B3ull;
            ++i;
        }
        done += chunk;
        if (!translate_va) break;
    }
    h ^= static_cast<uint64_t>(done) * 0x9E3779B97F4A7C15ull;
    h ^= h >> 33;
    h *= 0xFF51AFD7ED558CCDull;
    h ^= h >> 33;
    if (out_bytes) *out_bytes = done;
    return h;
}
} // namespace

void ParallelRecorder::RecordShaderCodeStamp(uint64_t gpu_va, uint64_t cpu_va, const uint8_t* fastmem_base,
                                             TranslateVaFn translate_va, void* user,
                                             bool is_compute, bool is_maxwell) {
    if (gpu_va == 0ull || !fastmem_base || cpu_va < 0x100000ull || cpu_va >= 0x4000000000ull) return;
    const size_t measured = shader::native_cache::MeasureShaderProgramBytesPaged(
        fastmem_base, gpu_va, cpu_va, translate_va, user, is_compute, is_maxwell);
    const uint32_t hash_len = (measured > 0u) ? static_cast<uint32_t>(measured) : 2048u;
    uint32_t hashed = 0u;
    bool cpu_contiguous = true;
    std::vector<std::pair<uint64_t, uint64_t>> cpu_chunks;
    const uint64_t h = HashShaderCodeAtVa(fastmem_base, gpu_va, cpu_va, translate_va, user,
                                          hash_len, &hashed, &cpu_contiguous, &cpu_chunks,
                                          safe_read_guest_cpu_, safe_read_guest_cpu_user_);
    if (hashed == 0u) return;
    shader_code_stamps_[gpu_va] = ShaderCodeStamp{gpu_va, cpu_va, h, hashed, cpu_contiguous};
    if (gpu_va < shader_gva_min_) shader_gva_min_ = gpu_va;
    if (gpu_va + hashed > shader_gva_max_) shader_gva_max_ = gpu_va + hashed;
    AddMergedShaderSpan(shader_gva_spans_, gpu_va & ~0xFFFull, (gpu_va + hashed + 0xFFFull) & ~0xFFFull);
    AddExactShaderSpan(shader_exact_gva_spans_, gpu_va, gpu_va + hashed);
    for (const auto& cc : cpu_chunks) {
        AddMergedShaderSpan(shader_cpu_spans_, cc.first, cc.second);
    }
}

uint32_t ParallelRecorder::VerifyCachedShaders(const uint8_t* fastmem_base, TranslateVaFn translate_va,
                                               void* user, bool force_check, uint32_t* out_gfx_evicted) {
    if (out_gfx_evicted) *out_gfx_evicted = 0u;
    if (shader_code_stamps_.empty() || !fastmem_base) {
        shader_range_dirty_ = false;
        shader_cache_inval_requested_ = false;
        last_verified_shader_tlb_epoch_ = cur_tlb_epoch_;
        return 0u;
    }
    const bool tlb_changed = (cur_tlb_epoch_ != last_verified_shader_tlb_epoch_);
    const bool range_dirty = shader_range_dirty_ || tlb_changed ||
                             ((force_check || shader_cache_inval_requested_) && !HasDirtyPageTracking());
    shader_range_dirty_ = false;
    shader_cache_inval_requested_ = false;
    last_verified_shader_tlb_epoch_ = cur_tlb_epoch_;
    bool any_span_dirty = false;
    if (!range_dirty && HasDirtyPageTracking()) {
        for (const auto& sp : shader_cpu_spans_) {
            if (sp.second > sp.first && IsCpuDirtyPageRange(sp.first, sp.second - sp.first)) {
                any_span_dirty = true;
                break;
            }
        }
    }
    if (!range_dirty && !any_span_dirty) return 0u;
    std::vector<uint64_t> changed;
    for (const auto& kv : shader_code_stamps_) {
        const auto& st = kv.second;
        if (!range_dirty && HasDirtyPageTracking() && st.cpu_contiguous &&
            !IsCpuDirtyPageRange(st.cpu_va, st.bytes)) {
            continue;
        }
        const uint64_t cur_cpu = translate_va ? translate_va(st.gpu_va, user) : st.cpu_va;
        if (cur_cpu != st.cpu_va) {
            changed.push_back(st.gpu_va);
            continue;
        }
        uint32_t hashed = 0u;
        const uint64_t cur_h = HashShaderCodeAtVa(fastmem_base, st.gpu_va, cur_cpu, translate_va, user, st.bytes, &hashed,
                                                  nullptr, nullptr, safe_read_guest_cpu_, safe_read_guest_cpu_user_);
        if (hashed != st.bytes || cur_h != st.hash) {
            changed.push_back(st.gpu_va);
        }
    }
    uint32_t total_evicted = 0u;
    uint32_t total_gfx_evicted = 0u;
    for (uint64_t gva : changed) {
        uint32_t g_ev = 0u;
        total_evicted += InvalidateShaderByVa(gva, &g_ev);
        total_gfx_evicted += g_ev;
    }
    if (out_gfx_evicted) *out_gfx_evicted = total_gfx_evicted;
    return total_evicted;
}

void ParallelRecorder::BeginPendingPipelineBuilds() {
    if (!pipe_cache_.HasPendingAco() || !bg_aco_workers_running_ || !bg_aco_enabled_ ||
        !HOT_PARAM(pso_early_compile) || !HOT_PARAM(pso_zero_omission)) return;
#ifndef MARIACHII_PUBLIC_BUILD
    if (MARIACHII_HOT_HAS_ACTIVE(hot::HotSlot::ShaderPolicy)) return;
#endif
#ifndef MARIACHII_HOST_BUILD
    uint64_t free_dm = 0, largest = 0;
    if (!platform::MemoryAccount::QueryImageHeadroom(free_dm, &largest) ||
        free_dm < (384ull << 20) || largest < (16ull << 20)) return;
#endif
    // Only immutable, reflected builds leave the owner. Reserve the tail for
    // the foreground pool so the background queue never grows with scene size.
    constexpr uint32_t limit = kMaxBgAcoThreads * 4u;
    if (bg_aco_outstanding_atomic_.load(std::memory_order_relaxed) >= limit) return;
    auto& jobs = pipe_cache_.EarlyAcoQueue();
    SortAcoJobs(jobs);
    const bool use_tier0 = bg_aco_enabled_ && bg_aco_workers_running_ && (HOT_PARAM(pso_tier0_fast) != 0u);
    size_t sent = 0;
    pthread_mutex_lock(&bg_aco_mtx_);
    if (!bg_aco_stop_) {
        while (sent < jobs.size() && bg_aco_outstanding_ < limit) {
            jobs[sent].allow_tier0 = use_tier0;
            bg_aco_jobs_.push_back(std::move(jobs[sent++]));
            ++bg_aco_outstanding_;
        }
        if (sent) {
            early_aco_required_ = true;
            bg_aco_outstanding_atomic_.store(bg_aco_outstanding_, std::memory_order_release);
            pthread_cond_broadcast(&bg_aco_cv_);
        }
    }
    pthread_mutex_unlock(&bg_aco_mtx_);
    if (sent) jobs.erase(jobs.begin(), jobs.begin() + sent);
}

void ParallelRecorder::FinalizePendingPipelines(uint32_t frame_draws) {
    if (frame_draws >= 120u) {
        if (steady_3d_frames_ < 1000000u) ++steady_3d_frames_;
    } else {
        steady_3d_frames_ = 0u;
    }
    FinishRequiredBuilds();
}

uint64_t ParallelRecorder::SeparateColdBuildsFromUploads() {
#ifndef MARIACHII_HOST_BUILD
    const size_t count = pipe_cache_.PendingAcoCount() +
        (early_aco_required_ ? bg_aco_outstanding_atomic_.load(std::memory_order_acquire) : 0u);
    if (!count || !HOT_PARAM(pso_zero_omission)) return 0;
    uint64_t available = 0, largest = 0;
    if (platform::MemoryAccount::QueryImageHeadroom(available, &largest) &&
        !SeparateCompilerPeak(count, available, largest)) return 0;
    // Constants have joined. No other task owns the foreground worker pool.
    // The usual finalization point still owns late arrivals and retries.
    const uint64_t start_ns = platform::NowNs();
    FinishRequiredBuilds();
    if (count >= 16u) {
        ps5_heap_trim();
        uint64_t after = 0;
        platform::MemoryAccount::QueryImageHeadroom(after);
        platform::Log("gpu_rec: cold compile peak jobs=%zu dm=%llu->%llu MiB time=%.2f ms",
                      count, static_cast<unsigned long long>(available >> 20),
                      static_cast<unsigned long long>(after >> 20),
                      static_cast<double>(platform::NowNs() - start_ns) * 1e-6);
    }
    return platform::NowNs() - start_ns;
#else
    return 0;
#endif
}

void ParallelRecorder::FinishRequiredBuilds() {
    // Commit finished pipelines on the owner before the recording workers wake.
    DrainCompletedBgAco();
    // An in-flight batch retains its join even across a live policy change.
    const bool required = early_aco_required_;
    uint32_t early_active = 0;
    if (required) {
        std::deque<shader::PipelineCache::PendingAcoJob> unstarted;
        pthread_mutex_lock(&bg_aco_mtx_);
        early_aco_required_ = false;
        unstarted.swap(bg_aco_jobs_);
        early_active = bg_aco_active_;
        bg_aco_outstanding_ -= static_cast<uint32_t>(unstarted.size());
        bg_aco_outstanding_atomic_.store(bg_aco_outstanding_, std::memory_order_release);
        pthread_mutex_unlock(&bg_aco_mtx_);
        for (auto& j : unstarted) pipe_cache_.EnqueuePendingAco(std::move(j));
    }
    const bool zero_omit = required || (HOT_PARAM(pso_zero_omission) != 0u);
    const uint32_t promote_ms = HOT_PARAM(pso_async_promote_ms);
    auto promote_pending_bg = [&]() {
        if (required) {
            sched::ScopedBlockingCompile blocking_guard(early_active ? &sched::g_deadline_budget : nullptr);
            pthread_mutex_lock(&bg_aco_mtx_);
            while (bg_aco_active_ && !bg_aco_stop_) pthread_cond_wait(&bg_aco_cv_, &bg_aco_mtx_);
            pthread_mutex_unlock(&bg_aco_mtx_);
            // A worker can finish between the first drain and the queue transfer.
            DrainCompletedBgAco();
            return;
        }
        if ((!zero_omit && promote_ms == 0u) || !bg_aco_workers_running_ ||
            bg_aco_outstanding_atomic_.load(std::memory_order_relaxed) == 0u) {
            return;
        }
        sched::ScopedBlockingCompile blocking_guard(&sched::g_deadline_budget);
        const uint64_t deadline_ns = platform::NowNs() + static_cast<uint64_t>(promote_ms) * 1'000'000ull;
        while ((zero_omit || platform::NowNs() < deadline_ns) &&
               bg_aco_outstanding_atomic_.load(std::memory_order_acquire) > 0u) {
            shader::PipelineCache::PendingAcoJob pjob{};
            bool popped = false;
            pthread_mutex_lock(&bg_aco_mtx_);
            if (!bg_aco_jobs_.empty()) {
                pjob = std::move(bg_aco_jobs_.front());
                bg_aco_jobs_.pop_front();
                popped = true;
            }
            pthread_mutex_unlock(&bg_aco_mtx_);
            if (popped) {
                shader::CompiledPipeline built{};
                bool toom = false;
                const bool ok = pipe_cache_.CompilePendingAco(pjob, &built, &toom);
                if (ok) shader::RecordAsyncCompletedPso();
                pipe_cache_.CommitPendingAco(std::move(pjob), std::move(built), ok, toom);
                pthread_mutex_lock(&bg_aco_mtx_);
                if (bg_aco_outstanding_ > 0u) --bg_aco_outstanding_;
                bg_aco_outstanding_atomic_.store(bg_aco_outstanding_, std::memory_order_release);
                pthread_mutex_unlock(&bg_aco_mtx_);
            } else {
                DrainCompletedBgAco();
                if (bg_aco_outstanding_atomic_.load(std::memory_order_acquire) == 0u) break;
                const timespec ts{0, 250'000L};
                nanosleep(&ts, nullptr);
            }
        }
        DrainCompletedBgAco();
    };
    if (!pipe_cache_.HasPendingAco()) {
        promote_pending_bg();
        return;
    }
    auto jobs = pipe_cache_.TakePendingAcoJobs();
    if (jobs.empty()) {
        promote_pending_bg();
        return;
    }

    std::vector<shader::PipelineCache::PendingAcoJob> bg_batch;
    const bool allow_bg = bg_aco_enabled_ && bg_aco_workers_running_ && (steady_3d_frames_ >= 6u);
    size_t bg_cur_outstanding = 0u;
    if (allow_bg) {
        pthread_mutex_lock(&bg_aco_mtx_);
        bg_cur_outstanding = bg_aco_outstanding_;
        pthread_mutex_unlock(&bg_aco_mtx_);
    }
    bool classify = !zero_omit && allow_bg;
#ifndef MARIACHII_PUBLIC_BUILD
    classify |= MARIACHII_HOT_HAS_ACTIVE(hot::HotSlot::ShaderPolicy);
#endif
    size_t kept = 0;
    if (classify) for (auto& job : jobs) {
        bool defer_bg = false;
        const bool is_color_or_depth =
            (job.color_att_count > 0u) || (job.depth_fmt != VK_FORMAT_UNDEFINED);
        const auto* cp = pipe_cache_.FindById(job.pipeline_id);
        const bool gpl_ready = (job.kind == shader::PipelineCache::PendingAcoKind::Graphics) &&
                               pipe_cache_.IsGplFastLinkReady(job);
        if (!zero_omit && allow_bg && (bg_cur_outstanding + bg_batch.size()) < 128u && !job.is_swapchain &&
            is_color_or_depth) {
            if (cp != nullptr && !cp->has_ssbo_write) {
                if (job.kind == shader::PipelineCache::PendingAcoKind::Graphics &&
                    job.gs_gpu_va == 0ull && job.tcs_gpu_va == 0ull &&
                    ((job.color_att_count > 0u && !job.gfx_pair.fs_spirv.empty()) ||
                     (job.color_att_count == 0u && job.depth_fmt != VK_FORMAT_UNDEFINED)) &&
                    !job.gfx_pair.uses_render_area && !job.gfx_pair.uses_rescaling &&
                    !job.gfx_pair.xfb_raster_discard && job.gfx_pair.xfb_layout_hash == 0ull &&
                    !job.gfx_pair.ptr_list_fill.valid && !gpl_ready) {
                    defer_bg = true;
                } else if (job.kind == shader::PipelineCache::PendingAcoKind::Mesh &&
                           ((job.color_att_count > 0u && !job.mesh_bundle.fs_spirv.empty()) ||
                            (job.color_att_count == 0u && job.depth_fmt != VK_FORMAT_UNDEFINED)) &&
                           !job.mesh_bundle.uses_render_area && !job.mesh_bundle.uses_rescaling) {
                    defer_bg = true;
                }
            }
        }
#ifndef MARIACHII_PUBLIC_BUILD
        if (MARIACHII_HOT_HAS_ACTIVE(hot::HotSlot::ShaderPolicy)) {
            uint32_t sflags = 0u;
            if (cp != nullptr && cp->has_ssbo_write) sflags |= hot::kHotShaderFlagHasSsboWrite;
            if (gpl_ready) sflags |= hot::kHotShaderFlagGplReady;
            if (job.kind == shader::PipelineCache::PendingAcoKind::Mesh) sflags |= hot::kHotShaderFlagIsMesh;
            bool hot_ok = false;
            uint32_t decision = 0u;
            MARIACHII_HOT_CALL_GUARDED(hot::HotSlot::ShaderPolicy, hot::HotShaderOps,
                                       hot::HotReaderId::RenderThread, should_defer_bg_aco,
                                       hot_ok, decision, job.vs_gpu_va, job.fs_gpu_va,
                                       job.color_att_count, sflags);
            if (hot_ok) {
                if (decision == 1u) {
                    defer_bg = false;
                } else if (decision == 2u && !zero_omit && allow_bg && !job.is_swapchain && is_color_or_depth &&
                           cp != nullptr && !cp->has_ssbo_write) {
                    defer_bg = true;
                }
            }
        }
#endif
        if (defer_bg) {
            bg_batch.push_back(std::move(job));
        } else {
            if (&jobs[kept] != &job) jobs[kept] = std::move(job);
            ++kept;
        }
    }
    if (classify) jobs.resize(kept);
    if (!bg_batch.empty()) {
        pthread_mutex_lock(&bg_aco_mtx_);
        if (!bg_aco_stop_) {
            for (auto& bj : bg_batch) {
                bg_aco_jobs_.push_back(std::move(bj));
                ++bg_aco_outstanding_;
            }
            bg_aco_outstanding_atomic_.store(bg_aco_outstanding_, std::memory_order_relaxed);
            pthread_cond_broadcast(&bg_aco_cv_);
        } else {
            for (auto& bj : bg_batch) jobs.push_back(std::move(bj));
        }
        pthread_mutex_unlock(&bg_aco_mtx_);
    }

    const uint32_t nj = static_cast<uint32_t>(jobs.size());
    if (nj == 0u) {
        promote_pending_bg();
        return;
    }

    // Signal active foreground shader compilation so GPU syncpoint waits do not spuriously
    // time out during multi-second cold-cache RADV ACO builds.
    sched::ScopedBlockingCompile fg_compile_guard(&sched::g_deadline_budget);

    // LPT (Longest Processing Time First) scheduling: start the largest SPIR-V shaders (e.g.
    // multi-megabyte HMMA compute shaders or 200 KB material shaders) immediately on Worker 0
    // so parallel CCX-1 workers finish smaller shaders concurrently without a tail stall.
    SortAcoJobs(jobs);
    const bool use_tier0 = bg_aco_enabled_ && bg_aco_workers_running_ && (HOT_PARAM(pso_tier0_fast) != 0u);
    for (auto& j : jobs) j.allow_tier0 = use_tier0;
    uint32_t max_w = kMaxWorkers;
#ifndef MARIACHII_HOST_BUILD
    uint64_t free_dm = 0, largest = 0;
    if (platform::MemoryAccount::QueryImageHeadroom(free_dm, &largest)) {
        max_w = ForegroundCompilerLimit(max_w, free_dm, largest);
    } else {
        max_w = 1u;
    }
#endif
    if (early_active && max_w < kMaxWorkers)
        max_w = max_w > early_active ? max_w - early_active : 1u;

    // Phase 1 (Decoupled GPL stage-library compilation): extract all unique uncached VS/FS/Mesh
    // stage libraries sorted LPT-first and compile them concurrently across max_w workers so
    // even a single cold {VS,FS} pipeline compiles both stages simultaneously and multi-pipeline
    // bursts sharing a VS or FS never stall peer workers on gpl_inflight_* condvars.
    if (max_w >= 2u) {
        std::vector<shader::PipelineCache::GplStageTask> stage_tasks;
        pipe_cache_.CollectUniqueGplStageTasks(jobs.data(), nj, &stage_tasks);
        const uint32_t ns = static_cast<uint32_t>(stage_tasks.size());
        if (ns >= 2u) {
            struct StageCtx {
                const shader::PipelineCache* cache;
                const shader::PipelineCache::PendingAcoJob* jobs;
                const shader::PipelineCache::GplStageTask* tasks;
                uint32_t count;
                std::atomic<uint32_t> next_task{0u};
            } sctx{&pipe_cache_, jobs.data(), stage_tasks.data(), ns, {0u}};
            RunParallelExact(
                ns, max_w,
                [](uint32_t /*begin*/, uint32_t /*end*/, uint32_t /*wid*/, void* u) {
                    auto* c = static_cast<StageCtx*>(u);
                    for (;;) {
                        const uint32_t ti = c->next_task.fetch_add(1u, std::memory_order_relaxed);
                        if (ti >= c->count) break;
                        const auto& t = c->tasks[ti];
                        bool toom = false;
                        (void)c->cache->ExecuteGplStageTask(t, c->jobs[t.job_index], &toom);
                    }
                },
                &sctx);
        }
    }

    std::vector<shader::CompiledPipeline> built(nj);
    std::vector<uint8_t> ok_flags(nj, 0u);
    std::vector<uint8_t> oom_flags(nj, 0u);

    struct AcoCtx {
        const shader::PipelineCache* cache;
        shader::PipelineCache::PendingAcoJob* jobs;
        shader::CompiledPipeline* built;
        uint8_t* ok_flags;
        uint8_t* oom_flags;
        uint32_t count;
        bool bg_can_upgrade;
        std::atomic<uint32_t> next_job{0u};
    } actx{&pipe_cache_, jobs.data(), built.data(), ok_flags.data(), oom_flags.data(), nj,
           bg_aco_workers_running_ && bg_aco_enabled_, {0u}};

    RunParallelExact(
        nj, max_w,
        [](uint32_t /*begin*/, uint32_t /*end*/, uint32_t /*wid*/, void* u) {
            auto* c = static_cast<AcoCtx*>(u);
            for (;;) {
                const uint32_t ji = c->next_job.fetch_add(1u, std::memory_order_relaxed);
                if (ji >= c->count) break;
                bool toom = false;
                const bool ok = c->cache->CompilePendingAco(c->jobs[ji], &c->built[ji], &toom);
                if (ok && !(c->built[ji].is_tier0 && c->bg_can_upgrade)) {
                    c->jobs[ji].ReleaseCompiledInputs();
                }
                c->ok_flags[ji] = ok ? 1u : 0u;
                c->oom_flags[ji] = toom ? 1u : 0u;
            }
        },
        &actx);

    for (uint32_t ji = 0u; ji < nj; ++ji) {
        const bool ok = (ok_flags[ji] != 0u);
        const bool need_t1 = ok && built[ji].is_tier0 && bg_aco_workers_running_ && bg_aco_enabled_;
        if (need_t1) {
            shader::PipelineCache::PendingAcoJob upgrade_job = std::move(jobs[ji]);
            shader::PipelineCache::PendingAcoJob commit_meta{};
            commit_meta.kind = upgrade_job.kind;
            commit_meta.pipeline_id = upgrade_job.pipeline_id;
            commit_meta.vs_gpu_va = upgrade_job.vs_gpu_va;
            commit_meta.tcs_gpu_va = upgrade_job.tcs_gpu_va;
            commit_meta.tes_gpu_va = upgrade_job.tes_gpu_va;
            commit_meta.gs_gpu_va = upgrade_job.gs_gpu_va;
            commit_meta.fs_gpu_va = upgrade_job.fs_gpu_va;
            commit_meta.async_tag = upgrade_job.async_tag;
            std::memcpy(commit_meta.workgroup, upgrade_job.workgroup, sizeof(commit_meta.workgroup));
            pipe_cache_.CommitPendingAco(std::move(commit_meta), std::move(built[ji]), true, false);
            EnqueueTier1Upgrade(std::move(upgrade_job));
        } else {
            pipe_cache_.CommitPendingAco(std::move(jobs[ji]), std::move(built[ji]),
                                         ok, oom_flags[ji] != 0u);
        }
    }
    promote_pending_bg();
}

uint32_t ParallelRecorder::ResolveSwitch2Pipeline(const uint8_t* fastmem_base,
                                                  uint64_t vs_gpu_va, uint64_t fs_gpu_va,
                                                  uint64_t (*translate_va)(uint64_t gpu_va, void* user),
                                                  void* user,
                                                  const uint32_t* vtx_attrib_regs,
                                                  const uint32_t* vb_stride,
                                                  uint32_t topology,
                                                  uint32_t draw_flags,
                                                  bool is_swapchain,
                                                  const DrawResources* dr,
                                                  uint32_t color_att_count,
                                                  VkFormat color_fmt_override,
                                                  const VkFormat* color_fmts,
                                                  VkFormat depth_fmt,
                                                  bool allow_async,
                                                  uint64_t (*translate_va_ts)(uint64_t gpu_va, void* user),
                                                  uint8_t msaa_samples,
                                                  bool zeta_has_stencil) {
    const uint8_t eff_samples = (msaa_samples == 2u || msaa_samples == 4u || msaa_samples == 8u) ? msaa_samples : 1u;
    const uint32_t att_cnt = (color_att_count <= 8u) ? color_att_count : 1u;
    const bool is_mesh_early = (dr != nullptr && dr->is_mesh_draw && dr->mesh != nullptr && dr->mesh->mesh_gpu_va != 0);
    if (!initialized_ || vs_gpu_va == 0 || (is_mesh_early && fs_gpu_va == 0 && att_cnt > 0u)) return 0;
    const DrawRenderState* st_p = dr ? &dr->State() : nullptr;
    const DrawMeshInfo* mi_p = (dr && dr->mesh) ? dr->mesh : nullptr;
    const VkFormat eff_depth_fmt = depth_fmt;
    const VkFormat target_fmt = (color_fmt_override != VK_FORMAT_UNDEFINED)
                                    ? color_fmt_override
                                    : ((is_swapchain || !ctx_->has_swapchain) ? rt_format_ : VK_FORMAT_R16G16B16A16_SFLOAT);
    VkFormat att_fmts[8]{};
    for (uint32_t ai = 0; ai < att_cnt; ++ai) {
        att_fmts[ai] = (color_fmts != nullptr) ? color_fmts[ai] : target_fmt;
    }
    const bool dyn13 = (ctx_ != nullptr && ctx_->has_vk13_dyn_state);
    const bool is_mesh = (dr != nullptr && dr->is_mesh_draw && mi_p != nullptr && mi_p->mesh_gpu_va != 0);
    const DrawTessInfo* ti_p = (!is_mesh && dr != nullptr && dr->tess != nullptr) ? dr->tess : nullptr;
    const bool has_tess = (ti_p != nullptr && ti_p->tcs_gpu_va != 0ull && ti_p->tes_gpu_va != 0ull &&
                           ctx_ != nullptr && ctx_->has_tessellation_shader);
    const uint64_t tcs_gpu_va = has_tess ? ti_p->tcs_gpu_va : 0ull;
    const uint64_t tes_gpu_va = has_tess ? ti_p->tes_gpu_va : 0ull;
    const uint32_t tess_params = has_tess ? ti_p->tess_params : 0u;
    const uint32_t patch_vertices = has_tess ? ti_p->patch_vertices : 0u;
    const uint64_t gs_gpu_va = (dr != nullptr && !is_mesh) ? dr->gs_gpu_va : 0ull;
    const bool dyn_topo = (dyn13 && !is_mesh && gs_gpu_va == 0 && !has_tess);
    const bool dyn_vi = (ctx_ != nullptr && ctx_->has_vertex_input_dynamic_state && !is_mesh);
    const bool eds3_blend = (ctx_ != nullptr && ctx_->has_eds3_blend);
    const bool eds3_cmask = (ctx_ != nullptr && ctx_->has_eds3_color_write_mask);
    const bool eds3_dclamp = (ctx_ != nullptr && ctx_->has_eds3_depth_clamp_enable);
    const bool eds3_a2c = (ctx_ != nullptr && ctx_->has_eds3_alpha_to_coverage);
    const uint32_t key_draw_flags = dyn13 ? ((dr != nullptr || eds3_blend) ? (draw_flags & 0x80000400u)
                                                                           : (draw_flags & 0xFFFFF408u))
                                          : (draw_flags & 0xFFFFFFFEu);
    const bool eff_zeta_has_stencil =
        zeta_has_stencil && eff_depth_fmt != VK_FORMAT_UNDEFINED &&
        eff_depth_fmt != VK_FORMAT_D16_UNORM && eff_depth_fmt != VK_FORMAT_D32_SFLOAT;
    const uint32_t raw_stencil_st = st_p ? st_p->stencil_state : 0u;
    const uint32_t stencil_st = eff_zeta_has_stencil ? raw_stencil_st : (raw_stencil_st & 0xFE000000u);
    const uint32_t stencil_static_mask = (eds3_dclamp ? 0u : 0x02000000u) | (eds3_a2c ? 0u : 0x04000000u) | 0x08000000u;
    const uint32_t key_stencil = dyn13 ? (stencil_st & stencil_static_mask) : stencil_st;
    // Points need their own variant (fixed PointSize); lines match RADV topology class;
    // PATCH_LIST without tessellation clamps to TRIANGLE_LIST.
    auto topo_class_key = [](uint32_t t) -> uint32_t {
        if (t == 0u) return 0xFu;
        if (t == 1u || t == 3u || t == 10u || t == 11u) return 0xEu;
        return 0u;
    };
    const uint32_t eff_topo = has_tess ? 14u : ((topology == 14u) ? 4u : topology);
    const uint32_t key_topo = dyn_topo ? topo_class_key(eff_topo) : eff_topo;
    uint32_t used_streams = 0u;
    if (!dyn_vi && vtx_attrib_regs != nullptr && vb_stride != nullptr && !is_mesh) {
        for (uint32_t a = 0; a < kMaxVtxAttribs; ++a) {
            const uint32_t reg = vtx_attrib_regs[a];
            if (reg == 0 || ((reg >> 6) & 1u) != 0) continue;
            const uint32_t buf = reg & 0x1Fu;
            if (buf < kMaxVbStreams) used_streams |= (1u << buf);
        }
    }
    const uint16_t inst_mask = (st_p && !dyn_vi)
                                   ? static_cast<uint16_t>(st_p->vb_instanced_mask & (is_mesh ? 0xFFFFu : used_streams))
                                   : 0u;
    const uint32_t cmask_packed = st_p ? st_p->color_mask_packed : 0xFFFFFFFFu;
    const uint32_t key_cmask = eds3_cmask ? 0u : cmask_packed;
    uint64_t vh = (dr && dr->f2i_nan_indefinite ? (1ull << 61) : 0ull) |
                  key_topo | (static_cast<uint64_t>(key_draw_flags) << 8) |
                  (static_cast<uint64_t>(att_cnt) << 56) |
                  (is_swapchain ? (1ull << 62) : 0ull);
    if (st_p != nullptr && st_p->vp_transform_enabled == 0u) {
        vh ^= 0x56505452414E53ull;
    }
    if (eff_depth_fmt != VK_FORMAT_D32_SFLOAT_S8_UINT) {
        vh ^= (static_cast<uint64_t>(eff_depth_fmt) + 1ull) * 0x9e3779b97f4a7c15ull;
    }
    if (eff_samples > 1u) {
        vh ^= static_cast<uint64_t>(eff_samples) * 0x4D5341419E3779B9ull;
    }
    vh ^= (static_cast<uint64_t>(inst_mask) * 0x94d049bb133111ebull) ^
          (static_cast<uint64_t>(key_cmask) * 0x2545f4914f6cdd1dull) ^
          (static_cast<uint64_t>(target_fmt) * 0x9e3779b97f4a7c15ull) ^
          (static_cast<uint64_t>(key_stencil) * 0x369dea0f31a53f85ull);
    for (uint32_t ai = 0; ai < att_cnt; ++ai) {
        vh = (vh * 1315423911ull) ^ static_cast<uint64_t>(att_fmts[ai]);
        if (st_p != nullptr && !eds3_blend) {
            vh = (vh * 1315423911ull) ^ static_cast<uint64_t>(st_p->rt_blend[ai]);
        }
    }
    if (topology == 0u && st_p != nullptr) {
        uint32_t ps_bits;
        std::memcpy(&ps_bits, &st_p->point_size, sizeof(ps_bits));
        vh ^= static_cast<uint64_t>(ps_bits) * 0xd6e8feb86659fd93ull;
    }
    if (is_mesh) {
        vh ^= (mi_p->task_gpu_va * 0x94d049bb133111ebull) ^ (mi_p->mesh_gpu_va * 0x517cc1b727220a95ull) ^
              (static_cast<uint64_t>(mi_p->mesh_regs[0]) << 17) ^ (static_cast<uint64_t>(mi_p->mesh_regs[1]) << 33) ^
              (static_cast<uint64_t>(mi_p->mesh_regs[2]) << 49) ^ 0x4D455348ull;
    } else {
        if (has_tess) {
            const uint32_t max_patch = (ctx_->max_tessellation_patch_size > 0u) ? ctx_->max_tessellation_patch_size : 32u;
            const uint32_t eff_pv = std::clamp(patch_vertices, 1u, max_patch);
            vh ^= (tcs_gpu_va * 0x94d049bb133111ebull) ^
                  (tes_gpu_va * 0x2545f4914f6cdd1dull) ^
                  (static_cast<uint64_t>(tess_params) << 20) ^
                  (static_cast<uint64_t>(eff_pv) << 40) ^ 0x54455353ull;
        }
        if (gs_gpu_va != 0) {
            vh ^= gs_gpu_va * 0x517cc1b727220a95ull;
        }
    }
    const bool has_xfb = (!is_mesh && dr != nullptr && dr->xfb != nullptr && ctx_ != nullptr && ctx_->has_transform_feedback);
    if (has_xfb) {
        vh ^= dr->xfb->layout_hash * 0x94d049bb133111ebull ^
              (dr->xfb->raster_discard ? 0x58464252ull : 0x58464231ull);
    }
    const bool has_hle_dp = (dr != nullptr && (dr->hle_bv_off != UINT32_MAX || dr->hle_bi_off != UINT32_MAX));
    if (has_hle_dp) {
        vh ^= (static_cast<uint64_t>(dr->hle_cb_bank) << 48) ^
              (static_cast<uint64_t>(dr->hle_bv_off) * 0x9e3779b97f4a7c15ull) ^
              (static_cast<uint64_t>(dr->hle_bi_off) * 0xbf58476d1ce4e5b9ull) ^ 0x484C454450ull;
    }
    if (dyn_vi) {
        vh ^= tegra::PackVtxAttribTypeKey(vtx_attrib_regs) * 0x9e3779b97f4a7c15ull;
    } else if (vtx_attrib_regs != nullptr && vb_stride != nullptr && !is_mesh) {
        for (uint32_t s = 0; s < kMaxVbStreams; ++s) {
            if ((used_streams & (1u << s)) != 0u) vh = (vh * 1315423911ull) ^ vb_stride[s];
        }
        for (uint32_t a = 0; a < kMaxVtxAttribs; ++a) {
            const uint32_t reg = vtx_attrib_regs[a];
            if (reg != 0 && ((reg >> 6) & 1u) == 0 && (reg & 0x1Fu) < kMaxVbStreams) {
                vh = (vh * 1315423911ull) ^ (reg + a);
            }
        }
    }
    const auto lookup = sw2_pipes_.Begin({vs_gpu_va, fs_gpu_va, vh}, wsi_frames_presented_);
    if (!lookup.compile) return lookup.pipeline;
    const uint64_t vs_cpu_va = translate_va ? translate_va(vs_gpu_va, user) : vs_gpu_va;
    const uint64_t tcs_cpu_va = (tcs_gpu_va != 0 && translate_va) ? translate_va(tcs_gpu_va, user) : tcs_gpu_va;
    const uint64_t tes_cpu_va = (tes_gpu_va != 0 && translate_va) ? translate_va(tes_gpu_va, user) : tes_gpu_va;
    const uint64_t gs_cpu_va = (gs_gpu_va != 0 && translate_va) ? translate_va(gs_gpu_va, user) : gs_gpu_va;
    const uint64_t fs_cpu_va = (fs_gpu_va != 0 && translate_va) ? translate_va(fs_gpu_va, user) : fs_gpu_va;
    const bool is_maxwell_gfx = (!is_mesh && dr && dr->is_maxwell_sass);
    if (is_mesh) {
        const uint64_t task_c = (dr->mesh_has_task && mi_p->task_gpu_va != 0 && translate_va)
                                    ? translate_va(mi_p->task_gpu_va, user) : 0ull;
        const uint64_t mesh_c = translate_va ? translate_va(mi_p->mesh_gpu_va, user) : mi_p->mesh_gpu_va;
        if (task_c != 0ull) RecordShaderCodeStamp(mi_p->task_gpu_va, task_c, fastmem_base, translate_va, user, false, false);
        RecordShaderCodeStamp(mi_p->mesh_gpu_va, mesh_c, fastmem_base, translate_va, user, false, false);
    } else {
        RecordShaderCodeStamp(vs_gpu_va, vs_cpu_va, fastmem_base, translate_va, user, false, is_maxwell_gfx);
        if (tcs_gpu_va != 0ull) RecordShaderCodeStamp(tcs_gpu_va, tcs_cpu_va, fastmem_base, translate_va, user, false, is_maxwell_gfx);
        if (tes_gpu_va != 0ull) RecordShaderCodeStamp(tes_gpu_va, tes_cpu_va, fastmem_base, translate_va, user, false, is_maxwell_gfx);
        if (gs_gpu_va != 0ull) RecordShaderCodeStamp(gs_gpu_va, gs_cpu_va, fastmem_base, translate_va, user, false, is_maxwell_gfx);
    }
    if (fs_gpu_va != 0ull) RecordShaderCodeStamp(fs_gpu_va, fs_cpu_va, fastmem_base, translate_va, user, false, is_maxwell_gfx);
    const uint64_t tic_cpu = (dr && dr->tic_pool_va != 0 && translate_va) ? translate_va(dr->tic_pool_va, user) : 0ull;
    shader::ShaderEnvContext env_ctx{};
    env_ctx.fastmem_base = fastmem_base;
    env_ctx.translate_va = translate_va;
    env_ctx.translate_user = user;
    env_ctx.tic_pool_ptr = (tic_cpu >= 0x100000ull && tic_cpu < 0x4000000000ull) ? (fastmem_base + tic_cpu) : nullptr;
    env_ctx.tic_pool_gpu_va = dr ? dr->tic_pool_va : 0ull;
    env_ctx.depth_zero_to_one = ((draw_flags >> 10) & 1u) != 0;
    env_ctx.f2i_nan_indefinite = dr && dr->f2i_nan_indefinite;
    env_ctx.ir_scratch = sync_ir_scratch_.get();
    env_ctx.split_descriptor_sets = ((is_mesh || (gs_gpu_va == 0 && !has_tess && !has_xfb)) &&
                                     !(dr && dr->is_maxwell_sass) && ctx_ != nullptr &&
                                     ctx_->has_gpl_fast_link && ctx_->has_vk13_dyn_state &&
                                     ctx_->has_vertex_input_dynamic_state &&
                                     ctx_->has_eds3_blend && ctx_->has_eds3_color_write_mask &&
                                     ctx_->has_eds3_depth_clamp_enable && ctx_->has_eds3_alpha_to_coverage);
    env_ctx.y_negate = ((draw_flags >> 31) & 1u) != 0;
    env_ctx.viewport_scale_offset_enabled = (st_p == nullptr || st_p->vp_transform_enabled != 0u);
    env_ctx.abi.dynamic_vertex_input = ctx_ && ctx_->has_vertex_input_dynamic_state;
    env_ctx.abi.dynamic_blend = ctx_ && ctx_->has_eds3_color_blend_enable && ctx_->has_eds3_color_blend_equation;
    env_ctx.topology = topology;
    env_ctx.tess_params = tess_params;
    env_ctx.patch_vertices = patch_vertices;
    if (st_p != nullptr) env_ctx.point_size = st_p->point_size;
    if (has_hle_dp) {
        env_ctx.has_hle_draw_params = true;
        env_ctx.hle_cb_bank = dr->hle_cb_bank;
        env_ctx.hle_bv_off = dr->hle_bv_off;
        env_ctx.hle_bi_off = dr->hle_bi_off;
    }
    if (vtx_attrib_regs != nullptr && !is_mesh) {
        env_ctx.has_vtx_attribs = true;
        std::memcpy(env_ctx.vtx_attrib_regs, vtx_attrib_regs, sizeof(env_ctx.vtx_attrib_regs));
    }
    if (has_xfb) {
        env_ctx.has_xfb = true;
        env_ctx.xfb_raster_discard = (dr->xfb->raster_discard != 0u);
        env_ctx.xfb_layout_hash = dr->xfb->layout_hash;
        std::memcpy(env_ctx.xfb_stream, dr->xfb->stream, sizeof(env_ctx.xfb_stream));
        std::memcpy(env_ctx.xfb_varying_count, dr->xfb->varying_count, sizeof(env_ctx.xfb_varying_count));
        std::memcpy(env_ctx.xfb_stride, dr->xfb->stride, sizeof(env_ctx.xfb_stride));
        std::memcpy(env_ctx.xfb_layout, dr->xfb->layout, sizeof(env_ctx.xfb_layout));
    }
    uint64_t cbuf_guest_va[5][18]{};
    if (has_tess) {
        for (uint32_t ts = 0u; ts < 2u; ++ts) {
            const uint32_t est = 3u + ts;
            uint32_t cm = ti_p->cb_valid_mask[ts] | ti_p->cb_guest_mask[ts];
            while (cm != 0u) {
                const uint32_t cb = static_cast<uint32_t>(__builtin_ctz(cm));
                cm &= cm - 1u;
                if (cb >= 18u) continue;
                const uint32_t bit = 1u << cb;
                const uint32_t sz = ti_p->cb_size[ts][cb];
                const uint8_t* hptr = ((ti_p->cb_valid_mask[ts] & bit) != 0u && sz > 0u)
                                          ? TryMapCbufHostPtr(ti_p->cb_host_va[ts][cb], 0u, sz)
                                          : nullptr;
                if (hptr != nullptr) {
                    env_ctx.cbuf_ptrs[est][cb] = hptr;
                    env_ctx.cbuf_sizes[est][cb] = sz;
                } else if ((ti_p->cb_guest_mask[ts] & bit) != 0u && ti_p->cb_guest_va[ts][cb] >= 0x100000ull && translate_va != nullptr) {
                    const uint64_t ccpu = translate_va(ti_p->cb_guest_va[ts][cb], user);
                    if (ccpu >= 0x100000ull && ccpu < 0x4000000000ull) {
                        env_ctx.cbuf_ptrs[est][cb] = fastmem_base + ccpu;
                        env_ctx.cbuf_sizes[est][cb] = sz > 0u ? sz : 256u;
                        cbuf_guest_va[est][cb] = ti_p->cb_guest_va[ts][cb];
                    }
                }
            }
        }
    }
    if (dr != nullptr && dr->cbufs != nullptr) {
        const DrawCbufBlock* blk = dr->cbufs;
        for (uint32_t st = 0; st < 3u; ++st) {
            uint32_t cm = blk->valid_mask[st] | blk->guest_mask[st];
            while (cm != 0) {
                const uint32_t cb = static_cast<uint32_t>(__builtin_ctz(cm));
                cm &= cm - 1u;
                if (cb >= 18u) continue;
                const uint32_t bit = 1u << cb;
                const auto& ce = blk->Entry(st, cb);
                const uint8_t* hptr = ((blk->valid_mask[st] & bit) != 0 && ce.size > 0)
                                          ? TryMapCbufHostPtr(ce.host_va, 0u, ce.size)
                                          : nullptr;
                if (hptr != nullptr) {
                    env_ctx.cbuf_ptrs[st][cb] = hptr;
                    env_ctx.cbuf_sizes[st][cb] = ce.size;
                } else if ((blk->guest_mask[st] & bit) != 0 && ce.guest_va >= 0x100000ull && translate_va != nullptr) {
                    const uint64_t ccpu = translate_va(ce.guest_va, user);
                    if (ccpu >= 0x100000ull && ccpu < 0x4000000000ull) {
                        env_ctx.cbuf_ptrs[st][cb] = fastmem_base + ccpu;
                        env_ctx.cbuf_sizes[st][cb] = ce.size > 0 ? ce.size : 256u;
                        cbuf_guest_va[st][cb] = ce.guest_va;
                    }
                }
            }
        }
        env_ctx.is_maxwell_sass = dr->is_maxwell_sass;
        if (dr->is_maxwell_sass) {
            env_ctx.tex_cb_slot = (dr->tex_cb_slot != 0u && dr->tex_cb_slot < 18u) ? dr->tex_cb_slot : 2u;
            env_ctx.has_tex_cb_slot = true;
        } else if (open_source_driver_) {
            env_ctx.is_proprietary_driver = false;
            if (env_ctx.cbuf_ptrs[0][17] != nullptr && dr->tex_cb_slot != 2u) {
                env_ctx.tex_cb_slot = dr->tex_cb_slot;
                env_ctx.has_tex_cb_slot = true;
            }
        }
    }
    if (allow_async && async_workers_running_ && translate_va_ts != nullptr) {
        // A current draw needs reflection before binding its resources. Waiting
        // only for ACO would leave Stage A queued with no pipeline ID for this draw.
        const bool bg_stage_a = !HOT_PARAM(pso_zero_omission) &&
                                bg_aco_enabled_ && (steady_3d_frames_ >= 6u) &&
                                !is_swapchain && (gs_gpu_va == 0ull) && !has_tess && !has_xfb &&
                                ((att_cnt > 0u && fs_gpu_va != 0ull) ||
                                 (att_cnt == 0u && eff_depth_fmt != VK_FORMAT_UNDEFINED));
        pthread_mutex_lock(&async_mtx_);
        const bool can_queue = !async_stop_ &&
                               ((async_sync_outstanding_ + async_bg_outstanding_) < 512u);
        pthread_mutex_unlock(&async_mtx_);
        // On saturation, compile on this thread while the worker drains queued jobs.
        if (can_queue) {
            AsyncCompileJob job{};
            job.sw2_idx = lookup.index;
            job.is_mesh = is_mesh;
            job.is_swapchain = is_swapchain;
            job.sync_required = !bg_stage_a;
            job.fastmem_base = fastmem_base;
            job.translate_va_ts = translate_va_ts;
            job.user = user;
            job.vs_gpu_va = vs_gpu_va;
            job.tcs_gpu_va = tcs_gpu_va;
            job.tes_gpu_va = tes_gpu_va;
            job.gs_gpu_va = gs_gpu_va;
            job.fs_gpu_va = fs_gpu_va;
            job.vs_cpu_va = vs_cpu_va;
            job.tcs_cpu_va = tcs_cpu_va;
            job.tes_cpu_va = tes_cpu_va;
            job.gs_cpu_va = gs_cpu_va;
            job.fs_cpu_va = fs_cpu_va;
            job.tess_params = tess_params;
            job.patch_vertices = patch_vertices;
            job.tic_pool_ptr = env_ctx.tic_pool_ptr;
            job.tic_pool_gpu_va = env_ctx.tic_pool_gpu_va;
            job.topology = topology;
            job.draw_flags = draw_flags;
            job.point_size = env_ctx.point_size;
            job.has_hle_draw_params = env_ctx.has_hle_draw_params;
            job.hle_cb_bank = env_ctx.hle_cb_bank;
            job.hle_bv_off = env_ctx.hle_bv_off;
            job.hle_bi_off = env_ctx.hle_bi_off;
            if (vtx_attrib_regs != nullptr && !is_mesh) {
                job.has_vtx_attribs = true;
                std::memcpy(job.vtx_attrib_regs, vtx_attrib_regs, sizeof(job.vtx_attrib_regs));
            }
            if (vb_stride != nullptr && !is_mesh) {
                job.has_vb_stride = true;
                std::memcpy(job.vb_stride, vb_stride, sizeof(job.vb_stride));
            }
            job.target_fmt = target_fmt;
            job.att_cnt = att_cnt;
            std::memcpy(job.att_fmts, att_fmts, sizeof(job.att_fmts));
            if (dr != nullptr) {
                job.has_rt_blend = true;
                std::memcpy(job.rt_blend, st_p->rt_blend, sizeof(job.rt_blend));
                job.f2i_nan_indefinite = dr->f2i_nan_indefinite;
                job.vp_transform_enabled = env_ctx.viewport_scale_offset_enabled;
                job.tex_cb_slot = dr->tex_cb_slot;
                job.is_maxwell_sass = dr->is_maxwell_sass;
            }
            if (has_xfb) {
                job.has_xfb = true;
                job.xfb_raster_discard = env_ctx.xfb_raster_discard;
                job.xfb_layout_hash = env_ctx.xfb_layout_hash;
                std::memcpy(job.xfb_stream, env_ctx.xfb_stream, sizeof(job.xfb_stream));
                std::memcpy(job.xfb_varying_count, env_ctx.xfb_varying_count, sizeof(job.xfb_varying_count));
                std::memcpy(job.xfb_stride, env_ctx.xfb_stride, sizeof(job.xfb_stride));
                std::memcpy(job.xfb_layout, env_ctx.xfb_layout, sizeof(job.xfb_layout));
            }
            job.inst_mask = inst_mask;
            job.cmask_packed = cmask_packed;
            job.stencil_st = stencil_st;
            job.eff_depth_fmt = eff_depth_fmt;
            job.msaa_samples = eff_samples;
            size_t total_cbuf = 0;
            const uint32_t job_st_lim = has_tess ? 5u : 3u;
            for (uint32_t st = 0; st < 5u; ++st) {
                for (uint32_t cb = 0; cb < 18u; ++cb) {
                    job.cbuf_off[st][cb] = UINT32_MAX;
                    job.cbuf_sz[st][cb] = 0u;
                    if (st < job_st_lim && env_ctx.cbuf_ptrs[st][cb] != nullptr && env_ctx.cbuf_sizes[st][cb] > 0u) {
                        const uint32_t csz = (env_ctx.cbuf_sizes[st][cb] <= 65536u)
                                                 ? env_ctx.cbuf_sizes[st][cb] : 65536u;
                        job.cbuf_off[st][cb] = static_cast<uint32_t>(total_cbuf);
                        job.cbuf_sz[st][cb] = csz;
                        total_cbuf += csz;
                    }
                }
            }
            if (total_cbuf > 0u) {
                uint8_t* raw = static_cast<uint8_t*>(std::calloc(1u, total_cbuf));
                if (!raw) {
                    sw2_pipes_.Retry(lookup.index, wsi_frames_presented_);
                    return 0u;
                }
                job.cbuf_blob.reset(raw);
                for (uint32_t st = 0; st < job_st_lim; ++st) {
                    for (uint32_t cb = 0; cb < 18u; ++cb) {
                        if (job.cbuf_off[st][cb] == UINT32_MAX || job.cbuf_sz[st][cb] == 0u) continue;
                        const size_t off = job.cbuf_off[st][cb];
                        const uint32_t csz = job.cbuf_sz[st][cb];
                        if (cbuf_guest_va[st][cb] != 0ull && translate_va != nullptr) {
                            uint32_t done = 0;
                            while (done < csz) {
                                const uint64_t gaddr = cbuf_guest_va[st][cb] + done;
                                const uint32_t pg_rem = 0x1000u - static_cast<uint32_t>(gaddr & 0xFFFu);
                                const uint32_t take = (csz - done < pg_rem) ? (csz - done) : pg_rem;
                                const uint64_t pcpu = translate_va(gaddr, user);
                                if (pcpu < 0x100000ull || pcpu >= 0x4000000000ull) break;
                                if (!SafeReadGuestCpuBytes(fastmem_base, pcpu, raw + off + done, take,
                                                           safe_read_guest_cpu_, safe_read_guest_cpu_user_)) {
                                    std::memset(raw + off + done, 0, csz - done);
                                    break;
                                }
                                done += take;
                            }
                        } else {
                            std::memcpy(raw + off, env_ctx.cbuf_ptrs[st][cb], csz);
                        }
                    }
                }
            }
            if (is_mesh) {
                job.task_gpu_va = mi_p->task_gpu_va;
                job.mesh_gpu_va = mi_p->mesh_gpu_va;
                job.mesh_has_task = dr->mesh_has_task;
                job.mesh_regs[0] = mi_p->mesh_regs[0];
                job.mesh_regs[1] = mi_p->mesh_regs[1];
                job.mesh_regs[2] = mi_p->mesh_regs[2];
                if (mi_p->mesh_prim_hdr_va != 0 && translate_va) {
                    uint32_t ph_done = 0;
                    while (ph_done < 80u) {
                        const uint64_t ga = mi_p->mesh_prim_hdr_va + ph_done;
                        const uint32_t rem = 0x1000u - static_cast<uint32_t>(ga & 0xFFFu);
                        const uint32_t take = (80u - ph_done < rem) ? (80u - ph_done) : rem;
                        const uint64_t pcpu = translate_va(ga, user);
                        if (pcpu < 0x100000ull || pcpu >= 0x4000000000ull) break;
                        if (!SafeReadGuestCpuBytes(fastmem_base, pcpu, job.mesh_prim_hdr + ph_done, take,
                                                   safe_read_guest_cpu_, safe_read_guest_cpu_user_)) {
                            std::memset(job.mesh_prim_hdr + ph_done, 0, 80u - ph_done);
                            break;
                        }
                        ph_done += take;
                    }
                    if (ph_done > 0u) job.has_mesh_prim_hdr = true;
                }
                job.task_cpu_va = (dr->mesh_has_task && mi_p->task_gpu_va != 0 && translate_va)
                                      ? translate_va(mi_p->task_gpu_va, user) : 0ull;
                job.mesh_cpu_va = translate_va ? translate_va(mi_p->mesh_gpu_va, user) : mi_p->mesh_gpu_va;
            }
            pthread_mutex_lock(&async_mtx_);
            if (job.sync_required) {
                async_jobs_.push_back(std::move(job));
                ++async_sync_outstanding_;
            } else {
                async_bg_jobs_.push_back(std::move(job));
                ++async_bg_outstanding_;
            }
            async_outstanding_atomic_.store(async_sync_outstanding_ + async_bg_outstanding_, std::memory_order_relaxed);
            pthread_cond_broadcast(&async_cv_);
            pthread_mutex_unlock(&async_mtx_);
            return 0u;
        }
    }
    uint32_t pid = 0;
    bool retry = false;
    sched::ScopedBlockingCompile gfx_sass_compile_guard(&sched::g_deadline_budget);
    if (is_mesh) {
        env_ctx.mesh_regs[0] = mi_p->mesh_regs[0];
        env_ctx.mesh_regs[1] = mi_p->mesh_regs[1];
        env_ctx.mesh_regs[2] = mi_p->mesh_regs[2];
        if (mi_p->mesh_prim_hdr_va != 0 && translate_va) {
            const uint64_t ph_cpu = translate_va(mi_p->mesh_prim_hdr_va, user);
            if (ph_cpu >= 0x100000ull && ph_cpu < 0x4000000000ull) {
                env_ctx.mesh_prim_hdr_ptr = fastmem_base + ph_cpu;
            }
        }
        const uint64_t task_cpu = (dr->mesh_has_task && mi_p->task_gpu_va != 0 && translate_va)
                                      ? translate_va(mi_p->task_gpu_va, user) : 0ull;
        const uint64_t mesh_cpu = translate_va ? translate_va(mi_p->mesh_gpu_va, user) : mi_p->mesh_gpu_va;
        auto bundle = shader::CompileSwitch2MeshBundleToSpirv(
            fastmem_base, task_cpu, mi_p->task_gpu_va, mesh_cpu, mi_p->mesh_gpu_va, fs_cpu_va, fs_gpu_va, &env_ctx);
        if (bundle.ok) {
            shader::CompiledPipeline rcp{};
            shader::PipelineCache::PendingAcoJob pjob{};
            if (pipe_cache_.ReflectSwitch2MeshPipeline(
                    mi_p->task_gpu_va, mi_p->mesh_gpu_va, fs_gpu_va, std::move(bundle), draw_flags,
                    target_fmt, att_cnt, cmask_packed, att_fmts,
                    st_p ? st_p->rt_blend : nullptr, stencil_st, eff_depth_fmt,
                    /*async_tag=*/false, &rcp, &pjob, eff_samples)) {
                bool is_new = false;
                const auto* cp = pipe_cache_.PublishCompiledPipeline(
                    std::move(rcp), mi_p->mesh_gpu_va, mi_p->task_gpu_va, fs_gpu_va, false, &is_new);
                if (cp != nullptr) {
                    pid = cp->pipeline_id;
                    if (is_new) {
                        pjob.pipeline_id = pid;
                        pjob.is_swapchain = is_swapchain;
                        pipe_cache_.EnqueuePendingAco(std::move(pjob));
                    }
                } else {
                    platform::Log("pipe_cache: Switch2 MESH Publish fail task=0x%llx mesh=0x%llx fs=0x%llx",
                                  static_cast<unsigned long long>(mi_p->task_gpu_va),
                                  static_cast<unsigned long long>(mi_p->mesh_gpu_va),
                                  static_cast<unsigned long long>(fs_gpu_va));
                }
            } else {
                if (dbg_state_) dbg_state_->RecordCompileFail(2u, mi_p->mesh_gpu_va, fs_gpu_va, nullptr, "mesh_reflect_fail");
                platform::Log("pipe_cache: Switch2 MESH Reflect fail task=0x%llx mesh=0x%llx fs=0x%llx att=%u fmt=%u",
                              static_cast<unsigned long long>(mi_p->task_gpu_va),
                              static_cast<unsigned long long>(mi_p->mesh_gpu_va),
                              static_cast<unsigned long long>(fs_gpu_va),
                              att_cnt, static_cast<unsigned>(target_fmt));
            }
        } else {
            retry = std::strstr(bundle.error, "bad_alloc") != nullptr;
            if (dbg_state_) dbg_state_->RecordCompileFail(2u, mi_p->mesh_gpu_va, fs_gpu_va, nullptr, bundle.error);
            platform::Log("pipe_cache: Switch2 MESH SPIR-V fail task=0x%llx mesh=0x%llx fs=0x%llx | %s",
                          static_cast<unsigned long long>(mi_p->task_gpu_va),
                          static_cast<unsigned long long>(mi_p->mesh_gpu_va),
                          static_cast<unsigned long long>(fs_gpu_va), bundle.error);
        }
    } else {
        auto pair = shader::CompileSwitch2GraphicsPairToSpirv(
            fastmem_base, vs_cpu_va, vs_gpu_va, fs_cpu_va, fs_gpu_va, &env_ctx, gs_cpu_va, gs_gpu_va,
            tcs_cpu_va, tcs_gpu_va, tes_cpu_va, tes_gpu_va);
        if (pair.ok) {
            shader::CompiledPipeline rcp{};
            shader::PipelineCache::PendingAcoJob pjob{};
            if (pipe_cache_.ReflectSwitch2Pipeline(
                    vs_gpu_va, fs_gpu_va, std::move(pair), vtx_attrib_regs, vb_stride, topology, draw_flags,
                    target_fmt, att_cnt, inst_mask, cmask_packed, att_fmts,
                    st_p ? st_p->rt_blend : nullptr, stencil_st, eff_depth_fmt, gs_gpu_va,
                    /*async_tag=*/false, &rcp, &pjob,
                    tcs_gpu_va, tes_gpu_va, tess_params, patch_vertices, eff_samples)) {
                bool is_new = false;
                const auto* cp = pipe_cache_.PublishCompiledPipeline(
                    std::move(rcp), vs_gpu_va, gs_gpu_va, fs_gpu_va, false, &is_new,
                    tcs_gpu_va, tes_gpu_va);
                if (cp != nullptr) {
                    pid = cp->pipeline_id;
                    if (is_new) {
                        pjob.pipeline_id = pid;
                        pjob.is_swapchain = is_swapchain;
                        pipe_cache_.EnqueuePendingAco(std::move(pjob));
                    }
                } else {
                    platform::Log("pipe_cache: Switch2 Publish fail vs=0x%llx gs=0x%llx fs=0x%llx",
                                  static_cast<unsigned long long>(vs_gpu_va),
                                  static_cast<unsigned long long>(gs_gpu_va),
                                  static_cast<unsigned long long>(fs_gpu_va));
                }
            } else {
                if (dbg_state_) dbg_state_->RecordCompileFail(1u, vs_gpu_va, fs_gpu_va, nullptr, "gfx_reflect_fail");
                platform::Log("pipe_cache: Switch2 Reflect fail vs=0x%llx gs=0x%llx fs=0x%llx att=%u fmt=%u",
                              static_cast<unsigned long long>(vs_gpu_va),
                              static_cast<unsigned long long>(gs_gpu_va),
                              static_cast<unsigned long long>(fs_gpu_va),
                              att_cnt, static_cast<unsigned>(target_fmt));
            }
        } else {
            retry = std::strstr(pair.error, "bad_alloc") != nullptr;
            if (dbg_state_) dbg_state_->RecordCompileFail(1u, vs_gpu_va, fs_gpu_va, nullptr, pair.error);
            platform::Log("pipe_cache: Switch2 SPIR-V pair fail vs=0x%llx tcs=0x%llx tes=0x%llx gs=0x%llx fs=0x%llx | %s",
                          static_cast<unsigned long long>(vs_gpu_va),
                          static_cast<unsigned long long>(tcs_gpu_va),
                          static_cast<unsigned long long>(tes_gpu_va),
                          static_cast<unsigned long long>(gs_gpu_va),
                          static_cast<unsigned long long>(fs_gpu_va), pair.error);
        }
    }
    if (!pid) {
        // Bound retries per key per frame (immediate next frame for bad_alloc,
        // exponential backoff for other failures) instead of permanently poisoning pipeline=0.
        if (retry) sw2_pipes_.Retry(lookup.index, wsi_frames_presented_ + 1);
        else sw2_pipes_.FailPermanent(lookup.index);
    } else {
        sw2_pipes_.Publish(lookup.index, pid);
    }
    return pid;
}

bool ParallelRecorder::CreateBindlessHeapLayouts() {
    if (!ctx_ || !ctx_->device || !ctx_->CreateDescriptorSetLayout ||
        !ctx_->GetDescriptorSetLayoutSizeEXT || !ctx_->GetDescriptorSetLayoutBindingOffsetEXT) {
        return false;
    }
    if (empty_set_dsl_ == VK_NULL_HANDLE) {
        VkDescriptorSetLayoutCreateInfo eci{};
        eci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        eci.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT;
        eci.bindingCount = 0u;
        eci.pBindings = nullptr;
        if (ctx_->CreateDescriptorSetLayout(ctx_->device, &eci, nullptr, &empty_set_dsl_) != VK_SUCCESS) {
            empty_set_dsl_ = VK_NULL_HANDLE;
            return false;
        }
    }
    if (bindless_heap_dsl_ == VK_NULL_HANDLE) {
        VkDescriptorSetLayoutBinding hb[6]{};
        for (uint32_t i = 0u; i < 4u; ++i) {
            hb[i].binding = i;
            hb[i].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
            hb[i].descriptorCount = kBindlessTicSlots;
            hb[i].stageFlags = VK_SHADER_STAGE_ALL;
        }
        hb[4].binding = 4u;
        hb[4].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER;
        hb[4].descriptorCount = kBindlessTscSlots;
        hb[4].stageFlags = VK_SHADER_STAGE_ALL;
        hb[5].binding = 5u;
        hb[5].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
        hb[5].descriptorCount = kBindlessTicSlots;
        hb[5].stageFlags = VK_SHADER_STAGE_ALL;
        VkDescriptorSetLayoutCreateInfo hci{};
        hci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        hci.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT;
        hci.bindingCount = 6u;
        hci.pBindings = hb;
        if (ctx_->CreateDescriptorSetLayout(ctx_->device, &hci, nullptr, &bindless_heap_dsl_) != VK_SUCCESS) {
            bindless_heap_dsl_ = VK_NULL_HANDLE;
            return false;
        }
        ctx_->GetDescriptorSetLayoutSizeEXT(ctx_->device, bindless_heap_dsl_, &bindless_desc_size_);
        for (uint32_t i = 0u; i < 6u; ++i) {
            ctx_->GetDescriptorSetLayoutBindingOffsetEXT(ctx_->device, bindless_heap_dsl_, i, &bindless_b_off_[i]);
        }
        const size_t align = (desc_align_ > 64u) ? desc_align_ : 64u;
        bindless_desc_stride_ = AlignUp(static_cast<size_t>(bindless_desc_size_), align);
    }
    return true;
}

bool ParallelRecorder::EnsureBindlessTicHeapInit(VkCommandBuffer (*ensure_cb)(void*), void* cb_user) {
    if (bindless_heap_ready_) return true;
    if (!ctx_ || !ctx_->device || bindless_heap_dsl_ == VK_NULL_HANDLE || bindless_desc_stride_ == 0u ||
        !fallback_tex_ || fallback_tex_->view == VK_NULL_HANDLE || fallback_tex_->view_2d_array == VK_NULL_HANDLE) {
        return false;
    }
    const size_t img_dsz = ctx_->desc_buf_props.sampledImageDescriptorSize;
    const size_t smp_dsz = ctx_->desc_buf_props.samplerDescriptorSize;
    if (img_dsz == 0u || img_dsz > 64u || smp_dsz == 0u || smp_dsz > 64u) return false;

    auto create_dummy_img = [&](VkImageType itype, VkImageCreateFlags flags, uint32_t layers,
                                VkImageViewType vtype, VkImage* out_img, VkDeviceMemory* out_mem,
                                VkImageView* out_view) -> bool {
        VkImageCreateInfo ici{};
        ici.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ici.flags = flags;
        ici.imageType = itype;
        ici.format = VK_FORMAT_R8G8B8A8_UNORM;
        ici.extent = {1u, 1u, 1u};
        ici.mipLevels = 1u;
        ici.arrayLayers = layers;
        ici.samples = VK_SAMPLE_COUNT_1_BIT;
        ici.tiling = VK_IMAGE_TILING_OPTIMAL;
        ici.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        ici.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        if (ctx_->CreateImage(ctx_->device, &ici, nullptr, out_img) != VK_SUCCESS) return false;
        VkMemoryRequirements req{};
        ctx_->GetImageMemoryRequirements(ctx_->device, *out_img, &req);
        const uint32_t mt = ctx_->FindMemoryType(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        if (mt == UINT32_MAX) return false;
        VkMemoryAllocateInfo mai{};
        mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        mai.allocationSize = req.size;
        mai.memoryTypeIndex = mt;
        if (ctx_->AllocateMemory(ctx_->device, &mai, nullptr, out_mem) != VK_SUCCESS ||
            ctx_->BindImageMemory(ctx_->device, *out_img, *out_mem, 0u) != VK_SUCCESS) {
            return false;
        }
        VkImageViewCreateInfo ivci{};
        ivci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        ivci.image = *out_img;
        ivci.viewType = vtype;
        ivci.format = VK_FORMAT_R8G8B8A8_UNORM;
        ivci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, layers};
        if (ctx_->CreateImageView(ctx_->device, &ivci, nullptr, out_view) != VK_SUCCESS) return false;
        VkCommandBuffer cb = ensure_cb ? ensure_cb(cb_user) : VK_NULL_HANDLE;
        if (cb != VK_NULL_HANDLE) {
            VkImageMemoryBarrier b0{};
            b0.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
            b0.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            b0.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            b0.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            b0.image = *out_img;
            b0.subresourceRange = ivci.subresourceRange;
            ctx_->CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                     0, 0, nullptr, 0, nullptr, 1, &b0);
            if (ctx_->CmdClearColorImage) {
                VkClearColorValue cv{};
                cv.float32[3] = 1.0f;
                ctx_->CmdClearColorImage(cb, *out_img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &cv, 1,
                                         &ivci.subresourceRange);
            }
            VkImageMemoryBarrier b1{};
            b1.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
            b1.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            b1.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
            b1.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            b1.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            b1.image = *out_img;
            b1.subresourceRange = ivci.subresourceRange;
            ctx_->CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                     VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_VERTEX_SHADER_BIT |
                                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                     0, 0, nullptr, 0, nullptr, 1, &b1);
        }
        return true;
    };

    if (bindless_dummy_cube_view_ == VK_NULL_HANDLE &&
        !create_dummy_img(VK_IMAGE_TYPE_2D, VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT, 6u, VK_IMAGE_VIEW_TYPE_CUBE,
                          &bindless_dummy_cube_img_, &bindless_dummy_cube_mem_, &bindless_dummy_cube_view_)) {
        DestroyBindlessHeap();
        return false;
    }
    if (bindless_dummy_cube_array_view_ == VK_NULL_HANDLE) {
        VkImageViewCreateInfo ivci{};
        ivci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        ivci.image = bindless_dummy_cube_img_;
        ivci.viewType = VK_IMAGE_VIEW_TYPE_CUBE_ARRAY;
        ivci.format = VK_FORMAT_R8G8B8A8_UNORM;
        ivci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 6u};
        if (ctx_->CreateImageView(ctx_->device, &ivci, nullptr, &bindless_dummy_cube_array_view_) != VK_SUCCESS) {
            DestroyBindlessHeap();
            return false;
        }
    }
    if (bindless_dummy_3d_view_ == VK_NULL_HANDLE &&
        !create_dummy_img(VK_IMAGE_TYPE_3D, 0u, 1u, VK_IMAGE_VIEW_TYPE_3D,
                          &bindless_dummy_3d_img_, &bindless_dummy_3d_mem_, &bindless_dummy_3d_view_)) {
        DestroyBindlessHeap();
        return false;
    }

    const size_t total_bytes = static_cast<size_t>(bindless_desc_stride_) * kFramesInFlight;
    if (!bindless_desc_buf_.Init(ctx_, total_bytes,
                                 VK_BUFFER_USAGE_RESOURCE_DESCRIPTOR_BUFFER_BIT_EXT |
                                     VK_BUFFER_USAGE_SAMPLER_DESCRIPTOR_BUFFER_BIT_EXT,
                                 /*demand_sparse=*/false)) {
        DestroyBindlessHeap();
        return false;
    }

    const VkImageView dviews[5] = {
        fallback_tex_->view,
        fallback_tex_->view_2d_array,
        bindless_dummy_cube_view_,
        bindless_dummy_3d_view_,
        bindless_dummy_cube_array_view_,
    };
    static constexpr uint8_t kDummyBind[5] = {0u, 1u, 2u, 3u, 5u};
    for (uint32_t i = 0u; i < 5u; ++i) {
        VkDescriptorImageInfo dii{};
        dii.imageView = dviews[i];
        dii.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        VkDescriptorGetInfoEXT dgi{};
        dgi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT;
        dgi.type = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
        dgi.data.pSampledImage = &dii;
        ctx_->GetDescriptorEXT(ctx_->device, &dgi, img_dsz, bindless_dummy_desc_[kDummyBind[i]]);
    }
    {
        VkSampler dsmp = tex_cache_.DefaultSampler();
        VkDescriptorGetInfoEXT dgi{};
        dgi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT;
        dgi.type = VK_DESCRIPTOR_TYPE_SAMPLER;
        dgi.data.pSampler = &dsmp;
        ctx_->GetDescriptorEXT(ctx_->device, &dgi, smp_dsz, bindless_dummy_desc_[4]);
    }

    bindless_was_sparse_ = false;
    bindless_tic_full_seeded_ = false;
    bindless_tsc_seeded_ = false;
    bindless_tic_map_epoch_ = 0ull;
    bindless_tsc_map_epoch_ = 0ull;
    bindless_tic_shadow_.assign(static_cast<size_t>(kBindlessTicSlots) * 8u, 0u);
    bindless_tic_active_mask_.assign(kBindlessTicSlots, 0u);
    bindless_tic_bound_view_.assign(kBindlessTicSlots, VK_NULL_HANDLE);
    bindless_active_tics_.clear();
    bindless_active_tics_.reserve(4096u);
    bindless_tsc_shadow_.assign(static_cast<size_t>(kBindlessTscSlots) * 8u, 0u);
    bindless_slot_init_[0] = bindless_slot_init_[1] = false;
    bindless_slot_dirty_[0] = bindless_slot_dirty_[1] = false;
    bindless_slot_full_dirty_[0] = bindless_slot_full_dirty_[1] = false;
    for (uint32_t s = 0u; s < kFramesInFlight; ++s) {
        if (!bindless_pending_sync_[s]) bindless_pending_sync_[s] = std::make_unique<BindlessDirtyMask>();
        else bindless_pending_sync_[s]->Clear();
        if (!bindless_flush_mask_[s]) bindless_flush_mask_[s] = std::make_unique<BindlessDirtyMask>();
        else bindless_flush_mask_[s]->Clear();
    }
    bindless_last_tic_pool_ = 0ull;
    bindless_last_tsc_pool_ = 0ull;
    bindless_last_maxwell_gob_ = false;
    bindless_tic_full_seeded_ = false;
    bindless_tsc_seeded_ = false;
    bindless_tic_map_epoch_ = 0ull;
    bindless_tsc_map_epoch_ = 0ull;
    bindless_tex_gen_ = 0u;
    bindless_tex_evict_epoch_ = 0u;
    bindless_tex_inval_seq_ = 0u;
    bindless_rt_epoch_ = 0ull;
    bindless_heap_ready_ = true;
    platform::Log("gpu_rec: lazily initialized set2 bindless TIC/TSC heap (%.2f MiB x %u, img=%zuB smp=%zuB)",
                  static_cast<double>(bindless_desc_size_) / (1024.0 * 1024.0),
                  kFramesInFlight, img_dsz, smp_dsz);
    return true;
}

void ParallelRecorder::ResetBindlessHeapState() {
    bindless_last_tic_pool_ = 0ull;
    bindless_last_tsc_pool_ = 0ull;
    seen_maxwell_bindless_ = false;
    bindless_last_maxwell_gob_ = false;
    bindless_tic_full_seeded_ = false;
    bindless_tsc_seeded_ = false;
    bindless_tic_map_epoch_ = 0ull;
    bindless_tsc_map_epoch_ = 0ull;
    bindless_tex_gen_ = 0u;
    bindless_tex_evict_epoch_ = 0u;
    bindless_tex_inval_seq_ = 0u;
    bindless_rt_epoch_ = 0ull;
    bindless_touch_cursor_ = 0u;
    bindless_retry_cursor_ = 0u;
    bindless_table_cache_cnt_ = 0u;
    bindless_was_sparse_ = false;
    replay_has_texture_history_ = false;
    bindless_slot_init_[0] = bindless_slot_init_[1] = false;
    bindless_slot_dirty_[0] = bindless_slot_dirty_[1] = false;
    bindless_slot_full_dirty_[0] = bindless_slot_full_dirty_[1] = false;
    for (uint32_t s = 0u; s < kFramesInFlight; ++s) {
        if (bindless_pending_sync_[s]) bindless_pending_sync_[s]->Clear();
        if (bindless_flush_mask_[s]) bindless_flush_mask_[s]->Clear();
    }
    if (!bindless_tic_shadow_.empty()) std::fill(bindless_tic_shadow_.begin(), bindless_tic_shadow_.end(), 0u);
    if (!bindless_tic_active_mask_.empty()) std::fill(bindless_tic_active_mask_.begin(), bindless_tic_active_mask_.end(), uint8_t{0u});
    if (!bindless_tic_bound_view_.empty()) std::fill(bindless_tic_bound_view_.begin(), bindless_tic_bound_view_.end(), VK_NULL_HANDLE);
    bindless_active_tics_.clear();
    if (!bindless_tsc_shadow_.empty()) std::fill(bindless_tsc_shadow_.begin(), bindless_tsc_shadow_.end(), 0u);
}

void ParallelRecorder::DestroyBindlessHeap() {
    bindless_heap_ready_ = false;
    ResetBindlessHeapState();
    for (uint32_t s = 0u; s < kFramesInFlight; ++s) {
        bindless_pending_sync_[s].reset();
        bindless_flush_mask_[s].reset();
    }
    bindless_tic_shadow_.clear();
    bindless_tic_active_mask_.clear();
    bindless_tic_bound_view_.clear();
    bindless_tsc_shadow_.clear();
    bindless_desc_buf_.Shutdown();
}

void ParallelRecorder::FlushBindlessDescSlot(uint32_t slot) {
    if (!bindless_heap_ready_ || !bindless_slot_dirty_[slot]) return;
    const size_t slot_base = static_cast<size_t>(slot) * bindless_desc_stride_;
    auto* fm = bindless_flush_mask_[slot].get();
    if (bindless_slot_full_dirty_[slot]) {
        bindless_desc_buf_.FlushCpuRange(slot_base, bindless_desc_size_);
        bindless_slot_full_dirty_[slot] = false;
        if (fm) fm->Clear();
    } else if (fm && !fm->Empty()) {
        const size_t img_dsz = ctx_->desc_buf_props.sampledImageDescriptorSize;
        const size_t smp_dsz = ctx_->desc_buf_props.samplerDescriptorSize;
        auto flush_bits = [&](const uint64_t* words, uint32_t n_words, uint8_t b, size_t dsz) {
            const size_t b_base = slot_base + static_cast<size_t>(bindless_b_off_[b]);
            size_t run_start = 0u, run_end = 0u;
            for (uint32_t w = 0u; w < n_words; ++w) {
                uint64_t bits = words[w];
                while (bits != 0ull) {
                    const uint32_t idx = (w << 6) | static_cast<uint32_t>(__builtin_ctzll(bits));
                    bits &= bits - 1ull;
                    const size_t lo = b_base + static_cast<size_t>(idx) * dsz;
                    const size_t hi = lo + dsz;
                    if (run_end == 0u) {
                        run_start = lo;
                        run_end = hi;
                    } else if (lo <= run_end + 64u) {
                        run_end = hi;
                    } else {
                        bindless_desc_buf_.FlushCpuRangeNoFence(run_start, run_end - run_start);
                        run_start = lo;
                        run_end = hi;
                    }
                }
            }
            if (run_end > run_start) {
                bindless_desc_buf_.FlushCpuRangeNoFence(run_start, run_end - run_start);
            }
        };
        for (uint8_t ib = 0u; ib < BindlessDirtyMask::kImgBindings; ++ib) {
            const uint8_t b = (ib < 4u) ? ib : 5u;
            if (fm->any_img[ib]) flush_bits(fm->img[ib], BindlessDirtyMask::kImgWords, b, img_dsz);
        }
        if (fm->any_smp) flush_bits(fm->smp, BindlessDirtyMask::kSmpWords, 4u, smp_dsz);
        bindless_desc_buf_.FlushCpuFence();
        fm->Clear();
    }
    bindless_slot_dirty_[slot] = false;
}

bool ParallelRecorder::ResolveBindlessCbufTableSpan(
    uint64_t tbl_gva, uint64_t tbl_sz_hint, const uint8_t* fastmem_base,
    TranslateSpanFn translate_span, uint64_t (*translate_va)(uint64_t, void*),
    TranslateSpanWorkerFn translate_span_ts, uint32_t wid, void* user,
    uint64_t* out_base, uint32_t* out_size, uint32_t* out_tbl_size) {
    if (out_base) *out_base = 0ull;
    if (out_size) *out_size = 0u;
    if (out_tbl_size) *out_tbl_size = 0u;
    if (tbl_gva < 0x100000ull || !fastmem_base) return false;
    const uint32_t frame = static_cast<uint32_t>(gpu_submit_seq_ + 1u);
    std::lock_guard<std::mutex> lk(bindless_table_mtx_);
    for (uint32_t i = 0u; i < bindless_table_cache_cnt_; ++i) {
        if (bindless_table_cache_[i].tbl_gva == tbl_gva && bindless_table_cache_[i].frame == frame) {
            if (bindless_table_cache_[i].heap_base == 0ull) return false;
            if (out_base) *out_base = bindless_table_cache_[i].heap_base;
            if (out_size) *out_size = bindless_table_cache_[i].heap_size;
            if (out_tbl_size) *out_tbl_size = bindless_table_cache_[i].tbl_size;
            return true;
        }
    }

    constexpr uint64_t kMaxScanBytes = 2ull * 1024ull * 1024ull; // up to 262,144 descriptors
    uint64_t scan_bytes = kMaxScanBytes;
    const uint32_t hint_lo = static_cast<uint32_t>(tbl_sz_hint & 0xFFFFFFFFull);
    const uint32_t hint_hi = static_cast<uint32_t>(tbl_sz_hint >> 32);
    if (hint_lo >= 64u && hint_lo <= 4u * 1024u * 1024u && (hint_lo & 7u) == 0u &&
        (hint_hi == 0u || static_cast<uint64_t>(hint_hi) * 8ull == hint_lo)) {
        // Vulkan ICD / NVN2 root descriptor table slot: {u64 tbl_va, u32 byte_size, u32 entry_count}
        scan_bytes = hint_lo;
    } else if (hint_lo == 0u && hint_hi >= 16u && hint_hi <= 524288u) {
        scan_bytes = static_cast<uint64_t>(hint_hi) * 8ull;
    } else if (hint_hi == 0u && hint_lo >= 16u && hint_lo <= 524288u) {
        const uint64_t from_cnt = static_cast<uint64_t>(hint_lo) * 8ull;
        if (from_cnt <= 4ull * 1024ull * 1024ull) scan_bytes = from_cnt;
    }

    struct Bucket {
        uint64_t key = 0;
        uint64_t min_va = UINT64_MAX;
        uint64_t max_end = 0;
        uint32_t count = 0;
    };
    Bucket buckets[16]{};
    uint32_t bucket_cnt = 0u;
    uint64_t global_min = UINT64_MAX;
    uint64_t global_max = 0ull;
    uint32_t total_valid = 0u;

    auto process_desc = [&](uint64_t desc) {
        if (desc == 0ull) return;
        const uint64_t d_va = (desc & 0xFFFFFFFFFull) << 4;
        if (d_va < 0x100000ull || d_va >= 0x10000000000ull) return;
        uint64_t d_sz = ((desc >> 45) & 0x7FFFFull) << 4;
        if (d_sz == 0ull) d_sz = 256ull;
        if (d_sz > 16ull * 1024ull * 1024ull) return;
        const uint64_t d_end = d_va + d_sz;
        if (d_va < global_min) global_min = d_va;
        if (d_end > global_max) global_max = d_end;
        ++total_valid;
        const uint64_t bkey = d_va >> 26; // 64 MiB buckets
        for (uint32_t bi = 0u; bi < bucket_cnt; ++bi) {
            if (buckets[bi].key == bkey) {
                if (d_va < buckets[bi].min_va) buckets[bi].min_va = d_va;
                if (d_end > buckets[bi].max_end) buckets[bi].max_end = d_end;
                ++buckets[bi].count;
                return;
            }
        }
        if (bucket_cnt < 16u) {
            buckets[bucket_cnt++] = {bkey, d_va, d_end, 1u};
        }
    };

    uint64_t scanned_bytes = 0ull;
    const GpuSsboRange* gw_tbl = FindCoveringGpuWrittenRange(tbl_gva, 8u);
    if (gw_tbl != nullptr && gw_tbl->hva >= ssbo_pool_.GpuBase() && ssbo_pool_.MappedBase() != nullptr) {
        const uint64_t rel = tbl_gva - gw_tbl->gva;
        const uint64_t avail = (gw_tbl->end > tbl_gva) ? (gw_tbl->end - tbl_gva) : 0ull;
        uint64_t lim = (avail < scan_bytes) ? avail : scan_bytes;
        const uint64_t pool_off = (gw_tbl->hva - ssbo_pool_.GpuBase()) + rel;
        if (pool_off < ssbo_pool_.Capacity()) {
            const uint64_t cap_rem = ssbo_pool_.Capacity() - pool_off;
            if (lim > cap_rem) lim = cap_rem;
            if (lim >= 8ull && ssbo_pool_.IsRangeResident(static_cast<size_t>(pool_off), static_cast<size_t>(lim))) {
                scanned_bytes = lim;
                const uint8_t* ptr = ssbo_pool_.MappedBase() + pool_off;
                for (uint64_t off = 0ull; off + 8ull <= lim; off += 8ull) {
                    uint64_t desc = 0ull;
                    std::memcpy(&desc, ptr + off, 8u);
                    process_desc(desc);
                }
            }
        }
    } else {
        uint64_t off = 0ull;
        while (off + 8ull <= scan_bytes) {
            uint64_t contig = 0ull;
            uint64_t cpu = 0ull;
            if (translate_span_ts != nullptr) {
                cpu = translate_span_ts(tbl_gva + off, &contig, wid, user);
            } else if (translate_span != nullptr) {
                cpu = translate_span(tbl_gva + off, &contig, user);
            } else if (translate_va != nullptr) {
                cpu = translate_va(tbl_gva + off, user);
                contig = 0x1000ull - ((tbl_gva + off) & 0xFFFull);
            }
            if (cpu < 0x100000ull || cpu >= 0x4000000000ull || contig < 8ull) break;
            const uint64_t take = ((scan_bytes - off) < contig) ? (scan_bytes - off) : contig;
            if (capture_reads_) capture_reads_->Observe(cpu, take);
            const uint8_t* ptr = fastmem_base + cpu;
            const uint64_t aligned = take & ~7ull;
            for (uint64_t k = 0ull; k < aligned; k += 8ull) {
                uint64_t desc = 0ull;
                std::memcpy(&desc, ptr + k, 8u);
                process_desc(desc);
            }
            off += aligned;
            if (aligned < take) break;
        }
        scanned_bytes = off;
    }

    const uint32_t tbl_size = static_cast<uint32_t>(
        std::min<uint64_t>(std::max<uint64_t>(scanned_bytes, 65536ull), 4ull * 1024ull * 1024ull));
    uint64_t best_base = 0ull;
    uint32_t best_size = 0u;
    if (total_valid > 0u) {
        constexpr uint64_t kMaxHeapSpan = 64ull * 1024ull * 1024ull;
        if (global_max > global_min && (global_max - global_min) <= kMaxHeapSpan) {
            best_base = global_min & ~15ull;
            uint64_t span = (global_max - best_base + 15ull) & ~15ull;
            if (span < 256ull) span = 256ull;
            if (span > kMaxHeapSpan) span = kMaxHeapSpan;
            best_size = static_cast<uint32_t>(span);
        } else if (bucket_cnt > 0u) {
            uint32_t best_b = 0u;
            for (uint32_t bi = 1u; bi < bucket_cnt; ++bi) {
                if (buckets[bi].count > buckets[best_b].count) best_b = bi;
            }
            best_base = buckets[best_b].min_va & ~15ull;
            uint64_t span = (buckets[best_b].max_end - best_base + 15ull) & ~15ull;
            if (span < 256ull) span = 256ull;
            if (span > kMaxHeapSpan) span = kMaxHeapSpan;
            best_size = static_cast<uint32_t>(span);
        }
    }

    if (bindless_table_cache_cnt_ > 0u && bindless_table_cache_[0].frame != frame) {
        bindless_table_cache_cnt_ = 0u;
    }
    bool updated = false;
    for (uint32_t i = 0u; i < bindless_table_cache_cnt_; ++i) {
        if (bindless_table_cache_[i].tbl_gva == tbl_gva) {
            bindless_table_cache_[i] = {tbl_gva, best_base, best_size, tbl_size, frame};
            updated = true;
            break;
        }
    }
    if (!updated && bindless_table_cache_cnt_ < kMaxBindlessTableCache) {
        bindless_table_cache_[bindless_table_cache_cnt_++] = {tbl_gva, best_base, best_size, tbl_size, frame};
    }
    static uint32_t s_bt_logs = 0u;
    if (best_base != 0ull && s_bt_logs < 8u) {
        ++s_bt_logs;
        platform::Log("gpu_rec: bindless_cbuf_table tbl=0x%llx(%.2f MiB) -> heap=0x%llx size=%.2f MiB (valid=%u)",
                      static_cast<unsigned long long>(tbl_gva),
                      static_cast<double>(tbl_size) / (1024.0 * 1024.0),
                      static_cast<unsigned long long>(best_base),
                      static_cast<double>(best_size) / (1024.0 * 1024.0), total_valid);
    }
    if (best_base == 0ull) return false;
    if (out_base) *out_base = best_base;
    if (out_size) *out_size = best_size;
    if (out_tbl_size) *out_tbl_size = tbl_size;
    return true;
}

void ParallelRecorder::SyncBindlessTicTscHeap(
    uint64_t tic_pool_va, uint64_t tsc_pool_va, const uint8_t* fastmem_base,
    TranslateSpanFn translate_span, uint64_t (*translate_va)(uint64_t, void*), void* user,
    VkCommandBuffer (*ensure_cb)(void*), void (*flush_cb)(void*), void* cb_user, uint64_t cur_rt_frame,
    const BindlessDemand* demand, bool is_maxwell_gob) {
    static_assert(kBindlessTicSlots == BindlessDemand::kSlots);
    if (!EnsureBindlessTicHeapInit(ensure_cb, cb_user)) return;
    uint8_t* mapped = bindless_desc_buf_.MappedBase();
    if (!mapped) return;
    const uint32_t slot = cur_slot_;
    const uint32_t other = slot ^ 1u;
    uint8_t* slot_ptr = mapped + static_cast<size_t>(slot) * bindless_desc_stride_;
    const uint8_t* other_ptr = mapped + static_cast<size_t>(other) * bindless_desc_stride_;
    const size_t img_dsz = ctx_->desc_buf_props.sampledImageDescriptorSize;
    const size_t smp_dsz = ctx_->desc_buf_props.samplerDescriptorSize;

    auto fill_slot_dummies = [&](uint8_t* dst, bool do_tics, bool do_tscs) {
        if (do_tics) {
            static constexpr uint8_t kImgB[BindlessDirtyMask::kImgBindings] = {0u, 1u, 2u, 3u, 5u};
            for (const uint8_t b : kImgB) {
                uint8_t* bp = dst + bindless_b_off_[b];
                for (uint32_t i = 0u; i < kBindlessTicSlots; ++i) {
                    std::memcpy(bp + static_cast<size_t>(i) * img_dsz, bindless_dummy_desc_[b], img_dsz);
                }
            }
        }
        if (do_tscs) {
            uint8_t* bp = dst + bindless_b_off_[4];
            for (uint32_t i = 0u; i < kBindlessTscSlots; ++i) {
                std::memcpy(bp + static_cast<size_t>(i) * smp_dsz, bindless_dummy_desc_[4], smp_dsz);
            }
        }
    };

    auto* fl_mask = bindless_flush_mask_[slot].get();
    auto* ps_cur = bindless_pending_sync_[slot].get();
    auto* ps_other = bindless_pending_sync_[other].get();

    auto mark_flush_slot = [&](uint8_t b, uint32_t idx) {
        bindless_slot_dirty_[slot] = true;
        if (!bindless_slot_full_dirty_[slot] && fl_mask) {
            if (fl_mask->Set(b, idx) && fl_mask->count >= 16384u) {
                bindless_slot_full_dirty_[slot] = true;
                fl_mask->Clear();
            }
        }
    };

    const bool tic_mode_reset =
        (bindless_last_tic_pool_ != 0ull && is_maxwell_gob != bindless_last_maxwell_gob_);
    const bool tic_pool_reset =
        (tic_pool_va != 0ull && bindless_last_tic_pool_ != 0ull && tic_pool_va != bindless_last_tic_pool_) ||
        tic_mode_reset;
    const bool tsc_pool_reset =
        (tsc_pool_va != 0ull && bindless_last_tsc_pool_ != 0ull && tsc_pool_va != bindless_last_tsc_pool_);

    if (!bindless_slot_init_[slot]) {
        if (bindless_slot_init_[other] && !(tic_pool_reset && tsc_pool_reset)) {
            std::memcpy(slot_ptr, other_ptr, static_cast<size_t>(bindless_desc_size_));
        } else {
            fill_slot_dummies(slot_ptr, true, true);
        }
        if (ps_cur) ps_cur->Clear();
        bindless_slot_init_[slot] = true;
        bindless_slot_dirty_[slot] = true;
        bindless_slot_full_dirty_[slot] = true;
        if (fl_mask) fl_mask->Clear();
    } else if (ps_cur && !ps_cur->Empty()) {
        if (!tic_pool_reset) {
            for (uint8_t ib = 0u; ib < BindlessDirtyMask::kImgBindings; ++ib) {
                if (!ps_cur->any_img[ib]) continue;
                const uint8_t b = (ib < 4u) ? ib : 5u;
                const size_t b_off = static_cast<size_t>(bindless_b_off_[b]);
                for (uint32_t w = 0u; w < BindlessDirtyMask::kImgWords; ++w) {
                    uint64_t bits = ps_cur->img[ib][w];
                    while (bits != 0ull) {
                        const uint32_t idx = (w << 6) | static_cast<uint32_t>(__builtin_ctzll(bits));
                        bits &= bits - 1ull;
                        const size_t off = b_off + static_cast<size_t>(idx) * img_dsz;
                        std::memcpy(slot_ptr + off, other_ptr + off, img_dsz);
                        mark_flush_slot(b, idx);
                    }
                }
            }
        }
        if (!tsc_pool_reset && ps_cur->any_smp) {
            const size_t b_off = static_cast<size_t>(bindless_b_off_[4]);
            for (uint32_t w = 0u; w < BindlessDirtyMask::kSmpWords; ++w) {
                uint64_t bits = ps_cur->smp[w];
                while (bits != 0ull) {
                    const uint32_t idx = (w << 6) | static_cast<uint32_t>(__builtin_ctzll(bits));
                    bits &= bits - 1ull;
                    const size_t off = b_off + static_cast<size_t>(idx) * smp_dsz;
                    std::memcpy(slot_ptr + off, other_ptr + off, smp_dsz);
                    mark_flush_slot(4u, idx);
                }
            }
        }
        ps_cur->Clear();
    }

    auto write_img_desc = [&](uint8_t b, uint32_t idx, const void* bytes) {
        const size_t off = static_cast<size_t>(bindless_b_off_[b]) + static_cast<size_t>(idx) * img_dsz;
        std::memcpy(slot_ptr + off, bytes, img_dsz);
        mark_flush_slot(b, idx);
        if (bindless_slot_init_[other] && ps_other) ps_other->Set(b, idx);
    };
    auto write_smp_desc = [&](uint32_t idx, const void* bytes) {
        const size_t off = static_cast<size_t>(bindless_b_off_[4]) + static_cast<size_t>(idx) * smp_dsz;
        std::memcpy(slot_ptr + off, bytes, smp_dsz);
        mark_flush_slot(4u, idx);
        if (bindless_slot_init_[other] && ps_other) ps_other->Set(4u, idx);
    };
    auto clear_tic_slot = [&](uint32_t idx) {
        const uint8_t m = bindless_tic_active_mask_[idx];
        for (uint8_t b = 0u; b < 4u; ++b) {
            if ((m & (1u << b)) != 0u) write_img_desc(b, idx, bindless_dummy_desc_[b]);
        }
        if ((m & 0x40u) != 0u) write_img_desc(5u, idx, bindless_dummy_desc_[5]);
        bindless_tic_active_mask_[idx] = 0u;
        bindless_tic_bound_view_[idx] = VK_NULL_HANDLE;
    };

    if ((tic_pool_va != 0ull && tic_pool_va != bindless_last_tic_pool_) || tic_mode_reset) {
        if (bindless_last_tic_pool_ != 0ull) {
            fill_slot_dummies(slot_ptr, true, false);
            bindless_slot_init_[other] = false;
            if (ps_other) ps_other->Clear();
            bindless_slot_dirty_[slot] = true;
            bindless_slot_full_dirty_[slot] = true;
            if (fl_mask) fl_mask->Clear();
            std::fill(bindless_tic_shadow_.begin(), bindless_tic_shadow_.end(), 0u);
            std::fill(bindless_tic_active_mask_.begin(), bindless_tic_active_mask_.end(), uint8_t{0u});
            std::fill(bindless_tic_bound_view_.begin(), bindless_tic_bound_view_.end(), VK_NULL_HANDLE);
            bindless_active_tics_.clear();
        }
        if (tic_pool_va != 0ull) bindless_last_tic_pool_ = tic_pool_va;
        bindless_last_maxwell_gob_ = is_maxwell_gob;
        bindless_tic_full_seeded_ = false;
    }
    if (tsc_pool_va != 0ull && tsc_pool_va != bindless_last_tsc_pool_) {
        if (bindless_last_tsc_pool_ != 0ull) {
            fill_slot_dummies(slot_ptr, false, true);
            bindless_slot_init_[other] = false;
            if (ps_other) ps_other->Clear();
            bindless_slot_dirty_[slot] = true;
            bindless_slot_full_dirty_[slot] = true;
            if (fl_mask) fl_mask->Clear();
            std::fill(bindless_tsc_shadow_.begin(), bindless_tsc_shadow_.end(), 0u);
        }
        bindless_last_tsc_pool_ = tsc_pool_va;
        bindless_tsc_seeded_ = false;
    }

    uint32_t spec_uploads = 0u;
#ifndef MARIACHII_HOST_BUILD
    const size_t spec_vram_limit = (static_cast<size_t>(HOT_PARAM(tex_vram_soft_mib)) * 7u / 8u) << 20;
    constexpr uint32_t kMaxSpecUploadsPerFrame = 64u;
#endif

    auto resolve_one_tic = [&](uint32_t idx, const uint32_t tic[8], bool skip_if_same_view,
                               bool allow_speculative_upload, bool bounded_fallback) {
        const uint32_t tic_fmt = tic[0] & 0x7Fu;
        const uint64_t tex_gva = (static_cast<uint64_t>(tic[2] & 0xFFFFu) << 32) | tic[1];
        const uint32_t hdr_ver = (tic[2] >> 21) & 7u;
        const uint32_t width = (tic[4] & 0xFFFFu) + 1u;
        const uint32_t height = (tic[5] & 0xFFFFu) + 1u;
        const uint32_t depth = ((tic[5] >> 16) & 0x3FFFu) + 1u;
        const uint32_t tex_type = (tic[4] >> 23) & 0xFu;
        const bool srgb = ((tic[4] >> 22) & 1u) != 0u;
        const uint32_t swizzle_bits = (tic[0] >> 19) & 0xFFFu;
        const uint32_t comp_type = (tic[0] >> 7) & 7u;
        if (hdr_ver == 0u || tex_type == 0u || tex_type == 6u || tex_gva < 0x100000ull ||
            width == 0u || height == 0u || width > 16384u || height > 16384u) {
            clear_tic_slot(idx);
            return;
        }
        uint8_t new_mask = 0u;
        VkImageView primary_view = VK_NULL_HANDLE;
        VkImageView arr_view = VK_NULL_HANDLE;
        VkImageViewType primary_vt = VK_IMAGE_VIEW_TYPE_MAX_ENUM;
        bool is_live_surf = false;
        bool neg_cached = false;

        // 1. Check live GPU surfaces (rt_pool_ / vol_pool_ / depth_pool_) via ImageRegistry.
        {
            SurfaceQuery sq{};
            sq.gpu_va = tex_gva;
            sq.width = width;
            sq.height = height;
            sq.depth = depth;
            sq.tex_type = tex_type;
            sq.tic_fmt = tic_fmt;
            sq.want_vk_fmt = TicFormatToRtVk(tic_fmt, comp_type, srgb);
            sq.srgb = srgb;
            SurfaceMatch sm = image_registry_.Find(sq);
            if (!sm.matched && image_registry_.HasAnyCpuVa() && translate_va != nullptr) {
                const uint64_t tcva = translate_va(tex_gva, user);
                if (tcva >= 0x100000ull && tcva < 0x4000000000ull) {
                    sm = image_registry_.FindByCpuVa(tcva, sq);
                }
            }
            if (sm.matched) {
                bool valid_live = true;
                if (sm.kind == SurfaceKind::Rt) {
                    valid_live = (sm.slot < kMaxRtSlots && rt_pool_[sm.slot].image != VK_NULL_HANDLE &&
                                  (rt_pool_[sm.slot].ever_rendered || rt_pool_[sm.slot].used_this_frame));
                } else if (sm.kind == SurfaceKind::Depth) {
                    valid_live = (sm.slot < depth_pool_active_ && depth_pool_[sm.slot].image != VK_NULL_HANDLE);
                } else if (sm.kind == SurfaceKind::Vol) {
                    valid_live = (sm.slot < vol_pool_active_ && vol_pool_[sm.slot].image != VK_NULL_HANDLE);
                }
                if (valid_live) {
                    const uint32_t reg_ct = (sm.kind == SurfaceKind::Depth)
                                                ? tegra::TicSampledCompType(tic[0]) : comp_type;
                    uint32_t tic_base_mip = 0u, tic_mip_count = 0u;
                    DecodeTicMipRange(tic, tex_type, tic_base_mip, tic_mip_count);
                    const CachedTexture* reg_tex = ResolveRegistryMatchSwizzled(
                        sm, swizzle_bits, tic_fmt, reg_ct, cur_rt_frame, /*allow_create=*/true,
                        tex_type == 5u, UINT32_MAX, sq.want_vk_fmt, tic_base_mip, tic_mip_count);
                    if (reg_tex != nullptr && reg_tex->view != VK_NULL_HANDLE) {
                        primary_view = reg_tex->view;
                        is_live_surf = true;
                        if (sm.kind == SurfaceKind::Vol) {
                            const auto& vl = vol_pool_[sm.slot];
                            if (sm.view == SurfaceViewVariant::Cube) primary_vt = VK_IMAGE_VIEW_TYPE_CUBE;
                            else if (sm.view == SurfaceViewVariant::CubeArray) primary_vt = VK_IMAGE_VIEW_TYPE_CUBE_ARRAY;
                            else if (vl.tex_type == 2u) primary_vt = VK_IMAGE_VIEW_TYPE_3D;
                            else primary_vt = VK_IMAGE_VIEW_TYPE_2D_ARRAY;
                        } else if (sm.kind == SurfaceKind::Depth) {
                            primary_vt = (sm.view == SurfaceViewVariant::DepthArray || tex_type == 5u)
                                             ? VK_IMAGE_VIEW_TYPE_2D_ARRAY : VK_IMAGE_VIEW_TYPE_2D;
                        } else {
                            primary_vt = (tex_type == 5u && !reg_tex->view_is_2d)
                                             ? VK_IMAGE_VIEW_TYPE_2D_ARRAY : VK_IMAGE_VIEW_TYPE_2D;
                        }
                    }
                }
            }
        }

        // 2. Otherwise resolve from TextureCache (find or upload on upload_cb_).
        if (primary_view == VK_NULL_HANDLE) {
            const uint32_t min_mip = tic[7] & 0xFu;
            const uint32_t res_max_mip = (tic[7] >> 4) & 0xFu;
            const bool maxwell_gob =
                (is_maxwell_gob || (((tic[2] >> 24) & 1u) != 0u)) && !IsNativeOrderRange(tex_gva, 1u);
            const uint64_t vkey = (static_cast<uint64_t>(tic_fmt) & 0x7Full) |
                                  ((static_cast<uint64_t>(comp_type) & 7ull) << 7) |
                                  ((srgb ? 1ull : 0ull) << 10) |
                                  ((static_cast<uint64_t>(tex_type) & 0xFull) << 11) |
                                  ((static_cast<uint64_t>(swizzle_bits) & 0xFFFull) << 16) |
                                  ((static_cast<uint64_t>(depth) & 0xFFFFull) << 28) |
                                  ((static_cast<uint64_t>(min_mip) & 0xFull) << 44) |
                                  ((static_cast<uint64_t>(res_max_mip) & 0xFull) << 48) |
                                  ((maxwell_gob ? 1ull : 0ull) << 52);
            const bool block_linear = (hdr_ver == 3u || hdr_ver == 4u);
            const uint32_t bh_gobs = 1u << ((tic[3] >> 3) & 7u);
            const uint32_t bd_gobs = 1u << ((tic[3] >> 6) & 7u);
            const uint32_t tws = (tic[3] >> 10) & 7u;
            const uint32_t pitch = (!block_linear && (hdr_ver == 1u || hdr_ver == 2u))
                                       ? ((tic[3] & 0xFFFFu) << 5) : 0u;
            const uint32_t max_mip = (tic[3] >> 28) & 0xFu;

            const bool is_sparse_array = (tex_type == 5u && depth >= 2u && depth <= 2048u && block_linear &&
                                          (width > 4096u || height > 4096u ||
                                           static_cast<uint64_t>(width) * height * depth > 8ull * 1024ull * 1024ull));
            const CachedTexture* ct = tex_cache_.Find(tex_gva, width, height, vkey);
            const bool can_spec_upload = allow_speculative_upload
#ifndef MARIACHII_HOST_BUILD
                                         && (!bounded_fallback ||
                                             ((spec_uploads < kMaxSpecUploadsPerFrame) &&
                                              (tex_cache_.VramBytes() < spec_vram_limit)))
#else
                                         && (!bounded_fallback || !replay_has_texture_history_)
#endif
                ;
            if (is_sparse_array && translate_span != nullptr && fastmem_base != nullptr) {
                if ((ct == nullptr && can_spec_upload) || (ct != nullptr && tex_cache_.NeedsSparseRefresh(ct))) {
                    const bool was_new = (ct == nullptr);
                    VkCommandBuffer cb = ensure_cb ? ensure_cb(cb_user) : VK_NULL_HANDLE;
                    if (cb != VK_NULL_HANDLE) {
                        bool staging_full = false;
                        ct = tex_cache_.UploadSparseArrayFromTic(
                            cb, tex_gva, fastmem_base, translate_span, user,
                            width, height, depth, tic_fmt, srgb, block_linear, bh_gobs, swizzle_bits,
                            comp_type, max_mip, min_mip, tws, res_max_mip, &staging_full, maxwell_gob);
                        if (staging_full && flush_cb) {
                            flush_cb(cb_user);
                            cb = ensure_cb(cb_user);
                            if (cb != VK_NULL_HANDLE) {
                                ct = tex_cache_.UploadSparseArrayFromTic(
                                    cb, tex_gva, fastmem_base, translate_span, user,
                                    width, height, depth, tic_fmt, srgb, block_linear, bh_gobs, swizzle_bits,
                                    comp_type, max_mip, min_mip, tws, res_max_mip, &staging_full, maxwell_gob);
                            }
                        }
                        if (was_new && ct != nullptr && bounded_fallback) ++spec_uploads;
                    }
                }
            } else if (ct == nullptr && can_spec_upload && fastmem_base != nullptr) {
                uint64_t tex_contig = 0ull;
                const uint64_t tex_cpu = translate_span ? translate_span(tex_gva, &tex_contig, user)
                                                        : (translate_va ? translate_va(tex_gva, user) : 0ull);
                if (tex_cpu >= 0x100000ull && tex_cpu < 0x4000000000ull) {
                    VkCommandBuffer cb = ensure_cb ? ensure_cb(cb_user) : VK_NULL_HANDLE;
                    if (cb != VK_NULL_HANDLE) {
                        bool staging_full = false;
                        ct = tex_cache_.UploadFromTic(
                            cb, tex_gva, fastmem_base + tex_cpu,
                            width, height, tic_fmt, srgb, block_linear, bh_gobs, pitch, swizzle_bits,
                            &staging_full, depth, bd_gobs, tex_type, comp_type, max_mip, min_mip,
                            tws, res_max_mip, static_cast<size_t>(tex_contig), maxwell_gob,
                            {fastmem_base, translate_span, user, capture_reads_});
                        if (ct == nullptr && staging_full && flush_cb) {
                            flush_cb(cb_user);
                            cb = ensure_cb(cb_user);
                            if (cb != VK_NULL_HANDLE) {
                                ct = tex_cache_.UploadFromTic(
                                    cb, tex_gva, fastmem_base + tex_cpu,
                                    width, height, tic_fmt, srgb, block_linear, bh_gobs, pitch, swizzle_bits,
                                    &staging_full, depth, bd_gobs, tex_type, comp_type, max_mip, min_mip,
                                    tws, res_max_mip, static_cast<size_t>(tex_contig), maxwell_gob,
                                    {fastmem_base, translate_span, user, capture_reads_});
                            }
                        }
                        if (ct != nullptr && bounded_fallback) ++spec_uploads;
                    }
                }
            }
            if (ct != nullptr && ct->view != VK_NULL_HANDLE) {
                primary_view = ct->view;
                primary_vt = tex_cache_.ViewTypeOf(ct);
                if (primary_vt == VK_IMAGE_VIEW_TYPE_2D && ct->view_2d_array != VK_NULL_HANDLE) {
                    arr_view = ct->view_2d_array;
                }
            } else if (ct != nullptr) {
                neg_cached = true;
            }
        }

        // Fast-path: if the resolved view and target binding mask match what is already
        // populated in both descriptor buffer slots, skip GetDescriptorEXT and clflushopt.
        if (skip_if_same_view && primary_view != VK_NULL_HANDLE && primary_view == bindless_tic_bound_view_[idx]) {
            uint8_t want_mask = 0u;
            if (primary_vt == VK_IMAGE_VIEW_TYPE_2D) {
                want_mask = (arr_view != VK_NULL_HANDLE) ? 0x03u : 0x01u;
            } else if (primary_vt == VK_IMAGE_VIEW_TYPE_2D_ARRAY) {
                want_mask = 0x02u;
            } else if (primary_vt == VK_IMAGE_VIEW_TYPE_CUBE) {
                want_mask = 0x04u;
            } else if (primary_vt == VK_IMAGE_VIEW_TYPE_3D) {
                want_mask = 0x08u;
            } else if (primary_vt == VK_IMAGE_VIEW_TYPE_CUBE_ARRAY) {
                want_mask = 0x40u;
            }
            const uint8_t want_final = want_mask | (is_live_surf ? 0x10u : 0u);
            if (want_mask != 0u && bindless_tic_active_mask_[idx] == want_final) {
                return;
            }
        }

        auto write_view_to_binding = [&](uint8_t b, VkImageView iv) {
            VkDescriptorImageInfo dii{};
            dii.imageView = iv;
            dii.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            VkDescriptorGetInfoEXT dgi{};
            dgi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT;
            dgi.type = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
            dgi.data.pSampledImage = &dii;
            uint8_t raw[64]{};
            ctx_->GetDescriptorEXT(ctx_->device, &dgi, img_dsz, raw);
            write_img_desc(b, idx, raw);
            new_mask |= (b < 4u) ? static_cast<uint8_t>(1u << b) : uint8_t{0x40u};
        };

        if (primary_view != VK_NULL_HANDLE) {
            if (primary_vt == VK_IMAGE_VIEW_TYPE_2D) {
                write_view_to_binding(0u, primary_view);
                if (arr_view != VK_NULL_HANDLE) write_view_to_binding(1u, arr_view);
            } else if (primary_vt == VK_IMAGE_VIEW_TYPE_2D_ARRAY) {
                write_view_to_binding(1u, primary_view);
            } else if (primary_vt == VK_IMAGE_VIEW_TYPE_CUBE) {
                write_view_to_binding(2u, primary_view);
            } else if (primary_vt == VK_IMAGE_VIEW_TYPE_3D) {
                write_view_to_binding(3u, primary_view);
            } else if (primary_vt == VK_IMAGE_VIEW_TYPE_CUBE_ARRAY) {
                write_view_to_binding(5u, primary_view);
            }
        }
        const uint8_t old_mask = bindless_tic_active_mask_[idx] & 0x4Fu;
        const uint8_t cleared = static_cast<uint8_t>(old_mask & ~new_mask);
        for (uint8_t b = 0u; b < 4u; ++b) {
            if ((cleared & (1u << b)) != 0u) write_img_desc(b, idx, bindless_dummy_desc_[b]);
        }
        if ((cleared & 0x40u) != 0u) write_img_desc(5u, idx, bindless_dummy_desc_[5]);
        const uint8_t final_mask =
            new_mask | (is_live_surf ? 0x10u : (new_mask == 0u ? (neg_cached ? 0x80u : 0x20u) : 0u));
        if (bindless_tic_active_mask_[idx] == 0u && final_mask != 0u) {
            bindless_active_tics_.push_back(idx);
        }
        bindless_tic_active_mask_[idx] = final_mask;
        bindless_tic_bound_view_[idx] = primary_view;
    };

    uint32_t tic_updated = 0u;
    uint32_t tsc_updated = 0u;
    if (demand && tic_pool_va >= 0x100000ull && fastmem_base && !(tic_pool_va & 31u)) {
        // Retire unreachable slots and clear ONLY their 32-byte shadow entry so the next
        // unrestricted pass re-evaluates them without a 2 MiB full-table shadow wipe.
        const uint64_t cur_inval_seq = tex_cache_.InvalViewSeq();
        const uint64_t inval_delta = cur_inval_seq - bindless_tex_inval_seq_;
        const bool tex_evict_changed =
            (tex_cache_.EvictEpoch() != bindless_tex_evict_epoch_) ||
            (inval_delta > TextureCache::kInvalViewRing);
        VkImageView inval_views[TextureCache::kInvalViewRing]{};
        uint32_t inval_view_cnt = 0u;
        if (!tex_evict_changed && inval_delta > 0u) {
            for (uint64_t s = bindless_tex_inval_seq_; s < cur_inval_seq; ++s) {
                const VkImageView v = tex_cache_.InvalViewAt(s);
                if (v != VK_NULL_HANDLE) inval_views[inval_view_cnt++] = v;
            }
        }
        auto view_was_invalidated = [&](VkImageView v) -> bool {
            if (inval_view_cnt == 0u || v == VK_NULL_HANDLE) return false;
            for (uint32_t k = 0u; k < inval_view_cnt; ++k) {
                if (inval_views[k] == v) return true;
            }
            return false;
        };
        const bool tex_gen_changed = (tex_cache_.Generation() != bindless_tex_gen_);
        const bool rt_ep_changed = (rt_struct_epoch_ != bindless_rt_epoch_);
        size_t keep = 0;
        for (const auto index : bindless_active_tics_) {
            if (!demand->Contains(index)) {
                clear_tic_slot(index);
                std::memset(&bindless_tic_shadow_[static_cast<size_t>(index) * 8u], 0, 32u);
            } else if (bindless_tic_active_mask_[index]) {
                bindless_active_tics_[keep++] = index;
            }
        }
        bindless_active_tics_.resize(keep);
        demand->Visit([&](uint32_t idx) {
            const uint64_t address = tic_pool_va + static_cast<uint64_t>(idx) * 32u;
            uint64_t len = 32;
            const uint64_t cpu = translate_span ? translate_span(address, &len, user)
                                               : translate_va ? translate_va(address, user) : 0;
            auto* sh = &bindless_tic_shadow_[static_cast<size_t>(idx) * 8u];
            if (cpu < 0x100000ull || cpu > 0x4000000000ull - 32 || len < 32) {
                std::memset(sh, 0, 32);
                clear_tic_slot(idx);
                return;
            }
            if (capture_reads_) capture_reads_->Observe(cpu, 32);
            const bool changed = std::memcmp(sh, fastmem_base + cpu, 32) != 0;
            if (changed) {
                std::memcpy(sh, fastmem_base + cpu, 32);
                ++tic_updated;
            }
            const uint8_t cur_mask = bindless_tic_active_mask_[idx];
            const bool slot_view_inval = view_was_invalidated(bindless_tic_bound_view_[idx]);
            const bool need_recheck = changed || tex_evict_changed || slot_view_inval || rt_ep_changed ||
                                      (tex_gen_changed && ((cur_mask & 0x20u) != 0u || (cur_mask & 0x0Fu) == 0u));
            resolve_one_tic(idx, sh, !need_recheck,
                            /*allow_speculative_upload=*/true, /*bounded_fallback=*/false);
        });
        bindless_active_tics_.erase(std::remove_if(bindless_active_tics_.begin(), bindless_active_tics_.end(),
            [&](uint32_t i) { return !bindless_tic_active_mask_[i]; }), bindless_active_tics_.end());
        bindless_tex_gen_ = tex_cache_.Generation();
        bindless_tex_evict_epoch_ = tex_cache_.EvictEpoch();
        bindless_tex_inval_seq_ = cur_inval_seq;
        bindless_rt_epoch_ = rt_struct_epoch_;
        bindless_was_sparse_ = true;
        bindless_tic_full_seeded_ = false;
    } else if (tic_pool_va >= 0x100000ull && fastmem_base != nullptr) {
        if (bindless_was_sparse_) {
            // Retired slots already zeroed their shadow entries on eviction; surviving active
            // slots remain valid without a 2 MiB shadow wipe. Force one dirty-page-free scan
            // against bindless_tic_shadow_ to pick up any untouched/new guest TIC entries.
            bindless_was_sparse_ = false;
            bindless_tic_full_seeded_ = false;
        }
        const bool can_skip_clean_tic =
            bindless_tic_full_seeded_ && capture_reads_ == nullptr &&
            HasDirtyPageTracking() && cur_tlb_epoch_ != 0ull &&
            bindless_tic_map_epoch_ == cur_tlb_epoch_;
        const uint64_t total_tic_bytes = static_cast<uint64_t>(kBindlessTicSlots) * 32ull;
        uint64_t off = 0ull;
        while (off < total_tic_bytes) {
            uint64_t contig = 0ull;
            const uint64_t cpu = translate_span ? translate_span(tic_pool_va + off, &contig, user)
                                                : (contig = 0x1000ull - ((tic_pool_va + off) & 0xFFFull),
                                                   translate_va ? translate_va(tic_pool_va + off, user) : 0ull);
            if (cpu < 0x100000ull || cpu >= 0x4000000000ull || contig == 0ull) {
                const uint64_t skip = (contig > 0ull) ? contig : (0x1000ull - ((tic_pool_va + off) & 0xFFFull));
                const uint32_t i0 = static_cast<uint32_t>(off >> 5);
                const uint32_t i1 = static_cast<uint32_t>(std::min<uint64_t>(off + skip, total_tic_bytes) >> 5);
                for (uint32_t idx = i0; idx < i1; ++idx) {
                    if (bindless_tic_active_mask_[idx] != 0u) {
                        std::memset(&bindless_tic_shadow_[static_cast<size_t>(idx) * 8u], 0, 32u);
                        clear_tic_slot(idx);
                    }
                }
                off += skip;
                continue;
            }
            const uint64_t take = std::min<uint64_t>(contig, total_tic_bytes - off);
            if (can_skip_clean_tic && !IsDirtyPageRange(cpu, take)) {
                off += take;
                continue;
            }
            if (capture_reads_) capture_reads_->Observe(cpu, take);
            const uint8_t* ptr = fastmem_base + cpu;
            uint64_t k = 0ull;
            while (k + 32ull <= take) {
                if (can_skip_clean_tic) {
                    const uint64_t pg_rem = std::min<uint64_t>(
                        static_cast<uint64_t>(cpu::kDirtyPageSize) -
                            ((cpu + k) & static_cast<uint64_t>(cpu::kDirtyPageSize - 1u)),
                        take - k);
                    if (pg_rem >= 32ull && (pg_rem & 31ull) == 0ull && !IsDirtyPageRange(cpu + k, pg_rem)) {
                        k += pg_rem;
                        continue;
                    }
                }
                const uint32_t idx = static_cast<uint32_t>((off + k) >> 5);
                uint32_t* sh = &bindless_tic_shadow_[static_cast<size_t>(idx) * 8u];
                if (std::memcmp(sh, ptr + k, 32u) != 0) {
                    std::memcpy(sh, ptr + k, 32u);
                    resolve_one_tic(idx, sh, /*skip_if_same_view=*/true,
                                    /*allow_speculative_upload=*/true, /*bounded_fallback=*/true);
                    ++tic_updated;
                }
                k += 32ull;
            }
            off += (k > 0ull) ? k : take;
        }
        bindless_tic_full_seeded_ = true;
        bindless_tic_map_epoch_ = cur_tlb_epoch_;

        // Re-check live surfaces (fast-path skips descriptor writes when view is unchanged),
        // handle newly created RT/vol/depth overlays via Bloom filter, retry previously unresolved
        // (0x20) slots when new textures upload, and touch a rotating window of static TextureCache
        // entries each frame (sweeping all static slots only on eviction/invalidation or capture).
        const uint64_t cur_inval_seq = tex_cache_.InvalViewSeq();
        const uint64_t inval_delta = cur_inval_seq - bindless_tex_inval_seq_;
        const bool tex_evict_changed =
            (tex_cache_.EvictEpoch() != bindless_tex_evict_epoch_) ||
            (inval_delta > TextureCache::kInvalViewRing);
        VkImageView inval_views[TextureCache::kInvalViewRing]{};
        uint32_t inval_view_cnt = 0u;
        if (!tex_evict_changed && inval_delta > 0u) {
            for (uint64_t s = bindless_tex_inval_seq_; s < cur_inval_seq; ++s) {
                const VkImageView v = tex_cache_.InvalViewAt(s);
                if (v != VK_NULL_HANDLE) inval_views[inval_view_cnt++] = v;
            }
        }
        const bool tex_gen_changed = (tex_cache_.Generation() != bindless_tex_gen_);
        const bool rt_ep_changed = (rt_struct_epoch_ != bindless_rt_epoch_);
        const bool touch_all_static = tex_evict_changed || (capture_reads_ != nullptr);
        const size_t n_act = bindless_active_tics_.size();
        const size_t win_start = (n_act > 0u) ? (bindless_touch_cursor_ % n_act) : 0u;
        constexpr size_t kStaticTouchPerFrame = 256u;
        size_t keep = 0u;
        for (size_t ai = 0u; ai < n_act; ++ai) {
            const uint32_t idx = bindless_active_tics_[ai];
            const uint8_t mask = bindless_tic_active_mask_[idx];
            if (mask == 0u) continue;
            bindless_active_tics_[keep++] = idx;
            const uint32_t* tic = &bindless_tic_shadow_[static_cast<size_t>(idx) * 8u];
            if ((mask & 0x10u) != 0u) {
                const bool in_rot_win =
                    touch_all_static || rt_ep_changed ||
                    (((ai >= win_start) ? (ai - win_start) : (n_act - win_start + ai)) < kStaticTouchPerFrame);
                if (in_rot_win) {
                    resolve_one_tic(idx, tic, /*skip_if_same_view=*/true,
                                    /*allow_speculative_upload=*/false, /*bounded_fallback=*/true);
                }
                continue;
            }
            if ((mask & 0x20u) != 0u) {
                const bool can_retry_spec =
#ifndef MARIACHII_HOST_BUILD
                    (spec_uploads < kMaxSpecUploadsPerFrame) && (tex_cache_.VramBytes() < spec_vram_limit);
#else
                    !replay_has_texture_history_;
#endif
                const bool in_rot_win =
                    tex_gen_changed || rt_ep_changed || touch_all_static ||
                    (((ai >= win_start) ? (ai - win_start) : (n_act - win_start + ai)) < kStaticTouchPerFrame);
                if (in_rot_win) {
                    const VkImageView prev_v = bindless_tic_bound_view_[idx];
                    resolve_one_tic(idx, tic, /*skip_if_same_view=*/true,
                                    /*allow_speculative_upload=*/can_retry_spec, /*bounded_fallback=*/true);
                    if (bindless_tic_bound_view_[idx] != prev_v) ++tic_updated;
                }
                continue;
            }
            if ((mask & 0x80u) != 0u) {
                const uint64_t tex_gva = (static_cast<uint64_t>(tic[2] & 0xFFFFu) << 32) | tic[1];
                if (rt_ep_changed &&
                    (BloomMayContain(rt_va_bloom_, tex_gva) || BloomMayContain(vol_va_bloom_, tex_gva) ||
                     BloomMayContain(depth_va_bloom_, tex_gva))) {
                    resolve_one_tic(idx, tic, /*skip_if_same_view=*/true,
                                    /*allow_speculative_upload=*/false, /*bounded_fallback=*/true);
                }
                continue;
            }
            if (inval_view_cnt > 0u) {
                const VkImageView bv = bindless_tic_bound_view_[idx];
                bool matched_inval = false;
                if (bv != VK_NULL_HANDLE) {
                    for (uint32_t k = 0u; k < inval_view_cnt; ++k) {
                        if (inval_views[k] == bv) { matched_inval = true; break; }
                    }
                }
                if (matched_inval) {
                    resolve_one_tic(idx, tic, /*skip_if_same_view=*/false,
                                    /*allow_speculative_upload=*/false, /*bounded_fallback=*/true);
                    ++tic_updated;
                    continue;
                }
            }
            const uint64_t tex_gva = (static_cast<uint64_t>(tic[2] & 0xFFFFu) << 32) | tic[1];
            if (rt_ep_changed &&
                (BloomMayContain(rt_va_bloom_, tex_gva) || BloomMayContain(vol_va_bloom_, tex_gva) ||
                 BloomMayContain(depth_va_bloom_, tex_gva))) {
                resolve_one_tic(idx, tic, /*skip_if_same_view=*/true,
                                /*allow_speculative_upload=*/false, /*bounded_fallback=*/true);
                continue;
            }
            if (!touch_all_static) {
                const size_t rel = (ai >= win_start) ? (ai - win_start) : (n_act - win_start + ai);
                if (rel >= kStaticTouchPerFrame) continue;
            }
            const uint32_t tic_fmt = tic[0] & 0x7Fu;
            const uint32_t width = (tic[4] & 0xFFFFu) + 1u;
            const uint32_t height = (tic[5] & 0xFFFFu) + 1u;
            const uint32_t depth = ((tic[5] >> 16) & 0x3FFFu) + 1u;
            const uint32_t tex_type = (tic[4] >> 23) & 0xFu;
            const bool srgb = ((tic[4] >> 22) & 1u) != 0u;
            const uint32_t swizzle_bits = (tic[0] >> 19) & 0xFFFu;
            const uint32_t comp_type = (tic[0] >> 7) & 7u;
            const uint32_t min_mip = tic[7] & 0xFu;
            const uint32_t res_max_mip = (tic[7] >> 4) & 0xFu;
            const bool maxwell_gob =
                (is_maxwell_gob || (((tic[2] >> 24) & 1u) != 0u)) && !IsNativeOrderRange(tex_gva, 1u);
            const uint64_t vkey = (static_cast<uint64_t>(tic_fmt) & 0x7Full) |
                                  ((static_cast<uint64_t>(comp_type) & 7ull) << 7) |
                                  ((srgb ? 1ull : 0ull) << 10) |
                                  ((static_cast<uint64_t>(tex_type) & 0xFull) << 11) |
                                  ((static_cast<uint64_t>(swizzle_bits) & 0xFFFull) << 16) |
                                  ((static_cast<uint64_t>(depth) & 0xFFFFull) << 28) |
                                  ((static_cast<uint64_t>(min_mip) & 0xFull) << 44) |
                                  ((static_cast<uint64_t>(res_max_mip) & 0xFull) << 48) |
                                  ((maxwell_gob ? 1ull : 0ull) << 52);
            const CachedTexture* ct = tex_cache_.Find(tex_gva, width, height, vkey);
            if (tex_evict_changed) {
                const VkImageView live_view = (ct != nullptr) ? ct->view : VK_NULL_HANDLE;
                if (live_view != bindless_tic_bound_view_[idx]) {
                    // Never re-upload LRU-evicted textures on unrestricted fallback refresh.
                    resolve_one_tic(idx, tic, /*skip_if_same_view=*/false,
                                    /*allow_speculative_upload=*/false, /*bounded_fallback=*/true);
                    ++tic_updated;
                }
            }
        }
        bindless_active_tics_.resize(keep);
        if (keep > 0u) {
            // Drain any remaining unresolved (0x20u) bindless TIC backlog within our per-frame
            // speculative upload budget so large bindless texture heaps (e.g. 5,000-14,000 TICs)
            // never stay permanently stuck on the white fallback texture after their initial frame.
            const bool has_spec_budget =
#ifndef MARIACHII_HOST_BUILD
                (spec_uploads < kMaxSpecUploadsPerFrame) && (tex_cache_.VramBytes() < spec_vram_limit);
#else
                !replay_has_texture_history_;
#endif
            if (has_spec_budget) {
                const size_t start = bindless_retry_cursor_ % keep;
                const size_t max_scan = std::min<size_t>(keep, 1024u);
                size_t scanned = 0u;
                for (; scanned < max_scan; ++scanned) {
#ifndef MARIACHII_HOST_BUILD
                    if (spec_uploads >= kMaxSpecUploadsPerFrame || tex_cache_.VramBytes() >= spec_vram_limit) break;
#endif
                    const uint32_t idx = bindless_active_tics_[(start + scanned) % keep];
                    if ((bindless_tic_active_mask_[idx] & 0x20u) == 0u) continue;
                    const uint32_t* tic = &bindless_tic_shadow_[static_cast<size_t>(idx) * 8u];
                    const VkImageView prev_v = bindless_tic_bound_view_[idx];
                    resolve_one_tic(idx, tic, /*skip_if_same_view=*/true,
                                    /*allow_speculative_upload=*/true, /*bounded_fallback=*/true);
                    if (bindless_tic_bound_view_[idx] != prev_v) ++tic_updated;
                }
                bindless_retry_cursor_ = static_cast<uint32_t>((start + scanned) % keep);
            }
            bindless_touch_cursor_ = static_cast<uint32_t>((win_start + kStaticTouchPerFrame) % keep);
        }
        bindless_tex_gen_ = tex_cache_.Generation();
        bindless_tex_evict_epoch_ = tex_cache_.EvictEpoch();
        bindless_tex_inval_seq_ = cur_inval_seq;
        bindless_rt_epoch_ = rt_struct_epoch_;
    }

    if (tsc_pool_va >= 0x100000ull && fastmem_base != nullptr) {
        const bool can_skip_clean_tsc =
            bindless_tsc_seeded_ && capture_reads_ == nullptr &&
            HasDirtyPageTracking() && cur_tlb_epoch_ != 0ull &&
            bindless_tsc_map_epoch_ == cur_tlb_epoch_;
        const uint64_t total_tsc_bytes = static_cast<uint64_t>(kBindlessTscSlots) * 32ull;
        uint64_t off = 0ull;
        while (off < total_tsc_bytes) {
            uint64_t contig = 0ull;
            const uint64_t cpu = translate_span ? translate_span(tsc_pool_va + off, &contig, user)
                                                : (contig = 0x1000ull - ((tsc_pool_va + off) & 0xFFFull),
                                                   translate_va ? translate_va(tsc_pool_va + off, user) : 0ull);
            if (cpu < 0x100000ull || cpu >= 0x4000000000ull || contig == 0ull) {
                const uint64_t skip = (contig > 0ull) ? contig : (0x1000ull - ((tsc_pool_va + off) & 0xFFFull));
                off += skip;
                continue;
            }
            const uint64_t take = std::min<uint64_t>(contig, total_tsc_bytes - off);
            if (can_skip_clean_tsc && !IsDirtyPageRange(cpu, take)) {
                off += take;
                continue;
            }
            if (capture_reads_) capture_reads_->Observe(cpu, take);
            const uint8_t* ptr = fastmem_base + cpu;
            uint64_t k = 0ull;
            while (k + 32ull <= take) {
                if (can_skip_clean_tsc) {
                    const uint64_t pg_rem = std::min<uint64_t>(
                        static_cast<uint64_t>(cpu::kDirtyPageSize) -
                            ((cpu + k) & static_cast<uint64_t>(cpu::kDirtyPageSize - 1u)),
                        take - k);
                    if (pg_rem >= 32ull && (pg_rem & 31ull) == 0ull && !IsDirtyPageRange(cpu + k, pg_rem)) {
                        k += pg_rem;
                        continue;
                    }
                }
                const uint32_t idx = static_cast<uint32_t>((off + k) >> 5);
                uint32_t* sh = &bindless_tsc_shadow_[static_cast<size_t>(idx) * 8u];
                if (std::memcmp(sh, ptr + k, 32u) != 0) {
                    std::memcpy(sh, ptr + k, 32u);
                    VkSampler smp = ((sh[0] | sh[1]) != 0u)
                                        ? tex_cache_.GetOrCreateSampler(sh)
                                        : tex_cache_.DefaultSampler();
                    if (smp == VK_NULL_HANDLE) smp = tex_cache_.DefaultSampler();
                    VkDescriptorGetInfoEXT dgi{};
                    dgi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT;
                    dgi.type = VK_DESCRIPTOR_TYPE_SAMPLER;
                    dgi.data.pSampler = &smp;
                    uint8_t raw[64]{};
                    ctx_->GetDescriptorEXT(ctx_->device, &dgi, smp_dsz, raw);
                    write_smp_desc(idx, raw);
                    ++tsc_updated;
                }
                k += 32ull;
            }
            off += (k > 0ull) ? k : take;
        }
        bindless_tsc_seeded_ = true;
        bindless_tsc_map_epoch_ = cur_tlb_epoch_;
    }

    static uint32_t s_heap_logs = 0u;
    if ((tic_updated > 0u || tsc_updated > 0u) && s_heap_logs < 8u) {
        ++s_heap_logs;
        platform::Log("gpu_rec: bindless_heap sync tic_pool=0x%llx tsc_pool=0x%llx active=%zu upd=(tic=%u tsc=%u) restricted=%u",
                      static_cast<unsigned long long>(tic_pool_va),
                      static_cast<unsigned long long>(tsc_pool_va),
                      bindless_active_tics_.size(), tic_updated, tsc_updated, unsigned(bindless_was_sparse_));
    }
}

} // namespace mariachii::gpu
