// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include "gpu/recorder_contracts.h"
#include "shader/pipeline_cache.h"
#include "gpu/attachment.hpp"
#include "gpu/pipeline_index.h"
#include <atomic>
#include <mutex>
#include <deque>
#include <unordered_map>
#include <pthread.h>

namespace mariachii::gpu::recorder {

class PipelineResources {
protected:
    PipelineIndex sw2_pipes_;

    // Up to 6 Stage-A SASS->SPIR-V compilers plus submitter assist (throttled dynamically by DM headroom).
    static constexpr uint32_t kMaxAsyncCompileThreads = 6;
    struct AsyncCompileJob {
        uint32_t sw2_idx = 0;
        bool is_mesh = false;
        bool is_swapchain = false;
        bool sync_required = true;
        const uint8_t* fastmem_base = nullptr;
        uint64_t (*translate_va_ts)(uint64_t gpu_va, void* user) = nullptr;
        void* user = nullptr;
        uint64_t vs_gpu_va = 0;
        uint64_t tcs_gpu_va = 0;
        uint64_t tes_gpu_va = 0;
        uint64_t gs_gpu_va = 0;
        uint64_t fs_gpu_va = 0;
        uint64_t vs_cpu_va = 0;
        uint64_t tcs_cpu_va = 0;
        uint64_t tes_cpu_va = 0;
        uint64_t gs_cpu_va = 0;
        uint64_t fs_cpu_va = 0;
        uint32_t tess_params = 0;
        uint32_t patch_vertices = 0;
        uint64_t task_gpu_va = 0;
        uint64_t mesh_gpu_va = 0;
        uint64_t task_cpu_va = 0;
        uint64_t mesh_cpu_va = 0;
        bool mesh_has_task = false;
        uint32_t mesh_regs[3]{};
        bool has_mesh_prim_hdr = false;
        uint8_t mesh_prim_hdr[256]{};
        const uint8_t* tic_pool_ptr = nullptr;
        uint64_t tic_pool_gpu_va = 0;
        bool has_vtx_attribs = false;
        uint32_t vtx_attrib_regs[kMaxVtxAttribs]{};
        bool has_vb_stride = false;
        uint32_t vb_stride[kMaxVbStreams]{};
        uint32_t topology = 4u;
        uint32_t draw_flags = 0u;
        float point_size = 1.0f;
        bool has_hle_draw_params = false;
        uint32_t hle_cb_bank = 0u;
        uint32_t hle_bv_off = UINT32_MAX;
        uint32_t hle_bi_off = UINT32_MAX;
        VkFormat target_fmt = VK_FORMAT_UNDEFINED;
        uint32_t att_cnt = 1u;
        VkFormat att_fmts[8]{};
        bool has_rt_blend = false;
        uint32_t rt_blend[8]{};
        uint16_t inst_mask = 0u;
        uint8_t tex_cb_slot = 2u;
        bool f2i_nan_indefinite = false;
        bool vp_transform_enabled = true;
        bool is_maxwell_sass = false;
        bool has_xfb = false;
        bool xfb_raster_discard = false;
        uint64_t xfb_layout_hash = 0;
        uint32_t xfb_stream[4]{};
        uint32_t xfb_varying_count[4]{};
        uint32_t xfb_stride[4]{};
        uint32_t xfb_layout[4][32]{};
        uint32_t cmask_packed = 0xFFFFFFFFu;
        uint32_t stencil_st = 0u;
        VkFormat eff_depth_fmt = VK_FORMAT_D32_SFLOAT_S8_UINT;
        uint8_t msaa_samples = 1u;
        struct FreeDeleter { void operator()(uint8_t* p) const { std::free(p); } };
        std::unique_ptr<uint8_t, FreeDeleter> cbuf_blob;
        uint32_t cbuf_off[5][18]{};
        uint32_t cbuf_sz[5][18]{};
    };
    struct AsyncCompileResult {
        uint32_t sw2_idx = 0;
        bool ok = false;
        bool retry_transient = false;
        uint64_t log_vs_va = 0;
        uint64_t tcs_gpu_va = 0;
        uint64_t tes_gpu_va = 0;
        uint64_t log_gs_va = 0;
        uint64_t fs_gpu_va = 0;
        uint64_t hint_vs_key = 0;
        uint64_t hint_gs_key = 0;
        shader::CompiledPipeline cp{};
        shader::PipelineCache::PendingAcoJob pending_aco{};
        bool has_pending_aco = false;
    };
    struct AsyncWorkerCtx {
        ParallelRecorder* owner = nullptr;
        uint32_t id = 0;
    };
    shader::WorkerIrScratchPtr sync_ir_scratch_;
    AsyncWorkerCtx async_worker_ctx_[kMaxAsyncCompileThreads]{};
    pthread_t async_threads_[kMaxAsyncCompileThreads]{};
    bool async_thread_running_[kMaxAsyncCompileThreads]{};
    bool async_workers_running_ = false;
    std::atomic<bool> async_stop_{false};
    std::atomic<bool> async_has_completed_{false};
    uint32_t async_sync_outstanding_ = 0; // queued and compiling sync/critical Stage-A jobs, under async_mtx_
    uint32_t async_bg_outstanding_ = 0;   // queued and compiling non-blocking gameplay Stage-A jobs, under async_mtx_
    uint32_t async_waiting_all_ = 0;      // protected by async_mtx_
    std::atomic<uint32_t> async_outstanding_atomic_{0};
    uint32_t async_active_compilers_ = 0; // active CompileQueuedPipeline count, under async_mtx_
    pthread_cond_t async_idle_ = PTHREAD_COND_INITIALIZER;
    pthread_mutex_t async_mtx_ = PTHREAD_MUTEX_INITIALIZER;
    pthread_cond_t async_cv_ = PTHREAD_COND_INITIALIZER;
    std::deque<AsyncCompileJob> async_jobs_;
    std::deque<AsyncCompileJob> async_bg_jobs_;
    std::vector<AsyncCompileResult> async_completed_;

    // Workers own immutable compiler inputs. Required builds overlap resource
    // preparation and always join on the render owner before recording.
    static constexpr uint32_t kMaxBgAcoThreads = 4;
    struct BgAcoCompleted {
        shader::PipelineCache::PendingAcoJob job{};
        shader::CompiledPipeline built{};
        bool ok = false;
        bool transient_oom = false;
    };
    AsyncWorkerCtx bg_aco_ctx_[kMaxBgAcoThreads]{};
    pthread_t bg_aco_threads_[kMaxBgAcoThreads]{};
    bool bg_aco_thread_running_[kMaxBgAcoThreads]{};
    bool bg_aco_workers_running_ = false;
    bool bg_aco_enabled_ = false;
    bool early_aco_required_ = false;
    uint32_t steady_3d_frames_ = 0;
    uint64_t pso_retire_epoch_ = 0;
    std::atomic<bool> bg_aco_stop_{false};
    uint32_t bg_aco_outstanding_ = 0;
    std::atomic<uint32_t> bg_aco_outstanding_atomic_{0};
    uint32_t bg_aco_active_ = 0;
    uint32_t bg_aco_tier1_outstanding_ = 0;
    uint32_t bg_aco_tier1_active_ = 0;
    mutable pthread_mutex_t bg_aco_mtx_ = PTHREAD_MUTEX_INITIALIZER;
    pthread_cond_t bg_aco_cv_ = PTHREAD_COND_INITIALIZER;
    std::deque<shader::PipelineCache::PendingAcoJob> bg_aco_jobs_;
    std::deque<shader::PipelineCache::PendingAcoJob> bg_aco_tier1_jobs_;
    std::vector<BgAcoCompleted> bg_aco_completed_;
    struct Sw2ComputePipeVariant {
        uint64_t active_sig = 0;
        uint32_t pipe_id = 0;
        std::vector<uint64_t> covered_keys; // sorted mapped SSBO probe keys covered by this variant
    };
    struct Sw2ComputePipeEntry {
        uint32_t shared_mem = 0;
        uint64_t cs_va = 0;
        uint64_t wg_key = 0;
        uint32_t pipe_id = 0; // 0 = failed
        bool per_dispatch_variants = false;
        std::vector<shader::UnboundSsboSlot> unbound_slots;
        std::vector<shader::UnboundSsboSlot> mapped_slots;
        std::vector<uint64_t> keep_ssbo_keys;
        std::vector<shader::UnboundSsboSlot> probe_slots;
        std::vector<Sw2ComputePipeVariant> variants;
    };
    static constexpr size_t kSw2ComputePipeHashBuckets = 4096;
    std::vector<Sw2ComputePipeEntry> sw2_compute_pipes_;
    std::vector<int32_t> sw2_compute_pipe_hash_;
    struct ShaderCodeStamp {
        uint64_t gpu_va = 0;
        uint64_t cpu_va = 0;
        uint64_t hash = 0;
        uint32_t bytes = 0;
        bool cpu_contiguous = true;
    };
    std::unordered_map<uint64_t, ShaderCodeStamp> shader_code_stamps_;
    std::vector<std::pair<uint64_t, uint64_t>> shader_cpu_spans_;
    std::vector<std::pair<uint64_t, uint64_t>> shader_gva_spans_;
    std::vector<std::pair<uint64_t, uint64_t>> shader_exact_gva_spans_;
    uint64_t shader_gva_min_ = UINT64_MAX;
    uint64_t shader_gva_max_ = 0ull;
    uint64_t last_verified_shader_tlb_epoch_ = UINT64_MAX;
    bool shader_range_dirty_ = false;
    bool shader_cache_inval_requested_ = false;
    bool has_any_batch_transfer_cs_ = false;

    struct CsParSlot {
        uint64_t resolved_lo = 0;
        uint64_t resolved_hi = 0;
        uint32_t pipe_id = 0;
        uint8_t mode = 0;        // 0 = full serial, 1 = partial serial (pipe+inits done), 2 = completely done
        uint8_t has_par_img = 0; // 1 if any b.type == 2u/3u binding was resolved in parallel
    };
    struct CsParSsboTouch {
        uint32_t entry_idx = 0;
        uint32_t ci = 0;
        uint32_t first_ci = UINT32_MAX;
        uint32_t explicit_end = 0;
        uint8_t is_written = 0;
        uint8_t is_gw = 0;
        uint8_t has_unbounded = 0;
    };
    struct CsParImgTouch {
        uint16_t slot = 0;
        uint8_t kind = 0;     // 0=Rt, 1=VolAllMip, 2=VolCubeFace, 3=VolHi6
        uint8_t is_write = 0; // b.type == 3u && (b.is_written || !b.is_read)
        uint8_t mip = 0;
        uint8_t face = 0;
    };
    struct CsParEphemCheck {
        uint32_t ci = 0;
        uint16_t bi = 0;
        uint32_t alloc_sz = 0;
        uint32_t explicit_sz = 0;
        uint64_t gva = 0;
    };
    std::vector<CsParSlot> cs_par_slots_;
    std::vector<CsParSsboTouch> cs_par_touches_[kMaxWorkers];
    std::vector<CsParImgTouch> cs_par_img_touches_[kMaxWorkers];
    std::vector<CsParEphemCheck> cs_par_ephem_[kMaxWorkers];
};

} // namespace mariachii::gpu::recorder
