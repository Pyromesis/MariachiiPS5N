// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "platform/ps5/flip_observer.h"
#include "kernel/frame_timeline.h"
#include "kernel/cpu_trace.h"
#include "gpu/mframe.h"
#include "gpu/attachment.hpp"
#ifdef MARIACHII_HOST_BUILD
#include "gpu/mesh_budget.h"
#endif
#include "gpu/parallel_recorder_frame_record.h"
#include "gpu/large_pass_split.h"
#include "gpu/tegra_swizzle.h"
#include "platform/hot_config.h"
#include "platform/hot_loader.h"
#include "platform/ps5/log.h"
#ifndef MARIACHII_HOST_BUILD
#include "ui/perf_overlay.h"
#include <ps5platform/kernel.h>
extern "C" int scePthreadSetprio(pthread_t thread, int prio);
extern "C" void radv_ps5_set_global_l2_elision(bool enable);
#endif
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <immintrin.h>

#ifndef MARIACHII_HOST_BUILD
extern "C" int sceKernelUsleep(uint32_t microseconds);
#else
#include <unistd.h>
#endif

namespace mariachii::gpu {

FrameTimings ParallelRecorder::RenderFrameParallel(const std::vector<PassBatch>& passes,
                                                   const std::vector<DrawPacket>& draws,
                                                   uint32_t worker_count,
                                                   platform::VideoOut* present_out,
                                                   bool present_wsi,
                                                   const std::vector<DrawResources>* draw_res,
                                                   const std::vector<ComputeDispatchPacket>* computes,
                                                   const std::vector<GpuCopyPacket>* gpu_copies,
                                                   const std::vector<uint8_t>* inline_copy_data,
                                                   const OccQueryFrame* occ_queries) {
    FrameTimings out{};
    frame_hot_cfg_ = hot::GlobalHotConfig().ActiveSnapshot();
#ifndef MARIACHII_HOST_BUILD
    radv_ps5_set_global_l2_elision(frame_hot_cfg_.radv_elide_l2_barriers != 0u);
#endif
    FinalizePendingPipelines(static_cast<uint32_t>(draws.size()));
    const uint32_t cfg_workers = std::clamp(frame_hot_cfg_.stage2_workers, 1u, kMaxWorkers);
    if (worker_count == 0u || worker_count > cfg_workers) worker_count = cfg_workers;
#ifndef MARIACHII_PUBLIC_BUILD
    {
        bool hot_ok = false;
        uint32_t ov_w = 0u;
        MARIACHII_HOT_CALL_GUARDED(hot::HotSlot::Stage2Sched, hot::HotStage2Ops,
                                   hot::HotReaderId::RenderThread, pick_worker_count,
                                   hot_ok, ov_w, static_cast<uint32_t>(draws.size()), kMaxWorkers);
        if (hot_ok && ov_w >= 1u) {
            worker_count = (ov_w <= kMaxWorkers) ? ov_w : kMaxWorkers;
        }
    }
#endif
    if (worker_count == 0u) worker_count = 1u;
    if (worker_count > kMaxWorkers) worker_count = kMaxWorkers;
    const uint32_t num_passes = static_cast<uint32_t>(passes.size());
    auto flush_pending_upload = [&]() { FlushPendingUpload(); };
    if (num_passes > kMaxPassesPerFrame) {
        platform::Log("gpu_rec: num_passes=%u exceeds kMaxPassesPerFrame=%u", num_passes, kMaxPassesPerFrame);
        FlushDeferredPrevDrain();
        flush_pending_upload();
        return out;
    }
    if (!PrepareMipFeedback(passes, draws)) {
        platform::Log("gpu_rec: mip attachment allocation failed");
        FlushDeferredPrevDrain();
        flush_pending_upload();
        return out;
    }

    static uint32_t s_frame_session_gen = 0;
    static int s_cap_flag = -1;
    static int s_dump_flag = -1;
    static uint64_t s_dump_frames[8]{};
    static uint32_t s_dump_frame_cnt = 0;
    struct BurstRange { uint64_t start; uint64_t end; };
    static BurstRange s_bursts[8]{};
    static uint32_t s_burst_cnt = 0;
    static uint64_t s_last_shot_ns = 0;
    static uint32_t s_shot_seq = 0;
    static bool s_bruneton_done = false;
    const bool new_rec_session = (s_frame_session_gen != session_gen_);
    if (new_rec_session) {
        s_frame_session_gen = session_gen_;
        s_cap_flag = -1;
        s_dump_flag = -1;
        s_dump_frame_cnt = 0;
        s_burst_cnt = 0;
        s_last_shot_ns = 0;
        s_shot_seq = 0;
        s_bruneton_done = false;
        seen_any_mesh_draw_ = false;
    }
#ifndef MARIACHII_PUBLIC_BUILD
    // A release can share its data directory with an earlier development build.
    if (s_cap_flag < 0) {
        FILE* cf = std::fopen("/data/mariachii/capture.flag", "r");
        s_cap_flag = cf ? 1 : 0;
        if (cf) std::fclose(cf);
        FILE* bf = std::fopen("/data/mariachii/burst.flag", "r");
        if (bf) {
            unsigned long long bs = 0, bc = 0;
            while (s_burst_cnt < 8u && std::fscanf(bf, "%llu %llu", &bs, &bc) == 2) {
                if (bc > 0) s_bursts[s_burst_cnt++] = {static_cast<uint64_t>(bs), static_cast<uint64_t>(bs + bc)};
            }
            std::fclose(bf);
        }
        FILE* df = std::fopen("/data/mariachii/pass_dump.flag", "r");
        s_dump_flag = df ? 1 : 0;
        if (df) {
            unsigned long long fnum = 0;
            while (s_dump_frame_cnt < 8u && std::fscanf(df, "%llu", &fnum) == 1) {
                s_dump_frames[s_dump_frame_cnt++] = static_cast<uint64_t>(fnum);
            }
            if (s_dump_frame_cnt == 0u) {
                s_dump_frames[s_dump_frame_cnt++] = 450ull;
            }
            std::fclose(df);
        }
    }
#endif
    bool match_dump_frame = false;
    if (s_dump_flag == 1) {
        for (uint32_t di = 0; di < s_dump_frame_cnt; ++di) {
            if (wsi_frames_presented_ == s_dump_frames[di]) {
                match_dump_frame = true;
                break;
            }
        }
    }
    bool match_burst = false;
    for (uint32_t bi = 0; bi < s_burst_cnt; ++bi) {
        if (wsi_frames_presented_ >= s_bursts[bi].start && wsi_frames_presented_ < s_bursts[bi].end) {
            match_burst = true;
            break;
        }
    }
    bool is_bruneton_frame = false;
    if (s_dump_flag == 1) {
        if (!s_bruneton_done) {
            for (const auto& pb : passes) {
                const uint64_t r0 = (pb.rt_vas[0] != 0) ? pb.rt_vas[0] : pb.rt_va;
                if (r0 == 0x137a207000ull) {
                    is_bruneton_frame = true;
                    s_bruneton_done = true;
                    break;
                }
            }
        }
    }
    const bool allow_diag = present_wsi || !ctx_->has_swapchain;
    // A live screenshot belongs to the visible Sol composition. Frame
    // probes still read each private game image for replay validation.
    const uint32_t shot_request =
        (allow_diag && !menu_step_ && dbg_state_) ? dbg_state_->screenshot_request.load(std::memory_order_acquire) : 0u;
    const uint32_t live_shot_scale = shot_request & 3u;
    const bool live_pass_dump =
        allow_diag && dbg_state_ && (dbg_state_->req_pass_dump.load(std::memory_order_acquire) != 0u);
    const int32_t live_pass_draws =
        (allow_diag && dbg_state_) ? dbg_state_->req_pass_draws_idx.load(std::memory_order_acquire) : -1;
    const uint64_t live_cs_info_va =
        (allow_diag && dbg_state_) ? dbg_state_->req_cs_info_va.load(std::memory_order_acquire) : 0ull;
    const uint64_t live_pass_image_va =
        (allow_diag && dbg_state_) ? dbg_state_->req_pass_image_va.load(std::memory_order_acquire) : 0ull;
    const int32_t live_pass_image_nth =
        (allow_diag && dbg_state_) ? dbg_state_->req_pass_image_nth.load(std::memory_order_acquire) : -1;
    const uint32_t image_flags = live_pass_image_va && live_pass_image_va != UINT64_MAX
        ? dbg_state_->req_pass_image_flags.load(std::memory_order_relaxed) : 0u;
    const bool image_center = (image_flags & 1u) != 0;
    const bool image_compute = (image_flags & 2u) != 0;
    int32_t pass_image_seen = 0;
    // A restored comparison needs the final image, sparse probes and full
    // targets from the same render. Keep each transfer in its own range.
#ifdef MARIACHII_HOST_BUILD
    const bool compare_targets =
        (live_pass_image_va == UINT64_MAX) && (frame_probes_ != nullptr || readback_buf_.Capacity() > (16ull << 20));
#else
    constexpr bool compare_targets = false;
#endif
    constexpr size_t kTargetStart = 16ull << 20;
    size_t all_img_cursor = compare_targets ? kTargetStart : 0;
    if (live_pass_image_va == UINT64_MAX) all_pass_images_.clear();
    uint32_t pass_image_hdr[4]{}; // "MRT1", w, h, vkfmt once the copy is recorded
    const bool do_gpu_prof =
        allow_diag && dbg_state_ && (dbg_state_->flag_profile_once.load(std::memory_order_acquire) == 2u);
    std::vector<GpuProfSpan> gpu_prof_spans;
    uint32_t gpu_prof_next_q = 2u;
    if (do_gpu_prof) gpu_prof_spans.reserve(kGpuProfileQueries / 2u);
    const bool do_full_scan =
        allow_diag &&
        ((match_dump_frame || is_bruneton_frame || live_pass_dump || force_pass_dump_ || frame_probes_) &&
         ctx_->CmdCopyImageToBuffer != nullptr);
    bool pass_dump_delivered = false;
    bool do_file_shot = allow_diag && (match_dump_frame || is_bruneton_frame || match_burst);
    if (allow_diag && !do_file_shot && s_cap_flag == 1 && s_shot_seq < 200u) {
        const uint64_t now_cap = platform::NowNs();
        if (s_last_shot_ns == 0 || (now_cap - s_last_shot_ns) >= 1'000'000'000ull) {
            do_file_shot = true;
            s_last_shot_ns = now_cap;
        }
    }
    const bool do_shot = allow_diag && (do_file_shot || (live_shot_scale != 0u) || live_pass_dump || force_pass_dump_ ||
                         force_readback_ || frame_probes_ || live_pass_image_va != 0);
    // Every guest present still renders the entire frame, including guest
    // readbacks and syncpoints. Only omit the physical copy between refreshes.
    // A menu advance renders to the private full-size target. The last Sol
    // composition stays on screen until the UI has its next clean picture.
    const bool menu_step = menu_step_ && present_wsi;
    bool offscreen_present = menu_step;
    if (!menu_step && accelerated_period_ns_ && present_wsi && ctx_->has_swapchain && ctx_->swapchain_can_transfer_dst &&
        ctx_->CmdBlitImage && swapchain_rt_va_ && !do_shot && !do_full_scan && !do_gpu_prof &&
        live_pass_draws < 0 && !live_cs_info_va) {
        const uint64_t now = platform::NowNs();
        offscreen_present = now < next_physical_flip_ns_;
        if (!offscreen_present) {
            if (!next_physical_flip_ns_ || now - next_physical_flip_ns_ >= accelerated_period_ns_)
                next_physical_flip_ns_ = now;
            next_physical_flip_ns_ += accelerated_period_ns_;
        }
    }
    const bool use_wsi = present_wsi && ctx_->has_swapchain && !offscreen_present;
    const bool blit_wsi_early = (use_wsi && ctx_->swapchain_can_transfer_dst && ctx_->CmdBlitImage != nullptr);
    uint32_t swap_idx = 0;
    if (use_wsi && !blit_wsi_early) {
        const uint64_t t_acq0 = platform::NowNs();
        if (ctx_->AcquireNextImageKHR(ctx_->device, ctx_->swapchain, 5'000'000'000ull,
                                      img_avail_sem_, VK_NULL_HANDLE, &swap_idx) != VK_SUCCESS ||
            swap_idx >= ctx_->swapchain_image_count) {
            flush_pending_upload();
            return out;
        }
        out.acquire_ms = static_cast<double>(platform::NowNs() - t_acq0) / 1e6;
    }

#ifdef MARIACHII_HOST_BUILD
    last_frame_render_splits_ = 0u;
#endif
    // Snapshot image layouts before recording so unsubmitted early returns never leave stale layouts (F17)
    VkImageLayout saved_rt_layouts[kMaxRtSlots];
    bool saved_rt_ever[kMaxRtSlots];
    const uint32_t saved_rt_cnt = rt_pool_active_;
    for (uint32_t s = 0; s < saved_rt_cnt; ++s) {
        saved_rt_layouts[s] = rt_pool_[s].layout;
        saved_rt_ever[s] = rt_pool_[s].ever_rendered;
    }
    VkImageLayout saved_vol_layouts[kMaxVolSlots];
    const uint32_t saved_vol_cnt = vol_pool_active_;
    for (uint32_t s = 0; s < saved_vol_cnt; ++s) {
        saved_vol_layouts[s] = vol_pool_[s].layout;
    }
    VkImageLayout saved_depth_layouts[kMaxDepthSlots];
    bool saved_depth_init[kMaxDepthSlots];
    uint8_t saved_depth_ever[kMaxDepthSlots];
    const uint32_t saved_depth_cnt = depth_pool_active_;
    for (uint32_t s = 0; s < saved_depth_cnt; ++s) {
        saved_depth_layouts[s] = depth_pool_[s].layout;
        saved_depth_init[s] = depth_pool_[s].layout_init;
        saved_depth_ever[s] = depth_pool_[s].ever_layer_used_mask;
    }
    FrameLayoutSnapshot layout_snap{
        saved_rt_layouts, saved_rt_ever, saved_rt_cnt,
        saved_vol_layouts, saved_vol_cnt,
        saved_depth_layouts, saved_depth_init, saved_depth_ever, saved_depth_cnt,
    };

    const uint64_t t0 = platform::NowNs();
    deferred_prev_fence_wait_ns_ = 0ull;
    deferred_prev_drain_rb_ns_ = 0ull;

    // Pre-allocate mesh_arena_ slices for all emulated Switch 2 Task/Mesh draws BEFORE waking CCX-1 workers
    mesh_prep_cursor_ = 0u;
    mesh_dist_cursor_ = 0u;
    // mesh_arena_ is 100% GPU-local (written by mesh/task CS, read by VS within the same pass on the single queue),
    // so all passes reuse the same capacity. Mixed passes share the space between
    // per-draw mesh outputs, payloads and the shared task output arena.
    const size_t mesh_limit = (mesh_arena_.Capacity() > 0u) ? mesh_arena_.Capacity() : kMeshArenaBytes;
    const size_t counter_stride = MeshCounterStride();
    const size_t counter_slot_bytes = MeshCounterSlotBytes();
    const size_t counter_slot_base = cur_slot_ * counter_slot_bytes;
    const size_t ind_fb_slot_off = counter_slot_base + kMeshCountersPerSlot * counter_stride;
    if (seen_any_mesh_draw_ && mesh_counter_.MappedBase() != nullptr && wsi_frames_presented_ >= 2ull) {
        mesh_counter_.InvalidateCpuRange(counter_slot_base, kMeshCountersPerSlot * counter_stride);
        const auto* cnts = reinterpret_cast<const uint32_t*>(mesh_counter_.MappedBase() + counter_slot_base);
        uint32_t peak_w = 0u, peak_p = 0u;
        for (uint32_t cp_i = 0u; cp_i < kMeshCountersPerSlot; ++cp_i) {
            const uint32_t words = cnts[cp_i * (counter_stride / sizeof(uint32_t))];
            if (words > peak_w) {
                peak_w = words;
                peak_p = cp_i;
            }
        }
        const size_t cur_task_bytes = static_cast<size_t>(peak_w) * 4u;
        if (cur_task_bytes > task_arena_peak_bytes_) {
            task_arena_peak_bytes_ = cur_task_bytes;
        }
        if (cur_task_bytes > task_arena_window_peak_bytes_) {
            task_arena_window_peak_bytes_ = cur_task_bytes;
        }
        if (++task_arena_window_frames_ >= 300u) {
            task_arena_peak_bytes_ = task_arena_window_peak_bytes_;
            task_arena_window_peak_bytes_ = cur_task_bytes;
            task_arena_window_frames_ = 0u;
        }
        static uint32_t s_max_task_words = 0u;
        if (peak_w > s_max_task_words + 1048576u) { // log every +4 MiB new high-water mark
            s_max_task_words = peak_w;
            platform::Log("gpu_rec: task_arena peak=%.2f MiB (p=%u, words=%u, arena=%.0f MiB)",
                          static_cast<double>(peak_w) * 4.0 / (1024.0 * 1024.0), peak_p, peak_w,
                          static_cast<double>(mesh_limit) / (1024.0 * 1024.0));
        }
    }
    bool any_mesh_frame = false;
    bool any_task_frame = false;
    uint32_t mesh_drop_cnt = 0;
    mesh_allocs_.clear();
    mesh_args_off_.clear();
    struct MeshPlanItem {
        uint32_t di = 0;
        decltype(pipe_cache_.FindById(0u)) cp = nullptr;
        uint32_t groups = 0;
        bool is_task = false;
        bool is_indirect = false;
        size_t per_g = 0;
        size_t overhead = 0;
    };
    struct IndHist {
        uint64_t last_frame = 0;
        uint32_t peak = 0;
        uint16_t low_streak = 0;
        uint16_t zero_streak = 0;
    };
    const uint64_t mesh_plan_frame = gpu_submit_seq_ + 1ull;
    bool any_mesh_passes = false;
    for (uint32_t p = 0; p < num_passes; ++p) {
        if (passes[p].has_mesh_draws) {
            any_mesh_passes = true;
            break;
        }
    }
    std::vector<MeshPlanItem> pass_mesh_plan;
    if (any_mesh_passes) pass_mesh_plan.reserve(64);
    static std::unordered_map<uint64_t, IndHist> s_last_ind_t;
    static std::unordered_map<uint64_t, IndHist> s_last_ind_g;
    if (new_rec_session) {
        s_last_ind_t.clear();
        s_last_ind_g.clear();
        for (uint32_t f = 0; f < kFramesInFlight; ++f) mesh_ind_fb_keys_[f].clear();
    }
    // Consume true unclamped GPU-written indirect group counts (out_words[3] from mesh_ind_prep.comp)
    // from the fence-completed cur_slot_ so CPU zero-resets before compute runs never starve s_last_ind_*.
    if (mesh_counter_.MappedBase() != nullptr && !mesh_ind_fb_keys_[cur_slot_].empty()) {
        const size_t n_fb = std::min(mesh_ind_fb_keys_[cur_slot_].size(), kMeshIndFeedbackMax);
        mesh_counter_.InvalidateCpuRange(ind_fb_slot_off, n_fb * sizeof(uint32_t));
        const auto* fb_words = reinterpret_cast<const uint32_t*>(mesh_counter_.MappedBase() + ind_fb_slot_off);
        std::unordered_map<uint64_t, uint32_t> fb_max_t, fb_max_g;
        for (size_t fi = 0; fi < n_fb; ++fi) {
            const auto& k = mesh_ind_fb_keys_[cur_slot_][fi];
            const uint32_t c = fb_words[fi];
            auto& dst = k.is_task ? fb_max_t[k.indirect_gpu_va] : fb_max_g[k.indirect_gpu_va];
            if (c > dst) dst = c;
        }
        auto apply_fb = [](std::unordered_map<uint64_t, IndHist>& hist,
                           const std::unordered_map<uint64_t, uint32_t>& fb_map) {
            for (const auto& kv : fb_map) {
                const uint32_t c = kv.second;
                if (c > 0u && c <= 32768u) {
                    auto& h = hist[kv.first];
                    h.zero_streak = 0u;
                    if (c >= h.peak) {
                        h.peak = c;
                        h.low_streak = 0u;
                    } else if (++h.low_streak >= 32u) {
                        h.peak = (h.peak * 15u + c) >> 4;
                        h.low_streak = 16u;
                    }
                } else if (c == 0u) {
                    if (auto it = hist.find(kv.first); it != hist.end() && it->second.peak > 0u) {
                        auto& h = it->second;
                        if (++h.zero_streak >= 64u) {
                            h.peak = (h.peak * 7u) >> 3;
                            h.zero_streak = 48u;
                        }
                    }
                }
            }
        };
        apply_fb(s_last_ind_t, fb_max_t);
        apply_fb(s_last_ind_g, fb_max_g);
    }
    mesh_ind_fb_keys_[cur_slot_].clear();
    auto plan_mesh_frame = [&](size_t plan_limit) -> size_t {
        any_mesh_frame = false;
        any_task_frame = false;
        mesh_drop_cnt = 0u;
        mesh_allocs_.clear();
        mesh_args_off_.clear();
        size_t max_bump_used = 0u;
        for (uint32_t p = 0; p < num_passes; ++p) {
            if (!passes[p].has_mesh_draws) continue;
            any_mesh_frame = true;
            if (mesh_args_off_.empty()) mesh_args_off_.assign(draws.size(), UINT64_MAX);
            if (mesh_allocs_.empty()) mesh_allocs_.resize(draws.size());
            pass_mesh_plan.clear();
            size_t fixed_bytes = 0u;
            size_t ind_bytes = 0u;
            bool pass_has_task = false;
            const uint32_t d0 = passes[p].first_draw;
            const uint32_t d1 = d0 + passes[p].draw_count;
            // Pass 1: estimate per-draw group budgets. The previous count is not an upper bound.
            for (uint32_t di = d0; di < d1 && di < draws.size(); ++di) {
                const auto& d = draws[di];
                if (d.pipeline_id == 0) continue;
                const auto* cp = pipe_cache_.FindById(d.pipeline_id);
                if (!cp || !cp->is_mesh_emul || cp->pipeline == VK_NULL_HANDLE ||
                    cp->mesh_cs_pipeline == VK_NULL_HANDLE) continue;
                const bool is_ind_mesh = (draw_res != nullptr && di < draw_res->size() &&
                                          (*draw_res)[di].indirect_gpu_va != 0 &&
                                          (*draw_res)[di].host_indirect_off != UINT64_MAX);
                uint32_t groups = d.vertex_count <= 65535u ? d.vertex_count : 65535u;
                if (!is_ind_mesh && groups == 0u) continue;
                if (cp->mesh_has_task) {
                    pass_has_task = true;
                    const bool use_ind_task = is_ind_mesh && mesh_ind_prep_pipe_ != VK_NULL_HANDLE &&
                                              ctx_->CmdDispatchIndirect != nullptr && ctx_->CmdFillBuffer != nullptr;
                    const size_t per_g = static_cast<size_t>(cp->mesh_payload_stride) * 4u + 4u;
                    if (use_ind_task) {
                        uint32_t hint_g = 2048u;
                        const auto& dr_i = (*draw_res)[di];
                        const uint8_t* src_b = dr_i.indirect_in_ssbo ? ssbo_pool_.MappedBase() : vtx_ring_.MappedBase();
                        const size_t src_cap = dr_i.indirect_in_ssbo ? ssbo_pool_.Capacity() : vtx_ring_.Capacity();
                        if (src_b != nullptr && dr_i.host_indirect_off + 4u <= src_cap) {
                            uint32_t prev_c = 0u;
                            std::memcpy(&prev_c, src_b + dr_i.host_indirect_off, 4u);
                            if (prev_c > 0u && prev_c <= 32768u) {
                                auto& h = s_last_ind_t[dr_i.indirect_gpu_va];
                                if (h.last_frame != mesh_plan_frame) {
                                    h.last_frame = mesh_plan_frame;
                                    h.zero_streak = 0u;
                                    if (prev_c >= h.peak) {
                                        h.peak = prev_c;
                                        h.low_streak = 0u;
                                    } else if (++h.low_streak >= 8u) {
                                        h.peak = (h.peak * 7u + prev_c) >> 3;
                                        h.low_streak = 4u;
                                    }
                                }
                                hint_g = h.peak + (h.peak >> 2) + 128u;
                                if (hint_g < 512u) hint_g = 512u;
                                if (hint_g > 16384u) hint_g = 16384u;
                            } else if (auto it = s_last_ind_t.find(dr_i.indirect_gpu_va);
                                       it != s_last_ind_t.end() && it->second.peak > 0u) {
                                const auto& h = it->second;
                                hint_g = h.peak + (h.peak >> 2) + 128u;
                                if (hint_g < 512u) hint_g = 512u;
                                if (hint_g > 16384u) hint_g = 16384u;
                            } else {
                                hint_g = 2048u;
                            }
                        }
                        groups = hint_g;
                        fixed_bytes += 768u;
                        ind_bytes += static_cast<size_t>(groups) * per_g;
                        pass_mesh_plan.push_back({di, cp, groups, true, true, per_g, 768u});
                    } else {
                        if (groups == 0u) groups = 256u;
                        const size_t pay_sz = AlignUp(static_cast<size_t>(groups) * cp->mesh_payload_stride * 4u, 256u);
                        const size_t off_sz = AlignUp(static_cast<size_t>(groups) * 4u, 256u);
                        fixed_bytes += pay_sz + off_sz + 256u;
                        pass_mesh_plan.push_back({di, cp, groups, true, false, per_g, 256u});
                    }
                } else if (is_ind_mesh && mesh_ind_prep_pipe_ != VK_NULL_HANDLE) {
                    const size_t blk_bytes = static_cast<size_t>(cp->mesh_block_words) * 4u;
                    uint32_t hint_g = 1024u;
                    const auto& dr_i = (*draw_res)[di];
                    const uint8_t* src_b = dr_i.indirect_in_ssbo ? ssbo_pool_.MappedBase() : vtx_ring_.MappedBase();
                    const size_t src_cap = dr_i.indirect_in_ssbo ? ssbo_pool_.Capacity() : vtx_ring_.Capacity();
                    if (src_b != nullptr && dr_i.host_indirect_off + 4u <= src_cap) {
                        uint32_t prev_c = 0u;
                        std::memcpy(&prev_c, src_b + dr_i.host_indirect_off, 4u);
                        if (prev_c > 0u && prev_c <= 32768u) {
                            auto& h = s_last_ind_g[dr_i.indirect_gpu_va];
                            if (h.last_frame != mesh_plan_frame) {
                                h.last_frame = mesh_plan_frame;
                                h.zero_streak = 0u;
                                if (prev_c >= h.peak) {
                                    h.peak = prev_c;
                                    h.low_streak = 0u;
                                } else if (++h.low_streak >= 8u) {
                                    h.peak = (h.peak * 7u + prev_c) >> 3;
                                    h.low_streak = 4u;
                                }
                            }
                            hint_g = h.peak + (h.peak >> 2) + 128u;
                            if (hint_g > 16384u) hint_g = 16384u;
                        } else if (auto it = s_last_ind_g.find(dr_i.indirect_gpu_va);
                                   it != s_last_ind_g.end() && it->second.peak > 0u) {
                            const auto& h = it->second;
                            hint_g = h.peak + (h.peak >> 2) + 128u;
                            if (hint_g > 16384u) hint_g = 16384u;
                        } else {
                            hint_g = 2048u;
                        }
                    }
                    fixed_bytes += 512u;
                    ind_bytes += static_cast<size_t>(hint_g) * blk_bytes;
                    pass_mesh_plan.push_back({di, cp, hint_g, false, true, blk_bytes, 512u});
                } else {
                    const size_t out_sz = AlignUp(static_cast<size_t>(groups) * cp->mesh_block_words * 4u, 256u);
                    fixed_bytes += out_sz;
                    pass_mesh_plan.push_back({di, cp, groups, false, false, static_cast<size_t>(cp->mesh_block_words) * 4u, 0u});
                }
            }
            // Pass 2: reserve task output first. Each indirect list already budgets
            // alignment padding and argument bytes in fixed_bytes.
            const size_t max_task_cap = (plan_limit < 64ull * 1024 * 1024)
                ? std::max<size_t>(4ull * 1024 * 1024, (plan_limit / 2u) & ~(size_t{4096} - 1u))
                : 48ull * 1024 * 1024;
            const size_t min_task_arena = pass_has_task
                ? std::min<size_t>(max_task_cap,
                                   AlignUp(std::max<size_t>(16ull * 1024 * 1024,
                                                            task_arena_peak_bytes_ * 2u + 8ull * 1024 * 1024),
                                           4ull * 1024 * 1024))
                : 0u;
            const size_t bump_limit = (plan_limit > min_task_arena) ? (plan_limit - min_task_arena) : 0u;
    #ifdef MARIACHII_HOST_BUILD
            // Mixed passes already commit the arena. Respect the task reservation.
            if (replay_mesh_reserve && ind_bytes && fixed_bytes + ind_bytes < bump_limit) {
                const size_t available = pass_has_task
                    ? bump_limit
                    : std::min(bump_limit, std::max(max_bump_used, mesh_arena_.CommittedBytes()));
                ExpandMeshLists(pass_mesh_plan, fixed_bytes, ind_bytes, available);
            }
    #endif
            size_t mesh_bump = 0u;
            double ind_scale = 1.0;
            if (ind_bytes > 0u && fixed_bytes + ind_bytes > bump_limit) {
                const size_t ind_avail = (bump_limit > fixed_bytes) ? (bump_limit - fixed_bytes) : 0u;
                ind_scale = static_cast<double>(ind_avail) / static_cast<double>(ind_bytes);
                static uint32_t s_scale_log = 0;
                if (s_scale_log < 8u) {
                    ++s_scale_log;
                    platform::Log("gpu_rec: MESH_ARENA_SCALE p=%u ind_scale=%.3f need=%.1f MiB avail=%.1f MiB",
                                  p, ind_scale, static_cast<double>(fixed_bytes + ind_bytes) / (1024.0 * 1024.0),
                                  static_cast<double>(bump_limit) / (1024.0 * 1024.0));
                }
            }
            for (const auto& item : pass_mesh_plan) {
                auto& ma = mesh_allocs_[item.di];
                const auto* cp = item.cp;
                uint32_t groups = item.groups;
                if (item.is_indirect && ind_scale < 1.0) {
                    groups = static_cast<uint32_t>(static_cast<double>(groups) * ind_scale);
                    if (groups == 0u) groups = 1u;
                }
                if (item.is_task) {
                    if (item.is_indirect) {
                        const size_t avail = (bump_limit > mesh_bump + 768u) ? (bump_limit - mesh_bump - 768u) : 0u;
                        const uint32_t max_g = (item.per_g > 0u) ? static_cast<uint32_t>(avail / item.per_g) : 0u;
                        if (groups > max_g) groups = max_g;
                        if (groups == 0u) {
                            ++mesh_drop_cnt;
                            continue;
                        }
                        ma.is_indirect = true;
                    }
                    ma.groups = groups;
                    const size_t pay_sz = AlignUp(static_cast<size_t>(groups) * cp->mesh_payload_stride * 4u, 256u);
                    const size_t off_sz = AlignUp(static_cast<size_t>(groups) * 4u, 256u);
                    const size_t arg_sz = 256u;
                    if (mesh_bump + pay_sz + off_sz + arg_sz <= bump_limit) {
                        ma.payload_off = mesh_bump; ma.payload_sz = pay_sz; mesh_bump += pay_sz;
                        ma.offsets_off = mesh_bump; ma.offsets_sz = off_sz; mesh_bump += off_sz;
                        ma.args_off = mesh_bump; mesh_bump += arg_sz;
                        mesh_args_off_[item.di] = ma.args_off;
                        any_task_frame = true;
                    } else {
                        ++mesh_drop_cnt;
                    }
                } else if (item.is_indirect) {
                    const size_t blk_bytes = item.per_g;
                    const size_t avail = (bump_limit > mesh_bump + 256u) ? (bump_limit - mesh_bump - 256u) : 0u;
                    const uint32_t max_g = (blk_bytes > 0u) ? static_cast<uint32_t>(avail / blk_bytes) : 0u;
                    const uint32_t cap_g = (groups < max_g) ? groups : max_g;
                    const size_t out_sz = AlignUp(static_cast<size_t>(cap_g) * blk_bytes, 256u);
                    if (cap_g > 0u && out_sz > 0u && mesh_bump + out_sz + 256u <= bump_limit) {
                        ma.groups = cap_g;
                        ma.is_indirect = true;
                        ma.out_off = mesh_bump;
                        ma.out_sz = out_sz;
                        mesh_bump += out_sz;
                        ma.args_off = mesh_bump;
                        mesh_bump += 256u;
                        mesh_args_off_[item.di] = ma.args_off;
                    } else {
                        ++mesh_drop_cnt;
                    }
                } else {
                    ma.groups = groups;
                    const size_t out_sz = AlignUp(static_cast<size_t>(groups) * cp->mesh_block_words * 4u, 256u);
                    if (out_sz > 0u && mesh_bump + out_sz <= bump_limit) {
                        ma.out_off = mesh_bump;
                        ma.out_sz = out_sz;
                        mesh_args_off_[item.di] = ma.out_off;
                        mesh_bump += out_sz;
                    } else if (out_sz > 0u) {
                        ++mesh_drop_cnt;
                    }
                }
            }
            if (pass_has_task) {
                const size_t pass_task_off = AlignUp(mesh_bump, 256u);
                const size_t rem_limit = (plan_limit > pass_task_off) ? (plan_limit - pass_task_off) : 0u;
                const size_t target_task_sz = std::min<size_t>(
                    max_task_cap,
                    AlignUp(std::max<size_t>(16ull * 1024 * 1024,
                                             task_arena_peak_bytes_ * 2u + 8ull * 1024 * 1024),
                            4ull * 1024 * 1024));
                const size_t pass_task_sz = (target_task_sz < rem_limit) ? target_task_sz : rem_limit;
                for (const auto& item : pass_mesh_plan) {
                    if (item.is_task && mesh_args_off_[item.di] != UINT64_MAX) {
                        mesh_allocs_[item.di].out_off = pass_task_off;
                        mesh_allocs_[item.di].out_sz = pass_task_sz;
                    }
                }
                const size_t task_end = pass_task_off + pass_task_sz;
                if (task_end > max_bump_used) max_bump_used = task_end;
            }
            if (mesh_bump > max_bump_used) max_bump_used = mesh_bump;
        }
        return max_bump_used;
    };
    size_t max_bump_used = any_mesh_passes ? plan_mesh_frame(mesh_limit) : 0u;
    if (any_mesh_frame) seen_any_mesh_draw_ = true;
    if (any_mesh_frame && max_bump_used > 0u) {
        bool mesh_ok = EnsureMeshArena() && mesh_arena_.EnsureRangeCommitted(0u, max_bump_used);
        if (!mesh_ok) {
            const size_t resident_limit = mesh_arena_.ResidentPrefixBytes();
            if (resident_limit >= DeviceBumpBuffer::kSparseChunkBytes && resident_limit < max_bump_used) {
                max_bump_used = plan_mesh_frame(resident_limit);
                mesh_ok = (max_bump_used > 0u && max_bump_used <= resident_limit &&
                           mesh_arena_.EnsureRangeCommitted(0u, max_bump_used));
            }
        }
        if (!mesh_ok) {
            static uint32_t s_mfail_log = 0;
            if (++s_mfail_log <= 16u) {
                platform::Log("gpu_rec: MESH_ARENA_COMMIT_FAILED need=%zu resident=%zu limit=%zu",
                              max_bump_used, mesh_arena_.ResidentPrefixBytes(), mesh_limit);
            }
            any_mesh_frame = false;
            any_task_frame = false;
            std::fill(mesh_args_off_.begin(), mesh_args_off_.end(), UINT64_MAX);
            for (auto& ma : mesh_allocs_) ma.out_off = UINT64_MAX;
        }
    }
    if (mesh_drop_cnt > 0u) {
        static uint32_t s_mdrop_log = 0;
        if (s_mdrop_log < 8u) {
            ++s_mdrop_log;
            platform::Log("gpu_rec: MESH_ARENA_FULL dropped=%u bump=%zu/%zu",
                          mesh_drop_cnt, max_bump_used, mesh_limit);
        }
    }

    // Single fused linear pre-pass over passes/draws:
    //  1) tight-pack draw_desc_off_ in desc_buf_,
    //  2) plan GPU-side indirect draw argument clamp jobs (pass_ind_job_* / ind_draw_off_),
    //  3) summarize per-pass depth/stencil usage, effective color-write mask OR, and SSBO/XFB writes.
    pass_scan_flags_.assign(num_passes, PassScanFlags{});
    auto& pass_scan_flags = pass_scan_flags_;
    ind_clamp_cursor_ = 0u;
    if (indirect_draw_count_.load(std::memory_order_relaxed) > 0u) {
        ind_draw_off_.assign(draws.size(), UINT32_MAX);
    } else {
        ind_draw_off_.clear();
    }
    pass_ind_job_first_.assign(num_passes, 0u);
    pass_ind_job_count_.assign(num_passes, 0u);
    {
        const size_t desc_half_cap_plan = desc_buf_.Capacity() / kFramesInFlight;
        draw_desc_off_.assign(draws.size(), UINT32_MAX);
        size_t desc_plan_cursor = 0u;
        const bool can_ind_clamp = (ind_clamp_pipe_ != VK_NULL_HANDLE &&
                                    ind_clamp_buf_.MappedBase() != nullptr &&
                                    ctx_->CmdPushConstants != nullptr);
        IndClampJob* jobs_cpu = nullptr;
        if (can_ind_clamp) {
            const size_t ind_slot_base = static_cast<size_t>(cur_slot_) * kIndClampSlotBytes;
            auto* st_w = reinterpret_cast<uint32_t*>(ind_clamp_buf_.MappedBase() + ind_slot_base);
            st_w[0] = 0u;
            st_w[1] = 0u;
            if (draw_res != nullptr) {
                jobs_cpu = reinterpret_cast<IndClampJob*>(
                    ind_clamp_buf_.MappedBase() + ind_slot_base + kIndClampJobsBase);
            }
        }
        const bool eds3_cmask_cap = ctx_->has_eds3_color_write_mask;
        uint32_t prev_dp_id = 0u;
        const shader::CompiledPipeline* prev_dp_cp = nullptr;
        for (uint32_t p = 0; p < num_passes; ++p) {
            pass_ind_job_first_[p] = ind_clamp_cursor_;
            auto& pf = pass_scan_flags[p];
            const bool pass_zeta_has_stencil =
                (passes[p].zeta_va != 0ull) && tegra::ZetaFormatHasStencil(passes[p].zeta_fmt);
            pf.writes_stencil = pass_zeta_has_stencil && passes[p].clear_stencil_on_load;
            const uint32_t d0 = passes[p].first_draw;
            const uint32_t d1 = (d0 + passes[p].draw_count <= draws.size())
                                    ? (d0 + passes[p].draw_count)
                                    : static_cast<uint32_t>(draws.size());
            const DrawRenderState* prev_st_scan = nullptr;
            bool prev_st_tests_stencil = false;
            bool prev_st_writes_stencil = false;
            uint32_t prev_st_cmask = 0xFFFFFFFFu;
            for (uint32_t di = d0; di < d1; ++di) {
                if (di + 8u < d1) {
                    __builtin_prefetch(&draws[di + 8u], 0, 1);
                    if (draw_res != nullptr && di + 8u < draw_res->size()) {
                        __builtin_prefetch(&(*draw_res)[di + 8u], 0, 1);
                    }
                }
                const auto& d = draws[di];
                const shader::CompiledPipeline* cp = nullptr;
                if (d.pipeline_id > 0u) {
                    cp = (d.pipeline_id == prev_dp_id) ? prev_dp_cp : pipe_cache_.FindById(d.pipeline_id);
                    prev_dp_id = d.pipeline_id;
                    prev_dp_cp = cp;
                }
                if ((d.draw_flags & 2u) != 0u) {
                    pf.tests_depth = true;
                    if ((d.draw_flags & 4u) != 0u) pf.any_draw_writes_depth = true;
                    if (((d.draw_flags >> 4) & 7u) == 2u) pf.has_equal_depth_cmp = true;
                }
                const DrawResources* drp = (draw_res != nullptr && di < draw_res->size()) ? &(*draw_res)[di] : nullptr;
                uint32_t draw_st_cmask = 0xFFFFFFFFu;
                if (drp != nullptr) {
                    const DrawRenderState* st_p = drp->state;
                    if (st_p != nullptr) {
                        if (st_p != prev_st_scan) {
                            prev_st_scan = st_p;
                            prev_st_cmask = st_p->color_mask_packed;
                            if (pass_zeta_has_stencil && (st_p->stencil_state & 1u) != 0u) {
                                prev_st_tests_stencil = true;
                                prev_st_writes_stencil =
                                    (st_p->stencil_front_write_mask != 0u || st_p->stencil_back_write_mask != 0u);
                            } else {
                                prev_st_tests_stencil = false;
                                prev_st_writes_stencil = false;
                            }
                        }
                        if (prev_st_tests_stencil) pf.tests_stencil = true;
                        if (prev_st_writes_stencil) pf.writes_stencil = true;
                        draw_st_cmask = prev_st_cmask;
                    }
                    if (drp->xfb != nullptr) {
                        pf.wrote_xfb = true;
                        pf.wrote_ssbo = true;
                    } else if (drp->gs_gpu_va != 0ull) {
                        pf.wrote_ssbo = true;
                    }
                }
                if (cp != nullptr && cp->has_ssbo_write) {
                    pf.wrote_ssbo = true;
                }
                bool desc_eligible = true;
                size_t need = desc_set_size_;
                if (d.pipeline_id > 0u) {
                    if (cp != nullptr) {
                        if (cp->ptr_list_fill.valid || cp->is_compute || cp->pipeline == VK_NULL_HANDLE) {
                            desc_eligible = false;
                        } else {
                            need = cp->desc_set_size;
                        }
                    }
                } else if (d.vs_gpu_va != 0u || d.fs_gpu_va != 0u) {
                    desc_eligible = false;
                }
                if (desc_eligible) {
                    const uint32_t cp_fm = (cp != nullptr) ? cp->frag_color_mask : 0xFFFFFFFFu;
                    pf.color_write_mask_or |= eds3_cmask_cap ? (draw_st_cmask & cp_fm) : draw_st_cmask;
                    if (need == 0u) need = desc_align_;
                    const size_t step = AlignUp(need, desc_align_);
                    if (desc_plan_cursor + step <= desc_half_cap_plan && desc_plan_cursor <= UINT32_MAX) {
                        draw_desc_off_[di] = static_cast<uint32_t>(desc_plan_cursor);
                        desc_plan_cursor += step;
                    } else {
                        // Suppress both compute and graphics stages if a mesh-emul draw cannot fit.
                        if (di < mesh_args_off_.size()) mesh_args_off_[di] = UINT64_MAX;
                        if (di < mesh_allocs_.size()) mesh_allocs_[di].out_off = UINT64_MAX;
                    }
                }
                if (jobs_cpu != nullptr && drp != nullptr &&
                    drp->indirect_gpu_va != 0ull && drp->host_indirect_off != UINT64_MAX &&
                    drp->indirect_count_gpu_va == 0ull && ind_clamp_cursor_ < kMaxIndClampCmds) {
                    const size_t cmd_sz =
                        drp->indexed ? sizeof(VkDrawIndexedIndirectCommand) : sizeof(VkDrawIndirectCommand);
                    const size_t src_cap = drp->indirect_in_ssbo ? ssbo_pool_.Capacity() : vtx_ring_.Capacity();
                    const uint64_t src_base = drp->indirect_in_ssbo ? ssbo_pool_.GpuBase() : vtx_ring_.GpuBase();
                    if (src_base != 0ull && drp->host_indirect_off <= src_cap - cmd_sz &&
                        !(di < mesh_args_off_.size() && mesh_args_off_[di] != UINT64_MAX) &&
                        !(cp != nullptr && (cp->is_mesh_emul || cp->is_compute || cp->ptr_list_fill.valid))) {
                        uint32_t cap_or_tag = 0xfffffffeu; // non-indexed DrawArraysIndirect tag
                        bool ib_ok = true;
                        if (drp->indexed) {
                            const size_t ib_bytes = drp->ib_in_ssbo ? ssbo_pool_.Capacity() : vtx_ring_.Capacity();
                            if (drp->host_ib_off >= ib_bytes) {
                                ib_ok = false;
                            } else {
                                size_t avail_bytes = ib_bytes - drp->host_ib_off;
                                if (drp->ib_limit_bytes > 0u &&
                                    static_cast<size_t>(drp->ib_limit_bytes) < avail_bytes) {
                                    avail_bytes = static_cast<size_t>(drp->ib_limit_bytes);
                                }
                                const uint64_t idx64 = avail_bytes / (drp->ib_format == 2u ? 4u : 2u);
                                cap_or_tag = (idx64 >= 0xfffffffdu) ? 0xfffffffdu : static_cast<uint32_t>(idx64);
                            }
                        }
                        if (ib_ok) {
                            if (ind_draw_off_.size() != draws.size()) {
                                ind_draw_off_.assign(draws.size(), UINT32_MAX);
                            }
                            const uint64_t src_va = src_base + drp->host_indirect_off;
                            const uint32_t cmd_idx = ind_clamp_cursor_++;
                            jobs_cpu[cmd_idx] = {src_va, cmd_idx * 8u, cap_or_tag};
                            ind_draw_off_[di] = static_cast<uint32_t>(kIndClampOutBase + cmd_idx * 32u);
                            ++pass_ind_job_count_[p];
                        }
                    }
                }
            }
        }
        draw_desc_bytes_ = desc_plan_cursor;
        if (draw_desc_bytes_ > 0u) {
            const size_t plan_slot_off = static_cast<size_t>(cur_slot_) * desc_half_cap_plan;
            if (!desc_buf_.EnsureRangeCommitted(plan_slot_off, draw_desc_bytes_)) {
                std::fill(draw_desc_off_.begin(), draw_desc_off_.end(), UINT32_MAX);
                draw_desc_bytes_ = 0u;
                std::fill(mesh_args_off_.begin(), mesh_args_off_.end(), UINT64_MAX);
                for (auto& ma : mesh_allocs_) ma.out_off = UINT64_MAX;
            }
        }
    }

    // Split large passes (> 48 draws) into parallel Secondary-CB chunks, and split mixed depth-write /
    // depth-sample passes cleanly at rw<->ro boundaries so RADV HTILE barriers execute between them!
    // Tiny 1..4-draw passes without splits or occlusion queries record inline on primary_cb_ to skip
    // secondary CB begin/end + CmdExecuteCommands + worker synchronization overhead.
    pass_chunk_count_ = 0;
    const bool has_occ_spans = (occ_queries != nullptr && occ_queries->queries != nullptr &&
                                !occ_queries->queries->empty() && occ_queries->spans != nullptr &&
                                !occ_queries->spans->empty());
    size_t occ_scan_idx = 0u;
    for (uint32_t p = 0; p < num_passes; ++p) {
        pass_chunk_first_[p] = static_cast<uint16_t>(pass_chunk_count_);
        pass_inline_primary_[p] = 0u;
        const uint32_t dc = passes[p].draw_count;
        // Load operations and clear rectangles run in the primary. Empty
        // secondaries would inherit attachments that layered clears can omit.
        if (!dc) {
            pass_chunk_len_[p] = 0;
            continue;
        }
        const uint32_t rem_passes = num_passes - p - 1u;
        const uint32_t max_for_p = (kMaxSecChunksPerFrame > pass_chunk_count_ + rem_passes)
                                       ? (kMaxSecChunksPerFrame - pass_chunk_count_ - rem_passes)
                                       : 1u;
        bool has_depth_fb_split = false;
        const bool may_depth_sample = (p >= pass_has_depth_sample_.size() || pass_has_depth_sample_[p] != 0u);
        if (passes[p].zeta_va != 0 && dc > 1u && max_for_p >= 2u && may_depth_sample) {
            bool saw_wr_z = false;
            const uint64_t p_zva = passes[p].zeta_va;
            const uint32_t d0 = passes[p].first_draw;
            const uint32_t d1 = (d0 + dc <= draws.size()) ? (d0 + dc) : static_cast<uint32_t>(draws.size());
            for (uint32_t di = d0; di < d1; ++di) {
                const auto& drw = draws[di];
                const bool wr_z = ((drw.draw_flags & 2u) != 0u) && ((drw.draw_flags & 4u) != 0u);
                if (wr_z) {
                    saw_wr_z = true;
                } else if (saw_wr_z) {
                    uint32_t bc = 0u;
                    const DrawBoundSlot* db = MutableDrawBoundsFor(di, &bc);
                    if (db != nullptr) {
                        for (uint32_t bi = 0u; bi < bc; ++bi) {
                            const auto* ct = reinterpret_cast<const CachedTexture*>(static_cast<uintptr_t>(db[bi].a));
                            if (ct >= &depth_pool_[0].tex && ct <= &depth_pool_[kMaxDepthSlots - 2u].tex_array &&
                                ct->gpu_va == p_zva) {
                                has_depth_fb_split = true;
                                break;
                            }
                        }
                    }
                    if (has_depth_fb_split) break;
                }
            }
        }
        if (has_depth_fb_split) {
            const uint64_t p_zva = passes[p].zeta_va;
            const uint32_t d0 = passes[p].first_draw;
            const uint32_t d1 = (d0 + dc <= draws.size()) ? (d0 + dc) : static_cast<uint32_t>(draws.size());
            uint8_t cur_ro = 0u;
            uint32_t run_start = d0;
            uint16_t made = 0;
            auto emit_run = [&](uint32_t rstart, uint32_t rcnt, uint8_t ro_flag) {
                if (rcnt == 0u) return;
                uint32_t kChunkDraws = frame_hot_cfg_.stage2_chunk_draws;
#ifndef MARIACHII_PUBLIC_BUILD
                {
                    bool hot_ok = false;
                    uint32_t ov = 0u;
                    MARIACHII_HOT_CALL_GUARDED(hot::HotSlot::Stage2Sched, hot::HotStage2Ops,
                                               hot::HotReaderId::RenderThread, pick_chunk_draws,
                                               hot_ok, ov, rcnt, worker_count);
                    if (hot_ok && ov >= 16u && ov <= 512u) kChunkDraws = ov;
                }
#endif
                if (kChunkDraws < 16u) kChunkDraws = 16u;
                if (kChunkDraws > 512u) kChunkDraws = 512u;
                uint32_t off = 0u;
                while (off < rcnt) {
                    const uint32_t avail = (max_for_p > made) ? (max_for_p - made) : 1u;
                    const uint32_t rem = rcnt - off;
                    const uint32_t take = (avail <= 1u || rem <= kChunkDraws) ? rem : kChunkDraws;
                    pass_chunks_[pass_chunk_count_++] = {static_cast<uint16_t>(p), rstart + off, take, ro_flag};
                    off += take;
                    ++made;
                }
            };
            for (uint32_t di = d0; di < d1; ++di) {
                const auto& drw = draws[di];
                const bool wr_z = ((drw.draw_flags & 2u) != 0u) && ((drw.draw_flags & 4u) != 0u);
                bool samp_z = false;
                if (!wr_z) {
                    uint32_t bc = 0u;
                    const DrawBoundSlot* db = MutableDrawBoundsFor(di, &bc);
                    if (db != nullptr) {
                        for (uint32_t bi = 0u; bi < bc; ++bi) {
                            const auto* ct = reinterpret_cast<const CachedTexture*>(static_cast<uintptr_t>(db[bi].a));
                            if (ct >= &depth_pool_[0].tex && ct <= &depth_pool_[kMaxDepthSlots - 2u].tex_array &&
                                ct->gpu_va == p_zva) {
                                samp_z = true;
                                break;
                            }
                        }
                    }
                }
                const uint8_t want_ro = wr_z ? 0u : (samp_z ? 1u : cur_ro);
                if (want_ro != cur_ro && di > run_start && made + 1u < max_for_p) {
                    emit_run(run_start, di - run_start, cur_ro);
                    run_start = di;
                    cur_ro = want_ro;
                } else if (di == run_start) {
                    cur_ro = want_ro;
                }
            }
            emit_run(run_start, d1 - run_start, cur_ro);
            pass_chunk_len_[p] = made;
        } else {
            uint32_t kChunkDraws = frame_hot_cfg_.stage2_chunk_draws;
#ifndef MARIACHII_PUBLIC_BUILD
            {
                bool hot_ok = false;
                uint32_t ov = 0u;
                MARIACHII_HOT_CALL_GUARDED(hot::HotSlot::Stage2Sched, hot::HotStage2Ops,
                                           hot::HotReaderId::RenderThread, pick_chunk_draws,
                                           hot_ok, ov, dc, worker_count);
                if (hot_ok && ov >= 16u && ov <= 512u) kChunkDraws = ov;
            }
#endif
            if (kChunkDraws < 16u) kChunkDraws = 16u;
            if (kChunkDraws > 512u) kChunkDraws = 512u;
            bool can_inline_tiny = false; // Keep tiny passes on idle parallel workers (cpu_trace showed cpu 11 leads workers by +0.45ms)
#ifdef MARIACHII_HOST_BUILD
            if (compare_targets) can_inline_tiny = false;
#endif
            if (can_inline_tiny) {
                const bool p_depth_only = (!passes[p].HasAnyColorRt() && passes[p].zeta_va != 0);
                if (!p_depth_only) {
                    const uint32_t p_att_cnt =
                        (passes[p].rt_count >= 1u && passes[p].rt_count <= 8u) ? passes[p].rt_count : 1u;
                    for (uint32_t r = 0u; r < p_att_cnt; ++r) {
                        const uint64_t rva = (r == 0u && passes[p].rt_vas[0] == 0) ? passes[p].rt_va : passes[p].rt_vas[r];
                        if (rva == 0ull) {
                            can_inline_tiny = false;
                            break;
                        }
                    }
                }
            }
            if (can_inline_tiny && p < pass_first_self_sample_draw_.size() &&
                (passes[p].self_sample_rt || passes[p].self_sample_rt_mask != 0u || passes[p].self_sample_depth)) {
                const uint32_t split_d = pass_first_self_sample_draw_[p];
                if (split_d > passes[p].first_draw && split_d < passes[p].first_draw + dc) {
                    can_inline_tiny = false;
                }
            }
            if (can_inline_tiny && has_occ_spans) {
                const auto& osp = *occ_queries->spans;
                const uint32_t p0 = passes[p].first_draw;
                const uint32_t p1 = p0 + dc;
                while (occ_scan_idx < osp.size() && osp[occ_scan_idx].first_draw + osp[occ_scan_idx].draw_count <= p0) {
                    ++occ_scan_idx;
                }
                if (occ_scan_idx < osp.size() && osp[occ_scan_idx].first_draw < p1) {
                    can_inline_tiny = false;
                }
            }
            if (can_inline_tiny) {
                pass_chunk_len_[p] = 0u;
                pass_inline_primary_[p] = 1u;
            } else if (dc <= kChunkDraws || max_for_p <= 1u) {
                pass_chunks_[pass_chunk_count_++] = {static_cast<uint16_t>(p), passes[p].first_draw, dc, 0u};
                pass_chunk_len_[p] = 1u;
            } else {
                uint32_t n_chunks = (dc + kChunkDraws - 1u) / kChunkDraws;
                if (n_chunks > max_for_p) n_chunks = max_for_p;
                const uint32_t per_c = (dc + n_chunks - 1u) / n_chunks;
                uint32_t off = 0;
                uint16_t made = 0;
                while (off < dc) {
                    const uint32_t cnt = (dc - off < per_c) ? (dc - off) : per_c;
                    pass_chunks_[pass_chunk_count_++] = {static_cast<uint16_t>(p), passes[p].first_draw + off, cnt, 0u};
                    off += cnt;
                    ++made;
                }
                pass_chunk_len_[p] = made;
            }
        }
        // Split Stage-2 secondary CB chunks at first self-sampling draw so mid-pass RT/depth
        // snapshots copy rendered draws [first_draw, first_self_sample_draw) before decals sample them.
        if (p < pass_first_self_sample_draw_.size() &&
            (passes[p].self_sample_rt || passes[p].self_sample_rt_mask != 0u || passes[p].self_sample_depth) &&
            pass_chunk_len_[p] < max_for_p) {
            const uint32_t split_d = pass_first_self_sample_draw_[p];
            if (split_d > passes[p].first_draw && split_d < passes[p].first_draw + dc) {
                const uint32_t start = pass_chunk_first_[p];
                for (uint32_t ci = start; ci < pass_chunk_count_; ++ci) {
                    auto& chunk = pass_chunks_[ci];
                    const uint32_t end = chunk.first_draw + chunk.draw_count;
                    if (split_d <= chunk.first_draw || split_d >= end) continue;
                    for (uint32_t j = pass_chunk_count_; j > ci; --j) pass_chunks_[j] = pass_chunks_[j - 1];
                    chunk.draw_count = split_d - chunk.first_draw;
                    pass_chunks_[ci + 1].first_draw = split_d;
                    pass_chunks_[ci + 1].draw_count = end - split_d;
                    ++pass_chunk_count_;
                    ++pass_chunk_len_[p];
                    break;
                }
            }
        }
#ifdef MARIACHII_HOST_BUILD
        // Split only the recording ranges. Keep the draw list and pass identities intact.
        if (compare_targets && replay_depth.pass == p) {
            const uint32_t start = pass_chunk_first_[p];
            for (uint32_t k = 0; k < replay_depth.count && pass_chunk_len_[p] < max_for_p; ++k) {
                const uint32_t cut = passes[p].first_draw + replay_depth.first + k * replay_depth.step;
                for (uint32_t ci = start; ci < pass_chunk_count_; ++ci) {
                    auto& chunk = pass_chunks_[ci];
                    const uint32_t end = chunk.first_draw + chunk.draw_count;
                    if (cut <= chunk.first_draw || cut >= end) continue;
                    for (uint32_t j = pass_chunk_count_; j > ci; --j) pass_chunks_[j] = pass_chunks_[j - 1];
                    chunk.draw_count = cut - chunk.first_draw;
                    pass_chunks_[ci + 1].first_draw = cut;
                    pass_chunks_[ci + 1].draw_count = end - cut;
                    ++pass_chunk_count_;
                    ++pass_chunk_len_[p];
                    break;
                }
            }
        }
#endif
    }
    for (uint32_t p = 0; p < num_passes; ++p) {
        if (pass_chunk_len_[p] == 0u && pass_inline_primary_[p] == 0u) continue;
        auto& pi = pass_inh_info_[p];
        const bool depth_only = (!passes[p].HasAnyColorRt() && passes[p].zeta_va != 0);
        const uint32_t att_cnt = depth_only
                                     ? 0u
                                     : ((passes[p].rt_count >= 1u && passes[p].rt_count <= 8u)
                                            ? passes[p].rt_count : 1u);
        uint32_t ri_layer_count = 1u;
        if (!depth_only && passes[p].rt_depth >= 2u) {
            for (uint32_t r = 0; r < att_cnt; ++r) {
                const uint64_t rva = (r == 0 && passes[p].rt_vas[0] == 0) ? passes[p].rt_va : passes[p].rt_vas[r];
                const auto vt = FindVolumeTarget(rva, passes[p], r);
                if (vt.slot >= 0 && vt.layered && vol_pool_[vt.slot].layered_view != VK_NULL_HANDLE) {
                    const auto& vl = vol_pool_[vt.slot];
                    const uint32_t total_layers = (vl.tex_type == 2u) ? vl.depth : vl.array_layers;
                    const uint32_t want_layers = (passes[p].rt_depth >= 2u && passes[p].rt_depth <= total_layers)
                                                     ? passes[p].rt_depth : total_layers;
                    if (want_layers > ri_layer_count) ri_layer_count = want_layers;
                }
            }
        }
        const VkFormat dfmt = ResolvePassDepthFormat(passes[p]);
        const uint8_t eff_msaa_inh = (passes[p].msaa_samples == 2u || passes[p].msaa_samples == 4u ||
                                      passes[p].msaa_samples == 8u)
                                         ? passes[p].msaa_samples : 1u;
        int dslot = -1;
        if (passes[p].zeta_va != 0) {
            const uint32_t pzw = (passes[p].zeta_width >= 16u ? passes[p].zeta_width : passes[p].width) << passes[p].zeta_mip;
            const uint32_t pzh = (passes[p].zeta_height >= 16u ? passes[p].zeta_height : passes[p].height) << passes[p].zeta_mip;
            for (uint32_t ds = 0; ds < depth_pool_active_; ++ds) {
                if (depth_pool_[ds].zeta_va == passes[p].zeta_va && depth_pool_[ds].image != VK_NULL_HANDLE &&
                    depth_pool_[ds].samples == eff_msaa_inh) {
                    if (depth_pool_[ds].width == pzw && depth_pool_[ds].height == pzh &&
                        (dfmt == VK_FORMAT_UNDEFINED || depth_pool_[ds].vk_fmt == dfmt)) {
                        dslot = static_cast<int>(ds);
                        break;
                    }
                    if (dslot < 0) dslot = static_cast<int>(ds);
                }
            }
        }
        const bool has_depth = !(ri_layer_count > 1u && (dslot < 0 || depth_pool_[dslot].layers < ri_layer_count)) &&
                               !(eff_msaa_inh > 1u && dslot < 0);
        const bool depth_has_stencil = (dslot < 0 || depth_pool_[dslot].vk_fmt != VK_FORMAT_D16_UNORM) &&
                                       (dfmt != VK_FORMAT_D16_UNORM && dfmt != VK_FORMAT_D32_SFLOAT);
        pi.depth_fmt = has_depth ? dfmt : VK_FORMAT_UNDEFINED;
        pi.stencil_fmt = (has_depth && depth_has_stencil) ? dfmt : VK_FORMAT_UNDEFINED;
        pi.att_cnt = static_cast<uint8_t>(att_cnt);
        uint8_t imask = 0u;
        for (uint32_t r = 0; r < att_cnt; ++r) {
            const uint64_t rva = (r == 0 && passes[p].rt_vas[0] == 0) ? passes[p].rt_va : passes[p].rt_vas[r];
            const VkFormat cfmt = (rva == 0ull) ? VK_FORMAT_UNDEFINED
                                                : ResolvePassRtFormat(passes[p], r, rva == swapchain_rt_va_);
            pi.color_fmts[r] = cfmt;
            if (tegra::IsIntegerVkFormat(cfmt)) imask |= static_cast<uint8_t>(1u << r);
        }
        pi.int_rt_mask = imask;
    }
    for (uint32_t ci = 0; ci < pass_chunk_count_; ++ci) {
        pass_chunk_ready_[ci].store(0u, std::memory_order_relaxed);
        chunk_occ_first_[ci] = 0u;
        chunk_occ_cnt_[ci] = 0u;
        chunk_submitted_[ci] = 0u;
    }
    chunk_occ_spans_.clear();
    total_occ_qslots_ = 0u;
    slot_occ_qslots_[cur_slot_] = 0u;
    pending_occ_queries_[cur_slot_].clear();
    if (occ_queries != nullptr && occ_queries->queries != nullptr && !occ_queries->queries->empty() &&
        occ_query_pool_ != VK_NULL_HANDLE && ctx_->CmdResetQueryPool != nullptr &&
        ctx_->CmdBeginQuery != nullptr && ctx_->CmdEndQuery != nullptr) {
        const auto& qs = *occ_queries->queries;
        const size_t n_spans = (occ_queries->spans != nullptr) ? occ_queries->spans->size() : 0u;
        static std::vector<uint32_t> s_sp_qfirst;
        static std::vector<uint32_t> s_sp_qend;
        static std::vector<uint8_t> s_sp_ovf;
        s_sp_qfirst.assign(n_spans, UINT32_MAX);
        s_sp_qend.assign(n_spans, 0u);
        s_sp_ovf.assign(n_spans, 0u);
        if (n_spans > 0u) {
            const auto& spans = *occ_queries->spans;
            size_t si = 0u;
            for (uint32_t ci = 0u; ci < pass_chunk_count_; ++ci) {
                chunk_occ_first_[ci] = static_cast<uint32_t>(chunk_occ_spans_.size());
                const auto& ch = pass_chunks_[ci];
                const auto& pb = passes[ch.pass_idx];
                if (pb.width == 0u || pb.height == 0u || ch.draw_count == 0u) continue;
                const uint32_t c0 = ch.first_draw;
                const uint32_t c1 = c0 + ch.draw_count;
                while (si < n_spans && spans[si].first_draw + spans[si].draw_count <= c0) ++si;
                for (size_t sj = si; sj < n_spans; ++sj) {
                    const uint32_t s0 = spans[sj].first_draw;
                    const uint32_t s1 = s0 + spans[sj].draw_count;
                    if (s0 >= c1) break;
                    const uint32_t ov0 = (s0 > c0) ? s0 : c0;
                    const uint32_t ov1 = (s1 < c1) ? s1 : c1;
                    if (ov1 > ov0) {
                        if (total_occ_qslots_ < kMaxOccQueries) {
                            const uint32_t qslot = total_occ_qslots_++;
                            if (s_sp_qfirst[sj] == UINT32_MAX) s_sp_qfirst[sj] = qslot;
                            s_sp_qend[sj] = qslot + 1u;
                            chunk_occ_spans_.push_back({ov0, ov1, qslot});
                            ++chunk_occ_cnt_[ci];
                        } else {
                            s_sp_ovf[sj] = 1u;
                        }
                    }
                    if (s1 <= c1) si = sj + 1u;
                }
            }
        }
        pending_occ_queries_[cur_slot_].reserve(qs.size());
        for (const auto& q : qs) {
            uint32_t qlo = UINT32_MAX, qhi = 0u;
            bool ovf = false;
            const uint32_t sp_end = (q.first_span + q.span_count <= n_spans)
                                        ? (q.first_span + q.span_count)
                                        : static_cast<uint32_t>(n_spans);
            for (uint32_t k = q.first_span; k < sp_end; ++k) {
                if (s_sp_ovf[k] != 0u) ovf = true;
                if (s_sp_qfirst[k] != UINT32_MAX) {
                    if (s_sp_qfirst[k] < qlo) qlo = s_sp_qfirst[k];
                    if (s_sp_qend[k] > qhi) qhi = s_sp_qend[k];
                } else if (occ_queries->spans != nullptr && (*occ_queries->spans)[k].draw_count > 0u) {
                    ovf = true;
                }
            }
            PendingOccQuery pq{};
            pq.guest_va = q.guest_va;
            pq.first_slot = (qlo < qhi) ? qlo : 0u;
            pq.slot_count = (qlo < qhi) ? (qhi - qlo) : 0u;
            pq.span_count = q.span_count;
            pq.long_report = q.long_report;
            pq.overflow = ovf;
            pending_occ_queries_[cur_slot_].push_back(pq);
        }
        slot_occ_qslots_[cur_slot_] = total_occ_qslots_;
        for (uint32_t qs_i = 0u; qs_i < total_occ_qslots_; ++qs_i) {
            occ_qslot_state_[qs_i].store(0u, std::memory_order_relaxed);
            occ_qslot_valid_[cur_slot_][qs_i] = 0u;
        }
        if (total_occ_qslots_ > 0u && occ_readback_buf_.MappedBase() != nullptr) {
            std::memset(occ_readback_buf_.MappedBase() + static_cast<size_t>(cur_slot_) * kOccReadbackSlotBytes,
                        0, static_cast<size_t>(total_occ_qslots_) * 16u);
        }
    }

    if (++worker_desc_epoch_ == 0u) {
        for (uint32_t wi = 0; wi < kMaxWorkers; ++wi) {
            for (auto& e : workers_[wi].desc_set_cache) e = {};
        }
        worker_desc_epoch_ = 1u;
    }
    // Dispatch parallel pass-chunk recording to background workers 1..(worker_count-1) while render_thread records primary_cb_
    // and steals unclaimed secondary chunks on workers_[0] whenever it would otherwise spin waiting!
    // Respects stage2_workers=1 (rec_bg_workers=0: single-threaded recording on Worker 0, zero background wakes).
    const uint32_t rec_active = worker_count;
    const uint32_t rec_bg_workers = (rec_active > 1u) ? (rec_active - 1u) : 0u;
    // Acquire worker_pool_busy_ across the entire RecordPasses worker lifetime so concurrent
    // TryRunParallelForExact() calls on gpu_thread_ never hijack active recording workers.
    struct RecordPoolGuard {
        ParallelRecorder* self = nullptr;
        uint32_t bg = 0u;
        bool active = false;
        void Acquire(ParallelRecorder* r, uint32_t bg_cnt) {
            self = r;
            bg = bg_cnt;
            while (self->worker_pool_busy_.exchange(1u, std::memory_order_acquire) != 0u) {
                _mm_pause();
            }
            active = true;
        }
        void Release() {
            if (!active) return;
            active = false;
            self->worker_pool_busy_.store(0u, std::memory_order_release);
        }
        ~RecordPoolGuard() {
            if (!active) return;
            if (bg > 0u && self->completed_workers_.Count() < bg) {
                self->completed_workers_.Wait(bg);
            }
            Release();
        }
    } record_pool_guard;
    record_pool_guard.Acquire(this, rec_bg_workers);
    cur_passes_ = &passes;
    cur_draws_ = &draws;
    cur_draw_res_ = draw_res;
    job_kind_.store(static_cast<uint32_t>(WorkerJobKind::RecordPasses), std::memory_order_relaxed);
    next_pass_.store(0, std::memory_order_relaxed);
    active_workers_.store(rec_active, std::memory_order_relaxed);
    completed_workers_.Reset();
    if (rec_bg_workers > 0u) {
        WakeWorkers();
    }
    bool w0_pool_ok = false;
    uint32_t w0_local_cb = 0u;
    if (pass_chunk_count_ > 0u && workers_[0].pools[cur_slot_] != VK_NULL_HANDLE) {
        const VkResult w0_res = ctx_->ResetCommandPool(ctx_->device, workers_[0].pools[cur_slot_], 0);
        if (w0_res != VK_SUCCESS && w0_res != VK_ERROR_OUT_OF_HOST_MEMORY && w0_res != VK_ERROR_OUT_OF_DEVICE_MEMORY) {
            VkContext::StopOnGpuError("reset worker0 command pool", w0_res);
        }
        w0_pool_ok = (w0_res == VK_SUCCESS);
    }
    const DrawResources* const w0_res_base =
        (draw_res != nullptr && draw_res->size() == draws.size()) ? draw_res->data() : nullptr;

    const uint64_t frame_seq = next_present_seq_;
    const uint64_t primary_begin_ns = platform::NowNs();
    timeline::Set(frame_seq, timeline::PrimaryBegin, primary_begin_ns);
    // While workers record secondary CBs in parallel, prepare primary CB prologue
    ctx_->BeginOneShot(primary_pool_, primary_cb_);

    ctx_->CmdResetQueryPool(primary_cb_, query_pool_, 0, do_gpu_prof ? kGpuProfileQueryCap : 2u);
#ifndef MARIACHII_PUBLIC_BUILD
    const uint32_t sim_gpu_scale_pct = frame_hot_cfg_.sim_gpu_scale_pct;
    const bool sim_frame_has_gpu_work =
        (!draws.empty() || (computes != nullptr && !computes->empty()));
    if (sim_gpu_scale_pct > 100u && sim_frame_has_gpu_work) {
        ctx_->CmdResetQueryPool(primary_cb_, query_pool_, kSimGpuTsCut, 5u);
    }
    uint32_t sim_pre_copies_emitted = 0u;
    uint32_t sim_total_copies_planned = 0u;
#endif
    bool mid_cpu_rb_emitted = false;
    bool occ_copied_at_mid_rb = false;
    bool mid_rb_include_occ = false;
    uint32_t mid_cpu_rb_cut_cs = UINT32_MAX;
    uint32_t mid_cpu_rb_cut_pass = UINT32_MAX;
    bool want_mid_cpu_rb = false;
    {
        cpu_rb_event_armed_[cur_slot_].store(false, std::memory_order_release);
        slot_has_mid_frame_cpu_rb_[cur_slot_].store(false, std::memory_order_release);
        slot_occ_ready_at_mid_rb_[cur_slot_].store(false, std::memory_order_release);
        slot_occ_direct_pool_[cur_slot_] = false;
        slot_mid_rb_max_cs_[cur_slot_] = UINT32_MAX;
        const bool sync_wait_early =
            (!use_wsi || do_shot || live_pass_draws >= 0 || live_cs_info_va != 0 || do_gpu_prof);
        const uint32_t cut_cs = slot_cpu_rb_last_cs_[cur_slot_];
        if (frame_hot_cfg_.readback_event != 0u && !sync_wait_early &&
            cpu_rb_event_[cur_slot_] != VK_NULL_HANDLE &&
            ctx_->ResetEvent != nullptr && ctx_->CmdSetEvent != nullptr &&
            HasCpuVisibleSsboReadbacks(cur_slot_) &&
            computes != nullptr && computes->size() >= 2u &&
            slot_cpu_rb_first_cs_[cur_slot_] != UINT32_MAX &&
            cut_cs != UINT32_MAX && cut_cs + 1u < computes->size() &&
            ((*computes)[cut_cs].before_pass_index < passes.size() || cut_cs + 1u < computes->size())) {
            bool all_covered = true;
            bool any_small_cpu_vis = false;
            for (const uint32_t idx : pending_ssbo_readback_[cur_slot_]) {
                if (idx >= ssbo_entries_.size()) continue;
                const auto& e = ssbo_entries_[idx];
                if (!e.gpu_written || e.host_va[0] == 0 || e.cpu_no_access) continue;
                bool is_cpu_vis = true;
                if (e.cached_vidx != UINT32_MAX) {
                    if (const auto* ve = mem_versions_.Entry(e.cached_vidx)) {
                        is_cpu_vis = (ve->vis_class != VisibilityClass::GpuOnly);
                    }
                }
                if (!is_cpu_vis) continue;
                if (e.UsesLargeShadow() || e.size > 65536u ||
                    e.last_gpu_write_cs_idx == UINT32_MAX || e.last_gpu_write_cs_idx > cut_cs) {
                    all_covered = false;
                    break;
                }
                any_small_cpu_vis = true;
            }
            if (all_covered && any_small_cpu_vis) {
                bool all_occ_before_cut = true;
                uint32_t max_occ_pass = 0u;
                if (total_occ_qslots_ > 0u) {
                    const uint32_t cut_pass = (*computes)[cut_cs].before_pass_index;
                    for (uint32_t ci = 0u; ci < pass_chunk_count_; ++ci) {
                        if (chunk_occ_cnt_[ci] > 0u) {
                            const uint32_t pidx = pass_chunks_[ci].pass_idx;
                            if (pidx >= cut_pass) {
                                all_occ_before_cut = false;
                                if (pidx > max_occ_pass) max_occ_pass = pidx;
                            }
                        }
                    }
                }
                if (all_occ_before_cut) {
                    std::lock_guard<std::mutex> guard(fence_wait_mtx_[cur_slot_]);
                    if (ctx_->ResetEvent(ctx_->device, cpu_rb_event_[cur_slot_]) == VK_SUCCESS) {
                        want_mid_cpu_rb = true;
                        mid_cpu_rb_cut_cs = cut_cs;
                        mid_rb_include_occ = all_occ_before_cut;
                    }
                } else if (max_occ_pass + 2u < passes.size()) {
                    std::lock_guard<std::mutex> guard(fence_wait_mtx_[cur_slot_]);
                    if (ctx_->ResetEvent(ctx_->device, cpu_rb_event_[cur_slot_]) == VK_SUCCESS) {
                        want_mid_cpu_rb = true;
                        mid_cpu_rb_cut_pass = max_occ_pass;
                        mid_rb_include_occ = true;
                    }
                }
            }
        }
        // Avoid injecting a mid-frame ALL_GRAPHICS_BIT pipe drain + CmdCopyQueryPoolResults
        // compute spin-wait for occlusion-only frames: end-of-frame direct host
        // vkGetQueryPoolResults reads GTT results in ~5 us after fence completion with zero GPU cost.
    }
    if (total_occ_qslots_ > 0u && occ_query_pool_ != VK_NULL_HANDLE) {
        ctx_->CmdResetQueryPool(primary_cb_, occ_query_pool_, 0u, total_occ_qslots_);
    }
    ctx_->CmdWriteTimestamp(primary_cb_, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, query_pool_, 0);
    {
        // Serialize Frame N's GPU reads/writes on shared ssbo_pool_ (indirect args, compacted IBs,
        // compute/GS SSBOs) before Frame N+1 begins transfer/compute/graphics writes to ssbo_pool_.
        VkBufferMemoryBarrier fmb{};
        fmb.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
        fmb.srcAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                            VK_ACCESS_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_INDEX_READ_BIT |
                            VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT | VK_ACCESS_UNIFORM_READ_BIT |
                            VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT |
                            (ctx_->has_transform_feedback
                                 ? static_cast<VkAccessFlags>(VK_ACCESS_TRANSFORM_FEEDBACK_WRITE_BIT_EXT)
                                 : 0u);
        fmb.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                            VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_INDIRECT_COMMAND_READ_BIT |
                            VK_ACCESS_INDEX_READ_BIT | VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT |
                            VK_ACCESS_UNIFORM_READ_BIT |
                            (ctx_->has_transform_feedback
                                 ? static_cast<VkAccessFlags>(VK_ACCESS_TRANSFORM_FEEDBACK_WRITE_BIT_EXT)
                                 : 0u);
        fmb.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        fmb.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        fmb.buffer = ssbo_pool_.Handle();
        fmb.offset = 0u;
        fmb.size = VK_WHOLE_SIZE;
        ctx_->CmdPipelineBarrier(primary_cb_,
                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT |
                                     VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT |
                                     VK_PIPELINE_STAGE_VERTEX_INPUT_BIT,
                                 VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT |
                                     VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT,
                                 0, 0, nullptr, 1, &fmb, 0, nullptr);
    }
    if (!pending_cpu_ssbo_patches_.empty() && ctx_->CmdUpdateBuffer != nullptr) {
        ssbo_patch_copy_regions_.clear();
        auto& ssbo_copy_regions = ssbo_patch_copy_regions_;
        size_t last_copy_end = 0u;
        auto flush_copy_batch = [&](bool emit_w2w) {
            if (ssbo_copy_regions.empty()) return;
            vtx_ring_.FlushCpuFence();
            ctx_->CmdCopyBuffer(primary_cb_, vtx_ring_.Handle(), ssbo_pool_.Handle(),
                                static_cast<uint32_t>(ssbo_copy_regions.size()), ssbo_copy_regions.data());
            ssbo_copy_regions.clear();
            last_copy_end = 0u;
            if (emit_w2w) {
                VkBufferMemoryBarrier w2w{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER, nullptr,
                                          VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                                          VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
                                          ssbo_pool_.Handle(), 0u, VK_WHOLE_SIZE};
                ctx_->CmdPipelineBarrier(primary_cb_, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                         VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 1, &w2w, 0, nullptr);
            }
        };
        const bool can_stage_copy = (ctx_->CmdCopyBuffer != nullptr && vtx_ring_.Handle() != VK_NULL_HANDLE);
        const size_t stage_min_words = (pending_cpu_ssbo_patches_.Groups().size() >= 64u) ? 2u : 8u;
        pending_cpu_ssbo_patches_.Emit(patch_batch_, [this, can_stage_copy, stage_min_words, &ssbo_copy_regions,
                                                      &last_copy_end, &flush_copy_batch](
                                                           size_t off, const uint32_t* src, size_t n, bool same) {
            if (same && n >= 16 && ctx_->CmdFillBuffer) {
                flush_copy_batch(true);
                ctx_->CmdFillBuffer(primary_cb_, ssbo_pool_.Handle(), off, n * 4, *src);
            } else if (can_stage_copy && n >= stage_min_words) {
                const size_t bytes = n * 4u;
                void* dst_cpu = nullptr;
                uint32_t src_off = 0u;
                if (vtx_ring_.Allocate(bytes, 4u, &dst_cpu, nullptr, &src_off) && dst_cpu != nullptr) {
                    // Strictly monotonic dstOffset inside each vkCmdCopyBuffer guarantees 0 overlapping
                    // destination regions (VUID-vkCmdCopyBuffer-pRegions-12482) and exact WAW order.
                    if (!ssbo_copy_regions.empty() && off < last_copy_end) {
                        flush_copy_batch(true);
                    }
                    std::memcpy(dst_cpu, src, bytes);
                    vtx_ring_.FlushCpuRangeNoFence(src_off, bytes);
                    ssbo_copy_regions.push_back({static_cast<VkDeviceSize>(src_off),
                                                 static_cast<VkDeviceSize>(off),
                                                 static_cast<VkDeviceSize>(bytes)});
                    last_copy_end = off + bytes;
                } else {
                    flush_copy_batch(true);
                    ctx_->CmdUpdateBuffer(primary_cb_, ssbo_pool_.Handle(), off, bytes, src);
                }
            } else {
                flush_copy_batch(true);
                ctx_->CmdUpdateBuffer(primary_cb_, ssbo_pool_.Handle(), off, n * 4, src);
            }
        });
        flush_copy_batch(false);
        // Record exact pre-shader GPU SSBO state AFTER prev_slot readback drained and BEFORE this frame's
        // shaders execute so DrainCompletedSsboReadbacksForSlot diffs strictly against true GPU mutations.
        if (deferred_prev_drain_slot_ != UINT32_MAX) {
            defer_patch_shadow_commit_ = true;
        } else {
            CommitPendingStorageWrites();
        }
        VkBufferMemoryBarrier pmb{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER, nullptr,
                                  VK_ACCESS_TRANSFER_WRITE_BIT,
                                  VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                                      VK_ACCESS_UNIFORM_READ_BIT | VK_ACCESS_INDIRECT_COMMAND_READ_BIT |
                                      VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT | VK_ACCESS_INDEX_READ_BIT,
                                  VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
                                  ssbo_pool_.Handle(), 0u, VK_WHOLE_SIZE};
        ctx_->CmdPipelineBarrier(primary_cb_, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT |
                                     VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT |
                                     VK_PIPELINE_STAGE_VERTEX_INPUT_BIT,
                                 0, 0, nullptr, 1, &pmb, 0, nullptr);
    }

    VkImage target_image = (use_wsi && !blit_wsi_early) ? ctx_->swapchain_images[swap_idx] : rt_image_;
    VkImageView target_view = (use_wsi && !blit_wsi_early) ? ctx_->swapchain_views[swap_idx] : rt_view_;

    if ((use_wsi && !blit_wsi_early) || (!use_wsi && !rt_initialized_layout_)) {
        VkImageMemoryBarrier bar{};
        bar.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        bar.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        bar.newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        bar.image = target_image;
        bar.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        bar.dstAccessMask = attachment_access(false, true, true);
        ctx_->CmdPipelineBarrier(primary_cb_, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                                 VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, 0,
                                 0, nullptr, 0, nullptr, 1, &bar);
        if (!use_wsi) rt_initialized_layout_ = true;
    }

    if (!depth_initialized_layout_ && depth_image_ != VK_NULL_HANDLE) {
        VkImageMemoryBarrier dbar{};
        dbar.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        dbar.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        dbar.newLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        dbar.image = depth_image_;
        dbar.subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT, 0, 1, 0, 1};
        dbar.dstAccessMask = attachment_access(true, true, true);
        ctx_->CmdPipelineBarrier(primary_cb_, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                                 VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT, 0,
                                 0, nullptr, 0, nullptr, 1, &dbar);
        depth_initialized_layout_ = true;
    }

    const bool do_pixel_verify = do_shot;

    // Overlap primary CB recording with CCX-1 workers (each pass waits only on its own pass_chunk_ready_!)
    const uint64_t t_wjoin = (wsi_frames_presented_ == 2699u) ? platform::NowNs() : 0ull;

    for (uint32_t s = 0; s < depth_pool_active_; ++s) {
        depth_pool_[s].layer_used_mask = 0;
        depth_pool_[s].copied_base_depth = false;
    }
    if ((any_task_frame || any_mesh_frame) && ctx_->CmdFillBuffer != nullptr) {
        ctx_->CmdFillBuffer(primary_cb_, mesh_counter_.Handle(), counter_slot_base, counter_slot_bytes, 0u);
        VkBufferMemoryBarrier fb{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER, nullptr,
                                 VK_ACCESS_TRANSFER_WRITE_BIT,
                                 VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                                 VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
                                 mesh_counter_.Handle(), 0u, VK_WHOLE_SIZE};
        ctx_->CmdPipelineBarrier(primary_cb_, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 0, 0, nullptr, 1, &fb, 0, nullptr);
    }
    // Per-frame 256-bucket chained hash index over depth_pool_[0..depth_pool_active_-1].
    std::memset(dp_ht_head_, -1, sizeof(dp_ht_head_));
    if (dp_ht_next_.size() < depth_pool_active_) dp_ht_next_.resize(depth_pool_active_, -1);
    for (int32_t si = static_cast<int32_t>(depth_pool_active_) - 1; si >= 0; --si) {
        const uint64_t zva_i = depth_pool_[si].zeta_va;
        if (zva_i != 0ull && depth_pool_[si].image != VK_NULL_HANDLE && depth_pool_[si].view != VK_NULL_HANDLE) {
            const uint32_t b = static_cast<uint32_t>(((zva_i >> 12) ^ (zva_i >> 21)) & 255u);
            dp_ht_next_[si] = dp_ht_head_[b];
            dp_ht_head_[b] = static_cast<int16_t>(si);
        } else {
            dp_ht_next_[si] = -1;
        }
    }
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

    const bool blit_wsi =
        (menu_step || (use_wsi && ctx_->swapchain_can_transfer_dst) || force_readback_) && (ctx_->CmdBlitImage != nullptr);
    const bool allow_rt_pool = (rt_pool_active_ > 1u) || use_wsi || force_readback_ || ctx_->has_swapchain;
    const bool swap_in_rt_pool = blit_wsi || (ctx_->has_swapchain && ctx_->swapchain_can_transfer_dst);
    // Per-frame 512-bucket chained hash index over rt_pool_[0..rt_pool_active_-1] (zero stale risk).
    int16_t rt_ht_head[512];
    int16_t rt_ht_next[kMaxRtSlots];
    std::memset(rt_ht_head, -1, sizeof(rt_ht_head));
    for (int32_t si = static_cast<int32_t>(rt_pool_active_) - 1; si >= 0; --si) {
        const uint64_t rva_i = rt_pool_[si].rt_va;
        if (rva_i != 0 && rt_pool_[si].image != VK_NULL_HANDLE && rt_pool_[si].view != VK_NULL_HANDLE) {
            const uint32_t b = static_cast<uint32_t>(((rva_i >> 12) ^ (rva_i >> 21)) & 511u);
            rt_ht_next[si] = rt_ht_head[b];
            rt_ht_head[b] = static_cast<int16_t>(si);
        } else {
            rt_ht_next[si] = -1;
        }
    }
    auto find_rt_slot = [&](uint64_t rva, uint32_t w, uint32_t h, VkFormat want_fmt = VK_FORMAT_UNDEFINED,
                            bool prefer_largest = false, uint8_t want_samples = 1u) -> int {
        if (!allow_rt_pool || (!swap_in_rt_pool && rva == swapchain_rt_va_)) return -1;
        if (rva == 0) return static_cast<int>(kMaxRtSlots - 1u);
        const uint8_t eff_samples = (want_samples == 2u || want_samples == 4u || want_samples == 8u) ? want_samples : 1u;
        uint32_t nw = w == 0u ? kRtWidth : (w > kMaxRtDimW ? kMaxRtDimW : w);
        uint32_t nh = h == 0u ? kRtHeight : (h > kMaxRtDimH ? kMaxRtDimH : h);
        int size_fallback = -1;
        int fallback = -1;
        bool best_rendered = false;
        bool best_covers = false;
        bool best_active = false;
        uint64_t best_render_frame = 0;
        uint64_t best_area = 0;
        const bool check_covers = (prefer_largest && w >= 16u && h >= 16u);
        const uint32_t b = static_cast<uint32_t>(((rva >> 12) ^ (rva >> 21)) & 511u);
        for (int16_t hs = rt_ht_head[b]; hs >= 0; hs = rt_ht_next[hs]) {
            const uint32_t s = static_cast<uint32_t>(hs);
            if (rt_pool_[s].rt_va == rva) {
                const bool fmt_ok = RtVkFmtCompatible(rt_pool_[s].vk_fmt, rt_pool_[s].is_srgb, want_fmt);
                const bool samp_ok = (rt_pool_[s].samples == eff_samples);
                if (!prefer_largest && rt_pool_[s].width == nw && rt_pool_[s].height == nh && samp_ok) {
                    if (fmt_ok) return static_cast<int>(s);
                    if (size_fallback < 0) size_fallback = static_cast<int>(s);
                }
                const bool is_rendered = rt_pool_[s].ever_rendered &&
                                         rt_pool_[s].layout != VK_IMAGE_LAYOUT_UNDEFINED;
                const bool covers_want = check_covers && (rt_pool_[s].width >= nw && rt_pool_[s].height >= nh);
                const bool is_active = rt_pool_[s].used_this_frame;
                const uint64_t rframe = rt_pool_[s].last_render_frame;
                const uint64_t area = static_cast<uint64_t>(rt_pool_[s].width) * rt_pool_[s].height;
                const bool better_largest =
                    (is_rendered != best_rendered)
                        ? is_rendered
                        : ((covers_want != best_covers)
                               ? covers_want
                               : ((is_active != best_active)
                                      ? is_active
                                      : ((rframe != best_render_frame) ? (rframe > best_render_frame) : (area > best_area))));
                if (fallback < 0 || (prefer_largest && better_largest)) {
                    fallback = static_cast<int>(s);
                    best_rendered = is_rendered;
                    best_covers = covers_want;
                    best_active = is_active;
                    best_render_frame = rframe;
                    best_area = area;
                }
            }
        }
        if (size_fallback >= 0) return size_fallback;
        return (fallback >= 0) ? fallback : static_cast<int>(kMaxRtSlots - 1u);
    };

    // Compact dirty-written slot lists turn O(passes * pool_active) layout scans into O(dirty) + batched barriers.
    FrameRecordState::DirtyList<kMaxRtSlots> dirty_rt;
    for (uint32_t s = 0u; s < rt_pool_active_; ++s) {
        auto& rt = rt_pool_[s];
        if (rt.image && rt.first_use.NeedsInitialLoad(rt.layout)) {
            InitializeFrameRt(rt, false);
        }
        if (rt_pool_[s].image != VK_NULL_HANDLE &&
            (rt_pool_[s].layout == VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL ||
             rt_pool_[s].layout == VK_IMAGE_LAYOUT_GENERAL ||
             rt_pool_[s].layout == VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL)) {
            dirty_rt.Mark(s);
        }
    }
    FrameRecordState::DirtyList<kMaxVolSlots> dirty_vol;
    for (uint32_t vs = 0u; vs < vol_pool_active_; ++vs) {
        if (vol_pool_[vs].image != VK_NULL_HANDLE &&
            (vol_pool_[vs].layout == VK_IMAGE_LAYOUT_UNDEFINED ||
             vol_pool_[vs].layout == VK_IMAGE_LAYOUT_GENERAL ||
             vol_pool_[vs].layout == VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL)) {
            dirty_vol.Mark(vs);
        }
    }
    FrameRecordState::DepthList dirty_depth{{}, *this, gpu_submit_seq_ + 1ull};
    for (uint32_t ds = 0u; ds < depth_pool_active_; ++ds) {
        if (depth_pool_[ds].image != VK_NULL_HANDLE &&
            depth_pool_[ds].layout == VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL) {
            dirty_depth.MarkWritten(ds);
        }
    }

    // Helper: execute ordered Pillar 3 GPU-to-GPU Fermi2D blits & MaxwellDMA copies/clears on primary_cb_!
    pending_copy_readback_[cur_slot_].clear();
    copy_readback_cursor_ = 0u;
    size_t next_gpu_copy_idx = 0;
    uint32_t gpu_copies_exec_frame = 0;
    std::vector<DeferredDmaCopyRb> deferred_dma_copy_rbs;
    size_t next_cb_splice_idx = 0u;
    FrameCopyState copies{gpu_copies, inline_copy_data, do_full_scan, next_gpu_copy_idx,
                          gpu_copies_exec_frame, deferred_dma_copy_rbs, next_cb_splice_idx};

    std::vector<FullScanRec> full_scans;
    uint32_t scan_buf_cursor = static_cast<uint32_t>(static_cast<size_t>(kRtWidth) * kRtHeight * 4u + 65536u);
    const uint32_t scan_buf_limit = static_cast<uint32_t>(compare_targets ? kTargetStart : readback_buf_.Capacity());
    std::vector<PassCropRec> pass_crops;

    // Helper: emit interleaved KeplerCompute dispatches scheduled before graphics pass `pass_limit`
    size_t next_compute_idx = 0;
    const size_t desc_half_cap_c = desc_buf_.Capacity() / kFramesInFlight;
    const size_t desc_slot_off_c = static_cast<size_t>(cur_slot_) * desc_half_cap_c;
    size_t dyn_desc_cursor = draw_desc_bytes_;
    const size_t p_ubo_dsz = ctx_->desc_buf_props.uniformBufferDescriptorSize;
    const size_t p_ssbo_dsz = ctx_->desc_buf_props.storageBufferDescriptorSize;
    const auto p_inline_probe = EnsureInlineBufDescProbe(ctx_, DefaultUboVa(), ubo_ring_, ssbo_pool_, vtx_ring_);
    const bool p_use_inline_ubo = p_inline_probe.ubo_ok;
    const uint32_t p_inline_ubo_w3 = p_inline_probe.ubo_word3;
    const bool p_use_inline_ssbo = p_inline_probe.ssbo_ok;
    const uint32_t p_inline_ssbo_w3 = p_inline_probe.ssbo_word3;
    const bool use_pbuf_cache = (p_ubo_dsz <= 32u && p_ssbo_dsz <= 32u);
    uint32_t cs_bars_emitted = 0u;
    uint32_t cs_bars_total = 0u;
    uint32_t cs_bars_tracked = 0u;
    bool gfx_shader_write_pending_for_cs = false;

    std::vector<PassPixelProbe> pass_probes;
    const size_t kProbeBufBase = static_cast<size_t>(kRtWidth) * kRtHeight * 4u + 4096u;
    const bool do_pass_probes = do_pixel_verify && ctx_->CmdCopyImageToBuffer != nullptr &&
                                (wsi_frames_presented_ == 700u || wsi_frames_presented_ == 1200u ||
                                 wsi_frames_presented_ == 2550u);

    FrameRecordState frame{
        dirty_rt, dirty_vol, dirty_depth, copies,
        {passes, draws, present_wsi, draw_res, computes},
        {do_gpu_prof, gpu_prof_spans, gpu_prof_next_q},
        {live_shot_scale, live_pass_image_va, live_pass_image_nth, image_center, image_compute,
         pass_image_seen,
#ifdef MARIACHII_HOST_BUILD
         compare_targets,
#endif
         all_img_cursor, pass_image_hdr, do_full_scan, do_file_shot, full_scans, scan_buf_cursor,
         scan_buf_limit, pass_crops},
        {want_mid_cpu_rb, mid_cpu_rb_emitted, occ_copied_at_mid_rb, mid_rb_include_occ, mid_cpu_rb_cut_cs,
         mid_cpu_rb_cut_pass,
#ifndef MARIACHII_PUBLIC_BUILD
         sim_gpu_scale_pct, sim_frame_has_gpu_work, sim_pre_copies_emitted, sim_total_copies_planned
#endif
        },
        {desc_half_cap_c, desc_slot_off_c, dyn_desc_cursor, p_ubo_dsz, p_ssbo_dsz, p_use_inline_ubo,
         p_inline_ubo_w3, p_use_inline_ssbo, p_inline_ssbo_w3, use_pbuf_cache},
        {next_compute_idx, gfx_shader_write_pending_for_cs, cs_bars_emitted, cs_bars_total,
         cs_bars_tracked},
        {counter_stride, counter_slot_base, ind_fb_slot_off},
    };

    // Stitch all workers' Secondary CBs with per-RT-slot layout transitions & full MRT (RT0..RT7)!
    bool any_mesh_pass_emitted = false;
    for (uint32_t p = 0; p < num_passes; ++p) {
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
                slots[r] = find_rt_slot(rva, pass.width, pass.height, pass_rt_fmt, false, pass.msaa_samples);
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
                atts[r].imageView = target_view;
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
                if (s_dump_flag == 1 && (rva == 0x811e2a6000ull || rva == 0x811e04d000ull)) {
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
        if (pass.has_mesh_draws && any_mesh_frame && draw_res != nullptr && !mesh_allocs_.empty() &&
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

        if (is_bruneton_frame && p >= 33u && p <= 56u) {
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
        if (do_pass_probes && (p == 70u || p == 72u || p == 73u || p == 78u || p == 89u || p == 93u || p == 29u || p == 49u)) {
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
            if (compare_targets && dslot >= 0 && ri.pDepthAttachment && datt.imageView != depth_view_) {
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
                        if (all_img_cursor + bytes > readback_buf_.Capacity()) {
                            all_pass_images_.push_back({});
                            return;
                        }
                        VkBufferImageCopy copy{};
                        copy.bufferOffset = all_img_cursor;
                        copy.imageSubresource = {aspect, mip, layer, 1u};
                        copy.imageExtent = {w, h, 1u};
                        ctx_->CmdCopyImageToBuffer(primary_cb_, ds.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                                   readback_buf_.Handle(), 1u, &copy);
                        all_pass_images_.push_back({p, 0u, w, h, ds.vk_fmt, false, pass.zeta_va, all_img_cursor,
                                                    bytes, aspect, layer, mip, after_draws});
                        all_img_cursor += (bytes + 15u) & ~size_t{15};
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
                                w0_res_base ? (w0_res_base + pass.first_draw) : nullptr,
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
                    if (compare_targets && ci + 1u < c0 + cl && replay_depth.Contains(p, sim_done)) {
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
                    if (rec_bg_workers == 0u || (w0_pool_ok && w0_local_cb < kMaxSecCbsPerWorker)) {
                        const uint32_t claim = next_pass_.fetch_add(1u, std::memory_order_relaxed);
                        if (claim < pass_chunk_count_) {
                            RecordSecondaryChunk(workers_[0], claim, w0_local_cb, cur_slot_, w0_pool_ok,
                                                 passes, draws, w0_res_base);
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
                if (compare_targets && replay_depth.Contains(p, done) && (record_color || record_depth)) {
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

        if ((do_full_scan || live_pass_image_va != 0) && !depth_only) {
            const uint64_t sh0 = (pass.draw_count > 0 && pass.first_draw < draws.size()) ? draws[pass.first_draw].vs_gpu_va : 0ull;
            const uint64_t sh1 = (pass.draw_count > 0 && pass.first_draw < draws.size()) ? draws[pass.first_draw].fs_gpu_va : 0ull;
            for (uint32_t r = 0; r < att_cnt; ++r) {
                const uint64_t rva = (r == 0 && pass.rt_vas[0] == 0) ? pass.rt_va : pass.rt_vas[r];
                const int vs = vol_slots[r];
                if (vs >= 0) {
                    const auto& vl = vol_pool_[vs];
                    if (do_full_scan && vol_is_layered[r] && vl.tex_type == 3u && vl.array_layers == 6u) {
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
        if (!image_compute && live_pass_image_va != 0 && dslot >= 0 && pass.zeta_va == live_pass_image_va && live_shot_scale == 0u &&
            !do_file_shot && depth_pool_[dslot].image != VK_NULL_HANDLE && depth_pool_[dslot].samples <= 1u &&
            depth_pool_[dslot].vk_fmt != VK_FORMAT_D16_UNORM &&
            depth_pool_[dslot].layout != VK_IMAGE_LAYOUT_UNDEFINED &&
            static_cast<size_t>(depth_pool_[dslot].width) * depth_pool_[dslot].height <= static_cast<size_t>(kRtWidth) * kRtHeight &&
            (live_pass_image_nth < 0 || pass_image_seen++ == live_pass_image_nth)) {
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
            pass_image_hdr[0] = 0x3154524Du;
            pass_image_hdr[1] = ds.width;
            pass_image_hdr[2] = ds.height;
            pass_image_hdr[3] = static_cast<uint32_t>(VK_FORMAT_R32_SFLOAT);
        }

        if (do_pass_probes && dslot >= 0 && depth_pool_[dslot].image != VK_NULL_HANDLE &&
            depth_pool_[dslot].samples <= 1u &&
            pass_probes.size() < 24u &&
            ((wsi_frames_presented_ == 2550u && (p == 70u || p == 72u || p == 73u)) ||
             (wsi_frames_presented_ == 1200u && (p == 29u || p == 49u)))) {
            const uint32_t poff = static_cast<uint32_t>(kProbeBufBase + pass_probes.size() * 64u);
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
            pass_probes.push_back({p, 999u, depth_pool_[dslot].zeta_va, dw, dh, poff, false});
        }

        if (do_pass_probes && !depth_only && slot >= 0 && rt_pool_[slot].image != VK_NULL_HANDLE &&
            rt_pool_[slot].samples <= 1u &&
            pass_probes.size() < 24u) {
            const bool want_p = (wsi_frames_presented_ == 2550u)
                                    ? (pass.rt_va == 0x137a561000ull || pass.rt_va == 0x137a5e2000ull ||
                                       pass.rt_va == 0x1378f65000ull || p == 78u || p == 89u ||
                                       p == 93u || p == 114u || p == 116u)
                                    : ((wsi_frames_presented_ == 700u)
                                           ? (pass.rt_va == 0x8110901000ull || pass.rt_va == 0x8111802000ull ||
                                              pass.rt_va == 0x811e4ff000ull)
                                           : (p == 32u || p == 73u || p == 78u || p == 79u));
            if (want_p && rt_pool_[slot].width >= 16u && rt_pool_[slot].height >= 16u) {
                const uint32_t poff = static_cast<uint32_t>(kProbeBufBase + pass_probes.size() * 64u);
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
                pass_probes.push_back({p, rt_pool_[slot].is_srgb ? 998u : 0u, pass.rt_va, pw, ph, poff, false});
            }
        }
        if (want_mid_cpu_rb && !mid_cpu_rb_emitted && p == mid_cpu_rb_cut_pass) {
            EmitFrameMidReadback(frame);
        }
    }
    EmitFrameComputes(frame, UINT32_MAX);
    EmitFrameFills(copies, UINT32_MAX, UINT32_MAX);
    EmitFrameCopies(copies, UINT32_MAX, UINT32_MAX);
    FlushPendingBcCopies(primary_cb_, UINT32_MAX);
    // Read back pitch-linear RTs/StorageImages and compact/offscreen block-linear RTs written this frame.
    uint32_t bl_rb_budget = present_wsi ? (128u * 1024u) : (2u * 1024u * 1024u);
    for (uint32_t s = 1u; s < rt_pool_active_; ++s) {
        auto& lrt = rt_pool_[s];
        if (lrt.linear_dirty) {
            lrt.linear_dirty = false;
            lrt.bl_dirty = false;
            if (lrt.samples <= 1u && lrt.linear_pitch != 0u && lrt.image != VK_NULL_HANDLE &&
                lrt.layout != VK_IMAGE_LAYOUT_UNDEFINED) {
                (void)EnqueueImageReadback(lrt.image, lrt.layout, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
                                             lrt.vk_fmt, 0u, false, 0, 0, lrt.width, lrt.height,
                                             lrt.rt_va, static_cast<int32_t>(lrt.linear_pitch), 0, 0,
                                             /*already_transfer_src=*/false, 0u, false, /*gpu_rb_mark_only=*/true);
            }
            continue;
        }
        if (lrt.bl_dirty) {
            lrt.bl_dirty = false;
            if (lrt.samples > 1u || lrt.image == VK_NULL_HANDLE || lrt.layout == VK_IMAGE_LAYOUT_UNDEFINED ||
                lrt.rt_va < 0x100000ull || lrt.rt_va == present_rt_va_ || lrt.rt_va == swapchain_rt_va_) {
                continue;
            }
            const uint32_t bpp = VkFormatTexelBpp(lrt.vk_fmt);
            const uint32_t lin_bytes = lrt.width * lrt.height * bpp;
            if (bpp == 0u || lin_bytes == 0u || lin_bytes > bl_rb_budget) continue;
            const uint8_t eff_bh = (lrt.bl_bh_gobs > 0u) ? lrt.bl_bh_gobs : 1u;
            if (EnqueueImageReadback(lrt.image, lrt.layout, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
                                       lrt.vk_fmt, 0u, false, 0, 0, lrt.width, lrt.height,
                                       lrt.rt_va, static_cast<int32_t>(lrt.width * bpp), 0, 0,
                                       /*already_transfer_src=*/false, eff_bh, lrt.bl_maxwell_gob,
                                       /*gpu_rb_mark_only=*/true)) {
                bl_rb_budget -= lin_bytes;
            }
        }
    }
    if (!pending_copy_readback_[cur_slot_].empty()) {
        VkMemoryBarrier rb_mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                              VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT};
        ctx_->CmdPipelineBarrier(primary_cb_, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &rb_mb, 0, nullptr, 0, nullptr);
    }
    if ((do_pass_probes && (wsi_frames_presented_ == 700u || wsi_frames_presented_ == 2550u)) || do_full_scan) {
        for (uint32_t vs = 0; vs < vol_pool_active_; ++vs) {
            if ((vol_pool_[vs].gpu_va == 0x138051c000ull || vol_pool_[vs].gpu_va == 0x138055d000ull ||
                 vol_pool_[vs].gpu_va == 0x137a207000ull) &&
                vol_pool_[vs].image != VK_NULL_HANDLE && vol_pool_[vs].tex_type == 2u && vol_pool_[vs].depth >= 16u &&
                pass_probes.size() + 3u < 24u) {
                const VkImageLayout old_l = vol_pool_[vs].layout;
                VkImageMemoryBarrier vb1{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
                                         VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT,
                                         VK_ACCESS_TRANSFER_READ_BIT,
                                         old_l, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                         VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, vol_pool_[vs].image,
                                         {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
                ctx_->CmdPipelineBarrier(primary_cb_, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                         VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &vb1);
                const bool is_atmo = (vol_pool_[vs].gpu_va == 0x137a207000ull);
                const uint32_t zlist[3] = {is_atmo ? 0u : 4u, is_atmo ? 8u : 16u, is_atmo ? 15u : 28u};
                const int32_t x0 = is_atmo ? 64 : 8, y0 = is_atmo ? 16 : 8;
                const int32_t x1 = is_atmo ? 192 : 24, y1 = is_atmo ? 24 : 24;
                for (uint32_t zi = 0; zi < 3u; ++zi) {
                    const uint32_t poff = static_cast<uint32_t>(kProbeBufBase + pass_probes.size() * 64u);
                    VkBufferImageCopy bic[2]{};
                    bic[0].bufferOffset = poff;
                    bic[0].imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                    bic[0].imageOffset = {x0, y0, static_cast<int32_t>(zlist[zi])};
                    bic[0].imageExtent = {1u, 1u, 1u};
                    bic[1].bufferOffset = poff + 16u;
                    bic[1].imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                    bic[1].imageOffset = {x1, y1, static_cast<int32_t>(zlist[zi])};
                    bic[1].imageExtent = {1u, 1u, 1u};
                    ctx_->CmdCopyImageToBuffer(primary_cb_, vol_pool_[vs].image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                               readback_buf_.Handle(), 2, bic);
                    pass_probes.push_back({vs, zlist[zi], vol_pool_[vs].gpu_va, vol_pool_[vs].width, vol_pool_[vs].height, poff, true});
                }
                VkImageMemoryBarrier vb2{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
                                         VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_SHADER_READ_BIT,
                                         VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                         VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, vol_pool_[vs].image,
                                         {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
                ctx_->CmdPipelineBarrier(primary_cb_, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                         VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, nullptr, 0, nullptr, 1, &vb2);
                vol_pool_[vs].layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            }
        }
    }
    if (do_pass_probes && (wsi_frames_presented_ == 700u || wsi_frames_presented_ == 2550u)) {
        for (uint32_t vs = 0; vs < vol_pool_active_; ++vs) {
            if ((vol_pool_[vs].gpu_va == 0x811844e000ull || vol_pool_[vs].gpu_va == 0x137a054000ull ||
                 vol_pool_[vs].gpu_va == 0x1379596000ull || vol_pool_[vs].gpu_va == 0x1379717000ull ||
                 vol_pool_[vs].gpu_va == 0x137a15d000ull) &&
                vol_pool_[vs].image != VK_NULL_HANDLE && pass_probes.size() + 4u < 40u) {
                const VkImageLayout old_l = vol_pool_[vs].layout;
                VkImageMemoryBarrier vb1{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
                                         VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT,
                                         VK_ACCESS_TRANSFER_READ_BIT,
                                         old_l, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                         VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, vol_pool_[vs].image,
                                         vol_pool_[vs].FullRange()};
                ctx_->CmdPipelineBarrier(primary_cb_, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                         VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &vb1);
                const bool is_ibl_out = (vol_pool_[vs].gpu_va == 0x137a054000ull);
                const uint32_t llist[4] = {0u, 2u, 6u, 8u};
                const uint32_t nl = is_ibl_out ? 4u : ((vol_pool_[vs].array_layers >= 2u) ? 2u : 1u);
                for (uint32_t li = 0; li < nl; ++li) {
                    const uint32_t lyr = is_ibl_out ? llist[li] : li;
                    if (lyr >= vol_pool_[vs].array_layers) continue;
                    const uint32_t mip = (is_ibl_out && (li == 1u || li == 3u) && vol_pool_[vs].mip_levels > 5u) ? 5u : 0u;
                    const uint32_t mw = (vol_pool_[vs].width >> mip) > 0u ? (vol_pool_[vs].width >> mip) : 1u;
                    const uint32_t mh = (vol_pool_[vs].height >> mip) > 0u ? (vol_pool_[vs].height >> mip) : 1u;
                    const uint32_t poff = static_cast<uint32_t>(kProbeBufBase + pass_probes.size() * 64u);
                    VkBufferImageCopy bic[2]{};
                    bic[0].bufferOffset = poff;
                    bic[0].imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, mip, lyr, 1};
                    bic[0].imageOffset = {static_cast<int32_t>(mw / 4u),
                                          static_cast<int32_t>(mh / 5u), 0};
                    bic[0].imageExtent = {1u, 1u, 1u};
                    bic[1].bufferOffset = poff + 16u;
                    bic[1].imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, mip, lyr, 1};
                    bic[1].imageOffset = {static_cast<int32_t>((mw * 3u) / 4u),
                                          static_cast<int32_t>((mh * 7u) / 10u), 0};
                    bic[1].imageExtent = {1u, 1u, 1u};
                    ctx_->CmdCopyImageToBuffer(primary_cb_, vol_pool_[vs].image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                               readback_buf_.Handle(), 2, bic);
                    pass_probes.push_back({vs, lyr + mip * 100u, vol_pool_[vs].gpu_va, mw, mh, poff, true});
                }
                VkImageMemoryBarrier vb2{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
                                         VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_SHADER_READ_BIT,
                                         VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                         VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, vol_pool_[vs].image,
                                         vol_pool_[vs].FullRange()};
                ctx_->CmdPipelineBarrier(primary_cb_, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                         VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, nullptr, 0, nullptr, 1, &vb2);
                vol_pool_[vs].layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            }
        }
        for (uint32_t vs = 0; vs < vol_pool_active_; ++vs) {
            if (vol_pool_[vs].gpu_va == 0x8114e0a000ull && vol_pool_[vs].image != VK_NULL_HANDLE &&
                vol_pool_[vs].tex_type == 2u && vol_pool_[vs].depth >= 241u) {
                const VkImageLayout old_l = vol_pool_[vs].layout;
                VkImageMemoryBarrier vb1{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
                                         VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                                         old_l, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                         VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, vol_pool_[vs].image,
                                         {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
                ctx_->CmdPipelineBarrier(primary_cb_, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                         VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &vb1);
                const uint32_t zlist[4] = {16u, 64u, 128u, 240u};
                for (uint32_t zi = 0; zi < 4u; ++zi) {
                    const uint32_t poff = static_cast<uint32_t>(kProbeBufBase + pass_probes.size() * 64u);
                    VkBufferImageCopy bic[2]{};
                    bic[0].bufferOffset = poff;
                    bic[0].imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                    bic[0].imageOffset = {22, 10, static_cast<int32_t>(zlist[zi])};
                    bic[0].imageExtent = {1u, 1u, 1u};
                    bic[1].bufferOffset = poff + 16u;
                    bic[1].imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                    bic[1].imageOffset = {66, 34, static_cast<int32_t>(zlist[zi])};
                    bic[1].imageExtent = {1u, 1u, 1u};
                    ctx_->CmdCopyImageToBuffer(primary_cb_, vol_pool_[vs].image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                               readback_buf_.Handle(), 2, bic);
                    pass_probes.push_back({vs, zlist[zi], vol_pool_[vs].gpu_va, vol_pool_[vs].width, vol_pool_[vs].height, poff, true});
                }
                VkImageMemoryBarrier vb2{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
                                         VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_SHADER_READ_BIT,
                                         VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                         VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, vol_pool_[vs].image,
                                         {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
                ctx_->CmdPipelineBarrier(primary_cb_, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                         VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, nullptr, 0, nullptr, 1, &vb2);
                vol_pool_[vs].layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                break;
            }
        }
    }

    const bool sync_wait =
        ((!use_wsi && (!offscreen_present || !ctx_->has_swapchain)) || do_pixel_verify || live_pass_draws >= 0 || live_cs_info_va != 0 || do_gpu_prof);
    const uint32_t swap_want_w = (present_crop_w_ >= 16u && present_crop_h_ >= 16u) ? present_crop_w_ : 0u;
    const uint32_t swap_want_h = (present_crop_w_ >= 16u && present_crop_h_ >= 16u) ? present_crop_h_ : 0u;
    const int early_swap_slot =
        ((blit_wsi || offscreen_present) && swapchain_rt_va_ != 0)
            ? find_rt_slot(swapchain_rt_va_, swap_want_w, swap_want_h, VK_FORMAT_UNDEFINED, true)
            : -1;
    int early_swap_vol_slot = -1;
    if ((blit_wsi || offscreen_present) && swapchain_rt_va_ != 0) {
        uint64_t best_vol_w = 0ull;
        for (uint32_t vs = 0u; vs < kMaxVolSlots; ++vs) {
            const auto& vl = vol_pool_[vs];
            if (vl.image == VK_NULL_HANDLE || vl.layout == VK_IMAGE_LAYOUT_UNDEFINED) continue;
            if (vl.gpu_va != swapchain_rt_va_ || vl.last_write_frame == 0ull) continue;
            if (vl.width < 16u || vl.height < 16u) continue;
            if (vl.last_write_frame >= best_vol_w) {
                best_vol_w = vl.last_write_frame;
                early_swap_vol_slot = static_cast<int>(vs);
            }
        }
    }
    // Ensure all background recording workers have completed before closing primary_cb_ and flushing descriptor buffers
    cpu_trace::Span join_trace(cpu_trace::Work::WaitWorker, 0);
    if (rec_bg_workers > 0u) {
        const uint32_t sm = frame_hot_cfg_.stage2_spin_mode;
        const uint32_t wait_spin = (sm == 1u) ? 0u : ((sm == 2u) ? 24576u : 8192u);
        uint32_t sp = 0u;
        while (completed_workers_.Count() < rec_bg_workers && sp < wait_spin) {
            _mm_pause();
            ++sp;
        }
        if (completed_workers_.Count() < rec_bg_workers) {
            completed_workers_.Wait(rec_bg_workers);
        }
    }
    record_pool_guard.Release();
    join_trace.Finish();

    if (!occ_copied_at_mid_rb) {
        if (total_occ_qslots_ > 0u) {
            if (ctx_->GetQueryPoolResults != nullptr && occ_query_pool_ != VK_NULL_HANDLE) {
                FinalizeOccQuerySlots();
                slot_occ_direct_pool_[cur_slot_] = true;
            } else {
                (void)EmitOccQueryResultsCopy();
            }
        }
    }

    ssbo_hash_meta_[cur_slot_].clear();
    ssbo_hash_job_count_[cur_slot_] = 0u;
    if (ssbo_hash_pipe_ != VK_NULL_HANDLE && ssbo_hash_buf_.MappedBase() != nullptr &&
        ssbo_hash_buf_.GpuBase() != 0ull && !pending_ssbo_readback_[cur_slot_].empty()) {
        const auto& rb_list = pending_ssbo_readback_[cur_slot_];
        uint64_t total_rb_words = 0u;
        for (const uint32_t idx : rb_list) {
            if (idx >= ssbo_entries_.size()) continue;
            const auto& se = ssbo_entries_[idx];
            if (!se.gpu_written || se.host_va[0] == 0) continue;
            if (se.UsesLargeShadow()) {
                if (se.large_shadow) {
                    const uint32_t total_pages = (se.size + kLargeSsboPageBytes - 1u) >> kLargeSsboPageShift;
                    if (!se.cpu_no_access && total_pages > 0u && total_pages <= kMaxFullHashLargePages &&
                        !se.large_shadow->page_gpu_hashes.empty()) {
                        total_rb_words += static_cast<uint64_t>(total_pages) * kLargeSsboPageWords;
                    } else {
                        total_rb_words += se.large_shadow->pages.size() * static_cast<size_t>(kLargeSsboPageWords);
                    }
                }
                continue;
            }
            if (se.shadow_words.empty()) continue;
            total_rb_words += se.shadow_words.size();
        }
        if (force_ssbo_block_hash_ || total_rb_words >= kSsboHashMinWords) {
            const size_t slot_byte_off = static_cast<size_t>(cur_slot_) * kSsboHashSlotBytes;
            auto* jobs = reinterpret_cast<SsboHashJob*>(ssbo_hash_buf_.MappedBase() + slot_byte_off + kSsboHashJobsBase);
            auto& meta = ssbo_hash_meta_[cur_slot_];
            meta.reserve(rb_list.size());
            uint32_t job_cursor = 0u;
            const uint64_t pool_va = ssbo_pool_.GpuBase();
            for (const uint32_t idx : rb_list) {
                if (idx >= ssbo_entries_.size()) {
                    meta.push_back({idx, 0u, 0u, 0u, 0u});
                    continue;
                }
                const auto& se = ssbo_entries_[idx];
                if (!se.gpu_written || se.host_va[0] == 0) {
                    meta.push_back({idx, se.host_off[0], 0u, 0u, 0u});
                    continue;
                }
                const uint32_t cur_hf = static_cast<uint32_t>(gpu_submit_seq_ + 1ull);
                const bool hash_lazy_pg =
                    !flush_deferred_gpu_only_ &&
                    !(se.last_gpu_write_frame != 0u && se.last_gpu_write_frame + 60u < cur_hf) &&
                    IsLazyGpuOnlyPageSkipEligible(LazyGpuOnlyState{
                        .read_watcher_active = HasActiveReadWatcher(),
                        .allow_passive_ovl = passive_overlap_active_,
                        .capture_active = capture_reads_ != nullptr,
                        .sync_mode = frame_hot_cfg_.sync_mode,
                        .readback_preempt = frame_hot_cfg_.readback_preempt,
                        .gpu_written = se.gpu_written,
                        .host_va0 = se.host_va[0],
                        .cpu_no_access = se.cpu_no_access,
                        .last_eff_vis_cpu_visible = se.last_eff_vis_cpu_visible,
                        .feedback_osc_locked = se.feedback_osc_locked,
                        .cpu_read_tier = se.cpu_read_tier,
                        .tex_alias_sync = se.tex_alias_sync,
                        .last_dma_copy_rb_frame = se.last_dma_copy_rb_frame,
                        .size = se.size,
                        .gw_drain_count = se.gw_drain_count,
                        .last_cpu_write_frame = 0u,
                        .cur_frame = cur_hf,
                    });
                if (se.UsesLargeShadow()) {
                    const uint32_t total_pages = (se.size + kLargeSsboPageBytes - 1u) >> kLargeSsboPageShift;
                    const bool can_full_hash =
                        se.large_shadow && !se.cpu_no_access &&
                        total_pages > 0u && total_pages <= kMaxFullHashLargePages &&
                        !se.large_shadow->page_gpu_hashes.empty() &&
                        job_cursor + total_pages <= kMaxSsboHashBlocks;
                    if (can_full_hash) {
                        const uint32_t first_job = job_cursor;
                        const uint64_t base_va = pool_va + se.host_off[0];
                        const uint32_t total_w = se.size / 4u;
                        for (uint32_t p = 0u; p < total_pages; ++p) {
                            const uint32_t woff = p << kSsboHashBlockShift;
                            const bool skip_blk = hash_lazy_pg && !se.IsPage16kRecentlyCpuDirty(p >> 2u, cur_hf);
                            const uint32_t wcnt = (!skip_blk && total_w > woff)
                                                      ? ((total_w - woff < kSsboHashBlockWords) ? (total_w - woff) : kSsboHashBlockWords)
                                                      : 0u;
                            jobs[job_cursor++] = {base_va + static_cast<uint64_t>(woff) * 4ull, wcnt, 0u};
                        }
                        meta.push_back({idx, se.host_off[0], first_job, total_pages, UINT32_MAX - 1u});
                        continue;
                    }
                    const uint32_t npages = se.large_shadow ? static_cast<uint32_t>(se.large_shadow->pages.size()) : 0u;
                    if (npages == 0u || job_cursor + npages > kMaxSsboHashBlocks) {
                        meta.push_back({idx, se.host_off[0], 0u, 0u, UINT32_MAX});
                        continue;
                    }
                    const uint32_t first_job = job_cursor;
                    const uint64_t base_va = pool_va + se.host_off[0];
                    for (uint32_t pi = 0u; pi < npages; ++pi) {
                        const auto* pg = se.large_shadow->pages[pi].get();
                        const uint32_t woff = pg ? (pg->page_idx << kSsboHashBlockShift) : 0u;
                        const bool skip_blk = pg && hash_lazy_pg && !se.IsPage16kRecentlyCpuDirty(pg->page_idx >> 2u, cur_hf);
                        const uint32_t wcnt = (pg && !skip_blk) ? pg->word_count : 0u;
                        jobs[job_cursor++] = {base_va + static_cast<uint64_t>(woff) * 4ull, wcnt, 0u};
                    }
                    meta.push_back({idx, se.host_off[0], first_job, npages, UINT32_MAX});
                    continue;
                }
                const uint32_t nw = static_cast<uint32_t>(se.shadow_words.size());
                if (nw == 0u) {
                    meta.push_back({idx, se.host_off[0], 0u, 0u, 0u});
                    continue;
                }
                if (!force_ssbo_block_hash_ && nw <= frame_hot_cfg_.readback_hash_min_kib * 256u) {
                    meta.push_back({idx, se.host_off[0], UINT32_MAX, 0u, nw});
                    continue;
                }
                const uint32_t nb = (nw + kSsboHashBlockWords - 1u) >> kSsboHashBlockShift;
                if (job_cursor + nb > kMaxSsboHashBlocks) {
                    meta.push_back({idx, se.host_off[0], 0u, 0u, nw});
                    continue;
                }
                const uint32_t first_job = job_cursor;
                const uint64_t base_va = pool_va + se.host_off[0];
                for (uint32_t b = 0u; b < nb; ++b) {
                    const uint32_t woff = b << kSsboHashBlockShift;
                    const bool skip_blk = hash_lazy_pg && !se.IsPage16kRecentlyCpuDirty(b >> 2u, cur_hf);
                    const uint32_t wcnt = skip_blk ? 0u : ((nw - woff < kSsboHashBlockWords) ? (nw - woff) : kSsboHashBlockWords);
                    jobs[job_cursor++] = {base_va + static_cast<uint64_t>(woff) * 4ull, wcnt, 0u};
                }
                meta.push_back({idx, se.host_off[0], first_job, nb, nw});
            }
            if (job_cursor > 0u) {
                VkMemoryBarrier pre_hmb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                                        VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                                        VK_ACCESS_SHADER_READ_BIT};
                ctx_->CmdPipelineBarrier(primary_cb_,
                                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT |
                                             VK_PIPELINE_STAGE_TRANSFER_BIT,
                                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &pre_hmb, 0, nullptr, 0, nullptr);
                ctx_->CmdBindPipeline(primary_cb_, VK_PIPELINE_BIND_POINT_COMPUTE, ssbo_hash_pipe_);
                SsboHashPushConsts hpc{};
                hpc.jobs_va = ssbo_hash_buf_.GpuBase() + slot_byte_off + kSsboHashJobsBase;
                hpc.out_va = ssbo_hash_buf_.GpuBase() + slot_byte_off + kSsboHashOutBase;
                hpc.job_count = job_cursor;
                hpc.pad0 = 0u;
                ctx_->CmdPushConstants(primary_cb_, ssbo_hash_layout_, VK_SHADER_STAGE_COMPUTE_BIT,
                                       0u, sizeof(SsboHashPushConsts), &hpc);
                ctx_->CmdDispatch(primary_cb_, job_cursor, 1u, 1u);
                VkMemoryBarrier post_hmb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                                         VK_ACCESS_SHADER_WRITE_BIT,
                                         VK_ACCESS_HOST_READ_BIT};
                ctx_->CmdPipelineBarrier(primary_cb_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                         VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &post_hmb, 0, nullptr, 0, nullptr);
                ssbo_hash_job_count_[cur_slot_] = job_cursor;
            } else {
                meta.clear();
            }
        }
    }

#ifndef MARIACHII_PUBLIC_BUILD
    if (sim_frame_has_gpu_work) {
        if (sim_total_copies_planned > 0u) {
            const uint32_t sim_post_copies = (sim_total_copies_planned > sim_pre_copies_emitted)
                                                 ? (sim_total_copies_planned - sim_pre_copies_emitted)
                                                 : 0u;
            RecordSimGpuBallastRemainder(primary_cb_, cur_slot_, sim_gpu_scale_pct,
                                         sim_total_copies_planned, sim_post_copies);
        } else {
            RecordSimGpuBallast(primary_cb_, cur_slot_, sim_gpu_scale_pct);
        }
    } else {
        slot_sim_gpu_copies_[cur_slot_] = 0u;
        slot_sim_gpu_pre_copies_[cur_slot_] = 0u;
        slot_sim_gpu_post_copies_[cur_slot_] = 0u;
        slot_sim_gpu_cut_ts_written_[cur_slot_] = false;
        slot_sim_gpu_scale_pct_[cur_slot_] = 100u;
    }
#endif

    // One terminal checkpoint covers all guest passes, compute, DMA copies,
    // queries and the hash dispatch. Only host presentation follows this point.
    // The slot fence continues to own the entire submission and its storage.
    if (frame_hot_cfg_.readback_event && !sync_wait &&
        guest_writes_event_[cur_slot_] != VK_NULL_HANDLE &&
        (HasPendingSsboReadbacks(cur_slot_) || HasPendingOccQueries(cur_slot_) ||
         HasPendingCopyReadbacks(cur_slot_)) &&
        ctx_->ResetEvent(ctx_->device, guest_writes_event_[cur_slot_]) == VK_SUCCESS) {
        const VkMemoryBarrier host_barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                                           VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                                           VK_ACCESS_HOST_READ_BIT};
        ctx_->CmdPipelineBarrier(primary_cb_, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                 VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &host_barrier, 0, nullptr, 0, nullptr);
        ctx_->CmdSetEvent(primary_cb_, guest_writes_event_[cur_slot_], VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
        guest_writes_armed_[cur_slot_] = true;
    }

    FrameSubmitState submit_state{
        passes, draws, present_out, present_wsi, draw_res, computes, gpu_copies, inline_copy_data,
        out, num_passes, s_shot_seq, shot_request, live_shot_scale, live_pass_dump,
        live_pass_draws, live_cs_info_va, live_pass_image_va, pass_image_hdr, do_gpu_prof,
        gpu_prof_spans, gpu_prof_next_q, do_full_scan, pass_dump_delivered, do_file_shot,
        menu_step, offscreen_present, use_wsi, blit_wsi_early, swap_idx, &layout_snap,
        t0, rec_bg_workers, frame_seq, primary_begin_ns, mid_cpu_rb_emitted,
        occ_copied_at_mid_rb, target_image, target_view, do_pixel_verify, t_wjoin,
        blit_wsi, gpu_copies_exec_frame, deferred_dma_copy_rbs, full_scans, pass_crops,
        desc_slot_off_c, dyn_desc_cursor, cs_bars_emitted, cs_bars_total, cs_bars_tracked,
        pass_probes, sync_wait, early_swap_slot, early_swap_vol_slot,
    };
    return FinalizeAndSubmitFrame(submit_state);
}

} // namespace mariachii::gpu
