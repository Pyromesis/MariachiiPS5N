// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "gpu/parallel_recorder_resolve_internal.h"
#include "shader/descriptor_plan.h"
#include "gpu/attachment_plan.h"
#include "gpu/depth_reservation.h"
#include "gpu/geometry_plan.h"
#include "platform/memory_account.h"
#include "kernel/deadline_sched.h"
#include "kernel/sync_trace.h"
#include "platform/hot_config.h"
#include "platform/hot_loader.h"
#include "platform/ps5/log.h"

#include <algorithm>
#include <cstring>
#include <numeric>
#include <span>
#include <time.h>

namespace mariachii::gpu {

std::atomic<const TicTscSnapView*> g_active_tic_tsc_snaps{nullptr};

namespace resolve_internal {
BatchTransferScratch g_bt_scratch{};
std::mutex g_bda_tbl_mtx;
BdaTableCacheEntry g_bda_tbl_cache[kMaxBdaTableCache]{};
uint32_t g_bda_tbl_cache_cnt = 0u;

void StoreBdaTableCache(const ParallelRecorder* self, uint64_t tbl_gva, uint64_t hint,
                        uint64_t shva, uint32_t ssz, uint32_t frame) {
    std::lock_guard<std::mutex> lk(g_bda_tbl_mtx);
    if (g_bda_tbl_cache_cnt > 0u && g_bda_tbl_cache[0].frame != frame) {
        g_bda_tbl_cache_cnt = 0u;
    }
    if (g_bda_tbl_cache_cnt < kMaxBdaTableCache) {
        g_bda_tbl_cache[g_bda_tbl_cache_cnt++] = {self, tbl_gva, hint, shva, ssz, frame};
    }
}
} // namespace resolve_internal

using namespace resolve_internal;


bool LookupBdaBufferTable(const ParallelRecorder* self, uint64_t tbl_gva, uint32_t frame,
                          uint64_t* out_shadow_hva, uint32_t* out_shadow_sz) {
    if (out_shadow_hva) *out_shadow_hva = 0ull;
    if (out_shadow_sz) *out_shadow_sz = 0u;
    if (!self || tbl_gva < 0x100000ull) return false;
    std::lock_guard<std::mutex> lk(g_bda_tbl_mtx);
    for (uint32_t i = 0u; i < g_bda_tbl_cache_cnt; ++i) {
        const auto& e = g_bda_tbl_cache[i];
        if (e.self == self && e.tbl_gva == tbl_gva && e.frame == frame && e.shadow_hva != 0ull) {
            if (out_shadow_hva) *out_shadow_hva = e.shadow_hva;
            if (out_shadow_sz) *out_shadow_sz = e.shadow_sz;
            return true;
        }
    }
    return false;
}

namespace {

static inline uint64_t MinDepthArrayLayerStride(uint32_t w, uint32_t h, VkFormat fmt) {
    const uint64_t bpp = (fmt == VK_FORMAT_D16_UNORM) ? 2ull : 4ull;
    return std::max<uint64_t>(0x100000ull, (static_cast<uint64_t>(w) * h * bpp) / 2ull);
}

static inline uint32_t MaxUsedDepthLayer(uint8_t mask) {
    uint32_t max_lyr = 0u;
    for (uint32_t i = 0u; i < 8u; ++i) {
        if ((mask & (1u << i)) != 0u) max_lyr = i;
    }
    return max_lyr;
}

static inline uint8_t RescaleDepthLayerMask(uint8_t mask, uint64_t scale) {
    if (scale <= 1ull) return mask;
    uint8_t out = 0u;
    for (uint32_t i = 0u; i < 8u; ++i) {
        if ((mask & (1u << i)) != 0u) {
            const uint64_t ni = static_cast<uint64_t>(i) * scale;
            if (ni < 8ull) out |= static_cast<uint8_t>(1u << ni);
        }
    }
    return out;
}

static inline bool TryRefineDepthLayerStride(uint64_t cur_stride, uint64_t diff,
                                             uint64_t min_stride, uint32_t base_layer,
                                             uint32_t max_existing_layer, uint64_t& out_stride) {
    if (diff < min_stride || diff > 64ull * 1024 * 1024) return false;
    if (cur_stride == 0ull) {
        if (diff > 32ull * 1024 * 1024) return false;
        out_stride = diff;
        return true;
    }
    if ((diff % cur_stride) == 0ull) {
        if ((diff / cur_stride) + base_layer >= 8ull) return false;
        out_stride = cur_stride;
        return true;
    }
    const uint64_t g = std::gcd(cur_stride, diff);
    if (g < min_stride || g > 32ull * 1024 * 1024) return false;
    const uint64_t scale = cur_stride / g;
    if (static_cast<uint64_t>(max_existing_layer) * scale >= 8ull) return false;
    if ((diff / g) + base_layer >= 8ull) return false;
    out_stride = g;
    return true;
}
} // namespace

bool ParallelRecorder::HasRenderedSurface(uint64_t va) const {
    if (va == 0) return false;
    for (uint32_t s = 0; s < rt_pool_active_; ++s) {
        const auto& surface = rt_pool_[s];
        if (surface.rt_va == va && surface.image != VK_NULL_HANDLE &&
            surface.layout != VK_IMAGE_LAYOUT_UNDEFINED) return true;
    }
    for (uint32_t s = 0; s < vol_pool_active_; ++s) {
        const auto& v = vol_pool_[s];
        if (v.gpu_va == va && v.image != VK_NULL_HANDLE &&
            v.layout != VK_IMAGE_LAYOUT_UNDEFINED && v.last_write_frame != 0ull) return true;
    }
    return false;
}

bool ParallelRecorder::CollectReadOnlyTics(uint64_t addr, uint64_t bytes) {
    if (!addr || !bytes || bytes > (4u << 20)) return false;
    const uint32_t size = static_cast<uint32_t>(bytes);
    if (bindless_demand_.AlreadyScanned(addr, size)) return true;
    const uint64_t ubo_base = ubo_ring_.GpuBase();
    if (ubo_ring_.MappedBase() != nullptr && addr >= ubo_base &&
        addr - ubo_base <= ubo_ring_.Capacity() &&
        bytes <= ubo_ring_.Capacity() - (addr - ubo_base)) {
        // Ephemeral RO SSBOs placed in ubo_ring_ are already proven disjoint from GPU-written
        // SSBOs and copy destinations at resolve time.
        bindless_demand_.Include(ubo_ring_.MappedBase() + (addr - ubo_base), size);
        bindless_demand_.MarkScanned(addr, size);
        return true;
    }
    const uint64_t base = ssbo_pool_.GpuBase();
    if (addr < base || addr - base > ssbo_pool_.Capacity() ||
        bytes > ssbo_pool_.Capacity() - (addr - base) || !ssbo_pool_.MappedBase()) return false;
    // Inspect the exact published copy, after relocation. A pending upload,
    // GPU alias, copy destination, or non-persistent allocation is not a proof.
    for (const auto& e : ssbo_entries_) {
        if (!e.guest_va || e.gpu_written || e.cpu_no_access || size > e.size) continue;
        for (auto start : e.host_va) {
            if (!start || addr < start || addr - start > e.size - size) continue;
            const auto guest = e.guest_va + (addr - start);
            if (OverlapsGpuCopyDstFast(guest, size) || OverlapsAllGwRanges(guest, size)) return false;
            bindless_demand_.Include(ssbo_pool_.MappedBase() + (addr - base), size);
            bindless_demand_.MarkScanned(addr, size);
            return true;
        }
    }
    return false;
}

void ParallelRecorder::ResolveDrawTextures(const uint8_t* fastmem_base,
                                           std::vector<PassBatch>& passes,
                                           const std::vector<DrawPacket>& draws,
                                           std::vector<DrawResources>& draw_res,
                                           uint64_t (*translate_va)(uint64_t gpu_va, void* user),
                                           void* user,
                                           std::vector<ComputeDispatchPacket>* computes,
                                           TranslateSpanFn translate_span,
                                           TranslateSpanWorkerFn translate_span_ts,
                                           GuestSnapDoneFn on_guest_snap_done,
                                           const std::vector<GpuCopyPacket>* gpu_copies,
                                           const std::vector<std::pair<uint64_t, uint64_t>>* dma_invals,
                                           void (*publish_geometry)(void*),
                                           ConstantPlan* constants,
                                           GuestSnapDoneFn on_post_snap_drain,
                                           GuestSnapDoneFn on_post_drain_ready,
                                           const std::vector<OcclusionQueryOp>* occ_queries) {
    if (!initialized_ || !fastmem_base || !translate_va) return;
    g_bt_scratch.Clear();
    struct ScopedSpanTs {
        TranslateSpanWorkerFn* slot;
        TranslateSpanWorkerFn prev;
        ScopedSpanTs(TranslateSpanWorkerFn* s, TranslateSpanWorkerFn v) : slot(s), prev(*s) { *slot = v; }
        ~ScopedSpanTs() { *slot = prev; }
    } scoped_span_ts(&cur_frame_translate_span_ts_, translate_span_ts);
    storage_timing_ = {};
    deferred_ubo_trim_pending_ = false;
    slot_has_gw_dma_rb_[cur_slot_] = false;
    slot_dirty_ring_idx_[cur_slot_].store(
        use_dirty_ring_ ? (cur_dirty_ring_idx_.load(std::memory_order_relaxed) & 3u) : UINT32_MAX,
        std::memory_order_release);
    BeginDirtyPageSnapshot();
    const bool prof_tex = dbg_state_ && (dbg_state_->flag_profile_once.load(std::memory_order_acquire) == 2u);
    const uint64_t t_tex0 = TexProfNowNs();
    const size_t n = draws.size() < draw_res.size() ? draws.size() : draw_res.size();
    const uint64_t cur_rt_frame = gpu_submit_seq_ + 1ull;
    const uint32_t cur_frame32 = static_cast<uint32_t>(cur_rt_frame);
    pending_cb_splices_.clear();
    pending_cb_splice_pieces_.clear();
    draw_bindless_table_bases_.assign(n * 2u, 0ull);
    auto translate_valid_cva = [&](uint64_t gva) -> uint64_t {
        if (gva < 0x100000ull) return 0ull;
        const uint64_t cva = translate_va(gva, user);
        return (cva >= 0x100000ull && cva < 0x4000000000ull) ? cva : 0ull;
    };
    BuildGpuCopyDstRanges(gpu_copies, cur_rt_frame);
    gpu_copy_src_cva_.clear();
    gpu_copy_dst_cva_.clear();
    if (gpu_copies != nullptr && !gpu_copies->empty()) {
        gpu_copy_src_cva_.resize(gpu_copies->size(), 0ull);
        gpu_copy_dst_cva_.resize(gpu_copies->size(), 0ull);
        for (size_t gi = 0u; gi < gpu_copies->size(); ++gi) {
            const auto& gp = (*gpu_copies)[gi];
            if (gp.kind == GpuCopyKind::InlineBufferWrite || gp.kind == GpuCopyKind::DmaBufferClear) continue;
            if (gp.src_va >= 0x100000ull) gpu_copy_src_cva_[gi] = translate_valid_cva(gp.src_va);
            if (gp.dst_va >= 0x100000ull) gpu_copy_dst_cva_[gi] = translate_valid_cva(gp.dst_va);
        }
    }
    auto calc_depth_shape = [](const PassBatch& p, uint32_t& zw, uint32_t& zh, VkFormat& want_dfmt) {
        zw = p.zeta_width >= 16u ? p.zeta_width : p.width;
        zh = p.zeta_height >= 16u ? p.zeta_height : p.height;
        if (zw < 16u) zw = kDefaultRtDimW;
        if (zh < 16u) zh = kDefaultRtDimH;
        if (zw > kMaxRtDimW) zw = kMaxRtDimW;
        if (zh > kMaxRtDimH) zh = kMaxRtDimH;
        want_dfmt = (p.zeta_fmt == 0x13u) ? VK_FORMAT_D16_UNORM : VK_FORMAT_D32_SFLOAT_S8_UINT;
    };
    // A single oversized atlas can need more aligned runs than all of the
    // ordinary attachments together. Acquire its real VkMemoryRequirements
    // before smaller allocations fragment the pool. Ambiguous array/mip
    // identities are still decided by the normal depth plan below.
    DepthReservation depth_reservation(*ctx_);
    const PassBatch* largest_depth = nullptr;
    uint64_t largest_depth_bytes = kRtArenaBytes;
    for (const auto& p : passes) {
        if (!p.zeta_va || p.zeta_layer || p.zeta_layers > 1 || p.zeta_mip ||
            (!p.rt_is_volume && p.rt_depth > 1) ||
            p.zeta_width < 16 || p.zeta_width != p.zeta_height ||
            p.zeta_width > ctx_->max_image_dim_2d || p.zeta_width > kMaxRtDimW ||
            p.zeta_height > kMaxRtDimH) continue;
        uint32_t w, h;
        VkFormat fmt;
        calc_depth_shape(p, w, h, fmt);
        const uint64_t bytes = uint64_t{w} * h * (fmt == VK_FORMAT_D16_UNORM ? 2u : 8u);
        if (bytes > largest_depth_bytes) {
            largest_depth_bytes = bytes;
            largest_depth = &p;
        }
    }
    if (largest_depth) {
        const auto& p = *largest_depth;
        uint32_t w, h;
        VkFormat fmt;
        calc_depth_shape(p, w, h, fmt);
        bool existing = false;
        for (uint32_t s = 0; s < depth_pool_active_ && !existing; ++s) {
            const auto& dl = depth_pool_[s];
            existing = dl.image && (dl.zeta_va == p.zeta_va ||
                (dl.layer_stride && p.zeta_va >= dl.zeta_va &&
                 (p.zeta_va - dl.zeta_va) / dl.layer_stride < dl.layers));
        }
        for (const auto& rd : retired_depths_) {
            if (rd.image && rd.mem && rd.vk_fmt == fmt && rd.width == w && rd.height == h &&
                rd.layers == 1 && rd.mip_levels == 1 && rd.retire_frame + 3u <= cur_rt_frame) {
                existing = true;
                break;
            }
        }
        if (!existing) {
            depth_reservation.Prepare(p.zeta_va, w, h, 1, fmt, kRtArenaBytes,
                                      [&] { return ReapCompletedSparse(false); });
        }
    }
    // Three disjoint writers until the gather barrier: compact geometry on
    // the front-end helper, per-draw UBO/SSBO workers on CCX-1, and render
    // targets / compute dispatch resolution on this thread.
    const bool constants_ready = publish_geometry && translate_span_ts && n >= 64u;
    const bool has_computes = (computes != nullptr && !computes->empty());
    const bool overlap_const_with_compute = constants_ready && has_computes;
    ssbo_copy_bytes_ = 0;
    ssbo_skip_bytes_ = 0;
    pending_bc_copies_.clear();
    pending_rt_crop_copies_.clear();
    ClearStagedSsboDeltas();
    for (uint32_t w = 0u; w < kMaxWorkers; ++w) worker_written_gw_[w].clear();
    ReapRetiredSsboSlices(cur_frame32);
    ssbo_pool_.SetCurrentFrame(cur_rt_frame);
    desc_buf_.SetCurrentFrame(cur_rt_frame);
    ubo_ring_.SetCurrentFrame(cur_rt_frame);
    vtx_ring_.SetCurrentFrame(cur_rt_frame);
    mesh_arena_.SetCurrentFrame(cur_rt_frame);
    tex_cache_.BeginStagingSubmit(cur_rt_frame);
    // Overflow-only SSBO guard stays pre-resolve; periodic idle trims & cold evictions run post-wake
    // after on_guest_snap_done so they never block Guest CPU inside PresentClientBuffer!
    if (ssbo_alloc_.UsedBytes() > (ssbo_pool_.Capacity() * 7u) / 8u ||
        (ssbo_entries_.size() - free_ssbo_entry_slots_.size()) * 2u >= kSsboCacheBuckets - 256u) {
        EvictColdRoSsbos(cur_frame32, 64u * 1024u * 1024u);
    }
    ssbo_refresh_indices_.clear();
    large_ssbo_count_ = 0;
    if (overlap_const_with_compute) {
        size_t rw = 0;
        for (size_t k = 0; k < ro_ssbo_indices_.size(); ++k) {
            const uint32_t i = ro_ssbo_indices_[k];
            if (i >= ssbo_entries_.size() || ssbo_entries_[i].gpu_written) continue;
            auto& e = ssbo_entries_[i];
            if (e.last_used_frame + 30u < cur_frame32) {
                e.in_active_ro = false;
                continue;
            }
            ro_ssbo_indices_[rw++] = i;
            if (e.last_checked_frame != cur_frame32 && e.last_used_frame + 15u >= cur_frame32) {
                if (e.size >= 262144u && large_ssbo_count_ < kMaxLargeSsbos) {
                    large_ssbo_changed_[large_ssbo_count_].store(0, std::memory_order_relaxed);
                    large_ssbo_indices_[large_ssbo_count_++] = i;
                } else {
                    ssbo_refresh_indices_.push_back(i);
                }
            }
        }
        ro_ssbo_indices_.resize(rw);
        BeginBgSsboRefresh(fastmem_base, translate_span_ts, user, cur_frame32, &draws, &draw_res, constants);
    } else if (constants_ready) {
        job_constant_plan_ = constants;
        BeginConstantSnapshot(draws, draw_res, fastmem_base, translate_span_ts, user);
    }
    draw_bound_off_.resize(n);
    draw_bound_cnt_.resize(n);
    {
        uint32_t total_bound_slots = 0;
        uint32_t last_pid_b = 0;
        uint16_t last_nb = 0;
        for (size_t di = 0; di < n; ++di) {
            const uint32_t pid = draws[di].pipeline_id;
            uint16_t nb = 0;
            if (pid != 0u) {
                if (pid == last_pid_b) {
                    nb = last_nb;
                } else {
                    const auto* cp_b = pipe_cache_.FindById(pid);
                    const uint16_t base_nb = cp_b ? static_cast<uint16_t>(cp_b->bindings.size() < kMaxShaderBindings
                                                                              ? cp_b->bindings.size()
                                                                              : kMaxShaderBindings)
                                                  : 0u;
                    nb = cp_b ? static_cast<uint16_t>(base_nb + cp_b->extra_array_slot_count) : 0u;
                    last_pid_b = pid;
                    last_nb = nb;
                }
            }
            draw_bound_off_[di] = total_bound_slots;
            draw_bound_cnt_[di] = nb;
            total_bound_slots += nb;
        }
        if (draw_bound_arena_.size() < total_bound_slots) {
            draw_bound_arena_.resize(total_bound_slots);
        }
    }
    bool cb_open = false;
    auto ensure_cb = [&]() {
        if (cb_open) return;
        ctx_->BeginOneShot(upload_pool_, upload_cb_);
        cb_open = true;
    };
    last_any_matched_rt_ = false;
    tex_cache_.ResetStagingForSlot(cur_slot_);

    // Assign each distinct offscreen RT VA in this frame to its own slot in rt_pool_[0..kMaxRtSlots-2]
    // Slot (kMaxRtSlots - 1) is reserved as an overflow scratch RT so offscreen passes NEVER clobber swapchain!
    const uint64_t prev_swapchain_rt_va = swapchain_rt_va_;
    swapchain_rt_va_ = 0;
    if (present_rt_va_ != 0) {
        for (int i = static_cast<int>(passes.size()) - 1; i >= 0; --i) {
            if (passes[i].rt_va == present_rt_va_ || passes[i].rt_vas[0] == present_rt_va_) {
                swapchain_rt_va_ = present_rt_va_;
                break;
            }
        }
        if (swapchain_rt_va_ == 0 && HasRenderedSurface(present_rt_va_))
            swapchain_rt_va_ = present_rt_va_;
        static uint64_t s_last_pres_va_log = 0;
        if (swapchain_rt_va_ != 0 && s_last_pres_va_log == 0) {
            s_last_pres_va_log = swapchain_rt_va_;
            platform::Log("gpu_rec: F9 exact present surface VA=0x%llx",
                          static_cast<unsigned long long>(swapchain_rt_va_));
        }
    }
    const bool has_present_target = BlitsPresent() || (ctx_ != nullptr && ctx_->has_swapchain);
    if (swapchain_rt_va_ == 0 && has_present_target) {
        for (int i = static_cast<int>(passes.size()) - 1; i >= 0; --i) {
            if (passes[i].draw_count > 0 && (passes[i].width >= 1280u || passes[i].height >= 720u) &&
                passes[i].rt_va != 0) {
                swapchain_rt_va_ = passes[i].rt_va;
                break;
            }
        }
    }
    if (swapchain_rt_va_ == 0 && has_present_target) {
        if (prev_swapchain_rt_va != 0) swapchain_rt_va_ = prev_swapchain_rt_va;
        else if (!passes.empty()) swapchain_rt_va_ = passes.back().rt_va;
    }
    // Clear used_this_frame every frame before RT pass allocation; deferred RT/depth/vol
    // reaping and stale-slot retirement run AFTER on_guest_snap_done so they never block Guest CPU!
    for (uint32_t s = 0u; s < rt_pool_active_; ++s) {
        rt_pool_[s].used_this_frame = false;
        rt_pool_[s].first_use = {};
    }
    const uint64_t t_rt_reap = prof_tex ? TexProfNowNs() : 0ull;

    // Pre-allocate vol_pool_ slots for:
    //  (a) Generalized Tegra Block-Linear 3D RTs rendered via MRT-N or sequential slices (e.g. 8x8x8 B10G11R11
    //      menu LUTs, 256x32x16 RGBA16F Bruneton atmosphere LUTs, 32x32x32 RGBA16F color-grading LUTs)
    //  (b) Layered 3D / 2D-Array / Cubemap RTs (rt_depth >= 2)
    auto vk_fmt_bpp = [](VkFormat f) -> uint32_t {
        switch (f) {
        case VK_FORMAT_R32G32B32A32_SFLOAT:
        case VK_FORMAT_R32G32B32A32_UINT:
        case VK_FORMAT_R32G32B32A32_SINT:
            return 16u;
        case VK_FORMAT_R16G16B16A16_SFLOAT:
        case VK_FORMAT_R16G16B16A16_UNORM:
        case VK_FORMAT_R16G16B16A16_SNORM:
        case VK_FORMAT_R16G16B16A16_UINT:
        case VK_FORMAT_R16G16B16A16_SINT:
        case VK_FORMAT_R32G32_SFLOAT:
        case VK_FORMAT_R32G32_UINT:
            return 8u;
        case VK_FORMAT_R16_SFLOAT:
        case VK_FORMAT_R16_UNORM:
        case VK_FORMAT_R8G8_UNORM:
            return 2u;
        case VK_FORMAT_R8_UNORM:
            return 1u;
        default:
            return 4u;
        }
    };
    auto logical_rt_dims = [&](const PassBatch& pb, uint32_t bpp, uint32_t* out_w, uint32_t* out_h) {
        uint32_t lw = pb.width;
        uint32_t lh = pb.height;
        if (pb.draw_count > 0 && pb.first_draw < draw_res.size() && draw_res[pb.first_draw].State().has_viewport) {
            const auto& st0 = draw_res[pb.first_draw].State();
            const float fvw = (st0.vp_w < 0.0f) ? -st0.vp_w : st0.vp_w;
            const float fvh = (st0.vp_h < 0.0f) ? -st0.vp_h : st0.vp_h;
            const uint32_t vw = static_cast<uint32_t>(fvw + 0.5f);
            const uint32_t vh = static_cast<uint32_t>(fvh + 0.5f);
            const uint32_t gob_px = (bpp > 0u && bpp <= 64u) ? (64u / bpp) : 16u;
            const uint32_t align_px = (lh == 1u && bpp > 0u && bpp <= 256u) ? (256u / bpp) : gob_px;
            const uint32_t vw_gob = ((vw + align_px - 1u) / align_px) * align_px;
            const uint32_t vh_gob = ((vh + 7u) / 8u) * 8u;
            const bool origin_vp = (st0.vp_x <= 0.5f &&
                                    (st0.vp_y <= 0.5f || (st0.vp_h < 0.0f && st0.vp_y <= fvh + 0.5f)));
            if ((vw >= 4u || (vw >= 1u && origin_vp)) && vw < lw && lw <= vw_gob) lw = vw;
            if ((vh >= 4u || (vh >= 1u && origin_vp)) && vh < lh && lh <= vh_gob) lh = vh;
        }
        *out_w = lw;
        *out_h = lh;
    };
    for (size_t pi = 0; pi < passes.size(); ++pi) {
        const auto& p = passes[pi];
        if (p.rt_va == 0 || p.rt_va == swapchain_rt_va_ || p.width < 1u || p.height < 1u) continue;
        if (p.draw_count == 0 && !p.clear_on_load && p.rt_clear_mask == 0 && p.clear_rect_count == 0u) continue;
        // (a1) Generalized MRT-N (N=4 or 8) Tegra 3D Block-Linear slices: rt_vas[r] = base + r * dz
        if ((p.rt_count == 8u || p.rt_count == 4u) && p.width <= 512u && p.height <= 512u &&
            p.rt_vas[0] >= 0x100000ull && p.rt_vas[1] > p.rt_vas[0]) {
            const uint64_t base = p.rt_vas[0];
            const uint64_t dz = p.rt_vas[1] - base;
            bool linear_z = (dz >= 0x200ull && dz <= 0x4000ull && (dz & (dz - 1ull)) == 0ull);
            for (uint32_t r = 2u; linear_z && r < p.rt_count; ++r) {
                if (p.rt_vas[r] != base + static_cast<uint64_t>(r) * dz) linear_z = false;
            }
            if (linear_z) {
                const VkFormat fmt = ResolvePassRtFormat(p, 0u, false);
                const uint32_t bpp = vk_fmt_bpp(fmt);
                uint32_t lw = p.width, lh = p.height;
                logical_rt_dims(p, bpp, &lw, &lh);
                // Skip if base already belongs to an existing 3D vol_pool_ slot (e.g. pass 2/3/4 of a 16/32-slice LUT)
                bool already_vol = false;
                for (uint32_t vs = 0; vs < vol_pool_active_; ++vs) {
                    const auto& vl = vol_pool_[vs];
                    if (vl.tex_type == 2u && vl.width == lw && vl.height == lh &&
                        vl.layer_stride == dz && base >= vl.gpu_va &&
                        base < vl.gpu_va + ((vl.z_slab_stride > 0) ? (vl.z_slab_stride * ((vl.depth + (vl.z_block_depth ? vl.z_block_depth : 16u) - 1u) / (vl.z_block_depth ? vl.z_block_depth : 16u)))
                                                                   : (static_cast<uint64_t>(vl.depth) * dz))) {
                        already_vol = true;
                        break;
                    }
                }
                if (!already_vol) {
                    const uint32_t bh = static_cast<uint32_t>(dz >> 9);
                    const uint64_t gobs_x = (static_cast<uint64_t>(lw) * bpp + 63ull) / 64ull;
                    const uint64_t blocks_y = (static_cast<uint64_t>(lh) + 8ull * bh - 1ull) / (8ull * bh);
                    const uint64_t slab16 = gobs_x * blocks_y * 16ull * dz;
                    const uint64_t slab8 = gobs_x * blocks_y * 8ull * dz;
                    uint32_t max_z_end = p.rt_count;
                    bool multi_pass_16 = false;
                    for (size_t pj = pi + 1u; pj < passes.size() && pj <= pi + 12u; ++pj) {
                        const auto& q = passes[pj];
                        if (q.width != p.width || q.height != p.height || q.rt_count != p.rt_count) continue;
                        const uint64_t qva = q.rt_vas[0];
                        if (qva == base + slab16 + 12ull * dz) {
                            if (28u + p.rt_count > max_z_end) max_z_end = 28u + p.rt_count;
                            multi_pass_16 = true;
                        } else if (qva == base + slab16 + 8ull * dz) {
                            if (24u + p.rt_count > max_z_end) max_z_end = 24u + p.rt_count;
                            multi_pass_16 = true;
                        } else if (qva == base + slab16 + 4ull * dz) {
                            if (20u + p.rt_count > max_z_end) max_z_end = 20u + p.rt_count;
                            multi_pass_16 = true;
                        } else if (qva == base + slab16) {
                            if (16u + p.rt_count > max_z_end) max_z_end = 16u + p.rt_count;
                            multi_pass_16 = true;
                        } else if (qva == base + 12ull * dz) {
                            if (12u + p.rt_count > max_z_end) max_z_end = 12u + p.rt_count;
                            multi_pass_16 = true;
                        } else if (qva == base + 8ull * dz) {
                            if (8u + p.rt_count > max_z_end) max_z_end = 8u + p.rt_count;
                            multi_pass_16 = true;
                        } else if (p.rt_count == 4u && qva == base + 4ull * dz) {
                            if (8u > max_z_end) max_z_end = 8u;
                        }
                    }
                    const uint32_t depth = max_z_end;
                    const uint32_t bd = multi_pass_16 ? 16u : ((depth >= 8u) ? 8u : 4u);
                    const uint64_t slab = multi_pass_16 ? slab16 : slab8;
                    const int vs = FindOrAllocVolSlot(base, lw, lh, depth, 2u, fmt, 0, 1u, bd);
                    if (vs >= 0) {
                        vol_pool_[vs].layer_stride = dz;
                        vol_pool_[vs].z_block_depth = bd;
                        vol_pool_[vs].z_slab_stride = slab;
                    }
                }
                continue;
            }
        }
        // (a2) Sequential slice Tegra 3D Block-Linear passes (rt_count 1..8, e.g. 16 passes writing Rayleigh+Mie MRT-2 or single 3D LUT)
        if (p.rt_count >= 1u && p.rt_count <= 8u && p.width <= 512u && p.height <= 512u &&
            pi + 7u < passes.size() &&
            passes[pi + 1u].rt_count == p.rt_count && passes[pi + 1u].width == p.width &&
            passes[pi + 1u].height == p.height) {
            uint32_t max_run = 0u;
            for (uint32_t r = 0u; r < p.rt_count; ++r) {
                const uint64_t base = (r == 0u && p.rt_vas[0] == 0) ? p.rt_va : p.rt_vas[r];
                const uint64_t next_va = (r == 0u && passes[pi + 1u].rt_vas[0] == 0)
                                             ? passes[pi + 1u].rt_va
                                             : passes[pi + 1u].rt_vas[r];
                if (base < 0x100000ull || next_va <= base) continue;
                const uint64_t dz = next_va - base;
                if (dz < 0x200ull || dz > 0x4000ull || (dz & (dz - 1ull)) != 0ull) continue;
                uint32_t run = 1u;
                while (pi + run < passes.size() && run < 32u &&
                       passes[pi + run].rt_count == p.rt_count &&
                       passes[pi + run].width == p.width && passes[pi + run].height == p.height) {
                    const uint64_t rva_z = (r == 0u && passes[pi + run].rt_vas[0] == 0)
                                               ? passes[pi + run].rt_va
                                               : passes[pi + run].rt_vas[r];
                    if (rva_z != base + static_cast<uint64_t>(run) * dz) break;
                    ++run;
                }
                if (run == 8u || run == 16u || run == 32u) {
                    const VkFormat fmt = ResolvePassRtFormat(p, r, false);
                    const uint32_t bpp = vk_fmt_bpp(fmt);
                    uint32_t lw = p.width, lh = p.height;
                    logical_rt_dims(p, bpp, &lw, &lh);
                    const uint32_t bh = static_cast<uint32_t>(dz >> 9);
                    const uint64_t gobs_x = (static_cast<uint64_t>(lw) * bpp + 63ull) / 64ull;
                    const uint64_t blocks_y = (static_cast<uint64_t>(lh) + 8ull * bh - 1ull) / (8ull * bh);
                    const uint32_t bd = (run <= 8u) ? 8u : 16u;
                    const int vs = FindOrAllocVolSlot(base, lw, lh, run, 2u, fmt, 0, 1u, bd);
                    if (vs >= 0) {
                        vol_pool_[vs].layer_stride = dz;
                        vol_pool_[vs].z_block_depth = bd;
                        vol_pool_[vs].z_slab_stride = gobs_x * blocks_y * bd * dz;
                    }
                    if (run > max_run) max_run = run;
                }
            }
            if (max_run >= 8u) {
                pi += (max_run - 1u);
                continue;
            }
        }
        if (p.width == 128u && p.height == 128u && p.rt_count == 1u && p.rt_depth == 6u &&
            pi + 1u < passes.size() &&
            passes[pi + 1u].width == 128u && passes[pi + 1u].height == 128u &&
            passes[pi + 1u].rt_count == 1u && passes[pi + 1u].rt_depth == 6u &&
            passes[pi + 1u].rt_va == p.rt_va + 0x84000ull) {
            const int vs = FindOrAllocVolSlot(p.rt_va, 128u, 128u, 2u, 8u, ResolvePassRtFormat(p, 0u, false));
            if (vs >= 0) vol_pool_[vs].layer_stride = 0x16000ull;
            ++pi;
            continue;
        }
        auto va_in_existing_cube = [&](uint64_t va) -> bool {
            const auto t = FindVolumeTarget(va, p, 0);
            return t.slot >= 0 && (vol_pool_[t.slot].tex_type == 3u || vol_pool_[t.slot].tex_type == 8u);
        };
        auto va_in_existing_vol = [&](uint64_t va) -> bool {
            const auto t = FindVolumeTarget(va, p, 0);
            return t.slot >= 0 && (vol_pool_[t.slot].tex_type == 3u || vol_pool_[t.slot].tex_type == 8u ||
                                   vol_pool_[t.slot].tex_type == 5u);
        };
        auto retire_sub_cubes = [&](int parent_vs, uint64_t base_va, uint32_t parent_w, uint64_t stride) {
            if (stride == 0ull) return;
            const uint64_t cube_end = base_va + 6ull * stride;
            for (uint32_t ovs = 0u; ovs < vol_pool_active_; ++ovs) {
                if (static_cast<int>(ovs) == parent_vs) continue;
                const auto& ovl = vol_pool_[ovs];
                if (ovl.image != VK_NULL_HANDLE && ovl.gpu_va > base_va && ovl.gpu_va < cube_end &&
                    ovl.width < parent_w && (ovl.tex_type == 3u || ovl.tex_type == 8u)) {
                    RetireVolSlot(ovs, cur_rt_frame);
                }
            }
        };
        auto try_promote_parent_cube = [&](uint64_t sub_va, uint32_t sub_w, VkFormat pfmt,
                                           uint64_t sub_stride = 0ull) -> bool {
            if (sub_w > 256u) return false;
            const uint32_t pw = sub_w * 2u;
            const uint32_t pbpp = SurfaceFormatBpp(pfmt);
            const uint64_t mip0_b = ComputeBlockLinearSurfaceBytes(pw, pw, 1u, 1u, 1u, pbpp, 16u, 1u);
            if (mip0_b == 0ull || sub_va <= mip0_b) return false;
            const uint64_t parent_va = sub_va - mip0_b;
            uint32_t nm = 1u;
            for (uint32_t d = pw; d > 1u && nm < 8u; d >>= 1) ++nm;
            TegraMipLevelInfo tmi[16]{};
            size_t pstride_sz = 0u;
            ComputeTegraMipLayout(pw, pw, 1u, 1u, 1u, pbpp, 16u, 1u, 0u, nm, false, tmi, &pstride_sz);
            if (!pstride_sz || (p.rt_layer_stride && p.rt_layer_stride != pstride_sz)) return false;
            const uint64_t pstride = static_cast<uint64_t>(pstride_sz);
            // A true mip-1 child of a pw x pw parent cubemap has face spacing == parent's layer stride.
            // Packed smaller cubemaps reusing a scratch VA have sub_stride < pstride and MUST NOT
            // hallucinate a phantom parent at sub_va - mip0_b.
            if (sub_stride != 0ull && sub_stride != pstride) return false;
            const uint64_t pend = parent_va + 6ull * pstride;
            bool found_parent = false;
            VkFormat parent_fmt = pfmt;
            for (uint32_t rs = 1u; rs < rt_pool_active_; ++rs) {
                const auto& rts = rt_pool_[rs];
                if (rts.image == VK_NULL_HANDLE || rts.rt_va < parent_va || rts.rt_va >= pend) continue;
                if (rts.width != pw || rts.height != pw) continue;
                if (((rts.rt_va - parent_va) % pstride) != 0ull) continue;
                if (SurfaceFmtCompatible(rts.vk_fmt, rts.is_srgb, pfmt, 0u, false,
                                         rts.view_r32_uint != VK_NULL_HANDLE,
                                         rts.view_e5b9g9r9 != VK_NULL_HANDLE)) {
                    parent_fmt = rts.vk_fmt;
                    found_parent = true;
                    break;
                }
            }
            if (!found_parent) {
                for (const auto& q : passes) {
                    if (q.width != pw || q.height != pw ||
                        (q.rt_layer_stride && q.rt_layer_stride != pstride)) continue;
                    const uint64_t qva = (q.rt_vas[0] != 0) ? q.rt_vas[0] : q.rt_va;
                    if (qva < parent_va || qva >= pend || ((qva - parent_va) % pstride) != 0ull) continue;
                    if (FindVolumeTarget(qva, q, 0u).slot >= 0) continue;
                    const VkFormat qfmt = ResolvePassRtFormat(q, 0u, false);
                    if (SurfaceFmtCompatible(qfmt, false, pfmt, 0u, false, false, false)) {
                        parent_fmt = qfmt;
                        found_parent = true;
                        break;
                    }
                }
            }
            if (!found_parent) return false;
            const int vs = FindOrAllocVolSlot(parent_va, pw, pw, 1u, 3u, parent_fmt, pstride);
            if (vs < 0) return false;
            auto& vl = vol_pool_[vs];
            if (vl.layer_stride == 0ull) vl.layer_stride = pstride;
            const uint64_t eff_ps = vl.layer_stride;
            const uint64_t eff_end = parent_va + 6ull * eff_ps;
            retire_sub_cubes(vs, parent_va, pw, eff_ps);
            uint32_t migrated_face_mask = 0u;
            for (uint32_t k = 1u; k < rt_pool_active_; ++k) {
                auto& rts = rt_pool_[k];
                if (rts.image == VK_NULL_HANDLE || rts.rt_va < parent_va || rts.rt_va >= eff_end) continue;
                if (rts.width != pw || rts.height != pw) continue;
                if (((rts.rt_va - parent_va) % eff_ps) != 0ull) continue;
                const uint32_t face_idx = static_cast<uint32_t>((rts.rt_va - parent_va) / eff_ps);
                if (face_idx < vl.array_layers && rts.ever_rendered &&
                    rts.vk_fmt == vl.format && ctx_->CmdCopyImage != nullptr) {
                    ensure_cb();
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
                    vl.MarkLayerMipWritten(face_idx, 0u);
                    if (face_idx < 32u) migrated_face_mask |= (1u << face_idx);
                }
                rts.rt_va = 0ull;
                rts.rt_cpu_va = 0ull;
                rts.last_used_frame = cur_rt_frame;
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
                        to_src.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                        to_src.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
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
                    to_ro[0].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                    to_ro[0].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                    to_ro[0].image = vl.image;
                    to_ro[0].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, vl.mip_levels - 1u, 0, vl.array_layers};
                    to_ro[1].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                    to_ro[1].srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                    to_ro[1].dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
                    to_ro[1].oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                    to_ro[1].newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                    to_ro[1].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                    to_ro[1].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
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
            }
            const std::pair<uint64_t, uint64_t> prng{parent_va, eff_end > parent_va ? (eff_end - parent_va) : 0ull};
            if (tex_cache_.InvalidateRanges(&prng, 1u) > 0u) {
                if (++desc_cache_epoch_ == 0u) desc_cache_epoch_ = 1u;
            }
            return true;
        };
        const VkFormat p0_fmt = ResolvePassRtFormat(p, 0u, false);
        const auto side = CubeSide(p.width, p.height, VkFormatTexelBpp(p0_fmt));
        // Proactively promote MRT-6 cubemap passes (e.g. IBL env maps baked on earlier frames before sampling)
        if (p.rt_count == 6u && side >= 4u && side <= 512u) {
            const uint64_t rva0 = (p.rt_vas[0] != 0) ? p.rt_vas[0] : p.rt_va;
            if (rva0 >= 0x100000ull && !va_in_existing_cube(rva0) && p.rt_vas[1] > rva0) {
                const uint64_t stride = p.rt_vas[1] - rva0;
                const uint32_t cbpp = SurfaceFormatBpp(p0_fmt);
                const uint64_t min_stride = std::max<uint64_t>(
                    0x200ull, ComputeBlockLinearSurfaceBytes(side, side, 1u, 1u, 1u, cbpp, 1u, 1u));
                if (stride >= min_stride && stride <= 0x400000ull) {
                    bool uniform = true;
                    for (uint32_t f = 2u; f < 6u; ++f) {
                        if (p.rt_vas[f] != rva0 + static_cast<uint64_t>(f) * stride) {
                            uniform = false;
                            break;
                        }
                    }
                    if (uniform) {
                        uint32_t cbh = 16u;
                        while (cbh > 1u && side <= (cbh >> 1) * 8u) cbh >>= 1;
                        const uint64_t mip01_bytes = ComputeBlockLinearSurfaceBytes(
                            side, side, 1u, 1u, 2u, cbpp, cbh, 1u);
                        const uint32_t req_mips = (side <= 1u || stride < mip01_bytes) ? 1u : 0u;
                        const int vs = FindOrAllocVolSlot(rva0, side, side, 1u, 3u, p0_fmt, stride, req_mips);
                        if (vs >= 0 && vol_pool_[vs].layer_stride == 0) {
                            vol_pool_[vs].layer_stride = stride;
                        }
                        continue;
                    }
                }
            }
        }
        // A run of independent square targets can have uniform spacing. The
        // face delta must also agree with Maxwell's array pitch on each pass,
        // and there must be exactly 6 slices (no predecessor slice and no slice >= 6)
        // so 8+ layer 2D arrays or their sub-mips are never misclassified as cubemaps.
        if (p.rt_count == 1u && p.rt_depth <= 1u && !p.rt_is_volume &&
            side >= 4u && side <= 512u && pi + 5u < passes.size()) {
            const uint64_t base = p.rt_vas[0] ? p.rt_vas[0] : p.rt_va;
            if (base >= 0x100000ull && !va_in_existing_vol(base)) {
                const VkFormat fmt = p0_fmt;
                const uint32_t cbpp = SurfaceFormatBpp(fmt);
                const uint64_t min_stride = std::max<uint64_t>(
                    0x200ull, ComputeBlockLinearSurfaceBytes(side, side, 1u, 1u, 1u, cbpp, 1u, 1u));
                const uint64_t mip0_bytes = ComputeBlockLinearSurfaceBytes(
                    side, side, 1u, 1u, 1u, cbpp, 16u, 1u);
                const uint64_t max_cube_stride = std::max<uint64_t>(0x40000ull, 6ull * mip0_bytes + 0x40000ull);
                uint64_t stride = p.rt_layer_stride;
                if (stride > max_cube_stride) stride = 0ull;
                uint32_t faces = 1u;
                bool reject_cube = (p.rt_layer_stride > max_cube_stride);
                if (!reject_cube) {
                    // First discover stride from forward passes if not provided by Maxwell array pitch.
                    if (!stride) {
                        for (size_t pj = pi + 1u; pj < passes.size(); ++pj) {
                            const auto& q = passes[pj];
                            if (q.rt_count != 1u || q.rt_depth > 1u || q.rt_is_volume ||
                                q.width != p.width || q.height != p.height ||
                                ResolvePassRtFormat(q, 0u, false) != fmt) continue;
                            const uint64_t va = q.rt_vas[0] ? q.rt_vas[0] : q.rt_va;
                            if (va <= base) continue;
                            const uint64_t delta = va - base;
                            if (delta >= min_stride && delta <= max_cube_stride) {
                                stride = delta;
                                break;
                            }
                        }
                    }
                    if (stride >= min_stride && stride <= max_cube_stride) {
                        for (size_t pj = 0u; pj < passes.size(); ++pj) {
                            if (pj == pi) continue;
                            const auto& q = passes[pj];
                            if (q.rt_count != 1u || q.rt_depth > 1u || q.rt_is_volume ||
                                q.width != p.width || q.height != p.height ||
                                ResolvePassRtFormat(q, 0u, false) != fmt) continue;
                            const uint64_t va = q.rt_vas[0] ? q.rt_vas[0] : q.rt_va;
                            if (va < 0x100000ull) continue;
                            if (q.rt_layer_stride && q.rt_layer_stride != stride) continue;
                            if (va < base) {
                                const uint64_t back = base - va;
                                if ((back % stride) == 0ull && (back / stride) < 32ull) {
                                    reject_cube = true;
                                    break;
                                }
                                continue;
                            }
                            const uint64_t delta = va - base;
                            if ((delta % stride) != 0ull) continue;
                            const uint64_t slice = delta / stride;
                            if (slice >= 6ull && slice < 32ull) {
                                reject_cube = true;
                                break;
                            }
                            if (slice < 6ull) faces |= (1u << slice);
                        }
                        if (!reject_cube && faces == 0x3fu) {
                            // Also verify rt_pool_ holds no predecessor slice or slice >= 6.
                            for (uint32_t rs = 1u; rs < rt_pool_active_; ++rs) {
                                const auto& rts = rt_pool_[rs];
                                if (rts.image == VK_NULL_HANDLE || rts.rt_va < 0x100000ull ||
                                    rts.width != p.width || rts.height != p.height ||
                                    rts.vk_fmt != fmt) continue;
                                if (rts.rt_va < base) {
                                    const uint64_t back = base - rts.rt_va;
                                    if ((back % stride) == 0ull && (back / stride) < 32ull) {
                                        reject_cube = true;
                                        break;
                                    }
                                } else {
                                    const uint64_t delta = rts.rt_va - base;
                                    if ((delta % stride) == 0ull && (delta / stride) >= 6ull && (delta / stride) < 32ull) {
                                        reject_cube = true;
                                        break;
                                    }
                                }
                            }
                        }
                    }
                }
                if (!reject_cube && faces == 0x3fu) {
                    if (side < 16u || !try_promote_parent_cube(base, side, fmt, stride)) {
                        uint32_t cbh = 16u;
                        while (cbh > 1u && side <= (cbh >> 1) * 8u) cbh >>= 1;
                        const uint64_t mip01_bytes = ComputeBlockLinearSurfaceBytes(
                            side, side, 1u, 1u, 2u, cbpp, cbh, 1u);
                        const uint32_t req_mips = (side <= 1u || stride < mip01_bytes) ? 1u : 0u;
                        const int vs = FindOrAllocVolSlot(base, side, side, 1u, 3u, fmt, stride, req_mips);
                        if (vs >= 0 && !vol_pool_[vs].layer_stride) vol_pool_[vs].layer_stride = stride;
                    }
                    continue;
                }
            }
        }
        uint32_t active_rt_cnt = 0u;
        const uint32_t rcnt_lim = (p.rt_count >= 1u && p.rt_count <= 8u) ? p.rt_count : 1u;
        for (uint32_t r = 0u; r < rcnt_lim; ++r) {
            const uint64_t rva = (r == 0u && p.rt_vas[0] == 0) ? p.rt_va : p.rt_vas[r];
            if (rva != 0ull) ++active_rt_cnt;
        }
        if (p.rt_is_volume && p.rt_depth >= 2u && p.rt_depth <= 64u) {
            for (uint32_t r = 0u; r < rcnt_lim; ++r) {
                const uint64_t rva = (r == 0u && p.rt_vas[0] == 0) ? p.rt_va : p.rt_vas[r];
                if (rva == 0ull) continue;
                const VkFormat rfmt = (r == 0u) ? p0_fmt : ResolvePassRtFormat(p, r, rva == swapchain_rt_va_);
                (void)FindOrAllocVolSlot(rva, p.width, p.height, p.rt_depth, 2u, rfmt);
            }
        } else if (!p.rt_is_volume && active_rt_cnt == 1u && p.rt_depth == 6u &&
                   side >= 4u && side <= 512u) {
            // Keep the existing-cube check inside this branch so an already-allocated cubemap
            // never falls through to the generic rt_depth>=2 (tex_type=5) branch and shadows itself.
            if (!va_in_existing_cube(p.rt_va)) {
                const VkFormat pfmt = p0_fmt;
                if (side < 16u || !try_promote_parent_cube(p.rt_va, side, pfmt, p.rt_layer_stride)) {
                    const int vs = FindOrAllocVolSlot(p.rt_va, side, side, 1u, 3u, pfmt, p.rt_layer_stride);
                    if (vs >= 0) {
                        if (p.rt_layer_stride) vol_pool_[vs].layer_stride = p.rt_layer_stride;
                        if (vol_pool_[vs].layer_stride == 0ull) {
                            uint32_t nm = 1u;
                            if (side >= 16u) {
                                for (uint32_t d = side; d > 1u && nm < 8u; d >>= 1) ++nm;
                            }
                            uint32_t cbh = 16u;
                            while (cbh > 1u && side <= (cbh >> 1) * 8u) cbh >>= 1;
                            TegraMipLevelInfo tmi[16]{};
                            size_t pstride_sz = 0u;
                            ComputeTegraMipLayout(side, side, 1u, 1u, 1u, SurfaceFormatBpp(pfmt),
                                                  cbh, 1u, 0u, nm, false, tmi, &pstride_sz);
                            if (pstride_sz > 0u) {
                                vol_pool_[vs].layer_stride = static_cast<uint64_t>(pstride_sz);
                            } else if (side == 128u) {
                                vol_pool_[vs].layer_stride = 0x16000ull;
                            }
                        }
                        if (side >= 16u) {
                            retire_sub_cubes(vs, p.rt_va, side, vol_pool_[vs].layer_stride);
                        }
                    }
                }
            }
        } else if (!p.rt_is_volume && active_rt_cnt == 1u && p.rt_depth >= 2u && p.rt_depth <= 64u &&
                   p.width <= 1024u && p.height <= 1024u) {
            if (!va_in_existing_vol(p.rt_va)) {
                (void)FindOrAllocVolSlot(p.rt_va, p.width, p.height, p.rt_depth, 5u, p0_fmt);
            }
        }
    }

    // Discover per-layer VA stride for compute/IBL/MRT 2D-Array & Cubemap volumes rendered by graphics passes
    for (uint32_t vs = 0; vs < vol_pool_active_; ++vs) {
        auto& vl = vol_pool_[vs];
        vl.layer_used_mask = 0;
        vl.mip_written_mask = 0;
        if (vl.tex_type != 5u || vl.depth < 2u || vl.layer_views[0] == VK_NULL_HANDLE || vl.layer_stride != 0) continue;
        for (size_t pi = 0; pi < passes.size(); ++pi) {
            const auto& p = passes[pi];
            if (p.width != vl.width || p.height != vl.height) continue;
            const uint32_t rcnt = (p.rt_count >= 1u && p.rt_count <= 8u) ? p.rt_count : 1u;
            bool found_stride = false;
            for (uint32_t r = 0u; r < rcnt; ++r) {
                const uint64_t rva = (r == 0u && p.rt_vas[0] == 0) ? p.rt_va : p.rt_vas[r];
                if (rva != vl.gpu_va) continue;
                if (r == 0u && p.rt_layer_stride >= 0x1000u && p.rt_layer_stride <= 32u * 1024u * 1024u) {
                    vl.layer_stride = p.rt_layer_stride;
                    found_stride = true;
                    break;
                }
                if (r + 1u < rcnt && p.rt_vas[r + 1u] > rva &&
                    (p.rt_vas[r + 1u] - rva) <= 32ull * 1024 * 1024 &&
                    ResolvePassRtFormat(p, r + 1u, false) == vl.format) {
                    vl.layer_stride = p.rt_vas[r + 1u] - rva;
                    found_stride = true;
                    break;
                }
                if (r == 0u && pi + 1u < passes.size()) {
                    const auto& pn = passes[pi + 1u];
                    const uint64_t nva = (pn.rt_vas[0] != 0) ? pn.rt_vas[0] : pn.rt_va;
                    if (pn.width == vl.width && pn.height == vl.height &&
                        nva > vl.gpu_va && (nva - vl.gpu_va) <= 32ull * 1024 * 1024) {
                        vl.layer_stride = nva - vl.gpu_va;
                        found_stride = true;
                        break;
                    }
                }
            }
            if (found_stride) break;
        }
        if (vl.layer_stride == 0 && vl.width == 128u && vl.height == 128u && vl.array_layers == 6u) {
            vl.layer_stride = 0x16000ull;
        }
    }
    auto matches_vol_layer = [&](uint64_t rva, const PassBatch& pass, uint32_t attachment) {
        const auto target = FindVolumeTarget(rva, pass, attachment);
        if (target.slot < 0) return false;
        vol_pool_[target.slot].last_used_frame = cur_rt_frame;
        vol_pool_[target.slot].last_write_frame = cur_rt_frame;
        return true;
    };

    auto norm_rt_dim = [](uint32_t& w, uint32_t& h) {
        if (w == 0u) w = kRtWidth;
        if (h == 0u) h = kRtHeight;
        if (w > kMaxRtDimW) w = kMaxRtDimW;
        if (h > kMaxRtDimH) h = kMaxRtDimH;
    };
    const bool blit_wsi = BlitsPresent();
    // Per-frame 512-bucket chained hash index over rt_pool_[0..rt_pool_active_-1] so find_or_alloc_rt
    // avoids O(903) linear scans per pass (~135k iterations/frame) while staying 100% in sync.
    int16_t rt_ht_head[512];
    int16_t rt_ht_next[kMaxRtSlots];
    auto rt_ht_bucket = [](uint64_t va) -> uint32_t {
        return static_cast<uint32_t>(((va >> 12) ^ (va >> 21)) & 511u);
    };
    auto rt_ht_rebuild = [&]() {
        std::memset(rt_ht_head, -1, sizeof(rt_ht_head));
        for (int32_t si = static_cast<int32_t>(rt_pool_active_) - 1; si >= 0; --si) {
            const uint64_t rva_i = rt_pool_[si].rt_va;
            if (rva_i != 0 && rt_pool_[si].image != VK_NULL_HANDLE) {
                const uint32_t b = rt_ht_bucket(rva_i);
                rt_ht_next[si] = rt_ht_head[b];
                rt_ht_head[b] = static_cast<int16_t>(si);
            } else {
                rt_ht_next[si] = -1;
            }
        }
    };
    rt_ht_rebuild();
    uint32_t rt_free_hint = 1u;
    auto find_or_alloc_rt = [&](uint64_t rva, uint32_t w, uint32_t h, VkFormat want_fmt, uint8_t want_samples = 1u) -> int {
        if (rva == 0 || (!blit_wsi && rva == swapchain_rt_va_)) return -1;
        const uint8_t eff_samples = (want_samples == 2u || want_samples == 4u || want_samples == 8u) ? want_samples : 1u;
        norm_rt_dim(w, h);
        if (want_fmt == VK_FORMAT_UNDEFINED) want_fmt = VK_FORMAT_R16G16B16A16_SFLOAT;
        const uint64_t est_bytes = static_cast<uint64_t>(w) * h * vk_fmt_bpp(want_fmt) * eff_samples;
        for (int16_t hs = rt_ht_head[rt_ht_bucket(rva)]; hs >= 0; hs = rt_ht_next[hs]) {
            const uint32_t s = static_cast<uint32_t>(hs);
            if (rt_pool_[s].rt_va == rva && rt_pool_[s].image != VK_NULL_HANDLE &&
                rt_pool_[s].width == w && rt_pool_[s].height == h && rt_pool_[s].samples == eff_samples) {
                if (RtVkFmtCompatible(rt_pool_[s].vk_fmt, rt_pool_[s].is_srgb, want_fmt)) {
                    if (tegra::IsVkFormatSrgb(want_fmt) && !rt_pool_[s].is_srgb && s >= 1u) {
                        if (!EnsureRtSlotSize(s, w, h, want_fmt, true, eff_samples)) {
                            return static_cast<int>(kMaxRtSlots - 1u);
                        }
                        rt_pool_[s].rt_va = rva;
                        rt_pool_[s].rt_cpu_va = translate_valid_cva(rva);
                        if (++rt_struct_epoch_ == 0ull) rt_struct_epoch_ = 1ull;
                        rt_pool_[s].tex.gpu_va = rva;
                        rt_pool_[s].tex_unorm.gpu_va = rva;
                        rt_pool_[s].tex_e5b9g9r9.gpu_va = rva;
                        rt_pool_[s].tex_r32_uint.gpu_va = rva;
                        rt_pool_[s].tex_rgba_storage.gpu_va = rva;
                        rt_pool_[s].tex_srgb.gpu_va = rva;
                    }
                    rt_pool_[s].last_used_frame = cur_rt_frame;
                    rt_pool_[s].scheduled_render_frame = cur_rt_frame;
                    rt_pool_[s].cpu_seeded_storage = false;
                    rt_pool_[s].cpu_seed_dirty = false;
                    for (int16_t dup = rt_ht_head[rt_ht_bucket(rva)]; dup >= 0; dup = rt_ht_next[dup]) {
                        const uint32_t ds = static_cast<uint32_t>(dup);
                        if (ds == s) continue;
                        auto& osl = rt_pool_[ds];
                        if (osl.image != VK_NULL_HANDLE && osl.rt_va == rva &&
                            osl.scheduled_render_frame < cur_rt_frame &&
                            osl.last_render_frame + 1ull < cur_rt_frame &&
                            osl.last_used_frame + 1ull < cur_rt_frame &&
                            !RtVkFmtCompatible(osl.vk_fmt, osl.is_srgb, want_fmt)) {
                            osl.rt_va = 0ull;
                            osl.rt_cpu_va = 0ull;
                            osl.tex.gpu_va = 0ull;
                            osl.tex_unorm.gpu_va = 0ull;
                            osl.tex_e5b9g9r9.gpu_va = 0ull;
                            osl.tex_r32_uint.gpu_va = 0ull;
                            osl.tex_rgba_storage.gpu_va = 0ull;
                            osl.tex_srgb.gpu_va = 0ull;
                            if (++rt_struct_epoch_ == 0ull) rt_struct_epoch_ = 1ull;
                            if (++desc_cache_epoch_ == 0u) desc_cache_epoch_ = 1u;
                        }
                    }
                    return static_cast<int>(s);
                }
            }
        }
        int free_slot = -1;
        for (uint32_t s = rt_free_hint; s < rt_pool_active_; ++s) {
            if (rt_pool_[s].rt_va == 0 && rt_pool_[s].image == VK_NULL_HANDLE) {
                free_slot = static_cast<int>(s);
                rt_free_hint = s + 1u;
                break;
            }
        }
        if (free_slot < 0 && rt_free_hint > 1u) {
            for (uint32_t s = 1u; s < rt_free_hint && s < rt_pool_active_; ++s) {
                if (rt_pool_[s].rt_va == 0 && rt_pool_[s].image == VK_NULL_HANDLE) {
                    free_slot = static_cast<int>(s);
                    rt_free_hint = s + 1u;
                    break;
                }
            }
        }
        uint32_t s = kMaxRtSlots;
        if (free_slot >= 0) {
            s = static_cast<uint32_t>(free_slot);
        } else if (rt_pool_active_ < kMaxRtSlots - 11u) {
            s = rt_pool_active_++;
        } else {
            // Prefer quiescent transients when every slot has an owner.
            uint64_t oldest = UINT64_MAX;
            uint64_t oldest_compact = UINT64_MAX;
            uint32_t compact = kMaxRtSlots;
            for (uint32_t cand = 1u; cand < rt_pool_active_; ++cand) {
                const auto& prior = rt_pool_[cand];
                if (prior.last_used_frame + kFramesInFlight >= cur_rt_frame) continue;
                if (prior.CompactGpuResult()) {
                    if (prior.last_used_frame < oldest_compact) {
                        oldest_compact = prior.last_used_frame;
                        compact = cand;
                    }
                } else if (prior.last_used_frame < oldest) {
                    oldest = prior.last_used_frame;
                    s = cand;
                }
            }
            if (s == kMaxRtSlots) s = compact;
            if (s < kMaxRtSlots) RetireRtSlot(s, rt_pool_[s].last_used_frame);
        }
        if (s < kMaxRtSlots - 11u) {
            // Retire superseded dynamic-resolution copies matching or VA-overlapping this large RT
            // (unused since F-2, preserving F-1 temporal history while draining shifted DRS allocations).
            const bool new_large = (w > 256u || h > 256u);
            const uint64_t new_end = rva + est_bytes;
            for (uint32_t old = 1u; old < rt_pool_active_; ++old) {
                if (old == s) continue;
                const auto& osl = rt_pool_[old];
                if (osl.image == VK_NULL_HANDLE || osl.rt_va == 0 || osl.last_used_frame + 1ull >= cur_rt_frame) continue;
                const bool same_va_diff_sz =
                    (osl.rt_va == rva &&
                     (osl.width != w || osl.height != h || osl.samples != eff_samples ||
                      !RtVkFmtCompatible(osl.vk_fmt, osl.is_srgb, want_fmt)));
                bool va_overlap = false;
                if (!same_va_diff_sz && new_large && (osl.width > 256u || osl.height > 256u) &&
                    osl.last_used_frame + 2ull < cur_rt_frame) {
                    const uint64_t old_end = osl.rt_va + static_cast<uint64_t>(osl.width) * osl.height * vk_fmt_bpp(osl.vk_fmt);
                    va_overlap = (osl.rt_va < new_end && old_end > rva);
                }
                if (same_va_diff_sz || va_overlap) {
                    RetireRtSlot(old, osl.last_used_frame);
                }
            }
            // Unlink any stale non-matching vol_pool_ slot (e.g. a recycled 64x64 cubemap) sitting at this 2D RT VA.
            for (uint32_t ovs = 0u; ovs < vol_pool_active_; ++ovs) {
                auto& ovl = vol_pool_[ovs];
                if (ovl.image == VK_NULL_HANDLE || ovl.gpu_va != rva || ovl.last_used_frame + 1ull >= cur_rt_frame) continue;
                ovl.gpu_va = 0ull;
                ovl.cpu_va = 0ull;
            }
            if (EnsureRtSlotSize(s, w, h, want_fmt, true, eff_samples)) {
                rt_pool_[s].rt_va = rva;
                rt_pool_[s].rt_cpu_va = translate_valid_cva(rva);
                if (++rt_struct_epoch_ == 0ull) rt_struct_epoch_ = 1ull;
                rt_pool_[s].ever_rendered = false;
                rt_pool_[s].created_frame = 0;
                rt_pool_[s].render_frame_count = 0;
                rt_pool_[s].used_this_frame = false;
                rt_pool_[s].cpu_seeded_storage = false;
                rt_pool_[s].cpu_seed_dirty = false;
                rt_pool_[s].cpu_seed_frame = 0;
                rt_pool_[s].cpu_seed_bytes = 0;
                rt_pool_[s].last_used_frame = cur_rt_frame;
                rt_pool_[s].last_render_frame = 0;
                rt_pool_[s].scheduled_render_frame = cur_rt_frame;
                rt_pool_[s].tex.gpu_va = rva;
                rt_pool_[s].tex_unorm.gpu_va = rva;
                rt_pool_[s].tex_e5b9g9r9.gpu_va = rva;
                rt_pool_[s].tex_r32_uint.gpu_va = rva;
                        rt_pool_[s].tex_rgba_storage.gpu_va = rva;
                        rt_pool_[s].tex_srgb.gpu_va = rva;
                rt_ht_rebuild();
                return static_cast<int>(s);
            }
        }
        return static_cast<int>(kMaxRtSlots - 1u);
    };
    swapchain_drawn_w_ = 0;
    swapchain_drawn_h_ = 0;
    has_6rt_mrt_pass_ = false;
    uint32_t max_pass_w = 0;
    uint32_t max_pass_h = 0;
    for (int pi = static_cast<int>(passes.size()) - 1; pi >= 0; --pi) {
        auto& p = passes[pi];
        if (p.rt_count == 6u) {
            const uint32_t cbpp = SurfaceFormatBpp(tegra::RenderTargetFormatToVk(p.rt_fmts[0]));
            const uint32_t cside = CubeSide(p.width, p.height, cbpp);
            if (cside >= 4u && cside <= 512u) has_6rt_mrt_pass_ = true;
        }
        if (p.width < 1u || p.height < 1u) continue;
        if (p.draw_count == 0 && !p.clear_on_load && p.rt_clear_mask == 0 && p.clear_rect_count == 0u) continue;
        if (p.zeta_va != 0 && p.width <= 4096u && p.height <= 4096u) {
            if (p.width > max_pass_w) max_pass_w = p.width;
            if (p.height > max_pass_h) max_pass_h = p.height;
        }
        const uint32_t rcnt = (p.rt_count >= 1u && p.rt_count <= 8u) ? p.rt_count : 1u;
        // Track actual drawn viewport extent on swapchain_rt_va_ so titles that draw a smaller
        // resolution (e.g. 2560x1440 or 2880x1620) into a 3840x2160 RT blit the exact drawn area
        // even if PresentClientBuffer omits shown_size.
        if (swapchain_rt_va_ != 0 && p.draw_count > 0) {
            const uint64_t rva0 = (p.rt_vas[0] != 0) ? p.rt_vas[0] : p.rt_va;
            if (rva0 == swapchain_rt_va_) {
                for (uint32_t di = p.first_draw; di < p.first_draw + p.draw_count && di < draw_res.size(); ++di) {
                    const auto& st = draw_res[di].State();
                    if (!st.has_viewport) continue;
                    const float x1_f = st.vp_x + ((st.vp_w < 0.0f) ? -st.vp_w : st.vp_w);
                    const float y0_f = st.vp_y;
                    const float y1_f = st.vp_y + st.vp_h;
                    const float ymax_f = (y0_f > y1_f) ? y0_f : y1_f;
                    const uint32_t ex_w = (x1_f > 0.5f) ? static_cast<uint32_t>(x1_f + 0.5f) : 0u;
                    const uint32_t ex_h = (ymax_f > 0.5f) ? static_cast<uint32_t>(ymax_f + 0.5f) : 0u;
                    if (ex_w > swapchain_drawn_w_) swapchain_drawn_w_ = ex_w;
                    if (ex_h > swapchain_drawn_h_) swapchain_drawn_h_ = ex_h;
                }
            }
        }
        // Unpad 2D RTs whose Maxwell3D width/height were rounded up to a Tegra 64B GOB
        // (e.g. 32x32 R8_UNORM auto-exposure RT arriving as 64x32, or dynamic-res 2095x1179
        // scene RTs arriving as 2096x1179 across both multi-draw MRT and single-draw passes).
        // Applying this consistently across single-draw, multi-draw, and MRT passes prevents
        // splitting one guest RT VA into two mismatched Vulkan images (e.g. 2096x1179 vs 2095x1179).
        if (p.draw_count >= 1u && !p.rt_is_volume && p.rt_depth <= 1u &&
            p.first_draw < draw_res.size() && draw_res[p.first_draw].State().has_viewport) {
            const uint64_t rva0 = (p.rt_vas[0] != 0) ? p.rt_vas[0] : p.rt_va;
            if (rva0 != 0 && rva0 != swapchain_rt_va_ && !matches_vol_layer(rva0, p, 0u)) {
                const auto& st0 = draw_res[p.first_draw].State();
                const float fvh = (st0.vp_h < 0.0f) ? -st0.vp_h : st0.vp_h;
                const bool vp_at_origin = (st0.vp_x >= -0.5f && st0.vp_x <= 0.5f) &&
                                          ((st0.vp_y >= -0.5f && st0.vp_y <= 0.5f) ||
                                           (st0.vp_y >= fvh - 0.5f && st0.vp_y <= fvh + 0.5f));
                if (vp_at_origin) {
                    const VkFormat want_fmt0 = ResolvePassRtFormat(p, 0u, false);
                    uint32_t lw = p.width, lh = p.height;
                    logical_rt_dims(p, vk_fmt_bpp(want_fmt0), &lw, &lh);
                    if (lw != p.width || lh != p.height) {
                        bool all_fit = true;
                        const DrawRenderState* prev_st = draw_res[p.first_draw].state;
                        uint32_t prev_dgen = st0.dyn_state_gen;
                        for (uint32_t di = p.first_draw + 1u; di < p.first_draw + p.draw_count && di < draw_res.size(); ++di) {
                            const auto& dr = draw_res[di];
                            if (dr.state != nullptr && dr.state == prev_st) continue;
                            prev_st = dr.state;
                            const auto& st = dr.State();
                            if (st.dyn_state_gen != 0u && st.dyn_state_gen == prev_dgen) continue;
                            prev_dgen = st.dyn_state_gen;
                            if (!st.has_viewport) continue;
                            const float x1 = st.vp_x + ((st.vp_w < 0.0f) ? -st.vp_w : st.vp_w);
                            const float y1 = (st.vp_y > st.vp_y + st.vp_h) ? st.vp_y : (st.vp_y + st.vp_h);
                            if (x1 > static_cast<float>(lw) + 0.5f || y1 > static_cast<float>(lh) + 0.5f) {
                                all_fit = false;
                                break;
                            }
                        }
                        if (all_fit) {
                            const uint32_t orig_w = p.width;
                            const uint32_t orig_h = p.height;
                            p.width = lw;
                            p.height = lh;
                            for (int pj = pi - 1; pj >= 0; --pj) {
                                auto& prev = passes[pj];
                                const uint64_t prva0 = (prev.rt_vas[0] != 0) ? prev.rt_vas[0] : prev.rt_va;
                                if (prva0 != rva0) continue;
                                if (prev.draw_count != 0) break;
                                if (prev.width == orig_w && prev.height == orig_h &&
                                    !prev.rt_is_volume && prev.rt_depth <= 1u &&
                                    (prev.clear_on_load || prev.rt_clear_mask != 0 || prev.clear_rect_count > 0u)) {
                                    prev.width = lw;
                                    prev.height = lh;
                                }
                            }
                        }
                    }
                }
            }
        }
        // Unify Tegra block-height-padded RT dimensions (up to 16-GOB / 128-row padding, e.g.
        // 1920x1152 vs 1920x1080 on swapchain overlays) when another active 2D pass in this frame
        // (or an existing rt_pool_ slot for a LOAD pass) targets the exact same VA and compatible
        // format at the unpadded height and all viewports of this pass fit inside it.
        if (rcnt == 1u && !p.rt_is_volume && p.rt_depth <= 1u) {
            const uint64_t rva0 = (p.rt_vas[0] != 0) ? p.rt_vas[0] : p.rt_va;
            if (rva0 != 0 && (blit_wsi || rva0 != swapchain_rt_va_) && !matches_vol_layer(rva0, p, 0u) &&
                (p.height & 7u) == 0u) {
                const VkFormat want_fmt0 = ResolvePassRtFormat(p, 0u, rva0 == swapchain_rt_va_);
                uint32_t best_h = 0u;
                for (size_t pj = 0; pj < passes.size(); ++pj) {
                    if (static_cast<int>(pj) == pi) continue;
                    const auto& q = passes[pj];
                    if (q.draw_count == 0 && !q.clear_on_load && q.rt_clear_mask == 0 && q.clear_rect_count == 0u) continue;
                    if (q.rt_is_volume || q.rt_depth > 1u) continue;
                    const uint32_t qcnt = (q.rt_count >= 1u && q.rt_count <= 8u) ? q.rt_count : 1u;
                    bool q_matches = false;
                    for (uint32_t qr = 0; qr < qcnt; ++qr) {
                        const uint64_t qrva = (qr == 0 && q.rt_vas[0] == 0) ? q.rt_va : q.rt_vas[qr];
                        if (qrva != rva0) continue;
                        const VkFormat qfmt = ResolvePassRtFormat(q, qr, qrva == swapchain_rt_va_);
                        if (RtVkFmtCompatible(qfmt, tegra::IsVkFormatSrgb(qfmt), want_fmt0)) {
                            q_matches = true;
                            break;
                        }
                    }
                    if (!q_matches) continue;
                    if (q.width == p.width && q.height > 0u && q.height < p.height &&
                        (p.height - q.height) < 128u && q.height > best_h) {
                        best_h = q.height;
                    }
                }
                if (best_h == 0u && !p.clear_on_load && p.rt_clear_mask == 0 && p.clear_rect_count == 0u) {
                    for (int16_t hs = rt_ht_head[rt_ht_bucket(rva0)]; hs >= 0; hs = rt_ht_next[hs]) {
                        const auto& sl = rt_pool_[hs];
                        if (sl.rt_va != rva0 || sl.image == VK_NULL_HANDLE) continue;
                        if (!RtVkFmtCompatible(sl.vk_fmt, sl.is_srgb, want_fmt0)) continue;
                        if (sl.width == p.width && sl.height > 0u && sl.height < p.height &&
                            (p.height - sl.height) < 128u && sl.height > best_h) {
                            best_h = sl.height;
                        }
                    }
                }
                if (best_h > 0u) {
                    bool all_fit = true;
                    const DrawRenderState* prev_st = nullptr;
                    uint32_t prev_dgen = 0u;
                    for (uint32_t di = p.first_draw; di < p.first_draw + p.draw_count && di < draw_res.size(); ++di) {
                        const auto& dr = draw_res[di];
                        if (dr.state != nullptr && dr.state == prev_st) continue;
                        prev_st = dr.state;
                        const auto& st = dr.State();
                        if (st.dyn_state_gen != 0u && st.dyn_state_gen == prev_dgen) continue;
                        prev_dgen = st.dyn_state_gen;
                        if (!st.has_viewport) continue;
                        const float x1 = st.vp_x + ((st.vp_w < 0.0f) ? -st.vp_w : st.vp_w);
                        const float y1 = (st.vp_y > st.vp_y + st.vp_h) ? st.vp_y : (st.vp_y + st.vp_h);
                        if (x1 > static_cast<float>(p.width) + 0.5f || y1 > static_cast<float>(best_h) + 0.5f) {
                            all_fit = false;
                            break;
                        }
                    }
                    if (all_fit) {
                        p.height = best_h;
                    }
                }
            }
        }
        for (uint32_t r = 0; r < rcnt; ++r) {
            const uint64_t rva = (r == 0 && p.rt_vas[0] == 0) ? p.rt_va : p.rt_vas[r];
            const VkFormat want_fmt = ResolvePassRtFormat(p, r, rva == swapchain_rt_va_);
            if (rva != 0 && (blit_wsi || rva != swapchain_rt_va_) && !matches_vol_layer(rva, p, r)) {
                // Traversal is back-to-front. The last assignment is the earliest producer.
                const int slot = find_or_alloc_rt(rva, p.width, p.height, want_fmt, p.msaa_samples);
                if (slot >= 0) rt_pool_[slot].first_use.first_write = static_cast<uint32_t>(pi);
            }
        }
    }
    // Pre-register RT destinations of GPU-to-GPU image copies (e.g. Fermi2D blit from a 4x1
    // auto-exposure reduction RT into a 1x1 sampled texture that is never itself a 3D RT).
    if (gpu_copies != nullptr && !gpu_copies->empty()) {
        bool any_img_copy = false;
        for (const auto& gp : *gpu_copies) {
            if ((gp.kind == GpuCopyKind::Fermi2DBlit || gp.kind == GpuCopyKind::DmaImageCopy) &&
                gp.src_va != 0 && gp.dst_va != 0 && gp.dst_va != gp.src_va && gp.dst_w != 0u && gp.dst_h != 0u) {
                any_img_copy = true;
                break;
            }
        }
        std::vector<uint64_t> pass_depth_vas;
        std::vector<uint64_t> pass_color_vas;
        if (any_img_copy) {
            pass_depth_vas.reserve(passes.size());
            pass_color_vas.reserve(passes.size() * 2u);
            for (const auto& pp : passes) {
                if (pp.zeta_va != 0ull) pass_depth_vas.push_back(pp.zeta_va);
                const uint32_t prc = (pp.rt_count >= 1u && pp.rt_count <= 8u) ? pp.rt_count : 1u;
                for (uint32_t pr = 0u; pr < prc; ++pr) {
                    const uint64_t rva_p = (pr == 0u && pp.rt_vas[0] == 0ull) ? pp.rt_va : pp.rt_vas[pr];
                    if (rva_p != 0ull) pass_color_vas.push_back(rva_p);
                }
            }
            std::sort(pass_depth_vas.begin(), pass_depth_vas.end());
            pass_depth_vas.erase(std::unique(pass_depth_vas.begin(), pass_depth_vas.end()), pass_depth_vas.end());
            std::sort(pass_color_vas.begin(), pass_color_vas.end());
            pass_color_vas.erase(std::unique(pass_color_vas.begin(), pass_color_vas.end()), pass_color_vas.end());
        }
        std::vector<std::pair<uint32_t, uint32_t>> copy_dst_sched;
        auto is_copy_dst_before = [&](uint32_t s, uint32_t before_pass) -> bool {
            for (const auto& entry : copy_dst_sched) {
                if (entry.first == s && entry.second <= before_pass) return true;
            }
            return false;
        };
        for (size_t gi = 0u; any_img_copy && gi < gpu_copies->size(); ++gi) {
            const auto& gp = (*gpu_copies)[gi];
            if (gp.kind != GpuCopyKind::Fermi2DBlit && gp.kind != GpuCopyKind::DmaImageCopy) continue;
            if (gp.src_va == 0 || gp.dst_va == 0 || gp.dst_va == gp.src_va) continue;
            if (gp.dst_w == 0u || gp.dst_h == 0u) continue;
            const bool src_is_pass_depth = std::binary_search(pass_depth_vas.begin(), pass_depth_vas.end(), gp.src_va);
            const bool src_is_pass_color = std::binary_search(pass_color_vas.begin(), pass_color_vas.end(), gp.src_va);
            const bool dst_is_pass_depth = std::binary_search(pass_depth_vas.begin(), pass_depth_vas.end(), gp.dst_va);
            const bool dst_is_pass_color = std::binary_search(pass_color_vas.begin(), pass_color_vas.end(), gp.dst_va);
            // Depth-to-depth GPU copies (e.g. Fermi2D 0xe5 R32_FLOAT blits of Z32 main depth)
            // are handled by depth_pool_ below and must NEVER pre-allocate or stamp a phantom
            // color rt_pool_ slot at dst_va (which would shadow the live depth copy with
            // uninitialized memory via scheduled_render_frame == cur_rt_frame).
            if ((src_is_pass_depth && !src_is_pass_color) || (dst_is_pass_depth && !dst_is_pass_color)) {
                for (uint32_t s = 1u; s < rt_pool_active_; ++s) {
                    auto& sl = rt_pool_[s];
                    if (sl.image != VK_NULL_HANDLE && sl.rt_va == gp.dst_va &&
                        !sl.ever_rendered && sl.last_render_frame == 0ull &&
                        sl.scheduled_render_frame < cur_rt_frame) {
                        sl.rt_va = 0ull;
                        sl.rt_cpu_va = 0ull;
                        sl.tex.gpu_va = 0ull;
                        sl.tex_unorm.gpu_va = 0ull;
                        sl.tex_e5b9g9r9.gpu_va = 0ull;
                        sl.tex_r32_uint.gpu_va = 0ull;
                        sl.tex_rgba_storage.gpu_va = 0ull;
                        sl.tex_srgb.gpu_va = 0ull;
                        if (++rt_struct_epoch_ == 0ull) rt_struct_epoch_ = 1ull;
                    }
                }
                continue;
            }
            const uint64_t src_cva = (gi < gpu_copy_src_cva_.size()) ? gpu_copy_src_cva_[gi] : 0ull;
            uint64_t src_depth_frame = src_is_pass_depth ? cur_rt_frame : 0ull;
            for (uint32_t ds = 0u; ds < depth_pool_active_; ++ds) {
                const auto& dl = depth_pool_[ds];
                const uint64_t df = std::max(dl.last_render_frame, dl.scheduled_render_frame);
                if (dl.image != VK_NULL_HANDLE && dl.zeta_va == gp.src_va && df > src_depth_frame) {
                    src_depth_frame = df;
                }
            }
            int src_s = -1;
            bool src_is_rt = false;
            VkFormat src_vk_fmt = VK_FORMAT_UNDEFINED;
            {
                uint64_t best_src_rf = 0ull;
                bool best_sched = false;
                for (uint32_t s = 1u; s < rt_pool_active_; ++s) {
                    const auto& rs = rt_pool_[s];
                    if (rs.rt_va != gp.src_va || rs.image == VK_NULL_HANDLE) continue;
                    const bool src_sched_before =
                        (rs.scheduled_render_frame == cur_rt_frame &&
                         rs.first_use.first_write < gp.before_pass_index) ||
                        is_copy_dst_before(s, gp.before_pass_index);
                    const uint64_t eff_src_rf =
                        std::max<uint64_t>(rs.last_render_frame, src_sched_before ? cur_rt_frame : 0ull);
                    if (!(rs.ever_rendered || rs.last_render_frame > 0ull || src_sched_before)) continue;
                    if (src_depth_frame != 0ull && eff_src_rf < src_depth_frame) continue;
                    if (src_s < 0 || eff_src_rf > best_src_rf ||
                        (eff_src_rf == best_src_rf && src_sched_before && !best_sched)) {
                        src_s = static_cast<int>(s);
                        src_is_rt = true;
                        src_vk_fmt = rs.vk_fmt;
                        best_src_rf = eff_src_rf;
                        best_sched = src_sched_before;
                    }
                }
            }
            if (src_s < 0 && src_cva != 0ull) {
                uint64_t best_src_rf = 0ull;
                bool best_sched = false;
                for (uint32_t s = 1u; s < rt_pool_active_; ++s) {
                    const auto& rs = rt_pool_[s];
                    if (rs.rt_cpu_va != src_cva || rs.image == VK_NULL_HANDLE) continue;
                    const bool src_sched_before =
                        (rs.scheduled_render_frame == cur_rt_frame &&
                         rs.first_use.first_write < gp.before_pass_index) ||
                        is_copy_dst_before(s, gp.before_pass_index);
                    const uint64_t eff_src_rf =
                        std::max<uint64_t>(rs.last_render_frame, src_sched_before ? cur_rt_frame : 0ull);
                    if (!(rs.ever_rendered || rs.last_render_frame > 0ull || src_sched_before)) continue;
                    if (src_depth_frame != 0ull && eff_src_rf <= src_depth_frame) continue;
                    if (src_s < 0 || eff_src_rf > best_src_rf ||
                        (eff_src_rf == best_src_rf && src_sched_before && !best_sched)) {
                        src_s = static_cast<int>(s);
                        src_is_rt = true;
                        src_vk_fmt = rs.vk_fmt;
                        best_src_rf = eff_src_rf;
                        best_sched = src_sched_before;
                    }
                }
            }
            if (src_s < 0) {
                for (uint32_t vs = 0; vs < vol_pool_active_; ++vs) {
                    const auto& vl = vol_pool_[vs];
                    if (vl.image == VK_NULL_HANDLE) continue;
                    if (vl.gpu_va == gp.src_va ||
                        ((vl.tex_type == 3u || vl.tex_type == 8u || vl.tex_type == 5u) && vl.CubeCovers(gp.src_va))) {
                        src_s = static_cast<int>(vs);
                        src_vk_fmt = vl.format;
                        break;
                    }
                }
            }
            if (src_s < 0 && src_cva != 0ull) {
                for (uint32_t vs = 0; vs < vol_pool_active_; ++vs) {
                    if (vol_pool_[vs].cpu_va == src_cva && vol_pool_[vs].image != VK_NULL_HANDLE) {
                        src_s = static_cast<int>(vs);
                        src_vk_fmt = vol_pool_[vs].format;
                        break;
                    }
                }
            }
            if (src_s < 0) {
                // If src is not a GPU RT/volume/depth (e.g. CPU-written decoded video surface,
                // including 1920x1080 BGRA8 where DMA dst_w is in bytes = 7680 > kMaxRtDimW)
                // and Stage 1 performed the copy on CPU into guest RAM at dst_va, unlink any
                // stale RT/volume slot at dst_va that was not rendered this frame so tex_cache_
                // uploads the fresh CPU-copied pixels instead of sampling a stale RT.
                bool src_is_depth = false;
                for (uint32_t ds = 0; ds < depth_pool_active_; ++ds) {
                    if (depth_pool_[ds].image != VK_NULL_HANDLE && depth_pool_[ds].zeta_va == gp.src_va) {
                        src_is_depth = true;
                        break;
                    }
                }
                if (!src_is_depth && gp.dst_va != swapchain_rt_va_) {
                    bool unlinked_dst = false;
                    for (uint32_t s = 1u; s < rt_pool_active_; ++s) {
                        auto& sl = rt_pool_[s];
                        if (sl.image != VK_NULL_HANDLE && sl.rt_va == gp.dst_va &&
                            sl.last_render_frame < cur_rt_frame) {
                            sl.rt_va = 0;
                            sl.rt_cpu_va = 0;
                            if (++rt_struct_epoch_ == 0ull) rt_struct_epoch_ = 1ull;
                            sl.ever_rendered = false;
                            sl.created_frame = 0;
                            sl.render_frame_count = 0;
                            sl.tex.gpu_va = 0;
                            sl.tex_unorm.gpu_va = 0;
                            sl.tex_e5b9g9r9.gpu_va = 0;
                            sl.tex_r32_uint.gpu_va = 0;
                            sl.tex_rgba_storage.gpu_va = 0;
                            sl.tex_srgb.gpu_va = 0;
                            unlinked_dst = true;
                        }
                    }
                    for (uint32_t vs = 0u; vs < vol_pool_active_; ++vs) {
                        auto& vl = vol_pool_[vs];
                        if (vl.image != VK_NULL_HANDLE && vl.gpu_va == gp.dst_va &&
                            vl.last_used_frame < cur_rt_frame) {
                            vl.gpu_va = 0;
                            vl.cpu_va = 0;
                            vl.tex.gpu_va = 0;
                            unlinked_dst = true;
                        }
                    }
                    for (uint32_t ds = 0u; ds < depth_pool_active_; ++ds) {
                        auto& dl = depth_pool_[ds];
                        if (dl.image != VK_NULL_HANDLE && dl.zeta_va == gp.dst_va &&
                            dl.scheduled_render_frame < cur_rt_frame &&
                            dl.last_render_frame < cur_rt_frame) {
                            dl.zeta_va = 0ull;
                            dl.tex.gpu_va = 0ull;
                            dl.tex_array.gpu_va = 0ull;
                            if (++rt_struct_epoch_ == 0ull) rt_struct_epoch_ = 1ull;
                            unlinked_dst = true;
                        }
                    }
                    if (unlinked_dst) {
                        if (++desc_cache_epoch_ == 0u) desc_cache_epoch_ = 1u;
                        const uint64_t copy_bpp = (gp.bpp > 4u) ? static_cast<uint64_t>(gp.bpp) : 4ull;
                        const uint64_t approx_sz = std::max<uint64_t>(
                            static_cast<uint64_t>(gp.dst_w) * gp.dst_h * copy_bpp, 4096ull);
                        const std::pair<uint64_t, uint64_t> dst_rng{gp.dst_va, approx_sz};
                        tex_cache_.InvalidateRanges(&dst_rng, 1u);
                    }
                }
                continue;
            }
            if (gp.dst_w > kMaxRtDimW || gp.dst_h > kMaxRtDimH) continue;
            bool dst_in_vol = false;
            for (uint32_t vs = 0u; vs < vol_pool_active_; ++vs) {
                const auto& vl = vol_pool_[vs];
                if (vl.image == VK_NULL_HANDLE) continue;
                if ((vl.gpu_va == gp.dst_va && vl.width == gp.dst_w && vl.height == gp.dst_h) ||
                    ((vl.tex_type == 3u || vl.tex_type == 8u || vl.tex_type == 5u) && vl.CubeCovers(gp.dst_va))) {
                    dst_in_vol = true;
                    break;
                }
            }
            if (dst_in_vol) continue;
            VkFormat dst_fmt = (gp.dst_rt_fmt != 0u) ? tegra::RenderTargetFormatToVk(gp.dst_rt_fmt) : VK_FORMAT_UNDEFINED;
            if (dst_fmt == VK_FORMAT_UNDEFINED) dst_fmt = src_vk_fmt;
            uint32_t eff_dst_w = gp.dst_w;
            uint32_t eff_dst_h = gp.dst_h;
            if (gp.kind == GpuCopyKind::DmaImageCopy && gp.bpp == 1u) {
                const uint32_t dbpp = SurfaceFormatBpp(dst_fmt);
                if (dbpp > 1u && (eff_dst_w % dbpp) == 0u && eff_dst_w / dbpp == gp.dst_h) {
                    eff_dst_w /= dbpp;
                }
            }
            if (src_is_rt && src_s >= 0) {
                const auto& sr = rt_pool_[src_s];
                if (gp.src_w == gp.dst_w && gp.src_h == gp.dst_h &&
                    sr.width <= gp.src_w && sr.height <= gp.src_h &&
                    (sr.width < gp.src_w || sr.height < gp.src_h) &&
                    gp.dx0 == 0 && gp.dy0 == 0 && gp.dx1 > 0 && gp.dy1 > 0 &&
                    static_cast<uint32_t>(gp.dx1) == sr.width &&
                    static_cast<uint32_t>(gp.dy1) == sr.height) {
                    eff_dst_w = sr.width;
                    eff_dst_h = sr.height;
                }
            }
            const int dst_s = find_or_alloc_rt(gp.dst_va, eff_dst_w, eff_dst_h, dst_fmt);
            if (dst_s >= 0 && static_cast<uint32_t>(dst_s) < kMaxRtSlots) {
                rt_pool_[dst_s].scheduled_render_frame = cur_rt_frame;
                if (gp.before_pass_index < rt_pool_[dst_s].first_use.first_write) {
                    rt_pool_[dst_s].first_use.first_write = gp.before_pass_index;
                }
                copy_dst_sched.push_back({static_cast<uint32_t>(dst_s), gp.before_pass_index});
            }
        }
    }
    if (max_pass_w > depth_width_ || max_pass_h > depth_height_) {
        EnsureDefaultDepthSize(max_pass_w, max_pass_h);
    }
    const uint64_t t_rt_alloc = prof_tex ? TexProfNowNs() : 0ull;
    // Unpad GOB-padded non-square dynamic-resolution depth buffers (e.g. 864x480 -> 854x480, 432x240 -> 427x240)
    // to match their logical draw viewports so normalized-UV depth sampling in deferred/sky/AO passes aligns 1:1
    // with unpadded color RTs instead of sampling cleared padding texels along the right/bottom edge.
    for (size_t pi = 0; pi < passes.size(); ++pi) {
        auto& p = passes[pi];
        if (p.zeta_va == 0 || p.zeta_layers > 1u || p.draw_count == 0u ||
            p.first_draw >= draw_res.size() || !draw_res[p.first_draw].State().has_viewport) {
            continue;
        }
        const uint32_t zw = p.zeta_width >= 16u ? p.zeta_width : p.width;
        const uint32_t zh = p.zeta_height >= 16u ? p.zeta_height : p.height;
        if (zw < 64u || zh < 64u || (zw == zh && zw >= 512u)) continue;
        const auto& st0 = draw_res[p.first_draw].State();
        const float fvw = (st0.vp_w < 0.0f) ? -st0.vp_w : st0.vp_w;
        const float fvh = (st0.vp_h < 0.0f) ? -st0.vp_h : st0.vp_h;
        const bool vp_at_origin = (st0.vp_x >= -0.5f && st0.vp_x <= 0.5f) &&
                                  ((st0.vp_y >= -0.5f && st0.vp_y <= 0.5f) ||
                                   (st0.vp_y >= fvh - 0.5f && st0.vp_y <= fvh + 0.5f));
        if (!vp_at_origin) continue;
        const uint32_t vw = static_cast<uint32_t>(fvw + 0.5f);
        const uint32_t vh = static_cast<uint32_t>(fvh + 0.5f);
        const uint32_t vw_gob = ((vw + 15u) / 16u) * 16u;
        const uint32_t vh_gob = ((vh + 7u) / 8u) * 8u;
        const uint32_t lw = (vw >= 4u && vw < zw && zw <= vw_gob) ? vw : zw;
        const uint32_t lh = (vh >= 4u && vh < zh && zh <= vh_gob) ? vh : zh;
        if (lw == zw && lh == zh) continue;
        bool all_fit = true;
        for (size_t pj = 0; pj < passes.size() && all_fit; ++pj) {
            const auto& q = passes[pj];
            if (q.zeta_va != p.zeta_va) continue;
            const uint32_t qzw = q.zeta_width >= 16u ? q.zeta_width : q.width;
            const uint32_t qzh = q.zeta_height >= 16u ? q.zeta_height : q.height;
            if (qzw != zw || qzh != zh) continue;
            const DrawRenderState* prev_st = nullptr;
            uint32_t prev_dgen = 0u;
            for (uint32_t di = q.first_draw; di < q.first_draw + q.draw_count && di < draw_res.size(); ++di) {
                const auto& dr = draw_res[di];
                if (dr.state != nullptr && dr.state == prev_st) continue;
                prev_st = dr.state;
                const auto& st = dr.State();
                if (st.dyn_state_gen != 0u && st.dyn_state_gen == prev_dgen) continue;
                prev_dgen = st.dyn_state_gen;
                if (!st.has_viewport) continue;
                const float x1 = st.vp_x + ((st.vp_w < 0.0f) ? -st.vp_w : st.vp_w);
                const float y1 = (st.vp_y > st.vp_y + st.vp_h) ? st.vp_y : (st.vp_y + st.vp_h);
                if (x1 > static_cast<float>(lw) + 0.5f || y1 > static_cast<float>(lh) + 0.5f) {
                    all_fit = false;
                    break;
                }
            }
        }
        if (all_fit) {
            for (auto& q : passes) {
                if (q.zeta_va != p.zeta_va) continue;
                const uint32_t qzw = q.zeta_width >= 16u ? q.zeta_width : q.width;
                const uint32_t qzh = q.zeta_height >= 16u ? q.zeta_height : q.height;
                if (qzw == zw && qzh == zh) {
                    q.zeta_width = static_cast<uint16_t>(lw);
                    q.zeta_height = static_cast<uint16_t>(lh);
                }
            }
        }
    }
    if (gpu_copies != nullptr) {
        for (const auto& gp : *gpu_copies) {
            if (gp.kind != GpuCopyKind::Fermi2DBlit && gp.kind != GpuCopyKind::DmaImageCopy) continue;
            if (gp.src_va == 0 || gp.dst_va == 0 || gp.src_va == gp.dst_va) continue;
            uint32_t sw = 0, sh = 0, dw = 0, dh = 0;
            for (const auto& q : passes) {
                if (q.zeta_va == gp.src_va && q.zeta_width >= 16u && q.zeta_height >= 16u) {
                    sw = q.zeta_width;
                    sh = q.zeta_height;
                }
                if (q.zeta_va == gp.dst_va && q.zeta_width >= 16u && q.zeta_height >= 16u) {
                    dw = q.zeta_width;
                    dh = q.zeta_height;
                }
            }
            if (sw > 0u && dw > 0u && (sw != dw || sh != dh)) {
                const uint32_t sc = GobPaddedDimScore(sw, sh, dw, dh, 4u);
                if (sc < 256u) {
                    const uint32_t tw = sw < dw ? sw : dw;
                    const uint32_t th = sh < dh ? sh : dh;
                    for (auto& q : passes) {
                        if ((q.zeta_va == gp.src_va && q.zeta_width == sw && q.zeta_height == sh) ||
                            (q.zeta_va == gp.dst_va && q.zeta_width == dw && q.zeta_height == dh)) {
                            q.zeta_width = static_cast<uint16_t>(tw);
                            q.zeta_height = static_cast<uint16_t>(th);
                        }
                    }
                }
            }
        }
    }
    // Persist depth_pool_ slots across frames (by zeta_va) so the 38 MiB 3072x3072x3 sun shadow array
    // is NEVER destroyed and re-allocated when pass order shifts!
    constexpr uint32_t kMaxNormalDepthSlots = kMaxDepthSlots - 1u;
    const uint32_t depth_scan_lim = (depth_pool_active_ < kMaxNormalDepthSlots)
                                        ? depth_pool_active_ : kMaxNormalDepthSlots;
    auto is_square_depth_array_slot = [](const DepthSlot& dl, uint32_t zw, uint32_t zh, VkFormat fmt) {
        return dl.zeta_va != 0 && dl.width == zw && dl.height == zh && dl.vk_fmt == fmt &&
               dl.mip_levels == 1u && dl.layers <= 8u && dl.layer_mip_views.empty();
    };
    auto matches_prereg_depth_array = [&](const PassBatch& p, uint32_t zw, uint32_t zh) {
        for (uint32_t s = 0; s < depth_scan_lim; ++s) {
            const auto& dl = depth_pool_[s];
            if ((dl.vk_fmt == VK_FORMAT_D16_UNORM || dl.layers > 8u || dl.mip_levels > 1u) && dl.layer_stride > 0 &&
                p.zeta_va >= dl.zeta_va &&
                p.zeta_va < dl.zeta_va + static_cast<uint64_t>(dl.layers) * dl.layer_stride) {
                const uint64_t diff = p.zeta_va - dl.zeta_va;
                const uint32_t rem = static_cast<uint32_t>(diff % dl.layer_stride);
                for (uint32_t m = 0; m < dl.mip_levels && m < 8u; ++m) {
                    const uint32_t mw = (dl.width >> m) > 0u ? (dl.width >> m) : 1u;
                    const uint32_t mh = (dl.height >> m) > 0u ? (dl.height >> m) : 1u;
                    if (rem == dl.mip_offsets[m] && zw == mw && zh == mh) return true;
                }
            }
        }
        return false;
    };
    // Pre-pass: refine layer_stride via GCD across all square depth-only passes on this frame
    // (preferring the lowest base.zeta_va) before rewriting any pass zeta_va/zeta_layer.
    struct FrameDepthBase {
        uint64_t zeta_va = 0;
        uint64_t layer_stride = 0;
        uint32_t width = 0;
        uint32_t height = 0;
        VkFormat vk_fmt = VK_FORMAT_UNDEFINED;
    };
    constexpr uint32_t kMaxFrameDepthBases = 32u;
    FrameDepthBase frame_depth_bases[kMaxFrameDepthBases]{};
    uint32_t frame_depth_base_count = 0u;
    for (const auto& p : passes) {
        if (p.zeta_va == 0 || p.HasAnyColorRt()) continue;
        uint32_t zw = 0, zh = 0;
        VkFormat want_dfmt = VK_FORMAT_UNDEFINED;
        calc_depth_shape(p, zw, zh, want_dfmt);
        if (zw < 1024u || zh < 1024u || zw != zh) continue;
        if (matches_prereg_depth_array(p, zw, zh)) continue;
        const uint64_t min_stride = MinDepthArrayLayerStride(zw, zh, want_dfmt);
        int best_s = -1;
        uint64_t best_va = UINT64_MAX;
        uint64_t best_stride = 0;
        for (uint32_t s = 0; s < depth_scan_lim; ++s) {
            const auto& dl = depth_pool_[s];
            if (!is_square_depth_array_slot(dl, zw, zh, want_dfmt)) continue;
            if (dl.image == VK_NULL_HANDLE || dl.zeta_va >= p.zeta_va) continue;
            uint64_t cand_stride = 0;
            if (!TryRefineDepthLayerStride(dl.layer_stride, p.zeta_va - dl.zeta_va, min_stride,
                                           p.zeta_layer, MaxUsedDepthLayer(dl.layer_used_mask), cand_stride)) {
                continue;
            }
            if (dl.zeta_va < best_va) {
                best_va = dl.zeta_va;
                best_s = static_cast<int>(s);
                best_stride = cand_stride;
            }
        }
        if (best_s >= 0) {
            auto& dl = depth_pool_[best_s];
            if (best_stride != dl.layer_stride) {
                if (dl.layer_stride != 0ull) {
                    const uint64_t old_stride = dl.layer_stride;
                    dl.layer_used_mask = RescaleDepthLayerMask(dl.layer_used_mask, old_stride / best_stride);
                    dl.ever_layer_used_mask = RescaleDepthLayerMask(dl.ever_layer_used_mask, old_stride / best_stride);
                    platform::Log("gpu_rec: refined depth_pool_[%d] va=0x%llx %ux%u layer_stride 0x%llx -> 0x%llx (diff=0x%llx)",
                                  best_s, static_cast<unsigned long long>(dl.zeta_va), zw, zh,
                                  static_cast<unsigned long long>(old_stride),
                                  static_cast<unsigned long long>(best_stride),
                                  static_cast<unsigned long long>(p.zeta_va - dl.zeta_va));
                }
                dl.layer_stride = best_stride;
            }
            continue;
        }
        // Track cold-start clusters on this frame so out-of-order layers refine via GCD before allocation.
        int best_fb = -1;
        uint64_t best_fb_va = UINT64_MAX;
        uint64_t best_fb_stride = 0;
        for (uint32_t fi = 0; fi < frame_depth_base_count; ++fi) {
            const auto& fb = frame_depth_bases[fi];
            if (fb.width != zw || fb.height != zh || fb.vk_fmt != want_dfmt || fb.zeta_va >= p.zeta_va) continue;
            uint64_t cand_stride = 0;
            if (!TryRefineDepthLayerStride(fb.layer_stride, p.zeta_va - fb.zeta_va, min_stride,
                                           p.zeta_layer, 0u, cand_stride)) {
                continue;
            }
            if (fb.zeta_va < best_fb_va) {
                best_fb_va = fb.zeta_va;
                best_fb = static_cast<int>(fi);
                best_fb_stride = cand_stride;
            }
        }
        if (best_fb >= 0) {
            frame_depth_bases[best_fb].layer_stride = best_fb_stride;
        } else if (frame_depth_base_count < kMaxFrameDepthBases) {
            bool exists = false;
            for (uint32_t fi = 0; fi < frame_depth_base_count; ++fi) {
                if (frame_depth_bases[fi].zeta_va == p.zeta_va &&
                    frame_depth_bases[fi].width == zw &&
                    frame_depth_bases[fi].height == zh &&
                    frame_depth_bases[fi].vk_fmt == want_dfmt) {
                    exists = true;
                    break;
                }
            }
            if (!exists) {
                frame_depth_bases[frame_depth_base_count++] = {p.zeta_va, 0ull, zw, zh, want_dfmt};
            }
        }
    }
    for (uint32_t s = 0; s < depth_pool_active_; ++s) {
        depth_pool_[s].layer_used_mask = 0;
    }
    DepthPlan<kMaxDepthSlots> depth_plan;
    for (auto& p : passes) {
        if (p.zeta_va == 0) continue;
        uint32_t zw = 0, zh = 0;
        VkFormat want_dfmt = VK_FORMAT_UNDEFINED;
        calc_depth_shape(p, zw, zh, want_dfmt);
        uint32_t zl = p.zeta_layers >= 1u ? p.zeta_layers : 1u;
        if (static_cast<uint32_t>(p.zeta_layer) + 1u > zl) zl = static_cast<uint32_t>(p.zeta_layer) + 1u;
        if (!p.rt_is_volume && p.rt_depth >= 2u && p.rt_depth <= 8u && p.rt_depth > zl) zl = p.rt_depth;
        int found = -1;
        // 0. Match any pre-registered GPU multi-layer / multi-mip depth array (e.g. 512x512x101 4-mip Z16 static world shadows
        //    or 1600x1600x3 D16 CSM cascades)
        for (uint32_t s = 0; s < depth_pool_active_; ++s) {
            const auto& dl = depth_pool_[s];
            if (dl.vk_fmt == want_dfmt && (dl.vk_fmt == VK_FORMAT_D16_UNORM || dl.layers > 8u || dl.mip_levels > 1u) && dl.layer_stride > 0 &&
                p.zeta_va >= dl.zeta_va &&
                p.zeta_va < dl.zeta_va + static_cast<uint64_t>(dl.layers) * dl.layer_stride) {
                const uint64_t diff = p.zeta_va - dl.zeta_va;
                const uint32_t lyr = static_cast<uint32_t>(diff / dl.layer_stride);
                const uint32_t rem = static_cast<uint32_t>(diff % dl.layer_stride);
                for (uint32_t m = 0; m < dl.mip_levels && m < 8u; ++m) {
                    const uint32_t mw = (dl.width >> m) > 0u ? (dl.width >> m) : 1u;
                    const uint32_t mh = (dl.height >> m) > 0u ? (dl.height >> m) : 1u;
                    if (rem == dl.mip_offsets[m] && zw == mw && zh == mh) {
                        p.zeta_va = dl.zeta_va;
                        p.zeta_layer = static_cast<uint16_t>(lyr);
                        p.zeta_mip = static_cast<uint8_t>(m);
                        found = static_cast<int>(s);
                        break;
                    }
                }
                if (found >= 0) break;
            }
        }
        // Prefer the lowest covering base.zeta_va <= p.zeta_va for square depth-only shadow arrays
        // so orphaned sub-layer slots never steal cascades from the parent array slot.
        if (found < 0 && !p.HasAnyColorRt() && zw >= 1024u && zh >= 1024u && zw == zh) {
            const uint64_t min_stride = MinDepthArrayLayerStride(zw, zh, want_dfmt);
            uint64_t best_va = UINT64_MAX;
            for (uint32_t s = 0; s < depth_pool_active_ && s < kMaxNormalDepthSlots; ++s) {
                const auto& dl = depth_pool_[s];
                if (!is_square_depth_array_slot(dl, zw, zh, want_dfmt)) continue;
                if (dl.zeta_va > p.zeta_va) continue;
                if (dl.zeta_va == p.zeta_va) {
                    if (dl.zeta_va < best_va) {
                        best_va = dl.zeta_va;
                        found = static_cast<int>(s);
                    }
                    continue;
                }
                const uint64_t diff = p.zeta_va - dl.zeta_va;
                if (diff < min_stride || diff > 64ull * 1024 * 1024) continue;
                uint64_t eff_stride = dl.layer_stride;
                if (eff_stride == 0ull) {
                    if (diff > 32ull * 1024 * 1024) continue;
                    eff_stride = diff;
                }
                if ((diff % eff_stride) == 0ull && (diff / eff_stride) + p.zeta_layer < 8ull) {
                    if (dl.zeta_va < best_va) {
                        best_va = dl.zeta_va;
                        found = static_cast<int>(s);
                    }
                }
            }
            if (found >= 0) {
                auto& dl = depth_pool_[found];
                if (p.zeta_va > dl.zeta_va) {
                    const uint64_t diff = p.zeta_va - dl.zeta_va;
                    if (dl.layer_stride == 0ull && diff <= 32ull * 1024 * 1024) {
                        dl.layer_stride = diff;
                    }
                    const uint64_t lyr = (diff / dl.layer_stride) + p.zeta_layer;
                    p.zeta_va = dl.zeta_va;
                    p.zeta_layer = static_cast<uint16_t>(lyr);
                    if (static_cast<uint32_t>(lyr) + 1u > zl) zl = static_cast<uint32_t>(lyr) + 1u;
                }
            }
        }
        const uint8_t want_dsamp = (p.msaa_samples == 2u || p.msaa_samples == 4u || p.msaa_samples == 8u) ? p.msaa_samples : 1u;
        for (uint32_t s = 0; found < 0 && s < depth_pool_active_; ++s) {
            if (depth_pool_[s].zeta_va == p.zeta_va &&
                depth_pool_[s].width == zw && depth_pool_[s].height == zh &&
                depth_pool_[s].vk_fmt == want_dfmt && depth_pool_[s].samples == want_dsamp) {
                found = static_cast<int>(s);
                break;
            }
        }
        if (found >= 0) {
            auto& dl = depth_pool_[found];
            dl.last_used_frame = cur_rt_frame;
            if (p.draw_count > 0u || p.clear_depth || p.clear_stencil) {
                dl.scheduled_render_frame = cur_rt_frame;
            }
            if (p.zeta_fmt != 0u) dl.guest_zeta_fmt = p.zeta_fmt;
            if (dl.mip_levels == 1u && dl.layers <= 8u && dl.layer_mip_views.empty()) {
                const uint32_t nl = zl > dl.layers ? zl : dl.layers;
                if (!dl.image || dl.layers < nl)
                    depth_plan.Request(static_cast<uint32_t>(found), nl);
            }
        } else {
            // Retire superseded dynamic-resolution transient depths matching or VA-overlapping this depth
            const bool new_dp_large = (zw > 256u || zh > 256u);
            const uint64_t new_dp_bpp = (want_dfmt == VK_FORMAT_D16_UNORM) ? 2ull : 4ull;
            const uint64_t new_dp_end = p.zeta_va + static_cast<uint64_t>(zw) * zh * new_dp_bpp * zl;
            for (uint32_t old = 0u; old < depth_pool_active_; ++old) {
                const auto& odl = depth_pool_[old];
                if (odl.image == VK_NULL_HANDLE || odl.zeta_va == 0 ||
                    odl.mip_levels > 1u || !odl.layer_mip_views.empty() ||
                    (odl.vk_fmt == VK_FORMAT_D16_UNORM && (odl.layers > 1u || odl.layer_stride > 0ull)) ||
                    odl.last_used_frame >= cur_rt_frame) continue;
                const bool same_va_diff_shape =
                    (odl.zeta_va == p.zeta_va &&
                     (odl.width != zw || odl.height != zh || odl.vk_fmt != want_dfmt || odl.samples != want_dsamp));
                bool va_overlap = false;
                if (!same_va_diff_shape && new_dp_large && (odl.width > 256u || odl.height > 256u) &&
                    odl.last_used_frame + 2ull < cur_rt_frame) {
                    const uint64_t old_bpp = (odl.vk_fmt == VK_FORMAT_D16_UNORM) ? 2ull : 4ull;
                    const uint64_t old_dp_end = odl.zeta_va + static_cast<uint64_t>(odl.width) * odl.height * old_bpp * odl.layers;
                    va_overlap = (odl.zeta_va < new_dp_end && old_dp_end > p.zeta_va);
                }
                if (same_va_diff_shape || va_overlap) {
                    RetireDepthSlot(old, odl.last_used_frame);
                }
            }
            const uint32_t s = AcquireDepthSlot();
            if (s < kMaxNormalDepthSlots) {
                uint64_t init_stride = 0ull;
                for (uint32_t fi = 0; fi < frame_depth_base_count; ++fi) {
                    if (frame_depth_bases[fi].zeta_va == p.zeta_va &&
                        frame_depth_bases[fi].width == zw &&
                        frame_depth_bases[fi].height == zh &&
                        frame_depth_bases[fi].vk_fmt == want_dfmt) {
                        init_stride = frame_depth_bases[fi].layer_stride;
                        break;
                    }
                }
                depth_pool_[s].zeta_va = p.zeta_va;
                depth_pool_[s].layer_stride = init_stride;
                depth_pool_[s].last_used_frame = cur_rt_frame;
                if (p.draw_count > 0u || p.clear_depth || p.clear_stencil) {
                    depth_pool_[s].scheduled_render_frame = cur_rt_frame;
                }
                // Publish only the guest identity while discovering layers.
                // No image binding can escape until Apply below.
                depth_pool_[s].width = zw;
                depth_pool_[s].height = zh;
                depth_pool_[s].vk_fmt = want_dfmt;
                depth_pool_[s].samples = want_dsamp;
                depth_pool_[s].guest_zeta_fmt = p.zeta_fmt;
                depth_plan.Request(s, zl);
            }
        }
    }
    if (depth_reservation.Pending() && !depth_plan.Contains([&](uint32_t s, uint32_t layers) {
            const auto& dl = depth_pool_[s];
            return depth_reservation.Matches(dl.zeta_va, dl.width, dl.height, layers, dl.vk_fmt);
        })) {
        // Layer discovery or alias resolution changed the request.
        depth_reservation.Reset();
    }
    depth_plan.Apply([&](uint32_t s) {
        const auto& dl = depth_pool_[s];
        return uint64_t{dl.width} * dl.height * (dl.vk_fmt == VK_FORMAT_D16_UNORM ? 2u : 8u);
    }, [&](uint32_t s, uint32_t layers) {
        auto& dl = depth_pool_[s];
        if (!EnsureDepthSlot(s, dl.width, dl.height, layers, dl.vk_fmt, &depth_reservation, dl.samples)) {
            // Do not leave a slot with a guest identity but no backing.
            RetireDepthSlot(s, cur_rt_frame);
        }
    });
    depth_reservation.Reset();
    // Absorb/retire orphaned same-shape depth_pool_ sub-slots covered by a live parent shadow array.
    for (uint32_t b = 0u; b < depth_pool_active_ && b < kMaxNormalDepthSlots; ++b) {
        const auto& base = depth_pool_[b];
        if (base.image == VK_NULL_HANDLE || base.zeta_va == 0 || base.last_used_frame != cur_rt_frame ||
            base.layers < 2u || base.layers > 8u || base.layer_stride == 0ull ||
            base.mip_levels != 1u || !base.layer_mip_views.empty() ||
            base.width < 1024u || base.height < 1024u || base.width != base.height) {
            continue;
        }
        const uint64_t span = static_cast<uint64_t>(base.layers) * base.layer_stride;
        for (uint32_t sub = 0u; sub < depth_pool_active_ && sub < kMaxNormalDepthSlots; ++sub) {
            if (sub == b) continue;
            const auto& odl = depth_pool_[sub];
            if (odl.zeta_va == 0 || odl.last_used_frame >= cur_rt_frame ||
                odl.width != base.width || odl.height != base.height || odl.vk_fmt != base.vk_fmt ||
                odl.mip_levels != 1u || !odl.layer_mip_views.empty()) {
                continue;
            }
            if (odl.zeta_va > base.zeta_va &&
                (odl.zeta_va - base.zeta_va) < span &&
                ((odl.zeta_va - base.zeta_va) % base.layer_stride) == 0ull) {
                platform::Log("gpu_rec: absorbed orphaned depth_pool_[%u] va=0x%llx %ux%ux%u into slot=%u va=0x%llx (L=%u lstr=0x%llx)",
                              sub, static_cast<unsigned long long>(odl.zeta_va),
                              odl.width, odl.height, odl.layers,
                              b, static_cast<unsigned long long>(base.zeta_va),
                              base.layers, static_cast<unsigned long long>(base.layer_stride));
                RetireDepthSlot(sub, odl.last_used_frame);
            }
        }
    }
    // Pre-register depth_pool_ destinations of GPU-to-GPU depth copies/downsamples (e.g. 2095x1179 -> 368x202
    // Hi-Z occlusion depth target sampled by compute shaders without ever being bound as a 3D pass zeta_va).
    if (gpu_copies != nullptr) {
        constexpr uint32_t kMaxNormalDepthSlots = kMaxDepthSlots - 1u;
        for (const auto& gp : *gpu_copies) {
            if (gp.kind != GpuCopyKind::Fermi2DBlit && gp.kind != GpuCopyKind::DmaImageCopy) continue;
            if (gp.src_va == 0 || gp.dst_va == 0 || gp.dst_va == gp.src_va) continue;
            if (gp.dst_w < 16u || gp.dst_h < 16u || gp.dst_w > kMaxRtDimW || gp.dst_h > kMaxRtDimH) continue;
            int src_d = -1;
            int best_src_rank = -1;
            uint32_t best_src_score = UINT32_MAX;
            for (uint32_t ds = 0; ds < depth_pool_active_; ++ds) {
                const auto& dl = depth_pool_[ds];
                if (dl.image == VK_NULL_HANDLE || dl.zeta_va != gp.src_va ||
                    dl.vk_fmt != VK_FORMAT_D32_SFLOAT_S8_UINT) continue;
                const uint32_t sc = (gp.src_w > 0u && gp.src_h > 0u)
                                        ? GobPaddedDimScore(dl.width, dl.height, gp.src_w, gp.src_h, 4u)
                                        : 0u;
                const int rank = (dl.last_used_frame == cur_rt_frame ? 2 : 0) + (sc < 256u ? 1 : 0);
                if (src_d < 0 || rank > best_src_rank || (rank == best_src_rank && sc < best_src_score)) {
                    src_d = static_cast<int>(ds);
                    best_src_rank = rank;
                    best_src_score = sc;
                }
            }
            if (src_d < 0) continue;
            // Match unpadded DRS source dimensions on 1:1 depth copies so CmdCopyImage stays exact.
            uint32_t want_dst_w = gp.dst_w;
            uint32_t want_dst_h = gp.dst_h;
            if (gp.src_w == gp.dst_w && gp.src_h == gp.dst_h &&
                GobPaddedDimScore(depth_pool_[src_d].width, depth_pool_[src_d].height, gp.src_w, gp.src_h, 4u) < 256u) {
                want_dst_w = depth_pool_[src_d].width;
                want_dst_h = depth_pool_[src_d].height;
            }
            int dst_d = -1;
            // Prefer a 3D pass depth slot already bound on THIS frame (e.g. unpadded 854x480 DRS
            // viewport while Tegra block-linear copy reports GOB-aligned 864x480) before matching
            // any older GOB-padded slot.
            for (uint32_t ds = 0; ds < depth_pool_active_; ++ds) {
                const auto& dl = depth_pool_[ds];
                if (dl.image != VK_NULL_HANDLE && dl.zeta_va == gp.dst_va &&
                    dl.last_used_frame == cur_rt_frame &&
                    GobPaddedDimScore(dl.width, dl.height, gp.dst_w, gp.dst_h, 4u) < 256u) {
                    dst_d = static_cast<int>(ds);
                    break;
                }
            }
            if (dst_d < 0) {
                for (uint32_t ds = 0; ds < depth_pool_active_; ++ds) {
                    if (depth_pool_[ds].image != VK_NULL_HANDLE && depth_pool_[ds].zeta_va == gp.dst_va &&
                        depth_pool_[ds].width == want_dst_w && depth_pool_[ds].height == want_dst_h) {
                        dst_d = static_cast<int>(ds);
                        depth_pool_[ds].last_used_frame = cur_rt_frame;
                        depth_pool_[ds].scheduled_render_frame = cur_rt_frame;
                        break;
                    }
                }
            }
            if (dst_d >= 0) continue;
            const uint32_t s = AcquireDepthSlot();
            if (s < kMaxNormalDepthSlots) {
                depth_pool_[s].zeta_va = gp.dst_va;
                depth_pool_[s].layer_stride = 0;
                depth_pool_[s].last_used_frame = cur_rt_frame;
                depth_pool_[s].scheduled_render_frame = cur_rt_frame;
                depth_pool_[s].guest_zeta_fmt = depth_pool_[src_d].guest_zeta_fmt;
                if (EnsureDepthSlot(s, want_dst_w, want_dst_h, 1u)) {
                    depth_pool_[s].tex.gpu_va = gp.dst_va;
                    depth_pool_[s].tex_array.gpu_va = gp.dst_va;
                }
            }
        }
    }

    auto flush_cb = [&]() {
        if (!cb_open) return;
        tex_cache_.FlushAstcBatch(upload_cb_);
        tex_cache_.FlushStaging();
        const auto end_upload = ctx_->EndCommandBuffer(upload_cb_);
        if (end_upload != VK_SUCCESS) VkContext::StopOnGpuError("end texture upload", end_upload);
        ctx_->ResetFence(fence_);
        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &upload_cb_;
        ctx_->LockQueue();
        const VkResult up_qr = ctx_->QueueSubmit(ctx_->graphics_queue, 1, &si, fence_);
        ctx_->UnlockQueue();
        if (up_qr != VK_SUCCESS) VkContext::StopOnGpuError("submit texture upload", up_qr);
        ctx_->WaitFence(fence_);
        cb_open = false;
        tex_cache_.ResetStagingForSlot(cur_slot_);
    };
    auto flush_cb_async = [&]() {
        if (!cb_open) return;
        tex_cache_.FlushAstcBatch(upload_cb_);
        tex_cache_.FlushStaging();
        const auto end_upload = ctx_->EndCommandBuffer(upload_cb_);
        if (end_upload != VK_SUCCESS) VkContext::StopOnGpuError("end texture upload", end_upload);
        // Defer submission into RecordAndSubmit's single vkQueueSubmit ({upload_cb_, primary_cb_}):
        // zero extra AGC submissions and zero CPU fence stalls!
        has_pending_upload_cb_ = true;
        cb_open = false;
    };

    // Per-frame direct-mapped TIC cache (4096 slots): epoch-stamped for zero memset cost
    struct TicFrameSlot {
        uint64_t pool_va;
        uint32_t tic_idx;
        uint32_t epoch;
        const CachedTexture* tex;
    };
    static TicFrameSlot s_tic_cache[4096];
    static uint32_t s_frame_cache_epoch = 0;
    struct TscFrameSlot {
        uint64_t pool_va;
        uint32_t tsc_idx;
        uint32_t epoch;
        uint64_t sampler;
    };
    static TscFrameSlot s_tsc_cache[1024];
    // SsboArena reaping and LRU trimming ran at the top of ResolveDrawTextures.

    struct SsboFrameSlot {
        uint64_t gva;
        uint64_t hva;
        uint32_t want_sz;
        uint32_t hsz;
        uint32_t epoch;
        uint32_t pool_epoch;
        uint32_t gw_add_epoch;
        uint8_t is_written;
        uint8_t probed;
        uint8_t clamped_ro;
    };
    static SsboFrameSlot s_ssbo_cache[1024];
    if (++s_frame_cache_epoch == 0) {
        std::memset(s_tic_cache, 0, sizeof(s_tic_cache));
        std::memset(s_tsc_cache, 0, sizeof(s_tsc_cache));
        std::memset(s_ssbo_cache, 0, sizeof(s_ssbo_cache));
        s_frame_cache_epoch = 1;
    }
#ifndef MARIACHII_PUBLIC_BUILD
    {
        static uint32_t s_last_resolve_pol_gen = 0u;
        const uint32_t cur_pol_gen = hot::GlobalHotLoader().ActiveGen(hot::HotSlot::ResolvePolicy);
        if (cur_pol_gen != s_last_resolve_pol_gen) {
            s_last_resolve_pol_gen = cur_pol_gen;
            if (++desc_cache_epoch_ == 0u) desc_cache_epoch_ = 1u;
        }
    }
#endif

    const uint64_t t_rt_dep = prof_tex ? TexProfNowNs() : 0ull;
    const uint32_t prev_tex_gen = tex_cache_.Generation();
    tex_cache_.SetFrame(static_cast<uint32_t>(gpu_submit_seq_));
    if (tex_cache_.VramBytes() > tex_cache_.SoftVramBudgetBytes()) {
        tex_cache_.EvictIfNeeded();
    }
    if (tex_cache_.Generation() != prev_tex_gen) {
        if (++desc_cache_epoch_ == 0) desc_cache_epoch_ = 1;
    }
    const uint64_t t_evicted = TexProfNowNs();
    uint64_t const_join_ns = 0;
    if (overlap_const_with_compute) {
        JoinBgSsboRefresh();
    } else if (constants_ready) {
        const uint64_t cj0 = TexProfNowNs();
        FinishConstantSnapshot();
        const_join_ns = TexProfNowNs() - cj0;
    }
    const uint64_t t_tex_rt = TexProfNowNs();
    deferred_cbufs_.clear();
    const bool parallel_def_cb = (translate_span_ts != nullptr && n >= 64u);
    job_parallel_def_cb_ = parallel_def_cb && !constants_ready;
    if (parallel_def_cb) {
        if (!constants_ready) PrepareDeferredConstants(draws, draw_res);
    } else {
        struct DefCbHashSlot {
            uint64_t gva;
            uint64_t host_va;
            uint32_t sz;
            uint32_t epoch;
        };
        static constexpr uint32_t kDefCbHashSlots = 4096u;
        static DefCbHashSlot s_def_cb_hash[kDefCbHashSlots];
        static uint32_t s_def_cb_epoch = 0;
        if (++s_def_cb_epoch == 0) {
            std::memset(s_def_cb_hash, 0, sizeof(s_def_cb_hash));
            s_def_cb_epoch = 1;
        }
        uint32_t def_last_pid = 0;
        const shader::CompiledPipeline* def_last_cp = nullptr;
        uint64_t def_last_gva[3][18]{};
        uint64_t def_last_hva[3][18]{};
        uint32_t def_last_sz[3][18]{};
        uint32_t ind_cnt = 0;
        for (size_t di = 0; di < n; ++di) {
            const auto& d = draws[di];
            auto& dr = draw_res[di];
            if (dr.indirect_gpu_va != 0 && ind_cnt < kMaxIndirectDraws) {
                indirect_draw_buf_[ind_cnt++] = static_cast<uint32_t>(di);
            }
            if (__builtin_expect(d.pipeline_id != 0 && dr.tess != nullptr, 0)) {
                DrawTessInfo* ti = dr.tess;
                const uint32_t tp0 = ti->cb_guest_mask[0] & ~ti->cb_valid_mask[0];
                const uint32_t tp1 = ti->cb_guest_mask[1] & ~ti->cb_valid_mask[1];
                if ((tp0 | tp1) != 0u) {
                    const shader::CompiledPipeline* cp = (d.pipeline_id == def_last_pid)
                                                             ? def_last_cp
                                                             : pipe_cache_.FindById(d.pipeline_id);
                    def_last_pid = d.pipeline_id;
                    def_last_cp = cp;
                    if (cp != nullptr) {
                        for (uint32_t ts = 0u; ts < 2u; ++ts) {
                            uint32_t dm = (ti->cb_guest_mask[ts] & ~ti->cb_valid_mask[ts]) & cp->cbuf_need_mask[3u + ts];
                            while (dm != 0u) {
                                const uint32_t sl = static_cast<uint32_t>(__builtin_ctz(dm));
                                dm &= dm - 1u;
                                const uint64_t gva = ti->cb_guest_va[ts][sl];
                                if (gva < 0x100000ull) continue;
                                uint32_t sz = ti->cb_size[ts][sl] ? ti->cb_size[ts][sl] : 256u;
                                const uint32_t need = cp->cbuf_need_sizes[3u + ts][sl];
                                if (need > 0u && need < sz) {
                                    uint32_t al = (need + 255u) & ~255u;
                                    if (al < 256u) al = 256u;
                                    if (al < sz) sz = al;
                                }
                                void* dcpu = nullptr;
                                uint64_t hva = 0ull;
                                if (ubo_ring_.AllocateSlot(cur_ubo_slot_, sz, 256u, &dcpu, &hva)) {
                                    deferred_cbufs_.push_back({gva, sz, static_cast<uint8_t*>(dcpu), hva});
                                    ti->cb_host_va[ts][sl] = hva;
                                    ti->cb_size[ts][sl] = sz;
                                    ti->cb_valid_mask[ts] |= (1u << sl);
                                }
                            }
                        }
                    }
                }
            }
            if (d.pipeline_id == 0 || dr.cbufs == nullptr || dr.cbufs->owner_draw != di) continue;
            DrawCbufBlock* blk = dr.cbufs;
            const uint32_t pend0 = blk->guest_mask[0] & ~blk->valid_mask[0];
            const uint32_t pend1 = blk->guest_mask[1] & ~blk->valid_mask[1];
            const uint32_t pend2 = blk->guest_mask[2] & ~blk->valid_mask[2];
            if ((pend0 | pend1 | pend2) == 0u) continue;
            const shader::CompiledPipeline* cp = (d.pipeline_id == def_last_pid)
                                                     ? def_last_cp
                                                     : pipe_cache_.FindById(d.pipeline_id);
            def_last_pid = d.pipeline_id;
            def_last_cp = cp;
            if (cp == nullptr) continue;
            const uint32_t st_end = (pend2 != 0u) ? 3u : 2u;
            for (uint32_t st = 0; st < st_end; ++st) {
                uint32_t dm = (blk->guest_mask[st] & ~blk->valid_mask[st]) & cp->cbuf_need_mask[st];
                while (dm != 0) {
                    const uint32_t sl = static_cast<uint32_t>(__builtin_ctz(dm));
                    dm &= dm - 1u;
                    auto& ce = blk->Entry(st, sl);
                    const uint64_t gva = ce.guest_va;
                    if (gva < 0x100000ull) continue;
                    uint32_t sz = ce.size ? ce.size : 256u;
                    const uint32_t need = cp->cbuf_need_sizes[st][sl];
                    if (need > 0 && need < sz) {
                        uint32_t al = (need + 255u) & ~255u;
                        if (al < 256u) al = 256u;
                        if (al < sz) sz = al;
                    }
                    if (gva == def_last_gva[st][sl] && sz <= def_last_sz[st][sl] && def_last_hva[st][sl] != 0) {
                        ce.host_va = def_last_hva[st][sl];
                        ce.size = def_last_sz[st][sl];
                        blk->valid_mask[st] |= (1u << sl);
                        continue;
                    }
                    const uint32_t hslot = static_cast<uint32_t>(((gva >> 8) * 0x9e3779b9u) >> 20) & (kDefCbHashSlots - 1u);
                    uint64_t hva = 0;
                    uint32_t hsz = sz;
                    bool hit = false;
                    for (uint32_t pr = 0; pr < 16u; ++pr) {
                        const uint32_t s = (hslot + pr) & (kDefCbHashSlots - 1u);
                        auto& he = s_def_cb_hash[s];
                        if (he.epoch == s_def_cb_epoch && he.gva == gva) {
                            if (he.sz >= sz) {
                                hva = he.host_va;
                                hsz = he.sz;
                            } else {
                                void* dcpu = nullptr;
                                if (ubo_ring_.AllocateSlot(cur_ubo_slot_, sz, 256u, &dcpu, &hva)) {
                                    deferred_cbufs_.push_back({gva, sz, static_cast<uint8_t*>(dcpu), hva});
                                    he.host_va = hva;
                                    he.sz = sz;
                                    hsz = sz;
                                }
                            }
                            hit = true;
                            break;
                        }
                        if (he.epoch != s_def_cb_epoch) {
                            void* dcpu = nullptr;
                            if (ubo_ring_.AllocateSlot(cur_ubo_slot_, sz, 256u, &dcpu, &hva)) {
                                deferred_cbufs_.push_back({gva, sz, static_cast<uint8_t*>(dcpu), hva});
                                he = {gva, hva, sz, s_def_cb_epoch};
                                hsz = sz;
                            }
                            hit = true;
                            break;
                        }
                    }
                    if (!hit) {
                        void* dcpu = nullptr;
                        if (ubo_ring_.AllocateSlot(cur_ubo_slot_, sz, 256u, &dcpu, &hva)) {
                            deferred_cbufs_.push_back({gva, sz, static_cast<uint8_t*>(dcpu), hva});
                            hsz = sz;
                        }
                    }
                    if (hva != 0) {
                        ce.host_va = hva;
                        ce.size = hsz;
                        blk->valid_mask[st] |= (1u << sl);
                        def_last_gva[st][sl] = gva;
                        def_last_hva[st][sl] = hva;
                        def_last_sz[st][sl] = hsz;
                    }
                }
            }
        }
        indirect_draw_count_.store(ind_cnt, std::memory_order_relaxed);
    }

    if (!overlap_const_with_compute && translate_span_ts != nullptr) {
        size_t rw = 0;
        for (size_t k = 0; k < ro_ssbo_indices_.size(); ++k) {
            const uint32_t i = ro_ssbo_indices_[k];
            if (i >= ssbo_entries_.size() || ssbo_entries_[i].gpu_written) continue;
            auto& e = ssbo_entries_[i];
            if (e.last_used_frame + 30u < cur_frame32) {
                e.in_active_ro = false;
                continue;
            }
            ro_ssbo_indices_[rw++] = i;
            if (e.last_checked_frame != cur_frame32 && e.last_used_frame + 15u >= cur_frame32) {
                if (e.size >= 262144u && large_ssbo_count_ < kMaxLargeSsbos) {
                    large_ssbo_changed_[large_ssbo_count_].store(0, std::memory_order_relaxed);
                    large_ssbo_indices_[large_ssbo_count_++] = i;
                } else {
                    ssbo_refresh_indices_.push_back(i);
                }
            }
        }
        ro_ssbo_indices_.resize(rw);
    }
    dirty_pitch_count_ = 0;
    if (tex_cache_.HasDirtyPitchTracked()) {
        if (translate_span_ts != nullptr) {
            auto pitch_dirty_cb = [](uint64_t cpu_va, uint64_t sz, void* u) -> bool {
                return static_cast<const ParallelRecorder*>(u)->IsDirtyPageRange(cpu_va, sz);
            };
            dirty_pitch_count_ = tex_cache_.CollectActiveDirtyPitchR8(
                dirty_pitch_jobs_, kMaxDirtyPitchJobs, fastmem_base, translate_va, user,
                translate_span, HasDirtyPageTracking() ? +pitch_dirty_cb : nullptr, this,
                translate_span_ts);
            for (uint32_t fi = 0; fi < dirty_pitch_count_; ++fi) {
                dirty_pitch_min_y_[fi].store(UINT32_MAX, std::memory_order_relaxed);
                dirty_pitch_max_y_[fi].store(0u, std::memory_order_relaxed);
            }
        } else {
            struct LazyCbCtx { decltype(ensure_cb)* fn; VkCommandBuffer cb; } lctx{&ensure_cb, upload_cb_};
            auto get_cb = [](void* u) -> VkCommandBuffer {
                auto* c = static_cast<LazyCbCtx*>(u);
                (*c->fn)();
                return c->cb;
            };
            bool st_full = false;
            tex_cache_.RefreshAllDirtyPitchR8(get_cb, &lctx, fastmem_base, translate_va, user, &st_full, translate_span);
            if (st_full && cb_open) {
                flush_cb();
                tex_cache_.RefreshAllDirtyPitchR8(get_cb, &lctx, fastmem_base, translate_va, user, &st_full, translate_span);
            }
        }
    }
    // The serial resolver must finish all transfers in this dispatch.
    if (publish_geometry && !constants_ready) publish_geometry(user);
    const uint64_t t_tex_cb_col = prof_tex ? TexProfNowNs() : 0ull;
    const size_t prof_ro_cnt = ssbo_refresh_indices_.size();
    const uint32_t prof_lrg_cnt = large_ssbo_count_;
    uint32_t prof_ro_lt4k = 0u;
    size_t prof_vtx_n = pending_vtx_copies_.size();
    uint64_t prof_vtx_bytes = 0u;
    if (prof_tex) {
        for (const auto& vc : pending_vtx_copies_) prof_vtx_bytes += vc.sz;
        for (uint32_t ri : ssbo_refresh_indices_) {
            if (ri < ssbo_entries_.size() && ssbo_entries_[ri].size < 4096u) ++prof_ro_lt4k;
        }
        std::memset(job_prof_w0_ns_, 0, sizeof(job_prof_w0_ns_));
        std::memset(job_prof_par_w0_ns_, 0, sizeof(job_prof_par_w0_ns_));
    }
    if (overlap_const_with_compute) {
        ssbo_refresh_indices_.clear();
        large_ssbo_count_ = 0;
    }
    bool constants_already_joined = false;
    job_prof_tex_ = prof_tex;
    if (job_parallel_def_cb_ || !pending_vtx_copies_.empty() || !deferred_cbufs_.empty() ||
        !ssbo_refresh_indices_.empty() || large_ssbo_count_ > 0 || dirty_pitch_count_ > 0) {
        if (constant_snapshot_active_) {
            const uint64_t cj0 = TexProfNowNs();
            FinishConstantSnapshot();
            const_join_ns += TexProfNowNs() - cj0;
            constants_already_joined = true;
        }
        job_fastmem_ = fastmem_base;
        job_translate_span_ts_ = translate_span_ts;
        job_translate_user_ = user;
        job_cur_frame_ = cur_frame32;
        if (translate_span_ts != nullptr) {
            next_vtx_cp_.store(0, std::memory_order_relaxed);
            next_def_cb_.store(0, std::memory_order_relaxed);
            next_ssbo_ref_.store(0, std::memory_order_relaxed);
            large_copy_done_.store(0, std::memory_order_relaxed);
            job_ssbo_copy_bytes_.store(0, std::memory_order_relaxed);
            job_ssbo_skip_bytes_.store(0, std::memory_order_relaxed);
            DispatchWorkers(WorkerJobKind::CopyCbufsAndRefreshSsbos, kMaxWorkers);
            ssbo_copy_bytes_ += job_ssbo_copy_bytes_.load(std::memory_order_relaxed);
            ssbo_skip_bytes_ += job_ssbo_skip_bytes_.load(std::memory_order_relaxed);
            if (dirty_pitch_count_ > 0) {
                struct LazyCbCtx { decltype(ensure_cb)* fn; VkCommandBuffer cb; } lctx{&ensure_cb, upload_cb_};
                auto get_cb = [](void* u) -> VkCommandBuffer {
                    auto* c = static_cast<LazyCbCtx*>(u);
                    (*c->fn)();
                    return c->cb;
                };
                for (uint32_t fi = 0; fi < dirty_pitch_count_; ++fi) {
                    const uint32_t mn = dirty_pitch_min_y_[fi].load(std::memory_order_relaxed);
                    const uint32_t mx = dirty_pitch_max_y_[fi].load(std::memory_order_relaxed);
                    bool st_full = false;
                    tex_cache_.FinishDirtyPitchR8(dirty_pitch_jobs_[fi].entry_idx, dirty_pitch_jobs_[fi].src,
                                                  mn, mx, get_cb, &lctx, &st_full,
                                                  fastmem_base, translate_span, user);
                    if (st_full && cb_open) {
                        flush_cb();
                        tex_cache_.FinishDirtyPitchR8(dirty_pitch_jobs_[fi].entry_idx, dirty_pitch_jobs_[fi].src,
                                                      mn, mx, get_cb, &lctx, &st_full,
                                                      fastmem_base, translate_span, user);
                    }
                }
                dirty_pitch_count_ = 0;
            }
        } else {
#ifndef MARIACHII_HOST_BUILD
            bool any_serial_wb = false;
            auto flush_serial_wb = [&any_serial_wb](const uint8_t* p, size_t n) {
                if (!p || n == 0u) return;
                const uintptr_t s = reinterpret_cast<uintptr_t>(p) & ~uintptr_t{63u};
                const uintptr_t e = reinterpret_cast<uintptr_t>(p + n);
                for (uintptr_t a = s; a < e; a += 64u) {
                    _mm_clflushopt(reinterpret_cast<const void*>(a));
                }
                any_serial_wb = true;
            };
#endif
            for (const auto& vc : pending_vtx_copies_) {
                if (!vc.dst || vc.sz == 0u) continue;
                if (vc.src) std::memcpy(vc.dst, vc.src, vc.sz);
                else std::memset(vc.dst, 0, vc.sz);
#ifndef MARIACHII_HOST_BUILD
                flush_serial_wb(vc.dst, vc.sz);
#endif
            }
            for (const auto& dc : deferred_cbufs_) {
                if (!dc.dst) continue;
                uint32_t done = 0;
                while (done < dc.sz) {
                    uint64_t contig = 0;
                    const uint64_t cpu = translate_span ? translate_span(dc.gva + done, &contig, user)
                                                        : translate_va(dc.gva + done, user);
                    if (cpu < 0x100000ull || cpu >= 0x4000000000ull) break;
                    const uint32_t rem = dc.sz - done;
                    const uint32_t take = (translate_span && contig > 0)
                                              ? (rem < contig ? rem : static_cast<uint32_t>(contig))
                                              : (rem < (0x1000u - static_cast<uint32_t>((dc.gva + done) & 0xFFFu))
                                                     ? rem
                                                     : (0x1000u - static_cast<uint32_t>((dc.gva + done) & 0xFFFu)));
                    std::memcpy(dc.dst + done, fastmem_base + cpu, take);
                    done += take;
                }
                if (done < dc.sz) std::memset(dc.dst + done, 0, dc.sz - done);
#ifndef MARIACHII_HOST_BUILD
                flush_serial_wb(dc.dst, dc.sz);
#endif
            }
#ifndef MARIACHII_HOST_BUILD
            if (any_serial_wb) _mm_mfence();
#endif
        }
        if ((cur_frame32 & 31u) == 0u && fastmem_base != nullptr) {
            for (const auto& vc : pending_vtx_copies_) {
                if (vc.src >= fastmem_base && vc.sz > 0u) {
                    const uint64_t cva = static_cast<uint64_t>(vc.src - fastmem_base);
                    if (cva < 0x4000000000ull) platform::MarkGuestGpuActiveRange(cva, vc.sz);
                }
            }
        }
        pending_vtx_copies_.clear();
    }
    (void)gpu_copies;
    (void)dma_invals;
    // Drain Frame F-1 readbacks before launching ConstantSnapshot so draw UBO snapshots see F-1 results
    // and overlap on all 4 CCX-1 workers during bloom construction + RebuildImageRegistry()!
    FlushDeferredPrevDrain();
    last_resolve_fence_wait_ns_ = 0ull;
    ssbo_relocs_.clear();
    if (overlap_const_with_compute && !constant_snapshot_active_ && !constants_already_joined) {
        job_constant_plan_ = constants;
        BeginConstantSnapshot(draws, draw_res, fastmem_base, translate_span_ts, user);
    }
    // Build L1-resident bloom filters & compact active RT slot list BEFORE ResolveComputeDispatches
    // so both compute resolution and parallel graphics texture workers skip 95%+ of vol/rt/depth scans in 2 ns!
    std::memset(rt_va_bloom_, 0, sizeof(rt_va_bloom_));
    std::memset(vol_va_bloom_, 0, sizeof(vol_va_bloom_));
    std::memset(depth_va_bloom_, 0, sizeof(depth_va_bloom_));
    rt_live_count_ = 0;
    for (uint32_t s = 0; s < rt_pool_active_; ++s) {
        if (rt_pool_[s].rt_va != 0) {
            if (rt_pool_[s].rt_cpu_va == 0ull) rt_pool_[s].rt_cpu_va = translate_valid_cva(rt_pool_[s].rt_va);
            rt_live_slots_[rt_live_count_++] = static_cast<uint16_t>(s);
            BloomInsert(rt_va_bloom_, rt_pool_[s].rt_va);
        }
    }
    for (uint32_t vs = 0; vs < vol_pool_active_; ++vs) {
        if (vol_pool_[vs].gpu_va != 0) {
            if (vol_pool_[vs].cpu_va == 0ull) vol_pool_[vs].cpu_va = translate_valid_cva(vol_pool_[vs].gpu_va);
            BloomInsert(vol_va_bloom_, vol_pool_[vs].gpu_va);
            if (vol_pool_[vs].tex_type == 8u && vol_pool_[vs].array_layers == 12u) {
                BloomInsert(vol_va_bloom_, vol_pool_[vs].gpu_va + 0x84000ull);
            }
        }
    }
    for (uint32_t ds = 0; ds < depth_pool_active_; ++ds) {
        if (depth_pool_[ds].zeta_va != 0 && depth_pool_[ds].view != VK_NULL_HANDLE) {
            BloomInsert(depth_va_bloom_, depth_pool_[ds].zeta_va);
        }
    }
    RebuildImageRegistry();

    // Wait for Frame F-1 (prev_slot) before mutating ssbo_pool_ or diffing GPU-written SSBOs for Frame F:
    // Guest CPU is blocked inside PresentClientBuffer here, so committing staged single-buffered RO SSBO
    // deltas and draining Frame F-1 GPU readbacks is free of both GPU and CPU races, and guarantees
    // ResolveComputeDispatches / PreSyncActiveGpuWrittenSsbos diff against Frame F-1's exact shadow state.
    // Note: CompleteSlotFence(prev_slot) + CommitStagedSsboDeltas() + DrainCompletedSsboReadbacksForSlot(prev_slot)
    // run right after ResolveDrawTextures (in ExecutePresentOnGpuThread::on_snapped, while Guest CPU is blocked in
    // PresentClientBuffer), so PreSyncActiveGpuWrittenSsbos sees the guest's Frame F CPU writes before Frame F-1
    // GPU readbacks land in guest RAM for Frame F+1.

    const uint64_t t_tex_cbuf = TexProfNowNs();
    if (has_computes) {
        (void)VerifyCachedShaders(fastmem_base, translate_va, user, false);
        ResolveComputeDispatches(fastmem_base, *computes, translate_va, user, &cb_open, translate_span,
                                 /*defer_gw_sync=*/(ctx_->CmdUpdateBuffer != nullptr), translate_span_ts,
                                 gpu_copies, &passes);
        BeginPendingPipelineBuilds();
    }
    const uint32_t pre_draw_gw_add_epoch = ssbo_gw_add_epoch_;
    const uint64_t t_tex_comp = TexProfNowNs();
    if (constant_snapshot_active_) {
        const uint64_t cj0 = TexProfNowNs();
        FinishConstantSnapshot();
        const_join_ns += TexProfNowNs() - cj0;
    }
    const uint64_t t_after_cjoin = prof_tex ? TexProfNowNs() : 0ull;
    const uint64_t upload_compile_ns = SeparateColdBuildsFromUploads();
    // Now that all 4 CCX-1 workers are idle (constants overlapped cleanly with compute), run
    // MarkCpuDirtyEntries 4-way parallel (~40 us vs ~240 us serial) before graphics texture resolve.
    if (HasDirtyPageTracking() && (translate_span != nullptr || translate_va != nullptr)) {
        struct VaSpanWrap {
            uint64_t (*fn)(uint64_t, void*);
            void* u;
        } va_wrap{translate_va, user};
        auto fallback_span = [](uint64_t gva, uint64_t* out_contig, void* u) -> uint64_t {
            const auto* w = static_cast<const VaSpanWrap*>(u);
            if (out_contig) *out_contig = 0x1000ull - (gva & 0xFFFull);
            return w->fn(gva, w->u);
        };
        auto dirty_cb = [](uint64_t cpu_va, uint64_t sz, bool cur_only, void* u) -> bool {
            const auto* rec = static_cast<const ParallelRecorder*>(u);
            return cur_only ? rec->IsDirtyPageRangeCurFrame(cpu_va, sz)
                            : rec->IsDirtyPageRange(cpu_va, sz);
        };
        auto par_for_cb = [](uint32_t count,
                             void (*body)(uint32_t begin, uint32_t end, uint32_t wid, void* u),
                             void* body_u, void* par_u) {
            static_cast<ParallelRecorder*>(par_u)->RunParallelExact(count, kMaxWorkers, body, body_u);
        };
        if (tex_cache_.MarkCpuDirtyEntries(
                cur_tlb_epoch_,
                translate_span ? translate_span : +fallback_span,
                translate_span ? user : static_cast<void*>(&va_wrap),
                dirty_cb, this, fastmem_base,
                translate_span ? translate_va : nullptr,
                translate_span_ts,
                (translate_span_ts != nullptr) ? +par_for_cb : nullptr,
                this)) {
            if (++desc_cache_epoch_ == 0u) desc_cache_epoch_ = 1u;
        }
    }
    while (tex_cache_.HasPendingInPlaceLinear()) {
        ensure_cb();
        bool ip_full = false;
        const uint32_t ip_up = tex_cache_.UploadDirtyLinearInPlace(
            upload_cb_, fastmem_base, translate_span, translate_va, user, &ip_full);
        if (ip_full && cb_open) {
            flush_cb();
            if (ip_up == 0u) break;
        } else {
            break;
        }
    }
    const uint64_t t_after_mcd = TexProfNowNs();

    // Wake any dormant GPU-written SSBO read by a DmaBufferCopy this frame so PreSync pushes
    // fresh CPU-written source bytes into ssbo_pool_ before vkCmdCopyBuffer copies from it.
    if (gpu_copies != nullptr && !gpu_copies->empty() && !gpu_written_ssbo_indices_.empty()) {
        const uint32_t copy_cur_f = static_cast<uint32_t>(gpu_submit_seq_ + 1ull);
        for (const auto& gp : *gpu_copies) {
            if (gp.kind != GpuCopyKind::DmaBufferCopy || gp.copy_bytes == 0u || gp.src_va < 0x100000ull) continue;
            const uint64_t src_end = gp.src_va + gp.copy_bytes;
            for (const uint32_t gidx : gpu_written_ssbo_indices_) {
                if (gidx >= ssbo_entries_.size()) continue;
                auto& ge = ssbo_entries_[gidx];
                if (ge.gpu_written && ge.host_va[0] != 0ull &&
                    gp.src_va >= ge.guest_va && src_end <= ge.guest_va + ge.size) {
                    ge.last_used_frame = copy_cur_f;
                }
            }
        }
    }
    // Pre-sync active GPU-written SSBOs in parallel before texture/SSBO resolution so graphics draws
    // writing SSBOs (even when no compute dispatch touched them this frame) stay 100% parallel!
    PreSyncActiveGpuWrittenSsbos(fastmem_base, translate_va, user, translate_span, translate_span_ts);
    // Refresh the compact pre-sorted active GPU-written SSBO range table once before filtering
    // pending CPU patches and aliasing DrawCbufBlocks in parallel!
    RefreshGpuWrittenRanges();
    if ((!g_bt_scratch.upload_dsts.empty() || (gpu_copies != nullptr && !gpu_copies->empty())) &&
        !pending_cpu_ssbo_patches_.empty()) {
        // Prevent stale CPU shadow diffs from overwriting batch copy/fill results written in upload_cb_
        // or GPU-timeline copies that will actually execute on primary_cb_ (InlineBufferWrite,
        // DmaBufferClear, or DmaBufferCopy whose source is GPU-resident; CPU-staging DmaBufferCopy
        // packets are skipped on primary_cb_ and rely on PreSync patches to push guest RAM updates).
        auto& gpu_exec_dsts = presync_gpu_exec_dsts_;
        gpu_exec_dsts.clear();
        if (gpu_copies != nullptr && !gpu_copies->empty()) {
            if (gpu_exec_dsts.capacity() < gpu_copies->size()) gpu_exec_dsts.reserve(gpu_copies->size());
            for (const auto& gp : *gpu_copies) {
                if (gp.copy_bytes == 0u) continue;
                bool will_exec_on_gpu = false;
                if (gp.kind == GpuCopyKind::InlineBufferWrite || gp.kind == GpuCopyKind::DmaBufferClear) {
                    will_exec_on_gpu = true;
                } else if (gp.kind == GpuCopyKind::DmaBufferCopy) {
                    will_exec_on_gpu = (gp.skip_cpu_copy != 0u) ||
                                       (FindCoveringGpuWrittenRange(gp.src_va, gp.copy_bytes) != nullptr);
                }
                if (will_exec_on_gpu) {
                    gpu_exec_dsts.push_back({gp.dst_va, gp.dst_va + gp.copy_bytes});
                }
            }
            if (!gpu_exec_dsts.empty()) {
                std::sort(gpu_exec_dsts.begin(), gpu_exec_dsts.end(),
                          [](const GpuCopyDstRange& a, const GpuCopyDstRange& b) { return a.gva < b.gva; });
                size_t gw = 0u;
                for (size_t gi = 0u; gi < gpu_exec_dsts.size(); ++gi) {
                    const auto& r = gpu_exec_dsts[gi];
                    if (gw > 0u && r.gva <= gpu_exec_dsts[gw - 1u].end) {
                        if (r.end > gpu_exec_dsts[gw - 1u].end) gpu_exec_dsts[gw - 1u].end = r.end;
                    } else {
                        gpu_exec_dsts[gw++] = r;
                    }
                }
                gpu_exec_dsts.resize(gw);
            }
        }
        pending_cpu_ssbo_patches_.EraseIf([&](uint32_t idx, uint32_t word) {
            if (idx >= ssbo_entries_.size()) return true;
            const uint64_t address = ssbo_entries_[idx].guest_va + uint64_t(word) * 4;
            for (const auto& r : g_bt_scratch.upload_dsts) {
                if (address + 4 > r.lo && address < r.hi) return true;
            }
            auto it = std::lower_bound(gpu_exec_dsts.begin(), gpu_exec_dsts.end(), address,
                [](const auto& r, uint64_t key) { return r.end <= key; });
            return it != gpu_exec_dsts.end() && it->gva < address + 4;
        });
    }
    const uint64_t t_after_psync_only = TexProfNowNs();
    storage_timing_.presync_ns = t_after_psync_only - t_after_mcd;
    const bool check_gfx_wr_ssbo = pipe_cache_.HasAnyGraphicsSsboWrite();
    std::atomic<bool> any_draw_has_wr_ssbo{false};
    std::atomic<bool> any_dormant_cb_gw{false};
    std::vector<uint32_t> wr_ssbo_draws[kMaxWorkers];
    const bool gw_cb_ran = (!gpu_written_ranges_.empty() && n > 0u);
    if (gw_cb_ran) {
        struct CbOvlCand {
            uint32_t draw_idx;
            uint8_t is_tess;
            uint8_t stage;
            uint8_t slot;
            uint8_t pad;
        };
        std::vector<CbOvlCand> ovl_cands[kMaxWorkers];
        struct GwCbCtx {
            ParallelRecorder* self;
            const DrawPacket* draws;
            DrawResources* draw_res;
            std::vector<CbOvlCand>* ovl_cands;
            std::vector<uint32_t>* wr_draws;
            uint32_t cur_frame;
            bool check_wr_ssbo;
            std::atomic<bool>* any_draw_has_wr;
            std::atomic<bool>* any_dormant_gw;
            std::atomic<bool>* any_ovl_cand;
        } gw_ctx{this, draws.data(), draw_res.data(), ovl_cands, wr_ssbo_draws, cur_frame32, check_gfx_wr_ssbo,
                 &any_draw_has_wr_ssbo, &any_dormant_cb_gw, &any_draw_has_wr_ssbo};
        std::atomic<bool> any_ovl_cand{false};
        gw_ctx.any_ovl_cand = &any_ovl_cand;
        RunParallelFor(
            static_cast<uint32_t>(n),
            [](uint32_t begin, uint32_t end, uint32_t wid, void* u) {
                auto* c = static_cast<GwCbCtx*>(u);
                auto* self = c->self;
                const uint64_t min_g = self->gpu_written_min_g_;
                const uint64_t max_e = self->gpu_written_max_e_;
                const bool bloom_all = self->gpu_written_bloom_all_;
                const uint64_t ubo_align =
                    (self->ctx_ && self->ctx_->props.limits.minUniformBufferOffsetAlignment > 0u)
                        ? static_cast<uint64_t>(self->ctx_->props.limits.minUniformBufferOffsetAlignment)
                        : 256ull;
                uint64_t last_gva[3][18]{};
                const GpuSsboRange* last_r[3][18]{};
                uint64_t last_no_ovl_gva[3][18]{};
                uint32_t last_no_ovl_sz[3][18]{};
                uint32_t last_pid = 0;
                const shader::CompiledPipeline* last_cp = nullptr;
                bool local_has_wr = false;
                bool local_dormant_gw = false;
                bool local_ovl = false;
                auto& my_cands = c->ovl_cands[wid & (kMaxWorkers - 1u)];
                auto& my_wr_draws = c->wr_draws[wid & (kMaxWorkers - 1u)];
                std::vector<const GpuSsboRange*> tmp_ovl;
                for (uint32_t di = begin; di < end; ++di) {
                    DrawCbufBlock* blk = c->draw_res[di].cbufs;
                    DrawTessInfo* ti = c->draw_res[di].tess;
                    const bool is_owner = (blk != nullptr && blk->owner_draw == di);
                    if (!is_owner && ti == nullptr && !c->check_wr_ssbo) continue;
                    const uint32_t pid = c->draws[di].pipeline_id;
                    const shader::CompiledPipeline* cp =
                        (pid == 0u) ? nullptr : ((pid == last_pid) ? last_cp : self->pipe_cache_.FindById(pid));
                    last_pid = pid;
                    last_cp = cp;
                    if (c->check_wr_ssbo && cp != nullptr && cp->has_wr_ssbo) {
                        local_has_wr = true;
                        my_wr_draws.push_back(di);
                    }
                    if (__builtin_expect(ti != nullptr, 0)) {
                        for (uint32_t ts = 0u; ts < 2u; ++ts) {
                            uint32_t m = ti->cb_guest_mask[ts];
                            if (cp != nullptr) m &= cp->cbuf_need_mask[3u + ts];
                            while (m != 0u) {
                                const uint32_t sl = static_cast<uint32_t>(__builtin_ctz(m));
                                m &= m - 1u;
                                const uint64_t cg = ti->cb_guest_va[ts][sl];
                                const uint32_t need_cb = (ti->cb_size[ts][sl] > 0u) ? ti->cb_size[ts][sl] : 1u;
                                if (cg + need_cb > min_g && cg < max_e) {
                                    bool aliased = false;
                                    if (cg >= min_g &&
                                        (bloom_all || GwBloomMayContain(self->gpu_written_bloom_, cg & ~0xFFFFull))) {
                                        if (const GpuSsboRange* r = self->FindCoveringGpuWrittenRange(cg, need_cb);
                                            r != nullptr && !r->xfb_only) {
                                            const uint64_t off = cg - r->gva;
                                            const uint32_t avail = static_cast<uint32_t>(r->end - cg);
                                            const uint32_t eff_sz = (ti->cb_size[ts][sl] == 0u || ti->cb_size[ts][sl] > avail)
                                                                        ? avail : ti->cb_size[ts][sl];
                                            if (((r->hva + off) & (ubo_align - 1ull)) == 0ull &&
                                                self->IsValidSsboHostRange(r->hva + off, eff_sz)) {
                                                auto& ge = self->ssbo_entries_[r->entry_idx];
                                                if (!ge.cpu_no_access && ge.last_presync_frame != c->cur_frame) {
                                                    local_dormant_gw = true;
                                                }
                                                ti->cb_host_va[ts][sl] = r->hva + off;
                                                ti->cb_size[ts][sl] = eff_sz;
                                                ti->cb_valid_mask[ts] |= (1u << sl);
                                                aliased = true;
                                            }
                                        }
                                    }
                                    if (!aliased && ti->cb_size[ts][sl] > 0u && ti->cb_size[ts][sl] <= 65536u &&
                                        ti->cb_host_va[ts][sl] != 0ull) {
                                        const uint64_t pg0 = cg & ~0xFFFFull;
                                        const uint64_t pg1 = (cg + need_cb - 1ull) & ~0xFFFFull;
                                        if (bloom_all ||
                                            GwBloomMayContain(self->gpu_written_bloom_, pg0) ||
                                            (pg1 != pg0 && GwBloomMayContain(self->gpu_written_bloom_, pg1))) {
                                            self->CollectOverlappingGpuWrittenRanges(cg, need_cb, tmp_ovl);
                                            if (!tmp_ovl.empty()) {
                                                my_cands.push_back({di, 1u, static_cast<uint8_t>(ts),
                                                                    static_cast<uint8_t>(sl), 0u});
                                                local_ovl = true;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    if (!is_owner) continue;
                    const uint32_t st_end = (blk->guest_mask[2] != 0u) ? 3u : 2u;
                    for (uint32_t st = 0; st < st_end; ++st) {
                        uint32_t m = blk->guest_mask[st];
                        if (cp != nullptr) m &= cp->cbuf_need_mask[st];
                        while (m != 0u) {
                            const uint32_t sl = static_cast<uint32_t>(__builtin_ctz(m));
                            m &= m - 1u;
                            auto& ce = blk->Entry(st, sl);
                            const uint64_t cg = ce.guest_va;
                            const GpuSsboRange* r = nullptr;
                            const uint32_t need_cb = (ce.size > 0u) ? ce.size : 1u;
                            if (cg == last_gva[st][sl] &&
                                (last_r[st][sl] == nullptr || cg + need_cb <= last_r[st][sl]->end)) {
                                r = last_r[st][sl];
                            } else {
                                if (cg >= min_g && cg < max_e &&
                                    (bloom_all || GwBloomMayContain(self->gpu_written_bloom_, cg & ~0xFFFFull))) {
                                    r = self->FindCoveringGpuWrittenRange(cg, need_cb);
                                }
                                last_gva[st][sl] = cg;
                                last_r[st][sl] = r;
                            }
                            bool aliased = false;
                            if (r != nullptr && !r->xfb_only) {
                                const uint64_t off = cg - r->gva;
                                const uint32_t avail = static_cast<uint32_t>(r->end - cg);
                                const uint32_t eff_sz = (ce.size == 0u || ce.size > avail) ? avail : ce.size;
                                if (((r->hva + off) & (ubo_align - 1ull)) == 0ull &&
                                    self->IsValidSsboHostRange(r->hva + off, eff_sz)) {
                                    auto& ge = self->ssbo_entries_[r->entry_idx];
                                    if (!ge.cpu_no_access && ge.last_presync_frame != c->cur_frame) {
                                        local_dormant_gw = true;
                                    }
                                    ce.host_va = r->hva + off;
                                    ce.size = eff_sz;
                                    blk->valid_mask[st] |= (1u << sl);
                                    aliased = true;
                                }
                            }
                            if (!aliased && ce.size > 0u && ce.size <= 65536u && ce.host_va != 0ull &&
                                cg + need_cb > min_g && cg < max_e &&
                                !(cg == last_no_ovl_gva[st][sl] && need_cb == last_no_ovl_sz[st][sl])) {
                                const uint64_t pg0 = cg & ~0xFFFFull;
                                const uint64_t pg1 = (cg + need_cb - 1ull) & ~0xFFFFull;
                                bool hit = false;
                                if (bloom_all ||
                                    GwBloomMayContain(self->gpu_written_bloom_, pg0) ||
                                    (pg1 != pg0 && GwBloomMayContain(self->gpu_written_bloom_, pg1))) {
                                    self->CollectOverlappingGpuWrittenRanges(cg, need_cb, tmp_ovl);
                                    hit = !tmp_ovl.empty();
                                }
                                if (hit) {
                                    my_cands.push_back({di, 0u, static_cast<uint8_t>(st),
                                                        static_cast<uint8_t>(sl), 0u});
                                    local_ovl = true;
                                } else {
                                    last_no_ovl_gva[st][sl] = cg;
                                    last_no_ovl_sz[st][sl] = need_cb;
                                }
                            }
                        }
                    }
                }
                if (local_has_wr) c->any_draw_has_wr->store(true, std::memory_order_relaxed);
                if (local_dormant_gw) c->any_dormant_gw->store(true, std::memory_order_relaxed);
                if (local_ovl) c->any_ovl_cand->store(true, std::memory_order_relaxed);
            },
            &gw_ctx);
        if (any_ovl_cand.load(std::memory_order_acquire) && ubo_ring_.Capacity() > 0u) {
            const uint64_t ubo_base = ubo_ring_.GpuBase();
            const uint64_t ubo_cap = ubo_ring_.Capacity();
            const uint64_t ubo_align =
                (ctx_ && ctx_->props.limits.minUniformBufferOffsetAlignment > 0u)
                    ? static_cast<uint64_t>(ctx_->props.limits.minUniformBufferOffsetAlignment)
                    : 256ull;
            auto find_pass_for_draw = [&](uint32_t di) -> uint32_t {
                size_t lo = 0u, hi = passes.size();
                while (lo < hi) {
                    const size_t mid = (lo + hi) >> 1;
                    if (passes[mid].first_draw + passes[mid].draw_count <= di) lo = mid + 1u;
                    else hi = mid;
                }
                return (lo < passes.size()) ? static_cast<uint32_t>(lo) : 0u;
            };
            std::vector<uint32_t> buf_copy_indices;
            if (gpu_copies != nullptr) {
                buf_copy_indices.reserve(gpu_copies->size());
                for (uint32_t gi = 0u; gi < static_cast<uint32_t>(gpu_copies->size()); ++gi) {
                    const auto& gp = (*gpu_copies)[gi];
                    if ((gp.kind == GpuCopyKind::DmaBufferCopy ||
                         gp.kind == GpuCopyKind::DmaBufferClear ||
                         gp.kind == GpuCopyKind::InlineBufferWrite) &&
                        gp.copy_bytes > 0u) {
                        buf_copy_indices.push_back(gi);
                    }
                }
            }
            struct PieceEpoch {
                uint32_t latest_copy_idx = UINT32_MAX;
                uint32_t latest_cs_idx = UINT32_MAX;
                uint8_t prev_frame_written = 0;
            };
            auto range_written_by_pass = [&](uint32_t entry_idx, uint64_t ov_lo, uint64_t ov_hi,
                                             uint32_t pass_idx, PieceEpoch* out_epoch) -> bool {
                if (entry_idx >= ssbo_entries_.size()) return false;
                const auto& ge = ssbo_entries_[entry_idx];
                bool written = false;
                PieceEpoch ep{};
                if (ge.last_gpu_write_frame != 0u && ge.last_gpu_write_frame < cur_frame32) {
                    written = true;
                    ep.prev_frame_written = 1u;
                }
                if (ge.last_gpu_write_cs_idx != UINT32_MAX && computes != nullptr &&
                    ge.last_gpu_write_cs_idx < computes->size() &&
                    (*computes)[ge.last_gpu_write_cs_idx].before_pass_index <= pass_idx) {
                    written = true;
                    ep.latest_cs_idx = ge.last_gpu_write_cs_idx;
                }
                if (!buf_copy_indices.empty()) {
                    for (const uint32_t gi : buf_copy_indices) {
                        const auto& gp = (*gpu_copies)[gi];
                        if (gp.before_pass_index > pass_idx) break;
                        if (gp.dst_va < ov_hi && gp.dst_va + gp.copy_bytes > ov_lo) {
                            written = true;
                            ep.latest_copy_idx = gi;
                        }
                    }
                }
                if (written && out_epoch != nullptr) {
                    *out_epoch = ep;
                }
                return written;
            };
            struct SpliceCacheEntry {
                uint64_t base_ubo_off;
                uint32_t cb_size;
                uint32_t pass_idx;
                uint64_t splice_va;
                uint32_t first_piece;
                uint32_t first_epoch;
                uint32_t piece_count;
            };
            std::vector<SpliceCacheEntry> splice_cache;
            std::vector<PieceEpoch> splice_epochs;
            std::vector<const GpuSsboRange*> ovl_ranges;
            std::vector<std::pair<CbSplicePiece, PieceEpoch>> cur_items;
            std::vector<CbSplicePiece> cur_pieces;
            bool woke_dormant = false;
            for (uint32_t wid = 0u; wid < kMaxWorkers; ++wid) {
                for (const auto& cand : ovl_cands[wid]) {
                    uint64_t cg = 0ull;
                    uint64_t base_hva = 0ull;
                    uint32_t cb_sz = 0u;
                    if (cand.is_tess) {
                        auto* ti = draw_res[cand.draw_idx].tess;
                        if (!ti) continue;
                        cg = ti->cb_guest_va[cand.stage][cand.slot];
                        base_hva = ti->cb_host_va[cand.stage][cand.slot];
                        cb_sz = ti->cb_size[cand.stage][cand.slot];
                    } else {
                        auto* blk = draw_res[cand.draw_idx].cbufs;
                        if (!blk) continue;
                        auto& ce = blk->Entry(cand.stage, cand.slot);
                        cg = ce.guest_va;
                        base_hva = ce.host_va;
                        cb_sz = ce.size;
                    }
                    if (cb_sz == 0u || cb_sz > 65536u || base_hva < ubo_base ||
                        base_hva - ubo_base + cb_sz > ubo_cap) {
                        continue;
                    }
                    const uint32_t pass_idx = find_pass_for_draw(cand.draw_idx);
                    CollectOverlappingGpuWrittenRanges(cg, cb_sz, ovl_ranges);
                    cur_items.clear();
                    for (const auto* r : ovl_ranges) {
                        if (r->entry_idx >= ssbo_entries_.size()) continue;
                        const uint64_t ov_lo = (cg > r->gva) ? cg : r->gva;
                        const uint64_t ov_hi = (cg + cb_sz < r->end) ? (cg + cb_sz) : r->end;
                        if (ov_hi <= ov_lo) continue;
                        PieceEpoch ep{};
                        if (!range_written_by_pass(r->entry_idx, ov_lo, ov_hi, pass_idx, &ep)) continue;
                        auto& ge = ssbo_entries_[r->entry_idx];
                        ge.last_used_frame = cur_frame32;
                        if (!ge.cpu_no_access && ge.last_presync_frame != cur_frame32) {
                            woke_dormant = true;
                        }
                        cur_items.push_back({{r->entry_idx,
                                              static_cast<uint32_t>(ov_lo - r->gva),
                                              static_cast<uint32_t>(ov_lo - cg),
                                              static_cast<uint32_t>(ov_hi - ov_lo)},
                                             ep});
                    }
                    if (cur_items.empty()) continue;
                    // Sort so later GPU writers overwrite earlier ones deterministically.
                    std::sort(cur_items.begin(), cur_items.end(),
                              [&](const auto& ia, const auto& ib) {
                                  const auto& a = ia.first;
                                  const auto& b = ib.first;
                                  const auto& ea = ssbo_entries_[a.entry_idx];
                                  const auto& eb = ssbo_entries_[b.entry_idx];
                                  if (ea.last_gpu_write_frame != eb.last_gpu_write_frame) {
                                      return ea.last_gpu_write_frame < eb.last_gpu_write_frame;
                                  }
                                  const uint32_t ca = (ea.last_gpu_write_cs_idx == UINT32_MAX) ? 0u : (ea.last_gpu_write_cs_idx + 1u);
                                  const uint32_t cb = (eb.last_gpu_write_cs_idx == UINT32_MAX) ? 0u : (eb.last_gpu_write_cs_idx + 1u);
                                  if (ca != cb) return ca < cb;
                                  return a.dst_rel_off < b.dst_rel_off;
                              });
                    const uint64_t base_ubo_off = base_hva - ubo_base;
                    uint64_t splice_va = 0ull;
                    for (const auto& sce : splice_cache) {
                        if (sce.base_ubo_off != base_ubo_off || sce.cb_size != cb_sz ||
                            sce.piece_count != cur_items.size()) {
                            continue;
                        }
                        bool same = true;
                        for (uint32_t pi = 0u; pi < sce.piece_count; ++pi) {
                            const auto& p0 = pending_cb_splice_pieces_[sce.first_piece + pi];
                            const auto& p1 = cur_items[pi].first;
                            const auto& e0 = splice_epochs[sce.first_epoch + pi];
                            const auto& e1 = cur_items[pi].second;
                            if (p0.entry_idx != p1.entry_idx ||
                                p0.src_in_entry_off != p1.src_in_entry_off ||
                                p0.dst_rel_off != p1.dst_rel_off ||
                                p0.copy_bytes != p1.copy_bytes ||
                                e0.latest_copy_idx != e1.latest_copy_idx ||
                                e0.latest_cs_idx != e1.latest_cs_idx ||
                                e0.prev_frame_written != e1.prev_frame_written) {
                                same = false;
                                break;
                            }
                        }
                        if (same) {
                            splice_va = sce.splice_va;
                            break;
                        }
                    }
                    if (splice_va == 0ull) {
                        void* splice_cpu = nullptr;
                        if (!ubo_ring_.AllocateSlot(cur_ubo_slot_, cb_sz, ubo_align, &splice_cpu, &splice_va, nullptr)) {
                            continue;
                        }
                        if (splice_cpu != nullptr && ubo_ring_.MappedBase() != nullptr &&
                            base_ubo_off + cb_sz <= ubo_ring_.Capacity()) {
                            std::memcpy(splice_cpu, ubo_ring_.MappedBase() + base_ubo_off, cb_sz);
                        }
                        cur_pieces.clear();
                        cur_pieces.reserve(cur_items.size());
                        const uint32_t first_e = static_cast<uint32_t>(splice_epochs.size());
                        for (const auto& it : cur_items) {
                            cur_pieces.push_back(it.first);
                            splice_epochs.push_back(it.second);
                        }
                        const uint32_t first_p = static_cast<uint32_t>(pending_cb_splice_pieces_.size());
                        pending_cb_splice_pieces_.insert(pending_cb_splice_pieces_.end(),
                                                         cur_pieces.begin(), cur_pieces.end());
                        const uint32_t pcnt = static_cast<uint32_t>(cur_pieces.size());
                        pending_cb_splices_.push_back({pass_idx, UINT32_MAX, base_ubo_off,
                                                       splice_va - ubo_base, cb_sz, first_p, pcnt});
                        splice_cache.push_back({base_ubo_off, cb_sz, pass_idx, splice_va, first_p, first_e, pcnt});
                    }
                    if (cand.is_tess) {
                        auto* ti = draw_res[cand.draw_idx].tess;
                        ti->cb_host_va[cand.stage][cand.slot] = splice_va;
                        ti->cb_valid_mask[cand.stage] |= (1u << cand.slot);
                    } else {
                        auto* blk = draw_res[cand.draw_idx].cbufs;
                        blk->Entry(cand.stage, cand.slot).host_va = splice_va;
                        blk->valid_mask[cand.stage] |= (1u << cand.slot);
                    }
                }
            }
            if (woke_dormant) {
                any_dormant_cb_gw.store(true, std::memory_order_release);
            }
        }
        if (pending_cb_splices_.size() > 1u) {
            std::stable_sort(pending_cb_splices_.begin(), pending_cb_splices_.end(),
                             [](const PendingCbSplice& a, const PendingCbSplice& b) {
                                 if (a.before_pass_index != b.before_pass_index) {
                                     return a.before_pass_index < b.before_pass_index;
                                 }
                                 return a.before_compute_index < b.before_compute_index;
                             });
        }
        if (any_dormant_cb_gw.load(std::memory_order_acquire)) {
            for (const uint32_t gidx : gpu_written_ssbo_indices_) {
                if (gidx >= ssbo_entries_.size()) continue;
                auto& ge = ssbo_entries_[gidx];
                if (ge.gpu_written && ge.host_va[0] != 0 && !ge.cpu_no_access &&
                    ge.last_used_frame == cur_frame32 && ge.last_presync_frame != cur_frame32) {
                    SyncGpuWrittenEntry(gidx, fastmem_base, translate_va, user, translate_span);
                }
            }
        }
    }
    const uint64_t t_tex_psync = TexProfNowNs();
    storage_timing_.copy_ns = t_tex_psync - t_after_psync_only;

    // Graphics aliases are the first consumer of geometry. Let the planner
    // run through compute and SSBO presync. Publish offsets only after those
    // worker jobs finish, then fold the transfers into texture resolution.
    uint64_t pub_geom_ns = 0ull;
    if (constants_ready) {
        const uint64_t t_pub0 = prof_tex ? TexProfNowNs() : 0ull;
        publish_geometry(user);
        if (t_pub0 != 0ull) pub_geom_ns = TexProfNowNs() - t_pub0;
        if ((cur_frame32 & 31u) == 0u && fastmem_base != nullptr) {
            for (const auto& vc : pending_vtx_copies_) {
                if (vc.src >= fastmem_base && vc.sz > 0u) {
                    const uint64_t cva = static_cast<uint64_t>(vc.src - fastmem_base);
                    if (cva < 0x4000000000ull) platform::MarkGuestGpuActiveRange(cva, vc.sz);
                }
            }
        }
        next_vtx_cp_.store(0, std::memory_order_relaxed);
        prof_vtx_n = pending_vtx_copies_.size();
        if (prof_tex)
            for (const auto& vc : pending_vtx_copies_) prof_vtx_bytes += vc.sz;
    }

    // 2. Parallel read-only texture/SSBO resolution across 4 workers!
    //    Any draw with a cache miss, new sampler/SSBO, self-sample RT, or dirty font atlas sets tex_needs_serial_[di] = 1.
    frame_has_gfx_bda_span_table_.store(0u, std::memory_order_relaxed);
    for (uint32_t w = 0u; w < kMaxWorkers; ++w) worker_bda_span_draws_[w].clear();
    serial_bda_span_draws_.clear();
    bool used_parallel_tex = false;
    bool early_bindings = true;
    snapshot_draw_reads_.Begin(n, false);
    uint64_t wr_chk_ns = 0ull;
    const uint64_t gw_gen_pre_par = gpu_written_ranges_gen_;
    job_allow_ephemeral_ro_ssbo_ = false;
    job_gpu_copies_ = gpu_copies;
    if (translate_span_ts != nullptr && n >= 64u) {
        if (!shared_tic_) {
            shared_tic_ = std::make_unique<SharedTicSlot[]>(kSharedTicSlots);
        }
        if (++worker_tex_epoch_ >= 0x3FFFFFFFu) {
            for (uint32_t wi = 0; wi < kMaxWorkers; ++wi) {
                if (!worker_tic_[wi].empty()) std::memset(worker_tic_[wi].data(), 0, worker_tic_[wi].size() * sizeof(WorkerTicSlot));
                if (!worker_tsc_[wi].empty()) std::memset(worker_tsc_[wi].data(), 0, worker_tsc_[wi].size() * sizeof(WorkerTscSlot));
                if (!worker_ssbo_[wi].empty()) std::memset(worker_ssbo_[wi].data(), 0, worker_ssbo_[wi].size() * sizeof(WorkerSsboSlot));
            }
            for (uint32_t si = 0; si < kSharedTicSlots; ++si) {
                shared_tic_[si].state.store(0u, std::memory_order_relaxed);
            }
            std::memset(worker_bset_, 0, sizeof(worker_bset_));
            std::memset(worker_ssbo_bset_, 0, sizeof(worker_ssbo_bset_));
            std::memset(worker_tex_bset_, 0, sizeof(worker_tex_bset_));
            worker_tex_epoch_ = 1u;
        }
        for (uint32_t wi = 0; wi < kMaxWorkers; ++wi) {
            if (worker_tic_[wi].size() != kWorkerTicSlots) worker_tic_[wi].assign(kWorkerTicSlots, WorkerTicSlot{});
            if (worker_tsc_[wi].size() != 512u) worker_tsc_[wi].assign(512u, WorkerTscSlot{});
            if (worker_ssbo_[wi].size() != kWorkerSsboSlots) worker_ssbo_[wi].assign(kWorkerSsboSlots, WorkerSsboSlot{});
        }
        tex_needs_serial_.assign(n, 0);
        std::memset(frame_mrt_promote_bloom_, 0, sizeof(frame_mrt_promote_bloom_));
        for (const auto& pb_m : passes) {
            const uint32_t rcnt = (pb_m.rt_count >= 1u && pb_m.rt_count <= 8u) ? pb_m.rt_count : 1u;
            for (uint32_t r = 0u; r < rcnt; ++r) {
                const uint64_t rva = (r == 0u && pb_m.rt_vas[0] == 0) ? pb_m.rt_va : pb_m.rt_vas[r];
                if (rva != 0ull) {
                    BloomInsert(frame_mrt_promote_bloom_, rva);
                }
            }
        }
        pass_self_sample_depth_.assign(passes.size(), 0u);
        pass_has_depth_sample_.assign(passes.size(), 0u);
        pass_self_sample_rt_.assign(passes.size(), 0u);
        pass_self_scratch_slots_.assign(passes.size() * 8u, 0u);
        pass_first_self_sample_draw_.assign(passes.size(), UINT32_MAX);
        pass_sampled_.resize(passes.size());
        for (auto& ps : pass_sampled_) ps.Clear();
        for (uint32_t w = 0u; w < kMaxWorkers; ++w) {
            worker_pass_sampled_[w].resize(passes.size());
            for (auto& ps : worker_pass_sampled_[w]) ps.Clear();
        }
        RefreshAllGwRanges();
        const uint64_t t_wr_chk0 = prof_tex ? TexProfNowNs() : 0ull;
        bool any_unregistered_draw_wr_ssbo = false;
        if (check_gfx_wr_ssbo && (!gw_cb_ran || any_draw_has_wr_ssbo.load(std::memory_order_relaxed))) {
            std::atomic<bool> unreg_flag{false};
            struct WrChkCtx {
                ParallelRecorder* self;
                const DrawPacket* draws;
                const DrawResources* draw_res;
                const uint8_t* fastmem_base;
                TranslateSpanWorkerFn translate_span_ts;
                void* user;
                uint64_t ubo_base;
                const uint8_t* ubo_cpu;
                std::atomic<bool>* any_unreg;
            } wr_ctx{this, draws.data(), draw_res.data(), fastmem_base, translate_span_ts, user,
                     ubo_ring_.GpuBase(), ubo_ring_.MappedBase(), &unreg_flag};
            auto check_wr_list = [](const uint32_t* draw_ids, uint32_t cnt, uint32_t begin, uint32_t end,
                                    uint32_t wid, WrChkCtx* c) {
                if (c->any_unreg->load(std::memory_order_relaxed)) return;
                auto* self = c->self;
                const auto& all_gw = self->all_gw_ranges_;
                const uint64_t min_g = self->all_gw_min_g_;
                const uint64_t max_e = self->all_gw_max_e_;
                auto is_covered = [&](uint64_t gva, uint32_t sz) -> bool {
                    if (all_gw.empty() || gva < min_g || gva >= max_e) return false;
                    if (!self->AllGwBloomMayContainPoint(gva)) return false;
                    const uint64_t g_end = gva + sz;
                    size_t lo = 0, hi = all_gw.size();
                    while (lo < hi) {
                        const size_t mid = (lo + hi) >> 1;
                        if (all_gw[mid].prefix_max_end <= gva) lo = mid + 1u;
                        else hi = mid;
                    }
                    for (size_t ri = lo; ri < all_gw.size(); ++ri) {
                        const auto& r = all_gw[ri];
                        if (r.gva > gva) break;
                        if (g_end <= r.end) return true;
                    }
                    return false;
                };
                uint32_t chk_pid = 0u;
                const shader::CompiledPipeline* chk_cp = nullptr;
                const DrawCbufBlock* last_chk_blk = nullptr;
                uint32_t last_chk_pid = 0u;
                struct CovSrcSlot { uint64_t src; uint32_t off; uint32_t ind; };
                struct CovGvaSlot { uint64_t gva; uint32_t sz; uint32_t pad; };
                CovSrcSlot cov_src_tab[16]{};
                CovGvaSlot cov_gva_tab[16]{};
                const uint32_t i_end = (draw_ids != nullptr) ? cnt : end;
                const uint32_t i_beg = (draw_ids != nullptr) ? 0u : begin;
                for (uint32_t idx_i = i_beg; idx_i < i_end; ++idx_i) {
                    const uint32_t di = (draw_ids != nullptr) ? draw_ids[idx_i] : idx_i;
                    const uint32_t pid = c->draws[di].pipeline_id;
                    if (pid == 0u) continue;
                    const auto& dr_chk = c->draw_res[di];
                    if (dr_chk.cbufs != nullptr && dr_chk.cbufs == last_chk_blk &&
                        dr_chk.tess == nullptr && pid == last_chk_pid) {
                        continue;
                    }
                    if (pid != chk_pid) {
                        chk_pid = pid;
                        chk_cp = self->pipe_cache_.FindById(pid);
                    }
                    if (chk_cp == nullptr || !chk_cp->has_wr_ssbo) continue;
                    if (dr_chk.cbufs == nullptr && dr_chk.tess == nullptr) {
                        c->any_unreg->store(true, std::memory_order_relaxed);
                        return;
                    }
                    for (uint8_t bi_u8 : chk_cp->ssbo_binding_indices) {
                        const auto& b = chk_cp->bindings[bi_u8];
                        if (!b.is_written || b.cbuf_index >= 18u) continue;
                        const uint32_t st_idx = shader::StageMaskToCbufStage(b.stage_mask);
                        uint64_t sgva = 0ull, ssz = 0ull;
                        const auto cs = dr_chk.GetCbufSlot(st_idx, b.cbuf_index);
                        const uint64_t src_key = cs.has_valid ? cs.host_va : cs.guest_va;
                        const uint32_t src_h = static_cast<uint32_t>((src_key >> 6) ^ (b.cbuf_offset >> 2) ^ b.indirect_offset) & 15u;
                        if (src_key != 0ull && cov_src_tab[src_h].src == src_key &&
                            cov_src_tab[src_h].off == b.cbuf_offset && cov_src_tab[src_h].ind == b.indirect_offset) {
                            continue;
                        }
                        if (shader::IsHandleProgramSsboBinding(b) || shader::IsBdaBufferTableBinding(b) || shader::IsBdaSpanTableBinding(b)) {
                            c->any_unreg->store(true, std::memory_order_relaxed);
                            return;
                        }
                        const bool is_bindless_cbuf = shader::IsBindlessCbufBinding(b);
                        const bool is_bindless_table = shader::IsBindlessCbufTableBinding(b);
                        const bool has_indirect = shader::IsIndirectSsboBinding(b);
                        if (is_bindless_table && b.cbuf_offset == shader::kBindlessCbufSelfTableOffset) {
                            sgva = cs.guest_va;
                            ssz = cs.size;
                        } else {
                            const uint8_t* cptr =
                                (cs.has_valid && b.cbuf_offset + 8u <= cs.size)
                                    ? c->self->TryMapCbufHostPtr(cs.host_va, b.cbuf_offset, 8u)
                                    : nullptr;
                            if (cptr != nullptr) {
                                std::memcpy(&sgva, cptr, 8);
                                if (!is_bindless_cbuf && b.cbuf_offset + 16u <= cs.size) {
                                    if (const uint8_t* szp = c->self->TryMapCbufHostPtr(cs.host_va, b.cbuf_offset + 8u, 8u)) {
                                        std::memcpy(&ssz, szp, 8);
                                    }
                                }
                            } else if (cs.has_guest && cs.guest_va != 0ull && c->fastmem_base != nullptr) {
                                auto tr_w = [&](uint64_t gva, uint64_t* cg) {
                                    return c->translate_span_ts(gva, cg, wid, c->user);
                                };
                                if (!ReadGuestBytesSpan(c->fastmem_base, cs.guest_va + b.cbuf_offset, &sgva, 8u, tr_w)) {
                                    sgva = 0ull;
                                } else if (!is_bindless_cbuf) {
                                    ReadGuestBytesSpan(c->fastmem_base, cs.guest_va + b.cbuf_offset + 8u, &ssz, 8u, tr_w);
                                }
                            }
                            if (is_bindless_cbuf) {
                                shader::DecodeBindlessCbufDesc(sgva, &sgva, &ssz);
                            }
                        }
                        sgva &= 0xFFFFFFFFFFull;
                        if (is_bindless_table) {
                            uint64_t hb = 0ull;
                            uint32_t hsz = 0u;
                            if (c->self->ResolveBindlessCbufTableSpan(sgva, ssz, c->fastmem_base, nullptr, nullptr,
                                                                      c->translate_span_ts, wid, c->user, &hb, &hsz)) {
                                sgva = hb;
                                ssz = hsz;
                            } else {
                                sgva = 0ull;
                                ssz = 0ull;
                            }
                        } else if (sgva >= 0x100000ull && has_indirect &&
                            c->fastmem_base != nullptr) {
                            auto tr_w = [&](uint64_t gva, uint64_t* cg) {
                                return c->translate_span_ts(gva, cg, wid, c->user);
                            };
                            uint64_t ind_gva = 0ull;
                            if (ReadGuestBytesSpan(c->fastmem_base, sgva + b.indirect_offset, &ind_gva, 8u, tr_w)) {
                                sgva = ind_gva & 0xFFFFFFFFFFull;
                                ssz = 0ull;
                            } else {
                                sgva = 0ull;
                            }
                        }
                        sgva &= ~15ull;
                        if (sgva >= 0x100000ull) {
                            uint32_t wsz = 65536u;
                            if (!has_indirect && ssz >= 4u && (ssz & 3u) == 0u &&
                                ssz <= 64u * 1024u * 1024u) {
                                wsz = static_cast<uint32_t>(ssz);
                            } else if (ssz >= 16u && ssz <= 64u * 1024u * 1024u) {
                                wsz = static_cast<uint32_t>(ssz);
                            }
                            const uint32_t gva_h = static_cast<uint32_t>((sgva >> 6) ^ (sgva >> 18)) & 15u;
                            if (!(cov_gva_tab[gva_h].gva == sgva && wsz <= cov_gva_tab[gva_h].sz)) {
                                if (!is_covered(sgva, wsz)) {
                                    c->any_unreg->store(true, std::memory_order_relaxed);
                                    return;
                                }
                                cov_gva_tab[gva_h] = {sgva, wsz, 0u};
                            }
                            if (src_key != 0ull) {
                                cov_src_tab[src_h] = {src_key, b.cbuf_offset, b.indirect_offset};
                            }
                        }
                    }
                    if (dr_chk.cbufs != nullptr && dr_chk.tess == nullptr) {
                        last_chk_blk = dr_chk.cbufs;
                        last_chk_pid = pid;
                    }
                }
            };
            if (gw_cb_ran) {
                size_t total_wr_cand = 0u;
                for (uint32_t wi = 0u; wi < kMaxWorkers; ++wi) total_wr_cand += wr_ssbo_draws[wi].size();
                if (total_wr_cand == 0u) {
                    // No candidate draws with written SSBOs.
                } else if (total_wr_cand <= 256u) {
                    for (uint32_t wi = 0u; wi < kMaxWorkers && !unreg_flag.load(std::memory_order_relaxed); ++wi) {
                        if (!wr_ssbo_draws[wi].empty()) {
                            check_wr_list(wr_ssbo_draws[wi].data(),
                                          static_cast<uint32_t>(wr_ssbo_draws[wi].size()), 0u, 0u, 0u, &wr_ctx);
                        }
                    }
                } else {
                    struct WrCandParWrap {
                        WrChkCtx* ctx;
                        decltype(check_wr_list)* fn;
                        const std::vector<uint32_t>* lists;
                    } wcp{&wr_ctx, &check_wr_list, wr_ssbo_draws};
                    RunParallelExact(
                        kMaxWorkers, kMaxWorkers,
                        [](uint32_t begin, uint32_t end, uint32_t wid, void* u) {
                            auto* w = static_cast<WrCandParWrap*>(u);
                            for (uint32_t wi = begin; wi < end && !w->ctx->any_unreg->load(std::memory_order_relaxed); ++wi) {
                                if (!w->lists[wi].empty()) {
                                    (*w->fn)(w->lists[wi].data(),
                                             static_cast<uint32_t>(w->lists[wi].size()), 0u, 0u, wid, w->ctx);
                                }
                            }
                        },
                        &wcp);
                }
            } else {
                struct WrParWrap {
                    WrChkCtx* ctx;
                    decltype(check_wr_list)* fn;
                } wp{&wr_ctx, &check_wr_list};
                RunParallelFor(
                    static_cast<uint32_t>(n),
                    [](uint32_t begin, uint32_t end, uint32_t wid, void* u) {
                        auto* w = static_cast<WrParWrap*>(u);
                        (*w->fn)(nullptr, 0u, begin, end, wid, w->ctx);
                    },
                    &wp);
            }
            any_unregistered_draw_wr_ssbo = unreg_flag.load(std::memory_order_relaxed);
        }
        wr_chk_ns = prof_tex ? (TexProfNowNs() - t_wr_chk0) : 0ull;
        job_gpu_copies_ = gpu_copies;
        job_allow_ephemeral_ro_ssbo_ = !any_unregistered_draw_wr_ssbo;
        cur_passes_ = &passes;
        cur_draws_ = &draws;
        cur_draw_res_mut_ = &draw_res;
        job_fastmem_ = fastmem_base;
        job_translate_span_ts_ = translate_span_ts;
        job_translate_user_ = user;
        job_cur_frame_ = cur_frame32;
        next_tex_draw_.store(0, std::memory_order_relaxed);
        frame_has_quad_draws_.store(0u, std::memory_order_relaxed);

        snapshot_draw_reads_.Begin(n, pipe_cache_.HasAnyPtrListFill());
        DispatchWorkers(WorkerJobKind::ResolveTextures, kMaxWorkers);
        early_bindings = false;
        for (uint32_t w = 0u; w < kMaxWorkers; ++w) {
            early_bindings |= worker_needs_bindings_[w];
            const auto& wps = worker_pass_sampled_[w];
            for (size_t pi = 0; pi < passes.size() && pi < wps.size(); ++pi) {
                pass_sampled_[pi].MergeFrom(wps[pi]);
            }
        }
        for (size_t pi = 0; pi < passes.size() && pi < pass_self_sample_depth_.size(); ++pi) {
            if (pass_self_sample_depth_[pi] != 0u) {
                passes[pi].self_sample_depth = true;
                depth_pool_[kMaxDepthSlots - 1u].last_used_frame = cur_rt_frame;
                depth_pool_[kMaxDepthSlots - 1u].tex.gpu_va = passes[pi].zeta_va;
            }
            const uint8_t rmask = pass_self_sample_rt_[pi];
            if (rmask != 0u) {
                auto& pb_s = passes[pi];
                for (uint32_t rti = 0u; rti < 8u; ++rti) {
                    if ((rmask & (1u << rti)) == 0u) continue;
                    const uint16_t ss = pass_self_scratch_slots_[pi * 8u + rti];
                    if (ss >= kMaxRtSlots - 11u && ss <= kMaxRtSlots - 2u) {
                        pb_s.self_sample_rt_mask |= static_cast<uint8_t>(1u << rti);
                        pb_s.self_scratch_slots[rti] = ss;
                        if (rti == 0u) {
                            pb_s.self_sample_rt = true;
                            pb_s.self_scratch_slot = ss;
                        }
                        const uint64_t rva = (rti == 0u && pb_s.rt_vas[0] == 0u) ? pb_s.rt_va : pb_s.rt_vas[rti];
                        rt_pool_[ss].last_used_frame = cur_rt_frame;
                        rt_pool_[ss].tex.gpu_va = rva;
                        rt_pool_[ss].tex_unorm.gpu_va = rva;
                        rt_pool_[ss].tex_e5b9g9r9.gpu_va = rva;
                    }
                }
            }
        }
        pending_vtx_copies_.clear();
        pending_vb_assign_fn_ = nullptr;
        pending_vb_assign_user_ = nullptr;
        used_parallel_tex = true;
    } else {
        pass_has_depth_sample_.assign(passes.size(), 1u);
        pass_first_self_sample_draw_.assign(passes.size(), UINT32_MAX);
        pass_sampled_.resize(passes.size());
        for (auto& ps : pass_sampled_) {
            ps.Clear();
            ps.overflow_mask = PassSampledSlots::kOvAll;
        }
        if (pending_vb_assign_fn_ != nullptr) {
            pending_vb_assign_fn_(0u, static_cast<uint32_t>(n), pending_vb_assign_user_);
            pending_vb_assign_fn_ = nullptr;
            pending_vb_assign_user_ = nullptr;
        }
    }
    const uint64_t t_tex_par = TexProfNowNs();
    uint32_t serial_draws = 0;
    const uint64_t view_revision = image_registry_revision_;
    uint32_t view_draws = 0, view_requests = 0, view_fallbacks = 0;
    if (used_parallel_tex) {
        for (const auto& lane : pending_views_) view_requests += lane.Size();
    }

    auto find_probed_ssbo_sz = [&](uint64_t gva) -> uint32_t {
        if (ssbo_hash_.empty() || gva < 0x100000ull) return 0u;
        uint64_t h = (gva >> 4) * 0x9e3779b97f4a7c15ull;
        h ^= h >> 33;
        size_t slot = static_cast<size_t>(h) & (kSsboCacheBuckets - 1u);
        for (size_t pr = 0; pr < 64u; ++pr) {
            const int32_t idx = ssbo_hash_[slot];
            if (idx < 0) break;
            const auto& e = ssbo_entries_[static_cast<size_t>(idx)];
            if (e.guest_va == gva) {
                return e.probed_compute_span ? e.size : 0u;
            }
            slot = (slot + 1u) & (kSsboCacheBuckets - 1u);
        }
        for (const uint32_t ridx : large_ro_ssbo_indices_) {
            const auto& e = ssbo_entries_[ridx];
            if (!e.gpu_written && e.size >= 4u * 1024u * 1024u &&
                gva >= e.guest_va && gva < e.guest_va + e.size) {
                return static_cast<uint32_t>((e.guest_va + e.size) - gva);
            }
        }
        return 0u;
    };
    auto mark_probed_ssbo = [&](uint64_t gva) {
        if (ssbo_hash_.empty() || gva < 0x100000ull) return;
        uint64_t h = (gva >> 4) * 0x9e3779b97f4a7c15ull;
        h ^= h >> 33;
        size_t slot = static_cast<size_t>(h) & (kSsboCacheBuckets - 1u);
        for (size_t pr = 0; pr < 64u; ++pr) {
            const int32_t idx = ssbo_hash_[slot];
            if (idx < 0) return;
            auto& e = ssbo_entries_[static_cast<size_t>(idx)];
            if (e.guest_va == gva) { e.probed_compute_span = true; return; }
            slot = (slot + 1u) & (kSsboCacheBuckets - 1u);
        }
    };
    const TicTscSnapView* const snap_view = g_active_tic_tsc_snaps.load(std::memory_order_acquire);
    uint64_t last_tic_pool_va = 0;
    uint64_t last_tic_pool_cpu = 0;
    uint64_t last_tic_pool_contig = 0;
    uint64_t last_tsc_pool_va = 0;
    uint64_t last_tsc_pool_cpu = 0;
    uint64_t last_tsc_pool_contig = 0;
    uint32_t last_pipe_id = 0;
    const shader::CompiledPipeline* last_cp = nullptr;
    for (size_t di = 0; di < n; ++di) {
        if (used_parallel_tex && !tex_needs_serial_[di]) {
            continue;
        }
        if (used_parallel_tex && tex_needs_serial_[di] >= kPendingViewLane) {
            auto& lane = pending_views_[tex_needs_serial_[di] - kPendingViewLane];
            const bool patched = lane.FinishDraw(static_cast<uint32_t>(di), [&](const PendingView& r) {
                // An earlier serial draw may have replaced the image or promoted
                // a set of faces. In either case repeat the full lookup below.
                if (image_registry_revision_ != view_revision || ViewOwner(r.match) != r.owner) return false;
                uint32_t count = 0;
                auto* slots = MutableDrawBoundsFor(r.draw, &count);
                if (!slots || r.binding >= count) return false;
                const auto* tex = ResolveRegistryMatchSwizzled(r.match, r.swizzle, r.format, r.component,
                                                               cur_rt_frame, true, r.array, draws[di].pass_index,
                                                               r.want_vk_fmt, r.base_mip, r.mip_count);
                if (!tex || tex->view == VK_NULL_HANDLE) return false;
                slots[r.binding].a = reinterpret_cast<uintptr_t>(tex);
                if (r.match.kind == SurfaceKind::Rt) last_any_matched_rt_ = true;
                return true;
            });
            if (patched) {
                ++view_draws;
                continue;
            }
            tex_needs_serial_[di] = 11u;
        }
        if (used_parallel_tex && tex_needs_serial_[di] == 11u) ++view_fallbacks;
        ++serial_draws;
        const auto& d = draws[di];
        if (d.pass_index < pass_sampled_.size()) {
            pass_sampled_[d.pass_index].overflow_mask = PassSampledSlots::kOvAll;
        }
        auto& dr = draw_res[di];
        uint32_t db_cnt = 0u;
        DrawBoundSlot* const db = MutableDrawBoundsFor(static_cast<uint32_t>(di), &db_cnt);
        if (d.pipeline_id == 0) continue;
        const shader::CompiledPipeline* cp = (d.pipeline_id == last_pipe_id)
                                                 ? last_cp
                                                 : pipe_cache_.FindById(d.pipeline_id);
        last_pipe_id = d.pipeline_id;
        last_cp = cp;
        if (cp == nullptr) continue;
        if (__builtin_expect(cp->has_bda_span_table, 0)) {
            frame_has_gfx_bda_span_table_.store(1u, std::memory_order_relaxed);
            serial_bda_span_draws_.push_back(static_cast<uint32_t>(di));
        }

        if (dr.tic_pool_va != last_tic_pool_va) {
            last_tic_pool_va = dr.tic_pool_va;
            last_tic_pool_contig = 0;
            if (dr.tic_pool_va != 0) {
                last_tic_pool_cpu = translate_span ? translate_span(dr.tic_pool_va, &last_tic_pool_contig, user)
                                                   : translate_va(dr.tic_pool_va, user);
            } else {
                last_tic_pool_cpu = 0ull;
            }
        }
        if (dr.tsc_pool_va != last_tsc_pool_va) {
            last_tsc_pool_va = dr.tsc_pool_va;
            last_tsc_pool_contig = 0;
            if (dr.tsc_pool_va != 0) {
                last_tsc_pool_cpu = translate_span ? translate_span(dr.tsc_pool_va, &last_tsc_pool_contig, user)
                                                   : translate_va(dr.tsc_pool_va, user);
            } else {
                last_tsc_pool_cpu = 0ull;
            }
        }
        const uint64_t tic_pool_cpu = last_tic_pool_cpu;
        const uint16_t cur_tic_snap_id = snap_view ? snap_view->DrawTicId(di) : 0u;
        const uint16_t cur_tsc_snap_id = snap_view ? snap_view->DrawTscId(di) : 0u;
        const uint64_t tic_pool_key = dr.tic_pool_va | (static_cast<uint64_t>(cur_tic_snap_id) << 48);
        const uint64_t tsc_pool_key = dr.tsc_pool_va | (static_cast<uint64_t>(cur_tsc_snap_id) << 48);
        const bool has_tic_pool = (cur_tic_snap_id != 0u) ||
                                  (tic_pool_cpu >= 0x100000ull && tic_pool_cpu < 0x4000000000ull);
        const bool has_tsc_pool = (cur_tsc_snap_id != 0u) ||
                                  (last_tsc_pool_cpu >= 0x100000ull && last_tsc_pool_cpu < 0x4000000000ull);
        auto read_tic_entry = [&](uint32_t tidx, uint32_t out_tic[8], uint64_t* out_cpu = nullptr) -> bool {
            if (cur_tic_snap_id != 0u) {
                if (const uint8_t* sp = snap_view->ReadEntry(false, cur_tic_snap_id, dr.tic_pool_va, tidx)) {
                    std::memcpy(out_tic, sp, 32);
                    if (out_cpu) *out_cpu = 0ull;
                    return true;
                }
            }
            const uint64_t off = static_cast<uint64_t>(tidx) * 32ull;
            if (off + 32ull <= last_tic_pool_contig &&
                tic_pool_cpu >= 0x100000ull && off + 32ull <= 0x4000000000ull - tic_pool_cpu) {
                const uint64_t ecpu = tic_pool_cpu + off;
                if (capture_reads_) capture_reads_->Observe(ecpu, 32);
                std::memcpy(out_tic, fastmem_base + ecpu, 32);
                if (out_cpu) *out_cpu = ecpu;
                return true;
            }
            if (dr.tic_pool_va == 0) return false;
            uint64_t first_cpu = 0ull;
            const bool ok = ReadGuestBytesFlex(
                fastmem_base, dr.tic_pool_va + off, out_tic, 32u, translate_span != nullptr,
                [&](uint64_t g, uint64_t* cg) { return translate_span ? translate_span(g, cg, user) : 0ull; },
                [&](uint64_t g) { return translate_va(g, user); },
                [&](uint64_t c, size_t n) {
                    if (!first_cpu) first_cpu = c;
                    if (capture_reads_) capture_reads_->Observe(c, n);
                });
            if (!ok) return false;
            if (out_cpu) *out_cpu = first_cpu;
            return true;
        };
        auto read_tsc_entry = [&](uint32_t sidx, uint32_t out_tsc[8]) -> bool {
            if (cur_tsc_snap_id != 0u) {
                if (const uint8_t* sp = snap_view->ReadEntry(true, cur_tsc_snap_id, dr.tsc_pool_va, sidx)) {
                    std::memcpy(out_tsc, sp, 32);
                    return true;
                }
            }
            const uint64_t off = static_cast<uint64_t>(sidx) * 32ull;
            if (off + 32ull <= last_tsc_pool_contig &&
                last_tsc_pool_cpu >= 0x100000ull && off + 32ull <= 0x4000000000ull - last_tsc_pool_cpu) {
                std::memcpy(out_tsc, fastmem_base + last_tsc_pool_cpu + off, 32);
                return true;
            }
            if (dr.tsc_pool_va == 0) return false;
            return ReadGuestBytesFlex(
                fastmem_base, dr.tsc_pool_va + off, out_tsc, 32u, translate_span != nullptr,
                [&](uint64_t g, uint64_t* cg) { return translate_span ? translate_span(g, cg, user) : 0ull; },
                [&](uint64_t g) { return translate_va(g, user); });
        };
        const uint64_t cur_pass_rt = (d.pass_index < passes.size()) ? passes[d.pass_index].rt_va : 0ull;
        const bool draw_writes_depth = ((d.draw_flags & 2u) != 0u) && ((d.draw_flags & 4u) != 0u);
        if (!draw_writes_depth && d.pass_index < pass_has_depth_sample_.size()) {
            pass_has_depth_sample_[d.pass_index] = 1u;
        }
        const uint64_t cur_pass_zeta = (draw_writes_depth && d.pass_index < passes.size())
                                           ? passes[d.pass_index].zeta_va
                                           : 0ull;

        const bool dbg_f600 = false;
        if (dbg_f600) {
            platform::Log("gpu_dbg: BIND_HDR f%llu p[%u] di=%zu vs=0x%llx fs=0x%llx nb=%zu flg=0x%x rt=0x%llx %ux%u",
                          static_cast<unsigned long long>(wsi_frames_presented_ + 1ull), d.pass_index, di,
                          static_cast<unsigned long long>(d.vs_gpu_va), static_cast<unsigned long long>(d.fs_gpu_va),
                          cp->bindings.size(), d.draw_flags, static_cast<unsigned long long>(cur_pass_rt),
                          passes[d.pass_index].width, passes[d.pass_index].height);
        }
        uint64_t stage_ssbo_gva[5][kMaxShaderBindings];
        uint32_t stage_ssbo_cnt[5]{};
        for (uint8_t bi_u8 : cp->resolve_binding_indices) {
            const size_t bi = bi_u8;
            if (bi >= db_cnt) continue;
            const auto& b = cp->bindings[bi];
            if (b.type == 1u) {
                db[bi] = {0ull, 0ull};
                const bool is_fixed_va = shader::IsFixedGpuVaBinding(b);
                const bool is_fixed_indirect = shader::IsFixedGpuVaIndirect(b);
                const bool is_hp_indirect = shader::IsHandleProgramSsboBinding(b);
                if (shader::IsBdaSpanTableBinding(b)) {
                    frame_has_gfx_bda_span_table_.store(1u, std::memory_order_relaxed);
                    continue;
                }
                if (!is_fixed_va && !is_hp_indirect && b.cbuf_index >= 18u) continue;
                const bool is_bindless_cbuf = shader::IsBindlessCbufBinding(b);
                const bool is_bindless_table = shader::IsBindlessCbufTableBinding(b);
                const bool is_bda_table = shader::IsBdaBufferTableBinding(b);
                const bool has_indirect = shader::IsIndirectSsboBinding(b) || is_hp_indirect;
                const uint32_t st_idx = shader::StageMaskToCbufStage(b.stage_mask);
                uint64_t ssbo_gva = 0, ssbo_sz_raw = 0;
                if (is_hp_indirect) {
                    if (b.handle_program < cp->handle_programs.size() && fastmem_base != nullptr) {
                        struct SsboHpCtx {
                            const ParallelRecorder* self;
                            const DrawResources* dr;
                            uint32_t st_idx;
                            const uint8_t* fm;
                            uint64_t (*tva)(uint64_t, void*);
                            void* u;
                        } hctx{this, &dr, st_idx, fastmem_base, translate_va, user};
                        const uint64_t ptr_va = shader::descriptor::ResolveAddress64(
                            cp->handle_programs[b.handle_program],
                            [](uint32_t ci, uint32_t co, void* u) -> uint32_t {
                                const auto* c = static_cast<SsboHpCtx*>(u);
                                uint32_t v = 0u;
                                if (ci < 18u) {
                                    const auto cs = c->dr->GetCbufSlot(c->st_idx, ci);
                                    if (cs.has_valid && co + 4u <= cs.size) {
                                        if (const uint8_t* p = c->self->TryMapCbufHostPtr(cs.host_va, co, 4u)) {
                                            std::memcpy(&v, p, 4);
                                            return v;
                                        }
                                    }
                                    if (cs.has_guest && cs.guest_va != 0ull) {
                                        const uint64_t cpu = c->tva(cs.guest_va + co, c->u);
                                        if (cpu >= 0x100000ull && cpu < 0x4000000000ull) {
                                            std::memcpy(&v, c->fm + cpu, 4);
                                        }
                                    }
                                }
                                return v;
                            },
                            &hctx, fastmem_base, [&](uint64_t address) { return translate_va(address, user); });
                        if (ptr_va >= 0x100000ull) {
                            uint64_t ind_gva = 0ull;
                            if (ReadGuestBytesVa(fastmem_base, ptr_va, &ind_gva, 8u,
                                                 [&](uint64_t g) { return translate_va(g, user); })) {
                                ssbo_gva = ind_gva & 0xFFFFFFFFFFull;
                                ssbo_sz_raw = 0ull;
                            }
                        }
                    }
                } else if (is_fixed_va) {
                    ssbo_gva = shader::FixedGpuVaOf(b);
                } else {
                    const auto cs = dr.GetCbufSlot(st_idx, b.cbuf_index);
                    if (is_bindless_table && b.cbuf_offset == shader::kBindlessCbufSelfTableOffset) {
                        ssbo_gva = cs.guest_va;
                        ssbo_sz_raw = cs.size;
                    } else {
                        const uint8_t* cptr =
                            (cs.has_valid && b.cbuf_offset + 8u <= cs.size)
                                ? TryMapCbufHostPtr(cs.host_va, b.cbuf_offset, 8u)
                                : nullptr;
                        if (cptr != nullptr) {
                            std::memcpy(&ssbo_gva, cptr, 8);
                            if (!is_bindless_cbuf && b.cbuf_offset + 16u <= cs.size) {
                                if (const uint8_t* szp = TryMapCbufHostPtr(cs.host_va, b.cbuf_offset + 8u, 8u)) {
                                    std::memcpy(&ssbo_sz_raw, szp, 8);
                                }
                            }
                        } else if (cs.has_guest && cs.guest_va != 0ull) {
                            auto tr_v = [&](uint64_t g) { return translate_va(g, user); };
                            if (!ReadGuestBytesVa(fastmem_base, cs.guest_va + b.cbuf_offset, &ssbo_gva, 8u, tr_v)) {
                                ssbo_gva = 0ull;
                            } else if (!is_bindless_cbuf) {
                                ReadGuestBytesVa(fastmem_base, cs.guest_va + b.cbuf_offset + 8u, &ssbo_sz_raw, 8u, tr_v);
                            }
                        }
                        if (is_bindless_cbuf) {
                            shader::DecodeBindlessCbufDesc(ssbo_gva, &ssbo_gva, &ssbo_sz_raw);
                        }
                    }
                }
                ssbo_gva &= 0xFFFFFFFFFFull; // 40-bit Switch 2 GPU VA
                if (is_bda_table) {
                    const uint32_t bda_frame = static_cast<uint32_t>(gpu_submit_seq_ + 1u);
                    uint64_t shva = 0ull;
                    uint32_t ssz = 0u;
                    if (!LookupBdaBufferTable(this, ssbo_gva, bda_frame, &shva, &ssz) &&
                        ssbo_gva >= 0x100000ull && fastmem_base != nullptr) {
                        uint64_t scan_bytes = 65536ull;
                        const uint32_t hint_lo = static_cast<uint32_t>(ssbo_sz_raw & 0xFFFFFFFFull);
                        if (hint_lo >= 16u && hint_lo <= 4u * 1024u * 1024u && (hint_lo & 15u) == 0u) {
                            scan_bytes = hint_lo;
                        }
                        const size_t shadow_bytes = static_cast<size_t>(scan_bytes & ~15ull);
                        void* dcpu = nullptr;
                        uint64_t dhva = 0ull;
                        uint32_t doff = 0u;
                        if (shadow_bytes >= 16u &&
                            ubo_ring_.AllocateAtomicSlot(cur_ubo_slot_, shadow_bytes, 16u, &dcpu, &dhva, &doff) &&
                            dcpu != nullptr) {
                            uint8_t* dst = static_cast<uint8_t*>(dcpu);
                            std::memset(dst, 0, shadow_bytes);
                            uint64_t off = 0ull;
                            while (off < shadow_bytes) {
                                uint64_t cg = 0ull;
                                const uint64_t tcpu = translate_span
                                                          ? translate_span(ssbo_gva + off, &cg, user)
                                                          : translate_va(ssbo_gva + off, user);
                                if (!translate_span) cg = 0x1000ull - ((ssbo_gva + off) & 0xFFFull);
                                if (tcpu < 0x100000ull || tcpu >= 0x4000000000ull || cg < 16ull) break;
                                const uint64_t take = std::min<uint64_t>(shadow_bytes - off, cg) & ~15ull;
                                if (capture_reads_) capture_reads_->Observe(tcpu, take);
                                for (uint64_t k = 0ull; k < take; k += 16ull) {
                                    uint64_t egva = 0ull;
                                    uint32_t esz = 0u, epad = 0u;
                                    std::memcpy(&egva, fastmem_base + tcpu + k, 8u);
                                    std::memcpy(&esz, fastmem_base + tcpu + k + 8u, 4u);
                                    std::memcpy(&epad, fastmem_base + tcpu + k + 12u, 4u);
                                    egva &= 0xFFFFFFFFFFull;
                                    uint64_t ehva = 0ull;
                                    uint32_t out_sz = 0u;
                                    if (egva >= 0x100000ull && esz > 0u) {
                                        const uint32_t req = std::min<uint32_t>(esz, 64u * 1024u * 1024u);
                                        const uint64_t g_al = egva & ~15ull;
                                        const uint64_t delta = egva - g_al;
                                        uint32_t hsz = 0u;
                                        const uint64_t raw_h = ResolvePersistentSsbo(
                                            fastmem_base, g_al, req + static_cast<uint32_t>(delta), false,
                                            translate_va, user, &hsz, translate_span,
                                            false, false, false, false, esz > 64u * 1024u * 1024u);
                                        if (raw_h != 0ull && hsz > delta) {
                                            ehva = raw_h + delta;
                                            out_sz = std::min<uint32_t>(req, hsz - static_cast<uint32_t>(delta));
                                        }
                                    }
                                    std::memcpy(dst + off + k, &ehva, 8u);
                                    std::memcpy(dst + off + k + 8u, &out_sz, 4u);
                                    std::memcpy(dst + off + k + 12u, &epad, 4u);
                                }
                                off += take;
                            }
                            ubo_ring_.FlushCpuRange(doff, shadow_bytes);
                            shva = dhva;
                            ssz = static_cast<uint32_t>(shadow_bytes);
                            StoreBdaTableCache(this, ssbo_gva, ssbo_sz_raw, shva, ssz, bda_frame);
                        }
                    }
                    if (shva != 0ull) { db[bi] = {shva, ssz}; }
                    continue;
                }
                if (is_bindless_table) {
                    uint64_t hb = 0ull;
                    uint32_t hsz = 0u;
                    if (ResolveBindlessCbufTableSpan(ssbo_gva, ssbo_sz_raw, fastmem_base, translate_span,
                                                     translate_va, nullptr, 0u, user, &hb, &hsz)) {
                        ssbo_gva = hb;
                        ssbo_sz_raw = hsz;
                        for (uint8_t k = 0u; k < cp->bindless_table_count; ++k) {
                            const auto& tb = cp->bindings[cp->bindless_table_ssbo_bi[k]];
                            if (tb.stage_mask == b.stage_mask && tb.cbuf_index == b.cbuf_index &&
                                tb.cbuf_offset == b.cbuf_offset &&
                                (di * 2u + k) < draw_bindless_table_bases_.size()) {
                                draw_bindless_table_bases_[di * 2u + k] = hb;
                            }
                        }
                    } else {
                        ssbo_gva = 0ull;
                        ssbo_sz_raw = 0ull;
                    }
                } else if (!is_hp_indirect && ssbo_gva >= 0x100000ull && (has_indirect || is_fixed_indirect)) {
                    const uint64_t ind_va = is_fixed_indirect ? ssbo_gva : (ssbo_gva + b.indirect_offset);
                    uint64_t ind_gva = 0ull;
                    if (ReadGuestBytesVa(fastmem_base, ind_va, &ind_gva, 8u,
                                         [&](uint64_t g) { return translate_va(g, user); })) {
                        ssbo_gva = ind_gva & 0xFFFFFFFFFFull;
                        ssbo_sz_raw = 0;
                    } else {
                        ssbo_gva = 0;
                    }
                }
                ssbo_gva &= ~15ull; // match profile.min_ssbo_alignment = 16!
                if (stage_ssbo_cnt[st_idx] < kMaxShaderBindings) {
                    stage_ssbo_gva[st_idx][stage_ssbo_cnt[st_idx]++] = ssbo_gva;
                }
                if (ssbo_gva >= 0x100000ull) {
                    uint32_t want_sz = 65536u;
                    bool need_indirect_probe = false;
                    bool mark_clamped_ro = false;
                    if (!has_indirect && !is_fixed_va && ssbo_sz_raw >= 4u && (ssbo_sz_raw & 3u) == 0u &&
                        ssbo_sz_raw <= 64u * 1024u * 1024u) {
                        want_sz = static_cast<uint32_t>(ssbo_sz_raw);
                    } else if (!is_fixed_va && ssbo_sz_raw >= 16u && ssbo_sz_raw <= 64u * 1024u * 1024u) {
                        want_sz = static_cast<uint32_t>(ssbo_sz_raw);
                    } else if (!is_fixed_va && ssbo_sz_raw > 64u * 1024u * 1024u && ssbo_sz_raw <= 256ull * 1024u * 1024u) {
                        want_sz = 64u * 1024u * 1024u;
                        if (!b.is_written) mark_clamped_ro = true;
                    } else if ((has_indirect || is_fixed_indirect) && !b.is_written && translate_span != nullptr) {
                        need_indirect_probe = true;
                    }
                    if (!is_bindless_table && !is_fixed_va && !has_indirect && cp->bindless_table_count > 0u) {
                        for (uint8_t k = 0u; k < cp->bindless_table_count; ++k) {
                            const auto& tb = cp->bindings[cp->bindless_table_ssbo_bi[k]];
                            if (tb.stage_mask == b.stage_mask && tb.cbuf_index == b.cbuf_index &&
                                tb.cbuf_offset == b.cbuf_offset) {
                                uint64_t dummy_hb = 0ull;
                                uint32_t dummy_hsz = 0u, tbl_sz = 0u;
                                if (ResolveBindlessCbufTableSpan(ssbo_gva, ssbo_sz_raw, fastmem_base, translate_span,
                                                                 translate_va, nullptr, 0u, user,
                                                                 &dummy_hb, &dummy_hsz, &tbl_sz) &&
                                    tbl_sz > want_sz) {
                                    want_sz = tbl_sz;
                                }
                                break;
                            }
                        }
                    }
                    const uint32_t sslot = static_cast<uint32_t>(((ssbo_gva >> 4) ^ (ssbo_gva >> 16)) & 1023u);
                    auto& sc = s_ssbo_cache[sslot];
                    const bool sc_sz_ok = (sc.hsz >= want_sz) ||
                                          (sc.clamped_ro != 0u && !b.is_written && want_sz >= 16u * 1024u * 1024u &&
                                           sc.hsz >= 16u * 1024u * 1024u);
                    bool sc_hit = (sc.epoch == s_frame_cache_epoch && sc.pool_epoch == ssbo_pool_epoch_ &&
                                   sc.gva == ssbo_gva &&
                                   sc.is_written >= (b.is_written ? 1u : 0u) &&
                                   sc.probed >= (need_indirect_probe ? 1u : 0u) &&
                                   sc_sz_ok);
                    if (sc_hit && sc.is_written == 0u && sc.gw_add_epoch != ssbo_gw_add_epoch_) {
                        if (OverlapsRecentGwOrAll(sc.gw_add_epoch, ssbo_gva, sc.hsz)) {
                            sc_hit = false;
                        } else {
                            sc.gw_add_epoch = ssbo_gw_add_epoch_;
                        }
                    }
                    if (sc_hit) {
                        db[bi] = {sc.hva, sc.hsz};
                    } else {
                        bool did_probe = false;
                        uint64_t resolve_gva = ssbo_gva;
                        uint64_t anchor_off = 0;
                        if (need_indirect_probe) {
                            const uint32_t cached_sz = find_probed_ssbo_sz(ssbo_gva);
                            if (cached_sz > 0u) {
                                if (cached_sz > want_sz) want_sz = cached_sz;
                            } else {
                                // Bounded pools (< 256 MiB) keep exact full size; unbounded general-heap pointers
                                // (>= 256 MiB) anchor down to a 4 MiB boundary with a 48 MiB window so nearby
                                // dynamic pointers coalesce into one entry instead of thrashing ssbo_pool_.
                                uint64_t total_c = 0;
                                constexpr uint64_t kMaxProbe = 256ull * 1024 * 1024;
                                constexpr uint32_t kUnboundedWindow = 48u * 1024u * 1024u;
                                while (total_c < kMaxProbe) {
                                    uint64_t cg = 0;
                                    const uint64_t cva = translate_span(ssbo_gva + total_c, &cg, user);
                                    if (cva < 0x100000ull || cva >= 0x4000000000ull || cg == 0) break;
                                    total_c += cg;
                                }
                                if (total_c >= kMaxProbe) {
                                    const uint64_t cand_anchor = ssbo_gva & ~0x3FFFFFull;
                                    bool anchor_ok = (cand_anchor >= 0x100000ull);
                                    uint64_t pos = cand_anchor;
                                    while (anchor_ok && pos < ssbo_gva) {
                                        uint64_t cg = 0;
                                        const uint64_t cva = translate_span(pos, &cg, user);
                                        if (cva < 0x100000ull || cva >= 0x4000000000ull || cg == 0) {
                                            anchor_ok = false;
                                            break;
                                        }
                                        pos += cg;
                                    }
                                    if (anchor_ok) {
                                        resolve_gva = cand_anchor;
                                        anchor_off = ssbo_gva - cand_anchor;
                                    }
                                    want_sz = kUnboundedWindow;
                                    mark_clamped_ro = true;
                                } else if (total_c > want_sz) {
                                    want_sz = static_cast<uint32_t>(total_c);
                                }
                                did_probe = true;
                            }
                        }
                        if (!b.is_written && want_sz >= 16u * 1024u * 1024u && anchor_off == 0ull &&
                            translate_span != nullptr) {
                            const uint64_t cand_anchor = ssbo_gva & ~0x3FFFFFull;
                            if (cand_anchor >= 0x100000ull && cand_anchor < ssbo_gva) {
                                bool anchor_ok = true;
                                uint64_t pos = cand_anchor;
                                while (pos < ssbo_gva) {
                                    uint64_t cg = 0;
                                    const uint64_t cva = translate_span(pos, &cg, user);
                                    if (cva < 0x100000ull || cva >= 0x4000000000ull || cg == 0) {
                                        anchor_ok = false;
                                        break;
                                    }
                                    pos += cg;
                                }
                                if (anchor_ok) {
                                    resolve_gva = cand_anchor;
                                    anchor_off = ssbo_gva - cand_anchor;
                                    if (want_sz < 64u * 1024u * 1024u && mark_clamped_ro) {
                                        want_sz = 64u * 1024u * 1024u;
                                    }
                                    mark_clamped_ro = true;
                                }
                            } else if (want_sz >= 64u * 1024u * 1024u) {
                                mark_clamped_ro = true;
                            }
                        }
                        bool ephemeral_ok = false;
                        if (job_allow_ephemeral_ro_ssbo_ && !b.is_written &&
                            !has_indirect && !is_fixed_va && !need_indirect_probe &&
                            (ssbo_sz_raw >> 32) == 0ull && ssbo_sz_raw >= 4ull && (ssbo_sz_raw & 3ull) == 0ull &&
                            ssbo_sz_raw <= 131072ull && fastmem_base != nullptr) {
                            // Never bypass an already-registered persistent SSBO (matches worker find_ssbo_ro):
                            // keeps live + replay bindings coherent with ssbo_pool_ and avoids split-brain copies.
                            bool already_persistent = false;
                            if (!ssbo_hash_.empty()) {
                                uint64_t sh = (ssbo_gva >> 4) * 0x9e3779b97f4a7c15ull;
                                sh ^= sh >> 33;
                                size_t sl = static_cast<size_t>(sh) & (kSsboCacheBuckets - 1u);
                                for (size_t pr = 0u; pr < 64u; ++pr) {
                                    const int32_t eidx = ssbo_hash_[sl];
                                    if (eidx < 0) break;
                                    if (ssbo_entries_[static_cast<size_t>(eidx)].guest_va == ssbo_gva) {
                                        already_persistent = true;
                                        break;
                                    }
                                    sl = (sl + 1u) & (kSsboCacheBuckets - 1u);
                                }
                            }
                            const uint32_t copy_sz = static_cast<uint32_t>(ssbo_sz_raw);
                            const uint32_t alloc_sz = ((copy_sz < 256u ? 256u : copy_sz) + 63u) & ~63u;
                            if (!already_persistent) {
                                for (const uint32_t ridx : large_ro_ssbo_indices_) {
                                    const auto& le = ssbo_entries_[ridx];
                                    if (!le.gpu_written && le.size >= 4u * 1024u * 1024u &&
                                        ssbo_gva >= le.guest_va && ssbo_gva + copy_sz <= le.guest_va + le.size) {
                                        already_persistent = true;
                                        break;
                                    }
                                }
                            }
                            const size_t ubo_used = ubo_ring_.UsedBytesSlot(cur_ubo_slot_);
                            const size_t ubo_lim = ubo_ring_.LimitSlot(cur_ubo_slot_);
                            const size_t ubo_reserve = (ubo_ring_.Capacity() >= (128ull << 20)) ? (32ull << 20) : 0u;
                            RefreshAllGwRanges();
                            if (!already_persistent &&
                                ubo_used + alloc_sz + ubo_reserve <= ubo_lim &&
                                !OverlapsAllGwRanges(ssbo_gva, alloc_sz) &&
                                !OverlapsGpuCopyDstFast(ssbo_gva, alloc_sz)) {
                                uint64_t first_cg = 0u;
                                const uint64_t first_cva = translate_span
                                                               ? translate_span(ssbo_gva, &first_cg, user)
                                                               : translate_va(ssbo_gva, user);
                                if (first_cva >= 0x100000ull && first_cva < 0x4000000000ull) {
                                    void* dcpu = nullptr;
                                    uint64_t dhva = 0ull;
                                    if (ubo_ring_.AllocateAtomicSlot(cur_ubo_slot_, alloc_sz, 64u, &dcpu, &dhva) &&
                                        dcpu != nullptr) {
                                        uint8_t* dst = static_cast<uint8_t*>(dcpu);
                                        size_t copied = 0u;
                                        if (translate_span != nullptr) {
                                            while (copied < copy_sz) {
                                                uint64_t cg = 0u;
                                                const uint64_t cva = (copied == 0u)
                                                                         ? (cg = first_cg, first_cva)
                                                                         : translate_span(ssbo_gva + copied, &cg, user);
                                                if (cva < 0x100000ull || cva >= 0x4000000000ull || cg == 0u) break;
                                                const size_t rem = copy_sz - copied;
                                                const size_t take = (cg < rem) ? static_cast<size_t>(cg) : rem;
                                                std::memcpy(dst + copied, fastmem_base + cva, take);
                                                if (capture_reads_) capture_reads_->Observe(cva, take);
                                                copied += take;
                                            }
                                        } else {
                                            while (copied < copy_sz) {
                                                const uint64_t g = ssbo_gva + copied;
                                                const uint64_t cva = (copied == 0u) ? first_cva : translate_va(g, user);
                                                if (cva < 0x100000ull || cva >= 0x4000000000ull) break;
                                                const size_t pg_rem = 0x1000u - static_cast<size_t>(g & 0xFFFu);
                                                const size_t rem = copy_sz - copied;
                                                const size_t take = (pg_rem < rem) ? pg_rem : rem;
                                                std::memcpy(dst + copied, fastmem_base + cva, take);
                                                if (capture_reads_) capture_reads_->Observe(cva, take);
                                                copied += take;
                                            }
                                        }
                                        if (copied < alloc_sz) std::memset(dst + copied, 0, alloc_sz - copied);
                                        db[bi] = {dhva, alloc_sz};
                                        s_ssbo_cache[sslot] = {ssbo_gva, dhva, want_sz, alloc_sz, s_frame_cache_epoch,
                                                               ssbo_pool_epoch_, ssbo_gw_add_epoch_, 0u, 0u, 0u};
                                        ephemeral_ok = true;
                                    }
                                }
                            }
                        }
                        if (!ephemeral_ok) {
                            uint32_t hsz = 0;
                            const uint64_t raw_hva = ResolvePersistentSsbo(
                                fastmem_base, resolve_gva, want_sz, b.is_written, translate_va, user, &hsz,
                                translate_span, false, false, false, false, mark_clamped_ro,
                                d.pass_index + 1u);
                            const uint64_t hva = (raw_hva != 0 && hsz > anchor_off) ? (raw_hva + anchor_off) : 0ull;
                            if (hva != 0) {
                                hsz -= static_cast<uint32_t>(anchor_off);
                                if (did_probe && hsz + anchor_off >= want_sz) mark_probed_ssbo(resolve_gva);
                                db[bi] = {hva, hsz};
                                s_ssbo_cache[sslot] = {ssbo_gva, hva, want_sz, hsz, s_frame_cache_epoch,
                                                       ssbo_pool_epoch_, ssbo_gw_add_epoch_,
                                                       static_cast<uint8_t>(b.is_written ? 1u : 0u),
                                                       static_cast<uint8_t>(need_indirect_probe ? 1u : 0u),
                                                       static_cast<uint8_t>(mark_clamped_ro ? 1u : 0u)};
                            }
                        }
                    }
                }
                if (dbg_f600) {
                    platform::Log("gpu_dbg:   SSBO p[%u] bi=%zu st=%u cb=%u off=0x%x ind=0x%x wr=%d gva=0x%llx hva=0x%llx sz=%u raw_sz=%llu",
                                  d.pass_index, bi, st_idx, b.cbuf_index, b.cbuf_offset, b.indirect_offset,
                                  b.is_written ? 1 : 0, static_cast<unsigned long long>(ssbo_gva),
                                  static_cast<unsigned long long>(db[bi].a), static_cast<uint32_t>(db[bi].b),
                                  static_cast<unsigned long long>(ssbo_sz_raw));
                }
                continue;
            }
            const uint32_t arr_cnt =
                (b.type == 2u && b.count > 1u && bi < cp->binding_array_base.size() && cp->binding_array_base[bi] != 0u)
                    ? ((b.count <= 256u) ? b.count : 256u)
                    : 1u;
            const uint32_t arr_base = (arr_cnt > 1u) ? cp->binding_array_base[bi] : 0u;
            if (b.type == 2u || b.type == 4u || b.type == 5u) {
                db[bi] = {0ull, 0ull};
                for (uint32_t ai = 1u; ai < arr_cnt; ++ai) {
                    if (arr_base + (ai - 1u) < db_cnt) db[arr_base + (ai - 1u)] = {0ull, 0ull};
                }
            }
            if (!has_tic_pool || (b.type != 2u && b.type != 4u && b.type != 5u) || b.cbuf_index >= 18u) {
                if (dbg_f600) {
                    platform::Log("gpu_dbg: f600 SKIP p[%u] bi=%zu type=%u cb=%u off=0x%x",
                                  d.pass_index, bi, b.type, b.cbuf_index, b.cbuf_offset);
                }
                continue;
            }
            const uint32_t st_idx = shader::StageMaskToCbufStage(b.stage_mask);
            auto read_draw_cbuf_u32 = [&](uint32_t cidx, uint32_t coff, bool* ok_out) -> uint32_t {
                uint32_t v = 0;
                if (cidx < 18u) {
                    const auto cs = dr.GetCbufSlot(st_idx, cidx);
                    const uint8_t* cptr =
                        (cs.has_valid && coff + 4u <= cs.size)
                            ? TryMapCbufHostPtr(cs.host_va, coff, 4u)
                            : nullptr;
                    if (cptr != nullptr) {
                        std::memcpy(&v, cptr, 4);
                        if (ok_out) *ok_out = true;
                    } else if (cs.has_guest && cs.guest_va != 0ull) {
                        if (ReadGuestBytesVa(fastmem_base, cs.guest_va + coff, &v, 4u,
                                             [&](uint64_t g) { return translate_va(g, user); })) {
                            if (ok_out) *ok_out = true;
                        }
                    }
                }
                return v;
            };
            for (uint32_t ai = 0u; ai < arr_cnt; ++ai) {
            if (ai > 0u && arr_base + (ai - 1u) >= db_cnt) break;
            DrawBoundSlot& out_slot = (ai == 0u) ? db[bi] : db[arr_base + (ai - 1u)];
            uint32_t handle = 0;
            bool got_handle = false;
            if (b.handle_program != 0xFFFFFFFFu && b.handle_program < cp->handle_programs.size()) {
                struct HpCtx {
                    const decltype(read_draw_cbuf_u32)* rc;
                    const uint64_t* ssbos;
                    uint32_t ssbo_cnt;
                    const uint8_t* fastmem;
                    uint64_t (*tva)(uint64_t, void*);
                    void* tuser;
                } hctx{&read_draw_cbuf_u32, stage_ssbo_gva[st_idx], stage_ssbo_cnt[st_idx],
                       fastmem_base, translate_va, user};
                handle = shader::descriptor::Resolve(
                    cp->handle_programs[b.handle_program],
                    [](uint32_t ci, uint32_t co, void* u) -> uint32_t {
                        return (*static_cast<HpCtx*>(u)->rc)(ci, co, nullptr);
                    },
                    [](uint32_t sb, uint32_t off, void* u) -> uint32_t {
                        const auto* c = static_cast<HpCtx*>(u);
                        if (sb >= c->ssbo_cnt || c->ssbos[sb] < 0x100000ull) return 0u;
                        const uint64_t cpu = c->tva(c->ssbos[sb] + off, c->tuser);
                        if (cpu < 0x100000ull || cpu >= 0x4000000000ull) return 0u;
                        uint32_t v = 0;
                        std::memcpy(&v, c->fastmem + cpu, 4);
                        return v;
                    },
                    &hctx, ai, fastmem_base, [&](uint64_t address) { return translate_va(address,user); });
                got_handle = (handle != 0u);
            } else {
                const uint32_t elem_off = shader::DescriptorArrayElementOffset(b.cbuf_offset, ai, b.size_shift);
                const uint32_t prim = read_draw_cbuf_u32(b.cbuf_index, elem_off, &got_handle);
                handle = prim << b.shift_left;
                if (b.has_secondary) {
                    const uint32_t sec = read_draw_cbuf_u32(b.sec_cbuf_index, b.sec_cbuf_offset, nullptr);
                    handle |= (sec << b.sec_shift_left);
                }
            }
            if (!got_handle) {
                if (dbg_f600) {
                    platform::Log("gpu_dbg: f600 NO_HANDLE p[%u] bi=%zu st=%u cb=%u off=0x%x ring_va=0x%llx sz=%u guest_va=0x%llx",
                                  d.pass_index, bi, st_idx, b.cbuf_index, b.cbuf_offset,
                                  static_cast<unsigned long long>(dr.CbufGpuVa(st_idx, b.cbuf_index)),
                                  dr.CbufSize(st_idx, b.cbuf_index),
                                  static_cast<unsigned long long>(dr.GuestCbufVa(st_idx, b.cbuf_index)));
                }
                continue;
            }
            const uint32_t tic_idx = handle & 0xFFFFFu;
            if (tic_idx >= 1048576u) continue;
            const uint32_t tsc_idx = (handle >> 20) & 0xFFFu;
            if (b.type == 4u || b.type == 5u) {
                uint32_t tic[8]{};
                if (!read_tic_entry(tic_idx, tic)) continue;
                if (tic_idx == 0u && (tic[0] | tic[1] | tic[2] | tic[3]) == 0u) continue;
                const TexelBufferInfo tb = DecodeTexelBufferTic(tic, b.img_format, b.type == 5u,
                                                                b.type == 4u && b.tex_type != 0u);
                uint32_t hsz = 0;
                const uint64_t hva = ResolvePersistentSsbo(
                    fastmem_base, tb.gva, tb.want_sz, b.type == 5u, translate_va, user, &hsz, translate_span,
                    false, false, false, false, false, d.pass_index + 1u);
                if (hva != 0) {
                    const uint32_t eff_sz = ClampTexelBufferRange(hsz, tb.byte_size, tb.bpp);
                    out_slot = {hva, (static_cast<uint64_t>(static_cast<uint32_t>(tb.vk_fmt)) << 32) |
                                     static_cast<uint64_t>(eff_sz)};
                } else {
                    out_slot = {0ull, 0ull};
                }
                continue;
            }
            if (has_tsc_pool) {
                const uint32_t sslot = tsc_idx & 1023u;
                if (s_tsc_cache[sslot].epoch == s_frame_cache_epoch &&
                    s_tsc_cache[sslot].pool_va == tsc_pool_key &&
                    s_tsc_cache[sslot].tsc_idx == tsc_idx) {
                    out_slot.b = s_tsc_cache[sslot].sampler;
                } else {
                    uint32_t tsc[8]{};
                    if (read_tsc_entry(tsc_idx, tsc) && (tsc_idx > 0u || (tsc[0] | tsc[1]) != 0u)) {
                        const uint64_t sh = reinterpret_cast<uint64_t>(tex_cache_.GetOrCreateSampler(tsc));
                        out_slot.b = sh;
                        s_tsc_cache[sslot] = {tsc_pool_key, tsc_idx, s_frame_cache_epoch, sh};
                    }
                }
            }
            auto match_cur_pass_mrt = [&](uint64_t gva) -> int {
                if (gva == 0ull || d.pass_index >= passes.size()) return -1;
                const auto& pb_chk = passes[d.pass_index];
                if (gva == cur_pass_rt) return 0;
                const uint32_t rc = (pb_chk.rt_count <= 8u) ? pb_chk.rt_count : 8u;
                for (uint32_t ri = 0u; ri < rc; ++ri) {
                    if (pb_chk.rt_vas[ri] == gva) return static_cast<int>(ri);
                }
                return -1;
            };
            auto apply_min_lod_clamp = [&](const CachedTexture* eff) {
                if (!eff || __builtin_expect(eff->min_lod_clamp == 0u, 1)) return;
                VkSampler cs = VK_NULL_HANDLE;
                if (has_tsc_pool) {
                    uint32_t tsc[8]{};
                    if (read_tsc_entry(tsc_idx, tsc) && (tsc_idx > 0u || (tsc[0] | tsc[1]) != 0u)) {
                        cs = tex_cache_.GetOrCreateSampler(tsc, eff->min_lod_clamp);
                    } else {
                        cs = tex_cache_.GetOrCreateClampedDefaultSampler(eff->min_lod_clamp);
                    }
                } else {
                    cs = tex_cache_.GetOrCreateClampedDefaultSampler(eff->min_lod_clamp);
                }
                out_slot.b = reinterpret_cast<uint64_t>(cs);
            };
            const uint32_t tic_key = tic_idx | ((b.tex_type == 3u) ? (1u << 20) : 0u) |
                                     (dr.is_maxwell_sass ? (1u << 21) : 0u);
            const uint32_t tslot = (tic_idx ^ ((b.tex_type == 3u) ? 2048u : 0u) ^
                                    (dr.is_maxwell_sass ? 1024u : 0u)) & 4095u;
            if (!dbg_f600 && s_tic_cache[tslot].epoch == s_frame_cache_epoch &&
                s_tic_cache[tslot].pool_va == tic_pool_key && s_tic_cache[tslot].tic_idx == tic_key &&
                s_tic_cache[tslot].tex != nullptr &&
                match_cur_pass_mrt(s_tic_cache[tslot].tex->gpu_va) < 0 &&
                (cur_pass_zeta == 0ull || s_tic_cache[tslot].tex->gpu_va != cur_pass_zeta)) {
                if (capture_reads_) {
                    uint32_t dummy_tic[8]{};
                    (void)read_tic_entry(tic_idx, dummy_tic);
                }
                if (b.tex_type == 3u && s_tic_cache[tslot].tex->view_is_2d &&
                    s_tic_cache[tslot].tex->view_2d_array == VK_NULL_HANDLE) {
                    tex_cache_.Ensure2dArrayView(s_tic_cache[tslot].tex);
                }
                apply_min_lod_clamp(s_tic_cache[tslot].tex);
                out_slot.a = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(s_tic_cache[tslot].tex));
                continue;
            }

            uint32_t tic[8]{};
            const bool got_tic_r = read_tic_entry(tic_idx, tic);
            if (!got_tic_r) continue;
            const uint32_t tic_fmt = tic[0] & 0x7Fu;
            const uint64_t tex_gva = (static_cast<uint64_t>(tic[2] & 0xFFFFu) << 32) | tic[1];
            const uint32_t hdr_ver = (tic[2] >> 21) & 7u;
            const uint32_t width = (tic[4] & 0xFFFFu) + 1u;
            const uint32_t height = (tic[5] & 0xFFFFu) + 1u;
            const uint32_t depth = ((tic[5] >> 16) & 0x3FFFu) + 1u;
            const uint32_t tex_type = (tic[4] >> 23) & 0xFu;
            const bool srgb = ((tic[4] >> 22) & 1u) != 0;
            if (dbg_f600) {
                platform::Log("gpu_dbg:   TEX p[%u] bi=%zu st=%u cb=%u off=0x%x hp=0x%x h=0x%08x gva=0x%llx %ux%ux%u type=%u fmt=0x%02x srgb=%u swiz=0x%03x",
                              d.pass_index, bi, st_idx, b.cbuf_index, b.cbuf_offset, b.handle_program, handle,
                              static_cast<unsigned long long>(tex_gva),
                              width, height, depth, tex_type, tic_fmt, srgb ? 1u : 0u, (tic[0] >> 19) & 0xFFFu);
            }
            const uint32_t max_dim = 16384u;
            if (tex_gva < 0x100000ull || width == 0 || height == 0 || width > max_dim || height > max_dim) continue;
            // If this texture matches the current pass's own RT VA, copy it to a per-dimension scratch slot in [kMaxRtSlots-6 .. kMaxRtSlots-2]
            // so passes of different sizes (e.g. 640x360 bloom vs 2560x1440 tonemap) NEVER destroy or clobber each other's scratch image!
            // Never hijack 3D / Cube / CubeArray TICs into a 2D rt_pool_ scratch view; they resolve cleanly to vol_pool_
            // (different-size cubemaps reusing a scratch VA) or trigger PrepareMipFeedback when targeting a sub-mip of the same VkImage.
            const bool is_non_2d_vol_tic = (tex_type == 2u || tex_type == 3u || tex_type == 8u);
            const int self_mrt = is_non_2d_vol_tic ? -1 : match_cur_pass_mrt(tex_gva);
            if (self_mrt >= 0 && d.pass_index < passes.size()) {
                auto& pb = passes[d.pass_index];
                const uint32_t rti = static_cast<uint32_t>(self_mrt);
                uint32_t sw = pb.width, sh = pb.height;
                norm_rt_dim(sw, sh);
                constexpr uint32_t kScratchFirst = kMaxRtSlots - 11u;
                constexpr uint32_t kScratchLast = kMaxRtSlots - 2u;
                uint32_t scratch_s = kScratchLast;
                if ((pb.self_sample_rt_mask & (1u << rti)) != 0u &&
                    pb.self_scratch_slots[rti] >= kScratchFirst &&
                    pb.self_scratch_slots[rti] <= kScratchLast) {
                    scratch_s = pb.self_scratch_slots[rti];
                } else {
                    auto used_by_other_mrt = [&](uint32_t cand_ss) -> bool {
                        for (uint32_t o = 0u; o < 8u; ++o) {
                            if (o != rti && (pb.self_sample_rt_mask & (1u << o)) != 0u &&
                                pb.self_scratch_slots[o] == cand_ss) {
                                return true;
                            }
                        }
                        return false;
                    };
                    bool found_s = false;
                    const VkFormat scratch_fmt = ResolvePassRtFormat(pb, rti, false);
                    // 1. Prefer exact (width, height, exact vk_fmt, same tex_gva) so distinct MRTs/passes
                    //    keep stable scratch slots with zero cross-pass VA mutation or UNORM/SRGB aliasing.
                    for (uint32_t ss = kScratchFirst; ss <= kScratchLast; ++ss) {
                        if (used_by_other_mrt(ss)) continue;
                        if (rt_pool_[ss].image != VK_NULL_HANDLE && rt_pool_[ss].width == sw &&
                            rt_pool_[ss].height == sh && rt_pool_[ss].vk_fmt == scratch_fmt &&
                            rt_pool_[ss].tex.gpu_va == tex_gva) {
                            scratch_s = ss;
                            found_s = true;
                            break;
                        }
                    }
                    // 2. Reuse an existing same-format scratch slot not yet used in this frame.
                    if (!found_s) {
                        for (uint32_t ss = kScratchFirst; ss <= kScratchLast; ++ss) {
                            if (used_by_other_mrt(ss)) continue;
                            if (rt_pool_[ss].image != VK_NULL_HANDLE && rt_pool_[ss].width == sw &&
                                rt_pool_[ss].height == sh && rt_pool_[ss].vk_fmt == scratch_fmt &&
                                rt_pool_[ss].last_used_frame < cur_rt_frame) {
                                scratch_s = ss;
                                found_s = true;
                                break;
                            }
                        }
                    }
                    // 3. Allocate an empty scratch slot for exact scratch_fmt before sharing or resizing.
                    if (!found_s) {
                        for (uint32_t ss = kScratchFirst; ss <= kScratchLast; ++ss) {
                            if (used_by_other_mrt(ss)) continue;
                            if (rt_pool_[ss].image == VK_NULL_HANDLE &&
                                EnsureRtSlotSize(ss, sw, sh, scratch_fmt, /*allow_pool_evict=*/false)) {
                                scratch_s = ss;
                                found_s = true;
                                break;
                            }
                        }
                    }
                    // 4. Share a same-format scratch slot used by an earlier pass in this frame (barrier-separated).
                    if (!found_s) {
                        for (uint32_t ss = kScratchFirst; ss <= kScratchLast; ++ss) {
                            if (used_by_other_mrt(ss)) continue;
                            if (rt_pool_[ss].image != VK_NULL_HANDLE && rt_pool_[ss].width == sw &&
                                rt_pool_[ss].height == sh && rt_pool_[ss].vk_fmt == scratch_fmt) {
                                scratch_s = ss;
                                found_s = true;
                                break;
                            }
                        }
                    }
                    // 5. Fallback: resize an unused-this-frame scratch slot to exact scratch_fmt.
                    if (!found_s) {
                        uint32_t avail_s = kMaxRtSlots;
                        for (uint32_t ss = kScratchFirst; ss <= kScratchLast; ++ss) {
                            if (used_by_other_mrt(ss)) continue;
                            if (rt_pool_[ss].image == VK_NULL_HANDLE || rt_pool_[ss].last_used_frame < cur_rt_frame) {
                                avail_s = ss;
                                break;
                            }
                        }
                        if (avail_s > kScratchLast ||
                            !EnsureRtSlotSize(avail_s, sw, sh, scratch_fmt, /*allow_pool_evict=*/false)) {
                            continue;
                        }
                        scratch_s = avail_s;
                    }
                    pb.self_sample_rt_mask |= static_cast<uint8_t>(1u << rti);
                    pb.self_scratch_slots[rti] = static_cast<uint16_t>(scratch_s);
                    if (rti == 0u) {
                        pb.self_sample_rt = true;
                        pb.self_scratch_slot = static_cast<uint16_t>(scratch_s);
                    }
                }
                if (d.pass_index < pass_first_self_sample_draw_.size() &&
                    di < pass_first_self_sample_draw_[d.pass_index]) {
                    pass_first_self_sample_draw_[d.pass_index] = di;
                }
                rt_pool_[scratch_s].last_used_frame = cur_rt_frame;
                rt_pool_[scratch_s].tex.gpu_va = tex_gva;
                rt_pool_[scratch_s].tex_unorm.gpu_va = tex_gva;
                rt_pool_[scratch_s].tex_e5b9g9r9.gpu_va = tex_gva;
                const uint32_t scratch_swiz = (tic[0] >> 19) & 0xFFFu;
                const SurfaceViewVariant scratch_var =
                    (rt_pool_[scratch_s].is_srgb && !srgb && rt_pool_[scratch_s].view_unorm != VK_NULL_HANDLE)
                        ? SurfaceViewVariant::Unorm
                        : SurfaceViewVariant::Default;
                const CachedTexture* stex = GetRtSwizzledView(
                    rt_pool_[scratch_s], scratch_var, scratch_swiz, tic_fmt, /*allow_create=*/true, tex_gva,
                    b.tex_type == 3u);
                if (stex == nullptr) stex = &rt_pool_[scratch_s].tex;
                out_slot.a = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(stex));
                continue; // never poison s_tic_cache for a self-referencing RT!
            }
            // If this draw BOTH writes depth and samples the active depth buffer, snapshot depth to the
            // reserved scratch depth slot (kMaxDepthSlots - 1) before the pass so sampling stays hazard-free.
            if (cur_pass_zeta != 0ull && tex_gva == cur_pass_zeta && d.pass_index < passes.size()) {
                auto& pb = passes[d.pass_index];
                constexpr uint32_t kScratchDepthSlot = kMaxDepthSlots - 1u;
                const uint32_t dsw = (pb.zeta_width >= 16u) ? pb.zeta_width : ((pb.width >= 16u) ? pb.width : width);
                const uint32_t dsh = (pb.zeta_height >= 16u) ? pb.zeta_height : ((pb.height >= 16u) ? pb.height : height);
                const VkFormat scratch_dfmt = (pb.zeta_fmt == 0x13u) ? VK_FORMAT_D16_UNORM : VK_FORMAT_D32_SFLOAT_S8_UINT;
                bool got_scratch_dp = EnsureDepthSlot(kScratchDepthSlot, dsw, dsh, 1u, scratch_dfmt);
                if (!got_scratch_dp && (dsw > 1920u || dsh > 1080u)) {
                    got_scratch_dp = EnsureDepthSlot(kScratchDepthSlot, dsw >> 1, dsh >> 1, 1u, scratch_dfmt);
                }
                if (got_scratch_dp) {
                    pb.self_sample_depth = true;
                    if (d.pass_index < pass_first_self_sample_draw_.size() &&
                        di < pass_first_self_sample_draw_[d.pass_index]) {
                        pass_first_self_sample_draw_[d.pass_index] = di;
                    }
                    depth_pool_[kScratchDepthSlot].last_used_frame = cur_rt_frame;
                    depth_pool_[kScratchDepthSlot].tex.gpu_va = tex_gva;
                    const uint32_t d_swiz = (tic[0] >> 19) & 0xFFFu;
                    const uint32_t d_ct = tegra::TicSampledCompType(tic[0]);
                    const CachedTexture* dtex = GetDepthSwizzledView(
                        depth_pool_[kScratchDepthSlot], tex_type == 5u, d_swiz, tic_fmt, d_ct,
                        /*allow_create=*/true, tex_gva);
                    if (dtex == nullptr) dtex = &depth_pool_[kScratchDepthSlot].tex;
                    out_slot.a = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(dtex));
                    continue;
                }
                // Never fall through to tex_cache_.Resolve(cur_pass_zeta): cur_pass_zeta is GPU-only
                // depth memory whose unallocated guest pages would trigger page-fault stalls and depth=0 fog.
                if (fallback_tex_ != nullptr) {
                    out_slot.a = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(fallback_tex_));
                    continue;
                }
            }
            if (tex_type == 3u) {
                const uint64_t cube_cva = (image_registry_.HasAnyCpuVa() && translate_va != nullptr)
                                              ? translate_valid_cva(tex_gva)
                                              : 0ull;
                if (const auto* view = ResolveSingleCubeMip(tic, cur_rt_frame, nullptr, true, nullptr, cube_cva)) {
                    out_slot.a = reinterpret_cast<uintptr_t>(view);
                    s_tic_cache[tslot] = {tic_pool_key, tic_key, s_frame_cache_epoch, view};
                    continue;
                }
            }
            const uint32_t comp_type = (tic[0] >> 7) & 7u;
            const uint32_t swizzle_bits = (tic[0] >> 19) & 0xFFFu;
            bool matched_rt = false;
            int32_t skipped_promo_rt_slot = -1;
            // Unified VA-interval lookup across vol_pool_, rt_pool_, and depth_pool_ (exact + GOB-padded + sub-mip/layer).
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
                {
                    const uint32_t q_min_lod = tic[7] & 0xFu;
                    const uint32_t q_max_lod = (tic[7] >> 4) & 0xFu;
                    if (q_min_lod == q_max_lod && ((tic[3] >> 28) & 0xFu) > 0u) {
                        sq.single_mip = static_cast<int8_t>(q_min_lod);
                    }
                }
                sq.exclude_depth_va = cur_pass_zeta;
                if ((tex_type == 3u || tex_type == 8u) && sq.want_vk_fmt != VK_FORMAT_UNDEFINED) {
                    const uint32_t q_nmip = ((tic[3] >> 28) & 0xFu) + 1u;
                    TegraMipLevelInfo q_tmi[16]{};
                    size_t q_stride = 0u;
                    ComputeTegraMipLayout(width, height, 1u, 1u, 1u, SurfaceFormatBpp(sq.want_vk_fmt),
                                          1u << ((tic[3] >> 3) & 7u), 1u, (tic[3] >> 10) & 7u,
                                          q_nmip, false, q_tmi, &q_stride);
                    sq.layer_stride = static_cast<uint64_t>(q_stride);
                    sq.min_mips = q_nmip;
                }
                SurfaceMatch sm = image_registry_.Find(sq);
                if (!sm.matched && image_registry_.HasAnyCpuVa()) {
                    const uint64_t tcva = translate_valid_cva(tex_gva);
                    if (tcva != 0ull) sm = image_registry_.FindByCpuVa(tcva, sq);
                }
                if (sm.matched) {
                    // Preserve MRT 2D-Array / Cubemap / mipmapped 2D RT promotion when a single-layer/single-mip RT matches.
                    bool eligible_2d_array_promo =
                        (tex_type == 5u) &&
                        ((depth >= 2u && depth <= 24u && width <= 2048u && height <= 2048u) ||
                         (depth > 24u && depth <= 128u && width <= 512u && height <= 512u));
                    if (tex_type == 5u && depth >= 2u && MARIACHII_HOT_HAS_ACTIVE(hot::HotSlot::ResolvePolicy)) {
                        bool hot_ok = false;
                        uint32_t hot_dec = 0u;
                        MARIACHII_HOT_CALL_GUARDED(
                            hot::HotSlot::ResolvePolicy, hot::HotResolveOps, hot::HotReaderId::RenderThread,
                            check_2d_array_promo, hot_ok, hot_dec,
                            tex_gva, width, height, depth, ((tic[3] >> 28) & 0xFu) + 1u,
                            static_cast<uint32_t>(sq.want_vk_fmt), 0u, hot::kHotResolveFlagEligibility);
                        if (hot_ok && hot_dec == 1u) eligible_2d_array_promo = true;
                        else if (hot_ok && hot_dec == 2u) eligible_2d_array_promo = false;
                    }
                    bool skip_rt_for_mrt_promote =
                        (sm.kind == SurfaceKind::Rt) &&
                        (eligible_2d_array_promo ||
                         ((tex_type == 8u || tex_type == 3u) && width == height && width >= 4u && width <= 512u && depth >= 1u && depth <= 4u));
                    if (!skip_rt_for_mrt_promote && sm.kind == SurfaceKind::Rt &&
                        (tex_type == 1u || tex_type == 7u) && ((tic[3] >> 28) & 0xFu) >= 1u &&
                        width <= 2048u && height <= 2048u && sq.want_vk_fmt != VK_FORMAT_UNDEFINED) {
                        const uint32_t bh_2 = 1u << ((tic[3] >> 3) & 7u);
                        const uint32_t tws_2 = (tic[3] >> 10) & 7u;
                        const uint32_t nmip_2 = ((tic[3] >> 28) & 0xFu) + 1u;
                        const uint32_t bpp_2 = SurfaceFormatBpp(sq.want_vk_fmt);
                        if (nmip_2 >= 2u && nmip_2 <= 8u && bpp_2 > 0u) {
                            TegraMipLevelInfo tmi_2[16]{};
                            size_t stride_2 = 0u;
                            ComputeTegraMipLayout(width, height, 1u, 1u, 1u, bpp_2, bh_2, 1u, tws_2, nmip_2, false, tmi_2, &stride_2);
                            if (HasMatchingSubMipRt(tex_gva, width, height, nmip_2, bpp_2, tmi_2,
                                                    sq.want_vk_fmt, tic_fmt)) {
                                skip_rt_for_mrt_promote = true;
                            }
                        }
                    }
                    if (!skip_rt_for_mrt_promote) {
                        if (sm.kind == SurfaceKind::Vol && tex_type == 2u && sm.slot < vol_pool_active_) {
                            const uint32_t hdr_v = (tic[2] >> 21) & 7u;
                            if (hdr_v == 3u || hdr_v == 4u) {
                                auto& v3d = vol_pool_[sm.slot];
                                if (v3d.z_block_depth == 0u || v3d.z_slab_stride == 0ull) {
                                    v3d.z_block_depth = std::clamp<uint32_t>(1u << ((tic[3] >> 6) & 7u), 1u, 16u);
                                }
                            }
                        }
                        const CachedTexture* crop_tex = nullptr;
                        if (sm.kind == SurfaceKind::Rt && sm.slot < kMaxRtSlots &&
                            (tex_type == 1u || tex_type == 7u) && width >= 16u && height >= 16u &&
                            width <= rt_pool_[sm.slot].width && height <= rt_pool_[sm.slot].height &&
                            (width < rt_pool_[sm.slot].width || height < rt_pool_[sm.slot].height)) {
                            crop_tex = TryResolveRtSubCropTexture(
                                sm.slot, width, height, sm.view, swizzle_bits, tic_fmt,
                                b.tex_type == 3u, cur_rt_frame, d.pass_index, &passes);
                        }
                        if (crop_tex != nullptr) {
                            out_slot.a = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(crop_tex));
                            last_any_matched_rt_ = true;
                            matched_rt = true;
                        } else {
                            const uint32_t reg_ct = (sm.kind == SurfaceKind::Depth)
                                                        ? tegra::TicSampledCompType(tic[0]) : comp_type;
                            uint32_t tic_base_mip = 0u, tic_mip_count = 0u;
                            DecodeTicMipRange(tic, tex_type, tic_base_mip, tic_mip_count);
                            const CachedTexture* reg_tex = ResolveRegistryMatchSwizzled(
                                sm, swizzle_bits, tic_fmt, reg_ct, cur_rt_frame, /*allow_create=*/true,
                                b.tex_type == 3u, d.pass_index, sq.want_vk_fmt, tic_base_mip, tic_mip_count);
                            if (reg_tex != nullptr) {
                                out_slot.a = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(reg_tex));
                                s_tic_cache[tslot] = {tic_pool_key, tic_key, s_frame_cache_epoch, reg_tex};
                                if (sm.kind == SurfaceKind::Rt) last_any_matched_rt_ = true;
                                matched_rt = true;
                            }
                        }
                    } else if (sm.kind == SurfaceKind::Rt && sm.slot < kAllocatedRtSlots) {
                        skipped_promo_rt_slot = static_cast<int32_t>(sm.slot);
                    }
                }
            }
            if (matched_rt) continue;
            // Reinterpret GPU-rendered 64-bit / 128-bit uncompressed RTs (e.g. R16G16B16A16_UINT
            // or R32G32B32A32_UINT mip chains baked on GPU) when sampled as BC1..BC7 textures.
            {
                const uint32_t bc_bh_gobs = 1u << ((tic[3] >> 3) & 7u);
                const uint32_t bc_tws = (tic[3] >> 10) & 7u;
                const uint32_t bc_max_mip = (tic[3] >> 28) & 0xFu;
                const CachedTexture* bc_tex = TryResolveGpuBakedBcTexture(
                    tex_gva, width, height, tic_fmt, comp_type, srgb, swizzle_bits, tex_type,
                    bc_bh_gobs, bc_tws, bc_max_mip, cur_rt_frame, d.pass_index);
                if (bc_tex != nullptr) {
                    out_slot.a = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(bc_tex));
                    s_tic_cache[tslot] = {tic_pool_key, tic_key, s_frame_cache_epoch, bc_tex};
                    continue;
                }
            }
            // Promote a layered 2D-Array vol_pool_ target to a true 3D vol_pool_ target when a shader
            // samples it as a 3D texture (e.g. 32x32x32 color-grading LUT rendered via gl_Layer with
            // DefineArraySize or legacy capture metadata). A 3D image with 2D_ARRAY_COMPATIBLE_BIT
            // serves both layered rendering (layered_view) and 3D sampling (view).
            if (tex_type == 2u && depth >= 2u && depth <= 64u && width <= 1024u && height <= 1024u) {
                for (uint32_t vs = 0u; vs < vol_pool_active_; ++vs) {
                    auto& vl = vol_pool_[vs];
                    if (vl.image != VK_NULL_HANDLE && vl.gpu_va == tex_gva &&
                        vl.tex_type == 5u && vl.width == width && vl.height == height &&
                        vl.array_layers == depth) {
                        const VkFormat vfmt = vl.format;
                        RetireVolSlot(vs, cur_rt_frame);
                        const uint32_t tic_bd = std::clamp<uint32_t>(1u << ((tic[3] >> 6) & 7u), 1u, 16u);
                        const int nvs = FindOrAllocVolSlot(tex_gva, width, height, depth, 2u, vfmt, 0, 1u, tic_bd);
                        if (nvs >= 0) {
                            vol_pool_[nvs].cpu_va = translate_valid_cva(tex_gva);
                            BloomInsert(vol_va_bloom_, tex_gva);
                            RebuildImageRegistry();
                            const CachedTexture* vtex = &vol_pool_[nvs].tex;
                            out_slot.a = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(vtex));
                            if (++s_frame_cache_epoch == 0) {
                                std::memset(s_tic_cache, 0, sizeof(s_tic_cache));
                                s_frame_cache_epoch = 1;
                            }
                            s_tic_cache[tslot] = {tic_pool_key, tic_key, s_frame_cache_epoch, vtex};
                            matched_rt = true;
                        }
                        break;
                    }
                }
                if (matched_rt) continue;
            }
            // Promote graphics-written or compute-baked multi-slice 2D-Array (single or mipmapped) into vol_pool_!
            bool run_2d_array_promo =
                (tex_type == 5u) &&
                ((depth >= 2u && depth <= 24u && width <= 2048u && height <= 2048u) ||
                 (depth > 24u && depth <= 128u && width <= 512u && height <= 512u));
            if (tex_type == 5u && depth >= 2u && MARIACHII_HOT_HAS_ACTIVE(hot::HotSlot::ResolvePolicy)) {
                bool hot_ok = false;
                uint32_t hot_dec = 0u;
                MARIACHII_HOT_CALL_GUARDED(
                    hot::HotSlot::ResolvePolicy, hot::HotResolveOps, hot::HotReaderId::RenderThread,
                    check_2d_array_promo, hot_ok, hot_dec,
                    tex_gva, width, height, depth, ((tic[3] >> 28) & 0xFu) + 1u,
                    static_cast<uint32_t>(TicFormatToRtVk(tic_fmt, (tic[0] >> 7) & 7u, srgb)),
                    0u, hot::kHotResolveFlagEligibility);
                if (hot_ok && hot_dec == 1u) run_2d_array_promo = true;
                else if (hot_ok && hot_dec == 2u) run_2d_array_promo = false;
            }
            if (run_2d_array_promo) {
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
                            ensure_cb();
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
            } else if ((tex_type == 1u || tex_type == 7u) && ((tic[3] >> 28) & 0xFu) >= 1u &&
                       width <= 2048u && height <= 2048u) {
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
                                ensure_cb();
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
            } else if ((tex_type == 8u || tex_type == 3u) && width == height &&
                       width >= 4u && width <= 512u && depth >= 1u && depth <= 4u) {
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
                                ensure_cb();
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
                            ensure_cb();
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
            }
            if (matched_rt) continue;
            // Fallback RT match if MRT promotion did not apply to a single-layer RT with 2D-Array TIC.
            if (tex_type == 5u && depth >= 2u &&
                (depth <= 24u || (depth <= 128u && width <= 512u && height <= 512u))) {
                SurfaceQuery sq{};
                sq.gpu_va = tex_gva;
                sq.width = width;
                sq.height = height;
                sq.depth = depth;
                sq.tex_type = tex_type;
                sq.tic_fmt = tic_fmt;
                sq.want_vk_fmt = TicFormatToRtVk(tic_fmt, comp_type, srgb);
                sq.srgb = srgb;
                {
                    const uint32_t q_min_lod = tic[7] & 0xFu;
                    const uint32_t q_max_lod = (tic[7] >> 4) & 0xFu;
                    if (q_min_lod == q_max_lod && ((tic[3] >> 28) & 0xFu) > 0u) {
                        sq.single_mip = static_cast<int8_t>(q_min_lod);
                    }
                }
                sq.exclude_depth_va = cur_pass_zeta;
                SurfaceMatch sm = image_registry_.Find(sq);
                if (!sm.matched && image_registry_.HasAnyCpuVa()) {
                    const uint64_t tcva = translate_valid_cva(tex_gva);
                    if (tcva != 0ull) sm = image_registry_.FindByCpuVa(tcva, sq);
                }
                if (sm.matched && sm.kind == SurfaceKind::Rt) {
                    uint32_t tic_base_mip = 0u, tic_mip_count = 0u;
                    DecodeTicMipRange(tic, tex_type, tic_base_mip, tic_mip_count);
                    const CachedTexture* reg_tex = ResolveRegistryMatchSwizzled(
                        sm, swizzle_bits, tic_fmt, comp_type, cur_rt_frame, /*allow_create=*/true,
                        b.tex_type == 3u, d.pass_index, sq.want_vk_fmt, tic_base_mip, tic_mip_count);
                    if (reg_tex != nullptr) {
                        if (skipped_promo_rt_slot >= 0 && static_cast<uint32_t>(skipped_promo_rt_slot) == sm.slot) {
                            auto& prt = rt_pool_[skipped_promo_rt_slot];
                            prt.promo_no_promote_rev = rt_struct_epoch_;
                            prt.promo_no_promote_tex_type = static_cast<uint8_t>(tex_type);
                            prt.promo_no_promote_depth = static_cast<uint16_t>(depth);
                            prt.promo_fallback_kind = 1u;
                        }
                        out_slot.a = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(reg_tex));
                        s_tic_cache[tslot] = {tic_pool_key, tic_key, s_frame_cache_epoch, reg_tex};
                        last_any_matched_rt_ = true;
                        continue;
                    }
                }
            }
            if (skipped_promo_rt_slot >= 0) {
                auto& prt = rt_pool_[skipped_promo_rt_slot];
                prt.promo_no_promote_rev = rt_struct_epoch_;
                prt.promo_no_promote_tex_type = static_cast<uint8_t>(tex_type);
                prt.promo_no_promote_depth = static_cast<uint16_t>(depth);
                prt.promo_fallback_kind = 2u;
            }

            if (!gpu_written_ssbo_indices_.empty() && tex_gva >= 0x100000ull) {
                MarkComputeTexAliasRange(tex_gva, 4096ull, fastmem_base, translate_va, user);
            }
            const uint32_t min_mip = tic[7] & 0xFu;
            const uint32_t res_max_mip = (tic[7] >> 4) & 0xFu;
            const bool maxwell_gob =
                (dr.is_maxwell_sass || (((tic[2] >> 24) & 1u) != 0u)) && !IsNativeOrderRange(tex_gva, 1u);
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
                                       ? ((tic[3] & 0xFFFFu) << 5)
                                       : 0u;
            const uint32_t max_mip = (tic[3] >> 28) & 0xFu;
            const bool is_sparse_array = (tex_type == 5u && depth >= 2u && depth <= 2048u && block_linear &&
                                          (width > 4096u || height > 4096u ||
                                           static_cast<uint64_t>(width) * height * depth > 8ull * 1024 * 1024));
            if (tic_fmt == 0x3Au && tex_type == 5u && depth >= 2u && depth <= 256u && block_linear &&
                width >= 64u && width <= 2048u && height >= 64u && height <= 2048u && translate_span != nullptr) {
                // Check if layer 0 in guest RAM is all zeros -> GPU-rendered static world shadow depth array!
                uint64_t z0_contig = 0;
                const uint64_t z0_cpu = translate_span(tex_gva, &z0_contig, user);
                bool z0_zero = true;
                if (z0_cpu >= 0x100000ull && z0_cpu < 0x4000000000ull && z0_contig >= 256u) {
                    const uint8_t* zp = fastmem_base + z0_cpu;
                    const size_t chk = z0_contig < 4096u ? static_cast<size_t>(z0_contig) : 4096u;
                    for (size_t k = 0; k < chk; ++k) {
                        if (zp[k] != 0u) { z0_zero = false; break; }
                    }
                }
                if (z0_zero) {
                    const uint32_t gm = (max_mip + 1u <= 8u) ? (max_mip + 1u) : 8u;
                    uint32_t moffs[8]{};
                    uint64_t cur_off = 0;
                    for (uint32_t m = 0; m < gm; ++m) {
                        moffs[m] = static_cast<uint32_t>(cur_off);
                        const uint32_t mw = (width >> m) > 0u ? (width >> m) : 1u;
                        const uint32_t mh = (height >> m) > 0u ? (height >> m) : 1u;
                        uint32_t mbh = bh_gobs;
                        while (mbh > 1u && mh <= (mbh >> 1) * 8u) mbh >>= 1;
                        const uint64_t gx = (static_cast<uint64_t>(mw) * 2ull + 63ull) / 64ull;
                        const uint64_t by = (static_cast<uint64_t>(mh) + 8ull * mbh - 1ull) / (8ull * mbh);
                        cur_off += gx * by * mbh * 512ull;
                    }
                    const uint64_t aln = 512ull * bh_gobs * (1ull << (tws & 7u));
                    const uint64_t lstride = (cur_off + aln - 1ull) & ~(aln - 1ull);
                    ensure_cb();
                    const int gds = EnsureGpuDepthArraySlot(tex_gva, width, height, depth, gm, lstride, moffs, upload_cb_);
                    if (gds >= 0) {
                        RebuildImageRegistry();
                        const CachedTexture* dtex = &depth_pool_[gds].tex_array;
                        out_slot.a = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(dtex));
                        s_tic_cache[tslot] = {tic_pool_key, tic_key, s_frame_cache_epoch, dtex};
                        continue;
                    }
                }
            }
            if (is_sparse_array && translate_span != nullptr) {
                const CachedTexture* existing = tex_cache_.Find(tex_gva, width, height, vkey);
                const CachedTexture* up = existing;
                if (existing == nullptr || tex_cache_.NeedsSparseRefresh(existing)) {
                    ensure_cb();
                    bool staging_full = false;
                    bool retried = false;
                    for (;;) {
                        const auto before = tex_cache_.GetFrameUploadStats().uploads;
                        up = tex_cache_.UploadSparseArrayFromTic(
                            upload_cb_, tex_gva, fastmem_base, translate_span, user,
                            width, height, depth, tic_fmt, srgb, block_linear, bh_gobs, swizzle_bits,
                            comp_type, max_mip, min_mip, tws, res_max_mip, &staging_full, maxwell_gob);
                        if (!staging_full || !cb_open) break;
                        if (retried && tex_cache_.GetFrameUploadStats().uploads == before) {
                            platform::Log("tex_cache: array layer exceeds staging capacity");
                            break;
                        }
                        flush_cb();
                        ensure_cb();
                        retried = true;
                    }
                }
                const CachedTexture* fail_fb = (neutral_chroma_tex_ != nullptr) ? neutral_chroma_tex_ : fallback_tex_;
                const CachedTexture* eff = (up != nullptr && up->view != VK_NULL_HANDLE) ? up : fail_fb;
                apply_min_lod_clamp(eff);
                out_slot.a = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(eff));
                s_tic_cache[tslot] = {tic_pool_key, tic_key, s_frame_cache_epoch, eff};
                continue;
            }
            const uint32_t max_3d = (ctx_ && ctx_->max_image_dim_3d > 0u) ? ctx_->max_image_dim_3d : 2048u;
            const bool is_bl_3d_cand = (tex_type == 2u && depth >= 2u &&
                                        width <= max_3d && height <= max_3d && depth <= max_3d &&
                                        block_linear && !TextureCache::IsAstcTicFormat(tic_fmt) &&
                                        translate_span != nullptr);
            if (is_bl_3d_cand) {
                const CachedTexture* existing = tex_cache_.Find(tex_gva, width, height, vkey);
                bool route_sparse_3d = false;
                bool all_unmapped_3d = false;
                if (existing != nullptr) {
                    route_sparse_3d = (existing->sparse_vol_idx >= 0);
                } else {
                    uint64_t p0_contig = 0ull;
                    const uint64_t p0_cpu = translate_span(tex_gva, &p0_contig, user);
                    const bool p0_unmapped =
                        (p0_cpu < 0x100000ull || p0_cpu >= 0x4000000000ull || p0_contig == 0ull);
                    uint64_t lin_b = 0ull, src_b = 0ull;
                    if (TextureCache::EstimateVolumeBytes(width, height, depth, tic_fmt, comp_type, srgb,
                                                          bh_gobs, bd_gobs, tws, max_mip, &lin_b, &src_b)) {
                        if (p0_unmapped) {
                            if (TextureCache::ProbeGuestRangeMapped(tex_gva, src_b, translate_span, user)) {
                                route_sparse_3d = true;
                            } else {
                                all_unmapped_3d = true;
                            }
                        } else if (lin_b > 8ull * 1024ull * 1024ull &&
                                   TextureCache::ProbeGuestRangeHasHole(tex_gva, src_b, p0_contig, translate_span, user)) {
                            route_sparse_3d = true;
                        }
                    } else if (p0_unmapped) {
                        all_unmapped_3d = true;
                    }
                }
                if (all_unmapped_3d) continue;
                if (route_sparse_3d) {
                    const CachedTexture* up = existing;
                    if (existing == nullptr || tex_cache_.NeedsSparseRefresh(existing)) {
                        ensure_cb();
                        bool staging_full = false;
                        bool retried = false;
                        for (;;) {
                            const auto before = tex_cache_.GetFrameUploadStats().uploads;
                            up = tex_cache_.UploadSparse3DFromTic(
                                upload_cb_, tex_gva, fastmem_base, translate_span, user,
                                width, height, depth, tic_fmt, srgb, block_linear, bh_gobs, bd_gobs,
                                swizzle_bits, comp_type, max_mip, min_mip, tws, res_max_mip,
                                &staging_full, maxwell_gob, capture_reads_);
                            if (!staging_full || !cb_open) break;
                            if (retried && tex_cache_.GetFrameUploadStats().uploads == before) {
                                platform::Log("tex_cache: sparse 3D volume exceeds staging capacity");
                                break;
                            }
                            flush_cb();
                            ensure_cb();
                            retried = true;
                        }
                    }
                    const CachedTexture* fail_fb = (neutral_fog_tex_ != nullptr) ? neutral_fog_tex_ : fallback_tex_;
                    const CachedTexture* eff = (up != nullptr && up->view != VK_NULL_HANDLE) ? up : fail_fb;
                    apply_min_lod_clamp(eff);
                    out_slot.a = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(eff));
                    s_tic_cache[tslot] = {tic_pool_key, tic_key, s_frame_cache_epoch, eff};
                    continue;
                }
            }
            if (const auto* cached = tex_cache_.Find(tex_gva, width, height, vkey)) {
                bool keep_cached = true;
                if (cached->track_cpu_dirty) {
                    const uint64_t fcpu = translate_va(tex_gva, user);
                    const bool has_src = (fcpu >= 0x100000ull && fcpu < 0x4000000000ull);
                    const uint8_t* pitch_src = has_src ? (fastmem_base + fcpu) : nullptr;
                    uint32_t dy0 = 0, dy1 = 0;
                    if ((has_src || (cached->pitch_non_contig && translate_span != nullptr)) &&
                        tex_cache_.CheckDirtyPitchR8(*cached, pitch_src, &dy0, &dy1, fastmem_base, translate_span, user)) {
                        ensure_cb();
                        bool st_full = false;
                        if (!tex_cache_.UploadDirtyPitchR8(upload_cb_, *cached, pitch_src, dy0, dy1, &st_full,
                                                           fastmem_base, translate_span, user) &&
                            st_full && cb_open) {
                            flush_cb();
                            ensure_cb();
                            tex_cache_.UploadDirtyPitchR8(upload_cb_, *cached, pitch_src, dy0, dy1, &st_full,
                                                          fastmem_base, translate_span, user);
                        }
                    }
                } else {
                    const uint32_t cur_tex_f = static_cast<uint32_t>(gpu_submit_seq_);
                    if (!cached->cpu_dirty_pending && cached->has_content_hash &&
                        cached->created_frame != cur_tex_f &&
                        cached->last_dirty_check_frame != cur_tex_f) {
                        // Cold off-screen texture skipped by MarkCpuDirtyEntries just returned on-screen:
                        // check exact 64 KiB dirty-unit frame history first so unmodified textures whose
                        // guest RAM was packed/swapped never fault cold_swap.bin on render_thread!
                        const uint32_t since_f = (cached->last_dirty_check_frame != UINT32_MAX)
                                                     ? cached->last_dirty_check_frame
                                                     : cached->created_frame;
                        if (HasDirtyPageTracking() && use_dirty_ring_ &&
                            cached->hash_bytes > 0u && cached->hash_bytes <= (256u << 20) &&
                            !WasGvaRangeDirtySince(tex_gva, cached->hash_bytes, since_f,
                                                   translate_span, translate_va, user)) {
                            cached->last_dirty_check_frame = cur_tex_f;
                        } else {
                            cached->cpu_dirty_pending = 1u;
                        }
                    }
                    if (cached->cpu_dirty_pending) {
                        if (!tex_cache_.VerifyOrInvalidateCpuDirty(cached, fastmem_base, translate_span, translate_va, user)) {
                            if (++desc_cache_epoch_ == 0) desc_cache_epoch_ = 1;
                            keep_cached = false;
                        } else {
                            cached->last_dirty_check_frame = cur_tex_f;
                        }
                    }
                }
                if (keep_cached) {
                    const CachedTexture* eff = (cached->view != VK_NULL_HANDLE) ? cached : fallback_tex_;
                    if (b.tex_type == 3u && eff && eff->view_is_2d && eff->view_2d_array == VK_NULL_HANDLE) {
                        tex_cache_.Ensure2dArrayView(eff);
                    }
                    apply_min_lod_clamp(eff);
                    out_slot.a = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(eff));
                    s_tic_cache[tslot] = {tic_pool_key, tic_key, s_frame_cache_epoch, eff};
                    continue;
                }
            }
            uint64_t tex_contig = 0;
            const uint64_t tex_cpu = translate_span ? translate_span(tex_gva, &tex_contig, user)
                                                    : translate_va(tex_gva, user);
            if (tex_cpu < 0x100000ull || tex_cpu >= 0x4000000000ull) continue;
            ensure_cb();
            bool staging_full = false;
            const CachedTexture* up = tex_cache_.UploadFromTic(
                upload_cb_, tex_gva, fastmem_base + tex_cpu,
                width, height, tic_fmt, srgb, block_linear, bh_gobs, pitch, swizzle_bits,
                &staging_full, depth, bd_gobs, tex_type, comp_type, max_mip, min_mip,
                tws, res_max_mip, static_cast<size_t>(tex_contig), maxwell_gob,
                {fastmem_base, translate_span, user, capture_reads_});
            if (up == nullptr && staging_full && cb_open) {
                flush_cb();
                ensure_cb();
                up = tex_cache_.UploadFromTic(
                    upload_cb_, tex_gva, fastmem_base + tex_cpu,
                    width, height, tic_fmt, srgb, block_linear, bh_gobs, pitch, swizzle_bits,
                    &staging_full, depth, bd_gobs, tex_type, comp_type, max_mip, min_mip,
                    tws, res_max_mip, static_cast<size_t>(tex_contig), maxwell_gob,
                    {fastmem_base, translate_span, user, capture_reads_});
            }
            const CachedTexture* fail_fb = (neutral_chroma_tex_ != nullptr) ? neutral_chroma_tex_ : fallback_tex_;
            const CachedTexture* eff = (up != nullptr && up->view != VK_NULL_HANDLE) ? up : fail_fb;
            if (b.tex_type == 3u && eff && eff->view_is_2d && eff->view_2d_array == VK_NULL_HANDLE) {
                tex_cache_.Ensure2dArrayView(eff);
            }
            out_slot.a = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(eff));
            if (up != nullptr && up->view != VK_NULL_HANDLE) {
                s_tic_cache[tslot] = {tic_pool_key, tic_key, s_frame_cache_epoch, eff};
            }
            } // end for (ai)
        }
        if (dbg_f600) {
            for (size_t bi = 0; bi < cp->bindings.size() && bi < db_cnt; ++bi) {
                const auto& b = cp->bindings[bi];
                const auto* bt = (b.type == 2u) ? reinterpret_cast<const CachedTexture*>(static_cast<uintptr_t>(db[bi].a)) : nullptr;
                const uint32_t st_idx = shader::StageMaskToCbufStage(b.stage_mask);
                const bool is_fb = (bt == nullptr || bt == fallback_tex_);
                const bool is_buf = (b.type == 1u || b.type == 4u || b.type == 5u);
                platform::Log("gpu_dbg:   RES p[%u] b[%zu] t=%u st=%u cb=%u off=0x%x tex=0x%llx(%ux%u,fb=%d) samp=%d ssbo=0x%llx(%u) ubo=0x%llx(%u)",
                              d.pass_index, bi, b.type, st_idx, b.cbuf_index, b.cbuf_offset,
                              bt ? static_cast<unsigned long long>(bt->gpu_va) : 0ull,
                              bt ? bt->width : 0u, bt ? bt->height : 0u, is_fb ? 1 : 0,
                              (b.type == 2u && db[bi].b != 0) ? 1 : 0,
                              is_buf ? static_cast<unsigned long long>(db[bi].a) : 0ull,
                              is_buf ? static_cast<uint32_t>(db[bi].b) : 0u,
                              (b.cbuf_index < 18u) ? static_cast<unsigned long long>(dr.CbufGpuVa(st_idx, b.cbuf_index)) : 0ull,
                              (b.cbuf_index < 18u) ? dr.CbufSize(st_idx, b.cbuf_index) : 0u);
            }
            if (d.fs_gpu_va == 0x14741a200ull) {
                for (uint32_t cb : {3u, 4u, 5u}) {
                    const uint64_t cb_va = dr.CbufGpuVa(1, cb);
                    const uint32_t cb_sz = dr.CbufSize(1, cb);
                    if (cb_sz >= 64u) {
                        if (const uint8_t* tp = TryMapCbufHostPtr(cb_va, 0u, 64u)) {
                        float fv[16]{};
                        std::memcpy(fv, tp, 64);
                        platform::Log("gpu_dbg: f701 TONEMAP cb%u[0..7]: %.4f %.4f %.4f %.4f | %.4f %.4f %.4f %.4f",
                                      cb, fv[0], fv[1], fv[2], fv[3], fv[4], fv[5], fv[6], fv[7]);
                        platform::Log("gpu_dbg: f701 TONEMAP cb%u[8..15]: %.4f %.4f %.4f %.4f | %.4f %.4f %.4f %.4f",
                                      cb, fv[8], fv[9], fv[10], fv[11], fv[12], fv[13], fv[14], fv[15]);
                        }
                    }
                }
            }
        }
    }
    const uint64_t t_tex_ser = TexProfNowNs();

    // Resolve Maxwell3D Transform Feedback target buffers into persistent GPU-written ssbo_pool_
    // slices BEFORE relocation and GW->VB aliasing so downstream passes read the skinned vertices.
    // Pre-coalesce overlapping/nearby XFB spans in this frame so tightly-packed sub-meshes never
    // fragment or trigger cascading mid-frame SSBO relocations.
    draw_xfb_res_.clear();
    if (ctx_ != nullptr && ctx_->has_transform_feedback) {
        auto hash_xfb_guest = [&](uint64_t gva, uint64_t len) -> uint64_t {
            if (!HasDirtyPageTracking() || !fastmem_base || (!translate_span && !translate_va) || len == 0ull) {
                return 0ull;
            }
            uint64_t h = 0xcbf29ce484222325ull ^ len;
            auto mix_slice = [&](uint64_t start_off, uint64_t slice_len) {
                uint64_t off = start_off;
                const uint64_t end_off = start_off + slice_len;
                while (off < end_off) {
                    uint64_t contig = 0ull;
                    const uint64_t cpu = translate_span
                                             ? translate_span(gva + off, &contig, user)
                                             : (contig = 0x1000ull - ((gva + off) & 0xFFFull),
                                                translate_va(gva + off, user));
                    const uint64_t rem = end_off - off;
                    const uint64_t step = (contig > 0ull && rem > contig) ? contig : rem;
                    if (cpu >= 0x100000ull && cpu < 0x4000000000ull && contig > 0ull) {
                        const uint8_t* p = fastmem_base + cpu;
                        uint64_t i = 0ull;
                        for (; i + 8ull <= step; i += 8ull) {
                            uint64_t w = 0;
                            std::memcpy(&w, p + i, 8u);
                            h = (h ^ w) * 0x100000001b3ull;
                        }
                        for (; i < step; ++i) {
                            h = (h ^ p[i]) * 0x100000001b3ull;
                        }
                    }
                    off += (step > 0ull) ? step : 0x1000ull;
                }
            };
            if (len <= 512ull) {
                mix_slice(0ull, len);
            } else {
                mix_slice(0ull, 256ull);
                mix_slice(len - 256ull, 256ull);
            }
            return h;
        };
        auto xfb_range_cpu_dirty = [&](uint64_t gva, uint64_t len) -> bool {
            if (!HasDirtyPageTracking() || (!translate_span && !translate_va)) return false;
            uint64_t off = 0ull;
            while (off < len) {
                uint64_t contig = 0ull;
                const uint64_t cpu = translate_span
                                         ? translate_span(gva + off, &contig, user)
                                         : (contig = 0x1000ull - ((gva + off) & 0xFFFull),
                                            translate_va(gva + off, user));
                const uint64_t step = (contig > 0ull && len - off > contig) ? contig : (len - off);
                if (cpu >= 0x100000ull && cpu < 0x4000000000ull && contig > 0ull &&
                    IsCpuDirtyPageRange(cpu, step)) {
                    return true;
                }
                off += (step > 0ull) ? step : 0x1000ull;
            }
            return false;
        };
        struct XfbSpan { uint64_t va; uint64_t end; uint32_t write_di; uint64_t hva; uint32_t hsz; };
        std::vector<XfbSpan> xfb_spans;
        for (size_t di = 0; di < n; ++di) {
            const DrawXfbInfo* xi = draw_res[di].xfb;
            if (xi == nullptr || xi->buf_enable_mask == 0u) continue;
            for (uint32_t b = 0u; b < 4u; ++b) {
                if ((xi->buf_enable_mask & (1u << b)) == 0u || xi->buf_size[b] == 0u) continue;
                const uint64_t dst_va = xi->buf_va[b] + xi->buf_start_off[b];
                uint32_t dst_sz = (xi->buf_size[b] + 3u) & ~3u;
                if (dst_sz > 32u * 1024u * 1024u) dst_sz = 32u * 1024u * 1024u;
                xfb_spans.push_back({dst_va, dst_va + dst_sz, static_cast<uint32_t>(di), 0ull, 0u});
            }
        }
        // Build exact active_xfb_ranges_ (aging out >8-frame stale ranges and immediately
        // dropping ranges whose guest memory was overwritten by CPU after XFB freed/reused them).
        std::vector<XfbSpan> exact_cur;
        if (!xfb_spans.empty()) {
            std::sort(xfb_spans.begin(), xfb_spans.end(),
                      [](const XfbSpan& a, const XfbSpan& b) {
                          return (a.va != b.va) ? (a.va < b.va) : (a.write_di < b.write_di);
                      });
            exact_cur = xfb_spans;
            constexpr uint64_t kXfbMaxSpan = 4ull * 1024ull * 1024ull;
            size_t wi = 0u;
            for (size_t ri = 1u; ri < xfb_spans.size(); ++ri) {
                const uint64_t merged_end = (xfb_spans[ri].end > xfb_spans[wi].end)
                                                ? xfb_spans[ri].end : xfb_spans[wi].end;
                // Merge overlapping or strictly touching XFB writes (0-byte gap) so non-XFB static
                // VB/IB/UBO slices sitting between distinct XFB sub-meshes are never swallowed.
                if (xfb_spans[ri].va <= xfb_spans[wi].end &&
                    merged_end - xfb_spans[wi].va <= kXfbMaxSpan) {
                    xfb_spans[wi].end = merged_end;
                    if (xfb_spans[ri].write_di < xfb_spans[wi].write_di) {
                        xfb_spans[wi].write_di = xfb_spans[ri].write_di;
                    }
                } else {
                    xfb_spans[++wi] = xfb_spans[ri];
                }
            }
            xfb_spans.resize(wi + 1u);
        }
        std::vector<ActiveXfbRange> next_active_xfb;
        next_active_xfb.reserve(active_xfb_ranges_.size() + xfb_spans.size());
        for (auto ax : active_xfb_ranges_) {
            if (ax.last_write_frame + 8u < cur_frame32) continue;
            bool covered_now = false;
            for (const auto& sp : xfb_spans) {
                if (sp.va > ax.gva) break;
                if (sp.end >= ax.end) { covered_now = true; break; }
            }
            if (covered_now) continue;
            if (xfb_range_cpu_dirty(ax.gva, ax.end - ax.gva)) {
                const uint64_t cur_h = hash_xfb_guest(ax.gva, ax.end - ax.gva);
                if (cur_h != ax.guest_hash) continue;
            }
            ax.write_draw_idx = UINT32_MAX;
            next_active_xfb.push_back(ax);
        }
        for (const auto& sp : exact_cur) {
            ActiveXfbRange ax{};
            ax.gva = sp.va;
            ax.end = sp.end;
            ax.guest_hash = hash_xfb_guest(sp.va, sp.end - sp.va);
            ax.last_write_frame = cur_frame32;
            ax.write_draw_idx = sp.write_di;
            next_active_xfb.push_back(ax);
        }
        if (!next_active_xfb.empty()) {
            std::sort(next_active_xfb.begin(), next_active_xfb.end(),
                      [](const ActiveXfbRange& a, const ActiveXfbRange& b) {
                          return (a.gva != b.gva) ? (a.gva < b.gva) : (a.end > b.end);
                      });
            size_t aw = 0u;
            for (size_t ar = 1u; ar < next_active_xfb.size(); ++ar) {
                auto& dst = next_active_xfb[aw];
                const auto& src = next_active_xfb[ar];
                if (src.gva <= dst.end && src.last_write_frame == dst.last_write_frame &&
                    src.write_draw_idx == dst.write_draw_idx) {
                    if (src.end > dst.end) {
                        dst.end = src.end;
                        dst.guest_hash = hash_xfb_guest(dst.gva, dst.end - dst.gva);
                    }
                } else {
                    next_active_xfb[++aw] = src;
                }
            }
            next_active_xfb.resize(aw + 1u);
            uint64_t run_max = 0ull;
            for (auto& ax : next_active_xfb) {
                if (ax.end > run_max) run_max = ax.end;
                ax.prefix_max_end = run_max;
            }
        }
        active_xfb_ranges_.swap(next_active_xfb);
        if (!xfb_spans.empty()) {
            std::vector<uint64_t> xfb_vas(xfb_spans.size());
            std::vector<uint64_t> xfb_ends(xfb_spans.size());
            for (size_t i = 0; i < xfb_spans.size(); ++i) {
                xfb_vas[i] = xfb_spans[i].va;
                xfb_ends[i] = xfb_spans[i].end;
            }
            EvictStaleXfbSsbos(cur_frame32, xfb_vas.data(), xfb_ends.data(), xfb_spans.size());
            for (auto& sp : xfb_spans) {
                const uint32_t ssz = static_cast<uint32_t>(sp.end - sp.va);
                uint32_t resolved_sz = 0u;
                sp.hva = ResolvePersistentSsbo(
                    fastmem_base, sp.va, ssz, /*is_written=*/true,
                    translate_va, user, &resolved_sz, translate_span,
                    /*defer_gw_sync=*/false, /*exact_size=*/true, /*is_xfb=*/true);
                sp.hsz = resolved_sz;
            }
        } else {
            EvictStaleXfbSsbos(cur_frame32, nullptr, nullptr, 0u);
        }
        const uint64_t ssbo_base_xfb = ssbo_pool_.GpuBase();
        if (!xfb_spans.empty()) for (size_t di = 0; di < n; ++di) {
            const DrawXfbInfo* xi = draw_res[di].xfb;
            if (xi == nullptr || xi->buf_enable_mask == 0u) continue;
            if (draw_xfb_res_.empty()) draw_xfb_res_.resize(n);
            auto& xr = draw_xfb_res_[di];
            for (uint32_t b = 0u; b < 4u; ++b) {
                if ((xi->buf_enable_mask & (1u << b)) == 0u) continue;
                const uint32_t soff = xi->buf_start_off[b];
                if (xi->buf_size[b] == 0u) continue;
                const uint64_t dst_va = xi->buf_va[b] + soff;
                uint32_t dst_sz = (xi->buf_size[b] + 3u) & ~3u;
                if (dst_sz > 32u * 1024u * 1024u) dst_sz = 32u * 1024u * 1024u;
                uint32_t hsz = 0u;
                uint64_t hva = 0ull;
                auto it = std::upper_bound(
                    xfb_spans.begin(), xfb_spans.end(), dst_va,
                    [](uint64_t v, const XfbSpan& s) { return v < s.va; });
                if (it != xfb_spans.begin()) {
                    --it;
                    const uint64_t rel = dst_va - it->va;
                    if (it->hva >= ssbo_base_xfb && dst_va + dst_sz <= it->end && rel < it->hsz) {
                        hva = it->hva + rel;
                        hsz = it->hsz - static_cast<uint32_t>(rel);
                    }
                }
                if (hva == 0ull) {
                    hva = ResolvePersistentSsbo(
                        fastmem_base, dst_va, dst_sz, /*is_written=*/true,
                        translate_va, user, &hsz, translate_span,
                        /*defer_gw_sync=*/false, /*exact_size=*/true, /*is_xfb=*/true);
                }
                if (hva >= ssbo_base_xfb && hsz >= 4u) {
                    const uint64_t hoff = (hva - ssbo_base_xfb) & ~3ull;
                    const uint32_t bsz = ((dst_sz <= hsz ? dst_sz : hsz) & ~3u);
                    if (hoff + bsz <= ssbo_pool_.Capacity() && bsz >= 4u) {
                        xr.host_off[b] = hoff;
                        xr.size[b] = bsz;
                        xr.mask |= static_cast<uint8_t>(1u << b);
                    }
                }
            }
        }
    }

    if (has_computes && computes != nullptr && ssbo_gw_add_epoch_ != pre_draw_gw_add_epoch) {
        RefreshAllGwRanges();
        for (uint32_t w = 0u; w < kMaxWorkers; ++w) {
            for (const auto& ec : cs_par_ephem_[w]) {
                if (ec.ci >= computes->size() || ec.bi >= kMaxShaderBindings) continue;
                if ((*computes)[ec.ci].before_pass_index == 0u) continue;
                const uint32_t chk_sz = (ec.alloc_sz > 4u * 1024u * 1024u) ? (4u * 1024u * 1024u) : ec.alloc_sz;
                if (!OverlapsRecentGwOrAll(pre_draw_gw_add_epoch, ec.gva, chk_sz)) continue;
                const uint32_t req_sz = (ec.explicit_sz != 0u)
                                            ? ec.explicit_sz
                                            : std::min<uint32_t>(ec.alloc_sz, 4u * 1024u * 1024u);
                uint32_t hsz = 0u;
                const uint64_t hva = ResolvePersistentSsbo(
                    fastmem_base, ec.gva, req_sz, false, translate_va, user, &hsz, translate_span,
                    /*defer_gw_sync=*/false, /*exact_size=*/false, /*is_xfb=*/false,
                    /*explicit_nvn=*/ec.explicit_sz != 0u);
                if (hva != 0ull) {
                    (*computes)[ec.ci].bound_ssbo_va[ec.bi] = hva;
                    (*computes)[ec.ci].bound_ssbo_sz[ec.bi] = hsz;
                }
            }
        }
    }

    const uint64_t t_reloc_xfb = TexProfNowNs();
    const auto moved = ssbo_relocs_.size();
    // If any graphics draw grew or absorbed a GPU-written SSBO mid-frame, patch earlier compute and
    // graphics bindings so every dispatch and draw on this transition frame sees the unified host slice.
    auto relocate_bindings = [&] {
        // Indirect IB and DMA resolution can append moves. Retain the original
        // prefix by count across reallocations, leaving later moves untouched.
        const std::span<const SsboReloc> moves(ssbo_relocs_.data(), moved);
        const StorageRelocations remap_va_sz(moves);
        if (computes != nullptr) {
            RelocateComputeBindings(*computes, pipe_cache_, remap_va_sz);
            for (auto& c : *computes) {
                for (uint32_t sl = 0; sl < 8u; ++sl) {
                    if (c.cbuf_gpu_va[sl] != 0ull) {
                        remap_va_sz(c.cbuf_gpu_va[sl], c.cbuf_size[sl]);
                    }
                }
            }
        }
        RelocateBdaShadowTables(this, static_cast<uint32_t>(gpu_submit_seq_ + 1u),
                                ubo_ring_, computes, pipe_cache_, remap_va_sz);
        const uint64_t ssbo_base = ssbo_pool_.GpuBase();
        // Storage allocations and pipeline metadata are frozen at this join.
        // Workers own disjoint draw and descriptor ranges. Each draw observes
        // the full relocation chain in publication order.
        auto relocate = [&](uint32_t begin, uint32_t end) {
            uint32_t r_last_pid = 0;
            const shader::CompiledPipeline* r_last_cp = nullptr;
            for (size_t di = begin; di < end; ++di) {
                const auto& d = draws[di];
                auto& dr = draw_res[di];
                if (d.pipeline_id != 0) {
                    const shader::CompiledPipeline* cp = (d.pipeline_id == r_last_pid)
                                                             ? r_last_cp
                                                             : pipe_cache_.FindById(d.pipeline_id);
                    r_last_pid = d.pipeline_id;
                    r_last_cp = cp;
                    if (cp != nullptr) {
                        DrawBoundSlot* const db = MutableDrawBoundsFor(di);
                        for (uint8_t bi_u8 : cp->resolve_binding_indices) {
                            const uint8_t bt = cp->bindings[bi_u8].type;
                            if (bt == 1u && db[bi_u8].a != 0ull) {
                                uint32_t bsz = static_cast<uint32_t>(db[bi_u8].b);
                                remap_va_sz(db[bi_u8].a, bsz);
                                db[bi_u8].b = bsz;
                            } else if ((bt == 4u || bt == 5u) && db[bi_u8].a != 0ull) {
                                uint32_t dummy_sz = static_cast<uint32_t>(db[bi_u8].b);
                                remap_va_sz(db[bi_u8].a, dummy_sz);
                            }
                        }
                    }
                }
                if (dr.cbufs != nullptr && dr.cbufs->owner_draw == di) {
                    DrawCbufBlock* blk = dr.cbufs;
                    for (uint32_t st = 0; st < 3u; ++st) {
                        uint32_t m = blk->valid_mask[st];
                        while (m != 0u) {
                            const uint32_t sl = static_cast<uint32_t>(__builtin_ctz(m));
                            m &= m - 1u;
                            auto& ce = blk->Entry(st, sl);
                            if (ce.host_va != 0ull) {
                                remap_va_sz(ce.host_va, ce.size);
                            }
                        }
                    }
                }
                if (__builtin_expect(dr.tess != nullptr, 0)) {
                    DrawTessInfo* ti = dr.tess;
                    for (uint32_t ts = 0u; ts < 2u; ++ts) {
                        uint32_t m = ti->cb_valid_mask[ts];
                        while (m != 0u) {
                            const uint32_t sl = static_cast<uint32_t>(__builtin_ctz(m));
                            m &= m - 1u;
                            if (ti->cb_host_va[ts][sl] != 0ull) {
                                remap_va_sz(ti->cb_host_va[ts][sl], ti->cb_size[ts][sl]);
                            }
                        }
                    }
                }
                uint32_t vm = dr.vb_in_ssbo_mask;
                while (vm != 0u) {
                    const uint32_t s = static_cast<uint32_t>(__builtin_ctz(vm));
                    vm &= vm - 1u;
                    uint64_t hva = ssbo_base + dr.host_vb_off[s];
                    uint32_t dummy_sz = 0;
                    remap_va_sz(hva, dummy_sz);
                    if (hva >= ssbo_base) dr.host_vb_off[s] = hva - ssbo_base;
                }
                // In the deferred case every indirect IB was resolved against
                // the new ranges. Its offset is already in the new allocation.
                if (dr.ib_in_ssbo && (early_bindings || !dr.indirect_gpu_va)) {
                    uint64_t hva = ssbo_base + dr.host_ib_off;
                    uint32_t dummy_sz = 0;
                    remap_va_sz(hva, dummy_sz);
                    if (hva >= ssbo_base) dr.host_ib_off = hva - ssbo_base;
                }
                if (!draw_xfb_res_.empty() && di < draw_xfb_res_.size() && draw_xfb_res_[di].mask != 0u) {
                    auto& xr = draw_xfb_res_[di];
                    for (uint32_t b = 0u; b < 4u; ++b) {
                        if ((xr.mask & (1u << b)) == 0u) continue;
                        uint64_t hva = ssbo_base + xr.host_off[b];
                        uint32_t dummy_sz = 0;
                        remap_va_sz(hva, dummy_sz);
                        if (hva >= ssbo_base) xr.host_off[b] = hva - ssbo_base;
                    }
                }
            }
        };
        RunParallelFor(static_cast<uint32_t>(n),
            [](uint32_t begin, uint32_t end, uint32_t, void* ctx) {
                (*static_cast<decltype(relocate)*>(ctx))(begin, end);
            }, &relocate);
        ssbo_relocs_.erase(ssbo_relocs_.begin(), ssbo_relocs_.begin() + moved);
    };
    if (moved && early_bindings) relocate_bindings();

    const uint64_t t_reloc_ssbo = TexProfNowNs();
    // Synchronize GPU set-2 bindless TIC/TSC heap if any graphics or compute pipeline uses it.
    if (pipe_cache_.HasAnyBindlessTicHeap()) {
        bool need_bindless_heap = false;
        bool restricted = true;
        bool bl_maxwell_gob = seen_maxwell_bindless_;
        uint64_t bl_tic_pool = 0ull;
        uint64_t bl_tsc_pool = 0ull;
        auto use_pool = [&](uint64_t tic, uint64_t tsc) {
            if ((bl_tic_pool && tic != bl_tic_pool) || (bl_tsc_pool && tsc != bl_tsc_pool))
                restricted = false;
            if (!bl_tic_pool) bl_tic_pool = tic;
            if (!bl_tsc_pool) bl_tsc_pool = tsc;
            need_bindless_heap = true;
        };
        if (computes) {
            for (const auto& cm : *computes) {
                if (cm.is_maxwell_sass) bl_maxwell_gob = true;
                const auto* cp = cm.pipeline_id ? pipe_cache_.FindById(cm.pipeline_id) : nullptr;
                if (!cp || !cp->uses_bindless_tic_heap) continue;
                use_pool(cm.tic_pool_va, cm.tsc_pool_va);
                restricted = false;
                if (bl_tic_pool && bl_tsc_pool) break;
            }
        }
        bool demand_began = false;
        uint32_t bl_last_pid = 0u;
        const shader::CompiledPipeline* bl_last_cp = nullptr;
        for (size_t di = 0; di < n; ++di) {
            if (draw_res[di].is_maxwell_sass) bl_maxwell_gob = true;
            if (!restricted && bl_tic_pool && bl_tsc_pool) break;
            const uint32_t pid = draws[di].pipeline_id;
            const shader::CompiledPipeline* cp =
                (pid == 0u) ? nullptr : ((pid == bl_last_pid) ? bl_last_cp : pipe_cache_.FindById(pid));
            bl_last_pid = pid;
            bl_last_cp = cp;
            if (!cp || !cp->uses_bindless_tic_heap) continue;
            const auto& plan = cp->tic_access;
            if (restricted && plan.complete && !demand_began) {
                demand_began = true;
                bindless_demand_.Begin();
                RefreshAllGwRanges();
            }
            use_pool(draw_res[di].tic_pool_va, draw_res[di].tsc_pool_va);
            restricted = restricted && plan.complete;
            if (!restricted && bl_tic_pool && bl_tsc_pool) break;
            if (!restricted) continue;
            uint32_t count = 0;
            const auto* db = DrawBoundsFor(static_cast<uint32_t>(di), &count);
            for (uint8_t k = 0; k < plan.count; ++k) {
                const auto bi = plan.sources[k];
                if (db && bi < count && !plan.Whole(k)) {
                    // Only CPU-published uniform words are stable here. A
                    // deferred GPU splice can replace the word before execution.
                    bool exact = true, seen = false;
                    const uint64_t ring = ubo_ring_.GpuBase();
                    for (const auto& read : plan.reads) {
                        if (read.source != bi) continue;
                        seen = true;
                        auto uniform = [&](uint32_t bank, uint32_t off) -> uint32_t {
                            const auto stage = shader::StageMaskToCbufStage(read.stage);
                            const auto slot = draw_res[di].GetCbufSlot(stage, bank);
                            if (!slot.has_valid || !ring || slot.host_va < ring ||
                                slot.host_va - ring >= ubo_ring_.Capacity() || off + 4 > slot.size) {
                                exact = false;
                                return 0;
                            }
                            const auto rel = (slot.host_va - ring) + off;
                            for (const auto& sp : pending_cb_splices_) {
                                if (rel < sp.splice_ubo_off || rel - sp.splice_ubo_off >= sp.cb_size) continue;
                                exact = false;
                                return 0;
                            }
                            const auto* p = TryMapCbufHostPtr(slot.host_va, off, 4u);
                            uint32_t value = 0;
                            if (p) std::memcpy(&value, p, sizeof(value));
                            else exact = false;
                            return value;
                        };
                        const auto word = shader::descriptor::EvaluatePlan(read.program, uniform,
                            [&](uint64_t) { exact = false; return 0u; });
                        const uint64_t offset = uint64_t(word) * 4;
                        if (!exact || offset + 4 > db[bi].b || offset > UINT64_MAX - db[bi].a ||
                            !CollectReadOnlyTics(db[bi].a + offset, 4)) {
                            exact = false;
                            break;
                        }
                    }
                    if (exact && seen) continue;
                }
                if (!db || bi >= count || !CollectReadOnlyTics(db[bi].a, db[bi].b)) {
                    restricted = false;
                    break;
                }
            }
        }

        if (need_bindless_heap) {
            if (!bl_maxwell_gob && computes) {
                for (const auto& cm : *computes) {
                    if (cm.is_maxwell_sass) { bl_maxwell_gob = true; break; }
                }
            }
            if (!bl_maxwell_gob) {
                for (size_t di = 0; di < n; ++di) {
                    if (draw_res[di].is_maxwell_sass) { bl_maxwell_gob = true; break; }
                }
            }
            if (bl_maxwell_gob) seen_maxwell_bindless_ = true;
            struct BindlessCbCtx {
                ParallelRecorder* self;
                decltype(ensure_cb)* ensure_fn;
                decltype(flush_cb)* flush_fn;
            } bl_ctx{this, &ensure_cb, &flush_cb};
            SyncBindlessTicTscHeap(
                bl_tic_pool, bl_tsc_pool, fastmem_base, translate_span, translate_va, user,
                [](void* u) -> VkCommandBuffer {
                    auto* c = static_cast<BindlessCbCtx*>(u);
                    (*c->ensure_fn)();
                    return c->self->upload_cb_;
                },
                [](void* u) {
                    auto* c = static_cast<BindlessCbCtx*>(u);
                    (*c->flush_fn)();
                },
                &bl_ctx, cur_rt_frame, restricted ? &bindless_demand_ : nullptr, bl_maxwell_gob);
        }
    }
    // Refresh GPU-written SSBO ranges AFTER graphics draws (including Geometry Shaders!) have resolved their SSBOs,
    // then resolve GPU-written indirect draw buffers & compacted index buffers against ssbo_pool_.
    const uint64_t t_reloc = TexProfNowNs();
    uint64_t t_indirect = 0, t_fill = 0, t_prep_real_end = 0;
    RefreshGpuWrittenRanges();
    const bool need_serial_vb_ib_alias =
        (!used_parallel_tex) || (gpu_written_ranges_gen_ != gw_gen_pre_par) ||
        !draw_xfb_res_.empty() || !active_xfb_ranges_.empty() ||
        gw_small_reactivated_.load(std::memory_order_relaxed);
    {
        const uint64_t ssbo_base = ssbo_pool_.GpuBase();
        const auto& gss = gpu_written_ranges_;
        const GpuSsboRange* last_gw_r = nullptr;
        auto touch_gw_range = [&](const GpuSsboRange* r) {
            if (r->entry_idx < ssbo_entries_.size()) {
                auto& ge = ssbo_entries_[r->entry_idx];
                if (ge.last_used_frame != cur_frame32) {
                    ge.last_used_frame = cur_frame32;
                }
                if (!ge.cpu_no_access && ge.last_presync_frame != cur_frame32) {
                    SyncGpuWrittenEntry(r->entry_idx, fastmem_base, translate_va, user, translate_span);
                }
            }
        };
        auto find_ssbo_off = [&](uint64_t gva, uint32_t need_bytes, uint64_t* out_off,
                                 bool skip_xfb = false) -> bool {
            if (last_gw_r != nullptr && gva >= last_gw_r->gva && gva + need_bytes <= last_gw_r->end &&
                last_gw_r->hva >= ssbo_base && (!skip_xfb || !last_gw_r->xfb_only)) {
                *out_off = (last_gw_r->hva - ssbo_base) + (gva - last_gw_r->gva);
                return true;
            }
            if (const auto* r = FindCoveringGpuWrittenRange(gva, need_bytes)) {
                if (r->hva >= ssbo_base && (!skip_xfb || !r->xfb_only)) {
                    last_gw_r = r;
                    touch_gw_range(r);
                    *out_off = (r->hva - ssbo_base) + (gva - r->gva);
                    return true;
                }
            }
            return false;
        };
        // Serial GW->VB / GW->IB aliasing reads only host draw_res & gpu_written_ranges_; deferred
        // post-wake after on_guest_snap_done so it never blocks Guest CPU inside PresentClientBuffer.
        struct IbCacheSlot {
            uint64_t gva;
            uint64_t need;
            uint64_t hva;
            uint32_t epoch;
            uint32_t pool_epoch;
        };
        static constexpr uint32_t kIndIbCacheSlots = 4096u;
        static IbCacheSlot s_ib_cache[kIndIbCacheSlots];
        uint64_t last_ind_ib_span_gva = 0, last_ind_ib_span_end = 0;
        uint32_t ind_cnt = indirect_draw_count_.load(std::memory_order_relaxed);
        if (ind_cnt > kMaxIndirectDraws) ind_cnt = kMaxIndirectDraws;
        static std::vector<uint32_t> s_ind_ro_ib_draws;
        s_ind_ro_ib_draws.clear();
        if (ind_cnt >= 64u && !gss.empty()) {
            // Parallel 4-worker GPU-written indirect command & IB SSBO resolution (with per-worker 1-entry range cache).
            struct IndParCtx {
                ParallelRecorder* self;
                const DrawPacket* draws;
                DrawResources* draw_res;
                const uint32_t* ind_buf;
                uint64_t ssbo_base;
                uint32_t cur_frame;
                std::vector<uint32_t> fallbacks[kMaxWorkers];
            } ictx{this, draws.data(), draw_res.data(), indirect_draw_buf_, ssbo_base, cur_frame32, {}};
            RunParallelFor(
                ind_cnt,
                [](uint32_t begin, uint32_t end, uint32_t wid, void* u) {
                    auto* c = static_cast<IndParCtx*>(u);
                    const uint32_t w = wid & 3u;
                    auto& fb = c->fallbacks[w];
                    const GpuSsboRange* lr = nullptr;
                    auto match_gw = [&](uint64_t gva, uint32_t need_b, uint64_t* out_o) -> bool {
                        if (lr != nullptr && gva >= lr->gva && gva + need_b <= lr->end && lr->hva >= c->ssbo_base) {
                            *out_o = (lr->hva - c->ssbo_base) + (gva - lr->gva);
                            return true;
                        }
                        if (const auto* r = c->self->FindCoveringGpuWrittenRange(gva, need_b)) {
                            if (r->hva >= c->ssbo_base) {
                                lr = r;
                                *out_o = (r->hva - c->ssbo_base) + (gva - r->gva);
                                return true;
                            }
                        }
                        return false;
                    };
                    for (uint32_t ii = begin; ii < end; ++ii) {
                        const uint32_t di = c->ind_buf[ii];
                        auto& dr = c->draw_res[di];
                        const uint32_t elem_sz = dr.is_mesh_draw ? 8u : (dr.indexed ? 20u : 16u);
                        const uint32_t ind_stride = dr.indirect_stride ? dr.indirect_stride : elem_sz;
                        const uint32_t ind_cnt = (dr.indirect_count_gpu_va != 0ull && dr.indirect_max_draws > 1u)
                                                     ? dr.indirect_max_draws : 1u;
                        const uint64_t span64 = (ind_cnt > 1u)
                                                    ? (static_cast<uint64_t>(ind_cnt - 1u) * ind_stride + elem_sz)
                                                    : static_cast<uint64_t>(elem_sz);
                        const uint32_t need = static_cast<uint32_t>(
                            span64 < (4ull * 1024u * 1024u) ? span64 : (4ull * 1024u * 1024u));
                        bool need_serial = false;
                        uint64_t off = 0;
                        if (match_gw(dr.indirect_gpu_va, need, &off)) {
                            dr.host_indirect_off = off;
                            dr.indirect_in_ssbo = true;
                        } else {
                            need_serial = true;
                        }
                        if (dr.indirect_count_gpu_va != 0ull) {
                            uint64_t coff = 0;
                            if (match_gw(dr.indirect_count_gpu_va, 4u, &coff)) {
                                dr.host_indirect_count_off = coff;
                                dr.indirect_count_in_ssbo = 1u;
                            } else {
                                need_serial = true;
                            }
                        }
                        if (dr.indexed && dr.ib_gpu_va != 0) {
                            const bool has_ib_snap = (dr.vb_snap != nullptr && dr.vb_snap->ib_snap != 0u);
                            uint64_t ib_off = 0;
                            const GpuSsboRange* ib_r = c->self->FindCoveringGpuWrittenRange(dr.ib_gpu_va, 4u);
                            const bool ib_written_now =
                                (ib_r != nullptr &&
                                 c->self->IsSsboWrittenAtOrBeforePass(ib_r->entry_idx, c->cur_frame,
                                                                      c->draws[di].pass_index));
                            if ((!has_ib_snap || ib_written_now) && match_gw(dr.ib_gpu_va, 4u, &ib_off)) {
                                dr.host_ib_off = ib_off;
                                dr.ib_in_ssbo = true;
                            } else if (!has_ib_snap) {
                                need_serial = true;
                            }
                        }
                        if (need_serial) fb.push_back(di);
                    }
                },
                &ictx);
            for (uint32_t w = 0; w < kMaxWorkers; ++w) {
                s_ind_ro_ib_draws.insert(s_ind_ro_ib_draws.end(),
                                         ictx.fallbacks[w].begin(), ictx.fallbacks[w].end());
            }
            if (s_ind_ro_ib_draws.size() > 1u && parallel_def_cb) {
                std::sort(s_ind_ro_ib_draws.begin(), s_ind_ro_ib_draws.end());
            }
        } else {
            if (ind_cnt > 1u && parallel_def_cb) {
                std::sort(indirect_draw_buf_, indirect_draw_buf_ + ind_cnt);
            }
            s_ind_ro_ib_draws.assign(indirect_draw_buf_, indirect_draw_buf_ + ind_cnt);
        }
        for (const uint32_t di : s_ind_ro_ib_draws) {
            auto& dr = draw_res[di];
            if (!dr.indirect_in_ssbo) {
                const uint32_t elem_sz = dr.is_mesh_draw ? 8u : (dr.indexed ? 20u : 16u);
                const uint32_t ind_stride = dr.indirect_stride ? dr.indirect_stride : elem_sz;
                const uint32_t ind_cnt = (dr.indirect_count_gpu_va != 0ull && dr.indirect_max_draws > 1u)
                                             ? dr.indirect_max_draws : 1u;
                const uint64_t span64 = (ind_cnt > 1u)
                                            ? (static_cast<uint64_t>(ind_cnt - 1u) * ind_stride + elem_sz)
                                            : static_cast<uint64_t>(elem_sz);
                const uint32_t need = static_cast<uint32_t>(
                    span64 < (4ull * 1024u * 1024u) ? span64 : (4ull * 1024u * 1024u));
                uint64_t off = 0;
                if (find_ssbo_off(dr.indirect_gpu_va, need, &off)) {
                    dr.host_indirect_off = off;
                    dr.indirect_in_ssbo = true;
                } else {
                    void* dst_p = nullptr;
                    uint64_t hva = 0;
                    if (vtx_ring_.Allocate(need, 16u, &dst_p, &hva)) {
                        if (ReadGuestBytesSpanZeroGaps(
                                fastmem_base, dr.indirect_gpu_va, dst_p, need,
                                [&](uint64_t g, uint64_t* cg) {
                                    if (translate_span) return translate_span(g, cg, user);
                                    if (cg) *cg = 0x1000ull - (g & 0xFFFull);
                                    return translate_va(g, user);
                                })) {
                            dr.host_indirect_off = hva - vtx_ring_.GpuBase();
                            vtx_ring_.FlushCpuRange(static_cast<size_t>(dr.host_indirect_off), need);
                            dr.indirect_in_ssbo = false;
                        }
                    }
                }
            }
            if (dr.indirect_count_gpu_va != 0ull && !dr.indirect_count_in_ssbo) {
                uint64_t coff = 0;
                if (find_ssbo_off(dr.indirect_count_gpu_va, 4u, &coff)) {
                    dr.host_indirect_count_off = coff;
                    dr.indirect_count_in_ssbo = 1u;
                } else {
                    uint32_t cnt_val = 0u;
                    uint64_t hva = 0;
                    if (ReadGuestBytesVa(fastmem_base, dr.indirect_count_gpu_va, &cnt_val, 4u,
                                         [&](uint64_t g) { return translate_va(g, user); }) &&
                        vtx_ring_.PushCopy(&cnt_val, 4u, 16, &hva)) {
                        dr.host_indirect_count_off = hva - vtx_ring_.GpuBase();
                        vtx_ring_.FlushCpuRange(static_cast<size_t>(dr.host_indirect_count_off), 4u);
                        dr.indirect_count_in_ssbo = 0u;
                    }
                }
            }
            if (dr.indexed && dr.ib_gpu_va != 0 && !dr.ib_in_ssbo) {
                const bool has_ib_snap = (dr.vb_snap != nullptr && dr.vb_snap->ib_snap != 0u);
                const GpuSsboRange* ib_r = has_ib_snap ? FindCoveringGpuWrittenRange(dr.ib_gpu_va, 4u) : nullptr;
                const bool ib_written_now =
                    (ib_r != nullptr &&
                     IsSsboWrittenAtOrBeforePass(ib_r->entry_idx, cur_frame32, draws[di].pass_index));
                uint64_t ib_off = 0;
                if ((!has_ib_snap || ib_written_now) && find_ssbo_off(dr.ib_gpu_va, 4u, &ib_off)) {
                    dr.host_ib_off = ib_off;
                    dr.ib_in_ssbo = true;
                } else if (!has_ib_snap) {
                    const uint32_t isz = (dr.ib_format == 2u) ? 4u : ((dr.ib_format == 0u) ? 1u : 2u);
                    uint64_t need_ib = dr.ib_limit_bytes;
                    const uint64_t cpu_end =
                        (static_cast<uint64_t>(dr.ib_first) + draws[di].vertex_count) * isz;
                    if (cpu_end > need_ib) need_ib = cpu_end;
                    uint32_t ind_w[5]{};
                    if (dr.indirect_in_ssbo && dr.host_indirect_off + 20u <= ssbo_pool_.Capacity()) {
                        std::memcpy(ind_w, ssbo_pool_.MappedBase() + dr.host_indirect_off, 20u);
                        if (ind_w[0] > 0u && ind_w[0] <= 16777216u && ind_w[2] <= 67108864u) {
                            const uint64_t gpu_end =
                                (static_cast<uint64_t>(ind_w[2]) + ind_w[0]) * isz;
                            if (gpu_end > need_ib) need_ib = gpu_end;
                        }
                    }
                    if (need_ib < 65536u) need_ib = 65536u;
                    if (need_ib > 16ull * 1024 * 1024) need_ib = 16ull * 1024 * 1024;
                    auto ind_ib_hash = [](uint64_t a) -> uint32_t {
                        return static_cast<uint32_t>((((a >> 12) ^ (a >> 16) ^ (a >> 28)) * 0x9e3779b9u) >> 20) &
                               (kIndIbCacheSlots - 1u);
                    };
                    uint64_t ib_req_gva = dr.ib_gpu_va;
                    uint64_t ib_sub_off = 0;
                    if (need_ib <= 65536u) {
                        const uint64_t ib_blk = dr.ib_gpu_va & ~0xFFFFull;
                        const uint64_t sub = dr.ib_gpu_va - ib_blk;
                        const uint64_t cand_need = (sub + need_ib + 65535ull) & ~65535ull;
                        const auto& bc = s_ib_cache[ind_ib_hash(ib_blk)];
                        if (bc.epoch == s_frame_cache_epoch && bc.pool_epoch == ssbo_pool_epoch_ &&
                            bc.gva == ib_blk && cand_need <= bc.need && bc.hva >= ssbo_base) {
                            dr.host_ib_off = (bc.hva - ssbo_base) + sub;
                            dr.ib_in_ssbo = true;
                            continue;
                        }
                        uint64_t span = 0;
                        bool span_ok = false;
                        if (ib_blk >= last_ind_ib_span_gva && ib_blk < last_ind_ib_span_end) {
                            span = last_ind_ib_span_end - ib_blk;
                            span_ok = true;
                        } else if (translate_span != nullptr) {
                            const uint64_t blk_cpu = translate_span(ib_blk, &span, user);
                            if (blk_cpu >= 0x100000ull && span > 0) {
                                last_ind_ib_span_gva = ib_blk;
                                last_ind_ib_span_end = ib_blk + span;
                                span_ok = true;
                            }
                        }
                        if (span_ok && span >= sub + need_ib) {
                            ib_req_gva = ib_blk;
                            ib_sub_off = sub;
                            need_ib = cand_need;
                            if (need_ib > span) need_ib = span;
                        }
                    }
                    need_ib = (need_ib + 4095ull) & ~4095ull;
#ifdef MARIACHII_HOST_BUILD
                    // An indirect index range can later back a 16-byte-aligned shader
                    // binding. Align its cache base and preserve the exact index offset.
                    const uint64_t prefix = ib_req_gva & 15ull;
                    ib_req_gva -= prefix;
                    ib_sub_off += prefix;
                    need_ib += prefix;
#endif
                    auto& ibc = s_ib_cache[ind_ib_hash(ib_req_gva)];
                    uint64_t ib_hva = 0;
                    if (ibc.epoch == s_frame_cache_epoch && ibc.pool_epoch == ssbo_pool_epoch_ &&
                        ibc.gva == ib_req_gva &&
                        need_ib <= ibc.need && ibc.hva >= ssbo_base) {
                        ib_hva = ibc.hva;
                    } else {
                        ib_hva = ResolvePersistentSsbo(
                            fastmem_base, ib_req_gva, static_cast<uint32_t>(need_ib), false,
                            translate_va, user, nullptr, translate_span);
                        if (ib_hva >= ssbo_base) {
                            ibc = {ib_req_gva, need_ib, ib_hva, s_frame_cache_epoch, ssbo_pool_epoch_};
                        }
                    }
                    if (ib_hva >= ssbo_base) {
                        dr.host_ib_off = (ib_hva - ssbo_base) + ib_sub_off;
                        dr.ib_in_ssbo = true;
                    }
                }
            }
        }
        if (prof_tex) t_indirect = TexProfNowNs();
        // General GPU pointer-list constant scatter-fill (e.g. indirect draw record reset VS):
        // Batches all targets into a single host vkCmdCopyBuffer before the pass executes, keeping
        // full GPU timeline ordering (reset -> GS atomic compaction -> vkCmdDrawIndexedIndirect).
        ptr_list_fills_.clear();
        ptr_list_copy_regions_.clear();
        if (pipe_cache_.HasAnyPtrListFill()) {
        uint32_t pf_last_pid = 0;
        const shader::CompiledPipeline* pf_last_cp = nullptr;
        uint64_t pf_last_pg = UINT64_MAX, pf_last_pcpu = 0;
        for (size_t di = snapshot_draw_reads_.NextFill(0, n); di < n;
             di = snapshot_draw_reads_.NextFill(di + 1, n)) {
            const auto& d = draws[di];
            if (d.pipeline_id == 0u || d.vertex_count == 0u || d.vertex_count > 262144u) continue;
            const auto* cp = (d.pipeline_id == pf_last_pid) ? pf_last_cp : pipe_cache_.FindById(d.pipeline_id);
            pf_last_pid = d.pipeline_id;
            pf_last_cp = cp;
            if (!cp || !cp->ptr_list_fill.valid) continue;
            const auto& fill = cp->ptr_list_fill;
            const auto& dr = draw_res[di];
            if (fill.cbuf_index >= 18u || fill.word_count == 0u || fill.word_count > 16u) continue;
            uint64_t list_gva = 0;
            uint32_t list_size = 0;
            const uint32_t cb_bit = 1u << fill.cbuf_index;
            const DrawCbufBlock* const dr_cb = dr.cbufs;
            if (dr_cb != nullptr && (dr_cb->present_mask[0] & cb_bit) != 0u) {
                const auto& ce = dr_cb->Entry(0, fill.cbuf_index);
                const uint8_t* fp =
                    ((dr_cb->valid_mask[0] & cb_bit) != 0u && fill.cbuf_offset + 12u <= ce.size)
                        ? TryMapCbufHostPtr(ce.host_va, fill.cbuf_offset, 12u)
                        : nullptr;
                if (fp != nullptr) {
                    std::memcpy(&list_gva, fp, 8);
                    std::memcpy(&list_size, fp + 8u, 4);
                } else if ((dr_cb->guest_mask[0] & cb_bit) != 0u && ce.guest_va != 0ull) {
                    uint8_t desc12[12]{};
                    if (ReadGuestBytesVa(fastmem_base, ce.guest_va + fill.cbuf_offset, desc12, 12u,
                                         [&](uint64_t g) { return translate_va(g, user); })) {
                        std::memcpy(&list_gva, desc12, 8);
                        std::memcpy(&list_size, desc12 + 8u, 4);
                    }
                }
            }
            list_gva &= 0xFFFFFFFFFFull;
            if (list_gva < 0x100000ull) continue;
            const uint64_t stride = fill.stride ? fill.stride : 8u;
            const uint64_t req_end = static_cast<uint64_t>(d.first_vertex) + d.vertex_count;
            if (list_size > 0 && req_end > static_cast<uint64_t>(list_size) / stride) continue;
            const uint32_t fill_bytes = fill.word_count * 4u;
            uint64_t tmpl_hva = 0;
            if (!vtx_ring_.PushCopy(fill.words, fill_bytes, 16u, &tmpl_hva)) continue;
            const uint64_t tmpl_off = tmpl_hva - vtx_ring_.GpuBase();
            vtx_ring_.FlushCpuRange(static_cast<size_t>(tmpl_off), fill_bytes);
            const uint32_t first_reg = static_cast<uint32_t>(ptr_list_copy_regions_.size());
            uint64_t cur_va = list_gva + static_cast<uint64_t>(d.first_vertex) * stride;
            uint32_t rem = d.vertex_count;
            uint8_t* fastmem_mut = const_cast<uint8_t*>(fastmem_base);
            while (rem > 0u) {
                uint64_t contig = 0;
                const uint64_t lcpu = translate_span ? translate_span(cur_va, &contig, user)
                                                     : translate_va(cur_va, user);
                if (lcpu < 0x100000ull || lcpu >= 0x4000000000ull) break;
                if (!translate_span) contig = 0x1000u - (cur_va & 0xFFFu);
                uint32_t take = static_cast<uint32_t>(contig / stride);
                if (take == 0u) {
                    // Straddles a page boundary: read 8 bytes across page
                    uint64_t ptr = 0;
                    uint8_t pb[8]{};
                    for (uint32_t b = 0; b < 8u; ++b) {
                        const uint64_t bc = translate_va(cur_va + b, user);
                        if (bc >= 0x100000ull && bc < 0x4000000000ull) pb[b] = fastmem_base[bc];
                    }
                    std::memcpy(&ptr, pb, 8);
                    ptr &= 0xFFFFFFFFFFull;
                    if (ptr >= 0x100000ull) {
                        uint64_t soff = 0;
                        if (find_ssbo_off(ptr, fill_bytes, &soff)) {
                            ptr_list_copy_regions_.push_back(VkBufferCopy{tmpl_off, soff, fill_bytes});
                        } else {
                            const uint64_t pcpu = translate_va(ptr, user);
                            if (pcpu >= 0x100000ull && pcpu < 0x4000000000ull &&
                                (ptr & 0xFFFu) + fill_bytes <= 0x1000u) {
                                std::memcpy(fastmem_mut + pcpu, fill.words, fill_bytes);
                            }
                        }
                    }
                    cur_va += stride;
                    --rem;
                    continue;
                }
                if (take > rem) take = rem;
                const uint8_t* psrc = fastmem_base + lcpu;
                for (uint32_t k = 0; k < take; ++k) {
                    uint64_t ptr = 0;
                    std::memcpy(&ptr, psrc + static_cast<size_t>(k) * stride, 8);
                    ptr &= 0xFFFFFFFFFFull;
                    if (ptr < 0x100000ull) continue;
                    uint64_t soff = 0;
                    if (find_ssbo_off(ptr, fill_bytes, &soff)) {
                        ptr_list_copy_regions_.push_back(VkBufferCopy{tmpl_off, soff, fill_bytes});
                    } else {
                        const uint64_t pg = ptr & ~0xFFFull;
                        uint64_t pcpu = 0;
                        if (pg == pf_last_pg) {
                            pcpu = pf_last_pcpu + (ptr & 0xFFFu);
                        } else {
                            const uint64_t base_cpu = translate_va(pg, user);
                            if (base_cpu >= 0x100000ull && base_cpu < 0x4000000000ull) {
                                pf_last_pg = pg;
                                pf_last_pcpu = base_cpu;
                                pcpu = base_cpu + (ptr & 0xFFFu);
                            }
                        }
                        if (pcpu >= 0x100000ull && pcpu < 0x4000000000ull &&
                            (ptr & 0xFFFu) + fill_bytes <= 0x1000u) {
                            std::memcpy(fastmem_mut + pcpu, fill.words, fill_bytes);
                        }
                    }
                }
                cur_va += static_cast<uint64_t>(take) * stride;
                rem -= take;
            }
            const uint32_t reg_cnt = static_cast<uint32_t>(ptr_list_copy_regions_.size()) - first_reg;
            if (reg_cnt > 0u) {
                ptr_list_fills_.push_back(PtrListFillBatch{d.pass_index, UINT32_MAX, first_reg, reg_cnt, false});
            }
        }
        } // HasAnyPtrListFill
        if (prof_tex) t_fill = TexProfNowNs();
    }
    // Quad/QuadStrip triangulation operates strictly on host-snapshotted vtx_ring_/ssbo_pool_
    // buffers; deferred post-wake after on_guest_snap_done + CommitStagedSsboDeltas.

    // Deterministically advance any paced sparse texture arrays once per frame (so parallel Find() hits
    // never stall multi-frame streaming and sparse uploads stay smoothly budgeted per frame).
    if (translate_span != nullptr && tex_cache_.HasPendingSparseWork()) {
        struct SparseCbCtx {
            decltype(ensure_cb)* ensure;
            VkCommandBuffer cb;
        } sctx{&ensure_cb, upload_cb_};
        tex_cache_.RefreshPendingSparseArrays(
            [](void* cu) -> VkCommandBuffer {
                auto* sc = static_cast<SparseCbCtx*>(cu);
                (*sc->ensure)();
                return sc->cb;
            },
            &sctx, fastmem_base, translate_span, user);
    }

    // Mark GPU-written SSBOs touched by GPU-timeline DMA/Clear/InlineBufferWrite so Drain delivers
    // their final post-GPU values to guest RAM even if no shader bound them for write this frame.
    pending_cpu_dma_copies_.clear();
    if (gpu_copies != nullptr && !gpu_copies->empty()) {
        RefreshGpuWrittenRanges();
    }
    if (gpu_copies != nullptr && !gpu_copies->empty() && !gpu_written_ranges_.empty()) {
        auto overlaps_gw = [&](uint64_t lo_va, uint64_t hi_va) -> bool {
            const auto& gss = gpu_written_ranges_;
            if (hi_va <= gpu_written_min_g_ || lo_va >= gpu_written_max_e_) return false;
            size_t lo = 0, hi = gss.size();
            while (lo < hi) {
                const size_t mid = (lo + hi) >> 1;
                if (gss[mid].prefix_max_end <= lo_va) lo = mid + 1u;
                else hi = mid;
            }
            for (size_t idx = lo; idx < gss.size(); ++idx) {
                const auto& r = gss[idx];
                if (r.gva >= hi_va) break;
                if (lo_va < r.end) return true;
            }
            return false;
        };
        auto read_guest_words = [&](uint64_t gva, uint32_t* dst_w, uint32_t word_cnt) {
            uint8_t* dst_b = reinterpret_cast<uint8_t*>(dst_w);
            const uint32_t total = word_cnt * 4u;
            uint32_t done = 0u;
            while (done < total) {
                uint64_t cpu = 0ull;
                uint64_t contig = 0ull;
                if (translate_span != nullptr) {
                    cpu = translate_span(gva + done, &contig, user);
                } else {
                    cpu = translate_va(gva + done, user);
                    contig = 0x1000u - static_cast<uint32_t>((gva + done) & 0xFFFu);
                }
                const uint32_t rem = total - done;
                if (cpu < 0x100000ull || cpu >= 0x4000000000ull || contig == 0ull) {
                    const uint32_t step = (rem < (0x1000u - static_cast<uint32_t>((gva + done) & 0xFFFu)))
                                              ? rem
                                              : (0x1000u - static_cast<uint32_t>((gva + done) & 0xFFFu));
                    std::memset(dst_b + done, 0, step);
                    done += step;
                    continue;
                }
                const uint32_t take = (rem < contig) ? rem : static_cast<uint32_t>(contig);
                std::memcpy(dst_b + done, fastmem_base + cpu, take);
                done += take;
            }
        };
        // Pre-allocate & guest-seed GPU-written SSBO destinations for GPU->CPU DmaBufferCopy
        // readbacks up to 512 KiB before waking the guest CPU, so Drain sees exact pre-copy
        // guest RAM in shadow_words/gpu_words (even when the GPU copies zeros over stale RAM).
        bool did_resolve_dma = false;
        std::vector<uint8_t> dma_src_is_gw(gpu_copies->size(), 0u);
        for (size_t gi = 0; gi < gpu_copies->size(); ++gi) {
            const auto& gp = (*gpu_copies)[gi];
            if (gp.kind != GpuCopyKind::DmaBufferCopy || gp.copy_bytes < 4u || gp.copy_bytes > 32u * 1024u * 1024u) {
                continue;
            }
            if (gp.src_va < 0x100000ull || gp.dst_va < 0x100000ull) continue;
            if (!overlaps_gw(gp.src_va, gp.src_va + gp.copy_bytes)) continue;
            dma_src_is_gw[gi] = 1u;
            (void)ResolvePersistentSsbo(fastmem_base, gp.dst_va, gp.copy_bytes, /*is_written=*/true,
                                        translate_va, user, nullptr, translate_span,
                                        /*defer_gw_sync=*/true, /*exact_size=*/true,
                                        false, false, false, gp.before_pass_index);
            did_resolve_dma = true;
        }
        if (did_resolve_dma) RefreshGpuWrittenRanges();
        const auto& gss = gpu_written_ranges_;
        auto count_mapped_bytes = [&](uint64_t gva, uint32_t total) -> uint32_t {
            uint32_t done = 0u;
            uint32_t mapped = 0u;
            while (done < total) {
                uint64_t cpu = 0ull;
                uint64_t contig = 0ull;
                if (translate_span != nullptr) {
                    cpu = translate_span(gva + done, &contig, user);
                } else {
                    cpu = translate_va(gva + done, user);
                    contig = 0x1000u - static_cast<uint32_t>((gva + done) & 0xFFFu);
                }
                const uint32_t rem = total - done;
                if (cpu < 0x100000ull || cpu >= 0x4000000000ull || contig == 0ull) {
                    const uint32_t pg_rem = 0x1000u - static_cast<uint32_t>((gva + done) & 0xFFFu);
                    done += (rem < pg_rem) ? rem : pg_rem;
                    continue;
                }
                const uint32_t take = (rem < contig) ? rem : static_cast<uint32_t>(contig);
                mapped += take;
                done += take;
            }
            return mapped;
        };
        auto read_guest_bytes = [&](uint64_t gva, uint8_t* dst_b, uint32_t total) {
            uint32_t done = 0u;
            while (done < total) {
                uint64_t cpu = 0ull;
                uint64_t contig = 0ull;
                if (translate_span != nullptr) {
                    cpu = translate_span(gva + done, &contig, user);
                } else {
                    cpu = translate_va(gva + done, user);
                    contig = 0x1000u - static_cast<uint32_t>((gva + done) & 0xFFFu);
                }
                const uint32_t rem = total - done;
                if (cpu < 0x100000ull || cpu >= 0x4000000000ull || contig == 0ull) {
                    const uint32_t step = (rem < (0x1000u - static_cast<uint32_t>((gva + done) & 0xFFFu)))
                                              ? rem
                                              : (0x1000u - static_cast<uint32_t>((gva + done) & 0xFFFu));
                    std::memset(dst_b + done, 0, step);
                    done += step;
                    continue;
                }
                const uint32_t take = (rem < contig) ? rem : static_cast<uint32_t>(contig);
                std::memcpy(dst_b + done, fastmem_base + cpu, take);
                done += take;
            }
        };
        for (uint32_t copy_idx = 0u; copy_idx < static_cast<uint32_t>(gpu_copies->size()); ++copy_idx) {
            const auto& gp = (*gpu_copies)[copy_idx];
            if (gp.kind != GpuCopyKind::DmaBufferClear && gp.kind != GpuCopyKind::DmaBufferCopy &&
                gp.kind != GpuCopyKind::InlineBufferWrite) {
                continue;
            }
            const bool src_is_gw = (gp.kind == GpuCopyKind::DmaBufferCopy &&
                                    gp.src_va >= 0x100000ull &&
                                    (dma_src_is_gw[copy_idx] != 0u ||
                                     ((gp.copy_bytes < 4u || gp.copy_bytes > 32u * 1024u * 1024u || gp.dst_va < 0x100000ull || did_resolve_dma) &&
                                      overlaps_gw(gp.src_va, gp.src_va + gp.copy_bytes))));
            const bool is_dma_rb = (src_is_gw && gp.copy_bytes >= 4u && gp.copy_bytes <= 2097152u);
            if (is_dma_rb) {
                GpuMapMeta dmeta{};
                const bool dst_gpu_only =
                    (query_map_meta_fn_ != nullptr &&
                     query_map_meta_fn_(gp.dst_va, &dmeta, query_map_meta_user_) &&
                     dmeta.valid && (dmeta.cpu_perm == 0u || dmeta.gpu_only_region != 0u));
                if (!dst_gpu_only) {
                    slot_has_gw_dma_rb_[cur_slot_] = true;
                    // Tag the covering GW SSBO destination BEFORE visibility classification and
                    // ssbo_hash_pipe_ so passive_overlap and lazy-page skipping never demote an
                    // explicit GPU->CPU DmaBufferCopy staging buffer to GpuOnly.
                    for (const uint32_t gidx : gpu_written_ssbo_indices_) {
                        if (gidx >= ssbo_entries_.size()) continue;
                        auto& se = ssbo_entries_[gidx];
                        if (se.gpu_written && se.host_va[0] != 0 &&
                            gp.dst_va >= se.guest_va &&
                            gp.dst_va + gp.copy_bytes <= se.guest_va + se.size) {
                            se.last_dma_copy_rb_frame = cur_frame32;
                            break;
                        }
                    }
                }
            }
            const bool is_cpu_to_gw_dma = (gp.kind == GpuCopyKind::DmaBufferCopy && !src_is_gw &&
                                           gp.skip_cpu_copy == 0u &&
                                           gp.copy_bytes > 0u && gp.copy_bytes <= 32u * 1024u * 1024u &&
                                           gp.dst_va >= 0x100000ull);
            const uint64_t dl = gp.dst_va;
            const uint64_t dh = gp.dst_va + gp.copy_bytes;
            if (dh <= gpu_written_min_g_ || dl >= gpu_written_max_e_) continue;
            size_t lo = 0, hi = gss.size();
            while (lo < hi) {
                const size_t mid = (lo + hi) >> 1;
                if (gss[mid].prefix_max_end <= dl) lo = mid + 1u;
                else hi = mid;
            }
            for (size_t idx = lo; idx < gss.size(); ++idx) {
                const auto& r = gss[idx];
                if (r.gva >= dh) break;
                if (dl < r.end && r.entry_idx < ssbo_entries_.size()) {
                    auto& e = ssbo_entries_[r.entry_idx];
                    if (is_cpu_to_gw_dma) {
                        // CPU staging -> GPU-written SSBO pool upload: on live console Stage1Front
                        // already wrote the CPU payload into fastmem at gp.dst_va; on .mframe replay
                        // dst_va may be absent from mf.pages (or zero-backed in sparse fastmem), so
                        // prefer gp.src_va when restored storage is active and skip queueing when
                        // the copy source is unmapped so restored ssbo_pool_ data stays intact.
                        if (e.host_va[0] != 0 && e.size > 0u && fastmem_base != nullptr && translate_va != nullptr) {
                            const uint64_t ov_lo = (dl > e.guest_va) ? dl : e.guest_va;
                            const uint64_t ov_hi = (dh < e.guest_va + e.size) ? dh : (e.guest_va + e.size);
                            const uint32_t ov_len = (ov_hi > ov_lo) ? static_cast<uint32_t>(ov_hi - ov_lo) : 0u;
                            if (ov_len > 0u) {
                                const uint64_t src_ov_lo =
                                    (gp.src_va >= 0x100000ull) ? (gp.src_va + (ov_lo - dl)) : 0ull;
                                const bool src_mapped =
                                    (src_ov_lo >= 0x100000ull && count_mapped_bytes(src_ov_lo, ov_len) == ov_len);
                                const bool dst_mapped = (count_mapped_bytes(ov_lo, ov_len) == ov_len);
                                uint64_t payload_va = 0ull;
                                if (replay_restored_storage_) {
                                    if (src_mapped) payload_va = src_ov_lo;
                                } else if (dst_mapped) {
                                    payload_va = ov_lo;
                                } else if (src_mapped) {
                                    payload_va = src_ov_lo;
                                }
                                void* vtx_dst = nullptr;
                                uint64_t vtx_gpu = 0;
                                if (payload_va != 0ull && vtx_ring_.Allocate(ov_len, 16u, &vtx_dst, &vtx_gpu)) {
                                    auto* vtx_b = static_cast<uint8_t*>(vtx_dst);
                                    read_guest_bytes(payload_va, vtx_b, ov_len);
                                    const size_t vtx_off = static_cast<size_t>(vtx_gpu - vtx_ring_.GpuBase());
                                    vtx_ring_.FlushCpuRange(vtx_off, ov_len);
                                    pending_cpu_dma_copies_.push_back({
                                        copy_idx,
                                        r.entry_idx,
                                        vtx_off,
                                        e.host_off[0] + static_cast<size_t>(ov_lo - e.guest_va),
                                        ov_len,
                                    });
                                    // Keep shadow words synchronized across aligned 32-bit words covering [ov_lo, ov_hi).
                                    const uint32_t w0 = static_cast<uint32_t>((ov_lo - e.guest_va) / 4ull);
                                    const uint32_t w1 = static_cast<uint32_t>((ov_hi - e.guest_va + 3ull) / 4ull);
                                    const uint32_t total_w = e.size / 4u;
                                    const uint32_t cw1 = (w1 <= total_w) ? w1 : total_w;
                                    if (cw1 > w0) {
                                        const uint32_t nw = cw1 - w0;
                                        dma_rb_guest_tmp_.resize(nw);
                                        if (((ov_lo - e.guest_va) & 3ull) == 0ull && ov_len == nw * 4u) {
                                            std::memcpy(dma_rb_guest_tmp_.data(), vtx_b, static_cast<size_t>(nw) * 4u);
                                        } else if (payload_va == ov_lo) {
                                            read_guest_words(e.guest_va + static_cast<uint64_t>(w0) * 4ull,
                                                             dma_rb_guest_tmp_.data(), nw);
                                        } else {
                                            const uint64_t sh_dst_va = e.guest_va + static_cast<uint64_t>(w0) * 4ull;
                                            const uint64_t sh_src_va =
                                                (sh_dst_va >= dl) ? (gp.src_va + (sh_dst_va - dl)) : payload_va;
                                            read_guest_words(sh_src_va, dma_rb_guest_tmp_.data(), nw);
                                        }
                                    if (e.UsesLargeShadow()) {
                                        const uint8_t* entry_pool = ssbo_pool_.MappedBase() + e.host_off[0];
                                        e.EnsureLargeShadowRange(static_cast<uint64_t>(w0) * 4ull,
                                                                 (cw1 - w0) * 4u, entry_pool);
                                        uint32_t wi = w0;
                                        while (wi < cw1) {
                                            const uint32_t pidx = wi >> kSsboHashBlockShift;
                                            const uint32_t lw0 = wi & (kLargeSsboPageWords - 1u);
                                            const uint32_t rem_p = kLargeSsboPageWords - lw0;
                                            const uint32_t take = (cw1 - wi < rem_p) ? (cw1 - wi) : rem_p;
                                            auto* pg = e.large_shadow ? e.large_shadow->FindPage(pidx) : nullptr;
                                            if (pg && lw0 < pg->word_count) {
                                                const uint32_t n = (lw0 + take <= pg->word_count) ? take : (pg->word_count - lw0);
                                                const uint32_t* src_p = dma_rb_guest_tmp_.data() + (wi - w0);
                                                std::memcpy(pg->shadow_words + lw0, src_p, static_cast<size_t>(n) * 4u);
                                                std::memcpy(pg->gpu_words + lw0, src_p, static_cast<size_t>(n) * 4u);
                                                for (uint32_t j = 0; j < n; ++j) {
                                                    const uint32_t gv = src_p[j];
                                                    pg->shadow_flags[lw0 + j] = static_cast<uint8_t>(
                                                        (pg->shadow_flags[lw0 + j] & ~(kSsboWordGpuWrote | kSsboWordForceDmaReadback |
                                                                                       kSsboWordCpuWrote | kSsboWordCpuZeroReset)) |
                                                        (gv != 0u ? kSsboWordCpuWrote : kSsboWordCpuZeroReset));
                                                }
                                                pg->block_hash.valid = false;
                                            }
                                            wi += take;
                                        }
                                    } else if (!e.shadow_words.empty() && cw1 <= e.shadow_words.size()) {
                                        const uint32_t n = cw1 - w0;
                                        if (e.gpu_words.size() != e.shadow_words.size()) e.gpu_words = e.shadow_words;
                                        if (e.shadow_flags.size() < e.shadow_words.size()) e.shadow_flags.resize(e.shadow_words.size(), 0u);
                                        std::memcpy(e.shadow_words.data() + w0, dma_rb_guest_tmp_.data(), static_cast<size_t>(n) * 4u);
                                        std::memcpy(e.gpu_words.data() + w0, dma_rb_guest_tmp_.data(), static_cast<size_t>(n) * 4u);
                                        for (uint32_t j = 0; j < n; ++j) {
                                            const uint32_t wi = w0 + j;
                                            const uint32_t gv = dma_rb_guest_tmp_[j];
                                            e.shadow_flags[wi] = static_cast<uint8_t>(
                                                (e.shadow_flags[wi] & ~(kSsboWordGpuWrote | kSsboWordForceDmaReadback |
                                                                        kSsboWordCpuWrote | kSsboWordCpuZeroReset)) |
                                                (gv != 0u ? kSsboWordCpuWrote : kSsboWordCpuZeroReset));
                                            const uint32_t blk = wi >> kSsboHashBlockShift;
                                            if (blk < e.block_hashes.size()) e.block_hashes[blk].valid = false;
                                        }
                                    }
                                }
                                }
                            }
                        }
                        continue;
                    }
                    e.last_gpu_write_cs_idx = UINT32_MAX;
                    MarkGwWrittenThisFrame(r.entry_idx, cur_frame32, gp.before_pass_index);
                    if (is_dma_rb && e.host_va[0] != 0 && e.size >= 4u &&
                        fastmem_base != nullptr && translate_va != nullptr) {
                        const uint64_t ov_lo = (dl > e.guest_va) ? dl : e.guest_va;
                        const uint64_t ov_hi = (dh < e.guest_va + e.size) ? dh : (e.guest_va + e.size);
                        const uint32_t w0 = static_cast<uint32_t>((ov_lo - e.guest_va) / 4ull);
                        const uint32_t w1 = static_cast<uint32_t>((ov_hi - e.guest_va) / 4ull);
                        if (e.UsesLargeShadow()) {
                            if (w1 > w0 && w1 <= e.size / 4u) {
                                const uint8_t* entry_pool = ssbo_pool_.MappedBase() + e.host_off[0];
                                e.EnsureLargeShadowRange(ov_lo - e.guest_va, static_cast<uint32_t>(ov_hi - ov_lo), entry_pool);
                                dma_rb_guest_tmp_.resize(w1 - w0);
                                read_guest_words(e.guest_va + static_cast<uint64_t>(w0) * 4ull,
                                                 dma_rb_guest_tmp_.data(), w1 - w0);
                                uint32_t wi = w0;
                                while (wi < w1) {
                                    const uint32_t pidx = wi >> kSsboHashBlockShift;
                                    const uint32_t lw0 = wi & (kLargeSsboPageWords - 1u);
                                    const uint32_t rem_p = kLargeSsboPageWords - lw0;
                                    const uint32_t take = (w1 - wi < rem_p) ? (w1 - wi) : rem_p;
                                    auto* pg = e.large_shadow ? e.large_shadow->FindPage(pidx) : nullptr;
                                    if (pg && lw0 < pg->word_count) {
                                        const uint32_t n = (lw0 + take <= pg->word_count) ? take : (pg->word_count - lw0);
                                        const uint32_t* src_p = dma_rb_guest_tmp_.data() + (wi - w0);
                                        const size_t nbytes = static_cast<size_t>(n) * 4u;
                                        bool dirty_pg = (std::memcmp(pg->shadow_words + lw0, src_p, nbytes) != 0) ||
                                                        (std::memcmp(pg->gpu_words + lw0, src_p, nbytes) != 0);
                                        if (dirty_pg) {
                                            std::memcpy(pg->shadow_words + lw0, src_p, nbytes);
                                            std::memcpy(pg->gpu_words + lw0, src_p, nbytes);
                                        }
                                        for (uint32_t j = 0; j < n; ++j) {
                                            if ((pg->shadow_flags[lw0 + j] & (kSsboWordCpuWrote | kSsboWordCpuZeroReset)) != 0u) {
                                                pg->shadow_flags[lw0 + j] &= static_cast<uint8_t>(~(kSsboWordCpuWrote | kSsboWordCpuZeroReset));
                                                dirty_pg = true;
                                            }
                                        }
                                        if (dirty_pg) pg->block_hash.valid = false;
                                    }
                                    wi += take;
                                }
                            }
                        } else if (e.size <= 524288u) {
                            const uint32_t nw = e.size / 4u;
                            const bool newly_seeded = (e.shadow_words.size() != nw);
                            if (newly_seeded) {
                                e.shadow_words.resize(nw);
                                std::memcpy(e.shadow_words.data(), ssbo_pool_.MappedBase() + e.host_off[0], nw * 4u);
                                e.gpu_words = e.shadow_words;
                                e.shadow_flags.assign(nw, 0u);
                            } else if (e.gpu_words.size() != nw) {
                                e.gpu_words = e.shadow_words;
                            }
                            if (e.shadow_flags.size() < nw) e.shadow_flags.resize(nw, 0u);
                            if (w1 > w0 && w1 <= nw) {
                                dma_rb_guest_tmp_.resize(w1 - w0);
                                read_guest_words(e.guest_va + static_cast<uint64_t>(w0) * 4ull,
                                                 dma_rb_guest_tmp_.data(), w1 - w0);
                                uint32_t wi = w0;
                                while (wi < w1) {
                                    const uint32_t blk = wi >> kSsboHashBlockShift;
                                    const uint32_t blk_end = ((blk + 1u) << kSsboHashBlockShift);
                                    const uint32_t end_w = (w1 < blk_end) ? w1 : blk_end;
                                    const uint32_t n = end_w - wi;
                                    const uint32_t* src_p = dma_rb_guest_tmp_.data() + (wi - w0);
                                    const size_t nbytes = static_cast<size_t>(n) * 4u;
                                    bool dirty_blk = newly_seeded ||
                                                     (std::memcmp(e.shadow_words.data() + wi, src_p, nbytes) != 0) ||
                                                     (std::memcmp(e.gpu_words.data() + wi, src_p, nbytes) != 0);
                                    if (dirty_blk) {
                                        std::memcpy(e.shadow_words.data() + wi, src_p, nbytes);
                                        std::memcpy(e.gpu_words.data() + wi, src_p, nbytes);
                                    }
                                    for (uint32_t j = wi; j < end_w; ++j) {
                                        if ((e.shadow_flags[j] & (kSsboWordCpuWrote | kSsboWordCpuZeroReset)) != 0u) {
                                            e.shadow_flags[j] &= static_cast<uint8_t>(~(kSsboWordCpuWrote | kSsboWordCpuZeroReset));
                                            dirty_blk = true;
                                        }
                                    }
                                    if (dirty_blk && blk < e.block_hashes.size()) {
                                        e.block_hashes[blk].valid = false;
                                    }
                                    wi = end_w;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    // Enqueue only GPU-written SSBOs actually written on this frame into pending_ssbo_readback_[fslot].
    // Skip pure GPU->GPU transform-feedback buffers (xfb_only) from passive readback.
    {
        const uint64_t versions_begin = TexProfNowNs();
        const uint32_t fslot = cur_slot_ & 1u;
        slot_gen_[fslot] = next_slot_gen_++;
        pending_rb_map_epoch_[fslot] = static_cast<uint32_t>(cur_tlb_epoch_);
        pending_ssbo_readback_[fslot].clear();
        pending_ssbo_has_cpu_visible_[fslot] = false;
        pending_ssbo_has_prev_frame_read_[fslot] = false;
        pending_ssbo_has_dma_rb_[fslot] = false;
        slot_cpu_rb_first_cs_[fslot] = UINT32_MAX;
        slot_cpu_rb_last_cs_[fslot] = 0u;
        const bool trace_ssbo = sync_trace::Active();
        size_t prof_perm0 = 0, prof_perm3 = 0, prof_attr_nz = 0, prof_s80_nz = 0, prof_go = 0;
        size_t prof_rw_sf = 0, prof_rw_pf = 0, prof_rw_ar = 0, prof_rw_warm = 0, prof_rw_watch = 0, prof_rw_osc = 0;
        size_t prof_ng_init = 0, prof_ng_spor = 0, prof_ng_alias = 0, prof_ng_gt64k = 0, prof_ng_nocs = 0;
        size_t prof_lazy_skip = 0, prof_lazy_kb = 0;
        const bool use_read_watch = (read_watcher_ != nullptr && !read_watcher_->Overflowed());
        const bool allow_passive_ovl = passive_overlap_active_;
        if (read_watcher_ != nullptr) {
            watched_ssbo_scratch_.clear();
        }
        bool watch_overflow = false;
        auto arm_watch_subrange = [&](const PersistentSsboEntry& e, uint32_t gidx, uint32_t wf,
                                      uint64_t base_cpu, uint64_t base_contig) {
            // Wait until at least 1 completed GPU drain has measured the exact [gpu_dirty_min_off,
            // gpu_dirty_max_off) byte subrange actually modified by the GPU so CPU-only header
            // reads inside shared buffers never false-trigger same-frame deferral.
            if (e.gw_drain_count == 0u) return;
            const uint32_t g_min = __atomic_load_n(&e.gpu_dirty_min_off, __ATOMIC_RELAXED);
            const uint32_t g_max = __atomic_load_n(&e.gpu_dirty_max_off, __ATOMIC_RELAXED);
            if (g_min >= g_max || g_min >= e.size) {
                return; // GPU has not modified any byte of this SSBO on completed drains
            }
            const uint32_t lo_off = g_min;
            const uint32_t hi_off = (g_max < e.size) ? g_max : e.size;
            uint32_t armed_off = lo_off;
            while (armed_off < hi_off) {
                uint64_t seg_c = 0ull;
                uint64_t seg_cpu = 0ull;
                if (armed_off == 0u && base_cpu >= 0x100000ull && base_cpu < 0x4000000000ull) {
                    seg_cpu = base_cpu;
                    seg_c = translate_span ? base_contig : (0x1000ull - (e.guest_va & 0xFFFull));
                } else if (armed_off < base_contig && base_cpu >= 0x100000ull && base_cpu < 0x4000000000ull) {
                    seg_cpu = base_cpu + armed_off;
                    seg_c = base_contig - armed_off;
                } else if (translate_span) {
                    seg_cpu = translate_span(e.guest_va + armed_off, &seg_c, user);
                } else {
                    seg_cpu = translate_va(e.guest_va + armed_off, user);
                    seg_c = 0x1000ull - ((e.guest_va + armed_off) & 0xFFFull);
                }
                const uint32_t rem = hi_off - armed_off;
                const uint32_t take = (seg_c > 0ull && seg_c < rem) ? static_cast<uint32_t>(seg_c) : rem;
                if (seg_cpu >= 0x100000ull && seg_cpu < 0x4000000000ull && take > 0u) {
                    if (watched_ssbo_scratch_.size() < SsboReadWatcher::kMaxWatched) {
                        watched_ssbo_scratch_.push_back(
                            {seg_cpu, seg_cpu + take, e.guest_va, gidx, wf, armed_off, 0u});
                    } else {
                        watch_overflow = true;
                    }
                }
                armed_off += (take > 0u) ? take : 0x1000u;
            }
        };
        for (uint32_t w = 0u; w < kMaxWorkers; ++w) {
            if (!worker_written_gw_[w].empty()) {
                frame_written_gw_indices_.insert(frame_written_gw_indices_.end(),
                                                 worker_written_gw_[w].begin(),
                                                 worker_written_gw_[w].end());
                worker_written_gw_[w].clear();
            }
        }
        const size_t n_fw_gw = frame_written_gw_indices_.size();
        const size_t n_ssbo_ent = ssbo_entries_.size();
        const bool rw_has_obs = (read_watcher_ != nullptr &&
                                 (read_watcher_->ObservedOverflowed() || read_watcher_->ObservedCount() != 0u));
        for (size_t fi = 0u; fi < n_fw_gw; ++fi) {
            if (fi + 8u < n_fw_gw) {
                const uint32_t pgidx = frame_written_gw_indices_[fi + 8u];
                if (pgidx < n_ssbo_ent) {
                    const auto& pe = ssbo_entries_[pgidx];
                    const char* ptr = reinterpret_cast<const char*>(&pe);
                    __builtin_prefetch(ptr, 1, 1);
                    __builtin_prefetch(ptr + 64, 0, 1);
                    __builtin_prefetch(ptr + 128, 0, 1);
                    if (pe.cached_vidx != UINT32_MAX) {
                        __builtin_prefetch(mem_versions_.Entry(pe.cached_vidx), 1, 1);
                    }
                }
            }
            const uint32_t gidx = frame_written_gw_indices_[fi];
            if (gidx >= n_ssbo_ent) continue;
            auto& e = ssbo_entries_[gidx];
            if (e.last_prep_visit_frame == cur_frame32) continue;
            e.last_prep_visit_frame = cur_frame32;
            if (!e.gpu_written || e.host_va[0] == 0 || e.size < 4u) continue;
            const uint32_t last_gw_f = __atomic_load_n(&e.last_gpu_write_frame, __ATOMIC_RELAXED);
            if (last_gw_f != cur_frame32) continue;
            const bool writer_epoch_changed = cur_tlb_epoch_ != e.cached_meta_epoch;
            const uint32_t cur_map_ep = static_cast<uint32_t>(cur_tlb_epoch_);
            uint32_t vidx = e.cached_vidx;
            GpuMapMeta meta{};
            uint64_t cpu_va = 0ull;
            uint64_t span_contig = 0ull;
            bool noncontig = false;
            if (cur_tlb_epoch_ != 0ull && e.cached_meta_epoch == cur_tlb_epoch_) {
                meta = e.cached_map_meta;
            } else {
                if (query_map_meta_fn_ != nullptr) {
                    (void)query_map_meta_fn_(e.guest_va, &meta, query_map_meta_user_);
                }
                if (cur_tlb_epoch_ != 0ull) {
                    e.cached_map_meta = meta;
                    e.cached_meta_epoch = cur_tlb_epoch_;
                }
            }
            if (cur_tlb_epoch_ != 0ull && e.cached_tlb_epoch == cur_tlb_epoch_) {
                cpu_va = e.cached_cpu_va;
                span_contig = e.cached_contig;
            } else {
                cpu_va = translate_span ? translate_span(e.guest_va, &span_contig, user)
                                        : translate_va(e.guest_va, user);
                if (cur_tlb_epoch_ != 0ull) {
                    e.cached_cpu_va = cpu_va;
                    e.cached_contig = span_contig;
                    e.cached_tlb_epoch = cur_tlb_epoch_;
                }
            }
            auto& writer = e.writer_map;
            if (!cur_tlb_epoch_) {
                writer.bytes = 0u;
            } else if (writer_epoch_changed || writer.bytes != e.size) {
                auto describe = [&](uint32_t bytes) {
                    return DescribeSsboWriter(e.guest_va, bytes, cpu_va, span_contig,
                        [&](uint64_t va, uint64_t* n) {
                            return translate_span ? translate_span(va, n, user) : translate_va(va, user);
                        });
                };
                const auto incoming = describe(e.size);
                // A newer submission must not extend an old slot's ownership
                // to a replacement mapping. Growth by itself is not a remap.
                if (writer_epoch_changed && writer.bytes &&
                    (writer.bytes == e.size ? incoming : describe(writer.bytes)) != writer) {
                    e.writer_slots = 0u;
                }
                writer = incoming;
            }
            e.QueueDeferredMap(fslot);
            if ((cur_frame32 & 31u) == 0u && cpu_va >= 0x100000ull && cpu_va < 0x4000000000ull && e.size > 0u) {
                const uint64_t mark_sz = (span_contig > 0ull && span_contig < e.size) ? span_contig : e.size;
                platform::MarkGuestGpuActiveRange(cpu_va, static_cast<size_t>(mark_sz));
            }
            const bool horizon_gpu_only = (meta.valid && (meta.cpu_perm == 0u || meta.gpu_only_region != 0u));
            bool same_frame_read = false;
            if (__builtin_expect(rw_has_obs, 0)) {
                e.cpu_read_tier |= read_watcher_->GetTierAndRecent(e.guest_va, cur_frame32, 60u, &same_frame_read);
            }
            const bool prev_frame_read = (e.cpu_read_tier & SsboReadWatcher::kTierPrevFrame) != 0u;
            const bool is_dma_copy_rb =
                (e.last_dma_copy_rb_frame != 0u && e.last_dma_copy_rb_frame == cur_frame32);
            if (e.xfb_only && !is_dma_copy_rb &&
                (horizon_gpu_only || (e.size > 65536u && !prev_frame_read && !same_frame_read))) {
                continue;
            }
            const uint32_t rb_df = (e.last_rb_enqueued_frame != 0u && cur_frame32 > e.last_rb_enqueued_frame)
                                       ? (cur_frame32 - e.last_rb_enqueued_frame) : 0u;
            const bool is_every_frame = (rb_df == 1u);
            const bool is_periodic_ring = (rb_df >= 1u && rb_df <= 4u && e.size <= 16384u);
            const bool need_strict_sync =
                e.feedback_osc_locked || (same_frame_read && (!allow_passive_ovl || !is_every_frame));
            // One-shot and first-probe CPU-accessible SSBOs (including large NVN2 pools holding
            // compact GPU->CPU query headers such as BVH compacted sizes) have not yet completed a
            // GPU drain or read-watch probe (gw_drain_count <= 1). Keep them strictly synchronized
            // for their first 2 drains so CPU reads never observe stale zeroes before vkQueueSubmit,
            // and arm SsboReadWatcher on compact GPU-mutated subranges even inside large pools.
            const bool initial_warmup = (e.gw_drain_count <= 1u);
            const bool sporadic_compact =
                (!allow_passive_ovl && (e.gw_drain_count <= 2u || rb_df > 4u)) ||
                (allow_passive_ovl && ((e.gw_drain_count <= 2u && (e.size <= 65536u || e.cpu_read_tier != 0u)) ||
                                       (!steady_rendering_ && rb_df > 30u && e.size <= 65536u) ||
                                       (rb_df > 4u && e.cpu_read_tier != 0u)));
            const bool warmup_probe_write = ShouldWarmupProbeWrite(WarmupProbeState{
                .horizon_gpu_only = horizon_gpu_only,
                .allow_passive_ovl = allow_passive_ovl,
                .use_read_watch = use_read_watch,
                .steady_rendering = steady_rendering_,
                .has_compute_writer = (e.last_gpu_write_cs_idx != UINT32_MAX),
                .feedback_osc_locked = e.feedback_osc_locked,
                .tex_alias_sync = e.tex_alias_sync,
                .is_dma_copy_rb = is_dma_copy_rb,
                .cpu_read_tier = e.cpu_read_tier,
                .gw_drain_count = e.gw_drain_count,
                .size = e.size,
                .rb_df = rb_df,
                .valid_cpu_va = (cpu_va >= 0x100000ull && cpu_va < 0x4000000000ull),
            });
            const bool need_dirty_bounds = (use_read_watch || trace_ssbo);
            const uint32_t g_min_w = need_dirty_bounds ? __atomic_load_n(&e.gpu_dirty_min_off, __ATOMIC_RELAXED) : 0u;
            const uint32_t g_max_w = need_dirty_bounds ? __atomic_load_n(&e.gpu_dirty_max_off, __ATOMIC_RELAXED) : 0u;
            const bool compact_dirty_subrange =
                need_dirty_bounds && (e.gw_drain_count >= 1u && g_min_w < g_max_w && g_max_w <= e.size &&
                                      (g_max_w - g_min_w) <= 524288u);
            const bool watchable_size = (e.size <= 65536u) || compact_dirty_subrange;
            VisibilityClass vis = VisibilityClass::CpuReadCandidate;
            if (horizon_gpu_only) {
                vis = VisibilityClass::GpuOnly;
            } else if (is_dma_copy_rb) {
                vis = VisibilityClass::CpuVisibleStrict;
            } else if (use_read_watch && watchable_size && cpu_va >= 0x100000ull && cpu_va < 0x4000000000ull) {
                if (!allow_passive_ovl || is_every_frame || is_periodic_ring || warmup_probe_write || compact_dirty_subrange) {
                    arm_watch_subrange(e, gidx, cur_frame32, cpu_va, span_contig);
                }
                vis = (need_strict_sync || warmup_probe_write || (!allow_passive_ovl && watch_overflow))
                          ? VisibilityClass::CpuVisibleStrict
                          : VisibilityClass::GpuOnly;
            } else if (need_strict_sync || warmup_probe_write) {
                vis = VisibilityClass::CpuVisibleStrict;
            } else if (e.size > 65536u || allow_passive_ovl) {
                vis = VisibilityClass::GpuOnly;
            }
            VisibilityClass eff_vis = vis;
            if (!trace_ssbo && cur_tlb_epoch_ != 0ull && e.cached_tlb_epoch == cur_tlb_epoch_ &&
                e.cached_meta_epoch == cur_tlb_epoch_ &&
                mem_versions_.MatchesFast(vidx, e.guest_va, e.size, e.host_off[0], e.pool_sz, cur_map_ep)) {
                mem_versions_.SetVisibilityFast(vidx, vis);
                (void)mem_versions_.TouchGpuWriterReaderFast(vidx, cur_rt_frame, 1u, fslot, slot_gen_[fslot], &eff_vis);
            } else {
                noncontig = (cpu_va != 0ull && translate_span != nullptr && span_contig < e.size);
                const uint32_t phys_contig =
                    (noncontig && span_contig > 0ull && span_contig < e.size)
                        ? static_cast<uint32_t>(span_contig)
                        : e.size;
                const BackingKey bkey{cpu_va, cur_map_ep, phys_contig, noncontig};
                vidx = mem_versions_.RegisterOrUpdate(
                    e.guest_va, e.size, bkey, e.host_off[0], e.pool_sz, vis, meta, gidx);
                e.cached_vidx = vidx;
                if (vidx != UINT32_MAX) {
                    mem_versions_.MarkGpuWriter(vidx, cur_rt_frame, 1u);
                    mem_versions_.MarkGpuReader(vidx, fslot, slot_gen_[fslot]);
                    if (const auto* ve = mem_versions_.Entry(vidx)) eff_vis = ve->vis_class;
                } else {
                    ++storage_timing_.untracked_writes;
                }
            }
            if (prof_tex) {
                if (meta.valid && meta.cpu_perm == 0u) ++prof_perm0;
                else ++prof_perm3;
                if (meta.cpu_attr != 0u) ++prof_attr_nz;
                if (meta.svc80_attr != 0u) ++prof_s80_nz;
                if (eff_vis == VisibilityClass::GpuOnly) {
                    ++prof_go;
                } else if (!horizon_gpu_only) {
                    if (warmup_probe_write && initial_warmup) ++prof_ng_init;
                    else if (warmup_probe_write && sporadic_compact) ++prof_ng_spor;
                    else if (vis == VisibilityClass::GpuOnly) ++prof_ng_alias;
                    if (e.size > 65536u || e.UsesLargeShadow()) ++prof_ng_gt64k;
                    if (e.last_gpu_write_cs_idx == UINT32_MAX) ++prof_ng_nocs;
                }
                if (e.feedback_osc_locked) ++prof_rw_osc;
                if (same_frame_read) ++prof_rw_sf;
                else if (prev_frame_read) ++prof_rw_pf;
                else if ((e.cpu_read_tier & SsboReadWatcher::kTierAsyncRing) != 0u) ++prof_rw_ar;
                else if (e.gw_drain_count == 0u && e.size <= 65536u) ++prof_rw_warm;
            }
            e.cpu_no_access = horizon_gpu_only;
            e.last_eff_vis_cpu_visible = (!horizon_gpu_only && eff_vis != VisibilityClass::GpuOnly);
            if (horizon_gpu_only) {
                continue;
            }
            if (e.UsesLargeShadow()) {
                e.EnsureLargeShadowPage(0u, ssbo_pool_.MappedBase() + e.host_off[0]);
            } else if (e.shadow_words.empty()) {
                const uint32_t nw = e.size / 4u;
                e.shadow_words.resize(nw);
                std::memcpy(e.shadow_words.data(), ssbo_pool_.MappedBase() + e.host_off[0], nw * 4u);
                e.gpu_words = e.shadow_words;
                e.shadow_flags.assign(nw, 0u);
            } else if (e.gpu_words.size() != e.shadow_words.size()) {
                e.gpu_words = e.shadow_words;
            }
            if (e.last_rb_enqueued_frame != cur_frame32) {
                e.prev_rb_enqueued_frame = e.last_rb_enqueued_frame;
                e.last_rb_enqueued_frame = cur_frame32;
            }
            if (prev_frame_read) {
                pending_ssbo_has_prev_frame_read_[fslot] = true;
            }
            if (is_dma_copy_rb && !horizon_gpu_only) {
                e.dma_rb_pending_slots |= static_cast<uint8_t>(1u << fslot);
                pending_ssbo_has_dma_rb_[fslot] = true;
            }
            if (eff_vis != VisibilityClass::GpuOnly) {
                pending_ssbo_has_cpu_visible_[fslot] = true;
                if (e.size <= 65536u || need_strict_sync || warmup_probe_write) {
                    if (e.last_gpu_write_cs_idx != UINT32_MAX) {
                        const uint32_t first_cs = (e.first_gpu_write_cs_idx != UINT32_MAX)
                                                      ? e.first_gpu_write_cs_idx
                                                      : e.last_gpu_write_cs_idx;
                        if (first_cs < slot_cpu_rb_first_cs_[fslot]) {
                            slot_cpu_rb_first_cs_[fslot] = first_cs;
                        }
                        if (e.last_gpu_write_cs_idx > slot_cpu_rb_last_cs_[fslot]) {
                            slot_cpu_rb_last_cs_[fslot] = e.last_gpu_write_cs_idx;
                        }
                    } else {
                        if (need_strict_sync || warmup_probe_write) {
                            slot_cpu_rb_first_cs_[fslot] = 0u;
                        }
                        slot_cpu_rb_last_cs_[fslot] = UINT32_MAX;
                    }
                }
            }
            if (trace_ssbo) {
                const bool cpu_dirty = (cpu_va != 0ull && IsCpuDirtyPageRange(cpu_va, e.size));
                const uint8_t flags_b = static_cast<uint8_t>(
                    (e.xfb_only ? 1u : 0u) |
                    (e.UsesLargeShadow() ? 2u : 0u) |
                    (cpu_dirty ? 4u : 0u) |
                    (meta.valid ? 8u : 0u) |
                    (noncontig ? 16u : 0u));
                const uint8_t state_b = static_cast<uint8_t>(
                    (e.prev_rb_enqueued_frame + 1u == cur_frame32 ? 1u : 0u) |
                    (e.last_used_frame < cur_frame32 ? 2u : 0u));
                sync_trace::Record(
                    sync_trace::Kind::SsboAudit, cur_rt_frame, e.guest_va, gidx,
                    static_cast<uint32_t>(slot_gen_[fslot]), fslot,
                    sync_trace::PackSpScope(meta.nvmap_kind, flags_b, state_b, static_cast<uint8_t>(eff_vis)),
                    e.size >> 10u, meta.alloc_flags, meta.map_flags, meta.heap_mask);
                if (e.last_eff_vis_cpu_visible) {
                    const auto* version = mem_versions_.Entry(vidx);
                    const uint8_t reasons = static_cast<uint8_t>(
                        (warmup_probe_write ? 1u : 0u) | (need_strict_sync ? 2u : 0u) |
                        (e.feedback_osc_locked ? 4u : 0u) | (watch_overflow ? 8u : 0u) |
                        (prev_frame_read ? 16u : 0u) | (same_frame_read ? 32u : 0u) |
                        (allow_passive_ovl ? 64u : 0u) | (version && (version->flags & kVerAliased) ? 128u : 0u));
                    sync_trace::Record(
                        sync_trace::Kind::SsboProducer, cur_rt_frame, e.guest_va, gidx,
                        static_cast<uint32_t>(slot_gen_[fslot]), fslot,
                        sync_trace::PackSpScope(static_cast<uint8_t>(vis), flags_b, reasons,
                                                static_cast<uint8_t>(eff_vis)),
                        e.first_gpu_write_cs_idx, e.last_gpu_write_cs_idx, g_min_w, g_max_w);
                }
            }
            // Clear orphaned or expired tex_alias_sync flags (e.g. inherited from an SSBO merge
            // where tex_alias_last_frame / [lo_off, hi_off) were not carried over or are >60 frames old).
            if (e.tex_alias_sync &&
                ((e.tex_alias_last_frame == 0u && e.tex_alias_hi_off <= e.tex_alias_lo_off) ||
                 (e.tex_alias_last_frame != 0u && cur_frame32 > e.tex_alias_last_frame + 60u))) {
                e.tex_alias_sync = false;
                e.tex_alias_lo_off = UINT32_MAX;
                e.tex_alias_hi_off = 0u;
            }
            if (IsLazyGpuOnlyReadbackEligible(HasActiveReadWatcher(), allow_passive_ovl,
                                              capture_reads_ != nullptr,
                                              frame_hot_cfg_.sync_mode, frame_hot_cfg_.readback_preempt,
                                              e, cur_frame32)) {
                __atomic_store_n(&e.gpu_rb_deferred, static_cast<uint8_t>(1u), __ATOMIC_RELAXED);
                if (e.gw_drain_count < 1000u) ++e.gw_drain_count;
                if (prof_tex) {
                    ++prof_lazy_skip;
                    prof_lazy_kb += static_cast<size_t>(e.size) >> 10u;
                }
                continue;
            }
            __atomic_store_n(&e.gpu_rb_deferred, static_cast<uint8_t>(0u), __ATOMIC_RELAXED);
            e.rb_from_deferred = 0u;
            pending_ssbo_readback_[fslot].push_back(gidx);
        }
        // Auto-flush any GPU-only deferred SSBO that has gone dormant (>60 frames since last GPU write)
        // so one-shot / unloaded buffers sync back to Guest RAM well before eviction.
        if (!gpu_written_ssbo_indices_.empty() && (cur_frame32 & 15u) == 0u) {
            for (const uint32_t gidx : gpu_written_ssbo_indices_) {
                if (gidx >= ssbo_entries_.size()) continue;
                auto& e = ssbo_entries_[gidx];
                if (__atomic_load_n(&e.gpu_rb_deferred, __ATOMIC_RELAXED) != 0u &&
                    e.last_gpu_write_frame != 0u &&
                    e.last_gpu_write_frame + 60u < cur_frame32 &&
                    e.last_prep_visit_frame != cur_frame32) {
                    __atomic_store_n(&e.gpu_rb_deferred, static_cast<uint8_t>(0u), __ATOMIC_RELAXED);
                    e.rb_from_deferred = 1u;
                    e.QueueDeferredMap(fslot);
                    pending_ssbo_readback_[fslot].push_back(gidx);
                }
            }
        }
        if (use_read_watch && !allow_passive_ovl) {
            for (uint32_t d = 1u; d <= 4u; ++d) {
                for (const uint32_t gidx : recent_written_gw_ring_[(cur_frame32 - d) & 3u]) {
                    if (gidx >= ssbo_entries_.size()) continue;
                    auto& e = ssbo_entries_[gidx];
                    if (e.last_prep_visit_frame == cur_frame32) continue;
                    e.last_prep_visit_frame = cur_frame32;
                    if (!e.gpu_written || e.xfb_only || e.host_va[0] == 0 || e.size < 4u || e.size > 65536u ||
                        e.cpu_no_access || (e.cpu_read_tier & SsboReadWatcher::kTierSameFrame) != 0u) {
                        continue;
                    }
                    const uint32_t last_gw_f = __atomic_load_n(&e.last_gpu_write_frame, __ATOMIC_RELAXED);
                    if (last_gw_f == cur_frame32 || last_gw_f == 0u || last_gw_f + 4u < cur_frame32) continue;
                    e.cpu_read_tier |= read_watcher_->GetObservedTier(e.guest_va);
                    if ((e.cpu_read_tier & SsboReadWatcher::kTierSameFrame) != 0u) continue;
                    uint64_t r_contig = 0ull;
                    uint64_t r_cpu = 0ull;
                    if (cur_tlb_epoch_ != 0ull && e.cached_tlb_epoch == cur_tlb_epoch_) {
                        r_cpu = e.cached_cpu_va;
                        r_contig = e.cached_contig;
                    } else {
                        r_cpu = translate_span ? translate_span(e.guest_va, &r_contig, user)
                                               : translate_va(e.guest_va, user);
                    }
                    if (r_cpu >= 0x100000ull && r_cpu < 0x4000000000ull) {
                        arm_watch_subrange(e, gidx, last_gw_f, r_cpu, r_contig);
                    }
                }
            }
        }
        // Classify pitch-linear color RTs (pass.rt_linear_mask != 0) via QueryMapMeta + SsboReadWatcher
        // just like GPU-written SSBOs:
        // - GPU-only regions (cpu_perm == 0 / gpu_only_region) never force a whole-slot DMA stall.
        // - Compact CPU-mapped linear RTs (<= 64 KiB, e.g. 64x1 LUT/histogram buffers) are hardware-watched
        //   by SsboReadWatcher across 4 frames: zero same-frame stall unless the guest CPU actually reads
        //   them in-flight (kTierSameFrame) or read-watch is unavailable/overflowed; kTierPrevFrame syncs
        //   prev_slot cleanly at Snapshot. Large linear RTs (> 64 KiB) stay conservatively synchronous.
        {
            auto& cur_lin_ring = recent_lin_rts_[cur_frame32 & 3u];
            cur_lin_ring.clear();
            auto arm_lin_rt_watch = [&](uint64_t rt_va, uint32_t rt_bytes, uint32_t wf) {
                uint32_t off = 0u;
                while (off < rt_bytes) {
                    uint64_t seg_c = 0ull;
                    const uint64_t seg_cpu = translate_span
                                                 ? translate_span(rt_va + off, &seg_c, user)
                                                 : translate_va(rt_va + off, user);
                    if (!translate_span) seg_c = 0x1000ull - ((rt_va + off) & 0xFFFull);
                    const uint32_t rem = rt_bytes - off;
                    const uint32_t take = (seg_c > 0ull && seg_c < rem) ? static_cast<uint32_t>(seg_c) : rem;
                    if (seg_cpu >= 0x100000ull && seg_cpu < 0x4000000000ull && take > 0u) {
                        if (watched_ssbo_scratch_.size() < SsboReadWatcher::kMaxWatched) {
                            watched_ssbo_scratch_.push_back(
                                {seg_cpu, seg_cpu + take, rt_va, UINT32_MAX, wf, off, 0u});
                        } else {
                            watch_overflow = true;
                            slot_has_gw_dma_rb_[fslot] = true;
                        }
                    }
                    off += (take > 0u) ? take : 0x1000u;
                }
            };
            for (const auto& p : passes) {
                if (p.rt_linear_mask == 0u || p.rt_count == 0u) continue;
                const uint32_t rc = std::min<uint32_t>(p.rt_count, 8u);
                for (uint32_t r = 0u; r < rc; ++r) {
                    if (((p.rt_linear_mask >> r) & 1u) == 0u) continue;
                    const uint64_t rt_va = (r == 0u && p.rt_vas[0] == 0ull) ? p.rt_va : p.rt_vas[r];
                    if (rt_va < 0x100000ull) continue;
                    GpuMapMeta lmeta{};
                    if (query_map_meta_fn_ != nullptr &&
                        query_map_meta_fn_(rt_va, &lmeta, query_map_meta_user_) &&
                        lmeta.valid && (lmeta.cpu_perm == 0u || lmeta.gpu_only_region != 0u)) {
                        continue;
                    }
                    const VkFormat rfmt = ResolvePassRtFormat(p, r, false);
                    const uint32_t bpp = VkFormatTexelBpp(rfmt);
                    const uint32_t row_b = (p.width > 0u && bpp > 0u) ? (p.width * bpp) : 64u;
                    const uint32_t eff_p = (p.rt_linear_pitch >= row_b &&
                                            (r == 0u || p.rt_fmts[r] == p.rt_fmts[0]))
                                               ? static_cast<uint32_t>(p.rt_linear_pitch)
                                               : row_b;
                    const uint64_t rt_bytes = static_cast<uint64_t>(eff_p) * std::max<uint32_t>(p.height, 1u);
                    if (!use_read_watch) {
                        if (!allow_passive_ovl) {
                            slot_has_gw_dma_rb_[fslot] = true;
                        }
                        continue;
                    }
                    if (rt_bytes == 0ull || rt_bytes > 65536ull) {
                        slot_has_gw_dma_rb_[fslot] = true;
                        continue;
                    }
                    bool sf_recent = false;
                    const uint8_t tier = read_watcher_->GetTierAndRecent(rt_va, cur_frame32, 60u, &sf_recent);
                    if (sf_recent) {
                        slot_has_gw_dma_rb_[fslot] = true;
                    } else if ((tier & SsboReadWatcher::kTierPrevFrame) != 0u) {
                        pending_ssbo_has_prev_frame_read_[fslot] = true;
                    }
                    const uint32_t bytes32 = static_cast<uint32_t>(rt_bytes);
                    bool dup = false;
                    for (auto& existing : cur_lin_ring) {
                        if (existing.rt_va == rt_va) {
                            if (bytes32 > existing.bytes) existing.bytes = bytes32;
                            dup = true;
                            break;
                        }
                    }
                    if (!dup && cur_lin_ring.size() < 64u) {
                        cur_lin_ring.push_back({rt_va, bytes32, cur_frame32});
                    }
                }
            }
            if (use_read_watch) {
                for (const auto& lr : cur_lin_ring) {
                    arm_lin_rt_watch(lr.rt_va, lr.bytes, lr.write_frame);
                }
                for (uint32_t back = 1u; back <= 3u; ++back) {
                    const auto& prev_ring = recent_lin_rts_[(cur_frame32 - back) & 3u];
                    for (const auto& lr : prev_ring) {
                        if (lr.write_frame == 0u || lr.write_frame == cur_frame32 ||
                            lr.write_frame + 4u < cur_frame32) {
                            continue;
                        }
                        bool rewritten = false;
                        for (const auto& cur_lr : cur_lin_ring) {
                            if (cur_lr.rt_va == lr.rt_va) { rewritten = true; break; }
                        }
                        if (!rewritten) {
                            arm_lin_rt_watch(lr.rt_va, lr.bytes, lr.write_frame);
                        }
                    }
                }
            }
        }
        // Read-watched occlusion queries: mirror recent_lin_rts_ so non-same-frame-CPU-read
        // occlusion queries unlock full CPU/GPU overlap without regressing same-frame foliage culling.
        slot_has_same_frame_occ_[fslot] = false;
        slot_has_prev_frame_occ_[fslot] = false;
        {
            auto& cur_occ_ring = recent_occ_vas_[cur_frame32 & 3u];
            cur_occ_ring.clear();
            auto arm_occ_watch = [&](uint64_t gva, uint32_t wframe) {
                uint64_t contig = 0ull;
                const uint64_t cva = translate_span
                                         ? translate_span(gva, &contig, user)
                                         : (contig = 0x1000ull - (gva & 0xFFFull), translate_va(gva, user));
                if (cva < 0x100000ull || cva >= 0x4000000000ull || contig == 0ull) return;
                const uint64_t take = (contig < 16ull) ? contig : 16ull;
                if (watched_ssbo_scratch_.size() < SsboReadWatcher::kMaxWatched) {
                    watched_ssbo_scratch_.push_back({cva, cva + take, gva, UINT32_MAX, wframe, 0u, 0u});
                } else {
                    watch_overflow = true;
                    slot_has_same_frame_occ_[fslot] = true;
                }
            };
            if (occ_queries != nullptr && !occ_queries->empty()) {
                if (!use_read_watch) {
                    if (allow_passive_ovl) {
                        slot_has_prev_frame_occ_[fslot] = true;
                    } else {
                        slot_has_same_frame_occ_[fslot] = true;
                    }
                } else {
                    for (const auto& oq : *occ_queries) {
                        const uint64_t ova = oq.guest_va;
                        if (ova < 0x100000ull) continue;
                        bool sf_recent = false;
                        const uint8_t tier = read_watcher_->GetTierAndRecent(ova, cur_frame32, 60u, &sf_recent);
                        bool was_warmed = false;
                        const uint64_t opage = ova & ~0xFFFull;
                        for (uint32_t back = 1u; back <= 3u && !was_warmed; ++back) {
                            const auto& pr = recent_occ_vas_[(cur_frame32 - back) & 3u];
                            for (const auto& prev_o : pr) {
                                if (prev_o.write_frame != 0u && prev_o.write_frame != cur_frame32 &&
                                    prev_o.write_frame + 4u >= cur_frame32 &&
                                    (prev_o.query_va == ova || (prev_o.query_va & ~0xFFFull) == opage)) {
                                    was_warmed = true;
                                    break;
                                }
                            }
                        }
                        if (sf_recent || !was_warmed) {
                            slot_has_same_frame_occ_[fslot] = true;
                        } else if ((tier & SsboReadWatcher::kTierPrevFrame) != 0u) {
                            slot_has_prev_frame_occ_[fslot] = true;
                        }
                        bool dup = false;
                        for (const auto& ex : cur_occ_ring) {
                            if (ex.query_va == ova) { dup = true; break; }
                        }
                        if (!dup && cur_occ_ring.size() < 64u) {
                            cur_occ_ring.push_back({ova, cur_frame32});
                        }
                    }
                    for (const auto& ow : cur_occ_ring) {
                        arm_occ_watch(ow.query_va, ow.write_frame);
                    }
                }
            }
            if (use_read_watch) {
                for (uint32_t back = 1u; back <= 3u; ++back) {
                    const auto& pr = recent_occ_vas_[(cur_frame32 - back) & 3u];
                    for (const auto& ow : pr) {
                        if (ow.write_frame == 0u || ow.write_frame == cur_frame32 ||
                            ow.write_frame + 4u < cur_frame32) {
                            continue;
                        }
                        bool rewritten = false;
                        for (const auto& cur_o : cur_occ_ring) {
                            if (cur_o.query_va == ow.query_va) { rewritten = true; break; }
                        }
                        if (!rewritten) {
                            arm_occ_watch(ow.query_va, ow.write_frame);
                        }
                    }
                }
            }
        }
        if (read_watcher_ != nullptr) {
            read_watcher_->Publish(watched_ssbo_scratch_.data(), watched_ssbo_scratch_.size(),
                                   watch_overflow, cur_frame32);
            prof_rw_watch = watched_ssbo_scratch_.size();
        }
        storage_timing_.versions_ns = TexProfNowNs() - versions_begin;
        storage_timing_.version_writes = pending_ssbo_readback_[fslot].size();
        if (prof_tex) t_prep_real_end = TexProfNowNs();
        if (prof_tex && translate_span) {
            std::vector<uint64_t> pages;
            size_t total = 0, partial = 0, inactive = 0, repeated = 0;
            for (const auto idx : pending_ssbo_readback_[fslot]) {
                const auto& e = ssbo_entries_[idx];
                auto include = [&](uint32_t offset, uint32_t bytes) {
                    uint64_t span = 0;
                    const auto va = translate_span(e.guest_va + offset, &span, user);
                    if (!va || span < bytes) ++partial;
                    if (!va || !bytes) return;
                    total += bytes;
                    for (uint64_t p = va >> 14; p <= ((va + bytes - 1) >> 14); ++p) pages.push_back(p);
                };
                if (e.UsesLargeShadow()) {
                    if (e.large_shadow) {
                        for (const auto& pg : e.large_shadow->pages) {
                            if (pg) include(pg->page_idx << kLargeSsboPageShift, pg->word_count * 4u);
                        }
                    }
                } else include(0, e.size);
                if (e.last_used_frame < cur_frame32) ++inactive;
                if (e.prev_rb_enqueued_frame + 1u == cur_frame32) ++repeated;
            }
            std::sort(pages.begin(), pages.end());
            pages.erase(std::unique(pages.begin(), pages.end()), pages.end());
            size_t runs = 0, dirty = 0, units = 0, uruns = 0, udirty = 0;
            uint64_t prev = UINT64_MAX;
            for (const uint64_t p : pages) {
                if (p != prev + 1u) ++runs;
                if (IsCpuDirtyPageRange(p << 14, 16384)) ++dirty;
                if ((p >> 2) != (prev >> 2)) {
                    ++units;
                    if ((p >> 2) != (prev >> 2) + 1u) ++uruns;
                    if (IsCpuDirtyPageRange((p >> 2) << 16, 65536)) ++udirty;
                }
                prev = p;
            }
            platform::Log("PROF_LIVE_WRITES: buffers=%zu kb=%zu discontinuous=%zu inactive=%zu repeated=%zu "
                          "pages=%zu runs=%zu cpu=%zu units=%zu runs=%zu cpu=%zu aliases=%zu "
                          "meta=(perm0=%zu perm3=%zu attr=%zu s80=%zu go=%zu) rw=(sf=%zu pf=%zu ar=%zu warm=%zu watch=%zu ovf=%d osc=%zu ovl=%d ema=%.1f) "
                          "ng=(init=%zu spor=%zu alias=%zu gt64k=%zu nocs=%zu cut_cs=%u) lazy=(%zu/%zuKB)",
                          pending_ssbo_readback_[fslot].size(), total >> 10, partial, inactive, repeated,
                          pages.size(), runs, dirty, units, uruns, udirty, frame_hw_aliases_.size(),
                          prof_perm0, prof_perm3, prof_attr_nz, prof_s80_nz, prof_go,
                          prof_rw_sf, prof_rw_pf, prof_rw_ar, prof_rw_warm, prof_rw_watch,
                          (read_watcher_ != nullptr && read_watcher_->Overflowed()) ? 1 : 0,
                          prof_rw_osc, allow_passive_ovl ? 1 : 0, ema_cpu_prod_ms_,
                          prof_ng_init, prof_ng_spor, prof_ng_alias, prof_ng_gt64k, prof_ng_nocs,
                          slot_cpu_rb_last_cs_[fslot], prof_lazy_skip, prof_lazy_kb);
        }
    }
    // Clear promoted dirty pages (CAS 2 -> 0) BEFORE waking Guest CPU so concurrent Frame F+1 writes stay 1.
    FinishDirtyPageSnapshot();

    // All per-frame guest RAM reads and pending_ssbo_readback_[fslot] classification (needed by
    // PublishFrameSemaphores) are complete — wake PresentClientBuffer BEFORE vkQueueSubmit(upload_cb_).
    const uint64_t t_snap = TexProfNowNs();
    if (on_guest_snap_done != nullptr) {
        on_guest_snap_done(user);
    }
    const uint64_t t_after_wake = prof_tex ? TexProfNowNs() : 0ull;
    resolve_timing_ = {const_join_ns, t_tex_comp - t_tex_cbuf, t_tex_par - t_tex_psync,
                       t_tex_ser - t_tex_par, t_reloc - t_tex_ser, TexProfNowNs() - t_snap, moved,
                       serial_draws, view_draws, view_requests, view_fallbacks, upload_compile_ns};
    storage_timing_.persistent = gpu_written_ssbo_indices_.size();
    storage_timing_.active = gpu_written_ranges_.size();
    // ScrubRetiredDirtyRingTable() is deferred to right after vkQueueSubmit in RenderFrameParallel
    // (with a safety-net call in SetCurrentDirtyTableIndex for flush/empty frames) so it never
    // sits on the critical path before GPU submission.
    // Complete Frame F-1 (prev_s) and drain its completed GPU->CPU SSBO/query readbacks
    // STRICTLY AFTER waking Guest CPU and STRICTLY BEFORE CommitStagedSsboDeltas() and
    // RenderFrameParallel submits cur_slot_ so single-buffered ssbo_pool_ is 100% GPU-quiescent
    // and e.gpu_words still holds prev_s's exact pre-GPU baseline (zero torn readbacks!).
    // When prev_s is still executing on GPU (!PollSlotFence), defer the wait+drain until
    // RenderFrameParallel finishes Stage 2 secondary+primary CB recording (right before
    // ssbo_pool_.FlushAll() & vkQueueSubmit) so Stage 2 recording overlaps 100% with Frame F-1's GPU tail!
    const uint32_t prev_s = cur_slot_ ^ 1u;
    const bool need_prev_drain =
        HasStagedSsboDeltas() || HasPendingSsboReadbacks(prev_s) || HasPendingOccQueries(prev_s);
    bool early_overlap_opened = false;
    // With 3-slice demand-sparse ubo_ring_, next_ubo_slot = (cur_ubo_slot_ + 1) % 3 is
    // strictly disjoint from both prev_s (Frame N-1 on GPU) and cur_slot_ (Frame N resolving),
    // allowing Stage 1 (c12) to start parsing Frame N+1 immediately before prev_s's host drain.
    if (on_post_drain_ready != nullptr && kUboSlots >= 3u) {
        on_post_drain_ready(user);
        early_overlap_opened = true;
    }
    // The parser can now use the next slot. Only the renderer accesses these
    // host descriptors and the already snapshotted transfer batches.
    const uint64_t t_post_begin = prof_tex ? TexProfNowNs() : 0;
    if (moved && !early_bindings) relocate_bindings();
    if (!g_bt_scratch.deferred_fills.empty()) {
        if (n == 0u) {
            ptr_list_fills_.clear();
            ptr_list_copy_regions_.clear();
        }
        const uint32_t base_reg = static_cast<uint32_t>(ptr_list_copy_regions_.size());
        ptr_list_copy_regions_.insert(ptr_list_copy_regions_.end(),
                                      g_bt_scratch.deferred_regions.begin(),
                                      g_bt_scratch.deferred_regions.end());
        for (const auto& bf : g_bt_scratch.deferred_fills) {
            ptr_list_fills_.push_back(
                PtrListFillBatch{bf.pass_index, bf.before_cs_index, bf.first_region + base_reg,
                                 bf.region_count, bf.src_in_ssbo});
        }
        std::stable_sort(ptr_list_fills_.begin(), ptr_list_fills_.end(),
                         [](const PtrListFillBatch& a, const PtrListFillBatch& b) {
                             if (a.pass_index != b.pass_index) return a.pass_index < b.pass_index;
                             return a.before_cs_index < b.before_cs_index;
                         });
    }

    const uint64_t t_post_end = prof_tex ? TexProfNowNs() : 0;
    bool prev_s_done = false;
    if (PollSlotFence(prev_s)) {
        if (on_post_snap_drain != nullptr) {
            on_post_snap_drain(user);
        }
        ReclaimCompletedSlotMemory(prev_s);
        if (HasStagedSsboDeltas()) {
            CommitStagedSsboDeltas();
        }
        prev_s_done = true;
    } else if (need_prev_drain) {
        deferred_prev_drain_slot_ = prev_s;
        deferred_prev_drain_cb_ = on_post_snap_drain;
        deferred_prev_drain_user_ = user;
        deferred_prev_fence_wait_ns_ = 0ull;
    }
    if (!early_overlap_opened && on_post_drain_ready != nullptr && prev_s_done && PollSlotFence(prev_s)) {
        on_post_drain_ready(user);
        early_overlap_opened = true;
    }
    // Run pure-host GW->VB / GW->IB serial aliasing & Maxwell3D Quads/QuadStrip triangulation
    // AFTER waking Guest CPU (reads only host draw_res, gpu_written_ranges_, vtx_ring_, ssbo_pool_).
    const uint64_t t_after_drain = prof_tex ? TexProfNowNs() : 0ull;
    const bool gw_vb_skipped =
        (gw_vb_skipped_this_frame_.exchange(0u, std::memory_order_relaxed) != 0u && fastmem_base != nullptr);
    bool ran_post_alias = false;
    std::vector<uint32_t> skipped_miss_draws[kMaxWorkers];
    if (need_serial_vb_ib_alias && !gpu_written_ranges_.empty()) {
        ran_post_alias = true;
        struct PostAliasCtx {
            ParallelRecorder* self;
            const DrawPacket* draws;
            DrawResources* draw_res;
            uint64_t ssbo_base;
            uint64_t min_g;
            uint64_t max_e;
            uint32_t cur_frame32;
            bool gw_bloom_all;
            bool track_skipped_miss;
            std::vector<uint32_t>* skipped_miss;
            uint32_t vb_hits[kMaxWorkers]{};
            uint32_t ib_hits[kMaxWorkers]{};
        } pactx{this, draws.data(), draw_res.data(), ssbo_pool_.GpuBase(),
                gpu_written_min_g_, gpu_written_max_e_, cur_frame32, gpu_written_bloom_all_,
                gw_vb_skipped, skipped_miss_draws};
        auto alias_range = [](uint32_t begin, uint32_t end, uint32_t wid, void* u) {
            auto* pc = static_cast<PostAliasCtx*>(u);
            auto* self = pc->self;
            const uint32_t widx = wid & 3u;
            const uint64_t ssbo_base = pc->ssbo_base;
            const uint64_t min_g = pc->min_g;
            const uint64_t max_e = pc->max_e;
            const uint32_t cf32 = pc->cur_frame32;
            const bool gw_bloom_all = pc->gw_bloom_all;
            const bool track_skipped = pc->track_skipped_miss;
            auto& my_skipped = pc->skipped_miss[widx];
            const GpuSsboRange* gw_hit_cache[64]{};
            struct GwMissEntry { uint64_t gva = 0ull; uint32_t need = 0u; uint32_t pad = 0u; };
            GwMissEntry gw_miss_cache[64]{};
            auto find_ssbo_off_post = [&](uint64_t gva, uint32_t need_bytes, uint64_t* out_off,
                                          uint32_t reader_draw_idx, bool skip_xfb = false,
                                          bool require_written_now = false) -> bool {
                const auto range_valid = [&](const GpuSsboRange* r) -> bool {
                    if (r->hva < ssbo_base) return false;
                    if (r->xfb_only) {
                        if (skip_xfb) return false;
                        return self->IsActiveXfbRangeCovered(gva, need_bytes, reader_draw_idx);
                    }
                    if (require_written_now) {
                        if (!self->IsSsboWrittenAtOrBeforePass(r->entry_idx, cf32,
                                                               pc->draws[reader_draw_idx].pass_index)) {
                            return false;
                        }
                    }
                    return true;
                };
                const uint32_t h_idx = static_cast<uint32_t>(((gva >> 16) ^ (gva >> 28)) & 63u);
                const GpuSsboRange*& cslot = gw_hit_cache[h_idx];
                if (cslot != nullptr && gva >= cslot->gva && gva + need_bytes <= cslot->end) {
                    if (range_valid(cslot)) {
                        *out_off = (cslot->hva - ssbo_base) + (gva - cslot->gva);
                        return true;
                    }
                    return false;
                }
                const uint32_t m_idx = static_cast<uint32_t>(((gva >> 4) ^ (gva >> 18)) & 63u);
                GwMissEntry& mslot = gw_miss_cache[m_idx];
                if (mslot.gva == gva && mslot.need == need_bytes) {
                    return false;
                }
                if (const auto* r = self->FindCoveringGpuWrittenRange(gva, need_bytes)) {
                    cslot = r;
                    if (range_valid(r)) {
                        if (r->entry_idx < self->ssbo_entries_.size()) {
                            self->ssbo_entries_[r->entry_idx].TouchFromWorker(cf32);
                        }
                        *out_off = (r->hva - ssbo_base) + (gva - r->gva);
                        return true;
                    }
                } else {
                    mslot = {gva, need_bytes, 0u};
                }
                return false;
            };
            uint32_t loc_vb = 0u;
            uint32_t loc_ib = 0u;
            for (uint32_t di = begin; di < end; ++di) {
                const auto& d = pc->draws[di];
                auto& dr = pc->draw_res[di];
                bool draw_missed_skipped = false;
                if (dr.indexed && dr.indirect_gpu_va == 0 && dr.ib_gpu_va != 0 &&
                    dr.ib_format != kIbWidenedFromU8) {
                    const uint32_t isz = (dr.ib_format == 2u) ? 4u : ((dr.ib_format == 0u) ? 1u : 2u);
                    const uint64_t ib_va = dr.ib_gpu_va + static_cast<uint64_t>(dr.ib_first) * isz;
                    const uint64_t ib_need64 = (d.vertex_count > 0u)
                                                   ? (static_cast<uint64_t>(d.vertex_count) * isz)
                                                   : 4ull;
                    const uint32_t ib_need = static_cast<uint32_t>(ib_need64 > 0xFFFFFFFFull ? 0xFFFFFFFFull : (ib_need64 < 4ull ? 4ull : ib_need64));
                    if (ib_va >= min_g && ib_va < max_e &&
                        (gw_bloom_all || GwBloomMayContain(self->gpu_written_bloom_, ib_va & ~0xFFFFull))) {
                        uint64_t ib_off = 0;
                        const bool ib_has_snap = (dr.vb_snap != nullptr && dr.vb_snap->ib_snap != 0u);
                        if (find_ssbo_off_post(ib_va, ib_need, &ib_off, di, /*skip_xfb=*/true, ib_has_snap)) {
                            dr.host_ib_off = ib_off;
                            dr.ib_in_ssbo = true;
                            ++loc_ib;
                        }
                    }
                }
                const auto& st_vb = dr.State();
                uint32_t vm = dr.vb_valid_mask;
                while (vm != 0u) {
                    const uint32_t s = static_cast<uint32_t>(__builtin_ctz(vm));
                    vm &= vm - 1u;
                    const bool is_inst = ((st_vb.vb_instanced_mask & (1u << s)) != 0u);
                    const uint32_t stride = st_vb.vb_stride[s];
                    const uint64_t vb_bias_b =
                        (!is_inst && dr.vb_vertex_bias > 0)
                            ? (static_cast<uint64_t>(dr.vb_vertex_bias) * stride)
                            : 0ull;
                    const uint64_t vgva = dr.vb_gpu_va[s] + vb_bias_b;
                    if (vgva < min_g || vgva >= max_e ||
                        (!gw_bloom_all && !GwBloomMayContain(self->gpu_written_bloom_, vgva & ~0xFFFFull))) {
                        if (track_skipped && !draw_missed_skipped && dr.host_vb_off[s] == UINT64_MAX) {
                            draw_missed_skipped = true;
                            my_skipped.push_back(di);
                        }
                        continue;
                    }
                    uint64_t tight_need = 4ull;
                    if (stride == 0u) {
                        tight_need = tegra::ZeroStrideStreamBytes(st_vb.vtx_attrib_regs, s, kMaxVtxAttribs);
                    } else if (is_inst) {
                        const uint32_t div = st_vb.vb_divisor[s];
                        uint64_t ic = static_cast<uint64_t>(d.first_instance) + d.instance_count;
                        if (div == 0u) ic = 1ull;
                        else if (div > 1u) ic = (ic + div - 1ull) / div;
                        tight_need = (ic > 0ull ? ic : 1ull) * stride;
                    } else if (!dr.indexed && d.vertex_count > 0u) {
                        const uint64_t end_v = static_cast<uint64_t>(d.first_vertex) + d.vertex_count;
                        const uint64_t bias_v = (dr.vb_vertex_bias > 0) ? static_cast<uint64_t>(dr.vb_vertex_bias) : 0ull;
                        tight_need = (end_v > bias_v ? (end_v - bias_v) : 1ull) * stride;
                    } else {
                        tight_need = stride;
                    }
                    if (tight_need < 4ull) tight_need = 4ull;
                    uint64_t vb_need = tight_need;
                    bool used_limit = false;
                    if (stride != 0u && dr.has_vb_limits && dr.vb_limit_bytes[s] > vb_bias_b) {
                        vb_need = static_cast<uint64_t>(dr.vb_limit_bytes[s]) - vb_bias_b;
                        if (vb_need < 4ull) vb_need = 4ull;
                        used_limit = true;
                    }
                    const uint32_t vb_need32 = static_cast<uint32_t>(vb_need > 0xFFFFFFFFull ? 0xFFFFFFFFull : vb_need);
                    uint32_t matched_need32 = vb_need32;
                    const bool vb_has_snap =
                        (dr.vb_snap != nullptr && (dr.vb_snap->vb_mask & (1u << s)) != 0u);
                    uint64_t vb_off = 0;
                    bool hit = find_ssbo_off_post(vgva, vb_need32, &vb_off, di, false, vb_has_snap);
                    if (!hit && used_limit) {
                        bool retry_exact = (stride == 0u) || is_inst || (!dr.indexed && d.vertex_count > 0u);
                        uint64_t retry_need = tight_need;
                        if (dr.indexed && !is_inst && stride > 0u) {
                            retry_need = self->ComputeIndexedVbBytes(d, dr, st_vb, stride, vb_bias_b, &retry_exact);
                            if (retry_need < 4ull) retry_need = 4ull;
                        }
                        if (retry_exact && retry_need < vb_need) {
                            matched_need32 = static_cast<uint32_t>(
                                retry_need > 0xFFFFFFFFull ? 0xFFFFFFFFull : retry_need);
                            hit = find_ssbo_off_post(vgva, matched_need32, &vb_off, di, false, vb_has_snap);
                        }
                    }
                    if (hit) {
                        bool span_ok = true;
                        if (dr.indexed && !is_inst && stride > 0u && (!used_limit || matched_need32 < vb_need32)) {
                            const uint64_t exact_need = self->ComputeIndexedVbBytes(d, dr, st_vb, stride, vb_bias_b);
                            if (exact_need > matched_need32) {
                                const uint32_t exact32 = static_cast<uint32_t>(
                                    exact_need > 0xFFFFFFFFull ? 0xFFFFFFFFull : exact_need);
                                span_ok = find_ssbo_off_post(vgva, exact32, &vb_off, di, false, vb_has_snap);
                            }
                        }
                        if (span_ok) {
                            dr.host_vb_off[s] = vb_off;
                            dr.vb_in_ssbo_mask |= static_cast<uint16_t>(1u << s);
                            ++loc_vb;
                        } else if (track_skipped && !draw_missed_skipped && dr.host_vb_off[s] == UINT64_MAX) {
                            draw_missed_skipped = true;
                            my_skipped.push_back(di);
                        }
                    } else if (track_skipped && !draw_missed_skipped && dr.host_vb_off[s] == UINT64_MAX) {
                        draw_missed_skipped = true;
                        my_skipped.push_back(di);
                    }
                }
            }
            pc->vb_hits[widx] += loc_vb;
            pc->ib_hits[widx] += loc_ib;
        };
        if (n >= 512u) {
            RunParallelExact(static_cast<uint32_t>(n), kMaxWorkers, alias_range, &pactx);
        } else {
            alias_range(0u, static_cast<uint32_t>(n), 0u, &pactx);
        }
        uint32_t vb_ssbo_hits = 0u;
        uint32_t ib_ssbo_hits = 0u;
        for (uint32_t wi = 0u; wi < kMaxWorkers; ++wi) {
            vb_ssbo_hits += pactx.vb_hits[wi];
            ib_ssbo_hits += pactx.ib_hits[wi];
        }
        static uint32_t s_vb_ssbo_logs = 0u;
        if ((vb_ssbo_hits > 0u || ib_ssbo_hits > 0u) && s_vb_ssbo_logs < 8u) {
            ++s_vb_ssbo_logs;
            platform::Log("gpu_rec: aliased GPU-written vb_ssbo=%u ib_ssbo=%u (gw_ranges=%zu)",
                          vb_ssbo_hits, ib_ssbo_hits, gpu_written_ranges_.size());
        }
    }
    // The serial alias check above still needs first_gpu_write_pass. Rotate
    // the host lists only after its workers have joined. Mapping versions,
    // pending readbacks and read watches were published before guest wake.
    recent_written_gw_ring_[cur_frame32 & 3u].clear();
    recent_written_gw_ring_[cur_frame32 & 3u].swap(frame_written_gw_indices_);
    AdvanceGwWrittenListEpoch();

    // Safety net: if PrepareVertices skipped uploading a VB expecting an active GPU-written
    // SSBO alias, upload it on the spot whenever aliasing did not claim that stream.
    if (gw_vb_skipped) {
#ifndef MARIACHII_PUBLIC_BUILD
        uint32_t fb_uploads = 0u;
#endif
        auto repair_skipped_draw = [&](size_t di) {
            const auto& d = draws[di];
            if (d.pipeline_id == 0u) return;
            auto& dr = draw_res[di];
            uint32_t miss_m = static_cast<uint32_t>(dr.vb_valid_mask & ~dr.vb_in_ssbo_mask);
            if (miss_m == 0u) return;
            const auto& st_fb = dr.State();
            while (miss_m != 0u) {
                const uint32_t s = static_cast<uint32_t>(__builtin_ctz(miss_m));
                miss_m &= miss_m - 1u;
                if (dr.host_vb_off[s] != UINT64_MAX) continue;
                const bool is_inst = ((st_fb.vb_instanced_mask & (1u << s)) != 0u);
                const uint32_t stride = st_fb.vb_stride[s];
                const uint64_t bias_elems = (!is_inst && dr.vb_vertex_bias > 0) ? static_cast<uint64_t>(dr.vb_vertex_bias) : 0ull;
                const uint64_t vgva = dr.vb_gpu_va[s] + bias_elems * stride;
                if (vgva < 0x100000ull) continue;
                const uint32_t vblim = dr.has_vb_limits ? dr.vb_limit_bytes[s] : 0u;
                const uint64_t zero_b = (stride == 0u)
                                            ? tegra::ZeroStrideStreamBytes(st_fb.vtx_attrib_regs, s, kMaxVtxAttribs)
                                            : 0ull;
                const uint64_t mv = static_cast<uint64_t>(d.first_vertex) + d.vertex_count;
                uint64_t vbytes = ComputeStreamUploadBytes(
                    stride, is_inst, st_fb.vb_divisor[s],
                    d.first_instance, d.instance_count, mv, bias_elems,
                    d.vertex_count, dr.indirect_gpu_va != 0ull, vblim, zero_b);
                if (vbytes == 0ull) continue;
                if (vbytes > 33554432ull) vbytes = 33554432ull;
                void* dst_p = nullptr;
                uint64_t hva = 0ull;
                if (!vtx_ring_.Allocate(static_cast<size_t>(vbytes), (vbytes >= 4096u) ? 64u : 16u, &dst_p, &hva)) {
                    dr.host_vb_off[s] = UINT64_MAX - 1ull;
                    continue;
                }
                ReadGuestBytesSpanZeroGaps(
                    fastmem_base, vgva, dst_p, static_cast<size_t>(vbytes),
                    [&](uint64_t g, uint64_t* cg) {
                        if (translate_span) return translate_span(g, cg, user);
                        if (cg) *cg = 0x1000ull - (g & 0xFFFull);
                        return translate_va(g, user);
                    });
                const uint64_t off = hva - vtx_ring_.GpuBase();
                vtx_ring_.FlushCpuRange(static_cast<size_t>(off), static_cast<size_t>(vbytes));
                dr.host_vb_off[s] = off;
#ifndef MARIACHII_PUBLIC_BUILD
                ++fb_uploads;
#endif
            }
        };
        if (ran_post_alias) {
            for (uint32_t wi = 0u; wi < kMaxWorkers; ++wi) {
                for (const uint32_t di : skipped_miss_draws[wi]) repair_skipped_draw(di);
            }
        } else {
            for (size_t di = 0; di < n; ++di) repair_skipped_draw(di);
        }
#ifndef MARIACHII_PUBLIC_BUILD
        static uint32_t s_gw_vb_fb_logs = 0u;
        if (fb_uploads > 0u && s_gw_vb_fb_logs < 8u) {
            ++s_gw_vb_fb_logs;
            platform::Log("gpu_rec: GW-VB skip safety-net uploaded %u streams to vtx_ring", fb_uploads);
        }
#endif
    }
    const uint64_t t_bda_begin = prof_tex ? TexProfNowNs() : 0;
    // Build a single frame-level BDA span table for any graphics/mesh draw whose VS/FS/Mesh
    // lowered arbitrary 64-bit GVA memory ops via TryEmitBdaSpanTableAccess.
    if (frame_has_gfx_bda_span_table_.load(std::memory_order_relaxed) != 0u) {
        const bool rebuild = bda_gw_base_dirty_ || bda_gw_base_pool_ep_ != ssbo_pool_epoch_ ||
                             bda_gw_base_count_ != gpu_written_ssbo_indices_.size();
        if (rebuild) {
            auto& gw_raw = bda_raw_spans_;
            gw_raw.clear();
            if (gw_raw.capacity() < gpu_written_ssbo_indices_.size()) {
                gw_raw.reserve(gpu_written_ssbo_indices_.size());
            }
            for (uint32_t idx : gpu_written_ssbo_indices_) {
                if (idx >= ssbo_entries_.size()) continue;
                const auto& e = ssbo_entries_[idx];
                if (!e.gpu_written || e.xfb_only || e.host_va[0] == 0ull || e.size == 0u) continue;
                const uint64_t gva = e.guest_va & 0xFFFFFFFFFFull;
                if (gva < 0x100000ull) continue;
                const uint64_t gend = gva + static_cast<uint64_t>(e.size);
                if (gend <= gva) continue;
                gw_raw.push_back({gva, gend, e.host_va[0], 2u});
            }
            resolve_internal::MergePriorityBdaSpans(gw_raw, SIZE_MAX, bda_gw_base_spans_, bda_merge_scratch_);
            bda_gw_base_dirty_ = false;
            bda_gw_base_pool_ep_ = ssbo_pool_epoch_;
            bda_gw_base_gen_ = gpu_written_ranges_gen_;
            bda_gw_base_count_ = gpu_written_ssbo_indices_.size();
        }
        const uint64_t t_bda_base = prof_tex ? TexProfNowNs() : 0;
        if (!bda_seen_cb_tab_) {
            bda_seen_cb_tab_.reset(new BdaSeenCbSlot[kBdaSeenCbSlots]{});
        }
        if (!bda_span_dedup_tab_) {
            bda_span_dedup_tab_.reset(new BdaSpanDedupSlot[kBdaSpanDedupSlots]{});
        }
        if (++bda_dedup_epoch_ == 0u) {
            std::memset(bda_seen_cb_tab_.get(), 0, kBdaSeenCbSlots * sizeof(BdaSeenCbSlot));
            std::memset(bda_span_dedup_tab_.get(), 0, kBdaSpanDedupSlots * sizeof(BdaSpanDedupSlot));
            bda_dedup_epoch_ = 1u;
        }
        const uint32_t dedup_ep = bda_dedup_epoch_;
        auto* const seen_cb_tab = bda_seen_cb_tab_.get();
        auto* const span_dedup_tab = bda_span_dedup_tab_.get();
        auto& extra_spans = bda_extra_spans_;
        extra_spans.clear();
        const size_t want_extra = ro_ssbo_indices_.size() + large_ro_ssbo_indices_.size() + 256u;
        if (extra_spans.capacity() < want_extra) extra_spans.reserve(want_extra);
        auto push_ro_idx = [&](uint32_t idx) {
            if (idx >= ssbo_entries_.size()) return;
            const auto& e = ssbo_entries_[idx];
            const uint8_t slot = (e.active_slot < kFramesInFlight && e.host_va[e.active_slot] != 0ull)
                                     ? e.active_slot
                                     : 0u;
            if (e.host_va[slot] == 0ull || e.size == 0u) return;
            const uint64_t gva = e.guest_va & 0xFFFFFFFFFFull;
            if (gva < 0x100000ull) return;
            const uint64_t gend = gva + static_cast<uint64_t>(e.size);
            if (gend <= gva) return;
            extra_spans.push_back({gva, gend, e.host_va[slot], 1u});
        };
        for (uint32_t idx : ro_ssbo_indices_) push_ro_idx(idx);
        for (uint32_t idx : large_ro_ssbo_indices_) push_ro_idx(idx);
        auto push_cbuf_span = [&](uint64_t gva, uint32_t sz, uint64_t bda) {
            gva &= 0xFFFFFFFFFFull;
            if (gva < 0x100000ull || sz == 0u || bda == 0ull) return;
            const uint64_t gend = gva + static_cast<uint64_t>(sz);
            if (gend <= gva) return;
            resolve_internal::AddCbufSpan(extra_spans, span_dedup_tab,
                                          kBdaSpanDedupSlots - 1u, dedup_ep, {gva, gend, bda, 0u});
        };
        if (computes != nullptr) {
            for (const auto& cc : *computes) {
                for (uint32_t k = 0u; k < 8u; ++k) {
                    if (cc.guest_cbuf_va[k] == 0ull || cc.cbuf_gpu_va[k] == 0ull || cc.cbuf_size[k] == 0u) continue;
                    push_cbuf_span(cc.guest_cbuf_va[k], cc.cbuf_size[k], cc.cbuf_gpu_va[k]);
                }
            }
        }
        const DrawCbufBlock* prev_cb = nullptr;
        for (size_t di = 0; di < n; ++di) {
            const auto* cb = draw_res[di].cbufs;
            if (cb == nullptr || cb == prev_cb) continue;
            prev_cb = cb;
            const uintptr_t pval = reinterpret_cast<uintptr_t>(cb);
            uint32_t cslot = static_cast<uint32_t>((pval >> 5) ^ (pval >> 17)) & (kBdaSeenCbSlots - 1u);
            bool already_seen = false;
            for (uint32_t probe = 0u; probe < 4u; ++probe) {
                auto& cs = seen_cb_tab[(cslot + probe) & (kBdaSeenCbSlots - 1u)];
                if (cs.epoch != dedup_ep) {
                    cs = {cb, dedup_ep, 0u};
                    break;
                }
                if (cs.ptr == cb) {
                    already_seen = true;
                    break;
                }
            }
            if (already_seen) continue;
            for (uint32_t st = 0u; st < 3u; ++st) {
                uint32_t m = cb->valid_mask[st] & cb->guest_mask[st] & cb->present_mask[st];
                while (m != 0u) {
                    const uint32_t k = static_cast<uint32_t>(__builtin_ctz(m));
                    m &= m - 1u;
                    if (k < 18u) {
                        const auto& ce = cb->Entry(st, k);
                        if (ce.size > 0u) {
                            push_cbuf_span(ce.guest_va, ce.size, ce.host_va);
                        }
                    }
                }
            }
        }
        const uint64_t t_bda_collect = prof_tex ? TexProfNowNs() : 0;
        constexpr size_t kMaxBdaSpans = 4096u;
        resolve_internal::MergePriorityBdaSpans(extra_spans, SIZE_MAX, bda_extra_merged_, bda_merge_scratch_);
        auto& merged = bda_merged_spans_;
        resolve_internal::OverlayPriorityBdaBase(bda_gw_base_spans_, bda_extra_merged_, kMaxBdaSpans, merged);
        const uint32_t span_cnt = static_cast<uint32_t>(merged.size());
        if (prof_tex) {
            platform::Log("PROF_LIVE_BDA: base=%.3f(rebuilt=%u n=%zu) collect=%.3f(n=%zu) merge=%.3f(n=%u)",
                          (t_bda_base - t_bda_begin) / 1e6, rebuild ? 1u : 0u, bda_gw_base_spans_.size(),
                          (t_bda_collect - t_bda_base) / 1e6, extra_spans.size(),
                          (TexProfNowNs() - t_bda_collect) / 1e6, span_cnt);
        }
        const uint32_t total_bytes = 16u + span_cnt * 32u;
        void* dst_ptr = nullptr;
        uint64_t thva = 0ull;
        uint32_t doff = 0u;
        if (ubo_ring_.AllocateAtomicSlot(cur_ubo_slot_, total_bytes, 16u, &dst_ptr, &thva, &doff) &&
            dst_ptr != nullptr && thva != 0ull) {
            auto* dst = static_cast<uint8_t*>(dst_ptr);
            const uint64_t hdr0 = static_cast<uint64_t>(span_cnt);
            const uint64_t hdr1 = 0ull;
            std::memcpy(dst + 0u, &hdr0, 8u);
            std::memcpy(dst + 8u, &hdr1, 8u);
            for (uint32_t i = 0u; i < span_cnt; ++i) {
                const auto& e = merged[i];
                const uint64_t flags = (e.prio == 2u) ? 1ull : 0ull;
                uint8_t* rec = dst + 16u + static_cast<size_t>(i) * 32u;
                std::memcpy(rec + 0u, &e.gva, 8u);
                std::memcpy(rec + 8u, &e.gend, 8u);
                std::memcpy(rec + 16u, &e.bda, 8u);
                std::memcpy(rec + 24u, &flags, 8u);
            }
            ubo_ring_.FlushCpuRange(doff, total_bytes);
            uint32_t last_pid_g = 0u;
            const shader::CompiledPipeline* last_cp_g = nullptr;
            auto patch_bda_draw = [&](uint32_t di) {
                if (di >= n) return;
                const uint32_t pid = draws[di].pipeline_id;
                if (pid == 0u) return;
                const shader::CompiledPipeline* cp = (pid == last_pid_g) ? last_cp_g : pipe_cache_.FindById(pid);
                last_pid_g = pid;
                last_cp_g = cp;
                if (cp == nullptr || !cp->has_bda_span_table) return;
                uint32_t db_cnt = 0u;
                DrawBoundSlot* db = MutableDrawBoundsFor(di, &db_cnt);
                if (db == nullptr) return;
                for (uint8_t bi : cp->ssbo_binding_indices) {
                    if (bi < db_cnt && shader::IsBdaSpanTableBinding(cp->bindings[bi])) {
                        db[bi] = {thva, total_bytes};
                    }
                }
            };
            for (uint32_t w = 0u; w < kMaxWorkers; ++w) {
                for (uint32_t di : worker_bda_span_draws_[w]) patch_bda_draw(di);
            }
            for (uint32_t di : serial_bda_span_draws_) patch_bda_draw(di);
        }
    }
    // Lower Maxwell3D Quads (topo=7) and QuadStrip (topo=8) draws into host TRIANGLE_LIST index buffers
    // in vtx_ring_ using Tegra Maxwell quad triangulation swizzles (Vulkan has no native quad topology).
    if (!used_parallel_tex || frame_has_quad_draws_.load(std::memory_order_relaxed) != 0u) {
        static constexpr uint32_t kQuadsSwizzle[6] = {0u, 1u, 2u, 0u, 2u, 3u};
        static constexpr uint32_t kQuadStripSwizzle[6] = {0u, 3u, 1u, 0u, 2u, 3u};
        bool expanded_any_quads = false;
        for (size_t di = 0; di < n; ++di) {
            const auto& d = draws[di];
            if (d.topology != 7u && d.topology != 8u) continue;
            auto& dr = draw_res[di];
            if (dr.is_mesh_draw || dr.indirect_gpu_va != 0ull) continue;
            const bool is_strip = (d.topology == 8u);
            const uint32_t num_quads = is_strip
                                           ? ((d.vertex_count >= 4u) ? ((d.vertex_count - 2u) / 2u) : 0u)
                                           : (d.vertex_count / 4u);
            if (num_quads == 0u || num_quads > (1u << 22)) {
                dr.quad_tri_count = UINT32_MAX; // skip degenerate <4-vertex quad draw
                continue;
            }
            const uint32_t new_vc = num_quads * 6u;
            const uint32_t* swiz = is_strip ? kQuadStripSwizzle : kQuadsSwizzle;
            const uint32_t stride = is_strip ? 2u : 4u;
            if (dr.indexed && dr.host_ib_off != UINT64_MAX) {
                if (dr.ib_in_ssbo && deferred_prev_drain_slot_ != UINT32_MAX) {
                    const uint64_t t_df0 = deferred_prev_fence_wait_ns_;
                    FlushDeferredPrevDrain();
                    last_resolve_fence_wait_ns_ += (deferred_prev_fence_wait_ns_ - t_df0);
                }
                const uint8_t* src_base = dr.ib_in_ssbo ? ssbo_pool_.MappedBase() : vtx_ring_.MappedBase();
                const uint64_t src_cap = dr.ib_in_ssbo ? ssbo_pool_.Capacity() : vtx_ring_.Capacity();
                if (src_base == nullptr) continue;
                const bool src_u32 = (dr.ib_format == 2u);
                const bool src_u8 = dr.ib_in_ssbo && (dr.ib_format == 0u || dr.ib_format == kIbWidenedFromU8);
                const uint32_t src_esz = src_u32 ? 4u : (src_u8 ? 1u : 2u);
                const uint64_t src_need = static_cast<uint64_t>(d.vertex_count) * src_esz;
                if (dr.host_ib_off + src_need > src_cap) continue;
                const uint8_t* sptr = src_base + dr.host_ib_off;
                if (src_u32) {
                    const size_t out_bytes = static_cast<size_t>(new_vc) * 4u;
                    void* dst_raw = nullptr;
                    uint64_t dst_gpu = 0;
                    if (!vtx_ring_.Allocate(out_bytes, 4u, &dst_raw, &dst_gpu)) continue;
                    auto* dst = reinterpret_cast<uint32_t*>(dst_raw);
                    const auto* src = reinterpret_cast<const uint32_t*>(sptr);
                    for (uint32_t q = 0; q < num_quads; ++q) {
                        const uint32_t base = q * stride;
                        for (uint32_t k = 0; k < 6u; ++k) dst[q * 6u + k] = src[base + swiz[k]];
                    }
                    dr.host_ib_off = dst_gpu - vtx_ring_.GpuBase();
                    vtx_ring_.FlushCpuRangeNoFence(static_cast<size_t>(dr.host_ib_off), out_bytes);
                    dr.ib_in_ssbo = false;
                    dr.ib_format = 2u;
                    dr.quad_tri_count = new_vc;
                    expanded_any_quads = true;
                } else {
                    const size_t out_bytes = static_cast<size_t>(new_vc) * 2u;
                    void* dst_raw = nullptr;
                    uint64_t dst_gpu = 0;
                    if (!vtx_ring_.Allocate(out_bytes, 4u, &dst_raw, &dst_gpu)) continue;
                    auto* dst = reinterpret_cast<uint16_t*>(dst_raw);
                    if (src_u8) {
                        for (uint32_t q = 0; q < num_quads; ++q) {
                            const uint32_t base = q * stride;
                            for (uint32_t k = 0; k < 6u; ++k) dst[q * 6u + k] = static_cast<uint16_t>(sptr[base + swiz[k]]);
                        }
                    } else {
                        const auto* src = reinterpret_cast<const uint16_t*>(sptr);
                        for (uint32_t q = 0; q < num_quads; ++q) {
                            const uint32_t base = q * stride;
                            for (uint32_t k = 0; k < 6u; ++k) dst[q * 6u + k] = src[base + swiz[k]];
                        }
                    }
                    dr.host_ib_off = dst_gpu - vtx_ring_.GpuBase();
                    vtx_ring_.FlushCpuRangeNoFence(static_cast<size_t>(dr.host_ib_off), out_bytes);
                    dr.ib_in_ssbo = false;
                    dr.ib_format = 1u;
                    dr.quad_tri_count = new_vc;
                    expanded_any_quads = true;
                }
            } else if (!dr.indexed) {
                const size_t out_bytes = static_cast<size_t>(new_vc) * 4u;
                void* dst_raw = nullptr;
                uint64_t dst_gpu = 0;
                if (!vtx_ring_.Allocate(out_bytes, 4u, &dst_raw, &dst_gpu)) continue;
                auto* dst = reinterpret_cast<uint32_t*>(dst_raw);
                for (uint32_t q = 0; q < num_quads; ++q) {
                    const uint32_t base = d.first_vertex + q * stride;
                    for (uint32_t k = 0; k < 6u; ++k) dst[q * 6u + k] = base + swiz[k];
                }
                dr.host_ib_off = dst_gpu - vtx_ring_.GpuBase();
                vtx_ring_.FlushCpuRangeNoFence(static_cast<size_t>(dr.host_ib_off), out_bytes);
                dr.indexed = true;
                dr.ib_in_ssbo = false;
                dr.ib_format = 2u;
                dr.base_vertex = 0;
                dr.vb_vertex_bias = 0;
                dr.quad_tri_count = new_vc;
                expanded_any_quads = true;
            }
        }
        if (expanded_any_quads) {
            vtx_ring_.FlushCpuFence();
            vtx_ring_.FlushWritten();
        }
    }
    // Run paced GPU-copy sparse-slab defrag AFTER waking Guest CPU (and after Frame F-1 completes):
    // flush any pending ASTC compute decodes FIRST so DefragSparseSlabs never copies an un-decoded
    // UNDEFINED/GENERAL ASTC image, then copy old_img -> new_img on upload_cb_ before flush_cb_async(),
    // restore old_img to SHADER_READ_ONLY_OPTIMAL for any already-captured compute views, update
    // CachedTexture::view in place before Stage 2 runs, and bump desc_cache_epoch_ so descriptors pick up new_view.
    const uint64_t t_after_post_alias = prof_tex ? TexProfNowNs() : 0ull;
    if (gpu_submit_seq_ >= 30ull && (gpu_submit_seq_ & 7ull) == 0ull) {
        if (cb_open) {
            tex_cache_.FlushAstcBatch(upload_cb_);
        }
        struct DefragCbCtx {
            ParallelRecorder* self;
            bool* cb_open;
        } defrag_ctx{this, &cb_open};
        const uint32_t defrag_moved = tex_cache_.DefragSparseSlabs(
            [](void* u) -> VkCommandBuffer {
                auto* c = static_cast<DefragCbCtx*>(u);
                if (!*c->cb_open) {
                    c->self->ctx_->BeginOneShot(c->self->upload_pool_, c->self->upload_cb_);
                    *c->cb_open = true;
                }
                return c->self->upload_cb_;
            },
            &defrag_ctx);
        if (defrag_moved > 0u) {
            if (++desc_cache_epoch_ == 0u) desc_cache_epoch_ = 1u;
        }
    }
    while (tex_cache_.HasPendingInPlaceLinear()) {
        ensure_cb();
        bool ip_full = false;
        const uint32_t ip_up = tex_cache_.UploadDirtyLinearInPlace(
            upload_cb_, fastmem_base, translate_span, translate_va, user, &ip_full);
        if (ip_full && cb_open) {
            flush_cb();
            if (ip_up == 0u) break;
        } else {
            break;
        }
    }
    flush_cb_async();
    post_maint_rt_frame_ = cur_rt_frame;
    post_maint_frame32_ = cur_frame32;
    post_maint_pending_ = true;
    if (!defer_post_submit_maint_) {
        RunPostSubmitMaintenance(/*allow_ubo_trim=*/!early_overlap_opened);
    }

    if (prof_tex) {
        uint32_t ser_r[16]{};
        if (used_parallel_tex) {
            for (size_t di = 0; di < tex_needs_serial_.size(); ++di) {
                const uint8_t code = tex_needs_serial_[di];
                if (code > 0u && code < 16u) ++ser_r[code];
            }
        }
        const uint32_t srt_tot = ser_r[5] + ser_r[8] + ser_r[9] + ser_r[10] + ser_r[11] + ser_r[12];
        const uint64_t t_tex_end = TexProfNowNs();
        const uint64_t t_prep_hi = (t_prep_real_end != 0ull) ? t_prep_real_end : t_snap;
        const uint64_t prof_writes_ns = (t_snap > t_prep_hi) ? (t_snap - t_prep_hi) : 0ull;
        platform::Log("PROF_LIVE_TAIL: reloc=%.3f(xfb=%.3f ssbo=%.3f bl=%.3f) aliases+indirect=%.3f ptr=%.3f(%zu) prep=%.3f snap+flush=%.3f(wake=%.3f host=%.3f drain=%.3f alias=%.3f[ran=%u] bda+quad=%.3f flush=%.3f) srt_brk=(rt=%u dep=%u cm=%u pr=%u sw=%u ov=%u)",
                      (t_reloc - t_tex_ser) / 1e6, (t_reloc_xfb - t_tex_ser) / 1e6,
                      (t_reloc_ssbo - t_reloc_xfb) / 1e6, (t_reloc - t_reloc_ssbo) / 1e6,
                      (t_indirect - t_reloc) / 1e6, (t_fill - t_indirect) / 1e6,
                      ptr_list_copy_regions_.size(), (t_prep_hi - t_fill) / 1e6, (t_tex_end - t_snap) / 1e6,
                      (t_after_wake - t_snap) / 1e6, (t_post_end - t_post_begin) / 1e6,
                      ((t_after_drain - t_after_wake) - (t_post_end - t_post_begin)) / 1e6,
                      (t_bda_begin - t_after_drain) / 1e6, ran_post_alias ? 1u : 0u,
                      (t_after_post_alias - t_bda_begin) / 1e6, (t_tex_end - t_after_post_alias) / 1e6,
                      ser_r[5], ser_r[8], ser_r[9], ser_r[10], ser_r[11], ser_r[12]);
        const double w0_vtx = (job_prof_w0_ns_[1] >= job_prof_w0_ns_[0]) ? (static_cast<double>(job_prof_w0_ns_[1] - job_prof_w0_ns_[0]) / 1e6) : 0.0;
        const double w0_dcb = (job_prof_w0_ns_[2] >= job_prof_w0_ns_[1]) ? (static_cast<double>(job_prof_w0_ns_[2] - job_prof_w0_ns_[1]) / 1e6) : 0.0;
        const double w0_ro  = (job_prof_w0_ns_[3] >= job_prof_w0_ns_[2]) ? (static_cast<double>(job_prof_w0_ns_[3] - job_prof_w0_ns_[2]) / 1e6) : 0.0;
        const double w0_lrg = (job_prof_w0_ns_[4] >= job_prof_w0_ns_[3]) ? (static_cast<double>(job_prof_w0_ns_[4] - job_prof_w0_ns_[3]) / 1e6) : 0.0;
        const double w0_dp  = (job_prof_w0_ns_[5] >= job_prof_w0_ns_[4]) ? (static_cast<double>(job_prof_w0_ns_[5] - job_prof_w0_ns_[4]) / 1e6) : 0.0;
        platform::Log("PROF_LIVE_TEX: total=%.2f ms | rt=%.2f(reap=%.2f alloc=%.2f dep=%.2f ev=%.2f const_join=%.2f) cbuf=%.2f(col=%.2f wrk=%.2f[vtx=%.2f dcb=%.2f ro=%.2f lrg=%.2f dp=%.2f]) comp=%.2f psync=%.2f[mcd=%.2f ssbo=%.2f gwcb=%.2f](%u/%uKB d=%u) par=%.2f ser=%.2f(draws=%u/%zu ssbo=%u tsc=%u buf=%u srt=%u tex=%u dty=%u) tail=%.2f | vtx=%zu(%.1fMB) ro=%zu(<4k=%u) lrg=%u def_cb=%zu rt_act=%u vol=%u dep=%u",
                      static_cast<double>((t_tex_end - t_tex0) - prof_writes_ns) / 1e6,
                      static_cast<double>(t_tex_rt - t_tex0) / 1e6,
                      static_cast<double>(t_rt_reap - t_tex0) / 1e6,
                      static_cast<double>(t_rt_alloc - t_rt_reap) / 1e6,
                      static_cast<double>(t_rt_dep - t_rt_alloc) / 1e6,
                      static_cast<double>(t_evicted - t_rt_dep) / 1e6,
                      static_cast<double>(const_join_ns) / 1e6,
                      static_cast<double>(t_tex_cbuf - t_tex_rt) / 1e6,
                      static_cast<double>(t_tex_cb_col - t_tex_rt) / 1e6,
                      static_cast<double>(t_tex_cbuf - t_tex_cb_col) / 1e6,
                      w0_vtx, w0_dcb, w0_ro, w0_lrg, w0_dp,
                      static_cast<double>(t_tex_comp - t_tex_cbuf) / 1e6,
                      static_cast<double>(t_tex_psync - t_after_cjoin) / 1e6,
                      static_cast<double>(t_after_mcd - t_after_cjoin) / 1e6,
                      static_cast<double>(t_after_psync_only - t_after_mcd) / 1e6,
                      static_cast<double>(t_tex_psync - t_after_psync_only) / 1e6,
                      prof_presync_cnt_, prof_presync_kb_, prof_presync_dirty_,
                      static_cast<double>(t_tex_par - t_tex_psync) / 1e6,
                      static_cast<double>(t_tex_ser - t_tex_par) / 1e6,
                      serial_draws, n, ser_r[2], ser_r[3], ser_r[4], srt_tot, ser_r[6], ser_r[7],
                      static_cast<double>((t_tex_end - t_tex_ser) - prof_writes_ns) / 1e6,
                      prof_vtx_n, static_cast<double>(prof_vtx_bytes) / (1024.0 * 1024.0),
                      prof_ro_cnt, prof_ro_lt4k, prof_lrg_cnt,
                      parallel_def_cb ? static_cast<size_t>(job_def_cb_cnt_.load(std::memory_order_relaxed)) : deferred_cbufs_.size(),
                      rt_pool_active_, vol_pool_active_, depth_pool_active_);
        platform::Log("PROF_LIVE_PAR: pub=%.2f wr_chk=%.2f copy=%.2f gw=%.2f bset=%.2f ssbo=%.2f tex=%.2f ms",
                      static_cast<double>(pub_geom_ns) / 1e6,
                      static_cast<double>(wr_chk_ns) / 1e6,
                      static_cast<double>(job_prof_par_w0_ns_[0]) / 1e6,
                      static_cast<double>(job_prof_par_w0_ns_[1]) / 1e6,
                      static_cast<double>(job_prof_par_w0_ns_[2]) / 1e6,
                      static_cast<double>(job_prof_par_w0_ns_[3]) / 1e6,
                      static_cast<double>(job_prof_par_w0_ns_[4]) / 1e6);
    }
}

// ResolveComputeDispatches lives in gpu/parallel_recorder_resolve_cs.cpp.

void ParallelRecorder::RunPostSubmitMaintenance(bool allow_ubo_trim) {
    if (!post_maint_pending_) return;
    post_maint_pending_ = false;
    const uint64_t cur_rt_frame = post_maint_rt_frame_;
    const uint32_t cur_frame32 = post_maint_frame32_;
    {
        if (!retired_rts_.empty()) {
            const uint32_t kMaxRtReaps = (retired_rts_.size() > 16u) ? 24u : 8u;
            const uint64_t rt_reap_delay = (retired_rts_.size() > 8u) ? 3ull : 4ull;
            uint32_t reaped = 0u;
            size_t w = 0;
            for (size_t i = 0; i < retired_rts_.size(); ++i) {
                auto& rr = retired_rts_[i];
                const bool can_reap = (rr.arena_id >= 0) || (reaped < kMaxRtReaps);
                if (can_reap && rr.retire_frame + rt_reap_delay <= cur_rt_frame) {
                    DestroyRetiredRt(rr);
                    ++reaped;
                } else {
                    retired_rts_[w++] = rr;
                }
            }
            if (reaped > 0u) {
                if (++desc_cache_epoch_ == 0) desc_cache_epoch_ = 1;
            }
            retired_rts_.resize(w);
        }
        if (!retired_depths_.empty()) {
            const uint32_t kMaxDepthReaps = (retired_depths_.size() > 8u) ? 8u : 4u;
            const uint64_t dp_reap_delay = (retired_depths_.size() > 4u) ? 3ull : 4ull;
            uint32_t dreaped = 0u;
            size_t dw = 0;
            for (size_t i = 0; i < retired_depths_.size(); ++i) {
                auto& rd = retired_depths_[i];
                const bool can_dreap = (rd.arena_id >= 0) || (dreaped < kMaxDepthReaps);
                if (can_dreap && rd.retire_frame + dp_reap_delay <= cur_rt_frame) {
                    DestroyRetiredDepth(rd);
                    ++dreaped;
                } else {
                    if (dw != i) retired_depths_[dw] = std::move(rd);
                    ++dw;
                }
            }
            if (dreaped > 0u) {
                if (++desc_cache_epoch_ == 0) desc_cache_epoch_ = 1;
            }
            retired_depths_.resize(dw);
        }
        if (!retired_vols_.empty()) {
            uint32_t vreaped = 0u;
            size_t vw = 0;
            for (size_t i = 0; i < retired_vols_.size(); ++i) {
                auto& rv = retired_vols_[i];
                if (vreaped < 4u && rv.retire_frame + 4ull <= cur_rt_frame) {
                    DestroyRetiredVol(rv);
                    ++vreaped;
                } else {
                    retired_vols_[vw++] = rv;
                }
            }
            if (vreaped > 0u) {
                if (++desc_cache_epoch_ == 0) desc_cache_epoch_ = 1;
            }
            retired_vols_.resize(vw);
        }
        if ((cur_rt_frame & 7u) == 0u) {
            uint64_t rt_dm_free = UINT64_MAX, rt_dm_largest = UINT64_MAX;
            const bool have_rt_dm = platform::GetCachedDmStats(&rt_dm_free, &rt_dm_largest);
            const uint64_t dm_low_bytes = static_cast<uint64_t>(HOT_PARAM(dm_pressure_low_mib)) << 20;
            const uint64_t dm_high_bytes = std::max<uint64_t>(
                dm_low_bytes, static_cast<uint64_t>(HOT_PARAM(dm_pressure_high_mib)) << 20);
            static bool s_rt_overflow_press = false;
            if (have_rt_dm) {
                if (s_rt_overflow_press) {
                    if (rt_dm_free > dm_high_bytes && rt_dm_largest >= (32ull << 20)) s_rt_overflow_press = false;
                } else if (rt_dm_free < dm_low_bytes || rt_dm_largest < (32ull << 20)) {
                    s_rt_overflow_press = true;
                }
            }
            const bool rt_overflow_pressure = (rt_arena_count_ > 2u) && have_rt_dm && s_rt_overflow_press;
            const bool rt_high_pressure =
                (rt_arena_count_ > 2u) && have_rt_dm &&
                (rt_dm_free < (512ull << 20) || rt_dm_largest < (16ull << 20));
            uint32_t live_transient_depths = 0u;
            for (uint32_t s = 0; s < depth_pool_active_; ++s) {
                const auto& dl = depth_pool_[s];
                if (dl.zeta_va != 0 && dl.image != VK_NULL_HANDLE && dl.mip_levels <= 1u &&
                    dl.layer_mip_views.empty() &&
                    !(dl.vk_fmt == VK_FORMAT_D16_UNORM && (dl.layers > 1u || dl.layer_stride > 0ull))) {
                    ++live_transient_depths;
                }
            }
            {
                const bool tight_dp_reap = (live_transient_depths > 24u || depth_pool_active_ > 48u || rt_overflow_pressure);
                const uint64_t dp_retire_age = (depth_pool_active_ > 96u) ? 90ull : 120ull;
                uint32_t dp_evicted = 0;
                for (uint32_t s = 0; s < depth_pool_active_; ++s) {
                    const auto& dl = depth_pool_[s];
                    if (dl.zeta_va == 0 || dl.image == VK_NULL_HANDLE) continue;
                    const bool is_static_shadow =
                        (dl.mip_levels > 1u || !dl.layer_mip_views.empty() ||
                         (dl.vk_fmt == VK_FORMAT_D16_UNORM && (dl.layers > 1u || dl.layer_stride > 0ull)));
                    if (tight_dp_reap) {
                        uint64_t base_age = dp_retire_age;
                        if (rt_overflow_pressure && dl.arena_id >= 2) {
                            base_age = rt_high_pressure ? 16ull : 45ull;
                        }
                        const uint64_t eff_age = is_static_shadow ? std::max<uint64_t>(base_age, 240ull) : base_age;
                        if (dl.last_used_frame + eff_age < cur_rt_frame) {
                            RetireDepthSlot(s, dl.last_used_frame);
                            ++dp_evicted;
                        }
                    } else if (!is_static_shadow) {
                        const uint64_t last_ren = std::max(dl.last_render_frame, dl.scheduled_render_frame);
                        if (last_ren + 600ull < cur_rt_frame && dl.last_used_frame + 120ull < cur_rt_frame) {
                            RetireDepthSlot(s, dl.last_used_frame);
                            ++dp_evicted;
                        }
                    }
                }
                if (dp_evicted > 0u) {
                    if (++desc_cache_epoch_ == 0) desc_cache_epoch_ = 1;
                }
                while (depth_pool_active_ > 0 && depth_pool_[depth_pool_active_ - 1u].zeta_va == 0 &&
                       depth_pool_[depth_pool_active_ - 1u].image == VK_NULL_HANDLE) {
                    --depth_pool_active_;
                }
                if (dp_evicted >= 2u) {
                    platform::Log("gpu_rec: retired %u stale depth_pool slots (active=%u)", dp_evicted, depth_pool_active_);
                }
            }
            const uint64_t rt_retire_grace = static_cast<uint64_t>(HOT_PARAM(rt_retire_grace_frames));
            uint32_t rt_evicted = 0;
            for (uint32_t s = 1u; s < rt_pool_active_; ++s) {
                auto& sl = rt_pool_[s];
                if (!sl.rt_va && !sl.image) continue;
                uint64_t grace = sl.rt_va ? rt_retire_grace : 4ull;
                if (rt_overflow_pressure && sl.rt_va != 0ull && sl.arena_id >= 2 &&
                    (sl.width > 256u || sl.height > 256u)) {
                    grace = rt_high_pressure ? 30ull : (rt_arena_count_ >= 7u ? 45ull : 90ull);
                }
                if (sl.CanReclaim(cur_rt_frame, grace)) {
                    RetireRtSlot(s, rt_pool_[s].last_used_frame);
                    ++rt_evicted;
                }
            }
            if (rt_evicted > 0u) {
                if (++desc_cache_epoch_ == 0) desc_cache_epoch_ = 1;
            }
            ReapQuiescentRtArenaImages(cur_rt_frame);
            while (rt_pool_active_ > 1u && rt_pool_[rt_pool_active_ - 1u].rt_va == 0 &&
                   rt_pool_[rt_pool_active_ - 1u].image == VK_NULL_HANDLE) {
                --rt_pool_active_;
            }
            if (rt_evicted >= 8u) {
                platform::Log("gpu_rec: retired %u stale rt_pool slots (active=%u)", rt_evicted, rt_pool_active_);
            }
            for (uint32_t vs = 0u; vs < vol_pool_active_; ++vs) {
                if (vol_pool_[vs].image != VK_NULL_HANDLE && vol_pool_[vs].gpu_va == 0ull &&
                    vol_pool_[vs].last_used_frame + 4ull < cur_rt_frame) {
                    RetireVolSlot(vs, cur_rt_frame);
                }
            }
            while (vol_pool_active_ > 0u && vol_pool_[vol_pool_active_ - 1u].image == VK_NULL_HANDLE) {
                --vol_pool_active_;
            }
            if ((cur_rt_frame & 15u) == 0u && vol_pool_active_ > 0u) {
                uint32_t live_transient = 0u;
                for (uint32_t vs = 0u; vs < vol_pool_active_; ++vs) {
                    if (vol_pool_[vs].IsTransientLarge()) ++live_transient;
                }
                uint64_t vol_dm_free = UINT64_MAX;
                const bool vol_dm_press =
                    platform::GetCachedDmStats(&vol_dm_free) && vol_dm_free < dm_low_bytes;
                if (live_transient > 12u || (vol_dm_press && live_transient > 0u)) {
                    const uint64_t vol_age = (live_transient > 24u) ? 90ull
                                           : (live_transient > 12u) ? 180ull
                                                                    : rt_retire_grace;
                    uint32_t vol_evicted = 0u;
                    for (uint32_t vs = 0u; vs < vol_pool_active_; ++vs) {
                        if (vol_pool_[vs].IsTransientLarge() &&
                            vol_pool_[vs].last_used_frame + vol_age < cur_rt_frame) {
                            RetireVolSlot(vs, cur_rt_frame);
                            ++vol_evicted;
                        }
                    }
                    if (vol_evicted > 0u) {
                        if (++desc_cache_epoch_ == 0) desc_cache_epoch_ = 1;
                        while (vol_pool_active_ > 0u && vol_pool_[vol_pool_active_ - 1u].image == VK_NULL_HANDLE) {
                            --vol_pool_active_;
                        }
                        platform::Log("gpu_rec: retired %u stale transient vol_pool slots (active=%u)", vol_evicted, vol_pool_active_);
                    }
                }
            }
        }
        const uint32_t post_tex_gen = tex_cache_.Generation();
        tex_cache_.EvictIfNeeded();
        if (tex_cache_.Generation() != post_tex_gen) {
            if (++desc_cache_epoch_ == 0) desc_cache_epoch_ = 1;
        }
        if ((cur_rt_frame % 30ull) == 0ull && ssbo_alloc_.UsedBytes() > 64ull * 1024 * 1024) {
            uint64_t ssbo_dm_free = UINT64_MAX;
            const bool have_ssbo_dm = platform::GetCachedDmStats(&ssbo_dm_free);
            const uint64_t ssbo_dm_low = static_cast<uint64_t>(HOT_PARAM(dm_pressure_low_mib)) << 20;
            const bool ssbo_tight = have_ssbo_dm && ssbo_dm_free < (1024ull << 20);
            const bool ssbo_large = (ssbo_alloc_.UsedBytes() > 320ull * 1024 * 1024);
            if ((ssbo_tight || ((cur_rt_frame % 120ull) == 0ull &&
                                ((have_ssbo_dm && ssbo_dm_free < ssbo_dm_low) || ssbo_large)))) {
                const uint32_t ro_evict_age =
                    ssbo_tight ? 120u
                               : ((!have_ssbo_dm || (ssbo_dm_free >= (1024ull << 20) &&
                                                     ssbo_alloc_.UsedBytes() < 320ull * 1024 * 1024))
                                      ? 900u
                                      : 300u);
                const size_t evict_budget = ssbo_tight ? (64u * 1024u * 1024u) : (32u * 1024u * 1024u);
                EvictColdRoSsbos(cur_frame32, evict_budget, /*top_down=*/true, /*min_ro_age=*/ro_evict_age,
                                 /*allow_gw_evict=*/false);
            }
        }
        // Keep routine retirement after the guest wakeup. During overlap,
        // the Stage 1 owner handles its UBO ring separately.
        ReapCompletedSparse(!!allow_ubo_trim);
        if (cur_rt_frame >= 8ull) {
            uint64_t trim_dm_free = UINT64_MAX, trim_dm_largest = UINT64_MAX;
            const bool have_dm_trim = platform::GetCachedDmStats(&trim_dm_free, &trim_dm_largest);
            const uint64_t trim_dm_low = static_cast<uint64_t>(HOT_PARAM(dm_pressure_low_mib)) << 20;
            const uint64_t trim_dm_high = std::max<uint64_t>(
                trim_dm_low, static_cast<uint64_t>(HOT_PARAM(dm_pressure_high_mib)) << 20);
            if (have_dm_trim) {
                if (sparse_trim_pressure_) {
                    if (trim_dm_free > trim_dm_high && trim_dm_largest >= (32ull << 20)) sparse_trim_pressure_ = false;
                } else if (trim_dm_free < trim_dm_low || trim_dm_largest < (32ull << 20)) {
                    sparse_trim_pressure_ = true;
                }
            }
            const bool dm_pressure = have_dm_trim && sparse_trim_pressure_;
            const bool tight = dm_pressure && (trim_dm_free < (768ull << 20) ||
                (trim_dm_largest < DeviceBumpBuffer::kSparseChunkBytes && trim_dm_free < (1536ull << 20)));
            const bool trim_tick = tight ? (cur_rt_frame % 4u == 0u)
                                         : (cur_rt_frame % (dm_pressure ? 16u : 60u) == 0u);
            if (trim_tick) {
                const uint64_t idle_ms = (have_dm_trim && trim_dm_free < (1024ull << 20))
                                             ? 500ull
                                             : ((have_dm_trim && trim_dm_free < (1792ull << 20)) || dm_pressure ? 1000ull : 3000ull);
                const uint64_t tight_ms = tight ? 350ull : idle_ms;
                (void)tex_cache_.TrimIdleStaging(completed_submit_serial_, tight_ms);
                (void)desc_buf_.TrimIdleChunks(completed_submit_serial_, tight_ms, 0u);
                if (!(have_dm_trim && trim_dm_largest < (16ull << 20) && trim_dm_free >= (256ull << 20))) {
                    (void)mesh_arena_.TrimIdleChunks(completed_submit_serial_, idle_ms, 0u);
                }
                if (!allow_ubo_trim) {
                    deferred_ubo_trim_pending_ = true;
                    deferred_ubo_trim_idle_ms_ = idle_ms;
                } else {
                    const size_t ubo_slice = UboSliceSize();
                    auto can_reclaim_ubo = [](size_t off, size_t sz, void* u) -> bool {
                        const size_t sl = *static_cast<const size_t*>(u);
                        for (uint32_t k = 1u; k < kUboSlots; ++k) {
                            const size_t base = static_cast<size_t>(k) * sl;
                            if (base >= off && base < off + sz) return false;
                        }
                        return true;
                    };
                    (void)ubo_ring_.TrimIdleChunks(completed_submit_serial_, idle_ms, 1u,
                                                   can_reclaim_ubo, const_cast<size_t*>(&ubo_slice));
                }
                struct VtxReclaimCtx {
                    size_t bank_size;
                    size_t used0;
                    size_t used1;
                } vtx_ctx{
                    static_vtx_bank_size_.load(std::memory_order_relaxed),
                    static_vtx_bank_used_[0].load(std::memory_order_relaxed),
                    static_vtx_bank_used_[1].load(std::memory_order_relaxed),
                };
                auto can_reclaim_vtx = [](size_t off, size_t sz, void* user) -> bool {
                    const auto* vc = static_cast<const VtxReclaimCtx*>(user);
                    if (vc->bank_size == 0u) return false;
                    const size_t end = off + sz;
                    if (off >= vc->bank_size * 2u) return true;
                    if (off < vc->bank_size && vc->used0 > 0u && off < vc->used0) return false;
                    if (end > vc->bank_size && vc->used1 > 0u &&
                        off < vc->bank_size + vc->used1 && end > vc->bank_size) {
                        return false;
                    }
                    return true;
                };
                (void)vtx_ring_.TrimIdleChunks(completed_submit_serial_, idle_ms, 1u, can_reclaim_vtx, &vtx_ctx);
                auto can_reclaim_ssbo = [](size_t off, size_t sz, void* user) -> bool {
                    return static_cast<const FreeListAllocator*>(user)->IsRangeCompletelyFree(off, sz);
                };
                (void)ssbo_pool_.TrimIdleChunks(completed_submit_serial_, idle_ms, 0u,
                                                can_reclaim_ssbo, &ssbo_alloc_);
            }
            bool report_sparse = cur_rt_frame % 900ull == 0ull;
#ifndef MARIACHII_PUBLIC_BUILD
            // Capture peak attribution even if the entire load is shorter
            // than the periodic sample. Rearm above the highest band with 512 MiB of hysteresis.
            if (have_dm_trim) {
                const uint8_t band = trim_dm_free < (128ull << 20) ? 4 :
                    trim_dm_free < (256ull << 20) ? 3 : trim_dm_free < (512ull << 20) ? 2 :
                    trim_dm_free < (1024ull << 20) ? 1 : 0;
                if (band > sparse_pressure_band_) {
                    sparse_pressure_band_ = band;
                    report_sparse = true;
                } else if (trim_dm_free >= (1536ull << 20)) {
                    sparse_pressure_band_ = 0;
                }
            }
#endif
            if (report_sparse) {
                platform::Log("gpu_sparse: vtx=%zu ssbo=%zu(used=%zu) ubo=%zu desc=%zu stage=%zu mesh=%zu MiB "
                              "frame=%llu free=%llu largest_kib=%llu",
                              vtx_ring_.CommittedBytes() >> 20, ssbo_pool_.CommittedBytes() >> 20,
                              static_cast<size_t>(ssbo_alloc_.UsedBytes() >> 20),
                              ubo_ring_.CommittedBytes() >> 20, desc_buf_.CommittedBytes() >> 20,
                              tex_cache_.StagingBoundBytes() >> 20, mesh_arena_.CommittedBytes() >> 20,
                              static_cast<unsigned long long>(cur_rt_frame),
                              static_cast<unsigned long long>(have_dm_trim ? trim_dm_free >> 20 : 0),
                              static_cast<unsigned long long>(have_dm_trim ? trim_dm_largest >> 10 : 0));
            }
        }
    }
}

} // namespace mariachii::gpu
