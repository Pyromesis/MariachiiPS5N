// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "kernel/frame_timeline.h"
#include "gpu/attachment_plan.h"
#include "gpu/parallel_recorder_internal.h"
#include "gpu/recorder_surfaces_inl.h"
#include "shader/descriptor_plan.h"
#include "gpu/constant_plan.h"
#include "platform/hot_config.h"
#include "platform/hot_loader.h"
#include "platform/ps5/log.h"

#include "platform/memory_account.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <immintrin.h>

namespace mariachii::gpu {

struct PrivDescCacheEntry {
    uint64_t hash = 0ull;
    uint32_t pipe_id = 0u;
    uint32_t src_draw_idx = UINT32_MAX;
    uint32_t desc_off = 0u;
    uint32_t gen = 0u;
};

struct alignas(64) PrivateWorkerDescCache {
    static constexpr uint32_t kSets = 256u;
    static constexpr uint32_t kWays = 2u;
    static constexpr uint32_t kBufSets = 256u;
    static constexpr uint32_t kCisSets = 512u;
    const ParallelRecorder* owner = nullptr;
    uint64_t desc_base = 0ull;
    uint32_t epoch = 0u;
    uint32_t local_gen = 0u;
    uint32_t reuse_probe_rem = 16u;
    uint32_t reuse_probe_hits = 0u;
    uint32_t reuse_skip_rem = 0u;
    uint8_t lru[kSets]{};
    uint8_t buf_lru[kBufSets]{};
    uint8_t cis_lru[kCisSets]{};
    PrivDescCacheEntry ways[kSets][kWays]{};
};

static PrivateWorkerDescCache g_worker_desc_caches[ParallelRecorder::kMaxWorkers]{};

struct InlineBufDescProbe {
    std::atomic<uintptr_t> ready_dev{0u};
    pthread_mutex_t mtx = PTHREAD_MUTEX_INITIALIZER;
    bool ubo_ok = false;
    bool ssbo_ok = false;
    uint32_t ubo_word3 = 0u;
    uint32_t ssbo_word3 = 0u;
};

static InlineBufDescProbe g_inline_buf_probe{};

static inline bool ProbeInlineBufDescType(VkContext* ctx, VkDescriptorType dtype, uint64_t va1, uint64_t va2,
                                          uint64_t va3, uint32_t* out_word3) noexcept {
    if (ctx == nullptr || ctx->device == VK_NULL_HANDLE || ctx->GetDescriptorEXT == nullptr) return false;
    if (va1 == 0ull || va2 == 0ull || va3 == 0ull) return false;
    auto fetch = [&](uint64_t va, uint32_t sz, uint32_t out[4]) {
        VkDescriptorAddressInfoEXT ai{};
        ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_ADDRESS_INFO_EXT;
        ai.address = va;
        ai.range = sz;
        ai.format = VK_FORMAT_UNDEFINED;
        VkDescriptorGetInfoEXT gi{};
        gi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT;
        gi.type = dtype;
        if (dtype == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER) gi.data.pUniformBuffer = &ai;
        else gi.data.pStorageBuffer = &ai;
        std::memset(out, 0, 16u);
        ctx->GetDescriptorEXT(ctx->device, &gi, 16u, out);
    };
    uint32_t d1[4], d2[4], d3[4];
    fetch(va1, 0x104u, d1);
    fetch(va2, 0x201u, d2);
    fetch(va3, 0x400u, d3);
    if (d1[0] != static_cast<uint32_t>(va1) || d2[0] != static_cast<uint32_t>(va2) ||
        d3[0] != static_cast<uint32_t>(va3)) {
        return false;
    }
    if ((d1[1] & ~0xFFFFu) != 0u || (d2[1] & ~0xFFFFu) != 0u || (d3[1] & ~0xFFFFu) != 0u) {
        return false;
    }
    if (d1[1] != static_cast<uint32_t>(va1 >> 32) || d2[1] != static_cast<uint32_t>(va2 >> 32) ||
        d3[1] != static_cast<uint32_t>(va3 >> 32)) {
        return false;
    }
    if (d1[2] != 0x104u || d2[2] != 0x204u || d3[2] != 0x400u) {
        return false;
    }
    if (d1[3] == 0u || d1[3] != d2[3] || d1[3] != d3[3]) {
        return false;
    }
    *out_word3 = d1[3];
    return true;
}

InlineBufDescProbeInfo EnsureInlineBufDescProbe(VkContext* ctx, uint64_t def_ubo_va,
                                                const DeviceBumpBuffer& ubo_ring,
                                                const DeviceBumpBuffer& ssbo_pool,
                                                const DeviceBumpBuffer& vtx_ring) {
    if (ctx == nullptr || ctx->device == VK_NULL_HANDLE) return {};
    const uintptr_t dev_u = reinterpret_cast<uintptr_t>(ctx->device);
    if (__builtin_expect(g_inline_buf_probe.ready_dev.load(std::memory_order_acquire) != dev_u, 0)) {
        pthread_mutex_lock(&g_inline_buf_probe.mtx);
        if (g_inline_buf_probe.ready_dev.load(std::memory_order_relaxed) != dev_u) {
            const size_t ubo_dsz = ctx->desc_buf_props.uniformBufferDescriptorSize;
            const size_t ssbo_dsz = ctx->desc_buf_props.storageBufferDescriptorSize;
            const size_t cis_dsz = ctx->desc_buf_props.combinedImageSamplerDescriptorSize;
            (void)cis_dsz;
            bool u_ok = false, s_ok = false;
            uint32_t u_w3 = 0u, s_w3 = 0u;
            if (ubo_dsz == 16u && ssbo_dsz == 16u && def_ubo_va != 0ull &&
                ubo_ring.Handle() != VK_NULL_HANDLE && ubo_ring.Capacity() >= 4096u) {
                const uint64_t va1 = def_ubo_va;
                const uint64_t va2 = ubo_ring.GpuBase() + 0x240ull;
                const uint64_t va3 = (ssbo_pool.Handle() != VK_NULL_HANDLE && ssbo_pool.GpuBase() != 0ull &&
                                      ssbo_pool.Capacity() >= 4096u)
                                         ? (ssbo_pool.GpuBase() + 0x480ull)
                                         : ((vtx_ring.Handle() != VK_NULL_HANDLE && vtx_ring.GpuBase() != 0ull &&
                                             vtx_ring.Capacity() >= 4096u)
                                                ? (vtx_ring.GpuBase() + 0x480ull)
                                                : (ubo_ring.GpuBase() + 0x880ull));
                u_ok = ProbeInlineBufDescType(ctx, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, va1, va2, va3, &u_w3);
                s_ok = ProbeInlineBufDescType(ctx, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, va1, va2, va3, &s_w3);
            }
            g_inline_buf_probe.ubo_ok = u_ok;
            g_inline_buf_probe.ubo_word3 = u_w3;
            g_inline_buf_probe.ssbo_ok = s_ok;
            g_inline_buf_probe.ssbo_word3 = s_w3;
            g_inline_buf_probe.ready_dev.store(dev_u, std::memory_order_release);
#ifndef MARIACHII_PUBLIC_BUILD
            platform::Log("gpu_rec: inline_buf_desc ubo=%d(w3=0x%08x) ssbo=%d(w3=0x%08x) dsz=%zu/%zu cis=%zu",
                          u_ok ? 1 : 0, u_w3, s_ok ? 1 : 0, s_w3, ubo_dsz, ssbo_dsz, cis_dsz);
#endif
        }
        pthread_mutex_unlock(&g_inline_buf_probe.mtx);
    }
    return {g_inline_buf_probe.ubo_ok, g_inline_buf_probe.ssbo_ok,
            g_inline_buf_probe.ubo_word3, g_inline_buf_probe.ssbo_word3};
}

static inline void CopyCisDescBytes(void* dst, const void* src, size_t cis_dsz) noexcept {
    if (cis_dsz == 96u) std::memcpy(dst, src, 96u);
    else if (cis_dsz == 64u) std::memcpy(dst, src, 64u);
    else if (cis_dsz == 48u) std::memcpy(dst, src, 48u);
    else if (cis_dsz == 32u) std::memcpy(dst, src, 32u);
    else std::memcpy(dst, src, cis_dsz);
}

void ParallelRecorder::RecordPassDraws(VkCommandBuffer cb, const PassBatch& pass,
                                       const DrawPacket* draws, const DrawResources* draw_res,
                                       uint32_t draw_count, bool is_secondary, Worker* worker,
                                       uint32_t global_first_draw,
                                       const ChunkOccSubSpan* occ_subspans,
                                       uint32_t occ_subspan_cnt) {
    (void)is_secondary;
    const size_t desc_half_cap = desc_buf_.Capacity() / kFramesInFlight;
    const size_t desc_slot_off = static_cast<size_t>(cur_slot_) * desc_half_cap;
    VkDescriptorBufferBindingInfoEXT dbbi[2]{};
    dbbi[0].sType = VK_STRUCTURE_TYPE_DESCRIPTOR_BUFFER_BINDING_INFO_EXT;
    dbbi[0].address = desc_buf_.GpuBase() + desc_slot_off;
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
    ctx_->CmdBindDescriptorBuffersEXT(cb, dbbi_cnt, dbbi);
    VkPipeline bound_pipe = VK_NULL_HANDLE;
    uint32_t bound_desc_off = UINT32_MAX;
    VkPipelineLayout bound_desc_layout = VK_NULL_HANDLE;
    bool bound_desc_heap = false;
    VkShaderStageFlags bound_pc0_stages = 0u;
    uint8_t bound_pc0_kind = 0u;
    float bound_pc0_ra_w = -1.0f;
    float bound_pc0_ra_h = -1.0f;
    VkShaderStageFlags bound_bt_stages = 0u;
    uint64_t bound_bt_base[2] = {UINT64_MAX, UINT64_MAX};
    uint32_t last_ds_pipe = 0u;
    uint32_t last_ds_draw_idx = UINT32_MAX;
    uint32_t last_ds_off = UINT32_MAX;
    const DrawCbufBlock* last_ds_cb = nullptr;
    uint64_t last_ds_safe_va = UINT64_MAX;
    uint32_t last_ds_safe_sz = 0u;
    uint32_t last_ubo_pipe = 0u;
    const DrawCbufBlock* last_ubo_cb = nullptr;
    uint64_t last_ubo_safe_va = UINT64_MAX;
    uint32_t last_ubo_safe_sz = 0u;
    uint64_t last_ubo_hash = 0ull;
    const uint32_t dset_epoch = worker_desc_epoch_;
    PrivateWorkerDescCache* priv_dc = nullptr;
    uint32_t priv_dc_gen = 0u;
    if (worker != nullptr && worker->id < kMaxWorkers) {
        priv_dc = &g_worker_desc_caches[worker->id];
        if (__builtin_expect(priv_dc->owner != this || priv_dc->desc_base != dbbi[0].address ||
                             priv_dc->epoch != dset_epoch ||
                             worker->desc_set_cache[0].epoch != dset_epoch, 0)) {
            priv_dc->owner = this;
            priv_dc->desc_base = dbbi[0].address;
            priv_dc->epoch = dset_epoch;
            priv_dc->reuse_probe_rem = 16u;
            priv_dc->reuse_probe_hits = 0u;
            priv_dc->reuse_skip_rem = 0u;
            if (++priv_dc->local_gen == 0u) {
                priv_dc->local_gen = 1u;
                std::memset(priv_dc->ways, 0, sizeof(priv_dc->ways));
                std::memset(priv_dc->lru, 0, sizeof(priv_dc->lru));
            }
            worker->desc_set_cache[0].epoch = dset_epoch;
        }
        priv_dc_gen = priv_dc->local_gen;
    }

    const bool blit_wsi_vp = BlitsPresent();
    const bool scale_direct_swap = (!blit_wsi_vp && pass.rt_va == swapchain_rt_va_ && pass.width > kRtWidth);
    const uint32_t vp_w = scale_direct_swap ? kRtWidth : pass.width;
    const uint32_t vp_h = (!blit_wsi_vp && pass.rt_va == swapchain_rt_va_ && pass.height > kRtHeight) ? kRtHeight : pass.height;
    const float swap_sx = scale_direct_swap ? (static_cast<float>(kRtWidth) / static_cast<float>(pass.width)) : 1.0f;
    const float swap_sy = (!blit_wsi_vp && pass.rt_va == swapchain_rt_va_ && pass.height > kRtHeight)
                              ? (static_cast<float>(kRtHeight) / static_cast<float>(pass.height)) : 1.0f;
    VkViewport cur_vp{0.0f, static_cast<float>(vp_h),
                      static_cast<float>(vp_w), -static_cast<float>(vp_h), 0.0f, 1.0f};
    VkRect2D cur_sc{{0, 0}, {vp_w, vp_h}};
    bool cur_sc_is_full = true;
    bool vp_set = false;
    bool sc_set = false;
    float cur_bc[4]{0.0f, 0.0f, 0.0f, 0.0f};
    float cur_db[3]{0.0f, 0.0f, 0.0f};
    uint8_t cur_s_fcmp = 0xFFu, cur_s_bcmp = 0xFFu;
    uint8_t cur_s_fwr = 0xFFu, cur_s_bwr = 0xFFu;
    uint8_t cur_s_fref = 0u, cur_s_bref = 0u;
    bool static_dyn_inited = false;
    if (draw_res == nullptr) {
        ctx_->CmdSetViewport(cb, 0, 1, &cur_vp);
        ctx_->CmdSetScissor(cb, 0, 1, &cur_sc);
        vp_set = true;
        sc_set = true;
        if (ctx_->CmdSetBlendConstants != nullptr) {
            ctx_->CmdSetBlendConstants(cb, cur_bc);
        }
        if (ctx_->CmdSetDepthBias != nullptr) {
            ctx_->CmdSetDepthBias(cb, 0.0f, 0.0f, 0.0f);
        }
        if (ctx_->CmdSetStencilCompareMask != nullptr) {
            ctx_->CmdSetStencilCompareMask(cb, VK_STENCIL_FACE_FRONT_AND_BACK, 0xFFu);
        }
        if (ctx_->CmdSetStencilWriteMask != nullptr) {
            ctx_->CmdSetStencilWriteMask(cb, VK_STENCIL_FACE_FRONT_AND_BACK, 0xFFu);
        }
        if (ctx_->CmdSetStencilReference != nullptr) {
            ctx_->CmdSetStencilReference(cb, VK_STENCIL_FACE_FRONT_AND_BACK, 0u);
        }
        static_dyn_inited = true;
    }
    const bool dyn13 = ctx_->has_vk13_dyn_state;
    const bool dyn_vi = ctx_->has_vertex_input_dynamic_state;
    const bool pass_is_depth_only = (!pass.HasAnyColorRt() && pass.zeta_va != 0);
    const bool pass_zeta_has_stencil = (pass.zeta_va != 0ull) && tegra::ZetaFormatHasStencil(pass.zeta_fmt);
    const uint32_t pass_att_cnt = pass_is_depth_only ? 0u : ((pass.rt_count >= 1u && pass.rt_count <= 8u) ? pass.rt_count : 1u);
    uint8_t pass_int_rt_mask = 0u;
    if (draw_res != nullptr && pass_att_cnt > 0u) {
        if (pass.pass_index < kMaxPassesPerFrame && pass_inh_info_[pass.pass_index].att_cnt == pass_att_cnt) {
            pass_int_rt_mask = pass_inh_info_[pass.pass_index].int_rt_mask;
        } else {
            for (uint32_t r = 0; r < pass_att_cnt; ++r) {
                const uint64_t rva = (r == 0 && pass.rt_vas[0] == 0) ? pass.rt_va : pass.rt_vas[r];
                const VkFormat rfmt = (rva == 0ull) ? VK_FORMAT_UNDEFINED : ResolvePassRtFormat(pass, r, rva == swapchain_rt_va_);
                if (tegra::IsIntegerVkFormat(rfmt)) pass_int_rt_mask |= static_cast<uint8_t>(1u << r);
            }
        }
    }
    const bool eds3_blend = (ctx_->has_eds3_blend && pass_att_cnt > 0u);
    const bool eds3_cmask = (ctx_->has_eds3_color_write_mask && pass_att_cnt > 0u);
    const bool eds3_dclamp = ctx_->has_eds3_depth_clamp_enable;
    const bool eds3_a2c = ctx_->has_eds3_alpha_to_coverage;
    const bool eds3_pmode = ctx_->has_eds3_polygon_mode;
    const bool eds3_logic = ctx_->has_eds3_logic_op_enable;
    bool eds3_pass_inited = false;
    bool cur_eds3_blend_valid = false;
    uint32_t cur_eds3_rt_blend[8];
    VkBool32 cur_eds3_enables[8];
    VkColorBlendEquationEXT cur_eds3_eqs[8];
    bool cur_eds3_cmask_valid = false;
    uint32_t cur_eds3_eff_cmask = 0u;
    int cur_eds3_dclamp = -1;
    int cur_eds3_a2c = -1;
    uint32_t prev_dyn_cp_flags = UINT32_MAX;
    uint32_t prev_dyn_frag_mask = UINT32_MAX;
    uint32_t prev_dyn_topo = UINT32_MAX;
    uint64_t prev_dyn_gs_va = UINT64_MAX;
    uint32_t cur_eds3_cp_flags = UINT32_MAX;
    uint32_t cur_eds3_frag_mask = UINT32_MAX;
    uint32_t cur_dyn_df = UINT32_MAX;
    uint32_t cur_dyn_st = UINT32_MAX;
    uint32_t cur_dyn_topo = UINT32_MAX;
    uint32_t cur_vi_regs[kMaxVtxAttribs];
    uint32_t cur_vi_stride[kMaxVbStreams];
    uint32_t cur_vi_div[kMaxVbStreams];
    uint16_t cur_vi_inst = 0xFFFFu;
    uint16_t cur_vi_en = 0xFFFFu;
    uint32_t cur_vi_gen = 0u;
    uint32_t cur_dyn_state_gen = 0u;
    const DrawRenderState* cur_state_ptr = nullptr;
    bool cur_vi_valid = false;
    bool cur_vi_empty = false;
    const bool has_rejected = (dbg_state_ != nullptr && dbg_state_->HasRejectedShaders());
    if (dyn13 && draw_res == nullptr) {
        ctx_->CmdSetCullMode(cb, VK_CULL_MODE_NONE);
        ctx_->CmdSetFrontFace(cb, VK_FRONT_FACE_COUNTER_CLOCKWISE);
        ctx_->CmdSetDepthTestEnable(cb, VK_FALSE);
        ctx_->CmdSetDepthWriteEnable(cb, VK_FALSE);
        ctx_->CmdSetDepthCompareOp(cb, VK_COMPARE_OP_ALWAYS);
        ctx_->CmdSetDepthBiasEnable(cb, VK_FALSE);
        ctx_->CmdSetStencilTestEnable(cb, VK_FALSE);
        ctx_->CmdSetStencilOp(cb, VK_STENCIL_FACE_FRONT_AND_BACK,
                              VK_STENCIL_OP_KEEP, VK_STENCIL_OP_KEEP, VK_STENCIL_OP_KEEP, VK_COMPARE_OP_ALWAYS);
        ctx_->CmdSetPrimitiveTopology(cb, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST);
        ctx_->CmdSetPrimitiveRestartEnable(cb, VK_FALSE);
        cur_dyn_df = 0x00000070u; // cull=0, ff=CCW, dt=0, dw=0, cmp=ALWAYS(7), bias=0
        cur_dyn_st = 0u;
        cur_dyn_topo = 4u;
    }

    uint8_t* desc_cpu = desc_buf_.MappedBase() + desc_slot_off;
    const uint32_t buf_idx = 0;
    const size_t ubo_dsz = ctx_->desc_buf_props.uniformBufferDescriptorSize;
    const size_t ssbo_dsz = ctx_->desc_buf_props.storageBufferDescriptorSize;
    const size_t cis_dsz = ctx_->desc_buf_props.combinedImageSamplerDescriptorSize;
    static_assert(Worker::kBufCacheSize == PrivateWorkerDescCache::kBufSets * 2u);
    static_assert(Worker::kCisCacheSize == PrivateWorkerDescCache::kCisSets * 2u);
    const bool use_buf_cache = (priv_dc != nullptr && ubo_dsz <= 32u && ssbo_dsz <= 32u);
    const bool use_cis_cache = (priv_dc != nullptr && cis_dsz <= 96u);
    const uint32_t cis_epoch = (desc_cache_epoch_ ^ (tex_cache_.ViewDestroyEpoch() * 2654435761u)) | 1u;
    const VkSampler def_sampler = tex_cache_.DefaultSampler();

    uint32_t prev_pipe_id = 0;
    const shader::CompiledPipeline* prev_cp = nullptr;
    uint32_t local_pipe_ids[16]{};
    const shader::CompiledPipeline* local_pipe_ptrs[16]{};
    uint64_t bound_vb_off[kMaxVbStreams];
    uint16_t bound_vb_ssbo_mask = 0u;
    uint16_t bound_vb_bound_mask = 0u;
    uint32_t bound_vb_cnt = 0;
    uint32_t cur_vi_used_streams = 0u;
    uint64_t bound_ib_off = UINT64_MAX;
    VkBuffer bound_ib_buf = VK_NULL_HANDLE;
    VkIndexType bound_ib_type = VK_INDEX_TYPE_MAX_ENUM;
    const VkBuffer vtx_handle = vtx_ring_.Handle();
    const VkBuffer ssbo_handle = ssbo_pool_.Handle();
    if (draw_res == nullptr && ctx_->CmdBindVertexBuffers != nullptr && vtx_handle != VK_NULL_HANDLE) {
        const VkBuffer vbs_init[kMaxVbStreams]{
            vtx_handle, vtx_handle, vtx_handle, vtx_handle, vtx_handle, vtx_handle, vtx_handle, vtx_handle,
            vtx_handle, vtx_handle, vtx_handle, vtx_handle, vtx_handle, vtx_handle, vtx_handle, vtx_handle};
        const VkDeviceSize zero_offs[kMaxVbStreams]{};
        ctx_->CmdBindVertexBuffers(cb, 0, kMaxVbStreams, vbs_init, zero_offs);
        std::fill_n(bound_vb_off, kMaxVbStreams, 0ull);
        bound_vb_bound_mask = 0xFFFFu;
        bound_vb_cnt = kMaxVbStreams;
    }

    const uint32_t base_global_di = (global_first_draw != 0 ? global_first_draw : pass.first_draw);
    const bool use_packed_desc = !draw_desc_off_.empty();
    const uint32_t desc_off_cnt = static_cast<uint32_t>(draw_desc_off_.size());
    const uint32_t* const desc_off_ptr = draw_desc_off_.data();
    const bool bp_enabled = (frame_hot_cfg_.binding_plan_cache != 0u);
    const uint64_t def_ubo_va = DefaultUboVa();
    const auto inline_probe = EnsureInlineBufDescProbe(ctx_, def_ubo_va, ubo_ring_, ssbo_pool_, vtx_ring_);
    const bool use_inline_ubo = inline_probe.ubo_ok;
    const uint32_t inline_ubo_w3 = inline_probe.ubo_word3;
    const bool use_inline_ssbo = inline_probe.ssbo_ok;
    const uint32_t inline_ssbo_w3 = inline_probe.ssbo_word3;
    const DrawPacket* const cur_draws_ptr = (cur_draws_ != nullptr) ? cur_draws_->data() : nullptr;
    const DrawResources* const cur_draw_res_ptr = (cur_draw_res_ != nullptr) ? cur_draw_res_->data() : nullptr;
    const uint32_t* const db_off_ptr = draw_bound_off_.data();
    const uint16_t* const db_cnt_ptr = draw_bound_cnt_.data();
    const size_t db_sz = draw_bound_off_.size();
    const DrawBoundSlot* const db_arena_ptr = draw_bound_arena_.data();
    const size_t bt_sz = draw_bindless_table_bases_.size();
    const uint64_t* const bt_ptr = draw_bindless_table_bases_.data();
    const size_t ma_sz = mesh_args_off_.size();
    const uint64_t* const ma_ptr = mesh_args_off_.data();
    const VkBuffer mesh_arena_handle = mesh_arena_.Handle();
    auto fast_draw_bounds = [&](uint32_t di, uint32_t* out_cnt) -> const DrawBoundSlot* {
        if (di >= db_sz) {
            *out_cnt = 0u;
            return nullptr;
        }
        const uint32_t cnt = db_cnt_ptr[di];
        *out_cnt = cnt;
        return (cnt > 0u) ? (db_arena_ptr + db_off_ptr[di]) : nullptr;
    };
    const bool use_occ = (occ_subspans != nullptr && occ_subspan_cnt > 0u &&
                          occ_query_pool_ != VK_NULL_HANDLE &&
                          ctx_->CmdBeginQuery != nullptr && ctx_->CmdEndQuery != nullptr);
    uint32_t occ_i = 0u;
    bool occ_open = false;
    auto mark_occ_skip = [&]() {
        if (__builtin_expect(occ_open, 0)) {
            const uint32_t qs = occ_subspans[occ_i].qslot;
            if (qs < kMaxOccQueries) occ_qslot_state_[qs].fetch_or(2u, std::memory_order_relaxed);
        }
    };
    uint32_t local_bp_hits = 0u;
    uint32_t local_bp_bypasses = 0u;
    for (uint32_t i = 0; i < draw_count; ++i) {
        if (__builtin_expect(i + 2u < draw_count, 1)) {
            __builtin_prefetch(&draws[i + 2u], 0, 1);
            if (draw_res != nullptr) {
                const auto* pref_dr = reinterpret_cast<const char*>(&draw_res[i + 2u]);
                __builtin_prefetch(pref_dr, 0, 1);
                __builtin_prefetch(pref_dr + 64u, 0, 1);
            }
        }
        if (__builtin_expect(use_occ, 0)) {
            const uint32_t gdi = global_first_draw + i;
            if (occ_open && gdi >= occ_subspans[occ_i].end_draw) {
                const uint32_t qs = occ_subspans[occ_i].qslot;
                ctx_->CmdEndQuery(cb, occ_query_pool_, qs);
                if (qs < kMaxOccQueries) occ_qslot_state_[qs].fetch_or(1u, std::memory_order_release);
                occ_open = false;
                ++occ_i;
            }
            while (occ_i < occ_subspan_cnt && gdi >= occ_subspans[occ_i].end_draw) ++occ_i;
            if (!occ_open && occ_i < occ_subspan_cnt && gdi >= occ_subspans[occ_i].start_draw) {
                // Keep RDNA2 conservative ZPASS counting enabled: RADV already sets
                // PERFECT_ZPASS_COUNTS(1) unconditionally, whereas VK_QUERY_CONTROL_PRECISE_BIT
                // sets DISABLE_CONSERVATIVE_ZPASS_COUNTS(1) and stalls high-overdraw passes.
                const VkQueryControlFlags qflags = 0u;
                ctx_->CmdBeginQuery(cb, occ_query_pool_, occ_subspans[occ_i].qslot, qflags);
                occ_open = true;
            }
        }
        const DrawPacket& d = draws[i];
        if (__builtin_expect(has_rejected, 0) && dbg_state_->IsShaderRejected(d.vs_gpu_va, d.fs_gpu_va)) { mark_occ_skip(); continue; }
        const DrawResources* dr = (draw_res != nullptr) ? &draw_res[i] : nullptr;
        VkPipeline want_pipe = d.pipeline_id == 0 && pass.zeta_va == 0 && pass.HasAnyColorRt()
                                   ? color_only_pipeline_ : pipeline_;
        VkPipelineLayout want_layout = pipe_layout_;
        const shader::CompiledPipeline* cp = nullptr;
        if (d.pipeline_id > 0) {
            if (d.pipeline_id == prev_pipe_id) {
                cp = prev_cp;
            } else {
                const uint32_t pslot = d.pipeline_id & 15u;
                if (local_pipe_ids[pslot] == d.pipeline_id) {
                    cp = local_pipe_ptrs[pslot];
                } else {
                    cp = pipe_cache_.FindById(d.pipeline_id);
                    local_pipe_ids[pslot] = d.pipeline_id;
                    local_pipe_ptrs[pslot] = cp;
                }
                prev_pipe_id = d.pipeline_id;
                prev_cp = cp;
            }
            if (cp != nullptr) {
                if (cp->ptr_list_fill.valid || cp->is_compute || cp->pipeline == VK_NULL_HANDLE) {
                    if (cp->is_compute) {
                        shader::RecordDrawSkipComputeInGfx();
                        platform::Log("gpu_rec: WARN skipped compute pipeline id=%u in graphics draw", d.pipeline_id);
                    } else if (cp->pipeline == VK_NULL_HANDLE && !cp->ptr_list_fill.valid) {
                        shader::RecordAsyncDeferredDraw();
                        shader::RecordDrawSkipZeroPipeline();
                    }
                    mark_occ_skip();
                    continue;
                }
                want_pipe = cp->pipeline;
                want_layout = cp->layout;
            }
        } else if (d.vs_gpu_va != 0 || d.fs_gpu_va != 0) {
            // Skip Switch 2 draws whose shader failed to compile instead of drawing a fallback test triangle.
            shader::RecordDrawSkipFailedShader();
            mark_occ_skip();
            continue;
        }
        const uint32_t global_di = base_global_di + i;
        const uint32_t d_desc_off = use_packed_desc
                                        ? ((global_di < desc_off_cnt) ? desc_off_ptr[global_di] : UINT32_MAX)
                                        : d.descriptor_offset;
        const size_t d_need_sz = (cp != nullptr) ? cp->desc_set_size : desc_set_size_;
        if (__builtin_expect(d_desc_off == UINT32_MAX || static_cast<size_t>(d_desc_off) + d_need_sz > desc_half_cap, 0)) {
            desc_skip_draws_.fetch_add(1, std::memory_order_relaxed);
            shader::RecordDrawSkipDescOverflow();
            mark_occ_skip();
            continue;
        }
        if (__builtin_expect(!use_packed_desc, 0)) {
            if (cp != nullptr && cp->desc_set_size > desc_stride_) {
                shader::RecordDrawSkipDescStride();
                mark_occ_skip();
                continue;
            }
            if (!desc_buf_.EnsureRangeCommitted(desc_slot_off + d_desc_off, d_need_sz)) {
                desc_skip_draws_.fetch_add(1, std::memory_order_relaxed);
                shader::RecordDrawSkipDescUncommitted();
                mark_occ_skip();
                continue;
            }
        }
        if (dr != nullptr) {
            const uint32_t want_df = d.draw_flags & 0x00000BF6u;
            const bool state_changed = (dr->state == nullptr || dr->state != cur_state_ptr);
            const uint32_t want_cp_flags = (cp != nullptr)
                ? ((cp->has_fs ? 1u : 0u) |
                   (cp->is_mesh_emul ? 2u : 0u) |
                   (cp->uses_split_sets ? 4u : 0u) |
                   (cp->has_tess ? 8u : 0u) |
                   ((cp->mesh_prim_verts >= 3u ? 3u : cp->mesh_prim_verts) << 4))
                : 0x80000000u;
            const uint32_t want_frag_mask = (cp != nullptr) ? cp->frag_color_mask : 0xFFFFFFFFu;
            const bool non_mesh_topo = (cp == nullptr || (!cp->is_mesh_emul && !cp->has_tess));
            if (__builtin_expect(!static_dyn_inited || state_changed ||
                                 want_cp_flags != prev_dyn_cp_flags || want_frag_mask != prev_dyn_frag_mask ||
                                 want_df != cur_dyn_df || (non_mesh_topo && d.topology != prev_dyn_topo) ||
                                 dr->gs_gpu_va != prev_dyn_gs_va, 0)) {
            const DrawRenderState& st = dr->State();
            if (__builtin_expect(!static_dyn_inited, 0)) {
                static_dyn_inited = true;
                if (ctx_->CmdSetBlendConstants != nullptr) {
                    ctx_->CmdSetBlendConstants(cb, st.blend_const);
                    cur_bc[0] = st.blend_const[0]; cur_bc[1] = st.blend_const[1];
                    cur_bc[2] = st.blend_const[2]; cur_bc[3] = st.blend_const[3];
                }
                if (ctx_->CmdSetDepthBias != nullptr) {
                    ctx_->CmdSetDepthBias(cb, st.depth_bias_const, st.depth_bias_clamp, st.depth_bias_slope);
                    cur_db[0] = st.depth_bias_const; cur_db[1] = st.depth_bias_clamp; cur_db[2] = st.depth_bias_slope;
                }
                if (ctx_->CmdSetStencilCompareMask != nullptr) {
                    if (st.stencil_front_cmp_mask == st.stencil_back_cmp_mask) {
                        ctx_->CmdSetStencilCompareMask(cb, VK_STENCIL_FACE_FRONT_AND_BACK, st.stencil_front_cmp_mask);
                    } else {
                        ctx_->CmdSetStencilCompareMask(cb, VK_STENCIL_FACE_FRONT_BIT, st.stencil_front_cmp_mask);
                        ctx_->CmdSetStencilCompareMask(cb, VK_STENCIL_FACE_BACK_BIT, st.stencil_back_cmp_mask);
                    }
                    cur_s_fcmp = st.stencil_front_cmp_mask;
                    cur_s_bcmp = st.stencil_back_cmp_mask;
                }
                if (ctx_->CmdSetStencilWriteMask != nullptr) {
                    if (st.stencil_front_write_mask == st.stencil_back_write_mask) {
                        ctx_->CmdSetStencilWriteMask(cb, VK_STENCIL_FACE_FRONT_AND_BACK, st.stencil_front_write_mask);
                    } else {
                        ctx_->CmdSetStencilWriteMask(cb, VK_STENCIL_FACE_FRONT_BIT, st.stencil_front_write_mask);
                        ctx_->CmdSetStencilWriteMask(cb, VK_STENCIL_FACE_BACK_BIT, st.stencil_back_write_mask);
                    }
                    cur_s_fwr = st.stencil_front_write_mask;
                    cur_s_bwr = st.stencil_back_write_mask;
                }
                if (ctx_->CmdSetStencilReference != nullptr) {
                    if (st.stencil_front_ref == st.stencil_back_ref) {
                        ctx_->CmdSetStencilReference(cb, VK_STENCIL_FACE_FRONT_AND_BACK, st.stencil_front_ref);
                    } else {
                        ctx_->CmdSetStencilReference(cb, VK_STENCIL_FACE_FRONT_BIT, st.stencil_front_ref);
                        ctx_->CmdSetStencilReference(cb, VK_STENCIL_FACE_BACK_BIT, st.stencil_back_ref);
                    }
                    cur_s_fref = st.stencil_front_ref;
                    cur_s_bref = st.stencil_back_ref;
                }
            }
            if (__builtin_expect(state_changed, 0)) {
                if (!vp_set || !sc_set || st.dyn_state_gen == 0u || st.dyn_state_gen != cur_dyn_state_gen) {
                    cur_dyn_state_gen = st.dyn_state_gen;
                    if (st.has_viewport) {
                        VkViewport want_vp{st.vp_x * swap_sx, st.vp_y * swap_sy,
                                           st.vp_w * swap_sx, st.vp_h * swap_sy,
                                           st.vp_min_z, st.vp_max_z};
                        if (st.vp_transform_enabled == 0u) {
                            // Keep viewport and render_area push constants within RDNA2 limits
                            // (maxViewportDimensions = 16384, 15-bit scissor). With PositionPass
                            // ndc = 2*pos/ra - 1, clamping both identically preserves exact pixels.
                            const uint32_t dev_max_vp_w = ctx_->props.limits.maxViewportDimensions[0] > 0u
                                                              ? ctx_->props.limits.maxViewportDimensions[0]
                                                              : 16384u;
                            const uint32_t dev_max_vp_h = ctx_->props.limits.maxViewportDimensions[1] > 0u
                                                              ? ctx_->props.limits.maxViewportDimensions[1]
                                                              : 16384u;
                            const float max_vp_w = static_cast<float>(std::min(dev_max_vp_w, 16383u));
                            const float max_vp_h = static_cast<float>(std::min(dev_max_vp_h, 16383u));
                            if (want_vp.width > max_vp_w) want_vp.width = max_vp_w;
                            else if (want_vp.width < -max_vp_w) want_vp.width = -max_vp_w;
                            if (want_vp.height > max_vp_h) want_vp.height = max_vp_h;
                            else if (want_vp.height < -max_vp_h) want_vp.height = -max_vp_h;
                        }
                        if (!vp_set || std::memcmp(&want_vp, &cur_vp, sizeof(VkViewport)) != 0) {
                            ctx_->CmdSetViewport(cb, 0, 1, &want_vp);
                            cur_vp = want_vp;
                            vp_set = true;
                        }
                    } else if (!vp_set) {
                        ctx_->CmdSetViewport(cb, 0, 1, &cur_vp);
                        vp_set = true;
                    }
                    if (st.has_scissor) {
                        // Clamp to 15-bit [0..16383] so RDNA2 PA_SC_WINDOW_SCISSOR never wraps
                        // (32768 & 0x7FFF == 0 silently clips the entire pass to empty).
                        constexpr int32_t kMaxScCoord = 16383;
                        int32_t ox, oy;
                        uint32_t ew, eh;
                        if (__builtin_expect(swap_sx == 1.0f && swap_sy == 1.0f, 1)) {
                            ox = (st.sc_x <= 0) ? 0 : ((st.sc_x >= kMaxScCoord) ? kMaxScCoord : st.sc_x);
                            oy = (st.sc_y <= 0) ? 0 : ((st.sc_y >= kMaxScCoord) ? kMaxScCoord : st.sc_y);
                            const uint32_t max_ew = (ox < kMaxScCoord) ? static_cast<uint32_t>(kMaxScCoord - ox) : 0u;
                            const uint32_t max_eh = (oy < kMaxScCoord) ? static_cast<uint32_t>(kMaxScCoord - oy) : 0u;
                            ew = (st.sc_w >= max_ew) ? max_ew : st.sc_w;
                            eh = (st.sc_h >= max_eh) ? max_eh : st.sc_h;
                        } else {
                            const double raw_ox = static_cast<double>(st.sc_x) * static_cast<double>(swap_sx);
                            const double raw_oy = static_cast<double>(st.sc_y) * static_cast<double>(swap_sy);
                            const double raw_ew = static_cast<double>(st.sc_w) * static_cast<double>(swap_sx) + 0.5;
                            const double raw_eh = static_cast<double>(st.sc_h) * static_cast<double>(swap_sy) + 0.5;
                            ox = (raw_ox <= 0.0) ? 0
                               : (raw_ox >= static_cast<double>(kMaxScCoord) ? kMaxScCoord : static_cast<int32_t>(raw_ox));
                            oy = (raw_oy <= 0.0) ? 0
                               : (raw_oy >= static_cast<double>(kMaxScCoord) ? kMaxScCoord : static_cast<int32_t>(raw_oy));
                            const double max_ew = static_cast<double>(kMaxScCoord - ox);
                            const double max_eh = static_cast<double>(kMaxScCoord - oy);
                            ew = (raw_ew <= 0.0) ? 0u
                               : (raw_ew >= max_ew ? static_cast<uint32_t>(kMaxScCoord - ox) : static_cast<uint32_t>(raw_ew));
                            eh = (raw_eh <= 0.0) ? 0u
                               : (raw_eh >= max_eh ? static_cast<uint32_t>(kMaxScCoord - oy) : static_cast<uint32_t>(raw_eh));
                        }
                        VkRect2D want_sc{{ox, oy}, {ew, eh}};
                        if (!sc_set || want_sc.offset.x != cur_sc.offset.x || want_sc.offset.y != cur_sc.offset.y ||
                            want_sc.extent.width != cur_sc.extent.width || want_sc.extent.height != cur_sc.extent.height) {
                            ctx_->CmdSetScissor(cb, 0, 1, &want_sc);
                            cur_sc = want_sc;
                            cur_sc_is_full = (want_sc.offset.x == 0 && want_sc.offset.y == 0 &&
                                              want_sc.extent.width == vp_w && want_sc.extent.height == vp_h);
                            sc_set = true;
                        }
                    } else if (!sc_set || !cur_sc_is_full) {
                        VkRect2D full_sc{{0, 0}, {vp_w, vp_h}};
                        ctx_->CmdSetScissor(cb, 0, 1, &full_sc);
                        cur_sc = full_sc;
                        cur_sc_is_full = true;
                        sc_set = true;
                    }
                    if (ctx_->CmdSetBlendConstants != nullptr &&
                        (st.blend_const[0] != cur_bc[0] || st.blend_const[1] != cur_bc[1] ||
                         st.blend_const[2] != cur_bc[2] || st.blend_const[3] != cur_bc[3])) {
                        ctx_->CmdSetBlendConstants(cb, st.blend_const);
                        cur_bc[0] = st.blend_const[0];
                        cur_bc[1] = st.blend_const[1];
                        cur_bc[2] = st.blend_const[2];
                        cur_bc[3] = st.blend_const[3];
                    }
                    if (ctx_->CmdSetDepthBias != nullptr &&
                        (st.depth_bias_const != cur_db[0] || st.depth_bias_clamp != cur_db[1] ||
                         st.depth_bias_slope != cur_db[2])) {
                        ctx_->CmdSetDepthBias(cb, st.depth_bias_const, st.depth_bias_clamp, st.depth_bias_slope);
                        cur_db[0] = st.depth_bias_const;
                        cur_db[1] = st.depth_bias_clamp;
                        cur_db[2] = st.depth_bias_slope;
                    }
                }
                if (pass_zeta_has_stencil && (st.stencil_state & 1u) != 0u) {
                    if (ctx_->CmdSetStencilCompareMask != nullptr) {
                        if (st.stencil_front_cmp_mask != cur_s_fcmp) {
                            ctx_->CmdSetStencilCompareMask(cb, VK_STENCIL_FACE_FRONT_BIT, st.stencil_front_cmp_mask);
                            cur_s_fcmp = st.stencil_front_cmp_mask;
                        }
                        if (st.stencil_back_cmp_mask != cur_s_bcmp) {
                            ctx_->CmdSetStencilCompareMask(cb, VK_STENCIL_FACE_BACK_BIT, st.stencil_back_cmp_mask);
                            cur_s_bcmp = st.stencil_back_cmp_mask;
                        }
                    }
                    if (ctx_->CmdSetStencilWriteMask != nullptr) {
                        if (st.stencil_front_write_mask != cur_s_fwr) {
                            ctx_->CmdSetStencilWriteMask(cb, VK_STENCIL_FACE_FRONT_BIT, st.stencil_front_write_mask);
                            cur_s_fwr = st.stencil_front_write_mask;
                        }
                        if (st.stencil_back_write_mask != cur_s_bwr) {
                            ctx_->CmdSetStencilWriteMask(cb, VK_STENCIL_FACE_BACK_BIT, st.stencil_back_write_mask);
                            cur_s_bwr = st.stencil_back_write_mask;
                        }
                    }
                    if (ctx_->CmdSetStencilReference != nullptr) {
                        if (st.stencil_front_ref != cur_s_fref) {
                            ctx_->CmdSetStencilReference(cb, VK_STENCIL_FACE_FRONT_BIT, st.stencil_front_ref);
                            cur_s_fref = st.stencil_front_ref;
                        }
                        if (st.stencil_back_ref != cur_s_bref) {
                            ctx_->CmdSetStencilReference(cb, VK_STENCIL_FACE_BACK_BIT, st.stencil_back_ref);
                            cur_s_bref = st.stencil_back_ref;
                        }
                    }
                }
                if (dyn13) {
                    const uint32_t want_st = pass_zeta_has_stencil ? (st.stencil_state & 0x01FFFFFFu) : 0u;
                    if (want_st != cur_dyn_st) {
                        const bool first_st = (cur_dyn_st == UINT32_MAX);
                        if (first_st || ((want_st ^ cur_dyn_st) & 1u)) {
                            ctx_->CmdSetStencilTestEnable(cb, (want_st & 1u) ? VK_TRUE : VK_FALSE);
                        }
                        if ((want_st & 1u) != 0u) {
                            const uint32_t f = (want_st >> 1) & 0xFFFu;
                            const uint32_t b = (want_st >> 13) & 0xFFFu;
                            const uint32_t pf = (cur_dyn_st >> 1) & 0xFFFu;
                            const uint32_t pb = (cur_dyn_st >> 13) & 0xFFFu;
                            if (first_st || !(cur_dyn_st & 1u) || f != pf) {
                                ctx_->CmdSetStencilOp(cb, VK_STENCIL_FACE_FRONT_BIT,
                                                      static_cast<VkStencilOp>(f & 7u),
                                                      static_cast<VkStencilOp>((f >> 6) & 7u),
                                                      static_cast<VkStencilOp>((f >> 3) & 7u),
                                                      static_cast<VkCompareOp>((f >> 9) & 7u));
                            }
                            if (first_st || !(cur_dyn_st & 1u) || b != pb) {
                                ctx_->CmdSetStencilOp(cb, VK_STENCIL_FACE_BACK_BIT,
                                                      static_cast<VkStencilOp>(b & 7u),
                                                      static_cast<VkStencilOp>((b >> 6) & 7u),
                                                      static_cast<VkStencilOp>((b >> 3) & 7u),
                                                      static_cast<VkCompareOp>((b >> 9) & 7u));
                            }
                        } else if (first_st) {
                            ctx_->CmdSetStencilOp(cb, VK_STENCIL_FACE_FRONT_AND_BACK,
                                                  VK_STENCIL_OP_KEEP, VK_STENCIL_OP_KEEP,
                                                  VK_STENCIL_OP_KEEP, VK_COMPARE_OP_ALWAYS);
                        }
                        cur_dyn_st = want_st;
                    }
                }
                cur_state_ptr = dr->state;
            }
            if (__builtin_expect(dyn_vi && cp != nullptr &&
                                 (cp->is_mesh_emul ? (cur_vi_valid || (cur_vi_empty != cp->uses_split_sets))
                                                   : (state_changed || !cur_vi_valid)), 0)) {
                if (__builtin_expect(cp->is_mesh_emul, 0)) {
                    if (cp->uses_split_sets) {
                        if (!cur_vi_empty) {
                            ctx_->CmdSetVertexInputEXT(cb, 0u, nullptr, 0u, nullptr);
                            cur_vi_empty = true;
                        }
                    } else {
                        cur_vi_empty = false;
                    }
                    cur_vi_valid = false;
                    cur_vi_gen = 0u;
                    cur_vi_used_streams = 0u;
                } else if ((state_changed || !cur_vi_valid) &&
                           !(cur_vi_valid && st.vi_gen != 0u && st.vi_gen == cur_vi_gen) &&
                           (!cur_vi_valid || st.vb_instanced_mask != cur_vi_inst ||
                            st.vb_enabled_mask != cur_vi_en ||
                            std::memcmp(st.vtx_attrib_regs, cur_vi_regs, sizeof(cur_vi_regs)) != 0 ||
                            std::memcmp(st.vb_stride, cur_vi_stride, sizeof(cur_vi_stride)) != 0 ||
                            std::memcmp(st.vb_divisor, cur_vi_div, sizeof(cur_vi_div)) != 0)) {
                    VkVertexInputBindingDescription2EXT v_bindings[kMaxVbStreams];
                    VkVertexInputAttributeDescription2EXT v_attribs[kMaxVtxAttribs];
                    uint32_t bind_cnt = 0;
                    uint32_t attr_cnt = 0;
                    uint32_t used_streams = 0;
                    const uint16_t en_mask = st.vb_enabled_mask;
                    for (uint32_t a = 0; a < kMaxVtxAttribs; ++a) {
                        const uint32_t reg = st.vtx_attrib_regs[a];
                        if (reg == 0u || ((reg >> 6) & 1u) != 0u) continue;
                        const uint32_t buf = reg & 0x1Fu;
                        if (buf >= kMaxVbStreams || (en_mask & (1u << buf)) == 0u) continue;
                        const VkFormat fmt = tegra::DecodeMaxwellVertexFormat((reg >> 21) & 0x3Fu, (reg >> 27) & 7u);
                        if (fmt == VK_FORMAT_UNDEFINED) continue;
                        auto& ad = v_attribs[attr_cnt++];
                        ad.sType = VK_STRUCTURE_TYPE_VERTEX_INPUT_ATTRIBUTE_DESCRIPTION_2_EXT;
                        ad.pNext = nullptr;
                        ad.location = a;
                        ad.binding = buf;
                        ad.format = fmt;
                        ad.offset = (reg >> 7) & 0x3FFFu;
                        used_streams |= (1u << buf);
                    }
                    uint32_t us = used_streams;
                    while (us != 0u) {
                        const uint32_t s = static_cast<uint32_t>(__builtin_ctz(us));
                        us &= us - 1u;
                        auto& bd = v_bindings[bind_cnt++];
                        bd.sType = VK_STRUCTURE_TYPE_VERTEX_INPUT_BINDING_DESCRIPTION_2_EXT;
                        bd.pNext = nullptr;
                        bd.binding = s;
                        const bool inst = ((st.vb_instanced_mask & (1u << s)) != 0u);
                        uint32_t eff_stride = st.vb_stride[s];
                        uint32_t eff_div = inst ? st.vb_divisor[s] : 1u;
                        if (inst && eff_div == 0u) {
                            if (!ctx_->has_vertex_attribute_zero_divisor) {
                                eff_stride = 0u;
                                eff_div = 1u;
                            }
                        } else if (inst && eff_div > 1u && !ctx_->has_vertex_attribute_divisor) {
                            eff_div = 1u;
                        }
                        bd.stride = eff_stride;
                        bd.inputRate = inst ? VK_VERTEX_INPUT_RATE_INSTANCE : VK_VERTEX_INPUT_RATE_VERTEX;
                        bd.divisor = eff_div;
                    }
                    ctx_->CmdSetVertexInputEXT(cb, bind_cnt, bind_cnt > 0u ? v_bindings : nullptr,
                                               attr_cnt, attr_cnt > 0u ? v_attribs : nullptr);
                    std::memcpy(cur_vi_regs, st.vtx_attrib_regs, sizeof(cur_vi_regs));
                    std::memcpy(cur_vi_stride, st.vb_stride, sizeof(cur_vi_stride));
                    std::memcpy(cur_vi_div, st.vb_divisor, sizeof(cur_vi_div));
                    cur_vi_inst = st.vb_instanced_mask;
                    cur_vi_en = st.vb_enabled_mask;
                    cur_vi_gen = st.vi_gen;
                    cur_vi_valid = true;
                    cur_vi_empty = false;
                    cur_vi_used_streams = used_streams;
                }
            }
            if (dyn13) {
                if (want_df != cur_dyn_df) {
                    const uint32_t diff = (cur_dyn_df == UINT32_MAX) ? 0xFFFFFFFFu : (want_df ^ cur_dyn_df);
                    if (diff & 0x180u) ctx_->CmdSetCullMode(cb, static_cast<VkCullModeFlags>((want_df >> 7) & 3u));
                    if (diff & 0x200u) ctx_->CmdSetFrontFace(cb, ((want_df >> 9) & 1u) ? VK_FRONT_FACE_CLOCKWISE : VK_FRONT_FACE_COUNTER_CLOCKWISE);
                    if (diff & 0x002u) ctx_->CmdSetDepthTestEnable(cb, (want_df & 2u) ? VK_TRUE : VK_FALSE);
                    if (diff & 0x004u) ctx_->CmdSetDepthWriteEnable(cb, (want_df & 4u) ? VK_TRUE : VK_FALSE);
                    if (diff & 0x070u) ctx_->CmdSetDepthCompareOp(cb, static_cast<VkCompareOp>((want_df >> 4) & 7u));
                    if (diff & 0x800u) ctx_->CmdSetDepthBiasEnable(cb, (want_df & 0x800u) ? VK_TRUE : VK_FALSE);
                    cur_dyn_df = want_df;
                }
                if ((cp == nullptr || (!cp->is_mesh_emul && !cp->has_tess)) && dr->gs_gpu_va == 0) {
                    const uint32_t eff_topo = (d.topology == 14u) ? 4u : d.topology;
                    if (eff_topo != cur_dyn_topo) {
                        const VkPrimitiveTopology vtopo = tegra::DecodeMaxwellTopology(eff_topo);
                        ctx_->CmdSetPrimitiveTopology(cb, vtopo);
                        ctx_->CmdSetPrimitiveRestartEnable(
                            cb, (vtopo == VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP ||
                                 vtopo == VK_PRIMITIVE_TOPOLOGY_LINE_STRIP)
                                    ? VK_TRUE
                                    : VK_FALSE);
                        cur_dyn_topo = eff_topo;
                    }
                } else if (cp != nullptr && cp->is_mesh_emul && cp->uses_split_sets) {
                    const uint32_t m_topo = (cp->mesh_prim_verts == 1u) ? 0u
                                            : ((cp->mesh_prim_verts == 2u) ? 1u : 4u);
                    if (m_topo != cur_dyn_topo) {
                        const VkPrimitiveTopology vtopo = (m_topo == 0u) ? VK_PRIMITIVE_TOPOLOGY_POINT_LIST
                                                          : ((m_topo == 1u) ? VK_PRIMITIVE_TOPOLOGY_LINE_LIST
                                                                            : VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST);
                        ctx_->CmdSetPrimitiveTopology(cb, vtopo);
                        ctx_->CmdSetPrimitiveRestartEnable(cb, VK_FALSE);
                        cur_dyn_topo = m_topo;
                    }
                } else {
                    cur_dyn_topo = UINT32_MAX;
                }
            }
            if (cp != nullptr) {
                if (__builtin_expect(!eds3_pass_inited, 0)) {
                    eds3_pass_inited = true;
                    if (eds3_pmode) ctx_->CmdSetPolygonModeEXT(cb, VK_POLYGON_MODE_FILL);
                    if (eds3_logic) ctx_->CmdSetLogicOpEnableEXT(cb, VK_FALSE);
                }
                if (eds3_dclamp && (cur_eds3_dclamp < 0 || state_changed)) {
                    const int want_dc = ((st.stencil_state >> 25) & 1u) ? 1 : 0;
                    if (want_dc != cur_eds3_dclamp) {
                        ctx_->CmdSetDepthClampEnableEXT(cb, want_dc ? VK_TRUE : VK_FALSE);
                        cur_eds3_dclamp = want_dc;
                    }
                }
                if (eds3_a2c && (cur_eds3_a2c < 0 || state_changed ||
                                 want_cp_flags != cur_eds3_cp_flags || want_frag_mask != cur_eds3_frag_mask)) {
                    const int want_a2c = (((st.stencil_state >> 26) & 1u) && cp->has_fs &&
                                          (cp->frag_color_mask & 0x8u) != 0u) ? 1 : 0;
                    if (want_a2c != cur_eds3_a2c) {
                        ctx_->CmdSetAlphaToCoverageEnableEXT(cb, want_a2c ? VK_TRUE : VK_FALSE);
                        cur_eds3_a2c = want_a2c;
                    }
                }
                if (eds3_blend && (!cur_eds3_blend_valid || state_changed)) {
                    bool en_diff = false;
                    bool eq_diff = false;
                    if (!cur_eds3_blend_valid) {
                        for (uint32_t ai = 0; ai < pass_att_cnt; ++ai) {
                            VkPipelineColorBlendAttachmentState tmp{};
                            tegra::UnpackRtBlend(st.rt_blend[ai], tmp);
                            const bool is_int = ((pass_int_rt_mask & (1u << ai)) != 0u);
                            cur_eds3_enables[ai] = is_int ? VK_FALSE : tmp.blendEnable;
                            cur_eds3_eqs[ai].srcColorBlendFactor = tmp.srcColorBlendFactor;
                            cur_eds3_eqs[ai].dstColorBlendFactor = tmp.dstColorBlendFactor;
                            cur_eds3_eqs[ai].colorBlendOp = tmp.colorBlendOp;
                            cur_eds3_eqs[ai].srcAlphaBlendFactor = tmp.srcAlphaBlendFactor;
                            cur_eds3_eqs[ai].dstAlphaBlendFactor = tmp.dstAlphaBlendFactor;
                            cur_eds3_eqs[ai].alphaBlendOp = tmp.alphaBlendOp;
                            cur_eds3_rt_blend[ai] = st.rt_blend[ai];
                        }
                        en_diff = true;
                        eq_diff = true;
                        cur_eds3_blend_valid = true;
                    } else {
                        for (uint32_t ai = 0; ai < pass_att_cnt; ++ai) {
                            if (st.rt_blend[ai] == cur_eds3_rt_blend[ai]) continue;
                            cur_eds3_rt_blend[ai] = st.rt_blend[ai];
                            VkPipelineColorBlendAttachmentState tmp{};
                            tegra::UnpackRtBlend(st.rt_blend[ai], tmp);
                            const bool is_int = ((pass_int_rt_mask & (1u << ai)) != 0u);
                            const VkBool32 want_en = is_int ? VK_FALSE : tmp.blendEnable;
                            if (want_en != cur_eds3_enables[ai]) {
                                cur_eds3_enables[ai] = want_en;
                                en_diff = true;
                            }
                            VkColorBlendEquationEXT want_eq{};
                            want_eq.srcColorBlendFactor = tmp.srcColorBlendFactor;
                            want_eq.dstColorBlendFactor = tmp.dstColorBlendFactor;
                            want_eq.colorBlendOp = tmp.colorBlendOp;
                            want_eq.srcAlphaBlendFactor = tmp.srcAlphaBlendFactor;
                            want_eq.dstAlphaBlendFactor = tmp.dstAlphaBlendFactor;
                            want_eq.alphaBlendOp = tmp.alphaBlendOp;
                            if (std::memcmp(&want_eq, &cur_eds3_eqs[ai], sizeof(want_eq)) != 0) {
                                cur_eds3_eqs[ai] = want_eq;
                                eq_diff = true;
                            }
                        }
                    }
                    if (en_diff) ctx_->CmdSetColorBlendEnableEXT(cb, 0, pass_att_cnt, cur_eds3_enables);
                    if (eq_diff) ctx_->CmdSetColorBlendEquationEXT(cb, 0, pass_att_cnt, cur_eds3_eqs);
                }
                if (eds3_cmask && (!cur_eds3_cmask_valid || state_changed || want_frag_mask != cur_eds3_frag_mask)) {
                    const uint32_t want_cm = st.color_mask_packed & cp->frag_color_mask;
                    if (!cur_eds3_cmask_valid || want_cm != cur_eds3_eff_cmask) {
                        VkColorComponentFlags masks[8]{};
                        for (uint32_t ai = 0; ai < pass_att_cnt; ++ai) {
                            masks[ai] = static_cast<VkColorComponentFlags>((want_cm >> (ai * 4u)) & 0xFu);
                        }
                        ctx_->CmdSetColorWriteMaskEXT(cb, 0, pass_att_cnt, masks);
                        cur_eds3_eff_cmask = want_cm;
                        cur_eds3_cmask_valid = true;
                    }
                }
                cur_eds3_cp_flags = want_cp_flags;
                cur_eds3_frag_mask = want_frag_mask;
            }
            prev_dyn_cp_flags = want_cp_flags;
            prev_dyn_frag_mask = want_frag_mask;
            if (non_mesh_topo) prev_dyn_topo = d.topology;
            prev_dyn_gs_va = dr->gs_gpu_va;
            }
        }
        if (want_pipe == VK_NULL_HANDLE) continue;
        const VkShaderStageFlags pstages =
            (cp != nullptr && cp->is_mesh_emul && !cp->uses_split_sets)
                ? static_cast<VkShaderStageFlags>(VK_SHADER_STAGE_ALL_GRAPHICS | VK_SHADER_STAGE_COMPUTE_BIT)
                : static_cast<VkShaderStageFlags>(VK_SHADER_STAGE_ALL_GRAPHICS);
        if (want_pipe != bound_pipe) {
            ctx_->CmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, want_pipe);
            bound_pipe = want_pipe;
            if (cp != nullptr && ctx_->CmdPushConstants != nullptr) {
                if (cp->uses_rescaling &&
                    (bound_pc0_kind != 1u || bound_pc0_stages != pstages)) {
                    struct { uint32_t w[6]; float down; } rc{{0, 0, 0, 0, 0, 0}, 1.0f};
                    ctx_->CmdPushConstants(cb, want_layout, pstages, 0, sizeof(rc), &rc);
                    if (pstages != bound_bt_stages) {
                        bound_bt_stages = 0u;
                        bound_bt_base[0] = UINT64_MAX;
                        bound_bt_base[1] = UINT64_MAX;
                    }
                    bound_pc0_kind = cp->uses_render_area ? 0u : 1u;
                    bound_pc0_stages = pstages;
                }
                if (cp->uses_render_area) {
                    const bool vp_off = (dr != nullptr && dr->State().vp_transform_enabled == 0u);
                    const float ra_w = (vp_off && cur_vp.width != 0.0f)
                                           ? std::fabs(cur_vp.width)
                                           : static_cast<float>(pass.width > 0 ? pass.width : kRtWidth);
                    const float ra_h = (vp_off && cur_vp.height != 0.0f)
                                           ? std::fabs(cur_vp.height)
                                           : static_cast<float>(pass.height > 0 ? pass.height : kRtHeight);
                    if (bound_pc0_kind != 2u || bound_pc0_stages != pstages ||
                        ra_w != bound_pc0_ra_w || ra_h != bound_pc0_ra_h) {
                        const float ra[4] = {ra_w, ra_h, 0.0f, 0.0f};
                        ctx_->CmdPushConstants(cb, want_layout, pstages, 0, sizeof(ra), ra);
                        if (pstages != bound_bt_stages) {
                            bound_bt_stages = 0u;
                            bound_bt_base[0] = UINT64_MAX;
                            bound_bt_base[1] = UINT64_MAX;
                        }
                        bound_pc0_kind = 2u;
                        bound_pc0_stages = pstages;
                        bound_pc0_ra_w = ra_w;
                        bound_pc0_ra_h = ra_h;
                    }
                }
            }
        }
        if (__builtin_expect(cp != nullptr && cp->bindless_table_count > 0u && ctx_->CmdPushConstants != nullptr, 0)) {
            const size_t bti = static_cast<size_t>(global_di) * 2u;
            const uint64_t bt0 = (bti < bt_sz) ? bt_ptr[bti] : 0ull;
            const uint64_t bt1 = (bti + 1u < bt_sz) ? bt_ptr[bti + 1u] : 0ull;
            if (pstages != bound_bt_stages || bt0 != bound_bt_base[0] || bt1 != bound_bt_base[1]) {
                const uint32_t btw[4] = {
                    static_cast<uint32_t>(bt0), static_cast<uint32_t>(bt0 >> 32),
                    static_cast<uint32_t>(bt1), static_cast<uint32_t>(bt1 >> 32),
                };
                ctx_->CmdPushConstants(cb, want_layout, pstages, 32u, 16u, btw);
                if (pstages != bound_pc0_stages) {
                    bound_pc0_kind = 0u;
                    bound_pc0_stages = 0u;
                    bound_pc0_ra_w = -1.0f;
                    bound_pc0_ra_h = -1.0f;
                }
                bound_bt_base[0] = bt0;
                bound_bt_base[1] = bt1;
                bound_bt_stages = pstages;
            }
        }
        const bool is_mesh_emul = (cp != nullptr && cp->is_mesh_emul);
        if (__builtin_expect(is_mesh_emul, 0)) {
            if (global_di >= mesh_allocs_.size() || mesh_allocs_[global_di].out_off == UINT64_MAX ||
                mesh_allocs_[global_di].groups == 0u || cp->mesh_cs_pipeline == VK_NULL_HANDLE) {
                mark_occ_skip();
                continue;
            }
        }
        const uint64_t safe_va = d.ubo_gpu_va != 0 ? d.ubo_gpu_va : def_ubo_va;
        const uint32_t safe_sz = d.ubo_size >= 128u ? d.ubo_size : 128u;
        uint32_t db_cnt = 0u;
        const DrawBoundSlot* db = (dr != nullptr) ? fast_draw_bounds(global_di, &db_cnt) : nullptr;
        uint32_t eff_desc_off = d_desc_off;
        bool reused_desc = false;
        uint64_t dset_hash = 0ull;
        const bool can_reuse_desc = (bp_enabled && priv_dc != nullptr && cp != nullptr && dr != nullptr &&
                                     !is_mesh_emul && use_packed_desc && cur_draws_ptr != nullptr && cur_draw_res_ptr != nullptr);
        if (!bp_enabled && worker != nullptr && cp != nullptr && dr != nullptr && use_packed_desc &&
            (i & 63u) == 0u) {
            ++local_bp_bypasses;
        }
        const DrawCbufBlock* const dr_cb = (dr != nullptr) ? dr->cbufs : nullptr;
        bool store_desc_cache = false;
        if (can_reuse_desc) {
            if (last_ds_pipe == d.pipeline_id && last_ds_draw_idx != UINT32_MAX &&
                dr_cb != nullptr && dr_cb == last_ds_cb && dr->tess == nullptr &&
                safe_va == last_ds_safe_va && safe_sz == last_ds_safe_sz &&
                cp->resolve_binding_indices.empty() && cp->extra_array_slot_count == 0u) {
                eff_desc_off = last_ds_off;
                reused_desc = true;
            } else if (priv_dc->reuse_skip_rem > 0u) {
                if (--priv_dc->reuse_skip_rem == 0u) {
                    priv_dc->reuse_probe_rem = 8u;
                    priv_dc->reuse_probe_hits = 0u;
                }
            } else if (use_inline_ubo && use_inline_ssbo && cp->resolve_binding_indices.empty() &&
                       cp->extra_array_slot_count == 0u && cp->bindings.size() <= 3u) {
                // Writing <=3 inline RADV descriptors (~3-9 ns) beats hashing/probing PrivateWorkerDescCache.
            } else {
            store_desc_cache = true;
            auto match_desc = [&](uint32_t cdi) -> bool {
                const auto& cd = cur_draws_ptr[cdi];
                if (cd.pipeline_id != d.pipeline_id) return false;
                const auto& cdr = cur_draw_res_ptr[cdi];
                const uint64_t csafe_va = cd.ubo_gpu_va != 0 ? cd.ubo_gpu_va : def_ubo_va;
                const uint32_t csafe_sz = cd.ubo_size >= 128u ? cd.ubo_size : 128u;
                uint32_t cdb_cnt = 0u;
                const DrawBoundSlot* cdb = fast_draw_bounds(cdi, &cdb_cnt);
                for (uint8_t bi_u8 : cp->resolve_binding_indices) {
                    const size_t bi = bi_u8;
                    const uint64_t a0 = (db != nullptr && bi < db_cnt) ? db[bi].a : 0ull;
                    const uint64_t b0 = (db != nullptr && bi < db_cnt) ? db[bi].b : 0ull;
                    const uint64_t a1 = (cdb != nullptr && bi < cdb_cnt) ? cdb[bi].a : 0ull;
                    const uint64_t b1 = (cdb != nullptr && bi < cdb_cnt) ? cdb[bi].b : 0ull;
                    if (a0 != a1 || b0 != b1) return false;
                    if (a0 == 0ull && (safe_va != csafe_va || safe_sz != csafe_sz)) {
                        const uint8_t bt = cp->bindings[bi].type;
                        if (bt == 1u || bt == 4u || bt == 5u) return false;
                    }
                }
                if (__builtin_expect(cp->extra_array_slot_count > 0u, 0)) {
                    const uint32_t nb_base = static_cast<uint32_t>(
                        cp->bindings.size() < kMaxShaderBindings ? cp->bindings.size() : kMaxShaderBindings);
                    if (db_cnt != cdb_cnt) return false;
                    for (uint32_t ei = nb_base; ei < db_cnt; ++ei) {
                        if (db[ei].a != cdb[ei].a || db[ei].b != cdb[ei].b) return false;
                    }
                }
                const DrawCbufBlock* const cdr_cb = cdr.cbufs;
                if (!(dr_cb != nullptr && dr_cb == cdr_cb && dr->tess == nullptr && cdr.tess == nullptr &&
                      safe_va == csafe_va && safe_sz == csafe_sz)) {
                    for (uint8_t bi_u8 : cp->ubo_binding_indices) {
                        const auto& b = cp->bindings[bi_u8];
                        uint64_t uva = safe_va, cuva = csafe_va;
                        uint32_t usz = safe_sz, cusz = csafe_sz;
                        if (b.cbuf_index < 18u) {
                            const uint32_t st_idx = shader::StageMaskToCbufStage(b.stage_mask);
                            const auto sa = dr->GetCbufSlot(st_idx, b.cbuf_index);
                            if (sa.has_valid && sa.host_va != 0ull) { uva = sa.host_va; usz = sa.size; }
                            const auto sb = cdr.GetCbufSlot(st_idx, b.cbuf_index);
                            if (sb.has_valid && sb.host_va != 0ull) { cuva = sb.host_va; cusz = sb.size; }
                        }
                        if (uva != cuva || usz != cusz) return false;
                    }
                }
                return true;
            };
            if (last_ds_pipe == d.pipeline_id && last_ds_draw_idx != UINT32_MAX && match_desc(last_ds_draw_idx)) {
                eff_desc_off = last_ds_off;
                reused_desc = true;
            } else {
                uint64_t h;
                if (dr_cb != nullptr && dr_cb == last_ubo_cb && d.pipeline_id == last_ubo_pipe &&
                    dr->tess == nullptr && safe_va == last_ubo_safe_va && safe_sz == last_ubo_safe_sz) {
                    h = last_ubo_hash;
                } else {
                    h = static_cast<uint64_t>(d.pipeline_id) * 0x9e3779b97f4a7c15ull;
                    for (uint8_t bi_u8 : cp->ubo_binding_indices) {
                        const auto& b = cp->bindings[bi_u8];
                        uint64_t uva = safe_va;
                        uint32_t usz = safe_sz;
                        if (b.cbuf_index < 18u) {
                            const uint32_t st_idx = shader::StageMaskToCbufStage(b.stage_mask);
                            const auto sa = dr->GetCbufSlot(st_idx, b.cbuf_index);
                            if (sa.has_valid && sa.host_va != 0ull) { uva = sa.host_va; usz = sa.size; }
                        }
                        h ^= (uva ^ (static_cast<uint64_t>(usz) << 40));
                        h *= 0x9e3779b97f4a7c15ull;
                    }
                    if (dr_cb != nullptr && dr->tess == nullptr) {
                        last_ubo_pipe = d.pipeline_id;
                        last_ubo_cb = dr_cb;
                        last_ubo_safe_va = safe_va;
                        last_ubo_safe_sz = safe_sz;
                        last_ubo_hash = h;
                    }
                }
                if (!cp->resolve_binding_indices.empty()) {
                    h ^= (safe_va ^ (static_cast<uint64_t>(safe_sz) << 40));
                    h *= 0x9e3779b97f4a7c15ull;
                    for (uint8_t bi_u8 : cp->resolve_binding_indices) {
                        const size_t bi = bi_u8;
                        if (db != nullptr && bi < db_cnt) {
                            h ^= db[bi].a ^ (db[bi].b * 0x517cc1b727220a95ull);
                            h *= 0x9e3779b97f4a7c15ull;
                        }
                    }
                }
                if (__builtin_expect(cp->extra_array_slot_count > 0u && db != nullptr, 0)) {
                    const uint32_t nb_base = static_cast<uint32_t>(
                        cp->bindings.size() < kMaxShaderBindings ? cp->bindings.size() : kMaxShaderBindings);
                    for (uint32_t ei = nb_base; ei < db_cnt; ++ei) {
                        h ^= db[ei].a ^ (db[ei].b * 0x517cc1b727220a95ull);
                        h *= 0x9e3779b97f4a7c15ull;
                    }
                }
                h ^= h >> 33;
                dset_hash = h;
                const uint32_t set = static_cast<uint32_t>(h & (PrivateWorkerDescCache::kSets - 1u));
                auto* ways = priv_dc->ways[set];
                for (uint32_t wi = 0u; wi < PrivateWorkerDescCache::kWays; ++wi) {
                    const auto& ce = ways[wi];
                    if (ce.gen == priv_dc_gen && ce.hash == h && ce.pipe_id == d.pipeline_id &&
                        match_desc(ce.src_draw_idx)) {
                        eff_desc_off = ce.desc_off;
                        reused_desc = true;
                        priv_dc->lru[set] = static_cast<uint8_t>(wi ^ 1u);
                        last_ds_pipe = d.pipeline_id;
                        last_ds_draw_idx = ce.src_draw_idx;
                        last_ds_off = ce.desc_off;
                        last_ds_cb = dr_cb;
                        last_ds_safe_va = safe_va;
                        last_ds_safe_sz = safe_sz;
                        break;
                    }
                }
            }
            if (reused_desc) ++priv_dc->reuse_probe_hits;
            if (priv_dc->reuse_probe_rem > 0u && --priv_dc->reuse_probe_rem == 0u &&
                priv_dc->reuse_probe_hits < 2u) {
                priv_dc->reuse_skip_rem = (priv_dc->reuse_probe_hits == 0u) ? 256u : 64u;
            }
            }
        }
        if (reused_desc) {
            if ((i & 63u) == 0u) {
                ++local_bp_hits;
            }
            // Descriptor set bytes already populated in desc_buf_ by this worker in this frame.
        } else if (cp == nullptr) {
            if (__builtin_expect(use_inline_ubo && safe_va != 0ull && safe_sz <= 0xFFFFFFFCu, 1)) {
                WriteInlineBufDesc(desc_cpu + d_desc_off + desc_binding0_off_, safe_va, safe_sz, inline_ubo_w3);
            } else {
                VkDescriptorAddressInfoEXT addr_info{};
                addr_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_ADDRESS_INFO_EXT;
                addr_info.address = safe_va;
                addr_info.range = safe_sz;
                addr_info.format = VK_FORMAT_UNDEFINED;

                VkDescriptorGetInfoEXT get_info{};
                get_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT;
                get_info.type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
                get_info.data.pUniformBuffer = &addr_info;

                ctx_->GetDescriptorEXT(ctx_->device, &get_info, ubo_dsz,
                                       desc_cpu + d_desc_off + desc_binding0_off_);
            }
        } else {
            uint8_t* set_dst = desc_cpu + d_desc_off;
            const size_t nbind = cp->bindings.size();
            const auto* const bindings_ptr = cp->bindings.data();
            const VkDeviceSize* const boffs_ptr = cp->binding_offsets.data();
            for (size_t bi = 0; bi < nbind; ++bi) {
                const auto& b = bindings_ptr[bi];
                uint8_t* dst = set_dst + boffs_ptr[bi];
                if (b.type == 0) {
                    uint64_t uva = safe_va;
                    uint32_t usz = safe_sz;
                    if (dr != nullptr && b.cbuf_index < 18u) {
                        const uint32_t st_idx = shader::StageMaskToCbufStage(b.stage_mask);
                        const uint32_t bit = 1u << b.cbuf_index;
                        if (st_idx < 3u && dr_cb != nullptr) {
                            if ((dr_cb->valid_mask[st_idx] & bit) != 0u) {
                                const auto& cbe = dr_cb->Entry(st_idx, b.cbuf_index);
                                if (cbe.host_va != 0ull) { uva = cbe.host_va; usz = cbe.size; }
                            }
                        } else if (dr->tess != nullptr && st_idx >= 3u && st_idx < 5u) {
                            const uint32_t ti = st_idx - 3u;
                            if ((dr->tess->cb_valid_mask[ti] & bit) != 0u) {
                                const uint64_t hva = dr->tess->cb_host_va[ti][b.cbuf_index];
                                if (hva != 0ull) { uva = hva; usz = dr->tess->cb_size[ti][b.cbuf_index]; }
                            }
                        }
                    }
                    if (__builtin_expect(use_inline_ubo && uva != 0ull && usz <= 0xFFFFFFFCu, 1)) {
                        WriteInlineBufDesc(dst, uva, usz, inline_ubo_w3);
                    } else if (use_buf_cache) {
                        const uint32_t bset = static_cast<uint32_t>(((uva >> 8) ^ (uva >> 19) ^ usz) & (PrivateWorkerDescCache::kBufSets - 1u));
                        const size_t bs = static_cast<size_t>(bset) << 1u;
                        auto& be0 = worker->buf_cache[bs];
                        auto& be1 = worker->buf_cache[bs + 1u];
                        if (be0.type == 1u && be0.va == uva && be0.range == usz) {
                            priv_dc->buf_lru[bset] = 1u;
                            if (ubo_dsz == 16u) std::memcpy(dst, be0.bytes, 16u);
                            else std::memcpy(dst, be0.bytes, ubo_dsz);
                            continue;
                        }
                        if (be1.type == 1u && be1.va == uva && be1.range == usz) {
                            priv_dc->buf_lru[bset] = 0u;
                            if (ubo_dsz == 16u) std::memcpy(dst, be1.bytes, 16u);
                            else std::memcpy(dst, be1.bytes, ubo_dsz);
                            continue;
                        }
                        const uint32_t victim = priv_dc->buf_lru[bset] & 1u;
                        priv_dc->buf_lru[bset] = static_cast<uint8_t>(victim ^ 1u);
                        auto& be = worker->buf_cache[bs + victim];
                        VkDescriptorAddressInfoEXT ai{VK_STRUCTURE_TYPE_DESCRIPTOR_ADDRESS_INFO_EXT, nullptr, uva, usz, VK_FORMAT_UNDEFINED};
                        VkDescriptorGetInfoEXT gi{};
                        gi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT;
                        gi.type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
                        gi.data.pUniformBuffer = &ai;
                        ctx_->GetDescriptorEXT(ctx_->device, &gi, ubo_dsz, be.bytes);
                        be.va = uva;
                        be.range = usz;
                        be.type = 1u;
                        if (ubo_dsz == 16u) std::memcpy(dst, be.bytes, 16u);
                        else std::memcpy(dst, be.bytes, ubo_dsz);
                    } else {
                        VkDescriptorAddressInfoEXT ai{VK_STRUCTURE_TYPE_DESCRIPTOR_ADDRESS_INFO_EXT, nullptr, uva, usz, VK_FORMAT_UNDEFINED};
                        VkDescriptorGetInfoEXT gi{};
                        gi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT;
                        gi.type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
                        gi.data.pUniformBuffer = &ai;
                        ctx_->GetDescriptorEXT(ctx_->device, &gi, ubo_dsz, dst);
                    }
                } else if (b.type == 1) {
                    const DrawBoundSlot slot = (db != nullptr && bi < db_cnt) ? db[bi] : DrawBoundSlot{};
                    const uint64_t sva = (slot.a != 0ull) ? slot.a : safe_va;
                    const uint32_t raw_ssz = (slot.a != 0ull) ? static_cast<uint32_t>(slot.b) : safe_sz;
                    const uint32_t ssz = (raw_ssz > 0u) ? raw_ssz : 256u;
                    if (__builtin_expect(use_inline_ssbo && sva != 0ull && ssz <= 0xFFFFFFFCu, 1)) {
                        WriteInlineBufDesc(dst, sva, ssz, inline_ssbo_w3);
                    } else if (use_buf_cache) {
                        const uint32_t bset = static_cast<uint32_t>((((sva >> 8) ^ (sva >> 19) ^ ssz) + 17u) & (PrivateWorkerDescCache::kBufSets - 1u));
                        const size_t bs = static_cast<size_t>(bset) << 1u;
                        auto& be0 = worker->buf_cache[bs];
                        auto& be1 = worker->buf_cache[bs + 1u];
                        if (be0.type == 2u && be0.va == sva && be0.range == ssz) {
                            priv_dc->buf_lru[bset] = 1u;
                            if (ssbo_dsz == 16u) std::memcpy(dst, be0.bytes, 16u);
                            else std::memcpy(dst, be0.bytes, ssbo_dsz);
                            continue;
                        }
                        if (be1.type == 2u && be1.va == sva && be1.range == ssz) {
                            priv_dc->buf_lru[bset] = 0u;
                            if (ssbo_dsz == 16u) std::memcpy(dst, be1.bytes, 16u);
                            else std::memcpy(dst, be1.bytes, ssbo_dsz);
                            continue;
                        }
                        const uint32_t victim = priv_dc->buf_lru[bset] & 1u;
                        priv_dc->buf_lru[bset] = static_cast<uint8_t>(victim ^ 1u);
                        auto& be = worker->buf_cache[bs + victim];
                        VkDescriptorAddressInfoEXT ai{VK_STRUCTURE_TYPE_DESCRIPTOR_ADDRESS_INFO_EXT, nullptr, sva, ssz, VK_FORMAT_UNDEFINED};
                        VkDescriptorGetInfoEXT gi{};
                        gi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT;
                        gi.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                        gi.data.pStorageBuffer = &ai;
                        ctx_->GetDescriptorEXT(ctx_->device, &gi, ssbo_dsz, be.bytes);
                        be.va = sva;
                        be.range = ssz;
                        be.type = 2u;
                        if (ssbo_dsz == 16u) std::memcpy(dst, be.bytes, 16u);
                        else std::memcpy(dst, be.bytes, ssbo_dsz);
                    } else {
                        VkDescriptorAddressInfoEXT ai{VK_STRUCTURE_TYPE_DESCRIPTOR_ADDRESS_INFO_EXT, nullptr, sva, ssz, VK_FORMAT_UNDEFINED};
                        VkDescriptorGetInfoEXT gi{};
                        gi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT;
                        gi.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                        gi.data.pStorageBuffer = &ai;
                        ctx_->GetDescriptorEXT(ctx_->device, &gi, ssbo_dsz, dst);
                    }
                } else if (b.type == 2) {
                    const DrawBoundSlot slot = (db != nullptr && bi < db_cnt) ? db[bi] : DrawBoundSlot{};
                    const CachedTexture* tex = (slot.a != 0ull)
                                                   ? reinterpret_cast<const CachedTexture*>(static_cast<uintptr_t>(slot.a))
                                                   : fallback_tex_;
                    if (tex == nullptr || tex->view == VK_NULL_HANDLE) tex = fallback_tex_;
                    if (tex != nullptr && tex->view != VK_NULL_HANDLE) {
                        const bool want_arr = (b.tex_type == 3u);
                        const VkImageView iv = IsFallbackTexturePtr(tex)
                                                   ? FallbackViewForTexType(b.tex_type, tex)
                                                   : ((want_arr && tex->view_2d_array != VK_NULL_HANDLE) ? tex->view_2d_array : tex->view);
                        const VkSampler samp = (slot.b != 0ull)
                                                   ? reinterpret_cast<VkSampler>(slot.b)
                                                   : def_sampler;
                        if (use_cis_cache) {
                            const uint64_t vk = reinterpret_cast<uint64_t>(iv);
                            const uint64_t sk = reinterpret_cast<uint64_t>(samp);
                            const uint32_t cset = static_cast<uint32_t>((((vk >> 4) ^ (vk >> 14)) * 31ull + (sk >> 4)) &
                                                                        (PrivateWorkerDescCache::kCisSets - 1u));
                            const size_t cs = static_cast<size_t>(cset) << 1u;
                            auto& ce0 = worker->cis_cache[cs];
                            auto& ce1 = worker->cis_cache[cs + 1u];
                            if (ce0.epoch == cis_epoch && ce0.view == iv && ce0.sampler == samp) {
                                priv_dc->cis_lru[cset] = 1u;
                                CopyCisDescBytes(dst, ce0.bytes, cis_dsz);
                            } else if (ce1.epoch == cis_epoch && ce1.view == iv && ce1.sampler == samp) {
                                priv_dc->cis_lru[cset] = 0u;
                                CopyCisDescBytes(dst, ce1.bytes, cis_dsz);
                            } else {
                                const uint32_t victim = priv_dc->cis_lru[cset] & 1u;
                                priv_dc->cis_lru[cset] = static_cast<uint8_t>(victim ^ 1u);
                                auto& ce = worker->cis_cache[cs + victim];
                                VkDescriptorImageInfo dii{samp, iv, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
                                VkDescriptorGetInfoEXT dgi{};
                                dgi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT;
                                dgi.type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
                                dgi.data.pCombinedImageSampler = &dii;
                                ctx_->GetDescriptorEXT(ctx_->device, &dgi, cis_dsz, ce.bytes);
                                ce.view = iv;
                                ce.sampler = samp;
                                ce.epoch = cis_epoch;
                                CopyCisDescBytes(dst, ce.bytes, cis_dsz);
                            }
                        } else if (iv != tex->view && (!want_arr || iv != tex->view_2d_array)) {
                            VkDescriptorImageInfo dii{samp, iv, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
                            VkDescriptorGetInfoEXT dgi{};
                            dgi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT;
                            dgi.type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
                            dgi.data.pCombinedImageSampler = &dii;
                            ctx_->GetDescriptorEXT(ctx_->device, &dgi, cis_dsz, dst);
                        } else {
                            tex_cache_.WriteDescriptor(*tex, dst, samp, want_arr);
                        }
                        if (b.count > 1u) {
                            const uint32_t arr_base =
                                (bi < cp->binding_array_base.size()) ? cp->binding_array_base[bi] : 0u;
                            for (uint32_t ai = 1u; ai < b.count; ++ai) {
                                uint8_t* adst = dst + static_cast<size_t>(ai) * cis_dsz;
                                const CachedTexture* atex = nullptr;
                                VkSampler asamp = def_sampler;
                                if (arr_base != 0u && db != nullptr && arr_base + (ai - 1u) < db_cnt) {
                                    const DrawBoundSlot& aslot = db[arr_base + (ai - 1u)];
                                    if (aslot.a != 0ull) {
                                        atex = reinterpret_cast<const CachedTexture*>(static_cast<uintptr_t>(aslot.a));
                                    }
                                    if (aslot.b != 0ull) {
                                        asamp = reinterpret_cast<VkSampler>(aslot.b);
                                    }
                                }
                                if (atex == nullptr || atex->view == VK_NULL_HANDLE) {
                                    atex = fallback_tex_;
                                }
                                if (atex != nullptr && atex->view != VK_NULL_HANDLE) {
                                    const VkImageView aiv = IsFallbackTexturePtr(atex)
                                                                ? FallbackViewForTexType(b.tex_type, atex)
                                                                : ((want_arr && atex->view_2d_array != VK_NULL_HANDLE)
                                                                       ? atex->view_2d_array
                                                                       : atex->view);
                                    if (use_cis_cache) {
                                        const uint64_t vk = reinterpret_cast<uint64_t>(aiv);
                                        const uint64_t sk = reinterpret_cast<uint64_t>(asamp);
                                        const uint32_t cset = static_cast<uint32_t>((((vk >> 4) ^ (vk >> 14)) * 31ull + (sk >> 4)) &
                                                                                    (PrivateWorkerDescCache::kCisSets - 1u));
                                        const size_t cs = static_cast<size_t>(cset) << 1u;
                                        auto& ce0 = worker->cis_cache[cs];
                                        auto& ce1 = worker->cis_cache[cs + 1u];
                                        if (ce0.epoch == cis_epoch && ce0.view == aiv && ce0.sampler == asamp) {
                                            priv_dc->cis_lru[cset] = 1u;
                                            CopyCisDescBytes(adst, ce0.bytes, cis_dsz);
                                        } else if (ce1.epoch == cis_epoch && ce1.view == aiv && ce1.sampler == asamp) {
                                            priv_dc->cis_lru[cset] = 0u;
                                            CopyCisDescBytes(adst, ce1.bytes, cis_dsz);
                                        } else {
                                            const uint32_t victim = priv_dc->cis_lru[cset] & 1u;
                                            priv_dc->cis_lru[cset] = static_cast<uint8_t>(victim ^ 1u);
                                            auto& ce = worker->cis_cache[cs + victim];
                                            VkDescriptorImageInfo dii{asamp, aiv, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
                                            VkDescriptorGetInfoEXT dgi{};
                                            dgi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT;
                                            dgi.type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
                                            dgi.data.pCombinedImageSampler = &dii;
                                            ctx_->GetDescriptorEXT(ctx_->device, &dgi, cis_dsz, ce.bytes);
                                            ce.view = aiv;
                                            ce.sampler = asamp;
                                            ce.epoch = cis_epoch;
                                            CopyCisDescBytes(adst, ce.bytes, cis_dsz);
                                        }
                                    } else if (aiv != atex->view && (!want_arr || aiv != atex->view_2d_array)) {
                                        VkDescriptorImageInfo dii{asamp, aiv, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
                                        VkDescriptorGetInfoEXT dgi{};
                                        dgi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT;
                                        dgi.type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
                                        dgi.data.pCombinedImageSampler = &dii;
                                        ctx_->GetDescriptorEXT(ctx_->device, &dgi, cis_dsz, adst);
                                    } else {
                                        tex_cache_.WriteDescriptor(*atex, adst, asamp, want_arr);
                                    }
                                } else {
                                    std::memcpy(adst, dst, cis_dsz);
                                }
                            }
                        }
                    }
                } else if (b.type == 4u || b.type == 5u) {
                    VkDescriptorAddressInfoEXT ai{};
                    ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_ADDRESS_INFO_EXT;
                    const bool has_tb = (db != nullptr && bi < db_cnt && db[bi].a != 0);
                    const uint32_t tb_sz = has_tb ? static_cast<uint32_t>(db[bi].b) : 0u;
                    const VkFormat tb_fmt = has_tb ? static_cast<VkFormat>(db[bi].b >> 32) : VK_FORMAT_UNDEFINED;
                    ai.address = has_tb ? db[bi].a : safe_va;
                    ai.range = tb_sz > 0u ? tb_sz : 256u;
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
                } else if (b.type == 3 && fallback_tex_ != nullptr) {
                    VkDescriptorImageInfo ii{};
                    ii.imageView = fallback_tex_->view;
                    ii.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
                    VkDescriptorGetInfoEXT gi{};
                    gi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT;
                    gi.type = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
                    gi.data.pStorageImage = &ii;
                    const size_t sdsz = ctx_->desc_buf_props.storageImageDescriptorSize;
                    ctx_->GetDescriptorEXT(ctx_->device, &gi, sdsz, dst);
                    if (b.count > 1u) {
                        for (uint32_t ai = 1u; ai < b.count; ++ai) {
                            std::memcpy(dst + static_cast<size_t>(ai) * sdsz, dst, sdsz);
                        }
                    }
                }
            }
            if (__builtin_expect(is_mesh_emul, 0)) {
                const auto& ma = mesh_allocs_[global_di];
                const uint64_t ma_base = mesh_arena_.GpuBase();
                auto write_mesh_aux = [&](uint8_t* adst, uint64_t va, uint64_t rng) {
                    if (__builtin_expect(use_inline_ssbo && va != 0ull && rng <= 0xFFFFFFFCull, 1)) {
                        WriteInlineBufDesc(adst, va, static_cast<uint32_t>(rng), inline_ssbo_w3);
                    } else {
                        VkDescriptorAddressInfoEXT ai{VK_STRUCTURE_TYPE_DESCRIPTOR_ADDRESS_INFO_EXT, nullptr, va, rng, VK_FORMAT_UNDEFINED};
                        VkDescriptorGetInfoEXT gi{};
                        gi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT;
                        gi.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                        gi.data.pStorageBuffer = &ai;
                        ctx_->GetDescriptorEXT(ctx_->device, &gi, ssbo_dsz, adst);
                    }
                };
                if (cp->uses_split_sets) {
                    write_mesh_aux(set_dst + cp->mesh_gfx_aux_offsets[0], ma_base + ma.out_off, ma.out_sz);
                    if (cp->mesh_has_task) {
                        write_mesh_aux(set_dst + cp->mesh_gfx_aux_offsets[1], ma_base + ma.args_off, 256u);
                        write_mesh_aux(set_dst + cp->task_payload_offset, ma_base + ma.payload_off, ma.payload_sz);
                    }
                }
                write_mesh_aux(set_dst + cp->mesh_aux_offsets[0], ma_base + ma.out_off, ma.out_sz);
                if (cp->mesh_has_task) {
                    write_mesh_aux(set_dst + cp->mesh_aux_offsets[1], ma_base + ma.payload_off, ma.payload_sz);
                    write_mesh_aux(set_dst + cp->mesh_aux_offsets[2], ma_base + ma.offsets_off, ma.offsets_sz);
                    write_mesh_aux(set_dst + cp->mesh_aux_offsets[3], ma_base + ma.args_off, 256u);
                }
            }
            if (can_reuse_desc) {
                if (store_desc_cache) {
                    const uint32_t set = static_cast<uint32_t>(dset_hash & (PrivateWorkerDescCache::kSets - 1u));
                    const uint32_t wi = priv_dc->lru[set] & 1u;
                    priv_dc->ways[set][wi] = {dset_hash, d.pipeline_id, global_di, d_desc_off, priv_dc_gen};
                    priv_dc->lru[set] = static_cast<uint8_t>(wi ^ 1u);
                }
                last_ds_pipe = d.pipeline_id;
                last_ds_draw_idx = global_di;
                last_ds_off = d_desc_off;
                last_ds_cb = dr_cb;
                last_ds_safe_va = safe_va;
                last_ds_safe_sz = safe_sz;
            }
        }
        {
            const bool need_bind_heap = (cp != nullptr && cp->uses_bindless_tic_heap && bindless_heap_ready_);
            if (eff_desc_off != bound_desc_off || want_layout != bound_desc_layout ||
                (need_bind_heap && !bound_desc_heap)) {
                if (cp != nullptr && cp->uses_split_sets) {
                    const uint32_t bidxs[2] = {buf_idx, buf_idx};
                    const VkDeviceSize offs[2] = {
                        static_cast<VkDeviceSize>(eff_desc_off),
                        static_cast<VkDeviceSize>(eff_desc_off) + cp->desc_set_size_vs,
                    };
                    ctx_->CmdSetDescriptorBufferOffsetsEXT(cb, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                                           want_layout, 0, 2, bidxs, offs);
                } else {
                    const VkDeviceSize offset = eff_desc_off;
                    ctx_->CmdSetDescriptorBufferOffsetsEXT(cb, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                                           want_layout, 0, 1, &buf_idx, &offset);
                }
                if (need_bind_heap && (!bound_desc_heap || want_layout != bound_desc_layout)) {
                    const uint32_t hbi = 1u;
                    const VkDeviceSize hoff = 0u;
                    ctx_->CmdSetDescriptorBufferOffsetsEXT(cb, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                                           want_layout, 2u, 1u, &hbi, &hoff);
                }
                bound_desc_off = eff_desc_off;
                bound_desc_layout = want_layout;
                bound_desc_heap = need_bind_heap;
            }
        }
        if (__builtin_expect(is_mesh_emul, 0)) {
            if (cp->mesh_has_task || (dr != nullptr && dr->indirect_gpu_va != 0 && dr->host_indirect_off != UINT64_MAX)) {
                if (global_di < ma_sz && ma_ptr[global_di] != UINT64_MAX &&
                    ctx_->CmdDrawIndirect != nullptr) {
                    ctx_->CmdDrawIndirect(cb, mesh_arena_handle, ma_ptr[global_di] + 16u, 1u, 0u);
                } else {
                    mark_occ_skip();
                }
            } else {
                const uint32_t groups = d.vertex_count <= 65535u ? d.vertex_count : 65535u;
                const uint32_t verts = groups * cp->mesh_max_primitives * cp->mesh_prim_verts;
                if (global_di < ma_sz && ma_ptr[global_di] != UINT64_MAX && verts > 0u) {
                    ctx_->CmdDraw(cb, verts, 1u, 0u, 0u);
                } else if (verts > 0u) {
                    mark_occ_skip();
                }
            }
            continue;
        }

        bool missing_vb = false;
        if (dr != nullptr && ((dr->vb_valid_mask | cur_vi_used_streams) != 0u) && ctx_->CmdBindVertexBuffers != nullptr) {
            const uint32_t need_gap_mask = static_cast<uint32_t>(
                cur_vi_used_streams & ~static_cast<uint32_t>(bound_vb_bound_mask) &
                ~static_cast<uint32_t>(dr->vb_valid_mask));
            uint32_t vm = dr->vb_valid_mask;
            uint16_t dirty_mask = 0u;
            while (vm != 0u) {
                const uint32_t s = static_cast<uint32_t>(__builtin_ctz(vm));
                vm &= vm - 1u;
                const uint64_t raw_off = dr->host_vb_off[s];
                if (raw_off == UINT64_MAX - 1ull) {
                    missing_vb = true;
                    break;
                }
                const uint64_t o = (raw_off < UINT64_MAX - 1ull) ? raw_off : 0ull;
                const uint16_t sbit = static_cast<uint16_t>(1u << s);
                const bool want_ssbo = ((dr->vb_in_ssbo_mask & sbit) != 0u);
                const bool cur_ssbo = ((bound_vb_ssbo_mask & sbit) != 0u);
                if (s >= bound_vb_cnt || (bound_vb_bound_mask & sbit) == 0u ||
                    o != bound_vb_off[s] || want_ssbo != cur_ssbo) {
                    dirty_mask |= sbit;
                }
            }
            if (!missing_vb) {
                dirty_mask |= static_cast<uint16_t>(need_gap_mask);
            }
            if (!missing_vb && dirty_mask != 0u) {
                uint32_t rem = dirty_mask;
                while (rem != 0u) {
                    const uint32_t run_start = static_cast<uint32_t>(__builtin_ctz(rem));
                    uint32_t run_end = run_start + 1u;
                    while (run_end < kMaxVbStreams && ((rem & (1u << run_end)) != 0u)) {
                        ++run_end;
                    }
                    const uint32_t cnt = run_end - run_start;
                    if (cnt == 1u) {
                        const uint16_t sbit = static_cast<uint16_t>(1u << run_start);
                        const bool active = ((dr->vb_valid_mask & sbit) != 0u);
                        const bool want_ssbo = active && ((dr->vb_in_ssbo_mask & sbit) != 0u);
                        const VkBuffer vb = want_ssbo ? ssbo_handle : vtx_handle;
                        const VkDeviceSize off = active
                            ? ((dr->host_vb_off[run_start] < UINT64_MAX - 1ull) ? dr->host_vb_off[run_start] : 0ull)
                            : 0ull;
                        ctx_->CmdBindVertexBuffers(cb, run_start, 1u, &vb, &off);
                        bound_vb_off[run_start] = off;
                        bound_vb_bound_mask |= sbit;
                        bound_vb_ssbo_mask = want_ssbo ? static_cast<uint16_t>(bound_vb_ssbo_mask | sbit)
                                                       : static_cast<uint16_t>(bound_vb_ssbo_mask & ~sbit);
                    } else {
                        VkDeviceSize offs[kMaxVbStreams];
                        VkBuffer vbs[kMaxVbStreams];
                        for (uint32_t k = 0u; k < cnt; ++k) {
                            const uint32_t s = run_start + k;
                            const uint16_t sbit = static_cast<uint16_t>(1u << s);
                            const bool active = ((dr->vb_valid_mask & sbit) != 0u);
                            const bool want_ssbo = active && ((dr->vb_in_ssbo_mask & sbit) != 0u);
                            const VkDeviceSize o = active
                                ? ((dr->host_vb_off[s] < UINT64_MAX - 1ull) ? dr->host_vb_off[s] : 0ull)
                                : 0ull;
                            offs[k] = o;
                            vbs[k] = want_ssbo ? ssbo_handle : vtx_handle;
                            bound_vb_off[s] = o;
                            bound_vb_bound_mask |= sbit;
                            bound_vb_ssbo_mask = want_ssbo ? static_cast<uint16_t>(bound_vb_ssbo_mask | sbit)
                                                           : static_cast<uint16_t>(bound_vb_ssbo_mask & ~sbit);
                        }
                        ctx_->CmdBindVertexBuffers(cb, run_start, cnt, vbs, offs);
                    }
                    if (run_end > bound_vb_cnt) bound_vb_cnt = run_end;
                    rem &= ~(((1u << cnt) - 1u) << run_start);
                }
            }
        }
        if (__builtin_expect(missing_vb, 0)) {
            mark_occ_skip();
            continue;
        }

        bool xfb_active = false;
        if (__builtin_expect(!draw_xfb_res_.empty() && ctx_->has_transform_feedback &&
                             global_di < draw_xfb_res_.size() && draw_xfb_res_[global_di].mask != 0u, 0)) {
            const auto& xr = draw_xfb_res_[global_di];
            VkBuffer xbufs[4]{ssbo_handle, ssbo_handle, ssbo_handle, ssbo_handle};
            VkDeviceSize xoffs[4]{0u, 0u, 0u, 0u};
            VkDeviceSize xsizes[4]{4u, 4u, 4u, 4u};
            uint32_t xcnt = 0u;
            for (uint32_t b = 0u; b < 4u; ++b) {
                if ((xr.mask & (1u << b)) != 0u) {
                    xoffs[b] = xr.host_off[b];
                    xsizes[b] = xr.size[b];
                    xcnt = b + 1u;
                }
            }
            if (xcnt > 0u) {
                ctx_->CmdBindTransformFeedbackBuffersEXT(cb, 0u, xcnt, xbufs, xoffs, xsizes);
                ctx_->CmdBeginTransformFeedbackEXT(cb, 0u, 0u, nullptr, nullptr);
                xfb_active = true;
            }
        }

        if (dr != nullptr && dr->indirect_gpu_va != 0) {
            if (dr->host_indirect_off != UINT64_MAX) {
                VkBuffer ind_buf = dr->indirect_in_ssbo ? ssbo_handle : vtx_handle;
                VkDeviceSize ind_off = dr->host_indirect_off;
                const bool use_count = (dr->indirect_count_gpu_va != 0ull &&
                                        dr->host_indirect_count_off != UINT64_MAX);
                if (!use_count && global_di < ind_draw_off_.size() && ind_draw_off_[global_di] != UINT32_MAX &&
                    ind_clamp_buf_.Handle() != VK_NULL_HANDLE) {
                    ind_buf = ind_clamp_buf_.Handle();
                    ind_off = static_cast<VkDeviceSize>(cur_slot_) * kIndClampSlotBytes +
                              ind_draw_off_[global_di];
                }
                if (dr->indexed && dr->host_ib_off != UINT64_MAX &&
                    ctx_->CmdBindIndexBuffer != nullptr) {
                    const VkIndexType itype = (dr->ib_format == 2u) ? VK_INDEX_TYPE_UINT32 : VK_INDEX_TYPE_UINT16;
                    const VkBuffer ib_buf = dr->ib_in_ssbo ? ssbo_handle : vtx_handle;
                    if (dr->host_ib_off != bound_ib_off || ib_buf != bound_ib_buf || itype != bound_ib_type) {
                        ctx_->CmdBindIndexBuffer(cb, ib_buf, dr->host_ib_off, itype);
                        bound_ib_off = dr->host_ib_off;
                        bound_ib_buf = ib_buf;
                        bound_ib_type = itype;
                    }
                    if (use_count && ctx_->CmdDrawIndexedIndirectCount != nullptr) {
                        VkBuffer cnt_buf = dr->indirect_count_in_ssbo ? ssbo_handle : vtx_handle;
                        const uint32_t stride = dr->indirect_stride ? dr->indirect_stride : 20u;
                        uint32_t max_draws = dr->indirect_max_draws ? dr->indirect_max_draws : 1u;
                        const uint64_t ind_cap = dr->indirect_in_ssbo ? ssbo_pool_.Capacity() : vtx_ring_.Capacity();
                        if (ind_off + 20ull <= ind_cap) {
                            const uint64_t fit = 1ull + (ind_cap - ind_off - 20ull) / stride;
                            if (max_draws > fit) max_draws = static_cast<uint32_t>(fit);
                            ctx_->CmdDrawIndexedIndirectCount(cb, ind_buf, ind_off, cnt_buf,
                                                              dr->host_indirect_count_off, max_draws, stride);
                        }
                    } else if (ctx_->CmdDrawIndexedIndirect != nullptr) {
                        const uint32_t stride = dr->indirect_stride ? dr->indirect_stride : 20u;
                        ctx_->CmdDrawIndexedIndirect(cb, ind_buf, ind_off, 1u, stride);
                    }
                } else if (!dr->indexed) {
                    if (use_count && ctx_->CmdDrawIndirectCount != nullptr) {
                        VkBuffer cnt_buf = dr->indirect_count_in_ssbo ? ssbo_handle : vtx_handle;
                        const uint32_t stride = dr->indirect_stride ? dr->indirect_stride : 16u;
                        uint32_t max_draws = dr->indirect_max_draws ? dr->indirect_max_draws : 1u;
                        const uint64_t ind_cap = dr->indirect_in_ssbo ? ssbo_pool_.Capacity() : vtx_ring_.Capacity();
                        if (ind_off + 16ull <= ind_cap) {
                            const uint64_t fit = 1ull + (ind_cap - ind_off - 16ull) / stride;
                            if (max_draws > fit) max_draws = static_cast<uint32_t>(fit);
                            ctx_->CmdDrawIndirectCount(cb, ind_buf, ind_off, cnt_buf,
                                                       dr->host_indirect_count_off, max_draws, stride);
                        }
                    } else if (ctx_->CmdDrawIndirect != nullptr) {
                        const uint32_t stride = dr->indirect_stride ? dr->indirect_stride : 16u;
                        ctx_->CmdDrawIndirect(cb, ind_buf, ind_off, 1u, stride);
                    }
                }
            }
        } else if (dr != nullptr && dr->quad_tri_count == UINT32_MAX) {
            mark_occ_skip();
        } else if (dr != nullptr && dr->indexed && dr->host_ib_off != UINT64_MAX &&
            ctx_->CmdBindIndexBuffer != nullptr && ctx_->CmdDrawIndexed != nullptr) {
            const VkIndexType itype = (dr->ib_format == 2u) ? VK_INDEX_TYPE_UINT32 : VK_INDEX_TYPE_UINT16;
            const VkBuffer ib_buf = dr->ib_in_ssbo ? ssbo_handle : vtx_handle;
            if (dr->host_ib_off != bound_ib_off || ib_buf != bound_ib_buf || itype != bound_ib_type) {
                ctx_->CmdBindIndexBuffer(cb, ib_buf, dr->host_ib_off, itype);
                bound_ib_off = dr->host_ib_off;
                bound_ib_buf = ib_buf;
                bound_ib_type = itype;
            }
            const uint32_t draw_vc = (dr->quad_tri_count > 0u) ? dr->quad_tri_count : d.vertex_count;
            ctx_->CmdDrawIndexed(cb, draw_vc, d.instance_count, 0,
                                 dr->base_vertex - dr->vb_vertex_bias, d.first_instance);
        } else if (dr == nullptr || !dr->indexed) {
            ctx_->CmdDraw(cb, d.vertex_count, d.instance_count, d.first_vertex, d.first_instance);
        } else {
            mark_occ_skip();
        }
        if (__builtin_expect(xfb_active, 0)) {
            ctx_->CmdEndTransformFeedbackEXT(cb, 0u, 0u, nullptr, nullptr);
        }
    }
    if (__builtin_expect(occ_open, 0)) {
        const uint32_t qs = occ_subspans[occ_i].qslot;
        ctx_->CmdEndQuery(cb, occ_query_pool_, qs);
        if (qs < kMaxOccQueries) occ_qslot_state_[qs].fetch_or(1u, std::memory_order_release);
    }
    if (local_bp_hits || local_bp_bypasses) {
        hot::GlobalHotConfig().RecordBindingPlanBatch(local_bp_hits, local_bp_bypasses);
    }
}

void ParallelRecorder::RecordSecondaryChunk(Worker& w, uint32_t ci, uint32_t& local_cb, uint32_t fslot, bool pool_ok,
                                            const std::vector<PassBatch>& passes, const std::vector<DrawPacket>& draws,
                                            const DrawResources* res_base) {
    if (!pool_ok || local_cb >= kMaxSecCbsPerWorker) {
        pass_sec_cbs_[ci] = VK_NULL_HANDLE;
        pass_chunk_ready_[ci].store(2u, std::memory_order_release);
        return;
    }
    VkCommandBufferInheritanceRenderingInfo inh_rend{};
    inh_rend.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_RENDERING_INFO;
    inh_rend.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

    VkCommandBufferInheritanceInfo inh{};
    inh.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_INFO;
    inh.pNext = &inh_rend;

    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT |
               VK_COMMAND_BUFFER_USAGE_RENDER_PASS_CONTINUE_BIT;
    bi.pInheritanceInfo = &inh;

    const auto& ch = pass_chunks_[ci];
    const uint32_t p = ch.pass_idx;
    const auto& pi = pass_inh_info_[p];
    const uint8_t ps = (p < passes.size() &&
                        (passes[p].msaa_samples == 2u || passes[p].msaa_samples == 4u || passes[p].msaa_samples == 8u))
                           ? passes[p].msaa_samples : 1u;
    inh_rend.rasterizationSamples = static_cast<VkSampleCountFlagBits>(ps);
    inh_rend.depthAttachmentFormat = pi.depth_fmt;
    inh_rend.stencilAttachmentFormat = pi.stencil_fmt;
    inh_rend.colorAttachmentCount = pi.att_cnt;
    inh_rend.pColorAttachmentFormats = (pi.att_cnt > 0u) ? pi.color_fmts : nullptr;
    if (local_cb >= w.sec_cb_allocated[fslot]) {
        const uint32_t cur_alloc = w.sec_cb_allocated[fslot];
        const uint32_t rem = (kMaxSecCbsPerWorker > cur_alloc) ? (kMaxSecCbsPerWorker - cur_alloc) : 0u;
        const uint32_t add = (rem < kSecCbAllocBatch) ? rem : kSecCbAllocBatch;
        if (add == 0u) {
            pass_sec_cbs_[ci] = VK_NULL_HANDLE;
            pass_chunk_ready_[ci].store(2u, std::memory_order_release);
            return;
        }
        VkCommandBufferAllocateInfo sec_ai{};
        sec_ai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        sec_ai.commandPool = w.pools[fslot];
        sec_ai.level = VK_COMMAND_BUFFER_LEVEL_SECONDARY;
        sec_ai.commandBufferCount = add;
        if (ctx_->AllocateCommandBuffers(ctx_->device, &sec_ai, &w.sec_cbs[fslot][cur_alloc]) != VK_SUCCESS) {
            pass_sec_cbs_[ci] = VK_NULL_HANDLE;
            pass_chunk_ready_[ci].store(2u, std::memory_order_release);
            return;
        }
        w.sec_cb_allocated[fslot] = cur_alloc + add;
    }
    VkCommandBuffer cb = w.sec_cbs[fslot][local_cb++];
    const VkResult beg_res = ctx_->BeginCommandBuffer(cb, &bi);
    if (beg_res != VK_SUCCESS) {
        if (beg_res != VK_ERROR_OUT_OF_HOST_MEMORY && beg_res != VK_ERROR_OUT_OF_DEVICE_MEMORY)
            VkContext::StopOnGpuError("begin secondary command buffer", beg_res);
        platform::Log("gpu_rec: secondary CB begin retry inline (%d) on pass=%u chunk=%u", static_cast<int>(beg_res), p, ci);
        pass_sec_cbs_[ci] = VK_NULL_HANDLE;
    } else {
        if (passes[p].width >= 1u && passes[p].height >= 1u && ch.draw_count > 0u) {
            const uint32_t ocnt = chunk_occ_cnt_[ci];
            const ChunkOccSubSpan* osp = (ocnt > 0u) ? (chunk_occ_spans_.data() + chunk_occ_first_[ci]) : nullptr;
            RecordPassDraws(cb, passes[p], draws.data() + ch.first_draw,
                            res_base ? (res_base + ch.first_draw) : nullptr,
                            ch.draw_count, true, &w, ch.first_draw, osp, ocnt);
        }
        const VkResult end_res = ctx_->EndCommandBuffer(cb);
        if (end_res != VK_SUCCESS) {
            if (end_res != VK_ERROR_OUT_OF_HOST_MEMORY && end_res != VK_ERROR_OUT_OF_DEVICE_MEMORY)
                VkContext::StopOnGpuError("end secondary command buffer", end_res);
            platform::Log("gpu_rec: secondary CB end retry inline (%d) on pass=%u chunk=%u", static_cast<int>(end_res), p, ci);
            pass_sec_cbs_[ci] = VK_NULL_HANDLE;
        } else {
            pass_sec_cbs_[ci] = cb;
        }
    }
    // State 2 records the whole chunk on the primary, including query boundaries.
    // An empty secondary must never acknowledge a successfully recorded chunk.
    pass_chunk_ready_[ci].store(pass_sec_cbs_[ci] ? 1u : 2u, std::memory_order_release);
}

} // namespace mariachii::gpu
