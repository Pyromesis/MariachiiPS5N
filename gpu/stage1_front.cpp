// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "gpu/stage1_internal.h"
#include "cpu/cpu_state.h"
#include "gpu/debug_server.h"
#include "gpu/frame_limits.h"
#include "gpu/tegra_regs.h"
#include "gpu/tegra_swizzle.h"
#include "platform/hot_loader.h"
#include "platform/ps5/log.h"

#include <algorithm>
#include <cerrno>
#include <cstring>
#ifdef __AVX2__
#include <immintrin.h>
#endif
#include <sys/mman.h>


namespace mariachii::gpu {


void Stage1FrontEnd::Init(DeviceBumpBuffer* ubo_ring, size_t desc_stride) {
#ifndef MARIACHII_PUBLIC_BUILD
    macro_loader_ = &hot::GlobalHotLoader();
#endif
    ubo_ring_ = ubo_ring;
    desc_stride_ = desc_stride > 0 ? desc_stride : 16;
    last_inline_sem_ts_ns_ = 0ull;
    inline_sem_ts_seq_ = 0ull;
    std::memset(regs_, 0, sizeof(regs_));
    std::memset(shadow_regs_, 0, sizeof(shadow_regs_));
    std::memset(shadow_saved_, 0, sizeof(shadow_saved_));
    std::memset(shadow_excluded_, 0, sizeof(shadow_excluded_));
    std::memset(all_action_table_, 1, sizeof(all_action_table_));
    shadow_dirty_cnt_ = 0;
    shadow_ram_mode_ = 1u;
    jit_ctx_.shadow_ram_mode_plus1 = 2u;
    regs_[kM3dMmeShadowRamControl] = 1u;
    shadow_ram_special_ = false;
    UpdateFast3dFlags();
    shadow_active_ = false;
    std::memset(method_needs_action_, 0, sizeof(method_needs_action_));
    for (uint32_t m = 0u; m < 0x80u; ++m) shadow_excluded_[m] = 1;
    for (uint32_t m = kM3dCbDataFirst; m <= kM3dCbDataLast; ++m) shadow_excluded_[m] = 1;
    const uint32_t shadow_excl_methods[] = {
        kM3dMmeDmaRead, kM3dMmeDmaReadFifoed, kM3dMmeDmaWrite, kM3dMmeDmaReduction, kM3dMmeDmaSync,
        kM3dCbPos, kM3dCbBindVs, kM3dCbBindTc, kM3dCbBindTe, kM3dCbBindGs, kM3dCbBindFs,
        kM3dClearSurface, kM3dSetZpassPixelCount, kM3dClearReportValue, kM3dSemReport,
        kM3dVertexCount, kM3dIndexCount,
        kM3dIndex32First, kM3dIndex16First, kM3dIndex8First,
        kM3dIndex32Subseq, kM3dIndex16Subseq, kM3dIndex8Subseq,
        kM3dDrawBegin, kM3dDrawEnd, kM3dDrawInlineIndex,
        kAmpereDrawCtrl, kAmpereDrawInstCount,
        kAmpereDrawFirstIndex, kAmpereDrawIndexCount,
        kAmpereDrawFirstVertex, kAmpereDrawVertexCount,
        kAmpereRootTableSelect, kAmpereRootTableLoad,
        0x087u, 0x0A5u, 0x369u, 0x3DDu, 0x483u, 0x484u, 0x4A2u, 0x4CCu, 0x4CDu, 0x4CEu, 0x509u, 0x50Au, 0x5A6u,
    };
    for (uint32_t m : shadow_excl_methods) shadow_excluded_[m] = 1;
    for (uint32_t m = kM3dMmeCodePtr; m <= kM3dMmeShadowRamControl; ++m) method_needs_action_[m] = 1;
    for (uint32_t m = 0x60u; m <= 0x6Du; ++m) method_needs_action_[m] = 1;
    for (uint32_t m = kM3dCbDataFirst; m <= kM3dCbDataLast; ++m) method_needs_action_[m] = 1;
    // RT descriptors (0x200..0x27F) and kM3dRtControl are pure register writes tracked via kDirtyRt
    // and flushed lazily before draw / clear / zeta / compute / copy / EndFrame.
    const uint32_t action_methods[] = {
        0x000u, 0x004u, 0x005u, 0x006u, 0x007u, 0x009u, 0x00Bu, 0x00Du,
        0x017u, 0x018u, 0x019u, 0x01Au, 0x01Bu, 0x01Eu,
        0x044u, 0x05Au, 0x087u, 0x0A5u, 0x369u, 0x3DDu, 0x483u, 0x484u, 0x4A2u, 0x4CCu, 0x4CDu, 0x4CEu, 0x509u, 0x50Au,
        kM3dProgramRegionLo, kM3dTscPoolLo, kM3dTicPoolLo,
        kM3dCbBindVs, kM3dCbBindTc, kM3dCbBindTe, kM3dCbBindGs, kM3dCbBindFs,
        kM3dZetaAddrLo, kM3dZetaLayerOffset, kM3dClearSurface, kM3dSetZpassPixelCount, kM3dClearReportValue, kM3dSemReport,
        kM3dVertexCount, kM3dIndexCount,
        kM3dIndex32First, kM3dIndex16First, kM3dIndex8First,
        kM3dIndex32Subseq, kM3dIndex16Subseq, kM3dIndex8Subseq,
        kM3dDrawBegin, kM3dDrawEnd, kM3dDrawInlineIndex,
        kAmpereDrawFirstIndex, kAmpereDrawIndexCount,
        kAmpereDrawFirstVertex, kAmpereDrawVertexCount,
        kAmpereRootTableSelect, kAmpereRootTableLoad,
        kAmpereDrawTopology,
        0x8C4u, // falcon[4] -> ProcessFirmwareCall4 (sets shadow_scratch[0] = 1)
    };
    for (uint32_t m : action_methods) method_needs_action_[m] = 1;
    method_needs_action_[kM3dMmeDmaRead] = 1;
    method_needs_action_[kM3dMmeDmaReadFifoed] = 1;
    method_needs_action_[kM3dMmeDmaWrite] = 1;
    method_needs_action_[kM3dMmeDmaReduction] = 1;
    method_needs_action_[kM3dMmeDmaSync] = 1;
    for (uint32_t m = kNumRegs; m < kJitRegCap; ++m) method_needs_action_[m] = 1;
    std::memset(reg_dirty_bits_, 0, sizeof(reg_dirty_bits_));
    for (uint32_t s = 0; s < kMaxVbStreams; ++s) {
        const uint32_t sb = kM3dVertexStreamBase + s * 4u;
        reg_dirty_bits_[sb] |= kDirtyVbStride;
        reg_dirty_bits_[sb + 1u] |= kDirtyVbAddr;
        reg_dirty_bits_[sb + 2u] |= kDirtyVbAddr;
        reg_dirty_bits_[sb + 3u] |= kDirtyVbStride;
    }
    for (uint32_t m = kM3dVertexAttribBase; m < kM3dVertexAttribBase + kMaxVtxAttribs; ++m) reg_dirty_bits_[m] |= kDirtyVtxAttrib;
    for (uint32_t m = kM3dVertexStreamInstBase; m < kM3dVertexStreamInstBase + kMaxVbStreams; ++m) reg_dirty_bits_[m] |= kDirtyVbStride;
    for (uint32_t r = 0; r < 8u; ++r) {
        const uint32_t b = kM3dRt0AddrHi + r * 0x10u;
        for (uint32_t w = 0; w < 16u; ++w) reg_dirty_bits_[b + w] |= kDirtyRt;
    }
    reg_dirty_bits_[kM3dRtControl] |= kDirtyRt;
    reg_dirty_bits_[kM3dRtLayer] |= kDirtyRt;
    reg_dirty_bits_[kM3dAntiAliasSamplesMode] |= kDirtyRt;
    reg_dirty_bits_[kM3dZetaAddrHi] |= kDirtyRt;
    reg_dirty_bits_[kM3dZetaFormat] |= kDirtyRt | kDirtyStencil;
    reg_dirty_bits_[kM3dZetaTileMode] |= kDirtyRt;
    reg_dirty_bits_[kM3dZetaWidth] |= kDirtyRt;
    reg_dirty_bits_[kM3dZetaHeight] |= kDirtyRt;
    reg_dirty_bits_[kM3dZetaDepth] |= kDirtyRt;
    for (uint32_t m = kM3dViewportScaleX; m <= kM3dViewportSwizzle; ++m) reg_dirty_bits_[m] |= kDirtyVp;
    reg_dirty_bits_[kM3dWindowOrigin] |= kDirtyVp | kDirtySc | kDirtyRaster;
    reg_dirty_bits_[kM3dSurfaceClipX] |= kDirtyVp;
    reg_dirty_bits_[kM3dSurfaceClipY] |= kDirtyVp | kDirtySc;
    reg_dirty_bits_[kM3dViewportScaleOffsetEnable] |= kDirtyVp;
    reg_dirty_bits_[kM3dDepthMode] |= kDirtyVp | kDirtyRaster;
    for (uint32_t m = kM3dScissor0Enable; m <= kM3dScissor0Vert; ++m) reg_dirty_bits_[m] |= kDirtySc;
    reg_dirty_bits_[tegra::kM3dBlendPerTargetEnable] |= kDirtyBlend;
    for (uint32_t m = kM3dBlendEnable0; m < kM3dBlendEnable0 + 8u; ++m) reg_dirty_bits_[m] |= kDirtyBlend;
    reg_dirty_bits_[kM3dBlendEnable0] |= kDirtyRaster;
    for (uint32_t m = kM3dPipelineBase; m < kM3dPipelineBase + 6u * 0x10u; ++m) reg_dirty_bits_[m] |= kDirtyProg;
    reg_dirty_bits_[kM3dMeshControl] |= kDirtyProg;
    reg_dirty_bits_[kM3dMeshShaderA] |= kDirtyProg;
    reg_dirty_bits_[kM3dMeshShaderB] |= kDirtyProg;
    reg_dirty_bits_[kM3dMeshInitShader] |= kDirtyProg;
    for (uint32_t m = kM3dXfbBufBase; m < kM3dXfbBufBase + 32u; ++m) reg_dirty_bits_[m] |= kDirtyProg;
    for (uint32_t m = kM3dXfbCtrlBase; m < kM3dXfbCtrlBase + 16u; ++m) reg_dirty_bits_[m] |= kDirtyProg;
    reg_dirty_bits_[kM3dXfbEnable] |= kDirtyProg;
    reg_dirty_bits_[kM3dRasterizeEnable] |= kDirtyProg;
    reg_dirty_bits_[kM3dProgramRegionHi] |= kDirtyProg;
    reg_dirty_bits_[kM3dProgramRegionLo] |= kDirtyProg;
    reg_dirty_bits_[tegra::kM3dTessParams] |= kDirtyProg;
    reg_dirty_bits_[tegra::kM3dPatchVertices] |= kDirtyProg;
    reg_dirty_bits_[tegra::kM3dBindlessTexCbSlot] |= kDirtyProg;
    reg_dirty_bits_[tegra::kM3dShaderControl] |= kDirtyProg;
    for (uint32_t m = kM3dBlendBase; m < kM3dBlendBase + 8u; ++m) reg_dirty_bits_[m] |= kDirtyBlend;
    for (uint32_t m = kM3dBlendPerTarget0; m < kM3dBlendPerTarget0 + 64u; ++m) reg_dirty_bits_[m] |= kDirtyBlend;
    for (uint32_t m = kM3dBlendColorR; m < kM3dBlendColorR + 4u; ++m) reg_dirty_bits_[m] |= kDirtyBlend;
    reg_dirty_bits_[tegra::kM3dZetaEnable] |= kDirtyRt | kDirtyStencil | kDirtyRaster;
    reg_dirty_bits_[tegra::kM3dStencilEnable] |= kDirtyStencil;
    reg_dirty_bits_[tegra::kM3dStencilTwoSideEnable] |= kDirtyStencil;
    reg_dirty_bits_[tegra::kM3dViewportClipControl] |= kDirtyStencil;
    reg_dirty_bits_[tegra::kM3dAlphaToCoverage] |= kDirtyStencil;
    reg_dirty_bits_[tegra::kM3dProvokingVertex] |= kDirtyStencil;
    for (uint32_t k = 0; k < 4u; ++k) {
        reg_dirty_bits_[tegra::kM3dStencilFrontOp + k] |= kDirtyStencil;
        reg_dirty_bits_[tegra::kM3dStencilBackOp + k] |= kDirtyStencil;
    }
    reg_dirty_bits_[tegra::kM3dStencilFrontRef] |= kDirtyStencil;
    reg_dirty_bits_[tegra::kM3dStencilFrontFuncMask] |= kDirtyStencil;
    reg_dirty_bits_[tegra::kM3dStencilFrontMask] |= kDirtyStencil;
    reg_dirty_bits_[tegra::kM3dStencilBackRef] |= kDirtyStencil;
    reg_dirty_bits_[tegra::kM3dStencilBackFuncMask] |= kDirtyStencil;
    reg_dirty_bits_[tegra::kM3dStencilBackMask] |= kDirtyStencil;
    reg_dirty_bits_[kM3dColorMaskCommon] |= kDirtyCmask;
    for (uint32_t m = kM3dColorMask0; m < kM3dColorMask0 + 8u; ++m) reg_dirty_bits_[m] |= kDirtyCmask;
    reg_dirty_bits_[kM3dDepthTestEnable] |= kDirtyRaster;
    reg_dirty_bits_[kM3dDepthWriteEnable] |= kDirtyRaster;
    reg_dirty_bits_[kM3dDepthTestFunc] |= kDirtyRaster;
    reg_dirty_bits_[kM3dCullFaceEnable] |= kDirtyRaster;
    reg_dirty_bits_[kM3dFrontFace] |= kDirtyRaster;
    reg_dirty_bits_[kM3dCullFace] |= kDirtyRaster;
    reg_dirty_bits_[kM3dPointSize] |= kDirtyRaster;
    reg_dirty_bits_[kM3dDepthBias] |= kDirtyRaster;
    reg_dirty_bits_[kM3dSlopeScaleDepthBias] |= kDirtyRaster;
    reg_dirty_bits_[tegra::kM3dDepthBiasClamp] |= kDirtyRaster;
    reg_dirty_bits_[tegra::kM3dPolygonOffsetPointEnable] |= kDirtyRaster;
    reg_dirty_bits_[tegra::kM3dPolygonOffsetLineEnable] |= kDirtyRaster;
    reg_dirty_bits_[tegra::kM3dPolygonOffsetFillEnable] |= kDirtyRaster;
    std::memset(same_dirty_span_, 0, sizeof(same_dirty_span_));
    std::memset(pure_reg_span_, 0, sizeof(pure_reg_span_));
    for (uint32_t m = 0; m < kM3dMacroBase; ++m) {
        if ((method_needs_action_[m] & 1u) != 0u) continue;
        const uint16_t db = reg_dirty_bits_[m];
        uint32_t span = 1u;
        while (m + span < kM3dMacroBase &&
               (method_needs_action_[m + span] & 1u) == 0u &&
               reg_dirty_bits_[m + span] == db) {
            ++span;
        }
        same_dirty_span_[m] = static_cast<uint16_t>(span);
        uint32_t pspan = span;
        while (m + pspan < kM3dMacroBase && (method_needs_action_[m + pspan] & 1u) == 0u) {
            ++pspan;
        }
        pure_reg_span_[m] = static_cast<uint16_t>(pspan);
    }
    auto init_default_m3d_regs = [](uint32_t* r) {
        std::memset(r, 0, kNumRegs * sizeof(uint32_t));
        r[kM3dColorMaskCommon] = 0u; // Maxwell3D hardware reset: per-RT color masks enabled
        for (uint32_t i = 0; i < 8u; ++i) r[kM3dColorMask0 + i] = 0x1111u;
        r[kM3dViewportScaleOffsetEnable] = 1u;
        r[kM3dRasterizeEnable] = 1u;
        r[tegra::kM3dZetaEnable] = 1u;
        r[tegra::kM3dStencilFrontFuncMask] = 0xFFu;
        r[tegra::kM3dStencilFrontMask] = 0xFFu;
        r[tegra::kM3dStencilBackFuncMask] = 0xFFu;
        r[tegra::kM3dStencilBackMask] = 0xFFu;
        r[tegra::kM3dStencilFrontOp + 3u] = 0x207u;
        r[tegra::kM3dStencilBackOp + 3u] = 0x207u;
        r[tegra::kM3dViewportClipControl] = (3u << 11);
        r[0x556u] = 1u; // render_enable.mode = True (Maxwell3D hardware default)
        r[kM3dRtLayer] = (1u << 16); // GeometryShaderSelectsLayer (NVC697_SET_RT_LAYER default)
        r[kM3dAntiAliasSamplesMode] = 0u; // Msaa1x1 (Maxwell3D hardware default)
        r[kM3dPointSize] = 0x3F800000u; // point_size = 1.0f (Maxwell3D hardware default)
        // Maxwell3D power-on blend defaults (matching Maxwell3D hardware & nouveau nvc0):
        // separate_alpha=1, Add_D3D(1), One_D3D(2), Zero_D3D(1) for global and all 8 MRTs.
        r[kM3dBlendBase + 0u] = 1u;
        r[kM3dBlendBase + 1u] = 1u;
        r[kM3dBlendBase + 2u] = 2u;
        r[kM3dBlendBase + 3u] = 1u;
        r[kM3dBlendBase + 4u] = 1u;
        r[kM3dBlendBase + 5u] = 2u;
        r[kM3dBlendBase + 7u] = 1u;
        for (uint32_t i = 0; i < 8u; ++i) {
            const uint32_t b = kM3dBlendPerTarget0 + i * 8u;
            r[b + 0u] = 1u;
            r[b + 1u] = 1u;
            r[b + 2u] = 2u;
            r[b + 3u] = 1u;
            r[b + 4u] = 1u;
            r[b + 5u] = 2u;
            r[b + 6u] = 1u;
        }
    };
    init_default_m3d_regs(regs_);
    discovered_shaders_.clear();
    std::memset(last_rec_shader_va_, 0, sizeof(last_rec_shader_va_));
    mme_code_ram_.assign(0x8000, 0u);
    std::memset(mme_positions_, 0, sizeof(mme_positions_));
    compute_mme_code_ram_.assign(0x8000, 0u);
    std::memset(compute_mme_positions_, 0, sizeof(compute_mme_positions_));
    last_mme_bank_hash_ = 0;
    last_comp_mme_bank_hash_ = 0;
    last_comp_on3d_bank_hash_ = 0;
    channels_.assign(kMaxChannels, ChannelState{});
    for (auto& ch : channels_) init_default_m3d_regs(ch.regs);
    channel_count_ = 1;
    cur_channel_ = 0;
    active_3d_channel_ = 0;
    active_2d_channel_ = 0;
    BindChannel();
    ClearSemTable();
    ClearQmdSched();
    std::fill_n(recent_msaa_surfaces_, kRecentMsaaSlots, RecentMsaaSurface{});
    recent_msaa_next_ = 0u;
    last_msaa_idx_ = 0u;
    std::fill_n(recent_rt_vas_, kRecentRtSlots, RecentRtEntry{});
    recent_rt_next_ = 0u;
    last_recent_rt_idx_ = 0u;
    active_vb_ranges_.clear();
    active_vb_ranges_.reserve(65536u);
    vb_range_pages_indexed_ = 0u;
    if (++vb_page_epoch_ == 0u) {
        std::memset(vb_range_pages_.get(), 0, 4096u * sizeof(VbRangePage));
        vb_page_epoch_ = 1u;
    }
    vb_pages_overflow_ = false;
    last_fold_vb_begin_ = 0u;
    last_fold_vb_count_ = 0u;
    unsnapped_vb_cursor_ = 0u;
    vb_ranges_registered_up_to_ = 0u;
    ResetUnregVb();
    std::memset(active_vb_bloom_, 0, sizeof(active_vb_bloom_));
    if (++vb_bloom_span_epoch_ == 0u) {
        std::memset(last_vb_bloom_span_, 0, sizeof(last_vb_bloom_span_));
        vb_bloom_span_epoch_ = 1u;
    }
    last_vbr_gva_ = 0ull;
    last_vbr_end_ = 0ull;
    active_vb_min_gva_ = UINT64_MAX;
    active_vb_max_end_ = 0ull;
    vb_write_epoch_ = 1u;
    compute_mme_write_offset_ = 0;
    compute_mme_bind_ptr_ = 0;
    compute_mme_dirty_ = false;
    compute_mme_loaded_code_own_ = false;
    compute_mme_loaded_pos_own_ = false;
    dma_src_origin_x_ = 0;
    dma_src_origin_y_ = 0;
    dma_dst_origin_x_ = 0;
    dma_dst_origin_y_ = 0;
    split_method_end_ = 0;
    parked_split_count_ = 0;
    compute_tex_cb_index_ = 2u;
    mme_write_offset_ = 0;
    mme_bind_ptr_ = 0;
    mme_dirty_ = false;
    pending_macro_method_ = 0;
    pending_macro_subch_ = 0;
    pending_macro_count_ = 0;
    pending_macro_p0_gva_ = 0;
    pending_macro_p1_gva_ = 0;
    pending_macro_p4_gva_ = 0;
    pending_macro_p5_gva_ = 0;
    pending_macro_p0_indirect_ = false;
    pending_macro_p1_indirect_ = false;
    pending_macro_p4_indirect_ = false;
    pending_macro_p5_indirect_ = false;
    pending_macro_has_gva_ = false;
    pending_indirect_gva_ = 0;
    ClearPendingFifoIndirect();
    pending_indirect_count_gva_ = 0;
    pending_indirect_max_draws_ = 1u;
    pending_indirect_stride_ = 0u;
    pending_indirect_kind_ = 0;
    pending_indirect_bv_hint_ = 0;
    cur_macro_method_ = 0;
    std::memset(cur_macro_params_, 0, sizeof(cur_macro_params_));
    pass_cap_warned_ = false;
    pending_hle_cb_bank_ = 0;
    pending_hle_bv_off_ = UINT32_MAX;
    pending_hle_bi_off_ = UINT32_MAX;
    pending_direct_dp_skip_ = false;
    std::memset(mme_indirect_kind_, 0, sizeof(mme_indirect_kind_));
    std::memset(mme_packed_bind_, 0, sizeof(mme_packed_bind_));
    std::memset(mme_direct_dp_kind_, 0, sizeof(mme_direct_dp_kind_));
    std::memset(mme_direct_dp_abs_, 0, sizeof(mme_direct_dp_abs_));
    std::memset(mme_direct_dp_fast_, 0, sizeof(mme_direct_dp_fast_));
    std::memset(mme_direct_dp_wrote_446_, 0, sizeof(mme_direct_dp_wrote_446_));
    std::memset(mme_direct_dp_final_cb_pos_, 0, sizeof(mme_direct_dp_final_cb_pos_));
    std::memset(comp_mme_indirect_kind_, 0, sizeof(comp_mme_indirect_kind_));
    std::memset(comp_on3d_indirect_kind_, 0, sizeof(comp_on3d_indirect_kind_));
    for (uint32_t i = 0; i < 256u; ++i) {
        mme_indirect_bv_delta_[i] = -1;
        mme_indirect_bi_delta_[i] = -1;
        mme_direct_dp_bv_off_[i] = -1;
        mme_direct_dp_bi_off_[i] = -1;
    }
    rem_words_ = 0;
    rem_mode_ = 0;
    rem_method_ = 0;
    rem_subch_ = 0;
    pull_sem_addr_ = 0;
    pull_sem_payload_ = 0;
    amp_sem_addr_ = 0;
    amp_sem_payload_ = 0;
    wfi_pending_ = false;
    st_cache_raw_valid_ = false;
    ReserveFrame();
    dma_scratch_src_.reserve(256u * 1024u);
    dma_scratch_dst_.reserve(256u * 1024u);
    dma_scratch_mid_.reserve(256u * 1024u);
    dma_scratch_lin_.reserve(128u * 1024u);
    std::memset(inline_cbuf_bits_, 0, sizeof(inline_cbuf_bits_));
    inline_exact_[0].Clear();
    inline_exact_[1].Clear();
    inline_exact_cur_ = 0u;
    last_tpl_hit_ = nullptr;
    UpdateFast3dFlags();
    std::fill_n(cbuf_hints_.get(), kCbufHintSlots, ShaderCbufHint{});
    std::fill_n(hint_l1_, kHintL1Slots, HintL1Slot{});
    last_hint_vs_ = 0;
    last_hint_gs_ = 0;
    last_hint_fs_ = 0;
    last_hint_ptr_ = nullptr;
    mme64_.ReserveDmaFifo();
    if (mme64_jit_.Init(4 * 1024 * 1024)) {
        mme64_jit_.SetFastActionTable(method_needs_action_, kJitRegCap);
        mme64_jit_.SetFastDirtyTable(reg_dirty_bits_);
        mme64_jit_.SetEnableCbFastFns(true);
        mme64_jit_.SetInlineM3dDrawBegin(true);
        mme64_jit_.SetCompareBeforeDirty(true);
        mme64_jit_.SetTrustFastTables(true);
        mme64_.AttachJit(&mme64_jit_);
        platform::Log("stage1: MME64 Zen 2 JIT attached (4 MiB)");
    }
    std::memset(&jit_ctx_, 0, sizeof(jit_ctx_));
    jit_ctx_.shadow_ram_mode_plus1 = shadow_ram_mode_ + 1u;
    jit_ctx_.data_ram = channels_[cur_channel_].dram;
    jit_ctx_.read_fn = [](uint32_t m, void* u) -> uint32_t {
        auto* self = static_cast<Stage1FrontEnd*>(u);
        return m < kNumRegs ? self->regs_[m] : 0u;
    };
    jit_ctx_.emit_fn = [](uint32_t m, uint32_t v, void* u) {
        auto* self = static_cast<Stage1FrontEnd*>(u);
        if (m < kNumRegs) {
            if (__builtin_expect(self->shadow_active_, 0) &&
                (self->shadow_ram_special_ || self->shadow_saved_[m]) &&
                !self->shadow_excluded_[m]) {
                if ((self->method_needs_action_[m] & 1u) == 0u) {
                    self->ApplyShadowRam(m, v);
                    self->regs_[m] = v;
                    if (m >= kM3dCbSize && m <= kM3dCbPos) self->jit_ctx_.cb_fast_rem = 0u;
                    self->jit_ctx_.state_dirty_mask |= self->reg_dirty_bits_[m];
                    return;
                }
                self->jit_ctx_.cb_fast_rem = 0u;
                self->WriteMethod(m, v, 0);
                return;
            }
            // Ultra-hot Maxwell3D cbuf bind fast-path FIRST (0xe02/0xe3a compute bind method dynamically!)
            const uint32_t cb_d = m - kM3dCbBindVs;
            if (cb_d <= 0x20u && (cb_d & 7u) == 0u) {
                static constexpr uint8_t kCbStLut[5] = {0u, 4u, 3u, 2u, 1u};
                self->regs_[m] = v;
                self->BindConstBufferInline(kCbStLut[cb_d >> 3], v);
                return;
            }
            if (!self->method_needs_action_[m]) {
                if (self->regs_[m] != v) {
                    self->regs_[m] = v;
                    if (m >= kM3dCbSize && m <= kM3dCbPos) self->jit_ctx_.cb_fast_rem = 0u;
                    self->jit_ctx_.state_dirty_mask |= self->reg_dirty_bits_[m];
                }
                return;
            }
            if (m == kM3dMmeShadowRamControl) {
                self->jit_ctx_.cb_fast_rem = 0u;
                self->regs_[kM3dMmeShadowRamControl] = v;
                self->SetShadowRamMode(v);
                return;
            }
            // Ultra-hot Maxwell3D inline cbuf word upload fast-path inside MME64 macros
            if (m >= kM3dCbDataFirst && m <= kM3dCbDataLast) {
                self->jit_ctx_.cb_fast_rem = 0u;
                ++self->stats_.cb_inline_words;
                const uint64_t cb_va = (static_cast<uint64_t>(self->regs_[kM3dCbAddrHi]) << 32) |
                                       self->regs_[kM3dCbAddrLo];
                const uint32_t cb_sz = self->regs_[kM3dCbSize];
                uint32_t& cb_pos = self->regs_[kM3dCbPos];
                if (cb_va != 0 && self->gpu_va_fn_ != nullptr) {
                    // Inside GPU-indirect macros (m=0xe50), BaseVertex/BaseInstance cbuf slots are
                    // replaced by SPIR-V BuiltIn::BaseVertex/BaseInstance (GetReplaceConstBuffer),
                    // so avoid invalidating and re-copying the entire driver cbuf on every draw!
                    const bool is_hle_dp_write =
                        __builtin_expect(self->pending_indirect_gva_ != 0 || self->pending_direct_dp_skip_, 0) &&
                        (cb_pos == self->pending_hle_bv_off_ || cb_pos == self->pending_hle_bi_off_) &&
                        self->hle_dp_skip_cached_;
                    if (!is_hle_dp_write && (cb_sz == 0 || cb_pos + 4u <= cb_sz)) {
                        const uint64_t gva = cb_va + cb_pos;
                        const uint64_t page = gva & ~0xFFFull;
                        uint8_t* page_ptr = self->ResolveCbPage(page);
                        bool is_gpu_ssbo = false;
                        if (__builtin_expect(self->current_cb_page_may_ssbo_, 0) &&
                            self->MayTouchGpuWrittenSsbo(gva, 4u)) {
                            self->RecordInlineSsboWrite(gva, &v, 4u);
                            is_gpu_ssbo = self->IsInsideGpuWrittenSsbo(gva, 4u);
                        }
                        if (page_ptr != nullptr) {
                            uint8_t* dst_p = page_ptr + (gva & 0xFFFu);
                            uint32_t old_v = 0;
                            std::memcpy(&old_v, dst_p, 4);
                            if (old_v == v) {
                                cb_pos += 4u;
                                return;
                            }
                            self->PrepareInlineCbufFast(cb_va, cb_sz);
                            std::memcpy(dst_p, &v, 4);
                            if (!is_gpu_ssbo &&
                                (self->last_dirty_cb_page_va_ != page ||
                                 self->last_dirty_cb_epoch_ != self->cb_inline_epoch_)) {
                                const uint8_t* dp_now = self->ActiveDirtyPages();
                                if (self->last_dirty_cb_page_va_ != page || dp_now != self->last_dirty_dp_) {
                                    self->MarkDirtyHostPtr(self->current_cb_page_ptr_, 4u);
                                    self->last_dirty_dp_ = dp_now;
                                }
                                self->last_dirty_cb_page_va_ = page;
                                self->last_dirty_cb_epoch_ = self->cb_inline_epoch_;
                            }
                        }
                    }
                    cb_pos += 4u;
                }
                return;
            }

            if (m >= kM3dIndex32First && m <= kM3dIndex8Subseq) {
                self->regs_[m] = v;
                if (m >= kM3dIndex32Subseq) {
                    ++self->jit_ctx_.cur_instance_idx;
                    const uint32_t vcnt = (v >> 16) & 0xFFFu;
                    const uint32_t ifirst = v & 0xFFFFu;
                    const uint32_t topo = (v >> 28) & 0xFu;
                    if (!self->draws_.empty() && !self->passes_.empty() &&
                        self->draws_.back().pass_index == self->passes_.back().pass_index &&
                        self->draws_.back().vertex_count == (vcnt > 0 ? vcnt : 3u) &&
                        self->draws_.back().first_vertex == ifirst &&
                        self->draws_.back().topology == topo) {
                        ++self->draws_.back().instance_count;
                        return;
                    }
                    ++self->stats_.direct_draws;
                    self->regs_[kM3dIndexFirst] = ifirst;
                    self->regs_[kM3dIndexCount] = vcnt;
                    self->regs_[kM3dIndexFormat] = (m == kM3dIndex32Subseq) ? 2u : (m == kM3dIndex16Subseq ? 1u : 0u);
                    self->regs_[kM3dDrawBegin] = topo;
                    self->EmitDrawPacket(vcnt > 0 ? vcnt : 3u, 1, true);
                    self->regs_[kM3dVertexCount] = 0;
                    self->regs_[kM3dIndexCount] = 0;
                    return;
                }
                self->jit_ctx_.cur_instance_idx = 0;
                self->jit_ctx_.cur_draw_subsequent = 0u;
                ++self->stats_.direct_draws;
                self->regs_[kM3dIndexFirst] = v & 0xFFFFu;
                const uint32_t vcnt = (v >> 16) & 0xFFFu;
                self->regs_[kM3dIndexCount] = vcnt;
                self->regs_[kM3dIndexFormat] = (m == kM3dIndex32First) ? 2u : (m == kM3dIndex16First ? 1u : 0u);
                self->regs_[kM3dDrawBegin] = (v >> 28) & 0xFu;
                self->EmitDrawPacket(vcnt > 0 ? vcnt : 3u, 1, true);
                self->regs_[kM3dVertexCount] = 0;
                self->regs_[kM3dIndexCount] = 0;
                return;
            }
            if (m == kM3dSetZpassPixelCount) {
                self->regs_[m] = v;
                const bool en = (v & 1u) != 0u;
                self->zpass_ever_set_ = true;
                if (self->zpass_enabled_ && !en) self->FlushOpenOccSpan();
                self->zpass_enabled_ = en;
                return;
            }
            if (m == kM3dClearReportValue) {
                self->regs_[m] = v;
                if ((v & 0xFFu) == 0x01u) {
                    self->FlushOpenOccSpan();
                    self->zpass_acc_first_span_ = static_cast<uint32_t>(self->occ_spans_.size());
                    self->zpass_cleared_this_frame_ = true;
                }
                return;
            }
            if (m == kM3dSemReport) {
                self->regs_[m] = v;
                self->ExecuteReportSemaphore(self->regs_[kM3dSemAddrHi], self->regs_[kM3dSemAddrLo],
                                             self->regs_[kM3dSemPayload], v, /*is_3d=*/true);
                return;
            }
            if (m == kM3dIndexCount) {
                self->regs_[kM3dIndexCount] = v;
                self->regs_[kM3dVertexCount] = 0;
                return;
            }
            if (m == kM3dVertexCount) {
                self->regs_[kM3dVertexCount] = v;
                self->regs_[kM3dIndexCount] = 0;
                return;
            }
            if (m == kM3dDrawBegin) {
                self->regs_[kM3dDrawBegin] = v;
                const uint32_t inst_id = (v >> 26) & 3u;
                if (inst_id == 0u) {
                    self->jit_ctx_.cur_instance_idx = 0;
                    self->jit_ctx_.cur_draw_subsequent = 0u;
                } else if (inst_id == 1u) {
                    ++self->jit_ctx_.cur_instance_idx;
                    self->jit_ctx_.cur_draw_subsequent = 1u;
                } else {
                    self->jit_ctx_.cur_draw_subsequent = 0u;
                }
                return;
            }
            if (m == kM3dDrawEnd) {
                self->regs_[kM3dDrawEnd] = v;
                const bool indexed = (self->regs_[kM3dIndexCount] > 0 || self->pending_indirect_kind_ == 2u);
                uint32_t vcnt = 3u;
                if (indexed && self->regs_[kM3dIndexCount] > 0) {
                    vcnt = self->regs_[kM3dIndexCount];
                } else if (self->pending_indirect_kind_ != 0u) {
                    vcnt = 0u;
                } else if (self->regs_[kM3dVertexCount] > 0) {
                    vcnt = self->regs_[kM3dVertexCount];
                }
                if (self->pending_indirect_kind_ == 0u && (vcnt == 0 || vcnt > 1048576u)) vcnt = 3u;
                if (self->jit_ctx_.cur_draw_subsequent != 0u &&
                    self->jit_ctx_.state_dirty_mask == 0u &&
                    self->pending_indirect_kind_ == 0u &&
                    !self->draws_.empty() && !self->passes_.empty() &&
                    self->draws_.back().pass_index == self->passes_.back().pass_index &&
                    self->draws_.back().vertex_count == vcnt &&
                    ((self->draws_.back().draw_flags & 1u) != 0u) == indexed) {
                    ++self->draws_.back().instance_count;
                } else {
                    ++self->stats_.direct_draws;
                    self->EmitDrawPacket(vcnt, 1, indexed);
                }
                self->jit_ctx_.cur_draw_subsequent = 0u;
                self->regs_[kM3dVertexCount] = 0;
                self->regs_[kM3dIndexCount] = 0;
                return;
            }
            if (m == kAmpereRootTableSelect) {
                self->root_table_sel_ = v & 7u;
                self->root_table_off_ = (v >> 8) & 0xFFu;
                return;
            }
            if (m == kAmpereRootTableLoad) {
                self->LoadAmpereRootWord(v);
                return;
            }
            if (m == kAmpereDrawTopology) {
                self->regs_[kAmpereDrawTopology] = v;
                self->regs_[kM3dDrawBegin] = AmpereToMaxwellTopology(v);
                return;
            }
            if (m == kAmpereDrawFirstIndex) {
                self->regs_[kAmpereDrawFirstIndex] = v;
                self->regs_[kM3dIndexFirst] = v;
                return;
            }
            if (m == kAmpereDrawFirstVertex) {
                if (self->pending_fifo_indirect_gva_ != 0ull && v == self->cur_fifo_bv_sentinel_) v = 0u;
                self->regs_[kAmpereDrawFirstVertex] = v;
                self->regs_[kM3dVertexFirst] = v;
                return;
            }
            if (m == kAmpereDrawIndexCount || m == kAmpereDrawVertexCount) {
                self->regs_[m] = v;
                self->KickAmpereDraw(m == kAmpereDrawIndexCount, v);
                return;
            }
            if (m == 0x6Du && self->TryFastUpload0x6d(0u, v)) {
                return;
            }
        }
        if (m == kM3dMmeDmaReadFifoed || m == kM3dMmeDmaRead) {
            self->ExecuteMmeDmaOp(m, v, self->regs_, /*is_compute=*/false);
            return;
        }
        if (m == 0x044u || m == 0x0A5u) {
            self->regs_[m] = v;
            self->MarkComputeBarrier(1u);
            return;
        }
        if (m == 0x087u || m == 0x369u) {
            self->regs_[m] = v;
            if ((v & 1u) != 0u) self->shader_cache_invalidated_ = true;
            self->MarkComputeBarrier(2u);
            return;
        }
        if (m == 0x3DDu || m == 0x4A2u || m == 0x4CEu || m == 0x484u || m == 0x4CDu || m == 0x50Au) {
            self->regs_[m] = v;
            if (m == 0x484u || m == 0x4CDu || m == 0x50Au) {
                self->tic_pool_snap_needed_ = true;
                self->SnapshotActiveTicTscPools(true, false);
            }
            self->MarkComputeBarrier(3u);
            return;
        }
        if (m == 0x483u || m == 0x4CCu || m == 0x509u) {
            self->regs_[m] = v;
            self->tsc_pool_snap_needed_ = true;
            self->SnapshotActiveTicTscPools(false, true);
            return;
        }
        if (m == 0x05Au) {
            self->regs_[0x05Au] = v;
            if ((v & 3u) == 1u) self->MarkComputeBarrier(4u);
            return;
        }
        self->jit_ctx_.cb_fast_rem = 0u;
        self->WriteMethod(m, v, 0);
    };
    jit_ctx_.emit_cb_data_fn = [](uint32_t v, void* u) {
        auto* self = static_cast<Stage1FrontEnd*>(u);
        const uint64_t tp0 = self->prof_frame_ ? platform::NowNs() : 0ull;
        ++self->stats_.cb_inline_words;
        const uint64_t cb_va = (static_cast<uint64_t>(self->regs_[kM3dCbAddrHi]) << 32) |
                               self->regs_[kM3dCbAddrLo];
        const uint32_t cb_sz = self->regs_[kM3dCbSize];
        uint32_t& cb_pos = self->regs_[kM3dCbPos];
        if (__builtin_expect(cb_va != 0 && self->gpu_va_fn_ != nullptr, 1)) {
            const uint32_t eff_sz = cb_sz ? cb_sz : 65536u;
            if (__builtin_expect(!self->prof_frame_ && !self->current_cb_page_may_ssbo_ &&
                                 self->pending_indirect_gva_ == 0ull && !self->pending_direct_dp_skip_ &&
                                 self->last_inline_cb_va_ == cb_va &&
                                 self->last_inline_cb_epoch_ == self->cb_inline_epoch_ &&
                                 self->last_inline_cb_size_ >= eff_sz &&
                                 (cb_sz == 0u || cb_pos + 4u <= cb_sz), 1)) {
                const uint64_t gva = cb_va + cb_pos;
                const uint64_t page = gva & ~0xFFFull;
                if (__builtin_expect(page == self->current_cb_page_va_ && self->current_cb_page_ptr_ != nullptr &&
                                     self->last_dirty_cb_page_va_ == page &&
                                     self->last_dirty_cb_epoch_ == self->cb_inline_epoch_, 1)) {
                    const uint32_t pg_off = static_cast<uint32_t>(gva & 0xFFFu);
                    std::memcpy(self->current_cb_page_ptr_ + pg_off, &v, 4u);
                    cb_pos += 4u;
                    const uint32_t next_off = (pg_off + 4u) & 0xFFFu;
                    if (next_off != 0u) {
                        const uint32_t pg_rem = 0x1000u - next_off;
                        const uint32_t sz_rem = (cb_sz == 0u) ? pg_rem : ((cb_pos < cb_sz) ? (cb_sz - cb_pos) : 0u);
                        self->jit_ctx_.cb_fast_ptr = self->current_cb_page_ptr_ + next_off;
                        self->jit_ctx_.cb_fast_rem = (pg_rem < sz_rem) ? pg_rem : sz_rem;
                    } else {
                        self->jit_ctx_.cb_fast_rem = 0u;
                    }
                    return;
                }
            }
            const bool is_hle_dp_write =
                __builtin_expect(self->pending_indirect_gva_ != 0 || self->pending_direct_dp_skip_, 0) &&
                (cb_pos == self->pending_hle_bv_off_ || cb_pos == self->pending_hle_bi_off_) &&
                self->hle_dp_skip_cached_;
            if (!is_hle_dp_write && (cb_sz == 0 || cb_pos + 4u <= cb_sz)) {
                const uint64_t gva = cb_va + cb_pos;
                const uint64_t page = gva & ~0xFFFull;
                uint8_t* page_ptr = self->ResolveCbPage(page);
                bool is_gpu_ssbo = false;
                if (__builtin_expect(self->current_cb_page_may_ssbo_, 0) &&
                    self->MayTouchGpuWrittenSsbo(gva, 4u)) {
                    self->RecordInlineSsboWrite(gva, &v, 4u);
                    is_gpu_ssbo = self->IsInsideGpuWrittenSsbo(gva, 4u);
                }
                if (page_ptr != nullptr) {
                    uint8_t* dst_p = page_ptr + (gva & 0xFFFu);
                    uint32_t old_v = 0;
                    std::memcpy(&old_v, dst_p, 4);
                    if (old_v == v) {
                        cb_pos += 4u;
                        if (self->prof_frame_) {
                            ++self->prof_cb_noop_;
                            self->prof_cb_inline_ns_ += platform::NowNs() - tp0;
                        }
                        return;
                    }
                    self->PrepareInlineCbufFast(cb_va, cb_sz);
                    std::memcpy(dst_p, &v, 4);
                    if (!is_gpu_ssbo &&
                        (self->last_dirty_cb_page_va_ != page ||
                         self->last_dirty_cb_epoch_ != self->cb_inline_epoch_)) {
                        const uint8_t* dp_now = self->ActiveDirtyPages();
                        if (self->last_dirty_cb_page_va_ != page || dp_now != self->last_dirty_dp_) {
                            self->MarkDirtyHostPtr(self->current_cb_page_ptr_, 4u);
                            self->last_dirty_dp_ = dp_now;
                        }
                        self->last_dirty_cb_page_va_ = page;
                        self->last_dirty_cb_epoch_ = self->cb_inline_epoch_;
                    }
                    cb_pos += 4u;
                    if (!is_gpu_ssbo && !self->current_cb_page_may_ssbo_ && !self->prof_frame_ &&
                        self->pending_indirect_gva_ == 0ull && !self->pending_direct_dp_skip_) {
                        const uint64_t next_gva = cb_va + cb_pos;
                        const uint32_t next_off = static_cast<uint32_t>(next_gva & 0xFFFu);
                        if (next_off != 0u) {
                            const uint32_t pg_rem = 0x1000u - next_off;
                            const uint32_t sz_rem = (cb_sz == 0u) ? pg_rem : ((cb_pos < cb_sz) ? (cb_sz - cb_pos) : 0u);
                            self->jit_ctx_.cb_fast_ptr = page_ptr + next_off;
                            self->jit_ctx_.cb_fast_rem = (pg_rem < sz_rem) ? pg_rem : sz_rem;
                        } else {
                            self->jit_ctx_.cb_fast_rem = 0u;
                        }
                    } else {
                        self->jit_ctx_.cb_fast_rem = 0u;
                    }
                    if (self->prof_frame_) self->prof_cb_inline_ns_ += platform::NowNs() - tp0;
                    return;
                }
            }
            cb_pos += 4u;
        }
        self->jit_ctx_.cb_fast_rem = 0u;
        if (self->prof_frame_) self->prof_cb_inline_ns_ += platform::NowNs() - tp0;
    };
    jit_ctx_.emit_cb_data_bulk_fn = [](const uint32_t* words, uint32_t count, void* u) {
        auto* self = static_cast<Stage1FrontEnd*>(u);
        self->jit_ctx_.cb_fast_rem = 0u;
        if (count == 0u) return;
        const uint64_t tp0 = self->prof_frame_ ? platform::NowNs() : 0ull;
        const uint64_t cb_va = (static_cast<uint64_t>(self->regs_[kM3dCbAddrHi]) << 32) |
                               self->regs_[kM3dCbAddrLo];
        const uint32_t cb_sz = self->regs_[kM3dCbSize];
        uint32_t& cb_pos = self->regs_[kM3dCbPos];
        if (cb_va == 0 || self->gpu_va_fn_ == nullptr ||
            __builtin_expect(self->pending_indirect_gva_ != 0 || self->pending_direct_dp_skip_, 0)) {
            for (uint32_t wi = 0u; wi < count; ++wi) {
                self->jit_ctx_.emit_cb_data_fn(words[wi], u);
            }
            return;
        }
        self->stats_.cb_inline_words += count;
        const uint32_t total_bytes = count * 4u;
        const uint32_t write_bytes = (cb_sz == 0u)
                                         ? total_bytes
                                         : (cb_pos < cb_sz ? std::min<uint32_t>(total_bytes, cb_sz - cb_pos) : 0u);
        if (write_bytes > 0u) {
            const uint32_t eff_sz = cb_sz ? cb_sz : 65536u;
            if (__builtin_expect(!self->prof_frame_ && !self->current_cb_page_may_ssbo_ &&
                                 self->last_inline_cb_va_ == cb_va && self->last_inline_cb_epoch_ == self->cb_inline_epoch_ &&
                                 self->last_inline_cb_size_ >= eff_sz, 1)) {
                const uint64_t gva = cb_va + cb_pos;
                const uint64_t page = gva & ~0xFFFull;
                const uint32_t pg_off = static_cast<uint32_t>(gva & 0xFFFu);
                if (__builtin_expect(page == self->current_cb_page_va_ && self->current_cb_page_ptr_ != nullptr &&
                                     pg_off + write_bytes <= 0x1000u &&
                                     self->last_dirty_cb_page_va_ == page &&
                                     self->last_dirty_cb_epoch_ == self->cb_inline_epoch_, 1)) {
                    std::memcpy(self->current_cb_page_ptr_ + pg_off, words, write_bytes);
                    cb_pos += total_bytes;
                    return;
                }
            }
            const uint64_t gva0 = cb_va + cb_pos;
            const uint32_t pg_off0 = static_cast<uint32_t>(gva0 & 0xFFFu);
            if (__builtin_expect(pg_off0 + write_bytes <= 0x1000u, 1)) {
                const uint64_t page = gva0 & ~0xFFFull;
                uint8_t* page_ptr = self->ResolveCbPage(page);
                bool is_gpu_ssbo = false;
                if (__builtin_expect(self->current_cb_page_may_ssbo_, 0) &&
                    self->MayTouchGpuWrittenSsbo(gva0, write_bytes)) {
                    self->RecordInlineSsboWrite(gva0, words, write_bytes);
                    is_gpu_ssbo = self->IsInsideGpuWrittenSsbo(gva0, write_bytes);
                }
                if (page_ptr != nullptr) {
                    uint8_t* dst_p = page_ptr + pg_off0;
                    if (std::memcmp(dst_p, words, write_bytes) != 0) {
                        self->PrepareInlineCbufFast(cb_va, cb_sz);
                        std::memcpy(dst_p, words, write_bytes);
                        if (!is_gpu_ssbo &&
                            (self->last_dirty_cb_page_va_ != page ||
                             self->last_dirty_cb_epoch_ != self->cb_inline_epoch_)) {
                            self->MarkDirtyHostPtr(page_ptr, 4u);
                            self->last_dirty_cb_page_va_ = page;
                            self->last_dirty_cb_epoch_ = self->cb_inline_epoch_;
                        }
                    }
                }
            } else {
            const uint8_t* src = reinterpret_cast<const uint8_t*>(words);
            uint32_t done = 0u;
            bool changed = false;
            while (done < write_bytes) {
                const uint64_t gva = cb_va + cb_pos + done;
                const uint64_t page = gva & ~0xFFFull;
                const uint32_t pg_off = static_cast<uint32_t>(gva & 0xFFFu);
                const uint32_t take = std::min<uint32_t>(write_bytes - done, 0x1000u - pg_off);
                uint8_t* page_ptr = self->ResolveCbPage(page);
                bool is_gpu_ssbo = false;
                if (__builtin_expect(self->current_cb_page_may_ssbo_, 0) &&
                    self->MayTouchGpuWrittenSsbo(gva, take)) {
                    self->RecordInlineSsboWrite(gva, src + done, take);
                    is_gpu_ssbo = self->IsInsideGpuWrittenSsbo(gva, take);
                }
                if (page_ptr != nullptr) {
                    uint8_t* dst_p = page_ptr + pg_off;
                    if (changed || std::memcmp(dst_p, src + done, take) != 0) {
                        if (!changed) self->PrepareInlineCbufFast(cb_va, cb_sz);
                        std::memcpy(dst_p, src + done, take);
                        if (!is_gpu_ssbo &&
                            (self->last_dirty_cb_page_va_ != page ||
                             self->last_dirty_cb_epoch_ != self->cb_inline_epoch_)) {
                            self->MarkDirtyHostPtr(page_ptr, 4u);
                            self->last_dirty_cb_page_va_ = page;
                            self->last_dirty_cb_epoch_ = self->cb_inline_epoch_;
                        }
                        changed = true;
                    }
                }
                done += take;
            }
            }
        }
        cb_pos += total_bytes;
        if (self->prof_frame_) self->prof_cb_inline_ns_ += platform::NowNs() - tp0;
    };
    jit_ctx_.emit_cb_bind_fn = [](uint32_t st_idx, uint32_t v, void* u) {
        static_cast<Stage1FrontEnd*>(u)->BindConstBufferInline(st_idx, v);
    };
    jit_ctx_.emit_ampere_draw_fn = [](uint32_t indexed_u32, uint32_t v, void* u) {
        auto* self = static_cast<Stage1FrontEnd*>(u);
        self->jit_ctx_.cb_fast_rem = 0u;
        self->KickAmpereDraw(indexed_u32 != 0u, v);
    };
    jit_ctx_.emit_m3d_draw_fn = [](uint32_t is_end, uint32_t v, void* u) {
        auto* self = static_cast<Stage1FrontEnd*>(u);
        if (__builtin_expect(is_end == 0u, 0)) {
            self->regs_[kM3dDrawBegin] = v;
            const uint32_t inst_id = (v >> 26) & 3u;
            if (inst_id == 0u) {
                self->jit_ctx_.cur_instance_idx = 0;
                self->jit_ctx_.cur_draw_subsequent = 0u;
            } else if (inst_id == 1u) {
                ++self->jit_ctx_.cur_instance_idx;
                self->jit_ctx_.cur_draw_subsequent = 1u;
            } else {
                self->jit_ctx_.cur_draw_subsequent = 0u;
            }
            return;
        }
        self->jit_ctx_.cb_fast_rem = 0u;
        const bool indexed = (self->regs_[kM3dIndexCount] > 0 || self->pending_indirect_kind_ == 2u);
        uint32_t vcnt = 3u;
        if (indexed && self->regs_[kM3dIndexCount] > 0) {
            vcnt = self->regs_[kM3dIndexCount];
        } else if (self->pending_indirect_kind_ != 0u) {
            vcnt = 0u;
        } else if (self->regs_[kM3dVertexCount] > 0) {
            vcnt = self->regs_[kM3dVertexCount];
        }
        if (self->pending_indirect_kind_ == 0u && (vcnt == 0 || vcnt > 1048576u)) vcnt = 3u;
        if (self->jit_ctx_.cur_draw_subsequent != 0u &&
            self->jit_ctx_.state_dirty_mask == 0u &&
            self->pending_indirect_kind_ == 0u &&
            !self->draws_.empty() && !self->passes_.empty() &&
            self->draws_.back().pass_index == self->passes_.back().pass_index &&
            self->draws_.back().vertex_count == vcnt &&
            ((self->draws_.back().draw_flags & 1u) != 0u) == indexed) {
            ++self->draws_.back().instance_count;
        } else {
            ++self->stats_.direct_draws;
            self->EmitDrawPacket(vcnt, 1, indexed);
        }
        self->jit_ctx_.cur_draw_subsequent = 0u;
        self->regs_[kM3dVertexCount] = 0;
        self->regs_[kM3dIndexCount] = 0;
    };
    jit_ctx_.emit_root_fn = [](uint32_t is_load, uint32_t v, void* u) {
        auto* self = static_cast<Stage1FrontEnd*>(u);
        if (is_load == 0u) {
            self->root_table_sel_ = v & 7u;
            self->root_table_off_ = (v >> 8) & 0xFFu;
            return;
        }
        self->LoadAmpereRootWord(v);
    };
    jit_ctx_.emit_shadow_ctrl_fn = [](uint32_t v, void* u) {
        auto* self = static_cast<Stage1FrontEnd*>(u);
        self->jit_ctx_.cb_fast_rem = 0u;
        self->SetShadowRamMode(v);
    };
    jit_ctx_.step_budget = 4096;
    jit_ctx_.user = this;
    jit_ctx_.fast_regs = regs_;
    jit_ctx_.fast_action = method_needs_action_;
    jit_ctx_.dma_fifo = nullptr;
    jit_ctx_.dma_fifo_pos = 0;
    jit_ctx_.dma_fifo_len = 0;
    jit_ctx_.fast_dirty = reg_dirty_bits_;
    jit_ctx_.shadow_saved = shadow_saved_;
    jit_ctx_.fast_reg_count = kJitRegCap;
    jit_ctx_.state_dirty_mask = kDirtyAll;

    std::memset(compute_method_needs_action_, 0, sizeof(compute_method_needs_action_));
    for (uint32_t m = kM3dMmeCodePtr; m <= kM3dMmeBindData; ++m) compute_method_needs_action_[m] = 1;
    for (uint32_t m = 0x60u; m <= 0x64u; ++m) compute_method_needs_action_[m] = 1;
    compute_method_needs_action_[0x6Cu] = 1;
    compute_method_needs_action_[0x6Du] = 1;
    const uint32_t comp_action_methods[] = {
        0x000u, 0x004u, 0x005u, 0x006u, 0x007u, 0x009u, 0x00Bu, 0x00Du,
        0x017u, 0x018u, 0x019u, 0x01Au, 0x01Bu, 0x01Eu,
        0x044u, 0x05Au, 0x087u, 0x0A5u, 0x369u, 0x3DDu, 0x483u, 0x484u, 0x4A2u, 0x4CCu, 0x4CDu, 0x4CEu, 0x509u, 0x50Au, 0x5A6u,
        0x0AFu, 0x0B0u, 0x107u, kM3dSemReport,
        kM3dMmeDmaRead, kM3dMmeDmaReadFifoed, kM3dMmeDmaWrite, kM3dMmeDmaReduction, kM3dMmeDmaSync,
    };
    for (uint32_t m : comp_action_methods) compute_method_needs_action_[m] = 1;
    if (compute_mme64_jit_.Init(1 * 1024 * 1024)) {
        compute_mme64_jit_.SetFastActionTable(compute_method_needs_action_, 0x800u);
        compute_mme64_jit_.SetTrustFastTables(true);
        compute_mme64_.AttachJit(&compute_mme64_jit_);
    }
    if (compute_on3d_mme64_jit_.Init(1 * 1024 * 1024)) {
        compute_on3d_mme64_jit_.SetFastActionTable(compute_method_needs_action_, 0x800u);
        compute_on3d_mme64_jit_.SetTrustFastTables(true);
        compute_on3d_mme64_.AttachJit(&compute_on3d_mme64_jit_);
        platform::Log("stage1: Compute MME64 Zen 2 JIT attached (1 MiB)");
    }
    std::memset(&compute_jit_ctx_, 0, sizeof(compute_jit_ctx_));
    compute_jit_ctx_.data_ram = channels_[cur_channel_].dram;
    compute_jit_ctx_.read_fn = [](uint32_t m, void* u) -> uint32_t {
        auto* self = static_cast<Stage1FrontEnd*>(u);
        return m < 0x800u ? self->compute_regs_[m] : 0u;
    };
    compute_jit_ctx_.emit_fn = [](uint32_t m, uint32_t v, void* u) {
        auto* self = static_cast<Stage1FrontEnd*>(u);
        if (m < 0x800u && !self->compute_method_needs_action_[m]) {
            self->compute_regs_[m] = v;
            return;
        }
        if (m == 0x6Du && self->TryFastUpload0x6d(1u, v)) {
            return;
        }
        if (self->TryFastComputeAction(m, v)) {
            return;
        }
        self->WriteMethod(m, v, 1);
    };
    compute_jit_ctx_.step_budget = 4096;
    compute_jit_ctx_.user = this;
    compute_jit_ctx_.fast_regs = compute_regs_;
    compute_jit_ctx_.fast_action = compute_method_needs_action_;
    compute_jit_ctx_.dma_fifo = nullptr;
    compute_jit_ctx_.dma_fifo_pos = 0;
    compute_jit_ctx_.dma_fifo_len = 0;
    compute_jit_ctx_.fast_reg_count = 0x800u;
}


void Stage1FrontEnd::RestoreConstBuffer(uint32_t stage, uint32_t slot, uint64_t va, uint32_t size, bool enabled) {
    if (slot >= 18u || stage > 4u || !enabled || va == 0) return;
    static constexpr uint8_t kRestoreStLut[5] = {0u, 4u, 3u, 2u, 1u};
    const uint32_t st_idx = kRestoreStLut[stage];
    cbuf_bound_mask_[st_idx] |= 1u << slot;
    cbuf_dirty_mask_[st_idx] |= 1u << slot;
    IndexCbuf(st_idx, slot, va, size);
    cbuf_tracked_size_[st_idx][slot] = 0;
    bound_cbuf_va_[st_idx][slot] = va;
    bound_cbuf_size_[st_idx][slot] = size;
    ++cbuf_ver_;
}

void Stage1FrontEnd::RestoreMacroDataRam(const uint32_t* words, size_t count) {
    const size_t n = count < Mme64Interpreter::kDataRamWords ? count : Mme64Interpreter::kDataRamWords;
    if (words) std::memcpy(channels_[cur_channel_].dram, words, n * sizeof(uint32_t));
}

void Stage1FrontEnd::RestoreComputeState(const uint32_t* regs, size_t count, bool uploaded) {
    const size_t n = count < 0x800u ? count : 0x800u;
    if (regs) std::memcpy(compute_regs_, regs, n * sizeof(uint32_t));
    channels_[cur_channel_].compute_uploaded = uploaded;
    channels_[cur_channel_].compute_positions_bound = uploaded;
}

void Stage1FrontEnd::RestoreGraphicsMacros(const uint32_t* code, size_t code_words, const uint32_t* positions, size_t slots) {
    if (!code || !positions) return;
    const size_t n = code_words < mme_code_ram_.size() ? code_words : mme_code_ram_.size();
    std::memcpy(mme_code_ram_.data(), code, n * sizeof(uint32_t));
    std::memcpy(mme_positions_, positions, (slots < 256u ? slots : 256u) * sizeof(uint32_t));
    mme_dirty_ = true;
    compute_on3d_dirty_ = true;
    UpdateFast3dFlags();
}

void Stage1FrontEnd::RestoreComputeMacros(const uint32_t* code, size_t code_words, const uint32_t* positions, size_t slots) {
    if (!code || !positions) return;
    const size_t n = code_words < compute_mme_code_ram_.size() ? code_words : compute_mme_code_ram_.size();
    std::memcpy(compute_mme_code_ram_.data(), code, n * sizeof(uint32_t));
    std::memcpy(compute_mme_positions_, positions, (slots < 256u ? slots : 256u) * sizeof(uint32_t));
    compute_mme_dirty_ = true;
}

void Stage1FrontEnd::RestoreMaxwell3DRegs(const uint32_t* regs, size_t count) {
    if (!regs) return;
    const size_t n = count < kNumRegs ? count : kNumRegs;
    std::memcpy(regs_, regs, n * sizeof(uint32_t));
    ClearShadowSavedFlags();
    shadow_ram_mode_ = 0xFFu;
    SetShadowRamMode(regs_[kM3dMmeShadowRamControl]);
    zpass_enabled_ = (regs_[kM3dSetZpassPixelCount] & 1u) != 0u;
    jit_ctx_.state_dirty_mask = kDirtyAll;
    cached_prog_simple_ = false;
    ds_state_dirty_ = true;
    program_region_va_ = (static_cast<uint64_t>(regs_[kM3dProgramRegionHi]) << 32) | regs_[kM3dProgramRegionLo];
    for (uint32_t st = 0; st < 6; ++st) {
        const uint32_t base = kM3dPipelineBase + st * 0x10;
        const uint64_t native_va =
            (static_cast<uint64_t>(regs_[base + 5] & 0xFFu) << 32) | regs_[base + 6];
        if (native_va != 0) {
            RecordShaderVa(st, native_va);
        }
    }
}

void Stage1FrontEnd::RestoreMaxwell3DShadowRegs(const uint32_t* shadow_regs, size_t count) {
    if (!shadow_regs) return;
    const size_t n = count < kNumRegs ? count : kNumRegs;
    ClearShadowSavedFlags();
    for (size_t m = 0x80u; m < n; ++m) {
        if (!shadow_excluded_[m] && shadow_regs[m] != regs_[m]) {
            shadow_regs_[m] = shadow_regs[m];
            shadow_saved_[m] = 1u;
            method_needs_action_[m] |= 2u;
            ++shadow_dirty_cnt_;
        }
    }
    RebuildShadowBlkMask();
    SetShadowRamMode(regs_[kM3dMmeShadowRamControl]);
}

void Stage1FrontEnd::ReserveFrame() {
    passes_.reserve(frame_limits::kMaxPassesPerFrame);
    draws_.reserve(kDrawCapacity);
    draw_resources_.reserve(kDrawCapacity);
    draw_arenas_.Reserve();
    computes_.reserve(2048);
    gpu_copies_.reserve(1024);
    occ_spans_.reserve(1024);
    occ_queries_.reserve(1024);
    inline_copy_data_.reserve(1024u * 1024u);
    active_vb_ranges_.reserve(32768u);
}

void Stage1FrontEnd::RecordRawPushbuf(int32_t channel_id, const uint32_t* words, size_t count,
                                      uint64_t base_gpu_va, uint32_t next_hdr) {
    if (!raw_capture_active_ || !captured_stage1_ || !words || count == 0u) return;
    constexpr size_t kMaxCaptureWords = 12u * 1024u * 1024u; // 48 MiB raw cap
    if (count > kMaxCaptureWords || raw_capture_words_ > kMaxCaptureWords - count ||
        captured_stage1_->pushbufs.size() >= 262144u) {
        return;
    }
    MframeRawPushbuf pb{};
    pb.channel_id = channel_id;
    pb.next_hdr = next_hdr;
    pb.base_gpu_va = base_gpu_va;
    pb.words.assign(words, words + count);
    raw_capture_words_ += count;
    captured_stage1_->pushbufs.push_back(std::move(pb));
}

void Stage1FrontEnd::NoteRawCaptureReadRange(uint64_t gva, uint64_t bytes) const {
    if (!raw_capture_active_ || !captured_stage1_ || gva < 0x100000ull || bytes == 0ull ||
        bytes > UINT64_MAX - gva || captured_stage1_->read_pages.size() >= 16384u) {
        return;
    }
    uint64_t done = 0ull;
    while (done < bytes && captured_stage1_->read_pages.size() < 16384u) {
        const uint64_t cva = TranslateGpuToCpuVa(gva + done);
        if (cva >= 0x100000ull) {
            captured_stage1_->read_pages.push_back(cva & ~0xFFFull);
        }
        const uint64_t step = 4096ull - ((gva + done) & 0xFFFull);
        done += (bytes - done < step) ? (bytes - done) : step;
    }
}

void Stage1FrontEnd::CaptureStateSnapshot(MframeStage1Snapshot& out) const {
    out = {};
    out.cur_channel = cur_channel_;
    out.seen_maxwell_class = seen_maxwell_class_ ? 1u : 0u;
    out.seen_ampere_class = seen_ampere_class_ ? 1u : 0u;
    std::memcpy(out.mme_positions, mme_positions_, sizeof(out.mme_positions));
    std::memcpy(out.compute_mme_positions, compute_mme_positions_, sizeof(out.compute_mme_positions));
    out.mme_code_ram = mme_code_ram_;
    out.compute_mme_code_ram = compute_mme_code_ram_;
    out.channels.resize(channel_count_);
    for (uint32_t s = 0u; s < channel_count_; ++s) {
        auto& dst = out.channels[s];
        const auto& ch = channels_[s];
        dst.id = ch.id;
        dst.compute_uploaded = ch.compute_uploaded ? 1u : 0u;
        dst.compute_positions_bound = ch.compute_positions_bound ? 2u : 1u;
        std::memcpy(dst.compute_regs, ch.compute_regs, sizeof(dst.compute_regs));
        std::memcpy(dst.dram, ch.dram, sizeof(dst.dram));
        if (s == cur_channel_) {
            dst.compute_tex_cb_index = compute_tex_cb_index_;
            dst.compute_mme_write_offset = compute_mme_write_offset_;
            dst.compute_mme_bind_ptr = compute_mme_bind_ptr_;
            std::memcpy(dst.subch_class, subch_class_, sizeof(dst.subch_class));
            dst.dma_src_addr = dma_src_addr_;
            dst.dma_dst_addr = dma_dst_addr_;
            dst.dma_pitch_in = dma_pitch_in_;
            dst.dma_pitch_out = dma_pitch_out_;
            dst.dma_line_len = dma_line_len_;
            dst.dma_line_count = dma_line_count_;
            std::memcpy(dst.dma_remap, dma_remap_, sizeof(dst.dma_remap));
            std::memcpy(dst.dma_dst_params, dma_dst_params_, sizeof(dst.dma_dst_params));
            std::memcpy(dst.dma_src_params, dma_src_params_, sizeof(dst.dma_src_params));
        } else {
            dst.compute_tex_cb_index = ch.compute_tex_cb_index;
            dst.compute_mme_write_offset = ch.compute_mme_write_offset;
            dst.compute_mme_bind_ptr = ch.compute_mme_bind_ptr;
            std::memcpy(dst.subch_class, ch.subch_class, sizeof(dst.subch_class));
            dst.dma_src_addr = ch.dma_src_addr;
            dst.dma_dst_addr = ch.dma_dst_addr;
            dst.dma_pitch_in = ch.dma_pitch_in;
            dst.dma_pitch_out = ch.dma_pitch_out;
            dst.dma_line_len = ch.dma_line_len;
            dst.dma_line_count = ch.dma_line_count;
            std::memcpy(dst.dma_remap, ch.dma_remap, sizeof(dst.dma_remap));
            std::memcpy(dst.dma_dst_params, ch.dma_dst_params, sizeof(dst.dma_dst_params));
            std::memcpy(dst.dma_src_params, ch.dma_src_params, sizeof(dst.dma_src_params));
        }
        if (s == active_3d_channel_) {
            dst.shadow_ram_mode = shadow_ram_mode_;
            dst.shadow_dirty_cnt = shadow_dirty_cnt_;
            dst.mme_write_offset = mme_write_offset_;
            dst.mme_bind_ptr = mme_bind_ptr_;
            dst.root_table_sel = root_table_sel_;
            dst.root_table_off = root_table_off_;
            dst.root_tables_loaded = root_tables_loaded_ ? 1u : 0u;
            dst.zeta_va = current_zeta_va_;
            dst.tic_pool_va = tic_pool_va_;
            dst.tsc_pool_va = tsc_pool_va_;
            dst.program_region_va = program_region_va_;
            std::memcpy(dst.bound_cbuf_va, bound_cbuf_va_, sizeof(dst.bound_cbuf_va));
            std::memcpy(dst.bound_cbuf_size, bound_cbuf_size_, sizeof(dst.bound_cbuf_size));
            std::memcpy(dst.cbuf_bound_mask, cbuf_bound_mask_, sizeof(dst.cbuf_bound_mask));
            std::memcpy(dst.root_tables, root_tables_, sizeof(dst.root_tables));
            std::memcpy(dst.regs, regs_, kNumRegs * sizeof(uint32_t));
            std::memcpy(dst.shadow_regs, shadow_regs_, kNumRegs * sizeof(uint32_t));
            std::memcpy(dst.shadow_saved, shadow_saved_, kNumRegs * sizeof(uint8_t));
        } else {
            dst.shadow_ram_mode = ch.shadow_ram_mode;
            dst.shadow_dirty_cnt = ch.shadow_dirty_cnt;
            dst.mme_write_offset = ch.mme_write_offset;
            dst.mme_bind_ptr = ch.mme_bind_ptr;
            dst.root_table_sel = ch.root_table_sel;
            dst.root_table_off = ch.root_table_off;
            dst.root_tables_loaded = ch.root_tables_loaded ? 1u : 0u;
            dst.zeta_va = ch.zeta_va;
            dst.tic_pool_va = ch.tic_pool_va;
            dst.tsc_pool_va = ch.tsc_pool_va;
            dst.program_region_va = ch.program_region_va;
            std::memcpy(dst.bound_cbuf_va, ch.bound_cbuf_va, sizeof(dst.bound_cbuf_va));
            std::memcpy(dst.bound_cbuf_size, ch.bound_cbuf_size, sizeof(dst.bound_cbuf_size));
            std::memcpy(dst.cbuf_bound_mask, ch.cbuf_bound_mask, sizeof(dst.cbuf_bound_mask));
            std::memcpy(dst.root_tables, ch.root_tables, sizeof(dst.root_tables));
            std::memcpy(dst.regs, ch.regs, kNumRegs * sizeof(uint32_t));
            std::memcpy(dst.shadow_regs, ch.shadow_regs, kNumRegs * sizeof(uint32_t));
            std::memcpy(dst.shadow_saved, ch.shadow_saved, kNumRegs * sizeof(uint8_t));
        }
        std::memcpy(dst.fermi2d_regs, (s == active_2d_channel_) ? fermi2d_regs_ : ch.fermi2d_regs,
                    sizeof(dst.fermi2d_regs));
    }
    // Preserve completed descriptors too. A late decrement can still accrue
    // on one before its address is reused by a later launch.
    if (qmd_sched_used_ > 0u) {
        out.qmd_entries.reserve(qmd_sched_used_);
        for (const auto& q : qmd_sched_) {
            if (q.addr) out.qmd_entries.push_back({q.addr, q.deps, q.deferred, q.loaded,
                                                   q.scheduled, q.completed, q.waited_on_dep});
        }
    }
    if (sem_table_used_ > 0u) {
        out.sem_entries.reserve(sem_table_used_);
        for (const auto& e : sem_table_) {
            if (e.addr != 0ull) out.sem_entries.push_back({e.addr, e.value, e.flags, {}});
        }
    }
    // Serialize oldest first. Empty slots left by a retired MSAA surface
    // still occupy a position, so the next insertion evicts the same entry.
    const auto msaa_count = std::min(recent_msaa_next_, kRecentMsaaSlots);
    for (uint32_t i = 0; i < msaa_count; ++i) {
        const auto& m = recent_msaa_surfaces_[(recent_msaa_next_ - msaa_count + i) % kRecentMsaaSlots];
        out.msaa_surfaces.push_back({m.va, m.log2_x, m.log2_y, {}});
    }
    const auto rt_count = std::min(recent_rt_next_, kRecentRtSlots);
    for (uint32_t i = 0; i < rt_count; ++i) {
        const auto& r = recent_rt_vas_[(recent_rt_next_ - rt_count + i) % kRecentRtSlots];
        out.recent_rts.push_back({r.va, r.end_va});
    }
}

bool Stage1FrontEnd::RestoreStateSnapshot(const MframeStage1Snapshot& in) {
    if (!ValidateStage1Snapshot(in)) return false;
    InvalidateSubseqFold();
    seen_maxwell_class_ = (in.seen_maxwell_class != 0u);
    seen_ampere_class_ = (in.seen_ampere_class != 0u);
    if (!in.mme_code_ram.empty()) {
        if (mme_code_ram_.size() < in.mme_code_ram.size()) mme_code_ram_.resize(in.mme_code_ram.size(), 0u);
        std::memcpy(mme_code_ram_.data(), in.mme_code_ram.data(), in.mme_code_ram.size() * sizeof(uint32_t));
    }
    if (!in.compute_mme_code_ram.empty()) {
        if (compute_mme_code_ram_.size() < in.compute_mme_code_ram.size()) {
            compute_mme_code_ram_.resize(in.compute_mme_code_ram.size(), 0u);
        }
        std::memcpy(compute_mme_code_ram_.data(), in.compute_mme_code_ram.data(),
                    in.compute_mme_code_ram.size() * sizeof(uint32_t));
    }
    std::memcpy(mme_positions_, in.mme_positions, sizeof(mme_positions_));
    std::memcpy(compute_mme_positions_, in.compute_mme_positions, sizeof(compute_mme_positions_));
    mme_dirty_ = true;
    compute_mme_dirty_ = true;
    compute_on3d_dirty_ = true;
    UpdateFast3dFlags();

    const uint32_t cnt = static_cast<uint32_t>(in.channels.size());
    channel_count_ = cnt;
    cur_channel_ = in.cur_channel;
    active_3d_channel_ = cur_channel_;
    active_2d_channel_ = cur_channel_;
    for (uint32_t s = 0u; s < cnt; ++s) {
        const auto& src = in.channels[s];
        auto& ch = channels_[s];
        ch = ChannelState{};
        ch.id = src.id;
        ch.shadow_ram_mode = src.shadow_ram_mode;
        ch.shadow_dirty_cnt = src.shadow_dirty_cnt;
        ch.compute_tex_cb_index = src.compute_tex_cb_index;
        ch.mme_write_offset = src.mme_write_offset;
        ch.mme_bind_ptr = src.mme_bind_ptr;
        ch.compute_mme_write_offset = src.compute_mme_write_offset;
        ch.compute_mme_bind_ptr = src.compute_mme_bind_ptr;
        ch.root_table_sel = src.root_table_sel;
        ch.root_table_off = src.root_table_off;
        ch.root_tables_loaded = (src.root_tables_loaded != 0u);
        ch.compute_uploaded = (src.compute_uploaded != 0u);
        ch.compute_positions_bound = (src.compute_positions_bound == 0u)
                                         ? ch.compute_uploaded
                                         : (src.compute_positions_bound == 2u);
        std::memcpy(ch.subch_class, src.subch_class, sizeof(ch.subch_class));
        ch.zeta_va = src.zeta_va;
        ch.tic_pool_va = src.tic_pool_va;
        ch.tsc_pool_va = src.tsc_pool_va;
        ch.program_region_va = src.program_region_va;
        std::memcpy(ch.bound_cbuf_va, src.bound_cbuf_va, sizeof(ch.bound_cbuf_va));
        std::memcpy(ch.bound_cbuf_size, src.bound_cbuf_size, sizeof(ch.bound_cbuf_size));
        std::memcpy(ch.cbuf_bound_mask, src.cbuf_bound_mask, sizeof(ch.cbuf_bound_mask));
        std::memcpy(ch.root_tables, src.root_tables, sizeof(ch.root_tables));
        ch.dma_src_addr = src.dma_src_addr;
        ch.dma_dst_addr = src.dma_dst_addr;
        ch.dma_pitch_in = src.dma_pitch_in;
        ch.dma_pitch_out = src.dma_pitch_out;
        ch.dma_line_len = src.dma_line_len;
        ch.dma_line_count = src.dma_line_count;
        std::memcpy(ch.dma_remap, src.dma_remap, sizeof(ch.dma_remap));
        std::memcpy(ch.dma_dst_params, src.dma_dst_params, sizeof(ch.dma_dst_params));
        std::memcpy(ch.dma_src_params, src.dma_src_params, sizeof(ch.dma_src_params));
        ch.dma_dst_origin_x = ch.dma_dst_params[5] & 0xFFFFu;
        ch.dma_dst_origin_y = (ch.dma_dst_params[5] >> 16) & 0xFFFFu;
        ch.dma_src_origin_x = ch.dma_src_params[5] & 0xFFFFu;
        ch.dma_src_origin_y = (ch.dma_src_params[5] >> 16) & 0xFFFFu;
        std::memcpy(ch.regs, src.regs, kNumRegs * sizeof(uint32_t));
        std::memcpy(ch.shadow_regs, src.shadow_regs, kNumRegs * sizeof(uint32_t));
        std::memcpy(ch.shadow_saved, src.shadow_saved, kNumRegs * sizeof(uint8_t));
        std::memcpy(ch.compute_regs, src.compute_regs, sizeof(ch.compute_regs));
        std::memcpy(ch.dram, src.dram, sizeof(ch.dram));
        std::memcpy(ch.fermi2d_regs, src.fermi2d_regs, sizeof(ch.fermi2d_regs));
    }

    const ChannelState& n = channels_[cur_channel_];
    ClearShadowSavedFlags();
    std::memcpy(subch_class_, n.subch_class, sizeof(subch_class_));
    std::memcpy(regs_, n.regs, kNumRegs * sizeof(uint32_t));
    std::memcpy(shadow_regs_, n.shadow_regs, kNumRegs * sizeof(uint32_t));
    std::memcpy(shadow_saved_, n.shadow_saved, kNumRegs * sizeof(uint8_t));
    shadow_dirty_cnt_ = 0u;
    for (size_t m = 0x80u; m < kNumRegs; ++m) {
        if (shadow_saved_[m]) {
            method_needs_action_[m] |= 2u;
            ++shadow_dirty_cnt_;
        }
    }
    RebuildShadowBlkMask();
    shadow_ram_mode_ = 0xFFu;
    SetShadowRamMode(n.shadow_ram_mode);
    cached_prog_simple_ = false;
    jit_ctx_.state_dirty_mask |= kDirtyProg;
    RefreshSubchFlags();
    regs_[kM3dMmeShadowRamControl] = (regs_[kM3dMmeShadowRamControl] & ~3u) | shadow_ram_mode_;
    zpass_enabled_ = (regs_[kM3dSetZpassPixelCount] & 1u) != 0u;
    current_zeta_va_ = n.zeta_va;
    tic_pool_va_ = n.tic_pool_va;
    tsc_pool_va_ = n.tsc_pool_va;
    program_region_va_ = n.program_region_va;
    std::memcpy(bound_cbuf_va_, n.bound_cbuf_va, sizeof(bound_cbuf_va_));
    std::memcpy(bound_cbuf_size_, n.bound_cbuf_size, sizeof(bound_cbuf_size_));
    std::memcpy(cbuf_bound_mask_, n.cbuf_bound_mask, sizeof(cbuf_bound_mask_));
    std::memcpy(root_tables_, n.root_tables, sizeof(root_tables_));
    root_table_sel_ = n.root_table_sel;
    root_table_off_ = n.root_table_off;
    root_tables_loaded_ = n.root_tables_loaded;
    root_tables_dirty_ = root_tables_loaded_;
    root_tables_host_va_ = 0;
    dma_src_addr_ = n.dma_src_addr;
    dma_dst_addr_ = n.dma_dst_addr;
    dma_pitch_in_ = n.dma_pitch_in;
    dma_pitch_out_ = n.dma_pitch_out;
    dma_line_len_ = n.dma_line_len;
    dma_line_count_ = n.dma_line_count;
    std::memcpy(dma_remap_, n.dma_remap, sizeof(dma_remap_));
    std::memcpy(dma_dst_params_, n.dma_dst_params, sizeof(dma_dst_params_));
    std::memcpy(dma_src_params_, n.dma_src_params, sizeof(dma_src_params_));
    dma_src_origin_x_ = n.dma_src_origin_x;
    dma_src_origin_y_ = n.dma_src_origin_y;
    dma_dst_origin_x_ = n.dma_dst_origin_x;
    dma_dst_origin_y_ = n.dma_dst_origin_y;
    split_method_end_ = 0;
    parked_split_count_ = 0;
    uint32_t capacity = kInitialQmdSchedCap;
    while (capacity < in.qmd_entries.size() * 2u && capacity < kMaxQmdSchedCap) capacity *= 2u;
    ClearQmdSched(capacity);
    for (const auto& q : in.qmd_entries) {
        // The validated keys are distinct and the table fits all entries.
        // Do not compact completed descriptors partway through restoration.
        auto* dst = FindOrAllocQmdSched(q.addr, true);
        *dst = {q.addr, q.deps, q.deferred, q.loaded != 0, q.scheduled != 0,
                q.completed != 0, q.waited_on_dep != 0};
    }
    std::memcpy(fermi2d_regs_, n.fermi2d_regs, sizeof(fermi2d_regs_));
    mme_write_offset_ = n.mme_write_offset;
    mme_bind_ptr_ = n.mme_bind_ptr;
    compute_mme_write_offset_ = n.compute_mme_write_offset;
    compute_mme_bind_ptr_ = n.compute_mme_bind_ptr;
    compute_tex_cb_index_ = n.compute_tex_cb_index;
    std::memset(cbuf_host_va_, 0, sizeof(cbuf_host_va_));
    std::memset(cbuf_host_sz_, 0, sizeof(cbuf_host_sz_));
    std::memset(cbuf_tracked_size_, 0, sizeof(cbuf_tracked_size_));
    std::memset(cbuf_candidates_, 0, sizeof(cbuf_candidates_));
    for (uint32_t st = 0u; st < 5u; ++st) {
        cbuf_dirty_mask_[st] = cbuf_bound_mask_[st];
        uint32_t bm = cbuf_bound_mask_[st];
        while (bm != 0u) {
            const uint32_t sl = static_cast<uint32_t>(__builtin_ctz(bm));
            bm &= bm - 1u;
            IndexCbuf(st, sl, bound_cbuf_va_[st][sl], bound_cbuf_size_[st][sl]);
        }
        cbuf_is_inline_mask_[st] = 0u;
    }
    ClearSemTable(static_cast<uint32_t>(in.sem_entries.size() * 2u));
    for (const auto& se : in.sem_entries) {
        if (se.addr == 0ull) continue;
        for (uint32_t h = SemSlotHash(se.addr), p = 0u; p <= sem_table_mask_; ++p) {
            auto& slot = sem_table_[(h + p) & sem_table_mask_];
            if (slot.addr == 0ull || slot.addr == se.addr) {
                if (slot.addr == 0ull) ++sem_table_used_;
                slot.addr = se.addr;
                slot.value = se.value;
                slot.flags = se.flags;
                slot.producer_mask = kProdNone;
                sem_words_.Add(se.addr);
                break;
            }
        }
    }
    for (auto& m : recent_msaa_surfaces_) m = {};
    recent_msaa_next_ = 0u;
    last_msaa_idx_ = 0u;
    for (const auto& m : in.msaa_surfaces) {
        recent_msaa_surfaces_[recent_msaa_next_++] = {m.va, m.log2_x, m.log2_y};
    }
    for (auto& r : recent_rt_vas_) r = {};
    last_recent_rt_idx_ = 0u;
    recent_rt_next_ = 0u;
    for (const auto& r : in.recent_rts) {
        RecordRecentRtVa(r.va, r.end_va);
    }
    ++cbuf_ver_;
    last_cbuf_ver_ = 0;
    last_cbuf_stages_ = 0;
    last_cbuf_block_ = nullptr;
    jit_ctx_.state_dirty_mask = kDirtyAll | kDirtyRt;
    ds_state_dirty_ = true;
    channel_rt_stale_ = true;
    st_cache_raw_valid_ = false;
    BindChannel();
    // The capture may have been armed on the new process's empty parser.
    // Replay must start before its first pushbuffer, with the restored MME
    // banks and channel state. Do not advance the frame epoch a second time.
    if (raw_capture_active_ && captured_stage1_ && captured_stage1_->pushbufs.empty())
        CaptureStateSnapshot(captured_stage1_->snapshot);
    return true;
}

void Stage1FrontEnd::ExchangeFrame(FrameArena& frame) {
    InvalidateSubseqFold();
    frame.stage1_capture.Clear();
    if (captured_stage1_) {
        std::swap(*captured_stage1_, frame.stage1_capture);
    }
    raw_capture_active_ = false;
    raw_capture_words_ = 0u;
    if (tic_pool_snap_needed_ || tsc_pool_snap_needed_) {
        SnapshotActiveTicTscPools(tic_pool_snap_needed_, tsc_pool_snap_needed_);
    }
    tic_tsc_snaps_.Swap(frame.tic_tsc_snaps);
    tic_tsc_snaps_.Clear();
    tic_snap_patched_draws_ = 0u;
    tic_snap_patched_comps_ = 0u;
    tsc_snap_patched_draws_ = 0u;
    tsc_snap_patched_comps_ = 0u;
    last_tic_snap_id_ = 0u;
    last_tsc_snap_id_ = 0u;
    tic_pool_snap_needed_ = false;
    tsc_pool_snap_needed_ = false;
    tic_pool_dma_dirty_ = false;
    tsc_pool_dma_dirty_ = false;
    passes_.swap(frame.passes);
    draws_.swap(frame.draws);
    draw_resources_.swap(frame.resources);
    draw_arenas_.Swap(frame.arenas);
    cur_draw_state_ = nullptr;
    ds_state_dirty_ = true;
    last_cbuf_block_ = nullptr;
    if (++def_page_epoch_ == 0u) {
        std::memset(deferred_pages_.get(), 0, 4096u * sizeof(DeferredPage));
        def_page_epoch_ = 1u;
    }
    InvalidateAllPrepCache();
    prep_cache_next_ = 0u;
    std::fill_n(inline_scanned_, 128, InlineScan{});
    computes_.swap(frame.computes);
    gpu_copies_.swap(frame.copies);
    inline_copy_data_.swap(frame.inline_data);
    occ_spans_.swap(frame.spans);
    occ_queries_.swap(frame.queries);
    frame.invalidations.clear();
    frame.cpu_tex_uploads.clear();
    frame.native_order_writes.clear();
    frame.shader_cache_invalidated = false;
    // A DMA-only empty present has no resolve. Carry those invalidations
    // forward until a frame actually consumes the texture cache.
    if (!frame.passes.empty() || !frame.computes.empty() || !frame.copies.empty()) {
        dma_tex_invalidations_.swap(frame.invalidations);
        dma_cpu_tex_uploads_.swap(frame.cpu_tex_uploads);
        sw_native_order_writes_.swap(frame.native_order_writes);
        frame.shader_cache_invalidated = shader_cache_invalidated_;
        shader_cache_invalidated_ = false;
    }
    if (draws_.capacity() < kDrawCapacity || draw_resources_.capacity() < kDrawCapacity ||
        passes_.capacity() < frame_limits::kMaxPassesPerFrame ||
        computes_.capacity() < 2048u || gpu_copies_.capacity() < 1024u ||
        inline_copy_data_.capacity() < 512u * 1024u || active_vb_ranges_.capacity() < 32768u ||
        draw_arenas_.cbuf_chunks.empty()) ReserveFrame();
}

void Stage1FrontEnd::BeginFrame(uint32_t frame_slot) {
    ++stage1_frame_seq_;
    submission_ = {};
    std::memset(resumed_producers_, 0, sizeof(resumed_producers_));
    const bool want_raw = raw_capture_armed_ ||
        (dbg_state_ != nullptr && dbg_state_->req_mframe.load(std::memory_order_relaxed) != 0u);
    if (captured_stage1_) captured_stage1_->Clear();
    raw_capture_words_ = 0u;
    raw_capture_active_ = want_raw;
    if (__builtin_expect(want_raw, 0)) {
        if (!captured_stage1_) captured_stage1_ = std::make_unique<MframeStage1Data>();
        CaptureStateSnapshot(captured_stage1_->snapshot);
    }
#ifndef MARIACHII_PUBLIC_BUILD
    {
        bool hot_ok = false;
        bool hot_handled = false;
        MARIACHII_HOT_CALL_GUARDED(hot::HotSlot::Stage1Prep, hot::HotStage1Ops,
                                   hot::HotReaderId::Stage1GpuThread, on_frame_begin,
                                   hot_ok, hot_handled, frame_slot, stage1_frame_seq_);
        (void)hot_ok;
        (void)hot_handled;
    }
#endif
    for (uint32_t s = 0; s < channel_count_; ++s) {
        channels_[s].producer_mask = kProdNone;
    }
    // Released values can outlive a frame. Its producer bits cannot. Avoid
    // walking the entire retained address history except when epochs wrap.
    if (++sem_producer_epoch_ == 0) {
        for (auto& e : sem_table_) e.producer_epoch = 0;
        sem_producer_epoch_ = 1;
    }
    passes_.clear();
    pass_cap_warned_ = false;
    pending_fifo_indirect_count_gva_ = 0ull;
    pending_indirect_count_gva_ = 0ull;
    pending_indirect_max_draws_ = 1u;
    pending_indirect_stride_ = 0u;
    force_pass_boundary_ = false;
    draws_.clear();
    draw_resources_.clear();
    draw_arenas_.Reset();
    cur_draw_state_ = nullptr;
    ds_state_dirty_ = true;
    last_state_was_mesh_ = false;
    last_cbuf_block_ = nullptr;
    last_cbuf_pass_idx_ = UINT32_MAX;
    RefreshSubchFlags();
    last_cbuf_tex_slot_ = 0xFFu;
    last_cbuf_f2i_ = 0xFFu;
    last_cbuf_has_root_ = false;
    last_cbuf_root_va_ = 0ull;
    hle_dp_skip_cached_ = (!dbg_state_ || dbg_state_->flag_hle_dp_skip.load(std::memory_order_relaxed) != 0u);
    last_hle_cb_va_ = 0ull;
    last_hle_cb_bank_ = 0u;
    std::fill_n(inline_scanned_, 128, InlineScan{});
    computes_.clear();
    compute_barrier_pending_ = true;
    compute_barrier_reason_ = 0u;
    std::memset(prof_csbar_cnt_, 0, sizeof(prof_csbar_cnt_));
    gpu_copies_.clear();
    inline_copy_data_.clear();
    ClearDeferredInlineOverlay();
    occ_spans_.clear();
    occ_queries_.clear();
    occ_words_.Clear();
    if (++occ_frame_epoch_ == (1u << 30)) { for (auto& e : occ_frame_table_) e.epoch_long = 0u; occ_frame_epoch_ = 1u; }
    zpass_cleared_this_frame_ = false;
    zpass_seg_start_ = UINT32_MAX;
    zpass_acc_first_span_ = 0u;
    if (!active_vb_ranges_.empty()) {
        active_vb_ranges_.clear();
        vb_range_pages_indexed_ = 0u;
        std::memset(active_vb_bloom_, 0, sizeof(active_vb_bloom_));
        if (++vb_page_epoch_ == 0u) {
            std::memset(vb_range_pages_.get(), 0, 4096u * sizeof(VbRangePage));
            vb_page_epoch_ = 1u;
        }
        vb_pages_overflow_ = false;
    }
    if (++vb_bloom_span_epoch_ == 0u) {
        std::memset(last_vb_bloom_span_, 0, sizeof(last_vb_bloom_span_));
        vb_bloom_span_epoch_ = 1u;
    }
    last_vbr_gva_ = 0ull;
    last_vbr_end_ = 0ull;
    unsnapped_vb_cursor_ = 0u;
    vb_ranges_registered_up_to_ = 0u;
    ResetUnregVb();
    if (++vb_ib_frame_epoch_ == 0u) {
        std::memset(vb_ib_max_cache_, 0, sizeof(vb_ib_max_cache_));
        ClearDmaReadCache();
        vb_ib_frame_epoch_ = 1u;
    }
    active_vb_min_gva_ = UINT64_MAX;
    active_vb_max_end_ = 0ull;
    last_fold_vb_begin_ = 0u;
    last_fold_vb_count_ = 0u;
    jit_ctx_.cb_fast_rem = 0u;
    vb_write_epoch_ = 1u;
    stats_ = {};
    frame_parse_ns_ = 0;
    prof_frame_ = prof_next_frame_;
#ifndef MARIACHII_PUBLIC_BUILD
    stage1_hot_active_ = (macro_loader_ != nullptr && macro_loader_->HasActive(hot::HotSlot::Stage1Prep));
#endif
    UpdateFast3dFlags();
    prof_next_frame_ = false;
    if (prof_frame_) {
        prof_pb_calls_ = 0;
        prof_polls_ = prof_fast_polls_ = 0;
        prof_macro_ns_ = 0;
        prof_linear_calls_ = 0;
        std::memset(prof_macro_slot_ns_, 0, sizeof(prof_macro_slot_ns_));
        std::memset(prof_macro_slot_cnt_, 0, sizeof(prof_macro_slot_cnt_));
        prof_emit_draw_ns_ = 0;
        prof_emit_cbuf_ns_ = 0;
        prof_ed_vb_ns_ = 0;
        prof_ed_state_ns_ = 0;
        prof_ed_vbrange_ns_ = 0;
        prof_snap_ns_ = 0;
        prof_snap_cnt_ = 0;
        prof_snap_bytes_ = 0;
        prof_mesh_draws_ = 0;
        prof_hint_hits_ = 0;
        prof_hint_misses_ = 0;
        prof_cb_inline_ns_ = 0;
        prof_cb_noop_ = 0;
        prof_qmd_ns_ = 0;
        prof_qmd_cnt_ = 0;
        prof_wm_ns_ = 0;
        prof_wm_calls_ = 0;
        prof_cbuf_cache_bumps_ = 0;
        prof_cbuf_match_ns_ = 0;
        prof_shadow_macro_calls_ = 0;
        prof_tic_snap_ns_ = 0;
        prof_tic_snap_cnt_ = 0;
        prof_vb_snap_ns_ = 0;
        prof_vb_snap_cnt_ = 0;
        prof_vb_snap_bytes_ = 0;
    }
    inline_ubo_count_ = 0;
    rcu_dirty_ = false;
    std::memset(cbuf_host_va_, 0, sizeof(cbuf_host_va_));
    std::memset(cbuf_host_sz_, 0, sizeof(cbuf_host_sz_));
    cbuf_dirty_mask_[0] = cbuf_bound_mask_[0];
    cbuf_dirty_mask_[1] = cbuf_bound_mask_[1];
    cbuf_dirty_mask_[2] = cbuf_bound_mask_[2];
    cbuf_dirty_mask_[3] = cbuf_bound_mask_[3];
    cbuf_dirty_mask_[4] = cbuf_bound_mask_[4];
    std::memset(cbuf_tracked_size_, 0, sizeof(cbuf_tracked_size_));
    std::fill_n(inline_cb_ptr_cache_, kInlineCbPtrCacheSlots, InlineCbPtrSlot{});
    ClearGvaSpanCache();
    inline_cb_ptr_next_ = 0;
    last_snap_gva_ = 0;
    last_snap_ptr_ = nullptr;
    last_snap_contig_ = 0;
    std::memset(cbuf_candidates_, 0, sizeof(cbuf_candidates_));
    for (auto& p : inline_cbuf_bits_) { p.prev = p.cur; p.cur = 0ull; }
    inline_exact_cur_ ^= 1u;
    if (inline_exact_[inline_exact_cur_].used != 0u || inline_exact_[inline_exact_cur_].overflow) {
        inline_exact_[inline_exact_cur_].Clear();
    }
    last_tpl_hit_ = nullptr;
    for (uint32_t st = 0; st < 5u; ++st) {
        uint32_t im = 0u;
        uint32_t bm = cbuf_bound_mask_[st];
        while (bm != 0) {
            const uint32_t sl = static_cast<uint32_t>(__builtin_ctz(bm));
            bm &= bm - 1u;
            const uint64_t va = bound_cbuf_va_[st][sl];
            IndexCbuf(st, sl, va, bound_cbuf_size_[st][sl]);
            if (IsInlineCbuf(va)) im |= (1u << sl);
        }
        cbuf_is_inline_mask_[st] = im;
    }
    if (++def_page_epoch_ == 0u) {
        std::memset(deferred_pages_.get(), 0, 4096u * sizeof(DeferredPage));
        def_page_epoch_ = 1u;
    }
    def_cb_pending_ = 0;
    if (++cb_inline_epoch_ == 0u) cb_inline_epoch_ = 1u;
    last_inline_cb_va_ = 0;
    last_inline_cb_epoch_ = 0;
    InvalidateAllPrepCache();
    prep_cache_next_ = 0u;
    jit_ctx_.state_dirty_mask = kDirtyAll;
    ++cbuf_ver_;
    last_cbuf_ver_ = 0;
    last_cbuf_stages_ = 0;
    BumpCbufFrameEpoch();
    if (++cbuf_submit_epoch_ == 0u) cbuf_submit_epoch_ = 1u;
    ClearCbPageCache();
    InvalidateSubseqFold();
    last_dirty_cb_page_va_ = UINT64_MAX;
    last_dirty_cb_epoch_ = 0;
    last_dirty_dp_ = nullptr;
    root_tables_host_va_ = 0;
    if (root_tables_loaded_) {
        root_tables_dirty_ = true;
    }
    (void)DrainShaderCbufHints();
    cur_ubo_slot_ = frame_slot % DeviceBumpBuffer::kMaxSlots;
    if (ubo_ring_) {
        const size_t slice_sz = DeviceBumpBuffer::SliceBytes(ubo_ring_->Capacity(), DeviceBumpBuffer::kMaxSlots);
        const size_t slice_start = static_cast<size_t>(cur_ubo_slot_) * slice_sz;
        ubo_ring_->ResetSlotRange(cur_ubo_slot_, slice_start, slice_start + slice_sz);
        // Seed a valid default UBO at the start of the frame's half for draws before the first inline upload
        DefaultDrawUbo def{{0.0f, 0.0f, 0.05f, 0.05f}, {0.2f, 0.7f, 0.9f, 1.0f}, {}};
        ubo_ring_->PushCopySlot(cur_ubo_slot_, &def, sizeof(def), 256, &last_ubo_gpu_va_);
        last_ubo_size_ = sizeof(def);
    }
    buffer_cache_.BeginUpdate();
    texture_cache_.BeginUpdate();
}

void Stage1FrontEnd::EndFrame() {
    InvalidateSubseqFold();
    if (parked_channels_ != 0) ResumeParkedChannels(ResumeMode::Seal);
    if (pending_macro_method_ != 0) FlushPendingMacro();
    FlushActiveRt();
    if (rcu_dirty_) {
        buffer_cache_.Publish();
        texture_cache_.Publish();
        rcu_dirty_ = false;
    }
    stats_.passes_built = static_cast<uint32_t>(passes_.size());
    stats_.draws_built = static_cast<uint32_t>(draws_.size());
    stats_.parse_ms = static_cast<double>(frame_parse_ns_) / 1e6;
    if (prof_frame_) {
        uint32_t top_sl[6]{};
        uint64_t top_ns[6]{};
        for (uint32_t sl = 0; sl < 256u; ++sl) {
            const uint64_t ns = prof_macro_slot_ns_[sl];
            if (ns == 0) continue;
            for (uint32_t k = 0; k < 6u; ++k) {
                if (ns > top_ns[k]) {
                    for (uint32_t j = 5u; j > k; --j) { top_ns[j] = top_ns[j - 1u]; top_sl[j] = top_sl[j - 1u]; }
                    top_ns[k] = ns; top_sl[k] = sl;
                    break;
                }
            }
        }
        platform::Log("PROF_LIVE_PARSE: total=%.2f ms | pb=%u(w=%u) macro=%.2f(n=%u) ed=%.2f(cb=%.2f snap=%.2f[%u/%.0fKB] match=%.2f vb=%.2f st=%.2f vbr=%.2f rest=%.2f) cbi=%.2f(w=%u noop=%u bumps=%u) qmd=%.2f(n=%u) wm=%.2f(n=%u) tic=%.2f(n=%u) vbs=%.2f(%u/%.0fKB) | draws=%u(mesh=%u) hint=%u/%u linear3d=%u sh=%u/%u fast_poll=%u/%u",
                      stats_.parse_ms, prof_pb_calls_, stats_.pushbuffer_words,
                      static_cast<double>(prof_macro_ns_) / 1e6, stats_.macro_calls,
                      static_cast<double>(prof_emit_draw_ns_) / 1e6,
                      static_cast<double>(prof_emit_cbuf_ns_) / 1e6,
                      static_cast<double>(prof_snap_ns_) / 1e6, prof_snap_cnt_,
                      static_cast<double>(prof_snap_bytes_) / 1024.0,
                      static_cast<double>(prof_cbuf_match_ns_) / 1e6,
                      static_cast<double>(prof_ed_vb_ns_) / 1e6,
                      static_cast<double>(prof_ed_state_ns_) / 1e6,
                      static_cast<double>(prof_ed_vbrange_ns_) / 1e6,
                      static_cast<double>(prof_emit_draw_ns_ > (prof_emit_cbuf_ns_ + prof_ed_vb_ns_ + prof_ed_state_ns_ + prof_ed_vbrange_ns_)
                                              ? (prof_emit_draw_ns_ - prof_emit_cbuf_ns_ - prof_ed_vb_ns_ - prof_ed_state_ns_ - prof_ed_vbrange_ns_)
                                              : 0ull) / 1e6,
                      static_cast<double>(prof_cb_inline_ns_) / 1e6, stats_.cb_inline_words, prof_cb_noop_,
                      prof_cbuf_cache_bumps_,
                      static_cast<double>(prof_qmd_ns_) / 1e6, prof_qmd_cnt_,
                      static_cast<double>(prof_wm_ns_) / 1e6, prof_wm_calls_,
                      static_cast<double>(prof_tic_snap_ns_) / 1e6, prof_tic_snap_cnt_,
                      static_cast<double>(prof_vb_snap_ns_) / 1e6, prof_vb_snap_cnt_,
                      static_cast<double>(prof_vb_snap_bytes_) / 1024.0,
                      stats_.draws_built, prof_mesh_draws_, prof_hint_hits_, prof_hint_misses_, prof_linear_calls_,
                      shadow_dirty_cnt_, prof_shadow_macro_calls_, prof_fast_polls_, prof_polls_);
        platform::Log("PROF_LIVE_PARSE_TOP: 0x%03x(%u:%.2fms) 0x%03x(%u:%.2fms) 0x%03x(%u:%.2fms) 0x%03x(%u:%.2fms) 0x%03x(%u:%.2fms) 0x%03x(%u:%.2fms)",
                      kM3dMacroBase + top_sl[0] * 2u, prof_macro_slot_cnt_[top_sl[0]], static_cast<double>(top_ns[0]) / 1e6,
                      kM3dMacroBase + top_sl[1] * 2u, prof_macro_slot_cnt_[top_sl[1]], static_cast<double>(top_ns[1]) / 1e6,
                      kM3dMacroBase + top_sl[2] * 2u, prof_macro_slot_cnt_[top_sl[2]], static_cast<double>(top_ns[2]) / 1e6,
                      kM3dMacroBase + top_sl[3] * 2u, prof_macro_slot_cnt_[top_sl[3]], static_cast<double>(top_ns[3]) / 1e6,
                      kM3dMacroBase + top_sl[4] * 2u, prof_macro_slot_cnt_[top_sl[4]], static_cast<double>(top_ns[4]) / 1e6,
                      kM3dMacroBase + top_sl[5] * 2u, prof_macro_slot_cnt_[top_sl[5]], static_cast<double>(top_ns[5]) / 1e6);
        platform::Log("PROF_LIVE_CSBAR: elided=%u | frm=%u wfi=%u inv_sh=%u inv_tex=%u sem=%u puller=%u draw=%u copy=%u qmd_dep=%u",
                      prof_csbar_cnt_[9], prof_csbar_cnt_[0], prof_csbar_cnt_[1], prof_csbar_cnt_[2],
                      prof_csbar_cnt_[3], prof_csbar_cnt_[4], prof_csbar_cnt_[5], prof_csbar_cnt_[6],
                      prof_csbar_cnt_[7], prof_csbar_cnt_[8]);
        prof_frame_ = false;
        UpdateFast3dFlags();
    }
    if (dbg_state_ && dbg_state_->flag_profile_once.load(std::memory_order_acquire) != 0u) {
        prof_next_frame_ = true;
    }
    static uint32_t end_frames = 0;
    ++end_frames;
    if (end_frames == 5u) {
        for (const auto& p : passes_) {
            platform::Log("stage1: pass[%u] draws=%u clear=%d rgba=(%.2f,%.2f,%.2f,%.2f) vp=%ux%u",
                          p.pass_index, p.draw_count, p.clear_on_load ? 1 : 0,
                          p.clear_color[0], p.clear_color[1], p.clear_color[2], p.clear_color[3],
                          p.width, p.height);
        }
    }
}


} // namespace mariachii::gpu
