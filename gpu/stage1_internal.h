// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include "gpu/stage1_front.h"
#include "gpu/tegra_regs.h"
#include "gpu/tegra_swizzle.h"
#include "gpu/ubo_ring.h"
#include "platform/hot_config.h"
#include "platform/ps5/log.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>
#include <sys/mman.h>

namespace mariachii::gpu {

namespace stage1_internal {

// Fallible scratch buffer: reuses pre-reserved vector capacity with zero syscalls/allocations,
// and falls back to mmap/munmap (Flexible Memory on PS5, 0 MiB DM) for oversized (>4 MiB) transfers
// so -fno-exceptions builds never abort on std::bad_alloc or bloat ps5_heap.
struct ScopedDmaScratch {
    uint8_t* ptr = nullptr;
    size_t len = 0;
    bool mapped = false;

    bool Acquire(std::vector<uint8_t>& pool, size_t bytes, bool zero = false) {
        Release();
        if (bytes == 0) return true;
        if (bytes <= pool.capacity()) {
            pool.resize(bytes);
            ptr = pool.data();
            len = bytes;
            if (zero) std::memset(ptr, 0, bytes);
            return true;
        }
        void* m = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (m == MAP_FAILED || m == nullptr) {
            static uint32_t s_oom_logs = 0;
            if (s_oom_logs < 8u) {
                ++s_oom_logs;
                platform::Log("stage1: DMA scratch mmap(%zu bytes) failed (errno=%d), skipping SW copy",
                              bytes, errno);
            }
            return false;
        }
        ptr = static_cast<uint8_t*>(m);
        len = bytes;
        mapped = true;
        return true;
    }

    void Release() {
        if (mapped && ptr != nullptr) {
            munmap(ptr, len);
        }
        ptr = nullptr;
        len = 0;
        mapped = false;
    }

    ~ScopedDmaScratch() { Release(); }
};

// Maxwell3D method indices (byte_offset / 4 from maxwell_3d.h)
constexpr uint32_t kM3dMmeCodePtr = 0x045;
constexpr uint32_t kM3dMmeCodeData = 0x046;
constexpr uint32_t kM3dMmeBindPtr = 0x047;
constexpr uint32_t kM3dMmeBindData = 0x048;
constexpr uint32_t kM3dMmeShadowRamControl = 0x049;
constexpr uint32_t kM3dRt0AddrHi = 0x200;
constexpr uint32_t kM3dViewportScaleX = 0x280;
constexpr uint32_t kM3dViewportScaleY = 0x281;
constexpr uint32_t kM3dViewportScaleZ = 0x282;
constexpr uint32_t kM3dViewportTransX = 0x283;
constexpr uint32_t kM3dViewportTransY = 0x284;
constexpr uint32_t kM3dViewportTransZ = 0x285;
constexpr uint32_t kM3dViewportSwizzle = 0x286;
constexpr uint32_t kM3dVertexFirst = 0x35D;
constexpr uint32_t kM3dVertexCount = 0x35E;
constexpr uint32_t kM3dRasterizeEnable = 0x0DF;   // byte 0x037C
constexpr uint32_t kM3dXfbBufBase = 0x0E0;        // byte 0x0380 (4 x 8 regs)
constexpr uint32_t kM3dXfbCtrlBase = 0x1C0;       // byte 0x0700 (4 x 4 regs)
constexpr uint32_t kM3dXfbEnable = 0x1D1;         // byte 0x0744
constexpr uint32_t kM3dStreamOutLayout = 0xA00;   // byte 0x2800 (4 x 32 regs)
constexpr uint32_t kM3dDepthMode = 0x35F;
constexpr uint32_t kM3dClearColor0 = 0x360;
constexpr uint32_t kM3dClearDepth = 0x364;
constexpr uint32_t kM3dScissor0Enable = 0x380;
constexpr uint32_t kM3dScissor0Horiz = 0x381;
constexpr uint32_t kM3dScissor0Vert = 0x382;
constexpr uint32_t kM3dColorMaskCommon = 0x3E4;
constexpr uint32_t kM3dZetaAddrHi = 0x3F8;
constexpr uint32_t kM3dZetaAddrLo = 0x3F9;
constexpr uint32_t kM3dZetaFormat = 0x3FA; // 0x0FE8 (Tegra::DepthFormat: 0x13=Z16_UNORM, 0x19=Z32_FLOAT_X24S8)
constexpr uint32_t kM3dSurfaceClipX = 0x3FD;
constexpr uint32_t kM3dSurfaceClipY = 0x3FE;
constexpr uint32_t kM3dClearControl = 0x43E;
constexpr uint32_t kM3dMeshControl = 0x453;
constexpr uint32_t kM3dMeshShaderA = 0x454;
constexpr uint32_t kM3dMeshShaderB = 0x455;
constexpr uint32_t kM3dMeshInitShader = 0x456;
constexpr uint32_t kM3dVertexAttribBase = 0x458; // 32 regs: buf[4:0], const[6], off[20:7], size[26:21], type[29:27]
constexpr uint32_t kM3dRtControl = 0x487;
constexpr uint32_t kM3dZetaWidth = 0x48A;
constexpr uint32_t kM3dZetaHeight = 0x48B;
constexpr uint32_t kM3dZetaDepth = 0x48C;
constexpr uint32_t kM3dDepthTestEnable = 0x4B3;
constexpr uint32_t kM3dDepthWriteEnable = 0x4BA;
constexpr uint32_t kM3dDepthTestFunc = 0x4C3;
constexpr uint32_t kM3dBlendColorR = 0x4C7;
constexpr uint32_t kM3dBlendBase = 0x4CF;
constexpr uint32_t kM3dBlendEnable0 = 0x4D8;
constexpr uint32_t kM3dWindowOrigin = 0x4EB;
constexpr uint32_t kM3dBlendPerTarget0 = 0x780;
constexpr uint32_t kM3dGlobalBaseVertex = 0x50D;
constexpr uint32_t kM3dGlobalBaseInstance = 0x50E;
constexpr uint32_t kM3dTscPoolHi = 0x557;
constexpr uint32_t kM3dTscPoolLo = 0x558;
constexpr uint32_t kM3dTscPoolLimit = 0x559;
constexpr uint32_t kM3dSlopeScaleDepthBias = 0x55B;
constexpr uint32_t kM3dTicPoolHi = 0x55D;
constexpr uint32_t kM3dTicPoolLo = 0x55E;
constexpr uint32_t kM3dTicPoolLimit = 0x55F;
constexpr uint32_t kM3dDepthBias = 0x56F;
constexpr uint32_t kM3dDrawInlineIndex = 0x57A;
constexpr uint32_t kM3dProgramRegionHi = 0x582;
constexpr uint32_t kM3dProgramRegionLo = 0x583;
constexpr uint32_t kM3dDrawEnd = 0x585;
constexpr uint32_t kM3dDrawBegin = 0x586;
constexpr uint32_t kM3dPointSize = 0x546;
// Macro DMA read: 0x157 loads `value` words from GPU memory at (0x154:0x155) into data RAM at [0x156];
// 0x158 (MME_DMA_READ_FIFOED) feeds `value` words from (0x154:0x155) into the MME64 load FIFO.
constexpr uint32_t kM3dMmeDmaSrcHi = 0x154;
constexpr uint32_t kM3dMmeDmaSrcLo = 0x155;
constexpr uint32_t kM3dMmeDmaRamIndex = 0x156;
constexpr uint32_t kM3dMmeDmaRead = 0x157;
constexpr uint32_t kM3dMmeDmaReadFifoed = 0x158;
constexpr uint32_t kM3dMmeDmaWrite = 0x159;
constexpr uint32_t kM3dMmeDmaReduction = 0x15A;
constexpr uint32_t kM3dMmeDmaSync = 0x15C;
constexpr uint32_t kM3dRtLayer = 0x573; // byte 0x15CC (NVC697_SET_RT_LAYER)
constexpr uint32_t kM3dZetaLayerOffset = 0x5E7;
constexpr uint32_t kM3dIndexAddrHi = 0x5F2;
constexpr uint32_t kM3dIndexAddrLo = 0x5F3;
constexpr uint32_t kM3dIndexFormat = 0x5F6;
constexpr uint32_t kM3dIndexFirst = 0x5F7;
constexpr uint32_t kM3dIndexCount = 0x5F8;
constexpr uint32_t kM3dIndex32First = 0x5F9;
constexpr uint32_t kM3dIndex16First = 0x5FA;
constexpr uint32_t kM3dIndex8First = 0x5FB;
constexpr uint32_t kM3dIndex32Subseq = 0x5FC;
constexpr uint32_t kM3dIndex16Subseq = 0x5FD;
constexpr uint32_t kM3dIndex8Subseq = 0x5FE;
constexpr uint32_t kM3dVertexStreamInstBase = 0x620; // 16 regs: is_instanced per stream
constexpr uint32_t kM3dCullFaceEnable = 0x646;
constexpr uint32_t kM3dFrontFace = 0x647;
constexpr uint32_t kM3dCullFace = 0x648;
constexpr uint32_t kM3dViewportScaleOffsetEnable = 0x64B;
constexpr uint32_t kM3dClearSurface = 0x674;
constexpr uint32_t kM3dColorMask0 = 0x680;
constexpr uint32_t kM3dSemAddrHi = 0x6C0;
constexpr uint32_t kM3dSemAddrLo = 0x6C1;
constexpr uint32_t kM3dSemPayload = 0x6C2;
constexpr uint32_t kM3dSetZpassPixelCount = 0x545;
constexpr uint32_t kM3dClearReportValue = 0x54C;
constexpr uint32_t kM3dAntiAliasSamplesMode = 0x574u; // byte 0x15D0 (Tegra::Texture::MsaaMode)
constexpr uint32_t kM3dZetaTileMode = 0x3FBu;        // byte 0x0FEC (Maxwell3D Zeta::tile_mode)
constexpr uint32_t kM3dSemReport = 0x6C3;

// Matches Tegra::Texture::MsaaMode -> VideoCommon::SamplesLog2(NumSamples(mode)).
inline void MsaaSamplesLog2(uint32_t mode, uint8_t& out_sx, uint8_t& out_sy) {
    switch (mode & 0xFu) {
    case 1u:  // Msaa2x1
    case 5u:  // Msaa2x1_D3D
        out_sx = 1u; out_sy = 0u; return;
    case 2u:  // Msaa2x2
    case 8u:  // Msaa2x2_VC4
    case 9u:  // Msaa2x2_VC12
        out_sx = 1u; out_sy = 1u; return;
    case 3u:  // Msaa4x2
    case 4u:  // Msaa4x2_D3D
    case 10u: // Msaa4x2_VC8
    case 11u: // Msaa4x2_VC24
        out_sx = 2u; out_sy = 1u; return;
    case 6u:  // Msaa4x4
        out_sx = 2u; out_sy = 2u; return;
    default:  // Msaa1x1 (0) or unknown
        out_sx = 0u; out_sy = 0u; return;
    }
}
constexpr uint32_t kM3dVertexStreamBase = 0x700; // 16 streams x 4 regs: stride, hi, lo, freq
constexpr uint32_t kM3dPipelineBase = 0x800; // 6 stages x 0x10 regs; +5/+6 = Switch 2 40-bit shader VA
constexpr uint32_t kM3dCbSize = 0x8E0;
constexpr uint32_t kM3dCbAddrHi = 0x8E1;
constexpr uint32_t kM3dCbAddrLo = 0x8E2;
constexpr uint32_t kM3dCbPos = 0x8E3;
constexpr uint32_t kM3dCbDataFirst = 0x8E4;
constexpr uint32_t kM3dCbDataLast = 0x8F3;
constexpr uint32_t kM3dCbBindVs = 0x904;
constexpr uint32_t kM3dCbBindTc = 0x90C;
constexpr uint32_t kM3dCbBindTe = 0x914;
constexpr uint32_t kM3dCbBindGs = 0x91C;
constexpr uint32_t kM3dCbBindFs = 0x924;
constexpr uint32_t kM3dMacroBase = 0xE00;

// Ampere / Switch 2 (NVC597 / NVC797) compact draw, topology, and stream-size registers
constexpr uint32_t kAmpereIbSizeHi = 0x08Eu;
constexpr uint32_t kAmpereIbSizeLo = 0x08Fu;
constexpr uint32_t kAmpereDrawCtrl = 0x098u;
constexpr uint32_t kAmpereDrawInstCount = 0x099u;
constexpr uint32_t kAmpereDrawFirstIndex = 0x09Au;
constexpr uint32_t kAmpereDrawIndexCount = 0x09Bu;
constexpr uint32_t kAmpereDrawFirstVertex = 0x09Cu;
constexpr uint32_t kAmpereDrawVertexCount = 0x09Du;
constexpr uint32_t kAmpereRootTableSelect = 0x141u;
constexpr uint32_t kAmpereRootTableLoad = 0x142u;
constexpr uint32_t kAmpereVbSizeBase = 0x180u; // 16 streams x {hi, lo} = 0x180..0x19F
constexpr uint32_t kAmpereDrawTopology = 0x65Cu;

inline uint32_t AmpereToMaxwellTopology(uint32_t v) {
    const uint32_t lo = v & 0xFFFFu;
    if (lo == 1u) return 0u; // POINT_LIST -> Maxwell 0
    if (lo == 2u) return 1u; // LINE_LIST  -> Maxwell 1
    if (lo == 0x1015u || lo == 0x15u) return 6u; // TRIANGLE_FAN -> Maxwell 6
    return lo & 0xFu; // 3=LINE_STRIP, 4=TRIANGLES, 5=TRI_STRIP, 0xA..0xE=Adj/Patch
}

struct DefaultDrawUbo {
    float offset_scale[4];
    float color[4];
    float pad[24];
};
static_assert(sizeof(DefaultDrawUbo) == 128);

} // namespace stage1_internal


namespace stage1_internal {
constexpr uint32_t CbufBindingBucket(uint64_t gva) {
    return static_cast<uint32_t>(((gva >> 16) ^ (gva >> 28)) & 127u);
}
constexpr uint32_t CbufSpanSize(uint32_t size) {
    return size ? std::min(size, 65536u) : 256u;
}
} // namespace stage1_internal

namespace stage1_internal {
inline uint64_t CbufKbMask(uint32_t lo, uint32_t hi) {
    const uint32_t k0 = lo >> 10;
    const uint32_t k1 = hi >> 10;
    const uint32_t cnt = (k1 - k0) + 1u;
    return (cnt >= 64u) ? ~0ull : (((1ull << cnt) - 1ull) << k0);
}
} // namespace stage1_internal

namespace stage1_internal {
constexpr uint32_t CbufPageBucket(uint64_t page) {
    return static_cast<uint32_t>((page ^ (page >> 12)) & 4095u);
}
}


using namespace stage1_internal;

inline void Stage1FrontEnd::IndexCbuf(uint32_t stage, uint32_t slot, uint64_t gva, uint32_t size) {
    const uint32_t span = CbufSpanSize(size);
    const uint32_t bit = 1u << slot;
    const uint32_t b0 = CbufBindingBucket(gva);
    if ((cbuf_candidates_[b0][stage] & bit) == 0u) cbuf_candidates_[b0][stage] |= bit;
    if (__builtin_expect(((gva ^ (gva + span - 1u)) >> 16) != 0ull, 0)) {
        const uint32_t b1 = CbufBindingBucket(gva + span - 1u);
        if (b1 != b0) cbuf_candidates_[b1][stage] |= bit;
    }
    if (prep_valid_mask_ != 0u &&
        ((prep_slot_mask_[stage] & bit) != 0u || (gva < prep_max_end_ && gva + span > prep_min_va_))) {
        bool cleared = false;
        for (uint32_t pi = 0u; pi < 4u; ++pi) {
            if ((prep_valid_mask_ & (1u << pi)) != 0u) {
                auto& pc = prep_cache_[pi];
                if ((pc.mask[stage] & bit) != 0u ||
                    (gva < pc.end && gva + span > pc.va)) {
                    pc.va = 0ull;
                    prep_valid_mask_ &= ~static_cast<uint8_t>(1u << pi);
                    cleared = true;
                }
            }
        }
        if (cleared) RecomputePrepSummary();
    }
    if (__builtin_expect(last_prep_ok_, 0)) {
        if ((last_prep_mask_[stage] & bit) != 0u ||
            (gva < last_prep_end_ && gva + span > last_prep_va_)) {
            last_prep_ok_ = false;
        }
    }
}


inline void Stage1FrontEnd::BindConstBufferInline(uint32_t st_idx, uint32_t v) {
    const uint32_t slot = (v >> 4) & 0x1Fu;
    if (__builtin_expect(slot < 18u, 1)) {
        const uint32_t bit = 1u << slot;
        if (__builtin_expect((v & 1u) != 0u, 1)) {
            const uint64_t cb_va = (static_cast<uint64_t>(regs_[kM3dCbAddrHi]) << 32) | regs_[kM3dCbAddrLo];
            const uint32_t cb_sz = regs_[kM3dCbSize];
            if (__builtin_expect(cb_va != 0ull, 1)) {
                const bool was_bound = (cbuf_bound_mask_[st_idx] & bit) != 0u;
                const bool va_changed = !was_bound || bound_cbuf_va_[st_idx][slot] != cb_va;
                if (va_changed || bound_cbuf_size_[st_idx][slot] != cb_sz) {
                    cbuf_bound_mask_[st_idx] |= bit;
                    if (va_changed || CbufSpanSize(cb_sz) > CbufSpanSize(bound_cbuf_size_[st_idx][slot])) {
                        IndexCbuf(st_idx, slot, cb_va, cb_sz);
                    }
                    bound_cbuf_size_[st_idx][slot] = cb_sz;
                    cbuf_dirty_mask_[st_idx] |= bit;
                    if (va_changed) {
                        bound_cbuf_va_[st_idx][slot] = cb_va;
                        cbuf_tracked_size_[st_idx][slot] = 0u;
                        if (IsInlineCbuf(cb_va)) cbuf_is_inline_mask_[st_idx] |= bit;
                        else cbuf_is_inline_mask_[st_idx] &= ~bit;
                    }
                    ++cbuf_ver_;
                }
                return;
            }
        }
        if ((cbuf_bound_mask_[st_idx] & bit) != 0u) {
            cbuf_bound_mask_[st_idx] &= ~bit;
            cbuf_dirty_mask_[st_idx] &= ~bit;
            OnCbufUnbound(st_idx, bit);
            cbuf_tracked_size_[st_idx][slot] = 0;
            cbuf_is_inline_mask_[st_idx] &= ~bit;
            bound_cbuf_va_[st_idx][slot] = 0;
            bound_cbuf_size_[st_idx][slot] = 0;
            cbuf_host_va_[st_idx][slot] = 0;
            ++cbuf_ver_;
        }
    }
}


inline void Stage1FrontEnd::TrackDeferredCbuf(uint32_t stage, uint32_t slot, uint64_t gva, uint32_t size) {
    uint32_t& tracked = cbuf_tracked_size_[stage][slot];
    if (__builtin_expect(tracked >= size, 1)) return;
    tracked = size;
    const uint16_t version = static_cast<uint16_t>(draw_resources_.size());
    const uint16_t draw_idx = static_cast<uint16_t>(version - 1u);
    // A binding of at most 64 KiB touches at most two guest blocks.
    const uint64_t last = gva + size - 1u;
    const uint64_t b0 = gva >> 16;
    const uint64_t b1 = last >> 16;
    if (__builtin_expect(b0 == b1, 1)) {
        auto& page = deferred_pages_[CbufPageBucket(b0)];
        const uint16_t btag = static_cast<uint16_t>((b0 >> 12) & 0x7FFFu);
        const uint64_t km = CbufKbMask(static_cast<uint32_t>(gva & 0xFFFFu),
                                       static_cast<uint32_t>(last & 0xFFFFu));
        if (page.epoch != def_page_epoch_) {
            page.kb_mask = km;
            page.version = version;
            page.first_draw = draw_idx;
            page.tag = btag;
            page.epoch = def_page_epoch_;
        } else {
            page.kb_mask |= km;
            page.version = version;
            if (page.tag != btag) page.tag = 0xFFFFu;
        }
        return;
    }
    for (uint64_t block = b0; block <= b1; ++block) {
        auto& page = deferred_pages_[CbufPageBucket(block)];
        const uint16_t btag = static_cast<uint16_t>((block >> 12) & 0x7FFFu);
        const uint32_t lo = block == b0 ? static_cast<uint32_t>(gva & 0xFFFFu) : 0u;
        const uint32_t hi = block == b1 ? static_cast<uint32_t>(last & 0xFFFFu) : 65535u;
        const uint64_t km = CbufKbMask(lo, hi);
        if (page.epoch != def_page_epoch_) {
            page.kb_mask = km;
            page.version = version;
            page.first_draw = draw_idx;
            page.tag = btag;
            page.epoch = def_page_epoch_;
        } else {
            page.kb_mask |= km;
            page.version = version;
            if (page.tag != btag) page.tag = 0xFFFFu;
        }
    }
}


inline bool Stage1FrontEnd::TryExecDirectDrawParamFast(uint32_t slot, uint32_t method,
                                                       const uint32_t* params, size_t param_count,
                                                       bool shadow) {
    if (__builtin_expect((param_count != 6u && param_count != 5u) || slot >= 256u, 1)) return false;
    uint8_t dk = mme_direct_dp_kind_[slot];
    if (__builtin_expect(dk == 0u, 0)) {
        ProbeDirectDrawParamMacro(slot, method, params, param_count);
        dk = mme_direct_dp_kind_[slot];
    }
    if (__builtin_expect(mme_direct_dp_fast_[slot] == 0u || shadow || shadow_ram_special_, 1)) {
        return false;
    }
    const uint32_t topo = params[0] & 0xFu;
    if (__builtin_expect(topo == 7u || topo == 8u, 0)) return false;
    if (param_count == 5u) {
        if (dk != 4u) return false;
        regs_[kM3dDrawBegin] = params[0];
        regs_[kM3dIndexAddrHi] = params[1];
        regs_[kM3dIndexAddrLo] = params[2];
        regs_[kM3dIndexFormat] = params[3];
        regs_[kM3dIndexFirst] = 0u;
        regs_[kM3dVertexCount] = 0u;
        regs_[kM3dIndexCount] = 0u;
        jit_ctx_.cur_instance_idx = 0u;
        jit_ctx_.cur_draw_subsequent = 0u;
        const uint32_t vcnt = (params[4] > 0u && params[4] <= 1048576u) ? params[4] : 3u;
        ++stats_.direct_draws;
        EmitDrawPacket(vcnt, 1u, /*indexed=*/true);
        return true;
    }
    if (__builtin_expect(params[2] > 0x1000000u, 0)) return false;
    if (dk == 1u) {
        if (!hle_dp_skip_cached_ || !PrepareDirectDrawParamSkip(slot)) return false;
    } else if (dk != 3u) {
        return false;
    }
    regs_[kM3dIndexFirst] = params[3];
    regs_[kM3dDrawBegin] = params[0];
    regs_[kM3dVertexCount] = 0u;
    regs_[kM3dIndexCount] = 0u;
    if (mme_direct_dp_wrote_446_[slot]) regs_[0x446] = 0u;
    if (dk == 1u && mme_direct_dp_abs_[slot]) {
        regs_[kM3dCbPos] = mme_direct_dp_final_cb_pos_[slot];
    }
    if (__builtin_expect(params[2] > 0u, 1)) {
        regs_[kM3dGlobalBaseVertex] = params[4];
        regs_[kM3dGlobalBaseInstance] = params[5];
        jit_ctx_.cur_instance_idx = 0u;
        jit_ctx_.cur_draw_subsequent = 0u;
        const uint32_t vcnt = (params[1] > 0u && params[1] <= 1048576u) ? params[1] : 3u;
        ++stats_.direct_draws;
        EmitDrawPacket(vcnt, params[2], /*indexed=*/true);
        if (params[2] > 1u) regs_[kM3dDrawBegin] = params[0] | (1u << 26);
    }
    regs_[kM3dGlobalBaseVertex] = 0u;
    regs_[kM3dGlobalBaseInstance] = 0u;
    if (dk == 1u) {
        pending_direct_dp_skip_ = false;
        pending_hle_cb_bank_ = 0u;
        pending_hle_bv_off_ = UINT32_MAX;
        pending_hle_bi_off_ = UINT32_MAX;
    }
    return true;
}


inline bool Stage1FrontEnd::PrepareDirectDrawParamSkip(uint32_t slot) {
    const uint64_t cb_va = (static_cast<uint64_t>(regs_[kM3dCbAddrHi]) << 32) | regs_[kM3dCbAddrLo];
    if (cb_va == 0ull) return false;
    uint32_t hle_bank = UINT32_MAX;
    if ((cbuf_bound_mask_[0] & (1u << last_hle_cb_bank_)) != 0u &&
        bound_cbuf_va_[0][last_hle_cb_bank_] == cb_va) {
        hle_bank = last_hle_cb_bank_;
    } else if ((cbuf_bound_mask_[0] & 1u) != 0u && bound_cbuf_va_[0][0] == cb_va) {
        hle_bank = 0u;
        last_hle_cb_va_ = cb_va;
        last_hle_cb_bank_ = 0u;
    } else {
        uint32_t bm = cbuf_bound_mask_[0] & ~1u;
        while (bm != 0u) {
            const uint32_t b = static_cast<uint32_t>(__builtin_ctz(bm));
            bm &= bm - 1u;
            if (bound_cbuf_va_[0][b] == cb_va) {
                hle_bank = b;
                last_hle_cb_va_ = cb_va;
                last_hle_cb_bank_ = b;
                break;
            }
        }
    }
    if (hle_bank == UINT32_MAX) return false;
    const uint32_t base_pos = mme_direct_dp_abs_[slot] ? 0u : regs_[kM3dCbPos];
    pending_hle_cb_bank_ = hle_bank;
    pending_hle_bv_off_ = base_pos + static_cast<uint32_t>(mme_direct_dp_bv_off_[slot]);
    pending_hle_bi_off_ = base_pos + static_cast<uint32_t>(mme_direct_dp_bi_off_[slot]);
    pending_direct_dp_skip_ = true;
    jit_ctx_.cb_fast_rem = 0u;
    return true;
}


inline bool Stage1FrontEnd::TryPackedBind(uint32_t slot, const uint32_t* p) {
    if (p[0] >= 5u || slot >= 256u) return false;
    auto& kind = mme_packed_bind_[slot];
    if (__builtin_expect(kind == 0u, 0)) kind = ProbePackedBind(slot) ? 1 : 2;
    if (kind != 1u) return false;
    jit_ctx_.cb_fast_rem = 0;
    regs_[kM3dCbSize] = p[3] >> 12;
    regs_[kM3dCbAddrHi] = p[3] & 255u;
    regs_[kM3dCbAddrLo] = p[2];
    const uint32_t bind = ((p[1] + 3u) << 4) | 1u;
    regs_[kM3dCbBindVs + 8 * p[0]] = bind;
    BindConstBufferInline(p[0] ? 5u - p[0] : 0u, bind);
    return true;
}

inline bool Stage1FrontEnd::TryExec3dMacroFast(uint32_t m, const uint32_t* mp, size_t mc) {
    if (__builtin_expect(fast_macro_3d_, 1)) {
        const uint32_t slot = (m - kM3dMacroBase) >> 1;
        const bool slot_shadow =
            (__builtin_expect(shadow_dirty_cnt_ != 0u, 0) &&
             ((shadow_saved_blk_mask_ & mme64_jit_.SlotWrittenBlkMask(slot)) != 0ull));
        const auto fs = __builtin_expect(!slot_shadow, 1)
                            ? mme64_jit_.GetFastSlotUnchecked(slot)
                            : mme64_jit_.CachedShadowSlot(slot);
        if (__builtin_expect(fs.fn != nullptr, 1)) {
            ++stats_.macro_calls;
            if (mc == 4 && !slot_shadow && TryPackedBind(slot, mp)) return true;
            if (__builtin_expect((mc == 6u || mc == 5u) && TryExecDirectDrawParamFast(slot, m, mp, mc, slot_shadow), 0)) {
                return true;
            }
            bool dir_skip = false;
            if (__builtin_expect(mc == 6u && hle_dp_skip_cached_ && slot < 256u, 0)) {
                const uint8_t dk = mme_direct_dp_kind_[slot];
                const uint32_t topo = mp[0] & 0xFu;
                if (dk == 1u && topo != 7u && topo != 8u) dir_skip = PrepareDirectDrawParamSkip(slot);
            }
            if (__builtin_expect((fs.cf_mask & Mme64Jit::kCfDmaFifo) == 0u, 1)) {
                fs.fn(&jit_ctx_, mp, mc);
            } else {
                mme64_.ClearDmaFifo();
                jit_ctx_.dma_fifo = nullptr;
                jit_ctx_.dma_fifo_pos = 0;
                jit_ctx_.dma_fifo_len = 0;
                fs.fn(&jit_ctx_, mp, mc);
                if (pending_fifo_indirect_gva_ != 0ull || pending_fifo_indirect_count_gva_ != 0ull) {
                    ClearPendingFifoIndirect();
                }
            }
            if (__builtin_expect(dir_skip, 0)) {
                pending_direct_dp_skip_ = false;
                pending_hle_cb_bank_ = 0u;
                pending_hle_bv_off_ = UINT32_MAX;
                pending_hle_bi_off_ = UINT32_MAX;
            }
            return true;
        }
    }
    return false;
}


inline void Stage1FrontEnd::WriteInlineCbufWord(uint32_t value) {
    ++stats_.cb_inline_words;
    const uint64_t cb_va = (static_cast<uint64_t>(regs_[kM3dCbAddrHi]) << 32) | regs_[kM3dCbAddrLo];
    const uint32_t cb_sz = regs_[kM3dCbSize];
    uint32_t& cb_pos = regs_[kM3dCbPos];
    if (cb_va != 0 && gpu_va_fn_ != nullptr) {
        const bool is_hle_dp_write =
            __builtin_expect(pending_indirect_gva_ != 0 || pending_direct_dp_skip_, 0) &&
            (cb_pos == pending_hle_bv_off_ || cb_pos == pending_hle_bi_off_) &&
            hle_dp_skip_cached_;
        if (!is_hle_dp_write && (cb_sz == 0 || cb_pos + 4u <= cb_sz)) {
            const uint64_t gva = cb_va + cb_pos;
            const uint64_t page = gva & ~0xFFFull;
            uint8_t* page_ptr = ResolveCbPage(page);
            bool is_gpu_ssbo = false;
            if (__builtin_expect(current_cb_page_may_ssbo_, 0) &&
                MayTouchGpuWrittenSsbo(gva, 4u)) {
                RecordInlineSsboWrite(gva, &value, 4u);
                is_gpu_ssbo = IsInsideGpuWrittenSsbo(gva, 4u);
            }
            if (page_ptr != nullptr) {
                uint8_t* dst_p = page_ptr + (gva & 0xFFFu);
                uint32_t old_v = 0;
                std::memcpy(&old_v, dst_p, 4);
                if (old_v != value) {
                    PrepareInlineCbufFast(cb_va, cb_sz);
                    std::memcpy(dst_p, &value, 4);
                    if (!is_gpu_ssbo) MarkDirtyHostPtr(dst_p, 4u);
                }
            }
        }
        cb_pos += 4u;
    }
    if (inline_ubo_count_ < 64) {
        inline_ubo_words_[inline_ubo_count_++] = value;
    }
}


inline bool Stage1FrontEnd::TryFastM3dAction(uint32_t m, uint32_t v) {
    if (m >= kM3dCbDataFirst && m <= kM3dCbDataLast) {
        regs_[m] = v;
        jit_ctx_.state_dirty_mask |= reg_dirty_bits_[m];
        WriteInlineCbufWord(v);
        return true;
    }
    switch (m) {
        case kM3dCbBindVs:
            regs_[m] = v;
            BindConstBufferInline(0u, v);
            return true;
        case kM3dCbBindFs:
            regs_[m] = v;
            BindConstBufferInline(1u, v);
            return true;
        case kM3dCbBindGs:
            regs_[m] = v;
            BindConstBufferInline(2u, v);
            return true;
        case kM3dCbBindTe:
            regs_[m] = v;
            BindConstBufferInline(3u, v);
            return true;
        case kM3dCbBindTc:
            regs_[m] = v;
            BindConstBufferInline(4u, v);
            return true;
        case kM3dIndexCount:
            regs_[kM3dIndexCount] = v;
            regs_[kM3dVertexCount] = 0;
            return true;
        case kM3dVertexCount:
            regs_[kM3dVertexCount] = v;
            regs_[kM3dIndexCount] = 0;
            return true;
        case kM3dDrawBegin: {
            regs_[kM3dDrawBegin] = v;
            const uint32_t inst_id = (v >> 26) & 3u;
            if (inst_id == 0u) {
                jit_ctx_.cur_instance_idx = 0;
                jit_ctx_.cur_draw_subsequent = 0u;
            } else if (inst_id == 1u) {
                ++jit_ctx_.cur_instance_idx;
                jit_ctx_.cur_draw_subsequent = 1u;
            } else {
                jit_ctx_.cur_draw_subsequent = 0u;
            }
            return true;
        }
        case kM3dSemReport:
            regs_[m] = v;
            ExecuteReportSemaphore(regs_[kM3dSemAddrHi], regs_[kM3dSemAddrLo],
                                   regs_[kM3dSemPayload], v, /*is_3d=*/true);
            return true;
        case kM3dSetZpassPixelCount: {
            regs_[m] = v;
            const bool en = (v & 1u) != 0u;
            zpass_ever_set_ = true;
            if (zpass_enabled_ && !en) FlushOpenOccSpan();
            zpass_enabled_ = en;
            return true;
        }
        case kM3dClearReportValue:
            regs_[m] = v;
            if ((v & 0xFFu) == 0x01u) {
                FlushOpenOccSpan();
                zpass_acc_first_span_ = static_cast<uint32_t>(occ_spans_.size());
                zpass_cleared_this_frame_ = true;
            }
            return true;
        case kM3dMmeShadowRamControl:
            regs_[kM3dMmeShadowRamControl] = v;
            SetShadowRamMode(v);
            return true;
        case kAmpereDrawTopology:
            regs_[kAmpereDrawTopology] = v;
            regs_[kM3dDrawBegin] = AmpereToMaxwellTopology(v);
            return true;
        case kAmpereDrawFirstIndex:
            regs_[kAmpereDrawFirstIndex] = v;
            regs_[kM3dIndexFirst] = v;
            return true;
        case kAmpereDrawFirstVertex: {
            const uint32_t fv = (pending_fifo_indirect_gva_ != 0ull && v == cur_fifo_bv_sentinel_) ? 0u : v;
            regs_[kAmpereDrawFirstVertex] = fv;
            regs_[kM3dVertexFirst] = fv;
            return true;
        }
        default:
            return TryFastM3dActionSlow(m, v);
    }
}


[[gnu::noinline]] void ObserveMacro(uint32_t method, size_t param_count, uint32_t subch);

[[gnu::always_inline]] inline void Stage1FrontEnd::ExecuteMacroCall(uint32_t method, const uint32_t* params, size_t param_count,
                                            uint32_t subch, uint64_t param0_gva, bool param0_indirect,
                                            uint64_t param1_gva, bool param1_indirect,
                                            uint64_t param4_gva, bool param4_indirect,
                                            uint64_t param5_gva, bool param5_indirect) {
    if (method < kM3dMacroBase || (method & 1u) != 0) return;
    if (subch == 0u && (subch_class_[0] & 0xFFu) == 0xC0u) subch = 1u;
#ifndef MARIACHII_PUBLIC_BUILD
    if (__builtin_expect(stage1_hot_active_, 0))
        ObserveMacro(method, param_count, subch);
#endif
    // Keep both compiled variants local. Compilation, indirect probes and the
    // interpreter stay outside the ordinary packet loop.
    if (subch == 0u && !IsMaxwell3D()) Ensure3dOwner();
    if (subch == 0u && !IsMaxwell3D() && !mme_dirty_ && !prof_frame_) {
        const uint32_t slot = (method - kM3dMacroBase) >> 1;
        const bool shadow = shadow_ram_special_ ||
            (shadow_dirty_cnt_ && (shadow_saved_blk_mask_ & mme64_jit_.SlotWrittenBlkMask(slot)));
        if (!param0_indirect && !param1_indirect && !param4_indirect && !param5_indirect) {
            const auto fs = shadow ? mme64_jit_.CachedShadowSlot(slot) : mme64_jit_.GetFastSlot(slot);
            if (__builtin_expect(fs.fn != nullptr, 1)) {
                ++stats_.macro_calls;
                if (param_count == 4 && !shadow && TryPackedBind(slot, params)) return;
                if (__builtin_expect((param_count == 6u || param_count == 5u) &&
                                     TryExecDirectDrawParamFast(slot, method, params, param_count, shadow), 0)) {
                    return;
                }
                bool dir_skip = false;
                if (__builtin_expect(param_count == 6u && hle_dp_skip_cached_ && slot < 256u, 0)) {
                    const uint8_t dk = mme_direct_dp_kind_[slot];
                    const uint32_t topo = params[0] & 0xFu;
                    if (dk == 1u && topo != 7u && topo != 8u) dir_skip = PrepareDirectDrawParamSkip(slot);
                }
                if (__builtin_expect(fs.cf_mask & Mme64Jit::kCfDmaFifo, 0)) {
                    mme64_.ClearDmaFifo();
                    jit_ctx_.dma_fifo = nullptr;
                    jit_ctx_.dma_fifo_pos = 0;
                    jit_ctx_.dma_fifo_len = 0;
                }
                fs.fn(&jit_ctx_, params, param_count);
                if (__builtin_expect(dir_skip, 0)) {
                    pending_direct_dp_skip_ = false;
                    pending_hle_cb_bank_ = 0u;
                    pending_hle_bv_off_ = UINT32_MAX;
                    pending_hle_bi_off_ = UINT32_MAX;
                }
                if (__builtin_expect(pending_fifo_indirect_gva_ != 0ull || pending_fifo_indirect_count_gva_ != 0ull, 0)) {
                    ClearPendingFifoIndirect();
                }
                return;
            }
        } else if (!shadow && !param0_indirect && param1_indirect && ExecuteIndirectMacro(slot, params, param_count, param1_gva)) {
            return;
        }
    } else if (subch == 1u && !param0_indirect && !param1_indirect && !prof_frame_) {
        const bool own_code = channels_[cur_channel_].compute_uploaded;
        const bool own_pos = channels_[cur_channel_].compute_positions_bound;
        const bool pure_3d = (!own_code && !own_pos);
        const bool bank_ready = pure_3d
                                    ? !compute_on3d_dirty_
                                    : (!compute_mme_dirty_ &&
                                       compute_mme_loaded_code_own_ == own_code &&
                                       compute_mme_loaded_pos_own_ == own_pos &&
                                       (own_code || !compute_on3d_dirty_) &&
                                       (own_pos || !compute_on3d_dirty_));
        if (bank_ready) {
            const uint32_t slot = (method - kM3dMacroBase) >> 1;
            Mme64Interpreter& bank = pure_3d ? compute_on3d_mme64_ : compute_mme64_;
            Mme64Jit& bank_jit = pure_3d ? compute_on3d_mme64_jit_ : compute_mme64_jit_;
            const auto fs = bank_jit.GetFastSlot(slot);
            if (__builtin_expect(fs.fn != nullptr, 1)) {
                ++stats_.macro_calls;
                if (__builtin_expect(fs.cf_mask & Mme64Jit::kCfDmaFifo, 0)) {
                    bank.ClearDmaFifo();
                    compute_jit_ctx_.dma_fifo = nullptr;
                    compute_jit_ctx_.dma_fifo_pos = 0;
                    compute_jit_ctx_.dma_fifo_len = 0;
                }
                fs.fn(&compute_jit_ctx_, params, param_count);
                return;
            }
        }
    }
    ExecuteMacroSlow(method, params, param_count, subch, param0_gva, param0_indirect,
                     param1_gva, param1_indirect,
                     param4_gva, param4_indirect, param5_gva, param5_indirect);
}

namespace stage1_internal {
struct VbSpan {
    uint64_t bytes;
    uint8_t exact = 1;
};

inline VbSpan DrawVbSpan(const DrawResources& res, const DrawPacket& pkt, uint32_t s) {
    const auto& st = res.State();
    const uint32_t stride = st.vb_stride[s];
    if (!stride) return {64};
    if (res.has_vb_limits && res.vb_limit_bytes[s]) return {res.vb_limit_bytes[s]};
    if (st.vb_instanced_mask & (1u << s)) {
        const uint32_t div = st.vb_divisor[s];
        uint64_t ic = uint64_t(pkt.first_instance) + pkt.instance_count;
        if (!div) ic = 1;
        else if (div > 1) ic = (ic + div - 1) / div;
        return {(ic ? ic : 1) * stride};
    }
    if (res.indexed) {
        const uint64_t est = uint64_t(pkt.vertex_count ? pkt.vertex_count : 4u) * stride;
        return {std::clamp<uint64_t>(est, 16384, 262144), 0};
    }
    return {pkt.vertex_count ? (uint64_t(pkt.first_vertex) + pkt.vertex_count) * stride : 0};
}

inline uint64_t DrawIbBytes(const DrawResources& res, const DrawPacket& pkt) {
    if (res.ib_limit_bytes) return res.ib_limit_bytes;
    const uint32_t isz = res.ib_format == 2u ? 4u : (res.ib_format == 0u ? 1u : 2u);
    return (uint64_t(res.ib_first) + pkt.vertex_count) * isz;
}
} // namespace stage1_internal

} // namespace mariachii::gpu
