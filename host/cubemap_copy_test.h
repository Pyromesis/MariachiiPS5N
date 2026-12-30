// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include "gpu/mframe.h"
#include "gpu/parallel_recorder.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>

namespace mariachii::gpu {

// Regression test for GOB-padded cubemap mip GPU copies (DmaImageCopy with scaled eff_bpp
// and Fermi2DBlit across mips 4..7 where hardware dims are padded to 64B width / 8 rows).
struct CubemapCopyTest {
    static bool Run(ParallelRecorder& r) {
        using H = ImageHistory;
        constexpr uint64_t kSrcVa = 0x230b000000ull;
        constexpr uint64_t kDstVa = 0x8155000000ull;
        constexpr uint32_t kDim = 128u;
        constexpr uint32_t kLayers = 6u;
        constexpr uint32_t kMips = 8u;
        constexpr uint32_t kLayerStride = 0x16000u;
        constexpr uint32_t kWhiteB10G11R11 = 0x781e03c0u; // (1.0, 1.0, 1.0)
        constexpr std::array<uint32_t, 8> kMipOffsets = {
            0x0u, 0x10000u, 0x14000u, 0x15000u, 0x15400u, 0x15600u, 0x15800u, 0x15a00u
        };
        // Distinct non-white B10G11R11_UFLOAT values (~0.015..0.125) per mip level.
        constexpr std::array<uint32_t, 8> kSrcMipColors = {
            0x48100280u, 0x48120288u, 0x48140290u, 0x48160298u,
            0x481802a0u, 0x481a02a8u, 0x481c02b0u, 0x481e02b8u
        };

        auto make_cube_hist = [&](uint32_t slot, uint64_t va, bool is_src) {
            H h{};
            h.kind = H::Volume;
            h.slot = slot;
            h.frame = h.last_used_frame = 10u;
            h.last_render_frame = is_src ? 10u : 9u;
            h.gpu_va = va;
            h.format = VK_FORMAT_B10G11R11_UFLOAT_PACK32;
            h.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            h.aspect = VK_IMAGE_ASPECT_COLOR_BIT;
            h.tex_type = 3u;
            h.width = kDim;
            h.height = kDim;
            h.depth = 1u;
            h.layers = kLayers;
            h.mips = kMips;
            h.layer_stride = kLayerStride;
            h.face_bytes = kLayerStride;
            h.mip_written_mask = 0xFFu;
            h.layer_used_mask = 0x3Fu;
            std::copy(kMipOffsets.begin(), kMipOffsets.end(), h.mip_offsets);
            return h;
        };

        auto fill_cube_records = [&](std::vector<ImageHistoryRecord>& out, const H& h, bool is_src) -> bool {
            return ForEachImageHistoryChunk(h, [&](const H& part, size_t bytes) {
                std::vector<uint8_t> data(bytes, 0u);
                const uint32_t fill = is_src ? (kSrcMipColors[part.mip] ^ (part.layer & 3u)) : kWhiteB10G11R11;
                for (size_t off = 0; off + 4u <= bytes; off += 4u) {
                    std::memcpy(data.data() + off, &fill, 4u);
                }
                out.push_back({part, std::move(data)});
                return true;
            });
        };

        uint8_t guest = 0u;
        r.ResetReplayState(&guest, [](uint64_t, void*) -> uint64_t { return 0ull; }, nullptr);
        r.BeginFrameSlot(0u);

        std::vector<ImageHistoryRecord> initial;
        if (!fill_cube_records(initial, make_cube_hist(0u, kSrcVa, true), true) ||
            !fill_cube_records(initial, make_cube_hist(1u, kDstVa, false), false) ||
            !r.RestoreImageHistory(initial)) {
            std::fprintf(stderr, "cubemap-copy-test FAIL: RestoreImageHistory failed\n");
            return false;
        }

        // Verify ImageHistory round-trip preserves cubemap mip_offsets.
        bool saw_src_offsets = false;
        auto check_saved = [&](const H& part, const uint8_t*, size_t) {
            if (part.kind == H::Volume && part.gpu_va == kSrcVa && part.mip == 0u && part.layer == 0u) {
                saw_src_offsets = (std::memcmp(part.mip_offsets, kMipOffsets.data(), sizeof(part.mip_offsets)) == 0);
            }
            return true;
        };
        if (!r.CaptureImageHistory([](void* u, const H& part, const uint8_t* data, size_t bytes) {
                return (*static_cast<decltype(check_saved)*>(u))(part, data, bytes);
            }, &check_saved) || !saw_src_offsets) {
            std::fprintf(stderr, "cubemap-copy-test FAIL: cubemap mip_offsets not preserved in ImageHistory\n");
            return false;
        }

        // Build copies covering mips 4..7 across all 6 faces:
        // - Face 0..1: DmaImageCopy bpp=4 (GOB-padded 16x8)
        // - Face 2:    DmaImageCopy bpp=8 (GOB-padded 8x8)
        // - Face 3:    DmaImageCopy bpp=16 (GOB-padded 4x8)
        // - Face 4:    DmaImageCopy bpp=1 (GOB-padded 64x8) + layer_hint without face offset in VA
        // - Face 5:    Fermi2DBlit (GOB-padded 16x8) + layer_hint without face offset in VA
        std::vector<GpuCopyPacket> copies;
        for (uint32_t m = 4u; m < kMips; ++m) {
            const uint32_t mw = std::max(1u, kDim >> m);
            const uint32_t mh = std::max(1u, kDim >> m);
            for (uint32_t f = 0u; f < kLayers; ++f) {
                GpuCopyPacket gp{};
                gp.before_pass_index = 0u;
                gp.before_compute_index = 0u;
                const bool use_layer_hint = (f >= 4u);
                const uint64_t face_off = use_layer_hint ? 0ull : (static_cast<uint64_t>(f) * kLayerStride);
                gp.src_va = kSrcVa + face_off + kMipOffsets[m];
                gp.dst_va = kDstVa + face_off + kMipOffsets[m];
                gp.src_layer = use_layer_hint ? static_cast<uint16_t>(f) : 0u;
                gp.dst_layer = use_layer_hint ? static_cast<uint16_t>(f) : 0u;
                if (f == 5u) {
                    gp.kind = GpuCopyKind::Fermi2DBlit;
                    gp.bpp = 4u;
                    gp.src_w = gp.dst_w = 16u;
                    gp.src_h = gp.dst_h = 8u;
                    gp.sx1 = gp.dx1 = static_cast<int32_t>(mw);
                    gp.sy1 = gp.dy1 = static_cast<int32_t>(mh);
                } else {
                    const uint32_t dma_bpp = (f == 2u) ? 8u : ((f == 3u) ? 16u : ((f == 4u) ? 1u : 4u));
                    gp.kind = GpuCopyKind::DmaImageCopy;
                    gp.bpp = dma_bpp;
                    gp.src_w = gp.dst_w = 64u / dma_bpp;
                    gp.src_h = gp.dst_h = 8u;
                    gp.sx1 = gp.dx1 = static_cast<int32_t>((mw * 4u) / dma_bpp);
                    gp.sy1 = gp.dy1 = static_cast<int32_t>(mh);
                }
                copies.push_back(gp);
            }
        }

        std::vector<PassBatch> passes;
        std::vector<DrawPacket> draws;
        r.RenderFrameParallel(passes, draws, 1u, nullptr, false, nullptr, nullptr, &copies);
        r.WaitAllInFlight();

        uint32_t checked_slices = 0u;
        bool ok = true;
        auto verify = [&](const H& part, const uint8_t* data, size_t bytes) {
            if (part.kind != H::Volume || part.gpu_va != kDstVa || part.mip < 4u || part.mip >= kMips) {
                return true;
            }
            const uint32_t want = kSrcMipColors[part.mip] ^ (part.layer & 3u);
            for (size_t off = 0; off + 4u <= bytes; off += 4u) {
                uint32_t got = 0u;
                std::memcpy(&got, data + off, 4u);
                if (got != want) {
                    std::fprintf(stderr,
                                 "cubemap-copy-test FAIL: dst face=%u mip=%u off=%zu got=0x%08x want=0x%08x\n",
                                 part.layer, part.mip, off, got, want);
                    ok = false;
                    return false;
                }
            }
            ++checked_slices;
            return true;
        };
        if (!r.CaptureImageHistory([](void* u, const H& part, const uint8_t* data, size_t bytes) {
                return (*static_cast<decltype(verify)*>(u))(part, data, bytes);
            }, &verify) || !ok || checked_slices != 24u) {
            std::fprintf(stderr, "cubemap-copy-test FAIL: checked_slices=%u ok=%d\n",
                         checked_slices, ok ? 1 : 0);
            return false;
        }
        std::printf("cubemap-copy-test: PASS (%u GOB-padded cubemap slices across DmaImageCopy bpp=1/4/8/16 and Fermi2DBlit)\n",
                    checked_slices);
        return true;
    }
};

} // namespace mariachii::gpu

namespace mariachii::replay {

inline int RunCubemapCopySelfTest(bool force_sw) {
    if (force_sw) setenv("MARIACHII_VK_DEVICE", "llvmpipe", 1);
    gpu::VkContext vk;
    if (!vk.Init(true)) {
        std::fprintf(stderr, "cubemap-copy-test FAIL: VkContext::Init failed\n");
        return 1;
    }
    auto recorder = std::make_unique<gpu::ParallelRecorder>();
    if (!recorder->Init(&vk, 0)) {
        std::fprintf(stderr, "cubemap-copy-test FAIL: ParallelRecorder::Init failed\n");
        vk.Shutdown();
        return 1;
    }
    const bool ok = gpu::CubemapCopyTest::Run(*recorder);
    recorder->Shutdown();
    recorder.reset();
    vk.Shutdown();
    return ok ? 0 : 1;
}

} // namespace mariachii::replay
