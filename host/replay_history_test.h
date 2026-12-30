// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include "gpu/mframe.h"
#include "gpu/parallel_recorder.h"
#include "state/gpu_state.h"

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <unistd.h>

namespace mariachii::gpu {

struct MipFeedbackTest {
    static bool Run(ParallelRecorder& r) {
        using H = ImageHistory;
        uint8_t guest = 0;
        r.ResetReplayState(&guest, [](uint64_t, void*) -> uint64_t { return 0; }, nullptr);
        r.BeginFrameSlot(0);
        H h{};
        h.kind = H::Volume;
        h.slot = 1;
        h.frame = h.last_used_frame = 23;
        h.gpu_va = 0x8900000;
        h.format = VK_FORMAT_R8G8B8A8_UNORM;
        h.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        h.aspect = VK_IMAGE_ASPECT_COLOR_BIT;
        h.tex_type = 1;
        h.width = 65;
        h.height = 33;
        h.mips = 4;
        h.mip_offsets[1] = 16384;
        h.mip_offsets[2] = 20480;
        h.mip_offsets[3] = 21504;
        std::vector<ImageHistoryRecord> source;
        if (!ForEachImageHistoryChunk(h, [&](const H& part, size_t bytes) {
            source.push_back({part, std::vector<uint8_t>(bytes, uint8_t(17 + part.mip))});
            return true;
        }) || !r.RestoreImageHistory(source) ||
            !r.EnsureRtSlotSize(r.kMaxRtSlots, 32, 16, static_cast<VkFormat>(h.format), false)) return false;
        auto& chain = r.vol_pool_[h.slot];
        auto& temp = r.rt_pool_[r.kMaxRtSlots];
        auto& vk = *r.ctx_;
        const auto cb = r.primary_cb_;
        VkCommandBufferBeginInfo begin{};
        begin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        if (vk.ResetCommandPool(vk.device, r.primary_pool_, 0) != VK_SUCCESS ||
            vk.BeginCommandBuffer(cb, &begin) != VK_SUCCESS) return false;
        // Reuse the larger temporary image. Alter a small region of two levels,
        // preserving the rest of both and the two untouched levels byte for byte.
        for (uint32_t mip : {1u, 2u}) {
            r.CopyFeedbackMip(chain, mip, temp, false);
            VkRenderingAttachmentInfo color{};
            color.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
            color.imageView = temp.view;
            color.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            color.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
            color.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            VkRenderingInfo ri{};
            ri.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
            ri.layerCount = 1;
            ri.renderArea = {{3, 1}, {4, 3}};
            ri.colorAttachmentCount = 1;
            ri.pColorAttachments = &color;
            vk.CmdBeginRendering(cb, &ri);
            vk.CmdEndRendering(cb);
            r.CopyFeedbackMip(chain, mip, temp, true);
        }
        VkSubmitInfo submit{};
        submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        submit.commandBufferCount = 1;
        submit.pCommandBuffers = &cb;
        if (vk.EndCommandBuffer(cb) != VK_SUCCESS || vk.ResetFences(vk.device, 1, &r.fence_) != VK_SUCCESS ||
            vk.QueueSubmit(vk.graphics_queue, 1, &submit, r.fence_) != VK_SUCCESS) return false;
        vk.WaitFence(r.fence_);
        unsigned mask = 0;
        return r.CaptureImageHistory([](void* cookie, const H& part, const uint8_t* data, size_t bytes) {
            if (part.kind != H::Volume || part.mip >= 4) return false;
            const size_t w = part.width >> part.mip;
            if (bytes != w * (part.height >> part.mip) * 4) return false;
            for (size_t i = 0; i < bytes; ++i) {
                const size_t x = i / 4 % w, y = i / 4 / w;
                const bool clear = (part.mip == 1 || part.mip == 2) && x >= 3 && x < 7 && y >= 1 && y < 4;
                if (data[i] != (clear ? 0 : 17 + part.mip)) return false;
            }
            *static_cast<unsigned*>(cookie) |= 1u << part.mip;
            return true;
        }, &mask) && mask == 15;
    }

    static bool RunStreamAndPriorityTest(ParallelRecorder& r, auto step) {
        using H = ImageHistory;
        constexpr size_t kGuestBase = 0x100000ull;
        constexpr uint32_t large_bytes = 129u * 4096u;
        constexpr uint64_t large_gva = 0x20002000ull;
        constexpr size_t large_cpu = kGuestBase + 8192u;
        std::vector<uint8_t> fake_guest(large_cpu + large_bytes, 0u);
        auto translate = [](uint64_t, void*) -> uint64_t { return 0; };

        // 1. Volume priority beats recent Color/Depth under a tight budget.
        r.ResetReplayState(fake_guest.data(), translate, nullptr);
        r.BeginFrameSlot(0);
        std::vector<ImageHistoryRecord> prio_src;
        auto push_chunks = [&](const H& h, uint8_t fill) {
            return ForEachImageHistoryChunk(h, [&](const H& part, size_t bytes) {
                prio_src.push_back({part, std::vector<uint8_t>(bytes, fill)});
                return true;
            });
        };
        H col{};
        col.kind = H::Color;
        col.slot = 1;
        col.frame = 10;
        col.last_used_frame = col.last_render_frame = 9;
        col.flags = H::Rendered;
        col.gpu_va = 0x8100000ull;
        col.format = VK_FORMAT_R8G8B8A8_UNORM;
        col.layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        col.width = 64;
        col.height = 64;
        H dep{};
        dep.kind = H::Depth;
        dep.slot = 0;
        dep.frame = 10;
        dep.last_used_frame = dep.last_render_frame = 9;
        dep.gpu_va = 0x8200000ull;
        dep.format = VK_FORMAT_D16_UNORM;
        dep.layout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        dep.width = 64;
        dep.height = 64;
        dep.layer_used_mask = 1;
        H cube{};
        cube.kind = H::Volume;
        cube.slot = 0;
        cube.frame = 10;
        cube.last_used_frame = cube.last_render_frame = 5;
        cube.gpu_va = 0x8300000ull;
        cube.format = VK_FORMAT_R8G8B8A8_UNORM;
        cube.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        cube.tex_type = 3; // cube
        cube.width = 16;
        cube.height = 16;
        cube.layers = 6;
        cube.mips = 5;
        if (!push_chunks(col, 0x22u) || !push_chunks(dep, 0x33u) || !push_chunks(cube, 0x44u) ||
            !r.RestoreImageHistory(prio_src)) {
            std::fprintf(stderr, "history: prio setup failed\n");
            return false;
        }
        // Cube total bytes = 6 * (16^2 + 8^2 + 4^2 + 2^2 + 1^2) * 4 = 8184 bytes. Color = 16384, Depth = 8192.
        uint32_t kept_kinds = 0;
        const size_t cube_only_cap = 6u * (16u * 16u + 8u * 8u + 4u * 4u + 2u * 2u + 1u * 1u) * 4u;
        if (!r.CaptureImageHistory(
                [](void* u, const H& h, const uint8_t*, size_t) -> bool {
                    *static_cast<uint32_t*>(u) |= (1u << h.kind);
                    return true;
                },
                &kept_kinds, cube_only_cap) ||
            kept_kinds != (1u << H::Volume)) {
            std::fprintf(stderr, "history: volume priority failed kept_kinds=0x%x\n", kept_kinds);
            return false;
        }
        // Checkpoints must reject the whole set before emitting a single
        // stripe. A diagnostic capture can request just the priority subset.
        bool complete = true;
        auto expect_unavailable = [&](const char* reason, size_t budget) {
            unsigned stripes = 0;
            const bool ok = r.CaptureImageHistory(
                [](void* u, const H&, const uint8_t*, size_t) {
                    ++*static_cast<unsigned*>(u);
                    return true;
                }, &stripes, budget, col.gpu_va, ParallelRecorder::HistoryMode::Checkpoint);
            if (ok || stripes) {
                std::fprintf(stderr, "history: %s accepted=%d stripes=%u\n", reason, int(ok), stripes);
                complete = false;
            }
        };
        expect_unavailable("short image budget", cube_only_cap + 16384u + 8192u - 1u);
        expect_unavailable("oversized image", cube_only_cap);
        // Inject an unrepresentable sample count into a populated real pool.
        // Validation must precede any attempt to transfer these images.
        r.rt_pool_[col.slot].samples = 4;
        expect_unavailable("multisample color", SIZE_MAX);
        r.rt_pool_[col.slot].samples = 1;
        r.depth_pool_[dep.slot].samples = 4;
        expect_unavailable("multisample depth", SIZE_MAX);
        r.depth_pool_[dep.slot].samples = 1;
        r.vol_pool_[cube.slot].ever_layer_mip_written_mask[2] = 1u << cube.mips;
        expect_unavailable("cube history outside its mip range", SIZE_MAX);
        r.vol_pool_[cube.slot].ever_layer_mip_written_mask[2] = 0u;

        // 2. Zero-heap streaming ImageHistory round-trip (Color + Depth + 6-face mip cube + 3D z_block_depth=4).
        H vol3d{};
        vol3d.kind = H::Volume;
        vol3d.slot = 1;
        vol3d.frame = 10;
        vol3d.last_used_frame = vol3d.last_render_frame = 6;
        vol3d.gpu_va = 0x8400000ull;
        vol3d.format = VK_FORMAT_R8G8B8A8_UNORM;
        vol3d.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        vol3d.tex_type = 2; // 3D
        vol3d.width = 8;
        vol3d.height = 8;
        vol3d.depth = 4;
        vol3d.layers = 1;
        vol3d.mips = 1;
        vol3d.z_block_depth = 4;
        vol3d.z_slab_stride = 8u * 8u * 4u * 4u;
        std::vector<ImageHistoryRecord> v3d_src;
        if (!ForEachImageHistoryChunk(vol3d, [&](const H& part, size_t bytes) {
                v3d_src.push_back({part, std::vector<uint8_t>(bytes, uint8_t(0x70 + part.z))});
                return true;
            })) {
            return false;
        }
        r.ResetReplayState(fake_guest.data(), translate, nullptr);
        r.BeginFrameSlot(0);
        std::vector<ImageHistoryRecord> full_src = prio_src;
        full_src.insert(full_src.end(), v3d_src.begin(), v3d_src.end());
        if (!r.RestoreImageHistory(full_src)) {
            std::fprintf(stderr, "history: full_src restore failed\n");
            return false;
        }
        // A new frame resets its working masks without forgetting prior owners.
        // Exercise a complete cube, untouched faces and several disjoint mips.
        constexpr uint16_t face_masks[6] = {0x00, 0x04, 0x11, 0x02, 0x0c, 0x10};
        auto& cubemap = r.vol_pool_[cube.slot];
        for (uint32_t face = 0; face < cube.layers; ++face)
            cubemap.ever_layer_mip_written_mask[face] = face_masks[face];
        cubemap.mip_written_mask = 0x02;
        cubemap.last_write_frame = 0;
        r.depth_pool_[dep.slot].layer_used_mask = 0;
        r.depth_pool_[dep.slot].ever_layer_used_mask = 1;
        r.depth_pool_[dep.slot].last_render_frame = 0;
        std::vector<ImageHistoryRecord> captured;
        auto checkpoint = [&](std::vector<ImageHistoryRecord>& out) {
            return r.CaptureImageHistory(
                    [](void* u, const H& h, const uint8_t* data, size_t bytes) -> bool {
                        static_cast<std::vector<ImageHistoryRecord>*>(u)->push_back(
                            {h, std::vector<uint8_t>(data, data + bytes)});
                        return true;
                    },
                    &out, SIZE_MAX, 0, ParallelRecorder::HistoryMode::Checkpoint);
        };
        if (!checkpoint(captured)) {
            std::fprintf(stderr, "history: full_src capture failed\n");
            return false;
        }
        if (!ValidateImageHistorySequence(captured) || captured.size() != full_src.size()) return false;
        unsigned faces = 0;
        size_t conflict = 0;
        for (size_t i = 0; i < captured.size(); ++i) {
            if (captured[i].data != full_src[i].data) {
                std::fprintf(stderr, "history: checkpoint stripe %zu changed pixels\n", i);
                return false;
            }
            auto& h = captured[i].header;
            if (h.kind != H::Volume || h.slot != cube.slot || h.mip != 1) continue;
            ++faces;
            conflict = i;
            // The altered stripe is valid individually, but contradicts the
            // same face at mip zero. Both paths must reject it.
            h.flags ^= 1u << H::HistoryShift;
            if (!ValidateImageHistory(h, captured[i].data.size()) || ValidateImageHistorySequence(captured))
                return false;
            h.flags ^= 1u << H::HistoryShift;
        }
        if (faces != cube.layers) return false;
        r.ResetReplayState(fake_guest.data(), translate, nullptr);
        r.BeginFrameSlot(0);
        struct VecImgReader {
            const std::vector<ImageHistoryRecord>* v = nullptr;
            size_t i = 0;
            size_t cur = 0;
        } ir{&captured};
        uint32_t out_stripes = 0;
        uint64_t out_bytes = 0;
        auto hydrate = [&]() {
            return r.RestoreImageHistoryStream(
                [](void* u, bool* more, H* hdr, size_t* bytes) -> bool {
                    auto* st = static_cast<VecImgReader*>(u);
                    if (st->i >= st->v->size()) {
                        *more = false;
                        return true;
                    }
                    *more = true;
                    *hdr = (*st->v)[st->i].header;
                    *bytes = (*st->v)[st->i].data.size();
                    st->cur = *bytes;
                    return true;
                },
                [](void* u, uint8_t* dst, size_t bytes) -> bool {
                    auto* st = static_cast<VecImgReader*>(u);
                    if (st->i >= st->v->size() || bytes != st->cur) return false;
                    std::memcpy(dst, (*st->v)[st->i++].data.data(), bytes);
                    return true;
                },
                &ir, &out_stripes, &out_bytes);
        };
        captured[conflict].header.flags ^= 1u << H::HistoryShift;
        if (hydrate() || ir.i != conflict) return false;
        captured[conflict].header.flags ^= 1u << H::HistoryShift;
        r.ResetReplayState(fake_guest.data(), translate, nullptr);
        r.BeginFrameSlot(0);
        ir = {&captured};
        const uint32_t old_desc_epoch = r.desc_cache_epoch_;
        const uint64_t old_rt_epoch = r.rt_struct_epoch_;
        if (!hydrate()) {
            std::fprintf(stderr, "history: RestoreImageHistoryStream failed\n");
            return false;
        }
        if (out_stripes != captured.size() || out_bytes == 0 ||
            r.vol_pool_[1].z_block_depth != 4u ||
            r.wsi_frames_presented_ != 10u || r.gpu_submit_seq_ != 10u ||
            r.desc_cache_epoch_ == old_desc_epoch || r.rt_struct_epoch_ == old_rt_epoch) {
            std::fprintf(stderr, "history: stream post-conditions failed zblk=%u stripes=%u/%zu\n",
                         r.vol_pool_[1].z_block_depth, out_stripes, captured.size());
            return false;
        }
        const auto& restored_cube = r.vol_pool_[cube.slot];
        const auto& restored_depth = r.depth_pool_[dep.slot];
        if (restored_cube.last_write_frame || restored_cube.mip_written_mask != 0x02 ||
            restored_depth.last_render_frame || restored_depth.layer_used_mask != 0 ||
            restored_depth.ever_layer_used_mask != 1) {
            std::fprintf(stderr, "history: current and prior masks merged on restore\n");
            return false;
        }
        for (uint32_t face = 0; face < cube.layers; ++face) {
            if (restored_cube.ever_layer_mip_written_mask[face] != face_masks[face]) {
                std::fprintf(stderr, "history: face %u gained or lost mip history\n", face);
                return false;
            }
        }

        std::vector<ImageHistoryRecord> again;
        if (!checkpoint(again) || again.size() != captured.size()) return false;
        for (size_t i = 0; i < again.size(); ++i) {
            if (std::memcmp(&again[i].header, &captured[i].header, sizeof(H)) ||
                again[i].data != captured[i].data) {
                std::fprintf(stderr, "history: restored checkpoint changed stripe %zu\n", i);
                return false;
            }
        }

        // Simulate the last frame of a lap leaving different bytes in live
        // color, depth, cube and 3D images. Only the wrap consumes the initial
        // image inputs. The live layout and per-face write history must survive.
        auto lap = std::make_unique<MframeData>();
        lap->history = captured;
        const auto color_image = r.rt_pool_[col.slot].image;
        const auto depth_image = r.depth_pool_[dep.slot].image;
        const auto cube_image = cubemap.image;
        const auto volume_image = r.vol_pool_[vol3d.slot].image;
        for (auto& stripe : lap->history) {
            stripe.header.layout = VK_IMAGE_LAYOUT_GENERAL;
            stripe.header.frame = 28;
            for (auto& b : stripe.data) b ^= 0x55u;
        }
        auto unchanged = [&](const std::vector<ImageHistoryRecord>& expected) {
            std::vector<ImageHistoryRecord> observed;
            if (!checkpoint(observed) || observed.size() != captured.size() ||
                color_image != r.rt_pool_[col.slot].image || depth_image != r.depth_pool_[dep.slot].image ||
                cube_image != cubemap.image || volume_image != r.vol_pool_[vol3d.slot].image) return false;
            for (size_t i = 0; i < observed.size(); ++i) {
                if (std::memcmp(&observed[i].header, &captured[i].header, sizeof(H)) ||
                    observed[i].data != expected[i].data) return false;
            }
            return true;
        };
        if (!step(r, *lap, 1u, nullptr, nullptr, nullptr)) return false;
        if (!unchanged(captured)) {
            std::fprintf(stderr, "history: adjacent frame rewound a live image\n");
            return false;
        }
        if (!step(r, *lap, 0u, nullptr, nullptr, nullptr)) return false;
        if (!unchanged(lap->history)) {
            std::fprintf(stderr, "history: live sequence wrap retained the previous lap's pixels\n");
            return false;
        }


        // A valid stripe can refer to a slot that now belongs to another
        // address or shape. Preserve its live contents while reseeding peers.
        const auto first_lap = lap->history;
        lap->history = captured;
        for (auto& stripe : lap->history) {
            auto& h = stripe.header;
            if (h.kind == H::Color) h.gpu_va += 0x10000;
            if (h.kind == H::Depth) h.layer_stride += 4096;
            if (h.kind == H::Volume && h.slot == vol3d.slot) h.z_block_depth = 2;
        }
        auto mixed = first_lap;
        for (size_t i = 0; i < mixed.size(); ++i) {
            const auto& h = mixed[i].header;
            if (h.kind == H::Volume && h.slot == cube.slot) mixed[i].data = captured[i].data;
        }
        if (!step(r, *lap, 0u, nullptr, nullptr, nullptr) || !unchanged(mixed)) {
            std::fprintf(stderr, "history: sequence wrap changed a reassigned image\n");
            return false;
        }
        lap->history = captured;
        lap->history.pop_back();
        if (step(r, *lap, 0u, nullptr, nullptr, nullptr) || !unchanged(mixed)) {
            std::fprintf(stderr, "history: truncated sequence history touched live pixels\n");
            return false;
        }
        lap->history = captured;
        if (!step(r, *lap, 0u, nullptr, nullptr, nullptr) || !unchanged(captured)) return false;
        std::printf("history: live wrap reseeded only matching image inputs\n");

        // 3. Streaming gpu_written SSBO round-trip with guest-RAM-seeded shadow_words + CpuNoAccess.
        auto make_ssbo = [&](uint64_t gva, uint32_t val, bool cpu_no_access, uint32_t bytes = 256u) -> bool {
            size_t off = SIZE_MAX;
            if (!r.ssbo_alloc_.Alloc(bytes, 256u, &off) ||
                !r.ssbo_pool_.EnsureRangeCommitted(off, bytes)) {
                return false;
            }
            uint32_t* p = reinterpret_cast<uint32_t*>(r.ssbo_pool_.MappedBase() + off);
            for (size_t k = 0; k < bytes / 4u; ++k) p[k] = val;
            r.ssbo_pool_.FlushCpuRangeNoFence(off, bytes);
            ParallelRecorder::PersistentSsboEntry e{};
            e.guest_va = gva;
            e.host_off[0] = off;
            e.host_va[0] = r.ssbo_pool_.GpuBase() + off;
            e.size = bytes;
            e.pool_sz = bytes;
            e.gpu_written = true;
            e.cpu_no_access = cpu_no_access;
            r.gpu_written_ssbo_indices_.push_back(static_cast<uint32_t>(r.ssbo_entries_.size()));
            r.ssbo_entries_.push_back(std::move(e));
            return true;
        };
        if (!make_ssbo(0x20000000ull, 0xDEADBEEFu, false) ||
            !make_ssbo(0x20001000ull, 0xCAFEBABEu, true)) {
            std::fprintf(stderr, "history: SSBO setup failed\n");
            return false;
        }
        r.ssbo_pool_.FlushCpuFence();

        auto expect_bad_buffers = [&](const char* reason, size_t budget) {
            unsigned delivered = 0;
            const bool partial = r.CaptureGpuWrittenSsbos(
                [](void* u, const GpuSsboSnapshotHeader&, const uint8_t*, size_t) {
                    ++*static_cast<unsigned*>(u);
                    return true;
                }, &delivered, budget);
            if (partial || delivered) {
                std::fprintf(stderr, "history: %s accepted=%d records=%u\n", reason, int(partial), delivered);
                complete = false;
            }
        };
        expect_bad_buffers("short SSBO budget", 511u);
        auto& owner = r.ssbo_entries_.back();
        owner.guest_va = 0x20000080ull;
        expect_bad_buffers("overlapping GPU writers", 512u);
        owner.guest_va = 0x20001000ull;
        const size_t off = owner.host_off[0];
        owner.host_off[0] = r.ssbo_pool_.Capacity();
        expect_bad_buffers("invalid SSBO source", 512u);
        owner.host_off[0] = off;
        if (!complete) return false;

        // Preserve divergent CPU and GPU data across sparse shadow pages.
        // A guest write in the first resumed frame must only patch its own word.
        if (!make_ssbo(large_gva, 0u, false, large_bytes)) return false;
        auto& large = r.ssbo_entries_.back();
        uint8_t* gpu = r.ssbo_pool_.MappedBase() + large.host_off[0];
        uint8_t* cpu = fake_guest.data() + large_cpu;
        large.last_used_frame = static_cast<uint32_t>(r.gpu_submit_seq_);
        large.last_presync_frame = large.last_used_frame;
        large.last_gpu_write_frame = large.last_used_frame;
        for (uint32_t at : {0u, large_bytes - 8u}) {
            gpu[at] = 42;
            cpu[at] = 17;
        }
        r.ssbo_pool_.FlushCpuRangeNoFence(large.host_off[0], large_bytes);
        r.ssbo_pool_.FlushCpuFence();
        large.large_shadow = std::make_unique<ParallelRecorder::LargeSsboShadowTable>();
        large.large_shadow->InitPageHashes(cpu, large_bytes);
        for (uint32_t page : {0u, large_bytes / 4096u - 1u}) {
            if (!large.large_shadow->EnsurePage(page, large_bytes / 4u, gpu, nullptr, 0, cpu + page * 4096u))
                return false;
        }

        // These writes happened after the last GPU submission and before
        // the menu froze the guest. The next submission still owes them.
        cpu[8] = 77;
        cpu[large_bytes - 12u] = 13;
        constexpr uint64_t sparse_gva = 0x30000000ull;
        constexpr uint32_t sparse_bytes = (ParallelRecorder::kMaxLargeShadowPages + 1u) * 4096u;
        auto xlate_span = [](uint64_t gva, uint64_t* out_contig, uint32_t, void*) -> uint64_t {
            if (gva >= sparse_gva && gva < sparse_gva + sparse_bytes) {
                *out_contig = 4096u - (gva & 4095u);
                return kGuestBase + 4096u + (gva & 4095u);
            }
            if (gva >= large_gva && gva < large_gva + large_bytes) {
                *out_contig = 2048u - (gva & 2047u);
                return large_cpu + gva - large_gva;
            }
            if (gva >= 0x20000000ull && gva < 0x20000100ull) {
                const uint64_t rel = gva - 0x20000000ull;
                if (out_contig) *out_contig = 256ull - rel;
                return kGuestBase + rel;
            }
            if (out_contig) *out_contig = 0ull;
            return 0ull;
        };

        // A stale acceleration index must not hide an authoritative owner.
        r.gpu_written_ssbo_indices_.pop_back();
        std::vector<std::pair<GpuSsboSnapshotHeader, std::vector<uint8_t>>> ssbo_cap;
        uint32_t cap_cnt = 0;
        uint64_t cap_bytes = 0;
        auto save_ssbo = [](void* u, const GpuSsboSnapshotHeader& hdr, const uint8_t* data, size_t bytes) {
            static_cast<decltype(ssbo_cap)*>(u)->emplace_back(hdr, std::vector<uint8_t>(data, data + bytes));
            return true;
        };
        constexpr size_t expected_bytes = 512u + large_bytes + 2u * sizeof(GpuSsboShadowWord);
        if (r.CaptureGpuWrittenSsbos(save_ssbo, &ssbo_cap, expected_bytes - 1u, &cap_cnt, &cap_bytes,
                                     fake_guest.data(), xlate_span, nullptr) ||
            !ssbo_cap.empty() || cap_cnt || cap_bytes) return false;
        if (!r.CaptureGpuWrittenSsbos(save_ssbo, &ssbo_cap, expected_bytes, &cap_cnt, &cap_bytes,
                                      fake_guest.data(), xlate_span, nullptr) ||
            cap_cnt != 4u || cap_bytes != expected_bytes || ssbo_cap.size() != 4u ||
            ssbo_cap.back().first.flags != GpuSsboSnapshotHeader::CpuShadow) {
            std::fprintf(stderr, "history: CaptureGpuWrittenSsbos failed cnt=%u bytes=%llu\n",
                         cap_cnt, static_cast<unsigned long long>(cap_bytes));
            return false;
        }

        r.gpu_written_ssbo_indices_.push_back(2u);
        auto resume = [&] {
            using Delta = std::pair<uint32_t, uint32_t>;
            std::vector<Delta> patches;
            auto to_cpu = [](uint64_t va, void*) -> uint64_t {
                return va >= large_gva && va < large_gva + large_bytes ? large_cpu + va - large_gva : 0ull;
            };
            for (uint32_t frame = 1; frame <= 2; ++frame) {
                cpu[4] = static_cast<uint8_t>(frame);
                cpu[large_bytes - 4] = static_cast<uint8_t>(frame + 2u);
                r.pending_cpu_ssbo_patches_.clear();
                r.PreSyncActiveGpuWrittenSsbos(fake_guest.data(), to_cpu, nullptr, nullptr, nullptr);
                r.pending_cpu_ssbo_patches_.ForEach([&](const StorageWrites::Word& patch) {
                    if (patch.entry_idx == 2u) patches.emplace_back(patch.word_idx, patch.value);
                });
                ++r.gpu_submit_seq_;
            }
            r.pending_cpu_ssbo_patches_.clear();
            cpu[4] = cpu[large_bytes - 4] = 0;
            return patches;
        };
        const auto control = resume();
        constexpr uint32_t tail_word = large_bytes / 4u - 1u;
        if (control != std::vector<std::pair<uint32_t, uint32_t>>
                           {{1, 1}, {2, 77}, {tail_word - 2u, 13}, {tail_word, 3}, {1, 2}, {tail_word, 4}}) {
            std::fprintf(stderr, "history: large SSBO control emitted %zu patches\n", control.size());
            return false;
        }

        // Seed restored guest RAM at fake_guest + kGuestBase with 0x11111111.
        for (size_t off = 0; off < 256u; off += 4u) {
            const uint32_t cpu_word = 0x11111111u;
            std::memcpy(fake_guest.data() + kGuestBase + off, &cpu_word, 4u);
        }
        r.ResetReplayState(fake_guest.data(), translate, nullptr);
        r.BeginFrameSlot(0);
        struct VecSsboReader {
            const std::vector<std::pair<GpuSsboSnapshotHeader, std::vector<uint8_t>>>* v = nullptr;
            size_t i = 0;
        } sr{&ssbo_cap};
        uint32_t res_cnt = 0;
        uint64_t res_bytes = 0;
        auto restore = [&] {
            sr.i = 0;
            return r.RestoreGpuWrittenSsbosStream(
                [](void* u, bool* more, GpuSsboSnapshotHeader* hdr) -> bool {
                    auto* st = static_cast<VecSsboReader*>(u);
                    if (st->i >= st->v->size()) {
                        *more = false;
                        return true;
                    }
                    *more = true;
                    *hdr = (*st->v)[st->i].first;
                    return true;
                },
                [](void* u, uint8_t* dst, size_t bytes) -> bool {
                    auto* st = static_cast<VecSsboReader*>(u);
                    if (st->i >= st->v->size() || (*st->v)[st->i].second.size() != bytes) return false;
                    std::memcpy(dst, (*st->v)[st->i++].second.data(), bytes);
                    return true;
                },
                &sr, fake_guest.data(), xlate_span, nullptr, &res_cnt, &res_bytes);
        };
        // No allocation, owner or index may survive a failed late record.
        auto rejected = [&] {
            return !restore() && !res_cnt && !res_bytes && r.ssbo_entries_.empty() &&
                   r.gpu_written_ssbo_indices_.empty();
        };
        const auto original = ssbo_cap.back();
        ssbo_cap.pop_back();
        if (!rejected()) return false;
        ssbo_cap.push_back(original);
        ssbo_cap.back().second.pop_back();
        if (!rejected()) return false;
        ssbo_cap.back() = original;
        ssbo_cap.back().first.guest_va += 4u;
        if (!rejected()) return false;
        for (uint32_t idx : {1u, 2u, large_bytes / 4u}) {
            ssbo_cap.back() = original;
            std::memcpy(ssbo_cap.back().second.data() + sizeof(GpuSsboShadowWord), &idx, sizeof(idx));
            if (!rejected()) return false;
        }
        ssbo_cap.back() = original;
        if (!restore() || res_cnt != 4u || res_bytes != expected_bytes || r.ssbo_entries_.size() != 3u) {
            std::fprintf(stderr, "history: RestoreGpuWrittenSsbosStream failed cnt=%u\n", res_cnt);
            return false;
        }
        const auto& e0 = r.ssbo_entries_[0];
        const auto& e1 = r.ssbo_entries_[1];
        uint32_t w0 = 0, w1 = 0;
        std::memcpy(&w0, r.ssbo_pool_.MappedBase() + e0.host_off[0], 4u);
        std::memcpy(&w1, r.ssbo_pool_.MappedBase() + e1.host_off[0], 4u);
        const bool e0_ok = (w0 == 0xDEADBEEFu && e0.gpu_written && !e0.cpu_no_access &&
                            e0.gpu_words.size() == 64u && e0.gpu_words[0] == 0xDEADBEEFu &&
                            e0.shadow_words.size() == 64u && e0.shadow_words[0] == 0x11111111u &&
                            e0.shadow_flags.size() == 64u && (e0.shadow_flags[0] & ParallelRecorder::kSsboWordGpuWrote) != 0u);
        const bool e1_ok = (w1 == 0xCAFEBABEu && e1.gpu_written && e1.cpu_no_access);
        if (!e0_ok || !e1_ok) {
            std::fprintf(stderr, "history: SSBO content mismatch e0_ok=%d e1_ok=%d w0=0x%x w1=0x%x\n",
                         e0_ok, e1_ok, w0, w1);
            return false;
        }
        const auto restored = resume();
        if (restored != control) {
            std::fprintf(stderr, "history: large SSBO control patches=%zu restored=%zu", control.size(), restored.size());
            for (const auto& [idx, val] : restored) std::fprintf(stderr, " [%u]=%u", idx, val);
            std::fprintf(stderr, "\n");
            return false;
        }
        // Sparse entries larger than the shadow budget are representable
        // unless too many pages actually have distinct CPU and GPU versions.
        r.ResetReplayState(fake_guest.data(), translate, nullptr);
        r.BeginFrameSlot(0);
        ssbo_cap.clear();
        if (!make_ssbo(sparse_gva, 42u, false, sparse_bytes)) return false;
        r.ssbo_pool_.FlushCpuFence();
        auto save_sparse = [&] {
            return r.CaptureGpuWrittenSsbos(save_ssbo, &ssbo_cap, sparse_bytes, &cap_cnt, &cap_bytes,
                                             fake_guest.data(), xlate_span, nullptr);
        };
        if (save_sparse() || cap_cnt || cap_bytes || !ssbo_cap.empty()) return false;
        const size_t sparse_offset = r.ssbo_entries_[0].host_off[0];
        auto* sparse = r.ssbo_pool_.MappedBase() + sparse_offset;
        std::memset(sparse, 0, sparse_bytes);
        sparse[sparse_bytes - 4] = 42;
        r.ssbo_pool_.FlushCpuRangeNoFence(sparse_offset, sparse_bytes);
        r.ssbo_pool_.FlushCpuFence();
        if (!save_sparse() || cap_cnt != 1u || cap_bytes != sparse_bytes) return false;
        r.ResetReplayState(fake_guest.data(), translate, nullptr);
        r.BeginFrameSlot(0);
        if (!restore() || res_cnt != 1u || res_bytes != sparse_bytes) return false;
        const auto& shadow = r.ssbo_entries_[0].large_shadow;
        if (!shadow || shadow->pages.size() != 2u) return false;
        const auto* tail = shadow->FindPage(sparse_bytes / 4096u - 1u);
        return tail && tail->gpu_words[1023] == 42u && tail->shadow_words[1023] == 0u;
    }
};

} // namespace mariachii::gpu

namespace mariachii::replay {

// Exercise real attachment and GPU buffer owners from the last live frame.
// Only host replay uses this. RAM, channels and HLE belong to the NRO tests.
inline bool FinishReplay(gpu::ParallelRecorder& active, gpu::VkContext& vk, bool verify,
                         const uint8_t* ram, gpu::ParallelRecorder::TranslateSpanWorkerFn translate, void* user) {
    if (!verify) {
        active.Shutdown();
        return true;
    }
    using Recorder = gpu::ParallelRecorder;
    struct Session {
        Recorder* recorder;
        const uint8_t* memory;
        Recorder::TranslateSpanWorkerFn translate;
        void* user;
        uint32_t stripes = 0, buffers = 0;
        uint64_t image_bytes = 0, buffer_bytes = 0;
    } session{&active, ram, translate, user};
    state::GpuStreamHooks hooks{};
    hooks.user = &session;
    hooks.capture_images = [](void* u, gpu::ImageHistorySink out, void* dst, uint64_t limit, uint64_t priority) {
        auto& s = *static_cast<Session*>(u);
        return s.recorder->CaptureImageHistory(out, dst, limit, priority, Recorder::HistoryMode::Checkpoint);
    };
    hooks.capture_ssbos = [](void* u, gpu::GpuSsboSink out, void* dst, uint64_t limit) {
        auto& s = *static_cast<Session*>(u);
        return s.recorder->CaptureGpuWrittenSsbos(out, dst, limit, nullptr, nullptr, s.memory, s.translate, s.user);
    };
    hooks.restore_images = [](void* u, gpu::ImageHistoryHeaderSource header, gpu::ImageHistoryBytesReader read,
                              void* src, uint32_t* count, uint64_t* bytes) {
        auto& s = *static_cast<Session*>(u);
        if (!s.recorder->RestoreImageHistoryStream(header, read, src, count, bytes)) return false;
        s.stripes = *count;
        s.image_bytes = *bytes;
        return true;
    };
    hooks.restore_ssbos = [](void* u, gpu::GpuSsboHeaderSource header, gpu::GpuSsboBytesReader read,
                             void* src, uint32_t* count, uint64_t* bytes) {
        auto& s = *static_cast<Session*>(u);
        if (!s.recorder->RestoreGpuWrittenSsbosStream(header, read, src, s.memory, s.translate, s.user,
                                                      count, bytes)) return false;
        s.buffers = *count;
        s.buffer_bytes = *bytes;
        return true;
    };
    const char* temp = std::getenv("TMPDIR");
    std::string dir = std::string(temp && *temp ? temp : "/tmp") + "/state-replay-XXXXXX";
    if (!::mkdtemp(dir.data())) {
        active.Shutdown();
        return false;
    }
    const std::string before = dir + "/before.sol", after = dir + "/after.sol";
    auto transfer = [&](const std::string& path, bool load) {
        state::Archive ar;
        const state::Identity id{1, 1, 1};
        state::Preview preview{1, 1, {}};
        auto snap = std::make_unique<state::GpuCheckpointSnapshot>();
        std::string why;
        session.recorder->WaitAllInFlight();
        const bool opened = load ? ar.Open(path, id, preview) : ar.Create(path, id, preview);
        if (opened && state::GpuState::Transfer(ar, *snap, &why, &hooks) && ar.Finish()) return true;
        std::fprintf(stderr, "replay: checkpoint %s failed (%s)\n", load ? "restore" : "capture",
                     why.empty() ? ar.Error() : why.c_str());
        return false;
    };
    const bool open_source_driver = active.OpenSourceDriver();
    bool ok = transfer(before, false);
    active.Shutdown();
    if (ok) {
        auto next = std::make_unique<Recorder>();
        ok = next->Init(&vk);
        if (ok) {
            session.recorder = next.get();
            next->SetOpenSourceDriver(open_source_driver);
            next->BeginFrameSlot(0);
            ok = transfer(before, true) && (session.stripes || session.buffers) && transfer(after, false);
        }
        next->Shutdown();
    }
    if (ok) {
        // A second, deterministic archive must reproduce the first in full,
        // including the per-layer masks and CPU baselines of GPU-written data.
        std::ifstream a(before, std::ios::binary), b(after, std::ios::binary);
        char ba[16384], bb[16384];
        do {
            a.read(ba, sizeof(ba));
            b.read(bb, sizeof(bb));
            ok = !a.bad() && !b.bad() && a.gcount() == b.gcount() && !std::memcmp(ba, bb, a.gcount());
        } while (ok && a.gcount());
        ok = ok && a.eof() && b.eof();
    }
    for (const auto* path : {&before, &after})
        if (::unlink(path->c_str()) && errno != ENOENT) ok = false;
    if (::rmdir(dir.c_str())) ok = false;
    std::printf("replay: checkpoint resources %s stripes=%u image_bytes=%llu buffers=%u buffer_bytes=%llu\n",
                ok ? "exact" : "failed", session.stripes, (unsigned long long)session.image_bytes,
                session.buffers, (unsigned long long)session.buffer_bytes);
    return ok;
}

// Exercise the actual image allocations, submissions and v4 stream without
// relying on a guest application to generate every supported view type.
inline bool CheckImageHistory(gpu::ParallelRecorder& recorder) {
    using H = gpu::ImageHistory;
    gpu::MframeData source{};
    gpu::MframeCaptureInput input{};
    uint8_t guest = 0;
    input.fastmem_base = &guest;
    input.frame_num = 18;
    input.passes = &source.passes;
    input.draws = &source.draws;
    input.draw_res = &source.draw_res;
    input.translate_span = [](uint64_t, uint64_t*, void*) -> uint64_t { return 0; };

    auto image = [](uint32_t kind, uint32_t slot, VkFormat fmt, uint32_t width, uint32_t height,
                    uint32_t layers, uint32_t mips) {
        H h{};
        h.kind = kind;
        h.slot = slot;
        h.frame = 17;
        h.last_used_frame = 13;
        h.gpu_va = 0x8000000ull + slot * 0x100000ull;
        h.width = width;
        h.height = height;
        h.layers = layers;
        h.mips = mips;
        h.format = fmt;
        h.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        h.aspect = (fmt == VK_FORMAT_D16_UNORM || fmt == VK_FORMAT_D32_SFLOAT ||
                    fmt == VK_FORMAT_D32_SFLOAT_S8_UINT) ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT;
        return h;
    };
    auto history = [&](H h) {
        if (h.kind == H::Volume) h.z_block_depth = 16;
        return ForEachImageHistoryChunk(h, [&](const H& part, size_t bytes) {
            const uint8_t fill = static_cast<uint8_t>(part.slot + part.aspect + part.layer + part.mip +
                                                      part.z + part.row / 128u);
            source.history.push_back({part, std::vector<uint8_t>(bytes, fill)});
            return true;
        });
    };
    // Cross the 32 MiB batch boundary inside a single mip.
    auto color = image(H::Color, 4, VK_FORMAT_R8G8B8A8_UNORM, 4096, 2128, 1, 1);
    color.flags = H::Rendered;
    color.last_render_frame = 11;
    color.layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    auto depth = image(H::Depth, 1, VK_FORMAT_D32_SFLOAT_S8_UINT, 1024, 1024, 2, 1);
    depth.flags = H::LayoutInit;
    depth.layout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    auto array = image(H::Depth, 300, VK_FORMAT_D16_UNORM, 128, 128, 8, 4);
    array.layer_stride = 65536;
    array.mip_offsets[1] = 32768;
    auto cube = image(H::Volume, 2, VK_FORMAT_R8G8B8A8_UNORM, 16, 16, 6, 5);
    cube.tex_type = 3;
    cube.last_render_frame = 12;
    {
        uint32_t eff_bh = 16u;
        while (eff_bh > 1u && cube.height <= (eff_bh >> 1) * 8u) eff_bh >>= 1;
        gpu::TegraMipLevelInfo mi[16]{};
        gpu::ComputeTegraMipLayout(cube.width, cube.height, 1u, 1u, 1u, 4u, eff_bh, 1u, 0u, cube.mips, false, mi, nullptr);
        for (uint32_t m = 0; m < cube.mips && m < 8u; ++m) cube.mip_offsets[m] = static_cast<uint32_t>(mi[m].src_offset);
    }
    auto volume = image(H::Volume, 5, VK_FORMAT_R16G16B16A16_SFLOAT, 32, 32, 1, 1);
    volume.tex_type = 2;
    volume.depth = 8;
    volume.last_render_frame = 13;
    if (!history(color) || !history(depth) || !history(array) || !history(cube) || !history(volume)) return false;
    // The first image is larger than the stripe cap. A duplicated first
    // stripe must be rejected even if its byte count is valid in isolation.
    const H second = source.history[1].header;
    source.history[1].header.row = 0;
    if (ValidateImageHistorySequence(source.history)) return false;
    source.history[1].header = second;

    auto texture = [&](VkFormat fmt, VkImageViewType type, uint32_t w, uint32_t h,
                       uint32_t slices, uint32_t layers, bool sparse) {
        auto& t = source.textures.emplace_back();
        auto& d = t.descriptor;
        auto& im = d.image;
        im = image(H::Texture, static_cast<uint32_t>(source.textures.size()) + 2, fmt, w, h, layers, 4);
        im.depth = slices;
        im.tex_type = type == VK_IMAGE_VIEW_TYPE_3D ? 2u : 0u;
        d.view_key = 0x1234ull + im.slot;
        d.width = w;
        d.height = h;
        d.block_height = 1;
        d.view_type = type;
        d.base_mip = 1;
        d.view_mips = 3;
        if (fmt == VK_FORMAT_R8G8B8A8_UNORM) d.components.r = VK_COMPONENT_SWIZZLE_B;
        if (sparse) {
            t.resident.assign(layers, 1);
            t.resident[1] = 0;
            im.mip_written_mask = 12; // shared tail at mips 2 and 3
        }
        return ForEachTextureHistoryChunk(im, sparse ? t.resident.data() : nullptr, [&](const H& part, size_t bytes) {
            const uint8_t fill = static_cast<uint8_t>(15 + part.layer + part.mip + part.z);
            t.stripes.push_back({part, std::vector<uint8_t>(bytes, fill)});
            return true;
        });
    };
    if (!texture(VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_VIEW_TYPE_2D, 31, 15, 1, 1, false) ||
        !texture(VK_FORMAT_D16_UNORM, VK_IMAGE_VIEW_TYPE_2D_ARRAY, 64, 64, 1, 3, true) ||
        !texture(VK_FORMAT_D32_SFLOAT, VK_IMAGE_VIEW_TYPE_2D, 64, 64, 1, 1, false) ||
        !texture(VK_FORMAT_R16_SFLOAT, VK_IMAGE_VIEW_TYPE_3D, 32, 32, 7, 1, false) ||
        !texture(VK_FORMAT_BC1_RGBA_UNORM_BLOCK, VK_IMAGE_VIEW_TYPE_CUBE, 64, 64, 1, 6, false) ||
        !texture(VK_FORMAT_BC3_SRGB_BLOCK, VK_IMAGE_VIEW_TYPE_2D_ARRAY, 71, 66, 1, 4, true) ||
        !texture(VK_FORMAT_BC7_UNORM_BLOCK, VK_IMAGE_VIEW_TYPE_2D_ARRAY, 1025, 1037, 1, 6, true)) return false;

    for (int iteration = 0; iteration < 2; ++iteration) {
        if (iteration) {
            recorder.ResetReplayState(&guest, [](uint64_t, void*) -> uint64_t { return 0; }, nullptr);
        }
        recorder.BeginFrameSlot(0);
        auto* pixels = const_cast<uint32_t*>(recorder.ReadbackRgbaPtr());
        constexpr size_t count = gpu::ParallelRecorder::kRtWidth * gpu::ParallelRecorder::kRtHeight;
        if (!pixels) return false;
        std::fill_n(pixels, count, 0x12345678u);
        if (!recorder.RestoreImageHistory(source.history)) { std::fprintf(stderr, "history: RestoreImageHistory failed\n"); return false; }
        if (!recorder.RestoreTextures(source)) { std::fprintf(stderr, "history: RestoreTextures failed\n"); return false; }
        if (!recorder.HasRenderedSurface(color.gpu_va) || recorder.HasRenderedSurface(0) ||
            recorder.HasRenderedSurface(color.gpu_va + 4096) || recorder.HasRenderedSurface(depth.gpu_va))
            { std::fprintf(stderr, "history: HasRenderedSurface failed\n"); return false; }
        gpu::PassBatch probe{};
        probe.rt_va = 0x200000;
        probe.width = probe.height = 6144;
        if (recorder.ResolvePassDepthFormat(probe) != VK_FORMAT_UNDEFINED) { std::fprintf(stderr, "history: probe1 failed\n"); return false; }
        probe = {};
        probe.zeta_va = array.gpu_va + 4 * array.layer_stride + array.mip_offsets[1];
        probe.zeta_width = probe.width = array.width >> 1;
        probe.zeta_height = probe.height = array.height >> 1;
        if (recorder.ResolvePassDepthFormat(probe) != VK_FORMAT_D16_UNORM) { std::fprintf(stderr, "history: probe2 failed\n"); return false; }
        probe.zeta_width = probe.width = 1920;
        probe.zeta_height = probe.height = 1080;
        if (recorder.ResolvePassDepthFormat(probe) != VK_FORMAT_D32_SFLOAT_S8_UINT) { std::fprintf(stderr, "history: probe2 dim-mismatch guard failed\n"); return false; }
        probe.zeta_va = depth.gpu_va;
        probe.zeta_width = probe.width = depth.width;
        probe.zeta_height = probe.height = depth.height;
        if (recorder.ResolvePassDepthFormat(probe) != VK_FORMAT_D32_SFLOAT_S8_UINT) { std::fprintf(stderr, "history: probe3 failed\n"); return false; }
        // Accept the first batch, cancel during the next, then retry immediately.
        unsigned copied = 0;
        auto cancel = [](void* state, const H&, const uint8_t*, size_t) {
            return ++*static_cast<unsigned*>(state) < 5;
        };
        if (!iteration && (recorder.CaptureImageHistory(cancel, &copied) || copied != 5)) { std::fprintf(stderr, "history: cancel failed copied=%u\n", copied); return false; }
        gpu::MframeStream stream;
        if (!stream.Begin(input) || !recorder.CaptureImageHistory(gpu::MframeStream::SaveHistory, &stream) ||
            !stream.SaveCore(input) || !stream.SaveOutput(pixels, VK_FORMAT_R8G8B8A8_UNORM, {}) ||
            !recorder.CaptureTextures(stream) || !stream.Finish() ||
            !std::all_of(pixels, pixels + count, [](uint32_t c) { return c == 0x12345678u; })) { std::fprintf(stderr, "history: stream capture failed\n"); return false; }
        std::vector<uint8_t> wire;
        for (const auto& chunk : stream.TakeChunks()) wire.insert(wire.end(), chunk.begin(), chunk.end());
        gpu::MframeData out;
        if (!LoadMframeFromBuffer(wire.data(), wire.size(), &out) ||
            out.history.size() != source.history.size() || out.textures.size() != source.textures.size()) {
            std::fprintf(stderr, "history: LoadMframe failed hist=%zu/%zu tex=%zu/%zu\n",
                         out.history.size(), source.history.size(), out.textures.size(), source.textures.size());
            return false;
        }
        for (size_t i = 0; i < out.history.size(); ++i) {
            if (out.history[i].data != source.history[i].data ||
                std::memcmp(&out.history[i].header, &source.history[i].header, sizeof(H))) {
                std::fprintf(stderr, "history: mismatch at i=%zu kind=%u slot=%u data_eq=%d lrf=%llu/%llu luf=%llu/%llu\n",
                             i, out.history[i].header.kind, out.history[i].header.slot,
                             int(out.history[i].data == source.history[i].data),
                             (unsigned long long)out.history[i].header.last_render_frame,
                             (unsigned long long)source.history[i].header.last_render_frame,
                             (unsigned long long)out.history[i].header.last_used_frame,
                             (unsigned long long)source.history[i].header.last_used_frame);
                return false;
            }
        }
        size_t stripes = 0;
        for (size_t i = 0; i < out.textures.size(); ++i) {
            const auto& src = source.textures[i];
            const auto& dst = out.textures[i];
            if (src.descriptor.view_key != dst.descriptor.view_key ||
                src.descriptor.base_mip != dst.descriptor.base_mip ||
                src.descriptor.view_mips != dst.descriptor.view_mips ||
                src.descriptor.components.r != dst.descriptor.components.r) return false;
            size_t j = 0;
            for (const auto& r : dst.stripes) {
                ++stripes;
                // Dense replay materializes nonresident layers. Compare their
                // fill as well as the captured tail that follows each hole.
                if (!src.resident.empty() && r.header.layer == 1 && r.header.mip < 2) {
                    const uint8_t fill = r.header.format == VK_FORMAT_D16_UNORM ? 255 : 0;
                    if (!std::all_of(r.data.begin(), r.data.end(), [fill](uint8_t b) { return b == fill; })) return false;
                } else if (j >= src.stripes.size() || r.data != src.stripes[j++].data) return false;
            }
            if (j != src.stripes.size()) return false;
        }
        std::printf("history: iteration %d matched %zu history and %zu texture stripes\n",
                    iteration + 1, out.history.size(), stripes);
    }
    return true;
}

inline bool ReadUploadedImage(gpu::VkContext& vk, VkCommandBuffer cb, VkImage image,
                              gpu::DeviceBumpBuffer& readback, size_t bytes, uint32_t count,
                              const VkBufferImageCopy* regions) {
    if (!readback.Init(&vk, bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT)) return false;
    VkImageMemoryBarrier barrier{};
    barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    barrier.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    barrier.srcQueueFamilyIndex = barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.oldLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    barrier.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    barrier.image = image;
    barrier.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, count, 0, 1};
    vk.CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0,
                          0, nullptr, 0, nullptr, 1, &barrier);
    vk.CmdCopyImageToBuffer(cb, image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                            readback.Handle(), count, regions);
    VkMemoryBarrier visible{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                            VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT};
    vk.CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0,
                          1, &visible, 0, nullptr, 0, nullptr);
    if (vk.EndCommandBuffer(cb) != VK_SUCCESS) return false;
    VkSubmitInfo submit{};
    submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    submit.commandBufferCount = 1;
    submit.pCommandBuffers = &cb;
    if (vk.QueueSubmit(vk.graphics_queue, 1, &submit, VK_NULL_HANDLE) != VK_SUCCESS) return false;
    vk.WaitDevice();
    return true;
}

// Each ASTC block is one primary color. Check the BC3 endpoint of every
// block, including partial edges and the transition to the smaller mip.
inline bool CheckTiledAstc(gpu::VkContext& vk, gpu::TextureCache& cache, VkCommandBuffer cb,
                           uint32_t width, uint32_t height, uint64_t va) {
    constexpr uint32_t levels = 2;
    gpu::TegraMipLevelInfo mip[16]{};
    size_t stride = 0;
    gpu::ComputeTegraMipLayout(width, height, 1, 4, 4, 16, 16, 1, 0, levels, false, mip, &stride);
    std::vector<uint8_t> guest(stride);
    VkBufferImageCopy regions[levels]{};
    size_t bytes = 0;
    auto color = [](uint32_t x, uint32_t y, uint32_t m) { return (x + 2 * y + m) % 3; };
    for (uint32_t m = 0; m < levels; ++m) {
        const auto& l = mip[m];
        std::vector<uint16_t> data(size_t(l.blocks_w) * l.blocks_h * 8);
        for (uint32_t y = 0; y < l.blocks_h; ++y) {
            for (uint32_t x = 0; x < l.blocks_w; ++x) {
                auto* block = data.data() + (size_t(y) * l.blocks_w + x) * 8;
                block[0] = 0xfdfc;
                block[1] = block[2] = block[3] = block[7] = 0xffff;
                block[4 + color(x, y, m)] = 0xffff;
            }
        }
        gpu::SwizzleBlockLinear(guest.data() + l.src_offset, reinterpret_cast<uint8_t*>(data.data()),
                                l.blocks_w, l.blocks_h, 16, l.bh_gobs);
        regions[m].bufferOffset = bytes;
        regions[m].imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, m, 0, 1};
        regions[m].imageExtent = {l.width, l.height, 1};
        bytes += data.size() * 2;
    }
    const auto* tex = cache.UploadFromTic(cb, va, guest.data(), width, height, 0x40, true,
                                          true, 16, 0, 0, nullptr, 1, 1, 1, 2, 1, 0, 0, 1, stride);
    if (!tex || !tex->view || tex->width != width || tex->height != height) return false;
    cache.FlushAstcBatch(cb);
    cache.FlushStaging();
    gpu::DeviceBumpBuffer readback;
    if (!ReadUploadedImage(vk, cb, tex->image, readback, bytes, levels, regions)) return false;
    for (uint32_t m = 0; m < levels; ++m) {
        const auto& l = mip[m];
        for (uint32_t y = 0; y < l.blocks_h; ++y) {
            for (uint32_t x = 0; x < l.blocks_w; ++x) {
                const auto off = regions[m].bufferOffset + (size_t(y) * l.blocks_w + x) * 16;
                const auto* block = readback.MappedBase() + off;
                const uint16_t endpoints[] = {0xf800, 0x07e0, 0x001f};
                const uint16_t expected = endpoints[color(x, y, m)];
                const uint16_t first = block[8] | (block[9] << 8);
                const uint16_t second = block[10] | (block[11] << 8);
                if (first != expected && second != expected) {
                    std::fprintf(stderr, "history: ASTC %ux%u mip %u block %u,%u expected %04x got %04x/%04x\n",
                                 width, height, m, x, y, expected, first, second);
                    return false;
                }
            }
        }
    }
    std::printf("history: full-resolution ASTC %ux%u and mip verified\n", width, height);
    return true;
}

// The upload crosses two CPU windows and a guest mapping split in the
// middle of a GOB. Compare every byte returned by Vulkan to the scalar decoder.
inline bool CheckVolumeUpload(gpu::VkContext& vk, gpu::TextureCache& cache, VkCommandBuffer cb) {
    constexpr size_t bytes = 64u << 20;
    constexpr size_t base = 1u << 20;
    constexpr size_t split = (23u << 20) + 19u;
    constexpr size_t gap = 1u << 20;
    constexpr uint64_t va = 0x811000000ull;
    std::vector<uint8_t> guest(base + bytes + gap);
    std::vector<uint8_t> expected(bytes);
    auto* raw = guest.data() + base;
    for (size_t i = 0; i < bytes; ++i)
        raw[i] = static_cast<uint8_t>((i * 73u) ^ (i >> 8) ^ (i >> 16) ^ (i >> 24));
    gpu::DeswizzleBlockLinear3D(expected.data(), raw, 512, 512, 64, 4, 1, 16, false);
    std::memmove(raw + split + gap, raw + split, bytes - split);
    std::memset(raw + split, 0x53, gap);
    gpu::CaptureReads reads;
    auto translate = [](uint64_t address, uint64_t* span, void*) -> uint64_t {
        const size_t offset = address - va;
        if (offset >= bytes) return 0;
        *span = (offset < split ? split : bytes) - offset;
        return base + offset + (offset < split ? 0 : gap);
    };
    bool full = false;
    const auto upload = [&] {
        return cache.UploadFromTic(cb, va, raw, 512, 512, 0x09, false, true, 1, 0, 0, &full,
                                   64, 16, 2, 2, 0, 0, 0, 0, split, false,
                                   {guest.data(), translate, nullptr, &reads});
    };
    const auto before = cache.VramBytes();
    if (upload() || !full || cache.VramBytes() != before) return false;
    cache.ResetStagingForSlot(1);
    const auto* image = upload();
    if (!image || !image->view || full || image->guest_bytes != bytes || cache.VramBytes() <= before ||
        upload() != image) return false;
    size_t pages = 0;
    bool recorded_gap = false;
    reads.Visit([&](uint64_t address) {
        ++pages;
        if (address > base + split && address + 4096 <= base + split + gap) recorded_gap = true;
    });
    if (pages != bytes / 4096 + 1 || recorded_gap) return false;

    gpu::DeviceBumpBuffer readback;
    VkBufferImageCopy region{};
    region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    region.imageExtent = {512, 512, 64};
    if (!ReadUploadedImage(vk, cb, image->image, readback, bytes, 1, &region)) return false;
    if (std::memcmp(readback.MappedBase(), expected.data(), bytes) != 0) {
        std::fprintf(stderr, "history: volume contents differ from the reference decoder\n");
        return false;
    }
    std::printf("history: 64 MiB volume and split guest mapping verified byte for byte\n");
    return true;
}

// Fail one operation at a time on the same texture. None may publish a
// negative cache entry or leave an image allocation charged to the frame.
inline bool CheckTextureRetry(gpu::VkContext& vk) {
    auto cache = std::make_unique<gpu::TextureCache>();
    if (!cache->Init(&vk, 128u << 20)) return false;
    cache->ResetStagingForSlot(0);
    VkCommandPool pool = VK_NULL_HANDLE;
    const auto check = [&]() {
        const VkCommandPoolCreateInfo pi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr, 0,
                                         vk.graphics_queue_family};
        if (vk.CreateCommandPool(vk.device, &pi, nullptr, &pool) != VK_SUCCESS) return false;
        VkCommandBuffer cb = VK_NULL_HANDLE;
        const VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr,
                                              pool, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
        const VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, 0, nullptr};
        if (vk.AllocateCommandBuffers(vk.device, &ai, &cb) != VK_SUCCESS ||
            vk.BeginCommandBuffer(cb, &bi) != VK_SUCCESS) return false;
        uint8_t rgba[4096]{};
        gpu::CaptureReads reads;
        auto upload = [&]() {
            return cache->UploadFromTic(cb, 0x12340000, rgba, 32, 32, 0x08, false, false, 1, 128,
                                       0, nullptr, 1, 1, 1, 0, 0, 0, 0, 15, sizeof(rgba), false,
                                       {nullptr, nullptr, nullptr, &reads});
        };
        auto inject = [&](auto& function, auto failure) {
            const auto saved = function;
            function = failure;
            const auto* result = upload();
            function = saved;
            return !result && !cache->VramBytes();
        };
        cache->SetFrame(1);
        if (!inject(vk.CreateImage, [](VkDevice, const VkImageCreateInfo*, const VkAllocationCallbacks*,
                                       VkImage*) { return VK_ERROR_OUT_OF_DEVICE_MEMORY; }) ||
            !inject(vk.BindImageMemory, [](VkDevice, VkImage, VkDeviceMemory, VkDeviceSize) {
                return VK_ERROR_OUT_OF_DEVICE_MEMORY;
            }) ||
            !inject(vk.CreateImageView, [](VkDevice, const VkImageViewCreateInfo*, const VkAllocationCallbacks*,
                                           VkImageView*) { return VK_ERROR_OUT_OF_HOST_MEMORY; })) return false;
        const auto failures = cache->GetFrameUploadStats();
        if (failures.image_failures != 3 || failures.unsupported) return false;
        const auto& missing = reads.MissingTextures();
        if (missing.size() != 1 || missing.begin()->first != 0x12340000 ||
            missing.begin()->second != sizeof(rgba)) return false;
        cache->SetFrame(2);
        const auto* texture = upload();
        if (!texture || !texture->view || !cache->VramBytes() || upload() != texture ||
            cache->GetFrameUploadStats().image_failures || !CheckVolumeUpload(vk, *cache, cb)) return false;
        auto begin = [&] {
            cache->ResetStagingForSlot(0);
            return vk.ResetCommandPool(vk.device, pool, 0) == VK_SUCCESS &&
                   vk.BeginCommandBuffer(cb, &bi) == VK_SUCCESS;
        };
        return begin() && CheckTiledAstc(vk, *cache, cb, 6133, 1467, 0x830000000ull) &&
               begin() && CheckTiledAstc(vk, *cache, cb, 257, 5117, 0x840000000ull);
    };
    const bool ok = check();
    if (pool) vk.DestroyCommandPool(vk.device, pool, nullptr);
    cache->Shutdown();
    if (!ok) std::fprintf(stderr, "history: texture retry after allocation failure failed\n");
    return ok;
}

inline bool CheckGeneratedTargets(gpu::ParallelRecorder& recorder) {
    using H = gpu::ImageHistory;
    uint8_t guest = 0;
    auto translate = [](uint64_t, void*) -> uint64_t { return 0; };
    recorder.ResetReplayState(&guest, translate, nullptr);
    recorder.BeginFrameSlot(0);
    std::vector<gpu::ImageHistoryRecord> source;
    constexpr uint64_t now = 24576;
    auto add = [&](uint32_t slot, uint32_t width, uint32_t height, uint64_t last,
                   VkFormat fmt = VK_FORMAT_R8G8_UNORM, uint64_t va_override = 0) {
        H h{};
        h.kind = H::Color;
        h.slot = slot;
        h.frame = now - 1;
        h.last_render_frame = h.last_used_frame = last;
        h.flags = H::Rendered;
        h.gpu_va = va_override ? va_override : (0x8000000ull + slot * 0x100000ull);
        h.width = width;
        h.height = height;
        h.format = fmt;
        h.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        h.aspect = VK_IMAGE_ASPECT_COLOR_BIT;
        return ForEachImageHistoryChunk(h, [&](const H& part, size_t bytes) {
            source.push_back({part, std::vector<uint8_t>(bytes, static_cast<uint8_t>(slot))});
            return true;
        });
    };
    constexpr uint64_t kAtlasVa = 0x18000000ull;
    if (!add(1, 320, 240, 17) || !add(2, 512, 512, now - 600) || !add(3, 512, 512, now - 601) ||
        !add(4, 4096, 50, 17) || !add(5, 4096, 11264, 17, VK_FORMAT_R8_UNORM, kAtlasVa) ||
        !recorder.RestoreImageHistory(source)) return false;
    auto verify = [&](uint32_t expected) {
        uint32_t mask = 0;
        return recorder.CaptureImageHistory([](void* cookie, const H& h, const uint8_t* data, size_t bytes) {
            const size_t bpp = (h.format == VK_FORMAT_R8_UNORM) ? 1u : 2u;
            const size_t rows = h.rows ? h.rows : h.height;
            if (h.slot > 5 || h.kind != H::Color || bytes != size_t{h.width} * rows * bpp) return false;
            *static_cast<uint32_t*>(cookie) |= 1u << h.slot;
            return std::all_of(data, data + bytes, [&](uint8_t v) { return v == h.slot; });
        }, &mask) && mask == expected;
    };
    std::vector<gpu::PassBatch> passes;
    std::vector<gpu::DrawResources> resources;
    recorder.ResolveDrawTextures(&guest, passes, {}, resources, translate, nullptr);
    if (!verify((1u << 1) | (1u << 2) | (1u << 4) | (1u << 5))) return false;
    recorder.PurgeForSceneTransition(&guest, translate, nullptr);
    if (!verify((1u << 1) | (1u << 4) | (1u << 5))) return false;
    const uint64_t va = source[0].header.gpu_va;
    const std::pair<uint64_t, uint64_t> adjacent{va + source[0].data.size(), 4096};
    const std::pair<uint64_t, uint64_t> remap{va + 65536, 65536};
    const uint64_t strip_va = 0x8000000ull + 4ull * 0x100000ull;
    const std::pair<uint64_t, uint64_t> strip_unmap{strip_va, 4096};
    const std::pair<uint64_t, uint64_t> atlas_unmap{kAtlasVa, 4096};
    recorder.InvalidateTextureRanges(&adjacent, 1, true);
    recorder.InvalidateTextureRanges(&remap, 1);
    if (!verify((1u << 1) | (1u << 4) | (1u << 5))) return false;
    recorder.InvalidateTextureRanges(&remap, 1, true);
    if (!verify((1u << 4) | (1u << 5))) return false;
    recorder.InvalidateTextureRanges(&strip_unmap, 1, true);
    if (!verify(1u << 5)) return false;
    recorder.InvalidateTextureRanges(&atlas_unmap, 1, true);
    return verify(0);
}

inline int RunHistorySelfTest(bool force_sw, auto step) {
    if (force_sw) setenv("MARIACHII_VK_DEVICE", "llvmpipe", 1);
    gpu::VkContext vk;
    if (!vk.Init(false)) return 1;
    auto recorder = std::make_unique<gpu::ParallelRecorder>();
    const bool ok = CheckTextureRetry(vk) && recorder->Init(&vk) && CheckImageHistory(*recorder) &&
                    CheckGeneratedTargets(*recorder) && gpu::MipFeedbackTest::Run(*recorder) &&
                    gpu::MipFeedbackTest::RunStreamAndPriorityTest(*recorder, step);
    recorder.reset();
    vk.Shutdown();
    if (!ok) std::fprintf(stderr, "history: Vulkan image round-trip failed\n");
    return ok ? 0 : 1;
}

} // namespace mariachii::replay
