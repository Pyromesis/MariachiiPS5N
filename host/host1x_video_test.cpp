// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "gpu/tegra_swizzle.h"
#include "video/host1x_video.h"
#include "video/nx2_vdec.h"

#include <atomic>
#include <cstdio>
#include <cstring>
#include <pthread.h>
#include <utility>
#include <vector>

#define CHECK(expr)                                                                               \
    do {                                                                                          \
        if (!(expr)) {                                                                            \
            std::fprintf(stderr, "host1x_video_test FAIL line %d: %s\n", __LINE__, #expr);        \
            return 1;                                                                             \
        }                                                                                         \
    } while (0)

namespace {

using namespace mariachii::video;

void AppendThiWrite(std::vector<uint32_t>& words, uint32_t dev_method, uint32_t arg) {
    // Non-incrementing or incrementing write to THI SetMethod0 (0x10) then SetMethod1 (0x11).
    words.push_back(MakeHost1xHeader(Host1xSubmissionMode::Incrementing,
                                     static_cast<uint32_t>(Host1xThiMethod::SetMethod0), 2u));
    words.push_back(dev_method);
    words.push_back(arg);
}

void AppendIncSyncpt(std::vector<uint32_t>& words, uint32_t syncpt_id, uint32_t cond = 0u) {
    const uint32_t arg = (syncpt_id & 0xFFu) | ((cond & 0xFFu) << 8);
    words.push_back(MakeHost1xHeader(Host1xSubmissionMode::Immediate,
                                     static_cast<uint32_t>(Host1xThiMethod::IncSyncpt), arg));
}

void AppendSetClass(std::vector<uint32_t>& words, Host1xClassId cls,
                    uint32_t offset = 0u, uint32_t mask6 = 0u) {
    const uint32_t val = ((static_cast<uint32_t>(cls) & 0x3FFu) << 6) | (mask6 & 0x3Fu);
    words.push_back(MakeHost1xHeader(Host1xSubmissionMode::SetClass, offset, val));
}

std::shared_ptr<Host1xFrame> MakeGradientYuv420p(uint32_t w, uint32_t h) {
    auto f = Host1xFrame::CreateSoftwareYuv420p(w, h, /*full_range=*/false, /*colorspace=*/1);
    for (uint32_t y = 0; y < h; ++y) {
        for (uint32_t x = 0; x < w; ++x) {
            f->owned_planes[0][static_cast<size_t>(y) * w + x] =
                static_cast<uint8_t>(16u + ((x * 3u + y * 5u) % 219u));
        }
    }
    const uint32_t cw = (w + 1u) / 2u;
    const uint32_t ch = (h + 1u) / 2u;
    for (uint32_t cy = 0; cy < ch; ++cy) {
        for (uint32_t cx = 0; cx < cw; ++cx) {
            f->owned_planes[1][static_cast<size_t>(cy) * cw + cx] =
                static_cast<uint8_t>(32u + ((cx * 7u + cy * 3u) % 192u));
            f->owned_planes[2][static_cast<size_t>(cy) * cw + cx] =
                static_cast<uint8_t>(40u + ((cx * 5u + cy * 11u) % 180u));
        }
    }
    return f;
}

int TestIovaDeferredUnmapAndReclaim() {
    Host1xIovaTable tbl;

    const uint32_t iova1 = tbl.MapBuffer(101u, 0x100000ull, 0x1234ull); // rounds to 0x2000
    const uint32_t iova2 = tbl.MapBuffer(102u, 0x200000ull, 0x3000ull);
    CHECK(iova1 == Host1xIovaTable::kIovaBase);
    CHECK((iova1 & 0xFFFu) == 0u);
    CHECK(iova2 == iova1 + 0x2000u);
    CHECK(tbl.MappedCount() == 2u);
    CHECK(tbl.DeferredCount() == 0u);

    // Pinning again returns the identical IOVA and bumps pin_count to 2.
    CHECK(tbl.MapBuffer(101u, 0x100000ull, 0x1234ull) == iova1);

    // First UnmapBuffer drops pin_count 2 -> 1 (not deferred yet).
    tbl.UnmapBuffer(101u);
    CHECK(tbl.DeferredCount() == 0u);

    // Second UnmapBuffer drops pin_count 1 -> 0 (queued for deferred eviction, NEVER erased!).
    tbl.UnmapBuffer(101u);
    CHECK(tbl.MappedCount() == 2u);
    CHECK(tbl.DeferredCount() == 1u);

    // Simulate guest movie player reusing cached 32-bit pin_addr across 1000 submits after UnmapBuffer.
    for (int i = 0; i < 1000; ++i) {
        uint64_t cpu_va = 0;
        uint64_t avail = 0;
        CHECK(tbl.TranslateIova(iova1 + 0x500u, &cpu_va, &avail));
        CHECK(cpu_va == 0x100500ull);
        CHECK(avail == 0x2000ull - 0x500ull);
    }

    // Re-mapping a deferred handle removes it from deferred queue and preserves the same IOVA.
    CHECK(tbl.MapBuffer(101u, 0x100000ull, 0x1234ull) == iova1);
    CHECK(tbl.DeferredCount() == 0u);

    // FreeNvMapHandle reclaims IOVA immediately and coalesces adjacent free ranges.
    tbl.FreeNvMapHandle(101u);
    uint64_t cpu_va = 0, avail = 0;
    CHECK(!tbl.TranslateIova(iova1, &cpu_va, &avail));
    CHECK(tbl.TranslateIova(iova2 + 0x100u, &cpu_va, &avail));
    CHECK(cpu_va == 0x200100ull && avail == 0x2F00ull);

    tbl.FreeNvMapHandle(102u);
    CHECK(!tbl.TranslateIova(iova2, &cpu_va, &avail));
    CHECK(tbl.MappedCount() == 0u);

    // Coalesced range [kIovaBase, kIovaEnd) can now satisfy a 0x5000 allocation starting at kIovaBase.
    const uint32_t iova3 = tbl.MapBuffer(103u, 0x300000ull, 0x5000ull);
    CHECK(iova3 == Host1xIovaTable::kIovaBase);

    // Deferred eviction under address-space exhaustion:
    // Fill most of the 3.5 GiB space with a pinned block + deferred block, then request a block
    // that only fits once the deferred handle is evicted.
    tbl.Reset();
    constexpr uint64_t k1GiB = 0x40000000ull;
    const uint32_t big_pinned = tbl.MapBuffer(201u, 0x1000000ull, k1GiB);
    const uint32_t big_defer = tbl.MapBuffer(202u, 0x2000000ull, 2ull * k1GiB);
    CHECK(big_pinned == Host1xIovaTable::kIovaBase);
    CHECK(big_defer == Host1xIovaTable::kIovaBase + static_cast<uint32_t>(k1GiB));
    tbl.UnmapBuffer(202u);
    CHECK(tbl.DeferredCount() == 1u);

    // Only 0.5 GiB remains free; requesting 1.5 GiB must evict handle 202 (not 201!).
    const uint32_t big_reused = tbl.MapBuffer(203u, 0x3000000ull, k1GiB + (k1GiB / 2ull));
    CHECK(big_reused == big_defer);
    CHECK(tbl.DeferredCount() == 0u);
    CHECK(tbl.TranslateIova(big_pinned, &cpu_va, &avail) && cpu_va == 0x1000000ull);
    CHECK(tbl.TranslateIova(big_reused, &cpu_va, &avail) && cpu_va == 0x3000000ull);
    return 0;
}

int TestCdmaParserOpcodes() {
    struct Rec {
        std::vector<std::pair<uint32_t, uint32_t>> methods;
        std::vector<std::pair<uint32_t, uint32_t>> syncpts;
        std::vector<std::pair<uint32_t, uint32_t>> waits;
    } rec;

    Host1xCdmaParser::Sink sink{};
    sink.ctx = &rec;
    sink.on_device_method = [](uint32_t m, uint32_t a, void* ctx) {
        static_cast<Rec*>(ctx)->methods.emplace_back(m, a);
    };
    sink.on_inc_syncpt = [](uint32_t sp, uint32_t cond, void* ctx) {
        static_cast<Rec*>(ctx)->syncpts.emplace_back(sp, cond);
    };
    sink.on_wait_syncpt = [](uint32_t sp, uint32_t thresh, void* ctx) {
        static_cast<Rec*>(ctx)->waits.emplace_back(sp, thresh);
    };

    std::vector<uint32_t> stream;
    // 1. Control class: LoadSyncptPayload32 + WaitSyncpt32 via Mask mode.
    AppendSetClass(stream, Host1xClassId::Control);
    stream.push_back(MakeHost1xHeader(Host1xSubmissionMode::Mask,
                                      static_cast<uint32_t>(Host1xControlMethod::LoadSyncptPayload32),
                                      0x0005u)); // bit 0 (+0 = 0x4E) and bit 2 (+2 = 0x50)
    stream.push_back(42u);                       // payload = 42
    stream.push_back(30u);                       // wait syncpt 30

    // 2. SetClass(NvDec) with inline 6-bit mask targeting SetMethod0(0x10) and SetMethod1(0x11).
    AppendSetClass(stream, Host1xClassId::NvDec,
                   static_cast<uint32_t>(Host1xThiMethod::SetMethod0), 0x03u);
    stream.push_back(0x80u);
    stream.push_back(0x03u); // H264

    // 3. Incrementing write to SetMethod0/SetMethod1.
    AppendThiWrite(stream, 0x101u, 0x00100000u);

    // 4. NonIncrementing repeated writes to SetMethod1 (same SetMethod0 = 0x101).
    stream.push_back(MakeHost1xHeader(Host1xSubmissionMode::NonIncrementing,
                                      static_cast<uint32_t>(Host1xThiMethod::SetMethod1), 2u));
    stream.push_back(0xAAu);
    stream.push_back(0xBBu);

    // 5. Immediate IncSyncpt(30, cond=1).
    AppendIncSyncpt(stream, 30u, 1u);

    Host1xCdmaParser parser{};
    parser.ProcessWords(stream.data(), stream.size(), sink);

    CHECK(parser.CurrentClass() == Host1xClassId::NvDec);
    CHECK(rec.waits.size() == 1u);
    CHECK(rec.waits[0].first == 30u && rec.waits[0].second == 42u);
    CHECK(rec.methods.size() == 4u);
    CHECK(rec.methods[0] == std::make_pair(0x80u, 0x03u));
    CHECK(rec.methods[1] == std::make_pair(0x101u, 0x00100000u));
    CHECK(rec.methods[2] == std::make_pair(0x101u, 0xAAu));
    CHECK(rec.methods[3] == std::make_pair(0x101u, 0xBBu));
    CHECK(rec.syncpts.size() == 1u);
    CHECK(rec.syncpts[0] == std::make_pair(30u, 1u));
    return 0;
}

int TestVicSwizzleAndSyncptPipeline() {
    // Allocate a 4 MiB simulated guest fastmem arena.
    std::vector<uint8_t> fastmem(4u * 1024u * 1024u, 0xCCu);

    struct TestCtx {
        pthread_mutex_t mtx{};
        std::atomic<uint32_t> sp30{0};
        std::atomic<uint32_t> sp31{0};
        std::vector<std::pair<uint64_t, size_t>> writes;
    } tctx;
    InitPrioInheritMutex(&tctx.mtx);

    Host1xCallbacks cbs{};
    cbs.user = &tctx;
    cbs.on_inc_syncpt = [](uint32_t sp_id, uint32_t delta, void* u) {
        auto* c = static_cast<TestCtx*>(u);
        if (sp_id == 30u) c->sp30.fetch_add(delta, std::memory_order_acq_rel);
        if (sp_id == 31u) c->sp31.fetch_add(delta, std::memory_order_acq_rel);
    };
    cbs.on_guest_write = [](uint64_t dst_cpu_va, size_t bytes, void* u) {
        auto* c = static_cast<TestCtx*>(u);
        pthread_mutex_lock(&c->mtx);
        c->writes.emplace_back(dst_cpu_va, bytes);
        pthread_mutex_unlock(&c->mtx);
    };

    Host1xEngine engine;
    engine.Init(fastmem.data(), cbs);

    const uint32_t nvdec_ch = engine.OpenChannel(Host1xChannelKind::NvDec, 30u);
    const uint32_t vic_ch = engine.OpenChannel(Host1xChannelKind::Vic, 31u);
    CHECK(nvdec_ch != 0u && vic_ch != 0u && nvdec_ch != vic_ch);

    // Map guest buffers:
    //   handle 1: ConfigStruct (at cpu_va 0x010000, size 0x1000)
    //   handle 2: Pitch RGB output (at cpu_va 0x020000, size 0x40000)
    //   handle 3: Generic_16Bx2 RGB output (at cpu_va 0x080000, size 0x40000)
    //   handle 4: BGRA Pitch output (at cpu_va 0x0E0000, size 0x40000)
    //   handle 5: NV12 Generic_16Bx2 luma output (at cpu_va 0x140000, size 0x20000)
    //   handle 6: NV12 Generic_16Bx2 chroma output (at cpu_va 0x180000, size 0x20000)
    constexpr uint64_t kCfgCpuVa = 0x010000ull;
    constexpr uint64_t kPitchCpuVa = 0x020000ull;
    constexpr uint64_t kSwzCpuVa = 0x080000ull;
    constexpr uint64_t kBgraCpuVa = 0x0E0000ull;
    constexpr uint64_t kNv12YCpuVa = 0x140000ull;
    constexpr uint64_t kNv12UvCpuVa = 0x180000ull;

    const uint32_t cfg_iova = engine.MapBuffer(1u, kCfgCpuVa, 0x1000ull);
    const uint32_t pitch_iova = engine.MapBuffer(2u, kPitchCpuVa, 0x40000ull);
    const uint32_t swz_iova = engine.MapBuffer(3u, kSwzCpuVa, 0x40000ull);
    const uint32_t bgra_iova = engine.MapBuffer(4u, kBgraCpuVa, 0x40000ull);
    const uint32_t nv12_y_iova = engine.MapBuffer(5u, kNv12YCpuVa, 0x20000ull);
    const uint32_t nv12_uv_iova = engine.MapBuffer(6u, kNv12UvCpuVa, 0x20000ull);
    CHECK(cfg_iova != 0u && pitch_iova != 0u && swz_iova != 0u);
    CHECK(bgra_iova != 0u && nv12_y_iova != 0u && nv12_uv_iova != 0u);

    // Unmap swz_iova immediately (simulating nn::movie UnmapBuffer before Submit!).
    engine.UnmapBuffer(3u);

    // Test two non-trivial dimensions and two block heights (bh=2 and bh=4).
    const struct Case {
        uint32_t w;
        uint32_t h;
        uint32_t bh_log2; // 1 -> bh=2 GOBs, 2 -> bh=4 GOBs
    } cases[] = {
        {128u, 64u, 1u},
        {160u, 48u, 1u},
        {128u, 64u, 2u},
    };

    uint32_t expected_sp30 = 0u;
    uint32_t expected_sp31 = 0u;
    const uint64_t fake_luma_iova = 0x20000000ull;

    for (const auto& tc : cases) {
        const uint32_t bh_gobs = 1u << tc.bh_log2;
        auto frame_pitch = MakeGradientYuv420p(tc.w, tc.h);
        auto frame_swz = MakeGradientYuv420p(tc.w, tc.h);

        // 1) Run Pitch VIC first to obtain reference RGBA pixels.
        engine.FrameQueue().PushPresentOrder(nvdec_ch, fake_luma_iova, frame_pitch);
        {
            VicConfigStruct cfg{};
            cfg.output_surface_config = VicOutputSurfaceConfig::Pack(
                VicPixelFormat::A8B8G8R8, VicBlkKind::Pitch, 0u, tc.w, tc.h, tc.w, tc.h);
            cfg.slot_structs[0].config.q0 = 1ull; // slot_enable = 1
            std::memcpy(fastmem.data() + kCfgCpuVa, &cfg, sizeof(cfg));

            std::vector<uint32_t> cmd;
            AppendSetClass(cmd, Host1xClassId::GraphicsVic);
            AppendThiWrite(cmd, VicMethodIndex::kConfigStructOffset, cfg_iova >> 8);
            AppendThiWrite(cmd, VicMethodIndex::kSurfacesBase, static_cast<uint32_t>(fake_luma_iova >> 8));
            AppendThiWrite(cmd, VicMethodIndex::kOutputLumaOffset, pitch_iova >> 8);
            AppendThiWrite(cmd, VicMethodIndex::kExecute, 1u);
            AppendIncSyncpt(cmd, 31u);
            engine.Submit(vic_ch, cmd.data(), cmd.size());
            engine.FlushChannel(vic_ch);
            ++expected_sp31;
            CHECK(tctx.sp31.load(std::memory_order_acquire) == expected_sp31);
        }

        // 2) Run Generic_16Bx2 VIC gated by Control::WaitSyncpt32 on NVDEC syncpt 30!
        engine.FrameQueue().PushPresentOrder(nvdec_ch, fake_luma_iova, frame_swz);
        {
            VicConfigStruct cfg{};
            cfg.output_surface_config = VicOutputSurfaceConfig::Pack(
                VicPixelFormat::A8B8G8R8, VicBlkKind::Generic_16Bx2, tc.bh_log2,
                tc.w, tc.h, tc.w, tc.h);
            cfg.slot_structs[0].config.q0 = 1ull; // slot_enable = 1
            std::memcpy(fastmem.data() + kCfgCpuVa, &cfg, sizeof(cfg));

            // Clear write log before swizzled run.
            pthread_mutex_lock(&tctx.mtx);
            tctx.writes.clear();
            pthread_mutex_unlock(&tctx.mtx);

            const uint32_t wait_thresh = expected_sp30 + 1u;
            std::vector<uint32_t> vic_cmd;
            AppendSetClass(vic_cmd, Host1xClassId::Control);
            vic_cmd.push_back(MakeHost1xHeader(Host1xSubmissionMode::NonIncrementing,
                                               static_cast<uint32_t>(Host1xControlMethod::LoadSyncptPayload32), 1u));
            vic_cmd.push_back(wait_thresh);
            vic_cmd.push_back(MakeHost1xHeader(Host1xSubmissionMode::NonIncrementing,
                                               static_cast<uint32_t>(Host1xControlMethod::WaitSyncpt32), 1u));
            vic_cmd.push_back(30u);
            AppendSetClass(vic_cmd, Host1xClassId::GraphicsVic);
            AppendThiWrite(vic_cmd, VicMethodIndex::kConfigStructOffset, cfg_iova >> 8);
            AppendThiWrite(vic_cmd, VicMethodIndex::kSurfacesBase, static_cast<uint32_t>(fake_luma_iova >> 8));
            AppendThiWrite(vic_cmd, VicMethodIndex::kOutputLumaOffset, swz_iova >> 8);
            AppendThiWrite(vic_cmd, VicMethodIndex::kExecute, 1u);
            AppendIncSyncpt(vic_cmd, 31u);

            // Submit VIC first (waits for NVDEC syncpt 30), then NVDEC IncSyncpt(30).
            engine.Submit(vic_ch, vic_cmd.data(), vic_cmd.size());

            std::vector<uint32_t> nvdec_cmd;
            AppendSetClass(nvdec_cmd, Host1xClassId::NvDec);
            AppendIncSyncpt(nvdec_cmd, 30u);
            engine.Submit(nvdec_ch, nvdec_cmd.data(), nvdec_cmd.size());
            ++expected_sp30;
            ++expected_sp31;

            engine.FlushChannel(nvdec_ch);
            engine.FlushChannel(vic_ch);
            CHECK(tctx.sp30.load(std::memory_order_acquire) == expected_sp30);
            CHECK(tctx.sp31.load(std::memory_order_acquire) == expected_sp31);

            const size_t expected_swz_bytes = mariachii::gpu::BlockLinearSize(tc.w, tc.h, 4u, bh_gobs);
            pthread_mutex_lock(&tctx.mtx);
            CHECK(tctx.writes.size() == 1u);
            CHECK(tctx.writes[0].first == kSwzCpuVa);
            CHECK(tctx.writes[0].second == expected_swz_bytes);
            pthread_mutex_unlock(&tctx.mtx);

            // Deswizzle guest RAM with exact bh_gobs & maxwell_gob=true and verify 100% parity!
            std::vector<uint8_t> deswizzled(static_cast<size_t>(tc.w) * tc.h * 4u, 0u);
            mariachii::gpu::DeswizzleBlockLinear(deswizzled.data(), fastmem.data() + kSwzCpuVa,
                                                 tc.w, tc.h, 4u, bh_gobs, /*maxwell_gob=*/true);
            CHECK(std::memcmp(deswizzled.data(), fastmem.data() + kPitchCpuVa, deswizzled.size()) == 0);

            // Prove that wrong maxwell_gob=false does NOT match.
            std::vector<uint8_t> wrong_gob(deswizzled.size(), 0u);
            mariachii::gpu::DeswizzleBlockLinear(wrong_gob.data(), fastmem.data() + kSwzCpuVa,
                                                 tc.w, tc.h, 4u, bh_gobs, /*maxwell_gob=*/false);
            CHECK(std::memcmp(wrong_gob.data(), fastmem.data() + kPitchCpuVa, deswizzled.size()) != 0);

            // Prove that wrong hardcoded bh=16 does NOT match when bh_gobs=2.
            if (bh_gobs == 2u) {
                std::vector<uint8_t> wrong_bh(deswizzled.size(), 0u);
                mariachii::gpu::DeswizzleBlockLinear(wrong_bh.data(), fastmem.data() + kSwzCpuVa,
                                                     tc.w, tc.h, 4u, 16u, /*maxwell_gob=*/true);
                CHECK(std::memcmp(wrong_bh.data(), fastmem.data() + kPitchCpuVa, deswizzled.size()) != 0);
            }
        }
    }

    // 3) Verify A8R8G8B8 (BGRA) channel swap relative to A8B8G8R8 (RGBA).
    {
        constexpr uint32_t kW = 64u, kH = 32u;
        engine.FrameQueue().PushPresentOrder(nvdec_ch, fake_luma_iova, MakeGradientYuv420p(kW, kH));
        VicConfigStruct cfg{};
        cfg.output_surface_config = VicOutputSurfaceConfig::Pack(
            VicPixelFormat::A8B8G8R8, VicBlkKind::Pitch, 0u, kW, kH, kW, kH);
        cfg.slot_structs[0].config.q0 = 1ull;
        std::memcpy(fastmem.data() + kCfgCpuVa, &cfg, sizeof(cfg));
        std::vector<uint32_t> cmd;
        AppendSetClass(cmd, Host1xClassId::GraphicsVic);
        AppendThiWrite(cmd, VicMethodIndex::kConfigStructOffset, cfg_iova >> 8);
        AppendThiWrite(cmd, VicMethodIndex::kSurfacesBase, static_cast<uint32_t>(fake_luma_iova >> 8));
        AppendThiWrite(cmd, VicMethodIndex::kOutputLumaOffset, pitch_iova >> 8);
        AppendThiWrite(cmd, VicMethodIndex::kExecute, 1u);
        engine.Submit(vic_ch, cmd.data(), cmd.size());
        engine.FlushChannel(vic_ch);

        engine.FrameQueue().PushPresentOrder(nvdec_ch, fake_luma_iova, MakeGradientYuv420p(kW, kH));
        cfg.output_surface_config = VicOutputSurfaceConfig::Pack(
            VicPixelFormat::A8R8G8B8, VicBlkKind::Pitch, 0u, kW, kH, kW, kH);
        std::memcpy(fastmem.data() + kCfgCpuVa, &cfg, sizeof(cfg));
        cmd.clear();
        AppendSetClass(cmd, Host1xClassId::GraphicsVic);
        AppendThiWrite(cmd, VicMethodIndex::kConfigStructOffset, cfg_iova >> 8);
        AppendThiWrite(cmd, VicMethodIndex::kSurfacesBase, static_cast<uint32_t>(fake_luma_iova >> 8));
        AppendThiWrite(cmd, VicMethodIndex::kOutputLumaOffset, bgra_iova >> 8);
        AppendThiWrite(cmd, VicMethodIndex::kExecute, 1u);
        engine.Submit(vic_ch, cmd.data(), cmd.size());
        engine.FlushChannel(vic_ch);

        for (size_t i = 0; i < kW * kH; ++i) {
            const uint8_t* rgba = fastmem.data() + kPitchCpuVa + i * 4u;
            const uint8_t* bgra = fastmem.data() + kBgraCpuVa + i * 4u;
            CHECK(bgra[0] == rgba[2] && bgra[1] == rgba[1] && bgra[2] == rgba[0] && bgra[3] == 255u);
        }
    }

    // 4) Verify Y8__V8U8_N420 (NV12) Generic_16Bx2 with bh=2, maxwell_gob=true round-trip parity!
    {
        constexpr uint32_t kW = 128u, kH = 64u, kCw = 64u, kCh = 32u;
        auto nv12_src = MakeGradientYuv420p(kW, kH);
        engine.FrameQueue().PushPresentOrder(nvdec_ch, fake_luma_iova, nv12_src);

        VicConfigStruct cfg{};
        cfg.output_surface_config = VicOutputSurfaceConfig::Pack(
            VicPixelFormat::Y8__V8U8_N420, VicBlkKind::Generic_16Bx2, /*bh_log2=*/1u,
            kW, kH, kW, kH, kCw, kCh);
        cfg.slot_structs[0].config.q0 = 1ull;
        std::memcpy(fastmem.data() + kCfgCpuVa, &cfg, sizeof(cfg));

        std::vector<uint32_t> cmd;
        AppendSetClass(cmd, Host1xClassId::GraphicsVic);
        AppendThiWrite(cmd, VicMethodIndex::kConfigStructOffset, cfg_iova >> 8);
        AppendThiWrite(cmd, VicMethodIndex::kSurfacesBase, static_cast<uint32_t>(fake_luma_iova >> 8));
        AppendThiWrite(cmd, VicMethodIndex::kOutputLumaOffset, nv12_y_iova >> 8);
        AppendThiWrite(cmd, VicMethodIndex::kOutputChromaUOffset, nv12_uv_iova >> 8);
        AppendThiWrite(cmd, VicMethodIndex::kExecute, 1u);
        engine.Submit(vic_ch, cmd.data(), cmd.size());
        engine.FlushChannel(vic_ch);

        std::vector<uint8_t> dec_y(kW * kH, 0u);
        mariachii::gpu::DeswizzleBlockLinear(dec_y.data(), fastmem.data() + kNv12YCpuVa,
                                             kW, kH, 1u, /*bh=*/2u, /*maxwell_gob=*/true);
        CHECK(std::memcmp(dec_y.data(), nv12_src->owned_planes[0].data(), dec_y.size()) == 0);

        std::vector<uint8_t> dec_uv(kCw * kCh * 2u, 0u);
        mariachii::gpu::DeswizzleBlockLinear(dec_uv.data(), fastmem.data() + kNv12UvCpuVa,
                                             kCw, kCh, 2u, /*bh=*/2u, /*maxwell_gob=*/true);
        for (size_t i = 0; i < kCw * kCh; ++i) {
            CHECK(dec_uv[i * 2u + 0u] == nv12_src->owned_planes[1][i]);
            CHECK(dec_uv[i * 2u + 1u] == nv12_src->owned_planes[2][i]);
        }
    }

    CHECK(engine.VicFramesWritten() == 9u);
    engine.CloseChannel(vic_ch);
    engine.CloseChannel(nvdec_ch);
    engine.Shutdown();
    pthread_mutex_destroy(&tctx.mtx);
    return 0;
}

int TestDecodedPlanes() {
    std::vector<uint8_t> ram(65536);
    Host1xIovaTable table;
    VideoSurfaces frames;
    NvdecUnit nv;
    const uint32_t base = table.MapBuffer(1, 0, ram.size());
    const Host1xIovaTable::Access memory{table, ram.data(), table.Epoch()};
    auto set = [&](uint32_t m, uint32_t v) { return nv.Write(m, v, memory, 9, frames); };
    auto store = [&](unsigned i, uint32_t word) {
        std::memcpy(ram.data()+i, &word, sizeof(word));
    };
    auto uniform = [&](unsigned dst, uint8_t y, uint8_t u, uint8_t v) {
        const auto frame = frames.Lookup(dst, memory.Identity(dst));
        if (!frame || frame->width != 16 || frame->height != 16) return false;
        const uint8_t expected[]{y,u,v};
        for (unsigned i = 0; i < 3; ++i)
            for (int j = 0; j < (i ? 64 : 256); ++j)
                if (frame->owned_planes[i][j] != expected[i]) return false;
        return true;
    };
    CHECK(set(0x80, 3));
    CHECK(set(0x101, base >> 8));
    CHECK(set(0x102, (base+4096) >> 8));
    CHECK(set(0x10d, (base+8192) >> 8));
    store(0x60, 1); store(0x64, 1); store(0x68, 1);
    store(0xb0, 0x9002); store(0xb4, 1u << 2);
    // A single 16x16 IDR slice with PPS 3, no parameter NALs and one PCM block.
    H264BitWriter slice;
    slice.WriteU(0x65, 8);
    slice.WriteUe(0); slice.WriteUe(2); slice.WriteUe(3);
    slice.WriteU(0,4); slice.WriteUe(0); slice.WriteU(0,2); slice.WriteSe(0);
    slice.WriteUe(25); slice.Flush();
    for (int i = 0; i < 384; ++i) slice.WriteU(i < 256 ? 87 : i < 320 ? 54 : 201, 8);
    slice.End();
    store(0x48, uint32_t(slice.Bytes().size()));
    std::memcpy(&ram[4096], slice.Bytes().data(), slice.Bytes().size());
    CHECK(set(0xc0, 1));
    CHECK(uniform(base+8192, 87, 54, 201));
    store(0x48, 65536);
    CHECK(!set(0xc0, 1));
    CHECK(!set(0x200, 0));
    frames.Release(9);
    CHECK(!frames.Lookup(base+8192, memory.Identity(base+8192)));

    // Lossless VP9 tile payloads for two synthetic 16x16 YUV frames.
    // Neither buffer contains a VP9 uncompressed or compressed frame header.
    constexpr uint8_t tile[]{0x57,0xab,0xff,0xff,0xfc,0xbf,0x20,0x37,0xff,0xff,
                             0xff,0xf5,0xde,0xc4,0x1f,0xff,0xcb,0x66,0x30,0x00};
    std::fill(ram.begin(), ram.end(), 0);
    CHECK(set(0x80, 9)); CHECK(set(0x170, (base+16384) >> 8));
    CHECK(set(0x10f, (base+8192) >> 8));
    store(0x60, 16u | (16u<<16)); store(0x68, 1);
    store(0x30, sizeof(tile));
    ram[0x76] = 1;
    std::memcpy(&ram[4096], tile, sizeof(tile));
    CHECK(set(0xc0, 1));
    CHECK(uniform(base+8192, 160, 70, 123));
    store(0x68, 0x12); store(0x30, 2);
    ram[0x78] = 1;
    ram[4096] = 0x42; ram[4097] = 0x40;
    for (unsigned i = 0; i < 3; ++i) CHECK(set(0x10c+i, (base+8192) >> 8));
    CHECK(set(0x10f, (base+12288) >> 8));
    CHECK(set(0xc0, 1));
    CHECK(uniform(base+12288, 160, 70, 123));
    ram[0x77] = 6; ram[0x72] = 1;
    CHECK(!set(0xc0, 1));
    table.FreeNvMapHandle(1);
    CHECK(table.MapBuffer(2, 0, ram.size()) == base);
    CHECK(!memory.Identity(base+8192));
    const Host1xIovaTable::Access fresh{table, ram.data(), table.Epoch()};
    CHECK(!frames.Lookup(base+8192, fresh.Identity(base+8192)));
    return 0;
}

int TestTransactionBoundaries() {
    Host1xIovaTable table;
    std::vector<uint8_t> ram(4096, 0x5a);
    const uint32_t base = table.MapBuffer(7, 0, ram.size()-1);
    const Host1xIovaTable::Access old{table, ram.data(), table.Epoch()};
    const uint8_t src[]{1,2};
    Host1xIovaTable::Plane p[]{{base,src},{base+4094,src}};
    uint64_t addrs[2]{};
    CHECK(!old.Write(p, addrs) && ram.front() == 0x5a);
    p[1].address = base + 1;
    CHECK(!old.Write(p, addrs) && ram.front() == 0x5a);
    p[1].address = base + 8;
    table.FreeNvMapHandle(7);
    CHECK(table.MapBuffer(8,0,4096) == base);
    CHECK(!old.Write(p, addrs) && ram.front() == 0x5a);

    Host1xCdmaParser parser;
    Host1xCdmaParser::Sink sink{};
    const uint32_t incomplete[]{MakeHost1xHeader(Host1xSubmissionMode::Incrementing, 4, 2), 4};
    CHECK(!parser.ProcessWords(incomplete, 2, sink));
    uint32_t loop[]{MakeHost1xHeader(Host1xSubmissionMode::Gather, 0, 2), base};
    sink.ctx = loop;
    sink.gather = [](uint32_t, void* dst, size_t n, void* opaque) {
        if (n != 8) return false;
        std::memcpy(dst, opaque, n);
        return true;
    };
    CHECK(!parser.ProcessWords(loop, 2, sink));
    Host1xEngine e;
    e.Init(ram.data(), {});
    const auto ch = e.OpenChannel(Host1xChannelKind::Vic, 18);
    CHECK(ch != 0);
    std::vector<uint32_t> wait;
    AppendSetClass(wait, Host1xClassId::Control);
    wait.push_back(MakeHost1xHeader(Host1xSubmissionMode::Incrementing, 0x4e, 1));
    wait.push_back(15);
    wait.push_back(MakeHost1xHeader(Host1xSubmissionMode::Incrementing, 0x50, 1));
    wait.push_back(9);
    CHECK(e.Submit(ch, wait.data(), wait.size()));
    e.CloseChannel(ch);
    e.Shutdown();
    return 0;
}


int TestBitWriters() {
    // Verify H264 Exp-Golomb coding:
    // ue(0)=1, ue(1)=010, ue(2)=011, se(-1)=011, se(1)=010 -> bits: 1 010 011 011 010 + end(1) = 10100110 11010100
    H264BitWriter h;
    h.WriteUe(0u);
    h.WriteUe(1u);
    h.WriteUe(2u);
    h.WriteSe(-1);
    h.WriteSe(1);
    h.End();
    CHECK(h.Bytes().size() == 2u);
    CHECK(h.Bytes()[0] == 0xA6u);
    CHECK(h.Bytes()[1] == 0xD4u);

    // 64-bit Exp-Golomb boundary: ue(0xFFFFFFFF) = 32 zero bits + 1 + 32 zero bits (65 bits) + RBSP stop bit.
    H264BitWriter h64;
    h64.WriteUe(0xFFFFFFFFu);
    h64.End();
    CHECK(h64.Bytes().size() == 9u);
    CHECK(h64.Bytes()[0] == 0u && h64.Bytes()[1] == 0u && h64.Bytes()[2] == 0u && h64.Bytes()[3] == 0u);
    CHECK(h64.Bytes()[4] == 0x80u);
    CHECK(h64.Bytes()[5] == 0u && h64.Bytes()[6] == 0u && h64.Bytes()[7] == 0u);
    CHECK(h64.Bytes()[8] == 0x40u);

    VpxBitStreamWriter v;
    v.WriteU(0x2u, 2u);
    v.WriteU(0x0u, 2u);
    v.WriteBit(true);
    v.WriteBit(false);
    v.WriteBit(true);
    v.WriteBit(true);
    v.Flush();
    CHECK(v.Bytes().size() == 1u);
    CHECK(v.Bytes()[0] == 0x8Bu);

    VpxRangeEncoder r;
    r.Write(0x55, 8);
    r.Write(true, 200);
    r.Write(false, 50);
    r.End();
    CHECK(!r.Bytes().empty());
    return 0;
}

int TestNx2VdecPostStopFence() {
    std::atomic<uint32_t> cb_state[2]{};
    Nx2VideoEngine eng;
    eng.Init(
        nullptr, nullptr,
        [](uint32_t sp, bool, void* u) {
            auto* arr = static_cast<std::atomic<uint32_t>*>(u);
            arr[0].store(sp, std::memory_order_release);
            arr[1].fetch_add(1u, std::memory_order_acq_rel);
        },
        cb_state);
    eng.Configure("video/avc", 640u, 360u, 10u);
    eng.Start();
    const uint32_t r1 = eng.RegisterOrReleaseBuffer(100u, /*is_release=*/false, 1u);
    CHECK(r1 == 11u);
    eng.Stop();
    CHECK(eng.CompletedSyncpt() == 11u);

    // Release after Stop must complete its fence immediately without waiting on decode worker
    // and must never double-increment syncpt_cur_ if drained later.
    const uint32_t r2 = eng.RegisterOrReleaseBuffer(100u, /*is_release=*/true, 2u);
    CHECK(r2 == 12u);
    CHECK(eng.CompletedSyncpt() == 12u);
    CHECK(cb_state[0].load(std::memory_order_acquire) == 12u);
    CHECK(cb_state[1].load(std::memory_order_acquire) >= 2u);
    eng.Finalize();
    CHECK(eng.CompletedSyncpt() == 12u);

    // Fix 11N: live Configure must preserve registered images & syncpt without tearing down session
    {
        Nx2VideoEngine eng2;
        eng2.Init(nullptr, nullptr, nullptr, nullptr);
        eng2.Configure("video/avc", 640u, 360u, 20u);
        eng2.Start();
        const uint32_t s1 = eng2.RegisterOrReleaseBuffer(200u, /*is_release=*/false, 1u);
        CHECK(s1 == 21u);
        eng2.Configure("video/avc", 1280u, 720u, 21u);
        const uint32_t s2 = eng2.RegisterOrReleaseBuffer(201u, /*is_release=*/false, 1u);
        CHECK(s2 == 22u);
        eng2.Stop();
        CHECK(eng2.CompletedSyncpt() == 22u);
        eng2.Finalize();
    }
    return 0;
}

} // namespace

int main() {
    if (TestIovaDeferredUnmapAndReclaim() != 0) return 1;
    if (TestCdmaParserOpcodes() != 0) return 1;
    if (TestVicSwizzleAndSyncptPipeline() != 0) return 1;
    if (TestDecodedPlanes() != 0) return 1;
    if (TestTransactionBoundaries() != 0) return 1;
    if (TestBitWriters() != 0) return 1;
    if (TestNx2VdecPostStopFence() != 0) return 1;
    std::printf("host1x_video_test: ALL PASS\n");
    return 0;
}
