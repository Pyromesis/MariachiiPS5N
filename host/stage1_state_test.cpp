// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "gpu/geometry_plan.h"
#include "gpu/parallel_recorder.h"
#include "gpu/parallel_recorder_resolve_internal.h"
#include "gpu/mme64.h"
#include "gpu/stage1_front.h"
#include "gpu/tegra_regs.h"
#include "state/gpu_state.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

// The isolated test links Stage 1 against a CPU bump buffer.
namespace mariachii::gpu {
bool DeviceBumpBuffer::EnsureSparseRangeCommitted(size_t, size_t) { return true; }
void DeviceBumpBuffer::LogOverflow(size_t, size_t, size_t, bool) const {}
void DeviceBumpBuffer::Shutdown() {}
struct Stage1MacroTest {
    static constexpr uint32_t kSlot = 7;
    static constexpr uint64_t kArgs = 0x900000;
    static void Indirect(Stage1FrontEnd& f, const uint32_t* p, size_t n) {
        if (!f.mme_dirty_ && f.ExecuteIndirectMacro(kSlot, p, n, kArgs)) return;
        f.ExecuteMacroSlow(0xe00 + kSlot * 2, p, n, 0, 0, false, kArgs, true);
    }
    static uint32_t BindKind(const Stage1FrontEnd& f) { return f.mme_packed_bind_[kSlot]; }
    static uint32_t Data(Stage1FrontEnd& f) { return f.mme64_.DataRam()[0]; }
    static uint64_t Bound(const Stage1FrontEnd& f, unsigned st, unsigned bank) {
        return f.bound_cbuf_va_[st][bank];
    }
    static void IndirectConstants(Stage1FrontEnd& f, bool replace) {
        f.regs_[0x8e0] = 4096;
        f.regs_[0x8e1] = 0;
        f.regs_[0x8e2] = 0x400000;
        f.regs_[0x8e3] = 0x180;
        f.hle_dp_skip_cached_ = replace;
    }
    static bool Verified(const Stage1FrontEnd& f) { return f.mme_indirect_plan_[kSlot].valid; }
    static uint32_t Reg(const Stage1FrontEnd& f, uint32_t m) { return f.regs_[m]; }
};
struct Stage1VbTest {
    static void ClearDirty(Stage1FrontEnd& f) { f.jit_ctx_.state_dirty_mask = 0u; }
    static bool AddressDirty(const Stage1FrontEnd& f) {
        return (f.jit_ctx_.state_dirty_mask & f.kDirtyVbAddr) != 0;
    }
    static bool LayoutDirty(const Stage1FrontEnd& f) {
        return (f.jit_ctx_.state_dirty_mask & f.kDirtyVtxLayout) != 0;
    }
    static bool May(const Stage1FrontEnd& f, uint64_t g) { return f.MayUnregVbOverlap(g, g + 1); }
    static void Write(Stage1FrontEnd& f, uint64_t g) { f.PreSnapshotOverlappingVbRanges(g, 4); }
    static void Mark(Stage1FrontEnd& f, uint64_t g, uint64_t len, uint32_t stream = 0) {
        f.MarkUnregVb(stream, g, len);
    }
    static uint64_t Pages(const Stage1FrontEnd& f, uint32_t stream) { return f.vb_unreg_last_[stream]; }
    static uint32_t Registered(const Stage1FrontEnd& f) { return f.vb_ranges_registered_up_to_; }
};
struct Stage1SemaphoreTest {
    static void SetProducer(Stage1FrontEnd& f, uint8_t bits) { f.channels_[f.cur_channel_].producer_mask = bits; }
    static void ForceEpoch(Stage1FrontEnd& f, uint16_t epoch) { f.sem_producer_epoch_ = epoch; }
    static uint16_t Epoch(Stage1FrontEnd& f) { return f.sem_producer_epoch_; }
    static bool Match(Stage1FrontEnd& f, uint64_t address, uint8_t expected, bool wide) {
        uint8_t mask = 0xff;
        return f.AcquireMet(address, 1, 17u, &mask, nullptr, wide) && mask == expected;
    }
};
} // namespace mariachii::gpu

namespace {
using namespace mariachii::gpu;
using namespace mariachii::state;

void Check(bool ok, int line, const char* expr) {
    if (ok) return;
    std::fprintf(stderr, "stage1 state check failed at line %d: %s\n", line, expr);
    std::exit(1);
}
#define CHECK(expr) Check((expr), __LINE__, #expr)

constexpr uint32_t Packet(uint32_t method, uint32_t count, uint32_t mode = 1) {
    return (mode << 29) | (count << 16) | method;
}

constexpr uint32_t kBase = 0x20000000u;
constexpr uint32_t kCounter = kBase + 0x100u;
constexpr uint32_t kQmd = kBase + 0x4000u;
constexpr int32_t kChannel = 17;
constexpr Identity kIdentity{7, 3, 5};

void CheckStorageHistory(const std::string& file) {
    using H = GpuSsboSnapshotHeader;
    using Records = std::vector<GpuSsboRecord>;
    const GpuSsboShadowWord prior[]{{0, 17}, {3, 29}};
    Records input{
        {{kBase, 16, H::HasCpuShadow}, std::vector<uint8_t>(16, 42)},
        {{kBase, sizeof(prior), H::CpuShadow}, std::vector<uint8_t>(sizeof(prior))},
        {{kBase + 16, 4, H::CpuNoAccess}, std::vector<uint8_t>(4, 5)},
    };
    std::memcpy(input[1].data.data(), prior, sizeof(prior));
    GpuStreamHooks hooks{};
    hooks.capture_ssbos = [](void* user, GpuSsboSink sink, void* dst, uint64_t) {
        for (const auto& r : *static_cast<Records*>(user))
            if (!sink(dst, r.header, r.data.data(), r.data.size())) return false;
        return true;
    };
    hooks.restore_ssbos = [](void* user, GpuSsboHeaderSource next, GpuSsboBytesReader read,
                             void* src, uint32_t* count, uint64_t* bytes) {
        auto& records = *static_cast<Records*>(user);
        *count = 0;
        *bytes = 0;
        for (;;) {
            H h{};
            bool more = false;
            if (!next(src, &more, &h)) return false;
            if (!more) return true;
            records.push_back({h, std::vector<uint8_t>(h.size)});
            if (!read(src, records.back().data.data(), h.size)) return false;
            ++*count;
            *bytes += h.size;
        }
    };
    auto save = [&](bool streamed) {
        auto snap = std::make_unique<GpuCheckpointSnapshot>();
        snap->has_recorder = true;
        hooks.user = &input;
        if (!streamed) snap->gpu_ssbos = input;
        Archive out;
        CHECK(out.Create(file, kIdentity, Preview{12345, 6789, {1, 2, 3}}));
        const bool ok = GpuState::Transfer(out, *snap, nullptr, streamed ? &hooks : nullptr);
        const bool committed = out.Finish();
        CHECK(committed == ok);
        return committed;
    };
    auto load = [&](bool streamed) {
        auto snap = std::make_unique<GpuCheckpointSnapshot>();
        Archive in;
        Preview preview{};
        Records output;
        hooks.user = &output;
        CHECK(in.Open(file, kIdentity, preview));
        CHECK(GpuState::Transfer(in, *snap, nullptr, streamed ? &hooks : nullptr));
        CHECK(in.Finish() && snap->has_recorder);
        if (!streamed) output = std::move(snap->gpu_ssbos);
        CHECK(output.size() == input.size());
        for (size_t i = 0; i < output.size(); ++i) {
            CHECK(!std::memcmp(&output[i].header, &input[i].header, sizeof(H)));
            CHECK(output[i].data == input[i].data);
        }
    };
    for (bool streamed : {false, true}) {
        CHECK(save(streamed));
        load(false);
        load(true);
    }
    // A producer ending after the owner must not replace a valid archive.
    const auto good = input;
    input.resize(1);
    CHECK(!save(false));
    CHECK(!save(true));
    input = good;
    load(false);
    load(true);
}

struct Fixture {
    std::vector<uint8_t> guest = std::vector<uint8_t>(4u << 20);
    std::vector<uint32_t> signals;
    DeviceBumpBuffer ubo;
    std::unique_ptr<Stage1FrontEnd> front = std::make_unique<Stage1FrontEnd>();

    Fixture() {
        front->Init(&ubo, 256);
        front->SetGpuVaMapper([](uint64_t addr, void* user) -> uint8_t* {
            auto& bytes = static_cast<Fixture*>(user)->guest;
            return addr >= kBase && addr - kBase < bytes.size() ? bytes.data() + (addr - kBase) : nullptr;
        }, this);
        front->SetSemaphoreCallback([](uint64_t addr, uint32_t value, bool, ReleasePoint, void* user) {
            if (addr == kCounter) static_cast<Fixture*>(user)->signals.push_back(value);
        }, this);
        // Both processes have the same guest memory. Only the scheduler knows
        // which descriptors are outstanding and how many dependencies remain.
        std::array<uint32_t, 64> words{};
        words[4] = 1u << 14;
        words[18] = 0x30;
        words[24] = kCounter;
        words[25] = (1u << 23) | (1u << 30);
        words[26] = 42;
        std::memcpy(guest.data() + (kQmd - kBase), words.data(), sizeof(words));
    }

    void Begin() {
        front->BeginFrame(0);
        front->SelectChannel(kChannel);
        const uint32_t bind[] = {Packet(0, 1), 0xC7C0u};
        front->ProcessPushbuffer(bind, std::size(bind));
    }

    void Signal(uint32_t action) {
        const uint32_t pb[] = {Packet(0xad, 1), kQmd >> 8, Packet(0xb0, action, 4)};
        front->ProcessPushbuffer(pb, std::size(pb));
    }

    void Report(uint32_t address, uint32_t value, uint32_t op = 1u) {
        const uint32_t pb[] = {Packet(0x17, 4), address, 0, value, 0,
                               Packet(0x1b, 1), op | (1u << 20)};
        front->ProcessPushbuffer(pb, std::size(pb));
    }

    bool ReplayRoundTrip(MframeStage1Snapshot& snapshot) {
        MframeData empty;
        MframeCaptureInput input{};
        input.fastmem_base = guest.data();
        input.passes = &empty.passes;
        input.draws = &empty.draws;
        input.draw_res = &empty.draw_res;
        input.translate_span = [](uint64_t, uint64_t*, void*) -> uint64_t { return 0; };
        input.frame_num = 0x100000001ull;
        MframeStream stream;
        CHECK(stream.Begin(input));
        CHECK(stream.SaveCore(input));
        MframeStage1Data data;
        data.snapshot = snapshot;
        if (!stream.SaveStage1(data)) return false;
        CHECK(stream.Finish());
        std::vector<uint8_t> wire;
        for (const auto& chunk : stream.TakeChunks())
            wire.insert(wire.end(), chunk.begin(), chunk.end());
        MframeData decoded;
        CHECK(LoadMframeFromBuffer(wire.data(), wire.size(), &decoded));
        CHECK(decoded.hdr.frame_num == input.frame_num);
        snapshot = std::move(decoded.stage1.snapshot);
        return true;
    }

    void Schedule() {
        Begin();
        Signal(3);
        front->EndFrame();
        CHECK(signals.empty());
    }

    void Release(const char* mode) {
        front->BeginFrame(1);
        front->SelectChannel(kChannel);
        Signal(7);
        front->EndFrame();
        std::fprintf(stderr, "%s: %zu releases, value %u\n", mode, signals.size(),
                     signals.empty() ? 0 : signals.front());
        CHECK(signals == std::vector<uint32_t>{42});
        front->BeginFrame(2);
        front->SelectChannel(kChannel);
        Signal(7);
        front->EndFrame();
        CHECK(signals == std::vector<uint32_t>{42});
    }

    void Save(const std::string& file) {
        auto snap = std::make_unique<GpuCheckpointSnapshot>();
        snap->has_stage1 = true;
        front->CaptureStateSnapshot(snap->stage1);
        CHECK(snap->stage1.channels.at(snap->stage1.cur_channel).id == kChannel);
        Archive out;
        CHECK(out.Create(file, kIdentity, Preview{12345, 6789, {1, 2, 3}}));
        CHECK(GpuState::Transfer(out, *snap));
        CHECK(out.Finish());
    }

    void Load(const std::string& file) {
        auto snap = std::make_unique<GpuCheckpointSnapshot>();
        Archive in;
        Preview preview{};
        CHECK(in.Open(file, kIdentity, preview));
        CHECK(GpuState::Transfer(in, *snap));
        CHECK(in.Finish());
        CHECK(snap->has_stage1);
        CHECK(snap->stage1.channels.at(snap->stage1.cur_channel).id == kChannel);
        CHECK(front->RestoreStateSnapshot(snap->stage1));
        CHECK(signals.empty());
    }

    void BuildChain(uint32_t count) {
        for (uint32_t i = 0; i < count; ++i) {
            std::array<uint32_t, 64> words{};
            if (!i) words[4] = 1u << 14;
            words[18] = 0x30;
            if (i + 1 != count) {
                words[15] = (kQmd >> 8) + i + 1;
                words[16] = 1u | (3u << 1);
            } else {
                words[24] = kCounter;
                words[25] = (1u << 23) | (1u << 30);
                words[26] = 42;
            }
            std::memcpy(guest.data() + (kQmd - kBase) + i * sizeof(words), words.data(), sizeof(words));
        }
    }

    bool CheckChain(uint32_t count, const std::string& file) {
        BuildChain(count);
        Schedule();
        Save(file);
        Fixture restored;
        restored.BuildChain(count);
        restored.Load(file);
        for (Fixture* f : {this, &restored}) {
            f->front->BeginFrame(1);
            f->front->SelectChannel(kChannel);
            f->Signal(7);
            f->front->EndFrame();
        }
        std::fprintf(stderr, "chain %u: uninterrupted releases=%zu restored releases=%zu\n",
                     count, signals.size(), restored.signals.size());
        return signals == std::vector<uint32_t>{42} && restored.signals == signals;
    }

    void CheckScheduler() {
        Schedule();
        MframeStage1Snapshot snapshot;
        front->CaptureStateSnapshot(snapshot);
        CHECK(ReplayRoundTrip(snapshot));
        CHECK(snapshot.qmd_entries.size() == 1);
        CHECK(snapshot.qmd_entries[0].deps == 1);
        CHECK(snapshot.qmd_entries[0].scheduled && snapshot.qmd_entries[0].waited_on_dep);
        // A capture can already be armed when a fresh renderer loads a state.
        // Its first raw pushbuffer must replay against the restored parser.
        {
            Fixture armed;
            armed.front->SetRawPushbufCapture(true);
            armed.front->BeginFrame(0); // No channel bind packet before restoration.
            CHECK(armed.front->CapturedStage1().pushbufs.empty());
            CHECK(armed.front->CapturedStage1().snapshot.qmd_entries.empty());
            CHECK(armed.front->RestoreStateSnapshot(snapshot));
            const auto& entry = armed.front->CapturedStage1();
            CHECK(entry.pushbufs.empty() && entry.snapshot.qmd_entries.size() == 1);
            CHECK(entry.snapshot.channels.size() == snapshot.channels.size());
            CHECK(entry.snapshot.qmd_entries[0].deps == 1);
            armed.front->EndFrame();
        }
        Fixture replay;
        CHECK(replay.front->RestoreStateSnapshot(snapshot));
        replay.Release("after frame replay");

        // Reject malformed jobs before they can replace a waiting one.
        snapshot.qmd_entries.push_back(snapshot.qmd_entries.front());
        CHECK(!front->RestoreStateSnapshot(snapshot));
        CHECK(!ReplayRoundTrip(snapshot));
        snapshot.qmd_entries.pop_back();
        snapshot.qmd_entries[0].loaded = 2;
        CHECK(!front->RestoreStateSnapshot(snapshot));
        Release("after rejected restore");

        // The extra decrement after completion belongs to the next schedule.
        front->CaptureStateSnapshot(snapshot);
        CHECK(ReplayRoundTrip(snapshot));
        CHECK(snapshot.qmd_entries.size() == 1);
        CHECK(snapshot.qmd_entries[0].completed && snapshot.qmd_entries[0].deferred == -1);
        Fixture reused;
        CHECK(reused.front->RestoreStateSnapshot(snapshot));
        reused.front->BeginFrame(0);
        reused.front->SelectChannel(kChannel);
        reused.Signal(3);
        reused.front->EndFrame();
        CHECK(reused.signals == std::vector<uint32_t>{42});
    }

    void CheckProducerEpochs() {
        Begin();
        using Probe = Stage1SemaphoreTest;
        const auto address = kCounter + 0x1000u;
        front->SetSemFirstPageCallback([](uint64_t a, void*) { return a == kCounter; }, nullptr);
        auto check = [&](uint8_t expected) {
            for (const auto target : {address, kCounter})
                for (bool wide : {false, true})
                    CHECK(Probe::Match(*front, target, expected, wide));
        };
        Probe::ForceEpoch(*front, 1);
        Probe::SetProducer(*front, kProdDmaReadback);
        front->SignalExternalSemaphore(address, 17);
        check(kProdDmaReadback);
        front->EndFrame();
        Begin();
        check(kProdNone);
        Probe::ForceEpoch(*front, UINT16_MAX);
        front->EndFrame();
        Begin();
        CHECK(Probe::Epoch(*front) == 1);
        check(kProdNone); // old epoch one must not become current on wrap
        Probe::SetProducer(*front, kProdGpuSsboWrite);
        front->SignalExternalSemaphore(address, 17);
        check(kProdGpuSsboWrite);
        front->EndFrame();
        MframeStage1Snapshot snapshot;
        front->CaptureStateSnapshot(snapshot);
        Probe::ForceEpoch(*front, UINT16_MAX);
        CHECK(front->RestoreStateSnapshot(snapshot));
        CHECK(Probe::Epoch(*front) == 1);
        check(kProdNone);
    }

    void CheckSurfaceRings() {
        Begin();
        auto state = std::make_unique<GpuCheckpointSnapshot>();
        state->has_stage1 = true;
        auto& s = state->stage1;
        front->CaptureStateSnapshot(s);
        for (unsigned i = 0; i < 64; ++i) {
            const uint64_t va = kBase + i * 4096u;
            s.msaa_surfaces.push_back({va, 1, 1, {}});
            s.recent_rts.push_back({va, va + 4096u});
        }
        s.msaa_surfaces[7] = {}; // Empty slots still determine eviction order.
        CHECK(ValidateGpuCheckpointSnapshot(*state));
        CHECK(ReplayRoundTrip(s));
        CHECK(front->RestoreStateSnapshot(s));
        auto rejected = [&]() {
            CHECK(!ValidateGpuCheckpointSnapshot(*state));
            CHECK(!ReplayRoundTrip(s));
            CHECK(!front->RestoreStateSnapshot(s));
        };
        s.msaa_surfaces.push_back({kBase + 64u * 4096u, 1, 1, {}});
        rejected();
        s.msaa_surfaces.pop_back();
        s.recent_rts.push_back({kBase + 64u * 4096u, kBase + 65u * 4096u});
        rejected();
        s.recent_rts.pop_back();
        s.recent_rts[3] = s.recent_rts[2];
        rejected();
        front->CaptureStateSnapshot(s);
        CHECK(s.msaa_surfaces.size() == 64 && s.msaa_surfaces[7].va == 0);
        CHECK(s.recent_rts.size() == 64 && s.recent_rts[3].va == kBase + 3u * 4096u);
    }

    void Churn(const std::string& file) {
        Begin();
        Report(kCounter, 17);
        unsigned count = 1;
        bool all_valid = true;
        for (unsigned limit : {4096u, 4097u, 10001u, 16384u, 16385u, 49153u, 49154u, 65536u}) {
            while (count < limit) {
                ++count;
                Report(kBase + 0x100000u + 16u * count, count);
            }
            auto snap = std::make_unique<GpuCheckpointSnapshot>();
            snap->has_stage1 = true;
            front->CaptureStateSnapshot(snap->stage1);
            const bool valid = ValidateGpuCheckpointSnapshot(*snap);
            const bool replay = ReplayRoundTrip(snap->stage1);
            const size_t retained = snap->stage1.sem_entries.size();
            std::fprintf(stderr, "count=%u retained=%zu save=%d replay=%d\n", count, retained,
                         int(valid), int(replay));
            all_valid &= valid && replay && retained == count;
            if (valid && replay && retained == count) {
                Fixture restored;
                CHECK(restored.front->RestoreStateSnapshot(snap->stage1));
                restored.Save(file);
                restored.Load(file);
                MframeStage1Snapshot check;
                restored.front->CaptureStateSnapshot(check);
                CHECK(check.sem_entries.size() == count);
                for (const auto& entry : check.sem_entries) {
                    CHECK(entry.flags == 1);
                    if (entry.addr == kCounter) CHECK(entry.value == 17);
                    else CHECK(entry.value >= 2 && entry.value <= count &&
                               entry.addr == kBase + 0x100000u + 16u * entry.value);
                }
                restored.front->BeginFrame(1);
                restored.front->SelectChannel(kChannel);
                restored.Report(kCounter, 1u, 6u | (5u << 27) | (1u << 31));
                restored.front->EndFrame();
                CHECK(restored.signals == std::vector<uint32_t>{18});
            }
        }
        // Exceed the format limit without evicting live releases or replacing
        // the last valid checkpoint. The next frame still needs the old value.
        CHECK(count == MframeStage1Snapshot::kMaxSemEntries);
        Report(kBase + 0x100000u + 16u * (count + 1), count + 1);
        auto unsupported = std::make_unique<GpuCheckpointSnapshot>();
        unsupported->has_stage1 = true;
        front->CaptureStateSnapshot(unsupported->stage1);
        CHECK(unsupported->stage1.sem_entries.size() == count + 1);
        CHECK(!ValidateGpuCheckpointSnapshot(*unsupported));
        CHECK(!front->RestoreStateSnapshot(unsupported->stage1));
        CHECK(!ReplayRoundTrip(unsupported->stage1));
        {
            Archive rejected;
            CHECK(rejected.Create(file, kIdentity, Preview{12346, 6790, {1}}));
            CHECK(!GpuState::Transfer(rejected, *unsupported));
            CHECK(!rejected.Finish());
        }
        Fixture prior;
        prior.Load(file);
        MframeStage1Snapshot preserved;
        prior.front->CaptureStateSnapshot(preserved);
        CHECK(preserved.sem_entries.size() == count);
        front->EndFrame();
        front->BeginFrame(1);
        front->SelectChannel(kChannel);
        // The callback retained every release. Guest memory is still stale.
        CHECK(guest[kCounter - kBase] == 0);
        Report(kCounter, 1u, 6u | (5u << 27) | (1u << 31));
        front->EndFrame();
        CHECK((signals == std::vector<uint32_t>{17, 18}));
        std::fprintf(stderr, "deferred ADD after churn: %u\n", signals.back());
        CHECK(all_valid);
    }
};

void CheckZetaFormatStencil() {
    CHECK(!tegra::ZetaFormatHasStencil(0x0Au));
    CHECK(!tegra::ZetaFormatHasStencil(0x13u));
    CHECK(!tegra::ZetaFormatHasStencil(0x15u));
    CHECK(!tegra::ZetaFormatHasStencil(0x18u));
    CHECK(!tegra::ZetaFormatHasStencil(0x1Eu));
    CHECK(tegra::ZetaFormatHasStencil(0x00u));
    CHECK(tegra::ZetaFormatHasStencil(0x14u));
    CHECK(tegra::ZetaFormatHasStencil(0x16u));
    CHECK(tegra::ZetaFormatHasStencil(0x17u));
    CHECK(tegra::ZetaFormatHasStencil(0x19u));
    CHECK(tegra::ZetaFormatHasStencil(0x1Du));
    CHECK(tegra::ZetaFormatHasStencil(0x1Fu));

    std::vector<uint32_t> pb;
    auto push_m = [&](uint32_t m, uint32_t v) {
        pb.push_back((1u << 29) | (1u << 16) | (m & 0x1FFFu));
        pb.push_back(v);
    };
    auto push_draw = [&]() {
        push_m(0x35Du, 0u); // kM3dVertexFirst
        push_m(0x35Eu, 3u); // kM3dVertexCount
        push_m(0x586u, 4u); // kM3dDrawBegin = TRIANGLES
        push_m(0x585u, 0u); // kM3dDrawEnd
    };
    push_m(0x000u, 0xB197u); // bind Maxwell3D class on subchannel 0
    push_m(0x3F8u, 0x81u);   // kM3dZetaAddrHi
    push_m(0x3F9u, 0x4b000000u); // kM3dZetaAddrLo
    push_m(0x48Au, 256u);    // kM3dZetaWidth
    push_m(0x48Bu, 256u);    // kM3dZetaHeight
    push_m(0x3FAu, 0x16u);   // kM3dZetaFormat = S8Z24_UNORM
    push_m(tegra::kM3dZetaEnable, 1u);
    push_m(tegra::kM3dStencilEnable, 1u);
    push_m(tegra::kM3dStencilFrontOp + 3u, 0x205u); // NOT_EQUAL
    push_m(tegra::kM3dStencilFrontRef, 1u);
    push_m(tegra::kM3dStencilFrontFuncMask, 1u);
    push_m(tegra::kM3dProvokingVertex, 1u);
    push_draw();
    // Switch ONLY kM3dZetaFormat to Z32_FLOAT (0x0A) without touching kM3dStencilEnable.
    push_m(0x3FAu, 0x0Au);
    push_draw();
    // Switch ONLY kM3dZetaFormat back to Z32_FLOAT_X24S8_UINT (0x19).
    push_m(0x3FAu, 0x19u);
    push_draw();

    std::vector<uint8_t> ring(256u * 1024u);
    DeviceBumpBuffer ubo;
    ubo.InitHostMock(ring.data(), 0x200000ull, ring.size());
    auto stage = std::make_unique<Stage1FrontEnd>();
    stage->Init(&ubo, 256u);
    stage->BeginFrame(0u);
    stage->ProcessPushbuffer(pb.data(), pb.size(), 0x100000ull);
    stage->EndFrame();
    const auto& dres = stage->DrawResourcesList();
    CHECK(dres.size() == 3u);
    const uint32_t s0 = dres[0].State().stencil_state;
    const uint32_t s1 = dres[1].State().stencil_state;
    const uint32_t s2 = dres[2].State().stencil_state;
    CHECK((s0 & 1u) == 1u && ((s0 >> 27) & 1u) == 1u);
    CHECK((s1 & 0x01FFFFFFu) == 0u && ((s1 >> 27) & 1u) == 1u);
    const uint32_t f2_cmp = ((s2 >> 1) >> 9) & 7u;
    CHECK((s2 & 1u) == 1u && f2_cmp == static_cast<uint32_t>(VK_COMPARE_OP_NOT_EQUAL));
}

void CheckMultiLayerClearSurface() {
    // Regression: ClearSurface on multi-layer depth arrays must clear layers 0..N-1
    // (not drop clr_layer != zeta_layer_offset), must isolate non-zero-layer clears
    // from unrelated color RTs, must not let a subsequent draw overwrite the clear pass's
    // zeta_layer, and must not clear RT0 layer 0 when ClearSurface targets color layer > 0.
    std::vector<uint32_t> pb;
    auto push_m = [&](uint32_t m, uint32_t v) {
        pb.push_back((1u << 29) | (1u << 16) | (m & 0x1FFFu));
        pb.push_back(v);
    };
    auto push_draw = [&]() {
        push_m(0x35Du, 0u); // kM3dVertexFirst
        push_m(0x35Eu, 3u); // kM3dVertexCount
        push_m(0x586u, 4u); // kM3dDrawBegin = TRIANGLES
        push_m(0x585u, 0u); // kM3dDrawEnd
    };
    const uint32_t f_one = 0x3F800000u;
    push_m(0x000u, 0xB197u);       // bind Maxwell3D class on subchannel 0
    push_m(0x556u, 1u);            // render_enable = True
    push_m(0x651u, 1u);            // render_enable_override = AlwaysRender
    // Bind an unrelated color RT0 (256x256)
    push_m(0x200u, 0x81u);         // RT0 AddrHi
    push_m(0x201u, 0x0C000000u);   // RT0 AddrLo
    push_m(0x202u, 256u);          // RT0 Width
    push_m(0x203u, 256u);          // RT0 Height
    push_m(0x204u, 0xD5u);         // RT0 Format (RGBA8)
    push_m(0x49Du, 1u);            // RT control count=1
    // Clear RT0 with layer=1 -> must NOT set clear_on_load on layer 0.
    push_m(0x674u, (1u << 10) | (0xFu << 2));
    // Bind 4-layer 1024x1024 depth array at 0x8124000000, zeta_layer_offset=0.
    push_m(0x3F8u, 0x81u);         // kM3dZetaAddrHi
    push_m(0x3F9u, 0x24000000u);   // kM3dZetaAddrLo
    push_m(0x48Au, 1024u);         // kM3dZetaWidth
    push_m(0x48Bu, 1024u);         // kM3dZetaHeight
    push_m(0x48Cu, 4u);            // kM3dZetaDepth = 4 layers
    push_m(0x3FAu, 0x19u);         // kM3dZetaFormat = Z32_FLOAT_X24S8_UINT
    push_m(tegra::kM3dZetaEnable, 1u);
    push_m(0x5E7u, 0u);            // kM3dZetaLayerOffset = 0
    push_m(0x360u, f_one);         // ClearDepth = 1.0f
    // Clear Z on layers 0, 1, 2, 3 (ClearSurface.Z = bit 0, layer = bits 25:10).
    for (uint32_t lyr = 0u; lyr < 4u; ++lyr) {
        push_m(0x674u, (lyr << 10) | 1u);
    }
    // Issue a draw on layer 0: must NOT clobber layer 3's clear pass.
    push_draw();
    // Switch to layer 1 VA (0x8124400000) and draw.
    push_m(0x3F9u, 0x24400000u);
    push_draw();

    std::vector<uint8_t> ring(256u * 1024u);
    DeviceBumpBuffer ubo;
    ubo.InitHostMock(ring.data(), 0x200000ull, ring.size());
    auto stage = std::make_unique<Stage1FrontEnd>();
    stage->Init(&ubo, 256u);
    stage->BeginFrame(0u);
    stage->ProcessPushbuffer(pb.data(), pb.size(), 0x100000ull);
    stage->EndFrame();

    const auto& passes = stage->Passes();
    uint32_t cleared_layer_mask = 0u;
    bool rt0_layer0_cleared = false;
    bool nonzero_z_clr_has_color = false;
    for (const auto& p : passes) {
        if (p.clear_on_load || (p.rt_clear_mask & 1u) != 0u) rt0_layer0_cleared = true;
        if (p.clear_depth_on_load && p.zeta_va == 0x8124000000ull) {
            CHECK(p.zeta_layers >= 4u);
            cleared_layer_mask |= (1u << p.zeta_layer);
            if (p.zeta_layer > 0u && p.HasAnyColorRt()) {
                nonzero_z_clr_has_color = true;
            }
            if (p.zeta_layer > 0u) {
                CHECK(p.draw_count == 0u);
                CHECK(p.width == 1024u && p.height == 1024u);
            }
        }
    }
    CHECK(!rt0_layer0_cleared);
    CHECK(!nonzero_z_clr_has_color);
    CHECK(cleared_layer_mask == 0xFu);
    std::fprintf(stderr, "multi-layer ClearSurface OK: passes=%zu cleared_mask=0x%x\n",
                 passes.size(), cleared_layer_mask);
}

void CheckDrawCapacityOver16K() {
    auto fe = std::make_unique<mariachii::gpu::Stage1FrontEnd>();
    fe->Init(nullptr, 256u);
    std::vector<uint32_t> pb;
    auto push_m = [&](uint32_t m, uint32_t v) {
        pb.push_back((1u << 29) | (1u << 16) | (m & 0x1FFFu));
        pb.push_back(v);
    };
    push_m(0x000u, 0xB197u);       // Maxwell3D on subchannel 0
    push_m(0x556u, 1u);            // render_enable = True
    push_m(0x651u, 1u);            // render_enable_override = AlwaysRender
    push_m(0x200u, 0x81u);         // RT0 AddrHi
    push_m(0x201u, 0x0C000000u);   // RT0 AddrLo
    push_m(0x202u, 256u);          // RT0 Width
    push_m(0x203u, 256u);          // RT0 Height
    push_m(0x204u, 0xD5u);         // RT0 Format (RGBA8)
    push_m(0x49Du, 1u);            // RT count = 1
    constexpr uint32_t kTargetDraws = 17000u;
    pb.reserve(pb.size() + kTargetDraws * 8u);
    for (uint32_t i = 0; i < kTargetDraws; ++i) {
        push_m(0x35Du, 0u); // kM3dVertexFirst
        push_m(0x35Eu, 3u); // kM3dVertexCount
        push_m(0x586u, 4u); // kM3dDrawBegin = TRIANGLES
        push_m(0x585u, 0u); // kM3dDrawEnd
    }
    fe->BeginFrame(0u);
    fe->ProcessPushbuffer(pb.data(), pb.size());
    fe->EndFrame();
    const auto& draws = fe->Draws();
    CHECK(draws.size() == kTargetDraws);
    std::fprintf(stderr, "draw capacity >16k OK: draws=%zu cap=%u\n",
                 draws.size(), mariachii::gpu::Stage1FrontEnd::kDrawCapacity);
}

void CheckStreamChanges() {
    using Probe = Stage1VbTest;
    auto f = std::make_unique<Stage1FrontEnd>();
    f->Init(nullptr, 16);
    f->BeginFrame();
    const uint32_t setup[]{Packet(0, 1), 0xc797, Packet(0x49, 1), 1};
    f->ProcessPushbuffer(setup, std::size(setup));
    uint32_t streams[]{Packet(0x700, 12), 0x1010u, 1u, 0x220000u, 1u,
        0x1020u, 2u, 0x330000u, 2u, 0x1040u, 3u, 0x440000u, 3u};
    auto send = [&] { Probe::ClearDirty(*f); f->ProcessPushbuffer(streams, std::size(streams)); };
    send();
    CHECK(Probe::LayoutDirty(*f) && Probe::AddressDirty(*f));
    send();
    CHECK(!Probe::LayoutDirty(*f) && !Probe::AddressDirty(*f));
    streams[2] += 1;
    streams[11] += 24;
    send();
    CHECK(!Probe::LayoutDirty(*f) && Probe::AddressDirty(*f));
    CHECK(Stage1MacroTest::Reg(*f, 0x701) == 2 && Stage1MacroTest::Reg(*f, 0x70a) == 0x440018);
    streams[8] += 1;
    send();
    CHECK(Probe::LayoutDirty(*f) && !Probe::AddressDirty(*f));
    streams[1] ^= 8u;
    streams[7] += 64;
    send();
    CHECK(Probe::LayoutDirty(*f) && Probe::AddressDirty(*f));
    f->EndFrame();
}

void CheckUnregisteredVbSpans() {
    using Probe = Stage1VbTest;
    auto f = std::make_unique<Stage1FrontEnd>();
    f->Init(nullptr, 16);
    constexpr uint32_t page = 1u << 18;
    constexpr uint32_t vb = 0x10fc0000u;
    constexpr uint32_t ib = 0x18000000u;
    f->BeginFrame();
    const uint32_t indexed[]{Packet(0, 1), 0xc797, Packet(0x700, 4), 0x1020, 0, vb, 1,
        Packet(0x5f2, 2), 0, ib, Packet(0x5f6, 3), 2, 3, 65536,
        Packet(0x586, 1), 4, Packet(0x585, 1), 0};
    f->ProcessPushbuffer(indexed, std::size(indexed));
    CHECK(f->Draws().size() == 1);
    CHECK(Probe::May(*f, vb + page - 1));
    CHECK(!Probe::May(*f, vb + page));
    CHECK(Probe::May(*f, ib + page)); // first index extends into the next page
    CHECK(!Probe::May(*f, ib + 2 * page));
    Probe::Write(*f, vb + 2 * page);
    CHECK(!Probe::Registered(*f));
    // Same address, a larger non-indexed span, crossing a summary word.
    const uint32_t arrays[]{Packet(0x35d, 2), 8192, 1, Packet(0x586, 1), 4, Packet(0x585, 1), 0};
    f->ProcessPushbuffer(arrays, std::size(arrays));
    CHECK(Probe::May(*f, vb + page));
    Probe::Write(*f, vb + page);
    CHECK(Probe::Registered(*f) == 2);
    CHECK(!Probe::May(*f, vb));
    f->EndFrame();

    // Alternating through every stream and the IB must leave a reusable
    // interval for each. Growing just one must not mask a write next door.
    for (uint32_t step = 0; step < 2; ++step) {
        f->BeginFrame();
        for (uint32_t i = 0; i <= kMaxVbStreams; ++i) {
            CHECK(!Probe::Pages(*f, i));
            CHECK(!Probe::May(*f, vb + i * 4 * page));
        }
        for (uint32_t j = 0; j < 4; ++j) {
            for (uint32_t i = 0; i <= kMaxVbStreams; ++i) {
                Probe::Mark(*f, vb + i * 4 * page + j, 32, i);
            }
        }
        for (uint32_t i = 0; i <= kMaxVbStreams; ++i) {
            const auto base = vb + i * 4 * page;
            CHECK(Probe::Pages(*f, i) && Probe::May(*f, base));
            CHECK(!Probe::May(*f, base + page));
            Probe::Mark(*f, base, page + 1, i);
            CHECK(Probe::May(*f, base + page));
            CHECK(!Probe::May(*f, base + 2 * page));
        }
        f->EndFrame();
    }

    // Exercise both word boundaries and exact half-open endpoints.
    f->BeginFrame();
    for (uint32_t i = 0; i <= 64; ++i) {
        const uint64_t base = 0x1230000000ull + i * page + 17;
        const uint64_t size = (64u - i) * page + 1;
        if (size <= 64u * page) {
            Probe::Mark(*f, base, size);
            for (uint64_t x = base; x < base + size; x += page) CHECK(Probe::May(*f, x));
            CHECK(Probe::May(*f, base + size - 1));
        }
    }
    f->EndFrame();
}

void CheckFoldedInstancedVbBloomHash() {
    // Regression test: ExpandFoldedInstancedVbRanges() must mark active_vb_bloom_ using the same
    // 16 KiB page shift/hash as RegisterDrawVbRanges() and PreSnapshotOverlappingVbRangesSlow().
    constexpr uint64_t kGuestBase = 0x4002c000ull;
    constexpr size_t kMemBytes = 256u * 1024u;
    std::vector<uint8_t> mem(kMemBytes, 0u);
    auto fe = std::make_unique<Stage1FrontEnd>();
    DeviceBumpBuffer ubo;
    fe->Init(&ubo, 256u);
    fe->SetGpuVaMapper([](uint64_t addr, void* u) -> uint8_t* {
        auto* m = static_cast<std::vector<uint8_t>*>(u);
        return (addr >= kGuestBase && addr - kGuestBase < m->size())
                   ? (m->data() + (addr - kGuestBase))
                   : nullptr;
    }, &mem);

    // Growth crosses both the coarse 256 KiB and active 16 KiB boundaries.
    // Place instanced VB at +0x10000 with stride=2048 (12-bit field, 0..4095) so 1st instance covers
    // [+0x10000, +0x10800) and folded instances 1..11 grow into the next 16 KiB page [+0x14000, +0x16000).
    constexpr uint64_t kVbGva = kGuestBase + 0x10000ull;
    constexpr uint64_t kWriteGva = kGuestBase + 0x15000ull;
    std::memset(mem.data() + 0x10000u, 0x3Cu, 0x6000u);

    std::vector<uint32_t> pb;
    auto push_m = [&](uint32_t m, uint32_t v) {
        pb.push_back(Packet(m, 1u, 1u));
        pb.push_back(v);
    };
    auto push_n = [&](uint32_t m, std::initializer_list<uint32_t> vals) {
        pb.push_back(Packet(m, static_cast<uint32_t>(vals.size()), 1u));
        for (uint32_t v : vals) pb.push_back(v);
    };

    push_m(0x000u, 0xC797u);
    push_n(0x200u, {0u, static_cast<uint32_t>(kGuestBase), 64u, 64u, 0xD5u, 0u});
    push_m(0x487u, 1u);
    // Stream 0: stride=2048, enable=1, start=kVbGva, no explicit limit.
    push_n(0x700u, {(1u << 12) | 2048u, static_cast<uint32_t>(kVbGva >> 32), static_cast<uint32_t>(kVbGva), 1u});
    // Mark stream 0 instanced with divisor=1 (kM3dVertexStreamInstBase = 0x620, freq = stream+3).
    push_m(0x620u, 1u);
    // Draw 0 (instance_count=1, vertex_count=4)
    push_m(0x35Du, 0u);
    push_m(0x35Eu, 4u);
    push_m(0x586u, 4u);
    push_m(0x585u, 0u);
    // Folded subsequent instance draws (12 instances total -> grows end_gva to kVbGva + 0x6000 = +0x16000)
    for (uint32_t inst = 1u; inst < 12u; ++inst) {
        push_m(0x35Du, 0u);
        push_m(0x35Eu, 4u);
        push_m(0x586u, (1u << 26) | 4u); // subsequent instance bit
        push_m(0x585u, 0u);
    }
    // Now perform an inline I2M write on subchannel 1 (compute/I2M class 0xC7C0) into the grown 16 KiB page (+0x15000).
    // Without the matching 16 KiB bloom hash, PreSnapshotOverlappingVbRangesSlow returns early
    // and never snapshots draw 0's instanced VB before guest memory is overwritten!
    auto pkt1 = [](uint32_t m, uint32_t c, uint32_t mode) { return (mode << 29) | (c << 16) | (1u << 13) | m; };
    pb.push_back(pkt1(0x000u, 1u, 1u)); pb.push_back(0x0000C7C0u);
    pb.push_back(pkt1(0x060u, 4u, 1u));
    pb.push_back(16u); pb.push_back(1u);
    pb.push_back(static_cast<uint32_t>(kWriteGva >> 32)); pb.push_back(static_cast<uint32_t>(kWriteGva));
    pb.push_back(pkt1(0x06Cu, 1u, 1u)); pb.push_back(1u);
    pb.push_back(pkt1(0x06Du, 4u, 3u));
    pb.push_back(0xDEADBEEFu);
    pb.push_back(0xDEADBEEFu);
    pb.push_back(0xDEADBEEFu);
    pb.push_back(0xDEADBEEFu);

    fe->BeginFrame(0u);
    fe->SelectChannel(0);
    fe->ProcessPushbuffer(pb.data(), pb.size());
    fe->EndFrame();

    CHECK(fe->Draws().size() == 1u);
    CHECK(fe->Draws()[0].instance_count == 12u);
    const auto& drs = fe->DrawResourcesList();
    CHECK(!drs.empty());
    CHECK(drs[0].vb_snap != nullptr);
    CHECK((drs[0].vb_snap->vb_mask & 1u) != 0u);
    CHECK(drs[0].vb_snap->vb_len[0] >= 0x6000u);
    const uint8_t* snap_ptr = fe->DrawArenas().vb_presnap_data.data() + drs[0].vb_snap->vb_off[0] + 0x5000u;
    CHECK(snap_ptr[0] == 0x3Cu && snap_ptr[15] == 0x3Cu);
    std::fprintf(stderr, "folded instanced VB bloom OK: len=%u\n", drs[0].vb_snap->vb_len[0]);
}

struct SyntheticMacro {
    std::vector<uint32_t> words;
    void Op(uint32_t op, uint32_t dst, uint32_t x, uint32_t y, uint32_t imm = 0,
            uint32_t method = 0, uint32_t emit = 0, bool end = false) {
        uint32_t le[3];
        Mme64Interpreter::EncodeInsn(le, end, op, dst, x, y, imm, method, emit);
        words.insert(words.end(), {le[2], le[1], le[0]});
    }
    void Write(uint32_t method, uint32_t reg, bool end = false) {
        Op(0, 24, reg, 24, method, 5, 1, end);
    }
    void Load(Stage1FrontEnd& f) {
        std::array<uint32_t, 256> positions;
        positions.fill(UINT32_MAX);
        positions[Stage1MacroTest::kSlot] = 0;
        f.RestoreGraphicsMacros(words.data(), words.size(), positions.data(), positions.size());
    }
};

void CheckVerifiedIndirect() {
    using Probe = Stage1MacroTest;
    auto fe = std::make_unique<Stage1FrontEnd>();
    fe->Init(nullptr, 16);
    fe->BeginFrame();
    const uint32_t bind[]{(1u << 29) | (1u << 16), 0xc797};
    fe->ProcessPushbuffer(bind, std::size(bind));
    for (bool indexed : {true, false}) {
        const unsigned n = indexed ? 6 : 5;
        const uint32_t p[]{4, 37, 5, 9, 13, 17};
        for (bool extra : {false, true}) {
            SyntheticMacro m;
            for (unsigned i = 0; i < n; ++i) m.Op(0, i, 28, 24);
            m.Write(indexed ? 0x5f7 : 0x35d, 3);
            if (indexed) m.Write(0x50d, 4);
            m.Write(0x50e, n - 1);
            m.Write(0x586, 0);
            m.Write(indexed ? 0x5f8 : 0x35e, 1);
            m.Write(0x585, 24);
            if (indexed) m.Write(0x50d, 24);
            m.Write(0x50e, 24, true);
            if (extra) m.Write(0x340, 3); // observable write in the delay slot
            else m.Op(0, 24, 24, 24);
            m.Load(*fe);
            for (unsigned run = 0; run < 2; ++run) {
                const auto before = fe->Draws().size();
                Probe::Indirect(*fe, p, n);
                CHECK(Probe::Verified(*fe) == !extra);
                CHECK(fe->Draws().size() == before + 1);
                const auto& d = fe->Draws().back();
                const auto& r = fe->DrawResourcesList().back();
                CHECK(r.indexed == indexed && r.indirect_gpu_va == Probe::kArgs);
                CHECK(d.topology == 4 && d.first_vertex == 9 && d.first_instance == p[n - 1]);
                CHECK(d.instance_count == 1 && d.vertex_count == (indexed ? 37u : 0u));
                CHECK(!indexed || (r.ib_first == 9 && r.base_vertex == 13));
                CHECK(!Probe::Reg(*fe, 0x50d) && !Probe::Reg(*fe, 0x50e));
                if (extra) CHECK(Probe::Reg(*fe, 0x340) == 9);
            }
        }
    }
    // A driver constant pair can be elided only when both offsets are
    // replaced by shader built-ins. A normal method write must reach RAM.
    SyntheticMacro cb;
    for (unsigned i = 0; i < 6; ++i) cb.Op(0, i, 28, 24);
    cb.Op(0, 6, 25, 24, 0x180);
    cb.Write(0x5f7, 3);
    cb.Write(0x446, 4);
    cb.Write(0x50d, 4);
    cb.Write(0x50e, 5);
    cb.Write(0x8e3, 6);
    cb.Write(0x8e4, 4);
    cb.Write(0x8e5, 5);
    cb.Write(0x586, 0);
    cb.Write(0x5f8, 1);
    cb.Write(0x585, 24);
    cb.Write(0x446, 24);
    cb.Write(0x50d, 24);
    cb.Write(0x50e, 24);
    cb.Write(0x8e3, 6);
    cb.Write(0x8e4, 24, true);
    cb.Write(0x8e5, 24);
    cb.Load(*fe);
    std::array<uint32_t, 1024> page{};
    fe->SetGpuVaMapper([](uint64_t va, void* ptr) -> uint8_t* {
        return (va >> 12) == 0x400 ? static_cast<uint8_t*>(ptr) + (va & 4095u) : nullptr;
    }, page.data());
    for (bool replace : {true, true, false}) {
        const uint32_t params[]{4, 41, 3, 2, 7, 13};
        page.fill(0xa5a5a5a5);
        Probe::IndirectConstants(*fe, replace);
        const auto before = fe->Draws().size();
        Probe::Indirect(*fe, params, 6);
        CHECK(Probe::Verified(*fe) && fe->Draws().size() == before + 1);
        CHECK(fe->Draws().back().vertex_count == 41);
        const auto& r = fe->DrawResourcesList().back();
        CHECK(r.base_vertex == 7 && r.hle_bv_off == 0x180 && r.hle_bi_off == 0x184);
        CHECK(Probe::Reg(*fe, 0x8e3) == 0x188 && !Probe::Reg(*fe, 0x446));
        CHECK(page[0x180 / 4] == (replace ? 0xa5a5a5a5u : 0u));
        CHECK(page[0x184 / 4] == page[0x180 / 4]);
        CHECK(page[0x188 / 4] == 0xa5a5a5a5u);
    }
    fe->EndFrame();
}

void CheckPackedBind() {
    using Probe = Stage1MacroTest;
    auto fe = std::make_unique<Stage1FrontEnd>();
    fe->Init(nullptr, 16);
    fe->BeginFrame();
    const uint32_t bind[]{(1u << 29) | (1u << 16), 0xc797};
    fe->ProcessPushbuffer(bind, std::size(bind));
    for (bool side_effect : {false, true}) {
        SyntheticMacro m;
        for (unsigned i = 0; i < 4; ++i) m.Op(0, i, 28, 24);
        m.Op(16, 4, 24, 3, (20 << 5) | 12);
        m.Op(16, 5, 24, 3, 8 << 5);
        m.Write(0x8e0, 4);
        m.Write(0x8e1, 5);
        m.Write(0x8e2, 2);
        m.Op(0, 6, 1, 25, 3);
        m.Op(0, 7, 25, 24, 1);
        m.Op(16, 8, 7, 6, (4 << 10) | (28 << 5));
        m.Op(0, 9, 25, 24, 0x904);
        m.Op(16, 24, 9, 0, (3 << 10) | (3 << 5), 1, 0, true);
        m.Op(0, 24, 8, 24, 0, 0, 1);
        if (side_effect) {
            SyntheticMacro prefix;
            prefix.Op(31, 24, 24, 25, 87); // shared data RAM write
            m.words.insert(m.words.begin(), prefix.words.begin(), prefix.words.end());
        }
        m.Load(*fe);
        for (uint32_t stage : {0u, 1u, 2u, 3u, 4u, 0u}) {
            const uint32_t lo = 0x100000 + stage * 0x1000 + unsigned(side_effect) * 0x100;
            const uint32_t pb[]{(5u << 29) | (4u << 16) | (0xe00 + 2 * Probe::kSlot),
                                stage, 2, lo, (512u << 12) | 3u, 4u << 29};
            fe->ProcessPushbuffer(pb, std::size(pb));
            CHECK(Probe::Reg(*fe, 0x904 + stage * 8) == 0x51);
            CHECK(Probe::Bound(*fe, stage ? 5 - stage : 0, 5) == ((3ull << 32) | lo));
            CHECK(Probe::Reg(*fe, 0x8e0) == 512);
        }
        CHECK(Probe::BindKind(*fe) == (side_effect ? 2u : 1u));
        CHECK(Probe::Data(*fe) == (side_effect ? 87u : 0u));
    }
    fe->EndFrame();
}

void CheckDirectDrawMacroShadowMask() {
    using mariachii::gpu::Mme64Interpreter;
    // Build a 5-param indexed+IB draw macro (like 0xe04):
    //   p0 = topo -> 0x586 (DrawBegin)
    //   p1 = ib_hi -> 0x5F2 (IndexAddrHi)
    //   p2 = ib_lo -> 0x5F3 (IndexAddrLo)
    //   p3 = ib_fmt -> 0x5F6 (IndexFormat)
    //   0 -> 0x5F7 (IndexFirst)
    //   p4 = icnt -> 0x5F8 (IndexCount)
    //   0 -> 0x585 (DrawEnd)
    uint32_t le[21]{};
    // Load0 (src 28) pulls the next parameter from the FIFO; reg 24 is ZERO.
    Mme64Interpreter::EncodeInsn(le + 0,  false, 0, 1, 28, 24, 0x586u, 5, 1); // p0 -> DrawBegin (block 22)
    Mme64Interpreter::EncodeInsn(le + 3,  false, 0, 1, 28, 24, 0x5F2u, 5, 1); // p1 -> IndexAddrHi (block 23)
    Mme64Interpreter::EncodeInsn(le + 6,  false, 0, 1, 28, 24, 0x5F3u, 5, 1); // p2 -> IndexAddrLo (block 23)
    Mme64Interpreter::EncodeInsn(le + 9,  false, 0, 1, 28, 24, 0x5F6u, 5, 1); // p3 -> IndexFormat (block 23)
    Mme64Interpreter::EncodeInsn(le + 12, false, 0, 1, 24, 24, 0x5F7u, 5, 1); // 0  -> IndexFirst (block 23)
    Mme64Interpreter::EncodeInsn(le + 15, true,  0, 1, 28, 24, 0x5F8u, 5, 1); // p4 -> IndexCount (block 23)
    Mme64Interpreter::EncodeInsn(le + 18, false, 0, 1, 24, 24, 0x585u, 5, 1); // 0  -> DrawEnd (block 22, delay slot)
    uint32_t be[21]{};
    for (int k = 0; k < 7; ++k) {
        be[k * 3 + 0] = le[k * 3 + 2];
        be[k * 3 + 1] = le[k * 3 + 1];
        be[k * 3 + 2] = le[k * 3 + 0];
    }

    auto pkt = [](uint32_t subch, uint32_t m, uint32_t c, uint32_t mode = 1u) {
        return (mode << 29) | (c << 16) | (subch << 13) | m;
    };
    auto fe = std::make_unique<Stage1FrontEnd>();
    fe->Init(nullptr, 16u);
    std::vector<uint32_t> pb;
    // Bind subch 0 to Ampere 3D class (0xC797)
    pb.push_back(pkt(0u, 0x000u, 1u)); pb.push_back(0xC797u);
    // Load macro code at offset 0 (methods 0x045/0x046) and bind slot 2 (0xe04) to pc=0 (0x047/0x048)
    pb.push_back(pkt(0u, 0x045u, 1u)); pb.push_back(0u);
    pb.push_back(pkt(0u, 0x046u, 21u, 3u)); // non-inc
    for (uint32_t w : be) pb.push_back(w);
    pb.push_back(pkt(0u, 0x047u, 1u)); pb.push_back(2u);
    pb.push_back(pkt(0u, 0x048u, 1u)); pb.push_back(0u);

    // First call probes & classifies slot 2 (0xe04) as dk=4 fast=1.
    pb.push_back(pkt(0u, 0xE04u, 5u, 5u));
    pb.push_back(4u); pb.push_back(0x00u); pb.push_back(0x00100000u); pb.push_back(1u); pb.push_back(12u);
    pb.push_back(pkt(0u, 0x001u, 1u, 4u)); // terminator inline packet so call 1 executes before mode change

    std::vector<uint32_t> lens{static_cast<uint32_t>(pb.size())};
    fe->BeginFrame();
    fe->ProcessSubmissionEntries(pb.data(), pb.size(), lens.data(), nullptr, 0u, lens.size());
    fe->EndFrame();
    CHECK(fe->Draws().size() == 1u && fe->Draws()[0].vertex_count == 12u);

    // Case A: unrelated shadow block (0x200 = RT0, block 8; macro writes blocks 22 & 23) is dirty.
    // Direct draw fast path MUST still fire (direct_draws increments!).
    {
        auto shadow_regs = std::vector<uint32_t>(mariachii::gpu::Stage1FrontEnd::kNumRegs, 0u);
        shadow_regs[0x200u] = 0x12345678u;
        fe->RestoreMaxwell3DShadowRegs(shadow_regs.data(), shadow_regs.size());
    }
    pb.clear();
    pb.push_back(pkt(0u, 0xE04u, 5u, 5u));
    pb.push_back(4u); pb.push_back(0x00u); pb.push_back(0x00100000u); pb.push_back(1u); pb.push_back(18u);
    pb.push_back(pkt(0u, 0x001u, 1u, 4u));
    lens[0] = static_cast<uint32_t>(pb.size());
    fe->BeginFrame();
    fe->ProcessSubmissionEntries(pb.data(), pb.size(), lens.data(), nullptr, 0u, lens.size());
    fe->EndFrame();
    CHECK(fe->Draws().size() == 1u && fe->Draws()[0].vertex_count == 18u);
    CHECK(fe->Stats().direct_draws == 1u);

    // Case B: overlapping shadow block (0x5F7 = IndexFirst, block 23) is dirty.
    // Direct draw fast path MUST decline and shadow JIT must run ApplyShadowRam(0x5F7, 0),
    // clearing shadow_saved_[0x5F7] so a subsequent REPLAY-mode draw keeps first_vertex == 0
    // (rather than replaying stale 0x55u).
    {
        auto shadow_regs = std::vector<uint32_t>(mariachii::gpu::Stage1FrontEnd::kNumRegs, 0u);
        shadow_regs[0x5F7u] = 0x55u;
        fe->RestoreMaxwell3DShadowRegs(shadow_regs.data(), shadow_regs.size());
    }
    pb.clear();
    pb.push_back(pkt(0u, 0xE04u, 5u, 5u));
    pb.push_back(4u); pb.push_back(0x00u); pb.push_back(0x00100000u); pb.push_back(1u); pb.push_back(24u);
    pb.push_back(pkt(0u, 0x001u, 1u, 4u));
    lens[0] = static_cast<uint32_t>(pb.size());
    fe->BeginFrame();
    fe->ProcessSubmissionEntries(pb.data(), pb.size(), lens.data(), nullptr, 0u, lens.size());
    fe->EndFrame();
    CHECK(fe->Draws().size() == 1u && fe->Draws()[0].vertex_count == 24u);
    CHECK(fe->Stats().direct_draws == 1u);
    // Switch to REPLAY mode (0x049 = 3) and emit a draw using 0x5F7 = 0.
    // If Case B ran the shadow path, shadow_saved_[0x5F7] is already cleared so first_vertex == 0.
    pb.clear();
    pb.push_back(pkt(0u, 0x049u, 1u)); pb.push_back(3u);
    pb.push_back(pkt(0u, 0xE04u, 5u, 5u));
    pb.push_back(4u); pb.push_back(0x00u); pb.push_back(0x00100000u); pb.push_back(1u); pb.push_back(30u);
    pb.push_back(pkt(0u, 0x001u, 1u, 4u));
    lens[0] = static_cast<uint32_t>(pb.size());
    fe->BeginFrame();
    fe->ProcessSubmissionEntries(pb.data(), pb.size(), lens.data(), nullptr, 0u, lens.size());
    fe->EndFrame();
    CHECK(fe->Draws().size() == 1u && fe->Draws()[0].vertex_count == 30u);
    CHECK(fe->Draws()[0].first_vertex == 0u);
}

// Model method effects independently of the packet decoder. Non-contiguous
// pushbuffers prevent the submission combiner from hiding header boundaries.
void CheckPacketLoop(bool profile) {
    Fixture fixture;
    auto& fe = *fixture.front;
    fe.BeginFrame();
    const uint32_t bind[]{Packet(0, 1), 0xc797u, Packet(0x8e0, 4), 4096, 0, kBase, 0};
    fe.ProcessPushbuffer(bind, std::size(bind));
    std::vector<uint32_t> words, lengths;
    std::vector<uint64_t> addresses;
    std::array<uint32_t, 64> regs{};
    for (unsigned r = 0; r < regs.size(); ++r) regs[r] = Stage1MacroTest::Reg(fe, 0x700 + r);
    std::array<uint32_t, 1024> data{};
    const unsigned entries = profile ? 18500u : 128u;
    uint32_t inline_count = 0, pos = 0;
    for (unsigned i = 0; i < entries; ++i) {
        const size_t start = words.size();
        addresses.push_back(0x400000ull + i * 0x1000ull);
        for (unsigned k = 0; k < 8; ++k) {
            const unsigned n = 1 + ((k + i) & 3);
            const unsigned slot = 4 * k;
            words.push_back(Packet(0x700 + slot, n) | ((i & 1u) << 12));
            for (unsigned j = 0; j < n; ++j) {
                regs[slot + j] = 16 * i + j;
                words.push_back(regs[slot + j]);
            }
        }
        regs[32] = i & 0x1fffu;
        regs[33] = i + 2;
        words.push_back(Packet(0x720, regs[32], 4));
        words.insert(words.end(), {Packet(0x721, 3, 3), i, i + 1, i + 2});
        pos = (i * 4) & 1023u;
        words.insert(words.end(), {Packet(0x8e3, 5, i % 2 ? 1 : 5), pos * 4u});
        for (unsigned j = 0; j < 4; ++j) {
            data[pos + j] = 0x87400000u ^ (i * 13 + j);
            words.push_back(data[pos + j]);
        }
        inline_count += 4;
        if (i & 1u) {
            words.insert(words.end(), {Packet(0x8e4, 1, 3), i, 0u});
            if (pos + 4 < data.size()) data[pos + 4] = i;
            ++inline_count;
        }
        lengths.push_back(static_cast<uint32_t>(words.size() - start));
    }
    const auto submit = [&] {
        fe.ProcessSubmissionEntries(words.data(), words.size(), lengths.data(), addresses.data(),
                                    addresses.size(), lengths.size());
    };
    submit();
    for (unsigned r = 0; r <= 33; ++r) CHECK(Stage1MacroTest::Reg(fe, 0x700 + r) == regs[r]);
    CHECK(Stage1MacroTest::Reg(fe, 0x8e3) == (pos + 5) * 4);
    CHECK(fe.Stats().cb_inline_words == inline_count);
    CHECK(std::memcmp(data.data(), fixture.guest.data(), sizeof(data)) == 0);
    if (profile) {
        std::array<double, 41> samples{};
        for (double& ms : samples) {
            const auto before = std::chrono::steady_clock::now();
            submit();
            ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - before).count();
        }
        std::sort(samples.begin(), samples.end());
        std::printf("GPFIFO %zu words in %zu buffers, median %.4f ms, p95 %.4f ms\n",
                    words.size(), lengths.size(), samples[20], samples[38]);
    }
    // A partial incrementing packet resumes before decoding the next header.
    const uint32_t first[]{Packet(0x73e, 4), 77, 78};
    const uint32_t second[]{79, 80, Packet(0x742, 41, 4), Packet(0x743, 0)};
    fe.ProcessPushbuffer(first, std::size(first));
    fe.ProcessPushbuffer(second, std::size(second));
    for (uint32_t j = 0; j < 4; ++j) CHECK(Stage1MacroTest::Reg(fe, 0x73e + j) == 77 + j);
    CHECK(Stage1MacroTest::Reg(fe, 0x742) == 41);
    // Saved values on both sides of a register block boundary must be
    // replayed, then retired when normal tracking resumes.
    const uint32_t shadow[]{Packet(0x49, 1), 2, Packet(0x73e, 4), 1, 2, 3, 4,
                            Packet(0x49, 1), 3, Packet(0x73e, 4), 9, 8, 7, 6,
                            Packet(0x49, 1), 1};
    fe.ProcessPushbuffer(shadow, std::size(shadow));
    for (uint32_t j = 0; j < 4; ++j) CHECK(Stage1MacroTest::Reg(fe, 0x73e + j) == 77 + j);
    const uint32_t repeated[]{Packet(0x720, 4, 3), 101, 102};
    const uint32_t rest[]{103, 104, Packet(0x721, 19, 4)};
    fe.ProcessPushbuffer(repeated, std::size(repeated));
    fe.ProcessPushbuffer(rest, std::size(rest));
    CHECK(Stage1MacroTest::Reg(fe, 0x720) == 104 && Stage1MacroTest::Reg(fe, 0x721) == 19);
    for (unsigned n : {5u, 8u, 9u, 32u}) {
        std::vector<uint32_t> long_run{Packet(0x700, n)};
        for (unsigned i = 0; i < n; ++i) long_run.push_back(42 + i);
        fe.ProcessPushbuffer(long_run.data(), long_run.size());
        fe.ProcessPushbuffer(long_run.data(), long_run.size());
        for (unsigned i = 0; i < n; ++i) CHECK(Stage1MacroTest::Reg(fe, 0x700 + i) == 42 + i);
    }
}

void CheckSkippedVertexSnapshots() {
    SkippedVertexStreams skips;
    std::vector<DrawResources> dr(130);
    skips.Begin(dr.size());
    for (unsigned i : {0u, 127u, 128u, 129u}) {
        dr[i].vb_valid_mask = 0x801fu;
        dr[i].vb_in_ssbo_mask = 2u;
        for (auto& offset : dr[i].host_vb_off) offset = UINT64_MAX;
        dr[i].host_vb_off[2] = 16u;
        dr[i].host_vb_off[3] = UINT64_MAX - 1u;
        for (unsigned s : {0u, 1u, 2u, 3u, 5u, 15u, 15u}) skips.Mark(i, s);
    }
    unsigned calls = 0;
    uint32_t guest = 41, saved = 0;
    auto snapshot = [&](size_t i, uint32_t s) {
        CHECK(i == 0 || i == 127 || i == 128);
        CHECK(s == 0 || s == 15);
        saved = guest;
        ++calls;
    };
    skips.SnapshotMissing(129, dr.data(), snapshot);
    ++guest;
    skips.SnapshotMissing(dr.size(), dr.data(), snapshot);
    CHECK(calls == 6 && saved == 41);
    skips.Begin(dr.size());
    skips.Mark(1, 0);
    skips.Begin(1);
    skips.SnapshotMissing(dr.size(), dr.data(), snapshot);
    CHECK(calls == 6);
}

void CheckVbPointChecks() {
    VbPointChecks points;
    unsigned probes = 0;
    uint64_t active = 0x110010;
    const auto test = [&](uint64_t gva) {
        ++probes;
        return gva == active;
    };
    // Two views on one page disagree. A bias changes the address before
    // probing, while the same address on two streams keeps independent state.
    for (unsigned i = 0; i < 128; ++i) {
        auto& r = points.draws[i];
        r = {};
        r.Record(0, points.MayHit(0, 0x110000, test));
        r.Record(1, points.MayHit(1, 0x110010, test));
        CHECK(r.misses == 1u && r.possible == 2u);
    }
    CHECK(probes == 2);
    CHECK(points.MayHit(0, 0x110000 + 16, test) && probes == 3);
    CHECK(!points.MayHit(0, 0x110000, test) && probes == 4);
    const uint32_t untested = 7u & ~(points.draws[127].possible | points.draws[127].misses);
    CHECK(untested == 4u);
    // A new dispatch must probe even if the address is identical.
    active = 0x110000;
    VbPointChecks next;
    CHECK(next.MayHit(0, 0x110000, test) && probes == 5);
    next.draws[0] = {};
    next.draws[0].Record(15, true);
    CHECK(next.draws[0].possible == 0x8000 && next.draws[0].misses == 0);
}

void CheckWriterCoverage() {
    using namespace mariachii::gpu::resolve_internal;
    struct Owner {
        uint64_t guest_va, host_va[2];
        uint32_t size, gw_active_size;
        bool gpu_written;
    };
    constexpr uint64_t va = 0x100000;
    Owner owner{va, {0x8000, 0}, 8192, 0, true};
    std::vector<Owner> entries{owner};
    std::vector<int32_t> buckets(8, -1);
    auto& slot = buckets[StorageBucket(va, 7)];
    const auto covers = [&](uint32_t size) { return ExactWriterCovers(buckets, entries, va, size); };
    CHECK(!covers(1));
    slot = 0;
    CHECK(covers(8192) && !covers(8193));
    entries[0].gw_active_size = 64;
    CHECK(covers(64) && !covers(65));
    entries[0].guest_va += 16;
    CHECK(!covers(1));
    entries[0] = owner;
    entries[0].gpu_written = false;
    CHECK(!covers(1));
    entries[0] = owner;
    entries[0].host_va[0] = 0;
    CHECK(!covers(1));
    slot = 1;
    CHECK(!covers(1));

    // A stable, direct descriptor can use the owner's proof. Aliases,
    // indirect pointers and distinct pipelines retain the full late check.
    entries[0] = owner;
    slot = 0;
    DrawFrameArenas arena;
    arena.Reserve();
    auto* block = arena.AllocCbufBlock(1, 0);
    block->stage_off[0] = 0;
    block->present_mask[0] = block->valid_mask[0] = 1u;
    block->Entry(0, 0) = {0x400000, 0x300000, 32, 0, 0, 0, 0};
    struct Writer {
        std::array<uint8_t, 1> ssbo_binding_indices{0};
        mariachii::shader::DescriptorBindingSpec bindings[1];
    } pipeline{};
    auto& spec = pipeline.bindings[0];
    spec.type = 1;
    spec.stage_mask = 1;
    spec.is_written = true;
    spec.cbuf_offset = 16;
    uint64_t descriptor[]{va | 7, 8192};
    const auto stable = [&] {
        return DirectWritersCovered(pipeline, *block, [&](uint64_t host, uint32_t off) {
            return host == 0x300000 && off == 16 ? descriptor : nullptr;
        }, [&](uint64_t address, uint32_t size) { return ExactWriterCovers(buckets, entries, address, size); });
    };
    CHECK(stable());
    spec.indirect_offset = 0;
    CHECK(!stable());
    spec.indirect_offset = UINT32_MAX;
    block->Entry(0, 0).host_va += 16;
    CHECK(!stable());
    block->Entry(0, 0).host_va -= 16;
    block->Entry(0, 0).size = 31;
    CHECK(!stable());
    block->Entry(0, 0).size = 32;
    entries[0].gw_active_size = 4096;
    CHECK(!stable());
    descriptor[1] = 4096;
    CHECK(stable());
    block->valid_mask[0] = 0;
    CHECK(!stable());
    DrawResources res[2]{};
    DrawPacket draws[2]{};
    draws[0].pipeline_id = draws[1].pipeline_id = 1;
    res[0].tess = res[1].tess = nullptr;
    res[0].cbufs = res[1].cbufs = block;
    CHECK(!SharesWriterCheck(draws, res, 0));
    CHECK(SharesWriterCheck(draws, res, 1));
    draws[1].pipeline_id = 2;
    CHECK(!SharesWriterCheck(draws, res, 1));
    draws[1].pipeline_id = 1;
    DrawTessInfo tess{};
    res[1].tess = &tess;
    CHECK(!SharesWriterCheck(draws, res, 1));
    res[1].tess = nullptr;
    res[0].cbufs = nullptr;
    CHECK(!SharesWriterCheck(draws, res, 1));

    std::vector<uint32_t> lists[4];
    for (uint32_t i = 0; i < 1027; ++i) lists[i < 7 ? 0 : i < 1026 ? 2 : 3].push_back(i);
    uint32_t next = 0;
    for (uint32_t lane = 0; lane < 4; ++lane) {
        uint32_t count = 0;
        VisitWriteCandidates(lists, 1027 * lane / 4, 1027 * (lane + 1) / 4,
            [&](const uint32_t* ids, uint32_t n) {
                for (uint32_t i = 0; i < n; ++i) CHECK(ids[i] == next++);
                count += n;
            });
        CHECK(count == 256 || count == 257);
    }
    CHECK(next == 1027);
    VisitWriteCandidates(lists, 0, 0, [](const uint32_t*, uint32_t) { CHECK(false); });
}

void CheckSnapshotDrawReads() {
    SnapshotDrawReads reads;
    reads.Begin(131, true);
    // Chunks finish out of order. Guest pointer fills must still execute in order.
    for (uint32_t i : {130u, 127u, 64u, 32u, 31u, 0u, 31u}) reads.AddFill(i);
    std::vector<size_t> seen;
    for (size_t i = reads.NextFill(0, 131); i < 131; i = reads.NextFill(i + 1, 131)) seen.push_back(i);
    CHECK((seen == std::vector<size_t>{0, 31, 32, 64, 127, 130}));
    reads.Begin(259, false, true);
    CHECK(reads.feedback.Next(0, 259) == 259);
    for (uint32_t di : {258u, 33u, 128u, 31u, 33u}) reads.feedback.Add(di);
    for (unsigned repeat = 0; repeat < 2; ++repeat) {
        seen.clear();
        for (size_t di = reads.feedback.Next(0, 259); di < 259; di = reads.feedback.Next(di + 1, 259))
            seen.push_back(di);
        CHECK((seen == std::vector<size_t>{31, 33, 128, 258}));
    }
    CHECK(reads.NextFill(12, 259) == 12);
    reads.Begin(33, true, true);
    CHECK(reads.feedback.Next(0, 33) == 33);
    reads.Begin(33, true);
    CHECK(reads.feedback.Next(1, 33) == 1);
    CHECK(reads.NextFill(0, 33) == 33);
    reads.Begin(33, false);
    for (uint32_t i = 0; i <= 33; ++i) CHECK(reads.NextFill(i, 33) == i);
    reads.Begin(0, true);
    CHECK(reads.NextFill(0, 0) == 0);
    for (unsigned mask = 0; mask < 8; ++mask) {
        CHECK(SnapshotDrawReads::NeedsBindings(mask & 1, mask & 2, mask & 4) == (mask != 0));
    }
}

void CheckBdaSpanOwnership() {
    using namespace mariachii::gpu::resolve_internal;
    BdaSpanDedupSlot table[4]{};
    std::vector<BdaSpanEntry> inputs, reduced, out;
    // Force collisions and repeated bindings at one address with changing
    // lengths, ordering and ring offsets. A full probe must retain the input.
    for (unsigned i = 0; i < 8192u; ++i) {
        const uint64_t va = 0x100000 + (i % 17u) * 32;
        const BdaSpanEntry sp{va, va + 32u * (1u + (i % 4u)), 0x900000 - i * 16u, 0u};
        inputs.push_back(sp);
        AddCbufSpan(reduced, table, 3, 1, sp);
    }
    CHECK(reduced.size() < inputs.size());
    for (auto priority : {1u, 2u}) {
        const BdaSpanEntry s{0x100047 + 6u * priority, 0x100099 - 4u * priority, 0xB00000, uint8_t(priority)};
        inputs.push_back(s);
        reduced.push_back(s);
    }
    MergePriorityBdaSpans(reduced, SIZE_MAX, out);
    for (uint64_t va = 0x100000; va < 0x100280; ++va) {
        const BdaSpanEntry* best = nullptr;
        for (const auto& s : inputs) {
            if (va < s.gva || va >= s.gend) continue;
            if (!best || s.prio > best->prio || (s.prio == best->prio &&
                (s.gva < best->gva || (s.gva == best->gva &&
                (s.gend > best->gend || (s.gend == best->gend && s.bda < best->bda)))))) best = &s;
        }
        unsigned hits = 0;
        for (const auto& s : out) {
            if (va < s.gva || va >= s.gend) continue;
            ++hits;
            CHECK(best && best->prio == s.prio && best->bda + va - best->gva == s.bda + va - s.gva);
        }
        CHECK(hits == unsigned(best != nullptr));
    }
    reduced.clear();
    AddCbufSpan(reduced, table, 3, 2, {0x100000, 0x100004, 12, 0});
    CHECK(reduced.size() == 1u && reduced[0].bda == 12u);
    for (unsigned i = 1; i <= 4096; ++i) {
        const uint64_t va = 0x200000 + i * 16u;
        reduced.push_back({va, va + 8, 4, 2});
    }
    MergePriorityBdaSpans(reduced, 4096, out);
    CHECK(out.size() == 4096 && out.front().prio == 2 && out.back().gva == 0x210000);
}

void CheckMergePriorityBdaSpans() {
    using mariachii::gpu::resolve_internal::BdaSpanEntry;
    using mariachii::gpu::resolve_internal::MergePriorityBdaSpans;
    std::vector<BdaSpanEntry> raw = {
        {0x1000ull, 0x5000ull, 0xA0001000ull, 0u}, // low prio base
        {0x2000ull, 0x4000ull, 0xB0002000ull, 1u}, // med prio hole punch
        {0x2800ull, 0x3000ull, 0xC0002800ull, 2u}, // high prio hole punch
        {0x3000ull, 0x3800ull, 0xC0003000ull, 2u}, // adjacent coalescible high prio
        {0x6000ull, 0x7000ull, 0xD0006000ull, 1u}, // equal prio overlap (smaller gva wins)
        {0x6400ull, 0x7800ull, 0xE0006400ull, 1u}, // loses on [0x6400, 0x7000), wins [0x7000, 0x7800)
        {0x8000ull, 0x8400ull, 0xF0008000ull, 1u}, // same prio & gva, shorter
        {0x8000ull, 0x8800ull, 0xF1008000ull, 1u}, // same prio & gva, longer -> wins whole span!
        {0x9000ull, 0x9000ull, 0x99990000ull, 2u}, // empty span ignored
    };
    std::vector<BdaSpanEntry> merged;
    MergePriorityBdaSpans(raw, 4096u, merged);
    // Expected intervals:
    //   [0x1000, 0x2000) -> 0xA0001000 (p=0)
    //   [0x2000, 0x2800) -> 0xB0002000 (p=1)
    //   [0x2800, 0x3800) -> 0xC0002800 (p=2, coalesced!)
    //   [0x3800, 0x4000) -> 0xB0003800 (p=1)
    //   [0x4000, 0x5000) -> 0xA0004000 (p=0)
    //   [0x6000, 0x7000) -> 0xD0006000 (p=1)
    //   [0x7000, 0x7800) -> 0xE0007000 (p=1)
    //   [0x8000, 0x8800) -> 0xF1008000 (p=1)
    const BdaSpanEntry exp[] = {
        {0x1000ull, 0x2000ull, 0xA0001000ull, 0u},
        {0x2000ull, 0x2800ull, 0xB0002000ull, 1u},
        {0x2800ull, 0x3800ull, 0xC0002800ull, 2u},
        {0x3800ull, 0x4000ull, 0xB0003800ull, 1u},
        {0x4000ull, 0x5000ull, 0xA0004000ull, 0u},
        {0x6000ull, 0x7000ull, 0xD0006000ull, 1u},
        {0x7000ull, 0x7800ull, 0xE0007000ull, 1u},
        {0x8000ull, 0x8800ull, 0xF1008000ull, 1u},
    };
    CHECK(merged.size() == (sizeof(exp) / sizeof(exp[0])));
    for (size_t i = 0u; i < merged.size(); ++i) {
        CHECK(merged[i].gva == exp[i].gva);
        CHECK(merged[i].gend == exp[i].gend);
        CHECK(merged[i].bda == exp[i].bda);
        CHECK(merged[i].prio == exp[i].prio);
    }
    // Randomized parity check vs brute-force per-byte priority painter (128 spans over 256 slots)
    std::vector<BdaSpanEntry> rand_in;
    uint32_t rng = 0x12345678u;
    auto next_u = [&]() { rng = rng * 1664525u + 1013904223u; return rng; };
    for (uint32_t i = 0u; i < 64u; ++i) {
        const uint64_t a = static_cast<uint64_t>(next_u() % 200u);
        const uint64_t len = 1ull + static_cast<uint64_t>(next_u() % 40u);
        const uint8_t p = static_cast<uint8_t>(next_u() % 3u);
        const uint64_t base = 0x50000000ull + static_cast<uint64_t>(i) * 0x10000ull;
        rand_in.push_back({a, a + len, base, p});
    }
    std::vector<BdaSpanEntry> sorted_ref = rand_in;
    std::sort(sorted_ref.begin(), sorted_ref.end(), [](const BdaSpanEntry& a, const BdaSpanEntry& b) {
        if (a.prio != b.prio) return a.prio > b.prio;
        if (a.gva != b.gva) return a.gva < b.gva;
        return (a.gend - a.gva) > (b.gend - b.gva);
    });
    std::vector<BdaSpanEntry> rand_out;
    MergePriorityBdaSpans(rand_in, 4096u, rand_out);
    for (uint64_t x = 0ull; x < 256ull; ++x) {
        uint64_t ref_bda = 0ull;
        uint8_t ref_prio = 255u;
        for (const auto& s : sorted_ref) {
            if (x >= s.gva && x < s.gend) { ref_bda = s.bda + (x - s.gva); ref_prio = s.prio; break; }
        }
        uint64_t got_bda = 0ull;
        uint8_t got_prio = 255u;
        for (const auto& s : rand_out) {
            if (x >= s.gva && x < s.gend) { got_bda = s.bda + (x - s.gva); got_prio = s.prio; break; }
        }
        CHECK(got_prio == ref_prio && got_bda == ref_bda);
    }
    // Truncation priority check: high-GVA prio=2 spans MUST survive ahead of low-GVA prio=0 spans
    // while keeping output strictly sorted by ascending gva.
    std::vector<BdaSpanEntry> trunc_in = {
        {0x1000ull, 0x1100ull, 0x10000ull, 0u},
        {0x2000ull, 0x2100ull, 0x20000ull, 0u},
        {0x3000ull, 0x3100ull, 0x30000ull, 0u},
        {0x4000ull, 0x4100ull, 0x40000ull, 0u},
        {0x5000ull, 0x5100ull, 0x50000ull, 0u},
        {0x9000ull, 0x9100ull, 0x90000ull, 2u},
        {0xA000ull, 0xA100ull, 0xA0000ull, 2u},
        {0xB000ull, 0xB100ull, 0xB0000ull, 2u},
    };
    std::vector<BdaSpanEntry> trunc_out;
    MergePriorityBdaSpans(trunc_in, 4u, trunc_out);
    CHECK(trunc_out.size() == 4u);
    CHECK(trunc_out[0].gva == 0x1000ull && trunc_out[0].prio == 0u);
    CHECK(trunc_out[1].gva == 0x9000ull && trunc_out[1].prio == 2u);
    CHECK(trunc_out[2].gva == 0xA000ull && trunc_out[2].prio == 2u);
    CHECK(trunc_out[3].gva == 0xB000ull && trunc_out[3].prio == 2u);

    // Scratch reuse check across dense -> small -> empty -> truncation calls (zero stale state).
    mariachii::gpu::BdaMergeScratch scratch;
    std::vector<BdaSpanEntry> reuse_out;
    std::vector<BdaSpanEntry> r_copy = rand_in;
    MergePriorityBdaSpans(r_copy, 4096u, reuse_out, scratch);
    CHECK(!reuse_out.empty());
    std::vector<BdaSpanEntry> small_in = raw;
    MergePriorityBdaSpans(small_in, 4096u, reuse_out, scratch);
    CHECK(reuse_out.size() == (sizeof(exp) / sizeof(exp[0])));
    for (size_t i = 0u; i < reuse_out.size(); ++i) {
        CHECK(reuse_out[i].gva == exp[i].gva && reuse_out[i].gend == exp[i].gend &&
              reuse_out[i].bda == exp[i].bda && reuse_out[i].prio == exp[i].prio);
    }
    std::vector<BdaSpanEntry> empty_in;
    MergePriorityBdaSpans(empty_in, 4096u, reuse_out, scratch);
    CHECK(reuse_out.empty());
    std::vector<BdaSpanEntry> trunc_in2 = trunc_in;
    MergePriorityBdaSpans(trunc_in2, 4u, reuse_out, scratch);
    CHECK(reuse_out.size() == 4u && reuse_out[1].gva == 0x9000ull && reuse_out[3].gva == 0xB000ull);
}

void CheckAmpereDmaPitchToBlNativeOrder() {
    constexpr uint64_t kMemSize = 0x00400000ull; // 4 MiB
    constexpr uint64_t kSrcGva = 0x100000ull;
    constexpr uint64_t kDstFullGva = 0x140000ull;
    constexpr uint64_t kDstSubGva = 0x180000ull;
    constexpr uint64_t kDstVolGva = 0x1C0000ull;
    constexpr uint64_t kLinSrcGva = 0x240000ull;
    std::vector<uint8_t> mem(kMemSize, 0x5Au);
    auto fe = std::make_unique<Stage1FrontEnd>();
    auto mapper = [](uint64_t gva, void* u) -> uint8_t* {
        auto* m = static_cast<std::vector<uint8_t>*>(u);
        return (gva >= 0x100000ull && gva < kMemSize) ? (m->data() + gva) : nullptr;
    };
    auto span_mapper = [](uint64_t gva, uint64_t* out_contig, void* u) -> uint8_t* {
        auto* m = static_cast<std::vector<uint8_t>*>(u);
        if (gva < 0x100000ull || gva >= kMemSize) {
            if (out_contig) *out_contig = 0ull;
            return nullptr;
        }
        if (out_contig) *out_contig = kMemSize - gva;
        return m->data() + gva;
    };
    fe->SetGpuVaMapper(mapper, &mem);
    fe->SetGpuVaSpanMapper(span_mapper, &mem);

    auto pkt = [](uint32_t subch, uint32_t m, uint32_t c, uint32_t mode = 1u) {
        return (mode << 29) | (c << 16) | (subch << 13) | m;
    };
    auto emit_p2bl = [&](std::vector<uint32_t>& pb, uint64_t src, uint64_t dst,
                         uint32_t dw_bytes, uint32_t dh, uint32_t dd,
                         uint32_t bh_log2, uint32_t bd_log2,
                         uint32_t copy_bytes, uint32_t lines, uint32_t dx_bytes, uint32_t dy) {
        pb.push_back(pkt(4u, 0x100u, 4u));
        pb.push_back(static_cast<uint32_t>(src >> 32));
        pb.push_back(static_cast<uint32_t>(src));
        pb.push_back(static_cast<uint32_t>(dst >> 32));
        pb.push_back(static_cast<uint32_t>(dst));
        pb.push_back(pkt(4u, 0x104u, 1u)); pb.push_back(dw_bytes); // pitch_in
        pb.push_back(pkt(4u, 0x106u, 2u)); pb.push_back(copy_bytes); pb.push_back(lines);
        pb.push_back(pkt(4u, 0x1C3u, 6u));
        pb.push_back((bh_log2 << 4) | (bd_log2 << 8));
        pb.push_back(dw_bytes);
        pb.push_back(dh);
        pb.push_back(dd);
        pb.push_back(0u);
        pb.push_back(dx_bytes | (dy << 16));
        pb.push_back(pkt(4u, 0x0C0u, 1u));
        // data_xfer=non-pipelined(1) | src_layout=pitch(1<<7) | multi_line(1<<9); dst_layout=BL(0<<8)
        pb.push_back((1u << 0) | (1u << 7) | (1u << 9));
    };
    auto contains = [](const std::vector<std::pair<uint64_t, uint64_t>>& v, uint64_t va, uint64_t sz) {
        for (const auto& r : v) {
            if (r.first <= va && r.first + r.second >= va + sz) return true;
        }
        return false;
    };
    auto overlaps = [](const std::vector<std::pair<uint64_t, uint64_t>>& v, uint64_t lo, uint64_t hi) {
        for (const auto& r : v) {
            if (r.first < hi && r.first + r.second > lo) return true;
        }
        return false;
    };

    // 1) Switch 2 (0xC7B5): 2D full, 2D subrect, and 3D volume CopyPitchToBlockLinear mark native_order_writes.
    //    Then a same-frame 1D linear DmaBufferCopy overwrites the middle of kDstFullGva and trims it cleanly.
    std::vector<uint32_t> pb;
    pb.push_back(pkt(4u, 0x000u, 1u)); pb.push_back(0x0000C7B5u);
    emit_p2bl(pb, kSrcGva, kDstFullGva, 128u, 16u, 1u, 1u, 0u, 128u, 16u, 0u, 0u);
    emit_p2bl(pb, kSrcGva, kDstSubGva, 128u, 16u, 1u, 1u, 0u, 64u, 8u, 0u, 0u);
    emit_p2bl(pb, kSrcGva, kDstVolGva, 64u, 8u, 2u, 0u, 1u, 64u, 8u, 0u, 0u);
    // 1D linear overwrite of [kDstFullGva + 0x200, kDstFullGva + 0x600)
    pb.push_back(pkt(4u, 0x100u, 4u));
    pb.push_back(static_cast<uint32_t>(kLinSrcGva >> 32));
    pb.push_back(static_cast<uint32_t>(kLinSrcGva));
    pb.push_back(static_cast<uint32_t>((kDstFullGva + 0x200ull) >> 32));
    pb.push_back(static_cast<uint32_t>(kDstFullGva + 0x200ull));
    pb.push_back(pkt(4u, 0x106u, 2u)); pb.push_back(0x400u); pb.push_back(1u);
    pb.push_back(pkt(4u, 0x0C0u, 1u));
    pb.push_back((1u << 0) | (1u << 7) | (1u << 8)); // src_layout=pitch | dst_layout=pitch (1D since line_count=1)

    fe->BeginFrame(0u);
    fe->SelectChannel(0);
    fe->ProcessPushbuffer(pb.data(), pb.size());
    fe->EndFrame();
    Stage1FrontEnd::FrameArena fa{};
    fe->ExchangeFrame(fa);
    CHECK(contains(fa.native_order_writes, kDstFullGva, 0x200u));
    CHECK(!overlaps(fa.native_order_writes, kDstFullGva + 0x200ull, kDstFullGva + 0x600ull));
    CHECK(contains(fa.native_order_writes, kDstFullGva + 0x600ull, 0x200u));
    CHECK(contains(fa.native_order_writes, kDstSubGva, 0x800u));
    CHECK(contains(fa.native_order_writes, kDstVolGva, 0x400u));

    // 2) Switch 1 Maxwell (0xB0B5): CopyPitchToBlockLinear must NOT mark native_order_writes.
    auto fe_mw = std::make_unique<Stage1FrontEnd>();
    fe_mw->SetGpuVaMapper(mapper, &mem);
    fe_mw->SetGpuVaSpanMapper(span_mapper, &mem);
    std::vector<uint32_t> pb_mw;
    pb_mw.push_back(pkt(4u, 0x000u, 1u)); pb_mw.push_back(0x0000B0B5u);
    emit_p2bl(pb_mw, kSrcGva, kDstFullGva, 128u, 16u, 1u, 1u, 0u, 128u, 16u, 0u, 0u);
    fe_mw->BeginFrame(0u);
    fe_mw->SelectChannel(0);
    fe_mw->ProcessPushbuffer(pb_mw.data(), pb_mw.size());
    fe_mw->EndFrame();
    Stage1FrontEnd::FrameArena fa_mw{};
    fe_mw->ExchangeFrame(fa_mw);
    CHECK(fa_mw.native_order_writes.empty());
    std::fprintf(stderr, "Ampere DMA CopyPitchToBlockLinear native-order tracking OK\n");
}

void CheckVbRangePageIndexPreSnapshot() {
    constexpr uint64_t kBase = 0x00200000ull;
    constexpr size_t kGuestSize = 0x00800000u; // 8 MiB
    std::vector<uint8_t> guest(kGuestSize, 0x11u);
    auto fe = std::make_unique<Stage1FrontEnd>();
    fe->Init(nullptr, 16u);
    fe->SetGpuVaMapper(
        [](uint64_t gva, void* u) -> uint8_t* {
            auto* mem = static_cast<std::vector<uint8_t>*>(u);
            if (gva < kBase || gva - kBase >= mem->size()) return nullptr;
            return mem->data() + (gva - kBase);
        },
        &guest);
    fe->SetGpuVaSpanMapper(
        [](uint64_t gva, uint64_t* out_contig, void* u) -> uint8_t* {
            auto* mem = static_cast<std::vector<uint8_t>*>(u);
            if (gva < kBase || gva - kBase >= mem->size()) {
                if (out_contig) *out_contig = 0ull;
                return nullptr;
            }
            const uint64_t off = gva - kBase;
            if (out_contig) *out_contig = mem->size() - off;
            return mem->data() + off;
        },
        &guest);
    auto pkt = [](uint32_t subch, uint32_t method, uint32_t count, uint32_t mode = 1u) {
        return (mode << 29) | (count << 16) | (subch << 13) | (method & 0xFFFu);
    };
    auto push_i2m = [&](std::vector<uint32_t>& pb, uint64_t dst, uint32_t val0, uint32_t val1) {
        pb.push_back(pkt(0u, 0x60u, 4u));
        pb.push_back(8u); // line_len
        pb.push_back(1u); // line_count
        pb.push_back(static_cast<uint32_t>(dst >> 32));
        pb.push_back(static_cast<uint32_t>(dst & 0xFFFFFFFFu));
        pb.push_back(pkt(0u, 0x6Cu, 1u, 4u)); // exec_upload linear=1
        pb.push_back(pkt(0u, 0x6Du, 2u, 3u)); // non-inc data_upload
        pb.push_back(val0);
        pb.push_back(val1);
    };

    // Case 1 & 2: 1000 draws in 64 KiB block 0x200000..0x20FFFF; draw 500 uses disjoint 1 KiB slot 0x204000,
    // all others use 0x200000. Disjoint I2M at 0x208000 triggers 0 snaps; overlapping I2M at 0x204000 snaps ONLY draw 500.
    {
        std::vector<uint32_t> pb;
        pb.push_back(pkt(0u, 0x700u, 4u)); // stream 0: stride=16, va=0x200000
        pb.push_back(16u | (1u << 12));
        pb.push_back(0u);
        pb.push_back(0x00200000u);
        pb.push_back(0u);
        for (uint32_t d = 0u; d < 1000u; ++d) {
            if (d == 500u) {
                pb.push_back(pkt(0u, 0x701u, 2u));
                pb.push_back(0u);
                pb.push_back(0x00204000u);
            } else if (d == 501u) {
                pb.push_back(pkt(0u, 0x701u, 2u));
                pb.push_back(0u);
                pb.push_back(0x00200000u);
            }
            pb.push_back(pkt(0u, 0x586u, 1u)); pb.push_back(4u); // DrawBegin = TRIANGLES
            pb.push_back(pkt(0u, 0x35Du, 1u)); pb.push_back(0u); // VertexFirst = 0
            pb.push_back(pkt(0u, 0x35Eu, 1u)); pb.push_back(3u); // VertexCount = 3
            pb.push_back(pkt(0u, 0x585u, 1u, 4u)); // DrawEnd
        }
        // Disjoint 1 KiB slot inside the exact same 64 KiB block: zero draws snapped.
        push_i2m(pb, 0x00208000ull, 0xAABBCCDDu, 0x11223344u);
        fe->BeginFrame();
        std::fill(guest.begin(), guest.end(), 0x22u);
        fe->ProcessPushbuffer(pb.data(), pb.size());
        CHECK(fe->DrawResourcesList().size() == 1000u);
        for (const auto& dr : fe->DrawResourcesList()) {
            CHECK(dr.vb_snap == nullptr);
        }
        // Verify fast 0x6D coalescing produced one contiguous 8-byte InlineBufferWrite copy.
        CHECK(fe->GpuCopies().size() == 1u);
        CHECK(fe->GpuCopies()[0].kind == mariachii::gpu::GpuCopyKind::InlineBufferWrite);
        CHECK(fe->GpuCopies()[0].dst_va == 0x00208000ull);
        CHECK(fe->GpuCopies()[0].copy_bytes == 8u);
        uint32_t got_w0 = 0u, got_w1 = 0u;
        std::memcpy(&got_w0, fe->InlineCopyData().data(), 4u);
        std::memcpy(&got_w1, fe->InlineCopyData().data() + 4u, 4u);
        CHECK(got_w0 == 0xAABBCCDDu && got_w1 == 0x11223344u);

        // Now write overlapping draw 500 at 0x204000; only draw 500 must be pre-snapshotted with old 0x22 bytes.
        std::vector<uint32_t> pb2;
        push_i2m(pb2, 0x00204000ull, 0x55667788u, 0x99AABBCCu);
        fe->ProcessPushbuffer(pb2.data(), pb2.size());
        for (size_t i = 0u; i < fe->DrawResourcesList().size(); ++i) {
            const auto& dr = fe->DrawResourcesList()[i];
            if (i == 500u) {
                CHECK(dr.vb_snap != nullptr && (dr.vb_snap->vb_mask & 1u) != 0u);
                CHECK(dr.vb_snap->vb_len[0] == 48u);
                CHECK(fe->DrawArenas().vb_presnap_data.data()[dr.vb_snap->vb_off[0]] == 0x22u);
            } else {
                CHECK(dr.vb_snap == nullptr);
            }
        }
        fe->EndFrame();
    }

    // Case 3: Folded instanced draw expansion + I2M write into expanded tail.
    {
        std::vector<uint32_t> pb;
        pb.push_back(pkt(0u, 0x700u, 4u)); // stream 0: stride=16, va=0x300000, div=1
        pb.push_back(16u | (1u << 12));
        pb.push_back(0u);
        pb.push_back(0x00300000u);
        pb.push_back(1u);
        pb.push_back(pkt(0u, 0x620u, 1u)); pb.push_back(1u); // instanced stream 0
        pb.push_back(pkt(0u, 0x35Eu, 1u)); pb.push_back(3u);
        // 1st instance at 0x300000..0x300010, then 200 subsequent instances -> expands past 0x300400 (1 KiB boundary).
        pb.push_back(pkt(0u, 0x586u, 1u)); pb.push_back(4u);
        pb.push_back(pkt(0u, 0x585u, 1u, 4u));
        for (uint32_t k = 0u; k < 200u; ++k) {
            pb.push_back(pkt(0u, 0x586u, 1u));
            pb.push_back((1u << 26) | 4u);
            pb.push_back(pkt(0u, 0x585u, 1u, 4u));
        }
        push_i2m(pb, 0x00300800ull, 0xDEADBEEFu, 0xCAFEBABEu);
        fe->BeginFrame();
        std::fill(guest.begin(), guest.end(), 0x33u);
        fe->ProcessPushbuffer(pb.data(), pb.size());
        CHECK(fe->DrawResourcesList().size() == 1u);
        CHECK(fe->Draws()[0].instance_count == 201u);
        const auto& dr = fe->DrawResourcesList()[0];
        CHECK(dr.vb_snap != nullptr && (dr.vb_snap->vb_mask & 1u) != 0u);
        CHECK(dr.vb_snap->vb_len[0] == 201u * 16u);
        CHECK(fe->DrawArenas().vb_presnap_data.data()[dr.vb_snap->vb_off[0] + 0x800u] == 0x33u);
        fe->EndFrame();
    }

    // Case 4: >= 4 MiB VB range triggers vb_pages_overflow_ fallback, still pre-snapshots overlapping write.
    {
        std::vector<uint32_t> pb;
        pb.push_back(pkt(0u, 0x700u, 4u)); // stride=256, va=0x400000
        pb.push_back(256u | (1u << 12));
        pb.push_back(0u);
        pb.push_back(0x00400000u);
        pb.push_back(0u);
        pb.push_back(pkt(0u, 0x620u, 1u)); pb.push_back(0u); // non-instanced
        pb.push_back(pkt(0u, 0x35Eu, 1u)); pb.push_back(17000u); // 17000 * 256 = 4,352,000 > 4 MiB
        pb.push_back(pkt(0u, 0x586u, 1u)); pb.push_back(4u);
        pb.push_back(pkt(0u, 0x585u, 1u, 4u));
        push_i2m(pb, 0x00400100ull, 0x13579BDFu, 0x2468ACE0u);
        fe->BeginFrame();
        std::fill(guest.begin(), guest.end(), 0x44u);
        fe->ProcessPushbuffer(pb.data(), pb.size());
        CHECK(fe->DrawResourcesList().size() == 1u);
        // Note: pre-snapshot caps individual slice at 4 MiB; write still marks or skips safely without crash.
        // Use a smaller non-overflow draw right after the overflow draw to confirm fallback scans all ranges!
        pb.clear();
        pb.push_back(pkt(0u, 0x700u, 4u));
        pb.push_back(16u | (1u << 12));
        pb.push_back(0u);
        pb.push_back(0x00500000u);
        pb.push_back(0u);
        pb.push_back(pkt(0u, 0x35Eu, 1u)); pb.push_back(3u);
        pb.push_back(pkt(0u, 0x586u, 1u)); pb.push_back(4u);
        pb.push_back(pkt(0u, 0x585u, 1u, 4u));
        push_i2m(pb, 0x00500000ull, 0x0F0E0D0Cu, 0x0B0A0908u);
        fe->ProcessPushbuffer(pb.data(), pb.size());
        CHECK(fe->DrawResourcesList().size() == 2u);
        const auto& dr2 = fe->DrawResourcesList()[1];
        CHECK(dr2.vb_snap != nullptr && (dr2.vb_snap->vb_mask & 1u) != 0u);
        CHECK(dr2.vb_snap->vb_len[0] == 48u);
        CHECK(fe->DrawArenas().vb_presnap_data.data()[dr2.vb_snap->vb_off[0]] == 0x44u);
        fe->EndFrame();
    }

    // Case 5: Lazy vb_range_pages_ indexing across an early pre-snapshot followed by a folded instanced draw
    // (including expansion AFTER an earlier pre-snapshot already indexed the initial range).
    {
        std::vector<uint32_t> pb;
        // Draw 0: non-instanced at 0x600000, immediately overlapped to trigger lazy indexing.
        pb.push_back(pkt(0u, 0x700u, 4u));
        pb.push_back(16u | (1u << 12));
        pb.push_back(0u);
        pb.push_back(0x00600000u);
        pb.push_back(0u);
        pb.push_back(pkt(0u, 0x620u, 1u)); pb.push_back(0u);
        pb.push_back(pkt(0u, 0x35Eu, 1u)); pb.push_back(3u);
        pb.push_back(pkt(0u, 0x586u, 1u)); pb.push_back(4u);
        pb.push_back(pkt(0u, 0x585u, 1u, 4u));
        push_i2m(pb, 0x00600000ull, 0x11112222u, 0x33334444u);

        // Draw 1: instanced at 0x700000 (stride=16), first instance emitted, then I2M hits an unrelated page
        // to force lazy indexing of Draw 1's initial [0x700000, 0x700010) range.
        pb.push_back(pkt(0u, 0x700u, 4u));
        pb.push_back(16u | (1u << 12));
        pb.push_back(0u);
        pb.push_back(0x00700000u);
        pb.push_back(0u);
        pb.push_back(pkt(0u, 0x620u, 1u)); pb.push_back(1u);
        pb.push_back(pkt(0u, 0x703u, 1u)); pb.push_back(1u);
        pb.push_back(pkt(0u, 0x35Eu, 1u)); pb.push_back(3u);
        pb.push_back(pkt(0u, 0x586u, 1u)); pb.push_back(4u);
        pb.push_back(pkt(0u, 0x585u, 1u, 4u));
        push_i2m(pb, 0x00600010ull, 0x55556666u, 0x77778888u);

        fe->BeginFrame();
        std::fill(guest.begin(), guest.end(), 0x55u);
        fe->ProcessPushbuffer(pb.data(), pb.size());

        // Draw 2: instanced at 0x720000, folded 200x after Draw 1's pre-snapshot already ran;
        // overwrite at +0x800 must lazily index Draw 2 and pre-snapshot its full expanded range.
        std::vector<uint32_t> pb2;
        pb2.push_back(pkt(0u, 0x700u, 4u));
        pb2.push_back(16u | (1u << 12));
        pb2.push_back(0u);
        pb2.push_back(0x00720000u);
        pb2.push_back(0u);
        pb2.push_back(pkt(0u, 0x620u, 1u)); pb2.push_back(1u);
        pb2.push_back(pkt(0u, 0x703u, 1u)); pb2.push_back(1u);
        pb2.push_back(pkt(0u, 0x35Eu, 1u)); pb2.push_back(3u);
        pb2.push_back(pkt(0u, 0x586u, 1u)); pb2.push_back(4u);
        pb2.push_back(pkt(0u, 0x585u, 1u, 4u));
        for (int i = 0; i < 200; ++i) {
            pb2.push_back(pkt(0u, 0x586u, 1u));
            pb2.push_back((1u << 26) | 4u);
            pb2.push_back(pkt(0u, 0x585u, 1u, 4u));
        }
        push_i2m(pb2, 0x00720800ull, 0xAABBCCDDu, 0xEEFF0011u);
        fe->ProcessPushbuffer(pb2.data(), pb2.size());
        CHECK(fe->DrawResourcesList().size() == 3u);
        const auto& dr0 = fe->DrawResourcesList()[0];
        CHECK(dr0.vb_snap != nullptr && (dr0.vb_snap->vb_mask & 1u) != 0u);
        CHECK(fe->DrawArenas().vb_presnap_data.data()[dr0.vb_snap->vb_off[0]] == 0x55u);
        const auto& dr2 = fe->DrawResourcesList()[2];
        CHECK(fe->Draws()[2].instance_count == 201u);
        CHECK(dr2.vb_snap != nullptr && (dr2.vb_snap->vb_mask & 1u) != 0u);
        CHECK(dr2.vb_snap->vb_len[0] == 201u * 16u);
        CHECK(fe->DrawArenas().vb_presnap_data.data()[dr2.vb_snap->vb_off[0] + 0x800u] == 0x55u);
        fe->EndFrame();
    }
    std::fprintf(stderr, "VbRangePageIndexPreSnapshot OK\n");
}

void CheckGeometryPlanFlattenMergedChildren() {
    mariachii::gpu::GeometryPlan plan;
    std::vector<mariachii::gpu::DrawPacket> draws(3u);
    plan.records.assign(3u, {});
    for (uint32_t i = 0u; i < 3u; ++i) {
        draws[i].pipeline_id = 1u;
        plan.records[i].vb_mask = 1u;
        plan.records[i].ib_dedup_slot = UINT16_MAX;
    }
    // Draw 0: root [0x1000, 0x1800)
    plan.records[0].vb_cpu[0] = 0x1000ull;
    plan.records[0].vb_bytes[0] = 0x800u;
    // Draw 1: overlapping child [0x1400, 0x1C00) -> merges into draw 0 root with parent_off=0x400
    plan.records[1].vb_cpu[0] = 0x1400ull;
    plan.records[1].vb_bytes[0] = 0x800u;
    // Draw 2: disjoint uncopied root [0x4000, 0x4200)
    plan.records[2].vb_cpu[0] = 0x4000ull;
    plan.records[2].vb_bytes[0] = 0x200u;

    plan.Build(draws);
    CHECK(plan.merged == 1u);
    const uint16_t s0 = plan.records[0].vb_dedup_slot[0];
    const uint16_t s1 = plan.records[1].vb_dedup_slot[0];
    const uint16_t s2 = plan.records[2].vb_dedup_slot[0];
    CHECK(s0 != UINT16_MAX && s1 != UINT16_MAX && s2 != UINT16_MAX);
    CHECK(plan.table[s1].parent_slot == s0 && plan.table[s1].parent_off == 0x400u);

    // Mark only root s0 as copied, leave s2 uncopied.
    plan.table[s0].host_off = 0xABCDEF00ull;
    plan.table[s0].copied = 1u;
    plan.table[s0].static_hit = 1u;

    plan.FlattenMergedChildren();
    CHECK(plan.table[s1].copied == 1u);
    CHECK(plan.table[s1].static_hit == 1u);
    CHECK(plan.table[s1].host_off == 0xABCDEF00ull + 0x400ull);
    // Original parent links remain intact for upload_dedup compatibility.
    CHECK(plan.table[s1].parent_slot == s0 && plan.table[s1].parent_off == 0x400u);
    // Uncopied root stays uncopied.
    CHECK(plan.table[s2].copied == 0u);
    // Verify radix sort with non-zero ctz(diff_bits) starting shift across 256 overlapping spans
    // including odd alignments and high-bit differences.
    {
        mariachii::gpu::GeometryPlan rp;
        constexpr uint32_t kN = 256u;
        std::vector<mariachii::gpu::DrawPacket> rd(kN);
        rp.records.assign(kN, {});
        uint64_t rng = 0xD1B54A32D192ED03ull;
        struct Exp { uint64_t lo, hi; };
        std::vector<Exp> exp_spans;
        exp_spans.reserve(kN);
        for (uint32_t i = 0u; i < kN; ++i) {
            rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
            // Force bit 0..2 always equal (odd base offset +3) and spread across high bits too.
            const uint64_t base = (i < 128u)
                ? (0x40000003ull + ((rng & 0x3FFu) << 8))
                : (0x180000003ull + ((rng & 0x1FFu) << 8));
            const uint32_t sz = 0x200u + static_cast<uint32_t>((rng >> 16) & 0x1F8u);
            rd[i].pipeline_id = 1u;
            rp.records[i].vb_mask = 1u;
            rp.records[i].ib_dedup_slot = UINT16_MAX;
            rp.records[i].vb_cpu[0] = base;
            rp.records[i].vb_bytes[0] = sz;
            exp_spans.push_back({base, base + sz});
        }
        rp.Build(rd);
        CHECK(rp.serial.empty());
        // Verify spans are strictly sorted and merged intervals cover every original span.
        for (size_t k = 1u; k < rp.spans.size(); ++k) {
            CHECK(rp.spans[k - 1u].cpu_va < rp.spans[k].cpu_va);
        }
        std::sort(exp_spans.begin(), exp_spans.end(),
                  [](const Exp& a, const Exp& b) { return a.lo < b.lo; });
        std::vector<Exp> exp_merged;
        for (const auto& s : exp_spans) {
            if (!exp_merged.empty() && s.lo < exp_merged.back().hi &&
                s.hi - exp_merged.back().lo <= 33554432ull) {
                if (s.hi > exp_merged.back().hi) exp_merged.back().hi = s.hi;
            } else {
                exp_merged.push_back(s);
            }
        }
        CHECK(rp.roots.size() == exp_merged.size());
        for (size_t k = 0u; k < exp_merged.size(); ++k) {
            const auto& root = rp.table[rp.roots[k]];
            CHECK(root.cpu_va == exp_merged[k].lo);
            CHECK(root.cpu_va + root.sz == exp_merged[k].hi);
        }
    }
    std::fprintf(stderr, "GeometryPlanFlattenMergedChildren OK\n");
}

void CheckCbufTemplateVersionStampAndRebind() {
    auto pkt = [](uint32_t subch, uint32_t m, uint32_t cnt, uint32_t mode = 1u) -> uint32_t {
        return (mode << 29) | (cnt << 16) | (subch << 13) | m;
    };
    auto fe = std::make_unique<Stage1FrontEnd>();
    std::vector<uint8_t> guest(4u * 1024u * 1024u, 0u);
    std::vector<uint8_t> ring(256u * 1024u, 0u);
    DeviceBumpBuffer ubo;
    ubo.InitHostMock(ring.data(), 0x500000000ull, ring.size());
    fe->Init(&ubo, 256u);
    fe->SetGpuVaMapper([](uint64_t gva, void* u) -> uint8_t* {
        auto& mem = *static_cast<std::vector<uint8_t>*>(u);
        return (gva >= kBase && gva - kBase < mem.size()) ? (mem.data() + (gva - kBase)) : nullptr;
    }, &guest);

    // Populate two VS shaders and three cbufs in guest RAM.
    const uint64_t vs_a = kBase + 0x10000ull;
    const uint64_t vs_b = kBase + 0x20000ull;
    const uint64_t fs_a = kBase + 0x30000ull;
    const uint64_t cb0 = kBase + 0x100000ull;
    const uint64_t cb1 = kBase + 0x110000ull;
    const uint64_t cb2 = kBase + 0x120000ull;
    const uint64_t cb3 = kBase + 0x130000ull;
    // VS hint: only slot 0 used (unrelated slot 3 binds must keep template reusable).
    uint32_t hint_mask[3] = {1u, 0u, 0u};
    uint32_t hint_sizes[3][18]{};
    hint_sizes[0][0] = 256u;
    fe->EnqueueShaderCbufHints(vs_a, fs_a, hint_mask, hint_sizes, 0ull);
    fe->EnqueueShaderCbufHints(vs_b, fs_a, hint_mask, hint_sizes, 0ull);

    auto push_prog = [&](std::vector<uint32_t>& pb, uint64_t vs, uint64_t fs) {
        // VS stage=1, base=0x800 + 1*0x10 = 0x810
        pb.push_back(pkt(0u, 0x810u, 1u)); pb.push_back(1u);
        pb.push_back(pkt(0u, 0x815u, 2u));
        pb.push_back(static_cast<uint32_t>(vs >> 32));
        pb.push_back(static_cast<uint32_t>(vs));
        // FS stage=5, base=0x800 + 5*0x10 = 0x850
        pb.push_back(pkt(0u, 0x850u, 1u)); pb.push_back(1u);
        pb.push_back(pkt(0u, 0x855u, 2u));
        pb.push_back(static_cast<uint32_t>(fs >> 32));
        pb.push_back(static_cast<uint32_t>(fs));
    };
    auto push_bind_cb = [&](std::vector<uint32_t>& pb, uint32_t slot, uint64_t gva, uint32_t sz) {
        pb.push_back(pkt(0u, 0x8E0u, 3u)); // size, addr_hi, addr_lo
        pb.push_back(sz);
        pb.push_back(static_cast<uint32_t>(gva >> 32));
        pb.push_back(static_cast<uint32_t>(gva));
        pb.push_back(pkt(0u, 0x904u, 1u)); // bind VS (stage=0) to slot
        pb.push_back(1u | (slot << 4));
    };
    auto push_draw = [&](std::vector<uint32_t>& pb) {
        pb.push_back(pkt(0u, 0x35Eu, 1u)); pb.push_back(3u);
        pb.push_back(pkt(0u, 0x586u, 1u)); pb.push_back(4u);
        pb.push_back(pkt(0u, 0x585u, 1u, 4u));
    };

    std::vector<uint32_t> pb;
    // Draw 0: VS_A with cb0 bound at slot 0 (populates cbuf_tpl_cache_ for VS_A).
    push_prog(pb, vs_a, fs_a);
    push_bind_cb(pb, 0u, cb0, 256u);
    push_draw(pb);
    // Draw 1: switch to VS_B (clears same_prog_ctx on next VS_A draw), bind unrelated slot 3 (bumps cbuf_ver_).
    push_prog(pb, vs_b, fs_a);
    push_bind_cb(pb, 3u, cb2, 256u);
    push_draw(pb);
    // Draw 2: switch back to VS_A — hits cbuf_tpl_cache_ with !same_ver, clean reuse stamps tpl.ver = cbuf_ver_.
    push_prog(pb, vs_a, fs_a);
    push_draw(pb);
    // Draw 3: switch to VS_B and back to VS_A — hits cbuf_tpl_cache_ with same_ver == true.
    push_prog(pb, vs_b, fs_a);
    push_draw(pb);
    push_prog(pb, vs_a, fs_a);
    push_draw(pb);
    // Draw 5: rebind USED slot 0 to cb1 — must invalidate template and record cb1 guest_va.
    push_bind_cb(pb, 0u, cb1, 256u);
    push_draw(pb);
    // Draw 6: switch to VS_B, rebind slot 0 to cb3, switch back to VS_A — must record cb3 guest_va.
    push_prog(pb, vs_b, fs_a);
    push_bind_cb(pb, 0u, cb3, 256u);
    push_draw(pb);
    push_prog(pb, vs_a, fs_a);
    push_draw(pb);

    fe->BeginFrame();
    fe->ProcessPushbuffer(pb.data(), pb.size());
    const auto& drs = fe->DrawResourcesList();
    CHECK(drs.size() == 8u);
    auto cb0_gva = [&](size_t di) -> uint64_t {
        CHECK(drs[di].cbufs != nullptr);
        CHECK((drs[di].cbufs->guest_mask[0] & 1u) != 0u);
        return drs[di].cbufs->Entry(0u, 0u).guest_va;
    };
    CHECK(cb0_gva(0u) == cb0);
    CHECK(cb0_gva(2u) == cb0);
    CHECK(cb0_gva(4u) == cb0);
    CHECK(cb0_gva(5u) == cb1);
    CHECK(cb0_gva(7u) == cb3);
    fe->EndFrame();
    std::fprintf(stderr, "CbufTemplateVersionStampAndRebind OK\n");
}
} // namespace

int main(int argc, char** argv) {
    if (argc == 2 && std::strcmp(argv[1], "--profile-words") == 0) {
        CheckPacketLoop(true);
        return 0;
    }
    if (argc == 3 && std::strcmp(argv[1], "--restore") == 0) {
        Fixture restored;
        restored.Load(argv[2]);
        restored.Release("after archive restore");
        return 0;
    }
    char root[] = "/tmp/mariachii-stage1-state-XXXXXX";
    CHECK(mkdtemp(root) != nullptr);
    const std::string file = std::string(root) + "/state.sol";
    if (argc == 2 && std::strcmp(argv[1], "--churn") == 0) {
        Fixture().Churn(file);
        CHECK(unlink(file.c_str()) == 0);
        CHECK(rmdir(root) == 0);
        return 0;
    }
    {
        Fixture control;
        control.Schedule();
        control.Release("uninterrupted");
    }
    {
        Fixture writer;
        writer.Schedule();
        writer.Save(file);
    }
    const pid_t child = fork();
    CHECK(child >= 0);
    if (child == 0) {
        execlp(argv[0], argv[0], "--restore", file.c_str(), static_cast<char*>(nullptr));
        _exit(127);
    }
    int status = 0;
    CHECK(waitpid(child, &status, 0) == child);
    if (WIFEXITED(status) && WEXITSTATUS(status) == 0) {
        Fixture().CheckScheduler();
        CHECK(Fixture().CheckChain(256u, file));
        CheckStorageHistory(file);
        Fixture().CheckSurfaceRings();
        Fixture().CheckProducerEpochs();
        Fixture().Churn(file);
    }
    CheckZetaFormatStencil();
    CheckMultiLayerClearSurface();
    CheckDrawCapacityOver16K();
    CheckStreamChanges();
    CheckUnregisteredVbSpans();
    CheckFoldedInstancedVbBloomHash();
    CheckAmpereDmaPitchToBlNativeOrder();
    CheckVerifiedIndirect();
    CheckPackedBind();
    CheckDirectDrawMacroShadowMask();
    CheckPacketLoop(false);
    CheckSkippedVertexSnapshots();
    CheckVbPointChecks();
    CheckWriterCoverage();
    CheckSnapshotDrawReads();
    CheckBdaSpanOwnership();
    CheckMergePriorityBdaSpans();
    CheckVbRangePageIndexPreSnapshot();
    CheckGeometryPlanFlattenMergedChildren();
    CheckCbufTemplateVersionStampAndRebind();
    CHECK(unlink(file.c_str()) == 0);
    CHECK(rmdir(root) == 0);
    CHECK(WIFEXITED(status) && WEXITSTATUS(status) == 0);
    return 0;
}
