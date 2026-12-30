// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include <ps5platform/memory.h>

namespace mariachii {
// Called only in the disposable TLS session. No synthetic capture callbacks or
// writes to the request counters. The guest supplies every presentation.
inline int SolSessionTest::GuestReport(const char* executable, int method, bool replay) {
    const auto nro = fs::canonical(executable).parent_path() / "ounce_roms/dm_scene_transition.nro";
    ui::MariachiiConfig cfg;
    const auto tag = "R0" + std::to_string(method);
    cfg.data_root = "native-session-" + std::to_string(method);
    cfg.profile = 2;
    cfg.sounds = false;
    const auto profile = cfg.ProfileRoot();
    CHECK(fs::create_directories(profile));
    std::ofstream(profile + "/.sol-disposable") << "disposable-profile-2\n";
    CHECK(DisposableRestoreProfile(cfg.data_root, 2));
    mariachii_host_reset_mock_pads();
    // Exercise a smaller host allocator alongside the real delayed frame.
    mariachii_host_set_dm_pool_bytes((method == 3 ? 1024ull : 4096ull) << 20);
    auto mem = std::make_unique<memory::GuestMemory>();
    CHECK(mem->Init());
    loader::NroEnvConfig env{};
    env.heap_override_va = kernel::Microkernel::HeapBaseVa();
    env.heap_override_size = 512ull << 20;
    const bool check_step = method == 1 && !replay;
    env.argv_str = check_step ? "dm_scene_transition.nro --menu-step" :
                   method == 2 ? "dm_scene_transition.nro --menu-controls" :
                   method == 4 ? "dm_scene_transition.nro --menu-audio" :
                   method == 3 ? "dm_scene_transition.nro --menu-hitch" :
                   method == 6 ? "dm_scene_transition.nro --menu-stall" :
                   method >= 4 ? "dm_scene_transition.nro --menu-quick" :
                                 "dm_scene_transition.nro --menu-frames";
    const auto loaded = loader::NroLoader::LoadFromFile(*mem, nro.c_str(), 32768, &env);
    CHECK(loaded.ok && loaded.is_ounce);
    auto jit = std::make_unique<cpu::A64Jit>();
    CHECK(jit->Init(mem->FastmemBase(), 128ull << 20));
    jit->SetGuestCounterHz(cpu::A64Jit::kSwitch2CounterHz);

    ui::test::Surface surface(nullptr, true);
    const auto* name = surface.vk.props.deviceName;
    const bool radv = std::strstr(name, "AMD") || std::strstr(name, "Radeon");
    shader::SetHostShaderProfile(radv ? 64 : (std::strstr(name, "llvmpipe") ? 8 : 32), radv);
    auto renderer = std::make_unique<ui::UiRenderer>();
    CHECK(renderer->Init(&surface.vk));
    auto recorder = std::make_unique<gpu::ParallelRecorder>();
    // Exercise console output allocation for Flicker, then run headless. No
    // swapchain is acquired. Check before the first GPU copy can touch probes.
    CHECK(!surface.vk.has_swapchain);
    surface.vk.has_swapchain = method == 2;
    CHECK(recorder->Init(&surface.vk));
    surface.vk.has_swapchain = false;
    CHECK(Pad::MatchesCaptureFormat(*recorder));
    CHECK(method != 2 || recorder->ReadbackFormat() == VK_FORMAT_B8G8R8A8_UNORM);
    recorder->SetForceReadback(true);
    recorder->SetOpenSourceDriver(true);
    auto stage = std::make_unique<gpu::Stage1FrontEnd>();
    stage->Init(&recorder->UboRing(), recorder->DescriptorStride());
    stage->SetRawPushbufCapture(true);
    stage->BeginFrame();
    auto dbg = std::make_unique<gpu::DebugControlState>();
    recorder->SetDebugState(dbg.get());
    auto k = std::make_unique<kernel::Microkernel>();
    CHECK(k->Init(jit.get(), mem->FastmemBase(), nullptr, stage.get(), recorder.get(), mem.get()));
    k->SetIsNro(true);
    k->SetProgramId(loaded.meta.program_id);
    auto& ipc = k->Ipc();
    ipc.SetDebugState(dbg.get());
    CHECK(PrepareQuickStorage(ipc, cfg));
    CHECK(ipc.SdmcDir() == profile + "/sdmc");
    ipc.SetHeadlessFastPresent(true);
    ipc.SetOunceHomebrewMode(true);
    ipc.SetSupportedLanguages(loaded.meta.supported_languages);
    (void)k->ConfigureHeapOverride(env.heap_override_size);
    ps5_memory_stats pool{};
    CHECK(ps5_memory_query(&pool));
    platform::UpdateCachedDmStats(pool.total_bytes, pool.free_bytes, pool.largest_bytes);
    std::printf("%s boot dm_free_mib=%llu total_mib=%llu\n", tag.c_str(),
                static_cast<unsigned long long>(pool.free_bytes >> 20),
                static_cast<unsigned long long>(pool.total_bytes >> 20));
    auto region = [&](uint64_t offset, uint64_t size, unsigned type, unsigned perm) {
        if (size) k->RegisterMemoryRegion(loaded.base_va + offset, (size + 4095) & ~4095ull, type, perm);
    };
    region(loaded.text_offset, loaded.text_size, 3, 5);
    region(loaded.ro_offset, loaded.ro_size, 3, 1);
    region(loaded.data_offset, uint64_t(loaded.data_size) + loaded.bss_size, 4, 3);
    using Nro = loader::NroLoader;
    k->RegisterMemoryRegion(Nro::kDefaultTlsVa, memory::kUnitSize, 12, 3);
    k->RegisterMemoryRegion(Nro::kDefaultEnvVa, memory::kUnitSize, 3, 5);
    k->RegisterMemoryRegion(Nro::kDefaultStackVa, Nro::kDefaultStackSize, 11, 3);
    cpu::CpuState st{};
    jit->InitState(st, 0, loaded.entry_pc, loaded.stack_top);
    st.tpidrro_el0 = loaded.tls_va;
    st.x[0] = loaded.env_context_va;
    st.x[1] = UINT64_MAX;
    st.x[30] = loaded.exit_trampoline_va;
    ui::PerfOverlay overlay;
    ipc.SetUiRuntimeConfig(cfg.buttons, cfg.stick_deadzone_pct, 0, &overlay, 0,
        [](void* ctx) { static_cast<kernel::Microkernel*>(ctx)->RequestStop(); }, k.get());
    const auto title = "Sol " + tag + " fixture";
    if (method == 5) {
        // A second invocation must report the saved game mapping, not the
        // controller's default layout or the note editor's button presses.
        QuickSession setup(*k, st, *recorder, *renderer, overlay, cfg, title, profile);
        auto prefs = setup.menu_.prefs;
        prefs.map.Assign(0, 1);
        prefs.custom = true;
        prefs.touch = ui::sol::Touch::Mouse;
        CHECK(setup.store_.SavePreferences(prefs));
    }
    QuickSession quick(*k, st, *recorder, *renderer, overlay, cfg, title, profile);
    CHECK(method != 5 || (quick.menu_.prefs.custom && quick.menu_.prefs.map.Source(1) == 0 &&
                          quick.menu_.prefs.map.Source(0) == 1 && quick.menu_.prefs.touch == ui::sol::Touch::Mouse));
    quick.surface_ = &surface;
    quick.SetDebugState(dbg.get());
    Buttons(0);
    CHECK(!Pad::PollShortcut(ipc, true));
    std::atomic<bool> done{false};
    std::thread guest([&] {
        k->RunGuestThread(st);
        done.store(true, std::memory_order_release);
    });
    struct Stop {
        kernel::Microkernel& k;
        std::thread& guest;
        ~Stop() {
            if (!guest.joinable()) return;
            k.RequestStop();
            k.ResumeGuest(1);
            guest.join();
        }
    } stop{*k, guest};

    const auto deadline = platform::NowNs() + 30000000000ull;
    auto input = [&](uint32_t buttons) {
        Buttons(buttons);
        if (!quick.Tick(platform::NowNs()) && !done.load(std::memory_order_acquire)) ipc.TickVsync();
    };
    const uint64_t marker = method == 3 ? 3 : 1;
    uint64_t presented = 0, previous = 0;
    while (presented < marker && !done.load() && platform::NowNs() < deadline) {
        input(0);
        pthread_mutex_lock(&dbg->mtx);
        const uint64_t completed = dbg->last_status.present_num;
        pthread_mutex_unlock(&dbg->mtx);
        if (completed > presented) {
            CHECK(completed == presented + 1);
            const auto observed = platform::NowNs();
            Pad::HeadlessFrameDone(ipc, completed, observed);
            std::printf("%s guest present=%llu interval_us=%llu\n", tag.c_str(),
                        static_cast<unsigned long long>(completed),
                        static_cast<unsigned long long>(previous ? (observed - previous) / 1000 : 0));
            previous = observed;
            presented = completed;
        }
        ::usleep(500);
    }
    CHECK(presented == marker && ipc.PresentCount() == marker && !done.load());
    // Match the receipt against the sample available at pause. The NRO
    // allocates additional pages between bootstrap and the first frame.
    uint64_t latest_free = 0;
    CHECK(ps5_memory_query(&pool) && platform::GetCachedDmStats(&latest_free));
    std::printf("%s guest dm_free_mib=%llu total_mib=%llu measured_free_mib=%llu\n", tag.c_str(),
                static_cast<unsigned long long>(latest_free >> 20),
                static_cast<unsigned long long>(pool.total_bytes >> 20),
                static_cast<unsigned long long>(pool.free_bytes >> 20));
    Buttons(ui::MariachiiConfig::QuitHotkeyButtonMask(0));
    CHECK(!Pad::PollShortcut(ipc) && ipc.QuickRequested());
    surface.output = cfg.data_root;
    const auto requested = platform::NowNs();
    const auto frames_before = ipc.OutputCounters().TotalFramesOutput();
    quick.Tick(requested);
    std::printf("%s menu_requested_ns=%llu audio_frames=%llu..%llu\n", tag.c_str(),
                static_cast<unsigned long long>(requested), static_cast<unsigned long long>(frames_before),
                static_cast<unsigned long long>(ipc.OutputCounters().TotalFramesOutput()));
    while (!quick.visible_ && !done.load() && platform::NowNs() < deadline) {
        input(0);
        ::usleep(1000);
    }
    CHECK(quick.visible_ && quick.have_display_ && k->Frozen() && ipc.PresentCount() == marker);
    std::printf("menu_cost %s retry=0 request_to_view_ms=%.3f\n", tag.c_str(), (platform::NowNs() - requested) / 1e6);
    auto tap = [&](unsigned index) { input(0); input(ui::PadMap::masks[index]); };
    CHECK(!Send(quick, *dbg, method, nullptr, false, tap, input, replay));
    CHECK(!done.load() && k->Frozen() && ipc.PresentCount() == marker +
          (method == 4 ? 60u : replay ? method == 2 ? 6u : 1u : 0u));
    if (check_step) {
        using ui::sol::Page;
        auto& menu = quick.menu_;
        const auto original = quick.view_.Original().rgba;
        const auto flips = recorder->AcceptedPresents();
        tap(1); // Back from Delivery to the report picker.
        CHECK(menu.page == Page::ReportBug && menu.focus == 0);
        for (unsigned i = 0; i < 4; ++i) tap(13);
        CHECK(menu.focus == 4);
        tap(2); // Frame inputs
        CHECK(menu.page == Page::StepInputs && !menu.focus);
        for (unsigned i = 0; i < 3; ++i) {
            tap(15);
            tap(13);
        }
        tap(0);
        tap(1);
        CHECK(menu.page == Page::ReportBug && menu.focus == 4 && menu.SelectedInputs().Mask() == 0x4001);
        tap(0);
        const auto stop_at = platform::NowNs() + 4000000000ull;
        while (quick.step_at_ && !done.load() && platform::NowNs() < stop_at) {
            input(0);
            ::usleep(1000);
        }
        CHECK(!done.load() && quick.visible_ && quick.have_display_ && k->Frozen() && !quick.step_at_ &&
              !ipc.StepPending() && ipc.PresentCount() == marker + 1 &&
              recorder->AcceptedPresents() == flips && quick.has_step_input_ &&
              quick.last_step_input_.Mask() == 0x4001 && quick.incident_.paused_present_id == marker + 1);
        const auto& advanced = quick.view_.Original().rgba;
        const size_t middle = (540 * 1920 + 960) * 4;
        CHECK(advanced.size() == original.size() && advanced != original && advanced[middle] == 32 &&
              advanced[middle + 1] == 17 && advanced[middle + 2] == 32);
        std::puts("PASS Step with guest-checked inputs, new thumbnail, one offscreen present and no game flip");
    }
    // Delivery never resumes a game. Resume explicitly after all checks so
    // the producer can verify neutral controls and exit.
    quick.Execute(ui::sol::Action::Resume, platform::NowNs());
    CHECK(!k->Frozen() && !quick.have_display_ && !quick.visible_ && !ipc.StepPending());
    const auto exit_deadline = platform::NowNs() + 30000000000ull;
    while (!done.load(std::memory_order_acquire) && platform::NowNs() < exit_deadline) {
        input(0);
        ::usleep(2000);
    }
    std::printf("%s after resume presented=%llu exited=%d\n", tag.c_str(),
                static_cast<unsigned long long>(ipc.PresentCount()), k->GuestExitedProcess());
    CHECK(done.load() && k->GuestExitedProcess() &&
          ipc.PresentCount() == marker + (check_step ? 2u : method == 4 ? 61u : method == 2 ? 7u : 6u));
    guest.join();
    quick.Close();
    quick.SetDebugState(nullptr);
    k->Shutdown();
    recorder->Shutdown();
    renderer->Shutdown();
    mariachii_host_reset_mock_pads();
    jit->Shutdown();
    mem->Shutdown();
    std::printf("PASS %s live guest, paused at present %llu, explicit resume after Delivery, clean exit\n",
                tag.c_str(), static_cast<unsigned long long>(marker));
    return 0;
}
} // namespace mariachii
