// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include "kernel/microkernel.h"
#include "src/live_state_backend.h"

#include <cstdio>
#include <filesystem>
#include <fstream>

namespace mariachii {
// The QA driver owns a new disposable SD tree. No live profile or console
// configuration is used. The comparison runs in a different process.
struct LiveVulkanPlayback {
    std::unique_ptr<LiveStateSession> session;
    cpu::CpuState* main = nullptr;
    std::string slot;
    bool completed = false;
    std::string route;
    std::string fixture;
    std::filesystem::path progress;
    ui::sol::Store store;
    ui::sol::Menu menu;
    uint64_t stop_at = 2;

    bool SetPosition(const char* value) const {
        if (!DisposableRestoreProfile(fixture, 2)) return false;
        std::ofstream file(progress, std::ios::binary);
        file << value;
        file.close();
        return bool(file);
    }

    bool SelectRestore(kernel::Microkernel& k, std::string& error) {
        using namespace ui::sol;
        const auto backend = session->MakeQuickBackend();
        auto ready = [&] {
            return k.Frozen() && !k.StopRequested() && DisposableRestoreProfile(fixture, 2);
        };
        if (!store.SyncSlots(menu, backend.identity.title, backend.expected_schema, nullptr, nullptr,
                             backend.identity, backend.expected_flags)) return false;
        menu.states_available = backend.Valid();
        menu.restore_allowed = ready();
        uint64_t now = 1000;
        menu.Open(now, 68, false);
        auto tap = [&](unsigned index) {
            menu.Tick(now += 20, {});
            return menu.Tick(now += 20, Input{ui::PadMap::masks[index]});
        };
        constexpr unsigned cross = 0, down = 13, right = 15;
        tap(down);
        tap(right);
        if (tap(cross) != Action::None || menu.page != Page::Load || menu.slot != 0 ||
            tap(cross) != Action::None || menu.page != Page::Confirm || menu.focus != 0 ||
            menu.confirm != Action::Load) return false;
        tap(down);
        if (!Confirmed(menu, Action::Load) || tap(cross) != Action::Load) return false;
        return StageQuickRestore(backend, store, menu, Action::Load, error, ready,
                                 [](const char*, float, float) {});
    }

    bool ResumeMenu(kernel::Microkernel& k, bool park, std::string& error) {
        using namespace ui::sol;
        const auto backend = session->MakeQuickBackend();
        auto ready = [&] {
            return k.Frozen() && !k.StopRequested() && DisposableRestoreProfile(fixture, 2);
        };
        if (!store.SyncSlots(menu, backend.identity.title, backend.expected_schema, nullptr, nullptr,
                             backend.identity, backend.expected_flags)) return false;
        menu.states_available = backend.Valid();
        menu.restore_allowed = ready();
        uint64_t now = 1000;
        menu.Open(now, 68, !park);
        auto tick = [&](unsigned delta, unsigned button = 32) {
            return menu.Tick(now += delta, Input{button < 16 ? ui::PadMap::masks[button] : 0u});
        };
        auto tap = [&](unsigned button) {
            tick(20);
            return tick(20, button);
        };
        constexpr unsigned cross = 0, tools = 5, down = 13, up = 12;
        if (!park) {
            if (!menu.QuickResume() || menu.page != Page::Continue || tap(cross) != Action::Continue) return false;
            return StageQuickRestore(backend, store, menu, Action::Continue, error, ready,
                                     [](const char*, float, float) {});
        }
        if (menu.QuickResume() || menu.resume.Occupied()) return false;
        tap(tools);
        for (unsigned i = 0; i < 5 && menu.focus != 5; ++i) tap(down);
        if (menu.page != Page::Tools || menu.focus != 5) return false;
        tap(cross);
        if (!menu.QuickResume() || !store.SavePreferences(menu.prefs)) return false;
        tap(tools);
        tap(up);
        tap(cross);
        if (menu.page != Page::Quit || menu.focus != 0) return false;
        tap(down);
        if (tap(cross) != Action::None || tick(899, cross) != Action::None ||
            tick(1, cross) != Action::Quit) return false;
        return SaveResumeForExit(backend, store, menu, {3, 68, {}}, error, ready, [] {});
    }

    bool Claim(kernel::Microkernel& k) {
        const bool resume = route == "continue";
        bool rejected = false;
        std::string path, error;
        if (resume) {
            if (!k.FreezeQuiescentAtBoot(*main)) return false;
            const bool staged = ResumeMenu(k, false, error);
            k.UnfreezeQuiescentAtBoot();
            if (!staged) return false;
        }
        if (!ClaimQuickRestore(store, true, path, rejected) || rejected ||
            path != (resume ? store.ResumePath() : slot)) return false;
        const auto selected = store.ClaimedVersion(path);
        if (selected.size <= 0 || !session->RestoreFromFile(path, &error, &selected) ||
            session->RestoredGameMs() != (resume ? 68u : 34u) ||
            k.Ipc().PresentCount() != (resume ? 4u : 2u)) {
            std::fprintf(stderr, "sol-vulkan: rejected %s %s\n", route.c_str(), error.c_str());
            return false;
        }
        std::ifstream file(progress, std::ios::binary);
        std::string value;
        std::getline(file, value);
        if (value != (resume ? "resume position" : "A")) return false;
        if (!resume && !store.FinishPendingLoad(path, true)) return false;
        if (ui::sol::handoff::Version(path) != selected) return false;
        completed = true;
        return true;
    }

    bool Finish(bool presented) {
        if (!completed || !presented) return false;
        return route != "continue" || store.FinishPendingLoad(store.ResumePath(), true);
    }

    bool Init(memory::GuestMemory& mem, kernel::Microkernel& k, cpu::CpuState& st,
              gpu::ParallelRecorder& recorder, gpu::Stage1FrontEnd& stage,
              const std::string& sd, const std::string& mode) {
        if (mode.empty()) return true;
        namespace fs = std::filesystem;
        route = mode;
        const bool journey = mode == "select" || mode == "load" || mode == "park" || mode == "continue";
        fixture = (fs::path(sd) / "sol-journey").string();
        if (journey && !DisposableRestoreProfile(fixture, 2)) return false;
        const auto root = journey ? fs::path(fixture) / "profiles/2" : fs::path(sd) / "sol-checkpoint";
        std::error_code ec;
        if ((mode == "save" && !fs::create_directory(root, ec)) ||
            !fs::is_directory(fs::symlink_status(root, ec)) || ec) return false;
        // Keep the archive and ordinary save backups outside the guest's SD mount.
        const auto mount = journey ? root / "sdmc" : fs::path(sd) / "guest";
        fs::create_directory(mount, ec);
        if (ec || !fs::is_directory(fs::symlink_status(mount, ec)) || ec) return false;
        k.Ipc().SetSdmcDir(mount.c_str());
        if (mount.string() != k.Ipc().SdmcDir()) return false;
        ui::SaveStore saves(root.string(), k.ProgramId());
        if (journey) {
            if (!store.Open(root.string(), k.ProgramId(), menu, fixture)) return false;
            progress = fs::path(saves.LivePath()) / "position.dat";
            if (mode == "select" && (!fs::create_directories(saves.LivePath(), ec) || ec)) return false;
        }
        if (!k.Ipc().SetSaveDirectory(saves.LivePath().c_str())) return false;
        session = std::make_unique<LiveStateSession>();
        if (!session->Init(mem, k, st, &recorder, &stage, root.string(), 2,
                           k.ProgramId(), k.ProgramId())) return false;
        main = &st;
        if (journey) {
            slot = store.SlotPath(0);
            if (mode == "park") {
                stop_at = 4;
                return true;
            }
            return mode == "select" || Claim(k);
        }
        slot = (root / "state.sol").string();
        if (mode == "save") return true;
        std::string error;
        completed = session->PrepareLoad(slot, &error) && session->RestoreFromFile(slot, &error) &&
                    session->RestoredGameMs() == 34 && k.Ipc().PresentCount() == 2;
        if (!completed) std::fprintf(stderr, "sol-vulkan: restore failed %s\n", error.c_str());
        return completed;
    }

    void Tick(kernel::Microkernel& k) {
        if (!session || completed || k.StopRequested()) return;
        auto& ipc = k.Ipc();
        if (ipc.PresentCount() < stop_at) return;
        if (!k.Pausing()) k.RequestPause();
        if (!k.TryFreeze(*main)) return;
        ipc.SetPlayback(0);
        if (!ipc.TakeDisplay()) return;
        std::string error;
        state::Preview meta;
        const bool handoff = stop_at == 4;
        bool ok = ipc.PresentCount() == stop_at;
        if (route == "park") {
            ok = ok && SetPosition("resume position") && ResumeMenu(k, true, error);
        } else if (handoff) {
            ok = ok && route == "select" && SetPosition("new position B") && SelectRestore(k, error);
        } else {
            ok = ok && (route != "select" || SetPosition("A")) &&
                 session->SaveToFile(slot, {1, 34, {}}, &error) &&
                 session->VerifyFile(slot, meta, &error) && meta.game_ms == 34;
        }
        completed = ok && (route == "save" || handoff);
        if (ok && !completed) stop_at = 4;
        ipc.ReleaseDisplay(1, false);
        if (handoff || !ok) {
            if (!ok) std::fprintf(stderr, "sol-vulkan: stage %s failed %s\n", route.c_str(), error.c_str());
            k.RequestStop();
        } else {
            ipc.SetPlayback(1);
            k.ResumeGuest(1);
        }
    }
};
} // namespace mariachii
