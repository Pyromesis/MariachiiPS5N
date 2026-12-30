// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include "src/quick_transaction.h"
#include "ui/quick_view.h"
#if defined(MARIACHII_TESTER_BUILD) && !defined(MARIACHII_PUBLIC_BUILD)
#include "src/report_capture.h"
#endif
#include <array>
#include <atomic>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace mariachii {
#ifdef MARIACHII_HOST_BUILD
namespace ui::test { struct Surface; }
#endif
namespace cpu {
struct CpuState;
}
namespace gpu {
class ParallelRecorder;
struct DebugControlState;
}
namespace kernel {
class Microkernel;
class IpcHle;
} // namespace kernel
namespace ui {
struct MariachiiConfig;
class PerfOverlay;
} // namespace ui

// Run before any guest service opens storage. Ordinary profiles retain their existing SD mount.
bool PrepareQuickStorage(kernel::IpcHle& ipc, const ui::MariachiiConfig& cfg);

// The display ticker is the only owner. It can take the renderer only after
// the guest dispatchers, blocking services and GPU worker all acknowledge.
class QuickSession {
public:
    using StateBackend = mariachii::StateBackend;

    QuickSession(kernel::Microkernel& kernel, cpu::CpuState& main, gpu::ParallelRecorder& recorder,
                 ui::UiRenderer& renderer, ui::PerfOverlay& overlay, const ui::MariachiiConfig& config,
                 const std::string& title, const std::string& path);
    void SetStateBackend(StateBackend backend);
    void SetDebugState(gpu::DebugControlState* dbg) { dbg_state_ = dbg; }
    bool WantsSoftRestart() const { return soft_restart_pending_.load(std::memory_order_acquire); }
    bool ConsumePendingRestore(bool requested, std::string& out_path, bool& rejected);
    ui::sol::handoff::FileVersion ClaimedVersion(const std::string& path) const {
        return store_.ClaimedVersion(path);
    }
    bool FinishPendingRestore(const std::string& path, bool success, uint64_t restored_game_ms);
    // The launcher reads this after joining the ticker and closing the session.
    bool RestoreUnconfirmed() const { return restore_started_ && !restore_picture_.shown; }
    bool CheckResumeOnBoot(uint64_t now);
    bool Tick(uint64_t now);
    void Close();

private:
#ifdef MARIACHII_HOST_BUILD
    friend struct SolSessionTest;
    ui::test::Surface* surface_ = nullptr;
#endif
    ui::GameBackdrop PauseSource() const;
    bool PresentMenu();
    unsigned Speed() const;
    void Release(unsigned rate, unsigned steps);
    void Open();
    void Execute(ui::sol::Action action, uint64_t now);
    void Feedback();
    bool Persist();
    bool RestorePermitted() const;
    bool PersistBeforeLeaving();
    void RefreshSlots();
    void FinishDisplayedRestore();
    bool FinalizeSource(const std::string& path, bool success);
    bool AbortPause(uint64_t now, const char* reason = nullptr);
    void SampleSpeed(uint64_t now);
    void DrawBusyProgress(const char* title, const char* detail, float progress, bool force = false);
    state::Preview MakePreview(uint64_t created, uint64_t game_ms) const;

    kernel::Microkernel& kernel_;
    kernel::IpcHle& ipc_;
    cpu::CpuState& main_;
    gpu::ParallelRecorder& recorder_;
    ui::UiRenderer& renderer_;
    ui::PerfOverlay& overlay_;
    std::string title_;
    std::string data_root_;
    unsigned profile_ = 0;
    uint64_t picture_id_ = 0;
    std::string handoff_message_;
    std::string deferred_source_;
    RestorePicture restore_picture_{};
    bool restore_started_ = false;
    bool handoff_warning_ = false;
    ui::sol::Menu menu_;
    ui::sol::Store store_;
    ui::sol::View view_;
    StateBackend backend_{};
    gpu::DebugControlState* dbg_state_ = nullptr;
#if defined(MARIACHII_TESTER_BUILD) && !defined(MARIACHII_PUBLIC_BUILD)
    void RefreshReport(bool check_disk);
    void SubmitReport(platform::tester::BugReportRequest&& req);
    void CaptureIncident(uint64_t now);
    void PrepareReplay(uint64_t now);
#ifdef MARIACHII_HOST_BUILD
    bool recorded_fixture_ = false;
    bool VerifyReplayOffscreen(uint64_t expected) const;
#endif
    void FinishReplay(bool valid_step);
    void DropReplay();
    void PollReport(uint64_t now);
    std::unique_ptr<platform::tester::BugReportRequest> replay_;
    uint64_t replay_start_ = 0;
    unsigned replay_remaining_ = 0;
    bool refresh_picture_ = false;
    BugCaptureCoordinator bug_capture_{};
    ReportIncident incident_{};
    std::vector<int16_t> audio_attachment_;
    ui::sol::StepInput last_step_input_{};
    bool has_step_input_ = false;
    void DetachAudio();
    platform::tester::TesterConfig report_config_{};
#endif
    std::array<std::vector<int16_t>, 8> sounds_;
    unsigned volume_ = 70, failures_ = 0;
    uint64_t storage_key_ = 0, started_ = 0, played_ = 0, step_at_ = 0, requested_ = 0, last_count_ = 0,
             last_sample_ = 0, last_busy_draw_ns_ = 0;
    uint64_t display_at_ = 0, step_present_ = 0, step_flip_ = 0, abort_warning_ = 0;
    bool aborting_ = false;
    float baseline_ = 0;
    bool persist_warned_ = false;
    std::atomic<bool> soft_restart_pending_{false};
    bool have_display_ = false, visible_ = false, sleeping_ = false, opening_ = false;
};
} // namespace mariachii
