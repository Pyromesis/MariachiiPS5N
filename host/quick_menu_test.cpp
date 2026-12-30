// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "gpu/debug_server.h"
#include "platform/ps5/log.h"
#include "src/quick_session.h"
#include "ui/frontend.h"
#include "ui/quick_menu.h"
#include "ui/quick_store.h"

#include <algorithm>
#include <arpa/inet.h>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <future>
#include <memory>
#include <netinet/in.h>
#include <string>
#include <sys/socket.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include <vector>

using namespace mariachii;
using namespace mariachii::gpu;
using namespace mariachii::platform::tester;
using namespace mariachii::ui;
using namespace mariachii::ui::sol;

#ifdef MARIACHII_CAPTURE_IO_TEST
// Stop one real 1 MiB replay write. Never affect the marker or client requests.
static std::atomic<int> stall_replay_write{0};
extern "C" ssize_t __real_write(int fd, const void* data, size_t count);
extern "C" ssize_t __wrap_write(int fd, const void* data, size_t count) {
    int armed = 1;
    if (count == (1u << 20) && stall_replay_write.compare_exchange_strong(armed, 2)) {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
        while (stall_replay_write == 2 && std::chrono::steady_clock::now() < deadline) ::usleep(500);
        int stalled = 2;
        stall_replay_write.compare_exchange_strong(stalled, 3);
    }
    return __real_write(fd, data, count);
}
#endif

namespace {

void Check(bool ok, const char* why) {
    if (!ok) {
        std::fprintf(stderr, "tester quick menu check failed: %s\n", why);
        std::exit(1);
    }
}

constexpr uint32_t kCross = 0x4000u;
constexpr uint32_t kBack = 0x2000u;
constexpr uint32_t kUp = 0x10u;
constexpr uint32_t kDown = 0x40u;

UiBitmap MakeSolidBitmap(uint32_t w, uint32_t h, uint8_t r, uint8_t g, uint8_t b, uint8_t a = 255u) {
    UiBitmap bmp{w, h, {}};
    bmp.rgba.resize(static_cast<size_t>(w) * h * 4u);
    for (size_t i = 0; i < static_cast<size_t>(w) * h; ++i) {
        bmp.rgba[4u * i + 0u] = r;
        bmp.rgba[4u * i + 1u] = g;
        bmp.rgba[4u * i + 2u] = b;
        bmp.rgba[4u * i + 3u] = a;
    }
    return bmp;
}

void TestReportBugMenuNavigation() {
    static_assert(std::size(kPageTitles) == static_cast<size_t>(Page::StepInputs) + 1u,
                  "kPageTitles must stay aligned with enum class Page");
    Check(std::strcmp(kPageTitles[static_cast<size_t>(Page::ReportBug)], "Report Bug") == 0,
          "ReportBug title entry");

    Menu m;
    uint64_t t = 1000u;
    auto tick = [&](uint32_t held, int delay_ms = 20) {
        t += static_cast<uint64_t>(delay_ms);
        Input in{held};
        in.connected = true;
        return m.Tick(t, in);
    };
    auto tap = [&](uint32_t held) {
        const Action a = tick(held);
        tick(0u);
        return a;
    };

    m.Open(t, 5000u, false);
    Check(m.page == Page::Main, "starts on Main");
    Check(m.Count() == 11, "Main has 11 entries under MARIACHII_TESTER_BUILD");
    Check(m.Enabled(9) && m.Enabled(10), "Report Bug and Quit enabled even without save states");
    tick(0u);

    // Up wraps from 0 -> 10 (Quit to Launcher), confirming Quit shifted to index 10.
    tap(kUp);
    Check(m.focus == 10, "index 10 is last row on Main");
    tap(kCross);
    Check(m.page == Page::Quit, "index 10 opens Quit confirmation");
    tap(kBack);
    Check(m.page == Page::Main, "back returns to Main");

    // Up from 10 -> 9 (Report Bug), Cross pushes Page::ReportBug.
    m.Change(Page::Main, 9);
    Check(m.focus == 9, "focus at Report Bug row");
    tap(kCross);
    Check(m.page == Page::ReportBug, "row 9 opens Page::ReportBug");
    Check(m.Count() == 5, "ReportBug has 4 cards + Step 1 Frame");
    for (int i = 0; i < 5; ++i) {
        Check(m.Enabled(i), "ReportBug item enabled");
    }

    auto reviewed = [&](Action action, int symptom = 0) {
        Check(tap(kCross) == Action::None && m.page == Page::ReportReview && m.focus != 4,
              "selecting a card reveals evidence before sending anything");
        if (action == Action::ReportAudioSoftlock) {
            for (int i = 0; i < symptom; ++i) tap(0x20);
            Check(m.symptom == symptom, "distinct symptom from the same card");
        }
        if (action == Action::ReportFlicker || (action == Action::ReportAudioSoftlock && !symptom)) {
            const bool flicker = action == Action::ReportFlicker;
            Check(!m.Enabled(4) && m.ReplayFrames() == (flicker ? 6u : 60u), "require exact local capture");
            if (!flicker) {
                tap(kDown);
                tap(kDown);
                tap(kDown);
            }
            Check(m.focus == 3 && tap(kCross) == Action::CaptureReplay, "explicit capture before sending");
            m.replay_ready = true;
            if (!flicker) m.attached_frames = 48000;
            m.Completed(Action::CaptureReplay, true);
            tick(0);
            Check(!m.Enabled(1) && !m.Enabled(0), "lock the selected action on a recorded draft");
            if (flicker) {
                Check(m.Looping(), "preview the actual six pictures");
                tap(0x1000);
                const unsigned held = m.LoopIndex();
                tap(0x20);
                Check(m.loop_paused && m.LoopIndex() == (held + 1) % 6, "inspect the next picture");
                tap(0x1000);
                Check(!m.loop_paused, "continue the preview");
            } else Check(tap(0x1000) == Action::PreviewAudio, "listen locally before sending");
        } else tap(kUp);
        Check(m.focus == 4 && tap(kCross) == action, "explicit Send report action");
        tap(kBack);
    };
    // Card 0: Graphics Issue
    Check(m.focus == 0, "ReportBug starts at card 0");
    Check(tap(kCross) == Action::None && m.page == Page::ReportReview && m.ReplayFrames() == 1,
          "review defaults to a still, optional single-frame replay");
    tap(0x20);
    Check(m.focus == 2 && !m.Enabled(1) && m.ReplayFrames() == 1, "picture always attached and no attachment picker");
    tap(kDown);
    Check(m.focus == 3 && tap(kCross) == Action::CaptureReplay, "recording is separate from sending");
    m.preparing_replay = true;
    Check(tap(kCross) == Action::None && tap(kBack) == Action::None && m.page == Page::ReportReview,
          "extra presses during recording cannot send or resume");
    m.preparing_replay = false;
    m.replay_ready = true;
    m.Completed(Action::CaptureReplay, true);
    Check(m.focus == 4 && tick(kCross) == Action::None, "a held button never sends a draft");
    tick(0);
    tap(kUp);
    Check(tap(kCross) == Action::RemoveReplay, "replay can be removed without losing the picture");
    m.Completed(Action::RemoveReplay, true);
    tick(0);
    tap(kDown);
    Check(!m.replay_ready && tap(kCross) == Action::ReportGraphics, "send the paused frame");
    m.Completed(Action::ReportGraphics, true);
    Check(m.page == Page::Delivery && m.focus == 0 && !m.closing, "sending stays in Sol");
    tick(0);
    tap(kBack);
    Check(m.page == Page::ReportBug && m.focus == 0, "receipt back cannot submit again");
    reviewed(Action::ReportGraphics);

    // Card 1: Flicker
    tap(kDown);
    Check(m.focus == 1, "move to card 1");
    reviewed(Action::ReportFlicker);

    // Card 2: Performance / Stutter
    tap(kDown);
    Check(m.focus == 2, "move to card 2");
    reviewed(Action::ReportPerf);

    // Card 3: Audio / Input / Softlock
    tap(kDown);
    Check(m.focus == 3, "move to card 3");
    for (int i = 0; i < 3; ++i) reviewed(Action::ReportAudioSoftlock, i);

    // Row 4: Step 1 Frame
    tap(kDown);
    Check(m.focus == 4, "move to Step 1 Frame");
    tap(0x8000);
    Check(m.page == Page::StepInputs && !m.focus, "Square opens Frame inputs");
    tap(0x80);
    Check(m.step_input.Mask() == 0xc000 && m.step_input.dir[0] == 8, "diagonal D-pad and reverse wrap");
    tap(kDown);
    tap(0x20);
    tap(0x20);
    tap(kDown);
    tap(0x80);
    tap(kDown);
    tap(kCross);
    tap(0x20);
    tap(kCross);
    tap(kBack);
    Check(m.page == Page::ReportBug && m.SelectedInputs().Mask() == 0xc003 &&
          StepInput::Axis(m.step_input.dir[1], true) == 23170 &&
          StepInput::Axis(m.step_input.dir[2], true) == -23170, "both sticks and simultaneous buttons");
    Check(tap(kCross) == Action::Advance, "row 4 emits Advance");
    tap(0x20);
    tap(kUp);
    tap(0x80);
    Check(m.page == Page::StepInputs && m.focus == 15, "reach reset from the first row");
    tap(kCross);
    tap(kBack);
    Check(!m.step_input.Active(), "reset releases all step controls");

    // Back pops cleanly to Main at index 9.
    tap(kBack);
    Check(m.page == Page::Main && m.focus == 9, "Back pops from ReportBug to Main[9]");
    m.SetDelivery(true, false);
    tap(kCross);
    Check(m.page == Page::ReportBug && m.focus == 5 && !m.Enabled(0) && !m.Enabled(3),
          "status stays reachable without starting another report");
    tap(kUp);
    Check(m.focus == 4 && tap(kCross) == Action::Advance, "pending report leaves step available");
    tap(kDown);
    tap(kCross);
    Check(m.page == Page::Delivery && m.focus == 0, "no duplicate report while sending");
    m.UpdateRecording(1, 0, 0);
    m.UpdateRecording(1001, 3u << 20, 2u << 20);
    Check(m.recording_mib_s == 3. && m.memory_bytes == (2u << 20), "capture throughput and overflow");
    m.UpdateRecording(2001, 3u << 20, 5u << 20);
    Check(!m.recording_mib_s && m.memory_bytes == m.recording_bytes, "stopped writer never shows stale speed");
    m.report.phase = mariachii::platform::tester::UploadPhase::Saving;
    tap(kDown);
    Check(!m.focus && m.Count() == 1, "saving retry data has no second cancel action");
    m.report.phase = mariachii::platform::tester::UploadPhase::Sending;
    tap(kDown);
    Check(tap(kCross) == Action::CancelUpload, "explicit cancellation");
    m.SetDelivery(false, true);
    Check(tap(kCross) == Action::None && m.focus == 0 && m.page == Page::Delivery,
          "a late Cancel press cannot resend after failure");
    tap(kDown);
    Check(tap(kCross) == Action::RetryUpload, "retry previously queued report");
    tap(kDown);
    Check(m.Count() == 3 && m.focus == 2, "Back, full retry and discard are the only choices");
    Check(tap(kCross) == Action::None && m.page == Page::Confirm && m.focus == 0,
          "discard requires confirmation, cancel focused");
    tap(kDown);
    Check(tap(kCross) == Action::DiscardUpload, "explicit discard");
    m.SetDelivery(false, false);
    m.Completed(Action::DiscardUpload, true);
    Check(m.page == Page::Delivery && m.focus == 0, "discard leaves the receipt screen open once");
    m.report.state = UploadState::Failed;
    m.report.interrupted_capture = true;
    m.SetDelivery(false, true);
    Check(m.Count() == 2 && !m.Received(), "incomplete capture has no retry or receipt");
    Check(tap(kCross) == Action::None && m.page == Page::Delivery && m.focus == 0,
          "held input cannot discard an incomplete capture");
    tap(kDown);
    Check(tap(kCross) == Action::None && m.page == Page::Confirm && m.focus == 0,
          "incomplete capture discard requires confirmation");
    tap(kDown);
    Check(tap(kCross) == Action::DiscardUpload, "explicit incomplete capture discard");
    m.report = {};
    m.SetDelivery(false, false);
    m.Completed(Action::DiscardUpload, true);
    m.report.needs_review = true;
    m.SetDelivery(false, true);
    Check(m.Count() == 2 && !m.Received(), "uncertain report requires admin review");
    Check(tap(kCross) == Action::None && m.focus == 0, "receipt review has a neutral input guard");
    tap(kDown);
    Check(tap(kCross) == Action::None && m.page == Page::Confirm && m.focus == 0,
          "uncertain receipt offers no resend and no one-press deletion");
    tap(kDown);
    Check(tap(kCross) == Action::DiscardUpload, "discard after receipt review");
    m.report = {};
    m.SetDelivery(false, false);
    m.Completed(Action::DiscardUpload, true);
    Check(m.message == "Local copy removed", "discard cannot claim to have removed anything from the hub");
    m.SetDelivery(false, true);
    Check(m.Count() == 3 && tap(kCross) == Action::None, "only original attachment mode remains");
    tap(kDown);
    Check(tap(kCross) == Action::RetryUpload, "resume the original ticket");
    tap(kDown);
    Check(tap(kCross) == Action::None && m.page == Page::Confirm && m.focus == 0,
          "discard always requires confirmation");
    tap(kDown);
    Check(tap(kCross) == Action::DiscardUpload, "discard original after review");
    m.report = {};
    m.SetDelivery(false, false);
    m.Completed(Action::DiscardUpload, true);
    for (auto state : {UploadState::Done, UploadState::Partial}) {
        m.report.state = state;
        m.report.report_id = "sol-local";
        m.SetDelivery(false, true);
        Check(m.Count() == 2 && m.focus == 0, "a confirmed report cannot be submitted again");
        Check(tap(kCross) == Action::None && m.page == Page::Delivery && m.focus == 0,
              "ignore held input when the receipt arrives");
        tap(kDown);
        Check(tap(kCross) == Action::None && m.page == Page::Confirm && m.focus == 0,
              "removing the local copy requires confirmation");
        tap(kDown);
        Check(tap(kCross) == Action::DiscardUpload, "explicit local cleanup");
        m.SetDelivery(false, false);
        m.Completed(Action::DiscardUpload, true);
        Check(m.page == Page::Delivery && m.report.state == state && m.report.report_id == "sol-local" &&
              m.message == "Local copy removed" && m.Count() == 1,
              "local cleanup keeps receipt and partial status");
    }
}

void TestTesterGateModel() {
    using Choice = TesterNotice::Choice;
    TesterNotice notice;
    Check(notice.Poll(2, kCross, kCross) == Choice::Wait, "no handshake before first visible notice");
    notice.Presented(10);
    Check(notice.Poll(11, kCross, kCross) == Choice::Wait, "held launch input cannot skip notice");
    Check(notice.Poll(12, 0, 0) == Choice::Wait && notice.Poll(13, kBack, kBack) == Choice::Exit,
          "tester may leave before automatic recovery");
    Check(notice.Poll(14, kCross, kCross) == Choice::Connect, "deliberate early connect");
    notice.Presented(100);
    Check(notice.Poll(9 + TesterNotice::duration, 0, 0) == Choice::Wait &&
              notice.Poll(10 + TesterNotice::duration, 0, 0) == Choice::Connect,
          "ordinary unattended recovery starts after the visible notice");
    // Gate must never be bypassed by FrontendMode; only an already-passed gate skips it.
    const FrontendMode all_modes[] = {
        FrontendMode::Normal,
        FrontendMode::TestLaunch,
        FrontendMode::TestMenu,
        FrontendMode::TestArtwork,
        FrontendMode::TestMotion,
        FrontendMode::TestHome,
        FrontendMode::HomeOnce,
        FrontendMode::TestLanguage,
    };
    for (const FrontendMode mode : all_modes) {
        Check(RequiresTesterStartupGate(mode, false), "unverified gate required for all FrontendModes");
        Check(!RequiresTesterStartupGate(mode, true), "passed gate allows all FrontendModes");
    }

    TesterGateModel gate;
    Check(gate.state == TesterGateState::Checking, "initial Checking state");
    Check(!gate.IsBlocked() && !gate.IsReady() && !gate.CanProceed(), "initial flags");

    gate.ApplyMissingConfig("/data/mariachii/tester.ini");
    Check(gate.state == TesterGateState::MissingConfig && gate.IsBlocked() && !gate.CanProceed(),
          "MissingConfig blocks");
    Check(gate.Retry() && gate.state == TesterGateState::Checking && gate.attempt == 2u && gate.retry_requested,
          "Retry from MissingConfig");

    HandshakeResult offline{};
    offline.status = HandshakeStatus::Offline;
    offline.server_message = "Timed out";
    gate.ApplyHandshake(offline);
    Check(gate.state == TesterGateState::Offline && gate.IsBlocked() && gate.status_detail == "Timed out",
          "Offline blocks with message");
    Check(gate.Retry() && gate.state == TesterGateState::Checking && gate.attempt == 3u, "Retry from Offline");

    HandshakeResult revoked{};
    revoked.status = HandshakeStatus::RevokedKey;
    revoked.server_message = "Key revoked by admin";
    gate.ApplyHandshake(revoked);
    Check(gate.state == TesterGateState::RevokedKey && gate.IsBlocked() &&
              gate.status_detail == "Key revoked by admin",
          "RevokedKey blocks");
    Check(gate.Retry() && gate.state == TesterGateState::Checking && gate.attempt == 4u, "Retry from RevokedKey");

    HandshakeResult outdated{};
    outdated.status = HandshakeStatus::OutdatedBuild;
    outdated.required_rev = "deadbeef1234";
    outdated.server_message = "Please install v2";
    gate.ApplyHandshake(outdated);
    Check(gate.state == TesterGateState::OutdatedBuild && gate.IsBlocked() &&
              gate.required_rev == "deadbeef1234" && gate.status_detail == "Please install v2",
          "OutdatedBuild blocks with required_rev");
    Check(gate.Retry() && gate.state == TesterGateState::Checking && gate.attempt == 5u,
          "Retry from OutdatedBuild");

    HandshakeResult mismatch{};
    mismatch.status = HandshakeStatus::HardwareMismatch;
    mismatch.server_message = "This tester key is permanently bound to another console.";
    gate.ApplyHandshake(mismatch);
    Check(gate.state == TesterGateState::HardwareMismatch && gate.IsBlocked() && !gate.CanProceed() &&
              gate.status_title == "Key bound to another console" &&
              gate.status_detail == "This tester key is permanently tied to another PS5. Request a separate key for this console.",
          "HardwareMismatch blocks with exact title and detail");
    Check(gate.Retry() && gate.state == TesterGateState::Checking && gate.attempt == 6u,
          "Retry from HardwareMismatch");

    // Non-auto-advance Ok -> manual AdvanceFromOk -> Ready.
    HandshakeResult ok0{};
    ok0.status = HandshakeStatus::Ok;
    ok0.tester_name = "Alice";
    ok0.pending_crashes_found = 0u;
    gate.ApplyHandshake(ok0, /*auto_advance_ok=*/false);
    Check(gate.state == TesterGateState::Ok && gate.IsReady() && !gate.IsBlocked() && !gate.Retry(),
          "Ok state non-blocked and Retry is a no-op");
    gate.AdvanceFromOk(0u);
    Check(gate.state == TesterGateState::Ready && gate.CanProceed() && gate.tester_name == "Alice",
          "Ready with 0 crashes");
    TesterReceipt receipt;
    Check(receipt.CanContinue(gate, false, 1, 0, 0), "empty queue adds no delay on direct launch");
    Check(TesterReceipt::UseHomeToast(FrontendMode::Normal, false, nullptr, nullptr) &&
          !TesterReceipt::UseHomeToast(FrontendMode::Normal, true, nullptr, nullptr) &&
          !TesterReceipt::UseHomeToast(FrontendMode::Normal, false, "error", nullptr) &&
          !TesterReceipt::UseHomeToast(FrontendMode::Normal, false, nullptr, "another toast") &&
          !TesterReceipt::UseHomeToast(FrontendMode::HomeOnce, false, nullptr, nullptr),
          "a download notice, prior message or preview must not hide the receipt");

    // Ok with pending crashes -> CrashUpload -> progress -> Ready with toast.
    gate.BeginCheck();
    HandshakeResult ok_crash{};
    ok_crash.status = HandshakeStatus::Ok;
    ok_crash.tester_name = "Bob";
    ok_crash.pending_crashes_found = 3u;
    gate.ApplyHandshake(ok_crash);
    Check(gate.state == TesterGateState::CrashUpload && gate.crashes_total == 3u &&
              gate.crashes_done == 0u && !gate.CanProceed(),
          "CrashUpload state entered");
    Check(!receipt.CanContinue(gate, true, 2, kCross, kCross), "Home waits for recovery to finish");
    gate.UpdateCrashProgress(2u, 3u);
    Check(gate.crashes_done == 2u && std::fabs(gate.CrashProgress01() - (2.0f / 3.0f)) < 0.01f,
          "CrashUpload progress fraction");
    CrashUploadStats stats{3u, 3u, 0u, false};
    gate.FinishCrashUpload(stats);
    Check(gate.state == TesterGateState::Ready && gate.CanProceed() &&
              gate.status_title == "Hub acknowledged 3 of 3 reports" && gate.initial_toast == gate.status_title,
          "Home and direct launch show an acknowledgement count after recovery");
    Check(!gate.receipt_warning && receipt.CanContinue(gate, true, 3, 0, 0),
          "Home shows its toast without an extra stop");
    const uint64_t first = 2 * TesterReceipt::duration;
    Check(!receipt.CanContinue(gate, false, first - 1, kCross, kCross),
          "failed presentations never start the direct launch timer");
    receipt.Presented(first);
    Check(!receipt.CanContinue(gate, false, first + 1, kCross, kCross),
          "held launch button cannot dismiss a new receipt");
    Check(!receipt.CanContinue(gate, false, first + 2, 0, 0) &&
              receipt.CanContinue(gate, false, first + 3, kCross, kCross),
          "a deliberate press after release continues early");

    gate.BeginCheck();
    gate.BeginCrashUpload(1u);
    gate.FinishCrashUpload({1u, 1u, 0u, true});
    Check(gate.state == TesterGateState::Ready && gate.status_title == "Hub acknowledged 1 of 1 report" &&
              gate.initial_toast == "Hub acknowledged the previous interruption",
          "Previous interruption receipt does not imply a crash dump");
    gate.BeginCrashUpload(2u);
    gate.FinishCrashUpload({2u, 2u, 0u, true});
    Check(gate.initial_toast.find("2 of 2") != std::string::npos &&
              gate.initial_toast.find("interruption") != std::string::npos,
          "Mixed incidents include the interruption in the Home receipt");
    gate.BeginCrashUpload(3u);
    gate.FinishCrashUpload({3u, 1u, 2u, false});
    Check(gate.CanProceed() && gate.status_title == "Hub acknowledged 1 of 3 reports" &&
              gate.initial_toast.find("2 pending") != std::string::npos &&
              gate.status_detail.find("next launch") != std::string::npos, "failed uploads remain visible");
    gate.BeginCrashUpload(1u);
    CrashUploadStats ambiguous{1u, 0u, 1u, false};
    ambiguous.needs_review = 1u;
    gate.FinishCrashUpload(ambiguous);
    Check(gate.CanProceed() && gate.receipt_warning && gate.initial_toast.find("admin") != std::string::npos &&
              gate.status_detail.find("retry") == std::string::npos, "uncertain receipt needs review");
    TesterReceipt unattended;
    unattended.Presented(first);
    unattended.Presented(first + 50);
    Check(!unattended.CanContinue(gate, false, first + TesterReceipt::duration - 1, kCross, 0) &&
              unattended.CanContinue(gate, false, first + TesterReceipt::duration, kCross, 0),
          "automatic continuation is measured from the first visible result");
    gate.BeginCrashUpload(1u);
    gate.FinishCrashUpload({1u, 1u, 0u, false, 1u});
    Check(gate.initial_toast.find("acknowledged") != std::string::npos &&
              gate.initial_toast.find("cleanup") != std::string::npos &&
              gate.status_detail.find("Do not resend") != std::string::npos,
          "Confirmed receipt with a local cleanup problem does not suggest sending again");
}

void TestSendCaptureChunkHook() {
    DebugControlState dbg;
    std::vector<uint8_t> received;
    struct HookCtx {
        std::vector<uint8_t>* out = nullptr;
        uint32_t calls = 0;
        uint32_t last_req = 0;
        DebugControlState* owner = nullptr;
    };
    auto hook_ctx = std::make_shared<HookCtx>(HookCtx{&received, 0u, 0u, &dbg});

    dbg.capture_fd = -1;
    dbg.capture_writer = hook_ctx;
    dbg.capture_seq_index = 2;
    dbg.capture_chunk_cb = [](void* user, uint32_t request, unsigned frame, const uint8_t* data, size_t n) -> bool {
        auto* ctx = static_cast<HookCtx*>(user);
        Check(frame == 2, "writer sees its selected ordinal");
        Check(!pthread_mutex_trylock(&ctx->owner->mtx), "capture writer must not hold the debug control lock");
        pthread_mutex_unlock(&ctx->owner->mtx);
        ++ctx->calls;
        ctx->last_req = request;
        ctx->out->insert(ctx->out->end(), data, data + n);
        return true;
    };
    dbg.req_mframe.store(42u, std::memory_order_release);

    const uint8_t payload1[] = {'M', 'F', 'R', 'M', 1, 2, 3};
    const uint8_t payload2[] = {4, 5, 6, 7};
    Check(DebugControlState::SendCaptureChunk(&dbg, 42u, payload1, sizeof(payload1)),
          "SendCaptureChunk routes matching request to callback");
    Check(DebugControlState::SendCaptureChunk(&dbg, 42u, payload2, sizeof(payload2)),
          "SendCaptureChunk appends second chunk without BIN framing");
    Check(!DebugControlState::SendCaptureChunk(&dbg, 99u, payload1, sizeof(payload1)),
          "SendCaptureChunk rejects stale request ID");
    Check(hook_ctx->calls == 2u && hook_ctx->last_req == 42u && received.size() == 11u &&
              std::memcmp(received.data(), "MFRM\x01\x02\x03\x04\x05\x06\x07", 11u) == 0,
          "callback received exact raw payload without BIN header");

    hook_ctx.reset();
    Check(!DebugControlState::SendCaptureChunk(&dbg, 42u, payload2, sizeof(payload2)),
          "retired writer does not accept data or fall back to TCP");
    // Verify TCP fallback path remains intact when capture_chunk_cb == nullptr.
    static std::vector<uint8_t> s_tcp_bytes;
    s_tcp_bytes.clear();
    dbg.capture_chunk_cb = nullptr;
    dbg.capture_writer.reset();
    dbg.capture_fd = 99;
    dbg.capture_tcp_send_fn = [](int, const void* data, size_t len) -> bool {
        const auto* p = static_cast<const uint8_t*>(data);
        s_tcp_bytes.insert(s_tcp_bytes.end(), p, p + len);
        return true;
    };
    Check(DebugControlState::SendCaptureChunk(&dbg, 42u, payload1, sizeof(payload1)),
          "TCP fallback succeeds when capture_chunk_cb is null");
    const std::string expected_tcp = std::string("BIN 7\n") + std::string(reinterpret_cast<const char*>(payload1), 7u);
    Check(s_tcp_bytes.size() == expected_tcp.size() &&
              std::memcmp(s_tcp_bytes.data(), expected_tcp.data(), expected_tcp.size()) == 0,
          "TCP fallback preserves BIN framing");
}

template<typename Submit>
bool FinishCapture(BugCaptureCoordinator& coordinator, uint64_t now, DebugControlState* dbg, Submit submit) {
    for (unsigned i = 0; i != 500; ++i) {
        if (coordinator.Poll(now, dbg, submit)) return true;
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    return false;
}

template<class Work>
bool WhileDebugBusy(DebugControlState& dbg, Work work, bool hold_pixels = false) {
    // Observe completion before the owner releases the lock. A failing path
    // can still finish and report the regression rather than hang the suite.
    std::promise<void> held, release;
    bool blocked = false;
    std::thread producer([&] {
        pthread_mutex_lock(&dbg.mtx);
        std::unique_lock<std::mutex> pin;
        if (hold_pixels) pin = std::unique_lock<std::mutex>(dbg.native_result->lock);
        held.set_value();
        blocked = release.get_future().wait_for(std::chrono::milliseconds(400)) == std::future_status::timeout;
        pthread_mutex_unlock(&dbg.mtx);
    });
    held.get_future().wait();
    work();
    release.set_value();
    producer.join();
    return !blocked;
}

void TestIncidentContention(const std::string& dir) {
    DebugControlState dbg;
    dbg.last_status.present_num = 987;
    const auto image = MakeSolidBitmap(32, 24, 77, 88, 99);
    const uint64_t start = 12300000000ull;
    ReportIncident incident;
    const bool snapshot = WhileDebugBusy(dbg, [&] { incident = ReportIncident::Snapshot(&dbg, start); });
    BugCaptureCoordinator pending;
    bool started = false;
    const bool request = WhileDebugBusy(dbg, [&] {
        started = pending.Start(Action::ReportAudioSoftlock, &dbg, image, "Stalled", 123, dir, start, incident);
    });
    BugReportRequest fallback;
    Check(started && FinishCapture(pending, start + 600'000'000, &dbg,
                        [&](BugReportRequest&& r) { fallback = std::move(r); }), "busy capture terminates");
    BugCaptureCoordinator active;
    Check(active.Start(Action::ReportAudioSoftlock, &dbg, image, "Stalled", 123, dir, start),
          "start before delayed callback");
    const bool poll = WhileDebugBusy(dbg, [&] {
        Check(!active.Poll(start+1, &dbg, [](BugReportRequest&&) {}), "premature report");
    });
    std::fprintf(stderr, "Busy debug owner: snapshot=%d request=%d poll=%d\n", snapshot, request, poll);
    Check(snapshot && request && poll, "incident collection stalled the ticker");
    Check(incident.diagnostics.find("\"frame_sample_available\":false") != std::string::npos &&
          incident.diagnostics.find("\"status\":") == std::string::npos && incident.present == 0 &&
          incident.opened_ns == start, "busy frame sample is unavailable, never a fabricated zero");
    Check(!fallback.capture_error.empty() && fallback.paused_fallback && !fallback.screenshot_png.empty() &&
          fallback.native_frame_ids.empty(), "busy renderer returns an explicitly partial paused report");
    const uint32_t old = active.NativeRequestId();
    BugReportRequest stalled;
    bool done = false;
    const bool on_time = WhileDebugBusy(dbg, [&] {
        done = FinishCapture(active, start + 500'000'000, &dbg,
                             [&](BugReportRequest&& r) { stalled = std::move(r); });
    });
    Check(on_time && done && !dbg.native_request.load() && !dbg.capture_chunk_cb && dbg.capture_writer.expired() &&
          stalled.paused_fallback && !stalled.capture_error.empty() && stalled.native_frame_ids.empty(),
          "stalled renderer cannot postpone a softlock report after its deadline");
    Check(active.Start(Action::ReportAudioSoftlock, &dbg, image, "Retry", 123, dir, start+600'000'000),
          "new request after stalled renderer");
    const auto next = active.NativeRequestId();
    dbg.PublishNativeBurst(old, nullptr);
    Check(next && old != next && dbg.native_request.load() == next && !dbg.native_done, "stale result ignored");
    const bool canceled = WhileDebugBusy(dbg, [&] { active.Cancel(&dbg); });
    Check(canceled && !dbg.native_request.load() && !active.IsActive(), "native-only cancellation is bounded");
    Check(active.Start(Action::ReportGraphics, &dbg, image, "Busy", 234, dir, start + 4),
          "paired capture before delayed callback");
    const auto previous = active.MframeRequestId();
    BugReportRequest partial_pair;
    bool collected = false;
    const bool expired = WhileDebugBusy(dbg, [&] {
        collected = FinishCapture(active, start + 7'000'000'000, &dbg,
                                  [&](BugReportRequest&& r) { partial_pair = std::move(r); });
    });
    const bool released = WhileDebugBusy(dbg, [&] { active.Cancel(&dbg); });
    std::fprintf(stderr, "Paired busy owner: deadline=%d collected=%d canceled=%d\n", expired, collected, released);
    Check(expired && released && collected && !partial_pair.capture_error.empty() && partial_pair.paused_fallback,
          "paired deadline and cancellation are bounded");
    Check(!dbg.req_mframe && !dbg.native_request && !DebugControlState::SendCaptureChunk(&dbg, previous, nullptr, 0),
          "an abandoned request cannot reach its writer");
    Check(active.Start(Action::ReportFlicker, &dbg, image, "Busy", 234, dir, start + 5),
          "next writer can attach to the same guest");
    const auto second = active.MframeRequestId();
    Check(second && second != previous && !DebugControlState::SendCaptureChunk(&dbg, previous, nullptr, 0),
          "a late chunk never reaches the next capture");
    Check(WhileDebugBusy(dbg, [&] { active.Cancel(&dbg); }) && !active.IsActive() && !dbg.req_mframe,
          "cancel a fresh paired stream without waiting for debug");
    Check(active.Start(Action::ReportGraphics, &dbg, image, "Busy", 234, dir, start + 6),
          "paired requests still work after cancellation");
    active.Cancel(&dbg);
    const ReportIncident::Audio delayed{1500, 2, 1, 123, 456, true, false};
    const auto partial = ReportIncident::Snapshot(&dbg, start, &delayed);
    Check(partial.incomplete && partial.present == 987 &&
          partial.diagnostics.find("\"output_frames\":1500") != std::string::npos &&
          partial.diagnostics.find("\"buffer_sample_available\":false") != std::string::npos &&
          partial.diagnostics.find("buffered_frames") == std::string::npos,
          "preserve audio counters without inventing queue levels");
}

void TestInterruptedSpool() {
    namespace fs = std::filesystem;
    char temp[] = "/tmp/mariachii-spool.XXXXXX";
    Check(::mkdtemp(temp) != nullptr, "spool dir");
    const std::string dir(temp), slot = dir + "/pending_report";
    const auto file = dir + "/bug_cap_1234.mseq";
    enum StopAt { Stream, Replaced, Slot, Both, Edited, Seal };
    for (const auto stop : {Stream, Replaced, Slot, Both, Edited, Seal}) {
        const bool torn = stop == Slot || stop == Both;
        const bool replaced = stop == Replaced || stop == Both;
        const auto child = ::fork();
        Check(child >= 0, "fork staging process");
        if (!child) {
            TesterClient client(slot.c_str());
            DebugControlState dbg;
            BugCaptureCoordinator coord;
            if (!coord.Start(Action::ReportFlicker, &dbg, {}, "Staging", 4, dir, 1234)) ::_exit(10);
            uint8_t data[96]{};
            if (!DebugControlState::SendCaptureChunk(&dbg, coord.MframeRequestId(), data, sizeof(data))) ::_exit(11);
            for (int i = 0; i < 2000 && !coord.BytesWritten(); ++i) ::usleep(1000);
            ::_exit(coord.BytesWritten() == sizeof(data) ? 0 : 12); // No close or destructors.
        }
        int code = 0;
        Check(::waitpid(child, &code, 0) == child && WIFEXITED(code) && WEXITSTATUS(code) == 0 &&
              fs::file_size(file) == 96, "stopped halfway through a real capture");
        if (replaced) {
            fs::rename(file, file + ".held");
            std::ofstream(file) << "another capture";
        }
        if (torn) std::ofstream(slot) << "torn"; // Interrupted initial queue write.
        if (stop == Seal) std::ofstream(dir + "/.sol-capture", std::ios::app).put('\0');
        TesterClient next(slot.c_str());
        next.ClearCompletedProgress();
        Check(next.HasPending() && next.GetUploadProgress().interrupted_capture,
              "interrupted capture must be visible after restart");
        TesterConfig cfg{};
        cfg.valid = true;
        Check(!next.RetryPending(cfg), "never send a partial file");
        if (stop == Edited) {
            std::ofstream(file) << "changed since recovery";
            Check(!next.DiscardPending() && next.HasPending() && fs::file_size(file) == 22,
                  "an in-place edit after recovery invalidates consent");
            fs::remove(file);
            fs::remove(dir + "/.sol-capture");
            continue;
        }
        Check(next.DiscardPending() && !next.HasPending(), "discard only after consent");
        Check(fs::exists(file) == replaced, "delete only interrupted capture");
        if (replaced) {
            Check(fs::file_size(file) == 15 && fs::file_size(file + ".held") == 96, "replacement preserved");
            fs::remove(file);
            fs::remove(file + ".held");
        }
        Check(fs::is_empty(dir), "no leaked capture or marker");
    }
    const auto marker = dir + "/.sol-capture";
    for (const auto size : {0, 1, 79, 148}) {
        std::ofstream(marker) << std::string(size, '!');
        std::ofstream(file) << "unrelated";
        TesterClient reboot(slot.c_str());
        Check(reboot.HasPending() && reboot.GetUploadProgress().interrupted_capture,
              "damaged marker is visible to the tester");
        Check(reboot.DiscardPending() && !fs::exists(marker) && !reboot.HasPending(),
              "discard a damaged marker without touching a guessed payload");
        Check(fs::file_size(file) == 9, "recovery never scans for captures");
        fs::remove(file);
    }
    fs::create_directory(marker);
    TesterClient blocked(slot.c_str());
    Check(blocked.HasPending() && blocked.GetUploadProgress().interrupted_capture &&
          !blocked.DiscardPending() && fs::is_directory(marker), "preserve unrelated directory");
    fs::remove(marker);
    fs::remove(dir);
}

void TestBugCaptureStateMachine() {
    namespace fs = std::filesystem;
    char temp[] = "/tmp/mariachii-bugcap-test.XXXXXX";
    Check(mkdtemp(temp) != nullptr, "temp dir");
    const std::string dir(temp);

    TestIncidentContention(dir);
    for (auto action : {Action::ReportGraphics, Action::ReportFlicker, Action::ReportPerf,
                        Action::ReportAudioSoftlock}) {
        DebugControlState dbg;
        BugCaptureCoordinator capture;
        auto clean = MakeSolidBitmap(48, 32, 64, 142, 19);
        std::vector<uint8_t> original;
        Check(Store::Encode(clean, original, false), "encode reference paused frame");
        auto incident = ReportIncident::Snapshot(&dbg, 9);
        incident.paused_present_id = 17;
        const auto prior = incident;
        incident.paused_present_id = 23;
        Check(capture.Start(action, &dbg, std::move(clean), "Test", 7, dir, 25, incident, {}, {},
                            BugCaptureCoordinator::Mode::Paused), "send the exact frozen frame");
        Check(!capture.MframeRequestId() && !capture.NativeRequestId() &&
              !dbg.req_mframe && !dbg.native_request && !dbg.capture_chunk_cb,
              "still report must not request a new frame");
        Check(FinishCapture(capture, 25, &dbg, [&](BugReportRequest&& req) {
            Check(req.diagnostics_json.find("\"menu_requested_ns\":9,") != std::string::npos &&
                  req.diagnostics_json.find("\"paused_present_id\":\"23\"") != std::string::npos &&
                  prior.paused_present_id == 17 && prior.diagnostics == incident.diagnostics,
                  "explicit steps replace only the attached picture, preserving the original incident");
            Check(req.paused_only && req.paused_fallback &&
                  req.screenshot_png == original && req.native_frame_ids.empty() &&
                  req.paused_png.empty() && req.extra_screenshots_png.empty() && !req.spool &&
                  req.capture_error.empty() && req.payload_path.empty(), "no live frames or partial replay");
        }), "still upload needs no present, guest advance or timeout");
    }
    {
        BugCaptureCoordinator capture;
        DebugControlState dbg;
        Check(capture.Start(Action::ReportFlicker, &dbg, {}, "Test", 7, dir, 26, {}, {}, {},
                            BugCaptureCoordinator::Mode::Replay), "explicit local replay");
        Check(dbg.SelectMframe(101, {}, false) == capture.MframeRequestId() && dbg.paired_present_ids[0] == 101,
              "an explicit recording may not silently advance past an unprimed first step");
        capture.Cancel(&dbg);
        Check(!dbg.paired_exact_step && !dbg.native_request && !dbg.req_mframe, "reset exact step capture");
    }
    // 1. Graphics Issue: clean-dismiss, BGRA->RGBA NativeBurst, streamed .mframe via capture_chunk_cb.
    {
        DebugControlState dbg;
        dbg.PublishStatus(DebugStatusSnapshot{120, 128, 2800, 12, 4, 96, 2.1, 0.5, 0.9, 1.8, 0.2, 5.4, 16.6, 17.1, 1400, 3200});
        for (uint64_t i = 1; i <= 220; ++i) {
            DebugStatusSnapshot s{};
            s.present_num = i;
            s.dm_free_mib = i == 198 ? 87 : 3000;
            dbg.PublishStatusAndFrameStats(s, FrameStatsSample{i, i == 198 ? 120.5f : 16.6f});
        }
        dbg.live_pads[0].connected = true;
        dbg.live_pads[0].user_id = 456789;
        dbg.live_pads[0].npad_style = 34;
        dbg.live_pads[0].raw_buttons = 1234567;
        platform::Log("bugcap_test: synthetic log marker");

        const UiBitmap fallback = MakeSolidBitmap(16, 16, 5, 6, 7);
        BugCaptureCoordinator coord;
        const uint64_t t0 = 10'000'000'000ull;
        Check(coord.Start(Action::ReportGraphics, &dbg, fallback, "Sample Game", 0x0100ABCD00001000ull, dir, t0),
              "Start ReportGraphics");
        Check(coord.IsActive(), "coordinator active");
        const uint32_t mreq = coord.MframeRequestId();
        const uint32_t nreq = coord.NativeRequestId();
        Check(mreq != 0u && dbg.req_mframe.load() == mreq && dbg.capture_seq_frames == 1u,
              "armed 1-frame mframe");
        dbg.PublishStatus(DebugStatusSnapshot{221});
        Check(!dbg.SelectMframe(221, {}) && !dbg.native_request.load(),
              "an empty present cannot get ahead of the recorded frame");
        std::vector<PassBatch> drawn(1);
        drawn[0].draw_count = 1u;
        Check(dbg.SelectMframe(222, drawn) == mreq &&
                  (nreq & DebugControlState::kNativeCountMask) == 1u &&
                  dbg.NativeRequestFor(221) == 0 && dbg.NativeRequestFor(222) == nreq && dbg.capture_chunk_cb,
              "the same present arms both captures");

        const std::vector<uint8_t> mframe_bytes{'M', 'F', 'R', 'M', 0xAA, 0xBB, 0xCC, 0xDD};
        Check(DebugControlState::SendCaptureChunk(&dbg, mreq, mframe_bytes.data(), mframe_bytes.size()),
              "stream mframe chunk via SendCaptureChunk");

        // BGRA pixel buffer: B=11, G=122, R=233, A=0 -> RGBA should become (233, 122, 11, 255).
        std::vector<uint8_t> bgra_pixels(32u * 16u * 4u, 0u);
        for (size_t i = 0; i < 32u * 16u; ++i) {
            bgra_pixels[4u * i + 0u] = 11u;
            bgra_pixels[4u * i + 1u] = 122u;
            bgra_pixels[4u * i + 2u] = 233u;
            bgra_pixels[4u * i + 3u] = 0u;
        }
        auto burst = std::make_shared<DebugControlState::NativeBurst>();
        burst->pixels = bgra_pixels.data();
        burst->width = 32;
        burst->height = 16;
        burst->bgra = 1;
        burst->count = 1;
        burst->ids[0] = 222;
        dbg.PublishNativeBurst(nreq, burst);
        dbg.DeliverMframe(mreq, true, {});

        bool submitted = false;
        BugReportRequest req;
        const bool done = FinishCapture(coord, t0 + 20'000'000ull, &dbg, [&](BugReportRequest&& r) {
            submitted = true;
            req = std::move(r);
        });
        Check(done && submitted && !coord.IsActive(), "Poll finalized Graphics report");
        Check(req.category == BugCategory::Graphics && req.payload_type == "mframe" &&
                  !req.payload_path.empty() && fs::exists(req.payload_path),
              "Graphics category and mframe payload kept");
        std::ifstream pfs(req.payload_path, std::ios::binary);
        std::vector<uint8_t> disk_bytes((std::istreambuf_iterator<char>(pfs)), std::istreambuf_iterator<char>());
        Check(disk_bytes == mframe_bytes, "mframe file matches streamed bytes");
        fs::remove(req.payload_path);

        UiBitmap decoded;
        Check(Store::Decode(req.screenshot_png, decoded) && decoded.w == 32 && decoded.h == 16,
              "decoded primary PNG");
        Check(decoded.rgba[0] == 233u && decoded.rgba[1] == 122u && decoded.rgba[2] == 11u &&
                  decoded.rgba[3] == 255u,
              "BGRA->RGBA conversion applied with opaque alpha");
        Check(req.extra_screenshots_png.empty() && req.native_frame_ids == std::vector<uint64_t>{222} &&
                  !req.paused_fallback && !req.paused_png.empty() && req.capture_error.empty(),
              "single frame has its native present identity");
        Check(req.diagnostics_json.find("\"frame_stats\"") != std::string::npos &&
                  req.diagnostics_json.find("\"status\":{\"present\":220") != std::string::npos &&
                  req.diagnostics_json.find("[\"198\",120500,0,87,") != std::string::npos &&
                  req.diagnostics_json.find("\"history\":[[\"41\"") != std::string::npos &&
                  req.diagnostics_json.find("\"controller_styles\":[34]") != std::string::npos &&
                  req.diagnostics_json.find("456789") == std::string::npos &&
                  req.diagnostics_json.find("1234567") == std::string::npos &&
                  req.diagnostics_json.find("bugcap_test: synthetic log marker") == std::string::npos,
              "bounded incident history includes the hitch and pressure, omits raw input, user IDs and logs");
        Check(dbg.capture_chunk_cb == nullptr && dbg.capture_writer.expired() &&
                  dbg.req_mframe.load() == 0u && dbg.native_request.load() == 0u &&
                  dbg.native_result == nullptr,
              "DebugControlState hooks cleared after Poll");
    }

    // 2. Flicker: 6-frame .mseq + host mframe_chunks fallback + 6 burst PNGs.
    {
        DebugControlState dbg;
        BugCaptureCoordinator coord;
        const uint64_t t0 = 20'000'000'000ull;
        Check(coord.Start(Action::ReportFlicker, &dbg, MakeSolidBitmap(8, 8, 1, 2, 3),
                          "Flicker Game", 0x0100000000002000ull, dir, t0),
              "Start ReportFlicker");
        const uint32_t mreq = coord.MframeRequestId();
        const uint32_t nreq = coord.NativeRequestId();
        Check(dbg.capture_seq_frames == 6u &&
                  (nreq & DebugControlState::kNativeCountMask) == 6u,
              "Flicker armed 6 frames");
        const auto first_path = coord.PayloadPath();
        Check(!coord.Start(Action::ReportPerf, &dbg, {}, "Other", 4, dir, t0 + 1) &&
                  coord.PayloadPath() == first_path && coord.NativeRequestId() == nreq &&
                  coord.MframeRequestId() == mreq && fs::exists(first_path),
              "double tap preserves the first submission and staged file");

        std::vector<uint8_t> rgba_burst(6u * 16u * 8u * 4u, 255u);
        for (size_t f = 0; f < 6u; ++f) {
            const size_t base = f * 16u * 8u * 4u;
            for (size_t p = 0; p < 16u * 8u; ++p) {
                rgba_burst[base + 4u * p + 0u] = static_cast<uint8_t>(20u + f * 30u);
                rgba_burst[base + 4u * p + 1u] = 40u;
                rgba_burst[base + 4u * p + 2u] = 80u;
                rgba_burst[base + 4u * p + 3u] = 255u;
            }
        }
        auto burst = std::make_shared<DebugControlState::NativeBurst>();
        burst->pixels = rgba_burst.data();
        burst->width = 16;
        burst->height = 8;
        burst->bgra = 0;
        burst->count = 6;
        std::vector<PassBatch> drawn(1);
        drawn[0].draw_count = 1u;
        for (uint64_t f = 0; f < 6; ++f) {
            burst->ids[f] = 1200 + f;
            Check(dbg.SelectMframe(1200 + f, drawn) == mreq, "six selected source frames");
        }
        dbg.PublishNativeBurst(nreq, burst);

        std::vector<std::vector<uint8_t>> host_chunks{{'M', 'S', 'E', 'Q'}, {'0', '1'}};
        dbg.DeliverMframe(mreq, true, std::move(host_chunks));

        BugReportRequest req;
        const bool done = FinishCapture(coord, t0 + 50'000'000ull, &dbg, [&](BugReportRequest&& r) {
            req = std::move(r);
        });
        Check(done && req.category == BugCategory::Flicker && req.payload_type == "mseq" &&
                  req.extra_screenshots_png.size() == 5u &&
                  req.native_frame_ids == std::vector<uint64_t>{1200,1201,1202,1203,1204,1205} &&
                  req.capture_error.empty(),
              "Flicker produced 1 primary + 5 extra PNGs and mseq payload");
        std::ifstream pfs(req.payload_path, std::ios::binary);
        std::string payload_str((std::istreambuf_iterator<char>(pfs)), std::istreambuf_iterator<char>());
        Check(payload_str == "MSEQ01", "host mframe_chunks fallback flushed to .mseq file");
        fs::remove(req.payload_path);

        UiBitmap frame0, frame5;
        Check(Store::Decode(req.screenshot_png, frame0) && frame0.rgba[0] == 20u, "burst frame 0");
        Check(Store::Decode(req.extra_screenshots_png[4], frame5) && frame5.rgba[0] == 170u, "burst frame 5");
    }

    // 3. Audio/Input/Softlock: 500 ms timeout falls back to fallback_clean_ PNG, no .mframe.
    {
        DebugControlState dbg;
        BugCaptureCoordinator coord;
        const UiBitmap fallback = MakeSolidBitmap(16, 12, 77, 88, 99);
        const uint64_t t0 = 30'000'000'000ull;
        Check(coord.Start(Action::ReportAudioSoftlock, &dbg, fallback, "Softlock Game", 123ull, dir, t0),
              "Start ReportAudioSoftlock");
        Check(dbg.req_mframe.load() == 0u && dbg.capture_chunk_cb == nullptr && dbg.native_request.load() != 0u,
              "AudioSoftlock does not arm req_mframe");

        bool submitted = false;
        Check(!coord.Poll(t0 + 200'000'000ull, &dbg, [&](BugReportRequest&&) { submitted = true; }),
              "does not finish before 500 ms timeout when native burst pending");
        Check(!submitted, "not submitted early");

        BugReportRequest req;
        Check(FinishCapture(coord, t0 + 500'000'000ull, &dbg, [&](BugReportRequest&& r) {
                  submitted = true;
                  req = std::move(r);
              }) &&
                  submitted,
              "500 ms timeout triggers fallback submission");
        Check(req.category == BugCategory::AudioInputSoftlock && req.payload_type == "none" &&
                  req.payload_path.empty() && req.paused_fallback && !req.capture_error.empty() &&
                  req.native_frame_ids.empty(),
              "AudioSoftlock payload is none");
        UiBitmap decoded;
        Check(Store::Decode(req.screenshot_png, decoded) && decoded.w == 16 && decoded.h == 12 &&
                  decoded.rgba[0] == 77u && decoded.rgba[1] == 88u && decoded.rgba[2] == 99u,
              "fallback_clean encoded on timeout");
        Check(dbg.native_request.load() == 0u, "native_request cleared on timeout");
    }

    // 4. Cancel / Close() mid-capture cleans up callbacks and deletes partial temp payload.
    {
        DebugControlState dbg;
        BugCaptureCoordinator coord;
        TesterClient client;
        client.SetCapturingToast("Capturing bug report...");
        Check(client.GetUploadProgress().state == UploadState::Capturing, "capturing toast armed");
        const uint64_t t0 = 40'000'000'000ull;
        Check(coord.Start(Action::ReportPerf, &dbg, MakeSolidBitmap(8, 8, 1, 1, 1), "Perf Game", 1ull, dir, t0),
              "Start ReportPerf");
        const std::string staged_path = coord.PayloadPath();
        Check(!staged_path.empty() && fs::exists(staged_path), "temp payload created");
        if (coord.IsActive()) {
            coord.Cancel(&dbg);
            client.ClearCapturingToast();
        }
        Check(!coord.IsActive() && !fs::exists(staged_path) && dbg.capture_chunk_cb == nullptr &&
                  dbg.capture_writer.expired() && dbg.req_mframe.load() == 0u &&
                  dbg.native_request.load() == 0u,
              "Cancel cleans up temp file and DebugControlState hooks");
        Check(client.GetUploadProgress().state == UploadState::Idle,
              "ClearCapturingToast resets Capturing to Idle on Cancel");
    }

    // 5. Start failure clears Capturing toast, while active Uploading/Compressing is untouched.
    {
        DebugControlState dbg;
        BugCaptureCoordinator coord;
        TesterClient client;
        client.SetCapturingToast("Capturing bug report...");
        if (!coord.Start(Action::Resume, &dbg, MakeSolidBitmap(8, 8, 1, 1, 1), "Invalid", 1ull, dir, 50ull)) {
            client.ClearCapturingToast();
        }
        Check(client.GetUploadProgress().state == UploadState::Idle,
              "ClearCapturingToast resets Capturing to Idle on Start failure");

        const int lfd = ::socket(AF_INET, SOCK_STREAM, 0);
        Check(lfd >= 0, "create mock listener");
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        addr.sin_port = 0;
        Check(::bind(lfd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0, "bind mock listener");
        socklen_t alen = sizeof(addr);
        Check(::getsockname(lfd, reinterpret_cast<sockaddr*>(&addr), &alen) == 0, "getsockname");
        Check(::listen(lfd, 2) == 0, "listen mock");

        std::atomic<bool> accepted{false};
        std::atomic<bool> release_server{false};
        std::thread srv([&]() {
            const int cfd = ::accept(lfd, nullptr, nullptr);
            if (cfd >= 0) {
                accepted.store(true, std::memory_order_release);
                char buf[4096];
                (void)::recv(cfd, buf, sizeof(buf), 0);
                while (!release_server.load(std::memory_order_acquire)) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(5));
                }
                const char* resp = "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 49\r\nConnection: close\r\n\r\n"
                                   "{\"ok\":true,\"report_id\":\"42\",\"status\":\"receiving\"}";
                (void)::send(cfd, resp, std::strlen(resp), 0);
                ::close(cfd);
            }
        });

        TesterConfig cfg;
        cfg.server_url = "http://127.0.0.1:" + std::to_string(ntohs(addr.sin_port));
        cfg.tester_key = "test-key";
        cfg.valid = true;
        BugReportRequest req;
        req.category = BugCategory::Graphics;
        req.title = "Active Upload Test";
        req.payload_type = "none";
        req.paused_only = req.paused_fallback = true;
        Check(Store::Encode(MakeSolidBitmap(4, 4, 30, 40, 50), req.screenshot_png, false),
              "make a paused picture for the upload");
        Check(client.SubmitBugReport(cfg, std::move(req)), "SubmitBugReport starts upload");

        for (int i = 0; i < 200 && !accepted.load(std::memory_order_acquire); ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        Check(accepted.load(std::memory_order_acquire), "mock server accepted upload");
        const auto during = client.GetUploadProgress().state;
        Check(during == UploadState::Uploading || during == UploadState::Compressing,
              "upload is active in Uploading/Compressing state");
        client.ClearCapturingToast();
        Check(client.GetUploadProgress().state == during,
              "ClearCapturingToast leaves active Uploading/Compressing state untouched");

        release_server.store(true, std::memory_order_release);
        srv.join();
        ::close(lfd);
        client.Shutdown();
    }

    fs::remove_all(dir);
}

#ifdef MARIACHII_CAPTURE_IO_TEST
void TestBackpressure() {
    using namespace std::chrono_literals;
    using Clock = std::chrono::steady_clock;
    char root[] = "/tmp/mariachii-queue-XXXXXX";
    Check(::mkdtemp(root), "pressure scratch");
    DebugControlState dbg{};
    BugCaptureCoordinator capture;
    std::vector<PassBatch> passes(1);
    passes[0].draw_count = 1;
    std::vector<uint8_t> pixels(1u << 20, 83);
    // A paused, explicitly requested recording can outlast a storage hiccup.
    // Force frame 1 past the ring capacity and verify all six frames in order.
    {
        Check(capture.Start(Action::ReportFlicker, &dbg, MakeSolidBitmap(8, 8, 1, 8, 9),
                            "Queue", 15, root, 1233, {}, {}, {}, BugCaptureCoordinator::Mode::Replay),
              "arm six-frame recording");
        const auto request = capture.MframeRequestId();
        auto push = [&] {
            return DebugControlState::SendCaptureChunk(&dbg, request, pixels.data(), pixels.size());
        };
        stall_replay_write = 1;
        for (unsigned i = 0; i != Menu::kFlickerFrames; ++i) {
            Check(dbg.SelectMframe(100 + i, passes) == request, "select exact step");
            std::fill(pixels.begin(), pixels.end(), uint8_t(83 + i));
            if (!i) {
                for (unsigned j = 0; j != 16; ++j) Check(push(), "fill first frame queue");
                unsigned redraws = 0;
                const auto draw = [](void* counter) { ++*static_cast<unsigned*>(counter); };
                Check(!capture.TryRedraw(draw, &redraws) && !redraws, "no redraw without renderer grant");
                auto pending = std::async(std::launch::async, push);
                const auto until = Clock::now() + 420ms;
                while (Clock::now() < until && !redraws) {
                    capture.TryRedraw(draw, &redraws);
                    ::usleep(500);
                }
                const auto waiting = pending.wait_until(until);
                Check(stall_replay_write.exchange(0) == 2, "blocked first write");
                Check(waiting == std::future_status::timeout && pending.get(),
                      "paused capture survives a transient write stall over 250 ms");
                Check(redraws == 1 && !capture.TryRedraw(draw, &redraws) && redraws == 1,
                      "writer stall allowed exactly one display draw per grant");
            } else Check(push(), "later frame survived pressure");
            dbg.AppendPairedImage(100 + i, pixels.data(), 1, 1, false);
        }
        dbg.DeliverMframe(request, true, {});
        Check(FinishCapture(capture, 4567, &dbg, [&](BugReportRequest&& r) {
            Check(r.capture_error.empty() && r.payload_type == "mseq" && r.spool &&
                  r.native_frame_ids == std::vector<uint64_t>{100,101,102,103,104,105} &&
                  r.extra_screenshots_png.size() == 5 && !r.paused_png.empty(), "all six frames matched");
            std::ifstream file(r.payload_path, std::ios::binary);
            for (unsigned j = 0; j != 16 + Menu::kFlickerFrames; ++j) {
                file.read(reinterpret_cast<char*>(pixels.data()), pixels.size());
                const auto expected = 83 + (j < 16 ? 0 : j - 16);
                Check(file.good() && std::all_of(pixels.begin(), pixels.end(),
                      [expected](unsigned b) { return b == expected; }), "exact replay bytes after writer stall");
            }
            Check(file.peek() == EOF && !file.bad(), "no additional data after sixth frame");
        }), "seal recording after transient stall");
        Check(std::filesystem::is_empty(root), "released transient spool");
    }
    for (bool cancel : {false, true}) {
        Check(capture.Start(Action::ReportGraphics, &dbg, MakeSolidBitmap(8, 8, 1, 8, 9),
                            "Queue", 15, root, 1234), "start stalled writer");
        Check(!capture.TryRedraw([](void*) { Check(false, "live report cannot grant display"); }, nullptr),
              "no display handoff for live recording");
        const auto request = capture.MframeRequestId();
        Check(dbg.SelectMframe(41, passes) == request, "select stalled frame");
        auto push = [&] {
            return DebugControlState::SendCaptureChunk(&dbg, request, pixels.data(), pixels.size());
        };
        stall_replay_write = 1;
        for (unsigned i = 0; i < 16; ++i) Check(push(), "fill bounded queue");
        for (int i = 0; i < 1000 && stall_replay_write == 1; ++i) ::usleep(500);
        Check(stall_replay_write == 2, "injected blocked write");
        auto pending = std::async(std::launch::async, push);
        Check(pending.wait_for(15ms) == std::future_status::timeout, "bounded producer waited for room");
        Check(!pthread_mutex_trylock(&dbg.mtx), "writer pressure held the control lock");
        pthread_mutex_unlock(&dbg.mtx);
        const auto start = Clock::now();
        if (cancel) {
            capture.RequestCancel();
            Check(Clock::now() - start < 150ms && stall_replay_write == 2,
                  "cancel must return while the disk is busy");
            BugReportRequest dropped;
            Check(!capture.IsActive() && capture.Canceling() && !capture.FinishOnExit(4567, &dbg, dropped),
                  "cancel cannot turn into a submitted report on exit");
            Check(!capture.Start(Action::ReportGraphics, &dbg, {}, "Queue", 15, root, 4567),
                  "no second writer during retirement");
            Check(!dbg.req_mframe && !dbg.native_request && dbg.capture_writer.expired(),
                  "cancel released both hooks");
        }
        Check(pending.wait_for(cancel ? 150ms : 1000ms) == std::future_status::ready && !pending.get(),
              "stalled callback retained or accepted a chunk");
        Check(stall_replay_write.exchange(0) == 2, "finite wait did not depend on disk");
        if (cancel) {
            const auto until = Clock::now() + 1s;
            while (capture.Canceling() && Clock::now() < until) {
                capture.Poll(4567, &dbg, [](BugReportRequest&&) { Check(false, "canceled report escaped"); });
                ::usleep(500);
            }
            Check(!capture.Canceling(), "canceled writer retired");
        } else {
            const uint8_t pixel[]{1, 2, 3, 255};
            dbg.AppendPairedImage(41, pixel, 1, 1, false);
            dbg.DeliverMframe(request, false, {});
            Check(FinishCapture(capture, 4567, &dbg, [](BugReportRequest&& r) {
                Check(!r.screenshot_png.empty() && r.payload_path.empty() &&
                          r.capture_error == "Replay write timed out", "explicit bounded failure");
            }), "sealed stalled capture safely");
        }
        Check(std::filesystem::is_empty(root), "no queued, abandoned or forwarded capture");
    }
    Check(capture.Start(Action::ReportGraphics, &dbg, {}, "Next report", 15, root, 5000),
          "new writer after retirement");
    capture.Cancel(&dbg);
    Check(::rmdir(root) == 0, "remove scratch");
}
#endif

void TestBoundedPairedCapture() {
    char workspace[] = "/tmp/mariachii-pair-XXXXXX";
    const char* dir = ::mkdtemp(workspace);
    Check(dir, "pairing scratch");
    DebugControlState dbg{};
    BugCaptureCoordinator capture;
    std::vector<PassBatch> passes(1);
    passes[0].draw_count = 1;
    const uint8_t pixel[]{23, 52, 91, 255};
    {
        Check(capture.Start(Action::ReportGraphics, &dbg, MakeSolidBitmap(8, 8, 1, 8, 9),
                            "Ring", 12, dir, 1234), "start wraparound capture");
        const auto id = capture.MframeRequestId();
        Check(dbg.SelectMframe(11, passes) == id, "select wraparound frame");
        // Cross the ring boundary inside the last callback. Immediately reuse
        // every input buffer and compare the disk bytes in sender order.
        std::vector<uint8_t> block((1u << 20) - 13);
        for (unsigned i = 0; i < 36; ++i) {
            std::fill(block.begin(), block.end(), uint8_t(i));
            Check(DebugControlState::SendCaptureChunk(&dbg, id, block.data(), block.size()), "ring write");
            std::fill(block.begin(), block.end(), 255);
            if (i == 7) {
                for (int n = 0; n < 3000 && capture.BytesWritten() < 8 * block.size(); ++n) ::usleep(1000);
                Check(capture.BytesWritten() == 8 * block.size(), "writer made progress before completion");
            }
        }
        dbg.AppendPairedImage(11, pixel, 1, 1, true);
        dbg.DeliverMframe(id, true, {});
        Check(FinishCapture(capture, 2345, &dbg, [&](BugReportRequest&& r) {
            Check(r.capture_error.empty() && r.spool && !r.payload_path.empty(), "sealed wrapped replay");
            std::ifstream src(r.payload_path, std::ios::binary);
            for (unsigned i = 0; i < 36; ++i) {
                src.read(reinterpret_cast<char*>(block.data()), block.size());
                Check(src.good() && std::all_of(block.begin(), block.end(), [i](auto b) { return b == i; }),
                      "wrapped data copied and retired in order");
            }
            Check(src.peek() == EOF && !src.bad(), "exact replay length");
        }), "finish wraparound capture");
        Check(std::filesystem::is_empty(dir), "wrapped test released its unclaimed spool");
    }
    for (unsigned mode = 0; mode < 3; ++mode) {
        constexpr uint64_t begin = 70'000'000;
        Check(capture.Start(Action::ReportFlicker, &dbg, MakeSolidBitmap(8, 8, 1, 2, 3),
                            "Fixture", 12, dir, begin), "arm report before guest exit");
        const auto id = capture.MframeRequestId();
        Check(dbg.SelectMframe(41, passes) == id &&
              DebugControlState::SendCaptureChunk(&dbg, id, pixel, sizeof(pixel)), "select last frame");
        dbg.AppendPairedImage(41, pixel, 1, 1, true);
        BugReportRequest requisition;
        if (mode == 0) {
            capture.Cancel(&dbg);
        } else {
            Check(WhileDebugBusy(dbg, [&] {
                Check(capture.FinishOnExit(begin + 50, &dbg, requisition), "guest exit seals accepted report");
            }, mode == 2), "guest exit detached from both renderer locks");
            Check(!requisition.capture_error.empty() && requisition.payload_path.empty() &&
                  !requisition.screenshot_png.empty(), "interrupted replay is partial with evidence");
            if (mode == 1)
                Check(!requisition.paused_fallback && !requisition.paused_png.empty() &&
                      requisition.native_frame_ids == std::vector<uint64_t>{41}, "verified prefix survives exit");
            else
                Check(requisition.paused_fallback && requisition.native_frame_ids.empty(),
                      "busy pixel buffer never used on exit");
        }
        Check(!capture.FinishOnExit(begin + 100, &dbg, requisition) && !capture.IsActive(),
              "no delivery after cancellation or previous handoff");
        dbg.AppendPairedImage(42, pixel, 1, 1, true);
        Check(!dbg.native_request && !dbg.req_mframe && !dbg.capture_chunk_cb &&
              std::filesystem::is_empty(dir), "closed guest releases capture ownership");
    }
    for (unsigned attempt = 0; attempt < 4; ++attempt) {
        const auto now = 1'000'000'000ull * (attempt + 1);
        const bool multi = attempt == 1 || attempt == 2;
        Check(capture.Start(multi ? Action::ReportFlicker : Action::ReportGraphics,
            &dbg, {}, "Fixture", 12, dir, now), "new capture after failure");
        const auto id = capture.MframeRequestId();
        Check(dbg.SelectMframe(11, passes) == id && !dbg.StandaloneNativeRequest(),
              "sync capture never takes standalone burst");
        Check(DebugControlState::SendCaptureChunk(&dbg, id, pixel, sizeof(pixel)), "initial chunk");
        dbg.AppendPairedImage(11, pixel, 1, 1, true);
        if (attempt == 0) {
            std::vector<uint8_t> oversized((16u << 20) + 1);
            Check(!DebugControlState::SendCaptureChunk(&dbg, id, oversized.data(), oversized.size()),
                  "over-budget writes fail without publishing partial replay");
        } else if (multi) {
            Check(dbg.SelectMframe(12, passes) == id, "second replay");
            dbg.AppendPairedImage(attempt == 1 ? 11 : 13, pixel, 1, 1, true);
        }
        dbg.DeliverMframe(id, attempt == 3, {});
        Check(FinishCapture(capture, now + 2'000'000ull, &dbg, [&](BugReportRequest&& r) {
            Check(!r.screenshot_png.empty() && r.native_frame_ids == std::vector<uint64_t>{11},
                  "no duplicate or shifted frames");
            if (attempt < 3) {
                Check(!r.capture_error.empty() && r.payload_path.empty(), "explicit incomplete capture");
                if (attempt == 0) Check(r.capture_error == "Replay block exceeds the 16 MiB buffer",
                                        "report queue overflow is visible and distinct from a disk failure");
            } else {
                Check(r.capture_error == "Paused image unavailable" && ::unlink(r.payload_path.c_str()) == 0,
                      "valid replay without requested paused image remains partial");
            }
        }), "completed pairing attempt");
        Check(!dbg.native_request && !dbg.req_mframe && !dbg.capture_chunk_cb &&
                  std::filesystem::is_empty(dir), "no abandoned request or file");
    }
    for (const bool stalled : {false, true}) for (unsigned prefix = 1; prefix < 6; ++prefix) {
        const uint64_t start = 10'000'000'000ull * prefix;
        Check(capture.Start(Action::ReportFlicker, &dbg, MakeSolidBitmap(8, 8, 1, 8, 9),
                            "Fixture", 12, dir, start), "arm timeout after paired prefix");
        const auto id = capture.MframeRequestId();
        for (unsigned i = 0; i < prefix; ++i) {
            Check(dbg.SelectMframe(11 + i, passes) == id, "select partial replay frame");
            Check(DebugControlState::SendCaptureChunk(&dbg, id, pixel, sizeof(pixel)), "prefix chunk");
            dbg.AppendPairedImage(11 + i, pixel, 1, 1, true);
        }
        const auto finish = [&] { Check(FinishCapture(capture, start + 361'000'000'000ull, &dbg, [&](BugReportRequest&& r) {
            Check(!r.capture_error.empty() && r.payload_path.empty(), "unclosed replay is never trusted");
            Check(!r.paused_fallback && !r.paused_png.empty() && r.native_frame_ids.size() == prefix &&
                  r.extra_screenshots_png.size() == prefix - 1, "a stall preserves every completed native pair");
            for (unsigned i = 0; i < prefix; ++i) Check(r.native_frame_ids[i] == 11 + i, "intact prefix IDs");
        }), "partial replay timeout"); };
        if (stalled) Check(WhileDebugBusy(dbg, finish), "keep the completed prefix without waiting for the debug owner");
        else finish();
        dbg.AppendPairedImage(11 + prefix, pixel, 1, 1, true);
        Check(!dbg.native_request && !dbg.req_mframe && !dbg.capture_chunk_cb &&
              std::filesystem::is_empty(dir), "stalled request released");
    }
    Check(::rmdir(dir) == 0, "clean pairing scratch");
}

void TestCaptureRequireDraws() {
    using mariachii::gpu::DebugControlState;
    using mariachii::gpu::PassBatch;

    // 1. Skips 0-draw frames and selects the first frame with draws.
    {
        DebugControlState dbg;
        dbg.capture_require_draws = true;
        dbg.capture_empty_wait = 0u;
        dbg.req_mframe.store(7u, std::memory_order_release);

        std::vector<PassBatch> empty_passes(1);
        empty_passes[0].draw_count = 0u;
        Check(dbg.SelectMframe(10u, empty_passes, true) == 0u, "skips 0-draw frame 1");
        Check(dbg.SelectMframe(11u, empty_passes, true) == 0u, "skips 0-draw frame 2");
        Check(dbg.capture_empty_wait == 2u, "tracks skipped empty frames");

        std::vector<PassBatch> draw_passes(1);
        draw_passes[0].draw_count = 5u;
        Check(dbg.SelectMframe(12u, draw_passes, true) == 7u, "selects first frame with draws");
    }

    // 2. Falls back and captures after 12 consecutive empty frames.
    {
        DebugControlState dbg;
        dbg.capture_require_draws = true;
        dbg.capture_empty_wait = 0u;
        dbg.req_mframe.store(9u, std::memory_order_release);

        std::vector<PassBatch> empty_passes;
        for (uint32_t i = 0; i < 12u; ++i) {
            Check(dbg.SelectMframe(100u + i, empty_passes, true) == 0u, "waits during empty burst");
        }
        Check(dbg.SelectMframe(112u, empty_passes, true) == 9u, "falls back after 12 empty frames");
    }

    // 3. Skips frames split by a mid-frame offscreen flush on capture start (e.g. post-menu resume),
    // selects the first complete unsplit frame, falls back after 8 split frames, and still honors
    // paired_exact_step when an exact step target is required.
    {
        DebugControlState dbg;
        dbg.capture_require_draws = true;
        dbg.capture_empty_wait = 0u;
        dbg.capture_flush_wait = 0u;
        dbg.req_mframe.store(11u, std::memory_order_release);

        std::vector<PassBatch> draw_passes(1);
        draw_passes[0].draw_count = 16u;
        Check(dbg.SelectMframe(200u, draw_passes, true, nullptr, nullptr, nullptr, true) == 0u,
              "skips mid-frame split frame 1");
        Check(dbg.SelectMframe(201u, draw_passes, true, nullptr, nullptr, nullptr, true) == 0u,
              "skips mid-frame split frame 2");
        Check(dbg.capture_flush_wait == 2u, "tracks skipped mid-frame split frames");
        Check(dbg.SelectMframe(202u, draw_passes, true, nullptr, nullptr, nullptr, false) == 11u,
              "selects first complete unsplit frame");

        dbg.capture_started = false;
        dbg.capture_flush_wait = 0u;
        dbg.req_mframe.store(12u, std::memory_order_release);
        for (uint32_t i = 0u; i < 8u; ++i) {
            Check(dbg.SelectMframe(300u + i, draw_passes, true, nullptr, nullptr, nullptr, true) == 0u,
                  "waits during consecutive split frames");
        }
        Check(dbg.SelectMframe(308u, draw_passes, true, nullptr, nullptr, nullptr, true) == 12u,
              "falls back after 8 split frames");

        dbg.capture_started = false;
        dbg.capture_flush_wait = 0u;
        dbg.paired_exact_step = true;
        dbg.capture_at = 0u;
        dbg.req_mframe.store(13u, std::memory_order_release);
        Check(dbg.SelectMframe(400u, draw_passes, true, nullptr, nullptr, nullptr, true) == 13u,
              "paired_exact_step still captures on exact target frame");
    }
}

void TestFlickerSliderAnd60FrameStreaming() {
    using namespace mariachii;
    using namespace mariachii::gpu;
    using namespace mariachii::platform::tester;
    using namespace mariachii::ui;
    using namespace mariachii::ui::sol;

    constexpr uint32_t kCross = 0x4000u, kUp = 0x10u, kLeft = 0x80u, kRight = 0x20u;
    Menu m;
    uint64_t t = 1000;
    auto tap = [&](uint32_t mask) {
        m.Tick(t += 20, Input{0u});
        const Action a = m.Tick(t += 20, Input{mask});
        m.Tick(t += 20, Input{0u});
        return a;
    };
    m.Open(t, 0);
    m.Change(Page::ReportBug, 1);
    Check(tap(kCross) == Action::None && m.page == Page::ReportReview && m.focus == 3,
          "Flicker review starts focused on Capture button");
    Check(m.FlickerFrames() == 6u && m.ReplayFrames() == 6u && m.Enabled(0),
          "Flicker slider defaults to 6 frames and row 0 is enabled before capture");

    // Navigate Up from 3 -> 2 -> 1 -> 0 (Flicker frames slider)
    tap(kUp);
    tap(kUp);
    tap(kUp);
    Check(m.focus == 0, "focus lands on Flicker frames slider");
    tap(kLeft);
    Check(m.FlickerFrames() == 6u, "Left clamps at minimum 6 frames");
    tap(kRight);
    tap(kRight);
    Check(m.FlickerFrames() == 8u && m.ReplayFrames() == 8u, "Right increments by 1 frame");
    tap(kCross);
    Check(m.FlickerFrames() == 14u, "Cross jumps +6 frames");
    for (int i = 0; i < 8; ++i) tap(kCross);
    Check(m.FlickerFrames() == 60u && m.ReplayFrames() == 60u, "clamps cleanly at 60 frames");
    tap(kRight);
    Check(m.FlickerFrames() == 60u, "Right clamps at 60 frames");
    tap(kCross);
    Check(m.FlickerFrames() == 6u, "Cross wraps 60 -> 6");
    tap(kLeft);
    Check(m.FlickerFrames() == 6u, "still clamped at 6");
    // Step up to 60 and verify loop wraps by 60 once recorded
    for (int i = 0; i < 9; ++i) tap(kCross);
    Check(m.FlickerFrames() == 60u, "reached 60 frames via +6 steps");
    m.replay_ready = true;
    m.Completed(Action::CaptureReplay, true);
    Check(!m.Enabled(0) && m.Looping(), "slider locks after capture and loop previews");
    m.loop_paused = true;
    m.loop_base = 59;
    Check(m.LoopIndex() == 59u, "loop reaches 60th frame");
    tap(kRight);
    Check(m.LoopIndex() == 0u, "loop wraps 59 -> 0");
    tap(kLeft);
    Check(m.LoopIndex() == 59u, "loop wraps 0 -> 59");

    // Stream 60 frames incrementally through BugCaptureCoordinator + AppendPairedImage
    char dir[] = "/tmp/maria-flicker60-XXXXXX";
    Check(::mkdtemp(dir) != nullptr, "60-frame scratch dir");
    DebugControlState dbg{};
    BugCaptureCoordinator capture;
    std::vector<PassBatch> passes(1);
    passes[0].draw_count = 1u;
    Check(capture.Start(Action::ReportFlicker, &dbg, MakeSolidBitmap(8, 8, 5, 10, 15),
                        "Flicker60", 0x0100000000006000ull, dir, 5000, {}, {}, {},
                        BugCaptureCoordinator::Mode::Replay, 60u),
          "arm 60-frame streaming capture");
    const uint32_t mreq = capture.MframeRequestId();
    const uint32_t nreq = capture.NativeRequestId();
    Check(dbg.capture_seq_frames == 60u &&
              (nreq & DebugControlState::kNativeCountMask) == 60u &&
              dbg.paired_frame_cb != nullptr,
          "60-frame request bitmask and streaming frame callback armed");
    const uint8_t chunk[8] = {'M', 'S', 'E', 'Q', '6', '0', 0, 1};
    std::vector<uint8_t> frame_px(960u * 540u * 4u, 255u);
    for (unsigned f = 0; f < 60u; ++f) {
        Check(dbg.SelectMframe(500u + f, passes) == mreq, "select frame in 60-frame sequence");
        Check(DebugControlState::SendCaptureChunk(&dbg, mreq, chunk, sizeof(chunk)), "stream replay chunk");
        const uint8_t v = uint8_t(10 + f * 3);
        for (size_t p = 0; p < frame_px.size(); p += 4u) {
            frame_px[p] = v;
            frame_px[p + 1] = 20;
            frame_px[p + 2] = 30;
            frame_px[p + 3] = 255;
        }
        dbg.AppendPairedImage(500u + f, frame_px.data(), 960, 540, false);
    }
    dbg.DeliverMframe(mreq, true, {});
    BugReportRequest req;
    Check(FinishCapture(capture, 6000, &dbg, [&](BugReportRequest&& r) { req = std::move(r); }),
          "finish 60-frame streaming capture");
    Check(req.capture_error.empty() && req.payload_type == "mseq" && req.requested_frames == 60u &&
              !req.screenshot_png.empty() && req.extra_screenshots_png.size() == 59u &&
              req.native_frame_ids.size() == 60u && req.native_frame_ids.front() == 500u &&
              req.native_frame_ids.back() == 559u && !req.paused_png.empty(),
          "60-frame capture produced 1 primary + 59 extra PNGs + 60 consecutive IDs");
    const auto loop = capture.TakeLoop();
    Check(loop.size() == 60u && loop[0].w == 480u && loop[0].h == 270u && loop[59].w == 480u && loop[59].h == 270u,
          "60-frame preview loop scaled to 480x270 to keep PS5 RAM bounded");
    req.spool.reset();
    std::filesystem::remove_all(dir);
}

} // namespace

int RunSolLoopback(int argc, char** argv);

int main(int argc, char** argv) {
    if (argc > 1) return RunSolLoopback(argc, argv);
    TestReportBugMenuNavigation();
    TestTesterGateModel();
    TestSendCaptureChunkHook();
    TestInterruptedSpool();
    TestBugCaptureStateMachine();
    TestBoundedPairedCapture();
#ifdef MARIACHII_CAPTURE_IO_TEST
    TestBackpressure();
#endif
    TestCaptureRequireDraws();
    TestFlickerSliderAnd60FrameStreaming();
    std::puts("Tester Quick Menu, Startup Gate & BugCapture checks passed");
    return 0;
}
