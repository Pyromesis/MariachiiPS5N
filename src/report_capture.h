// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#if defined(MARIACHII_TESTER_BUILD) && !defined(MARIACHII_PUBLIC_BUILD)
#include "gpu/debug_server.h"
#include "platform/tester_client.h"
#include "ui/quick_store.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace mariachii {

// Freeze the incident at menu entry. Explicit steps can change the attached
// picture, never the pre-pause timing, controller or audio evidence.
struct ReportIncident {
    uint64_t opened_ns = 0;
    uint64_t present = 0;
    std::string diagnostics;
    bool incomplete = false;
    std::optional<uint64_t> paused_present_id{};
    // Only a private copy, after the player explicitly attaches output samples.
    bool AttachAudio(const std::vector<int16_t>& samples, uint64_t first, uint64_t last);
    void AddInputs(const ui::sol::StepInput& input, unsigned frames);
    // Explicit replays defer the diagnostics warning until media review succeeds.
    void ApplyCounterWarning(platform::tester::BugReportRequest& report) const;
    struct Audio {
        uint64_t output_frames = 0, underrun_grains = 0, dropped_frames = 0;
        uint32_t buffered = 0, aux_buffered = 0;
        bool running = false;
        bool levels_available = true;
    };
    struct Controls {
        uint32_t a, b, touch;
        bool custom;
    };
    static ReportIncident Snapshot(gpu::DebugControlState*, uint64_t now, const Audio* = nullptr,
                                   const Controls* = nullptr);
};

class BugCaptureCoordinator {
public:
    enum class Mode { Live, Paused, Replay };
    static constexpr uint64_t kCaptureTimeoutNs = 5'000'000'000ull;
    static constexpr uint64_t kSoftlockTimeoutNs = 500'000'000ull;
    static constexpr uint64_t kNativeAfterMframeGraceNs = 1'500'000'000ull;
    BugCaptureCoordinator();
    ~BugCaptureCoordinator();
    BugCaptureCoordinator(const BugCaptureCoordinator&) = delete;
    BugCaptureCoordinator& operator=(const BugCaptureCoordinator&) = delete;

    bool IsActive() const { return job_ && !canceling_; }
    bool Canceling() const { return canceling_; }
    uint32_t MframeRequestId() const { return mframe_id_; }
    uint32_t NativeRequestId() const { return native_id_; }
    const std::string& PayloadPath() const;
    size_t BytesWritten() const;
    size_t BufferedBytes() const;
    unsigned PicturesEncoded() const;
    // The ticker can repaint Sol only while the offscreen producer is parked
    // at a chunk boundary. This never advances the guest or acknowledges a step.
    bool TryRedraw(void (*draw)(void*), void* user);
    bool Encoding() const { return draining_; }
    using Loop = std::vector<ui::UiBitmap>;
    Loop TakeLoop() { return std::move(loop_); }

    bool Start(ui::sol::Action, gpu::DebugControlState*, ui::UiBitmap clean,
               const std::string& title, uint64_t program_id, const std::string& dir,
               uint64_t now, ReportIncident incident = {}, std::string symptom = {},
               std::string note = {}, Mode mode = Mode::Live, unsigned requested_frames = 0);
    const char* StartError() const { return start_error_; }
    template <typename Submit>
    bool Poll(uint64_t now, gpu::DebugControlState* dbg, Submit&& submit) {
        if (!job_) return false;
        platform::tester::BugReportRequest req;
        if (!Take(now, dbg, req)) return false;
        submit(std::move(req));
        return true;
    }
    // A menu cancellation only retires the hooks and wakes the queue. Keep
    // the worker owned until Poll observes completion or the session closes.
    void RequestCancel();
    void Cancel(gpu::DebugControlState*);
    // The player already chose Send. During guest teardown keep completed
    // evidence and identify incomplete captures before the renderer is freed.
    bool FinishOnExit(uint64_t now, gpu::DebugControlState*, platform::tester::BugReportRequest&);

private:
    struct Job;
    static bool OnChunk(void*, uint32_t, unsigned, const uint8_t*, size_t);
    static bool OnPairedFrame(void*, uint32_t, uint64_t, const uint8_t*, uint32_t, uint32_t, bool);
    bool Take(uint64_t, gpu::DebugControlState*, platform::tester::BugReportRequest&, bool exiting = false);
    void ReleaseHooksLocked(gpu::DebugControlState&);
    void AbandonRequest();
    std::shared_ptr<Job> job_;
    Loop loop_{};
    gpu::DebugControlState* owner_ = nullptr;
    uint32_t mframe_id_ = 0, native_id_ = 0;
    uint64_t start_ = 0, first_done_ = 0;
    size_t progress_bytes_ = 0;
    uint64_t progressed_at_ = 0;
    const char* start_error_ = nullptr;
    bool draining_ = false, canceling_ = false;
};
} // namespace mariachii
#endif
