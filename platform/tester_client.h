// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <pthread.h>
#include <string>
#include <vector>

#if defined(MARIACHII_TESTER_BUILD) && !defined(MARIACHII_PUBLIC_BUILD)
#include "platform/tester_play_clock.h"
#endif

namespace mariachii::platform::tester {

#if defined(MARIACHII_TESTER_BUILD) && !defined(MARIACHII_PUBLIC_BUILD)
#if defined(MARIACHII_HOST_BUILD) && defined(MARIACHII_SOL_SESSION_TEST) && defined(MARIACHII_TEST_LOOPBACK_TLS)
inline constexpr const char* kDefaultConfigPath = "loopback.ini";
#else
inline constexpr const char* kDefaultConfigPath = "/data/mariachii/tester.ini";
#endif
inline constexpr const char* kDefaultRunningLockPath = "/data/mariachii/running.lock";
inline constexpr const char* kDefaultPendingCrashesDir = "/data/mariachii/pending_crashes";
// Local queue only. Older clients must not upload these without their context.
inline constexpr char kContextCrashPrefix[] = "bound_";
#else
inline constexpr const char* kDefaultConfigPath = "";
inline constexpr const char* kDefaultRunningLockPath = "";
inline constexpr const char* kDefaultPendingCrashesDir = "";
#endif
inline constexpr size_t kUploadChunkSizeBytes = 8u * 1024u * 1024u; // 8 MiB
inline constexpr uint32_t kMinFlickerFrames = 6u;
inline constexpr uint32_t kMaxFlickerFrames = 60u;
inline constexpr uint32_t kDefaultFlickerFrames = 6u;
// The entire replay, including the sequence header and footer.
inline constexpr uint64_t kMaxReplayBytes = 10ull << 30;
#if defined(MARIACHII_TESTER_BUILD) && !defined(MARIACHII_PUBLIC_BUILD) && !defined(MARIACHII_HOST_BUILD)
inline constexpr const char* kDefaultPendingReport = "/data/mariachii/pending_report";
#elif defined(MARIACHII_HOST_BUILD) && defined(MARIACHII_SOL_SESSION_TEST) && defined(MARIACHII_TEST_LOOPBACK_TLS)
inline constexpr const char* kDefaultPendingReport = "outbox/pending_report";
#else
inline constexpr const char* kDefaultPendingReport = "";
#endif

struct TesterConfig {
    std::string server_url;   // e.g. "https://example.invalid" (trailing '/' stripped)
    std::string tester_key;   // bearer secret from tester.ini
    std::string fallback_ip;  // optional IPv4 override for CURLOPT_RESOLVE if DNS fails
#ifdef MARIACHII_HOST_BUILD
    std::string hardware_id_override; // deterministic test console seed on host builds
#endif
    bool valid = false;
};

enum class HandshakeStatus : uint8_t {
    Ok = 0,
    OutdatedBuild = 1,
    RevokedKey = 2,
    MissingConfig = 3,
    Offline = 4,
    HardwareMismatch = 5,
};

struct UpdateNotice {
    bool outdated = false;
    std::string required_rev;
    std::string message;
    uint64_t detected_ns = 0;
};

struct HandshakeResult {
    HandshakeStatus status = HandshakeStatus::Offline;
    std::string required_rev;
    std::string server_message;
    std::string tester_name;
    uint32_t pending_crashes_found = 0;
    long http_status = 0;
};

struct UncleanExitInfo {
    bool detected = false;
    bool confirmed_interrupted = false;
    uint64_t program_id = 0;
    std::string title;
    std::string git_rev;
    std::string ps5_model;
    uint64_t started_ns = 0;
    std::string raw_json;
    std::string local_owner;
};

struct CrashUploadStats {
    uint32_t found = 0;
    uint32_t uploaded = 0;
    uint32_t failed = 0;
    bool unclean_exit_reported = false;
    uint32_t needs_review = 0;
};

enum class BugCategory : uint8_t {
    Graphics = 0,
    Flicker = 1,
    Performance = 2,
    AudioInputSoftlock = 3,
};

struct ReplaySpool;
struct BugReportRequest {
    BugCategory category = BugCategory::Graphics;
    std::string title;
    uint64_t program_id = 0;
    std::string notes;
    std::string ps5_model;
    bool sim_fat_slim = false;
    std::vector<uint8_t> screenshot_png;
    std::vector<std::vector<uint8_t>> extra_screenshots_png; // e.g., burst frames for Flicker
    std::string payload_path;        // local temp .mframe / .mseq path (optional)
    std::string payload_type = "none"; // "none", "mframe", "mseq"
    std::string diagnostics_json;    // structured JSON object string
    bool delete_payload_after_upload = true;
    // Guest present numbers in screenshot order, excluding the paused image.
    std::vector<uint64_t> native_frame_ids;
    uint32_t requested_frames = 0; // 0 = category default (6 for Flicker, 1 otherwise, 0 for paused_only)
    bool paused_fallback = false;
    std::string capture_error;
    std::string symptom;
    std::vector<uint8_t> paused_png;
    // The player requested only the paused image. paused_fallback describes
    // the primary PNG's role, whether requested or recovered after a stall.
    bool paused_only = false;
#if defined(MARIACHII_TESTER_BUILD) && !defined(MARIACHII_PUBLIC_BUILD)
    std::shared_ptr<ReplaySpool> spool;
#endif
};

enum class UploadState : uint8_t {
    Idle = 0,
    Capturing = 1,
    Compressing = 2,
    Uploading = 3,
    Done = 4,
    Failed = 5,
    Partial = 6,
    Retryable = 7,
    Canceled = 8,
};

enum class UploadPhase : uint8_t { Preparing, Connecting, Sending, Confirming, Saving };

struct UploadProgress {
    UploadState state = UploadState::Idle;
    std::string report_id;
    uint32_t percent = 0; // 0..100
    uint64_t bytes_sent = 0;
    uint64_t bytes_total = 0;
    std::string error;
    uint64_t updated_ns = 0;
    uint32_t native_frames = 0;
    bool paused_fallback = false;
    std::string payload_type = "none";
    bool interrupted_capture = false;
    bool needs_review = false;
    bool storage_blocked = false;
    int attachment_count = -1; // Images plus replay. Older local receipts do not carry this count.
    bool paused_only = false;
    UploadPhase phase = UploadPhase::Preparing;
    uint64_t started_ns = 0;
    uint64_t advanced_ns = 0;
    bool connection_lost = false;
    bool audio_attached = false;
    bool retransmitting = false;
};

using CrashProgressFn = void (*)(void* user, uint32_t done, uint32_t total);

#if defined(MARIACHII_TESTER_BUILD) && !defined(MARIACHII_PUBLIC_BUILD)
// The capture writer owns this handle until it hands the request to the uploader.
// Register the file before writing game data. Never send a half-written capture.
std::shared_ptr<ReplaySpool> BeginReplaySpool(int fd, const std::string& path);
// Store in order. A paused capture can hold a bounded suffix in memory
// to reduce writes. Only the upload worker may read a sealed spool.
bool StoreReplayBlock(ReplaySpool&, int fd, const uint8_t* data, size_t size, size_t memory_limit);
size_t BufferedReplayBytes(const ReplaySpool&);
size_t ReplayMemoryBudget();
bool AppendReplaySpool(ReplaySpool&, const uint8_t* bytes, size_t count);
bool FinishReplaySpool(ReplaySpool&, int fd);

const char* BugCategoryToString(BugCategory cat);
const char* CompileTimeRequiredHost();
bool ServerUrlMatchesRequiredHost(const std::string& server_url, const char* required_host);

bool LoadTesterConfig(const char* path = kDefaultConfigPath, TesterConfig* out = nullptr,
                      const char* override_url = nullptr,
                      const char* required_host_override = nullptr);
std::string DetectPs5Model();
std::string DetectOsInfo();
std::string ComputeHardwareIdHash(const TesterConfig* cfg = nullptr);
uint32_t CountPendingCrashes(const char* pending_dir = kDefaultPendingCrashesDir,
                             const char* lock_path = kDefaultRunningLockPath);

HandshakeStatus VerifyServerHandshake(const TesterConfig& cfg, HandshakeResult& out,
                                      const char* ps5_model = nullptr,
                                      const char* os_info = nullptr);
bool QueryUploadedReportChunks(const TesterConfig& cfg, const std::string& report_id,
                               std::vector<uint32_t>& out_received_chunks);

bool AcquireRunningLock(const char* lock_path = kDefaultRunningLockPath,
                        uint64_t program_id = 0, const char* title = nullptr);
bool RefreshRunningIdentity(uint64_t program_id, const char* title,
                            const char* marker = kDefaultRunningLockPath);
bool ReleaseRunningLock(const char* lock_path = kDefaultRunningLockPath);
bool ConfirmInterruptedSession(const char* lock_path = kDefaultRunningLockPath);
bool AttachCrashContext(const char* bundle_path, const char* lock_path = kDefaultRunningLockPath);
// Async-signal-safe. A null path records a confirmed fatal interruption with no bundle.
void SaveCrashContextFromSignal(const char* bundle_path);
bool ConsumeUncleanExitMarker(const char* lock_path = kDefaultRunningLockPath,
                              UncleanExitInfo* out = nullptr);

bool UploadPendingCrashes(const TesterConfig& cfg,
                          const char* pending_dir = kDefaultPendingCrashesDir,
                          const char* lock_path = kDefaultRunningLockPath,
                          const std::string& log_tail = {},
                          CrashUploadStats* out_stats = nullptr,
                          CrashProgressFn progress_cb = nullptr,
                          void* progress_user = nullptr,
                          uint32_t budget_ms = 0);

class TesterClient {
public:
    explicit TesterClient(const char* pending_path = kDefaultPendingReport);
    ~TesterClient() { Shutdown(); }
    TesterClient(const TesterClient&) = delete;
    TesterClient& operator=(const TesterClient&) = delete;

    void SetCapturingToast(const char* label = nullptr);
    void ClearCapturingToast();
    void ShowCaptureError(const char* reason);
    bool SubmitBugReport(const TesterConfig& cfg, BugReportRequest req);
    std::string ReplayDirectory() const;
    bool Busy() const { return in_flight_.load(std::memory_order_acquire); }
    bool HasPending() const;
    bool RetryPending(const TesterConfig& cfg);
    bool DiscardPending();
    void CancelUpload();
    UploadProgress GetUploadProgress() const;
    UpdateNotice GetUpdateNotice() const;
    void ClearCompletedProgress();
    void StartPresence(const TesterConfig& cfg, uint32_t interval_ms = 25000u);
    void UpdatePresence(const char* session_state, const char* game_title = nullptr,
                        uint64_t program_id = 0ull);
    void StopPresence();
    void Shutdown();

private:
    struct WorkerArgs {
        TesterClient* self = nullptr;
        TesterConfig cfg;
        BugReportRequest req;
        bool retry = false;
    };

    static void* WorkerEntry(void* arg);
    bool StartWorker(const TesterConfig& cfg, BugReportRequest req, bool retry);
    void RunWorker(const TesterConfig& cfg, BugReportRequest req, bool retry);
    static void* PresenceEntry(void* arg);
    void RunPresenceLoop();
    void SetProgress(UploadState state, const std::string& report_id, uint32_t percent,
                     uint64_t bytes_sent, uint64_t bytes_total, const std::string& error,
                     UploadPhase phase = UploadPhase::Preparing,
                     bool connection_lost = false, bool retransmitting = false);

    mutable pthread_mutex_t mtx_ = PTHREAD_MUTEX_INITIALIZER;
    std::string pending_path_;
    std::string cleanup_digest_;
    std::string interrupted_identity_;
    std::string active_payload_;
    UploadProgress progress_{};
    std::atomic<bool> stop_{false};
    std::atomic<bool> in_flight_{false};
    std::atomic<bool> interrupted_capture_{false};
    pthread_t worker_{};
    bool worker_joinable_ = false;

    mutable pthread_mutex_t presence_mtx_ = PTHREAD_MUTEX_INITIALIZER;
    pthread_cond_t presence_cv_ = PTHREAD_COND_INITIALIZER;
    TesterConfig presence_cfg_{};
    std::string presence_state_ = "menu";
    std::string presence_title_;
    uint64_t presence_program_id_ = 0ull;
    uint32_t presence_interval_ms_ = 25000u;
    uint64_t presence_seq_ = 0ull;
    bool presence_running_ = false;
    bool presence_stop_ = false;
    std::atomic<bool> presence_abort_{false};
    UpdateNotice update_notice_{};
    pthread_t presence_thread_{};
    bool presence_joinable_ = false;
};

TesterClient& GlobalTesterClient();
TesterPlayClock& ApplicationPlayClock();

#else

inline const char* BugCategoryToString(BugCategory) { return ""; }
inline const char* CompileTimeRequiredHost() { return ""; }
inline bool ServerUrlMatchesRequiredHost(const std::string&, const char*) { return false; }

inline bool LoadTesterConfig(const char* = kDefaultConfigPath, TesterConfig* out = nullptr,
                             const char* = nullptr, const char* = nullptr) {
    if (out) *out = TesterConfig{};
    return false;
}
inline std::string DetectPs5Model() { return {}; }
inline std::string DetectOsInfo() { return {}; }
inline std::string ComputeHardwareIdHash(const TesterConfig* = nullptr) { return {}; }
inline uint32_t CountPendingCrashes(const char* = kDefaultPendingCrashesDir,
                                     const char* = kDefaultRunningLockPath) {
    return 0;
}

inline HandshakeStatus VerifyServerHandshake(const TesterConfig&, HandshakeResult& out,
                                             const char* = nullptr, const char* = nullptr) {
    out = HandshakeResult{};
    out.status = HandshakeStatus::MissingConfig;
    return out.status;
}
inline bool QueryUploadedReportChunks(const TesterConfig&, const std::string&,
                                      std::vector<uint32_t>& out_received_chunks) {
    out_received_chunks.clear();
    return false;
}

inline bool AcquireRunningLock(const char* = kDefaultRunningLockPath,
                               uint64_t = 0, const char* = nullptr) {
    return false;
}
inline bool ReleaseRunningLock(const char* = kDefaultRunningLockPath) { return false; }
inline bool RefreshRunningIdentity(uint64_t, const char*, const char* = kDefaultRunningLockPath) { return false; }
inline bool ConfirmInterruptedSession(const char* = kDefaultRunningLockPath) { return false; }
inline bool AttachCrashContext(const char*, const char* = kDefaultRunningLockPath) { return false; }
inline bool ConsumeUncleanExitMarker(const char* = kDefaultRunningLockPath,
                                     UncleanExitInfo* out = nullptr) {
    if (out) *out = UncleanExitInfo{};
    return false;
}

inline bool UploadPendingCrashes(const TesterConfig&,
                                 const char* = kDefaultPendingCrashesDir,
                                 const char* = kDefaultRunningLockPath,
                                 const std::string& = {},
                                 CrashUploadStats* out_stats = nullptr,
                                 CrashProgressFn = nullptr,
                                 void* = nullptr,
                                 uint32_t = 0) {
    if (out_stats) *out_stats = CrashUploadStats{};
    return false;
}

class TesterClient {
public:
    TesterClient() = default;
    ~TesterClient() = default;
    TesterClient(const TesterClient&) = delete;
    TesterClient& operator=(const TesterClient&) = delete;

    inline void SetCapturingToast(const char* = nullptr) {}
    inline void ClearCapturingToast() {}
    inline void ShowCaptureError(const char*) {}
    inline bool SubmitBugReport(const TesterConfig&, BugReportRequest) { return false; }
    inline bool Busy() const { return false; }
    inline bool HasPending() const { return false; }
    inline bool RetryPending(const TesterConfig&) { return false; }
    inline bool DiscardPending() { return false; }
    inline void CancelUpload() {}
    inline UploadProgress GetUploadProgress() const { return {}; }
    inline UpdateNotice GetUpdateNotice() const { return {}; }
    inline void ClearCompletedProgress() {}
    inline void StartPresence(const TesterConfig&, uint32_t = 25000u) {}
    inline void UpdatePresence(const char*, const char* = nullptr, uint64_t = 0ull) {}
    inline void StopPresence() {}
    inline void Shutdown() {}
};

inline TesterClient& GlobalTesterClient() {
    static TesterClient instance;
    return instance;
}

#endif

} // namespace mariachii::platform::tester
