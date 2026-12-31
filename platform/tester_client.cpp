// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only


#include "platform/tester_client_internal.h"

#if defined(MARIACHII_TESTER_BUILD) && !defined(MARIACHII_PUBLIC_BUILD)

namespace mariachii::platform::tester {
using namespace detail;

TesterPlayClock& ApplicationPlayClock() {
    static TesterPlayClock clock;
    return clock;
}


bool ServerUrlMatchesRequiredHost(const std::string& server_url, const char* required_host) {
    if (!required_host) return true;
    std::string req = TrimAscii(required_host);
    if (req.empty()) return true;
    for (char& c : req) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    const ParsedUrl pu = ParseServerUrl(server_url);
    if (!pu.valid) return false;
    std::string got = pu.host;
    for (char& c : got) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return got == req;
}

bool LoadTesterConfig(const char* path, TesterConfig* out, const char* override_url,
                      const char* required_host_override) {
    TesterConfig cfg{};
    if (out) *out = cfg;

    const char* use_path = (path && path[0]) ? path : kDefaultConfigPath;
    std::vector<uint8_t> raw;
    if (ReadRegularFileNoFollow(use_path, raw, kMaxConfigBytes)) {
        std::string text(reinterpret_cast<const char*>(raw.data()), raw.size());
        size_t pos = 0u;
        while (pos < text.size()) {
            size_t nl = text.find('\n', pos);
            if (nl == std::string::npos) nl = text.size();
            std::string line = TrimAscii(text.substr(pos, nl - pos));
            pos = nl + 1u;
            if (line.empty() || line[0] == '#' || line[0] == ';') continue;
            if (line.front() == '[' && line.back() == ']') continue;
            const size_t eq = line.find('=');
            if (eq == std::string::npos) continue;
            std::string key = TrimAscii(line.substr(0u, eq));
            for (char& c : key) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
            std::string val = StripQuotes(TrimAscii(line.substr(eq + 1u)));
            if (key == "server_url") {
                cfg.server_url = std::move(val);
            } else if (key == "tester_key") {
                cfg.tester_key = std::move(val);
            } else if (key == "fallback_ip") {
                cfg.fallback_ip = std::move(val);
            }
        }
    }

    if (override_url && override_url[0]) {
        cfg.server_url = TrimAscii(override_url);
    }
    while (!cfg.server_url.empty() && cfg.server_url.back() == '/') {
        cfg.server_url.pop_back();
    }

    const ParsedUrl pu = ParseServerUrl(cfg.server_url);
    const char* req_host =
        (required_host_override != nullptr) ? required_host_override : CompileTimeRequiredHost();
    const bool host_ok = ServerUrlMatchesRequiredHost(cfg.server_url, req_host);
    if (pu.valid && !host_ok) {
        platform::Log("tester: rejected tester.ini server_url (pinned host mismatch)");
    }
    cfg.valid = pu.valid && host_ok && !cfg.tester_key.empty();
    if (out) *out = cfg;
    return cfg.valid;
}

std::string DetectPs5Model() {
#ifdef MARIACHII_HOST_BUILD
    return "Host";
#else
    struct ps5_memory_stats ms{};
    if (ps5_memory_query(&ms) && ms.total_bytes > (12ull << 30)) {
        return "PS5 Pro";
    }
    return "PS5 Fat/Slim";
#endif
}

std::string DetectOsInfo() {
#ifdef MARIACHII_HOST_BUILD
    return "Linux-Host";
#else
    return "PS5";
#endif
}

namespace {
std::string HashHardwareIdBytes(const void* data, size_t len) {
    if (!data || len == 0u) return {};
    static constexpr char kDomainPrefix[] = "mariachii-tester-hwid-v1:";
    Sha256Hasher h;
    std::string hex;
    if (!h.Init() || !h.Update(kDomainPrefix, sizeof(kDomainPrefix) - 1u) ||
        !h.Update(data, len) || !h.FinishHex(hex)) {
        return {};
    }
    return hex;
}

#ifndef MARIACHII_HOST_BUILD
bool IsNonZeroBytes(const uint8_t* p, size_t n) {
    uint8_t acc = 0u;
    for (size_t i = 0u; i < n; ++i) acc |= p[i];
    return acc != 0u;
}

void ScrubBytes(void* p, size_t n) {
    volatile uint8_t* vp = static_cast<volatile uint8_t*>(p);
    for (size_t i = 0u; i < n; ++i) vp[i] = 0u;
}

// On PS5 titles, unresolved system NIDs resolve to NULL in the GOT at load time.
// Use an opaque compiler barrier so -O2 never elides the null check, and fall back
// to sceKernelDlsym across libkernel's module handles before giving up.
void* ResolvePs5Func(void* got_ptr, const char* symbol_name, bool try_libkernel_dlsym) {
    asm volatile("" : "+r"(got_ptr));
    if (got_ptr != nullptr) return got_ptr;
    if (!try_libkernel_dlsym || !symbol_name) return nullptr;
    using DlsymFn = int (*)(int, const char*, void**);
    DlsymFn dlsym_fn = &sceKernelDlsym;
    asm volatile("" : "+r"(dlsym_fn));
    if (dlsym_fn == nullptr) return nullptr;
    for (int handle : {0x2001, 0x1, 0x2}) {
        void* sym = nullptr;
        if (dlsym_fn(handle, symbol_name, &sym) == 0 && sym != nullptr) {
            return sym;
        }
    }
    return nullptr;
}
#endif
} // namespace

std::string ComputeHardwareIdHash(const TesterConfig* cfg) {
#ifdef MARIACHII_HOST_BUILD
    if (cfg && !cfg->hardware_id_override.empty()) {
        return HashHardwareIdBytes(cfg->hardware_id_override.data(), cfg->hardware_id_override.size());
    }
    for (const char* path : {"/etc/machine-id", "/var/lib/dbus/machine-id"}) {
        std::vector<uint8_t> raw;
        if (ReadRegularFileNoFollow(path, raw, 256u) && !raw.empty()) {
            const std::string trimmed = TrimAscii(std::string(reinterpret_cast<const char*>(raw.data()), raw.size()));
            if (!trimmed.empty()) {
                return HashHardwareIdBytes(trimmed.data(), trimmed.size());
            }
        }
    }
    char hostbuf[256]{};
    if (::gethostname(hostbuf, sizeof(hostbuf) - 1u) != 0) hostbuf[0] = '\0';
    hostbuf[sizeof(hostbuf) - 1u] = '\0';
    const std::string fallback =
        std::string("host:") + hostbuf + ":" + std::to_string(static_cast<unsigned long>(::getuid()));
    return HashHardwareIdBytes(fallback.data(), fallback.size());
#else
    (void)cfg;
    static pthread_mutex_t hwid_mtx = PTHREAD_MUTEX_INITIALIZER;
    static std::string cached_hwid;
    pthread_mutex_lock(&hwid_mtx);
    if (!cached_hwid.empty()) {
        std::string copy = cached_hwid;
        pthread_mutex_unlock(&hwid_mtx);
        return copy;
    }
    pthread_mutex_unlock(&hwid_mtx);

    using OpenPsIdFn = int (*)(SceKernelOpenPsId*);
    using NetMacFn = int (*)(SceNetEtherAddr*, int);

    std::string digest;
    const char* source = "none";
    int psid_rc = -1;
    const auto openpsid_fn = reinterpret_cast<OpenPsIdFn>(
        ResolvePs5Func(reinterpret_cast<void*>(&sceKernelGetOpenPsId), "sceKernelGetOpenPsId", true));
    if (openpsid_fn != nullptr) {
        SceKernelOpenPsId psid{};
        psid_rc = openpsid_fn(&psid);
        if (psid_rc == 0 && IsNonZeroBytes(psid.id, sizeof(psid.id))) {
            digest = HashHardwareIdBytes(psid.id, sizeof(psid.id));
            source = "openpsid";
        }
        ScrubBytes(&psid, sizeof(psid));
    }

    int mac_rc = -1;
    if (digest.empty()) {
        (void)sceNetInit();
        const auto mac_fn = reinterpret_cast<NetMacFn>(
            ResolvePs5Func(reinterpret_cast<void*>(&sceNetGetMacAddress), "sceNetGetMacAddress", false));
        if (mac_fn != nullptr) {
            SceNetEtherAddr mac{};
            mac_rc = mac_fn(&mac, 0);
            if (mac_rc == 0 && IsNonZeroBytes(mac.data, sizeof(mac.data))) {
                digest = HashHardwareIdBytes(mac.data, sizeof(mac.data));
                source = "mac";
            }
            ScrubBytes(&mac, sizeof(mac));
        }
    }

    if (!HexDigest(digest)) {
        static std::atomic<bool> fail_logged{false};
        if (!fail_logged.exchange(true, std::memory_order_relaxed)) {
            platform::Log("tester: hardware_id unavailable (openpsid_ptr=%d rc=0x%x mac_rc=0x%x)",
                          openpsid_fn != nullptr ? 1 : 0,
                          static_cast<unsigned>(psid_rc),
                          static_cast<unsigned>(mac_rc));
        }
        return {};
    }

    pthread_mutex_lock(&hwid_mtx);
    if (cached_hwid.empty()) {
        cached_hwid = digest;
        platform::Log("tester: hardware_id ready source=%s prefix=%.16s (openpsid_rc=0x%x)",
                      source, digest.c_str(), static_cast<unsigned>(psid_rc));
    }
    std::string out = cached_hwid;
    pthread_mutex_unlock(&hwid_mtx);
    return out;
#endif
}


TesterClient::TesterClient(const char* pending_path) : pending_path_(pending_path ? pending_path : "") {
    if (pending_path_.empty()) return;
    LocalReceipt receipt;
    const bool acknowledged = receipt.Read(pending_path_, cleanup_digest_, progress_);
    CaptureJournal staging;
    struct stat st{};
    const bool marker = !platform::StatNoFollow(CaptureJournal::Marker(pending_path_).c_str(), &st) || errno != ENOENT;
    const bool slot = !platform::StatNoFollow(pending_path_.c_str(), &st) || errno != ENOENT;
    if (!slot && !marker) return;
    if (slot) {
        PendingReport saved;
        bool torn = false;
        if (PendingIo(pending_path_, saved, false, acknowledged, &torn)) {
            // A crash between durable queue creation and marker retirement.
            if (!saved.memory_bytes && marker && staging.Read(pending_path_) && staging.path == saved.request.payload_path &&
                staging.device == saved.file.device && staging.inode == saved.file.inode)
                (void)staging.Retire(false);
            if (torn) {
                progress_.state = UploadState::Failed;
                progress_.needs_review = true;
                progress_.error = kReviewReceipt;
                cleanup_digest_ = saved.slot_digest;
            } else if (!acknowledged) {
                progress_.paused_only = saved.request.paused_only;
                progress_.paused_fallback = saved.request.paused_fallback;
                DeliveryAttempt::Restore(pending_path_, saved, progress_);
            }
            return;
        }
        if (acknowledged) return; // Never lose an authenticated receipt.
    }
    interrupted_identity_ = InterruptedIdentity(pending_path_);
    interrupted_capture_ = true;
    progress_.state = UploadState::Failed;
    progress_.interrupted_capture = true;
    progress_.storage_blocked = interrupted_identity_.empty();
    progress_.error = progress_.storage_blocked ? "Outbox unavailable. Check your storage." :
        "Incomplete local data. Discard and capture again.";
}

void TesterClient::SetCapturingToast(const char* label) {
    if (Busy() || HasPending()) return;
    SetProgress(UploadState::Capturing, {}, 0u, 0ull, 0ull,
                (label && label[0]) ? std::string(label) : std::string());
}

void TesterClient::ShowCaptureError(const char* reason) {
    if (!Busy() && !HasPending()) SetProgress(UploadState::Failed, {}, 0, 0, 0, reason ? reason : "Capture failed");
}

bool TesterClient::HasPending() const {
    return interrupted_capture_.load() || (!pending_path_.empty() && ::access(pending_path_.c_str(), F_OK) == 0);
}

std::string TesterClient::ReplayDirectory() const {
    return ParentDirectory(pending_path_);
}

bool TesterClient::RetryPending(const TesterConfig& cfg) {
    if (!cfg.valid || interrupted_capture_.load() || !HasPending()) return false;
    BugReportRequest request;
    return StartWorker(cfg, std::move(request), true);
}

bool TesterClient::DiscardPending() {
    bool expected = false;
    if (!HasPending() || !in_flight_.compare_exchange_strong(expected, true)) return false;
    if (interrupted_capture_.load()) {
        CaptureJournal staging;
        bool discarded = !interrupted_identity_.empty() &&
                         interrupted_identity_ == InterruptedIdentity(pending_path_);
        if (discarded) {
            // A partial queue write can coexist with the stream marker.
            // Remove the slot first so even a second interruption is recoverable.
            discarded = (!::unlink(pending_path_.c_str()) || errno == ENOENT) && SyncParent(pending_path_);
            if (discarded && staging.Read(pending_path_)) discarded = staging.Retire(true, true);
            else if (discarded) {
                const auto marker = CaptureJournal::Marker(pending_path_);
                discarded = (!::unlink(marker.c_str()) || errno == ENOENT) && SyncParent(marker);
            }
        }
        if (discarded) {
            pthread_mutex_lock(&mtx_);
            progress_ = {};
            interrupted_capture_ = false;
            pthread_mutex_unlock(&mtx_);
        }
        in_flight_.store(false, std::memory_order_release);
        return discarded;
    }
    pthread_mutex_lock(&mtx_);
    const auto cleanup = cleanup_digest_;
    auto progress = progress_;
    pthread_mutex_unlock(&mtx_);
    LocalReceipt receipt;
    std::string digest;
    const bool acknowledged = receipt.Read(pending_path_, digest, progress);
    PendingReport pending;
    bool torn = false;
    const bool loaded = PendingIo(pending_path_, pending, false, acknowledged, &torn);
    bool ok = loaded && (cleanup.empty() || cleanup == pending.slot_digest);
    if (acknowledged) {
        ok = ok && loaded && digest == pending.slot_digest &&
             receipt.RemoveCopy(pending.request.payload_path, pending.file);
    } else if (ok && loaded && !pending.request.payload_path.empty()) {
        // Discard the journal even if another file now occupies that path.
        // Pre-v3 unacknowledged slots cannot prove ownership for deletion.
        ok = pending.file.Remove(pending.request.payload_path, false);
    }
    const bool removed = ok && ::unlink(pending_path_.c_str()) == 0;
    ok = removed && SyncParent(pending_path_);
    if (ok && pending.memory_bytes) {
        CaptureJournal staged;
        ok = staged.Read(pending_path_) && staged.path == pending.request.payload_path &&
             staged.device == pending.file.device && staged.inode == pending.file.inode && staged.Retire(false);
    }
    if (ok && HexDigest(pending.incident)) {
        const auto attempt = DeliveryAttempt::Path(pending_path_, pending.incident);
        if (!::unlink(attempt.c_str())) (void)SyncParent(attempt);
    }
    if (removed && (acknowledged || !cleanup.empty())) {
        pthread_mutex_lock(&mtx_);
        cleanup_digest_.clear();
        progress_ = progress.needs_review ? UploadProgress{} : std::move(progress);
        pthread_mutex_unlock(&mtx_);
    } else if (ok) {
        SetProgress(UploadState::Canceled, {}, 0, 0, 0, "Pending report discarded");
    }
    in_flight_.store(false, std::memory_order_release);
    return ok;
}

void TesterClient::CancelUpload() {
    if (Busy()) stop_.store(true, std::memory_order_release);
}

void TesterClient::ClearCapturingToast() {
    pthread_mutex_lock(&mtx_);
    if (progress_.state == UploadState::Capturing) {
        progress_ = UploadProgress{};
    }
    pthread_mutex_unlock(&mtx_);
}

void TesterClient::SetProgress(UploadState state, const std::string& report_id, uint32_t percent,
                               uint64_t bytes_sent, uint64_t bytes_total, const std::string& error,
                               UploadPhase phase, bool connection_lost, bool retransmitting) {
    pthread_mutex_lock(&mtx_);
    if (state == UploadState::Capturing || (state == UploadState::Failed && !Busy())) progress_ = {};
    const auto now = platform::NowNs();
    if (!progress_.started_ns) progress_.started_ns = now;
    if (progress_.phase != phase || progress_.bytes_sent != bytes_sent || !progress_.advanced_ns)
        progress_.advanced_ns = now;
    progress_.phase = phase;
    progress_.connection_lost = connection_lost;
    progress_.retransmitting = retransmitting;
    progress_.state = state;
    progress_.report_id = report_id;
    progress_.percent = percent > 100u ? 100u : percent;
    progress_.bytes_sent = bytes_sent;
    progress_.bytes_total = bytes_total;
    progress_.error = error;
    progress_.needs_review = error == kReviewReceipt;
    progress_.updated_ns = now;
    pthread_mutex_unlock(&mtx_);
}

UploadProgress TesterClient::GetUploadProgress() const {
    pthread_mutex_lock(&mtx_);
    UploadProgress copy = progress_;
    pthread_mutex_unlock(&mtx_);
    return copy;
}

UpdateNotice TesterClient::GetUpdateNotice() const {
    pthread_mutex_lock(&presence_mtx_);
    UpdateNotice copy = update_notice_;
    pthread_mutex_unlock(&presence_mtx_);
    return copy;
}

void TesterClient::ClearCompletedProgress() {
    pthread_mutex_lock(&mtx_);
    if (!interrupted_capture_.load() && !progress_.needs_review && cleanup_digest_.empty() &&
        (progress_.state == UploadState::Done || progress_.state == UploadState::Failed ||
        progress_.state == UploadState::Partial || progress_.state == UploadState::Canceled)) {
        progress_ = UploadProgress{};
    }
    pthread_mutex_unlock(&mtx_);
}

bool TesterClient::SubmitBugReport(const TesterConfig& cfg, BugReportRequest req) {
    if (req.screenshot_png.empty() && req.payload_path.empty()) return false;
    if (req.paused_only) {
        // Never label a native frame as the pause or accept additional game
        // data under the narrower attachment choice.
        if ((!req.paused_fallback && !req.screenshot_png.empty()) || !req.native_frame_ids.empty() ||
            !req.extra_screenshots_png.empty() || !req.paused_png.empty() || req.spool ||
            !req.payload_path.empty()) return false;
    }
    return StartWorker(cfg, std::move(req), false);
}

bool TesterClient::StartWorker(const TesterConfig& cfg, BugReportRequest req, bool retry) {
    auto cleanup_payload_on_reject = [&]() {
        if (!req.spool && req.delete_payload_after_upload && !req.payload_path.empty()) {
            (void)::unlink(req.payload_path.c_str());
        }
    };

    // Publish the file owner with the busy flag. A repeat press may hand back
    // the first request's path, which must survive until a matching receipt.
    pthread_mutex_lock(&mtx_);
    if (!cleanup_digest_.empty()) {
        pthread_mutex_unlock(&mtx_);
        return false;
    }
    bool expected = false;
    if (!in_flight_.compare_exchange_strong(expected, true, std::memory_order_acq_rel)) {
        const bool separate = !active_payload_.empty() && active_payload_ != req.payload_path;
        pthread_mutex_unlock(&mtx_);
        if (separate) cleanup_payload_on_reject();
        return false;
    }
    active_payload_ = req.payload_path;
    pthread_mutex_unlock(&mtx_);
    if (HasPending() != retry) {
        in_flight_.store(false, std::memory_order_release);
        return false;
    }
    if (!cfg.valid) {
        cleanup_payload_on_reject();
        SetProgress(UploadState::Failed, {}, 0u, 0ull, 0ull, "Missing tester config");
        in_flight_.store(false, std::memory_order_release);
        return false;
    }

    pthread_mutex_lock(&mtx_);
    if (worker_joinable_) {
        pthread_t prev = worker_;
        worker_joinable_ = false;
        pthread_mutex_unlock(&mtx_);
        pthread_join(prev, nullptr);
    } else {
        pthread_mutex_unlock(&mtx_);
    }

    stop_.store(false, std::memory_order_release);
    if (req.payload_path.empty()) req.payload_type = "none";
    req.capture_error = CaptureIssue(req);
    pthread_mutex_lock(&mtx_);
    progress_ = {};
    progress_.native_frames = NativeFrameCount(req);
    progress_.paused_fallback = req.paused_fallback;
    progress_.paused_only = req.paused_only;
    progress_.attachment_count = -1;
    progress_.payload_type = req.payload_type;
    pthread_mutex_unlock(&mtx_);
    SetProgress(UploadState::Uploading, {}, 0u, 0ull, 0ull, {});

    auto* args = new WorkerArgs{this, cfg, std::move(req), retry};
    pthread_t tid{};
    if (pthread_create(&tid, nullptr, &TesterClient::WorkerEntry, args) != 0) {
        if (!args->req.spool && args->req.delete_payload_after_upload && !args->req.payload_path.empty()) {
            (void)::unlink(args->req.payload_path.c_str());
        }
        delete args;
        in_flight_.store(false, std::memory_order_release);
        SetProgress(UploadState::Failed, {}, 0u, 0ull, 0ull, "Failed to start upload thread");
        return false;
    }

    pthread_mutex_lock(&mtx_);
    worker_ = tid;
    worker_joinable_ = true;
    pthread_mutex_unlock(&mtx_);
    return true;
}

void TesterClient::StartPresence(const TesterConfig& cfg, uint32_t interval_ms) {
    if (!cfg.valid) return;
    if (interval_ms < 50u) interval_ms = 50u;

    pthread_mutex_lock(&presence_mtx_);
    presence_cfg_ = cfg;
    presence_interval_ms_ = interval_ms;
    if (presence_running_) {
        ++presence_seq_;
        pthread_cond_signal(&presence_cv_);
        pthread_mutex_unlock(&presence_mtx_);
        return;
    }
    if (presence_joinable_) {
        pthread_t prev = presence_thread_;
        presence_joinable_ = false;
        pthread_mutex_unlock(&presence_mtx_);
        pthread_join(prev, nullptr);
        pthread_mutex_lock(&presence_mtx_);
    }
    presence_stop_ = false;
    presence_abort_.store(false, std::memory_order_release);
    update_notice_ = UpdateNotice{};
    presence_running_ = true;
    presence_seq_ = 1ull;
    if (pthread_create(&presence_thread_, nullptr, &TesterClient::PresenceEntry, this) != 0) {
        presence_running_ = false;
        pthread_mutex_unlock(&presence_mtx_);
        return;
    }
    presence_joinable_ = true;
    pthread_mutex_unlock(&presence_mtx_);
}

void TesterClient::UpdatePresence(const char* session_state, const char* game_title,
                                  uint64_t program_id) {
    const std::string new_state = (session_state && session_state[0]) ? session_state : "menu";
    const std::string new_title = (game_title && game_title[0]) ? game_title : "";

    pthread_mutex_lock(&presence_mtx_);
    if (presence_state_ == new_state && presence_title_ == new_title &&
        presence_program_id_ == program_id) {
        pthread_mutex_unlock(&presence_mtx_);
        return;
    }
    presence_state_ = new_state;
    presence_title_ = new_title;
    presence_program_id_ = program_id;
    ++presence_seq_;
    pthread_cond_signal(&presence_cv_);
    pthread_mutex_unlock(&presence_mtx_);
}

void TesterClient::StopPresence() {
    presence_abort_.store(true, std::memory_order_release);
    pthread_mutex_lock(&presence_mtx_);
    presence_stop_ = true;
    pthread_cond_signal(&presence_cv_);
    const bool joinable = presence_joinable_;
    pthread_t tid = presence_thread_;
    presence_joinable_ = false;
    pthread_mutex_unlock(&presence_mtx_);
    if (joinable) {
        pthread_join(tid, nullptr);
    }
    pthread_mutex_lock(&presence_mtx_);
    presence_running_ = false;
    update_notice_ = UpdateNotice{};
    pthread_mutex_unlock(&presence_mtx_);
}

void* TesterClient::PresenceEntry(void* arg) {
    auto* self = static_cast<TesterClient*>(arg);
#ifndef MARIACHII_HOST_BUILD
    (void)scePthreadSetaffinity(pthread_self(), sched::kBackgroundCpuMask);
    (void)scePthreadSetprio(pthread_self(), 720);
#endif
    self->RunPresenceLoop();
    return nullptr;
}

void TesterClient::RunPresenceLoop() {
    CurlSession http;
    const std::string model = DetectPs5Model();
    const std::string os = DetectOsInfo();

    auto send_ping = [&](const TesterConfig& cfg, const std::string& state,
                         const std::string& title, uint64_t program_id,
                         long timeout_secs, const std::atomic<bool>* abort_ptr) {
        if (!cfg.valid) return;
        if (!ServerUrlMatchesRequiredHost(cfg.server_url, CompileTimeRequiredHost())) return;
        const std::string hwid = ComputeHardwareIdHash(&cfg);
        if (!HexDigest(hwid)) return;
        const bool sim_fat = CurrentSimFatSlim();
        const std::string prog_hex = (program_id != 0ull) ? FormatProgramIdHex(program_id) : std::string();

        std::string body = "{";
        body += "\"tester_key\":\"" + JsonEscape(cfg.tester_key) + "\",";
        body += "\"hardware_id\":\"" + hwid + "\",";
        body += "\"git_rev\":\"" + JsonEscape(MARIACHII_GIT_REV) + "\",";
        body += "\"build_tag\":\"" + JsonEscape(CurrentBuildTag()) + "\",";
        body += "\"ps5_model\":\"" + JsonEscape(model) + "\",";
        body += "\"os_info\":\"" + JsonEscape(os) + "\",";
        body += "\"sim_fat_slim\":";
        body += (sim_fat ? "true," : "false,");
        body += "\"session_state\":\"" + JsonEscape(state) + "\",";
        body += "\"game_title\":\"" + JsonEscape(title) + "\",";
        body += "\"program_id\":\"" + JsonEscape(prog_hex) + "\"";
        AppendPlayClock(body);
        body += "}";

        const HttpResult res = http.Request(cfg, "POST", "/v1/handshake", "application/json",
                                            reinterpret_cast<const uint8_t*>(body.data()), body.size(),
                                            {}, {}, timeout_secs, abort_ptr);
        if (state == "closing") return;
        if (!res.transport_ok || res.status == 0 || (res.status >= 500 && res.status < 600)) {
            return;
        }
        const bool is_json = IsJsonObjectString(res.body);
        std::string err_code;
        if (is_json) (void)JsonGetString(res.body, "error", err_code);
        if (res.status == 426 || err_code == "outdated_build") {
            std::string req_rev;
            std::string msg;
            if (is_json) {
                (void)JsonGetString(res.body, "required_rev", req_rev);
                (void)JsonGetString(res.body, "message", msg);
            }
            pthread_mutex_lock(&presence_mtx_);
            if (!update_notice_.outdated || update_notice_.required_rev != req_rev) {
                update_notice_.detected_ns = platform::NowNs();
            }
            update_notice_.outdated = true;
            update_notice_.required_rev = std::move(req_rev);
            update_notice_.message = std::move(msg);
            pthread_mutex_unlock(&presence_mtx_);
        } else if (res.status == 200) {
            bool ok_flag = false;
            if (is_json && JsonGetBool(res.body, "ok", ok_flag) && ok_flag) {
                pthread_mutex_lock(&presence_mtx_);
                update_notice_ = UpdateNotice{};
                pthread_mutex_unlock(&presence_mtx_);
            }
        }
    };

    uint64_t last_sent_seq = 0ull;
    for (;;) {
        TesterConfig cfg_copy{};
        std::string state_copy;
        std::string title_copy;
        uint64_t pid_copy = 0ull;
        uint32_t interval_ms = 25000u;
        bool stopping = false;

        pthread_mutex_lock(&presence_mtx_);
        if (!presence_stop_ && presence_seq_ == last_sent_seq) {
            timespec ts{};
            clock_gettime(CLOCK_REALTIME, &ts);
            const uint64_t add_ns = static_cast<uint64_t>(presence_interval_ms_) * 1'000'000ull;
            ts.tv_sec += static_cast<time_t>(add_ns / 1'000'000'000ull);
            ts.tv_nsec += static_cast<long>(add_ns % 1'000'000'000ull);
            if (ts.tv_nsec >= 1'000'000'000L) {
                ts.tv_sec += 1;
                ts.tv_nsec -= 1'000'000'000L;
            }
            (void)pthread_cond_timedwait(&presence_cv_, &presence_mtx_, &ts);
        }
        stopping = presence_stop_;
        cfg_copy = presence_cfg_;
        state_copy = presence_state_;
        title_copy = presence_title_;
        pid_copy = presence_program_id_;
        interval_ms = presence_interval_ms_;
        last_sent_seq = presence_seq_;
        pthread_mutex_unlock(&presence_mtx_);

        (void)interval_ms;
        if (stopping) {
            send_ping(cfg_copy, "closing", "", 0ull, 2L, nullptr);
            break;
        }
        send_ping(cfg_copy, state_copy, title_copy, pid_copy, 8L, &presence_abort_);
    }
}

void TesterClient::Shutdown() {
    StopPresence();
    stop_.store(true, std::memory_order_release);
    pthread_mutex_lock(&mtx_);
    const bool joinable = worker_joinable_;
    pthread_t tid = worker_;
    worker_joinable_ = false;
    pthread_mutex_unlock(&mtx_);
    if (joinable) {
        pthread_join(tid, nullptr);
    }
}

void* TesterClient::WorkerEntry(void* arg) {
    auto* args = static_cast<WorkerArgs*>(arg);
#ifndef MARIACHII_HOST_BUILD
    (void)scePthreadSetaffinity(pthread_self(), sched::kBackgroundCpuMask);
    (void)scePthreadSetprio(pthread_self(), 720);
#endif
    TesterClient* self = args->self;
    const bool retry = args->retry;
    TesterConfig cfg = std::move(args->cfg);
    BugReportRequest req = std::move(args->req);
    delete args;

    self->RunWorker(cfg, std::move(req), retry);
    self->in_flight_.store(false, std::memory_order_release);
    return nullptr;
}


} // namespace mariachii::platform::tester

#endif // defined(MARIACHII_TESTER_BUILD) && !defined(MARIACHII_PUBLIC_BUILD)
