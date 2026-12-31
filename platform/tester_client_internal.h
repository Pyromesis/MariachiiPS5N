// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only


#pragma once

#include "platform/tester_client.h"

#if defined(MARIACHII_TESTER_BUILD) && !defined(MARIACHII_PUBLIC_BUILD)

#include "kernel/deadline_sched.h"
#include "platform/file_status.h"
#include "platform/hot_config.h"
#include "platform/mcrash.h"
#include "platform/ps5/log.h"

#include <curl/curl.h>
#include <dirent.h>
#include <ps5platform/memory.h>
#include <zstd.h>

#ifdef MARIACHII_HOST_BUILD
#include <openssl/evp.h>
#include <openssl/rand.h>
#else
#include <mbedtls/sha256.h>
#include <sys/socket.h>
#include <sys/time.h>
#endif

#include <algorithm>
#include <array>
#include <arpa/inet.h>
#include <cctype>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <new>
#include <fcntl.h>
#include <pthread.h>
#include <string_view>
#include <sys/stat.h>
#include <unistd.h>

#ifndef MARIACHII_HOST_BUILD
struct SceKernelOpenPsId {
    uint8_t id[16];
};
struct SceNetEtherAddr {
    uint8_t data[6];
};
extern "C" {
int sceKernelDlsym(int handle, const char* symbol, void** addrp);
int sceKernelGetOpenPsId(SceKernelOpenPsId* out);
int sceNetGetMacAddress(SceNetEtherAddr* addr, int flags);
int sceNetInit();
int sceNetPoolCreate(const char*, int, int);
int sceNetPoolDestroy(int);
int sceNetResolverCreate(const char*, int, int);
int sceNetResolverStartNtoa(int, const char*, uint32_t*, int, int, int);
int sceNetResolverDestroy(int);
int scePthreadSetprio(pthread_t thread, int prio);
int scePthreadSetaffinity(pthread_t thread, uint64_t mask);
}
#endif

#ifndef MARIACHII_GIT_REV
#define MARIACHII_GIT_REV "dev"
#endif


namespace mariachii::platform::tester::detail {

constexpr size_t kMaxConfigBytes = 64u * 1024u;
constexpr size_t kMaxMcrashBytes = 16u * 1024u * 1024u;
constexpr size_t kMaxResponseBytes = 256u * 1024u;
constexpr size_t kReadBlockBytes = 1024u * 1024u;
constexpr size_t kMaxBurstScreenshots = kMaxFlickerFrames - 1u; // 59 burst + 1 primary = 60 frames
constexpr size_t kMaxImageBytes = 16ull << 20;


// --- Minimal Sha256 abstraction (OpenSSL on Host, mbedTLS on PS5) ---

struct Sha256Hasher {
#ifdef MARIACHII_HOST_BUILD
    EVP_MD_CTX* ctx = nullptr;
#else
    mbedtls_sha256_context ctx{};
    bool active = false;
#endif

    Sha256Hasher() = default;
    ~Sha256Hasher() { Reset(); }
    Sha256Hasher(const Sha256Hasher&) = delete;
    Sha256Hasher& operator=(const Sha256Hasher&) = delete;

    void Reset() {
#ifdef MARIACHII_HOST_BUILD
        if (ctx) {
            EVP_MD_CTX_free(ctx);
            ctx = nullptr;
        }
#else
        if (active) {
            mbedtls_sha256_free(&ctx);
            active = false;
        }
#endif
    }

    bool Init() {
        Reset();
#ifdef MARIACHII_HOST_BUILD
        ctx = EVP_MD_CTX_new();
        if (!ctx) return false;
        if (EVP_DigestInit_ex(ctx, EVP_sha256(), nullptr) != 1) {
            Reset();
            return false;
        }
        return true;
#else
        mbedtls_sha256_init(&ctx);
        active = true;
        if (mbedtls_sha256_starts(&ctx, 0) != 0) {
            Reset();
            return false;
        }
        return true;
#endif
    }

    bool Update(const void* data, size_t len) {
        if (len == 0u) return true;
#ifdef MARIACHII_HOST_BUILD
        return ctx && EVP_DigestUpdate(ctx, data, len) == 1;
#else
        return active && mbedtls_sha256_update(&ctx, static_cast<const unsigned char*>(data), len) == 0;
#endif
    }

    bool FinishHex(std::string& out_hex) {
        uint8_t digest[32]{};
#ifdef MARIACHII_HOST_BUILD
        unsigned int dlen = 0u;
        const bool ok = ctx && EVP_DigestFinal_ex(ctx, digest, &dlen) == 1 && dlen == 32u;
#else
        const bool ok = active && mbedtls_sha256_finish(&ctx, digest) == 0;
#endif
        Reset();
        if (!ok) return false;
        static constexpr char kHex[] = "0123456789abcdef";
        out_hex.resize(64u);
        for (size_t i = 0u; i < 32u; ++i) {
            out_hex[i * 2u] = kHex[(digest[i] >> 4u) & 0xFu];
            out_hex[i * 2u + 1u] = kHex[digest[i] & 0xFu];
        }
        return true;
    }
};


std::string Sha256HexBytes(const uint8_t* data, size_t len);
std::string TrimAscii(const std::string& s);
std::string StripQuotes(const std::string& s);
std::string JsonEscape(const std::string& in);
std::string FormatProgramIdHex(uint64_t program_id);
bool FindJsonKeyPos(std::string_view json, const char* key, size_t& val_pos,
                    size_t* key_pos = nullptr, size_t from = 0);
bool ParseJsonStringAt(const std::string& json, size_t pos, std::string& out);
bool JsonGetString(const std::string& json, const char* key, std::string& out);
bool JsonGetBool(const std::string& json, const char* key, bool& out);
bool JsonGetUint64(const std::string& json, const char* key, uint64_t& out);
bool JsonGetUintArray(const std::string& json, const char* key, std::vector<uint32_t>& out);
bool ReadRegularFileNoFollow(const char* path, std::vector<uint8_t>& out, size_t max_bytes,
                             struct stat* opened = nullptr, bool* missing = nullptr);
bool WriteFileAtomicNoFollow(const char* path, const void* data, size_t len);
std::string ParentDirectory(const std::string& path);
bool SyncParent(const std::string& path);

// --- URL & HTTP/TLS Transport ---

struct ParsedUrl {
    std::string scheme;
    std::string host;
    std::string port;
    bool valid = false;
};

ParsedUrl ParseServerUrl(const std::string& url);

struct CurlRespBuffer {
    using UploadProgressFn = void (*)(void* user, uint64_t ulnow, uint64_t ultotal);

    std::string body;
    const std::atomic<bool>* stop = nullptr;
    UploadProgressFn progress_cb = nullptr;
    void* progress_user = nullptr;

    static size_t WriteCb(char* data, size_t size, size_t nmemb, void* user) {
        auto* self = static_cast<CurlRespBuffer*>(user);
        if (!size || (self->stop && self->stop->load(std::memory_order_relaxed))) return 0u;
        const size_t bytes = size * nmemb;
        if (self->body.size() + bytes > kMaxResponseBytes) return 0u;
        self->body.append(data, bytes);
        return bytes;
    }

    static int ProgressCb(void* user, curl_off_t, curl_off_t, curl_off_t ultotal, curl_off_t ulnow) {
        auto* self = static_cast<CurlRespBuffer*>(user);
        if (self->stop && self->stop->load(std::memory_order_relaxed)) return 1;
        if (self->progress_cb && ultotal > 0 && ulnow >= 0) {
            self->progress_cb(self->progress_user,
                              static_cast<uint64_t>(ulnow),
                              static_cast<uint64_t>(ultotal));
        }
        return 0;
    }
};

struct HttpResult {
    bool transport_ok = false;
    long status = 0;
    int curl_code = 0;
    uint64_t uploaded_bytes = 0;
    std::string body;
    std::string error;
};


void EnsureCurlGlobalInit();

class CurlSession {
public:
    CurlSession() {
        EnsureCurlGlobalInit();
        curl_ = curl_easy_init();
#ifndef MARIACHII_HOST_BUILD
        for (const char* path : {"/app0/ui/ca-bundle.crt", "/data/homebrew/PPSA99021/ui/ca-bundle.crt"}) {
            if (FILE* f = std::fopen(path, "rb")) {
                std::fclose(f);
                certs_ = path;
                break;
            }
        }
#endif
    }

    ~CurlSession() {
        if (curl_) curl_easy_cleanup(curl_);
        if (resolve_list_) curl_slist_free_all(resolve_list_);
    }

    CurlSession(const CurlSession&) = delete;
    CurlSession& operator=(const CurlSession&) = delete;

    bool IsReady() const { return curl_ != nullptr; }
    void SetRetryScope(const std::string& scope) { retry_scope_ = scope; }
    void SetLegacyReceiver() { legacy_ = true; }
    void SetDeadline(uint64_t absolute_ns) { deadline_ns_ = absolute_ns; }
    bool Expired() const { return deadline_ns_ && platform::NowNs() >= deadline_ns_; }

    struct MultipartField {
        const char* name = nullptr;
        const char* content_type = nullptr;
        const char* filename = nullptr;
        const uint8_t* data = nullptr;
        size_t size = 0u;
    };

    HttpResult Request(const TesterConfig& cfg,
                       const char* method,
                       const std::string& path,
                       const char* content_type,
                       const uint8_t* body_data,
                       size_t body_len,
                       const std::vector<std::string>& extra_headers,
                       const std::vector<MultipartField>& mime_fields,
                       long timeout_secs,
                       const std::atomic<bool>* stop = nullptr,
                       CurlRespBuffer::UploadProgressFn progress_cb = nullptr,
                       void* progress_user = nullptr);
private:
    bool ConfigureTls(const char* ca, HttpResult& res);
    bool PrepareResolve(const ParsedUrl& pu, const std::string& fallback_ip, const std::atomic<bool>* stop);
    uint64_t deadline_ns_ = 0;
    CURL* curl_ = nullptr;
    curl_slist* resolve_list_ = nullptr;
    std::string resolve_key_;
    std::string retry_scope_;
    bool legacy_ = false;
#ifndef MARIACHII_HOST_BUILD
    const char* certs_ = nullptr;
#endif
};


struct PendingCrashFile {
    std::string name;
    std::string full_path;
    uint64_t filename_ts = 0ull;
    uint64_t size = 0ull;
    bool requires_context = false;
};

bool DeferCrashScan(uint64_t deadline, size_t records);
std::vector<PendingCrashFile> ListPendingCrashFiles(const char* pending_dir, uint64_t deadline = 0,
                                                    bool* unavailable = nullptr);
const char* FaultKindName(uint32_t kind);
std::string CurrentBuildTag();
bool CurrentSimFatSlim();
void AppendPlayClock(std::string& body);

bool IsTransientHttpOrTransport(const HttpResult& r);
void SleepInterruptibleMs(uint32_t ms, const std::atomic<bool>& stop);
uint32_t ReportRetryDelayMs(const HttpResult& r, int attempt);
std::string ReportError(const HttpResult& r, const std::string& action);

bool IsJsonObjectString(const std::string& s);
bool RemoveReplaySourceIds(std::string& json);
bool ContainsAudioClip(const std::string& json);
uint32_t RequestedFrames(const BugReportRequest& req);
uint32_t NativeFrameCount(const BugReportRequest& req);
std::string CaptureIssue(const BugReportRequest& req);
std::string LegacyNotes(const BugReportRequest& req, bool replay, bool paused_attached);
bool FitsLegacyNote(std::string_view text);

struct SenderItem {
    const char* role;
    uint64_t bytes;
    std::string sha256;
};

bool TicketId(const std::string& id);
bool HexDigest(const std::string& value);
void LogAcknowledged(const std::string& id, const std::string& incident, const std::vector<SenderItem>& items);
std::string ReportDiagnostics(const BugReportRequest& req, const std::string& incident,
                              const std::vector<SenderItem>& items, bool legacy_pause);

// The path alone cannot identify a capture across process restarts. Bind the
// journal to the file observed at handoff, including after a restart.
struct ReplayStamp {
    uint64_t device = 0, inode = 0, bytes = 0;
    int64_t seconds = 0, nanos = 0;
    bool operator==(const ReplayStamp&) const = default;

    static ReplayStamp From(const struct stat& st) {
        return {uint64_t(st.st_dev), uint64_t(st.st_ino), uint64_t(st.st_size),
                st.st_mtim.tv_sec, st.st_mtim.tv_nsec};
    }

    bool Remove(const std::string& path, bool strict) const {
        if (path.empty()) return true;
        struct stat st{};
        if (platform::StatNoFollow(path.c_str(), &st)) return errno == ENOENT;
        if (!S_ISREG(st.st_mode) || *this == ReplayStamp{} || From(st) != *this) return !strict;
        return !::unlink(path.c_str());
    }
};
static_assert(sizeof(ReplayStamp) == 40);

// The single pending slot stores only bounded request metadata and images.
// Its larger payload stays in the coordinator's private capture file until receipt.
struct PendingReport {
    bool legacy_without_media = false;
    BugReportRequest request;
    std::string incident;
    std::string revision;
    std::string owner;
    std::string payload_sha;
    std::string slot_digest;
    ReplayStamp file;
    uint64_t memory_bytes = 0;
    uint32_t version = 3;
};

constexpr size_t kMaxPendingBytes = 512ull << 20;

std::string HashString(const std::string& s);
std::string UploadOwner(const TesterConfig& cfg);

struct Receiver {
    bool modern = false;
    std::string scope;
    uint64_t raw = 512ull << 20, packed = 256ull << 20;
    uint32_t max_burst_frames = 8u;
    uint64_t max_create_bytes = 16ull << 20;
    bool deferred_images = false;

    bool Check(CurlSession& http, const TesterConfig& cfg, const std::atomic<bool>* stop) {
        const auto res = http.Request(cfg, "GET", "/v1/reports/limits", nullptr, nullptr, 0, {}, {}, 15L, stop);
        bool ok = false;
        if (!res.transport_ok || !IsJsonObjectString(res.body) || !JsonGetBool(res.body, "ok", ok)) return false;
        if (res.status == 404 && !ok) {
            // The old router treats "limits" as a report UUID. A generic
            // ingress 404 is not an indication of protocol support.
            std::string reason;
            if (!JsonGetString(res.body, "error", reason) || reason != "invalid_report_id") return false;
            http.SetLegacyReceiver();
            return true;
        }
        if (res.status != 200 || !ok || !JsonGetBool(res.body, "incident_ids", modern) || !modern ||
            !JsonGetUint64(res.body, "max_uncompressed_bytes", raw) || !raw ||
            !JsonGetUint64(res.body, "max_compressed_bytes", packed) || !packed) return false;
        uint64_t mbf = 0;
        if (JsonGetUint64(res.body, "max_burst_frames", mbf) && mbf >= 8u && mbf <= kMaxBurstScreenshots) {
            max_burst_frames = static_cast<uint32_t>(mbf);
        }
        uint64_t mcb = 0;
        if (JsonGetUint64(res.body, "max_create_bytes", mcb) && mcb >= (4ull << 20)) {
            max_create_bytes = mcb;
        }
        (void)JsonGetBool(res.body, "deferred_images", deferred_images);
        size_t pos = 0;
        if (FindJsonKeyPos(res.body, "retry_scope", pos) &&
            (!ParseJsonStringAt(res.body, pos, scope) || !HexDigest(scope))) return false;
        http.SetRetryScope(scope);
        return true;
    }
};

constexpr char kReviewReceipt[] = "Keep this report. Ask the hub admin to verify receipt.";
constexpr char kOriginalRequired[] = "This ticket needs the original attachments.";
constexpr char kLegacyOmission[] = "Older hub omitted the separate paused image";

// Persist intent before sending to a receiver which may not deduplicate.
// A torn record is deliberately non-retryable without operator review.
struct DeliveryAttempt {
    std::string path, binding, ticket, ticket_record;
    bool plain_notes = false, tagged_pause = false, creation_blocked = false;

    static std::string Path(const std::string& source, const std::string& incident) {
        return source + ".attempt-" + incident;
    }

    bool Write(const std::string& data, const std::string& prefix = {}) const {
        const int flags = prefix.empty() ? O_WRONLY | O_CREAT | O_EXCL : O_RDWR | O_APPEND;
        const int fd = ::open(path.c_str(), O_NOFOLLOW | O_NONBLOCK | flags, 0600);
        if (fd < 0) return false;
        struct stat st{};
        std::string current(prefix.size(), '\0');
        const bool ok = !::fstat(fd, &st) && platform::SingleRegularFile(st) &&
                        st.st_size == static_cast<off_t>(prefix.size()) &&
                        (prefix.empty() || (::read(fd, current.data(), current.size()) == st.st_size &&
                                            current == prefix)) &&
                        ::write(fd, data.data(), data.size()) == static_cast<ssize_t>(data.size()) && !::fsync(fd);
        return !::close(fd) && ok && SyncParent(path);
    }

    bool ParseLegacy(const std::string& saved) {
        if (saved.size() != 164) return false;
        const auto previous = saved.substr(0, 64);
        ticket = saved.substr(64, 36);
        if (!TicketId(ticket)) return false;
        // A resumed upload only sends chunks. Its proof must describe the
        // exact notes and image roles accepted on the original create.
        const auto check = saved.substr(100);
        plain_notes = check == HashString(previous + ticket);
        tagged_pause = check == HashString("pause1" + previous + ticket);
        if (!plain_notes && !tagged_pause && check != HashString("notes1" + previous + ticket)) return false;
        ticket_record = saved;
        return true;
    }

    // Restore the choices before showing the outbox. Only the original
    // receiving ticket can accept legacy chunks. A scoped modern attempt
    // still needs the receiver's scope check in Begin before any POST.
    static void Restore(const std::string& source, const PendingReport& pending, UploadProgress& p) {
        if (pending.legacy_without_media || (pending.request.screenshot_png.empty() && pending.request.payload_path.empty())) {
            p.needs_review = true;
            p.error = "Saved report has no picture or replay";
            return;
        }
        if (!HexDigest(pending.incident) || !HexDigest(pending.owner)) return;
        const auto file = Path(source, pending.incident);
        struct stat st{};
        if (platform::StatNoFollow(file.c_str(), &st) && errno == ENOENT) return;
        std::vector<uint8_t> bytes;
        const auto base = pending.owner + pending.incident;
        const auto original = HashString(base + "legacy");
        const auto reduced = HashString(base + "legacy-small");
        p.state = UploadState::Retryable;
        if (ReadRegularFileNoFollow(file.c_str(), bytes, 228)) {
            const std::string saved(bytes.begin(), bytes.end());
            if (HexDigest(saved) && saved != original && saved != reduced && saved != HashString(base + "modern"))
                return;
            DeliveryAttempt prior;
            if (prior.ParseLegacy(saved.substr(0, 164)) &&
                (saved.compare(0, 64, original) == 0 || saved.compare(0, 64, reduced) == 0)) {
                if (saved.size() == 164 || saved.substr(164) == HashString("review1" + prior.ticket_record))
                    p.report_id = prior.ticket;
                if (saved.size() == 164 && saved.compare(0, 64, original) == 0 &&
                    !pending.request.payload_path.empty()) {
                    p.error = kOriginalRequired;
                    return;
                }
            }
        }
        p.needs_review = true;
        p.error = kReviewReceipt;
    }

    bool Begin(const std::string& source, const std::string& incident, const std::string& owner,
               const Receiver& hub, bool can_create = true) {
        if (!HexDigest(incident) || !HexDigest(owner)) return false;
        if (!source.empty()) path = Path(source, incident);
        binding = HashString(owner + incident + (hub.modern ? "modern" + hub.scope : "legacy"));
        if (!HexDigest(binding)) return false;
        if (path.empty() || (::access(path.c_str(), F_OK) != 0 && errno == ENOENT)) {
            creation_blocked = !can_create;
            return can_create && (path.empty() || Write(binding));
        }
        std::vector<uint8_t> bytes;
        if (!ReadRegularFileNoFollow(path.c_str(), bytes, 164)) return false;
        const std::string saved(bytes.begin(), bytes.end());
        if (hub.modern) return !hub.scope.empty() && saved == binding;
        if (!ParseLegacy(saved)) return false;
        const auto previous = saved.substr(0, 64);
        return previous == binding;
    }

    bool Remember(const std::string& id, bool legacy_pause) {
        if (path.empty()) return true;
        const auto check = HashString((legacy_pause ? "pause1" : "notes1") + binding + id);
        if (!TicketId(id) || !HexDigest(check) || !Write(id + check, binding)) return false;
        ticket_record = binding + id + check;
        return true;
    }

    void MarkUncertainCompletion() const {
        // A disputed completion must not look like an interrupted chunk
        // upload after restart. Keep the original ticket intact for review.
        if (ticket_record.empty()) return;
        const auto check = HashString("review1" + ticket_record);
        if (HexDigest(check)) (void)Write(check, ticket_record);
    }

    void Retire() const {
        if (!path.empty() && !::unlink(path.c_str())) (void)SyncParent(path);
    }
};


bool OwnedPayload(const std::string& slot, const std::string& path);

// Only one stream can be active in a tester outbox. Do not scan the directory
// or guess ownership from a filename after an unexpected process exit.
struct CaptureJournal {
    std::string path, marker, reservation_check;
    uint64_t device = 0, inode = 0;
    ReplayStamp marker_stamp, finished;
    bool partial_seal = false;

    static std::string Marker(const std::string& source) {
        return ParentDirectory(source) + "/.sol-capture";
    }

    bool SameFile(const struct stat& st) const {
        return S_ISREG(st.st_mode) && uint64_t(st.st_dev) == device && uint64_t(st.st_ino) == inode;
    }

    bool Read(const std::string& slot) {
        marker = Marker(slot);
        std::vector<uint8_t> bytes;
        struct stat st{};
        if (!ReadRegularFileNoFollow(marker.c_str(), bytes, 2048, &st) ||
            !platform::SingleRegularFile(st) || bytes.size() <= 80)
            return false;
        marker_stamp = ReplayStamp::From(st);
        const auto end = std::find(bytes.begin() + 16, bytes.end(), uint8_t{0});
        if (end - bytes.begin() <= 80) return false;
        const std::string record(bytes.begin(), end - 64);
        const std::string check(end - 64, end);
        if (HashString("spool1" + record) != check) return false;
        std::memcpy(&device, record.data(), 8);
        std::memcpy(&inode, record.data() + 8, 8);
        path = record.substr(16);
        if (end != bytes.end()) {
            const std::string seal(end + 1, bytes.end());
            partial_seal = seal.size() != sizeof(finished) + 64 ||
                HashString("seal1" + check + seal.substr(0, sizeof(finished))) != seal.substr(sizeof(finished));
            if (!partial_seal) std::memcpy(&finished, seal.data(), sizeof(finished));
        }
        return OwnedPayload(slot, path);
    }

    bool Seal(const ReplayStamp& stamp) {
        // A delayed capture must not adopt the next incident's control file,
        // even when both filenames and reservation records are identical.
        std::vector<uint8_t> bytes;
        struct stat st{};
        if (!ReadRegularFileNoFollow(marker.c_str(), bytes, 2048, &st) || marker_stamp != ReplayStamp::From(st) ||
            !platform::SingleRegularFile(st) || bytes.size() != path.size() + 80 ||
            bytes.size() + sizeof(stamp) + 65 > 2048) return false;
        const std::string check(bytes.end() - 64, bytes.end());
        if (check != reservation_check || HashString("spool1" + std::string(bytes.begin(), bytes.end() - 64)) != check)
            return false;
        std::string data(reinterpret_cast<const char*>(&stamp), sizeof(stamp));
        const auto hash = HashString("seal1" + check + data);
        if (!HexDigest(hash)) return false;
        data = '\0' + data + hash;
        const int fd = ::open(marker.c_str(), O_WRONLY | O_APPEND | O_NOFOLLOW | O_NONBLOCK);
        if (fd < 0) return false;
        const bool ok = !::fstat(fd, &st) && platform::SingleRegularFile(st) &&
                        marker_stamp == ReplayStamp::From(st) &&
                        ::write(fd, data.data(), data.size()) == ssize_t(data.size()) && !::fsync(fd) &&
                        !::fstat(fd, &st) && uint64_t(st.st_size) == bytes.size() + data.size();
        if (::close(fd) || !ok) return false;
        marker_stamp = ReplayStamp::From(st);
        finished = stamp;
        return !platform::StatNoFollow(marker.c_str(), &st) && platform::SingleRegularFile(st) &&
               marker_stamp == ReplayStamp::From(st);
    }

    bool Reserve(int fd, const std::string& replay) {
        struct stat st{};
        if (!OwnedPayload(replay, replay) || replay.size() > 1968 - sizeof(ReplayStamp) - 65 || ::fstat(fd, &st) ||
            !S_ISREG(st.st_mode) || st.st_size) return false;
        device = st.st_dev;
        inode = st.st_ino;
        std::string record(reinterpret_cast<const char*>(&device), 8);
        record.append(reinterpret_cast<const char*>(&inode), 8);
        record += replay;
        const auto check = HashString("spool1" + record);
        if (!HexDigest(check)) return false;
        record += check;
        const auto name = Marker(replay);
        const int out = ::open(name.c_str(), O_WRONLY | O_EXCL | O_CREAT | O_NOFOLLOW, 0600);
        if (out < 0) return false;
        const bool written = ::write(out, record.data(), record.size()) == ssize_t(record.size()) && !::fsync(out);
        const bool owned = !::fstat(out, &st) && platform::SingleRegularFile(st);
        if (owned) marker_stamp = ReplayStamp::From(st);
        if (::close(out) || !written || !owned || !SyncParent(name)) {
            if (owned) (void)marker_stamp.Remove(name, true);
            return false;
        }
        marker = name;
        path = replay;
        reservation_check = check;
        return true;
    }

    bool Retire(bool discard, bool confirmed_interruption = false) {
        if (marker.empty()) return true;
        CaptureJournal current;
        if (!current.Read(path) || current.marker_stamp != marker_stamp || current.path != path ||
            current.device != device || current.inode != inode)
            return false;
        if (discard) {
            struct stat st{};
            if (platform::StatNoFollow(path.c_str(), &st)) {
                if (errno != ENOENT) return false;
            } else if (SameFile(st) && (finished != ReplayStamp{} ? finished == ReplayStamp::From(st) :
                                       (!current.partial_seal || confirmed_interruption) &&
                                        current.finished == ReplayStamp{}) &&
                       ::unlink(path.c_str())) {
                return false;
            }
        }
        if (!marker_stamp.Remove(marker, true)) return false;
        marker.clear();
        return SyncParent(path);
    }
};


std::string InterruptedIdentity(const std::string& slot);

// Append a receipt before removing either file. A torn append also blocks
// normal retry, because the original slot reader requires an exact size.
struct LocalReceipt {
    uint64_t device = 0, inode = 0, bytes = 0;
    char ticket[36]{};
    uint8_t partial = 0, frames = 0, flags = 0, payload = 0;

    ReplayStamp Track(const std::string& path) {
        struct stat st{};
        if (!path.empty() && !platform::StatNoFollow(path.c_str(), &st) && S_ISREG(st.st_mode)) {
            device = st.st_dev;
            inode = st.st_ino;
            bytes = st.st_size;
            return ReplayStamp::From(st);
        }
        return {};
    }

    bool RemoveCopy(const std::string& path, const ReplayStamp& stamp) const {
        if (path.empty()) return true;
        if (stamp != ReplayStamp{}) {
            // Older image-only receipts do not own a local replay.
            if (!device && !inode && !bytes) return true;
            return device == stamp.device && inode == stamp.inode && bytes == stamp.bytes &&
                   stamp.Remove(path, true);
        }
        // Older receipts have no modification time.
        struct stat st{};
        if (platform::StatNoFollow(path.c_str(), &st)) return errno == ENOENT;
        return S_ISREG(st.st_mode) && device == uint64_t(st.st_dev) && inode == uint64_t(st.st_ino) &&
               bytes == uint64_t(st.st_size) && !::unlink(path.c_str());
    }

    bool Save(const std::string& path, const std::string& digest, const UploadProgress& p) {
        if (path.empty() || !TicketId(p.report_id) || !HexDigest(digest)) return false;
        std::memcpy(ticket, p.report_id.data(), sizeof(ticket));
        partial = p.state == UploadState::Partial;
        frames = static_cast<uint8_t>(p.native_frames);
        flags = (p.paused_fallback ? 1u : 0u) | (p.paused_only ? 64u : 0u);
        if (p.audio_attached) flags |= 128u;
        // Bits 2..5 of flags hold low 4 bits of (attachment_count + 1); bits 2..3 of payload hold high 2 bits (0..63).
        // Zero preserves unknown totals and stays compatible with older receipts.
        uint8_t payload_bits = p.payload_type == "mseq" ? 2u : p.payload_type == "mframe" ? 1u : 0u;
        if (p.attachment_count >= 0 && p.attachment_count <= int(kMaxBurstScreenshots) + 3) {
            const unsigned enc = unsigned(p.attachment_count) + 1u;
            flags |= uint8_t((enc & 15u) << 2);
            payload_bits |= uint8_t(((enc >> 4) & 3u) << 2);
        }
        payload = payload_bits;
        std::string record(reinterpret_cast<const char*>(this), sizeof(*this));
        const auto hash = HashString("ack1" + digest + record);
        if (!HexDigest(hash)) return false;
        record += hash;
        const int fd = ::open(path.c_str(), O_RDWR | O_APPEND | O_NOFOLLOW | O_NONBLOCK);
        if (fd < 0) return false;
        char saved[64];
        struct stat st{};
        const bool ok = !::fstat(fd, &st) && S_ISREG(st.st_mode) &&
                        ::lseek(fd, -64, SEEK_END) >= 0 && ::read(fd, saved, 64) == 64 &&
                        !std::memcmp(saved, digest.data(), 64) &&
                        ::write(fd, record.data(), record.size()) == static_cast<ssize_t>(record.size()) &&
                        !::fsync(fd);
        return !::close(fd) && ok;
    }

    bool Read(const std::string& path, std::string& digest, UploadProgress& p) {
        if (path.empty()) return false;
        const int fd = ::open(path.c_str(), O_RDONLY | O_NOFOLLOW | O_NONBLOCK);
        if (fd < 0) return false;
        // Bounded startup check. The original slot checksum precedes the receipt.
        std::string tail(64 + sizeof(*this) + 64, '\0');
        struct stat st{};
        const bool ok = !::fstat(fd, &st) && S_ISREG(st.st_mode) &&
                        ::lseek(fd, -static_cast<off_t>(tail.size()), SEEK_END) >= 0 &&
                        ::read(fd, tail.data(), tail.size()) == static_cast<ssize_t>(tail.size());
        if (::close(fd) || !ok || !HexDigest(tail.substr(0, 64)) ||
            HashString("ack1" + tail.substr(0, 64 + sizeof(*this))) != tail.substr(64 + sizeof(*this))) return false;
        std::memcpy(this, tail.data() + 64, sizeof(*this));
        const std::string id(ticket, sizeof(ticket));
        const uint8_t payload_kind = payload & 3u;
        const int count = int(((flags >> 2) & 15u) | (((payload >> 2) & 3u) << 4));
        if (!TicketId(id) || partial > 1 || frames > kMaxFlickerFrames || ((flags & 128) && (flags & 2)) ||
            (payload >> 4) != 0 || count > int(kMaxBurstScreenshots) + 4 || payload_kind > 2) return false;
        digest = tail.substr(0, 64);
        p.state = partial ? UploadState::Partial : UploadState::Done;
        p.report_id = id;
        p.percent = 100;
        p.native_frames = frames;
        p.attachment_count = count - 1;
        p.paused_fallback = flags & 1;
        p.paused_only = flags & 64;
        p.audio_attached = flags & 128;
        p.payload_type = payload_kind == 2 ? "mseq" : payload_kind == 1 ? "mframe" : "none";
        return true;
    }
};
static_assert(sizeof(LocalReceipt) == 64);


bool PendingIo(const std::string& slot, PendingReport& report, bool writing, bool acknowledged = false,
               bool* torn_receipt = nullptr);

// Most of a replay is already compressed. Keep an ordered suffix in small
// independently releasable blocks and spill only the overflow to storage.
// Only the capture writer mutates it. After sealing, both upload passes read
// exactly the same file prefix and RAM suffix, without another full copy.
constexpr size_t kMaxBufferedReplay = kMaxReplayBytes;
class ReplayBuffer {
    using Block = std::unique_ptr<uint8_t[]>;
    std::deque<Block> blocks_;
    size_t size_ = 0;

    static bool WriteAll(int fd, const uint8_t* data, size_t n) {
        while (n) {
            const auto rc = ::write(fd, data, n);
            if (rc < 0 && errno == EINTR) continue;
            if (rc <= 0) return false;
            data += rc;
            n -= size_t(rc);
        }
        return true;
    }

public:
    size_t Size() const { return size_; }
    bool Store(int fd, const uint8_t* data, size_t n, size_t limit) {
        if (!data || n > kReadBlockBytes) return false;
        const size_t max_blocks = std::min(limit, kMaxBufferedReplay) / kReadBlockBytes;
        while (n) {
            auto off = size_ % kReadBlockBytes;
            if (!off) {
                Block b;
                if (blocks_.size() < max_blocks)
                    b.reset(new (std::nothrow) uint8_t[kReadBlockBytes]);
                if (!b) {
                    if (blocks_.empty()) return WriteAll(fd, data, n);
                    if (!WriteAll(fd, blocks_.front().get(), kReadBlockBytes)) return false;
                    b = std::move(blocks_.front());
                    blocks_.pop_front();
                    size_ -= kReadBlockBytes;
                    if (blocks_.size() >= max_blocks) continue;
                }
                blocks_.push_back(std::move(b));
            }
            const auto part = std::min(n, kReadBlockBytes - off);
            std::memcpy(blocks_.back().get() + off, data, part);
            size_ += part;
            data += part;
            n -= part;
        }
        return true;
    }

    // Fill each input block across the boundary. A short disk prefix is
    // corruption, never permission to slide the suffix forward.
    ssize_t Read(int fd, uint64_t prefix, uint64_t offset, uint8_t* out, size_t cap) const {
        if (offset > prefix + size_) return -1;
        size_t got = 0;
        while (offset < prefix && got < cap) {
            const auto rc = ::read(fd, out + got, std::min<uint64_t>(cap - got, prefix - offset));
            if (rc < 0 && errno == EINTR) continue;
            if (rc <= 0) return -1;
            got += size_t(rc);
            offset += size_t(rc);
        }
        while (got < cap && offset < prefix + size_) {
            const size_t pos = offset - prefix;
            const size_t off = pos % kReadBlockBytes;
            const auto part = std::min({cap - got, kReadBlockBytes - off, size_ - pos});
            std::memcpy(out + got, blocks_[pos / kReadBlockBytes].get() + off, part);
            got += part;
            offset += part;
        }
        return ssize_t(got);
    }

    template<typename OnWrite>
    bool Save(int fd, OnWrite progress) const {
        size_t at = 0;
        for (const auto& b : blocks_) {
            const auto part = std::min(size_ - at, kReadBlockBytes);
            if (!WriteAll(fd, b.get(), part)) return false;
            at += part;
            progress(at, size_);
        }
        return at == size_;
    }
};


// Count the exact stream before opening a server-side upload. The existing
// chunking path uses the same block size, level and checksum flag.
template <typename OnRead>
bool MeasureCapture(const std::string& path, const ReplayBuffer& tail, uint64_t& raw, uint64_t& packed,
                    std::string& digest, std::string& packed_digest, const std::atomic<bool>* stop,
                    OnRead on_read) {
    const int fd = ::open(path.c_str(), O_RDONLY | O_NOFOLLOW | O_NONBLOCK);
    if (fd < 0) return false;
    auto* ctx = ZSTD_createCCtx();
    const auto run = [&]() {
        struct stat st{};
        Sha256Hasher hash, stream;
        if (!ctx || ::fstat(fd, &st) || !S_ISREG(st.st_mode) || st.st_size < 0 || (!st.st_size && !tail.Size()) ||
            !hash.Init() || !stream.Init()) return false;
        if (ZSTD_isError(ZSTD_CCtx_setParameter(ctx, ZSTD_c_compressionLevel, 1)) ||
            ZSTD_isError(ZSTD_CCtx_setParameter(ctx, ZSTD_c_checksumFlag, 1))) return false;
        std::vector<uint8_t> input(kReadBlockBytes), output(kReadBlockBytes);
        for (;;) {
            if (stop && stop->load(std::memory_order_acquire)) return false;
            const auto n = tail.Read(fd, st.st_size, raw, input.data(), input.size());
            if (n < 0 || !hash.Update(input.data(), static_cast<size_t>(n))) return false;
            raw += static_cast<uint64_t>(n);
            on_read(raw, static_cast<uint64_t>(st.st_size) + tail.Size());
            ZSTD_inBuffer in{input.data(), static_cast<size_t>(n), 0};
            do {
                ZSTD_outBuffer out{output.data(), output.size(), 0};
                const size_t rc = ZSTD_compressStream2(ctx, &out, &in, n ? ZSTD_e_continue : ZSTD_e_end);
                if (ZSTD_isError(rc) || !stream.Update(output.data(), out.pos)) return false;
                packed += out.pos;
                if (n == 0 && rc == 0)
                    return raw == static_cast<uint64_t>(st.st_size) + tail.Size() && hash.FinishHex(digest) &&
                           stream.FinishHex(packed_digest);
            } while (in.pos != in.size || !n);
        }
    };
    const bool ok = run();
    ZSTD_freeCCtx(ctx);
    return ::close(fd) == 0 && ok;
}


std::string SessionJson(const UncleanExitInfo& info, bool local = false);
bool ReadSessionInfo(const char* path, UncleanExitInfo& info, bool* unavailable = nullptr);

// Keep each prior owner and the original wire identity until its own
// acknowledgement. The retry sidecar is keyed by lock path + incident ID.
constexpr char kInterruptedSuffix[] = ".interrupted-";
struct SessionRecord {
    std::string path;
    UncleanExitInfo info;
    bool bundled = false;
    bool retired = false;

    bool RetireMarker() {
        if (retired) return true;
        // The upload may outlive this marker. A replacement at its path
        // belongs to another session, even if the program is unchanged.
        UncleanExitInfo current;
        if (!ReadSessionInfo(path.c_str(), current) || current.raw_json != info.raw_json ||
            current.local_owner != info.local_owner || ::unlink(path.c_str()) || !SyncParent(path)) return false;
        retired = true;
        return true;
    }
};


struct PendingSessions {
    struct Bundle {
        UncleanExitInfo origin;
        size_t marker;
        bool unavailable = false;
    };
    std::vector<SessionRecord> entries;
    std::vector<Bundle> by_file;
    uint32_t total = 0;
    bool marker_unavailable = false;
    bool context_unavailable = false;
    bool complete = false;

    // An orphan cannot acknowledge a marker or inherit its identity. A
    // matching program, build and capture window can still warn of a
    // different owner. Time alone is insufficient across launches.
    bool OtherOwner(const mcrash::McrashFileHeader& hdr, const std::string& owner) const {
        if (!hdr.program_id || !hdr.git_rev[0]) return false;
        const std::string_view rev(hdr.git_rev, strnlen(hdr.git_rev, sizeof(hdr.git_rev)));
        for (const auto& entry : entries) {
            const auto& info = entry.info;
            if (info.program_id == hdr.program_id && info.git_rev == rev &&
                hdr.timestamp_ns >= info.started_ns &&
                hdr.timestamp_ns - info.started_ns < 24ull * 3600ull * 1000000000ull &&
                !info.local_owner.empty() && info.local_owner != owner) return true;
        }
        return false;
    }

    PendingSessions(const char* path, const std::vector<PendingCrashFile>& files, uint64_t deadline = 0) {
        const auto defer = [&] { return DeferCrashScan(deadline, files.size() + entries.size()); };
        if (defer()) return;
        const std::string dir = ParentDirectory(path);
        const std::string marker(path);
        const std::string prefix = marker.substr(marker.rfind('/') + 1u) + kInterruptedSuffix;
        auto read_marker = [&](SessionRecord& record) {
            bool unavailable = false;
            const bool ok = ReadSessionInfo(record.path.c_str(), record.info, &unavailable);
            if (unavailable) marker_unavailable = true;
            return ok;
        };
        if (auto* d = ::opendir(dir.c_str())) {
            while (!defer()) {
                errno = 0;
                const auto* ent = ::readdir(d);
                if (!ent) {
                    if (errno) marker_unavailable = true;
                    break;
                }
                const std::string_view name(ent->d_name);
                if (!name.starts_with(prefix) || name.size() != prefix.size() + 64u) continue;
                SessionRecord saved{dir + "/" + std::string(name), {}};
                if (read_marker(saved) &&
                    name.substr(prefix.size()) == HashString(SessionJson(saved.info, true)))
                    entries.push_back(std::move(saved));
            }
            ::closedir(d);
        } else if (errno != ENOENT) marker_unavailable = true;
        if (defer()) return;
        SessionRecord current{marker, {}};
        if (read_marker(current)) entries.push_back(std::move(current));
        total = static_cast<uint32_t>(files.size() + entries.size());
        for (const auto& file : files) {
            if (defer()) return;
            UncleanExitInfo source;
            // Use the same validated sidecar for matching and delivery.
            bool unavailable = false;
            if (!ReadSessionInfo((file.full_path + ".ctx").c_str(), source, &unavailable)) {
                if (unavailable) context_unavailable = true;
                by_file.push_back({{}, entries.size(), unavailable});
                continue;
            }
            size_t match = entries.size();
            for (size_t i = 0; i < entries.size(); ++i) {
                const auto& info = entries[i].info;
                if (source.started_ns != info.started_ns || source.git_rev != info.git_rev ||
                    (source.program_id && info.program_id && source.program_id != info.program_id) ||
                    (!source.local_owner.empty() && !info.local_owner.empty() &&
                     source.local_owner != info.local_owner)) continue;
                // One bundle can account for at most one missing session.
                match = i;
                break;
            }
            by_file.push_back({std::move(source), match});
            if (match != entries.size() && !entries[match].bundled) {
                entries[match].bundled = true;
                --total;
            }
        }
        complete = !defer();
    }
};


bool MatchesIncident(const HttpResult& response, const std::string& expected);
bool CrashAcknowledged(const HttpResult& response, const std::string& incident, std::string& id);
bool CrashRemoved(const HttpResult& response, const std::string& incident);
bool ReportAcknowledged(const HttpResult& response, const std::string& expected_id);

} // namespace mariachii::platform::tester::detail

namespace mariachii::platform::tester {

struct ReplaySpool {
    detail::CaptureJournal journal;
    detail::ReplayBuffer tail;
    detail::ReplayStamp finished;
    detail::Sha256Hasher hasher;
    std::string digest;
    uint64_t bytes = 0;
    bool queued = false;
    ~ReplaySpool() { if (!queued) (void)journal.Retire(true); }
};

} // namespace mariachii::platform::tester

#endif // defined(MARIACHII_TESTER_BUILD) && !defined(MARIACHII_PUBLIC_BUILD)
