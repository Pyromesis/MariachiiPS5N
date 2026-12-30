// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "cpu/cpu_state.h"
#include "platform/mcrash.h"
#include "platform/ps5/log.h"
#include "platform/tester_client.h"

#include <arpa/inet.h>
#include <atomic>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <map>
#include <mutex>
#include <netinet/in.h>
#include <openssl/evp.h>
#include <poll.h>
#include <signal.h>
#include <string>
#include <sys/resource.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include <vector>
#include <zstd.h>

namespace {

using namespace mariachii::platform::tester;
namespace mcrash = mariachii::platform::mcrash;

#define CHECK(cond)                                                                           \
    do {                                                                                      \
        if (!(cond)) {                                                                        \
            std::fprintf(stderr, "tester_client_test FAIL at line %d: %s\n", __LINE__, #cond); \
            std::abort();                                                                     \
        }                                                                                     \
    } while (0)

std::string Sha256Hex(const uint8_t* data, size_t len) {
    EVP_MD_CTX* ctx = EVP_MD_CTX_new();
    CHECK(ctx != nullptr);
    CHECK(EVP_DigestInit_ex(ctx, EVP_sha256(), nullptr) == 1);
    if (len > 0) CHECK(EVP_DigestUpdate(ctx, data, len) == 1);
    uint8_t dig[32]{};
    unsigned dlen = 0u;
    CHECK(EVP_DigestFinal_ex(ctx, dig, &dlen) == 1 && dlen == 32u);
    EVP_MD_CTX_free(ctx);
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out(64u, '0');
    for (size_t i = 0u; i < 32u; ++i) {
        out[i * 2u] = kHex[(dig[i] >> 4u) & 0xFu];
        out[i * 2u + 1u] = kHex[dig[i] & 0xFu];
    }
    return out;
}

std::string ProofLines(uint64_t since) {
    std::string result;
    mariachii::platform::CopyLogTail(since, &result, nullptr, 256, "tester_proof:");
    return result;
}

bool ZstdDecompressAll(const std::vector<uint8_t>& comp, std::vector<uint8_t>& out) {
    out.clear();
    ZSTD_DCtx* dctx = ZSTD_createDCtx();
    if (!dctx) return false;
    ZSTD_inBuffer zin{comp.data(), comp.size(), 0u};
    std::vector<uint8_t> tmp(256u * 1024u);
    bool ok = true;
    while (zin.pos < zin.size) {
        ZSTD_outBuffer zout{tmp.data(), tmp.size(), 0u};
        const size_t rc = ZSTD_decompressStream(dctx, &zout, &zin);
        if (ZSTD_isError(rc)) {
            ok = false;
            break;
        }
        out.insert(out.end(), tmp.data(), tmp.data() + zout.pos);
    }
    ZSTD_freeDCtx(dctx);
    return ok;
}

void RemoveDirRecursive(const std::string& path) {
    DIR* dir = ::opendir(path.c_str());
    if (!dir) {
        (void)::unlink(path.c_str());
        return;
    }
    while (struct dirent* ent = ::readdir(dir)) {
        if (std::strcmp(ent->d_name, ".") == 0 || std::strcmp(ent->d_name, "..") == 0) continue;
        std::string child = path + "/" + ent->d_name;
        struct stat st{};
        if (::lstat(child.c_str(), &st) == 0 && S_ISDIR(st.st_mode)) {
            RemoveDirRecursive(child);
        } else {
            (void)::unlink(child.c_str());
        }
    }
    ::closedir(dir);
    (void)::rmdir(path.c_str());
}

bool WriteTextFile(const std::string& path, const std::string& text) {
    const int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) return false;
    size_t off = 0u;
    while (off < text.size()) {
        const ssize_t n = ::write(fd, text.data() + off, text.size() - off);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) {
            ::close(fd);
            return false;
        }
        off += static_cast<size_t>(n);
    }
    ::close(fd);
    return true;
}

bool WriteBinFile(const std::string& path, const std::vector<uint8_t>& data) {
    const int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) return false;
    size_t off = 0u;
    while (off < data.size()) {
        const ssize_t n = ::write(fd, data.data() + off, data.size() - off);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) {
            ::close(fd);
            return false;
        }
        off += static_cast<size_t>(n);
    }
    ::close(fd);
    return true;
}

bool FileExists(const std::string& path) {
    struct stat st{};
    return ::lstat(path.c_str(), &st) == 0;
}

struct MultipartPart {
    std::string name;
    std::vector<uint8_t> data;
};

std::vector<MultipartPart> ParseMultipart(const std::string& content_type, const std::vector<uint8_t>& body) {
    std::vector<MultipartPart> parts;
    const size_t bpos = content_type.find("boundary=");
    if (bpos == std::string::npos) return parts;
    std::string boundary = content_type.substr(bpos + 9u);
    const size_t semi = boundary.find(';');
    if (semi != std::string::npos) boundary = boundary.substr(0u, semi);
    if (boundary.size() >= 2u && boundary.front() == '"' && boundary.back() == '"') {
        boundary = boundary.substr(1u, boundary.size() - 2u);
    }
    const std::string delim = "--" + boundary;
    const std::string body_str(reinterpret_cast<const char*>(body.data()), body.size());
    size_t pos = body_str.find(delim);
    if (pos == std::string::npos) return parts;
    while (pos != std::string::npos) {
        pos += delim.size();
        if (pos + 2u <= body_str.size() && body_str.compare(pos, 2u, "--") == 0) break;
        if (pos + 2u <= body_str.size() && body_str.compare(pos, 2u, "\r\n") == 0) pos += 2u;
        const size_t hdr_end = body_str.find("\r\n\r\n", pos);
        if (hdr_end == std::string::npos) break;
        const std::string hdrs = body_str.substr(pos, hdr_end - pos);
        const size_t data_start = hdr_end + 4u;
        const size_t next = body_str.find("\r\n" + delim, data_start);
        if (next == std::string::npos) break;

        MultipartPart mp;
        const size_t np = hdrs.find("name=\"");
        if (np != std::string::npos) {
            const size_t ne = hdrs.find('"', np + 6u);
            if (ne != std::string::npos) mp.name = hdrs.substr(np + 6u, ne - (np + 6u));
        }
        mp.data.assign(body.begin() + static_cast<ptrdiff_t>(data_start),
                       body.begin() + static_cast<ptrdiff_t>(next));
        parts.push_back(std::move(mp));
        pos = next + 2u;
    }
    return parts;
}

class EphemeralTestServer {
public:
    struct CrashRecord {
        std::string meta_json;
        std::vector<uint8_t> bundle;
    };

    struct ReportState {
        std::string id;
        std::string meta_json;
        std::vector<std::string> part_names;
        std::vector<uint8_t> screenshot;
        std::vector<uint8_t> burst_0;
        std::vector<uint8_t> burst_7;
        std::vector<uint8_t> paused;
        std::map<uint32_t, std::vector<uint8_t>> bursts;
        std::vector<uint32_t> deferred_burst_indices;
        std::vector<std::vector<uint8_t>> chunks;
        std::vector<bool> received;
        std::vector<uint32_t> uploaded_indices;
        std::string complete_json;
        std::vector<uint8_t> reassembled;
        bool completed = false;
        unsigned receipt_checks = 0;
    };

    // Snapshot the real sender while the receiver still owns each response.
    // The server publishes the observations before replying to /complete or
    // closing a deliberately dropped create. No polling a transient UI state.
    struct Transfer {
        UploadProgress connecting, first, posted, chunk0, confirming;
        uint64_t multipart = 0;
    };

    void Watch(const TesterClient& sender) {
        CHECK(!watch_.load());
        transfer_ = {};
        watch_.store(&sender);
    }

    Transfer Observed() const {
        CHECK(!watch_.load());
        return transfer_;
    }

    bool Start(int receive_window = 0) {
        listen_fd_ = ::socket(AF_INET, SOCK_STREAM, 0);
        if (listen_fd_ < 0) return false;
        int yes = 1;
        ::setsockopt(listen_fd_, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof(yes));
        if (receive_window && ::setsockopt(listen_fd_, SOL_SOCKET, SO_RCVBUF, &receive_window, sizeof(receive_window)))
            return false;

        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        addr.sin_port = 0;
        if (::bind(listen_fd_, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) return false;
        socklen_t alen = sizeof(addr);
        if (::getsockname(listen_fd_, reinterpret_cast<sockaddr*>(&addr), &alen) != 0) return false;
        port_ = ntohs(addr.sin_port);
        if (::listen(listen_fd_, 16) != 0) return false;

        stop_.store(false, std::memory_order_release);
        thread_ = std::thread(&EphemeralTestServer::Run, this);
        return true;
    }

    void Stop() {
        stop_.store(true, std::memory_order_release);
        if (listen_fd_ >= 0) {
            ::shutdown(listen_fd_, SHUT_RDWR);
            ::close(listen_fd_);
            listen_fd_ = -1;
        }
        if (thread_.joinable()) thread_.join();
    }

    ~EphemeralTestServer() { Stop(); }

    uint16_t Port() const { return port_; }
    std::string BaseUrl() const { return "http://127.0.0.1:" + std::to_string(port_); }

    // Controls
    std::atomic<int> handshake_status{200};
    std::atomic<int> crash_status{200};
    std::atomic<bool> removed_crash{false};
    std::atomic<bool> fail_chunk1_once{false};
    std::atomic<bool> reject_chunk{false};
    std::atomic<bool> verify_in_background{false};
    std::atomic<bool> throttle_once{false};
    std::atomic<int> limits_status{404};
    std::atomic<bool> extended_limits{false};
    std::atomic<uint32_t> max_burst_frames{59u};
    std::atomic<uint64_t> max_create_bytes{64ull << 20};
    std::atomic<bool> deferred_images{true};
    std::atomic<bool> fail_burst_once{false};
    std::atomic<bool> wrong_receipt{false};
    std::atomic<bool> wrong_incident{false};
    std::atomic<bool> reject_conflict{false};
    std::atomic<bool> lost_create{false};
    std::atomic<bool> lost_crash{false}, stall_crash{false};
    std::atomic<bool> generic_404{false};
    std::atomic<bool> changed_hub{false};
    std::atomic<const char*> block_cleanup{nullptr};
    std::atomic<unsigned> requests{0};
    std::atomic<unsigned> report_creates{0};
    std::atomic<bool> enforce_hardware_binding{false};
    std::atomic<const char*> next_report_headers{nullptr};
    std::string next_report_id_override;
    std::string expected_bearer = "test-secret-key";

    std::vector<CrashRecord> crashes;
    std::vector<ReportState> reports;
    std::mutex handshake_mtx;
    std::vector<std::string> handshake_bodies;
    std::vector<std::string> seen_hardware_ids;
    std::string bound_hardware_id;
    std::string handshake_reply = R"({"ok":true,"tester_name":"TesterOne","required_rev":"abc123","message":"Ready"})";
    std::string outdated_reply =
        R"({"ok":false,"error":"outdated_build","required_rev":"deadbeef0001","message":"Please update"})";

    void SetHandshakeReply(const std::string& reply) {
        std::lock_guard<std::mutex> lk(handshake_mtx);
        handshake_reply = reply;
    }

    void SetOutdatedReply(const std::string& reply) {
        std::lock_guard<std::mutex> lk(handshake_mtx);
        outdated_reply = reply;
    }

    void ResetHardwareBinding() {
        std::lock_guard<std::mutex> lk(handshake_mtx);
        bound_hardware_id.clear();
        seen_hardware_ids.clear();
    }

    std::string BoundHardwareId() {
        std::lock_guard<std::mutex> lk(handshake_mtx);
        return bound_hardware_id;
    }

    std::vector<std::string> SnapshotHardwareIds() {
        std::lock_guard<std::mutex> lk(handshake_mtx);
        return seen_hardware_ids;
    }

    size_t HandshakeBodyCount() {
        std::lock_guard<std::mutex> lk(handshake_mtx);
        return handshake_bodies.size();
    }

    std::vector<std::string> SnapshotHandshakeBodies() {
        std::lock_guard<std::mutex> lk(handshake_mtx);
        return handshake_bodies;
    }

    void ClearHandshakeBodies() {
        std::lock_guard<std::mutex> lk(handshake_mtx);
        handshake_bodies.clear();
    }

    ReportState* FindReport(const std::string& id) {
        for (auto& r : reports) {
            if (r.id == id) return &r;
        }
        return nullptr;
    }

private:
    static UploadProgress AwaitBytes(const TesterClient& sender, uint64_t minimum) {
        // recv can finish just before curl invokes its progress callback.
        // Keep the reply withheld until the sender publishes that transfer.
        const auto deadline = mariachii::platform::NowNs() + 2000000000ull;
        for (;;) {
            const auto progress = sender.GetUploadProgress();
            CHECK(progress.state == UploadState::Uploading && progress.percent < 100);
            if (progress.bytes_sent >= minimum) return progress;
            CHECK(mariachii::platform::NowNs() < deadline);
            std::this_thread::yield();
        }
    }

    static bool ReadExact(int fd, std::vector<uint8_t>& buf, size_t want, size_t already) {
        buf.resize(want);
        size_t pos = already;
        while (pos < want) {
            const ssize_t n = ::recv(fd, buf.data() + pos, want - pos, 0);
            if (n < 0 && errno == EINTR) continue;
            if (n <= 0) return false;
            pos += static_cast<size_t>(n);
        }
        return true;
    }

    bool RecvHttpRequest(int fd, std::string& method, std::string& path,
                         std::string& headers_raw, std::vector<uint8_t>& body) {
        std::string raw;
        char tmp[4096];
        size_t hdr_end = std::string::npos;
        while (hdr_end == std::string::npos) {
            const ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
            if (n < 0 && errno == EINTR) continue;
            if (n <= 0) return false;
            raw.append(tmp, static_cast<size_t>(n));
            hdr_end = raw.find("\r\n\r\n");
            if (raw.size() > 64u * 1024u && hdr_end == std::string::npos) return false;
        }
        headers_raw = raw.substr(0u, hdr_end);
        const size_t body_off = hdr_end + 4u;
        const size_t rl_end = headers_raw.find("\r\n");
        const std::string req_line =
            (rl_end == std::string::npos) ? headers_raw : headers_raw.substr(0u, rl_end);
        const size_t sp1 = req_line.find(' ');
        const size_t sp2 = (sp1 == std::string::npos) ? std::string::npos : req_line.find(' ', sp1 + 1u);
        if (sp1 == std::string::npos || sp2 == std::string::npos) return false;
        method = req_line.substr(0u, sp1);
        path = req_line.substr(sp1 + 1u, sp2 - sp1 - 1u);

        std::string lower_hdrs = headers_raw;
        for (char& c : lower_hdrs) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));

        if (lower_hdrs.find("transfer-encoding: chunked") != std::string::npos) {
            std::string rem = raw.substr(body_off);
            body.clear();
            auto ensure_bytes = [&](size_t need) -> bool {
                while (rem.size() < need) {
                    const ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
                    if (n < 0 && errno == EINTR) continue;
                    if (n <= 0) return false;
                    rem.append(tmp, static_cast<size_t>(n));
                }
                return true;
            };
            for (;;) {
                size_t crlf = rem.find("\r\n");
                while (crlf == std::string::npos) {
                    const ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
                    if (n < 0 && errno == EINTR) continue;
                    if (n <= 0) return false;
                    rem.append(tmp, static_cast<size_t>(n));
                    crlf = rem.find("\r\n");
                }
                const std::string sz_str = rem.substr(0u, crlf);
                const size_t chunk_sz = static_cast<size_t>(std::strtoull(sz_str.c_str(), nullptr, 16));
                rem.erase(0u, crlf + 2u);
                if (chunk_sz == 0u) {
                    (void)ensure_bytes(2u);
                    break;
                }
                if (!ensure_bytes(chunk_sz + 2u)) return false;
                body.insert(body.end(), rem.begin(), rem.begin() + static_cast<ptrdiff_t>(chunk_sz));
                rem.erase(0u, chunk_sz + 2u);
            }
            return true;
        }

        size_t content_len = 0u;
        const size_t cl_pos = lower_hdrs.find("content-length:");
        if (cl_pos != std::string::npos) {
            content_len = static_cast<size_t>(std::strtoull(lower_hdrs.c_str() + cl_pos + 15u, nullptr, 10));
        }
        const size_t have = raw.size() - body_off;
        if (const auto* sender = watch_.load(); sender && path == "/v1/reports" && content_len >= (8u << 20)) {
            // Stop reading at the headers. The old 500 ms throttle hid the
            // first positive transfer until half the multipart body arrived.
            const auto headers_ns = mariachii::platform::NowNs();
            transfer_.first = AwaitBytes(*sender, 1);
            const auto& first = transfer_.first;
            CHECK(first.advanced_ns < headers_ns + 500000000ull);
            CHECK(first.phase == UploadPhase::Sending && first.report_id.empty());
            CHECK(first.bytes_total == content_len && first.bytes_sent < content_len / 2);
            CHECK(first.percent == first.bytes_sent * 100 / content_len);
        }
        body.assign(raw.begin() + static_cast<ptrdiff_t>(body_off), raw.end());
        if (have < content_len) {
            if (!ReadExact(fd, body, content_len, have)) return false;
        } else if (body.size() > content_len) {
            body.resize(content_len);
        }
        return true;
    }

    static std::string FindHeaderValue(const std::string& headers_raw, const char* name) {
        std::string low = headers_raw;
        for (char& c : low) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        std::string key = std::string("\r\n") + name + ":";
        for (char& c : key) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        const size_t p = low.find(key);
        if (p == std::string::npos) return {};
        size_t vs = p + key.size();
        while (vs < headers_raw.size() && headers_raw[vs] == ' ') ++vs;
        size_t ve = headers_raw.find("\r\n", vs);
        if (ve == std::string::npos) ve = headers_raw.size();
        return headers_raw.substr(vs, ve - vs);
    }

    static void SendResponse(int fd, int status, const std::string& json_body, const char* extra = nullptr) {
        const char* reason = "OK";
        if (status == 400) reason = "Bad Request";
        else if (status == 401) reason = "Unauthorized";
        else if (status == 403) reason = "Forbidden";
        else if (status == 404) reason = "Not Found";
        else if (status == 409) reason = "Conflict";
        else if (status == 426) reason = "Upgrade Required";
        else if (status == 500) reason = "Internal Server Error";
        else if (status == 503) reason = "Service Unavailable";

        std::string resp = "HTTP/1.1 " + std::to_string(status) + " " + reason + "\r\n";
        resp += "Content-Type: application/json\r\n";
        resp += "Content-Length: " + std::to_string(json_body.size()) + "\r\n";
        if (extra) resp += extra;
        resp += "Connection: close\r\n\r\n";
        resp += json_body;
        size_t off = 0u;
        while (off < resp.size()) {
            const ssize_t n = ::send(fd, resp.data() + off, resp.size() - off, 0);
            if (n < 0 && errno == EINTR) continue;
            if (n <= 0) break;
            off += static_cast<size_t>(n);
        }
    }

    void HandleClient(int fd) {
        ++requests;
        std::string method, path, hdrs;
        std::vector<uint8_t> body;
        if (!RecvHttpRequest(fd, method, path, hdrs, body)) {
            ::close(fd);
            return;
        }

        const std::string auth = FindHeaderValue(hdrs, "Authorization");
        if (auth != ("Bearer " + expected_bearer) && path != "/v1/handshake") {
            SendResponse(fd, 401, "{\"ok\":false,\"error\":\"revoked_key\",\"message\":\"Unauthorized\"}");
            ::close(fd);
            return;
        }

        const std::string hwid = FindHeaderValue(hdrs, "X-Mariachii-Hardware-Id");
        {
            std::lock_guard<std::mutex> lk(handshake_mtx);
            seen_hardware_ids.push_back(hwid);
            if (enforce_hardware_binding.load(std::memory_order_acquire)) {
                const bool hwid_ok = (hwid.size() == 64u &&
                                      hwid.find_first_not_of("0123456789abcdef") == std::string::npos);
                if (!hwid_ok) {
                    SendResponse(fd, 400, "{\"ok\":false,\"error\":\"hardware_id_required\",\"message\":\"Missing hardware_id\"}");
                    ::close(fd);
                    return;
                }
                if (!bound_hardware_id.empty() && bound_hardware_id != hwid) {
                    SendResponse(fd, 403,
                                 "{\"ok\":false,\"error\":\"hardware_mismatch\",\"message\":\"This tester key is permanently bound to another console.\"}");
                    ::close(fd);
                    return;
                }
                if (path != "/v1/handshake" && bound_hardware_id.empty()) {
                    SendResponse(fd, 403,
                                 "{\"ok\":false,\"error\":\"hardware_mismatch\",\"message\":\"This tester key is permanently bound to another console.\"}");
                    ::close(fd);
                    return;
                }
            }
        }

        if (method == "POST" && path == "/v1/handshake") {
            if (auth != ("Bearer " + expected_bearer)) {
                SendResponse(fd, 401, "{\"ok\":false,\"error\":\"revoked_key\",\"message\":\"Bad key\"}");
                ::close(fd);
                return;
            }
            const int st = handshake_status.load(std::memory_order_acquire);
            if (st == 200) {
                std::string reply;
                {
                    std::lock_guard<std::mutex> lk(handshake_mtx);
                    handshake_bodies.emplace_back(reinterpret_cast<const char*>(body.data()), body.size());
                    if (enforce_hardware_binding.load(std::memory_order_acquire) && bound_hardware_id.empty()) {
                        bound_hardware_id = hwid;
                    }
                    reply = handshake_reply;
                }
                SendResponse(fd, 200, reply);
            } else if (st == 426) {
                std::string reply;
                {
                    std::lock_guard<std::mutex> lk(handshake_mtx);
                    handshake_bodies.emplace_back(reinterpret_cast<const char*>(body.data()), body.size());
                    reply = outdated_reply;
                }
                SendResponse(fd, 426, reply);
            } else if (st == 401 || st == 403) {
                SendResponse(fd, st,
                             "{\"ok\":false,\"error\":\"revoked_key\",\"message\":\"Key revoked\"}");
            } else {
                {
                    std::lock_guard<std::mutex> lk(handshake_mtx);
                    handshake_bodies.emplace_back(reinterpret_cast<const char*>(body.data()), body.size());
                }
                SendResponse(fd, st, "{\"ok\":false,\"error\":\"server_error\"}");
            }
        } else if (method == "POST" && path == "/v1/crashes") {
            if (stall_crash.exchange(false)) {
                ::usleep(800000);
                ::close(fd);
                return;
            }
            if (removed_crash.exchange(false)) {
                SendResponse(fd, 410, R"({"ok":false,"error":"incident_removed"})");
                ::close(fd);
                return;
            }
            const int st = crash_status.load(std::memory_order_acquire);
            if (st != 200) {
                SendResponse(fd, st, "{\"ok\":false,\"error\":\"injected_failure\"}");
                ::close(fd);
                return;
            }
            const std::string ct = FindHeaderValue(hdrs, "Content-Type");
            const auto parts = ParseMultipart(ct, body);
            CrashRecord rec;
            for (const auto& p : parts) {
                if (p.name == "meta") {
                    rec.meta_json.assign(reinterpret_cast<const char*>(p.data.data()), p.data.size());
                } else if (p.name == "bundle") {
                    rec.bundle = p.data;
                }
            }
            crashes.push_back(std::move(rec));
            if (lost_crash.exchange(false)) {
                ::close(fd);
                return;
            }
            char crash_uuid[40]{};
            std::snprintf(crash_uuid, sizeof(crash_uuid), "00000000-0000-4000-8000-%012u",
                          static_cast<unsigned>(crashes.size()));
            SendResponse(fd, 200, std::string("{\"ok\":true,\"crash_id\":\"") + crash_uuid +
                         "\",\"cluster_id\":\"c1\",\"cluster_hits\":1}");
        } else if (method == "POST" && path == "/v1/reports") {
            ++report_creates;
            if (const auto* sender = watch_.load()) {
                transfer_.multipart = body.size();
                transfer_.posted = AwaitBytes(*sender, body.size());
                CHECK(transfer_.posted.report_id.empty() && transfer_.posted.bytes_sent == body.size());
            }
            const std::string ct = FindHeaderValue(hdrs, "Content-Type");
            const auto parts = ParseMultipart(ct, body);
            std::string rid = next_report_id_override;
            if (rid.empty()) {
                char ticket[40]{};
                std::snprintf(ticket, sizeof(ticket), "00000000-0000-4000-8001-%012u",
                              static_cast<unsigned>(++report_seq_));
                rid = ticket;
            }
            next_report_id_override.clear();

            ReportState* existing = FindReport(rid);
            if (!existing) {
                ReportState rs;
                rs.id = rid;
                for (const auto& p : parts) {
                    rs.part_names.push_back(p.name);
                    if (p.name == "meta") {
                        rs.meta_json.assign(reinterpret_cast<const char*>(p.data.data()), p.data.size());
                    } else if (p.name == "screenshot") {
                        rs.screenshot = p.data;
                    } else if (p.name == "burst_0") {
                        rs.burst_0 = p.data;
                        rs.bursts[0u] = p.data;
                    } else if (p.name == "burst_7") {
                        rs.burst_7 = p.data;
                        rs.bursts[7u] = p.data;
                    } else if (p.name.rfind("burst_", 0u) == 0u) {
                        const uint32_t bidx = static_cast<uint32_t>(std::strtoul(p.name.c_str() + 6u, nullptr, 10));
                        rs.bursts[bidx] = p.data;
                        if (bidx == 0u) rs.burst_0 = p.data;
                    } else if (p.name == "paused") {
                        rs.paused = p.data;
                    }
                }
                reports.push_back(std::move(rs));
            }
            if (lost_create.exchange(false)) {
                watch_.store(nullptr);
                ::close(fd);
                return;
            }
            if (wrong_incident.load()) {
                SendResponse(fd, 200, "{\"ok\":true,\"report_id\":\"other\",\"incident_id\":\"other\",\"uploaded\":true}");
            } else if (existing && reject_conflict.exchange(false)) {
                SendResponse(fd, 409, R"({"ok":false,"error":"incident_conflict"})");
            } else if (existing && reject_chunk.load()) {
                SendResponse(fd, 200, "{\"ok\":true,\"report_id\":\"" + rid +
                             "\",\"uploaded\":true,\"status\":\"partial\",\"replay_omitted\":true}");
            } else {
                SendResponse(fd, 200,
                             "{\"ok\":true,\"report_id\":\"" + rid + "\",\"chunk_size\":8388608,\"status\":\"receiving\"}",
                             next_report_headers.exchange(nullptr));
            }
        } else if (method == "GET" && path == "/v1/reports/limits") {
            if (const auto* sender = watch_.load()) {
                transfer_.connecting = sender->GetUploadProgress();
                const auto& p = transfer_.connecting;
                CHECK(p.state == UploadState::Uploading && p.phase == UploadPhase::Connecting);
                CHECK(p.started_ns && p.advanced_ns >= p.started_ns && p.updated_ns >= p.advanced_ns);
                CHECK(!p.bytes_sent && !p.bytes_total && !p.percent && p.report_id.empty());
            }
            if (limits_status.load() == 404)
                SendResponse(fd, 404, generic_404.load() ? "not found" : R"({"ok":false,"error":"invalid_report_id"})");
            else
                SendResponse(fd, limits_status.load(),
                             (extended_limits.load() ?
                              std::string(R"({"ok":true,"incident_ids":true,"max_uncompressed_bytes":10737418240,"max_compressed_bytes":10804527104,)") :
                              std::string(R"({"ok":true,"incident_ids":true,"max_uncompressed_bytes":256,"max_compressed_bytes":128,)")) +
                             R"("max_burst_frames":)" + std::to_string(max_burst_frames.load()) +
                             R"(,"max_create_bytes":)" + std::to_string(max_create_bytes.load()) +
                             R"(,"deferred_images":)" + (deferred_images.load() ? "true" : "false") +
                             R"(,"retry_scope":")" + std::string(64, changed_hub.load() ? 'b' : 'a') + "\"}");
        } else if (method == "GET" && path.rfind("/v1/reports/", 0u) == 0u) {
            const std::string rid = path.substr(12u);
            ReportState* rs = FindReport(rid);
            if (!rs) {
                SendResponse(fd, 404, "{\"ok\":false,\"error\":\"not_found\"}");
            } else if (rs->completed && verify_in_background.load()) {
                std::string ack = "{\"ok\":true,\"report_id\":\"" + rid + "\",";
                if (!rs->receipt_checks++) {
                    SendResponse(fd, 200, ack + R"("uploaded":false,"status":"verifying"})");
                } else {
                    // Echo sizes and digest only once the simulated disk write completes.
                    CHECK(!rs->complete_json.empty() && rs->complete_json.front() == '{');
                    std::string proof = rs->complete_json.substr(1);
                    if (wrong_receipt.load()) {
                        constexpr char key[] = "\"compressed_sha256\":\"";
                        const size_t at = proof.find(key);
                        CHECK(at != std::string::npos);
                        proof[at + sizeof(key) - 1] = 'x';
                    }
                    SendResponse(fd, 200, ack + R"("uploaded":true,"status":"queued",)" + proof);
                }
            } else {
                std::string arr = "[";
                for (size_t i = 0u; i < rs->received.size(); ++i) {
                    if (rs->received[i]) {
                        if (arr.size() > 1u) arr.push_back(',');
                        arr += std::to_string(i);
                    }
                }
                arr.push_back(']');
                SendResponse(fd, 200, "{\"ok\":true,\"report_id\":\"" + rid + "\",\"status\":\"" +
                             (rs->completed ? "queued" : "receiving") + "\",\"received_chunks\":" + arr + "}");
            }
        } else if (method == "POST" && path.rfind("/v1/reports/", 0u) == 0u) {
            const size_t burst_pos = path.find("/burst/");
            const size_t chunk_pos = path.find("/chunk/");
            const size_t comp_pos = path.rfind("/complete");
            if (burst_pos != std::string::npos) {
                const std::string rid = path.substr(12u, burst_pos - 12u);
                const uint32_t bidx = static_cast<uint32_t>(std::strtoul(path.c_str() + burst_pos + 7u, nullptr, 10));
                ReportState* rs = FindReport(rid);
                if (!rs) {
                    SendResponse(fd, 404, "{\"ok\":false,\"error\":\"not_found\"}");
                    ::close(fd);
                    return;
                }
                if (fail_burst_once.exchange(false)) {
                    SendResponse(fd, 503, "{\"ok\":false,\"error\":\"transient\"}");
                    ::close(fd);
                    return;
                }
                const std::string got_sha = FindHeaderValue(hdrs, "X-Burst-Sha256");
                const std::string calc_sha = Sha256Hex(body.data(), body.size());
                if (got_sha != calc_sha) {
                    SendResponse(fd, 409, "{\"ok\":false,\"error\":\"burst_sha256_mismatch\"}");
                    ::close(fd);
                    return;
                }
                rs->bursts[bidx] = body;
                rs->deferred_burst_indices.push_back(bidx);
                SendResponse(fd, 200, "{\"ok\":true,\"idx\":" + std::to_string(bidx) +
                                      ",\"sha256\":\"" + calc_sha + "\"}");
            } else if (chunk_pos != std::string::npos) {
                const std::string rid = path.substr(12u, chunk_pos - 12u);
                const uint32_t idx = static_cast<uint32_t>(std::strtoul(path.c_str() + chunk_pos + 7u, nullptr, 10));
                ReportState* rs = FindReport(rid);
                if (!rs) {
                    SendResponse(fd, 404, "{\"ok\":false,\"error\":\"not_found\"}");
                    ::close(fd);
                    return;
                }
                if (throttle_once.exchange(false)) {
                    SendResponse(fd, 429, R"({"ok":false,"retry_after":1,"error":"rate_limited"})");
                    ::close(fd);
                    return;
                }
                if (reject_chunk.load()) {
                    SendResponse(fd, 413, "{\"ok\":false,\"error\":\"too_large\"}");
                    ::close(fd);
                    return;
                }
                if (idx == 1u && fail_chunk1_once.exchange(false, std::memory_order_acq_rel)) {
                    SendResponse(fd, 503, "{\"ok\":false,\"error\":\"transient\"}");
                    ::close(fd);
                    return;
                }
                const std::string got_sha = FindHeaderValue(hdrs, "X-Chunk-Sha256");
                const std::string calc_sha = Sha256Hex(body.data(), body.size());
                if (got_sha != calc_sha) {
                    SendResponse(fd, 409, "{\"ok\":false,\"error\":\"sha256_mismatch\"}");
                    ::close(fd);
                    return;
                }
                if (rs->chunks.size() <= idx) {
                    rs->chunks.resize(idx + 1u);
                    rs->received.resize(idx + 1u, false);
                }
                rs->chunks[idx] = body;
                rs->received[idx] = true;
                rs->uploaded_indices.push_back(idx);
                if (const auto* sender = watch_.load(); sender && idx == 0)
                    transfer_.chunk0 = AwaitBytes(*sender, transfer_.multipart + body.size());
                SendResponse(fd, 200,
                             "{\"ok\":true,\"idx\":" + std::to_string(idx) + ",\"received_bytes\":" +
                             std::to_string(body.size()) + ",\"sha256\":\"" + calc_sha + "\"}");
            } else if (comp_pos != std::string::npos && comp_pos + 9u == path.size()) {
                const std::string rid = path.substr(12u, comp_pos - 12u);
                ReportState* rs = FindReport(rid);
                if (!rs) {
                    SendResponse(fd, 404, "{\"ok\":false,\"error\":\"not_found\"}");
                    ::close(fd);
                    return;
                }
                rs->complete_json.assign(reinterpret_cast<const char*>(body.data()), body.size());
                rs->reassembled.clear();
                for (size_t i = 0u; i < rs->chunks.size(); ++i) {
                    if (rs->received[i]) {
                        rs->reassembled.insert(rs->reassembled.end(),
                                               rs->chunks[i].begin(), rs->chunks[i].end());
                    }
                }
                rs->completed = true;
                if (const auto* sender = watch_.load()) {
                    transfer_.confirming = sender->GetUploadProgress();
                    const auto& p = transfer_.confirming;
                    CHECK(p.state == UploadState::Uploading && p.phase == UploadPhase::Confirming);
                    CHECK(p.report_id == rid && p.percent == 99 && !p.needs_review && !p.connection_lost);
                    CHECK(p.bytes_sent == p.bytes_total && p.bytes_total == transfer_.multipart + rs->reassembled.size());
                    CHECK(p.started_ns == transfer_.connecting.started_ns && p.advanced_ns >= transfer_.posted.advanced_ns);
                    watch_.store(nullptr);
                }
                if (const auto* blocked = block_cleanup.exchange(nullptr)) {
                    CHECK(!::rename(blocked, (std::string(blocked) + ".held").c_str()));
                    CHECK(!::mkdir(blocked, 0700));
                }
                if (verify_in_background.load()) {
                    CHECK(rs->complete_json.find("\"async_verify\":true") != std::string::npos);
                    SendResponse(fd, 202, "{\"ok\":true,\"report_id\":\"" + rid + "\",\"status\":\"verifying\"}");
                } else {
                    SendResponse(fd, 200, "{\"ok\":true,\"report_id\":\"" +
                                 (wrong_receipt.load() ? "other" : rid) + "\",\"status\":\"queued\"}");
                }
            } else {
                SendResponse(fd, 404, "{\"ok\":false}");
            }
        } else {
            SendResponse(fd, 404, "{\"ok\":false}");
        }
        ::close(fd);
    }

    void Run() {
        while (!stop_.load(std::memory_order_acquire)) {
            pollfd pfd{listen_fd_, POLLIN, 0};
            const int pr = ::poll(&pfd, 1, 50);
            if (pr <= 0) continue;
            const int cfd = ::accept(listen_fd_, nullptr, nullptr);
            if (cfd < 0) continue;
            HandleClient(cfd);
        }
    }

    int listen_fd_ = -1;
    Transfer transfer_;
    std::atomic<const TesterClient*> watch_{nullptr};
    uint16_t port_ = 0u;
    uint32_t report_seq_ = 0u;
    std::atomic<bool> stop_{false};
    std::thread thread_;
};

void TestLoadTesterConfig(const std::string& tmp_dir) {
    const std::string ini_path = tmp_dir + "/tester.ini";
    CHECK(WriteTextFile(ini_path,
                        "# comment\n"
                        "[tester]\n"
                        "server_url = \"https://tester.example.invalid:8443/\"\n"
                        "tester_key = 'abc-key-123'\n"
                        "fallback_ip = 203.0.113.10\n"));
    TesterConfig cfg{};
    CHECK(LoadTesterConfig(ini_path.c_str(), &cfg));
    CHECK(cfg.valid);
    CHECK(cfg.server_url == "https://tester.example.invalid:8443");
    CHECK(cfg.tester_key == "abc-key-123");
    CHECK(cfg.fallback_ip == "203.0.113.10");

    // override_url
    CHECK(LoadTesterConfig(ini_path.c_str(), &cfg, "http://127.0.0.1:9999/"));
    CHECK(cfg.valid);
    CHECK(cfg.server_url == "http://127.0.0.1:9999");

    // Missing file
    TesterConfig missing_cfg{};
    CHECK(!LoadTesterConfig((tmp_dir + "/missing.ini").c_str(), &missing_cfg));
    CHECK(!missing_cfg.valid);

    // Symlink rejection (O_NOFOLLOW)
    const std::string sym_path = tmp_dir + "/sym.ini";
    CHECK(::symlink(ini_path.c_str(), sym_path.c_str()) == 0);
    TesterConfig sym_cfg{};
    CHECK(!LoadTesterConfig(sym_path.c_str(), &sym_cfg));
    CHECK(!sym_cfg.valid);

    // Compile-time / explicit host pinning checks
    CHECK(ServerUrlMatchesRequiredHost("https://ingest.example.invalid/v1", nullptr));
    CHECK(ServerUrlMatchesRequiredHost("https://ingest.example.invalid/v1", ""));
    CHECK(ServerUrlMatchesRequiredHost("https://INGEST.EXAMPLE.INVALID:8443/v1", "ingest.example.invalid"));
    CHECK(!ServerUrlMatchesRequiredHost("https://sub.ingest.example.invalid", "ingest.example.invalid"));
    CHECK(!ServerUrlMatchesRequiredHost("https://ingest.example.invalid.evil.invalid", "ingest.example.invalid"));
    CHECK(!ServerUrlMatchesRequiredHost("https://fake-ingest.example.invalid", "ingest.example.invalid"));
    CHECK(!ServerUrlMatchesRequiredHost("https://evil.invalid", "ingest.example.invalid"));
    CHECK(!ServerUrlMatchesRequiredHost("https://127.0.0.1:8443", "ingest.example.invalid"));

    TesterConfig pin_ok{};
    CHECK(LoadTesterConfig(ini_path.c_str(), &pin_ok, nullptr, "tester.example.invalid"));
    CHECK(pin_ok.valid);
    TesterConfig pin_case{};
    CHECK(LoadTesterConfig(ini_path.c_str(), &pin_case, nullptr, "TESTER.EXAMPLE.INVALID"));
    CHECK(pin_case.valid);
    TesterConfig pin_bad{};
    CHECK(!LoadTesterConfig(ini_path.c_str(), &pin_bad, nullptr, "other.example.invalid"));
    CHECK(!pin_bad.valid);
}

void TestVerifyServerHandshake(EphemeralTestServer& srv) {
    TesterConfig bad_cfg{};
    HandshakeResult hr{};
    CHECK(VerifyServerHandshake(bad_cfg, hr) == HandshakeStatus::MissingConfig);

    TesterConfig cfg{};
    cfg.server_url = srv.BaseUrl();
    cfg.tester_key = "test-secret-key";
    cfg.valid = true;

    // 200 Ok
    srv.handshake_status.store(200);
    CHECK(VerifyServerHandshake(cfg, hr, "PS5 Pro", "PS5") == HandshakeStatus::Ok);
    CHECK(hr.http_status == 200);
    CHECK(hr.tester_name == "TesterOne");
    CHECK(hr.required_rev == "abc123");
    CHECK(hr.server_message == "Ready");

    // A successful transport alone must never start presence or crash recovery.
    for (const char* incomplete : {"{}", R"({"ok":false})", R"({"ok":"true"})",
                                   R"({"meta":{"ok":true}})", R"({"ok":truex})",
                                   R"({"ok":true)", "<html>Not ready</html>"}) {
        srv.SetHandshakeReply(incomplete);
        CHECK(VerifyServerHandshake(cfg, hr) == HandshakeStatus::Offline);
        CHECK(hr.http_status == 200);
    }
    // Both shipped and current hubs include an explicit boolean plus UTC time.
    srv.SetHandshakeReply(R"({"ok": true, "tester_name": "TesterOne", "required_rev": "abc123", )"
                          R"("message": "Ready", "server_time_utc": "2026-01-01T00:00:00+00:00"})");
    CHECK(VerifyServerHandshake(cfg, hr) == HandshakeStatus::Ok);
    CHECK(hr.tester_name == "TesterOne" && hr.required_rev == "abc123" && hr.server_message == "Ready");

    // 426 OutdatedBuild
    srv.handshake_status.store(426);
    CHECK(VerifyServerHandshake(cfg, hr) == HandshakeStatus::OutdatedBuild);
    CHECK(hr.http_status == 426);
    CHECK(hr.required_rev == "deadbeef0001");
    CHECK(hr.server_message == "Please update");

    // 401 & 403 RevokedKey
    srv.handshake_status.store(401);
    CHECK(VerifyServerHandshake(cfg, hr) == HandshakeStatus::RevokedKey);
    srv.handshake_status.store(403);
    CHECK(VerifyServerHandshake(cfg, hr) == HandshakeStatus::RevokedKey);

    // Offline (unused port)
    TesterConfig offline_cfg = cfg;
    offline_cfg.server_url = "http://127.0.0.1:1";
    CHECK(VerifyServerHandshake(offline_cfg, hr) == HandshakeStatus::Offline);
    srv.handshake_status.store(200);
}

void TestMcrashAndCrashUploads(EphemeralTestServer& srv, const std::string& tmp_dir) {
    const std::string pending_dir = tmp_dir + "/pending_crashes";
    const std::string latest_path = tmp_dir + "/latest.mcrash";
    const std::string lock_path = tmp_dir + "/running.lock";

    mcrash::SetOutputPath(latest_path.c_str());
    mcrash::SetPendingCrashesDir(pending_dir.c_str());
    mcrash::BeginSession(0x0100ABCD00001000ull, nullptr, 0u, "Host-tester-unit");
    CHECK(!RefreshRunningIdentity(2, "No marker", lock_path.c_str()));
    CHECK(AcquireRunningLock(lock_path.c_str(), 0, "Loading"));
    CHECK(!RefreshRunningIdentity(2, "Wrong marker", latest_path.c_str()));
    CHECK(RefreshRunningIdentity(0x0100ABCD00001000ull, "TestTitle", lock_path.c_str()));
    struct stat before{}, after{};
    CHECK(::stat(lock_path.c_str(), &before) == 0);
    CHECK(RefreshRunningIdentity(0x0100ABCD00001000ull, "TestTitle", lock_path.c_str()));
    CHECK(::stat(lock_path.c_str(), &after) == 0 && before.st_ino == after.st_ino);
    CHECK(FileExists(lock_path));

    mariachii::cpu::CpuState st{};
    st.core_id = 0u;
    st.pc = 0x08004100ull;
    const size_t nbytes = mcrash::CaptureCpuFault(mcrash::FaultKind::FatalSvcBreak, st, 0x123u);
    CHECK(nbytes > sizeof(mcrash::McrashFileHeader));
    mcrash::EndSession();
    CHECK(FileExists(latest_path));

    // The queued copy must carry the original wire bytes from the writer.
    CHECK(CountPendingCrashes(pending_dir.c_str(), lock_path.c_str()) == 1u);
    std::vector<uint8_t> captured(nbytes);
    const int latest = ::open(latest_path.c_str(), O_RDONLY);
    CHECK(latest >= 0 && ::read(latest, captured.data(), nbytes) == static_cast<ssize_t>(nbytes));
    CHECK(!::close(latest));

    TesterConfig cfg{};
    cfg.server_url = srv.BaseUrl();
    cfg.tester_key = "test-secret-key";
    cfg.valid = true;

    // 1. Server returns 500 -> local .mcrash and running.lock MUST be retained!
    srv.limits_status.store(200);
    srv.crash_status.store(500);
    CrashUploadStats stats{};
    std::string context;
    DIR* dir = ::opendir(pending_dir.c_str());
    CHECK(dir);
    while (auto* ent = ::readdir(dir)) {
        if (std::string(ent->d_name).ends_with(".mcrash.ctx")) context = pending_dir + "/" + ent->d_name;
    }
    CHECK(!::closedir(dir) && !context.empty());
    char buf[4096]{};
    int fd = ::open(context.c_str(), O_RDONLY);
    CHECK(fd >= 0);
    const auto n = ::read(fd, buf, sizeof(buf));
    CHECK(!::close(fd) && n > 0 && n < static_cast<ssize_t>(sizeof(buf)));
    const std::string original(buf, static_cast<size_t>(n));
    const std::string queued = context.substr(0, context.size() - 4);

    // Cross-owner context must still be refused (protects against key spoofing), while
    // missing/torn context must never drop a valid .mcrash bundle.
    const std::string wrong_owner =
        original.substr(0, original.size() - 1) + ",\"local_owner\":\"" + std::string(64, '0') + "\"}";
    CHECK(WriteTextFile(context, wrong_owner));
    srv.crash_status.store(200);
    CHECK(!UploadPendingCrashes(cfg, pending_dir.c_str(), lock_path.c_str(), {}, &stats));
    CHECK(stats.failed == 1 && stats.needs_review == 1 && srv.crashes.empty());
    CHECK(CountPendingCrashes(pending_dir.c_str(), lock_path.c_str()) == 1);

    // Force an actual write failure in the signal path without changing
    // limits in the parent or depending on available disk space.
    CHECK(!::unlink(context.c_str()));
    const char* path = queued.c_str();
    const pid_t pid = ::fork();
    CHECK(pid >= 0);
    if (!pid) {
        const struct rlimit limit{0, 0};
        sigset_t signals{};
        if (::sigemptyset(&signals) || ::sigaddset(&signals, SIGXFSZ) ||
            ::sigprocmask(SIG_BLOCK, &signals, nullptr) || ::setrlimit(RLIMIT_FSIZE, &limit)) ::_exit(1);
        SaveCrashContextFromSignal(path);
        ::_exit(::sigpending(&signals) == 0 && ::sigismember(&signals, SIGXFSZ) == 1 ? 0 : 2);
    }
    int child_status = 0;
    CHECK(::waitpid(pid, &child_status, 0) == pid && WIFEXITED(child_status) && WEXITSTATUS(child_status) == 0);
    CHECK(!FileExists(context));

    // Restore original context and verify server 500 retains the local bundle + lock.
    CHECK(WriteTextFile(context, original));
    srv.crash_status.store(500);
    CHECK(!UploadPendingCrashes(cfg, pending_dir.c_str(), lock_path.c_str(), "klog line 1\n", &stats));
    CHECK(stats.found == 1u);
    CHECK(stats.uploaded == 0u);
    CHECK(stats.failed == 1u);
    CHECK(CountPendingCrashes(pending_dir.c_str(), lock_path.c_str()) == 1u);
    CHECK(FileExists(lock_path));

    // 2. When server recovers (200), upload succeeds and retires bundle + context + lock.
    srv.crash_status.store(200);
    uint32_t cb_done = 0u, cb_total = 0u;
    auto cb = [](void* u, uint32_t d, uint32_t t) {
        auto* pair = static_cast<uint32_t*>(u);
        pair[0] = d;
        pair[1] = t;
    };
    uint32_t cb_pair[2]{0u, 0u};
    const uint64_t bundle_log = mariachii::platform::CurrentLogSeq();
    CHECK(UploadPendingCrashes(cfg, pending_dir.c_str(), lock_path.c_str(), "klog line 1\n",
                               &stats, cb, cb_pair));
    cb_done = cb_pair[0];
    cb_total = cb_pair[1];
    CHECK(cb_done == 1u && cb_total == 1u);
    CHECK(stats.found == 1u);
    CHECK(stats.uploaded == 1u);
    CHECK(stats.failed == 0u);
    CHECK(!stats.unclean_exit_reported);
    CHECK(CountPendingCrashes(pending_dir.c_str(), lock_path.c_str()) == 0u);
    CHECK(!FileExists(lock_path));
    CHECK(srv.crashes.size() == 1u);
    CHECK(srv.crashes[0].meta_json.find("\"kind\":\"mcrash\"") != std::string::npos);
    CHECK(srv.crashes[0].meta_json.find("\"sha256\":\"" + Sha256Hex(srv.crashes[0].bundle.data(), srv.crashes[0].bundle.size()) + "\"") != std::string::npos);
    CHECK(srv.crashes[0].bundle == captured);
    CHECK(srv.crashes[0].meta_json.find("\"prior_session\":{") != std::string::npos);
    CHECK(srv.crashes[0].meta_json.find("TestTitle") != std::string::npos);
    CHECK(srv.crashes[0].meta_json.find("klog line 1") == std::string::npos);
    CHECK(srv.crashes[0].meta_json.find("local_owner") == std::string::npos);
    const auto proof = ProofLines(bundle_log);
    CHECK(proof.find("ref=00000000-0000-4000-8000-000000000001") != std::string::npos);
    CHECK(proof.find("role=bundle bytes=" + std::to_string(nbytes) + " sha256=" +
          Sha256Hex(srv.crashes[0].bundle.data(), nbytes)) != std::string::npos);
    CHECK(proof.find("TestTitle") == std::string::npos && proof.find(tmp_dir) == std::string::npos);

    // 3. Any leftover running.lock (e.g. PS5 OOM SIGKILL, GPU hang CE-108255-1, or
    // freeze) MUST be reported on reopen even when interrupted==0, AND confirmed
    // interruptions (interrupted==1) must remain protected from overwrite/cleanup.
    CHECK(AcquireRunningLock(lock_path.c_str(), 0x0100999900007777ull, "OomHardKillTitle"));
    CHECK(CountPendingCrashes(pending_dir.c_str(), lock_path.c_str()) == 1u);
    CHECK(UploadPendingCrashes(cfg, pending_dir.c_str(), lock_path.c_str(), {}, &stats));
    CHECK(stats.found == 1u && stats.uploaded == 1u && stats.unclean_exit_reported);
    CHECK(!FileExists(lock_path));
    CHECK(srv.crashes.size() == 2u);
    CHECK(srv.crashes.back().meta_json.find("OomHardKillTitle") != std::string::npos);

    // 3b. Confirmed interruption (interrupted==1) still blocks Refresh/Acquire/Release and uploads cleanly.
    CHECK(AcquireRunningLock(lock_path.c_str(), 0x0100999900008888ull, "FreezeTitle"));
    CHECK(ConfirmInterruptedSession(lock_path.c_str()));
    CHECK(!RefreshRunningIdentity(2, "Already interrupted", lock_path.c_str()));
    CHECK(!AcquireRunningLock(lock_path.c_str(), 13, "Unrelated"));
    CHECK(!ReleaseRunningLock(lock_path.c_str()));
    CHECK(CountPendingCrashes(pending_dir.c_str(), lock_path.c_str()) == 1u);
    const uint64_t interruption_log = mariachii::platform::CurrentLogSeq();
    CHECK(UploadPendingCrashes(cfg, pending_dir.c_str(), lock_path.c_str(), "freeze log tail\n", &stats));
    CHECK(stats.found == 1u);
    CHECK(stats.uploaded == 1u);
    CHECK(stats.failed == 0u);
    CHECK(stats.unclean_exit_reported);
    CHECK(!FileExists(lock_path));
    CHECK(srv.crashes.size() == 3u);
    CHECK(srv.crashes.back().meta_json.find("\"kind\":\"unclean_exit\"") != std::string::npos);
    CHECK(srv.crashes.back().meta_json.find("FreezeTitle") != std::string::npos);
    CHECK(srv.crashes.back().meta_json.find("freeze log tail") == std::string::npos);
    CHECK(srv.crashes.back().bundle.empty());
    const auto metadata = ProofLines(interruption_log);
    CHECK(metadata.find("ref=00000000-0000-4000-8000-000000000003") != std::string::npos);
    CHECK(metadata.find("role=meta bytes=" + std::to_string(srv.crashes.back().meta_json.size())) != std::string::npos);
    CHECK(metadata.find("role=bundle") == std::string::npos && metadata.find("FreezeTitle") == std::string::npos);

    // 3c. Early-boot bound_*.mcrash (hdr.program_id == 0 vs .ctx program_id != 0),
    // crash-time origin-bound .mcrash.log sidecar (including GpuHang), AND bound_*.mcrash
    // with missing .ctx MUST all upload cleanly and retire their sidecars!
    {
        CHECK(AcquireRunningLock(lock_path.c_str(), 0x0400555000001000ull, "EarlyBootTitle"));
        mariachii::platform::Log("gpu_hang_test_marker: submission 4242 stalled");
        mcrash::SetPendingCrashesDir(pending_dir.c_str());
        mcrash::BeginSession(0ull, nullptr, 0u, "Host-tester-unit");
        CHECK(mcrash::CaptureCpuFault(mcrash::FaultKind::GpuHang, st, 0x99u) > 0u);
        mcrash::EndSession();
        CHECK(CountPendingCrashes(pending_dir.c_str(), lock_path.c_str()) == 1u);
        CHECK(UploadPendingCrashes(cfg, pending_dir.c_str(), lock_path.c_str(), "next session log should be ignored\n", &stats));
        CHECK(stats.found == 1u && stats.uploaded == 1u && stats.failed == 0u);
        CHECK(!FileExists(lock_path));
        CHECK(srv.crashes.back().meta_json.find("0400555000001000") != std::string::npos);
        CHECK(srv.crashes.back().meta_json.find("EarlyBootTitle") != std::string::npos);
        CHECK(srv.crashes.back().meta_json.find("\"fault_kind\":\"GpuHang\"") != std::string::npos);
        CHECK(srv.crashes.back().meta_json.find("\"log_tail\":") != std::string::npos);
        CHECK(srv.crashes.back().meta_json.find("gpu_hang_test_marker: submission 4242 stalled") != std::string::npos);
        CHECK(srv.crashes.back().meta_json.find("next session log should be ignored") == std::string::npos);
        CHECK(srv.crashes.back().meta_json.find("orphaned") == std::string::npos);

        // Missing .ctx on a bound_*.mcrash must still upload from the bundle header.
        const std::string orphan = pending_dir + "/bound_999999999.mcrash";
        CHECK(WriteBinFile(orphan, captured));
        CHECK(CountPendingCrashes(pending_dir.c_str(), lock_path.c_str()) == 1u);
        CHECK(UploadPendingCrashes(cfg, pending_dir.c_str(), lock_path.c_str(), {}, &stats));
        CHECK(stats.found == 1u && stats.uploaded == 1u && stats.failed == 0u);
        CHECK(!FileExists(orphan));
        CHECK(srv.crashes.back().bundle == captured);
        const auto orphan_status = "\"context_status\":\"orphaned\"";
        CHECK(srv.crashes.back().meta_json.find(orphan_status) != std::string::npos);
        CHECK(srv.crashes.back().meta_json.find("\"prior_session\":null") != std::string::npos);

        // A torn context cannot suppress the report or supply its identity.
        CHECK(WriteBinFile(orphan, captured));
        CHECK(WriteTextFile(orphan + ".ctx", "{\"interrupted\":0,\"title\":\"NotTrusted\""));
        CHECK(UploadPendingCrashes(cfg, pending_dir.c_str(), lock_path.c_str(), {}, &stats));
        CHECK(stats.uploaded == 1 && !FileExists(orphan + ".ctx"));
        CHECK(srv.crashes.back().meta_json.find(orphan_status) != std::string::npos);
        CHECK(srv.crashes.back().meta_json.find("NotTrusted") == std::string::npos);

        // A known different owner must still keep the bundle local.
        const auto sent = srv.crashes.size();
        CHECK(WriteBinFile(orphan, captured));
        CHECK(WriteTextFile(orphan + ".ctx", "{\"interrupted\":0,\"program_id\":13,\"git_rev\":\"v1\","
                            "\"ps5_model\":\"unit\",\"title\":\"Other\",\"started_ns\":100,"
                            "\"local_owner\":\"" + std::string(64, 'b') + "\"}"));
        CHECK(!UploadPendingCrashes(cfg, pending_dir.c_str(), lock_path.c_str(), {}, &stats));
        CHECK(stats.needs_review == 1 && stats.failed == 1 && srv.crashes.size() == sent);
        CHECK(FileExists(orphan) && FileExists(orphan + ".ctx"));
        CHECK(::unlink((orphan + ".ctx").c_str()) == 0 && ::unlink(orphan.c_str()) == 0);
    }

    // An interrupted run belongs to its original tester even after a failed
    // startup retry and an unrelated game that closes normally.
    {
        const auto key = cfg.server_url + "\n" + cfg.tester_key;
        const auto owner = Sha256Hex(reinterpret_cast<const uint8_t*>(key.data()), key.size());
        const std::string previous = tmp_dir + "/retry.lock";
        const auto previous_json = "{\"interrupted\":0,\"program_id\":13,\"git_rev\":\"v1\","
                                   "\"ps5_model\":\"unit\",\"title\":\"Previous\",\"started_ns\":123,"
                                   "\"local_owner\":\"" + owner + "\"}";
        auto while_unreadable = [](const std::string& path, auto check) {
            // Keep the directory writable so a mistaken rename would succeed.
            CHECK(!::chmod(path.c_str(), 0200));
            const bool privileged = !::access(path.c_str(), R_OK);
            const auto saved = path + ".saved";
            if (privileged) {
                // Hosts that bypass mode bits still enforce O_NOFOLLOW.
                CHECK(!::rename(path.c_str(), saved.c_str()));
                CHECK(!::symlink(saved.c_str(), path.c_str()));
            }
            check();
            if (privileged) CHECK(!::rename(saved.c_str(), path.c_str()));
            CHECK(!::chmod(path.c_str(), 0600));
        };
        CHECK(WriteTextFile(previous, previous_json));
        srv.limits_status.store(200);
        srv.crash_status.store(503);
        CHECK(!UploadPendingCrashes(cfg, pending_dir.c_str(), previous.c_str(), {}, &stats));
        CHECK(stats.found == 1 && stats.failed == 1 && FileExists(previous));
        const auto sent = srv.crashes.size();
        while_unreadable(previous, [&] {
            CHECK(!AcquireRunningLock(previous.c_str(), 14, "Must not overwrite"));
        });
        CHECK(AcquireRunningLock(previous.c_str(), 14, "Clean"));
        CHECK(ReleaseRunningLock(previous.c_str()));
        CHECK(CountPendingCrashes(pending_dir.c_str(), previous.c_str()) == 1);
        srv.crash_status.store(200);
        auto other = cfg;
        // Curl normalizes the scheme so the receiver still answers. Only the
        // local owner fingerprint differs, as after changing tester identity.
        other.server_url.replace(0, 4, "HTTP");
        CHECK(!UploadPendingCrashes(other, pending_dir.c_str(), previous.c_str(), {}, &stats));
        CHECK(stats.needs_review == 1 && stats.failed == 1);
        CHECK(srv.crashes.size() == sent && CountPendingCrashes(pending_dir.c_str(), previous.c_str()) == 1);
        CHECK(UploadPendingCrashes(cfg, pending_dir.c_str(), previous.c_str(), {}, &stats));
        CHECK(stats.uploaded == 1 && stats.unclean_exit_reported);
        CHECK(srv.crashes.size() == sent + 1 && srv.crashes.back().meta_json.find("Previous") != std::string::npos);
        CHECK(srv.crashes.back().meta_json.find("local_owner") == std::string::npos);
        CHECK(CountPendingCrashes(pending_dir.c_str(), previous.c_str()) == 0);
        CHECK(UploadPendingCrashes(cfg, pending_dir.c_str(), previous.c_str(), {}, &stats) && !stats.found);

        // A later bundle with no usable sidecar must not acknowledge the archived
        // interruption, even if both occurred close together on the same build.
        const auto orphan = pending_dir + "/bound_456.mcrash";
        for (const bool same_program : {false, true}) {
            CHECK(WriteTextFile(previous, previous_json));
            const uint64_t program = same_program ? 13 : 14;
            auto bytes = captured;
            mcrash::McrashFileHeader header{};
            std::memcpy(&header, bytes.data(), sizeof(header));
            header.timestamp_ns = 456;
            header.program_id = program;
            std::snprintf(header.git_rev, sizeof(header.git_rev), "v1");
            std::memcpy(bytes.data(), &header, sizeof(header));
            CHECK(WriteBinFile(orphan, bytes));
            if (same_program) CHECK(WriteTextFile(orphan + ".ctx", "{\"interrupted\":0,"));
            const auto start = srv.crashes.size();
            auto defer_orphan = [&] {
                CHECK(!UploadPendingCrashes(other, pending_dir.c_str(), previous.c_str(), {}, &stats));
                CHECK(stats.failed && !stats.uploaded && FileExists(orphan));
                CHECK(srv.crashes.size() == start);
            };
            // A read error can hide the only evidence of a different owner,
            // both before and after moving the old marker out of the way.
            if (same_program) while_unreadable(previous, defer_orphan);
            CHECK(AcquireRunningLock(previous.c_str(), program, "Next"));
            CHECK(ReleaseRunningLock(previous.c_str()));
            CHECK(CountPendingCrashes(pending_dir.c_str(), previous.c_str()) == 2);
            if (same_program) {
                std::string archived;
                DIR* directory = ::opendir(tmp_dir.c_str());
                CHECK(directory);
                while (const auto* entry = ::readdir(directory)) {
                    if (std::string(entry->d_name).starts_with("retry.lock.interrupted-"))
                        archived = tmp_dir + "/" + entry->d_name;
                }
                CHECK(!::closedir(directory) && !archived.empty());
                while_unreadable(archived, defer_orphan);
            }

            CHECK(!UploadPendingCrashes(other, pending_dir.c_str(), previous.c_str(), {}, &stats));
            // A different program cannot inherit the old owner's restriction.
            CHECK(stats.needs_review == (same_program ? 2u : 1u));
            CHECK(stats.uploaded == (same_program ? 0u : 1u));
            CHECK(FileExists(orphan) == same_program);
            CHECK(UploadPendingCrashes(cfg, pending_dir.c_str(), previous.c_str(), {}, &stats));
            CHECK(stats.unclean_exit_reported && srv.crashes.size() == start + 2);
            const auto& bundle = srv.crashes[start];
            CHECK(bundle.bundle == bytes && bundle.meta_json.find("Previous") == std::string::npos);
            CHECK(bundle.meta_json.find("\"context_status\":\"orphaned\"") != std::string::npos);
            CHECK(bundle.meta_json.find("\"prior_session\":null") != std::string::npos);
            CHECK(srv.crashes.back().bundle.empty() && srv.crashes.back().meta_json.find("Previous") != std::string::npos);
            CHECK(CountPendingCrashes(pending_dir.c_str(), previous.c_str()) == 0);
        }

        // An inaccessible owner record may be intact. Never retry it as an orphan.
        CHECK(WriteBinFile(orphan, captured));
        CHECK(WriteTextFile(orphan + ".ctx", previous_json));
        const auto before_retry = srv.crashes.size();
        while_unreadable(orphan + ".ctx", [&] {
            CHECK(!UploadPendingCrashes(other, pending_dir.c_str(), previous.c_str(), {}, &stats));
            CHECK(stats.failed == 1 && !stats.uploaded && FileExists(orphan));
        });
        CHECK(!UploadPendingCrashes(other, pending_dir.c_str(), previous.c_str(), {}, &stats));
        CHECK(stats.needs_review == 1 && srv.crashes.size() == before_retry);
        CHECK(UploadPendingCrashes(cfg, pending_dir.c_str(), previous.c_str(), {}, &stats));
        CHECK(stats.uploaded == 1 && srv.crashes.size() == before_retry + 1);
        CHECK(srv.crashes.back().meta_json.find("Previous") != std::string::npos);
        CHECK(srv.crashes.back().meta_json.find("orphaned") == std::string::npos);

        // Losing the marker, sidecar or bundle temporarily must not split
        // one crash into a standalone interruption and a second bundle.
        for (const std::string& unavailable : {previous, orphan + ".ctx", orphan}) {
            const auto independent = pending_dir + "/bound_789.mcrash";
            mcrash::McrashFileHeader header{};
            std::memcpy(&header, captured.data(), sizeof(header));
            CHECK(AcquireRunningLock(previous.c_str(), header.program_id, "Independent"));
            CHECK(WriteBinFile(independent, captured));
            SaveCrashContextFromSignal(independent.c_str());
            CHECK(AcquireRunningLock(previous.c_str(), 14, "Clean"));
            CHECK(ReleaseRunningLock(previous.c_str()));

            auto paired = captured;
            header.program_id = 13;
            header.timestamp_ns = 456;
            std::snprintf(header.git_rev, sizeof(header.git_rev), "v1");
            std::memcpy(paired.data(), &header, sizeof(header));
            CHECK(WriteTextFile(previous, previous_json));
            CHECK(WriteBinFile(orphan, paired));
            CHECK(AttachCrashContext(orphan.c_str(), previous.c_str()));
            CHECK(CountPendingCrashes(pending_dir.c_str(), previous.c_str()) == 2);

            const auto start = srv.crashes.size();
            while_unreadable(unavailable, [&] {
                CHECK(!UploadPendingCrashes(cfg, pending_dir.c_str(), previous.c_str(), {}, &stats));
                CHECK(stats.failed && stats.uploaded == 1 && !stats.unclean_exit_reported);
                CHECK(srv.crashes.size() == start + 1 && srv.crashes.back().bundle == captured);
                CHECK(srv.crashes.back().meta_json.find("Independent") != std::string::npos);
            });
            CHECK(!FileExists(independent) && !FileExists(independent + ".ctx"));
            CHECK(FileExists(previous) && FileExists(orphan) && FileExists(orphan + ".ctx"));
            CHECK(CountPendingCrashes(pending_dir.c_str(), previous.c_str()) == 1);
            CHECK(!UploadPendingCrashes(other, pending_dir.c_str(), previous.c_str(), {}, &stats));
            CHECK(stats.needs_review == 1 && !stats.uploaded && srv.crashes.size() == start + 1);
            CHECK(UploadPendingCrashes(cfg, pending_dir.c_str(), previous.c_str(), {}, &stats));
            CHECK(stats.uploaded == 1 && !stats.unclean_exit_reported && srv.crashes.size() == start + 2);
            CHECK(srv.crashes.back().bundle == paired && srv.crashes.back().meta_json.find("Previous") != std::string::npos);
            CHECK(CountPendingCrashes(pending_dir.c_str(), previous.c_str()) == 0);
        }

        // An unreadable queue is different from a missing or empty queue.
        // No observed records must not be reported as a successful flush.
        const auto directory_test = pending_dir + "/not-a-directory";
        CHECK(WriteTextFile(directory_test, "file"));
        CHECK(!UploadPendingCrashes(cfg, directory_test.c_str(), previous.c_str(), {}, &stats));
        CHECK(stats.failed && !stats.uploaded && !stats.unclean_exit_reported);
        CHECK(UploadPendingCrashes(cfg, (pending_dir + "/missing").c_str(), previous.c_str(), {}, &stats));
        CHECK(!stats.failed && !stats.uploaded && !stats.unclean_exit_reported);

        // A marker can become unavailable between indexing and the receipt.
        // Never leave it behind as a new standalone incident on the next scan.
        for (bool replacement : {false, true}) {
            CHECK(WriteTextFile(previous, previous_json));
            CHECK(WriteBinFile(orphan, captured));
            CHECK(AttachCrashContext(orphan.c_str(), previous.c_str()));
            struct MarkerChange {
                std::string live, saved;
                bool replace;
            } change{previous, previous + ".saved", replacement};
            auto interfere = [](void* data, uint32_t done, uint32_t) {
                if (done) return;
                auto& path = *static_cast<MarkerChange*>(data);
                CHECK(!::rename(path.live.c_str(), path.saved.c_str()));
                if (path.replace) CHECK(WriteTextFile(path.live, "new marker"));
                else CHECK(!::mkdir(path.live.c_str(), 0700));
            };
            const auto prior = srv.crashes.size();
            CHECK(UploadPendingCrashes(cfg, pending_dir.c_str(), previous.c_str(), {}, &stats, interfere, &change));
            CHECK(stats.uploaded == 1 && stats.needs_review == 1 && !stats.unclean_exit_reported);
            CHECK(srv.crashes.size() == prior + 1 && srv.crashes.back().bundle == captured);
            CHECK(FileExists(orphan) && FileExists(orphan + ".ctx"));
            if (replacement) CHECK(FileExists(change.live));
            else CHECK(!::rmdir(change.live.c_str()));
            CHECK(!::rename(change.saved.c_str(), change.live.c_str()));
            CHECK(CountPendingCrashes(pending_dir.c_str(), previous.c_str()) == 1);
            CHECK(UploadPendingCrashes(cfg, pending_dir.c_str(), previous.c_str(), {}, &stats));
            CHECK(stats.uploaded == 1 && !stats.needs_review && !stats.unclean_exit_reported);
            CHECK(srv.crashes.size() == prior + 2 && srv.crashes.back().bundle == captured);
            CHECK(srv.crashes.back().meta_json == srv.crashes[prior].meta_json);
            CHECK(!FileExists(previous) && !FileExists(orphan) && !FileExists(orphan + ".ctx"));
        }

        // The bundle sidecar predates confirmation. Archiving the confirmed
        // marker must still pair the two records and preserve their owner.
        CHECK(WriteTextFile(previous, previous_json));
        CHECK(WriteBinFile(orphan, captured));
        CHECK(AttachCrashContext(orphan.c_str(), previous.c_str()));
        CHECK(ConfirmInterruptedSession(previous.c_str()));
        CHECK(AcquireRunningLock(previous.c_str(), 14, "Clean"));
        CHECK(ReleaseRunningLock(previous.c_str()));
        CHECK(CountPendingCrashes(pending_dir.c_str(), previous.c_str()) == 1);
        const auto before_confirmed = srv.crashes.size();
        CHECK(!UploadPendingCrashes(other, pending_dir.c_str(), previous.c_str(), {}, &stats));
        CHECK(stats.needs_review == 1 && !stats.uploaded && srv.crashes.size() == before_confirmed);
        CHECK(UploadPendingCrashes(cfg, pending_dir.c_str(), previous.c_str(), {}, &stats));
        CHECK(stats.uploaded == 1 && !stats.unclean_exit_reported && srv.crashes.size() == before_confirmed + 1);
        CHECK(srv.crashes.back().bundle == captured);
        CHECK(srv.crashes.back().meta_json.find("Previous") != std::string::npos);
        CHECK(CountPendingCrashes(pending_dir.c_str(), previous.c_str()) == 0);
    }

    CHECK(AcquireRunningLock(lock_path.c_str(), 2, "Local"));
    CHECK(WriteTextFile(lock_path, "External marker"));
    CHECK(!RefreshRunningIdentity(3, "Another", lock_path.c_str()));
    CHECK(!ReleaseRunningLock(lock_path.c_str()) && FileExists(lock_path));

    // 4. ConsumeUncleanExitMarker & ReleaseRunningLock
    CHECK(AcquireRunningLock(lock_path.c_str(), 0x1234ull, "MarkerTitle"));
    UncleanExitInfo uei{};
    CHECK(ConsumeUncleanExitMarker(lock_path.c_str(), &uei));
    CHECK(uei.detected && !uei.confirmed_interrupted && uei.program_id == 0x1234ull && uei.title == "MarkerTitle");
    CHECK(!FileExists(lock_path));
    CHECK(AcquireRunningLock(lock_path.c_str(), 0x1234ull, "MarkerTitle"));
    CHECK(ConfirmInterruptedSession(lock_path.c_str()));
    CHECK(ConsumeUncleanExitMarker(lock_path.c_str(), &uei));
    CHECK(uei.detected && uei.confirmed_interrupted && uei.program_id == 0x1234ull && uei.title == "MarkerTitle");
    CHECK(!FileExists(lock_path));
    CHECK(ReleaseRunningLock(lock_path.c_str()));

    // A Home transition gets one short opportunity to send. The normal
    // startup path must be able to retry the same incident afterwards.
    CHECK(AcquireRunningLock(lock_path.c_str(), 71, "Slow"));
    CHECK(ConfirmInterruptedSession(lock_path.c_str()));
    CHECK(!ReleaseRunningLock(lock_path.c_str()));
    srv.stall_crash.store(true);
    const auto flush_start = mariachii::platform::NowNs();
    CHECK(!UploadPendingCrashes(cfg, pending_dir.c_str(), lock_path.c_str(), {}, &stats, nullptr, nullptr, 150));
    CHECK(mariachii::platform::NowNs() - flush_start < 600000000ull);
    CHECK(!srv.stall_crash.load() && stats.failed == 1 && FileExists(lock_path));
    // Another game can start before delivery recovers. Its own no-bundle
    // fault must survive teardown without losing the first interruption.
    CHECK(AcquireRunningLock(lock_path.c_str(), 73, "Second fault"));
    SaveCrashContextFromSignal(nullptr);
    CHECK(!ReleaseRunningLock(lock_path.c_str()));
    CHECK(CountPendingCrashes(pending_dir.c_str(), lock_path.c_str()) == 2);
    const auto before_relaunch = srv.crashes.size();
    CHECK(UploadPendingCrashes(cfg, pending_dir.c_str(), lock_path.c_str(), {}, &stats));
    CHECK(stats.found == 2 && stats.uploaded == 2 && stats.unclean_exit_reported);
    CHECK(srv.crashes.size() == before_relaunch + 2);
    CHECK(srv.crashes[before_relaunch].meta_json.find("Slow") != std::string::npos);
    CHECK(srv.crashes.back().meta_json.find("Second fault") != std::string::npos);
    CHECK(CountPendingCrashes(pending_dir.c_str(), lock_path.c_str()) == 0);
    CHECK(!FileExists(lock_path));
    CHECK(AcquireRunningLock(lock_path.c_str(), 72, "Fast"));
    CHECK(UploadPendingCrashes(cfg, pending_dir.c_str(), lock_path.c_str(), {}, &stats, nullptr, nullptr, 1000));
    CHECK(stats.uploaded == 1 && !FileExists(lock_path));

    // A generic HTTP 410 must not retire evidence. Only an explicit hub
    // tombstone for this incident can suppress its future retries.
    {
        const auto bundle = pending_dir + "/bound_812.mcrash";
        CHECK(AcquireRunningLock(lock_path.c_str(), 0x0100ABCD00001000ull, "Pending"));
        CHECK(WriteBinFile(bundle, captured));
        SaveCrashContextFromSignal(bundle.c_str());
        srv.crash_status.store(410);
        CHECK(!UploadPendingCrashes(cfg, pending_dir.c_str(), lock_path.c_str(), {}, &stats));
        CHECK(stats.failed == 1 && !stats.uploaded);
        CHECK(FileExists(lock_path) && FileExists(bundle) && FileExists(bundle + ".ctx"));
        srv.crash_status.store(200);
        srv.removed_crash.store(true);
        CHECK(UploadPendingCrashes(cfg, pending_dir.c_str(), lock_path.c_str(), {}, &stats));
        CHECK(!srv.removed_crash.load() && !stats.failed);
        CHECK(!FileExists(lock_path) && !FileExists(bundle) && !FileExists(bundle + ".ctx"));
    }

    // Home must defer a large queue without acting on a partial index.
    // Startup still examines every owner and delivers the eligible incident.
    {
        const auto backlog = tmp_dir + "/backlog";
        const auto marker = backlog + "/running.lock";
        const auto sample = backlog + "/sample";
        CHECK(!::mkdir(backlog.c_str(), 0700));
        CHECK(WriteBinFile(sample, captured));
        constexpr uint32_t count = 129;
        for (uint32_t i = 0; i < count; ++i) {
            const auto copy = backlog + "/bound_" + std::to_string(i) + ".mcrash";
            CHECK(!::link(sample.c_str(), copy.c_str()));
            CHECK(WriteTextFile(copy + ".ctx", wrong_owner));
        }
        CHECK(AcquireRunningLock(marker.c_str(), 74, "Backlog"));
        const auto sent = srv.crashes.size();
        const auto requests = srv.requests.load();
        CHECK(!UploadPendingCrashes(cfg, backlog.c_str(), marker.c_str(), {}, &stats, nullptr, nullptr, 1000));
        CHECK(!stats.found && !stats.uploaded && srv.requests.load() == requests);
        CHECK(FileExists(marker) && CountPendingCrashes(backlog.c_str(), marker.c_str()) == count + 1);
        CHECK(!UploadPendingCrashes(cfg, backlog.c_str(), marker.c_str(), {}, &stats));
        CHECK(stats.found == count + 1 && stats.uploaded == 1 && stats.needs_review == count);
        CHECK(srv.crashes.size() == sent + 1 && srv.crashes.back().meta_json.find("Backlog") != std::string::npos);
        CHECK(!FileExists(marker) && CountPendingCrashes(backlog.c_str(), marker.c_str()) == count);
        RemoveDirRecursive(backlog);
    }

    // Two independent bundles and one confirmed interruption share one next boot.
    const size_t base_crashes = srv.crashes.size();
    for (uint32_t i = 0; i < 3; ++i) {
        const auto title = "Session" + std::to_string(i);
        CHECK(AcquireRunningLock(lock_path.c_str(), 100 + i, title.c_str()));
        // A regular file in place of the queue directory forces the no-bundle path.
        mcrash::SetPendingCrashesDir(i == 2 ? latest_path.c_str() : pending_dir.c_str());
        mcrash::BeginSession(100 + i, nullptr, 0, "Host-tester-unit");
        CHECK(mcrash::CaptureCpuFault(mcrash::FaultKind::FatalSvcBreak, st, 2) > 0);
        mcrash::EndSession();
        CHECK(CountPendingCrashes(pending_dir.c_str(), lock_path.c_str()) == i + 1);
    }
    CHECK(UploadPendingCrashes(cfg, pending_dir.c_str(), lock_path.c_str(), "later boot", &stats));
    CHECK(stats.found == 3 && stats.uploaded == 3 && stats.unclean_exit_reported);
    for (uint32_t i = 0; i < 3; ++i) {
        const auto& item = srv.crashes.at(base_crashes + i);
        CHECK(item.meta_json.find("Session" + std::to_string(i)) != std::string::npos);
        CHECK(item.meta_json.find("later boot") == std::string::npos);
        CHECK(item.bundle.empty() == (i == 2));
    }
    CHECK(CountPendingCrashes(pending_dir.c_str(), lock_path.c_str()) == 0);

    // No idempotency key on an older receiver. A lost ACK must never repeat
    // an automatic POST on legacy receivers; modern receivers retry cleanly.
    srv.limits_status.store(404);
    CHECK(AcquireRunningLock(lock_path.c_str(), 77, "Legacy"));
    CHECK(ConfirmInterruptedSession(lock_path.c_str()));
    srv.lost_crash.store(true);
    CHECK(!UploadPendingCrashes(cfg, pending_dir.c_str(), lock_path.c_str(), {}, &stats));
    const size_t posted = srv.crashes.size();
    CHECK(posted == base_crashes + 4 && FileExists(lock_path));
    CHECK(!UploadPendingCrashes(cfg, pending_dir.c_str(), lock_path.c_str(), {}, &stats));
    CHECK(stats.needs_review == 1 && stats.failed == 1 && stats.uploaded == 0);
    CHECK(srv.crashes.size() == posted && FileExists(lock_path));
    // Upgrading to a modern idempotent receiver recovers the wedged crash cleanly!
    srv.limits_status.store(200);
    srv.lost_crash.store(false);
    CHECK(UploadPendingCrashes(cfg, pending_dir.c_str(), lock_path.c_str(), {}, &stats));
    CHECK(stats.uploaded == 1 && stats.failed == 0 && !FileExists(lock_path));
    const size_t posted_after_modern = srv.crashes.size();
    srv.limits_status.store(404);

    // The earlier queue stored ordinary writer bytes with no context or
    // special header flags. Its first delivery remains byte-for-byte intact.
    const auto historical = tmp_dir + "/historical";
    const auto absent = historical + "/running.lock";
    CHECK(!::mkdir(historical.c_str(), 0700));
    mcrash::McrashFileHeader header{};
    std::memcpy(&header, captured.data(), sizeof(header));
    const auto legacy = historical + "/crash_" + std::to_string(header.timestamp_ns) + ".mcrash";
    CHECK(WriteBinFile(legacy, captured));
    CHECK(UploadPendingCrashes(cfg, historical.c_str(), absent.c_str(), {}, &stats));
    CHECK(stats.found == 1 && stats.uploaded == 1 && !stats.needs_review && !FileExists(legacy));
    CHECK(srv.crashes.size() == posted_after_modern + 1 && srv.crashes.back().bundle == captured);
    CHECK(srv.crashes.back().meta_json.find("\"prior_session\":null") != std::string::npos);
    CHECK(srv.crashes.back().meta_json.find("\"incident_id\":\"" + Sha256Hex(captured.data(), nbytes) +
          "\"") != std::string::npos);
}

void TestMultipartProgress() {
    // Bound the receive window so the entire synthetic image cannot disappear
    // into a loopback socket before the header reader sees the first transfer.
    EphemeralTestServer server;
    CHECK(server.Start(64 << 10));
    server.limits_status.store(200);
    const std::string ticket = "00000000-0000-4000-8000-000000000011";
    server.next_report_id_override = ticket;
    TesterConfig cfg{};
    cfg.server_url = server.BaseUrl();
    cfg.tester_key = server.expected_bearer;
    cfg.valid = true;
    TesterClient sender(nullptr);
    BugReportRequest shot;
    shot.category = BugCategory::Flicker;
    shot.paused_only = shot.paused_fallback = true;
    shot.screenshot_png.resize(8u << 20, 0x5a);
    shot.diagnostics_json = R"({"present":42})";
    server.Watch(sender);
    CHECK(sender.SubmitBugReport(cfg, std::move(shot)));
    const auto deadline = mariachii::platform::NowNs() + 10000000000ull;
    while (sender.Busy() && mariachii::platform::NowNs() < deadline) ::usleep(1000);
    CHECK(!sender.Busy());
    const auto trace = server.Observed();
    const auto sent = sender.GetUploadProgress();
    const auto* record = server.FindReport(ticket);
    CHECK(record && record->completed && record->chunks.empty() && record->screenshot.size() == (8u << 20));
    CHECK(trace.multipart > record->screenshot.size() + record->meta_json.size());
    CHECK(trace.first.bytes_sent && trace.first.started_ns == trace.connecting.started_ns);
    CHECK(trace.first.advanced_ns >= trace.connecting.advanced_ns && trace.first.advanced_ns <= trace.posted.advanced_ns);
    CHECK(trace.posted.phase == UploadPhase::Confirming && trace.posted.percent == 99);
    CHECK(trace.posted.bytes_total == trace.multipart && trace.confirming.report_id == ticket);
    CHECK(sent.state == UploadState::Done && sent.report_id == ticket && sent.percent == 100);
    CHECK(sent.started_ns == trace.first.started_ns && sent.updated_ns >= trace.confirming.updated_ns);
    CHECK(sent.bytes_sent == trace.multipart && sent.bytes_total == trace.multipart);
    CHECK(sent.paused_only && sent.attachment_count == 1 && !sent.needs_review && !sent.connection_lost);
}

void TestBugReportChunkedAndResume(EphemeralTestServer& srv, const std::string& tmp_dir) {
    TesterConfig cfg{};
    cfg.server_url = srv.BaseUrl();
    cfg.tester_key = "test-secret-key";
    cfg.valid = true;

    // Generate 10 MiB (> 9 MiB) incompressible pseudorandom .mframe payload so zstd -1 produces 2 chunks (8 MiB + ~2 MiB).
    const size_t payload_sz = 10u * 1024u * 1024u;
    std::vector<uint8_t> raw_payload(payload_sz);
    uint64_t rng = 0x9E3779B97F4A7C15ull;
    for (size_t i = 0u; i < payload_sz; i += 8u) {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        std::memcpy(raw_payload.data() + i, &rng, 8u);
    }
    const std::string payload_path = tmp_dir + "/capture.mframe";
    CHECK(WriteBinFile(payload_path, raw_payload));

    const std::vector<uint8_t> fake_png = {0x89u, 'P', 'N', 'G', 0x0Du, 0x0Au, 0x1Au, 0x0Au, 1u, 2u, 3u, 4u};
    const std::vector<uint8_t> burst0 = {0x89u, 'P', 'N', 'G', 0x0Du, 0x0Au, 0x1Au, 0x0Au, 9u, 8u};
    const std::vector<uint8_t> paused = {0x89u, 'P', 'N', 'G', 0x0Du, 0x0Au, 0x1Au, 0x0Au, 3u, 7u};

    TesterClient client;
    client.SetCapturingToast("Capturing...");
    CHECK(client.GetUploadProgress().state == UploadState::Capturing);
    client.ClearCapturingToast();
    CHECK(client.GetUploadProgress().state == UploadState::Idle);
    client.SetCapturingToast("Capturing...");
    CHECK(client.GetUploadProgress().state == UploadState::Capturing);

    // 1. Full multi-chunk upload with transient 503 retry on chunk 1
    srv.fail_chunk1_once.store(true);
    BugReportRequest req{};
    req.category = BugCategory::Flicker;
    req.title = "TestScene";
    req.program_id = 0x0100ABCD00001000ull;
    req.notes = "Alternating shadow pass";
    req.ps5_model = "PS5 Fat/Slim";
    req.sim_fat_slim = true;
    req.screenshot_png = fake_png;
    req.extra_screenshots_png.assign(5, burst0);
    req.paused_png = paused;
    for (uint64_t i = 0; i < 6; ++i) req.native_frame_ids.push_back((1ull << 53) + i);
    req.payload_path = payload_path;
    req.payload_type = "mseq";
    req.diagnostics_json = "{\"fps\":59.8,\"dm_free_mib\":1850}";
    req.delete_payload_after_upload = true;

    const uint64_t before_upload = mariachii::platform::CurrentLogSeq();
    srv.next_report_id_override = "00000000-0000-4000-8000-000000000003";
    srv.Watch(client);
    CHECK(client.SubmitBugReport(cfg, std::move(req)));

    // Calling ClearCapturingToast() while upload is active MUST leave Uploading/Compressing intact.
    client.ClearCapturingToast();
    CHECK(client.GetUploadProgress().state != UploadState::Idle);

    // Rejected second SubmitBugReport while in-flight MUST still unlink its temp payload file.
    const std::string rejected_payload = tmp_dir + "/rejected_inflight.mframe";
    CHECK(WriteTextFile(rejected_payload, "temp-payload"));
    CHECK(FileExists(rejected_payload));
    BugReportRequest req_dup{};
    req_dup.category = BugCategory::Graphics;
    req_dup.title = "DupReject";
    req_dup.payload_path = rejected_payload;
    req_dup.payload_type = "mframe";
    req_dup.delete_payload_after_upload = true;
    CHECK(!client.SubmitBugReport(cfg, std::move(req_dup)));
    CHECK(!FileExists(rejected_payload));
    BugReportRequest repeat{};
    repeat.payload_path = payload_path;
    CHECK(!client.SubmitBugReport(cfg, std::move(repeat)));
    CHECK(FileExists(payload_path));

    UploadProgress prog{};
    for (int i = 0; i < 600; ++i) {
        prog = client.GetUploadProgress();
        if (prog.state == UploadState::Done || prog.state == UploadState::Partial || prog.state == UploadState::Failed) break;
        ::usleep(20000);
    }
    CHECK(prog.percent == 100u);
    CHECK(!FileExists(payload_path));

    auto* rep = srv.FindReport(prog.report_id);
    CHECK(rep != nullptr);
    CHECK(rep->completed);
    CHECK(rep->screenshot == fake_png);
    CHECK(rep->burst_0 == burst0);
    CHECK(rep->burst_7 == paused && rep->paused.empty());
    CHECK(prog.state == UploadState::Done && prog.native_frames == 6 && !prog.paused_fallback);
    CHECK(prog.attachment_count == 8); // Six frames, the paused screenshot and one sequence.
    CHECK((rep->part_names == std::vector<std::string>{"meta", "screenshot", "burst_0", "burst_1",
                                                      "burst_2", "burst_3", "burst_4", "burst_7"}));
    CHECK(rep->meta_json.find("\"native_frames\":6") != std::string::npos);
    CHECK(rep->meta_json.find(R"("requested_frames":6,"requested_payload":"mseq")") != std::string::npos);
    CHECK(rep->meta_json.find("\"paused_attachment\":\"burst_7\"") != std::string::npos);
    CHECK(rep->meta_json.find("\"notes\":\"Flicker. 6/6 native frames. Paused screenshot attached. Replay pairing unverified. "
                              "Native IDs (primary first) 9007199254740992, 9007199254740993, "
                              "9007199254740994, 9007199254740995, 9007199254740996, 9007199254740997."
                              "\\nAlternating shadow pass\"") != std::string::npos);
    CHECK(rep->meta_json.find("\"native_frame_ids\":[\"9007199254740992\",\"9007199254740993\","
                              "\"9007199254740994\",\"9007199254740995\",\"9007199254740996\","
                              "\"9007199254740997\"]") != std::string::npos);
    CHECK(rep->meta_json.find("\"fps\":59.8") != std::string::npos);
    CHECK(rep->chunks.size() >= 2u);
    CHECK(rep->reassembled.size() > kUploadChunkSizeBytes);
    // Count MIME framing plus each compressed byte exactly once, even when
    // the receiver rejects the second chunk once and it must be resent.
    const auto trace = srv.Observed();
    const auto total = trace.multipart + rep->reassembled.size();
    CHECK(trace.posted.phase == UploadPhase::Sending && trace.posted.bytes_total == total);
    CHECK(trace.chunk0.phase == UploadPhase::Sending && trace.chunk0.report_id == prog.report_id);
    CHECK(trace.chunk0.bytes_sent == trace.multipart + rep->chunks.front().size());
    CHECK(trace.chunk0.bytes_total == total && trace.chunk0.percent == 100 * trace.chunk0.bytes_sent / total);
    CHECK(trace.posted.advanced_ns <= trace.chunk0.advanced_ns &&
          trace.chunk0.advanced_ns <= trace.confirming.advanced_ns);
    CHECK(prog.report_id == "00000000-0000-4000-8000-000000000003" && trace.confirming.report_id == prog.report_id);
    CHECK(prog.bytes_total == total && prog.bytes_sent == total && prog.started_ns == trace.connecting.started_ns);
    const std::string comp_sha = Sha256Hex(rep->reassembled.data(), rep->reassembled.size());
    const std::string raw_sha = Sha256Hex(raw_payload.data(), raw_payload.size());
    CHECK(rep->meta_json.find("\"payload_sha256\":\"" + raw_sha + "\"") != std::string::npos);
    CHECK(rep->meta_json.find("\"uncompressed_size\":" + std::to_string(raw_payload.size()) + ",") != std::string::npos);
    CHECK(rep->meta_json.find("\"compressed_size\":" + std::to_string(rep->reassembled.size()) + ",") != std::string::npos);
    CHECK(rep->complete_json.find("\"compressed_sha256\":\"" + comp_sha + "\"") != std::string::npos);
    // Older hubs store only diagnostics from the original submission.
    const auto pos = rep->meta_json.find("\"sender\":{\"incident_id\":");
    CHECK(pos != std::string::npos);
    const auto manifest = rep->meta_json.substr(pos);
    const auto proof = ProofLines(before_upload);
    CHECK(proof.find("ref=" + prog.report_id) != std::string::npos);
    CHECK(proof.find("TestScene") == std::string::npos && proof.find("Alternating shadow pass") == std::string::npos);
    CHECK(proof.find(tmp_dir) == std::string::npos && proof.find(cfg.tester_key) == std::string::npos);
    auto check_item = [&](const std::string& role, const std::vector<uint8_t>& bytes) {
        const auto hash = Sha256Hex(bytes.data(), bytes.size());
        const auto size = std::to_string(bytes.size());
        CHECK(manifest.find("\"" + role + "\":[" + size + ",\"" + hash + "\"]") != std::string::npos);
        CHECK(proof.find("role=" + role + " bytes=" + size + " sha256=" + hash) != std::string::npos);
    };
    check_item("screenshot", fake_png);
    for (unsigned i = 0; i < 5; ++i) check_item("burst_" + std::to_string(i), burst0);
    check_item("burst_7", paused);
    check_item("raw", raw_payload);
    check_item("zstd", rep->reassembled);

    std::vector<uint8_t> decompressed;
    CHECK(ZstdDecompressAll(rep->reassembled, decompressed));
    CHECK(decompressed == raw_payload);

    // 2. Chunk resume test via GET /v1/reports/{id}:
    // Pre-populate chunk 0 on the receiver, keeping its exact compressed bytes.
    const std::string resumed_id = "00000000-0000-4000-8000-000000000002";
    const std::string payload_path2 = tmp_dir + "/capture_resume.mframe";
    CHECK(WriteBinFile(payload_path2, raw_payload));

    EphemeralTestServer::ReportState seed;
    seed.id = resumed_id;
    seed.chunks.resize(1u);
    seed.chunks[0] = rep->chunks[0];
    seed.received = {true};
    srv.reports.push_back(std::move(seed));

    std::vector<uint32_t> got_chunks;
    CHECK(QueryUploadedReportChunks(cfg, resumed_id, got_chunks));
    CHECK(got_chunks.size() == 1u && got_chunks[0] == 0u);

    srv.next_report_id_override = resumed_id;
    BugReportRequest req2{};
    req2.category = BugCategory::Graphics;
    req2.title = "ResumeScene";
    req2.screenshot_png = fake_png;
    req2.native_frame_ids = {0};
    req2.diagnostics_json = "{\"present\":0}";
    req2.payload_path = payload_path2;
    req2.payload_type = "mframe";
    req2.delete_payload_after_upload = true;

    client.ClearCompletedProgress();
    CHECK(client.GetUploadProgress().state == UploadState::Idle);
    srv.Watch(client);
    CHECK(client.SubmitBugReport(cfg, std::move(req2)));

    for (int i = 0; i < 600; ++i) {
        prog = client.GetUploadProgress();
        if (prog.state == UploadState::Done || prog.state == UploadState::Failed) break;
        ::usleep(20000);
    }
    CHECK(prog.state == UploadState::Done);
    CHECK(prog.report_id == resumed_id);
    auto* rep2 = srv.FindReport(resumed_id);
    CHECK(rep2 != nullptr && rep2->completed);
    const auto resumed = srv.Observed();
    CHECK(!resumed.chunk0.bytes_sent && resumed.confirming.report_id == resumed_id);
    CHECK(prog.bytes_sent == resumed.multipart + rep2->reassembled.size() && prog.bytes_total == prog.bytes_sent);
    // Chunk 0 was skipped; only chunks >= 1 were uploaded!
    CHECK(rep2->uploaded_indices.size() >= 1u);
    for (uint32_t idx : rep2->uploaded_indices) {
        CHECK(idx != 0u);
    }
    std::vector<uint8_t> decomp2;
    CHECK(ZstdDecompressAll(rep2->reassembled, decomp2));
    CHECK(decomp2 == raw_payload);

    // 3. Payload-free report (AudioInputSoftlock)
    BugReportRequest req3{};
    req3.category = BugCategory::AudioInputSoftlock;
    req3.title = "SoftlockScene";
    req3.screenshot_png = fake_png;
    req3.native_frame_ids = {123};
    req3.symptom = "softlock";
    req3.diagnostics_json = "{\"present\":123}";
    req3.payload_type = "none";
    CHECK(client.SubmitBugReport(cfg, std::move(req3)));
    for (int i = 0; i < 300; ++i) {
        prog = client.GetUploadProgress();
        if (prog.state == UploadState::Done || prog.state == UploadState::Failed) break;
        ::usleep(10000);
    }
    CHECK(prog.state == UploadState::Done);
    CHECK(prog.percent == 100u);
    auto* rep3 = srv.FindReport(prog.report_id);
    CHECK(rep3 != nullptr && rep3->completed);
    CHECK((rep3->part_names == std::vector<std::string>{"meta", "screenshot"}));
    CHECK(rep3->meta_json.find("paused_attachment") == std::string::npos);
    CHECK(rep3->complete_json.find("\"payload_type\":\"none\"") != std::string::npos);
    CHECK(prog.native_frames == 1u && !prog.paused_fallback && prog.payload_type == "none");
    CHECK(prog.attachment_count == 1);

    BugReportRequest fallback{};
    fallback.category = BugCategory::Flicker;
    fallback.screenshot_png = fake_png;
    fallback.paused_fallback = true;
    fallback.capture_error = "Replay timed out";
    fallback.diagnostics_json = "{\"present\":42}";
    CHECK(client.SubmitBugReport(cfg, std::move(fallback)));
    for (int i = 0; i < 300 && client.Busy(); ++i) ::usleep(10000);
    prog = client.GetUploadProgress();
    CHECK(prog.state == UploadState::Partial && !prog.report_id.empty());
    CHECK(prog.paused_fallback && prog.native_frames == 0u && prog.error == "Replay timed out");
    CHECK(prog.attachment_count == 1);
    auto* partial = srv.FindReport(prog.report_id);
    CHECK(partial != nullptr && partial->completed && partial->screenshot == fake_png);
    CHECK((partial->part_names == std::vector<std::string>{"meta", "screenshot"}));
    CHECK(partial->meta_json.find("paused_attachment") == std::string::npos);
    CHECK(!prog.paused_only && partial->meta_json.find("paused_only") == std::string::npos);
    CHECK(partial->meta_json.find("\"requested_frames\":6") != std::string::npos);
    CHECK(partial->meta_json.find("\"requested_payload\":\"mseq\"") != std::string::npos);
    CHECK(partial->meta_json.find("\"capture_error\":\"Replay timed out\"") != std::string::npos);
    CHECK(partial->meta_json.find("\"notes\":\"Flicker (partial). Paused image only. No matching replay.\"")
          != std::string::npos);

    // 4. Failed upload retains a private outbox for an explicit retry after restart.
    const std::string slot = tmp_dir + "/pending";
    const std::string failed_payload = tmp_dir + "/bug_cap_456.mframe";
    CHECK(WriteTextFile(failed_payload, "offline-payload"));
    CHECK(FileExists(failed_payload));
    BugReportRequest req4{};
    req4.category = BugCategory::Performance;
    req4.title = "OfflineFail";
    req4.notes = "Café 🎮";
    req4.screenshot_png = fake_png;
    req4.native_frame_ids = {456};
    req4.diagnostics_json = "{\"present\":456}";
    req4.payload_path = failed_payload;
    req4.payload_type = "mframe";
    req4.delete_payload_after_upload = true;
    auto wait = [](TesterClient& c) {
        for (int i = 0; i < 1000 && c.Busy(); ++i) ::usleep(10000);
        CHECK(!c.Busy());
        return c.GetUploadProgress().state;
    };
    {
        // Force a local journal failure after creating the replay. With no
        // durable ticket there must be neither a send nor an orphaned file.
        const auto sent = srv.requests.load();
        TesterClient rejected(slot.c_str());
        auto invalid = req4;
        invalid.diagnostics_json.assign((2u << 20) + 1, ' ');
        CHECK(rejected.SubmitBugReport(cfg, std::move(invalid)));
        CHECK(wait(rejected) == UploadState::Failed && srv.requests.load() == sent);
        CHECK(!rejected.HasPending() && !FileExists(failed_payload));
        CHECK(WriteTextFile(failed_payload, "offline-payload"));
    }
    srv.limits_status.store(503);
    {
        TesterClient offline(slot.c_str());
        CHECK(offline.SubmitBugReport(cfg, req4));
        CHECK(wait(offline) == UploadState::Retryable);
        CHECK(FileExists(failed_payload) && offline.HasPending());
        CHECK(!offline.SubmitBugReport(cfg, req4));
        CHECK(FileExists(failed_payload));
    }
    srv.limits_status.store(200);
    TesterClient retry(slot.c_str());
    CHECK(retry.HasPending() && retry.RetryPending(cfg));
    CHECK(wait(retry) == UploadState::Done);
    CHECK(srv.reports.back().meta_json.find("\"sender\":") == std::string::npos);
    CHECK(srv.reports.back().meta_json.find("\"notes\":\"Café 🎮\"") != std::string::npos);
    CHECK(!FileExists(failed_payload) && !retry.HasPending());
    const size_t created = srv.reports.size();
    CHECK(WriteTextFile(failed_payload, std::string(257, 'a')));
    auto large = req4;
    large.native_frame_ids = {18446744073709551614ull};
    large.diagnostics_json = R"({"history":[["452",0]],"replay_source_ids":["18446744073709551614"]})";
    CHECK(retry.SubmitBugReport(cfg, large));
    CHECK(wait(retry) == UploadState::Retryable);
    CHECK(srv.reports.size() == created && retry.HasPending() && FileExists(failed_payload));
    CHECK(retry.GetUploadProgress().error.find("exceeds hub limit") != std::string::npos);
    CHECK(retry.RetryPending(cfg) && wait(retry) == UploadState::Retryable);
    CHECK(srv.reports.size() == created && FileExists(failed_payload));
    srv.extended_limits.store(true);
    srv.verify_in_background.store(true);
    srv.throttle_once.store(true);
    CHECK(retry.RetryPending(cfg) && wait(retry) == UploadState::Done);
    CHECK(srv.reports.back().receipt_checks == 2 && !srv.throttle_once.load());
    srv.verify_in_background.store(false);
    CHECK(retry.GetUploadProgress().attachment_count == 2);
    CHECK(srv.reports.back().screenshot == large.screenshot_png && srv.reports.back().completed);
    CHECK(srv.reports.back().meta_json.find("18446744073709551614") != std::string::npos);
    CHECK(srv.reports.back().meta_json.find("replay_source_ids") != std::string::npos);
    CHECK(!FileExists(failed_payload) && !retry.HasPending());
    srv.extended_limits.store(false);

    // Resuming after creation must reuse this receipt and keep the full replay.
    CHECK(WriteTextFile(failed_payload, "payload"));
    srv.reject_chunk.store(true);
    CHECK(retry.SubmitBugReport(cfg, req4));
    CHECK(wait(retry) == UploadState::Retryable);
    CHECK(retry.GetUploadProgress().error.find("upload size") != std::string::npos);
    const auto prior_id = retry.GetUploadProgress().report_id;
    CHECK(!prior_id.empty());
    const size_t receipts = srv.reports.size();
    srv.next_report_id_override = prior_id;
    TesterClient modern_resume(slot.c_str());
    CHECK(modern_resume.HasPending() && !modern_resume.GetUploadProgress().needs_review);
    srv.reject_chunk.store(false);
    CHECK(modern_resume.RetryPending(cfg) && wait(modern_resume) == UploadState::Done);
    prog = modern_resume.GetUploadProgress();
    CHECK(prog.report_id == prior_id && prog.native_frames == 1 && prog.payload_type == "mframe");
    CHECK(prog.attachment_count == 2 && srv.reports.back().completed);
    CHECK(!FileExists(failed_payload) && !modern_resume.HasPending() && srv.reports.size() == receipts);

    // Keep the original intact on a receipt conflict.
    {
        CHECK(WriteTextFile(failed_payload, "small"));
        srv.reject_chunk.store(true);
        CHECK(retry.SubmitBugReport(cfg, large) && wait(retry) == UploadState::Retryable);
        srv.reject_chunk.store(false);
        const auto ticket = retry.GetUploadProgress().report_id;
        CHECK(!ticket.empty() && srv.reports.back().meta_json.find(large.diagnostics_json.substr(
                  1, large.diagnostics_json.size() - 2)) != std::string::npos);
        const auto count = srv.reports.size();
        srv.next_report_id_override = ticket;
        srv.reject_conflict.store(true);
        CHECK(retry.RetryPending(cfg) && wait(retry) == UploadState::Retryable);
        CHECK(FileExists(failed_payload) && retry.HasPending());
        TesterClient reboot(slot.c_str());
        srv.next_report_id_override = ticket;
        CHECK(reboot.RetryPending(cfg) && wait(reboot) == UploadState::Done);
        CHECK(reboot.GetUploadProgress().report_id == ticket && srv.reports.size() == count);
        CHECK(!reboot.HasPending() && !FileExists(failed_payload));
    }

    // A changed file cannot satisfy the original ticket or be removed.
    {
        TesterClient sender(slot.c_str());
        CHECK(WriteTextFile(failed_payload, "original"));
        srv.reject_chunk.store(true);
        CHECK(sender.SubmitBugReport(cfg, req4) && wait(sender) == UploadState::Retryable);
        srv.reject_chunk.store(false);
        CHECK(!sender.GetUploadProgress().report_id.empty());
        CHECK(WriteTextFile(failed_payload, "outside this report"));
        const auto requests = srv.requests.load();
        CHECK(sender.RetryPending(cfg) && wait(sender) == UploadState::Retryable);
        CHECK(srv.requests.load() == requests && sender.HasPending());
        TesterClient next(slot.c_str());
        CHECK(next.DiscardPending() && !next.HasPending() && FileExists(failed_payload));
        CHECK(!::unlink(failed_payload.c_str()));
    }

    // A queue acknowledgement or a receipt with changed bytes is not success.
    {
        CHECK(WriteTextFile(failed_payload, "receipt"));
        srv.verify_in_background.store(true);
        srv.wrong_receipt.store(true);
        TesterClient sender(slot.c_str());
        CHECK(sender.SubmitBugReport(cfg, req4));
        CHECK(wait(sender) == UploadState::Retryable);
        CHECK(sender.GetUploadProgress().needs_review && FileExists(failed_payload) && sender.HasPending());
        CHECK(sender.DiscardPending() && !FileExists(failed_payload));
        srv.wrong_receipt.store(false);
        srv.verify_in_background.store(false);
    }

    // A successful HTTP status for another receipt cannot retire this slot.
    CHECK(WriteTextFile(failed_payload, "receipt"));
    srv.wrong_receipt.store(true);
    srv.next_report_id_override = "00000000-0000-4000-8000-000000000004";
    const uint64_t rejected_log = mariachii::platform::CurrentLogSeq();
    CHECK(retry.SubmitBugReport(cfg, req4));
    CHECK(wait(retry) == UploadState::Retryable);
    CHECK(ProofLines(rejected_log).empty());
    CHECK(FileExists(failed_payload) && retry.HasPending());
    srv.wrong_receipt.store(false);
    srv.wrong_incident.store(true);
    CHECK(retry.RetryPending(cfg));
    CHECK(wait(retry) == UploadState::Retryable);
    CHECK(FileExists(failed_payload) && retry.HasPending() && retry.GetUploadProgress().report_id.empty());
    srv.wrong_incident.store(false);
    auto other = cfg;
    other.tester_key += "different";
    CHECK(retry.RetryPending(other));
    CHECK(wait(retry) == UploadState::Retryable);
    CHECK(retry.DiscardPending());
    CHECK(!FileExists(failed_payload) && !retry.HasPending());

    // A replay filename is not ownership. Neither discard nor a full
    // retry may unlink a different file that arrived while the app was off.
    for (int i = 0; i < 6; ++i) {
        const bool discard = i % 2 == 0;
        const auto held = failed_payload + ".ours";
        CHECK(WriteTextFile(failed_payload, "source1"));
        if (i >= 4) {
            const timespec initial[2] = {{1, 0}, {1, 0}};
            CHECK(!::utimensat(AT_FDCWD, failed_payload.c_str(), initial, 0));
        }
        srv.limits_status.store(503);
        {
            TesterClient first(slot.c_str());
            CHECK(first.SubmitBugReport(cfg, req4) && wait(first) == UploadState::Retryable);
        }
        if (i < 4) CHECK(!::rename(failed_payload.c_str(), held.c_str()));
        // Different content, identical bytes on a new inode, or an in-place edit.
        CHECK(WriteTextFile(failed_payload, i == 2 || i == 3 ? "source1" : "other02"));
        srv.limits_status.store(200);
        TesterClient reboot(slot.c_str());
        CHECK(reboot.HasPending());
        const auto requests = srv.requests.load();
        CHECK(reboot.RetryPending(cfg) && wait(reboot) == UploadState::Retryable);
        CHECK(requests == srv.requests.load() && reboot.HasPending() && FileExists(failed_payload));
        if (!discard) {
            CHECK(reboot.RetryPending(cfg) && wait(reboot) == UploadState::Retryable);
            CHECK(reboot.HasPending() && FileExists(failed_payload));
        }
        CHECK(reboot.DiscardPending());
        CHECK(requests == srv.requests.load());
        CHECK(!reboot.HasPending() && FileExists(failed_payload));
        CHECK(!::unlink(failed_payload.c_str()));
        if (i < 4) CHECK(!::unlink(held.c_str()));
    }

    // Explicit cancellation and process shutdown both retain the first request.
    for (bool shutdown : {false, true}) {
        CHECK(WriteTextFile(failed_payload, "cancel"));
        TesterClient closing(slot.c_str());
        CHECK(closing.SubmitBugReport(cfg, req4));
        if (shutdown) closing.Shutdown();
        else closing.CancelUpload();
        CHECK(wait(closing) == UploadState::Canceled);
        CHECK(closing.HasPending() && FileExists(failed_payload));
        CHECK(retry.RetryPending(cfg));
        CHECK(wait(retry) == UploadState::Done);
        CHECK(retry.GetUploadProgress().payload_type == "mframe");
        CHECK(!FileExists(failed_payload) && !retry.HasPending());
    }
    srv.limits_status.store(404);

    // A legacy retry after a pre-create failure must retain replay IDs.
    // Keep the adjacent counters and matching text in a user note unchanged.
    {
        auto sample = large;
        sample.notes = "replay_source_ids";
        sample.diagnostics_json = R"({"replay_source_ids" : ["18446744073709551614"],"sample":123})";
        CHECK(WriteTextFile(failed_payload, "legacy"));
        srv.limits_status.store(503);
        CHECK(retry.SubmitBugReport(cfg, sample) && wait(retry) == UploadState::Retryable);
        srv.limits_status.store(404);
        TesterClient reboot(slot.c_str());
        CHECK(reboot.RetryPending(cfg) && wait(reboot) == UploadState::Done);
        const auto& resumed = srv.reports.back();
        CHECK(resumed.screenshot == sample.screenshot_png && resumed.completed);
        CHECK(resumed.meta_json.find("18446744073709551614") != std::string::npos);
        CHECK(resumed.meta_json.find("replay_source_ids") != std::string::npos);
        CHECK(!FileExists(failed_payload) && !reboot.HasPending());
    }

    // Only a valid opaque edge identifier may survive without an origin trace.
    auto route = [&](int limits, const char* headers, const char* expected) {
        srv.limits_status.store(limits);
        srv.next_report_headers.store(headers);
        const auto first = mariachii::platform::CurrentLogSeq();
        BugReportRequest sample;
        sample.screenshot_png = paused;
        sample.paused_only = sample.paused_fallback = true;
        sample.diagnostics_json = "{}";
        CHECK(retry.SubmitBugReport(cfg, sample) && wait(retry) == UploadState::Done);
        std::string edge, trace;
        mariachii::platform::CopyLogTail(first, &edge, nullptr, 32, "tester_edge:");
        mariachii::platform::CopyLogTail(first, &trace, nullptr, 32, "tester_route:");
        if (!expected) {
            CHECK(edge.empty() && trace.empty());
            return;
        }
        const auto id = retry.GetUploadProgress().report_id;
        const std::string line = std::string(expected) + " ref=" + id + " edge=0123456789abcdef";
        CHECK((limits == 404 ? trace : edge).empty());
        const auto& log = limits == 404 ? edge : trace;
        CHECK(log.find(line) != std::string::npos && log.find("XYZ") == std::string::npos);
        CHECK(log.find("ignored") == std::string::npos && log.find(cfg.server_url) == std::string::npos);
    };
    route(200, "X-Mariachii-Trace: 11112222333344445555666677778888\r\nCF-Ray: 0123456789ABCDEF-XYZ\r\n",
          "tester_route: trace=11112222333344445555666677778888");
    route(404, "CF-Ray: 0123456789ABCDEF-XYZ\r\nX-Other: ignored\r\n", "tester_edge:");
    route(404, "CF-Ray: 0123456789abcdef\r\nCF-Ray: 0123456789abcdef\r\n", nullptr);
    route(404, "CF-Ray: 0123456789abcdef-wrong\r\n", nullptr);
    route(404, "CF-Ray: 0123456789abcdef\r\nX-Mariachii-Trace: ignored\r\n", nullptr);

    // The legacy inspector shows notes. Preserve a separately tagged pause
    // without changing the primary, native frame count or original text.
    {
        BugReportRequest input;
        input.category = BugCategory::AudioInputSoftlock;
        input.symptom = "input";
        input.notes = "Je vois \"A\"\n脇 🎮";
        input.screenshot_png = fake_png;
        input.paused_png = paused;
        input.native_frame_ids = {18446744073709551615ull};
        input.diagnostics_json = "{\"sample\":1}";
        const auto count = srv.report_creates.load();
        CHECK(retry.SubmitBugReport(cfg, input) && wait(retry) == UploadState::Done);
        const auto& native = srv.reports.back();
        CHECK((native.part_names == std::vector<std::string>{"meta", "screenshot", "burst_7"}));
        CHECK(native.screenshot == fake_png && native.burst_7 == paused && native.paused.empty());
        CHECK(native.meta_json.find("\"paused_attachment\":\"burst_7\"") != std::string::npos);
        CHECK(native.meta_json.find("\"native_frames\":1") != std::string::npos);
        CHECK(native.meta_json.find("\"notes\":\"Input. 1/1 native frame. Paused screenshot attached. "
                                    "No replay requested. Native ID 18446744073709551615."
                                    "\\nJe vois \\\"A\\\"\\n脇 🎮\"") != std::string::npos);

        // A pre-create interruption retains every image, ID and the original note.
        srv.limits_status.store(503);
        CHECK(retry.SubmitBugReport(cfg, input) && wait(retry) == UploadState::Retryable);
        CHECK(retry.HasPending() && srv.report_creates.load() == count + 1);
        srv.limits_status.store(404);
        TesterClient relaunch(slot.c_str());
        CHECK(relaunch.RetryPending(cfg) && wait(relaunch) == UploadState::Done);
        const auto& resumed = srv.reports.back();
        CHECK(resumed.screenshot == fake_png && resumed.burst_7 == paused);
        CHECK(resumed.meta_json.find("18446744073709551615") != std::string::npos);
        CHECK(resumed.meta_json.find("Je vois \\\"A\\\"\\n脇 🎮") != std::string::npos);
        CHECK(!relaunch.HasPending() && srv.report_creates.load() == count + 2);

        // The receiver keeps 8192 Unicode characters. Never truncate a tester's
        // text or let an invalid byte sequence turn a create into an unknown outcome.
        const std::string prefix = "Input. 1/1 native frame. Paused screenshot attached. "
                                   "No replay requested. Native ID 18446744073709551615.";
        input.notes = std::string(8192 - prefix.size() - 2, 'a') + "🎮";
        CHECK(retry.SubmitBugReport(cfg, input) && wait(retry) == UploadState::Done);
        CHECK(srv.reports.back().meta_json.find("\"notes\":\"" + prefix + "\\n" + input.notes + "\"")
              != std::string::npos);
        for (const auto& bad : {input.notes + "a", std::string("incomplete \xF0\x9F")}) {
            input.notes = bad;
            CHECK(retry.SubmitBugReport(cfg, input) && wait(retry) == UploadState::Retryable);
            CHECK(retry.HasPending() && !retry.GetUploadProgress().needs_review);
            CHECK(srv.report_creates.load() == count + 3 && retry.DiscardPending());
        }
    }

    // An untagged eighth burst image still belongs to the native sequence.
    // A conflicting pause must not overwrite it or create a truncated report.
    {
        BugReportRequest full;
        full.category = BugCategory::Flicker;
        full.diagnostics_json = "{}";
        full.screenshot_png = fake_png;
        full.extra_screenshots_png.assign(8, burst0);
        full.native_frame_ids = {10, 11, 12, 13, 14, 15, 16, 17, 18};
        CHECK(retry.SubmitBugReport(cfg, full) && wait(retry) == UploadState::Partial);
        const auto& native = srv.reports.back();
        CHECK(native.burst_7 == burst0 && native.part_names.size() == 10 && native.paused.empty());
        CHECK(native.meta_json.find("paused_attachment") == std::string::npos);
        CHECK(native.meta_json.find("\"native_frames\":9") != std::string::npos);
        full.paused_png = paused;
        const auto before = srv.report_creates.load();
        CHECK(retry.SubmitBugReport(cfg, full) && wait(retry) == UploadState::Retryable);
        CHECK(retry.HasPending() && retry.GetUploadProgress().error.find("slot") != std::string::npos);
        TesterClient again(slot.c_str());
        CHECK(again.RetryPending(cfg) && wait(again) == UploadState::Retryable);
        CHECK(srv.report_creates.load() == before && again.DiscardPending());

        // The current hub has a separate role, even with every slot occupied.
        srv.limits_status.store(200);
        full.notes = "Écran figé";
        CHECK(retry.SubmitBugReport(cfg, full) && wait(retry) == UploadState::Partial);
        const auto& modern = srv.reports.back();
        CHECK(modern.paused == paused && modern.burst_7 == burst0 && modern.part_names.size() == 11);
        CHECK(modern.meta_json.find("paused_attachment") == std::string::npos);
        CHECK(modern.meta_json.find("\"notes\":\"Écran figé\"") != std::string::npos);
        srv.limits_status.store(404);
    }

    // An uncertain create needs review immediately, even after a restart.
    for (bool dropped : {true, false}) {
        CHECK(WriteTextFile(failed_payload, "ambiguous"));
        srv.limits_status.store(404);
        srv.lost_create.store(dropped);
        srv.wrong_receipt.store(!dropped);
        srv.next_report_id_override = dropped ? "00000000-0000-4000-8000-000000000009"
                                             : "00000000-0000-4000-8000-000000000010";
        const std::string known_ticket = dropped ? "" : srv.next_report_id_override;
        srv.Watch(retry);
        CHECK(retry.SubmitBugReport(cfg, req4));
        CHECK(wait(retry) == UploadState::Retryable);
        const auto uncertain = srv.Observed();
        const auto result = retry.GetUploadProgress();
        CHECK(result.error.find("admin") != std::string::npos && result.needs_review && result.percent < 100);
        CHECK(result.report_id == known_ticket && result.connection_lost == dropped);
        CHECK(result.bytes_total == uncertain.posted.bytes_total && result.bytes_total > uncertain.multipart);
        CHECK(result.bytes_sent == (dropped ? uncertain.multipart : result.bytes_total));
        CHECK(result.phase == (dropped ? UploadPhase::Sending : UploadPhase::Confirming));
        srv.wrong_receipt.store(false);
        const auto posted = srv.reports.size();
        const auto creates = srv.report_creates.load();
        const auto network_calls = srv.requests.load();
        TesterClient reboot(slot.c_str());
        CHECK(reboot.HasPending() && reboot.GetUploadProgress().needs_review);
        CHECK(reboot.GetUploadProgress().error.find("admin") != std::string::npos);
        CHECK(reboot.GetUploadProgress().report_id == known_ticket);
        CHECK(srv.requests.load() == network_calls && FileExists(failed_payload));
        for (const int status : {404, 200}) {
            srv.limits_status.store(status);
            CHECK(reboot.RetryPending(cfg));
            CHECK(wait(reboot) == UploadState::Retryable);
            CHECK(reboot.GetUploadProgress().error.find("admin") != std::string::npos);
            CHECK(reboot.HasPending() && FileExists(failed_payload) && srv.reports.size() == posted);
            CHECK(srv.report_creates.load() == creates && reboot.GetUploadProgress().needs_review);
            CHECK(reboot.GetUploadProgress().report_id == known_ticket && srv.requests.load() == network_calls);
        }
        CHECK(reboot.DiscardPending());
    }
    srv.limits_status.store(404);

    // A proxy error must not downgrade a modern submission to a legacy POST.
    CHECK(WriteTextFile(failed_payload, "legacy"));
    const auto initial = srv.reports.size();
    srv.generic_404.store(true);
    CHECK(retry.SubmitBugReport(cfg, req4));
    CHECK(wait(retry) == UploadState::Retryable);
    CHECK(srv.reports.size() == initial && FileExists(failed_payload));
    srv.generic_404.store(false);
    const std::string legacy_id = "00000000-0000-4000-8000-000000000008";
    const auto before_create = srv.report_creates.load();
    srv.next_report_id_override = legacy_id;
    srv.reject_chunk.store(true);
    CHECK(retry.RetryPending(cfg));
    CHECK(wait(retry) == UploadState::Retryable);
    CHECK(retry.GetUploadProgress().report_id == legacy_id && srv.reports.size() == initial + 1);
    CHECK(!retry.GetUploadProgress().needs_review);
    const auto original_meta = srv.FindReport(legacy_id)->meta_json;
    CHECK(original_meta.find("\"notes\":\"Performance. 1/1 native frame. Replay pairing unverified. "
                             "Native ID 456.\\nCafé 🎮\"") != std::string::npos);
    srv.reject_chunk.store(false);
    {
        TesterClient reboot(slot.c_str());
        CHECK(reboot.GetUploadProgress().report_id == legacy_id && !reboot.GetUploadProgress().needs_review);
        CHECK(srv.reports.size() == initial + 1 && FileExists(failed_payload));
        CHECK(reboot.RetryPending(cfg));
        CHECK(wait(reboot) == UploadState::Done);
        CHECK(reboot.GetUploadProgress().report_id == legacy_id && srv.reports.size() == initial + 1);
        CHECK(srv.FindReport(legacy_id)->completed && !FileExists(failed_payload) && !reboot.HasPending());
        CHECK(srv.report_creates.load() == before_create + 1 && srv.FindReport(legacy_id)->meta_json == original_meta);
    }
    // Replay interrupted creates from both earlier clients and the current
    // one. Each resumed proof must match what the receiver already stored.
    enum class TicketFormat { Plain, PlainOmitted, PreviewOmitted, Tagged };
    for (auto format : {TicketFormat::Plain, TicketFormat::PlainOmitted,
                        TicketFormat::PreviewOmitted, TicketFormat::Tagged}) {
        CHECK(WriteTextFile(failed_payload, "previous"));
        srv.reject_chunk.store(true);
        auto request = req4;
        if (format != TicketFormat::Plain) request.paused_png = paused;
        CHECK(retry.SubmitBugReport(cfg, request) && wait(retry) == UploadState::Retryable);
        srv.reject_chunk.store(false);
        const auto id = retry.GetUploadProgress().report_id;
        auto* old = srv.FindReport(id);
        CHECK(old);
        const std::string field = "\"incident_id\":\"";
        const auto key = old->meta_json.find(field);
        CHECK(key != std::string::npos);
        const auto attempt = slot + ".attempt-" + old->meta_json.substr(key + field.size(), 64);
        const int fd = ::open(attempt.c_str(), O_RDONLY);
        char binding[64];
        CHECK(fd >= 0 && ::read(fd, binding, sizeof(binding)) == sizeof(binding) && !::close(fd));
        const auto original = std::string(binding, sizeof(binding)) + id;
        auto hash = [](const std::string& s) {
            return Sha256Hex(reinterpret_cast<const uint8_t*>(s.data()), s.size());
        };
        const bool omitted = format == TicketFormat::PlainOmitted || format == TicketFormat::PreviewOmitted;
        const bool tagged = format == TicketFormat::Tagged;
        const auto paused_hash = Sha256Hex(paused.data(), paused.size());
        if (!tagged) {
            const auto check = hash((format == TicketFormat::PreviewOmitted ? "notes1" : "") + original);
            CHECK(WriteTextFile(attempt, original + check));
            auto replace = [&](const std::string& from, const std::string& to) {
                const auto at = old->meta_json.find(from);
                CHECK(at != std::string::npos);
                old->meta_json.replace(at, from.size(), to);
            };
            if (omitted) {
                CHECK(old->burst_7 == paused && old->part_names.back() == "burst_7");
                old->part_names.pop_back();
                old->burst_7.clear();
                replace(",\"burst_7\":[" + std::to_string(paused.size()) + ",\"" + paused_hash + "\"]", "");
                replace(",\"paused_attachment\":\"burst_7\"", "");
                replace("\"capture_error\":\"\"", "\"capture_error\":\"Older hub omitted the separate paused image\"");
                replace("Performance. 1/1 native frame. Paused screenshot attached. ",
                        "Performance (partial). 1/1 native frame. Separate paused image omitted. ");
            }
            if (format == TicketFormat::Plain || format == TicketFormat::PlainOmitted) {
                const std::string label = omitted ? "Performance (partial). 1/1 native frame. Separate paused image omitted. " :
                                                    "Performance. 1/1 native frame. ";
                replace(label + "Replay pairing unverified. Native ID 456.\\n", "");
            }
        }
        const auto created_before = srv.report_creates.load();
        const auto since = mariachii::platform::CurrentLogSeq();
        TesterClient resumed(slot.c_str());
        CHECK(!resumed.GetUploadProgress().needs_review);
        CHECK(resumed.GetUploadProgress().report_id == id);
        CHECK(resumed.RetryPending(cfg) && wait(resumed) == (omitted ? UploadState::Partial : UploadState::Done));
        if (omitted) CHECK(resumed.GetUploadProgress().error == "Paused screenshot omitted.");
        CHECK(srv.report_creates.load() == created_before && resumed.GetUploadProgress().report_id == id);
        const auto lines = ProofLines(since);
        CHECK(lines.find("role=meta bytes=" + std::to_string(old->meta_json.size()) +
                         " sha256=" + hash(old->meta_json)) != std::string::npos);
        CHECK((lines.find("role=burst_7 ") != std::string::npos) == tagged);
        CHECK((lines.find(paused_hash) != std::string::npos) == tagged);
        CHECK(old->completed && !resumed.HasPending());
    }
    srv.limits_status.store(200);
    srv.reject_chunk.store(true);
    CHECK(WriteTextFile(failed_payload, "scoped"));
    CHECK(retry.SubmitBugReport(cfg, req4));
    CHECK(wait(retry) == UploadState::Retryable);
    const auto scoped = srv.reports.size();
    srv.reject_chunk.store(false);
    srv.changed_hub.store(true);
    CHECK(retry.RetryPending(cfg));
    CHECK(wait(retry) == UploadState::Retryable);
    CHECK(srv.reports.size() == scoped && FileExists(failed_payload));
    CHECK(retry.DiscardPending());
    srv.changed_hub.store(false);
    srv.limits_status.store(404);

    // Paused-only is a complete request even for Flicker. Relaunch must
    // preserve the exact paused PNG, without requesting future game frames.
    for (const int server : {200, 404}) {
        BugReportRequest shot;
        shot.category = BugCategory::Flicker;
        shot.paused_only = shot.paused_fallback = true;
        shot.screenshot_png = paused;
        shot.notes = "Écran figé";
        shot.diagnostics_json = R"({"present":76,"replay_source_ids":["87766554433"]})";
        srv.limits_status.store(503);
        CHECK(retry.SubmitBugReport(cfg, shot) && wait(retry) == UploadState::Retryable);
        srv.limits_status.store(server);
        TesterClient resumed(slot.c_str());
        CHECK(resumed.HasPending() && resumed.GetUploadProgress().paused_only);
        const auto first = mariachii::platform::CurrentLogSeq();
        CHECK(resumed.RetryPending(cfg) && wait(resumed) == UploadState::Done);
        const auto sent = resumed.GetUploadProgress();
        CHECK(sent.paused_only && sent.paused_fallback && sent.error.empty());
        CHECK(sent.native_frames == 0 && sent.payload_type == "none" && sent.attachment_count == 1);
        CHECK(!resumed.HasPending());
        const auto& image = srv.reports.back();
        CHECK(image.completed && image.screenshot == paused && image.chunks.empty());
        CHECK((image.part_names == std::vector<std::string>{"meta", "screenshot"}));
        CHECK(image.meta_json.find(R"("paused_only":true)") != std::string::npos);
        CHECK(image.meta_json.find(R"("requested_frames":0,"requested_payload":"none")") != std::string::npos);
        CHECK(image.meta_json.find(R"("native_frame_ids":[])") != std::string::npos);
        CHECK(image.meta_json.find("87766554433") == std::string::npos);
        const auto hash = Sha256Hex(paused.data(), paused.size());
        CHECK(ProofLines(first).find("role=screenshot bytes=" + std::to_string(paused.size()) + " sha256=" + hash)
              != std::string::npos);
        if (server == 404) {
            CHECK(image.meta_json.find(R"("notes":"Flicker. Paused screenshot and diagnostics. No replay requested.\nÉcran figé")")
                  != std::string::npos);
            CHECK(image.meta_json.find(hash) != std::string::npos);
        } else {
            CHECK(image.meta_json.find(R"("notes":"Écran figé")") != std::string::npos);
        }

        srv.limits_status.store(503);
        CHECK(retry.SubmitBugReport(cfg, shot) && wait(retry) == UploadState::Retryable);
        srv.limits_status.store(server);
        CHECK(retry.RetryPending(cfg) && wait(retry) == UploadState::Done);
        CHECK(retry.GetUploadProgress().paused_only && srv.reports.back().screenshot == paused);
        shot.screenshot_png.clear();
        const auto calls = srv.requests.load();
        CHECK(!retry.SubmitBugReport(cfg, shot));
        CHECK(!retry.HasPending() && srv.requests.load() == calls);
    }

    // Sixty guest presents describe the audio interval, not an image burst.
    // Check both a sparse output stream and the maximum clip on an older hub.
    for (const int mode : {0, 3, 4}) {
        const bool legacy = mode >= 3;
        const bool sparse = mode == 4;
        const std::string clip = std::string(R"("clip":{"encoding":"pcm_s16le","sample_rate":48000,"channels":2,)") +
            (sparse ? R"("frames":1,"data":"AQACAA=="})" :
                      R"("frames":240000,"data":")" + std::string(1'280'000, 'A') + R"("})");
        const std::string interval = R"("game_frames":60,"first_present":"9007199254740993","last_present":"9007199254741052")";
        BugReportRequest audio;
        audio.category = BugCategory::AudioInputSoftlock;
        audio.symptom = "audio";
        audio.paused_only = audio.paused_fallback = true;
        audio.screenshot_png = paused;
        audio.diagnostics_json = R"({"history":[[1,2]],"audio":{"recorded":true,)" + clip + ',' + interval +
                                 R"(,"running":true,"output_frames":48},"frame":42})";
        srv.limits_status.store(503);
        CHECK(retry.SubmitBugReport(cfg, audio) && wait(retry) == UploadState::Retryable);
        struct stat saved{};
        CHECK(!::stat(slot.c_str(), &saved));
        CHECK(sparse ? saved.st_size < 4096 : saved.st_size > 1'280'000);
        TesterClient relaunch(slot.c_str());
        if (!mode) {
            // A failed delivery must not rewrite the full pending copy.
            CHECK(relaunch.RetryPending(cfg) && wait(relaunch) == UploadState::Retryable);
            struct stat retained{};
            CHECK(!::stat(slot.c_str(), &retained) && saved.st_size == retained.st_size);
        }
        srv.limits_status.store(legacy ? 404 : 200);
        CHECK(relaunch.RetryPending(cfg) && wait(relaunch) == UploadState::Done);
        const auto sent = relaunch.GetUploadProgress();
        const auto& audio_report = srv.reports.back();
        const auto& meta = audio_report.meta_json;
        CHECK(audio_report.completed && audio_report.chunks.empty() && sent.payload_type == "none");
        CHECK(!sent.native_frames && !relaunch.HasPending());
        CHECK(sent.audio_attached);
        CHECK(meta.size() < (2u << 20) && meta.find(interval) != std::string::npos);
        CHECK(meta.find(R"("native_frame_ids":[],"requested_frames":0,"requested_payload":"none","native_frames":0)") != std::string::npos);
        CHECK(meta.find("replay_source_ids") == std::string::npos);
        CHECK(meta.find(R"("symptom":"audio")") != std::string::npos);
        CHECK((meta.find(R"("sender":{"incident_id":)") != std::string::npos) == legacy);
        CHECK(meta.find(R"("history":[[1,2]])") != std::string::npos);
        CHECK(meta.find(R"("running":true,"output_frames":48},"frame":42)") != std::string::npos);
        CHECK(sent.paused_only && sent.attachment_count == 1);
        CHECK((audio_report.part_names == std::vector<std::string>{"meta", "screenshot"}));
        CHECK(audio_report.screenshot == paused && meta.find(clip) != std::string::npos);
        CHECK(meta.find(R"("recorded":true)") != std::string::npos);
    }

    // Once the hub has acknowledged a report, even a failed local cleanup
    // must never turn it into another upload (including after app restart).
    for (const int server : {200, 404}) {
        srv.limits_status.store(server);
        CHECK(WriteTextFile(failed_payload, "keep receipt"));
        auto request = req4;
        if (server == 404) {
            request.paused_png = paused;
            request.capture_error = "Frame timing unavailable";
        }
        const auto outcome = server == 200 ? UploadState::Done : UploadState::Partial;
        std::string ticket;
        unsigned sent = 0;
        {
            TesterClient first(slot.c_str());
            srv.block_cleanup.store(failed_payload.c_str());
            CHECK(first.SubmitBugReport(cfg, std::move(request)));
            CHECK(wait(first) == outcome && first.HasPending());
            ticket = first.GetUploadProgress().report_id;
            CHECK(!ticket.empty() && srv.FindReport(ticket)->completed);
            if (server == 404) {
                CHECK(srv.FindReport(ticket)->burst_7 == paused);
                CHECK(srv.FindReport(ticket)->meta_json.find("Performance (partial). 1/1 native frame. "
                                                              "Paused screenshot attached. Replay pairing unverified.")
                      != std::string::npos);
            }
            sent = srv.requests.load();
            CHECK(!first.RetryPending(cfg));
            first.ClearCompletedProgress();
            CHECK(first.GetUploadProgress().report_id == ticket);
        }
        TesterClient restart(slot.c_str());
        auto ack = restart.GetUploadProgress();
        CHECK(ack.state == outcome && ack.report_id == ticket && ack.percent == 100);
        CHECK(ack.native_frames == 1 && ack.payload_type == "mframe");
        CHECK(ack.attachment_count == (server == 404 ? 3 : 2));
        CHECK(restart.HasPending() && !restart.RetryPending(cfg));
        CHECK(!restart.DiscardPending() && restart.HasPending());
        CHECK(!::rmdir(failed_payload.c_str()));
        const auto held = failed_payload + ".held";
        CHECK(WriteTextFile(failed_payload, "unrelated123")); // Same size, different owner.
        CHECK(!restart.DiscardPending() && restart.HasPending() && FileExists(failed_payload));
        CHECK(!::unlink(failed_payload.c_str()));
        if (server == 200) CHECK(!::rename(held.c_str(), failed_payload.c_str()));
        else CHECK(!::unlink(held.c_str())); // Only the slot still needs removal.
        CHECK(restart.DiscardPending() && !restart.HasPending() && !FileExists(failed_payload));
        CHECK(restart.GetUploadProgress().state == outcome && restart.GetUploadProgress().report_id == ticket);
        CHECK(srv.requests.load() == sent);
    }

    // A receipt append can be torn, leaving a valid signed body but no
    // trustworthy ticket. Never send it again or leak its owned replay.
    for (const auto keep : {1, 64, 127}) {
        CHECK(WriteTextFile(failed_payload, "receipt interrupted"));
        {
            TesterClient sender(slot.c_str());
            srv.limits_status.store(200);
            srv.block_cleanup.store(failed_payload.c_str());
            CHECK(sender.SubmitBugReport(cfg, req4));
            CHECK(wait(sender) == UploadState::Done && sender.HasPending());
            CHECK(!::rmdir(failed_payload.c_str()));
            CHECK(!::rename((failed_payload + ".held").c_str(), failed_payload.c_str()));
            struct stat st{};
            CHECK(!::stat(slot.c_str(), &st) && st.st_size > 128);
            CHECK(!::truncate(slot.c_str(), st.st_size - 128 + keep));
            if (keep == 64) {
                CHECK(sender.DiscardPending() && !sender.HasPending() && !FileExists(failed_payload));
                continue;
            }
        }
        TesterClient restart(slot.c_str());
        CHECK(restart.HasPending() && restart.GetUploadProgress().report_id.empty());
        CHECK(!restart.RetryPending(cfg));
        CHECK(restart.DiscardPending() && !restart.HasPending() && !FileExists(failed_payload));
    }
    {
        TesterClient sender(slot.c_str());
        const int fd = ::open(failed_payload.c_str(), O_EXCL | O_CREAT | O_WRONLY, 0600);
        CHECK(fd >= 0);
        auto request = req4;
        request.spool = BeginReplaySpool(fd, failed_payload);
        const uint8_t bytes[] = {1, 2, 3};
        CHECK(request.spool && ::write(fd, bytes, sizeof(bytes)) == sizeof(bytes));
        CHECK(AppendReplaySpool(*request.spool, bytes, sizeof(bytes)) && FinishReplaySpool(*request.spool, fd));
        CHECK(!::close(fd));
        CHECK(WriteTextFile(failed_payload, "edited before submission"));
        CHECK(sender.SubmitBugReport(cfg, std::move(request)));
        CHECK(wait(sender) == UploadState::Failed && !sender.HasPending());
        sender.Shutdown();
        CHECK(FileExists(failed_payload));
        CHECK(!::unlink(failed_payload.c_str()));
    }
    srv.extended_limits.store(true);
    // Explicit captures use a bounded local suffix. Cross a non-aligned
    // spill boundary, lose the network and retry after a real client restart.
    for (unsigned scenario = 0; scenario < 6; ++scenario) {
        constexpr size_t MiB = 1u << 20;
        const size_t budget = (scenario == 0 || scenario == 5) ? 4 * MiB : scenario == 1 ? 0 : 2 * MiB;
        const size_t total = 3 * MiB + 57;
        std::vector<uint8_t> expected(total);
        uint32_t seed = 1;
        for (auto& v : expected) {
            seed = seed * 1664525u + 1013904223u;
            v = uint8_t(seed >> 24);
        }
        const auto marker = tmp_dir + "/.sol-capture";
        const bool offline = scenario >= 2;
        srv.limits_status.store(offline ? 503 : 200);
        {
            TesterClient first(slot.c_str());
            auto request = req4;
            const int fd = ::open(failed_payload.c_str(), O_EXCL | O_CREAT | O_WRONLY, 0600);
            CHECK(fd >= 0);
            request.spool = BeginReplaySpool(fd, failed_payload);
            CHECK(request.spool);
            for (size_t at = 0; at < total;) {
                const size_t n = std::min(total - at, MiB - 127);
                CHECK(StoreReplayBlock(*request.spool, fd, expected.data() + at, n, budget));
                CHECK(AppendReplaySpool(*request.spool, expected.data() + at, n));
                CHECK(BufferedReplayBytes(*request.spool) <= budget);
                at += n;
            }
            const auto held = BufferedReplayBytes(*request.spool);
            CHECK(held == (budget >= total ? total : scenario == 1 ? 0 : MiB + 57));
            CHECK(::lseek(fd, 0, SEEK_END) == off_t(total - held));
            CHECK(FinishReplaySpool(*request.spool, fd) && !::close(fd));
            CHECK(first.SubmitBugReport(cfg, std::move(request)));
            if (scenario == 5) {
                first.CancelUpload();
                CHECK(wait(first) == UploadState::Canceled);
            } else CHECK(wait(first) == (offline ? UploadState::Retryable : UploadState::Done));
            first.Shutdown();
            CHECK(first.HasPending() == offline);
        }
        if (offline) {
            struct stat st{};
            CHECK(!::stat(failed_payload.c_str(), &st) && st.st_size == off_t(total));
            if (scenario == 4) {
                // Simulate a process exit before the RAM suffix was sealed.
                CHECK(!::truncate(marker.c_str(), off_t(failed_payload.size() + 80)));
                CHECK(!::truncate(failed_payload.c_str(), 2 * MiB));
            }
            TesterClient restart(slot.c_str());
            CHECK(restart.HasPending());
            srv.limits_status.store(200);
            if (scenario == 2 || scenario == 5) {
                CHECK(restart.RetryPending(cfg) && wait(restart) == UploadState::Done);
            } else {
                if (scenario == 4)
                    CHECK(restart.GetUploadProgress().interrupted_capture && !restart.RetryPending(cfg));
                CHECK(restart.DiscardPending());
            }
            CHECK(!restart.HasPending());
        }
        CHECK(!FileExists(failed_payload) && !FileExists(marker) && !FileExists(slot));
        if (scenario <= 2 || scenario == 5) {
            std::vector<uint8_t> decoded;
            CHECK(ZstdDecompressAll(srv.reports.back().reassembled, decoded) && decoded == expected);
        }
    }
    srv.extended_limits.store(false);
    // Replacing a marker with the same reservation bytes does not transfer
    // ownership. The old writer must neither append nor clean up the new file.
    for (const bool replace_after_seal : {false, true}) {
        const auto marker = tmp_dir + "/.sol-capture";
        const auto held = marker + ".held";
        const int fd = ::open(failed_payload.c_str(), O_EXCL | O_CREAT | O_WRONLY, 0600);
        CHECK(fd >= 0);
        auto spool = BeginReplaySpool(fd, failed_payload);
        const uint8_t bytes[] = {1, 2, 3};
        CHECK(spool && ::write(fd, bytes, sizeof(bytes)) == sizeof(bytes));
        CHECK(AppendReplaySpool(*spool, bytes, sizeof(bytes)));
        if (replace_after_seal) CHECK(FinishReplaySpool(*spool, fd));
        CHECK(!::rename(marker.c_str(), held.c_str()));
        const int source = ::open(held.c_str(), O_RDONLY);
        std::vector<uint8_t> record(2048);
        const auto size = ::read(source, record.data(), record.size());
        CHECK(source >= 0 && size > 80 && !::close(source));
        record.resize(size);
        CHECK(WriteBinFile(marker, record));
        if (!replace_after_seal) CHECK(!FinishReplaySpool(*spool, fd));
        CHECK(!::close(fd));
        spool.reset();
        struct stat st{};
        CHECK(!::stat(marker.c_str(), &st) && st.st_size == size && FileExists(failed_payload));
        CHECK(!::unlink(marker.c_str()) && !::unlink(held.c_str()) && !::unlink(failed_payload.c_str()));
    }
    // 5. Invalid config rejection MUST also unlink temp payload when delete_payload_after_upload == true
    const std::string bad_cfg_payload = tmp_dir + "/bad_cfg.mframe";
    CHECK(WriteTextFile(bad_cfg_payload, "bad-cfg-payload"));
    CHECK(FileExists(bad_cfg_payload));
    TesterConfig bad_cfg{};
    BugReportRequest req5{};
    req5.category = BugCategory::Graphics;
    req5.title = "BadCfg";
    req5.payload_path = bad_cfg_payload;
    req5.payload_type = "mframe";
    req5.delete_payload_after_upload = true;
    CHECK(!client.SubmitBugReport(bad_cfg, std::move(req5)));
    CHECK(!FileExists(bad_cfg_payload));

    client.Shutdown();
}

void TestPresenceHeartbeats(EphemeralTestServer& srv) {
    srv.ClearHandshakeBodies();
    srv.handshake_status.store(200);

    TesterConfig cfg{};
    cfg.server_url = srv.BaseUrl();
    cfg.tester_key = "test-secret-key";
    cfg.valid = true;

    HandshakeResult auth{};
    CHECK(VerifyServerHandshake(cfg, auth) == HandshakeStatus::Ok);
    const auto bodies = srv.SnapshotHandshakeBodies();
    CHECK(bodies.size() == 1);
    const std::string prefix = R"("play_clock":{"id":")";
    const auto pos = bodies[0].find(prefix);
    CHECK(pos != std::string::npos);
    const auto launch = bodies[0].substr(pos + prefix.size(), 32);
    CHECK(launch.size() == 32 && launch.find_first_not_of("0123456789abcdef") == std::string::npos);
    auto field = [&](unsigned ms) {
        return prefix + launch + R"(","active_ms":)" + std::to_string(ms) + "}";
    };
    CHECK(bodies[0].find(field(0)) != std::string::npos);
    srv.ClearHandshakeBodies();
    TesterClient client;
    client.StartPresence(cfg, 120u);

    auto wait_for = [&](auto pred, int max_ms) -> bool {
        for (int elapsed = 0; elapsed < max_ms; elapsed += 10) {
            if (pred()) return true;
            ::usleep(10000);
        }
        return pred();
    };

    CHECK(wait_for([&]() {
        for (const auto& b : srv.SnapshotHandshakeBodies()) {
            if (b.find("\"session_state\":\"menu\"") != std::string::npos &&
                b.find(field(0)) != std::string::npos) return true;
        }
        return false;
    }, 2000));

    TesterPlayClock::Game game;
    auto& clock = ApplicationPlayClock();
    clock.Observe(game, 100'000'000, 1);
    clock.Observe(game, 137'500'000, 2);
    client.UpdatePresence("playing", "Sample Title", 0x0100ABCD00001000ull);
    CHECK(wait_for([&]() {
        for (const auto& b : srv.SnapshotHandshakeBodies()) {
            if (b.find("\"session_state\":\"playing\"") != std::string::npos &&
                b.find(field(37)) != std::string::npos &&
                b.find("\"game_title\":\"Sample Title\"") != std::string::npos &&
                b.find("\"program_id\":\"0100abcd00001000\"") != std::string::npos) {
                return true;
            }
        }
        return false;
    }, 2000));

    const size_t before_tick = srv.HandshakeBodyCount();
    clock.Observe(game, 225'000'000, 3);
    CHECK(wait_for([&]() {
        return srv.HandshakeBodyCount() > before_tick &&
               srv.SnapshotHandshakeBodies().back().find(field(125)) != std::string::npos;
    }, 2000));

    clock.Observe(game, 250'000'000, 4);
    client.StopPresence();
    CHECK(wait_for([&]() {
        for (const auto& b : srv.SnapshotHandshakeBodies()) {
            if (b.find("\"session_state\":\"closing\"") != std::string::npos &&
                b.find(field(150)) != std::string::npos) return true;
        }
        return false;
    }, 2000));
}

void TestMidSessionUpdateBanner(EphemeralTestServer& srv) {
    srv.ClearHandshakeBodies();
    srv.handshake_status.store(200);
    srv.SetHandshakeReply(R"({"ok":true,"tester_name":"TesterOne","required_rev":"","message":"Ready"})");

    TesterConfig cfg{};
    cfg.server_url = srv.BaseUrl();
    cfg.tester_key = "test-secret-key";
    cfg.hardware_id_override = "console-banner-test";
    cfg.valid = true;

    TesterClient client;
    CHECK(!client.GetUpdateNotice().outdated);
    CHECK(client.GetUpdateNotice().detected_ns == 0ull);

    auto wait_for = [&](auto pred, int max_ms) -> bool {
        for (int elapsed = 0; elapsed < max_ms; elapsed += 10) {
            if (pred()) return true;
            ::usleep(10000);
        }
        return pred();
    };

    // 1. 200 OK -> outdated stays false
    client.StartPresence(cfg, 60u);
    CHECK(wait_for([&]() { return srv.HandshakeBodyCount() >= 1u; }, 2000));
    CHECK(!client.GetUpdateNotice().outdated);

    // 2. Bump min_git_rev mid-session (426 outdated_build) -> outdated becomes true with required_rev & detected_ns
    srv.SetOutdatedReply(
        R"({"ok":false,"error":"outdated_build","required_rev":"rev_2026_v2","message":"Build outdated; update required"})");
    srv.handshake_status.store(426);
    CHECK(wait_for([&]() {
        const auto n = client.GetUpdateNotice();
        return n.outdated && n.required_rev == "rev_2026_v2";
    }, 2000));
    const auto first_notice = client.GetUpdateNotice();
    CHECK(first_notice.outdated);
    CHECK(first_notice.required_rev == "rev_2026_v2");
    CHECK(first_notice.message == "Build outdated; update required");
    CHECK(first_notice.detected_ns != 0ull);

    // Repeat 426 with identical required_rev keeps original detected_ns
    const size_t before_repeat = srv.HandshakeBodyCount();
    CHECK(wait_for([&]() { return srv.HandshakeBodyCount() >= before_repeat + 2u; }, 2000));
    CHECK(client.GetUpdateNotice().detected_ns == first_notice.detected_ns);

    // 3. Transient 503 preserves last known outdated state
    const size_t before_503 = srv.HandshakeBodyCount();
    srv.handshake_status.store(503);
    CHECK(wait_for([&]() { return srv.HandshakeBodyCount() >= before_503 + 2u; }, 2000));
    const auto during_503 = client.GetUpdateNotice();
    CHECK(during_503.outdated);
    CHECK(during_503.required_rev == "rev_2026_v2");
    CHECK(during_503.message == "Build outdated; update required");
    CHECK(during_503.detected_ns == first_notice.detected_ns);

    // New required_rev updates detected_ns
    srv.SetOutdatedReply(
        R"({"ok":false,"error":"outdated_build","required_rev":"rev_2026_v3","message":"Update to v3"})");
    srv.handshake_status.store(426);
    CHECK(wait_for([&]() {
        const auto n = client.GetUpdateNotice();
        return n.outdated && n.required_rev == "rev_2026_v3";
    }, 2000));
    CHECK(client.GetUpdateNotice().detected_ns >= first_notice.detected_ns);

    // 4. Server returns 200 ok:true -> clears outdated notice
    srv.handshake_status.store(200);
    CHECK(wait_for([&]() { return !client.GetUpdateNotice().outdated; }, 2000));
    const auto cleared = client.GetUpdateNotice();
    CHECK(!cleared.outdated && cleared.required_rev.empty() && cleared.detected_ns == 0ull);

    // 5. StopPresence resets active update notice cleanly
    srv.handshake_status.store(426);
    CHECK(wait_for([&]() { return client.GetUpdateNotice().outdated; }, 2000));
    client.StopPresence();
    CHECK(!client.GetUpdateNotice().outdated && client.GetUpdateNotice().detected_ns == 0ull);

    srv.handshake_status.store(200);
    srv.SetOutdatedReply(
        R"({"ok":false,"error":"outdated_build","required_rev":"deadbeef0001","message":"Please update"})");
}

void TestHardwareIdBindingAndMismatch(EphemeralTestServer& srv) {
    // Default host hardware_id is valid 64-char lowercase hex and deterministic.
    const std::string def1 = ComputeHardwareIdHash();
    const std::string def2 = ComputeHardwareIdHash();
    CHECK(def1.size() == 64u && def1.find_first_not_of("0123456789abcdef") == std::string::npos);
    CHECK(def1 == def2);

    TesterConfig cfg_a{};
    cfg_a.server_url = srv.BaseUrl();
    cfg_a.tester_key = "test-secret-key";
    cfg_a.hardware_id_override = "ps5-console-alpha";
    cfg_a.valid = true;

    TesterConfig cfg_b = cfg_a;
    cfg_b.hardware_id_override = "ps5-console-beta";

    const std::string hwid_a = ComputeHardwareIdHash(&cfg_a);
    const std::string hwid_b = ComputeHardwareIdHash(&cfg_b);
    const std::string expected_a = Sha256Hex(
        reinterpret_cast<const uint8_t*>("mariachii-tester-hwid-v1:ps5-console-alpha"),
        std::strlen("mariachii-tester-hwid-v1:ps5-console-alpha"));
    CHECK(hwid_a == expected_a);
    CHECK(hwid_b.size() == 64u && hwid_b.find_first_not_of("0123456789abcdef") == std::string::npos);
    CHECK(hwid_a != hwid_b);

    srv.ResetHardwareBinding();
    srv.ClearHandshakeBodies();
    srv.handshake_status.store(200);
    srv.SetHandshakeReply(R"({"ok":true,"tester_name":"TesterOne","required_rev":"","message":"Ready"})");
    srv.enforce_hardware_binding.store(true);

    // Console A binds permanently on first handshake; body & header both carry hwid_a.
    HandshakeResult hr{};
    CHECK(VerifyServerHandshake(cfg_a, hr, "PS5 Pro", "PS5") == HandshakeStatus::Ok);
    CHECK(srv.BoundHardwareId() == hwid_a);
    const auto bodies = srv.SnapshotHandshakeBodies();
    CHECK(!bodies.empty() && bodies.back().find("\"hardware_id\":\"" + hwid_a + "\"") != std::string::npos);

    // Repeat handshake on Console A succeeds.
    CHECK(VerifyServerHandshake(cfg_a, hr, "PS5 Pro", "PS5") == HandshakeStatus::Ok);

    // Console B reusing the same key gets 403 hardware_mismatch -> HandshakeStatus::HardwareMismatch.
    CHECK(VerifyServerHandshake(cfg_b, hr, "PS5 Pro", "PS5") == HandshakeStatus::HardwareMismatch);
    CHECK(hr.http_status == 403);

    // Authenticated non-handshake requests also send X-Mariachii-Hardware-Id (Console A allowed, Console B rejected).
    std::vector<uint32_t> chunks;
    CHECK(!srv.reports.empty());
    CHECK(QueryUploadedReportChunks(cfg_a, srv.reports.front().id, chunks));
    CHECK(!QueryUploadedReportChunks(cfg_b, srv.reports.front().id, chunks));

    srv.enforce_hardware_binding.store(false);
    srv.ResetHardwareBinding();
}

void TestSixtyFrameFlickerAndDeferredBursts(EphemeralTestServer& srv, const std::string& tmp_dir) {
    TesterConfig cfg{};
    cfg.server_url = srv.BaseUrl();
    cfg.tester_key = "test-secret-key";
    cfg.valid = true;

    const std::string slot = tmp_dir + "/pending_flicker60";
    const std::string payload = tmp_dir + "/bug_cap_60001.mseq";
    std::vector<uint8_t> raw_mseq(4096u, 0x5Au);
    std::memcpy(raw_mseq.data(), "MSEQ01\0\0", 8u);
    {
        FILE* fp = std::fopen(payload.c_str(), "wb");
        CHECK(fp != nullptr);
        CHECK(std::fwrite(raw_mseq.data(), 1, raw_mseq.size(), fp) == raw_mseq.size());
        std::fclose(fp);
    }

    BugReportRequest req;
    req.category = BugCategory::Flicker;
    req.title = "Flicker 60 Test";
    req.program_id = 0x0100000000006060ull;
    req.requested_frames = 60u;
    req.payload_path = payload;
    req.payload_type = "mseq";
    req.diagnostics_json = R"({"test":"flicker60"})";
    // Make each image 128 KiB so 60 images (~7.5 MiB) exceed a 4 MiB max_create_bytes cap
    // and exercise BOTH inline multipart bursts AND deferred /v1/reports/{id}/burst/{idx} uploads!
    req.screenshot_png.assign(128u << 10, 0x10u);
    req.paused_png.assign(64u << 10, 0x20u);
    req.native_frame_ids.reserve(60u);
    req.native_frame_ids.push_back(1000u);
    for (uint32_t i = 0; i < 59u; ++i) {
        req.extra_screenshots_png.emplace_back(128u << 10, static_cast<uint8_t>(0x30u + i));
        req.native_frame_ids.push_back(1001u + i);
    }

    auto wait = [](TesterClient& c) {
        const auto start = std::chrono::steady_clock::now();
        while (c.Busy()) {
            CHECK(std::chrono::steady_clock::now() - start < std::chrono::seconds(15));
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        return c.GetUploadProgress().state;
    };

    srv.limits_status.store(503); // Force PendingIo v6 write + retryable state first!
    srv.extended_limits.store(true);
    srv.max_burst_frames.store(59u);
    srv.max_create_bytes.store(4ull << 20);
    srv.deferred_images.store(true);

    {
        TesterClient first(slot.c_str());
        CHECK(first.SubmitBugReport(cfg, req));
        CHECK(wait(first) == UploadState::Retryable);
        CHECK(first.HasPending());
    }

    // Reload from PendingIo v6 and complete upload with deferred bursts + transient retry on one burst.
    srv.limits_status.store(200);
    srv.fail_burst_once.store(true);
    const size_t before_reports = srv.reports.size();
    {
        TesterClient resumed(slot.c_str());
        CHECK(resumed.HasPending());
        CHECK(resumed.RetryPending(cfg));
        CHECK(wait(resumed) == UploadState::Done);
        const auto prog = resumed.GetUploadProgress();
        CHECK(prog.native_frames == 60u);
        CHECK(prog.attachment_count == 62); // 1 screenshot + 59 burst + 1 paused + 1 mseq
        CHECK(prog.payload_type == "mseq");
        CHECK(!resumed.HasPending());
    }
    CHECK(srv.reports.size() == before_reports + 1u);
    const auto& rep = srv.reports.back();
    CHECK(rep.completed);
    CHECK(rep.meta_json.find("\"requested_frames\":60") != std::string::npos);
    CHECK(rep.meta_json.find("\"deferred_bursts\":{") != std::string::npos);
    CHECK(!rep.deferred_burst_indices.empty());
    CHECK(rep.bursts.size() == 59u);
    for (uint32_t i = 0; i < 59u; ++i) {
        const auto it = rep.bursts.find(i);
        CHECK(it != rep.bursts.end() && it->second.size() == (128u << 10) &&
              it->second[0] == static_cast<uint8_t>(0x30u + i));
    }

    // Verify LocalReceipt encodes and reads back 60 native frames + 62 attachments cleanly on restart.
    const std::string rec_slot = tmp_dir + "/pending_flicker60_receipt";
    const std::string rec_payload = tmp_dir + "/bug_cap_60002.mseq";
    {
        FILE* fp = std::fopen(rec_payload.c_str(), "wb");
        CHECK(fp != nullptr);
        CHECK(std::fwrite(raw_mseq.data(), 1, raw_mseq.size(), fp) == raw_mseq.size());
        std::fclose(fp);
    }
    req.payload_path = rec_payload;
    srv.block_cleanup.store(rec_payload.c_str());
    {
        TesterClient blocked(rec_slot.c_str());
        CHECK(blocked.SubmitBugReport(cfg, req));
        CHECK(wait(blocked) == UploadState::Done);
        CHECK(blocked.HasPending()); // Blocked payload unlink leaves LocalReceipt on disk
    }
    srv.block_cleanup.store(nullptr);
    CHECK(!::rmdir(rec_payload.c_str()));
    CHECK(!::rename((rec_payload + ".held").c_str(), rec_payload.c_str()));
    {
        TesterClient reloaded(rec_slot.c_str());
        const auto rp = reloaded.GetUploadProgress();
        CHECK(rp.state == UploadState::Done && rp.native_frames == 60u &&
              rp.attachment_count == 62 && rp.payload_type == "mseq");
        CHECK(reloaded.DiscardPending());
        CHECK(!reloaded.HasPending());
    }

    srv.max_create_bytes.store(64ull << 20);
    srv.extended_limits.store(false);
    srv.limits_status.store(404);
}

} // namespace

int main() {
    const std::string tmp_dir = "/tmp/mariachii_tester_client_test_" + std::to_string(::getpid());
    RemoveDirRecursive(tmp_dir);
    CHECK(::mkdir(tmp_dir.c_str(), 0755) == 0);

    EphemeralTestServer srv;
    CHECK(srv.Start());

    TestLoadTesterConfig(tmp_dir);
    TestVerifyServerHandshake(srv);
    TestMcrashAndCrashUploads(srv, tmp_dir);
    TestMultipartProgress();
    TestBugReportChunkedAndResume(srv, tmp_dir);
    TestPresenceHeartbeats(srv);
    TestMidSessionUpdateBanner(srv);
    TestHardwareIdBindingAndMismatch(srv);
    TestSixtyFrameFlickerAndDeferredBursts(srv, tmp_dir);

    srv.Stop();
    RemoveDirRecursive(tmp_dir);
    std::printf("tester_client_test: PASS (config, handshake, mcrash/unclean_exit, 10MiB chunked zstd+SHA256+resume, presence, update_banner, hardware_id, flicker60+deferred_bursts)\n");
    return 0;
}
