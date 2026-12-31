// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only


#pragma once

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


namespace mariachii::tester_client_test {

using namespace mariachii::platform::tester;
namespace mcrash = mariachii::platform::mcrash;

#define CHECK(cond)                                                                           \
    do {                                                                                      \
        if (!(cond)) {                                                                        \
            std::fprintf(stderr, "tester_client_test FAIL at line %d: %s\n", __LINE__, #cond); \
            std::abort();                                                                     \
        }                                                                                     \
    } while (0)


std::string Sha256Hex(const uint8_t* data, size_t len);
std::string ProofLines(uint64_t since);
bool ZstdDecompressAll(const std::vector<uint8_t>& comp, std::vector<uint8_t>& out);
void RemoveDirRecursive(const std::string& path);
bool WriteTextFile(const std::string& path, const std::string& text);
bool WriteBinFile(const std::string& path, const std::vector<uint8_t>& data);
bool FileExists(const std::string& path);

struct MultipartPart {
    std::string name;
    std::string filename;
    std::vector<uint8_t> data;
};
std::vector<MultipartPart> ParseMultipart(const std::string& content_type, const std::vector<uint8_t>& body);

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


void TestLoadTesterConfig(const std::string& tmp_dir);
void TestVerifyServerHandshake(EphemeralTestServer& srv);
void TestMcrashAndCrashUploads(EphemeralTestServer& srv, const std::string& tmp_dir);
void TestMultipartProgress();
void TestBugReportChunkedAndResume(EphemeralTestServer& srv, const std::string& tmp_dir);
void TestPresenceHeartbeats(EphemeralTestServer& srv);
void TestMidSessionUpdateBanner(EphemeralTestServer& srv);
void TestHardwareIdBindingAndMismatch(EphemeralTestServer& srv);
void TestSixtyFrameFlickerAndDeferredBursts(EphemeralTestServer& srv, const std::string& tmp_dir);

} // namespace mariachii::tester_client_test
