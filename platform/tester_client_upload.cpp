// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only


#include "platform/tester_client_internal.h"

#if defined(MARIACHII_TESTER_BUILD) && !defined(MARIACHII_PUBLIC_BUILD)

namespace mariachii::platform::tester {

namespace detail {

ParsedUrl ParseServerUrl(const std::string& url) {
    ParsedUrl p;
    const size_t pos = url.find("://");
    if (pos == std::string::npos) return p;
    p.scheme = url.substr(0u, pos);
    for (char& c : p.scheme) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
#ifndef MARIACHII_HOST_BUILD
    if (p.scheme != "https") return p;
#else
    if (p.scheme != "https" && p.scheme != "http") return p;
#endif
    const size_t auth_start = pos + 3u;
    const size_t slash = url.find('/', auth_start);
    const std::string authority = (slash == std::string::npos) ? url.substr(auth_start)
                                                               : url.substr(auth_start, slash - auth_start);
    if (authority.empty()) return p;
    if (authority.front() == '[') {
        const size_t rb = authority.find(']');
        if (rb == std::string::npos) return p;
        p.host = authority.substr(1u, rb - 1u);
        if (rb + 1u < authority.size()) {
            if (authority[rb + 1u] != ':') return p;
            p.port = authority.substr(rb + 2u);
        }
    } else {
        const size_t colon = authority.rfind(':');
        if (colon != std::string::npos) {
            p.host = authority.substr(0u, colon);
            p.port = authority.substr(colon + 1u);
        } else {
            p.host = authority;
        }
    }
    if (p.host.empty()) return p;
    if (p.port.empty()) {
        p.port = (p.scheme == "https") ? "443" : "80";
    }
    for (char c : p.port) {
        if (!std::isdigit(static_cast<unsigned char>(c))) return ParsedUrl{};
    }
    p.valid = true;
    return p;
}


#ifndef MARIACHII_HOST_BUILD
// Observe a new connection before the request starts. The socket callback
// itself runs before curl configures nonblocking I/O. A reused socket or
// failed inspection leaves nonblocking unknown (-1).
struct UploadProbe {
    curl_socket_t fd = CURL_SOCKET_BAD;
    int nonblocking = -1;
    int inspect_error = 0;

    static int Socket(void* opaque, curl_socket_t socket, curlsocktype purpose) {
        if (purpose != CURLSOCKTYPE_IPCXN) return CURL_SOCKOPT_OK;
        static_cast<UploadProbe*>(opaque)->fd = socket;
        // The PS5 curl adapter polls before receiving. Bound a stale
        // readiness notification as well, without changing file flags.
        const timeval bound{0, 10000};
        if (::setsockopt(socket, SOL_SOCKET, SO_RCVTIMEO, &bound, sizeof(bound)) != 0)
            platform::Log("tester_post: receive timeout unavailable errno=%d", errno);
        return CURL_SOCKOPT_OK;
    }

    static int Connected(void* opaque, char*, char*, int, int) {
        auto& probe = *static_cast<UploadProbe*>(opaque);
        if (probe.fd != CURL_SOCKET_BAD) {
            const int saved = errno;
            const int flags = ::fcntl(probe.fd, F_GETFL, 0);
            if (flags < 0) probe.inspect_error = errno;
            else probe.nonblocking = (flags & O_NONBLOCK) != 0;
            errno = saved;
        }
        return CURL_PREREQFUNC_OK;
    }

    void Observe(CURL* curl) {
        if (curl_easy_setopt(curl, CURLOPT_SOCKOPTDATA, this) == CURLE_OK &&
            curl_easy_setopt(curl, CURLOPT_SOCKOPTFUNCTION, &Socket) == CURLE_OK &&
            curl_easy_setopt(curl, CURLOPT_PREREQDATA, this) == CURLE_OK)
            (void)curl_easy_setopt(curl, CURLOPT_PREREQFUNCTION, &Connected);
    }

    void Failure(CURL* curl, const HttpResult& res, const char* error) const {
        auto number = [curl](CURLINFO key) {
            long n = -1;
            (void)curl_easy_getinfo(curl, key, &n);
            return n;
        };
        auto amount = [curl](CURLINFO key) {
            curl_off_t n = -1;
            (void)curl_easy_getinfo(curl, key, &n);
            return static_cast<long long>(n);
        };
        // Only the numeric backend error is safe to log.
        unsigned code = 0;
        const int tls_read = std::sscanf(error, "ssl_read returned: (-0x%4x)", &code) == 1 ? int(code) : -1;
        platform::Log("tester_post: curl=%d http=%ld errno=%ld nonblock=%d inspect_errno=%d ssl_read=%d "
                      "connections=%ld request=%ld sent=%llu body=%lld tcp_us=%lld tls_us=%lld first_us=%lld total_us=%lld",
                      res.curl_code, res.status, number(CURLINFO_OS_ERRNO), nonblocking, inspect_error, tls_read,
                      number(CURLINFO_NUM_CONNECTS), number(CURLINFO_REQUEST_SIZE),
                      static_cast<unsigned long long>(res.uploaded_bytes), amount(CURLINFO_CONTENT_LENGTH_UPLOAD_T),
                      amount(CURLINFO_CONNECT_TIME_T), amount(CURLINFO_APPCONNECT_TIME_T),
                      amount(CURLINFO_STARTTRANSFER_TIME_T), amount(CURLINFO_TOTAL_TIME_T));
    }
};
#endif

void EnsureCurlGlobalInit() {
    static pthread_once_t once = PTHREAD_ONCE_INIT;
    pthread_once(&once, []() { (void)curl_global_init(CURL_GLOBAL_DEFAULT); });
}

// Never log arbitrary headers, IP addresses or the tester configuration. A
// trace ties the final HTTP response to an ingest log, not to a disk commit.
void LogDeliveryTrace(CURL* curl, const std::string& path, const std::string& body, bool legacy) {
    const auto header = [curl](const char* name, bool* missing = nullptr) -> std::string {
        curl_header* h = nullptr;
        const auto result = curl_easy_header(curl, name, 0, CURLH_HEADER, -1, &h);
        if (missing) *missing = result == CURLHE_MISSING;
        if (result != CURLHE_OK || !h || h->amount != 1 || !h->value || std::strlen(h->value) > 36) return {};
        return h->value;
    };
    bool missing = false;
    const auto trace = header("X-Mariachii-Trace", &missing);
    const bool edge_only = legacy && missing;
    if (!edge_only && (trace.size() != 32 || trace.find_first_not_of("0123456789abcdef") != std::string::npos))
        return;
    std::string id;
    constexpr std::string_view prefix = "/v1/reports/";
    if (path.starts_with(prefix)) id = path.substr(prefix.size(), 36);
    else if (path == "/v1/reports" || path == "/v1/crashes")
        (void)JsonGetString(body, path == "/v1/reports" ? "report_id" : "crash_id", id);
    if (!TicketId(id)) return;

    auto edge = header("CF-Ray");
    const auto sep = edge.find('-');
    if (sep != std::string::npos) {
        if (edge.size() != sep + 4 || !std::all_of(edge.begin() + sep + 1, edge.end(),
                [](unsigned char c) { return std::isalpha(c); })) edge.clear();
        else edge.resize(sep);
    }
    for (auto& c : edge) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    if (edge.size() < 16 || edge.size() > 32 || edge.find_first_not_of("0123456789abcdef") != std::string::npos)
        edge = "-";
    if (edge_only) {
        if (edge != "-") platform::Log("tester_edge: ref=%s edge=%s", id.c_str(), edge.c_str());
    } else {
        platform::Log("tester_route: trace=%s ref=%s edge=%s", trace.c_str(), id.c_str(), edge.c_str());
    }
}


HttpResult CurlSession::Request(const TesterConfig& cfg,
                       const char* method,
                       const std::string& path,
                       const char* content_type,
                       const uint8_t* body_data,
                       size_t body_len,
                       const std::vector<std::string>& extra_headers,
                       const std::vector<MultipartField>& mime_fields,
                       long timeout_secs,
                       const std::atomic<bool>* stop,
                       CurlRespBuffer::UploadProgressFn progress_cb,
                       void* progress_user) {
        HttpResult res;
        if (!cfg.valid) {
            res.error = "Missing tester config";
            return res;
        }
        if (!IsReady()) {
            res.error = "libcurl init failed";
            return res;
        }
        if (stop && stop->load(std::memory_order_relaxed)) {
            res.error = "Aborted";
            return res;
        }

        const ParsedUrl pu = ParseServerUrl(cfg.server_url);
        if (!pu.valid) {
            res.error = "Invalid server_url";
            return res;
        }
        if (!ServerUrlMatchesRequiredHost(cfg.server_url, CompileTimeRequiredHost())) {
            res.error = "Pinned host mismatch";
            return res;
        }
        const std::string hwid = ComputeHardwareIdHash(&cfg);
        if (hwid.size() != 64u || hwid.find_first_not_of("0123456789abcdef") != std::string::npos) {
            res.error = "Hardware ID unavailable";
            return res;
        }

        if (!PrepareResolve(pu, cfg.fallback_ip, stop)) {
            res.error = "DNS resolution failed";
            return res;
        }

        curl_easy_reset(curl_);
        char errbuf[CURL_ERROR_SIZE]{};
        curl_easy_setopt(curl_, CURLOPT_ERRORBUFFER, errbuf);

        const std::string full_url = cfg.server_url + path;
        curl_easy_setopt(curl_, CURLOPT_URL, full_url.c_str());
#ifndef MARIACHII_HOST_BUILD
        if (!ConfigureTls(certs_, res)) return res;
#else
        curl_easy_setopt(curl_, CURLOPT_PROTOCOLS_STR, "http,https");
#if defined(MARIACHII_TEST_LOOPBACK_TLS) && MARIACHII_TEST_LOOPBACK_TLS == 1
        if (pu.scheme == "https") {
            constexpr char ca[] = "./disposable-ca.pem";
            struct stat st{};
            if (pu.host != "127.0.0.1" || (!cfg.fallback_ip.empty() && cfg.fallback_ip != pu.host) ||
                platform::StatNoFollow(ca, &st) || !S_ISREG(st.st_mode) || st.st_size <= 0 ||
                curl_easy_setopt(curl_, CURLOPT_NOPROXY, "*") != CURLE_OK ||
                curl_easy_setopt(curl_, CURLOPT_CAPATH, static_cast<const char*>(nullptr)) != CURLE_OK) {
                res.error = "Loopback TLS fixture unavailable";
                return res;
            }
            if (!ConfigureTls(ca, res)) return res;
        }
#endif
#endif
        if (resolve_list_) {
            curl_easy_setopt(curl_, CURLOPT_RESOLVE, resolve_list_);
        }

        CurlRespBuffer resp;
        resp.stop = stop;
        resp.progress_cb = progress_cb;
        resp.progress_user = progress_user;
        curl_easy_setopt(curl_, CURLOPT_WRITEFUNCTION, CurlRespBuffer::WriteCb);
        curl_easy_setopt(curl_, CURLOPT_WRITEDATA, &resp);
        curl_easy_setopt(curl_, CURLOPT_XFERINFOFUNCTION, CurlRespBuffer::ProgressCb);
        curl_easy_setopt(curl_, CURLOPT_XFERINFODATA, &resp);
        curl_easy_setopt(curl_, CURLOPT_NOPROGRESS, 0L);
        curl_easy_setopt(curl_, CURLOPT_HTTP_VERSION, CURL_HTTP_VERSION_1_1);
        curl_easy_setopt(curl_, CURLOPT_TCP_NODELAY, 1L);
        curl_easy_setopt(curl_, CURLOPT_UPLOAD_BUFFERSIZE, 65536L);
        curl_easy_setopt(curl_, CURLOPT_USERAGENT, "Mariachii-Tester/1.0");
        curl_easy_setopt(curl_, CURLOPT_NOSIGNAL, 1L);
        // A stale reused connection can cause an automatic resend inside
        // libcurl. Older receivers do not deduplicate these create requests.
        if (legacy_ && (path == "/v1/reports" || path == "/v1/crashes") &&
            curl_easy_setopt(curl_, CURLOPT_FRESH_CONNECT, 1L) != CURLE_OK) {
            res.error = "Could not start a new upload connection";
            return res;
        }
        long budget = timeout_secs * 1000L;
        if (deadline_ns_) {
            const auto now = platform::NowNs();
            // A zero curl timeout would disable the deadline entirely.
            if (now >= deadline_ns_) { res.error = "Delivery deferred"; return res; }
            const auto remaining = (deadline_ns_ - now + 999999ull) / 1000000ull;
            if (remaining < static_cast<uint64_t>(budget)) budget = static_cast<long>(remaining);
        }
        if (curl_easy_setopt(curl_, CURLOPT_CONNECTTIMEOUT_MS, std::min(8000L, budget)) != CURLE_OK ||
            curl_easy_setopt(curl_, CURLOPT_TIMEOUT_MS, budget) != CURLE_OK) {
            res.error = "Could not apply transfer deadline";
            return res;
        }
        curl_easy_setopt(curl_, CURLOPT_LOW_SPEED_LIMIT, 512L);
        curl_easy_setopt(curl_, CURLOPT_LOW_SPEED_TIME, 20L);

        curl_slist* hdrs = nullptr;
        const std::string auth_hdr = "Authorization: Bearer " + cfg.tester_key;
        hdrs = curl_slist_append(hdrs, auth_hdr.c_str());
        const std::string hwid_hdr = "X-Mariachii-Hardware-Id: " + hwid;
        hdrs = curl_slist_append(hdrs, hwid_hdr.c_str());
        hdrs = curl_slist_append(hdrs, "Expect:");
        if (!retry_scope_.empty()) {
            const auto scope = "X-Retry-Scope: " + retry_scope_;
            hdrs = curl_slist_append(hdrs, scope.c_str());
        }
        if (content_type && content_type[0] && mime_fields.empty()) {
            const std::string ct_hdr = std::string("Content-Type: ") + content_type;
            hdrs = curl_slist_append(hdrs, ct_hdr.c_str());
        }
        for (const auto& h : extra_headers) {
            hdrs = curl_slist_append(hdrs, h.c_str());
        }
        curl_easy_setopt(curl_, CURLOPT_HTTPHEADER, hdrs);

        curl_mime* mime = nullptr;
        if (!mime_fields.empty()) {
            mime = curl_mime_init(curl_);
            if (!mime) {
                curl_slist_free_all(hdrs);
                res.error = "curl_mime_init failed";
                return res;
            }
            for (const auto& f : mime_fields) {
                curl_mimepart* part = curl_mime_addpart(mime);
                if (!part || curl_mime_name(part, f.name) != CURLE_OK ||
                    (f.content_type && *f.content_type && curl_mime_type(part, f.content_type) != CURLE_OK) ||
                    (f.filename && *f.filename && curl_mime_filename(part, f.filename) != CURLE_OK) ||
                    curl_mime_data(part, reinterpret_cast<const char*>(f.data), f.size) != CURLE_OK) {
                    curl_mime_free(mime);
                    curl_slist_free_all(hdrs);
                    res.error = "Could not prepare upload attachments";
                    return res;
                }
            }
            curl_easy_setopt(curl_, CURLOPT_MIMEPOST, mime);
        } else if (std::strcmp(method, "POST") == 0) {
            curl_easy_setopt(curl_, CURLOPT_POST, 1L);
            curl_easy_setopt(curl_, CURLOPT_POSTFIELDS,
                             body_data ? reinterpret_cast<const char*>(body_data) : "");
            curl_easy_setopt(curl_, CURLOPT_POSTFIELDSIZE_LARGE, static_cast<curl_off_t>(body_len));
        } else if (std::strcmp(method, "GET") == 0) {
            curl_easy_setopt(curl_, CURLOPT_HTTPGET, 1L);
        } else {
            curl_easy_setopt(curl_, CURLOPT_CUSTOMREQUEST, method);
        }

#ifndef MARIACHII_HOST_BUILD
        size_t post_bytes = body_len;
        for (const auto& part : mime_fields) post_bytes += part.size;
        const bool large_post = !std::strcmp(method, "POST") && post_bytes >= (1u << 20);
        UploadProbe probe;
        probe.Observe(curl_);
#endif
        const CURLcode code = curl_easy_perform(curl_);
        res.curl_code = static_cast<int>(code);
        curl_easy_getinfo(curl_, CURLINFO_RESPONSE_CODE, &res.status);
        curl_off_t uploaded_bytes = 0;
        if (curl_easy_getinfo(curl_, CURLINFO_SIZE_UPLOAD_T, &uploaded_bytes) == CURLE_OK &&
            uploaded_bytes > 0) {
            res.uploaded_bytes = static_cast<uint64_t>(uploaded_bytes);
        }
#ifndef MARIACHII_HOST_BUILD
        if (large_post && (code != CURLE_OK || res.status != 200)) {
            probe.Failure(curl_, res, errbuf);
            errbuf[0] = '\0'; // Existing callers may log the error. Use curl's generic message.
        }
#endif

        if (mime) curl_mime_free(mime);
        curl_slist_free_all(hdrs);

        if (stop && stop->load(std::memory_order_relaxed)) {
            res.error = "Aborted";
            return res;
        }
        if (code != CURLE_OK) {
            res.error = errbuf[0] ? std::string(errbuf) : std::string(curl_easy_strerror(code));
            return res;
        }
        res.transport_ok = true;
        res.body = std::move(resp.body);
        if (res.status == 200) LogDeliveryTrace(curl_, path, res.body, legacy_);
        return res;
    }


bool CurlSession::ConfigureTls(const char* ca, HttpResult& res) {
        if (curl_easy_setopt(curl_, CURLOPT_PROTOCOLS_STR, "https") != CURLE_OK ||
            curl_easy_setopt(curl_, CURLOPT_SSL_VERIFYPEER, 1L) != CURLE_OK ||
            curl_easy_setopt(curl_, CURLOPT_SSL_VERIFYHOST, 2L) != CURLE_OK) {
            res.error = "TLS configuration failed";
            return false;
        }
        if (!ca || curl_easy_setopt(curl_, CURLOPT_CAINFO, ca) != CURLE_OK) {
            res.error = "Certificate bundle unavailable";
            return false;
        }
        return true;
    }


bool CurlSession::PrepareResolve(const ParsedUrl& pu, const std::string& fallback_ip, const std::atomic<bool>* stop) {
        const std::string key = pu.host + ":" + pu.port + ":" + fallback_ip;
        if (resolve_key_ == key) return true;
        if (resolve_list_) {
            curl_slist_free_all(resolve_list_);
            resolve_list_ = nullptr;
        }
        resolve_key_.clear();

#ifndef MARIACHII_HOST_BUILD
        // The platform resolver runs synchronously, outside curl's timeout.
        // Only the short return-to-Home flush uses a recent answer or the
        // configured fallback. A normal startup retry always resolves afresh.
        static pthread_mutex_t dns_mtx = PTHREAD_MUTEX_INITIALIZER;
        static std::string recent_key, recent_ip;
        static uint64_t recent_ns = 0;
        std::string resolved_ip;
        struct in_addr addr_tmp{};
        if (inet_pton(AF_INET, pu.host.c_str(), &addr_tmp) == 1) {
            resolved_ip = pu.host;
        } else if (deadline_ns_) {
            if (pthread_mutex_trylock(&dns_mtx) == 0) {
                if (recent_key == key && platform::NowNs() - recent_ns < 60000000000ull)
                    resolved_ip = recent_ip;
                pthread_mutex_unlock(&dns_mtx);
            }
            if (resolved_ip.empty()) resolved_ip = fallback_ip;
            if (inet_pton(AF_INET, resolved_ip.c_str(), &addr_tmp) != 1) return false;
        } else {
            (void)sceNetInit();
            const int pool = sceNetPoolCreate("", 0x4000, 0);
            uint32_t addr = 0u;
            int result = -1;
            if (pool >= 0) {
                const int resolver = sceNetResolverCreate("", pool, 0);
                if (resolver >= 0) {
                    if (!(stop && stop->load(std::memory_order_relaxed))) {
                        result = sceNetResolverStartNtoa(resolver, pu.host.c_str(), &addr, 0, 0, 0);
                    }
                    sceNetResolverDestroy(resolver);
                }
                sceNetPoolDestroy(pool);
            }
            if (stop && stop->load(std::memory_order_relaxed)) return false;
            if (result >= 0 && addr != 0u) {
                const auto* b = reinterpret_cast<const unsigned char*>(&addr);
                char ipbuf[32]{};
                std::snprintf(ipbuf, sizeof(ipbuf), "%u.%u.%u.%u", b[0], b[1], b[2], b[3]);
                resolved_ip = ipbuf;
                pthread_mutex_lock(&dns_mtx);
                recent_key = key;
                recent_ip = resolved_ip;
                recent_ns = platform::NowNs();
                pthread_mutex_unlock(&dns_mtx);
            } else if (!fallback_ip.empty()) {
                resolved_ip = fallback_ip;
            } else {
                return false;
            }
        }
        const std::string mapping = pu.host + ":" + pu.port + ":" + resolved_ip;
        resolve_list_ = curl_slist_append(nullptr, mapping.c_str());
        if (!resolve_list_) return false;
        resolve_key_ = key;
        return true;
#else
        (void)stop;
        if (!fallback_ip.empty()) {
            const std::string mapping = pu.host + ":" + pu.port + ":" + fallback_ip;
            resolve_list_ = curl_slist_append(nullptr, mapping.c_str());
            if (!resolve_list_) return false;
        }
        resolve_key_ = key;
        return true;
#endif
    }


bool IsTransientHttpOrTransport(const HttpResult& r) {
    if (!r.transport_ok) return true;
    return r.status == 408 || r.status == 429 || (r.status >= 500 && r.status < 600);
}

void SleepInterruptibleMs(uint32_t ms, const std::atomic<bool>& stop) {
    uint32_t slept = 0u;
    while (slept < ms && !stop.load(std::memory_order_relaxed)) {
        const uint32_t step = (ms - slept) < 25u ? (ms - slept) : 25u;
        ::usleep(step * 1000u);
        slept += step;
    }
}

uint32_t ReportRetryDelayMs(const HttpResult& r, int attempt) {
    uint64_t wait = 0;
    if (r.status == 429 && JsonGetUint64(r.body, "retry_after", wait) && wait)
        return static_cast<uint32_t>(std::min<uint64_t>(wait, 61) * 1000);
    return 200u * (1u << attempt);
}

std::string ReportError(const HttpResult& r, const std::string& action) {
    if (!r.transport_ok) return "Connection interrupted. Check your network and retry.";
    std::string cause;
    (void)JsonGetString(r.body, "error", cause);
    switch (r.status) {
    case 401: case 403:
        if (cause == "hardware_mismatch") return "Tester key is permanently bound to another console.";
        return "Tester access denied. Check your tester setup.";
    case 408: case 504: return "The hub timed out. Retry this report.";
    case 413: return "The hub refused the upload size. Contact the admin.";
    case 429: return "Too many uploads. Wait a minute, then retry.";
    case 507: return "Hub storage unavailable. Ask the admin to check space.";
    default: break;
    }
    if (cause == "incident_conflict" || cause == "completion_conflict")
        return "Report ID conflict. Ask the admin to check receipt.";
    if (cause == "chunk_sha256_mismatch" || cause == "sha256_or_size_mismatch")
        return "Data changed in transit. Retry this report.";
    if (cause == "incident_removed") return "This report was deleted by the admin.";
    return action + " failed (HTTP " + std::to_string(r.status) + ")";
}


bool MatchesIncident(const HttpResult& response, const std::string& expected) {
    // Earlier hubs only returned their own ticket ID.
    size_t pos = 0;
    std::string echoed;
    return !FindJsonKeyPos(response.body, "incident_id", pos) ||
           (ParseJsonStringAt(response.body, pos, echoed) && echoed == expected);
}

bool CrashAcknowledged(const HttpResult& response, const std::string& incident, std::string& id) {
    bool ok = false;
    return response.transport_ok && response.status == 200 && JsonGetBool(response.body, "ok", ok) &&
           ok && JsonGetString(response.body, "crash_id", id) && !id.empty() && MatchesIncident(response, incident);
}

bool CrashRemoved(const HttpResult& response, const std::string& incident) {
    bool ok = true;
    std::string error;
    return response.transport_ok && response.status == 410 && IsJsonObjectString(response.body) &&
           JsonGetBool(response.body, "ok", ok) && !ok &&
           JsonGetString(response.body, "error", error) && error == "incident_removed" &&
           MatchesIncident(response, incident);
}

bool ReportAcknowledged(const HttpResult& response, const std::string& expected_id) {
    bool ok = false;
    std::string id;
    return response.transport_ok && response.status == 200 && JsonGetBool(response.body, "ok", ok) &&
           ok && JsonGetString(response.body, "report_id", id) && id == expected_id;
}


} // namespace detail

using namespace detail;

bool QueryUploadedReportChunks(const TesterConfig& cfg, const std::string& report_id,
                               std::vector<uint32_t>& out_received_chunks) {
    out_received_chunks.clear();
    if (!cfg.valid || report_id.empty()) return false;
    CurlSession http;
    const HttpResult res = http.Request(cfg, "GET", "/v1/reports/" + report_id, nullptr,
                                        nullptr, 0u, {}, {}, 15L);
    if (!res.transport_ok || res.status != 200) return false;
    return JsonGetUintArray(res.body, "received_chunks", out_received_chunks);
}


bool UploadPendingCrashes(const TesterConfig& cfg,
                          const char* pending_dir,
                          const char* lock_path,
                          const std::string& /*upload_session_log*/,
                          CrashUploadStats* out_stats,
                          CrashProgressFn progress_cb,
                          void* progress_user,
                          uint32_t budget_ms) {
    const uint64_t deadline = budget_ms ? platform::NowNs() + 1000000ull * budget_ms : 0ull;
    CrashUploadStats stats{};
    if (out_stats) *out_stats = stats;
    if (!cfg.valid) return false;

    const char* use_dir = (pending_dir && pending_dir[0]) ? pending_dir : kDefaultPendingCrashesDir;
    const char* use_lock = (lock_path && lock_path[0]) ? lock_path : kDefaultRunningLockPath;

    bool bundles_unavailable = false;
    const auto files = ListPendingCrashFiles(use_dir, deadline, &bundles_unavailable);
    PendingSessions sessions(use_lock, files, deadline);
    // Never infer ownership or send from a partial index.
    if (!sessions.complete) return false;
    const uint32_t total_work = sessions.total;
    stats.found = total_work;
    if (progress_cb) progress_cb(progress_user, 0u, total_work);
    if (total_work == 0u) {
        if (bundles_unavailable) ++stats.failed;
        if (out_stats) *out_stats = stats;
        return !bundles_unavailable;
    }

    CurlSession http;
    http.SetDeadline(deadline);
    Receiver receiver;
    const auto owner = UploadOwner(cfg);
    if (!receiver.Check(http, cfg, nullptr)) {
        stats.failed = total_work;
        if (out_stats) *out_stats = stats;
        if (progress_cb) progress_cb(progress_user, total_work, total_work);
        return false;
    }
    uint32_t done_count = 0u;
    const std::atomic<bool> never_stop{false};
    auto send = [&](const std::string& path, const std::string& incident, const UncleanExitInfo& origin,
                    const std::vector<CurlSession::MultipartField>& parts, DeliveryAttempt& attempt,
                    std::string& id, bool& removed_on_hub) {
        removed_on_hub = false;
        if (http.Expired()) return false;
        if (!origin.local_owner.empty() && origin.local_owner != owner) {
            ++stats.needs_review;
            return false;
        }
        bool begun = attempt.Begin(path, incident, owner, receiver);
        if (!begun && receiver.modern && !attempt.path.empty()) {
            // Modern hubs deduplicate /v1/crashes idempotently by incident_id.
            // Never permanently wedge a crash if the hub restarted and rotated retry_scope.
            (void)::unlink(attempt.path.c_str());
            begun = attempt.Begin(path, incident, owner, receiver);
        }
        if (!begun) {
            ++stats.needs_review;
            return false;
        }
        for (int tries = 0; tries < (budget_ms ? 1 : 3); ++tries) {
            if (tries > 0) SleepInterruptibleMs(250u << tries, never_stop);
            const auto res = http.Request(cfg, "POST", "/v1/crashes", nullptr,
                                          nullptr, 0u, {}, parts, 30L);
            if (CrashAcknowledged(res, incident, id) && TicketId(id)) return true;
            if (CrashRemoved(res, incident)) {
                removed_on_hub = true;
                return true;
            }
            if (!receiver.modern) {
                ++stats.needs_review;
                return false;
            }
            if (!IsTransientHttpOrTransport(res)) break;
        }
        return false;
    };

    for (size_t i = 0; i < files.size(); ++i) {
        if (http.Expired()) break;
        const auto& f = files[i];
        const auto& [origin, match, unavailable] = sessions.by_file[i];
        auto* session = match < sessions.entries.size() ? &sessions.entries[match] : nullptr;
        std::vector<uint8_t> bundle;
        // A missing match may be a temporarily unreadable marker. Sending
        // the bundle alone would leave that marker for a second report.
        if (unavailable || (sessions.marker_unavailable && !session) ||
            !ReadRegularFileNoFollow(f.full_path.c_str(), bundle, kMaxMcrashBytes) || bundle.empty()) {
            ++stats.failed;
            ++done_count;
            if (progress_cb) progress_cb(progress_user, done_count, total_work);
            continue;
        }

        const std::string sha = Sha256HexBytes(bundle.data(), bundle.size());
        mcrash::McrashFileHeader hdr{};
        if (bundle.size() >= sizeof(hdr)) std::memcpy(&hdr, bundle.data(), sizeof(hdr));
        if (sha.empty() || std::memcmp(hdr.magic, mcrash::kMagic, 8) ||
            hdr.version != mcrash::kFormatVersion || hdr.header_size != sizeof(hdr)) {
            ++stats.failed;
            ++done_count;
            if (progress_cb) progress_cb(progress_user, done_count, total_work);
            continue;
        }
        const std::string context_path = f.full_path + ".ctx";
        const std::string log_path = f.full_path + ".log";
        std::string crash_log_tail;
        {
            std::vector<uint8_t> log_bytes;
            if (ReadRegularFileNoFollow(log_path.c_str(), log_bytes, 16384u) && !log_bytes.empty()) {
                crash_log_tail.reserve(log_bytes.size());
                for (uint8_t ch : log_bytes) {
                    if (ch == '\n' || ch == '\r' || ch == '\t' || (ch >= 0x20u && ch < 0x7fu)) {
                        crash_log_tail.push_back(static_cast<char>(ch));
                    } else if (ch >= 0x80u) {
                        crash_log_tail.push_back('?');
                    }
                }
            }
        }
        const bool has_origin = origin.detected;
        if ((session && !session->info.local_owner.empty() && session->info.local_owner != owner) ||
            (!has_origin && sessions.OtherOwner(hdr, owner))) {
            ++stats.failed;
            ++stats.needs_review;
            ++done_count;
            if (progress_cb) progress_cb(progress_user, done_count, total_work);
            continue;
        }
        const uint64_t effective_pid =
            hdr.program_id != 0ull ? hdr.program_id : (has_origin ? origin.program_id : 0ull);
        const auto git_rev = hdr.git_rev[0] ? std::string(hdr.git_rev, strnlen(hdr.git_rev, sizeof(hdr.git_rev)))
                                            : (has_origin && !origin.git_rev.empty() ? origin.git_rev : std::string(MARIACHII_GIT_REV));
        const auto prog_hex = FormatProgramIdHex(effective_pid);
        const auto fault_kind = FaultKindName(hdr.fault_kind);
        const auto ps5_model = (has_origin && !origin.ps5_model.empty()) ? origin.ps5_model : DetectPs5Model();
        const auto incident = has_origin ? HashString(sha + origin.raw_json) : sha;

        std::string meta = "{";
        meta += "\"kind\":\"mcrash\",";
        if (!has_origin) meta += "\"context_status\":\"orphaned\",";
        meta += "\"incident_id\":\"" + incident + "\",";
        meta += "\"sha256\":\"" + sha + "\",";
        meta += "\"git_rev\":\"" + JsonEscape(git_rev) + "\",";
        meta += "\"ps5_model\":\"" + JsonEscape(ps5_model) + "\",";
        meta += "\"sim_fat_slim\":";
        meta += (hdr.flags & mcrash::kHeaderFlagFatSlimSim) ? "true," : "false,";
        meta += "\"program_id\":\"" + prog_hex + "\",";
        meta += "\"title\":\"" + JsonEscape(has_origin ? origin.title : "") + "\",";
        meta += "\"fault_kind\":\"" + JsonEscape(fault_kind) + "\",";
        meta += "\"fault_addr\":\"" + FormatProgramIdHex(hdr.fault_gva) + "\",";
        meta += "\"present_count\":" + std::to_string(hdr.present_count) + ",";
        meta += "\"dm_free_mib\":" + std::to_string(hdr.dm_free_mib) + ",";
        if (!crash_log_tail.empty()) {
            meta += "\"log_tail\":\"" + JsonEscape(crash_log_tail) + "\",";
        }
        meta += "\"prior_session\":" + (has_origin ? TrimAscii(origin.raw_json) : "null");
        meta += "}";

        std::vector<CurlSession::MultipartField> parts = {
            {"meta", "application/json", nullptr, reinterpret_cast<const uint8_t*>(meta.data()), meta.size()},
            {"bundle", "application/octet-stream", "crash.mcrash", bundle.data(), bundle.size()},
        };

        DeliveryAttempt attempt;
        std::string id;
        bool removed_on_hub = false;
        if (send(f.full_path, incident, origin, parts, attempt, id, removed_on_hub)) {
            if (!removed_on_hub) {
                LogAcknowledged(id, incident, {{"meta", meta.size(), HashString(meta)}, {"bundle", bundle.size(), sha}});
            }
            // Preserve the bundle, sidecar and stable retry identity until the
            // matching marker is durably gone. It must never reappear alone.
            if ((!session || session->RetireMarker()) &&
                !::unlink(f.full_path.c_str()) && SyncParent(f.full_path)) {
                (void)::unlink(context_path.c_str());
                (void)::unlink(log_path.c_str());
                attempt.Retire();
            } else ++stats.needs_review;
            ++stats.uploaded;
        } else {
            ++stats.failed;
        }
        ++done_count;
        if (progress_cb) progress_cb(progress_user, done_count, total_work);
    }

    for (auto& session : sessions.entries) {
        if (http.Expired()) break;
        if (session.bundled) continue;
        // An unreadable bundle or sidecar may still belong to this marker.
        // Keep it pending while independently matched pairs can be delivered.
        if (bundles_unavailable || sessions.context_unavailable) {
            ++stats.failed;
            ++done_count;
            if (progress_cb) progress_cb(progress_user, done_count, total_work);
            continue;
        }
        const auto& lock_info = session.info;
        const std::string git_rev = !lock_info.git_rev.empty() ? lock_info.git_rev : "unknown";
        const std::string model = !lock_info.ps5_model.empty() ? lock_info.ps5_model : DetectPs5Model();
        const auto incident = HashString(lock_info.raw_json);
        std::string meta = "{";
        meta += "\"kind\":\"unclean_exit\",";
        meta += "\"incident_id\":\"" + incident + "\",";
        meta += "\"git_rev\":\"" + JsonEscape(git_rev) + "\",";
        meta += "\"ps5_model\":\"" + JsonEscape(model) + "\",";
        meta += "\"program_id\":\"" + FormatProgramIdHex(lock_info.program_id) + "\",";
        meta += "\"title\":\"" + JsonEscape(lock_info.title) + "\",";
        meta += "\"fault_kind\":\"unclean_exit\",";
        meta += "\"prior_session\":" + TrimAscii(lock_info.raw_json);
        meta += "}";

        std::vector<CurlSession::MultipartField> parts = {
            {"meta", "application/json", nullptr, reinterpret_cast<const uint8_t*>(meta.data()), meta.size()},
        };
        DeliveryAttempt attempt;
        std::string id;
        bool removed_on_hub = false;
        if (send(use_lock, incident, lock_info, parts, attempt, id, removed_on_hub)) {
            if (!removed_on_hub) {
                LogAcknowledged(id, incident, {{"meta", meta.size(), HashString(meta)}});
            }
            if (session.RetireMarker()) attempt.Retire();
            else ++stats.needs_review;
            ++stats.uploaded;
            stats.unclean_exit_reported = true;
        } else {
            ++stats.failed;
        }
        ++done_count;
        if (progress_cb) progress_cb(progress_user, done_count, total_work);
    }

    if (done_count < total_work) {
        stats.failed += total_work - done_count;
        if (progress_cb) progress_cb(progress_user, total_work, total_work);
    }
    if (bundles_unavailable && !stats.failed) ++stats.failed;
    if (out_stats) *out_stats = stats;
    return stats.failed == 0u;
}


void TesterClient::RunWorker(const TesterConfig& cfg, BugReportRequest incoming, bool retry) {
    UploadState final_state = UploadState::Failed;
    std::string final_id;
    uint32_t final_pct = 0u;
    uint64_t final_sent = 0ull;
    uint64_t final_total = 0ull;
    bool connection_lost = false;
    std::string final_err;
    PendingReport pending;
    auto& req = pending.request;
    std::string owned_payload;
    std::vector<SenderItem> items;
    int attachment_count = -1;
    bool modern = false;
    CurlSession http;
    DeliveryAttempt delivery;
    LocalReceipt receipt;
    UploadProgress prior;
    const ReplayBuffer empty_tail;

    [&]() {
        const auto owner = UploadOwner(cfg);
        if (retry) {
            if (!PendingIo(pending_path_, pending, false) || pending.owner.empty() || pending.owner != owner) {
                final_err = "Cannot read this tester's pending report";
                return;
            }
            DeliveryAttempt::Restore(pending_path_, pending, prior);
            if (prior.needs_review) {
                final_err = prior.error;
                return;
            }
        } else {
            req = std::move(incoming);
            pending.revision = MARIACHII_GIT_REV;
            pending.owner = owner;
            pending.incident = HashString(std::to_string(platform::NowNs()) + "-" + std::to_string(::getpid()));
        }
        if (req.delete_payload_after_upload) owned_payload = req.payload_path;
        const auto observed = receipt.Track(owned_payload);
        if (!retry) {
            pending.file = observed;
        } else if (!owned_payload.empty() && (observed == ReplayStamp{} || observed != pending.file)) {
            if (pending.version >= 3) {
                final_err = "Missing or changed replay capture";
                return;
            }
        }
        const bool audio_attached = ContainsAudioClip(req.diagnostics_json);
        pthread_mutex_lock(&mtx_);
        progress_.audio_attached = audio_attached;
        progress_.native_frames = NativeFrameCount(req);
        progress_.paused_fallback = req.paused_fallback;
        progress_.paused_only = req.paused_only;
        progress_.payload_type = req.payload_type;
        pthread_mutex_unlock(&mtx_);
        const std::string model = !req.ps5_model.empty() ? req.ps5_model : DetectPs5Model();
        const std::string payload_type = req.payload_type.empty() ? std::string("none") : req.payload_type;
        const bool has_payload = !req.payload_path.empty() && payload_type != "none";
        uint64_t raw = 0, packed = 0;
        std::string packed_digest;
        bool valid_capture = true;
        // Real captures know their digest from the writer. Make them recoverable
        // before the potentially long compression pass, even on sudden app exit.
        if (!retry && req.spool) {
            if (!has_payload || req.spool->journal.path != owned_payload || req.spool->finished != observed ||
                !HexDigest(req.spool->digest)) {
                final_err = "Missing or changed replay capture";
                return;
            }
            pending.payload_sha = req.spool->digest;
            pending.memory_bytes = req.spool->tail.Size();
            if (!pending_path_.empty()) {
                if (!PendingIo(pending_path_, pending, true)) {
                    final_err = "Could not save pending report";
                    return;
                }
                req.spool->queued = true;
                if (!pending.memory_bytes && !req.spool->journal.Retire(false)) {
                    final_err = "Check local storage before retrying";
                    return;
                }
            }
        }
        const auto& tail = req.spool ? req.spool->tail : empty_tail;
        if (has_payload) {
            SetProgress(UploadState::Compressing, {}, 0, 0, 0, {});
            std::string digest;
            // Live streams already hold a durable checksum. A legacy caller
            // supplying a finished file must first establish its retry identity.
            const auto* cancel = retry || req.spool ? &stop_ : nullptr;
            uint64_t last_update = 0;
            auto measure = [&](uint64_t done, uint64_t size) {
                auto now = platform::NowNs();
                if (done < size && last_update && now - last_update < 80000000ull) return;
                last_update = now;
                SetProgress(UploadState::Compressing, {}, 0, done, size, {});
            };
            valid_capture = MeasureCapture(req.payload_path, tail, raw, packed, digest, packed_digest, cancel, measure) &&
                            ((!retry && !req.spool) || digest == pending.payload_sha);
            if (valid_capture) pending.payload_sha = digest;
        }
        if (!retry && !req.spool && !pending_path_.empty() && !PendingIo(pending_path_, pending, true)) {
            final_err = "Could not save pending report";
            // A rejected journal has no retry owner. Only discard the exact
            // new capture, never a replaced file or an ambiguous existing slot.
            struct stat st{};
            if (!owned_payload.empty() && OwnedPayload(pending_path_, owned_payload) &&
                platform::StatNoFollow(pending_path_.c_str(), &st) && errno == ENOENT) {
                if (!receipt.RemoveCopy(owned_payload, pending.file) || !SyncParent(pending_path_))
                    final_err += ". Check local storage for the replay.";
            }
            return;
        }
        if (!valid_capture) {
            final_err = "Missing or changed replay capture";
            return;
        }
        if (req.paused_only && !RemoveReplaySourceIds(req.diagnostics_json)) {
            final_err = "Could not separate diagnostics from replay data";
            return;
        }
        SetProgress(UploadState::Uploading, {}, 0, 0, 0, {}, UploadPhase::Connecting);
        Receiver receiver;
        if (!receiver.Check(http, cfg, &stop_)) {
            final_err = "Could not check upload limits";
            return;
        }
        modern = receiver.modern;
        if (raw > receiver.raw || packed > receiver.packed) {
            const bool packed_over = packed > receiver.packed;
            const auto mb = [](uint64_t bytes) { return std::to_string((bytes + (1u << 20) - 1) >> 20); };
            final_err = std::string(packed_over ? "Upload " : "Replay ") + mb(packed_over ? packed : raw) +
                        " MiB exceeds hub limit " + mb(packed_over ? receiver.packed : receiver.raw) + " MiB";
            platform::Log("tester: %s", final_err.c_str());
            return;
        }
        const size_t burst_n = std::min(req.extra_screenshots_png.size(), kMaxBurstScreenshots);
        if (burst_n > receiver.max_burst_frames) {
            final_err = "Hub supports at most " + std::to_string(receiver.max_burst_frames + 1u) + " flicker frames";
            return;
        }
        std::vector<std::string> burst_names(burst_n);
        std::vector<std::string> burst_files(burst_n);
        for (size_t i = 0u; i < burst_n; ++i) {
            burst_names[i] = "burst_" + std::to_string(i);
            burst_files[i] = burst_names[i] + ".png";
        }
        struct DeferredBurst {
            size_t index = 0;
            std::string name;
            std::string file;
            std::string sha256;
        };
        std::vector<DeferredBurst> deferred_bursts;
        std::vector<CurlSession::MultipartField> parts;
        uint64_t inline_bytes = 128ull << 10; // reserve headroom for JSON metadata & multipart framing
        if (!req.screenshot_png.empty()) {
            parts.push_back({"screenshot", "image/png", "screenshot.png",
                             req.screenshot_png.data(), req.screenshot_png.size()});
            inline_bytes += req.screenshot_png.size();
        }
        if (modern && !req.paused_png.empty()) {
            parts.push_back({"paused", "image/png", "paused.png", req.paused_png.data(), req.paused_png.size()});
            inline_bytes += req.paused_png.size();
        }
        const uint64_t inline_cap = (modern && receiver.deferred_images)
                                        ? std::min<uint64_t>(receiver.max_create_bytes, 60ull << 20)
                                        : UINT64_MAX;
        for (size_t i = 0u; i < burst_n; ++i) {
            if (!req.extra_screenshots_png[i].empty()) {
                const size_t sz = req.extra_screenshots_png[i].size();
                if (modern && receiver.deferred_images && inline_bytes + sz > inline_cap) {
                    const auto hash = Sha256HexBytes(req.extra_screenshots_png[i].data(), sz);
                    if (hash.empty()) {
                        final_err = "Screenshot checksum unavailable";
                        return;
                    }
                    deferred_bursts.push_back({i, burst_names[i], burst_files[i], hash});
                } else {
                    parts.push_back({burst_names[i].c_str(), "image/png", burst_files[i].c_str(),
                                     req.extra_screenshots_png[i].data(), sz});
                    inline_bytes += sz;
                }
            }
        }

        // The old API preserves sparse image slot numbers. Keep the paused
        // screenshot outside the native sequence and never replace a frame.
        constexpr size_t pause_slot = 7;
        const bool separate = !modern && !req.paused_png.empty();
        const bool conflict = separate && (req.paused_fallback || req.screenshot_png.empty() ||
            (burst_n > pause_slot && !req.extra_screenshots_png[pause_slot].empty()));
        bool legacy_pause = separate && !conflict;
        if (legacy_pause) {
            parts.push_back({"burst_7", "image/png", "burst_7.png",
                             req.paused_png.data(), req.paused_png.size()});
        }
        for (const auto& part : parts) {
            const auto hash = Sha256HexBytes(part.data, part.size);
            if (hash.empty()) {
                final_err = "Screenshot checksum unavailable";
                return;
            }
            items.push_back({part.name, part.size, hash});
        }
        for (const auto& db : deferred_bursts) {
            items.push_back({db.name.c_str(), req.extra_screenshots_png[db.index].size(), db.sha256});
        }
        if (stop_.load(std::memory_order_acquire)) return;
        auto preview = modern ? std::string{} : LegacyNotes(req, has_payload, legacy_pause);
        if (pending.version == 1 ||
            !delivery.Begin(pending_path_, pending.incident, owner, receiver,
                            modern || (!conflict && FitsLegacyNote(preview)))) {
            if (delivery.creation_blocked) {
                final_err = conflict ? "No separate slot for the paused screenshot on this hub" :
                                       "Note too long or invalid for this hub";
            } else final_err = kReviewReceipt;
            return;
        }
        if (!delivery.ticket.empty()) {
            if (delivery.tagged_pause && !legacy_pause) {
                final_err = kReviewReceipt;
                return;
            }
            if (separate && !delivery.tagged_pause) {
                // Earlier tickets omitted the pause. Preserve their original
                // metadata and manifest, including an occupied native slot 7.
                if (legacy_pause) {
                    parts.pop_back();
                    items.pop_back();
                    legacy_pause = false;
                }
                if (req.capture_error.empty()) req.capture_error = kLegacyOmission;
                preview = LegacyNotes(req, has_payload, false);
            }
        }
        // Count the final image parts and the replay once, regardless of chunk count.
        attachment_count = static_cast<int>(parts.size() + deferred_bursts.size()) + int(has_payload);
        if (has_payload) {
            items.push_back({"raw", raw, pending.payload_sha});
            items.push_back({"zstd", packed, packed_digest});
        }

        std::string meta = "{";
        meta += "\"incident_id\":\"" + pending.incident + "\",";
        meta += "\"payload_sha256\":\"" + pending.payload_sha + "\",";
        meta += "\"uncompressed_size\":" + std::to_string(raw) + ",";
        meta += "\"compressed_size\":" + std::to_string(packed) + ",";
        meta += "\"category\":\"" + std::string(BugCategoryToString(req.category)) + "\",";
        meta += "\"title\":\"" + JsonEscape(req.title) + "\",";
        meta += "\"program_id\":\"" + FormatProgramIdHex(req.program_id) + "\",";
        meta += "\"notes\":\"" + JsonEscape(modern || delivery.plain_notes ? req.notes : preview) + "\",";
        meta += "\"git_rev\":\"" + JsonEscape(pending.revision) + "\",";
        meta += "\"ps5_model\":\"" + JsonEscape(model) + "\",";
        meta += "\"sim_fat_slim\":";
        meta += (req.sim_fat_slim ? "true," : "false,");
        meta += "\"payload_type\":\"" + JsonEscape(has_payload ? payload_type : std::string("none")) + "\",";
        if (!deferred_bursts.empty()) {
            meta += "\"deferred_bursts\":{";
            for (size_t di = 0; di < deferred_bursts.size(); ++di) {
                if (di) meta += ',';
                meta += "\"" + deferred_bursts[di].file + "\":\"" + deferred_bursts[di].sha256 + "\"";
            }
            meta += "},";
        }
        meta += "\"diagnostics\":";
        meta += ReportDiagnostics(req, modern ? std::string{} : pending.incident, items, legacy_pause);
        meta += "}";
        parts.insert(parts.begin(), CurlSession::MultipartField{"meta", "application/json", nullptr,
                     reinterpret_cast<const uint8_t*>(meta.data()), meta.size()});
        items.push_back({"meta", meta.size(), HashString(meta)});
        platform::Log("tester: bug upload start cat=%s png=%zu extra=%zu payload=%s",
                      BugCategoryToString(req.category),
                      req.screenshot_png.size(),
                      req.extra_screenshots_png.size(),
                      has_payload ? payload_type.c_str() : "none");

        // Account for the initial multipart transfer and the compressed replay once.
        // Do not count the same bytes twice when retrying a request.
        struct UploadProgressCtx {
            TesterClient* self;
            std::string report_id;
            uint64_t packed_bytes;
            uint64_t image_bytes;
            uint64_t replay_sent = 0;
            uint64_t last_update = 0;
            uint64_t high_water = 0;
            bool retransmitting = false;

            void Retry() {
                // The previous POST did not get a receipt. Keep confirmed
                // chunks, but show progress for this attempt from its start.
                retransmitting = true;
                high_water = 0;
                Update(0, 0, true);
            }

            void Update(uint64_t sent, uint64_t total, bool force = false) {
                if (report_id.empty() && total) image_bytes = total;
                const uint64_t size = image_bytes + packed_bytes;
                if (!size) return;
                const uint64_t base = report_id.empty() ? 0 : image_bytes + replay_sent;
                const uint64_t done = std::min(size, base + std::min(sent, total));
                const auto now = platform::NowNs();
                if (!force && last_update && (done <= high_water ||
                    (sent < total && high_water && now - last_update < 80000000ull))) return;
                last_update = now;
                high_water = std::max(high_water, done);
                const uint64_t bytes = std::min(size, high_water);
                const auto pct = static_cast<uint32_t>(std::min<uint64_t>(99, bytes * 100 / size));
                self->SetProgress(UploadState::Uploading, report_id, pct, bytes, size, {},
                                  bytes == size ? UploadPhase::Confirming : UploadPhase::Sending,
                                  false, retransmitting);
            }
        };
        auto on_upload_progress = [](void* user, uint64_t ulnow, uint64_t ultotal) {
            if (user && ultotal) static_cast<UploadProgressCtx*>(user)->Update(ulnow, ultotal);
        };

        // A legacy create is never repeated. Only a receipt still marked
        // receiving for this account may accept its remaining replay chunks.
        HttpResult create_res;
        if (!delivery.ticket.empty()) {
            final_id = delivery.ticket;
            create_res = http.Request(cfg, "GET", "/v1/reports/" + delivery.ticket, nullptr,
                                      nullptr, 0, {}, {}, 15L, &stop_);
            std::string state;
            if (!has_payload || !ReportAcknowledged(create_res, delivery.ticket) ||
                !JsonGetString(create_res.body, "status", state) || state != "receiving") {
                final_err = kReviewReceipt;
                return;
            }
        }
        uint64_t images = 0;
        for (const auto& part : parts) images += part.size;
        uint64_t deferred_bytes = 0;
        for (const auto& db : deferred_bursts) deferred_bytes += req.extra_screenshots_png[db.index].size();
        UploadProgressCtx transfer{this, {}, packed + deferred_bytes, images};
        transfer.Update(0, images, true);
        for (int attempt = 0; delivery.ticket.empty() && attempt < 3; ++attempt) {
            if (stop_.load(std::memory_order_relaxed)) {
                final_err = "Aborted";
                return;
            }
            if (attempt > 0) transfer.Retry();
            create_res = http.Request(cfg, "POST", "/v1/reports", nullptr,
                                      nullptr, 0u, {}, parts, 60L, &stop_,
                                      on_upload_progress, &transfer);
            if (create_res.transport_ok && create_res.status == 200) break;
            platform::Log("tester: POST /v1/reports attempt %d failed http=%ld curl=%d ul=%llu err=%s",
                          attempt + 1, create_res.status, create_res.curl_code,
                          static_cast<unsigned long long>(create_res.uploaded_bytes),
                          create_res.error.empty() ? "(http)" : create_res.error.c_str());
            if (!modern || !IsTransientHttpOrTransport(create_res) || attempt == 2) break;
            SleepInterruptibleMs(ReportRetryDelayMs(create_res, attempt), stop_);
        }

        if (!create_res.transport_ok || create_res.status != 200) {
            connection_lost = !create_res.transport_ok && !stop_.load(std::memory_order_relaxed);
            if (!modern) {
                final_err = kReviewReceipt;
                return;
            }
            final_err = ReportError(create_res, "Report creation");
            return;
        }

        std::string report_id;
        if (!JsonGetString(create_res.body, "report_id", report_id) || !TicketId(report_id) ||
            !ReportAcknowledged(create_res, report_id) || !MatchesIncident(create_res, pending.incident)) {
            final_err = modern ? "Server did not confirm receipt" : kReviewReceipt;
            return;
        }
        final_id = report_id;
        transfer.report_id = final_id;
        transfer.retransmitting = false;
        transfer.Update(0, 0, true);
        final_sent = transfer.image_bytes;
        final_total = transfer.image_bytes + deferred_bytes + packed;
        if (!modern && delivery.ticket.empty() && !delivery.Remember(report_id, legacy_pause)) {
            final_err = kReviewReceipt;
            return;
        }
        bool uploaded = false;
        if (modern && JsonGetBool(create_res.body, "uploaded", uploaded) && uploaded) {
            // An older receiver may have closed an earlier ticket without
            // its payload. Never turn such a reply into a full receipt.
            bool omitted = false;
            if (JsonGetBool(create_res.body, "replay_omitted", omitted) && omitted) {
                final_err = kReviewReceipt;
                return;
            }
            final_state = UploadState::Done;
            final_pct = 100;
            return;
        }

        if (!deferred_bursts.empty()) {
            std::vector<uint32_t> missing_bursts;
            const bool has_missing_list = JsonGetUintArray(create_res.body, "missing_bursts", missing_bursts);
            uint64_t deferred_sent = 0;
            for (const auto& db : deferred_bursts) {
                const auto& png = req.extra_screenshots_png[db.index];
                const bool need_send = !has_missing_list ||
                    std::find(missing_bursts.begin(), missing_bursts.end(), static_cast<uint32_t>(db.index)) != missing_bursts.end();
                if (need_send) {
                    const std::vector<std::string> hdrs = {"X-Burst-Sha256: " + db.sha256};
                    const std::string bpath = "/v1/reports/" + report_id + "/burst/" + std::to_string(db.index);
                    HttpResult bres;
                    for (int attempt = 0; attempt < 3; ++attempt) {
                        if (stop_.load(std::memory_order_relaxed)) {
                            final_err = "Aborted";
                            return;
                        }
                        if (attempt > 0) transfer.Retry();
                        bres = http.Request(cfg, "POST", bpath, "image/png", png.data(), png.size(),
                                            hdrs, {}, 60L, &stop_, on_upload_progress, &transfer);
                        if (bres.transport_ok && bres.status == 200) break;
                        platform::Log("tester: burst %zu attempt %d failed http=%ld curl=%d err=%s",
                                      db.index, attempt + 1, bres.status, bres.curl_code,
                                      bres.error.empty() ? "(http)" : bres.error.c_str());
                        if (!IsTransientHttpOrTransport(bres) || attempt == 2) break;
                        SleepInterruptibleMs(ReportRetryDelayMs(bres, attempt), stop_);
                    }
                    if (!bres.transport_ok || bres.status != 200) {
                        connection_lost = !bres.transport_ok && !stop_.load(std::memory_order_relaxed);
                        final_err = ReportError(bres, "Frame image " + std::to_string(db.index + 2));
                        return;
                    }
                }
                deferred_sent += png.size();
                transfer.replay_sent = deferred_sent;
                transfer.retransmitting = false;
                transfer.Update(0, 0, true);
            }
            final_sent = transfer.image_bytes + deferred_sent;
        }

        uint64_t server_chunk_size = kUploadChunkSizeBytes;
        uint64_t parsed_cs = 0ull;
        if (JsonGetUint64(create_res.body, "chunk_size", parsed_cs) && parsed_cs >= 65536ull &&
            parsed_cs <= 16ull * 1024ull * 1024ull) {
            server_chunk_size = parsed_cs;
        }
        platform::Log("tester: report created id=%s chunk_size=%llu",
                      report_id.c_str(), static_cast<unsigned long long>(server_chunk_size));

        if (!has_payload) {
            static constexpr char kEmptySha256[] =
                "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855";
            std::string comp_body = "{";
            comp_body += "\"compressed_sha256\":\"";
            comp_body += kEmptySha256;
            comp_body += "\",\"compressed_size\":0,\"uncompressed_size\":0,\"total_chunks\":0,";
            comp_body += "\"payload_type\":\"none\"}";

            HttpResult comp_res;
            for (int attempt = 0; attempt < 3; ++attempt) {
                if (stop_.load(std::memory_order_relaxed)) {
                    final_err = "Aborted";
                    return;
                }
                comp_res = http.Request(cfg, "POST", "/v1/reports/" + report_id + "/complete",
                                        "application/json", reinterpret_cast<const uint8_t*>(comp_body.data()),
                                        comp_body.size(), {}, {}, 30L, &stop_);
                if (comp_res.transport_ok && comp_res.status == 200) break;
                if (!modern || !IsTransientHttpOrTransport(comp_res) || attempt == 2) break;
                SleepInterruptibleMs(ReportRetryDelayMs(comp_res, attempt), stop_);
            }
            if (!ReportAcknowledged(comp_res, report_id)) {
                connection_lost = !comp_res.transport_ok && !stop_.load(std::memory_order_relaxed);
                if (!modern) {
                    final_err = kReviewReceipt;
                    return;
                }
                final_err = ReportError(comp_res, "Report confirmation");
                return;
            }
            final_state = UploadState::Done;
            final_pct = 100u;
            return;
        }

        // Reproduce the preflight stream in the negotiated chunk size.
        const int fd = ::open(req.payload_path.c_str(), O_RDONLY | O_NONBLOCK | O_NOFOLLOW);
        if (fd < 0) {
            final_err = "Failed to open payload file";
            return;
        }
        struct stat st{};
        if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 0 || (!st.st_size && !tail.Size())) {
            ::close(fd);
            final_err = "Invalid payload file";
            return;
        }
        const uint64_t uncompressed_size = static_cast<uint64_t>(st.st_size) + tail.Size();
        if (uncompressed_size != raw || (req.spool && req.spool->finished != ReplayStamp::From(st))) {
            ::close(fd);
            final_err = "Replay changed after verification";
            return;
        }

        std::vector<uint32_t> received_chunks;
        const HttpResult status_res = http.Request(cfg, "GET", "/v1/reports/" + report_id, nullptr,
                                                   nullptr, 0u, {}, {}, 15L, &stop_);
        if (status_res.transport_ok && status_res.status == 200) {
            (void)JsonGetUintArray(status_res.body, "received_chunks", received_chunks);
        }

        ZSTD_CCtx* cctx = ZSTD_createCCtx();
        if (!cctx) {
            ::close(fd);
            final_err = "ZSTD_createCCtx failed";
            return;
        }
        (void)ZSTD_CCtx_setParameter(cctx, ZSTD_c_compressionLevel, 1);
        (void)ZSTD_CCtx_setParameter(cctx, ZSTD_c_checksumFlag, 1);

        Sha256Hasher full_sha;
        if (!full_sha.Init()) {
            ZSTD_freeCCtx(cctx);
            ::close(fd);
            final_err = "SHA-256 init failed";
            return;
        }

        std::vector<uint8_t> in_buf(kReadBlockBytes);
        std::vector<uint8_t> chunk_buf(static_cast<size_t>(server_chunk_size));
        size_t chunk_pos = 0u;
        uint64_t total_read = 0ull;
        uint64_t compressed_size = 0ull;
        uint64_t bytes_sent = 0ull;
        uint32_t chunk_idx = 0u;
        bool eof = false;
        bool stream_done = false;
        bool failed = false;
        std::string fail_err;

        auto chunk_already_received = [&](uint32_t idx) -> bool {
            return std::find(received_chunks.begin(), received_chunks.end(), idx) != received_chunks.end();
        };

        auto flush_chunk = [&](size_t len) -> bool {
            if (len == 0u) return true;
            if (!full_sha.Update(chunk_buf.data(), len)) {
                fail_err = "Full SHA-256 update failed";
                return false;
            }
            compressed_size += len;

            if (!chunk_already_received(chunk_idx)) {
                const std::string csha = Sha256HexBytes(chunk_buf.data(), len);
                if (csha.empty()) {
                    fail_err = "Chunk SHA-256 failed";
                    return false;
                }
                const std::vector<std::string> hdrs = {"X-Chunk-Sha256: " + csha};
                const std::string cpath = "/v1/reports/" + report_id + "/chunk/" + std::to_string(chunk_idx);

                HttpResult cres;
                for (int attempt = 0; attempt < 3; ++attempt) {
                    if (stop_.load(std::memory_order_relaxed)) {
                        fail_err = "Aborted";
                        return false;
                    }
                    if (attempt > 0) {
                        const HttpResult rres = http.Request(cfg, "GET", "/v1/reports/" + report_id, nullptr,
                                                             nullptr, 0u, {}, {}, 15L, &stop_);
                        if (rres.transport_ok && rres.status == 200) {
                            (void)JsonGetUintArray(rres.body, "received_chunks", received_chunks);
                            if (chunk_already_received(chunk_idx)) {
                                cres.transport_ok = true;
                                cres.status = 200;
                                break;
                            }
                        }
                    }
                    if (attempt > 0) transfer.Retry();
                    cres = http.Request(cfg, "POST", cpath, "application/octet-stream",
                                        chunk_buf.data(), len, hdrs, {}, 60L, &stop_,
                                        on_upload_progress, &transfer);
                    if (cres.transport_ok && cres.status == 200) break;
                    platform::Log("tester: chunk %u attempt %d failed http=%ld curl=%d ul=%llu err=%s",
                                  chunk_idx, attempt + 1, cres.status, cres.curl_code,
                                  static_cast<unsigned long long>(cres.uploaded_bytes),
                                  cres.error.empty() ? "(http)" : cres.error.c_str());
                    if (!IsTransientHttpOrTransport(cres) || attempt == 2) break;
                    SleepInterruptibleMs(ReportRetryDelayMs(cres, attempt), stop_);
                }
                if (!cres.transport_ok || cres.status != 200) {
                    connection_lost = !cres.transport_ok && !stop_.load(std::memory_order_relaxed);
                    fail_err = ReportError(cres, "Replay chunk " + std::to_string(chunk_idx + 1));
                    return false;
                }
            }

            bytes_sent += len;
            ++chunk_idx;
            transfer.replay_sent = deferred_bytes + bytes_sent;
            transfer.retransmitting = false;
            transfer.Update(0, 0, true);
            return true;
        };

        ZSTD_inBuffer zin{in_buf.data(), 0u, 0u};
        while (!stream_done && !failed) {
            if (stop_.load(std::memory_order_relaxed)) {
                failed = true;
                fail_err = "Aborted";
                break;
            }
            if (zin.pos == zin.size && !eof) {
                const auto r = tail.Read(fd, st.st_size, total_read, in_buf.data(), in_buf.size());
                if (r < 0) {
                    failed = true;
                    fail_err = "Payload read error";
                    break;
                }
                if (r == 0) {
                    eof = true;
                    zin.size = 0u;
                    zin.pos = 0u;
                } else {
                    zin.size = static_cast<size_t>(r);
                    zin.pos = 0u;
                    total_read += static_cast<uint64_t>(r);
                }
            }

            ZSTD_outBuffer zout{chunk_buf.data(), chunk_buf.size(), chunk_pos};
            const ZSTD_EndDirective mode = eof ? ZSTD_e_end : ZSTD_e_continue;
            const size_t rc = ZSTD_compressStream2(cctx, &zout, &zin, mode);
            if (ZSTD_isError(rc)) {
                failed = true;
                fail_err = ZSTD_getErrorName(rc);
                break;
            }
            chunk_pos = zout.pos;

            if (chunk_pos == chunk_buf.size()) {
                if (!flush_chunk(chunk_pos)) {
                    failed = true;
                    break;
                }
                chunk_pos = 0u;
            }
            if (eof && rc == 0u) {
                if (chunk_pos > 0u) {
                    if (!flush_chunk(chunk_pos)) {
                        failed = true;
                        break;
                    }
                    chunk_pos = 0u;
                }
                stream_done = true;
            }
        }

        ZSTD_freeCCtx(cctx);
        ::close(fd);

        final_sent = transfer.image_bytes + deferred_bytes + bytes_sent;
        if (failed) {
            final_err = fail_err;
            return;
        }

        std::string full_hex;
        if (!full_sha.FinishHex(full_hex)) {
            final_err = "Final SHA-256 failed";
            return;
        }

        if (full_hex != packed_digest || compressed_size != packed || total_read != raw) {
            final_err = "Replay changed during transfer";
            return;
        }
        std::string comp_body = "{";
        comp_body += "\"compressed_sha256\":\"" + full_hex + "\",";
        comp_body += "\"compressed_size\":" + std::to_string(compressed_size) + ",";
        comp_body += "\"uncompressed_size\":" + std::to_string(uncompressed_size) + ",";
        comp_body += "\"total_chunks\":" + std::to_string(chunk_idx) + ",";
        if (modern) comp_body += "\"async_verify\":true,";
        comp_body += "\"payload_type\":\"" + JsonEscape(payload_type) + "\"";
        comp_body += "}";

        HttpResult comp_res;
        for (int attempt = 0; attempt < 3; ++attempt) {
            if (stop_.load(std::memory_order_relaxed)) {
                final_err = "Aborted";
                return;
            }
            comp_res = http.Request(cfg, "POST", "/v1/reports/" + report_id + "/complete",
                                    "application/json", reinterpret_cast<const uint8_t*>(comp_body.data()),
                                    comp_body.size(), {}, {}, 60L, &stop_);
            if (comp_res.transport_ok && comp_res.status == 200) break;
            if (!modern || !IsTransientHttpOrTransport(comp_res) || attempt == 2) break;
            SleepInterruptibleMs(ReportRetryDelayMs(comp_res, attempt), stop_);
        }

        if (modern && comp_res.transport_ok && comp_res.status == 202) {
            // A queued verification is not a receipt. Keep our replay until the
            // authenticated hub confirms the exact bytes, even across slow disks.
            const uint64_t start = platform::NowNs();
            unsigned transient = 0;
            std::string id, status;
            bool accepted = false;
            if (!JsonGetBool(comp_res.body, "ok", accepted) || !accepted ||
                !JsonGetString(comp_res.body, "report_id", id) || id != report_id ||
                !JsonGetString(comp_res.body, "status", status) || status != "verifying") {
                final_err = "Invalid verification ticket. Retry this report.";
                return;
            }
            for (;;) {
                if (platform::NowNs() - start >= 900000000000ull) {
                    final_err = "Hub verification timed out. Retry to check receipt.";
                    return;
                }
                SleepInterruptibleMs(transient ? ReportRetryDelayMs(comp_res, transient) : 1500u, stop_);
                if (stop_.load(std::memory_order_relaxed)) return;
                comp_res = http.Request(cfg, "GET", "/v1/reports/" + report_id, nullptr,
                                        nullptr, 0u, {}, {}, 15L, &stop_);
                if (!ReportAcknowledged(comp_res, report_id)) {
                    if (IsTransientHttpOrTransport(comp_res) && ++transient <= 4) continue;
                    connection_lost = !comp_res.transport_ok;
                    final_err = ReportError(comp_res, "Checking the receipt");
                    return;
                }
                transient = 0;
                bool uploaded = false;
                if (!JsonGetBool(comp_res.body, "uploaded", uploaded) ||
                    !JsonGetString(comp_res.body, "status", status)) {
                    final_err = "Incomplete hub receipt. Retry to check delivery.";
                    return;
                }
                if (uploaded) {
                    uint64_t raw_size = 0, wire_size = 0;
                    std::string hash;
                    if (!JsonGetString(comp_res.body, "compressed_sha256", hash) || hash != full_hex ||
                        !JsonGetUint64(comp_res.body, "compressed_size", wire_size) || wire_size != compressed_size ||
                        !JsonGetUint64(comp_res.body, "uncompressed_size", raw_size) || raw_size != uncompressed_size) {
                        final_err = kReviewReceipt;
                        return;
                    }
                    break;
                }
                if (status != "verifying") {
                    final_err = status == "rejected" ? "Hub could not verify the replay. Retry the upload."
                                                     : "Hub verification interrupted. Retry to finish.";
                    return;
                }
            }
        }
        if (!ReportAcknowledged(comp_res, report_id)) {
            connection_lost = !comp_res.transport_ok && !stop_.load(std::memory_order_relaxed);
            if (!modern) {
                delivery.MarkUncertainCompletion();
                final_err = kReviewReceipt;
                return;
            }
            final_err = ReportError(comp_res, "Report confirmation");
            return;
        }

        final_state = UploadState::Done;
        final_pct = 100u;
    }();

    if (final_state == UploadState::Done) {
        pthread_mutex_lock(&mtx_);
        progress_.attachment_count = attachment_count;
        pthread_mutex_unlock(&mtx_);
        LogAcknowledged(final_id, pending.incident, items);
        if (!req.capture_error.empty()) {
            final_state = UploadState::Partial;
            final_err = !delivery.ticket.empty() && req.capture_error == kLegacyOmission
                            ? "Paused screenshot omitted." : req.capture_error;
        }
        if (pending_path_.empty()) {
            (void)receipt.RemoveCopy(owned_payload, pending.file);
        } else {
            auto result = GetUploadProgress();
            result.state = final_state;
            result.report_id = final_id;
            if (receipt.Save(pending_path_, pending.slot_digest, result) &&
                receipt.RemoveCopy(owned_payload, pending.file) && !::unlink(pending_path_.c_str())) {
                if (SyncParent(pending_path_)) {
                    delivery.Retire();
                    if (pending.memory_bytes) {
                        CaptureJournal staged;
                        if (staged.Read(pending_path_) && staged.path == owned_payload &&
                            staged.inode == pending.file.inode && staged.device == pending.file.device)
                            (void)staged.Retire(false);
                    }
                }
            } else {
                pthread_mutex_lock(&mtx_);
                cleanup_digest_ = pending.slot_digest;
                pthread_mutex_unlock(&mtx_);
            }
        }
        platform::Log("tester: bug upload done id=%s sent=%llu total=%llu",
                      final_id.c_str(),
                      static_cast<unsigned long long>(final_sent),
                      static_cast<unsigned long long>(final_total));
    } else {
        if (modern && !final_id.empty()) {
            (void)http.Request(cfg, "POST", "/v1/reports/" + final_id + "/pause", "application/json",
                               nullptr, 0, {}, {}, 4L, nullptr);
        }
        if (req.spool && req.spool->queued && req.spool->tail.Size()) {
            // No receipt. Persist every buffered byte locally for an exact
            // restartable retry, including on a normal exit or cancellation.
            auto& spool = *req.spool;
            auto saving = [&](size_t done, size_t total) {
                SetProgress(UploadState::Uploading, final_id, uint32_t(100ull * done / total),
                            done, total, {}, UploadPhase::Saving);
            };
            saving(0, spool.tail.Size());
            const int fd = ::open(owned_payload.c_str(), O_WRONLY | O_APPEND | O_NOFOLLOW | O_NONBLOCK);
            struct stat st{};
            const bool saved = fd >= 0 && !::fstat(fd, &st) && platform::SingleRegularFile(st) &&
                spool.finished == ReplayStamp::From(st) && spool.tail.Save(fd, saving) &&
                !::fsync(fd) && !::fstat(fd, &st) && uint64_t(st.st_size) == spool.bytes &&
                spool.journal.Seal(ReplayStamp::From(st));
            if (fd >= 0) ::close(fd);
            if (!saved) {
                interrupted_identity_ = InterruptedIdentity(pending_path_);
                interrupted_capture_.store(true);
                pthread_mutex_lock(&mtx_);
                progress_.interrupted_capture = true;
                progress_.storage_blocked = interrupted_identity_.empty();
                pthread_mutex_unlock(&mtx_);
                final_err = "Could not save the complete replay. Check free space and capture again.";
            }
        }
        if (final_id.empty()) final_id = prior.report_id;
        if (interrupted_capture_.load()) {
            final_state = UploadState::Failed;
        } else if (HasPending()) final_state = UploadState::Retryable;
        if (!interrupted_capture_.load() && stop_.load(std::memory_order_acquire)) {
            final_state = UploadState::Canceled;
            if (final_err != kReviewReceipt)
                final_err = HasPending() ? "Upload canceled. Saved for retry." : "Upload canceled";
        }
        platform::Log("tester: bug upload failed id=%s err=%s",
                      final_id.c_str(),
                      final_err.empty() ? "unknown" : final_err.c_str());
    }
    const auto last = GetUploadProgress();
    const bool delivered = final_state == UploadState::Done || final_state == UploadState::Partial;
    if (delivered) final_sent = final_total;
    else if (last.phase == UploadPhase::Sending || last.phase == UploadPhase::Confirming) {
        final_sent = last.bytes_sent;
        final_total = last.bytes_total;
        final_pct = last.percent;
    }
    SetProgress(final_state, final_id, final_pct, final_sent, final_total, final_err,
                last.phase, connection_lost);
}

TesterClient& GlobalTesterClient() {
    static TesterClient instance;
    return instance;
}


} // namespace mariachii::platform::tester

#endif // defined(MARIACHII_TESTER_BUILD) && !defined(MARIACHII_PUBLIC_BUILD)
